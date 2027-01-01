#![doc = include_str!("../README.md")]
#![warn(missing_docs, missing_debug_implementations)]
#![deny(unsafe_op_in_unsafe_fn)]

mod bitstream;
mod cavlc;
#[cfg(feature = "cuda")]
mod cuda;
mod simd;
mod spec_tables;
#[cfg(test)]
mod tests;
mod transform;

use bitstream::{
    encode_avcc_record, encode_pps_nal, encode_sps_nal, select_level, AnnexBBuffer, BitWriter,
    H264Level,
};
use simd::{
    analyze_and_recon_inter_mb, analyze_and_recon_intra_mb, estimate_global_mv_1d,
    finalize_padded_and_project, pack_idr_slices, pack_inter_slices, AnalyzedInterMbCoeffs,
    AnalyzedInterMbHeader, AnalyzedIntraMb, PaddedFrame,
};
use spec_tables::{MAX_MV_X_PX, MAX_MV_Y_PX, MIN_MV_X_PX, MIN_MV_Y_PX, PROJ_BANDS};
use std::{f64::consts::PI, fmt, iter::FusedIterator};

/// Maximum picture width/height accepted by [`Encoder`] (`4096` px;
/// macroblock count and rate are further bounded by ITU-T H.264 Level 5.2).
pub const MAX_DIMENSION: u32 = spec_tables::MAX_DIMENSION;

/// Minimum quantization parameter accepted by [`RateControlMode`] (`6`).
pub const MIN_QP: u8 = spec_tables::MIN_QP;

/// Maximum quantization parameter accepted by [`RateControlMode`] (`50`).
pub const MAX_QP: u8 = spec_tables::MAX_QP;

/// Maximum macroblock rows per independent H.264 slice accepted by [`EncoderConfig::with_slice_rows`] (`256`).
pub const MAX_SLICE_ROWS: u16 = spec_tables::MAX_SLICES as u16;

/// Maximum nominal stream frame rate ceiling accepted by [`EncoderConfig::with_fps`] (`120` fps).
pub const MAX_FPS: u32 = spec_tables::MAX_FPS;

/// Maximum full-pel integer motion search radius accepted by [`EncoderConfig::with_search_range_px`] (`64` px).
pub const MAX_SEARCH_RANGE_PX: i16 = spec_tables::MAX_SEARCH_RANGE_PX;

/// Minimum target bitrate accepted by [`RateControlMode::Bitrate`] (`32` kbps).
pub const MIN_TARGET_BITRATE_BPS: u32 = 32_000;

/// Maximum target bitrate accepted by [`RateControlMode::Bitrate`] (`240` Mbps,
/// matching ITU-T H.264 Table A-1 Level 5.2 Baseline `MaxBR`).
pub const MAX_TARGET_BITRATE_BPS: u32 = 240_000_000;

/// Maximum periodic IDR interval accepted by [`KeyframeSchedule::Periodic`] (`3,600` frames).
pub const MAX_KEYFRAME_INTERVAL: u16 = 3_600;

/// Internal safety IDR refresh ceiling for [`KeyframeSchedule::OnDemand`] (`2^28` frames,
/// well below ITU-T H.264 §8.2.1.3 `pic_order_cnt_type = 2` 31-bit `PicOrderCnt` wrap).
const MAX_ON_DEMAND_GOP_FRAMES: u32 = 1 << 28;

/// Compute backend executing macroblock motion estimation, DCT/Hadamard,
/// quantization, and closed-loop reference reconstruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EncoderBackend {
    /// ARM64 NEON / x86_64 SSE2 + portable CPU backend (`0%` GPU usage).
    #[default]
    Simd,
    /// Non-blocking CUDA stream backend (`--features cuda`).
    Cuda,
}

impl EncoderBackend {
    /// Whether this binary was compiled with CUDA support (`--features cuda`).
    pub const fn cuda_compiled() -> bool {
        cfg!(feature = "cuda")
    }
}

/// CUDA stream scheduling priority requested when [`EncoderBackend::Cuda`] creates its
/// private non-blocking stream (`cudaStreamCreateWithPriority`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CudaStreamPriority {
    /// Numerical least priority (`least_priority` from `cudaDeviceGetStreamPriorityRange`),
    /// preventing video encoding kernels from delaying real-time inference or control
    /// streams on shared embedded GPUs.
    #[default]
    Lowest,
    /// Default CUDA priority (`0`, clamped within the device's supported priority range).
    Normal,
    /// Numerical greatest priority (`greatest_priority` from `cudaDeviceGetStreamPriorityRange`).
    Highest,
}

/// VUI color primaries, transfer characteristics, and YCbCr matrix coefficients
/// signaled in the H.264 Sequence Parameter Set (ITU-T H.264 Tables E-3..E-5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColorMatrix {
    /// SMPTE 170M / ITU-R BT.601-6 (`colour_primaries = 6, transfer = 6, matrix = 6`).
    #[default]
    Bt601,
    /// ITU-R BT.709-6 HD (`colour_primaries = 1, transfer = 1, matrix = 1`).
    Bt709,
    /// Unspecified / application-defined colorimetry (`colour_primaries = 2, transfer = 2, matrix = 2`).
    Unspecified,
}

/// VUI luma/chroma sample quantization range (`video_full_range_flag`, ITU-T H.264 §E.2.1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColorRange {
    /// Narrow / studio-swing levels (`Y in 16..=235`, `Cb/Cr in 16..=240`; `video_full_range_flag = 0`).
    #[default]
    Limited,
    /// Full-range / JFIF levels (`Y/Cb/Cr in 0..=255`; `video_full_range_flag = 1`).
    Full,
}

/// VUI colorimetry description written into the H.264 SPS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ColorDescription {
    /// YCbCr matrix / primaries / transfer curve.
    pub matrix: ColorMatrix,
    /// Sample quantization range (limited studio swing vs full `[0..=255]`).
    pub range: ColorRange,
}

impl ColorDescription {
    /// ITU-R BT.601 limited studio range (default; matches WebRTC `I420Buffer` conventions).
    pub const BT601_LIMITED: Self = Self {
        matrix: ColorMatrix::Bt601,
        range: ColorRange::Limited,
    };
    /// ITU-R BT.601 full `[0..=255]` range (matches JFIF / V4L2 MJPEG full-range `J420`).
    pub const BT601_FULL: Self = Self {
        matrix: ColorMatrix::Bt601,
        range: ColorRange::Full,
    };
    /// ITU-R BT.709 limited studio range (standard HD 720p/1080p video).
    pub const BT709_LIMITED: Self = Self {
        matrix: ColorMatrix::Bt709,
        range: ColorRange::Limited,
    };
    /// ITU-R BT.709 full `[0..=255]` range.
    pub const BT709_FULL: Self = Self {
        matrix: ColorMatrix::Bt709,
        range: ColorRange::Full,
    };
    /// Unspecified colorimetry with limited studio range.
    pub const UNSPECIFIED_LIMITED: Self = Self {
        matrix: ColorMatrix::Unspecified,
        range: ColorRange::Limited,
    };
    /// Unspecified colorimetry with full `[0..=255]` range.
    pub const UNSPECIFIED_FULL: Self = Self {
        matrix: ColorMatrix::Unspecified,
        range: ColorRange::Full,
    };

    /// Construct a [`ColorDescription`] from an explicit matrix and sample range.
    pub const fn new(matrix: ColorMatrix, range: ColorRange) -> Self {
        Self { matrix, range }
    }
}

impl Default for ColorDescription {
    fn default() -> Self {
        Self::BT601_LIMITED
    }
}

/// Macroblock `P_SKIP` / zero-residual SAD thresholds (`16x16` Luma = 256 samples,
/// `2 x 8x8` Chroma = 128 samples).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct SkipThresholds {
    /// Maximum `16x16` Luma SAD eligible for `P_SKIP` (`256` = `1.0` avg luma level/pixel).
    pub luma_sad: u32,
    /// Maximum combined `8x8` Cb + Cr SAD eligible for `P_SKIP` (`160` = `1.25` avg chroma level/sample).
    pub chroma_sad: u32,
}

impl SkipThresholds {
    /// Default camera-noise-tolerant `P_SKIP` preset (`luma_sad = 512`, `chroma_sad = 224`).
    pub const DEFAULT: Self = Self {
        luma_sad: 512,
        chroma_sad: 224,
    };

    /// Zero-tolerance `P_SKIP` preset (`luma_sad = 0, chroma_sad = 0`): macroblocks
    /// skip only on an exact `0`-SAD pixel match, preserving single-pixel glyph and
    /// cursor edits on synthetic UI, terminal, or screen-capture streams.
    pub const LOSSLESS: Self = Self {
        luma_sad: 0,
        chroma_sad: 0,
    };

    /// Construct explicit luma and chroma `P_SKIP` SAD thresholds.
    pub const fn new(luma_sad: u32, chroma_sad: u32) -> Self {
        Self {
            luma_sad,
            chroma_sad,
        }
    }
}

impl Default for SkipThresholds {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Automatic IDR keyframe scheduling policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum KeyframeSchedule {
    /// Emit an IDR keyframe every `interval` frames (`1..=`[`MAX_KEYFRAME_INTERVAL`]),
    /// staggered by `phase_offset` frames (reduced modulo `interval`) on startup,
    /// stream recovery, and forced/PLI keyframes so multi-camera transmitters spread
    /// periodic IDR refreshes across ticks instead of bursting simultaneously.
    Periodic {
        /// Periodic IDR keyframe interval in frames (`1..=3_600`).
        interval: u16,
        /// Deterministic startup and forced-keyframe phase offset in frames.
        phase_offset: u16,
    },
    /// Emit IDR keyframes only on stream start, resolution change, or explicit
    /// [`Encoder::request_keyframe`] / [`EncodeRequest::with_force_keyframe`]
    /// (standard WebRTC RTCP PLI/FIR mode, with an internal safety refresh before
    /// ITU-T H.264 `pic_order_cnt_type = 2` 31-bit `PicOrderCnt` wrap).
    OnDemand,
}

impl KeyframeSchedule {
    /// Default periodic IDR keyframe schedule (`interval = 30`, `phase_offset = 0`).
    pub const DEFAULT: Self = Self::Periodic {
        interval: 30,
        phase_offset: 0,
    };

    /// Construct a periodic IDR schedule (`interval` in `1..=3_600`, optional `phase_offset`).
    pub const fn periodic(interval: u16, phase_offset: u16) -> Self {
        Self::Periodic {
            interval,
            phase_offset,
        }
    }
}

impl Default for KeyframeSchedule {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Frame quantization and bitrate control mode for [`Encoder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RateControlMode {
    /// Fixed quantization parameter (`6..=50`) on every frame; leaky-bucket
    /// bitrate adaptation is disabled.
    ConstantQp {
        /// Fixed H.264 quantization parameter (`6..=50`).
        qp: u8,
    },
    /// Proportional leaky-bucket adaptive bitrate control adjusting frame QP
    /// within `min_qp..=max_qp` (`6 <= min_qp <= initial_qp <= max_qp <= 50`)
    /// toward `target_bitrate_bps` ([`MIN_TARGET_BITRATE_BPS`]..=[`MAX_TARGET_BITRATE_BPS`]).
    Bitrate {
        /// Target bitrate ceiling in bits per second (`32_000..=240_000_000`).
        target_bitrate_bps: u32,
        /// Initial quantization parameter (`min_qp..=max_qp`).
        initial_qp: u8,
        /// Minimum quantization parameter (`6..=max_qp`).
        min_qp: u8,
        /// Maximum quantization parameter (`min_qp..=50`).
        max_qp: u8,
    },
}

impl RateControlMode {
    /// Default leaky-bucket adaptive bitrate mode (`1.5 Mbps`, `initial_qp = 28`, `18..=42`).
    pub const DEFAULT_BITRATE: Self = Self::Bitrate {
        target_bitrate_bps: 1_500_000,
        initial_qp: 28,
        min_qp: 18,
        max_qp: 42,
    };

    /// Construct a constant-QP rate-control mode (`qp` in `6..=50`).
    pub const fn constant_qp(qp: u8) -> Self {
        Self::ConstantQp { qp }
    }

    /// Construct an adaptive leaky-bucket bitrate mode.
    pub const fn bitrate(target_bitrate_bps: u32, initial_qp: u8, min_qp: u8, max_qp: u8) -> Self {
        Self::Bitrate {
            target_bitrate_bps,
            initial_qp,
            min_qp,
            max_qp,
        }
    }
}

impl Default for RateControlMode {
    fn default() -> Self {
        Self::DEFAULT_BITRATE
    }
}

/// Validated configuration for [`Encoder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct EncoderConfig {
    /// Compute backend (`Simd` or `Cuda`).
    pub backend: EncoderBackend,
    /// Target CUDA device ordinal when `backend == EncoderBackend::Cuda` (default `0`).
    /// Scoped via RAII `cudaGetDevice` / `cudaSetDevice` around each CUDA operation so
    /// multi-GPU worker thread pools preserve the caller's thread-local CUDA device.
    pub cuda_device: u32,
    /// CUDA stream priority requested when `backend == EncoderBackend::Cuda`
    /// (default [`CudaStreamPriority::Lowest`]).
    pub cuda_stream_priority: CudaStreamPriority,
    /// VUI colorimetry and quantization range signaled in the H.264 SPS (default [`ColorDescription::BT601_LIMITED`]).
    pub color: ColorDescription,
    /// Macroblock rows per independent H.264 slice (`1..=256`; default `3`, giving
    /// `10` slices at 480p and `15` slices at 720p).
    pub slice_rows: u16,
    /// IDR keyframe scheduling policy (default `Periodic { interval: 30, phase_offset: 0 }`).
    pub keyframes: KeyframeSchedule,
    /// Frame quantization / bitrate control policy (default `1.5 Mbps`, `QP 28 in 18..=42`).
    pub rate_control: RateControlMode,
    /// Nominal stream frame rate ceiling in frames per second (`1..=120`; default `15`),
    /// used to select the stream's ITU-T H.264 SPS `level_idc` and initial bit budget.
    pub fps: u32,
    /// Full-pel integer motion search radius around `(0, 0)` / GMV / `MotionPrior` (`1..=64`; default `24`).
    pub search_range_px: i16,
    /// `P_SKIP` luma and chroma SAD thresholds.
    pub skip_thresholds: SkipThresholds,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl EncoderConfig {
    /// Return the default [`EncoderConfig`] (`Simd`, device `0`, `Lowest` CUDA stream priority,
    /// `BT601_LIMITED`, `slice_rows = 3`, `Periodic { interval: 30, phase_offset: 0 }`,
    /// `Bitrate { 1.5 Mbps, QP 28 in 18..=42 } @ 15 fps`).
    pub const fn new() -> Self {
        Self {
            backend: EncoderBackend::Simd,
            cuda_device: 0,
            cuda_stream_priority: CudaStreamPriority::Lowest,
            color: ColorDescription::BT601_LIMITED,
            slice_rows: 3,
            keyframes: KeyframeSchedule::DEFAULT,
            rate_control: RateControlMode::DEFAULT_BITRATE,
            fps: 15,
            search_range_px: 24,
            skip_thresholds: SkipThresholds::DEFAULT,
        }
    }

    /// Select the compute backend (`Simd` or `Cuda`).
    #[must_use]
    pub const fn with_backend(mut self, backend: EncoderBackend) -> Self {
        self.backend = backend;
        self
    }

    /// Select the CUDA device ordinal (`0`-indexed) used when `backend == EncoderBackend::Cuda`.
    #[must_use]
    pub const fn with_cuda_device(mut self, cuda_device: u32) -> Self {
        self.cuda_device = cuda_device;
        self
    }

    /// Select the CUDA non-blocking stream priority used when `backend == EncoderBackend::Cuda`.
    #[must_use]
    pub const fn with_cuda_stream_priority(
        mut self,
        cuda_stream_priority: CudaStreamPriority,
    ) -> Self {
        self.cuda_stream_priority = cuda_stream_priority;
        self
    }

    /// Configure SPS VUI colorimetry and luma/chroma range.
    #[must_use]
    pub const fn with_color(mut self, color: ColorDescription) -> Self {
        self.color = color;
        self
    }

    /// Set the number of macroblock rows per independent H.264 slice (`1..=256`, default `3`).
    ///
    /// On [`EncoderBackend::Cuda`], both IDR encoding and per-slice CAVLC/Annex-B bitpacking
    /// parallelize across slices (`2..=4` rows per slice keeps RTP NALs compact and fills GPU
    /// slice parallelism cleanly).
    #[must_use]
    pub const fn with_slice_rows(mut self, slice_rows: u16) -> Self {
        self.slice_rows = slice_rows;
        self
    }

    /// Set the [`KeyframeSchedule`] policy (`Periodic` or `OnDemand`).
    #[must_use]
    pub const fn with_keyframes(mut self, keyframes: KeyframeSchedule) -> Self {
        self.keyframes = keyframes;
        self
    }

    /// Configure periodic IDR keyframes every `keyframe_interval` frames (`1..=3_600`),
    /// preserving any existing `phase_offset`.
    #[must_use]
    pub const fn with_keyframe_interval(mut self, keyframe_interval: u16) -> Self {
        let phase_offset = match self.keyframes {
            KeyframeSchedule::Periodic { phase_offset, .. } => phase_offset,
            KeyframeSchedule::OnDemand => 0,
        };
        self.keyframes = KeyframeSchedule::Periodic {
            interval: keyframe_interval,
            phase_offset,
        };
        self
    }

    /// Set the deterministic startup and forced-IDR phase offset in frames (reduced modulo `interval`),
    /// preserving any existing periodic `interval` (or switching from [`KeyframeSchedule::OnDemand`]
    /// to `Periodic { interval: 30, phase_offset }`).
    #[must_use]
    pub const fn with_keyframe_phase_offset(mut self, keyframe_phase_offset: u16) -> Self {
        let interval = match self.keyframes {
            KeyframeSchedule::Periodic { interval, .. } => interval,
            KeyframeSchedule::OnDemand => 30,
        };
        self.keyframes = KeyframeSchedule::Periodic {
            interval,
            phase_offset: keyframe_phase_offset,
        };
        self
    }

    /// Emit IDR keyframes only on stream start, resolution change, or explicit keyframe requests.
    #[must_use]
    pub const fn with_keyframes_on_demand(mut self) -> Self {
        self.keyframes = KeyframeSchedule::OnDemand;
        self
    }

    /// Set the [`RateControlMode`] (`Bitrate` or `ConstantQp`).
    #[must_use]
    pub const fn with_rate_control(mut self, rate_control: RateControlMode) -> Self {
        self.rate_control = rate_control;
        self
    }

    /// Configure bounded adaptive-bitrate quantization parameters `(initial_qp, min_qp, max_qp)` (`6..=50`),
    /// preserving any existing `target_bitrate_bps` (or `1.5 Mbps` when switching from `ConstantQp`).
    #[must_use]
    pub const fn with_qp_bounds(mut self, initial_qp: u8, min_qp: u8, max_qp: u8) -> Self {
        let target_bitrate_bps = match self.rate_control {
            RateControlMode::Bitrate {
                target_bitrate_bps, ..
            } => target_bitrate_bps,
            RateControlMode::ConstantQp { .. } => 1_500_000,
        };
        self.rate_control = RateControlMode::Bitrate {
            target_bitrate_bps,
            initial_qp,
            min_qp,
            max_qp,
        };
        self
    }

    /// Select constant-QP mode (`RateControlMode::ConstantQp { qp }`, `qp` in `6..=50`).
    #[must_use]
    pub const fn with_constant_qp(mut self, qp: u8) -> Self {
        self.rate_control = RateControlMode::ConstantQp { qp };
        self
    }

    /// Configure adaptive bitrate control targeting `target_bitrate_bps` (`32_000..=240_000_000`),
    /// preserving existing QP bounds if already in [`RateControlMode::Bitrate`].
    #[must_use]
    pub const fn with_target_bitrate_bps(mut self, target_bitrate_bps: u32) -> Self {
        let (initial_qp, min_qp, max_qp) = match self.rate_control {
            RateControlMode::Bitrate {
                initial_qp,
                min_qp,
                max_qp,
                ..
            } => (initial_qp, min_qp, max_qp),
            RateControlMode::ConstantQp { .. } => (28, 18, 42),
        };
        self.rate_control = RateControlMode::Bitrate {
            target_bitrate_bps,
            initial_qp,
            min_qp,
            max_qp,
        };
        self
    }

    /// Set the nominal frame rate ceiling in frames per second (`1..=120`).
    #[must_use]
    pub const fn with_fps(mut self, fps: u32) -> Self {
        self.fps = fps;
        self
    }

    /// Set the full-pel integer motion search radius (`1..=64`).
    #[must_use]
    pub const fn with_search_range_px(mut self, search_range_px: i16) -> Self {
        self.search_range_px = search_range_px;
        self
    }

    /// Set the luma and chroma `P_SKIP` SAD thresholds.
    #[must_use]
    pub const fn with_skip_thresholds(mut self, skip_thresholds: SkipThresholds) -> Self {
        self.skip_thresholds = skip_thresholds;
        self
    }

    #[inline]
    const fn configured_min_bitrate_bps(&self) -> u32 {
        match self.rate_control {
            RateControlMode::Bitrate {
                target_bitrate_bps, ..
            } => target_bitrate_bps,
            RateControlMode::ConstantQp { .. } => 0,
        }
    }

    #[inline]
    fn select_h264_level(&self, width: u32, height: u32) -> Option<H264Level> {
        if self.fps == 0 || self.fps > MAX_FPS || !dimensions_are_valid(width, height) {
            return None;
        }
        select_level(
            width.div_ceil(16),
            height.div_ceil(16),
            self.fps,
            self.configured_min_bitrate_bps(),
        )
    }

    /// Compute the ITU-T H.264 `level_idc` (`31` = Level 3.1 up to `52` = Level 5.2) that
    /// [`Encoder`] will negotiate for `(width, height)` under this configuration,
    /// or `None` if `self` fails [`Self::validate`] or `(width, height)` exceeds Level 5.2.
    pub fn level_idc_for(&self, width: u32, height: u32) -> Option<u8> {
        self.validate().ok()?;
        Some(self.select_h264_level(width, height)?.idc())
    }

    /// Compute the RFC 6381 codec string (e.g. `"avc1.42E01F"` at 720p@30, `"avc1.42E028"` at 1080p@30)
    /// that [`Encoder`] will negotiate for `(width, height)` under this configuration,
    /// or `None` if `self` fails [`Self::validate`] or `(width, height)` exceeds ITU-T H.264 Level 5.2.
    pub fn rfc6381_codec_for(&self, width: u32, height: u32) -> Option<&'static str> {
        self.validate().ok()?;
        Some(self.select_h264_level(width, height)?.rfc6381_codec())
    }

    /// Build the ISO/IEC 14496-15 §5.3.3.1 `AVCDecoderConfigurationRecord` (`avcC`, 4-byte NAL
    /// length size) for `(width, height)` ahead of the first frame, suitable for initializing
    /// MP4 `avcC` boxes, Matroska `CodecPrivate`, or W3C WebCodecs `VideoDecoderConfig.description`
    /// at container/track creation time. Returns `None` if `self` fails [`Self::validate`] or
    /// `(width, height)` exceeds ITU-T H.264 Level 5.2.
    pub fn avcc_description_for(&self, width: u32, height: u32) -> Option<Vec<u8>> {
        self.validate().ok()?;
        let level = self.select_h264_level(width, height)?;
        let sps = encode_sps_nal(width, height, level, self.color);
        let pps = encode_pps_nal();
        Some(encode_avcc_record(&sps, &pps))
    }

    /// Validate all configuration invariants before constructing an encoder.
    pub fn validate(&self) -> Result<(), Error> {
        if self.backend == EncoderBackend::Cuda && !EncoderBackend::cuda_compiled() {
            return Err(Error::InvalidConfig(
                "EncoderBackend::Cuda requested, but `nano-h264` was built without feature `cuda`"
                    .into(),
            ));
        }
        if i32::try_from(self.cuda_device).is_err() {
            return Err(Error::InvalidConfig(format!(
                "cuda_device ({}) must fit in 0..={}",
                self.cuda_device,
                i32::MAX
            )));
        }
        if self.slice_rows == 0 || self.slice_rows > MAX_SLICE_ROWS {
            return Err(Error::InvalidConfig(format!(
                "slice_rows ({}) must be in 1..={MAX_SLICE_ROWS}",
                self.slice_rows
            )));
        }
        match self.keyframes {
            KeyframeSchedule::Periodic { interval, .. } => {
                if interval == 0 || interval > MAX_KEYFRAME_INTERVAL {
                    return Err(Error::InvalidConfig(format!(
                        "keyframe interval ({interval}) must be in 1..={MAX_KEYFRAME_INTERVAL}"
                    )));
                }
            }
            KeyframeSchedule::OnDemand => {}
        }
        match self.rate_control {
            RateControlMode::ConstantQp { qp } => {
                if !(MIN_QP..=MAX_QP).contains(&qp) {
                    return Err(Error::InvalidConfig(format!(
                        "constant qp ({qp}) must be in {MIN_QP}..={MAX_QP}"
                    )));
                }
            }
            RateControlMode::Bitrate {
                target_bitrate_bps,
                initial_qp,
                min_qp,
                max_qp,
            } => {
                if min_qp < MIN_QP || max_qp > MAX_QP || min_qp > max_qp {
                    return Err(Error::InvalidConfig(format!(
                        "invalid QP range {min_qp}..={max_qp} (require {MIN_QP} <= min_qp <= max_qp <= {MAX_QP})"
                    )));
                }
                if initial_qp < min_qp || initial_qp > max_qp {
                    return Err(Error::InvalidConfig(format!(
                        "initial_qp ({initial_qp}) must lie within min_qp..=max_qp ({min_qp}..={max_qp})"
                    )));
                }
                if !(MIN_TARGET_BITRATE_BPS..=MAX_TARGET_BITRATE_BPS).contains(&target_bitrate_bps)
                {
                    return Err(Error::InvalidConfig(format!(
                        "target_bitrate_bps ({target_bitrate_bps}) must be in {MIN_TARGET_BITRATE_BPS}..={MAX_TARGET_BITRATE_BPS}"
                    )));
                }
            }
        }
        if self.fps == 0 || self.fps > MAX_FPS {
            return Err(Error::InvalidConfig(format!(
                "fps ({}) must be in 1..={MAX_FPS}",
                self.fps
            )));
        }
        if self.search_range_px < 1 || self.search_range_px > MAX_SEARCH_RANGE_PX {
            return Err(Error::InvalidConfig(format!(
                "search_range_px ({}) must be in 1..={MAX_SEARCH_RANGE_PX}",
                self.search_range_px
            )));
        }
        Ok(())
    }
}

#[inline]
const fn dimensions_are_valid(width: u32, height: u32) -> bool {
    width >= 2
        && height >= 2
        && width % 2 == 0
        && height % 2 == 0
        && width <= MAX_DIMENSION
        && height <= MAX_DIMENSION
}

#[inline]
fn validate_dimensions(width: u32, height: u32) -> Result<(), Error> {
    if !dimensions_are_valid(width, height) {
        return Err(Error::InvalidFrame(format!(
            "I420 dimensions must be even and in 2..={MAX_DIMENSION} (got {width}x{height})"
        )));
    }
    Ok(())
}

#[inline]
fn wrap_angle_rad(delta: f64) -> f64 {
    (delta + PI).rem_euclid(2.0 * PI) - PI
}

#[inline]
const fn clamp_legal_mv_px(dx: i16, dy: i16) -> (i16, i16) {
    let cx = if dx < MIN_MV_X_PX {
        MIN_MV_X_PX
    } else if dx > MAX_MV_X_PX {
        MAX_MV_X_PX
    } else {
        dx
    };
    let cy = if dy < MIN_MV_Y_PX {
        MIN_MV_Y_PX
    } else if dy > MAX_MV_Y_PX {
        MAX_MV_Y_PX
    } else {
        dy
    };
    (cx, cy)
}

/// Optional external sensor-fusion motion prior (`ref(x + dx, y + dy) ≈ cur(x, y)`),
/// such as high-rate IMU gyro yaw/pitch displacement between camera exposures.
///
/// Sealed so every constructed [`MotionPrior`] is guaranteed to lie within the
/// encoder's legal H.264 VUI motion-vector window (`[-512..=511]` horizontal,
/// `[-128..=127]` vertical luma pixels).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct MotionPrior {
    global_mv_px: Option<(i16, i16)>,
}

impl MotionPrior {
    /// Empty motion prior (rely solely on luma 1D projection + local diamond search).
    pub const NONE: Self = Self { global_mv_px: None };

    /// Return the validated full-frame integer luma displacement `(dx, dy)`
    /// (`ref(x + dx, y + dy) ≈ cur(x, y)`), if present.
    pub const fn global_mv_px(self) -> Option<(i16, i16)> {
        self.global_mv_px
    }

    /// Construct a [`MotionPrior`] from a predicted full-frame integer luma pixel displacement
    /// `(dx, dy)` (`ref(x + dx, y + dy) ≈ cur(x, y)`), clamped to the encoder's legal H.264
    /// VUI motion-vector window (`[-512..=511]` horizontal, `[-128..=127]` vertical).
    pub const fn from_pixels(dx: i16, dy: i16) -> Self {
        Self {
            global_mv_px: Some(clamp_legal_mv_px(dx, dy)),
        }
    }

    /// Construct a [`MotionPrior`] from an optional pixel displacement `(dx, dy)`.
    pub const fn from_optional_pixels(mv_px: Option<(i16, i16)>) -> Self {
        match mv_px {
            Some((dx, dy)) => Self::from_pixels(dx, dy),
            None => Self::NONE,
        }
    }

    /// Predict integer horizontal luma displacement `(dx, 0)` on an upright equirectangular
    /// panoramic stream from its angular focal scale `horizontal_fx_px_per_rad` (`px / rad`)
    /// and yaw change `delta_yaw_rad` (`+CCW` about `+Z` up / camera pan left sweeps image
    /// features right by `+fx * delta_yaw`, so `cur(x)` matches `ref(x - fx * delta_yaw)`).
    ///
    /// Returns [`Self::NONE`] if inputs are non-finite, `horizontal_fx_px_per_rad <= 0`,
    /// `max_abs_px < 1`, or `|dx| > max_abs_px`.
    pub fn from_equirectangular_yaw_delta(
        horizontal_fx_px_per_rad: f64,
        delta_yaw_rad: f64,
        max_abs_px: i16,
    ) -> Self {
        Self::from_equirectangular_delta(
            horizontal_fx_px_per_rad,
            0.0,
            delta_yaw_rad,
            0.0,
            max_abs_px,
        )
    }

    /// Predict integer 2D luma displacement `(dx, dy)` on an equirectangular camera from
    /// horizontal/vertical angular focal scales (`px / rad`; pass `0.0` for an unused axis)
    /// and angular changes `(delta_yaw_rad, delta_pitch_rad)`.
    ///
    /// Sign conventions (`x` right, `y` down in image coordinates):
    /// - `+delta_yaw_rad`: camera pan left (`+CCW` about `+Z` up) -> `dx = -round(fx * delta_yaw)`.
    /// - `+delta_pitch_rad`: camera tilt up (nose-up elevation; note right-handed FLU `+pitch`
    ///   about `+Y` left is nose-down, so pass `-delta_pitch_flu`) -> `dy = -round(fy * delta_pitch)`.
    ///
    /// Returns [`Self::NONE`] if inputs are non-finite, both focal scales are `<= 0`,
    /// `max_abs_px < 1`, or either axis exceeds `max_abs_px`.
    pub fn from_equirectangular_delta(
        fx_px_per_rad: f64,
        fy_px_per_rad: f64,
        delta_yaw_rad: f64,
        delta_pitch_rad: f64,
        max_abs_px: i16,
    ) -> Self {
        if !(fx_px_per_rad.is_finite()
            && fy_px_per_rad.is_finite()
            && delta_yaw_rad.is_finite()
            && delta_pitch_rad.is_finite())
            || fx_px_per_rad < 0.0
            || fy_px_per_rad < 0.0
            || (fx_px_per_rad <= 0.0 && fy_px_per_rad <= 0.0)
            || max_abs_px < 1
        {
            return Self::NONE;
        }
        let max_f = f64::from(max_abs_px);
        let dx_f = if fx_px_per_rad > 0.0 {
            -fx_px_per_rad * wrap_angle_rad(delta_yaw_rad)
        } else {
            0.0
        };
        let dy_f = if fy_px_per_rad > 0.0 {
            -fy_px_per_rad * wrap_angle_rad(delta_pitch_rad)
        } else {
            0.0
        };
        let dx_r = dx_f.round();
        let dy_r = dy_f.round();
        if !(dx_f.abs() <= max_f
            && dy_f.abs() <= max_f
            && (f64::from(MIN_MV_X_PX)..=f64::from(MAX_MV_X_PX)).contains(&dx_r)
            && (f64::from(MIN_MV_Y_PX)..=f64::from(MAX_MV_Y_PX)).contains(&dy_r))
        {
            return Self::NONE;
        }
        Self::from_pixels(dx_r as i16, dy_r as i16)
    }

    /// Predict principal-point integer 2D luma displacement `(dx, dy)` on a rectilinear
    /// pinhole camera (`fx_px, fy_px`) under pure camera yaw/pitch rotation:
    /// - `+delta_yaw_rad` (pan left / `+CCW` about `+Z` up) -> `dx = -round(fx_px * tan(delta_yaw_rad))`
    /// - `+delta_pitch_rad` (tilt up / nose-up elevation; pass `-delta_pitch_flu` for FLU `+Y` pitch)
    ///   -> `dy = -round(fy_px * tan(delta_pitch_rad))`.
    ///
    /// Returns [`Self::NONE`] if inputs are non-finite, focal lengths are `<= 0`,
    /// rotation exceeds `60 deg` (`pi / 3`, where perspective distortion dominates global
    /// translation), or displacement exceeds `max_abs_px` or the VUI motion-vector window.
    pub fn from_pinhole_angular_delta(
        fx_px: f64,
        fy_px: f64,
        delta_yaw_rad: f64,
        delta_pitch_rad: f64,
        max_abs_px: i16,
    ) -> Self {
        if !(fx_px.is_finite()
            && fy_px.is_finite()
            && fx_px > 0.0
            && fy_px > 0.0
            && delta_yaw_rad.is_finite()
            && delta_pitch_rad.is_finite())
            || max_abs_px < 1
        {
            return Self::NONE;
        }
        let dyaw = wrap_angle_rad(delta_yaw_rad);
        let dpitch = wrap_angle_rad(delta_pitch_rad);
        let max_angle = PI / 3.0;
        if dyaw.abs() >= max_angle || dpitch.abs() >= max_angle {
            return Self::NONE;
        }
        let max_f = f64::from(max_abs_px);
        let dx_f = -fx_px * dyaw.tan();
        let dy_f = -fy_px * dpitch.tan();
        let dx_r = dx_f.round();
        let dy_r = dy_f.round();
        if !(dx_f.abs() <= max_f
            && dy_f.abs() <= max_f
            && (f64::from(MIN_MV_X_PX)..=f64::from(MAX_MV_X_PX)).contains(&dx_r)
            && (f64::from(MIN_MV_Y_PX)..=f64::from(MAX_MV_Y_PX)).contains(&dy_r))
        {
            return Self::NONE;
        }
        Self::from_pixels(dx_r as i16, dy_r as i16)
    }
}

/// Dynamic WebRTC / transport rate-control update.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct RateControlTarget {
    /// Requested target bitrate in bits per second.
    pub target_bitrate_bps: u64,
    /// Requested frame rate in frames per second.
    pub framerate_fps: f64,
}

impl RateControlTarget {
    /// Construct a [`RateControlTarget`] from bitrate (bps) and frame rate (fps).
    pub const fn new(target_bitrate_bps: u64, framerate_fps: f64) -> Self {
        Self {
            target_bitrate_bps,
            framerate_fps,
        }
    }
}

/// Borrowed planar 4:2:0 (`I420`) input picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct I420Planes<'a> {
    /// Luma (`Y`) plane slice (`>= (height - 1) * y_stride + width` bytes).
    pub y: &'a [u8],
    /// Luma row stride in bytes (`>= width`).
    pub y_stride: usize,
    /// Blue-difference chroma (`Cb` / `U`) plane slice.
    pub u: &'a [u8],
    /// `U` row stride in bytes (`>= width / 2`).
    pub u_stride: usize,
    /// Red-difference chroma (`Cr` / `V`) plane slice.
    pub v: &'a [u8],
    /// `V` row stride in bytes (`>= width / 2`).
    pub v_stride: usize,
    /// Picture width in luma pixels (even, `2..=4096`).
    pub width: u32,
    /// Picture height in luma pixels (even, `2..=4096`).
    pub height: u32,
}

impl<'a> I420Planes<'a> {
    /// Construct [`I420Planes`] with explicit per-plane row strides.
    #[allow(clippy::too_many_arguments)]
    pub const fn strided(
        width: u32,
        height: u32,
        y: &'a [u8],
        y_stride: usize,
        u: &'a [u8],
        u_stride: usize,
        v: &'a [u8],
        v_stride: usize,
    ) -> Self {
        Self {
            y,
            y_stride,
            u,
            u_stride,
            v,
            v_stride,
            width,
            height,
        }
    }

    /// Construct tightly packed [`I420Planes`] (`y_stride == width`, `u_stride == v_stride == width / 2`).
    pub const fn contiguous(
        width: u32,
        height: u32,
        y: &'a [u8],
        u: &'a [u8],
        v: &'a [u8],
    ) -> Self {
        let w = width as usize;
        Self {
            y,
            y_stride: w,
            u,
            u_stride: w / 2,
            v,
            v_stride: w / 2,
            width,
            height,
        }
    }

    /// Split a single tightly packed `I420` (`YUV420p`) buffer (`width * height * 3 / 2` bytes)
    /// into validated [`I420Planes`] with zero copies.
    pub fn from_packed_i420(width: u32, height: u32, packed: &'a [u8]) -> Result<Self, Error> {
        validate_dimensions(width, height)?;
        let luma_len = (width as usize) * (height as usize);
        let chroma_len = luma_len / 4;
        let total = luma_len + 2 * chroma_len;
        if packed.len() < total {
            return Err(Error::InvalidFrame(format!(
                "packed I420 buffer too short for {width}x{height}: got {} bytes, need {total}",
                packed.len()
            )));
        }
        let (y, uv) = packed.split_at(luma_len);
        let (u, rest) = uv.split_at(chroma_len);
        let v = &rest[..chroma_len];
        Ok(Self::contiguous(width, height, y, u, v))
    }

    /// Validate dimensions, strides, and plane slice lengths.
    pub fn validate(&self) -> Result<(), Error> {
        validate_dimensions(self.width, self.height)?;
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w / 2;
        let ch = h / 2;
        if self.y_stride < w || self.u_stride < cw || self.v_stride < cw {
            return Err(Error::InvalidFrame(format!(
                "I420 plane strides ({}, {}, {}) smaller than picture {}x{}",
                self.y_stride, self.u_stride, self.v_stride, w, h
            )));
        }
        let checked_plane_len = |rows: usize, stride: usize, row_width: usize| -> Option<usize> {
            rows.checked_sub(1)?
                .checked_mul(stride)?
                .checked_add(row_width)
        };
        let (Some(req_y), Some(req_u), Some(req_v)) = (
            checked_plane_len(h, self.y_stride, w),
            checked_plane_len(ch, self.u_stride, cw),
            checked_plane_len(ch, self.v_stride, cw),
        ) else {
            return Err(Error::InvalidFrame(format!(
                "I420 plane stride arithmetic overflowed for {}x{} (strides {}, {}, {})",
                w, h, self.y_stride, self.u_stride, self.v_stride
            )));
        };
        if self.y.len() < req_y || self.u.len() < req_u || self.v.len() < req_v {
            return Err(Error::InvalidFrame(format!(
                "I420 plane buffers ({}, {}, {}) shorter than required ({req_y}, {req_u}, {req_v})",
                self.y.len(),
                self.u.len(),
                self.v.len()
            )));
        }
        Ok(())
    }
}

/// Per-frame encode request.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct EncodeRequest<'a> {
    /// Input `I420` picture planes.
    pub planes: I420Planes<'a>,
    /// Force an immediate IDR keyframe (e.g. RTCP PLI/FIR or Dynacast resume).
    pub force_keyframe: bool,
    /// Optional external motion prior (e.g. IMU yaw/pitch displacement).
    pub motion_prior: MotionPrior,
    /// Optional dynamic rate-control update from WebRTC `EncodedRateControl`.
    pub rate_control: Option<RateControlTarget>,
}

impl<'a> EncodeRequest<'a> {
    /// Create a default [`EncodeRequest`] for `planes` (`force_keyframe = false`,
    /// `motion_prior = MotionPrior::NONE`, `rate_control = None`).
    pub const fn new(planes: I420Planes<'a>) -> Self {
        Self {
            planes,
            force_keyframe: false,
            motion_prior: MotionPrior::NONE,
            rate_control: None,
        }
    }

    /// Force an immediate IDR keyframe when `force_keyframe` is `true`.
    #[must_use]
    pub const fn with_force_keyframe(mut self, force_keyframe: bool) -> Self {
        self.force_keyframe = force_keyframe;
        self
    }

    /// Supply an external sensor-fusion [`MotionPrior`].
    #[must_use]
    pub const fn with_motion_prior(mut self, motion_prior: MotionPrior) -> Self {
        self.motion_prior = motion_prior;
        self
    }

    /// Supply a dynamic transport [`RateControlTarget`] (applied when the encoder is
    /// configured in [`RateControlMode::Bitrate`]; ignored in [`RateControlMode::ConstantQp`]).
    #[must_use]
    pub const fn with_rate_control(mut self, rate_control: Option<RateControlTarget>) -> Self {
        self.rate_control = rate_control;
        self
    }

    /// Extract the picture-independent [`FrameOptions`] from this request.
    #[must_use]
    pub const fn options(&self) -> FrameOptions {
        FrameOptions {
            force_keyframe: self.force_keyframe,
            motion_prior: self.motion_prior,
            rate_control: self.rate_control,
        }
    }
}

/// Picture-independent per-frame encode options passed to
/// [`Encoder::encode_planar_bands`] and
/// [`Encoder::try_encode_planar_bands`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct FrameOptions {
    /// Force an immediate IDR keyframe (e.g. RTCP PLI/FIR or Dynacast resume).
    pub force_keyframe: bool,
    /// Optional external sensor-fusion motion prior (e.g. IMU yaw/pitch displacement).
    pub motion_prior: MotionPrior,
    /// Optional dynamic rate-control update from WebRTC `EncodedRateControl`.
    pub rate_control: Option<RateControlTarget>,
}

impl FrameOptions {
    /// Default per-frame options (`force_keyframe = false`, `motion_prior = NONE`, `rate_control = None`).
    pub const fn new() -> Self {
        Self {
            force_keyframe: false,
            motion_prior: MotionPrior::NONE,
            rate_control: None,
        }
    }

    /// Force an immediate IDR keyframe when `force_keyframe` is `true`.
    #[must_use]
    pub const fn with_force_keyframe(mut self, force_keyframe: bool) -> Self {
        self.force_keyframe = force_keyframe;
        self
    }

    /// Supply an external sensor-fusion [`MotionPrior`].
    #[must_use]
    pub const fn with_motion_prior(mut self, motion_prior: MotionPrior) -> Self {
        self.motion_prior = motion_prior;
        self
    }

    /// Supply a dynamic transport [`RateControlTarget`] (applied when the encoder is
    /// configured in [`RateControlMode::Bitrate`]; ignored in [`RateControlMode::ConstantQp`]).
    #[must_use]
    pub const fn with_rate_control(mut self, rate_control: Option<RateControlTarget>) -> Self {
        self.rate_control = rate_control;
        self
    }
}

/// Mutable strided `I420` horizontal strip passed to the caller closure of
/// [`Encoder::encode_planar_bands`] and
/// [`Encoder::try_encode_planar_bands`].
///
/// Covers luma rows `y_offset()..y_offset() + rows()` (`width()` pixels wide,
/// `y_stride() >= width() as usize`, `y.len() == rows() as usize * y_stride()`) and
/// `4:2:0` chroma rows `chroma_y_offset()..chroma_y_offset() + chroma_rows()`
/// (`chroma_width()` samples wide, `u.len() == chroma_rows() as usize * u_stride()`,
/// `v.len() == chroma_rows() as usize * v_stride()`). Both `y_offset()` and `rows()`
/// are always even, and `y_offset()` is a multiple of `16`.
///
/// The plane slices `y`, `u`, and `v` are public fields so callers can split-borrow
/// `&mut band.y`, `&mut band.u`, and `&mut band.v` simultaneously into third-party
/// color-conversion libraries (`yuv`, `libyuv`, `ffmpeg`), while geometry and strides
/// remain read-only getters so callbacks cannot desynchronize band dimensions.
#[derive(Debug)]
#[non_exhaustive]
pub struct PlanarBandMut<'a> {
    width: u32,
    y_offset: u32,
    rows: u32,
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    /// Destination luma (`Y`) plane slice (`rows() as usize * y_stride()` bytes).
    pub y: &'a mut [u8],
    /// Destination `Cb` (`U`) plane slice (`chroma_rows() as usize * u_stride()` bytes).
    pub u: &'a mut [u8],
    /// Destination `Cr` (`V`) plane slice (`chroma_rows() as usize * v_stride()` bytes).
    pub v: &'a mut [u8],
}

impl PlanarBandMut<'_> {
    /// Picture width in luma pixels (even, `2..=`[`MAX_DIMENSION`]).
    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Starting luma row index of this band within the frame (`0..height`, multiple of `16`).
    #[inline]
    pub const fn y_offset(&self) -> u32 {
        self.y_offset
    }

    /// Number of luma rows in this band (even, `2..=height - y_offset()`).
    #[inline]
    pub const fn rows(&self) -> u32 {
        self.rows
    }

    /// Chroma (`Cb`/`Cr`) width in samples (`width() / 2`).
    #[inline]
    pub const fn chroma_width(&self) -> u32 {
        self.width / 2
    }

    /// Starting `4:2:0` chroma row index of this band within the frame (`y_offset() / 2`).
    #[inline]
    pub const fn chroma_y_offset(&self) -> u32 {
        self.y_offset / 2
    }

    /// Number of `4:2:0` chroma rows in this band (`rows() / 2`).
    #[inline]
    pub const fn chroma_rows(&self) -> u32 {
        self.rows / 2
    }

    /// Destination luma (`Y`) row stride in bytes (`>= width() as usize`).
    #[inline]
    pub const fn y_stride(&self) -> usize {
        self.y_stride
    }

    /// Destination `Cb` (`U`) row stride in bytes (`>= chroma_width() as usize`).
    #[inline]
    pub const fn u_stride(&self) -> usize {
        self.u_stride
    }

    /// Destination `Cr` (`V`) row stride in bytes (`>= chroma_width() as usize`).
    #[inline]
    pub const fn v_stride(&self) -> usize {
        self.v_stride
    }
}

/// Error returned by [`Encoder::try_encode_planar_bands`], distinguishing
/// codec/session errors from caller staging callback errors without requiring the
/// caller's error type `E` to implement `From<Error>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BandEncodeError<E> {
    /// Encoder session setup, frame geometry validation, or CUDA execution failed.
    Encode(Error),
    /// Caller's `fill_band` staging callback returned an error.
    Stage(E),
}

impl<E> From<Error> for BandEncodeError<E> {
    fn from(err: Error) -> Self {
        Self::Encode(err)
    }
}

impl<E> BandEncodeError<E> {
    /// Collapse into `E` when the caller's unified error type implements `From<Error>`
    /// (such as `anyhow::Error` or `Box<dyn std::error::Error + Send + Sync>`).
    pub fn into_inner(self) -> E
    where
        E: From<Error>,
    {
        match self {
            Self::Encode(err) => E::from(err),
            Self::Stage(err) => err,
        }
    }
}

impl<E: fmt::Display> fmt::Display for BandEncodeError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Encode(err) => fmt::Display::fmt(err, f),
            Self::Stage(err) => write!(f, "planar band staging failed: {err}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for BandEncodeError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Encode(err) => Some(err),
            Self::Stage(err) => Some(err),
        }
    }
}

/// Per-frame macroblock mode breakdown for diagnostics and benchmarking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct FrameEncodeStats {
    /// Macroblocks coded as 1-token `P_SKIP` runs (§8.4.1.1).
    pub p_skip_mbs: u32,
    /// Macroblocks coded as `P_L0_16x16` inter blocks.
    pub p_inter_mbs: u32,
    /// Macroblocks coded as `I_16x16` intra blocks.
    pub intra_mbs: u32,
    /// Macroblocks coded via lossless `I_PCM` safety fallback (§7.3.5).
    pub ipcm_mbs: u32,
}

impl FrameEncodeStats {
    /// Total macroblocks encoded in this picture.
    pub const fn total_mbs(&self) -> u32 {
        self.p_skip_mbs + self.p_inter_mbs + self.intra_mbs + self.ipcm_mbs
    }
}

/// Zero-copy iterator over start-code-free escaped NAL units in an [`EncodedAccessUnit`].
#[derive(Clone, Debug)]
pub struct NalUnits<'a> {
    annex_b: &'a [u8],
    ranges: std::slice::Iter<'a, (usize, usize)>,
}

impl<'a> Iterator for NalUnits<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<Self::Item> {
        let &(start, end) = self.ranges.next()?;
        Some(&self.annex_b[start..end])
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.ranges.size_hint()
    }
}

impl ExactSizeIterator for NalUnits<'_> {}

impl DoubleEndedIterator for NalUnits<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        let &(start, end) = self.ranges.next_back()?;
        Some(&self.annex_b[start..end])
    }
}

impl FusedIterator for NalUnits<'_> {}

/// Encoded H.264 access unit borrowing the encoder's internal output buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncodedAccessUnit<'a> {
    /// Complete Annex-B access unit (`0x00000001`-prefixed SPS + PPS + IDR slices on keyframes;
    /// P slices on delta frames), suitable directly for WebRTC, RTP, and raw `.h264` streams.
    pub annex_b: &'a [u8],
    nal_ranges: &'a [(usize, usize)],
    sps_nal: &'a [u8],
    pps_nal: &'a [u8],
    level: H264Level,
    /// `true` if this access unit is an Instantaneous Decoding Refresh (IDR) keyframe.
    pub is_keyframe: bool,
    /// Frame quantization parameter (`6..=50`) used to encode this picture.
    pub qp: u8,
    /// Estimated full-frame integer luma motion vector `(dx, dy)` (`(0, 0)` on IDR frames).
    pub global_mv_px: (i16, i16),
    /// Per-macroblock coding mode counts.
    pub stats: FrameEncodeStats,
}

impl<'a> EncodedAccessUnit<'a> {
    /// Zero-copy iterator over every start-code-free escaped NAL unit in wire order
    /// (SPS, PPS, and IDR slices on keyframes; P slices on delta frames), suitable for
    /// RFC 6184 RTP packetizers without re-scanning start codes.
    pub fn nal_units(&self) -> NalUnits<'a> {
        NalUnits {
            annex_b: self.annex_b,
            ranges: self.nal_ranges.iter(),
        }
    }

    /// Active start-code-free Sequence Parameter Set (SPS) NAL (`nal_unit_type == 7`).
    pub const fn sps_nal(&self) -> &'a [u8] {
        self.sps_nal
    }

    /// Active start-code-free Picture Parameter Set (PPS) NAL (`nal_unit_type == 8`).
    pub const fn pps_nal(&self) -> &'a [u8] {
        self.pps_nal
    }

    /// Active ITU-T H.264 `level_idc` (`31` = Level 3.1 up to `52` = Level 5.2).
    pub const fn level_idc(&self) -> u8 {
        self.level.idc()
    }

    /// Active RFC 6381 codec identifier (e.g. `"avc1.42E01F"`), suitable for W3C WebCodecs
    /// `VideoDecoderConfig.codec` and MP4 / HLS / DASH manifests.
    pub const fn rfc6381_codec(&self) -> &'static str {
        self.level.rfc6381_codec()
    }

    /// Build the ISO/IEC 14496-15 §5.3.3.1 `AVCDecoderConfigurationRecord` (`avcC`)
    /// matching this picture's SPS and PPS (4-byte NAL length size), suitable for
    /// W3C WebCodecs `VideoDecoderConfig.description`, MP4 `avcC` boxes, and Matroska `CodecPrivate`.
    pub fn avcc_description(&self) -> Vec<u8> {
        encode_avcc_record(self.sps_nal, self.pps_nal)
    }

    /// Append this frame as an ISO/IEC 14496-15 `avc1` / W3C WebCodecs `avc`-format sample
    /// into `out`: 4-byte big-endian length-prefixed VCL slice NALs (`nal_unit_type != 7 && != 8`,
    /// since `avc1` carries SPS/PPS out-of-band in [`Self::avcc_description`]).
    pub fn write_avcc_sample(&self, out: &mut Vec<u8>) {
        let needed: usize = self
            .nal_units()
            .filter(|nal| !matches!(nal.first().copied().unwrap_or(0) & 0x1F, 7 | 8))
            .map(|nal| 4 + nal.len())
            .sum();
        out.reserve(needed);
        for nal in self.nal_units() {
            let nal_type = nal.first().copied().unwrap_or(0) & 0x1F;
            if nal_type == 7 || nal_type == 8 {
                continue;
            }
            let len = u32::try_from(nal.len()).expect("NAL unit fits in u32");
            out.extend_from_slice(&len.to_be_bytes());
            out.extend_from_slice(nal);
        }
    }
}

/// Errors returned by [`Encoder`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// Configuration failed validation before encoding started.
    InvalidConfig(String),
    /// Input frame dimensions, strides, or buffer sizes failed validation.
    InvalidFrame(String),
    /// CUDA runtime initialization, memory mapping, or kernel execution failed.
    CudaError(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid nano-h264 config: {msg}"),
            Self::InvalidFrame(msg) => write!(f, "invalid I420 frame: {msg}"),
            Self::CudaError(msg) => write!(f, "nano-h264 CUDA error: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

struct SimdSession {
    cur_padded: PaddedFrame,
    prev_ref: PaddedFrame,
    next_ref: PaddedFrame,
    intra_mbs: Vec<AnalyzedIntraMb>,
    inter_headers: Vec<AnalyzedInterMbHeader>,
    inter_coeffs: Vec<AnalyzedInterMbCoeffs>,
    cur_row_proj: Vec<u32>,
    cur_col_proj: Vec<u32>,
    prev_row_proj: Vec<u32>,
    prev_col_proj: Vec<u32>,
    cur_thumb_4x: Vec<u8>,
    prev_thumb_4x: Vec<u8>,
}

#[cfg(feature = "cuda")]
struct CudaBandScratch {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

enum BackendSession {
    Simd(Box<SimdSession>),
    #[cfg(feature = "cuda")]
    Cuda {
        session: cuda::CudaSession,
        band_scratch: CudaBandScratch,
    },
}

/// Explicit reference-picture and slice-header sequence state machine.
/// Transitions commit only after macroblock analysis succeeds, and backend
/// failures immediately invalidate back to [`Self::NeedsIdr`] so half-updated
/// reference chains are unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReferenceChain {
    NeedsIdr {
        next_idr_pic_id: u16,
    },
    Tracking {
        frame_num_mod16: u8,
        next_idr_pic_id: u16,
        frames_since_idr: u32,
    },
}

impl ReferenceChain {
    const fn next_idr_pic_id(self) -> u16 {
        match self {
            Self::NeedsIdr { next_idr_pic_id }
            | Self::Tracking {
                next_idr_pic_id, ..
            } => next_idr_pic_id,
        }
    }

    fn invalidate(&mut self) {
        *self = Self::NeedsIdr {
            next_idr_pic_id: self.next_idr_pic_id(),
        };
    }
}

/// Resolution-bound encoder state. Replaced atomically on initialization or
/// mid-stream resolution change so partial resets are unrepresentable.
struct ActiveSession {
    width: u32,
    height: u32,
    mb_width: usize,
    mb_height: usize,
    padded_w: usize,
    level: H264Level,
    sps_nal: Vec<u8>,
    pps_nal: Vec<u8>,
    chain: ReferenceChain,
    backend: BackendSession,
}

impl ActiveSession {
    fn new(
        width: u32,
        height: u32,
        level: H264Level,
        config: &EncoderConfig,
        next_idr_pic_id: u16,
        #[cfg(all(test, feature = "cuda"))] test_opts: (u32, bool),
    ) -> Result<Self, Error> {
        let mb_width = width.div_ceil(16) as usize;
        let mb_height = height.div_ceil(16) as usize;
        let padded_w = mb_width * 16;
        let padded_h = mb_height * 16;
        let num_mbs = mb_width * mb_height;

        let backend = match config.backend {
            EncoderBackend::Simd => {
                let thumb_bytes = (padded_w / 4) * (padded_h / 4);
                BackendSession::Simd(Box::new(SimdSession {
                    cur_padded: PaddedFrame::new(padded_w, padded_h),
                    prev_ref: PaddedFrame::new(padded_w, padded_h),
                    next_ref: PaddedFrame::new(padded_w, padded_h),
                    intra_mbs: vec![AnalyzedIntraMb::default(); num_mbs],
                    inter_headers: vec![AnalyzedInterMbHeader::default(); num_mbs],
                    inter_coeffs: vec![AnalyzedInterMbCoeffs::default(); num_mbs],
                    cur_row_proj: Vec::with_capacity(PROJ_BANDS * padded_h),
                    cur_col_proj: Vec::with_capacity(PROJ_BANDS * padded_w),
                    prev_row_proj: Vec::with_capacity(PROJ_BANDS * padded_h),
                    prev_col_proj: Vec::with_capacity(PROJ_BANDS * padded_w),
                    cur_thumb_4x: Vec::with_capacity(thumb_bytes),
                    prev_thumb_4x: Vec::with_capacity(thumb_bytes),
                }))
            }
            EncoderBackend::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    let pcw = padded_w / 2;
                    BackendSession::Cuda {
                        session: cuda::CudaSession::new(
                            config.cuda_device,
                            config.cuda_stream_priority,
                            width,
                            height,
                            usize::from(config.slice_rows),
                            #[cfg(test)]
                            test_opts,
                        )?,
                        band_scratch: CudaBandScratch {
                            y: vec![16; 16 * padded_w],
                            u: vec![128; 8 * pcw],
                            v: vec![128; 8 * pcw],
                        },
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    return Err(Error::InvalidConfig(
                        "CUDA backend unavailable without `cuda` feature".into(),
                    ));
                }
            }
        };

        Ok(Self {
            width,
            height,
            mb_width,
            mb_height,
            padded_w,
            level,
            sps_nal: encode_sps_nal(width, height, level, config.color),
            pps_nal: encode_pps_nal(),
            chain: ReferenceChain::NeedsIdr { next_idr_pic_id },
            backend,
        })
    }
}

enum SessionState {
    Uninitialized,
    Active(Box<ActiveSession>),
}

/// Explicit frame QP controller matching [`RateControlMode`].
enum RateController {
    ConstantQp {
        qp: u8,
    },
    Bitrate {
        qp: u8,
        initial_qp: u8,
        min_qp: u8,
        max_qp: u8,
        target_bitrate_bps: u32,
        fps: f64,
        bucket_bits: i64,
    },
}

impl RateController {
    fn new(config: &EncoderConfig) -> Self {
        match config.rate_control {
            RateControlMode::ConstantQp { qp } => Self::ConstantQp { qp },
            RateControlMode::Bitrate {
                target_bitrate_bps,
                initial_qp,
                min_qp,
                max_qp,
            } => Self::Bitrate {
                qp: initial_qp,
                initial_qp,
                min_qp,
                max_qp,
                target_bitrate_bps,
                fps: f64::from(config.fps),
                bucket_bits: 0,
            },
        }
    }

    const fn current_qp(&self) -> u8 {
        match *self {
            Self::ConstantQp { qp } | Self::Bitrate { qp, .. } => qp,
        }
    }

    fn reset_for_new_geometry(&mut self) {
        if let Self::Bitrate {
            qp,
            initial_qp,
            bucket_bits,
            ..
        } = self
        {
            *qp = *initial_qp;
            *bucket_bits = 0;
        }
    }

    fn apply_target(&mut self, target: RateControlTarget) {
        if let Self::Bitrate {
            target_bitrate_bps,
            fps,
            bucket_bits,
            ..
        } = self
        {
            if target.target_bitrate_bps > 0 {
                *target_bitrate_bps = target.target_bitrate_bps.clamp(
                    u64::from(MIN_TARGET_BITRATE_BPS),
                    u64::from(MAX_TARGET_BITRATE_BPS),
                ) as u32;
            }
            if target.framerate_fps.is_finite() && target.framerate_fps > 0.0 {
                *fps = target.framerate_fps.clamp(1.0, f64::from(MAX_FPS));
            }
            let target_frame_bits = (f64::from(*target_bitrate_bps) / fps.max(1.0)) as i64;
            let max_bucket = target_frame_bits.saturating_mul(8).max(32_000);
            *bucket_bits = (*bucket_bits).clamp(-max_bucket, max_bucket);
        }
    }

    fn observe_encoded_bytes(&mut self, bytes: usize, is_keyframe: bool) {
        let Self::Bitrate {
            qp,
            min_qp,
            max_qp,
            target_bitrate_bps,
            fps,
            bucket_bits,
            ..
        } = self
        else {
            return;
        };
        let target_frame_bits = (f64::from(*target_bitrate_bps) / fps.max(1.0)) as i64;
        let actual_bits = i64::try_from(bytes).unwrap_or(i64::MAX).saturating_mul(8);
        // Keyframes naturally burst ~4-6x target_frame_bits; charge at half weight so
        // post-IDR P-frames do not over-clamp QP.
        let charged_bits = if is_keyframe {
            actual_bits / 2
        } else {
            actual_bits
        };
        let max_bucket = target_frame_bits.saturating_mul(8).max(32_000);
        *bucket_bits = bucket_bits
            .saturating_add(charged_bits)
            .saturating_sub(target_frame_bits)
            .clamp(-max_bucket, max_bucket);

        if *bucket_bits > target_frame_bits {
            let step = if *bucket_bits > target_frame_bits * 5 {
                3
            } else if *bucket_bits > target_frame_bits * 3 {
                2
            } else {
                1
            };
            *qp = qp.saturating_add(step).min(*max_qp);
        } else if *bucket_bits < -target_frame_bits * 2 {
            *qp = qp.saturating_sub(1).max(*min_qp);
        }
    }
}

/// Stateful multi-slice nano-h264 Constrained Baseline (`avc1.42E0..`) encoder.
pub struct Encoder {
    config: EncoderConfig,
    rate: RateController,
    state: SessionState,
    bit_writer: BitWriter,
    annex_b_buf: AnnexBBuffer,
    #[cfg(all(test, feature = "cuda"))]
    test_initial_slice_slot_bytes: u32,
    #[cfg(all(test, feature = "cuda"))]
    test_force_pinned_dma: bool,
}

impl fmt::Debug for Encoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Encoder")
            .field("config", &self.config)
            .field("dimensions", &self.dimensions())
            .field("rfc6381_codec", &self.rfc6381_codec())
            .field("current_qp", &self.current_qp())
            .field("cuda_device", &self.cuda_device())
            .field("cuda_stream_priority", &self.cuda_stream_priority())
            .finish_non_exhaustive()
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Encoder>();
    assert_send_sync::<EncoderConfig>();
    assert_send_sync::<Error>();
    assert_send_sync::<ColorDescription>();
    assert_send_sync::<SkipThresholds>();
    assert_send_sync::<KeyframeSchedule>();
    assert_send_sync::<RateControlMode>();
    assert_send_sync::<RateControlTarget>();
    assert_send_sync::<MotionPrior>();
    assert_send_sync::<FrameEncodeStats>();
    assert_send_sync::<I420Planes<'static>>();
    assert_send_sync::<EncodeRequest<'static>>();
    assert_send_sync::<FrameOptions>();
    assert_send_sync::<PlanarBandMut<'static>>();
    assert_send_sync::<BandEncodeError<std::convert::Infallible>>();
    assert_send_sync::<EncodedAccessUnit<'static>>();
    assert_send_sync::<NalUnits<'static>>();
};

impl Encoder {
    /// Construct a new [`Encoder`] after validating `config`.
    pub fn new(config: EncoderConfig) -> Result<Self, Error> {
        config.validate()?;
        let rate = RateController::new(&config);
        Ok(Self {
            config,
            rate,
            state: SessionState::Uninitialized,
            bit_writer: BitWriter::with_capacity(64 * 1024),
            annex_b_buf: AnnexBBuffer::with_capacity(128 * 1024, 32),
            #[cfg(all(test, feature = "cuda"))]
            test_initial_slice_slot_bytes: 0,
            #[cfg(all(test, feature = "cuda"))]
            test_force_pinned_dma: false,
        })
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn cuda_slice_slot_bytes(&mut self) -> Option<u32> {
        match &mut self.state {
            SessionState::Active(s) => match &mut s.backend {
                BackendSession::Cuda { session, .. } => Some(session.slice_slot_bytes()),
                BackendSession::Simd(_) => None,
            },
            SessionState::Uninitialized => None,
        }
    }

    /// Borrow the validated [`EncoderConfig`] owning this encoder.
    pub const fn config(&self) -> &EncoderConfig {
        &self.config
    }

    /// Return the configured [`EncoderBackend`].
    pub const fn backend(&self) -> EncoderBackend {
        self.config.backend
    }

    /// Current frame quantization parameter (`6..=50`) selected by rate control.
    pub const fn current_qp(&self) -> u8 {
        self.rate.current_qp()
    }

    /// Active `(width, height)` in luma pixels, or `None` before the first frame is staged.
    pub fn dimensions(&self) -> Option<(u32, u32)> {
        match &self.state {
            SessionState::Active(s) => Some((s.width, s.height)),
            SessionState::Uninitialized => None,
        }
    }

    /// Request that the next [`Self::encode`], [`Self::encode_planar_bands`], or
    /// [`Self::try_encode_planar_bands`] call emit an IDR keyframe (with SPS + PPS).
    pub fn request_keyframe(&mut self) {
        if let SessionState::Active(s) = &mut self.state {
            s.chain.invalidate();
        }
    }

    /// Active ITU-T H.264 `level_idc` (`31` = Level 3.1 up to `52` = Level 5.2),
    /// or `None` before the first frame is staged.
    pub fn level_idc(&self) -> Option<u8> {
        match &self.state {
            SessionState::Active(s) => Some(s.level.idc()),
            SessionState::Uninitialized => None,
        }
    }

    /// Active RFC 6381 codec identifier (e.g. `"avc1.42E01F"`), or `None` before the first frame is staged.
    pub fn rfc6381_codec(&self) -> Option<&'static str> {
        match &self.state {
            SessionState::Active(s) => Some(s.level.rfc6381_codec()),
            SessionState::Uninitialized => None,
        }
    }

    /// Active start-code-free Sequence Parameter Set (SPS) NAL, or `None` before the first frame is staged.
    pub fn sps_nal(&self) -> Option<&[u8]> {
        match &self.state {
            SessionState::Active(s) => Some(&s.sps_nal),
            SessionState::Uninitialized => None,
        }
    }

    /// Active start-code-free Picture Parameter Set (PPS) NAL, or `None` before the first frame is staged.
    pub fn pps_nal(&self) -> Option<&[u8]> {
        match &self.state {
            SessionState::Active(s) => Some(&s.pps_nal),
            SessionState::Uninitialized => None,
        }
    }

    /// Active ISO/IEC 14496-15 `AVCDecoderConfigurationRecord` (`avcC`), or `None` before the first frame is staged.
    pub fn avcc_description(&self) -> Option<Vec<u8>> {
        match &self.state {
            SessionState::Active(s) => Some(encode_avcc_record(&s.sps_nal, &s.pps_nal)),
            SessionState::Uninitialized => None,
        }
    }

    /// CUDA stream priority of the active session when running on [`EncoderBackend::Cuda`],
    /// or `None` before initialization or when running on [`EncoderBackend::Simd`].
    pub fn cuda_stream_priority(&self) -> Option<i32> {
        match &self.state {
            SessionState::Active(s) => match &s.backend {
                #[cfg(feature = "cuda")]
                BackendSession::Cuda { session, .. } => Some(session.stream_priority()),
                BackendSession::Simd(_) => None,
            },
            SessionState::Uninitialized => None,
        }
    }

    /// Bound CUDA device ordinal of the active session when running on [`EncoderBackend::Cuda`],
    /// or `None` before initialization or when running on [`EncoderBackend::Simd`].
    pub fn cuda_device(&self) -> Option<u32> {
        match &self.state {
            SessionState::Active(s) => match &s.backend {
                #[cfg(feature = "cuda")]
                BackendSession::Cuda { session, .. } => Some(session.device_ordinal()),
                BackendSession::Simd(_) => None,
            },
            SessionState::Uninitialized => None,
        }
    }

    fn prepare_session(
        &mut self,
        width: u32,
        height: u32,
        rate_control: Option<RateControlTarget>,
    ) -> Result<(), Error> {
        validate_dimensions(width, height)?;
        let mb_w = width.div_ceil(16);
        let mb_h = height.div_ceil(16);
        // Anchor SPS `level_idc` to the configured nominal stream framerate & bitrate
        // ceiling (`self.config`, matching `EncoderConfig::rfc6381_codec_for`) so transient
        // transport `RateControlTarget::framerate_fps` float jitter (e.g. `30.02` fps)
        // never mutates negotiated SPS level mid-stream or forces unplanned keyframes.
        let required_level = select_level(
            mb_w,
            mb_h,
            self.config.fps,
            self.config.configured_min_bitrate_bps(),
        )
        .ok_or_else(|| {
            Error::InvalidFrame(format!(
                "{width}x{height} at {} fps ({} MBs/frame, {} MBs/s, {} bps) exceeds ITU-T H.264 Level 5.2 limits",
                self.config.fps,
                mb_w * mb_h,
                u64::from(mb_w * mb_h) * u64::from(self.config.fps),
                self.config.configured_min_bitrate_bps(),
            ))
        })?;

        let (replace_with_idr_id, geometry_changed) = match &self.state {
            SessionState::Uninitialized => (Some(0), false),
            SessionState::Active(s) if s.width != width || s.height != height => {
                (Some(s.chain.next_idr_pic_id()), true)
            }
            SessionState::Active(_) => (None, false),
        };
        if let Some(next_idr_pic_id) = replace_with_idr_id {
            let new_session = ActiveSession::new(
                width,
                height,
                required_level,
                &self.config,
                next_idr_pic_id,
                #[cfg(all(test, feature = "cuda"))]
                (
                    self.test_initial_slice_slot_bytes,
                    self.test_force_pinned_dma,
                ),
            )?;
            if geometry_changed {
                self.rate.reset_for_new_geometry();
            }
            self.state = SessionState::Active(Box::new(new_session));
        }
        if let Some(rc) = rate_control {
            self.rate.apply_target(rc);
        }
        Ok(())
    }

    fn encode_staged_session(
        &mut self,
        options: FrameOptions,
    ) -> Result<EncodedAccessUnit<'_>, Error> {
        let SessionState::Active(session) = &mut self.state else {
            unreachable!("session initialized by prepare_session");
        };

        enum FramePlan {
            Idr {
                idr_pic_id: u16,
                initial_frames_since_idr: u32,
            },
            Inter {
                next_frame_num_mod16: u8,
                next_idr_pic_id: u16,
                next_frames_since_idr: u32,
            },
        }

        let (periodic_limit, phased_frames_since_idr) = match self.config.keyframes {
            KeyframeSchedule::Periodic {
                interval,
                phase_offset,
            } => (u32::from(interval), 1 + u32::from(phase_offset % interval)),
            KeyframeSchedule::OnDemand => (MAX_ON_DEMAND_GOP_FRAMES, 1),
        };
        let plan = match session.chain {
            ReferenceChain::NeedsIdr { next_idr_pic_id } => FramePlan::Idr {
                idr_pic_id: next_idr_pic_id,
                initial_frames_since_idr: phased_frames_since_idr,
            },
            ReferenceChain::Tracking {
                frame_num_mod16,
                next_idr_pic_id,
                frames_since_idr,
            } => {
                if options.force_keyframe {
                    // Re-apply `phased_frames_since_idr` on forced/PLI keyframes (identical to
                    // `request_keyframe()`) so simultaneous multi-stream PLI bursts immediately
                    // re-stagger subsequent periodic IDR refreshes across distinct ticks.
                    FramePlan::Idr {
                        idr_pic_id: next_idr_pic_id,
                        initial_frames_since_idr: phased_frames_since_idr,
                    }
                } else if frames_since_idr >= periodic_limit {
                    FramePlan::Idr {
                        idr_pic_id: next_idr_pic_id,
                        initial_frames_since_idr: 1,
                    }
                } else {
                    FramePlan::Inter {
                        next_frame_num_mod16: (frame_num_mod16 + 1) & 0x0F,
                        next_idr_pic_id,
                        next_frames_since_idr: frames_since_idr.saturating_add(1),
                    }
                }
            }
        };
        let is_idr = matches!(plan, FramePlan::Idr { .. });

        // Invalidate the reference chain before mutating backend references so
        // any error or unwind mid-encode forces a clean IDR on the next frame.
        session.chain.invalidate();

        let qp = self.rate.current_qp();
        let slice_rows = usize::from(self.config.slice_rows);
        self.annex_b_buf.clear();

        let (global_mv_px, stats, committed_chain) = match plan {
            FramePlan::Idr {
                idr_pic_id,
                initial_frames_since_idr,
            } => {
                self.annex_b_buf.push_escaped_nal(&session.sps_nal);
                self.annex_b_buf.push_escaped_nal(&session.pps_nal);
                let stats = match &mut session.backend {
                    BackendSession::Simd(simd) => {
                        let SimdSession {
                            cur_padded,
                            prev_ref,
                            intra_mbs,
                            cur_row_proj,
                            cur_col_proj,
                            prev_row_proj,
                            prev_col_proj,
                            cur_thumb_4x,
                            prev_thumb_4x,
                            ..
                        } = &mut **simd;
                        let mut slice_start_y = 0usize;
                        while slice_start_y < session.mb_height {
                            let slice_end_y = (slice_start_y + slice_rows).min(session.mb_height);
                            for mb_y in slice_start_y..slice_end_y {
                                let has_top = mb_y > slice_start_y;
                                for mb_x in 0..session.mb_width {
                                    let has_left = mb_x > 0;
                                    intra_mbs[mb_y * session.mb_width + mb_x] =
                                        analyze_and_recon_intra_mb(
                                            cur_padded, prev_ref, mb_x, mb_y, has_left, has_top, qp,
                                        );
                                }
                            }
                            slice_start_y = slice_end_y;
                        }
                        let stats = pack_idr_slices(
                            &mut self.annex_b_buf,
                            &mut self.bit_writer,
                            intra_mbs.as_slice(),
                            session.mb_width,
                            session.mb_height,
                            slice_rows,
                            0,
                            idr_pic_id,
                            qp,
                        );
                        std::mem::swap(prev_row_proj, cur_row_proj);
                        std::mem::swap(prev_col_proj, cur_col_proj);
                        std::mem::swap(prev_thumb_4x, cur_thumb_4x);
                        stats
                    }
                    #[cfg(feature = "cuda")]
                    BackendSession::Cuda {
                        session: cuda_sess, ..
                    } => {
                        let frame = cuda_sess.encode_idr(0, idr_pic_id, qp)?;
                        self.annex_b_buf
                            .append_packed_annex_b_slices(frame.annex_b, frame.slice_lens)?;
                        frame.stats
                    }
                };
                (
                    (0, 0),
                    stats,
                    ReferenceChain::Tracking {
                        frame_num_mod16: 0,
                        next_idr_pic_id: idr_pic_id.wrapping_add(1),
                        frames_since_idr: initial_frames_since_idr,
                    },
                )
            }
            FramePlan::Inter {
                next_frame_num_mod16,
                next_idr_pic_id,
                next_frames_since_idr,
            } => {
                let (gmv, stats) = match &mut session.backend {
                    BackendSession::Simd(simd) => {
                        let SimdSession {
                            cur_padded,
                            prev_ref,
                            next_ref,
                            inter_headers,
                            inter_coeffs,
                            cur_row_proj,
                            cur_col_proj,
                            prev_row_proj,
                            prev_col_proj,
                            cur_thumb_4x,
                            prev_thumb_4x,
                            ..
                        } = &mut **simd;
                        let gmv = estimate_global_mv_1d(
                            cur_row_proj,
                            cur_col_proj,
                            prev_row_proj,
                            prev_col_proj,
                            cur_thumb_4x,
                            prev_thumb_4x,
                            cur_padded.padded_w,
                            cur_padded.padded_h,
                            self.config.search_range_px,
                            options.motion_prior.global_mv_px(),
                        );
                        for mb_y in 0..session.mb_height {
                            for mb_x in 0..session.mb_width {
                                let idx = mb_y * session.mb_width + mb_x;
                                inter_headers[idx] = analyze_and_recon_inter_mb(
                                    cur_padded,
                                    prev_ref,
                                    next_ref,
                                    mb_x,
                                    mb_y,
                                    gmv,
                                    options.motion_prior.global_mv_px(),
                                    self.config.search_range_px,
                                    self.config.skip_thresholds,
                                    qp,
                                    &mut inter_coeffs[idx],
                                );
                            }
                        }
                        std::mem::swap(prev_ref, next_ref);
                        let stats = pack_inter_slices(
                            &mut self.annex_b_buf,
                            &mut self.bit_writer,
                            inter_headers.as_slice(),
                            inter_coeffs.as_slice(),
                            session.mb_width,
                            session.mb_height,
                            slice_rows,
                            next_frame_num_mod16,
                            qp,
                        );
                        std::mem::swap(prev_row_proj, cur_row_proj);
                        std::mem::swap(prev_col_proj, cur_col_proj);
                        std::mem::swap(prev_thumb_4x, cur_thumb_4x);
                        (gmv, stats)
                    }
                    #[cfg(feature = "cuda")]
                    BackendSession::Cuda {
                        session: cuda_sess, ..
                    } => {
                        let frame = cuda_sess.encode_inter(
                            options.motion_prior.global_mv_px(),
                            self.config.search_range_px,
                            self.config.skip_thresholds,
                            next_frame_num_mod16,
                            qp,
                        )?;
                        self.annex_b_buf
                            .append_packed_annex_b_slices(frame.annex_b, frame.slice_lens)?;
                        (frame.global_mv_px, frame.stats)
                    }
                };
                (
                    gmv,
                    stats,
                    ReferenceChain::Tracking {
                        frame_num_mod16: next_frame_num_mod16,
                        next_idr_pic_id,
                        frames_since_idr: next_frames_since_idr,
                    },
                )
            }
        };

        session.chain = committed_chain;
        self.rate
            .observe_encoded_bytes(self.annex_b_buf.as_bytes().len(), is_idr);

        let SessionState::Active(s) = &self.state else {
            unreachable!("session active");
        };
        Ok(EncodedAccessUnit {
            annex_b: self.annex_b_buf.as_bytes(),
            nal_ranges: self.annex_b_buf.nal_ranges(),
            sps_nal: &s.sps_nal,
            pps_nal: &s.pps_nal,
            level: s.level,
            is_keyframe: is_idr,
            qp,
            global_mv_px,
            stats,
        })
    }

    /// Encode one planar 4:2:0 (`I420`) frame into a complete Annex-B access unit.
    pub fn encode(&mut self, req: EncodeRequest<'_>) -> Result<EncodedAccessUnit<'_>, Error> {
        req.planes.validate()?;
        let planes = req.planes;
        let options = req.options();
        self.prepare_session(planes.width, planes.height, options.rate_control)?;
        {
            let SessionState::Active(session) = &mut self.state else {
                unreachable!("session initialized above");
            };
            let src_w = planes.width as usize;
            let src_h = planes.height as usize;
            let src_cw = src_w / 2;
            let src_ch = src_h / 2;
            let padded_w = session.padded_w;
            let pcw = padded_w / 2;
            match &mut session.backend {
                BackendSession::Simd(simd) => {
                    copy_plane_rows(
                        &mut simd.cur_padded.y,
                        padded_w,
                        planes.y,
                        planes.y_stride,
                        src_w,
                        src_h,
                    );
                    copy_plane_rows(
                        &mut simd.cur_padded.u,
                        pcw,
                        planes.u,
                        planes.u_stride,
                        src_cw,
                        src_ch,
                    );
                    copy_plane_rows(
                        &mut simd.cur_padded.v,
                        pcw,
                        planes.v,
                        planes.v_stride,
                        src_cw,
                        src_ch,
                    );
                    finalize_padded_and_project(
                        &mut simd.cur_padded,
                        src_w,
                        src_h,
                        &mut simd.cur_row_proj,
                        &mut simd.cur_col_proj,
                        &mut simd.cur_thumb_4x,
                    );
                }
                #[cfg(feature = "cuda")]
                BackendSession::Cuda {
                    session: cuda_sess, ..
                } => {
                    // Direct single-pass write into host-mapped / pinned `h_cur`:
                    // border replication, 4-band projections, 4x thumbnail, and GMV
                    // execute on GPU inside the encode stream.
                    let dst = cuda_sess.input_planes_mut()?;
                    copy_plane_rows(dst.y, padded_w, planes.y, planes.y_stride, src_w, src_h);
                    copy_plane_rows(dst.u, pcw, planes.u, planes.u_stride, src_cw, src_ch);
                    copy_plane_rows(dst.v, pcw, planes.v, planes.v_stride, src_cw, src_ch);
                }
            }
        }
        self.encode_staged_session(options)
    }

    /// Stage a `(width, height)` picture directly into the encoder's destination
    /// `I420` planes via an infallible `fill_band` closure without allocating an
    /// intermediate full-frame `I420` buffer, and encode an Annex-B access unit.
    ///
    /// For fallible color/format conversion callbacks, use
    /// [`Self::try_encode_planar_bands`].
    pub fn encode_planar_bands<F>(
        &mut self,
        width: u32,
        height: u32,
        options: FrameOptions,
        mut fill_band: F,
    ) -> Result<EncodedAccessUnit<'_>, Error>
    where
        F: FnMut(PlanarBandMut<'_>),
    {
        match self.try_encode_planar_bands(width, height, options, |band| {
            fill_band(band);
            Ok::<(), std::convert::Infallible>(())
        }) {
            Ok(au) => Ok(au),
            Err(BandEncodeError::Encode(err)) => Err(err),
            Err(BandEncodeError::Stage(never)) => match never {},
        }
    }

    /// Stage a `(width, height)` picture directly into the encoder's destination
    /// `I420` planes via a fallible `fill_band` closure without allocating an
    /// intermediate full-frame `I420` buffer, and encode an Annex-B access unit.
    ///
    /// - On [`EncoderBackend::Simd`], `fill_band` runs once across `0..height`
    ///   directly inside the cached `cur_padded` buffer.
    /// - On [`EncoderBackend::Cuda`], `fill_band` runs in `16`-row L1-cached
    ///   strips (`y_offset = 0, 16, 32, ...`) before streaming sequentially into
    ///   host-mapped (`cudaHostAllocMapped` on integrated SoCs) or pinned DMA
    ///   (`cudaHostAllocDefault` on discrete PCIe GPUs) memory (protecting arbitrary
    ///   caller closures from uncached readbacks while border replication,
    ///   projections, and GMV run on the GPU).
    pub fn try_encode_planar_bands<E, F>(
        &mut self,
        width: u32,
        height: u32,
        options: FrameOptions,
        mut fill_band: F,
    ) -> Result<EncodedAccessUnit<'_>, BandEncodeError<E>>
    where
        F: FnMut(PlanarBandMut<'_>) -> Result<(), E>,
    {
        self.prepare_session(width, height, options.rate_control)?;
        {
            let SessionState::Active(session) = &mut self.state else {
                unreachable!("session initialized above");
            };
            let src_w = width as usize;
            let src_h = height as usize;
            let padded_w = session.padded_w;
            let pcw = padded_w / 2;
            match &mut session.backend {
                BackendSession::Simd(simd) => {
                    fill_band(PlanarBandMut {
                        width,
                        y_offset: 0,
                        rows: height,
                        y_stride: padded_w,
                        u_stride: pcw,
                        v_stride: pcw,
                        y: &mut simd.cur_padded.y[..src_h * padded_w],
                        u: &mut simd.cur_padded.u[..(src_h / 2) * pcw],
                        v: &mut simd.cur_padded.v[..(src_h / 2) * pcw],
                    })
                    .map_err(BandEncodeError::Stage)?;
                    finalize_padded_and_project(
                        &mut simd.cur_padded,
                        src_w,
                        src_h,
                        &mut simd.cur_row_proj,
                        &mut simd.cur_col_proj,
                        &mut simd.cur_thumb_4x,
                    );
                }
                #[cfg(feature = "cuda")]
                BackendSession::Cuda {
                    session: cuda_sess,
                    band_scratch,
                } => {
                    let dst = cuda_sess.input_planes_mut()?;
                    let mut y_off = 0usize;
                    while y_off < src_h {
                        let rows = (src_h - y_off).min(16);
                        let chroma_rows = rows / 2;
                        fill_band(PlanarBandMut {
                            width,
                            y_offset: y_off as u32,
                            rows: rows as u32,
                            y_stride: padded_w,
                            u_stride: pcw,
                            v_stride: pcw,
                            y: &mut band_scratch.y[..rows * padded_w],
                            u: &mut band_scratch.u[..chroma_rows * pcw],
                            v: &mut band_scratch.v[..chroma_rows * pcw],
                        })
                        .map_err(BandEncodeError::Stage)?;
                        dst.y[y_off * padded_w..(y_off + rows) * padded_w]
                            .copy_from_slice(&band_scratch.y[..rows * padded_w]);
                        let cy_off = y_off / 2;
                        dst.u[cy_off * pcw..(cy_off + chroma_rows) * pcw]
                            .copy_from_slice(&band_scratch.u[..chroma_rows * pcw]);
                        dst.v[cy_off * pcw..(cy_off + chroma_rows) * pcw]
                            .copy_from_slice(&band_scratch.v[..chroma_rows * pcw]);
                        y_off += 16;
                    }
                }
            }
        }
        Ok(self.encode_staged_session(options)?)
    }

    #[cfg(test)]
    pub(crate) fn copy_current_reference_cropped(&mut self) -> Option<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        let SessionState::Active(s) = &mut self.state else {
            return None;
        };
        let w = s.width as usize;
        let h = s.height as usize;
        let cw = w / 2;
        let ch = h / 2;
        let pw = s.padded_w;
        let pcw = pw / 2;

        #[cfg(feature = "cuda")]
        let mut downloaded;
        let ref_frame: &PaddedFrame = match &mut s.backend {
            BackendSession::Simd(simd) => &simd.prev_ref,
            #[cfg(feature = "cuda")]
            BackendSession::Cuda { session, .. } => {
                downloaded = PaddedFrame::new(pw, s.mb_height * 16);
                session.download_ref(&mut downloaded).ok()?;
                &downloaded
            }
        };

        let mut y = vec![0u8; w * h];
        let mut u = vec![0u8; cw * ch];
        let mut v = vec![0u8; cw * ch];
        for r in 0..h {
            y[r * w..(r + 1) * w].copy_from_slice(&ref_frame.y[r * pw..r * pw + w]);
        }
        for r in 0..ch {
            u[r * cw..(r + 1) * cw].copy_from_slice(&ref_frame.u[r * pcw..r * pcw + cw]);
            v[r * cw..(r + 1) * cw].copy_from_slice(&ref_frame.v[r * pcw..r * pcw + cw]);
        }
        Some((y, u, v))
    }
}

/// Copy `rows` of `width` bytes from `src` (`src_stride`) into `dst` (`dst_stride`),
/// collapsing into a single contiguous `copy_from_slice` whenever strides match `width`.
#[inline]
fn copy_plane_rows(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    rows: usize,
) {
    if width == dst_stride && src_stride == dst_stride {
        let len = rows * dst_stride;
        dst[..len].copy_from_slice(&src[..len]);
    } else {
        for r in 0..rows {
            let s_off = r * src_stride;
            let d_off = r * dst_stride;
            dst[d_off..d_off + width].copy_from_slice(&src[s_off..s_off + width]);
        }
    }
}
