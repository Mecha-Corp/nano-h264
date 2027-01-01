//! External public-API-only integration tests for `nano-h264`.
//!
//! Compiles as a separate crate consumer (zero access to `pub(crate)` internals)
//! to verify trait ergonomics (`Debug`, `Send`, `std::error::Error`), feature-flag-free
//! inspection getters, `SkipThresholds::LOSSLESS`, mid-stream geometry transitions,
//! Annex-B / `nal_units()` / ISO 14496-15 `avcC` framing, and external FFmpeg
//! H.264 Constrained Baseline decode conformance.

use nano_h264::{
    BandEncodeError, ColorDescription, ColorMatrix, ColorRange, CudaStreamPriority, EncodeRequest,
    Encoder, EncoderBackend, EncoderConfig, Error, FrameOptions, I420Planes, KeyframeSchedule,
    MotionPrior, RateControlMode, RateControlTarget, SkipThresholds, MAX_DIMENSION, MAX_FPS,
    MAX_KEYFRAME_INTERVAL, MAX_QP, MAX_SEARCH_RANGE_PX, MAX_SLICE_ROWS, MAX_TARGET_BITRATE_BPS,
    MIN_QP, MIN_TARGET_BITRATE_BPS,
};
use std::{
    collections::HashSet,
    error::Error as StdError,
    fmt,
    io::Write,
    process::{Command, Stdio},
};

fn require_or_find_ffmpeg() -> Option<String> {
    let works = |bin: &str| {
        Command::new(bin)
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    };
    let found = std::env::var("FFMPEG")
        .ok()
        .filter(|s| !s.is_empty() && works(s))
        .or_else(|| works("ffmpeg").then(|| "ffmpeg".to_owned()))
        .or_else(|| {
            let mut bins: Vec<String> = std::fs::read_dir("/nix/store")
                .ok()?
                .flatten()
                .filter_map(|e| {
                    let s = e.file_name().to_string_lossy().into_owned();
                    (s.contains("ffmpeg-") && s.ends_with("-bin"))
                        .then(|| e.path().join("bin/ffmpeg"))
                        .filter(|p| p.is_file())
                        .map(|p| p.to_string_lossy().into_owned())
                })
                .collect();
            bins.sort();
            bins.into_iter().rev().find(|b| works(b))
        });

    let required = std::env::var("NANO_H264_REQUIRE_FFMPEG")
        .is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0");
    assert!(
        !required || found.is_some(),
        "NANO_H264_REQUIRE_FFMPEG is set, but no working `ffmpeg` binary was found"
    );
    found
}

#[test]
fn public_traits_getters_lossless_skip_and_cross_thread_send_work_cleanly() {
    let cfg = EncoderConfig::new()
        .with_backend(EncoderBackend::Simd)
        .with_cuda_device(0)
        .with_cuda_stream_priority(CudaStreamPriority::Lowest)
        .with_color(ColorDescription::new(
            ColorMatrix::Bt709,
            ColorRange::Limited,
        ))
        .with_slice_rows(2)
        .with_keyframes(KeyframeSchedule::periodic(12, 3))
        .with_rate_control(RateControlMode::constant_qp(24))
        .with_fps(30)
        .with_search_range_px(16)
        .with_skip_thresholds(SkipThresholds::LOSSLESS);
    cfg.validate().expect("valid public config");

    assert_eq!(MAX_DIMENSION, 4096);
    assert_eq!(MIN_QP, 6);
    assert_eq!(MAX_QP, 50);
    assert_eq!(MAX_SLICE_ROWS, 256);
    assert_eq!(MAX_FPS, 120);
    assert_eq!(MAX_SEARCH_RANGE_PX, 64);
    assert_eq!(MIN_TARGET_BITRATE_BPS, 32_000);
    assert_eq!(MAX_TARGET_BITRATE_BPS, 240_000_000);
    assert_eq!(MAX_KEYFRAME_INTERVAL, 3_600);
    assert_eq!(SkipThresholds::default(), SkipThresholds::DEFAULT);
    assert_eq!(KeyframeSchedule::default(), KeyframeSchedule::DEFAULT);

    let mut cfg_set = HashSet::new();
    assert!(cfg_set.insert(cfg));
    assert!(!cfg_set.insert(cfg));
    assert_eq!(cfg.level_idc_for(128, 64), Some(31));
    let expected_pre_avcc = cfg
        .avcc_description_for(128, 64)
        .expect("pre-frame avcC description");

    // `Error` boxes cleanly as `Box<dyn std::error::Error + Send + Sync>`.
    let bad_err: Box<dyn StdError + Send + Sync> = Box::new(
        Encoder::new(EncoderConfig::new().with_slice_rows(0))
            .expect_err("zero slice_rows rejected"),
    );
    assert!(bad_err.to_string().contains("slice_rows"));

    let mut encoder = Encoder::new(cfg).expect("create encoder");
    assert_eq!(encoder.backend(), EncoderBackend::Simd);
    assert_eq!(encoder.current_qp(), 24);
    assert_eq!(encoder.dimensions(), None);
    assert_eq!(encoder.level_idc(), None);
    assert_eq!(encoder.cuda_device(), None);
    assert_eq!(encoder.cuda_stream_priority(), None);
    assert!(format!("{encoder:?}").contains("Encoder"));

    // Move `Encoder` across an OS worker thread (`Send`), encode a UI-like
    // frame followed by an exact match (`P_SKIP`) and a single-pixel edit (`LOSSLESS`
    // codes the modified macroblock), then return the encoder + Annex-B stream.
    let (mut encoder, stream) = std::thread::spawn(move || {
        let (w, h) = (128u32, 64u32); // 8 x 4 = 32 MBs
        let mut y = vec![64u8; (w * h) as usize];
        let u = vec![128u8; ((w / 2) * (h / 2)) as usize];
        let v = vec![128u8; ((w / 2) * (h / 2)) as usize];

        let mut annex_b = Vec::new();
        let au0 = encoder
            .encode(EncodeRequest::new(I420Planes::contiguous(w, h, &y, &u, &v)))
            .expect("encode IDR");
        let au0_copy = au0;
        assert_eq!(au0_copy, au0);
        assert!(au0.is_keyframe);
        assert_eq!(au0.stats.total_mbs(), 32);
        annex_b.extend_from_slice(au0.annex_b);

        // Settle closed-loop IDR reconstruction residual on frame 1, then verify frame 2
        // achieves 100% P_SKIP on identical input even under `SkipThresholds::LOSSLESS`.
        let au1 = encoder
            .encode(EncodeRequest::new(I420Planes::contiguous(w, h, &y, &u, &v)))
            .expect("encode settle P-frame");
        annex_b.extend_from_slice(au1.annex_b);

        let au2 = encoder
            .encode(EncodeRequest::new(I420Planes::contiguous(w, h, &y, &u, &v)))
            .expect("encode lossless static P-frame");
        assert_eq!(au2.stats.p_skip_mbs, 32);
        annex_b.extend_from_slice(au2.annex_b);

        // Flip a single luma pixel inside MB (3, 2): `SkipThresholds::LOSSLESS` (`0` SAD)
        // must code that macroblock as `P_L0_16x16` rather than skipping over the 1-px edit.
        y[(2 * 16 + 5) * (w as usize) + (3 * 16 + 7)] = 220;
        let au3 = encoder
            .encode(
                EncodeRequest::new(I420Planes::contiguous(w, h, &y, &u, &v))
                    .with_motion_prior(MotionPrior::NONE)
                    .with_rate_control(Some(RateControlTarget::new(900_000, 30.0))),
            )
            .expect("encode 1-pixel UI delta");
        assert_eq!(au3.stats.p_inter_mbs, 1);
        assert_eq!(au3.stats.p_skip_mbs, 31);
        annex_b.extend_from_slice(au3.annex_b);

        (encoder, annex_b)
    })
    .join()
    .expect("encoder worker thread succeeded");

    assert_eq!(encoder.dimensions(), Some((128, 64)));
    assert_eq!(encoder.level_idc(), Some(31));
    assert_eq!(encoder.rfc6381_codec(), Some("avc1.42E01F"));
    assert!(encoder.sps_nal().is_some());
    assert!(encoder.pps_nal().is_some());
    assert_eq!(
        encoder.avcc_description().as_deref(),
        Some(expected_pre_avcc.as_slice())
    );
    assert!(format!("{encoder:?}").contains("Some((128, 64))"));

    // Verify dynamic `RateControlTarget` raises QP under congestion on a `Bitrate` encoder.
    let mut rc_enc = Encoder::new(
        EncoderConfig::new()
            .with_rate_control(RateControlMode::bitrate(1_500_000, 24, 18, 44))
            .with_fps(30),
    )
    .expect("create bitrate encoder");
    let noisy_y: Vec<u8> = (0..(128 * 64usize))
        .map(|i| ((i * 73 + (i / 128) * 29) & 0xFF) as u8)
        .collect();
    let flat_uv = vec![128u8; 64 * 32];
    for step in 0..5usize {
        let mut frame_y = noisy_y.clone();
        frame_y.rotate_left((step * 37) % noisy_y.len());
        let _ = rc_enc
            .encode(
                EncodeRequest::new(I420Planes::contiguous(
                    128, 64, &frame_y, &flat_uv, &flat_uv,
                ))
                .with_rate_control(Some(RateControlTarget::new(32_000, 30.0))),
            )
            .expect("encode bitrate frame");
    }
    assert!(
        rc_enc.current_qp() > 24,
        "expected congestion RateControlTarget to raise current_qp above 24 (got {})",
        rc_enc.current_qp()
    );

    if let Some(ffmpeg) = require_or_find_ffmpeg() {
        let mut child = Command::new(ffmpeg)
            .args([
                "-v", "error", "-f", "h264", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt",
                "yuv420p", "pipe:1",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn ffmpeg");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(&stream)
            .expect("pipe h264 stream");
        let out = child.wait_with_output().expect("wait ffmpeg");
        assert!(
            out.status.success() && out.stderr.is_empty(),
            "ffmpeg failed decoding public_api stream: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(out.stdout.len(), 4 * (128 * 64 * 3 / 2));
    }

    // Mid-stream geometry switch updates `dimensions()` atomically and emits a fresh IDR.
    let packed_96x64 = vec![128u8; 96 * 64 * 3 / 2];
    let planes_96 = I420Planes::from_packed_i420(96, 64, &packed_96x64).expect("valid packed I420");
    let resized = encoder
        .encode(EncodeRequest::new(planes_96))
        .expect("encode resized frame");
    assert!(resized.is_keyframe);
    assert_eq!(encoder.dimensions(), Some((96, 64)));
    assert!(matches!(
        I420Planes::from_packed_i420(96, 64, &packed_96x64[..16]),
        Err(Error::InvalidFrame(_))
    ));
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CustomConverterError(&'static str);

impl fmt::Display for CustomConverterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl StdError for CustomConverterError {}

#[test]
fn planar_band_staging_composes_with_infallible_and_foreign_error_callbacks() {
    let cfg = EncoderConfig::new().with_constant_qp(25);
    let mut ref_enc = Encoder::new(cfg).expect("create ref encoder");
    let mut band_enc = Encoder::new(cfg).expect("create band encoder");

    let (w, h) = (100u32, 68u32); // non-16-multiple geometry
    let y: Vec<u8> = (0..(w * h) as usize)
        .map(|i| (16 + (i * 17) % 210) as u8)
        .collect();
    let cw = (w / 2) as usize;
    let ch = (h / 2) as usize;
    let u: Vec<u8> = (0..cw * ch).map(|i| (64 + (i * 7) % 128) as u8).collect();
    let v: Vec<u8> = (0..cw * ch).map(|i| (96 + (i * 11) % 128) as u8).collect();

    let req = EncodeRequest::new(I420Planes::contiguous(w, h, &y, &u, &v))
        .with_motion_prior(MotionPrior::from_pixels(2, -2));
    let opts: FrameOptions = req.options();
    let expected_idr = ref_enc.encode(req).expect("ref IDR");

    // 1. Infallible `encode_planar_bands` + split-borrow of `band.y`, `band.u`, `band.v`.
    let actual_idr = band_enc
        .encode_planar_bands(w, h, opts, |band| {
            let (bw, bcw) = (band.width() as usize, band.chroma_width() as usize);
            let (y0, cy0) = (band.y_offset() as usize, band.chroma_y_offset() as usize);
            let (ys, us, vs) = (band.y_stride(), band.u_stride(), band.v_stride());
            assert_eq!(band.y.len(), (band.rows() as usize) * ys);
            assert_eq!(band.u.len(), (band.chroma_rows() as usize) * us);
            assert_eq!(band.v.len(), (band.chroma_rows() as usize) * vs);
            let (dst_y, dst_u, dst_v) = (&mut *band.y, &mut *band.u, &mut *band.v);
            for (r, dst_row) in dst_y.chunks_exact_mut(ys).enumerate() {
                dst_row[..bw].copy_from_slice(&y[(y0 + r) * bw..(y0 + r + 1) * bw]);
            }
            for (cr, (du, dv)) in dst_u
                .chunks_exact_mut(us)
                .zip(dst_v.chunks_exact_mut(vs))
                .enumerate()
            {
                du[..bcw].copy_from_slice(&u[(cy0 + cr) * bcw..(cy0 + cr + 1) * bcw]);
                dv[..bcw].copy_from_slice(&v[(cy0 + cr) * bcw..(cy0 + cr + 1) * bcw]);
            }
        })
        .expect("band IDR");
    assert_eq!(actual_idr.annex_b, expected_idr.annex_b);

    // 2. Fallible `try_encode_planar_bands` with a foreign error type that does NOT
    //    implement `From<Error>`, verifying `std::error::Error::source()` chaining.
    let stage_err = band_enc
        .try_encode_planar_bands(w, h, FrameOptions::new(), |_band| {
            Err(CustomConverterError("corrupt source row"))
        })
        .expect_err("stage error propagated");
    assert_eq!(
        stage_err,
        BandEncodeError::Stage(CustomConverterError("corrupt source row"))
    );
    let boxed: Box<dyn StdError + Send + Sync> = Box::new(stage_err);
    assert!(boxed.to_string().contains("corrupt source row"));
    assert!(boxed.source().is_some());

    // Invalid odd geometry returns `BandEncodeError::Encode(Error::InvalidFrame(_))`
    // without invoking `fill_band`.
    let geom_err = band_enc
        .try_encode_planar_bands(w + 1, h, FrameOptions::new(), |_band| {
            panic!("fill_band must not run on invalid geometry");
            #[allow(unreachable_code)]
            Ok::<(), CustomConverterError>(())
        })
        .expect_err("odd width rejected");
    assert!(matches!(
        geom_err,
        BandEncodeError::Encode(Error::InvalidFrame(_))
    ));
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_encoder_moves_cleanly_across_threads_and_exposes_getters() {
    let mut encoder = Encoder::new(
        EncoderConfig::new()
            .with_backend(EncoderBackend::Cuda)
            .with_cuda_device(0)
            .with_constant_qp(28),
    )
    .expect("create CUDA encoder");
    assert_eq!(encoder.cuda_device(), None);
    assert_eq!(encoder.cuda_stream_priority(), None);

    let (w, h) = (128u32, 64u32);
    let y = vec![120u8; (w * h) as usize];
    let u = vec![128u8; ((w / 2) * (h / 2)) as usize];
    let v = vec![128u8; ((w / 2) * (h / 2)) as usize];
    let idr = encoder
        .encode(EncodeRequest::new(I420Planes::contiguous(w, h, &y, &u, &v)))
        .expect("CUDA IDR on thread A");
    assert!(idr.is_keyframe);
    assert_eq!(encoder.cuda_device(), Some(0));
    assert!(encoder.cuda_stream_priority().is_some());

    // Move active CUDA session across OS threads (`Send` + `CudaDeviceGuard`).
    std::thread::spawn(move || {
        let p = encoder
            .encode(EncodeRequest::new(I420Planes::contiguous(w, h, &y, &u, &v)))
            .expect("CUDA Inter on thread B");
        assert!(!p.is_keyframe);
        assert_eq!(encoder.cuda_device(), Some(0));
        assert!(encoder.cuda_stream_priority().is_some());
    })
    .join()
    .expect("CUDA worker thread joined cleanly");
}
