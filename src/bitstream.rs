//! Bitstream writer, Exp-Golomb (`ue`, `se`, `me`), Annex-B / RBSP emulation
//! prevention (§7.3.1, §7.4.1), ISO/IEC 14496-15 `avcC` framing, SPS (§7.3.2.1.1),
//! PPS (§7.3.2.2), and Slice Header (§7.3.3) serialization for ITU-T H.264
//! Constrained Baseline.

use crate::{
    spec_tables::{INTER_CBP_TO_CODENUM, LOG2_MAX_MV_LEN_HORIZ, LOG2_MAX_MV_LEN_VERT},
    ColorDescription, ColorMatrix, ColorRange,
};

/// MSB-first RBSP bit accumulator backed by a reusable `Vec<u8>`.
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    acc: u64,
    bits_in_acc: u32,
}

impl BitWriter {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            acc: 0,
            bits_in_acc: 0,
        }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.bytes.clear();
        self.acc = 0;
        self.bits_in_acc = 0;
    }

    #[inline]
    pub(crate) fn write_bit(&mut self, bit: u32) {
        self.write_bits(bit & 1, 1);
    }

    /// Append `n` (`0..=32`) low bits of `val`, MSB first.
    #[inline]
    pub(crate) fn write_bits(&mut self, val: u32, n: u32) {
        debug_assert!(n <= 32);
        if n == 0 {
            return;
        }
        let mask = if n == 32 { u64::MAX } else { (1u64 << n) - 1 };
        self.acc = (self.acc << n) | (u64::from(val) & mask);
        self.bits_in_acc += n;
        while self.bits_in_acc >= 8 {
            self.bits_in_acc -= 8;
            self.bytes.push((self.acc >> self.bits_in_acc) as u8);
        }
    }

    /// Pad with `0` bits to the next byte boundary (`pcm_alignment_zero_bit`, §7.3.5).
    #[inline]
    pub(crate) fn align_zero(&mut self) {
        let rem = self.bits_in_acc & 7;
        if rem != 0 {
            self.write_bits(0, 8 - rem);
        }
    }

    /// Append raw byte-aligned payload (used by `I_PCM` sample blocks, §7.3.5).
    #[inline]
    pub(crate) fn write_aligned_bytes(&mut self, raw: &[u8]) {
        debug_assert_eq!(self.bits_in_acc, 0);
        self.bytes.extend_from_slice(raw);
    }

    /// Unsigned Exp-Golomb `ue(v)` (§9.1).
    #[inline]
    pub(crate) fn write_ue(&mut self, val: u32) {
        let code_num = u64::from(val) + 1;
        let leading_zeros = 63 - code_num.leading_zeros();
        let total_bits = 2 * leading_zeros + 1;
        if total_bits <= 32 {
            self.write_bits(code_num as u32, total_bits);
        } else {
            self.write_bits(0, leading_zeros);
            self.write_bit(1);
            self.write_bits(code_num as u32, leading_zeros);
        }
    }

    /// Signed Exp-Golomb `se(v)` (§9.1.1).
    #[inline]
    pub(crate) fn write_se(&mut self, val: i32) {
        let code_num = if val <= 0 {
            val.unsigned_abs().wrapping_mul(2)
        } else {
            (val as u32) * 2 - 1
        };
        self.write_ue(code_num);
    }

    /// Mapped Exp-Golomb `me(v)` for Inter `coded_block_pattern` (Table 9-4).
    #[inline]
    pub(crate) fn write_me_inter(&mut self, cbp: u8) {
        debug_assert!((cbp as usize) < INTER_CBP_TO_CODENUM.len());
        self.write_ue(u32::from(INTER_CBP_TO_CODENUM[cbp as usize]));
    }

    /// Write `rbsp_trailing_bits()` (`rbsp_stop_one_bit = 1` + zero alignment bits, §7.3.2.11)
    /// and return the finished RBSP byte slice.
    pub(crate) fn finish_rbsp(&mut self) -> &[u8] {
        self.write_bit(1);
        self.align_zero();
        &self.bytes
    }

    #[cfg(test)]
    pub(crate) fn as_flushed_len_for_test(&self) -> usize {
        self.bytes.len()
    }
}

/// Serialize one start-code-free NAL unit (`nal_header` + `0x000003`-escaped `rbsp`,
/// §7.3.1, §7.4.1) into `out` starting at `out.len()`.
fn push_escaped_rbsp_bytes(out: &mut Vec<u8>, nal_ref_idc: u8, nal_unit_type: u8, rbsp: &[u8]) {
    debug_assert!(nal_ref_idc <= 3);
    debug_assert!(nal_unit_type <= 31);
    out.push((nal_ref_idc << 5) | (nal_unit_type & 0x1F));

    let mut zero_run = 0u32;
    for &byte in rbsp {
        if zero_run == 2 && byte <= 0x03 {
            out.push(0x03);
            zero_run = 0;
        }
        out.push(byte);
        if byte == 0x00 {
            zero_run += 1;
        } else {
            zero_run = 0;
        }
    }
}

/// Encode a standalone start-code-free NAL unit (`nal_header` + emulation-prevented `rbsp`).
pub(crate) fn encode_escaped_nal(nal_ref_idc: u8, nal_unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + rbsp.len() + rbsp.len() / 64);
    push_escaped_rbsp_bytes(&mut out, nal_ref_idc, nal_unit_type, rbsp);
    out
}

/// Single-owner Annex-B access-unit buffer pairing the contiguous `0x00000001`-prefixed
/// wire stream with exact start-code-free `(start, end)` NAL byte ranges so zero-copy
/// NAL iteration and `avcC` length-prefixed framing can never drift out of sync.
pub(crate) struct AnnexBBuffer {
    bytes: Vec<u8>,
    nal_ranges: Vec<(usize, usize)>,
}

impl AnnexBBuffer {
    pub(crate) fn with_capacity(byte_cap: usize, nal_cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(byte_cap),
            nal_ranges: Vec::with_capacity(nal_cap),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.bytes.clear();
        self.nal_ranges.clear();
    }

    /// Append an already-escaped start-code-free NAL unit (e.g. cached SPS or PPS).
    pub(crate) fn push_escaped_nal(&mut self, escaped_nal: &[u8]) {
        debug_assert!(!escaped_nal.is_empty());
        self.bytes.reserve(4 + escaped_nal.len());
        self.bytes.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        let start = self.bytes.len();
        self.bytes.extend_from_slice(escaped_nal);
        self.nal_ranges.push((start, self.bytes.len()));
    }

    /// Escape `rbsp` and append one Annex-B NAL unit (`0x00 0x00 0x00 0x01` + escaped NAL).
    pub(crate) fn append_rbsp_nal(&mut self, nal_ref_idc: u8, nal_unit_type: u8, rbsp: &[u8]) {
        self.bytes.reserve(5 + rbsp.len() + rbsp.len() / 64);
        self.bytes.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        let start = self.bytes.len();
        push_escaped_rbsp_bytes(&mut self.bytes, nal_ref_idc, nal_unit_type, rbsp);
        self.nal_ranges.push((start, self.bytes.len()));
    }

    /// Validate and append pre-escaped, `0x00000001`-delimited slice NAL bytes
    /// produced by the CUDA packer, recording each slice's start-code-free
    /// `(start, end)` range only after all lengths and start codes are verified.
    #[cfg(feature = "cuda")]
    pub(crate) fn append_packed_annex_b_slices(
        &mut self,
        packed: &[u8],
        slice_lens: &[u32],
    ) -> Result<(), crate::Error> {
        let mut cursor = 0usize;
        for (idx, &raw_len) in slice_lens.iter().enumerate() {
            let len = raw_len as usize;
            let end = cursor.checked_add(len).ok_or_else(|| {
                crate::Error::CudaError(format!("CUDA packed slice {idx} length overflow ({len})"))
            })?;
            if len < 5 || end > packed.len() || packed[cursor..cursor + 4] != [0, 0, 0, 1] {
                return Err(crate::Error::CudaError(format!(
                    "CUDA packed slice {idx} malformed (offset={cursor}, len={len}, total={})",
                    packed.len()
                )));
            }
            cursor = end;
        }
        if cursor != packed.len() {
            return Err(crate::Error::CudaError(format!(
                "CUDA packed slice length sum ({cursor}) does not match Annex-B payload ({})",
                packed.len()
            )));
        }

        let base = self.bytes.len();
        self.bytes.extend_from_slice(packed);
        self.nal_ranges.reserve(slice_lens.len());
        let mut off = base;
        for &raw_len in slice_lens {
            let len = raw_len as usize;
            self.nal_ranges.push((off + 4, off + len));
            off += len;
        }
        Ok(())
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(crate) fn nal_ranges(&self) -> &[(usize, usize)] {
        &self.nal_ranges
    }
}

/// Supported ITU-T H.264 Annex A `level_idc` tiers (`3.1` through `5.2`), sealing
/// SPS `level_idc` and RFC 6381 `avc1.42E0LL` codec strings into a single exhaustive type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum H264Level {
    L3_1 = 31,
    L3_2 = 32,
    L4_0 = 40,
    L4_1 = 41,
    L4_2 = 42,
    L5_0 = 50,
    L5_1 = 51,
    L5_2 = 52,
}

impl H264Level {
    #[inline]
    pub(crate) const fn idc(self) -> u8 {
        self as u8
    }

    /// RFC 6381 §3.3 `avc1.PPCCLL` codec identifier for Constrained Baseline (`0x42, 0xE0`).
    #[inline]
    pub(crate) const fn rfc6381_codec(self) -> &'static str {
        match self {
            Self::L3_1 => "avc1.42E01F",
            Self::L3_2 => "avc1.42E020",
            Self::L4_0 => "avc1.42E028",
            Self::L4_1 => "avc1.42E029",
            Self::L4_2 => "avc1.42E02A",
            Self::L5_0 => "avc1.42E032",
            Self::L5_1 => "avc1.42E033",
            Self::L5_2 => "avc1.42E034",
        }
    }
}

/// ITU-T H.264 Table A-1 & §A.3.1 `(level, MaxFS_mbs, MaxMBPS, Baseline_MaxBR_bps)` entries.
const H264_LEVEL_LIMITS: [(H264Level, u32, u32, u32); 8] = [
    (H264Level::L3_1, 3_600, 108_000, 14_000_000), // up to 1280x720@30, 14 Mbps
    (H264Level::L3_2, 5_120, 216_000, 20_000_000), // Level 3.2, 20 Mbps
    (H264Level::L4_0, 8_192, 245_760, 20_000_000), // up to 1920x1088@30, 20 Mbps
    (H264Level::L4_1, 8_192, 245_760, 50_000_000), // up to 1920x1088@30, 50 Mbps
    (H264Level::L4_2, 8_704, 522_240, 50_000_000), // up to 1920x1088@60, 50 Mbps
    (H264Level::L5_0, 22_080, 589_824, 135_000_000), // Level 5.0, 135 Mbps
    (H264Level::L5_1, 36_864, 983_040, 240_000_000), // up to 3840x2160@30, 240 Mbps
    (H264Level::L5_2, 36_864, 2_073_600, 240_000_000), // up to 3840x2160@60 / 4096x2048@60
];

/// Pick the lowest spec-compliant ITU-T H.264 [`H264Level`] covering `(mb_width, mb_height)`
/// at `fps` and `min_bitrate_bps` (Table A-1 `MaxFS`, `MaxMBPS`, and Baseline `MaxBR`, plus
/// §A.3.1 `PicWidthInMbs^2 <= 8 * MaxFS` and `FrameHeightInMbs^2 <= 8 * MaxFS`), or `None`
/// if the configuration exceeds Level 5.2.
pub(crate) fn select_level(
    mb_width: u32,
    mb_height: u32,
    fps: u32,
    min_bitrate_bps: u32,
) -> Option<H264Level> {
    let mbs_per_frame = mb_width.checked_mul(mb_height)?;
    let mbs_per_sec = mbs_per_frame.checked_mul(fps.max(1))?;
    let w_sq = u64::from(mb_width) * u64::from(mb_width);
    let h_sq = u64::from(mb_height) * u64::from(mb_height);
    for (level, max_fs, max_mbps, max_br_bps) in H264_LEVEL_LIMITS {
        let max_dim_sq = u64::from(max_fs) * 8;
        if mbs_per_frame <= max_fs
            && mbs_per_sec <= max_mbps
            && min_bitrate_bps <= max_br_bps
            && w_sq <= max_dim_sq
            && h_sq <= max_dim_sq
        {
            return Some(level);
        }
    }
    None
}

/// Serialize ISO/IEC 14496-15 §5.3.3.1 `AVCDecoderConfigurationRecord` (`avcC`)
/// from start-code-free escaped `sps_nal` and `pps_nal` (4-byte NAL length size).
pub(crate) fn encode_avcc_record(sps_nal: &[u8], pps_nal: &[u8]) -> Vec<u8> {
    debug_assert!(sps_nal.len() >= 4 && (sps_nal[0] & 0x1F) == 7);
    debug_assert!(!pps_nal.is_empty() && (pps_nal[0] & 0x1F) == 8);
    let sps_len = u16::try_from(sps_nal.len()).expect("SPS NAL fits in u16");
    let pps_len = u16::try_from(pps_nal.len()).expect("PPS NAL fits in u16");
    let mut out = Vec::with_capacity(11 + sps_nal.len() + pps_nal.len());
    out.push(0x01); // configurationVersion = 1
    out.push(sps_nal[1]); // AVCProfileIndication (66)
    out.push(sps_nal[2]); // profile_compatibility (0xE0)
    out.push(sps_nal[3]); // AVCLevelIndication (level_idc)
    out.push(0xFF); // 0b111111_00 | lengthSizeMinusOne (3 => 4-byte NAL length prefix)
    out.push(0xE1); // 0b111_00000 | numOfSequenceParameterSets (1)
    out.extend_from_slice(&sps_len.to_be_bytes());
    out.extend_from_slice(sps_nal);
    out.push(0x01); // numOfPictureParameterSets = 1
    out.extend_from_slice(&pps_len.to_be_bytes());
    out.extend_from_slice(pps_nal);
    out
}

/// Serialize Constrained Baseline start-code-free SPS NAL (`nal_unit_type = 7`,
/// `profile_idc = 66`, `constraint_set0..2_flag = 1`, `pic_order_cnt_type = 2`,
/// configurable VUI color/range + `max_num_reorder_frames = 0` and `max_dec_frame_buffering = 1`).
pub(crate) fn encode_sps_nal(
    width: u32,
    height: u32,
    level: H264Level,
    color: ColorDescription,
) -> Vec<u8> {
    let mb_width = width.div_ceil(16);
    let mb_height = height.div_ceil(16);
    let padded_w = mb_width * 16;
    let padded_h = mb_height * 16;
    let crop_right = (padded_w - width) / 2;
    let crop_bottom = (padded_h - height) / 2;

    let mut bw = BitWriter::with_capacity(32);
    bw.write_bits(66, 8); // profile_idc = 66 (Baseline)
    bw.write_bits(0xE0, 8); // constraint_set0=1, constraint_set1=1, constraint_set2=1, reserved=0
    bw.write_bits(u32::from(level.idc()), 8);
    bw.write_ue(0); // seq_parameter_set_id = 0
    bw.write_ue(0); // log2_max_frame_num_minus4 = 0 -> frame_num is u(4)
    bw.write_ue(2); // pic_order_cnt_type = 2 (decode == display order, zero reorder delay)
    bw.write_ue(1); // max_num_ref_frames = 1
    bw.write_bit(0); // gaps_in_frame_num_value_allowed_flag = 0
    bw.write_ue(mb_width - 1); // pic_width_in_mbs_minus1
    bw.write_ue(mb_height - 1); // pic_height_in_map_units_minus1
    bw.write_bit(1); // frame_mbs_only_flag = 1
    bw.write_bit(1); // direct_8x8_inference_flag = 1

    if crop_right > 0 || crop_bottom > 0 {
        bw.write_bit(1); // frame_cropping_flag = 1
        bw.write_ue(0); // frame_crop_left_offset
        bw.write_ue(crop_right); // frame_crop_right_offset (in CropUnitX = 2 px)
        bw.write_ue(0); // frame_crop_top_offset
        bw.write_ue(crop_bottom); // frame_crop_bottom_offset (in CropUnitY = 2 px)
    } else {
        bw.write_bit(0); // frame_cropping_flag = 0
    }

    // VUI parameters (§E.1.1, Tables E-3..E-5): signal color matrix/range + zero-reorder
    // restriction so hardware decoders (VideoToolbox / DXVA / VA-API) output immediately.
    let full_range_bit = match color.range {
        ColorRange::Limited => 0,
        ColorRange::Full => 1,
    };
    let color_code = match color.matrix {
        ColorMatrix::Bt601 => 6,       // SMPTE 170M / ITU-R BT.601-6
        ColorMatrix::Bt709 => 1,       // ITU-R BT.709-6
        ColorMatrix::Unspecified => 2, // Unspecified (Tables E-3..E-5)
    };
    bw.write_bit(1); // vui_parameters_present_flag = 1
    bw.write_bit(0); // aspect_ratio_info_present_flag = 0
    bw.write_bit(0); // overscan_info_present_flag = 0
    bw.write_bit(1); // video_signal_type_present_flag = 1
    bw.write_bits(5, 3); // video_format = 5 (Unspecified)
    bw.write_bit(full_range_bit); // video_full_range_flag
    bw.write_bit(1); // colour_description_present_flag = 1
    bw.write_bits(color_code, 8); // colour_primaries
    bw.write_bits(color_code, 8); // transfer_characteristics
    bw.write_bits(color_code, 8); // matrix_coefficients
    bw.write_bit(0); // chroma_loc_info_present_flag = 0
    bw.write_bit(0); // timing_info_present_flag = 0
    bw.write_bit(0); // nal_hrd_parameters_present_flag = 0
    bw.write_bit(0); // vcl_hrd_parameters_present_flag = 0
    bw.write_bit(0); // pic_struct_present_flag = 0
    bw.write_bit(1); // bitstream_restriction_flag = 1
    bw.write_bit(1); // motion_vectors_over_pic_boundaries_flag = 1
    bw.write_ue(0); // max_bytes_per_pic_denom = 0
    bw.write_ue(0); // max_bits_per_mb_denom = 0
    bw.write_ue(LOG2_MAX_MV_LEN_HORIZ); // log2_max_mv_length_horizontal
    bw.write_ue(LOG2_MAX_MV_LEN_VERT); // log2_max_mv_length_vertical
    bw.write_ue(0); // max_num_reorder_frames = 0
    bw.write_ue(1); // max_dec_frame_buffering = 1

    let rbsp = bw.finish_rbsp();
    encode_escaped_nal(3, 7, rbsp)
}

/// Serialize Constrained Baseline start-code-free PPS NAL (`nal_unit_type = 8`, CAVLC,
/// `pic_init_qp = 26`, `deblocking_filter_control_present_flag = 1`).
pub(crate) fn encode_pps_nal() -> Vec<u8> {
    let mut bw = BitWriter::with_capacity(16);
    bw.write_ue(0); // pic_parameter_set_id = 0
    bw.write_ue(0); // seq_parameter_set_id = 0
    bw.write_bit(0); // entropy_coding_mode_flag = 0 (CAVLC)
    bw.write_bit(0); // bottom_field_pic_order_in_frame_present_flag = 0
    bw.write_ue(0); // num_slice_groups_minus1 = 0
    bw.write_ue(0); // num_ref_idx_l0_default_active_minus1 = 0 (1 active L0 reference)
    bw.write_ue(0); // num_ref_idx_l1_default_active_minus1 = 0
    bw.write_bit(0); // weighted_pred_flag = 0
    bw.write_bits(0, 2); // weighted_bipred_idc = 0
    bw.write_se(0); // pic_init_qp_minus26 = 0
    bw.write_se(0); // pic_init_qs_minus26 = 0
    bw.write_se(0); // chroma_qp_index_offset = 0
    bw.write_bit(1); // deblocking_filter_control_present_flag = 1
    bw.write_bit(0); // constrained_intra_pred_flag = 0
    bw.write_bit(0); // redundant_pic_cnt_present_flag = 0

    let rbsp = bw.finish_rbsp();
    encode_escaped_nal(3, 8, rbsp)
}

/// Write `slice_header()` (§7.3.3) with `disable_deblocking_filter_idc = 1`.
pub(crate) fn write_slice_header(
    bw: &mut BitWriter,
    first_mb_in_slice: u32,
    is_idr: bool,
    frame_num_mod16: u8,
    idr_pic_id: u16,
    qp: u8,
) {
    bw.write_ue(first_mb_in_slice);
    bw.write_ue(if is_idr { 2 } else { 0 }); // slice_type: 2 = I, 0 = P
    bw.write_ue(0); // pic_parameter_set_id = 0
    bw.write_bits(u32::from(frame_num_mod16 & 0x0F), 4); // frame_num: u(4)
    if is_idr {
        bw.write_ue(u32::from(idr_pic_id));
        // dec_ref_pic_marking() for IDR (nal_unit_type == 5):
        bw.write_bit(0); // no_output_of_prior_pics_flag = 0
        bw.write_bit(0); // long_term_reference_flag = 0
    } else {
        bw.write_bit(0); // num_ref_idx_active_override_flag = 0
        bw.write_bit(0); // ref_pic_list_modification_flag_l0 = 0
                         // dec_ref_pic_marking() for non-IDR reference picture (nal_ref_idc != 0):
        bw.write_bit(0); // adaptive_ref_pic_marking_mode_flag = 0 (sliding window)
    }
    bw.write_se(i32::from(qp) - 26); // slice_qp_delta
    bw.write_ue(1); // disable_deblocking_filter_idc = 1 (legally disable deblocking)
}
