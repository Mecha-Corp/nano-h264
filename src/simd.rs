//! Multi-slice nano-h264 SIMD/CPU reference encoder core (ARM64 NEON,
//! x86_64 SSE2 `psadbw`, and portable scalar fallback).

use crate::{
    bitstream::{write_slice_header, AnnexBBuffer, BitWriter},
    cavlc::{cavlc_block_max_bits, predict_nc, write_residual_block_cavlc},
    spec_tables::{
        IPCM_MB_BYTES, LUMA_4X4_BLOCK_XY, MAX_MB_HEADER_BITS, MAX_MB_LAYER_BITS, MAX_MV_X_PX,
        MAX_MV_Y_PX, MIN_MV_X_PX, MIN_MV_Y_PX, PROJ_BANDS,
    },
    transform::{
        chroma_qp, dequantize_4x4, forward_dct4x4, forward_hadamard2x2, forward_hadamard4x4,
        inverse_dct4x4_add, inverse_hadamard2x2_dequant, inverse_hadamard4x4_dequant, quantize_4x4,
        quantize_hadamard2x2, quantize_hadamard4x4,
    },
    FrameEncodeStats, SkipThresholds,
};

/// Quarter-pel motion vector `(mv_x_qpel, mv_y_qpel)`.
type MvQpel = (i16, i16);

/// Per-macroblock motion state tracked across a slice for §8.4.1.1 / §8.4.1.3 `mvP`.
#[derive(Clone, Copy, Default)]
struct MbMotionInfo {
    /// `true` for Inter (`P_SKIP` or `P_L0_16x16`, `refIdxL0 == 0`), `false` for Intra (`refIdxL0 == -1`).
    is_inter: bool,
    mv: MvQpel,
}

/// Per-macroblock CAVLC non-zero coefficient counts (`TotalCoeff`) retained for right/bottom neighbors.
#[derive(Clone, Copy, Default)]
struct MbNzCounts {
    /// `4x4` luma block `TotalCoeff` in `[by4][bx4]` (`0..4, 0..4`).
    luma: [[u8; 4]; 4],
    /// `4x4` chroma block `TotalCoeff` in `[iCbCr][cy4][cx4]` (`0..2, 0..2, 0..2`).
    chroma: [[[u8; 2]; 2]; 2],
}

/// Compact SoA header for a pre-analyzed Inter macroblock (`Simd` backend).
///
/// Separating headers from [`AnalyzedInterMbCoeffs`] lets `P_SKIP` and
/// zero-residual `P_L0_16x16` (`cbp == 0`) macroblocks pack without touching
/// coefficient cache lines.
#[derive(Clone, Copy, Default)]
pub(crate) struct AnalyzedInterMbHeader {
    /// Selected full-pel horizontal motion vector in quarter-pel units (`4 * dx`).
    pub mv_x_qpel: i16,
    /// Selected full-pel vertical motion vector in quarter-pel units (`4 * dy`).
    pub mv_y_qpel: i16,
    /// `CodedBlockPatternLuma` (`0..=15`, bit `i8x8` set when quadrant has non-zero coeffs).
    pub cbp_luma: u8,
    /// `CodedBlockPatternChroma` (`0 = none`, `1 = DC only`, `2 = DC + AC`).
    pub cbp_chroma: u8,
    /// Non-zero if any quantized coefficient overflowed CAVLC (`> 2040`), requiring `I_PCM`.
    pub force_ipcm: u8,
}

/// Quantized residual coefficients for a non-skipped Inter macroblock (`Simd` backend).
/// Only read by [`pack_inter_slices`] when `force_ipcm == 0 && (cbp_luma | cbp_chroma) != 0`.
#[derive(Clone, Copy, Default)]
pub(crate) struct AnalyzedInterMbCoeffs {
    /// Quantized zig-zag luma `4x4` blocks in hierarchical Z-scan `0..16`.
    pub luma_q: [[i16; 16]; 16],
    /// Quantized `2x2` Chroma DC `[Cb, Cr]`.
    pub chroma_dc_q: [[i16; 4]; 2],
    /// Quantized zig-zag `4x4` Chroma AC `[Cb, Cr][0..4]` (`q[0] = 0`).
    pub chroma_ac_q: [[[i16; 16]; 4]; 2],
}

#[inline]
fn cast_ipcm_bytes(buf: &[[i16; 16]; 16]) -> &[u8; IPCM_MB_BYTES] {
    const _: () = assert!(std::mem::size_of::<[[i16; 16]; 16]>() >= IPCM_MB_BYTES);
    // SAFETY: `[[i16; 16]; 16]` is 512 initialized contiguous bytes (`>= 384`).
    unsafe { &*buf.as_ptr().cast::<[u8; IPCM_MB_BYTES]>() }
}

#[inline]
fn cast_ipcm_bytes_mut(buf: &mut [[i16; 16]; 16]) -> &mut [u8; IPCM_MB_BYTES] {
    const _: () = assert!(std::mem::size_of::<[[i16; 16]; 16]>() >= IPCM_MB_BYTES);
    // SAFETY: `[[i16; 16]; 16]` is 512 initialized contiguous bytes (`>= 384`).
    unsafe { &mut *buf.as_mut_ptr().cast::<[u8; IPCM_MB_BYTES]>() }
}

impl AnalyzedInterMbCoeffs {
    /// Borrow the 384-byte raw `I_PCM` pixel payload stored inside `self.luma_q` (`512 B`)
    /// whenever `AnalyzedInterMbHeader::force_ipcm != 0`.
    #[inline]
    pub(crate) fn ipcm_bytes(&self) -> &[u8; IPCM_MB_BYTES] {
        cast_ipcm_bytes(&self.luma_q)
    }

    #[inline]
    pub(crate) fn ipcm_bytes_mut(&mut self) -> &mut [u8; IPCM_MB_BYTES] {
        cast_ipcm_bytes_mut(&mut self.luma_q)
    }
}

/// Pre-analyzed Intra `I_16x16` macroblock for the `Simd` backend IDR pass.
#[derive(Clone, Copy)]
pub(crate) struct AnalyzedIntraMb {
    /// `Intra16x16PredMode` (`0 = Vertical`, `1 = Horizontal`, `2 = DC`).
    pub pred_mode: u8,
    /// `0` or `15` per Table 7-11.
    pub cbp_luma: u8,
    /// `0`, `1`, or `2` per Table 7-11.
    pub cbp_chroma: u8,
    /// Non-zero if any quantized coefficient overflowed CAVLC (`> 2040`) or §A.3.1(h) (`> 3200` bits).
    pub force_ipcm: u8,
    /// Quantized zig-zag `4x4` Hadamard Luma DC (`0..16`).
    pub luma_dc_q_zz: [i16; 16],
    /// Quantized zig-zag `4x4` Luma AC (`0..16`, `q[0] = 0`) in hierarchical Z-scan `0..16`.
    pub luma_ac_q: [[i16; 16]; 16],
    /// Quantized `2x2` Chroma DC `[Cb, Cr]`.
    pub chroma_dc_q: [[i16; 4]; 2],
    /// Quantized zig-zag `4x4` Chroma AC `[Cb, Cr][0..4]` (`q[0] = 0`).
    pub chroma_ac_q: [[[i16; 16]; 4]; 2],
}

impl AnalyzedIntraMb {
    /// Borrow the 384-byte raw `I_PCM` pixel payload stored inside `self.luma_ac_q` (`512 B`)
    /// whenever `self.force_ipcm != 0`.
    #[inline]
    pub(crate) fn ipcm_bytes(&self) -> &[u8; IPCM_MB_BYTES] {
        cast_ipcm_bytes(&self.luma_ac_q)
    }

    #[inline]
    pub(crate) fn ipcm_bytes_mut(&mut self) -> &mut [u8; IPCM_MB_BYTES] {
        cast_ipcm_bytes_mut(&mut self.luma_ac_q)
    }
}

impl Default for AnalyzedIntraMb {
    fn default() -> Self {
        Self {
            pred_mode: 2,
            cbp_luma: 0,
            cbp_chroma: 0,
            force_ipcm: 0,
            luma_dc_q_zz: [0; 16],
            luma_ac_q: [[0; 16]; 16],
            chroma_dc_q: [[0; 4]; 2],
            chroma_ac_q: [[[0; 16]; 4]; 2],
        }
    }
}

/// Padded `(mb_width * 16) x (mb_height * 16)` planar 4:2:0 frame buffer.
pub(crate) struct PaddedFrame {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub padded_w: usize,
    pub padded_h: usize,
}

impl PaddedFrame {
    pub(crate) fn new(padded_w: usize, padded_h: usize) -> Self {
        let luma = padded_w * padded_h;
        let chroma = (padded_w / 2) * (padded_h / 2);
        Self {
            y: vec![16; luma],
            u: vec![128; chroma],
            v: vec![128; chroma],
            padded_w,
            padded_h,
        }
    }
}

/// Accumulate one `padded_w` luma row into 4-band `(row_proj, col_proj)` using
/// ARM64 NEON or x86_64 SSE2 `psadbw`.
#[inline]
fn accumulate_luma_row_projection(
    row: &[u8],
    r: usize,
    h: usize,
    band_h: usize,
    band_w16: usize,
    row_proj: &mut [u32],
    col_proj: &mut [u32],
) {
    let w = row.len();
    assert!(
        w % 16 == 0,
        "luma projection row width must be a multiple of 16"
    );
    let hb = (r / band_h).min(PROJ_BANDS - 1);
    let col_band = &mut col_proj[hb * w..(hb + 1) * w];

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `w` is a multiple of 16 (`padded_w = mb_width * 16`) and slices are in-bounds.
        unsafe {
            use std::arch::aarch64::{
                vaddlvq_u8, vaddq_u32, vget_low_u16, vget_low_u8, vld1q_u32, vld1q_u8,
                vmovl_high_u16, vmovl_high_u8, vmovl_u16, vmovl_u8, vst1q_u32,
            };
            let mut c = 0usize;
            while c < w {
                let vb = (c / band_w16).min(PROJ_BANDS - 1);
                let v = vld1q_u8(row.as_ptr().add(c));
                row_proj[vb * h + r] += u32::from(vaddlvq_u8(v));

                let lo16 = vmovl_u8(vget_low_u8(v));
                let hi16 = vmovl_high_u8(v);
                let p0 = vmovl_u16(vget_low_u16(lo16));
                let p1 = vmovl_high_u16(lo16);
                let p2 = vmovl_u16(vget_low_u16(hi16));
                let p3 = vmovl_high_u16(hi16);
                let ptr = col_band.as_mut_ptr().add(c);
                vst1q_u32(ptr, vaddq_u32(vld1q_u32(ptr), p0));
                vst1q_u32(ptr.add(4), vaddq_u32(vld1q_u32(ptr.add(4)), p1));
                vst1q_u32(ptr.add(8), vaddq_u32(vld1q_u32(ptr.add(8)), p2));
                vst1q_u32(ptr.add(12), vaddq_u32(vld1q_u32(ptr.add(12)), p3));
                c += 16;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `x86_64` guarantees baseline SSE2, `w` is a multiple of 16, and slices are in-bounds.
        unsafe {
            use std::arch::x86_64::{
                __m128i, _mm_add_epi32, _mm_cvtsi128_si64, _mm_loadu_si128, _mm_sad_epu8,
                _mm_setzero_si128, _mm_srli_si128, _mm_storeu_si128, _mm_unpackhi_epi16,
                _mm_unpackhi_epi8, _mm_unpacklo_epi16, _mm_unpacklo_epi8,
            };
            let zero = _mm_setzero_si128();
            let mut c = 0usize;
            while c < w {
                let vb = (c / band_w16).min(PROJ_BANDS - 1);
                let v = _mm_loadu_si128(row.as_ptr().add(c).cast::<__m128i>());
                let sad = _mm_sad_epu8(v, zero);
                let sum16 =
                    (_mm_cvtsi128_si64(sad) + _mm_cvtsi128_si64(_mm_srli_si128::<8>(sad))) as u32;
                row_proj[vb * h + r] += sum16;

                let lo16 = _mm_unpacklo_epi8(v, zero);
                let hi16 = _mm_unpackhi_epi8(v, zero);
                let p0 = _mm_unpacklo_epi16(lo16, zero);
                let p1 = _mm_unpackhi_epi16(lo16, zero);
                let p2 = _mm_unpacklo_epi16(hi16, zero);
                let p3 = _mm_unpackhi_epi16(hi16, zero);
                let ptr = col_band.as_mut_ptr().add(c).cast::<__m128i>();
                _mm_storeu_si128(ptr, _mm_add_epi32(_mm_loadu_si128(ptr), p0));
                _mm_storeu_si128(ptr.add(1), _mm_add_epi32(_mm_loadu_si128(ptr.add(1)), p1));
                _mm_storeu_si128(ptr.add(2), _mm_add_epi32(_mm_loadu_si128(ptr.add(2)), p2));
                _mm_storeu_si128(ptr.add(3), _mm_add_epi32(_mm_loadu_si128(ptr.add(3)), p3));
                c += 16;
            }
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for (c, &px) in row.iter().enumerate() {
            let v = u32::from(px);
            let vb = (c / band_w16).min(PROJ_BANDS - 1);
            row_proj[vb * h + r] += v;
            col_band[c] += v;
        }
    }
}

fn replicate_plane_borders_in_place(
    plane: &mut [u8],
    stride: usize,
    valid_w: usize,
    valid_rows: usize,
    total_rows: usize,
) {
    if valid_w < stride {
        for r in 0..valid_rows {
            let row = &mut plane[r * stride..(r + 1) * stride];
            let edge = row[valid_w - 1];
            row[valid_w..].fill(edge);
        }
    }
    if valid_rows < total_rows {
        let (head, tail) = plane.split_at_mut(valid_rows * stride);
        let last_row = &head[(valid_rows - 1) * stride..valid_rows * stride];
        for r in 0..(total_rows - valid_rows) {
            tail[r * stride..(r + 1) * stride].copy_from_slice(last_row);
        }
    }
}

/// Replicate right/bottom macroblock borders in cached `cur_padded` after a single-pass
/// caller band fill (`0..src_h`) and compute 4-band 1D projections + `4x` luma thumbnail.
pub(crate) fn finalize_padded_and_project(
    cur_padded: &mut PaddedFrame,
    src_w: usize,
    src_h: usize,
    row_proj: &mut Vec<u32>,
    col_proj: &mut Vec<u32>,
    thumb_4x: &mut Vec<u8>,
) {
    let padded_w = cur_padded.padded_w;
    let padded_h = cur_padded.padded_h;
    debug_assert!(padded_w % 16 == 0 && padded_h % 16 == 0);
    replicate_plane_borders_in_place(&mut cur_padded.y, padded_w, src_w, src_h, padded_h);
    replicate_plane_borders_in_place(
        &mut cur_padded.u,
        padded_w / 2,
        src_w / 2,
        src_h / 2,
        padded_h / 2,
    );
    replicate_plane_borders_in_place(
        &mut cur_padded.v,
        padded_w / 2,
        src_w / 2,
        src_h / 2,
        padded_h / 2,
    );

    let tw = padded_w / 4;
    let th = padded_h / 4;
    row_proj.clear();
    row_proj.resize(PROJ_BANDS * padded_h, 0);
    col_proj.clear();
    col_proj.resize(PROJ_BANDS * padded_w, 0);
    thumb_4x.clear();
    thumb_4x.resize(tw * th, 16);

    let band_h = (padded_h / PROJ_BANDS).max(1);
    let band_w16 = ((padded_w / 16) / PROJ_BANDS).max(1) * 16;
    for r in 0..padded_h {
        let row = &cur_padded.y[r * padded_w..(r + 1) * padded_w];
        accumulate_luma_row_projection(row, r, padded_h, band_h, band_w16, row_proj, col_proj);
        if (r & 3) == 0 {
            let dst_t = &mut thumb_4x[(r / 4) * tw..(r / 4 + 1) * tw];
            for (c4, slot) in dst_t.iter_mut().enumerate() {
                *slot = row[c4 * 4];
            }
        }
    }
}

/// Estimate global full-pel integer motion `(dx, dy)` (`ref(x + dx, y + dy) ≈ cur(x, y)`)
/// from 4-band 1D luma projections verified against the `4x` subsampled 2D luma thumbnail
/// so large horizontal pans on periodic 2D textures (tiled floors, checkerboards) never
/// induce spurious orthogonal 1D projection aliasing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn estimate_global_mv_1d(
    cur_rows: &[u32],
    cur_cols: &[u32],
    ref_rows: &[u32],
    ref_cols: &[u32],
    cur_thumb: &[u8],
    ref_thumb: &[u8],
    padded_w: usize,
    padded_h: usize,
    search_range: i16,
    prior_px: Option<(i16, i16)>,
) -> (i16, i16) {
    let (raw_cx, raw_cy) = prior_px.unwrap_or((0, 0));
    let center_x = raw_cx.clamp(MIN_MV_X_PX, MAX_MV_X_PX);
    let center_y = raw_cy.clamp(MIN_MV_Y_PX, MAX_MV_Y_PX);
    let dx_1d = best_1d_shift_banded(cur_cols, ref_cols, center_x, search_range)
        .clamp(MIN_MV_X_PX, MAX_MV_X_PX);
    let dy_1d = best_1d_shift_banded(cur_rows, ref_rows, center_y, search_range)
        .clamp(MIN_MV_Y_PX, MAX_MV_Y_PX);

    let tw = padded_w / 4;
    let th = padded_h / 4;
    if cur_thumb.len() != tw * th || ref_thumb.len() != tw * th || tw < 8 || th < 8 {
        return (dx_1d, dy_1d);
    }

    let thumb_cost = |(dx, dy): (i16, i16)| -> u64 {
        let sx = (i32::from(dx) + 2).div_euclid(4);
        let sy = (i32::from(dy) + 2).div_euclid(4);
        let y_start = 2.max(-sy) as usize;
        let y_end = ((th as i32 - 2).min(th as i32 - sy)).max(0) as usize;
        let x_start = 2.max(-sx) as usize;
        let x_end = ((tw as i32 - 2).min(tw as i32 - sx)).max(0) as usize;
        if y_end <= y_start + 2 || x_end <= x_start + 2 {
            return u64::MAX;
        }
        let mut sad = 0u64;
        let mut count = 0u64;
        let step_y = ((y_end - y_start) / 16).max(1);
        let step_x = ((x_end - x_start) / 16).max(1);
        let mut r = y_start;
        while r < y_end {
            let rr = (r as i32 + sy) as usize;
            let cr_row = &cur_thumb[r * tw..(r + 1) * tw];
            let pr_row = &ref_thumb[rr * tw..(rr + 1) * tw];
            let mut c = x_start;
            while c < x_end {
                let cc = (c as i32 + sx) as usize;
                sad += u64::from(cr_row[c].abs_diff(pr_row[cc]));
                count += 1;
                c += step_x;
            }
            r += step_y;
        }
        (sad * 1024) / count.max(1) + if (dx, dy) == (0, 0) { 0 } else { 64 }
    };

    let cands = [
        (0i16, 0i16),
        (dx_1d, dy_1d),
        (dx_1d, center_y),
        (center_x, dy_1d),
        (center_x, center_y),
    ];
    let zero_cost = thumb_cost((0, 0));
    let mut best_mv = (0i16, 0i16);
    let mut best_cost = zero_cost;
    for cand in cands {
        let cost = thumb_cost(cand);
        if cost < best_cost {
            best_cost = cost;
            best_mv = cand;
        }
    }
    if best_mv != (0, 0) && best_cost.saturating_mul(10) < zero_cost.saturating_mul(9) {
        best_mv
    } else {
        (0, 0)
    }
}

fn best_1d_shift_banded(cur: &[u32], prev: &[u32], center: i16, radius: i16) -> i16 {
    if cur.len() != prev.len() || cur.len() < PROJ_BANDS * 16 {
        return 0;
    }
    let n = (cur.len() / PROJ_BANDS) as i32;
    let margin = i32::from(radius).max(16).min(n / 4);
    if n <= 2 * margin + 4 {
        return 0;
    }
    let eval_cost = |shift: i16| -> u64 {
        let s = i32::from(shift);
        let start = margin.max(-s);
        let end = (n - margin).min(n - s);
        if end <= start + 4 {
            return u64::MAX;
        }
        let mut sad = 0u64;
        for band in 0..PROJ_BANDS {
            let base = band * (n as usize);
            let cb = &cur[base..base + (n as usize)];
            let pb = &prev[base..base + (n as usize)];
            for i in start..end {
                sad += u64::from(cb[i as usize].abs_diff(pb[(i + s) as usize]));
            }
        }
        // Normalize per sample + tiny zero-motion tie-breaker so flat uniform scenes keep `(0, 0)`.
        let len = ((end - start) as u64) * (PROJ_BANDS as u64);
        (sad * 1024) / len + if shift == 0 { 0 } else { 64 }
    };

    let mut best_shift = 0i16;
    let mut best_cost = eval_cost(0);
    let min_s = center.saturating_sub(radius).max(-(n as i16 / 3));
    let max_s = center.saturating_add(radius).min(n as i16 / 3);
    for s in min_s..=max_s {
        let cost = eval_cost(s);
        if cost < best_cost {
            best_cost = cost;
            best_shift = s;
        }
    }
    // Require meaningful improvement (>12%) over `(0, 0)` before committing a global pan MV.
    let zero_cost = eval_cost(0);
    if best_shift != 0 && best_cost.saturating_mul(8) < zero_cost.saturating_mul(7) {
        best_shift
    } else {
        0
    }
}

/// Fast `16x16` Sum of Absolute Differences (`SAD`), accelerated with ARM64 NEON
/// on `aarch64` and SSE2 `psadbw` (`_mm_sad_epu8`) on `x86_64`.
#[inline]
fn sad_16x16(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `aarch64` guarantees baseline NEON, and bounds are asserted before raw loads.
        assert!(a.len() >= 15 * a_stride + 16 && b.len() >= 15 * b_stride + 16);
        unsafe { sad_16x16_neon(a.as_ptr(), a_stride, b.as_ptr(), b_stride) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `x86_64` guarantees baseline SSE2, and bounds are asserted before raw loads.
        assert!(a.len() >= 15 * a_stride + 16 && b.len() >= 15 * b_stride + 16);
        unsafe { sad_16x16_sse2(a.as_ptr(), a_stride, b.as_ptr(), b_stride) }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let mut sad = 0u32;
        for r in 0..16 {
            let ar = &a[r * a_stride..r * a_stride + 16];
            let br = &b[r * b_stride..r * b_stride + 16];
            for c in 0..16 {
                sad += u32::from(ar[c].abs_diff(br[c]));
            }
        }
        sad
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn sad_16x16_sse2(a: *const u8, a_stride: usize, b: *const u8, b_stride: usize) -> u32 {
    use std::arch::x86_64::{
        __m128i, _mm_add_epi64, _mm_cvtsi128_si64, _mm_loadu_si128, _mm_sad_epu8,
        _mm_setzero_si128, _mm_srli_si128,
    };
    // SAFETY: Caller guarantees `x86_64` SSE2 baseline and valid 16x16 strided pointers.
    unsafe {
        let mut acc = _mm_setzero_si128();
        for r in 0..16 {
            let va = _mm_loadu_si128(a.add(r * a_stride).cast::<__m128i>());
            let vb = _mm_loadu_si128(b.add(r * b_stride).cast::<__m128i>());
            acc = _mm_add_epi64(acc, _mm_sad_epu8(va, vb));
        }
        let lo = _mm_cvtsi128_si64(acc);
        let hi = _mm_cvtsi128_si64(_mm_srli_si128::<8>(acc));
        (lo + hi) as u32
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn sad_16x16_neon(a: *const u8, a_stride: usize, b: *const u8, b_stride: usize) -> u32 {
    use std::arch::aarch64::{vabdq_u8, vaddvq_u16, vdupq_n_u16, vld1q_u8, vpadalq_u8};
    // SAFETY: Caller guarantees `aarch64` NEON baseline and valid 16x16 strided pointers.
    unsafe {
        let mut acc = vdupq_n_u16(0);
        for r in 0..16 {
            let va = vld1q_u8(a.add(r * a_stride));
            let vb = vld1q_u8(b.add(r * b_stride));
            let diff = vabdq_u8(va, vb);
            acc = vpadalq_u8(acc, diff);
        }
        u32::from(vaddvq_u16(acc))
    }
}

#[inline]
fn sad_8x8(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `aarch64` guarantees baseline NEON, and bounds are asserted before raw loads.
        assert!(a.len() >= 7 * a_stride + 8 && b.len() >= 7 * b_stride + 8);
        unsafe {
            use std::arch::aarch64::{vabd_u8, vaddlv_u16, vdup_n_u16, vld1_u8, vpadal_u8};
            let mut acc = vdup_n_u16(0);
            for r in 0..8 {
                let va = vld1_u8(a.as_ptr().add(r * a_stride));
                let vb = vld1_u8(b.as_ptr().add(r * b_stride));
                acc = vpadal_u8(acc, vabd_u8(va, vb));
            }
            vaddlv_u16(acc)
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `x86_64` guarantees baseline SSE2, and bounds are asserted before raw loads.
        assert!(a.len() >= 7 * a_stride + 8 && b.len() >= 7 * b_stride + 8);
        unsafe {
            use std::arch::x86_64::{
                __m128i, _mm_add_epi64, _mm_cvtsi128_si64, _mm_loadl_epi64, _mm_sad_epu8,
                _mm_setzero_si128,
            };
            let mut acc = _mm_setzero_si128();
            for r in 0..8 {
                let va = _mm_loadl_epi64(a.as_ptr().add(r * a_stride).cast::<__m128i>());
                let vb = _mm_loadl_epi64(b.as_ptr().add(r * b_stride).cast::<__m128i>());
                acc = _mm_add_epi64(acc, _mm_sad_epu8(va, vb));
            }
            _mm_cvtsi128_si64(acc) as u32
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let mut sad = 0u32;
        for r in 0..8 {
            let ar = &a[r * a_stride..r * a_stride + 8];
            let br = &b[r * b_stride..r * b_stride + 8];
            for c in 0..8 {
                sad += u32::from(ar[c].abs_diff(br[c]));
            }
        }
        sad
    }
}

/// Extract a clamped full-pel `16x16` luma prediction block from `ref_y` (§8.4.2.1).
#[inline]
fn extract_luma_pred_16x16(
    ref_y: &[u8],
    w: usize,
    h: usize,
    x0: i32,
    y0: i32,
    dst: &mut [u8; 256],
) {
    if x0 >= 0 && y0 >= 0 && (x0 as usize) + 16 <= w && (y0 as usize) + 16 <= h {
        let ux = x0 as usize;
        let uy = y0 as usize;
        for r in 0..16 {
            let src_off = (uy + r) * w + ux;
            dst[r * 16..(r + 1) * 16].copy_from_slice(&ref_y[src_off..src_off + 16]);
        }
    } else {
        let max_x = (w - 1) as i32;
        let max_y = (h - 1) as i32;
        for r in 0..16 {
            let ry = (y0 + r as i32).clamp(0, max_y) as usize;
            let row = &ref_y[ry * w..(ry + 1) * w];
            for c in 0..16 {
                let rx = (x0 + c as i32).clamp(0, max_x) as usize;
                dst[r * 16 + c] = row[rx];
            }
        }
    }
}

/// Evaluate `16x16` luma SAD at candidate origin `(x0, y0)` directly against `ref_y`
/// without copying 256 bytes onto the stack whenever the block lies in-bounds.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_luma_cand_sad(
    cur_mb: &[u8],
    cur_stride: usize,
    ref_y: &[u8],
    w: usize,
    h: usize,
    x0: i32,
    y0: i32,
    border_scratch: &mut [u8; 256],
) -> u32 {
    if x0 >= 0 && y0 >= 0 && (x0 as usize) + 16 <= w && (y0 as usize) + 16 <= h {
        sad_16x16(
            cur_mb,
            cur_stride,
            &ref_y[(y0 as usize) * w + (x0 as usize)..],
            w,
        )
    } else {
        extract_luma_pred_16x16(ref_y, w, h, x0, y0, border_scratch);
        sad_16x16(cur_mb, cur_stride, border_scratch, 16)
    }
}

/// Exact ITU-T H.264 §8.4.2.2.2 4:2:0 eighth-pel bilinear chroma motion compensation
/// into an `8x8` block (`mv_qpel` is in luma quarter-pel units, equal to 4:2:0
/// chroma eighth-pel units).
#[inline]
fn extract_chroma_pred_8x8(
    ref_c: &[u8],
    cw: usize,
    ch: usize,
    mb_cx: i32,
    mb_cy: i32,
    mv_qpel: MvQpel,
    dst: &mut [u8; 64],
) {
    let dx_int = i32::from(mv_qpel.0).div_euclid(8);
    let dy_int = i32::from(mv_qpel.1).div_euclid(8);
    let fx = i32::from(mv_qpel.0).rem_euclid(8);
    let fy = i32::from(mv_qpel.1).rem_euclid(8);
    let x0 = mb_cx + dx_int;
    let y0 = mb_cy + dy_int;
    let max_x = (cw - 1) as i32;
    let max_y = (ch - 1) as i32;

    if fx == 0 && fy == 0 {
        if x0 >= 0 && y0 >= 0 && (x0 as usize) + 8 <= cw && (y0 as usize) + 8 <= ch {
            let ux = x0 as usize;
            let uy = y0 as usize;
            for r in 0..8 {
                let off = (uy + r) * cw + ux;
                dst[r * 8..(r + 1) * 8].copy_from_slice(&ref_c[off..off + 8]);
            }
        } else {
            for r in 0..8 {
                let ry = (y0 + r as i32).clamp(0, max_y) as usize;
                for c in 0..8 {
                    let rx = (x0 + c as i32).clamp(0, max_x) as usize;
                    dst[r * 8 + c] = ref_c[ry * cw + rx];
                }
            }
        }
        return;
    }

    let w00 = (8 - fx) * (8 - fy);
    let w10 = fx * (8 - fy);
    let w01 = (8 - fx) * fy;
    let w11 = fx * fy;
    for r in 0..8 {
        let ry0 = (y0 + r as i32).clamp(0, max_y) as usize;
        let ry1 = (y0 + r as i32 + 1).clamp(0, max_y) as usize;
        for c in 0..8 {
            let rx0 = (x0 + c as i32).clamp(0, max_x) as usize;
            let rx1 = (x0 + c as i32 + 1).clamp(0, max_x) as usize;
            let a = i32::from(ref_c[ry0 * cw + rx0]);
            let b = i32::from(ref_c[ry0 * cw + rx1]);
            let c_px = i32::from(ref_c[ry1 * cw + rx0]);
            let d = i32::from(ref_c[ry1 * cw + rx1]);
            dst[r * 8 + c] = ((w00 * a + w10 * b + w01 * c_px + w11 * d + 32) >> 6) as u8;
        }
    }
}

/// Exact ITU-T H.264 §8.4.1.3.1 `16x16` L0 motion vector predictor `mvP` and
/// §8.4.1.1 `P_SKIP` motion vector `mv_skip`.
#[inline]
fn predict_mvp_and_skip(
    mb_x: usize,
    mb_y: usize,
    mb_width: usize,
    slice_start_mb_y: usize,
    left: Option<MbMotionInfo>,
    top_row: &[MbMotionInfo],
    top_left_corner: Option<MbMotionInfo>,
) -> (MvQpel, MvQpel) {
    let avail_a = mb_x > 0;
    let avail_b = mb_y > slice_start_mb_y;
    let avail_c_raw = avail_b && (mb_x + 1 < mb_width);
    let avail_d = avail_b && avail_a;

    let info_a = if avail_a {
        left.unwrap_or_default()
    } else {
        MbMotionInfo::default()
    };
    let info_b = if avail_b {
        top_row[mb_x]
    } else {
        MbMotionInfo::default()
    };
    let (avail_c, info_c) = if avail_c_raw {
        (true, top_row[mb_x + 1])
    } else if avail_d {
        (true, top_left_corner.unwrap_or_default())
    } else {
        (false, MbMotionInfo::default())
    };

    let mv_a = if avail_a && info_a.is_inter {
        info_a.mv
    } else {
        (0, 0)
    };
    let mv_b = if avail_b && info_b.is_inter {
        info_b.mv
    } else {
        (0, 0)
    };
    let mv_c = if avail_c && info_c.is_inter {
        info_c.mv
    } else {
        (0, 0)
    };

    let inter_a = avail_a && info_a.is_inter;
    let inter_b = avail_b && info_b.is_inter;
    let inter_c = avail_c && info_c.is_inter;
    let inter_count = u8::from(inter_a) + u8::from(inter_b) + u8::from(inter_c);

    let mvp = if !avail_b && !avail_c && avail_a {
        mv_a
    } else if inter_count == 1 {
        if inter_a {
            mv_a
        } else if inter_b {
            mv_b
        } else {
            mv_c
        }
    } else {
        (
            median3(mv_a.0, mv_b.0, mv_c.0),
            median3(mv_a.1, mv_b.1, mv_c.1),
        )
    };

    // §8.4.1.1 P_SKIP zero-motion condition:
    let zero_a = !avail_a || (info_a.is_inter && info_a.mv == (0, 0));
    let zero_b = !avail_b || (info_b.is_inter && info_b.mv == (0, 0));
    let mv_skip = if zero_a || zero_b { (0, 0) } else { mvp };
    (mvp, mv_skip)
}

#[inline]
fn median3(a: i16, b: i16, c: i16) -> i16 {
    a.max(b).min(a.min(b).max(c))
}

/// Build `I_16x16` Luma prediction (`0 = Vertical`, `1 = Horizontal`, `2 = DC`, §8.3.3).
#[allow(clippy::too_many_arguments)]
fn build_intra16x16_luma_pred(
    recon_y: &[u8],
    stride: usize,
    mb_x: usize,
    mb_y: usize,
    has_left: bool,
    has_top: bool,
    mode: u8,
    pred: &mut [u8; 256],
) {
    let x0 = mb_x * 16;
    let y0 = mb_y * 16;
    match mode {
        0 => {
            debug_assert!(has_top);
            let top = &recon_y[(y0 - 1) * stride + x0..(y0 - 1) * stride + x0 + 16];
            for r in 0..16 {
                pred[r * 16..(r + 1) * 16].copy_from_slice(top);
            }
        }
        1 => {
            debug_assert!(has_left);
            for r in 0..16 {
                let left_px = recon_y[(y0 + r) * stride + x0 - 1];
                pred[r * 16..(r + 1) * 16].fill(left_px);
            }
        }
        _ => {
            let dc = match (has_top, has_left) {
                (true, true) => {
                    let top_sum: u32 = recon_y[(y0 - 1) * stride + x0..(y0 - 1) * stride + x0 + 16]
                        .iter()
                        .map(|&v| u32::from(v))
                        .sum();
                    let left_sum: u32 = (0..16)
                        .map(|r| u32::from(recon_y[(y0 + r) * stride + x0 - 1]))
                        .sum();
                    ((top_sum + left_sum + 16) >> 5) as u8
                }
                (true, false) => {
                    let top_sum: u32 = recon_y[(y0 - 1) * stride + x0..(y0 - 1) * stride + x0 + 16]
                        .iter()
                        .map(|&v| u32::from(v))
                        .sum();
                    ((top_sum + 8) >> 4) as u8
                }
                (false, true) => {
                    let left_sum: u32 = (0..16)
                        .map(|r| u32::from(recon_y[(y0 + r) * stride + x0 - 1]))
                        .sum();
                    ((left_sum + 8) >> 4) as u8
                }
                (false, false) => 128,
            };
            pred.fill(dc);
        }
    }
}

/// Exact ITU-T H.264 §8.3.4.1 4-quadrant `8x8` Chroma DC prediction (`intra_chroma_pred_mode = 0`).
fn build_intra8x8_chroma_dc_pred(
    recon_c: &[u8],
    stride: usize,
    mb_x: usize,
    mb_y: usize,
    has_left: bool,
    has_top: bool,
    pred: &mut [u8; 64],
) {
    let x0 = mb_x * 8;
    let y0 = mb_y * 8;

    let (t0, t1) = if has_top {
        let top = &recon_c[(y0 - 1) * stride + x0..(y0 - 1) * stride + x0 + 8];
        let s0: u32 = top[0..4].iter().map(|&v| u32::from(v)).sum();
        let s1: u32 = top[4..8].iter().map(|&v| u32::from(v)).sum();
        (s0, s1)
    } else {
        (0, 0)
    };
    let (l0, l1) = if has_left {
        let s0: u32 = (0..4)
            .map(|r| u32::from(recon_c[(y0 + r) * stride + x0 - 1]))
            .sum();
        let s1: u32 = (4..8)
            .map(|r| u32::from(recon_c[(y0 + r) * stride + x0 - 1]))
            .sum();
        (s0, s1)
    } else {
        (0, 0)
    };

    let (dc00, dc01, dc10, dc11) = match (has_top, has_left) {
        (true, true) => (
            ((t0 + l0 + 4) >> 3) as u8,
            ((t1 + 2) >> 2) as u8,
            ((l1 + 2) >> 2) as u8,
            ((t1 + l1 + 4) >> 3) as u8,
        ),
        (true, false) => {
            let d0 = ((t0 + 2) >> 2) as u8;
            let d1 = ((t1 + 2) >> 2) as u8;
            (d0, d1, d0, d1)
        }
        (false, true) => {
            let d0 = ((l0 + 2) >> 2) as u8;
            let d1 = ((l1 + 2) >> 2) as u8;
            (d0, d0, d1, d1)
        }
        (false, false) => (128, 128, 128, 128),
    };

    for r in 0..4 {
        pred[r * 8..r * 8 + 4].fill(dc00);
        pred[r * 8 + 4..r * 8 + 8].fill(dc01);
        pred[(r + 4) * 8..(r + 4) * 8 + 4].fill(dc10);
        pred[(r + 4) * 8 + 4..(r + 4) * 8 + 8].fill(dc11);
    }
}

/// Shared 4:2:0 `8x8` Chroma forward DCT + `2x2` Hadamard DC + quantization (`Cb` and `Cr`),
/// returning `(cbp_chroma, overflow)`.
#[allow(clippy::too_many_arguments)]
fn analyze_chroma_8x8(
    cur: &PaddedFrame,
    cw: usize,
    cx0: usize,
    cy0: usize,
    preds: &[[u8; 64]; 2],
    qpc: u8,
    is_intra: bool,
    out_dc_q: &mut [[i16; 4]; 2],
    out_ac_q: &mut [[[i16; 16]; 4]; 2],
) -> (u8, bool) {
    let mut any_dc = false;
    let mut any_ac = false;
    let mut overflow = false;
    for (ic, pred_c) in preds.iter().enumerate() {
        let cur_c = if ic == 0 { &cur.u } else { &cur.v };
        let mut dc_2x2 = [0i32; 4];
        for (blk4, dc_slot) in dc_2x2.iter_mut().enumerate() {
            let bx = (blk4 & 1) * 4;
            let by = (blk4 >> 1) * 4;
            let mut res = [0i16; 16];
            for r in 0..4 {
                for c in 0..4 {
                    let cur_px = i16::from(cur_c[(cy0 + by + r) * cw + (cx0 + bx + c)]);
                    let prd_px = i16::from(pred_c[(by + r) * 8 + (bx + c)]);
                    res[r * 4 + c] = cur_px - prd_px;
                }
            }
            let dct = forward_dct4x4(&res);
            *dc_slot = dct[0];
            let (nz, ovf) = quantize_4x4(&dct, qpc, is_intra, 1, &mut out_ac_q[ic][blk4]);
            any_ac |= nz;
            overflow |= ovf;
        }
        let had2 = forward_hadamard2x2(&dc_2x2);
        let (dc_nz, dc_ovf) = quantize_hadamard2x2(&had2, qpc, is_intra, &mut out_dc_q[ic]);
        any_dc |= dc_nz;
        overflow |= dc_ovf;
    }
    let cbp_c = if any_ac {
        2
    } else if any_dc {
        1
    } else {
        0
    };
    (cbp_c, overflow)
}

/// Shared closed-loop 4:2:0 `8x8` Chroma reconstruction into `recon.{u,v}`.
#[allow(clippy::too_many_arguments)]
fn reconstruct_chroma_8x8(
    recon: &mut PaddedFrame,
    cw: usize,
    cx0: usize,
    cy0: usize,
    preds: &[[u8; 64]; 2],
    cbp_chroma: u8,
    qpc: u8,
    dc_q: &[[i16; 4]; 2],
    ac_q: &[[[i16; 16]; 4]; 2],
) {
    for (ic, pred_c) in preds.iter().enumerate() {
        let rec_c = if ic == 0 { &mut recon.u } else { &mut recon.v };
        if cbp_chroma == 0 {
            for r in 0..8 {
                let off = (cy0 + r) * cw + cx0;
                rec_c[off..off + 8].copy_from_slice(&pred_c[r * 8..(r + 1) * 8]);
            }
        } else {
            let dq_dc = inverse_hadamard2x2_dequant(&dc_q[ic], qpc);
            let zero_ac = [0i16; 16];
            for (blk4, &dc_val) in dq_dc.iter().enumerate() {
                let bx = (blk4 & 1) * 4;
                let by = (blk4 >> 1) * 4;
                let ac_ref = if cbp_chroma == 2 {
                    &ac_q[ic][blk4]
                } else {
                    &zero_ac
                };
                let dq = dequantize_4x4(ac_ref, qpc, Some(dc_val));
                inverse_dct4x4_add(
                    &dq,
                    &pred_c[by * 8 + bx..],
                    8,
                    &mut rec_c[(cy0 + by) * cw + (cx0 + bx)..],
                    cw,
                );
            }
        }
    }
}

#[inline]
fn chroma_cavlc_max_bits(cbp_chroma: u8, dc_q: &[[i16; 4]; 2], ac_q: &[[[i16; 16]; 4]; 2]) -> u32 {
    let mut bits = 0u32;
    if cbp_chroma > 0 {
        for dc in dc_q {
            bits += cavlc_block_max_bits(dc);
        }
    }
    if cbp_chroma == 2 {
        for plane in ac_q {
            for blk in plane {
                bits += cavlc_block_max_bits(&blk[1..16]);
            }
        }
    }
    bits
}

/// Analyze and reconstruct one `I_16x16` macroblock on CPU, updating `recon` in-place.
#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_and_recon_intra_mb(
    cur: &PaddedFrame,
    recon: &mut PaddedFrame,
    mb_x: usize,
    mb_y: usize,
    has_left: bool,
    has_top: bool,
    qp: u8,
) -> AnalyzedIntraMb {
    let w = cur.padded_w;
    let cw = w / 2;
    let x0 = mb_x * 16;
    let y0 = mb_y * 16;
    let cx0 = mb_x * 8;
    let cy0 = mb_y * 8;

    // Pick lowest-SAD Intra_16x16 luma prediction among available {DC, Vertical, Horizontal}.
    let mut best_mode = 2u8;
    let mut best_pred = [128u8; 256];
    build_intra16x16_luma_pred(
        &recon.y,
        w,
        mb_x,
        mb_y,
        has_left,
        has_top,
        2,
        &mut best_pred,
    );
    let mut best_sad = sad_16x16(&cur.y[y0 * w + x0..], w, &best_pred, 16);

    if has_top {
        let mut v_pred = [0u8; 256];
        build_intra16x16_luma_pred(&recon.y, w, mb_x, mb_y, has_left, has_top, 0, &mut v_pred);
        let sad = sad_16x16(&cur.y[y0 * w + x0..], w, &v_pred, 16);
        if sad < best_sad {
            best_sad = sad;
            best_mode = 0;
            best_pred = v_pred;
        }
    }
    if has_left {
        let mut h_pred = [0u8; 256];
        build_intra16x16_luma_pred(&recon.y, w, mb_x, mb_y, has_left, has_top, 1, &mut h_pred);
        let sad = sad_16x16(&cur.y[y0 * w + x0..], w, &h_pred, 16);
        if sad < best_sad {
            best_mode = 1;
            best_pred = h_pred;
        }
    }

    let mut out = AnalyzedIntraMb {
        pred_mode: best_mode,
        ..AnalyzedIntraMb::default()
    };

    // Forward 4x4 DCT across all 16 luma sub-blocks + 4x4 Hadamard on their DC terms.
    let mut dc_raster = [0i32; 16];
    let mut any_luma_ac = false;
    let mut overflow = false;

    for (blk, &(bx, by)) in LUMA_4X4_BLOCK_XY.iter().enumerate() {
        let mut res = [0i16; 16];
        for r in 0..4 {
            for c in 0..4 {
                let cur_px = i16::from(cur.y[(y0 + by + r) * w + (x0 + bx + c)]);
                let prd_px = i16::from(best_pred[(by + r) * 16 + (bx + c)]);
                res[r * 4 + c] = cur_px - prd_px;
            }
        }
        let dct = forward_dct4x4(&res);
        dc_raster[(by / 4) * 4 + (bx / 4)] = dct[0];
        let (nz, ovf) = quantize_4x4(&dct, qp, true, 1, &mut out.luma_ac_q[blk]);
        any_luma_ac |= nz;
        overflow |= ovf;
    }

    let had_dc = forward_hadamard4x4(&dc_raster);
    let mut q_dc_raster = [0i16; 16];
    let (_, dc_ovf) = quantize_hadamard4x4(&had_dc, qp, &mut out.luma_dc_q_zz, &mut q_dc_raster);
    overflow |= dc_ovf;
    out.cbp_luma = if any_luma_ac { 15 } else { 0 };

    // Chroma 8x8 DC prediction + 2x2 Hadamard DC + 4x4 AC for Cb and Cr.
    let qpc = chroma_qp(qp);
    let mut chroma_preds = [[128u8; 64]; 2];
    build_intra8x8_chroma_dc_pred(
        &recon.u,
        cw,
        mb_x,
        mb_y,
        has_left,
        has_top,
        &mut chroma_preds[0],
    );
    build_intra8x8_chroma_dc_pred(
        &recon.v,
        cw,
        mb_x,
        mb_y,
        has_left,
        has_top,
        &mut chroma_preds[1],
    );
    let (cbp_c, c_ovf) = analyze_chroma_8x8(
        cur,
        cw,
        cx0,
        cy0,
        &chroma_preds,
        qpc,
        true,
        &mut out.chroma_dc_q,
        &mut out.chroma_ac_q,
    );
    out.cbp_chroma = cbp_c;
    overflow |= c_ovf;

    // Enforce ITU-T H.264 Annex A §A.3.1(h) (`macroblock_layer() <= 3,200` bits).
    if !overflow && (any_luma_ac || cbp_c == 2) {
        let mut total_bits = MAX_MB_HEADER_BITS + cavlc_block_max_bits(&out.luma_dc_q_zz);
        if any_luma_ac {
            for blk in &out.luma_ac_q {
                total_bits += cavlc_block_max_bits(&blk[1..16]);
            }
        }
        total_bits += chroma_cavlc_max_bits(cbp_c, &out.chroma_dc_q, &out.chroma_ac_q);
        if total_bits > MAX_MB_LAYER_BITS {
            overflow = true;
        }
    }

    if overflow {
        out.force_ipcm = 1;
        copy_ipcm_to_recon_and_payload(cur, recon, mb_x, mb_y, out.ipcm_bytes_mut());
        return out;
    }

    // Exact closed-loop H.264 reconstruction into `recon`.
    let dequant_luma_dc = inverse_hadamard4x4_dequant(&q_dc_raster, qp);
    for (blk, &(bx, by)) in LUMA_4X4_BLOCK_XY.iter().enumerate() {
        let dc_val = dequant_luma_dc[(by / 4) * 4 + (bx / 4)];
        let dq = dequantize_4x4(&out.luma_ac_q[blk], qp, Some(dc_val));
        inverse_dct4x4_add(
            &dq,
            &best_pred[by * 16 + bx..],
            16,
            &mut recon.y[(y0 + by) * w + (x0 + bx)..],
            w,
        );
    }
    reconstruct_chroma_8x8(
        recon,
        cw,
        cx0,
        cy0,
        &chroma_preds,
        out.cbp_chroma,
        qpc,
        &out.chroma_dc_q,
        &out.chroma_ac_q,
    );

    out
}

/// Analyze and reconstruct one `P_L0_16x16` / `P_SKIP` candidate macroblock on CPU,
/// reading immutable `prev_ref` and writing closed-loop pixels into `next_ref`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_and_recon_inter_mb(
    cur: &PaddedFrame,
    prev_ref: &PaddedFrame,
    next_ref: &mut PaddedFrame,
    mb_x: usize,
    mb_y: usize,
    gmv_px: (i16, i16),
    prior_px: Option<(i16, i16)>,
    search_range: i16,
    skip_thresholds: SkipThresholds,
    qp: u8,
    out_coeffs: &mut AnalyzedInterMbCoeffs,
) -> AnalyzedInterMbHeader {
    let w = cur.padded_w;
    let h = cur.padded_h;
    let cw = w / 2;
    let ch = h / 2;
    let x0 = (mb_x * 16) as i32;
    let y0 = (mb_y * 16) as i32;
    let ux0 = mb_x * 16;
    let uy0 = mb_y * 16;
    let cx0 = (mb_x * 8) as i32;
    let cy0 = (mb_y * 8) as i32;
    let ucx0 = mb_x * 8;
    let ucy0 = mb_y * 8;

    let clamped_gmv = (
        gmv_px.0.clamp(MIN_MV_X_PX, MAX_MV_X_PX),
        gmv_px.1.clamp(MIN_MV_Y_PX, MAX_MV_Y_PX),
    );

    // Compute `(0, 0)` luma + chroma SAD directly against `prev_ref` in place before
    // materializing stack prediction blocks so stationary `P_SKIP` MBs avoid extra copies.
    let sad_zero = sad_16x16(&cur.y[uy0 * w + ux0..], w, &prev_ref.y[uy0 * w + ux0..], w);
    let chroma_sad_zero = sad_8x8(
        &cur.u[ucy0 * cw + ucx0..],
        cw,
        &prev_ref.u[ucy0 * cw + ucx0..],
        cw,
    ) + sad_8x8(
        &cur.v[ucy0 * cw + ucx0..],
        cw,
        &prev_ref.v[ucy0 * cw + ucx0..],
        cw,
    );

    // Stationary zero-motion skip when GMV == (0, 0).
    if clamped_gmv == (0, 0)
        && sad_zero <= skip_thresholds.luma_sad
        && chroma_sad_zero <= skip_thresholds.chroma_sad
    {
        for r in 0..16 {
            let off = (uy0 + r) * w + ux0;
            next_ref.y[off..off + 16].copy_from_slice(&prev_ref.y[off..off + 16]);
        }
        for r in 0..8 {
            let off = (ucy0 + r) * cw + ucx0;
            next_ref.u[off..off + 8].copy_from_slice(&prev_ref.u[off..off + 8]);
            next_ref.v[off..off + 8].copy_from_slice(&prev_ref.v[off..off + 8]);
        }
        return AnalyzedInterMbHeader {
            mv_x_qpel: 0,
            mv_y_qpel: 0,
            ..AnalyzedInterMbHeader::default()
        };
    }

    let mut border_scratch = [0u8; 256];
    // `(best_dx, best_dy, best_cost, best_luma_sad)`
    let mut best = (0i16, 0i16, sad_zero, sad_zero);
    let cur_y_mb = &cur.y[uy0 * w + ux0..];

    let mut try_cand = |best: &mut (i16, i16, u32, u32), dx: i16, dy: i16, bias: u32| {
        if dx == best.0 && dy == best.1 {
            return;
        }
        let sad = eval_luma_cand_sad(
            cur_y_mb,
            w,
            &prev_ref.y,
            w,
            h,
            x0 + i32::from(dx),
            y0 + i32::from(dy),
            &mut border_scratch,
        );
        let cost = sad.saturating_add(bias);
        if cost < best.2 {
            *best = (dx, dy, cost, sad);
        }
    };

    if clamped_gmv != (0, 0) {
        // Zero bias on GMV keeps uniform panning blocks aligned with `mv_skip`.
        try_cand(&mut best, clamped_gmv.0, clamped_gmv.1, 0);
    }
    if let Some((raw_px, raw_py)) = prior_px {
        let px = raw_px.clamp(MIN_MV_X_PX, MAX_MV_X_PX);
        let py = raw_py.clamp(MIN_MV_Y_PX, MAX_MV_Y_PX);
        if (px, py) != (0, 0) && (px, py) != clamped_gmv {
            try_cand(&mut best, px, py, 16);
        }
    }

    // Small 2-step + 1-step diamond refinement within `±search_range` around the
    // winning seed (`(0, 0)`, GMV, or high-rate IMU `MotionPrior`).
    let range = search_range.max(1);
    let min_dx = best.0.saturating_sub(range).max(MIN_MV_X_PX);
    let max_dx = best.0.saturating_add(range).min(MAX_MV_X_PX);
    let min_dy = best.1.saturating_sub(range).max(MIN_MV_Y_PX);
    let max_dy = best.1.saturating_add(range).min(MAX_MV_Y_PX);
    if best.2 > skip_thresholds.luma_sad {
        for &step in &[4i16, 2, 1] {
            if step > range {
                continue;
            }
            let cx = best.0;
            let cy = best.1;
            for &(ox, oy) in &[(-step, 0), (step, 0), (0, -step), (0, step)] {
                let nx = cx.saturating_add(ox).clamp(min_dx, max_dx);
                let ny = cy.saturating_add(oy).clamp(min_dy, max_dy);
                try_cand(&mut best, nx, ny, 24);
            }
        }
    }

    let (best_dx, best_dy, _, best_luma_sad) = best;

    // Materialize winning luma & chroma predictions once after motion search.
    let mut best_pred = [0u8; 256];
    extract_luma_pred_16x16(
        &prev_ref.y,
        w,
        h,
        x0 + i32::from(best_dx),
        y0 + i32::from(best_dy),
        &mut best_pred,
    );
    let mv_qpel = (best_dx.saturating_mul(4), best_dy.saturating_mul(4));
    let mut chroma_preds = [[0u8; 64]; 2];
    extract_chroma_pred_8x8(&prev_ref.u, cw, ch, cx0, cy0, mv_qpel, &mut chroma_preds[0]);
    extract_chroma_pred_8x8(&prev_ref.v, cw, ch, cx0, cy0, mv_qpel, &mut chroma_preds[1]);

    let best_chroma_sad = if mv_qpel == (0, 0) {
        chroma_sad_zero
    } else {
        sad_8x8(&cur.u[ucy0 * cw + ucx0..], cw, &chroma_preds[0], 8)
            + sad_8x8(&cur.v[ucy0 * cw + ucx0..], cw, &chroma_preds[1], 8)
    };

    // Coherent skip threshold: when `best_mv == gmv` (or `(0, 0)`) and SAD is within
    // threshold, zeroing residual (`cbp = 0`) makes `P_L0_16x16` and `P_SKIP` reconstruct identically.
    if ((best_dx, best_dy) == clamped_gmv || mv_qpel == (0, 0))
        && best_luma_sad <= skip_thresholds.luma_sad
        && best_chroma_sad <= skip_thresholds.chroma_sad
    {
        copy_pred_to_recon(
            next_ref,
            mb_x,
            mb_y,
            &best_pred,
            &chroma_preds[0],
            &chroma_preds[1],
        );
        return AnalyzedInterMbHeader {
            mv_x_qpel: mv_qpel.0,
            mv_y_qpel: mv_qpel.1,
            ..AnalyzedInterMbHeader::default()
        };
    }

    let mut hdr = AnalyzedInterMbHeader {
        mv_x_qpel: mv_qpel.0,
        mv_y_qpel: mv_qpel.1,
        ..AnalyzedInterMbHeader::default()
    };

    let mut overflow = false;
    for (blk, &(bx, by)) in LUMA_4X4_BLOCK_XY.iter().enumerate() {
        let mut res = [0i16; 16];
        for r in 0..4 {
            for c in 0..4 {
                let cur_px = i16::from(cur.y[(uy0 + by + r) * w + (ux0 + bx + c)]);
                let prd_px = i16::from(best_pred[(by + r) * 16 + (bx + c)]);
                res[r * 4 + c] = cur_px - prd_px;
            }
        }
        let dct = forward_dct4x4(&res);
        let (nz, ovf) = quantize_4x4(&dct, qp, false, 0, &mut out_coeffs.luma_q[blk]);
        if nz {
            hdr.cbp_luma |= 1 << (blk / 4);
        }
        overflow |= ovf;
    }

    let qpc = chroma_qp(qp);
    let (cbp_c, c_ovf) = analyze_chroma_8x8(
        cur,
        cw,
        ucx0,
        ucy0,
        &chroma_preds,
        qpc,
        false,
        &mut out_coeffs.chroma_dc_q,
        &mut out_coeffs.chroma_ac_q,
    );
    hdr.cbp_chroma = cbp_c;
    overflow |= c_ovf;

    // Enforce ITU-T H.264 Annex A §A.3.1(h) (`macroblock_layer() <= 3,200` bits).
    if !overflow && (hdr.cbp_luma.count_ones() >= 2 || cbp_c == 2) {
        let mut total_bits = MAX_MB_HEADER_BITS;
        for (blk, q_blk) in out_coeffs.luma_q.iter().enumerate() {
            if (hdr.cbp_luma & (1 << (blk / 4))) != 0 {
                total_bits += cavlc_block_max_bits(q_blk);
            }
        }
        total_bits +=
            chroma_cavlc_max_bits(cbp_c, &out_coeffs.chroma_dc_q, &out_coeffs.chroma_ac_q);
        if total_bits > MAX_MB_LAYER_BITS {
            overflow = true;
        }
    }

    if overflow {
        hdr.force_ipcm = 1;
        copy_ipcm_to_recon_and_payload(cur, next_ref, mb_x, mb_y, out_coeffs.ipcm_bytes_mut());
        return hdr;
    }

    // Closed-loop Inter reconstruction into `next_ref`.
    if hdr.cbp_luma == 0 && hdr.cbp_chroma == 0 {
        copy_pred_to_recon(
            next_ref,
            mb_x,
            mb_y,
            &best_pred,
            &chroma_preds[0],
            &chroma_preds[1],
        );
        return hdr;
    }

    for (blk, &(bx, by)) in LUMA_4X4_BLOCK_XY.iter().enumerate() {
        if (hdr.cbp_luma & (1 << (blk / 4))) != 0 {
            let dq = dequantize_4x4(&out_coeffs.luma_q[blk], qp, None);
            inverse_dct4x4_add(
                &dq,
                &best_pred[by * 16 + bx..],
                16,
                &mut next_ref.y[(uy0 + by) * w + (ux0 + bx)..],
                w,
            );
        } else {
            for r in 0..4 {
                let dst_off = (uy0 + by + r) * w + (ux0 + bx);
                let src_off = (by + r) * 16 + bx;
                next_ref.y[dst_off..dst_off + 4].copy_from_slice(&best_pred[src_off..src_off + 4]);
            }
        }
    }

    reconstruct_chroma_8x8(
        next_ref,
        cw,
        ucx0,
        ucy0,
        &chroma_preds,
        hdr.cbp_chroma,
        qpc,
        &out_coeffs.chroma_dc_q,
        &out_coeffs.chroma_ac_q,
    );

    hdr
}

fn copy_pred_to_recon(
    dst: &mut PaddedFrame,
    mb_x: usize,
    mb_y: usize,
    pred_y: &[u8; 256],
    pred_u: &[u8; 64],
    pred_v: &[u8; 64],
) {
    let w = dst.padded_w;
    let cw = w / 2;
    let x0 = mb_x * 16;
    let y0 = mb_y * 16;
    for r in 0..16 {
        dst.y[(y0 + r) * w + x0..(y0 + r) * w + x0 + 16]
            .copy_from_slice(&pred_y[r * 16..(r + 1) * 16]);
    }
    let cx0 = mb_x * 8;
    let cy0 = mb_y * 8;
    for r in 0..8 {
        dst.u[(cy0 + r) * cw + cx0..(cy0 + r) * cw + cx0 + 8]
            .copy_from_slice(&pred_u[r * 8..(r + 1) * 8]);
        dst.v[(cy0 + r) * cw + cx0..(cy0 + r) * cw + cx0 + 8]
            .copy_from_slice(&pred_v[r * 8..(r + 1) * 8]);
    }
}

pub(crate) fn copy_ipcm_to_recon_and_payload(
    cur: &PaddedFrame,
    dst: &mut PaddedFrame,
    mb_x: usize,
    mb_y: usize,
    ipcm_out: &mut [u8; IPCM_MB_BYTES],
) {
    let w = cur.padded_w;
    let cw = w / 2;
    let x0 = mb_x * 16;
    let y0 = mb_y * 16;
    for r in 0..16 {
        let src = &cur.y[(y0 + r) * w + x0..(y0 + r) * w + x0 + 16];
        dst.y[(y0 + r) * w + x0..(y0 + r) * w + x0 + 16].copy_from_slice(src);
        ipcm_out[r * 16..(r + 1) * 16].copy_from_slice(src);
    }
    let cx0 = mb_x * 8;
    let cy0 = mb_y * 8;
    for r in 0..8 {
        let src_u = &cur.u[(cy0 + r) * cw + cx0..(cy0 + r) * cw + cx0 + 8];
        let src_v = &cur.v[(cy0 + r) * cw + cx0..(cy0 + r) * cw + cx0 + 8];
        dst.u[(cy0 + r) * cw + cx0..(cy0 + r) * cw + cx0 + 8].copy_from_slice(src_u);
        dst.v[(cy0 + r) * cw + cx0..(cy0 + r) * cw + cx0 + 8].copy_from_slice(src_v);
        ipcm_out[256 + r * 8..256 + (r + 1) * 8].copy_from_slice(src_u);
        ipcm_out[320 + r * 8..320 + (r + 1) * 8].copy_from_slice(src_v);
    }
}

fn write_ipcm_mb(
    bw: &mut BitWriter,
    ipcm_raw: &[u8; IPCM_MB_BYTES],
    mb_type_code: u32,
) -> MbNzCounts {
    bw.write_ue(mb_type_code);
    bw.align_zero();
    bw.write_aligned_bytes(ipcm_raw);
    // ITU-T H.264 §9.2.1: I_PCM sets TotalCoeff = 16 on every 4x4 block.
    MbNzCounts {
        luma: [[16; 4]; 4],
        chroma: [[[16; 2]; 2]; 2],
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn write_luma_4x4_cavlc(
    bw: &mut BitWriter,
    blk: usize,
    coeffs: &[i16],
    has_left: bool,
    has_top: bool,
    cur_nz: &mut MbNzCounts,
    left_nz: Option<MbNzCounts>,
    top_nz_here: &MbNzCounts,
) {
    let (bx, by) = LUMA_4X4_BLOCK_XY[blk];
    let bx4 = bx / 4;
    let by4 = by / 4;
    let n_a = if bx4 > 0 {
        Some(cur_nz.luma[by4][bx4 - 1])
    } else {
        has_left.then(|| left_nz.unwrap().luma[by4][3])
    };
    let n_b = if by4 > 0 {
        Some(cur_nz.luma[by4 - 1][bx4])
    } else {
        has_top.then(|| top_nz_here.luma[3][bx4])
    };
    cur_nz.luma[by4][bx4] = write_residual_block_cavlc(bw, coeffs, predict_nc(n_a, n_b));
}

#[allow(clippy::too_many_arguments)]
fn write_chroma_cavlc(
    bw: &mut BitWriter,
    cbp_chroma: u8,
    dc_q: &[[i16; 4]; 2],
    ac_q: &[[[i16; 16]; 4]; 2],
    has_left: bool,
    has_top: bool,
    cur_nz: &mut MbNzCounts,
    left_nz: Option<MbNzCounts>,
    top_nz_here: &MbNzCounts,
) {
    if cbp_chroma > 0 {
        for dc in dc_q {
            let _ = write_residual_block_cavlc(bw, dc, -1);
        }
    }
    if cbp_chroma == 2 {
        for (ic, plane) in ac_q.iter().enumerate() {
            for (blk4, blk_ac) in plane.iter().enumerate() {
                let cx4 = blk4 & 1;
                let cy4 = blk4 >> 1;
                let n_a = if cx4 > 0 {
                    Some(cur_nz.chroma[ic][cy4][0])
                } else {
                    has_left.then(|| left_nz.unwrap().chroma[ic][cy4][1])
                };
                let n_b = if cy4 > 0 {
                    Some(cur_nz.chroma[ic][0][cx4])
                } else {
                    has_top.then(|| top_nz_here.chroma[ic][1][cx4])
                };
                cur_nz.chroma[ic][cy4][cx4] =
                    write_residual_block_cavlc(bw, &blk_ac[1..16], predict_nc(n_a, n_b));
            }
        }
    }
}

/// Pack pre-analyzed IDR `I_16x16` / `I_PCM` macroblocks into multi-slice Annex-B NALs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_idr_slices(
    out_annex_b: &mut AnnexBBuffer,
    bw: &mut BitWriter,
    mbs: &[AnalyzedIntraMb],
    mb_width: usize,
    mb_height: usize,
    slice_rows: usize,
    frame_num_mod16: u8,
    idr_pic_id: u16,
    qp: u8,
) -> FrameEncodeStats {
    let mut stats = FrameEncodeStats::default();
    let mut top_nz = vec![MbNzCounts::default(); mb_width];

    let mut slice_start_y = 0usize;
    while slice_start_y < mb_height {
        let slice_end_y = (slice_start_y + slice_rows).min(mb_height);
        bw.clear();
        write_slice_header(
            bw,
            (slice_start_y * mb_width) as u32,
            true,
            frame_num_mod16,
            idr_pic_id,
            qp,
        );

        for mb_y in slice_start_y..slice_end_y {
            let has_top = mb_y > slice_start_y;
            let mut left_nz: Option<MbNzCounts> = None;

            for mb_x in 0..mb_width {
                let has_left = mb_x > 0;
                let mb = &mbs[mb_y * mb_width + mb_x];
                if mb.force_ipcm != 0 {
                    stats.ipcm_mbs += 1;
                    let nz = write_ipcm_mb(bw, mb.ipcm_bytes(), 25);
                    left_nz = Some(nz);
                    top_nz[mb_x] = nz;
                    continue;
                }

                stats.intra_mbs += 1;
                let mb_type = 1
                    + u32::from(mb.pred_mode)
                    + 4 * u32::from(mb.cbp_chroma)
                    + if mb.cbp_luma != 0 { 12 } else { 0 };
                bw.write_ue(mb_type);
                bw.write_ue(0); // intra_chroma_pred_mode = 0 (DC)
                bw.write_se(0); // mb_qp_delta = 0

                let mut cur_nz = MbNzCounts::default();
                let dc_nc = predict_nc(
                    has_left.then(|| left_nz.unwrap().luma[0][3]),
                    has_top.then(|| top_nz[mb_x].luma[3][0]),
                );
                let _ = write_residual_block_cavlc(bw, &mb.luma_dc_q_zz, dc_nc);

                if mb.cbp_luma != 0 {
                    for (blk, luma_ac) in mb.luma_ac_q.iter().enumerate() {
                        write_luma_4x4_cavlc(
                            bw,
                            blk,
                            &luma_ac[1..16],
                            has_left,
                            has_top,
                            &mut cur_nz,
                            left_nz,
                            &top_nz[mb_x],
                        );
                    }
                }
                write_chroma_cavlc(
                    bw,
                    mb.cbp_chroma,
                    &mb.chroma_dc_q,
                    &mb.chroma_ac_q,
                    has_left,
                    has_top,
                    &mut cur_nz,
                    left_nz,
                    &top_nz[mb_x],
                );

                left_nz = Some(cur_nz);
                top_nz[mb_x] = cur_nz;
            }
        }

        let rbsp = bw.finish_rbsp();
        out_annex_b.append_rbsp_nal(3, 5, rbsp);
        slice_start_y = slice_end_y;
    }

    stats
}

/// Pack pre-analyzed P-frame `P_SKIP` / `P_L0_16x16` / `I_PCM` macroblocks into
/// multi-slice Annex-B NALs (`nal_ref_idc = 2`, `nal_unit_type = 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_inter_slices(
    out_annex_b: &mut AnnexBBuffer,
    bw: &mut BitWriter,
    headers: &[AnalyzedInterMbHeader],
    coeffs: &[AnalyzedInterMbCoeffs],
    mb_width: usize,
    mb_height: usize,
    slice_rows: usize,
    frame_num_mod16: u8,
    qp: u8,
) -> FrameEncodeStats {
    debug_assert_eq!(headers.len(), coeffs.len());
    let mut stats = FrameEncodeStats::default();
    let mut top_nz = vec![MbNzCounts::default(); mb_width];
    let mut top_mv = vec![MbMotionInfo::default(); mb_width];

    let mut slice_start_y = 0usize;
    while slice_start_y < mb_height {
        let slice_end_y = (slice_start_y + slice_rows).min(mb_height);
        bw.clear();
        write_slice_header(
            bw,
            (slice_start_y * mb_width) as u32,
            false,
            frame_num_mod16,
            0,
            qp,
        );

        let mut skip_run = 0u32;
        for mb_y in slice_start_y..slice_end_y {
            let has_top = mb_y > slice_start_y;
            let mut left_nz: Option<MbNzCounts> = None;
            let mut left_mv: Option<MbMotionInfo> = None;
            let mut top_left_mv: Option<MbMotionInfo> = None;

            for mb_x in 0..mb_width {
                let has_left = mb_x > 0;
                let saved_top_here = top_mv[mb_x];
                let (mvp, mv_skip) = predict_mvp_and_skip(
                    mb_x,
                    mb_y,
                    mb_width,
                    slice_start_y,
                    left_mv,
                    &top_mv,
                    top_left_mv,
                );
                let mb_idx = mb_y * mb_width + mb_x;
                let hdr = &headers[mb_idx];

                if hdr.force_ipcm != 0 {
                    bw.write_ue(skip_run);
                    skip_run = 0;
                    stats.ipcm_mbs += 1;
                    // In P-slices (Table 7-13), I_PCM is mb_type = 5 + 25 = 30.
                    let nz = write_ipcm_mb(bw, coeffs[mb_idx].ipcm_bytes(), 30);
                    let info = MbMotionInfo {
                        is_inter: false,
                        mv: (0, 0),
                    };
                    left_nz = Some(nz);
                    top_nz[mb_x] = nz;
                    left_mv = Some(info);
                    top_left_mv = Some(saved_top_here);
                    top_mv[mb_x] = info;
                    continue;
                }

                // §8.4.1.1: a zero-residual macroblock whose motion vector equals
                // `mv_skip` reconstructs identically under `P_SKIP` and `P_L0_16x16(cbp = 0)`.
                let mb_mv = (hdr.mv_x_qpel, hdr.mv_y_qpel);
                if hdr.cbp_luma == 0 && hdr.cbp_chroma == 0 && mb_mv == mv_skip {
                    skip_run += 1;
                    stats.p_skip_mbs += 1;
                    let nz = MbNzCounts::default();
                    let info = MbMotionInfo {
                        is_inter: true,
                        mv: mv_skip,
                    };
                    left_nz = Some(nz);
                    top_nz[mb_x] = nz;
                    left_mv = Some(info);
                    top_left_mv = Some(saved_top_here);
                    top_mv[mb_x] = info;
                    continue;
                }

                bw.write_ue(skip_run);
                skip_run = 0;
                stats.p_inter_mbs += 1;

                bw.write_ue(0); // mb_type = 0 (P_L0_16x16)
                bw.write_se(i32::from(mb_mv.0) - i32::from(mvp.0)); // mvd_l0_x
                bw.write_se(i32::from(mb_mv.1) - i32::from(mvp.1)); // mvd_l0_y
                let cbp = (hdr.cbp_chroma << 4) | (hdr.cbp_luma & 0x0F);
                bw.write_me_inter(cbp);

                let mut cur_nz = MbNzCounts::default();
                if cbp != 0 {
                    let coeff = &coeffs[mb_idx];
                    bw.write_se(0); // mb_qp_delta = 0
                    for i8x8 in 0..4 {
                        if (hdr.cbp_luma & (1 << i8x8)) != 0 {
                            for sub in 0..4 {
                                let blk = i8x8 * 4 + sub;
                                write_luma_4x4_cavlc(
                                    bw,
                                    blk,
                                    &coeff.luma_q[blk],
                                    has_left,
                                    has_top,
                                    &mut cur_nz,
                                    left_nz,
                                    &top_nz[mb_x],
                                );
                            }
                        }
                    }
                    write_chroma_cavlc(
                        bw,
                        hdr.cbp_chroma,
                        &coeff.chroma_dc_q,
                        &coeff.chroma_ac_q,
                        has_left,
                        has_top,
                        &mut cur_nz,
                        left_nz,
                        &top_nz[mb_x],
                    );
                }

                let info = MbMotionInfo {
                    is_inter: true,
                    mv: mb_mv,
                };
                left_nz = Some(cur_nz);
                top_nz[mb_x] = cur_nz;
                left_mv = Some(info);
                top_left_mv = Some(saved_top_here);
                top_mv[mb_x] = info;
            }
        }

        // §7.3.4: trailing skipped macroblocks at end of slice emit final `mb_skip_run > 0`.
        if skip_run > 0 {
            bw.write_ue(skip_run);
        }

        let rbsp = bw.finish_rbsp();
        out_annex_b.append_rbsp_nal(2, 1, rbsp);
        slice_start_y = slice_end_y;
    }

    stats
}
