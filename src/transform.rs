//! ITU-T H.264 §8.5 integer `4x4` DCT/IDCT, `4x4` Luma Hadamard, `2x2` Chroma
//! Hadamard, forward quantization, and bit-exact §8.5.10–8.5.12 dequantization
//! (including Table 8-15 Chroma `qP_C`).

use crate::spec_tables::{
    CHROMA_QP_TABLE, LEVEL_SCALE, MAX_CAVLC_ABS_LEVEL, POS_CLASS_4X4, QUANT_MF, ZIGZAG_4X4,
};

#[inline]
pub(crate) fn chroma_qp(luma_qp: u8) -> u8 {
    CHROMA_QP_TABLE[(luma_qp as usize).min(51)]
}

/// Forward H.264 integer `4x4` core transform (`C * X * C^T`, multiply-free).
#[inline]
pub(crate) fn forward_dct4x4(res: &[i16; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for r in 0..4 {
        let b = r * 4;
        let s0 = i32::from(res[b]) + i32::from(res[b + 3]);
        let s3 = i32::from(res[b]) - i32::from(res[b + 3]);
        let s1 = i32::from(res[b + 1]) + i32::from(res[b + 2]);
        let s2 = i32::from(res[b + 1]) - i32::from(res[b + 2]);
        tmp[b] = s0 + s1;
        tmp[b + 1] = (s3 << 1) + s2;
        tmp[b + 2] = s0 - s1;
        tmp[b + 3] = s3 - (s2 << 1);
    }
    let mut out = [0i32; 16];
    for c in 0..4 {
        let s0 = tmp[c] + tmp[12 + c];
        let s3 = tmp[c] - tmp[12 + c];
        let s1 = tmp[4 + c] + tmp[8 + c];
        let s2 = tmp[4 + c] - tmp[8 + c];
        out[c] = s0 + s1;
        out[4 + c] = (s3 << 1) + s2;
        out[8 + c] = s0 - s1;
        out[12 + c] = s3 - (s2 << 1);
    }
    out
}

/// Exact ITU-T H.264 §8.5.12.2 inverse `4x4` core transform, adding `(h + 32) >> 6`
/// onto `pred[y * pred_stride + x]` and clamping to `0..=255` into `dst[y * dst_stride + x]`.
#[inline]
pub(crate) fn inverse_dct4x4_add(
    dequant: &[i32; 16],
    pred: &[u8],
    pred_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    let mut f = [0i32; 16];
    for r in 0..4 {
        let b = r * 4;
        let e0 = dequant[b] + dequant[b + 2];
        let e1 = dequant[b] - dequant[b + 2];
        let e2 = (dequant[b + 1] >> 1) - dequant[b + 3];
        let e3 = dequant[b + 1] + (dequant[b + 3] >> 1);
        f[b] = e0 + e3;
        f[b + 1] = e1 + e2;
        f[b + 2] = e1 - e2;
        f[b + 3] = e0 - e3;
    }
    for c in 0..4 {
        let g0 = f[c] + f[8 + c];
        let g1 = f[c] - f[8 + c];
        let g2 = (f[4 + c] >> 1) - f[12 + c];
        let g3 = f[4 + c] + (f[12 + c] >> 1);
        let h = [g0 + g3, g1 + g2, g1 - g2, g0 - g3];
        for r in 0..4 {
            let p = i32::from(pred[r * pred_stride + c]);
            dst[r * dst_stride + c] = (p + ((h[r] + 32) >> 6)).clamp(0, 255) as u8;
        }
    }
}

/// Forward `4x4` Hadamard transform for `Intra_16x16` Luma DC (`(H * X * H^T) / 2`).
#[inline]
pub(crate) fn forward_hadamard4x4(dc: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for r in 0..4 {
        let b = r * 4;
        let a0 = dc[b] + dc[b + 3];
        let a3 = dc[b] - dc[b + 3];
        let a1 = dc[b + 1] + dc[b + 2];
        let a2 = dc[b + 1] - dc[b + 2];
        tmp[b] = a0 + a1;
        tmp[b + 1] = a3 + a2;
        tmp[b + 2] = a0 - a1;
        tmp[b + 3] = a3 - a2;
    }
    let mut out = [0i32; 16];
    for c in 0..4 {
        let a0 = tmp[c] + tmp[12 + c];
        let a3 = tmp[c] - tmp[12 + c];
        let a1 = tmp[4 + c] + tmp[8 + c];
        let a2 = tmp[4 + c] - tmp[8 + c];
        out[c] = (a0 + a1) >> 1;
        out[4 + c] = (a3 + a2) >> 1;
        out[8 + c] = (a0 - a1) >> 1;
        out[12 + c] = (a3 - a2) >> 1;
    }
    out
}

/// Exact ITU-T H.264 §8.5.10 inverse `4x4` Hadamard + scaling for `Intra_16x16` Luma DC.
#[inline]
pub(crate) fn inverse_hadamard4x4_dequant(q_dc_raster: &[i16; 16], qp: u8) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for r in 0..4 {
        let b = r * 4;
        let c0 = i32::from(q_dc_raster[b]);
        let c1 = i32::from(q_dc_raster[b + 1]);
        let c2 = i32::from(q_dc_raster[b + 2]);
        let c3 = i32::from(q_dc_raster[b + 3]);
        let e0 = c0 + c2;
        let e1 = c0 - c2;
        let e2 = c1 - c3;
        let e3 = c1 + c3;
        tmp[b] = e0 + e3;
        tmp[b + 1] = e1 + e2;
        tmp[b + 2] = e1 - e2;
        tmp[b + 3] = e0 - e3;
    }
    let qp_per = (qp / 6) as u32;
    let v0 = LEVEL_SCALE[(qp % 6) as usize][0];
    let mut out = [0i32; 16];
    for c in 0..4 {
        let e0 = tmp[c] + tmp[8 + c];
        let e1 = tmp[c] - tmp[8 + c];
        let e2 = tmp[4 + c] - tmp[12 + c];
        let e3 = tmp[4 + c] + tmp[12 + c];
        let f = [e0 + e3, e1 + e2, e1 - e2, e0 - e3];
        for r in 0..4 {
            // ITU-T H.264 §8.5.10 Eqs. (8-324) & (8-325): `dcY_ij` feeds directly into
            // `inverse_dct4x4_add`'s `(h + 32) >> 6` scaling, so shift threshold is `qP >= 12`.
            out[r * 4 + c] = if qp >= 12 {
                (f[r] * v0) << (qp_per - 2)
            } else {
                (f[r] * v0 + (1 << (1 - qp_per))) >> (2 - qp_per)
            };
        }
    }
    out
}

/// Forward `2x2` Hadamard transform for 4:2:0 Chroma DC.
#[inline]
pub(crate) fn forward_hadamard2x2(dc: &[i32; 4]) -> [i32; 4] {
    let s0 = dc[0] + dc[1];
    let d0 = dc[0] - dc[1];
    let s1 = dc[2] + dc[3];
    let d1 = dc[2] - dc[3];
    [s0 + s1, d0 + d1, s0 - s1, d0 - d1]
}

/// Exact ITU-T H.264 §8.5.11 inverse `2x2` Hadamard + scaling for 4:2:0 Chroma DC.
#[inline]
pub(crate) fn inverse_hadamard2x2_dequant(q_dc: &[i16; 4], qpc: u8) -> [i32; 4] {
    let c00 = i32::from(q_dc[0]);
    let c01 = i32::from(q_dc[1]);
    let c10 = i32::from(q_dc[2]);
    let c11 = i32::from(q_dc[3]);
    let f = [
        c00 + c01 + c10 + c11,
        c00 - c01 + c10 - c11,
        c00 + c01 - c10 - c11,
        c00 - c01 - c10 + c11,
    ];
    let qp_per = (qpc / 6) as u32;
    let v0 = LEVEL_SCALE[(qpc % 6) as usize][0];
    let mut out = [0i32; 4];
    for i in 0..4 {
        // ITU-T H.264 §8.5.11.2 Eqs. (8-329) & (8-330): `dcC_ij` feeds directly into
        // `inverse_dct4x4_add`'s `(h + 32) >> 6` scaling, so shift threshold is `qP_C >= 6`.
        out[i] = if qpc >= 6 {
            (f[i] * v0) << (qp_per - 1)
        } else {
            (f[i] * v0) >> 1
        };
    }
    out
}

/// Quantize a `4x4` DCT block (`start_idx = 0` for Inter, `1` for AC-only Intra_16x16 / Chroma)
/// into zig-zag scan order `q_zz` and return `(any_nonzero, overflow_ipcm)`.
#[inline]
pub(crate) fn quantize_4x4(
    dct: &[i32; 16],
    qp: u8,
    is_intra: bool,
    start_zz: usize,
    q_zz: &mut [i16; 16],
) -> (bool, bool) {
    let qp_per = (qp / 6) as u32;
    let qp_rem = (qp % 6) as usize;
    let qbits = 15 + qp_per;
    let bias = (1i64 << qbits) / if is_intra { 3 } else { 6 };
    let mf_row = &QUANT_MF[qp_rem];

    q_zz.fill(0);
    let mut any_nz = false;
    let mut overflow = false;
    for zz in start_zz..16 {
        let raster = ZIGZAG_4X4[zz];
        let coeff = dct[raster];
        if coeff == 0 {
            continue;
        }
        let mag = i64::from(coeff.unsigned_abs());
        let mf = i64::from(mf_row[POS_CLASS_4X4[raster]]);
        let level = ((mag * mf + bias) >> qbits) as i32;
        if level != 0 {
            any_nz = true;
            if level > i32::from(MAX_CAVLC_ABS_LEVEL) {
                overflow = true;
            }
            let signed = if coeff < 0 { -level } else { level };
            q_zz[zz] = signed.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        }
    }
    (any_nz, overflow)
}

/// Quantize `4x4` Hadamard Luma DC (`Intra_16x16`) into zig-zag scan order `q_zz`
/// and raster order `q_raster`, returning `(any_nonzero, overflow_ipcm)`.
#[inline]
pub(crate) fn quantize_hadamard4x4(
    had: &[i32; 16],
    qp: u8,
    q_zz: &mut [i16; 16],
    q_raster: &mut [i16; 16],
) -> (bool, bool) {
    let qp_per = (qp / 6) as u32;
    let mf0 = i64::from(QUANT_MF[(qp % 6) as usize][0]);
    let qbits = 16 + qp_per;
    let bias = (1i64 << qbits) / 3;

    q_zz.fill(0);
    q_raster.fill(0);
    let mut any_nz = false;
    let mut overflow = false;
    for zz in 0..16 {
        let raster = ZIGZAG_4X4[zz];
        let coeff = had[raster];
        if coeff == 0 {
            continue;
        }
        let level = ((i64::from(coeff.unsigned_abs()) * mf0 + bias) >> qbits) as i32;
        if level != 0 {
            any_nz = true;
            if level > i32::from(MAX_CAVLC_ABS_LEVEL) {
                overflow = true;
            }
            let signed = if coeff < 0 { -level } else { level };
            let clamped = signed.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            q_zz[zz] = clamped;
            q_raster[raster] = clamped;
        }
    }
    (any_nz, overflow)
}

/// Quantize `2x2` Hadamard Chroma DC (`4:2:0`) in raster scan `0..4`,
/// returning `(any_nonzero, overflow_ipcm)`.
#[inline]
pub(crate) fn quantize_hadamard2x2(
    had: &[i32; 4],
    qpc: u8,
    is_intra: bool,
    q_dc: &mut [i16; 4],
) -> (bool, bool) {
    let qp_per = (qpc / 6) as u32;
    let mf0 = i64::from(QUANT_MF[(qpc % 6) as usize][0]);
    let qbits = 16 + qp_per;
    let bias = (1i64 << qbits) / if is_intra { 3 } else { 6 };

    q_dc.fill(0);
    let mut any_nz = false;
    let mut overflow = false;
    for i in 0..4 {
        let coeff = had[i];
        if coeff == 0 {
            continue;
        }
        let level = ((i64::from(coeff.unsigned_abs()) * mf0 + bias) >> qbits) as i32;
        if level != 0 {
            any_nz = true;
            if level > i32::from(MAX_CAVLC_ABS_LEVEL) {
                overflow = true;
            }
            let signed = if coeff < 0 { -level } else { level };
            q_dc[i] = signed.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        }
    }
    (any_nz, overflow)
}

/// Exact ITU-T H.264 §8.5.12.1 dequantization of zig-zag quantized `q_zz` into
/// raster `4x4` `dequant`, optionally substituting pre-scaled Hadamard `dc_override` at `[0]`.
#[inline]
pub(crate) fn dequantize_4x4(q_zz: &[i16; 16], qp: u8, dc_override: Option<i32>) -> [i32; 16] {
    let qp_per = (qp / 6) as u32;
    let v_row = &LEVEL_SCALE[(qp % 6) as usize];
    let mut out = [0i32; 16];
    let start_zz = if dc_override.is_some() { 1 } else { 0 };
    if let Some(dc) = dc_override {
        out[0] = dc;
    }
    for zz in start_zz..16 {
        let q = i32::from(q_zz[zz]);
        if q != 0 {
            let raster = ZIGZAG_4X4[zz];
            out[raster] = (q * v_row[POS_CLASS_4X4[raster]]) << qp_per;
        }
    }
    out
}
