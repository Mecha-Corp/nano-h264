// Device-side ITU-T H.264 §8.5 integer 4x4 DCT/IDCT, quant/dequant, and
// half-warp-cooperative 4:2:0 8x8 chroma prediction/transform/reconstruction.
//
// All 4x4 coefficient loops are compile-time unrolled against constexpr
// `zigzag_4x4` and `pos_class_4x4` lookups so 16-element arrays live strictly
// in scalar registers (`0 bytes` local-memory stack frame).
#pragma once

#include "nano_h264_tables.cuh"
#include "types.cuh"

namespace nano_h264 {

__device__ __forceinline__ void forward_dct4x4_dev(const int16_t res[16],
                                                   int32_t out[16]) {
  int32_t tmp[16];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int b = r * 4;
    const int32_t s0 = res[b] + res[b + 3];
    const int32_t s3 = res[b] - res[b + 3];
    const int32_t s1 = res[b + 1] + res[b + 2];
    const int32_t s2 = res[b + 1] - res[b + 2];
    tmp[b] = s0 + s1;
    tmp[b + 1] = s3 * 2 + s2;
    tmp[b + 2] = s0 - s1;
    tmp[b + 3] = s3 - s2 * 2;
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int32_t s0 = tmp[c] + tmp[12 + c];
    const int32_t s3 = tmp[c] - tmp[12 + c];
    const int32_t s1 = tmp[4 + c] + tmp[8 + c];
    const int32_t s2 = tmp[4 + c] - tmp[8 + c];
    out[c] = s0 + s1;
    out[4 + c] = s3 * 2 + s2;
    out[8 + c] = s0 - s1;
    out[12 + c] = s3 - s2 * 2;
  }
}

__device__ __forceinline__ void inverse_dct4x4_add_dev(const int32_t dq[16],
                                                       const uint8_t* pred,
                                                       int pred_stride,
                                                       uint8_t* dst,
                                                       int dst_stride) {
  int32_t f[16];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int b = r * 4;
    const int32_t e0 = dq[b] + dq[b + 2];
    const int32_t e1 = dq[b] - dq[b + 2];
    const int32_t e2 = (dq[b + 1] >> 1) - dq[b + 3];
    const int32_t e3 = dq[b + 1] + (dq[b + 3] >> 1);
    f[b] = e0 + e3;
    f[b + 1] = e1 + e2;
    f[b + 2] = e1 - e2;
    f[b + 3] = e0 - e3;
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int32_t g0 = f[c] + f[8 + c];
    const int32_t g1 = f[c] - f[8 + c];
    const int32_t g2 = (f[4 + c] >> 1) - f[12 + c];
    const int32_t g3 = f[4 + c] + (f[12 + c] >> 1);
    const int32_t h[4] = {g0 + g3, g1 + g2, g1 - g2, g0 - g3};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int p = pred[r * pred_stride + c];
      dst[r * dst_stride + c] =
          static_cast<uint8_t>(clamp_i32(p + ((h[r] + 32) >> 6), 0, 255));
    }
  }
}

template <int kStartZz, bool kIsIntra>
__device__ __forceinline__ void quantize_4x4_dev(const int32_t dct[16],
                                                 uint8_t qp,
                                                 int16_t q_zz[16],
                                                 bool* any_nz,
                                                 bool* overflow) {
  static_assert(kStartZz == 0 || kStartZz == 1, "invalid kStartZz");
  const uint32_t qp_per = qp / 6;
  const uint32_t qp_rem = qp % 6;
  const uint32_t qbits = 15 + qp_per;
  const int64_t bias = (1LL << qbits) / (kIsIntra ? 3 : 6);
  const int64_t mf0 = kQuantMf[qp_rem][0];
  const int64_t mf1 = kQuantMf[qp_rem][1];
  const int64_t mf2 = kQuantMf[qp_rem][2];

  bool nz = false;
  bool ovf = false;
  if constexpr (kStartZz == 1) {
    q_zz[0] = 0;
  }
#pragma unroll
  for (int zz = kStartZz; zz < 16; ++zz) {
    const int raster = zigzag_4x4(zz);
    const int cls = pos_class_4x4(raster);
    const int64_t mf = (cls == 0) ? mf0 : ((cls == 1) ? mf1 : mf2);
    const int32_t coeff = dct[raster];
    int16_t out_q = 0;
    if (coeff != 0) {
      const int64_t mag =
          coeff < 0 ? -static_cast<int64_t>(coeff) : static_cast<int64_t>(coeff);
      const int32_t level = static_cast<int32_t>((mag * mf + bias) >> qbits);
      if (level != 0) {
        nz = true;
        if (level > kMaxCavlcAbsLevel) ovf = true;
        const int32_t signed_lvl = coeff < 0 ? -level : level;
        out_q = static_cast<int16_t>(clamp_i32(signed_lvl, -32768, 32767));
      }
    }
    q_zz[zz] = out_q;
  }
  *any_nz = nz;
  *overflow = ovf;
}

template <bool kHasDcOverride>
__device__ __forceinline__ void dequantize_4x4_dev(const int16_t q_zz[16],
                                                   uint8_t qp,
                                                   int32_t dc_override,
                                                   int32_t out[16]) {
  const uint32_t qp_per = qp / 6;
  const uint32_t qp_rem = qp % 6;
  const int32_t shift_scale = 1 << qp_per;
  const int32_t ls0 = kLevelScale[qp_rem][0] * shift_scale;
  const int32_t ls1 = kLevelScale[qp_rem][1] * shift_scale;
  const int32_t ls2 = kLevelScale[qp_rem][2] * shift_scale;

  if constexpr (kHasDcOverride) {
    out[0] = dc_override;
  }
  constexpr int kStartZz = kHasDcOverride ? 1 : 0;
#pragma unroll
  for (int zz = kStartZz; zz < 16; ++zz) {
    const int raster = zigzag_4x4(zz);
    const int cls = pos_class_4x4(raster);
    const int32_t ls = (cls == 0) ? ls0 : ((cls == 1) ? ls1 : ls2);
    const int32_t q = q_zz[zz];
    out[raster] = (q != 0) ? (q * ls) : 0;
  }
}

// Compute the tight worst-case CAVLC bit length across all possible neighbor
// `nC` values for `coeffs[kStartZz..kEndZz]` (`|level| <= kMaxCavlcAbsLevel`),
// matching `cavlc::cavlc_block_max_bits` bit-for-bit using two `#pragma unroll`
// scalar passes (`0 bytes` local-memory stack frame) to enforce ITU-T H.264
// Annex A §A.3.1(h)'s `3,200`-bit `macroblock_layer()` ceiling.
template <int kStartZz, int kEndZz, bool kIsChromaDc>
__device__ __forceinline__ uint32_t cavlc_block_max_bits_dev(
    const int16_t* coeffs) {
  constexpr int kMaxNumCoeff = kEndZz - kStartZz;
  static_assert((kIsChromaDc && kStartZz == 0 && kEndZz == 4) ||
                    (!kIsChromaDc && (kStartZz == 0 || kStartZz == 1) &&
                     kEndZz == 16),
                "invalid CAVLC block range");

  int total_coeff = 0;
  int total_zeros = 0;
  int trailing_ones = 0;
  bool seen_nonzero = false;
  bool still_trailing = true;
#pragma unroll
  for (int i = kEndZz - 1; i >= kStartZz; --i) {
    const int16_t c = coeffs[i];
    if (c == 0) {
      if (seen_nonzero) {
        total_zeros += 1;
      }
    } else {
      seen_nonzero = true;
      total_coeff += 1;
      if (still_trailing && (c == 1 || c == -1) && trailing_ones < 3) {
        trailing_ones += 1;
      } else {
        still_trailing = false;
      }
    }
  }

  const uint32_t ct_bits =
      kIsChromaDc
          ? static_cast<uint32_t>(
                kCoeffTokenVlc[4][total_coeff][trailing_ones].len)
          : static_cast<uint32_t>(
                kMaxCoeffTokenLen4x4[total_coeff][trailing_ones]);
  if (total_coeff == 0) {
    return ct_bits;
  }

  uint32_t bits = ct_bits + static_cast<uint32_t>(trailing_ones);
  if (total_coeff < kMaxNumCoeff) {
    const uint8_t tz_len =
        kIsChromaDc ? kTotalZerosChromaDc[total_coeff][total_zeros].len
                    : kTotalZeros4x4[total_coeff][total_zeros].len;
    bits += static_cast<uint32_t>(tz_len);
  }

  uint32_t suffix_length = (total_coeff > 10 && trailing_ones < 3) ? 1u : 0u;
  int zeros_left = total_zeros;
  int nz_idx = 0;
  int current_run = 0;

#pragma unroll
  for (int i = kEndZz - 1; i >= kStartZz; --i) {
    const int16_t c = coeffs[i];
    if (c == 0) {
      if (nz_idx > 0) {
        current_run += 1;
      }
    } else {
      if (nz_idx > 0 && zeros_left > 0) {
        const int table_row = zeros_left < 7 ? zeros_left : 7;
        const uint32_t rb_len =
            (table_row < 7 || current_run <= 14)
                ? static_cast<uint32_t>(kRunBefore[table_row][current_run].len)
                : 11u;
        bits += rb_len;
        zeros_left -= current_run;
      }
      current_run = 0;

      if (nz_idx >= trailing_ones) {
        const uint32_t abs_level = static_cast<uint32_t>(
            c < 0 ? -static_cast<int32_t>(c) : static_cast<int32_t>(c));
        const uint32_t adj_abs = (nz_idx == trailing_ones && trailing_ones < 3)
                                     ? (abs_level - 1u)
                                     : abs_level;
        const uint32_t level_code =
            (c > 0) ? ((adj_abs - 1u) << 1) : (((adj_abs - 1u) << 1) + 1u);

        if (suffix_length == 0u) {
          bits += (level_code < 14u)
                      ? (level_code + 1u)
                      : ((level_code < 30u) ? 19u : 28u);
        } else {
          const uint32_t prefix = level_code >> suffix_length;
          bits += (prefix < 15u) ? (prefix + 1u + suffix_length) : 28u;
        }

        if (suffix_length == 0u) {
          suffix_length = 1u;
        }
        if (abs_level > (3u << (suffix_length - 1u)) && suffix_length < 6u) {
          suffix_length += 1u;
        }
      }
      nz_idx += 1;
    }
  }
  return bits;
}

// Compute one 8-sample row `r` (`0..7`) of ITU-T H.264 §8.4.2.2.2 eighth-pel
// bilinear 4:2:0 chroma motion compensation into `dst_row[0..8]` and return
// that row's SAD against `cur_row[0..8]`.
__device__ __forceinline__ uint32_t extract_chroma_pred_row8_and_sad_dev(
    const uint8_t* __restrict__ cur_c,
    const uint8_t* __restrict__ ref_c,
    int cw,
    int ch,
    int mb_cx,
    int mb_cy,
    int r,
    int mv_x_qpel,
    int mv_y_qpel,
    uint8_t* dst_row) {
  const int dx_int = div_euclid_8(mv_x_qpel);
  const int dy_int = div_euclid_8(mv_y_qpel);
  const int fx = rem_euclid_8(mv_x_qpel);
  const int fy = rem_euclid_8(mv_y_qpel);
  const int x0 = mb_cx + dx_int;
  const int y0 = mb_cy + dy_int;
  const int max_x = cw - 1;
  const int max_y = ch - 1;
  const uint8_t* cur_row = cur_c + (mb_cy + r) * cw + mb_cx;

  uint32_t row_sad = 0;
  if (fx == 0 && fy == 0) {
    const int ry = clamp_i32(y0 + r, 0, max_y);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int rx = clamp_i32(x0 + c, 0, max_x);
      const uint8_t p = ref_c[ry * cw + rx];
      dst_row[c] = p;
      const int d = static_cast<int>(cur_row[c]) - static_cast<int>(p);
      row_sad += static_cast<uint32_t>(d < 0 ? -d : d);
    }
    return row_sad;
  }

  const int w00 = (8 - fx) * (8 - fy);
  const int w10 = fx * (8 - fy);
  const int w01 = (8 - fx) * fy;
  const int w11 = fx * fy;
  const int ry0 = clamp_i32(y0 + r, 0, max_y);
  const int ry1 = clamp_i32(y0 + r + 1, 0, max_y);
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const int rx0 = clamp_i32(x0 + c, 0, max_x);
    const int rx1 = clamp_i32(x0 + c + 1, 0, max_x);
    const int a = ref_c[ry0 * cw + rx0];
    const int b = ref_c[ry0 * cw + rx1];
    const int cp = ref_c[ry1 * cw + rx0];
    const int d = ref_c[ry1 * cw + rx1];
    const uint8_t p =
        static_cast<uint8_t>((w00 * a + w10 * b + w01 * cp + w11 * d + 32) >> 6);
    dst_row[c] = p;
    const int diff = static_cast<int>(cur_row[c]) - static_cast<int>(p);
    row_sad += static_cast<uint32_t>(diff < 0 ? -diff : diff);
  }
  return row_sad;
}

// Half-warp-cooperative (`16` lanes in `sub_mask`, `tid = 0..15`) ITU-T H.264
// §8.5 4:2:0 `8x8` Chroma `4x4` AC + `2x2` Hadamard DC forward transform,
// quantization, `cbp_chroma` (`0..=2`), §A.3.1(h) `3,200`-bit `macroblock_layer()`
// ceiling verification, and closed-loop reconstruction (with `I_PCM` raw-plane
// copy on CAVLC level or macroblock bit-budget overflow).
//
// Lanes `0..3` own the four `4x4` Cb blocks, lanes `4..7` own the four `4x4`
// Cr blocks, and all `16` lanes participate in every `width = 16` warp shuffle,
// ballot, and row-parallel `cbp_c == 0` / `I_PCM` reconstruction store.
template <bool kIsIntra>
__device__ __forceinline__ uint8_t analyze_and_recon_chroma_8x8_halfwarp(
    int tid,
    unsigned sub_mask,
    const uint8_t* __restrict__ cur_u,
    const uint8_t* __restrict__ cur_v,
    const uint8_t s_pred_u[64],
    const uint8_t s_pred_v[64],
    uint8_t* __restrict__ rec_u,
    uint8_t* __restrict__ rec_v,
    int cw,
    int cx0,
    int cy0,
    uint8_t qp,
    int16_t chroma_dc_out[2][4],
    int16_t chroma_ac_out[2][4][16],
    bool luma_ovf,
    bool luma_multi_quadrant,
    uint32_t luma_blk_bits,
    bool* out_any_ovf) {
  const uint8_t qpc = kChromaQpTable[qp <= 51 ? qp : 51];
  const uint32_t qp_per_c = qpc / 6;
  const uint32_t qp_rem_c = qpc % 6;
  const int64_t mf0_c = kQuantMf[qp_rem_c][0];
  const uint32_t qbits_c = 16 + qp_per_c;
  const int64_t bias_c = (1LL << qbits_c) / (kIsIntra ? 3 : 6);
  const int32_t v0_c = kLevelScale[qp_rem_c][0];

  int16_t my_ac_q[16];
  int32_t my_dc = 0;
  bool c_ac_nz = false;
  bool c_ovf = false;

  const int ic = tid >> 2;    // 0 = Cb (lanes 0..3), 1 = Cr (lanes 4..7)
  const int blk4 = tid & 3;   // 0..3
  const int cbx = (blk4 & 1) * 4;
  const int cby = (blk4 >> 1) * 4;

  if (tid < 8) {
    const uint8_t* cur_c = (ic == 0) ? cur_u : cur_v;
    const uint8_t* pred_c = (ic == 0) ? s_pred_u : s_pred_v;
    int16_t cres[16];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        cres[r * 4 + c] =
            static_cast<int16_t>(cur_c[(cy0 + cby + r) * cw + (cx0 + cbx + c)]) -
            static_cast<int16_t>(pred_c[(cby + r) * 8 + (cbx + c)]);
      }
    }
    int32_t cdct[16];
    forward_dct4x4_dev(cres, cdct);
    my_dc = cdct[0];
    quantize_4x4_dev<1, kIsIntra>(cdct, qpc, my_ac_q, &c_ac_nz, &c_ovf);
  }

  // All 16 lanes in `sub_mask` execute `width = 16` shuffles unconditionally.
  const int plane_base = (tid < 4) ? 0 : 4;
  const int32_t dc0 = __shfl_sync(sub_mask, my_dc, plane_base + 0, 16);
  const int32_t dc1 = __shfl_sync(sub_mask, my_dc, plane_base + 1, 16);
  const int32_t dc2 = __shfl_sync(sub_mask, my_dc, plane_base + 2, 16);
  const int32_t dc3 = __shfl_sync(sub_mask, my_dc, plane_base + 3, 16);

  const int32_t s_odd = (blk4 & 1) ? -1 : 1;
  const int32_t s_half = (blk4 & 2) ? -1 : 1;
  int16_t my_dc_q = 0;
  bool c_dc_nz = false;
  if (tid < 8) {
    const int32_t had = (dc0 + s_odd * dc1) + s_half * (dc2 + s_odd * dc3);
    if (had != 0) {
      const int64_t mag =
          had < 0 ? -static_cast<int64_t>(had) : static_cast<int64_t>(had);
      const int32_t lvl = static_cast<int32_t>((mag * mf0_c + bias_c) >> qbits_c);
      if (lvl != 0) {
        c_dc_nz = true;
        if (lvl > kMaxCavlcAbsLevel) c_ovf = true;
        const int32_t signed_lvl = had < 0 ? -lvl : lvl;
        my_dc_q = static_cast<int16_t>(clamp_i32(signed_lvl, -32768, 32767));
      }
    }
  }

  const bool any_c_ac = (__any_sync(sub_mask, c_ac_nz) != 0);
  const bool any_c_dc = (__any_sync(sub_mask, c_dc_nz) != 0);
  bool any_ovf = (__any_sync(sub_mask, luma_ovf || c_ovf) != 0);
  const uint8_t cbp_c = any_c_ac ? 2u : (any_c_dc ? 1u : 0u);

  const int32_t q0 =
      __shfl_sync(sub_mask, static_cast<int32_t>(my_dc_q), plane_base + 0, 16);
  const int32_t q1 =
      __shfl_sync(sub_mask, static_cast<int32_t>(my_dc_q), plane_base + 1, 16);
  const int32_t q2 =
      __shfl_sync(sub_mask, static_cast<int32_t>(my_dc_q), plane_base + 2, 16);
  const int32_t q3 =
      __shfl_sync(sub_mask, static_cast<int32_t>(my_dc_q), plane_base + 3, 16);

  // Enforce ITU-T H.264 Annex A §A.3.1(h) (`macroblock_layer() <= 3,200` bits).
  // When `!luma_multi_quadrant && cbp_c < 2`, at most 4 `4x4` blocks (`<= 4*464`)
  // and 2 `2x2` Chroma DC blocks (`<= 2*120`) are coded (`64 + 1856 + 240 = 2160 <= 3200`).
  if (!any_ovf && (luma_multi_quadrant || cbp_c == 2u)) {
    uint32_t c_bits = 0u;
    if (cbp_c == 2u && tid < 8) {
      c_bits += cavlc_block_max_bits_dev<1, 16, false>(my_ac_q);
    }
    if (cbp_c > 0u && (tid == 0 || tid == 4)) {
      const int16_t dc_q4[4] = {
          static_cast<int16_t>(q0),
          static_cast<int16_t>(q1),
          static_cast<int16_t>(q2),
          static_cast<int16_t>(q3),
      };
      c_bits += cavlc_block_max_bits_dev<0, 4, true>(dc_q4);
    }
    const uint32_t total_mb_bits =
        kMaxMbHeaderBits +
        halfwarp_reduce_sum_u32(sub_mask, luma_blk_bits + c_bits);
    if (total_mb_bits > kMaxMbLayerBits) {
      any_ovf = true;
    }
  }
  *out_any_ovf = any_ovf;

  if (any_ovf) {
    // I_PCM fallback: lanes 0..7 copy Cb rows 0..7, lanes 8..15 copy Cr rows 0..7.
    const int r = tid & 7;
    uint8_t* dst_c = (tid < 8) ? rec_u : rec_v;
    const uint8_t* src_c = (tid < 8) ? cur_u : cur_v;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      dst_c[(cy0 + r) * cw + (cx0 + c)] = src_c[(cy0 + r) * cw + (cx0 + c)];
    }
    return cbp_c;
  }

  if (cbp_c == 0u) {
    const int r = tid & 7;
    uint8_t* dst_c = (tid < 8) ? rec_u : rec_v;
    const uint8_t* pred_c = (tid < 8) ? s_pred_u : s_pred_v;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      dst_c[(cy0 + r) * cw + (cx0 + c)] = pred_c[r * 8 + c];
    }
    return 0u;
  }

  if (tid < 8) {
    chroma_dc_out[ic][blk4] = my_dc_q;
    if (cbp_c == 2u) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        chroma_ac_out[ic][blk4][i] = my_ac_q[i];
      }
    }
  }

  if (tid < 8) {
    const int32_t f_blk = (q0 + s_odd * q1) + s_half * (q2 + s_odd * q3);
    const int32_t scaled = f_blk * v0_c;
    const int32_t dq_dc =
        (qpc >= 6) ? (scaled * (1 << (qp_per_c - 1))) : (scaled >> 1);

    int32_t cdq[16];
    if (cbp_c == 2u) {
      dequantize_4x4_dev<true>(my_ac_q, qpc, dq_dc, cdq);
    } else {
      cdq[0] = dq_dc;
#pragma unroll
      for (int i = 1; i < 16; ++i) {
        cdq[i] = 0;
      }
    }
    uint8_t* rec_c = (ic == 0) ? rec_u : rec_v;
    const uint8_t* pred_c = (ic == 0) ? s_pred_u : s_pred_v;
    inverse_dct4x4_add_dev(cdq, &pred_c[cby * 8 + cbx], 8,
                           &rec_c[(cy0 + cby) * cw + (cx0 + cbx)], cw);
  }
  return cbp_c;
}

}  // namespace nano_h264
