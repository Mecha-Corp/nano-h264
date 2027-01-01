// GPU macroblock analysis + closed-loop reconstruction kernels for Inter (P)
// and IDR (Intra_16x16) frames.
//
// Both kernels pack 4 macroblocks (4 independent 16-lane half-warps = 64
// threads = 2 full 32-lane warps) per CUDA block, eliminating half-warp idle
// lanes, local-memory stack frames, and serial single-thread chroma/Hadamard
// bottlenecks while strictly adhering to Volta/Ampere Independent Thread
// Scheduling via explicit `width = 16` sub-warp masks (`0x0000FFFFu` and
// `0xFFFF0000u`).
#pragma once

#include "transform.cuh"

namespace nano_h264 {

constexpr int kInterMbsPerBlock = 4;
constexpr int kIdrWaveMbs = 4;

static_assert(kHalfWarpLanes == 16 && kInterMbsPerBlock == 4 &&
                  kIdrWaveMbs == 4,
              "analyze kernels pack 4x 16-lane half-warps (2 full warps) per block");

namespace detail {

__device__ __forceinline__ void write_ipcm_luma_and_payload_halfwarp(
    int tid,
    const uint8_t s_cur_y[256],
    const uint8_t* __restrict__ cur_u,
    const uint8_t* __restrict__ cur_v,
    uint8_t* __restrict__ dst_rec_y,
    uint8_t* __restrict__ ipcm_payload,
    int w,
    int cw,
    int x0,
    int y0,
    int cx0,
    int cy0) {
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    const uint8_t px = s_cur_y[tid * 16 + c];
    dst_rec_y[(y0 + tid) * w + (x0 + c)] = px;
    ipcm_payload[tid * 16 + c] = px;
  }
  const int cr = tid & 7;
  const uint8_t* src_c = (tid < 8) ? cur_u : cur_v;
  uint8_t* dst_ipcm_c = ipcm_payload + ((tid < 8) ? 256 : 320) + cr * 8;
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    dst_ipcm_c[c] = src_c[(cy0 + cr) * cw + (cx0 + c)];
  }
}

}  // namespace detail

// Multi-MB warp-packed P-frame motion search + DCT/quant/dequant/IDCT kernel.
// Grid: `((mb_width + 3) / 4, mb_height)`, Block: `dim3(16, 4)` (`64` threads =
// `2` full warps = `4` macroblocks per block, `1` lane per `4x4` luma block).
__global__ __launch_bounds__(kHalfWarpLanes * kInterMbsPerBlock) void inter_frame_kernel(
    const uint8_t* __restrict__ cur_y,
    const uint8_t* __restrict__ cur_u,
    const uint8_t* __restrict__ cur_v,
    const uint8_t* __restrict__ prev_y,
    const uint8_t* __restrict__ prev_u,
    const uint8_t* __restrict__ prev_v,
    uint8_t* __restrict__ next_y,
    uint8_t* __restrict__ next_u,
    uint8_t* __restrict__ next_v,
    InterMbHeader* __restrict__ out_headers,
    InterMbCoeffs* __restrict__ out_coeffs,
    const CudaFrameMeta* __restrict__ frame_meta,
    int padded_w,
    int padded_h,
    int has_prior,
    int16_t prior_x,
    int16_t prior_y,
    int16_t search_range,
    uint32_t skip_luma_sad,
    uint32_t skip_chroma_sad,
    uint8_t qp) {
  const int tid = threadIdx.x;  // 0..15 (one 4x4 luma sub-block per lane)
  const int sub = threadIdx.y;  // 0..3  (macroblock slot within 4-MB block)
  const unsigned sub_mask = (sub & 1) ? 0xFFFF0000u : 0x0000FFFFu;
  const int sub_shift = (sub & 1) * 16;

  const int mb_width = padded_w >> 4;
  const int mb_x = static_cast<int>(blockIdx.x) * kInterMbsPerBlock + sub;
  const int mb_y = static_cast<int>(blockIdx.y);

  __shared__ uint8_t s_cur_y[kInterMbsPerBlock][256];
  __shared__ uint8_t s_pred_y[kInterMbsPerBlock][256];
  __shared__ uint8_t s_pred_u[kInterMbsPerBlock][64];
  __shared__ uint8_t s_pred_v[kInterMbsPerBlock][64];

  // Uniform across all 16 lanes of `sub_mask`: when `mb_x >= mb_width`, the
  // entire 16-lane half-warp exits together without affecting its sibling
  // half-warp's disjoint `sub_mask`.
  if (mb_x >= mb_width) return;

  const int mb_idx = mb_y * mb_width + mb_x;
  const int w = padded_w;
  const int h = padded_h;
  const int cw = w >> 1;
  const int ch = h >> 1;
  const int x0 = mb_x * 16;
  const int y0 = mb_y * 16;
  const int cx0 = mb_x * 8;
  const int cy0 = mb_y * 8;
  const int bx = kLumaBlkX[tid];
  const int by = kLumaBlkY[tid];

#pragma unroll
  for (int c = 0; c < 16; ++c) {
    s_cur_y[sub][tid * 16 + c] = cur_y[(y0 + tid) * w + (x0 + c)];
  }
  __syncwarp(sub_mask);

  auto eval_luma_sad = [&](int dx, int dy) -> uint32_t {
    uint32_t row_sad = 0;
    const int ry = clamp_i32(y0 + tid + dy, 0, h - 1);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int rx = clamp_i32(x0 + c + dx, 0, w - 1);
      const int diff = static_cast<int>(s_cur_y[sub][tid * 16 + c]) -
                       static_cast<int>(prev_y[ry * w + rx]);
      row_sad += static_cast<uint32_t>(diff < 0 ? -diff : diff);
    }
    return halfwarp_reduce_sum_u32(sub_mask, row_sad);
  };

  const uint32_t sad0 = eval_luma_sad(0, 0);
  uint32_t csad_row = 0;
  {
    const int cr = tid & 7;
    const int row_off = (cy0 + cr) * cw + cx0;
    const uint8_t* c_src = (tid < 8) ? cur_u : cur_v;
    const uint8_t* c_ref = (tid < 8) ? prev_u : prev_v;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int d = static_cast<int>(c_src[row_off + c]) -
                    static_cast<int>(c_ref[row_off + c]);
      csad_row += static_cast<uint32_t>(d < 0 ? -d : d);
    }
  }
  const uint32_t chroma_sad0 = halfwarp_reduce_sum_u32(sub_mask, csad_row);

  const int16_t clamped_gmv_x =
      static_cast<int16_t>(clamp_i32(frame_meta->gmv_x, kMinMvXPx, kMaxMvXPx));
  const int16_t clamped_gmv_y =
      static_cast<int16_t>(clamp_i32(frame_meta->gmv_y, kMinMvYPx, kMaxMvYPx));

  int16_t best_dx = 0;
  int16_t best_dy = 0;
  uint32_t best_cost = sad0;
  uint32_t best_sad = sad0;

  const bool instant_zero_skip =
      (clamped_gmv_x == 0 && clamped_gmv_y == 0 && sad0 <= skip_luma_sad &&
       chroma_sad0 <= skip_chroma_sad);

  if (!instant_zero_skip) {
    auto try_cand = [&](int16_t dx, int16_t dy, uint32_t bias) {
      if (dx == best_dx && dy == best_dy) return;
      const uint32_t sad = eval_luma_sad(dx, dy);
      const uint32_t cost = (UINT32_MAX - sad < bias) ? UINT32_MAX : (sad + bias);
      if (cost < best_cost) {
        best_cost = cost;
        best_sad = sad;
        best_dx = dx;
        best_dy = dy;
      }
    };

    if (clamped_gmv_x != 0 || clamped_gmv_y != 0) {
      try_cand(clamped_gmv_x, clamped_gmv_y, 0);
    }
    if (has_prior) {
      const int16_t clamped_px =
          static_cast<int16_t>(clamp_i32(prior_x, kMinMvXPx, kMaxMvXPx));
      const int16_t clamped_py =
          static_cast<int16_t>(clamp_i32(prior_y, kMinMvYPx, kMaxMvYPx));
      if ((clamped_px != 0 || clamped_py != 0) &&
          (clamped_px != clamped_gmv_x || clamped_py != clamped_gmv_y)) {
        try_cand(clamped_px, clamped_py, 16);
      }
    }
    const int16_t range = search_range > 1 ? search_range : 1;
    const int min_dx =
        clamp_i32(static_cast<int>(best_dx) - range, kMinMvXPx, kMaxMvXPx);
    const int max_dx =
        clamp_i32(static_cast<int>(best_dx) + range, kMinMvXPx, kMaxMvXPx);
    const int min_dy =
        clamp_i32(static_cast<int>(best_dy) - range, kMinMvYPx, kMaxMvYPx);
    const int max_dy =
        clamp_i32(static_cast<int>(best_dy) + range, kMinMvYPx, kMaxMvYPx);
    if (best_cost > skip_luma_sad) {
      const int16_t steps[3] = {4, 2, 1};
      for (int si = 0; si < 3; ++si) {
        const int16_t step = steps[si];
        if (step > range) continue;
        const int16_t cx = best_dx;
        const int16_t cy = best_dy;
        const int offs[4][2] = {{-step, 0}, {step, 0}, {0, -step}, {0, step}};
        for (int oi = 0; oi < 4; ++oi) {
          const int16_t nx =
              static_cast<int16_t>(clamp_i32(cx + offs[oi][0], min_dx, max_dx));
          const int16_t ny =
              static_cast<int16_t>(clamp_i32(cy + offs[oi][1], min_dy, max_dy));
          try_cand(nx, ny, 24);
        }
      }
    }
  }

  // Materialize winning luma & chroma predictions across all 16 half-warp lanes:
  // lanes 0..7 interpolate Cb rows 0..7, lanes 8..15 interpolate Cr rows 0..7.
  {
    const int ry = clamp_i32(y0 + tid + best_dy, 0, h - 1);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int rx = clamp_i32(x0 + c + best_dx, 0, w - 1);
      s_pred_y[sub][tid * 16 + c] = prev_y[ry * w + rx];
    }
  }
  const int mv_xq = static_cast<int>(best_dx) * 4;
  const int mv_yq = static_cast<int>(best_dy) * 4;
  const int cr = tid & 7;
  const uint32_t best_csad_row =
      (tid < 8)
          ? extract_chroma_pred_row8_and_sad_dev(
                cur_u, prev_u, cw, ch, cx0, cy0, cr, mv_xq, mv_yq,
                &s_pred_u[sub][cr * 8])
          : extract_chroma_pred_row8_and_sad_dev(
                cur_v, prev_v, cw, ch, cx0, cy0, cr, mv_xq, mv_yq,
                &s_pred_v[sub][cr * 8]);
  const uint32_t best_chroma_sad =
      (best_dx == 0 && best_dy == 0)
          ? chroma_sad0
          : halfwarp_reduce_sum_u32(sub_mask, best_csad_row);
  __syncwarp(sub_mask);

  InterMbHeader* dst_hdr = &out_headers[mb_idx];
  const bool coherent_skip =
      (((best_dx == clamped_gmv_x && best_dy == clamped_gmv_y) ||
        (best_dx == 0 && best_dy == 0)) &&
       best_sad <= skip_luma_sad && best_chroma_sad <= skip_chroma_sad);

  if (coherent_skip) {
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      next_y[(y0 + tid) * w + (x0 + c)] = s_pred_y[sub][tid * 16 + c];
    }
    uint8_t* dst_c = (tid < 8) ? next_u : next_v;
    const uint8_t* prd_c = (tid < 8) ? s_pred_u[sub] : s_pred_v[sub];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      dst_c[(cy0 + cr) * cw + (cx0 + c)] = prd_c[cr * 8 + c];
    }
    if (tid == 0) {
      dst_hdr->mv_x_qpel = static_cast<int16_t>(mv_xq);
      dst_hdr->mv_y_qpel = static_cast<int16_t>(mv_yq);
      dst_hdr->cbp_luma = 0;
      dst_hdr->cbp_chroma = 0;
      dst_hdr->force_ipcm = 0;
      dst_hdr->_pad = 0;
    }
    return;
  }

  InterMbCoeffs* dst_coeffs = &out_coeffs[mb_idx];

  // 16-lane parallel 4x4 Luma DCT + Quant in registers (zero shared/local spills).
  int16_t res[16];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      res[r * 4 + c] =
          static_cast<int16_t>(s_cur_y[sub][(by + r) * 16 + (bx + c)]) -
          static_cast<int16_t>(s_pred_y[sub][(by + r) * 16 + (bx + c)]);
    }
  }
  int32_t dct[16];
  forward_dct4x4_dev(res, dct);
  int16_t luma_q[16];
  bool luma_nz = false;
  bool luma_ovf = false;
  quantize_4x4_dev<0, false>(dct, qp, luma_q, &luma_nz, &luma_ovf);

  const uint32_t nz_bits = (__ballot_sync(sub_mask, luma_nz) >> sub_shift) & 0xFFFFu;
  const uint8_t cbp_l =
      static_cast<uint8_t>(((nz_bits & 0x000Fu) ? 1u : 0u) |
                           ((nz_bits & 0x00F0u) ? 2u : 0u) |
                           ((nz_bits & 0x0F00u) ? 4u : 0u) |
                           ((nz_bits & 0xF000u) ? 8u : 0u));
  const bool any_luma_ovf = (__any_sync(sub_mask, luma_ovf) != 0);
  const bool luma_multi_quad = (__popc(static_cast<uint32_t>(cbp_l)) >= 2);
  uint32_t luma_blk_bits = 0u;
  if (!any_luma_ovf && ((cbp_l & (1u << (tid >> 2))) != 0u)) {
    luma_blk_bits = cavlc_block_max_bits_dev<0, 16, false>(luma_q);
  }

  bool any_ovf = false;
  const uint8_t cbp_c = analyze_and_recon_chroma_8x8_halfwarp<false>(
      tid, sub_mask, cur_u, cur_v, s_pred_u[sub], s_pred_v[sub], next_u, next_v,
      cw, cx0, cy0, qp, dst_coeffs->chroma_dc_q, dst_coeffs->chroma_ac_q,
      any_luma_ovf, luma_multi_quad, luma_blk_bits, &any_ovf);

  if (tid == 0) {
    dst_hdr->mv_x_qpel = static_cast<int16_t>(mv_xq);
    dst_hdr->mv_y_qpel = static_cast<int16_t>(mv_yq);
    dst_hdr->cbp_luma = cbp_l;
    dst_hdr->cbp_chroma = cbp_c;
    dst_hdr->force_ipcm = any_ovf ? 1u : 0u;
    dst_hdr->_pad = 0u;
  }

  if (any_ovf) {
    detail::write_ipcm_luma_and_payload_halfwarp(
        tid, s_cur_y[sub], cur_u, cur_v, next_y,
        reinterpret_cast<uint8_t*>(dst_coeffs->luma_q), w, cw, x0, y0, cx0,
        cy0);
  } else if ((cbp_l & (1u << (tid >> 2))) != 0u) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      dst_coeffs->luma_q[tid][i] = luma_q[i];
    }
    int32_t dq[16];
    dequantize_4x4_dev<false>(luma_q, qp, 0, dq);
    inverse_dct4x4_add_dev(dq, &s_pred_y[sub][by * 16 + bx], 16,
                           &next_y[(y0 + by) * w + (x0 + bx)], w);
  } else {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        next_y[(y0 + by + r) * w + (x0 + bx + c)] =
            s_pred_y[sub][(by + r) * 16 + (bx + c)];
      }
    }
  }
}

// Slice-parallel, anti-diagonal wavefront IDR Intra_16x16 kernel.
// Grid: `dim3(num_slices)`, Block: `dim3(16, 4)` (`64` threads = `2` full warps).
//
// Because `I_16x16` Luma (`Vertical`, `Horizontal`, `DC`) and `8x8` 4-quadrant
// Chroma `DC` predictions depend strictly on in-slice left `(mb_x - 1, mb_y)`
// and top `(mb_x, mb_y - 1)` neighbors, up to 4 macroblock rows within each
// slice advance simultaneously along anti-diagonals `step = mb_x + sub` with
// bit-identical ITU-T H.264 §8.3 closed-loop reconstruction.
__global__ __launch_bounds__(kHalfWarpLanes * kIdrWaveMbs) void idr_slice_kernel(
    const uint8_t* __restrict__ cur_y,
    const uint8_t* __restrict__ cur_u,
    const uint8_t* __restrict__ cur_v,
    uint8_t* __restrict__ rec_y,
    uint8_t* __restrict__ rec_u,
    uint8_t* __restrict__ rec_v,
    IntraMb* __restrict__ out_mbs,
    int padded_w,
    int mb_width,
    int mb_height,
    int slice_rows,
    uint8_t qp) {
  const int slice_idx = static_cast<int>(blockIdx.x);
  const int slice_start_y = slice_idx * slice_rows;
  if (slice_start_y >= mb_height) return;
  const int slice_end_y = (slice_start_y + slice_rows < mb_height)
                              ? (slice_start_y + slice_rows)
                              : mb_height;

  const int tid = threadIdx.x;  // 0..15
  const int sub = threadIdx.y;  // 0..3
  const unsigned sub_mask = (sub & 1) ? 0xFFFF0000u : 0x0000FFFFu;

  const int w = padded_w;
  const int cw = w >> 1;
  const int bx = kLumaBlkX[tid];
  const int by = kLumaBlkY[tid];

  __shared__ uint8_t s_cur_y[kIdrWaveMbs][256];
  __shared__ uint8_t s_best_pred[kIdrWaveMbs][256];
  __shared__ uint8_t s_pred_u[kIdrWaveMbs][64];
  __shared__ uint8_t s_pred_v[kIdrWaveMbs][64];
  __shared__ int32_t s_dc[kIdrWaveMbs][16];

  const uint32_t qp_per = qp / 6;
  const uint32_t qp_rem = qp % 6;
  const int64_t mf0 = kQuantMf[qp_rem][0];
  const uint32_t qbits_dc = 16 + qp_per;
  const int64_t bias_dc = (1LL << qbits_dc) / 3;
  const int32_t v0 = kLevelScale[qp_rem][0];

  for (int strip_y = slice_start_y; strip_y < slice_end_y; strip_y += kIdrWaveMbs) {
    const int strip_rows = (strip_y + kIdrWaveMbs < slice_end_y)
                               ? kIdrWaveMbs
                               : (slice_end_y - strip_y);
    const int total_steps = mb_width + strip_rows - 1;

    for (int step = 0; step < total_steps; ++step) {
      const int mb_x = step - sub;
      if (sub < strip_rows && mb_x >= 0 && mb_x < mb_width) {
        const int mb_y = strip_y + sub;
        const bool has_top = (mb_y > slice_start_y);
        const bool has_left = (mb_x > 0);
        const int x0 = mb_x * 16;
        const int y0 = mb_y * 16;
        const int cx0 = mb_x * 8;
        const int cy0 = mb_y * 8;
        IntraMb* dst_mb = &out_mbs[mb_y * mb_width + mb_x];

#pragma unroll
        for (int c = 0; c < 16; ++c) {
          s_cur_y[sub][tid * 16 + c] = cur_y[(y0 + tid) * w + (x0 + c)];
        }

        const uint32_t top_sample =
            has_top ? static_cast<uint32_t>(rec_y[(y0 - 1) * w + (x0 + tid)]) : 0u;
        const uint32_t left_sample =
            has_left ? static_cast<uint32_t>(rec_y[(y0 + tid) * w + (x0 - 1)]) : 0u;
        const uint32_t top_sum = halfwarp_reduce_sum_u32(sub_mask, top_sample);
        const uint32_t left_sum =
            halfwarp_reduce_sum_u32(sub_mask, left_sample);

        uint8_t dc = 128u;
        if (has_top && has_left) {
          dc = static_cast<uint8_t>((top_sum + left_sum + 16u) >> 5);
        } else if (has_top) {
          dc = static_cast<uint8_t>((top_sum + 8u) >> 4);
        } else if (has_left) {
          dc = static_cast<uint8_t>((left_sum + 8u) >> 4);
        }

        uint32_t dc_rs = 0;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
          s_best_pred[sub][tid * 16 + c] = dc;
          const int d = static_cast<int>(s_cur_y[sub][tid * 16 + c]) -
                        static_cast<int>(dc);
          dc_rs += static_cast<uint32_t>(d < 0 ? -d : d);
        }
        uint32_t best_sad = halfwarp_reduce_sum_u32(sub_mask, dc_rs);
        uint8_t best_mode = 2u;

        if (has_top) {
          uint8_t top_px[16];
          uint32_t v_rs = 0;
#pragma unroll
          for (int c = 0; c < 16; ++c) {
            top_px[c] = rec_y[(y0 - 1) * w + (x0 + c)];
            const int d = static_cast<int>(s_cur_y[sub][tid * 16 + c]) -
                          static_cast<int>(top_px[c]);
            v_rs += static_cast<uint32_t>(d < 0 ? -d : d);
          }
          const uint32_t vsad = halfwarp_reduce_sum_u32(sub_mask, v_rs);
          if (vsad < best_sad) {
#pragma unroll
            for (int c = 0; c < 16; ++c) {
              s_best_pred[sub][tid * 16 + c] = top_px[c];
            }
            best_sad = vsad;
            best_mode = 0u;
          }
        }

        if (has_left) {
          const uint8_t lpx = static_cast<uint8_t>(left_sample);
          uint32_t h_rs = 0;
#pragma unroll
          for (int c = 0; c < 16; ++c) {
            const int d = static_cast<int>(s_cur_y[sub][tid * 16 + c]) -
                          static_cast<int>(lpx);
            h_rs += static_cast<uint32_t>(d < 0 ? -d : d);
          }
          const uint32_t hsad = halfwarp_reduce_sum_u32(sub_mask, h_rs);
          if (hsad < best_sad) {
#pragma unroll
            for (int c = 0; c < 16; ++c) {
              s_best_pred[sub][tid * 16 + c] = lpx;
            }
            best_sad = hsad;
            best_mode = 1u;
          }
        }
        __syncwarp(sub_mask);

        int16_t res[16];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            res[r * 4 + c] =
                static_cast<int16_t>(s_cur_y[sub][(by + r) * 16 + (bx + c)]) -
                static_cast<int16_t>(s_best_pred[sub][(by + r) * 16 + (bx + c)]);
          }
        }
        int32_t dct[16];
        forward_dct4x4_dev(res, dct);
        s_dc[sub][(by >> 2) * 4 + (bx >> 2)] = dct[0];

        int16_t luma_ac_q[16];
        bool ac_nz = false;
        bool ac_ovf = false;
        quantize_4x4_dev<1, true>(dct, qp, luma_ac_q, &ac_nz, &ac_ovf);
        __syncwarp(sub_mask);

        // Half-warp parallel 4x4 Luma Hadamard DC + Quant + Inverse Dequant.
        if (tid < 4) {
          const int b = tid * 4;
          const int32_t d0 = s_dc[sub][b], d1 = s_dc[sub][b + 1],
                        d2 = s_dc[sub][b + 2], d3 = s_dc[sub][b + 3];
          const int32_t a0 = d0 + d3, a3 = d0 - d3;
          const int32_t a1 = d1 + d2, a2 = d1 - d2;
          s_dc[sub][b] = a0 + a1;
          s_dc[sub][b + 1] = a3 + a2;
          s_dc[sub][b + 2] = a0 - a1;
          s_dc[sub][b + 3] = a3 - a2;
        }
        __syncwarp(sub_mask);
        if (tid < 4) {
          const int c = tid;
          const int32_t h0 = s_dc[sub][c], h1 = s_dc[sub][4 + c],
                        h2 = s_dc[sub][8 + c], h3 = s_dc[sub][12 + c];
          const int32_t a0 = h0 + h3, a3 = h0 - h3;
          const int32_t a1 = h1 + h2, a2 = h1 - h2;
          s_dc[sub][c] = (a0 + a1) >> 1;
          s_dc[sub][4 + c] = (a3 + a2) >> 1;
          s_dc[sub][8 + c] = (a0 - a1) >> 1;
          s_dc[sub][12 + c] = (a3 - a2) >> 1;
        }
        __syncwarp(sub_mask);

        const int dc_raster = kZigZag4x4[tid];
        const int32_t had_coeff = s_dc[sub][dc_raster];
        int16_t dc_sl = 0;
        bool dc_ovf = false;
        if (had_coeff != 0) {
          const int64_t mag = had_coeff < 0
                                  ? -static_cast<int64_t>(had_coeff)
                                  : static_cast<int64_t>(had_coeff);
          const int32_t lvl =
              static_cast<int32_t>((mag * mf0 + bias_dc) >> qbits_dc);
          if (lvl > kMaxCavlcAbsLevel) dc_ovf = true;
          const int32_t signed_lvl = had_coeff < 0 ? -lvl : lvl;
          dc_sl = static_cast<int16_t>(clamp_i32(signed_lvl, -32768, 32767));
        }
        __syncwarp(sub_mask);
        dst_mb->luma_dc_q_zz[tid] = dc_sl;
        s_dc[sub][dc_raster] = static_cast<int32_t>(dc_sl);
        __syncwarp(sub_mask);

        if (tid < 4) {
          const int b = tid * 4;
          const int32_t c0 = s_dc[sub][b], c1 = s_dc[sub][b + 1],
                        c2 = s_dc[sub][b + 2], c3 = s_dc[sub][b + 3];
          const int32_t e0 = c0 + c2, e1 = c0 - c2, e2 = c1 - c3, e3 = c1 + c3;
          s_dc[sub][b] = e0 + e3;
          s_dc[sub][b + 1] = e1 + e2;
          s_dc[sub][b + 2] = e1 - e2;
          s_dc[sub][b + 3] = e0 - e3;
        }
        __syncwarp(sub_mask);
        if (tid < 4) {
          const int c = tid;
          const int32_t i0 = s_dc[sub][c], i1 = s_dc[sub][4 + c],
                        i2 = s_dc[sub][8 + c], i3 = s_dc[sub][12 + c];
          const int32_t e0 = i0 + i2, e1 = i0 - i2, e2 = i1 - i3, e3 = i1 + i3;
          const int32_t f[4] = {e0 + e3, e1 + e2, e1 - e2, e0 - e3};
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int32_t scaled = f[r] * v0;
            s_dc[sub][r * 4 + c] =
                (qp >= 12) ? (scaled * (1 << (qp_per - 2)))
                           : ((scaled + (1 << (1 - qp_per))) >> (2 - qp_per));
          }
        }

        // Parallel 4-quadrant 8x8 Chroma DC prediction (§8.3.4.1).
        uint32_t packed_dc4 = 0x80808080u;
        if (tid < 2) {
          const uint8_t* rec_c_ro = (tid == 0) ? rec_u : rec_v;
          uint32_t t0 = 0, t1 = 0, l0 = 0, l1 = 0;
          if (has_top) {
#pragma unroll
            for (int i = 0; i < 4; ++i) t0 += rec_c_ro[(cy0 - 1) * cw + (cx0 + i)];
#pragma unroll
            for (int i = 4; i < 8; ++i) t1 += rec_c_ro[(cy0 - 1) * cw + (cx0 + i)];
          }
          if (has_left) {
#pragma unroll
            for (int i = 0; i < 4; ++i) l0 += rec_c_ro[(cy0 + i) * cw + (cx0 - 1)];
#pragma unroll
            for (int i = 4; i < 8; ++i) l1 += rec_c_ro[(cy0 + i) * cw + (cx0 - 1)];
          }
          uint32_t dc00 = 128u, dc01 = 128u, dc10 = 128u, dc11 = 128u;
          if (has_top && has_left) {
            dc00 = (t0 + l0 + 4u) >> 3;
            dc01 = (t1 + 2u) >> 2;
            dc10 = (l1 + 2u) >> 2;
            dc11 = (t1 + l1 + 4u) >> 3;
          } else if (has_top) {
            dc00 = dc10 = (t0 + 2u) >> 2;
            dc01 = dc11 = (t1 + 2u) >> 2;
          } else if (has_left) {
            dc00 = dc01 = (l0 + 2u) >> 2;
            dc10 = dc11 = (l1 + 2u) >> 2;
          }
          packed_dc4 = dc00 | (dc01 << 8) | (dc10 << 16) | (dc11 << 24);
        }
        const uint32_t pack_u = __shfl_sync(sub_mask, packed_dc4, 0, 16);
        const uint32_t pack_v = __shfl_sync(sub_mask, packed_dc4, 1, 16);
        {
          const int cr = tid & 7;
          const uint32_t p = (tid < 8) ? pack_u : pack_v;
          uint8_t* dst_pred = (tid < 8) ? s_pred_u[sub] : s_pred_v[sub];
          const uint8_t left_q =
              static_cast<uint8_t>((cr < 4) ? (p & 0xFFu) : ((p >> 16) & 0xFFu));
          const uint8_t right_q = static_cast<uint8_t>(
              (cr < 4) ? ((p >> 8) & 0xFFu) : ((p >> 24) & 0xFFu));
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            dst_pred[cr * 8 + c] = left_q;
            dst_pred[cr * 8 + 4 + c] = right_q;
          }
        }
        __syncwarp(sub_mask);

        const bool any_ac = (__any_sync(sub_mask, ac_nz) != 0);
        const bool any_luma_ovf = (__any_sync(sub_mask, ac_ovf || dc_ovf) != 0);
        uint32_t luma_blk_bits = 0u;
        if (!any_luma_ovf) {
          if (tid == 0) {
            luma_blk_bits +=
                cavlc_block_max_bits_dev<0, 16, false>(dst_mb->luma_dc_q_zz);
          }
          if (any_ac) {
            luma_blk_bits += cavlc_block_max_bits_dev<1, 16, false>(luma_ac_q);
          }
        }

        bool any_ovf = false;
        const uint8_t cbp_c = analyze_and_recon_chroma_8x8_halfwarp<true>(
            tid, sub_mask, cur_u, cur_v, s_pred_u[sub], s_pred_v[sub], rec_u,
            rec_v, cw, cx0, cy0, qp, dst_mb->chroma_dc_q, dst_mb->chroma_ac_q,
            any_luma_ovf, any_ac, luma_blk_bits, &any_ovf);

        if (tid == 0) {
          dst_mb->pred_mode = best_mode;
          dst_mb->cbp_luma = any_ac ? 15u : 0u;
          dst_mb->cbp_chroma = cbp_c;
          dst_mb->force_ipcm = any_ovf ? 1u : 0u;
        }

        if (any_ovf) {
          detail::write_ipcm_luma_and_payload_halfwarp(
              tid, s_cur_y[sub], cur_u, cur_v, rec_y,
              reinterpret_cast<uint8_t*>(dst_mb->luma_ac_q), w, cw, x0, y0, cx0,
              cy0);
        } else {
          if (any_ac) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              dst_mb->luma_ac_q[tid][i] = luma_ac_q[i];
            }
          }
          int32_t dq[16];
          const int32_t dc_val = s_dc[sub][(by >> 2) * 4 + (bx >> 2)];
          dequantize_4x4_dev<true>(luma_ac_q, qp, dc_val, dq);
          inverse_dct4x4_add_dev(dq, &s_best_pred[sub][by * 16 + bx], 16,
                                 &rec_y[(y0 + by) * w + (x0 + bx)], w);
        }
      }
      // Commit reconstructed `rec_y`, `rec_u`, `rec_v` across the entire block
      // before advancing to anti-diagonal `step + 1`.
      __syncthreads();
    }
  }
}

}  // namespace nano_h264
