// GPU preprocessing and global motion estimation kernels matching
// `simd::{finalize_padded_and_project, estimate_global_mv_1d}` bit-for-bit:
//   1. `row_proj_and_thumb_kernel`: Y right/bottom border replication,
//      4-band horizontal row projections, 4x luma thumbnail, and per-frame
//      metadata zeroing.
//   2. `col_proj_and_uv_pad_kernel`: atomic-free 4-band vertical column
//      projections + U/V right/bottom border replication.
//   3. `estimate_gmv_kernel`: 1-block parallel banded 1D shift search
//      and 4x thumbnail candidate verification writing `(gmv_x, gmv_y)` directly
//      into device metadata with zero host round-trip.
#pragma once

#include "nano_h264_tables.cuh"
#include "types.cuh"

namespace nano_h264 {

constexpr int kRowProjThreads = 128;
constexpr int kColProjThreads = 32;
constexpr int kGmvThreads = 256;

static_assert(kRowProjThreads == 128 && (kRowProjThreads % 32) == 0,
              "kRowProjThreads must be 4 full warps");
static_assert(kColProjThreads == 32, "kColProjThreads must be 1 full warp");
static_assert((kGmvThreads % 32) == 0 && (kGmvThreads / 32) >= 5 &&
                  (kGmvThreads / 32) <= 32,
              "kGmvThreads must span 5..=32 full warps");

// Grid: `dim3(padded_h)`, Block: `dim3(kRowProjThreads)` (4 warps per luma row).
__global__ __launch_bounds__(kRowProjThreads) void row_proj_and_thumb_kernel(
    uint8_t* __restrict__ cur_y,
    uint32_t* __restrict__ row_proj,
    uint8_t* __restrict__ thumb_4x,
    CudaFrameMeta* __restrict__ frame_meta,
    int src_w,
    int src_h,
    int padded_w,
    int padded_h) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;  // 0..127

  // Reset per-frame output metadata in parallel on the very first thread of
  // the pipeline so subsequent pack/compact kernels need no `cudaMemsetAsync`.
  if (r == 0 && tid == 0) {
    frame_meta->gmv_x = 0;
    frame_meta->gmv_y = 0;
    frame_meta->intra_mbs = 0;
    frame_meta->p_skip_mbs = 0;
    frame_meta->p_inter_mbs = 0;
    frame_meta->ipcm_mbs = 0;
    frame_meta->total_annex_b_bytes = 0;
    frame_meta->overflow_max_slice_bytes = 0;
  }

  const int src_r = (r < src_h) ? r : (src_h - 1);
  const int src_row_off = src_r * padded_w;
  const int dst_row_off = r * padded_w;
  const int tw = padded_w / 4;
  const int raw_bw16 = (padded_w / 16) / kProjBands;
  const int band_w16 = (raw_bw16 > 1 ? raw_bw16 : 1) * 16;
  const bool emit_thumb = ((r & 3) == 0);
  const bool pad_row = (r >= src_h);

  uint32_t sum_vb[kProjBands] = {0, 0, 0, 0};

  for (int c = tid; c < padded_w; c += kRowProjThreads) {
    const int src_c = (c < src_w) ? c : (src_w - 1);
    const uint8_t px = cur_y[src_row_off + src_c];
    if (pad_row || c >= src_w) {
      cur_y[dst_row_off + c] = px;
    }
    int vb = c / band_w16;
    if (vb >= kProjBands) vb = kProjBands - 1;
    sum_vb[vb] += static_cast<uint32_t>(px);
    if (emit_thumb && ((c & 3) == 0)) {
      thumb_4x[(r >> 2) * tw + (c >> 2)] = px;
    }
  }

  __shared__ uint32_t s_warp_sums[kRowProjThreads / 32][kProjBands];
  const int lane = tid & 31;
  const int warp = tid >> 5;

  for (int vb = 0; vb < kProjBands; ++vb) {
    const uint32_t v = warp_reduce_sum_u32(sum_vb[vb]);
    if (lane == 0) {
      s_warp_sums[warp][vb] = v;
    }
  }
  __syncthreads();

  if (tid < kProjBands) {
    uint32_t total = s_warp_sums[0][tid] + s_warp_sums[1][tid] +
                     s_warp_sums[2][tid] + s_warp_sums[3][tid];
    row_proj[tid * padded_h + r] = total;
  }
}

// Grid: `dim3((padded_w + 31) / 32, kProjBands)`, Block: `dim3(kColProjThreads)`.
__global__ __launch_bounds__(kColProjThreads) void col_proj_and_uv_pad_kernel(
    const uint8_t* __restrict__ cur_y,
    uint8_t* __restrict__ cur_u,
    uint8_t* __restrict__ cur_v,
    uint32_t* __restrict__ col_proj,
    int src_w,
    int src_h,
    int padded_w,
    int padded_h) {
  const int c = blockIdx.x * kColProjThreads + threadIdx.x;
  const int hb = blockIdx.y;  // 0..3
  if (c >= padded_w) return;

  const int raw_bh = padded_h / kProjBands;
  const int band_h = raw_bh > 1 ? raw_bh : 1;
  const int r_start = hb * band_h;
  const int r_end = (hb == kProjBands - 1)
                        ? padded_h
                        : ((r_start + band_h < padded_h) ? (r_start + band_h)
                                                         : padded_h);
  const int src_c = (c < src_w) ? c : (src_w - 1);

  uint32_t sum = 0;
  for (int r = r_start; r < r_end; ++r) {
    const int src_r = (r < src_h) ? r : (src_h - 1);
    sum += static_cast<uint32_t>(cur_y[src_r * padded_w + src_c]);
  }
  col_proj[hb * padded_w + c] = sum;

  // Replicate right/bottom U & V macroblock borders without extra kernel launch.
  if (hb == 0 && (src_w < padded_w || src_h < padded_h)) {
    const int pcw = padded_w / 2;
    if (c < pcw) {
      const int pch = padded_h / 2;
      const int src_cw = src_w / 2;
      const int src_ch = src_h / 2;
      const int sc = (c < src_cw) ? c : (src_cw - 1);
      const int cr_begin = (c >= src_cw) ? 0 : src_ch;
      for (int cr = cr_begin; cr < pch; ++cr) {
        const int sr = (cr < src_ch) ? cr : (src_ch - 1);
        cur_u[cr * pcw + c] = cur_u[sr * pcw + sc];
        cur_v[cr * pcw + c] = cur_v[sr * pcw + sc];
      }
    }
  }
}

namespace detail {

constexpr int kGmvWarps = kGmvThreads / 32;

// Warp-cooperative (32 lanes, coalesced loads) 1D banded shift cost matching
// `simd::best_1d_shift_banded` bit-for-bit (`uint64_t` addition is associative).
__device__ __forceinline__ uint64_t eval_1d_shift_cost_warp(
    const uint32_t* __restrict__ cur,
    const uint32_t* __restrict__ prev,
    int n,
    int margin,
    int s,
    int lane) {
  const int start = (margin > -s) ? margin : -s;
  const int end = ((n - margin) < (n - s)) ? (n - margin) : (n - s);
  if (end <= start + 4) return UINT64_MAX;
  uint64_t lane_sad = 0;
  for (int band = 0; band < kProjBands; ++band) {
    const uint32_t* cb = cur + band * n;
    const uint32_t* pb = prev + band * n;
    for (int i = start + lane; i < end; i += 32) {
      lane_sad += static_cast<uint64_t>(abs_diff_u32(cb[i], pb[i + s]));
    }
  }
  const uint64_t sad = warp_reduce_sum_u64(lane_sad);
  const uint64_t len =
      static_cast<uint64_t>(end - start) * static_cast<uint64_t>(kProjBands);
  return (sad * 1024ULL) / len + ((s == 0) ? 0ULL : 64ULL);
}

// Block-cooperative (256 threads = 8 warps) parallel shift search matching
// `simd::best_1d_shift_banded` with identical ascending-`s` tie-breaking.
// All 8 warps cooperate on `zero_cost`, then each warp evaluates distinct shift
// candidates `s` with 32-lane coalesced loads across the 4 projection bands.
__device__ int16_t best_1d_shift_banded_block(
    const uint32_t* __restrict__ cur,
    const uint32_t* __restrict__ prev,
    int n,
    int center,
    int radius,
    uint64_t* s_warp_costs,
    int32_t* s_warp_shifts) {
  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;    // 0..7
  const int lane = tid & 31;    // 0..31
  if (n < 16) return 0;
  const int margin_raw = (radius > 16) ? radius : 16;
  const int margin = (margin_raw < (n / 4)) ? margin_raw : (n / 4);
  if (n <= 2 * margin + 4) return 0;

  // Compute `s = 0` baseline across all 256 threads (`end > start + 4` holds).
  const int z_start = margin;
  const int z_end = n - margin;
  uint64_t z_lane_sad = 0;
  for (int band = 0; band < kProjBands; ++band) {
    const uint32_t* cb = cur + band * n;
    const uint32_t* pb = prev + band * n;
    for (int i = z_start + tid; i < z_end; i += kGmvThreads) {
      z_lane_sad += static_cast<uint64_t>(abs_diff_u32(cb[i], pb[i]));
    }
  }
  const uint64_t z_warp_sad = warp_reduce_sum_u64(z_lane_sad);
  if (lane == 0) {
    s_warp_costs[warp] = z_warp_sad;
  }
  __syncthreads();

  uint64_t z_total_sad = (tid < kGmvWarps) ? s_warp_costs[tid] : 0ULL;
  if (warp == 0) {
    z_total_sad = warp_reduce_sum_u64(z_total_sad);
    if (lane == 0) {
      const uint64_t z_len = static_cast<uint64_t>(z_end - z_start) *
                             static_cast<uint64_t>(kProjBands);
      s_warp_costs[0] = (z_total_sad * 1024ULL) / z_len;
    }
  }
  __syncthreads();
  const uint64_t zero_cost = s_warp_costs[0];
  __syncthreads();

  const int lim = n / 3;
  int min_s = center - radius;
  if (min_s < -lim) min_s = -lim;
  int max_s = center + radius;
  if (max_s > lim) max_s = lim;

  uint64_t my_cost = zero_cost;
  int32_t my_shift = INT32_MAX;
  for (int s = min_s + warp; s <= max_s; s += kGmvWarps) {
    if (s == 0) continue;
    const uint64_t cost = eval_1d_shift_cost_warp(cur, prev, n, margin, s, lane);
    if (cost < my_cost) {
      my_cost = cost;
      my_shift = s;
    }
  }
  if (lane == 0) {
    s_warp_costs[warp] = my_cost;
    s_warp_shifts[warp] = my_shift;
  }
  __syncthreads();

  if (tid == 0) {
    uint64_t best_c = s_warp_costs[0];
    int32_t best_s = s_warp_shifts[0];
    for (int w_idx = 1; w_idx < kGmvWarps; ++w_idx) {
      const uint64_t oc = s_warp_costs[w_idx];
      const int32_t os = s_warp_shifts[w_idx];
      if (oc < best_c || (oc == best_c && os < best_s)) {
        best_c = oc;
        best_s = os;
      }
    }
    s_warp_costs[0] = best_c;
    s_warp_shifts[0] = best_s;
  }
  __syncthreads();

  const int32_t best_s = s_warp_shifts[0];
  const uint64_t best_c = s_warp_costs[0];
  __syncthreads();
  if (best_s != INT32_MAX && best_s != 0 &&
      saturating_mul_u64(best_c, 8ULL) < saturating_mul_u64(zero_cost, 7ULL)) {
    return static_cast<int16_t>(best_s);
  }
  return 0;
}

__device__ uint64_t eval_thumb_cost_warp(const uint8_t* __restrict__ cur_thumb,
                                         const uint8_t* __restrict__ ref_thumb,
                                         int tw,
                                         int th,
                                         int16_t dx,
                                         int16_t dy,
                                         int lane) {
  const int sx = div_euclid_4(static_cast<int>(dx) + 2);
  const int sy = div_euclid_4(static_cast<int>(dy) + 2);
  const int y_start = (2 > -sy) ? 2 : -sy;
  const int y_end_raw = ((th - 2) < (th - sy)) ? (th - 2) : (th - sy);
  const int y_end = (y_end_raw > 0) ? y_end_raw : 0;
  const int x_start = (2 > -sx) ? 2 : -sx;
  const int x_end_raw = ((tw - 2) < (tw - sx)) ? (tw - 2) : (tw - sx);
  const int x_end = (x_end_raw > 0) ? x_end_raw : 0;
  if (y_end <= y_start + 2 || x_end <= x_start + 2) {
    return UINT64_MAX;
  }
  const int step_y_raw = (y_end - y_start) / 16;
  const int step_x_raw = (x_end - x_start) / 16;
  const int step_y = step_y_raw > 1 ? step_y_raw : 1;
  const int step_x = step_x_raw > 1 ? step_x_raw : 1;
  const int nx = (x_end - x_start + step_x - 1) / step_x;
  const int ny = (y_end - y_start + step_y - 1) / step_y;
  const int total_samples = nx * ny;

  uint64_t lane_sad = 0;
  for (int idx = lane; idx < total_samples; idx += 32) {
    const int iy = idx / nx;
    const int ix = idx - iy * nx;
    const int r = y_start + iy * step_y;
    const int c = x_start + ix * step_x;
    const int diff = static_cast<int>(cur_thumb[r * tw + c]) -
                     static_cast<int>(ref_thumb[(r + sy) * tw + (c + sx)]);
    lane_sad += static_cast<uint64_t>(diff < 0 ? -diff : diff);
  }
  const uint64_t sad = warp_reduce_sum_u64(lane_sad);
  const uint64_t denom =
      total_samples > 1 ? static_cast<uint64_t>(total_samples) : 1ULL;
  return (sad * 1024ULL) / denom + ((dx == 0 && dy == 0) ? 0ULL : 64ULL);
}

}  // namespace detail

// Single-block (256 threads = 8 warps) global MV estimation for Inter frames.
// Writes `(gmv_x, gmv_y)` directly into `frame_meta`.
__global__ __launch_bounds__(kGmvThreads) void estimate_gmv_kernel(
    const uint32_t* __restrict__ cur_rows,
    const uint32_t* __restrict__ cur_cols,
    const uint32_t* __restrict__ ref_rows,
    const uint32_t* __restrict__ ref_cols,
    const uint8_t* __restrict__ cur_thumb,
    const uint8_t* __restrict__ ref_thumb,
    CudaFrameMeta* __restrict__ frame_meta,
    int padded_w,
    int padded_h,
    int16_t search_range,
    int has_prior,
    int16_t prior_x,
    int16_t prior_y) {
  __shared__ uint64_t s_warp_costs[detail::kGmvWarps];
  __shared__ int32_t s_warp_shifts[detail::kGmvWarps];

  const int center_x = clamp_i32(has_prior ? static_cast<int>(prior_x) : 0,
                                 kMinMvXPx, kMaxMvXPx);
  const int center_y = clamp_i32(has_prior ? static_cast<int>(prior_y) : 0,
                                 kMinMvYPx, kMaxMvYPx);

  const int16_t dx_1d = static_cast<int16_t>(clamp_i32(
      detail::best_1d_shift_banded_block(cur_cols, ref_cols, padded_w, center_x,
                                         static_cast<int>(search_range),
                                         s_warp_costs, s_warp_shifts),
      kMinMvXPx, kMaxMvXPx));
  const int16_t dy_1d = static_cast<int16_t>(clamp_i32(
      detail::best_1d_shift_banded_block(cur_rows, ref_rows, padded_h, center_y,
                                         static_cast<int>(search_range),
                                         s_warp_costs, s_warp_shifts),
      kMinMvYPx, kMaxMvYPx));

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tw = padded_w / 4;
  const int th = padded_h / 4;
  if (tw < 8 || th < 8) {
    if (tid == 0) {
      frame_meta->gmv_x = dx_1d;
      frame_meta->gmv_y = dy_1d;
    }
    return;
  }

  auto select_gmv_cand = [&](int idx, int16_t* out_dx, int16_t* out_dy) {
    switch (idx) {
      case 0:
        *out_dx = 0;
        *out_dy = 0;
        break;
      case 1:
        *out_dx = dx_1d;
        *out_dy = dy_1d;
        break;
      case 2:
        *out_dx = dx_1d;
        *out_dy = static_cast<int16_t>(center_y);
        break;
      case 3:
        *out_dx = static_cast<int16_t>(center_x);
        *out_dy = dy_1d;
        break;
      default:
        *out_dx = static_cast<int16_t>(center_x);
        *out_dy = static_cast<int16_t>(center_y);
        break;
    }
  };

  __shared__ uint64_t s_thumb_costs[5];
  if (warp < 5) {
    int16_t cdx = 0, cdy = 0;
    select_gmv_cand(warp, &cdx, &cdy);
    const uint64_t cost = detail::eval_thumb_cost_warp(
        cur_thumb, ref_thumb, tw, th, cdx, cdy, lane);
    if (lane == 0) {
      s_thumb_costs[warp] = cost;
    }
  }
  __syncthreads();

  if (tid == 0) {
    const uint64_t zero_cost = s_thumb_costs[0];
    uint64_t best_cost = zero_cost;
    int16_t best_x = 0;
    int16_t best_y = 0;
    for (int i = 0; i < 5; ++i) {
      if (s_thumb_costs[i] < best_cost) {
        best_cost = s_thumb_costs[i];
        select_gmv_cand(i, &best_x, &best_y);
      }
    }
    if ((best_x != 0 || best_y != 0) &&
        saturating_mul_u64(best_cost, 10ULL) <
            saturating_mul_u64(zero_cost, 9ULL)) {
      frame_meta->gmv_x = best_x;
      frame_meta->gmv_y = best_y;
    } else {
      frame_meta->gmv_x = 0;
      frame_meta->gmv_y = 0;
    }
  }
}

}  // namespace nano_h264
