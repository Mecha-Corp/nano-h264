// Device-side macroblock analysis structs, per-frame GPU metadata, narrow FFI
// frame result ABI, and shared host/device integer math helpers.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "nano_h264_tables.cuh"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 750)
#error "nano-h264 CUDA kernels require Turing sm_75 or newer (__CUDA_ARCH__ >= 750)"
#endif

namespace nano_h264 {

constexpr unsigned kFullWarpMask = 0xFFFFFFFFu;
constexpr int kHalfWarpLanes = 16;

struct InterMbHeader {
  int16_t mv_x_qpel;
  int16_t mv_y_qpel;
  uint8_t cbp_luma;
  uint8_t cbp_chroma;
  uint8_t force_ipcm;
  uint8_t _pad;
};
static_assert(sizeof(InterMbHeader) == 8,
              "InterMbHeader size mismatch");

struct InterMbCoeffs {
  int16_t luma_q[16][16];
  int16_t chroma_dc_q[2][4];
  int16_t chroma_ac_q[2][4][16];
};
static_assert(sizeof(InterMbCoeffs) == 784,
              "InterMbCoeffs size mismatch");
static_assert(sizeof(InterMbCoeffs::luma_q) >=
                  static_cast<size_t>(kIpcmMbBytes),
              "InterMbCoeffs::luma_q must hold raw I_PCM bytes");

struct IntraMb {
  uint8_t pred_mode;
  uint8_t cbp_luma;
  uint8_t cbp_chroma;
  uint8_t force_ipcm;
  int16_t luma_dc_q_zz[16];
  int16_t luma_ac_q[16][16];
  int16_t chroma_dc_q[2][4];
  int16_t chroma_ac_q[2][4][16];
};
static_assert(sizeof(IntraMb) == 820, "IntraMb size mismatch");
static_assert(sizeof(IntraMb::luma_ac_q) >=
                  static_cast<size_t>(kIpcmMbBytes),
              "IntraMb::luma_ac_q must hold raw I_PCM bytes");

/// Device/host control metadata written by preprocess/GMV + pack + compact
/// kernels on `ctx->stream` and read once by the host after synchronization.
struct CudaFrameMeta {
  int16_t gmv_x;
  int16_t gmv_y;
  uint32_t intra_mbs;
  uint32_t p_skip_mbs;
  uint32_t p_inter_mbs;
  uint32_t ipcm_mbs;
  uint32_t total_annex_b_bytes;
  uint32_t overflow_max_slice_bytes;
};
static_assert(sizeof(CudaFrameMeta) == 28,
              "CudaFrameMeta size mismatch");

/// Narrow C ABI result returned across the Rust <-> CUDA boundary for one
/// encoded frame. Layout is compile-time asserted in both `types.cuh` and
/// `src/cuda.rs`, and `sizeof(CudaFrameResult)` is verified on context
/// creation alongside `kTablesFingerprint`.
struct CudaFrameResult {
  const uint8_t* annex_b_ptr;
  const uint32_t* slice_lens_ptr;
  uint32_t annex_b_len;
  uint32_t num_slices;
  uint32_t intra_mbs;
  uint32_t p_skip_mbs;
  uint32_t p_inter_mbs;
  uint32_t ipcm_mbs;
  int16_t gmv_x;
  int16_t gmv_y;
  uint32_t _pad;
};
static_assert(sizeof(CudaFrameResult) == 2 * sizeof(void*) + 32,
              "CudaFrameResult FFI size mismatch");
static_assert(offsetof(CudaFrameResult, annex_b_len) == 2 * sizeof(void*),
              "CudaFrameResult annex_b_len offset mismatch");
static_assert(offsetof(CudaFrameResult, gmv_x) == 2 * sizeof(void*) + 24,
              "CudaFrameResult gmv_x offset mismatch");

__host__ __device__ __forceinline__ int clamp_i32(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ int div_euclid_4(int v) {
  int q = v / 4;
  int r = v % 4;
  return (r < 0) ? (q - 1) : q;
}

__device__ __forceinline__ int div_euclid_8(int v) {
  int q = v / 8;
  int r = v % 8;
  return (r < 0) ? (q - 1) : q;
}

__device__ __forceinline__ int rem_euclid_8(int v) {
  int r = v % 8;
  return (r < 0) ? (r + 8) : r;
}

__device__ __forceinline__ uint64_t saturating_mul_u64(uint64_t a, uint64_t b) {
  if (b != 0ULL && a > UINT64_MAX / b) return UINT64_MAX;
  return a * b;
}

__device__ __forceinline__ uint32_t abs_diff_u32(uint32_t a, uint32_t b) {
  return (a >= b) ? (a - b) : (b - a);
}

#if defined(__CUDACC__)
/// 4-step butterfly reduction summing `v` across all 16 lanes of `sub_mask`
/// (`0x0000FFFFu` or `0xFFFF0000u`). Leaves the sum on every lane in `sub_mask`.
__device__ __forceinline__ uint32_t halfwarp_reduce_sum_u32(unsigned sub_mask,
                                                            uint32_t v) {
  v += __shfl_xor_sync(sub_mask, v, 8, kHalfWarpLanes);
  v += __shfl_xor_sync(sub_mask, v, 4, kHalfWarpLanes);
  v += __shfl_xor_sync(sub_mask, v, 2, kHalfWarpLanes);
  v += __shfl_xor_sync(sub_mask, v, 1, kHalfWarpLanes);
  return v;
}

/// 5-step butterfly reduction summing `v` across all 32 lanes of a full warp.
__device__ __forceinline__ uint32_t warp_reduce_sum_u32(uint32_t v) {
  v += __shfl_xor_sync(kFullWarpMask, v, 16);
  v += __shfl_xor_sync(kFullWarpMask, v, 8);
  v += __shfl_xor_sync(kFullWarpMask, v, 4);
  v += __shfl_xor_sync(kFullWarpMask, v, 2);
  v += __shfl_xor_sync(kFullWarpMask, v, 1);
  return v;
}

/// 5-step butterfly reduction summing 64-bit `v` across all 32 lanes of a full warp.
__device__ __forceinline__ uint64_t warp_reduce_sum_u64(uint64_t v) {
  v += __shfl_xor_sync(kFullWarpMask, v, 16);
  v += __shfl_xor_sync(kFullWarpMask, v, 8);
  v += __shfl_xor_sync(kFullWarpMask, v, 4);
  v += __shfl_xor_sync(kFullWarpMask, v, 2);
  v += __shfl_xor_sync(kFullWarpMask, v, 1);
  return v;
}
#endif

}  // namespace nano_h264
