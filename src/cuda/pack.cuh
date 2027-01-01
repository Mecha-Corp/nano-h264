// GPU warp-cooperative per-slice ITU-T H.264 Constrained Baseline CAVLC,
// one-pass streaming Annex-B emulation prevention (§7.3.1, §7.4.1), and slice
// compaction kernels.
//
// Each slice runs on one full 32-lane warp (`grid = num_slices, block = 32`).
// Because ITU-T H.264 §9.2 CAVLC only consults neighbor `nC` to select the
// leading `coeff_token` table — while `TotalCoeff`, `TrailingOnes` sign flags,
// `level_prefix`/`level_suffix` (§9.2.2), `total_zeros`, and `run_before`
// (§9.2.3) are strictly independent of `nC` — all up-to-27 residual blocks of a
// coded macroblock reverse-scan and bit-pack their post-`coeff_token` bitstream
// simultaneously across warp lanes `0..26` in `__shared__` SRAM (`0 bytes`
// local-memory stack frame) before lane 0 emits `coeff_token(nC)` and appends
// the pre-packed 32-bit chunks into `DeviceAnnexBWriter`.
//
// Writes are strictly bounds-checked against `slice_slot_bytes`; any rare
// overflow records the exact required slot capacity in
// `frame_meta->overflow_max_slice_bytes` with zero out-of-bounds writes so the
// host can grow and re-pack directly from device `d_mb_scratch`.
#pragma once

#include "nano_h264_tables.cuh"
#include "types.cuh"

namespace nano_h264 {

constexpr int kPackWarpThreads = 32;
constexpr int kCompactThreads = 64;

namespace detail {

constexpr int kMaxIdrCavlcBlocks = 27;    // 1 Luma DC + 16 Luma AC + 2 Chroma DC + 8 Chroma AC
constexpr int kMaxInterCavlcBlocks = 26;  // 16 Luma 4x4 + 2 Chroma DC + 8 Chroma AC
constexpr int kLevelsBankPad = 18;
constexpr int kRunsBankPad = 20;

static_assert(kPackWarpThreads == 32, "pack kernels execute 1 full warp per slice");
static_assert(kMaxIdrCavlcBlocks <= kPackWarpThreads &&
                  kMaxInterCavlcBlocks <= kPackWarpThreads,
              "CAVLC blocks per macroblock must fit in one 32-lane warp");
static_assert(((kLevelsBankPad * sizeof(int16_t)) % 4 == 0) &&
                  (((kLevelsBankPad * sizeof(int16_t)) / 4) % 2 == 1),
              "s_levels row stride must span an odd number of 32-bit SRAM banks");
static_assert(((kRunsBankPad * sizeof(uint8_t)) % 4 == 0) &&
                  (((kRunsBankPad * sizeof(uint8_t)) / 4) % 2 == 1),
              "s_runs row stride must span an odd number of 32-bit SRAM banks");

struct TopNzRow {
  uint8_t luma[4];       // bottom 4x4 row of top MB (`luma[3][0..4]`)
  uint8_t chroma[2][2];  // bottom 4x4 row of top MB (`chroma[ic][1][0..2]`)
};
static_assert(sizeof(TopNzRow) == 8, "TopNzRow size mismatch");

struct LeftNzCol {
  uint8_t luma[4];       // right 4x4 col of left MB (`luma[0..4][3]`)
  uint8_t chroma[2][2];  // right 4x4 col of left MB (`chroma[ic][0..2][1]`)
};

struct MbMotionInfoDev {
  int16_t mv_x;
  int16_t mv_y;
  uint8_t is_inter;
  uint8_t _pad[3];
};
static_assert(sizeof(MbMotionInfoDev) == 8, "MbMotionInfoDev size mismatch");

/// Pre-packed post-`coeff_token` CAVLC bit payload for one residual block
/// (max possible CAVLC suffix for 16 coefficients at `|level| <= 2040` is
/// `<= 505` bits < `16 * 32 = 512` bits).
struct PrepackedCavlcBlock {
  uint32_t words[16];
  uint32_t tail_word;
  uint8_t num_full_words;
  uint8_t tail_bits;
  uint8_t total_coeff;
  uint8_t trailing_ones;
};

struct LocalBitPacker {
  uint64_t acc = 0ULL;
  uint32_t bits_in_acc = 0u;
  uint32_t num_full_words = 0u;

  __device__ __forceinline__ void push(uint32_t* dst_words,
                                       uint32_t val,
                                       uint32_t n) {
    if (n == 0u) return;
    const uint64_t mask = (n == 32u) ? 0xFFFFFFFFULL : ((1ULL << n) - 1ULL);
    acc = (acc << n) | (static_cast<uint64_t>(val) & mask);
    bits_in_acc += n;
    if (bits_in_acc >= 32u) {
      bits_in_acc -= 32u;
      dst_words[num_full_words++] = static_cast<uint32_t>(acc >> bits_in_acc);
    }
  }
};

__device__ __forceinline__ int16_t median3_i16(int16_t a, int16_t b, int16_t c) {
  int16_t hi = (a > b) ? a : b;
  int16_t lo = (a < b) ? a : b;
  int16_t mid = (lo > c) ? lo : c;
  return (hi < mid) ? hi : mid;
}

__device__ __forceinline__ int select_coeff_token_table_dev(int nc) {
  if (nc < 0) return 4;
  if (nc < 2) return 0;
  if (nc < 4) return 1;
  if (nc < 8) return 2;
  return 3;
}

__device__ __forceinline__ int predict_nc_dev(int n_a, int n_b) {
  if (n_a >= 0 && n_b >= 0) return (n_a + n_b + 1) >> 1;
  if (n_a >= 0) return n_a;
  if (n_b >= 0) return n_b;
  return 0;
}

/// One-pass MSB-first RBSP bit accumulator + streaming `0x000003` Annex-B
/// emulation prevention writer with strict capacity bounds checking.
struct DeviceAnnexBWriter {
  uint8_t* buf;
  uint32_t cap;
  uint32_t pos;
  uint64_t acc;
  uint32_t bits_in_acc;
  uint32_t zero_run;

  __device__ __forceinline__ void init(uint8_t* dst, uint32_t capacity) {
    buf = dst;
    cap = capacity;
    pos = 0;
    acc = 0;
    bits_in_acc = 0;
    zero_run = 0;
  }

  __device__ __forceinline__ void emit_raw_byte(uint8_t b) {
    if (pos < cap) {
      buf[pos] = b;
    }
    pos += 1u;
  }

  __device__ __forceinline__ void emit_rbsp_byte(uint8_t b) {
    if (zero_run == 2u && b <= 0x03u) {
      emit_raw_byte(0x03u);
      zero_run = 0u;
    }
    emit_raw_byte(b);
    zero_run = (b == 0x00u) ? (zero_run + 1u) : 0u;
  }

  __device__ __forceinline__ void start_slice_nal(uint8_t nal_ref_idc,
                                                  uint8_t nal_unit_type) {
    emit_raw_byte(0x00u);
    emit_raw_byte(0x00u);
    emit_raw_byte(0x00u);
    emit_raw_byte(0x01u);
    emit_raw_byte(
        static_cast<uint8_t>((nal_ref_idc << 5) | (nal_unit_type & 0x1Fu)));
    acc = 0ULL;
    bits_in_acc = 0u;
    zero_run = 0u;
  }

  __device__ __forceinline__ void write_bits(uint32_t val, uint32_t n) {
    if (n == 0u) return;
    const uint64_t mask = (n == 32u) ? 0xFFFFFFFFULL : ((1ULL << n) - 1ULL);
    acc = (acc << n) | (static_cast<uint64_t>(val) & mask);
    bits_in_acc += n;
    while (bits_in_acc >= 8u) {
      bits_in_acc -= 8u;
      emit_rbsp_byte(static_cast<uint8_t>(acc >> bits_in_acc));
    }
  }

  __device__ __forceinline__ void write_bit(uint32_t b) {
    write_bits(b & 1u, 1u);
  }

  __device__ __forceinline__ void align_zero() {
    const uint32_t rem = bits_in_acc & 7u;
    if (rem != 0u) {
      write_bits(0u, 8u - rem);
    }
  }

  __device__ __forceinline__ void write_aligned_bytes(const uint8_t* raw,
                                                      int len) {
    align_zero();
    for (int i = 0; i < len; ++i) {
      emit_rbsp_byte(raw[i]);
    }
  }

  __device__ __forceinline__ void write_ue(uint32_t val) {
    const uint64_t code_num = static_cast<uint64_t>(val) + 1ULL;
    const uint32_t leading_zeros =
        63u - static_cast<uint32_t>(__clzll(static_cast<long long>(code_num)));
    const uint32_t total_bits = 2u * leading_zeros + 1u;
    if (total_bits <= 32u) {
      write_bits(static_cast<uint32_t>(code_num), total_bits);
    } else {
      write_bits(0u, leading_zeros);
      write_bit(1u);
      write_bits(static_cast<uint32_t>(code_num), leading_zeros);
    }
  }

  __device__ __forceinline__ void write_se(int32_t val) {
    const uint32_t code_num =
        (val <= 0) ? ((0u - static_cast<uint32_t>(val)) * 2u)
                   : (static_cast<uint32_t>(val) * 2u - 1u);
    write_ue(code_num);
  }

  __device__ __forceinline__ void write_me_inter(uint8_t cbp) {
    write_ue(static_cast<uint32_t>(kInterCbpToCodeNum[cbp]));
  }

  __device__ __forceinline__ void finish_rbsp() {
    write_bit(1u);
    align_zero();
  }
};

__device__ void write_slice_header_dev(DeviceAnnexBWriter& bw,
                                       uint32_t first_mb_in_slice,
                                       bool is_idr,
                                       uint8_t frame_num_mod16,
                                       uint16_t idr_pic_id,
                                       uint8_t qp) {
  bw.write_ue(first_mb_in_slice);
  bw.write_ue(is_idr ? 2u : 0u);  // slice_type: 2 = I, 0 = P
  bw.write_ue(0u);                // pic_parameter_set_id = 0
  bw.write_bits(static_cast<uint32_t>(frame_num_mod16 & 0x0Fu), 4u);
  if (is_idr) {
    bw.write_ue(static_cast<uint32_t>(idr_pic_id));
    bw.write_bit(0u);  // no_output_of_prior_pics_flag = 0
    bw.write_bit(0u);  // long_term_reference_flag = 0
  } else {
    bw.write_bit(0u);  // num_ref_idx_active_override_flag = 0
    bw.write_bit(0u);  // ref_pic_list_modification_flag_l0 = 0
    bw.write_bit(0u);  // adaptive_ref_pic_marking_mode_flag = 0
  }
  bw.write_se(static_cast<int32_t>(qp) - 26);  // slice_qp_delta
  bw.write_ue(1u);                             // disable_deblocking_filter_idc = 1
}

/// Reverse-scan one residual block (`max_num_coeff` in `{4, 15, 16}`) and
/// pre-pack its `nC`-independent CAVLC bit suffix (`TrailingOnes` signs,
/// §9.2.2 levels, §9.2.3 `total_zeros`, and `run_before`) using `__shared__`
/// scratch arrays (`levels`, `runs`) so zero local-memory spills occur.
__device__ void prepack_residual_block_cavlc_dev(
    const int16_t* coeffs,
    int max_num_coeff,
    PrepackedCavlcBlock& out_blk,
    int16_t* levels,
    uint8_t* runs) {
  int total_coeff = 0;
  int total_zeros = 0;
  int trailing_ones = 0;

  bool seen_nonzero = false;
  uint8_t current_run = 0;
  bool still_trailing = true;
  for (int i = max_num_coeff - 1; i >= 0; --i) {
    const int16_t c = coeffs[i];
    if (c == 0) {
      if (seen_nonzero) {
        current_run += 1u;
        total_zeros += 1;
      }
    } else {
      if (seen_nonzero) {
        runs[total_coeff - 1] = current_run;
        current_run = 0u;
      }
      seen_nonzero = true;
      levels[total_coeff] = c;
      total_coeff += 1;
      if (still_trailing && (c == 1 || c == -1) && trailing_ones < 3) {
        trailing_ones += 1;
      } else {
        still_trailing = false;
      }
    }
  }
  if (seen_nonzero) {
    runs[total_coeff - 1] = current_run;
  }

  out_blk.total_coeff = static_cast<uint8_t>(total_coeff);
  out_blk.trailing_ones = static_cast<uint8_t>(trailing_ones);
  if (total_coeff == 0) {
    out_blk.num_full_words = 0u;
    out_blk.tail_bits = 0u;
    out_blk.tail_word = 0u;
    return;
  }

  LocalBitPacker packer;
  uint32_t* dst_words = out_blk.words;

  // 1. trailing_ones_sign_flag (0 = +1, 1 = -1).
  for (int i = 0; i < trailing_ones; ++i) {
    packer.push(dst_words, levels[i] < 0 ? 1u : 0u, 1u);
  }

  // 2. Remaining non-zero levels (§9.2.2).
  uint32_t suffix_length = (total_coeff > 10 && trailing_ones < 3) ? 1u : 0u;
  for (int idx = 0; idx < total_coeff - trailing_ones; ++idx) {
    const int16_t raw_level = levels[trailing_ones + idx];
    const uint32_t abs_level = static_cast<uint32_t>(
        raw_level < 0 ? -static_cast<int32_t>(raw_level)
                      : static_cast<int32_t>(raw_level));
    const uint32_t adj_abs =
        (idx == 0 && trailing_ones < 3) ? (abs_level - 1u) : abs_level;
    const uint32_t level_code = (raw_level > 0)
                                    ? ((adj_abs - 1u) << 1)
                                    : (((adj_abs - 1u) << 1) + 1u);

    if (suffix_length == 0u) {
      if (level_code < 14u) {
        packer.push(dst_words, 1u, level_code + 1u);
      } else if (level_code < 30u) {
        packer.push(dst_words, 1u, 15u);
        packer.push(dst_words, level_code - 14u, 4u);
      } else {
        packer.push(dst_words, 1u, 16u);
        packer.push(dst_words, level_code - 30u, 12u);
      }
    } else {
      const uint32_t prefix = level_code >> suffix_length;
      const uint32_t suffix_mask = (1u << suffix_length) - 1u;
      if (prefix < 15u) {
        packer.push(dst_words, 1u, prefix + 1u);
        packer.push(dst_words, level_code & suffix_mask, suffix_length);
      } else {
        const uint32_t escape_val = level_code - (15u << suffix_length);
        packer.push(dst_words, 1u, 16u);
        packer.push(dst_words, escape_val, 12u);
      }
    }

    if (suffix_length == 0u) {
      suffix_length = 1u;
    }
    const uint32_t threshold = 3u << (suffix_length - 1u);
    if (abs_level > threshold && suffix_length < 6u) {
      suffix_length += 1u;
    }
  }

  // 3. total_zeros (§9.2.3).
  if (total_coeff < max_num_coeff) {
    const Vlc tz = (max_num_coeff == 4)
                             ? kTotalZerosChromaDc[total_coeff][total_zeros]
                             : kTotalZeros4x4[total_coeff][total_zeros];
    packer.push(dst_words, static_cast<uint32_t>(tz.code),
                static_cast<uint32_t>(tz.len));
  }

  // 4. run_before (§9.2.3).
  int zeros_left = total_zeros;
  for (int i = 0; i < total_coeff - 1; ++i) {
    if (zeros_left == 0) break;
    const int table_row = zeros_left < 7 ? zeros_left : 7;
    const int run = static_cast<int>(runs[i]);
    if (table_row < 7 || run <= 14) {
      const Vlc rb = kRunBefore[table_row][run];
      packer.push(dst_words, static_cast<uint32_t>(rb.code),
                  static_cast<uint32_t>(rb.len));
    } else {
      packer.push(dst_words, 0u, 11u);
    }
    zeros_left -= run;
  }

  out_blk.num_full_words = static_cast<uint8_t>(packer.num_full_words);
  out_blk.tail_bits = static_cast<uint8_t>(packer.bits_in_acc);
  out_blk.tail_word =
      (packer.bits_in_acc == 0u)
          ? 0u
          : static_cast<uint32_t>(packer.acc &
                                  ((1ULL << packer.bits_in_acc) - 1ULL));
}

__device__ __forceinline__ uint8_t emit_prepacked_cavlc_block_dev(
    DeviceAnnexBWriter& bw,
    const PrepackedCavlcBlock& blk,
    int nc) {
  const int table_idx = select_coeff_token_table_dev(nc);
  const Vlc ct =
      kCoeffTokenVlc[table_idx][blk.total_coeff][blk.trailing_ones];
  bw.write_bits(static_cast<uint32_t>(ct.code), static_cast<uint32_t>(ct.len));
  const uint32_t nw = blk.num_full_words;
  for (uint32_t w = 0; w < nw; ++w) {
    bw.write_bits(blk.words[w], 32u);
  }
  if (blk.tail_bits > 0u) {
    bw.write_bits(blk.tail_word, blk.tail_bits);
  }
  return blk.total_coeff;
}

__device__ __forceinline__ void zero_left_nz(LeftNzCol& left_nz) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    left_nz.luma[i] = 0u;
  }
#pragma unroll
  for (int ic = 0; ic < 2; ++ic) {
    left_nz.chroma[ic][0] = 0u;
    left_nz.chroma[ic][1] = 0u;
  }
}

__device__ __forceinline__ void zero_luma_nz(uint8_t cur_luma_nz[4][4]) {
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      cur_luma_nz[r][c] = 0u;
    }
  }
}

__device__ __forceinline__ void set_nz_all(LeftNzCol& left_nz,
                                           TopNzRow& top_nz,
                                           uint8_t val) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    left_nz.luma[i] = val;
    top_nz.luma[i] = val;
  }
#pragma unroll
  for (int ic = 0; ic < 2; ++ic) {
    left_nz.chroma[ic][0] = val;
    left_nz.chroma[ic][1] = val;
    top_nz.chroma[ic][0] = val;
    top_nz.chroma[ic][1] = val;
  }
}

__device__ __forceinline__ void predict_mvp_and_skip_dev(
    int mb_x,
    int mb_y,
    int mb_width,
    int slice_start_y,
    MbMotionInfoDev left_mv,
    const MbMotionInfoDev* top_row,
    MbMotionInfoDev top_left_mv,
    int16_t* out_mvp_x,
    int16_t* out_mvp_y,
    int16_t* out_skip_x,
    int16_t* out_skip_y) {
  const bool avail_a = (mb_x > 0);
  const bool avail_b = (mb_y > slice_start_y);
  const bool avail_c_raw = avail_b && (mb_x + 1 < mb_width);
  const bool avail_d = avail_b && avail_a;

  const MbMotionInfoDev zero_info = {0, 0, 0, {0, 0, 0}};
  const MbMotionInfoDev info_a = avail_a ? left_mv : zero_info;
  const MbMotionInfoDev info_b = avail_b ? top_row[mb_x] : zero_info;

  bool avail_c = false;
  MbMotionInfoDev info_c = zero_info;
  if (avail_c_raw) {
    avail_c = true;
    info_c = top_row[mb_x + 1];
  } else if (avail_d) {
    avail_c = true;
    info_c = top_left_mv;
  }

  const bool inter_a = avail_a && (info_a.is_inter != 0);
  const bool inter_b = avail_b && (info_b.is_inter != 0);
  const bool inter_c = avail_c && (info_c.is_inter != 0);

  const int16_t mv_ax = inter_a ? info_a.mv_x : 0;
  const int16_t mv_ay = inter_a ? info_a.mv_y : 0;
  const int16_t mv_bx = inter_b ? info_b.mv_x : 0;
  const int16_t mv_by = inter_b ? info_b.mv_y : 0;
  const int16_t mv_cx = inter_c ? info_c.mv_x : 0;
  const int16_t mv_cy = inter_c ? info_c.mv_y : 0;

  const int inter_count =
      (inter_a ? 1 : 0) + (inter_b ? 1 : 0) + (inter_c ? 1 : 0);

  int16_t mvp_x, mvp_y;
  if (!avail_b && !avail_c && avail_a) {
    mvp_x = mv_ax;
    mvp_y = mv_ay;
  } else if (inter_count == 1) {
    if (inter_a) {
      mvp_x = mv_ax;
      mvp_y = mv_ay;
    } else if (inter_b) {
      mvp_x = mv_bx;
      mvp_y = mv_by;
    } else {
      mvp_x = mv_cx;
      mvp_y = mv_cy;
    }
  } else {
    mvp_x = median3_i16(mv_ax, mv_bx, mv_cx);
    mvp_y = median3_i16(mv_ay, mv_by, mv_cy);
  }

  const bool zero_a =
      !avail_a || (info_a.is_inter != 0 && info_a.mv_x == 0 && info_a.mv_y == 0);
  const bool zero_b =
      !avail_b || (info_b.is_inter != 0 && info_b.mv_x == 0 && info_b.mv_y == 0);

  *out_mvp_x = mvp_x;
  *out_mvp_y = mvp_y;
  *out_skip_x = (zero_a || zero_b) ? 0 : mvp_x;
  *out_skip_y = (zero_a || zero_b) ? 0 : mvp_y;
}

__device__ __forceinline__ void emit_prepacked_luma_4x4_dev(
    DeviceAnnexBWriter& bw,
    int blk,
    const PrepackedCavlcBlock& prepacked,
    bool has_left,
    bool has_top,
    uint8_t cur_luma_nz[4][4],
    const LeftNzCol& left_nz,
    const TopNzRow& top_nz_here) {
  const int bx4 = kLumaBlkX[blk] >> 2;
  const int by4 = kLumaBlkY[blk] >> 2;
  const int n_a =
      (bx4 > 0) ? static_cast<int>(cur_luma_nz[by4][bx4 - 1])
                : (has_left ? static_cast<int>(left_nz.luma[by4]) : -1);
  const int n_b =
      (by4 > 0) ? static_cast<int>(cur_luma_nz[by4 - 1][bx4])
                : (has_top ? static_cast<int>(top_nz_here.luma[bx4]) : -1);
  cur_luma_nz[by4][bx4] =
      emit_prepacked_cavlc_block_dev(bw, prepacked, predict_nc_dev(n_a, n_b));
}

__device__ void emit_prepacked_chroma_and_commit_nz_dev(
    DeviceAnnexBWriter& bw,
    uint8_t cbp_chroma,
    const PrepackedCavlcBlock* dc_blks,
    const PrepackedCavlcBlock* ac_blks,
    bool has_left,
    bool has_top,
    const uint8_t cur_luma_nz[4][4],
    uint8_t cur_chroma_nz[2][2][2],
    LeftNzCol& left_nz,
    TopNzRow& top_nz_here) {
#pragma unroll
  for (int ic = 0; ic < 2; ++ic) {
    cur_chroma_nz[ic][0][0] = 0u;
    cur_chroma_nz[ic][0][1] = 0u;
    cur_chroma_nz[ic][1][0] = 0u;
    cur_chroma_nz[ic][1][1] = 0u;
  }
  if (cbp_chroma > 0u) {
    for (int ic = 0; ic < 2; ++ic) {
      (void)emit_prepacked_cavlc_block_dev(bw, dc_blks[ic], -1);
    }
  }
  if (cbp_chroma == 2u) {
    for (int ic = 0; ic < 2; ++ic) {
      for (int blk4 = 0; blk4 < 4; ++blk4) {
        const int cx4 = blk4 & 1;
        const int cy4 = blk4 >> 1;
        const int n_a =
            (cx4 > 0)
                ? static_cast<int>(cur_chroma_nz[ic][cy4][0])
                : (has_left ? static_cast<int>(left_nz.chroma[ic][cy4]) : -1);
        const int n_b =
            (cy4 > 0)
                ? static_cast<int>(cur_chroma_nz[ic][0][cx4])
                : (has_top ? static_cast<int>(top_nz_here.chroma[ic][cx4]) : -1);
        cur_chroma_nz[ic][cy4][cx4] = emit_prepacked_cavlc_block_dev(
            bw, ac_blks[ic * 4 + blk4], predict_nc_dev(n_a, n_b));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) left_nz.luma[r] = cur_luma_nz[r][3];
#pragma unroll
  for (int c = 0; c < 4; ++c) top_nz_here.luma[c] = cur_luma_nz[3][c];
#pragma unroll
  for (int ic = 0; ic < 2; ++ic) {
    left_nz.chroma[ic][0] = cur_chroma_nz[ic][0][1];
    left_nz.chroma[ic][1] = cur_chroma_nz[ic][1][1];
    top_nz_here.chroma[ic][0] = cur_chroma_nz[ic][1][0];
    top_nz_here.chroma[ic][1] = cur_chroma_nz[ic][1][1];
  }
}

}  // namespace detail

// Warp-cooperative slice-parallel IDR CAVLC + Annex-B bit-packing kernel.
// Grid: `dim3(num_slices)`, Block: `dim3(32)` (`1` full warp per slice).
__global__ __launch_bounds__(kPackWarpThreads) void pack_idr_slices_kernel(
    const IntraMb* __restrict__ mbs,
    uint8_t* __restrict__ slice_slots,
    uint32_t* __restrict__ slice_lens,
    CudaFrameMeta* __restrict__ frame_meta,
    uint32_t slice_slot_bytes,
    int mb_width,
    int mb_height,
    int slice_rows,
    uint8_t frame_num_mod16,
    uint16_t idr_pic_id,
    uint8_t qp) {
  const int slice_idx = static_cast<int>(blockIdx.x);
  const int slice_start_y = slice_idx * slice_rows;
  if (slice_start_y >= mb_height) return;
  const int slice_end_y = (slice_start_y + slice_rows < mb_height)
                              ? (slice_start_y + slice_rows)
                              : mb_height;
  const int lane = static_cast<int>(threadIdx.x);  // 0..31

  __shared__ detail::TopNzRow s_top_nz[kMaxMbWidth];
  __shared__ detail::LeftNzCol s_left_nz;
  __shared__ uint8_t s_cur_luma_nz[4][4];
  __shared__ uint8_t s_cur_chroma_nz[2][2][2];
  __shared__ detail::PrepackedCavlcBlock s_cavlc[detail::kMaxIdrCavlcBlocks];
  // Pad inner dimensions to odd 32-bit bank strides (9 and 5 banks) for
  // bank-conflict-free parallel CAVLC reverse-scans across lanes 0..26.
  __shared__ int16_t s_levels[detail::kMaxIdrCavlcBlocks][detail::kLevelsBankPad];
  __shared__ uint8_t s_runs[detail::kMaxIdrCavlcBlocks][detail::kRunsBankPad];

  for (int x = lane; x < mb_width; x += kPackWarpThreads) {
    s_top_nz[x] = detail::TopNzRow{{0, 0, 0, 0}, {{0, 0}, {0, 0}}};
  }

  detail::DeviceAnnexBWriter bw;
  if (lane == 0) {
    bw.init(slice_slots + static_cast<size_t>(slice_idx) *
                              static_cast<size_t>(slice_slot_bytes),
            slice_slot_bytes);
    bw.start_slice_nal(3u, 5u);
    detail::write_slice_header_dev(
        bw, static_cast<uint32_t>(slice_start_y * mb_width), true,
        frame_num_mod16, idr_pic_id, qp);
  }
  __syncwarp(kFullWarpMask);

  uint32_t local_intra = 0u;
  uint32_t local_ipcm = 0u;

  for (int mb_y = slice_start_y; mb_y < slice_end_y; ++mb_y) {
    const bool has_top = (mb_y > slice_start_y);
    if (lane == 0) {
      detail::zero_left_nz(s_left_nz);
    }

    for (int mb_x = 0; mb_x < mb_width; ++mb_x) {
      const bool has_left = (mb_x > 0);
      const IntraMb& mb = mbs[mb_y * mb_width + mb_x];

      if (mb.force_ipcm != 0) {
        if (lane == 0) {
          local_ipcm += 1u;
          bw.write_ue(25u);
          bw.write_aligned_bytes(reinterpret_cast<const uint8_t*>(mb.luma_ac_q),
                                 kIpcmMbBytes);
          detail::set_nz_all(s_left_nz, s_top_nz[mb_x], 16u);
        }
        continue;
      }

      // 27-lane parallel CAVLC reverse-scan & bit pre-packing.
      if (lane == 0) {
        detail::prepack_residual_block_cavlc_dev(
            mb.luma_dc_q_zz, 16, s_cavlc[0], s_levels[0], s_runs[0]);
      } else if (lane <= 16) {
        if (mb.cbp_luma != 0u) {
          detail::prepack_residual_block_cavlc_dev(
              &mb.luma_ac_q[lane - 1][1], 15, s_cavlc[lane], s_levels[lane],
              s_runs[lane]);
        }
      } else if (lane <= 18) {
        if (mb.cbp_chroma > 0u) {
          detail::prepack_residual_block_cavlc_dev(
              mb.chroma_dc_q[lane - 17], 4, s_cavlc[lane], s_levels[lane],
              s_runs[lane]);
        }
      } else if (lane <= 26) {
        if (mb.cbp_chroma == 2u) {
          const int cidx = lane - 19;
          detail::prepack_residual_block_cavlc_dev(
              &mb.chroma_ac_q[cidx >> 2][cidx & 3][1], 15, s_cavlc[lane],
              s_levels[lane], s_runs[lane]);
        }
      }
      __syncwarp(kFullWarpMask);

      if (lane == 0) {
        local_intra += 1u;
        const uint32_t mb_type = 1u + static_cast<uint32_t>(mb.pred_mode) +
                                 4u * static_cast<uint32_t>(mb.cbp_chroma) +
                                 (mb.cbp_luma != 0u ? 12u : 0u);
        bw.write_ue(mb_type);
        bw.write_ue(0u);  // intra_chroma_pred_mode = 0 (DC)
        bw.write_se(0);   // mb_qp_delta = 0

        detail::zero_luma_nz(s_cur_luma_nz);
        const int dc_nc = detail::predict_nc_dev(
            has_left ? static_cast<int>(s_left_nz.luma[0]) : -1,
            has_top ? static_cast<int>(s_top_nz[mb_x].luma[0]) : -1);
        (void)detail::emit_prepacked_cavlc_block_dev(bw, s_cavlc[0], dc_nc);

        if (mb.cbp_luma != 0u) {
          for (int blk = 0; blk < 16; ++blk) {
            detail::emit_prepacked_luma_4x4_dev(
                bw, blk, s_cavlc[1 + blk], has_left, has_top, s_cur_luma_nz,
                s_left_nz, s_top_nz[mb_x]);
          }
        }

        detail::emit_prepacked_chroma_and_commit_nz_dev(
            bw, mb.cbp_chroma, &s_cavlc[17], &s_cavlc[19], has_left, has_top,
            s_cur_luma_nz, s_cur_chroma_nz, s_left_nz, s_top_nz[mb_x]);
      }
      __syncwarp(kFullWarpMask);
    }
  }

  if (lane == 0) {
    bw.finish_rbsp();
    slice_lens[slice_idx] = bw.pos;
    if (bw.pos > slice_slot_bytes) {
      atomicMax(&frame_meta->overflow_max_slice_bytes, bw.pos);
    }
    if (local_intra > 0u) atomicAdd(&frame_meta->intra_mbs, local_intra);
    if (local_ipcm > 0u) atomicAdd(&frame_meta->ipcm_mbs, local_ipcm);
  }
}

// Warp-cooperative slice-parallel Inter (P-frame) CAVLC + Annex-B bit-packing
// kernel.
// Grid: `dim3(num_slices)`, Block: `dim3(32)` (`1` full warp per slice).
__global__ __launch_bounds__(kPackWarpThreads) void pack_inter_slices_kernel(
    const InterMbHeader* __restrict__ headers,
    const InterMbCoeffs* __restrict__ coeffs,
    uint8_t* __restrict__ slice_slots,
    uint32_t* __restrict__ slice_lens,
    CudaFrameMeta* __restrict__ frame_meta,
    uint32_t slice_slot_bytes,
    int mb_width,
    int mb_height,
    int slice_rows,
    uint8_t frame_num_mod16,
    uint8_t qp) {
  const int slice_idx = static_cast<int>(blockIdx.x);
  const int slice_start_y = slice_idx * slice_rows;
  if (slice_start_y >= mb_height) return;
  const int slice_end_y = (slice_start_y + slice_rows < mb_height)
                              ? (slice_start_y + slice_rows)
                              : mb_height;
  const int lane = static_cast<int>(threadIdx.x);  // 0..31

  __shared__ detail::TopNzRow s_top_nz[kMaxMbWidth];
  __shared__ detail::MbMotionInfoDev s_top_mv[kMaxMbWidth];
  __shared__ detail::LeftNzCol s_left_nz;
  __shared__ uint8_t s_cur_luma_nz[4][4];
  __shared__ uint8_t s_cur_chroma_nz[2][2][2];
  __shared__ detail::PrepackedCavlcBlock s_cavlc[detail::kMaxInterCavlcBlocks];
  __shared__ int16_t s_levels[detail::kMaxInterCavlcBlocks][detail::kLevelsBankPad];
  __shared__ uint8_t s_runs[detail::kMaxInterCavlcBlocks][detail::kRunsBankPad];

  for (int x = lane; x < mb_width; x += kPackWarpThreads) {
    s_top_nz[x] = detail::TopNzRow{{0, 0, 0, 0}, {{0, 0}, {0, 0}}};
    s_top_mv[x] = detail::MbMotionInfoDev{0, 0, 0, {0, 0, 0}};
  }

  detail::DeviceAnnexBWriter bw;
  if (lane == 0) {
    bw.init(slice_slots + static_cast<size_t>(slice_idx) *
                              static_cast<size_t>(slice_slot_bytes),
            slice_slot_bytes);
    bw.start_slice_nal(2u, 1u);
    detail::write_slice_header_dev(
        bw, static_cast<uint32_t>(slice_start_y * mb_width), false,
        frame_num_mod16, 0u, qp);
    detail::zero_left_nz(s_left_nz);
  }
  __syncwarp(kFullWarpMask);

  uint32_t skip_run = 0u;
  uint32_t local_skip = 0u;
  uint32_t local_inter = 0u;
  uint32_t local_ipcm = 0u;

  int cur_y = slice_start_y;
  int cur_x = 0;
  detail::MbMotionInfoDev left_mv = {0, 0, 0, {0, 0, 0}};
  detail::MbMotionInfoDev top_left_mv = {0, 0, 0, {0, 0, 0}};
  detail::MbMotionInfoDev saved_top_here = {0, 0, 0, {0, 0, 0}};
  InterMbHeader active_hdr{};

  auto advance_cursor = [&]() {
    cur_x += 1;
    if (cur_x >= mb_width) {
      cur_x = 0;
      cur_y += 1;
      detail::zero_left_nz(s_left_nz);
      left_mv = {0, 0, 0, {0, 0, 0}};
      top_left_mv = {0, 0, 0, {0, 0, 0}};
    }
  };

  // Lane 0 streams across non-residual MBs (`P_SKIP`, `I_PCM`, and `cbp == 0`)
  // with zero warp-barrier overhead, and dispatches every coded residual MB
  // (`cbp != 0`) across lanes 0..25 for parallel CAVLC pre-packing.
  while (true) {
    int coded_mb_idx = -1;
    uint32_t coded_cbp_pack = 0u;

    if (lane == 0) {
      while (cur_y < slice_end_y) {
        saved_top_here = s_top_mv[cur_x];
        int16_t mvp_x, mvp_y, skip_x, skip_y;
        detail::predict_mvp_and_skip_dev(
            cur_x, cur_y, mb_width, slice_start_y, left_mv, s_top_mv,
            top_left_mv, &mvp_x, &mvp_y, &skip_x, &skip_y);

        const int mb_idx = cur_y * mb_width + cur_x;
        const InterMbHeader hdr = headers[mb_idx];

        if (hdr.force_ipcm != 0) {
          bw.write_ue(skip_run);
          skip_run = 0u;
          local_ipcm += 1u;
          bw.write_ue(30u);  // Table 7-13: P-slice I_PCM = 5 + 25 = 30
          bw.write_aligned_bytes(
              reinterpret_cast<const uint8_t*>(coeffs[mb_idx].luma_q),
              kIpcmMbBytes);
          detail::set_nz_all(s_left_nz, s_top_nz[cur_x], 16u);
          const detail::MbMotionInfoDev info = {0, 0, 0, {0, 0, 0}};
          left_mv = info;
          top_left_mv = saved_top_here;
          s_top_mv[cur_x] = info;
          advance_cursor();
          continue;
        }

        if (hdr.cbp_luma == 0 && hdr.cbp_chroma == 0 &&
            hdr.mv_x_qpel == skip_x && hdr.mv_y_qpel == skip_y) {
          skip_run += 1u;
          local_skip += 1u;
          detail::set_nz_all(s_left_nz, s_top_nz[cur_x], 0u);
          const detail::MbMotionInfoDev info = {skip_x, skip_y, 1, {0, 0, 0}};
          left_mv = info;
          top_left_mv = saved_top_here;
          s_top_mv[cur_x] = info;
          advance_cursor();
          continue;
        }

        bw.write_ue(skip_run);
        skip_run = 0u;
        local_inter += 1u;

        bw.write_ue(0u);  // mb_type = 0 (P_L0_16x16)
        bw.write_se(static_cast<int32_t>(hdr.mv_x_qpel) -
                    static_cast<int32_t>(mvp_x));
        bw.write_se(static_cast<int32_t>(hdr.mv_y_qpel) -
                    static_cast<int32_t>(mvp_y));
        const uint8_t cbp =
            static_cast<uint8_t>((hdr.cbp_chroma << 4) | (hdr.cbp_luma & 0x0Fu));
        bw.write_me_inter(cbp);

        if (cbp == 0u) {
          detail::set_nz_all(s_left_nz, s_top_nz[cur_x], 0u);
          const detail::MbMotionInfoDev info = {
              hdr.mv_x_qpel, hdr.mv_y_qpel, 1, {0, 0, 0}};
          left_mv = info;
          top_left_mv = saved_top_here;
          s_top_mv[cur_x] = info;
          advance_cursor();
          continue;
        }

        bw.write_se(0);  // mb_qp_delta = 0
        active_hdr = hdr;
        coded_mb_idx = mb_idx;
        coded_cbp_pack = static_cast<uint32_t>(cbp);
        break;
      }
    }

    coded_mb_idx = __shfl_sync(kFullWarpMask, coded_mb_idx, 0);
    if (coded_mb_idx < 0) {
      break;
    }
    coded_cbp_pack = __shfl_sync(kFullWarpMask, coded_cbp_pack, 0);
    const uint8_t cbp_luma = static_cast<uint8_t>(coded_cbp_pack & 0x0Fu);
    const uint8_t cbp_chroma = static_cast<uint8_t>(coded_cbp_pack >> 4);
    const InterMbCoeffs& coeff = coeffs[coded_mb_idx];

    // 26-lane parallel CAVLC reverse-scan & bit pre-packing.
    if (lane < 16) {
      if ((cbp_luma & (1u << (lane >> 2))) != 0u) {
        detail::prepack_residual_block_cavlc_dev(
            coeff.luma_q[lane], 16, s_cavlc[lane], s_levels[lane],
            s_runs[lane]);
      }
    } else if (lane < 18) {
      if (cbp_chroma > 0u) {
        detail::prepack_residual_block_cavlc_dev(
            coeff.chroma_dc_q[lane - 16], 4, s_cavlc[lane], s_levels[lane],
            s_runs[lane]);
      }
    } else if (lane < 26) {
      if (cbp_chroma == 2u) {
        const int cidx = lane - 18;
        detail::prepack_residual_block_cavlc_dev(
            &coeff.chroma_ac_q[cidx >> 2][cidx & 3][1], 15, s_cavlc[lane],
            s_levels[lane], s_runs[lane]);
      }
    }
    __syncwarp(kFullWarpMask);

    if (lane == 0) {
      const bool has_left = (cur_x > 0);
      const bool has_top = (cur_y > slice_start_y);
      detail::zero_luma_nz(s_cur_luma_nz);

      for (int i8x8 = 0; i8x8 < 4; ++i8x8) {
        if ((cbp_luma & (1u << i8x8)) != 0u) {
          for (int sub = 0; sub < 4; ++sub) {
            const int blk = i8x8 * 4 + sub;
            detail::emit_prepacked_luma_4x4_dev(
                bw, blk, s_cavlc[blk], has_left, has_top, s_cur_luma_nz,
                s_left_nz, s_top_nz[cur_x]);
          }
        }
      }

      detail::emit_prepacked_chroma_and_commit_nz_dev(
          bw, cbp_chroma, &s_cavlc[16], &s_cavlc[18], has_left, has_top,
          s_cur_luma_nz, s_cur_chroma_nz, s_left_nz, s_top_nz[cur_x]);
      const detail::MbMotionInfoDev info = {
          active_hdr.mv_x_qpel, active_hdr.mv_y_qpel, 1, {0, 0, 0}};
      left_mv = info;
      top_left_mv = saved_top_here;
      s_top_mv[cur_x] = info;
      advance_cursor();
    }
    __syncwarp(kFullWarpMask);
  }

  if (lane == 0) {
    // §7.3.4: trailing skipped macroblocks at end of slice emit final `mb_skip_run > 0`.
    if (skip_run > 0u) {
      bw.write_ue(skip_run);
    }
    bw.finish_rbsp();
    slice_lens[slice_idx] = bw.pos;
    if (bw.pos > slice_slot_bytes) {
      atomicMax(&frame_meta->overflow_max_slice_bytes, bw.pos);
    }
    if (local_skip > 0u) atomicAdd(&frame_meta->p_skip_mbs, local_skip);
    if (local_inter > 0u) atomicAdd(&frame_meta->p_inter_mbs, local_inter);
    if (local_ipcm > 0u) atomicAdd(&frame_meta->ipcm_mbs, local_ipcm);
  }
}

// Compact populated slice slots into one contiguous Annex-B byte buffer
// (`packed_out`) and record `frame_meta->total_annex_b_bytes`.
// No-ops cleanly if any slice overflowed (`overflow_max_slice_bytes != 0`).
// Grid: `dim3(num_slices)`, Block: `dim3(kCompactThreads)`.
__global__ __launch_bounds__(kCompactThreads) void compact_slices_kernel(
    const uint8_t* __restrict__ slice_slots,
    const uint32_t* __restrict__ slice_lens,
    uint8_t* __restrict__ packed_out,
    CudaFrameMeta* __restrict__ frame_meta,
    uint32_t slice_slot_bytes,
    int num_slices) {
  if (frame_meta->overflow_max_slice_bytes != 0u) return;
  const int slice_idx = static_cast<int>(blockIdx.x);
  if (slice_idx >= num_slices) return;

  __shared__ uint32_t s_off;
  __shared__ uint32_t s_len;
  if (threadIdx.x == 0) {
    uint32_t off = 0u;
    for (int i = 0; i < slice_idx; ++i) {
      off += slice_lens[i];
    }
    const uint32_t len = slice_lens[slice_idx];
    s_off = off;
    s_len = len;
    if (slice_idx == num_slices - 1) {
      frame_meta->total_annex_b_bytes = off + len;
    }
  }
  __syncthreads();

  const uint8_t* src = slice_slots + static_cast<size_t>(slice_idx) *
                                         static_cast<size_t>(slice_slot_bytes);
  uint8_t* dst = packed_out + s_off;
  const uint32_t len = s_len;
  for (uint32_t i = threadIdx.x; i < len; i += blockDim.x) {
    dst[i] = src[i];
  }
}

}  // namespace nano_h264
