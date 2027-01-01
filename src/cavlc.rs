//! ITU-T H.264 §9.2 Context-Adaptive Variable-Length Coding (CAVLC) residual
//! block serializer, backed by [`crate::spec_tables`] (verified Table 9-5..9-10).

use crate::{
    bitstream::BitWriter,
    spec_tables::{
        COEFF_TOKEN_VLC, MAX_COEFF_TOKEN_LEN_4X4, RUN_BEFORE, TOTAL_ZEROS_4X4,
        TOTAL_ZEROS_CHROMA_DC,
    },
};

#[inline]
fn select_coeff_token_table(nc: i32) -> usize {
    if nc < 0 {
        4 // Chroma DC 2x2
    } else if nc < 2 {
        0
    } else if nc < 4 {
        1
    } else if nc < 8 {
        2
    } else {
        3
    }
}

/// Derive `nC` from optional in-slice left (`n_a`) and top (`n_b`) neighbor `TotalCoeff` counts (§9.2.1).
#[inline]
pub(crate) fn predict_nc(n_a: Option<u8>, n_b: Option<u8>) -> i32 {
    match (n_a, n_b) {
        (Some(a), Some(b)) => (i32::from(a) + i32::from(b) + 1) >> 1,
        (Some(a), None) => i32::from(a),
        (None, Some(b)) => i32::from(b),
        (None, None) => 0,
    }
}

/// Encode a zig-zag ordered slice `coeffs` (`len == max_num_coeff`, in `{4, 15, 16}`)
/// using ITU-T H.264 §9.2 CAVLC (`nc = -1` for 4:2:0 `2x2` Chroma DC, else `0..=16`),
/// returning `TotalCoeff` (`0..=max_num_coeff`).
pub(crate) fn write_residual_block_cavlc(bw: &mut BitWriter, coeffs: &[i16], nc: i32) -> u8 {
    let max_num_coeff = coeffs.len();
    debug_assert!(matches!(max_num_coeff, 4 | 15 | 16));

    let mut levels = [0i16; 16];
    let mut runs = [0u8; 16];
    let mut total_coeff = 0usize;
    let mut total_zeros = 0usize;
    let mut trailing_ones = 0usize;

    // Scan from highest frequency down to lowest frequency (reverse zig-zag, §9.2).
    let mut seen_nonzero = false;
    let mut current_run = 0u8;
    let mut still_trailing = true;
    for &c in coeffs.iter().rev() {
        if c == 0 {
            if seen_nonzero {
                current_run += 1;
                total_zeros += 1;
            }
        } else {
            if seen_nonzero {
                runs[total_coeff - 1] = current_run;
                current_run = 0;
            }
            seen_nonzero = true;
            levels[total_coeff] = c;
            total_coeff += 1;
            if still_trailing && (c == 1 || c == -1) && trailing_ones < 3 {
                trailing_ones += 1;
            } else {
                still_trailing = false;
            }
        }
    }
    if seen_nonzero {
        runs[total_coeff - 1] = current_run;
    }

    let table_idx = select_coeff_token_table(nc);
    let (ct_code, ct_len) = COEFF_TOKEN_VLC[table_idx][total_coeff][trailing_ones];
    debug_assert!(ct_len > 0);
    bw.write_bits(u32::from(ct_code), u32::from(ct_len));

    if total_coeff == 0 {
        return 0;
    }

    // 1. trailing_ones_sign_flag (0 = +1, 1 = -1) in reverse scan order.
    for &lvl in &levels[..trailing_ones] {
        bw.write_bit(u32::from(lvl < 0));
    }

    // 2. Remaining non-zero levels (§9.2.2).
    let mut suffix_length: u32 = if total_coeff > 10 && trailing_ones < 3 {
        1
    } else {
        0
    };
    for (idx, &raw_level) in levels[trailing_ones..total_coeff].iter().enumerate() {
        let abs_level = raw_level.unsigned_abs();
        let adj_abs = if idx == 0 && trailing_ones < 3 {
            abs_level - 1
        } else {
            abs_level
        };
        let level_code = if raw_level > 0 {
            (u32::from(adj_abs) - 1) << 1
        } else {
            ((u32::from(adj_abs) - 1) << 1) + 1
        };

        if suffix_length == 0 {
            if level_code < 14 {
                // `level_code` leading zeros + `1` stop bit (`level_code + 1` bits).
                bw.write_bits(1, level_code + 1);
            } else if level_code < 30 {
                // `level_prefix = 14` (`14` zeros + `1`) + 4-bit `level_suffix`.
                bw.write_bits(1, 15);
                bw.write_bits(level_code - 14, 4);
            } else {
                // `level_prefix = 15` (`15` zeros + `1`) + 12-bit `level_suffix`.
                bw.write_bits(1, 16);
                bw.write_bits(level_code - 30, 12);
            }
        } else {
            let prefix = level_code >> suffix_length;
            let suffix_mask = (1u32 << suffix_length) - 1;
            if prefix < 15 {
                bw.write_bits(1, prefix + 1);
                bw.write_bits(level_code & suffix_mask, suffix_length);
            } else {
                // Escape for `suffixLength > 0`: `level_prefix = 15` + 12-bit `level_suffix`,
                // where decoder computes `levelCode = (15 << suffixLength) + level_suffix` (§9.2.2).
                let escape_val = level_code - (15 << suffix_length);
                debug_assert!(escape_val < 4096);
                bw.write_bits(1, 16);
                bw.write_bits(escape_val, 12);
            }
        }

        if suffix_length == 0 {
            suffix_length = 1;
        }
        let threshold = 3u16 << (suffix_length - 1);
        if abs_level > threshold && suffix_length < 6 {
            suffix_length += 1;
        }
    }

    // 3. total_zeros (§9.2.3): omitted when `total_coeff == max_num_coeff`.
    if total_coeff < max_num_coeff {
        let (tz_code, tz_len) = if max_num_coeff == 4 {
            TOTAL_ZEROS_CHROMA_DC[total_coeff][total_zeros]
        } else {
            TOTAL_ZEROS_4X4[total_coeff][total_zeros]
        };
        debug_assert!(tz_len > 0);
        bw.write_bits(u32::from(tz_code), u32::from(tz_len));
    }

    // 4. run_before (§9.2.3) in reverse scan order until `zeros_left == 0` or last coeff.
    let mut zeros_left = total_zeros;
    for &run in &runs[..total_coeff - 1] {
        if zeros_left == 0 {
            break;
        }
        let table_row = zeros_left.min(7);
        let run_usize = run as usize;
        if table_row < 7 || run_usize <= 14 {
            let (rb_code, rb_len) = RUN_BEFORE[table_row][run_usize];
            debug_assert!(rb_len > 0);
            bw.write_bits(u32::from(rb_code), u32::from(rb_len));
        } else {
            // `zeros_left >= 7 && run_before == 15` (`0000_0000_000` = 11 zero bits, Table 9-10).
            bw.write_bits(0, 11);
        }
        zeros_left -= run_usize;
    }

    total_coeff as u8
}

/// Compute the tight worst-case CAVLC bit length across all possible neighbor `nC`
/// values for a coded residual slice `coeffs` (`len == max_num_coeff`, in `{4, 15, 16}`,
/// with `|level| <= MAX_CAVLC_ABS_LEVEL`) using an array-free two-pass reverse scan
/// mirrored identically on GPU in `src/cuda/transform.cuh` to enforce ITU-T H.264
/// Annex A §A.3.1(h)'s `3,200`-bit `macroblock_layer()` ceiling.
#[inline]
pub(crate) fn cavlc_block_max_bits(coeffs: &[i16]) -> u32 {
    let max_num_coeff = coeffs.len();
    debug_assert!(matches!(max_num_coeff, 4 | 15 | 16));
    let is_chroma_dc = max_num_coeff == 4;

    let mut total_coeff = 0usize;
    let mut total_zeros = 0usize;
    let mut trailing_ones = 0usize;
    let mut seen_nonzero = false;
    let mut still_trailing = true;
    for &c in coeffs.iter().rev() {
        if c == 0 {
            if seen_nonzero {
                total_zeros += 1;
            }
        } else {
            seen_nonzero = true;
            total_coeff += 1;
            if still_trailing && (c == 1 || c == -1) && trailing_ones < 3 {
                trailing_ones += 1;
            } else {
                still_trailing = false;
            }
        }
    }

    let ct_bits = if is_chroma_dc {
        u32::from(COEFF_TOKEN_VLC[4][total_coeff][trailing_ones].1)
    } else {
        u32::from(MAX_COEFF_TOKEN_LEN_4X4[total_coeff][trailing_ones])
    };
    if total_coeff == 0 {
        return ct_bits;
    }

    let mut bits = ct_bits + (trailing_ones as u32);
    if total_coeff < max_num_coeff {
        let tz_len = if is_chroma_dc {
            TOTAL_ZEROS_CHROMA_DC[total_coeff][total_zeros].1
        } else {
            TOTAL_ZEROS_4X4[total_coeff][total_zeros].1
        };
        bits += u32::from(tz_len);
    }

    let mut suffix_length: u32 = if total_coeff > 10 && trailing_ones < 3 {
        1
    } else {
        0
    };
    let mut zeros_left = total_zeros;
    let mut nz_idx = 0usize;
    let mut current_run = 0usize;

    for &c in coeffs.iter().rev() {
        if c == 0 {
            if nz_idx > 0 {
                current_run += 1;
            }
        } else {
            if nz_idx > 0 && zeros_left > 0 {
                let table_row = zeros_left.min(7);
                let rb_len = if table_row < 7 || current_run <= 14 {
                    u32::from(RUN_BEFORE[table_row][current_run].1)
                } else {
                    11
                };
                bits += rb_len;
                zeros_left -= current_run;
            }
            current_run = 0;

            if nz_idx >= trailing_ones {
                let abs_level = u32::from(c.unsigned_abs());
                let adj_abs = if nz_idx == trailing_ones && trailing_ones < 3 {
                    abs_level - 1
                } else {
                    abs_level
                };
                let level_code = if c > 0 {
                    (adj_abs - 1) << 1
                } else {
                    ((adj_abs - 1) << 1) + 1
                };

                if suffix_length == 0 {
                    bits += if level_code < 14 {
                        level_code + 1
                    } else if level_code < 30 {
                        19
                    } else {
                        28
                    };
                } else {
                    let prefix = level_code >> suffix_length;
                    bits += if prefix < 15 {
                        prefix + 1 + suffix_length
                    } else {
                        28
                    };
                }

                if suffix_length == 0 {
                    suffix_length = 1;
                }
                if abs_level > (3u32 << (suffix_length - 1)) && suffix_length < 6 {
                    suffix_length += 1;
                }
            }
            nz_idx += 1;
        }
    }

    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_prefix_free(name: &str, entries: &[(u16, u8)], require_complete: bool) {
        let mut covered = vec![false; 65536];
        let mut total_weight = 0usize;
        for &(code, len) in entries {
            assert!((1..=16).contains(&len), "{name}: invalid len {len}");
            assert!(
                u32::from(code) < (1u32 << len),
                "{name}: code {code:#x} overflows len {len}"
            );
            let shift = 16 - len;
            let start = (code as usize) << shift;
            let span = 1usize << shift;
            total_weight += span;
            for slot in &mut covered[start..start + span] {
                assert!(
                    !*slot,
                    "{name}: prefix collision at code={code:#x} len={len}"
                );
                *slot = true;
            }
        }
        if require_complete {
            assert_eq!(total_weight, 65536, "{name}: incomplete Huffman tree");
        } else {
            assert!(total_weight <= 65536, "{name}: Kraft inequality violated");
        }
    }

    #[test]
    fn all_cavlc_vlc_tables_are_prefix_free_and_satisfy_kraft_equality() {
        for (idx, table) in COEFF_TOKEN_VLC.iter().enumerate() {
            let max_tc = if idx == 4 { 4 } else { 16 };
            let mut entries = Vec::new();
            for (tc, row) in table.iter().enumerate().take(max_tc + 1) {
                for &(c, l) in row.iter().take(tc.min(3) + 1) {
                    entries.push((u16::from(c), l));
                }
            }
            assert_prefix_free(&format!("coeff_token[{idx}]"), &entries, false);
        }
        for (tc, row) in TOTAL_ZEROS_4X4.iter().enumerate().skip(1) {
            let entries: Vec<(u16, u8)> = row[..=16 - tc]
                .iter()
                .map(|&(c, l)| (u16::from(c), l))
                .collect();
            // In Table 9-7 for `TotalCoeff == 1`, `total_zeros` has 16 valid symbols (`0..=15`),
            // leaving the 9-bit all-zero leaf `000000000` unused (`tc > 1` trees are complete).
            assert_prefix_free(&format!("total_zeros_4x4[{tc}]"), &entries, tc > 1);
        }
        for (tc, row) in TOTAL_ZEROS_CHROMA_DC.iter().enumerate().skip(1) {
            let entries: Vec<(u16, u8)> = row[..=4 - tc]
                .iter()
                .map(|&(c, l)| (u16::from(c), l))
                .collect();
            assert_prefix_free(&format!("total_zeros_chroma_dc[{tc}]"), &entries, true);
        }
        for (zl, row) in RUN_BEFORE.iter().enumerate().take(7).skip(1) {
            let entries: Vec<(u16, u8)> =
                row[..=zl].iter().map(|&(c, l)| (u16::from(c), l)).collect();
            assert_prefix_free(&format!("run_before[{zl}]"), &entries, true);
        }
        let mut rb7: Vec<(u16, u8)> = RUN_BEFORE[7]
            .iter()
            .map(|&(c, l)| (u16::from(c), l))
            .collect();
        rb7.push((0, 11)); // run_before == 15
        assert_prefix_free("run_before[7]", &rb7, true);
    }

    #[test]
    fn cavlc_block_max_bits_matches_tight_worst_case_over_nc() {
        let measure_exact_bits = |coeffs: &[i16], nc: i32| -> u32 {
            let mut probe = BitWriter::with_capacity(128);
            let _ = write_residual_block_cavlc(&mut probe, coeffs, nc);
            let base_bytes = probe.as_flushed_len_for_test();
            let mut pad = 0u32;
            while probe.as_flushed_len_for_test() == base_bytes {
                probe.write_bit(0);
                pad += 1;
            }
            (base_bytes as u32) * 8 + (8 - pad)
        };

        let blocks_4x4: &[[i16; 16]] = &[
            [0; 16],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], // run_before == 15? (1 nz at end)
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1], // run_before == 14
            [2040; 16],                                       // max 464 bits
            [
                -2040, 1023, -512, 257, -129, 65, -33, 17, -9, 5, -3, 2, -1, 1, -1, 0,
            ],
            [120, 0, -85, 0, 44, -19, 0, 12, 0, -7, 4, 0, -2, 1, 0, -1],
            [
                300, -290, 280, -270, 260, -250, 240, -230, 220, -210, 200, -190, 0, 0, 0, 0,
            ],
        ];
        for blk in blocks_4x4 {
            for slice in [&blk[..], &blk[1..]] {
                let bound = cavlc_block_max_bits(slice);
                assert!(bound <= crate::spec_tables::MAX_CAVLC_4X4_BITS);
                let worst_actual = [0, 2, 4, 8]
                    .into_iter()
                    .map(|nc| measure_exact_bits(slice, nc))
                    .max()
                    .unwrap();
                assert_eq!(bound, worst_actual, "slice={slice:?}");
            }
        }

        let chroma_dcs: &[[i16; 4]] = &[
            [0, 0, 0, 0],
            [1, 0, 0, -1],
            [2040, -2040, 2040, -2040],
            [-15, 3, 0, 1],
        ];
        for dc in chroma_dcs {
            let bound = cavlc_block_max_bits(dc);
            assert!(bound <= crate::spec_tables::MAX_CAVLC_CHROMA_DC_BITS);
            assert_eq!(bound, measure_exact_bits(dc, -1), "dc={dc:?}");
        }
    }
}
