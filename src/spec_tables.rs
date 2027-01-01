//! Single source of truth for ITU-T H.264 Constrained Baseline lookup tables
//! and shared codec constants used by both the Rust (`Simd`) reference backend
//! and the generated CUDA header (`$OUT_DIR/nano_h264_tables.cuh`).
//!
//! Kept dependency-free so `build.rs` compiles this module directly to emit
//! matching C++/CUDA tables along with [`FINGERPRINT`], preventing any table or
//! constant drift across the FFI boundary.

/// `(code, bit_len)` variable-length code entry.
pub(crate) type Vlc = (u8, u8);

/// Maximum picture width/height accepted by the encoder (`4096` px).
pub(crate) const MAX_DIMENSION: u32 = 4096;

/// Maximum picture width/height in macroblocks (`MAX_DIMENSION / 16 = 256`).
pub(crate) const MAX_MB_WIDTH: usize = (MAX_DIMENSION as usize) / 16;
pub(crate) const MAX_MB_HEIGHT: usize = (MAX_DIMENSION as usize) / 16;

/// Maximum supported slice count (`MAX_MB_HEIGHT = 256` at `slice_rows = 1`).
pub(crate) const MAX_SLICES: usize = MAX_MB_HEIGHT;

/// Legal quantization parameter bounds (`6..=50`).
pub(crate) const MIN_QP: u8 = 6;
pub(crate) const MAX_QP: u8 = 50;

/// Maximum nominal stream frame rate ceiling (`120` fps).
pub(crate) const MAX_FPS: u32 = 120;

/// Maximum full-pel local motion search radius (`64` px).
pub(crate) const MAX_SEARCH_RANGE_PX: i16 = 64;

/// Conservative quantized level ceiling guarding Baseline CAVLC's `[-2063, +2063]`
/// range (§9.2.2 / §A.2.1 `level_prefix <= 15`); exceeding this falls back to `I_PCM`.
pub(crate) const MAX_CAVLC_ABS_LEVEL: i16 = 2040;

/// Maximum `macroblock_layer()` bit count permitted by ITU-T H.264 Annex A §A.3.1(h)
/// for `4:2:0` 8-bit video (`128 + RawMbBits = 128 + 3,072 = 3,200` bits); exceeding
/// this falls back to lossless `I_PCM` (`<= 3,088` bits).
pub(crate) const MAX_MB_LAYER_BITS: u32 = 3_200;

/// Conservative upper bound on non-residual `macroblock_layer()` header bits
/// (`I_16x16` header <= 11 bits; `P_L0_16x16` header excluding `slice_data()`'s
/// `mb_skip_run` <= 59 bits within our VUI motion-vector window).
pub(crate) const MAX_MB_HEADER_BITS: u32 = 64;

/// Maximum bits a single `4x4` CAVLC residual block can emit when `|level| <= 2040`
/// (`16`-bit `coeff_token` + `16 * 28`-bit escaped levels = `464` bits).
#[cfg_attr(not(test), allow(dead_code))] // Referenced in the `const _` assert below (MSRV 1.85).
pub(crate) const MAX_CAVLC_4X4_BITS: u32 = 464;

/// Maximum bits a `2x2` 4:2:0 Chroma DC CAVLC block can emit when `|level| <= 2040`
/// (`8`-bit `coeff_token` + `4 * 28`-bit escaped levels = `120` bits).
#[cfg_attr(not(test), allow(dead_code))] // Referenced in the `const _` assert below (MSRV 1.85).
pub(crate) const MAX_CAVLC_CHROMA_DC_BITS: u32 = 120;

/// Raw uncompressed macroblock byte count (`256` Y + `64` U + `64` V) emitted by `I_PCM`.
pub(crate) const IPCM_MB_BYTES: usize = 384;

/// Number of spatial sub-bands used for 1D row/column projections so periodic or
/// symmetric textures (tiled floors, checkerboards) never cancel across a full axis.
pub(crate) const PROJ_BANDS: usize = 4;

/// Legal full-pel motion vector bounds enforced identically by both `Simd` and `Cuda`
/// backends (`[-2048, +2044]` qpel horizontal, `[-512, +508]` qpel vertical), paired
/// at compile time with the VUI `bitstream_restriction` exponents below (§E.2.1).
pub(crate) const MIN_MV_X_PX: i16 = -512;
pub(crate) const MAX_MV_X_PX: i16 = 511;
pub(crate) const MIN_MV_Y_PX: i16 = -128;
pub(crate) const MAX_MV_Y_PX: i16 = 127;

/// VUI `log2_max_mv_length_horizontal` / `log2_max_mv_length_vertical` (§E.2.1, in 1/4-pel units:
/// `[-2^11, 2^11 - 1] = [-2048, +2047]` qpel horizontal; `[-2^9, 2^9 - 1] = [-512, +511]` qpel vertical).
pub(crate) const LOG2_MAX_MV_LEN_HORIZ: u32 = 11;
pub(crate) const LOG2_MAX_MV_LEN_VERT: u32 = 9;

const _: () = {
    assert!((MIN_MV_X_PX as i32) * 4 >= -(1_i32 << LOG2_MAX_MV_LEN_HORIZ));
    assert!((MAX_MV_X_PX as i32) * 4 < (1_i32 << LOG2_MAX_MV_LEN_HORIZ));
    assert!((MIN_MV_Y_PX as i32) * 4 >= -(1_i32 << LOG2_MAX_MV_LEN_VERT));
    assert!((MAX_MV_Y_PX as i32) * 4 < (1_i32 << LOG2_MAX_MV_LEN_VERT));
    // Guarantee our fast multi-block gate (`< 2` active luma quadrants and `cbp_chroma < 2`,
    // or IDR `!any_luma_ac && cbp_chroma < 2`) can never exceed `MAX_MB_LAYER_BITS`.
    assert!(
        MAX_MB_HEADER_BITS + 4 * MAX_CAVLC_4X4_BITS + 2 * MAX_CAVLC_CHROMA_DC_BITS
            <= MAX_MB_LAYER_BITS
    );
};

/// Zig-zag scan mapping from zig-zag index `0..16` to raster `4x4` index `r * 4 + c`
/// (ITU-T H.264 Table 8-13 frame scan).
pub(crate) const ZIGZAG_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Hierarchical Z-scan mapping from H.264 luma `4x4` block index `0..16` to
/// `(x_offset, y_offset)` inside a `16x16` macroblock (§6.4.3).
pub(crate) const LUMA_4X4_BLOCK_XY: [(usize, usize); 16] = [
    (0, 0),
    (4, 0),
    (0, 4),
    (4, 4),
    (8, 0),
    (12, 0),
    (8, 4),
    (12, 4),
    (0, 8),
    (4, 8),
    (0, 12),
    (4, 12),
    (8, 8),
    (12, 8),
    (8, 12),
    (12, 12),
];

/// ITU-T H.264 Table 8-15 mapping from `qP_I` (`0..=51`) to Chroma `qP_C`.
pub(crate) const CHROMA_QP_TABLE: [u8; 52] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39,
    39, 39,
];

/// Decoder `LevelScale(m, i, j)` (`V[qp % 6][pos_class]`, ITU-T H.264 Table 8-14).
pub(crate) const LEVEL_SCALE: [[i32; 3]; 6] = [
    [10, 16, 13],
    [11, 18, 14],
    [13, 20, 16],
    [14, 23, 18],
    [16, 25, 20],
    [18, 29, 23],
];

/// Forward quantizer multiplication factors `MF[qp % 6][pos_class]` (`qbits = 15 + qp / 6`).
pub(crate) const QUANT_MF: [[i32; 3]; 6] = [
    [13107, 5243, 8066],
    [11916, 4660, 7490],
    [10082, 4194, 6554],
    [9362, 3647, 5825],
    [8192, 3355, 5243],
    [7282, 2893, 4559],
];

/// Position class `(0 = even/even, 1 = odd/odd, 2 = mixed)` for each raster index `0..16`.
pub(crate) const POS_CLASS_4X4: [usize; 16] = [
    0, 2, 0, 2, // row 0
    2, 1, 2, 1, // row 1
    0, 2, 0, 2, // row 2
    2, 1, 2, 1, // row 3
];

/// ITU-T H.264 Table 9-4 mapping from `CodedBlockPattern = (cbp_chroma << 4) | cbp_luma`
/// (`0..=47`) to `codeNum` for **Inter** (`P_L0_16x16`) macroblocks (`ChromaArrayType == 1`).
pub(crate) const INTER_CBP_TO_CODENUM: [u8; 48] = [
    0,  // 0:  chroma=0, luma=0
    2,  // 1:  chroma=0, luma=1
    3,  // 2:  chroma=0, luma=2
    7,  // 3:  chroma=0, luma=3
    4,  // 4:  chroma=0, luma=4
    8,  // 5:  chroma=0, luma=5
    17, // 6:  chroma=0, luma=6
    13, // 7:  chroma=0, luma=7
    5,  // 8:  chroma=0, luma=8
    18, // 9:  chroma=0, luma=9
    9,  // 10: chroma=0, luma=10
    14, // 11: chroma=0, luma=11
    10, // 12: chroma=0, luma=12
    15, // 13: chroma=0, luma=13
    16, // 14: chroma=0, luma=14
    11, // 15: chroma=0, luma=15
    1,  // 16: chroma=1, luma=0
    32, // 17: chroma=1, luma=1
    33, // 18: chroma=1, luma=2
    36, // 19: chroma=1, luma=3
    34, // 20: chroma=1, luma=4
    37, // 21: chroma=1, luma=5
    44, // 22: chroma=1, luma=6
    40, // 23: chroma=1, luma=7
    35, // 24: chroma=1, luma=8
    45, // 25: chroma=1, luma=9
    38, // 26: chroma=1, luma=10
    41, // 27: chroma=1, luma=11
    39, // 28: chroma=1, luma=12
    42, // 29: chroma=1, luma=13
    43, // 30: chroma=1, luma=14
    19, // 31: chroma=1, luma=15
    6,  // 32: chroma=2, luma=0
    24, // 33: chroma=2, luma=1
    25, // 34: chroma=2, luma=2
    20, // 35: chroma=2, luma=3
    26, // 36: chroma=2, luma=4
    21, // 37: chroma=2, luma=5
    46, // 38: chroma=2, luma=6
    28, // 39: chroma=2, luma=7
    27, // 40: chroma=2, luma=8
    47, // 41: chroma=2, luma=9
    22, // 42: chroma=2, luma=10
    29, // 43: chroma=2, luma=11
    23, // 44: chroma=2, luma=12
    30, // 45: chroma=2, luma=13
    31, // 46: chroma=2, luma=14
    12, // 47: chroma=2, luma=15
];

/// Table 9-5 `coeff_token` VLC tables `[table_idx][total_coeff 0..=16][trailing_ones 0..=3]`:
/// - `0`: `0 <= nC < 2` (`Num-VLC0`)
/// - `1`: `2 <= nC < 4` (`Num-VLC1`)
/// - `2`: `4 <= nC < 8` (`Num-VLC2`)
/// - `3`: `nC >= 8` (`6`-bit FLC)
/// - `4`: `4:2:0` `2x2` Chroma DC (`nC == -1`, `total_coeff 0..=4`)
pub(crate) const COEFF_TOKEN_VLC: [[[Vlc; 4]; 17]; 5] = [
    // 0: Num-VLC0 (0 <= nC < 2)
    [
        [(0x01, 1), (0, 0), (0, 0), (0, 0)],
        [(0x05, 6), (0x01, 2), (0, 0), (0, 0)],
        [(0x07, 8), (0x04, 6), (0x01, 3), (0, 0)],
        [(0x07, 9), (0x06, 8), (0x05, 7), (0x03, 5)],
        [(0x07, 10), (0x06, 9), (0x05, 8), (0x03, 6)],
        [(0x07, 11), (0x06, 10), (0x05, 9), (0x04, 7)],
        [(0x0f, 13), (0x06, 11), (0x05, 10), (0x04, 8)],
        [(0x0b, 13), (0x0e, 13), (0x05, 11), (0x04, 9)],
        [(0x08, 13), (0x0a, 13), (0x0d, 13), (0x04, 10)],
        [(0x0f, 14), (0x0e, 14), (0x09, 13), (0x04, 11)],
        [(0x0b, 14), (0x0a, 14), (0x0d, 14), (0x0c, 13)],
        [(0x0f, 15), (0x0e, 15), (0x09, 14), (0x0c, 14)],
        [(0x0b, 15), (0x0a, 15), (0x0d, 15), (0x08, 14)],
        [(0x0f, 16), (0x01, 15), (0x09, 15), (0x0c, 15)],
        [(0x0b, 16), (0x0e, 16), (0x0d, 16), (0x08, 15)],
        [(0x07, 16), (0x0a, 16), (0x09, 16), (0x0c, 16)],
        [(0x04, 16), (0x06, 16), (0x05, 16), (0x08, 16)],
    ],
    // 1: Num-VLC1 (2 <= nC < 4)
    [
        [(0x03, 2), (0, 0), (0, 0), (0, 0)],
        [(0x0b, 6), (0x02, 2), (0, 0), (0, 0)],
        [(0x07, 6), (0x07, 5), (0x03, 3), (0, 0)],
        [(0x07, 7), (0x0a, 6), (0x09, 6), (0x05, 4)],
        [(0x07, 8), (0x06, 6), (0x05, 6), (0x04, 4)],
        [(0x04, 8), (0x06, 7), (0x05, 7), (0x06, 5)],
        [(0x07, 9), (0x06, 8), (0x05, 8), (0x08, 6)],
        [(0x0f, 11), (0x06, 9), (0x05, 9), (0x04, 6)],
        [(0x0b, 11), (0x0e, 11), (0x0d, 11), (0x04, 7)],
        [(0x0f, 12), (0x0a, 11), (0x09, 11), (0x04, 9)],
        [(0x0b, 12), (0x0e, 12), (0x0d, 12), (0x0c, 11)],
        [(0x08, 12), (0x0a, 12), (0x09, 12), (0x08, 11)],
        [(0x0f, 13), (0x0e, 13), (0x0d, 13), (0x0c, 12)],
        [(0x0b, 13), (0x0a, 13), (0x09, 13), (0x0c, 13)],
        [(0x07, 13), (0x0b, 14), (0x06, 13), (0x08, 13)],
        [(0x09, 14), (0x08, 14), (0x0a, 14), (0x01, 13)],
        [(0x07, 14), (0x06, 14), (0x05, 14), (0x04, 14)],
    ],
    // 2: Num-VLC2 (4 <= nC < 8)
    [
        [(0x0f, 4), (0, 0), (0, 0), (0, 0)],
        [(0x0f, 6), (0x0e, 4), (0, 0), (0, 0)],
        [(0x0b, 6), (0x0f, 5), (0x0d, 4), (0, 0)],
        [(0x08, 6), (0x0c, 5), (0x0e, 5), (0x0c, 4)],
        [(0x0f, 7), (0x0a, 5), (0x0b, 5), (0x0b, 4)],
        [(0x0b, 7), (0x08, 5), (0x09, 5), (0x0a, 4)],
        [(0x09, 7), (0x0e, 6), (0x0d, 6), (0x09, 4)],
        [(0x08, 7), (0x0a, 6), (0x09, 6), (0x08, 4)],
        [(0x0f, 8), (0x0e, 7), (0x0d, 7), (0x0d, 5)],
        [(0x0b, 8), (0x0e, 8), (0x0a, 7), (0x0c, 6)],
        [(0x0f, 9), (0x0a, 8), (0x0d, 8), (0x0c, 7)],
        [(0x0b, 9), (0x0e, 9), (0x09, 8), (0x0c, 8)],
        [(0x08, 9), (0x0a, 9), (0x0d, 9), (0x08, 8)],
        [(0x0d, 10), (0x07, 9), (0x09, 9), (0x0c, 9)],
        [(0x09, 10), (0x0c, 10), (0x0b, 10), (0x0a, 10)],
        [(0x05, 10), (0x08, 10), (0x07, 10), (0x06, 10)],
        [(0x01, 10), (0x04, 10), (0x03, 10), (0x02, 10)],
    ],
    // 3: FLC (nC >= 8, 6-bit fixed-length)
    [
        [(0x03, 6), (0, 0), (0, 0), (0, 0)],
        [(0x00, 6), (0x01, 6), (0, 0), (0, 0)],
        [(0x04, 6), (0x05, 6), (0x06, 6), (0, 0)],
        [(0x08, 6), (0x09, 6), (0x0a, 6), (0x0b, 6)],
        [(0x0c, 6), (0x0d, 6), (0x0e, 6), (0x0f, 6)],
        [(0x10, 6), (0x11, 6), (0x12, 6), (0x13, 6)],
        [(0x14, 6), (0x15, 6), (0x16, 6), (0x17, 6)],
        [(0x18, 6), (0x19, 6), (0x1a, 6), (0x1b, 6)],
        [(0x1c, 6), (0x1d, 6), (0x1e, 6), (0x1f, 6)],
        [(0x20, 6), (0x21, 6), (0x22, 6), (0x23, 6)],
        [(0x24, 6), (0x25, 6), (0x26, 6), (0x27, 6)],
        [(0x28, 6), (0x29, 6), (0x2a, 6), (0x2b, 6)],
        [(0x2c, 6), (0x2d, 6), (0x2e, 6), (0x2f, 6)],
        [(0x30, 6), (0x31, 6), (0x32, 6), (0x33, 6)],
        [(0x34, 6), (0x35, 6), (0x36, 6), (0x37, 6)],
        [(0x38, 6), (0x39, 6), (0x3a, 6), (0x3b, 6)],
        [(0x3c, 6), (0x3d, 6), (0x3e, 6), (0x3f, 6)],
    ],
    // 4: 4:2:0 2x2 Chroma DC (nC == -1)
    [
        [(0x01, 2), (0, 0), (0, 0), (0, 0)],
        [(0x07, 6), (0x01, 1), (0, 0), (0, 0)],
        [(0x04, 6), (0x06, 6), (0x01, 3), (0, 0)],
        [(0x03, 6), (0x03, 7), (0x02, 7), (0x05, 6)],
        [(0x02, 6), (0x03, 8), (0x02, 8), (0x00, 7)],
        [(0, 0); 4],
        [(0, 0); 4],
        [(0, 0); 4],
        [(0, 0); 4],
        [(0, 0); 4],
        [(0, 0); 4],
        [(0, 0); 4],
        [(0, 0); 4],
        [(0, 0); 4],
        [(0, 0); 4],
        [(0, 0); 4],
        [(0, 0); 4],
    ],
];

/// Tables 9-7 & 9-8 `total_zeros` for `maxNumCoeff` 15 and 16: `[total_coeff 1..=15][total_zeros 0..=15]`.
pub(crate) const TOTAL_ZEROS_4X4: [[Vlc; 16]; 16] = [
    [(0, 0); 16],
    // tc = 1
    [
        (1, 1),
        (3, 3),
        (2, 3),
        (3, 4),
        (2, 4),
        (3, 5),
        (2, 5),
        (3, 6),
        (2, 6),
        (3, 7),
        (2, 7),
        (3, 8),
        (2, 8),
        (3, 9),
        (2, 9),
        (1, 9),
    ],
    // tc = 2
    [
        (7, 3),
        (6, 3),
        (5, 3),
        (4, 3),
        (3, 3),
        (5, 4),
        (4, 4),
        (3, 4),
        (2, 4),
        (3, 5),
        (2, 5),
        (3, 6),
        (2, 6),
        (1, 6),
        (0, 6),
        (0, 0),
    ],
    // tc = 3
    [
        (5, 4),
        (7, 3),
        (6, 3),
        (5, 3),
        (4, 4),
        (3, 4),
        (4, 3),
        (3, 3),
        (2, 4),
        (3, 5),
        (2, 5),
        (1, 6),
        (1, 5),
        (0, 6),
        (0, 0),
        (0, 0),
    ],
    // tc = 4
    [
        (3, 5),
        (7, 3),
        (5, 4),
        (4, 4),
        (6, 3),
        (5, 3),
        (4, 3),
        (3, 4),
        (3, 3),
        (2, 4),
        (2, 5),
        (1, 5),
        (0, 5),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    // tc = 5
    [
        (5, 4),
        (4, 4),
        (3, 4),
        (7, 3),
        (6, 3),
        (5, 3),
        (4, 3),
        (3, 3),
        (2, 4),
        (1, 5),
        (1, 4),
        (0, 5),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    // tc = 6
    [
        (1, 6),
        (1, 5),
        (7, 3),
        (6, 3),
        (5, 3),
        (4, 3),
        (3, 3),
        (2, 3),
        (1, 4),
        (1, 3),
        (0, 6),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    // tc = 7
    [
        (1, 6),
        (1, 5),
        (5, 3),
        (4, 3),
        (3, 3),
        (3, 2),
        (2, 3),
        (1, 4),
        (1, 3),
        (0, 6),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    // tc = 8
    [
        (1, 6),
        (1, 4),
        (1, 5),
        (3, 3),
        (3, 2),
        (2, 2),
        (2, 3),
        (1, 3),
        (0, 6),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    // tc = 9
    [
        (1, 6),
        (0, 6),
        (1, 4),
        (3, 2),
        (2, 2),
        (1, 3),
        (1, 2),
        (1, 5),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    // tc = 10
    [
        (1, 5),
        (0, 5),
        (1, 3),
        (3, 2),
        (2, 2),
        (1, 2),
        (1, 4),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    // tc = 11
    [
        (0, 4),
        (1, 4),
        (1, 3),
        (2, 3),
        (1, 1),
        (3, 3),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    // tc = 12
    [
        (0, 4),
        (1, 4),
        (1, 2),
        (1, 1),
        (1, 3),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    // tc = 13
    [
        (0, 3),
        (1, 3),
        (1, 1),
        (1, 2),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    // tc = 14
    [
        (0, 2),
        (1, 2),
        (1, 1),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    // tc = 15
    [
        (0, 1),
        (1, 1),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
];

/// Table 9-9(a) `total_zeros` for 4:2:0 `2x2` Chroma DC (`maxNumCoeff == 4`): `[tc 1..=3][tz 0..=3]`.
pub(crate) const TOTAL_ZEROS_CHROMA_DC: [[Vlc; 4]; 4] = [
    [(0, 0); 4],
    [(1, 1), (1, 2), (1, 3), (0, 3)],
    [(1, 1), (1, 2), (0, 2), (0, 0)],
    [(1, 1), (0, 1), (0, 0), (0, 0)],
];

/// Table 9-10 `run_before`: `[zeros_left.min(7)][run_before 0..=14]`.
pub(crate) const RUN_BEFORE: [[Vlc; 15]; 8] = [
    [(0, 0); 15],
    [
        (1, 1),
        (0, 1),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    [
        (1, 1),
        (1, 2),
        (0, 2),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    [
        (3, 2),
        (2, 2),
        (1, 2),
        (0, 2),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    [
        (3, 2),
        (2, 2),
        (1, 2),
        (1, 3),
        (0, 3),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    [
        (3, 2),
        (2, 2),
        (3, 3),
        (2, 3),
        (1, 3),
        (0, 3),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    [
        (3, 2),
        (0, 3),
        (1, 3),
        (3, 3),
        (2, 3),
        (5, 3),
        (4, 3),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ],
    [
        (7, 3),
        (6, 3),
        (5, 3),
        (4, 3),
        (3, 3),
        (2, 3),
        (1, 3),
        (1, 4),
        (1, 5),
        (1, 6),
        (1, 7),
        (1, 8),
        (1, 9),
        (1, 10),
        (1, 11),
    ],
];

const fn compute_max_coeff_token_len_4x4() -> [[u8; 4]; 17] {
    let mut out = [[0u8; 4]; 17];
    let mut tc = 0;
    while tc < 17 {
        let mut t1 = 0;
        while t1 < 4 {
            let mut max_len = 0u8;
            let mut tbl = 0;
            while tbl < 4 {
                let len = COEFF_TOKEN_VLC[tbl][tc][t1].1;
                if len > max_len {
                    max_len = len;
                }
                tbl += 1;
            }
            out[tc][t1] = max_len;
            t1 += 1;
        }
        tc += 1;
    }
    out
}

/// Worst-case `coeff_token` bit length across `nC >= 0` tables (`Num-VLC0..2` and `FLC`,
/// `COEFF_TOKEN_VLC[0..4]`) for `[total_coeff 0..=16][trailing_ones 0..=3]`, used by
/// `Simd` and `Cuda` macroblock analysis to enforce ITU-T H.264 §A.3.1(h)'s `3,200`-bit
/// ceiling before neighbor `nC` values are known.
pub(crate) const MAX_COEFF_TOKEN_LEN_4X4: [[u8; 4]; 17] = compute_max_coeff_token_len_4x4();

const fn fnv1a_u64(mut h: u64, v: u64) -> u64 {
    let mut i = 0;
    while i < 8 {
        h ^= (v >> (i * 8)) & 0xFF;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        i += 1;
    }
    h
}

const fn compute_fingerprint() -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    h = fnv1a_u64(h, MAX_DIMENSION as u64);
    h = fnv1a_u64(h, MAX_MB_WIDTH as u64);
    h = fnv1a_u64(h, MAX_MB_HEIGHT as u64);
    h = fnv1a_u64(h, MAX_SLICES as u64);
    h = fnv1a_u64(h, MIN_QP as u64);
    h = fnv1a_u64(h, MAX_QP as u64);
    h = fnv1a_u64(h, MAX_FPS as u64);
    h = fnv1a_u64(h, MAX_SEARCH_RANGE_PX as u64);
    h = fnv1a_u64(h, MAX_CAVLC_ABS_LEVEL as u64);
    h = fnv1a_u64(h, MAX_MB_LAYER_BITS as u64);
    h = fnv1a_u64(h, MAX_MB_HEADER_BITS as u64);
    h = fnv1a_u64(h, IPCM_MB_BYTES as u64);
    h = fnv1a_u64(h, PROJ_BANDS as u64);
    h = fnv1a_u64(h, MIN_MV_X_PX as u64);
    h = fnv1a_u64(h, MAX_MV_X_PX as u64);
    h = fnv1a_u64(h, MIN_MV_Y_PX as u64);
    h = fnv1a_u64(h, MAX_MV_Y_PX as u64);
    h = fnv1a_u64(h, LOG2_MAX_MV_LEN_HORIZ as u64);
    h = fnv1a_u64(h, LOG2_MAX_MV_LEN_VERT as u64);

    let mut i = 0;
    while i < ZIGZAG_4X4.len() {
        h = fnv1a_u64(h, ZIGZAG_4X4[i] as u64);
        i += 1;
    }
    i = 0;
    while i < LUMA_4X4_BLOCK_XY.len() {
        h = fnv1a_u64(h, LUMA_4X4_BLOCK_XY[i].0 as u64);
        h = fnv1a_u64(h, LUMA_4X4_BLOCK_XY[i].1 as u64);
        i += 1;
    }
    i = 0;
    while i < CHROMA_QP_TABLE.len() {
        h = fnv1a_u64(h, CHROMA_QP_TABLE[i] as u64);
        i += 1;
    }
    i = 0;
    while i < LEVEL_SCALE.len() {
        let mut j = 0;
        while j < LEVEL_SCALE[i].len() {
            h = fnv1a_u64(h, LEVEL_SCALE[i][j] as u64);
            h = fnv1a_u64(h, QUANT_MF[i][j] as u64);
            j += 1;
        }
        i += 1;
    }
    i = 0;
    while i < POS_CLASS_4X4.len() {
        h = fnv1a_u64(h, POS_CLASS_4X4[i] as u64);
        i += 1;
    }
    i = 0;
    while i < INTER_CBP_TO_CODENUM.len() {
        h = fnv1a_u64(h, INTER_CBP_TO_CODENUM[i] as u64);
        i += 1;
    }
    i = 0;
    while i < COEFF_TOKEN_VLC.len() {
        let mut j = 0;
        while j < COEFF_TOKEN_VLC[i].len() {
            let mut k = 0;
            while k < COEFF_TOKEN_VLC[i][j].len() {
                let (c, l) = COEFF_TOKEN_VLC[i][j][k];
                h = fnv1a_u64(h, ((c as u64) << 8) | (l as u64));
                k += 1;
            }
            j += 1;
        }
        i += 1;
    }
    i = 0;
    while i < TOTAL_ZEROS_4X4.len() {
        let mut j = 0;
        while j < TOTAL_ZEROS_4X4[i].len() {
            let (c, l) = TOTAL_ZEROS_4X4[i][j];
            h = fnv1a_u64(h, ((c as u64) << 8) | (l as u64));
            j += 1;
        }
        i += 1;
    }
    i = 0;
    while i < TOTAL_ZEROS_CHROMA_DC.len() {
        let mut j = 0;
        while j < TOTAL_ZEROS_CHROMA_DC[i].len() {
            let (c, l) = TOTAL_ZEROS_CHROMA_DC[i][j];
            h = fnv1a_u64(h, ((c as u64) << 8) | (l as u64));
            j += 1;
        }
        i += 1;
    }
    i = 0;
    while i < RUN_BEFORE.len() {
        let mut j = 0;
        while j < RUN_BEFORE[i].len() {
            let (c, l) = RUN_BEFORE[i][j];
            h = fnv1a_u64(h, ((c as u64) << 8) | (l as u64));
            j += 1;
        }
        i += 1;
    }
    i = 0;
    while i < MAX_COEFF_TOKEN_LEN_4X4.len() {
        let mut j = 0;
        while j < MAX_COEFF_TOKEN_LEN_4X4[i].len() {
            h = fnv1a_u64(h, MAX_COEFF_TOKEN_LEN_4X4[i][j] as u64);
            j += 1;
        }
        i += 1;
    }
    h
}

/// Compile-time FNV-1a fingerprint over every shared table and constant emitted
/// into `$OUT_DIR/nano_h264_tables.cuh`, checked on CUDA context creation so
/// Rust and CUDA can never drift out of sync.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) const FINGERPRINT: u64 = compute_fingerprint();
