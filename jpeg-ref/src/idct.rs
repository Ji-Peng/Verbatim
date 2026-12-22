//! Dequantization and the libjpeg "islow" accurate integer 8x8 inverse DCT (`jidctint.c`).
//!
//! Every fixed-point constant, intermediate bit width, rounding offset, and arithmetic right shift
//! matches IJG libjpeg / libjpeg-turbo `jpeg_idct_islow` (`CONST_BITS = 13`, `PASS1_BITS = 2`).
//!
//! # Bit-width analysis (for 8-bit baseline JPEG)
//!
//! - Input quantized coefficient `q[z]`: signed 12-bit (`[-2047, 2047]`, nominal `[-1024, 1023]`).
//! - Quantization factor `Q[z]`: unsigned 8-bit (`[1, 255]`).
//! - Dequantized coefficient `d[i] = q[z] * Q[z]`:
//!   - Nominal valid image range: `[-8192, 8184]` (signed 14-bit).
//!   - Worst-case adversarial range: `[-521_985, 521_985]` (signed 20-bit).
//! - Fixed-point multipliers (`CONST_BITS = 13`): up to `FIX_3_072711026 = 25172` (unsigned 15-bit,
//!   signed 16-bit when negated).
//! - Pass 1 (columns) pre-descale intermediates:
//!   - Sum of up to 4 inputs `<= 4 * |d|`, multiplied by constants up to `25172`:
//!   - Nominal: bounded within ~signed 29-bit (fits comfortably in `i32`).
//!   - Worst-case: bounded within ~signed 37-bit (held in `i64` here so overflow is impossible).
//! - Pass 1 output `ws[i] = descale(x, 11)`:
//!   - Nominal: bounded within `[-16384, 16383]` (signed 15-bit; fits in `i16` as in SIMD).
//!   - Worst-case: signed 26-bit (`i32` / `i64`).
//! - Pass 2 (rows) pre-descale intermediates:
//!   - Multiplied by constants up to `25172` (15-bit) -> nominal ~signed 31-bit (fits in `i32`).
//!   - Worst-case: ~signed 43-bit (held in `i64`).
//! - Pass 2 output: `descale(x, 18) + 128`, clamped to `[0, 255]` (`u8`).

/// Maps zig-zag index `z` (`0..64`) to natural row-major 8x8 index `row * 8 + col`.
pub const ZIGZAG_TO_NATURAL: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// Fixed-point fractional bits for Loeffler-Ligtenberg-Moschytz IDCT constants.
pub const CONST_BITS: u32 = 13;
/// Extra fractional precision bits retained between column pass and row pass.
pub const PASS1_BITS: u32 = 2;

/// Fixed-point constants `round(c * 2^13)` identical to libjpeg `jidctint.c` and `jidctred.c`.
pub const FIX_0_211164243: i64 = 1730;
pub const FIX_0_298631336: i64 = 2446;
pub const FIX_0_390180644: i64 = 3196;
pub const FIX_0_509795579: i64 = 4176;
pub const FIX_0_541196100: i64 = 4433;
pub const FIX_0_601344887: i64 = 4926;
pub const FIX_0_765366865: i64 = 6270;
pub const FIX_0_899976223: i64 = 7373;
pub const FIX_1_061594337: i64 = 8697;
pub const FIX_1_175875602: i64 = 9633;
pub const FIX_1_451774981: i64 = 11893;
pub const FIX_1_501321110: i64 = 12299;
pub const FIX_1_847759065: i64 = 15137;
pub const FIX_1_961570560: i64 = 16069;
pub const FIX_2_053119869: i64 = 16819;
pub const FIX_2_172734803: i64 = 17799;
pub const FIX_2_562915447: i64 = 20995;
pub const FIX_3_072711026: i64 = 25172;

/// Rounding arithmetic right shift matching libjpeg's `DESCALE(x, n)`:
/// `(x + (1 << (n - 1))) >> n`.
#[inline]
pub fn descale(x: i64, n: u32) -> i64 {
    (x + (1i64 << (n - 1))) >> n
}

/// Level-shift by `+128` (`CENTERJSAMPLE`) and clamp to `[0, 255]`.
#[inline]
pub fn level_shift_and_clamp(x: i64) -> u8 {
    (x + 128).clamp(0, 255) as u8
}

/// Dequantize a zig-zag quantized block into natural 8x8 row-major order.
///
/// Output bit width: signed 20-bit worst-case (`|coeffs| <= 2047`, `dqt <= 255`),
/// signed 14-bit for valid 8-bit JPEG images.
pub fn dequantize_block(coeffs_zigzag: &[i16; 64], dqt_zigzag: &[u16; 64]) -> [i32; 64] {
    let mut out = [0i32; 64];
    for z in 0..64 {
        let nat = ZIGZAG_TO_NATURAL[z];
        out[nat] = (coeffs_zigzag[z] as i32) * (dqt_zigzag[z] as i32);
    }
    out
}

/// One-dimensional 8-point Loeffler-Ligtenberg-Moschytz IDCT butterfly matching `jidctint.c`.
///
/// Returns `[y0, y1, y2, y3, y4, y5, y6, y7]` scaled by `2^CONST_BITS` (before `DESCALE`).
///
/// Intermediate bit widths (relative to input magnitude `M`):
/// - `z1`, `tmp2`, `tmp3`: up to `3.696 * M * 2^13` (~`M * 30274`, +15 bits over `M`).
/// - `tmp0`, `tmp1`: up to `2 * M * 2^13` (+14 bits over `M`).
/// - `tmp10..tmp13`: up to `5.696 * M * 2^13` (+16 bits over `M`).
/// - `z5`: up to `4 * M * 9633` (~`M * 38532`, +16 bits over `M`).
/// - `t0..t3`: up to `~5.8 * M * 2^13` (+16 bits over `M`).
/// - Outputs `y0..y7`: up to `~11.5 * M * 2^13` (+17 bits over `M`).
#[inline]
fn idct_1d_islow(x: [i64; 8]) -> [i64; 8] {
    // --- Even part ---
    // Input indices 0, 2, 4, 6.
    let z2 = x[2];
    let z3 = x[6];
    let z1 = (z2 + z3) * FIX_0_541196100;
    let tmp2 = z1 + z3 * (-FIX_1_847759065);
    let tmp3 = z1 + z2 * FIX_0_765366865;

    let tmp0 = (x[0] + x[4]) << CONST_BITS;
    let tmp1 = (x[0] - x[4]) << CONST_BITS;

    let tmp10 = tmp0 + tmp3;
    let tmp13 = tmp0 - tmp3;
    let tmp11 = tmp1 + tmp2;
    let tmp12 = tmp1 - tmp2;

    // --- Odd part ---
    // Input indices 7, 5, 3, 1.
    let o0 = x[7];
    let o1 = x[5];
    let o2 = x[3];
    let o3 = x[1];

    let z1 = o0 + o3;
    let z2 = o1 + o2;
    let z3 = o0 + o2;
    let z4 = o1 + o3;
    let z5 = (z3 + z4) * FIX_1_175875602;

    let mut t0 = o0 * FIX_0_298631336;
    let mut t1 = o1 * FIX_2_053119869;
    let mut t2 = o2 * FIX_3_072711026;
    let mut t3 = o3 * FIX_1_501321110;

    let z1 = z1 * (-FIX_0_899976223);
    let z2 = z2 * (-FIX_2_562915447);
    let z3 = z3 * (-FIX_1_961570560) + z5;
    let z4 = z4 * (-FIX_0_390180644) + z5;

    t0 += z1 + z3;
    t1 += z2 + z4;
    t2 += z2 + z3;
    t3 += z1 + z4;

    // --- Final butterfly ---
    [
        tmp10 + t3, // y0
        tmp11 + t2, // y1
        tmp12 + t1, // y2
        tmp13 + t0, // y3
        tmp13 - t0, // y4
        tmp12 - t1, // y5
        tmp11 - t2, // y6
        tmp10 - t3, // y7
    ]
}

/// Run the 2D libjpeg `islow` integer inverse DCT on a dequantized 8x8 block (row-major),
/// producing 8x8 clamped `u8` spatial samples (row-major, with `+128` level shift applied).
pub fn idct_islow(dequant: &[i32; 64]) -> [u8; 64] {
    // Workspace after Pass 1 (columns). Scale factor relative to final pixels is 2^(PASS1_BITS + 3) = 32.
    // Nominal range: signed 15-bit ([-16384, 16383]).
    let mut workspace = [0i64; 64];

    // Pass 1: process columns (descale by CONST_BITS - PASS1_BITS = 11).
    const PASS1_SHIFT: u32 = CONST_BITS - PASS1_BITS; // 11
    for col in 0..8 {
        let col_in = [
            dequant[col] as i64,
            dequant[8 + col] as i64,
            dequant[16 + col] as i64,
            dequant[24 + col] as i64,
            dequant[32 + col] as i64,
            dequant[40 + col] as i64,
            dequant[48 + col] as i64,
            dequant[56 + col] as i64,
        ];
        let col_out = idct_1d_islow(col_in);
        for row in 0..8 {
            workspace[row * 8 + col] = descale(col_out[row], PASS1_SHIFT);
        }
    }

    // Pass 2: process rows (descale by CONST_BITS + PASS1_BITS + 3 = 18),
    // then add +128 level shift and range-limit to [0, 255].
    const PASS2_SHIFT: u32 = CONST_BITS + PASS1_BITS + 3; // 18
    let mut out = [0u8; 64];
    for row in 0..8 {
        let base = row * 8;
        let row_in = [
            workspace[base],
            workspace[base + 1],
            workspace[base + 2],
            workspace[base + 3],
            workspace[base + 4],
            workspace[base + 5],
            workspace[base + 6],
            workspace[base + 7],
        ];
        let row_out = idct_1d_islow(row_in);
        for col in 0..8 {
            let val = descale(row_out[col], PASS2_SHIFT);
            out[base + col] = level_shift_and_clamp(val);
        }
    }

    out
}

/// Combined dequantize + `islow` IDCT on a zig-zag quantized block.
pub fn dequantize_and_idct(coeffs_zigzag: &[i16; 64], dqt_zigzag: &[u16; 64]) -> [u8; 64] {
    let dequant = dequantize_block(coeffs_zigzag, dqt_zigzag);
    idct_islow(&dequant)
}

/// One-dimensional 8-to-4 reduced inverse DCT matching libjpeg-turbo `jidctred.c` (`jpeg_idct_4x4`).
///
/// Computes pairwise averages of the 8-point IDCT basis scaled by `2^(CONST_BITS + 1)` before
/// `DESCALE`. Reads `x[0], x[1], x[2], x[3], x[5], x[6], x[7]`; `x[4]` is identically zero in
/// the pairwise-averaged basis and is never accessed.
#[inline]
fn idct_1d_4x4(x: [i64; 8]) -> [i64; 4] {
    // --- Even part (x[0], x[2], x[6]; x[4] drops out) ---
    let tmp0 = x[0] << (CONST_BITS + 1);
    let tmp2 = x[2] * FIX_1_847759065 + x[6] * (-FIX_0_765366865);
    let tmp10 = tmp0 + tmp2;
    let tmp12 = tmp0 - tmp2;

    // --- Odd part (x[7], x[5], x[3], x[1]) ---
    let z1 = x[7];
    let z2 = x[5];
    let z3 = x[3];
    let z4 = x[1];

    let tmp0_odd = z1 * (-FIX_0_211164243)
        + z2 * FIX_1_451774981
        + z3 * (-FIX_2_172734803)
        + z4 * FIX_1_061594337;
    let tmp2_odd = z1 * (-FIX_0_509795579)
        + z2 * (-FIX_0_601344887)
        + z3 * FIX_0_899976223
        + z4 * FIX_2_562915447;

    // --- Final butterfly ---
    [
        tmp10 + tmp2_odd, // y0
        tmp12 + tmp0_odd, // y1
        tmp12 - tmp0_odd, // y2
        tmp10 - tmp2_odd, // y3
    ]
}

/// Run the 2D libjpeg-turbo `jpeg_idct_4x4` (`jidctred.c`) reduced inverse DCT on a dequantized
/// 8x8 block (row-major), producing a 4x4 tile of clamped `u8` spatial samples (row-major, with
/// `+128` level shift applied).
///
/// Only the 49 coefficients with `row != 4` and `col != 4` affect the output: row 4 is unused in
/// Pass 1 (columns), and column 4 is skipped in Pass 1 because it is unused in Pass 2 (rows).
/// Pass 1 shifts by `CONST_BITS - PASS1_BITS + 1 = 12`; Pass 2 shifts by
/// `CONST_BITS + PASS1_BITS + 3 + 1 = 19`. Output clamping matches `level_shift_and_clamp`
/// (identical to libjpeg's `sample_range_limit` table on `[-384, 383]` and to libjpeg-turbo's
/// SIMD `packuswb` saturation across the full range).
pub fn idct_4x4(dequant: &[i32; 64]) -> [u8; 16] {
    // Workspace after Pass 1 (4 rows x 8 cols; column 4 is left unused).
    let mut workspace = [0i64; 32];

    // Pass 1: process columns 0..8 excluding column 4 (descale by CONST_BITS - PASS1_BITS + 1 = 12).
    const PASS1_SHIFT: u32 = CONST_BITS - PASS1_BITS + 1; // 12
    for col in 0..8 {
        if col == 4 {
            continue;
        }
        let col_in = [
            dequant[col] as i64,
            dequant[8 + col] as i64,
            dequant[16 + col] as i64,
            dequant[24 + col] as i64,
            0, // dequant[32 + col] is unused
            dequant[40 + col] as i64,
            dequant[48 + col] as i64,
            dequant[56 + col] as i64,
        ];
        let col_out = idct_1d_4x4(col_in);
        for row in 0..4 {
            workspace[row * 8 + col] = descale(col_out[row], PASS1_SHIFT);
        }
    }

    // Pass 2: process the 4 workspace rows (descale by CONST_BITS + PASS1_BITS + 3 + 1 = 19),
    // then add +128 level shift and clamp to [0, 255].
    const PASS2_SHIFT: u32 = CONST_BITS + PASS1_BITS + 3 + 1; // 19
    let mut out = [0u8; 16];
    for row in 0..4 {
        let base = row * 8;
        let row_in = [
            workspace[base],
            workspace[base + 1],
            workspace[base + 2],
            workspace[base + 3],
            0, // workspace[base + 4] is unused
            workspace[base + 5],
            workspace[base + 6],
            workspace[base + 7],
        ];
        let row_out = idct_1d_4x4(row_in);
        for col in 0..4 {
            let val = descale(row_out[col], PASS2_SHIFT);
            out[row * 4 + col] = level_shift_and_clamp(val);
        }
    }

    out
}

/// Combined dequantize + `jpeg_idct_4x4` on a zig-zag quantized block, producing a 4x4 sample tile.
pub fn dequantize_and_idct_4x4(coeffs_zigzag: &[i16; 64], dqt_zigzag: &[u16; 64]) -> [u8; 16] {
    let dequant = dequantize_block(coeffs_zigzag, dqt_zigzag);
    idct_4x4(&dequant)
}

/// `jidctred.c` constant `round(sqrt(2) * (c1 - c3 + c5 - c7) * 2^13)` (`jpeg_idct_2x2`, `c_k =
/// cos(k pi / 16)`); it multiplies `x[7]` with a minus sign.
pub const FIX_0_720959822: i64 = 5906;
/// `jidctred.c` constant `round(sqrt(2) * (-c1 + c3 + c5 + c7) * 2^13)` (`jpeg_idct_2x2`).
pub const FIX_0_850430095: i64 = 6967;
/// `jidctred.c` constant `round(sqrt(2) * (c1 - c3 + c5 + c7) * 2^13)` (`jpeg_idct_2x2`); it
/// multiplies `x[3]` with a minus sign.
pub const FIX_1_272758580: i64 = 10426;
/// `jidctred.c` constant `round(sqrt(2) * (c1 + c3 + c5 + c7) * 2^13)` (`jpeg_idct_2x2`).
pub const FIX_3_624509785: i64 = 29692;

/// One-dimensional 8-to-2 reduced inverse DCT of libjpeg-turbo `jidctred.c` (`jpeg_idct_2x2`)
/// before `DESCALE`: `[tmp10 + tmp0, tmp10 - tmp0]` with `tmp10 = x[0] << (CONST_BITS + 2)` and
/// `tmp0 = 29692 x[1] - 10426 x[3] + 6967 x[5] - 5906 x[7]`. Reads only `x[0], x[1], x[3], x[5],
/// x[7]` (the even terms `x[2], x[4], x[6]` cancel in the averages over four samples).
#[inline]
pub fn idct_1d_2x2(x: [i64; 8]) -> [i64; 2] {
    let tmp10 = x[0] << (CONST_BITS + 2);
    let tmp0 = x[7] * (-FIX_0_720959822)
        + x[5] * FIX_0_850430095
        + x[3] * (-FIX_1_272758580)
        + x[1] * FIX_3_624509785;
    [tmp10 + tmp0, tmp10 - tmp0]
}

/// The 2-D libjpeg-turbo `jpeg_idct_2x2` (`jidctred.c`, `djpeg -scale 1/4`) on a dequantized 8x8
/// block (row-major): a 2x2 tile of clamped `u8` samples (row-major, level shift `+128`).
///
/// Pass 1 runs on columns `0, 1, 3, 5, 7` (reading rows `0, 1, 3, 5, 7`) and shifts by
/// `CONST_BITS - PASS1_BITS + 2 = 13`; Pass 2 runs on the two workspace rows and shifts by
/// `CONST_BITS + PASS1_BITS + 3 + 2 = 20`. libjpeg's shortcuts for all-zero AC terms
/// (`dc << PASS1_BITS` in Pass 1, `DESCALE(ws[0], PASS1_BITS + 3)` in Pass 2) give the same
/// values as the general formulas, so they need no separate case. Only the 25 coefficients
/// with row and column in `{0, 1, 3, 5, 7}` affect the output. Clamping is
/// [`level_shift_and_clamp`], as for [`idct_4x4`].
pub fn idct_2x2(dequant: &[i32; 64]) -> [u8; 4] {
    const PASS1_SHIFT: u32 = CONST_BITS - PASS1_BITS + 2; // 13
    const PASS2_SHIFT: u32 = CONST_BITS + PASS1_BITS + 3 + 2; // 20
    let mut ws = [0i64; 16];
    for col in [0usize, 1, 3, 5, 7] {
        let x: [i64; 8] = std::array::from_fn(|row| dequant[row * 8 + col] as i64);
        let y = idct_1d_2x2(x);
        ws[col] = descale(y[0], PASS1_SHIFT);
        ws[8 + col] = descale(y[1], PASS1_SHIFT);
    }
    let mut out = [0u8; 4];
    for row in 0..2 {
        let x: [i64; 8] = std::array::from_fn(|col| ws[row * 8 + col]);
        let y = idct_1d_2x2(x);
        out[row * 2] = level_shift_and_clamp(descale(y[0], PASS2_SHIFT));
        out[row * 2 + 1] = level_shift_and_clamp(descale(y[1], PASS2_SHIFT));
    }
    out
}

/// libjpeg-turbo `jpeg_idct_1x1` (`djpeg -scale 1/8`): the single sample
/// `clamp(DESCALE(dc, 3) + 128)` of a block whose dequantized DC coefficient is `dc` (no other
/// coefficient is read).
pub fn idct_1x1(dc: i32) -> u8 {
    level_shift_and_clamp(descale(dc as i64, 3))
}

/// Combined dequantize + `jpeg_idct_2x2` on a zig-zag quantized block, producing a 2x2 tile.
pub fn dequantize_and_idct_2x2(coeffs_zigzag: &[i16; 64], dqt_zigzag: &[u16; 64]) -> [u8; 4] {
    idct_2x2(&dequantize_block(coeffs_zigzag, dqt_zigzag))
}

/// Combined dequantize + `jpeg_idct_1x1` on a zig-zag quantized block (DC only).
pub fn dequantize_and_idct_1x1(coeffs_zigzag: &[i16; 64], dqt_zigzag: &[u16; 64]) -> u8 {
    idct_1x1(coeffs_zigzag[0] as i32 * dqt_zigzag[0] as i32)
}
