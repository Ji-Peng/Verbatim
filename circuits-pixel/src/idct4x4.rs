//! Bit-exact 8x8-to-4x4 reduced inverse DCT circuit matching `jpeg_ref::idct::idct_4x4`
//! (`libjpeg-turbo` `jidctred.c`, `CONST_BITS = 13`, `PASS1_BITS = 2`).
//!
//! # Exact Algebraic Factorization
//!
//! Every 1-D 8-to-4 pass evaluates the exact integer matrix of `jidctred.c` (`jpeg_idct_4x4`),
//! reading `x[0], x[1], x[2], x[3], x[5], x[6], x[7]` (`x[4]` is identically zero in the
//! pairwise-averaged basis and never read):
//!
//! - **Even half (`x[0], x[2], x[6]`)**:
//!   - `x0_b = x[0]` in Pass 1; `x0_b = x[0] + 4112` in Pass 2 (folding `(1 << 18) + (128 << 19) =
//!     4112 << 14` directly into `x[0]` before shifting).
//!   - `x0_sh = (x0_b << 14) + bias_e`, where `bias_e = 1 << 11 = 2048` in Pass 1 (set directly
//!     on bit 11 of the zero-padded low bits at **0 ANDs**) and `0` in Pass 2.
//!   - `tmp2 = 15137 * x[2] - 6270 * x[6]` via a single carry-save [`BitHeap`].
//!   - `(e0, e1) = butterfly_signed(x0_sh, tmp2)` (`e0 = x0_sh + tmp2`, `e1 = x0_sh - tmp2`).
//!
//! - **MCM-shared odd half (`x[1], x[3], x[5], x[7]`)**:
//!   Sharing two cheap auxiliary multiples `u63 = (x[3] << 6) - x[3]` and `u3 = (x[5] << 2) - x[5]`
//!   across both odd outputs cuts 6 CSD terms per 1-D pass (66 terms per 2-D block):
//!   - `o0 = 20995*x[1] + (x[3] << 13) - 13*u63 - 1984*u3 + 1026*x[5] - 4176*x[7]`
//!     (`= 20995*x[1] + 7373*x[3] - 4926*x[5] - 4176*x[7]`)
//!   - `o1 =  8697*x[1] - 250*u63 - 2049*x[3] + 3964*u3 + x[5] - 1730*x[7]`
//!     (`=  8697*x[1] - 17799*x[3] + 11893*x[5] - 1730*x[7]`)
//!
//! - **Final butterfly + integrated rounding shift**:
//!   Two [`butterfly_signed`] calls sharing bit-0 carries and dropping the low 12 bits in Pass 1
//!   (`descale(..., 12)`) and the low 19 bits in Pass 2 (`descale(..., 19) + 128`).
//!
//! - **2-D pass structure**:
//!   Pass 1 runs on the 7 active columns `col in {0, 1, 2, 3, 5, 6, 7}` (skipping column 4),
//!   materializes the 28 workspace entries via [`IDCT_WS_MAT_THRESHOLD`], and Pass 2 runs on the
//!   4 workspace rows followed by [`clamp_signed_to_u8`] on the 16 spatial outputs.

use crate::arith::{BitHeap, bits_needed_signed, butterfly_signed, clamp_signed_to_u8, shl};
use crate::idct::IDCT_WS_MAT_THRESHOLD;
use crate::{BitExpr, CircuitEnv};
use jpeg_ref::idct::{
    CONST_BITS, FIX_0_211164243, FIX_0_509795579, FIX_0_601344887, FIX_0_765366865,
    FIX_0_899976223, FIX_1_061594337, FIX_1_451774981, FIX_1_847759065, FIX_2_172734803,
    FIX_2_562915447,
};

/// One 1-D 8-to-4 `jpeg_idct_4x4` pass with integrated rounding shift (and Pass-2 `+128` level
/// shift), sized from exact per-input magnitude bounds `|x[i]| <= max_in[i]`.
///
/// `x[4]` is never read. Returns `(outputs, out_max)` where `|outputs[i]| <= out_max[i]`:
/// - When `is_pass2 == false` (Pass 1, columns): computes `descale(idct_1d_4x4(x)[i], 12)`.
/// - When `is_pass2 == true` (Pass 2, rows): computes `descale(idct_1d_4x4(x)[i], 19) + 128`.
pub fn idct_4x4_1d_pass_bounded(
    env: &mut CircuitEnv<'_>,
    x: &[Vec<BitExpr>; 8],
    max_in: &[i128; 8],
    is_pass2: bool,
) -> ([Vec<BitExpr>; 4], [i128; 4]) {
    let bias_14: i128 = if is_pass2 { 4_112 } else { 0 };
    let bias_e: i128 = if is_pass2 { 0 } else { 2_048 };
    let bias_tot: i128 = (bias_14 << 14) + bias_e;
    let final_shift: usize = if is_pass2 { 19 } else { 12 };

    // ==================== EVEN HALF (x[0], x[2], x[6]) ====================
    let x0_b = if is_pass2 {
        let w = bits_needed_signed(-max_in[0] + bias_14, max_in[0] + bias_14).max(x[0].len());
        let mut h = BitHeap::new(w);
        h.add_signed_shifted(env, &x[0], 0);
        h.add_const(bias_14);
        h.reduce(env)
    } else {
        x[0].clone()
    };

    let mut x0_sh = shl(env, &x0_b, (CONST_BITS + 1) as usize);
    if !is_pass2 {
        // Low 14 bits of `x0_b << 14` are compile-time zero, so setting bit 11 adds +2048 at 0 ANDs.
        x0_sh[11] = env.one();
    }

    let m_tmp2 = (FIX_1_847759065 as i128) * max_in[2] + (FIX_0_765366865 as i128) * max_in[6];
    let tmp2_w = bits_needed_signed(-m_tmp2, m_tmp2);
    let mut h_tmp2 = BitHeap::new(tmp2_w);
    h_tmp2.add_signed_const_mul(env, &x[2], FIX_1_847759065);
    h_tmp2.add_signed_const_mul(env, &x[6], -FIX_0_765366865);
    let tmp2 = h_tmp2.reduce(env);

    let m_e = 16_384 * max_in[0] + m_tmp2;
    let e_w = bits_needed_signed(-m_e + bias_tot, m_e + bias_tot)
        .max(x0_sh.len())
        .max(tmp2.len());
    let (e0, e1) = butterfly_signed(env, &x0_sh, &tmp2, e_w, 0);

    // ==================== MCM-SHARED ODD HALF (x[1], x[3], x[5], x[7]) ====================
    // u63 = 63 * x[3] = (x[3] << 6) - x[3].
    let u63_w = bits_needed_signed(-63 * max_in[3], 63 * max_in[3]).max(x[3].len());
    let mut h_u63 = BitHeap::new(u63_w);
    h_u63.add_signed_shifted(env, &x[3], 6);
    h_u63.sub_signed_shifted(env, &x[3], 0);
    let u63 = h_u63.reduce(env);

    // u3 = 3 * x[5] = (x[5] << 2) - x[5].
    let u3_w = bits_needed_signed(-3 * max_in[5], 3 * max_in[5]).max(x[5].len());
    let mut h_u3 = BitHeap::new(u3_w);
    h_u3.add_signed_shifted(env, &x[5], 2);
    h_u3.sub_signed_shifted(env, &x[5], 0);
    let u3 = h_u3.reduce(env);

    // o0 = 20995*x[1] + 7373*x[3] - 4926*x[5] - 4176*x[7]
    //    = 20995*x[1] + (x[3] << 13) - 13*u63 - 1984*u3 + 1026*x[5] - 4176*x[7].
    let m_o0 = (FIX_2_562915447 as i128) * max_in[1]
        + (FIX_0_899976223 as i128) * max_in[3]
        + (FIX_0_601344887 as i128) * max_in[5]
        + (FIX_0_509795579 as i128) * max_in[7];
    let mut h_o0 = BitHeap::new(bits_needed_signed(-m_o0, m_o0));
    h_o0.add_signed_const_mul(env, &x[1], FIX_2_562915447);
    h_o0.add_signed_shifted(env, &x[3], 13);
    h_o0.add_signed_const_mul(env, &u63, -13);
    h_o0.add_signed_const_mul(env, &u3, -1_984);
    h_o0.add_signed_const_mul(env, &x[5], 1_026);
    h_o0.add_signed_const_mul(env, &x[7], -FIX_0_509795579);
    let o0 = h_o0.reduce(env);

    // o1 = 8697*x[1] - 17799*x[3] + 11893*x[5] - 1730*x[7]
    //    = 8697*x[1] - 250*u63 - 2049*x[3] + 3964*u3 + x[5] - 1730*x[7].
    let m_o1 = (FIX_1_061594337 as i128) * max_in[1]
        + (FIX_2_172734803 as i128) * max_in[3]
        + (FIX_1_451774981 as i128) * max_in[5]
        + (FIX_0_211164243 as i128) * max_in[7];
    let mut h_o1 = BitHeap::new(bits_needed_signed(-m_o1, m_o1));
    h_o1.add_signed_const_mul(env, &x[1], FIX_1_061594337);
    h_o1.add_signed_const_mul(env, &u63, -250);
    h_o1.add_signed_const_mul(env, &x[3], -2_049);
    h_o1.add_signed_const_mul(env, &u3, 3_964);
    h_o1.add_signed_shifted(env, &x[5], 0);
    h_o1.add_signed_const_mul(env, &x[7], -FIX_0_211164243);
    let o1 = h_o1.reduce(env);

    // ==================== FINAL BUTTERFLY + SHIFT ====================
    let min_y_w = if is_pass2 { final_shift + 9 } else { final_shift + 1 };
    let pair = |env: &mut CircuitEnv<'_>, ev: &[BitExpr], ov: &[BitExpr], m_y: i128| {
        let y_min = -m_y + bias_tot;
        let y_max = m_y + bias_tot;
        let y_w = bits_needed_signed(y_min, y_max)
            .max(ev.len())
            .max(ov.len())
            .max(min_y_w);
        let (a, b) = butterfly_signed(env, ev, ov, y_w, final_shift);
        let lo = y_min >> final_shift;
        let hi = y_max >> final_shift;
        (a, b, lo.abs().max(hi.abs()))
    };
    let (y0, y3, m0) = pair(env, &e0, &o0, m_e + m_o0);
    let (y1, y2, m1) = pair(env, &e1, &o1, m_e + m_o1);

    ([y0, y1, y2, y3], [m0, m1, m1, m0])
}

/// Full 8x8-to-4x4 2-D `jpeg_idct_4x4` circuit sized from exact per-entry magnitude bounds
/// `|dequant[i]| <= max_in[i]` (natural 8x8 order), bit-exact to `jpeg_ref::idct::idct_4x4`.
///
/// Only the 49 entries with `row != 4 && col != 4` are read (row 4 and column 4 may be empty).
pub fn idct_4x4_block_bounded(
    env: &mut CircuitEnv<'_>,
    dequant: &[Vec<BitExpr>; 64],
    max_in: &[i128; 64],
) -> [[BitExpr; 8]; 16] {
    // Pass 1: 7 active columns (skipping col == 4).
    let mut ws: [Vec<BitExpr>; 32] = std::array::from_fn(|_| Vec::new());
    let mut ws_max = [0i128; 32];
    for col in 0..8 {
        if col == 4 {
            continue;
        }
        let col_in: [Vec<BitExpr>; 8] = std::array::from_fn(|row| {
            if row == 4 {
                Vec::new()
            } else {
                dequant[row * 8 + col].clone()
            }
        });
        let col_max: [i128; 8] = std::array::from_fn(|row| if row == 4 { 0 } else { max_in[row * 8 + col] });
        let (col_out, col_out_max) = idct_4x4_1d_pass_bounded(env, &col_in, &col_max, false);
        for (row, (mut w, m)) in col_out.into_iter().zip(col_out_max).enumerate() {
            env.materialize_if_heavy(&mut w, IDCT_WS_MAT_THRESHOLD);
            ws[row * 8 + col] = w;
            ws_max[row * 8 + col] = m;
        }
    }

    // Pass 2: 4 rows + level shift + clamp to [0, 255].
    let mut out = [[env.zero(); 8]; 16];
    for row in 0..4 {
        let base = row * 8;
        let row_in: [Vec<BitExpr>; 8] = std::array::from_fn(|col| {
            if col == 4 {
                Vec::new()
            } else {
                ws[base + col].clone()
            }
        });
        let row_max: [i128; 8] = std::array::from_fn(|col| if col == 4 { 0 } else { ws_max[base + col] });
        let (row_out, _) = idct_4x4_1d_pass_bounded(env, &row_in, &row_max, true);
        for (col, val) in row_out.into_iter().enumerate() {
            out[row * 4 + col] = clamp_signed_to_u8(env, &val);
        }
    }

    out
}

/// Full 8x8-to-4x4 2-D `jpeg_idct_4x4` circuit for uniform `in_bits`-bit signed inputs,
/// bit-exact to `jpeg_ref::idct::idct_4x4`.
pub fn idct_4x4_block(
    env: &mut CircuitEnv<'_>,
    dequant: &[Vec<BitExpr>; 64],
    in_bits: usize,
) -> [[BitExpr; 8]; 16] {
    for (idx, c) in dequant.iter().enumerate() {
        if idx / 8 != 4 && idx % 8 != 4 {
            assert_eq!(c.len(), in_bits);
        }
    }
    let max_in = 1i128 << (in_bits - 1);
    idct_4x4_block_bounded(env, dequant, &[max_in; 64])
}
