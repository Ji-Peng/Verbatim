//! Bit-exact 8x8 `islow` inverse DCT circuit matching `jpeg_ref::idct::idct_islow`
//! (`CONST_BITS = 13`, `PASS1_BITS = 2`).
//!
//! # Exact Algebraic Factorization
//!
//! Every 1-D pass evaluates the exact integer matrix `M` of `jidctint.c` (`idct_1d_islow`),
//! separated into even (`x[0], x[2], x[4], x[6]`) and odd (`x[1], x[3], x[5], x[7]`) halves
//! combined by a final 4-pair butterfly `(E_i + O_i, E_i - O_i)`:
//!
//! - **Even half**:
//!   - `t0 = x[0] + x[4] + bias_13`, `t1 = x[0] - x[4] + bias_13`
//!     (Pass 2 folds the entire rounding + `+128` level shift `(1 << 17) + (128 << 18) = 4112 << 13`
//!     into `t0` and `t1` at minimal width).
//!   - `z1 = 4433 * (x[2] + x[6])`, computed via the 2-stage shift-and-add identity `4433 = 17 * 257 + 64`.
//!   - `tmp2 = z1 - 15137 * x[6]` (`4433*x[2] - 10704*x[6]`), `tmp3 = z1 + 6270 * x[2]` (`10703*x[2] + 4433*x[6]`).
//!   - `E0 = (t0 << 13) + tmp3 + bias_e`, `E3 = (t0 << 13) - tmp3 + bias_e`,
//!     `E1 = (t1 << 13) + tmp2 + bias_e`, `E2 = (t1 << 13) - tmp2 + bias_e`
//!     (Pass 1 folds its rounding offset `1 << 10 = 1024` into `bias_e`).
//!
//! - **Permuted Loeffler odd half**:
//!   Applying permutation `(x7, -x3, x5, x1)` to the odd inputs transforms the symmetric
//!   4x4 odd matrix into a lower-CSD-weight factorization with smaller intermediate magnitudes
//!   and powers-of-two trailing factors (verified algebraically on all four basis vectors):
//!   - `w1 = x[7] + x[1]`, `w2 = x[5] - x[3]`, `w3 = x[7] + x[5]`, `w4 = x[1] - x[3]`
//!   - `w5_q = 1609 * (w3 + w4)` (`w5 = w5_q << 2 = 6436 * (w3 + w4)`)
//!   - `w1m_q = -261 * w1` (`w1m = w1m_q << 4 = -4176 * w1`, only 3 CSD terms: `256 + 4 + 1`)
//!   - `w2m_q = 2463 * w2` (`w2m = w2m_q << 1 = 4926 * w2`)
//!   - `w3f = (w5_q << 2) + 3197 * w3` (`= 9633*w3 + 6436*w4`)
//!   - `w4f = (w5_q << 2) - 16069 * w4` (`= 6436*w3 - 9633*w4`, via `16069 = 63 * 255 + 4`)
//!   - `O3     = -16820 * x[7] + (w1m_q << 4) + w3f`
//!   - `-O1    =  -2448 * x[3] + (w2m_q << 1) + w4f` (via `2448 = 16 * 9 * 17`; negation swapped in butterfly)
//!   - `O2     = -12298 * x[5] + (w2m_q << 1) + w3f + x[1]` (`12298 = 16384 - 4096 + 8 + 2`, 4 CSD terms)
//!   - `O0     =  25172 * x[1] + (w1m_q << 4) + w4f + x[5]` (via `25172 = 4 * 7 * 899`)
//!
//! - **Final butterfly**:
//!   Four [`butterfly_signed`] calls sharing the bit-0 carry AND gate, dropping the low 11 bits
//!   in Pass 1 and low 18 bits in Pass 2 directly inside the butterfly.
//!
//! # Bit-Width Bounds (for arbitrary `in_bits`-bit signed inputs `|x| <= M = 2^{in_bits - 1}`)
//!
//! - Pass 1 pre-descale (`row L1 norm <= 61_214`): `|y| <= 61_214 * M + 1024`, fits in `in_bits + 16` signed bits.
//! - Pass 1 workspace `ws = descale(y, 11)`: `|ws| <= (61_214 * M + 1024) >> 11`, fits in `in_bits + 5` signed bits.
//! - Pass 2 pre-descale: `|y| <= 61_214 * M_ws + 33_685_504`, fits in `ws_bits + 16` signed bits.
//! - Pass 2 post-shift (`descale(y, 18) + 128`): fits in `ws_bits - 2` signed bits (`in_bits + 3`), then clamped to `[0, 255]` (`w - 1` ANDs).
//!
//! Standard configurations:
//! - [`IDCT_NOMINAL_BITS`] = 14 (`[-8192, 8191]`, valid 8-bit JPEG nominal bound from `jpeg-ref`)
//! - [`IDCT_I16_BITS`] = 16 (`[-32768, 32767]`, `libjpeg-turbo` SIMD `DCTELEM` width)
//! - [`IDCT_ADVERSARIAL_BITS`] = 20 (`[-524_288, 524_287]`, worst-case `12-bit signed * 8-bit unsigned`)

use crate::arith::{
    BitHeap, add_mod, bits_needed_signed, butterfly_signed, clamp_signed_to_u8, const_signed,
    naive_mul_const_signed, shr_arith, sign_extend, sub_mod,
};
use crate::{BitExpr, CircuitEnv};
use jpeg_ref::idct::{
    CONST_BITS, FIX_0_298631336, FIX_0_390180644, FIX_0_541196100, FIX_0_765366865,
    FIX_0_899976223, FIX_1_175875602, FIX_1_501321110, FIX_1_847759065, FIX_1_961570560,
    FIX_2_053119869, FIX_2_562915447, FIX_3_072711026,
};

/// Nominal valid 8-bit JPEG dequantized coefficient width (`[-8192, 8191]`).
pub const IDCT_NOMINAL_BITS: usize = 14;
/// Standard `i16` (`DCTELEM`) dequantized coefficient width (`[-32768, 32767]`).
pub const IDCT_I16_BITS: usize = 16;
/// Worst-case adversarial `12-bit signed * 8-bit unsigned` dequantized width (`[-524_288, 524_287]`).
pub const IDCT_ADVERSARIAL_BITS: usize = 20;

/// Exact intermediate bit widths for an `8x8` `islow` IDCT at a given `in_bits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdctWidths {
    pub in_bits: usize,
    pub max_in: i128,
    pub pass1_pre_bits: usize,
    pub ws_bits: usize,
    pub max_ws: i128,
    pub pass2_pre_bits: usize,
    pub pass2_out_bits: usize,
}

impl IdctWidths {
    /// Compute exact non-overflowing signed widths for arbitrary `in_bits`-bit two's-complement inputs.
    pub const fn for_input_bits(in_bits: usize) -> Self {
        let max_in = 1i128 << (in_bits - 1);
        let p1_min = -61_214 * max_in + 1024;
        let p1_max = 61_214 * max_in + 1024;
        let pass1_pre_bits = bits_needed_signed(p1_min, p1_max);
        let ws_min = p1_min >> 11;
        let ws_max = p1_max >> 11;
        let ws_bits = bits_needed_signed(ws_min, ws_max);
        let abs_ws_min = if ws_min < 0 { -ws_min } else { ws_min };
        let max_ws = if abs_ws_min > ws_max {
            abs_ws_min
        } else {
            ws_max
        };

        let p2_bias = (1i128 << 17) + (128i128 << 18); // 33_685_504 = 4112 << 13
        let p2_min = -61_214 * max_ws + p2_bias;
        let p2_max = 61_214 * max_ws + p2_bias;
        let pass2_pre_bits = bits_needed_signed(p2_min, p2_max);
        let pass2_out_bits = pass2_pre_bits - 18;

        Self {
            in_bits,
            max_in,
            pass1_pre_bits,
            ws_bits,
            max_ws,
            pass2_pre_bits,
            pass2_out_bits,
        }
    }
}

/// One 1-D 8-point `islow` IDCT pass with integrated rounding shift (and Pass-2 `+128` level
/// shift), sizing every intermediate from exact per-input magnitude bounds `|x[i]| <= max_in[i]`.
///
/// Returns `(outputs, out_max)` where `|outputs[i]| <= out_max[i]`:
/// - When `is_pass2 == false` (Pass 1, columns): computes `descale(idct_1d_islow(x)[i], 11)`.
/// - When `is_pass2 == true` (Pass 2, rows): computes `descale(idct_1d_islow(x)[i], 18) + 128`.
pub fn idct_1d_pass_bounded(
    env: &mut CircuitEnv<'_>,
    x: &[Vec<BitExpr>; 8],
    max_in: &[i128; 8],
    is_pass2: bool,
) -> ([Vec<BitExpr>; 8], [i128; 8]) {
    let bias_13: i128 = if is_pass2 { 4112 } else { 0 };
    let bias_e: i128 = if is_pass2 { 0 } else { 1024 };
    let bias_tot: i128 = (bias_13 << 13) + bias_e;
    let final_shift: usize = if is_pass2 { 18 } else { 11 };

    // ==================== EVEN HALF (x[0], x[2], x[4], x[6]) ====================
    let m_t01 = max_in[0] + max_in[4];
    let (t0, t1) = if is_pass2 {
        let x0b_w = bits_needed_signed(-max_in[0] + bias_13, max_in[0] + bias_13).max(x[0].len());
        let mut h_x0b = BitHeap::new(x0b_w);
        h_x0b.add_signed_shifted(env, &x[0], 0);
        h_x0b.add_const(bias_13);
        let x0_b = h_x0b.reduce(env);
        let t01_w = bits_needed_signed(-m_t01 + bias_13, m_t01 + bias_13)
            .max(x0_b.len())
            .max(x[4].len());
        butterfly_signed(env, &x0_b, &x[4], t01_w, 0)
    } else {
        let t01_w = bits_needed_signed(-m_t01, m_t01)
            .max(x[0].len())
            .max(x[4].len());
        butterfly_signed(env, &x[0], &x[4], t01_w, 0)
    };

    let m_z23 = max_in[2] + max_in[6];
    let z23_w = bits_needed_signed(-m_z23, m_z23);
    let mut h_z23 = BitHeap::new(z23_w);
    h_z23.add_signed_shifted(env, &x[2], 0);
    h_z23.add_signed_shifted(env, &x[6], 0);
    let z23 = h_z23.reduce(env);

    // z1 = 4433 * z23 via 4433 = 17 * 257 + 64.
    let u17_w = bits_needed_signed(-17 * m_z23, 17 * m_z23);
    let mut h_u17 = BitHeap::new(u17_w);
    h_u17.add_signed_shifted(env, &z23, 4);
    h_u17.add_signed_shifted(env, &z23, 0);
    let u17 = h_u17.reduce(env);

    let v4369_w = bits_needed_signed(-4_369 * m_z23, 4_369 * m_z23);
    let mut h_v4369 = BitHeap::new(v4369_w);
    h_v4369.add_signed_shifted(env, &u17, 8);
    h_v4369.add_signed_shifted(env, &u17, 0);
    let v4369 = h_v4369.reduce(env);

    let z1_w = bits_needed_signed(-4_433 * m_z23, 4_433 * m_z23);
    let mut h_z1 = BitHeap::new(z1_w);
    h_z1.add_signed_shifted(env, &v4369, 0);
    h_z1.add_signed_shifted(env, &z23, 6);
    let z1 = h_z1.reduce(env);

    // tmp2 = z1 - 15137 * x[6] = 4433*x[2] - 10704*x[6].
    // tmp3 = z1 + 6270 * x[2]  = 10703*x[2] + 4433*x[6].
    let m_tmp2 = 4_433 * max_in[2] + 10_704 * max_in[6];
    let tmp2_w = bits_needed_signed(-m_tmp2, m_tmp2);
    let mut h_tmp2 = BitHeap::new(tmp2_w);
    h_tmp2.add_signed_shifted(env, &z1, 0);
    h_tmp2.add_signed_const_mul(env, &x[6], -15_137);
    let tmp2 = h_tmp2.reduce(env);

    let m_tmp3 = 10_703 * max_in[2] + 4_433 * max_in[6];
    let tmp3_w = bits_needed_signed(-m_tmp3, m_tmp3);
    let mut h_tmp3 = BitHeap::new(tmp3_w);
    h_tmp3.add_signed_shifted(env, &z1, 0);
    h_tmp3.add_signed_const_mul(env, &x[2], 6_270);
    let tmp3 = h_tmp3.reduce(env);

    // E0..E3 = (t0/t1 << 13) +/- tmp3/tmp2 + bias_e.
    let m_e03 = 8_192 * m_t01 + m_tmp3;
    let e03_w = bits_needed_signed(-m_e03 + bias_tot, m_e03 + bias_tot);
    let mut h_e0 = BitHeap::new(e03_w);
    h_e0.add_signed_shifted(env, &t0, 13);
    h_e0.add_signed_shifted(env, &tmp3, 0);
    h_e0.add_const(bias_e);
    let e0 = h_e0.reduce(env);

    let mut h_e3 = BitHeap::new(e03_w);
    h_e3.add_signed_shifted(env, &t0, 13);
    h_e3.sub_signed_shifted(env, &tmp3, 0);
    h_e3.add_const(bias_e);
    let e3 = h_e3.reduce(env);

    let m_e12 = 8_192 * m_t01 + m_tmp2;
    let e12_w = bits_needed_signed(-m_e12 + bias_tot, m_e12 + bias_tot);
    let mut h_e1 = BitHeap::new(e12_w);
    h_e1.add_signed_shifted(env, &t1, 13);
    h_e1.add_signed_shifted(env, &tmp2, 0);
    h_e1.add_const(bias_e);
    let e1 = h_e1.reduce(env);

    let mut h_e2 = BitHeap::new(e12_w);
    h_e2.add_signed_shifted(env, &t1, 13);
    h_e2.sub_signed_shifted(env, &tmp2, 0);
    h_e2.add_const(bias_e);
    let e2 = h_e2.reduce(env);

    // ==================== PERMUTED LOEFFLER ODD HALF (x[1], x[3], x[5], x[7]) ====================
    let m_w1 = max_in[7] + max_in[1];
    let mut h_w1 = BitHeap::new(bits_needed_signed(-m_w1, m_w1));
    h_w1.add_signed_shifted(env, &x[7], 0);
    h_w1.add_signed_shifted(env, &x[1], 0);
    let w1 = h_w1.reduce(env);

    let m_w2 = max_in[5] + max_in[3];
    let mut h_w2 = BitHeap::new(bits_needed_signed(-m_w2, m_w2));
    h_w2.add_signed_shifted(env, &x[5], 0);
    h_w2.sub_signed_shifted(env, &x[3], 0);
    let w2 = h_w2.reduce(env);

    let m_w3 = max_in[7] + max_in[5];
    let mut h_w3 = BitHeap::new(bits_needed_signed(-m_w3, m_w3));
    h_w3.add_signed_shifted(env, &x[7], 0);
    h_w3.add_signed_shifted(env, &x[5], 0);
    let w3 = h_w3.reduce(env);

    let m_w4 = max_in[1] + max_in[3];
    let mut h_w4 = BitHeap::new(bits_needed_signed(-m_w4, m_w4));
    h_w4.add_signed_shifted(env, &x[1], 0);
    h_w4.sub_signed_shifted(env, &x[3], 0);
    let w4 = h_w4.reduce(env);

    let m_w5in = m_w3 + m_w4;
    let mut h_w5in = BitHeap::new(bits_needed_signed(-m_w5in, m_w5in));
    h_w5in.add_signed_shifted(env, &w3, 0);
    h_w5in.add_signed_shifted(env, &w4, 0);
    let w5_in = h_w5in.reduce(env);

    // w5_q = 1609 * w5_in (w5 = w5_q << 2 = 6436 * w5_in).
    let w5q_w = bits_needed_signed(-1_609 * m_w5in, 1_609 * m_w5in);
    let mut h_w5q = BitHeap::new(w5q_w);
    h_w5q.add_signed_const_mul(env, &w5_in, 1_609);
    let w5_q = h_w5q.reduce(env);

    // w1m_q = -261 * w1 (w1m = w1m_q << 4 = -4176 * w1; 261 = 256 + 4 + 1).
    let w1mq_w = bits_needed_signed(-261 * m_w1, 261 * m_w1);
    let mut h_w1mq = BitHeap::new(w1mq_w);
    h_w1mq.add_signed_const_mul(env, &w1, -261);
    let w1m_q = h_w1mq.reduce(env);

    // w2m_q = 2463 * w2 (w2m = w2m_q << 1 = 4926 * w2).
    let w2mq_w = bits_needed_signed(-2_463 * m_w2, 2_463 * m_w2);
    let mut h_w2mq = BitHeap::new(w2mq_w);
    h_w2mq.add_signed_const_mul(env, &w2, 2_463);
    let w2m_q = h_w2mq.reduce(env);

    // w3f = 9633*w3 + 6436*w4; w4f = 6436*w3 - 9633*w4.
    let m_w3f = 9_633 * m_w3 + 6_436 * m_w4;
    let mut h_w3f = BitHeap::new(bits_needed_signed(-m_w3f, m_w3f));
    h_w3f.add_signed_shifted(env, &w5_q, 2);
    h_w3f.add_signed_const_mul(env, &w3, 3_197);
    let w3f = h_w3f.reduce(env);

    // -16069 * w4 via u63 = 63 * w4 = (w4 << 6) - w4; -16069*w4 = -(u63 << 8) + u63 - (w4 << 2).
    let u63_w = bits_needed_signed(-63 * m_w4, 63 * m_w4);
    let mut h_u63 = BitHeap::new(u63_w);
    h_u63.add_signed_shifted(env, &w4, 6);
    h_u63.sub_signed_shifted(env, &w4, 0);
    let u63 = h_u63.reduce(env);

    let m_w4f = 6_436 * m_w3 + 9_633 * m_w4;
    let mut h_w4f = BitHeap::new(bits_needed_signed(-m_w4f, m_w4f));
    h_w4f.add_signed_shifted(env, &w5_q, 2);
    h_w4f.sub_signed_shifted(env, &u63, 8);
    h_w4f.add_signed_shifted(env, &u63, 0);
    h_w4f.sub_signed_shifted(env, &w4, 2);
    let w4f = h_w4f.reduce(env);

    // Exact odd-row L1 bounds:
    //   O0  =  11363*x1 +  9633*x3 +  6437*x5 +  2260*x7
    //   O1  =   9633*x1 -  2259*x3 - 11362*x5 -  6436*x7
    //   O2  =   6437*x1 - 11362*x3 +  2261*x5 +  9633*x7
    //   O3  =   2260*x1 -  6436*x3 +  9633*x5 - 11363*x7
    let m_o0 = 11_363 * max_in[1] + 9_633 * max_in[3] + 6_437 * max_in[5] + 2_260 * max_in[7];
    let m_o1 = 9_633 * max_in[1] + 2_259 * max_in[3] + 11_362 * max_in[5] + 6_436 * max_in[7];
    let m_o2 = 6_437 * max_in[1] + 11_362 * max_in[3] + 2_261 * max_in[5] + 9_633 * max_in[7];
    let m_o3 = 2_260 * max_in[1] + 6_436 * max_in[3] + 9_633 * max_in[5] + 11_363 * max_in[7];

    // O3 = -16820 * x[7] + (w1m_q << 4) + w3f.
    let mut h_o3 = BitHeap::new(bits_needed_signed(-m_o3, m_o3));
    h_o3.add_signed_const_mul(env, &x[7], -16_820);
    h_o3.add_signed_shifted(env, &w1m_q, 4);
    h_o3.add_signed_shifted(env, &w3f, 0);
    let o3 = h_o3.reduce(env);

    // -O1 = -2448 * x[3] + (w2m_q << 1) + w4f; 2448 = 16 * 9 * 17 -> u9 = 9*x[3], -(u9<<8) - (u9<<4).
    let u9_w = bits_needed_signed(-9 * max_in[3], 9 * max_in[3]);
    let mut h_u9 = BitHeap::new(u9_w);
    h_u9.add_signed_shifted(env, &x[3], 3);
    h_u9.add_signed_shifted(env, &x[3], 0);
    let u9 = h_u9.reduce(env);

    let mut h_neg_o1 = BitHeap::new(bits_needed_signed(-m_o1, m_o1));
    h_neg_o1.sub_signed_shifted(env, &u9, 8);
    h_neg_o1.sub_signed_shifted(env, &u9, 4);
    h_neg_o1.add_signed_shifted(env, &w2m_q, 1);
    h_neg_o1.add_signed_shifted(env, &w4f, 0);
    let neg_o1 = h_neg_o1.reduce(env);

    // O2 = -12298 * x[5] + (w2m_q << 1) + w3f + x[1].
    let mut h_o2 = BitHeap::new(bits_needed_signed(-m_o2, m_o2));
    h_o2.add_signed_const_mul(env, &x[5], -12_298);
    h_o2.add_signed_shifted(env, &w2m_q, 1);
    h_o2.add_signed_shifted(env, &w3f, 0);
    h_o2.add_signed_shifted(env, &x[1], 0);
    let o2 = h_o2.reduce(env);

    // O0 = 25172 * x[1] + (w1m_q << 4) + w4f + x[5]; 25172 = 4 * 7 * 899, 899 = 1024 - 128 + 4 - 1.
    let u7_w = bits_needed_signed(-7 * max_in[1], 7 * max_in[1]);
    let mut h_u7 = BitHeap::new(u7_w);
    h_u7.add_signed_shifted(env, &x[1], 3);
    h_u7.sub_signed_shifted(env, &x[1], 0);
    let u7 = h_u7.reduce(env);

    let mut h_o0 = BitHeap::new(bits_needed_signed(-m_o0, m_o0));
    h_o0.add_signed_const_mul_shifted(env, &u7, 899, 2);
    h_o0.add_signed_shifted(env, &w1m_q, 4);
    h_o0.add_signed_shifted(env, &w4f, 0);
    h_o0.add_signed_shifted(env, &x[5], 0);
    let o0 = h_o0.reduce(env);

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
    let (y0, y7, m0) = pair(env, &e0, &o0, m_e03 + m_o0);
    // neg_o1 = -O1, so E1 + neg_o1 = E1 - O1 = y6 and E1 - neg_o1 = E1 + O1 = y1.
    let (y6, y1, m1) = pair(env, &e1, &neg_o1, m_e12 + m_o1);
    let (y2, y5, m2) = pair(env, &e2, &o2, m_e12 + m_o2);
    let (y3, y4, m3) = pair(env, &e3, &o3, m_e03 + m_o3);

    ([y0, y1, y2, y3, y4, y5, y6, y7], [m0, m1, m2, m3, m3, m2, m1, m0])
}

/// One 1-D 8-point `islow` IDCT pass with integrated rounding shift (and Pass-2 `+128` level shift).
///
/// - When `is_pass2 == false` (Pass 1, columns): computes `descale(idct_1d_islow(x)[i], 11)`.
/// - When `is_pass2 == true` (Pass 2, rows): computes `descale(idct_1d_islow(x)[i], 18) + 128`.
///
/// `max_in` must satisfy `|x[i]| <= max_in` for all 8 signed inputs.
pub fn idct_1d_pass(
    env: &mut CircuitEnv<'_>,
    x: &[Vec<BitExpr>; 8],
    max_in: i128,
    is_pass2: bool,
) -> [Vec<BitExpr>; 8] {
    idct_1d_pass_bounded(env, x, &[max_in; 8], is_pass2).0
}

/// Support-estimate threshold for materializing the Pass-1 -> Pass-2 workspace in
/// [`idct_block_bounded`].
///
/// Pass-1 outputs have large XOR supports (hundreds of terms), so keeping this threshold
/// conservative ensures the 64 workspace values are materialized before Pass 2, bounding
/// Pass-2 R1CS nonzeros (lincheck and witness-generation cost).
pub const IDCT_WS_MAT_THRESHOLD: u32 = 64;

/// Full 8x8 2-D `islow` IDCT circuit sized from exact per-entry magnitude bounds
/// `|dequant[i]| <= max_in[i]` (natural order), bit-exact to `jpeg_ref::idct::idct_islow`.
///
/// Materializing the 64 workspace values between Pass 1 and Pass 2 costs 0 AND gates and keeps
/// Flock's normalized R1CS supports compact across both passes.
pub fn idct_block_bounded(
    env: &mut CircuitEnv<'_>,
    dequant: &[Vec<BitExpr>; 64],
    max_in: &[i128; 64],
) -> [[BitExpr; 8]; 64] {
    // Pass 1: 8 columns.
    let mut ws: [Vec<BitExpr>; 64] = std::array::from_fn(|_| Vec::new());
    let mut ws_max = [0i128; 64];
    for col in 0..8 {
        let col_in: [Vec<BitExpr>; 8] = std::array::from_fn(|row| dequant[row * 8 + col].clone());
        let col_max: [i128; 8] = std::array::from_fn(|row| max_in[row * 8 + col]);
        let (col_out, col_out_max) = idct_1d_pass_bounded(env, &col_in, &col_max, false);
        for (row, (mut w, m)) in col_out.into_iter().zip(col_out_max).enumerate() {
            env.materialize_if_heavy(&mut w, IDCT_WS_MAT_THRESHOLD);
            ws[row * 8 + col] = w;
            ws_max[row * 8 + col] = m;
        }
    }

    // Pass 2: 8 rows + level shift + clamp to [0, 255].
    let mut out = [[env.zero(); 8]; 64];
    for row in 0..8 {
        let base = row * 8;
        let row_in: [Vec<BitExpr>; 8] = std::array::from_fn(|col| ws[base + col].clone());
        let row_max: [i128; 8] = std::array::from_fn(|col| ws_max[base + col]);
        let (row_out, _) = idct_1d_pass_bounded(env, &row_in, &row_max, true);
        for (col, val) in row_out.into_iter().enumerate() {
            out[base + col] = clamp_signed_to_u8(env, &val);
        }
    }

    out
}

/// Full 8x8 2-D `islow` IDCT circuit (columns -> materialize workspace -> rows -> clamp `[0, 255]`),
/// bit-exact to `jpeg_ref::idct::idct_islow`.
pub fn idct_block(
    env: &mut CircuitEnv<'_>,
    dequant: &[Vec<BitExpr>; 64],
    in_bits: usize,
) -> [[BitExpr; 8]; 64] {
    for c in dequant {
        assert_eq!(c.len(), in_bits);
    }
    let max_in = 1i128 << (in_bits - 1);
    idct_block_bounded(env, dequant, &[max_in; 64])
}

/// Naive ripple-carry 1-D `islow` IDCT mirroring `jidctint.c` directly (no CSD/bit-heap/SCM)
/// for measuring optimization savings in `COUNTS.md`.
pub fn idct_1d_pass_naive(
    env: &mut CircuitEnv<'_>,
    x: &[Vec<BitExpr>; 8],
    max_in: i128,
    is_pass2: bool,
) -> [Vec<BitExpr>; 8] {
    let shift: usize = if is_pass2 { 18 } else { 11 };
    let bias: i64 = if is_pass2 {
        (1i64 << 17) + (128i64 << 18)
    } else {
        1i64 << 10
    };
    let w = bits_needed_signed(-65_536 * max_in + (bias as i128), 65_536 * max_in + (bias as i128));
    let bias_w = const_signed(env, bias, w);

    // Even part (literal jidctint.c).
    let z2 = sign_extend(&x[2], w);
    let z3 = sign_extend(&x[6], w);
    let z23 = add_mod(env, &z2, &z3);
    let z1 = naive_mul_const_signed(env, &z23, FIX_0_541196100, w);
    let m_x6 = naive_mul_const_signed(env, &x[6], -FIX_1_847759065, w);
    let tmp2 = add_mod(env, &z1, &m_x6);
    let m_x2 = naive_mul_const_signed(env, &x[2], FIX_0_765366865, w);
    let tmp3 = add_mod(env, &z1, &m_x2);

    let x0_w = sign_extend(&x[0], w);
    let x4_w = sign_extend(&x[4], w);
    let tmp0_raw = add_mod(env, &x0_w, &x4_w);
    let tmp1_raw = sub_mod(env, &x0_w, &x4_w);
    let tmp0 = crate::arith::shl(env, &tmp0_raw, CONST_BITS as usize)[..w].to_vec();
    let tmp1 = crate::arith::shl(env, &tmp1_raw, CONST_BITS as usize)[..w].to_vec();

    let tmp10 = add_mod(env, &tmp0, &tmp3);
    let tmp13 = sub_mod(env, &tmp0, &tmp3);
    let tmp11 = add_mod(env, &tmp1, &tmp2);
    let tmp12 = sub_mod(env, &tmp1, &tmp2);

    // Odd part (literal jidctint.c).
    let o0 = sign_extend(&x[7], w);
    let o1 = sign_extend(&x[5], w);
    let o2 = sign_extend(&x[3], w);
    let o3 = sign_extend(&x[1], w);

    let oz1 = add_mod(env, &o0, &o3);
    let oz2 = add_mod(env, &o1, &o2);
    let oz3 = add_mod(env, &o0, &o2);
    let oz4 = add_mod(env, &o1, &o3);
    let oz34 = add_mod(env, &oz3, &oz4);
    let oz5 = naive_mul_const_signed(env, &oz34, FIX_1_175875602, w);

    let t0_m = naive_mul_const_signed(env, &x[7], FIX_0_298631336, w);
    let t1_m = naive_mul_const_signed(env, &x[5], FIX_2_053119869, w);
    let t2_m = naive_mul_const_signed(env, &x[3], FIX_3_072711026, w);
    let t3_m = naive_mul_const_signed(env, &x[1], FIX_1_501321110, w);

    let oz1m = naive_mul_const_signed(env, &oz1, -FIX_0_899976223, w);
    let oz2m = naive_mul_const_signed(env, &oz2, -FIX_2_562915447, w);
    let oz3_mul = naive_mul_const_signed(env, &oz3, -FIX_1_961570560, w);
    let oz3m = add_mod(env, &oz3_mul, &oz5);
    let oz4_mul = naive_mul_const_signed(env, &oz4, -FIX_0_390180644, w);
    let oz4m = add_mod(env, &oz4_mul, &oz5);

    let s13 = add_mod(env, &oz1m, &oz3m);
    let t0 = add_mod(env, &t0_m, &s13);
    let s24 = add_mod(env, &oz2m, &oz4m);
    let t1 = add_mod(env, &t1_m, &s24);
    let s23 = add_mod(env, &oz2m, &oz3m);
    let t2 = add_mod(env, &t2_m, &s23);
    let s14 = add_mod(env, &oz1m, &oz4m);
    let t3 = add_mod(env, &t3_m, &s14);

    let raw = [
        add_mod(env, &tmp10, &t3),
        add_mod(env, &tmp11, &t2),
        add_mod(env, &tmp12, &t1),
        add_mod(env, &tmp13, &t0),
        sub_mod(env, &tmp13, &t0),
        sub_mod(env, &tmp12, &t1),
        sub_mod(env, &tmp11, &t2),
        sub_mod(env, &tmp10, &t3),
    ];
    raw.map(|v| {
        let rnd = add_mod(env, &v, &bias_w);
        shr_arith(&rnd, shift)
    })
}
