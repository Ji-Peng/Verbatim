//! Bit-exact 8x8 `islow` forward DCT circuit matching `jpeg_ref::fdct::fdct_islow`
//! (`jfdctint.c`, `CONST_BITS = 13`, `PASS1_BITS = 2`, rows then columns, output scaled by 8).
//!
//! # Exact Algebraic Factorization & Bit-Width Tightening
//!
//! Every 1-D pass evaluates the exact integer matrix of `jfdctint.c`:
//! 1. **Input butterflies**: four [`butterfly_signed`] pairs `(tmp0..tmp3, tmp7..tmp4)` share the
//!    bit-0 carry AND gate (`tmp_i = x[i] + x[7-i]`, `tmp_{7-i} = x[i] - x[7-i]`).
//! 2. **Even half (`tmp0..tmp3`)**:
//!    - Two butterflies `(tmp10, tmp13) = butterfly(tmp0, tmp3)` and `(tmp11, tmp12) = butterfly(tmp1, tmp2)`.
//!    - `out[0], out[4]` from `tmp10 +/- tmp11` (`<< 2` in Pass 1; `descale(..., 2)` in Pass 2; exact
//!      unshifted sum/diff on Pass 2 columns 0 and 4 because Pass 1 `ws[0], ws[4]` are exact multiples of 4).
//!    - `z1 = 4433 * (tmp12 + tmp13)` via `4433 = 17 * 257 + 64`.
//!    - `out[2] = descale(z1 + 6270 * tmp13, shift)` and `out[6] = descale(z1 - 15137 * tmp12, shift)`.
//! 3. **Permuted Loeffler odd half (`tmp4, tmp5, tmp6, tmp7`)**:
//!    The odd 4x4 integer matrix of `jfdctint.c` on `[tmp4, tmp5, tmp6, tmp7]` is bit-for-bit
//!    identical to the IDCT odd matrix on `[x7, x5, x3, x1]`. Applying the same permuted Loeffler
//!    factorization with `BitHeap` rounding shifts produces `[out[7], out[5], out[3], out[1]]`
//!    directly without any post-odd butterfly.
//! 4. **Per-column exact Pass 2 bounds & 11-bit col-0/col-4 shortcut**:
//!    Over all `u8` inputs (`x - 128 in [-128, 127]`):
//!    - Pass 1 `ws[0] = ws0_q << 2` with `ws0_q in [-1024, 1016]` (11-bit signed).
//!    - Pass 1 `ws[4] = ws4_q << 2` with `ws4_q in [-1020, 1020]` (11-bit signed).
//!    - Pass 1 `ws[1, 3, 5, 7] in [-3697, 3697]` (13-bit signed).
//!    - Pass 1 `ws[2, 6] in [-3769, 3769]` (13-bit signed).
//!
//!    On columns 0 and 4 of Pass 2, feeding the 11-bit unshifted `ws_q` eliminates 2 bits across
//!    every intermediate and replaces `descale(4 * F, 15)` by the exact equivalent `descale(F, 13)`
//!    and `descale(4 * S, 2)` by exact `S`.
//!    All 64 2-D outputs lie in `[-8192, 8160]` (signed 14-bit `[-8192, 8191]`).

use crate::arith::{
    BitHeap, add_mod, bits_needed_signed, butterfly_signed, const_signed, naive_mul_const_signed,
    shl, shr_arith, sign_extend, sub_mod, u8_sub_128_signed,
};
use crate::{BitExpr, CircuitEnv};
use jpeg_ref::idct::{
    FIX_0_298631336, FIX_0_390180644, FIX_0_541196100, FIX_0_765366865, FIX_0_899976223,
    FIX_1_175875602, FIX_1_501321110, FIX_1_847759065, FIX_1_961570560, FIX_2_053119869,
    FIX_2_562915447, FIX_3_072711026,
};

/// Signed two's-complement bit width of every 2-D `islow` FDCT output (`[-8192, 8160] ⊆ [-8192, 8191]`).
pub const FDCT_OUT_BITS: usize = 14;

/// Mode of a 1-D `islow` FDCT pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FdctPassMode {
    /// Pass 1 (rows): `out[0]` and `out[4]` are returned unshifted (`ws_q = (tmp10 +/- tmp11)`,
    /// representing `ws = ws_q << 2` in 11 bits); other 6 outputs descaled by 11.
    Pass1Compact,
    /// Pass 1 (rows) with explicit `<< 2` on `out[0]` and `out[4]` (13-bit outputs matching `fdct_1d_pass1`).
    Pass1Full,
    /// Pass 2 (columns 1, 2, 3, 5, 6, 7): `out[0], out[4]` descaled by 2; others descaled by 15.
    Pass2Regular,
    /// Pass 2 (columns 0 and 4) taking unshifted 11-bit `ws_q = ws >> 2`:
    /// `out[0], out[4]` exact `tmp10 +/- tmp11`; others descaled by 13.
    Pass2Col04,
}

/// One 1-D 8-point `islow` forward DCT pass with tight interval-derived intermediate widths.
///
/// `max_in` must satisfy `|x[i]| <= max_in` for all 8 signed inputs.
pub fn fdct_1d_pass(
    env: &mut CircuitEnv<'_>,
    x: &[Vec<BitExpr>; 8],
    max_in: i128,
    mode: FdctPassMode,
) -> [Vec<BitExpr>; 8] {
    let shift: usize = match mode {
        FdctPassMode::Pass1Compact | FdctPassMode::Pass1Full => 11,
        FdctPassMode::Pass2Regular => 15,
        FdctPassMode::Pass2Col04 => 13,
    };
    let bias: i128 = 1i128 << (shift - 1);

    // Stage 1 butterflies: tmp0..tmp3 = x[i] + x[7-i], tmp7..tmp4 = x[i] - x[7-i].
    let w1 = bits_needed_signed(-2 * max_in, 2 * max_in);
    let (tmp0, tmp7) = butterfly_signed(env, &x[0], &x[7], w1, 0);
    let (tmp1, tmp6) = butterfly_signed(env, &x[1], &x[6], w1, 0);
    let (tmp2, tmp5) = butterfly_signed(env, &x[2], &x[5], w1, 0);
    let (tmp3, tmp4) = butterfly_signed(env, &x[3], &x[4], w1, 0);

    // ==================== EVEN HALF (tmp0..tmp3) ====================
    let w2 = bits_needed_signed(-4 * max_in, 4 * max_in);
    let (tmp10, tmp13) = butterfly_signed(env, &tmp0, &tmp3, w2, 0);
    let (tmp11, tmp12) = butterfly_signed(env, &tmp1, &tmp2, w2, 0);

    let w3 = bits_needed_signed(-8 * max_in, 8 * max_in);
    let (out0, out4) = match mode {
        FdctPassMode::Pass1Compact | FdctPassMode::Pass2Col04 => {
            butterfly_signed(env, &tmp10, &tmp11, w3, 0)
        }
        FdctPassMode::Pass1Full => {
            let (s, d) = butterfly_signed(env, &tmp10, &tmp11, w3, 0);
            (shl(env, &s, 2), shl(env, &d, 2))
        }
        FdctPassMode::Pass2Regular => {
            let w3_b = bits_needed_signed(-8 * max_in + 2, 8 * max_in + 2);
            let mut h0 = BitHeap::new(w3_b);
            h0.add_signed_shifted(env, &tmp10, 0);
            h0.add_signed_shifted(env, &tmp11, 0);
            h0.add_const(2);
            let o0 = h0.reduce_drop_low(env, 2);

            let mut h4 = BitHeap::new(w3_b);
            h4.add_signed_shifted(env, &tmp10, 0);
            h4.sub_signed_shifted(env, &tmp11, 0);
            h4.add_const(2);
            let o4 = h4.reduce_drop_low(env, 2);
            (o0, o4)
        }
    };

    // z23 = tmp12 + tmp13, |z23| <= 8 * max_in.
    let mut h_z23 = BitHeap::new(w3);
    h_z23.add_signed_shifted(env, &tmp12, 0);
    h_z23.add_signed_shifted(env, &tmp13, 0);
    let z23 = h_z23.reduce(env);

    // z1 = 4433 * z23 via 4433 = 17 * 257 + 64.
    let u17_w = bits_needed_signed(-136 * max_in, 136 * max_in);
    let mut h_u17 = BitHeap::new(u17_w);
    h_u17.add_signed_shifted(env, &z23, 4);
    h_u17.add_signed_shifted(env, &z23, 0);
    let u17 = h_u17.reduce(env);

    let v4369_w = bits_needed_signed(-34_952 * max_in, 34_952 * max_in);
    let mut h_v4369 = BitHeap::new(v4369_w);
    h_v4369.add_signed_shifted(env, &u17, 8);
    h_v4369.add_signed_shifted(env, &u17, 0);
    let v4369 = h_v4369.reduce(env);

    let z1_w = bits_needed_signed(-35_464 * max_in, 35_464 * max_in);
    let mut h_z1 = BitHeap::new(z1_w);
    h_z1.add_signed_shifted(env, &v4369, 0);
    h_z1.add_signed_shifted(env, &z23, 6);
    let z1 = h_z1.reduce(env);

    // out2 = descale(z1 + 6270*tmp13, shift), out6 = descale(z1 - 15137*tmp12, shift).
    // Exact bound: |10703*tmp13 + 4433*tmp12| <= (10703 + 4433) * 4 * max_in = 60_544 * max_in,
    // |4433*tmp13 - 10704*tmp12| <= 60_548 * max_in.
    let e26_w = bits_needed_signed(-60_548 * max_in + bias, 60_548 * max_in + bias);
    let mut h_out2 = BitHeap::new(e26_w);
    h_out2.add_signed_shifted(env, &z1, 0);
    h_out2.add_signed_const_mul(env, &tmp13, 6_270);
    h_out2.add_const(bias);
    let out2 = h_out2.reduce_drop_low(env, shift);

    let mut h_out6 = BitHeap::new(e26_w);
    h_out6.add_signed_shifted(env, &z1, 0);
    h_out6.add_signed_const_mul(env, &tmp12, -15_137);
    h_out6.add_const(bias);
    let out6 = h_out6.reduce_drop_low(env, shift);

    // ==================== PERMUTED LOEFFLER ODD HALF (tmp4..tmp7) ====================
    // Maps [tmp4, tmp5, tmp6, tmp7] -> [out7, out5, out3, out1] with identical 4x4 matrix to IDCT odd.
    let mo = 2 * max_in;
    let ww1 = bits_needed_signed(-2 * mo, 2 * mo);

    let mut h_w1 = BitHeap::new(ww1);
    h_w1.add_signed_shifted(env, &tmp4, 0);
    h_w1.add_signed_shifted(env, &tmp7, 0);
    let w1_v = h_w1.reduce(env);

    let mut h_w2 = BitHeap::new(ww1);
    h_w2.add_signed_shifted(env, &tmp5, 0);
    h_w2.sub_signed_shifted(env, &tmp6, 0);
    let w2_v = h_w2.reduce(env);

    let mut h_w3 = BitHeap::new(ww1);
    h_w3.add_signed_shifted(env, &tmp4, 0);
    h_w3.add_signed_shifted(env, &tmp5, 0);
    let w3_v = h_w3.reduce(env);

    let mut h_w4 = BitHeap::new(ww1);
    h_w4.add_signed_shifted(env, &tmp7, 0);
    h_w4.sub_signed_shifted(env, &tmp6, 0);
    let w4_v = h_w4.reduce(env);

    let w5in_w = bits_needed_signed(-4 * mo, 4 * mo);
    let mut h_w5in = BitHeap::new(w5in_w);
    h_w5in.add_signed_shifted(env, &w3_v, 0);
    h_w5in.add_signed_shifted(env, &w4_v, 0);
    let w5_in = h_w5in.reduce(env);

    // w5_q = 1609 * w5_in (w5 = w5_q << 2 = 6436 * w5_in).
    let w5q_w = bits_needed_signed(-6_436 * mo, 6_436 * mo);
    let mut h_w5q = BitHeap::new(w5q_w);
    h_w5q.add_signed_const_mul(env, &w5_in, 1_609);
    let w5_q = h_w5q.reduce(env);

    // w1m_q = -261 * w1_v (w1m = w1m_q << 4 = -4176 * w1_v).
    let w1mq_w = bits_needed_signed(-522 * mo, 522 * mo);
    let mut h_w1mq = BitHeap::new(w1mq_w);
    h_w1mq.add_signed_const_mul(env, &w1_v, -261);
    let w1m_q = h_w1mq.reduce(env);

    // w2m_q = 2463 * w2_v (w2m = w2m_q << 1 = 4926 * w2_v).
    let w2mq_w = bits_needed_signed(-4_926 * mo, 4_926 * mo);
    let mut h_w2mq = BitHeap::new(w2mq_w);
    h_w2mq.add_signed_const_mul(env, &w2_v, 2_463);
    let w2m_q = h_w2mq.reduce(env);

    // w3f = (w5_q << 2) + 3197 * w3_v; w4f = (w5_q << 2) - 16069 * w4_v.
    let w34_w = bits_needed_signed(-32_138 * mo, 32_138 * mo);
    let mut h_w3f = BitHeap::new(w34_w);
    h_w3f.add_signed_shifted(env, &w5_q, 2);
    h_w3f.add_signed_const_mul(env, &w3_v, 3_197);
    let w3f = h_w3f.reduce(env);

    let u63_w = bits_needed_signed(-126 * mo, 126 * mo);
    let mut h_u63 = BitHeap::new(u63_w);
    h_u63.add_signed_shifted(env, &w4_v, 6);
    h_u63.sub_signed_shifted(env, &w4_v, 0);
    let u63 = h_u63.reduce(env);

    let mut h_w4f = BitHeap::new(w34_w);
    h_w4f.add_signed_shifted(env, &w5_q, 2);
    h_w4f.sub_signed_shifted(env, &u63, 8);
    h_w4f.add_signed_shifted(env, &u63, 0);
    h_w4f.sub_signed_shifted(env, &w4_v, 2);
    let w4f = h_w4f.reduce(env);

    // Odd outputs, exact L1 norm = 29_693 * mo.
    let odd_w = bits_needed_signed(-29_693 * mo + bias, 29_693 * mo + bias);

    // out7 = descale(-16820 * tmp4 + (w1m_q << 4) + w3f, shift).
    let mut h_out7 = BitHeap::new(odd_w);
    h_out7.add_signed_const_mul(env, &tmp4, -16_820);
    h_out7.add_signed_shifted(env, &w1m_q, 4);
    h_out7.add_signed_shifted(env, &w3f, 0);
    h_out7.add_const(bias);
    let out7 = h_out7.reduce_drop_low(env, shift);

    // out3 = descale(+2448 * tmp6 - (w2m_q << 1) - w4f, shift), 2448 = 16 * 9 * 17.
    let u9_w = bits_needed_signed(-9 * mo, 9 * mo);
    let mut h_u9 = BitHeap::new(u9_w);
    h_u9.add_signed_shifted(env, &tmp6, 3);
    h_u9.add_signed_shifted(env, &tmp6, 0);
    let u9 = h_u9.reduce(env);

    let mut h_out3 = BitHeap::new(odd_w);
    h_out3.add_signed_shifted(env, &u9, 8);
    h_out3.add_signed_shifted(env, &u9, 4);
    h_out3.sub_signed_shifted(env, &w2m_q, 1);
    h_out3.sub_signed_shifted(env, &w4f, 0);
    h_out3.add_const(bias);
    let out3 = h_out3.reduce_drop_low(env, shift);

    // out5 = descale(-12298 * tmp5 + (w2m_q << 1) + w3f + tmp7, shift).
    let mut h_out5 = BitHeap::new(odd_w);
    h_out5.add_signed_const_mul(env, &tmp5, -12_298);
    h_out5.add_signed_shifted(env, &w2m_q, 1);
    h_out5.add_signed_shifted(env, &w3f, 0);
    h_out5.add_signed_shifted(env, &tmp7, 0);
    h_out5.add_const(bias);
    let out5 = h_out5.reduce_drop_low(env, shift);

    // out1 = descale(25172 * tmp7 + (w1m_q << 4) + w4f + tmp5, shift), 25172 = 4 * 7 * 899.
    let u7_w = bits_needed_signed(-7 * mo, 7 * mo);
    let mut h_u7 = BitHeap::new(u7_w);
    h_u7.add_signed_shifted(env, &tmp7, 3);
    h_u7.sub_signed_shifted(env, &tmp7, 0);
    let u7 = h_u7.reduce(env);

    let mut h_out1 = BitHeap::new(odd_w);
    h_out1.add_signed_const_mul_shifted(env, &u7, 899, 2);
    h_out1.add_signed_shifted(env, &w1m_q, 4);
    h_out1.add_signed_shifted(env, &w4f, 0);
    h_out1.add_signed_shifted(env, &tmp5, 0);
    h_out1.add_const(bias);
    let out1 = h_out1.reduce_drop_low(env, shift);

    [out0, out1, out2, out3, out4, out5, out6, out7]
}

/// Support-estimate threshold for materializing the Pass-1 -> Pass-2 workspace in
/// [`fdct_block`].
///
/// Skipping materialization on low-support Pass-1 bits trims committed witness columns while
/// keeping Pass-2 R1CS nonzeros bounded.
pub const FDCT_WS_MAT_THRESHOLD: u32 = 32;

/// Full 8x8 2-D `islow` forward DCT circuit:
/// level shift (`-128`, 0 ANDs) -> Pass 1 (rows) -> materialize workspace -> Pass 2 (columns).
///
/// Returns 64 natural-order 14-bit signed two's-complement coefficients (`[-8192, 8160] ⊆ [-8192, 8191]`),
/// bit-exact to `jpeg_ref::fdct::fdct_islow`.
pub fn fdct_block(
    env: &mut CircuitEnv<'_>,
    spatial: &[[BitExpr; 8]; 64],
) -> [[BitExpr; FDCT_OUT_BITS]; 64] {
    // Pass 1: level-shift to [-128, 127] (0 ANDs) and run 8 row passes.
    let mut ws: [Vec<BitExpr>; 64] = std::array::from_fn(|_| Vec::new());
    for row in 0..8 {
        let base = row * 8;
        let row_in: [Vec<BitExpr>; 8] =
            std::array::from_fn(|col| u8_sub_128_signed(env, &spatial[base + col]));
        let row_out = fdct_1d_pass(env, &row_in, 128, FdctPassMode::Pass1Compact);
        for (col, mut w) in row_out.into_iter().enumerate() {
            // Exact Pass 1 bounds: cols 0,4 fit in 11 bits (unshifted); others fit in 13 bits.
            let target_w = if col == 0 || col == 4 { 11 } else { 13 };
            debug_assert!(w.len() >= target_w);
            w.truncate(target_w);
            env.materialize_if_heavy(&mut w, FDCT_WS_MAT_THRESHOLD);
            ws[base + col] = w;
        }
    }

    // Pass 2: 8 column passes with exact per-column worst-case bounds.
    const COL_MAX_IN: [i128; 8] = [1024, 3697, 3769, 3697, 1020, 3697, 3769, 3697];
    let mut out = [[env.zero(); FDCT_OUT_BITS]; 64];
    for col in 0..8 {
        let col_in: [Vec<BitExpr>; 8] = std::array::from_fn(|row| ws[row * 8 + col].clone());
        let mode = if col == 0 || col == 4 {
            FdctPassMode::Pass2Col04
        } else {
            FdctPassMode::Pass2Regular
        };
        let col_out = fdct_1d_pass(env, &col_in, COL_MAX_IN[col], mode);
        for (row, w) in col_out.into_iter().enumerate() {
            // Every 2-D output lies in [-8192, 8160] (fits in signed 14-bit); truncate redundant
            // top sign bits (when interval arithmetic adds 1 bit of headroom) or sign-extend.
            let norm: Vec<BitExpr> = if w.len() >= FDCT_OUT_BITS {
                w[..FDCT_OUT_BITS].to_vec()
            } else {
                sign_extend(&w, FDCT_OUT_BITS)
            };
            out[row * 8 + col] = norm.try_into().expect("14-bit FDCT output");
        }
    }

    out
}

/// Naive ripple-carry 1-D `islow` FDCT mirroring `jfdctint.c` directly (no CSD/bit-heap/SCM)
/// for measuring optimization savings in `COUNTS-ENCODE.md`.
pub fn fdct_1d_pass_naive(
    env: &mut CircuitEnv<'_>,
    x: &[Vec<BitExpr>; 8],
    max_in: i128,
    is_pass2: bool,
) -> [Vec<BitExpr>; 8] {
    let shift: usize = if is_pass2 { 15 } else { 11 };
    let bias: i64 = 1i64 << (shift - 1);
    let w = bits_needed_signed(
        -65_536 * max_in + (bias as i128),
        65_536 * max_in + (bias as i128),
    );
    let bias_w = const_signed(env, bias, w);
    let bias2_w = const_signed(env, 2, w);

    let xw: [Vec<BitExpr>; 8] = std::array::from_fn(|i| sign_extend(&x[i], w));
    let tmp0 = add_mod(env, &xw[0], &xw[7]);
    let tmp7 = sub_mod(env, &xw[0], &xw[7]);
    let tmp1 = add_mod(env, &xw[1], &xw[6]);
    let tmp6 = sub_mod(env, &xw[1], &xw[6]);
    let tmp2 = add_mod(env, &xw[2], &xw[5]);
    let tmp5 = sub_mod(env, &xw[2], &xw[5]);
    let tmp3 = add_mod(env, &xw[3], &xw[4]);
    let tmp4 = sub_mod(env, &xw[3], &xw[4]);

    // Even part.
    let tmp10 = add_mod(env, &tmp0, &tmp3);
    let tmp13 = sub_mod(env, &tmp0, &tmp3);
    let tmp11 = add_mod(env, &tmp1, &tmp2);
    let tmp12 = sub_mod(env, &tmp1, &tmp2);

    let s0 = add_mod(env, &tmp10, &tmp11);
    let s4 = sub_mod(env, &tmp10, &tmp11);
    let (out0, out4) = if is_pass2 {
        let r0 = add_mod(env, &s0, &bias2_w);
        let r4 = add_mod(env, &s4, &bias2_w);
        (shr_arith(&r0, 2), shr_arith(&r4, 2))
    } else {
        (shl(env, &s0, 2)[..w].to_vec(), shl(env, &s4, 2)[..w].to_vec())
    };

    let t12_13 = add_mod(env, &tmp12, &tmp13);
    let z1 = naive_mul_const_signed(env, &t12_13, FIX_0_541196100, w);
    let m13 = naive_mul_const_signed(env, &tmp13, FIX_0_765366865, w);
    let m12 = naive_mul_const_signed(env, &tmp12, -FIX_1_847759065, w);
    let sum2 = add_mod(env, &z1, &m13);
    let sum6 = add_mod(env, &z1, &m12);
    let out2_pre = add_mod(env, &sum2, &bias_w);
    let out6_pre = add_mod(env, &sum6, &bias_w);
    let out2 = shr_arith(&out2_pre, shift);
    let out6 = shr_arith(&out6_pre, shift);

    // Odd part.
    let oz1 = add_mod(env, &tmp4, &tmp7);
    let oz2 = add_mod(env, &tmp5, &tmp6);
    let oz3 = add_mod(env, &tmp4, &tmp6);
    let oz4 = add_mod(env, &tmp5, &tmp7);
    let oz34 = add_mod(env, &oz3, &oz4);
    let oz5 = naive_mul_const_signed(env, &oz34, FIX_1_175875602, w);

    let t4m = naive_mul_const_signed(env, &tmp4, FIX_0_298631336, w);
    let t5m = naive_mul_const_signed(env, &tmp5, FIX_2_053119869, w);
    let t6m = naive_mul_const_signed(env, &tmp6, FIX_3_072711026, w);
    let t7m = naive_mul_const_signed(env, &tmp7, FIX_1_501321110, w);

    let z1m = naive_mul_const_signed(env, &oz1, -FIX_0_899976223, w);
    let z2m = naive_mul_const_signed(env, &oz2, -FIX_2_562915447, w);
    let z3_mul = naive_mul_const_signed(env, &oz3, -FIX_1_961570560, w);
    let z3m = add_mod(env, &z3_mul, &oz5);
    let z4_mul = naive_mul_const_signed(env, &oz4, -FIX_0_390180644, w);
    let z4m = add_mod(env, &z4_mul, &oz5);

    let s13 = add_mod(env, &z1m, &z3m);
    let o7_raw = add_mod(env, &t4m, &s13);
    let o7_rnd = add_mod(env, &o7_raw, &bias_w);
    let out7 = shr_arith(&o7_rnd, shift);

    let s24 = add_mod(env, &z2m, &z4m);
    let o5_raw = add_mod(env, &t5m, &s24);
    let o5_rnd = add_mod(env, &o5_raw, &bias_w);
    let out5 = shr_arith(&o5_rnd, shift);

    let s23 = add_mod(env, &z2m, &z3m);
    let o3_raw = add_mod(env, &t6m, &s23);
    let o3_rnd = add_mod(env, &o3_raw, &bias_w);
    let out3 = shr_arith(&o3_rnd, shift);

    let s14 = add_mod(env, &z1m, &z4m);
    let o1_raw = add_mod(env, &t7m, &s14);
    let o1_rnd = add_mod(env, &o1_raw, &bias_w);
    let out1 = shr_arith(&o1_rnd, shift);

    [out0, out1, out2, out3, out4, out5, out6, out7]
}
