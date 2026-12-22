//! Bit-exact YCbCr -> RGB colour conversion matching `jpeg_ref::colour` (`jdcolor.c`).
//!
//! # Exact Fixed-Point Reduction & Shared Multiples
//!
//! Let `cb_s = cb - 128` and `cr_s = cr - 128` (8-bit two's-complement integers in `[-128, 127]`,
//! obtained from unsigned `cb, cr in [0, 255]` by flipping bit 7 at 0 AND gates).
//!
//! Over all 256 values of `cr_s`, all 256 values of `cb_s`, and all 65,536 pairs `(cb_s, cr_s)`,
//! the following reduced-shift affine formulas match `jpeg_ref::colour::YccRgbTables` bit-for-bit:
//!
//! - `Cr_r[cr] = (5743 * cr_s + 2034) >> 12`            (range `[-179, 178]`, shift 12 vs 16)
//! - `Cb_b[cb] = (29033 * cb_s + 8164) >> 14`           (range `[-227, 225]`, shift 14 vs 16)
//! - `G_delta[cb, cr] = (-11277 * cb_s - 23401 * cr_s + 16384) >> 15` (range `[-135, 136]`, shift 15 vs 16)
//!
//! Adding `y` is folded directly into each pre-shift carry-save bit-heap as `y << shift`:
//! - `R_pre = 5743 * cr_s + (y << 12) + 2034` in `[-733_070, 1_775_875]` (signed 22-bit)
//!   -> `R_pre >> 12` in `[-179, 433]` (signed 10-bit, `>= -256`).
//! - `B_pre = 29033 * cb_s + (y << 14) + 8164` in `[-3_708_060, 7_873_275]` (signed 24-bit)
//!   -> `B_pre >> 14` in `[-227, 480]` (signed 10-bit, `>= -256`).
//! - `G_pre = -11277 * cb_s - 23401 * cr_s + (y << 15) + 16384` in `[-4_387_722, 12_811_008]` (signed 25-bit)
//!   -> `G_pre >> 15` in `[-135, 391]` (signed 10-bit, `>= -256`).
//!
//! Because all three shifted results lie strictly inside `[-256, 511]`, clamping to `[0, 255]`
//! uses [`clamp_s10_ge_neg256_to_u8`] at exactly 8 ANDs per channel (24 ANDs per pixel).
//!
//! Shared subexpressions further shrink the bit-heaps:
//! - `u_cr = 15 * cr_s = (cr_s << 4) - cr_s` (signed 12-bit, `[-1920, 1905]`):
//!   - `5743 * cr_s = 384 * u_cr - 17 * cr_s = (u_cr << 9) - (u_cr << 7) - (cr_s << 4) - cr_s` (4 terms)
//!   - `23401 * cr_s = 1016 * u_cr + 8161 * cr_s = (u_cr << 10) - (u_cr << 3) + (cr_s << 13) - (cr_s << 5) + cr_s` (5 terms)
//! - `u_cb = 3 * cb_s = (cb_s << 1) + cb_s` (signed 10-bit, `[-384, 381]`):
//!   - `29033 * cb_s = 120 * u_cb + 28673 * cb_s = (u_cb << 7) - (u_cb << 3) + (cb_s << 15) - (cb_s << 12) + cb_s` (5 terms)
//!   - `11277 * cb_s = 1023 * u_cb + 8208 * cb_s = (u_cb << 10) - u_cb + (cb_s << 13) + (cb_s << 4)` (4 terms)

use crate::arith::{
    BitHeap, add_mod, clamp_s10_ge_neg256_to_u8, clamp_signed_to_u8, const_signed,
    naive_mul_const_signed, shr_arith, sign_extend, u8_sub_128_signed, zero_extend,
};
use crate::{BitExpr, CircuitEnv};
use jpeg_ref::colour::{FIX_0_34414, FIX_0_71414, FIX_1_40200, FIX_1_77200, ONE_HALF};

/// Convert one `(y, cb, cr)` pixel (three 8-bit unsigned words) into `[r, g, b]`
/// (three 8-bit unsigned words), bit-exact to `jpeg_ref::colour::YccRgbTables::ycc_to_rgb`.
pub fn ycbcr_to_rgb(
    env: &mut CircuitEnv<'_>,
    y: &[BitExpr; 8],
    cb: &[BitExpr; 8],
    cr: &[BitExpr; 8],
) -> [[BitExpr; 8]; 3] {
    // Signed 8-bit centered chroma in [-128, 127] (0 ANDs).
    let cb_s = u8_sub_128_signed(env, cb);
    let cr_s = u8_sub_128_signed(env, cr);

    // Shared small multiples: u_cr = 15 * cr_s (signed 12-bit), u_cb = 3 * cb_s (signed 10-bit).
    let mut h_ucr = BitHeap::new(12);
    h_ucr.add_signed_shifted(env, &cr_s, 4);
    h_ucr.sub_signed_shifted(env, &cr_s, 0);
    let u_cr = h_ucr.reduce(env);

    let mut h_ucb = BitHeap::new(10);
    h_ucb.add_signed_shifted(env, &cb_s, 1);
    h_ucb.add_signed_shifted(env, &cb_s, 0);
    let u_cb = h_ucb.reduce(env);

    // R: (5743 * cr_s + (y << 12) + 2034) >> 12, width = 22 -> 10 signed bits in [-179, 433].
    // 5743 * cr_s = (u_cr << 9) - (u_cr << 7) - (cr_s << 4) - cr_s.
    let mut h_r = BitHeap::new(22);
    h_r.add_signed_shifted(env, &u_cr, 9);
    h_r.sub_signed_shifted(env, &u_cr, 7);
    h_r.sub_signed_shifted(env, &cr_s, 4);
    h_r.sub_signed_shifted(env, &cr_s, 0);
    h_r.add_unsigned_shifted(y, 12);
    h_r.add_const(2034);
    let r_unclamped = h_r.reduce_drop_low(env, 12);
    let r = clamp_s10_ge_neg256_to_u8(env, &r_unclamped);

    // B: (29033 * cb_s + (y << 14) + 8164) >> 14, width = 24 -> 10 signed bits in [-227, 480].
    // 29033 * cb_s = (u_cb << 7) - (u_cb << 3) + (cb_s << 15) - (cb_s << 12) + cb_s.
    let mut h_b = BitHeap::new(24);
    h_b.add_signed_shifted(env, &u_cb, 7);
    h_b.sub_signed_shifted(env, &u_cb, 3);
    h_b.add_signed_shifted(env, &cb_s, 15);
    h_b.sub_signed_shifted(env, &cb_s, 12);
    h_b.add_signed_shifted(env, &cb_s, 0);
    h_b.add_unsigned_shifted(y, 14);
    h_b.add_const(8164);
    let b_unclamped = h_b.reduce_drop_low(env, 14);
    let b = clamp_s10_ge_neg256_to_u8(env, &b_unclamped);

    // G: (-11277 * cb_s - 23401 * cr_s + (y << 15) + 16384) >> 15, width = 25 -> 10 signed bits in [-135, 391].
    // -23401 * cr_s = -(u_cr << 10) + (u_cr << 3) - (cr_s << 13) + (cr_s << 5) - cr_s.
    // -11277 * cb_s = -(u_cb << 10) + u_cb - (cb_s << 13) - (cb_s << 4).
    let mut h_g = BitHeap::new(25);
    h_g.sub_signed_shifted(env, &u_cr, 10);
    h_g.add_signed_shifted(env, &u_cr, 3);
    h_g.sub_signed_shifted(env, &cr_s, 13);
    h_g.add_signed_shifted(env, &cr_s, 5);
    h_g.sub_signed_shifted(env, &cr_s, 0);
    h_g.sub_signed_shifted(env, &u_cb, 10);
    h_g.add_signed_shifted(env, &u_cb, 0);
    h_g.sub_signed_shifted(env, &cb_s, 13);
    h_g.sub_signed_shifted(env, &cb_s, 4);
    h_g.add_unsigned_shifted(y, 15);
    h_g.add_const(16384);
    let g_unclamped = h_g.reduce_drop_low(env, 15);
    let g = clamp_s10_ge_neg256_to_u8(env, &g_unclamped);

    [r, g, b]
}

/// Naive ripple-carry `SCALEBITS = 16` YCbCr -> RGB implementation for baseline comparison.
pub fn ycbcr_to_rgb_naive(
    env: &mut CircuitEnv<'_>,
    y: &[BitExpr; 8],
    cb: &[BitExpr; 8],
    cr: &[BitExpr; 8],
) -> [[BitExpr; 8]; 3] {
    let cb_s = u8_sub_128_signed(env, cb);
    let cr_s = u8_sub_128_signed(env, cr);
    let y10 = zero_extend(env, y, 10);
    let half25 = const_signed(env, ONE_HALF as i64, 25);

    // R = clamp(y + ((91881 * cr_s + 32768) >> 16), 0, 255)
    let cr_r_mul = naive_mul_const_signed(env, &cr_s, FIX_1_40200 as i64, 25);
    let cr_r_rnd = add_mod(env, &cr_r_mul, &half25);
    let cr_r = sign_extend(&shr_arith(&cr_r_rnd, 16), 10);
    let r_sum = add_mod(env, &y10, &cr_r);
    let r = clamp_signed_to_u8(env, &r_sum);

    // B = clamp(y + ((116130 * cb_s + 32768) >> 16), 0, 255)
    let cb_b_mul = naive_mul_const_signed(env, &cb_s, FIX_1_77200 as i64, 25);
    let cb_b_rnd = add_mod(env, &cb_b_mul, &half25);
    let cb_b = sign_extend(&shr_arith(&cb_b_rnd, 16), 10);
    let b_sum = add_mod(env, &y10, &cb_b);
    let b = clamp_signed_to_u8(env, &b_sum);

    // G = clamp(y + ((-22554 * cb_s - 46802 * cr_s + 32768) >> 16), 0, 255)
    let cb_g_mul = naive_mul_const_signed(env, &cb_s, -(FIX_0_34414 as i64), 25);
    let cr_g_mul = naive_mul_const_signed(env, &cr_s, -(FIX_0_71414 as i64), 25);
    let g_acc1 = add_mod(env, &cb_g_mul, &cr_g_mul);
    let g_rnd = add_mod(env, &g_acc1, &half25);
    let g_delta = sign_extend(&shr_arith(&g_rnd, 16), 10);
    let g_sum = add_mod(env, &y10, &g_delta);
    let g = clamp_signed_to_u8(env, &g_sum);

    [r, g, b]
}
