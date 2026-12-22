//! Bit-exact RGB -> YCbCr colour conversion matching `jpeg_ref::encode_colour` (`jccolor.c`).
//!
//! # Exact Algebraic Reduction & Shared Multiples
//!
//! Starting from libjpeg's `SCALEBITS = 16` fixed-point equations (`jccolor.c`):
//! - `Y  = ( 19595*R + 38470*G +  7471*B + 32768) >> 16`
//! - `Cb = (-11059*R - 21709*G + 32768*B + 8421375) >> 16`
//! - `Cr = ( 32768*R - 27439*G -  5329*B + 8421375) >> 16`
//!
//! Pivoting on `G` via `d_rg = R - G` and `d_bg = B - G` (both 9-bit signed in `[-255, 255]`)
//! eliminates three of the seven non-power-of-two multiplications because `19595 + 38470 + 7471 = 2^16`
//! and `11059 + 21709 = 27439 + 5329 = 2^15`:
//! - `Y  = ((G << 16) + 19595*d_rg +  7471*d_bg + 32768) >> 16`
//! - `Cb = ((d_bg << 15) - 11059*d_rg + 32767 + (128 << 16)) >> 16`
//! - `Cr = ((d_rg << 15) -  5329*d_bg + 32767 + (128 << 16)) >> 16`
//!
//! Because `d_bg` in `Cb` is scaled by `2^15`, `Cb = 128 + ((d_bg + ((-11059*d_rg + 32767) >> 15)) >> 1)`.
//! Exhaustive verification over all `d_rg in [-255, 255]` confirms that `(-11059*d_rg + 32767) >> 15`
//! equals `(-5529*d_rg + 16351) >> 14` bit-for-bit, reducing `Cb` to shift 15 (width 23), and
//! `(-5329*d_bg + 32767) >> 15` equals `(-5329*d_bg + 32703) >> 15` bit-for-bit (both biases
//! chosen inside their exact valid intervals `[16336, 16383]` and `[32661, 32767]` to minimize
//! bit-heap carry propagation).
//!
//! Shared small multiples collapse all four remaining multiplications:
//! - `m9 = 9 * d_rg` (13-bit signed, `[-2295, 2295]`) and `m153 = 17 * m9 = 153 * d_rg` (17-bit signed, `[-39015, 39015]`):
//!   - `19595 * d_rg = (m153 << 7) + m9 + (d_rg << 1)`
//!   - `-5529 * d_rg = -(m153 << 5) - m153 - (d_rg << 9) + (d_rg << 5)`
//! - `m7 = 7 * d_bg` (12-bit signed, `[-1785, 1785]`) and `m111 = (m7 << 4) - d_bg = 111 * d_bg` (16-bit signed, `[-28305, 28305]`):
//!   - ` 7471 * d_bg = (m111 << 6) + m111 + (d_bg << 8)`
//!   - `-5329 * d_bg = -(m111 << 6) + (m111 << 4) - d_bg`
//!
//! Every shifted output lies strictly in `[0, 255]` for all `R, G, B in [0, 255]`, so zero
//! clamping gates are needed.

use crate::arith::{BitHeap, add_mod, const_signed, naive_mul_const_signed, zero_extend};
use crate::{BitExpr, CircuitEnv};
use jpeg_ref::encode_colour::{
    CBCR_OFFSET, FIX_0_08131, FIX_0_11400, FIX_0_16874, FIX_0_29900, FIX_0_33126, FIX_0_41869,
    FIX_0_50000, FIX_0_58700, ONE_HALF,
};

/// Convert one `(r, g, b)` pixel (three 8-bit unsigned words) into `[y, cb, cr]`
/// (three 8-bit unsigned words), bit-exact to `jpeg_ref::encode_colour::RgbYccTables::rgb_to_ycc`.
pub fn rgb_to_ycbcr(
    env: &mut CircuitEnv<'_>,
    r: &[BitExpr; 8],
    g: &[BitExpr; 8],
    b: &[BitExpr; 8],
) -> [[BitExpr; 8]; 3] {
    // 1. Pivot differences d_rg = R - G and d_bg = B - G in [-255, 255] (9-bit signed).
    let mut h_drg = BitHeap::new(9);
    h_drg.add_unsigned_shifted(r, 0);
    h_drg.sub_unsigned_shifted(env, g, 0);
    let d_rg = h_drg.reduce(env);

    let mut h_dbg = BitHeap::new(9);
    h_dbg.add_unsigned_shifted(b, 0);
    h_dbg.sub_unsigned_shifted(env, g, 0);
    let d_bg = h_dbg.reduce(env);

    // 2. Shared multiples of d_rg: m9 = 9*d_rg (13-bit), m153 = 17*m9 (17-bit).
    let mut h_m9 = BitHeap::new(13);
    h_m9.add_signed_shifted(env, &d_rg, 3);
    h_m9.add_signed_shifted(env, &d_rg, 0);
    let m9 = h_m9.reduce(env);

    let mut h_m153 = BitHeap::new(17);
    h_m153.add_signed_shifted(env, &m9, 4);
    h_m153.add_signed_shifted(env, &m9, 0);
    let m153 = h_m153.reduce(env);

    // 3. Shared multiples of d_bg: m7 = 7*d_bg (12-bit), m111 = 16*m7 - d_bg (16-bit).
    let mut h_m7 = BitHeap::new(12);
    h_m7.add_signed_shifted(env, &d_bg, 3);
    h_m7.sub_signed_shifted(env, &d_bg, 0);
    let m7 = h_m7.reduce(env);

    let mut h_m111 = BitHeap::new(16);
    h_m111.add_signed_shifted(env, &m7, 4);
    h_m111.sub_signed_shifted(env, &d_bg, 0);
    let m111 = h_m111.reduce(env);

    // 4. Y = ((G << 16) + 19595*d_rg + 7471*d_bg + 32768) >> 16, pre-shift in [32768, 16_744_448] (24-bit unsigned).
    let mut h_y = BitHeap::new(24);
    h_y.add_unsigned_shifted(g, 16);
    h_y.add_signed_shifted(env, &m153, 7);
    h_y.add_signed_shifted(env, &m9, 0);
    h_y.add_signed_shifted(env, &d_rg, 1);
    h_y.add_signed_shifted(env, &m111, 6);
    h_y.add_signed_shifted(env, &m111, 0);
    h_y.add_signed_shifted(env, &d_bg, 8);
    h_y.add_const(32_768);
    let y: [BitExpr; 8] = h_y.reduce_drop_low(env, 16).try_into().expect("8-bit Y");

    // 5. Cb = ((d_bg << 14) - 5529*d_rg + 16351 + (128 << 15)) >> 15, pre-shift in [32702, 8_388_606] (23-bit unsigned).
    let mut h_cb = BitHeap::new(23);
    h_cb.add_signed_shifted(env, &d_bg, 14);
    h_cb.sub_signed_shifted(env, &m153, 5);
    h_cb.sub_signed_shifted(env, &m153, 0);
    h_cb.sub_signed_shifted(env, &d_rg, 9);
    h_cb.add_signed_shifted(env, &d_rg, 5);
    h_cb.add_const(16_351 + (128 << 15));
    let cb: [BitExpr; 8] = h_cb.reduce_drop_low(env, 15).try_into().expect("8-bit Cb");

    // 6. Cr = ((d_rg << 15) - 5329*d_bg + 32703 + (128 << 16)) >> 16, pre-shift in [65406, 16_777_151] (24-bit unsigned).
    let mut h_cr = BitHeap::new(24);
    h_cr.add_signed_shifted(env, &d_rg, 15);
    h_cr.sub_signed_shifted(env, &m111, 6);
    h_cr.add_signed_shifted(env, &m111, 4);
    h_cr.sub_signed_shifted(env, &d_bg, 0);
    h_cr.add_const(32_703 + (128 << 16));
    let cr: [BitExpr; 8] = h_cr.reduce_drop_low(env, 16).try_into().expect("8-bit Cr");

    [y, cb, cr]
}

/// Naive ripple-carry `SCALEBITS = 16` RGB -> YCbCr implementation for baseline comparison.
pub fn rgb_to_ycbcr_naive(
    env: &mut CircuitEnv<'_>,
    r: &[BitExpr; 8],
    g: &[BitExpr; 8],
    b: &[BitExpr; 8],
) -> [[BitExpr; 8]; 3] {
    // Represent R, G, B as 9-bit signed non-negative integers in [0, 255].
    let rs = zero_extend(env, r, 9);
    let gs = zero_extend(env, g, 9);
    let bs = zero_extend(env, b, 9);
    let w = 25usize; // signed 25-bit covers [-16M, +16M]

    let half = const_signed(env, ONE_HALF as i64, w);
    let cbcr_bias = const_signed(env, (CBCR_OFFSET + ONE_HALF - 1) as i64, w);

    // Y
    let yr = naive_mul_const_signed(env, &rs, FIX_0_29900 as i64, w);
    let yg = naive_mul_const_signed(env, &gs, FIX_0_58700 as i64, w);
    let yb = naive_mul_const_signed(env, &bs, FIX_0_11400 as i64, w);
    let y1 = add_mod(env, &yr, &yg);
    let y2 = add_mod(env, &y1, &yb);
    let y3 = add_mod(env, &y2, &half);
    let y: [BitExpr; 8] = y3[16..24].try_into().unwrap();

    // Cb
    let cbr = naive_mul_const_signed(env, &rs, -(FIX_0_16874 as i64), w);
    let cbg = naive_mul_const_signed(env, &gs, -(FIX_0_33126 as i64), w);
    let cbb = naive_mul_const_signed(env, &bs, FIX_0_50000 as i64, w);
    let cb1 = add_mod(env, &cbr, &cbg);
    let cb2 = add_mod(env, &cb1, &cbb);
    let cb3 = add_mod(env, &cb2, &cbcr_bias);
    let cb: [BitExpr; 8] = cb3[16..24].try_into().unwrap();

    // Cr
    let crr = naive_mul_const_signed(env, &rs, FIX_0_50000 as i64, w);
    let crg = naive_mul_const_signed(env, &gs, -(FIX_0_41869 as i64), w);
    let crb = naive_mul_const_signed(env, &bs, -(FIX_0_08131 as i64), w);
    let cr1 = add_mod(env, &crr, &crg);
    let cr2 = add_mod(env, &cr1, &crb);
    let cr3 = add_mod(env, &cr2, &cbcr_bias);
    let cr: [BitExpr; 8] = cr3[16..24].try_into().unwrap();

    [y, cb, cr]
}
