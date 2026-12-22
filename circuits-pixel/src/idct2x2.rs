//! Bit-exact 8x8-to-2x2 reduced inverse DCT circuit matching `jpeg_ref::idct::idct_2x2`
//! (`libjpeg-turbo` `jidctred.c` `jpeg_idct_2x2`, `CONST_BITS = 13`, `PASS1_BITS = 2`), and the
//! 1x1 reduced IDCT (`jpeg_idct_1x1`) of a dequantized DC coefficient.
//!
//! Each 1-D 8-to-2 pass evaluates `y = (x[0] << 15) +- tmp0` with
//! `tmp0 = 29692 x[1] - 10426 x[3] + 6967 x[5] - 5906 x[7]` (one carry-save [`BitHeap`]) and one
//! shared [`butterfly_signed`] that drops the low bits of the rounding shift:
//! - Pass 1 (columns `0, 1, 3, 5, 7`): `descale(y, 13)`; the rounding constant `2^12` sits on a
//!   compile-time zero bit of `x[0] << 15` (0 ANDs).
//! - Pass 2 (the two workspace rows): `descale(y, 20) + 128`, folding `2^19 + (128 << 20) =
//!   4112 << 15` into `x[0]` before the shift; the outputs are clamped to `[0, 255]`.

use crate::arith::{BitHeap, bits_needed_signed, butterfly_signed, clamp_signed_to_u8, shl};
use crate::idct::IDCT_WS_MAT_THRESHOLD;
use crate::{BitExpr, CircuitEnv};
use jpeg_ref::idct::{CONST_BITS, FIX_0_720959822, FIX_0_850430095, FIX_1_272758580, FIX_3_624509785};

/// The coefficient rows (and columns) `jpeg_idct_2x2` reads.
pub const IDCT_2X2_TAPS: [usize; 5] = [0, 1, 3, 5, 7];

/// One 1-D 8-to-2 `jpeg_idct_2x2` pass with its rounding shift (and in Pass 2 the `+128` level
/// shift), sized from the magnitude bounds `|x[i]| <= max_in[i]`; reads only `x[0], x[1], x[3],
/// x[5], x[7]`. Returns the two outputs and their magnitude bounds.
pub fn idct_2x2_1d_pass_bounded(
    env: &mut CircuitEnv<'_>,
    x: &[Vec<BitExpr>; 8],
    max_in: &[i128; 8],
    is_pass2: bool,
) -> ([Vec<BitExpr>; 2], [i128; 2]) {
    let shift = (CONST_BITS + 2) as usize;
    let bias_x0: i128 = if is_pass2 { 4_112 } else { 0 };
    let final_shift: usize = if is_pass2 { 20 } else { 13 };
    let bias_tot: i128 = (bias_x0 << shift) + if is_pass2 { 0 } else { 1 << 12 };

    // Even part: e = (x[0] + bias_x0) << 15 (+ 2^12 in Pass 1).
    let x0_b = if is_pass2 {
        let w = bits_needed_signed(-max_in[0] + bias_x0, max_in[0] + bias_x0).max(x[0].len());
        let mut h = BitHeap::new(w);
        h.add_signed_shifted(env, &x[0], 0);
        h.add_const(bias_x0);
        h.reduce(env)
    } else {
        x[0].clone()
    };
    let mut e = shl(env, &x0_b, shift);
    if !is_pass2 {
        e[12] = env.one();
    }
    let m_e = max_in[0] << shift;

    // Odd part: tmp0 = 29692 x[1] - 10426 x[3] + 6967 x[5] - 5906 x[7].
    let m_o = FIX_3_624509785 as i128 * max_in[1]
        + FIX_1_272758580 as i128 * max_in[3]
        + FIX_0_850430095 as i128 * max_in[5]
        + FIX_0_720959822 as i128 * max_in[7];
    let mut h_o = BitHeap::new(bits_needed_signed(-m_o, m_o).max(2));
    for (i, c) in [(1usize, FIX_3_624509785), (3, -FIX_1_272758580), (5, FIX_0_850430095), (7, -FIX_0_720959822)] {
        if !x[i].is_empty() && max_in[i] > 0 {
            h_o.add_signed_const_mul(env, &x[i], c);
        }
    }
    let o = h_o.reduce(env);

    // Butterfly with the integrated rounding shift.
    let min_y_w = if is_pass2 { final_shift + 9 } else { final_shift + 1 };
    let m_y = m_e + m_o;
    let (y_min, y_max) = (-m_y + bias_tot, m_y + bias_tot);
    let y_w = bits_needed_signed(y_min, y_max).max(e.len()).max(o.len()).max(min_y_w);
    let (y0, y1) = butterfly_signed(env, &e, &o, y_w, final_shift);
    let m_out = (y_min >> final_shift).abs().max((y_max >> final_shift).abs());
    ([y0, y1], [m_out, m_out])
}

/// The full 8x8-to-2x2 `jpeg_idct_2x2` circuit sized from the magnitude bounds `|dequant[i]| <=
/// max_in[i]` (natural order), bit-exact to `jpeg_ref::idct::idct_2x2`: four clamped samples,
/// row-major. Only entries with row and column in [`IDCT_2X2_TAPS`] are read (the others may
/// be empty).
pub fn idct_2x2_block_bounded(
    env: &mut CircuitEnv<'_>,
    dequant: &[Vec<BitExpr>; 64],
    max_in: &[i128; 64],
) -> [[BitExpr; 8]; 4] {
    let mut ws: [Vec<BitExpr>; 16] = std::array::from_fn(|_| Vec::new());
    let mut ws_max = [0i128; 16];
    for col in IDCT_2X2_TAPS {
        let col_in: [Vec<BitExpr>; 8] =
            std::array::from_fn(|row| if IDCT_2X2_TAPS.contains(&row) { dequant[row * 8 + col].clone() } else { Vec::new() });
        let col_max: [i128; 8] = std::array::from_fn(|row| if IDCT_2X2_TAPS.contains(&row) { max_in[row * 8 + col] } else { 0 });
        let (out, out_max) = idct_2x2_1d_pass_bounded(env, &col_in, &col_max, false);
        for (row, (mut w, m)) in out.into_iter().zip(out_max).enumerate() {
            env.materialize_if_heavy(&mut w, IDCT_WS_MAT_THRESHOLD);
            ws[row * 8 + col] = w;
            ws_max[row * 8 + col] = m;
        }
    }
    let mut px = [[env.zero(); 8]; 4];
    for row in 0..2 {
        let row_in: [Vec<BitExpr>; 8] = std::array::from_fn(|c| ws[row * 8 + c].clone());
        let row_max: [i128; 8] = std::array::from_fn(|c| ws_max[row * 8 + c]);
        let (out, _) = idct_2x2_1d_pass_bounded(env, &row_in, &row_max, true);
        for (c, v) in out.into_iter().enumerate() {
            px[row * 2 + c] = clamp_signed_to_u8(env, &v);
        }
    }
    px
}

/// `jpeg_idct_1x1` of a dequantized DC value `v` (two's complement, `|v| <= max_v`):
/// `clamp(((v + 4) >> 3) + 128)`, computed as `(v + 1028) >> 3` (the level shift `128 << 3 =
/// 1024` added before the shift) and a clamp to `[0, 255]`.
pub fn idct_1x1_bounded(env: &mut CircuitEnv<'_>, v: &[BitExpr], max_v: i128) -> [BitExpr; 8] {
    let w = bits_needed_signed(-max_v + 1028, max_v + 1028).max(v.len()).max(12);
    let mut h = BitHeap::new(w);
    h.add_signed_shifted(env, v, 0);
    h.add_const(1028);
    let s = h.reduce_drop_low(env, 3);
    clamp_signed_to_u8(env, &s)
}
