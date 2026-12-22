//! Bit-exact chroma box-filter downsampling for one MCU, matching
//! `jpeg_ref::downsample::downsample_h2v1_mcu` and `downsample_h2v2_mcu` (`jcsample.c`).
//!
//! Because every MCU starts at an even output chroma column (`8 * mcu_col`), the alternating
//! column bias aligns identically inside every MCU and requires zero neighbour halo samples:
//! - `h2v1` (4:2:2, `16x8 -> 8x8`): `out[r*8 + c] = (in[r*16 + 2*c] + in[r*16 + 2*c + 1] + (c & 1)) >> 1`
//! - `h2v2` (4:2:0, `16x16 -> 8x8`): `out[r*8 + c] = (p00 + p01 + p10 + p11 + 1 + (c & 1)) >> 2`

use crate::arith::{BitHeap, add_mod, const_unsigned, zero_extend};
use crate::{BitExpr, CircuitEnv};

/// Downsample one `16x8` chroma MCU tile (`h2v1`, 4:2:2) to an `8x8` block (`64` bytes).
///
/// Exact cost: 8 ANDs per output pixel (`512` ANDs per chroma channel per MCU).
pub fn downsample_h2v1_mcu(
    env: &mut CircuitEnv<'_>,
    tile: &[[BitExpr; 8]; 128],
) -> [[BitExpr; 8]; 64] {
    let mut out = [[env.zero(); 8]; 64];
    for r in 0..8 {
        for c in 0..8 {
            let bias = (c & 1) as i128;
            // Sum in [0, 511] (9-bit unsigned) -> drop low 1 bit -> 8-bit unsigned.
            let mut h = BitHeap::new(9);
            h.add_unsigned_shifted(&tile[r * 16 + 2 * c], 0);
            h.add_unsigned_shifted(&tile[r * 16 + 2 * c + 1], 0);
            h.add_const(bias);
            out[r * 8 + c] = h.reduce_drop_low(env, 1).try_into().expect("8-bit h2v1");
        }
    }
    out
}

/// Downsample one `16x16` chroma MCU tile (`h2v2`, 4:2:0) to an `8x8` block (`64` bytes).
///
/// Each 4-pixel box average feeds all four 8-bit inputs plus the alternating `1`/`2` bias
/// into a single 10-bit carry-save bit-heap (`reduce_drop_low(2)`), costing 23 ANDs per
/// output pixel (within 1 AND of the 22-FA information-theoretic lower bound for 32->10 compression).
pub fn downsample_h2v2_mcu(
    env: &mut CircuitEnv<'_>,
    tile: &[[BitExpr; 8]; 256],
) -> [[BitExpr; 8]; 64] {
    let mut out = [[env.zero(); 8]; 64];
    for r in 0..8 {
        let r0 = (2 * r) * 16;
        let r1 = (2 * r + 1) * 16;
        for c in 0..8 {
            let bias = (1 + (c & 1)) as i128;
            // Sum in [1, 1022] (10-bit unsigned) -> drop low 2 bits -> 8-bit unsigned.
            let mut h = BitHeap::new(10);
            h.add_unsigned_shifted(&tile[r0 + 2 * c], 0);
            h.add_unsigned_shifted(&tile[r0 + 2 * c + 1], 0);
            h.add_unsigned_shifted(&tile[r1 + 2 * c], 0);
            h.add_unsigned_shifted(&tile[r1 + 2 * c + 1], 0);
            h.add_const(bias);
            out[r * 8 + c] = h.reduce_drop_low(env, 2).try_into().expect("8-bit h2v2");
        }
    }
    out
}

/// Naive ripple-carry `h2v1` downsampling baseline for benchmark comparison.
pub fn downsample_h2v1_mcu_naive(
    env: &mut CircuitEnv<'_>,
    tile: &[[BitExpr; 8]; 128],
) -> [[BitExpr; 8]; 64] {
    let one9 = const_unsigned(env, 1, 9);
    let mut out = [[env.zero(); 8]; 64];
    for r in 0..8 {
        for c in 0..8 {
            let a = zero_extend(env, &tile[r * 16 + 2 * c], 9);
            let b = zero_extend(env, &tile[r * 16 + 2 * c + 1], 9);
            let s = add_mod(env, &a, &b);
            let s = if (c & 1) == 1 { add_mod(env, &s, &one9) } else { s };
            out[r * 8 + c] = s[1..9].try_into().unwrap();
        }
    }
    out
}

/// Naive ripple-carry `h2v2` downsampling baseline for benchmark comparison.
pub fn downsample_h2v2_mcu_naive(
    env: &mut CircuitEnv<'_>,
    tile: &[[BitExpr; 8]; 256],
) -> [[BitExpr; 8]; 64] {
    let one10 = const_unsigned(env, 1, 10);
    let two10 = const_unsigned(env, 2, 10);
    let mut out = [[env.zero(); 8]; 64];
    for r in 0..8 {
        let r0 = (2 * r) * 16;
        let r1 = (2 * r + 1) * 16;
        for c in 0..8 {
            let a = zero_extend(env, &tile[r0 + 2 * c], 10);
            let b = zero_extend(env, &tile[r0 + 2 * c + 1], 10);
            let d = zero_extend(env, &tile[r1 + 2 * c], 10);
            let e = zero_extend(env, &tile[r1 + 2 * c + 1], 10);
            let s0 = add_mod(env, &a, &b);
            let s1 = add_mod(env, &d, &e);
            let s = add_mod(env, &s0, &s1);
            let bias = if (c & 1) == 0 { &one10 } else { &two10 };
            let sb = add_mod(env, &s, bias);
            out[r * 8 + c] = sb[2..10].try_into().unwrap();
        }
    }
    out
}
