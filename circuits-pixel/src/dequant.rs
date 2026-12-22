//! JPEG dequantization circuits: `dequant = coeff * quant_val`.
//!
//! Primary representation: **12-bit signed two's-complement** quantized coefficient
//! (`[-2048, 2047]`, covering baseline JPEG `[-2047, 2047]`) multiplied by an 8-bit
//! unsigned quantization value (`[1, 255]`, or `[0, 255]` for private inputs),
//! producing a signed two's-complement result (worst-case 20-bit signed `[-522_240, 521_985]`).
//!
//! A fused **sign-magnitude** variant (`sign: 1 bit`, `mag: 11-bit unsigned in [0, 2047]`)
//! is also provided and folds the conditional negation directly into the partial-product
//! bit-heap with zero extra negation adder.

use crate::arith::{BitHeap, bits_needed_signed};
use crate::{BitExpr, CircuitEnv};
use jpeg_ref::idct::ZIGZAG_TO_NATURAL;

/// Bit width of a quantized baseline JPEG coefficient (signed two's complement, `[-2048, 2047]`).
pub const COEFF_BITS: usize = 12;
/// Bit width of an 8-bit baseline JPEG quantization table entry (`[1, 255]`).
pub const QUANT_BITS: usize = 8;
/// Worst-case signed bit width of `12-bit signed * 8-bit unsigned`: `[-522_240, 521_985]`.
pub const DEQUANT_MAX_BITS: usize = 20;

/// Dequantize one 12-bit signed two's-complement coefficient by a compile-time constant
/// quantization value `q in 1..=255`, returning a tight signed word of width
/// `bits_needed_signed(-2048 * q, 2047 * q)` (or `out_bits` if larger).
///
/// Uses CSD recoding feeding a single carry-save bit-heap; powers of two cost 0 ANDs.
pub fn dequant_const_twos_comp(
    env: &mut CircuitEnv<'_>,
    coeff: &[BitExpr],
    q: u8,
    out_bits: Option<usize>,
) -> Vec<BitExpr> {
    assert_eq!(coeff.len(), COEFF_BITS);
    let q_i128 = q as i128;
    let tight = bits_needed_signed(-2048 * q_i128, 2047 * q_i128);
    let width = out_bits.map_or(tight, |w| {
        assert!(w >= tight, "out_bits {w} too narrow for q={q} (need {tight})");
        w
    });
    if q == 0 {
        return vec![env.zero(); width];
    }
    if q.is_power_of_two() {
        let shift = q.trailing_zeros() as usize;
        let mut out = Vec::with_capacity(width);
        for _ in 0..shift.min(width) {
            out.push(env.zero());
        }
        let sign = coeff[COEFF_BITS - 1];
        for i in shift..width {
            let src = i - shift;
            out.push(if src < COEFF_BITS { coeff[src] } else { sign });
        }
        return out;
    }
    let mut heap = BitHeap::new(width);
    heap.add_signed_const_mul(env, coeff, q as i64);
    heap.reduce(env)
}

/// Dequantize one 12-bit signed two's-complement coefficient by a private 8-bit unsigned
/// quantization value `q in [0, 255]`, returning an exact 20-bit signed two's-complement product.
///
/// Uses a Baugh-Wooley bit-heap with zero sign-extension bits:
/// `c * q = sum_{j=0..7} sum_{i=0..10} (c_i & q_j) 2^{i+j} + sum_{j=0..7} ~(c_11 & q_j) 2^{11+j} - 255 * 2^{11}`.
pub fn dequant_private_twos_comp(
    env: &mut CircuitEnv<'_>,
    coeff: &[BitExpr],
    q: &[BitExpr],
) -> Vec<BitExpr> {
    assert_eq!(coeff.len(), COEFF_BITS);
    assert_eq!(q.len(), QUANT_BITS);

    let mut heap = BitHeap::new(DEQUANT_MAX_BITS);
    for (j, &qj) in q.iter().enumerate() {
        for (i, &ci) in coeff.iter().take(COEFF_BITS - 1).enumerate() {
            let pp = env.and(ci, qj);
            heap.push_bit(i + j, pp);
        }
        // Negative MSB partial product: -(c_11 & q_j) * 2^{11+j} = (~(c_11 & q_j) - 1) * 2^{11+j}.
        let pp_msb = env.and(coeff[COEFF_BITS - 1], qj);
        let n_pp_msb = env.not(pp_msb);
        heap.push_bit(COEFF_BITS - 1 + j, n_pp_msb);
    }
    heap.add_const(-(255i128 << (COEFF_BITS - 1)));
    heap.reduce(env)
}

/// Dequantize one sign-magnitude coefficient (`sign: 1 bit`, `mag: 11-bit unsigned in [0, 2047]`)
/// by a private 8-bit unsigned quantization value `q in [0, 255]`, returning a 20-bit signed
/// two's-complement product.
///
/// Folds the conditional negation into the partial-product bit-heap without a separate
/// negation adder:
/// `S(s) = sum_{j=0..7} sum_{i=0..10} ((m_i & q_j) ^ s) 2^{i+j}` equals `m*q` when `s = 0`
/// and `(2^11 - 1)*(2^8 - 1) - m*q` when `s = 1`, so
/// `S(s) + s * (2^11 + 2^8 - 1) - s * 2^19 === (1 - 2*s) * m * q (mod 2^20)`.
pub fn dequant_private_sign_mag(
    env: &mut CircuitEnv<'_>,
    sign: BitExpr,
    mag: &[BitExpr],
    q: &[BitExpr],
) -> Vec<BitExpr> {
    assert_eq!(mag.len(), 11);
    assert_eq!(q.len(), QUANT_BITS);

    let mut heap = BitHeap::new(DEQUANT_MAX_BITS);
    for (j, &qj) in q.iter().enumerate() {
        for (i, &mi) in mag.iter().enumerate() {
            let pp = env.and(mi, qj);
            let xpp = env.xor2(pp, sign);
            heap.push_bit(i + j, xpp);
        }
    }
    // Add s * (2^11 + 2^8 - 1) - s * 2^19 mod 2^20
    //   = s*2^11 + s*2^8 + (~s) - 1 + s*2^19 (mod 2^20).
    let nsign = env.not(sign);
    heap.push_bit(0, nsign);
    heap.add_const(-1);
    heap.push_bit(8, sign);
    heap.push_bit(11, sign);
    heap.push_bit(19, sign);
    heap.reduce(env)
}

/// Dequantize one sign-magnitude coefficient by a compile-time constant `q in 1..=255`,
/// returning a signed two's-complement word of `out_bits` (or tight width).
pub fn dequant_const_sign_mag(
    env: &mut CircuitEnv<'_>,
    sign: BitExpr,
    mag: &[BitExpr],
    q: u8,
    out_bits: Option<usize>,
) -> Vec<BitExpr> {
    assert_eq!(mag.len(), 11);
    let q_i128 = q as i128;
    let tight = bits_needed_signed(-2047 * q_i128, 2047 * q_i128);
    let width = out_bits.map_or(tight, |w| {
        assert!(w >= tight);
        w
    });
    if q == 0 {
        return vec![env.zero(); width];
    }
    // Fold conditional negation over the CSD-shifted magnitude bits:
    // For term +(m << k): XOR bits with `sign`, which adds `s * (2^11 - 1) << k` when negated;
    // subtract that exact correction as a function of `sign` in the constant-multiple formula.
    // Equivalent identity:
    //   sum_t ((m << k_t) XOR s) ... -> simpler: compute unsigned prod p = q * m, then
    //   (p ^ s) + s in `width` bits, or fold sign directly into the bit-heap!
    // Check: let p = sum_{t: +2^{k}} (m << k) - sum_{t: -2^{k}} (m << k).
    // Even cleaner: XOR each mag bit with `sign` BEFORE multiplying by `q`!
    //   m' = m ^ s = (if s==0 { m } else { 2047 - m })
    //   q * m' = (if s==0 { q*m } else { 2047*q - q*m })
    // Wait: we want -q*m when s=1, so we want q*m' - s * 2047*q!!
    //   s=0: q*m - 0 = +q*m!
    //   s=1: (2047*q - q*m) - 2047*q = -q*m!
    // Only ONE extra signed scalar term `-2047*q * s` (just bits of `s` at CSD positions of `-2047*q`)!
    let m_xor_s: Vec<BitExpr> = mag.iter().map(|&b| env.xor2(b, sign)).collect();
    let mut heap = BitHeap::new(width);
    heap.add_unsigned_const_mul(env, &m_xor_s, q as i64);
    // Subtract s * (2047 * q) = s * (2048*q - q) = sum_{b in bits(2047*q)} (-s * 2^b).
    let corr = (2047u64) * (q as u64);
    let nsign = env.not(sign);
    for b in 0..width {
        if ((corr >> b) & 1) != 0 {
            // -s * 2^b = (~s - 1) * 2^b
            heap.push_bit(b, nsign);
            heap.add_const(-(1i128 << b));
        }
    }
    heap.reduce(env)
}

/// Dequantize a full 64-coefficient zig-zag block into natural 8x8 row-major order
/// with a compile-time constant quantization table (`dqt_zigzag`).
pub fn dequant_block_const(
    env: &mut CircuitEnv<'_>,
    coeffs_zigzag: &[Vec<BitExpr>; 64],
    dqt_zigzag: &[u8; 64],
    out_bits: usize,
) -> [Vec<BitExpr>; 64] {
    let mut natural: [Vec<BitExpr>; 64] = std::array::from_fn(|_| Vec::new());
    for z in 0..64 {
        let nat = ZIGZAG_TO_NATURAL[z];
        natural[nat] = dequant_const_twos_comp(env, &coeffs_zigzag[z], dqt_zigzag[z], Some(out_bits));
    }
    natural
}

/// Dequantize a full 64-coefficient zig-zag block into natural 8x8 row-major order
/// with a private 8-bit quantization table (`dqt_zigzag`).
pub fn dequant_block_private(
    env: &mut CircuitEnv<'_>,
    coeffs_zigzag: &[Vec<BitExpr>; 64],
    dqt_zigzag: &[Vec<BitExpr>; 64],
) -> [Vec<BitExpr>; 64] {
    let mut natural: [Vec<BitExpr>; 64] = std::array::from_fn(|_| Vec::new());
    for z in 0..64 {
        let nat = ZIGZAG_TO_NATURAL[z];
        natural[nat] = dequant_private_twos_comp(env, &coeffs_zigzag[z], &dqt_zigzag[z]);
    }
    natural
}
