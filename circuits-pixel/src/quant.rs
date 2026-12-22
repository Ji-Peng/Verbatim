//! Nondeterministic quantization check circuits matching `jpeg_ref::fdct::quantize_coeff`
//! (`jcdctmgr.c`, divisor `8 * Q`, round to nearest with ties away from zero) and
//! `circuits-entropy`'s sign-magnitude coefficient representation (`token.rs`).
//!
//! # Coefficient Format (matching `circuits-entropy/src/token.rs`)
//!
//! Each `8x8` block has 64 zig-zag slots packed into `705` bits (`COEF_BITS_PER_BLOCK`):
//! - Slot `0` (DC): 1 sign bit at bit `0`, followed by `11` LSB-first magnitude bits
//!   (`DC_MAG_BITS = 11`, range `[-2047, 2047]`, canonical zero `sign == 0` when `mag == 0`).
//! - Slots `k = 1..64` (AC): 1 sign bit at bit `12 + 11 * (k - 1)`, followed by `10` LSB-first
//!   magnitude bits (`AC_MAG_BITS = 10`, range `[-1023, 1023]`, canonical zero).
//!
//! # Rounding Inequality Formulation
//!
//! Let `d` be a signed `d_len`-bit FDCT output (14-bit signed in `[-8192, 8160]`), `Q in [1, 255]`
//! the 8-bit quantization entry, and `(s, m)` the witness-supplied sign-magnitude quotient.
//! Round-to-nearest with ties away from zero by `divisor = 8 * Q` (`half = 4 * Q`) is exact iff:
//! 1. `0 <= |d| + 4*Q - 8*Q*m < 8*Q`.
//!    Writing `|d| + 4*Q = 8*a + rem` with `0 <= rem <= 7`, this is identically equivalent to:
//!    `0 <= ((|d| + 4*Q) >> 3) - Q*m < Q`, shaving 3 full bits from every multiplier and comparator.
//! 2. `|d| = (d ^ rep(d_sign)) + d_sign` folds directly into the bit-heap with **0 AND gates**
//!    (no separate absolute-value adder).
//! 3. Sign and canonical zero: `s == (d_sign & nz)` where `nz = OR(m)` (**1 AND gate**).
//! 4. **Constant `Q` upper-bit pruning**: any valid `m` satisfies `m <= (max_d + 4*Q) / (8*Q)`;
//!    all bits above `active_bits` are asserted zero and omitted from the CSD multiplier. Powers
//!    of two need 0 multiplier ANDs and 0 comparator ANDs.
//! 5. **Private `Q` triangular partial-product pruning**: since `a <= (8192 + 1020) >> 3 = 1151 < 2^11`,
//!    every partial product `m[i] & Q[j]` with `i + j >= 11` must be zero. A 6-AND suffix-OR guard
//!    `Q[j] & OR(m[11-j..]) == 0` enforces this and bounds `Q * m <= 3969 < 2^12`, cutting partial
//!    products from 80 to 59 (AC) and shrinking the bit-heap from 19-bit to 16-bit (`u` is 13-bit signed).

use crate::arith::{
    BitHeap, add_mod, bits_needed_signed, bits_needed_unsigned, const_signed, lt_signed,
    lt_unsigned, naive_mul_const_signed, sign_extend, sub_mod,
};
use crate::{BitExpr, CircuitEnv};
use jpeg_ref::idct::ZIGZAG_TO_NATURAL;

/// Magnitude bits of the DC slot (matching `circuits_entropy::token::DC_MAG_BITS`).
pub const DC_MAG_BITS: usize = 11;
/// Magnitude bits of each AC slot (matching `circuits_entropy::token::AC_MAG_BITS`).
pub const AC_MAG_BITS: usize = 10;
/// Bit width of an 8-bit baseline JPEG quantization factor (`[1, 255]`).
pub const QUANT_BITS: usize = 8;
/// Total sign-magnitude coefficient bits per 8x8 block: `(1 + 11) + 63 * (1 + 10) = 705`.
pub const COEF_BITS_PER_BLOCK: usize = (1 + DC_MAG_BITS) + 63 * (1 + AC_MAG_BITS);

/// First bit (the sign) of zig-zag slot `k` in a block's coefficient vector; magnitude follows LSB first.
/// Matches `circuits_entropy::token::coef_bit(k)` identically.
pub const fn coef_bit(k: usize) -> usize {
    if k == 0 {
        0
    } else {
        (1 + DC_MAG_BITS) + (1 + AC_MAG_BITS) * (k - 1)
    }
}

/// Number of magnitude bits for zig-zag slot `k`.
pub const fn slot_mag_bits(k: usize) -> usize {
    if k == 0 { DC_MAG_BITS } else { AC_MAG_BITS }
}

/// Constant-threshold unsigned comparator: returns `1` iff unsigned `x >= c`, where `1 <= c < 2^{x.len()}`.
///
/// Exploits trailing zeros of `c` and folds bit-0 carry at 0 ANDs; total cost is
/// `x.len() - c.trailing_zeros() - 1` ANDs.
pub fn ge_unsigned_const(env: &mut CircuitEnv<'_>, x: &[BitExpr], c: u64) -> BitExpr {
    let w = x.len();
    assert!((1..=62).contains(&w));
    assert!(c >= 1 && c < (1u64 << w));
    let tz = c.trailing_zeros() as usize;
    let c_hi = c >> tz;
    let xs = &x[tz..];
    let w2 = xs.len();
    // xs >= c_hi iff xs + (2^w2 - c_hi) >= 2^w2. Since c_hi is odd, k = 2^w2 - c_hi is odd.
    let k = (1u64 << w2) - c_hi;
    let mut carry = xs[0]; // k[0] == 1 => xs[0] & 1 = xs[0] (0 ANDs)
    for (i, &xi) in xs.iter().enumerate().skip(1) {
        if ((k >> i) & 1) != 0 {
            carry = env.or(xi, carry);
        } else {
            carry = env.and(xi, carry);
        }
    }
    carry
}

/// Check quantization of one signed FDCT output `dct_val` against a witness sign-magnitude
/// quotient `(q_sign, q_mag)` for a compile-time constant `q_val in 1..=255`.
///
/// Returns a single error wire `err` that is `0` iff `(q_sign, q_mag)` is the unique valid
/// canonical sign-magnitude quantization of `dct_val` by `8 * q_val` (ties away from zero)
/// and fits in `q_mag.len()` bits.
pub fn quantize_check_const_err(
    env: &mut CircuitEnv<'_>,
    dct_val: &[BitExpr],
    q_sign: BitExpr,
    q_mag: &[BitExpr],
    q_val: u8,
) -> BitExpr {
    assert!(q_val >= 1, "quantization factor must be >= 1");
    let d_len = dct_val.len();
    assert!((2..=30).contains(&d_len));
    let mag_bits = q_mag.len();
    assert!((1..=20).contains(&mag_bits));

    let d_sign = dct_val[d_len - 1];
    // |d| = d_xor_s + d_sign (d_xor_s is (d_len - 1)-bit unsigned, 0 ANDs).
    let d_xor_s: Vec<BitExpr> = dct_val[..d_len - 1]
        .iter()
        .map(|&b| env.xor2(b, d_sign))
        .collect();

    let max_d = 1u64 << (d_len - 1);
    let q_u64 = q_val as u64;
    let m_max = (max_d + 4 * q_u64) / (8 * q_u64);
    let active_bits = bits_needed_unsigned(m_max as u128).min(mag_bits);

    let mut errs: Vec<BitExpr> = Vec::new();
    // 1. Any bits of q_mag above active_bits must be zero.
    errs.extend_from_slice(&q_mag[active_bits..]);

    // 2. Sign matching + canonical zero: q_sign == (d_sign & nz).
    let nz = env.or_many(&q_mag[..active_bits]);
    let expected_sign = env.and(d_sign, nz);
    errs.push(env.xor2(q_sign, expected_sign));

    // 3. Exact shifted remainder u = (|d| + 4*Q - 8*Q*m_active) >> 3; require 0 <= u < Q.
    let m_active = &q_mag[..active_bits];
    let max_m_active = (1i128 << active_bits) - 1;
    let q_i128 = q_val as i128;
    let pre_max = (max_d as i128) + 4 * q_i128;
    let pre_min = 4 * q_i128 - 8 * q_i128 * max_m_active;
    let k_pow2 = if q_val.is_power_of_two() {
        Some(q_val.trailing_zeros() as usize)
    } else {
        None
    };
    let min_heap_w = k_pow2.map_or(4, |k| 4 + k);
    let heap_w = bits_needed_signed(pre_min, pre_max).max(min_heap_w);

    let mut heap = BitHeap::new(heap_w);
    heap.add_unsigned_shifted(&d_xor_s, 0);
    heap.push_bit(0, d_sign);
    heap.add_const(4 * q_i128);
    if let Some(k) = k_pow2 {
        // -8*Q*m = -(m << (3 + k)), 0 multiplier ANDs; check (u >> k) == 0 directly.
        heap.sub_unsigned_shifted(env, m_active, 3 + k);
        let u_hi = heap.reduce_drop_low(env, 3 + k);
        errs.extend_from_slice(&u_hi);
    } else {
        // -8*Q*m via CSD on unsigned m_active shifted by 3.
        for (sh, sgn) in crate::arith::csd(-(q_val as i64)) {
            if sgn > 0 {
                heap.add_unsigned_shifted(m_active, sh + 3);
            } else {
                heap.sub_unsigned_shifted(env, m_active, sh + 3);
            }
        }
        let u = heap.reduce_drop_low(env, 3);
        let b_q = bits_needed_unsigned((q_val - 1) as u128);
        // Require u >= 0 and u < 2^{b_q}: all upper bits u[b_q..] must be 0.
        if b_q < u.len() {
            errs.extend_from_slice(&u[b_q..]);
        }
        // Require u[0..b_q] < q_val (i.e. ge_unsigned_const == 0).
        let ge_q = ge_unsigned_const(env, &u[..b_q], q_val as u64);
        errs.push(ge_q);
    }

    env.or_many(&errs)
}

/// Assert exact quantization of one coefficient with a compile-time constant `q_val in 1..=255`.
pub fn quantize_check_const(
    env: &mut CircuitEnv<'_>,
    dct_val: &[BitExpr],
    q_sign: BitExpr,
    q_mag: &[BitExpr],
    q_val: u8,
) {
    let err = quantize_check_const_err(env, dct_val, q_sign, q_mag, q_val);
    env.assert_zero(err);
}

/// Check quantization of one signed FDCT output `dct_val` against a witness sign-magnitude
/// quotient `(q_sign, q_mag)` for a private 8-bit unsigned quantization entry `q_bits` (`Q in [1, 255]`).
///
/// When `check_q_nonzero` is `true`, also rejects `Q == 0` (set to `false` when the enclosing
/// MCU/block checks `Q != 0` once per shared quantization-table entry).
pub fn quantize_check_private_err(
    env: &mut CircuitEnv<'_>,
    dct_val: &[BitExpr],
    q_sign: BitExpr,
    q_mag: &[BitExpr],
    q_bits: &[BitExpr],
    check_q_nonzero: bool,
) -> BitExpr {
    let d_len = dct_val.len();
    assert!((2..=20).contains(&d_len));
    let mag_bits = q_mag.len();
    assert!((1..=16).contains(&mag_bits));
    assert_eq!(q_bits.len(), QUANT_BITS);

    let d_sign = dct_val[d_len - 1];
    let d_xor_s: Vec<BitExpr> = dct_val[..d_len - 1]
        .iter()
        .map(|&b| env.xor2(b, d_sign))
        .collect();

    let max_d = 1u64 << (d_len - 1);
    let max_a = (max_d + 4 * 255) >> 3;
    // Any partial product m[i] & Q[j] with i + j >= k_cut contributes >= 2^k_cut > max_a,
    // which is impossible for a valid quotient. For d_len = 14, max_a = 1151 => k_cut = 11.
    let k_cut = bits_needed_unsigned(max_a as u128);

    let mut errs: Vec<BitExpr> = Vec::new();
    if check_q_nonzero {
        let q_nz = env.or_many(q_bits);
        errs.push(env.not(q_nz));
    }

    // Top-down suffix-OR on q_mag starting at min_i = max(0, k_cut - 7) so each Q[j]
    // checks all forbidden high magnitude bits with a single AND gate.
    let min_i = k_cut.saturating_sub(QUANT_BITS - 1);
    let mut m_hi = vec![env.zero(); mag_bits + 1];
    if mag_bits > 0 {
        for i in (min_i.min(mag_bits)..mag_bits).rev() {
            m_hi[i] = env.or(q_mag[i], m_hi[i + 1]);
        }
    }

    // Overflow guard: for every j in 1..8 with i_min = k_cut - j < mag_bits, require Q[j] & m_hi[i_min] == 0.
    // Also if k_cut < mag_bits, bits m[k_cut..] cannot even pair with Q[0], so m_hi[k_cut] == 0.
    if k_cut < mag_bits {
        errs.push(m_hi[k_cut]);
    }
    for j in 1..QUANT_BITS {
        if k_cut >= j {
            let i_min = k_cut - j;
            if i_min < mag_bits {
                errs.push(env.and(q_bits[j], m_hi[i_min]));
            }
        } else {
            // j > k_cut: Q[j] & nz == 0
            errs.push(env.and(q_bits[j], m_hi[0]));
        }
    }

    // Reuse m_hi[min_i] to compute nz = OR(q_mag) without repeating upper OR gates.
    let low_end = min_i.min(mag_bits);
    let mut nz_terms = Vec::with_capacity(low_end + 1);
    nz_terms.extend_from_slice(&q_mag[..low_end]);
    if low_end < mag_bits {
        nz_terms.push(m_hi[low_end]);
    }
    let nz = env.or_many(&nz_terms);
    let expected_sign = env.and(d_sign, nz);
    errs.push(env.xor2(q_sign, expected_sign));

    // When all overflow guards hold, Q * m < 2^{k_cut + 1}, so
    // pre = |d| + 4*Q - 8*Q*m lies in [-(8 * (2^{k_cut+1} - 1)), max_d + 4*255].
    // For d_len = 14 (k_cut = 11), Q * m <= 3969, so pre in [-31752, 9212] (16-bit signed),
    // and u = pre >> 3 in [-3969, 1151] (13-bit signed).
    let heap_w = bits_needed_signed(-(8i128 << (k_cut + 1)) + 8, (max_d + 4 * 255) as i128);
    let mut heap = BitHeap::new(heap_w);
    heap.add_unsigned_shifted(&d_xor_s, 0);
    heap.push_bit(0, d_sign);
    heap.add_unsigned_shifted(q_bits, 2); // +4 * Q

    for (j, &qj) in q_bits.iter().enumerate() {
        let i_lim = if k_cut > j {
            mag_bits.min(k_cut - j)
        } else {
            0
        };
        for (i, &mi) in q_mag.iter().take(i_lim).enumerate() {
            let pp = env.and(mi, qj);
            let npp = env.not(pp);
            let col = i + j + 3;
            heap.push_bit(col, npp);
            heap.add_const(-(1i128 << col));
        }
    }

    let u = heap.reduce_drop_low(env, 3);
    // Require 0 <= u < Q (where Q < 256):
    // 1. All bits u[8..] must be 0 (guarantees u >= 0 and u < 256).
    if QUANT_BITS < u.len() {
        errs.extend_from_slice(&u[QUANT_BITS..]);
    }
    // 2. u[0..8] < Q (8-bit unsigned comparator).
    let lt_q = lt_unsigned(env, &u[..QUANT_BITS], q_bits);
    errs.push(env.not(lt_q));

    env.or_many(&errs)
}

/// Assert exact quantization of one coefficient with a private 8-bit `q_bits` (`Q in [1, 255]`).
pub fn quantize_check_private(
    env: &mut CircuitEnv<'_>,
    dct_val: &[BitExpr],
    q_sign: BitExpr,
    q_mag: &[BitExpr],
    q_bits: &[BitExpr],
) {
    let err = quantize_check_private_err(env, dct_val, q_sign, q_mag, q_bits, true);
    env.assert_zero(err);
}

/// Verify quantization of a full 64-coefficient natural-order FDCT block against a 705-bit
/// zig-zag sign-magnitude block with a compile-time constant DQT table (`dqt_zigzag`).
///
/// Returns a single error wire `err` (`0` iff all 64 slots satisfy the exact rounding rule
/// and canonical sign-magnitude representation).
pub fn quantize_block_const_err(
    env: &mut CircuitEnv<'_>,
    dct_natural: &[Vec<BitExpr>; 64],
    coef_bits_705: &[BitExpr],
    dqt_zigzag: &[u8; 64],
) -> BitExpr {
    assert_eq!(coef_bits_705.len(), COEF_BITS_PER_BLOCK);
    let mut errs = Vec::with_capacity(64);
    for z in 0..64 {
        let nat = ZIGZAG_TO_NATURAL[z];
        let off = coef_bit(z);
        let mag_w = slot_mag_bits(z);
        let q_sign = coef_bits_705[off];
        let q_mag = &coef_bits_705[off + 1..off + 1 + mag_w];
        errs.push(quantize_check_const_err(
            env,
            &dct_natural[nat],
            q_sign,
            q_mag,
            dqt_zigzag[z],
        ));
    }
    env.or_many(&errs)
}

/// Verify quantization of a full 64-coefficient natural-order FDCT block against a 705-bit
/// zig-zag sign-magnitude block with a private 8-bit DQT table (`dqt_zigzag`).
pub fn quantize_block_private_err(
    env: &mut CircuitEnv<'_>,
    dct_natural: &[Vec<BitExpr>; 64],
    coef_bits_705: &[BitExpr],
    dqt_zigzag: &[[BitExpr; QUANT_BITS]; 64],
    check_q_nonzero: bool,
) -> BitExpr {
    assert_eq!(coef_bits_705.len(), COEF_BITS_PER_BLOCK);
    let mut errs = Vec::with_capacity(64);
    for z in 0..64 {
        let nat = ZIGZAG_TO_NATURAL[z];
        let off = coef_bit(z);
        let mag_w = slot_mag_bits(z);
        let q_sign = coef_bits_705[off];
        let q_mag = &coef_bits_705[off + 1..off + 1 + mag_w];
        errs.push(quantize_check_private_err(
            env,
            &dct_natural[nat],
            q_sign,
            q_mag,
            &dqt_zigzag[z],
            check_q_nonzero,
        ));
    }
    env.or_many(&errs)
}

/// Naive unpruned constant-Q quantization check baseline (explicit `|d|` adder, full-width `8*Q*m`
/// ripple-carry multiply, and two signed comparators) for benchmark savings in `COUNTS-ENCODE.md`.
pub fn quantize_check_const_naive_err(
    env: &mut CircuitEnv<'_>,
    dct_val: &[BitExpr],
    q_sign: BitExpr,
    q_mag: &[BitExpr],
    q_val: u8,
) -> BitExpr {
    let d_len = dct_val.len();
    let w = 24usize;
    let d_sign = dct_val[d_len - 1];
    // Explicit |d| = mux(d_sign, -d, d)
    let d_ext = sign_extend(dct_val, w);
    let zero_w = const_signed(env, 0, w);
    let neg_d = sub_mod(env, &zero_w, &d_ext);
    let abs_d: Vec<BitExpr> = (0..w).map(|i| env.mux(d_sign, neg_d[i], d_ext[i])).collect();

    // Full ripple-carry 8*Q*m
    let mut m_signed = q_mag.to_vec();
    m_signed.push(env.zero());
    let prod = naive_mul_const_signed(env, &m_signed, 8 * (q_val as i64), w);
    let half = const_signed(env, 4 * (q_val as i64), w);
    let qval_c = const_signed(env, 8 * (q_val as i64), w);
    let lhs = add_mod(env, &abs_d, &half);
    let rem = sub_mod(env, &lhs, &prod);

    let lt_zero = lt_signed(env, &rem, &zero_w);
    let lt_qval = lt_signed(env, &rem, &qval_c);
    let ge_qval = env.not(lt_qval);

    let nz = env.or_many(q_mag);
    let exp_sign = env.and(d_sign, nz);
    let sign_err = env.xor2(q_sign, exp_sign);
    env.or_many(&[lt_zero, ge_qval, sign_err])
}

/// Naive unpruned private-Q quantization check baseline (explicit `|d|` adder, full `11b x 8b`
/// multiplier, and two 24-bit signed comparators) for benchmark savings in `COUNTS-ENCODE.md`.
pub fn quantize_check_private_naive_err(
    env: &mut CircuitEnv<'_>,
    dct_val: &[BitExpr],
    q_sign: BitExpr,
    q_mag: &[BitExpr],
    q_bits: &[BitExpr],
) -> BitExpr {
    let d_len = dct_val.len();
    let w = 24usize;
    let d_sign = dct_val[d_len - 1];
    let d_ext = sign_extend(dct_val, w);
    let zero_w = const_signed(env, 0, w);
    let neg_d = sub_mod(env, &zero_w, &d_ext);
    let abs_d: Vec<BitExpr> = (0..w).map(|i| env.mux(d_sign, neg_d[i], d_ext[i])).collect();

    // Full unpruned 8*Q*m in a 24-bit heap
    let mut h_prod = BitHeap::new(w);
    for (j, &qj) in q_bits.iter().enumerate() {
        for (i, &mi) in q_mag.iter().enumerate() {
            let pp = env.and(mi, qj);
            h_prod.push_bit(i + j + 3, pp);
        }
    }
    let prod = h_prod.reduce(env);

    let mut half = vec![env.zero(); w];
    half[2..10].copy_from_slice(q_bits);
    let mut qval = vec![env.zero(); w];
    qval[3..11].copy_from_slice(q_bits);

    let lhs = add_mod(env, &abs_d, &half);
    let rem = sub_mod(env, &lhs, &prod);

    let lt_zero = lt_signed(env, &rem, &zero_w);
    let lt_qval = lt_signed(env, &rem, &qval);
    let ge_qval = env.not(lt_qval);

    let q_nz = env.or_many(q_bits);
    let q_zero = env.not(q_nz);
    let nz = env.or_many(q_mag);
    let exp_sign = env.and(d_sign, nz);
    let sign_err = env.xor2(q_sign, exp_sign);
    env.or_many(&[q_zero, lt_zero, ge_qval, sign_err])
}
