//! Minimal-AND Boolean arithmetic gadgets for Flock R1CS.
//!
//! All multi-bit words are little-endian (`bit 0` is LSB).
//! Every function documents exact two's-complement or unsigned bit-width bounds.

use crate::{BitExpr, CircuitEnv};

/// Minimum two's-complement signed bit width capable of representing `[min, max]`.
pub const fn bits_needed_signed(min: i128, max: i128) -> usize {
    let mut w = 1usize;
    while w <= 127 {
        let lo = -(1i128 << (w - 1));
        let hi = (1i128 << (w - 1)) - 1;
        if min >= lo && max <= hi {
            return w;
        }
        w += 1;
    }
    128
}

/// Minimum unsigned bit width capable of representing `[0, max]`.
pub const fn bits_needed_unsigned(max: u128) -> usize {
    if max == 0 {
        return 1;
    }
    (128 - max.leading_zeros()) as usize
}

/// Constant unsigned word of width `bits` (0 ANDs).
pub fn const_unsigned(env: &CircuitEnv<'_>, val: u64, bits: usize) -> Vec<BitExpr> {
    (0..bits)
        .map(|i| env.const_bit(((val >> i) & 1) != 0))
        .collect()
}

/// Constant signed two's-complement word of width `bits` (0 ANDs).
pub fn const_signed(env: &CircuitEnv<'_>, val: i64, bits: usize) -> Vec<BitExpr> {
    (0..bits)
        .map(|i| env.const_bit(((val >> i) & 1) != 0))
        .collect()
}

/// Sign-extend a two's-complement word to `new_width >= word.len()` (0 ANDs).
pub fn sign_extend(word: &[BitExpr], new_width: usize) -> Vec<BitExpr> {
    assert!(!word.is_empty() && new_width >= word.len());
    let sign = *word.last().unwrap();
    let mut out = Vec::with_capacity(new_width);
    out.extend_from_slice(word);
    out.resize(new_width, sign);
    out
}

/// Zero-extend an unsigned word to `new_width >= word.len()` (0 ANDs).
pub fn zero_extend(env: &CircuitEnv<'_>, word: &[BitExpr], new_width: usize) -> Vec<BitExpr> {
    assert!(new_width >= word.len());
    let mut out = Vec::with_capacity(new_width);
    out.extend_from_slice(word);
    out.resize(new_width, env.zero());
    out
}

/// Logical/arithmetic left shift by `k` bits (0 ANDs).
pub fn shl(env: &CircuitEnv<'_>, word: &[BitExpr], k: usize) -> Vec<BitExpr> {
    let mut out = vec![env.zero(); k + word.len()];
    out[k..].copy_from_slice(word);
    out
}

/// Arithmetic right shift of a signed word by `k` bits (0 ANDs).
/// Returns `word.len() - k` bits (or 1 sign bit if `k >= word.len()`).
pub fn shr_arith(word: &[BitExpr], k: usize) -> Vec<BitExpr> {
    assert!(!word.is_empty());
    if k >= word.len() {
        vec![*word.last().unwrap()]
    } else {
        word[k..].to_vec()
    }
}

/// Toggle MSB of an 8-bit unsigned value `x in [0, 255]` to obtain two's-complement
/// signed 8-bit `x - 128 in [-128, 127]` (0 ANDs).
pub fn u8_sub_128_signed(env: &mut CircuitEnv<'_>, x: &[BitExpr]) -> Vec<BitExpr> {
    assert_eq!(x.len(), 8);
    let mut out = x.to_vec();
    out[7] = env.not(out[7]);
    out
}

/// Half adder (2:2 compressor): returns `(sum, carry)`.
/// Costs 1 AND gate (or 0 when either input is constant or inputs are equal/complementary).
pub fn half_adder(env: &mut CircuitEnv<'_>, a: BitExpr, b: BitExpr) -> (BitExpr, BitExpr) {
    let sum = env.xor2(a, b);
    let carry = env.and(a, b);
    (sum, carry)
}

/// Full adder (3:2 compressor): returns `(sum, carry)`.
///
/// Uses `maj(a, b, c) = p ^ ((x ^ p) & (y ^ p))` where `p` is chosen as the
/// operand with the smallest estimated support, keeping Flock's normalized
/// support sizes small while costing at most 1 AND gate.
pub fn full_adder(
    env: &mut CircuitEnv<'_>,
    a: BitExpr,
    b: BitExpr,
    c: BitExpr,
) -> (BitExpr, BitExpr) {
    // Fast paths for constants.
    if let Some(va) = a.as_const() {
        return full_adder_const(env, b, c, va);
    }
    if let Some(vb) = b.as_const() {
        return full_adder_const(env, a, c, vb);
    }
    if let Some(vc) = c.as_const() {
        return full_adder_const(env, a, b, vc);
    }

    // Fast paths for identical or complementary inputs (0 ANDs).
    if let (Some((i1, n1)), Some((i2, n2))) = (a.canon(), b.canon())
        && i1 == i2 {
            return if n1 == n2 {
                (c, a)
            } else {
                (env.not(c), c)
            };
        }
    if let (Some((i1, n1)), Some((i3, n3))) = (a.canon(), c.canon())
        && i1 == i3 {
            return if n1 == n3 {
                (b, a)
            } else {
                (env.not(b), b)
            };
        }
    if let (Some((i2, n2)), Some((i3, n3))) = (b.canon(), c.canon())
        && i2 == i3 {
            return if n2 == n3 {
                (a, b)
            } else {
                (env.not(a), a)
            };
        }

    // Pick lowest-support wire as pivot so carry = pivot ^ prod stays low-support.
    let (pivot, x, y) = if a.support_est() <= b.support_est() && a.support_est() <= c.support_est()
    {
        (a, b, c)
    } else if b.support_est() <= c.support_est() {
        (b, a, c)
    } else {
        (c, a, b)
    };

    let sum = env.xor3(a, b, c);
    let xp = env.xor2(x, pivot);
    let yp = env.xor2(y, pivot);
    let prod = env.and(xp, yp);
    let carry = env.xor2(pivot, prod);
    (sum, carry)
}

/// Full adder carry only (skips computing `sum` XOR when the sum bit is discarded).
pub fn full_adder_carry_only(
    env: &mut CircuitEnv<'_>,
    a: BitExpr,
    b: BitExpr,
    c: BitExpr,
) -> BitExpr {
    if let Some(va) = a.as_const() {
        return if va { env.or(b, c) } else { env.and(b, c) };
    }
    if let Some(vb) = b.as_const() {
        return if vb { env.or(a, c) } else { env.and(a, c) };
    }
    if let Some(vc) = c.as_const() {
        return if vc { env.or(a, b) } else { env.and(a, b) };
    }
    if let (Some((i1, n1)), Some((i2, n2))) = (a.canon(), b.canon())
        && i1 == i2 {
            return if n1 == n2 { a } else { c };
        }
    if let (Some((i1, n1)), Some((i3, n3))) = (a.canon(), c.canon())
        && i1 == i3 {
            return if n1 == n3 { a } else { b };
        }
    if let (Some((i2, n2)), Some((i3, n3))) = (b.canon(), c.canon())
        && i2 == i3 {
            return if n2 == n3 { b } else { a };
        }
    let (pivot, x, y) = if a.support_est() <= b.support_est() && a.support_est() <= c.support_est()
    {
        (a, b, c)
    } else if b.support_est() <= c.support_est() {
        (b, a, c)
    } else {
        (c, a, b)
    };
    let xp = env.xor2(x, pivot);
    let yp = env.xor2(y, pivot);
    let prod = env.and(xp, yp);
    env.xor2(pivot, prod)
}

fn full_adder_const(
    env: &mut CircuitEnv<'_>,
    x: BitExpr,
    y: BitExpr,
    k: bool,
) -> (BitExpr, BitExpr) {
    if !k {
        half_adder(env, x, y)
    } else {
        // sum = x ^ y ^ 1, carry = x | y
        let xy = env.xor2(x, y);
        let sum = env.not(xy);
        let carry = env.or(x, y);
        (sum, carry)
    }
}

/// Ripple-carry addition of two `n`-bit words modulo `2^n` (`n - 1` ANDs).
pub fn add_mod(env: &mut CircuitEnv<'_>, a: &[BitExpr], b: &[BitExpr]) -> Vec<BitExpr> {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut out = Vec::with_capacity(n);
    let mut carry = env.zero();
    for i in 0..n {
        if i + 1 < n {
            let (s, c) = full_adder(env, a[i], b[i], carry);
            out.push(s);
            carry = c;
        } else {
            out.push(env.xor3(a[i], b[i], carry));
        }
    }
    out
}

/// Ripple-carry subtraction `a - b` modulo `2^n` (`n - 1` ANDs).
pub fn sub_mod(env: &mut CircuitEnv<'_>, a: &[BitExpr], b: &[BitExpr]) -> Vec<BitExpr> {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut out = Vec::with_capacity(n);
    let mut carry = env.one();
    for i in 0..n {
        let nb = env.not(b[i]);
        if i + 1 < n {
            let (s, c) = full_adder(env, a[i], nb, carry);
            out.push(s);
            carry = c;
        } else {
            out.push(env.xor3(a[i], nb, carry));
        }
    }
    out
}

/// Exact non-overflowing ripple-carry addition of two `n`-bit signed words (`n + 1` output bits, `n` ANDs).
pub fn add_signed_exact(env: &mut CircuitEnv<'_>, a: &[BitExpr], b: &[BitExpr]) -> Vec<BitExpr> {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut out = Vec::with_capacity(n + 1);
    let mut carry = env.zero();
    for i in 0..n {
        let (s, c) = full_adder(env, a[i], b[i], carry);
        out.push(s);
        carry = c;
    }
    out.push(env.xor3(a[n - 1], b[n - 1], carry));
    out
}

/// Exact non-overflowing ripple-carry subtraction `a - b` of two `n`-bit signed words (`n + 1` output bits, `n` ANDs).
pub fn sub_signed_exact(env: &mut CircuitEnv<'_>, a: &[BitExpr], b: &[BitExpr]) -> Vec<BitExpr> {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut out = Vec::with_capacity(n + 1);
    let mut carry = env.one();
    for i in 0..n {
        let nb = env.not(b[i]);
        let (s, c) = full_adder(env, a[i], nb, carry);
        out.push(s);
        carry = c;
    }
    let nb_msb = env.not(b[n - 1]);
    out.push(env.xor3(a[n - 1], nb_msb, carry));
    out
}

/// Exact non-overflowing ripple-carry addition of two `n`-bit unsigned words (`n + 1` output bits, `n` ANDs).
pub fn add_unsigned_exact(env: &mut CircuitEnv<'_>, a: &[BitExpr], b: &[BitExpr]) -> Vec<BitExpr> {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut out = Vec::with_capacity(n + 1);
    let mut carry = env.zero();
    for i in 0..n {
        let (s, c) = full_adder(env, a[i], b[i], carry);
        out.push(s);
        carry = c;
    }
    out.push(carry);
    out
}

/// Simultaneous butterfly `(a + b, a - b)` of two signed words into width `out_width`.
///
/// Shares the bit-0 AND gate: `carry_sub[1] = 1 ^ b[0] ^ (a[0] & b[0]) = 1 ^ b[0] ^ carry_add[1]`,
/// saving 1 AND gate per butterfly pair over independent add/sub.
pub fn butterfly_signed(
    env: &mut CircuitEnv<'_>,
    a: &[BitExpr],
    b: &[BitExpr],
    out_width: usize,
    drop_low: usize,
) -> (Vec<BitExpr>, Vec<BitExpr>) {
    assert!(!a.is_empty() && !b.is_empty());
    assert!(out_width >= a.len() && out_width >= b.len());
    assert!(drop_low < out_width);

    let a_bit = |i: usize| a[i.min(a.len() - 1)];
    let b_bit = |i: usize| b[i.min(b.len() - 1)];

    let mut sum_out = Vec::with_capacity(out_width - drop_low);
    let mut diff_out = Vec::with_capacity(out_width - drop_low);

    // Bit 0: share p0 = a0 & b0 between add (c_add = p0) and sub (c_sub = 1 ^ b0 ^ p0).
    let a0 = a_bit(0);
    let b0 = b_bit(0);
    let p0 = env.and(a0, b0);
    if drop_low == 0 {
        let s0 = env.xor2(a0, b0);
        sum_out.push(s0);
        diff_out.push(s0);
    }
    let mut c_add = p0;
    let mut c_sub = env.xor3(env.one(), b0, p0);

    for i in 1..out_width {
        let ai = a_bit(i);
        let bi = b_bit(i);
        let nbi = env.not(bi);
        if i + 1 < out_width {
            if i < drop_low {
                c_add = full_adder_carry_only(env, ai, bi, c_add);
                c_sub = full_adder_carry_only(env, ai, nbi, c_sub);
            } else {
                let (sa, ca) = full_adder(env, ai, bi, c_add);
                let (sd, cd) = full_adder(env, ai, nbi, c_sub);
                sum_out.push(sa);
                diff_out.push(sd);
                c_add = ca;
                c_sub = cd;
            }
        } else {
            sum_out.push(env.xor3(ai, bi, c_add));
            diff_out.push(env.xor3(ai, nbi, c_sub));
        }
    }
    (sum_out, diff_out)
}

/// Canonical Signed-Digit (CSD) recoding of an integer `c`.
///
/// Returns `(shift, sign)` pairs with `sign in {-1, +1}` and no two adjacent shifts,
/// satisfying `sum(sign * (1 << shift)) == c`.
pub fn csd(c: i64) -> Vec<(usize, i8)> {
    let neg = c < 0;
    let mut n = c.unsigned_abs();
    let mut terms = Vec::new();
    let mut shift = 0usize;
    while n != 0 {
        if (n & 1) != 0 {
            if (n & 2) != 0 {
                terms.push((shift, -1i8));
                n += 1;
            } else {
                terms.push((shift, 1i8));
                n -= 1;
            }
        }
        n >>= 1;
        shift += 1;
    }
    if neg {
        for (_, sgn) in &mut terms {
            *sgn = -*sgn;
        }
    }
    terms
}

/// Column-wise carry-save bit-heap for multi-operand signed/unsigned addition modulo `2^width`.
///
/// Exploits four zero-AND algebraic simplifications:
/// 1. Sign-extension compression: a signed `w`-bit term contributes only `w` bits (inverting its
///    sign bit at column `w - 1` and accumulating `-2^{shift + w - 1}` into `const_acc`), eliminating
///    all upper sign-extension bits.
/// 2. Negation folding: `-x = ~x + 1` folds the `+1` into `const_acc`.
/// 3. Constant and duplicate/complement cancellation within each column before compressors run.
/// 4. LSB-to-MSB full-adder-first reduction, achieving the minimum FA+HA count for the heap while
///    choosing lowest-support pivots and omitting discarded sum XORs below `drop_low`.
pub struct BitHeap {
    width: usize,
    cols: Vec<Vec<BitExpr>>,
    const_acc: i128,
}

impl BitHeap {
    /// Create an empty bit-heap computing a `width`-bit two's-complement or unsigned result.
    pub fn new(width: usize) -> Self {
        assert!((1..=126).contains(&width));
        Self {
            width,
            cols: vec![Vec::new(); width],
            const_acc: 0,
        }
    }

    /// Add an integer constant (including rounding offsets or level shifts) into the heap.
    #[inline]
    pub fn add_const(&mut self, c: i128) {
        self.const_acc += c;
    }

    /// Push a single weighted bit at column `col` (0-indexed).
    #[inline]
    pub fn push_bit(&mut self, col: usize, bit: BitExpr) {
        if col >= self.width {
            return;
        }
        match bit.as_const() {
            Some(false) => {}
            Some(true) => self.const_acc += 1i128 << col,
            None => self.cols[col].push(bit),
        }
    }

    /// Add `+(word << shift)` where `word` is an unsigned integer.
    pub fn add_unsigned_shifted(&mut self, word: &[BitExpr], shift: usize) {
        for (i, &b) in word.iter().enumerate() {
            self.push_bit(shift + i, b);
        }
    }

    /// Subtract `-(word << shift)` where `word` is an unsigned integer.
    ///
    /// Uses `-u = sum_i (~u_i) * 2^i - (2^w - 1)`.
    pub fn sub_unsigned_shifted(
        &mut self,
        env: &mut CircuitEnv<'_>,
        word: &[BitExpr],
        shift: usize,
    ) {
        let w = word.len();
        for (i, &b) in word.iter().enumerate() {
            if shift + i < self.width {
                let nb = env.not(b);
                self.push_bit(shift + i, nb);
            }
        }
        if shift < self.width {
            let offset = -(((1i128 << w) - 1) << shift);
            self.const_acc += offset;
        }
    }

    /// Add `+(word << shift)` where `word` is a two's-complement signed integer.
    ///
    /// Uses `x = (~x_{w-1}) * 2^{w-1} + sum_{i<w-1} x_i 2^i - 2^{w-1}` so zero
    /// sign-extension bits are added above column `shift + w - 1`.
    pub fn add_signed_shifted(
        &mut self,
        env: &mut CircuitEnv<'_>,
        word: &[BitExpr],
        shift: usize,
    ) {
        let w = word.len();
        assert!(w >= 1);
        for (i, &b) in word.iter().take(w - 1).enumerate() {
            self.push_bit(shift + i, b);
        }
        let msb_col = shift + w - 1;
        if msb_col < self.width {
            let nmsb = env.not(word[w - 1]);
            self.push_bit(msb_col, nmsb);
            self.const_acc -= 1i128 << msb_col;
        }
    }

    /// Subtract `-(word << shift)` where `word` is a two's-complement signed integer.
    ///
    /// Uses `-x = x_{w-1} * 2^{w-1} + sum_{i<w-1} (~x_i) 2^i - 2^{w-1} + 1`.
    pub fn sub_signed_shifted(
        &mut self,
        env: &mut CircuitEnv<'_>,
        word: &[BitExpr],
        shift: usize,
    ) {
        let w = word.len();
        assert!(w >= 1);
        for (i, &b) in word.iter().take(w - 1).enumerate() {
            if shift + i < self.width {
                let nb = env.not(b);
                self.push_bit(shift + i, nb);
            }
        }
        let msb_col = shift + w - 1;
        if msb_col < self.width {
            self.push_bit(msb_col, word[w - 1]);
            self.const_acc -= 1i128 << msb_col;
        }
        if shift < self.width {
            self.const_acc += 1i128 << shift;
        }
    }

    /// Add `c * word` for a compile-time constant `c` and a signed `word` via CSD recoding.
    pub fn add_signed_const_mul(
        &mut self,
        env: &mut CircuitEnv<'_>,
        word: &[BitExpr],
        c: i64,
    ) {
        for (shift, sgn) in csd(c) {
            if sgn > 0 {
                self.add_signed_shifted(env, word, shift);
            } else {
                self.sub_signed_shifted(env, word, shift);
            }
        }
    }

    /// Add `(c * word) << extra_shift` for a compile-time constant `c` and a signed `word`.
    pub fn add_signed_const_mul_shifted(
        &mut self,
        env: &mut CircuitEnv<'_>,
        word: &[BitExpr],
        c: i64,
        extra_shift: usize,
    ) {
        for (shift, sgn) in csd(c) {
            if sgn > 0 {
                self.add_signed_shifted(env, word, shift + extra_shift);
            } else {
                self.sub_signed_shifted(env, word, shift + extra_shift);
            }
        }
    }

    /// Add `c * word` for a compile-time constant `c` and an unsigned `word` via CSD recoding.
    pub fn add_unsigned_const_mul(
        &mut self,
        env: &mut CircuitEnv<'_>,
        word: &[BitExpr],
        c: i64,
    ) {
        for (shift, sgn) in csd(c) {
            if sgn > 0 {
                self.add_unsigned_shifted(word, shift);
            } else {
                self.sub_unsigned_shifted(env, word, shift);
            }
        }
    }

    /// Reduce the heap to a single `width`-bit wire bundle.
    pub fn reduce(self, env: &mut CircuitEnv<'_>) -> Vec<BitExpr> {
        self.reduce_drop_low(env, 0)
    }

    /// Reduce the heap and discard the lowest `drop_low` sum bits (exact right shift by `drop_low`).
    ///
    /// Carries from columns `0..drop_low` into column `drop_low` are computed exactly;
    /// final sum XORs in columns `< drop_low` are omitted.
    pub fn reduce_drop_low(mut self, env: &mut CircuitEnv<'_>, drop_low: usize) -> Vec<BitExpr> {
        assert!(drop_low < self.width);
        let mask = (1u128 << self.width) - 1;
        let mut const_bits = (self.const_acc as u128) & mask;
        let mut out = Vec::with_capacity(self.width - drop_low);

        for col in 0..self.width {
            let need_sum = col >= drop_low;
            let is_top = col + 1 == self.width;
            let mut bits = std::mem::take(&mut self.cols[col]);
            let mut k_bit = ((const_bits >> col) & 1) != 0;

            if is_top {
                if k_bit {
                    bits.push(env.one());
                }
                if need_sum {
                    out.push(env.xor_many(&bits));
                }
                break;
            }

            // First fold any duplicate or complementary canonical wire pairs at 0 ANDs:
            //   x + x  -> carry x to col+1
            //   x + ~x -> constant 1 in col (if k_bit was already 1, carry 1 to col+1)
            let mut dyn_bits: Vec<BitExpr> = Vec::with_capacity(bits.len());
            for bit in bits {
                match bit.as_const() {
                    Some(false) => continue,
                    Some(true) => {
                        if k_bit {
                            k_bit = false;
                            const_bits = const_bits.wrapping_add(1u128 << (col + 1)) & mask;
                        } else {
                            k_bit = true;
                        }
                        continue;
                    }
                    None => {}
                }
                if let Some((id, neg)) = bit.canon()
                    && let Some(pos) = dyn_bits
                        .iter()
                        .position(|other| other.canon().is_some_and(|(oid, _)| oid == id))
                    {
                        let other = dyn_bits.swap_remove(pos);
                        let (_, other_neg) = other.canon().unwrap();
                        if neg == other_neg {
                            // x + x = 2*x
                            self.cols[col + 1].push(bit);
                        } else if k_bit {
                            // x + ~x + 1 = 2
                            k_bit = false;
                            const_bits = const_bits.wrapping_add(1u128 << (col + 1)) & mask;
                        } else {
                            // x + ~x = 1
                            k_bit = true;
                        }
                        continue;
                    }
                dyn_bits.push(bit);
            }

            // Process dynamic bits in ascending support order so carries stay low-support.
            dyn_bits.sort_by_key(|b| b.support_est());
            let mut queue = std::collections::VecDeque::from(dyn_bits);

            // Reduce triples with full adders until <= 2 dynamic bits remain.
            while queue.len() >= 3 {
                let a = queue.pop_front().unwrap();
                let b = queue.pop_front().unwrap();
                let c = queue.pop_front().unwrap();
                if queue.is_empty() && !k_bit && !need_sum {
                    let carry = full_adder_carry_only(env, a, b, c);
                    self.cols[col + 1].push(carry);
                    break;
                }
                let (s, carry) = full_adder(env, a, b, c);
                self.cols[col + 1].push(carry);
                queue.push_back(s);
            }

            // Finish the remaining 0, 1, or 2 dynamic bits plus optional constant bit k_bit.
            match (queue.len(), k_bit) {
                (0, false) => {
                    if need_sum {
                        out.push(env.zero());
                    }
                }
                (0, true) => {
                    if need_sum {
                        out.push(env.one());
                    }
                }
                (1, false) => {
                    let s = queue.pop_front().unwrap();
                    if need_sum {
                        out.push(s);
                    }
                }
                (1, true) => {
                    // HA(x, 1) = (~x, x): 0 ANDs!
                    let x = queue.pop_front().unwrap();
                    self.cols[col + 1].push(x);
                    if need_sum {
                        out.push(env.not(x));
                    }
                }
                (2, false) => {
                    let a = queue.pop_front().unwrap();
                    let b = queue.pop_front().unwrap();
                    if need_sum {
                        let (s, carry) = half_adder(env, a, b);
                        self.cols[col + 1].push(carry);
                        out.push(s);
                    } else {
                        let carry = env.and(a, b);
                        self.cols[col + 1].push(carry);
                    }
                }
                (2, true) => {
                    let a = queue.pop_front().unwrap();
                    let b = queue.pop_front().unwrap();
                    if need_sum {
                        let (s, carry) = full_adder(env, a, b, env.one());
                        self.cols[col + 1].push(carry);
                        out.push(s);
                    } else {
                        let carry = env.or(a, b);
                        self.cols[col + 1].push(carry);
                    }
                }
                _ => unreachable!(),
            }
        }

        out
    }
}

/// Rounding arithmetic right shift `(sum + (1 << (shift - 1))) >> shift` folded into a [`BitHeap`].
pub fn descale_heap(env: &mut CircuitEnv<'_>, mut heap: BitHeap, shift: usize) -> Vec<BitExpr> {
    assert!(shift >= 1 && shift < heap.width);
    heap.add_const(1i128 << (shift - 1));
    heap.reduce_drop_low(env, shift)
}

/// Fast clamp of a signed 10-bit integer guaranteed to lie in `[-256, 511]` to `[0, 255]`.
///
/// For any `x in [-256, 511]`, `x < 0` implies `(x[9], x[8]) == (1, 1)`, so `x[8]` alone
/// detects out-of-range saturation and `!x[9]` selects the saturated value (`0` vs `255`):
/// `out[i] = x[i] ^ (x[8] & (x[i] ^ x[9] ^ 1))` — exactly **8 AND gates**.
pub fn clamp_s10_ge_neg256_to_u8(env: &mut CircuitEnv<'_>, x: &[BitExpr]) -> [BitExpr; 8] {
    assert_eq!(x.len(), 10);
    let sat = x[8];
    let clamp_val = env.not(x[9]);
    std::array::from_fn(|i| env.mux(sat, clamp_val, x[i]))
}

/// General clamp of any signed `w`-bit two's-complement integer (`w >= 9`) to `[0, 255]`.
///
/// Uses `sat = OR(x[8..w])` (`w - 9` ANDs) and `out[i] = mux(sat, !x[w-1], x[i])` (8 ANDs):
/// - If `x < 0`: `x[w-1] == 1 => sat == 1 => out[i] = 0`.
/// - If `x >= 256`: `x[w-1] == 0` and some `x[8..w-1] == 1 => sat == 1 => out[i] = 1`.
/// - If `0 <= x <= 255`: all `x[8..w] == 0 => sat == 0 => out[i] = x[i]`.
///
/// Total cost: **`w - 1` AND gates** (or 8 ANDs for `w == 9`).
pub fn clamp_signed_to_u8(env: &mut CircuitEnv<'_>, x: &[BitExpr]) -> [BitExpr; 8] {
    let w = x.len();
    assert!(w >= 9);
    let sign = x[w - 1];
    if w == 9 {
        // Range [-256, 255]: overflow >= 256 is impossible; only clamp negative to 0.
        let not_neg = env.not(sign);
        return std::array::from_fn(|i| env.and(x[i], not_neg));
    }
    let sat = env.or_many(&x[8..w]);
    let clamp_val = env.not(sign);
    std::array::from_fn(|i| env.mux(sat, clamp_val, x[i]))
}

/// Unsigned less-than comparator `a < b` on two equal-width unsigned words (`n` ANDs).
pub fn lt_unsigned(env: &mut CircuitEnv<'_>, a: &[BitExpr], b: &[BitExpr]) -> BitExpr {
    assert_eq!(a.len(), b.len());
    let mut borrow = env.zero();
    for i in 0..a.len() {
        // borrow_out = (~a & b) | ((~a ^ b) & borrow) = maj(~a, b, borrow)
        let na = env.not(a[i]);
        borrow = full_adder_carry_only(env, na, b[i], borrow);
    }
    borrow
}

/// Signed two's-complement less-than comparator `a < b` on two equal-width signed words (`n` ANDs).
pub fn lt_signed(env: &mut CircuitEnv<'_>, a: &[BitExpr], b: &[BitExpr]) -> BitExpr {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    assert!(n >= 1);
    let mut a_flipped = a.to_vec();
    let mut b_flipped = b.to_vec();
    a_flipped[n - 1] = env.not(a_flipped[n - 1]);
    b_flipped[n - 1] = env.not(b_flipped[n - 1]);
    lt_unsigned(env, &a_flipped, &b_flipped)
}

/// Naive ripple-carry multi-operand addition baseline (for comparing savings in benchmarks).
pub fn naive_add_many_signed(
    env: &mut CircuitEnv<'_>,
    terms: &[Vec<BitExpr>],
    width: usize,
    const_val: i64,
) -> Vec<BitExpr> {
    let mut acc = const_signed(env, const_val, width);
    for t in terms {
        let ext = sign_extend(t, width);
        acc = add_mod(env, &acc, &ext);
    }
    acc
}

/// Naive ripple-carry multiplication of a signed word by a compile-time constant (for baseline comparison).
pub fn naive_mul_const_signed(
    env: &mut CircuitEnv<'_>,
    word: &[BitExpr],
    c: i64,
    out_width: usize,
) -> Vec<BitExpr> {
    let neg = c < 0;
    let abs_c = c.unsigned_abs();
    let mut acc = const_signed(env, 0, out_width);
    for bit in 0..64 {
        if ((abs_c >> bit) & 1) != 0 {
            let shifted = sign_extend(&shl(env, word, bit), out_width.max(word.len() + bit));
            let trunc = &shifted[..out_width];
            acc = if neg {
                sub_mod(env, &acc, trunc)
            } else {
                add_mod(env, &acc, trunc)
            };
        }
    }
    acc
}
