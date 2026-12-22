//! GF(2^128) on 256-bit registers: two independent field elements per
//! `__m256i` (128-bit lane `i` = `{lo_i, hi_i}`, the in-memory layout of two
//! contiguous [`F128`]).
//!
//! The carry-less multiplier is chosen at compile time: with `vpclmulqdq`
//! one `VPCLMULQDQ ymm` forms both lanes' products; without it each lane
//! uses a 128-bit `PCLMULQDQ`. Both yield the same field elements as the
//! scalar multiplier (every 128-bit pattern is a canonical representative).
//!
//! The module is only compiled when `avx2` and `pclmulqdq` are enabled for
//! the whole crate, so the helpers carry no `#[target_feature]` attribute and
//! inline into their callers.

#[cfg(not(target_feature = "vpclmulqdq"))]
use core::arch::x86_64::{
    _mm_clmulepi64_si128, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_set_m128i,
};
#[cfg(target_feature = "vpclmulqdq")]
use core::arch::x86_64::_mm256_clmulepi64_epi128;
use core::arch::x86_64::{
    __m128i, __m256i, _mm_set_epi64x, _mm256_broadcastsi128_si256, _mm256_bslli_epi128,
    _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_set_epi64x, _mm256_setzero_si256,
    _mm256_storeu_si256, _mm256_xor_si256,
};

use crate::gf2_128::{F128, F256Unreduced};

/// Per-lane 64×64 carry-less product; `IMM` selects the qwords as in
/// `PCLMULQDQ` (bit 0: high qword of `a`, bit 4: high qword of `b`).
///
/// # Safety
/// Requires `avx2` and `pclmulqdq` (`vpclmulqdq` when compiled with it).
#[inline(always)]
pub unsafe fn clmul_x2<const IMM: i32>(a: __m256i, b: __m256i) -> __m256i {
    #[cfg(target_feature = "vpclmulqdq")]
    unsafe {
        _mm256_clmulepi64_epi128::<IMM>(a, b)
    }
    #[cfg(not(target_feature = "vpclmulqdq"))]
    unsafe {
        let lo = _mm_clmulepi64_si128::<IMM>(_mm256_castsi256_si128(a), _mm256_castsi256_si128(b));
        let hi = _mm_clmulepi64_si128::<IMM>(
            _mm256_extracti128_si256::<1>(a),
            _mm256_extracti128_si256::<1>(b),
        );
        _mm256_set_m128i(hi, lo)
    }
}

/// Per-lane reduction step: `t0 + x^64 · t1 (mod x^128 + x^7 + x^2 + x + 1)`.
///
/// # Safety
/// As [`clmul_x2`].
#[inline(always)]
unsafe fn reduce_x2(t0: __m256i, t1: __m256i) -> __m256i {
    unsafe {
        // Each lane = {lo: 0x87, hi: 0}; imm 0x01 = t1.hi × poly.lo.
        let poly = _mm256_set_epi64x(0, 0x87, 0, 0x87);
        let t0 = _mm256_xor_si256(t0, _mm256_bslli_epi128::<8>(t1));
        _mm256_xor_si256(t0, clmul_x2::<0x01>(t1, poly))
    }
}

/// Two independent GF(2^128) products: lane `i` of the result is
/// `x[i] · y[i]`. Four product CLMULs and two reduction CLMULs per lane.
///
/// # Safety
/// As [`clmul_x2`].
#[inline(always)]
pub unsafe fn ghash_mul_x2(x: __m256i, y: __m256i) -> __m256i {
    unsafe {
        let t1 = _mm256_xor_si256(clmul_x2::<0x01>(x, y), clmul_x2::<0x10>(x, y));
        let t2 = clmul_x2::<0x11>(x, y);
        let t1 = reduce_x2(t1, t2);
        let t0 = clmul_x2::<0x00>(x, y);
        reduce_x2(t0, t1)
    }
}

/// Load two contiguous `F128` (lane `i` = `p[i]`).
///
/// # Safety
/// `p` must point to two readable `F128`; requires `avx2`.
#[inline(always)]
pub unsafe fn f128x2_loadu(p: *const F128) -> __m256i {
    unsafe { _mm256_loadu_si256(p as *const __m256i) }
}

/// Store two contiguous `F128`.
///
/// # Safety
/// `p` must point to two writable `F128`; requires `avx2`.
#[inline(always)]
pub unsafe fn f128x2_storeu(p: *mut F128, v: __m256i) {
    unsafe { _mm256_storeu_si256(p as *mut __m256i, v) }
}

/// One `F128` as a 128-bit register.
///
/// # Safety
/// Requires `sse2` (baseline).
#[inline(always)]
pub unsafe fn f128_to_m128(a: F128) -> __m128i {
    unsafe { _mm_set_epi64x(a.hi as i64, a.lo as i64) }
}

/// The same `F128` in both lanes.
///
/// # Safety
/// Requires `avx2`.
#[inline(always)]
pub unsafe fn f128x2_splat(a: F128) -> __m256i {
    unsafe { _mm256_broadcastsi128_si256(f128_to_m128(a)) }
}

/// Split four contiguous `F128` held as `(v0, v1)` = `[e0, o0]`, `[e1, o1]`
/// into the even-index pair `[e0, e1]` and the odd-index pair `[o0, o1]`.
///
/// # Safety
/// Requires `avx2`.
#[inline(always)]
pub unsafe fn deinterleave_x2(v0: __m256i, v1: __m256i) -> (__m256i, __m256i) {
    unsafe {
        (
            _mm256_permute2x128_si256::<0x20>(v0, v1),
            _mm256_permute2x128_si256::<0x31>(v0, v1),
        )
    }
}

/// Two independent unreduced GF(2^128) product accumulators, one per lane.
///
/// Every product is widened with four CLMULs and XORed in without reduction;
/// each lane is reduced once at the end. Per lane the 256-bit value is
/// `lo + mid·x^64 + hi·x^128`, the limb split of [`F256Unreduced`]. Reduction
/// is linear over GF(2), so the result equals the sum of reduced products.
#[derive(Clone, Copy)]
pub struct WideGhashX2 {
    lo: __m256i,
    hi: __m256i,
    mid: __m256i,
}

impl WideGhashX2 {
    /// Empty accumulators.
    ///
    /// # Safety
    /// Requires `avx2`.
    #[inline(always)]
    pub unsafe fn zero() -> Self {
        let z = unsafe { _mm256_setzero_si256() };
        Self {
            lo: z,
            hi: z,
            mid: z,
        }
    }

    /// XOR the unreduced products `x[i] · y[i]` into lane `i`.
    ///
    /// # Safety
    /// As [`clmul_x2`].
    #[inline(always)]
    pub unsafe fn mul_acc(&mut self, x: __m256i, y: __m256i) {
        unsafe {
            self.lo = _mm256_xor_si256(self.lo, clmul_x2::<0x00>(x, y));
            self.hi = _mm256_xor_si256(self.hi, clmul_x2::<0x11>(x, y));
            let m = _mm256_xor_si256(clmul_x2::<0x01>(x, y), clmul_x2::<0x10>(x, y));
            self.mid = _mm256_xor_si256(self.mid, m);
        }
    }

    /// The two lanes as separate unreduced values `(lane 0, lane 1)`.
    ///
    /// # Safety
    /// Requires `avx2`.
    #[inline(always)]
    pub unsafe fn split(self) -> (F256Unreduced, F256Unreduced) {
        unsafe {
            let mut lo = [0u64; 4];
            let mut hi = [0u64; 4];
            let mut mid = [0u64; 4];
            _mm256_storeu_si256(lo.as_mut_ptr() as *mut __m256i, self.lo);
            _mm256_storeu_si256(hi.as_mut_ptr() as *mut __m256i, self.hi);
            _mm256_storeu_si256(mid.as_mut_ptr() as *mut __m256i, self.mid);
            let lane = |i: usize| F256Unreduced {
                r0: lo[2 * i],
                r1: lo[2 * i + 1] ^ mid[2 * i],
                r2: hi[2 * i] ^ mid[2 * i + 1],
                r3: hi[2 * i + 1],
            };
            (lane(0), lane(1))
        }
    }

    /// Both lanes XORed into one unreduced value.
    ///
    /// # Safety
    /// Requires `avx2`.
    #[inline(always)]
    pub unsafe fn fold(self) -> F256Unreduced {
        let (a, b) = unsafe { self.split() };
        a ^ b
    }
}

#[cfg(test)]
mod tests {
    use super::{WideGhashX2, f128x2_loadu, f128x2_splat, f128x2_storeu, ghash_mul_x2};

    #[test]
    fn wide_accumulator_matches_scalar() {
        let mut state = 0x1234_5678_9ABC_DEF1_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut want = [F128::ZERO; 2];
        // SAFETY: this module only compiles with avx2 + pclmulqdq.
        let mut acc = unsafe { WideGhashX2::zero() };
        for _ in 0..37 {
            let xs = [F128::new(next(), next()), F128::new(next(), next())];
            let ys = [F128::new(next(), next()), F128::new(next(), next())];
            want[0] += xs[0] * ys[0];
            want[1] += xs[1] * ys[1];
            unsafe { acc.mul_acc(f128x2_loadu(xs.as_ptr()), f128x2_loadu(ys.as_ptr())) };
        }
        let (l0, l1) = unsafe { acc.split() };
        assert_eq!([l0.reduce(), l1.reduce()], want);
        assert_eq!(unsafe { acc.fold() }.reduce(), want[0] + want[1]);
    }

    use crate::gf2_128::F128;

    #[test]
    fn mul_x2_matches_scalar() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut cases: Vec<(F128, F128)> = vec![
            (F128::ZERO, F128::ONE),
            (F128::ONE, F128::ONE),
            (F128::new(u64::MAX, u64::MAX), F128::new(u64::MAX, u64::MAX)),
            (F128::new(0, 1 << 63), F128::new(0, 1 << 63)),
            (F128::new(0, 1 << 63), F128::new(2, 0)),
        ];
        for _ in 0..500 {
            cases.push((F128::new(next(), next()), F128::new(next(), next())));
        }
        for pair in cases.chunks(2) {
            let (a0, b0) = pair[0];
            let (a1, b1) = pair[pair.len() - 1];
            let xs = [a0, a1];
            let ys = [b0, b1];
            let mut got = [F128::ZERO; 2];
            // SAFETY: this module only compiles with avx2 + pclmulqdq.
            unsafe {
                let p = ghash_mul_x2(f128x2_loadu(xs.as_ptr()), f128x2_loadu(ys.as_ptr()));
                f128x2_storeu(got.as_mut_ptr(), p);
            }
            assert_eq!(got, [a0 * b0, a1 * b1]);
            let mut got = [F128::ZERO; 2];
            unsafe {
                let p = ghash_mul_x2(f128x2_loadu(xs.as_ptr()), f128x2_splat(b0));
                f128x2_storeu(got.as_mut_ptr(), p);
            }
            assert_eq!(got, [a0 * b0, a1 * b0]);
        }
    }
}
