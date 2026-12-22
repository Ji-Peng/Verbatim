//! 256-bit (AVX2) kernels for the multilinear zerocheck rounds.
//!
//! Used by x86-64 builds with AVX2 and PCLMULQDQ but without AVX-512. Field
//! products run two per 256-bit register (`VPCLMULQDQ ymm` when compiled with
//! `vpclmulqdq`, otherwise 128-bit `PCLMULQDQ`), and message accumulation
//! defers the reduction. All outputs equal the portable path's.

use core::arch::x86_64::{
    __m128i, __m256i, _mm_load_si128, _mm_setzero_si128, _mm_sfence, _mm_storeu_si128,
    _mm_stream_si128, _mm_xor_si128, _mm256_castsi256_si128, _mm256_extracti128_si256,
    _mm256_permute2x128_si256, _mm256_set_m128i, _mm256_xor_si256,
};

use crate::field::{
    F128, F256Unreduced,
    gf2_128::x86_avx2::{
        WideGhashX2, deinterleave_x2, f128x2_loadu, f128x2_splat, f128x2_storeu, ghash_mul_x2,
    },
};

/// Table fold of the four rows of one round-2 pair: each row's eight bytes
/// select one entry from each of the eight 256-entry chunks of the table and
/// the entries are XORed. The four XOR chains advance together so their
/// loads overlap. Returns `[a0, a1, b0, b1]`.
///
/// # Safety
/// `table_data` must point to an 8 × 256 `F128` table and every row pointer
/// must expose 8 readable bytes.
#[inline(always)]
unsafe fn fold_round2_rows(
    table_data: *const F128,
    a0_bytes: *const u8,
    a1_bytes: *const u8,
    b0_bytes: *const u8,
    b1_bytes: *const u8,
) -> [__m128i; 4] {
    // SAFETY: the caller guarantees table and row bounds; `F128` is 16-byte
    // aligned, so every entry admits an aligned 128-bit load.
    unsafe {
        let rows = [a0_bytes, a1_bytes, b0_bytes, b1_bytes];
        let mut acc = [_mm_setzero_si128(); 4];
        for chunk in 0..8 {
            let table_chunk = table_data.add(chunk * 256);
            for lane in 0..4 {
                let entry = table_chunk.add(*rows[lane].add(chunk) as usize);
                acc[lane] = _mm_xor_si128(acc[lane], _mm_load_si128(entry.cast::<__m128i>()));
            }
        }
        acc
    }
}

/// [`fold_round2_rows`] with the four folded rows returned as field
/// elements `[a0, a1, b0, b1]`.
///
/// # Safety
/// As [`fold_round2_rows`].
#[inline(always)]
pub(crate) unsafe fn fold_round2_pair_unchecked_8(
    table_data: *const F128,
    a0_bytes: *const u8,
    a1_bytes: *const u8,
    b0_bytes: *const u8,
    b1_bytes: *const u8,
) -> [F128; 4] {
    // SAFETY: forwarded contract; `F128` is two `u64` words and accepts
    // every bit pattern.
    unsafe {
        fold_round2_rows(table_data, a0_bytes, a1_bytes, b0_bytes, b1_bytes)
            .map(|v| core::mem::transmute::<__m128i, F128>(v))
    }
}

/// Fold outputs at least this large (both tables together, in bytes) are
/// written with streaming stores: they exceed the caches, are not read again
/// before the next round's pass, and a normal store would first read every
/// destination line from DRAM.
pub(crate) const STREAM_OUTPUT_MIN_BYTES: usize = 64 << 20;

/// Whether a fold whose two output tables total `bytes` streams its stores.
///
/// Size is necessary but not sufficient: measured on 2^16 SHA-256
/// compressions, streaming cut the 16-core zerocheck from 92 to 75 ms on
/// Zen 5 (EPYC 9355) but raised it from 155 to 187 ms, and the one-thread
/// zerocheck from 1.86 to 2.58 s, on Zen 3 (EPYC 7763). The build cannot see
/// the CPU model, so the default follows GFNI, which Zen 4 and later have and
/// Zen 3 lacks. `FLOCK_STREAM_FOLD=1` / `=0` overrides the default.
pub(crate) fn stream_fold_outputs(bytes: usize) -> bool {
    static POLICY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    bytes >= STREAM_OUTPUT_MIN_BYTES
        && *POLICY.get_or_init(|| match std::env::var("FLOCK_STREAM_FOLD").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => cfg!(target_feature = "gfni"),
        })
}

/// Store one `F128`; `stream` selects a non-temporal store (the destination
/// is 16-byte aligned because it addresses an `F128`).
#[inline(always)]
unsafe fn store_f128(dst: *mut F128, v: __m128i, stream: bool) {
    unsafe {
        if stream {
            _mm_stream_si128(dst.cast(), v);
        } else {
            _mm_storeu_si128(dst.cast(), v);
        }
    }
}

/// Make earlier streaming stores visible in program order before other
/// threads read the outputs.
#[inline(always)]
pub(crate) fn stream_fence() {
    // SAFETY: SFENCE is baseline on x86-64.
    unsafe { _mm_sfence() }
}

/// Message accumulators of a round-2 run: lane 0 collects `eq · a1·b1`, lane
/// 1 collects `eq · (a0 + a1)·(b0 + b1)`, both unreduced.
pub(crate) struct Round2Acc(WideGhashX2);

impl Round2Acc {
    /// # Safety
    /// Requires `avx2`.
    #[inline(always)]
    pub(crate) unsafe fn new() -> Self {
        Self(unsafe { WideGhashX2::zero() })
    }

    /// Fold one live pair (rows `x0`, `x1` of the packed `a` and `b`),
    /// store the four folded values and add the pair's message terms.
    ///
    /// # Safety
    /// Requires `avx2` and `pclmulqdq`. The table and row pointers obey
    /// [`fold_round2_rows`]; the four output pointers are writable `F128`s.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) unsafe fn fold_pair(
        &mut self,
        table_data: *const F128,
        a0_bytes: *const u8,
        a1_bytes: *const u8,
        b0_bytes: *const u8,
        b1_bytes: *const u8,
        a0_out: *mut F128,
        a1_out: *mut F128,
        b0_out: *mut F128,
        b1_out: *mut F128,
        eq: F128,
        stream: bool,
    ) {
        unsafe {
            let [a0, a1, b0, b1] =
                fold_round2_rows(table_data, a0_bytes, a1_bytes, b0_bytes, b1_bytes);
            store_f128(a0_out, a0, stream);
            store_f128(a1_out, a1, stream);
            store_f128(b0_out, b0, stream);
            store_f128(b1_out, b1, stream);
            // Lane 0: a1 · b1; lane 1: (a0 + a1) · (b0 + b1).
            let x = _mm256_set_m128i(_mm_xor_si128(a0, a1), a1);
            let y = _mm256_set_m128i(_mm_xor_si128(b0, b1), b1);
            let g = ghash_mul_x2(x, y);
            self.0.mul_acc(f128x2_splat(eq), g);
        }
    }

    /// `(Σ eq · a1·b1, Σ eq · (a0 + a1)·(b0 + b1))`, unreduced. Also fences
    /// any streaming stores of the run.
    ///
    /// # Safety
    /// Requires `avx2`.
    #[inline(always)]
    pub(crate) unsafe fn finish(self) -> (F256Unreduced, F256Unreduced) {
        stream_fence();
        unsafe { self.0.split() }
    }
}

/// Fused fold plus next-round message for one run of pairs.
///
/// Pair `t` of the run reads four consecutive inputs of `a` and of `b`,
/// folds them at `r_fold` to `(a0, a1)` and `(b0, b1)` (one two-lane product
/// each), stores the four folded values and, with them still in registers,
/// adds `eq_lo[t] · a1·b1` and `eq_lo[t] · (a0 + a1)·(b0 + b1)` to the two
/// unreduced sums it returns. With `stream` the folded values are written
/// with non-temporal stores; the caller fences once all runs of its task are
/// done ([`stream_fence`]).
///
/// # Safety
/// Requires `avx2` and `pclmulqdq`.
pub(crate) unsafe fn fold_and_message_run(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    r_fold: F128,
    eq_lo: &[F128],
    stream: bool,
) -> (F256Unreduced, F256Unreduced) {
    let n = eq_lo.len();
    assert!(a_in.len() == 4 * n && b_in.len() == 4 * n);
    assert!(a_out.len() == 2 * n && b_out.len() == 2 * n);

    /// Fold four consecutive inputs into the pair `[v0, v1]`.
    #[inline(always)]
    unsafe fn fold_x2(src: *const F128, r: __m256i) -> __m256i {
        // SAFETY: caller supplies four readable F128 values at src.
        unsafe {
            let (even, odd) = deinterleave_x2(f128x2_loadu(src), f128x2_loadu(src.add(2)));
            _mm256_xor_si256(even, ghash_mul_x2(r, _mm256_xor_si256(even, odd)))
        }
    }

    // SAFETY: the length checks above bound every load and store.
    unsafe {
        let r = f128x2_splat(r_fold);
        let mut acc = WideGhashX2::zero();
        for (t, &eq) in eq_lo.iter().enumerate() {
            let a = fold_x2(a_in.as_ptr().add(4 * t), r); // [a0, a1]
            let b = fold_x2(b_in.as_ptr().add(4 * t), r); // [b0, b1]
            if stream {
                let (ao, bo) = (a_out.as_mut_ptr().add(2 * t), b_out.as_mut_ptr().add(2 * t));
                _mm_stream_si128(ao.cast(), _mm256_castsi256_si128(a));
                _mm_stream_si128(ao.add(1).cast(), _mm256_extracti128_si256::<1>(a));
                _mm_stream_si128(bo.cast(), _mm256_castsi256_si128(b));
                _mm_stream_si128(bo.add(1).cast(), _mm256_extracti128_si256::<1>(b));
            } else {
                f128x2_storeu(a_out.as_mut_ptr().add(2 * t), a);
                f128x2_storeu(b_out.as_mut_ptr().add(2 * t), b);
            }
            // Lane 0: a1 · b1; lane 1: (a0 + a1) · (b0 + b1).
            let a_sw = _mm256_permute2x128_si256::<0x01>(a, a); // [a1, a0]
            let b_sw = _mm256_permute2x128_si256::<0x01>(b, b);
            let x = _mm256_permute2x128_si256::<0x30>(a_sw, _mm256_xor_si256(a, a_sw));
            let y = _mm256_permute2x128_si256::<0x30>(b_sw, _mm256_xor_si256(b, b_sw));
            let g = ghash_mul_x2(x, y);
            acc.mul_acc(f128x2_splat(eq), g);
        }
        acc.split()
    }
}

#[cfg(test)]
mod tests {
    use super::{Round2Acc, fold_and_message_run};
    use crate::{
        field::{F128, F256Unreduced},
        test_rng::Rng,
    };

    #[test]
    fn fold_and_message_run_matches_scalar() {
        let mut rng = Rng::new(0xF01D_A2);
        for lo_size in [1usize, 2, 3, 8, 64] {
            let n_out = 2 * lo_size;
            let a_in: Vec<F128> = (0..2 * n_out).map(|_| rng.f128()).collect();
            let b_in: Vec<F128> = (0..2 * n_out).map(|_| rng.f128()).collect();
            let eq_lo: Vec<F128> = (0..lo_size).map(|_| rng.f128()).collect();
            let r = rng.f128();

            let fold = |v: &[F128]| -> Vec<F128> {
                (0..n_out)
                    .map(|t| v[2 * t] + r * (v[2 * t] + v[2 * t + 1]))
                    .collect()
            };
            let (a_want, b_want) = (fold(&a_in), fold(&b_in));
            let mut p1 = F128::ZERO;
            let mut pinf = F128::ZERO;
            for x in 0..lo_size {
                let (a0, a1) = (a_want[2 * x], a_want[2 * x + 1]);
                let (b0, b1) = (b_want[2 * x], b_want[2 * x + 1]);
                p1 += eq_lo[x] * (a1 * b1);
                pinf += eq_lo[x] * ((a0 + a1) * (b0 + b1));
            }

            let mut a_out = vec![F128::ZERO; n_out];
            let mut b_out = vec![F128::ZERO; n_out];
            // SAFETY: this module only compiles with avx2 + pclmulqdq.
            for stream in [false, true] {
                a_out.fill(F128::ZERO);
                b_out.fill(F128::ZERO);
                let got = unsafe {
                    fold_and_message_run(&a_in, &b_in, &mut a_out, &mut b_out, r, &eq_lo, stream)
                };
                super::stream_fence();
                assert_eq!(a_out, a_want);
                assert_eq!(b_out, b_want);
                assert_eq!((got.0.reduce(), got.1.reduce()), (p1, pinf), "lo_size {lo_size}");
            }
        }
    }

    #[test]
    fn round2_pair_matches_scalar() {
        let mut rng = Rng::new(0x2_A2_B2);
        let table: Vec<F128> = (0..8 * 256).map(|_| rng.f128()).collect();
        let rows: Vec<[u8; 8]> = (0..4 * 9).map(|_| rng.next_u64().to_le_bytes()).collect();
        let look = |row: &[u8; 8]| {
            let mut acc = F128::ZERO;
            for j in 0..8 {
                acc += table[j * 256 + row[j] as usize];
            }
            acc
        };
        let mut want = (F256Unreduced::ZERO, F256Unreduced::ZERO);
        // SAFETY: this module only compiles with avx2 + pclmulqdq.
        let mut acc = unsafe { Round2Acc::new() };
        for pair in rows.chunks(4) {
            let eq = rng.f128();
            let (a0, a1, b0, b1) = (look(&pair[0]), look(&pair[1]), look(&pair[2]), look(&pair[3]));
            want.0 ^= eq.mul_unreduced(a1 * b1);
            want.1 ^= eq.mul_unreduced((a0 + a1) * (b0 + b1));
            let mut out = [F128::ZERO; 4];
            let o = out.as_mut_ptr();
            // SAFETY: table is 8 x 256 entries; rows are 8 bytes; outputs are distinct.
            unsafe {
                acc.fold_pair(
                    table.as_ptr(),
                    pair[0].as_ptr(),
                    pair[1].as_ptr(),
                    pair[2].as_ptr(),
                    pair[3].as_ptr(),
                    o,
                    o.add(1),
                    o.add(2),
                    o.add(3),
                    eq,
                    pair.as_ptr() as usize % 2 == 0,
                );
            }
            assert_eq!(out, [a0, a1, b0, b1]);
        }
        let got = unsafe { acc.finish() };
        assert_eq!((got.0.reduce(), got.1.reduce()), (want.0.reduce(), want.1.reduce()));
    }
}
