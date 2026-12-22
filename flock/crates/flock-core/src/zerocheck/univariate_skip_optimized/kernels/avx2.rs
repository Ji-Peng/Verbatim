//! 256-bit (AVX2) kernels for the univariate-skip round-1 message.
//!
//! These serve x86-64 builds that have AVX2 but not AVX-512. Every kernel
//! computes exactly the same bytes / field elements as its portable
//! counterpart, so proofs do not depend on which one is selected.
//!
//! Optional features are picked up at compile time, independently of each
//! other:
//! - `gfni`: GF(2^8) products use `VGF2P8MULB` on 256-bit registers;
//!   without it they use a bit-serial AVX2 multiplier.
//! - `vpclmulqdq`: GF(2^128) products run two per `VPCLMULQDQ ymm`; without
//!   it they use 128-bit `PCLMULQDQ` (see `flock_field::gf2_128::x86_avx2`).

#[cfg(target_feature = "gfni")]
use core::arch::x86_64::_mm256_gf2p8mul_epi8;
#[cfg(target_feature = "pclmulqdq")]
use core::arch::x86_64::{_mm_load_si128, _mm_setzero_si128, _mm_xor_si128, _mm256_set_m128i};
use core::arch::x86_64::{
    __m256i, _mm256_and_si256, _mm256_loadu_si256, _mm256_permute2x128_si256,
    _mm256_permutevar8x32_epi32, _mm256_set1_epi8, _mm256_set1_epi64x, _mm256_setr_epi8,
    _mm256_setr_epi32, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_slli_epi64,
    _mm256_srli_epi64, _mm256_storeu_si256, _mm256_unpackhi_epi16, _mm256_unpacklo_epi16,
    _mm256_xor_si256,
};
#[cfg(not(target_feature = "gfni"))]
use core::arch::x86_64::{_mm256_add_epi8, _mm256_blendv_epi8};

#[cfg(target_feature = "pclmulqdq")]
use crate::field::gf2_128::x86_avx2::{f128x2_loadu, f128x2_splat, f128x2_storeu, ghash_mul_x2};
#[cfg(target_feature = "pclmulqdq")]
use crate::zerocheck::univariate_skip_optimized::{F128, N_MEDIUM};
use crate::zerocheck::univariate_skip_optimized::{ELL, InvNttTableByteSingleGf8, N_CHUNKS};

/// One masked swap round of the 8×8 bit transpose inside every 64-bit lane:
/// exchanges the bits selected by `mask` with the bits `SHIFT` positions up.
#[inline(always)]
unsafe fn swap_round<const SHIFT: i32>(y: __m256i, mask: __m256i) -> __m256i {
    unsafe {
        let t = _mm256_and_si256(_mm256_xor_si256(y, _mm256_srli_epi64::<SHIFT>(y)), mask);
        _mm256_xor_si256(y, _mm256_xor_si256(t, _mm256_slli_epi64::<SHIFT>(t)))
    }
}

/// 64-byte bit transpose on two 256-bit registers.
///
/// Input byte `x * 8 + b` carries bit `t`; output byte `b * 8 + t` carries it
/// at bit `x`. Stage one is the 8×8 *byte* transpose (rows are the eight
/// 8-byte input words): AVX2 has no cross-lane byte permute, so it is built
/// from one in-lane byte interleave, one 16-bit unpack and one dword permute
/// per output register. Stage two is the 8×8 *bit* transpose inside each
/// 64-bit lane, three masked swap rounds.
///
/// # Safety
/// Requires `avx2`.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn bit_transpose_64bytes_avx2(input: &[u8; 64], output: &mut [u8; 64]) {
    unsafe {
        let y0 = _mm256_loadu_si256(input.as_ptr() as *const __m256i); // rows 0..4
        let y1 = _mm256_loadu_si256(input.as_ptr().add(32) as *const __m256i); // rows 4..8
        let ra = _mm256_permute2x128_si256::<0x20>(y0, y1); // rows [0 1 | 4 5]
        let rb = _mm256_permute2x128_si256::<0x31>(y0, y1); // rows [2 3 | 6 7]
        // Interleave the two rows of each lane byte by byte.
        let il = _mm256_setr_epi8(
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12,
            5, 13, 6, 14, 7, 15,
        );
        let ta = _mm256_shuffle_epi8(ra, il);
        let tb = _mm256_shuffle_epi8(rb, il);
        // Dword `j` of the low lane: column `j` (resp. `4 + j`) of rows 0..4;
        // of the high lane: the same column of rows 4..8.
        let u_lo = _mm256_unpacklo_epi16(ta, tb);
        let u_hi = _mm256_unpackhi_epi16(ta, tb);
        // Join the two half-columns into one 64-bit lane per column.
        let idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let mut c_lo = _mm256_permutevar8x32_epi32(u_lo, idx);
        let mut c_hi = _mm256_permutevar8x32_epi32(u_hi, idx);

        let mask1 = _mm256_set1_epi64x(0x00AA_00AA_00AA_00AAu64 as i64);
        let mask2 = _mm256_set1_epi64x(0x0000_CCCC_0000_CCCCu64 as i64);
        let mask3 = _mm256_set1_epi64x(0x0000_0000_F0F0_F0F0u64 as i64);
        c_lo = swap_round::<7>(c_lo, mask1);
        c_hi = swap_round::<7>(c_hi, mask1);
        c_lo = swap_round::<14>(c_lo, mask2);
        c_hi = swap_round::<14>(c_hi, mask2);
        c_lo = swap_round::<28>(c_lo, mask3);
        c_hi = swap_round::<28>(c_hi, mask3);

        _mm256_storeu_si256(output.as_mut_ptr() as *mut __m256i, c_lo);
        _mm256_storeu_si256(output.as_mut_ptr().add(32) as *mut __m256i, c_hi);
    }
}

/// Multiply every byte by `x` in GF(2^8) (AES polynomial).
#[cfg(not(target_feature = "gfni"))]
#[inline(always)]
unsafe fn gf8_xtime(v: __m256i, zero: __m256i, poly: __m256i) -> __m256i {
    unsafe {
        // The byte blend keys on bit 7: bytes that overflow receive the
        // reduction constant.
        _mm256_xor_si256(_mm256_add_epi8(v, v), _mm256_blendv_epi8(zero, poly, v))
    }
}

/// `Σ_k x^k · a[k] · b[k]` in GF(2^8), bytewise, without a hardware GF(2^8)
/// multiplier.
///
/// Expanding `b[k]` into bits gives `Σ_s x^s · T_s` with
/// `T_s = Σ_{k+i=s} a[k] & mask(bit i of b[k])`, evaluated by Horner's rule
/// from `s = 14` down: one multiply-by-`x` per `s` instead of one per partial
/// product. For a fixed `k` the bits of `b[k]` are consumed from bit 7 down,
/// so each use takes the mask from the byte's sign position (the byte blend
/// keys on it) and then doubles the byte to bring up the next bit.
#[cfg(not(target_feature = "gfni"))]
#[inline(always)]
unsafe fn gf8_weighted_dot(a: &[__m256i; 8], b: &[__m256i; 8]) -> __m256i {
    unsafe {
        let zero = _mm256_setzero_si256();
        let poly = _mm256_set1_epi8(0x1b);
        let mut b = *b;
        let mut acc = zero;
        for s in (0..15usize).rev() {
            for k in s.saturating_sub(7)..=s.min(7) {
                acc = _mm256_xor_si256(acc, _mm256_blendv_epi8(zero, a[k], b[k]));
                b[k] = _mm256_add_epi8(b[k], b[k]);
            }
            if s != 0 {
                acc = gf8_xtime(acc, zero, poly);
            }
        }
        acc
    }
}

/// Round-1 inner kernel for one medium position: the eight rows' `a` and `b`
/// bytes are extended to 64 `F_8` evaluations each (two 256-bit registers per
/// row), multiplied lane-wise, weighted by `x^k` and summed. Writes the 64
/// reduced `F_8` bytes `Σ_k x^k · a_k · b_k`.
///
/// # Safety
/// Requires `avx2` (and uses `gfni` when the crate is compiled with it).
/// `a_packed` / `b_packed` must hold 64 readable bytes at
/// `chunk_byte_base + b_med * 64`, and `inv_table` must be the `ell = 64`
/// table.
#[inline]
pub(crate) unsafe fn shift_reduce_inner_ab_avx2(
    a_packed: &[u8],
    b_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    chunk_byte_base: usize,
    b_med: usize,
    out: &mut [u8; ELL],
) {
    let byte_base_b = chunk_byte_base + b_med * N_CHUNKS * 8;
    assert!(byte_base_b + 8 * N_CHUNKS <= a_packed.len());
    assert!(byte_base_b + 8 * N_CHUNKS <= b_packed.len());

    // SAFETY: bounds asserted above; the table shape is the caller's contract.
    unsafe {
        let ap = a_packed.as_ptr().add(byte_base_b);
        let bp = b_packed.as_ptr().add(byte_base_b);

        #[cfg(target_feature = "gfni")]
        let (acc_lo, acc_hi) = {
            let mut acc_lo = _mm256_setzero_si256();
            let mut acc_hi = _mm256_setzero_si256();
            for k in 0..8usize {
                let (a_lo, a_hi) = inv_table.apply_x86_avx2_registers_unchecked(ap.add(k * 8));
                let (b_lo, b_hi) = inv_table.apply_x86_avx2_registers_unchecked(bp.add(k * 8));
                let mut p_lo = _mm256_gf2p8mul_epi8(a_lo, b_lo);
                let mut p_hi = _mm256_gf2p8mul_epi8(a_hi, b_hi);
                // x^0 is the multiplicative identity.
                if k != 0 {
                    let xk = _mm256_set1_epi8((1u8 << k) as i8);
                    p_lo = _mm256_gf2p8mul_epi8(p_lo, xk);
                    p_hi = _mm256_gf2p8mul_epi8(p_hi, xk);
                }
                acc_lo = _mm256_xor_si256(acc_lo, p_lo);
                acc_hi = _mm256_xor_si256(acc_hi, p_hi);
            }
            (acc_lo, acc_hi)
        };

        #[cfg(not(target_feature = "gfni"))]
        let (acc_lo, acc_hi) = {
            let z = _mm256_setzero_si256();
            let (mut a_lo, mut a_hi, mut b_lo, mut b_hi) = ([z; 8], [z; 8], [z; 8], [z; 8]);
            for k in 0..8usize {
                (a_lo[k], a_hi[k]) = inv_table.apply_x86_avx2_registers_unchecked(ap.add(k * 8));
                (b_lo[k], b_hi[k]) = inv_table.apply_x86_avx2_registers_unchecked(bp.add(k * 8));
            }
            (
                gf8_weighted_dot(&a_lo, &b_lo),
                gf8_weighted_dot(&a_hi, &b_hi),
            )
        };

        _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, acc_lo);
        _mm256_storeu_si256(out.as_mut_ptr().add(32) as *mut __m256i, acc_hi);
    }
}

/// Convert-table fold for the two-bank C path, two lanes per iteration.
///
/// The byte-selected table rows are irregular, so the lookups stay 128-bit
/// loads XORed into register accumulators; the three accumulators of two
/// neighbouring lanes are then scaled by `eq_lo_val` with the two-lane
/// GF(2^128) multiplier and XORed into the worker partials.
///
/// # Safety
/// Requires `avx2` and `pclmulqdq`. `convert` must hold `n_b_med * 256`
/// entries (`n_b_med <= 16`).
#[cfg(target_feature = "pclmulqdq")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) unsafe fn accumulate_convert_with_s_hat_v_avx2(
    chunk_ab_bytes: &[[u8; ELL]; 1 << N_MEDIUM],
    chunk_c_bytes: &[[u8; ELL]; 1 << N_MEDIUM],
    n_b_med: usize,
    convert: &[F128],
    eq_lo_val: F128,
    partial_ab: &mut [F128; ELL],
    partial_c_0: &mut [F128; ELL],
    partial_c_1: &mut [F128; ELL],
) {
    assert!(n_b_med <= 1 << N_MEDIUM);
    assert!(convert.len() >= n_b_med * 256);

    // SAFETY: every table index is `b_med * 256 + u8 < n_b_med * 256`
    // (asserted above); table entries are 16-byte aligned `F128`; the fixed
    // arrays contain every two-lane load and store.
    unsafe {
        let eq = f128x2_splat(eq_lo_val);
        let table = convert.as_ptr();
        for lane in (0..ELL).step_by(2) {
            let mut cf = [_mm_setzero_si128(); 6];
            for b_med in 0..n_b_med {
                let t = table.add(b_med * 256);
                for j in 0..2 {
                    let v_ab = chunk_ab_bytes[b_med][lane + j] as usize;
                    let v_c = chunk_c_bytes[b_med][lane + j] as usize;
                    cf[j] = _mm_xor_si128(cf[j], _mm_load_si128(t.add(v_ab).cast()));
                    cf[2 + j] = _mm_xor_si128(cf[2 + j], _mm_load_si128(t.add(v_c & 0x55).cast()));
                    cf[4 + j] = _mm_xor_si128(cf[4 + j], _mm_load_si128(t.add(v_c & 0xAA).cast()));
                }
            }
            let ab = ghash_mul_x2(_mm256_set_m128i(cf[1], cf[0]), eq);
            let c_0 = ghash_mul_x2(_mm256_set_m128i(cf[3], cf[2]), eq);
            let c_1 = ghash_mul_x2(_mm256_set_m128i(cf[5], cf[4]), eq);

            let ab_ptr = partial_ab.as_mut_ptr().add(lane);
            let c0_ptr = partial_c_0.as_mut_ptr().add(lane);
            let c1_ptr = partial_c_1.as_mut_ptr().add(lane);
            f128x2_storeu(ab_ptr, _mm256_xor_si256(f128x2_loadu(ab_ptr), ab));
            f128x2_storeu(c0_ptr, _mm256_xor_si256(f128x2_loadu(c0_ptr), c_0));
            f128x2_storeu(c1_ptr, _mm256_xor_si256(f128x2_loadu(c1_ptr), c_1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{bit_transpose_64bytes_avx2, shift_reduce_inner_ab_avx2};
    use crate::{
        field::F8,
        ntt::{AdditiveNttGf8, InvNttTableByteSingleGf8},
        test_rng::Rng,
        zerocheck::univariate_skip_optimized::{
            ELL, K_SKIP,
            kernels::portable::{
                bit_transpose_64bytes_scalar, shift_reduce_inner_ab_scalar,
            },
        },
    };

    fn random_bytes(rng: &mut Rng, n: usize) -> Vec<u8> {
        (0..n).map(|_| (rng.next_u64() & 0xff) as u8).collect()
    }

    #[test]
    fn shift_reduce_matches_scalar() {
        let ntt_s = AdditiveNttGf8::new(K_SKIP, F8::ZERO);
        let ntt_l = AdditiveNttGf8::new(K_SKIP, F8(1u8 << K_SKIP));
        let table = InvNttTableByteSingleGf8::new(&ntt_s, &ntt_l);
        let mut rng = Rng::new(0x5F1F7_AB);
        let mut a_col = vec![F8::ZERO; ELL];
        let mut b_col = vec![F8::ZERO; ELL];
        for case in 0..40 {
            let mut a_packed = random_bytes(&mut rng, 4096);
            let mut b_packed = random_bytes(&mut rng, 4096);
            // Sparse and saturated inputs reach the extreme byte values.
            if case % 4 == 1 {
                a_packed.iter_mut().for_each(|x| *x &= 0x01);
                b_packed.iter_mut().for_each(|x| *x |= 0x80);
            } else if case % 4 == 2 {
                a_packed.fill(0xFF);
                b_packed.fill(0xFF);
            }
            for &(base, b_med) in &[(0usize, 0usize), (64, 5), (1024, 7), (2048, 15), (3072, 15)] {
                let mut want = [0u8; 64];
                let mut got = [0u8; 64];
                shift_reduce_inner_ab_scalar(
                    &a_packed, &b_packed, &table, base, b_med, &mut want, &mut a_col, &mut b_col,
                );
                // SAFETY: this module only compiles with avx2; bounds hold.
                unsafe {
                    shift_reduce_inner_ab_avx2(&a_packed, &b_packed, &table, base, b_med, &mut got);
                }
                assert_eq!(want, got, "case {case} base {base} b_med {b_med}");
            }
        }
    }

    // The portable oracle is compiled out of AVX-512 + VPCLMULQDQ builds.
    #[cfg(all(
        target_feature = "pclmulqdq",
        not(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))
    ))]
    #[test]
    fn accumulate_convert_matches_portable() {
        let mut rng = Rng::new(0xACC_C0DE);
        use crate::field::F128;
        let convert: Vec<F128> = (0..16 * 256)
            .map(|_| F128::new(rng.next_u64(), rng.next_u64()))
            .collect();
        for n_b_med in [1usize, 3, 15, 16] {
            let mut ab = [[0u8; 64]; 16];
            let mut c = [[0u8; 64]; 16];
            for row in ab.iter_mut().chain(c.iter_mut()) {
                row.copy_from_slice(&random_bytes(&mut rng, 64));
            }
            let eq = F128::new(rng.next_u64(), rng.next_u64());
            let init: [[F128; 64]; 3] = core::array::from_fn(|_| {
                core::array::from_fn(|_| F128::new(rng.next_u64(), rng.next_u64()))
            });
            let mut want = init;
            let mut got = init;
            {
                let [w0, w1, w2] = &mut want;
                crate::zerocheck::univariate_skip_optimized::kernels::portable::accumulate_convert_with_s_hat_v(
                    &ab, &c, n_b_med, &convert, eq, w0, w1, w2,
                );
                let [g0, g1, g2] = &mut got;
                // SAFETY: this test only compiles with avx2 + pclmulqdq.
                unsafe {
                    super::accumulate_convert_with_s_hat_v_avx2(
                        &ab, &c, n_b_med, &convert, eq, g0, g1, g2,
                    );
                }
            }
            assert_eq!(want, got, "n_b_med {n_b_med}");
        }
    }

    #[test]
    fn bit_transpose_matches_scalar() {
        let mut rng = Rng::new(0xB17_BB17);
        let mut cases: Vec<[u8; 64]> = vec![[0u8; 64], [0xFFu8; 64]];
        for bit in 0..512 {
            let mut one_hot = [0u8; 64];
            one_hot[bit / 8] = 1 << (bit % 8);
            cases.push(one_hot);
        }
        for _ in 0..256 {
            let mut input = [0u8; 64];
            for byte in input.iter_mut() {
                *byte = (rng.next_u64() & 0xff) as u8;
            }
            cases.push(input);
        }
        for input in cases {
            let mut want = [0u8; 64];
            let mut got = [0u8; 64];
            bit_transpose_64bytes_scalar(&input, &mut want);
            // SAFETY: this module only compiles with avx2 enabled.
            unsafe { bit_transpose_64bytes_avx2(&input, &mut got) };
            assert_eq!(want, got);
        }
    }
}
