//! 256-bit (AVX2) apply for the production `ell = 64`, `n_chunks = 8` table.

use core::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_permute4x64_epi64, _mm256_xor_si256};

use crate::ntt::inv_table::InvNttTableByteSingleGf8;

impl InvNttTableByteSingleGf8 {
    /// Register-returning inverse-NTT apply: the 64 `F_8` outputs come back as
    /// two 256-bit registers (`.0` = outputs 0..32, `.1` = outputs 32..64).
    ///
    /// Input byte `b` selects one 64-byte table row and contributes it
    /// permuted by `i -> i ^ 8b`. On four 16-byte chunks that is: chunk `c`
    /// reads source chunk `c ^ (b >> 1)`, and odd `b` swaps the two 8-byte
    /// halves of every chunk. With two chunks per register, bit 1 of `b`
    /// swaps chunks inside a register, bit 0 swaps halves inside a chunk
    /// (together one `VPERMQ`), and bit 2 exchanges the two registers (free:
    /// the loads are simply crossed).
    ///
    /// # Safety
    /// Requires `avx2`, `self.ell == 64`, `self.n_chunks == 8`, and eight
    /// readable bytes at `bytes`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn apply_x86_avx2_registers_unchecked(
        &self,
        bytes: *const u8,
    ) -> (__m256i, __m256i) {
        debug_assert_eq!(self.ell, 64, "avx2 apply is specialized for ell = 64");
        debug_assert_eq!(self.n_chunks, 8, "avx2 apply expects eight input bytes");
        let base = self.data_ptr();
        // SAFETY: the caller guarantees eight readable input bytes; every
        // table index is a u8 and each row holds exactly 64 readable bytes.
        unsafe {
            let row = |b: usize| base.add(*bytes.add(b) as usize * 64);
            let ld = |p: *const u8| _mm256_loadu_si256(p as *const __m256i);

            let r = row(0);
            let mut lo = ld(r);
            let mut hi = ld(r.add(32));
            let r = row(1);
            lo = _mm256_xor_si256(lo, _mm256_permute4x64_epi64::<0xB1>(ld(r)));
            hi = _mm256_xor_si256(hi, _mm256_permute4x64_epi64::<0xB1>(ld(r.add(32))));
            let r = row(2);
            lo = _mm256_xor_si256(lo, _mm256_permute4x64_epi64::<0x4E>(ld(r)));
            hi = _mm256_xor_si256(hi, _mm256_permute4x64_epi64::<0x4E>(ld(r.add(32))));
            let r = row(3);
            lo = _mm256_xor_si256(lo, _mm256_permute4x64_epi64::<0x1B>(ld(r)));
            hi = _mm256_xor_si256(hi, _mm256_permute4x64_epi64::<0x1B>(ld(r.add(32))));
            let r = row(4);
            lo = _mm256_xor_si256(lo, ld(r.add(32)));
            hi = _mm256_xor_si256(hi, ld(r));
            let r = row(5);
            lo = _mm256_xor_si256(lo, _mm256_permute4x64_epi64::<0xB1>(ld(r.add(32))));
            hi = _mm256_xor_si256(hi, _mm256_permute4x64_epi64::<0xB1>(ld(r)));
            let r = row(6);
            lo = _mm256_xor_si256(lo, _mm256_permute4x64_epi64::<0x4E>(ld(r.add(32))));
            hi = _mm256_xor_si256(hi, _mm256_permute4x64_epi64::<0x4E>(ld(r)));
            let r = row(7);
            lo = _mm256_xor_si256(lo, _mm256_permute4x64_epi64::<0x1B>(ld(r.add(32))));
            hi = _mm256_xor_si256(hi, _mm256_permute4x64_epi64::<0x1B>(ld(r)));
            (lo, hi)
        }
    }
}

#[cfg(test)]
mod tests {
    use core::arch::x86_64::{__m256i, _mm256_storeu_si256};

    use crate::{
        field::F8,
        ntt::{AdditiveNttGf8, InvNttTableByteSingleGf8},
        test_rng::Rng,
    };

    #[test]
    fn avx2_apply_matches_scalar() {
        let k = 6;
        let ntt_s = AdditiveNttGf8::new(k, F8::ZERO);
        let ntt_l = AdditiveNttGf8::new(k, F8(1u8 << k));
        let table = InvNttTableByteSingleGf8::new(&ntt_s, &ntt_l);
        let mut rng = Rng::new(0xA2_7AB1E);
        for case in 0..300 {
            let mut bytes = [0u8; 8];
            if case < 64 {
                // One input bit at a time: isolates every byte position.
                bytes[case / 8] = 1 << (case % 8);
            } else {
                bytes = rng.next_u64().to_le_bytes();
            }
            let mut want = [F8::ZERO; 64];
            table.apply_scalar(&bytes, &mut want);
            let mut got = [0u8; 64];
            // SAFETY: this module only compiles with avx2; shapes match.
            unsafe {
                let (lo, hi) = table.apply_x86_avx2_registers_unchecked(bytes.as_ptr());
                _mm256_storeu_si256(got.as_mut_ptr() as *mut __m256i, lo);
                _mm256_storeu_si256(got.as_mut_ptr().add(32) as *mut __m256i, hi);
            }
            let want: Vec<u8> = want.iter().map(|x| x.0).collect();
            assert_eq!(want, got.to_vec(), "case {case}");
        }
    }
}
