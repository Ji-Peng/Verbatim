//! A ring-switch fold map with a field factor baked in, applied as a GF(2)
//! matrix with `GF2P8AFFINEQB`.
//!
//! The map `Ψ(x) = fold_one_slot(x · factor, table)` is `F_2`-linear on the
//! 128 bits of `x`. Written on bytes it is a 16×16 grid of 8×8 bit matrices:
//! output byte `j` is the XOR over the input bytes `k` of `M[j][k] · byte_k`.
//! One `GF2P8AFFINEQB` applies one 8×8 matrix per 64-bit lane to the eight
//! bytes of that lane, so with the eight bytes `k` of eight elements in every
//! lane and the matrices `M[j][k]`, `j = 0..8`, in the eight lanes, one
//! instruction yields the contribution of input byte `k` to output bytes
//! `0..8` of all eight elements. Thirty-two instructions map eight elements,
//! against 128 table lookups, and the matrix is 2 KiB where the byte tables
//! of the same map are 64 KiB.
//!
//! The result is the same field element bit for bit: both forms evaluate the
//! same linear map exactly.

use core::arch::x86_64::{
    __m512i, _mm512_gf2p8affine_epi64_epi8, _mm512_loadu_si512, _mm512_permutex2var_epi8,
    _mm512_set1_epi64, _mm512_setzero_si512, _mm512_storeu_si512, _mm512_xor_si512,
};

use crate::{field::F128, pcs::ring_switch::fold_one_slot};

/// 64-bit words of one map's matrix: for input byte `k` and output half `h`,
/// the eight lane matrices `M[8h + l][k]`, `l = 0..8`, at `(2k + h)·8 + l`.
pub(crate) const MATRIX_WORDS: usize = 256;

/// Elements mapped per kernel step.
const STEP: usize = 8;

/// Write the matrix of `x ↦ fold_one_slot(x · factor, table)` into `out`.
pub(crate) fn build(factor: F128, table: &[F128], out: &mut [u64]) {
    build_with(|x| fold_one_slot(x * factor, table), out);
}

/// Transpose an 8×8 bit matrix held one row per byte, least significant bit
/// first: bit `8r + c` moves to bit `8c + r`.
#[inline]
fn transpose8(mut x: u64) -> u64 {
    let mut t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^ t ^ (t << 28)
}

/// Write the matrix of the `F_2`-linear map `map` into `out`.
pub(crate) fn build_with(map: impl Fn(F128) -> F128, out: &mut [u64]) {
    assert_eq!(out.len(), MATRIX_WORDS);
    for k in 0..16 {
        // The images of the eight bits of input byte `k`.
        let mut images = [[0u8; 16]; 8];
        for (b, image) in images.iter_mut().enumerate() {
            let bit = 8 * k + b;
            let basis = if bit < 64 {
                F128 { lo: 1 << bit, hi: 0 }
            } else {
                F128 { lo: 0, hi: 1 << (bit - 64) }
            };
            let y = map(basis);
            image[..8].copy_from_slice(&y.lo.to_le_bytes());
            image[8..].copy_from_slice(&y.hi.to_le_bytes());
        }
        // Output byte `p`: row `i` of its 8×8 matrix reads input bit `b`
        // when bit `i` of byte `p` of image `b` is set. Gathering byte `p`
        // of the eight images gives the matrix with rows and columns
        // exchanged; the instruction keeps row `i` in byte `7 - i`.
        for p in 0..16 {
            let mut x = 0u64;
            for (b, image) in images.iter().enumerate() {
                x |= (image[p] as u64) << (8 * b);
            }
            out[(2 * k + p / 8) * 8 + p % 8] = transpose8(x).swap_bytes();
        }
    }
}

/// Byte shuffles between eight elements (two registers of four) and the
/// transposed form, where 64-bit lane `k` holds byte `k` of the eight
/// elements.
struct Shuffles {
    to_lanes: [[u8; 64]; 2],
    to_elements: [[u8; 64]; 2],
}

const SHUFFLES: Shuffles = {
    let mut s = Shuffles {
        to_lanes: [[0; 64]; 2],
        to_elements: [[0; 64]; 2],
    };
    let mut k = 0;
    while k < 16 {
        let mut e = 0;
        while e < 8 {
            // Lane `k` byte `e` comes from byte `k` of element `e`; in the
            // other direction the same index pair is read backwards.
            s.to_lanes[k / 8][8 * (k % 8) + e] = (16 * e + k) as u8;
            s.to_elements[e / 4][16 * (e % 4) + k] = (8 * k + e) as u8;
            e += 1;
        }
        k += 1;
    }
    s
};

/// Map eight elements: `x[0]` holds elements 0..4, `x[1]` elements 4..8.
///
/// # Safety
/// Needs AVX-512 F/BW/VBMI and GFNI; `matrix` must point to [`MATRIX_WORDS`]
/// words.
#[inline(always)]
unsafe fn map8(matrix: *const u64, x: [__m512i; 2]) -> [__m512i; 2] {
    unsafe {
        let idx = |t: &[u8; 64]| _mm512_loadu_si512(t.as_ptr() as *const __m512i);
        let mut lanes = [0u64; 16];
        let lo = _mm512_permutex2var_epi8(x[0], idx(&SHUFFLES.to_lanes[0]), x[1]);
        let hi = _mm512_permutex2var_epi8(x[0], idx(&SHUFFLES.to_lanes[1]), x[1]);
        _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, lo);
        _mm512_storeu_si512(lanes.as_mut_ptr().add(8) as *mut __m512i, hi);
        let mut acc = [_mm512_setzero_si512(); 2];
        for k in 0..16 {
            let bytes = _mm512_set1_epi64(lanes[k] as i64);
            for h in 0..2 {
                let m = _mm512_loadu_si512(matrix.add((2 * k + h) * 8) as *const __m512i);
                acc[h] = _mm512_xor_si512(acc[h], _mm512_gf2p8affine_epi64_epi8::<0>(bytes, m));
            }
        }
        [
            _mm512_permutex2var_epi8(acc[0], idx(&SHUFFLES.to_elements[0]), acc[1]),
            _mm512_permutex2var_epi8(acc[0], idx(&SHUFFLES.to_elements[1]), acc[1]),
        ]
    }
}

/// `dst[i] = Ψ(src[i])`, or `dst[i] += Ψ(src[i])` when `accumulate`, for the
/// map `Ψ` of `matrix` ([`build`]).
pub(crate) fn apply(matrix: &[u64], src: &[F128], dst: &mut [F128], accumulate: bool) {
    assert_eq!(matrix.len(), MATRIX_WORDS);
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    let full = n - n % STEP;
    // SAFETY: the module is compiled only with the target features `map8`
    // needs; every load and store stays inside `src[..n]` / `dst[..n]` or the
    // local buffers (`F128` is 16 plain bytes).
    unsafe {
        let m = matrix.as_ptr();
        let mut i = 0;
        while i < full {
            let s = src.as_ptr().add(i) as *const __m512i;
            let d = dst.as_mut_ptr().add(i) as *mut __m512i;
            let mut y = map8(m, [_mm512_loadu_si512(s), _mm512_loadu_si512(s.add(1))]);
            if accumulate {
                y[0] = _mm512_xor_si512(y[0], _mm512_loadu_si512(d));
                y[1] = _mm512_xor_si512(y[1], _mm512_loadu_si512(d.add(1)));
            }
            _mm512_storeu_si512(d, y[0]);
            _mm512_storeu_si512(d.add(1), y[1]);
            i += STEP;
        }
        if full < n {
            let mut buf = [F128::ZERO; STEP];
            buf[..n - full].copy_from_slice(&src[full..]);
            let s = buf.as_ptr() as *const __m512i;
            let y = map8(m, [_mm512_loadu_si512(s), _mm512_loadu_si512(s.add(1))]);
            let mut out = [F128::ZERO; STEP];
            _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, y[0]);
            _mm512_storeu_si512((out.as_mut_ptr() as *mut __m512i).add(1), y[1]);
            for (d, o) in dst[full..].iter_mut().zip(out) {
                *d = if accumulate { *d + o } else { o };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{MATRIX_WORDS, apply, build};
    use crate::{
        field::F128,
        pcs::ring_switch::{build_fold_byte_table, fold_one_slot},
        test_rng::Rng,
    };

    #[test]
    fn fold_matrix_matches_byte_tables() {
        let mut rng = Rng::new(0x5eed_f01d);
        let mut elem = || rng.f128();
        let basis: Vec<F128> = (0..128).map(|_| elem()).collect();
        let table = build_fold_byte_table(&basis);
        for len in [0usize, 1, 7, 8, 9, 16, 37, 256] {
            let factor = elem();
            let mut matrix = vec![0u64; MATRIX_WORDS];
            build(factor, &table, &mut matrix);
            let src: Vec<F128> = (0..len).map(|_| elem()).collect();
            let start: Vec<F128> = (0..len).map(|_| elem()).collect();
            let want: Vec<F128> = src.iter().map(|&x| fold_one_slot(x * factor, &table)).collect();
            let mut got = start.clone();
            apply(&matrix, &src, &mut got, false);
            assert_eq!(got, want, "store, length {len}");
            let mut got = start.clone();
            apply(&matrix, &src, &mut got, true);
            let sum: Vec<F128> = want.iter().zip(&start).map(|(&a, &b)| a + b).collect();
            assert_eq!(got, sum, "accumulate, length {len}");
        }
    }
}
