//! 256-bit (AVX2) butterfly kernels for the F128 additive NTT.
//!
//! Drop-in replacements for the portable kernels on x86-64 builds with AVX2
//! and PCLMULQDQ but without AVX-512: two interleaved lanes per register,
//! twiddle products through the two-lane GF(2^128) multiplier. Odd lane
//! counts finish on the portable kernels. Outputs are identical.

use core::arch::x86_64::{__m256i, _mm256_xor_si256};

use crate::{
    field::{
        F128,
        gf2_128::x86_avx2::{f128x2_loadu, f128x2_splat, f128x2_storeu, ghash_mul_x2},
    },
    ntt::additive_ntt_f128::kernels::portable,
};

/// One butterfly on register pairs: `u += v · t; v += u`.
#[inline(always)]
unsafe fn bf(u: &mut __m256i, v: &mut __m256i, t: __m256i) {
    unsafe {
        *u = _mm256_xor_si256(*u, ghash_mul_x2(t, *v));
        *v = _mm256_xor_si256(*v, *u);
    }
}

/// # Safety
/// Requires `avx2` and `pclmulqdq`; `top.len() == bot.len()`.
#[inline]
pub(super) unsafe fn butterfly_row_pair(top: &mut [F128], bot: &mut [F128], twiddle: F128) {
    assert_eq!(top.len(), bot.len());
    // SAFETY: loads and stores stay below the even prefix of the lengths.
    unsafe {
        let t = f128x2_splat(twiddle);
        let lanes = top.len() & !1;
        let mut i = 0;
        while i < lanes {
            let mut u = f128x2_loadu(top.as_ptr().add(i));
            let mut v = f128x2_loadu(bot.as_ptr().add(i));
            bf(&mut u, &mut v, t);
            f128x2_storeu(top.as_mut_ptr().add(i), u);
            f128x2_storeu(bot.as_mut_ptr().add(i), v);
            i += 2;
        }
        portable::butterfly_row_pair(&mut top[i..], &mut bot[i..], twiddle);
    }
}

/// # Safety
/// Requires `avx2` and `pclmulqdq`; the four slices have equal lengths.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn butterfly_fused_2layer(
    a: &mut [F128],
    b: &mut [F128],
    c: &mut [F128],
    d: &mut [F128],
    t_outer: F128,
    t_inner_a: F128,
    t_inner_b: F128,
) {
    assert!(a.len() == b.len() && a.len() == c.len() && a.len() == d.len());
    // SAFETY: loads and stores stay below the even prefix of the lengths.
    unsafe {
        let outer = f128x2_splat(t_outer);
        let inner_a = f128x2_splat(t_inner_a);
        let inner_b = f128x2_splat(t_inner_b);
        let lanes = a.len() & !1;
        let mut i = 0;
        while i < lanes {
            let mut va = f128x2_loadu(a.as_ptr().add(i));
            let mut vb = f128x2_loadu(b.as_ptr().add(i));
            let mut vc = f128x2_loadu(c.as_ptr().add(i));
            let mut vd = f128x2_loadu(d.as_ptr().add(i));
            bf(&mut va, &mut vc, outer);
            bf(&mut vb, &mut vd, outer);
            bf(&mut va, &mut vb, inner_a);
            bf(&mut vc, &mut vd, inner_b);
            f128x2_storeu(a.as_mut_ptr().add(i), va);
            f128x2_storeu(b.as_mut_ptr().add(i), vb);
            f128x2_storeu(c.as_mut_ptr().add(i), vc);
            f128x2_storeu(d.as_mut_ptr().add(i), vd);
            i += 2;
        }
        portable::butterfly_fused_2layer(
            &mut a[i..],
            &mut b[i..],
            &mut c[i..],
            &mut d[i..],
            t_outer,
            t_inner_a,
            t_inner_b,
        );
    }
}

/// Fused three-layer butterfly over one 8-row group: layer one pairs rows
/// `(k, k + 4)` with `t0`, layer two `(k, k + 2)` inside each half with
/// `t1[half]`, layer three `(k, k + 1)` inside each quarter with
/// `t2[quarter]`.
///
/// # Safety
/// Requires `avx2` and `pclmulqdq`; the eight rows have equal lengths.
#[inline]
pub(super) unsafe fn butterfly_fused_3layer(
    rows: [&mut [F128]; 8],
    t0: F128,
    t1: &[F128; 2],
    t2: &[F128; 4],
) {
    let n = rows[0].len();
    assert!(rows.iter().all(|r| r.len() == n));
    // SAFETY: loads and stores stay below the even prefix of the lengths.
    unsafe {
        let w0 = f128x2_splat(t0);
        let w1 = [f128x2_splat(t1[0]), f128x2_splat(t1[1])];
        let w2 = [
            f128x2_splat(t2[0]),
            f128x2_splat(t2[1]),
            f128x2_splat(t2[2]),
            f128x2_splat(t2[3]),
        ];
        let lanes = n & !1;
        let mut i = 0;
        while i < lanes {
            let mut v: [__m256i; 8] = core::array::from_fn(|k| f128x2_loadu(rows[k].as_ptr().add(i)));
            macro_rules! pair {
                ($u:expr, $w:expr, $t:expr) => {{
                    let (lo, hi) = v.split_at_mut($w);
                    bf(&mut lo[$u], &mut hi[0], $t);
                }};
            }
            pair!(0, 4, w0);
            pair!(1, 5, w0);
            pair!(2, 6, w0);
            pair!(3, 7, w0);
            pair!(0, 2, w1[0]);
            pair!(1, 3, w1[0]);
            pair!(4, 6, w1[1]);
            pair!(5, 7, w1[1]);
            pair!(0, 1, w2[0]);
            pair!(2, 3, w2[1]);
            pair!(4, 5, w2[2]);
            pair!(6, 7, w2[3]);
            for k in 0..8 {
                f128x2_storeu(rows[k].as_mut_ptr().add(i), v[k]);
            }
            i += 2;
        }
        if i < n {
            let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
            portable::butterfly_fused_3layer(
                [
                    &mut r0[i..],
                    &mut r1[i..],
                    &mut r2[i..],
                    &mut r3[i..],
                    &mut r4[i..],
                    &mut r5[i..],
                    &mut r6[i..],
                    &mut r7[i..],
                ],
                t0,
                t1,
                t2,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{butterfly_fused_2layer, butterfly_fused_3layer, butterfly_row_pair};
    use crate::{field::F128, ntt::additive_ntt_f128::kernels::portable, test_rng::Rng};

    fn rows(rng: &mut Rng, n_rows: usize, len: usize) -> Vec<Vec<F128>> {
        (0..n_rows).map(|_| rng.f128_vec(len)).collect()
    }

    #[test]
    fn butterflies_match_portable() {
        let mut rng = Rng::new(0xB077_E2F1);
        for len in [1usize, 2, 5, 8, 64] {
            let t: Vec<F128> = rng.f128_vec(7);

            let mut want = rows(&mut rng, 2, len);
            let mut got = want.clone();
            {
                let [a, b] = &mut want[..] else { unreachable!() };
                portable::butterfly_row_pair(a, b, t[0]);
                let [a, b] = &mut got[..] else { unreachable!() };
                // SAFETY: this module only compiles with avx2 + pclmulqdq.
                unsafe { butterfly_row_pair(a, b, t[0]) };
            }
            assert_eq!(want, got, "row pair, len {len}");

            let mut want = rows(&mut rng, 4, len);
            let mut got = want.clone();
            {
                let [a, b, c, d] = &mut want[..] else { unreachable!() };
                portable::butterfly_fused_2layer(a, b, c, d, t[0], t[1], t[2]);
                let [a, b, c, d] = &mut got[..] else { unreachable!() };
                unsafe { butterfly_fused_2layer(a, b, c, d, t[0], t[1], t[2]) };
            }
            assert_eq!(want, got, "fused 2, len {len}");

            let mut want = rows(&mut rng, 8, len);
            let mut got = want.clone();
            {
                let t1 = [t[1], t[2]];
                let t2 = [t[3], t[4], t[5], t[6]];
                let mut it = want.iter_mut();
                let w: [&mut [F128]; 8] = core::array::from_fn(|_| it.next().unwrap().as_mut_slice());
                portable::butterfly_fused_3layer(w, t[0], &t1, &t2);
                let mut it = got.iter_mut();
                let g: [&mut [F128]; 8] = core::array::from_fn(|_| it.next().unwrap().as_mut_slice());
                unsafe { butterfly_fused_3layer(g, t[0], &t1, &t2) };
            }
            assert_eq!(want, got, "fused 3, len {len}");
        }
    }
}
