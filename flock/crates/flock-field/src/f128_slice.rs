//! Architecture-selected kernels over contiguous [`F128`] slices.

use crate::F128;
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
use crate::f128_slice::aarch64::fold_pairs as fold_pairs_aarch64;
#[cfg(any(
    test,
    not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ),
        all(target_arch = "aarch64", target_feature = "aes")
    ))
))]
use crate::f128_slice::portable::fold_pairs as fold_pairs_portable;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
use crate::f128_slice::x86_64::fold_pairs as fold_pairs_x86_64;

#[cfg(any(
    test,
    not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ),
        all(target_arch = "aarch64", target_feature = "aes")
    ))
))]
mod portable;

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
mod aarch64;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
mod x86_64;

/// Fold adjacent pairs from `src` into `dst`, starting at pair `base`.
///
/// Computes `dst[t] = src[2j] * (1 + r) + src[2j + 1] * r`, where
/// `j = base + t`. Architecture selection is resolved at compile time.
#[inline]
pub fn fold_pairs(src: &[F128], base: usize, dst: &mut [F128], r: F128) {
    assert!(
        base <= src.len() / 2 && dst.len() <= src.len() / 2 - base,
        "fold source must contain both elements for every destination pair"
    );

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    // SAFETY: the cfg gate guarantees the required target features and the
    // bounds check above guarantees both source elements for every output.
    unsafe {
        fold_pairs_x86_64(src, base, dst, r);
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    // SAFETY: the cfg gate guarantees PMULL support through the aes feature;
    // the bounds check above guarantees both source elements for every output.
    unsafe {
        fold_pairs_aarch64(src, base, dst, r);
    }

    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ),
        all(target_arch = "aarch64", target_feature = "aes")
    )))]
    fold_pairs_portable(src, base, dst, r);
}

/// Elementwise product: `dst[i] = a[i] * b[i]` over `dst.len()` elements.
/// Architecture selection is resolved at compile time; every path returns
/// the same field elements.
#[inline]
pub fn mul_elementwise(a: &[F128], b: &[F128], dst: &mut [F128]) {
    assert!(
        a.len() >= dst.len() && b.len() >= dst.len(),
        "both factors must cover the destination"
    );

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    // SAFETY: the cfg gate guarantees the required target features and the
    // length check above covers every element read.
    unsafe {
        crate::f128_slice::x86_64::mul_elementwise(a, b, dst);
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    // SAFETY: the cfg gate guarantees PMULL support through the aes feature;
    // the length check above covers every element read.
    unsafe {
        crate::f128_slice::aarch64::mul_elementwise(a, b, dst);
    }

    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ),
        all(target_arch = "aarch64", target_feature = "aes")
    )))]
    for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
        *d = x * y;
    }
}

/// Fold four consecutive elements of `a` and of `b` at `r` per group into
/// `ao[2t..2t + 2]` and `bo[2t..2t + 2]` (`v = e + r·(e + o)` per adjacent
/// pair), and return the next product-sum-check message
/// `(Σ_t a1·b1, Σ_t (a0 + a1)·(b0 + b1))` over the folded pairs. Covers the
/// largest whole number of groups that all four slices hold. Every path
/// returns the same field elements.
#[inline]
pub fn fold_quads_and_products(
    a: &[F128],
    b: &[F128],
    r: F128,
    ao: &mut [F128],
    bo: &mut [F128],
) -> (F128, F128) {
    let n = (a.len() / 4).min(b.len() / 4).min(ao.len() / 2).min(bo.len() / 2);

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    // SAFETY: the cfg gate guarantees PMULL through the aes feature; `n` is
    // bounded by every slice length.
    unsafe {
        crate::f128_slice::aarch64::fold_quads_and_products(a, b, r, ao, bo, n)
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    fold_quads_and_products_scalar(a, b, r, ao, bo, n)
}

/// Scalar reference of [`fold_quads_and_products`] over `n` groups.
#[cfg_attr(all(target_arch = "aarch64", target_feature = "aes", not(test)), allow(dead_code))]
fn fold_quads_and_products_scalar(
    a: &[F128],
    b: &[F128],
    r: F128,
    ao: &mut [F128],
    bo: &mut [F128],
    n: usize,
) -> (F128, F128) {
    let (mut g1, mut gi) = (F128::ZERO, F128::ZERO);
    for (((op, opb), aq), bq) in ao[..2 * n]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(bo[..2 * n].as_chunks_mut::<2>().0.iter_mut())
        .zip(a[..4 * n].as_chunks::<4>().0.iter())
        .zip(b[..4 * n].as_chunks::<4>().0.iter())
    {
        let na0 = aq[0] + r * (aq[1] + aq[0]);
        let na1 = aq[2] + r * (aq[3] + aq[2]);
        let nb0 = bq[0] + r * (bq[1] + bq[0]);
        let nb1 = bq[2] + r * (bq[3] + bq[2]);
        op[0] = na0;
        op[1] = na1;
        opb[0] = nb0;
        opb[1] = nb1;
        g1 += na1 * nb1;
        gi += (na0 + na1) * (nb0 + nb1);
    }
    (g1, gi)
}

#[cfg(test)]
mod tests {
    use crate::f128_slice::{F128, fold_pairs, fold_pairs_portable, mul_elementwise};

    #[test]
    fn elementwise_product_matches_scalar_with_tail() {
        let mut state = 0x1319_8a2e_0370_7344_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut elems = |n: usize| -> Vec<F128> {
            (0..n)
                .map(|_| F128 {
                    lo: next(),
                    hi: next(),
                })
                .collect()
        };
        for n in [0usize, 1, 3, 4, 7, 21] {
            let (a, b) = (elems(n + 2), elems(n));
            let mut got = vec![F128::ZERO; n];
            mul_elementwise(&a, &b, &mut got);
            let want: Vec<F128> = a.iter().zip(&b).map(|(&x, &y)| x * y).collect();
            assert_eq!(got, want, "length {n}");
        }
    }

    #[test]
    fn fold_quads_and_products_matches_scalar() {
        use crate::f128_slice::{fold_quads_and_products, fold_quads_and_products_scalar};
        let mut state = 0x6a09_e667_f3bc_c908_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let edges = [F128::ZERO, F128::ONE, F128 { lo: u64::MAX, hi: u64::MAX }, F128 { lo: 0, hi: 1 << 63 }];
        for n in [0usize, 1, 2, 5, 64] {
            let mut elems = |m: usize| -> Vec<F128> {
                (0..m)
                    .map(|i| if i % 7 == 3 { edges[i % 4] } else { F128 { lo: next(), hi: next() } })
                    .collect()
            };
            // One spare input element and one spare output pair: only whole groups count.
            let (a, b) = (elems(4 * n + 3), elems(4 * n + 1));
            for r in [F128 { lo: 0x1234_5678_9abc_def1, hi: 0x0fed_cba9_8765_4321 }, F128::ZERO, F128::ONE, edges[2]] {
                let (mut ao, mut bo) = (vec![F128::ZERO; 2 * n + 2], vec![F128::ZERO; 2 * n]);
                let (mut ao2, mut bo2) = (ao.clone(), bo.clone());
                let want = fold_quads_and_products_scalar(&a, &b, r, &mut ao, &mut bo, n);
                let got = fold_quads_and_products(&a, &b, r, &mut ao2, &mut bo2);
                assert_eq!(got, want, "n={n}");
                assert_eq!((ao2, bo2), (ao, bo), "n={n}");
            }
        }
    }

    #[test]
    fn selected_fold_matches_portable_with_offset_and_tail() {
        let mut state = 0x243f_6a88_85a3_08d3_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let src: Vec<F128> = (0..30)
            .map(|_| F128 {
                lo: next(),
                hi: next(),
            })
            .collect();
        let r = F128 {
            lo: next(),
            hi: next(),
        };
        let mut expected = vec![F128::ZERO; 9];
        let mut actual = vec![F128::ZERO; 9];

        fold_pairs_portable(&src, 3, &mut expected, r);
        fold_pairs(&src, 3, &mut actual, r);

        assert_eq!(actual, expected);

        // Edge operands: zero, one, all-ones and top-bit elements and challenges.
        let edges = [
            F128::ZERO,
            F128::ONE,
            F128::new(u64::MAX, u64::MAX),
            F128::new(0, 1 << 63),
            F128::new(1 << 63, 0),
        ];
        let src: Vec<F128> = (0..2 * edges.len() * edges.len())
            .map(|i| edges[(i / edges.len() + i) % edges.len()])
            .collect();
        for &r in &edges {
            let n = src.len() / 2;
            let mut expected = vec![F128::ZERO; n];
            let mut actual = vec![F128::ZERO; n];
            fold_pairs_portable(&src, 0, &mut expected, r);
            fold_pairs(&src, 0, &mut actual, r);
            assert_eq!(actual, expected, "edge r={r:?}");
        }
    }
}
