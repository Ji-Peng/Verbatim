use crate::{
    F128,
    gf2_128::aarch64::{f128_to_q, load_q, mul_sb_q, store_q, swap_q},
};

/// Pair fold `dst[t] = e + r·(e + o)` with `(e, o) = src[2(base+t)..]`, every
/// element in q registers (PMULL schoolbook, PMULL2 reduction). Equal to
/// `e·(1 + r) + o·r` in the field.
///
/// # Safety
/// Requires the `aes` target feature; the caller guarantees both source
/// elements for every destination pair.
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_pairs(src: &[F128], base: usize, dst: &mut [F128], r: F128) {
    use core::arch::aarch64::veorq_u64;
    debug_assert!(2 * (base + dst.len()) <= src.len());
    // SAFETY: the caller guarantees `2 * (base + dst.len()) <= src.len()`.
    unsafe {
        let rq = f128_to_q(r);
        let r_sw = swap_q(rq);
        let s = src.as_ptr().add(2 * base);
        let d = dst.as_mut_ptr();
        for t in 0..dst.len() {
            let e = load_q(s.add(2 * t));
            let o = load_q(s.add(2 * t + 1));
            store_q(d.add(t), veorq_u64(e, mul_sb_q(veorq_u64(e, o), rq, r_sw)));
        }
    }
}

/// Elementwise product `dst[i] = a[i] · b[i]` in q registers.
///
/// # Safety
/// Requires the `aes` target feature; `a` and `b` must cover `dst`.
#[target_feature(enable = "aes")]
pub(super) unsafe fn mul_elementwise(a: &[F128], b: &[F128], dst: &mut [F128]) {
    debug_assert!(a.len() >= dst.len() && b.len() >= dst.len());
    // SAFETY: the caller guarantees both factors cover `dst`.
    unsafe {
        let (ap, bp, d) = (a.as_ptr(), b.as_ptr(), dst.as_mut_ptr());
        for i in 0..dst.len() {
            let bq = load_q(bp.add(i));
            store_q(d.add(i), mul_sb_q(load_q(ap.add(i)), bq, swap_q(bq)));
        }
    }
}

/// NEON form of [`super::fold_quads_and_products`]: both folds in q
/// registers; the two product sums accumulate unreduced in schoolbook form
/// and reduce once.
///
/// # Safety
/// Requires the `aes` target feature; `a`, `b` expose `4·n` and `ao`, `bo`
/// `2·n` elements.
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_quads_and_products(
    a: &[F128],
    b: &[F128],
    r: F128,
    ao: &mut [F128],
    bo: &mut [F128],
    n: usize,
) -> (F128, F128) {
    use core::arch::aarch64::veorq_u64;

    use crate::gf2_128::aarch64::SbAcc;
    debug_assert!(a.len() >= 4 * n && b.len() >= 4 * n && ao.len() >= 2 * n && bo.len() >= 2 * n);
    // SAFETY: the caller guarantees the lengths above.
    unsafe {
        let rq = f128_to_q(r);
        let r_sw = swap_q(rq);
        let fold = |p: *const F128| {
            let (e0, o0, e1, o1) = (load_q(p), load_q(p.add(1)), load_q(p.add(2)), load_q(p.add(3)));
            (
                veorq_u64(e0, mul_sb_q(veorq_u64(e0, o0), rq, r_sw)),
                veorq_u64(e1, mul_sb_q(veorq_u64(e1, o1), rq, r_sw)),
            )
        };
        let (mut g1, mut gi) = (SbAcc::zero(), SbAcc::zero());
        if n == 0 {
            return (F128::ZERO, F128::ZERO);
        }
        let (ap, bp, aop, bop) = (a.as_ptr(), b.as_ptr(), ao.as_mut_ptr(), bo.as_mut_ptr());
        // Software-pipelined: the folds of group t + 1 are issued beside the
        // products of group t, so the two dependency chains interleave.
        let (mut a0, mut a1) = fold(ap);
        let (mut b0, mut b1) = fold(bp);
        for t in 0..n {
            store_q(aop.add(2 * t), a0);
            store_q(aop.add(2 * t + 1), a1);
            store_q(bop.add(2 * t), b0);
            store_q(bop.add(2 * t + 1), b1);
            let (c0, c1, d0, d1) = (a0, a1, b0, b1);
            if t + 1 < n {
                (a0, a1) = fold(ap.add(4 * (t + 1)));
                (b0, b1) = fold(bp.add(4 * (t + 1)));
            }
            g1.mul_acc(c1, d1, swap_q(d1));
            let ds = veorq_u64(d0, d1);
            gi.mul_acc(veorq_u64(c0, c1), ds, swap_q(ds));
        }
        (g1.reduce(), gi.reduce())
    }
}
