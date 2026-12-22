use core::arch::aarch64::{veorq_u8, vgetq_lane_u64, vld1q_u8, vreinterpretq_u64_u8};

use crate::field::F128;

/// NEON one-row fold: 8 aligned 16-byte loads + 8 XORs, hand-unrolled for
/// `n_chunks = 8` (the k_skip=6 protocol size). Returns the folded F128.
///
/// The table is `Vec<F128>` with each entry 16-byte aligned (F128 is
/// `repr(C, align(16))`), so every `vld1q_u8` lands on an aligned address.
///
/// # Safety
/// Caller must guarantee `table_data` points to ≥ 8 × 256 × 16 valid bytes
/// (an `n_chunks ≥ 8` table) and `bytes_ptr` to ≥ 8 valid bytes.
/// [`fold_one_row_neon_unchecked_8`] without the final lane extraction: the
/// XOR-accumulated row stays in a q register for callers that keep computing
/// on it (the round-2 message chain). Same safety contract.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn fold_one_row_neon_q_unchecked_8(
    table_data: *const u8,
    bytes_ptr: *const u8,
) -> core::arch::aarch64::uint8x16_t {
    use core::arch::aarch64::{veorq_u8, vld1q_u8};
    unsafe {
        const STRIDE: usize = 256 * 16;
        // One u64 load + in-register extracts instead of eight byte loads:
        // the bytes only feed gather addresses, so the extraction rides the
        // integer side and the freed load slots go to the table gathers.
        // Same mechanism as the round-1 prep word-extract (-5.1% there).
        let w = u64::from_le((bytes_ptr as *const u64).read_unaligned());
        let mut acc = vld1q_u8(table_data.add((w & 0xff) as usize * 16));
        for j in 1..8usize {
            acc = veorq_u8(
                acc,
                vld1q_u8(table_data.add(j * STRIDE + ((w >> (8 * j)) & 0xff) as usize * 16)),
            );
        }
        acc
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
// Production callers moved to the q-returning variant; this remains as the
// extraction-included form the NEON-vs-scalar test exercises.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) unsafe fn fold_one_row_neon_unchecked_8(
    table_data: *const u8,
    bytes_ptr: *const u8,
) -> F128 {
    unsafe {
        const STRIDE: usize = 256 * 16;
        let mut acc = vld1q_u8(table_data.add((*bytes_ptr) as usize * 16));
        acc = veorq_u8(
            acc,
            vld1q_u8(table_data.add(1 * STRIDE + (*bytes_ptr.add(1)) as usize * 16)),
        );
        acc = veorq_u8(
            acc,
            vld1q_u8(table_data.add(2 * STRIDE + (*bytes_ptr.add(2)) as usize * 16)),
        );
        acc = veorq_u8(
            acc,
            vld1q_u8(table_data.add(3 * STRIDE + (*bytes_ptr.add(3)) as usize * 16)),
        );
        acc = veorq_u8(
            acc,
            vld1q_u8(table_data.add(4 * STRIDE + (*bytes_ptr.add(4)) as usize * 16)),
        );
        acc = veorq_u8(
            acc,
            vld1q_u8(table_data.add(5 * STRIDE + (*bytes_ptr.add(5)) as usize * 16)),
        );
        acc = veorq_u8(
            acc,
            vld1q_u8(table_data.add(6 * STRIDE + (*bytes_ptr.add(6)) as usize * 16)),
        );
        acc = veorq_u8(
            acc,
            vld1q_u8(table_data.add(7 * STRIDE + (*bytes_ptr.add(7)) as usize * 16)),
        );
        let acc_u64 = vreinterpretq_u64_u8(acc);
        F128 {
            lo: vgetq_lane_u64::<0>(acc_u64),
            hi: vgetq_lane_u64::<1>(acc_u64),
        }
    }
}

/// Fold four consecutive inputs at `src` into the pair `(v0, v1)` with
/// `v = e + r·(e + o)`, all in q registers.
///
/// # Safety
/// Requires the `aes` target feature; `src` must expose four readable `F128`.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[target_feature(enable = "aes")]
#[inline]
unsafe fn fold_x2_q(
    src: *const F128,
    r: core::arch::aarch64::uint64x2_t,
    r_sw: core::arch::aarch64::uint64x2_t,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    use core::arch::aarch64::veorq_u64;

    use crate::field::gf2_128::aarch64::{load_q, mul_sb_q};
    // SAFETY: forwarded contract.
    unsafe {
        let (e0, o0) = (load_q(src), load_q(src.add(1)));
        let (e1, o1) = (load_q(src.add(2)), load_q(src.add(3)));
        let v0 = veorq_u64(e0, mul_sb_q(veorq_u64(e0, o0), r, r_sw));
        let v1 = veorq_u64(e1, mul_sb_q(veorq_u64(e1, o1), r, r_sw));
        (v0, v1)
    }
}

/// Add `eq · a1·b1` to `p1` and `eq · (a0 + a1)·(b0 + b1)` to `p_inf`, the
/// products reduced before the `eq` factor and the `eq` products left
/// unreduced in the accumulators.
///
/// # Safety
/// Requires the `aes` target feature; `eq` must point to a readable `F128`.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[target_feature(enable = "aes")]
#[inline]
unsafe fn pair_msg_acc_q(
    a0: core::arch::aarch64::uint64x2_t,
    a1: core::arch::aarch64::uint64x2_t,
    b0: core::arch::aarch64::uint64x2_t,
    b1: core::arch::aarch64::uint64x2_t,
    eq: *const F128,
    p1: &mut crate::field::gf2_128::aarch64::SbAcc,
    p_inf: &mut crate::field::gf2_128::aarch64::SbAcc,
) {
    use core::arch::aarch64::veorq_u64;

    use crate::field::gf2_128::aarch64::{load_q, mul_sb_q, swap_q};
    // SAFETY: forwarded contract.
    unsafe {
        let bs = veorq_u64(b0, b1);
        let g1 = mul_sb_q(a1, b1, swap_q(b1));
        let g_inf = mul_sb_q(veorq_u64(a0, a1), bs, swap_q(bs));
        let e = load_q(eq);
        let e_sw = swap_q(e);
        p1.mul_acc(g1, e, e_sw);
        p_inf.mul_acc(g_inf, e, e_sw);
    }
}

/// NEON form of the fused fold and message run (see
/// `zerocheck::multilinear::fold_and_message_run` for the contract). Every
/// field element stays in q registers; the two message sums accumulate in
/// schoolbook form and leave the vector file once per run.
///
/// # Safety
/// Requires the `aes` target feature. The slice lengths are checked.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
// The production path is the software-pipelined form; this one is its
// benchmark baseline.
#[cfg_attr(not(test), allow(dead_code))]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn fold_and_message_run_neon(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    r_fold: F128,
    eq_lo: &[F128],
) -> (crate::field::F256Unreduced, crate::field::F256Unreduced) {
    use crate::field::gf2_128::aarch64::{SbAcc, f128_to_q, store_q, swap_q};
    let n = eq_lo.len();
    assert!(a_in.len() == 4 * n && b_in.len() == 4 * n);
    assert!(a_out.len() == 2 * n && b_out.len() == 2 * n);
    // SAFETY: the length checks above bound every load and store.
    unsafe {
        let r = f128_to_q(r_fold);
        let r_sw = swap_q(r);
        let (mut p1, mut p_inf) = (SbAcc::zero(), SbAcc::zero());
        let (ai, bi) = (a_in.as_ptr(), b_in.as_ptr());
        let (ao, bo) = (a_out.as_mut_ptr(), b_out.as_mut_ptr());
        for t in 0..n {
            let (a0, a1) = fold_x2_q(ai.add(4 * t), r, r_sw);
            let (b0, b1) = fold_x2_q(bi.add(4 * t), r, r_sw);
            store_q(ao.add(2 * t), a0);
            store_q(ao.add(2 * t + 1), a1);
            store_q(bo.add(2 * t), b0);
            store_q(bo.add(2 * t + 1), b1);
            pair_msg_acc_q(a0, a1, b0, b1, eq_lo.as_ptr().add(t), &mut p1, &mut p_inf);
        }
        (p1.to_unreduced(), p_inf.to_unreduced())
    }
}

/// NEON form of the pair message run (see
/// `zerocheck::multilinear::pair_message_run` for the contract).
///
/// # Safety
/// Requires the `aes` target feature. The slice lengths are checked.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn pair_message_run_neon(
    a: &[F128],
    b: &[F128],
    eq_lo: &[F128],
) -> (crate::field::F256Unreduced, crate::field::F256Unreduced) {
    use crate::field::gf2_128::aarch64::{SbAcc, load_q};
    let n = eq_lo.len();
    assert!(a.len() == 2 * n && b.len() == 2 * n);
    // SAFETY: the length check above bounds every load.
    unsafe {
        let (mut p1, mut p_inf) = (SbAcc::zero(), SbAcc::zero());
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        for t in 0..n {
            let (a0, a1) = (load_q(ap.add(2 * t)), load_q(ap.add(2 * t + 1)));
            let (b0, b1) = (load_q(bp.add(2 * t)), load_q(bp.add(2 * t + 1)));
            pair_msg_acc_q(a0, a1, b0, b1, eq_lo.as_ptr().add(t), &mut p1, &mut p_inf);
        }
        (p1.to_unreduced(), p_inf.to_unreduced())
    }
}

/// Karatsuba form of [`fold_and_message_run_neon`]: 5 PMULL per reduced
/// product (3 + 2 for the reduction) and 3 per accumulated one, against 6 and
/// 4 for schoolbook, at the cost of more non-PMULL vector ops. Same values.
///
/// # Safety
/// Requires the `aes` target feature. The slice lengths are checked.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
// Measured against the default kernel by the run benchmark.
#[cfg_attr(not(test), allow(dead_code))]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn fold_and_message_run_neon_ka(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    r_fold: F128,
    eq_lo: &[F128],
) -> (crate::field::F256Unreduced, crate::field::F256Unreduced) {
    use core::arch::aarch64::veorq_u64;

    use crate::field::gf2_128::aarch64::{KaAcc, f128_to_q, half_sum_q, load_q, mul_ka_q, store_q};
    let n = eq_lo.len();
    assert!(a_in.len() == 4 * n && b_in.len() == 4 * n);
    assert!(a_out.len() == 2 * n && b_out.len() == 2 * n);
    // SAFETY: the length checks above bound every load and store.
    unsafe {
        let r = f128_to_q(r_fold);
        let r_sum = half_sum_q(r);
        let fold = |p: *const F128| {
            let (e0, o0, e1, o1) = (load_q(p), load_q(p.add(1)), load_q(p.add(2)), load_q(p.add(3)));
            (
                veorq_u64(e0, mul_ka_q(veorq_u64(e0, o0), r, r_sum)),
                veorq_u64(e1, mul_ka_q(veorq_u64(e1, o1), r, r_sum)),
            )
        };
        let (mut p1, mut p_inf) = (KaAcc::zero(), KaAcc::zero());
        let (ai, bi) = (a_in.as_ptr(), b_in.as_ptr());
        let (ao, bo) = (a_out.as_mut_ptr(), b_out.as_mut_ptr());
        for t in 0..n {
            let (a0, a1) = fold(ai.add(4 * t));
            let (b0, b1) = fold(bi.add(4 * t));
            store_q(ao.add(2 * t), a0);
            store_q(ao.add(2 * t + 1), a1);
            store_q(bo.add(2 * t), b0);
            store_q(bo.add(2 * t + 1), b1);
            let bs = veorq_u64(b0, b1);
            let g1 = mul_ka_q(a1, b1, half_sum_q(b1));
            let gi = mul_ka_q(veorq_u64(a0, a1), bs, half_sum_q(bs));
            let e = load_q(eq_lo.as_ptr().add(t));
            let e_sum = half_sum_q(e);
            p1.mul_acc(g1, half_sum_q(g1), e, e_sum);
            p_inf.mul_acc(gi, half_sum_q(gi), e, e_sum);
        }
        (p1.to_sb().to_unreduced(), p_inf.to_sb().to_unreduced())
    }
}

/// Software-pipelined form of [`fold_and_message_run_neon`]: the folds of
/// pair `t + 1` are issued in the same loop body as the message products of
/// pair `t`, so the two independent dependency chains interleave in program
/// order. One pair's chain (fold, product, accumulate: about 50 cycles of
/// latency) does not fit with the next pair in a 128-entry reorder window
/// when the body is laid out pair by pair; interleaved, it does. Same
/// values.
///
/// # Safety
/// Requires the `aes` target feature. The slice lengths are checked.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn fold_and_message_run_neon_sp(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    r_fold: F128,
    eq_lo: &[F128],
) -> (crate::field::F256Unreduced, crate::field::F256Unreduced) {
    use crate::field::gf2_128::aarch64::{SbAcc, f128_to_q, store_q, swap_q};
    let n = eq_lo.len();
    assert!(a_in.len() == 4 * n && b_in.len() == 4 * n);
    assert!(a_out.len() == 2 * n && b_out.len() == 2 * n);
    if n == 0 {
        return (crate::field::F256Unreduced::ZERO, crate::field::F256Unreduced::ZERO);
    }
    // SAFETY: the length checks above bound every load and store; the fold
    // of pair `t + 1` is issued only while `t + 1 < n`.
    unsafe {
        let r = f128_to_q(r_fold);
        let r_sw = swap_q(r);
        let (mut p1, mut p_inf) = (SbAcc::zero(), SbAcc::zero());
        let (ai, bi) = (a_in.as_ptr(), b_in.as_ptr());
        let (ao, bo) = (a_out.as_mut_ptr(), b_out.as_mut_ptr());
        let (mut a0, mut a1) = fold_x2_q(ai, r, r_sw);
        let (mut b0, mut b1) = fold_x2_q(bi, r, r_sw);
        for t in 0..n {
            store_q(ao.add(2 * t), a0);
            store_q(ao.add(2 * t + 1), a1);
            store_q(bo.add(2 * t), b0);
            store_q(bo.add(2 * t + 1), b1);
            let cur = (a0, a1, b0, b1);
            if t + 1 < n {
                (a0, a1) = fold_x2_q(ai.add(4 * (t + 1)), r, r_sw);
                (b0, b1) = fold_x2_q(bi.add(4 * (t + 1)), r, r_sw);
            }
            pair_msg_acc_q(cur.0, cur.1, cur.2, cur.3, eq_lo.as_ptr().add(t), &mut p1, &mut p_inf);
        }
        (p1.to_unreduced(), p_inf.to_unreduced())
    }
}

#[cfg(all(test, target_arch = "aarch64", target_feature = "aes"))]
mod neon_run_tests {
    use super::{
        fold_and_message_run_neon, fold_and_message_run_neon_ka, fold_and_message_run_neon_sp,
        pair_message_run_neon,
    };
    use crate::{
        field::{F128, F256Unreduced},
        test_rng::Rng,
    };

    fn edge_or_random(rng: &mut Rng, i: usize) -> F128 {
        match i % 11 {
            0 => F128::ZERO,
            1 => F128::ONE,
            2 => F128::new(u64::MAX, u64::MAX),
            3 => F128::new(0, 1 << 63),
            _ => rng.f128(),
        }
    }

    fn scalar_msg(
        a0: F128,
        a1: F128,
        b0: F128,
        b1: F128,
        eq: F128,
    ) -> (F256Unreduced, F256Unreduced) {
        (
            eq.mul_unreduced(a1 * b1),
            eq.mul_unreduced((a0 + a1) * (b0 + b1)),
        )
    }

    #[test]
    fn neon_fold_and_message_run_matches_scalar() {
        let mut rng = Rng::new(0xA64_F01D);
        for n in [0usize, 1, 2, 3, 7, 64, 129] {
            let a_in: Vec<F128> = (0..4 * n).map(|i| edge_or_random(&mut rng, i)).collect();
            let b_in: Vec<F128> = (0..4 * n)
                .map(|i| edge_or_random(&mut rng, i + 5))
                .collect();
            let eq: Vec<F128> = (0..n).map(|i| edge_or_random(&mut rng, i + 2)).collect();
            for r in [
                rng.f128(),
                F128::ZERO,
                F128::ONE,
                F128::new(u64::MAX, u64::MAX),
            ] {
                let fold = |v: &[F128]| -> Vec<F128> {
                    (0..2 * n)
                        .map(|t| v[2 * t] + r * (v[2 * t] + v[2 * t + 1]))
                        .collect()
                };
                let (aw, bw) = (fold(&a_in), fold(&b_in));
                let mut want = (F256Unreduced::ZERO, F256Unreduced::ZERO);
                for t in 0..n {
                    let m = scalar_msg(aw[2 * t], aw[2 * t + 1], bw[2 * t], bw[2 * t + 1], eq[t]);
                    want.0 ^= m.0;
                    want.1 ^= m.1;
                }
                let mut ao = vec![F128::ZERO; 2 * n];
                let mut bo = vec![F128::ZERO; 2 * n];
                // SAFETY: the cfg gate supplies the aes feature.
                let got =
                    unsafe { fold_and_message_run_neon(&a_in, &b_in, &mut ao, &mut bo, r, &eq) };
                assert_eq!(ao, aw, "a fold n={n}");
                assert_eq!(bo, bw, "b fold n={n}");
                assert_eq!(got, want, "message n={n}");
                let (mut ao2, mut bo2) = (vec![F128::ZERO; 2 * n], vec![F128::ZERO; 2 * n]);
                // SAFETY: the cfg gate supplies the aes feature.
                let got =
                    unsafe { fold_and_message_run_neon_ka(&a_in, &b_in, &mut ao2, &mut bo2, r, &eq) };
                assert_eq!((ao2, bo2, got), (aw.clone(), bw.clone(), want), "karatsuba n={n}");
                let (mut ao3, mut bo3) = (vec![F128::ZERO; 2 * n], vec![F128::ZERO; 2 * n]);
                // SAFETY: the cfg gate supplies the aes feature.
                let got =
                    unsafe { fold_and_message_run_neon_sp(&a_in, &b_in, &mut ao3, &mut bo3, r, &eq) };
                assert_eq!((ao3, bo3, got), (aw.clone(), bw.clone(), want), "pipelined n={n}");
            }
        }
    }

    #[test]
    fn neon_pair_message_run_matches_scalar() {
        let mut rng = Rng::new(0xA64_9A1);
        for n in [0usize, 1, 2, 5, 33, 200] {
            let a: Vec<F128> = (0..2 * n).map(|i| edge_or_random(&mut rng, i)).collect();
            let b: Vec<F128> = (0..2 * n)
                .map(|i| edge_or_random(&mut rng, i + 3))
                .collect();
            let eq: Vec<F128> = (0..n).map(|i| edge_or_random(&mut rng, i + 7)).collect();
            let mut want = (F256Unreduced::ZERO, F256Unreduced::ZERO);
            for t in 0..n {
                let m = scalar_msg(a[2 * t], a[2 * t + 1], b[2 * t], b[2 * t + 1], eq[t]);
                want.0 ^= m.0;
                want.1 ^= m.1;
            }
            // SAFETY: the cfg gate supplies the aes feature.
            let got = unsafe { pair_message_run_neon(&a, &b, &eq) };
            assert_eq!(got, want, "n={n}");
        }
    }

    /// Single-thread timing of the NEON runs against the scalar field-op
    /// loops they replace. Timing only:
    /// `cargo test --release -p flock-core neon_run_bench -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn neon_run_bench() {
        use std::{hint::black_box, time::Instant};
        let mut rng = Rng::new(3);
        for n in [1usize << 10, 1 << 20] {
            let reps = (1usize << 24) / n;
            let a_in: Vec<F128> = (0..4 * n).map(|_| rng.f128()).collect();
            let b_in: Vec<F128> = (0..4 * n).map(|_| rng.f128()).collect();
            let eq: Vec<F128> = (0..n).map(|_| rng.f128()).collect();
            let r = rng.f128();
            let mut ao = vec![F128::ZERO; 2 * n];
            let mut bo = vec![F128::ZERO; 2 * n];
            let time = |f: &mut dyn FnMut()| {
                f();
                let t0 = Instant::now();
                for _ in 0..reps {
                    f();
                }
                t0.elapsed().as_nanos() as f64 / (reps * n) as f64
            };
            let scalar_fold = time(&mut || {
                let (mut p1, mut pi) = (F256Unreduced::ZERO, F256Unreduced::ZERO);
                for t in 0..n {
                    let i = 4 * t;
                    let a0 = a_in[i] + r * (a_in[i + 1] + a_in[i]);
                    let a1 = a_in[i + 2] + r * (a_in[i + 3] + a_in[i + 2]);
                    let b0 = b_in[i] + r * (b_in[i + 1] + b_in[i]);
                    let b1 = b_in[i + 2] + r * (b_in[i + 3] + b_in[i + 2]);
                    ao[2 * t] = a0;
                    ao[2 * t + 1] = a1;
                    bo[2 * t] = b0;
                    bo[2 * t + 1] = b1;
                    p1 ^= eq[t].mul_unreduced(a1 * b1);
                    pi ^= eq[t].mul_unreduced((a0 + a1) * (b0 + b1));
                }
                black_box((p1, pi));
            });
            let neon_fold = time(&mut || {
                // SAFETY: the cfg gate supplies the aes feature.
                black_box(unsafe {
                    fold_and_message_run_neon(&a_in, &b_in, &mut ao, &mut bo, r, &eq)
                });
            });
            let neon_ka = time(&mut || {
                // SAFETY: the cfg gate supplies the aes feature.
                black_box(unsafe { fold_and_message_run_neon_ka(&a_in, &b_in, &mut ao, &mut bo, r, &eq) });
            });
            let neon_sp = time(&mut || {
                // SAFETY: the cfg gate supplies the aes feature.
                black_box(unsafe { fold_and_message_run_neon_sp(&a_in, &b_in, &mut ao, &mut bo, r, &eq) });
            });
            println!("n={n:>8}: fold_and_message karatsuba {neon_ka:6.2} ns/pair, pipelined {neon_sp:6.2} ns/pair");
            let (a2, b2) = (&a_in[..2 * n], &b_in[..2 * n]);
            let scalar_pair = time(&mut || {
                let (mut p1, mut pi) = (F256Unreduced::ZERO, F256Unreduced::ZERO);
                for t in 0..n {
                    let (a0, a1, b0, b1) = (a2[2 * t], a2[2 * t + 1], b2[2 * t], b2[2 * t + 1]);
                    p1 ^= eq[t].mul_unreduced(a1 * b1);
                    pi ^= eq[t].mul_unreduced((a0 + a1) * (b0 + b1));
                }
                black_box((p1, pi));
            });
            let neon_pair = time(&mut || {
                // SAFETY: the cfg gate supplies the aes feature.
                black_box(unsafe { pair_message_run_neon(a2, b2, &eq) });
            });
            println!(
                "n={n:>8}: fold_and_message scalar {scalar_fold:6.2} ns/pair neon {neon_fold:6.2} ({:.2}x) | pair_message scalar {scalar_pair:6.2} neon {neon_pair:6.2} ({:.2}x)",
                scalar_fold / neon_fold,
                scalar_pair / neon_pair
            );
        }
    }
}
