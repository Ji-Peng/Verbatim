use crate::field::{F128, gf2_128::aarch64::ghash_mul_vec2_neon};

/// Process two butterflies at a time within a block sharing one twiddle.
///
/// # Safety
/// Requires the `aes` target feature.
#[target_feature(enable = "aes")]
pub(super) unsafe fn butterfly_block(chunk: &mut [F128], twiddle: F128, half: usize) {
    debug_assert!(half >= 2);
    debug_assert_eq!(chunk.len(), 2 * half);
    let mut idx0 = 0;
    while idx0 < half {
        let idx1 = idx0 + half;
        let u_a = chunk[idx0];
        let v_a = chunk[idx1];
        let u_b = chunk[idx0 + 1];
        let v_b = chunk[idx1 + 1];

        // SAFETY: caller guarantees the aes target feature.
        let product = unsafe { ghash_mul_vec2_neon([twiddle, twiddle], [v_a, v_b]) };
        let new_u_a = F128 {
            lo: u_a.lo ^ product[0].lo,
            hi: u_a.hi ^ product[0].hi,
        };
        let new_u_b = F128 {
            lo: u_b.lo ^ product[1].lo,
            hi: u_b.hi ^ product[1].hi,
        };
        let new_v_a = F128 {
            lo: v_a.lo ^ new_u_a.lo,
            hi: v_a.hi ^ new_u_a.hi,
        };
        let new_v_b = F128 {
            lo: v_b.lo ^ new_u_b.lo,
            hi: v_b.hi ^ new_u_b.hi,
        };

        chunk[idx0] = new_u_a;
        chunk[idx1] = new_v_a;
        chunk[idx0 + 1] = new_u_b;
        chunk[idx1 + 1] = new_v_b;
        idx0 += 2;
    }
}

/// Process the single pair in each of two adjacent blocks with distinct
/// twiddles.
///
/// # Safety
/// Requires the `aes` target feature.
#[target_feature(enable = "aes")]
pub(super) unsafe fn butterfly_block_pair(chunk: &mut [F128], t_a: F128, t_b: F128) {
    debug_assert_eq!(chunk.len(), 4);
    let u_a = chunk[0];
    let v_a = chunk[1];
    let u_b = chunk[2];
    let v_b = chunk[3];

    // SAFETY: caller guarantees the aes target feature.
    let product = unsafe { ghash_mul_vec2_neon([t_a, t_b], [v_a, v_b]) };
    let new_u_a = F128 {
        lo: u_a.lo ^ product[0].lo,
        hi: u_a.hi ^ product[0].hi,
    };
    let new_u_b = F128 {
        lo: u_b.lo ^ product[1].lo,
        hi: u_b.hi ^ product[1].hi,
    };
    let new_v_a = F128 {
        lo: v_a.lo ^ new_u_a.lo,
        hi: v_a.hi ^ new_u_a.hi,
    };
    let new_v_b = F128 {
        lo: v_b.lo ^ new_u_b.lo,
        hi: v_b.hi ^ new_u_b.hi,
    };

    chunk[0] = new_u_a;
    chunk[1] = new_v_a;
    chunk[2] = new_u_b;
    chunk[3] = new_v_b;
}

// ---------------------------------------------------------------------------
// Radix-8 (fused-3-layer) top-pass kernels for the streaming commit.
//
// Everything stays in q registers: values load once per row group, run all
// three butterfly levels through `mul_q` (the field lib's q-resident PMULL
// multiply), and store once — no F128 struct round-trips through the GPR
// file. The from-src variant additionally stages its outputs in L1 stack
// tiles and emits each destination row as one sequential non-temporal burst:
// per-lane scatter stores interleave sixteen 16 B streams spaced tens of MB
// apart, which defeats the streaming-store detector and pays a full RFO read
// on the fresh destination lines (this is what sank the first fused-3
// attempt). Ideas from the challenge tree's ranked top; re-derived here.
// ---------------------------------------------------------------------------

/// One forward butterfly, fully in q registers: `u' = u + v·t`, `v' = v + u'`.
#[inline(always)]
unsafe fn butterfly_q(
    u: core::arch::aarch64::uint64x2_t,
    v: core::arch::aarch64::uint64x2_t,
    t: core::arch::aarch64::uint64x2_t,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    use core::arch::aarch64::veorq_u64;
    unsafe {
        let new_u = veorq_u64(u, crate::field::gf2_128::aarch64::mul_q(v, t));
        (new_u, veorq_u64(v, new_u))
    }
}

/// Zero-twiddle butterfly: `u' = u`, `v' = v + u`.
#[inline(always)]
unsafe fn butterfly_zero_q(
    u: core::arch::aarch64::uint64x2_t,
    v: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe { core::arch::aarch64::veorq_u64(v, u) }
}

/// General fused-3 chain over 8 q values (levels at strides 4, 2, 1;
/// twiddles `t[0]`, `t[1..3]`, `t[3..7]`).
#[inline(always)]
unsafe fn fused3_chain_q(
    v: &mut [core::arch::aarch64::uint64x2_t; 8],
    t: &[core::arch::aarch64::uint64x2_t; 7],
) {
    unsafe {
        for i in 0..4 {
            let (a, b) = butterfly_q(v[i], v[i + 4], t[0]);
            v[i] = a;
            v[i + 4] = b;
        }
        for s in 0..2 {
            for i in 0..2 {
                let (u, w) = (4 * s + i, 4 * s + i + 2);
                let (a, b) = butterfly_q(v[u], v[w], t[1 + s]);
                v[u] = a;
                v[w] = b;
            }
        }
        for s in 0..4 {
            let (a, b) = butterfly_q(v[2 * s], v[2 * s + 1], t[3 + s]);
            v[2 * s] = a;
            v[2 * s + 1] = b;
        }
    }
}

/// Zero-root fused-3 chain: block 0's twiddles at positions 0, 1 and 3 are
/// zero (the block-0 spine), so those butterflies are XOR-only.
#[inline(always)]
unsafe fn fused3_chain_zero_root_q(
    v: &mut [core::arch::aarch64::uint64x2_t; 8],
    t: &[core::arch::aarch64::uint64x2_t; 7],
) {
    unsafe {
        for i in 0..4 {
            v[i + 4] = butterfly_zero_q(v[i], v[i + 4]);
        }
        for i in 0..2 {
            v[i + 2] = butterfly_zero_q(v[i], v[i + 2]);
        }
        for i in 4..6 {
            let (a, b) = butterfly_q(v[i], v[i + 2], t[2]);
            v[i] = a;
            v[i + 2] = b;
        }
        v[1] = butterfly_zero_q(v[0], v[1]);
        for s in 1..4 {
            let (a, b) = butterfly_q(v[2 * s], v[2 * s + 1], t[3 + s]);
            v[2 * s] = a;
            v[2 * s + 1] = b;
        }
    }
}

/// In-place fused-3 rows `[row_start, row_end)` of one block. `zero_root`
/// selects the block-0 chain (caller guarantees `t[0]==t[1]==t[3]==0` there).
///
/// # Safety
/// Row geometry valid; concurrent calls own disjoint row ranges of this
/// block; PMULL available (cfg).
pub(super) unsafe fn butterfly_fused_3layer_rows(
    ptr: *mut F128,
    eighth: usize,
    num_ntts: usize,
    row_start: usize,
    row_end: usize,
    twiddles: &[F128; 7],
    zero_root: bool,
) {
    use core::arch::aarch64::{uint64x2_t, vld1q_u64, vst1q_u64};
    unsafe {
        let t: [uint64x2_t; 7] =
            core::array::from_fn(|i| vld1q_u64((&raw const twiddles[i]).cast::<u64>()));
        let step = eighth * num_ntts;
        for r in row_start..row_end {
            for lane in 0..num_ntts {
                let base = ptr.add(r * num_ntts + lane);
                let mut v: [uint64x2_t; 8] =
                    core::array::from_fn(|i| vld1q_u64(base.add(i * step).cast::<u64>()));
                if zero_root {
                    fused3_chain_zero_root_q(&mut v, &t);
                } else {
                    fused3_chain_q(&mut v, &t);
                }
                for (i, value) in v.iter().enumerate() {
                    vst1q_u64(base.add(i * step).cast::<u64>(), *value);
                }
            }
        }
    }
}

/// Rate-1/2 first-pass row kernel: loads the radix-8 row group from `msg`
/// once and evaluates BOTH layer-1 blocks' fused-3 chains on those registers
/// (zero-root for `dst0` = block 0, general for `dst1` = block 1), staging
/// outputs in two L1-resident tiles and emitting each destination row's lane
/// run as one sequential non-temporal burst (see module comment).
///
/// # Safety
/// Geometry valid for all three pointers; disjoint row groups across
/// concurrent calls; `num_ntts` even and ≤ 64; `t_zero[0]==t_zero[1]==
/// t_zero[3]==0`; PMULL available.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn butterfly_fused_3layer_dual_from_src_row(
    src: *const F128,
    dst0: *mut F128,
    dst1: *mut F128,
    eighth: usize,
    num_ntts: usize,
    r: usize,
    t_zero: &[F128; 7],
    t_gen: &[F128; 7],
) {
    use core::arch::aarch64::{uint64x2_t, vld1q_u64, vst1q_u64};

    #[inline(always)]
    unsafe fn store_pair_nt(dst: *mut F128, x: uint64x2_t, y: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {x:q}, {y:q}, [{dst}]",
                dst = in(reg) dst,
                x = in(vreg) x,
                y = in(vreg) y,
                options(nostack, preserves_flags),
            );
        }
    }

    unsafe {
        debug_assert!(num_ntts <= 64 && num_ntts.is_multiple_of(2));
        debug_assert_eq!(t_zero[0], F128::ZERO);
        debug_assert_eq!(t_zero[1], F128::ZERO);
        debug_assert_eq!(t_zero[3], F128::ZERO);
        let tz: [uint64x2_t; 7] =
            core::array::from_fn(|i| vld1q_u64((&raw const t_zero[i]).cast::<u64>()));
        let tg: [uint64x2_t; 7] =
            core::array::from_fn(|i| vld1q_u64((&raw const t_gen[i]).cast::<u64>()));

        // 8 rows × ≤64 lanes staging tiles, L1-resident.
        let mut stage0 = [F128 { lo: 0, hi: 0 }; 512];
        let mut stage1 = [F128 { lo: 0, hi: 0 }; 512];

        let off = r * num_ntts;
        let step = eighth * num_ntts;
        for lane in 0..num_ntts {
            let src_base = src.add(off + lane);
            let loaded: [uint64x2_t; 8] =
                core::array::from_fn(|i| vld1q_u64(src_base.add(i * step).cast::<u64>()));
            let mut v = loaded;
            fused3_chain_zero_root_q(&mut v, &tz);
            for (i, value) in v.iter().enumerate() {
                vst1q_u64(
                    stage0.as_mut_ptr().add(i * num_ntts + lane).cast::<u64>(),
                    *value,
                );
            }
            let mut v = loaded;
            fused3_chain_q(&mut v, &tg);
            for (i, value) in v.iter().enumerate() {
                vst1q_u64(
                    stage1.as_mut_ptr().add(i * num_ntts + lane).cast::<u64>(),
                    *value,
                );
            }
        }

        for i in 0..8 {
            let s0 = stage0.as_ptr().add(i * num_ntts);
            let s1 = stage1.as_ptr().add(i * num_ntts);
            let d0 = dst0.add(off + i * step);
            let d1 = dst1.add(off + i * step);
            let mut lane = 0;
            while lane < num_ntts {
                let x = vld1q_u64(s0.add(lane).cast::<u64>());
                let y = vld1q_u64(s0.add(lane + 1).cast::<u64>());
                store_pair_nt(d0.add(lane), x, y);
                let x = vld1q_u64(s1.add(lane).cast::<u64>());
                let y = vld1q_u64(s1.add(lane + 1).cast::<u64>());
                store_pair_nt(d1.add(lane), x, y);
                lane += 2;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Row kernels of the interleaved deep pass, in q registers. Each lane is an
// independent butterfly chain; the twiddles (and their swapped halves for the
// schoolbook product) are hoisted out of the lane loop.
// ---------------------------------------------------------------------------

/// `t` as a q register plus its swapped halves.
#[inline(always)]
fn twiddle_q(
    t: F128,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    use crate::field::gf2_128::aarch64::{f128_to_q, swap_q};
    let q = f128_to_q(t);
    (q, swap_q(q))
}

/// One row pair of a layer: for every lane, `u' = u + v·t`, `v' = v + u'`.
///
/// # Safety
/// Requires the `aes` target feature; `top` and `bot` have equal lengths.
#[target_feature(enable = "aes")]
pub(super) unsafe fn butterfly_row_pair_neon(top: &mut [F128], bot: &mut [F128], twiddle: F128) {
    use core::arch::aarch64::veorq_u64;

    use crate::field::gf2_128::aarch64::{load_q, mul_sb_q, store_q};
    assert_eq!(top.len(), bot.len());
    // SAFETY: equal lengths checked above bound every access.
    unsafe {
        let (t, t_sw) = twiddle_q(twiddle);
        let (tp, bp) = (top.as_mut_ptr(), bot.as_mut_ptr());
        for lane in 0..top.len() {
            let v = load_q(bp.add(lane));
            let u = veorq_u64(load_q(tp.add(lane)), mul_sb_q(v, t, t_sw));
            store_q(tp.add(lane), u);
            store_q(bp.add(lane), veorq_u64(v, u));
        }
    }
}

/// Fused two-layer row group (same math as the portable kernel): layer L
/// pairs `(a, c)` and `(b, d)` at `t_outer`, then layer L+1 pairs `(a, b)` at
/// `t_inner_a` and `(c, d)` at `t_inner_b`.
///
/// # Safety
/// Requires the `aes` target feature; the four rows have equal lengths.
#[target_feature(enable = "aes")]
pub(super) unsafe fn butterfly_fused_2layer_neon(
    a: &mut [F128],
    b: &mut [F128],
    c: &mut [F128],
    d: &mut [F128],
    t_outer: F128,
    t_inner_a: F128,
    t_inner_b: F128,
) {
    use core::arch::aarch64::{uint64x2_t, veorq_u64};

    use crate::field::gf2_128::aarch64::{load_q, mul_sb_q, store_q};
    let n = a.len();
    assert!(b.len() == n && c.len() == n && d.len() == n);
    // SAFETY: equal lengths checked above bound every access.
    unsafe {
        let (to, to_sw) = twiddle_q(t_outer);
        let (ta, ta_sw) = twiddle_q(t_inner_a);
        let (tb, tb_sw) = twiddle_q(t_inner_b);
        let p = [a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), d.as_mut_ptr()];
        // `L` independent lanes per step, interleaved op by op: one lane's
        // two-level chain is longer than the out-of-order window hides.
        #[inline(always)]
        unsafe fn step<const L: usize>(
            p: &[*mut F128; 4],
            lane: usize,
            t: [(uint64x2_t, uint64x2_t); 3],
        ) {
            // SAFETY: forwarded aes feature and lane bounds.
            unsafe {
                let mut x: [[uint64x2_t; 4]; L] =
                    core::array::from_fn(|l| core::array::from_fn(|k| load_q(p[k].add(lane + l))));
                for v in x.iter_mut() {
                    v[0] = veorq_u64(v[0], mul_sb_q(v[2], t[0].0, t[0].1));
                    v[1] = veorq_u64(v[1], mul_sb_q(v[3], t[0].0, t[0].1));
                }
                for v in x.iter_mut() {
                    v[2] = veorq_u64(v[2], v[0]);
                    v[3] = veorq_u64(v[3], v[1]);
                    v[0] = veorq_u64(v[0], mul_sb_q(v[1], t[1].0, t[1].1));
                    v[2] = veorq_u64(v[2], mul_sb_q(v[3], t[2].0, t[2].1));
                }
                for (l, v) in x.iter_mut().enumerate() {
                    v[1] = veorq_u64(v[1], v[0]);
                    v[3] = veorq_u64(v[3], v[2]);
                    for k in 0..4 {
                        store_q(p[k].add(lane + l), v[k]);
                    }
                }
            }
        }
        let tw = [(to, to_sw), (ta, ta_sw), (tb, tb_sw)];
        let mut lane = 0;
        while lane + 2 <= n {
            step::<2>(&p, lane, tw);
            lane += 2;
        }
        if lane < n {
            step::<1>(&p, lane, tw);
        }
    }
}

/// Fused three-layer (8-point) row group (same math as the portable
/// kernel): layer L pairs `(k, k+4)` at `t0`, layer L+1 pairs `(k, k+2)`
/// within each half at `t1[half]`, layer L+2 pairs `(k, k+1)` within each
/// quarter at `t2[quarter]`. Each lane's eight values stay in q registers.
///
/// # Safety
/// Requires the `aes` target feature; the eight rows have equal lengths.
#[target_feature(enable = "aes")]
pub(super) unsafe fn butterfly_fused_3layer_neon(
    rows: [&mut [F128]; 8],
    t0: F128,
    t1: &[F128; 2],
    t2: &[F128; 4],
) {
    use core::arch::aarch64::{uint64x2_t, veorq_u64};

    use crate::field::gf2_128::aarch64::{load_q, mul_sb_q, store_q};
    let n = rows[0].len();
    assert!(rows.iter().all(|r| r.len() == n));
    #[inline(always)]
    unsafe fn bf(v: &mut [uint64x2_t; 8], u: usize, w: usize, t: (uint64x2_t, uint64x2_t)) {
        // SAFETY: forwarded aes feature.
        unsafe {
            let nu = veorq_u64(v[u], mul_sb_q(v[w], t.0, t.1));
            v[w] = veorq_u64(v[w], nu);
            v[u] = nu;
        }
    }
    let ptrs: [*mut F128; 8] = core::array::from_fn(|k| rows[k].as_ptr() as *mut F128);
    // SAFETY: equal row lengths checked above bound every access.
    unsafe {
        let a = twiddle_q(t0);
        let b = [twiddle_q(t1[0]), twiddle_q(t1[1])];
        let c = [twiddle_q(t2[0]), twiddle_q(t2[1]), twiddle_q(t2[2]), twiddle_q(t2[3])];
        // Two independent lanes per step, interleaved butterfly by
        // butterfly: one lane's three-level chain exceeds what the
        // out-of-order window overlaps.
        let mut lane = 0;
        while lane + 2 <= n {
            let mut v: [uint64x2_t; 8] = core::array::from_fn(|k| load_q(ptrs[k].add(lane)));
            let mut w: [uint64x2_t; 8] = core::array::from_fn(|k| load_q(ptrs[k].add(lane + 1)));
            for i in 0..4 {
                bf(&mut v, i, i + 4, a);
                bf(&mut w, i, i + 4, a);
            }
            for (u, x, t) in [(0, 2, b[0]), (1, 3, b[0]), (4, 6, b[1]), (5, 7, b[1])] {
                bf(&mut v, u, x, t);
                bf(&mut w, u, x, t);
            }
            for (u, x, t) in [(0, 1, c[0]), (2, 3, c[1]), (4, 5, c[2]), (6, 7, c[3])] {
                bf(&mut v, u, x, t);
                bf(&mut w, u, x, t);
            }
            for k in 0..8 {
                store_q(ptrs[k].add(lane), v[k]);
                store_q(ptrs[k].add(lane + 1), w[k]);
            }
            lane += 2;
        }
        if lane < n {
            let mut v: [uint64x2_t; 8] = core::array::from_fn(|k| load_q(ptrs[k].add(lane)));
            for i in 0..4 {
                bf(&mut v, i, i + 4, a);
            }
            for (u, x, t) in [(0, 2, b[0]), (1, 3, b[0]), (4, 6, b[1]), (5, 7, b[1])] {
                bf(&mut v, u, x, t);
            }
            for (u, x, t) in [(0, 1, c[0]), (2, 3, c[1]), (4, 5, c[2]), (6, 7, c[3])] {
                bf(&mut v, u, x, t);
            }
            for k in 0..8 {
                store_q(ptrs[k].add(lane), v[k]);
            }
        }
    }
}

#[cfg(test)]
mod row_kernel_tests {
    use super::{butterfly_fused_2layer_neon, butterfly_fused_3layer_neon, butterfly_row_pair_neon};
    use crate::{
        field::F128,
        ntt::additive_ntt_f128::kernels::portable::{
            butterfly_fused_2layer, butterfly_fused_3layer, butterfly_row_pair,
        },
        test_rng::Rng,
    };

    fn rows(rng: &mut Rng, n: usize) -> Vec<F128> {
        (0..n)
            .map(|i| match i % 9 {
                0 => F128::ZERO,
                1 => F128::new(u64::MAX, u64::MAX),
                2 => F128::new(0, 1 << 63),
                _ => rng.f128(),
            })
            .collect()
    }

    #[test]
    fn neon_row_kernels_match_portable() {
        let mut rng = Rng::new(0x4E7_7);
        let twiddles = [rng.f128(), F128::ZERO, F128::ONE, F128::new(0x1234_5678, 0), F128::new(u64::MAX, u64::MAX)];
        for n in [0usize, 1, 2, 3, 16, 61] {
            for &t in &twiddles {
                let (mut t0, mut b0) = (rows(&mut rng, n), rows(&mut rng, n));
                let (mut t1, mut b1) = (t0.clone(), b0.clone());
                butterfly_row_pair(&mut t0, &mut b0, t);
                // SAFETY: test builds gate this module on the aes feature.
                unsafe { butterfly_row_pair_neon(&mut t1, &mut b1, t) };
                assert_eq!((t0, b0), (t1, b1), "row pair n={n}");
            }
            for k in 0..twiddles.len() {
                let (to, ta, tb) = (twiddles[k], twiddles[(k + 1) % 5], twiddles[(k + 3) % 5]);
                let mut want: [Vec<F128>; 4] = core::array::from_fn(|_| rows(&mut rng, n));
                let mut got = want.clone();
                let [a, b, c, d] = &mut want;
                butterfly_fused_2layer(a, b, c, d, to, ta, tb);
                let [a, b, c, d] = &mut got;
                // SAFETY: test builds gate this module on the aes feature.
                unsafe { butterfly_fused_2layer_neon(a, b, c, d, to, ta, tb) };
                assert_eq!(want, got, "fused 2-layer n={n}");
            }
            for k in 0..twiddles.len() {
                let tw = |j: usize| twiddles[(k + j) % twiddles.len()];
                let (t0, t1, t2) = (tw(0), [tw(1), tw(2)], [tw(3), tw(4), tw(0), tw(2)]);
                let mut want: [Vec<F128>; 8] = core::array::from_fn(|_| rows(&mut rng, n));
                let mut got = want.clone();
                butterfly_fused_3layer(want.each_mut().map(|r| r.as_mut_slice()), t0, &t1, &t2);
                // SAFETY: test builds gate this module on the aes feature.
                unsafe { butterfly_fused_3layer_neon(got.each_mut().map(|r| r.as_mut_slice()), t0, &t1, &t2) };
                assert_eq!(want, got, "fused 3-layer n={n}");
            }
        }
    }

    /// Single-thread timing of the NEON row kernels against the portable
    /// ones on L1-resident rows. Timing only:
    /// `cargo test --release -p flock-core neon_ntt_row_bench -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn neon_ntt_row_bench() {
        use std::{hint::black_box, time::Instant};
        let mut rng = Rng::new(9);
        let n = 256;
        let reps = 1 << 16;
        let (to, ta, tb) = (rng.f128(), rng.f128(), rng.f128());
        let mut r: [Vec<F128>; 4] = core::array::from_fn(|_| rows(&mut rng, n));
        let mut time = |name: &str, f: &mut dyn FnMut(&mut [Vec<F128>; 4])| {
            f(&mut r);
            let t0 = Instant::now();
            for _ in 0..reps {
                f(&mut r);
                black_box(&mut r);
            }
            let ns = t0.elapsed().as_nanos() as f64 / (reps * n) as f64;
            println!("{name:<28} {ns:6.2} ns/lane");
        };
        time("row pair portable", &mut |r| {
            let [a, b, _, _] = r;
            butterfly_row_pair(a, b, to)
        });
        time("row pair neon", &mut |r| {
            let [a, b, _, _] = r;
            unsafe { butterfly_row_pair_neon(a, b, to) }
        });
        time("fused 2-layer portable", &mut |r| {
            let [a, b, c, d] = r;
            butterfly_fused_2layer(a, b, c, d, to, ta, tb)
        });
        time("fused 2-layer neon", &mut |r| {
            let [a, b, c, d] = r;
            unsafe { butterfly_fused_2layer_neon(a, b, c, d, to, ta, tb) }
        });
        let mut r8: [Vec<F128>; 8] = core::array::from_fn(|_| rows(&mut rng, n));
        let (t1, t2) = ([ta, tb], [tb, to, ta, tb]);
        for (name, neon) in [("fused 3-layer portable", false), ("fused 3-layer neon", true)] {
            let t0 = Instant::now();
            for _ in 0..reps {
                let rs = r8.each_mut().map(|r| r.as_mut_slice());
                if neon {
                    unsafe { butterfly_fused_3layer_neon(rs, to, &t1, &t2) }
                } else {
                    butterfly_fused_3layer(rs, to, &t1, &t2)
                }
                black_box(&mut r8);
            }
            let ns = t0.elapsed().as_nanos() as f64 / (reps * n) as f64;
            println!("{name:<28} {ns:6.2} ns/lane");
        }
    }
}
