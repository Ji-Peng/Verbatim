//! Grand-product permutation check via a **product-circuit GKR**.
//!
//! Proves that `f, g` over `B_μ` (`N = 2^μ`) are related by a permutation `σ`
//! through the grand-product identity
//!
//!   ∏_i (f_i + α·s_id(i) + β)  =  ∏_i (g_i + α·s_σ(i) + β)
//!
//! for random `α, β`, where `s_id` is the injective index tag and
//! `s_σ(i) = s_id(σ(i))`. (Plonk copy-constraints are the `f = g = w` case —
//! the relation the recursive-verifier wiring uses, `∏(w_i + α·i + β) =
//! ∏(w_i + α·σ(i) + β)`.) The two products are equal as polynomials in `α, β`
//! iff the multisets `{(f_i, s_id(i))} = {(g_i, s_σ(i))}` match.
//!
//! ## The GKR circuit (difference from the siblings)
//!
//! The retired `permutation` PIOP proved one grand product by committing the
//! product tree as a multilinear `v` and opening it. This module proves each grand
//! **product** with the classic product-tree GKR: a binary tree of plain
//! multiplication gates, with **no committed oracle and no field inversions**.
//! For an input vector `V_μ` of `2^μ` values,
//!
//!   V_k[i] = V_{k+1}[i] · V_{k+1}[i + 2^k]   (high-bit pairing),
//!
//! so `V_0` is the total product. Two such circuits are run — one for the LHS
//! vector `lhs_i = f_i + α·s_id(i) + β`, one for the RHS `rhs_i = g_i +
//! α·s_σ(i) + β` — and the verifier checks their roots are equal.
//!
//! ## Protocol
//!
//! Standard GKR, per product circuit. Reduce a claim `V_k(r_k)` (point `r_k ∈
//! F^k`) to a claim at layer `k+1`:
//!
//!   1. `V_k(r_k) = Σ_{x∈B_k} eq(r_k,x)·V_{k+1}(x,0)·V_{k+1}(x,1)` — a `k`-round
//!      eq-weighted **degree-2** sumcheck (Gruen eq-trick, Convention A: send
//!      bare core `(G(1), G(∞))`), reducing to a random `r' ∈ F^k`;
//!   2. the prover sends the two boundary values `V_{k+1}(r',0), V_{k+1}(r',1)`;
//!      the verifier checks the sumcheck's final value equals their product;
//!   3. sample `c_k`; collapse `(r',0),(r',1)` to `(r', c_k)` by linear
//!      interpolation — the next layer's point and claim `V_{k+1}(r', c_k)`.
//!
//! After `μ` layers the claim lands on `V_μ(ρ)` at `ρ ∈ F^μ`, checked against
//! the input value reconstructed from `f(ρ)` (resp. `g(ρ), s_σ(ρ)`) — affine in
//! the witness, so the verifier rebuilds it from the surfaced evals plus the
//! closed-form `s_id(ρ)` (resp. the verifier-known `s_σ(ρ)`).
//!
//! ## Scope & cost
//!
//! PIOP for the witness side, same contract as the retired `permutation`
//! PIOP: reduces
//! to MLE eval claims on the witness, returned in the claim type. **No PCS
//! commitment, no PCS opening, no inversions** — the proof is just the GKR
//! transcript (`O(μ²)` field elements) plus the witness evals, and the prover
//! is `O(N)` field multiplications.
//!
//! ## Which entry point
//!
//! Prefer [`prove_batched`] / [`verify_batched`]. It runs both circuits in
//! lockstep under one λ-combined sumcheck per layer instead of two independent
//! chains: half the rounds, half the round messages on the wire, and — the part
//! that matters downstream — a **single** reduction point `ρ`, so the witness
//! PCS opens `f, g, s_σ` at one point. [`prove`] keeps the two circuits
//! separate and lands `f` at `ρ_lhs` with `g, s_σ` at `ρ_rhs`. Measured at
//! μ=20 on an M4 Max: batched 7.6 ms vs 15.1 ms, proof 7.4 KiB vs 13.5 KiB.
//!
//! [`prove_batched`] additionally fuses each fold with the next round's message
//! (`fold_and_message`) and reconstructs `f(ρ)`/`g(ρ)` in closed form from the
//! final layer's collapse, so only `s_σ` — which has no closed form — costs an
//! `O(N)` MLE evaluation. [`prove`] does neither.
//!
//! (A sibling `logup_gkr` — a fractional **sum** GKR with an `a/b ⊕ c/d` gate —
//! exists on the `recursive-verifier` branch of `flock-dev`, not ported here.)

use std::{
    array::from_fn,
    env::var,
    mem::{replace, swap, take},
    sync::OnceLock,
    time::{Duration, Instant},
};

use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
    IntoParallelRefMutIterator, ParallelIterator, ParallelSliceMut,
};
use flock_field::f128_slice::{fold_pairs, mul_elementwise};
use serde::{Deserialize, Serialize};

use crate::{
    challenger::{Challenger, grinding_target_for_degree, pow_target_for_bits},
    field::{F128, F256Unreduced},
    fold_min_len,
    scratch::{give_f128, give_f128_prefixes, take_f128},
    sumcheck_round_min_len,
    zerocheck::univariate_skip::{SplitEqGhash, build_eq},
    zk::{
        ClearChecks, ClearInbox, ClearProducts, ConstraintSink, MsgInbox, MsgValue, PadStream,
        ProductSink, ZkError,
    },
};

// ---------------------------------------------------------------------------
// Proof / claim / error types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProductGkrError {
    /// `∏ lhs ≠ ∏ rhs`: the two grand products differ, so the witnesses are
    /// not a valid permuted pair.
    ProductMismatch,
    /// The two grand products agree but are zero. One zero leaf zeroes its
    /// product whatever the other leaves hold, so `0 = 0` says nothing about
    /// the multisets. A masked dead leaf is `w + 1` ([`LiveMask`]), which a
    /// committed dead word of `1` zeroes on both sides at once; a bus's dead
    /// leaf is `1 + Σ_k γ_k·w_k`. An honest product is zero only when a
    /// fingerprint vanishes at the sampled challenges, an event the
    /// Schwartz–Zippel bound already counts.
    ZeroProduct,
    /// A per-layer sumcheck's final value disagreed with the product of the
    /// claimed boundary values.
    LayerCheckFailed,
    /// A final layer claim disagreed with the witness-derived input value.
    InputMismatch,
    /// The proof is not shaped for this `μ`: wrong number of layers, or a layer
    /// carrying the wrong number of sumcheck rounds. Returned rather than
    /// panicked so an untrusted proof cannot take the verifier down.
    MalformedProof,
    /// A Fiat--Shamir grinding witness was missing, superfluous, or did not
    /// satisfy the configured leading-zero predicate.
    InvalidGrinding,
    /// Zero-knowledge mode: a pad chain ran out, or a product could not be
    /// linearized.
    Pad(ZkError),
}

/// Routes a failed equality test to the error the clear verifier returns
/// for it; any other zero-knowledge error stays a [`ProductGkrError::Pad`].
fn check_eq<V: MsgValue, S: ConstraintSink<V>>(
    checks: &mut S,
    lhs: &V,
    rhs: &V,
    label: &'static str,
    err: ProductGkrError,
) -> Result<(), ProductGkrError> {
    checks.assert_eq(lhs, rhs, label).map_err(|e| match e {
        ZkError::CheckFailed(_) => err,
        other => ProductGkrError::Pad(other),
    })
}

/// Number of pads a [`prove_leaves_zk`] transcript over `2^mu` leaves per
/// side consumes: per layer `k`, its `2k` round elements and its four
/// boundary values (`Σ_k (2k + 4) = μ² + 3μ`). The roots are sent in the
/// clear.
pub const fn leaves_pad_count(mu: usize) -> usize {
    mu * mu + 3 * mu
}

/// Number of pads a [`prove_batched_zk`] transcript consumes:
/// [`leaves_pad_count`] plus `f_eval` and `g_eval` (`s_sigma_eval` is a
/// public value).
pub const fn batched_pad_count(mu: usize) -> usize {
    leaves_pad_count(mu) + 2
}

/// Products of two padded messages in a zero-knowledge transcript over `mu`
/// layers: `vl0·vl1` and `vr0·vr1` per layer, in this order.
pub const fn layer_product_count(mu: usize) -> usize {
    2 * mu
}

/// Position of layer `k`'s `vl0` among the transcript's pads (`vl1`, `vr0`,
/// `vr1` follow it): the layers before it take `k² + 3k` pads and its own
/// rounds `2k`.
pub const fn layer_value_pad(k: usize) -> usize {
    k * k + 5 * k
}

/// Labels of the two products of a layer, as the zero-knowledge verifier
/// passes them to its product sink.
pub const LAYER_PRODUCT_LABELS: [&str; 2] = ["product layer lhs gate", "product layer rhs gate"];

/// Pads consumed at the start of a dual-fingerprint reduction to blind both
/// root pairs and prove both roots nonzero (`h_root0, h_root1, h_inv0, h_inv1`).
pub const DUAL_ROOT_PADS: usize = 4;

/// Products of two padded values formed for the two root-nonzero checks
/// (`(top_lhs + h_root0)·h_inv0 = top_inv` and `(top_lhs2 + h_root1)·h_inv1 = top_inv2`).
pub const DUAL_ROOT_PRODUCTS: usize = 2;

/// Labels of the two root-nonzero products in a dual-fingerprint reduction.
pub const DUAL_ROOT_PRODUCT_LABELS: [&str; 2] = [
    "product top root nonzero",
    "product top root 2 nonzero",
];

/// Number of pads a dual-fingerprint [`prove_leaves_dual_zk`] transcript over
/// `2^mu` leaves per side consumes: [`DUAL_ROOT_PADS`] root/inverse pads, plus
/// per layer `k`, its `2k` shared round elements and its eight boundary values
/// (`4 + Σ_k (2k + 8) = 4 + μ² + 7μ`).
pub const fn dual_leaves_pad_count(mu: usize) -> usize {
    DUAL_ROOT_PADS + mu * mu + 7 * mu
}

/// Number of pads a dual-fingerprint [`prove_batched_dual_zk`] transcript
/// consumes: [`dual_leaves_pad_count`] plus the shared `f_eval` and `g_eval`.
pub const fn dual_batched_pad_count(mu: usize) -> usize {
    dual_leaves_pad_count(mu) + 2
}

/// Products of two padded messages in a dual-fingerprint zero-knowledge
/// transcript over `mu` layers: two root-nonzero products plus four boundary
/// products per layer.
pub const fn dual_layer_product_count(mu: usize) -> usize {
    DUAL_ROOT_PRODUCTS + 4 * mu
}

/// Position of layer `k`'s `vl0` among the pads of a dual-fingerprint
/// transcript (`vl1, vr0, vr1, vl0_2, vl1_2, vr0_2, vr1_2` follow it):
/// [`DUAL_ROOT_PADS`] root pads, the layers before `k` (`k² + 7k`), and its
/// own rounds (`2k`).
pub const fn dual_layer_value_pad(k: usize) -> usize {
    DUAL_ROOT_PADS + k * k + 9 * k
}

/// Labels of the four boundary products of a dual-fingerprint layer, in the
/// order the zero-knowledge verifier passes them to its product sink.
pub const DUAL_LAYER_PRODUCT_LABELS: [&str; 4] = [
    "product layer lhs gate",
    "product layer rhs gate",
    "product layer lhs2 gate",
    "product layer rhs2 gate",
];

/// Where the prover's messages go: in the clear, or one-time padded with
/// the next pads of a stream (zero-knowledge mode), in which case the
/// unpadded values are recorded in pad order.
pub(crate) struct Outbox<'s, 'a> {
    pads: Option<&'s mut PadStream<'a>>,
    unmasked: Vec<F128>,
}

impl<'s, 'a> Outbox<'s, 'a> {
    pub(crate) fn clear() -> Self {
        Self {
            pads: None,
            unmasked: Vec::new(),
        }
    }

    pub(crate) fn padded(pads: &'s mut PadStream<'a>) -> Self {
        Self {
            pads: Some(pads),
            unmasked: Vec::new(),
        }
    }

    pub(crate) fn is_clear(&self) -> bool {
        self.pads.is_none()
    }

    /// The value to store and absorb for message `m`. Panics if the stream
    /// is exhausted: every zero-knowledge entry checks its capacity first.
    #[inline]
    pub(crate) fn send(&mut self, m: F128) -> F128 {
        match self.pads.as_mut() {
            None => m,
            Some(stream) => {
                self.unmasked.push(m);
                stream
                    .pad(m)
                    .expect("the pad stream holds the transcript's pads")
            }
        }
    }

    /// [`Self::send`] for the free-region offset of the pad as well
    /// (`None` in the clear).
    #[inline]
    pub(crate) fn send_indexed(&mut self, m: F128) -> (F128, Option<crate::zk::PadIndex>) {
        match self.pads.as_mut() {
            None => (m, None),
            Some(stream) => {
                self.unmasked.push(m);
                let (i, h) = stream
                    .next_pad()
                    .expect("the pad stream holds the transcript's pads");
                (m + h, Some(i))
            }
        }
    }

    pub(crate) fn remaining(&self) -> Option<usize> {
        self.pads.as_ref().map(|s| s.cursor().remaining())
    }

    pub(crate) fn into_unmasked(self) -> Vec<F128> {
        self.unmasked
    }
}

/// Fails with [`ZkError::TapeExhausted`] unless `out` (when padded) holds
/// `need` more pads.
pub(crate) fn ensure_pads(out: &Outbox<'_, '_>, need: usize) -> Result<(), ZkError> {
    match (&out.pads, out.remaining()) {
        (Some(s), Some(left)) if left < need => Err(ZkError::TapeExhausted {
            chain: s.cursor().chain(),
            capacity: s.cursor().consumed() + left,
        }),
        _ => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// Field / polynomial helpers (shared shape with the sibling GKR module)
// ---------------------------------------------------------------------------

/// Basis for the identity tag `s_id`: `basis[i]` is the field element with bit
/// `i` set (requires `μ ≤ 128`).
/// `pub`: the recursion circuit's GKR replay computes `s_id(ρ)` from the same
/// closed form the verifier uses, so the two cannot drift.
pub fn s_id_basis(mu: usize) -> Vec<F128> {
    assert!(mu <= 128, "s_id needs μ ≤ 128 distinct bit positions");
    (0..mu)
        .map(|i| {
            if i < 64 {
                F128::new(1u64 << i, 0)
            } else {
                F128::new(0, 1u64 << (i - 64))
            }
        })
        .collect()
}

/// `s_id` on the hypercube: the field element whose bit pattern equals `idx`.
#[cfg(test)]
fn s_id_value(idx: usize, basis: &[F128]) -> F128 {
    let mut acc = F128::ZERO;
    for (i, b) in basis.iter().enumerate() {
        if (idx >> i) & 1 == 1 {
            acc += *b;
        }
    }
    acc
}

/// Closed-form MLE of `s_id` at `ρ`: `Σ_i basis_i · ρ_i`.
/// `pub`: see [`s_id_basis`].
pub fn s_id_eval(basis: &[F128], rho: &[F128]) -> F128 {
    let mut acc = F128::ZERO;
    for (b, r) in basis.iter().zip(rho) {
        acc += *b * *r;
    }
    acc
}

/// The whole `s_id` table over `B_μ`, built by doubling in `O(N)`.
fn build_s_id_vec(mu: usize, basis: &[F128]) -> Vec<F128> {
    let n = 1usize << mu;
    let mut v = vec![F128::ZERO; n];
    for (k, &bk) in basis.iter().enumerate() {
        let half = 1usize << k;
        let (lo, hi) = v.split_at_mut(half);
        if half >= (1 << 12) {
            hi[..half]
                .par_iter_mut()
                .zip(lo.par_iter())
                .for_each(|(dst, src)| *dst = *src + bk);
        } else {
            for (dst, src) in hi.iter_mut().zip(lo.iter()) {
                *dst = *src + bk;
            }
        }
    }
    v
}

/// Threshold for the embarrassingly-parallel gate loop. Overridable via
/// `FLOCK_GKR_GATE` for tuning.
///
/// At μ=20 this keeps the four widest layers — ~94% of the gate work — on the
/// pool while the geometrically shrinking tail runs serial instead of paying a
/// rayon dispatch per layer. Measured best-of-3 on an M4 Max: 0.86 ms here
/// against 1.22 ms at the previous `1<<12`.
const PAR_THRESHOLD_DEFAULT: usize = 1 << 16;

fn par_threshold() -> usize {
    static GATE: OnceLock<usize> = OnceLock::new();
    *GATE.get_or_init(|| {
        var("FLOCK_GKR_GATE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(PAR_THRESHOLD_DEFAULT)
    })
}

/// Phase tracing, enabled by `GKR_TRACE=1`. Read once.
fn trace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| var("GKR_TRACE").is_ok())
}

/// Print `label` with the elapsed time since `t`, then reset `t`. No-op unless
/// [`trace_on`].
fn tp(t: &mut Instant, label: &str) {
    if trace_on() {
        eprintln!(
            "  [prod-gkr] {label:<16} {:8.3} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
        *t = Instant::now();
    }
}

/// Bind the low variable at `ρ`: `u[x] ← u[2x]·(1+ρ) + u[2x+1]·ρ`, halving `u`.
fn fold_in_place(u: &mut Vec<F128>, rho: F128) {
    let half = u.len() / 2;
    let one_minus = F128::ONE + rho;
    match fold_min_len(half) {
        Some(min_len) => {
            let mut out = take_f128(half);
            out.par_iter_mut()
                .enumerate()
                .with_min_len(min_len)
                .for_each(|(x, o)| {
                    *o = u[2 * x] * one_minus + u[2 * x + 1] * rho;
                });
            let old = replace(u, out);
            give_f128(old);
        }
        None => {
            for x in 0..half {
                u[x] = u[2 * x] * one_minus + u[2 * x + 1] * rho;
            }
            u.truncate(half);
        }
    }
}

/// Bind the low variable of a **borrowed** slice at `ρ`, returning the folded
/// half — the fold *is* the copy (no separate clone of a layer half).
fn fold_borrowed(src: &[F128], rho: F128) -> Vec<F128> {
    let half = src.len() / 2;
    let one_minus = F128::ONE + rho;
    // Pooled: every slot is written below, so the recycled buffer's stale
    // contents are irrelevant (same contract as `alloc_uninit_f128_vec`).
    // Callers hand these back via `scratch::give_f128` once a layer is done.
    // This is resource hygiene, not a speed win — measured neutral at μ=20,
    // since the fold is bound by memory traffic rather than by the allocator.
    let mut out = take_f128(half);
    match fold_min_len(half) {
        Some(min_len) => {
            out.par_iter_mut()
                .enumerate()
                .with_min_len(min_len)
                .for_each(|(x, o)| {
                    *o = src[2 * x] * one_minus + src[2 * x + 1] * rho;
                });
        }
        None => {
            for (x, o) in out.iter_mut().enumerate() {
                *o = src[2 * x] * one_minus + src[2 * x + 1] * rho;
            }
        }
    }
    out
}

/// Bind the low variable of `src` at `ρ`, writing the folded half into
/// `dst[..src.len()/2]` — a caller-owned destination instead of a fresh
/// allocation.
///
/// [`prove_batched`] hoists its eight working buffers out of the layer loop and
/// ping-pongs them, replacing a per-round `take_f128`/`give_f128` pair. That
/// gives the buffers an explicit lifecycle and one allocation per prove, but it
/// is **not** what made the fold phase scale: measured on its own it was within
/// noise. The fold's poor thread scaling (1.06× on ten cores) turned out to be
/// the sub-gate fan-out rule, not page faults — see [`crate::fold_sqrt_rule`].
fn fold_into(src: &[F128], rho: F128, dst: &mut [F128]) {
    let half = src.len() / 2;
    let one_minus = F128::ONE + rho;
    let out = &mut dst[..half];
    match fold_min_len(half) {
        Some(min_len) => {
            out.par_iter_mut()
                .enumerate()
                .with_min_len(min_len)
                .for_each(|(x, o)| {
                    *o = src[2 * x] * one_minus + src[2 * x + 1] * rho;
                });
        }
        None => {
            for (x, o) in out.iter_mut().enumerate() {
                *o = src[2 * x] * one_minus + src[2 * x + 1] * rho;
            }
        }
    }
}

/// Fold four half-slices at `ρ` into `dst`, **and in the same pass** compute the
/// *next* round's λ-combined message over the values just folded.
///
/// Unfused, each round reads all four vectors twice: once for its message, once
/// to fold them. A layer's eq tables all derive from the *previous* layer's
/// `r_pt`, so round `i+1`'s eq is known before round `i` folds — which lets the
/// fold emit it. Each hi-block folds its outputs and then immediately reads them
/// back while they are still in cache, so the second traversal never returns to
/// memory.
///
/// `eq_next` is `None` on a layer's last round (nothing follows), where this
/// degenerates to a plain fold. Returns the next round's `(G(1), G(∞))`.
///
/// Blocking differs from [`batched_round_message`], but `F128` addition is XOR —
/// exactly associative and commutative — and multiplication distributes over it,
/// so `eh·Σ(el·v)` regroups freely. The transcript is unchanged.
fn fold_and_message(
    src: [&[F128]; 4],
    rho: F128,
    dst: [&mut [F128]; 4],
    lambda: F128,
    eq_next: Option<&SplitEqGhash>,
) -> Option<(F128, F128)> {
    let half = src[0].len() / 2;
    let one_minus = F128::ONE + rho;
    let [s0, s1, s2, s3] = src;
    let [d0, d1, d2, d3] = dst;

    let Some(eq) = eq_next else {
        for (s, d) in [s0, s1, s2, s3].into_iter().zip([d0, d1, d2, d3]) {
            fold_into(s, rho, d);
        }
        return None;
    };

    let lo = &eq.lo;
    let hi = &eq.hi;
    let block = lo.len();
    let n_blocks = hi.len();
    debug_assert_eq!(block * n_blocks, half / 2);
    // One hi-block owns `block` pairs of folded values, i.e. `2·block` outputs.
    let chunk = 2 * block;

    let body = |x_hi: usize, c: [&mut [F128]; 4]| -> (F128, F128) {
        let base = x_hi * chunk;
        let [c0, c1, c2, c3] = c;
        for t in 0..c0.len() {
            let x = base + t;
            let (a, b) = (2 * x, 2 * x + 1);
            c0[t] = s0[a] * one_minus + s0[b] * rho;
            c1[t] = s1[a] * one_minus + s1[b] * rho;
            c2[t] = s2[a] * one_minus + s2[b] * rho;
            c3[t] = s3[a] * one_minus + s3[b] * rho;
        }
        // Next round's message over this block's freshly folded values.
        let (mut acc1, mut acc_inf) = (F128::ZERO, F128::ZERO);
        for x_lo in 0..block {
            let (i0, i1) = (2 * x_lo, 2 * x_lo + 1);
            let v_one = c0[i1] * c1[i1] + lambda * (c2[i1] * c3[i1]);
            let v_inf = (c0[i0] + c0[i1]) * (c1[i0] + c1[i1])
                + lambda * ((c2[i0] + c2[i1]) * (c3[i0] + c3[i1]));
            let el = lo[x_lo];
            acc1 += el * v_one;
            acc_inf += el * v_inf;
        }
        let eh = hi[x_hi];
        (eh * acc1, eh * acc_inf)
    };

    let msg = match sumcheck_round_min_len(block * n_blocks, n_blocks) {
        Some(min_len) => d0[..half]
            .par_chunks_mut(chunk)
            .zip(d1[..half].par_chunks_mut(chunk))
            .zip(d2[..half].par_chunks_mut(chunk))
            .zip(d3[..half].par_chunks_mut(chunk))
            .with_min_len(min_len)
            .enumerate()
            .map(|(x_hi, (((c0, c1), c2), c3))| body(x_hi, [c0, c1, c2, c3]))
            .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d)),
        None => {
            let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
            for (x_hi, (((c0, c1), c2), c3)) in d0[..half]
                .chunks_mut(chunk)
                .zip(d1[..half].chunks_mut(chunk))
                .zip(d2[..half].chunks_mut(chunk))
                .zip(d3[..half].chunks_mut(chunk))
                .enumerate()
            {
                let (o, i) = body(x_hi, [c0, c1, c2, c3]);
                g_one += o;
                g_inf += i;
            }
            (g_one, g_inf)
        }
    };
    Some(msg)
}

/// Direct MLE evaluation of `table` (length `2^k`) at `point` (length `k`),
/// binding the low variable first.
fn mle_eval(table: &[F128], point: &[F128]) -> F128 {
    let Some((&first, rest)) = point.split_first() else {
        return table[0];
    };
    let mut t = fold_borrowed(table, first);
    for &r in rest {
        fold_in_place(&mut t, r);
    }
    t[0]
}

// ---------------------------------------------------------------------------
// The live mask: identity-padded dead cells (the SP1-style 0/1 padding)
// ---------------------------------------------------------------------------

/// The live-row structure of the batched product's leaf space: `counts[ι]`
/// live rows in slot ι's aligned `2^ν`-row subtree (the cell space's row-low
/// layout: leaf `x` lives in slot `x >> ν`, row `x & (2^ν − 1)`).
///
/// With a mask, a DEAD leaf becomes the multiplicative identity —
/// `leaf = live·(w + α·s + β) + (1 − live)` — so the grand product ranges
/// over the live fingerprint multiset only and the prover may skip dead
/// regions outright (each slot subtree is a live prefix over an all-ones
/// tail). σ must fix every dead cell (checked in debug). Soundness is the
/// same permutation argument restricted to the live set; the mask is
/// statement-derived (the declared counts), so no prover freedom enters.
///
/// The input checks stay CLOSED FORM because `w` is already zero on dead
/// cells and the selector multiplies only structural terms (char 2,
/// `−1 = +1`):
///
///   leaf = w + α·(live ⊙ s_id) + (β + 1)·live + 1
///   v̂(ρ) = ŵ(ρ) + α·M̂(ρ) + (β + 1)·livê(ρ) + 1
///
/// with `livê` ([`Self::live_eval`]) and `M̂` ([`Self::masked_id_eval`])
/// evaluated by O(#slots·ν) / O(#slots·ν²) prefix eq-sums over the aligned
/// live prefixes. On the σ side the deferred table becomes `live ⊙ s_σ`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveMask {
    pub nu: usize,
    /// Live rows per slot, `counts.len() = 2^(μ − ν)`.
    pub counts: Vec<usize>,
}

impl LiveMask {
    pub fn is_live(&self, x: usize) -> bool {
        (x & ((1usize << self.nu) - 1)) < self.counts[x >> self.nu]
    }

    /// `Σ_{i<n} eq(p, i)` over `|p|` LSB-first coordinates — the
    /// count-binding prefix sum, O(|p|). The prefix `[0, n)` decomposes
    /// into one aligned subcube per set bit of `n`; partition of unity
    /// makes each subcube's low part contribute exactly 1.
    pub fn eq_prefix_sum(p: &[F128], n: usize) -> F128 {
        if n >= 1usize << p.len() {
            return F128::ONE;
        }
        let mut acc = F128::ZERO;
        let mut run = F128::ONE;
        for j in (0..p.len()).rev() {
            if (n >> j) & 1 == 1 {
                acc += run * (F128::ONE + p[j]);
                run *= p[j];
            } else {
                run *= F128::ONE + p[j];
            }
        }
        acc
    }

    /// `Σ_{i<n} eq(p, i)·(Σ_j basis_j·i_j)` — the prefix eq-sum weighted by
    /// the identity tag's ROW part. Per subcube `C_t` of the prefix
    /// decomposition: bits above `t` are `n`'s (fixed), bit `t` is 0, bits
    /// below are free (contributing `p_j` each by partition of unity).
    fn eq_prefix_id_sum(p: &[F128], n: usize, basis: &[F128]) -> F128 {
        let nv = p.len();
        if n >= 1usize << nv {
            return basis
                .iter()
                .zip(p)
                .fold(F128::ZERO, |acc, (b, x)| acc + *b * *x);
        }
        let mut acc = F128::ZERO;
        let mut run = F128::ONE;
        for t in (0..nv).rev() {
            if (n >> t) & 1 == 1 {
                let cube = run * (F128::ONE + p[t]);
                let mut idsum = F128::ZERO;
                for (j, b) in basis.iter().enumerate().take(nv) {
                    if j > t {
                        if (n >> j) & 1 == 1 {
                            idsum += *b;
                        }
                    } else if j < t {
                        idsum += *b * p[j];
                    }
                }
                acc += cube * idsum;
                run *= p[t];
            } else {
                run *= F128::ONE + p[t];
            }
        }
        acc
    }

    /// `livê(ρ)` — the MLE of the live indicator at `ρ` (`|ρ| = μ`).
    pub fn live_eval(&self, rho: &[F128]) -> F128 {
        let (lo, hi) = rho.split_at(self.nu);
        let eq_hi = build_eq(hi);
        self.counts
            .iter()
            .zip(&eq_hi)
            .fold(F128::ZERO, |acc, (&n, &e)| {
                acc + e * Self::eq_prefix_sum(lo, n)
            })
    }

    /// `M̂(ρ)` — the MLE of `live ⊙ s_id` at `ρ`.
    pub fn masked_id_eval(&self, basis: &[F128], rho: &[F128]) -> F128 {
        let (lo, hi) = rho.split_at(self.nu);
        let eq_hi = build_eq(hi);
        let hi_basis = &basis[self.nu..];
        self.counts
            .iter()
            .enumerate()
            .zip(&eq_hi)
            .map(|((iota, &n), &e)| {
                let mut tag_hi = F128::ZERO;
                for (j, b) in hi_basis.iter().enumerate() {
                    if (iota >> j) & 1 == 1 {
                        tag_hi += *b;
                    }
                }
                e * (tag_hi * Self::eq_prefix_sum(lo, n)
                    + Self::eq_prefix_id_sum(lo, n, &basis[..self.nu]))
            })
            .fold(F128::ZERO, |acc, v| acc + v)
    }
}

// ---------------------------------------------------------------------------
// The grouped (live-prefix) layer pipeline — the live mask's phase 2b.
// ---------------------------------------------------------------------------
//
// Under a mask, every leaf beyond a slot's live prefix is EXACTLY 1, and
// constant-1 regions are invariant under both the product-layer build
// (1·1 = 1) and the sumcheck fold (1·(1+ρ) + 1·ρ = 1). So a layer is stored
// as per-group live prefixes over an implicit all-ones tail, and every pass
// touches live-proportional data: the layer build multiplies prefixes
// (merged length = max of the pair), folds halve prefixes, and round
// messages add a closed-form tail term — all-dead pairs contribute
// `(1 + λ)` to `G(1)` (and 0 to `G(∞)`, since `1 + 1 = 0` in char 2),
// weighted by the eq-mass of the tail range (prefix-sum arrays over the
// split eq tables). This is SP1's `padding_adjustment`, adapted to
// per-group tails. Values are IDENTICAL to the dense pipeline (XOR
// addition is exact), pinned by `grouped_matches_dense_masked`.

/// A layer in grouped form: group `g`'s live prefix is `buf[g·rows ..
/// g·rows + lens[g]]`; entries beyond a prefix are 1 and are never written
/// or read. When `rows == 1`, a group IS one entry and `lens[g] ∈ {0, 1}`
/// encodes ones-vs-real.
const GV_POOL_MIN: usize = 2048;

#[inline]
fn take_gvec_buf(n: usize) -> Vec<F128> {
    if n >= GV_POOL_MIN {
        take_f128(n)
    } else {
        vec![F128::ZERO; n]
    }
}

/// Allocate a grouped `F128` buffer of `lens.len() * rows` elements from the
/// scratch pool, preserving 2 MiB transparent huge pages on hot GKR and
/// sum-check buffers (empty groups are never touched and fault no pages).
#[inline]
pub(crate) fn take_gvec_buf_for_lens(rows: usize, lens: &[usize]) -> Vec<F128> {
    take_gvec_buf(lens.len() * rows)
}

#[inline]
fn give_gvec_buf(mut buf: Vec<F128>, rows: usize, lens: &[usize]) {
    if buf.capacity() < GV_POOL_MIN {
        if crate::scratch::deferring_zk_wipes() {
            crate::scratch::defer_wipe_f128(buf);
        } else if crate::scratch::wiping_give_backs() {
            crate::zk::wipe::wipe_vec(&mut buf);
        }
    } else {
        give_f128_prefixes(buf, rows, lens);
    }
}

#[inline]
fn give_scratch_buf(mut buf: Vec<F128>) {
    if buf.capacity() < GV_POOL_MIN {
        if crate::scratch::deferring_zk_wipes() {
            crate::scratch::defer_wipe_f128(buf);
        } else if crate::scratch::wiping_give_backs() {
            crate::zk::wipe::wipe_vec(&mut buf);
        }
    } else {
        give_f128(buf);
    }
}

/// [`give_scratch_buf`] for a buffer whose words past `written` were not
/// written since it was taken: under a [`crate::scratch::ZkScratchGuard`]
/// only the prefix is wiped (see [`crate::scratch::give_f128_prefixes`]).
#[inline]
fn give_scratch_buf_written(buf: Vec<F128>, written: usize) {
    if buf.capacity() < GV_POOL_MIN {
        give_scratch_buf(buf);
    } else {
        let w = written.min(buf.len());
        crate::scratch::give_f128_prefixes(buf, w, &[w]);
    }
}

struct GVec {
    buf: Vec<F128>,
    lens: Vec<usize>,
    rows: usize,
}

impl GVec {
    /// Return the buffer to the scratch pool (or wipe and drop tiny upper-layer
    /// buffers so they never evict large multi-hundred-MB buffers from `POOL`).
    fn give(self) {
        give_gvec_buf(self.buf, self.rows, &self.lens);
    }

    #[inline]
    fn val(&self, x: usize) -> F128 {
        let (g, r) = (x / self.rows, x % self.rows);
        if r < self.lens[g] {
            self.buf[x]
        } else {
            F128::ONE
        }
    }

    fn view(&self) -> GView<'_> {
        GView {
            buf: &self.buf[..self.lens.len() * self.rows],
            lens: self.lens.clone(),
            rows: self.rows,
        }
    }

    /// The top-bit split into two halves (the batched sumcheck's `V(·,0)`,
    /// `V(·,1)`): multi-group layers split on the top GROUP bit; a
    /// single-group layer splits its rows.
    fn split(&self) -> (GView<'_>, GView<'_>) {
        let n = self.lens.len() * self.rows;
        let h = n / 2;
        if self.lens.len() >= 2 {
            let gh = self.lens.len() / 2;
            (
                GView {
                    buf: &self.buf[..h],
                    lens: self.lens[..gh].to_vec(),
                    rows: self.rows,
                },
                GView {
                    buf: &self.buf[h..],
                    lens: self.lens[gh..].to_vec(),
                    rows: self.rows,
                },
            )
        } else {
            let len = self.lens[0];
            (
                GView {
                    buf: &self.buf[..h],
                    lens: vec![len.min(h)],
                    rows: h,
                },
                GView {
                    buf: &self.buf[h..],
                    lens: vec![len.saturating_sub(h).min(h)],
                    rows: h,
                },
            )
        }
    }
}

/// A borrowed grouped slice (a split half, or a folded working vector seen
/// through its owner).
struct GView<'a> {
    buf: &'a [F128],
    lens: Vec<usize>,
    rows: usize,
}

impl GView<'_> {
    #[inline]
    fn val(&self, x: usize) -> F128 {
        let (g, r) = (x / self.rows, x % self.rows);
        if r < self.lens[g] {
            self.buf[x]
        } else {
            F128::ONE
        }
    }
}

/// Build the product layer below a grouped layer (high-bit pairing).
/// Slice-based: the branch-free bulk runs to the shorter prefix, the
/// remainder multiplies by implicit 1s (a copy).
fn gv_build_prev(v: &GVec) -> GVec {
    if v.lens.len() >= 2 {
        // Merge group g with group g + G/2, row-wise.
        let gh = v.lens.len() / 2;
        let rows = v.rows;
        let lens: Vec<usize> = (0..gh).map(|g| v.lens[g].max(v.lens[g + gh])).collect();
        let mut buf = take_gvec_buf_for_lens(rows, &lens);
        let work: usize = lens.iter().sum();
        let body = |g: usize, out: &mut [F128]| {
            let (la, lb) = (v.lens[g], v.lens[g + gh]);
            let (lo, hi) = (la.min(lb), la.max(lb));
            let a = &v.buf[g * rows..g * rows + la];
            let b = &v.buf[(g + gh) * rows..(g + gh) * rows + lb];
            for i in 0..lo {
                out[i] = a[i] * b[i];
            }
            let longer = if la >= lb { a } else { b };
            out[lo..hi].copy_from_slice(&longer[lo..hi]);
        };
        if work >= par_threshold() {
            // WITHIN-group chunking too — the group axis collapses to one a
            // few layers up, and the widest merges must not run one-core.
            const CH: usize = 1 << 14;
            buf[..gh * rows]
                .par_chunks_mut(rows)
                .enumerate()
                .for_each(|(g, out)| {
                    let (la, lb) = (v.lens[g], v.lens[g + gh]);
                    let (lo, hi) = (la.min(lb), la.max(lb));
                    let a = &v.buf[g * rows..g * rows + la];
                    let b = &v.buf[(g + gh) * rows..(g + gh) * rows + lb];
                    out[..lo]
                        .par_chunks_mut(CH)
                        .enumerate()
                        .for_each(|(ci, oc)| {
                            let base = ci * CH;
                            mul_elementwise(&a[base..base + oc.len()], &b[base..base + oc.len()], oc);
                        });
                    let longer = if la >= lb { a } else { b };
                    out[lo..hi].copy_from_slice(&longer[lo..hi]);
                });
        } else {
            for (g, out) in buf[..gh * rows].chunks_mut(rows).enumerate() {
                body(g, out);
            }
        }
        GVec { buf, lens, rows }
    } else {
        // Single group: pair row i with row i + h. The product prefix
        // parallelizes above the gate — this arm carries the whole build
        // once the groups have merged.
        let h = v.rows / 2;
        let len = v.lens[0];
        let lp = len.min(h);
        let over = len.saturating_sub(h); // rows with BOTH factors real
        let mut buf = take_gvec_buf_for_lens(h, &[lp]);
        let (head, src) = (&mut buf[..over], &v.buf);
        if over >= par_threshold() {
            const CH: usize = 1 << 14;
            head.par_chunks_mut(CH).enumerate().for_each(|(ci, oc)| {
                let base = ci * CH;
                let n = oc.len();
                mul_elementwise(&src[base..base + n], &src[base + h..base + h + n], oc);
            });
        } else {
            for (i, o) in head.iter_mut().enumerate() {
                *o = src[i] * src[i + h];
            }
        }
        buf[over..lp].copy_from_slice(&v.buf[over..lp]);
        GVec {
            buf,
            lens: vec![lp],
            rows: h,
        }
    }
}

/// Fold the low variable of a grouped view at `rho`. Row folds halve the
/// per-group prefixes (the odd boundary pair mixes in a 1); once
/// `rows == 1`, folds pair adjacent GROUPS (both-ones pairs stay 1
/// without a write).
/// Fold all FOUR grouped views at `rho` in one dispatch. Fold-only — each
/// (vector, group) task walks its OWN live length, so none of the
/// max-length interleaving that made the fold+message fusion net-negative
/// (see the rejection note in the round loop) applies here. Two wins over
/// four [`gv_fold`] calls: one rayon dispatch per round instead of four,
/// and the parallel gate sees the four vectors' COMBINED work, so layers
/// whose single-vector folds sat just below the gate parallelize.
/// Byte-identical: the per-vector fold bodies are `gv_fold`'s verbatim.
fn gv_fold4(vs: [&GView<'_>; 4], rho: F128) -> [GVec; 4] {
    let rows = vs[0].rows;
    debug_assert!(rows >= 2 && vs.iter().all(|v| v.rows == rows));
    let one_minus = F128::ONE + rho;
    let rows_out = rows / 2;
    let ng = vs[0].lens.len();
    let lens_out: [Vec<usize>; 4] = from_fn(|j| vs[j].lens.iter().map(|l| l.div_ceil(2)).collect());
    let mut bufs: [Vec<F128>; 4] = from_fn(|_| take_gvec_buf(ng * rows_out));
    let body = |j: usize, g: usize, out: &mut [F128]| {
        let len = vs[j].lens[g];
        let full = len / 2;
        let src = &vs[j].buf[g * rows..g * rows + len];
        for i in 0..full {
            out[i] = src[2 * i] * one_minus + src[2 * i + 1] * rho;
        }
        if len % 2 == 1 {
            out[full] = src[len - 1] * one_minus + rho;
        }
    };
    let work: usize = (0..4).map(|j| lens_out[j].iter().sum::<usize>()).sum();
    if work >= par_threshold() {
        const CH: usize = 1 << 14;
        bufs.par_iter_mut().enumerate().for_each(|(j, buf)| {
            buf[..ng * rows_out]
                .par_chunks_mut(rows_out)
                .enumerate()
                .for_each(|(g, out)| {
                    let len = vs[j].lens[g];
                    let full = len / 2;
                    let src = &vs[j].buf[g * rows..g * rows + len];
                    out[..full]
                        .par_chunks_mut(CH)
                        .enumerate()
                        .for_each(|(ci, oc)| {
                            let base = ci * CH;
                            fold_pairs(src, base, oc, rho);
                        });
                    if len % 2 == 1 {
                        out[full] = src[len - 1] * one_minus + rho;
                    }
                });
        });
    } else {
        for (j, buf) in bufs.iter_mut().enumerate() {
            for (g, out) in buf[..ng * rows_out].chunks_mut(rows_out).enumerate() {
                body(j, g, out);
            }
        }
    }
    let [b0, b1, b2, b3] = bufs;
    let [l0, l1, l2, l3] = lens_out;
    [
        GVec {
            buf: b0,
            lens: l0,
            rows: rows_out,
        },
        GVec {
            buf: b1,
            lens: l1,
            rows: rows_out,
        },
        GVec {
            buf: b2,
            lens: l2,
            rows: rows_out,
        },
        GVec {
            buf: b3,
            lens: l3,
            rows: rows_out,
        },
    ]
}

fn gv_fold(v: &GView<'_>, rho: F128) -> GVec {
    let one_minus = F128::ONE + rho;
    if v.rows >= 2 {
        let rows = v.rows / 2;
        let ng = v.lens.len();
        let lens: Vec<usize> = v.lens.iter().map(|l| l.div_ceil(2)).collect();
        let mut buf = take_gvec_buf(ng * rows);
        let work: usize = lens.iter().sum();
        let body = |g: usize, out: &mut [F128]| {
            let len = v.lens[g];
            let full = len / 2;
            let src = &v.buf[g * v.rows..g * v.rows + len];
            for i in 0..full {
                out[i] = src[2 * i] * one_minus + src[2 * i + 1] * rho;
            }
            if len % 2 == 1 {
                out[full] = src[len - 1] * one_minus + rho;
            }
        };
        if work >= par_threshold() {
            // WITHIN-group chunking too: the group axis collapses to one a
            // few layers up (16 → 1 on the wired-leaf shape), so the widest
            // layers would otherwise fold on a single core.
            const CH: usize = 1 << 14;
            buf[..ng * rows]
                .par_chunks_mut(rows)
                .enumerate()
                .for_each(|(g, out)| {
                    let len = v.lens[g];
                    let full = len / 2;
                    let src = &v.buf[g * v.rows..g * v.rows + len];
                    out[..full]
                        .par_chunks_mut(CH)
                        .enumerate()
                        .for_each(|(ci, oc)| {
                            let base = ci * CH;
                            fold_pairs(src, base, oc, rho);
                        });
                    if len % 2 == 1 {
                        out[full] = src[len - 1] * one_minus + rho;
                    }
                });
        } else {
            for (g, out) in buf[..ng * rows].chunks_mut(rows).enumerate() {
                body(g, out);
            }
        }
        GVec { buf, lens, rows }
    } else {
        let gh = v.lens.len() / 2;
        let mut lens = Vec::with_capacity(gh);
        let mut buf = take_gvec_buf(gh);
        for j in 0..gh {
            if v.lens[2 * j] == 0 && v.lens[2 * j + 1] == 0 {
                lens.push(0);
            } else {
                buf[j] = v.val(2 * j) * one_minus + v.val(2 * j + 1) * rho;
                lens.push(1);
            }
        }
        GVec { buf, lens, rows: 1 }
    }
}

/// `Σ_{x ∈ [a, b)} lo[x mod B]·hi[x div B]` in O(1) from prefix-sum arrays
/// (`plo[i] = Σ_{j<i} lo[j]`, likewise `phi`; char 2: suffix = total + prefix).
fn range_eq_sum(lo: &[F128], hi: &[F128], plo: &[F128], phi: &[F128], a: usize, b: usize) -> F128 {
    if a >= b {
        return F128::ZERO;
    }
    let bsz = lo.len();
    let lo_total = plo[bsz];
    let (ba, ra) = (a / bsz, a % bsz);
    let (bb, rb) = (b / bsz, b % bsz);
    if ba == bb {
        return hi[ba] * (plo[rb] + plo[ra]);
    }
    let mut acc = hi[ba] * (lo_total + plo[ra]);
    acc += (phi[bb] + phi[ba + 1]) * lo_total;
    if rb > 0 {
        acc += hi[bb] * plo[rb];
    }
    acc
}

/// The batched round message over four grouped views (Convention A —
/// `G(1)`, `G(∞)` of `l0·l1 + λ·r0·r1` under the eq weights). Live pair
/// prefixes are summed directly; all-ones tail ranges contribute
/// `(1 + λ)·eq-mass` to `G(1)` only.
fn gv_message(
    vs: [&GView<'_>; 4],
    lambda: F128,
    eq: &SplitEqGhash,
    plo: &[F128],
    phi: &[F128],
) -> (F128, F128) {
    gv_message_weighted(vs, F128::ONE, lambda, eq, plo, phi)
}

/// [`gv_message`] with general weights `(w_l, w_r)` on `l0·l1` and `r0·r1`.
fn gv_message_weighted(
    vs: [&GView<'_>; 4],
    w_l: F128,
    w_r: F128,
    eq: &SplitEqGhash,
    plo: &[F128],
    phi: &[F128],
) -> (F128, F128) {
    let (lo, hi) = (&eq.lo, &eq.hi);
    let rows = vs[0].rows;
    let ng = vs[0].lens.len();
    let tail_weight = w_l + w_r;
    if rows >= 2 {
        let pr = rows / 2;
        let bsz = lo.len();
        debug_assert!(bsz.is_power_of_two());
        let (bmask, bshift) = (bsz - 1, bsz.trailing_zeros() as usize);
        #[inline]
        fn rd(s: &[F128], r: usize) -> F128 {
            if r < s.len() { s[r] } else { F128::ONE }
        }
        // Sums of group `g` over the pairs `[a, b)` (a sub-range of its
        // live pairs). Pairs whose eight inputs all lie inside the four
        // stored prefixes go through the lane kernel, one eq-low run at a
        // time with the eq-high factor and `(w_l, w_r)` applied to the run's
        // sums; the few pairs that read past a prefix (as ONE) take the scalar
        // path. Exact field arithmetic regrouped: the same sums.
        let range = |g: usize, a: usize, b: usize| -> (F128, F128) {
            let views: [&[F128]; 4] =
                std::array::from_fn(|k| &vs[k].buf[g * rows..g * rows + vs[k].lens[g]]);
            let [s0, s1, s2, s3] = views;
            let full = views.iter().map(|s| s.len()).min().unwrap() / 2;
            let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
            let mut x = a;
            while x < b {
                let flat = g * pr + x;
                let l0 = flat & bmask;
                let run_end = b.min(x + (bsz - l0));
                let vec_end = run_end.min(full).max(x);
                let n = vec_end - x;
                let (mut one, mut inf) = (F128::ZERO, F128::ZERO);
                if n > 0 {
                    let eq_run = &lo[l0..l0 + n];
                    let (p1, pi) = crate::zerocheck::multilinear::pair_message_run(
                        &s0[2 * x..2 * vec_end],
                        &s1[2 * x..2 * vec_end],
                        eq_run,
                    );
                    let (q1, qi) = crate::zerocheck::multilinear::pair_message_run(
                        &s2[2 * x..2 * vec_end],
                        &s3[2 * x..2 * vec_end],
                        eq_run,
                    );
                    one = w_l * p1.reduce() + w_r * q1.reduce();
                    inf = w_l * pi.reduce() + w_r * qi.reduce();
                }
                for xx in vec_end..run_end {
                    let (r0, r1) = (2 * xx, 2 * xx + 1);
                    let (a0, a1) = (rd(s0, r0), rd(s0, r1));
                    let (b0, b1) = (rd(s1, r0), rd(s1, r1));
                    let (c0, c1) = (rd(s2, r0), rd(s2, r1));
                    let (d0, d1) = (rd(s3, r0), rd(s3, r1));
                    let el = lo[(g * pr + xx) & bmask];
                    one += el * (w_l * (a1 * b1) + w_r * (c1 * d1));
                    inf += el * (w_l * ((a0 + a1) * (b0 + b1)) + w_r * ((c0 + c1) * (d0 + d1)));
                }
                let eh = hi[flat >> bshift];
                g_one += eh * one;
                g_inf += eh * inf;
                x = run_end;
            }
            (g_one, g_inf)
        };
        let live_pairs = |g: usize| -> usize {
            let lmax = vs.iter().map(|v| v.lens[g]).max().unwrap();
            lmax.div_ceil(2).min(pr)
        };
        let body = |g: usize| -> (F128, F128) {
            let lp = live_pairs(g);
            let (g_one, g_inf) = range(g, 0, lp);
            // The all-ones tail: v_one = w_l + w_r, v_inf = 0.
            let mass = range_eq_sum(lo, hi, plo, phi, g * pr + lp, (g + 1) * pr);
            (g_one + tail_weight * mass, g_inf)
        };
        let work: usize = (0..ng)
            .map(|g| vs.iter().map(|v| v.lens[g]).max().unwrap() / 2)
            .sum();
        if work >= par_threshold() {
            // Parallel over (group, sub-chunk): group-only parallelism
            // starves once the group axis collapses (the widest layers are
            // single-group on the wired-leaf shape). Partial sums per chunk
            // reduce exactly (XOR reassociation); the O(1) all-ones tail
            // mass is added once per group.
            const CH: usize = 1 << 14;
            (0..ng)
                .into_par_iter()
                .map(|g| {
                    let lp = live_pairs(g);
                    let (g_one, g_inf) = (0..lp.div_ceil(CH))
                        .into_par_iter()
                        .map(|ci| range(g, ci * CH, ((ci + 1) * CH).min(lp)))
                        .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d));
                    let mass = range_eq_sum(lo, hi, plo, phi, g * pr + lp, (g + 1) * pr);
                    (g_one + tail_weight * mass, g_inf)
                })
                .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d))
        } else {
            let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
            for g in 0..ng {
                let (o, i) = body(g);
                g_one += o;
                g_inf += i;
            }
            (g_one, g_inf)
        }
    } else {
        // Group-pair space: at most 2^c pairs — iterate densely.
        let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
        for x in 0..ng / 2 {
            let (a0, a1) = (vs[0].val(2 * x), vs[0].val(2 * x + 1));
            let (b0, b1) = (vs[1].val(2 * x), vs[1].val(2 * x + 1));
            let (c0, c1) = (vs[2].val(2 * x), vs[2].val(2 * x + 1));
            let (d0, d1) = (vs[3].val(2 * x), vs[3].val(2 * x + 1));
            let v_one = w_l * (a1 * b1) + w_r * (c1 * d1);
            let v_inf = w_l * ((a0 + a1) * (b0 + b1)) + w_r * ((c0 + c1) * (d0 + d1));
            let el = lo[x % lo.len()] * hi[x / lo.len()];
            g_one += el * v_one;
            g_inf += el * v_inf;
        }
        (g_one, g_inf)
    }
}

// ---------------------------------------------------------------------------
// Product circuit build + layer sumcheck round message
// ---------------------------------------------------------------------------

/// Build a product-circuit layer from the one below it (high-bit pairing): for
/// `i` in `[0, h)` with `h = 2^k`, `V_k[i] = V_{k+1}[i] · V_{k+1}[i + h]`.
fn build_layer(v_next: &[F128]) -> Vec<F128> {
    let h = v_next.len() / 2;
    let gate = |i: usize| v_next[i] * v_next[i + h];
    if h >= par_threshold() {
        (0..h).into_par_iter().map(gate).collect()
    } else {
        (0..h).map(gate).collect()
    }
}

// ---------------------------------------------------------------------------
// Single product-circuit GKR (prover + verifier halves)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Prover / Verifier (the permutation check)
// ---------------------------------------------------------------------------

fn observe_evals<C: Challenger>(ch: &mut C, evals: &[F128; 3]) {
    for e in evals {
        ch.observe_f128(*e);
    }
}

// ---------------------------------------------------------------------------
// Batched (shared-point) variant: run the two product circuits in lockstep, so
// both reduce to the SAME point ρ and the witness is opened ONCE.
// ---------------------------------------------------------------------------
//
// Each layer combines the two circuits' claims with a fresh `λ_k`:
//   V^L_k(r_k) ⊕ λ_k·V^R_k(r_k)
//     = Σ_x eq(r_k,x)·[V^L(x,0)V^L(x,1) ⊕ λ_k·V^R(x,0)V^R(x,1)],
// one `k`-round eq-weighted degree-2 sumcheck (Convention A). The pairing bit is
// shared, so after `μ` layers both circuits land on the same `ρ ∈ F^μ`, and
// `lhs(ρ) = w(ρ)+α·s_id(ρ)+β`, `rhs(ρ) = w(ρ)+α·s_σ(ρ)+β` share the single
// witness eval `w(ρ)` (= `f(ρ) = g(ρ)` for the copy-constraint `f=g=w` case).
// The verifier therefore needs just ONE evaluation of the committed witness —
// batchable as a single `PackedDirectClaim` into flock's opening.

const DOMAIN_BATCHED: &[u8] = b"flock-product-gkr-batched-v0";

/// One batched layer reduction (`layer k → k+1`): the `k`-round sumcheck
/// messages `(G(1), G(∞))` and the four boundary values
/// `V^L(r',0), V^L(r',1), V^R(r',0), V^R(r',1)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchedLayerProof {
    pub rounds: Vec<(F128, F128)>,
    pub vl0: F128,
    pub vl1: F128,
    pub vr0: F128,
    pub vr1: F128,
}

/// Batched product-GKR proof: both grand products' roots, the shared per-layer
/// reductions, and the (single-point) witness evals.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductGkrBatchedProof {
    pub top_lhs: F128,
    pub top_rhs: F128,
    pub layers: Vec<BatchedLayerProof>,
    pub f_eval: F128,       // f(ρ)
    pub g_eval: F128,       // g(ρ)
    pub s_sigma_eval: F128, // s_σ(ρ)
    /// PoW witnesses in transcript order: the initial product fingerprint,
    /// then for every layer its lambda, round, and closing challenges.
    #[serde(default)]
    pub grinding_nonces: Vec<u64>,
}

/// Fiat--Shamir grinding for the batched product-GKR permutation argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedGrinding {
    /// Nonzero enables the initial `(alpha, beta)` product fingerprint grind.
    /// Its actual target is lowered to cover the live product degree
    /// ([`Self::fingerprint_target_for`]).
    pub fingerprint_bits: u32,
    /// Linear batching challenge combining the two product circuits.
    pub lambda_bits: u32,
    /// Quadratic sumcheck challenge in each layer round.
    pub round_bits: u32,
    /// Linear challenge that collapses a layer's two boundary values.
    pub close_bits: u32,
}

impl BatchedGrinding {
    pub const fn disabled() -> Self {
        Self {
            fingerprint_bits: 0,
            lambda_bits: 0,
            round_bits: 0,
            close_bits: 0,
        }
    }

    pub const fn per_challenge_128() -> Self {
        Self {
            fingerprint_bits: 1,
            lambda_bits: 1,
            round_bits: 2,
            close_bits: 1,
        }
    }

    /// Grinding policy for dual-fingerprint zero-knowledge grand products:
    /// two independent post-commitment `F_{2^128}` fingerprints replace the
    /// fingerprint PoW (`fingerprint_bits = 0`), while the shared GKR layer
    /// reductions meet [`crate::zk::ZK_SITE_TARGET_BITS`] work bits per site.
    pub const fn secure_zk() -> Self {
        Self {
            fingerprint_bits: 0,
            lambda_bits: crate::zk::zk_grinding_bits_for_degree(1),
            round_bits: crate::zk::zk_grinding_bits_for_degree(2),
            close_bits: crate::zk::zk_grinding_bits_for_degree(1),
        }
    }

    /// The fingerprint grind's PoW target
    /// ([`Challenger::grind_pow_below_and_sample_f128`]), `None` without one:
    /// the policy's `2^-fingerprint_bits`, lowered to cover the fingerprint's
    /// degree `L − 1` for `L` live leaves. The expected work is then linear in
    /// `L` rather than the next power of two; a transcript without targets
    /// grinds the covering bit count, which is the old
    /// `max(fingerprint_bits, grinding_bits_for_degree(L − 1))`.
    ///
    /// Not opt-in: it applies to every policy with `fingerprint_bits != 0`,
    /// so wiring and bus proofs on a transcript that implements targets
    /// (the plain `FsChallenger`) differ from the bit grind's bytes; only the
    /// chained transcript keeps them (`docs/tuple-bus-design.md` §1.9).
    #[inline]
    pub(crate) fn fingerprint_target_for(self, live_entries: usize) -> Option<u64> {
        (self.fingerprint_bits != 0).then(|| {
            pow_target_for_bits(self.fingerprint_bits)
                .min(grinding_target_for_degree(live_entries.saturating_sub(1)))
        })
    }

    #[inline]
    fn nonce_count(self, mu: usize, live_entries: usize) -> usize {
        usize::from(self.fingerprint_target_for(live_entries).is_some())
            + mu * usize::from(self.lambda_bits != 0)
            + (mu * mu.saturating_sub(1) / 2) * usize::from(self.round_bits != 0)
            + mu * usize::from(self.close_bits != 0)
    }
}

#[inline]
fn grind_sample<C: Challenger>(ch: &mut C, nonces: &mut Vec<u64>, bits: u32) -> F128 {
    if bits != 0 {
        let (nonce, challenge) = ch.grind_pow_and_sample_f128(bits);
        nonces.push(nonce);
        challenge
    } else {
        ch.sample_f128()
    }
}

/// Sample a challenge in `F_{2^128} \ {1}` (after the PoW grind when `bits != 0`).
///
/// Every coordinate of a layer's evaluation point `r_pt` becomes `r_eq` in the
/// next layer's (or the bit/tuple bus leaf layer's) Gruen eq-sumcheck round
/// `c_run = (1 + r_eq)·G(0) + r_eq·G(1)`. In characteristic 2, `r_eq = 1` sets
/// `1 + r_eq = 0` and erases `G(0)`. Each coordinate hits `1` with probability
/// `2^-128`; deterministically resampling `challenge == 1` makes the reduction
/// total while leaving normal transcripts and the fixed PoW nonce count unchanged.
#[inline]
fn grind_sample_neq_one<C: Challenger>(ch: &mut C, nonces: &mut Vec<u64>, bits: u32) -> F128 {
    let mut challenge = grind_sample(ch, nonces, bits);
    while challenge == F128::ONE {
        challenge = ch.sample_f128();
    }
    challenge
}

#[inline]
fn grind_sample_vec<C: Challenger>(
    ch: &mut C,
    nonces: &mut Vec<u64>,
    bits: u32,
    n: usize,
) -> Vec<F128> {
    if bits != 0 {
        let (nonce, challenges) = ch.grind_pow_and_sample_f128_vec(bits, n);
        nonces.push(nonce);
        challenges
    } else {
        ch.sample_f128_vec(n)
    }
}

/// One shared layer reduction across two independent fingerprint pairs
/// (`(L0, R0)` and `(L1, R1)`): one shared `k`-round sumcheck message list and
/// eight boundary values at the shared point `r'`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualBatchedLayerProof {
    pub rounds: Vec<(F128, F128)>,
    pub vl0: F128,
    pub vl1: F128,
    pub vr0: F128,
    pub vr1: F128,
    pub vl0_2: F128,
    pub vl1_2: F128,
    pub vr0_2: F128,
    pub vr1_2: F128,
}

/// Dual-fingerprint batched product-GKR proof for zero-knowledge wiring: two
/// independent `F_{2^128}` fingerprint root pairs reduced in lockstep to a
/// single point `ρ`, sharing `(f_eval, g_eval, s_sigma_eval)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductGkrBatchedProofZk {
    pub top_lhs: F128,
    pub top_rhs: F128,
    pub top_lhs2: F128,
    pub top_rhs2: F128,
    pub top_inv: F128,
    pub top_inv2: F128,
    pub layers: Vec<DualBatchedLayerProof>,
    pub f_eval: F128,
    pub g_eval: F128,
    pub s_sigma_eval: F128,
    #[serde(default)]
    pub grinding_nonces: Vec<u64>,
}

/// Evaluation claims at the SINGLE shared point `ρ`. `V` is the verifier's
/// value type: [`F128`] in the clear, an affine form in the pads in
/// zero-knowledge mode (`s_sigma_eval` is always public).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductGkrBatchedClaim<V = F128> {
    pub rho: Vec<F128>,
    pub f_eval: V,
    pub g_eval: V,
    pub s_sigma_eval: F128,
}

/// One eq-weighted degree-2 round for the λ-combined pair of product gates
/// `V^L(·,0)·V^L(·,1) ⊕ λ·V^R(·,0)·V^R(·,1)`, Convention A. `l0,l1` and `r0,r1`
/// are the (partially folded) half-slices of the two circuits.
fn batched_round_message(
    l0: &[F128],
    l1: &[F128],
    r0: &[F128],
    r1: &[F128],
    lambda: F128,
    eq: &SplitEqGhash,
) -> (F128, F128) {
    let lo = &eq.lo;
    let hi = &eq.hi;
    let block = lo.len();
    let n_blocks = hi.len();
    debug_assert_eq!(block * n_blocks, l0.len() / 2);

    let block_fn = |x_hi: usize| -> (F128, F128) {
        let x_base = x_hi * block;
        let (mut s1, mut s_inf) = (F128::ZERO, F128::ZERO);
        for x_lo in 0..block {
            let xp = x_base + x_lo;
            let (i0, i1) = (2 * xp, 2 * xp + 1);
            let v_one = l0[i1] * l1[i1] + lambda * (r0[i1] * r1[i1]);
            let v_inf = (l0[i0] + l0[i1]) * (l1[i0] + l1[i1])
                + lambda * ((r0[i0] + r0[i1]) * (r1[i0] + r1[i1]));
            let el = lo[x_lo];
            s1 += el * v_one;
            s_inf += el * v_inf;
        }
        let eh = hi[x_hi];
        (eh * s1, eh * s_inf)
    };

    match sumcheck_round_min_len(block * n_blocks, n_blocks) {
        Some(min_len) => (0..n_blocks)
            .into_par_iter()
            .with_min_len(min_len)
            .map(block_fn)
            .reduce(
                || (F128::ZERO, F128::ZERO),
                |(o0, i0), (o1, i1)| (o0 + o1, i0 + i1),
            ),
        None => {
            let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
            for x_hi in 0..n_blocks {
                let (o, i) = block_fn(x_hi);
                g_one += o;
                g_inf += i;
            }
            (g_one, g_inf)
        }
    }
}

/// Batched prover: proves `f, g` related by `σ` with both product circuits run
/// in lockstep, reducing to a SINGLE point `ρ`. The caller must have absorbed
/// `f, g, σ` into `ch`.
pub fn prove_batched<C: Challenger>(
    f: &[F128],
    g: &[F128],
    sigma: &[usize],
    live: Option<&LiveMask>,
    ch: &mut C,
) -> (ProductGkrBatchedProof, ProductGkrBatchedClaim) {
    prove_batched_with_grinding(f, g, sigma, live, BatchedGrinding::disabled(), ch)
}

/// [`prove_batched`] with an explicit Fiat--Shamir grinding policy.
pub fn prove_batched_with_grinding<C: Challenger>(
    f: &[F128],
    g: &[F128],
    sigma: &[usize],
    live: Option<&LiveMask>,
    grinding: BatchedGrinding,
    ch: &mut C,
) -> (ProductGkrBatchedProof, ProductGkrBatchedClaim) {
    prove_batched_impl(f, g, sigma, live, false, grinding, &mut Outbox::clear(), ch)
}

/// [`prove_batched_with_grinding`] in zero-knowledge mode, over a live mask:
/// every round element, every layer's four boundary values, `f_eval` and
/// `g_eval` are sent as `m + h` with the next pads of `pads`
/// ([`batched_pad_count`] of them, in transcript order); the roots and
/// `s_sigma_eval` stay in the clear. The returned claim holds the true
/// values; the third output is the unpadded messages in pad order. With
/// all-zero pads the proof is the clear one byte for byte.
pub fn prove_batched_zk<C: Challenger>(
    f: &[F128],
    g: &[F128],
    sigma: &[usize],
    live: &LiveMask,
    grinding: BatchedGrinding,
    pads: &mut PadStream<'_>,
    ch: &mut C,
) -> Result<(ProductGkrBatchedProof, ProductGkrBatchedClaim, Vec<F128>), ZkError> {
    let mu = f.len().trailing_zeros() as usize;
    let mut out = Outbox::padded(pads);
    ensure_pads(&out, batched_pad_count(mu))?;
    let (proof, claim) = prove_batched_impl(f, g, sigma, Some(live), false, grinding, &mut out, ch);
    Ok((proof, claim, out.into_unmasked()))
}

/// The DENSE pipeline forced under a mask — the grouped pipeline's
/// permanent differential oracle (`grouped_matches_dense_masked`).
#[cfg(test)]
pub(crate) fn prove_batched_dense_masked_for_tests<C: Challenger>(
    f: &[F128],
    g: &[F128],
    sigma: &[usize],
    live: Option<&LiveMask>,
    ch: &mut C,
) -> (ProductGkrBatchedProof, ProductGkrBatchedClaim) {
    prove_batched_impl(
        f,
        g,
        sigma,
        live,
        true,
        BatchedGrinding::disabled(),
        &mut Outbox::clear(),
        ch,
    )
}

/// A cheating prover's masked batched proof at `f = g = w` (no grinding):
/// the GKR runs over the leaves the verifier's input check actually
/// reconstructs, `w + α·s + β` on live cells and `w + 1` on dead ones —
/// where the honest prover writes `1`, because it takes dead words to be
/// zero. With every dead word zero the two agree; a dead word of `1`
/// zeroes both products. Every input claim is the true MLE at `ρ`, so the
/// proof passes every check except a product check. Returns the proof and
/// `ρ`.
#[cfg(test)]
pub(crate) fn forge_masked_batched_for_tests<C: Challenger>(
    w: &[F128],
    sigma: &[usize],
    live: &LiveMask,
    ch: &mut C,
) -> (ProductGkrBatchedProof, Vec<F128>) {
    let n = w.len();
    let mu = n.trailing_zeros() as usize;
    ch.observe_label(DOMAIN_BATCHED);
    let alpha = ch.sample_f128();
    let beta = ch.sample_f128();
    let tag = |i: usize| F128::new(i as u64, 0);
    let leaves = |id: &dyn Fn(usize) -> usize| GVec {
        buf: (0..n)
            .map(|x| {
                if live.is_live(x) {
                    w[x] + alpha * tag(id(x)) + beta
                } else {
                    w[x] + F128::ONE
                }
            })
            .collect(),
        lens: vec![n],
        rows: n,
    };
    let (lhs, rhs) = (leaves(&|x| x), leaves(&|x| sigma[x]));
    let mut grinding_nonces = Vec::new();
    let r = reduce_grouped(
        lhs,
        rhs,
        mu,
        BatchedGrinding::disabled(),
        &mut grinding_nonces,
        &mut Outbox::clear(),
        ch,
        &mut Instant::now(),
    );
    let w_eval = mle_eval(w, &r.rho);
    let proof = ProductGkrBatchedProof {
        top_lhs: r.top_lhs,
        top_rhs: r.top_rhs,
        layers: r.layers,
        f_eval: w_eval,
        g_eval: w_eval,
        s_sigma_eval: sparse_sigma_eval(sigma, live, &r.rho),
        grinding_nonces,
    };
    (proof, r.rho)
}

/// The sparse masked σ evaluation: `Σ_live eq_lo(row)·eq_hi(slot)·tag(σ(x))`
/// — O(live + 2^ν + 2^c), exact under XOR addition, identical to the dense
/// masked-table MLE.
fn sparse_sigma_eval(sigma: &[usize], m: &LiveMask, rho: &[F128]) -> F128 {
    let (lo, hi) = rho.split_at(m.nu);
    let eq_lo = build_eq(lo);
    let eq_hi = build_eq(hi);
    m.counts
        .par_iter()
        .enumerate()
        .map(|(iota, &cnt)| {
            let base = iota << m.nu;
            let mut acc = F128::ZERO;
            for row in 0..cnt {
                acc += eq_lo[row] * F128::new(sigma[base + row] as u64, 0);
            }
            eq_hi[iota] * acc
        })
        .reduce(|| F128::ZERO, |a, b| a + b)
}

/// Sparse masked `σ` evaluation from per-group live slices `live_sigma[iota]`
/// (`live_sigma[iota].len() == m.counts[iota]`), avoiding any `2^mu` dense `σ` allocation.
pub(crate) fn sparse_live_sigma_eval(
    live_sigma: &[Vec<usize>],
    m: &LiveMask,
    rho: &[F128],
) -> F128 {
    debug_assert_eq!(live_sigma.len(), m.counts.len());
    let (lo, hi) = rho.split_at(m.nu);
    let eq_lo = build_eq(lo);
    let eq_hi = build_eq(hi);
    m.counts
        .par_iter()
        .enumerate()
        .map(|(iota, &cnt)| {
            let grp = &live_sigma[iota];
            debug_assert_eq!(grp.len(), cnt);
            let mut acc = F128::ZERO;
            for (row, &sx) in grp.iter().take(cnt).enumerate() {
                acc += eq_lo[row] * F128::new(sx as u64, 0);
            }
            eq_hi[iota] * acc
        })
        .reduce(|| F128::ZERO, |a, b| a + b)
}

/// Grouped batched Product-GKR prover reading sparse per-group `live_sigma`
/// (`live_sigma[iota].len() == m.counts[iota]`) directly, with zero `2^mu`
/// dense permutation table in memory.
pub(crate) fn prove_batched_outbox_live_sigma<C: Challenger>(
    f: &[F128],
    g: &[F128],
    live_sigma: &[Vec<usize>],
    m: &LiveMask,
    grinding: BatchedGrinding,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> (ProductGkrBatchedProof, ProductGkrBatchedClaim) {
    let n = f.len();
    assert_eq!(g.len(), n);
    assert!(n.is_power_of_two() && n >= 2, "need N = 2^μ ≥ 2");
    let mu = n.trailing_zeros() as usize;
    assert!(mu <= 64, "s_id-as-index needs μ ≤ 64");
    assert_eq!(m.counts.len() << m.nu, n, "mask spans the leaf space");
    assert_eq!(live_sigma.len(), m.counts.len(), "live_sigma group count");

    let mut t = Instant::now();
    ch.observe_label(DOMAIN_BATCHED);
    let live_entries: usize = m.counts.iter().sum();
    let mut grinding_nonces = Vec::with_capacity(grinding.nonce_count(mu, live_entries));
    let alpha = match grinding.fingerprint_target_for(live_entries) {
        Some(target) => {
            let (nonce, alpha) = ch.grind_pow_below_and_sample_f128(target);
            grinding_nonces.push(nonce);
            alpha
        }
        None => ch.sample_f128(),
    };
    tp(&mut t, "fingerprint grind");
    let beta = ch.sample_f128();

    let tag = |i: usize| F128::new(i as u64, 0);
    let rows = 1usize << m.nu;
    let mut t_leaves = Instant::now();
    let mut lhs_buf = take_f128(n);
    let mut rhs_buf = take_f128(n);
    const LEAF_CH: usize = 1 << 14;
    lhs_buf[..n]
        .par_chunks_mut(rows)
        .zip(rhs_buf[..n].par_chunks_mut(rows))
        .enumerate()
        .for_each(|(iota, (lg, rg))| {
            let cnt = m.counts[iota];
            let sig_grp = &live_sigma[iota];
            debug_assert_eq!(sig_grp.len(), cnt);
            let base = iota * rows;
            lg[..cnt]
                .par_chunks_mut(LEAF_CH)
                .zip(rg[..cnt].par_chunks_mut(LEAF_CH))
                .enumerate()
                .for_each(|(ci, (lc, rc))| {
                    let off = ci * LEAF_CH;
                    let start = base + off;
                    let sig_slice = &sig_grp[off..off + lc.len()];
                    for (i, ((l, r), &sx)) in
                        lc.iter_mut().zip(rc.iter_mut()).zip(sig_slice).enumerate()
                    {
                        let x = start + i;
                        *l = f[x] + alpha * tag(x) + beta;
                        *r = g[x] + alpha * tag(sx) + beta;
                    }
                });
        });
    let lhs = GVec {
        buf: lhs_buf,
        lens: m.counts.clone(),
        rows,
    };
    let rhs = GVec {
        buf: rhs_buf,
        lens: m.counts.clone(),
        rows,
    };
    tp(&mut t_leaves, "  leaves(grouped)");

    let GroupedReduction {
        top_lhs,
        top_rhs,
        layers,
        rho,
        claim_l,
        claim_r,
    } = reduce_grouped(
        lhs,
        rhs,
        mu,
        grinding,
        &mut grinding_nonces,
        out,
        ch,
        &mut t_leaves,
    );

    let basis = s_id_basis(mu);
    let s_sigma_eval = sparse_live_sigma_eval(live_sigma, m, &rho);
    let lv = m.live_eval(&rho);
    let tail = (beta + F128::ONE) * lv + F128::ONE;
    let f_eval = claim_l + alpha * m.masked_id_eval(&basis, &rho) + tail;
    let g_eval = claim_r + alpha * s_sigma_eval + tail;
    let (f_sent, g_sent) = (out.send(f_eval), out.send(g_eval));
    observe_evals(ch, &[f_sent, g_sent, s_sigma_eval]);
    tp(&mut t_leaves, "evals(grouped)");

    let proof = ProductGkrBatchedProof {
        top_lhs,
        top_rhs,
        layers,
        f_eval: f_sent,
        g_eval: g_sent,
        s_sigma_eval,
        grinding_nonces,
    };
    let claim = ProductGkrBatchedClaim {
        rho,
        f_eval,
        g_eval,
        s_sigma_eval,
    };
    (proof, claim)
}

/// The GROUPED masked pipeline (phase 2b): live-prefix leaves, prefix-only
/// layer building and folds, and round messages with closed-form all-ones
/// tails. Transcript-identical to the dense masked pipeline (the
/// `grouped_matches_dense_masked` oracle).
#[allow(clippy::too_many_arguments)]
fn prove_batched_grouped<C: Challenger>(
    f: &[F128],
    g: &[F128],
    sigma: &[usize],
    m: &LiveMask,
    alpha: F128,
    beta: F128,
    grinding: BatchedGrinding,
    grinding_nonces: &mut Vec<u64>,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> (ProductGkrBatchedProof, ProductGkrBatchedClaim) {
    let n = f.len();
    let mu = n.trailing_zeros() as usize;
    assert!(mu <= 64, "s_id-as-index needs μ ≤ 64");
    let tag = |i: usize| F128::new(i as u64, 0);
    let rows = 1usize << m.nu;
    let mut t = Instant::now();

    // Leaves: live prefixes only (tails are implicit 1s, never written).
    // Parallel over (group, sub-chunk): the σ gather is read-only and the
    // writes are disjoint — this pass was the GKR's single largest line
    // multi-threaded (~2.9M live entries, serial).
    let mut lhs_buf = take_f128(n);
    let mut rhs_buf = take_f128(n);
    const LEAF_CH: usize = 1 << 14;
    lhs_buf[..n]
        .par_chunks_mut(rows)
        .zip(rhs_buf[..n].par_chunks_mut(rows))
        .enumerate()
        .for_each(|(iota, (lg, rg))| {
            let cnt = m.counts[iota];
            let base = iota * rows;
            lg[..cnt]
                .par_chunks_mut(LEAF_CH)
                .zip(rg[..cnt].par_chunks_mut(LEAF_CH))
                .enumerate()
                .for_each(|(ci, (lc, rc))| {
                    let start = base + ci * LEAF_CH;
                    for (i, (l, r)) in lc.iter_mut().zip(rc.iter_mut()).enumerate() {
                        let x = start + i;
                        *l = f[x] + alpha * tag(x) + beta;
                        *r = g[x] + alpha * tag(sigma[x]) + beta;
                    }
                });
        });
    let lhs = GVec {
        buf: lhs_buf,
        lens: m.counts.clone(),
        rows,
    };
    let rhs = GVec {
        buf: rhs_buf,
        lens: m.counts.clone(),
        rows,
    };
    tp(&mut t, "  leaves(grouped)");

    let GroupedReduction {
        top_lhs,
        top_rhs,
        layers,
        rho,
        claim_l,
        claim_r,
    } = reduce_grouped(lhs, rhs, mu, grinding, grinding_nonces, out, ch, &mut t);

    let basis = s_id_basis(mu);
    let s_sigma_eval = sparse_sigma_eval(sigma, m, &rho);
    let lv = m.live_eval(&rho);
    let tail = (beta + F128::ONE) * lv + F128::ONE;
    let f_eval = claim_l + alpha * m.masked_id_eval(&basis, &rho) + tail;
    let g_eval = claim_r + alpha * s_sigma_eval + tail;
    // `s_sigma_eval` is a public value (the verifier computes it from `σ`).
    let (f_sent, g_sent) = (out.send(f_eval), out.send(g_eval));
    observe_evals(ch, &[f_sent, g_sent, s_sigma_eval]);
    tp(&mut t, "evals(grouped)");

    let proof = ProductGkrBatchedProof {
        top_lhs,
        top_rhs,
        layers,
        f_eval: f_sent,
        g_eval: g_sent,
        s_sigma_eval,
        grinding_nonces: take(grinding_nonces),
    };
    let claim = ProductGkrBatchedClaim {
        rho,
        f_eval,
        g_eval,
        s_sigma_eval,
    };
    (proof, claim)
}

/// The grouped pipeline's output: both roots, the per-layer reductions, and
/// the final point with each side's leaf claim there.
struct GroupedReduction {
    top_lhs: F128,
    top_rhs: F128,
    layers: Vec<BatchedLayerProof>,
    rho: Vec<F128>,
    claim_l: F128,
    claim_r: F128,
}

/// Build both product circuits over grouped leaves, observe their roots, and
/// reduce them layer by layer to one point `ρ ∈ F^μ`. The two sides may have
/// different live prefixes; their grouping (`rows`, group count) must match.
#[allow(clippy::too_many_arguments)]
fn reduce_grouped<C: Challenger>(
    lhs: GVec,
    rhs: GVec,
    mu: usize,
    grinding: BatchedGrinding,
    grinding_nonces: &mut Vec<u64>,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
    t: &mut Instant,
) -> GroupedReduction {
    debug_assert_eq!((lhs.rows, lhs.lens.len()), (rhs.rows, rhs.lens.len()));
    debug_assert_eq!(lhs.rows * lhs.lens.len(), 1usize << mu);
    // Layer stack, built downward: stack[d] is layer `mu − d`.
    let mut l_layers: Vec<GVec> = Vec::with_capacity(mu + 1);
    let mut r_layers: Vec<GVec> = Vec::with_capacity(mu + 1);
    l_layers.push(lhs);
    r_layers.push(rhs);
    for d in 0..mu {
        l_layers.push(gv_build_prev(&l_layers[d]));
        r_layers.push(gv_build_prev(&r_layers[d]));
    }
    let top_lhs = l_layers[mu].val(0);
    let top_rhs = r_layers[mu].val(0);
    ch.observe_f128(top_lhs);
    ch.observe_f128(top_rhs);
    tp(t, "  build-layers(grouped)");

    let mut r_pt: Vec<F128> = Vec::new();
    let mut layers = Vec::with_capacity(mu);
    let (mut claim_l, mut claim_r) = (F128::ZERO, F128::ZERO);
    // Sub-phase attribution for the layer sumchecks (GKR_TRACE): eq-prep
    // (SplitEqGhash + prefix sums, serial per round), messages, folds+FS,
    // and the per-layer remainder.
    //
    // The message and fold passes stay SEPARATE, measured, not by
    // omission: the zerocheck-style fold-and-round fusion (round i's fold
    // also emitting round i+1's message — valid here because a layer's
    // round weights are eq over suffixes of the PREVIOUS layer's point,
    // known before ρ_i) was built and benchmarked at m32, with a
    // branch-free hot region for the all-live prefix. It measured a WASH
    // multi-threaded (54.8-63.8 vs ~54-60 ms GKR total) and +16 ms
    // single-threaded: the split passes each walk their OWN vector's live
    // length — a fold never visits an empty or short partner at all —
    // while a fused pass walks the MAX length across all four views for
    // the message, dragging fold logic through the implicit-ones regions.
    // On the grouped shapes (live groups split-paired with empty ones)
    // that tax exceeds the saved traversal.
    let (mut d_eq, mut d_msg, mut d_fold) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
    let t_sc_total = Instant::now();
    for k in 0..mu {
        let lambda = grind_sample(ch, grinding_nonces, grinding.lambda_bits);
        let mut rounds = Vec::with_capacity(k);
        let mut r_prime = Vec::with_capacity(k + 1);
        let (l0v, l1v) = l_layers[mu - (k + 1)].split();
        let (r0v, r1v) = r_layers[mu - (k + 1)].split();
        let mut cur: Option<[GVec; 4]> = None;
        for i in 0..k {
            let t_ph = Instant::now();
            let eq = SplitEqGhash::new(&r_pt[i + 1..k]);
            let mut plo = Vec::with_capacity(eq.lo.len() + 1);
            plo.push(F128::ZERO);
            for &e in &eq.lo {
                let last = *plo.last().unwrap();
                plo.push(last + e);
            }
            let mut phi = Vec::with_capacity(eq.hi.len() + 1);
            phi.push(F128::ZERO);
            for &e in &eq.hi {
                let last = *phi.last().unwrap();
                phi.push(last + e);
            }
            let t_ph = {
                d_eq += t_ph.elapsed();
                Instant::now()
            };
            let msg = match &cur {
                None => gv_message([&l0v, &l1v, &r0v, &r1v], lambda, &eq, &plo, &phi),
                Some([a, b, c, d]) => gv_message(
                    [&a.view(), &b.view(), &c.view(), &d.view()],
                    lambda,
                    &eq,
                    &plo,
                    &phi,
                ),
            };
            let t_ph = {
                d_msg += t_ph.elapsed();
                Instant::now()
            };
            // Zero-knowledge mode sends (and absorbs) the padded pair.
            let msg = (out.send(msg.0), out.send(msg.1));
            ch.observe_f128(msg.0);
            ch.observe_f128(msg.1);
            let rho = grind_sample_neq_one(ch, grinding_nonces, grinding.round_bits);
            rounds.push(msg);
            r_prime.push(rho);
            let cur_rows = match &cur {
                None => l0v.rows,
                Some([a, ..]) => a.rows,
            };
            let next = if cur_rows >= 2 {
                match &cur {
                    None => gv_fold4([&l0v, &l1v, &r0v, &r1v], rho),
                    Some([a, b, c, d]) => {
                        gv_fold4([&a.view(), &b.view(), &c.view(), &d.view()], rho)
                    }
                }
            } else {
                match &cur {
                    None => [
                        gv_fold(&l0v, rho),
                        gv_fold(&l1v, rho),
                        gv_fold(&r0v, rho),
                        gv_fold(&r1v, rho),
                    ],
                    Some([a, b, c, d]) => [
                        gv_fold(&a.view(), rho),
                        gv_fold(&b.view(), rho),
                        gv_fold(&c.view(), rho),
                        gv_fold(&d.view(), rho),
                    ],
                }
            };
            if let Some(old) = cur.take() {
                for v in old {
                    v.give();
                }
            }
            cur = Some(next);
            d_fold += t_ph.elapsed();
        }
        let (vl0, vl1, vr0, vr1) = match &cur {
            None => (l0v.val(0), l1v.val(0), r0v.val(0), r1v.val(0)),
            Some([a, b, c, d]) => (a.val(0), b.val(0), c.val(0), d.val(0)),
        };
        if let Some(old) = cur.take() {
            for v in old {
                v.give();
            }
        }
        // The boundary values as sent; the claims below keep the true ones.
        let sent = [vl0, vl1, vr0, vr1].map(|v| out.send(v));
        for v in sent {
            ch.observe_f128(v);
        }
        layers.push(BatchedLayerProof {
            rounds,
            vl0: sent[0],
            vl1: sent[1],
            vr0: sent[2],
            vr1: sent[3],
        });
        let c_k = grind_sample_neq_one(ch, grinding_nonces, grinding.close_bits);
        let one_plus_c = F128::ONE + c_k;
        claim_l = one_plus_c * vl0 + c_k * vl1;
        claim_r = one_plus_c * vr0 + c_k * vr1;
        r_prime.push(c_k);
        r_pt = r_prime;
    }
    for v in l_layers.into_iter().chain(r_layers) {
        v.give();
    }
    if trace_on() {
        let tot = t_sc_total.elapsed();
        eprintln!(
            "  [prod-gkr]     sumcheck split: eq-prep {:7.3} ms | messages {:7.3} | \
             folds+fs {:7.3} | layer misc {:7.3}",
            d_eq.as_secs_f64() * 1e3,
            d_msg.as_secs_f64() * 1e3,
            d_fold.as_secs_f64() * 1e3,
            (tot.saturating_sub(d_eq + d_msg + d_fold)).as_secs_f64() * 1e3,
        );
    }
    tp(t, "layer-sumchecks(grouped)");
    GroupedReduction {
        top_lhs,
        top_rhs,
        layers,
        rho: r_pt,
        claim_l,
        claim_r,
    }
}

#[allow(clippy::too_many_arguments)]
fn prove_batched_impl<C: Challenger>(
    f: &[F128],
    g: &[F128],
    sigma: &[usize],
    live: Option<&LiveMask>,
    force_dense: bool,
    grinding: BatchedGrinding,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> (ProductGkrBatchedProof, ProductGkrBatchedClaim) {
    let n = f.len();
    assert_eq!(g.len(), n);
    assert_eq!(sigma.len(), n);
    assert!(n.is_power_of_two() && n >= 2, "need N = 2^μ ≥ 2");
    let mu = n.trailing_zeros() as usize;
    if let Some(m) = live {
        debug_assert_eq!(m.counts.len() << m.nu, n, "mask spans the leaf space");
        // Dead cells must be σ-fixed. Their f/g entries are NEVER READ
        // under a mask (semantically zero) — the caller may leave them
        // unwritten in a pooled buffer, so no value check here.
        debug_assert!(
            (0..n).all(|x| m.is_live(x) || sigma[x] == x),
            "dead cells must be σ-fixed"
        );
    }
    let mut t = Instant::now();
    ch.observe_label(DOMAIN_BATCHED);
    let live_entries = live.map_or(n, |m| m.counts.iter().sum());
    let mut grinding_nonces = Vec::with_capacity(grinding.nonce_count(mu, live_entries));
    let alpha = match grinding.fingerprint_target_for(live_entries) {
        Some(target) => {
            let (nonce, alpha) = ch.grind_pow_below_and_sample_f128(target);
            grinding_nonces.push(nonce);
            alpha
        }
        None => ch.sample_f128(),
    };
    tp(&mut t, "fingerprint grind");
    let beta = ch.sample_f128();

    if !force_dense && let Some(m) = live {
        return prove_batched_grouped(
            f,
            g,
            sigma,
            m,
            alpha,
            beta,
            grinding,
            &mut grinding_nonces,
            out,
            ch,
        );
    }
    // The dense pipeline has no zero-knowledge mode: its entry needs a mask.
    assert!(
        out.is_clear(),
        "zero-knowledge mode runs the grouped pipeline"
    );

    let basis = s_id_basis(mu);
    // `s_id(x)` is the field element whose bit pattern *is* `x`, so it needs no
    // table: `n = 2^μ` must fit a `usize`, hence μ ≤ 64 and every tag is just
    // the index widened. That drops the `O(N)` `s_id` build outright, and turns
    // `s_σ` from a random-access gather through that table into a linear map.
    // (`tag_matches_basis_expansion` pins this against `s_id_value`.)
    //
    // A hard assert, not a debug one: past μ = 64 the `tag` below silently
    // stops being `s_id`, so a release build would produce a proof of the wrong
    // statement rather than fail. (Unreachable in practice — `2^μ` field
    // elements would not fit memory — which is exactly why it must not be the
    // check that is compiled out.)
    assert!(mu <= 64, "s_id-as-index needs μ ≤ 64");
    let tag = |i: usize| F128::new(i as u64, 0);
    // With a mask, the σ fingerprint table is never MATERIALIZED: the rhs
    // leaves read `tag(σ(x))` inline on live cells, and the deferred
    // `live ⊙ s_σ` evaluation happens SPARSELY over the live cells after
    // ρ is known (the dead entries are zero by definition).
    let s_sig_vec: Vec<F128> = if live.is_some() {
        Vec::new()
    } else {
        sigma
            .par_iter()
            .with_min_len(par_threshold())
            .map(|&sx| tag(sx))
            .collect()
    };
    tp(&mut t, "  s_sigma");
    let lhs: Vec<F128> = f
        .par_iter()
        .enumerate()
        .with_min_len(par_threshold())
        .map(|(x, fx)| match live {
            Some(m) if !m.is_live(x) => F128::ONE,
            _ => *fx + alpha * tag(x) + beta,
        })
        .collect();
    let rhs: Vec<F128> = g
        .par_iter()
        .enumerate()
        .with_min_len(par_threshold())
        .map(|(x, gx)| match live {
            Some(m) if !m.is_live(x) => F128::ONE,
            _ => *gx + alpha * tag(sigma[x]) + beta,
        })
        .collect();
    tp(&mut t, "  lhs,rhs");

    // Build both circuits' layers (index k has 2^k entries; k = mu is input).
    let mut l_layers: Vec<Vec<F128>> = vec![Vec::new(); mu + 1];
    let mut r_layers: Vec<Vec<F128>> = vec![Vec::new(); mu + 1];
    l_layers[mu] = lhs;
    r_layers[mu] = rhs;
    for k in (0..mu).rev() {
        l_layers[k] = build_layer(&l_layers[k + 1]);
        r_layers[k] = build_layer(&r_layers[k + 1]);
    }
    let top_lhs = l_layers[0][0];
    let top_rhs = r_layers[0][0];
    ch.observe_f128(top_lhs);
    ch.observe_f128(top_rhs);
    tp(&mut t, "  build-layers");

    let mut r_pt: Vec<F128> = Vec::new();
    let mut layers = Vec::with_capacity(mu);
    // Mirror the verifier's per-layer collapse so the final values are
    // `lhs(ρ)` and `rhs(ρ)` — see the eval reconstruction after the loop.
    let (mut claim_l, mut claim_r) = (F128::ZERO, F128::ZERO);
    // GKR_TRACE accumulators: eq build vs round message vs fold, summed over
    // every layer's every round.
    let (mut eq_ns, mut msg_ns, mut fold_ns) = (0u128, 0u128, 0u128);
    // Eight working buffers, hoisted for the whole prove and ping-ponged
    // (`cur` folds into `nxt`, then they swap). The widest fold output is the
    // top layer's round 0, `2^(μ-2)`, so that capacity serves every layer and
    // round. Pages are faulted at most once per prove — and across proves the
    // scratch pool hands the same resident buffers straight back.
    let cap = 1usize << mu.saturating_sub(2);
    let mut cur: [Vec<F128>; 4] = from_fn(|_| take_f128(cap));
    let mut nxt: [Vec<F128>; 4] = from_fn(|_| take_f128(cap));
    for k in 0..mu {
        let lambda = grind_sample(ch, &mut grinding_nonces, grinding.lambda_bits);
        let h = 1usize << k;
        // Live prefix length of each `cur` buffer; set at round 0, halved after.
        let mut len = 0usize;
        let mut rounds = Vec::with_capacity(k);
        let mut r_prime = Vec::with_capacity(k + 1);
        // Round 0's message is the one read that cannot be fused: nothing has
        // been folded yet, so it comes straight off the layer. Every later
        // round's message is produced by the preceding fold.
        let mut pending = if k > 0 {
            let tr = Instant::now();
            let (l0s, l1s) = l_layers[k + 1].split_at(h);
            let (r0s, r1s) = r_layers[k + 1].split_at(h);
            let eq = SplitEqGhash::new(&r_pt[1..k]);
            let m = batched_round_message(l0s, l1s, r0s, r1s, lambda, &eq);
            if trace_on() {
                msg_ns += tr.elapsed().as_nanos();
            }
            Some(m)
        } else {
            None
        };

        for i in 0..k {
            let (g1, g_inf) = pending.expect("round i's message was produced already");
            ch.observe_f128(g1);
            ch.observe_f128(g_inf);
            let rho = grind_sample_neq_one(ch, &mut grinding_nonces, grinding.round_bits);
            rounds.push((g1, g_inf));
            r_prime.push(rho);

            let mut tr = Instant::now();
            // eq for round i+1; `None` on the last round, where the fold has no
            // successor message to emit.
            let eq_next = (i + 1 < k).then(|| SplitEqGhash::new(&r_pt[i + 2..k]));
            if trace_on() {
                eq_ns += tr.elapsed().as_nanos();
                tr = Instant::now();
            }
            if i == 0 {
                let (l0s, l1s) = l_layers[k + 1].split_at(h);
                let (r0s, r1s) = r_layers[k + 1].split_at(h);
                let [d0, d1, d2, d3] = &mut cur;
                pending = fold_and_message(
                    [l0s, l1s, r0s, r1s],
                    rho,
                    [d0, d1, d2, d3].map(|d| d.as_mut_slice()),
                    lambda,
                    eq_next.as_ref(),
                );
                len = h / 2;
            } else {
                let src = [
                    &cur[0][..len],
                    &cur[1][..len],
                    &cur[2][..len],
                    &cur[3][..len],
                ];
                let [d0, d1, d2, d3] = &mut nxt;
                pending = fold_and_message(
                    src,
                    rho,
                    [d0, d1, d2, d3].map(|d| d.as_mut_slice()),
                    lambda,
                    eq_next.as_ref(),
                );
                len /= 2;
                swap(&mut cur, &mut nxt);
            }
            if trace_on() {
                fold_ns += tr.elapsed().as_nanos();
            }
        }
        let (vl0, vl1, vr0, vr1) = if k == 0 {
            (
                l_layers[1][0],
                l_layers[1][1],
                r_layers[1][0],
                r_layers[1][1],
            )
        } else {
            debug_assert_eq!(len, 1, "layer {k}: folds must reduce to one element");
            (cur[0][0], cur[1][0], cur[2][0], cur[3][0])
        };
        for v in [vl0, vl1, vr0, vr1] {
            ch.observe_f128(v);
        }
        layers.push(BatchedLayerProof {
            rounds,
            vl0,
            vl1,
            vr0,
            vr1,
        });
        let c_k = grind_sample_neq_one(ch, &mut grinding_nonces, grinding.close_bits);
        let one_plus_c = F128::ONE + c_k;
        claim_l = one_plus_c * vl0 + c_k * vl1;
        claim_r = one_plus_c * vr0 + c_k * vr1;
        r_prime.push(c_k);
        r_pt = r_prime;
    }
    tp(&mut t, "layer-sumchecks");
    if trace_on() {
        eprintln!(
            "  [prod-gkr]   ├ eq-build       {:8.3} ms\n  \
             [prod-gkr]   ├ round-messages {:8.3} ms\n  \
             [prod-gkr]   └ folds          {:8.3} ms",
            eq_ns as f64 / 1e6,
            msg_ns as f64 / 1e6,
            fold_ns as f64 / 1e6,
        );
    }

    let rho = r_pt;
    // After the last layer, `claim_l = lhs(ρ)` and `claim_r = rhs(ρ)` — the same
    // collapse the verifier performs. The witness evals follow in closed form:
    // `lhs = f + α·s_id + β` pointwise, MLE is linear in the table, and `s_id`'s
    // MLE is closed-form, so `f(ρ) = lhs(ρ) + α·s_id(ρ) + β` (char 2:
    // subtraction is addition). Same for `g` via `s_σ`. Only `s_σ` — a permuted
    // table with no closed form — still needs an `O(N)` MLE evaluation, so this
    // is one such pass instead of three.
    // The deferred σ evaluation: dense MLE without a mask; with one, the
    // SPARSE sum over live cells only ([`sparse_sigma_eval`]).
    let s_sigma_eval = match live {
        None => mle_eval(&s_sig_vec, &rho),
        Some(m) => sparse_sigma_eval(sigma, m, &rho),
    };
    // Reconstruct the witness evals from the collapsed claims (char 2:
    // subtraction is addition). With a mask, the leaf's affine form is
    // `w + α·(live⊙s_id) + (β+1)·live + 1` — see [`LiveMask`].
    let (f_eval, g_eval) = match live {
        None => (
            claim_l + alpha * s_id_eval(&basis, &rho) + beta,
            claim_r + alpha * s_sigma_eval + beta,
        ),
        Some(m) => {
            let lv = m.live_eval(&rho);
            let tail = (beta + F128::ONE) * lv + F128::ONE;
            (
                claim_l + alpha * m.masked_id_eval(&basis, &rho) + tail,
                claim_r + alpha * s_sigma_eval + tail,
            )
        }
    };
    observe_evals(ch, &[f_eval, g_eval, s_sigma_eval]);
    // Hand the ping-pong buffers back so the next prove reuses resident pages.
    for u in cur.into_iter().chain(nxt) {
        give_f128(u);
    }
    tp(&mut t, "evals");

    let proof = ProductGkrBatchedProof {
        top_lhs,
        top_rhs,
        layers,
        f_eval,
        g_eval,
        s_sigma_eval,
        grinding_nonces,
    };
    let claim = ProductGkrBatchedClaim {
        rho,
        f_eval,
        g_eval,
        s_sigma_eval,
    };
    (proof, claim)
}

/// Verify a batched product-GKR proof for `N = 2^mu`, **trusting
/// `proof.s_sigma_eval`** (sound only if `s_σ` is pinned downstream). Returns
/// the shared claim point `ρ` and the witness evals. The caller must have
/// absorbed the same `f, g, σ` binding into `ch`.
pub fn verify_batched<C: Challenger>(
    mu: usize,
    proof: &ProductGkrBatchedProof,
    live: Option<&LiveMask>,
    ch: &mut C,
) -> Result<ProductGkrBatchedClaim, ProductGkrError> {
    verify_batched_with_grinding(mu, proof, live, BatchedGrinding::disabled(), ch)
}

/// [`verify_batched`] with an explicit Fiat--Shamir grinding policy.
pub fn verify_batched_with_grinding<C: Challenger>(
    mu: usize,
    proof: &ProductGkrBatchedProof,
    live: Option<&LiveMask>,
    grinding: BatchedGrinding,
    ch: &mut C,
) -> Result<ProductGkrBatchedClaim, ProductGkrError> {
    verify_batched_core(mu, proof, None, live, grinding, ch)
}

/// Verify a batched product-GKR proof where **σ is verifier-known**: the
/// verifier computes `s_σ(ρ)` itself from `sigma` and uses it in the final
/// relation instead of trusting `proof.s_sigma_eval` (the recursion / hookup
/// setting). `sigma.len()` must be `2^mu`.
/// The sigma table as the F128 vector the verifier's `s_sigma(rho)` is the
/// MLE of: `s_sig[x] = s_id_vec[sigma[x]]`. `pub` for sigma v2 route B
/// (circuit-wiring-design.tex §sigma): the accumulator's sigma claims are
/// MatrixClaims on this vector reshaped `2^nu × 2^c`, and the root
/// discharge evaluates it once — sourced from here so the encoding cannot
/// drift from the verifier's.
pub fn build_s_sigma_vec(mu: usize, sigma: &[usize]) -> Vec<F128> {
    assert_eq!(sigma.len(), 1usize << mu, "σ length must be 2^mu");
    let basis = s_id_basis(mu);
    let s_id_vec = build_s_id_vec(mu, &basis);
    sigma.iter().map(|&sx| s_id_vec[sx]).collect()
}

pub fn verify_batched_with_sigma<C: Challenger>(
    mu: usize,
    proof: &ProductGkrBatchedProof,
    sigma: &[usize],
    live: Option<&LiveMask>,
    ch: &mut C,
) -> Result<ProductGkrBatchedClaim, ProductGkrError> {
    assert_eq!(sigma.len(), 1usize << mu, "σ length must be 2^mu");
    verify_batched_with_sigma_and_grinding(mu, proof, sigma, live, BatchedGrinding::disabled(), ch)
}

/// [`verify_batched_with_sigma`] with an explicit grinding policy.
pub fn verify_batched_with_sigma_and_grinding<C: Challenger>(
    mu: usize,
    proof: &ProductGkrBatchedProof,
    sigma: &[usize],
    live: Option<&LiveMask>,
    grinding: BatchedGrinding,
    ch: &mut C,
) -> Result<ProductGkrBatchedClaim, ProductGkrError> {
    assert_eq!(sigma.len(), 1usize << mu, "σ length must be 2^mu");
    verify_batched_core(mu, proof, Some(sigma), live, grinding, ch)
}

fn verify_batched_core<C: Challenger>(
    mu: usize,
    proof: &ProductGkrBatchedProof,
    sigma_opt: Option<&[usize]>,
    live: Option<&LiveMask>,
    grinding: BatchedGrinding,
    ch: &mut C,
) -> Result<ProductGkrBatchedClaim, ProductGkrError> {
    verify_batched_core_in_mode(
        mu,
        proof,
        sigma_opt,
        live,
        grinding,
        ch,
        &mut ClearInbox,
        &mut ClearChecks,
        &mut ClearProducts,
    )
}

/// [`verify_batched_with_sigma_and_grinding`] in either mode: the verifier
/// computes with `inbox`'s values (the messages in the clear, or affine forms
/// in the pads), states its equality tests through `checks` and its products
/// of two messages through `products`. Pads are taken in transcript order:
/// per layer its round elements and its four boundary values, then `f_eval`
/// and `g_eval`. The roots are tested in the clear. `sigma` is
/// verifier-known.
#[allow(clippy::too_many_arguments)]
pub fn verify_batched_with_sigma_in_mode<C, I, S, P>(
    mu: usize,
    proof: &ProductGkrBatchedProof,
    sigma: &[usize],
    live: Option<&LiveMask>,
    grinding: BatchedGrinding,
    ch: &mut C,
    inbox: &mut I,
    checks: &mut S,
    products: &mut P,
) -> Result<ProductGkrBatchedClaim<I::Value>, ProductGkrError>
where
    C: Challenger,
    I: MsgInbox,
    S: ConstraintSink<I::Value>,
    P: ProductSink<I::Value>,
{
    assert_eq!(sigma.len(), 1usize << mu, "σ length must be 2^mu");
    verify_batched_core_in_mode(
        mu,
        proof,
        Some(sigma),
        live,
        grinding,
        ch,
        inbox,
        checks,
        products,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_batched_with_live_sigma_in_mode<C, I, S, P>(
    mu: usize,
    proof: &ProductGkrBatchedProof,
    live_sigma: &[Vec<usize>],
    m: &LiveMask,
    grinding: BatchedGrinding,
    ch: &mut C,
    inbox: &mut I,
    checks: &mut S,
    products: &mut P,
) -> Result<ProductGkrBatchedClaim<I::Value>, ProductGkrError>
where
    C: Challenger,
    I: MsgInbox,
    S: ConstraintSink<I::Value>,
    P: ProductSink<I::Value>,
{
    assert_eq!(live_sigma.len(), m.counts.len(), "live_sigma group count");
    if proof.layers.len() != mu {
        return Err(ProductGkrError::MalformedProof);
    }
    let live_entries: usize = m.counts.iter().sum();
    if proof.grinding_nonces.len() != grinding.nonce_count(mu, live_entries) {
        return Err(ProductGkrError::InvalidGrinding);
    }
    let mut nonces = NonceReader::new(&proof.grinding_nonces);

    ch.observe_label(DOMAIN_BATCHED);
    let alpha = nonces.sample_below(ch, grinding.fingerprint_target_for(live_entries))?;
    let beta = ch.sample_f128();

    let (r_pt, claim_l, claim_r) = verify_reduction_in_mode(
        proof.top_lhs,
        proof.top_rhs,
        &proof.layers,
        grinding,
        &mut nonces,
        ch,
        inbox,
        checks,
        products,
    )?;
    let f_eval = inbox.receive(proof.f_eval).map_err(ProductGkrError::Pad)?;
    let g_eval = inbox.receive(proof.g_eval).map_err(ProductGkrError::Pad)?;

    let basis = s_id_basis(mu);
    let s_sigma = sparse_live_sigma_eval(live_sigma, m, &r_pt);
    if I::PADDED && proof.s_sigma_eval != s_sigma {
        return Err(ProductGkrError::InputMismatch);
    }
    let lv = m.live_eval(&r_pt);
    let tail = (beta + F128::ONE) * lv + F128::ONE;
    let lhs_in = f_eval.clone() + (alpha * m.masked_id_eval(&basis, &r_pt) + tail);
    let rhs_in = g_eval.clone() + (alpha * s_sigma + tail);
    check_eq(
        checks,
        &claim_l,
        &lhs_in,
        "product input lhs",
        ProductGkrError::InputMismatch,
    )?;
    check_eq(
        checks,
        &claim_r,
        &rhs_in,
        "product input rhs",
        ProductGkrError::InputMismatch,
    )?;
    for v in [proof.f_eval, proof.g_eval, proof.s_sigma_eval] {
        ch.observe_f128(v);
    }
    Ok(ProductGkrBatchedClaim {
        rho: r_pt,
        f_eval,
        g_eval,
        s_sigma_eval: s_sigma,
    })
}

#[allow(clippy::too_many_arguments)]
fn verify_batched_core_in_mode<C, I, S, P>(
    mu: usize,
    proof: &ProductGkrBatchedProof,
    sigma_opt: Option<&[usize]>,
    live: Option<&LiveMask>,
    grinding: BatchedGrinding,
    ch: &mut C,
    inbox: &mut I,
    checks: &mut S,
    products: &mut P,
) -> Result<ProductGkrBatchedClaim<I::Value>, ProductGkrError>
where
    C: Challenger,
    I: MsgInbox,
    S: ConstraintSink<I::Value>,
    P: ProductSink<I::Value>,
{
    if proof.layers.len() != mu {
        return Err(ProductGkrError::MalformedProof);
    }
    let n = 1usize << mu;
    let live_entries = live.map_or(n, |m| m.counts.iter().sum());
    if proof.grinding_nonces.len() != grinding.nonce_count(mu, live_entries) {
        return Err(ProductGkrError::InvalidGrinding);
    }
    let mut nonces = NonceReader::new(&proof.grinding_nonces);

    ch.observe_label(DOMAIN_BATCHED);
    let alpha = nonces.sample_below(ch, grinding.fingerprint_target_for(live_entries))?;
    let beta = ch.sample_f128();

    let (r_pt, claim_l, claim_r) = verify_reduction_in_mode(
        proof.top_lhs,
        proof.top_rhs,
        &proof.layers,
        grinding,
        &mut nonces,
        ch,
        inbox,
        checks,
        products,
    )?;
    let f_eval = inbox.receive(proof.f_eval).map_err(ProductGkrError::Pad)?;
    let g_eval = inbox.receive(proof.g_eval).map_err(ProductGkrError::Pad)?;

    // Input-layer checks at the shared ρ: both reconstructed affinely, sharing
    // the single witness eval (f_eval = g_eval = w(ρ) when f = g = w). With a
    // mask, the leaf's affine form is `w + α·(live⊙s_id) + (β+1)·live + 1`
    // and the σ table is the MASKED `live ⊙ s_σ` — see [`LiveMask`].
    let basis = s_id_basis(mu);
    // s_σ(ρ): verifier-computed when σ is known (not trusting the proof), else
    // the proof's claimed value.
    let s_sigma = match (sigma_opt, live) {
        (Some(sigma), Some(m)) => {
            // Sparse masked evaluation over the live cells only — the same
            // sum the prover computes, exact under XOR addition.
            let (lo, hi) = r_pt.split_at(m.nu);
            let eq_lo = build_eq(lo);
            let eq_hi = build_eq(hi);
            let mut acc = F128::ZERO;
            for (iota, &cnt) in m.counts.iter().enumerate() {
                let base = iota << m.nu;
                let mut s = F128::ZERO;
                for row in 0..cnt {
                    s += eq_lo[row] * F128::new(sigma[base + row] as u64, 0);
                }
                acc += eq_hi[iota] * s;
            }
            acc
        }
        (Some(sigma), None) => {
            let s_id_vec = build_s_id_vec(mu, &basis);
            let s_sig: Vec<F128> = sigma.iter().map(|&sx| s_id_vec[sx]).collect();
            mle_eval(&s_sig, &r_pt)
        }
        (None, _) => proof.s_sigma_eval,
    };
    // The proof carries `s_σ(ρ)` for the deferred verifier, which trusts
    // it. In zero-knowledge mode a verifier that computes it also requires
    // the proof's copy to agree, so that no field of a zero-knowledge proof
    // can be altered in a proof that still verifies (the clear verifier
    // keeps ignoring it).
    if I::PADDED && sigma_opt.is_some() && proof.s_sigma_eval != s_sigma {
        return Err(ProductGkrError::InputMismatch);
    }
    let (lhs_in, rhs_in) = match live {
        None => (
            f_eval.clone() + (alpha * s_id_eval(&basis, &r_pt) + beta),
            g_eval.clone() + (alpha * s_sigma + beta),
        ),
        Some(m) => {
            let lv = m.live_eval(&r_pt);
            let tail = (beta + F128::ONE) * lv + F128::ONE;
            (
                f_eval.clone() + (alpha * m.masked_id_eval(&basis, &r_pt) + tail),
                g_eval.clone() + (alpha * s_sigma + tail),
            )
        }
    };
    check_eq(
        checks,
        &claim_l,
        &lhs_in,
        "product input lhs",
        ProductGkrError::InputMismatch,
    )?;
    check_eq(
        checks,
        &claim_r,
        &rhs_in,
        "product input rhs",
        ProductGkrError::InputMismatch,
    )?;

    observe_evals(ch, &[proof.f_eval, proof.g_eval, s_sigma]);
    debug_assert!(nonces.is_spent());

    Ok(ProductGkrBatchedClaim {
        rho: r_pt,
        f_eval,
        g_eval,
        s_sigma_eval: s_sigma,
    })
}

/// The verifier's cursor over a proof's grinding nonces, in transcript order.
struct NonceReader<'a> {
    nonces: &'a [u64],
    next: usize,
}

impl<'a> NonceReader<'a> {
    fn new(nonces: &'a [u64]) -> Self {
        Self { nonces, next: 0 }
    }

    /// Sample a challenge, checking the next nonce's PoW against `target`
    /// when there is one.
    fn sample_below<C: Challenger>(
        &mut self,
        ch: &mut C,
        target: Option<u64>,
    ) -> Result<F128, ProductGkrError> {
        let Some(target) = target else {
            return Ok(ch.sample_f128());
        };
        let nonce = *self
            .nonces
            .get(self.next)
            .ok_or(ProductGkrError::InvalidGrinding)?;
        self.next += 1;
        ch.verify_pow_below_and_sample_f128(nonce, target)
            .ok_or(ProductGkrError::InvalidGrinding)
    }

    /// Sample a challenge, checking the next nonce's PoW when `bits ≠ 0`.
    fn sample<C: Challenger>(&mut self, ch: &mut C, bits: u32) -> Result<F128, ProductGkrError> {
        if bits == 0 {
            return Ok(ch.sample_f128());
        }
        let nonce = *self
            .nonces
            .get(self.next)
            .ok_or(ProductGkrError::InvalidGrinding)?;
        self.next += 1;
        ch.verify_pow_and_sample_f128(nonce, bits)
            .ok_or(ProductGkrError::InvalidGrinding)
    }

    /// Verifier mirror of [`grind_sample_neq_one`]: checks the PoW nonce when
    /// `bits ≠ 0`, then resamples deterministically if the drawn word is `1`
    /// (probability `2^-128`).
    fn sample_neq_one<C: Challenger>(
        &mut self,
        ch: &mut C,
        bits: u32,
    ) -> Result<F128, ProductGkrError> {
        let mut challenge = self.sample(ch, bits)?;
        while challenge == F128::ONE {
            challenge = ch.sample_f128();
        }
        Ok(challenge)
    }

    /// Sample `n` challenges, checking the next nonce's PoW when `bits ≠ 0`.
    fn sample_vec<C: Challenger>(
        &mut self,
        ch: &mut C,
        bits: u32,
        n: usize,
    ) -> Result<Vec<F128>, ProductGkrError> {
        if bits == 0 {
            return Ok(ch.sample_f128_vec(n));
        }
        let nonce = *self
            .nonces
            .get(self.next)
            .ok_or(ProductGkrError::InvalidGrinding)?;
        self.next += 1;
        ch.verify_pow_and_sample_f128_vec(nonce, bits, n)
            .ok_or(ProductGkrError::InvalidGrinding)
    }

    fn is_spent(&self) -> bool {
        self.next == self.nonces.len()
    }
}

/// Replay both product circuits' layer reductions from their roots: checks
/// the roots agree and are nonzero, and every layer's sumcheck, and returns
/// the final point `ρ` with the LHS and RHS leaf claims there. The caller
/// checks those claims against the leaves it can reconstruct.
///
/// Both entry points run through here — [`verify_batched_core_in_mode`] (the
/// wiring) and [`verify_leaves`] (the tuple bus) — so both reject a zero
/// product ([`ProductGkrError::ZeroProduct`]). That takes the grand
/// products off the dead-row invariant (`circuit.rs`, "What the caller
/// owes", item 5): a committed dead word other than the one that zeroes
/// its leaf multiplies both sides of the wiring by the same factor.
/// The roots are compared and tested for zero in the clear; every layer
/// message goes through `inbox`, each layer's gate test through `checks`,
/// and its two products of boundary values through `products` (left side
/// first).
#[allow(clippy::too_many_arguments)]
fn verify_reduction_in_mode<C, I, S, P>(
    top_lhs: F128,
    top_rhs: F128,
    layers: &[BatchedLayerProof],
    grinding: BatchedGrinding,
    nonces: &mut NonceReader<'_>,
    ch: &mut C,
    inbox: &mut I,
    checks: &mut S,
    products: &mut P,
) -> Result<(Vec<F128>, I::Value, I::Value), ProductGkrError>
where
    C: Challenger,
    I: MsgInbox,
    S: ConstraintSink<I::Value>,
    P: ProductSink<I::Value>,
{
    ch.observe_f128(top_lhs);
    ch.observe_f128(top_rhs);
    if top_lhs != top_rhs {
        return Err(ProductGkrError::ProductMismatch);
    }
    if top_lhs == F128::ZERO {
        return Err(ProductGkrError::ZeroProduct);
    }

    let pad = ProductGkrError::Pad;
    let mut claim_l = I::Value::from_public(top_lhs);
    let mut claim_r = I::Value::from_public(top_rhs);
    let mut r_pt: Vec<F128> = Vec::new();
    for (k, layer) in layers.iter().enumerate() {
        if layer.rounds.len() != k {
            return Err(ProductGkrError::MalformedProof);
        }
        let lambda = nonces.sample(ch, grinding.lambda_bits)?;
        let mut c_run = claim_l + claim_r * lambda;
        let mut r_prime = Vec::with_capacity(k + 1);
        for i in 0..k {
            let (g1_sent, g_inf_sent) = layer.rounds[i];
            let g1 = inbox.receive(g1_sent).map_err(pad)?;
            let g_inf = inbox.receive(g_inf_sent).map_err(pad)?;
            let r_eq = r_pt[i];
            let one_plus_r_eq = F128::ONE + r_eq;
            if one_plus_r_eq.is_zero() {
                return Err(ProductGkrError::LayerCheckFailed);
            }
            let g0 = (c_run + g1.clone() * r_eq) * one_plus_r_eq.inv();
            ch.observe_f128(g1_sent);
            ch.observe_f128(g_inf_sent);
            let rho = nonces.sample_neq_one(ch, grinding.round_bits)?;
            r_prime.push(rho);
            let one_plus_rho = F128::ONE + rho;
            c_run = g0 * one_plus_rho + g1 * rho + g_inf * (rho * one_plus_rho);
        }
        let sent = [layer.vl0, layer.vl1, layer.vr0, layer.vr1];
        let [vl0, vl1, vr0, vr1] = [0, 1, 2, 3].map(|j| inbox.receive(sent[j]));
        let (vl0, vl1, vr0, vr1) = (
            vl0.map_err(pad)?,
            vl1.map_err(pad)?,
            vr0.map_err(pad)?,
            vr1.map_err(pad)?,
        );
        for v in sent {
            ch.observe_f128(v);
        }
        let left = products
            .product(&vl0, &vl1, LAYER_PRODUCT_LABELS[0])
            .map_err(pad)?;
        let right = products
            .product(&vr0, &vr1, LAYER_PRODUCT_LABELS[1])
            .map_err(pad)?;
        let gate = left + right * lambda;
        check_eq(
            checks,
            &c_run,
            &gate,
            "product layer gate",
            ProductGkrError::LayerCheckFailed,
        )?;
        let c_k = nonces.sample_neq_one(ch, grinding.close_bits)?;
        let one_plus_c = F128::ONE + c_k;
        claim_l = vl0 * one_plus_c + vl1 * c_k;
        claim_r = vr0 * one_plus_c + vr1 * c_k;
        r_prime.push(c_k);
        r_pt = r_prime;
    }
    Ok((r_pt, claim_l, claim_r))
}

// ---------------------------------------------------------------------------
// Grand products over caller-built leaves
// ---------------------------------------------------------------------------

const DOMAIN_LEAVES: &[u8] = b"flock-product-gkr-leaves-v0";

/// One side of a [`prove_leaves`] equality: `lens.len()` groups of `rows`
/// entries (both powers of two), group `g` holding real leaves on its first
/// `lens[g]` entries and an implicit 1 everywhere after. `buf` has
/// `lens.len() · rows` entries; those past a group's prefix are never read.
/// The prover returns `buf` to the scratch pool and, in zero-knowledge mode,
/// wipes the prefixes only: the builder must leave the entries past a prefix
/// unwritten.
pub struct ProductLeaves {
    pub buf: Vec<F128>,
    pub lens: Vec<usize>,
    pub rows: usize,
}

/// A [`prove_leaves`] transcript: both roots and the shared layer
/// reductions. The final leaf claims are not sent — the verifier derives
/// them from the last layer and checks them against its own reconstruction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductGkrLeavesProof {
    pub top_lhs: F128,
    pub top_rhs: F128,
    pub layers: Vec<BatchedLayerProof>,
    /// PoW witnesses in transcript order: per layer its lambda, round and
    /// closing challenges.
    pub grinding_nonces: Vec<u64>,
}

/// Where [`prove_leaves`] / [`verify_leaves`] land: the point `ρ` (row bits
/// low, group bits high) and each side's leaf MLE there (affine forms in the
/// pads in zero-knowledge mode).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductLeavesClaim<V = F128> {
    pub rho: Vec<F128>,
    pub lhs: V,
    pub rhs: V,
}

fn layer_nonce_count(grinding: BatchedGrinding, mu: usize) -> usize {
    mu * usize::from(grinding.lambda_bits != 0)
        + (mu * mu.saturating_sub(1) / 2) * usize::from(grinding.round_bits != 0)
        + mu * usize::from(grinding.close_bits != 0)
}

/// Prove `∏ lhs = ∏ rhs` over leaves the caller built (after sampling the
/// challenges they depend on), reducing both sides to one point. The two
/// sides must share their grouping; their live prefixes may differ.
pub fn prove_leaves<C: Challenger>(
    lhs: ProductLeaves,
    rhs: ProductLeaves,
    grinding: BatchedGrinding,
    ch: &mut C,
) -> (ProductGkrLeavesProof, ProductLeavesClaim) {
    prove_leaves_impl(lhs, rhs, grinding, &mut Outbox::clear(), ch)
}

/// [`prove_leaves`] in zero-knowledge mode: every round element and every
/// layer's four boundary values are sent as `m + h` with the next pads of
/// `pads` ([`leaves_pad_count`] of them, in transcript order); the roots
/// stay in the clear. The returned claim holds the true leaf values; the
/// third output is the unpadded messages in pad order.
pub fn prove_leaves_zk<C: Challenger>(
    lhs: ProductLeaves,
    rhs: ProductLeaves,
    grinding: BatchedGrinding,
    pads: &mut PadStream<'_>,
    ch: &mut C,
) -> Result<(ProductGkrLeavesProof, ProductLeavesClaim, Vec<F128>), ZkError> {
    let mut out = Outbox::padded(pads);
    let (proof, claim) = prove_leaves_outbox(lhs, rhs, grinding, &mut out, ch)?;
    Ok((proof, claim, out.into_unmasked()))
}

/// [`prove_leaves`] through `out`, after checking that it holds the
/// transcript's pads.
pub(crate) fn prove_leaves_outbox<C: Challenger>(
    lhs: ProductLeaves,
    rhs: ProductLeaves,
    grinding: BatchedGrinding,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> Result<(ProductGkrLeavesProof, ProductLeavesClaim), ZkError> {
    let n = lhs.rows * lhs.lens.len();
    ensure_pads(out, leaves_pad_count(n.trailing_zeros() as usize))?;
    Ok(prove_leaves_impl(lhs, rhs, grinding, out, ch))
}

fn prove_leaves_impl<C: Challenger>(
    lhs: ProductLeaves,
    rhs: ProductLeaves,
    grinding: BatchedGrinding,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> (ProductGkrLeavesProof, ProductLeavesClaim) {
    assert_eq!((lhs.rows, lhs.lens.len()), (rhs.rows, rhs.lens.len()));
    let n = lhs.rows * lhs.lens.len();
    assert!(n.is_power_of_two() && n >= 2, "need N = 2^μ ≥ 2");
    assert!(lhs.rows.is_power_of_two());
    for side in [&lhs, &rhs] {
        assert!(side.buf.len() >= n && side.lens.iter().all(|&l| l <= side.rows));
    }
    let mu = n.trailing_zeros() as usize;
    let mut t = Instant::now();
    ch.observe_label(DOMAIN_LEAVES);
    let mut grinding_nonces = Vec::with_capacity(layer_nonce_count(grinding, mu));
    let gvec = |s: ProductLeaves| GVec {
        buf: s.buf,
        lens: s.lens,
        rows: s.rows,
    };
    let r = reduce_grouped(
        gvec(lhs),
        gvec(rhs),
        mu,
        grinding,
        &mut grinding_nonces,
        out,
        ch,
        &mut t,
    );
    (
        ProductGkrLeavesProof {
            top_lhs: r.top_lhs,
            top_rhs: r.top_rhs,
            layers: r.layers,
            grinding_nonces,
        },
        ProductLeavesClaim {
            rho: r.rho,
            lhs: r.claim_l,
            rhs: r.claim_r,
        },
    )
}

/// Verify a [`prove_leaves`] transcript over `2^mu` leaves per side. Returns
/// the point and the leaf claims the caller must check.
pub fn verify_leaves<C: Challenger>(
    mu: usize,
    proof: &ProductGkrLeavesProof,
    grinding: BatchedGrinding,
    ch: &mut C,
) -> Result<ProductLeavesClaim, ProductGkrError> {
    verify_leaves_in_mode(
        mu,
        proof,
        grinding,
        ch,
        &mut ClearInbox,
        &mut ClearChecks,
        &mut ClearProducts,
    )
}

/// [`verify_leaves`] in either mode (see [`verify_batched_with_sigma_in_mode`]
/// for the roles of `inbox`, `checks` and `products`). Pads are taken per
/// layer: its round elements, then its four boundary values.
pub fn verify_leaves_in_mode<C, I, S, P>(
    mu: usize,
    proof: &ProductGkrLeavesProof,
    grinding: BatchedGrinding,
    ch: &mut C,
    inbox: &mut I,
    checks: &mut S,
    products: &mut P,
) -> Result<ProductLeavesClaim<I::Value>, ProductGkrError>
where
    C: Challenger,
    I: MsgInbox,
    S: ConstraintSink<I::Value>,
    P: ProductSink<I::Value>,
{
    if proof.layers.len() != mu {
        return Err(ProductGkrError::MalformedProof);
    }
    if proof.grinding_nonces.len() != layer_nonce_count(grinding, mu) {
        return Err(ProductGkrError::InvalidGrinding);
    }
    let mut nonces = NonceReader::new(&proof.grinding_nonces);
    ch.observe_label(DOMAIN_LEAVES);
    let (rho, lhs, rhs) = verify_reduction_in_mode(
        proof.top_lhs,
        proof.top_rhs,
        &proof.layers,
        grinding,
        &mut nonces,
        ch,
        inbox,
        checks,
        products,
    )?;
    debug_assert!(nonces.is_spent());
    Ok(ProductLeavesClaim { rho, lhs, rhs })
}

// ---------------------------------------------------------------------------
// Dual-fingerprint (4-tree shared-point) zero-knowledge product GKR
// ---------------------------------------------------------------------------

/// A dual-fingerprint [`prove_leaves_dual_zk`] transcript: both root pairs and
/// the shared per-layer reductions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductGkrLeavesProofZk {
    pub top_lhs: F128,
    pub top_rhs: F128,
    pub top_lhs2: F128,
    pub top_rhs2: F128,
    pub top_inv: F128,
    pub top_inv2: F128,
    pub layers: Vec<DualBatchedLayerProof>,
    pub grinding_nonces: Vec<u64>,
}

/// Output claims of [`prove_leaves_dual_outbox`] / [`verify_leaves_dual_in_mode`]
/// at the single shared point `ρ`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductLeavesDualClaim<V = F128> {
    pub rho: Vec<F128>,
    pub lhs: V,
    pub rhs: V,
    pub lhs2: V,
    pub rhs2: V,
}

struct DualGroupedReduction {
    top_lhs: F128,
    top_rhs: F128,
    top_lhs2: F128,
    top_rhs2: F128,
    top_inv: F128,
    top_inv2: F128,
    layers: Vec<DualBatchedLayerProof>,
    rho: Vec<F128>,
    claim_l0: F128,
    claim_r0: F128,
    claim_l1: F128,
    claim_r1: F128,
}

/// Fold four grouped views into caller-owned destination buffers (`dst_bufs`,
/// `dst_lens`), avoiding per-round allocations, wipes, and `munmap` shootdowns.
fn gv_fold4_into(
    vs: [&GView<'_>; 4],
    rho: F128,
    dst_bufs: &mut [Vec<F128>; 4],
    dst_lens: &mut [Vec<usize>; 4],
) -> usize {
    let rows = vs[0].rows;
    let one_minus = F128::ONE + rho;
    if rows >= 2 {
        let rows_out = rows / 2;
        let ng = vs[0].lens.len();
        for j in 0..4 {
            dst_lens[j].clear();
            dst_lens[j].extend(vs[j].lens.iter().map(|l| l.div_ceil(2)));
            debug_assert!(dst_bufs[j].len() >= ng * rows_out);
        }
        let body = |j: usize, g: usize, out: &mut [F128]| {
            let len = vs[j].lens[g];
            let full = len / 2;
            let src = &vs[j].buf[g * rows..g * rows + len];
            for i in 0..full {
                out[i] = src[2 * i] * one_minus + src[2 * i + 1] * rho;
            }
            if len % 2 == 1 {
                out[full] = src[len - 1] * one_minus + rho;
            }
        };
        let work: usize = (0..4).map(|j| dst_lens[j].iter().sum::<usize>()).sum();
        if work >= par_threshold() {
            const CH: usize = 1 << 14;
            dst_bufs.par_iter_mut().enumerate().for_each(|(j, buf)| {
                buf[..ng * rows_out]
                    .par_chunks_mut(rows_out)
                    .enumerate()
                    .for_each(|(g, out)| {
                        let len = vs[j].lens[g];
                        let full = len / 2;
                        let src = &vs[j].buf[g * rows..g * rows + len];
                        out[..full]
                            .par_chunks_mut(CH)
                            .enumerate()
                            .for_each(|(ci, oc)| {
                                let base = ci * CH;
                                fold_pairs(src, base, oc, rho);
                            });
                        if len % 2 == 1 {
                            out[full] = src[len - 1] * one_minus + rho;
                        }
                    });
            });
        } else {
            for (j, buf) in dst_bufs.iter_mut().enumerate() {
                for (g, out) in buf[..ng * rows_out].chunks_mut(rows_out).enumerate() {
                    body(j, g, out);
                }
            }
        }
        rows_out
    } else {
        let gh = vs[0].lens.len() / 2;
        for j in 0..4 {
            dst_lens[j].clear();
            dst_lens[j].reserve(gh);
            debug_assert!(dst_bufs[j].len() >= gh);
            for g in 0..gh {
                if vs[j].lens[2 * g] == 0 && vs[j].lens[2 * g + 1] == 0 {
                    dst_lens[j].push(0);
                } else {
                    dst_bufs[j][g] = vs[j].val(2 * g) * one_minus + vs[j].val(2 * g + 1) * rho;
                    dst_lens[j].push(1);
                }
            }
        }
        1
    }
}

/// Build internal product layers `1..mu` (excluding the leaf layer `0` and the
/// single-element root layer `mu`) plus the root scalar `V_mu(0)`.
fn build_upper_layers(leaf: &GVec, mu: usize) -> (Vec<GVec>, F128) {
    if mu == 1 {
        let top = gv_build_prev(leaf);
        let root = top.val(0);
        top.give();
        return (Vec::new(), root);
    }
    build_upper_from_layer1(gv_build_prev(leaf), mu)
}

/// Build internal product layers `1..mu` and root scalar starting from an
/// already-built `layer_1` (`mu >= 2`).
fn build_upper_from_layer1(lay1: GVec, mu: usize) -> (Vec<GVec>, F128) {
    debug_assert!(mu >= 2);
    let mut upper = Vec::with_capacity(mu - 1);
    upper.push(lay1);
    for d in 1..(mu - 1) {
        upper.push(gv_build_prev(&upper[d - 1]));
    }
    let top = gv_build_prev(upper.last().expect("mu >= 2"));
    let root = top.val(0);
    top.give();
    (upper, root)
}

fn eq_prefix_sums(eq: &SplitEqGhash) -> (Vec<F128>, Vec<F128>) {
    let mut plo = Vec::with_capacity(eq.lo.len() + 1);
    plo.push(F128::ZERO);
    for &e in &eq.lo {
        let last = *plo.last().unwrap();
        plo.push(last + e);
    }
    let mut phi = Vec::with_capacity(eq.hi.len() + 1);
    phi.push(F128::ZERO);
    for &e in &eq.hi {
        let last = *phi.last().unwrap();
        phi.push(last + e);
    }
    (plo, phi)
}

/// Fold a 2-element grouped view (`lens.len() * rows == 2`) directly to its
/// single folded scalar at `rho`, avoiding final-round buffer writes and swaps.
#[inline]
fn gv_fold_last_one(v: &GView<'_>, rho: F128) -> F128 {
    debug_assert_eq!(v.lens.len() * v.rows, 2);
    let one_minus = F128::ONE + rho;
    if v.rows == 2 {
        match v.lens[0] {
            0 => F128::ONE,
            1 => v.buf[0] * one_minus + rho,
            _ => v.buf[0] * one_minus + v.buf[1] * rho,
        }
    } else if v.lens[0] == 0 && v.lens[1] == 0 {
        F128::ONE
    } else {
        v.val(0) * one_minus + v.val(1) * rho
    }
}

/// Accumulate next-round message sums over `[vec_end, run_end)` from freshly
/// folded chunk slices `out_a` and `out_b` (each starting at group output index
/// `out_chunk_base`). Exploits `(1 + 1) = 0` in characteristic 2 when one
/// partner lies past its live prefix (`v_inf = 0` and `v_one` reduces to the
/// other partner's odd element).
#[inline]
#[allow(clippy::too_many_arguments)]
fn accum_folded_tail(
    out_a: &[F128],
    out_len_a: usize,
    out_b: &[F128],
    out_len_b: usize,
    out_chunk_base: usize,
    vec_end: usize,
    eq_lo_slice: &[F128],
) -> (F256Unreduced, F256Unreduced) {
    let mut p1 = F256Unreduced::ZERO;
    let mut pi = F256Unreduced::ZERO;
    if 2 * vec_end >= out_len_b {
        for (idx, &el) in eq_lo_slice.iter().enumerate() {
            let r1 = 2 * (vec_end + idx) + 1;
            let a1 = if r1 < out_len_a {
                out_a[r1 - out_chunk_base]
            } else {
                F128::ONE
            };
            p1 ^= el.mul_unreduced(a1);
        }
    } else if 2 * vec_end >= out_len_a {
        for (idx, &el) in eq_lo_slice.iter().enumerate() {
            let r1 = 2 * (vec_end + idx) + 1;
            let b1 = if r1 < out_len_b {
                out_b[r1 - out_chunk_base]
            } else {
                F128::ONE
            };
            p1 ^= el.mul_unreduced(b1);
        }
    } else {
        for (idx, &el) in eq_lo_slice.iter().enumerate() {
            let t = vec_end + idx;
            let (r0, r1) = (2 * t, 2 * t + 1);
            let a0 = if r0 < out_len_a { out_a[r0 - out_chunk_base] } else { F128::ONE };
            let a1 = if r1 < out_len_a { out_a[r1 - out_chunk_base] } else { F128::ONE };
            let b0 = if r0 < out_len_b { out_b[r0 - out_chunk_base] } else { F128::ONE };
            let b1 = if r1 < out_len_b { out_b[r1 - out_chunk_base] } else { F128::ONE };
            p1 ^= el.mul_unreduced(a1 * b1);
            pi ^= el.mul_unreduced((a0 + a1) * (b0 + b1));
        }
    }
    (p1, pi)
}

/// Fold `(s_a, s_b)` over next-round pair sub-range `[ta, tb)` (`tb <= lp_pair`)
/// into `out_a[0 .. 2*(tb - ta)]` and `out_b[0 .. 2*(tb - ta)]` while computing
/// the next-round eq-weighted sums `(G(1), G(∞))` for this pair in one pass.
#[allow(clippy::too_many_arguments)]
fn fold_pair_and_msg_chunk(
    s_a: &[F128],
    s_b: &[F128],
    out_a: &mut [F128],
    out_b: &mut [F128],
    ta: usize,
    tb: usize,
    g_pair_base: usize,
    rho: F128,
    eq: &SplitEqGhash,
) -> (F128, F128) {
    if ta >= tb {
        return (F128::ZERO, F128::ZERO);
    }
    let (lo, hi) = (&eq.lo, &eq.hi);
    let bsz = lo.len();
    let (bmask, bshift) = (bsz - 1, bsz.trailing_zeros() as usize);
    let one_minus = F128::ONE + rho;
    let (len_a, len_b) = (s_a.len(), s_b.len());
    let (out_len_a, out_len_b) = (len_a.div_ceil(2), len_b.div_ceil(2));
    let full4 = len_a.min(len_b) / 4;
    let out_chunk_base = 2 * ta;

    let fold_rem = |src: &[F128], out_chunk: &mut [F128], out_start: usize, out_end: usize| {
        let len = src.len();
        let end = out_end.min(len.div_ceil(2));
        if out_start >= end {
            return;
        }
        let full2 = len / 2;
        let pair_end = end.min(full2);
        if out_start < pair_end {
            fold_pairs(
                src,
                out_start,
                &mut out_chunk[out_start - out_chunk_base..pair_end - out_chunk_base],
                rho,
            );
        }
        if len % 2 == 1 && full2 >= out_start && full2 < end {
            out_chunk[full2 - out_chunk_base] = src[len - 1] * one_minus + rho;
        }
    };

    let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
    let mut x = ta;
    while x < tb {
        let flat = g_pair_base + x;
        let l0 = flat & bmask;
        let run_end = tb.min(x + (bsz - l0));
        let vec_end = run_end.min(full4).max(x);
        let n = vec_end - x;
        let (mut p1, mut pi) = if n > 0 {
            let o_lo = 2 * (x - ta);
            let o_hi = 2 * (vec_end - ta);
            crate::zerocheck::multilinear::fold_and_message_run(
                &s_a[4 * x..4 * vec_end],
                &s_b[4 * x..4 * vec_end],
                &mut out_a[o_lo..o_hi],
                &mut out_b[o_lo..o_hi],
                rho,
                &lo[l0..l0 + n],
                false,
            )
        } else {
            (F256Unreduced::ZERO, F256Unreduced::ZERO)
        };
        if vec_end < run_end {
            fold_rem(s_a, out_a, 2 * vec_end, 2 * run_end);
            fold_rem(s_b, out_b, 2 * vec_end, 2 * run_end);
            let (e1, ei) = accum_folded_tail(
                out_a,
                out_len_a,
                out_b,
                out_len_b,
                out_chunk_base,
                vec_end,
                &lo[l0 + n..l0 + (run_end - x)],
            );
            p1 ^= e1;
            pi ^= ei;
        }
        let eh = hi[flat >> bshift];
        g_one += eh * p1.reduce();
        g_inf += eh * pi.reduce();
        x = run_end;
    }
    (g_one, g_inf)
}

/// Combined round message over all eight grouped views of a dual reduction
/// (`weights = [1, lam_r0, lam_l1, lam_r1]`), sharing one `eq` traversal and
/// one parallel dispatch.
fn gv_message_dual(
    v0: [&GView<'_>; 4],
    v1: [&GView<'_>; 4],
    weights: [F128; 4],
    eq: &SplitEqGhash,
    plo: &[F128],
    phi: &[F128],
) -> (F128, F128) {
    let rows = v0[0].rows;
    if rows < 2 {
        let m0 = gv_message_weighted(v0, weights[0], weights[1], eq, plo, phi);
        let m1 = gv_message_weighted(v1, weights[2], weights[3], eq, plo, phi);
        return (m0.0 + m1.0, m0.1 + m1.1);
    }
    let (lo, hi) = (&eq.lo, &eq.hi);
    let ng = v0[0].lens.len();
    let pr = rows / 2;
    let bsz = lo.len();
    let (bmask, bshift) = (bsz - 1, bsz.trailing_zeros() as usize);
    let pairs: [(&GView<'_>, &GView<'_>, F128); 4] = [
        (v0[0], v0[1], weights[0]),
        (v0[2], v0[3], weights[1]),
        (v1[0], v1[1], weights[2]),
        (v1[2], v1[3], weights[3]),
    ];

    let pair_range = |va: &GView<'_>, vb: &GView<'_>, g: usize, a: usize, b: usize| -> (F128, F128) {
        if a >= b {
            return (F128::ZERO, F128::ZERO);
        }
        let sa = &va.buf[g * rows..g * rows + va.lens[g]];
        let sb = &vb.buf[g * rows..g * rows + vb.lens[g]];
        let full = sa.len().min(sb.len()) / 2;
        #[inline]
        fn rd(s: &[F128], r: usize) -> F128 {
            if r < s.len() { s[r] } else { F128::ONE }
        }
        let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
        let mut x = a;
        while x < b {
            let flat = g * pr + x;
            let l0 = flat & bmask;
            let run_end = b.min(x + (bsz - l0));
            let vec_end = run_end.min(full).max(x);
            let n = vec_end - x;
            let (mut p1, mut pi) = if n > 0 {
                crate::zerocheck::multilinear::pair_message_run(
                    &sa[2 * x..2 * vec_end],
                    &sb[2 * x..2 * vec_end],
                    &lo[l0..l0 + n],
                )
            } else {
                (F256Unreduced::ZERO, F256Unreduced::ZERO)
            };
            for xx in vec_end..run_end {
                let (r0, r1) = (2 * xx, 2 * xx + 1);
                let (a0, a1) = (rd(sa, r0), rd(sa, r1));
                let (b0, b1) = (rd(sb, r0), rd(sb, r1));
                let el = lo[(g * pr + xx) & bmask];
                p1 ^= el.mul_unreduced(a1 * b1);
                pi ^= el.mul_unreduced((a0 + a1) * (b0 + b1));
            }
            let eh = hi[flat >> bshift];
            g_one += eh * p1.reduce();
            g_inf += eh * pi.reduce();
            x = run_end;
        }
        (g_one, g_inf)
    };

    let group_lps = |g: usize| -> [usize; 4] {
        from_fn(|p| {
            let (va, vb, _) = pairs[p];
            va.lens[g].max(vb.lens[g]).div_ceil(2).min(pr)
        })
    };

    let work: usize = (0..ng)
        .map(|g| {
            let lps = group_lps(g);
            lps.iter().sum::<usize>()
        })
        .sum();

    if work >= par_threshold() {
        const CH: usize = 1 << 14;
        (0..ng)
            .into_par_iter()
            .map(|g| {
                let lps = group_lps(g);
                let lp_max = *lps.iter().max().unwrap();
                let (mut g_one, g_inf) = (0..lp_max.div_ceil(CH))
                    .into_par_iter()
                    .map(|ci| {
                        let a = ci * CH;
                        let b = ((ci + 1) * CH).min(lp_max);
                        let (mut o, mut inf) = (F128::ZERO, F128::ZERO);
                        for p in 0..4 {
                            let (va, vb, w) = pairs[p];
                            let (po, pi) = pair_range(va, vb, g, a, b.min(lps[p]));
                            o += w * po;
                            inf += w * pi;
                        }
                        (o, inf)
                    })
                    .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d));
                for p in 0..4 {
                    let mass = range_eq_sum(lo, hi, plo, phi, g * pr + lps[p], (g + 1) * pr);
                    g_one += pairs[p].2 * mass;
                }
                (g_one, g_inf)
            })
            .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d))
    } else {
        let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
        for g in 0..ng {
            let lps = group_lps(g);
            for p in 0..4 {
                let (va, vb, w) = pairs[p];
                let (po, pi) = pair_range(va, vb, g, 0, lps[p]);
                let mass = range_eq_sum(lo, hi, plo, phi, g * pr + lps[p], (g + 1) * pr);
                g_one += w * (po + mass);
                g_inf += w * pi;
            }
        }
        (g_one, g_inf)
    }
}

/// Fold all eight grouped views of a dual reduction at `rho` into `dst0` and
/// `dst1` while simultaneously computing the next round's combined `(G(1), G(∞))`
/// message in one pass.
#[allow(clippy::too_many_arguments)]
fn gv_fold_and_message_dual(
    v0: [&GView<'_>; 4],
    v1: [&GView<'_>; 4],
    rho: F128,
    weights: [F128; 4],
    eq: &SplitEqGhash,
    plo: &[F128],
    phi: &[F128],
    dst0: &mut [Vec<F128>; 4],
    lens0_out: &mut [Vec<usize>; 4],
    dst1: &mut [Vec<F128>; 4],
    lens1_out: &mut [Vec<usize>; 4],
) -> (usize, (F128, F128)) {
    let rows = v0[0].rows;
    if rows < 4 {
        let r0 = gv_fold4_into(v0, rho, dst0, lens0_out);
        let r1 = gv_fold4_into(v1, rho, dst1, lens1_out);
        debug_assert_eq!(r0, r1);
        let ng_out = lens0_out[0].len();
        let fv0: [GView<'_>; 4] = from_fn(|j| GView {
            buf: &dst0[j][..ng_out * r0],
            lens: lens0_out[j].clone(),
            rows: r0,
        });
        let fv1: [GView<'_>; 4] = from_fn(|j| GView {
            buf: &dst1[j][..ng_out * r0],
            lens: lens1_out[j].clone(),
            rows: r0,
        });
        let msg = gv_message_dual(
            [&fv0[0], &fv0[1], &fv0[2], &fv0[3]],
            [&fv1[0], &fv1[1], &fv1[2], &fv1[3]],
            weights,
            eq,
            plo,
            phi,
        );
        return (r0, msg);
    }

    let rows_out = rows / 2;
    let pr_next = rows_out / 2;
    let ng = v0[0].lens.len();
    for j in 0..4 {
        lens0_out[j].clear();
        lens0_out[j].extend(v0[j].lens.iter().map(|l| l.div_ceil(2)));
        debug_assert!(dst0[j].len() >= ng * rows_out);
        lens1_out[j].clear();
        lens1_out[j].extend(v1[j].lens.iter().map(|l| l.div_ceil(2)));
        debug_assert!(dst1[j].len() >= ng * rows_out);
    }

    let (lo, hi) = (&eq.lo, &eq.hi);
    let group_lps = |g: usize| -> [usize; 4] {
        [
            lens0_out[0][g].max(lens0_out[1][g]).div_ceil(2).min(pr_next),
            lens0_out[2][g].max(lens0_out[3][g]).div_ceil(2).min(pr_next),
            lens1_out[0][g].max(lens1_out[1][g]).div_ceil(2).min(pr_next),
            lens1_out[2][g].max(lens1_out[3][g]).div_ceil(2).min(pr_next),
        ]
    };
    let work: usize = (0..4)
        .map(|j| lens0_out[j].iter().sum::<usize>() + lens1_out[j].iter().sum::<usize>())
        .sum();

    let [d0_0, d0_1, d0_2, d0_3] = dst0;
    let [d1_0, d1_1, d1_2, d1_3] = dst1;

    let msg = if work >= par_threshold() {
        const CH_NEXT: usize = 1 << 13;
        d0_0[..ng * rows_out]
            .par_chunks_mut(rows_out)
            .zip(d0_1[..ng * rows_out].par_chunks_mut(rows_out))
            .zip(d0_2[..ng * rows_out].par_chunks_mut(rows_out))
            .zip(d0_3[..ng * rows_out].par_chunks_mut(rows_out))
            .zip(d1_0[..ng * rows_out].par_chunks_mut(rows_out))
            .zip(d1_1[..ng * rows_out].par_chunks_mut(rows_out))
            .zip(d1_2[..ng * rows_out].par_chunks_mut(rows_out))
            .zip(d1_3[..ng * rows_out].par_chunks_mut(rows_out))
            .enumerate()
            .map(|(g, (((((((o00, o01), o02), o03), o10), o11), o12), o13))| {
                let lps = group_lps(g);
                let lp_max = *lps.iter().max().unwrap();
                let out_cap = 2 * lp_max;
                let s00 = &v0[0].buf[g * rows..g * rows + v0[0].lens[g]];
                let s01 = &v0[1].buf[g * rows..g * rows + v0[1].lens[g]];
                let s02 = &v0[2].buf[g * rows..g * rows + v0[2].lens[g]];
                let s03 = &v0[3].buf[g * rows..g * rows + v0[3].lens[g]];
                let s10 = &v1[0].buf[g * rows..g * rows + v1[0].lens[g]];
                let s11 = &v1[1].buf[g * rows..g * rows + v1[1].lens[g]];
                let s12 = &v1[2].buf[g * rows..g * rows + v1[2].lens[g]];
                let s13 = &v1[3].buf[g * rows..g * rows + v1[3].lens[g]];

                let (mut g_one, g_inf) = if out_cap == 0 {
                    (F128::ZERO, F128::ZERO)
                } else {
                    o00[..out_cap]
                        .par_chunks_mut(2 * CH_NEXT)
                        .zip(o01[..out_cap].par_chunks_mut(2 * CH_NEXT))
                        .zip(o02[..out_cap].par_chunks_mut(2 * CH_NEXT))
                        .zip(o03[..out_cap].par_chunks_mut(2 * CH_NEXT))
                        .zip(o10[..out_cap].par_chunks_mut(2 * CH_NEXT))
                        .zip(o11[..out_cap].par_chunks_mut(2 * CH_NEXT))
                        .zip(o12[..out_cap].par_chunks_mut(2 * CH_NEXT))
                        .zip(o13[..out_cap].par_chunks_mut(2 * CH_NEXT))
                        .enumerate()
                        .map(|(ci, (((((((c00, c01), c02), c03), c10), c11), c12), c13))| {
                            let ta = ci * CH_NEXT;
                            let tb = ta + c00.len() / 2;
                            let g_base = g * pr_next;
                            let (mut o, mut inf) = (F128::ZERO, F128::ZERO);
                            let run_p = |sa: &[F128],
                                         sb: &[F128],
                                         ca: &mut [F128],
                                         cb: &mut [F128],
                                         lp: usize,
                                         w: F128,
                                         o: &mut F128,
                                         inf: &mut F128| {
                                let tb_p = tb.min(lp);
                                if ta < tb_p {
                                    let len_slice = 2 * (tb_p - ta);
                                    let (po, pi) = fold_pair_and_msg_chunk(
                                        sa,
                                        sb,
                                        &mut ca[..len_slice],
                                        &mut cb[..len_slice],
                                        ta,
                                        tb_p,
                                        g_base,
                                        rho,
                                        eq,
                                    );
                                    *o += w * po;
                                    *inf += w * pi;
                                }
                            };
                            run_p(s00, s01, c00, c01, lps[0], weights[0], &mut o, &mut inf);
                            run_p(s02, s03, c02, c03, lps[1], weights[1], &mut o, &mut inf);
                            run_p(s10, s11, c10, c11, lps[2], weights[2], &mut o, &mut inf);
                            run_p(s12, s13, c12, c13, lps[3], weights[3], &mut o, &mut inf);
                            (o, inf)
                        })
                        .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d))
                };
                for p in 0..4 {
                    let mass = range_eq_sum(lo, hi, plo, phi, g * pr_next + lps[p], (g + 1) * pr_next);
                    g_one += weights[p] * mass;
                }
                (g_one, g_inf)
            })
            .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d))
    } else {
        let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
        for g in 0..ng {
            let lps = group_lps(g);
            let g_base = g * pr_next;
            let s00 = &v0[0].buf[g * rows..g * rows + v0[0].lens[g]];
            let s01 = &v0[1].buf[g * rows..g * rows + v0[1].lens[g]];
            let s02 = &v0[2].buf[g * rows..g * rows + v0[2].lens[g]];
            let s03 = &v0[3].buf[g * rows..g * rows + v0[3].lens[g]];
            let s10 = &v1[0].buf[g * rows..g * rows + v1[0].lens[g]];
            let s11 = &v1[1].buf[g * rows..g * rows + v1[1].lens[g]];
            let s12 = &v1[2].buf[g * rows..g * rows + v1[2].lens[g]];
            let s13 = &v1[3].buf[g * rows..g * rows + v1[3].lens[g]];
            let r_out = g * rows_out..(g + 1) * rows_out;

            let (po0, pi0) = fold_pair_and_msg_chunk(
                s00, s01, &mut d0_0[r_out.clone()][..2 * lps[0]], &mut d0_1[r_out.clone()][..2 * lps[0]],
                0, lps[0], g_base, rho, eq,
            );
            let (po1, pi1) = fold_pair_and_msg_chunk(
                s02, s03, &mut d0_2[r_out.clone()][..2 * lps[1]], &mut d0_3[r_out.clone()][..2 * lps[1]],
                0, lps[1], g_base, rho, eq,
            );
            let (po2, pi2) = fold_pair_and_msg_chunk(
                s10, s11, &mut d1_0[r_out.clone()][..2 * lps[2]], &mut d1_1[r_out.clone()][..2 * lps[2]],
                0, lps[2], g_base, rho, eq,
            );
            let (po3, pi3) = fold_pair_and_msg_chunk(
                s12, s13, &mut d1_2[r_out.clone()][..2 * lps[3]], &mut d1_3[r_out][..2 * lps[3]],
                0, lps[3], g_base, rho, eq,
            );
            for (p, (po, pi)) in [(po0, pi0), (po1, pi1), (po2, pi2), (po3, pi3)].into_iter().enumerate() {
                let mass = range_eq_sum(lo, hi, plo, phi, g_base + lps[p], (g + 1) * pr_next);
                g_one += weights[p] * (po + mass);
                g_inf += weights[p] * pi;
            }
        }
        (g_one, g_inf)
    };

    (rows_out, msg)
}

/// On-the-fly evaluator for the four dual-fingerprint leaf vectors
/// `w[x] + α_b·tag(x) + β_b` and `w[x] + α_b·tag(σ(x)) + β_b` (`b ∈ {0, 1}`),
/// avoiding materialization of `4 · 2^mu` `F128` leaf elements in RAM.
struct VirtualDualLeaves<'a> {
    w_buf: Vec<F128>,
    live_sigma: &'a [Vec<usize>],
    counts: &'a [usize],
    rows: usize,
    alpha0: F128,
    beta0: F128,
    alpha1: F128,
    beta1: F128,
    alpha0_low: [F128; 256],
    alpha1_low: [F128; 256],
}

impl<'a> VirtualDualLeaves<'a> {
    fn new(
        w_buf: Vec<F128>,
        live_sigma: &'a [Vec<usize>],
        counts: &'a [usize],
        rows: usize,
        alpha0: F128,
        beta0: F128,
        alpha1: F128,
        beta1: F128,
    ) -> Self {
        let alpha0_low = from_fn(|i| alpha0 * F128::new(i as u64, 0));
        let alpha1_low = from_fn(|i| alpha1 * F128::new(i as u64, 0));
        Self {
            w_buf,
            live_sigma,
            counts,
            rows,
            alpha0,
            beta0,
            alpha1,
            beta1,
            alpha0_low,
            alpha1_low,
        }
    }

    #[inline(always)]
    fn eval_one(&self, x: usize, sx: usize) -> [F128; 4] {
        let wx = self.w_buf[x];
        let tx = F128::new(x as u64, 0);
        let tsx = F128::new(sx as u64, 0);
        [
            wx + self.alpha0 * tx + self.beta0,
            wx + self.alpha0 * tsx + self.beta0,
            wx + self.alpha1 * tx + self.beta1,
            wx + self.alpha1 * tsx + self.beta1,
        ]
    }

    /// Fill `len` (`<= 256`) virtual leaf tuples `[l0, r0, l1, r1]` starting at
    /// leaf index `x_start` and sigma slice `sig[..len]`.
    #[inline]
    fn fill_tile(
        &self,
        x_start: usize,
        sig: &[usize],
        l0: &mut [F128],
        r0: &mut [F128],
        l1: &mut [F128],
        r1: &mut [F128],
    ) {
        let len = sig.len();
        debug_assert!(len <= 256);
        let w = &self.w_buf[x_start..x_start + len];
        if (x_start & 255) == 0 {
            let t_base = F128::new(x_start as u64, 0);
            let base_l0 = self.alpha0 * t_base + self.beta0;
            let base_l1 = self.alpha1 * t_base + self.beta1;
            for i in 0..len {
                let wx = w[i];
                let tsx = F128::new(sig[i] as u64, 0);
                l0[i] = wx + base_l0 + self.alpha0_low[i];
                r0[i] = wx + self.alpha0 * tsx + self.beta0;
                l1[i] = wx + base_l1 + self.alpha1_low[i];
                r1[i] = wx + self.alpha1 * tsx + self.beta1;
            }
        } else {
            for i in 0..len {
                let [vl0, vr0, vl1, vr1] = self.eval_one(x_start + i, sig[i]);
                l0[i] = vl0;
                r0[i] = vr0;
                l1[i] = vl1;
                r1[i] = vr1;
            }
        }
    }

    /// Layers `1..=levels + 1` of all four product trees in one pass over
    /// `(w_buf, live_sigma)` ([`build_layers_fused`]); same values as
    /// [`Self::build_layer1`] followed by `levels` calls of [`gv_build_prev`].
    /// Needs a power-of-two leaf group count of at least `2^(levels + 1)`.
    fn build_layers_fused(&self, levels: usize) -> [Vec<GVec>; 4] {
        let rows = self.rows;
        let gh = self.counts.len() / 2;
        let lens1: Vec<usize> = (0..gh)
            .map(|g| self.counts[g].max(self.counts[g + gh]))
            .collect();
        build_layers_fused::<4>(rows, lens1, levels, |g, off, outs| {
            let [ol0, or0, ol1, or1] = outs;
            let (la, lb) = (self.counts[g], self.counts[g + gh]);
            let lo = la.min(lb);
            let end = off + ol0.len();
            let sig_a = &self.live_sigma[g];
            let sig_b = &self.live_sigma[g + gh];
            let base_a = g * rows;
            let base_b = (g + gh) * rows;
            let both_end = end.min(lo).max(off);
            let mut cur = off;
            let mut a = [[F128::ZERO; 256]; 4];
            let mut b = [[F128::ZERO; 256]; 4];
            while cur < both_end {
                let tn = (both_end - cur).min(256);
                {
                    let [a0, a1, a2, a3] = &mut a;
                    self.fill_tile(
                        base_a + cur,
                        &sig_a[cur..cur + tn],
                        &mut a0[..tn],
                        &mut a1[..tn],
                        &mut a2[..tn],
                        &mut a3[..tn],
                    );
                }
                {
                    let [b0, b1, b2, b3] = &mut b;
                    self.fill_tile(
                        base_b + cur,
                        &sig_b[cur..cur + tn],
                        &mut b0[..tn],
                        &mut b1[..tn],
                        &mut b2[..tn],
                        &mut b3[..tn],
                    );
                }
                let dst = cur - off..cur - off + tn;
                mul_elementwise(&a[0][..tn], &b[0][..tn], &mut ol0[dst.clone()]);
                mul_elementwise(&a[1][..tn], &b[1][..tn], &mut or0[dst.clone()]);
                mul_elementwise(&a[2][..tn], &b[2][..tn], &mut ol1[dst.clone()]);
                mul_elementwise(&a[3][..tn], &b[3][..tn], &mut or1[dst]);
                cur += tn;
            }
            let (base_s, sig_s) = if la >= lb {
                (base_a, sig_a)
            } else {
                (base_b, sig_b)
            };
            while cur < end {
                let tn = (end - cur).min(256);
                let dst = cur - off..cur - off + tn;
                self.fill_tile(
                    base_s + cur,
                    &sig_s[cur..cur + tn],
                    &mut ol0[dst.clone()],
                    &mut or0[dst.clone()],
                    &mut ol1[dst.clone()],
                    &mut or1[dst],
                );
                cur += tn;
            }
        })
    }

    /// Build `layer_1` (`2^(mu - 1)` total capacity) for all four product trees
    /// in a single parallel pass over `(w_buf, live_sigma)` (`mu >= 2`).
    fn build_layer1(&self) -> (GVec, GVec, GVec, GVec) {
        let ng = self.counts.len();
        let rows = self.rows;
        const CH: usize = 1 << 14;
        if ng >= 2 {
            let gh = ng / 2;
            let lens: Vec<usize> = (0..gh)
                .map(|g| self.counts[g].max(self.counts[g + gh]))
                .collect();
            let mut b_l0 = take_gvec_buf_for_lens(rows, &lens);
            let mut b_r0 = take_gvec_buf_for_lens(rows, &lens);
            let mut b_l1 = take_gvec_buf_for_lens(rows, &lens);
            let mut b_r1 = take_gvec_buf_for_lens(rows, &lens);
            let work: usize = lens.iter().sum();

            let fill_range = |g: usize,
                              off: usize,
                              ol0: &mut [F128],
                              or0: &mut [F128],
                              ol1: &mut [F128],
                              or1: &mut [F128]| {
                let (la, lb) = (self.counts[g], self.counts[g + gh]);
                let lo = la.min(lb);
                let end = off + ol0.len();
                let sig_a = &self.live_sigma[g];
                let sig_b = &self.live_sigma[g + gh];
                let base_a = g * rows;
                let base_b = (g + gh) * rows;

                let both_end = end.min(lo).max(off);
                let mut cur = off;
                let mut a_l0 = [F128::ZERO; 256];
                let mut a_r0 = [F128::ZERO; 256];
                let mut a_l1 = [F128::ZERO; 256];
                let mut a_r1 = [F128::ZERO; 256];
                let mut b_l0_t = [F128::ZERO; 256];
                let mut b_r0_t = [F128::ZERO; 256];
                let mut b_l1_t = [F128::ZERO; 256];
                let mut b_r1_t = [F128::ZERO; 256];
                while cur < both_end {
                    let tn = (both_end - cur).min(256);
                    self.fill_tile(
                        base_a + cur,
                        &sig_a[cur..cur + tn],
                        &mut a_l0[..tn],
                        &mut a_r0[..tn],
                        &mut a_l1[..tn],
                        &mut a_r1[..tn],
                    );
                    self.fill_tile(
                        base_b + cur,
                        &sig_b[cur..cur + tn],
                        &mut b_l0_t[..tn],
                        &mut b_r0_t[..tn],
                        &mut b_l1_t[..tn],
                        &mut b_r1_t[..tn],
                    );
                    let dst = cur - off..cur - off + tn;
                    mul_elementwise(&a_l0[..tn], &b_l0_t[..tn], &mut ol0[dst.clone()]);
                    mul_elementwise(&a_r0[..tn], &b_r0_t[..tn], &mut or0[dst.clone()]);
                    mul_elementwise(&a_l1[..tn], &b_l1_t[..tn], &mut ol1[dst.clone()]);
                    mul_elementwise(&a_r1[..tn], &b_r1_t[..tn], &mut or1[dst]);
                    cur += tn;
                }
                if cur < end {
                    let (base_s, sig_s) = if la >= lb {
                        (base_a, sig_a)
                    } else {
                        (base_b, sig_b)
                    };
                    while cur < end {
                        let tn = (end - cur).min(256);
                        let dst = cur - off..cur - off + tn;
                        self.fill_tile(
                            base_s + cur,
                            &sig_s[cur..cur + tn],
                            &mut ol0[dst.clone()],
                            &mut or0[dst.clone()],
                            &mut ol1[dst.clone()],
                            &mut or1[dst],
                        );
                        cur += tn;
                    }
                }
            };

            if work >= par_threshold() {
                b_l0[..gh * rows]
                    .par_chunks_mut(rows)
                    .zip(b_r0[..gh * rows].par_chunks_mut(rows))
                    .zip(b_l1[..gh * rows].par_chunks_mut(rows))
                    .zip(b_r1[..gh * rows].par_chunks_mut(rows))
                    .enumerate()
                    .for_each(|(g, (((gl0, gr0), gl1), gr1))| {
                        let hi = lens[g];
                        if hi == 0 {
                            return;
                        }
                        gl0[..hi]
                            .par_chunks_mut(CH)
                            .zip(gr0[..hi].par_chunks_mut(CH))
                            .zip(gl1[..hi].par_chunks_mut(CH))
                            .zip(gr1[..hi].par_chunks_mut(CH))
                            .enumerate()
                            .for_each(|(ci, (((cl0, cr0), cl1), cr1))| {
                                fill_range(g, ci * CH, cl0, cr0, cl1, cr1);
                            });
                    });
            } else {
                for g in 0..gh {
                    let hi = lens[g];
                    if hi > 0 {
                        let r = g * rows..g * rows + hi;
                        fill_range(
                            g,
                            0,
                            &mut b_l0[r.clone()],
                            &mut b_r0[r.clone()],
                            &mut b_l1[r.clone()],
                            &mut b_r1[r],
                        );
                    }
                }
            }
            let wrap = |buf: Vec<F128>| GVec {
                buf,
                lens: lens.clone(),
                rows,
            };
            (wrap(b_l0), wrap(b_r0), wrap(b_l1), wrap(b_r1))
        } else {
            let h = rows / 2;
            let cnt = self.counts[0];
            let lp = cnt.min(h);
            let over = cnt.saturating_sub(h);
            let sig = &self.live_sigma[0];
            let single_lens = [lp];
            let mut b_l0 = take_gvec_buf_for_lens(h, &single_lens);
            let mut b_r0 = take_gvec_buf_for_lens(h, &single_lens);
            let mut b_l1 = take_gvec_buf_for_lens(h, &single_lens);
            let mut b_r1 = take_gvec_buf_for_lens(h, &single_lens);

            let fill_single = |off: usize,
                               ol0: &mut [F128],
                               or0: &mut [F128],
                               ol1: &mut [F128],
                               or1: &mut [F128]| {
                let end = off + ol0.len();
                let both_end = end.min(over).max(off);
                let mut cur = off;
                let mut a_l0 = [F128::ZERO; 256];
                let mut a_r0 = [F128::ZERO; 256];
                let mut a_l1 = [F128::ZERO; 256];
                let mut a_r1 = [F128::ZERO; 256];
                let mut b_l0_t = [F128::ZERO; 256];
                let mut b_r0_t = [F128::ZERO; 256];
                let mut b_l1_t = [F128::ZERO; 256];
                let mut b_r1_t = [F128::ZERO; 256];
                while cur < both_end {
                    let tn = (both_end - cur).min(256);
                    self.fill_tile(
                        cur,
                        &sig[cur..cur + tn],
                        &mut a_l0[..tn],
                        &mut a_r0[..tn],
                        &mut a_l1[..tn],
                        &mut a_r1[..tn],
                    );
                    self.fill_tile(
                        h + cur,
                        &sig[h + cur..h + cur + tn],
                        &mut b_l0_t[..tn],
                        &mut b_r0_t[..tn],
                        &mut b_l1_t[..tn],
                        &mut b_r1_t[..tn],
                    );
                    let dst = cur - off..cur - off + tn;
                    mul_elementwise(&a_l0[..tn], &b_l0_t[..tn], &mut ol0[dst.clone()]);
                    mul_elementwise(&a_r0[..tn], &b_r0_t[..tn], &mut or0[dst.clone()]);
                    mul_elementwise(&a_l1[..tn], &b_l1_t[..tn], &mut ol1[dst.clone()]);
                    mul_elementwise(&a_r1[..tn], &b_r1_t[..tn], &mut or1[dst]);
                    cur += tn;
                }
                while cur < end {
                    let tn = (end - cur).min(256);
                    let dst = cur - off..cur - off + tn;
                    self.fill_tile(
                        cur,
                        &sig[cur..cur + tn],
                        &mut ol0[dst.clone()],
                        &mut or0[dst.clone()],
                        &mut ol1[dst.clone()],
                        &mut or1[dst],
                    );
                    cur += tn;
                }
            };

            if lp >= par_threshold() {
                b_l0[..lp]
                    .par_chunks_mut(CH)
                    .zip(b_r0[..lp].par_chunks_mut(CH))
                    .zip(b_l1[..lp].par_chunks_mut(CH))
                    .zip(b_r1[..lp].par_chunks_mut(CH))
                    .enumerate()
                    .for_each(|(ci, (((cl0, cr0), cl1), cr1))| {
                        fill_single(ci * CH, cl0, cr0, cl1, cr1);
                    });
            } else if lp > 0 {
                fill_single(
                    0,
                    &mut b_l0[..lp],
                    &mut b_r0[..lp],
                    &mut b_l1[..lp],
                    &mut b_r1[..lp],
                );
            }
            let wrap = |buf: Vec<F128>| GVec {
                buf,
                lens: vec![lp],
                rows: h,
            };
            (wrap(b_l0), wrap(b_r0), wrap(b_l1), wrap(b_r1))
        }
    }

    fn split_geometry(&self) -> (usize, usize, usize) {
        let ng = self.counts.len();
        let h = (ng * self.rows) / 2;
        if ng >= 2 {
            (ng / 2, self.rows, h)
        } else {
            (1, h, h)
        }
    }

    #[inline]
    fn half_group(&self, g: usize, side: usize) -> (usize, usize, &[usize]) {
        let ng = self.counts.len();
        let (sub_ng, sub_rows, h) = self.split_geometry();
        if ng >= 2 {
            let iota = g + side * sub_ng;
            let len = self.counts[iota];
            (iota * sub_rows, len, &self.live_sigma[iota][..len])
        } else if side == 0 {
            let len = self.counts[0].min(h);
            (0, len, &self.live_sigma[0][..len])
        } else {
            let len = self.counts[0].saturating_sub(h).min(h);
            let sig = if len > 0 { &self.live_sigma[0][h..h + len] } else { &[] };
            (h, len, sig)
        }
    }

    /// Round-0 message of the leaf layer (`k = mu - 1`, `sub_rows >= 4`)
    /// streamed directly from `(w_buf, live_sigma)`.
    fn round0_message(
        &self,
        weights: [F128; 4],
        eq: &SplitEqGhash,
        plo: &[F128],
        phi: &[F128],
    ) -> (F128, F128) {
        let (sub_ng, sub_rows, _) = self.split_geometry();
        debug_assert!(sub_rows >= 4);
        let pr = sub_rows / 2;
        let (lo, hi) = (&eq.lo, &eq.hi);
        let bsz = lo.len();
        let (bmask, bshift) = (bsz - 1, bsz.trailing_zeros() as usize);
        let tail_weight = weights[0] + weights[1] + weights[2] + weights[3];

        let range = |g: usize, a: usize, b: usize| -> (F128, F128) {
            if a >= b {
                return (F128::ZERO, F128::ZERO);
            }
            let (base0, len0, sig0) = self.half_group(g, 0);
            let (base1, len1, sig1) = self.half_group(g, 1);
            let full = len0.min(len1) / 2;
            let mut s_l00 = [F128::ZERO; 256];
            let mut s_r00 = [F128::ZERO; 256];
            let mut s_l10 = [F128::ZERO; 256];
            let mut s_r10 = [F128::ZERO; 256];
            let mut s_l01 = [F128::ZERO; 256];
            let mut s_r01 = [F128::ZERO; 256];
            let mut s_l11 = [F128::ZERO; 256];
            let mut s_r11 = [F128::ZERO; 256];

            let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
            let mut x = a;
            while x < b {
                let flat = g * pr + x;
                let l0 = flat & bmask;
                let run_end = b.min(x + (bsz - l0));
                let vec_end = run_end.min(full).max(x);
                let mut acc = [(F256Unreduced::ZERO, F256Unreduced::ZERO); 4];
                let mut tx = x;
                while tx < vec_end {
                    let tn = (vec_end - tx).min(128);
                    let elems = 2 * tn;
                    self.fill_tile(
                        base0 + 2 * tx,
                        &sig0[2 * tx..2 * tx + elems],
                        &mut s_l00[..elems],
                        &mut s_r00[..elems],
                        &mut s_l10[..elems],
                        &mut s_r10[..elems],
                    );
                    self.fill_tile(
                        base1 + 2 * tx,
                        &sig1[2 * tx..2 * tx + elems],
                        &mut s_l01[..elems],
                        &mut s_r01[..elems],
                        &mut s_l11[..elems],
                        &mut s_r11[..elems],
                    );
                    let eq_slice = &lo[l0 + (tx - x)..l0 + (tx - x) + tn];
                    for (p, (sa, sb)) in [
                        (&s_l00[..elems], &s_l01[..elems]),
                        (&s_r00[..elems], &s_r01[..elems]),
                        (&s_l10[..elems], &s_l11[..elems]),
                        (&s_r10[..elems], &s_r11[..elems]),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let (p1, pi) = crate::zerocheck::multilinear::pair_message_run(sa, sb, eq_slice);
                        acc[p].0 ^= p1;
                        acc[p].1 ^= pi;
                    }
                    tx += tn;
                }
                for xx in vec_end..run_end {
                    let (r0, r1) = (2 * xx, 2 * xx + 1);
                    let a_e = if r0 < len0 { self.eval_one(base0 + r0, sig0[r0]) } else { [F128::ONE; 4] };
                    let a_o = if r1 < len0 { self.eval_one(base0 + r1, sig0[r1]) } else { [F128::ONE; 4] };
                    let b_e = if r0 < len1 { self.eval_one(base1 + r0, sig1[r0]) } else { [F128::ONE; 4] };
                    let b_o = if r1 < len1 { self.eval_one(base1 + r1, sig1[r1]) } else { [F128::ONE; 4] };
                    let el = lo[(g * pr + xx) & bmask];
                    for p in 0..4 {
                        acc[p].0 ^= el.mul_unreduced(a_o[p] * b_o[p]);
                        acc[p].1 ^= el.mul_unreduced((a_e[p] + a_o[p]) * (b_e[p] + b_o[p]));
                    }
                }
                let eh = hi[flat >> bshift];
                let (mut one, mut inf) = (F128::ZERO, F128::ZERO);
                for p in 0..4 {
                    one += weights[p] * acc[p].0.reduce();
                    inf += weights[p] * acc[p].1.reduce();
                }
                g_one += eh * one;
                g_inf += eh * inf;
                x = run_end;
            }
            (g_one, g_inf)
        };

        let group_lp = |g: usize| -> usize {
            let (_, len0, _) = self.half_group(g, 0);
            let (_, len1, _) = self.half_group(g, 1);
            len0.max(len1).div_ceil(2).min(pr)
        };
        let work: usize = (0..sub_ng).map(&group_lp).sum();
        if work >= par_threshold() {
            const CH: usize = 1 << 14;
            (0..sub_ng)
                .into_par_iter()
                .map(|g| {
                    let lp = group_lp(g);
                    let (g_one, g_inf) = (0..lp.div_ceil(CH))
                        .into_par_iter()
                        .map(|ci| range(g, ci * CH, ((ci + 1) * CH).min(lp)))
                        .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d));
                    let mass = range_eq_sum(lo, hi, plo, phi, g * pr + lp, (g + 1) * pr);
                    (g_one + tail_weight * mass, g_inf)
                })
                .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d))
        } else {
            let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
            for g in 0..sub_ng {
                let lp = group_lp(g);
                let (o, i) = range(g, 0, lp);
                let mass = range_eq_sum(lo, hi, plo, phi, g * pr + lp, (g + 1) * pr);
                g_one += o + tail_weight * mass;
                g_inf += i;
            }
            (g_one, g_inf)
        }
    }

    /// Fused Round-0 fold + Round-1 message of the leaf layer (`k = mu - 1 >= 2`,
    /// `sub_rows >= 4`), streaming directly from `(w_buf, live_sigma)` into
    /// `dst0` and `dst1`.
    #[allow(clippy::too_many_arguments)]
    fn round0_fold_and_msg1(
        &self,
        rho: F128,
        weights: [F128; 4],
        eq_next: &SplitEqGhash,
        plo: &[F128],
        phi: &[F128],
        dst0: &mut [Vec<F128>; 4],
        lens0_out: &mut [Vec<usize>; 4],
        dst1: &mut [Vec<F128>; 4],
        lens1_out: &mut [Vec<usize>; 4],
    ) -> (usize, (F128, F128)) {
        let (sub_ng, sub_rows, _) = self.split_geometry();
        debug_assert!(sub_rows >= 4);
        let rows_out = sub_rows / 2;
        let pr_next = rows_out / 2;
        let one_minus = F128::ONE + rho;
        for j in 0..4 {
            let side = j & 1;
            lens0_out[j].clear();
            lens1_out[j].clear();
            lens0_out[j].reserve(sub_ng);
            lens1_out[j].reserve(sub_ng);
            for g in 0..sub_ng {
                let (_, len, _) = self.half_group(g, side);
                let fl = len.div_ceil(2);
                lens0_out[j].push(fl);
                lens1_out[j].push(fl);
            }
            debug_assert!(dst0[j].len() >= sub_ng * rows_out);
            debug_assert!(dst1[j].len() >= sub_ng * rows_out);
        }

        let (lo, hi) = (&eq_next.lo, &eq_next.hi);
        let bsz = lo.len();
        let (bmask, bshift) = (bsz - 1, bsz.trailing_zeros() as usize);
        let tail_weight = weights[0] + weights[1] + weights[2] + weights[3];

        let fold_virtual_half = |base: usize,
                                 len: usize,
                                 sig: &[usize],
                                 out_chunk_base: usize,
                                 out_start: usize,
                                 out_end: usize,
                                 o_l0: &mut [F128],
                                 o_r0: &mut [F128],
                                 o_l1: &mut [F128],
                                 o_r1: &mut [F128]| {
            let end = out_end.min(len.div_ceil(2));
            if out_start >= end {
                return;
            }
            let full2 = len / 2;
            let pair_end = end.min(full2);
            let mut t_l0 = [F128::ZERO; 256];
            let mut t_r0 = [F128::ZERO; 256];
            let mut t_l1 = [F128::ZERO; 256];
            let mut t_r1 = [F128::ZERO; 256];
            let mut cur = out_start;
            while cur < pair_end {
                let np = (pair_end - cur).min(128);
                let elems = 2 * np;
                self.fill_tile(
                    base + 2 * cur,
                    &sig[2 * cur..2 * cur + elems],
                    &mut t_l0[..elems],
                    &mut t_r0[..elems],
                    &mut t_l1[..elems],
                    &mut t_r1[..elems],
                );
                let dst = cur - out_chunk_base..cur - out_chunk_base + np;
                fold_pairs(&t_l0[..elems], 0, &mut o_l0[dst.clone()], rho);
                fold_pairs(&t_r0[..elems], 0, &mut o_r0[dst.clone()], rho);
                fold_pairs(&t_l1[..elems], 0, &mut o_l1[dst.clone()], rho);
                fold_pairs(&t_r1[..elems], 0, &mut o_r1[dst], rho);
                cur += np;
            }
            if len % 2 == 1 && full2 >= out_start && full2 < end {
                let last = len - 1;
                let [vl0, vr0, vl1, vr1] = self.eval_one(base + last, sig[last]);
                let pos = full2 - out_chunk_base;
                o_l0[pos] = vl0 * one_minus + rho;
                o_r0[pos] = vr0 * one_minus + rho;
                o_l1[pos] = vl1 * one_minus + rho;
                o_r1[pos] = vr1 * one_minus + rho;
            }
        };

        let chunk_body = |g: usize,
                          ta: usize,
                          tb: usize,
                          c00: &mut [F128],
                          c01: &mut [F128],
                          c02: &mut [F128],
                          c03: &mut [F128],
                          c10: &mut [F128],
                          c11: &mut [F128],
                          c12: &mut [F128],
                          c13: &mut [F128]|
         -> (F128, F128) {
            if ta >= tb {
                return (F128::ZERO, F128::ZERO);
            }
            let (base0, len0, sig0) = self.half_group(g, 0);
            let (base1, len1, sig1) = self.half_group(g, 1);
            let (out_len0, out_len1) = (len0.div_ceil(2), len1.div_ceil(2));
            let full4 = len0.min(len1) / 4;
            let out_chunk_base = 2 * ta;

            let mut s_l00 = [F128::ZERO; 256];
            let mut s_r00 = [F128::ZERO; 256];
            let mut s_l10 = [F128::ZERO; 256];
            let mut s_r10 = [F128::ZERO; 256];
            let mut s_l01 = [F128::ZERO; 256];
            let mut s_r01 = [F128::ZERO; 256];
            let mut s_l11 = [F128::ZERO; 256];
            let mut s_r11 = [F128::ZERO; 256];

            let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
            let mut x = ta;
            while x < tb {
                let flat = g * pr_next + x;
                let l0 = flat & bmask;
                let run_end = tb.min(x + (bsz - l0));
                let vec_end = run_end.min(full4).max(x);
                let mut acc = [(F256Unreduced::ZERO, F256Unreduced::ZERO); 4];
                let mut tx = x;
                while tx < vec_end {
                    let tn = (vec_end - tx).min(64);
                    let elems = 4 * tn;
                    self.fill_tile(
                        base0 + 4 * tx,
                        &sig0[4 * tx..4 * tx + elems],
                        &mut s_l00[..elems],
                        &mut s_r00[..elems],
                        &mut s_l10[..elems],
                        &mut s_r10[..elems],
                    );
                    self.fill_tile(
                        base1 + 4 * tx,
                        &sig1[4 * tx..4 * tx + elems],
                        &mut s_l01[..elems],
                        &mut s_r01[..elems],
                        &mut s_l11[..elems],
                        &mut s_r11[..elems],
                    );
                    let eq_slice = &lo[l0 + (tx - x)..l0 + (tx - x) + tn];
                    let o_range = 2 * (tx - ta)..2 * (tx + tn - ta);
                    let (p0, i0) = crate::zerocheck::multilinear::fold_and_message_run(
                        &s_l00[..elems],
                        &s_l01[..elems],
                        &mut c00[o_range.clone()],
                        &mut c01[o_range.clone()],
                        rho,
                        eq_slice,
                        false,
                    );
                    let (p1, i1) = crate::zerocheck::multilinear::fold_and_message_run(
                        &s_r00[..elems],
                        &s_r01[..elems],
                        &mut c02[o_range.clone()],
                        &mut c03[o_range.clone()],
                        rho,
                        eq_slice,
                        false,
                    );
                    let (p2, i2) = crate::zerocheck::multilinear::fold_and_message_run(
                        &s_l10[..elems],
                        &s_l11[..elems],
                        &mut c10[o_range.clone()],
                        &mut c11[o_range.clone()],
                        rho,
                        eq_slice,
                        false,
                    );
                    let (p3, i3) = crate::zerocheck::multilinear::fold_and_message_run(
                        &s_r10[..elems],
                        &s_r11[..elems],
                        &mut c12[o_range.clone()],
                        &mut c13[o_range],
                        rho,
                        eq_slice,
                        false,
                    );
                    for (p, (po, pi)) in [(p0, i0), (p1, i1), (p2, i2), (p3, i3)].into_iter().enumerate() {
                        acc[p].0 ^= po;
                        acc[p].1 ^= pi;
                    }
                    tx += tn;
                }
                if vec_end < run_end {
                    fold_virtual_half(
                        base0,
                        len0,
                        sig0,
                        out_chunk_base,
                        2 * vec_end,
                        2 * run_end,
                        c00,
                        c02,
                        c10,
                        c12,
                    );
                    fold_virtual_half(
                        base1,
                        len1,
                        sig1,
                        out_chunk_base,
                        2 * vec_end,
                        2 * run_end,
                        c01,
                        c03,
                        c11,
                        c13,
                    );
                    let eq_tail = &lo[l0 + (vec_end - x)..l0 + (run_end - x)];
                    for (p, (oa, ob)) in [
                        (&*c00, &*c01),
                        (&*c02, &*c03),
                        (&*c10, &*c11),
                        (&*c12, &*c13),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let (e1, ei) = accum_folded_tail(
                            oa,
                            out_len0,
                            ob,
                            out_len1,
                            out_chunk_base,
                            vec_end,
                            eq_tail,
                        );
                        acc[p].0 ^= e1;
                        acc[p].1 ^= ei;
                    }
                }
                let eh = hi[flat >> bshift];
                let (mut one, mut inf) = (F128::ZERO, F128::ZERO);
                for p in 0..4 {
                    one += weights[p] * acc[p].0.reduce();
                    inf += weights[p] * acc[p].1.reduce();
                }
                g_one += eh * one;
                g_inf += eh * inf;
                x = run_end;
            }
            (g_one, g_inf)
        };

        let group_lp = |g: usize| -> usize {
            let fl0 = lens0_out[0][g];
            let fl1 = lens0_out[1][g];
            fl0.max(fl1).div_ceil(2).min(pr_next)
        };
        let work: usize = (0..4)
            .map(|j| lens0_out[j].iter().sum::<usize>() + lens1_out[j].iter().sum::<usize>())
            .sum();

        let [d0_0, d0_1, d0_2, d0_3] = dst0;
        let [d1_0, d1_1, d1_2, d1_3] = dst1;

        let msg = if work >= par_threshold() {
            const CH_NEXT: usize = 1 << 13;
            d0_0[..sub_ng * rows_out]
                .par_chunks_mut(rows_out)
                .zip(d0_1[..sub_ng * rows_out].par_chunks_mut(rows_out))
                .zip(d0_2[..sub_ng * rows_out].par_chunks_mut(rows_out))
                .zip(d0_3[..sub_ng * rows_out].par_chunks_mut(rows_out))
                .zip(d1_0[..sub_ng * rows_out].par_chunks_mut(rows_out))
                .zip(d1_1[..sub_ng * rows_out].par_chunks_mut(rows_out))
                .zip(d1_2[..sub_ng * rows_out].par_chunks_mut(rows_out))
                .zip(d1_3[..sub_ng * rows_out].par_chunks_mut(rows_out))
                .enumerate()
                .map(|(g, (((((((o00, o01), o02), o03), o10), o11), o12), o13))| {
                    let lp = group_lp(g);
                    let out_cap = 2 * lp;
                    let (g_one, g_inf) = if out_cap == 0 {
                        (F128::ZERO, F128::ZERO)
                    } else {
                        o00[..out_cap]
                            .par_chunks_mut(2 * CH_NEXT)
                            .zip(o01[..out_cap].par_chunks_mut(2 * CH_NEXT))
                            .zip(o02[..out_cap].par_chunks_mut(2 * CH_NEXT))
                            .zip(o03[..out_cap].par_chunks_mut(2 * CH_NEXT))
                            .zip(o10[..out_cap].par_chunks_mut(2 * CH_NEXT))
                            .zip(o11[..out_cap].par_chunks_mut(2 * CH_NEXT))
                            .zip(o12[..out_cap].par_chunks_mut(2 * CH_NEXT))
                            .zip(o13[..out_cap].par_chunks_mut(2 * CH_NEXT))
                            .enumerate()
                            .map(|(ci, (((((((c00, c01), c02), c03), c10), c11), c12), c13))| {
                                let ta = ci * CH_NEXT;
                                let tb = ta + c00.len() / 2;
                                chunk_body(g, ta, tb, c00, c01, c02, c03, c10, c11, c12, c13)
                            })
                            .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d))
                    };
                    let mass = range_eq_sum(lo, hi, plo, phi, g * pr_next + lp, (g + 1) * pr_next);
                    (g_one + tail_weight * mass, g_inf)
                })
                .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d))
        } else {
            let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
            for g in 0..sub_ng {
                let lp = group_lp(g);
                let r_out = g * rows_out..g * rows_out + 2 * lp;
                let (o, i) = chunk_body(
                    g,
                    0,
                    lp,
                    &mut d0_0[r_out.clone()],
                    &mut d0_1[r_out.clone()],
                    &mut d0_2[r_out.clone()],
                    &mut d0_3[r_out.clone()],
                    &mut d1_0[r_out.clone()],
                    &mut d1_1[r_out.clone()],
                    &mut d1_2[r_out.clone()],
                    &mut d1_3[r_out],
                );
                let mass = range_eq_sum(lo, hi, plo, phi, g * pr_next + lp, (g + 1) * pr_next);
                g_one += o + tail_weight * mass;
                g_inf += i;
            }
            (g_one, g_inf)
        };

        (rows_out, msg)
    }

    /// Materialize all four leaf `GVec`s and release `w_buf` (used only for
    /// tiny sub-4-row test shapes).
    fn materialize_all(self) -> (GVec, GVec, GVec, GVec) {
        let n = self.counts.len() * self.rows;
        let rows = self.rows;
        let mut lhs0 = take_gvec_buf(n);
        let mut rhs0 = take_gvec_buf(n);
        let mut lhs1 = take_gvec_buf(n);
        let mut rhs1 = take_gvec_buf(n);
        for (iota, &cnt) in self.counts.iter().enumerate() {
            let base = iota * rows;
            let sig = &self.live_sigma[iota][..cnt];
            let mut cur = 0;
            while cur < cnt {
                let tn = (cnt - cur).min(256);
                let dst = base + cur..base + cur + tn;
                self.fill_tile(
                    base + cur,
                    &sig[cur..cur + tn],
                    &mut lhs0[dst.clone()],
                    &mut rhs0[dst.clone()],
                    &mut lhs1[dst.clone()],
                    &mut rhs1[dst],
                );
                cur += tn;
            }
        }
        let counts = self.counts.to_vec();
        self.release_w();
        let wrap = |buf: Vec<F128>| GVec {
            buf,
            lens: counts.clone(),
            rows,
        };
        (wrap(lhs0), wrap(rhs0), wrap(lhs1), wrap(rhs1))
    }

    fn release_w(self) {
        give_f128_prefixes(self.w_buf, self.rows, self.counts);
    }
}

/// Streaming tile evaluator for two independent pairs of grouped grand-product
/// leaves (`(L0, L1)` on the left and `(R0, R1)` on the right) that may have
/// distinct per-group live lengths (`lens_l` vs `lens_r`). Allows dual
/// grand-product provers (such as the zero-knowledge bit bus) to build `layer_1`
/// and stream the final layer's Round-0 message and Round-0 fold in 256-element
/// stack tiles without ever allocating full `2^mu` leaf buffers.
pub(crate) trait DualLeafProvider: Sync {
    fn rows(&self) -> usize;
    fn lens_l(&self) -> &[usize];
    fn lens_r(&self) -> &[usize];
    /// Fill `out0[..len]` and `out1[..len]` (`len <= 256`,
    /// `row_start + len <= lens_l()[group]`) with group `group`'s two LHS leaf
    /// vectors over `[row_start .. row_start + len)`.
    fn fill_lhs_tile(&self, group: usize, row_start: usize, out0: &mut [F128], out1: &mut [F128]);
    /// Fill `out0[..len]` and `out1[..len]` (`len <= 256`,
    /// `row_start + len <= lens_r()[group]`) with group `group`'s two RHS leaf
    /// vectors over `[row_start .. row_start + len)`.
    fn fill_rhs_tile(&self, group: usize, row_start: usize, out0: &mut [F128], out1: &mut [F128]);
    /// Approximate bytes read from backing storage in one full streaming pass
    /// over both sides (used only by opt-in `FLOCK_BUS_PROF` counters).
    fn stream_read_bytes(&self) -> u64 {
        0
    }
}

/// The first product layer of a [`DualLeafProvider`]'s trees, as a provider
/// itself: entry `(g, r)` is `leaf(g, r) · leaf(g + G/2, r)` per tree (a
/// factor past its group's live length is the implicit 1), with live length
/// `max(len_g, len_{g + G/2})`, the values and lengths of
/// [`gv_build_prev`] on the materialized leaves. Lets the tree build and the
/// layer's sum-check stream layer 1 from the leaf provider instead of storing
/// it. Needs at least two leaf groups.
struct Layer1Provider<'a> {
    inner: &'a dyn DualLeafProvider,
    lens_l: Vec<usize>,
    lens_r: Vec<usize>,
}

impl<'a> Layer1Provider<'a> {
    fn new(inner: &'a dyn DualLeafProvider) -> Self {
        let merge = |lens: &[usize]| -> Vec<usize> {
            let gh = lens.len() / 2;
            (0..gh).map(|g| lens[g].max(lens[g + gh])).collect()
        };
        debug_assert!(inner.lens_l().len() >= 2 && inner.lens_l().len().is_power_of_two());
        Self {
            lens_l: merge(inner.lens_l()),
            lens_r: merge(inner.lens_r()),
            inner,
        }
    }

    fn fill(&self, is_rhs: bool, group: usize, row_start: usize, out0: &mut [F128], out1: &mut [F128]) {
        let n = out0.len();
        if n == 0 {
            return;
        }
        let inner_lens = if is_rhs { self.inner.lens_r() } else { self.inner.lens_l() };
        let gh = inner_lens.len() / 2;
        let (la, lb) = (inner_lens[group], inner_lens[group + gh]);
        let end = row_start + n;
        let both_end = end.min(la.min(lb)).max(row_start);
        let nb = both_end - row_start;
        if nb > 0 {
            let mut a0 = [F128::ZERO; 256];
            let mut a1 = [F128::ZERO; 256];
            let mut b0 = [F128::ZERO; 256];
            let mut b1 = [F128::ZERO; 256];
            provider_fill_side_tile(self.inner, is_rhs, group, row_start, &mut a0[..nb], &mut a1[..nb]);
            provider_fill_side_tile(self.inner, is_rhs, group + gh, row_start, &mut b0[..nb], &mut b1[..nb]);
            mul_elementwise(&a0[..nb], &b0[..nb], &mut out0[..nb]);
            mul_elementwise(&a1[..nb], &b1[..nb], &mut out1[..nb]);
        }
        if nb < n {
            let src_g = if la >= lb { group } else { group + gh };
            provider_fill_side_tile(self.inner, is_rhs, src_g, both_end, &mut out0[nb..], &mut out1[nb..]);
        }
    }
}

impl DualLeafProvider for Layer1Provider<'_> {
    fn rows(&self) -> usize {
        self.inner.rows()
    }

    fn lens_l(&self) -> &[usize] {
        &self.lens_l
    }

    fn lens_r(&self) -> &[usize] {
        &self.lens_r
    }

    fn fill_lhs_tile(&self, group: usize, row_start: usize, out0: &mut [F128], out1: &mut [F128]) {
        self.fill(false, group, row_start, out0, out1);
    }

    fn fill_rhs_tile(&self, group: usize, row_start: usize, out0: &mut [F128], out1: &mut [F128]) {
        self.fill(true, group, row_start, out0, out1);
    }

    fn stream_read_bytes(&self) -> u64 {
        self.inner.stream_read_bytes()
    }
}

#[inline]
fn provider_split_geometry(p: &dyn DualLeafProvider) -> (usize, usize, usize) {
    let ng = p.lens_l().len();
    let rows = p.rows();
    let h = (ng * rows) / 2;
    if ng >= 2 {
        (ng / 2, rows, h)
    } else {
        (1, h, h)
    }
}

#[inline]
fn provider_half_group(
    p: &dyn DualLeafProvider,
    is_rhs: bool,
    g: usize,
    half: usize,
) -> (usize, usize, usize) {
    let lens = if is_rhs { p.lens_r() } else { p.lens_l() };
    let ng = lens.len();
    let (_, _, h) = provider_split_geometry(p);
    if ng >= 2 {
        let sub_ng = ng / 2;
        let iota = g + half * sub_ng;
        (iota, 0, lens[iota])
    } else if half == 0 {
        (0, 0, lens[0].min(h))
    } else {
        (0, h, lens[0].saturating_sub(h).min(h))
    }
}

#[inline]
fn provider_fill_side_tile(
    p: &dyn DualLeafProvider,
    is_rhs: bool,
    group: usize,
    row_start: usize,
    out0: &mut [F128],
    out1: &mut [F128],
) {
    if is_rhs {
        p.fill_rhs_tile(group, row_start, out0, out1);
    } else {
        p.fill_lhs_tile(group, row_start, out0, out1);
    }
}

#[inline]
fn provider_eval_one(p: &dyn DualLeafProvider, is_rhs: bool, group: usize, row: usize) -> [F128; 2] {
    let mut o0 = [F128::ZERO; 1];
    let mut o1 = [F128::ZERO; 1];
    provider_fill_side_tile(p, is_rhs, group, row, &mut o0, &mut o1);
    [o0[0], o1[0]]
}

fn build_side_layer1_from_provider(p: &dyn DualLeafProvider, is_rhs: bool) -> (GVec, GVec) {
    let side_lens = if is_rhs { p.lens_r() } else { p.lens_l() };
    let ng = side_lens.len();
    let rows = p.rows();
    const CH: usize = 1 << 14;
    if ng >= 2 {
        let gh = ng / 2;
        let lens: Vec<usize> = (0..gh)
            .map(|g| side_lens[g].max(side_lens[g + gh]))
            .collect();
        let mut b0 = take_gvec_buf_for_lens(rows, &lens);
        let mut b1 = take_gvec_buf_for_lens(rows, &lens);
        let work: usize = lens.iter().sum();

        let fill_range = |g: usize, off: usize, o0: &mut [F128], o1: &mut [F128]| {
            let (la, lb) = (side_lens[g], side_lens[g + gh]);
            let lo = la.min(lb);
            let end = off + o0.len();
            let both_end = end.min(lo).max(off);
            let mut cur = off;
            let mut a0 = [F128::ZERO; 256];
            let mut a1 = [F128::ZERO; 256];
            let mut t0 = [F128::ZERO; 256];
            let mut t1 = [F128::ZERO; 256];
            while cur < both_end {
                let tn = (both_end - cur).min(256);
                provider_fill_side_tile(p, is_rhs, g, cur, &mut a0[..tn], &mut a1[..tn]);
                provider_fill_side_tile(p, is_rhs, g + gh, cur, &mut t0[..tn], &mut t1[..tn]);
                let dst = cur - off..cur - off + tn;
                mul_elementwise(&a0[..tn], &t0[..tn], &mut o0[dst.clone()]);
                mul_elementwise(&a1[..tn], &t1[..tn], &mut o1[dst]);
                cur += tn;
            }
            if cur < end {
                let src_g = if la >= lb { g } else { g + gh };
                while cur < end {
                    let tn = (end - cur).min(256);
                    let dst = cur - off..cur - off + tn;
                    provider_fill_side_tile(
                        p,
                        is_rhs,
                        src_g,
                        cur,
                        &mut o0[dst.clone()],
                        &mut o1[dst],
                    );
                    cur += tn;
                }
            }
        };

        if work >= par_threshold() {
            b0[..gh * rows]
                .par_chunks_mut(rows)
                .zip(b1[..gh * rows].par_chunks_mut(rows))
                .enumerate()
                .for_each(|(g, (g0, g1))| {
                    let hi = lens[g];
                    if hi == 0 {
                        return;
                    }
                    g0[..hi]
                        .par_chunks_mut(CH)
                        .zip(g1[..hi].par_chunks_mut(CH))
                        .enumerate()
                        .for_each(|(ci, (c0, c1))| {
                            fill_range(g, ci * CH, c0, c1);
                        });
                });
        } else {
            for g in 0..gh {
                let hi = lens[g];
                if hi > 0 {
                    let r = g * rows..g * rows + hi;
                    fill_range(g, 0, &mut b0[r.clone()], &mut b1[r]);
                }
            }
        }
        (
            GVec {
                buf: b0,
                lens: lens.clone(),
                rows,
            },
            GVec {
                buf: b1,
                lens,
                rows,
            },
        )
    } else {
        let h = rows / 2;
        let cnt = side_lens[0];
        let lp = cnt.min(h);
        let over = cnt.saturating_sub(h);
        let single_lens = [lp];
        let mut b0 = take_gvec_buf_for_lens(h, &single_lens);
        let mut b1 = take_gvec_buf_for_lens(h, &single_lens);

        let fill_single = |off: usize, o0: &mut [F128], o1: &mut [F128]| {
            let end = off + o0.len();
            let both_end = end.min(over).max(off);
            let mut cur = off;
            let mut a0 = [F128::ZERO; 256];
            let mut a1 = [F128::ZERO; 256];
            let mut t0 = [F128::ZERO; 256];
            let mut t1 = [F128::ZERO; 256];
            while cur < both_end {
                let tn = (both_end - cur).min(256);
                provider_fill_side_tile(p, is_rhs, 0, cur, &mut a0[..tn], &mut a1[..tn]);
                provider_fill_side_tile(p, is_rhs, 0, h + cur, &mut t0[..tn], &mut t1[..tn]);
                let dst = cur - off..cur - off + tn;
                mul_elementwise(&a0[..tn], &t0[..tn], &mut o0[dst.clone()]);
                mul_elementwise(&a1[..tn], &t1[..tn], &mut o1[dst]);
                cur += tn;
            }
            while cur < end {
                let tn = (end - cur).min(256);
                let dst = cur - off..cur - off + tn;
                provider_fill_side_tile(p, is_rhs, 0, cur, &mut o0[dst.clone()], &mut o1[dst]);
                cur += tn;
            }
        };

        if lp >= par_threshold() {
            b0[..lp]
                .par_chunks_mut(CH)
                .zip(b1[..lp].par_chunks_mut(CH))
                .enumerate()
                .for_each(|(ci, (c0, c1))| {
                    fill_single(ci * CH, c0, c1);
                });
        } else if lp > 0 {
            fill_single(0, &mut b0[..lp], &mut b1[..lp]);
        }
        (
            GVec {
                buf: b0,
                lens: vec![lp],
                rows: h,
            },
            GVec {
                buf: b1,
                lens: vec![lp],
                rows: h,
            },
        )
    }
}

/// Product-tree layers `1..=levels + 1` of `K` trees that share one group
/// geometry, in one pass. Layer 1 has `lens1.len()` groups of `rows` rows;
/// `fill1(g, off, outs)` writes the layer-1 rows `[off, off + outs[k].len())`
/// of group `g` of every tree (each within the group's live length). Each
/// task fills those rows for the `2^levels` layer-1 groups that merge into
/// one group of layer `levels + 1` and then forms the products of layers
/// `2..=levels + 1` for the same rows while they are in cache. The values
/// equal those of `levels` calls of [`gv_build_prev`] on layer 1: a factor
/// past a group's live length is the implicit 1, so products and copies
/// agree. Needs `lens1.len()` a power of two and at least `2^levels`.
fn build_layers_fused<const K: usize>(
    rows: usize,
    lens1: Vec<usize>,
    levels: usize,
    fill1: impl Fn(usize, usize, &mut [&mut [F128]; K]) + Sync,
) -> [Vec<GVec>; K] {
    let g1 = lens1.len();
    assert!(levels >= 1 && g1.is_power_of_two() && g1 >= (1 << levels));
    // lens[d] for layer d + 1 (d = 0 is layer 1).
    let mut lens: Vec<Vec<usize>> = Vec::with_capacity(levels + 1);
    lens.push(lens1);
    for d in 1..=levels {
        let prev = &lens[d - 1];
        let gh = prev.len() / 2;
        lens.push((0..gh).map(|g| prev[g].max(prev[g + gh])).collect());
    }
    let mut bufs: [Vec<Vec<F128>>; K] =
        from_fn(|_| lens.iter().map(|l| take_gvec_buf_for_lens(rows, l)).collect());
    let ptrs: [Vec<usize>; K] =
        from_fn(|k| bufs[k].iter_mut().map(|b| b.as_mut_ptr() as usize).collect());
    let supers = g1 >> levels;
    const FCH: usize = 1 << 10;
    let chunks = rows.div_ceil(FCH);
    // SAFETY (callers): task `(s, c)` owns rows `[c·FCH, (c + 1)·FCH)` of the
    // groups `s + j·supers` of every fused layer; distinct tasks touch
    // disjoint ranges, and each range lies inside the `groups · rows`-word
    // buffer taken for that layer.
    let rows_of = |ptr: usize, g: usize, lo: usize, hi: usize| -> &mut [F128] {
        unsafe { core::slice::from_raw_parts_mut((ptr as *mut F128).add(g * rows + lo), hi - lo) }
    };
    (0..supers * chunks).into_par_iter().for_each(|task| {
        let (s, c) = (task / chunks, task % chunks);
        let off = c * FCH;
        let top = (0..1usize << levels).map(|j| lens[0][s + j * supers]).max().unwrap_or(0);
        if off >= top {
            return;
        }
        for j in 0..1usize << levels {
            let g = s + j * supers;
            let end = (off + FCH).min(lens[0][g]);
            if end > off {
                let mut outs: [&mut [F128]; K] = from_fn(|k| rows_of(ptrs[k][0], g, off, end));
                fill1(g, off, &mut outs);
            }
        }
        // Group `s + j·supers` of layer d + 1 merges groups `s + j·supers`
        // and `s + (j + half)·supers` of layer d.
        for d in 1..=levels {
            let half = 1usize << (levels - d);
            for j in 0..half {
                let g = s + j * supers;
                let gb = g + half * supers;
                let end = (off + FCH).min(lens[d][g]);
                if end <= off {
                    continue;
                }
                let (la, lb) = (lens[d - 1][g], lens[d - 1][gb]);
                for ptr in &ptrs {
                    let out = rows_of(ptr[d], g, off, end);
                    let a: &[F128] = rows_of(ptr[d - 1], g, off, la.clamp(off, end));
                    let b: &[F128] = rows_of(ptr[d - 1], gb, off, lb.clamp(off, end));
                    let lo = a.len().min(b.len());
                    mul_elementwise(&a[..lo], &b[..lo], &mut out[..lo]);
                    let longer = if a.len() >= b.len() { a } else { b };
                    out[lo..longer.len()].copy_from_slice(&longer[lo..]);
                }
            }
        }
    });
    let mut bufs = bufs.map(Some);
    from_fn(|k| {
        bufs[k]
            .take()
            .expect("each tree once")
            .into_iter()
            .zip(lens.iter())
            .map(|(buf, l)| GVec {
                buf,
                lens: l.clone(),
                rows,
            })
            .collect()
    })
}

/// [`build_layers_fused`] for one side (both fingerprints) of a provider.
fn build_side_layers_from_provider_fused(
    p: &dyn DualLeafProvider,
    is_rhs: bool,
    levels: usize,
) -> (Vec<GVec>, Vec<GVec>) {
    let side_lens = if is_rhs { p.lens_r() } else { p.lens_l() };
    let g1 = side_lens.len() / 2;
    let lens1: Vec<usize> = (0..g1).map(|g| side_lens[g].max(side_lens[g + g1])).collect();
    let [l0, l1] = build_layers_fused::<2>(p.rows(), lens1, levels, |g, off, outs| {
        let [o0, o1] = outs;
        let end = off + o0.len();
        let (la, lb) = (side_lens[g], side_lens[g + g1]);
        let both_end = end.min(la.min(lb)).max(off);
        let mut a0 = [F128::ZERO; 256];
        let mut a1 = [F128::ZERO; 256];
        let mut t0 = [F128::ZERO; 256];
        let mut t1 = [F128::ZERO; 256];
        let mut cur = off;
        while cur < both_end {
            let tn = (both_end - cur).min(256);
            provider_fill_side_tile(p, is_rhs, g, cur, &mut a0[..tn], &mut a1[..tn]);
            provider_fill_side_tile(p, is_rhs, g + g1, cur, &mut t0[..tn], &mut t1[..tn]);
            let dst = cur - off..cur - off + tn;
            mul_elementwise(&a0[..tn], &t0[..tn], &mut o0[dst.clone()]);
            mul_elementwise(&a1[..tn], &t1[..tn], &mut o1[dst]);
            cur += tn;
        }
        let src_g = if la >= lb { g } else { g + g1 };
        while cur < end {
            let tn = (end - cur).min(256);
            let dst = cur - off..cur - off + tn;
            provider_fill_side_tile(p, is_rhs, src_g, cur, &mut o0[dst.clone()], &mut o1[dst]);
            cur += tn;
        }
    });
    (l0, l1)
}

/// [`build_upper_from_layer1`] continuing from already-built layers
/// `1..=prefix.len()` (`prefix.len() <= mu - 1`).
fn build_upper_from_prefix(upper: Vec<GVec>, mu: usize) -> (Vec<GVec>, F128) {
    build_upper_to(upper, mu - 1)
}

/// Continue already-built consecutive layers `upper` until it holds `count`
/// layers, and return them with the root scalar.
fn build_upper_to(mut upper: Vec<GVec>, count: usize) -> (Vec<GVec>, F128) {
    debug_assert!(!upper.is_empty() && upper.len() <= count);
    upper.reserve(count - upper.len());
    while upper.len() < count {
        let next = gv_build_prev(upper.last().expect("non-empty"));
        upper.push(next);
    }
    let top = gv_build_prev(upper.last().expect("mu >= 2"));
    let root = top.val(0);
    top.give();
    (upper, root)
}

fn materialize_provider(p: &dyn DualLeafProvider) -> (GVec, GVec, GVec, GVec) {
    let rows = p.rows();
    let build_side = |is_rhs: bool| -> (GVec, GVec) {
        let lens = if is_rhs { p.lens_r() } else { p.lens_l() };
        let mut b0 = take_gvec_buf_for_lens(rows, lens);
        let mut b1 = take_gvec_buf_for_lens(rows, lens);
        for (g, &cnt) in lens.iter().enumerate() {
            let base = g * rows;
            let mut cur = 0;
            while cur < cnt {
                let tn = (cnt - cur).min(256);
                let dst = base + cur..base + cur + tn;
                provider_fill_side_tile(
                    p,
                    is_rhs,
                    g,
                    cur,
                    &mut b0[dst.clone()],
                    &mut b1[dst],
                );
                cur += tn;
            }
        }
        (
            GVec {
                buf: b0,
                lens: lens.to_vec(),
                rows,
            },
            GVec {
                buf: b1,
                lens: lens.to_vec(),
                rows,
            },
        )
    };
    let (lhs0, lhs1) = build_side(false);
    let (rhs0, rhs1) = build_side(true);
    (lhs0, rhs0, lhs1, rhs1)
}

fn provider_round0_message(
    p: &dyn DualLeafProvider,
    weights: [F128; 4],
    eq: &SplitEqGhash,
    plo: &[F128],
    phi: &[F128],
) -> (F128, F128) {
    let (sub_ng, sub_rows, _) = provider_split_geometry(p);
    debug_assert!(sub_rows >= 4);
    let pr = sub_rows / 2;
    let (lo, hi) = (&eq.lo, &eq.hi);
    let bsz = lo.len();
    let (bmask, bshift) = (bsz - 1, bsz.trailing_zeros() as usize);
    let tail_w_l = weights[0] + weights[2];
    let tail_w_r = weights[1] + weights[3];

    let side_range =
        |is_rhs: bool, g: usize, a: usize, b: usize, w0: F128, w1: F128| -> (F128, F128) {
            if a >= b {
                return (F128::ZERO, F128::ZERO);
            }
            let (grp0, off0, len0) = provider_half_group(p, is_rhs, g, 0);
            let (grp1, off1, len1) = provider_half_group(p, is_rhs, g, 1);
            let full = len0.min(len1) / 2;
            let mut s0_a = [F128::ZERO; 256];
            let mut s1_a = [F128::ZERO; 256];
            let mut s0_b = [F128::ZERO; 256];
            let mut s1_b = [F128::ZERO; 256];

            let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
            let mut x = a;
            while x < b {
                let flat = g * pr + x;
                let l0 = flat & bmask;
                let run_end = b.min(x + (bsz - l0));
                let vec_end = run_end.min(full).max(x);
                let mut acc0 = (F256Unreduced::ZERO, F256Unreduced::ZERO);
                let mut acc1 = (F256Unreduced::ZERO, F256Unreduced::ZERO);
                let mut tx = x;
                while tx < vec_end {
                    let tn = (vec_end - tx).min(128);
                    let elems = 2 * tn;
                    provider_fill_side_tile(
                        p,
                        is_rhs,
                        grp0,
                        off0 + 2 * tx,
                        &mut s0_a[..elems],
                        &mut s1_a[..elems],
                    );
                    provider_fill_side_tile(
                        p,
                        is_rhs,
                        grp1,
                        off1 + 2 * tx,
                        &mut s0_b[..elems],
                        &mut s1_b[..elems],
                    );
                    let eq_slice = &lo[l0 + (tx - x)..l0 + (tx - x) + tn];
                    let (p0, i0) = crate::zerocheck::multilinear::pair_message_run(
                        &s0_a[..elems],
                        &s0_b[..elems],
                        eq_slice,
                    );
                    let (p1, i1) = crate::zerocheck::multilinear::pair_message_run(
                        &s1_a[..elems],
                        &s1_b[..elems],
                        eq_slice,
                    );
                    acc0.0 ^= p0;
                    acc0.1 ^= i0;
                    acc1.0 ^= p1;
                    acc1.1 ^= i1;
                    tx += tn;
                }
                for xx in vec_end..run_end {
                    let (r0, r1) = (2 * xx, 2 * xx + 1);
                    let a_e = if r0 < len0 {
                        provider_eval_one(p, is_rhs, grp0, off0 + r0)
                    } else {
                        [F128::ONE; 2]
                    };
                    let a_o = if r1 < len0 {
                        provider_eval_one(p, is_rhs, grp0, off0 + r1)
                    } else {
                        [F128::ONE; 2]
                    };
                    let b_e = if r0 < len1 {
                        provider_eval_one(p, is_rhs, grp1, off1 + r0)
                    } else {
                        [F128::ONE; 2]
                    };
                    let b_o = if r1 < len1 {
                        provider_eval_one(p, is_rhs, grp1, off1 + r1)
                    } else {
                        [F128::ONE; 2]
                    };
                    let el = lo[(g * pr + xx) & bmask];
                    acc0.0 ^= el.mul_unreduced(a_o[0] * b_o[0]);
                    acc0.1 ^= el.mul_unreduced((a_e[0] + a_o[0]) * (b_e[0] + b_o[0]));
                    acc1.0 ^= el.mul_unreduced(a_o[1] * b_o[1]);
                    acc1.1 ^= el.mul_unreduced((a_e[1] + a_o[1]) * (b_e[1] + b_o[1]));
                }
                let eh = hi[flat >> bshift];
                g_one += eh * (w0 * acc0.0.reduce() + w1 * acc1.0.reduce());
                g_inf += eh * (w0 * acc0.1.reduce() + w1 * acc1.1.reduce());
                x = run_end;
            }
            (g_one, g_inf)
        };

    let group_lps = |g: usize| -> (usize, usize) {
        let (_, _, ll0) = provider_half_group(p, false, g, 0);
        let (_, _, ll1) = provider_half_group(p, false, g, 1);
        let (_, _, lr0) = provider_half_group(p, true, g, 0);
        let (_, _, lr1) = provider_half_group(p, true, g, 1);
        (
            ll0.max(ll1).div_ceil(2).min(pr),
            lr0.max(lr1).div_ceil(2).min(pr),
        )
    };
    let work: usize = (0..sub_ng)
        .map(|g| {
            let (lpl, lpr) = group_lps(g);
            2 * (lpl + lpr)
        })
        .sum();

    if work >= par_threshold() {
        const CH: usize = 1 << 14;
        (0..sub_ng)
            .into_par_iter()
            .map(|g| {
                let (lp_l, lp_r) = group_lps(g);
                let lp_max = lp_l.max(lp_r);
                let (mut g_one, g_inf) = (0..lp_max.div_ceil(CH))
                    .into_par_iter()
                    .map(|ci| {
                        let a = ci * CH;
                        let b = ((ci + 1) * CH).min(lp_max);
                        let (ol, il) =
                            side_range(false, g, a, b.min(lp_l), weights[0], weights[2]);
                        let (or, ir) =
                            side_range(true, g, a, b.min(lp_r), weights[1], weights[3]);
                        (ol + or, il + ir)
                    })
                    .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d));
                g_one += tail_w_l * range_eq_sum(lo, hi, plo, phi, g * pr + lp_l, (g + 1) * pr);
                g_one += tail_w_r * range_eq_sum(lo, hi, plo, phi, g * pr + lp_r, (g + 1) * pr);
                (g_one, g_inf)
            })
            .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d))
    } else {
        let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
        for g in 0..sub_ng {
            let (lp_l, lp_r) = group_lps(g);
            let (ol, il) = side_range(false, g, 0, lp_l, weights[0], weights[2]);
            let (or, ir) = side_range(true, g, 0, lp_r, weights[1], weights[3]);
            g_one += ol + tail_w_l * range_eq_sum(lo, hi, plo, phi, g * pr + lp_l, (g + 1) * pr);
            g_one += or + tail_w_r * range_eq_sum(lo, hi, plo, phi, g * pr + lp_r, (g + 1) * pr);
            g_inf += il + ir;
        }
        (g_one, g_inf)
    }
}

#[allow(clippy::too_many_arguments)]
fn provider_round0_fold_and_msg1(
    p: &dyn DualLeafProvider,
    rho: F128,
    weights: [F128; 4],
    eq_next: &SplitEqGhash,
    plo: &[F128],
    phi: &[F128],
    dst0: &mut [Vec<F128>; 4],
    lens0_out: &mut [Vec<usize>; 4],
    dst1: &mut [Vec<F128>; 4],
    lens1_out: &mut [Vec<usize>; 4],
) -> (usize, (F128, F128)) {
    let (sub_ng, sub_rows, _) = provider_split_geometry(p);
    debug_assert!(sub_rows >= 4);
    let rows_out = sub_rows / 2;
    let pr_next = rows_out / 2;
    let one_minus = F128::ONE + rho;
    for j in 0..4 {
        let is_rhs = j >= 2;
        let half = j & 1;
        lens0_out[j].clear();
        lens1_out[j].clear();
        lens0_out[j].reserve(sub_ng);
        lens1_out[j].reserve(sub_ng);
        for g in 0..sub_ng {
            let (_, _, len) = provider_half_group(p, is_rhs, g, half);
            let fl = len.div_ceil(2);
            lens0_out[j].push(fl);
            lens1_out[j].push(fl);
        }
        debug_assert!(dst0[j].len() >= sub_ng * rows_out);
        debug_assert!(dst1[j].len() >= sub_ng * rows_out);
    }

    let (lo, hi) = (&eq_next.lo, &eq_next.hi);
    let bsz = lo.len();
    let (bmask, bshift) = (bsz - 1, bsz.trailing_zeros() as usize);
    let tail_w_l = weights[0] + weights[2];
    let tail_w_r = weights[1] + weights[3];

    let fold_side_half = |is_rhs: bool,
                          grp: usize,
                          off: usize,
                          len: usize,
                          out_chunk_base: usize,
                          out_start: usize,
                          out_end: usize,
                          o0: &mut [F128],
                          o1: &mut [F128]| {
        let end = out_end.min(len.div_ceil(2));
        if out_start >= end {
            return;
        }
        let full2 = len / 2;
        let pair_end = end.min(full2);
        let mut t0 = [F128::ZERO; 256];
        let mut t1 = [F128::ZERO; 256];
        let mut cur = out_start;
        while cur < pair_end {
            let np = (pair_end - cur).min(128);
            let elems = 2 * np;
            provider_fill_side_tile(
                p,
                is_rhs,
                grp,
                off + 2 * cur,
                &mut t0[..elems],
                &mut t1[..elems],
            );
            let dst = cur - out_chunk_base..cur - out_chunk_base + np;
            fold_pairs(&t0[..elems], 0, &mut o0[dst.clone()], rho);
            fold_pairs(&t1[..elems], 0, &mut o1[dst], rho);
            cur += np;
        }
        if len % 2 == 1 && full2 >= out_start && full2 < end {
            let [v0, v1] = provider_eval_one(p, is_rhs, grp, off + len - 1);
            let pos = full2 - out_chunk_base;
            o0[pos] = v0 * one_minus + rho;
            o1[pos] = v1 * one_minus + rho;
        }
    };

    let fold_side_chunk = |is_rhs: bool,
                           g: usize,
                           ta: usize,
                           tb: usize,
                           w0: F128,
                           w1: F128,
                           ca0: &mut [F128],
                           cb0: &mut [F128],
                           ca1: &mut [F128],
                           cb1: &mut [F128]|
     -> (F128, F128) {
        if ta >= tb {
            return (F128::ZERO, F128::ZERO);
        }
        let (grp0, off0, len0) = provider_half_group(p, is_rhs, g, 0);
        let (grp1, off1, len1) = provider_half_group(p, is_rhs, g, 1);
        let (out_len0, out_len1) = (len0.div_ceil(2), len1.div_ceil(2));
        let full4 = len0.min(len1) / 4;
        let out_chunk_base = 2 * ta;

        let mut s0_a = [F128::ZERO; 256];
        let mut s1_a = [F128::ZERO; 256];
        let mut s0_b = [F128::ZERO; 256];
        let mut s1_b = [F128::ZERO; 256];

        let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
        let mut x = ta;
        while x < tb {
            let flat = g * pr_next + x;
            let l0 = flat & bmask;
            let run_end = tb.min(x + (bsz - l0));
            let vec_end = run_end.min(full4).max(x);
            let mut acc0 = (F256Unreduced::ZERO, F256Unreduced::ZERO);
            let mut acc1 = (F256Unreduced::ZERO, F256Unreduced::ZERO);
            let mut tx = x;
            while tx < vec_end {
                let tn = (vec_end - tx).min(64);
                let elems = 4 * tn;
                provider_fill_side_tile(
                    p,
                    is_rhs,
                    grp0,
                    off0 + 4 * tx,
                    &mut s0_a[..elems],
                    &mut s1_a[..elems],
                );
                provider_fill_side_tile(
                    p,
                    is_rhs,
                    grp1,
                    off1 + 4 * tx,
                    &mut s0_b[..elems],
                    &mut s1_b[..elems],
                );
                let eq_slice = &lo[l0 + (tx - x)..l0 + (tx - x) + tn];
                let o_range = 2 * (tx - ta)..2 * (tx + tn - ta);
                let (p0, i0) = crate::zerocheck::multilinear::fold_and_message_run(
                    &s0_a[..elems],
                    &s0_b[..elems],
                    &mut ca0[o_range.clone()],
                    &mut cb0[o_range.clone()],
                    rho,
                    eq_slice,
                    false,
                );
                let (p1, i1) = crate::zerocheck::multilinear::fold_and_message_run(
                    &s1_a[..elems],
                    &s1_b[..elems],
                    &mut ca1[o_range.clone()],
                    &mut cb1[o_range],
                    rho,
                    eq_slice,
                    false,
                );
                acc0.0 ^= p0;
                acc0.1 ^= i0;
                acc1.0 ^= p1;
                acc1.1 ^= i1;
                tx += tn;
            }
            if vec_end < run_end {
                fold_side_half(
                    is_rhs,
                    grp0,
                    off0,
                    len0,
                    out_chunk_base,
                    2 * vec_end,
                    2 * run_end,
                    ca0,
                    ca1,
                );
                fold_side_half(
                    is_rhs,
                    grp1,
                    off1,
                    len1,
                    out_chunk_base,
                    2 * vec_end,
                    2 * run_end,
                    cb0,
                    cb1,
                );
                let eq_tail = &lo[l0 + (vec_end - x)..l0 + (run_end - x)];
                let (e0_1, e0_i) =
                    accum_folded_tail(ca0, out_len0, cb0, out_len1, out_chunk_base, vec_end, eq_tail);
                let (e1_1, e1_i) =
                    accum_folded_tail(ca1, out_len0, cb1, out_len1, out_chunk_base, vec_end, eq_tail);
                acc0.0 ^= e0_1;
                acc0.1 ^= e0_i;
                acc1.0 ^= e1_1;
                acc1.1 ^= e1_i;
            }
            let eh = hi[flat >> bshift];
            g_one += eh * (w0 * acc0.0.reduce() + w1 * acc1.0.reduce());
            g_inf += eh * (w0 * acc0.1.reduce() + w1 * acc1.1.reduce());
            x = run_end;
        }
        (g_one, g_inf)
    };

    let group_lps = |g: usize| -> (usize, usize) {
        (
            lens0_out[0][g].max(lens0_out[1][g]).div_ceil(2).min(pr_next),
            lens0_out[2][g].max(lens0_out[3][g]).div_ceil(2).min(pr_next),
        )
    };
    let work: usize = (0..4)
        .map(|j| lens0_out[j].iter().sum::<usize>() + lens1_out[j].iter().sum::<usize>())
        .sum();

    let [d0_0, d0_1, d0_2, d0_3] = dst0;
    let [d1_0, d1_1, d1_2, d1_3] = dst1;

    let msg = if work >= par_threshold() {
        const CH_NEXT: usize = 1 << 13;
        d0_0[..sub_ng * rows_out]
            .par_chunks_mut(rows_out)
            .zip(d0_1[..sub_ng * rows_out].par_chunks_mut(rows_out))
            .zip(d0_2[..sub_ng * rows_out].par_chunks_mut(rows_out))
            .zip(d0_3[..sub_ng * rows_out].par_chunks_mut(rows_out))
            .zip(d1_0[..sub_ng * rows_out].par_chunks_mut(rows_out))
            .zip(d1_1[..sub_ng * rows_out].par_chunks_mut(rows_out))
            .zip(d1_2[..sub_ng * rows_out].par_chunks_mut(rows_out))
            .zip(d1_3[..sub_ng * rows_out].par_chunks_mut(rows_out))
            .enumerate()
            .map(|(g, (((((((o00, o01), o02), o03), o10), o11), o12), o13))| {
                let (lp_l, lp_r) = group_lps(g);
                let lp_max = lp_l.max(lp_r);
                let out_cap = 2 * lp_max;
                let (mut g_one, g_inf) = if out_cap == 0 {
                    (F128::ZERO, F128::ZERO)
                } else {
                    o00[..out_cap]
                        .par_chunks_mut(2 * CH_NEXT)
                        .zip(o01[..out_cap].par_chunks_mut(2 * CH_NEXT))
                        .zip(o02[..out_cap].par_chunks_mut(2 * CH_NEXT))
                        .zip(o03[..out_cap].par_chunks_mut(2 * CH_NEXT))
                        .zip(o10[..out_cap].par_chunks_mut(2 * CH_NEXT))
                        .zip(o11[..out_cap].par_chunks_mut(2 * CH_NEXT))
                        .zip(o12[..out_cap].par_chunks_mut(2 * CH_NEXT))
                        .zip(o13[..out_cap].par_chunks_mut(2 * CH_NEXT))
                        .enumerate()
                        .map(|(ci, (((((((c00, c01), c02), c03), c10), c11), c12), c13))| {
                            let ta = ci * CH_NEXT;
                            let tb = ta + c00.len() / 2;
                            let (mut o, mut inf) = (F128::ZERO, F128::ZERO);
                            let tb_l = tb.min(lp_l);
                            if ta < tb_l {
                                let sl = 2 * (tb_l - ta);
                                let (ol, il) = fold_side_chunk(
                                    false,
                                    g,
                                    ta,
                                    tb_l,
                                    weights[0],
                                    weights[2],
                                    &mut c00[..sl],
                                    &mut c01[..sl],
                                    &mut c10[..sl],
                                    &mut c11[..sl],
                                );
                                o += ol;
                                inf += il;
                            }
                            let tb_r = tb.min(lp_r);
                            if ta < tb_r {
                                let sr = 2 * (tb_r - ta);
                                let (or, ir) = fold_side_chunk(
                                    true,
                                    g,
                                    ta,
                                    tb_r,
                                    weights[1],
                                    weights[3],
                                    &mut c02[..sr],
                                    &mut c03[..sr],
                                    &mut c12[..sr],
                                    &mut c13[..sr],
                                );
                                o += or;
                                inf += ir;
                            }
                            (o, inf)
                        })
                        .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d))
                };
                g_one +=
                    tail_w_l * range_eq_sum(lo, hi, plo, phi, g * pr_next + lp_l, (g + 1) * pr_next);
                g_one +=
                    tail_w_r * range_eq_sum(lo, hi, plo, phi, g * pr_next + lp_r, (g + 1) * pr_next);
                (g_one, g_inf)
            })
            .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d))
    } else {
        let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
        for g in 0..sub_ng {
            let (lp_l, lp_r) = group_lps(g);
            let r_l = g * rows_out..g * rows_out + 2 * lp_l;
            let (ol, il) = fold_side_chunk(
                false,
                g,
                0,
                lp_l,
                weights[0],
                weights[2],
                &mut d0_0[r_l.clone()],
                &mut d0_1[r_l.clone()],
                &mut d1_0[r_l.clone()],
                &mut d1_1[r_l],
            );
            let r_r = g * rows_out..g * rows_out + 2 * lp_r;
            let (or, ir) = fold_side_chunk(
                true,
                g,
                0,
                lp_r,
                weights[1],
                weights[3],
                &mut d0_2[r_r.clone()],
                &mut d0_3[r_r.clone()],
                &mut d1_2[r_r.clone()],
                &mut d1_3[r_r],
            );
            g_one +=
                ol + tail_w_l * range_eq_sum(lo, hi, plo, phi, g * pr_next + lp_l, (g + 1) * pr_next);
            g_one +=
                or + tail_w_r * range_eq_sum(lo, hi, plo, phi, g * pr_next + lp_r, (g + 1) * pr_next);
            g_inf += il + ir;
        }
        (g_one, g_inf)
    };

    (rows_out, msg)
}

/// Fill `out0`/`out1` with a provider half's entries from `row_start` on,
/// padding entries past the half's live length `len` with the implicit 1.
#[inline]
fn provider_fill_padded(
    p: &dyn DualLeafProvider,
    is_rhs: bool,
    grp: usize,
    off: usize,
    len: usize,
    row_start: usize,
    out0: &mut [F128],
    out1: &mut [F128],
) {
    let live = len.saturating_sub(row_start).min(out0.len());
    if live > 0 {
        provider_fill_side_tile(p, is_rhs, grp, off + row_start, &mut out0[..live], &mut out1[..live]);
    }
    out0[live..].fill(F128::ONE);
    out1[live..].fill(F128::ONE);
}

/// Run `side(is_rhs, g, a, b, w0, w1)` over every group's live pair range of
/// both sides (`group_lps(g)` pairs on the left and right) and add the
/// implicit-1 tails beyond them, in parallel when `work` is large: the shared
/// driver of the streamed round-1 and round-2 messages.
#[allow(clippy::too_many_arguments)]
fn provider_message_driver(
    sub_ng: usize,
    pr: usize,
    weights: [F128; 4],
    eq: &SplitEqGhash,
    plo: &[F128],
    phi: &[F128],
    group_lps: &(dyn Fn(usize) -> (usize, usize) + Sync),
    side: &(dyn Fn(bool, usize, usize, usize, F128, F128) -> (F128, F128) + Sync),
) -> (F128, F128) {
    let (lo, hi) = (&eq.lo, &eq.hi);
    let tail_w_l = weights[0] + weights[2];
    let tail_w_r = weights[1] + weights[3];
    let work: usize = (0..sub_ng)
        .map(|g| {
            let (lpl, lpr) = group_lps(g);
            lpl + lpr
        })
        .sum::<usize>()
        * 8;
    let group = |g: usize, par: bool| -> (F128, F128) {
        const CH: usize = 1 << 12;
        let (lp_l, lp_r) = group_lps(g);
        let lp_max = lp_l.max(lp_r);
        let chunk = |ci: usize| -> (F128, F128) {
            let a = ci * CH;
            let b = ((ci + 1) * CH).min(lp_max);
            let (ol, il) = side(false, g, a, b.min(lp_l), weights[0], weights[2]);
            let (or, ir) = side(true, g, a, b.min(lp_r), weights[1], weights[3]);
            (ol + or, il + ir)
        };
        let n_ch = lp_max.div_ceil(CH);
        let (mut g_one, g_inf) = if par {
            (0..n_ch)
                .into_par_iter()
                .map(chunk)
                .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d))
        } else {
            (0..n_ch).map(chunk).fold((F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d))
        };
        g_one += tail_w_l * range_eq_sum(lo, hi, plo, phi, g * pr + lp_l, (g + 1) * pr);
        g_one += tail_w_r * range_eq_sum(lo, hi, plo, phi, g * pr + lp_r, (g + 1) * pr);
        (g_one, g_inf)
    };
    if work >= par_threshold() {
        (0..sub_ng)
            .into_par_iter()
            .map(|g| group(g, true))
            .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d))
    } else {
        (0..sub_ng)
            .map(|g| group(g, false))
            .fold((F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d))
    }
}

/// Round-1 message of a streamed provider layer without storing the round-0
/// fold ([`crate::bus_vround1_enabled`]): each tile of leaf rows is folded at
/// `rho0` in cache and paired for the message, the values and message of
/// [`provider_round0_fold_and_msg1`]. Needs `sub_rows >= 8`.
fn provider_round1_message_virtual(
    p: &dyn DualLeafProvider,
    rho0: F128,
    weights: [F128; 4],
    eq1: &SplitEqGhash,
    plo: &[F128],
    phi: &[F128],
) -> (F128, F128) {
    let (sub_ng, sub_rows, _) = provider_split_geometry(p);
    debug_assert!(sub_rows >= 8);
    let pr1 = sub_rows / 4;
    let (lo, hi) = (&eq1.lo, &eq1.hi);
    let bsz = lo.len();
    let (bmask, bshift) = (bsz - 1, bsz.trailing_zeros() as usize);

    let side = |is_rhs: bool, g: usize, a: usize, b: usize, w0: F128, w1: F128| -> (F128, F128) {
        if a >= b {
            return (F128::ZERO, F128::ZERO);
        }
        let (grp0, off0, len0) = provider_half_group(p, is_rhs, g, 0);
        let (grp1, off1, len1) = provider_half_group(p, is_rhs, g, 1);
        let mut la0 = [F128::ZERO; 256];
        let mut la1 = [F128::ZERO; 256];
        let mut lb0 = [F128::ZERO; 256];
        let mut lb1 = [F128::ZERO; 256];
        let mut fa = [F128::ZERO; 128];
        let mut fb = [F128::ZERO; 128];
        let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
        let mut x = a;
        while x < b {
            let flat = g * pr1 + x;
            let l0 = flat & bmask;
            let run_end = b.min(x + (bsz - l0));
            let mut acc0 = (F256Unreduced::ZERO, F256Unreduced::ZERO);
            let mut acc1 = (F256Unreduced::ZERO, F256Unreduced::ZERO);
            let mut tx = x;
            while tx < run_end {
                let tn = (run_end - tx).min(64);
                let elems = 4 * tn;
                provider_fill_padded(p, is_rhs, grp0, off0, len0, 4 * tx, &mut la0[..elems], &mut la1[..elems]);
                provider_fill_padded(p, is_rhs, grp1, off1, len1, 4 * tx, &mut lb0[..elems], &mut lb1[..elems]);
                let eq_slice = &lo[l0 + (tx - x)..l0 + (tx - x) + tn];
                let (p0, i0) = crate::zerocheck::multilinear::fold_and_message_run(
                    &la0[..elems],
                    &lb0[..elems],
                    &mut fa[..2 * tn],
                    &mut fb[..2 * tn],
                    rho0,
                    eq_slice,
                    false,
                );
                let (p1, i1) = crate::zerocheck::multilinear::fold_and_message_run(
                    &la1[..elems],
                    &lb1[..elems],
                    &mut fa[..2 * tn],
                    &mut fb[..2 * tn],
                    rho0,
                    eq_slice,
                    false,
                );
                acc0.0 ^= p0;
                acc0.1 ^= i0;
                acc1.0 ^= p1;
                acc1.1 ^= i1;
                tx += tn;
            }
            let eh = hi[flat >> bshift];
            g_one += eh * (w0 * acc0.0.reduce() + w1 * acc1.0.reduce());
            g_inf += eh * (w0 * acc0.1.reduce() + w1 * acc1.1.reduce());
            x = run_end;
        }
        (g_one, g_inf)
    };
    // Pairs of round-0-folded rows holding a live entry in either half.
    let group_lps = |g: usize| -> (usize, usize) {
        let lp = |is_rhs: bool| {
            let (_, _, la) = provider_half_group(p, is_rhs, g, 0);
            let (_, _, lb) = provider_half_group(p, is_rhs, g, 1);
            la.div_ceil(2).max(lb.div_ceil(2)).div_ceil(2).min(pr1)
        };
        (lp(false), lp(true))
    };
    provider_message_driver(sub_ng, pr1, weights, eq1, plo, phi, &group_lps, &side)
}

/// Rounds 0 and 1 folds of a streamed provider layer in one pass, storing
/// only the twice-folded quarter-height views (live length `ceil(len / 4)`)
/// and returning their row count and the round-2 message
/// ([`crate::bus_vround1_enabled`]; the stored values and message equal those
/// of [`provider_round0_fold_and_msg1`] followed by one stored round).
/// Needs `sub_rows >= 8`.
#[allow(clippy::too_many_arguments)]
fn provider_round01_fold_and_msg2(
    p: &dyn DualLeafProvider,
    rho0: F128,
    rho1: F128,
    weights: [F128; 4],
    eq2: &SplitEqGhash,
    plo: &[F128],
    phi: &[F128],
    dst0: &mut [Vec<F128>; 4],
    lens0_out: &mut [Vec<usize>; 4],
    dst1: &mut [Vec<F128>; 4],
    lens1_out: &mut [Vec<usize>; 4],
) -> (usize, (F128, F128)) {
    let (sub_ng, sub_rows, _) = provider_split_geometry(p);
    debug_assert!(sub_rows >= 8);
    let rows_out = sub_rows / 4;
    let pr2 = rows_out / 2;
    for j in 0..4 {
        let is_rhs = j >= 2;
        let half = j & 1;
        lens0_out[j].clear();
        lens1_out[j].clear();
        lens0_out[j].reserve(sub_ng);
        lens1_out[j].reserve(sub_ng);
        for g in 0..sub_ng {
            let (_, _, len) = provider_half_group(p, is_rhs, g, half);
            let fl = len.div_ceil(4);
            lens0_out[j].push(fl);
            lens1_out[j].push(fl);
        }
        debug_assert!(dst0[j].len() >= sub_ng * rows_out);
        debug_assert!(dst1[j].len() >= sub_ng * rows_out);
    }
    let (lo, hi) = (&eq2.lo, &eq2.hi);
    let bsz = lo.len();
    let (bmask, bshift) = (bsz - 1, bsz.trailing_zeros() as usize);

    // Raw output pointers: each `(side, group, pair range)` task writes the
    // disjoint rows `[2a, 2b)` of group `g` in its side's two halves of both
    // fingerprints, so concurrent tasks never alias.
    struct Dst([*mut F128; 8]);
    // SAFETY: the tasks write disjoint ranges (see above) and the buffers
    // outlive the parallel region below.
    unsafe impl Sync for Dst {}
    let dst = Dst([
        dst0[0].as_mut_ptr(),
        dst0[1].as_mut_ptr(),
        dst0[2].as_mut_ptr(),
        dst0[3].as_mut_ptr(),
        dst1[0].as_mut_ptr(),
        dst1[1].as_mut_ptr(),
        dst1[2].as_mut_ptr(),
        dst1[3].as_mut_ptr(),
    ]);
    let dst = &dst;

    let side = |is_rhs: bool, g: usize, a: usize, b: usize, w0: F128, w1: F128| -> (F128, F128) {
        if a >= b {
            return (F128::ZERO, F128::ZERO);
        }
        let (grp0, off0, len0) = provider_half_group(p, is_rhs, g, 0);
        let (grp1, off1, len1) = provider_half_group(p, is_rhs, g, 1);
        let jb = if is_rhs { 2 } else { 0 };
        let base = g * rows_out;
        // SAFETY: rows `[base + 2a, base + 2b)` of these four views belong to
        // this task alone and lie within `sub_ng * rows_out` (`b <= pr2`).
        let (oa0, ob0, oa1, ob1) = unsafe {
            let n = 2 * (b - a);
            let at = |k: usize| std::slice::from_raw_parts_mut(dst.0[k].add(base + 2 * a), n);
            (at(jb), at(jb + 1), at(4 + jb), at(4 + jb + 1))
        };
        let mut la0 = [F128::ZERO; 256];
        let mut la1 = [F128::ZERO; 256];
        let mut lb0 = [F128::ZERO; 256];
        let mut lb1 = [F128::ZERO; 256];
        let mut fa0 = [F128::ZERO; 128];
        let mut fa1 = [F128::ZERO; 128];
        let mut fb0 = [F128::ZERO; 128];
        let mut fb1 = [F128::ZERO; 128];
        let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
        let mut x = a;
        while x < b {
            let flat = g * pr2 + x;
            let l0 = flat & bmask;
            let run_end = b.min(x + (bsz - l0));
            let mut acc0 = (F256Unreduced::ZERO, F256Unreduced::ZERO);
            let mut acc1 = (F256Unreduced::ZERO, F256Unreduced::ZERO);
            let mut tx = x;
            while tx < run_end {
                let tn = (run_end - tx).min(32);
                let elems = 8 * tn;
                provider_fill_padded(p, is_rhs, grp0, off0, len0, 8 * tx, &mut la0[..elems], &mut la1[..elems]);
                provider_fill_padded(p, is_rhs, grp1, off1, len1, 8 * tx, &mut lb0[..elems], &mut lb1[..elems]);
                let half = 4 * tn;
                fold_pairs(&la0[..elems], 0, &mut fa0[..half], rho0);
                fold_pairs(&la1[..elems], 0, &mut fa1[..half], rho0);
                fold_pairs(&lb0[..elems], 0, &mut fb0[..half], rho0);
                fold_pairs(&lb1[..elems], 0, &mut fb1[..half], rho0);
                let eq_slice = &lo[l0 + (tx - x)..l0 + (tx - x) + tn];
                let o = 2 * (tx - a)..2 * (tx - a + tn);
                let (p0, i0) = crate::zerocheck::multilinear::fold_and_message_run(
                    &fa0[..half],
                    &fb0[..half],
                    &mut oa0[o.clone()],
                    &mut ob0[o.clone()],
                    rho1,
                    eq_slice,
                    false,
                );
                let (p1, i1) = crate::zerocheck::multilinear::fold_and_message_run(
                    &fa1[..half],
                    &fb1[..half],
                    &mut oa1[o.clone()],
                    &mut ob1[o],
                    rho1,
                    eq_slice,
                    false,
                );
                acc0.0 ^= p0;
                acc0.1 ^= i0;
                acc1.0 ^= p1;
                acc1.1 ^= i1;
                tx += tn;
            }
            let eh = hi[flat >> bshift];
            g_one += eh * (w0 * acc0.0.reduce() + w1 * acc1.0.reduce());
            g_inf += eh * (w0 * acc0.1.reduce() + w1 * acc1.1.reduce());
            x = run_end;
        }
        (g_one, g_inf)
    };
    let group_lps = |g: usize| -> (usize, usize) {
        let lp = |j: usize| lens0_out[j][g].max(lens0_out[j + 1][g]).div_ceil(2).min(pr2);
        (lp(0), lp(2))
    };
    let msg = provider_message_driver(sub_ng, pr2, weights, eq2, plo, phi, &group_lps, &side);
    (rows_out, msg)
}

// Built once per reduction and matched in place; boxing the materialized
// variant would only add an allocation.
#[allow(clippy::large_enum_variant)]
enum DualLeafSource<'a> {
    Materialized {
        held0: Option<(GVec, GVec)>,
        held1: Option<(GVec, GVec)>,
        rebuild1: &'a mut dyn FnMut() -> (GVec, GVec),
    },
    Virtual(Option<VirtualDualLeaves<'a>>),
    Provider(Option<&'a dyn DualLeafProvider>),
}

#[allow(clippy::too_many_arguments)]
fn reduce_grouped_dual_core<'a, C: Challenger>(
    mu: usize,
    mut l0_upper: Vec<GVec>,
    mut r0_upper: Vec<GVec>,
    mut l1_upper: Vec<GVec>,
    mut r1_upper: Vec<GVec>,
    raw_lhs: F128,
    raw_rhs: F128,
    raw_lhs2: F128,
    raw_rhs2: F128,
    mut leaf_src: DualLeafSource<'a>,
    mut vlayer1: Option<&'a dyn DualLeafProvider>,
    fuse_rounds: bool,
    grinding: BatchedGrinding,
    grinding_nonces: &mut Vec<u64>,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> DualGroupedReduction {
    // One-time-pad both root pairs with independent free-region pads `(h_root0, h_root1)`
    // and emit multiplicative nonzero witnesses `top_inv = raw_lhs * h_inv0`,
    // `top_inv2 = raw_lhs2 * h_inv1` verified via two multiplication triples.
    let top_lhs = out.send(raw_lhs);
    let h_root0 = top_lhs + raw_lhs;
    let top_rhs = raw_rhs + h_root0;
    let top_lhs2 = out.send(raw_lhs2);
    let h_root1 = top_lhs2 + raw_lhs2;
    let top_rhs2 = raw_rhs2 + h_root1;
    let h_inv0 = out.send(F128::ZERO);
    let h_inv1 = out.send(F128::ZERO);
    let top_inv = raw_lhs * h_inv0;
    let top_inv2 = raw_lhs2 * h_inv1;
    for r in [top_lhs, top_rhs, top_lhs2, top_rhs2, top_inv, top_inv2] {
        ch.observe_f128(r);
    }

    let mut r_pt: Vec<F128> = Vec::new();
    let mut layers = Vec::with_capacity(mu);
    let (mut claim_l0, mut claim_r0, mut claim_l1, mut claim_r1) =
        (F128::ZERO, F128::ZERO, F128::ZERO, F128::ZERO);

    let (mut d_eq, mut d_msg, mut d_fold) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
    let t_sc_total = Instant::now();

    if !fuse_rounds {
        let cap_mid = 1usize << mu.saturating_sub(3);
        let mut cur0: [Vec<F128>; 4] = from_fn(|_| take_gvec_buf(cap_mid));
        let mut cur1: [Vec<F128>; 4] = from_fn(|_| take_gvec_buf(cap_mid));
        let mut nxt: [Vec<F128>; 4] = from_fn(|_| take_gvec_buf(cap_mid));
        let mut lens0: [Vec<usize>; 4] = from_fn(|_| Vec::new());
        let mut lens1: [Vec<usize>; 4] = from_fn(|_| Vec::new());
        let mut nxt_lens: [Vec<usize>; 4] = from_fn(|_| Vec::new());

        for k in 0..mu {
            let lam = grind_sample_vec(ch, grinding_nonces, grinding.lambda_bits, 3);
            let [lam_r0, lam_l1, lam_r1] = [lam[0], lam[1], lam[2]];
            let mut rounds = Vec::with_capacity(k);
            let mut r_prime = Vec::with_capacity(k + 1);

            let (l0_lay, r0_lay, l1_lay, r1_lay) = if k + 1 < mu {
                (
                    l0_upper.pop().expect("upper layer"),
                    r0_upper.pop().expect("upper layer"),
                    l1_upper.pop().expect("upper layer"),
                    r1_upper.pop().expect("upper layer"),
                )
            } else {
                match &mut leaf_src {
                    DualLeafSource::Materialized { held0, held1, rebuild1 } => {
                        let pair0 = held0.take().expect("leaf pair 0");
                        let pair1 = held1.take().unwrap_or_else(rebuild1);
                        (pair0.0, pair0.1, pair1.0, pair1.1)
                    }
                    DualLeafSource::Virtual(v) => v.take().expect("virtual leaves").materialize_all(),
                    DualLeafSource::Provider(p) => materialize_provider(p.take().expect("leaf provider")),
                }
            };

            let (vl0, vl1, vr0, vr1, vl0_2, vl1_2, vr0_2, vr1_2) = if k == 0 {
                let (l0_0, l0_1) = l0_lay.split();
                let (r0_0, r0_1) = r0_lay.split();
                let (l1_0, l1_1) = l1_lay.split();
                let (r1_0, r1_1) = r1_lay.split();
                let out_vals = (
                    l0_0.val(0),
                    l0_1.val(0),
                    r0_0.val(0),
                    r0_1.val(0),
                    l1_0.val(0),
                    l1_1.val(0),
                    r1_0.val(0),
                    r1_1.val(0),
                );
                l0_lay.give();
                r0_lay.give();
                l1_lay.give();
                r1_lay.give();
                out_vals
            } else {
                let mut cur_rows;
                {
                    let t_ph = Instant::now();
                    let eq = SplitEqGhash::new(&r_pt[1..k]);
                    let (plo, phi) = eq_prefix_sums(&eq);
                    d_eq += t_ph.elapsed();
                    let t_ph = Instant::now();
                    let (m0, m1) = {
                        let (l0_0, l0_1) = l0_lay.split();
                        let (r0_0, r0_1) = r0_lay.split();
                        let (l1_0, l1_1) = l1_lay.split();
                        let (r1_0, r1_1) = r1_lay.split();
                        (
                            gv_message_weighted([&l0_0, &l0_1, &r0_0, &r0_1], F128::ONE, lam_r0, &eq, &plo, &phi),
                            gv_message_weighted([&l1_0, &l1_1, &r1_0, &r1_1], lam_l1, lam_r1, &eq, &plo, &phi),
                        )
                    };
                    d_msg += t_ph.elapsed();
                    let t_ph = Instant::now();
                    let msg = (out.send(m0.0 + m1.0), out.send(m0.1 + m1.1));
                    ch.observe_f128(msg.0);
                    ch.observe_f128(msg.1);
                    let rho = grind_sample_neq_one(ch, grinding_nonces, grinding.round_bits);
                    rounds.push(msg);
                    r_prime.push(rho);

                    let need = 1usize << (k - 1);
                    if cur0[0].len() < need {
                        for b in &mut cur0 {
                            let old = std::mem::replace(b, take_gvec_buf(need));
                            give_scratch_buf(old);
                        }
                    }
                    {
                        let (l0_0, l0_1) = l0_lay.split();
                        let (r0_0, r0_1) = r0_lay.split();
                        cur_rows = gv_fold4_into([&l0_0, &l0_1, &r0_0, &r0_1], rho, &mut cur0, &mut lens0);
                    }
                    l0_lay.give();
                    r0_lay.give();

                    if cur1[0].len() < need {
                        for b in &mut cur1 {
                            let old = std::mem::replace(b, take_gvec_buf(need));
                            give_scratch_buf(old);
                        }
                    }
                    {
                        let (l1_0, l1_1) = l1_lay.split();
                        let (r1_0, r1_1) = r1_lay.split();
                        let r1 = gv_fold4_into([&l1_0, &l1_1, &r1_0, &r1_1], rho, &mut cur1, &mut lens1);
                        debug_assert_eq!(cur_rows, r1);
                    }
                    l1_lay.give();
                    r1_lay.give();
                    d_fold += t_ph.elapsed();
                }

                for i in 1..k {
                    let t_ph = Instant::now();
                    let eq = SplitEqGhash::new(&r_pt[i + 1..k]);
                    let (plo, phi) = eq_prefix_sums(&eq);
                    d_eq += t_ph.elapsed();
                    let t_ph = Instant::now();
                    let ng = lens0[0].len();
                    let (m0, m1) = {
                        let v0: [GView<'_>; 4] = from_fn(|j| GView {
                            buf: &cur0[j][..ng * cur_rows],
                            lens: lens0[j].clone(),
                            rows: cur_rows,
                        });
                        let v1: [GView<'_>; 4] = from_fn(|j| GView {
                            buf: &cur1[j][..ng * cur_rows],
                            lens: lens1[j].clone(),
                            rows: cur_rows,
                        });
                        (
                            gv_message_weighted([&v0[0], &v0[1], &v0[2], &v0[3]], F128::ONE, lam_r0, &eq, &plo, &phi),
                            gv_message_weighted([&v1[0], &v1[1], &v1[2], &v1[3]], lam_l1, lam_r1, &eq, &plo, &phi),
                        )
                    };
                    d_msg += t_ph.elapsed();
                    let t_ph = Instant::now();
                    let msg = (out.send(m0.0 + m1.0), out.send(m0.1 + m1.1));
                    ch.observe_f128(msg.0);
                    ch.observe_f128(msg.1);
                    let rho = grind_sample_neq_one(ch, grinding_nonces, grinding.round_bits);
                    rounds.push(msg);
                    r_prime.push(rho);

                    let next_rows = {
                        let v0: [GView<'_>; 4] = from_fn(|j| GView {
                            buf: &cur0[j][..ng * cur_rows],
                            lens: lens0[j].clone(),
                            rows: cur_rows,
                        });
                        gv_fold4_into([&v0[0], &v0[1], &v0[2], &v0[3]], rho, &mut nxt, &mut nxt_lens)
                    };
                    swap(&mut cur0, &mut nxt);
                    swap(&mut lens0, &mut nxt_lens);

                    {
                        let v1: [GView<'_>; 4] = from_fn(|j| GView {
                            buf: &cur1[j][..ng * cur_rows],
                            lens: lens1[j].clone(),
                            rows: cur_rows,
                        });
                        let r1 = gv_fold4_into([&v1[0], &v1[1], &v1[2], &v1[3]], rho, &mut nxt, &mut nxt_lens);
                        debug_assert_eq!(next_rows, r1);
                    }
                    swap(&mut cur1, &mut nxt);
                    swap(&mut lens1, &mut nxt_lens);
                    cur_rows = next_rows;
                    d_fold += t_ph.elapsed();
                }

                debug_assert_eq!(cur_rows, 1);
                debug_assert_eq!(lens0[0].len(), 1);
                let val_at = |bufs: &[Vec<F128>; 4], ls: &[Vec<usize>; 4], j: usize| -> F128 {
                    if ls[j][0] > 0 { bufs[j][0] } else { F128::ONE }
                };
                (
                    val_at(&cur0, &lens0, 0),
                    val_at(&cur0, &lens0, 1),
                    val_at(&cur0, &lens0, 2),
                    val_at(&cur0, &lens0, 3),
                    val_at(&cur1, &lens1, 0),
                    val_at(&cur1, &lens1, 1),
                    val_at(&cur1, &lens1, 2),
                    val_at(&cur1, &lens1, 3),
                )
            };

            let sent = [vl0, vl1, vr0, vr1, vl0_2, vl1_2, vr0_2, vr1_2].map(|v| out.send(v));
            for v in sent {
                ch.observe_f128(v);
            }
            layers.push(DualBatchedLayerProof {
                rounds,
                vl0: sent[0],
                vl1: sent[1],
                vr0: sent[2],
                vr1: sent[3],
                vl0_2: sent[4],
                vl1_2: sent[5],
                vr0_2: sent[6],
                vr1_2: sent[7],
            });
            let c_k = grind_sample_neq_one(ch, grinding_nonces, grinding.close_bits);
            let one_plus_c = F128::ONE + c_k;
            claim_l0 = one_plus_c * vl0 + c_k * vl1;
            claim_r0 = one_plus_c * vr0 + c_k * vr1;
            claim_l1 = one_plus_c * vl0_2 + c_k * vl1_2;
            claim_r1 = one_plus_c * vr0_2 + c_k * vr1_2;
            r_prime.push(c_k);
            r_pt = r_prime;
        }

        for arr in [cur0, cur1, nxt] {
            for b in arr {
                give_scratch_buf(b);
            }
        }
    } else {
        // Fused dual reduction: `cur0`/`cur1` start at `2^(mu - 3)` and `nxt0`/`nxt1`
        // at `2^(mu - 4)`, growing to `2^(mu - 2)` and `2^(mu - 3)` only at `k = mu - 1`
        // after all upper layers (and `w_buf` after round 0) have been released.
        let cap_cur = 1usize << mu.saturating_sub(3);
        let cap_nxt = 1usize << mu.saturating_sub(4);
        let mut cur0: [Vec<F128>; 4] = from_fn(|_| take_gvec_buf(cap_cur));
        let mut cur1: [Vec<F128>; 4] = from_fn(|_| take_gvec_buf(cap_cur));
        let mut nxt0: [Vec<F128>; 4] = from_fn(|_| take_gvec_buf(cap_nxt));
        let mut nxt1: [Vec<F128>; 4] = from_fn(|_| take_gvec_buf(cap_nxt));
        let mut lens0: [Vec<usize>; 4] = from_fn(|_| Vec::new());
        let mut lens1: [Vec<usize>; 4] = from_fn(|_| Vec::new());
        let mut nxt_lens0: [Vec<usize>; 4] = from_fn(|_| Vec::new());
        let mut nxt_lens1: [Vec<usize>; 4] = from_fn(|_| Vec::new());

        let prof = crate::bus_prof_enabled();
        let prof_tag = match &leaf_src {
            DualLeafSource::Provider(_) => "bit-bus",
            DualLeafSource::Virtual(_) => "wiring",
            DualLeafSource::Materialized { .. } => "dual-mat",
        };
        let wiping = crate::scratch::wiping_give_backs() && !crate::wipe_once_enabled();

        // Written extent of each working buffer since it was taken (words
        // from its start): every fold writes inside `[0, groups * rows_out)`
        // of its destinations, so a give-back wipes that prefix only, not
        // the whole (possibly much larger, pooled) capacity. The words past
        // it hold what the pool handed out.
        let mut hw0 = [0usize; 4];
        let mut hw1 = [0usize; 4];
        let mut hwn0 = [0usize; 4];
        let mut hwn1 = [0usize; 4];
        let mark = |hw: &mut [usize; 4], lens: &[Vec<usize>; 4], rows: usize| {
            for (h, l) in hw.iter_mut().zip(lens) {
                *h = (*h).max(l.len() * rows);
            }
        };
        let ensure_cap = |bufs: &mut [Vec<F128>; 4],
                          hw: &mut [usize; 4],
                          need: usize,
                          wipe_acc: &mut u64| {
            if bufs[0].len() < need {
                for (b, h) in bufs.iter_mut().zip(hw.iter_mut()) {
                    if prof && wiping && b.capacity() >= GV_POOL_MIN {
                        *wipe_acc += (*h * size_of::<F128>()) as u64;
                    }
                    let old = std::mem::replace(b, take_gvec_buf(need));
                    give_scratch_buf_written(old, *h);
                    *h = 0;
                }
            }
        };

        for k in 0..mu {
            let t_lay = prof.then(Instant::now);
            let cpu_lay0 = if prof { crate::process_cpu_ns() } else { None };
            let mut lay_live_len = 0usize;
            let mut lay_bytes_r = 0u64;
            let mut lay_bytes_w = 0u64;
            let mut lay_wipe_w = 0u64;

            let lam = grind_sample_vec(ch, grinding_nonces, grinding.lambda_bits, 3);
            let weights = [F128::ONE, lam[0], lam[1], lam[2]];
            let mut rounds = Vec::with_capacity(k);
            let mut r_prime = Vec::with_capacity(k + 1);

            // Stream the final layer directly from virtual leaves when `sub_rows >= 4`
            // (`mu >= 3`, so `k = mu - 1 >= 2`).
            #[allow(clippy::large_enum_variant)]
            enum StreamFinal<'b> {
                Virtual(VirtualDualLeaves<'b>),
                Provider(&'b dyn DualLeafProvider),
            }
            let virtual_stream = if k + 1 == mu {
                match &mut leaf_src {
                    DualLeafSource::Virtual(v_opt) => {
                        let sub_rows = v_opt.as_ref().expect("virtual leaves").split_geometry().1;
                        if sub_rows >= 4 {
                            v_opt.take().map(StreamFinal::Virtual)
                        } else {
                            None
                        }
                    }
                    DualLeafSource::Provider(p_opt) => {
                        let sub_rows = provider_split_geometry(p_opt.expect("leaf provider")).1;
                        if sub_rows >= 4 {
                            p_opt.take().map(StreamFinal::Provider)
                        } else {
                            None
                        }
                    }
                    DualLeafSource::Materialized { .. } => None,
                }
            } else if k + 2 == mu {
                // The first product layer kept virtual: stream it like the
                // leaves (the caller checked its split has `sub_rows >= 4`).
                vlayer1.take().map(StreamFinal::Provider)
            } else {
                None
            };

            let (vl0, vl1, vr0, vr1, vl0_2, vl1_2, vr0_2, vr1_2) =
                if let Some(stream_final) = virtual_stream {
                    debug_assert!(k >= 2);
                    if prof {
                        match &stream_final {
                            StreamFinal::Virtual(vl) => {
                                let sum_c: usize = vl.counts.iter().sum();
                                lay_live_len = 4 * sum_c;
                                let pass_b =
                                    (sum_c * (size_of::<F128>() + size_of::<usize>())) as u64;
                                lay_bytes_r += 2 * pass_b;
                                if wiping && vl.w_buf.capacity() >= GV_POOL_MIN {
                                    lay_wipe_w += (sum_c * size_of::<F128>()) as u64;
                                }
                            }
                            StreamFinal::Provider(p) => {
                                let sum_l: usize = p.lens_l().iter().sum();
                                let sum_r: usize = p.lens_r().iter().sum();
                                lay_live_len = 2 * (sum_l + sum_r);
                                lay_bytes_r += 2 * p.stream_read_bytes();
                            }
                        }
                    }
                    let t_ph = Instant::now();
                    let eq0 = SplitEqGhash::new(&r_pt[1..k]);
                    let (plo0, phi0) = eq_prefix_sums(&eq0);
                    d_eq += t_ph.elapsed();

                    let t_ph = Instant::now();
                    let t_fin = prof.then(Instant::now);
                    let raw0 = match &stream_final {
                        StreamFinal::Virtual(vleaves) => {
                            vleaves.round0_message(weights, &eq0, &plo0, &phi0)
                        }
                        StreamFinal::Provider(p) => {
                            provider_round0_message(*p, weights, &eq0, &plo0, &phi0)
                        }
                    };
                    d_msg += t_ph.elapsed();

                    let t_ph = Instant::now();
                    let msg0 = (out.send(raw0.0), out.send(raw0.1));
                    ch.observe_f128(msg0.0);
                    ch.observe_f128(msg0.1);
                    let rho0 = grind_sample_neq_one(ch, grinding_nonces, grinding.round_bits);
                    rounds.push(msg0);
                    r_prime.push(rho0);

                    let t_eq1 = Instant::now();
                    let eq1 = SplitEqGhash::new(&r_pt[2..k]);
                    let (plo1, phi1) = eq_prefix_sums(&eq1);
                    let eq1_dur = t_eq1.elapsed();
                    d_eq += eq1_dur;

                    // Round 1 streamed too (no stored round-0 fold) when the
                    // layer has a round 2 and every half spans 8 rows.
                    let vround1 = match &stream_final {
                        StreamFinal::Provider(p) => {
                            k >= 3
                                && crate::bus_vround1_enabled()
                                && provider_split_geometry(*p).1 >= 8
                        }
                        StreamFinal::Virtual(_) => false,
                    };
                    let need0 = 1usize << (k - if vround1 { 2 } else { 1 });
                    ensure_cap(&mut cur0, &mut hw0, need0, &mut lay_wipe_w);
                    ensure_cap(&mut cur1, &mut hw1, need0, &mut lay_wipe_w);
                    let t_fin_msg0 = t_fin.map(|t| t.elapsed());
                    let mut first_round = 1;
                    let (mut cur_rows, mut pending_raw) = match stream_final {
                        StreamFinal::Virtual(vleaves) => {
                            let res = vleaves.round0_fold_and_msg1(
                                rho0,
                                weights,
                                &eq1,
                                &plo1,
                                &phi1,
                                &mut cur0,
                                &mut lens0,
                                &mut cur1,
                                &mut lens1,
                            );
                            vleaves.release_w();
                            res
                        }
                        StreamFinal::Provider(p) if vround1 => {
                            let raw1 =
                                provider_round1_message_virtual(p, rho0, weights, &eq1, &plo1, &phi1);
                            let msg1 = (out.send(raw1.0), out.send(raw1.1));
                            ch.observe_f128(msg1.0);
                            ch.observe_f128(msg1.1);
                            let rho1 = grind_sample_neq_one(ch, grinding_nonces, grinding.round_bits);
                            rounds.push(msg1);
                            r_prime.push(rho1);
                            let eq2 = SplitEqGhash::new(&r_pt[3..k]);
                            let (plo2, phi2) = eq_prefix_sums(&eq2);
                            first_round = 2;
                            provider_round01_fold_and_msg2(
                                p,
                                rho0,
                                rho1,
                                weights,
                                &eq2,
                                &plo2,
                                &phi2,
                                &mut cur0,
                                &mut lens0,
                                &mut cur1,
                                &mut lens1,
                            )
                        }
                        StreamFinal::Provider(p) => provider_round0_fold_and_msg1(
                            p,
                            rho0,
                            weights,
                            &eq1,
                            &plo1,
                            &phi1,
                            &mut cur0,
                            &mut lens0,
                            &mut cur1,
                            &mut lens1,
                        ),
                    };
                    if prof {
                        let out_1: usize = (0..4)
                            .map(|j| lens0[j].iter().sum::<usize>() + lens1[j].iter().sum::<usize>())
                            .sum();
                        lay_bytes_w += (out_1 * size_of::<F128>()) as u64;
                    }
                    d_fold += t_ph.elapsed().saturating_sub(eq1_dur);

                    let t_fin_fold0 = t_fin.map(|t| t.elapsed());
                    mark(&mut hw0, &lens0, cur_rows);
                    mark(&mut hw1, &lens1, cur_rows);
                    let mut boundary = None;
                    for i in first_round..k {
                        let t_ph = Instant::now();
                        let msg = (out.send(pending_raw.0), out.send(pending_raw.1));
                        ch.observe_f128(msg.0);
                        ch.observe_f128(msg.1);
                        let rho = grind_sample_neq_one(ch, grinding_nonces, grinding.round_bits);
                        rounds.push(msg);
                        r_prime.push(rho);

                        let ng = lens0[0].len();
                        if prof {
                            let cur_sum: usize = (0..4)
                                .map(|j| {
                                    lens0[j].iter().sum::<usize>() + lens1[j].iter().sum::<usize>()
                                })
                                .sum();
                            lay_bytes_r += (cur_sum * size_of::<F128>()) as u64;
                        }
                        if i + 1 == k {
                            let v0: [GView<'_>; 4] = from_fn(|j| GView {
                                buf: &cur0[j][..ng * cur_rows],
                                lens: lens0[j].clone(),
                                rows: cur_rows,
                            });
                            let v1: [GView<'_>; 4] = from_fn(|j| GView {
                                buf: &cur1[j][..ng * cur_rows],
                                lens: lens1[j].clone(),
                                rows: cur_rows,
                            });
                            boundary = Some((
                                gv_fold_last_one(&v0[0], rho),
                                gv_fold_last_one(&v0[1], rho),
                                gv_fold_last_one(&v0[2], rho),
                                gv_fold_last_one(&v0[3], rho),
                                gv_fold_last_one(&v1[0], rho),
                                gv_fold_last_one(&v1[1], rho),
                                gv_fold_last_one(&v1[2], rho),
                                gv_fold_last_one(&v1[3], rho),
                            ));
                            d_fold += t_ph.elapsed();
                            break;
                        }

                        let t_eqn = Instant::now();
                        let eq_next = SplitEqGhash::new(&r_pt[i + 2..k]);
                        let (plo_n, phi_n) = eq_prefix_sums(&eq_next);
                        let eqn_dur = t_eqn.elapsed();
                        d_eq += eqn_dur;

                        let need_i = 1usize << (k - 1 - i);
                        ensure_cap(&mut nxt0, &mut hwn0, need_i, &mut lay_wipe_w);
                        ensure_cap(&mut nxt1, &mut hwn1, need_i, &mut lay_wipe_w);
                        let next = {
                            let v0: [GView<'_>; 4] = from_fn(|j| GView {
                                buf: &cur0[j][..ng * cur_rows],
                                lens: lens0[j].clone(),
                                rows: cur_rows,
                            });
                            let v1: [GView<'_>; 4] = from_fn(|j| GView {
                                buf: &cur1[j][..ng * cur_rows],
                                lens: lens1[j].clone(),
                                rows: cur_rows,
                            });
                            gv_fold_and_message_dual(
                                [&v0[0], &v0[1], &v0[2], &v0[3]],
                                [&v1[0], &v1[1], &v1[2], &v1[3]],
                                rho,
                                weights,
                                &eq_next,
                                &plo_n,
                                &phi_n,
                                &mut nxt0,
                                &mut nxt_lens0,
                                &mut nxt1,
                                &mut nxt_lens1,
                            )
                        };
                        if prof {
                            let out_next: usize = (0..4)
                                .map(|j| {
                                    nxt_lens0[j].iter().sum::<usize>()
                                        + nxt_lens1[j].iter().sum::<usize>()
                                })
                                .sum();
                            lay_bytes_w += (out_next * size_of::<F128>()) as u64;
                        }
                        mark(&mut hwn0, &nxt_lens0, next.0);
                        mark(&mut hwn1, &nxt_lens1, next.0);
                        swap(&mut hw0, &mut hwn0);
                        swap(&mut hw1, &mut hwn1);
                        swap(&mut cur0, &mut nxt0);
                        swap(&mut cur1, &mut nxt1);
                        swap(&mut lens0, &mut nxt_lens0);
                        swap(&mut lens1, &mut nxt_lens1);
                        cur_rows = next.0;
                        pending_raw = next.1;
                        d_fold += t_ph.elapsed().saturating_sub(eqn_dur);
                    }
                    if let (Some(t), Some(m0), Some(f0)) = (t_fin, t_fin_msg0, t_fin_fold0) {
                        let all = t.elapsed();
                        eprintln!(
                            "    [gkr-prof {prof_tag}] final layer k={k}: msg0 {:.3} ms | fold0+msg1 {:.3} ms | rounds 1.. {:.3} ms",
                            m0.as_secs_f64() * 1e3,
                            (f0 - m0).as_secs_f64() * 1e3,
                            (all - f0).as_secs_f64() * 1e3,
                        );
                    }
                    boundary.expect("last round produced boundary values")
                } else {
                    let (l0_lay, r0_lay, l1_lay, r1_lay) = if k + 1 < mu {
                        (
                            l0_upper.pop().expect("upper layer"),
                            r0_upper.pop().expect("upper layer"),
                            l1_upper.pop().expect("upper layer"),
                            r1_upper.pop().expect("upper layer"),
                        )
                    } else {
                        match &mut leaf_src {
                            DualLeafSource::Materialized { held0, held1, rebuild1 } => {
                                let pair0 = held0.take().expect("leaf pair 0");
                                let pair1 = held1.take().unwrap_or_else(rebuild1);
                                (pair0.0, pair0.1, pair1.0, pair1.1)
                            }
                            DualLeafSource::Virtual(v) => {
                                v.take().expect("virtual leaves").materialize_all()
                            }
                            DualLeafSource::Provider(p) => {
                                materialize_provider(p.take().expect("leaf provider"))
                            }
                        }
                    };
                    if prof {
                        lay_live_len = l0_lay.lens.iter().sum::<usize>()
                            + r0_lay.lens.iter().sum::<usize>()
                            + l1_lay.lens.iter().sum::<usize>()
                            + r1_lay.lens.iter().sum::<usize>();
                        for lay in [&l0_lay, &r0_lay, &l1_lay, &r1_lay] {
                            if wiping {
                                let sum_l: usize = lay.lens.iter().sum();
                                lay_wipe_w += (sum_l * size_of::<F128>()) as u64;
                            }
                        }
                    }

                    if k == 0 {
                        if prof {
                            lay_bytes_r += (8 * size_of::<F128>()) as u64;
                        }
                        let (l0_0, l0_1) = l0_lay.split();
                        let (r0_0, r0_1) = r0_lay.split();
                        let (l1_0, l1_1) = l1_lay.split();
                        let (r1_0, r1_1) = r1_lay.split();
                        let out_vals = (
                            l0_0.val(0),
                            l0_1.val(0),
                            r0_0.val(0),
                            r0_1.val(0),
                            l1_0.val(0),
                            l1_1.val(0),
                            r1_0.val(0),
                            r1_1.val(0),
                        );
                        l0_lay.give();
                        r0_lay.give();
                        l1_lay.give();
                        r1_lay.give();
                        out_vals
                    } else if k == 1 {
                        if prof {
                            lay_bytes_r += (2 * lay_live_len * size_of::<F128>()) as u64;
                        }
                        let t_ph = Instant::now();
                        let eq0 = SplitEqGhash::new(&r_pt[1..k]);
                        let (plo0, phi0) = eq_prefix_sums(&eq0);
                        d_eq += t_ph.elapsed();

                        let t_ph = Instant::now();
                        let (l0_0, l0_1) = l0_lay.split();
                        let (r0_0, r0_1) = r0_lay.split();
                        let (l1_0, l1_1) = l1_lay.split();
                        let (r1_0, r1_1) = r1_lay.split();
                        let raw0 = gv_message_dual(
                            [&l0_0, &l0_1, &r0_0, &r0_1],
                            [&l1_0, &l1_1, &r1_0, &r1_1],
                            weights,
                            &eq0,
                            &plo0,
                            &phi0,
                        );
                        d_msg += t_ph.elapsed();

                        let t_ph = Instant::now();
                        let msg0 = (out.send(raw0.0), out.send(raw0.1));
                        ch.observe_f128(msg0.0);
                        ch.observe_f128(msg0.1);
                        let rho0 = grind_sample_neq_one(ch, grinding_nonces, grinding.round_bits);
                        rounds.push(msg0);
                        r_prime.push(rho0);

                        let out_vals = (
                            gv_fold_last_one(&l0_0, rho0),
                            gv_fold_last_one(&l0_1, rho0),
                            gv_fold_last_one(&r0_0, rho0),
                            gv_fold_last_one(&r0_1, rho0),
                            gv_fold_last_one(&l1_0, rho0),
                            gv_fold_last_one(&l1_1, rho0),
                            gv_fold_last_one(&r1_0, rho0),
                            gv_fold_last_one(&r1_1, rho0),
                        );
                        drop((l0_0, l0_1, r0_0, r0_1, l1_0, l1_1, r1_0, r1_1));
                        l0_lay.give();
                        r0_lay.give();
                        l1_lay.give();
                        r1_lay.give();
                        d_fold += t_ph.elapsed();
                        out_vals
                    } else {
                        if prof {
                            // Round 0 msg + Round 0 fused fold both read `l0_lay..r1_lay`.
                            lay_bytes_r += (2 * lay_live_len * size_of::<F128>()) as u64;
                        }
                        let t_ph = Instant::now();
                        let t_mat = prof.then(Instant::now);
                        let eq0 = SplitEqGhash::new(&r_pt[1..k]);
                        let (plo0, phi0) = eq_prefix_sums(&eq0);
                        d_eq += t_ph.elapsed();

                        let t_ph = Instant::now();
                        let raw0 = {
                            let (l0_0, l0_1) = l0_lay.split();
                            let (r0_0, r0_1) = r0_lay.split();
                            let (l1_0, l1_1) = l1_lay.split();
                            let (r1_0, r1_1) = r1_lay.split();
                            gv_message_dual(
                                [&l0_0, &l0_1, &r0_0, &r0_1],
                                [&l1_0, &l1_1, &r1_0, &r1_1],
                                weights,
                                &eq0,
                                &plo0,
                                &phi0,
                            )
                        };
                        d_msg += t_ph.elapsed();

                        let t_ph = Instant::now();
                        let msg0 = (out.send(raw0.0), out.send(raw0.1));
                        ch.observe_f128(msg0.0);
                        ch.observe_f128(msg0.1);
                        let rho0 = grind_sample_neq_one(ch, grinding_nonces, grinding.round_bits);
                        rounds.push(msg0);
                        r_prime.push(rho0);

                        let t_mat_msg0 = t_mat.map(|t| t.elapsed());
                        let t_eq1 = Instant::now();
                        let eq1 = SplitEqGhash::new(&r_pt[2..k]);
                        let (plo1, phi1) = eq_prefix_sums(&eq1);
                        let eq1_dur = t_eq1.elapsed();
                        d_eq += eq1_dur;

                        let need0 = 1usize << (k - 1);
                        ensure_cap(&mut cur0, &mut hw0, need0, &mut lay_wipe_w);
                        ensure_cap(&mut cur1, &mut hw1, need0, &mut lay_wipe_w);
                        let (mut cur_rows, mut pending_raw) = {
                            let (l0_0, l0_1) = l0_lay.split();
                            let (r0_0, r0_1) = r0_lay.split();
                            let (l1_0, l1_1) = l1_lay.split();
                            let (r1_0, r1_1) = r1_lay.split();
                            gv_fold_and_message_dual(
                                [&l0_0, &l0_1, &r0_0, &r0_1],
                                [&l1_0, &l1_1, &r1_0, &r1_1],
                                rho0,
                                weights,
                                &eq1,
                                &plo1,
                                &phi1,
                                &mut cur0,
                                &mut lens0,
                                &mut cur1,
                                &mut lens1,
                            )
                        };
                        if prof {
                            let out_1: usize = (0..4)
                                .map(|j| {
                                    lens0[j].iter().sum::<usize>() + lens1[j].iter().sum::<usize>()
                                })
                                .sum();
                            lay_bytes_w += (out_1 * size_of::<F128>()) as u64;
                        }
                        l0_lay.give();
                        r0_lay.give();
                        l1_lay.give();
                        r1_lay.give();
                        d_fold += t_ph.elapsed().saturating_sub(eq1_dur);

                        let t_mat_fold0 = t_mat.map(|t| t.elapsed());
                        mark(&mut hw0, &lens0, cur_rows);
                        mark(&mut hw1, &lens1, cur_rows);
                        let mut boundary = None;
                        for i in 1..k {
                            let t_ph = Instant::now();
                            let msg = (out.send(pending_raw.0), out.send(pending_raw.1));
                            ch.observe_f128(msg.0);
                            ch.observe_f128(msg.1);
                            let rho = grind_sample_neq_one(ch, grinding_nonces, grinding.round_bits);
                            rounds.push(msg);
                            r_prime.push(rho);

                            let ng = lens0[0].len();
                            if prof {
                                let cur_sum: usize = (0..4)
                                    .map(|j| {
                                        lens0[j].iter().sum::<usize>()
                                            + lens1[j].iter().sum::<usize>()
                                    })
                                    .sum();
                                lay_bytes_r += (cur_sum * size_of::<F128>()) as u64;
                            }
                            if i + 1 == k {
                                let v0: [GView<'_>; 4] = from_fn(|j| GView {
                                    buf: &cur0[j][..ng * cur_rows],
                                    lens: lens0[j].clone(),
                                    rows: cur_rows,
                                });
                                let v1: [GView<'_>; 4] = from_fn(|j| GView {
                                    buf: &cur1[j][..ng * cur_rows],
                                    lens: lens1[j].clone(),
                                    rows: cur_rows,
                                });
                                boundary = Some((
                                    gv_fold_last_one(&v0[0], rho),
                                    gv_fold_last_one(&v0[1], rho),
                                    gv_fold_last_one(&v0[2], rho),
                                    gv_fold_last_one(&v0[3], rho),
                                    gv_fold_last_one(&v1[0], rho),
                                    gv_fold_last_one(&v1[1], rho),
                                    gv_fold_last_one(&v1[2], rho),
                                    gv_fold_last_one(&v1[3], rho),
                                ));
                                d_fold += t_ph.elapsed();
                                break;
                            }

                            let t_eqn = Instant::now();
                            let eq_next = SplitEqGhash::new(&r_pt[i + 2..k]);
                            let (plo_n, phi_n) = eq_prefix_sums(&eq_next);
                            let eqn_dur = t_eqn.elapsed();
                            d_eq += eqn_dur;

                            let need_i = 1usize << (k - 1 - i);
                            ensure_cap(&mut nxt0, &mut hwn0, need_i, &mut lay_wipe_w);
                            ensure_cap(&mut nxt1, &mut hwn1, need_i, &mut lay_wipe_w);
                            let next = {
                                let v0: [GView<'_>; 4] = from_fn(|j| GView {
                                    buf: &cur0[j][..ng * cur_rows],
                                    lens: lens0[j].clone(),
                                    rows: cur_rows,
                                });
                                let v1: [GView<'_>; 4] = from_fn(|j| GView {
                                    buf: &cur1[j][..ng * cur_rows],
                                    lens: lens1[j].clone(),
                                    rows: cur_rows,
                                });
                                gv_fold_and_message_dual(
                                    [&v0[0], &v0[1], &v0[2], &v0[3]],
                                    [&v1[0], &v1[1], &v1[2], &v1[3]],
                                    rho,
                                    weights,
                                    &eq_next,
                                    &plo_n,
                                    &phi_n,
                                    &mut nxt0,
                                    &mut nxt_lens0,
                                    &mut nxt1,
                                    &mut nxt_lens1,
                                )
                            };
                            if prof {
                                let out_next: usize = (0..4)
                                    .map(|j| {
                                        nxt_lens0[j].iter().sum::<usize>()
                                            + nxt_lens1[j].iter().sum::<usize>()
                                    })
                                    .sum();
                                lay_bytes_w += (out_next * size_of::<F128>()) as u64;
                            }
                            mark(&mut hwn0, &nxt_lens0, next.0);
                            mark(&mut hwn1, &nxt_lens1, next.0);
                            swap(&mut hw0, &mut hwn0);
                            swap(&mut hw1, &mut hwn1);
                            swap(&mut cur0, &mut nxt0);
                            swap(&mut cur1, &mut nxt1);
                            swap(&mut lens0, &mut nxt_lens0);
                            swap(&mut lens1, &mut nxt_lens1);
                            cur_rows = next.0;
                            pending_raw = next.1;
                            d_fold += t_ph.elapsed().saturating_sub(eqn_dur);
                        }
                        if let (Some(t), Some(m0), Some(f0)) = (t_mat, t_mat_msg0, t_mat_fold0) {
                            let all = t.elapsed();
                            if all.as_secs_f64() > 5e-3 {
                                eprintln!(
                                    "    [gkr-prof {prof_tag}] layer k={k}: msg0 {:.3} ms | fold0+msg1 {:.3} ms | rounds 1.. {:.3} ms",
                                    m0.as_secs_f64() * 1e3,
                                    (f0 - m0).as_secs_f64() * 1e3,
                                    (all - f0).as_secs_f64() * 1e3,
                                );
                            }
                        }
                        boundary.expect("last round produced boundary values")
                    }
                };

            let sent = [vl0, vl1, vr0, vr1, vl0_2, vl1_2, vr0_2, vr1_2].map(|v| out.send(v));
            for v in sent {
                ch.observe_f128(v);
            }
            layers.push(DualBatchedLayerProof {
                rounds,
                vl0: sent[0],
                vl1: sent[1],
                vr0: sent[2],
                vr1: sent[3],
                vl0_2: sent[4],
                vl1_2: sent[5],
                vr0_2: sent[6],
                vr1_2: sent[7],
            });
            let c_k = grind_sample_neq_one(ch, grinding_nonces, grinding.close_bits);
            let one_plus_c = F128::ONE + c_k;
            claim_l0 = one_plus_c * vl0 + c_k * vl1;
            claim_r0 = one_plus_c * vr0 + c_k * vr1;
            claim_l1 = one_plus_c * vl0_2 + c_k * vl1_2;
            claim_r1 = one_plus_c * vr0_2 + c_k * vr1_2;
            r_prime.push(c_k);
            r_pt = r_prime;

            if let Some(tl) = t_lay {
                let wall_ns = tl.elapsed().as_nanos() as u64;
                let cpu_ns = cpu_lay0
                    .and_then(|c0| crate::process_cpu_ns().map(|c1| c1.saturating_sub(c0)))
                    .unwrap_or(0);
                let busy = if wall_ns > 0 {
                    (cpu_ns as f64) / (wall_ns as f64)
                } else {
                    0.0
                };
                let total_w = lay_bytes_w + lay_wipe_w;
                eprintln!(
                    "    [gkr-prof {prof_tag}] layer k={k:2}/{mu} (cap4=2^{}): live_len={lay_live_len} \
                     bytes_read={lay_bytes_r} ({:.2} MiB) bytes_written={total_w} \
                     (fold={:.2} MiB + wipe={:.2} MiB) time={:.3} ms busy_threads={busy:.2}",
                    k + 3,
                    lay_bytes_r as f64 / (1024.0 * 1024.0),
                    lay_bytes_w as f64 / (1024.0 * 1024.0),
                    lay_wipe_w as f64 / (1024.0 * 1024.0),
                    wall_ns as f64 / 1e6,
                );
            }
        }

        let t_wipe = prof.then(Instant::now);
        let cpu_wipe0 = if prof { crate::process_cpu_ns() } else { None };
        let mut end_wipe_cap_bytes = 0u64;
        for (arr, hw) in [(cur0, hw0), (cur1, hw1), (nxt0, hwn0), (nxt1, hwn1)] {
            for (b, h) in arr.into_iter().zip(hw) {
                if prof && wiping && b.capacity() >= GV_POOL_MIN {
                    end_wipe_cap_bytes += (h * size_of::<F128>()) as u64;
                }
                give_scratch_buf_written(b, h);
            }
        }
        if let Some(tw) = t_wipe {
            let wall_ns = tw.elapsed().as_nanos() as u64;
            let cpu_ns = cpu_wipe0
                .and_then(|c0| crate::process_cpu_ns().map(|c1| c1.saturating_sub(c0)))
                .unwrap_or(0);
            let busy = if wall_ns > 0 {
                (cpu_ns as f64) / (wall_ns as f64)
            } else {
                0.0
            };
            eprintln!(
                "    [gkr-prof {prof_tag}] scratch_release (16 bufs, written={:.1} MiB): \
                 time={:.3} ms busy_threads={busy:.2}",
                end_wipe_cap_bytes as f64 / (1024.0 * 1024.0),
                wall_ns as f64 / 1e6,
            );
        }
    }

    if trace_on() {
        let tot = t_sc_total.elapsed();
        eprintln!(
            "  [prod-gkr]     dual sumcheck split (fuse={fuse_rounds}): eq-prep {:7.3} ms | \
             round0-msg {:7.3} | folds+fused+fs {:7.3} | layer misc {:7.3}",
            d_eq.as_secs_f64() * 1e3,
            d_msg.as_secs_f64() * 1e3,
            d_fold.as_secs_f64() * 1e3,
            (tot.saturating_sub(d_eq + d_msg + d_fold)).as_secs_f64() * 1e3,
        );
    }

    DualGroupedReduction {
        top_lhs,
        top_rhs,
        top_lhs2,
        top_rhs2,
        top_inv,
        top_inv2,
        layers,
        rho: r_pt,
        claim_l0,
        claim_r0,
        claim_l1,
        claim_r1,
    }
}

#[allow(clippy::too_many_arguments)]
fn reduce_grouped_dual_with<C: Challenger>(
    mu: usize,
    build0: impl FnOnce() -> (GVec, GVec),
    mut build1: impl FnMut() -> (GVec, GVec),
    low_mem: bool,
    fuse_rounds: bool,
    grinding: BatchedGrinding,
    grinding_nonces: &mut Vec<u64>,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> DualGroupedReduction {
    let mut t = Instant::now();
    let (lhs1, rhs1) = build1();
    debug_assert_eq!((lhs1.rows, lhs1.lens.len()), (rhs1.rows, rhs1.lens.len()));
    debug_assert_eq!(lhs1.rows * lhs1.lens.len(), 1usize << mu);
    let (l1_upper, raw_lhs2) = build_upper_layers(&lhs1, mu);
    let (r1_upper, raw_rhs2) = build_upper_layers(&rhs1, mu);
    let held1 = if low_mem && mu > 1 {
        lhs1.give();
        rhs1.give();
        None
    } else {
        Some((lhs1, rhs1))
    };

    let (lhs0, rhs0) = build0();
    debug_assert_eq!((lhs0.rows, lhs0.lens.len()), (rhs0.rows, rhs0.lens.len()));
    debug_assert_eq!(lhs0.rows * lhs0.lens.len(), 1usize << mu);
    let (l0_upper, raw_lhs) = build_upper_layers(&lhs0, mu);
    let (r0_upper, raw_rhs) = build_upper_layers(&rhs0, mu);
    let held0 = Some((lhs0, rhs0));
    tp(&mut t, "  build-layers(dual)");

    let r = reduce_grouped_dual_core(
        mu,
        l0_upper,
        r0_upper,
        l1_upper,
        r1_upper,
        raw_lhs,
        raw_rhs,
        raw_lhs2,
        raw_rhs2,
        DualLeafSource::Materialized {
            held0,
            held1,
            rebuild1: &mut build1,
        },
        None,
        fuse_rounds,
        grinding,
        grinding_nonces,
        out,
        ch,
    );
    tp(&mut t, "layer-sumchecks(dual)");
    r
}

/// Dual-fingerprint masked batched product-GKR prover reading sparse per-group
/// `live_sigma` (`live_sigma[iota].len() == m.counts[iota]`), with zero `2^mu`
/// dense permutation table in memory. By default (`FLOCK_GKR_FUSE` != `0`) the
/// four leaf vectors are evaluated on the fly from `(w_buf, live_sigma)` during
/// layer-1 construction and the final layer's round 0, and each sum-check round
/// fuses its fold with the next round's message across both tree pairs.
pub(crate) fn prove_batched_dual_outbox_live_sigma<C: Challenger>(
    w_buf: Vec<F128>,
    live_sigma: &[Vec<usize>],
    m: &LiveMask,
    grinding: BatchedGrinding,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> (ProductGkrBatchedProofZk, ProductGkrBatchedClaim) {
    let n = w_buf.len();
    assert!(n.is_power_of_two() && n >= 2, "need N = 2^μ ≥ 2");
    assert_eq!(
        grinding.fingerprint_bits, 0,
        "dual-fingerprint product-GKR uses algebraic soundness without fingerprint PoW"
    );
    let mu = n.trailing_zeros() as usize;
    assert!(mu <= 64, "s_id-as-index needs μ ≤ 64");
    assert_eq!(m.counts.len() << m.nu, n, "mask spans the leaf space");
    assert_eq!(live_sigma.len(), m.counts.len(), "live_sigma group count");

    let mut t = Instant::now();
    ch.observe_label(DOMAIN_BATCHED);
    let mut grinding_nonces = Vec::with_capacity(layer_nonce_count(grinding, mu));
    let fp = ch.sample_f128_vec(4);
    let (alpha0, beta0, alpha1, beta1) = (fp[0], fp[1], fp[2], fp[3]);

    let tag = |i: usize| F128::new(i as u64, 0);
    let rows = 1usize << m.nu;
    let fuse = crate::gkr_fuse_enabled();

    let r = if fuse && mu >= 2 {
        let vleaves = VirtualDualLeaves::new(
            w_buf,
            live_sigma,
            &m.counts,
            rows,
            alpha0,
            beta0,
            alpha1,
            beta1,
        );
        // Layers 1..=T+1 in one fused pass when layer 1 has at least 2^T
        // groups (and the tree is tall enough); otherwise layer 1 alone.
        let groups1 = m.counts.len() / 2;
        let levels = if groups1 >= 2 && groups1.is_power_of_two() {
            crate::gkr_build_fuse_levels()
                .min(groups1.trailing_zeros() as usize)
                .min(mu.saturating_sub(2))
        } else {
            0
        };
        let [l0_lay1, r0_lay1, l1_lay1, r1_lay1] = if levels >= 1 {
            vleaves.build_layers_fused(levels)
        } else {
            let (a, b, c, d) = vleaves.build_layer1();
            [vec![a], vec![b], vec![c], vec![d]]
        };
        // The four trees are independent: build them side by side, so the
        // short top layers of one tree (below the parallel gate) overlap
        // with the others instead of running one tree after another.
        let (
            ((l1_upper, raw_lhs2), (r1_upper, raw_rhs2)),
            ((l0_upper, raw_lhs), (r0_upper, raw_rhs)),
        ) = rayon::join(
            || {
                rayon::join(
                    || build_upper_from_prefix(l1_lay1, mu),
                    || build_upper_from_prefix(r1_lay1, mu),
                )
            },
            || {
                rayon::join(
                    || build_upper_from_prefix(l0_lay1, mu),
                    || build_upper_from_prefix(r0_lay1, mu),
                )
            },
        );
        tp(&mut t, "  build-layers(virtual)");
        let r = reduce_grouped_dual_core(
            mu,
            l0_upper,
            r0_upper,
            l1_upper,
            r1_upper,
            raw_lhs,
            raw_rhs,
            raw_lhs2,
            raw_rhs2,
            DualLeafSource::Virtual(Some(vleaves)),
            None,
            true,
            grinding,
            &mut grinding_nonces,
            out,
            ch,
        );
        tp(&mut t, "layer-sumchecks(virtual)");
        r
    } else {
        let build_pair = |alpha: F128, beta: F128, w: &[F128]| -> (GVec, GVec) {
            let mut lhs_buf = take_gvec_buf(n);
            let mut rhs_buf = take_gvec_buf(n);
            const LEAF_CH: usize = 1 << 14;
            lhs_buf[..n]
                .par_chunks_mut(rows)
                .zip(rhs_buf[..n].par_chunks_mut(rows))
                .enumerate()
                .for_each(|(iota, (lg, rg))| {
                    let cnt = m.counts[iota];
                    let sig_grp = &live_sigma[iota];
                    debug_assert_eq!(sig_grp.len(), cnt);
                    let base = iota * rows;
                    lg[..cnt]
                        .par_chunks_mut(LEAF_CH)
                        .zip(rg[..cnt].par_chunks_mut(LEAF_CH))
                        .enumerate()
                        .for_each(|(ci, (lc, rc))| {
                            let off = ci * LEAF_CH;
                            let start = base + off;
                            let sig_slice = &sig_grp[off..off + lc.len()];
                            for (i, ((l, r), &sx)) in
                                lc.iter_mut().zip(rc.iter_mut()).zip(sig_slice).enumerate()
                            {
                                let x = start + i;
                                let wx = w[x];
                                *l = wx + alpha * tag(x) + beta;
                                *r = wx + alpha * tag(sx) + beta;
                            }
                        });
                });
            (
                GVec {
                    buf: lhs_buf,
                    lens: m.counts.clone(),
                    rows,
                },
                GVec {
                    buf: rhs_buf,
                    lens: m.counts.clone(),
                    rows,
                },
            )
        };
        let low_mem = crate::low_memory() && mu > 1;
        if low_mem {
            let w_cell = core::cell::RefCell::new(Some(w_buf));
            let mut calls = 0usize;
            reduce_grouped_dual_with(
                mu,
                || {
                    let borrow = w_cell.borrow();
                    build_pair(alpha0, beta0, borrow.as_ref().expect("w_buf live"))
                },
                || {
                    calls += 1;
                    let pair = {
                        let borrow = w_cell.borrow();
                        build_pair(alpha1, beta1, borrow.as_ref().expect("w_buf live"))
                    };
                    if calls >= 2 {
                        give_f128_prefixes(
                            w_cell.borrow_mut().take().expect("w_buf live"),
                            rows,
                            &m.counts,
                        );
                    }
                    pair
                },
                true,
                fuse,
                grinding,
                &mut grinding_nonces,
                out,
                ch,
            )
        } else {
            let mut lhs0_buf = take_gvec_buf(n);
            let mut rhs0_buf = take_gvec_buf(n);
            let mut lhs1_buf = take_gvec_buf(n);
            let mut rhs1_buf = take_gvec_buf(n);
            const LEAF_CH: usize = 1 << 14;
            lhs0_buf[..n]
                .par_chunks_mut(rows)
                .zip(rhs0_buf[..n].par_chunks_mut(rows))
                .zip(lhs1_buf[..n].par_chunks_mut(rows))
                .zip(rhs1_buf[..n].par_chunks_mut(rows))
                .enumerate()
                .for_each(|(iota, (((lg0, rg0), lg1), rg1))| {
                    let cnt = m.counts[iota];
                    let sig_grp = &live_sigma[iota];
                    debug_assert_eq!(sig_grp.len(), cnt);
                    let base = iota * rows;
                    lg0[..cnt]
                        .par_chunks_mut(LEAF_CH)
                        .zip(rg0[..cnt].par_chunks_mut(LEAF_CH))
                        .zip(lg1[..cnt].par_chunks_mut(LEAF_CH))
                        .zip(rg1[..cnt].par_chunks_mut(LEAF_CH))
                        .enumerate()
                        .for_each(|(ci, (((lc0, rc0), lc1), rc1))| {
                            let off = ci * LEAF_CH;
                            let start = base + off;
                            let sig_slice = &sig_grp[off..off + lc0.len()];
                            for (i, ((((l0, r0), l1), r1), &sx)) in lc0
                                .iter_mut()
                                .zip(rc0.iter_mut())
                                .zip(lc1.iter_mut())
                                .zip(rc1.iter_mut())
                                .zip(sig_slice)
                                .enumerate()
                            {
                                let x = start + i;
                                let wx = w_buf[x];
                                let tx = tag(x);
                                let tsx = tag(sx);
                                *l0 = wx + alpha0 * tx + beta0;
                                *r0 = wx + alpha0 * tsx + beta0;
                                *l1 = wx + alpha1 * tx + beta1;
                                *r1 = wx + alpha1 * tsx + beta1;
                            }
                        });
                });
            give_f128_prefixes(w_buf, rows, &m.counts);
            tp(&mut t, "  leaves(dual)");
            let wrap = |buf: Vec<F128>| GVec {
                buf,
                lens: m.counts.clone(),
                rows,
            };
            let mut pair1 = Some((wrap(lhs1_buf), wrap(rhs1_buf)));
            reduce_grouped_dual_with(
                mu,
                || (wrap(lhs0_buf), wrap(rhs0_buf)),
                || pair1.take().expect("built once"),
                false,
                fuse,
                grinding,
                &mut grinding_nonces,
                out,
                ch,
            )
        }
    };

    let basis = s_id_basis(mu);
    let s_sigma_eval = sparse_live_sigma_eval(live_sigma, m, &r.rho);
    let lv = m.live_eval(&r.rho);
    let mid = m.masked_id_eval(&basis, &r.rho);
    let tail0 = (beta0 + F128::ONE) * lv + F128::ONE;
    let tail1 = (beta1 + F128::ONE) * lv + F128::ONE;
    let f_eval = r.claim_l0 + alpha0 * mid + tail0;
    let g_eval = r.claim_r0 + alpha0 * s_sigma_eval + tail0;
    debug_assert_eq!(f_eval, r.claim_l1 + alpha1 * mid + tail1);
    debug_assert_eq!(g_eval, r.claim_r1 + alpha1 * s_sigma_eval + tail1);

    let (f_sent, g_sent) = (out.send(f_eval), out.send(g_eval));
    observe_evals(ch, &[f_sent, g_sent, s_sigma_eval]);
    tp(&mut t, "evals(dual)");

    let proof = ProductGkrBatchedProofZk {
        top_lhs: r.top_lhs,
        top_rhs: r.top_rhs,
        top_lhs2: r.top_lhs2,
        top_rhs2: r.top_rhs2,
        top_inv: r.top_inv,
        top_inv2: r.top_inv2,
        layers: r.layers,
        f_eval: f_sent,
        g_eval: g_sent,
        s_sigma_eval,
        grinding_nonces,
    };
    let claim = ProductGkrBatchedClaim {
        rho: r.rho,
        f_eval,
        g_eval,
        s_sigma_eval,
    };
    (proof, claim)
}

/// Dual-fingerprint zero-knowledge batched product-GKR prover over sparse `live_sigma`.
pub fn prove_batched_dual_zk<C: Challenger>(
    w: &[F128],
    live_sigma: &[Vec<usize>],
    live: &LiveMask,
    grinding: BatchedGrinding,
    pads: &mut PadStream<'_>,
    ch: &mut C,
) -> Result<(ProductGkrBatchedProofZk, ProductGkrBatchedClaim, Vec<F128>), ZkError> {
    let mu = w.len().trailing_zeros() as usize;
    let mut out = Outbox::padded(pads);
    ensure_pads(&out, dual_batched_pad_count(mu))?;
    let rows = 1usize << live.nu;
    let mut w_buf = take_f128(w.len());
    for (iota, &cnt) in live.counts.iter().enumerate() {
        let base = iota * rows;
        w_buf[base..base + cnt].copy_from_slice(&w[base..base + cnt]);
    }
    let (proof, claim) =
        prove_batched_dual_outbox_live_sigma(w_buf, live_sigma, live, grinding, &mut out, ch);
    Ok((proof, claim, out.into_unmasked()))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn verify_reduction_dual_in_mode<C, I, S, P>(
    top_lhs: F128,
    top_rhs: F128,
    top_lhs2: F128,
    top_rhs2: F128,
    top_inv: F128,
    top_inv2: F128,
    layers: &[DualBatchedLayerProof],
    grinding: BatchedGrinding,
    nonces: &mut NonceReader<'_>,
    ch: &mut C,
    inbox: &mut I,
    checks: &mut S,
    products: &mut P,
) -> Result<(Vec<F128>, I::Value, I::Value, I::Value, I::Value), ProductGkrError>
where
    C: Challenger,
    I: MsgInbox,
    S: ConstraintSink<I::Value>,
    P: ProductSink<I::Value>,
{
    for r in [top_lhs, top_rhs, top_lhs2, top_rhs2, top_inv, top_inv2] {
        ch.observe_f128(r);
    }
    if top_lhs != top_rhs || top_lhs2 != top_rhs2 {
        return Err(ProductGkrError::ProductMismatch);
    }
    if top_inv == F128::ZERO || top_inv2 == F128::ZERO {
        return Err(ProductGkrError::ZeroProduct);
    }

    let pad = ProductGkrError::Pad;
    let root0 = inbox.receive(top_lhs).map_err(pad)?;
    let root1 = inbox.receive(top_lhs2).map_err(pad)?;
    let h_inv0 = inbox.receive(F128::ZERO).map_err(pad)?;
    let h_inv1 = inbox.receive(F128::ZERO).map_err(pad)?;
    let nz0 = products
        .product(&root0, &h_inv0, DUAL_ROOT_PRODUCT_LABELS[0])
        .map_err(pad)?;
    check_eq(
        checks,
        &nz0,
        &I::Value::from_public(top_inv),
        "product top nonzero",
        ProductGkrError::ZeroProduct,
    )?;
    let nz1 = products
        .product(&root1, &h_inv1, DUAL_ROOT_PRODUCT_LABELS[1])
        .map_err(pad)?;
    check_eq(
        checks,
        &nz1,
        &I::Value::from_public(top_inv2),
        "product top nonzero 2",
        ProductGkrError::ZeroProduct,
    )?;
    let mut claim_l0 = root0.clone();
    let mut claim_r0 = root0;
    let mut claim_l1 = root1.clone();
    let mut claim_r1 = root1;
    let mut r_pt: Vec<F128> = Vec::new();
    for (k, layer) in layers.iter().enumerate() {
        if layer.rounds.len() != k {
            return Err(ProductGkrError::MalformedProof);
        }
        let lam = nonces.sample_vec(ch, grinding.lambda_bits, 3)?;
        let [lam_r0, lam_l1, lam_r1] = [lam[0], lam[1], lam[2]];
        let mut c_run =
            claim_l0 + claim_r0 * lam_r0 + claim_l1 * lam_l1 + claim_r1 * lam_r1;
        let mut r_prime = Vec::with_capacity(k + 1);
        for i in 0..k {
            let (g1_sent, g_inf_sent) = layer.rounds[i];
            let g1 = inbox.receive(g1_sent).map_err(pad)?;
            let g_inf = inbox.receive(g_inf_sent).map_err(pad)?;
            let r_eq = r_pt[i];
            let one_plus_r_eq = F128::ONE + r_eq;
            if one_plus_r_eq.is_zero() {
                return Err(ProductGkrError::LayerCheckFailed);
            }
            let g0 = (c_run + g1.clone() * r_eq) * one_plus_r_eq.inv();
            ch.observe_f128(g1_sent);
            ch.observe_f128(g_inf_sent);
            let rho = nonces.sample_neq_one(ch, grinding.round_bits)?;
            r_prime.push(rho);
            let one_plus_rho = F128::ONE + rho;
            c_run = g0 * one_plus_rho + g1 * rho + g_inf * (rho * one_plus_rho);
        }
        let sent = [
            layer.vl0,
            layer.vl1,
            layer.vr0,
            layer.vr1,
            layer.vl0_2,
            layer.vl1_2,
            layer.vr0_2,
            layer.vr1_2,
        ];
        let vals: Vec<I::Value> = sent
            .iter()
            .map(|&v| inbox.receive(v).map_err(pad))
            .collect::<Result<_, _>>()?;
        for v in sent {
            ch.observe_f128(v);
        }
        let p_l0 = products
            .product(&vals[0], &vals[1], DUAL_LAYER_PRODUCT_LABELS[0])
            .map_err(pad)?;
        let p_r0 = products
            .product(&vals[2], &vals[3], DUAL_LAYER_PRODUCT_LABELS[1])
            .map_err(pad)?;
        let p_l1 = products
            .product(&vals[4], &vals[5], DUAL_LAYER_PRODUCT_LABELS[2])
            .map_err(pad)?;
        let p_r1 = products
            .product(&vals[6], &vals[7], DUAL_LAYER_PRODUCT_LABELS[3])
            .map_err(pad)?;
        let gate = p_l0 + p_r0 * lam_r0 + p_l1 * lam_l1 + p_r1 * lam_r1;
        check_eq(
            checks,
            &c_run,
            &gate,
            "product layer gate",
            ProductGkrError::LayerCheckFailed,
        )?;
        let c_k = nonces.sample_neq_one(ch, grinding.close_bits)?;
        let one_plus_c = F128::ONE + c_k;
        claim_l0 = vals[0].clone() * one_plus_c + vals[1].clone() * c_k;
        claim_r0 = vals[2].clone() * one_plus_c + vals[3].clone() * c_k;
        claim_l1 = vals[4].clone() * one_plus_c + vals[5].clone() * c_k;
        claim_r1 = vals[6].clone() * one_plus_c + vals[7].clone() * c_k;
        r_prime.push(c_k);
        r_pt = r_prime;
    }
    Ok((r_pt, claim_l0, claim_r0, claim_l1, claim_r1))
}

/// Dual-fingerprint counterpart of [`verify_batched_with_live_sigma_in_mode`].
#[allow(clippy::too_many_arguments)]
pub fn verify_batched_dual_with_live_sigma_in_mode<C, I, S, P>(
    mu: usize,
    proof: &ProductGkrBatchedProofZk,
    live_sigma: &[Vec<usize>],
    live: &LiveMask,
    grinding: BatchedGrinding,
    ch: &mut C,
    inbox: &mut I,
    checks: &mut S,
    products: &mut P,
) -> Result<ProductGkrBatchedClaim<I::Value>, ProductGkrError>
where
    C: Challenger,
    I: MsgInbox,
    S: ConstraintSink<I::Value>,
    P: ProductSink<I::Value>,
{
    assert_eq!(live_sigma.len(), live.counts.len(), "live_sigma group count");
    if proof.layers.len() != mu {
        return Err(ProductGkrError::MalformedProof);
    }
    if grinding.fingerprint_bits != 0
        || proof.grinding_nonces.len() != layer_nonce_count(grinding, mu)
    {
        return Err(ProductGkrError::InvalidGrinding);
    }
    let mut nonces = NonceReader::new(&proof.grinding_nonces);

    ch.observe_label(DOMAIN_BATCHED);
    let fp = ch.sample_f128_vec(4);
    let (alpha0, beta0, alpha1, beta1) = (fp[0], fp[1], fp[2], fp[3]);
    if (alpha0, beta0) == (alpha1, beta1) {
        return Err(ProductGkrError::ZeroProduct);
    }

    let (r_pt, claim_l0, claim_r0, claim_l1, claim_r1) = verify_reduction_dual_in_mode(
        proof.top_lhs,
        proof.top_rhs,
        proof.top_lhs2,
        proof.top_rhs2,
        proof.top_inv,
        proof.top_inv2,
        &proof.layers,
        grinding,
        &mut nonces,
        ch,
        inbox,
        checks,
        products,
    )?;
    let f_eval = inbox.receive(proof.f_eval).map_err(ProductGkrError::Pad)?;
    let g_eval = inbox.receive(proof.g_eval).map_err(ProductGkrError::Pad)?;

    let basis = s_id_basis(mu);
    let s_sigma = sparse_live_sigma_eval(live_sigma, live, &r_pt);
    if I::PADDED && proof.s_sigma_eval != s_sigma {
        return Err(ProductGkrError::InputMismatch);
    }
    let lv = live.live_eval(&r_pt);
    let mid = live.masked_id_eval(&basis, &r_pt);
    let tail0 = (beta0 + F128::ONE) * lv + F128::ONE;
    let tail1 = (beta1 + F128::ONE) * lv + F128::ONE;

    check_eq(
        checks,
        &claim_l0,
        &(f_eval.clone() + (alpha0 * mid + tail0)),
        "product input lhs",
        ProductGkrError::InputMismatch,
    )?;
    check_eq(
        checks,
        &claim_r0,
        &(g_eval.clone() + (alpha0 * s_sigma + tail0)),
        "product input rhs",
        ProductGkrError::InputMismatch,
    )?;
    check_eq(
        checks,
        &claim_l1,
        &(f_eval.clone() + (alpha1 * mid + tail1)),
        "product input lhs2",
        ProductGkrError::InputMismatch,
    )?;
    check_eq(
        checks,
        &claim_r1,
        &(g_eval.clone() + (alpha1 * s_sigma + tail1)),
        "product input rhs2",
        ProductGkrError::InputMismatch,
    )?;

    observe_evals(ch, &[proof.f_eval, proof.g_eval, s_sigma]);
    debug_assert!(nonces.is_spent());

    Ok(ProductGkrBatchedClaim {
        rho: r_pt,
        f_eval,
        g_eval,
        s_sigma_eval: s_sigma,
    })
}

/// Prove two independent pairs of caller-built leaves in lockstep through `out`,
/// supporting lazy/streaming construction of the second pair under `low_mem`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_leaves_dual_outbox_with<C: Challenger>(
    n: usize,
    build0: impl FnOnce() -> (ProductLeaves, ProductLeaves),
    mut build1: impl FnMut() -> (ProductLeaves, ProductLeaves),
    low_mem: bool,
    grinding: BatchedGrinding,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> Result<(ProductGkrLeavesProofZk, ProductLeavesDualClaim), ZkError> {
    assert!(n.is_power_of_two() && n >= 2, "need N = 2^μ ≥ 2");
    let mu = n.trailing_zeros() as usize;
    ensure_pads(out, dual_leaves_pad_count(mu))?;
    ch.observe_label(DOMAIN_LEAVES);
    let mut grinding_nonces = Vec::with_capacity(layer_nonce_count(grinding, mu));
    let gvec = |s: ProductLeaves| {
        assert!(s.rows.is_power_of_two() && s.rows * s.lens.len() == n);
        assert!(s.buf.len() >= n && s.lens.iter().all(|&l| l <= s.rows));
        GVec {
            buf: s.buf,
            lens: s.lens,
            rows: s.rows,
        }
    };
    let r = reduce_grouped_dual_with(
        mu,
        || {
            let (l, r) = build0();
            (gvec(l), gvec(r))
        },
        || {
            let (l, r) = build1();
            (gvec(l), gvec(r))
        },
        low_mem,
        crate::bus_fuse_enabled(),
        grinding,
        &mut grinding_nonces,
        out,
        ch,
    );
    Ok((
        ProductGkrLeavesProofZk {
            top_lhs: r.top_lhs,
            top_rhs: r.top_rhs,
            top_lhs2: r.top_lhs2,
            top_rhs2: r.top_rhs2,
            top_inv: r.top_inv,
            top_inv2: r.top_inv2,
            layers: r.layers,
            grinding_nonces,
        },
        ProductLeavesDualClaim {
            rho: r.rho,
            lhs: r.claim_l0,
            rhs: r.claim_r0,
            lhs2: r.claim_l1,
            rhs2: r.claim_r1,
        },
    ))
}

/// Prove two independent pairs of virtual grouped leaves in lockstep through
/// `out` via [`DualLeafProvider`], building `layer_1` and streaming the final
/// layer's Round-0 message and Round-0 fold in 256-element stack tiles without
/// ever allocating `ProductLeaves` buffers.
pub(crate) fn prove_virtual_leaves_dual_outbox<C: Challenger>(
    provider: &dyn DualLeafProvider,
    grinding: BatchedGrinding,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> Result<(ProductGkrLeavesProofZk, ProductLeavesDualClaim), ZkError> {
    prove_virtual_leaves_dual_outbox_opts(provider, false, grinding, out, ch)
}

/// [`prove_virtual_leaves_dual_outbox`], optionally keeping the first product
/// layer virtual ([`crate::bus_vlayer1_enabled`]; a cheap provider makes the
/// two streamed passes cost less than storing and re-reading the layer). The
/// proof is the same bytes either way.
pub(crate) fn prove_virtual_leaves_dual_outbox_opts<C: Challenger>(
    provider: &dyn DualLeafProvider,
    virtual_layer1: bool,
    grinding: BatchedGrinding,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> Result<(ProductGkrLeavesProofZk, ProductLeavesDualClaim), ZkError> {
    assert_eq!(provider.lens_l().len(), provider.lens_r().len());
    let rows = provider.rows();
    assert!(rows.is_power_of_two());
    let n = rows * provider.lens_l().len();
    assert!(n.is_power_of_two() && n >= 2, "need N = 2^μ ≥ 2");
    assert!(provider.lens_l().iter().all(|&l| l <= rows));
    assert!(provider.lens_r().iter().all(|&l| l <= rows));
    let mu = n.trailing_zeros() as usize;
    ensure_pads(out, dual_leaves_pad_count(mu))?;
    ch.observe_label(DOMAIN_LEAVES);
    let mut grinding_nonces = Vec::with_capacity(layer_nonce_count(grinding, mu));
    let r = if mu >= 2 {
        let prof = crate::bus_prof_enabled();
        let mut t = Instant::now();
        let t_l1 = prof.then(Instant::now);
        let cpu_l1_0 = if prof { crate::process_cpu_ns() } else { None };
        // Fused build of layers 1..=T+1 when layer 1 has at least 2^T groups
        // (and the tree is tall enough); otherwise layer 1 alone.
        let groups1 = provider.lens_l().len() / 2;
        let fuse = crate::gkr_build_fuse_levels()
            .min(groups1.max(1).trailing_zeros() as usize)
            .min(mu.saturating_sub(2));
        let fuse = if groups1.is_power_of_two() && groups1 >= 2 { fuse } else { 0 };
        // Layer 1 stays virtual when it has at least two groups to split and
        // its sum-check (layer `k = mu - 2`) is past the special-cased first
        // two layers; the build then starts at layer 2, from layer-1 entries
        // formed in cache, and tops out at the same layer.
        let layer1 = (virtual_layer1
            && groups1 >= 2
            && groups1.is_power_of_two()
            && rows >= 4
            && mu >= 4)
            .then(|| Layer1Provider::new(provider));
        let side = |is_rhs: bool| -> (Vec<GVec>, Vec<GVec>) {
            if let Some(l1p) = layer1.as_ref() {
                let fuse_v = fuse.saturating_sub(1);
                if fuse_v >= 1 {
                    build_side_layers_from_provider_fused(l1p, is_rhs, fuse_v)
                } else {
                    let (a, b) = build_side_layer1_from_provider(l1p, is_rhs);
                    (vec![a], vec![b])
                }
            } else if fuse >= 1 {
                build_side_layers_from_provider_fused(provider, is_rhs, fuse)
            } else {
                let (a, b) = build_side_layer1_from_provider(provider, is_rhs);
                (vec![a], vec![b])
            }
        };
        let stored = if layer1.is_some() { mu - 2 } else { mu - 1 };
        let ((l0_lay1, l1_lay1), (r0_lay1, r1_lay1)) = rayon::join(|| side(false), || side(true));
        if let Some(tl1) = t_l1 {
            let wall_ns = tl1.elapsed().as_nanos() as u64;
            let cpu_ns = cpu_l1_0
                .and_then(|c0| crate::process_cpu_ns().map(|c1| c1.saturating_sub(c0)))
                .unwrap_or(0);
            let busy = if wall_ns > 0 {
                (cpu_ns as f64) / (wall_ns as f64)
            } else {
                0.0
            };
            let live_l1 = 2
                * (l0_lay1[0].lens.iter().sum::<usize>() + r0_lay1[0].lens.iter().sum::<usize>());
            let br = provider.stream_read_bytes();
            let bw = (live_l1 * size_of::<F128>()) as u64;
            eprintln!(
                "    [gkr-prof bit-bus] build layer_1 (d=1/{mu}): live_len={live_l1} \
                 bytes_read={br} ({:.2} MiB) bytes_written={bw} ({:.2} MiB) \
                 time={:.3} ms busy_threads={busy:.2}",
                br as f64 / (1024.0 * 1024.0),
                bw as f64 / (1024.0 * 1024.0),
                wall_ns as f64 / 1e6,
            );
        }
        let t_up = prof.then(Instant::now);
        let cpu_up_0 = if prof { crate::process_cpu_ns() } else { None };
        let (
            ((l1_upper, raw_lhs2), (r1_upper, raw_rhs2)),
            ((l0_upper, raw_lhs), (r0_upper, raw_rhs)),
        ) = rayon::join(
            || {
                rayon::join(
                    || build_upper_to(l1_lay1, stored),
                    || build_upper_to(r1_lay1, stored),
                )
            },
            || {
                rayon::join(
                    || build_upper_to(l0_lay1, stored),
                    || build_upper_to(r0_lay1, stored),
                )
            },
        );
        if let Some(tup) = t_up {
            let wall_ns = tup.elapsed().as_nanos() as u64;
            let cpu_ns = cpu_up_0
                .and_then(|c0| crate::process_cpu_ns().map(|c1| c1.saturating_sub(c0)))
                .unwrap_or(0);
            let busy = if wall_ns > 0 {
                (cpu_ns as f64) / (wall_ns as f64)
            } else {
                0.0
            };
            let mut up_live = 0usize;
            let mut up_r = 0u64;
            let mut up_w = 0u64;
            for d in 1..l0_upper.len() {
                let prev = 2
                    * (l0_upper[d - 1].lens.iter().sum::<usize>()
                        + r0_upper[d - 1].lens.iter().sum::<usize>());
                let cur = 2
                    * (l0_upper[d].lens.iter().sum::<usize>()
                        + r0_upper[d].lens.iter().sum::<usize>());
                up_live += cur;
                up_r += (prev * size_of::<F128>()) as u64;
                up_w += (cur * size_of::<F128>()) as u64;
            }
            if let (Some(ll), Some(rl)) = (l0_upper.last(), r0_upper.last()) {
                let last_sum = 2 * (ll.lens.iter().sum::<usize>() + rl.lens.iter().sum::<usize>());
                up_r += (last_sum * size_of::<F128>()) as u64;
                up_w += (4 * size_of::<F128>()) as u64;
            }
            eprintln!(
                "    [gkr-prof bit-bus] build upper (d=2..={mu}): live_len={up_live} \
                 bytes_read={up_r} ({:.2} MiB) bytes_written={up_w} ({:.2} MiB) \
                 time={:.3} ms busy_threads={busy:.2}",
                up_r as f64 / (1024.0 * 1024.0),
                up_w as f64 / (1024.0 * 1024.0),
                wall_ns as f64 / 1e6,
            );
        }
        tp(&mut t, "  build-layers(provider)");
        let r = reduce_grouped_dual_core(
            mu,
            l0_upper,
            r0_upper,
            l1_upper,
            r1_upper,
            raw_lhs,
            raw_rhs,
            raw_lhs2,
            raw_rhs2,
            DualLeafSource::Provider(Some(provider)),
            layer1.as_ref().map(|l| l as &dyn DualLeafProvider),
            true,
            grinding,
            &mut grinding_nonces,
            out,
            ch,
        );
        tp(&mut t, "layer-sumchecks(provider)");
        r
    } else {
        let (lhs0, rhs0, lhs1, rhs1) = materialize_provider(provider);
        let mut p1 = Some((lhs1, rhs1));
        reduce_grouped_dual_with(
            mu,
            || (lhs0, rhs0),
            || p1.take().expect("built once"),
            false,
            true,
            grinding,
            &mut grinding_nonces,
            out,
            ch,
        )
    };
    Ok((
        ProductGkrLeavesProofZk {
            top_lhs: r.top_lhs,
            top_rhs: r.top_rhs,
            top_lhs2: r.top_lhs2,
            top_rhs2: r.top_rhs2,
            top_inv: r.top_inv,
            top_inv2: r.top_inv2,
            layers: r.layers,
            grinding_nonces,
        },
        ProductLeavesDualClaim {
            rho: r.rho,
            lhs: r.claim_l0,
            rhs: r.claim_r0,
            lhs2: r.claim_l1,
            rhs2: r.claim_r1,
        },
    ))
}

/// Prove two independent pairs of caller-built leaves in lockstep through `out`.
pub(crate) fn prove_leaves_dual_outbox<C: Challenger>(
    lhs0: ProductLeaves,
    rhs0: ProductLeaves,
    lhs1: ProductLeaves,
    rhs1: ProductLeaves,
    grinding: BatchedGrinding,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> Result<(ProductGkrLeavesProofZk, ProductLeavesDualClaim), ZkError> {
    let n = lhs0.rows * lhs0.lens.len();
    for side in [&rhs0, &lhs1, &rhs1] {
        assert_eq!((side.rows, side.lens.len()), (lhs0.rows, lhs0.lens.len()));
    }
    let mut p1 = Some((lhs1, rhs1));
    prove_leaves_dual_outbox_with(
        n,
        || (lhs0, rhs0),
        || p1.take().expect("pre-built leaves"),
        false,
        grinding,
        out,
        ch,
    )
}

/// Dual-fingerprint zero-knowledge grand-product prover over caller-built leaves.
pub fn prove_leaves_dual_zk<C: Challenger>(
    lhs0: ProductLeaves,
    rhs0: ProductLeaves,
    lhs1: ProductLeaves,
    rhs1: ProductLeaves,
    grinding: BatchedGrinding,
    pads: &mut PadStream<'_>,
    ch: &mut C,
) -> Result<(ProductGkrLeavesProofZk, ProductLeavesDualClaim, Vec<F128>), ZkError> {
    let mut out = Outbox::padded(pads);
    let (proof, claim) = prove_leaves_dual_outbox(lhs0, rhs0, lhs1, rhs1, grinding, &mut out, ch)?;
    Ok((proof, claim, out.into_unmasked()))
}

/// Verify a [`prove_leaves_dual_outbox`] transcript over `2^mu` leaves per side.
pub fn verify_leaves_dual_in_mode<C, I, S, P>(
    mu: usize,
    proof: &ProductGkrLeavesProofZk,
    grinding: BatchedGrinding,
    ch: &mut C,
    inbox: &mut I,
    checks: &mut S,
    products: &mut P,
) -> Result<ProductLeavesDualClaim<I::Value>, ProductGkrError>
where
    C: Challenger,
    I: MsgInbox,
    S: ConstraintSink<I::Value>,
    P: ProductSink<I::Value>,
{
    if proof.layers.len() != mu {
        return Err(ProductGkrError::MalformedProof);
    }
    if proof.grinding_nonces.len() != layer_nonce_count(grinding, mu) {
        return Err(ProductGkrError::InvalidGrinding);
    }
    let mut nonces = NonceReader::new(&proof.grinding_nonces);
    ch.observe_label(DOMAIN_LEAVES);
    let (rho, lhs, rhs, lhs2, rhs2) = verify_reduction_dual_in_mode(
        proof.top_lhs,
        proof.top_rhs,
        proof.top_lhs2,
        proof.top_rhs2,
        proof.top_inv,
        proof.top_inv2,
        &proof.layers,
        grinding,
        &mut nonces,
        ch,
        inbox,
        checks,
        products,
    )?;
    debug_assert!(nonces.is_spent());
    Ok(ProductLeavesDualClaim {
        rho,
        lhs,
        rhs,
        lhs2,
        rhs2,
    })
}

#[cfg(test)]
mod zk_tests;

#[cfg(test)]
mod tests {
    use crate::{
        challenger::FsChallenger,
        ntt::AdditiveNttF128,
        product_gkr::{
            BatchedGrinding, Challenger, DOMAIN_BATCHED, F128, LiveMask, ProductGkrBatchedProof,
            ProductGkrError, ProductLeaves, build_s_id_vec, forge_masked_batched_for_tests,
            mle_eval, prove_batched, prove_batched_dense_masked_for_tests,
            prove_batched_with_grinding, prove_leaves, s_id_basis, s_id_value, verify_batched,
            verify_batched_with_grinding, verify_batched_with_sigma, verify_leaves,
        },
        test_rng::Rng,
    };
    /// The GROUPED pipeline is transcript-identical to the dense masked
    /// pipeline — proof and claim byte-equal on random (f, g, σ, mask),
    /// validity not required. The permanent differential oracle for the
    /// live-prefix layer machinery.
    #[test]
    fn grouped_matches_dense_masked() {
        let mut rng = Rng::new(0x6B0B_2026);
        for (nu, c, seed_counts) in [
            (4usize, 3usize, [5usize, 16, 0, 9, 1, 13, 7, 3].as_slice()),
            (
                3,
                4,
                [8, 0, 3, 1, 7, 2, 5, 4, 0, 8, 6, 1, 2, 3, 0, 5].as_slice(),
            ),
            (5, 2, [31, 0, 17, 32].as_slice()),
        ] {
            let mu = nu + c;
            let n = 1usize << mu;
            let mask = LiveMask {
                nu,
                counts: seed_counts.to_vec(),
            };
            // Random live values, zero dead; σ permutes live cells only.
            let f: Vec<F128> = (0..n)
                .map(|x| {
                    if mask.is_live(x) {
                        rng.f128()
                    } else {
                        F128::ZERO
                    }
                })
                .collect();
            let g: Vec<F128> = (0..n)
                .map(|x| {
                    if mask.is_live(x) {
                        rng.f128()
                    } else {
                        F128::ZERO
                    }
                })
                .collect();
            let live_ix: Vec<usize> = (0..n).filter(|&x| mask.is_live(x)).collect();
            let perm = rng.permutation(live_ix.len());
            let mut sigma: Vec<usize> = (0..n).collect();
            for (a, &pb) in perm.iter().enumerate() {
                sigma[live_ix[a]] = live_ix[pb];
            }
            let mut ch1 = FsChallenger::new(b"grouped-oracle");
            let (p1, c1) = prove_batched(&f, &g, &sigma, Some(&mask), &mut ch1);
            let mut ch2 = FsChallenger::new(b"grouped-oracle");
            let (p2, c2) =
                prove_batched_dense_masked_for_tests(&f, &g, &sigma, Some(&mask), &mut ch2);
            assert_eq!(p1, p2, "grouped == dense masked (proof), nu {nu} c {c}");
            assert_eq!(c1, c2, "grouped == dense masked (claim), nu {nu} c {c}");
        }
    }

    /// The live mask's closed forms match the explicit tables, and a masked
    /// batched roundtrip accepts on BOTH verify arms with dead cells as
    /// identity leaves — the SP1-style padding contract.
    #[test]
    fn live_mask_closed_forms_and_masked_roundtrip() {
        let mut rng = Rng::new(0x11FE_2026);
        let (nu, c) = (4usize, 3usize);
        let mu = nu + c;
        let n = 1usize << mu;
        let counts: Vec<usize> = vec![5, 16, 0, 9, 1, 13, 7, 3];
        let mask = LiveMask {
            nu,
            counts: counts.clone(),
        };
        let basis = s_id_basis(mu);
        let live_vec: Vec<F128> = (0..n)
            .map(|x| {
                if mask.is_live(x) {
                    F128::ONE
                } else {
                    F128::ZERO
                }
            })
            .collect();
        let mid_vec: Vec<F128> = (0..n)
            .map(|x| {
                if mask.is_live(x) {
                    s_id_value(x, &basis)
                } else {
                    F128::ZERO
                }
            })
            .collect();
        for _ in 0..4 {
            let rho: Vec<F128> = (0..mu).map(|_| rng.f128()).collect();
            assert_eq!(
                mask.live_eval(&rho),
                mle_eval(&live_vec, &rho),
                "livê closed form"
            );
            assert_eq!(
                mask.masked_id_eval(&basis, &rho),
                mle_eval(&mid_vec, &rho),
                "M̂ closed form"
            );
        }
        // A live-only permutation (dead cells σ-fixed) over a witness that
        // is constant on live cells and zero on dead — honest for f = g = w.
        let live_ix: Vec<usize> = (0..n).filter(|&x| mask.is_live(x)).collect();
        let perm = rng.permutation(live_ix.len());
        let mut sigma: Vec<usize> = (0..n).collect();
        for (a, &pb) in perm.iter().enumerate() {
            sigma[live_ix[a]] = live_ix[pb];
        }
        let w: Vec<F128> = (0..n)
            .map(|x| {
                if mask.is_live(x) {
                    F128::new(0xD00D, 7)
                } else {
                    F128::ZERO
                }
            })
            .collect();
        let mut chp = FsChallenger::new(b"live-mask-test");
        let (proof, claim_p) = prove_batched(&w, &w, &sigma, Some(&mask), &mut chp);
        // The top product covers ONLY the live multiset (dead leaves = 1).
        let mut chv = FsChallenger::new(b"live-mask-test");
        let claim_v = verify_batched_with_sigma(mu, &proof, &sigma, Some(&mask), &mut chv)
            .expect("masked sigma-aware verify accepts");
        assert_eq!(claim_p, claim_v, "prover and verifier agree on the claim");
        let mut chv2 = FsChallenger::new(b"live-mask-test");
        let claim_t = verify_batched(mu, &proof, Some(&mask), &mut chv2)
            .expect("masked trusting verify accepts");
        assert_eq!(claim_p, claim_t, "the trusting arm agrees");
        // A mask disagreement is caught: verifying with a different count
        // fails the input checks.
        let mut wrong = mask.clone();
        wrong.counts[0] += 1;
        let mut chv3 = FsChallenger::new(b"live-mask-test");
        assert!(
            verify_batched_with_sigma(mu, &proof, &sigma, Some(&wrong), &mut chv3).is_err(),
            "a drifted mask fails"
        );
    }

    fn invert(sigma: &[usize]) -> Vec<usize> {
        let mut inv = vec![0usize; sigma.len()];
        for (x, &sx) in sigma.iter().enumerate() {
            inv[sx] = x;
        }
        inv
    }

    /// Honest instance: random `g`, permutation `σ`, `f(x) = g(σ⁻¹(x))` so the
    /// multiset `{(f, s_id)} = {(g, s_σ)}` holds and the products match.
    fn honest_instance(mu: usize, seed: u64) -> (Vec<F128>, Vec<F128>, Vec<usize>) {
        let n = 1usize << mu;
        let mut rng = Rng::new(seed);
        let g: Vec<F128> = (0..n).map(|_| rng.f128()).collect();
        let sigma = rng.permutation(n);
        let sinv = invert(&sigma);
        let f: Vec<F128> = (0..n).map(|x| g[sinv[x]]).collect();
        (f, g, sigma)
    }

    fn bind<C: Challenger>(ch: &mut C, f: &[F128], g: &[F128], sigma: &[usize]) {
        ch.observe_f128_slice(f);
        ch.observe_f128_slice(g);
        for &s in sigma {
            ch.observe_f128(F128::new(s as u64, 0));
        }
    }

    /// `prove_batched` builds its `s_id` tags by widening the index instead of
    /// expanding the basis into an `O(N)` table. Pin the two against each other,
    /// including the `build_s_id_vec` table `prove` still uses.
    #[test]
    fn tag_matches_basis_expansion() {
        for mu in 1..=12 {
            let basis = s_id_basis(mu);
            let table = build_s_id_vec(mu, &basis);
            for x in 0..(1usize << mu) {
                let tag = F128::new(x as u64, 0);
                assert_eq!(tag, s_id_value(x, &basis), "μ={mu}, x={x}: basis");
                assert_eq!(tag, table[x], "μ={mu}, x={x}: table");
            }
        }
    }

    /// `prove_batched` reconstructs `f_eval`/`g_eval` in closed form from the
    /// final collapsed layer claims instead of evaluating them directly. The
    /// roundtrip test cannot catch an error there — the verifier rebuilds
    /// `lhs(ρ)` *from* `f_eval`, so a wrong `f_eval` still satisfies its own
    /// check. Pin all three evals against honest `O(N)` MLE evaluations at the
    /// shared point, across sizes.
    #[test]
    fn batched_claim_matches_direct_mle() {
        for mu in 1..=10 {
            let (f, g, sigma) = honest_instance(mu, 0x5EED ^ mu as u64);
            let mut ch = FsChallenger::new(b"prod-gkr-batched-mle-test");
            bind(&mut ch, &f, &g, &sigma);
            let (_proof, claim) = prove_batched(&f, &g, &sigma, None, &mut ch);
            let basis = s_id_basis(mu);
            let s_sig: Vec<F128> = (0..f.len()).map(|x| s_id_value(sigma[x], &basis)).collect();
            assert_eq!(claim.f_eval, mle_eval(&f, &claim.rho), "μ={mu}: f");
            assert_eq!(claim.g_eval, mle_eval(&g, &claim.rho), "μ={mu}: g");
            assert_eq!(
                claim.s_sigma_eval,
                mle_eval(&s_sig, &claim.rho),
                "μ={mu}: s_σ"
            );
        }
    }

    /// A witness constant on every σ-cycle (so the two grand products match).
    fn cycle_constant_witness(sigma: &[usize], seed: u64) -> Vec<F128> {
        let n = sigma.len();
        let mut rng = Rng::new(seed);
        let mut w = vec![F128::ZERO; n];
        let mut seen = vec![false; n];
        for start in 0..n {
            if seen[start] {
                continue;
            }
            let val = rng.f128();
            let mut i = start;
            loop {
                w[i] = val;
                seen[i] = true;
                i = sigma[i];
                if i == start {
                    break;
                }
            }
        }
        w
    }

    #[test]
    fn batched_honest_roundtrip_shared_point() {
        for mu in 1..=10 {
            let (f, g, sigma) = honest_instance(mu, 0xBA7C ^ mu as u64);
            let mut chp = FsChallenger::new(b"prod-gkr-batched-test");
            bind(&mut chp, &f, &g, &sigma);
            let (proof, claim_p) = prove_batched(&f, &g, &sigma, None, &mut chp);
            assert_eq!(proof.top_lhs, proof.top_rhs, "μ={mu}: ∏lhs ≠ ∏rhs");
            let mut chv = FsChallenger::new(b"prod-gkr-batched-test");
            bind(&mut chv, &f, &g, &sigma);
            let claim_v = verify_batched(mu, &proof, None, &mut chv).expect("verify");
            assert_eq!(claim_p, claim_v, "μ={mu}");
            assert_eq!(claim_v.rho.len(), mu, "single shared reduction point");
        }
    }

    #[test]
    fn batched_grinding_roundtrip_and_rejects_bad_nonce_shape() {
        let mu = 5;
        let (f, g, sigma) = honest_instance(mu, 0x1280_B17);
        let policy = BatchedGrinding::per_challenge_128();
        let mut chp = FsChallenger::new(b"prod-gkr-batched-grinding-test");
        bind(&mut chp, &f, &g, &sigma);
        let (proof, claim_p) = prove_batched_with_grinding(&f, &g, &sigma, None, policy, &mut chp);
        assert_eq!(proof.grinding_nonces.len(), policy.nonce_count(mu, 1 << mu));

        let mut chv = FsChallenger::new(b"prod-gkr-batched-grinding-test");
        bind(&mut chv, &f, &g, &sigma);
        let claim_v = verify_batched_with_grinding(mu, &proof, None, policy, &mut chv)
            .expect("grinded product-GKR verifies");
        assert_eq!(claim_p, claim_v);

        let mut missing = proof;
        missing.grinding_nonces.pop();
        let mut chv = FsChallenger::new(b"prod-gkr-batched-grinding-test");
        bind(&mut chv, &f, &g, &sigma);
        assert_eq!(
            verify_batched_with_grinding(mu, &missing, None, policy, &mut chv),
            Err(ProductGkrError::InvalidGrinding)
        );
    }

    #[test]
    fn batched_copy_constraint_single_witness() {
        // f = g = w constant on σ-cycles ⇒ the two evals coincide at the shared
        // point, so ONE witness opening suffices (the hookup's case).
        let mu = 8;
        let n = 1usize << mu;
        let mut rng = Rng::new(0xC0C0);
        let sigma = rng.permutation(n);
        let w = cycle_constant_witness(&sigma, 0xD00D);
        let mut chp = FsChallenger::new(b"prod-gkr-batched-test");
        bind(&mut chp, &w, &w, &sigma);
        let (proof, claim) = prove_batched(&w, &w, &sigma, None, &mut chp);
        assert_eq!(proof.top_lhs, proof.top_rhs);
        assert_eq!(claim.f_eval, claim.g_eval, "f=g=w ⇒ one witness eval at ρ");
        let mut chv = FsChallenger::new(b"prod-gkr-batched-test");
        bind(&mut chv, &w, &w, &sigma);
        verify_batched(mu, &proof, None, &mut chv).expect("verify");
    }

    #[test]
    fn batched_rejects_broken_copy_constraint() {
        let mu = 7;
        let n = 1usize << mu;
        let mut rng = Rng::new(0x9999);
        let sigma = rng.permutation(n);
        let mut w = cycle_constant_witness(&sigma, 0x4242);
        w[3] += F128::ONE; // break constancy on a cycle
        let mut chp = FsChallenger::new(b"prod-gkr-batched-test");
        bind(&mut chp, &w, &w, &sigma);
        let (proof, _) = prove_batched(&w, &w, &sigma, None, &mut chp);
        let mut chv = FsChallenger::new(b"prod-gkr-batched-test");
        bind(&mut chv, &w, &w, &sigma);
        assert!(verify_batched(mu, &proof, None, &mut chv).is_err());
    }

    /// A proof of the wrong shape must be rejected, not panicked on — matching
    /// `zerocheck::verify_rejects_shape_errors`. These used to be `assert_eq!`,
    /// so a malformed proof from an untrusted source took the verifier down.
    #[test]
    fn verify_rejects_shape_errors() {
        let mu = 6;
        let (f, g, sigma) = honest_instance(mu, 0x5111);

        let mut chp = FsChallenger::new(b"prod-gkr-shape");
        bind(&mut chp, &f, &g, &sigma);
        let (batched, _) = prove_batched(&f, &g, &sigma, None, &mut chp);

        let verify_shape = |p: &ProductGkrBatchedProof, mu: usize| {
            let mut ch = FsChallenger::new(b"prod-gkr-shape");
            bind(&mut ch, &f, &g, &sigma);
            verify_batched(mu, p, None, &mut ch)
        };
        // Wrong layer count (both directions).
        let mut short = batched.clone();
        short.layers.pop();
        assert_eq!(
            verify_shape(&short, mu),
            Err(ProductGkrError::MalformedProof)
        );
        assert_eq!(
            verify_shape(&batched, mu - 1),
            Err(ProductGkrError::MalformedProof)
        );
        // Right layer count, wrong round count inside a layer.
        let mut bad_rounds = batched.clone();
        bad_rounds.layers[mu - 1].rounds.pop();
        assert_eq!(
            verify_shape(&bad_rounds, mu),
            Err(ProductGkrError::MalformedProof)
        );
    }

    /// **Transcript tamper matrix.** Every field of a batched proof is bound:
    /// flipping any one of them must be REJECTED (never accepted, never
    /// panicked on) by the σ-aware verifier — the only one callers may use.
    ///
    /// The single exception is `s_sigma_eval`, which that verifier recomputes
    /// from its own σ and therefore ignores; the assertion below pins that
    /// meaning (and that the returned claim carries the RECOMPUTED value, not
    /// the proof's), which is the whole difference from the trusting variant.
    #[test]
    fn batched_rejects_transcript_tampering() {
        const DOMAIN_TEST: &[u8] = b"prod-gkr-tamper";
        let mu = 5;
        let (f, g, sigma) = honest_instance(mu, 0x7A47);
        let mut chp = FsChallenger::new(DOMAIN_TEST);
        bind(&mut chp, &f, &g, &sigma);
        let (proof, claim) = prove_batched(&f, &g, &sigma, None, &mut chp);

        let check = |p: &ProductGkrBatchedProof| {
            let mut ch = FsChallenger::new(DOMAIN_TEST);
            bind(&mut ch, &f, &g, &sigma);
            verify_batched_with_sigma(mu, p, &sigma, None, &mut ch)
        };
        assert!(check(&proof).is_ok(), "the honest proof must verify");

        // Every scalar of the transcript, one at a time.
        let mut mutations: Vec<(String, ProductGkrBatchedProof)> = Vec::new();
        let mut push = |name: String, p: ProductGkrBatchedProof| mutations.push((name, p));
        for (name, sel) in [
            ("top_lhs", 0usize),
            ("top_rhs", 1),
            ("both tops", 2),
            ("f_eval", 3),
            ("g_eval", 4),
        ] {
            let mut p = proof.clone();
            match sel {
                0 => p.top_lhs += F128::ONE,
                1 => p.top_rhs += F128::ONE,
                2 => {
                    p.top_lhs += F128::ONE;
                    p.top_rhs += F128::ONE;
                }
                3 => p.f_eval += F128::ONE,
                _ => p.g_eval += F128::ONE,
            }
            push(name.to_string(), p);
        }
        for k in 0..mu {
            for (name, sel) in [("vl0", 0usize), ("vl1", 1), ("vr0", 2), ("vr1", 3)] {
                let mut p = proof.clone();
                let layer = &mut p.layers[k];
                match sel {
                    0 => layer.vl0 += F128::ONE,
                    1 => layer.vl1 += F128::ONE,
                    2 => layer.vr0 += F128::ONE,
                    _ => layer.vr1 += F128::ONE,
                }
                push(format!("layer {k} {name}"), p);
            }
            for i in 0..proof.layers[k].rounds.len() {
                for half in 0..2 {
                    let mut p = proof.clone();
                    let r = &mut p.layers[k].rounds[i];
                    if half == 0 {
                        r.0 += F128::ONE;
                    } else {
                        r.1 += F128::ONE;
                    }
                    push(format!("layer {k} round {i}.{half}"), p);
                }
            }
        }
        for (name, p) in &mutations {
            assert!(check(p).is_err(), "tampered {name} verified");
        }

        // `s_sigma_eval` is verifier-recomputed under a known σ, so the field is
        // inert there — and the claim reports the honest value.
        let mut inert = proof.clone();
        inert.s_sigma_eval += F128::ONE;
        let out = check(&inert).expect("σ-aware verify ignores the proof's s_σ(ρ)");
        assert_eq!(out.s_sigma_eval, claim.s_sigma_eval);
    }

    /// `verify_batched` reads `s_σ(ρ)` out of the proof, so its input check
    /// `claim_r = g(ρ) + α·s_σ(ρ) + β` has **two** prover-supplied unknowns and
    /// is satisfied by a one-parameter family: shift `g_eval` by δ and
    /// `s_sigma_eval` by `δ/α` and it still holds (char 2, so the two δ's
    /// cancel). Nothing else in the transcript pins either value — the evals are
    /// observed only after every challenge is drawn.
    ///
    /// That is the documented precondition ("sound only if `s_σ` is pinned
    /// downstream"), pinned here as behaviour so it cannot regress silently, and
    /// paired with the demonstration that `verify_batched_with_sigma` — which
    /// recomputes `s_σ(ρ)` from a verifier-known σ — rejects the same forgery.
    #[test]
    fn batched_verify_trusts_s_sigma_unless_sigma_is_known() {
        const DOMAIN_TEST: &[u8] = b"prod-gkr-forge";
        let mu = 7;
        let (f, g, sigma) = honest_instance(mu, 0xD00D);
        let mut chp = FsChallenger::new(DOMAIN_TEST);
        bind(&mut chp, &f, &g, &sigma);
        let (proof, _) = prove_batched(&f, &g, &sigma, None, &mut chp);

        // Replay the transcript prefix to recover α, exactly as a prover would.
        let mut cha = FsChallenger::new(DOMAIN_TEST);
        bind(&mut cha, &f, &g, &sigma);
        cha.observe_label(DOMAIN_BATCHED);
        let alpha = cha.sample_f128();

        let delta = F128::new(0xDEAD_BEEF, 0x1234);
        let mut forged = proof.clone();
        forged.g_eval += delta;
        forged.s_sigma_eval += delta * alpha.inv();

        // Trusting verifier: accepts, and hands back the forged evals.
        let mut chv = FsChallenger::new(DOMAIN_TEST);
        bind(&mut chv, &f, &g, &sigma);
        let claim = verify_batched(mu, &forged, None, &mut chv).expect("trusting verifier accepts");
        assert_eq!(claim.g_eval, proof.g_eval + delta);
        assert_ne!(claim.g_eval, proof.g_eval, "forgery really did change g(ρ)");

        // σ-aware verifier: recomputes s_σ(ρ), so the shift no longer cancels.
        let mut chv = FsChallenger::new(DOMAIN_TEST);
        bind(&mut chv, &f, &g, &sigma);
        assert_eq!(
            verify_batched_with_sigma(mu, &forged, &sigma, None, &mut chv),
            Err(ProductGkrError::InputMismatch),
        );

        // ...and still accepts the honest proof.
        let mut chv = FsChallenger::new(DOMAIN_TEST);
        bind(&mut chv, &f, &g, &sigma);
        verify_batched_with_sigma(mu, &proof, &sigma, None, &mut chv)
            .expect("honest proof verifies");
    }

    /// The F128 additive-NTT PREFIX-EXTENSION property that a GKR univariate
    /// skip would stand on: inv-NTT(dim 6) of 64 evaluations gives LCH
    /// coefficients whose zero-padded fwd-NTT(dim 7) reproduces the original
    /// 64 values as the first half — the 6-dim basis is a prefix of the
    /// 7-dim one, so the degree-<64 interpolant extends to the 128-point
    /// domain by padding alone.
    #[test]
    fn f128_ntt_prefix_extension_roundtrip() {
        let ntt6 = AdditiveNttF128::standard(6);
        let ntt7 = AdditiveNttF128::standard(7);
        let mut rng = Rng::new(0x1717_5C1F);
        let vals: Vec<F128> = (0..64).map(|_| rng.f128()).collect();
        // Roundtrip under dim 6.
        let mut c = vals.clone();
        ntt6.inverse_transform_scalar(&mut c);
        let mut back = c.clone();
        ntt6.forward_transform_scalar(&mut back);
        assert_eq!(back, vals, "inv is the inverse of fwd (dim 6)");
        // Prefix extension: pad coefficients, evaluate on the 128 domain.
        let mut padded = c;
        padded.resize(128, F128::ZERO);
        ntt7.forward_transform_scalar(&mut padded);
        assert_eq!(&padded[..64], &vals[..], "prefix basis: S evals reproduced");
    }

    /// A masked dead leaf is `w + 1`, so a dead word of `1` zeroes BOTH
    /// products, and `0 = 0` hides whatever the live cells hold. A forger
    /// whose live cells break the permutation then passes every check but a
    /// product check; only the zero-product check rejects. The same forger
    /// is accepted with a dead word other than `1` and an honest
    /// permutation: that word scales both products alike.
    #[test]
    fn a_zero_product_is_rejected() {
        let (nu, c) = (3usize, 2usize);
        let mu = nu + c;
        let n = 1usize << mu;
        let mask = LiveMask {
            nu,
            counts: vec![5, 8, 0, 3],
        };
        let mut rng = Rng::new(0x2E80_0001);
        let live_ix: Vec<usize> = (0..n).filter(|&x| mask.is_live(x)).collect();
        let perm = rng.permutation(live_ix.len());
        let mut sigma: Vec<usize> = (0..n).collect();
        for (a, &pb) in perm.iter().enumerate() {
            sigma[live_ix[a]] = live_ix[pb];
        }
        // `w` constant on σ's orbits, zero on dead cells.
        let mut w = vec![F128::ZERO; n];
        let mut seen = vec![false; n];
        for &x in &live_ix {
            let v = rng.f128();
            let mut y = x;
            while !seen[y] {
                seen[y] = true;
                w[y] = v;
                y = sigma[y];
            }
        }
        let dead = 6; // slot 0, past its 5 live rows
        assert!(!mask.is_live(dead));
        let moved = *live_ix.iter().find(|&&x| sigma[x] != x).unwrap();
        let check = |w: &[F128]| {
            let mut chp = FsChallenger::new(b"prod-gkr-zero");
            let (proof, _) = forge_masked_batched_for_tests(w, &sigma, &mask, &mut chp);
            let mut chv = FsChallenger::new(b"prod-gkr-zero");
            let verdict = verify_batched_with_sigma(mu, &proof, &sigma, Some(&mask), &mut chv);
            (proof.top_lhs, verdict)
        };

        let (top, verdict) = check(&w);
        assert_ne!(top, F128::ZERO);
        verdict.expect("the forger's proof of an honest w verifies");
        let mut junk = w.clone();
        junk[dead] = F128::new(5, 0);
        check(&junk)
            .1
            .expect("a dead word other than 1 scales both products alike");

        let mut broken = w.clone();
        broken[moved] += F128::ONE;
        assert_eq!(check(&broken).1, Err(ProductGkrError::ProductMismatch));
        broken[dead] = F128::ONE;
        let (top, verdict) = check(&broken);
        assert_eq!(top, F128::ZERO, "the dead word zeroes the products");
        assert_eq!(verdict, Err(ProductGkrError::ZeroProduct));
    }

    /// The bus's entry point rejects a zero product too: one zero leaf per
    /// side makes two different multisets' products agree.
    #[test]
    fn leaves_reject_a_zero_product() {
        let (rows, lens) = (8usize, vec![8usize, 5]);
        let mu = 4;
        let mut rng = Rng::new(0x2E80_0002);
        let mut side = |zero: Option<usize>| {
            let mut buf: Vec<F128> = (0..rows * lens.len()).map(|_| rng.f128()).collect();
            if let Some(x) = zero {
                buf[x] = F128::ZERO;
            }
            ProductLeaves {
                buf,
                lens: lens.clone(),
                rows,
            }
        };
        let run = |lhs: ProductLeaves, rhs: ProductLeaves| {
            let mut chp = FsChallenger::new(b"prod-gkr-leaves-zero");
            let (proof, _) = prove_leaves(lhs, rhs, BatchedGrinding::disabled(), &mut chp);
            let mut chv = FsChallenger::new(b"prod-gkr-leaves-zero");
            (
                proof.top_lhs,
                verify_leaves(mu, &proof, BatchedGrinding::disabled(), &mut chv),
            )
        };
        // The same leaves on both sides, reordered: equal products.
        let lhs = side(None);
        let mut rhs_buf = lhs.buf.clone();
        rhs_buf.swap(1, 9);
        let rhs = ProductLeaves {
            buf: rhs_buf,
            lens: lens.clone(),
            rows,
        };
        let (top, verdict) = run(lhs, rhs);
        assert_ne!(top, F128::ZERO);
        verdict.expect("equal multisets verify");
        // Different leaves, a zero in each side's live prefix.
        let (top, verdict) = run(side(Some(2)), side(Some(11)));
        assert_eq!(top, F128::ZERO);
        assert_eq!(verdict.err(), Some(ProductGkrError::ZeroProduct));
    }
}
