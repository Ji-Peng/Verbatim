//! The triple check: the products of two padded messages.
//!
//! A verifier on padded messages meets products `a·b` of two messages
//! `a = a' + h_a`, `b = b' + h_b`. [`DeferredTriples`] linearizes each one as
//! `a'b' + a'·h_b + b'·h_a + p` with a free-region word `p` that stands for
//! `h_a·h_b`. This module proves that every such `p` is that product.
//!
//! # The triple
//!
//! Per product the free region holds five words, in this order on the triple
//! chain: `p, u, v, w0, w1`. The prover fills the whole free region with
//! uniform words before the commitment and then overwrites three of them
//! ([`derive_triple_words`]):
//!
//! - `p = h_a·h_b`,
//! - `w0 = u·v`,
//! - `w1 = h_a·v + h_b·u`,
//!
//! so that `u`, `v` stay uniform and are used by nothing else in the proof.
//!
//! # The check
//!
//! After the last padded message the verifier draws one challenge `ε` for
//! all `K` products. The prover answers `α_i = u_i + ε·h_{a,i}` and
//! `β_i = v_i + ε·h_{b,i}` in the clear, and the verifier records three
//! linear constraints on the free region per product, in this order:
//!
//! 1. `u + ε·h_a = α`,
//! 2. `v + ε·h_b = β`,
//! 3. `w0 + ε·w1 + ε²·p = α·β`.
//!
//! They join the constraints of the padded PIOPs, and all of them are batched
//! with a second challenge `χ` into the one sparse claim `⟨λ, h⟩ = c*` that
//! the merged opening proves.
//!
//! **Soundness.** The triple words and the pads are fixed by the commitment
//! before `ε` is drawn. If constraints 1 and 2 of a slot hold, constraint 3
//! reads `(w0 − uv) + ε·(w1 − h_a·v − h_b·u) + ε²·(p − h_a·h_b) = 0`, a
//! polynomial of degree at most two in `ε` that is not zero when `p ≠ h_a·h_b`
//! and therefore has at most two roots. Because all `3K` triple constraints
//! must hold simultaneously on the committed free-region words, any nonempty
//! set of defective products fixes at least one nonzero quadratic equation in
//! `ε`, so a false `p` survives all `3K` constraints with probability at most
//! `2/|F|` for any `K ≥ 1` (not `2K/|F|`), which [`triple_grinding_bits`]
//! turns into strictly less than `2^-128`. The identity only uses the ring
//! axioms, so it holds in characteristic two as in any other.
//!
//! **Zero knowledge.** `α = u + ε·h_a` and `β = v + ε·h_b` with `u`, `v`
//! uniform and used nowhere else: for every value of the pads and of `ε`, the
//! pair `(α, β)` is uniform and independent of everything else the verifier
//! sees. The sparse claim reveals only `c*`, a public function of the sent
//! values.
//!
//! # Transcript
//!
//! Prover and verifier perform the same operations, in this order, after the
//! last padded message of the protocol:
//!
//! 1. absorb the label [`TRIPLE_CHECK_LABEL`];
//! 2. grind [`triple_grinding_bits`]`(K)` bits and sample `ε`
//!    ([`TripleCheckProof::triple_nonce`]);
//! 3. absorb `α_0, β_0, α_1, β_1, …` as one slice of `2K` elements;
//! 4. grind [`batching_grinding_bits`]`(N_c)` bits and sample `χ`
//!    ([`TripleCheckProof::batching_nonce`]), where `N_c` counts every
//!    recorded constraint, the `3K` triple constraints included.
//!
//! The batched claim is not absorbed: it is a function of the transcript,
//! which the opening that follows proves.

use core::ops::{Add, Mul};
use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::{
    challenger::Challenger,
    field::F128,
    zk::{
        ZkError,
        aff::Aff,
        collector::{
            ConstraintCollector, DeferredTriples, ProductSink, SparseClaim, TripleSlot,
            batching_grinding_bits, triple_grinding_bits, zk_batching_grinding_bits,
            zk_triple_grinding_bits,
        },
        tape::{PadCursor, PadIndex},
    },
};

/// Label absorbed right before the triple challenge `ε`.
pub const TRIPLE_CHECK_LABEL: &[u8] = b"flock-zk-triple-check-v1";

/// Number of linear constraints the check records per product.
pub const TRIPLE_CONSTRAINTS: usize = 3;

/// What the prover sends for the triple check and the batching of the pad
/// constraints.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TripleCheckProof {
    /// Grinding nonce before `ε` ([`triple_grinding_bits`] bits).
    pub triple_nonce: u64,
    /// `(α_i, β_i)` per product, in product order.
    pub triple_openings: Vec<(F128, F128)>,
    /// Grinding nonce before the batching challenge `χ`
    /// ([`batching_grinding_bits`] bits).
    pub batching_nonce: u64,
}

/// The values both sides derive from the check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TripleCheckOutcome {
    /// The batched pad claim `⟨λ, h⟩ = c*`, for the merged opening.
    pub claim: SparseClaim,
    /// The triple challenge.
    pub eps: F128,
    /// The batching challenge.
    pub chi: F128,
}

// ---------------------------------------------------------------------------
// The algebra, over any commutative ring
// ---------------------------------------------------------------------------

/// The operations the triple identities use: addition and multiplication of
/// a commutative ring. The identities hold in every such ring, so the same
/// code runs on the protocol field and on small fields in tests.
pub trait TripleRing: Copy + PartialEq + Add<Output = Self> + Mul<Output = Self> {}

impl<T: Copy + PartialEq + Add<Output = T> + Mul<Output = T>> TripleRing for T {}

/// The three derived words of one triple.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TripleWords<R> {
    pub p: R,
    pub w0: R,
    pub w1: R,
}

/// The derived words `p = h_a·h_b`, `w0 = u·v`, `w1 = h_a·v + h_b·u`.
pub fn triple_words<R: TripleRing>(h_a: R, h_b: R, u: R, v: R) -> TripleWords<R> {
    TripleWords {
        p: h_a * h_b,
        w0: u * v,
        w1: h_a * v + h_b * u,
    }
}

/// The answers `α = u + ε·h_a`, `β = v + ε·h_b`.
pub fn triple_opening<R: TripleRing>(h_a: R, h_b: R, u: R, v: R, eps: R) -> (R, R) {
    (u + eps * h_a, v + eps * h_b)
}

/// Whether the product constraint `w0 + ε·w1 + ε²·p = α·β` holds.
pub fn triple_product_holds<R: TripleRing>(t: TripleWords<R>, eps: R, alpha: R, beta: R) -> bool {
    t.w0 + eps * t.w1 + eps * eps * t.p == alpha * beta
}

// ---------------------------------------------------------------------------
// Slots
// ---------------------------------------------------------------------------

/// The slots the products `h_a·h_b` of `factors` take, in order, when their
/// triple words are drawn from `cursor`. This is exactly the allocation of
/// [`DeferredTriples`] for the same products, so a prover can lay out its
/// triples before the commitment from the public list of multiplied pads.
pub fn plan_triples(
    cursor: PadCursor,
    factors: &[(PadIndex, PadIndex, &'static str)],
) -> Result<Vec<TripleSlot>, ZkError> {
    let mut sink = DeferredTriples::new(cursor);
    for &(h_a, h_b, label) in factors {
        sink.product(&Aff::pad(h_a), &Aff::pad(h_b), label)?;
    }
    Ok(sink.into_slots())
}

/// Every triple word must be a word of its own: no two slots share one, and
/// no triple word is the pad of a factor. The factor pads may repeat.
pub fn check_triple_slots(slots: &[TripleSlot]) -> Result<(), ZkError> {
    let mut own: HashSet<PadIndex> = HashSet::with_capacity(slots.len() * 5);
    for s in slots {
        for i in [s.p, s.u, s.v, s.w0, s.w1] {
            if !own.insert(i) {
                return Err(ZkError::TripleWordReused(i));
            }
        }
    }
    for s in slots {
        for i in [s.h_a, s.h_b] {
            if own.contains(&i) {
                return Err(ZkError::TripleWordReused(i));
            }
        }
    }
    Ok(())
}

fn word(words: &[F128], i: PadIndex) -> Result<F128, ZkError> {
    words.get(i.0).copied().ok_or(ZkError::PadOutOfRange {
        index: i,
        len: words.len(),
    })
}

/// Prover, before the commitment: set `p`, `w0`, `w1` of every slot from the
/// factor pads and from `u`, `v`, which `words` (the free region, indexed by
/// free-region offset) must already hold as uniform words.
pub fn derive_triple_words(slots: &[TripleSlot], words: &mut [F128]) -> Result<(), ZkError> {
    check_triple_slots(slots)?;
    for s in slots {
        let t = triple_words(
            word(words, s.h_a)?,
            word(words, s.h_b)?,
            word(words, s.u)?,
            word(words, s.v)?,
        );
        for (i, x) in [(s.p, t.p), (s.w0, t.w0), (s.w1, t.w1)] {
            word(words, i)?;
            words[i.0] = x;
        }
    }
    Ok(())
}

/// Prover: the answers `(α_i, β_i)` for the challenge `eps`.
pub fn triple_openings(
    slots: &[TripleSlot],
    words: &[F128],
    eps: F128,
) -> Result<Vec<(F128, F128)>, ZkError> {
    slots
        .iter()
        .map(|s| {
            Ok(triple_opening(
                word(words, s.h_a)?,
                word(words, s.h_b)?,
                word(words, s.u)?,
                word(words, s.v)?,
                eps,
            ))
        })
        .collect()
}

/// Record the [`TRIPLE_CONSTRAINTS`] constraints of every slot, in slot
/// order: `u + ε·h_a = α`, `v + ε·h_b = β`, `w0 + ε·w1 + ε²·p = α·β`.
pub fn record_triple_constraints(
    slots: &[TripleSlot],
    eps: F128,
    openings: &[(F128, F128)],
    collector: &mut ConstraintCollector,
) -> Result<(), ZkError> {
    if openings.len() != slots.len() {
        return Err(ZkError::TripleCountMismatch {
            expected: slots.len(),
            got: openings.len(),
        });
    }
    let eps2 = eps * eps;
    for (s, &(alpha, beta)) in slots.iter().zip(openings) {
        // c + Σ a_j·h_j = 0 is the constraint Σ a_j·h_j = c (characteristic
        // two), so each form carries the public right-hand side as constant.
        collector.assert_zero(
            &Aff::from_terms(alpha, [(s.u, F128::ONE), (s.h_a, eps)]),
            "triple opening alpha",
        )?;
        collector.assert_zero(
            &Aff::from_terms(beta, [(s.v, F128::ONE), (s.h_b, eps)]),
            "triple opening beta",
        )?;
        collector.assert_zero(
            &Aff::from_terms(alpha * beta, [(s.w0, F128::ONE), (s.w1, eps), (s.p, eps2)]),
            "triple product",
        )?;
    }
    Ok(())
}

fn observe_openings<Ch: Challenger>(challenger: &mut Ch, openings: &[(F128, F128)]) {
    let flat: Vec<F128> = openings.iter().flat_map(|&(a, b)| [a, b]).collect();
    challenger.observe_f128_slice(&flat);
}

// ---------------------------------------------------------------------------
// Prover and verifier
// ---------------------------------------------------------------------------

/// Prover side of the check and of the batching.
///
/// `slots` are all triples of the proof in a fixed order (the order in which
/// the verifier allocates them), `words` the free region with the triple
/// words derived ([`derive_triple_words`]), and `collector` the constraints
/// the verifier records for the padded PIOPs, in the verifier's order. Call
/// after the last padded message. The triple constraints are appended to
/// `collector`; the returned claim batches all of them.
pub fn prove_triple_check<Ch: Challenger>(
    slots: &[TripleSlot],
    words: &[F128],
    collector: &mut ConstraintCollector,
    challenger: &mut Ch,
) -> Result<(TripleCheckProof, TripleCheckOutcome), ZkError> {
    check_triple_slots(slots)?;
    challenger.observe_label(TRIPLE_CHECK_LABEL);
    let (triple_nonce, eps) =
        challenger.grind_pow_and_sample_f128(triple_grinding_bits(slots.len()));
    let triple_openings = triple_openings(slots, words, eps)?;
    observe_openings(challenger, &triple_openings);
    record_triple_constraints(slots, eps, &triple_openings, collector)?;
    let (batching_nonce, chi) =
        challenger.grind_pow_and_sample_f128(batching_grinding_bits(collector.len()));
    let claim = collector.batch(chi);
    Ok((
        TripleCheckProof {
            triple_nonce,
            triple_openings,
            batching_nonce,
        },
        TripleCheckOutcome { claim, eps, chi },
    ))
}

/// Verifier side: replays [`prove_triple_check`] and returns the batched pad
/// claim, which the caller must hand to the merged opening.
///
/// `slots` are the slots of every product sink of the proof, concatenated in
/// the fixed order the protocol prescribes, and `collector` every constraint
/// recorded so far, merged in the same fixed order. Accepting is only sound
/// once the opening has proved the returned claim.
pub fn verify_triple_check<Ch: Challenger>(
    slots: &[TripleSlot],
    proof: &TripleCheckProof,
    collector: &mut ConstraintCollector,
    challenger: &mut Ch,
) -> Result<TripleCheckOutcome, ZkError> {
    check_triple_slots(slots)?;
    if proof.triple_openings.len() != slots.len() {
        return Err(ZkError::TripleCountMismatch {
            expected: slots.len(),
            got: proof.triple_openings.len(),
        });
    }
    challenger.observe_label(TRIPLE_CHECK_LABEL);
    let eps = challenger
        .verify_pow_and_sample_f128(proof.triple_nonce, triple_grinding_bits(slots.len()))
        .ok_or(ZkError::GrindingFailed("triple challenge"))?;
    observe_openings(challenger, &proof.triple_openings);
    record_triple_constraints(slots, eps, &proof.triple_openings, collector)?;
    let chi = challenger
        .verify_pow_and_sample_f128(
            proof.batching_nonce,
            batching_grinding_bits(collector.len()),
        )
        .ok_or(ZkError::GrindingFailed("batching challenge"))?;
    Ok(TripleCheckOutcome {
        claim: collector.batch(chi),
        eps,
        chi,
    })
}

/// [`prove_triple_check`] under the [`crate::zk::ZK_SITE_TARGET_BITS`] per-site
/// work-factor target of full zero-knowledge mode.
pub fn prove_triple_check_zk<Ch: Challenger>(
    slots: &[TripleSlot],
    words: &[F128],
    collector: &mut ConstraintCollector,
    challenger: &mut Ch,
) -> Result<(TripleCheckProof, TripleCheckOutcome), ZkError> {
    check_triple_slots(slots)?;
    challenger.observe_label(TRIPLE_CHECK_LABEL);
    let (triple_nonce, eps) =
        challenger.grind_pow_and_sample_f128(zk_triple_grinding_bits(slots.len()));
    let triple_openings = triple_openings(slots, words, eps)?;
    observe_openings(challenger, &triple_openings);
    record_triple_constraints(slots, eps, &triple_openings, collector)?;
    let (batching_nonce, chi) =
        challenger.grind_pow_and_sample_f128(zk_batching_grinding_bits(collector.len()));
    let claim = collector.batch(chi);
    Ok((
        TripleCheckProof {
            triple_nonce,
            triple_openings,
            batching_nonce,
        },
        TripleCheckOutcome { claim, eps, chi },
    ))
}

/// Verifier side of [`prove_triple_check_zk`].
pub fn verify_triple_check_zk<Ch: Challenger>(
    slots: &[TripleSlot],
    proof: &TripleCheckProof,
    collector: &mut ConstraintCollector,
    challenger: &mut Ch,
) -> Result<TripleCheckOutcome, ZkError> {
    check_triple_slots(slots)?;
    if proof.triple_openings.len() != slots.len() {
        return Err(ZkError::TripleCountMismatch {
            expected: slots.len(),
            got: proof.triple_openings.len(),
        });
    }
    challenger.observe_label(TRIPLE_CHECK_LABEL);
    let eps = challenger
        .verify_pow_and_sample_f128(proof.triple_nonce, zk_triple_grinding_bits(slots.len()))
        .ok_or(ZkError::GrindingFailed("triple challenge"))?;
    observe_openings(challenger, &proof.triple_openings);
    record_triple_constraints(slots, eps, &proof.triple_openings, collector)?;
    let chi = challenger
        .verify_pow_and_sample_f128(
            proof.batching_nonce,
            zk_batching_grinding_bits(collector.len()),
        )
        .ok_or(ZkError::GrindingFailed("batching challenge"))?;
    Ok(TripleCheckOutcome {
        claim: collector.batch(chi),
        eps,
        chi,
    })
}
