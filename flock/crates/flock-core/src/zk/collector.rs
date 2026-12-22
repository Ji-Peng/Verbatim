//! Equality tests and products of verifier values.
//!
//! A verifier written against [`MsgValue`] states every test as
//! `sink.assert_eq(lhs, rhs)` and every product of two message values as
//! `products.product(a, b)`. In the clear both act immediately. On affine
//! forms:
//!
//! - an equality whose difference is a non-zero constant fails at once; one
//!   whose difference is zero holds; any other one is recorded as the linear
//!   constraint `Σ a_j·h_j = c` on the pads;
//! - a product of two single-pad forms is linearized with a triple
//!   `(p, u, v, w0, w1)` of free-region words, where `p` stands for the
//!   product of the two pads. The identity `p = h_a·h_b` is discharged by the
//!   triple check of [`crate::zk::triples`].
//!
//! At the end of the padded part of the protocol the recorded constraints
//! are batched with powers of one challenge `χ` into one sparse claim
//! `⟨λ, h⟩ = c*` ([`ConstraintCollector::batch`]). Required order of the
//! transcript: every padded message, then the triple challenge `ε`, then the
//! triple answers `α_i, β_i` (whose constraints join the collector), then `χ`
//! after [`batching_grinding_bits`] bits of grinding. `χ` must be sampled
//! after the last constraint is fixed, since the batching error is a
//! polynomial of degree `N_c − 1` in `χ`.

use std::collections::BTreeMap;

use crate::{
    challenger::grinding_bits_for_degree,
    field::F128,
    zk::{
        ZkError,
        aff::{Aff, MsgValue},
        tape::{PadCursor, PadIndex},
        zk_grinding_bits_for_degree,
    },
};

/// Receives the equality tests of a verifier.
pub trait ConstraintSink<V: MsgValue> {
    /// Require `lhs = rhs`. `label` names the test in errors and in the
    /// recorded constraint.
    fn assert_eq(&mut self, lhs: &V, rhs: &V, label: &'static str) -> Result<(), ZkError>;
}

/// Equality tests in the clear: compare and fail at once.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClearChecks;

impl ConstraintSink<F128> for ClearChecks {
    fn assert_eq(&mut self, lhs: &F128, rhs: &F128, label: &'static str) -> Result<(), ZkError> {
        if lhs == rhs {
            Ok(())
        } else {
            Err(ZkError::CheckFailed(label))
        }
    }
}

/// One recorded constraint `Σ coeff·h[index] = rhs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearConstraint {
    /// Sorted by index, no zero coefficient, never empty.
    pub terms: Vec<(PadIndex, F128)>,
    pub rhs: F128,
    pub label: &'static str,
}

impl LinearConstraint {
    /// Whether the pad assignment `pad` satisfies the constraint.
    pub fn holds(&self, pad: impl Fn(PadIndex) -> F128) -> bool {
        dot(&self.terms, pad) == self.rhs
    }
}

fn dot(terms: &[(PadIndex, F128)], pad: impl Fn(PadIndex) -> F128) -> F128 {
    terms
        .iter()
        .fold(F128::ZERO, |acc, &(i, a)| acc + a * pad(i))
}

/// The sparse claim `Σ_j λ_j·h_j = target` that the batched constraints
/// reduce to.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SparseClaim {
    /// Sorted by index, no zero coefficient.
    pub entries: Vec<(PadIndex, F128)>,
    pub target: F128,
}

impl SparseClaim {
    /// Whether the pad assignment `pad` satisfies the claim.
    pub fn holds(&self, pad: impl Fn(PadIndex) -> F128) -> bool {
        dot(&self.entries, pad) == self.target
    }

    /// The entries with each free-region offset replaced by its position in
    /// the committed dense vector, as the opening consumes them.
    pub fn to_dense(&self, dense_index: impl Fn(PadIndex) -> usize) -> Vec<(usize, F128)> {
        self.entries
            .iter()
            .map(|&(i, a)| (dense_index(i), a))
            .collect()
    }
}

/// Grinding bits before the batching challenge `χ` for `n_constraints`
/// constraints: `⌊log2 N_c⌋ + 1` (zero when there is nothing to batch).
pub const fn batching_grinding_bits(n_constraints: usize) -> u32 {
    grinding_bits_for_degree(n_constraints)
}

/// Grinding bits before the triple challenge `ε` for `n_triples` triples.
///
/// Every triple's committed words `(h_a, h_b, p, u, v, w0, w1)` are fixed
/// before `ε` is drawn, and [`crate::zk::triples::check_triple_slots`] ensures
/// each slot's `(p, u, v, w0, w1)` are distinct and disjoint from factor pads
/// so all three linear constraints of every slot are non-constant and recorded.
/// Because a cheating prover must satisfy all `3K` constraints simultaneously,
/// any single defective slot `i*` with `p_{i*} ≠ h_{a,i*}·h_{b,i*}` imposes
/// `(w0_{i*} − u_{i*}·v_{i*}) + ε·(w1_{i*} − h_{a,i*}·v_{i*} − h_{b,i*}·u_{i*})
/// + ε²·(p_{i*} − h_{a,i*}·h_{b,i*}) = 0`, a nonzero quadratic polynomial over
/// `F_{2^128}` with at most 2 roots. The raw soundness error is therefore at
/// most `2 / |F_{2^128}|` for any `K ≥ 1` (zero when `K = 0`), independent of
/// `K`.
pub const fn triple_grinding_bits(n_triples: usize) -> u32 {
    if n_triples == 0 {
        0
    } else {
        grinding_bits_for_degree(2)
    }
}

/// Zero-knowledge end-to-end counterpart of [`batching_grinding_bits`]:
/// `n_constraints` linear constraints batched with `1, χ, ..., χ^(n_constraints−1)`
/// have degree `n_constraints − 1`, ground to [`crate::zk::ZK_SITE_TARGET_BITS`].
pub const fn zk_batching_grinding_bits(n_constraints: usize) -> u32 {
    zk_grinding_bits_for_degree(n_constraints.saturating_sub(1))
}

/// Zero-knowledge end-to-end counterpart of [`triple_grinding_bits`]:
/// grinds the degree-2 triple equation to [`crate::zk::ZK_SITE_TARGET_BITS`].
pub const fn zk_triple_grinding_bits(n_triples: usize) -> u32 {
    if n_triples == 0 {
        0
    } else {
        zk_grinding_bits_for_degree(2)
    }
}

/// Records the equality tests on affine forms.
#[derive(Clone, Debug, Default)]
pub struct ConstraintCollector {
    constraints: Vec<LinearConstraint>,
}

impl ConstraintCollector {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of recorded constraints.
    pub fn len(&self) -> usize {
        self.constraints.len()
    }

    pub fn is_empty(&self) -> bool {
        self.constraints.is_empty()
    }

    /// The recorded constraints, in recording order.
    pub fn constraints(&self) -> &[LinearConstraint] {
        &self.constraints
    }

    /// Require `form = 0`: fails at once if `form` is a non-zero constant,
    /// records `Σ a_j h_j = c` otherwise (nothing if `form` is zero).
    pub fn assert_zero(&mut self, form: &Aff, label: &'static str) -> Result<(), ZkError> {
        if form.is_constant() {
            return if form.constant_part().is_zero() {
                Ok(())
            } else {
                Err(ZkError::CheckFailed(label))
            };
        }
        // c + Σ a_j h_j = 0  ⇔  Σ a_j h_j = c  (characteristic two).
        self.constraints.push(LinearConstraint {
            terms: form.terms().to_vec(),
            rhs: form.constant_part(),
            label,
        });
        Ok(())
    }

    /// Append the constraints of `other` after those of `self`. The order of
    /// constraints is part of the protocol (it fixes the power of `χ` each
    /// one receives), so callers must merge collectors in a fixed order.
    pub fn append(&mut self, other: ConstraintCollector) {
        self.constraints.extend(other.constraints);
    }

    /// Index of the first constraint that the pad assignment `pad` violates.
    /// A test and debugging aid: a verifier never knows the pads.
    pub fn first_violation(&self, pad: impl Fn(PadIndex) -> F128) -> Option<usize> {
        self.constraints.iter().position(|c| !c.holds(&pad))
    }

    /// Batch the constraints with the powers `χ^0, χ^1, …` in recording
    /// order: `λ = Σ_i χ^i·a_i`, `c* = Σ_i χ^i·c_i`. If one constraint fails
    /// for the committed pads, the claim fails except for at most `N_c − 1`
    /// values of `χ`.
    pub fn batch(&self, chi: F128) -> SparseClaim {
        let mut acc: BTreeMap<PadIndex, F128> = BTreeMap::new();
        let mut target = F128::ZERO;
        let mut power = F128::ONE;
        for c in &self.constraints {
            target += power * c.rhs;
            for &(i, a) in &c.terms {
                *acc.entry(i).or_insert(F128::ZERO) += power * a;
            }
            power *= chi;
        }
        SparseClaim {
            entries: acc.into_iter().filter(|(_, a)| !a.is_zero()).collect(),
            target,
        }
    }
}

impl ConstraintSink<Aff> for ConstraintCollector {
    fn assert_eq(&mut self, lhs: &Aff, rhs: &Aff, label: &'static str) -> Result<(), ZkError> {
        self.assert_zero(&(lhs - rhs), label)
    }
}

/// Computes the product of two verifier values.
pub trait ProductSink<V: MsgValue> {
    fn product(&mut self, a: &V, b: &V, label: &'static str) -> Result<V, ZkError>;
}

/// Products in the clear.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClearProducts;

impl ProductSink<F128> for ClearProducts {
    fn product(&mut self, a: &F128, b: &F128, _label: &'static str) -> Result<F128, ZkError> {
        Ok(*a * *b)
    }
}

/// Free-region words of one triple, in this order on the triple chain.
pub const TRIPLE_WORDS: usize = 5;

/// The free-region words of one product of two padded messages
/// `a = c_a + κ_a·h_a`, `b = c_b + κ_b·h_b`.
///
/// The prover sets `p = h_a·h_b`, draws `u, v` uniformly and sets
/// `w0 = u·v`, `w1 = h_a·v + h_b·u`. After the challenge `ε` it sends
/// `α = u + ε·h_a`, `β = v + ε·h_b`, and the verifier records
/// `u + ε·h_a = α`, `v + ε·h_b = β`, `w0 + ε·w1 + ε²·p = α·β`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TripleSlot {
    pub h_a: PadIndex,
    pub h_b: PadIndex,
    pub p: PadIndex,
    pub u: PadIndex,
    pub v: PadIndex,
    pub w0: PadIndex,
    pub w1: PadIndex,
    pub label: &'static str,
}

/// Products of affine forms, linearized with triples whose check is left to
/// the caller.
///
/// A product with a constant factor is exact and uses no triple. A product of
/// two single-pad forms with distinct pads takes the next [`TRIPLE_WORDS`]
/// words `p, u, v, w0, w1` of the triple cursor and returns
/// `c_a·c_b + c_a·κ_b·h_b + c_b·κ_a·h_a + κ_a·κ_b·p`. Any other operand is
/// rejected: the linearization needs each factor to carry exactly one pad.
///
/// **Not sound on its own:** `p` is unconstrained until every slot returned
/// by [`Self::into_slots`] has been discharged by the triple check
/// ([`crate::zk::triples::verify_triple_check`]). A verifier must not accept
/// before that.
#[derive(Clone, Debug)]
#[must_use = "the triple slots must be discharged by the triple check"]
pub struct DeferredTriples {
    cursor: PadCursor,
    slots: Vec<TripleSlot>,
}

impl DeferredTriples {
    /// Draw triple words from `cursor` (normally the triple chain).
    pub fn new(cursor: PadCursor) -> Self {
        Self {
            cursor,
            slots: Vec::new(),
        }
    }

    /// The slots allocated so far, in product order.
    pub fn slots(&self) -> &[TripleSlot] {
        &self.slots
    }

    /// The cursor of the triple chain.
    pub fn cursor(&self) -> &PadCursor {
        &self.cursor
    }

    /// The slots, for the triple check.
    pub fn into_slots(self) -> Vec<TripleSlot> {
        self.slots
    }
}

impl ProductSink<Aff> for DeferredTriples {
    fn product(&mut self, a: &Aff, b: &Aff, label: &'static str) -> Result<Aff, ZkError> {
        if let Some(ca) = a.as_constant() {
            return Ok(b.scale(ca));
        }
        if let Some(cb) = b.as_constant() {
            return Ok(a.scale(cb));
        }
        let (Some((ca, ha, ka)), Some((cb, hb, kb))) = (a.as_single_pad(), b.as_single_pad())
        else {
            return Err(ZkError::NonlinearOperand(label));
        };
        if ha == hb {
            // `h_a²` is F_2-linear but not F_{2^128}-linear in `h_a`; the
            // protocol never multiplies two messages padded with one pad.
            return Err(ZkError::NonlinearOperand(label));
        }
        if self.cursor.remaining() < TRIPLE_WORDS {
            return Err(ZkError::TapeExhausted {
                chain: self.cursor.chain(),
                capacity: self.cursor.consumed() + self.cursor.remaining(),
            });
        }
        let p = self.cursor.next_index()?;
        let u = self.cursor.next_index()?;
        let v = self.cursor.next_index()?;
        let w0 = self.cursor.next_index()?;
        let w1 = self.cursor.next_index()?;
        self.slots.push(TripleSlot {
            h_a: ha,
            h_b: hb,
            p,
            u,
            v,
            w0,
            w1,
            label,
        });
        Ok(Aff::from_terms(
            ca * cb,
            [(hb, ca * kb), (ha, cb * ka), (p, ka * kb)],
        ))
    }
}
