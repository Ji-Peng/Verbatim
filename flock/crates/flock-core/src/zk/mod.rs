//! Shared types of the zero-knowledge mode.
//!
//! In zero-knowledge mode every witness-dependent field element that a PIOP
//! sends is one-time padded: the prover sends `m' = m + h`, where `h` is a
//! uniform word of the *free region* of the committed vector, a region that
//! no table, constraint or PIOP claim touches. The verifier runs its usual
//! code on affine forms in the unknown pads, collects the resulting linear
//! constraints and proves them at the end with one sparse claim on the free
//! region inside the existing opening.
//!
//! - [`tape`]: which pad each message uses ([`PadTape`], [`PadCursor`],
//!   [`PadStream`]).
//! - [`aff`]: the affine forms ([`Aff`]), the value trait verifiers are
//!   written against ([`MsgValue`]) and the conversion of received values
//!   ([`MsgInbox`]).
//! - [`collector`]: equality tests ([`ConstraintSink`],
//!   [`ConstraintCollector`]), their batching into a [`SparseClaim`], and
//!   products of two values ([`ProductSink`]).
//! - [`triples`]: the check that discharges the products of two padded
//!   messages, and the drawing of the batching challenge
//!   ([`prove_triple_check`], [`verify_triple_check`]).
//! - [`rank`]: the public rank test under which the bit-mask words make the
//!   ring-switching vectors `s_hat_v` uniform ([`check_bit_mask_rank`]).
//! - [`randomness`]: the prover's randomness, one fresh seed per proof
//!   attempt and the derivation of every random object from it
//!   ([`ZkRandomness`]), and the restart loop that draws a new instance per
//!   attempt ([`restart_with_fresh_randomness`]).
//! - [`wipe`]: overwriting secret buffers when they are released
//!   ([`WipeOnDrop`]).
//!
//! The mode itself is the `zk` flag of [`crate::pcs::PcsParams`]. When set,
//! the union statement binding absorbs [`ZK_STATEMENT_LABEL`] after its
//! existing observations; when clear, nothing changes, so proofs and
//! transcripts are byte-identical to those of a build without this module.

pub mod aff;
pub mod collector;
pub mod randomness;
pub mod rank;
pub mod tape;
pub mod triples;
pub mod wipe;

use core::fmt;

pub use aff::{Aff, ClearInbox, MsgInbox, MsgValue, PaddedInbox};
pub use collector::{
    ClearChecks, ClearProducts, ConstraintCollector, ConstraintSink, DeferredTriples,
    LinearConstraint, ProductSink, SparseClaim, TRIPLE_WORDS, TripleSlot, batching_grinding_bits,
    triple_grinding_bits, zk_batching_grinding_bits, zk_triple_grinding_bits,
};
pub use randomness::{
    Exhausted, Restarted, ZK_SEED_BYTES, ZkRandomness, ZkStream, restart_with_fresh_randomness,
};
pub use rank::{
    BitMaskRank, FULL_RANK, RankDeficient, bit_mask_rank, bit_mask_rank_of_claims,
    check_bit_mask_rank, check_bit_mask_rank_of_claims, full_rank_for,
};
pub use tape::{PadChain, PadCursor, PadIndex, PadStream, PadTape};
pub use triples::{
    TRIPLE_CHECK_LABEL, TRIPLE_CONSTRAINTS, TripleCheckOutcome, TripleCheckProof, TripleRing,
    TripleWords, check_triple_slots, derive_triple_words, plan_triples, prove_triple_check,
    prove_triple_check_zk, record_triple_constraints, triple_opening, triple_openings,
    triple_product_holds, triple_words, verify_triple_check, verify_triple_check_zk,
};
pub use wipe::{Wipe, WipeOnDrop, WipeWord, wipe_slice, wipe_vec};

/// Label the union statement binding absorbs when zero-knowledge mode is on,
/// so that a proof made in one mode never verifies in the other.
pub const ZK_STATEMENT_LABEL: &[u8] = b"flock-zk-mode-v1";

/// Proven and verifier-enforced upper bound on the number of interactive
/// Fiat--Shamir challenge sites `r` in a zero-knowledge union circuit proof
/// ([`crate::verifier::zk::zk_challenge_site_count`], checked in
/// [`crate::verifier::zk::check_zk_statement`]).
///
/// Across all sub-protocols of `R1csProofCircuitZk` — wiring dual-fingerprint
/// GKR (`1 + 2·μ_w + C(μ_w, 2)`), tuple or bit bus (`≤ 4 + 3·μ_b + C(μ_b, 2) + κ`),
/// Boolean zerocheck (`m_bool − 4`), Boolean union lincheck, product-triple
/// check and pad batching (`2`), merged opening + multipoint + Frobenius
/// assist (`n_rs + 4 + 4·(m − 7)`), and masked level-0 + recursive Ligerito —
/// supported shapes have `r ≈ 698` (512×512) to `r ≈ 1,053` (full-resolution
/// `m = 33..35`) and `r ≤ 1,300` even at `m = 36..37`, staying strictly below `2,046`.
///
/// With `Δ = ZK_UNION_BOUND_BITS = 11` extra work bits per site
/// (`ZK_SITE_TARGET_BITS = 139`, so every site satisfies
/// `ε_i · π_i ≤ 2^-139 · 2^128 / (2^128 − 1)` after accounting for `F_{2^128} \ {1}`
/// rejection sampling at equality-sumcheck sites), setting `r_max = 2,046` ensures
/// that for all `T ≥ 0` (`T` integer):
///
/// `(T + r_max) · 2^-139 · 2^128 / (2^128 − 1) ≤ max(1, T) · 2^-128`
///
/// (in particular, at `T = 0` and `T = 1` the factor `(T + 2,046) / 2,048 ≤ 2,047 / 2,048`
/// absorbs `2^128 / (2^128 − 1)`, whereas `r_max = 2,047` at `T = 1` would give
/// `(2^128 / (2^128 − 1)) · 2^-128 > 2^-128`).
pub const ZK_MAX_CHALLENGE_SITES: usize = 2046;

/// Union-bound headroom `ceil(log2(ZK_MAX_CHALLENGE_SITES + 2)) = 11` added to
/// the 128-bit baseline at every zero-knowledge challenge site.
pub const ZK_UNION_BOUND_BITS: u32 = 11;

/// Per-site work-factor target `128 + ZK_UNION_BOUND_BITS = 139` bits in
/// zero-knowledge mode.
pub const ZK_SITE_TARGET_BITS: usize = 128 + ZK_UNION_BOUND_BITS as usize;

/// Verifier-enforced cap on `μ` (`μ_w`, `μ_b`) of dual-fingerprint product-GKR
/// trees in zero-knowledge mode (`30` maximum across all supported `m ≤ 37`
/// circuits, including `2×` downscale, `DRI`, and `4:4:4` custom-DHT layouts,
/// plus a `1`-bit margin):
/// - HVZK blinding bound: `L_w, L_b ≤ 2^31` implies
///   `(2·L_w + 2·L_b) / 2^128 ≤ 2^33 / 2^128 = 2^-95`;
/// - Zero-PoW dual-fingerprint soundness: `((2^31 − 1) / 2^128)^2 < 2^-194 < 2^-139`
///   ([`ZK_SITE_TARGET_BITS`]).
pub const ZK_MAX_DUAL_GKR_MU: usize = 31;

/// Leading-zero PoW bits required on an `F_{2^128}` challenge of Schwartz--Zippel
/// numerator `degree` so that `(degree / 2^128) · 2^-bits ≤ 2^-ZK_SITE_TARGET_BITS`
/// (`ceil(log2(degree)) + ZK_UNION_BOUND_BITS`, or `0` when `degree == 0`).
#[inline]
pub const fn zk_grinding_bits_for_degree(degree: usize) -> u32 {
    if degree == 0 {
        0
    } else if degree == 1 {
        ZK_UNION_BOUND_BITS
    } else {
        (usize::BITS - (degree - 1).leading_zeros()) + ZK_UNION_BOUND_BITS
    }
}

/// Errors of the zero-knowledge layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZkError {
    /// A chain appears twice in a tape layout.
    DuplicateChain(PadChain),
    /// The layout does not fit in `usize`.
    LayoutOverflow,
    /// A chain that is not part of the tape.
    UnknownChain(PadChain),
    /// A chain ran out of pads.
    TapeExhausted { chain: PadChain, capacity: usize },
    /// A pad offset beyond the provided free-region contents.
    PadOutOfRange { index: PadIndex, len: usize },
    /// A chain consumed a different number of pads than the shape prescribes.
    PadCountMismatch {
        chain: PadChain,
        expected: usize,
        consumed: usize,
    },
    /// An equality test that fails whatever the pads are.
    CheckFailed(&'static str),
    /// A product whose operands cannot be linearized.
    NonlinearOperand(&'static str),
    /// A triple word that is also another triple's word or a factor pad.
    TripleWordReused(PadIndex),
    /// The proof answers a different number of triples than the verifier
    /// allocated.
    TripleCountMismatch { expected: usize, got: usize },
    /// A grinding nonce that does not meet its target.
    GrindingFailed(&'static str),
}

impl fmt::Display for ZkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateChain(c) => write!(f, "pad chain {c} appears twice in the layout"),
            Self::LayoutOverflow => f.write_str("pad tape layout overflows"),
            Self::UnknownChain(c) => write!(f, "pad chain {c} is not in the tape"),
            Self::TapeExhausted { chain, capacity } => {
                write!(f, "pad chain {chain} exhausted (capacity {capacity})")
            }
            Self::PadOutOfRange { index, len } => {
                write!(f, "{index} outside the free region of {len} words")
            }
            Self::PadCountMismatch {
                chain,
                expected,
                consumed,
            } => write!(
                f,
                "pad chain {chain} consumed {consumed} pads, expected {expected}"
            ),
            Self::CheckFailed(label) => write!(f, "check failed: {label}"),
            Self::NonlinearOperand(label) => {
                write!(f, "product operand is not a single-pad form: {label}")
            }
            Self::TripleWordReused(index) => {
                write!(f, "{index} is used by more than one role in the triples")
            }
            Self::TripleCountMismatch { expected, got } => {
                write!(f, "{got} triple openings, expected {expected}")
            }
            Self::GrindingFailed(label) => write!(f, "grinding nonce rejected: {label}"),
        }
    }
}

impl std::error::Error for ZkError {}

/// The pad claim `claim` (entries indexed by free-region offset) as entries
/// on the committed dense stack of `union`, the form the merged opening
/// consumes ([`crate::pcs::SparseWordClaim`]): free word `i` is dense word
/// `union.free_word_range().start + i`. An offset beyond the free region is
/// an error, so a claim can never reach a word some PIOP sums over.
pub fn dense_pad_claim(
    union: &crate::union::UnionInstance<'_>,
    claim: &SparseClaim,
) -> Result<Vec<(usize, crate::field::F128)>, ZkError> {
    let range = union.free_word_range();
    let len = range.len();
    if let Some(&(index, _)) = claim.entries.iter().find(|(i, _)| i.0 >= len) {
        return Err(ZkError::PadOutOfRange { index, len });
    }
    Ok(claim.to_dense(|i| range.start + i.0))
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod triple_tests;
