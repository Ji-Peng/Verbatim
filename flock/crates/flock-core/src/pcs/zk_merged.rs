//! Zero-knowledge form of the merged opening's dense sum-check.
//!
//! In zero-knowledge mode the round messages `(G(1), G(∞))` of the merged
//! sum-check `Σ_d q[d]·W[d] = t` are sent one-time padded, and the final
//! value `q̂(ρ)` is not sent at all. The pads are not words of the committed
//! stack `q`: they are coefficients of the level-0 extension `E_0` of lane 0
//! (see [`LevelZeroExtLayout`]), which the inner opening proves together
//! with `q̂(ρ)`. A sparse claim on words of `q` would instead pass through
//! the lane fold of the inner opening and mix the lanes' data.
//!
//! The verifier folds the padded messages exactly as it folds clear ones.
//! The fold `c ↦ (1+r)·c + G(1) + (r+r²)·G(∞)` is linear in the messages,
//! so the folded claim on the padded messages, `c**`, differs from the
//! folded claim on the true messages by `⟨λ², h²⟩`, where `h²` are the pads
//! and `λ²` depends on the round challenges only
//! ([`merged_round_pad_coeffs`]). The sum-check ends in the claim
//!
//! `V·q̂(ρ) + ⟨λ², h²⟩ = c**`
//!
//! with `V = Ŵ(ρ)` proved by the Frobenius assist (plus the sparse claim's
//! own weight, which the verifier evaluates). [`MaskedEvalClaim`] is that
//! claim; the merged opening hands it to its inner opening.

use serde::{Deserialize, Serialize};

use super::{
    F128, RingSwitchProof, jagged::MultipointTwistedProof, ligerito::LevelZeroZkStatement,
};

/// Source of the pads of the merged sum-check's round messages.
///
/// Pad `2k` masks `G(1)` of round `k` and pad `2k + 1` masks `G(∞)`. A
/// source must serve at least `2·rounds` pads; every pad is used for one
/// message only and must be uniform and independent of everything else the
/// prover sends (in the protocol they are coefficients of `E_0`, see
/// [`LevelZeroExtLayout::merged_round_pads`]).
pub trait PadSource {
    /// Number of pads the source holds.
    fn pad_count(&self) -> usize;
    /// Pad `k`, for `k < self.pad_count()`.
    fn pad(&self, k: usize) -> F128;
}

impl PadSource for [F128] {
    fn pad_count(&self) -> usize {
        self.len()
    }

    fn pad(&self, k: usize) -> F128 {
        self[k]
    }
}

impl PadSource for Vec<F128> {
    fn pad_count(&self) -> usize {
        self.len()
    }

    fn pad(&self, k: usize) -> F128 {
        self[k]
    }
}

/// `count` zero pads: the zero-knowledge opening then sends exactly the
/// clear opening's round messages.
#[derive(Clone, Copy, Debug)]
pub struct ZeroPads(pub usize);

impl PadSource for ZeroPads {
    fn pad_count(&self) -> usize {
        self.0
    }

    fn pad(&self, k: usize) -> F128 {
        assert!(k < self.0, "pad {k} beyond the {} zero pads", self.0);
        F128::ZERO
    }
}

/// Coordinates of the level-0 extension `E_l` of a lane (the lowest `R`
/// coefficients of its extended encoding) in zero-knowledge mode.
///
/// | coordinates | content |
/// |---|---|
/// | `0 .. t0` | query masks (every lane) |
/// | `t0` | claim mask `A_l` (every lane) |
/// | `t0 + 1` | claim mask `C_l` (every lane) |
/// | `t0 + 2 .. t0 + 2 + 2·log_n` | lane 0: pads of the merged sum-check's round messages; other lanes: uniform |
///
/// `t0` is the number of level-0 queries and `log_n` the number of merged
/// sum-check rounds (the log of the dense word count, `m − 7`). The query
/// masks take the lowest coordinates, so that once the other coordinates
/// are known the `t0` opened symbols of a lane are evaluations of a
/// polynomial of degree `< t0` with uniform coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelZeroExtLayout {
    /// Level-0 query count `t0`.
    pub level0_queries: usize,
    /// Merged sum-check rounds `log_n`.
    pub log_n: usize,
}

impl LevelZeroExtLayout {
    pub const fn new(level0_queries: usize, log_n: usize) -> Self {
        Self {
            level0_queries,
            log_n,
        }
    }

    /// The query-mask coordinates `0 .. t0`.
    pub const fn query_masks(&self) -> core::ops::Range<usize> {
        0..self.level0_queries
    }

    /// The coordinate of the claim mask `A_l`.
    pub const fn claim_mask_a(&self) -> usize {
        self.level0_queries
    }

    /// The coordinate of the claim mask `C_l`.
    pub const fn claim_mask_c(&self) -> usize {
        self.level0_queries + 1
    }

    /// The coordinates of lane 0 that hold the merged round pads, in pad
    /// order (pad `k` is coordinate `t0 + 2 + k`).
    pub const fn merged_round_pads(&self) -> core::ops::Range<usize> {
        self.level0_queries + 2..self.level0_queries + 2 + 2 * self.log_n
    }

    /// The least extension length that holds every coordinate above; equal
    /// to [`super::ligerito::zk_min_ext_len`].
    pub const fn min_ext_len(&self) -> usize {
        self.level0_queries + 2 + 2 * self.log_n
    }

    /// The merged round pads inside lane 0's extension `ext0` (length at
    /// least [`Self::min_ext_len`]).
    pub fn lane_zero_pads<'a>(&self, ext0: &'a [F128]) -> &'a [F128] {
        &ext0[self.merged_round_pads()]
    }
}

/// The level-0 extensions `E_l` of all committed lanes, as the prover keeps
/// them beside the stack: lane `l` is `words[l·R .. (l+1)·R)`, `R =
/// ext_len`, in the coordinates of `layout`.
///
/// It serves the two consumers of `E` in zero-knowledge mode: the merged
/// opening, which takes lane 0's round pads ([`Self::round_pads`]), and the
/// level-0 opening, which reads the claim masks of every lane.
#[derive(Clone, Copy, Debug)]
pub struct LevelZeroExtension<'a> {
    words: &'a [F128],
    ext_len: usize,
    layout: LevelZeroExtLayout,
}

impl<'a> LevelZeroExtension<'a> {
    /// Panics unless `words` holds a whole number (at least one) of lanes of
    /// `ext_len` words and `ext_len` fits the layout.
    pub fn new(words: &'a [F128], ext_len: usize, layout: LevelZeroExtLayout) -> Self {
        assert!(
            ext_len >= layout.min_ext_len(),
            "extension of {ext_len} words for a layout of {}",
            layout.min_ext_len()
        );
        assert!(
            !words.is_empty() && words.len().is_multiple_of(ext_len),
            "{} extension words are not whole lanes of {ext_len}",
            words.len()
        );
        Self {
            words,
            ext_len,
            layout,
        }
    }

    /// `R`.
    pub fn ext_len(&self) -> usize {
        self.ext_len
    }

    /// The number of committed lanes `t`.
    pub fn num_lanes(&self) -> usize {
        self.words.len() / self.ext_len
    }

    pub fn layout(&self) -> LevelZeroExtLayout {
        self.layout
    }

    /// `E_l`.
    pub fn lane(&self, l: usize) -> &'a [F128] {
        &self.words[l * self.ext_len..(l + 1) * self.ext_len]
    }

    /// All lanes, lane-major.
    pub fn words(&self) -> &'a [F128] {
        self.words
    }

    /// The merged round pads: lane 0's coordinates
    /// [`LevelZeroExtLayout::merged_round_pads`]. This is the pad source the
    /// zero-knowledge merged opening must be given.
    pub fn round_pads(&self) -> &'a [F128] {
        self.layout.lane_zero_pads(self.lane(0))
    }
}

/// `λ²`: the coefficient of each round pad in the merged sum-check's final
/// claim, for the round challenges `rho` in round order.
///
/// One round maps the running claim `c` and the round message to
/// `(1+r)·c + G(1) + (r+r²)·G(∞)`. A pad added in round `k` therefore ends
/// with coefficient `Π_{j>k} (1+r_j)` (for `G(1)`) or
/// `(r_k+r_k²)·Π_{j>k} (1+r_j)` (for `G(∞)`). The result has `2·|rho|`
/// entries in pad order.
pub fn merged_round_pad_coeffs(rho: &[F128]) -> Vec<F128> {
    let mut out = vec![F128::ZERO; 2 * rho.len()];
    let mut suffix = F128::ONE;
    for (k, &r) in rho.iter().enumerate().rev() {
        out[2 * k] = suffix;
        out[2 * k + 1] = (r + r * r) * suffix;
        suffix *= F128::ONE + r;
    }
    out
}

/// The merged sum-check's final claim in zero-knowledge mode:
/// `weight·q̂(point) + ⟨pad_coeffs, h²⟩ = target`, with `h²` the round pads.
///
/// Every field is public: `point` (`ρ`, in the coordinate order of
/// `q̂`, least significant word-index bit first) and `pad_coeffs` (`λ²`)
/// are functions of the challenges, `weight` (`V`) is the assisted weight
/// value, and `target` (`c**`) is the claim folded through the padded
/// messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedEvalClaim {
    pub point: Vec<F128>,
    pub weight: F128,
    pub pad_coeffs: Vec<F128>,
    pub target: F128,
}

impl MaskedEvalClaim {
    /// `⟨λ², h²⟩` for the pads `pads`.
    pub fn pad_part(&self, pads: &(impl PadSource + ?Sized)) -> F128 {
        assert!(
            pads.pad_count() >= self.pad_coeffs.len(),
            "{} pads for {} round words",
            pads.pad_count(),
            self.pad_coeffs.len()
        );
        self.pad_coeffs
            .iter()
            .enumerate()
            .fold(F128::ZERO, |acc, (k, &c)| acc + c * pads.pad(k))
    }

    /// Whether the claim holds for `q̂(point) = q_at_point` and the pads
    /// `pads`. This is the direct check that stands in for the inner
    /// opening where the pads and `q` are at hand (tests).
    pub fn holds(&self, q_at_point: F128, pads: &(impl PadSource + ?Sized)) -> bool {
        self.weight * q_at_point + self.pad_part(pads) == self.target
    }

    /// The public inputs of the zero-knowledge level-0 opening of this
    /// claim, for a lane-major commitment with `2^initial_k` lane blocks and
    /// extension length `ext_len`: the lane coordinates are the top
    /// `initial_k` coordinates of the point, and the pad weights are `λ²`.
    pub fn level_zero_statement(
        &self,
        ext_len: usize,
        initial_k: usize,
    ) -> LevelZeroZkStatement<'_> {
        assert!(initial_k <= self.point.len());
        LevelZeroZkStatement {
            ext_len,
            weight: self.weight,
            rho_lane: &self.point[self.point.len() - initial_k..],
            pad_weights: &self.pad_coeffs,
        }
    }
}

/// Proof of the zero-knowledge merged opening: the clear proof
/// ([`super::MergedOpenProof`]) without `q_eval` and without the inner
/// opening, which is a separate object proving the [`MaskedEvalClaim`].
/// `merged_rounds` hold the padded round messages.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergedOpenProofZk {
    pub ring_switches: Vec<RingSwitchProof>,
    #[serde(default)]
    pub batching_nonces: Vec<u64>,
    pub merged_rounds: Vec<(F128, F128)>,
    #[serde(default)]
    pub merged_round_nonces: Vec<u64>,
    pub frobenius: MultipointTwistedProof,
}

/// What the zero-knowledge merged opening hands to its inner opening on the
/// prover side. `q_eval` and `lane_values` are private to the prover and
/// must never be sent in the clear.
#[derive(Clone, Debug)]
pub struct ZkInnerOpenInput {
    /// The committed stack, moved in.
    pub q: Vec<F128>,
    /// The claim the inner opening proves.
    pub claim: MaskedEvalClaim,
    /// `q̂(ρ)`.
    pub q_eval: F128,
    /// The merged sum-check's folded stack at `2^initial_k` words (one value
    /// per lane block, `F̂_l(ρ_low)`), when the fold passes that size.
    pub lane_values: Option<Vec<F128>>,
}

/// Output of the zero-knowledge merged opening on the prover side.
#[derive(Clone, Debug)]
pub struct ZkMergedOpening<O> {
    pub proof: MergedOpenProofZk,
    /// The inner opening's output.
    pub inner: O,
    /// The claim handed to the inner opening (the verifier derives the same).
    pub claim: MaskedEvalClaim,
}

#[cfg(test)]
mod tests;
