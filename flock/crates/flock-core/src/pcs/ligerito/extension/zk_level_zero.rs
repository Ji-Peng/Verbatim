//! Level 0 of the Ligerito opening in zero-knowledge mode: the public algebra
//! that the verifier runs and that the prover must match.
//!
//! # Encoding
//!
//! Lane `l` (`l < t`) of the level-0 commitment carries data `F_l` of `2^D`
//! words and an extension `E_l` of `R` words. Its codeword is the evaluation
//! of `P_l = Σ_{j<R} E_l[j]·X_j + Σ_{R≤j<2^D} F_l[j]·X_j + Ŵ_D·Σ_{j<R}
//! F_l[j]·X_j` (`X_j` the novel basis, `Ŵ_D` the normalized subspace
//! polynomial of the first `D` domain basis elements). On coset `s` of the
//! domain, `Ŵ_D` is the constant `w_s`, so there `P_l` is the degree-`< 2^D`
//! polynomial with coefficients `E_l[j] + w_s·F_l[j]` (`j < R`) and `F_l[j]`
//! (`j ≥ R`). Two more lanes hold the codewords of uniform `g_0, g_1` of
//! degree `< 2^D + R` with the same encoding, `g = g_0 + u·g_1`.
//!
//! Coordinates of every `E_l`, with `t0` the number of level-0 queries:
//! `0 .. t0` query masks, `t0` and `t0 + 1` the claim masks, `t0 + 2 ..` on
//! lane 0 the pads of the masked merged sum-check (weights `λ²`).
//!
//! # Claim
//!
//! The opening proves `⟨q, B⟩ + ⟨λ², E_0[t0+2 ..]⟩ = c**` for a public data
//! basis `B` over the committed stack. With the claim mask
//! `τ = Σ_l eq(ρ_lane, l)·E_l[t0] + E_0[t0+1]` and the challenge
//! `ζ' ∈ F128 \ {0}`, the level-0 sum-check runs on `ζ'·c** + τ` over the
//! extended per-lane vectors `(F_l, E_l)` with the basis `(ζ'·B_l, B^E_l)`,
//! where `B^E_l = eq(ρ_lane, l)·e_{t0}`, plus `e_{t0+1} + ζ'·Σ_i λ²_i
//! e_{t0+2+i}` on lane 0.
//!
//! After the lane challenges `r` the claim `c¹` is on the folded pair
//! `(f¹, S¹)` with the folded basis `(b¹, b¹_E)`. The prover sends
//! `ω = ⟨g|data, b¹⟩ + ⟨g|ext, b¹_E⟩`, receives `ζ ∈ F256 \ {0}`, and sends
//! `S* = g|ext + ζ·S¹`. The claim on `f* = g|data + ζ·f¹` is
//! `⟨f*, b¹⟩ = ω + ζ·c¹ − ⟨S*, b¹_E⟩`, and `f*` is the level-1 table.
//!
//! # Queries
//!
//! An opened level-0 row at position `x` (coset `s`) is `t` data symbols,
//! `g_0(x)`, `g_1(x)` and the leaf salt. The verifier forms
//! `v_x = ζ·Σ_l eq(r, l)·row[l] + row[t] + u·row[t+1] − Σ_{j<R} S*_j·X_j(x)`
//! and enforces `⟨f*, G_x⟩ = v_x` with `G_x[j] = w_s·X_j(x)` for `j < R` and
//! `X_j(x)` above: the standard evaluation functional plus the correction
//! `(w_s + 1)·X_j(x)` on the first `R` entries. The salt word enters only the
//! leaf hash, never this algebra.
//!
//! Subtraction is addition in characteristic two; the code writes `+`.

use serde::{Deserialize, Serialize};

use super::build_eq_table256;
use crate::pcs::{
    commit::ZK_LEAF_TAIL_WORDS,
    ligerito::{F128, F256, build_eq_table, eval_sk_at_vks, next_s},
};

/// Transcript label of a Ligerito opening whose level 0 is in
/// zero-knowledge mode. Distinct from the plain label, so a transcript of
/// one mode never replays in the other.
pub(crate) const ZK_LIGERITO_LABEL: &[u8] = b"flock-ligerito-basis-f256-split-zk-l0-v1";

/// The level-0 messages of a zero-knowledge opening that the plain
/// [`super::LigeritoProof`] does not carry. They travel beside it, so the
/// encoding of every proof made outside zero-knowledge mode is unchanged.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LevelZeroZkProof {
    /// The claim mask `τ = Σ_l eq(ρ_lane, l)·E_l[t0] + E_0[t0+1]`.
    pub tau: F128,
    /// Proof-of-work nonce of the claim-mask challenge `ζ'`.
    pub claim_mask_nonce: u64,
    /// `ω = ⟨g|data, b¹⟩ + ⟨g|ext, b¹_E⟩`, sent before `ζ`.
    pub omega: F256,
    /// `S* = g|ext + ζ·S¹`: `R` words, sent after `ζ`.
    pub s_star: Vec<F256>,
}

/// The public inputs of a zero-knowledge level-0 opening beyond the claim
/// value `c**` and the data basis `B`.
#[derive(Clone, Copy, Debug)]
pub struct LevelZeroZkStatement<'a> {
    /// Extension length `R` the level-0 commitment was made with.
    pub ext_len: usize,
    /// Assisted weight scalar `V` in `V·q̂(ρ) + ⟨λ², h²⟩ = c**`, absorbed into
    /// the opening transcript before any level-0 challenge is drawn.
    pub weight: F128,
    /// The lane coordinates of the claim point (the coordinates of the
    /// lane-index bits, lowest lane bit first): `eq(ρ_lane, l)` weighs the
    /// claim mask `E_l[t0]`.
    pub rho_lane: &'a [F128],
    /// The weights `λ²` of the pads `E_0[t0 + 2 + i]` in the claim.
    pub pad_weights: &'a [F128],
}

impl LevelZeroZkStatement<'_> {
    /// Whether the extension layout fits: `t0` query masks, two claim masks
    /// and the pads inside `R ≤ 2^D` words, and one lane coordinate per lane
    /// bit.
    pub(crate) fn fits(
        &self,
        level0_queries: usize,
        log_msg_cols: usize,
        initial_k: usize,
    ) -> bool {
        let need = level0_queries
            .checked_add(2)
            .and_then(|n| n.checked_add(self.pad_weights.len()));
        log_msg_cols < usize::BITS as usize
            && need.is_some_and(|n| n <= self.ext_len)
            && self.ext_len <= 1usize << log_msg_cols
            && self.rho_lane.len() == initial_k
    }
}

/// `b¹_E`: the extension part of the level-0 basis after the lane fold with
/// challenges `lane_challenges`, as a dense vector of `ext_len` words. Its
/// only non-zero entries are `eq(r, ρ_lane)` at `t0`, `eq(r, 0)` at `t0 + 1`
/// and `eq(r, 0)·ζ'·λ²_i` at `t0 + 2 + i`.
pub(crate) fn folded_extension_basis(
    lane_challenges: &[F256],
    statement: &LevelZeroZkStatement<'_>,
    zeta_prime: F128,
    t0: usize,
) -> Vec<F256> {
    assert_eq!(lane_challenges.len(), statement.rho_lane.len());
    assert!(t0 + 2 + statement.pad_weights.len() <= statement.ext_len);
    let eq_rho = lane_challenges
        .iter()
        .zip(statement.rho_lane)
        .fold(F256::ONE, |acc, (&r, &z)| {
            acc * (F256::ONE + r + F256::from(z))
        });
    let eq_zero = lane_challenges
        .iter()
        .fold(F256::ONE, |acc, &r| acc * (F256::ONE + r));
    let mut out = vec![F256::ZERO; statement.ext_len];
    out[t0] = eq_rho;
    out[t0 + 1] = eq_zero;
    for (dst, &lambda) in out[t0 + 2..].iter_mut().zip(statement.pad_weights) {
        *dst = eq_zero * (zeta_prime * lambda);
    }
    out
}

/// The claim on `f*` after the masked fold: `ω + ζ·c¹ − ⟨S*, b¹_E⟩`.
pub(crate) fn masked_fold_claim(
    omega: F256,
    zeta: F256,
    c1: F256,
    s_star: &[F256],
    folded_ext_basis: &[F256],
) -> F256 {
    assert_eq!(s_star.len(), folded_ext_basis.len());
    s_star
        .iter()
        .zip(folded_ext_basis)
        .fold(omega + zeta * c1, |acc, (&s, &b)| acc + s * b)
}

/// The level-0 domain seen through the normalized subspace polynomials of a
/// lane length `2^D`: evaluates the first novel-basis polynomials and the
/// coset weight `w_s = Ŵ_D` at a position.
pub(crate) struct LevelZeroDomain {
    log_msg_cols: usize,
    log_block_len: usize,
    /// `s_k(v_k)` for `k = 0..=D`.
    sks_vks: Vec<F128>,
    /// `1 / s_k(v_k)` for `k = 0..=D` (zero where `s_k(v_k)` is zero).
    inv: Vec<F128>,
}

impl LevelZeroDomain {
    pub(crate) fn new(log_msg_cols: usize, log_inv_rate: usize) -> Self {
        assert!(log_inv_rate >= 1, "the extended code needs a rate below 1");
        let sks_vks = eval_sk_at_vks(log_msg_cols);
        let inv = sks_vks
            .iter()
            .map(|&v| if v.is_zero() { F128::ZERO } else { v.inv() })
            .collect();
        Self {
            log_msg_cols,
            log_block_len: log_msg_cols + log_inv_rate,
            sks_vks,
            inv,
        }
    }

    /// Number of positions of the level-0 codeword.
    pub(crate) fn block_len(&self) -> usize {
        1usize << self.log_block_len
    }

    /// `([X_0(x), …, X_{len−1}(x)], w_s)` for position `x` on coset
    /// `s = x >> D`, `len ≤ 2^D`. `X_j(x) = Π_{k ∈ bits(j)} Ŵ_k(x)`, the
    /// convention of the encoder and of the induced query basis.
    pub(crate) fn novel_prefix(&self, x: usize, len: usize) -> (Vec<F128>, F128) {
        let d = self.log_msg_cols;
        assert!(x < self.block_len() && len <= 1usize << d);
        // `w[k] = Ŵ_k(x)` for `k = 0..=D`; the last is the coset weight.
        let mut w = vec![F128::ZERO; d + 1];
        w[0] = F128::new(x as u64, 0);
        for k in 1..=d {
            w[k] = next_s(w[k - 1], self.sks_vks[k - 1]);
        }
        for (wk, &inv) in w.iter_mut().zip(&self.inv) {
            *wk *= inv;
        }
        let mut basis = vec![F128::ZERO; len];
        if len > 0 {
            basis[0] = F128::ONE;
        }
        for j in 1..len {
            let top = usize::BITS as usize - 1 - j.leading_zeros() as usize;
            basis[j] = basis[j ^ (1 << top)] * w[top];
        }
        (basis, w[d])
    }
}

/// The batched level-0 extension correction `c_j = Σ_i α_i·(w_{s_i} +
/// 1)·X_j(x_i)` for `j < ext_len`, `α_i` the `i`-th entry of the eq table of
/// `alpha`. Added to the standard induced query basis on the first `R`
/// entries it gives `Σ_i α_i·G_{x_i}`.
///
/// The prover adds it to its induced query basis; the verifier computes the
/// same vector inside [`level_zero_zk_consistency`].
pub(crate) fn extension_correction(
    domain: &LevelZeroDomain,
    queries: &[usize],
    alpha: &[F128],
    ext_len: usize,
) -> Vec<F128> {
    let weights = build_eq_table(alpha);
    assert!(queries.len() <= weights.len());
    let mut correction = vec![F128::ZERO; ext_len];
    for (&x, &weight) in queries.iter().zip(&weights) {
        let (basis, w_s) = domain.novel_prefix(x, ext_len);
        let scale = weight * (w_s + F128::ONE);
        for (dst, &b) in correction.iter_mut().zip(&basis) {
            *dst += scale * b;
        }
    }
    correction
}

/// The verifier's level-0 consistency in zero-knowledge mode, from rows
/// that already passed the salted-leaf Merkle check: the batched enforced
/// value `Σ_i α_i·v_{x_i}` and the extension correction of
/// [`extension_correction`]. `None` when a row is not `t + 3` words long or a
/// position lies outside the domain.
///
/// Only the first `t + 2` words of a row (data symbols and the two mask
/// symbols) are read; the last word, the salt, is never read here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn level_zero_zk_consistency(
    domain: &LevelZeroDomain,
    rows: &[Vec<F128>],
    queries: &[usize],
    t: usize,
    lane_challenges: &[F256],
    alpha: &[F128],
    zeta: F256,
    s_star: &[F256],
) -> Option<(F256, Vec<F128>)> {
    let lane_weights = build_eq_table256(lane_challenges);
    let row_weights = build_eq_table(alpha);
    if rows.len() != queries.len()
        || queries.len() > row_weights.len()
        || t > lane_weights.len()
        || queries.iter().any(|&x| x >= domain.block_len())
        || rows.iter().any(|row| row.len() != t + ZK_LEAF_TAIL_WORDS)
    {
        return None;
    }
    let ext_len = s_star.len();
    let mut enforced = F256::ZERO;
    let mut correction = vec![F128::ZERO; ext_len];
    for ((&x, row), &weight) in queries.iter().zip(rows).zip(&row_weights) {
        let algebraic = &row[..t + 2];
        let (data, mask) = algebraic.split_at(t);
        let folded = data
            .iter()
            .zip(&lane_weights)
            .fold(F256::ZERO, |acc, (&word, &w)| acc + w * word);
        let mask = F256::from(mask[0]) + F256::U * mask[1];
        let (basis, w_s) = domain.novel_prefix(x, ext_len);
        let s_at_x = s_star
            .iter()
            .zip(&basis)
            .fold(F256::ZERO, |acc, (&s, &b)| acc + s * b);
        enforced += (zeta * folded + mask + s_at_x) * weight;
        let scale = weight * (w_s + F128::ONE);
        for (dst, &b) in correction.iter_mut().zip(&basis) {
            *dst += scale * b;
        }
    }
    Some((enforced, correction))
}

/// A vector `c` supported on the first `c.len()` indices of a table whose
/// low `fixed.len()` variables are bound to `fixed`, evaluated on the
/// remaining `residual_log` variables: entry `y` is `Σ_{j: j >> |fixed| = y}
/// c_j·eq(fixed, j mod 2^|fixed|)`.
pub(crate) fn sparse_prefix_at_residual(
    coeffs: &[F128],
    fixed: &[F256],
    residual_log: usize,
) -> Vec<F256> {
    let n_fixed = fixed.len();
    assert!(n_fixed + residual_log < usize::BITS as usize);
    assert!(coeffs.len() <= 1usize << (n_fixed + residual_log));
    let mut out = vec![F256::ZERO; 1usize << residual_log];
    for (j, &c) in coeffs.iter().enumerate() {
        if c.is_zero() {
            continue;
        }
        let weight = fixed.iter().enumerate().fold(F256::ONE, |acc, (k, &p)| {
            acc * if (j >> k) & 1 == 1 { p } else { F256::ONE + p }
        });
        out[j >> n_fixed] += weight * c;
    }
    out
}

/// The novel-basis values `X_j(x)`, `j < len`, at level-0 position `x` of a
/// lane of `2^log_dim` words at rate `2^-log_inv_rate`: the coefficients of
/// the query masks `E_l[j]` in the codeword symbol at `x`. A test aid for
/// solving query masks (the coupling of two witnesses' proofs).
#[doc(hidden)]
pub fn level_zero_novel_prefix(
    log_dim: usize,
    log_inv_rate: usize,
    x: usize,
    len: usize,
) -> Vec<F128> {
    LevelZeroDomain::new(log_dim, log_inv_rate)
        .novel_prefix(x, len)
        .0
}
