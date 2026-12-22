//! Level 0 of the Ligerito opening in zero-knowledge mode, prover side, from
//! the start of the opening to the end of the lane fold: the claim masks.
//!
//! # Statement
//!
//! The merged opening ends in the claim `V·q̂(ρ) + ⟨λ², h²⟩ = c**`
//! ([`MaskedEvalClaim`]), where `h²` are the round pads, coordinates
//! `t0 + 2 ..` of lane 0's extension `E_0`. Lane `l` of the committed stack
//! (`l < t`) carries data `F_l` (`2^D` words) and an extension `E_l` (`R`
//! words), see [`super::zk_level_zero`].
//!
//! # Claim masks
//!
//! With the lane coordinates `ρ_lane` (the top `initial_k` coordinates of
//! `ρ`), the in-lane coordinates `ρ_low`, and `G_l = F̂_l(ρ_low)`:
//!
//! 1. the prover sends `τ = Σ_l eq(ρ_lane, l)·E_l[t0] + E_0[t0+1]`;
//! 2. the verifier draws `ζ' ∈ F128 \ {0}` (one proof-of-work bit);
//! 3. the level-0 claim is `ζ'·c** + τ`, on the extended lane vectors
//!    `(F_l, E_l)` with the basis `(ζ'·V·eq(ρ, ·), B^E_l)`,
//!    `B^E_l = eq(ρ_lane, l)·e_{t0}`, plus `e_{t0+1} + ζ'·Σ_i λ²_i e_{t0+2+i}`
//!    on lane 0.
//!
//! Restricted to lane `l`, that basis is `eq(ρ_lane, l)` times the fixed
//! vector `(ζ'·V·eq(ρ_low, ·), e_{t0})`, plus `[l = 0]` times the fixed
//! vector `(0, e_{t0+1} + ζ'·λ²)`. The lane-fold round messages are
//! therefore a public function of the two per-lane statistics
//!
//! `A_l = ζ'·V·G_l + E_l[t0]`,  `C_l = E_l[t0+1] + ζ'·⟨λ², E_l[t0+2 ..]⟩`,
//!
//! the inner products of `(F_l, E_l)` with the two fixed vectors. Each is an
//! F128 value plus its own uniform F128 mask, added after the multiplication
//! by `ζ'`; the F256 fold challenges multiply only the masked values. Lanes
//! `l ≥ t` are not committed, their data is zero, and both statistics are
//! zero.
//!
//! The run stops after the last lane challenge and hands the folded pair
//! `(f¹, S¹)`, its basis `(b¹, b¹_E)` and the claim `c¹` to the masked fold
//! ([`LaneFoldState`]).
//!
//! # Transcript
//!
//! `ZK_LIGERITO_LABEL`, `c**`, the level-0 cap, `τ`, the proof-of-work grind
//! of `ζ'`, then the lane-fold message of round 0 and, for each lane bit, the
//! challenge `r_j` followed by the next message (none after the last one).
//! This is the order the zero-knowledge verifier replays.

use rayon::prelude::{
    IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator, ParallelSliceMut,
};

use super::{
    StatTerm, block_statistics, build_eq_table256, fold_block_pairs, observe_message,
    stats_round_msg, zk_level_zero::ZK_LIGERITO_LABEL,
};
use crate::{
    pcs::{
        LevelZeroExtension, MaskedEvalClaim,
        ligerito::{
            Challenger, F128, F256, Hash, ProverConfig, SumcheckMessage256,
            ZK_CLAIM_MASK_GRINDING_BITS,
        },
        ring_switch::build_eq_scaled_parallel,
    },
    zk::{WipeOnDrop, wipe_vec},
};

/// The claim-mask challenge `ζ'` came out zero. The prover must restart the
/// proof with fresh randomness (probability `2^-128` per attempt); the
/// verifier rejects a zero `ζ'`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroClaimMaskChallenge;

/// The prover's state at the end of the lane fold of a zero-knowledge
/// level-0 opening.
///
/// `tau`, `claim_mask_nonce` and `transcript` have been sent; `zeta_prime`
/// and `lane_challenges` are the verifier's challenges. Every other field is
/// private to the prover: the masked fold must hide `f1` and `s1` before
/// anything derived from them is sent.
#[derive(Clone, Debug)]
pub struct LaneFoldState {
    /// `τ = Σ_l eq(ρ_lane, l)·E_l[t0] + E_0[t0+1]`.
    pub tau: F128,
    /// Proof-of-work nonce of `ζ'`.
    pub claim_mask_nonce: u64,
    /// `ζ' ∈ F128 \ {0}`.
    pub zeta_prime: F128,
    /// The lane challenges `r`, lowest lane bit first.
    pub lane_challenges: Vec<F256>,
    /// The `initial_k` lane-fold messages, in transcript order.
    pub transcript: Vec<SumcheckMessage256>,
    /// The per-lane statistics `A_l` (one per lane block, zero for `l ≥ t`).
    pub masked_a: Vec<F128>,
    /// The per-lane statistics `C_l` (one per lane block, zero for `l ≥ t`).
    pub masked_c: Vec<F128>,
    /// `c¹ = ⟨f¹, b¹⟩ + ⟨S¹, b¹_E⟩`.
    pub claim: F256,
    /// `f¹ = Σ_l eq(r, l)·F_l` (`2^D` words).
    pub f1: Vec<F256>,
    /// `S¹ = Σ_l eq(r, l)·E_l` (`R` words).
    pub s1: Vec<F256>,
    /// `b¹ = data_basis_scale·eq(ρ_low, ·)`, with
    /// `data_basis_scale = ζ'·V·eq(ρ_lane, r)`.
    pub data_basis_scale: F256,
    /// `eq(ρ_low, ·)` (`2^D` words, lowest coordinate first).
    pub data_basis_eq: Vec<F128>,
    /// `b¹_E` (`R` words): `eq(ρ_lane, r)` at `t0`, `eq(0, r)` at `t0 + 1`,
    /// `eq(0, r)·ζ'·λ²_i` at `t0 + 2 + i`, zero elsewhere.
    pub ext_basis: Vec<F256>,
}

/// `f¹` and `S¹` are the unmasked folded data; they and the per-lane
/// statistics are wiped when the state drops. The masked fold moves `f¹` and
/// `S¹` out and overwrites them in place by `f*` and `S*`.
impl Drop for LaneFoldState {
    fn drop(&mut self) {
        if crate::wipe_once_enabled() {
            crate::zk::wipe::wipe_and_release_in_place(&mut self.f1);
            crate::zk::wipe::wipe_and_release_in_place(&mut self.s1);
            crate::zk::wipe::wipe_and_release_in_place(&mut self.masked_a);
            crate::zk::wipe::wipe_and_release_in_place(&mut self.masked_c);
        } else {
            wipe_vec(&mut self.f1);
            wipe_vec(&mut self.s1);
            wipe_vec(&mut self.masked_a);
            wipe_vec(&mut self.masked_c);
        }
    }
}

impl LaneFoldState {
    /// `b¹`, materialized.
    pub fn data_basis(&self) -> Vec<F256> {
        let scale = self.data_basis_scale;
        self.data_basis_eq.par_iter().map(|&e| scale * e).collect()
    }
}

/// `scale·value + mask`, with all three in F128: the mask is added after the
/// multiplication by the challenge and lives in the field of the value it
/// masks, so the masked value is uniform in F128 whatever `scale·value` is.
#[inline]
fn masked(scale: F128, value: F128, mask: F128) -> F128 {
    scale * value + mask
}

/// The zero-knowledge level-0 opening, from its first absorb to the end of
/// the lane fold (see the module documentation).
///
/// - `q`: the committed lane-major stack (`2^log_n` words, lanes `≥ t`
///   zero), `log_n = |claim.point|`.
/// - `ext`: the extensions `E_l` of the `t` committed lanes, whose layout
///   must have `t0 = config.queries[0]` and one round-pad coordinate per
///   entry of `λ²`.
/// - `claim`: the merged opening's masked claim `(ρ, V, λ², c**)`.
/// - `lane_values`: `G_l = F̂_l(ρ_low)` for every lane block when the merged
///   sum-check already holds them; `None` computes them from `q`.
/// - `initial_cap`: the cap of the salted level-0 tree.
///
/// Panics on a shape mismatch or a configuration with out-of-domain
/// samples. Returns [`ZeroClaimMaskChallenge`] if `ζ' = 0`.
pub fn prove_level_zero_claim_masks<Ch: Challenger>(
    config: &ProverConfig,
    q: &[F128],
    ext: &LevelZeroExtension<'_>,
    claim: &MaskedEvalClaim,
    lane_values: Option<Vec<F128>>,
    initial_cap: &[Hash],
    challenger: &mut Ch,
) -> Result<LaneFoldState, ZeroClaimMaskChallenge> {
    let log_n = claim.point.len();
    let initial_k = config.initial_k;
    assert!(initial_k >= 1 && initial_k <= log_n, "lane bits");
    let n_within = log_n - initial_k;
    let d = 1usize << n_within;
    let n_lanes = 1usize << initial_k;
    let t = ext.num_lanes();
    assert!(
        q.len() == (1usize << log_n) || q.len() == t * d,
        "stack length {} must be 2^log_n ({}) or t·d ({})",
        q.len(),
        1usize << log_n,
        t * d
    );
    let r_len = ext.ext_len();
    let layout = ext.layout();
    let t0 = layout.level0_queries;
    assert!(t <= n_lanes, "{t} extensions for {n_lanes} lane blocks");
    assert_eq!(
        config.queries[0], t0,
        "layout and configuration disagree on t0"
    );
    assert_eq!(
        claim.pad_coeffs.len(),
        layout.merged_round_pads().len(),
        "one pad weight per merged round pad"
    );
    assert!(r_len <= d, "extension longer than a lane");
    assert!(
        config.ood_samples.iter().all(|&s| s == 0),
        "zero-knowledge mode takes no out-of-domain samples"
    );
    assert_eq!(
        initial_cap.len(),
        1usize << config.level_zero_cap_depth(),
        "level-0 cap size disagrees with the configuration"
    );
    debug_assert!(
        q[t * d..].iter().all(|w| w.is_zero()),
        "lanes beyond the committed ones must be zero"
    );

    challenger.observe_label(ZK_LIGERITO_LABEL);
    challenger.observe_f128(claim.target);
    challenger.observe_f128(claim.weight);
    challenger.observe_bytes(initial_cap.as_flattened());

    // The lane statistics of the data: `G_l = Σ_h F_l[h]·eq(ρ_low, h)`.
    let within = build_eq_scaled_parallel(&claim.point[..n_within], F128::ONE);
    // Witness-dependent until masked: wiped when it drops.
    let g = WipeOnDrop::new(match lane_values {
        Some(g) => {
            assert_eq!(g.len(), n_lanes, "lane values: one per lane block");
            g
        }
        None => {
            let mut g_vec = block_statistics(&q[..t * d], &[&within], d).remove(0);
            g_vec.resize(n_lanes, F128::ZERO);
            g_vec
        }
    });
    debug_assert!(g[t..].iter().all(|v| v.is_zero()));

    // ---- Claim mask `τ`, then `ζ'`.
    let eq_lane = build_eq_scaled_parallel(&claim.point[n_within..], F128::ONE);
    let mask_a = |l: usize| ext.lane(l)[layout.claim_mask_a()];
    let mask_c = |l: usize| ext.lane(l)[layout.claim_mask_c()];
    let tau = (0..t).fold(mask_c(0), |acc, l| acc + eq_lane[l] * mask_a(l));
    challenger.observe_f128(tau);
    let (claim_mask_nonce, zeta_prime) =
        challenger.grind_pow_and_sample_f128(ZK_CLAIM_MASK_GRINDING_BITS as u32);
    if zeta_prime.is_zero() {
        return Err(ZeroClaimMaskChallenge);
    }

    // ---- The masked per-lane statistics.
    let pads = layout.merged_round_pads();
    let zv = zeta_prime * claim.weight;
    let mut masked_a = vec![F128::ZERO; n_lanes];
    let mut masked_c = vec![F128::ZERO; n_lanes];
    for l in 0..t {
        let e = ext.lane(l);
        masked_a[l] = masked(zv, g[l], mask_a(l));
        let pad_part = claim
            .pad_coeffs
            .iter()
            .zip(&e[pads.clone()])
            .fold(F128::ZERO, |acc, (&w, &h)| acc + w * h);
        masked_c[l] = masked(zeta_prime, pad_part, mask_c(l));
    }

    // Term A: weight `eq(ρ_lane, l)`, statistic `A_l`. Term C: weight
    // `[l = 0] = eq(0, l)`, statistic `C_l`. Only `scale`, `blk` and `g` of
    // a term enter the round messages and folds.
    let mut lane_zero = vec![F256::ZERO; n_lanes];
    lane_zero[0] = F256::ONE;
    let mut terms = [
        StatTerm {
            scale: F256::ONE,
            within: Vec::new(),
            blk: eq_lane.iter().map(|&e| F256::from(e)).collect(),
            g: masked_a.iter().map(|&a| F256::from(a)).collect(),
        },
        StatTerm {
            scale: F256::ONE,
            within: Vec::new(),
            blk: lane_zero,
            g: masked_c.iter().map(|&c| F256::from(c)).collect(),
        },
    ];

    // ---- The lane fold.
    let first = stats_round_msg(&terms);
    debug_assert!(
        first.u_0.c1.is_zero() && first.u_2.c1.is_zero(),
        "round 0 combines F128 statistics with F128 weights"
    );
    let mut transcript = vec![first];
    observe_message(challenger, first);
    let mut lane_challenges = Vec::with_capacity(initial_k);
    for j in 0..initial_k {
        let r = challenger.sample_f256();
        lane_challenges.push(r);
        for term in &mut terms {
            fold_block_pairs(&mut term.blk, r);
            fold_block_pairs(&mut term.g, r);
        }
        if j + 1 < initial_k {
            let msg = stats_round_msg(&terms);
            transcript.push(msg);
            observe_message(challenger, msg);
        }
    }
    let [term_a, term_c] = &terms;
    let (eq_rho_r, eq_zero_r) = (term_a.blk[0], term_c.blk[0]);
    let c1 = eq_rho_r * term_a.g[0] + eq_zero_r * term_c.g[0];

    // ---- The folded pair and its basis.
    let w = build_eq_table256(&lane_challenges);
    let f1 = fold_lanes(q, &w[..t], d);
    let mut s1 = vec![F256::ZERO; r_len];
    for (l, &wl) in w[..t].iter().enumerate() {
        for (dst, &e) in s1.iter_mut().zip(ext.lane(l)) {
            *dst += wl * e;
        }
    }
    let mut ext_basis = vec![F256::ZERO; r_len];
    ext_basis[layout.claim_mask_a()] = eq_rho_r;
    ext_basis[layout.claim_mask_c()] = eq_zero_r;
    for (dst, &lambda) in ext_basis[pads].iter_mut().zip(&claim.pad_coeffs) {
        *dst = eq_zero_r * (zeta_prime * lambda);
    }
    let state = LaneFoldState {
        tau,
        claim_mask_nonce,
        zeta_prime,
        lane_challenges,
        transcript,
        masked_a,
        masked_c,
        claim: c1,
        f1,
        s1,
        data_basis_scale: eq_rho_r * zv,
        data_basis_eq: within,
        ext_basis,
    };
    debug_assert_eq!(
        state
            .f1
            .par_iter()
            .zip(state.data_basis_eq.par_iter())
            .map(|(&f, &e)| f * e)
            .reduce(|| F256::ZERO, |a, b| a + b)
            * state.data_basis_scale
            + state
                .s1
                .iter()
                .zip(&state.ext_basis)
                .fold(F256::ZERO, |acc, (&s, &b)| acc + s * b),
        c1,
        "c¹ = ⟨f¹, b¹⟩ + ⟨S¹, b¹_E⟩"
    );
    Ok(state)
}

/// `Σ_{l < |w|} w[l]·q[l·d .. (l+1)·d)`, unsplit.
fn fold_lanes(q: &[F128], w: &[F256], d: usize) -> Vec<F256> {
    const CH: usize = 1 << 11;
    let mut out: Vec<F256> = crate::alloc_zeroed_vec(d);
    out.par_chunks_mut(CH).enumerate().for_each(|(c, oc)| {
        let h0 = c * CH;
        for (l, &wl) in w.iter().enumerate() {
            let src = &q[l * d + h0..l * d + h0 + oc.len()];
            for (dst, &x) in oc.iter_mut().zip(src) {
                *dst += wl * x;
            }
        }
    });
    out
}
