//! Level 0 of the Ligerito opening in zero-knowledge mode, prover side, from
//! the end of the lane fold to the end of the opening: the masked fold.
//!
//! # Masked fold
//!
//! After the claim masks and the lane fold ([`super::zk_claim_masks`]) the
//! prover holds the folded pair `(f¹, S¹)` (data and extension parts of the
//! lane-folded extended lanes), its basis `(b¹, b¹_E)` and the claim `c¹ =
//! ⟨f¹, b¹⟩ + ⟨S¹, b¹_E⟩`. The mask row `g = g_0 + u·g_1` (two committed
//! lanes of uniform F128 coefficients, read as one F256 row) has a data part
//! `g|data` (`2^D` words) and an extension part `g|ext` (`R` words). Then:
//!
//! 1. the prover sends `ω = ⟨g|data, b¹⟩ + ⟨g|ext, b¹_E⟩ ∈ F256`;
//! 2. the verifier draws `ζ ∈ F256 \ {0}`;
//! 3. the prover sends `S* = g|ext + ζ·S¹` (`R` words of F256) and continues
//!    with `f* = g|data + ζ·f¹`; the claim on `f*` alone is
//!    `⟨f*, b¹⟩ = ω + ζ·c¹ − ⟨S*, b¹_E⟩`.
//!
//! `(f*, S*)` is `g` plus a vector that does not depend on `g`, so it is
//! uniform whatever the committed data are; `f¹` and `S¹` are overwritten in
//! place by `f*` and `S*` and never leave the prover.
//!
//! # Levels `≥ 1` and the level-0 queries
//!
//! `f*` is split into its base-field coordinates and committed as the
//! level-1 table exactly as the clear prover commits `f¹`; every later level,
//! the final residual and all their grinding run as in the clear opening.
//! The only other difference is at the level-0 queries: an opened row is
//! the `t` data symbols, the two mask-lane symbols and the leaf salt, under
//! the salted leaf hash, and the query functional on `f*` is the standard
//! evaluation functional plus the extension correction on the first `R`
//! entries (see [`super::zk_level_zero`]), whose value the verifier computes
//! from the rows and `S*`.
//!
//! # Transcript
//!
//! Continuing the lane fold's transcript: `ω`, the challenge `ζ`, the `R`
//! words of `S*`, the code-switch message of `f*`, the level-1 cap, the
//! level-0 query positions and their batching challenges, the level-0
//! consistency message and its batching challenge, then the clear levels.
//! This is the order the zero-knowledge verifier replays.

use std::{
    env::var_os,
    mem::take,
    sync::atomic::Ordering,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

use super::{
    La256, SumcheckProver256, base_table, induced_basis, observe_message, round_msg_fbase,
    split_coordinates,
    zk_claim_masks::{LaneFoldState, ZeroClaimMaskChallenge, prove_level_zero_claim_masks},
    zk_level_zero::{
        LevelZeroDomain, LevelZeroZkProof, extension_correction, level_zero_zk_consistency,
        masked_fold_claim,
    },
};
use crate::{
    merkle::cap_layer,
    pcs::{
        LevelZeroExtension, ZkInnerOpenInput,
        commit::{LevelZeroMasks, ProverData, ZK_LEAF_TAIL_WORDS},
        ligerito::{
            AdditiveNttF128, Challenger, F128, F256, FOLD_LOOKAHEAD_OVERRIDE, FinalProof, Hash,
            IndexedParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator,
            LigeritoProof, ParallelIterator, ParallelSliceMut, ProverConfig, RecursiveProof,
            ceil_log2, grind_and_sample_queries, ligero_commit, merkle_paths_for,
        },
    },
    scratch::ZkScratchGuard,
    zk::{WipeOnDrop, wipe_vec},
};

/// The masked-fold challenge `ζ` came out zero. The prover must restart the
/// proof with fresh randomness (probability `2^-256` per attempt); the
/// verifier rejects a zero `ζ`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroMaskedFoldChallenge;

/// A zero-knowledge level-0 opening hit a zero challenge (`ζ'` or `ζ`). Both
/// events depend on the public coins only; the caller restarts the whole
/// proof with fresh extensions, a fresh mask-row seed and fresh salts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelZeroZkRestart {
    /// `ζ' = 0`.
    ClaimMaskChallenge,
    /// `ζ = 0`.
    MaskedFoldChallenge,
}

impl From<ZeroClaimMaskChallenge> for LevelZeroZkRestart {
    fn from(_: ZeroClaimMaskChallenge) -> Self {
        Self::ClaimMaskChallenge
    }
}

impl From<ZeroMaskedFoldChallenge> for LevelZeroZkRestart {
    fn from(_: ZeroMaskedFoldChallenge) -> Self {
        Self::MaskedFoldChallenge
    }
}

/// A complete Ligerito opening whose level 0 is in zero-knowledge mode: the
/// plain proof object (whose level-0 rows are salted rows of `t + 3` words)
/// and the level-0 messages it does not carry. The verifier is
/// [`super::recursive_verifier_with_basis_succinct_zk`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LevelZeroZkOpening {
    pub ligerito: LigeritoProof,
    pub level_zero: LevelZeroZkProof,
}

/// The coefficients of the mask row: `(G_0, G_0^ext)` and `(G_1, G_1^ext)`,
/// the data and extension parts of the two mask lanes, in the coefficient
/// coordinates of the data lanes. `g = (G_0 + u·G_1, G_0^ext + u·G_1^ext)`.
/// Wiped on drop: with `f*` known, `g` would reveal the folded data.
pub(super) struct MaskRow {
    pub(super) data: [Vec<F128>; 2],
    pub(super) ext: [Vec<F128>; 2],
}

impl Drop for MaskRow {
    fn drop(&mut self) {
        if crate::wipe_once_enabled() {
            for v in self.data.iter_mut().chain(self.ext.iter_mut()) {
                crate::zk::wipe::wipe_and_release_in_place(v);
            }
        } else {
            for v in self.data.iter_mut().chain(self.ext.iter_mut()) {
                wipe_vec(v);
            }
        }
    }
}

impl MaskRow {
    pub(super) fn from_masks(masks: &LevelZeroMasks) -> Self {
        let (g0, g0_ext) = masks.mask_lane(0);
        let (g1, g1_ext) = masks.mask_lane(1);
        Self {
            data: [g0, g1],
            ext: [g0_ext, g1_ext],
        }
    }
}

/// Source of opened level-0 rows during the masked fold: either materialized
/// codeword + leaf-tail slices, or on-demand slab recomputation from `q`,
/// `ext`, and `masks`.
enum LevelZeroRowSource<'a> {
    Materialized {
        codeword: &'a [F128],
        tail: &'a dyn Fn(usize) -> [F128; ZK_LEAF_TAIL_WORDS],
    },
    Streamed {
        q: WipeOnDrop<Vec<F128>>,
        ext: &'a [F128],
        ext_len: usize,
        masks: &'a LevelZeroMasks,
    },
}

/// The committed level-0 table as the masked fold opens it: the data
/// codeword (`t` words per position), the leaf tails (`[g_0(x), g_1(x),
/// salt word]` per position) and the salted tree.
pub(super) struct LevelZeroLeaves<'a> {
    pub(super) codeword: &'a [F128],
    pub(super) t: usize,
    pub(super) tail: &'a dyn Fn(usize) -> [F128; ZK_LEAF_TAIL_WORDS],
    pub(super) tree: &'a [Hash],
}

/// What the masked fold drew, for tests: the level-0 positions and `ζ`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct MaskedFoldCoins {
    pub(super) queries_0: Vec<usize>,
    pub(super) zeta: F256,
}

/// The whole zero-knowledge level-0 opening of the merged opening's masked
/// claim: the claim masks and the lane fold, then the masked fold, the
/// level-0 queries on the salted leaves and the clear levels `≥ 1`.
///
/// `input` is what [`crate::pcs::open_batch_merged_zk`] hands to its inner
/// opening; `ext` the extensions `E_l` the level-0 commitment was made with
/// (the merged opening's pads must be `ext.round_pads()`); `prover_data` and
/// `masks` the output of the masked commit. The opening observes the cap of
/// the salted tree, which is the commitment's cap.
///
/// Returns [`LevelZeroZkRestart`] on a zero challenge: the caller must then
/// restart the proof with fresh randomness. Panics on a shape mismatch.
/// Scratch buffers given back during the opening are wiped
/// ([`ZkScratchGuard`]).
pub fn prove_level_zero_zk<Ch: Challenger>(
    config: &ProverConfig,
    input: ZkInnerOpenInput,
    ext: &LevelZeroExtension<'_>,
    prover_data: &ProverData,
    masks: &LevelZeroMasks,
    challenger: &mut Ch,
) -> Result<LevelZeroZkOpening, LevelZeroZkRestart> {
    prove_level_zero_zk_traced(config, input, ext, prover_data, masks, None, challenger)
}

/// The prover's private values of one zero-knowledge level-0 opening: the
/// claim-mask challenge, the per-lane masked statistics, the unmasked folded
/// pair `(f¹, S¹)`, the mask-line challenge and the level-0 query positions.
/// A test aid (it holds secrets in the clear and is never wiped): the
/// coupling of two witnesses' proofs solves the second proof's masks from
/// these values.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct LevelZeroZkTrace {
    pub zeta_prime: F128,
    pub masked_a: Vec<F128>,
    pub masked_c: Vec<F128>,
    pub f1: Vec<F256>,
    pub s1: Vec<F256>,
    pub zeta: F256,
    pub queries_0: Vec<usize>,
}

#[inline]
fn lig_zk_trace_enabled() -> bool {
    var_os("LIG_PROVE_TRACE").is_some() || var_os("FLOCK_LIG_TIMING").is_some()
}

/// [`prove_level_zero_zk`] that also fills `trace` with the prover's private
/// values (see [`LevelZeroZkTrace`]). A test aid; production code passes
/// `None` through [`prove_level_zero_zk`].
#[doc(hidden)]
pub fn prove_level_zero_zk_traced<Ch: Challenger>(
    config: &ProverConfig,
    input: ZkInnerOpenInput,
    ext: &LevelZeroExtension<'_>,
    prover_data: &ProverData,
    masks: &LevelZeroMasks,
    trace: Option<&mut Option<LevelZeroZkTrace>>,
    challenger: &mut Ch,
) -> Result<LevelZeroZkOpening, LevelZeroZkRestart> {
    let _wipe = ZkScratchGuard::enter();
    let perf_trace = lig_zk_trace_enabled();
    let t_total = perf_trace.then(Instant::now);
    let ZkInnerOpenInput {
        q,
        claim,
        lane_values,
        ..
    } = input;
    // The opening owns this copy of the committed stack: wipe it when it is
    // released (also on the early return at `ζ' = 0`).
    let q = WipeOnDrop::new(q);
    let tree: &[Hash] = &prover_data.merkle_tree;
    let block_len = masks.num_leaves();
    let cap = cap_layer(tree, block_len, config.level_zero_cap_depth()).to_vec();
    let state =
        prove_level_zero_claim_masks(config, &q, ext, &claim, lane_values, &cap, challenger)?;
    let timing_prefix = t_total.map(|t0| (t0, t0.elapsed()));
    if masks.is_streamed() {
        assert!(
            prover_data.codeword.is_empty(),
            "streamed masked commitment must not carry a materialized codeword"
        );
        let t = masks.num_lanes();
        let rows = LevelZeroRowSource::Streamed {
            q,
            ext: ext.words(),
            ext_len: ext.ext_len(),
            masks,
        };
        let Some(trace) = trace else {
            let (opening, _) = masked_fold_inner(
                config,
                state,
                MaskRow::from_masks(masks),
                rows,
                t,
                tree,
                timing_prefix,
                challenger,
            )?;
            return Ok(opening);
        };
        let mut record = LevelZeroZkTrace {
            zeta_prime: state.zeta_prime,
            masked_a: state.masked_a.clone(),
            masked_c: state.masked_c.clone(),
            f1: state.f1.clone(),
            s1: state.s1.clone(),
            zeta: F256::ZERO,
            queries_0: Vec::new(),
        };
        let (opening, coins) = masked_fold_inner(
            config,
            state,
            MaskRow::from_masks(masks),
            rows,
            t,
            tree,
            timing_prefix,
            challenger,
        )?;
        record.zeta = coins.zeta;
        record.queries_0 = coins.queries_0;
        *trace = Some(record);
        return Ok(opening);
    }
    let release_q = |mut q: WipeOnDrop<Vec<F128>>| {
        crate::scratch::release_f128(take(&mut *q));
    };
    // The stack is not read again; release it before the level-1 tables
    // are built.
    let Some(trace) = trace else {
        // Release `q` (via `MADV_DONTNEED` when single-shot) beside the masked fold.
        let (opening, ()) = rayon::join(
            || {
                let block_len = masks.num_leaves();
                assert!(block_len > 0 && prover_data.codeword.len().is_multiple_of(block_len));
                let t = prover_data.codeword.len() / block_len;
                let tail = |x: usize| {
                    let row = masks.tail_row(x);
                    [row[0], row[1], row[2]]
                };
                masked_fold_inner(
                    config,
                    state,
                    MaskRow::from_masks(masks),
                    LevelZeroRowSource::Materialized {
                        codeword: &prover_data.codeword,
                        tail: &tail,
                    },
                    t,
                    tree,
                    timing_prefix,
                    challenger,
                )
                .map(|(opening, _)| opening)
            },
            move || release_q(q),
        );
        return Ok(opening?);
    };
    release_q(q);
    let mut record = LevelZeroZkTrace {
        zeta_prime: state.zeta_prime,
        masked_a: state.masked_a.clone(),
        masked_c: state.masked_c.clone(),
        f1: state.f1.clone(),
        s1: state.s1.clone(),
        zeta: F256::ZERO,
        queries_0: Vec::new(),
    };
    let codeword: &[F128] = &prover_data.codeword;
    let t = codeword.len() / block_len;
    let tail = |x: usize| {
        let row = masks.tail_row(x);
        [row[0], row[1], row[2]]
    };
    let (opening, coins) = masked_fold_inner(
        config,
        state,
        MaskRow::from_masks(masks),
        LevelZeroRowSource::Materialized {
            codeword,
            tail: &tail,
        },
        t,
        tree,
        timing_prefix,
        challenger,
    )?;
    record.zeta = coins.zeta;
    record.queries_0 = coins.queries_0;
    *trace = Some(record);
    Ok(opening)
}

/// The verifier of a zero-knowledge level-0 opening of the merged opening's
/// masked claim `V·q̂(ρ) + ⟨λ², h²⟩ = c**` (the inner check of
/// [`crate::pcs::verify_batch_merged_zk`]): builds the level-0 statement
/// from the claim (`ρ`'s top `initial_k` coordinates are the lane
/// coordinates, `λ²` the pad weights, `ext_len = R`) and runs
/// [`super::recursive_verifier_with_basis_succinct_zk`] with the data basis
/// `V·eq(ρ, ·)`, against the commitment's cap and `lanes` committed lanes.
pub fn verify_level_zero_zk_opening<Ch: Challenger>(
    config: &crate::pcs::ligerito::VerifierConfig,
    opening: &LevelZeroZkOpening,
    claim: &crate::pcs::MaskedEvalClaim,
    ext_len: usize,
    expected_cap: &[Hash],
    lanes: usize,
    challenger: &mut Ch,
) -> bool {
    let k = config.initial_k;
    let log_n = claim.point.len();
    if k > log_n {
        return false;
    }
    let statement = claim.level_zero_statement(ext_len, k);
    let d_log = log_n - k;
    let mut rho_rot = claim.point[d_log..].to_vec();
    rho_rot.extend_from_slice(&claim.point[..d_log]);
    let scale = F256::from(claim.weight);
    super::recursive_verifier_with_basis_succinct_zk(
        config,
        &opening.ligerito,
        &opening.level_zero,
        &statement,
        log_n,
        claim.target,
        expected_cap,
        lanes,
        |ris, residual_log| super::eq_residual(&rho_rot, ris, residual_log, scale),
        challenger,
    )
}

/// The masked fold and the rest of the zero-knowledge level-0 opening, from
/// the state at the end of the lane fold (see the module documentation).
///
/// `codeword` is the data codeword of the masked commit (`t` words per
/// position), `tree` its salted tree, `masks` its mask lanes and salts;
/// `challenger` continues the lane fold's transcript. Returns
/// [`ZeroMaskedFoldChallenge`] if `ζ = 0`.
pub fn prove_level_zero_masked_fold<Ch: Challenger>(
    config: &ProverConfig,
    state: LaneFoldState,
    codeword: &[F128],
    tree: &[Hash],
    masks: &LevelZeroMasks,
    challenger: &mut Ch,
) -> Result<LevelZeroZkOpening, ZeroMaskedFoldChallenge> {
    let block_len = masks.num_leaves();
    assert!(block_len > 0 && codeword.len().is_multiple_of(block_len));
    let t = codeword.len() / block_len;
    let tail = |x: usize| {
        let row = masks.tail_row(x);
        [row[0], row[1], row[2]]
    };
    let leaves = LevelZeroLeaves {
        codeword,
        t,
        tail: &tail,
        tree,
    };
    masked_fold_with(
        config,
        state,
        MaskRow::from_masks(masks),
        &leaves,
        challenger,
    )
    .map(|(opening, _)| opening)
}

/// Whether the fold schedule may skip rounds through look-ahead
/// coefficients. The clear prover reads the same switches; the messages are
/// the same field elements either way.
fn alternation_enabled() -> bool {
    match FOLD_LOOKAHEAD_OVERRIDE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => var_os("FLOCK_NO_FOLD_LOOKAHEAD").is_none(),
    }
}

/// [`prove_level_zero_masked_fold`] with the mask row and the level-0
/// leaves given explicitly.
pub(super) fn masked_fold_with<Ch: Challenger>(
    config: &ProverConfig,
    state: LaneFoldState,
    mask_row: MaskRow,
    leaves: &LevelZeroLeaves<'_>,
    challenger: &mut Ch,
) -> Result<(LevelZeroZkOpening, MaskedFoldCoins), ZeroMaskedFoldChallenge> {
    let timing_prefix = lig_zk_trace_enabled().then(|| (Instant::now(), Duration::ZERO));
    masked_fold_inner(
        config,
        state,
        mask_row,
        LevelZeroRowSource::Materialized {
            codeword: leaves.codeword,
            tail: leaves.tail,
        },
        leaves.t,
        leaves.tree,
        timing_prefix,
        challenger,
    )
}

#[allow(clippy::too_many_arguments)]
fn masked_fold_inner<Ch: Challenger>(
    config: &ProverConfig,
    mut state: LaneFoldState,
    mask_row: MaskRow,
    mut rows: LevelZeroRowSource<'_>,
    t: usize,
    tree: &[Hash],
    timing_prefix: Option<(Instant, Duration)>,
    challenger: &mut Ch,
) -> Result<(LevelZeroZkOpening, MaskedFoldCoins), ZeroMaskedFoldChallenge> {
    let perf_trace = timing_prefix.is_some();
    let t_fold_start = perf_trace.then(Instant::now);
    let mut t_l1_commit = Duration::ZERO;
    let mut t_rec_commits = Duration::ZERO;
    let mut t_rec_folds = Duration::ZERO;
    let mut t_grind = Duration::ZERO;
    let mut t_opens = Duration::ZERO;
    let mut t_induce = Duration::ZERO;
    let r = config.recursive_steps;
    let initial_k = config.initial_k;
    assert!(r >= 1);
    assert_eq!(config.recursive_ks.len(), r);
    assert_eq!(config.log_inv_rates.len(), r + 1);
    assert!(config.fold_grinding_bits.iter().all(|&bits| bits == 0));
    assert!(config.recursive_ks.iter().all(|&k| k >= 2));
    assert!(
        config.ood_samples.iter().all(|&s| s == 0),
        "zero-knowledge mode takes no out-of-domain samples"
    );
    // Moved out field by field: the state wipes whatever it still holds
    // (here: the per-lane statistics) when it drops.
    let (tau, claim_mask_nonce, c1, data_basis_scale) = (
        state.tau,
        state.claim_mask_nonce,
        state.claim,
        state.data_basis_scale,
    );
    let lane_challenges = take(&mut state.lane_challenges);
    let transcript = take(&mut state.transcript);
    let data_basis_eq = take(&mut state.data_basis_eq);
    let ext_basis = take(&mut state.ext_basis);
    // `f¹` and `S¹` are secret until they are overwritten by `f*` and `S*`
    // below; on the early return at `ζ = 0` the wrappers wipe them.
    let mut f1 = WipeOnDrop::new(take(&mut state.f1));
    let mut s1 = WipeOnDrop::new(take(&mut state.s1));
    drop(state);
    let d = f1.len();
    let d_log = d.trailing_zeros() as usize;
    let r_len = s1.len();
    assert!(d.is_power_of_two() && d_log == config.initial_log_msg_cols);
    assert_eq!(lane_challenges.len(), initial_k);
    assert_eq!(transcript.len(), initial_k);
    assert_eq!(data_basis_eq.len(), d);
    assert_eq!(ext_basis.len(), r_len);
    // The mask row wipes its four vectors when it drops (after `S*` and `f*`
    // are formed, or on the early return at `ζ = 0`).
    let [g0, g1] = &mask_row.data;
    let [g0_ext, g1_ext] = &mask_row.ext;
    assert!(g0.len() == d && g1.len() == d, "mask row data part");
    assert!(
        g0_ext.len() == r_len && g1_ext.len() == r_len,
        "mask row extension part"
    );
    let log_inv_rate_0 = config.log_inv_rates[0];
    let block_len_0 = 1usize << (d_log + log_inv_rate_0);
    if let LevelZeroRowSource::Materialized { codeword, .. } = &rows {
        assert_eq!(codeword.len(), block_len_0 * t, "level-0 codeword");
    }
    assert_eq!(tree.len(), 2 * block_len_0 - 1, "level-0 tree");
    let strat = |level: usize| &config.stratified[level];
    let cap_depth = |level: usize| config.stratified[level].cap_depth();
    let claim_bits = |level: usize| config.claim_batch_grinding_bits[level] as u32;
    let consistency_bits = |level: usize| config.consistency_batch_grinding_bits[level] as u32;
    let alternation = alternation_enabled();

    let t_sub = perf_trace.then(Instant::now);
    let mut subs: Vec<(&str, f64)> = Vec::new();
    let lap = |name: &'static str, subs: &mut Vec<(&str, f64)>| {
        if let Some(t) = t_sub {
            subs.push((name, t.elapsed().as_secs_f64() * 1e3));
        }
    };
    // ---- ω = ⟨g|data, b¹⟩ + ⟨g|ext, b¹_E⟩, with `b¹ = scale·eq(ρ_low, ·)`:
    // the data part is `scale·(⟨G_0, eq⟩ + u·⟨G_1, eq⟩)`.
    let (dot0, dot1) = g0
        .par_iter()
        .zip(g1.par_iter())
        .zip(data_basis_eq.par_iter())
        .map(|((&a, &b), &e)| (a * e, b * e))
        .reduce(|| (F128::ZERO, F128::ZERO), |x, y| (x.0 + y.0, x.1 + y.1));
    let ext_part = g0_ext
        .iter()
        .zip(g1_ext)
        .zip(&ext_basis)
        .fold(F256::ZERO, |acc, ((&a, &b), &w)| acc + F256::new(a, b) * w);
    let omega = data_basis_scale * F256::new(dot0, dot1) + ext_part;
    challenger.observe_f256(omega);
    let zeta = challenger.sample_f256();
    if zeta == F256::ZERO {
        return Err(ZeroMaskedFoldChallenge);
    }

    lap("omega", &mut subs);
    // ---- S* = g|ext + ζ·S¹, in place; sent word by word.
    let mut s_star = take(&mut *s1);
    for ((dst, &a), &b) in s_star.iter_mut().zip(g0_ext).zip(g1_ext) {
        *dst = zeta * *dst + F256::new(a, b);
    }
    for &s in &s_star {
        challenger.observe_f256(s);
    }

    // ---- f* = g|data + ζ·f¹, in place, then its coordinate split (the
    // level-1 table) and the split basis `(b¹, u·b¹)`.
    let mut f_star = take(&mut *f1);
    f_star
        .par_iter_mut()
        .zip(g0.par_iter())
        .zip(g1.par_iter())
        .for_each(|((dst, &a), &b)| *dst = zeta * *dst + F256::new(a, b));
    lap("s*+f*", &mut subs);
    drop((f1, s1, mask_row));
    lap("drop f1/s1/mask row", &mut subs);
    debug_assert_eq!(
        f_star
            .par_iter()
            .zip(data_basis_eq.par_iter())
            .map(|(&f, &e)| f * e)
            .reduce(|| F256::ZERO, |a, b| a + b)
            * data_basis_scale,
        masked_fold_claim(omega, zeta, c1, &s_star, &ext_basis),
        "⟨f*, b¹⟩ = ω + ζ·c¹ − ⟨S*, b¹_E⟩"
    );
    let mut f_split: Vec<F256> = crate::alloc_zeroed_vec(2 * d);
    f_split
        .par_chunks_exact_mut(2)
        .zip(f_star.par_iter())
        .for_each(|(pair, &x)| {
            pair[0] = F256::from(x.c0);
            pair[1] = F256::from(x.c1);
        });
    lap("f split", &mut subs);
    drop(f_star);
    let mut b_split: Vec<F256> = crate::alloc_zeroed_vec(2 * d);
    b_split
        .par_chunks_exact_mut(2)
        .zip(data_basis_eq.par_iter())
        .for_each(|(pair, &e)| {
            let v = data_basis_scale * e;
            pair[0] = v;
            pair[1] = F256::U * v;
        });
    drop(data_basis_eq);
    lap("b split", &mut subs);
    let msg = round_msg_fbase(&f_split, &b_split);
    lap("round msg", &mut subs);
    if !subs.is_empty() {
        let list: Vec<String> = subs.iter().map(|(n, t)| format!("{n} {t:.1}")).collect();
        eprintln!("  [lig-prove-zk] masked fold laps (ms, cumulative): {}", list.join(" | "));
    }
    let mut transcript = transcript;
    transcript.push(msg);
    observe_message(challenger, msg);
    let mut sumcheck = SumcheckProver256::from_folded(f_split, b_split, transcript);
    let t_masked_fold = t_fold_start.map_or(Duration::ZERO, |ts| ts.elapsed());

    // ---- Level 1 commit.
    let mut current_split_dim = d_log + 1;
    let commit_split = |values: &[F256], level: usize, split_dim: usize| {
        let log_lanes = config.recursive_ks[level - 1];
        assert!(split_dim >= log_lanes);
        let log_cols = split_dim - log_lanes;
        let log_rate = config.log_inv_rates[level];
        let ntt = AdditiveNttF128::standard(log_cols + log_rate);
        ligero_commit(
            &base_table(values),
            log_cols,
            log_lanes,
            log_rate,
            &ntt,
            config.merkle_hash,
        )
    };
    let _t = perf_trace.then(Instant::now);
    let mut previous = commit_split(sumcheck.f(), 1, current_split_dim);
    let mut recursive_caps = vec![previous.cap(cap_depth(1)).to_vec()];
    challenger.observe_bytes(recursive_caps[0].as_flattened());
    if let Some(ts) = _t {
        t_l1_commit += ts.elapsed();
    }

    let mut claim_batch_grinding_nonces = Vec::new();
    let mut consistency_batch_grinding_nonces = Vec::new();
    let mut grinding_nonces = Vec::new();

    // ---- Level-0 queries on the salted leaves.
    let _t = perf_trace.then(Instant::now);
    let (nonce, queries_0) = grind_and_sample_queries(
        challenger,
        config.grinding_bits[0] as u32,
        block_len_0,
        config.queries[0],
        strat(0),
    );
    grinding_nonces.push(nonce);
    let (nonce, alpha_0) =
        challenger.grind_pow_and_sample_f128_vec(consistency_bits(0), ceil_log2(config.queries[0]));
    consistency_batch_grinding_nonces.push(nonce);
    if let Some(ts) = _t {
        t_grind += ts.elapsed();
    }
    let _t = perf_trace.then(Instant::now);
    let opened_rows_0: Vec<Vec<F128>> = match &mut rows {
        LevelZeroRowSource::Materialized { codeword, tail } => queries_0
            .iter()
            .map(|&x| {
                let mut row = Vec::with_capacity(t + ZK_LEAF_TAIL_WORDS);
                row.extend_from_slice(&codeword[x * t..(x + 1) * t]);
                row.extend_from_slice(&tail(x));
                row
            })
            .collect(),
        LevelZeroRowSource::Streamed {
            q,
            ext,
            ext_len,
            masks,
        } => {
            let out = crate::pcs::commit::recompute_masked_queried_rows(
                q,
                ext,
                *ext_len,
                masks,
                t,
                d_log,
                log_inv_rate_0,
                &queries_0,
            );
            crate::scratch::release_f128(take(&mut **q));
            out
        }
    };
    let initial_merkle_proof = merkle_paths_for(tree, block_len_0, &queries_0, strat(0));
    if let Some(ts) = _t {
        t_opens += ts.elapsed();
    }
    // The batched query functional on `f*` and its value, which is the value
    // the verifier computes from the rows: `Σ_i α_i·v_{x_i}`.
    let _t = perf_trace.then(Instant::now);
    let domain = LevelZeroDomain::new(d_log, log_inv_rate_0);
    let (enforced_0, correction) = level_zero_zk_consistency(
        &domain,
        &opened_rows_0,
        &queries_0,
        t,
        &lane_challenges,
        &alpha_0,
        zeta,
        &s_star,
    )
    .expect("the prover's own rows are well formed");
    debug_assert_eq!(
        correction,
        extension_correction(&domain, &queries_0, &alpha_0, r_len)
    );
    let mut basis_0 = induced_basis(d_log, log_inv_rate_0, &queries_0, &alpha_0);
    for (dst, &c) in basis_0.iter_mut().zip(&correction) {
        *dst += c;
    }
    let initial_proof = RecursiveProof {
        opened_rows: opened_rows_0,
        merkle_proof: initial_merkle_proof,
    };
    let msg = sumcheck.introduce_presplit_basis(basis_0, enforced_0);
    observe_message(challenger, msg);
    if let Some(ts) = _t {
        t_induce += ts.elapsed();
    }
    let _t = perf_trace.then(Instant::now);
    let (nonce, beta) = challenger.grind_pow_and_sample_f128(claim_bits(1));
    claim_batch_grinding_nonces.push(nonce);
    if let Some(ts) = _t {
        t_grind += ts.elapsed();
    }
    let _t = perf_trace.then(Instant::now);
    sumcheck.glue(beta);
    if let Some(ts) = _t {
        t_induce += ts.elapsed();
    }

    let level_zero = LevelZeroZkProof {
        tau,
        claim_mask_nonce,
        omega,
        s_star,
    };
    let coins = MaskedFoldCoins { queries_0, zeta };
    let initial_cap = cap_layer(tree, block_len_0, cap_depth(0)).to_vec();

    // ---- Levels ≥ 1: the clear prover's schedule (see
    // `recursive_prover_with_basis_impl`), alternating schedule included.
    let mut recursive_proofs = Vec::new();
    for i in 0..r {
        let _t = perf_trace.then(Instant::now);
        let k = config.recursive_ks[i];
        assert!(current_split_dim >= k);
        let mut level_challenges = Vec::with_capacity(k);
        let mut level_pending: Option<F256> = None;
        let mut level_la: Option<La256> = None;
        for j in 0..k {
            let challenge = challenger.sample_f256();
            level_challenges.push(challenge);
            let switching = j + 1 == k && i + 1 != r;
            let want_la = alternation && (j + 2 < k || i + 1 == r);
            if switching {
                match level_pending.take() {
                    Some(r0) => sumcheck.fold2_drain(r0, challenge, 1),
                    None => sumcheck.drain(challenge, 1),
                }
                let msg = sumcheck.code_switch_and_push_message();
                observe_message(challenger, msg);
            } else {
                let msg = if let Some(la) = level_la.take() {
                    let msg = la.eval(challenge);
                    sumcheck.push_skip_message(msg);
                    level_pending = Some(challenge);
                    msg
                } else if let Some(r0) = level_pending.take() {
                    let (msg, la) = sumcheck.mid_fold2(r0, challenge, 1, want_la);
                    level_la = la;
                    msg
                } else if j == 0 && want_la {
                    let (msg, la) = sumcheck.fold_after_switch_la(challenge);
                    level_la = la;
                    msg
                } else if j == 0 {
                    sumcheck.fold_after_switch(challenge)
                } else {
                    sumcheck.fold(challenge)
                };
                observe_message(challenger, msg);
            }
        }
        if let Some(r0) = level_pending.take() {
            sumcheck.drain(r0, 1);
        }
        if let Some(ts) = _t {
            t_rec_folds += ts.elapsed();
        }
        let extension_dim = current_split_dim - k;
        let level = i + 1;

        if i + 1 == r {
            let yr = split_coordinates(sumcheck.f());
            for &value in &yr {
                challenger.observe_f128(value);
            }
            let _t = perf_trace.then(Instant::now);
            let (nonce, queries) = grind_and_sample_queries(
                challenger,
                config.grinding_bits[level] as u32,
                previous.block_len,
                config.queries[level],
                strat(level),
            );
            grinding_nonces.push(nonce);
            let (nonce, _) = challenger.grind_pow_and_sample_f128_vec(
                consistency_bits(level),
                ceil_log2(config.queries[level]),
            );
            consistency_batch_grinding_nonces.push(nonce);
            let (nonce, _) = challenger.grind_pow_and_sample_f128(claim_bits(level));
            claim_batch_grinding_nonces.push(nonce);
            if let Some(ts) = _t {
                t_grind += ts.elapsed();
            }
            let _t = perf_trace.then(Instant::now);
            let opened_rows = queries.iter().map(|&q| previous.row(q).to_vec()).collect();
            let final_merkle_proof = merkle_paths_for(
                &previous.tree,
                previous.block_len,
                &queries,
                strat(level),
            );
            if let Some(ts) = _t {
                t_opens += ts.elapsed();
            }
            if let Some((t_total, t_claim_masks)) = timing_prefix {
                eprintln!(
                    "[lig-prove-zk] total = {:.2} ms",
                    t_total.elapsed().as_secs_f64() * 1e3
                );
                eprintln!(
                    "  claim_masks + lane_fold:                         {:.2} ms",
                    t_claim_masks.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  masked_fold + f*/b* split + L1 prover:           {:.2} ms",
                    t_masked_fold.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  L1 commit (NTT + merkle):                        {:.2} ms",
                    t_l1_commit.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  recursive commits (levels >= 2):                 {:.2} ms",
                    t_rec_commits.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  grinding (query PoW + claim/consistency PoW):    {:.2} ms",
                    t_grind.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  opens (rows + merkle paths):                     {:.2} ms",
                    t_opens.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  induce (consistency + basis + introduce + glue): {:.2} ms",
                    t_induce.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  recursive folds + code switches:                 {:.2} ms",
                    t_rec_folds.as_secs_f64() * 1e3
                );
            }
            let ligerito = LigeritoProof {
                initial_cap,
                initial_proof,
                recursive_caps,
                recursive_proofs,
                final_proof: FinalProof {
                    yr,
                    opened_rows,
                    merkle_proof: final_merkle_proof,
                },
                sumcheck_transcript: Vec::new(),
                sumcheck_transcript_f256: sumcheck.transcript().to_vec(),
                grinding_nonces,
                ood_values: Vec::new(),
                fold_grinding_nonces: Vec::new(),
                claim_batch_grinding_nonces,
                consistency_batch_grinding_nonces,
            };
            return Ok((
                LevelZeroZkOpening {
                    ligerito,
                    level_zero,
                },
                coins,
            ));
        }

        current_split_dim = extension_dim + 1;
        let next_level = i + 2;
        let _t = perf_trace.then(Instant::now);
        let next = commit_split(sumcheck.f(), next_level, current_split_dim);
        let cap = next.cap(cap_depth(next_level)).to_vec();
        challenger.observe_bytes(cap.as_flattened());
        recursive_caps.push(cap);
        if let Some(ts) = _t {
            t_rec_commits += ts.elapsed();
        }
        let _t = perf_trace.then(Instant::now);
        let (nonce, queries) = grind_and_sample_queries(
            challenger,
            config.grinding_bits[level] as u32,
            previous.block_len,
            config.queries[level],
            strat(level),
        );
        grinding_nonces.push(nonce);
        let (nonce, alpha) = challenger.grind_pow_and_sample_f128_vec(
            consistency_bits(level),
            ceil_log2(config.queries[level]),
        );
        consistency_batch_grinding_nonces.push(nonce);
        if let Some(ts) = _t {
            t_grind += ts.elapsed();
        }
        let _t = perf_trace.then(Instant::now);
        let opened_rows: Vec<Vec<F128>> =
            queries.iter().map(|&q| previous.row(q).to_vec()).collect();
        let rec_merkle_proof = merkle_paths_for(
            &previous.tree,
            previous.block_len,
            &queries,
            strat(level),
        );
        if let Some(ts) = _t {
            t_opens += ts.elapsed();
        }
        let _t = perf_trace.then(Instant::now);
        let basis = induced_basis(extension_dim, config.log_inv_rates[level], &queries, &alpha);
        let enforced = super::induce_enforced_sum(&opened_rows, &level_challenges, &alpha);
        recursive_proofs.push(RecursiveProof {
            opened_rows,
            merkle_proof: rec_merkle_proof,
        });
        let msg = sumcheck.introduce_presplit_basis(basis, enforced);
        observe_message(challenger, msg);
        if let Some(ts) = _t {
            t_induce += ts.elapsed();
        }
        let _t = perf_trace.then(Instant::now);
        let (nonce, beta) = challenger.grind_pow_and_sample_f128(claim_bits(next_level));
        claim_batch_grinding_nonces.push(nonce);
        if let Some(ts) = _t {
            t_grind += ts.elapsed();
        }
        let _t = perf_trace.then(Instant::now);
        sumcheck.glue(beta);
        if let Some(ts) = _t {
            t_induce += ts.elapsed();
        }
        previous = next;
    }
    unreachable!("the last level returns")
}
