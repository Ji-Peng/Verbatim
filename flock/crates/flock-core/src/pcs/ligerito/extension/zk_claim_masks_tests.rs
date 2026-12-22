//! Tests of the claim masks of the zero-knowledge level-0 prover.
//!
//! The production lane fold is checked against the test-only reference
//! prover of the level-0 verifier tests (bit-identical messages and, after
//! the reference continuation, a bit-identical whole opening), against the
//! clear statistics ladder (zero masks), through the zero-knowledge merged
//! opening and its verifier (honest round trip, one-bit tampering), and for
//! pad independence and coupling.

use super::{
    RoundQuad256, eq_residual, init_phase_statistics, recursive_verifier_with_basis_succinct_zk,
    zk_claim_masks::{LaneFoldState, ZeroClaimMaskChallenge, prove_level_zero_claim_masks},
    zk_level_zero::{LevelZeroZkStatement, folded_extension_basis},
    zk_level_zero_tests::{
        DOMAIN, Fault, Instance, LaneFoldEnd, SEED, Shape, ZkOpening, dot, finish_reference, prove,
        secure_zk_m22, small_shape, verify,
    },
};
use crate::{
    challenger::{Challenger, FsChallenger, RandomChallenger},
    field::{F128, F256},
    lincheck::build_eq_table,
    merkle::Hash,
    pcs::{
        DirectEqInd, LOG_PACKING, LevelZeroExtLayout, LevelZeroExtension, MaskedEvalClaim,
        OpeningGrinding, PackedDirectClaim, PackedDirectClaimRef, PaddingSpec, PcsOpenError,
        PcsParams, ProverData, SparseWordClaim, ZkInnerOpenInput,
        commit::{LevelZeroMasks, commit_lane_major_masked},
        ligerito::{
            LigeritoProfile, LigeritoSecurityConfig, ProverConfig, VerifierConfig, VirtualEqBasis,
            embedded_initial_k, embedded_security_config, prover_config_for, verifier_config_for,
        },
        open_batch_merged_zk, verify_batch_merged_zk,
    },
    test_rng::Rng,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Fold `v` over its lowest `rho.len()` index bits, lowest first.
pub(super) fn fold_low(v: &[F128], rho: &[F128]) -> Vec<F128> {
    let mut v = v.to_vec();
    for &r in rho {
        v = (0..v.len() / 2)
            .map(|x| v[2 * x] + r * (v[2 * x + 1] + v[2 * x]))
            .collect();
    }
    v
}

pub(super) fn dot128(a: &[F128], b: &[F128]) -> F128 {
    a.iter()
        .zip(b)
        .fold(F128::ZERO, |acc, (&x, &y)| acc + x * y)
}

pub(super) fn layout_of(shape: &Shape) -> LevelZeroExtLayout {
    LevelZeroExtLayout::new(shape.t0(), shape.n_pads / 2)
}

pub(super) fn claim_of(inst: &Instance) -> MaskedEvalClaim {
    MaskedEvalClaim {
        point: inst.rho.clone(),
        weight: inst.v,
        pad_coeffs: inst.pad_weights.clone(),
        target: inst.target,
    }
}

/// `c**` of an instance recomputed from its stack, `V`, `λ²` and lane 0's
/// pads.
pub(super) fn target_of(
    shape: &Shape,
    q: &[F128],
    ext: &[F128],
    rho: &[F128],
    v: F128,
    lambda: &[F128],
) -> F128 {
    let pads = &ext[layout_of(shape).merged_round_pads()];
    v * fold_low(q, rho)[0] + dot128(lambda, pads)
}

pub(super) fn to_end(state: &LaneFoldState) -> LaneFoldEnd {
    LaneFoldEnd {
        tau: state.tau,
        claim_mask_nonce: state.claim_mask_nonce,
        lane_challenges: state.lane_challenges.clone(),
        transcript: state.transcript.clone(),
        f1: state.f1.clone(),
        s1: state.s1.clone(),
        b1: state.data_basis(),
        b1_ext: state.ext_basis.clone(),
        c1: state.claim,
    }
}

/// The verifier's replay of the lane fold: the running claim from
/// `ζ'·c** + τ` through the sent messages and the lane challenges.
fn replay_lane_fold(state: &LaneFoldState, c_star: F128) -> F256 {
    let mut claim = F256::from(state.zeta_prime * c_star + state.tau);
    let mut quad = RoundQuad256::from_msg(state.transcript[0], claim);
    let k = state.lane_challenges.len();
    assert_eq!(state.transcript.len(), k);
    for (j, &r) in state.lane_challenges.iter().enumerate() {
        claim = quad.eval(r);
        if j + 1 < k {
            quad = RoundQuad256::from_msg(state.transcript[j + 1], claim);
        }
    }
    claim
}

/// Every identity of the state, against dense recomputations from the
/// definitions: the masked statistics and `τ`, the sum-check replay ending
/// in `c¹`, the folded pair, both folded bases and `c¹ = ⟨f¹, b¹⟩ + ⟨S¹,
/// b¹_E⟩`.
pub(super) fn check_state(
    state: &LaneFoldState,
    q: &[F128],
    ext: &LevelZeroExtension<'_>,
    claim: &MaskedEvalClaim,
) {
    let k = state.lane_challenges.len();
    let log_n = claim.point.len();
    let d_log = log_n - k;
    let d = 1usize << d_log;
    let (t, layout) = (ext.num_lanes(), ext.layout());
    let (t0, zp) = (layout.level0_queries, state.zeta_prime);
    let g = fold_low(q, &claim.point[..d_log]);
    let eq_lane = build_eq_table(&claim.point[d_log..]);
    let tau = (0..t).fold(ext.lane(0)[t0 + 1], |acc, l| {
        acc + eq_lane[l] * ext.lane(l)[t0]
    });
    assert_eq!(state.tau, tau, "τ");
    for l in 0..1usize << k {
        let (a, c) = if l < t {
            let e = ext.lane(l);
            (
                zp * claim.weight * g[l] + e[t0],
                e[t0 + 1] + zp * dot128(&claim.pad_coeffs, &e[layout.merged_round_pads()]),
            )
        } else {
            (F128::ZERO, F128::ZERO)
        };
        assert_eq!(state.masked_a[l], a, "A_{l}");
        assert_eq!(state.masked_c[l], c, "C_{l}");
    }
    assert_eq!(replay_lane_fold(state, claim.target), state.claim, "replay");
    let w: Vec<F256> = {
        let mut w = vec![F256::ONE];
        for &r in &state.lane_challenges {
            w = w
                .iter()
                .map(|&x| x * (F256::ONE + r))
                .chain(w.iter().map(|&x| x * r))
                .collect();
        }
        w
    };
    let f1: Vec<F256> = (0..d)
        .map(|h| (0..t).fold(F256::ZERO, |acc, l| acc + w[l] * q[l * d + h]))
        .collect();
    let s1: Vec<F256> = (0..ext.ext_len())
        .map(|j| (0..t).fold(F256::ZERO, |acc, l| acc + w[l] * ext.lane(l)[j]))
        .collect();
    assert_eq!(state.f1, f1, "f¹");
    assert_eq!(state.s1, s1, "S¹");
    let eq_rho = build_eq_table(&claim.point);
    let b1: Vec<F256> = (0..d)
        .map(|h| {
            (0..1usize << k).fold(F256::ZERO, |acc, l| {
                acc + w[l] * (zp * claim.weight * eq_rho[l * d + h])
            })
        })
        .collect();
    assert_eq!(state.data_basis(), b1, "b¹");
    let statement = claim.level_zero_statement(ext.ext_len(), k);
    assert_eq!(
        state.ext_basis,
        folded_extension_basis(&state.lane_challenges, &statement, zp, t0),
        "b¹_E"
    );
    let ext_part = s1
        .iter()
        .zip(&state.ext_basis)
        .fold(F256::ZERO, |acc, (&s, &b)| acc + s * b);
    assert_eq!(dot(&f1, &b1) + ext_part, state.claim, "c¹");
}

pub(super) fn tails_of(masks: &LevelZeroMasks, block_len: usize) -> Vec<F128> {
    (0..block_len)
        .flat_map(|x| masks.tail_row(x).to_vec())
        .collect()
}

/// Flip bit `bit` of a field element.
pub(super) fn flip(x: F128, bit: usize) -> F128 {
    let mut y = x;
    if bit < 64 {
        y.lo ^= 1 << bit;
    } else {
        y.hi ^= 1 << (bit - 64);
    }
    y
}

// ---------------------------------------------------------------------------
// Against the reference prover
// ---------------------------------------------------------------------------

/// The production claim masks and lane fold send exactly the reference
/// prover's `τ`, nonce and lane messages, draw the same challenges, and
/// reach a state from which the reference continuation produces the
/// reference opening bit for bit, which the verifier accepts. The lane
/// statistics from the caller and from the stack give the same state.
#[test]
fn production_lane_fold_matches_the_reference_prover() {
    for (name, shape, seed) in [
        ("small", small_shape(), 0x5401u64),
        ("secure_zk m22, 3 of 4 lanes", secure_zk_m22(), 0x5402),
    ] {
        let inst = Instance::new(&shape, &mut Rng::new(seed));
        let reference = prove(&shape, &inst, Fault::None);
        let ext = LevelZeroExtension::new(&inst.ext, shape.ext_len, layout_of(&shape));
        let claim = claim_of(&inst);
        let k = shape.initial_k();
        let lane_values = fold_low(&inst.q, &inst.rho[..shape.log_dim()]);

        let mut ch = FsChallenger::new(DOMAIN);
        let state = prove_level_zero_claim_masks(
            &shape.pcfg,
            &inst.q,
            &ext,
            &claim,
            None,
            &reference.cap,
            &mut ch,
        )
        .expect("non-zero ζ'");
        assert_eq!(state.tau, reference.zk.tau, "{name}: τ");
        assert_eq!(state.claim_mask_nonce, reference.zk.claim_mask_nonce);
        assert_eq!(
            state.transcript[..],
            reference.proof.sumcheck_transcript_f256[..k],
            "{name}: lane messages"
        );
        assert_eq!(state.lane_challenges, reference.lane_challenges);
        check_state(&state, &inst.q, &ext, &claim);

        let mut ch_seeded = FsChallenger::new(DOMAIN);
        let seeded = prove_level_zero_claim_masks(
            &shape.pcfg,
            &inst.q,
            &ext,
            &claim,
            Some(lane_values),
            &reference.cap,
            &mut ch_seeded,
        )
        .expect("non-zero ζ'");
        assert_eq!(seeded.transcript, state.transcript);
        assert_eq!(seeded.claim, state.claim);
        assert_eq!(seeded.f1, state.f1);

        let (_, pd, masks) = commit_lane_major_masked(
            &inst.q,
            &inst.ext,
            shape.ext_len,
            &crate::zk::ZkRandomness::from_seed(SEED),
            &shape.params,
        );
        let block_len = pd.codeword.len() / shape.t();
        let finished = finish_reference(
            &shape.pcfg,
            shape.t(),
            shape.ext_len,
            &pd.codeword,
            &tails_of(&masks, block_len),
            &pd.merkle_tree,
            reference.cap.clone(),
            &masks,
            Fault::None,
            to_end(&state),
            &mut ch,
        );
        assert_eq!(finished.proof, reference.proof, "{name}: whole opening");
        assert_eq!(finished.zk, reference.zk);
        assert!(verify(&shape, &inst, &finished), "{name}: rejected");
    }
}

// ---------------------------------------------------------------------------
// Zero masks, pad independence, coupling
// ---------------------------------------------------------------------------

/// With zero claim masks and zero pads, `τ = 0`, `A_l = ζ'·V·F̂_l(ρ_low)`,
/// `C_l = 0`, and the lane messages and challenges are those of the clear
/// statistics ladder for the basis `ζ'·V·eq(ρ, ·)` under the same coins.
/// With non-zero pads and zero masks, `C_l` is the clear pad part
/// `ζ'·⟨λ², E_l[pads]⟩`.
#[test]
fn zero_masks_reproduce_the_clear_values() {
    let shape = secure_zk_m22();
    let mut inst = Instance::new(&shape, &mut Rng::new(0x5411));
    let layout = layout_of(&shape);
    let (t, r_len, t0) = (shape.t(), shape.ext_len, shape.t0());
    for l in 0..t {
        let e = &mut inst.ext[l * r_len..(l + 1) * r_len];
        e[t0] = F128::ZERO;
        e[t0 + 1] = F128::ZERO;
        e[layout.merged_round_pads()].fill(F128::ZERO);
    }
    inst.target = target_of(
        &shape,
        &inst.q,
        &inst.ext,
        &inst.rho,
        inst.v,
        &inst.pad_weights,
    );
    let ext = LevelZeroExtension::new(&inst.ext, r_len, layout);
    let claim = claim_of(&inst);
    let k = shape.initial_k();
    let cap = vec![Hash::default(); 1usize << shape.pcfg.level_zero_cap_depth()];
    let state = prove_level_zero_claim_masks(
        &shape.pcfg,
        &inst.q,
        &ext,
        &claim,
        None,
        &cap,
        &mut RandomChallenger::new(0x77),
    )
    .expect("non-zero ζ'");
    check_state(&state, &inst.q, &ext, &claim);
    let zp = state.zeta_prime;
    let g = fold_low(&inst.q, &inst.rho[..shape.log_dim()]);
    assert_eq!(state.tau, F128::ZERO);
    for l in 0..1usize << k {
        assert_eq!(state.masked_a[l], zp * inst.v * g[l]);
        assert_eq!(state.masked_c[l], F128::ZERO);
    }

    // The clear ladder on the same coins: `RandomChallenger` ignores what it
    // observes, so replaying the `ζ'` draw puts it in the same state.
    let mut ch = RandomChallenger::new(0x77);
    let (_, zp_again) = ch.grind_pow_and_sample_f128(1);
    assert_eq!(zp_again, zp);
    let mut target = zp * inst.target;
    let (sumcheck, lane_challenges) = init_phase_statistics(
        &inst.q,
        VirtualEqBasis::new(inst.rho.clone(), zp * inst.v),
        Some(g),
        &mut target,
        0,
        0,
        1usize << shape.log_dim(),
        k,
        &mut Vec::new(),
        &mut Vec::new(),
        &mut ch,
        false,
    );
    assert_eq!(lane_challenges, state.lane_challenges);
    assert_eq!(sumcheck.transcript()[..k], state.transcript[..]);

    // Pads back, masks still zero: `C_l` is the clear pad part.
    let mut rng = Rng::new(0x5412);
    for l in 0..t {
        let e = &mut inst.ext[l * r_len..(l + 1) * r_len];
        for w in &mut e[layout.merged_round_pads()] {
            *w = rng.f128();
        }
    }
    inst.target = target_of(
        &shape,
        &inst.q,
        &inst.ext,
        &inst.rho,
        inst.v,
        &inst.pad_weights,
    );
    let ext = LevelZeroExtension::new(&inst.ext, r_len, layout);
    let claim = claim_of(&inst);
    let state = prove_level_zero_claim_masks(
        &shape.pcfg,
        &inst.q,
        &ext,
        &claim,
        None,
        &cap,
        &mut RandomChallenger::new(0x77),
    )
    .expect("non-zero ζ'");
    check_state(&state, &inst.q, &ext, &claim);
    for l in 0..t {
        let pads = &ext.lane(l)[layout.merged_round_pads()];
        assert_eq!(
            state.masked_c[l],
            state.zeta_prime * dot128(&inst.pad_weights, pads)
        );
    }
}

/// Pad independence: on the same witness and coins, two draws of the claim
/// masks change `A_l` and `C_l` by exactly their masks and `τ` by the
/// masks' public combination; the values under the masks are bit-identical
/// and both runs satisfy every identity.
#[test]
fn claim_masks_enter_additively() {
    for shape in [small_shape(), secure_zk_m22()] {
        let inst = Instance::new(&shape, &mut Rng::new(0x5421));
        let layout = layout_of(&shape);
        let (t, r_len, t0) = (shape.t(), shape.ext_len, shape.t0());
        let mut other = inst.ext.clone();
        let mut rng = Rng::new(0x5422);
        for l in 0..t {
            other[l * r_len + t0] = rng.f128();
            other[l * r_len + t0 + 1] = rng.f128();
        }
        let claim = claim_of(&inst);
        let cap = vec![Hash::default(); 1usize << shape.pcfg.level_zero_cap_depth()];
        let run = |words: &[F128]| {
            let ext = LevelZeroExtension::new(words, r_len, layout);
            let state = prove_level_zero_claim_masks(
                &shape.pcfg,
                &inst.q,
                &ext,
                &claim,
                None,
                &cap,
                &mut RandomChallenger::new(0x99),
            )
            .expect("non-zero ζ'");
            check_state(&state, &inst.q, &ext, &claim);
            state
        };
        let (s1, s2) = (run(&inst.ext), run(&other));
        assert_eq!(s1.zeta_prime, s2.zeta_prime);
        assert_eq!(s1.lane_challenges, s2.lane_challenges);
        let mu = |w: &[F128], l: usize| w[l * r_len + t0];
        let nu = |w: &[F128], l: usize| w[l * r_len + t0 + 1];
        for l in 0..t {
            assert_eq!(
                s1.masked_a[l] + mu(&inst.ext, l),
                s2.masked_a[l] + mu(&other, l)
            );
            assert_eq!(
                s1.masked_c[l] + nu(&inst.ext, l),
                s2.masked_c[l] + nu(&other, l)
            );
        }
        let eq_lane = build_eq_table(&inst.rho[shape.log_dim()..]);
        let delta = (0..t).fold(nu(&inst.ext, 0) + nu(&other, 0), |acc, l| {
            acc + eq_lane[l] * (mu(&inst.ext, l) + mu(&other, l))
        });
        assert_eq!(s1.tau + s2.tau, delta);
        assert_ne!(s1.transcript, s2.transcript);
    }
}

/// Coupling: two different committed stacks (every committed lane differs)
/// with the same public claim `(ρ, V, λ², c**)`. With the second run's claim
/// masks chosen from the first run's `ζ'` (`μ'_l = μ_l + ζ'·V·(G_l − G'_l)`,
/// `ν'_l = ν_l + ζ'·⟨λ², h_l − h'_l⟩`), `τ`, the nonce, every lane message,
/// the challenges, the masked statistics and `c¹` are bit-identical, under
/// Fiat–Shamir (same cap) and under fixed coins.
#[test]
fn coupled_witnesses_give_identical_messages() {
    for (shape, seed) in [(small_shape(), 0x5431u64), (secure_zk_m22(), 0x5432)] {
        let inst = Instance::new(&shape, &mut Rng::new(seed));
        let layout = layout_of(&shape);
        let (t, r_len, t0, d_log) = (shape.t(), shape.ext_len, shape.t0(), shape.log_dim());
        let d = 1usize << d_log;
        let mut rng = Rng::new(seed ^ 0xC0);
        // A second stack, different in every committed word.
        let mut q2 = inst.q.clone();
        for w in &mut q2[..t * d] {
            *w += rng.nonzero();
        }
        // Lane 0's first pad absorbs the difference of `V·q̂(ρ)`.
        let pads = layout.merged_round_pads();
        let mut ext2 = inst.ext.clone();
        let diff = inst.v * (fold_low(&inst.q, &inst.rho)[0] + fold_low(&q2, &inst.rho)[0]);
        ext2[pads.start] += diff * inst.pad_weights[0].inv();
        assert_eq!(
            target_of(&shape, &q2, &ext2, &inst.rho, inst.v, &inst.pad_weights),
            inst.target,
            "same public claim"
        );
        let claim = claim_of(&inst);
        let cap = vec![Hash::default(); 1usize << shape.pcfg.level_zero_cap_depth()];
        let g1 = fold_low(&inst.q, &inst.rho[..d_log]);
        let g2 = fold_low(&q2, &inst.rho[..d_log]);
        let couple = |zp: F128| {
            let mut e = ext2.clone();
            for l in 0..t {
                e[l * r_len + t0] += zp * inst.v * (g1[l] + g2[l]);
                let h1 = &inst.ext[l * r_len..(l + 1) * r_len][pads.clone()];
                let h2 = &ext2[l * r_len..(l + 1) * r_len][pads.clone()];
                let dh: Vec<F128> = h1.iter().zip(h2).map(|(&a, &b)| a + b).collect();
                e[l * r_len + t0 + 1] += zp * dot128(&inst.pad_weights, &dh);
            }
            e
        };
        for fiat_shamir in [true, false] {
            let prove_with = |q: &[F128], words: &[F128]| {
                let ext = LevelZeroExtension::new(words, r_len, layout);
                let state = if fiat_shamir {
                    prove_level_zero_claim_masks(
                        &shape.pcfg,
                        q,
                        &ext,
                        &claim,
                        None,
                        &cap,
                        &mut FsChallenger::new(DOMAIN),
                    )
                } else {
                    prove_level_zero_claim_masks(
                        &shape.pcfg,
                        q,
                        &ext,
                        &claim,
                        None,
                        &cap,
                        &mut RandomChallenger::new(0x55),
                    )
                }
                .expect("non-zero ζ'");
                check_state(&state, q, &ext, &claim);
                state
            };
            let s1 = prove_with(&inst.q, &inst.ext);
            let ext2c = couple(s1.zeta_prime);
            let s2 = prove_with(&q2, &ext2c);
            assert_ne!(s1.f1, s2.f1, "the folded data differ");
            assert_eq!(s1.tau, s2.tau);
            assert_eq!(s1.claim_mask_nonce, s2.claim_mask_nonce);
            assert_eq!(s1.zeta_prime, s2.zeta_prime);
            assert_eq!(s1.transcript, s2.transcript);
            assert_eq!(s1.lane_challenges, s2.lane_challenges);
            assert_eq!(s1.masked_a, s2.masked_a);
            assert_eq!(s1.masked_c, s2.masked_c);
            assert_eq!(s1.claim, s2.claim);
        }
    }
}

/// Every masked scalar is an F128 value plus an F128 mask added after the
/// multiplication by `ζ' ∈ F128`: round 0 of the lane fold, a combination
/// of the masked statistics with F128 weights, is F128-valued. Negative
/// control: with `ζ'` in F256 the second coordinate of `A_l` would be
/// `(ζ'·V·G_l).c1` whatever the mask, i.e. unmasked.
#[test]
fn masked_scalars_share_the_field_of_their_masks() {
    let shape = small_shape();
    let inst = Instance::new(&shape, &mut Rng::new(0x5441));
    let ext = LevelZeroExtension::new(&inst.ext, shape.ext_len, layout_of(&shape));
    let claim = claim_of(&inst);
    let cap = vec![Hash::default(); 1usize << shape.pcfg.level_zero_cap_depth()];
    let state = prove_level_zero_claim_masks(
        &shape.pcfg,
        &inst.q,
        &ext,
        &claim,
        None,
        &cap,
        &mut FsChallenger::new(DOMAIN),
    )
    .expect("non-zero ζ'");
    let first = state.transcript[0];
    assert!(first.u_0.c1.is_zero() && first.u_2.c1.is_zero());
    assert!(state.transcript[1..].iter().any(|m| !m.u_0.c1.is_zero()));

    let mut rng = Rng::new(0x5442);
    let zeta_256 = rng.f256();
    let g = fold_low(&inst.q, &inst.rho[..shape.log_dim()]);
    let unmasked = zeta_256 * F256::from(inst.v * g[1]);
    let a = |mask: F128| unmasked + F256::from(mask);
    assert_eq!(
        a(rng.f128()).c1,
        a(rng.f128()).c1,
        "F256 scale: c1 unmasked"
    );
    assert_eq!(a(rng.f128()).c1, unmasked.c1);
}

/// A challenger whose every challenge is zero.
struct ZeroChallenger;

impl Challenger for ZeroChallenger {
    fn observe_f128(&mut self, _value: F128) {}
    fn sample_f128(&mut self) -> F128 {
        F128::ZERO
    }
    fn fork_from_seed(&self, _seed: [F128; 2], _label: &'static [u8]) -> Self {
        ZeroChallenger
    }
}

/// `ζ' = 0` is a restart, not a proof.
#[test]
fn zero_claim_mask_challenge_restarts() {
    let shape = small_shape();
    let inst = Instance::new(&shape, &mut Rng::new(0x5451));
    let ext = LevelZeroExtension::new(&inst.ext, shape.ext_len, layout_of(&shape));
    let cap = vec![Hash::default(); 1usize << shape.pcfg.level_zero_cap_depth()];
    let out = prove_level_zero_claim_masks(
        &shape.pcfg,
        &inst.q,
        &ext,
        &claim_of(&inst),
        None,
        &cap,
        &mut ZeroChallenger,
    );
    assert_eq!(out.err(), Some(ZeroClaimMaskChallenge));
}

// ---------------------------------------------------------------------------
// Through the zero-knowledge merged opening
// ---------------------------------------------------------------------------

pub(super) const M: usize = 22;
pub(super) const DENSE_LOG: usize = M - LOG_PACKING;
const PROFILE: LigeritoProfile = LigeritoProfile::SecureZk;
pub(super) const MERGED_LABEL: &[u8] = b"flock-test-zk-claim-masks-v0";

/// A masked commitment of a lane-major stack of `2^15` words in two columns
/// (one full, one 100 words short), opened for one packed-direct claim and
/// one sparse claim, with the level-0 extension of the embedded profile.
pub(super) struct Merged {
    pub(super) q: Vec<F128>,
    pub(super) heights: Vec<u64>,
    pub(super) n_log: usize,
    pub(super) pd_point: Vec<F128>,
    pub(super) sparse_entries: Vec<(usize, F128)>,
    pub(super) commitment: crate::pcs::Commitment,
    pub(super) prover_data: ProverData,
    pub(super) masks: LevelZeroMasks,
    pub(super) ext: Vec<F128>,
    pub(super) ext_len: usize,
    pub(super) layout: LevelZeroExtLayout,
    pub(super) pcfg: ProverConfig,
    pub(super) vcfg: VerifierConfig,
    pub(super) grinding: OpeningGrinding,
}

impl Merged {
    pub(super) fn new(seed: u64, grinding: OpeningGrinding) -> Self {
        let k = embedded_initial_k(M, PROFILE).expect("embedded initial_k");
        let params = PcsParams {
            m: M,
            log_inv_rate: 1,
            log_batch_size: k,
            profile: PROFILE,
            num_lanes: Some(1 << k),
            merkle_hash: Default::default(),
            zk: true,
        };
        let sec = LigeritoSecurityConfig::from_toml_str(
            embedded_security_config(M, PROFILE).expect("embedded config"),
        )
        .expect("config parses");
        let layout = LevelZeroExtLayout::new(sec.levels[0].queries, DENSE_LOG);
        let ext_len = sec.zk_ext_len;
        let n_log = 14usize;
        let heights = vec![1u64 << n_log, (1 << n_log) - 100];
        let mut rng = Rng::new(seed);
        let mut q = rng.f128_vec(1 << DENSE_LOG);
        let area: u64 = heights.iter().sum();
        q[area as usize..].fill(F128::ZERO);
        let ext = rng.f128_vec(params.num_ntts() * ext_len);
        let (commitment, prover_data, masks) = commit_lane_major_masked(
            &q,
            &ext,
            ext_len,
            &crate::zk::ZkRandomness::from_seed([0x5A; 32]),
            &params,
        );
        let mut fixed = Rng::new(0x2C0F_FEE5);
        let pd_point = fixed.f128_vec(n_log + 1);
        let sparse_entries = (0..40)
            .map(|_| {
                (
                    (1 << n_log) + (fixed.next_u32() as usize) % ((1 << n_log) - 100),
                    fixed.f128(),
                )
            })
            .collect();
        Self {
            q,
            heights,
            n_log,
            pd_point,
            sparse_entries,
            commitment,
            prover_data,
            masks,
            ext,
            ext_len,
            layout,
            pcfg: prover_config_for(DENSE_LOG, k, PROFILE).expect("config"),
            vcfg: verifier_config_for(DENSE_LOG, k, PROFILE).expect("config"),
            grinding,
        }
    }

    pub(super) fn extension(&self) -> LevelZeroExtension<'_> {
        LevelZeroExtension::new(&self.ext, self.ext_len, self.layout)
    }

    pub(super) fn pd_value(&self) -> F128 {
        let (z_row, z_col) = self.pd_point.split_at(self.n_log);
        let (eq_r, eq_c) = (build_eq_table(z_row), build_eq_table(z_col));
        let mut acc = F128::ZERO;
        let mut start = 0usize;
        for (c, &h) in self.heights.iter().enumerate() {
            for r in 0..h as usize {
                acc += eq_c[c] * eq_r[r] * self.q[start + r];
            }
            start += h as usize;
        }
        acc
    }

    pub(super) fn sparse(&self) -> SparseWordClaim<'_> {
        SparseWordClaim {
            entries: &self.sparse_entries,
            target: self
                .sparse_entries
                .iter()
                .fold(F128::ZERO, |acc, &(d, c)| acc + c * self.q[d]),
        }
    }

    /// The zero-knowledge merged opening whose inner opening is the
    /// production claim masks and lane fold, followed by the reference
    /// continuation. Returns the merged proof and the level-0 opening.
    pub(super) fn prove(&self) -> (crate::pcs::MergedOpenProofZk, ZkOpening) {
        let ext = self.extension();
        let pads = ext.round_pads().to_vec();
        let t = self.commitment.params.num_ntts();
        let block_len = self.prover_data.codeword.len() / t;
        let inner = |inp: ZkInnerOpenInput, ch: &mut FsChallenger| {
            assert!(inp.lane_values.is_some(), "the merged sum-check passes G_l");
            let state = prove_level_zero_claim_masks(
                &self.pcfg,
                &inp.q,
                &ext,
                &inp.claim,
                inp.lane_values,
                &self.commitment.cap,
                ch,
            )
            .expect("non-zero ζ'");
            check_state(&state, &inp.q, &ext, &inp.claim);
            finish_reference(
                &self.pcfg,
                t,
                self.ext_len,
                &self.prover_data.codeword,
                &tails_of(&self.masks, block_len),
                &self.prover_data.merkle_tree,
                self.commitment.cap.clone(),
                &self.masks,
                Fault::None,
                to_end(&state),
                ch,
            )
        };
        let opening = open_batch_merged_zk(
            self.q.clone(),
            None,
            &self.prover_data,
            &self.commitment,
            &[],
            &[],
            &[],
            &[PackedDirectClaim {
                point: self.pd_point.clone(),
                value: self.pd_value(),
                eq_ind: DirectEqInd::EqPoint(self.pd_point.clone()),
            }],
            self.sparse(),
            &PaddingSpec::dense(M),
            &self.heights,
            self.n_log,
            &self.pcfg,
            self.grinding,
            &pads,
            inner,
            &mut FsChallenger::new(MERGED_LABEL),
        );
        (opening.proof, opening.inner)
    }

    /// The zero-knowledge merged verifier with the zero-knowledge level-0
    /// verifier as its inner check.
    fn verify(&self, merged: &crate::pcs::MergedOpenProofZk, level0: &ZkOpening) -> bool {
        self.verify_parts(merged, &level0.proof, &level0.zk)
    }

    /// [`Self::verify`] on the two parts of a level-0 opening.
    pub(super) fn verify_parts(
        &self,
        merged: &crate::pcs::MergedOpenProofZk,
        ligerito: &crate::pcs::ligerito::LigeritoProof,
        level_zero: &crate::pcs::ligerito::LevelZeroZkProof,
    ) -> bool {
        let pd = [PackedDirectClaimRef {
            point: &self.pd_point,
            value: self.pd_value(),
        }];
        let t = self.commitment.params.num_ntts();
        let k = self.vcfg.initial_k;
        verify_batch_merged_zk(
            &self.commitment,
            &[],
            &[],
            &[],
            &[],
            &pd,
            self.sparse(),
            &self.heights,
            self.n_log,
            merged,
            self.grinding,
            |claim: &MaskedEvalClaim, ch: &mut FsChallenger| {
                let statement: LevelZeroZkStatement<'_> =
                    claim.level_zero_statement(self.ext_len, k);
                let d_log = DENSE_LOG - k;
                let mut rho_rot = claim.point[d_log..].to_vec();
                rho_rot.extend_from_slice(&claim.point[..d_log]);
                let scale = F256::from(claim.weight);
                if recursive_verifier_with_basis_succinct_zk(
                    &self.vcfg,
                    ligerito,
                    level_zero,
                    &statement,
                    DENSE_LOG,
                    claim.target,
                    &self.commitment.cap,
                    t,
                    |ris, residual_log| eq_residual(&rho_rot, ris, residual_log, scale),
                    ch,
                ) {
                    Ok(())
                } else {
                    Err(PcsOpenError::VirtualOpen)
                }
            },
            &mut FsChallenger::new(MERGED_LABEL),
        )
        .is_ok()
    }
}

/// Honest round trip through the zero-knowledge merged opening at m = 22
/// (with and without opening grinding), with the production claim masks as
/// the first step of the inner opening; the merged verifier with the
/// zero-knowledge level-0 verifier accepts. One flipped bit in `τ`, in the
/// `ζ'` nonce, or in any word of any lane-fold message is rejected.
#[test]
fn merged_round_trip_and_one_bit_tampering() {
    for (grinding, full) in [
        (OpeningGrinding::disabled(), true),
        (OpeningGrinding::per_challenge_128(), false),
    ] {
        let case = Merged::new(0x5461, grinding);
        let (merged, level0) = case.prove();
        assert!(case.verify(&merged, &level0), "honest opening rejected");
        if !full {
            continue;
        }
        let k = case.vcfg.initial_k;
        let rejects = |what: &str, mutate: &dyn Fn(&mut ZkOpening)| {
            let mut bad = level0.clone();
            mutate(&mut bad);
            assert!(!case.verify(&merged, &bad), "accepted: {what}");
        };
        for bit in [0usize, 63, 64, 127] {
            rejects("τ", &|op| op.zk.tau = flip(op.zk.tau, bit));
        }
        for bit in [0u32, 1, 40, 63] {
            rejects("ζ' nonce", &|op| op.zk.claim_mask_nonce ^= 1 << bit);
        }
        for j in 0..k {
            for bit in [0usize, 77, 127] {
                rejects("u_0.c0", &|op| {
                    let m = &mut op.proof.sumcheck_transcript_f256[j];
                    m.u_0.c0 = flip(m.u_0.c0, bit)
                });
                rejects("u_0.c1", &|op| {
                    let m = &mut op.proof.sumcheck_transcript_f256[j];
                    m.u_0.c1 = flip(m.u_0.c1, bit)
                });
                rejects("u_2.c0", &|op| {
                    let m = &mut op.proof.sumcheck_transcript_f256[j];
                    m.u_2.c0 = flip(m.u_2.c0, bit)
                });
                rejects("u_2.c1", &|op| {
                    let m = &mut op.proof.sumcheck_transcript_f256[j];
                    m.u_2.c1 = flip(m.u_2.c1, bit)
                });
            }
        }
    }
}
