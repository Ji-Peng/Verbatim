//! The zero-knowledge union circuit proof: the padded PIOP layer of the
//! stage-one mode ([`super::zk_stage1`]) followed by the zero-knowledge
//! merged opening, whose inner step is the masked level-0 Ligerito opening.
//!
//! # Statement and refusals
//!
//! A union circuit over Boolean tables, wired, optionally with a tuple bus
//! or a bit bus, committed under [`LigeritoProfile::SecureZk`] with
//! `PcsParams::zk` set, `HashKind::Blake3` Merkle trees, and the non-chained
//! tree-BLAKE3 Fiat--Shamir challenger. Refused with
//! [`FlockVerifyError::ZkUnsupported`]: the flag off, another profile,
//! non-BLAKE3 Merkle or Fiat--Shamir hashing, chained `FsChallenger`, element
//! tables, no Boolean table, a free region smaller than the pad tape. (The
//! aarch64-only zerocheck variant, the single-table entries and the deferred
//! and recursive verifiers have no zero-knowledge mode and refuse the flag on
//! their own.)
//!
//! # Transcript order
//!
//! 1. the statement binding (registry digest, counts, cap of the salted
//!    level-0 tree, the zero-knowledge label, the commitment parameters with
//!    the dense floor and full-height flag, circuit digest, public words);
//! 2. the wiring argument forks off and runs padded on its child chain,
//!    absorbing its padded gather values (and a tuple bus's) right after the
//!    grand-product replay that defines them; the padded zerocheck and the
//!    padded lincheck run on the parent chain; the child merges;
//! 3. [`ZK_CLOSE_LABEL`], then the `s_hat_v` vectors of every ring-switched
//!    claim (AB, C and, with a bit bus, the bus claim), 128 words each: the
//!    claim values the padded PIOPs are tied to are public functions of
//!    these, so every tie constraint is fixed before any challenge of the
//!    close is drawn;
//! 4. the triple check: its label, grinding and `ε`, the answers `α_i, β_i`,
//!    grinding and the batching challenge `χ`;
//! 5. the zero-knowledge merged opening: its label, the ring switches (which
//!    absorb `s_hat_v` again, with their own challenges), the packed-direct
//!    claim values (the padded gathers again, and the public-column values),
//!    the batching coefficients, the padded merged sum-check rounds,
//!    the Frobenius assist on its child chain, then the level-0 opening (the
//!    claim masks `τ`, `ζ'`, the lane fold, `ω`, `ζ`, `S*`, the switch
//!    message, the level-1 cap, the level-0 queries on salted leaves and the
//!    clear levels `≥ 1`).

use serde::{Deserialize, Serialize};

use super::{
    FlockVerifyError, UnionVerifyBinding, verifier_pool, verify_union_piops,
    zk_stage1::{BooleanReplay, WiringReplay, ZkBooleanHook, ring_switch_claim_value, zk_tape},
};
use crate::{
    challenger::Challenger,
    circuit::{Circuit, WiringProofZk},
    field::F128,
    lincheck::{LincheckCircuit, SkipPoint},
    merkle::HashKind,
    pcs::{
        Commitment, LOG_PACKING, MaskedEvalClaim, MergedOpenProofZk, PackedDirectClaimRef,
        PcsOpenError, PcsParams, SparseWordClaim,
        ligerito::{
            LevelZeroZkOpening, LigeritoProfile, MAX_LEAF_LANES, verify_level_zero_zk_opening,
        },
        verify_batch_merged_zk_with_claim_pads,
    },
    proof::{BooleanPiopProof, UnionClassClaims, ZClaim},
    union::UnionInstance,
    zerocheck::K_SKIP,
    zk::{
        ConstraintCollector, SparseClaim, TripleCheckOutcome, TripleCheckProof, TripleSlot,
        ZK_MAX_CHALLENGE_SITES, ZK_MAX_DUAL_GKR_MU, ZkError, dense_pad_claim,
        prove_triple_check_zk, verify_triple_check_zk,
    },
};

/// Label absorbed before the ring-switching vectors and the triple check.
pub const ZK_CLOSE_LABEL: &[u8] = b"flock-zk-close-v1";

/// A zero-knowledge union circuit proof.
///
/// Every field is one of: a padded message (its value is the message plus a
/// one-time pad from the free region), a message uniform by construction
/// (the triple answers, `s_hat_v` under the bit masks, the grand-product
/// roots under the blinding words, the level-0 claim masks and masked
/// fold), a public value (grinding nonces, `s_sigma_eval`, the Frobenius
/// assist), or a hash over salted data (the level-0 cap and sibling
/// digests). Later Ligerito levels are functions of the uniform masked fold.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct R1csProofCircuitZk {
    /// The padded Boolean zerocheck and union lincheck (`matrix_evals`
    /// empty).
    pub boolean: BooleanPiopProof,
    /// The padded wiring argument with its bus (dual `F_{2^128}` fingerprints);
    /// roots and `s_sigma_eval` clear.
    pub wiring: WiringProofZk,
    /// The triple check on every product of two padded messages.
    pub triple_check: TripleCheckProof,
    /// The merged opening up to its inner step: ring switches, padded
    /// sum-check rounds, the assist; no `q_eval`.
    pub opening: MergedOpenProofZk,
    /// The masked level-0 Ligerito opening of the merged opening's claim.
    pub level_zero: LevelZeroZkOpening,
}

/// Absorbs the close: [`ZK_CLOSE_LABEL`], then every ring-switching vector
/// in claim order.
pub fn absorb_zk_close<Ch: Challenger>(challenger: &mut Ch, s_hat_vs: &[&[F128]]) {
    challenger.observe_label(ZK_CLOSE_LABEL);
    for s in s_hat_vs {
        challenger.observe_f128_slice(s);
    }
}

/// Prover side of the close: absorbs the ring-switching vectors, then runs
/// the triple check on `slots` over the free-region contents `words`,
/// appending its constraints to `constraints`.
pub fn zk_close_prove<Ch: Challenger>(
    challenger: &mut Ch,
    s_hat_vs: &[&[F128]],
    slots: &[TripleSlot],
    words: &[F128],
    constraints: &mut ConstraintCollector,
) -> Result<(TripleCheckProof, TripleCheckOutcome), ZkError> {
    absorb_zk_close(challenger, s_hat_vs);
    prove_triple_check_zk(slots, words, constraints, challenger)
}

/// Exact number of interactive Fiat--Shamir challenge sites `r` in a
/// zero-knowledge proof for `(union, circuit, pcs_params)`, summed across:
///
/// 1. Wiring dual-fingerprint GKR: `1 + 2·μ_w + μ_w·(μ_w − 1)/2`.
/// 2. Tuple bus (`1 + 2·μ_b + μ_b·(μ_b − 1)/2`) or bit bus
///    (`4 + 3·μ_b + μ_b·(μ_b − 1)/2 + κ`, `κ = m_bool − 7 − ν`).
/// 3. Boolean zerocheck: `2 + (m_bool − K_SKIP)`.
/// 4. Boolean union lincheck: `1 + [checks_linear_rows] + N_pin + (m_bool − ν − K_SKIP) + 1`.
/// 5. Triple check (`ε`) and pad-constraint batching (`χ`): `2`.
/// 6. Merged opening, multipoint twisted sumcheck, and Frobenius assist:
///    `n_rs + 4 + 4·(m − 7)`.
/// 7. Masked level-0 (`ζ'`, `initial_k` folds, `ζ`, `queries_0`, `α_0`, `β_0`)
///    and recursive Ligerito: `5 + initial_k + Σ_j k_j + 3·recursive_steps`.
pub fn zk_challenge_site_count(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    pcs_params: &PcsParams,
) -> Result<usize, FlockVerifyError> {
    let nu = union.n_log();
    let m_bool = union.m_bool();
    if m_bool < nu + LOG_PACKING || m_bool < K_SKIP || pcs_params.m < LOG_PACKING {
        return Err(FlockVerifyError::ZkUnsupported(
            "boolean or commitment dimension below zero-knowledge minimum",
        ));
    }
    let gkr_sites = |mu: usize| 1 + 2 * mu + mu * mu.saturating_sub(1) / 2;
    let mu_w = circuit.cells().mu();
    let wiring_sites = gkr_sites(mu_w);
    let bus_sites = if let Some(bus) = circuit.bus() {
        gkr_sites(circuit.cells().nu() + bus.c_bits())
    } else if let Some(bus) = circuit.bit_bus() {
        let mu_b = circuit.cells().nu() + bus.c_bits();
        let kappa = m_bool - LOG_PACKING - nu;
        gkr_sites(mu_b) + 1 + mu_b + 1 + kappa + 1
    } else {
        0
    };
    let zc_sites = 2 + (m_bool - K_SKIP);
    let pinned = union
        .registry()
        .boolean_types()
        .iter()
        .filter(|ty| ty.const_pin.is_some())
        .count();
    let lc_sites = 1
        + usize::from(union.checks_linear_rows())
        + pinned
        + (m_bool - nu - K_SKIP)
        + 1;
    let close_sites = 2;
    let n_rs = 2 + usize::from(circuit.bit_bus().is_some());
    let dense_log = pcs_params.m - LOG_PACKING;
    let opening_sites = n_rs + 4 + 4 * dense_log;
    let lig = pcs_params.ligerito_verifier_config().map_err(|_| {
        FlockVerifyError::ZkUnsupported("no Ligerito configuration for these parameters")
    })?;
    let ligerito_sites =
        5 + lig.initial_k + lig.recursive_ks.iter().sum::<usize>() + 3 * lig.recursive_steps;
    Ok(wiring_sites
        + bus_sites
        + zc_sites
        + lc_sites
        + close_sites
        + opening_sites
        + ligerito_sites)
}

/// Checks the refusals of the module documentation that depend on the
/// statement only.
pub fn check_zk_statement(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    pcs_params: &PcsParams,
) -> Result<(), FlockVerifyError> {
    if !pcs_params.zk {
        return Err(FlockVerifyError::ZkUnsupported(
            "the zero-knowledge entry requires PcsParams::zk",
        ));
    }
    if pcs_params.profile != LigeritoProfile::SecureZk {
        return Err(FlockVerifyError::ZkUnsupported(
            "zero-knowledge proofs use the SecureZk profile",
        ));
    }
    if pcs_params.merkle_hash != HashKind::Blake3 {
        return Err(FlockVerifyError::ZkUnsupported(
            "zero-knowledge proofs require BLAKE3 Merkle commitments",
        ));
    }
    if union.has_element() {
        return Err(FlockVerifyError::ZkUnsupported(
            "element tables have no zero-knowledge mode",
        ));
    }
    if union.num_boolean() == 0 {
        return Err(FlockVerifyError::ZkUnsupported(
            "the zero-knowledge mode needs a Boolean table",
        ));
    }
    // The commitment geometry is a function of the statement: the committed
    // size and the lane-major lane count are derived from the counts, and the
    // parameters must carry exactly them (a mismatch is a refusal, never a
    // panic further down).
    if pcs_params.m != union.dense_m() {
        return Err(FlockVerifyError::ZkUnsupported(
            "PcsParams::m is not the union's committed size",
        ));
    }
    let lanes = pcs_params
        .m
        .checked_sub(LOG_PACKING + pcs_params.log_batch_size)
        .and_then(|_| union.commit_lanes(pcs_params.log_batch_size));
    if pcs_params.num_lanes.is_none() || pcs_params.num_lanes != lanes {
        return Err(FlockVerifyError::ZkUnsupported(
            "zero-knowledge proofs use the lane-major commitment at the union's lane count",
        ));
    }
    // A level-0 data row (`num_lanes` words) is hashed as one leaf; the
    // BLAKE3 Merkle tree separates leaves from parents only for leaves of at
    // most one chunk (1,024 bytes, 64 lanes).
    if pcs_params.num_lanes.is_some_and(|t| t > MAX_LEAF_LANES) {
        return Err(FlockVerifyError::ZkUnsupported(
            "the level-0 leaf exceeds the 64-lane BLAKE3 leaf bound",
        ));
    }
    if union.free_word_count() < zk_tape(union, circuit).end() {
        return Err(FlockVerifyError::ZkUnsupported(
            "the free region is smaller than the pad tape",
        ));
    }
    if pcs_params.zk_ext_len().is_none() {
        return Err(FlockVerifyError::ZkUnsupported(
            "no level-0 extension for these parameters",
        ));
    }
    let bus_mu = circuit
        .bus()
        .map(|b| circuit.cells().nu() + b.c_bits())
        .or_else(|| circuit.bit_bus().map(|b| circuit.cells().nu() + b.c_bits()))
        .unwrap_or(0);
    if circuit.cells().mu() > ZK_MAX_DUAL_GKR_MU || bus_mu > ZK_MAX_DUAL_GKR_MU {
        return Err(FlockVerifyError::ZkUnsupported(
            "grand-product dimension exceeds dual-fingerprint zero-knowledge bound",
        ));
    }
    if zk_challenge_site_count(union, circuit, pcs_params)? > ZK_MAX_CHALLENGE_SITES {
        return Err(FlockVerifyError::ZkUnsupported(
            "challenge site count exceeds ZK_MAX_CHALLENGE_SITES union-bound budget",
        ));
    }
    Ok(())
}

/// Verifies a proof made by `flock_prover::zk::prove_zk` (or any prover of
/// the same protocol). Accepting establishes the statement of
/// [`super::verify_ligerito_union_circuit`]; the returned claims carry the
/// public claim values derived from `s_hat_v`.
#[allow(clippy::too_many_arguments)]
pub fn verify_ligerito_union_circuit_zk<Ch: Challenger>(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    public: &[F128],
    circuits: &[&dyn LincheckCircuit],
    commitment: &Commitment,
    proof: &R1csProofCircuitZk,
    pcs_params: &PcsParams,
    challenger: &mut Ch,
) -> Result<UnionClassClaims, FlockVerifyError> {
    check_zk_statement(union, circuit, pcs_params)?;
    if commitment.params.merkle_hash != HashKind::Blake3 {
        return Err(FlockVerifyError::ZkUnsupported(
            "zero-knowledge proofs require BLAKE3 Merkle commitments",
        ));
    }
    if challenger.hash_kind() != HashKind::Blake3 || challenger.supports_fused_pow_squeeze() {
        return Err(FlockVerifyError::ZkUnsupported(
            "zero-knowledge proofs require the non-chained BLAKE3 Fiat-Shamir challenger",
        ));
    }
    if !circuit.check_instance(union) || !circuit.check_public(public) {
        return Err(FlockVerifyError::CircuitMismatch);
    }
    let tape = zk_tape(union, circuit);
    let mut hook = ZkBooleanHook {
        tape: &tape,
        out: None,
        wiring: None,
    };
    let (mut claims, packed_direct_points, matrix, el_matrix, _sigma, mut bit) =
        verify_union_piops(
            union,
            UnionVerifyBinding::Circuit { circuit, public },
            circuits,
            commitment,
            Some(super::BooleanPiopRef::Rs(&proof.boolean)),
            None,
            Some(super::WiringRef::Dual(&proof.wiring)),
            false,
            pcs_params,
            Some(&mut hook),
            challenger,
        )?;
    if matrix.is_some() || el_matrix.is_some() {
        return Err(FlockVerifyError::ClassMismatch);
    }
    let mut replay: BooleanReplay = hook.out.take().ok_or(FlockVerifyError::ClassMismatch)?;
    let wiring: WiringReplay = hook.wiring.take().ok_or(FlockVerifyError::ClassMismatch)?;
    replay.discharge_matrix(union, circuits)?;
    let ring_switches = &proof.opening.ring_switches;
    if ring_switches.len() != 2 + usize::from(bit.is_some()) {
        return Err(FlockVerifyError::PcsOpen(PcsOpenError::Assist));
    }
    let bool_claim = claims
        .boolean
        .as_mut()
        .ok_or(FlockVerifyError::ClassMismatch)?;
    let v_ab = ring_switch_claim_value(&bool_claim.ab.point, &ring_switches[0])?;
    let v_c = ring_switch_claim_value(&bool_claim.c.point, &ring_switches[1])?;
    bool_claim.ab.value = v_ab;
    bool_claim.c.value = v_c;
    let v_bus = match bit.as_mut() {
        Some(b) => {
            let v = ring_switch_claim_value(&b.point, &ring_switches[2])?;
            b.value = v;
            Some(v)
        }
        None => None,
    };
    let mut constraints = replay
        .constraints_with_claims(&wiring, v_ab, v_c, v_bus)
        .map_err(FlockVerifyError::Zk)?;
    let slots: Vec<TripleSlot> = replay
        .triples
        .iter()
        .chain(&wiring.triples)
        .copied()
        .collect();
    let s_hat_vs: Vec<&[F128]> = ring_switches.iter().map(|r| r.s_hat_v.as_slice()).collect();
    absorb_zk_close(challenger, &s_hat_vs);
    let outcome = verify_triple_check_zk(&slots, &proof.triple_check, &mut constraints, challenger)
        .map_err(FlockVerifyError::Zk)?;
    let (_, gather_pads) = wiring.opening_claims().map_err(FlockVerifyError::Zk)?;
    let offset = packed_direct_points.len() - wiring.gather.len();
    let free = union.free_word_range();
    let claim_pads: Vec<(usize, usize)> = gather_pads
        .into_iter()
        .map(|(i, pad)| (offset + i, free.start + pad.0))
        .collect();
    verify_zk_opening(
        union,
        commitment,
        &claims,
        &packed_direct_points,
        &claim_pads,
        bit.as_ref(),
        proof,
        pcs_params,
        &outcome.claim,
        challenger,
    )?;
    Ok(claims)
}

/// The zero-knowledge merged opening of every claim: the class claims and a
/// bit bus's claim ring-switched, the gathers packed-direct (padded ones
/// with their pad words), the batched pad claim as the sparse claim, and the
/// masked level-0 opening as the inner step.
#[allow(clippy::too_many_arguments)]
fn verify_zk_opening<Ch: Challenger>(
    union: &UnionInstance<'_>,
    commitment: &Commitment,
    claims: &UnionClassClaims,
    packed_direct_points: &[(Vec<F128>, F128)],
    claim_pads: &[(usize, usize)],
    bit_claim: Option<&ZClaim>,
    proof: &R1csProofCircuitZk,
    pcs_params: &PcsParams,
    pad_claim: &SparseClaim,
    challenger: &mut Ch,
) -> Result<(), FlockVerifyError> {
    let mut cl: Vec<ZClaim> = match &claims.boolean {
        Some(c) => vec![c.ab.clone(), c.c.clone()],
        None => Vec::new(),
    };
    cl.extend(bit_claim.cloned());
    let values: Vec<F128> = cl.iter().map(|z| z.value).collect();
    let z_skips: Vec<SkipPoint> = cl.iter().map(|z| z.point.z_skip).collect();
    let x_fulls: Vec<Vec<F128>> = cl
        .iter()
        .map(|z| {
            let mut v = z.point.x_inner_rest.clone();
            v.extend_from_slice(&z.point.x_outer);
            v
        })
        .collect();
    let x_refs: Vec<&[F128]> = x_fulls.iter().map(|v| v.as_slice()).collect();
    let pd: Vec<PackedDirectClaimRef<'_>> = packed_direct_points
        .iter()
        .map(|(point, value)| PackedDirectClaimRef {
            point,
            value: *value,
        })
        .collect();
    let zeroed = union.zeroed_columns();
    let mut zeroed_refs: Vec<&[usize]> = vec![&[], &zeroed];
    zeroed_refs.resize(cl.len(), &[]);
    let lig_v_config = pcs_params
        .ligerito_verifier_config()
        .map_err(|_| FlockVerifyError::PcsOpen(PcsOpenError::Ligerito))?;
    let ext_len = pcs_params
        .zk_ext_len()
        .ok_or(FlockVerifyError::PcsOpen(PcsOpenError::Ligerito))?;
    let sparse_entries = dense_pad_claim(union, pad_claim)
        .map_err(|_| FlockVerifyError::PcsOpen(PcsOpenError::Assist))?;
    let sparse = SparseWordClaim {
        entries: &sparse_entries,
        target: pad_claim.target,
    };
    let lanes = commitment.params.num_ntts();
    let inner = |claim: &MaskedEvalClaim, ch: &mut Ch| {
        if verify_level_zero_zk_opening(
            &lig_v_config,
            &proof.level_zero,
            claim,
            ext_len,
            &commitment.cap,
            lanes,
            ch,
        ) {
            Ok(())
        } else {
            Err(PcsOpenError::Ligerito)
        }
    };
    verifier_pool()
        .install(|| {
            verify_batch_merged_zk_with_claim_pads(
                commitment,
                &values,
                &z_skips,
                &x_refs,
                &zeroed_refs,
                &pd,
                sparse,
                claim_pads,
                &union.jagged_heights(),
                union.n_log(),
                &proof.opening,
                pcs_params.opening_grinding(),
                inner,
                challenger,
            )
        })
        .map_err(FlockVerifyError::PcsOpen)?;
    Ok(())
}
