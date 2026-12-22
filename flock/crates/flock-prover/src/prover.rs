//! Top-level R1CS prover: composes zerocheck + lincheck for block-diagonal
//! circuit R1CS instances. Outputs **two** z-claims at different quirky
//! points that the PCS layer (when it lands) will verify against `z`'s
//! commitment.
//!
//! Flow:
//! ```text
//!     witness z ──► pack ──► a = A·z, b = B·z, c = z (since C=I)
//!         │
//!         │       ┌─────────────┐
//!         │       │  zerocheck  │  reduces a·b ⊕ c = 0 to MLE claims:
//!         │       │             │  • â(z, mlv_challenges) = v_a
//!         │       │             │  • b̂(z, mlv_challenges) = v_b
//!         │       │             │  • ĉ(z, r_rest)         = v_c  ← directly a z-claim
//!         │       └─────────────┘
//!         │
//!         │       ┌─────────────┐
//!         │ ─► z ─►  lincheck   │  reduces â, b̂ claims (same point) to a
//!         │       │             │  single z-claim at (r_inner_skip,
//!         │       │             │                      r_inner_rest,
//!         │       │             │                      x_ab.x_outer).
//!         │       └─────────────┘
//!         │
//!         ▼
//!     R1csClaim { ab: z-claim from lincheck,  c: z-claim from extract_c }
//! ```

use core::mem::size_of;
use std::{env::var, mem::size_of_val, slice::from_raw_parts, sync::Arc, time::Instant};

use flock_core::{
    circuit::{
        Circuit, WiringProof, WiringProofZk, WiringZkRecord, prove_wiring_claims_with_grinding,
        prove_wiring_claims_zk, prove_wiring_claims_zk_dual,
    },
    element_r1cs::{
        ElementTableType,
        union::{
            Claims, Proof, copy_live_region, dead_rows_unread, fill_slot, give_back_live_region,
            prove_with_grinding,
        },
    },
    lincheck::{self, QuirkyPoint, SkipPoint, pack_z_lincheck_from_packed},
    pcs::{self, Commitment, PcsParams},
    proof::{
        BooleanPiopProof, R1csClaim, R1csProofCircuitMerged, R1csProofLigerito,
        R1csProofMergedLigerito, R1csProofMixedClassMerged, UnionClassClaims, ZClaim,
        bind_statement,
    },
    r1cs::{BlockR1cs, WitnessLayout},
    schedule::TableClass,
    scratch::{give_f128, give_u8},
    union::{SlotWitness, SlotWitnessDest, UnionInstance, WitnessBufMode},
    verifier::{
        zk::{R1csProofCircuitZk, check_zk_statement, zk_close_prove},
        zk_stage1::{
            BooleanReplay, R1csProofCircuitMergedZkStage1, STAGE1_MAIN_PRODUCTS, WiringReplay,
            close_prove, replay_boolean_padded, replay_wiring_padded, replay_wiring_padded_dual,
            stage1_derive_triple_words, stage1_tape, stage1_triple_slots, zk_derive_triple_words,
            zk_tape,
        },
    },
    zerocheck,
    zk::{
        ConstraintCollector, PadChain, PadIndex, PadTape, SparseClaim, TripleCheckProof,
        TripleSlot, ZkRandomness, check_bit_mask_rank_of_claims, dense_pad_claim,
        wipe::{wipe_slice, wipe_vec},
    },
};
use flock_field::F128;
use flock_transcript::challenger::Challenger;

use crate::zk::RestartCause;
use lincheck::{
    LincheckCircuit, LincheckProof, SparseMatrixCircuit, prove_padded_capture_z_vec_with_grinding,
};
use pcs::{
    BatchOpeningProofLigerito, DirectEqInd, LOG_PACKING, LevelZeroExtension, MaskedEvalClaim,
    MergedOpenProof, MergedOpenProofZk, OpeningGrinding, PackedDirectClaim, ProverData,
    SparseWordClaim, commit,
    commit::{commit_lane_major_masked, commit_lane_major_masked_streamed},
    commit_into, commit_lane_major, commit_lane_major_streamed,
    ligerito::{
        LevelZeroZkOpening, LevelZeroZkRestart, LevelZeroZkTrace, ProverConfig,
        prove_level_zero_zk_traced,
    },
    open_batch_merged_with_sparse_and_claim_pads, open_batch_merged_zk_with_claim_pads,
    open_batch_mixed_ligerito_with_precomputed_s_hat_v_and_grinding,
    ring_switch::s_hat_v_from_z_vec,
};
use rayon::{
    join,
    prelude::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator},
};
use zerocheck::{
    PaddingSpec, ZerocheckProof, prove_packed_padded_capture_s_hat_v_c_with_grinding,
    prove_packed_padded_capture_s_hat_v_c_zk,
};
#[cfg(target_arch = "aarch64")]
use {
    flock_core::proof::BooleanPiopProofAg, flock_core::proof::R1csProofCircuitMergedAg,
    flock_core::proof::R1csProofLigeritoAg, flock_core::proof::R1csProofMergedLigeritoAg,
    flock_core::zerocheck::ag_skip::AgProof, lincheck::prove_padded_capture_z_vec,
    zerocheck::ag_skip::K_SKIP, zerocheck::ag_skip::prove_capture_s_hat_v_c,
    zerocheck::ag_skip::prove_capture_s_hat_v_c_with_grinding,
};

/// Construct a multilinear `x_outer_full` of length `m − k_skip` from a
/// QuirkyPoint: concatenate `x_inner_rest` and `x_outer`. This is the format
/// the PCS expects (k_skip = 6 absorbed via `z_skip`; everything else is
/// multilinear).
pub(crate) fn quirky_x_outer_full(point: &QuirkyPoint) -> Vec<F128> {
    let mut v = Vec::with_capacity(point.x_inner_rest.len() + point.x_outer.len());
    v.extend_from_slice(&point.x_inner_rest);
    v.extend_from_slice(&point.x_outer);
    v
}

/// Batched PCS open over an arbitrary list of `ẑ`-evaluation claims. This is
/// the generic seam: the base R1CS proof opens `[ab, c]`; relation wrappers
/// (e.g. the hash chain) append their own claims and open `[ab, c, …]`.
/// Per-claim optional precomputed `s_hat_v` is passed through to ring-switch:
/// when `Some(v)`, the claim skips `fold_1b_rows` and uses `v` directly.
/// Caller responsibility: each `Some(v)` MUST equal what `fold_1b_rows` would
/// produce on `z_packed` against the claim's suffix — see
/// [`pcs::ring_switch::s_hat_v_from_z_vec`] for the AB-claim derivation.
///
/// Must be called at the same transcript position as the verifier's
/// [`flock_core::verifier::verify_claims_ligerito`].
pub(crate) fn open_claims_with_precomputed_ligerito<Ch: Challenger>(
    z_packed: Vec<F128>,
    prover_data: &ProverData,
    commitment: &Commitment,
    claims: &[ZClaim],
    precomputed_s_hat_v: &[Option<&[F128]>],
    padding: &PaddingSpec,
    lig_config: &ProverConfig,
    opening_grinding: OpeningGrinding,
    challenger: &mut Ch,
) -> BatchOpeningProofLigerito {
    let x_fulls: Vec<Vec<F128>> = claims
        .iter()
        .map(|c| quirky_x_outer_full(&c.point))
        .collect();
    let x_refs: Vec<&[F128]> = x_fulls.iter().map(|v| v.as_slice()).collect();
    open_batch_mixed_ligerito_with_precomputed_s_hat_v_and_grinding(
        z_packed,
        prover_data,
        commitment,
        &x_refs,
        precomputed_s_hat_v,
        &[],
        padding,
        lig_config,
        opening_grinding,
        challenger,
    )
}

/// Run the full R1CS proof on an F_{2^128}-packed witness.
///
/// The witness is in the canonical packed form (polynomial basis: bit `r` of
/// `z_packed[i]` = logical bit `i·128 + r`), length `2^(m - 7)`. The prover
/// never unpacks; downstream R1CS/zerocheck/lincheck/PCS all consume packed
/// representations.
///
/// Returns the proof bundle, the witness commitment, and the two claims (which
/// the verifier needs to know to check the openings).
///
/// This two-claim backend requires identity `C`. General-`C` relations need
/// the deferred backend that routes the C claim through lincheck.
pub fn prove_ligerito<Ch: Challenger>(
    r1cs: &BlockR1cs,
    z_packed: Vec<F128>,
    pcs_params: &PcsParams,
    challenger: &mut Ch,
) -> (R1csProofLigerito, Commitment, R1csClaim) {
    refuse_zk_single_table(pcs_params);
    assert_eq!(
        r1cs.layout,
        WitnessLayout::RowMajor,
        "the generic matrix-driven provers assume the row-major layout \
         (block-diagonal apply + lincheck stripe packing); batch-major \
         setups must use the per-hash prove_fast paths"
    );
    assert!(
        r1cs.c0_is_identity(),
        "prove_ligerito currently requires identity C"
    );
    assert_eq!(z_packed.len(), 1usize << (r1cs.m - 7));
    assert_eq!(pcs_params.m, r1cs.m);

    let lig_config = pcs_params
        .ligerito_prover_config()
        .expect("Ligerito default config; bump m for tiny instances");

    let (commitment, prover_data) = commit(&z_packed, pcs_params);
    bind_statement(challenger, r1cs, &commitment);

    // a = A·z, b = B·z; c aliases z because C = I.
    let a_packed_f128 = r1cs.apply_a_packed(&z_packed);
    let b_packed_f128 = r1cs.apply_b_packed(&z_packed);
    let cast = |v: &[F128]| -> &[u8] {
        unsafe { from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
    };
    let a_packed: &[u8] = cast(&a_packed_f128);
    let b_packed: &[u8] = cast(&b_packed_f128);
    let c_packed: &[u8] = cast(&z_packed);
    let z_packed_lincheck = pack_z_lincheck_from_packed(&z_packed, r1cs.m, r1cs.k_log);

    let padding = r1cs.padding_spec();
    let (zc_proof, zc_claim, s_hat_v_c) = prove_packed_padded_capture_s_hat_v_c_with_grinding(
        a_packed,
        b_packed,
        c_packed,
        r1cs.m,
        &padding,
        pcs_params.zerocheck_grinding(),
        challenger,
    );

    let x_ab =
        r1cs.x_ab_from_multilinear_values(SkipPoint::Phi8(zc_claim.z), &zc_claim.mlv_challenges);

    let lc_circuit = SparseMatrixCircuit::new(&r1cs.a_0, &r1cs.b_0).with_const_pin(r1cs.const_pin);
    let (lc_proof, lc_claim, z_vec_pre) = prove_padded_capture_z_vec_with_grinding(
        &z_packed_lincheck,
        r1cs.m,
        r1cs.k_log,
        r1cs.k_skip,
        r1cs.useful_bits,
        &lc_circuit,
        &x_ab,
        pcs_params.lincheck_grinding(),
        challenger,
    );

    let ab = ZClaim {
        point: r1cs.ab_claim_point(lc_claim.r_inner_skip, &lc_claim.r_inner_rest, &x_ab.x_outer),
        value: lc_claim.w,
    };
    let c = ZClaim {
        point: r1cs.c_claim_point(SkipPoint::Phi8(zc_claim.z), &zc_claim.r_rest),
        value: zc_claim.c_eval,
    };

    let s_hat_v_ab = if r1cs.k_log >= LOG_PACKING {
        Some(s_hat_v_from_z_vec(&z_vec_pre, &lc_claim.r_inner_rest[1..]))
    } else {
        None
    };
    let pre_ab: Option<&[F128]> = s_hat_v_ab.as_deref();
    let pre_c: Option<&[F128]> = Some(s_hat_v_c.as_slice());
    let pcs_open = open_claims_with_precomputed_ligerito(
        z_packed,
        &prover_data,
        &commitment,
        &[ab.clone(), c.clone()],
        &[pre_ab, pre_c],
        &padding,
        &lig_config,
        pcs_params.opening_grinding(),
        challenger,
    );

    let proof = R1csProofLigerito {
        zerocheck: zc_proof,
        lincheck: lc_proof,
        pcs_open,
    };
    let claim = R1csClaim { ab, c };
    (proof, commitment, claim)
}

/// Shared `prove_fast` pipeline for the monolithic hash R1CS modules. Takes
/// the four packed buffers produced by the per-hash
/// `generate_witness_with_ab_packed_and_lincheck` and runs commit → zerocheck
/// → lincheck → PCS-open. Uses the c-aliasing trick (`C = I` → `c == z`
/// byte-for-byte). Used by per-hash modules' `prove_fast_ligerito` methods.
pub fn prove_fast_ligerito_from_witness<Ch: Challenger>(
    r1cs: &BlockR1cs,
    pcs_params: &PcsParams,
    z_packed: Vec<F128>,
    a_packed_f128: Vec<F128>,
    b_packed_f128: Vec<F128>,
    z_packed_lincheck: Vec<u8>,
    lincheck_circuit: &dyn LincheckCircuit,
    prefaulted_codeword: Option<Vec<F128>>,
    challenger: &mut Ch,
) -> (R1csProofLigerito, Commitment, R1csClaim) {
    let lig_config = pcs_params
        .ligerito_prover_config()
        .expect("Ligerito default config; bump m for tiny instances");

    let ProveCore {
        zc_proof,
        lc_proof,
        ab,
        c,
        commitment,
        prover_data,
        z_packed,
        s_hat_v_ab,
        s_hat_v_c,
    } = prove_fast_core_with_codeword(
        r1cs,
        pcs_params,
        z_packed,
        a_packed_f128,
        b_packed_f128,
        z_packed_lincheck,
        lincheck_circuit,
        prefaulted_codeword,
        challenger,
    );

    let padding = r1cs.padding_spec();
    let pre_ab: Option<&[F128]> = s_hat_v_ab.as_deref();
    let pre_c: Option<&[F128]> = Some(s_hat_v_c.as_slice());
    let pcs_open = open_claims_with_precomputed_ligerito(
        z_packed,
        &prover_data,
        &commitment,
        &[ab.clone(), c.clone()],
        &[pre_ab, pre_c],
        &padding,
        &lig_config,
        pcs_params.opening_grinding(),
        challenger,
    );

    let proof = R1csProofLigerito {
        zerocheck: zc_proof,
        lincheck: lc_proof,
        pcs_open,
    };
    let claim = R1csClaim { ab, c };
    (proof, commitment, claim)
}

/// One slot's prover inputs for the union prove entry: where the slot's
/// packed witness comes from, plus its lincheck circuit. One per registry
/// type, in slot order.
pub struct UnionSlotProverInput<'a> {
    source: UnionSlotWitnessSource<'a>,
    /// The slot's lincheck circuit (e.g. `BlockR1cs::csc_lincheck_circuit`).
    pub lincheck_circuit: &'a dyn LincheckCircuit,
}

/// An in-place slot generator that can be run again.
type ReplayGenerator<'a> = Box<dyn Fn(SlotWitnessDest<'_>) -> Vec<u8> + Send + Sync + 'a>;

/// How a slot's packed witness reaches the padded union buffers.
enum UnionSlotWitnessSource<'a> {
    /// Already generated into the slot's own buffers — the union assembly
    /// COPIES them to the slot's aligned block.
    Prebuilt {
        witness: SlotWitness,
        z_lincheck: Vec<u8>,
    },
    /// Generated in place: the closure is handed the slot's block of the
    /// union buffers and writes it directly, returning the lincheck stripe.
    /// No copy — see [`flock_core::union::SlotWitnessDest`].
    InPlace(Box<dyn FnOnce(SlotWitnessDest<'_>) -> Vec<u8> + Send + 'a>),
    /// As `InPlace`, by a generator that may run twice (see
    /// [`UnionSlotProverInput::in_place_replayable`]).
    Replay(ReplayGenerator<'a>),
    /// An ELEMENT slot: the closure writes the slot's committed element words
    /// into the `z` view and `element_r1cs::union::fill_slot` derives `a`/`b`
    /// from them by sparse gather. There is no lincheck stripe — the element
    /// lincheck folds the committed region itself.
    Element {
        ty: Arc<ElementTableType>,
        generate: Box<dyn FnOnce(&mut [F128]) + Send + 'a>,
    },
}

/// One ELEMENT slot's prover input: a closure that writes the slot's committed
/// element words. One per registry element type, in slot order.
///
/// **Contract** (same as [`flock_core::union::SlotWitnessDest`]): the closure
/// must write EVERY word of its `2^{ν+κ}`-word block — real rows from the
/// generator, dummy rows `[n_t, 2^ν)` and padding columns as zeros. The block
/// comes from the recycled scratch pool and starts out holding stale data. The
/// element PIOP sums over the WHOLE region, so a stale word is not merely
/// uncommitted, it would break the zerocheck.
pub struct UnionElementSlotInput<'a> {
    generate: Box<dyn FnOnce(&mut [F128]) + Send + 'a>,
}

impl<'a> UnionElementSlotInput<'a> {
    /// `generate` receives the slot's `2^{ν+κ}`-word block in the BatchMajor,
    /// rows-low layout the element class fixes: word `(c << ν) + row` is
    /// (column `c`, row `row`).
    pub fn new(generate: impl FnOnce(&mut [F128]) + Send + 'a) -> Self {
        Self {
            generate: Box::new(generate),
        }
    }
}

impl<'a> UnionSlotProverInput<'a> {
    /// Wrap one slot's driver output — the `(z, a, b, stripe)` tuple of the
    /// existing batch-major witness generators (e.g.
    /// `blake3::generate_witness_batch_major`) — plus its lincheck circuit.
    ///
    /// The witness is copied into the union buffers. Prefer
    /// [`Self::in_place`] on the hot path: at `M = 30` the scatter this
    /// incurs is ~10 ms of pure memory traffic.
    pub fn new(
        (z_packed, a_packed, b_packed, z_lincheck): (Vec<F128>, Vec<F128>, Vec<F128>, Vec<u8>),
        lincheck_circuit: &'a dyn LincheckCircuit,
    ) -> Self {
        Self {
            source: UnionSlotWitnessSource::Prebuilt {
                witness: SlotWitness {
                    z_packed,
                    a_packed,
                    b_packed,
                },
                z_lincheck,
            },
            lincheck_circuit,
        }
    }

    /// Generate this slot's witness DIRECTLY into the union buffers — the
    /// copy-free assembly path. `generate` receives the slot's aligned
    /// `2^{m_t−7}`-word block of `z`, `a`, `b` and must write every word of
    /// it (the `*_into` drivers do), returning the lincheck stripe:
    ///
    /// ```ignore
    /// UnionSlotProverInput::in_place(
    ///     |dst| blake3::generate_witness_batch_major_partial_into(blocks, nu, dst),
    ///     circuit,
    /// )
    /// ```
    ///
    /// Produces the same padded buffers as [`Self::new`] on the same witness
    /// — a slot's BatchMajor layout IS its aligned union sub-block — so the
    /// proof is byte-identical, only the copy is gone.
    pub fn in_place(
        generate: impl FnOnce(SlotWitnessDest<'_>) -> Vec<u8> + Send + 'a,
        lincheck_circuit: &'a dyn LincheckCircuit,
    ) -> Self {
        Self {
            source: UnionSlotWitnessSource::InPlace(Box::new(generate)),
            lincheck_circuit,
        }
    }

    /// [`Self::in_place`] with a generator the prover may run twice.
    ///
    /// Contract beyond [`Self::in_place`]: `generate` is deterministic, and
    /// when the destination's `a` and `b` are EMPTY it writes only `z` and
    /// returns the stripe, leaving `A·z` and `B·z` unwritten. From low-memory
    /// level 2 on the prover uses this to keep `A·z` and `B·z` out of memory
    /// while the commitment is computed: the first run fills `z` alone, and a
    /// second run after the commit fills all three buffers (rewriting `z`
    /// with the same words) and supplies the stripe. Otherwise the generator
    /// runs once, exactly as with [`Self::in_place`]. The proof is the same.
    pub fn in_place_replayable(
        generate: impl Fn(SlotWitnessDest<'_>) -> Vec<u8> + Send + Sync + 'a,
        lincheck_circuit: &'a dyn LincheckCircuit,
    ) -> Self {
        Self {
            source: UnionSlotWitnessSource::Replay(Box::new(generate)),
            lincheck_circuit,
        }
    }
}

/// Build the padded union witness buffers from the per-slot sources,
/// returning them with each slot's lincheck stripe (in slot order).
///
/// All-prebuilt input takes the existing [`flock_core::union::UnionInstance::
/// assemble_witness`] path (single-slot passthrough included). Otherwise the
/// buffers are allocated once and each slot is materialized into its own
/// aligned block — generated there directly for in-place slots, copied there
/// for prebuilt ones. Either way the result is the same padded buffer.
///
/// Element slots always take the in-place path (their `z` block is generated
/// there and `a`/`b` derived from it by sparse gather), so the all-prebuilt
/// fast path below only ever sees a boolean-only registry. The returned stripe
/// vector has one entry per slot, EMPTY for element slots — the element
/// lincheck folds the committed region directly and has no stripe.
///
/// `free_words` go into the free region of `z` last
/// ([`UnionInstance::place_free_words`]). The free subcube lies outside every
/// slot block, so each buffer mode already left it as its dropped words
/// require (zeroed, all-zero, or unread), and `a`/`b` keep it untouched: no
/// relation reads a free word.
fn build_union_witness<'a>(
    union: &UnionInstance<'_>,
    sources: Vec<UnionSlotWitnessSource<'a>>,
    free_words: &[F128],
    padding_unread: bool,
    defer_ab: bool,
) -> (
    Vec<F128>,
    Vec<F128>,
    Vec<F128>,
    Vec<Vec<u8>>,
    WitnessBufMode,
    DeferredAb<'a>,
) {
    assert_eq!(
        sources.len(),
        union.registry().num_types(),
        "need one prover input per registry type"
    );
    if sources
        .iter()
        .all(|s| matches!(s, UnionSlotWitnessSource::Prebuilt { .. }))
    {
        let mut witnesses = Vec::with_capacity(sources.len());
        let mut stripes = Vec::with_capacity(sources.len());
        for s in sources {
            match s {
                UnionSlotWitnessSource::Prebuilt {
                    witness,
                    z_lincheck,
                } => {
                    witnesses.push(witness);
                    stripes.push(z_lincheck);
                }
                _ => unreachable!("checked above"),
            }
        }
        let (mut z, a, b) = union.assemble_witness(witnesses);
        union.place_free_words(&mut z, free_words);
        return (
            z,
            a,
            b,
            stripes,
            WitnessBufMode::PooledZeroed,
            DeferredAb::default(),
        );
    }

    let all_replay = defer_ab
        && padding_unread
        && sources
            .iter()
            .all(|s| matches!(s, UnionSlotWitnessSource::Replay(_)));
    let (mut z, mut a, mut b, mode) = if all_replay {
        let (z, mode) = union.take_z_buffer_only();
        (z, Vec::new(), Vec::new(), mode)
    } else {
        union.take_witness_buffers(padding_unread)
    };
    let elide = mode != flock_core::union::WitnessBufMode::PooledZeroed;
    // The dead regions (a/b padding columns, lincheck stripe tail) are read
    // by nobody on the merged pipeline: the
    // boolean zerocheck is run-list gated on BOTH flavors (Dead blocks
    // skipped, Partial cleansed) and the lincheck is count-proportional. This
    // is the `padding_unread` predicate MINUS its identity-compaction clause,
    // which exists only because `q` aliases the COMMITTED `z` buffer — an
    // argument that says nothing about `a`/`b`. Element registries are
    // excluded for the same reason they are there: their `a`/`b` are derived
    // by gather rather than run-list gated.
    let dead_padding_unread = !union.has_element()
        && union.m_total() - union.n_log() >= pcs::LOG_PACKING
        && union.zerocheck_reads_exact();
    let nu = union.n_log();
    // Live-only element `pa`/`pb` derivation: when the region zerocheck will
    // take its sparse arm, dead rows of `a`/`b` are unread everywhere (their
    // values are substituted analytically), so the gather skips them — the
    // same pay-per-live discipline the boolean side's run-lists apply. Gated
    // by the zerocheck's OWN predicate so the two cannot drift.
    let elem_live = union.has_element() && dead_rows_unread(union);
    // Slots are disjoint blocks of the buffers, so their drivers run
    // concurrently: a registry of many small slots would otherwise leave
    // most cores idle while each small driver runs.
    // Deferring needs buffers whose unwritten words nobody reads before the
    // second run (the dirty pooled mode).
    let defer_ab = defer_ab && mode == WitnessBufMode::PooledDirty;
    // Per-slot driver wall times (`PCS_TRACE`): the slots run concurrently,
    // so the longest one bounds the phase.
    let slot_trace = var("PCS_TRACE").is_ok();
    let slot_times = std::sync::Mutex::new(Vec::new());
    struct SlotTimer<'m>(Option<Instant>, usize, &'m std::sync::Mutex<Vec<(usize, f64)>>);
    impl Drop for SlotTimer<'_> {
        fn drop(&mut self) {
            if let Some(t) = self.0 {
                let ms = t.elapsed().as_secs_f64() * 1e3;
                self.2.lock().unwrap().push((self.1, ms));
            }
        }
    }
    let t_slots = Instant::now();
    let (stripes, replays): (Vec<Vec<u8>>, Vec<Option<ReplayGenerator<'a>>>) = union
        .slot_dests(&mut z, &mut a, &mut b, elide, dead_padding_unread)
        .into_par_iter()
        .zip(sources)
        .enumerate()
        .map(|(i, (dst, source))| {
            let t_slot = slot_trace.then(Instant::now);
            let _report = SlotTimer(t_slot, i, &slot_times);
            let stripe = match source {
            UnionSlotWitnessSource::Replay(generate) if defer_ab => {
                // First run: `z` only. Its stripe is produced again by the
                // second run, so it is not kept through the commit.
                let SlotWitnessDest {
                    z,
                    elide_padding_writes,
                    dead_padding_unread,
                    ..
                } = dst;
                give_u8(generate(SlotWitnessDest {
                    z,
                    a: &mut [],
                    b: &mut [],
                    elide_padding_writes,
                    dead_padding_unread,
                }));
                return (Vec::new(), Some(generate));
            }
            UnionSlotWitnessSource::Replay(generate) => generate(dst),
            UnionSlotWitnessSource::InPlace(generate) => generate(dst),
            UnionSlotWitnessSource::Prebuilt {
                witness,
                z_lincheck,
            } => {
                dst.z.copy_from_slice(&witness.z_packed);
                dst.a.copy_from_slice(&witness.a_packed);
                dst.b.copy_from_slice(&witness.b_packed);
                z_lincheck
            }
            UnionSlotWitnessSource::Element { ty, generate } => {
                let live = elem_live.then(|| union.counts()[i]);
                fill_slot(&ty, nu, live, dst.z, dst.a, dst.b, generate);
                Vec::new()
            }
            };
            (stripe, None)
        })
        .unzip();
    if slot_trace {
        let mut times = slot_times.into_inner().unwrap();
        times.sort_by(|a, b| b.1.total_cmp(&a.1));
        let list: Vec<String> = times
            .iter()
            .take(8)
            .map(|(i, ms)| format!("{i}:{ms:.1}"))
            .collect();
        eprintln!(
            "  [prove_union]   witgen slot drivers: wall {:.2} ms, {} slots, longest (slot:ms) {}",
            t_slots.elapsed().as_secs_f64() * 1e3,
            times.len(),
            list.join(" ")
        );
    }
    union.place_free_words(&mut z, free_words);
    let deferred = DeferredAb {
        replays,
        elide,
        dead_padding_unread,
        alloc_ab: all_replay,
    };
    (z, a, b, stripes, mode, deferred)
}

/// The slots whose `A·z`, `B·z` and stripe are still to be generated after
/// [`build_union_witness`] (one entry per slot, `None` for a slot that is
/// complete), with the destination flags of the first run.
#[derive(Default)]
struct DeferredAb<'a> {
    replays: Vec<Option<ReplayGenerator<'a>>>,
    elide: bool,
    dead_padding_unread: bool,
    alloc_ab: bool,
}

impl DeferredAb<'_> {
    /// Run the deferred generators over the full destinations and return
    /// each one's stripe (by slot index).
    fn run(
        self,
        union: &UnionInstance<'_>,
        z: &mut [F128],
        a: &mut Vec<F128>,
        b: &mut Vec<F128>,
    ) -> Vec<(usize, Vec<u8>)> {
        if self.replays.iter().all(Option::is_none) {
            return Vec::new();
        }
        if self.alloc_ab {
            (*a, *b) = union.take_ab_buffers();
        }
        union
            .slot_dests(z, a, b, self.elide, self.dead_padding_unread)
            .into_par_iter()
            .zip(self.replays)
            .enumerate()
            .filter_map(|(i, (dst, replay))| replay.map(|generate| (i, generate(dst))))
            .collect()
    }
}

/// Statement-binding selector for the union prove path. Private: the public
/// entries below fix the variant.
enum UnionProveBinding<'a> {
    /// The protocol binding: `flock-mixed-v1` over the registry digest, the
    /// counts vector, and the commitment root
    /// ([`flock_core::union::UnionInstance::bind_statement`]).
    Mixed,
    /// The circuit binding: [`UnionProveBinding::Mixed`] plus the circuit
    /// digest and the public words, and the wiring GKR after the class PIOPs.
    Circuit(CircuitProverInput<'a>),
}

/// A circuit's prover input: the circuit (whose gate counts must be the
/// union's declared counts) and its public words, in public-segment order.
#[derive(Clone, Copy)]
struct CircuitProverInput<'a> {
    circuit: &'a Circuit,
    public: &'a [F128],
}

/// The **circuit** prove entry over the MERGED transport — the production
/// shape (and, since the jagged transport's removal, the only one): the
/// class PIOPs, the wiring argument, and one merged opening carrying the
/// class claims AND the wiring's gather claims (packed-direct, the same
/// intake the element class's claims use).
///
/// Fiat–Shamir order: commit → `bind_statement_circuit` (statement +
/// circuit digest + public words) → boolean τ/ZC/LC → element τ'/ZC/α'/LC →
/// wiring GKR (α, β at its entry) → gather values observed → γ-batched
/// opening.
///
/// Verify with [`flock_core::verifier::verify_ligerito_union_circuit`].
#[allow(clippy::too_many_arguments)]
pub fn prove_fast_ligerito_union_circuit<Ch: Challenger>(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    public: &[F128],
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    element_slots: Vec<UnionElementSlotInput<'_>>,
    challenger: &mut Ch,
) -> (R1csProofCircuitMerged, Commitment, UnionClassClaims) {
    prove_fast_ligerito_union_circuit_with_free(
        union,
        circuit,
        public,
        pcs_params,
        slots,
        element_slots,
        &[],
        challenger,
    )
}

/// [`prove_fast_ligerito_union_circuit`] over a registry with a free region
/// ([`flock_core::schedule::FreeRegion`]): `free_words` holds one word per
/// free word, in the region's column-major order
/// ([`flock_core::union::UnionInstance::free_word_range`]), and is committed
/// with the witness. No PIOP, cell or gather reads it. Verify with
/// [`flock_core::verifier::verify_ligerito_union_circuit`].
///
/// `free_words.len()` must equal the union's free word count; an empty slice
/// on a registry without a free region is
/// [`prove_fast_ligerito_union_circuit`] byte for byte.
#[allow(clippy::too_many_arguments)]
pub fn prove_fast_ligerito_union_circuit_with_free<Ch: Challenger>(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    public: &[F128],
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    element_slots: Vec<UnionElementSlotInput<'_>>,
    free_words: &[F128],
    challenger: &mut Ch,
) -> (R1csProofCircuitMerged, Commitment, UnionClassClaims) {
    prove_fast_ligerito_union_circuit_with_pad_claim(
        union,
        circuit,
        public,
        pcs_params,
        slots,
        element_slots,
        free_words,
        &SparseClaim::default(),
        challenger,
    )
}

/// [`prove_fast_ligerito_union_circuit_with_free`] whose merged opening also
/// proves the pad claim `pad_claim`: a sparse linear claim `Σ λ_j·h_j = c*`
/// on the free words `h` (entries indexed by free-region offset, see
/// [`flock_core::zk::dense_pad_claim`]). The claim joins the opening's
/// batched sum-check; the proof format is unchanged. The verifier must hold
/// the same claim before the opening starts. Verify with
/// [`flock_core::verifier::verify_ligerito_union_circuit_with_pad_claim`].
///
/// With an empty claim this is [`prove_fast_ligerito_union_circuit_with_free`]
/// byte for byte. Panics if an offset lies beyond the free region. A false
/// claim yields a proof that does not verify.
#[allow(clippy::too_many_arguments)]
pub fn prove_fast_ligerito_union_circuit_with_pad_claim<Ch: Challenger>(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    public: &[F128],
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    element_slots: Vec<UnionElementSlotInput<'_>>,
    free_words: &[F128],
    pad_claim: &SparseClaim,
    challenger: &mut Ch,
) -> (R1csProofCircuitMerged, Commitment, UnionClassClaims) {
    assert!(
        circuit.check_instance(union),
        "the circuit and the union instance must be the same statement \
         (same registry, and the circuit's gate counts ARE the union's counts)"
    );
    assert!(
        circuit.check_public(public),
        "the public segment must have the circuit's declared length and fixed constants"
    );
    let (out, commitment) = prove_union_with_binding(
        union,
        UnionProveBinding::Circuit(CircuitProverInput { circuit, public }),
        pcs_params,
        slots,
        element_slots,
        free_words,
        pad_claim,
        challenger,
    );
    let UnionProveOutput {
        boolean,
        element,
        wiring,
        pcs_open,
        zk: _,
    } = out;
    let pcs_open = pcs_open.expect("the clear entries make the clear opening");
    let (bool_proof, bool_claim) = match boolean {
        Some((p, c)) => (Some(p.expect_rs()), Some(c)),
        None => (None, None),
    };
    let (el_proof, el_claim) = match element {
        Some((p, c)) => (Some(p), Some(c)),
        None => (None, None),
    };
    (
        R1csProofCircuitMerged {
            boolean: bool_proof,
            element: el_proof,
            wiring: wiring.expect("the circuit binding runs the wiring argument"),
            pcs_open,
        },
        commitment,
        UnionClassClaims {
            boolean: bool_claim,
            element: el_claim,
        },
    )
}

/// The stage-one zero-knowledge circuit proof: the Boolean zerocheck, the
/// union lincheck and the wiring argument (with its tuple or bit bus) send
/// every witness-dependent message except the grand-product roots one-time
/// padded with words of the registry's free region, every product of two
/// padded messages is discharged by the triple check, and the merged opening
/// additionally proves the sparse claim on those words that the verifier's
/// affine replays and the triple check reduce to (the padded gather claims
/// carry their pad words). The free region is filled with fresh
/// randomness (`/dev/urandom`, expanded with BLAKE3) before the triple words
/// are derived. Verify with
/// [`flock_core::verifier::verify_ligerito_union_circuit_zk_stage1`].
///
/// **Not yet zero knowledge end to end**: `s_hat_v`, the grand-product
/// roots (uniform only with the mask table's blinding words), the element
/// messages, the merged sum-check and the Ligerito opening are still in the
/// clear (see [`flock_core::verifier::zk_stage1`]).
///
/// Refuses (panics) unless `pcs_params.zk` is set, the registry has a
/// Boolean table, and its free region holds the pad tape
/// ([`flock_core::verifier::zk_stage1::stage1_free_region`] sizes one).
/// Requires a cloneable transcript: the prover replays its own padded
/// messages on a copy.
#[allow(clippy::too_many_arguments)]
pub fn prove_fast_ligerito_union_circuit_zk_stage1<Ch: Challenger + Clone>(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    public: &[F128],
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    element_slots: Vec<UnionElementSlotInput<'_>>,
    challenger: &mut Ch,
) -> (R1csProofCircuitMergedZkStage1, Commitment, UnionClassClaims) {
    let _wipe = flock_core::scratch::ZkScratchGuard::enter();
    let tape = stage1_tape(union, circuit);
    assert_free_region_holds_tape(union, &tape);
    let mut free_words = ZkRandomness::fresh().free_region_words(union.free_word_count());
    stage1_derive_triple_words(union, circuit, &mut free_words)
        .expect("the free region holds the stage-one triple words");
    let (proof, commitment, claims, record) = zk_stage1_with_free_words(
        union,
        circuit,
        public,
        pcs_params,
        slots,
        element_slots,
        &free_words,
        challenger,
    );
    assert!(
        record.pad_claim.holds(|i| free_words[i.0]),
        "the honest free region satisfies the batched pad claim"
    );
    (proof, commitment, claims)
}

/// [`prove_fast_ligerito_union_circuit_zk_stage1`] with the free-region
/// contents given by the caller (one word per free word, the region's
/// column-major order; the pads and then the triple words are its first
/// words). The words are committed exactly as given: an honest proof needs
/// the triple words derived first
/// ([`flock_core::verifier::zk_stage1::stage1_derive_triple_words`]). For
/// tests that need chosen pads (all zero, coupled across two witnesses, or a
/// deliberately false triple). Real proofs must use uniform words that are
/// never reused.
///
/// Also returns the prover's record: the tape, its unpadded messages, the
/// constraints, the triple challenges and the batched pad claim.
///
/// Compiled only into tests and with the `zk-test-aids` feature: chosen pads
/// are a test aid.
#[cfg(any(test, feature = "zk-test-aids"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_fast_ligerito_union_circuit_zk_stage1_with_free_words<Ch: Challenger + Clone>(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    public: &[F128],
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    element_slots: Vec<UnionElementSlotInput<'_>>,
    free_words: &[F128],
    challenger: &mut Ch,
) -> (
    R1csProofCircuitMergedZkStage1,
    Commitment,
    UnionClassClaims,
    ZkStage1Record,
) {
    zk_stage1_with_free_words(
        union,
        circuit,
        public,
        pcs_params,
        slots,
        element_slots,
        free_words,
        challenger,
    )
}

#[allow(clippy::too_many_arguments)]
fn zk_stage1_with_free_words<Ch: Challenger + Clone>(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    public: &[F128],
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    element_slots: Vec<UnionElementSlotInput<'_>>,
    free_words: &[F128],
    challenger: &mut Ch,
) -> (
    R1csProofCircuitMergedZkStage1,
    Commitment,
    UnionClassClaims,
    ZkStage1Record,
) {
    let _wipe = flock_core::scratch::ZkScratchGuard::enter();
    assert!(
        pcs_params.zk,
        "the stage-one zero-knowledge entry requires PcsParams::zk"
    );
    assert!(
        circuit.check_instance(union),
        "the circuit and the union instance must be the same statement \
         (same registry, and the circuit's gate counts ARE the union's counts)"
    );
    assert!(
        circuit.check_public(public),
        "the public segment must have the circuit's declared length and fixed constants"
    );
    let tape = stage1_tape(union, circuit);
    assert_free_region_holds_tape(union, &tape);
    let triples = stage1_triple_slots(union, circuit);
    let ctx = ZkProveCtx {
        tape: &tape,
        triples: &triples,
        clone_challenger: <Ch as Clone>::clone,
        opening: None,
        trace: false,
        skip_wiring_self_check: false,
    };
    let (out, commitment) = prove_union_with_binding_zerocheck(
        union,
        UnionProveBinding::Circuit(CircuitProverInput { circuit, public }),
        BooleanZcKind::Rs,
        pcs_params,
        slots,
        element_slots,
        free_words,
        &SparseClaim::default(),
        Some(ctx),
        challenger,
    );
    let UnionProveOutput {
        boolean,
        element,
        wiring,
        pcs_open,
        zk,
    } = out;
    let pcs_open = pcs_open.expect("the stage-one entries make the clear opening");
    let (bool_proof, bool_claim) = boolean.expect("asserted a Boolean table above");
    let (el_proof, el_claim) = match element {
        Some((p, c)) => (Some(p), Some(c)),
        None => (None, None),
    };
    let tail = zk.expect("zero-knowledge mode produces its tail");
    (
        R1csProofCircuitMergedZkStage1 {
            inner: R1csProofCircuitMerged {
                boolean: Some(bool_proof.expect_rs()),
                element: el_proof,
                wiring: wiring.expect("the circuit binding runs the wiring argument"),
                pcs_open,
            },
            triple_check: tail.triple_check,
        },
        commitment,
        UnionClassClaims {
            boolean: Some(bool_claim),
            element: el_claim,
        },
        tail.record,
    )
}

/// Test aids of a zero-knowledge proof attempt; the default is production
/// behaviour. The fields exist only in tests and with the `zk-test-aids`
/// feature: a production build has no way to keep the prover's private
/// record or to skip its self-check.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ZkAttemptOptions {
    /// Return the prover's private record of the accepted attempt and the
    /// level-0 opening's private values ([`ZkAttempt::level_zero`]).
    #[cfg(any(test, feature = "zk-test-aids"))]
    pub trace: bool,
    /// Emit the proof even when the prover's own replay of its padded wiring
    /// messages fails (an unbalanced bus), instead of panicking, so that the
    /// verifier's rejection can be tested. The bus claim's tie is then left
    /// out of the batched constraints.
    #[cfg(any(test, feature = "zk-test-aids"))]
    pub skip_wiring_self_check: bool,
}

impl ZkAttemptOptions {
    /// Whether the attempt keeps its private record (always false in a
    /// production build).
    pub(crate) fn tracing(&self) -> bool {
        #[cfg(any(test, feature = "zk-test-aids"))]
        return self.trace;
        #[cfg(not(any(test, feature = "zk-test-aids")))]
        false
    }

    /// Whether the attempt skips its wiring self-check (always false in a
    /// production build).
    pub(crate) fn skipping_wiring_self_check(&self) -> bool {
        #[cfg(any(test, feature = "zk-test-aids"))]
        return self.skip_wiring_self_check;
        #[cfg(not(any(test, feature = "zk-test-aids")))]
        false
    }
}

/// One attempt of the zero-knowledge circuit proof and what the prover
/// knows about it.
#[derive(Debug)]
pub struct ZkAttempt {
    pub proof: R1csProofCircuitZk,
    pub commitment: Commitment,
    /// The claims; the values are the public values derived from `s_hat_v`.
    pub claims: UnionClassClaims,
    /// The padded layer's record (never sent): tape, unpadded messages,
    /// triples, `ε`, `χ`, constraints, pad claim.
    pub record: ZkStage1Record,
    /// The merged opening's masked claim `V·q̂(ρ) + ⟨λ², h²⟩ = c**`.
    pub merged_claim: MaskedEvalClaim,
    /// The level-0 opening's private values, with
    /// [`ZkAttemptOptions::trace`] only.
    pub level_zero: Option<LevelZeroZkTrace>,
    /// A bit bus's claim point (the third ring-switched claim), public.
    pub bus_point: Option<QuirkyPoint>,
}

/// One attempt of the zero-knowledge union circuit proof: every free-region
/// word, the level-0 extensions, the mask lanes and the leaf salts come from
/// `rand` (the mask-table rows are part of `slots`, and must come from the
/// same instance); the padded PIOP layer, the close over the ring-switching
/// vectors and the triple check, then the zero-knowledge merged opening with
/// the masked level-0 opening. Verify with
/// [`flock_core::verifier::verify_ligerito_union_circuit_zk`].
///
/// The attempt never returns a proof whose sent values are not masked:
/// it returns `Err` (the caller restarts with fresh randomness) when a
/// level-0 challenge is zero, when a grand product is zero (a blinding leaf
/// cancelled), or when the bit-mask words `rank_words` fail the rank test
/// at the attempt's ring-switched claim points (then `s_hat_v` would not be
/// uniform). Reachable only through `flock_prover::zk::prove_zk`, which
/// also checks the mask table.
///
/// Panics if the statement is not supported in zero-knowledge mode (see
/// [`flock_core::verifier::zk::check_zk_statement`]) or if the AB claim's
/// ring-switching vector is not precomputed (Boolean region of fewer than
/// `2^(ν + 7)` words).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_fast_ligerito_union_circuit_zk_attempt<Ch: Challenger + Clone>(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    public: &[F128],
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    rand: &ZkRandomness,
    rank_words: &[usize],
    options: ZkAttemptOptions,
    challenger: &mut Ch,
) -> Result<ZkAttempt, RestartCause> {
    let _wipe = flock_core::scratch::ZkScratchGuard::enter();
    // Phase lines of what the attempt does around the prover's body.
    let trace = var("PCS_TRACE").is_ok();
    let t_pre = Instant::now();
    if let Err(e) = check_zk_statement(union, circuit, pcs_params) {
        panic!("not a zero-knowledge statement: {e:?}");
    }
    assert!(
        union.m_bool() - union.n_log() >= LOG_PACKING,
        "zero-knowledge mode needs the AB ring-switching vector precomputed"
    );
    assert!(
        circuit.check_instance(union) && circuit.check_public(public),
        "the circuit, the union instance and the public words must be one statement"
    );
    let tape = zk_tape(union, circuit);
    let mut free_words = rand.free_region_words(union.free_word_count());
    let triples = zk_derive_triple_words(union, circuit, &mut free_words)
        .expect("the free region holds the triple words");
    let ctx = ZkProveCtx {
        tape: &tape,
        triples: &triples,
        clone_challenger: <Ch as Clone>::clone,
        opening: Some(rand),
        trace: options.tracing(),
        skip_wiring_self_check: options.skipping_wiring_self_check(),
    };
    if trace {
        eprintln!(
            "  [prove_zk] statement checks, pad tape, free words, triples: {:7.2} ms",
            t_pre.elapsed().as_secs_f64() * 1e3
        );
    }
    let (out, commitment) = prove_union_with_binding_zerocheck(
        union,
        UnionProveBinding::Circuit(CircuitProverInput { circuit, public }),
        BooleanZcKind::Rs,
        pcs_params,
        slots,
        Vec::new(),
        &free_words,
        &SparseClaim::default(),
        Some(ctx),
        challenger,
    );
    // The prover's body has returned: its commitment data (the codeword is
    // wiped as it drops) and the level-0 masks are gone.
    let t_post = Instant::now();
    let UnionProveOutput {
        boolean,
        element,
        wiring: _,
        pcs_open,
        zk,
    } = out;
    debug_assert!(element.is_none() && pcs_open.is_none());
    let (bool_proof, bool_claim) = boolean.expect("a Boolean table");
    let tail = zk.expect("zero-knowledge mode produces its tail");
    let opening = tail
        .opening
        .expect("the full zero-knowledge mode runs the zero-knowledge opening");
    // A zero grand product (a leaf `w + α·x + β` or `β + Γ·r` vanished) is
    // rejected by the verifier and leaves the root unblinded: discard the
    // attempt before anything else depends on its replay.
    if tail.zero_product {
        return Err(RestartCause::ZeroProduct);
    }
    if !options.skipping_wiring_self_check() {
        assert!(
            tail.record.pad_claim.holds(|i| free_words[i.0]),
            "the honest free region satisfies the batched pad claim"
        );
    }
    let level_zero = opening.level_zero.map_err(RestartCause::ZeroChallenge)?;
    // The claim values the verifier derives from `s_hat_v` (the prover's
    // true values).
    let attempt = ZkAttempt {
        proof: R1csProofCircuitZk {
            boolean: bool_proof.expect_rs(),
            wiring: tail
                .zk_wiring
                .expect("the full zero-knowledge mode runs the dual wiring argument"),
            triple_check: tail.triple_check,
            opening: opening.proof,
            level_zero,
        },
        commitment,
        claims: UnionClassClaims {
            boolean: Some(bool_claim),
            element: None,
        },
        record: tail.record,
        merged_claim: opening.claim,
        level_zero: opening.trace,
        bus_point: tail.bus_point,
    };
    let ranked = check_bit_mask_rank_of_claims(&crate::zk::claim_points(&attempt), rank_words)
        .map_err(RestartCause::RankDeficient);
    if trace {
        eprintln!(
            "  [prove_zk] pad claim check, proof assembly, rank test: {:7.2} ms",
            t_post.elapsed().as_secs_f64() * 1e3
        );
    }
    ranked?;
    Ok(attempt)
}

fn assert_free_region_holds_tape(union: &UnionInstance<'_>, tape: &PadTape) {
    assert!(
        union.free_word_count() >= tape.end(),
        "the free region ({} words) must hold the pad tape ({} words)",
        union.free_word_count(),
        tape.end()
    );
}

/// What the stage-one zero-knowledge prover records besides the proof. For
/// tests and diagnostics; never sent. Its unpadded messages are functions of
/// the witness: they are overwritten when the record drops
/// ([`Self::wipe_unmasked`]).
#[derive(Clone, Debug)]
pub struct ZkStage1Record {
    /// The pad tape (free-region offsets of every pad).
    pub tape: PadTape,
    /// The zerocheck's messages before padding.
    pub zerocheck_unmasked: ZerocheckProof,
    /// The lincheck's messages before padding, in pad order.
    pub lincheck_unmasked: Vec<F128>,
    /// The wiring argument's messages before padding, in pad order (the
    /// wiring chain), and the pad of each of its packed-direct claims.
    pub wiring: WiringZkRecord,
    /// The triple slots, in product order.
    pub triples: Vec<TripleSlot>,
    /// The triple challenge `ε`.
    pub eps: F128,
    /// The batching challenge `χ`.
    pub chi: F128,
    /// Every batched constraint, in batching order (the padded Boolean
    /// pair's, the wiring's, the claim ties, then the triple check's).
    pub constraints: ConstraintCollector,
    /// The batched pad claim the opening proved (free-region offsets).
    pub pad_claim: SparseClaim,
}

impl ZkStage1Record {
    /// Overwrite every unpadded message with zeros (volatile stores, whole
    /// allocations): the zerocheck's and the lincheck's, and the wiring's.
    /// The other fields are public or prover randomness that is wiped
    /// elsewhere. Runs on drop.
    pub fn wipe_unmasked(&mut self) {
        let zc = &mut self.zerocheck_unmasked;
        wipe_vec(&mut zc.round1_ab);
        wipe_vec(&mut zc.round1_c);
        wipe_vec(&mut zc.multilinear_rounds);
        for x in [
            &mut zc.final_a_eval,
            &mut zc.final_b_eval,
            &mut zc.final_c_eval,
        ] {
            wipe_slice(core::slice::from_mut(x));
        }
        wipe_vec(&mut self.lincheck_unmasked);
        wipe_vec(&mut self.wiring.unmasked);
    }
}

impl Drop for ZkStage1Record {
    fn drop(&mut self) {
        self.wipe_unmasked();
    }
}

/// The zero-knowledge modes' inputs to the shared prove body.
struct ZkProveCtx<'a, Ch> {
    tape: &'a PadTape,
    /// The triple slots the free words were derived for.
    triples: &'a [TripleSlot],
    /// Copies the transcript for the prover's affine replay.
    clone_challenger: fn(&Ch) -> Ch,
    /// The full zero-knowledge mode (masked level-0 commitment, the close
    /// over the ring-switching vectors, the zero-knowledge opening), with the
    /// level-0 randomness from this source; `None` is the stage-one mode.
    opening: Option<&'a ZkRandomness>,
    /// Keep the level-0 opening's private values (a test aid).
    trace: bool,
    /// Emit the proof even if the prover's own replay of its padded wiring
    /// messages fails (a test aid: lets the verifier's rejection of an
    /// unbalanced bus be tested).
    skip_wiring_self_check: bool,
}

impl<Ch> Clone for ZkProveCtx<'_, Ch> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Ch> Copy for ZkProveCtx<'_, Ch> {}

/// The Boolean PIOP's zero-knowledge by-products, carried from the Boolean
/// branch to the close.
struct ZkBooleanOut {
    replay: BooleanReplay,
    zerocheck_unmasked: ZerocheckProof,
    lincheck_unmasked: Vec<F128>,
}

/// The wiring argument's zero-knowledge by-products: the record and the
/// prover's own affine replay of it (`replayed` is false when the replay
/// failed and the test aid of [`ZkProveCtx::skip_wiring_self_check`] let
/// the prover continue).
struct ZkWiringOut {
    dual_proof: Option<WiringProofZk>,
    record: WiringZkRecord,
    replay: WiringReplay,
    replayed: bool,
    /// The replay failed because a grand product is zero.
    zero_product: bool,
}

/// Whether a wiring replay failed only because a grand product (the
/// wiring's or the bus's) is zero.
fn is_zero_product(e: &flock_core::verifier::FlockVerifyError) -> bool {
    use flock_core::{circuit::WiringError, product_gkr::ProductGkrError::ZeroProduct};
    matches!(
        e,
        flock_core::verifier::FlockVerifyError::Wiring(
            WiringError::Gkr(ZeroProduct) | WiringError::BusGkr(ZeroProduct)
        )
    )
}

/// The proof parts and record the zero-knowledge close adds.
struct ZkProveTail {
    triple_check: TripleCheckProof,
    record: ZkStage1Record,
    /// Dual-fingerprint wiring proof (full zero-knowledge mode only).
    zk_wiring: Option<WiringProofZk>,
    /// The wiring replay found a zero grand product: the attempt restarts.
    zero_product: bool,
    /// The zero-knowledge opening (full mode only).
    opening: Option<ZkOpeningOut>,
    /// A bit bus's claim point (ring-switched, third claim).
    bus_point: Option<QuirkyPoint>,
}

/// What the zero-knowledge opening produced.
struct ZkOpeningOut {
    proof: MergedOpenProofZk,
    level_zero: Result<LevelZeroZkOpening, LevelZeroZkRestart>,
    claim: MaskedEvalClaim,
    trace: Option<LevelZeroZkTrace>,
}

/// The single-table entries have no zero-knowledge mode; refuse the flag.
fn refuse_zk_single_table(pcs_params: &PcsParams) {
    assert!(
        !pcs_params.zk,
        "the single-table entries have no zero-knowledge mode"
    );
}

/// Proves a Boolean-only registry with the merged opening transport.
///
/// This wraps [`prove_union_with_binding`] and packages the Boolean subproofs as
/// [`flock_core::proof::R1csProofMergedLigerito`].
///
/// Witness contract: rows `[n_t, 2^nu)` of each slot must be identically
/// zero — the count-derived run-list padding lets the kernels skip them
/// (only sound, and only byte-identical to the dense computation, for
/// honest zeros), the height-`n_t` dense-stack transport DROPS them from
/// the committed stack, and the union lincheck's count-derived const-pin
/// target requires the pin at 0 on every dummy row. Use the per-hash
/// `generate_witness_batch_major_partial` drivers, which honor any
/// `n_t ≤ 2^nu` and zero the remainder; the full-utilization
/// `generate_witness_batch_major` drivers fill padding rows with real dummy
/// invocations (pin = 1) and are only valid here at `n_t = 2^nu`.
pub fn prove_fast_ligerito_union<Ch: Challenger>(
    union: &UnionInstance<'_>,
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    challenger: &mut Ch,
) -> (R1csProofMergedLigerito, Commitment, R1csClaim) {
    // This entry returns `R1csClaim` — structurally boolean-only. Element
    // registries go through the mixed-class entry, whose merged open carries
    // their claims packed-direct.
    assert!(
        !union.has_element(),
        "this entry is boolean-only; element registries go through \
         prove_fast_ligerito_union_mixed_class"
    );
    let (out, commitment) = prove_union_with_binding(
        union,
        UnionProveBinding::Mixed,
        pcs_params,
        slots,
        Vec::new(),
        &[],
        &SparseClaim::default(),
        challenger,
    );
    let (piop, claim) = out.boolean.expect("asserted boolean-only above");
    let piop = piop.expect_rs();
    (
        R1csProofMergedLigerito {
            zerocheck: piop.zerocheck,
            lincheck: piop.lincheck,
            pcs_open: out
                .pcs_open
                .expect("the clear entries make the clear opening"),
        },
        commitment,
        claim,
    )
}

/// Which zerocheck the boolean class runs inside
/// [`prove_union_with_binding_zerocheck`]. The lincheck, claims, and opening are
/// flavor-generic ([`SkipPoint`] carries the difference).
#[derive(Clone, Copy, PartialEq, Eq)]
enum BooleanZcKind {
    /// RS additive-NTT univariate skip (the default).
    Rs,
    /// Genus-95 AG multiplication-code skip. aarch64-only (NEON SLP
    /// kernel); run-list read-exact like the RS flavor — see the padding
    /// contract on `flock_core::proof::BooleanPiopProofAg`.
    #[cfg(target_arch = "aarch64")]
    Ag,
}

/// [`prove_fast_ligerito_union_circuit`] with the **AG-skip** boolean
/// zerocheck — verify with
/// [`flock_core::verifier::verify_ligerito_union_circuit_ag`] (or the
/// `_deferred` twin). Same class PIOP order, wiring argument, and merged
/// opening; only the boolean zerocheck's round 1 differs. The element class
/// may be present (its PIOP is flavor-independent). Run-list read-exact —
/// the padding contract on [`flock_core::proof::BooleanPiopProofAg`] is
/// the owning statement. aarch64-only (the AG round-1 kernel is NEON).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn prove_fast_ligerito_union_circuit_ag<Ch: Challenger>(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    public: &[F128],
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    element_slots: Vec<UnionElementSlotInput<'_>>,
    challenger: &mut Ch,
) -> (R1csProofCircuitMergedAg, Commitment, UnionClassClaims) {
    assert!(
        circuit.check_instance(union),
        "the circuit and the union instance must be the same statement \
         (same registry, and the circuit's gate counts ARE the union's counts)"
    );
    assert!(
        circuit.check_public(public),
        "the public segment must have the circuit's declared length and fixed constants"
    );
    let (out, commitment) = prove_union_with_binding_zerocheck(
        union,
        UnionProveBinding::Circuit(CircuitProverInput { circuit, public }),
        BooleanZcKind::Ag,
        pcs_params,
        slots,
        element_slots,
        &[],
        &SparseClaim::default(),
        None,
        challenger,
    );
    let UnionProveOutput {
        boolean,
        element,
        wiring,
        pcs_open,
        zk: _,
    } = out;
    let pcs_open = pcs_open.expect("the clear entries make the clear opening");
    let (bool_proof, bool_claim) = match boolean {
        Some((p, c)) => {
            let UnionBooleanProof::Ag(p) = p else {
                unreachable!("the Ag flavor produces an Ag boolean proof")
            };
            (Some(p), Some(c))
        }
        None => (None, None),
    };
    let (el_proof, el_claim) = match element {
        Some((p, c)) => (Some(p), Some(c)),
        None => (None, None),
    };
    (
        R1csProofCircuitMergedAg {
            boolean: bool_proof,
            element: el_proof,
            wiring: wiring.expect("the circuit binding runs the wiring argument"),
            pcs_open,
        },
        commitment,
        UnionClassClaims {
            boolean: bool_claim,
            element: el_claim,
        },
    )
}

/// The zerocheck transcript alone, before the lincheck joins it in the
/// closure's assembly step.
enum UnionZcProof {
    Rs(ZerocheckProof),
    #[cfg(target_arch = "aarch64")]
    Ag(AgProof),
}

/// The boolean sub-proof [`prove_union_with_binding_zerocheck`] hands back — the
/// prove-side counterpart of the verifier's `BooleanPiopRef`.
enum UnionBooleanProof {
    Rs(BooleanPiopProof),
    #[cfg(target_arch = "aarch64")]
    Ag(BooleanPiopProofAg),
}

impl UnionBooleanProof {
    fn expect_rs(self) -> BooleanPiopProof {
        match self {
            UnionBooleanProof::Rs(p) => p,
            #[cfg(target_arch = "aarch64")]
            UnionBooleanProof::Ag(_) => {
                unreachable!("an RS-flavor entry received an AG boolean proof")
            }
        }
    }
}

/// [`prove_fast_ligerito_union`] with the **AG-skip** boolean zerocheck —
/// verify with [`flock_core::verifier::verify_ligerito_union_ag`]. Same
/// transport, lincheck, and merged opening; only the zerocheck's round 1
/// differs (the genus-95 AG multiplication code replaces the RS
/// additive-NTT skip, and the claim points ride [`SkipPoint::Ag`]).
///
/// aarch64-only (the AG round-1 kernel is NEON SLP). Run-list read-exact —
/// the padding contract on [`flock_core::proof::BooleanPiopProofAg`] is
/// the owning statement; dirty pooled padding is legal for both flavors.
#[cfg(target_arch = "aarch64")]
pub fn prove_fast_ligerito_union_ag<Ch: Challenger>(
    union: &UnionInstance<'_>,
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    challenger: &mut Ch,
) -> (R1csProofMergedLigeritoAg, Commitment, R1csClaim) {
    assert!(
        !union.has_element(),
        "the AG union route is boolean-only; element registries go through          the RS mixed-class entry"
    );
    let (out, commitment) = prove_union_with_binding_zerocheck(
        union,
        UnionProveBinding::Mixed,
        BooleanZcKind::Ag,
        pcs_params,
        slots,
        Vec::new(),
        &[],
        &SparseClaim::default(),
        None,
        challenger,
    );
    let (piop, claim) = out.boolean.expect("asserted boolean-only above");
    let UnionBooleanProof::Ag(boolean) = piop else {
        unreachable!("the Ag flavor produces an Ag boolean proof")
    };
    (
        R1csProofMergedLigeritoAg {
            boolean,
            pcs_open: out
                .pcs_open
                .expect("the clear entries make the clear opening"),
        },
        commitment,
        claim,
    )
}

/// What [`prove_union_with_binding`] produces: each class's PIOP sub-proof
/// paired with its claims (`None` when the registry has no type of that class),
/// plus the single opening covering all of them.
struct UnionProveOutput {
    boolean: Option<(UnionBooleanProof, R1csClaim)>,
    element: Option<(Proof, Claims)>,
    /// The wiring argument's transcript — `Some` exactly under
    /// [`UnionProveBinding::Circuit`].
    wiring: Option<WiringProof>,
    /// The clear merged opening; `None` exactly when the zero-knowledge
    /// opening ran (its parts are in `zk`).
    pcs_open: Option<MergedOpenProof>,
    /// The stage-one zero-knowledge additions — `Some` exactly in that mode.
    zk: Option<ZkProveTail>,
}

/// Shared body of the union prove entries; `binding` selects the statement
/// binding, everything else is identical.
///
/// Runs the two class PIOPs over their DISJOINT regions in the Fiat–Shamir
/// order documented on [`prove_fast_ligerito_union_mixed_class`],
/// then batches all four claims into one merged opening.
#[allow(clippy::too_many_arguments)]
fn prove_union_with_binding<Ch: Challenger>(
    union: &UnionInstance<'_>,
    binding: UnionProveBinding,
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    element_slots: Vec<UnionElementSlotInput<'_>>,
    free_words: &[F128],
    pad_claim: &SparseClaim,
    challenger: &mut Ch,
) -> (UnionProveOutput, Commitment) {
    prove_union_with_binding_zerocheck(
        union,
        binding,
        BooleanZcKind::Rs,
        pcs_params,
        slots,
        element_slots,
        free_words,
        pad_claim,
        None,
        challenger,
    )
}

/// [`prove_union_with_binding`] with the boolean zerocheck flavor explicit.
/// `free_words` fills the registry's free region (empty when it has none);
/// `pad_claim` is a sparse linear claim on the free words that the merged
/// opening proves alongside the class claims (empty for none). `zk` selects
/// the stage-one zero-knowledge mode (padded zerocheck and lincheck, pad
/// claim derived from their constraints); it must be given exactly when
/// `pcs_params.zk` is set.
#[allow(clippy::too_many_arguments)]
fn prove_union_with_binding_zerocheck<Ch: Challenger>(
    union: &UnionInstance<'_>,
    binding: UnionProveBinding,
    bool_zc: BooleanZcKind,
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    element_slots: Vec<UnionElementSlotInput<'_>>,
    free_words: &[F128],
    pad_claim: &SparseClaim,
    zk: Option<ZkProveCtx<'_, Ch>>,
    challenger: &mut Ch,
) -> (UnionProveOutput, Commitment) {
    // Zero-knowledge mode has its own entry; every other union entry (the
    // AG flavor, the recursion's) refuses the flag instead of producing a
    // clear proof that claims the mode.
    assert_eq!(
        pcs_params.zk,
        zk.is_some(),
        "zero-knowledge mode (PcsParams::zk) is proved only through \
         the zero-knowledge circuit entries"
    );
    if zk.is_some() {
        assert!(
            bool_zc == BooleanZcKind::Rs,
            "the AG zerocheck has no zero-knowledge variant"
        );
        assert!(
            union.num_boolean() > 0,
            "the stage-one zero-knowledge mode needs a Boolean table"
        );
        assert!(
            pad_claim.entries.is_empty() && pad_claim.target.is_zero(),
            "in zero-knowledge mode the pad claim is derived, not supplied"
        );
    }
    // The commitment is to the DENSE stack q (M4): PcsParams.m is the dense
    // variable count; the PIOP and the virtual-opening sumcheck keep the
    // M-variable padded address space.
    assert_eq!(
        pcs_params.m,
        union.dense_m(),
        "PcsParams.m must equal the union's dense_m (committed stack size)"
    );
    assert_eq!(
        slots.len(),
        union.num_boolean(),
        "need one prover input per BOOLEAN registry type"
    );
    assert_eq!(
        element_slots.len(),
        union.num_element(),
        "need one element prover input per ELEMENT registry type"
    );
    assert_eq!(
        free_words.len(),
        union.free_word_count(),
        "need one value per free word (a registry with a free region is \
         proved through a `_with_free` entry)"
    );
    let pad_entries =
        dense_pad_claim(union, pad_claim).expect("the pad claim must lie in the free region");

    let lig_config = pcs_params
        .ligerito_prover_config()
        .expect("Ligerito default config; bump m for tiny instances");

    // Union witness assembly, in slot order (booleans first, then elements —
    // the class-major sort): in-place slots generate straight into the union
    // buffers, prebuilt ones are copied (single slot: zero-copy passthrough),
    // element slots generate their `z` block and derive `a`/`b` from it. The
    // per-slot lincheck stripes come back alongside (empty for element slots).
    let mut sources = Vec::with_capacity(slots.len() + element_slots.len());
    let mut circuits = Vec::with_capacity(slots.len());
    for slot in slots {
        sources.push(slot.source);
        circuits.push(slot.lincheck_circuit);
    }
    for (ty, input) in union.registry().element_types().iter().zip(element_slots) {
        let element = match &ty.class {
            TableClass::LargeField(el) => el.clone(),
            TableClass::Boolean => {
                unreachable!("element_types() are LargeField")
            }
        };
        sources.push(UnionSlotWitnessSource::Element {
            ty: element,
            generate: input.generate,
        });
    }
    let trace = var("PCS_TRACE").is_ok();
    let pow_t0 = trace.then(flock_transcript::challenger::pow_trace_snapshot);
    let t_all = Instant::now();
    let t = Instant::now();
    // BOOLEAN-only registries never read dropped words: the zerocheck is
    // run-list-gated, the union lincheck is count-proportional, compaction
    // reads declared rows only, and (when s_hat_v is precomputed) the
    // ring-switch succinct step reads nothing bulk. Padding may therefore
    // stay dirty in pooled resident buffers. NOT extended to the element
    // class for `z`: the element zerocheck debug-asserts `z` is zero on
    // every dead word and the region PIOP folds the committed words, so
    // the element `z` blocks must be honestly written in full. (`a`/`b`
    // dead rows ARE elided on the sparse-zerocheck arm — see
    // `build_union_witness`.)
    // And NOT under IDENTITY compaction: there q IS the padded buffer, so
    // its padding words are committed and must be honest zeros — dirty
    // pooling would put garbage into the committed stack (a latent hazard
    // of the pre-unification standalone body, never exercised there).
    // Flavor-independent since the AG round 1 + fold went run-list-gated
    // (Dead blocks skipped, Partial blocks cleansed — no declared-dead bit
    // is read on either flavor).
    // And not below `nu = 6`, where the RS round 1 reads straddled windows
    // ([`UnionInstance::zerocheck_reads_exact`]).
    let padding_unread = !union.has_element()
        && !union.compaction_is_identity()
        && union.m_total() - union.n_log() >= LOG_PACKING
        && union.zerocheck_reads_exact();
    // From low-memory level 2 on, slots with a replayable generator fill
    // only `z` now; their `A·z`, `B·z` and stripe follow after the commit,
    // when the stack and the codeword are gone again. Works identically in
    // clear and zero-knowledge modes (all slot rows, mask rows included, are
    // immutable across the attempt).
    let defer_ab = flock_core::low_memory_level() >= 2;
    let (mut z_packed, mut a_packed_f128, mut b_packed_f128, stripes, buf_mode, deferred_ab) =
        build_union_witness(union, sources, free_words, padding_unread, defer_ab);
    // Where the witness buffers return: the dirty scratch pool for the pooled
    // modes, the ZERO pool (via `give_back_witness_buffer`) for FreshZeroed.
    let give_back = buf_mode != WitnessBufMode::FreshZeroed;
    if trace {
        eprintln!(
            "  [prove_union] witgen (padded 2^{}, {:?}): {:7.2} ms",
            union.m_total() - 7,
            buf_mode,
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    // Element slots' stripes are empty; `zip` truncates to the boolean prefix.
    let mut stripes = stripes;
    let element_stripes = stripes.split_off(union.num_boolean());
    debug_assert!(element_stripes.iter().all(|s| s.is_empty()));
    let mut linchecks: Vec<(Vec<u8>, &dyn LincheckCircuit)> =
        stripes.into_iter().zip(circuits).collect();

    // True dense-stack commit (height-n_t stacking): commit the compacted
    // stack q — the declared n_t-row prefix of every used chunk-column;
    // dummy rows, useless columns and gaps dropped; padded to a power of
    // two with the m22 config floor. The stack is OWNED (the merged open
    // consumes it for the inner eq-basis opening): identity compaction
    // (single-slot registries at full utilization) copies — a prototype
    // cost only. Under PooledDirty, dropped words are dirty by design —
    // and never read — so the compaction skips the honest-zeros
    // debug_assert.
    let t = Instant::now();
    // IDENTITY COMPACTION COPIES NOTHING. There is no compaction to do — the
    // dense stack IS the padded buffer, byte for byte — and `open_batch_merged`
    // wants both `q` (by value) and the padded witness (by reference), which
    // under identity are the same 512 MB at m32. Cloning to satisfy that was a
    // pure memcpy: 43 ms and a doubled residency, and single-threaded, so it
    // read 1.0x on the scaling table while everything around it read 6-7x.
    //
    // Instead the buffer is MOVED into the open (see `open_witness` below) and
    // the open aliases the padded witness to it. Pool-neutral: the Ligerito
    // sumcheck's Drop hands `f` back to `scratch`, which is exactly where this
    // caller's own give-back sends it — so only the FreshZeroed mode, whose
    // buffer belongs to the union's own pool instead, keeps the copy.
    let compact_len = if pcs_params.lane_major() && flock_core::truncate_lanes_enabled() {
        pcs_params.msg_len_f128()
    } else {
        union.committed_words()
    };
    let compact_q = |zp: &[F128]| -> Vec<F128> {
        if buf_mode == WitnessBufMode::PooledDirty {
            union.compact_witness_lanes_unchecked(zp, compact_len)
        } else {
            union.compact_witness_lanes(zp, compact_len)
        }
    };
    let alias_q = union.compaction_is_identity() && give_back;
    let q_owned: Option<Vec<F128>> = if alias_q {
        None
    } else if union.compaction_is_identity() {
        Some(z_packed.clone())
    } else {
        Some(compact_q(&z_packed))
    };
    let q: &[F128] = q_owned.as_deref().unwrap_or(&z_packed);
    if trace {
        eprintln!(
            "  [prove_union] compact q (2^{} dense{}): {:7.2} ms",
            union.dense_m() - 7,
            if alias_q { ", ALIASED — no copy" } else { "" },
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    // Integer-lane commit: when the dense stack leaves whole high-bit lanes
    // empty (`UnionInstance::commit_lanes`), encode + hash only the real ones.
    //
    // This applies to IDENTITY compaction too: identity means the dense stack
    // IS the padded buffer, not that the buffer is full — its useless
    // chunk-columns are still a contiguous zero tail (BLAKE3 commits 121 of
    // 128, so t = 61 of 64 lanes at M = 30). Both arms therefore dispatch on
    // `num_lanes` alone.
    let t = Instant::now();
    // Full zero-knowledge mode: every committed lane carries its level-0
    // extension `E_l` and the commitment adds the two mask lanes and the
    // salted leaves (all from the attempt's randomness).
    let zk_rand = zk.and_then(|ctx| ctx.opening);
    let mut zk_level0 = None;
    let stream_l0 = flock_core::stream_commit_enabled()
        && pcs_params.lane_major()
        && pcs_params.merkle_hash == flock_core::merkle::HashKind::Blake3
        && pcs_params.num_ntts() <= 64;
    let (commitment, prover_data) = if let Some(rand) = zk_rand {
        let layout = pcs_params
            .zk_level_zero_layout()
            .expect("zero-knowledge parameters have a level-0 extension");
        let ext_len = layout.min_ext_len();
        let ext = rand.level_zero_extension(pcs_params.num_ntts(), ext_len);
        let (c, pd, masks) = if stream_l0 {
            commit_lane_major_masked_streamed(q, &ext, ext_len, rand, pcs_params)
        } else {
            commit_lane_major_masked(q, &ext, ext_len, rand, pcs_params)
        };
        zk_level0 = Some((ext, Some(masks), ext_len, layout));
        (c, pd)
    } else if pcs_params.num_lanes.is_some() {
        if stream_l0 {
            commit_lane_major_streamed(q, pcs_params)
        } else {
            commit_lane_major(q, pcs_params)
        }
    } else {
        commit(q, pcs_params)
    };
    if trace {
        eprintln!(
            "  [prove_union] commit{}: {:7.2} ms",
            if zk_rand.is_some() { " (masked)" } else { "" },
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    // The compacted stack has two readers, the commit above and the opening at
    // the end; between them it would only sit in memory beside the padded
    // buffer it was copied from, through the phase where the resident set
    // peaks. Release it here and rebuild it before the opening (the same
    // deterministic copy, so the opening sees the same words).
    let low_memory = flock_core::low_memory();
    let drop_q = flock_core::drop_q_enabled();
    let rebuild_stack =
        q_owned.is_some() && !union.compaction_is_identity() && (low_memory || drop_q);
    let mut q_owned = q_owned;
    if rebuild_stack && let Some(v) = q_owned.take() {
        if drop_q {
            flock_core::scratch::release_f128(v);
        } else {
            give_f128(v);
        }
    }
    // From low-memory level 2 on the codeword, its Merkle tree, and (in
    // zero-knowledge mode) the level-0 mask-lane leaf tails are released
    // between the commit and the opening: only the commitment and the small
    // extension coefficients `ext` are kept, and the commit is replayed on
    // the rebuilt stack from the same `ZkRandomness` seed before the opening
    // (checked against `commitment.cap`).
    let recommit = flock_core::low_memory_level() >= 2;
    let mut prover_data = Some(prover_data);
    if recommit {
        prover_data = None;
        if let Some((_, masks_slot, _, _)) = &mut zk_level0 {
            *masks_slot = None;
        }
    }
    // The second run of the deferred generators (see `defer_ab`).
    {
        let t = Instant::now();
        let late = deferred_ab.run(
            union,
            &mut z_packed,
            &mut a_packed_f128,
            &mut b_packed_f128,
        );
        if trace && !late.is_empty() {
            eprintln!(
                "  [prove_union] A·z, B·z and stripes after the commit ({} slots): {:7.2} ms",
                late.len(),
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        for (i, stripe) in late {
            give_u8(std::mem::replace(&mut linchecks[i].0, stripe));
        }
    }
    let t = Instant::now();
    match binding {
        UnionProveBinding::Mixed => union.bind_statement(challenger, &commitment),
        UnionProveBinding::Circuit(ci) => {
            union.bind_statement_circuit(challenger, &commitment, &ci.circuit.digest(), ci.public)
        }
    }

    if trace {
        eprintln!(
            "  [prove_union] bind statement: {:7.2} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
    }

    // Zerocheck over the BOOLEAN REGION of the union address space — the
    // prefix subcube `[0, 2^M_bool)` — driven by the count-derived run-list
    // (the existing kernels' general multi-run paths, value-identical to the
    // single-run spec on honestly-zero padding).
    //
    // The element region is NOT part of this sum. It cannot be: the union
    // zerocheck passes `c = z`, so on the element region the honest summand is
    // `0·0 − z ≠ 0` and the global sum would not vanish. `M_bool = M` for a
    // boolean-only registry, so nothing here changes for one.
    let padding = union.padding_spec();
    let bool_padding = union.boolean_padding_spec();
    let zc_grinding = union.zerocheck_grinding(pcs_params.zerocheck_grinding());
    let m_bool = union.m_bool();
    let bool_words = union.boolean_packed_len();

    // The element region's copies of `a`/`b`, taken BEFORE the boolean
    // zerocheck recycles those buffers. `2^(M_elem−7)` words each — the element
    // area, not the capacity.
    //
    // On the sparse-zerocheck arm (`dead_rows_unread` — the same predicate
    // that gated the live-only derivation above, so dead rows of `a`/`b`
    // were never even written) the copy takes LIVE SPANS ONLY into
    // lazy-zeroed buffers: the sparse row rounds read live prefixes and
    // substitute dead values analytically from `RowSupport::{a,b}_dead`,
    // so the zeros left behind are unread. The test
    // `dummy_row_is_structurally_invisible_under_the_union` checks this.
    //
    // On the dense arm (> 50% region utilization) the zerocheck reads the
    // whole region, so the copy stays faithful — including whatever the
    // full derivation wrote on dead rows (the per-column constants).
    let t = Instant::now();
    let mut live_arm = false;
    let element_ab: Option<(Vec<F128>, Vec<F128>)> = union.has_element().then(|| {
        let r = union.element_word_range();
        if dead_rows_unread(union) {
            live_arm = true;
            copy_live_region(union, &a_packed_f128[r.clone()], &b_packed_f128[r])
        } else {
            (a_packed_f128[r.clone()].to_vec(), b_packed_f128[r].to_vec())
        }
    });

    if trace && element_ab.is_some() {
        eprintln!(
            "  [prove_union] element a/b copies (2^{} words, {}): {:7.2} ms",
            union.m_elem() - 7,
            if live_arm { "LIVE spans" } else { "DENSE" },
            t.elapsed().as_secs_f64() * 1e3
        );
    }

    // ---- The boolean class's PIOP pair, over the prefix subcube.
    //
    // FORK/JOIN transcript — THE protocol for a circuit binding, not an
    // option: the boolean PIOP and the wiring argument run CONCURRENTLY on
    // domain-separated chains, merged before anything downstream samples (the
    // element PIOP, the opening's γ's). Sound because both the zerocheck's r
    // and the wiring's α/β bind only the commitment+statement prefix, which
    // the fork point already covers; lincheck-after-zerocheck and
    // gather-after-GKR are data orderings WITHIN their own forks. The
    // verifier forks identically, and the recursion circuit binds both chains
    // (`merge_chain` in the tower's tape tests).
    let par_transcript =
        matches!(&binding, UnionProveBinding::Circuit(_)) && union.num_boolean() > 0;
    let t_bool = Instant::now();
    // `run_boolean` owns `a`, `b` and `linchecks` so each buffer is returned
    // immediately after its last reader (`a`/`b` right after zerocheck before
    // lincheck allocates `z_vec`, stripes right after lincheck/bitbank before
    // the ZK replay and wiring).
    let release_ab = |a: Vec<F128>, b: Vec<F128>| {
        let t_wipe = Instant::now();
        union.release_witness_buffer(a, give_back);
        union.release_witness_buffer(b, give_back);
        if trace && zk.is_some() {
            eprintln!(
                "  [prove_union]   zk give-back of a and b: {:7.2} ms",
                t_wipe.elapsed().as_secs_f64() * 1e3
            );
        }
    };
    let run_boolean = |challenger: &mut Ch,
                       a_packed_f128: Vec<F128>,
                       b_packed_f128: Vec<F128>,
                       linchecks: Vec<(Vec<u8>, &dyn LincheckCircuit)>| {
        if union.num_boolean() == 0 {
            release_ab(a_packed_f128, b_packed_f128);
            for (stripe, _) in linchecks {
                flock_core::scratch::release_u8(stripe);
            }
            return None;
        }
        Some({
            let t_branch = Instant::now();
            // Stage-one zero-knowledge mode: one pad stream over the main
            // chain feeds the zerocheck and then the lincheck, and a copy of
            // the transcript taken here replays both on affine forms below.
            let mut zk_stream = zk.map(|ctx| {
                ctx.tape
                    .stream(PadChain::MAIN, free_words)
                    .expect("the free region holds the pad tape")
            });
            let mut replay_ch = zk.map(|ctx| (ctx.clone_challenger)(challenger));
            let mut zk_zc: Option<ZerocheckProof> = None;
            let (zc_proof, z_skip, mlv_challenges, zc_r_rest, zc_c_eval, s_hat_v_c) = {
                // Zero-cost &[u8] views of the F128 buffers; c aliases z (C = I).
                let view = |v: &[F128]| -> &[u8] {
                    unsafe {
                        from_raw_parts(v.as_ptr() as *const u8, bool_words * size_of::<F128>())
                    }
                };
                let a_packed = view(&a_packed_f128);
                let b_packed = view(&b_packed_f128);
                let c_packed = view(&z_packed);
                match bool_zc {
                    BooleanZcKind::Rs => {
                        let (p, cl, sv) = match zk_stream.as_mut() {
                            Some(stream) => {
                                let out = prove_packed_padded_capture_s_hat_v_c_zk(
                                    a_packed,
                                    b_packed,
                                    c_packed,
                                    m_bool,
                                    &bool_padding,
                                    zc_grinding,
                                    stream,
                                    challenger,
                                )
                                .expect("the pad tape reserves the zerocheck's pads");
                                zk_zc = Some(out.unmasked);
                                (out.proof, out.claim, out.s_hat_v_c)
                            }
                            None => prove_packed_padded_capture_s_hat_v_c_with_grinding(
                                a_packed,
                                b_packed,
                                c_packed,
                                m_bool,
                                &bool_padding,
                                zc_grinding,
                                challenger,
                            ),
                        };
                        (
                            UnionZcProof::Rs(p),
                            SkipPoint::Phi8(cl.z),
                            cl.mlv_challenges,
                            cl.r_rest,
                            cl.c_eval,
                            sv,
                        )
                    }
                    #[cfg(target_arch = "aarch64")]
                    BooleanZcKind::Ag => {
                        // Run-list-gated like the RS twin: round 1 and the
                        // fold skip Dead code blocks and cleanse Partial
                        // ones, reading no declared-dead bit — PooledDirty
                        // witnesses are legal here too.
                        let (p, cl, sv) = prove_capture_s_hat_v_c_with_grinding(
                            a_packed,
                            b_packed,
                            c_packed,
                            m_bool,
                            &bool_padding,
                            zc_grinding,
                            challenger,
                        );
                        (
                            UnionZcProof::Ag(p),
                            SkipPoint::Ag(cl.r1),
                            cl.mlv_challenges,
                            cl.r_rest,
                            cl.c_eval,
                            sv,
                        )
                    }
                }
            };
            // `a` and `b` are never read past the zerocheck; release them
            // before lincheck allocates its fold vectors.
            release_ab(a_packed_f128, b_packed_f128);

            if trace {
                eprintln!(
                    "  [prove_union]   zerocheck: {:7.2} ms",
                    t_bool.elapsed().as_secs_f64() * 1e3
                );
            }
            let t_lc = Instant::now();
            let x_ab = union.x_ab_from_multilinear_values(z_skip, &mlv_challenges);

            // M2: the union-column lincheck — one sumcheck over the boolean
            // column domain against the per-slot stripes and circuits. On the M1
            // single-type registries it is byte-identical to invoking the slot's
            // own lincheck (the union of one slot has m = M_bool = M).
            let circuits_only: Vec<&dyn LincheckCircuit> =
                linchecks.iter().map(|(_, c)| *c).collect();
            let (lc_proof, lc_claim, z_vec_pre, lc_unmasked, banks) = {
                let lc_slots: Vec<lincheck::UnionLincheckSlot<'_>> = linchecks
                    .iter()
                    .map(|(stripe, circuit)| lincheck::UnionLincheckSlot {
                        z_lincheck: stripe,
                        circuit: *circuit,
                    })
                    .collect();
                let (lc_proof, lc_claim, z_vec_pre, lc_unmasked) = match zk_stream.as_mut() {
                    Some(stream) => {
                        let out = lincheck::prove_union_capture_z_vec_zk_with_grinding(
                            union,
                            &lc_slots,
                            &x_ab,
                            pcs_params.lincheck_grinding(),
                            stream,
                            challenger,
                        )
                        .expect("the pad tape reserves the lincheck's pads");
                        (out.proof, out.claim, out.captured, Some(out.unmasked))
                    }
                    None => {
                        let (p, c, z) = lincheck::prove_union_capture_z_vec_with_grinding(
                            union,
                            &lc_slots,
                            &x_ab,
                            pcs_params.lincheck_grinding(),
                            challenger,
                        );
                        (p, c, z, None)
                    }
                };
                if trace {
                    eprintln!(
                        "  [prove_union]   lincheck: {:7.2} ms",
                        t_lc.elapsed().as_secs_f64() * 1e3
                    );
                }
                let nu = union.n_log();
                let banks = if !pcs_params.zk
                    && pcs::full_height_columns(
                        &union.jagged_heights(),
                        nu,
                        union.dense_m() - LOG_PACKING,
                    )
                    .is_some()
                {
                    let t_b = std::time::Instant::now();
                    assert!(zc_r_rest.len() > nu, "C claim point too short");
                    let bank_c =
                        lincheck::union_bitbank_fold(union, &lc_slots, &zc_r_rest[1..1 + nu]);
                    if std::env::var("PCS_TRACE").is_ok() {
                        eprintln!(
                            "  [prove_union] C-claim bit-bank fold: {:6.2} ms",
                            t_b.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    Some((z_vec_pre.clone(), bank_c))
                } else {
                    None
                };
                (lc_proof, lc_claim, z_vec_pre, lc_unmasked, banks)
            };
            // The lincheck stripes are no longer read; release them before
            // the s_hat_v_ab fold, ZK replay, and (in low-memory mode) wiring.
            for (stripe, _) in linchecks {
                flock_core::scratch::release_u8(stripe);
            }

            let ab = ZClaim {
                point: union.ab_claim_point(
                    lc_claim.r_inner_skip,
                    &lc_claim.r_inner_rest,
                    &x_ab.x_outer,
                ),
                value: lc_claim.w,
            };
            let c = ZClaim {
                point: union.c_claim_point(z_skip, &zc_r_rest),
                value: zc_c_eval,
            };

            let s_hat_v_ab = if m_bool - union.n_log() >= LOG_PACKING {
                let t_sv = Instant::now();
                let sv = Some(s_hat_v_from_z_vec(&z_vec_pre, &lc_claim.r_inner_rest[1..]));
                if var("PCS_TRACE").is_ok() {
                    eprintln!(
                        "  [prove_union] s_hat_v_ab fold (z_vec 2^{}): {:6.2} ms",
                        m_bool - union.n_log(),
                        t_sv.elapsed().as_secs_f64() * 1e3
                    );
                }
                sv
            } else {
                None
            };
            drop(z_vec_pre);
            let piop = match zc_proof {
                UnionZcProof::Rs(zerocheck) => UnionBooleanProof::Rs(BooleanPiopProof {
                    zerocheck,
                    lincheck: lc_proof,
                }),
                #[cfg(target_arch = "aarch64")]
                UnionZcProof::Ag(ag) => UnionBooleanProof::Ag(BooleanPiopProofAg {
                    ag,
                    lincheck: lc_proof,
                }),
            };
            let zk_out = zk.map(|ctx| {
                let zerocheck_unmasked = zk_zc.take().expect("the padded zerocheck ran");
                #[allow(clippy::infallible_destructuring_match)]
                let p = match &piop {
                    UnionBooleanProof::Rs(p) => p,
                    #[cfg(target_arch = "aarch64")]
                    UnionBooleanProof::Ag(_) => {
                        unreachable!("zero-knowledge mode runs the RS zerocheck")
                    }
                };
                let t_replay = Instant::now();
                let mut replay = replay_boolean_padded(
                    union,
                    &circuits_only,
                    p,
                    pcs_params,
                    ctx.tape,
                    replay_ch.as_mut().expect("copied above"),
                )
                .expect("the prover's own padded messages replay");
                replay
                    .discharge_matrix(union, &circuits_only)
                    .expect("the prover's own lincheck discharges");
                if trace {
                    eprintln!(
                        "  [prove_union]   zk replay (zerocheck + lincheck): {:7.2} ms",
                        t_replay.elapsed().as_secs_f64() * 1e3
                    );
                }
                ZkBooleanOut {
                    replay,
                    zerocheck_unmasked,
                    lincheck_unmasked: lc_unmasked.expect("the padded lincheck ran"),
                }
            });
            if trace {
                eprintln!(
                    "  [prove_union]   boolean branch total: {:7.2} ms",
                    t_branch.elapsed().as_secs_f64() * 1e3
                );
            }
            (
                piop,
                R1csClaim { ab, c },
                s_hat_v_ab,
                s_hat_v_c,
                banks,
                zk_out,
            )
        })
    };
    let (mut boolean, wiring_pre) = if par_transcript {
        let UnionProveBinding::Circuit(ci) = &binding else {
            unreachable!("par_transcript requires a circuit binding");
        };
        // ONE-SIDED fork: only the wiring leaves the main chain — the
        // boolean PIOP continues on the parent transcript exactly as in
        // the sequential protocol. The child's seed sample advances the
        // parent BEFORE the zerocheck begins, so both branches bind the
        // same commitment+statement prefix; the merge (the child's closing
        // digest) lands after the boolean PIOP, before anything samples
        // against the wiring's messages. In the chained-BLAKE3 discipline
        // the circuit-side cost of this shape is ~one compression row: the
        // child chain can continue from the fork-point CV under a domain
        // byte, and the merge absorbs its 256-bit final CV in one block.
        //
        // The ZERO-row alternative — one shared chain interleaving both
        // protocols' absorbs, each shared point squeezing both challenges —
        // is equally sound (challenges bind a superset) but trades the one
        // row for a SCHEDULE: the GKR keeps one squeeze point per message
        // (~231) against the zerocheck's ~26, naive alignment overlaps only
        // the GKR's tiny layers, and a work-balanced interleave becomes
        // part of the protocol (tape + circuit, per (m, μ) shape) with a
        // rendezvous at every shared point. One row buys free-running and
        // two clean tape segments.
        let mut ch_w = challenger.fork(b"flock-par-wiring-v1");
        let run_wiring = || {
            let t_wiring = Instant::now();
            let mu_w = ci.circuit.cells().mu();
            // Zero-knowledge mode: the wiring chain's pads, and a copy of
            // the child transcript on which the prover replays its own
            // padded wiring messages.
            let Some(ctx) = zk else {
                let (proof, claims, bit) = prove_wiring_claims_with_grinding(
                    ci.circuit,
                    &z_packed,
                    ci.public,
                    pcs_params.product_gkr_grinding(),
                    &mut ch_w,
                );
                if trace {
                    eprintln!(
                        "  [prove_union]   wiring branch total (μ = {mu_w}): {:7.2} ms",
                        t_wiring.elapsed().as_secs_f64() * 1e3
                    );
                }
                return ((Some(proof), claims, bit), None, ch_w);
            };
            let mut replay_ch = (ctx.clone_challenger)(&ch_w);
            let mut stream = ctx
                .tape
                .stream(PadChain::WIRING, free_words)
                .expect("the free region holds the pad tape");
            let t_prove_w = Instant::now();
            let (single_proof, dual_proof, claims, bit, record, replayed) =
                if ctx.opening.is_some() {
                    let (proof, claims, bit, record) = prove_wiring_claims_zk_dual(
                        ci.circuit,
                        &z_packed,
                        ci.public,
                        pcs_params.product_gkr_grinding(),
                        &mut stream,
                        &mut ch_w,
                    )
                    .expect("the pad tape reserves the wiring's pads");
                    if trace {
                        eprintln!(
                            "  [prove_union]   wiring prove (dual zk): {:7.2} ms",
                            t_prove_w.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    let t_rep = Instant::now();
                    let replayed = replay_wiring_padded_dual(
                        ci.circuit,
                        ci.public,
                        &proof,
                        pcs_params,
                        ctx.tape,
                        &mut replay_ch,
                    );
                    if trace {
                        eprintln!(
                            "  [prove_union]   zk replay (wiring, dual): {:7.2} ms",
                            t_rep.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    (None, Some(proof), claims, bit, record, replayed)
                } else {
                    let (proof, claims, bit, record) = prove_wiring_claims_zk(
                        ci.circuit,
                        &z_packed,
                        ci.public,
                        pcs_params.product_gkr_grinding(),
                        &mut stream,
                        &mut ch_w,
                    )
                    .expect("the pad tape reserves the wiring's pads");
                    let t_rep = Instant::now();
                    let replayed = replay_wiring_padded(
                        ci.circuit,
                        ci.public,
                        &proof,
                        pcs_params,
                        ctx.tape,
                        &mut replay_ch,
                    );
                    if trace {
                        eprintln!(
                            "  [prove_union]   zk replay (wiring, forked): {:7.2} ms",
                            t_rep.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    (Some(proof), None, claims, bit, record, replayed)
                };
            // A zero grand product is a restart, not a failure: a blinding
            // leaf vanished (probability about `2^-121` per proof).
            let zero_product = replayed.as_ref().is_err_and(is_zero_product);
            let (replay, replayed) = match replayed {
                Ok(r) => (r, true),
                Err(_) if ctx.skip_wiring_self_check || zero_product => (
                    WiringReplay {
                        gather: Vec::new(),
                        bit: None,
                        constraints: ConstraintCollector::new(),
                        triples: ctx.triples[STAGE1_MAIN_PRODUCTS..].to_vec(),
                    },
                    false,
                ),
                Err(e) => panic!("the prover's own padded wiring replays: {e:?}"),
            };
            if trace {
                eprintln!(
                    "  [prove_union]   wiring branch total (μ = {mu_w}): {:7.2} ms",
                    t_wiring.elapsed().as_secs_f64() * 1e3
                );
            }
            (
                (single_proof, claims, bit),
                Some(ZkWiringOut {
                    dual_proof,
                    record,
                    replay,
                    replayed,
                    zero_product,
                }),
                ch_w,
            )
        };
        // The two branches write to separate transcripts, so running them one
        // after the other gives the same proof. Low-memory mode does that:
        // both are parallel inside, and in sequence the Boolean checks'
        // inputs (`a`, `b`, the lincheck stripes) and fold buffers are gone
        // before the wiring argument allocates its tables.
        let serial = low_memory || flock_core::serial_joins();
        let ((boolean, dt_bool_ms), (w, dt_wiring_ms)) = if serial {
            let tb = Instant::now();
            let boolean = run_boolean(challenger, a_packed_f128, b_packed_f128, linchecks);
            let dt_b = tb.elapsed().as_secs_f64() * 1e3;
            let tw = Instant::now();
            let w = run_wiring();
            let dt_w = tw.elapsed().as_secs_f64() * 1e3;
            ((boolean, dt_b), (w, dt_w))
        } else {
            join(
                || {
                    let tb = Instant::now();
                    let b = match flock_core::boolean_branch_pool() {
                        Some(pool) => pool.install(|| {
                            run_boolean(challenger, a_packed_f128, b_packed_f128, linchecks)
                        }),
                        None => run_boolean(challenger, a_packed_f128, b_packed_f128, linchecks),
                    };
                    (b, tb.elapsed().as_secs_f64() * 1e3)
                },
                || {
                    let tw = Instant::now();
                    let w = run_wiring();
                    (w, tw.elapsed().as_secs_f64() * 1e3)
                },
            )
        };
        let (wiring, zk_wiring, ch_w) = w;
        challenger.merge_child(ch_w);
        if trace {
            let join_ms = t_bool.elapsed().as_secs_f64() * 1e3;
            let crit = if dt_bool_ms >= dt_wiring_ms {
                "boolean"
            } else {
                "wiring"
            };
            eprintln!(
                "  [prove_union] fork-join (boolean {dt_bool_ms:.2} ms {} wiring {dt_wiring_ms:.2} ms): wall {join_ms:7.2} ms (critical: {crit})",
                if serial { "->" } else { "∥" },
            );
        }
        (boolean, Some((wiring, zk_wiring)))
    } else {
        (
            run_boolean(challenger, a_packed_f128, b_packed_f128, linchecks),
            None,
        )
    };

    if trace && union.num_boolean() > 0 {
        eprintln!(
            "  [prove_union] boolean zerocheck + lincheck (M_bool = {}){}: {:7.2} ms",
            union.m_bool(),
            if par_transcript { " ∥ wiring" } else { "" },
            t_bool.elapsed().as_secs_f64() * 1e3
        );
    }

    // ---- The element class's PIOP pair, over the element region. Runs AFTER
    // the boolean pair, so its τ' is drawn from a transcript that already
    // absorbed every boolean message (and vice versa is impossible).
    let t = Instant::now();
    let element = element_ab.map(|(pa, pb)| {
        let r = union.element_word_range();
        let out = prove_with_grinding(
            union,
            &z_packed[r],
            &pa,
            &pb,
            pcs_params.element_grinding(),
            challenger,
        );
        // Recycle the region pair (the PIOP borrows, never writes): the live
        // arm's buffers came from the zero pool via `copy_live_region` and
        // return there with only their live spans dirty; the dense arm's
        // faithful full copies go to the dirty pool.
        if live_arm {
            give_back_live_region(union, pa, pb);
        } else {
            give_f128(pa);
            give_f128(pb);
        }
        out
    });
    if trace && element.is_some() {
        eprintln!(
            "  [prove_union] element region PIOP (2^{} words): {:7.2} ms",
            union.m_elem() - 7,
            t.elapsed().as_secs_f64() * 1e3
        );
    }

    // ---- The wiring argument over the circuit's cell space, AFTER both
    // classes' PIOPs (so its α, β come from a transcript that already absorbed
    // every class message) and BEFORE the opening its gather claims join.
    //
    // It reads `z_packed` — the padded buffer the commitment was built from,
    // whose dummy rows are zero by the union's witness contract, which is what
    // makes the dummy cells' `w = 0` honest.
    let t = Instant::now();
    let (wiring_pre, zk_wiring) = match wiring_pre {
        Some((w, z)) => (Some(w), z),
        None => (None, None),
    };
    assert_eq!(
        zk.is_some(),
        zk_wiring.is_some(),
        "zero-knowledge mode pads the wiring on its forked transcript"
    );
    let wiring = match (wiring_pre, &binding) {
        // FORK/JOIN variant: the wiring already ran concurrently with the
        // boolean PIOP on its own child transcript; only the claims flow on.
        (Some(w), _) => Some(w),
        (None, UnionProveBinding::Circuit(ci)) => {
            let (proof, claims, bit) = prove_wiring_claims_with_grinding(
                ci.circuit,
                &z_packed,
                ci.public,
                pcs_params.product_gkr_grinding(),
                challenger,
            );
            Some((Some(proof), claims, bit))
        }
        (None, _) => None,
    };
    if trace && let Some((_, claims, _)) = &wiring {
        eprintln!(
            "  [prove_union] wiring GKR + gather (μ = {}, {} claims): {:7.2} ms",
            binding_circuit_mu(&binding),
            claims.len(),
            t.elapsed().as_secs_f64() * 1e3
        );
    }

    // ---- Stage-one zero-knowledge close: every padded message is in the
    // transcript now. Absorb the two claim values, run the triple check on
    // the zerocheck's product (its challenge, answers and constraints, then
    // the batching challenge), and replace the (empty) supplied pad claim by
    // the batched constraints.
    let mut pad_entries = pad_entries;
    let mut pad_target = pad_claim.target;
    let mut zk_tail = None;
    let mut gather_pads: Vec<Option<PadIndex>> = Vec::new();
    let zk_boolean = boolean.as_mut().and_then(|b| b.5.take());
    if let (Some(ctx), Some(zo), Some(zw)) = (zk, zk_boolean, zk_wiring) {
        let claim = &boolean
            .as_ref()
            .expect("zero-knowledge mode has a Boolean table")
            .1;
        let (v_ab, v_c) = (claim.ab.value, claim.c.value);
        // A bit bus's claim enters with its true value: the opening's ring
        // switch derives the same value from its slices.
        let v_bus = wiring
            .as_ref()
            .and_then(|(_, _, bit)| bit.as_ref())
            .map(|b| b.claim.value);
        // Without the wiring replay (test aid only) the bus tie is absent.
        let v_bus_tie = if zw.replayed { v_bus } else { None };
        assert!(
            zo.replay.lincheck.w.eval_words(free_words) == v_ab
                && zo.replay.c_eval.eval_words(free_words) == v_c
                && zw
                    .replay
                    .bit
                    .as_ref()
                    .map(|(_, v)| v.eval_words(free_words))
                    == v_bus_tie,
            "the affine replays must evaluate to the prover's claim values"
        );
        let mut constraints = zo
            .replay
            .constraints_with_claims(&zw.replay, v_ab, v_c, v_bus_tie)
            .expect("the honest claim values satisfy every constant test");
        let slots: Vec<TripleSlot> = zo
            .replay
            .triples
            .iter()
            .chain(&zw.replay.triples)
            .copied()
            .collect();
        assert_eq!(
            slots, ctx.triples,
            "the verifier's replays allocate the triples the free words were derived for"
        );
        let t_close = Instant::now();
        let (triple_check, outcome) = if ctx.opening.is_some() {
            // Full mode: the ring-switching vectors themselves are absorbed
            // before the triple check, so the claim values the ties use are
            // fixed before `ε` and `χ`. The opening sends exactly these.
            let b = boolean.as_ref().expect("a Boolean table");
            let mut s_hat_vs: Vec<&[F128]> = vec![
                b.2.as_deref()
                    .expect("zero-knowledge mode precomputes the AB vector"),
                b.3.as_slice(),
            ];
            if let Some(bit) = wiring.as_ref().and_then(|(_, _, bit)| bit.as_ref()) {
                s_hat_vs.push(bit.slices.as_slice());
            }
            zk_close_prove(
                challenger,
                &s_hat_vs,
                ctx.triples,
                free_words,
                &mut constraints,
            )
        } else {
            close_prove(
                challenger,
                v_ab,
                v_c,
                v_bus,
                ctx.triples,
                free_words,
                &mut constraints,
            )
        }
        .expect("the free region holds the triple words");
        if trace {
            eprintln!(
                "  [prove_union] zk close (triple check, batching): {:7.2} ms",
                t_close.elapsed().as_secs_f64() * 1e3
            );
        }
        gather_pads = zw.record.claim_pads.clone();
        let zero_product = zw.zero_product;
        let claim = outcome.claim;
        pad_entries = dense_pad_claim(union, &claim).expect("the pad tape lies in the free region");
        pad_target = claim.target;
        zk_tail = Some(ZkProveTail {
            triple_check,
            zk_wiring: zw.dual_proof,
            zero_product,
            opening: None,
            bus_point: wiring
                .as_ref()
                .and_then(|(_, _, bit)| bit.as_ref())
                .map(|b| b.claim.point.clone()),
            record: ZkStage1Record {
                tape: ctx.tape.clone(),
                zerocheck_unmasked: zo.zerocheck_unmasked,
                lincheck_unmasked: zo.lincheck_unmasked,
                wiring: zw.record,
                triples: ctx.triples.to_vec(),
                eps: outcome.eps,
                chi: outcome.chi,
                constraints,
                pad_claim: claim,
            },
        });
    }
    // ---- One opening over every claim: the boolean pair ring-switched (as
    // quirky points), the element pair and the wiring's gather claims
    // PACKED-DIRECT — carried unbuilt by the merged open (it derives its
    // identity-fold weights from `point`/`value` alone and never reads
    // `eq_ind`).
    let t = Instant::now();
    let heights = union.jagged_heights();
    let t_h = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    type Pre<'a> = Vec<Option<&'a [F128]>>;
    let (mut z_claims, mut pre, mut banks): (Vec<ZClaim>, Pre<'_>, Pre<'_>) = match &boolean {
        Some((_, claim, s_hat_v_ab, s_hat_v_c, banks, _)) => (
            vec![claim.ab.clone(), claim.c.clone()],
            vec![s_hat_v_ab.as_deref(), Some(s_hat_v_c.as_slice())],
            match banks {
                Some((ab, c)) => vec![Some(ab.as_slice()), Some(c.as_slice())],
                None => vec![None, None],
            },
        ),
        None => (Vec::new(), Vec::new(), Vec::new()),
    };
    let t_z = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let mut packed_direct: Vec<PackedDirectClaim> = match &element {
        Some((_, claims)) => element_packed_direct_claims(claims),
        None => Vec::new(),
    };
    let t_e = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    // Zero-knowledge mode: a padded gather claim's pad word joins its
    // weight in the opening; the gathers follow the element PIOP's claims.
    let mut claim_pads: Vec<(usize, usize)> = Vec::new();
    let (wiring, bit_claim) = match wiring {
        Some((proof, gather_claims, bit_claim)) => {
            let free = union.free_word_range();
            claim_pads = gather_pads
                .iter()
                .enumerate()
                .filter_map(|(i, pad)| pad.map(|p| (packed_direct.len() + i, free.start + p.0)))
                .collect();
            packed_direct.extend(gather_claims);
            (proof, bit_claim)
        }
        None => (None, None),
    };
    // A bit bus's claim is one more ring-switched claim, after the class
    // claims: its bit-slice evaluations and its column bit-bank are already
    // computed.
    if let Some(bit) = &bit_claim {
        z_claims.push(bit.claim.clone());
        pre.push(Some(bit.slices.as_slice()));
        banks.push(Some(bit.bank.as_slice()));
    }
    let t_w = t.elapsed().as_secs_f64() * 1e3;
    if trace {
        eprintln!(
            "  [prove_union] claim assembly: {:7.2} ms  (heights {t_h:.2} + z_claims \
             {t_z:.2} + element pd {t_e:.2} + wiring pd {t_w:.2})",
            t_h + t_z + t_e + t_w
        );
    }
    let t = Instant::now();
    let x_fulls: Vec<Vec<F128>> = z_claims
        .iter()
        .map(|cl| quirky_x_outer_full(&cl.point))
        .collect();
    let x_refs: Vec<&[F128]> = x_fulls.iter().map(|v| v.as_slice()).collect();
    // Under the alias, `z_packed` IS `q`: hand it over and let the open serve
    // the padded witness from it. Otherwise the two are distinct buffers and
    // the padded one stays borrowed.
    let gb_words = z_packed.len();
    if rebuild_stack {
        q_owned = Some(compact_q(&z_packed));
    }
    // When every ring-switched claim already carries precomputed `s_hat_v` and
    // `q_owned` owns a separate compacted stack, the merged opening never reads
    // `z_packed`; release it before `recommit` allocates the codeword and tree.
    let all_rs_precomputed = pre.len() == z_claims.len() && pre.iter().all(Option::is_some);
    let mut z_packed_opt = Some(z_packed);
    if low_memory && q_owned.is_some() && all_rs_precomputed {
        let zp = z_packed_opt.take().expect("held above");
        union.release_witness_buffer(zp, give_back);
    }
    if recommit {
        let t = Instant::now();
        let stack = q_owned
            .as_deref()
            .or(z_packed_opt.as_deref())
            .expect("the stack is held or was rebuilt above");
        let (again, data) = if let Some(rand) = zk_rand {
            let (ext, masks_slot, ext_len, _) = zk_level0
                .as_mut()
                .expect("masked commit initialized level-0 state");
            let (c, pd, masks) = if stream_l0 {
                commit_lane_major_masked_streamed(stack, ext, *ext_len, rand, pcs_params)
            } else {
                commit_lane_major_masked(stack, ext, *ext_len, rand, pcs_params)
            };
            *masks_slot = Some(masks);
            (c, pd)
        } else if pcs_params.num_lanes.is_some() {
            if stream_l0 {
                commit_lane_major_streamed(stack, pcs_params)
            } else {
                commit_lane_major(stack, pcs_params)
            }
        } else {
            commit(stack, pcs_params)
        };
        assert!(
            again.cap == commitment.cap,
            "the second commit must reproduce the commitment"
        );
        prover_data = Some(data);
        if trace {
            eprintln!(
                "  [prove_union] commit again{} for the opening: {:7.2} ms",
                if zk_rand.is_some() { " (masked)" } else { "" },
                t.elapsed().as_secs_f64() * 1e3
            );
        }
    }
    let prover_data = prover_data.expect("held from the commit or rebuilt above");
    let (open_witness, padded_owner) = match q_owned {
        Some(v) => (v, z_packed_opt),
        None => (z_packed_opt.expect("aliased stack held"), None),
    };
    // The C claim is `z` with the zeroed words masked out (C = diag(mask)).
    let zeroed = union.zeroed_columns();
    let mut zeroed_refs: Vec<&[usize]> = match boolean.is_some() {
        false => Vec::new(),
        true => vec![&[], &zeroed],
    };
    zeroed_refs.resize(z_claims.len(), &[]);
    let pcs_open = match &zk_level0 {
        None => Some(open_batch_merged_with_sparse_and_claim_pads(
            open_witness,
            padded_owner.as_deref(),
            &prover_data,
            &commitment,
            &x_refs,
            &zeroed_refs,
            &pre,
            &banks,
            &packed_direct,
            SparseWordClaim {
                entries: &pad_entries,
                target: pad_target,
            },
            &claim_pads,
            &padding,
            &heights,
            union.n_log(),
            &lig_config,
            pcs_params.opening_grinding(),
            challenger,
        )),
        Some((ext, masks_slot, ext_len, layout)) => {
            let masks = masks_slot
                .as_ref()
                .expect("held from the commit or rebuilt above");
            // The zero-knowledge opening: padded merged rounds whose pads
            // are lane 0's merged-round coordinates of the extension, then
            // the masked level-0 opening as the inner step.
            let ext_view = LevelZeroExtension::new(ext, *ext_len, *layout);
            let round_pads = flock_core::zk::wipe::WipeOnDrop::new(ext_view.round_pads().to_vec());
            let want_trace = zk.is_some_and(|ctx| ctx.trace);
            let mut trace_out: Option<LevelZeroZkTrace> = None;
            let trace_ref = want_trace.then_some(&mut trace_out);
            let opened = open_batch_merged_zk_with_claim_pads(
                open_witness,
                padded_owner.as_deref(),
                &prover_data,
                &commitment,
                &x_refs,
                &zeroed_refs,
                &pre,
                &packed_direct,
                SparseWordClaim {
                    entries: &pad_entries,
                    target: pad_target,
                },
                &claim_pads,
                &padding,
                &heights,
                union.n_log(),
                &lig_config,
                pcs_params.opening_grinding(),
                &*round_pads,
                |input, ch| {
                    prove_level_zero_zk_traced(
                        &lig_config,
                        input,
                        &ext_view,
                        &prover_data,
                        masks,
                        trace_ref,
                        ch,
                    )
                },
                challenger,
            );
            zk_tail
                .as_mut()
                .expect("the full zero-knowledge mode has a close")
                .opening = Some(ZkOpeningOut {
                proof: opened.proof,
                level_zero: opened.inner,
                claim: opened.claim,
                trace: trace_out,
            });
            None
        }
    };
    let t_gb = Instant::now();
    // Under the alias there is nothing left to hand back: the open consumed
    // the one buffer and the Ligerito sumcheck's Drop already returned it to
    // `scratch`, which is where this arm would have sent it anyway.
    if let Some(zp) = padded_owner {
        union.release_witness_buffer(zp, give_back);
    }
    // Zero-knowledge mode: the commitment's data codeword and the level-0
    // masks are wiped as they are released. Done here, by name, so that the
    // wipes appear in the phase trace and in the total below.
    let t_release = Instant::now();
    let zk_release = zk_level0.is_some();
    prover_data.release_to_os();
    if let Some((ext, masks_slot, _, _)) = zk_level0 {
        if let Some(masks) = masks_slot {
            masks.release_to_os();
        }
        drop(ext);
    }
    if trace {
        if zk_release {
            eprintln!(
                "  [prove_union] zk codeword and level-0 masks wiped: {:6.2} ms",
                t_release.elapsed().as_secs_f64() * 1e3
            );
        }
        eprintln!(
            "  [prove_union] witness buffer give-back (2^{} words, zero dirty spans): {:6.2} ms",
            gb_words.trailing_zeros(),
            (t_release - t_gb).as_secs_f64() * 1e3
        );
        eprintln!(
            "  [prove_union] open (rs×{}, pd×{}): {:7.2} ms",
            z_claims.len(),
            packed_direct.len(),
            t.elapsed().as_secs_f64() * 1e3
        );
        if let Some((s0, z0, ns0)) = pow_t0 {
            let (s1, z1, ns1) = flock_transcript::challenger::pow_trace_snapshot();
            eprintln!(
                "  [prove_union] transcript PoW grinding ({} active sites, {} zero-bit sites): {:7.2} ms (sum across branches)",
                s1.wrapping_sub(s0),
                z1.wrapping_sub(z0),
                ns1.wrapping_sub(ns0) as f64 / 1e6,
            );
        }
        // Self-delimiting: one line per prove, tagging the arm, so a trace
        // reader never has to guess which prove a phase belonged to.
        eprintln!(
            "  [prove_union] TOTAL {:7.2} ms === done (element: {}) ===",
            t_all.elapsed().as_secs_f64() * 1e3,
            element.is_some()
        );
    }

    (
        UnionProveOutput {
            boolean: boolean.map(|(piop, claim, _, _, _, _)| (piop, claim)),
            element,
            wiring,
            pcs_open,
            zk: zk_tail,
        },
        commitment,
    )
}

/// `μ` of the circuit binding's cell space, for the trace line only.
fn binding_circuit_mu(binding: &UnionProveBinding<'_>) -> usize {
    match binding {
        UnionProveBinding::Circuit(ci) => ci.circuit.cells().mu(),
        _ => 0,
    }
}

/// The element class's two claims as packed-direct PCS claims, in the fixed
/// order `[C at r, LC at (r_row, r'_col)]` — the order the verifier rebuilds.
///
/// The claims ride as DEFERRED `DirectEqInd::EqPoint`: the shipped (merged)
/// transport never reads `eq_ind` — `open_batch_merged` builds its own
/// identity-fold weights from `point`/`value` — so materializing an eq
/// tensor here would be `2^(m_elem−7)` F128 per claim of pure waste. (A
/// forgotten conversion on a path that DID need a tensor would trip the
/// combine's "EqPoint claims are only supported alone" assert rather than
/// silently dropping the contribution.)
fn element_packed_direct_claims(claims: &Claims) -> Vec<PackedDirectClaim> {
    [
        (&claims.c_point, claims.c_value),
        (&claims.lc_point, claims.lc_value),
    ]
    .into_iter()
    .map(|(point, value)| PackedDirectClaim {
        point: point.clone(),
        value,
        eq_ind: DirectEqInd::EqPoint(point.clone()),
    })
    .collect()
}

/// AG-skip mirror of [`prove_ligerito`]: same commit → bind → zerocheck →
/// lincheck → ring-switch open pipeline, with round 1 of the zerocheck run on
/// the genus-95 AG multiplication code. The `(ab, c)` claims carry AG
/// base-code skip weights (`SkipPoint::Ag`) instead of φ₈ (`SkipPoint::Phi8`);
/// the c-claim point is `(skip = r₁, rest = friendly ‖ outer)`. aarch64-only
/// (the AG round-1 kernel is NEON).
#[cfg(target_arch = "aarch64")]
pub fn prove_ligerito_ag<Ch: Challenger>(
    r1cs: &BlockR1cs,
    z_packed: Vec<F128>,
    pcs_params: &PcsParams,
    challenger: &mut Ch,
) -> (R1csProofLigeritoAg, Commitment, R1csClaim) {
    refuse_zk_single_table(pcs_params);
    assert_eq!(
        r1cs.layout,
        WitnessLayout::RowMajor,
        "the generic matrix-driven provers assume the row-major layout"
    );
    assert_eq!(z_packed.len(), 1usize << (r1cs.m - 7));
    assert_eq!(pcs_params.m, r1cs.m);
    assert_eq!(r1cs.k_skip, K_SKIP, "AG skip is k_skip=6");
    assert!(
        r1cs.c0_is_identity(),
        "prove_ligerito_ag: C = I convention required (c aliases z)"
    );

    // a = A·z, b = B·z; for the C = I convention c aliases z (see `prove_ligerito`).
    let a_packed_f128 = r1cs.apply_a_packed(&z_packed);
    let b_packed_f128 = r1cs.apply_b_packed(&z_packed);
    let z_packed_lincheck = pack_z_lincheck_from_packed(&z_packed, r1cs.m, r1cs.k_log);
    let lc_circuit = SparseMatrixCircuit::new(&r1cs.a_0, &r1cs.b_0).with_const_pin(r1cs.const_pin);
    prove_fast_ligerito_ag_from_witness(
        r1cs,
        pcs_params,
        z_packed,
        a_packed_f128,
        b_packed_f128,
        z_packed_lincheck,
        &lc_circuit,
        None,
        challenger,
    )
}

/// AG-skip mirror of [`prove_fast_ligerito_from_witness`]: commit → bind →
/// **AG zerocheck** ([`zerocheck::ag_skip`]) → lincheck → ring-switch Ligerito
/// open. The zerocheck's `s_hat_v_c` capture and lincheck's `z_vec` capture
/// feed the open exactly as in the RS path; claim points are built through the
/// layout-aware [`BlockR1cs`] constructors, so both witness layouts work.
/// aarch64-only (the AG round-1 kernel is NEON).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn prove_fast_ligerito_ag_from_witness<Ch: Challenger>(
    r1cs: &BlockR1cs,
    pcs_params: &PcsParams,
    z_packed: Vec<F128>,
    a_packed_f128: Vec<F128>,
    b_packed_f128: Vec<F128>,
    z_packed_lincheck: Vec<u8>,
    lincheck_circuit: &dyn LincheckCircuit,
    prefaulted_codeword: Option<Vec<F128>>,
    challenger: &mut Ch,
) -> (R1csProofLigeritoAg, Commitment, R1csClaim) {
    refuse_zk_single_table(pcs_params);
    assert_eq!(r1cs.k_skip, K_SKIP, "AG skip is k_skip=6");
    let lig_config = pcs_params
        .ligerito_prover_config()
        .expect("Ligerito default config; bump m for tiny instances");

    let (commitment, prover_data) = match prefaulted_codeword {
        Some(buf) => commit_into(&z_packed, pcs_params, buf),
        None => commit(&z_packed, pcs_params),
    };
    bind_statement(challenger, r1cs, &commitment);

    // ---- AG-skip zerocheck (round 1 = genus-95 AG code; tail = shared MLV).
    // Capture s_hat_v_c so the open skips fold_1b_rows for the c-claim.
    let (ag_proof, ag_claim, s_hat_v_c) = {
        let cast = |v: &[F128]| -> &[u8] {
            unsafe { from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
        };
        prove_capture_s_hat_v_c(
            cast(&a_packed_f128),
            cast(&b_packed_f128),
            cast(&z_packed),
            r1cs.m,
            challenger,
        )
    };
    give_f128(a_packed_f128);
    give_f128(b_packed_f128);

    // ---- Translate AG zerocheck output → lincheck input. Structurally
    // identical to the RS path (`mlv_challenges` binds the m−k_skip non-skip
    // bits low→high, address-ordered), only the skip basis differs (Ag vs Phi8).
    let x_ab =
        r1cs.x_ab_from_multilinear_values(SkipPoint::Ag(ag_claim.r1), &ag_claim.mlv_challenges);

    let (lc_proof, lc_claim, z_vec_pre) = prove_padded_capture_z_vec(
        &z_packed_lincheck,
        r1cs.m,
        r1cs.k_log,
        r1cs.k_skip,
        r1cs.useful_bits,
        lincheck_circuit,
        &x_ab,
        challenger,
    );
    drop(z_packed_lincheck);

    let ab = ZClaim {
        point: r1cs.ab_claim_point(lc_claim.r_inner_skip, &lc_claim.r_inner_rest, &x_ab.x_outer),
        value: lc_claim.w,
    };
    // c-claim: ĉ = ẑ (C = I). Skip = r₁ (AG), rest = ag_claim.r_rest
    // (friendly ‖ outer); value = ⟨base(r₁), w̄⟩ (κ already in w̄).
    let c = ZClaim {
        point: r1cs.c_claim_point(SkipPoint::Ag(ag_claim.r1), &ag_claim.r_rest),
        value: ag_claim.c_eval,
    };

    // AB s_hat_v from lincheck's pre-sumcheck z_vec (basis-agnostic: it folds
    // the witness bits, the skip weights enter only at claim_check). The c
    // s_hat_v was captured during the AG round-1 c-scan.
    let s_hat_v_ab = if r1cs.k_log >= LOG_PACKING {
        Some(s_hat_v_from_z_vec(&z_vec_pre, &lc_claim.r_inner_rest[1..]))
    } else {
        None
    };

    let padding = r1cs.padding_spec();
    let pre_ab: Option<&[F128]> = s_hat_v_ab.as_deref();
    let pre_c: Option<&[F128]> = Some(s_hat_v_c.as_slice());
    let pcs_open = open_claims_with_precomputed_ligerito(
        z_packed,
        &prover_data,
        &commitment,
        &[ab.clone(), c.clone()],
        &[pre_ab, pre_c],
        &padding,
        &lig_config,
        pcs_params.opening_grinding(),
        challenger,
    );

    let proof = R1csProofLigeritoAg {
        ag: ag_proof,
        lincheck: lc_proof,
        pcs_open,
    };
    let claim = R1csClaim { ab, c };
    (proof, commitment, claim)
}

/// Everything the prover produces *before* the PCS open: the zerocheck +
/// lincheck sub-proofs, the two base z-claims (`ab`, `c`), and the retained
/// commitment / prover-data / packed witness needed to open more claims.
///
/// The generic seam: `prove_fast_ligerito_from_witness` = `prove_fast_core` +
/// `open_claims([ab, c])`; a relation wrapper (e.g. the hash chain) runs the
/// same core, derives extra z-claims, and calls `open_claims([ab, c, …])`.
pub struct ProveCore {
    pub zc_proof: ZerocheckProof,
    pub lc_proof: LincheckProof,
    pub ab: ZClaim,
    pub c: ZClaim,
    pub commitment: Commitment,
    pub prover_data: ProverData,
    pub z_packed: Vec<F128>,
    /// Precomputed `s_hat_v` for the AB claim — derived from lincheck's
    /// pre-sumcheck `z_vec` via [`pcs::ring_switch::s_hat_v_from_z_vec`].
    /// Skips `fold_1b_rows` for the AB claim at PCS-open time.
    ///
    /// `None` when `k_log < LOG_PACKING` (the kernel needs `z_vec.len() ==
    /// 2^LOG_PACKING * 2^tail.len()`, which requires `k_log >= LOG_PACKING`).
    /// Real R1CS instances have `k_log >= 16` so this branch only fires in
    /// tiny test setups.
    pub s_hat_v_ab: Option<Vec<F128>>,
    /// Precomputed `s_hat_v` for the C claim — produced by zerocheck round 1's
    /// two-bank fusion kernel (one extra `vld1q+veorq` per chunk-lane-b_med
    /// vs the original single-bank C-side). Skips `fold_1b_rows` for the C
    /// claim at PCS-open time.
    pub s_hat_v_c: Vec<F128>,
}

/// Run commit → bind → zerocheck → lincheck and build the base claims, stopping
/// just before the PCS open. See [`ProveCore`].
pub fn prove_fast_core<Ch: Challenger>(
    r1cs: &BlockR1cs,
    pcs_params: &PcsParams,
    z_packed: Vec<F128>,
    a_packed_f128: Vec<F128>,
    b_packed_f128: Vec<F128>,
    z_packed_lincheck: Vec<u8>,
    lincheck_circuit: &dyn LincheckCircuit,
    challenger: &mut Ch,
) -> ProveCore {
    prove_fast_core_with_codeword(
        r1cs,
        pcs_params,
        z_packed,
        a_packed_f128,
        b_packed_f128,
        z_packed_lincheck,
        lincheck_circuit,
        None,
        challenger,
    )
}

/// [`prove_fast_core`] with an optional pre-faulted codeword buffer (see
/// [`pcs::prefault_codeword_during`]). When `Some`, the commit reuses it via
/// [`pcs::commit_into`] instead of allocating — the alloc was already done,
/// overlapped with witness generation. When `None`, behaves exactly like
/// [`prove_fast_core`] (commit allocates inline).
#[allow(clippy::too_many_arguments)]
fn prove_fast_core_with_codeword<Ch: Challenger>(
    r1cs: &BlockR1cs,
    pcs_params: &PcsParams,
    z_packed: Vec<F128>,
    a_packed_f128: Vec<F128>,
    b_packed_f128: Vec<F128>,
    z_packed_lincheck: Vec<u8>,
    lincheck_circuit: &dyn LincheckCircuit,
    prefaulted_codeword: Option<Vec<F128>>,
    challenger: &mut Ch,
) -> ProveCore {
    refuse_zk_single_table(pcs_params);
    let (commitment, prover_data) = match prefaulted_codeword {
        Some(buf) => commit_into(&z_packed, pcs_params, buf),
        None => commit(&z_packed, pcs_params),
    };
    bind_statement(challenger, r1cs, &commitment);

    let padding = r1cs.padding_spec();
    let (zc_proof, zc_claim, s_hat_v_c) = {
        // Zero-cost &[u8] views of the F128 buffers; c aliases z (C = I).
        let a_packed: &[u8] = unsafe {
            from_raw_parts(
                a_packed_f128.as_ptr() as *const u8,
                a_packed_f128.len() * size_of::<F128>(),
            )
        };
        let b_packed: &[u8] = unsafe {
            from_raw_parts(
                b_packed_f128.as_ptr() as *const u8,
                b_packed_f128.len() * size_of::<F128>(),
            )
        };
        let c_packed: &[u8] = unsafe {
            from_raw_parts(
                z_packed.as_ptr() as *const u8,
                z_packed.len() * size_of::<F128>(),
            )
        };
        prove_packed_padded_capture_s_hat_v_c_with_grinding(
            a_packed,
            b_packed,
            c_packed,
            r1cs.m,
            &padding,
            pcs_params.zerocheck_grinding(),
            challenger,
        )
    };
    // Nothing downstream reads a/b (zerocheck consumed them in rounds 1–2);
    // recycle the two buffers (2 × 2^(m-3) bytes — 128 MB at m = 29) instead
    // of carrying them through lincheck and the PCS open.
    give_f128(a_packed_f128);
    give_f128(b_packed_f128);

    let x_ab =
        r1cs.x_ab_from_multilinear_values(SkipPoint::Phi8(zc_claim.z), &zc_claim.mlv_challenges);

    // Capture lincheck's pre-sumcheck z_vec so the PCS open can derive the
    // AB-claim's `s_hat_v` from it (skips fold_1b_rows for AB).
    let (lc_proof, lc_claim, z_vec_pre) = prove_padded_capture_z_vec_with_grinding(
        &z_packed_lincheck,
        r1cs.m,
        r1cs.k_log,
        r1cs.k_skip,
        r1cs.useful_bits,
        lincheck_circuit,
        &x_ab,
        pcs_params.lincheck_grinding(),
        challenger,
    );
    // The lincheck stripe copy of z is dead from here on; free it before the
    // PCS open (2^(m-3) bytes — 64 MB at m = 29).
    give_u8(z_packed_lincheck);

    let ab = ZClaim {
        point: r1cs.ab_claim_point(lc_claim.r_inner_skip, &lc_claim.r_inner_rest, &x_ab.x_outer),
        value: lc_claim.w,
    };
    let c = ZClaim {
        point: r1cs.c_claim_point(SkipPoint::Phi8(zc_claim.z), &zc_claim.r_rest),
        value: zc_claim.c_eval,
    };

    // Strided fold of z_vec_pre against the AB-claim suffix's inner-rest tail
    // (everything past prefix0). Byte-identical to `fold_1b_rows` on the AB
    // suffix tensor — see `s_hat_v_from_z_vec`. Skip when k_log < LOG_PACKING
    // (only test setups; real R1CS has k_log >= 16).
    let s_hat_v_ab = if r1cs.k_log >= LOG_PACKING {
        Some(s_hat_v_from_z_vec(&z_vec_pre, &lc_claim.r_inner_rest[1..]))
    } else {
        None
    };

    ProveCore {
        zc_proof,
        lc_proof,
        ab,
        c,
        commitment,
        prover_data,
        z_packed,
        s_hat_v_ab,
        s_hat_v_c,
    }
}

/// The **mixed-class** union prove entry over the MERGED transport (the
/// only transport since the jagged one was removed): the boolean PIOP, the
/// element PIOP, and one merged opening carrying all four claims — the
/// boolean pair ring-switched, the element pair packed-direct.
///
/// Fiat–Shamir order (every prover message observed before the challenge
/// that depends on it): commit → `bind_statement` → boolean τ → boolean
/// zerocheck → boolean lincheck (α, β_t) → element τ' → element zerocheck →
/// element α' → element lincheck → γ-batched merged opening. Either class
/// may be absent: a boolean-only registry produces `element: None` (and is
/// transcript-identical to [`prove_fast_ligerito_union`] —
/// only the proof struct differs), an element-only one `boolean: None` and
/// an opening with no ring-switched claims at all.
pub fn prove_fast_ligerito_union_mixed_class<Ch: Challenger>(
    union: &UnionInstance<'_>,
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    element_slots: Vec<UnionElementSlotInput<'_>>,
    challenger: &mut Ch,
) -> (R1csProofMixedClassMerged, Commitment, UnionClassClaims) {
    prove_fast_ligerito_union_mixed_class_with_free(
        union,
        pcs_params,
        slots,
        element_slots,
        &[],
        challenger,
    )
}

/// [`prove_fast_ligerito_union_mixed_class`] over a registry with a free
/// region ([`flock_core::schedule::FreeRegion`]): `free_words` holds one word
/// per free word, in the region's column-major order
/// ([`flock_core::union::UnionInstance::free_word_range`]), and is committed
/// with the witness. No PIOP reads it, so the proof is a proof of the same
/// relation with these words appended to the commitment. Verify with
/// [`flock_core::verifier::verify_ligerito_union_mixed_class`].
///
/// `free_words.len()` must equal the union's free word count; an empty slice
/// on a registry without a free region is
/// [`prove_fast_ligerito_union_mixed_class`] byte for byte.
pub fn prove_fast_ligerito_union_mixed_class_with_free<Ch: Challenger>(
    union: &UnionInstance<'_>,
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    element_slots: Vec<UnionElementSlotInput<'_>>,
    free_words: &[F128],
    challenger: &mut Ch,
) -> (R1csProofMixedClassMerged, Commitment, UnionClassClaims) {
    prove_fast_ligerito_union_mixed_class_with_pad_claim(
        union,
        pcs_params,
        slots,
        element_slots,
        free_words,
        &SparseClaim::default(),
        challenger,
    )
}

/// [`prove_fast_ligerito_union_mixed_class_with_free`] whose merged opening
/// also proves the pad claim `pad_claim` on the free words, as in
/// [`prove_fast_ligerito_union_circuit_with_pad_claim`]. Verify with
/// [`flock_core::verifier::verify_ligerito_union_mixed_class_with_pad_claim`].
/// With an empty claim this is
/// [`prove_fast_ligerito_union_mixed_class_with_free`] byte for byte.
pub fn prove_fast_ligerito_union_mixed_class_with_pad_claim<Ch: Challenger>(
    union: &UnionInstance<'_>,
    pcs_params: &PcsParams,
    slots: Vec<UnionSlotProverInput<'_>>,
    element_slots: Vec<UnionElementSlotInput<'_>>,
    free_words: &[F128],
    pad_claim: &SparseClaim,
    challenger: &mut Ch,
) -> (R1csProofMixedClassMerged, Commitment, UnionClassClaims) {
    let (out, commitment) = prove_union_with_binding(
        union,
        UnionProveBinding::Mixed,
        pcs_params,
        slots,
        element_slots,
        free_words,
        pad_claim,
        challenger,
    );
    let UnionProveOutput {
        boolean,
        element,
        wiring,
        pcs_open,
        zk: _,
    } = out;
    let pcs_open = pcs_open.expect("the clear entries make the clear opening");
    debug_assert!(wiring.is_none(), "the Mixed binding runs no wiring");
    let (bool_proof, bool_claim) = match boolean {
        Some((p, c)) => (Some(p.expect_rs()), Some(c)),
        None => (None, None),
    };
    let (el_proof, el_claim) = match element {
        Some((p, c)) => (Some(p), Some(c)),
        None => (None, None),
    };
    (
        R1csProofMixedClassMerged {
            boolean: bool_proof,
            element: el_proof,
            pcs_open,
        },
        commitment,
        UnionClassClaims {
            boolean: bool_claim,
            element: el_claim,
        },
    )
}
