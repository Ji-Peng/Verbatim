//! The union circuit proof with one-time padded zerocheck, lincheck and
//! wiring messages and the triple check on their products: the first stage
//! of the zero-knowledge mode.
//!
//! # What the mode does
//!
//! The registry carries a free region (words of the committed vector that no
//! table, constraint or PIOP claim touches). Its first words form the pad
//! tape ([`stage1_tape`]), four chains in this order:
//!
//! - the main chain: the Boolean zerocheck's [`zk_pad_count`] pads followed
//!   by the union lincheck's [`union_lincheck_pad_count`];
//! - its triple chain: the five words `p, u, v, w0, w1` of the zerocheck's
//!   product `â(r)·b̂(r)`;
//! - the wiring chain (the wiring argument runs on its own forked
//!   transcript): the wiring's product GKR, its gathers and its bus, in the
//!   order of [`WiringZkLayout`];
//! - the wiring triple chain: five words per product of two padded messages
//!   the wiring's verifier forms (two per GKR layer, two more for a bit
//!   bus's leaf layer).
//!
//! Every message of these PIOPs except the grand-product roots and public
//! values is sent as `m + h`. The verifier replays them on affine forms in
//! the pads ([`replay_boolean_padded`], [`replay_wiring_padded`]),
//! linearizes each product of two padded messages with its triple word `p`,
//! ties the class claim values (and a bit bus's claim value) to the public
//! values the ring switch derives from `s_hat_v`, discharges every
//! `p = h_a·h_b` with the triple check ([`crate::zk::triples`]), batches all
//! resulting linear constraints with one challenge `χ` and hands the batched
//! claim `⟨λ, h⟩ = c*` to the merged opening as its sparse claim. A padded
//! gather value `v' = v + h` reaches the opening as the claim
//! `q̂(point) + q[h] = v'` (its pad word joins the claim's weight).
//!
//! The grand-product roots are sent in the clear; they are uniform when the
//! circuit carries the mask table's blinding words (a wiring blinding word
//! kept in the wiring product, and a bus blinding word read by one send and
//! one receive port of the tuple bus or of the bit bus).
//!
//! # What is still sent in the clear
//!
//! This mode is **not zero knowledge** end to end. Besides the padded
//! messages and the triple answers (uniform), a proof carries, unchanged and
//! unpadded: the ring-switching vectors `s_hat_v` (hence the claim values;
//! uniform only under the bit masks' rank condition, which this path does
//! not test), the grand-product roots (uniform only with the blinding
//! words), every message of the element-table PIOP, the merged sum-check
//! rounds and `q_eval`, and the whole Ligerito opening (unmasked level-0
//! rows, unsalted leaves).
//!
//! # Transcript order (after the statement binding, which absorbs the
//! zero-knowledge label)
//!
//! 1. the wiring argument forks off and runs padded on its child chain;
//! 2. the padded zerocheck, then the padded lincheck, on the parent chain;
//! 3. the wiring child merges; the element PIOP runs (clear);
//! 4. [`ZK_STAGE1_CLOSE_LABEL`], the AB claim value, the C claim value and,
//!    with a bit bus, its claim value;
//! 5. the triple check: [`crate::zk::TRIPLE_CHECK_LABEL`], grinding of
//!    [`crate::zk::triple_grinding_bits`]`(K)` bits and the challenge `ε`,
//!    the answers `α_i, β_i` (one slice; the main chain's product first,
//!    then the wiring's in product order), grinding of
//!    [`crate::zk::batching_grinding_bits`]`(N_c)` bits and the batching
//!    challenge `χ` (both nonces in [`TripleCheckProof`]);
//! 6. the merged opening with the sparse claim and the gather pads (its
//!    transcript is unchanged).
//!
//! The constraints are batched in this order: the zerocheck's two (the C
//! evaluation and the final sum-check test, which carries the triple word
//! `p`), the lincheck's one, the wiring's (per GKR layer its gate test, the
//! two input tests, the recombination, `f = g`; then the bus's: per GKR
//! layer its gate test and the two side recombinations, or for a bit bus the
//! leaf-layer and the column tests), the AB claim tie, the C claim tie, the
//! bit bus's claim tie, then three per product (`u + ε·h_a = α`,
//! `v + ε·h_b = β`, `w0 + ε·w1 + ε²·p = α·β`).

use serde::{Deserialize, Serialize};

use super::{FlockVerifyError, UnionVerifyBinding, verify_merged_opening, verify_union_piops};
pub use crate::circuit::WiringZkLayout;
use crate::{
    challenger::Challenger,
    circuit::{
        Circuit, WiringProof, WiringProofZk, verify_wiring_claims_in_mode,
        verify_wiring_claims_zk_dual_in_mode,
    },
    field::F128,
    lincheck::{
        LincheckCircuit, LincheckClaim, MatrixAssertion, QuirkyPoint, SkipPoint,
        union_lincheck_pad_count, verify_union_deferred_zk_with_grinding,
    },
    pcs::{
        Commitment, LOG_PACKING, PcsOpenError, PcsParams,
        ring_switch::{RingSwitchProof, build_claim_weights_from_skip, claim_check},
    },
    proof::{BooleanPiopProof, R1csProofCircuitMerged, UnionClassClaims},
    schedule::FreeRegion,
    union::UnionInstance,
    zerocheck::{verify_with_grinding_generic, zk_pad_count},
    zk::{
        Aff, ConstraintCollector, ConstraintSink, DeferredTriples, PadChain, PadIndex, PadTape,
        PaddedInbox, SparseClaim, TRIPLE_WORDS, TripleCheckOutcome, TripleCheckProof, TripleSlot,
        ZkError, check_triple_slots, derive_triple_words, plan_triples, prove_triple_check,
        verify_triple_check,
    },
};

/// Label absorbed before the claim values and the triple check.
pub const ZK_STAGE1_CLOSE_LABEL: &[u8] = b"flock-zk-stage1-close-v3";

/// Number of products of two padded messages on the main chain: the
/// zerocheck's final `â(r)·b̂(r)`. The wiring's are counted by
/// [`WiringZkLayout`].
pub const STAGE1_MAIN_PRODUCTS: usize = 1;

/// The label the zerocheck's verifier gives its product (part of a
/// [`TripleSlot`]).
const ZEROCHECK_PRODUCT_LABEL: &str = "zerocheck final product";

/// A circuit proof in stage-one zero-knowledge mode.
///
/// `inner.boolean` holds the padded zerocheck and lincheck (the lincheck's
/// `matrix_evals` is empty) and `inner.wiring` the padded wiring argument
/// (roots and `s_sigma_eval` clear); the element PIOP and the opening are
/// the clear protocol's.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct R1csProofCircuitMergedZkStage1 {
    pub inner: R1csProofCircuitMerged,
    /// The triple check on every product of two padded messages: the `ε`
    /// nonce, the answers `(α, β)` (the zerocheck's product first, then the
    /// wiring's) and the batching nonce.
    pub triple_check: TripleCheckProof,
}

/// The pad tape of the stage-one mode at free-region offset 0: the main
/// chain ([`PadChain::MAIN`], the zerocheck's pads followed by the
/// lincheck's), its triple chain ([`PadChain::TRIPLES`], [`TRIPLE_WORDS`]
/// words per product), the wiring chain ([`PadChain::WIRING`]) and the
/// wiring's triple chain ([`PadChain::WIRING_TRIPLES`]). A function of the
/// public shape only.
pub fn stage1_tape(union: &UnionInstance<'_>, circuit: &Circuit) -> PadTape {
    let wiring = WiringZkLayout::of(circuit);
    PadTape::new(
        0,
        &[
            (PadChain::MAIN, stage1_main_pads(union)),
            (PadChain::TRIPLES, TRIPLE_WORDS * STAGE1_MAIN_PRODUCTS),
            (PadChain::WIRING, wiring.pads),
            (
                PadChain::WIRING_TRIPLES,
                TRIPLE_WORDS * wiring.products.len(),
            ),
        ],
    )
    .expect("four chains of bounded length always lay out")
}

/// Number of pads the stage-one mode consumes on the main chain.
pub fn stage1_main_pads(union: &UnionInstance<'_>) -> usize {
    zk_pad_count(union.m_bool()) + union_lincheck_pad_count(union)
}

/// Number of products of two padded messages the stage-one verifier forms:
/// the zerocheck's and the wiring's.
pub fn stage1_products(circuit: &Circuit) -> usize {
    STAGE1_MAIN_PRODUCTS + WiringZkLayout::of(circuit).products.len()
}

/// A free region large enough for [`stage1_tape`]: columns of height
/// `min(2^ν, words)`. The tape does not depend on the free region, so
/// `union` and `circuit` may be the same statement over the registry
/// without one.
pub fn stage1_free_region(union: &UnionInstance<'_>, circuit: &Circuit) -> FreeRegion {
    let words = stage1_tape(union, circuit).end();
    let height = words.min(1 << union.n_log());
    FreeRegion::new(words.div_ceil(height), height)
}

/// The triple slots of the stage-one mode, as the verifier's replays
/// allocate them: first the product of the pads of `final_a_eval` and
/// `final_b_eval` (the third- and second-to-last pads of the zerocheck) on
/// the triple chain, then the wiring's products ([`WiringZkLayout`]) on the
/// wiring triple chain. A function of the public shape only, so the prover
/// lays out its triples before the commitment.
pub fn stage1_triple_slots(union: &UnionInstance<'_>, circuit: &Circuit) -> Vec<TripleSlot> {
    let tape = stage1_tape(union, circuit);
    let n = zk_pad_count(union.m_bool());
    let pad = |chain, counter| {
        tape.index(chain, counter)
            .expect("the layout's pads are on the tape")
    };
    let mut slots = plan_triples(
        tape.cursor(PadChain::TRIPLES)
            .expect("the stage-one tape has a triple chain"),
        &[(
            pad(PadChain::MAIN, n - 3),
            pad(PadChain::MAIN, n - 2),
            ZEROCHECK_PRODUCT_LABEL,
        )],
    )
    .expect("the triple chain holds one slot per product");
    let factors: Vec<(PadIndex, PadIndex, &'static str)> = WiringZkLayout::of(circuit)
        .products
        .into_iter()
        .map(|(a, b, label)| (pad(PadChain::WIRING, a), pad(PadChain::WIRING, b), label))
        .collect();
    slots.extend(
        plan_triples(
            tape.cursor(PadChain::WIRING_TRIPLES)
                .expect("the stage-one tape has a wiring triple chain"),
            &factors,
        )
        .expect("the wiring triple chain holds one slot per product"),
    );
    slots
}

/// Prover, before the commitment: sets the derived triple words
/// `p = h_a·h_b`, `w0 = u·v`, `w1 = h_a·v + h_b·u` of every stage-one slot
/// in `words` (the free region by free-region offset, otherwise uniform).
/// Returns the slots.
pub fn stage1_derive_triple_words(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    words: &mut [F128],
) -> Result<Vec<TripleSlot>, ZkError> {
    let slots = stage1_triple_slots(union, circuit);
    // Each triple's own words (`p, u, v, w0, w1`) must be used by no other
    // triple and be no factor's pad, or the uniform `u, v` that mask the
    // answers `α, β` would be shared. Checked on every proof.
    check_triple_slots(&slots)?;
    derive_triple_words(&slots, words)?;
    Ok(slots)
}

/// The pad tape of the full zero-knowledge mode ([`super::zk::R1csProofCircuitZk`]),
/// using [`WiringZkLayout::dual_of`] for the dual-fingerprint wiring argument.
pub fn zk_tape(union: &UnionInstance<'_>, circuit: &Circuit) -> PadTape {
    let wiring = WiringZkLayout::dual_of(circuit);
    PadTape::new(
        0,
        &[
            (PadChain::MAIN, stage1_main_pads(union)),
            (PadChain::TRIPLES, TRIPLE_WORDS * STAGE1_MAIN_PRODUCTS),
            (PadChain::WIRING, wiring.pads),
            (
                PadChain::WIRING_TRIPLES,
                TRIPLE_WORDS * wiring.products.len(),
            ),
        ],
    )
    .expect("four chains of bounded length always lay out")
}

/// Free region sized for [`zk_tape`].
pub fn zk_free_region(union: &UnionInstance<'_>, circuit: &Circuit) -> FreeRegion {
    let words = zk_tape(union, circuit).end();
    let height = words.min(1 << union.n_log());
    FreeRegion::new(words.div_ceil(height), height)
}

/// Triple slots allocated by the full zero-knowledge mode's replays.
pub fn zk_triple_slots(union: &UnionInstance<'_>, circuit: &Circuit) -> Vec<TripleSlot> {
    let tape = zk_tape(union, circuit);
    let n = zk_pad_count(union.m_bool());
    let pad = |chain, counter| {
        tape.index(chain, counter)
            .expect("the layout's pads are on the tape")
    };
    let mut slots = plan_triples(
        tape.cursor(PadChain::TRIPLES)
            .expect("the zero-knowledge tape has a triple chain"),
        &[(
            pad(PadChain::MAIN, n - 3),
            pad(PadChain::MAIN, n - 2),
            ZEROCHECK_PRODUCT_LABEL,
        )],
    )
    .expect("the triple chain holds one slot per product");
    let factors: Vec<(PadIndex, PadIndex, &'static str)> = WiringZkLayout::dual_of(circuit)
        .products
        .into_iter()
        .map(|(a, b, label)| (pad(PadChain::WIRING, a), pad(PadChain::WIRING, b), label))
        .collect();
    slots.extend(
        plan_triples(
            tape.cursor(PadChain::WIRING_TRIPLES)
                .expect("the zero-knowledge tape has a wiring triple chain"),
            &factors,
        )
        .expect("the wiring triple chain holds one slot per product"),
    );
    slots
}

/// Prover, before commitment: derives triple words in `words` for [`zk_triple_slots`].
pub fn zk_derive_triple_words(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    words: &mut [F128],
) -> Result<Vec<TripleSlot>, ZkError> {
    let slots = zk_triple_slots(union, circuit);
    check_triple_slots(&slots)?;
    derive_triple_words(&slots, words)?;
    Ok(slots)
}

/// The verifier's view of the padded Boolean PIOP pair, as an affine replay
/// leaves it.
#[derive(Clone, Debug)]
pub struct BooleanReplay {
    /// The zerocheck's skip point (`SkipPoint::Phi8(z)`).
    pub z_skip: SkipPoint,
    /// The zerocheck's `r_rest` (the C claim's point coordinates).
    pub r_rest: Vec<F128>,
    /// The lincheck's input point.
    pub x_ab: QuirkyPoint,
    /// The lincheck's output claim; `w` is affine in the pads.
    pub lincheck: LincheckClaim<Aff>,
    /// The lincheck's matrix assertion until [`Self::discharge_matrix`].
    pub matrix: Option<MatrixAssertion<Aff>>,
    /// The zerocheck's C evaluation, affine in the pads.
    pub c_eval: Aff,
    /// Constraints of the zerocheck, then (once discharged) of the lincheck.
    pub constraints: ConstraintCollector,
    /// The triple slots of the products the replay linearized, in product
    /// order; the triple check discharges them.
    pub triples: Vec<TripleSlot>,
}

impl BooleanReplay {
    /// The AB claim point (the lincheck's output point).
    pub fn ab_point(&self, union: &UnionInstance<'_>) -> QuirkyPoint {
        union.ab_claim_point(
            self.lincheck.r_inner_skip,
            &self.lincheck.r_inner_rest,
            &self.x_ab.x_outer,
        )
    }

    /// The C claim point (the zerocheck's).
    pub fn c_point(&self, union: &UnionInstance<'_>) -> QuirkyPoint {
        union.c_claim_point(self.z_skip, &self.r_rest)
    }

    /// Discharges the lincheck's matrix assertion: its one test (affine in
    /// the pads, with public coefficients) joins the constraints after the
    /// zerocheck's. Kept apart from the replay so that the verifier runs the
    /// O(nnz) matrix work where the clear verifier runs it.
    pub fn discharge_matrix(
        &mut self,
        union: &UnionInstance<'_>,
        circuits: &[&dyn LincheckCircuit],
    ) -> Result<(), FlockVerifyError> {
        let matrix = self
            .matrix
            .take()
            .ok_or(FlockVerifyError::Zk(ZkError::CheckFailed(
                "lincheck matrix discharged twice",
            )))?;
        matrix
            .check_with(union, circuits, &mut self.constraints)
            .map_err(FlockVerifyError::Lincheck)
    }

    /// Every constraint of the padded PIOPs, in batching order: the
    /// Boolean pair's, the wiring's, then the claim ties `w = v_ab`,
    /// `c = v_c` and, with a bit bus, the bus claim's tie to `v_bus` (the
    /// triple check appends its own after these). Requires the matrix
    /// assertion discharged.
    pub fn constraints_with_claims(
        &self,
        wiring: &WiringReplay,
        v_ab: F128,
        v_c: F128,
        v_bus: Option<F128>,
    ) -> Result<ConstraintCollector, ZkError> {
        if self.matrix.is_some() {
            return Err(ZkError::CheckFailed("lincheck matrix not discharged"));
        }
        let mut all = self.constraints.clone();
        all.append(wiring.constraints.clone());
        all.assert_eq(&self.lincheck.w, &Aff::constant(v_ab), "ab claim value")?;
        all.assert_eq(&self.c_eval, &Aff::constant(v_c), "c claim value")?;
        match (&wiring.bit, v_bus) {
            (Some((_, value)), Some(v)) => {
                all.assert_eq(value, &Aff::constant(v), "bit bus claim value")?
            }
            (None, None) => {}
            _ => return Err(ZkError::CheckFailed("bit bus claim value")),
        }
        Ok(all)
    }
}

/// Replays the padded zerocheck and the padded union lincheck on affine
/// forms, reading pads from the main chain of `tape` and linearizing the
/// zerocheck's product with triple words from its triple chain. Advances
/// `challenger` exactly as the clear verifier of the pair does.
///
/// The verifier runs this at its position in the transcript; the prover runs
/// it on a copy of its transcript taken before its zerocheck, to obtain the
/// same constraints. The lincheck's matrix assertion is left in the result;
/// [`BooleanReplay::discharge_matrix`] adds its test to the constraints.
#[allow(clippy::too_many_arguments)]
pub fn replay_boolean_padded<Ch: Challenger>(
    union: &UnionInstance<'_>,
    circuits: &[&dyn LincheckCircuit],
    proof: &BooleanPiopProof,
    pcs_params: &PcsParams,
    tape: &PadTape,
    challenger: &mut Ch,
) -> Result<BooleanReplay, FlockVerifyError> {
    let mut inbox = PaddedInbox::new(tape.cursor(PadChain::MAIN).map_err(FlockVerifyError::Zk)?);
    let mut constraints = ConstraintCollector::new();
    let mut products = DeferredTriples::new(
        tape.cursor(PadChain::TRIPLES)
            .map_err(FlockVerifyError::Zk)?,
    );
    let zc = verify_with_grinding_generic(
        union.m_bool(),
        &proof.zerocheck,
        union.zerocheck_grinding(pcs_params.zerocheck_grinding()),
        challenger,
        &mut inbox,
        &mut constraints,
        &mut products,
    )
    .map_err(FlockVerifyError::Zerocheck)?;
    let z_skip = SkipPoint::Phi8(zc.z);
    let x_ab = union.x_ab_from_multilinear_values(z_skip, &zc.mlv_challenges);
    let (lincheck, matrix) = verify_union_deferred_zk_with_grinding(
        union,
        circuits,
        &x_ab,
        zc.a_eval,
        zc.b_eval,
        &proof.lincheck,
        pcs_params.lincheck_grinding(),
        &mut inbox,
        challenger,
    )
    .map_err(FlockVerifyError::Lincheck)?;
    inbox
        .cursor()
        .expect_consumed(stage1_main_pads(union))
        .map_err(FlockVerifyError::Zk)?;
    products
        .cursor()
        .expect_consumed(TRIPLE_WORDS * STAGE1_MAIN_PRODUCTS)
        .map_err(FlockVerifyError::Zk)?;
    Ok(BooleanReplay {
        z_skip,
        r_rest: zc.r_rest,
        x_ab,
        lincheck,
        matrix: Some(matrix),
        c_eval: zc.c_eval,
        constraints,
        triples: products.into_slots(),
    })
}

/// The verifier's view of the padded wiring argument, as an affine replay
/// leaves it.
#[derive(Clone, Debug)]
pub struct WiringReplay {
    /// The gather claims in the opening's order (the wiring's gathers, its
    /// public columns, a tuple bus's gathers), values affine in the pads:
    /// `sent + h` for a padded gather, a constant for a public column.
    pub gather: Vec<(Vec<F128>, Aff)>,
    /// A bit bus's claim point and value (affine in the slices' pads).
    pub bit: Option<(QuirkyPoint, Aff)>,
    /// The wiring's and the bus's constraints, in recording order.
    pub constraints: ConstraintCollector,
    /// The triple slots of the products the replay linearized, in product
    /// order.
    pub triples: Vec<TripleSlot>,
}

impl WiringReplay {
    /// The gather claims as the opening takes them: `(point, sent value)`,
    /// and per padded claim `(index among these claims, pad)`. A value that
    /// is neither a constant nor `sent + h` for one pad is refused.
    #[allow(clippy::type_complexity)]
    pub fn opening_claims(
        &self,
    ) -> Result<(Vec<(Vec<F128>, F128)>, Vec<(usize, PadIndex)>), ZkError> {
        let mut claims = Vec::with_capacity(self.gather.len());
        let mut pads = Vec::new();
        for (i, (point, value)) in self.gather.iter().enumerate() {
            if let Some(c) = value.as_constant() {
                claims.push((point.clone(), c));
                continue;
            }
            match value.as_single_pad() {
                Some((sent, pad, coeff)) if coeff == F128::ONE => {
                    claims.push((point.clone(), sent));
                    pads.push((i, pad));
                }
                _ => return Err(ZkError::NonlinearOperand("gather claim value")),
            }
        }
        Ok((claims, pads))
    }
}

/// Replays the padded wiring argument (with its bus) on affine forms,
/// reading pads from the wiring chain of `tape` and linearizing its
/// products with triple words from the wiring triple chain. Advances
/// `challenger` (the wiring's child transcript) exactly as the clear
/// verifier does. The prover runs it on a copy of its child transcript to
/// obtain the same constraints.
pub fn replay_wiring_padded<Ch: Challenger>(
    circuit: &Circuit,
    public: &[F128],
    proof: &WiringProof,
    pcs_params: &PcsParams,
    tape: &PadTape,
    challenger: &mut Ch,
) -> Result<WiringReplay, FlockVerifyError> {
    let layout = WiringZkLayout::of(circuit);
    let mut inbox = PaddedInbox::new(
        tape.cursor(PadChain::WIRING)
            .map_err(FlockVerifyError::Zk)?,
    );
    let mut constraints = ConstraintCollector::new();
    let mut products = DeferredTriples::new(
        tape.cursor(PadChain::WIRING_TRIPLES)
            .map_err(FlockVerifyError::Zk)?,
    );
    let (gather, bit) = verify_wiring_claims_in_mode(
        circuit,
        public,
        proof,
        pcs_params.product_gkr_grinding(),
        challenger,
        &mut inbox,
        &mut constraints,
        &mut products,
    )
    .map_err(FlockVerifyError::Wiring)?;
    inbox
        .cursor()
        .expect_consumed(layout.pads)
        .map_err(FlockVerifyError::Zk)?;
    products
        .cursor()
        .expect_consumed(TRIPLE_WORDS * layout.products.len())
        .map_err(FlockVerifyError::Zk)?;
    Ok(WiringReplay {
        gather,
        bit,
        constraints,
        triples: products.into_slots(),
    })
}

/// Dual-fingerprint counterpart of [`replay_wiring_padded`] for [`WiringProofZk`].
pub fn replay_wiring_padded_dual<Ch: Challenger>(
    circuit: &Circuit,
    public: &[F128],
    proof: &WiringProofZk,
    pcs_params: &PcsParams,
    tape: &PadTape,
    challenger: &mut Ch,
) -> Result<WiringReplay, FlockVerifyError> {
    let layout = WiringZkLayout::dual_of(circuit);
    let mut inbox = PaddedInbox::new(
        tape.cursor(PadChain::WIRING)
            .map_err(FlockVerifyError::Zk)?,
    );
    let mut constraints = ConstraintCollector::new();
    let mut products = DeferredTriples::new(
        tape.cursor(PadChain::WIRING_TRIPLES)
            .map_err(FlockVerifyError::Zk)?,
    );
    let (gather, bit) = verify_wiring_claims_zk_dual_in_mode(
        circuit,
        public,
        proof,
        pcs_params.product_gkr_grinding(),
        challenger,
        &mut inbox,
        &mut constraints,
        &mut products,
    )
    .map_err(FlockVerifyError::Wiring)?;
    inbox
        .cursor()
        .expect_consumed(layout.pads)
        .map_err(FlockVerifyError::Zk)?;
    products
        .cursor()
        .expect_consumed(TRIPLE_WORDS * layout.products.len())
        .map_err(FlockVerifyError::Zk)?;
    Ok(WiringReplay {
        gather,
        bit,
        constraints,
        triples: products.into_slots(),
    })
}

fn absorb_close<Ch: Challenger>(challenger: &mut Ch, v_ab: F128, v_c: F128, v_bus: Option<F128>) {
    challenger.observe_label(ZK_STAGE1_CLOSE_LABEL);
    challenger.observe_f128(v_ab);
    challenger.observe_f128(v_c);
    if let Some(v) = v_bus {
        challenger.observe_f128(v);
    }
}

/// Prover side of steps 4–5 of the transcript order: absorbs the claim
/// values, then runs the triple check on `slots` over the free-region
/// contents `words`. The triple constraints are appended to `constraints`
/// (the padded PIOPs' constraints with the claim ties, in batching order);
/// the outcome's claim batches all of them.
pub fn close_prove<Ch: Challenger>(
    challenger: &mut Ch,
    v_ab: F128,
    v_c: F128,
    v_bus: Option<F128>,
    slots: &[TripleSlot],
    words: &[F128],
    constraints: &mut ConstraintCollector,
) -> Result<(TripleCheckProof, TripleCheckOutcome), ZkError> {
    absorb_close(challenger, v_ab, v_c, v_bus);
    prove_triple_check(slots, words, constraints, challenger)
}

/// Verifier side of [`close_prove`]: returns the outcome whose claim the
/// merged opening must prove.
pub fn close_verify<Ch: Challenger>(
    challenger: &mut Ch,
    v_ab: F128,
    v_c: F128,
    v_bus: Option<F128>,
    slots: &[TripleSlot],
    proof: &TripleCheckProof,
    constraints: &mut ConstraintCollector,
) -> Result<TripleCheckOutcome, FlockVerifyError> {
    absorb_close(challenger, v_ab, v_c, v_bus);
    verify_triple_check(slots, proof, constraints, challenger).map_err(FlockVerifyError::Zk)
}

/// The claim value the ring switch derives from `s_hat_v` for a claim at
/// `point`: the value the opening checks a ring-switched claim against.
pub fn ring_switch_claim_value(
    point: &QuirkyPoint,
    proof: &RingSwitchProof,
) -> Result<F128, FlockVerifyError> {
    let x0 = point
        .x_inner_rest
        .first()
        .or(point.x_outer.first())
        .copied();
    match x0 {
        Some(x0) if proof.s_hat_v.len() == 1 << LOG_PACKING => {
            let skip_w = point.z_skip.weights(LOG_PACKING - 1);
            Ok(claim_check(
                &build_claim_weights_from_skip(&skip_w, x0),
                &proof.s_hat_v,
            ))
        }
        _ => Err(FlockVerifyError::PcsOpen(PcsOpenError::Assist)),
    }
}

/// What [`verify_union_piops`] needs to replay the Boolean pair and the
/// wiring in stage-one mode, and where it leaves the replays.
pub(super) struct ZkBooleanHook<'a> {
    pub(super) tape: &'a PadTape,
    pub(super) out: Option<BooleanReplay>,
    pub(super) wiring: Option<WiringReplay>,
}

/// Verifies a circuit proof made by
/// `flock_prover::prover::prove_fast_ligerito_union_circuit_zk_stage1`.
///
/// Requires `pcs_params.zk`, at least one Boolean type, and a free region of
/// at least [`stage1_tape`]`(union, circuit).end()` words. Accepting such a proof
/// establishes the same statement as [`super::verify_ligerito_union_circuit`];
/// the proof is not yet zero knowledge end to end (see the module
/// documentation). The returned claims carry the public claim values derived
/// from `s_hat_v`.
#[allow(clippy::too_many_arguments)]
pub fn verify_ligerito_union_circuit_zk_stage1<Ch: Challenger>(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    public: &[F128],
    circuits: &[&dyn LincheckCircuit],
    commitment: &Commitment,
    proof: &R1csProofCircuitMergedZkStage1,
    pcs_params: &PcsParams,
    challenger: &mut Ch,
) -> Result<UnionClassClaims, FlockVerifyError> {
    verify_zk_stage1_inner(
        union,
        circuit,
        public,
        circuits,
        commitment,
        proof,
        pcs_params,
        &|_| {},
        challenger,
    )
}

/// [`verify_ligerito_union_circuit_zk_stage1`] with `tamper` applied to the
/// batched pad claim before the opening. A test aid: it shows that the
/// opening, not some earlier check, binds the claim.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn verify_ligerito_union_circuit_zk_stage1_tampered<Ch: Challenger>(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    public: &[F128],
    circuits: &[&dyn LincheckCircuit],
    commitment: &Commitment,
    proof: &R1csProofCircuitMergedZkStage1,
    pcs_params: &PcsParams,
    tamper: &dyn Fn(&mut SparseClaim),
    challenger: &mut Ch,
) -> Result<UnionClassClaims, FlockVerifyError> {
    verify_zk_stage1_inner(
        union, circuit, public, circuits, commitment, proof, pcs_params, tamper, challenger,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_zk_stage1_inner<Ch: Challenger>(
    union: &UnionInstance<'_>,
    circuit: &Circuit,
    public: &[F128],
    circuits: &[&dyn LincheckCircuit],
    commitment: &Commitment,
    proof: &R1csProofCircuitMergedZkStage1,
    pcs_params: &PcsParams,
    tamper: &dyn Fn(&mut SparseClaim),
    challenger: &mut Ch,
) -> Result<UnionClassClaims, FlockVerifyError> {
    if !pcs_params.zk {
        return Err(FlockVerifyError::ZkUnsupported(
            "the stage-one zero-knowledge entry requires PcsParams::zk",
        ));
    }
    if union.num_boolean() == 0 {
        return Err(FlockVerifyError::ZkUnsupported(
            "the stage-one zero-knowledge mode needs a Boolean table",
        ));
    }
    let tape = stage1_tape(union, circuit);
    if union.free_word_count() < tape.end() {
        return Err(FlockVerifyError::ZkUnsupported(
            "the free region is smaller than the pad tape",
        ));
    }
    if !circuit.check_instance(union) || !circuit.check_public(public) {
        return Err(FlockVerifyError::CircuitMismatch);
    }
    let inner = &proof.inner;
    if inner.boolean.is_none() || inner.element.is_some() != union.has_element() {
        return Err(FlockVerifyError::ClassMismatch);
    }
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
            inner.boolean.as_ref().map(super::BooleanPiopRef::Rs),
            inner.element.as_ref(),
            Some(super::WiringRef::Single(&inner.wiring)),
            false,
            pcs_params,
            Some(&mut hook),
            challenger,
        )?;
    debug_assert!(
        matrix.is_none(),
        "the padded lincheck discharges its matrix"
    );
    if let Some(a) = el_matrix {
        a.check_reported(union).map_err(FlockVerifyError::Element)?;
    }
    let mut replay = hook
        .out
        .take()
        .expect("the stage-one hook replays the Boolean pair");
    let wiring = hook
        .wiring
        .take()
        .expect("the stage-one hook replays the wiring");
    // The matrix discharge runs after the replay, as the clear entries do.
    replay.discharge_matrix(union, circuits)?;
    let ring_switches = &inner.pcs_open.ring_switches;
    if ring_switches.len() != 2 + usize::from(bit.is_some()) {
        return Err(FlockVerifyError::PcsOpen(PcsOpenError::Assist));
    }
    let bool_claim = claims
        .boolean
        .as_mut()
        .expect("a Boolean registry yields a Boolean claim");
    let v_ab = ring_switch_claim_value(&bool_claim.ab.point, &ring_switches[0])?;
    let v_c = ring_switch_claim_value(&bool_claim.c.point, &ring_switches[1])?;
    bool_claim.ab.value = v_ab;
    bool_claim.c.value = v_c;
    // A bit bus's claim value is the one the opening's own slices give;
    // the padded bus value is tied to it below.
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
    let outcome = close_verify(
        challenger,
        v_ab,
        v_c,
        v_bus,
        &slots,
        &proof.triple_check,
        &mut constraints,
    )?;
    let mut pad_claim = outcome.claim;
    tamper(&mut pad_claim);
    // The padded gathers are the last packed-direct claims (after the
    // element PIOP's); their pad words join their weights in the opening.
    let (_, gather_pads) = wiring.opening_claims().map_err(FlockVerifyError::Zk)?;
    let offset = packed_direct_points.len() - wiring.gather.len();
    let free = union.free_word_range();
    let claim_pads: Vec<(usize, usize)> = gather_pads
        .into_iter()
        .map(|(i, pad)| (offset + i, free.start + pad.0))
        .collect();
    verify_merged_opening(
        union,
        commitment,
        &claims,
        &packed_direct_points,
        &claim_pads,
        bit.as_ref(),
        &inner.pcs_open,
        pcs_params,
        &pad_claim,
        challenger,
        None,
    )
}
