//! The stage-one zero-knowledge circuit proof end to end: padded zerocheck
//! and lincheck messages and the triple check on the zerocheck's product,
//! verified through the affine-form verifiers and one sparse pad claim in the
//! merged opening.
//!
//! Two circuits, each at `2^22` committed bits (the smallest embedded
//! Ligerito config):
//!
//! - a single-table Boolean batch: SHA-256 compressions whose chaining
//!   inputs are wired to the public IV, messages and outputs private;
//! - a multi-table wired hash chain with a public digest: two chained
//!   SHA-256 compressions, a second Boolean table that splices a private
//!   word with a public padding word into the last block's message, and the
//!   final chaining value published.
//!
//! The product of the zerocheck's two final values is discharged by the
//! triple check (five free-region words, a challenge `ε` and two uniform
//! answers). The tests check soundness of the padded path and of the triple
//! check, and the pad-independence and coupling properties of every padded
//! message and of the triple answers. Other parts of the proof (ring
//! switching, wiring, element PIOP, merged opening) are still in the clear.
//!
//! Run with `cargo test --release -p flock-prover --test it zk_m1::`; the
//! measurement is `-- --ignored --nocapture zk_stage1_measure`.

use std::{array::from_fn, time::Instant};

use rayon::prelude::*;

use bincode::serialized_size;
use flock_core::{
    circuit::{
        Cell, Circuit,
        boolean::{BooleanGate, CircuitBuilder, ColumnRole, ColumnSchema, ColumnVisitor},
        builder::GateType,
    },
    field::F128,
    lincheck::LincheckCircuit,
    pcs::{
        Commitment, PcsOpenError, PcsParams,
        ligerito::{LigeritoProfile, embedded_initial_k_or_default},
    },
    proof::{R1csProofCircuitMerged, UnionClassClaims},
    r1cs::BlockR1cs,
    schedule::{IoWord, Registry, TableType},
    test_rng::Rng,
    union::UnionInstance,
    verifier::{
        FlockVerifyError, verify_ligerito_union_circuit, verify_ligerito_union_circuit_deferred,
        zk_stage1::{
            R1csProofCircuitMergedZkStage1, STAGE1_MAIN_PRODUCTS, stage1_derive_triple_words,
            stage1_free_region, stage1_main_pads, stage1_products, stage1_tape,
            stage1_triple_slots, verify_ligerito_union_circuit_zk_stage1,
            verify_ligerito_union_circuit_zk_stage1_tampered,
        },
    },
    zerocheck::{ZerocheckProof, zk_pad_count},
    zk::{LinearConstraint, PadChain, PadIndex, TRIPLE_CONSTRAINTS, TRIPLE_WORDS},
};
use flock_prover::{
    challenger::{Challenger, FsChallenger, RandomChallenger},
    prover::{
        UnionSlotProverInput, ZkStage1Record, prove_fast_ligerito_union_circuit,
        prove_fast_ligerito_union_circuit_with_free, prove_fast_ligerito_union_circuit_zk_stage1,
        prove_fast_ligerito_union_circuit_zk_stage1_with_free_words,
    },
    r1cs_hashes::sha2::{
        SHA256_IV, build_block_r1cs, generate_witness_batch_major_partial, sha256_compress,
    },
};

const DOMAIN: &[u8] = b"flock-zk-m1-test-v0";
const NU: usize = 7;
const COIN_SEED: u64 = 0x5EED_2B1A;

fn fs() -> FsChallenger {
    FsChallenger::new(DOMAIN)
}

fn coins() -> RandomChallenger {
    RandomChallenger::new(COIN_SEED)
}

fn pcs_params(union: &UnionInstance<'_>, zk: bool) -> PcsParams {
    let log_batch_size = embedded_initial_k_or_default(union.dense_m(), LigeritoProfile::Fast);
    PcsParams {
        m: union.dense_m(),
        log_inv_rate: 1,
        log_batch_size,
        profile: LigeritoProfile::Fast,
        num_lanes: union.commit_lanes(log_batch_size),
        merkle_hash: Default::default(),
        zk,
    }
}

fn pack_u32_words(u32s: &[u32]) -> Vec<F128> {
    u32s.chunks(4)
        .map(|c| {
            F128::new(
                c[0] as u64 | ((c[1] as u64) << 32),
                c[2] as u64 | ((c[3] as u64) << 32),
            )
        })
        .collect()
}

fn unpack_word(w: F128) -> [u32; 4] {
    [
        w.lo as u32,
        (w.lo >> 32) as u32,
        w.hi as u32,
        (w.hi >> 32) as u32,
    ]
}

/// SHA-256's chaining-gate IO schema: `h0,h1`, `m0..m3`, then `o0,o1`.
fn sha2_schema() -> Vec<IoWord> {
    vec![
        IoWord::input(0),
        IoWord::input(1),
        IoWord::input(4),
        IoWord::input(5),
        IoWord::input(6),
        IoWord::input(7),
        IoWord::output(2),
        IoWord::output(3),
    ]
}
const SHA_H0: usize = 0;
const SHA_H1: usize = 1;
const SHA_M0: usize = 2;
const SHA_O0: usize = 6;
const SHA_O1: usize = 7;

// ---------------------------------------------------------------------------
// The splice gate: `out` takes the low `SPLICE_BITS` bits from `raw` and the
// rest from `pad`.
// ---------------------------------------------------------------------------

const SPLICE_BITS: usize = 40;

struct SpliceCols<T> {
    raw: [T; 128],
    pad: [T; 128],
    out: [T; 128],
}

struct SpliceSchema;

impl ColumnSchema for SpliceSchema {
    type Cols<T> = SpliceCols<T>;

    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> SpliceCols<V::Value> {
        SpliceCols {
            raw: v.word_aligned("raw", ColumnRole::Input, 128),
            pad: v.word_aligned("pad", ColumnRole::Input, 128),
            out: v.word_aligned("out", ColumnRole::Output, 128),
        }
    }
}

fn splice_gate(nu: usize) -> BooleanGate {
    let compiled = CircuitBuilder::compile(SpliceSchema, |b, c| {
        for p in 0..128 {
            let src = if p < SPLICE_BITS { c.raw[p] } else { c.pad[p] };
            b.define_linear(c.out[p], src);
        }
    });
    BooleanGate::new(
        "zk-m1.splice",
        compiled.circuit(),
        &["raw", "pad"],
        &["out"],
        nu,
    )
    .expect("the splice gate lowers")
}

// ---------------------------------------------------------------------------
// The two statements.
// ---------------------------------------------------------------------------

/// One circuit statement over a registry with a free region sized for the
/// stage-one pad tape, plus its witness.
struct Case {
    registry: Registry,
    counts: Vec<usize>,
    sha: BlockR1cs,
    splice: Option<(BooleanGate, Vec<Box<[F128]>>)>,
    compressions: Vec<([u32; 8], [u32; 16])>,
    circuit: Circuit,
    wires: Vec<Vec<Cell>>,
    public: Vec<F128>,
}

impl Case {
    fn build(
        types: Vec<TableType>,
        counts: Vec<usize>,
        sha: BlockR1cs,
        splice: Option<(BooleanGate, Vec<Box<[F128]>>)>,
        compressions: Vec<([u32; 8], [u32; 16])>,
        public: Vec<F128>,
        wires: Vec<Vec<Cell>>,
    ) -> Self {
        let plain = Registry::new(types.clone(), NU);
        let plain_circuit = Circuit::new(&plain, counts.clone(), public.len(), wires.clone())
            .expect("valid circuit");
        let free = stage1_free_region(&UnionInstance::new(&plain, counts.clone()), &plain_circuit);
        let registry = Registry::new_with_free_region(types, NU, free);
        let circuit = Circuit::new(&registry, counts.clone(), public.len(), wires.clone())
            .expect("valid circuit");
        Self {
            registry,
            counts,
            sha,
            splice,
            compressions,
            circuit,
            wires,
            public,
        }
    }

    /// The same statement over the registry without a free region.
    fn plain(&self) -> (Registry, Circuit) {
        let plain = Registry::new(self.registry.types().to_vec(), NU);
        let circuit = Circuit::new(
            &plain,
            self.counts.clone(),
            self.public.len(),
            self.wires.clone(),
        )
        .expect("valid circuit");
        (plain, circuit)
    }

    fn union(&self) -> UnionInstance<'_> {
        UnionInstance::new(&self.registry, self.counts.clone())
    }

    fn circuits(&self) -> Vec<&dyn LincheckCircuit> {
        let mut v: Vec<&dyn LincheckCircuit> = vec![self.sha.csc_lincheck_circuit()];
        if let Some((gate, _)) = &self.splice {
            v.push(gate.r1cs().csc_lincheck_circuit());
        }
        v
    }

    fn slots(&self) -> Vec<UnionSlotProverInput<'_>> {
        let mut v = vec![UnionSlotProverInput::new(
            generate_witness_batch_major_partial(&self.compressions, NU),
            self.sha.csc_lincheck_circuit(),
        )];
        if let Some((gate, rows)) = &self.splice {
            v.push(UnionSlotProverInput::in_place(
                move |dst| gate.pack_into(rows, dst),
                gate.r1cs().csc_lincheck_circuit(),
            ));
        }
        v
    }

    /// The stage-one proof with the free region `words` committed as given
    /// (see [`honest_words`] for a region with derived triple words).
    fn prove_zk<Ch: Challenger + Clone>(
        &self,
        words: &[F128],
        ch: &mut Ch,
    ) -> (
        R1csProofCircuitMergedZkStage1,
        Commitment,
        UnionClassClaims,
        ZkStage1Record,
    ) {
        let union = self.union();
        prove_fast_ligerito_union_circuit_zk_stage1_with_free_words(
            &union,
            &self.circuit,
            &self.public,
            &pcs_params(&union, true),
            self.slots(),
            Vec::new(),
            words,
            ch,
        )
    }

    fn verify_zk<Ch: Challenger>(
        &self,
        commitment: &Commitment,
        proof: &R1csProofCircuitMergedZkStage1,
        ch: &mut Ch,
    ) -> Result<UnionClassClaims, FlockVerifyError> {
        let union = self.union();
        verify_ligerito_union_circuit_zk_stage1(
            &union,
            &self.circuit,
            &self.public,
            &self.circuits(),
            commitment,
            proof,
            &pcs_params(&union, true),
            ch,
        )
    }

    fn prove_clear<Ch: Challenger>(
        &self,
        words: &[F128],
        ch: &mut Ch,
    ) -> (R1csProofCircuitMerged, Commitment) {
        let union = self.union();
        let (p, c, _) = prove_fast_ligerito_union_circuit_with_free(
            &union,
            &self.circuit,
            &self.public,
            &pcs_params(&union, false),
            self.slots(),
            Vec::new(),
            words,
            ch,
        );
        (p, c)
    }

    fn verify_clear<Ch: Challenger>(
        &self,
        commitment: &Commitment,
        proof: &R1csProofCircuitMerged,
        zk: bool,
        ch: &mut Ch,
    ) -> Result<UnionClassClaims, FlockVerifyError> {
        let union = self.union();
        verify_ligerito_union_circuit(
            &union,
            &self.circuit,
            &self.public,
            &self.circuits(),
            commitment,
            proof,
            &pcs_params(&union, zk),
            ch,
        )
    }
}

/// Public cell `p` (cell-slots of the public segment follow the gate slots).
fn pub_cell(first_public_slot: usize, p: usize) -> Cell {
    Cell::new(first_public_slot + (p >> NU), p & ((1 << NU) - 1))
}

/// `n` SHA-256 compressions of private random messages, every chaining input
/// wired to the public IV. The statement is the same for every seed.
fn batch_case(n: usize, seed: u64) -> Case {
    let sha = build_block_r1cs(NU);
    let types = vec![TableType::from_block_r1cs(&sha).with_io_schema(sha2_schema())];
    let mut rng = Rng::new(seed);
    let compressions: Vec<_> = (0..n)
        .map(|_| (SHA256_IV, from_fn(|_| rng.next_u32())))
        .collect();
    let public = pack_u32_words(&SHA256_IV);
    let wires = [SHA_H0, SHA_H1]
        .iter()
        .enumerate()
        .map(|(w, &slot)| {
            let mut class = vec![pub_cell(8, w)];
            class.extend((0..n).map(|g| Cell::new(slot, g)));
            class
        })
        .collect();
    Case::build(types, vec![n], sha, None, compressions, public, wires)
}

/// A two-block SHA-256 chain over private words. The third message word of
/// the second block is spliced from a private word and a public padding
/// word by the second table; its fourth word is public; the final chaining
/// value is published.
fn chain_case(seed: u64) -> Case {
    let sha = build_block_r1cs(NU);
    let gate = splice_gate(NU);
    let types = vec![
        TableType::from_block_r1cs(&sha).with_io_schema(sha2_schema()),
        gate.table(),
    ];
    let mut rng = Rng::new(seed);
    let raw = rng.f128();
    let pad = F128::new(0x8000_0000_0000_0000, 0);
    let tail = F128::new(0, 0x0000_0320_0000_0000);
    let mut spliced = Vec::new();
    gate.eval_walk(&[raw, pad], &mut spliced);
    let m0: [u32; 16] = from_fn(|_| rng.next_u32());
    let mut m1 = [0u32; 16];
    for (i, w) in [rng.f128(), rng.f128(), spliced[0], tail]
        .into_iter()
        .enumerate()
    {
        m1[4 * i..4 * i + 4].copy_from_slice(&unpack_word(w));
    }
    let h1 = sha256_compress(&SHA256_IV, &m0);
    let h2 = sha256_compress(&h1, &m1);
    let mut public = pack_u32_words(&SHA256_IV);
    public.push(pad);
    public.push(tail);
    public.extend(pack_u32_words(&h2));

    // Cell-slots: 8 SHA-256 slots, the splice gate's raw (8, private), pad
    // and out, then public.
    const PAD: usize = 9;
    const OUT: usize = 10;
    const PUB: usize = 11;
    let wires = vec![
        vec![pub_cell(PUB, 0), Cell::new(SHA_H0, 0)],
        vec![pub_cell(PUB, 1), Cell::new(SHA_H1, 0)],
        vec![Cell::new(SHA_O0, 0), Cell::new(SHA_H0, 1)],
        vec![Cell::new(SHA_O1, 0), Cell::new(SHA_H1, 1)],
        vec![pub_cell(PUB, 2), Cell::new(PAD, 0)],
        vec![Cell::new(OUT, 0), Cell::new(SHA_M0 + 2, 1)],
        vec![pub_cell(PUB, 3), Cell::new(SHA_M0 + 3, 1)],
        vec![Cell::new(SHA_O0, 1), pub_cell(PUB, 4)],
        vec![Cell::new(SHA_O1, 1), pub_cell(PUB, 5)],
    ];
    let rows = vec![Box::from([raw, pad].as_slice())];
    Case::build(
        types,
        vec![2, 1],
        sha,
        Some((gate, rows)),
        vec![(SHA256_IV, m0), (h1, m1)],
        public,
        wires,
    )
}

// ---------------------------------------------------------------------------
// Proof surgery.
// ---------------------------------------------------------------------------

/// Every padded field element of the proof, in pad order, as a mutable
/// reference: the zerocheck's fields, then the lincheck's rounds and
/// `z_partial`.
fn padded_elements(p: &mut R1csProofCircuitMergedZkStage1) -> Vec<&mut F128> {
    let b = p.inner.boolean.as_mut().expect("Boolean sub-proof");
    let zc = &mut b.zerocheck;
    let lc = &mut b.lincheck;
    let mut v: Vec<&mut F128> = Vec::new();
    v.extend(zc.round1_ab.iter_mut());
    v.extend(zc.round1_c.iter_mut());
    for (a, b) in zc.multilinear_rounds.iter_mut() {
        v.push(a);
        v.push(b);
    }
    v.push(&mut zc.final_a_eval);
    v.push(&mut zc.final_b_eval);
    v.push(&mut zc.final_c_eval);
    for (a, b) in lc.rounds.iter_mut() {
        v.push(a);
        v.push(b);
    }
    v.extend(lc.z_partial.iter_mut());
    v
}

/// The same elements of an unpadded record, in pad order.
fn unmasked_elements(r: &ZkStage1Record) -> Vec<F128> {
    let zc: &ZerocheckProof = &r.zerocheck_unmasked;
    let mut v = Vec::new();
    v.extend(&zc.round1_ab);
    v.extend(&zc.round1_c);
    for &(a, b) in &zc.multilinear_rounds {
        v.push(a);
        v.push(b);
    }
    v.extend([zc.final_a_eval, zc.final_b_eval, zc.final_c_eval]);
    v.extend(&r.lincheck_unmasked);
    v
}

fn flip(x: &mut F128, bit: usize) {
    if bit < 64 {
        x.lo ^= 1 << bit;
    } else {
        x.hi ^= 1 << (bit - 64);
    }
}

fn random_words(case: &Case, seed: u64) -> Vec<F128> {
    Rng::new(seed).f128_vec(case.union().free_word_count())
}

/// A uniform free region with the stage-one triple words derived from it,
/// as an honest prover commits it.
fn honest_words(case: &Case, seed: u64) -> Vec<F128> {
    let mut words = random_words(case, seed);
    stage1_derive_triple_words(&case.union(), &case.circuit, &mut words)
        .expect("the region holds the triples");
    words
}

/// The free-region offset of pad `counter` of the main chain.
fn main_pad(case: &Case, counter: usize) -> PadIndex {
    stage1_tape(&case.union(), &case.circuit)
        .index(PadChain::MAIN, counter)
        .unwrap()
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// The shape the tests rely on: `2^22` committed bits; the main chain at the
/// start of the free region, the triple chain right after it with five words
/// for the one product; the triple's factors are the pads of `final_a_eval`
/// and `final_b_eval`; the free region holds the whole tape.
#[test]
fn shapes_are_the_minimum_instance() {
    for case in [batch_case(4, 1), chain_case(1)] {
        let union = case.union();
        assert_eq!(pcs_params(&union, true).m, 22);
        let tape = stage1_tape(&union, &case.circuit);
        let main = tape.chain_range(PadChain::MAIN).unwrap();
        let triples = tape.chain_range(PadChain::TRIPLES).unwrap();
        assert_eq!(main, 0..stage1_main_pads(&union));
        assert_eq!(
            triples,
            main.end..main.end + TRIPLE_WORDS * STAGE1_MAIN_PRODUCTS
        );
        let wiring = tape.chain_range(PadChain::WIRING).unwrap();
        let wiring_triples = tape.chain_range(PadChain::WIRING_TRIPLES).unwrap();
        assert_eq!(wiring.start, triples.end);
        assert_eq!(wiring_triples.start, wiring.end);
        assert_eq!(tape.end(), wiring_triples.end);
        assert!(union.free_word_count() >= tape.end());
        let slots = stage1_triple_slots(&union, &case.circuit);
        assert_eq!(slots.len(), stage1_products(&case.circuit));
        let n = zk_pad_count(union.m_bool());
        assert_eq!(
            (slots[0].h_a, slots[0].h_b),
            (main_pad(&case, n - 3), main_pad(&case, n - 2))
        );
        let own = [slots[0].p, slots[0].u, slots[0].v, slots[0].w0, slots[0].w1];
        assert_eq!(own.map(|i| i.0), from_fn(|k| triples.start + k));
    }
}

/// Honest proofs from the production entry (fresh pads, Fiat–Shamir) verify;
/// tampering with a padded message, a triple answer, the number of answers,
/// either nonce, a ring-switch vector, the lincheck's matrix values or the
/// batched claim's target is rejected.
#[test]
fn batch_circuit_roundtrip_and_tampering() {
    let case = batch_case(4, 0xB0_0001);
    let union = case.union();
    let (proof, commitment, claims) = prove_fast_ligerito_union_circuit_zk_stage1(
        &union,
        &case.circuit,
        &case.public,
        &pcs_params(&union, true),
        case.slots(),
        Vec::new(),
        &mut fs(),
    );
    let verified = case
        .verify_zk(&commitment, &proof, &mut fs())
        .expect("honest stage-one proof verifies");
    assert_eq!(
        verified, claims,
        "the verifier derives the prover's claim values"
    );
    let b = proof.inner.boolean.as_ref().unwrap();
    assert!(b.lincheck.matrix_evals.is_empty());
    assert_eq!(
        proof.triple_check.triple_openings.len(),
        stage1_products(&case.circuit)
    );

    let rejects = |p: &R1csProofCircuitMergedZkStage1, what: &str| {
        assert!(
            case.verify_zk(&commitment, p, &mut fs()).is_err(),
            "{what} must be rejected"
        );
    };
    let n_padded = padded_elements(&mut proof.clone()).len();
    assert_eq!(n_padded, stage1_main_pads(&union));
    // The zerocheck's `final_a_eval`, `final_b_eval`, `final_c_eval`.
    let n_zc = zk_pad_count(union.m_bool());
    for k in [
        0,
        64,
        130,
        n_zc - 3,
        n_zc - 2,
        n_zc - 1,
        n_padded - 70,
        n_padded - 1,
    ] {
        let mut p = proof.clone();
        flip(padded_elements(&mut p)[k], 5);
        rejects(&p, "a flipped padded message");
    }
    for side in 0..2 {
        let mut p = proof.clone();
        let o = &mut p.triple_check.triple_openings[0];
        flip(if side == 0 { &mut o.0 } else { &mut o.1 }, 3);
        rejects(&p, "a flipped triple answer");
    }
    let mut p = proof.clone();
    p.triple_check.triple_openings.push((F128::ONE, F128::ONE));
    rejects(&p, "an extra triple answer");
    let mut p = proof.clone();
    p.triple_check.triple_openings.clear();
    rejects(&p, "a missing triple answer");
    for bit in [0, 1, 17] {
        let mut p = proof.clone();
        p.triple_check.triple_nonce ^= 1 << bit;
        rejects(&p, "a changed triple nonce");
        let mut p = proof.clone();
        p.triple_check.batching_nonce ^= 1 << bit;
        rejects(&p, "a changed batching nonce");
    }
    for rs in 0..2 {
        let mut p = proof.clone();
        flip(&mut p.inner.pcs_open.ring_switches[rs].s_hat_v[3], 0);
        rejects(&p, "a flipped s_hat_v entry");
    }
    let mut p = proof.clone();
    p.inner.boolean.as_mut().unwrap().lincheck.matrix_evals = vec![(F128::ZERO, F128::ZERO)];
    rejects(&p, "a non-empty matrix_evals");
    let tampered = verify_ligerito_union_circuit_zk_stage1_tampered(
        &union,
        &case.circuit,
        &case.public,
        &case.circuits(),
        &commitment,
        &proof,
        &pcs_params(&union, true),
        &|c| c.target += F128::ONE,
        &mut fs(),
    );
    assert_eq!(
        tampered,
        Err(FlockVerifyError::PcsOpen(PcsOpenError::VirtualOpen)),
        "a changed claim target is rejected by the opening"
    );
    let mut wrong_public = case.public.clone();
    wrong_public[0] += F128::ONE;
    assert!(
        verify_ligerito_union_circuit_zk_stage1(
            &union,
            &case.circuit,
            &wrong_public,
            &case.circuits(),
            &commitment,
            &proof,
            &pcs_params(&union, true),
            &mut fs(),
        )
        .is_err(),
        "a wrong public word must be rejected"
    );
}

/// Under fixed coins (the challenges do not depend on the messages) every
/// single padded message and both triple answers are bound by the pad claim
/// alone: a one-bit change of any of them makes the opening reject. The same
/// holds for the claim target. The batched constraints are, in order, the
/// zerocheck's two, the lincheck's one, the wiring's, the two claim ties and
/// three per triple; the honest free region satisfies each of them.
#[test]
fn every_padded_message_is_bound_under_fixed_coins() {
    for case in [batch_case(3, 0xB0_0002), chain_case(0xC0_0002)] {
        let words = honest_words(&case, 0x3A_D5);
        let (proof, commitment, _, record) = case.prove_zk(&words, &mut coins());
        assert!(record.pad_claim.holds(|i| words[i.0]));
        let labels: Vec<_> = record
            .constraints
            .constraints()
            .iter()
            .map(|c| c.label)
            .collect();
        let k = stage1_products(&case.circuit);
        let ties = labels.len() - TRIPLE_CONSTRAINTS * k - 2;
        assert_eq!(labels[ties..ties + 2], ["ab claim value", "c claim value"]);
        assert!(
            labels[3..ties]
                .iter()
                .all(|l| l.contains("wiring") || l.contains("product"))
        );
        assert_eq!(
            labels[ties + 2..ties + 5],
            [
                "triple opening alpha",
                "triple opening beta",
                "triple product",
            ]
        );
        assert_eq!(record.constraints.first_violation(|i| words[i.0]), None);
        case.verify_zk(&commitment, &proof, &mut coins())
            .expect("honest proof verifies under fixed coins");
        let n = padded_elements(&mut proof.clone()).len();
        // Every flip is an independent verification; run them on all cores.
        (0..n).into_par_iter().for_each(|k| {
            let mut p = proof.clone();
            flip(padded_elements(&mut p)[k], (k * 37) % 128);
            assert_eq!(
                case.verify_zk(&commitment, &p, &mut coins()),
                Err(FlockVerifyError::PcsOpen(PcsOpenError::VirtualOpen)),
                "padded element {k} of {n}"
            );
        });
        for side in 0..2 {
            for bit in [0, 77, 127] {
                let mut p = proof.clone();
                let o = &mut p.triple_check.triple_openings[0];
                flip(if side == 0 { &mut o.0 } else { &mut o.1 }, bit);
                assert_eq!(
                    case.verify_zk(&commitment, &p, &mut coins()),
                    Err(FlockVerifyError::PcsOpen(PcsOpenError::VirtualOpen)),
                    "triple answer {side}, bit {bit}"
                );
            }
        }
        let union = case.union();
        assert_eq!(
            verify_ligerito_union_circuit_zk_stage1_tampered(
                &union,
                &case.circuit,
                &case.public,
                &case.circuits(),
                &commitment,
                &proof,
                &pcs_params(&union, true),
                &|c| c.target += F128::ONE,
                &mut coins(),
            ),
            Err(FlockVerifyError::PcsOpen(PcsOpenError::VirtualOpen))
        );
    }
}

/// A false product value is rejected, and only the triple check rejects it.
///
/// The prover commits `p = h_a·h_b + δ`, so the verifier's linearized
/// `â(r)·b̂(r)` is off by `δ`. The forger then shifts the padded `G(∞)` of
/// the zerocheck's last round (a message that only the final sum-check test
/// reads) so that this test holds again: under fixed coins it knows every
/// challenge in advance. Every constraint of the padded PIOPs and both claim
/// ties then hold for the committed words; the triple words `u, v, w0, w1`
/// were derived before `ε` as a committed prover must, and the product
/// constraint `w0 + ε·w1 + ε²·p = α·β` fails, so the opening rejects.
#[test]
fn a_false_product_value_is_rejected() {
    for case in [batch_case(3, 0xB0_0011), chain_case(0xC0_0011)] {
        let union = case.union();
        let slot = stage1_triple_slots(&union, &case.circuit)[0];
        let delta = F128::new(0x0123_4567_89AB_CDEF, 0x7);
        let mut words = honest_words(&case, 0xFA_15E);
        words[slot.p.0] += delta;
        let (mut proof, commitment, _, record) = case.prove_zk(&words, &mut coins());

        // The final sum-check test is the one constraint that carries `p`
        // among the padded PIOPs' constraints.
        let mut constraints: Vec<LinearConstraint> = record.constraints.constraints().to_vec();
        let n_piop = constraints.len() - TRIPLE_CONSTRAINTS * stage1_products(&case.circuit);
        let carries =
            |c: &LinearConstraint, i: PadIndex| c.terms.iter().find(|t| t.0 == i).map(|t| t.1);
        let finals: Vec<usize> = (0..n_piop)
            .filter(|&k| carries(&constraints[k], slot.p).is_some())
            .collect();
        assert_eq!(finals.len(), 1);
        let fin = finals[0];
        assert_eq!(constraints[fin].label, "zerocheck final");
        // The pad of the last round's G(∞) appears in that test only.
        let j = main_pad(&case, zk_pad_count(union.m_bool()) - 4);
        assert!(
            (0..constraints.len())
                .filter(|&k| k != fin)
                .all(|k| carries(&constraints[k], j).is_none())
        );
        let coef_p = carries(&constraints[fin], slot.p).unwrap();
        let coef_j = carries(&constraints[fin], j).unwrap();
        let shift = coef_p * delta * coef_j.inv();

        let zc = &mut proof.inner.boolean.as_mut().unwrap().zerocheck;
        zc.multilinear_rounds.last_mut().unwrap().1 += shift;
        constraints[fin].rhs += coef_j * shift;

        // What the verifier now records: everything but the triple product
        // holds for the committed words.
        let violated: Vec<&str> = constraints
            .iter()
            .filter(|c| !c.holds(|i| words[i.0]))
            .map(|c| c.label)
            .collect();
        assert_eq!(violated, ["triple product"]);
        assert_eq!(
            case.verify_zk(&commitment, &proof, &mut coins()),
            Err(FlockVerifyError::PcsOpen(PcsOpenError::VirtualOpen)),
            "a false product value must be rejected"
        );

        // Control: the same forgery with `δ = 0` is the honest proof.
        let honest = honest_words(&case, 0xFA_15E);
        let (proof, commitment, _, _) = case.prove_zk(&honest, &mut coins());
        case.verify_zk(&commitment, &proof, &mut coins())
            .expect("the honest proof verifies");
    }
}

/// With every free word zero (pads and triple words), the padded messages
/// are the clear prover's messages (same witness, same coins, same committed
/// vector), the lincheck omits its matrix values, the triple answers are
/// zero, and the commitments agree.
#[test]
fn zero_pads_reproduce_the_clear_prover() {
    for case in [batch_case(4, 0xB0_0003), chain_case(0xC0_0003)] {
        let words = vec![F128::ZERO; case.union().free_word_count()];
        let mut derived = words.clone();
        stage1_derive_triple_words(&case.union(), &case.circuit, &mut derived).unwrap();
        assert_eq!(derived, words, "zero pads give zero triple words");
        let (zk, zk_commitment, _, record) = case.prove_zk(&words, &mut coins());
        let (clear, clear_commitment) = case.prove_clear(&words, &mut coins());
        case.verify_clear(&clear_commitment, &clear, false, &mut coins())
            .expect("the clear proof verifies under the same coins");
        case.verify_zk(&zk_commitment, &zk, &mut coins())
            .expect("the zero-pad proof verifies");
        assert_eq!(zk_commitment.cap, clear_commitment.cap);
        let (zb, cb) = (
            zk.inner.boolean.as_ref().unwrap(),
            clear.boolean.as_ref().unwrap(),
        );
        assert_eq!(
            zb.zerocheck, cb.zerocheck,
            "padded zerocheck = clear zerocheck"
        );
        assert_eq!(zb.zerocheck, record.zerocheck_unmasked);
        assert_eq!(zb.lincheck.rounds, cb.lincheck.rounds);
        assert_eq!(zb.lincheck.z_partial, cb.lincheck.z_partial);
        assert_eq!(zb.lincheck.grinding_nonces, cb.lincheck.grinding_nonces);
        assert!(zb.lincheck.matrix_evals.is_empty() && !cb.lincheck.matrix_evals.is_empty());
        assert_eq!(zk.inner.wiring, clear.wiring);
        assert_eq!(
            zk.inner.pcs_open.ring_switches, clear.pcs_open.ring_switches,
            "s_hat_v does not depend on the pads"
        );
        assert_eq!(
            zk.triple_check.triple_openings,
            vec![(F128::ZERO, F128::ZERO); stage1_products(&case.circuit)]
        );
    }
}

/// Pad independence: one witness, the same coins, two random free regions.
/// The unpadded messages, the claims and the challenges agree; every padded
/// message and both triple answers differ.
#[test]
fn messages_do_not_depend_on_the_pads() {
    let case = batch_case(4, 0xB0_0004);
    let (mut p1, c1, cl1, r1) = case.prove_zk(&honest_words(&case, 11), &mut coins());
    let (mut p2, c2, cl2, r2) = case.prove_zk(&honest_words(&case, 22), &mut coins());
    assert_eq!(r1.zerocheck_unmasked, r2.zerocheck_unmasked);
    assert_eq!(r1.lincheck_unmasked, r2.lincheck_unmasked);
    assert_eq!(r1.wiring.unmasked, r2.wiring.unmasked);
    assert_eq!(cl1, cl2, "the claims do not depend on the pads");
    assert_eq!((r1.eps, r1.chi), (r2.eps, r2.chi));
    assert_ne!(c1.cap, c2.cap);
    let (e1, e2) = (padded_elements(&mut p1), padded_elements(&mut p2));
    assert!(e1.iter().zip(&e2).all(|(a, b)| **a != **b));
    for (t1, t2) in p1
        .triple_check
        .triple_openings
        .iter()
        .zip(&p2.triple_check.triple_openings)
    {
        assert!(t1.0 != t2.0 && t1.1 != t2.1);
    }
    case.verify_zk(&c1, &p1, &mut coins()).unwrap();
    case.verify_zk(&c2, &p2, &mut coins()).unwrap();
}

/// Coupling: two different witnesses of the same statement, the same coins.
/// The second free region is the first shifted by the message differences:
/// `h2 = h1 + m1 + m2` on every pad of the main and wiring chains, and
/// `u2 = u1 + ε·(a1 + a2)`, `v2 = v1 + ε·(b1 + b2)` on each triple's
/// uniform words, where `a`, `b` are the triple's two factors (unpadded
/// messages) under each witness; the derived triple words follow. The padded
/// zerocheck and lincheck messages, the wiring's padded messages and the
/// whole triple check (answers and nonces) are then bit-identical, and both
/// proofs verify. (The wiring roots differ: this circuit has no blinding
/// words; the mask-table tests couple them.)
#[test]
fn coupled_tapes_give_identical_padded_messages() {
    let (case1, case2) = (batch_case(4, 0xB0_0005), batch_case(4, 0xB0_0006));
    assert_eq!(case1.public, case2.public);
    assert_ne!(case1.compressions, case2.compressions);
    let h1 = honest_words(&case1, 33);
    let (p1, c1, _, r1) = case1.prove_zk(&h1, &mut coins());
    // The second witness's messages, from any tape (they do not depend on it).
    let (_, _, _, r2) = case2.prove_zk(&honest_words(&case2, 44), &mut coins());
    assert_eq!(r1.eps, r2.eps, "fixed coins give one ε");
    let msg = |r: &ZkStage1Record| -> Vec<(PadChain, Vec<F128>)> {
        vec![
            (PadChain::MAIN, unmasked_elements(r)),
            (PadChain::WIRING, r.wiring.unmasked.clone()),
        ]
    };
    let (m1, m2) = (msg(&r1), msg(&r2));
    assert_ne!(m1, m2, "the witnesses give different messages");
    let mut h2 = h1.clone();
    let mut at = std::collections::HashMap::new();
    for ((chain, a), (_, b)) in m1.iter().zip(&m2) {
        let range = r1.tape.chain_range(*chain).unwrap();
        assert_eq!(range.len(), a.len());
        for (i, off) in range.enumerate() {
            h2[off] = h1[off] + a[i] + b[i];
            at.insert(off, a[i] + b[i]);
        }
    }
    for slot in &r1.triples {
        h2[slot.u.0] = h1[slot.u.0] + r1.eps * at[&slot.h_a.0];
        h2[slot.v.0] = h1[slot.v.0] + r1.eps * at[&slot.h_b.0];
    }
    stage1_derive_triple_words(&case2.union(), &case2.circuit, &mut h2).unwrap();
    let (p2, c2, _, _) = case2.prove_zk(&h2, &mut coins());
    let (b1, b2) = (
        p1.inner.boolean.as_ref().unwrap(),
        p2.inner.boolean.as_ref().unwrap(),
    );
    assert_eq!(
        bincode::serialize(&b1.zerocheck).unwrap(),
        bincode::serialize(&b2.zerocheck).unwrap()
    );
    assert_eq!(
        bincode::serialize(&b1.lincheck).unwrap(),
        bincode::serialize(&b2.lincheck).unwrap()
    );
    assert_eq!(
        bincode::serialize(&p1.triple_check).unwrap(),
        bincode::serialize(&p2.triple_check).unwrap()
    );
    let (w1, w2) = (&p1.inner.wiring, &p2.inner.wiring);
    assert_ne!(w1.gkr.top_lhs, w2.gkr.top_lhs, "roots are not blinded here");
    assert_eq!(w1.gkr.layers, w2.gkr.layers);
    assert_eq!(
        (w1.gkr.f_eval, w1.gkr.g_eval, &w1.gather),
        (w2.gkr.f_eval, w2.gkr.g_eval, &w2.gather)
    );
    case1.verify_zk(&c1, &p1, &mut coins()).unwrap();
    case2.verify_zk(&c2, &p2, &mut coins()).unwrap();
}

/// The hash chain (two Boolean tables, wiring, public digest) proves and
/// verifies under Fiat–Shamir; so does its clear proof; a wrong digest, a
/// flipped padded message and a flipped triple answer are rejected.
#[test]
fn hash_chain_roundtrip() {
    let case = chain_case(0xC0_0001);
    let union = case.union();
    assert_eq!(union.num_boolean(), 2);
    let words = honest_words(&case, 55);
    let (clear, clear_commitment) = case.prove_clear(&words, &mut fs());
    case.verify_clear(&clear_commitment, &clear, false, &mut fs())
        .expect("the chain circuit is satisfied (clear proof)");
    let (proof, commitment, _, _) = case.prove_zk(&words, &mut fs());
    case.verify_zk(&commitment, &proof, &mut fs())
        .expect("honest stage-one chain proof verifies");
    let mut wrong = case.public.clone();
    let last = wrong.len() - 1;
    wrong[last] += F128::ONE;
    assert!(
        verify_ligerito_union_circuit_zk_stage1(
            &union,
            &case.circuit,
            &wrong,
            &case.circuits(),
            &commitment,
            &proof,
            &pcs_params(&union, true),
            &mut fs(),
        )
        .is_err(),
        "a wrong digest must be rejected"
    );
    for k in [1, 100, 200] {
        let mut p = proof.clone();
        flip(padded_elements(&mut p)[k], 9);
        assert!(case.verify_zk(&commitment, &p, &mut fs()).is_err());
    }
    let mut p = proof.clone();
    flip(&mut p.triple_check.triple_openings[0].1, 100);
    assert!(case.verify_zk(&commitment, &p, &mut fs()).is_err());
}

/// Entries that cannot honour the flag refuse it: the clear, deferred and
/// stage-one verifiers each reject a proof in the other mode.
#[test]
fn verifiers_refuse_the_other_mode() {
    let case = batch_case(2, 0xB0_0007);
    let union = case.union();
    let words = honest_words(&case, 66);
    let (proof, commitment, _, _) = case.prove_zk(&words, &mut fs());
    let unsupported = |r: Result<UnionClassClaims, FlockVerifyError>| {
        assert!(
            matches!(r, Err(FlockVerifyError::ZkUnsupported(_))),
            "{r:?}"
        );
    };
    unsupported(case.verify_clear(&commitment, &proof.inner, true, &mut fs()));
    unsupported(
        verify_ligerito_union_circuit_deferred(
            &union,
            &case.circuit,
            &case.public,
            &case.circuits(),
            &commitment,
            &proof.inner,
            &pcs_params(&union, true),
            &mut fs(),
        )
        .map(|(c, _, _)| c),
    );
    unsupported(verify_ligerito_union_circuit_zk_stage1(
        &union,
        &case.circuit,
        &case.public,
        &case.circuits(),
        &commitment,
        &proof,
        &pcs_params(&union, false),
        &mut fs(),
    ));
    // A clear proof is not a stage-one proof.
    let (clear, clear_commitment) = case.prove_clear(&words, &mut fs());
    let as_zk = R1csProofCircuitMergedZkStage1 {
        inner: clear,
        triple_check: proof.triple_check.clone(),
    };
    assert!(
        case.verify_zk(&clear_commitment, &as_zk, &mut fs())
            .is_err()
    );
}

#[test]
#[should_panic(expected = "zero-knowledge mode (PcsParams::zk) is proved only through")]
fn clear_prover_refuses_the_flag() {
    let case = batch_case(2, 0xB0_0008);
    let union = case.union();
    let words = random_words(&case, 77);
    let _ = prove_fast_ligerito_union_circuit_with_free(
        &union,
        &case.circuit,
        &case.public,
        &pcs_params(&union, true),
        case.slots(),
        Vec::new(),
        &words,
        &mut fs(),
    );
}

#[test]
#[should_panic(expected = "must hold the pad tape")]
fn stage_one_prover_refuses_a_registry_without_free_region() {
    let case = batch_case(2, 0xB0_0009);
    let (plain, circuit) = case.plain();
    let union = UnionInstance::new(&plain, case.counts.clone());
    let _ = prove_fast_ligerito_union_circuit_zk_stage1(
        &union,
        &circuit,
        &case.public,
        &pcs_params(&union, true),
        case.slots(),
        Vec::new(),
        &mut fs(),
    );
}

/// Prove time, verify time and proof size with stage-one zero knowledge on
/// and off, on the SHA-256 batch circuit at `2^22` committed bits. Three
/// configurations, interleaved: the clear proof on the registry without a
/// free region ("off"), the clear proof on the registry with the free region
/// ("off+free", isolating the layout's cost), and the stage-one proof
/// ("on"). Small-instance laptop numbers.
#[test]
#[ignore]
fn zk_stage1_measure() {
    let reps: usize = std::env::var("ZK_M1_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);
    let n = 100;
    let case = batch_case(n, 0xB0_00FF);
    let (plain_registry, plain_circuit) = case.plain();
    let plain_union = UnionInstance::new(&plain_registry, case.counts.clone());
    let union = case.union();
    assert_eq!(pcs_params(&plain_union, false).m, 22);
    assert_eq!(pcs_params(&union, true).m, 22);
    let words = random_words(&case, 0xF4EE);
    let mut t = [vec![], vec![], vec![]];
    let mut v = [vec![], vec![], vec![]];
    let mut sizes = [Vec::new(), Vec::new(), Vec::new()];
    let parts = |c: &Commitment, p: &R1csProofCircuitMerged| -> Vec<(&'static str, u64)> {
        let o = &p.pcs_open;
        vec![
            ("commitment", serialized_size(c).unwrap()),
            ("boolean", serialized_size(&p.boolean).unwrap()),
            ("wiring", serialized_size(&p.wiring).unwrap()),
            ("ring_switches", serialized_size(&o.ring_switches).unwrap()),
            ("merged_rounds", serialized_size(&o.merged_rounds).unwrap()),
            ("frobenius", serialized_size(&o.frobenius).unwrap()),
            ("ligerito", serialized_size(&o.inner).unwrap()),
        ]
    };
    for rep in 0..reps + 1 {
        let keep = rep > 0;
        let t0 = Instant::now();
        let (p, c, _) = prove_fast_ligerito_union_circuit(
            &plain_union,
            &plain_circuit,
            &case.public,
            &pcs_params(&plain_union, false),
            case.slots(),
            Vec::new(),
            &mut fs(),
        );
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        verify_ligerito_union_circuit(
            &plain_union,
            &plain_circuit,
            &case.public,
            &case.circuits(),
            &c,
            &p,
            &pcs_params(&plain_union, false),
            &mut fs(),
        )
        .unwrap();
        if keep {
            t[0].push(dt);
            v[0].push(t0.elapsed().as_secs_f64() * 1e3);
        }
        sizes[0] = parts(&c, &p);
        sizes[0].push(("total", serialized_size(&(&c, &p)).unwrap()));

        let t0 = Instant::now();
        let (p, c) = case.prove_clear(&words, &mut fs());
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        case.verify_clear(&c, &p, false, &mut fs()).unwrap();
        if keep {
            t[1].push(dt);
            v[1].push(t0.elapsed().as_secs_f64() * 1e3);
        }
        sizes[1] = parts(&c, &p);
        sizes[1].push(("total", serialized_size(&(&c, &p)).unwrap()));

        let t0 = Instant::now();
        let (p, c, _) = prove_fast_ligerito_union_circuit_zk_stage1(
            &union,
            &case.circuit,
            &case.public,
            &pcs_params(&union, true),
            case.slots(),
            Vec::new(),
            &mut fs(),
        );
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        case.verify_zk(&c, &p, &mut fs()).unwrap();
        if keep {
            t[2].push(dt);
            v[2].push(t0.elapsed().as_secs_f64() * 1e3);
        }
        sizes[2] = parts(&c, &p.inner);
        sizes[2].push(("triple check", serialized_size(&p.triple_check).unwrap()));
        sizes[2].push(("total", serialized_size(&(&c, &p)).unwrap()));
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    println!(
        "zk-m1 measure: SHA-256 batch, {n} compressions, 2^22 committed bits, \
         {reps} interleaved reps (+1 warm-up), medians"
    );
    for (i, name) in ["off", "off+free", "on"].iter().enumerate() {
        println!(
            "  {name:9} prove {:7.1} ms  verify {:6.1} ms  sizes {:?}",
            med(&mut t[i]),
            med(&mut v[i]),
            sizes[i]
        );
    }
}

/// Regression: a Boolean gate's in-place packer, writing into a dirty
/// destination with elided padding writes, still zeroes the rows of its last
/// live group of 8 (the readers take a slot's rows in such groups). Before
/// the fix those rows kept stale words, and a chain proof made after any
/// other proof in the same process failed its zerocheck.
#[test]
fn boolean_gate_zeroes_its_last_group_in_a_dirty_destination() {
    use flock_core::union::SlotWitnessDest;
    let gate = splice_gate(NU);
    let capacity = 1usize << NU;
    let words = (1usize << (gate.k_log() - 7)) << NU;
    let mut rng = Rng::new(0x6A7E);
    for n in [1usize, 5, 8, 13, 64, 67] {
        let rows: Vec<Box<[F128]>> = (0..n)
            .map(|_| Box::from([rng.f128(), rng.f128()].as_slice()))
            .collect();
        let run = |fill: F128, elide: bool| {
            let (mut z, mut a, mut b) = (vec![fill; words], vec![fill; words], vec![fill; words]);
            gate.pack_into(
                &rows,
                SlotWitnessDest {
                    z: &mut z,
                    a: &mut a,
                    b: &mut b,
                    elide_padding_writes: elide,
                    dead_padding_unread: false,
                },
            );
            (z, a, b)
        };
        let clean = run(F128::ZERO, false);
        let dirty = run(F128::new(0xDEAD_BEEF, 0x5157), true);
        let group_end = n.next_multiple_of(8);
        for (side, (d, c)) in [
            (&dirty.0, &clean.0),
            (&dirty.1, &clean.1),
            (&dirty.2, &clean.2),
        ]
        .into_iter()
        .enumerate()
        {
            for (col, (dc, cc)) in d.chunks(capacity).zip(c.chunks(capacity)).enumerate() {
                assert_eq!(
                    dc[..group_end],
                    cc[..group_end],
                    "n {n} side {side} column {col}"
                );
            }
        }
    }
}

/// Regression for the same defect at the proof level: the multi-table chain
/// proved after another proof (dirty pooled buffers) still verifies.
#[test]
fn back_to_back_clear_chain_proofs_verify() {
    let chain = chain_case(0xC0_0004);
    let batch = batch_case(4, 0xB0_0010);
    let (plain, circuit) = chain.plain();
    let union = UnionInstance::new(&plain, chain.counts.clone());
    for _ in 0..3 {
        let words = random_words(&batch, 5);
        let (p, c) = batch.prove_clear(&words, &mut fs());
        batch.verify_clear(&c, &p, false, &mut fs()).unwrap();
        let (p, c, _) = prove_fast_ligerito_union_circuit(
            &union,
            &circuit,
            &chain.public,
            &pcs_params(&union, false),
            chain.slots(),
            Vec::new(),
            &mut fs(),
        );
        verify_ligerito_union_circuit(
            &union,
            &circuit,
            &chain.public,
            &chain.circuits(),
            &c,
            &p,
            &pcs_params(&union, false),
            &mut fs(),
        )
        .expect("a chain proof after another proof verifies");
    }
}
