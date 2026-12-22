//! The pad claim end to end: a sparse linear claim `Σ λ_j·h_j = c*` on the
//! free region, proved inside the union proof's merged opening.
//!
//! In zero-knowledge mode the verifier reduces every test on padded messages
//! to such a claim on the pads `h` (the free-region words). These tests check
//! that a claim given in free-region offsets reaches the opening through the
//! union entries (circuit and mixed-class), that a wrong target, a changed
//! coefficient, an offset outside the free region and a dropped claim are
//! rejected, that a claim built by the constraint collector from padded
//! messages verifies exactly when the messages are honest, that the claim
//! changes nothing but the opening, and that an empty claim changes nothing
//! at all.
//!
//! Every instance has `2^22` committed bits (the smallest embedded config).

use std::{array::from_fn, sync::Arc};

use bincode::serialize;
use flock_core::{
    element_r1cs::{ElementTableBuilder, ElementTableType},
    field::F128,
    pcs::{
        PcsOpenError, PcsParams,
        ligerito::{LigeritoProfile, embedded_initial_k_or_default},
    },
    proof::{R1csProofCircuitMerged, R1csProofMixedClassMerged},
    r1cs::BlockR1cs,
    test_rng::Rng,
    verifier::FlockVerifyError,
    zk::{
        Aff, ConstraintCollector, ConstraintSink, MsgInbox, PadChain, PadIndex, PadTape,
        PaddedInbox, SparseClaim, dense_pad_claim,
    },
};
use flock_prover::{
    challenger::FsChallenger,
    circuit::{Cell, Circuit},
    pcs::Commitment,
    prover::{
        UnionElementSlotInput, UnionSlotProverInput, prove_fast_ligerito_union_circuit_with_free,
        prove_fast_ligerito_union_circuit_with_pad_claim,
        prove_fast_ligerito_union_mixed_class_with_pad_claim,
    },
    r1cs_hashes::sha2::{
        SHA256_IV, build_block_r1cs, generate_witness_batch_major_partial, sha256_compress,
    },
    schedule::{FreeRegion, IoWord, Registry, TableType},
    union::UnionInstance,
    verifier::{
        verify_ligerito_union_circuit, verify_ligerito_union_circuit_with_pad_claim,
        verify_ligerito_union_mixed_class_with_pad_claim,
    },
};

const DOMAIN: &[u8] = b"flock-zk-pad-claim-v0";

fn union_pcs_params(union: &UnionInstance<'_>) -> PcsParams {
    let log_batch_size = embedded_initial_k_or_default(union.dense_m(), LigeritoProfile::Fast);
    PcsParams {
        m: union.dense_m(),
        log_inv_rate: 1,
        log_batch_size,
        profile: LigeritoProfile::Fast,
        num_lanes: union.commit_lanes(log_batch_size),
        merkle_hash: Default::default(),
        zk: false,
    }
}

fn fs() -> FsChallenger {
    FsChallenger::new(DOMAIN)
}

/// A claim on `count` distinct random free-region offsets with random
/// coefficients and the honest target for `words`.
fn random_pad_claim(words: &[F128], count: usize, rng: &mut Rng) -> SparseClaim {
    let mut offsets: Vec<usize> = (0..words.len()).collect();
    for i in 0..count {
        let j = i + (rng.next_u32() as usize) % (words.len() - i);
        offsets.swap(i, j);
    }
    let mut entries: Vec<(PadIndex, F128)> = offsets[..count]
        .iter()
        .map(|&i| (PadIndex(i), rng.f128()))
        .collect();
    entries.sort_by_key(|e| e.0);
    let target = entries
        .iter()
        .fold(F128::ZERO, |acc, &(i, c)| acc + c * words[i.0]);
    SparseClaim { entries, target }
}

// ---------------------------------------------------------------------------
// Boolean registry with wiring: a SHA-256 tree circuit.
// ---------------------------------------------------------------------------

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
/// Public cell-slots follow the 8 gate slots.
const PUB_SLOT: usize = 8;

fn pub_cell(p: usize, nu: usize) -> Cell {
    Cell::new(PUB_SLOT + (p >> nu), p & ((1 << nu) - 1))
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

/// A binary SHA-256 tree over `2^k` public leaves: compressions in row order,
/// the public words (IV, leaf messages, root) and the wiring.
struct Tree {
    compressions: Vec<([u32; 8], [u32; 16])>,
    public: Vec<F128>,
    wires: Vec<Vec<Cell>>,
    n_gates: usize,
}

fn build_tree(k_leaves: usize, nu: usize, rng: &mut Rng) -> Tree {
    let leaves = 1usize << k_leaves;
    let n_gates = 2 * leaves - 1;
    let mut compressions = Vec::with_capacity(n_gates);
    let mut out: Vec<[u32; 8]> = Vec::with_capacity(n_gates);
    let mut public = pack_u32_words(&SHA256_IV);
    for _ in 0..leaves {
        let m: [u32; 16] = from_fn(|_| rng.next_u32());
        public.extend(pack_u32_words(&m));
        out.push(sha256_compress(&SHA256_IV, &m));
        compressions.push((SHA256_IV, m));
    }
    let mut children = Vec::new();
    let (mut start, mut len) = (0usize, leaves);
    while len > 1 {
        for i in 0..len / 2 {
            let (l, r) = (start + 2 * i, start + 2 * i + 1);
            let mut m = [0u32; 16];
            m[..8].copy_from_slice(&out[l]);
            m[8..].copy_from_slice(&out[r]);
            out.push(sha256_compress(&SHA256_IV, &m));
            compressions.push((SHA256_IV, m));
            children.push((l, r));
        }
        start += len;
        len /= 2;
    }
    public.extend(pack_u32_words(&out[n_gates - 1]));

    let mut wires: Vec<Vec<Cell>> = Vec::new();
    for (w, slot) in [(0usize, SHA_H0), (1, SHA_H1)] {
        let mut class = vec![pub_cell(w, nu)];
        class.extend((0..n_gates).map(|g| Cell::new(slot, g)));
        wires.push(class);
    }
    for i in 0..leaves {
        for w in 0..4 {
            wires.push(vec![pub_cell(2 + 4 * i + w, nu), Cell::new(SHA_M0 + w, i)]);
        }
    }
    for (p, &(l, r)) in children.iter().enumerate() {
        let gate = leaves + p;
        wires.push(vec![Cell::new(SHA_O0, l), Cell::new(SHA_M0, gate)]);
        wires.push(vec![Cell::new(SHA_O1, l), Cell::new(SHA_M0 + 1, gate)]);
        wires.push(vec![Cell::new(SHA_O0, r), Cell::new(SHA_M0 + 2, gate)]);
        wires.push(vec![Cell::new(SHA_O1, r), Cell::new(SHA_M0 + 3, gate)]);
    }
    let out_base = 2 + 4 * leaves;
    wires.push(vec![Cell::new(SHA_O0, n_gates - 1), pub_cell(out_base, nu)]);
    wires.push(vec![
        Cell::new(SHA_O1, n_gates - 1),
        pub_cell(out_base + 1, nu),
    ]);
    Tree {
        compressions,
        public,
        wires,
        n_gates,
    }
}

/// One circuit statement over a registry with a free region.
struct CircuitCase {
    registry: Registry,
    r1cs: BlockR1cs,
    tree: Tree,
    circuit: Circuit,
}

impl CircuitCase {
    fn new(nu: usize, k_leaves: usize, free: FreeRegion) -> Self {
        let r1cs = build_block_r1cs(nu);
        let registry = Registry::new_with_free_region(
            vec![TableType::from_block_r1cs(&r1cs).with_io_schema(sha2_schema())],
            nu,
            free,
        );
        let tree = build_tree(k_leaves, nu, &mut Rng::new(0x5A20_F4EE));
        let circuit = Circuit::new(
            &registry,
            vec![tree.n_gates],
            tree.public.len(),
            tree.wires.clone(),
        )
        .expect("the tree circuit is valid");
        Self {
            registry,
            r1cs,
            tree,
            circuit,
        }
    }

    fn union(&self) -> UnionInstance<'_> {
        UnionInstance::new(&self.registry, vec![self.tree.n_gates])
    }

    fn slots(&self) -> Vec<UnionSlotProverInput<'_>> {
        vec![UnionSlotProverInput::new(
            generate_witness_batch_major_partial(&self.tree.compressions, self.registry.nu()),
            self.r1cs.csc_lincheck_circuit(),
        )]
    }

    fn prove(&self, words: &[F128], claim: &SparseClaim) -> (R1csProofCircuitMerged, Commitment) {
        let union = self.union();
        let (proof, commitment, _) = prove_fast_ligerito_union_circuit_with_pad_claim(
            &union,
            &self.circuit,
            &self.tree.public,
            &union_pcs_params(&union),
            self.slots(),
            Vec::new(),
            words,
            claim,
            &mut fs(),
        );
        (proof, commitment)
    }

    fn verify(
        &self,
        commitment: &Commitment,
        proof: &R1csProofCircuitMerged,
        claim: &SparseClaim,
    ) -> Result<(), FlockVerifyError> {
        let union = self.union();
        verify_ligerito_union_circuit_with_pad_claim(
            &union,
            &self.circuit,
            &self.tree.public,
            &[self.r1cs.csc_lincheck_circuit()],
            commitment,
            proof,
            &union_pcs_params(&union),
            claim,
            &mut fs(),
        )
        .map(|_| ())
    }
}

/// A random pad claim on the free region of a circuit proof verifies; every
/// way of getting it wrong is rejected; it changes only the opening.
#[test]
fn circuit_pad_claim_roundtrip_and_rejections() {
    let case = CircuitCase::new(7, 2, FreeRegion::new(5, 100));
    let union = case.union();
    assert_eq!(union_pcs_params(&union).m, 22);
    let mut rng = Rng::new(0x5A25_E101);
    let words = rng.f128_vec(union.free_word_count());
    let claim = random_pad_claim(&words, 200, &mut rng);

    let (proof, commitment) = case.prove(&words, &claim);
    case.verify(&commitment, &proof, &claim)
        .expect("honest pad claim verifies");

    let bad_target = SparseClaim {
        target: claim.target + F128::ONE,
        ..claim.clone()
    };
    assert_eq!(
        case.verify(&commitment, &proof, &bad_target),
        Err(FlockVerifyError::PcsOpen(PcsOpenError::VirtualOpen)),
        "a wrong target must be rejected"
    );
    let (false_proof, false_commitment) = case.prove(&words, &bad_target);
    assert!(
        case.verify(&false_commitment, &false_proof, &bad_target)
            .is_err(),
        "a proof of a false claim must be rejected"
    );
    let mut bad_coeff = claim.clone();
    bad_coeff.entries[3].1 += F128::new(0, 1);
    assert!(
        case.verify(&commitment, &proof, &bad_coeff).is_err(),
        "a changed coefficient must be rejected"
    );
    let mut outside = claim.clone();
    outside.entries.push((PadIndex(words.len()), F128::ONE));
    assert_eq!(
        case.verify(&commitment, &proof, &outside),
        Err(FlockVerifyError::PcsOpen(PcsOpenError::Assist)),
        "an offset beyond the free region must be rejected"
    );
    assert!(
        case.verify(&commitment, &proof, &SparseClaim::default())
            .is_err(),
        "the claim cannot be dropped"
    );

    // The claim enters only the opening: every PIOP and ring-switch message
    // equals the claim-free proof's; the merged rounds do not.
    let (plain, plain_commitment) = case.prove(&words, &SparseClaim::default());
    assert_eq!(plain_commitment.cap, commitment.cap);
    assert_eq!(
        serialize(&plain.boolean).unwrap(),
        serialize(&proof.boolean).unwrap()
    );
    assert_eq!(
        serialize(&plain.wiring).unwrap(),
        serialize(&proof.wiring).unwrap()
    );
    assert_eq!(
        serialize(&plain.pcs_open.ring_switches).unwrap(),
        serialize(&proof.pcs_open.ring_switches).unwrap()
    );
    assert_ne!(plain.pcs_open.merged_rounds, proof.pcs_open.merged_rounds);
}

/// An empty pad claim is byte-identical to the entries without one, and the
/// plain verifier accepts it.
#[test]
fn empty_pad_claim_is_byte_identical() {
    let case = CircuitCase::new(7, 2, FreeRegion::new(5, 100));
    let union = case.union();
    let words = Rng::new(0x5A25_E102).f128_vec(union.free_word_count());
    let (p_new, c_new) = case.prove(&words, &SparseClaim::default());
    let (p_old, c_old, _) = prove_fast_ligerito_union_circuit_with_free(
        &union,
        &case.circuit,
        &case.tree.public,
        &union_pcs_params(&union),
        case.slots(),
        Vec::new(),
        &words,
        &mut fs(),
    );
    assert_eq!(c_old.cap, c_new.cap);
    assert_eq!(serialize(&p_old).unwrap(), serialize(&p_new).unwrap());
    verify_ligerito_union_circuit(
        &union,
        &case.circuit,
        &case.tree.public,
        &[case.r1cs.csc_lincheck_circuit()],
        &c_new,
        &p_new,
        &union_pcs_params(&union),
        &mut fs(),
    )
    .expect("plain verifier accepts the claim-free proof");
}

/// A pad claim with an offset beyond the free region is a caller error on
/// the prover side.
#[test]
#[should_panic(expected = "the pad claim must lie in the free region")]
fn prover_rejects_a_claim_beyond_the_free_region() {
    let case = CircuitCase::new(7, 1, FreeRegion::new(1, 4));
    let words = vec![F128::ONE; 4];
    let claim = SparseClaim {
        entries: vec![(PadIndex(4), F128::ONE)],
        target: F128::ZERO,
    };
    let _ = case.prove(&words, &claim);
}

// ---------------------------------------------------------------------------
// Element-only registry; the claim comes from the constraint collector.
// ---------------------------------------------------------------------------

/// Columns `0,1` free wires, `2 = z0·z1`, `3 = w0·z0 + w1·z1`.
fn gate_block(kappa: usize, w0: F128, w1: F128) -> Arc<ElementTableType> {
    let mut b = ElementTableBuilder::new(kappa);
    b.free_wire(0)
        .free_wire(1)
        .mult(2, 0, 1)
        .linear(3, &[(0, w0), (1, w1)]);
    Arc::new(b.build().expect("gate block is valid"))
}

/// `n` satisfying rows of [`gate_block`], the rest zero; BatchMajor, rows low.
fn gate_witness(ty: &ElementTableType, nu: usize, n: usize, w0: F128, w1: F128) -> Vec<F128> {
    let mut rng = Rng::new(0x0E1E_F4EE);
    let at = |c: usize, j: usize| (c << nu) + j;
    let mut z = vec![F128::ZERO; ty.width() << nu];
    for j in 0..n {
        let (a, b) = (rng.f128(), rng.f128());
        z[at(0, j)] = a;
        z[at(1, j)] = b;
        z[at(2, j)] = a * b;
        z[at(3, j)] = w0 * a + w1 * b;
    }
    assert!(ty.satisfies(&z, nu, n), "generated witness must satisfy");
    z
}

/// Rounds of the toy sum-check below.
const TOY_ROUNDS: usize = 4;

/// A sum-check over a public multilinear table `f` of `2^TOY_ROUNDS` entries:
/// round messages `(g(0), g(1))` for the claim `Σ f = claim0` at the
/// challenges `r`.
fn toy_sumcheck_messages(f: &[F128], r: &[F128]) -> Vec<F128> {
    let mut cur = f.to_vec();
    let mut msgs = Vec::new();
    for &ri in r {
        let half = cur.len() / 2;
        let (mut g0, mut g1) = (F128::ZERO, F128::ZERO);
        for x in 0..half {
            g0 += cur[2 * x];
            g1 += cur[2 * x + 1];
        }
        msgs.push(g0);
        msgs.push(g1);
        cur = (0..half)
            .map(|x| cur[2 * x] + ri * (cur[2 * x + 1] + cur[2 * x]))
            .collect();
    }
    msgs
}

/// The verifier of the toy sum-check on padded messages: every test becomes
/// a constraint on the pads. Returns the collector.
fn toy_sumcheck_verify(
    f: &[F128],
    claim0: F128,
    sent: &[F128],
    r: &[F128],
    tape: &PadTape,
) -> ConstraintCollector {
    let mut inbox = PaddedInbox::new(tape.cursor(PadChain::MAIN).unwrap());
    let mut col = ConstraintCollector::new();
    let mut claim = Aff::constant(claim0);
    for (round, &ri) in r.iter().enumerate() {
        let g0 = inbox.receive(sent[2 * round]).unwrap();
        let g1 = inbox.receive(sent[2 * round + 1]).unwrap();
        col.assert_eq(&(&g0 + &g1), &claim, "round sum").unwrap();
        claim = &g0 + &((&g0 + &g1) * ri);
    }
    let mut cur = f.to_vec();
    for &ri in r {
        cur = (0..cur.len() / 2)
            .map(|x| cur[2 * x] + ri * (cur[2 * x + 1] + cur[2 * x]))
            .collect();
    }
    col.assert_eq(&claim, &Aff::constant(cur[0]), "final evaluation")
        .unwrap();
    inbox.cursor().expect_consumed(2 * TOY_ROUNDS).unwrap();
    col
}

/// The constraint collector's batched claim for a padded toy sum-check,
/// with the pads taken from the free region, verifies inside an element-only
/// proof; after a one-bit change of any sent message it does not.
#[test]
fn collector_pad_claim_verifies_exactly_for_honest_messages() {
    let (nu, kappa, n) = (12usize, 3usize, 3000usize);
    let (w0, w1) = (F128::new(7, 0), F128::new(0, 3));
    let ty = gate_block(kappa, w0, w1);
    let registry = Registry::new_with_free_region(
        vec![TableType::element(ty.clone())],
        nu,
        FreeRegion::new(1, 64),
    );
    let union = UnionInstance::new(&registry, vec![n]);
    let pcs_params = union_pcs_params(&union);
    assert_eq!(pcs_params.m, 22);
    let witness = gate_witness(&ty, nu, n, w0, w1);
    let mut rng = Rng::new(0x5A25_E103);
    let words = rng.f128_vec(union.free_word_count());

    // The prover pads its messages with the free words, in tape order; the
    // tape leaves the rest of the region unused.
    let tape = PadTape::new(0, &[(PadChain::MAIN, 2 * TOY_ROUNDS)]).unwrap();
    let f = rng.f128_vec(1 << TOY_ROUNDS);
    let claim0 = f.iter().fold(F128::ZERO, |a, &x| a + x);
    let r = rng.f128_vec(TOY_ROUNDS);
    let mut sent = toy_sumcheck_messages(&f, &r);
    tape.stream(PadChain::MAIN, &words)
        .unwrap()
        .pad_slice(&mut sent)
        .unwrap();
    let chi = rng.f128();

    let prove_and_verify = |claim: &SparseClaim| {
        let slots = vec![UnionElementSlotInput::new(|dst: &mut [F128]| {
            dst.copy_from_slice(&witness)
        })];
        let (proof, commitment, _): (R1csProofMixedClassMerged, _, _) =
            prove_fast_ligerito_union_mixed_class_with_pad_claim(
                &union,
                &pcs_params,
                Vec::new(),
                slots,
                &words,
                claim,
                &mut fs(),
            );
        verify_ligerito_union_mixed_class_with_pad_claim(
            &union,
            &[],
            &commitment,
            &proof,
            &pcs_params,
            claim,
            &mut fs(),
        )
        .is_ok()
    };

    let col = toy_sumcheck_verify(&f, claim0, &sent, &r, &tape);
    assert_eq!(col.len(), TOY_ROUNDS + 1);
    assert_eq!(col.first_violation(|i| words[i.0]), None);
    let claim = col.batch(chi);
    assert!(claim.holds(|i| words[i.0]));
    let dense = dense_pad_claim(&union, &claim).unwrap();
    assert!(
        dense
            .iter()
            .all(|&(d, _)| union.free_word_range().contains(&d))
    );
    assert!(prove_and_verify(&claim), "honest padded messages verify");

    for k in [0usize, 5, 2 * TOY_ROUNDS - 1] {
        let mut bad = sent.clone();
        bad[k] += F128::new(1 << (k % 64), 0);
        let claim = toy_sumcheck_verify(&f, claim0, &bad, &r, &tape).batch(chi);
        assert!(!claim.holds(|i| words[i.0]));
        assert!(
            !prove_and_verify(&claim),
            "a changed message {k} must be rejected"
        );
    }
}
