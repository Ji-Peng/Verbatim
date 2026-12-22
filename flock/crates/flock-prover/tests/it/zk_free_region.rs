//! The free region of the union layout end to end: committed words that no
//! PIOP sums over.
//!
//! A registry built with [`Registry::new_with_free_region`] commits
//! `cols · height` extra words past every class region. These tests check
//! that such a registry proves and verifies through the existing union
//! provers and verifiers (element-only, boolean circuit with wiring, and the
//! block-first transport when every column is full), that the free words are
//! committed (flipping one changes the commitment), that no PIOP message
//! depends on them (with challenges that ignore the transcript, flipping a
//! free word leaves every class PIOP, wiring and ring-switch message
//! bit-identical), and that an empty free region changes nothing.
//!
//! Geometry is kept at the smallest embedded Ligerito config (`m = 22`
//! committed bits): the free region adds one address bit to the padded
//! buffers here, but the committed stack only grows by the free words.

use std::{array::from_fn, sync::Arc};

use bincode::serialize;
use flock_core::{
    challenger::RandomChallenger,
    circuit::{Cell, Circuit},
    element_r1cs::{ElementTableBuilder, ElementTableType},
    field::F128,
    pcs::{
        PcsParams, full_height_columns,
        ligerito::{LigeritoProfile, embedded_initial_k_or_default},
    },
    proof::{R1csProofCircuitMerged, R1csProofMixedClassMerged},
    r1cs::BlockR1cs,
    test_rng::Rng,
};
use flock_prover::{
    challenger::{Challenger, FsChallenger},
    pcs::Commitment,
    prover::{
        UnionElementSlotInput, UnionSlotProverInput, prove_fast_ligerito_union_circuit,
        prove_fast_ligerito_union_circuit_with_free, prove_fast_ligerito_union_mixed_class,
        prove_fast_ligerito_union_mixed_class_with_free,
    },
    r1cs_hashes::sha2::{
        SHA256_IV, build_block_r1cs, generate_witness_batch_major,
        generate_witness_batch_major_partial, sha256_compress,
    },
    schedule::{FreeRegion, IoWord, Registry, TableType},
    union::UnionInstance,
    verifier::{verify_ligerito_union_circuit, verify_ligerito_union_mixed_class},
};

const DOMAIN: &[u8] = b"flock-zk-free-region-v0";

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

/// Uniform free words, one per committed free word.
fn random_free_words(union: &UnionInstance<'_>, rng: &mut Rng) -> Vec<F128> {
    rng.f128_vec(union.free_word_count())
}

// ---------------------------------------------------------------------------
// Element-only registry.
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

/// An element-only statement over a registry with a free region proves and
/// verifies; the free words are committed and no element PIOP message
/// depends on them.
#[test]
fn element_only_free_region_roundtrip_and_pad_independence() {
    let (nu, kappa, n) = (12usize, 3usize, 3000usize);
    let (w0, w1) = (F128::new(7, 0), F128::new(0, 3));
    let ty = gate_block(kappa, w0, w1);
    let free = FreeRegion::new(3, 1000);
    let registry = Registry::new_with_free_region(vec![TableType::element(ty.clone())], nu, free);
    // Element subcube [0, 2^22), free subcube [2^22, 2^22 + 2^21).
    assert_eq!(registry.m_elem(), 22);
    assert_eq!(registry.free_base(), 1 << 22);
    assert_eq!(registry.m_total(), 23);
    let union = UnionInstance::new(&registry, vec![n]);
    assert_eq!(union.dense_words(), ty.k() * n + free.words());
    assert_eq!(
        union.free_word_range(),
        ty.k() * n..ty.k() * n + free.words()
    );
    let pcs_params = union_pcs_params(&union);
    assert_eq!(pcs_params.m, 22);
    let witness = gate_witness(&ty, nu, n, w0, w1);

    let prove = |free_words: &[F128], ch: ProveCh| {
        let slots = vec![UnionElementSlotInput::new(|dst: &mut [F128]| {
            dst.copy_from_slice(&witness)
        })];
        match ch {
            ProveCh::Fs(mut c) => prove_fast_ligerito_union_mixed_class_with_free(
                &union,
                &pcs_params,
                Vec::new(),
                slots,
                free_words,
                &mut c,
            ),
            ProveCh::Random(mut c) => prove_fast_ligerito_union_mixed_class_with_free(
                &union,
                &pcs_params,
                Vec::new(),
                slots,
                free_words,
                &mut c,
            ),
        }
    };
    let verify = |commitment: &Commitment, proof: &R1csProofMixedClassMerged, ch: ProveCh| match ch
    {
        ProveCh::Fs(mut c) => {
            verify_ligerito_union_mixed_class(&union, &[], commitment, proof, &pcs_params, &mut c)
        }
        ProveCh::Random(mut c) => {
            verify_ligerito_union_mixed_class(&union, &[], commitment, proof, &pcs_params, &mut c)
        }
    };

    let mut rng = Rng::new(0xF4EE_E1E0);
    let words = random_free_words(&union, &mut rng);
    let mut flipped = words.clone();
    flipped[1234] += F128::ONE;

    // Fiat–Shamir round trip, and the free words are committed.
    let (proof, commitment, _) = prove(&words, ProveCh::fs());
    verify(&commitment, &proof, ProveCh::fs()).expect("free-region proof verifies");
    let (proof_f, commitment_f, _) = prove(&flipped, ProveCh::fs());
    verify(&commitment_f, &proof_f, ProveCh::fs()).expect("flipped-word proof verifies");
    assert_ne!(
        commitment.cap, commitment_f.cap,
        "flipping a free word must change the commitment"
    );
    assert!(
        verify(&commitment_f, &proof, ProveCh::fs()).is_err(),
        "a proof must not verify against another free-word commitment"
    );

    // Pad independence: same coins, one free word flipped. Every element
    // PIOP message is bit-identical; the commitment is not.
    let (p0, c0, claims0) = prove(&words, ProveCh::random());
    let (p1, c1, claims1) = prove(&flipped, ProveCh::random());
    assert_ne!(c0.cap, c1.cap);
    // The comparison below has teeth: the opening does read the free words.
    assert_ne!(p0.pcs_open.merged_rounds, p1.pcs_open.merged_rounds);
    assert_eq!(
        serialize(p0.element.as_ref().unwrap()).unwrap(),
        serialize(p1.element.as_ref().unwrap()).unwrap(),
        "an element PIOP message depends on a free word"
    );
    assert_eq!(claims0, claims1);
    verify(&c0, &p0, ProveCh::random()).expect("verifies under fixed coins");
    verify(&c1, &p1, ProveCh::random()).expect("verifies under fixed coins");
}

/// The challenger of one prove or verify call: Fiat–Shamir, or coins that
/// ignore the transcript (so two runs on different witnesses draw the same
/// challenges).
enum ProveCh {
    Fs(FsChallenger),
    Random(RandomChallenger),
}

impl ProveCh {
    fn fs() -> Self {
        ProveCh::Fs(FsChallenger::new(DOMAIN))
    }
    fn random() -> Self {
        ProveCh::Random(RandomChallenger::new(0xF4EE_C015))
    }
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

fn sha2_registry(nu: usize, free: FreeRegion) -> (Registry, BlockR1cs) {
    let r1cs = build_block_r1cs(nu);
    let registry = Registry::new_with_free_region(
        vec![TableType::from_block_r1cs(&r1cs).with_io_schema(sha2_schema())],
        nu,
        free,
    );
    (registry, r1cs)
}

/// One circuit statement (registry, circuit, tree) plus prove/verify drivers.
struct CircuitCase {
    registry: Registry,
    r1cs: BlockR1cs,
    tree: Tree,
    circuit: Circuit,
}

impl CircuitCase {
    fn new(nu: usize, k_leaves: usize, free: FreeRegion) -> Self {
        let (registry, r1cs) = sha2_registry(nu, free);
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

    fn prove<Ch: Challenger>(
        &self,
        free_words: Option<&[F128]>,
        ch: &mut Ch,
    ) -> (R1csProofCircuitMerged, Commitment) {
        let union = self.union();
        let pcs_params = union_pcs_params(&union);
        let nu = self.registry.nu();
        let slots = vec![UnionSlotProverInput::new(
            generate_witness_batch_major_partial(&self.tree.compressions, nu),
            self.r1cs.csc_lincheck_circuit(),
        )];
        let (proof, commitment, _) = match free_words {
            Some(free) => prove_fast_ligerito_union_circuit_with_free(
                &union,
                &self.circuit,
                &self.tree.public,
                &pcs_params,
                slots,
                Vec::new(),
                free,
                ch,
            ),
            None => prove_fast_ligerito_union_circuit(
                &union,
                &self.circuit,
                &self.tree.public,
                &pcs_params,
                slots,
                Vec::new(),
                ch,
            ),
        };
        (proof, commitment)
    }

    fn verify<Ch: Challenger>(
        &self,
        commitment: &Commitment,
        proof: &R1csProofCircuitMerged,
        ch: &mut Ch,
    ) -> bool {
        let union = self.union();
        let pcs_params = union_pcs_params(&union);
        verify_ligerito_union_circuit(
            &union,
            &self.circuit,
            &self.tree.public,
            &[self.r1cs.csc_lincheck_circuit()],
            commitment,
            proof,
            &pcs_params,
            ch,
        )
        .is_ok()
    }
}

/// A boolean circuit (gate relations, wiring, public IO) over a registry with
/// a free region proves and verifies; with fixed coins, flipping a free word
/// changes the commitment and no zerocheck, lincheck, wiring or ring-switch
/// message.
#[test]
fn sha256_circuit_free_region_roundtrip_and_pad_independence() {
    let (nu, k_leaves) = (7usize, 2usize); // 7 gates of 128 rows
    let free = FreeRegion::new(5, 100);
    let case = CircuitCase::new(nu, k_leaves, free);
    // SHA-256 slot [0, 2^22); free subcube at 2^22.
    assert_eq!(case.registry.m_bool(), 22);
    assert_eq!(case.registry.free_base(), 1 << 22);
    assert_eq!(case.registry.m_total(), 23);
    let union = case.union();
    assert_eq!(union_pcs_params(&union).m, 22);
    assert!(
        full_height_columns(&union.jagged_heights(), nu, union.dense_m() - 7).is_none(),
        "partial columns: the general transport"
    );

    let mut rng = Rng::new(0xF4EE_5A20);
    let words = random_free_words(&union, &mut rng);
    let mut flipped = words.clone();
    flipped[321] += F128::new(0, 1 << 40);

    let (proof, commitment) = case.prove(Some(&words), &mut FsChallenger::new(DOMAIN));
    assert!(
        case.verify(&commitment, &proof, &mut FsChallenger::new(DOMAIN)),
        "free-region circuit proof verifies"
    );
    let (proof_f, commitment_f) = case.prove(Some(&flipped), &mut FsChallenger::new(DOMAIN));
    assert!(case.verify(&commitment_f, &proof_f, &mut FsChallenger::new(DOMAIN)));
    assert_ne!(commitment.cap, commitment_f.cap);
    assert!(
        !case.verify(&commitment_f, &proof, &mut FsChallenger::new(DOMAIN)),
        "a proof must not verify against another free-word commitment"
    );

    let coins = || RandomChallenger::new(0x5A20_C015);
    let (p0, c0) = case.prove(Some(&words), &mut coins());
    let (p1, c1) = case.prove(Some(&flipped), &mut coins());
    assert_ne!(c0.cap, c1.cap, "the free words are committed");
    // The comparisons below have teeth: the opening does read the free words.
    assert_ne!(p0.pcs_open.merged_rounds, p1.pcs_open.merged_rounds);
    assert_eq!(
        serialize(p0.boolean.as_ref().unwrap()).unwrap(),
        serialize(p1.boolean.as_ref().unwrap()).unwrap(),
        "a zerocheck or lincheck message depends on a free word"
    );
    assert_eq!(
        serialize(&p0.wiring).unwrap(),
        serialize(&p1.wiring).unwrap(),
        "a wiring message depends on a free word"
    );
    assert_eq!(
        serialize(&p0.pcs_open.ring_switches).unwrap(),
        serialize(&p1.pcs_open.ring_switches).unwrap(),
        "a ring-switch message depends on a free word"
    );
    assert!(case.verify(&c0, &p0, &mut coins()));
    assert!(case.verify(&c1, &p1, &mut coins()));
}

/// Full-height slot columns plus a full-height free region satisfy the
/// block-first transport predicate; such a proof verifies too.
#[test]
fn full_height_free_region_takes_the_block_first_transport() {
    let nu = 6usize;
    let r1cs = build_block_r1cs(nu);
    let free = FreeRegion::new(2, 1 << nu);
    let registry =
        Registry::new_with_free_region(vec![TableType::from_block_r1cs(&r1cs)], nu, free);
    let union = UnionInstance::new(&registry, vec![1 << nu]);
    assert!(
        full_height_columns(&union.jagged_heights(), nu, union.dense_m() - 7).is_some(),
        "every used column is full: the block-first transport"
    );
    let pcs_params = union_pcs_params(&union);
    let mut rng = Rng::new(0xF4EE_B10C);
    let inputs: Vec<([u32; 8], [u32; 16])> = (0..1usize << nu)
        .map(|_| (from_fn(|_| rng.next_u32()), from_fn(|_| rng.next_u32())))
        .collect();
    let words = random_free_words(&union, &mut rng);
    let circuit = r1cs.csc_lincheck_circuit();
    let (proof, commitment, _) = prove_fast_ligerito_union_mixed_class_with_free(
        &union,
        &pcs_params,
        vec![UnionSlotProverInput::new(
            generate_witness_batch_major(&inputs, nu),
            circuit,
        )],
        Vec::new(),
        &words,
        &mut FsChallenger::new(DOMAIN),
    );
    verify_ligerito_union_mixed_class(
        &union,
        &[circuit],
        &commitment,
        &proof,
        &pcs_params,
        &mut FsChallenger::new(DOMAIN),
    )
    .expect("block-first proof with a free region verifies");
}

/// With no free region, the `_with_free` entries and an explicitly empty
/// region reproduce today's proofs byte for byte.
#[test]
fn empty_free_region_is_byte_identical() {
    let (nu, k_leaves) = (7usize, 2usize);
    let plain = CircuitCase::new(nu, k_leaves, FreeRegion::NONE);
    let explicit = CircuitCase::new(nu, k_leaves, FreeRegion::new(0, 17));
    assert_eq!(plain.registry.digest(), explicit.registry.digest());
    assert_eq!(plain.circuit.digest(), explicit.circuit.digest());
    let (p_old, c_old) = plain.prove(None, &mut FsChallenger::new(DOMAIN));
    let (p_new, c_new) = explicit.prove(Some(&[]), &mut FsChallenger::new(DOMAIN));
    assert_eq!(c_old.cap, c_new.cap);
    assert_eq!(serialize(&p_old).unwrap(), serialize(&p_new).unwrap());

    // The mixed-class entry on an element-only registry.
    let (w0, w1) = (F128::new(7, 0), F128::new(0, 3));
    let ty = gate_block(3, w0, w1);
    let witness = gate_witness(&ty, 12, 2731, w0, w1);
    let reg_plain = Registry::new(vec![TableType::element(ty.clone())], 12);
    let reg_none =
        Registry::new_with_free_region(vec![TableType::element(ty.clone())], 12, FreeRegion::NONE);
    let slot = || {
        vec![UnionElementSlotInput::new(|dst: &mut [F128]| {
            dst.copy_from_slice(&witness)
        })]
    };
    let u_plain = UnionInstance::new(&reg_plain, vec![2731]);
    let u_none = UnionInstance::new(&reg_none, vec![2731]);
    let (pa, ca, _) = prove_fast_ligerito_union_mixed_class(
        &u_plain,
        &union_pcs_params(&u_plain),
        Vec::new(),
        slot(),
        &mut FsChallenger::new(DOMAIN),
    );
    let (pb, cb, _) = prove_fast_ligerito_union_mixed_class_with_free(
        &u_none,
        &union_pcs_params(&u_none),
        Vec::new(),
        slot(),
        &[],
        &mut FsChallenger::new(DOMAIN),
    );
    assert_eq!(ca.cap, cb.cap);
    assert_eq!(serialize(&pa).unwrap(), serialize(&pb).unwrap());
}

/// A registry with a free region must be proved through a `_with_free` entry:
/// the plain entry has no free words to commit.
#[test]
#[should_panic(expected = "need one value per free word")]
fn plain_entry_rejects_a_free_region_registry() {
    let case = CircuitCase::new(7, 1, FreeRegion::new(1, 4));
    let _ = case.prove(None, &mut FsChallenger::new(DOMAIN));
}
