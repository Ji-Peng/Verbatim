//! The SHA-256 hash chain in zero-knowledge mode.
//!
//! - `Sha256ChainCircuit::new_zk` proves and verifies messages with a partial
//!   boundary word and with several blocks; the bundle survives its byte
//!   encoding; a wrong digest is rejected.
//! - The leak audit and the coupling on a wired multi-table hash chain with
//!   a public digest: two SHA-256 compressions chained from the public IV,
//!   the second block's third message word spliced from a private word and a
//!   public padding constant by a second table, the final chaining value
//!   published, plus one private compression of a private block whose output
//!   stays private. The digest fixes the chained message; the private block
//!   is where two witnesses of the same statement differ. With the second
//!   proof's randomness coupled to the first's and the verifier's coins
//!   fixed, every field of the two bundles that is not a hash over salted
//!   level-0 leaves is bit-identical.
//!
//! Run with `cargo test --profile ci -p verbatim-hash --test zk`.

use flock_core::union::UnionInstance;
use flock_core::{
    challenger::RandomChallenger,
    circuit::{
        boolean::BooleanGate,
        builder::{CircuitShape, CircuitWitness, ShapeBuilder, SlotId},
    },
    field::F128,
    lincheck::LincheckCircuit,
    pcs::PcsParams,
    schedule::FreeRegion,
    zk::ZkRandomness,
};
use flock_prover::{
    proof_io::ZkCircuitProofBundle,
    prover::{UnionSlotProverInput, ZkAttemptOptions},
    r1cs_hashes::sha2::SHA256_IV,
    zk::{
        MaskGate, MaskTable, ZkProveOptions, ZkProved, prove_zk,
        testing::{Category, audited, couple, differences},
        verify_zk, zk_free_region, zk_pcs_params,
    },
};
use sha2::{Digest, Sha256};
use verbatim_hash::{Sha256ChainCircuit, Sha256Gate, encoding::pack_state, pad_word_gate};

fn bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ seed;
    (0..len)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) as u8
        })
        .collect()
}

/// Proofs of the zero-knowledge chain verify (also after the byte
/// encoding), and give the true SHA-256 digest; another digest is rejected.
#[test]
fn zero_knowledge_chain_proves_and_verifies() {
    for len in [55usize, 120] {
        let msg = bytes(len, len as u64);
        let circuit = Sha256ChainCircuit::new_zk(len);
        assert!(circuit.is_zk());
        let (bundle, digest) = circuit.prove_zk(&msg).expect("a proof");
        let want: [u8; 32] = Sha256::digest(&msg).into();
        assert_eq!(digest, want);
        circuit.verify_zk(&digest, &bundle).expect("accepted");
        let decoded = ZkCircuitProofBundle::from_bytes(&bundle.to_bytes()).expect("decodes");
        circuit
            .verify_zk(&digest, &decoded)
            .expect("the decoded proof");
        let mut other = digest;
        other[31] ^= 1;
        assert!(
            circuit.verify_zk(&other, &bundle).is_err(),
            "another digest"
        );
        flock_core::scratch::clear();
    }
}

const NU: usize = 7;
const REM: usize = 5;
const COINS: u64 = 0x5EED_C4A1;

/// The hash chain with a public digest and a private side block.
struct Chain {
    shape: CircuitShape,
    mask: MaskTable,
    sha: SlotId,
    pad: (SlotId, BooleanGate),
    /// Fixed public words in declaration order: IV (2), padding constant,
    /// last message word.
    fixed: Vec<F128>,
}

const PAD_CONST: F128 = F128::new(0x0000_0080_0000_0000, 0);
const TAIL: F128 = F128::new(0, 0x0000_0320_0000_0000);

fn build(free: FreeRegion) -> Chain {
    let mut sb = ShapeBuilder::new(NU);
    sb.free_region(free);
    sb.prune_unwired();
    let sha = sb.slot(Sha256Gate::new());
    let gate = pad_word_gate(REM, NU).expect("the splice gate");
    let pad = sb.slot(gate.clone());
    let iv = pack_state(&SHA256_IV);
    let fixed = vec![iv[0], iv[1], PAD_CONST, TAIL];
    let iv_w = [sb.fixed_public_input(iv[0]), sb.fixed_public_input(iv[1])];
    let pad_w = sb.fixed_public_input(PAD_CONST);
    let tail_w = sb.fixed_public_input(TAIL);
    // Private inputs: block 1 (4 words), block 2 (2 words + the raw word of
    // the splice), the side block (4 words).
    let m: Vec<_> = (0..4).map(|_| sb.input()).collect();
    let p: Vec<_> = (0..2).map(|_| sb.input()).collect();
    let raw = sb.input();
    let s: Vec<_> = (0..4).map(|_| sb.input()).collect();
    let h1 = sb.gate(sha, &[iv_w[0], iv_w[1], m[0], m[1], m[2], m[3]]);
    let spliced = sb.gate(pad, &[raw, pad_w])[0];
    let h2 = sb.gate(sha, &[h1[0], h1[1], p[0], p[1], spliced, tail_w]);
    sb.publish(h2[0]);
    sb.publish(h2[1]);
    sb.gate(sha, &[iv_w[0], iv_w[1], s[0], s[1], s[2], s[3]]);
    let mask = MaskTable::add(&mut sb, NU, MaskGate::DEFAULT_ROWS);
    Chain {
        shape: sb.finish().expect("a valid circuit"),
        mask,
        sha,
        pad: (pad, gate),
        fixed,
    }
}

fn chain() -> Chain {
    let plain = build(FreeRegion::NONE);
    build(zk_free_region(&plain.shape))
}

impl Chain {
    fn params(&self) -> PcsParams {
        let union = UnionInstance::new(&self.shape.registry, self.shape.counts.clone());
        zk_pcs_params(&union).expect("a SecureZk configuration")
    }

    /// The witness for main-chain words `main` (block 1, block 2's two
    /// words, the raw word) and side-block words `side`.
    fn run(&self, main: &[F128; 7], side: &[F128; 4]) -> CircuitWitness {
        let mut inputs = self.fixed.clone();
        inputs.extend_from_slice(main);
        inputs.extend_from_slice(side);
        self.shape.run(&inputs, &[])
    }

    fn slots<'a>(&'a self, w: &'a CircuitWitness) -> Vec<Option<UnionSlotProverInput<'a>>> {
        let n = self.shape.registry.num_types();
        let mut v: Vec<Option<UnionSlotProverInput<'a>>> = (0..n).map(|_| None).collect();
        let rows = w.rows::<Sha256Gate>(self.sha);
        v[self.shape.registry_slot(self.sha)] = Some(UnionSlotProverInput::in_place(
            move |dst| Sha256Gate::pack_into(rows, NU, dst),
            Sha256Gate::lincheck_circuit(),
        ));
        let (id, gate) = &self.pad;
        let rows = w.rows::<BooleanGate>(*id);
        v[self.shape.registry_slot(*id)] = Some(UnionSlotProverInput::in_place(
            move |dst| gate.pack_into(rows, dst),
            gate.r1cs().csc_lincheck_circuit(),
        ));
        v
    }

    fn linchecks(&self) -> Vec<&dyn LincheckCircuit> {
        let mut v: Vec<(usize, &dyn LincheckCircuit)> = vec![
            (
                self.shape.registry_slot(self.sha),
                Sha256Gate::lincheck_circuit(),
            ),
            (
                self.shape.registry_slot(self.pad.0),
                self.pad.1.r1cs().csc_lincheck_circuit(),
            ),
            (
                self.shape.registry_slot(self.mask.slot()),
                self.mask.lincheck_circuit(),
            ),
        ];
        v.sort_by_key(|(i, _)| *i);
        v.into_iter().map(|(_, c)| c).collect()
    }

    fn prove(&self, w: &CircuitWitness, rand: ZkRandomness) -> ZkProved {
        let mut r = Some(rand);
        prove_zk(
            &self.shape,
            &self.mask,
            &w.public,
            &self.params(),
            || self.slots(w),
            move || r.take().expect("one attempt"),
            ZkProveOptions {
                attempt: ZkAttemptOptions {
                    trace: true,
                    ..ZkAttemptOptions::default()
                },
                ..ZkProveOptions::default()
            },
            &mut RandomChallenger::new(COINS),
        )
        .expect("an honest proof")
    }

    fn verify(&self, public: &[F128], bundle: &ZkCircuitProofBundle) {
        verify_zk(
            &self.shape,
            &self.mask,
            &self.linchecks(),
            public,
            bundle,
            &self.params(),
            &mut RandomChallenger::new(COINS),
        )
        .expect("accepted");
    }
}

fn words(seed: u64, n: usize) -> Vec<F128> {
    let b = bytes(16 * n, seed);
    b.chunks(16)
        .map(|c| {
            F128::new(
                u64::from_le_bytes(c[..8].try_into().unwrap()),
                u64::from_le_bytes(c[8..].try_into().unwrap()),
            )
        })
        .collect()
}

/// The leak audit and the coupling on the hash chain with a public digest
/// (see the module documentation).
#[test]
fn hash_chain_leak_audit_and_coupling() {
    let c = chain();
    let main: [F128; 7] = words(1, 7).try_into().unwrap();
    let w1 = c.run(&main, &words(2, 4).try_into().unwrap());
    let w2 = c.run(&main, &words(3, 4).try_into().unwrap());
    assert_eq!(w1.public, w2.public, "one public statement");
    assert_eq!(
        w1.public.len(),
        6,
        "IV, padding constant, last word, digest"
    );
    let seed: [u8; 32] = core::array::from_fn(|i| 0x77 ^ i as u8);
    let p1 = c.prove(&w1, ZkRandomness::from_seed(seed));
    let p2 = c.prove(&w2, ZkRandomness::from_seed([0x99; 32]));
    let (l1, l2) = (audited(&p1.bundle), audited(&p2.bundle));
    let d = differences(&l1, &l2);
    assert!(!d.contains_key(&Category::Public), "public fields: {d:#?}");
    assert!(d.contains_key(&Category::Masked));

    let coupled = couple(
        &c.shape,
        &c.mask,
        &c.params(),
        seed,
        p1.record.as_ref().expect("traced"),
        |rand| c.prove(&w2, rand).record.expect("traced"),
    );
    let p3 = c.prove(&w2, coupled.instance());
    let d = differences(&l1, &audited(&p3.bundle));
    assert!(
        !d.contains_key(&Category::Public) && !d.contains_key(&Category::Masked),
        "coupled proofs differ outside salted hashes: {d:#?}"
    );
    assert!(d[&Category::SaltedHash].contains_key("commitment.cap[][]"));
    assert_ne!(
        p1.record.as_ref().unwrap().record.zerocheck_unmasked,
        p3.record.as_ref().unwrap().record.zerocheck_unmasked,
        "different witnesses"
    );
    for p in [&p1, &p2, &p3] {
        c.verify(&w1.public, &p.bundle);
    }
    let mut wrong = w1.public.clone();
    wrong[5].hi ^= 1;
    assert!(
        verify_zk(
            &c.shape,
            &c.mask,
            &c.linchecks(),
            &wrong,
            &p1.bundle,
            &c.params(),
            &mut RandomChallenger::new(COINS),
        )
        .is_err(),
        "another digest"
    );
    eprintln!(
        "hash chain: m = {}, salted-hash differences {:?}",
        c.params().m,
        d.get(&Category::SaltedHash)
    );
}
