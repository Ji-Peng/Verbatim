//! The bit bus end to end: Boolean gadgets whose rows exchange selector-gated
//! bit-field tuples, proven and verified through the union prover and the
//! merged opening. Run with `--test-threads=1`: every test proves.

use flock_core::{
    challenger::FsChallenger,
    circuit::{
        WiringError,
        bitbus::BitTerm,
        boolean::{BooleanGate, CircuitBuilder, ColumnRole, ColumnSchema, ColumnVisitor, Var},
        builder::{CircuitShape, ShapeBuilder, SlotId},
        bus::BusDirection,
    },
    field::F128,
    merkle::HashKind,
    pcs::{
        Commitment, PcsParams,
        ligerito::{LigeritoProfile, embedded_initial_k_or_default},
    },
    product_gkr::ProductGkrError,
    proof::R1csProofCircuitMerged,
    test_rng::Rng,
    union::UnionInstance,
    verifier::{FlockVerifyError, verify_ligerito_union_circuit},
};
use flock_prover::prover::{UnionSlotProverInput, prove_fast_ligerito_union_circuit};

/// Row capacity `2^NU`: large enough that the padded union reaches the
/// smallest committed size with a shipped configuration.
const NU: usize = 13;
const SEND_ROWS: usize = 20;
const RECV_ROWS: usize = 13;
const KEY_BITS: u32 = 20;
const VALUE_BITS: u32 = 30;

/// One input word, and one derived bit: `gate = a_0 AND a_1`, the first
/// port's selector — a committed bit that is no part of a wired word.
struct Source;

struct SourceCols<T> {
    a: Vec<T>,
    gate: T,
}

impl ColumnSchema for Source {
    type Cols<T> = SourceCols<T>;
    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> SourceCols<V::Value> {
        SourceCols {
            a: v.bits("a", ColumnRole::Input, 128, 128),
            gate: v.bit("gate", ColumnRole::Witness),
        }
    }
}

/// One input word.
struct Sink;

impl ColumnSchema for Sink {
    type Cols<T> = Vec<T>;
    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> Vec<V::Value> {
        v.bits("b", ColumnRole::Input, 128, 128)
    }
}

/// A send port's fields in the word `a`: selector (bit of `a`, or the
/// derived `gate` bit), first key bit, first value bit.
const SEND: [(Option<usize>, usize, usize); 2] = [(None, 2, 40), (Some(127), 105, 72)];
/// A receive port's fields in the word `b`: selector, key, value.
const RECV: [(usize, usize, usize); 2] = [(0, 1, 21), (64, 65, 85)];

struct Setup {
    shape: CircuitShape,
    source: (SlotId, BooleanGate),
    sink: (SlotId, BooleanGate),
    full_height: bool,
}

fn setup(full_height: bool) -> Setup {
    let src = CircuitBuilder::compile(Source, |b: &mut CircuitBuilder, c: &SourceCols<Var>| {
        b.define_and(c.gate, c.a[0], c.a[1]);
    });
    let dst = CircuitBuilder::compile(Sink, |_: &mut CircuitBuilder, _: &Vec<Var>| {});
    let source = BooleanGate::new("source", src.circuit(), &["a"], &[], NU).unwrap();
    let sink = BooleanGate::new("sink", dst.circuit(), &["b"], &[], NU).unwrap();

    let mut sb = ShapeBuilder::new(NU);
    sb.prune_unwired();
    let source_id = sb.slot(source.clone());
    let sink_id = sb.slot(sink.clone());
    for _ in 0..SEND_ROWS {
        let a = sb.input();
        sb.gate(source_id, &[a]);
    }
    for _ in 0..RECV_ROWS {
        let b = sb.input();
        sb.gate(sink_id, &[b]);
    }
    let field = |gate: &BooleanGate, bits: &[flock_core::circuit::boolean::ValueId], first: usize, len: u32| {
        BitTerm::integer(
            (first..first + len as usize).map(|i| gate.bit_position(bits[i]).expect("a committed bit")),
            0,
        )
    };
    let cols = src.columns();
    for (sel, key, value) in SEND {
        let selector = match sel {
            Some(i) => cols.a[i],
            None => cols.gate,
        };
        sb.bit_port(
            source_id,
            BusDirection::Send,
            source.bit_position(selector),
            vec![
                field(&source, &cols.a, key, KEY_BITS),
                field(&source, &cols.a, value, VALUE_BITS),
            ],
        );
    }
    let b = dst.columns();
    for (sel, key, value) in RECV {
        sb.bit_port(
            sink_id,
            BusDirection::Recv,
            sink.bit_position(b[sel]),
            vec![
                field(&sink, &b, key, KEY_BITS),
                field(&sink, &b, value, VALUE_BITS),
            ],
        );
    }
    let shape = sb.finish().expect("a well-formed circuit");
    assert!(shape.circuit.bit_bus().is_some());
    Setup {
        shape,
        source: (source_id, source),
        sink: (sink_id, sink),
        full_height,
    }
}

fn put(word: &mut u128, first: usize, len: u32, value: u64) {
    let mask = ((1u128 << len) - 1) << first;
    *word = *word & !mask | (value as u128) << first;
}

/// Input words of a balanced witness: random words, a random subset of the
/// send slots selected, their tuples placed on random receive slots.
fn inputs(rng: &mut Rng) -> (Vec<u128>, Vec<u128>) {
    let word = |rng: &mut Rng| rng.next_u64() as u128 | (rng.next_u64() as u128) << 64;
    let mut a: Vec<u128> = (0..SEND_ROWS).map(|_| word(rng)).collect();
    let mut b: Vec<u128> = (0..RECV_ROWS).map(|_| word(rng)).collect();
    let mut sent = Vec::new();
    for row in a.iter_mut() {
        // Port 0 is selected by `a_0 AND a_1`, port 1 by bit 127.
        for (p, (_, key, value)) in SEND.iter().enumerate() {
            let on = if p == 0 { *row & 3 == 3 } else { *row >> 127 == 1 };
            if on && sent.len() < 2 * RECV_ROWS {
                let (k, v) = (rng.next_u64() & 0xF_FFFF, rng.next_u64() & 0x3FFF_FFFF);
                put(row, *key, KEY_BITS, k);
                put(row, *value, VALUE_BITS, v);
                sent.push((k, v));
            } else if on {
                // No receive slot left: deselect.
                if p == 0 { *row &= !1 } else { *row &= !(1 << 127) }
            }
        }
    }
    let order = rng.permutation(2 * RECV_ROWS);
    for (slot, &at) in order.iter().enumerate() {
        let (sel, key, value) = RECV[at / RECV_ROWS];
        let row = &mut b[at % RECV_ROWS];
        put(row, sel, 1, (slot < sent.len()) as u64);
        if let Some(&(k, v)) = sent.get(slot) {
            put(row, key, KEY_BITS, k);
            put(row, value, VALUE_BITS, v);
        }
    }
    assert!(sent.len() > 4, "the witness exercises the bus");
    (a, b)
}

impl Setup {
    fn union(&self) -> UnionInstance<'_> {
        let mut union = UnionInstance::new(&self.shape.registry, self.shape.counts.clone());
        if self.full_height {
            union.set_full_height_commit();
        }
        union
    }

    fn params(&self, union: &UnionInstance<'_>) -> PcsParams {
        let profile = LigeritoProfile::default();
        let m = union.dense_m();
        let log_batch_size = embedded_initial_k_or_default(m, profile);
        PcsParams {
            m,
            log_inv_rate: profile.log_inv_rate(),
            log_batch_size,
            profile,
            num_lanes: union.commit_lanes(log_batch_size),
            merkle_hash: HashKind::Blake3,
            zk: false,
        }
    }

    fn prove(&self, a: &[u128], b: &[u128]) -> (R1csProofCircuitMerged, Commitment) {
        let f = |x: &u128| F128::new(*x as u64, (*x >> 64) as u64);
        let values: Vec<F128> = a.iter().chain(b).map(f).collect();
        let plan = self.shape.fill_plan();
        let witness = self.shape.run_filled_deferred(&plan, &values, &[]);
        let union = self.union();
        let params = self.params(&union);
        let mut by_slot: Vec<(usize, UnionSlotProverInput<'_>)> = [&self.source, &self.sink]
            .into_iter()
            .map(|(id, gate)| {
                let rows = witness.rows::<BooleanGate>(*id);
                (
                    self.shape.registry_slot(*id),
                    UnionSlotProverInput::in_place(
                        move |dst| gate.pack_into(rows, dst),
                        gate.r1cs().csc_lincheck_circuit(),
                    ),
                )
            })
            .collect();
        by_slot.sort_by_key(|e| e.0);
        let inputs = by_slot.into_iter().map(|e| e.1).collect();
        let mut ch = FsChallenger::new(b"bit-bus-e2e");
        let (proof, commitment, _) = prove_fast_ligerito_union_circuit(
            &union,
            &self.shape.circuit,
            &[],
            &params,
            inputs,
            Vec::new(),
            &mut ch,
        );
        (proof, commitment)
    }

    fn verify(&self, proof: &R1csProofCircuitMerged, commitment: &Commitment) -> Result<(), FlockVerifyError> {
        let union = self.union();
        let params = self.params(&union);
        let mut gates = [&self.source, &self.sink];
        gates.sort_by_key(|(id, _)| self.shape.registry_slot(*id));
        let linchecks: Vec<&dyn flock_core::lincheck::LincheckCircuit> = gates
            .iter()
            .map(|(_, g)| g.r1cs().csc_lincheck_circuit() as &dyn flock_core::lincheck::LincheckCircuit)
            .collect();
        let mut ch = FsChallenger::new(b"bit-bus-e2e");
        verify_ligerito_union_circuit(
            &union,
            &self.shape.circuit,
            &[],
            &linchecks,
            commitment,
            proof,
            &params,
            &mut ch,
        )
        .map(|_| ())
    }
}

const MISMATCH: FlockVerifyError =
    FlockVerifyError::Wiring(WiringError::BusGkr(ProductGkrError::ProductMismatch));

/// Honest proofs verify under both commitment layouts, and every unbalanced
/// witness is rejected. Row counts are not multiples of eight.
#[test]
fn proves_verifies_and_rejects_unbalanced_witnesses() {
    for full_height in [false, true] {
        let s = setup(full_height);
        let mut rng = Rng::new(0xE2E_B17 + full_height as u64);
        let (a, b) = inputs(&mut rng);
        let (proof, commitment) = s.prove(&a, &b);
        s.verify(&proof, &commitment).expect("an honest proof verifies");

        let check = |a: &[u128], b: &[u128], what: &str| {
            let (proof, commitment) = s.prove(a, b);
            assert_eq!(s.verify(&proof, &commitment), Err(MISMATCH), "{what}");
        };
        // A tuple sent with selector 1 and not received.
        let on = (0..RECV_ROWS).find(|&j| b[j] & 1 == 1).expect("a receiving row");
        let mut bad = b.clone();
        bad[on] ^= 1;
        check(&a, &bad, "sent and not received");
        // A received tuple altered in one bit of a bit-field.
        let mut bad = b.clone();
        bad[on] ^= 1 << (1 + 7);
        check(&a, &bad, "received key bit");
        let mut bad = b.clone();
        bad[on] ^= 1 << (21 + 29);
        check(&a, &bad, "received value bit");
        // A send selector flipped: the derived bit, through one of its inputs.
        let mut bad = a.clone();
        bad[3] ^= 1 << 127;
        check(&bad, &b, "send selector");
        let sel = (0..SEND_ROWS).find(|&j| a[j] & 3 == 3).expect("a selected row");
        let mut bad = a.clone();
        bad[sel] ^= 2;
        check(&bad, &b, "derived send selector");
        // One more received tuple than was sent.
        if let Some(off) = (0..RECV_ROWS).find(|&j| b[j] >> 64 & 1 == 0) {
            let mut bad = b.clone();
            bad[off] ^= 1 << 64;
            check(&a, &bad, "received and not sent");
        }
    }
}

/// Every bus message is bound, and the opening checks the bus's claim: the
/// ring switch's own bit-slice message for it cannot move either.
#[test]
fn tampered_bus_messages_are_rejected() {
    let s = setup(false);
    let mut rng = Rng::new(0xE2E_0002);
    let (a, b) = inputs(&mut rng);
    let (proof, commitment) = s.prove(&a, &b);
    s.verify(&proof, &commitment).expect("an honest proof verifies");
    let n = proof.wiring.bus.as_ref().expect("a bus proof").gather.len();
    for i in (0..n).step_by(5) {
        let mut bad = proof.clone();
        bad.wiring.bus.as_mut().unwrap().gather[i] += F128::ONE;
        assert!(
            matches!(s.verify(&bad, &commitment), Err(FlockVerifyError::Wiring(_))),
            "bus message {i}"
        );
    }
    let mut bad = proof.clone();
    bad.wiring.bus = None;
    assert!(s.verify(&bad, &commitment).is_err());
    // The bus's claim is the third ring-switched claim of the opening.
    assert_eq!(proof.pcs_open.ring_switches.len(), 3);
    for i in [0, 77, 127] {
        let mut bad = proof.clone();
        bad.pcs_open.ring_switches[2].s_hat_v[i] += F128::ONE;
        assert!(
            matches!(s.verify(&bad, &commitment), Err(FlockVerifyError::PcsOpen(_))),
            "opening slice {i}"
        );
    }
}
