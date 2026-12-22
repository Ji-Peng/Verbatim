//! The stage-one zero-knowledge path with padded grand-product arguments:
//! the wiring's product GKR and gathers, a tuple bus, and a bit bus.
//!
//! Three circuits, each with the mask table (its wiring blinding word kept
//! in the wiring product, its bus blinding word on the bus):
//!
//! - **wired**: a chain of relay rows (`out = in`, each `in` wired to the
//!   previous `out`, the first a private input) and a short chain that
//!   starts at a fixed public word, so the wiring carries public cells;
//! - **tuple**: the same with a tuple bus that sends every `in` and receives
//!   every `out`;
//! - **bit**: two Boolean gadgets whose rows exchange selector-gated
//!   bit-field tuples over a bit bus, the mask table blinding it through two
//!   bit ports.
//!
//! What is checked: honest proofs verify (fresh pads, Fiat–Shamir); under
//! fixed coins every padded wiring and bus message and every triple answer,
//! flipped in one bit, is rejected by the opening, and a flipped root by the
//! clear root test; zero pads give the clear messages byte for byte; the
//! messages do not depend on the pads; two witnesses of one statement give
//! bit-identical wiring and bus messages, roots included, once the second
//! pads are coupled and its blinding words solved for.
//!
//! Run with `cargo test --release -p flock-prover --test it zk_s2_1::`; the
//! measurement is `-- --ignored --nocapture zk_s2_1_measure`.

use std::{collections::HashMap, sync::OnceLock, time::Instant};

use rayon::prelude::*;

use bincode::serialized_size;
use flock_core::{
    challenger::{Challenger, FsChallenger, RandomChallenger},
    circuit::{
        WiringZkLayout,
        bitbus::BitTerm,
        boolean::{BooleanGate, CircuitBuilder, ColumnRole, ColumnSchema, ColumnVisitor, Var},
        builder::{CircuitShape, GateType, ShapeBuilder, SlotId, SlotWitness},
        bus::{BusDirection, BusTerm},
        prove_wiring_claims_with_grinding, prove_wiring_claims_zk,
        verify_wiring_claims_with_grinding,
    },
    field::F128,
    lincheck::{LincheckCircuit, QuirkyPoint, SkipPoint},
    pcs::{
        Commitment, PcsOpenError, PcsParams,
        ligerito::{LigeritoProfile, embedded_initial_k_or_default},
    },
    product_gkr::{BatchedLayerProof, ProductGkrError},
    proof::{R1csProofCircuitMerged, UnionClassClaims},
    r1cs::{BlockR1cs, SparseBinaryMatrix, WitnessLayout},
    schedule::{FreeRegion, IoWord, TableType},
    test_rng::Rng,
    union::UnionInstance,
    verifier::{
        FlockVerifyError,
        zk_stage1::{
            R1csProofCircuitMergedZkStage1, replay_wiring_padded, stage1_derive_triple_words,
            stage1_free_region, stage1_products, stage1_tape,
            verify_ligerito_union_circuit_zk_stage1,
        },
    },
    zerocheck::K_SKIP,
    zk::{
        PadChain, bit_mask_rank_of_claims, full_rank_for,
        rank::{zerocheck_r_outer_len, zerocheck_r_rest},
    },
};
use flock_prover::{
    prover::{
        UnionSlotProverInput, ZkStage1Record, prove_fast_ligerito_union_circuit_with_free,
        prove_fast_ligerito_union_circuit_zk_stage1,
        prove_fast_ligerito_union_circuit_zk_stage1_with_free_words,
    },
    zk::{MaskGate, MaskRow, MaskTable, bit_mask_words, mask_gate::write_witness},
};

const DOMAIN: &[u8] = b"flock-zk-s2-1-test-v0";
const COINS: u64 = 0x5EED_2C11;

fn fs() -> FsChallenger {
    FsChallenger::new(DOMAIN)
}

fn coins() -> RandomChallenger {
    RandomChallenger::new(COINS)
}

// ---------------------------------------------------------------------------
// The relay gate: `out = in · pin`, word 0 `in`, word 1 `out`, bit 256 pin.
// ---------------------------------------------------------------------------

struct RelayGate {
    nu: usize,
}

impl RelayGate {
    const K_LOG: usize = 9;
    const IN: usize = 0;
    const OUT: usize = 128;
    const PIN: usize = 256;
    const USEFUL_BITS: usize = 257;
    const IN_IO: usize = 0;
    const OUT_IO: usize = 1;

    fn r1cs(nu: usize) -> BlockR1cs {
        let k = 1usize << Self::K_LOG;
        let mut a: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut b: Vec<Vec<usize>> = vec![Vec::new(); k];
        for j in 0..128 {
            a[Self::IN + j] = vec![Self::IN + j];
            b[Self::IN + j] = vec![Self::PIN];
            a[Self::OUT + j] = vec![Self::IN + j];
            b[Self::OUT + j] = vec![Self::PIN];
        }
        a[Self::PIN] = vec![Self::PIN];
        b[Self::PIN] = vec![Self::PIN];
        let id: Vec<Vec<usize>> = (0..k).map(|i| vec![i]).collect();
        let m = |rows| SparseBinaryMatrix::new(k, k, rows);
        BlockR1cs {
            m: nu + Self::K_LOG,
            k_log: Self::K_LOG,
            k_skip: K_SKIP,
            useful_bits: Self::USEFUL_BITS,
            a_0: m(a),
            b_0: m(b),
            c_0: m(id),
            layout: WitnessLayout::BatchMajor,
            const_pin: Some(Self::PIN),
            digest_cache: OnceLock::new(),
            csc_cache: OnceLock::new(),
        }
    }

    /// `(z, a, b, stripe)` of the slot, BatchMajor, dummy rows zero.
    fn witness(rows: &[F128], nu: usize) -> (Vec<F128>, Vec<F128>, Vec<F128>, Vec<u8>) {
        let words = 1usize << (Self::K_LOG - 7);
        let len = words << nu;
        let (mut z, mut a, mut b) = (
            vec![F128::ZERO; len],
            vec![F128::ZERO; len],
            vec![F128::ZERO; len],
        );
        let ones = F128::new(u64::MAX, u64::MAX);
        for (j, &x) in rows.iter().enumerate() {
            let at = |w: usize| (w << nu) + j;
            z[at(0)] = x;
            z[at(1)] = x;
            z[at(2)] = F128::ONE;
            a[at(0)] = x;
            a[at(1)] = x;
            a[at(2)] = F128::ONE;
            b[at(0)] = ones;
            b[at(1)] = ones;
            b[at(2)] = F128::ONE;
        }
        let k = 1usize << Self::K_LOG;
        let mut stripe = vec![0u8; (1usize << nu) / 8 * k];
        for (j, &x) in rows.iter().enumerate() {
            let (g, r) = (j / 8, j % 8);
            for c in 0..Self::USEFUL_BITS {
                let bit = match c {
                    c if c < 256 => {
                        let i = c % 128;
                        (if i < 64 { x.lo >> i } else { x.hi >> (i - 64) }) & 1
                    }
                    _ => 1,
                };
                stripe[g * k + c] |= (bit as u8) << r;
            }
        }
        (z, a, b, stripe)
    }
}

impl GateType for RelayGate {
    type Row = F128;
    type Hint = ();

    fn table(&self) -> TableType {
        TableType::from_block_r1cs(&Self::r1cs(self.nu))
            .with_io_schema(vec![IoWord::input(0), IoWord::output(1)])
    }

    fn eval(&self, inputs: &[F128], _hint: &(), outputs: &mut Vec<F128>) -> F128 {
        outputs.push(inputs[0]);
        inputs[0]
    }

    fn witness(&self, _rows: &[F128], _nu: usize) -> SlotWitness {
        SlotWitness::DeferredToRows
    }
}

// ---------------------------------------------------------------------------
// The bit-bus gadgets: a source row sends two selector-gated (key, value)
// tuples read from its word `a`, a sink row receives two from its word `b`.
// ---------------------------------------------------------------------------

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

struct Sink;

impl ColumnSchema for Sink {
    type Cols<T> = Vec<T>;
    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> Vec<V::Value> {
        v.bits("b", ColumnRole::Input, 128, 128)
    }
}

const BIT_NU: usize = 13;
const SEND_ROWS: usize = 20;
const RECV_ROWS: usize = 13;
const KEY_BITS: u32 = 20;
const VALUE_BITS: u32 = 30;
/// A send port's fields in `a`: selector (bit of `a`, or the derived `gate`
/// bit `a_0 AND a_1`), first key bit, first value bit.
const SEND: [(Option<usize>, usize, usize); 2] = [(None, 2, 40), (Some(127), 105, 72)];
/// A receive port's fields in `b`: selector, key, value.
const RECV: [(usize, usize, usize); 2] = [(0, 1, 21), (64, 65, 85)];
const BIT_WIDTH: usize = 2;

// ---------------------------------------------------------------------------
// The three statements.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Wired,
    Tuple,
    Bit,
}

const KINDS: [Kind; 3] = [Kind::Wired, Kind::Tuple, Kind::Bit];

const RELAY_NU: usize = 10;
const N_RELAY: usize = 40;
const N_PUBLIC_RELAY: usize = 3;
const PUBLIC_WORD: F128 = F128::new(0xC0FF_EE00_1234, 7);

/// One witness: the private relay input, or the bit gadgets' input words.
#[derive(Clone, Debug)]
enum Wit {
    Relay(F128),
    Bit(Vec<u128>, Vec<u128>),
}

struct App {
    kind: Kind,
    shape: CircuitShape,
    mask: MaskTable,
    relay: Option<(SlotId, BlockR1cs)>,
    gadgets: Option<[(SlotId, BooleanGate); 2]>,
    nu: usize,
    public: Vec<F128>,
}

fn build(kind: Kind, free: FreeRegion) -> App {
    match kind {
        Kind::Wired | Kind::Tuple => {
            let nu = RELAY_NU;
            let mut b = ShapeBuilder::new(nu);
            b.free_region(free);
            let relay = b.slot(RelayGate { nu });
            let mut w = b.input();
            for _ in 0..N_RELAY {
                w = b.gate(relay, &[w])[0];
            }
            let mut v = b.fixed_public_input(PUBLIC_WORD);
            for _ in 0..N_PUBLIC_RELAY {
                v = b.gate(relay, &[v])[0];
            }
            let mut mask = MaskTable::add(&mut b, nu, MaskGate::DEFAULT_ROWS);
            if kind == Kind::Tuple {
                let port = |io| vec![BusTerm::word(io)];
                b.bus_port(relay, BusDirection::Send, port(RelayGate::IN_IO));
                b.bus_port(relay, BusDirection::Recv, port(RelayGate::OUT_IO));
                mask.add_bus_blinding(&mut b, 1);
            }
            b.prune_unwired();
            App {
                kind,
                shape: b.finish().expect("a valid circuit"),
                mask,
                relay: Some((relay, RelayGate::r1cs(nu))),
                gadgets: None,
                nu,
                public: vec![PUBLIC_WORD],
            }
        }
        Kind::Bit => {
            let nu = BIT_NU;
            let src =
                CircuitBuilder::compile(Source, |b: &mut CircuitBuilder, c: &SourceCols<Var>| {
                    b.define_and(c.gate, c.a[0], c.a[1]);
                });
            let dst = CircuitBuilder::compile(Sink, |_: &mut CircuitBuilder, _: &Vec<Var>| {});
            let source = BooleanGate::new("source", src.circuit(), &["a"], &[], nu).unwrap();
            let sink = BooleanGate::new("sink", dst.circuit(), &["b"], &[], nu).unwrap();
            let mut sb = ShapeBuilder::new(nu);
            sb.free_region(free);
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
            let field = |gate: &BooleanGate,
                         bits: &[flock_core::circuit::boolean::ValueId],
                         first: usize,
                         len: u32| {
                BitTerm::integer(
                    (first..first + len as usize)
                        .map(|i| gate.bit_position(bits[i]).expect("a committed bit")),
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
            let bcols = dst.columns();
            for (sel, key, value) in RECV {
                sb.bit_port(
                    sink_id,
                    BusDirection::Recv,
                    sink.bit_position(bcols[sel]),
                    vec![
                        field(&sink, &bcols, key, KEY_BITS),
                        field(&sink, &bcols, value, VALUE_BITS),
                    ],
                );
            }
            let mut mask = MaskTable::add(&mut sb, nu, MaskGate::DEFAULT_ROWS);
            mask.add_bit_bus_blinding(&mut sb, BIT_WIDTH);
            let shape = sb.finish().expect("a well-formed circuit");
            assert!(shape.circuit.bit_bus().is_some());
            App {
                kind,
                shape,
                mask,
                relay: None,
                gadgets: Some([(source_id, source), (sink_id, sink)]),
                nu,
                public: Vec::new(),
            }
        }
    }
}

/// The statement with a free region sized for the stage-one tape.
fn app(kind: Kind) -> App {
    let plain = build(kind, FreeRegion::NONE);
    let free = stage1_free_region(&plain.union(), &plain.shape.circuit);
    build(kind, free)
}

fn put(word: &mut u128, first: usize, len: u32, value: u64) {
    let mask = ((1u128 << len) - 1) << first;
    *word = *word & !mask | (value as u128) << first;
}

/// Input words of a balanced bit-bus witness.
fn bit_inputs(rng: &mut Rng) -> (Vec<u128>, Vec<u128>) {
    let word = |rng: &mut Rng| rng.next_u64() as u128 | (rng.next_u64() as u128) << 64;
    let mut a: Vec<u128> = (0..SEND_ROWS).map(|_| word(rng)).collect();
    let mut b: Vec<u128> = (0..RECV_ROWS).map(|_| word(rng)).collect();
    let mut sent = Vec::new();
    for row in a.iter_mut() {
        for (p, (_, key, value)) in SEND.iter().enumerate() {
            let on = if p == 0 {
                *row & 3 == 3
            } else {
                *row >> 127 == 1
            };
            if on && sent.len() < 2 * RECV_ROWS {
                let (k, v) = (rng.next_u64() & 0xF_FFFF, rng.next_u64() & 0x3FFF_FFFF);
                put(row, *key, KEY_BITS, k);
                put(row, *value, VALUE_BITS, v);
                sent.push((k, v));
            } else if on {
                if p == 0 {
                    *row &= !1
                } else {
                    *row &= !(1 << 127)
                }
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

type ZkOut = (
    R1csProofCircuitMergedZkStage1,
    Commitment,
    UnionClassClaims,
    ZkStage1Record,
);

impl App {
    fn union(&self) -> UnionInstance<'_> {
        UnionInstance::new(&self.shape.registry, self.shape.counts.clone())
    }

    fn params(&self, union: &UnionInstance<'_>, zk: bool) -> PcsParams {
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

    fn witness(&self, seed: u64) -> Wit {
        let mut rng = Rng::new(seed);
        match self.kind {
            Kind::Bit => {
                let (a, b) = bit_inputs(&mut rng);
                Wit::Bit(a, b)
            }
            _ => Wit::Relay(rng.f128()),
        }
    }

    fn mask_rows(&self, seed: u64) -> Vec<MaskRow> {
        let mut rng = Rng::new(seed);
        self.mask.sample_rows(|| rng.f128())
    }

    fn linchecks(&self) -> Vec<&dyn LincheckCircuit> {
        let n = self.shape.registry.num_types();
        let mut v: Vec<Option<&dyn LincheckCircuit>> = vec![None; n];
        v[self.shape.registry_slot(self.mask.slot())] = Some(self.mask.lincheck_circuit());
        if let Some((s, r1cs)) = &self.relay {
            v[self.shape.registry_slot(*s)] = Some(r1cs.csc_lincheck_circuit());
        }
        for (s, gate) in self.gadgets.iter().flatten() {
            v[self.shape.registry_slot(*s)] = Some(gate.r1cs().csc_lincheck_circuit());
        }
        v.into_iter().map(Option::unwrap).collect()
    }

    /// Runs `f` on the public words and the per-slot prover inputs (registry
    /// order) of witness `wit` with mask rows `mask`.
    fn with_inputs<R>(
        &self,
        wit: &Wit,
        mask: &[MaskRow],
        f: impl FnOnce(&[F128], Vec<UnionSlotProverInput<'_>>) -> R,
    ) -> R {
        let n = self.shape.registry.num_types();
        // The witness outlives the slot inputs that borrow its rows.
        let witness = match wit {
            Wit::Relay(x) => self.shape.run(&[*x, PUBLIC_WORD], &[]),
            Wit::Bit(a, b) => {
                let to_f = |x: &u128| F128::new(*x as u64, (*x >> 64) as u64);
                let values: Vec<F128> = a.iter().chain(b).map(to_f).collect();
                let plan = self.shape.fill_plan();
                self.shape.run_filled_deferred(&plan, &values, &[])
            }
        };
        assert_eq!(witness.public, self.public);
        let mut slots: Vec<Option<UnionSlotProverInput<'_>>> = (0..n).map(|_| None).collect();
        slots[self.shape.registry_slot(self.mask.slot())] = Some(self.mask.slot_input(mask));
        if let Some((s, r1cs)) = &self.relay {
            let rows = witness.rows::<RelayGate>(*s).to_vec();
            slots[self.shape.registry_slot(*s)] = Some(UnionSlotProverInput::new(
                RelayGate::witness(&rows, self.nu),
                r1cs.csc_lincheck_circuit(),
            ));
        }
        for (id, gate) in self.gadgets.iter().flatten() {
            let rows = witness.rows::<BooleanGate>(*id);
            slots[self.shape.registry_slot(*id)] = Some(UnionSlotProverInput::in_place(
                move |dst| gate.pack_into(rows, dst),
                gate.r1cs().csc_lincheck_circuit(),
            ));
        }
        f(
            &self.public,
            slots.into_iter().map(Option::unwrap).collect(),
        )
    }

    fn prove_zk<Ch: Challenger + Clone>(
        &self,
        wit: &Wit,
        mask: &[MaskRow],
        words: &[F128],
        ch: &mut Ch,
    ) -> ZkOut {
        let union = self.union();
        let params = self.params(&union, true);
        self.with_inputs(wit, mask, |public, slots| {
            prove_fast_ligerito_union_circuit_zk_stage1_with_free_words(
                &union,
                &self.shape.circuit,
                public,
                &params,
                slots,
                Vec::new(),
                words,
                ch,
            )
        })
    }

    fn prove_zk_fresh<Ch: Challenger + Clone>(
        &self,
        wit: &Wit,
        mask: &[MaskRow],
        ch: &mut Ch,
    ) -> (R1csProofCircuitMergedZkStage1, Commitment, UnionClassClaims) {
        let union = self.union();
        let params = self.params(&union, true);
        self.with_inputs(wit, mask, |public, slots| {
            prove_fast_ligerito_union_circuit_zk_stage1(
                &union,
                &self.shape.circuit,
                public,
                &params,
                slots,
                Vec::new(),
                ch,
            )
        })
    }

    fn prove_clear<Ch: Challenger>(
        &self,
        wit: &Wit,
        mask: &[MaskRow],
        words: &[F128],
        ch: &mut Ch,
    ) -> (R1csProofCircuitMerged, Commitment) {
        let union = self.union();
        let params = self.params(&union, false);
        self.with_inputs(wit, mask, |public, slots| {
            let (p, c, _) = prove_fast_ligerito_union_circuit_with_free(
                &union,
                &self.shape.circuit,
                public,
                &params,
                slots,
                Vec::new(),
                words,
                ch,
            );
            (p, c)
        })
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
            &self.shape.circuit,
            &self.public,
            &self.linchecks(),
            commitment,
            proof,
            &self.params(&union, true),
            ch,
        )
    }

    fn verify_clear<Ch: Challenger>(
        &self,
        commitment: &Commitment,
        proof: &R1csProofCircuitMerged,
        ch: &mut Ch,
    ) -> Result<UnionClassClaims, FlockVerifyError> {
        let union = self.union();
        flock_core::verifier::verify_ligerito_union_circuit(
            &union,
            &self.shape.circuit,
            &self.public,
            &self.linchecks(),
            commitment,
            proof,
            &self.params(&union, false),
            ch,
        )
    }

    /// Uniform free words with the stage-one triple words derived.
    fn honest_words(&self, seed: u64) -> Vec<F128> {
        let union = self.union();
        let mut words = Rng::new(seed).f128_vec(union.free_word_count());
        stage1_derive_triple_words(&union, &self.shape.circuit, &mut words)
            .expect("the region holds the triples");
        words
    }

    fn zero_words(&self) -> Vec<F128> {
        vec![F128::ZERO; self.union().free_word_count()]
    }

    /// The padded union buffer `z` the wiring argument reads, written slot
    /// by slot as the prover writes it.
    fn packed(&self, wit: &Wit, mask: &[MaskRow]) -> Vec<F128> {
        let union = self.union();
        let n = union.packed_len();
        let (mut z, mut a, mut b) = (
            vec![F128::ZERO; n],
            vec![F128::ZERO; n],
            vec![F128::ZERO; n],
        );
        let witness = match wit {
            Wit::Relay(x) => self.shape.run(&[*x, PUBLIC_WORD], &[]),
            Wit::Bit(a, b) => {
                let to_f = |x: &u128| F128::new(*x as u64, (*x >> 64) as u64);
                let values: Vec<F128> = a.iter().chain(b).map(to_f).collect();
                self.shape
                    .run_filled_deferred(&self.shape.fill_plan(), &values, &[])
            }
        };
        let mut dests: Vec<Option<_>> = union
            .slot_dests(&mut z, &mut a, &mut b, false, false)
            .into_iter()
            .map(Some)
            .collect();
        let mut take = |s: SlotId| dests[self.shape.registry_slot(s)].take().unwrap();
        write_witness(mask, take(self.mask.slot()));
        if let Some((s, _)) = &self.relay {
            let rows = witness.rows::<RelayGate>(*s).to_vec();
            let (rz, _, _, _) = RelayGate::witness(&rows, self.nu);
            take(*s).z[..rz.len()].copy_from_slice(&rz);
        }
        for (s, gate) in self.gadgets.iter().flatten() {
            gate.pack_into(witness.rows::<BooleanGate>(*s), take(*s));
        }
        z
    }
}

/// Every padded element of the wiring argument (with its bus), in pad order
/// on the wiring chain.
fn wiring_padded(p: &mut R1csProofCircuitMergedZkStage1) -> Vec<&mut F128> {
    fn layers<'a>(v: &mut Vec<&'a mut F128>, ls: &'a mut [BatchedLayerProof]) {
        for l in ls {
            for (a, b) in &mut l.rounds {
                v.push(a);
                v.push(b);
            }
            v.extend([&mut l.vl0, &mut l.vl1, &mut l.vr0, &mut l.vr1]);
        }
    }
    let w = &mut p.inner.wiring;
    let mut v: Vec<&mut F128> = Vec::new();
    layers(&mut v, &mut w.gkr.layers);
    v.push(&mut w.gkr.f_eval);
    v.push(&mut w.gkr.g_eval);
    v.extend(w.gather.iter_mut());
    if let Some(b) = &mut w.bus {
        layers(&mut v, &mut b.gkr.layers);
        v.extend(b.gather.iter_mut());
    }
    v
}

/// The roots: wiring, and the bus's when there is one.
fn roots(p: &R1csProofCircuitMergedZkStage1) -> (F128, Option<F128>) {
    let w = &p.inner.wiring;
    (w.gkr.top_lhs, w.bus.as_ref().map(|b| b.gkr.top_lhs))
}

fn flip(x: &mut F128, bit: usize) {
    if bit < 64 {
        x.lo ^= 1 << bit;
    } else {
        x.hi ^= 1 << (bit - 64);
    }
}

fn ser<T: serde::Serialize>(x: &T) -> Vec<u8> {
    bincode::serialize(x).unwrap()
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// The shapes the tests rely on: the smallest committed size for the relay
/// circuits, the wiring chain and its triple chain after the main chains, a
/// bus where expected, and the pad and product counts of the layout.
#[test]
fn shapes_and_layout() {
    for kind in KINDS {
        let a = app(kind);
        let union = a.union();
        let circuit = &a.shape.circuit;
        if kind != Kind::Bit {
            assert_eq!(a.params(&union, true).m, 22, "{kind:?}");
        }
        assert_eq!(circuit.bus().is_some(), kind == Kind::Tuple);
        assert_eq!(circuit.bit_bus().is_some(), kind == Kind::Bit);
        let tape = stage1_tape(&union, circuit);
        let layout = WiringZkLayout::of(circuit);
        assert_eq!(
            tape.chain_range(PadChain::WIRING).unwrap().len(),
            layout.pads
        );
        assert_eq!(stage1_products(circuit), 1 + layout.products.len());
        assert!(union.free_word_count() >= tape.end());
        // The mask table's wiring word is gathered; its bus word is not.
        let gathered = circuit.gathered_slots();
        assert!(gathered.contains(&a.mask.wiring_cell_slot(&a.shape)));
        assert!(!gathered.contains(&a.mask.bus_cell_slot(&a.shape)));
        println!(
            "{kind:?}: m = {}, μ = {}, wiring pads {}, products {}, tape {} words, free region {} words",
            a.params(&union, true).m,
            circuit.cells().mu(),
            layout.pads,
            stage1_products(circuit),
            tape.end(),
            union.free_word_count()
        );
    }
}

/// Honest proofs from the production entry (fresh pads, Fiat–Shamir) verify
/// on all three circuits, with the verifier's claims equal to the prover's;
/// a wrong public word is rejected.
#[test]
fn honest_proofs_verify() {
    for kind in KINDS {
        let a = app(kind);
        let wit = a.witness(0x2C_1001);
        let rows = a.mask_rows(0x2C_1002);
        let (proof, commitment, claims) = a.prove_zk_fresh(&wit, &rows, &mut fs());
        let verified = a
            .verify_zk(&commitment, &proof, &mut fs())
            .unwrap_or_else(|e| panic!("{kind:?}: honest proof rejected: {e:?}"));
        assert_eq!(verified, claims, "{kind:?}");
        assert_eq!(
            proof.inner.pcs_open.ring_switches.len(),
            2 + usize::from(kind == Kind::Bit)
        );
        assert_eq!(
            proof.triple_check.triple_openings.len(),
            stage1_products(&a.shape.circuit)
        );
        if kind != Kind::Bit {
            let union = a.union();
            let mut wrong = a.public.clone();
            wrong[0] += F128::ONE;
            assert!(
                verify_ligerito_union_circuit_zk_stage1(
                    &union,
                    &a.shape.circuit,
                    &wrong,
                    &a.linchecks(),
                    &commitment,
                    &proof,
                    &a.params(&union, true),
                    &mut fs(),
                )
                .is_err(),
                "{kind:?}: a wrong public word"
            );
        }
    }
}

/// Under fixed coins every padded wiring and bus message (layer rounds and
/// boundary values, `f_eval`, `g_eval`, every gather entry, a bit bus's leaf
/// rounds, leaf values, column rounds and slices) and every triple answer is
/// bound by the pad claim: a one-bit change makes the opening reject. A
/// changed root fails the clear root test at once. The batched constraints
/// hold for the honest free region.
#[test]
fn every_padded_wiring_message_is_bound_under_fixed_coins() {
    for kind in KINDS {
        let a = app(kind);
        let wit = a.witness(0x2C_2001);
        let rows = a.mask_rows(0x2C_2002);
        let words = a.honest_words(0x2C_2003);
        let (proof, commitment, _, record) = a.prove_zk(&wit, &rows, &words, &mut coins());
        assert!(record.pad_claim.holds(|i| words[i.0]));
        assert_eq!(record.constraints.first_violation(|i| words[i.0]), None);
        a.verify_zk(&commitment, &proof, &mut coins())
            .expect("honest proof verifies under fixed coins");
        let n = wiring_padded(&mut proof.clone()).len();
        assert_eq!(n, WiringZkLayout::of(&a.shape.circuit).pads, "{kind:?}");
        assert_eq!(record.wiring.unmasked.len(), n);
        let open = Err(FlockVerifyError::PcsOpen(PcsOpenError::VirtualOpen));
        // Every flip is an independent verification; run them on all cores.
        (0..n).into_par_iter().for_each(|k| {
            let mut p = proof.clone();
            flip(wiring_padded(&mut p)[k], (k * 37) % 128);
            assert_eq!(
                a.verify_zk(&commitment, &p, &mut coins()),
                open,
                "{kind:?}: padded wiring element {k} of {n}"
            );
        });
        let k = proof.triple_check.triple_openings.len();
        for t in 0..k {
            for side in 0..2 {
                let mut p = proof.clone();
                let o = &mut p.triple_check.triple_openings[t];
                flip(
                    if side == 0 { &mut o.0 } else { &mut o.1 },
                    (t * 13 + side) % 128,
                );
                assert_eq!(
                    a.verify_zk(&commitment, &p, &mut coins()),
                    open,
                    "{kind:?}: triple {t} answer {side}"
                );
            }
        }
        let mut p = proof.clone();
        flip(&mut p.inner.wiring.gkr.top_lhs, 3);
        assert_eq!(
            a.verify_zk(&commitment, &p, &mut coins()),
            Err(FlockVerifyError::Wiring(
                flock_core::circuit::WiringError::Gkr(ProductGkrError::ProductMismatch)
            ))
        );
        if let Some(bus) = p.inner.wiring.bus.as_mut() {
            p.inner.wiring.gkr.top_lhs = proof.inner.wiring.gkr.top_lhs;
            flip(&mut bus.gkr.top_rhs, 9);
            assert_eq!(
                a.verify_zk(&commitment, &p, &mut coins()),
                Err(FlockVerifyError::Wiring(
                    flock_core::circuit::WiringError::BusGkr(ProductGkrError::ProductMismatch)
                ))
            );
        }
        println!("{kind:?}: {n} padded wiring elements and {k} triples flipped, all rejected");
    }
}

/// With every free word zero the padded wiring and bus messages are the
/// clear prover's, byte for byte (same witness, same mask rows, same coins,
/// same committed vector), the ring switches agree (a bit bus's included),
/// and both proofs verify.
#[test]
fn zero_pads_reproduce_the_clear_messages() {
    for kind in KINDS {
        let a = app(kind);
        let wit = a.witness(0x2C_3001);
        let rows = a.mask_rows(0x2C_3002);
        let words = a.zero_words();
        let mut derived = words.clone();
        stage1_derive_triple_words(&a.union(), &a.shape.circuit, &mut derived).unwrap();
        assert_eq!(derived, words, "zero pads give zero triple words");
        let (zk, zk_c, _, record) = a.prove_zk(&wit, &rows, &words, &mut coins());
        let (clear, clear_c) = a.prove_clear(&wit, &rows, &words, &mut coins());
        a.verify_clear(&clear_c, &clear, &mut coins())
            .expect("the clear proof verifies");
        a.verify_zk(&zk_c, &zk, &mut coins())
            .expect("the zero-pad proof verifies");
        assert_eq!(zk_c.cap, clear_c.cap);
        assert_eq!(
            ser(&zk.inner.wiring),
            ser(&clear.wiring),
            "{kind:?}: padded wiring = clear wiring"
        );
        assert_eq!(
            zk.inner.pcs_open.ring_switches,
            clear.pcs_open.ring_switches
        );
        let mut z = zk.clone();
        let sent: Vec<F128> = wiring_padded(&mut z).into_iter().map(|x| *x).collect();
        assert_eq!(sent, record.wiring.unmasked);
    }
}

/// Pad independence: one witness and mask rows, the same coins, two free
/// regions. The unpadded wiring messages, the roots and the claims agree;
/// every padded wiring element and every triple answer differs; both verify.
#[test]
fn wiring_messages_do_not_depend_on_the_pads() {
    for kind in KINDS {
        let a = app(kind);
        let wit = a.witness(0x2C_4001);
        let rows = a.mask_rows(0x2C_4002);
        let (mut p1, c1, cl1, r1) = a.prove_zk(&wit, &rows, &a.honest_words(1), &mut coins());
        let (mut p2, c2, cl2, r2) = a.prove_zk(&wit, &rows, &a.honest_words(2), &mut coins());
        assert_eq!(r1.wiring.unmasked, r2.wiring.unmasked);
        assert_eq!(r1.zerocheck_unmasked, r2.zerocheck_unmasked);
        assert_eq!(cl1, cl2);
        assert_eq!((r1.eps, r1.chi), (r2.eps, r2.chi));
        assert_eq!(roots(&p1), roots(&p2));
        let (e1, e2) = (wiring_padded(&mut p1), wiring_padded(&mut p2));
        assert!(e1.iter().zip(&e2).all(|(x, y)| **x != **y), "{kind:?}");
        for (t1, t2) in p1
            .triple_check
            .triple_openings
            .iter()
            .zip(&p2.triple_check.triple_openings)
        {
            assert!(t1.0 != t2.0 && t1.1 != t2.1);
        }
        a.verify_zk(&c1, &p1, &mut coins()).unwrap();
        a.verify_zk(&c2, &p2, &mut coins()).unwrap();
    }
}

/// The second witness's free region coupled to the first's: on every pad of
/// the main and wiring chains `h2 = h1 + m1 + m2`, and on each triple
/// `u2 = u1 + ε·(a1 + a2)`, `v2 = v1 + ε·(b1 + b2)` with `a`, `b` the
/// triple's factors (unpadded messages); the derived triple words follow.
fn couple(
    h1: &[F128],
    r1: &ZkStage1Record,
    r2: &ZkStage1Record,
    union: &UnionInstance<'_>,
    a: &App,
) -> Vec<F128> {
    let main = |r: &ZkStage1Record| -> Vec<F128> {
        let zc = &r.zerocheck_unmasked;
        let mut v = Vec::new();
        v.extend(&zc.round1_ab);
        v.extend(&zc.round1_c);
        for &(x, y) in &zc.multilinear_rounds {
            v.push(x);
            v.push(y);
        }
        v.extend([zc.final_a_eval, zc.final_b_eval, zc.final_c_eval]);
        v.extend(&r.lincheck_unmasked);
        v
    };
    let mut h2 = h1.to_vec();
    let mut diff = HashMap::new();
    for (chain, m1, m2) in [
        (PadChain::MAIN, main(r1), main(r2)),
        (
            PadChain::WIRING,
            r1.wiring.unmasked.clone(),
            r2.wiring.unmasked.clone(),
        ),
    ] {
        let range = r1.tape.chain_range(chain).unwrap();
        assert_eq!(range.len(), m1.len());
        for (i, off) in range.enumerate() {
            h2[off] = h1[off] + m1[i] + m2[i];
            diff.insert(off, m1[i] + m2[i]);
        }
    }
    for slot in &r1.triples {
        h2[slot.u.0] = h1[slot.u.0] + r1.eps * diff[&slot.h_a.0];
        h2[slot.v.0] = h1[slot.v.0] + r1.eps * diff[&slot.h_b.0];
    }
    stage1_derive_triple_words(union, &a.shape.circuit, &mut h2).unwrap();
    h2
}

/// Coupling: two witnesses of the same public statement, the same coins.
/// Row 0's bus blinding word and wiring blinding word of the second witness
/// are solved so that both roots equal the first witness's (each root is
/// affine in its blinding word, so two evaluations give the line); then the
/// free region is coupled. The wiring proof (roots, layers, evaluations,
/// gathers, bus) and the Boolean pair's and triple check's messages are
/// bit-identical, and both proofs verify.
#[test]
fn coupled_witnesses_give_identical_wiring_and_bus_messages() {
    for kind in [Kind::Tuple, Kind::Bit] {
        let a = app(kind);
        let union = a.union();
        let (w1, w2) = (a.witness(0x2C_5001), a.witness(0x2C_5002));
        let rows1 = a.mask_rows(0x2C_5003);
        let h1 = a.honest_words(0x2C_5004);
        let (p1, c1, _, r1) = a.prove_zk(&w1, &rows1, &h1, &mut coins());
        let (wiring1, bus1) = roots(&p1);
        let bus1 = bus1.expect("a bus");

        let mut rows2 = a.mask_rows(0x2C_5005);
        let any = a.honest_words(0x2C_5006);
        let root_at = |rows: &[MaskRow]| roots(&a.prove_zk(&w2, rows, &any, &mut coins()).0);
        assert_ne!(root_at(&rows2), (wiring1, Some(bus1)));
        // The bus root, affine in row 0's bus word (which the wiring does
        // not read: pruning drops it).
        rows2[0].set_bus(F128::ZERO);
        let c = root_at(&rows2).1.unwrap();
        rows2[0].set_bus(F128::ONE);
        let k = root_at(&rows2).1.unwrap() + c;
        rows2[0].set_bus((bus1 + c) * k.inv());
        // Then the wiring root, affine in row 0's wiring word.
        rows2[0].set_wiring(F128::ZERO);
        let c = root_at(&rows2).0;
        rows2[0].set_wiring(F128::ONE);
        let k = root_at(&rows2).0 + c;
        rows2[0].set_wiring((wiring1 + c) * k.inv());

        let (_, _, _, r2) = a.prove_zk(&w2, &rows2, &any, &mut coins());
        assert_eq!(r1.eps, r2.eps, "fixed coins give one ε");
        assert_ne!(
            r1.wiring.unmasked, r2.wiring.unmasked,
            "different witnesses"
        );
        let h2 = couple(&h1, &r1, &r2, &union, &a);
        let (p2, c2, _, _) = a.prove_zk(&w2, &rows2, &h2, &mut coins());
        assert_eq!(roots(&p2), (wiring1, Some(bus1)), "{kind:?}: coupled roots");
        assert_eq!(
            ser(&p1.inner.wiring),
            ser(&p2.inner.wiring),
            "{kind:?}: the whole wiring proof"
        );
        let (b1, b2) = (
            p1.inner.boolean.as_ref().unwrap(),
            p2.inner.boolean.as_ref().unwrap(),
        );
        assert_eq!(ser(&b1.zerocheck), ser(&b2.zerocheck));
        assert_eq!(ser(&b1.lincheck), ser(&b2.lincheck));
        assert_eq!(ser(&p1.triple_check), ser(&p2.triple_check));
        a.verify_zk(&c1, &p1, &mut coins()).unwrap();
        a.verify_zk(&c2, &p2, &mut coins()).unwrap();
    }
}

/// The bit bus's claim is a third ring-switched claim whose `s_hat_v` the
/// opening sends in the clear, at the word point `(r_row, r_col, 0…)` with
/// every coordinate random. The mask table's bit-mask words (13 columns of
/// 512 rows with a bit bus) make all
/// three vectors jointly uniform iff their bit-mask matrix at the three
/// points has rank 384 = 3·128: over random claim points distributed as in
/// a proof (the C point with its seven fixed coordinates), it always does.
/// Without the bus point the two-claim test is the existing one (rank 256).
#[test]
fn bit_masks_cover_the_bit_bus_claim() {
    let a = app(Kind::Bit);
    let union = a.union();
    let words = bit_mask_words(&a.mask, &a.shape, &union);
    assert_eq!(words.len(), 13 * MaskGate::BIT_BUS_ROWS);
    let draws: usize = std::env::var("ZK_S2_1_RANK_DRAWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2000);
    let mut rng = Rng::new(0x2C_6001);
    let (nu, m_bool) = (union.n_log(), union.m_bool());
    let kappa = m_bool - 7 - nu;
    let frozen = union.m_total() - m_bool;
    let mut below = 0;
    for _ in 0..draws {
        let mlv = rng.f128_vec(m_bool - K_SKIP);
        let x_ab = union.x_ab_from_multilinear_values(SkipPoint::Phi8(rng.f128()), &mlv);
        let r_inner_rest = rng.f128_vec(1 + union.boolean_col_log());
        let ab = union.ab_claim_point(SkipPoint::Phi8(rng.f128()), &r_inner_rest, &x_ab.x_outer);
        let r_rest = zerocheck_r_rest(&rng.f128_vec(zerocheck_r_outer_len(m_bool)));
        let c = union.c_claim_point(SkipPoint::Phi8(rng.f128()), &r_rest);
        let mut x_outer = rng.f128_vec(nu + kappa);
        x_outer.resize(nu + kappa + frozen, F128::ZERO);
        let bus = QuirkyPoint {
            z_skip: SkipPoint::Phi8(rng.f128()),
            x_inner_rest: vec![rng.f128()],
            x_outer,
        };
        let rank = bit_mask_rank_of_claims(&[&ab, &c, &bus], &words);
        if rank < full_rank_for(3) {
            below += 1;
        }
    }
    println!("bit masks at AB, C and bit-bus points: {below} of {draws} draws below rank 384");
    assert_eq!(below, 0);
}

/// Prove time, verify time and proof size of the three circuits: the clear
/// proof on the registry with the free region, and the stage-one proof with
/// every grand-product message padded. Interleaved repetitions after one
/// warm-up, medians. Small-instance laptop numbers.
#[test]
#[ignore]
fn zk_s2_1_measure() {
    let reps: usize = std::env::var("ZK_S2_1_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);
    for kind in KINDS {
        let a = app(kind);
        let union = a.union();
        let wit = a.witness(0x2C_F001);
        let rows = a.mask_rows(0x2C_F002);
        let words = a.honest_words(0x2C_F003);
        let (mut tp, mut tv) = ([vec![], vec![]], [vec![], vec![]]);
        let mut sizes = [Vec::new(), Vec::new()];
        for rep in 0..reps + 1 {
            let t0 = Instant::now();
            let (p, c) = a.prove_clear(&wit, &rows, &words, &mut fs());
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            let t0 = Instant::now();
            a.verify_clear(&c, &p, &mut fs()).unwrap();
            if rep > 0 {
                tp[0].push(dt);
                tv[0].push(t0.elapsed().as_secs_f64() * 1e3);
            }
            sizes[0] = vec![
                ("wiring", serialized_size(&p.wiring).unwrap()),
                ("total", serialized_size(&(&c, &p)).unwrap()),
            ];

            let t0 = Instant::now();
            let (p, c, _) = a.prove_zk_fresh(&wit, &rows, &mut fs());
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            let t0 = Instant::now();
            a.verify_zk(&c, &p, &mut fs()).unwrap();
            if rep > 0 {
                tp[1].push(dt);
                tv[1].push(t0.elapsed().as_secs_f64() * 1e3);
            }
            sizes[1] = vec![
                ("wiring", serialized_size(&p.inner.wiring).unwrap()),
                ("triple check", serialized_size(&p.triple_check).unwrap()),
                ("total", serialized_size(&(&c, &p)).unwrap()),
            ];
        }
        // The wiring argument alone on the same buffer: clear prove and
        // verify, against the padded prove plus the prover's own affine
        // replay, and the verifier's affine replay.
        let packed = a.packed(&wit, &rows);
        let circuit = &a.shape.circuit;
        let params = a.params(&union, true);
        let grinding = params.product_gkr_grinding();
        let tape = stage1_tape(&union, circuit);
        let (mut wp, mut wv) = ([vec![], vec![]], [vec![], vec![]]);
        for rep in 0..reps + 1 {
            let t0 = Instant::now();
            let (proof, _, _) =
                prove_wiring_claims_with_grinding(circuit, &packed, &a.public, grinding, &mut fs());
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            let t0 = Instant::now();
            verify_wiring_claims_with_grinding(circuit, &a.public, &proof, grinding, &mut fs())
                .unwrap();
            if rep > 0 {
                wp[0].push(dt);
                wv[0].push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let t0 = Instant::now();
            let mut stream = tape.stream(PadChain::WIRING, &words).unwrap();
            let (proof, _, _, _) = prove_wiring_claims_zk(
                circuit,
                &packed,
                &a.public,
                grinding,
                &mut stream,
                &mut fs(),
            )
            .unwrap();
            replay_wiring_padded(circuit, &a.public, &proof, &params, &tape, &mut fs()).unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            let t0 = Instant::now();
            let replay =
                replay_wiring_padded(circuit, &a.public, &proof, &params, &tape, &mut fs())
                    .unwrap();
            if rep > 0 {
                wp[1].push(dt);
                wv[1].push(t0.elapsed().as_secs_f64() * 1e3);
            }
            assert_eq!(replay.constraints.first_violation(|i| words[i.0]), None);
        }
        let med = |v: &mut Vec<f64>| {
            v.sort_by(|x, y| x.partial_cmp(y).unwrap());
            v[v.len() / 2]
        };
        println!(
            "zk-s2-1 measure {kind:?}: m = {}, μ = {}, {} products, {} wiring pads, {reps} reps",
            a.params(&union, true).m,
            a.shape.circuit.cells().mu(),
            stage1_products(&a.shape.circuit),
            WiringZkLayout::of(&a.shape.circuit).pads
        );
        for (i, name) in ["clear+free", "stage-one"].iter().enumerate() {
            println!(
                "  {name:10} prove {:7.1} ms  verify {:6.1} ms  sizes {:?}",
                med(&mut tp[i]),
                med(&mut tv[i]),
                sizes[i]
            );
        }
        println!(
            "  wiring alone: clear prove {:6.2} ms verify {:6.2} ms | padded prove+replay {:6.2} ms verify {:6.2} ms",
            med(&mut wp[0]),
            med(&mut wv[0]),
            med(&mut wp[1]),
            med(&mut wv[1]),
        );
    }
}
