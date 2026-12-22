//! The zero-knowledge union circuit proof end to end: `prove_zk` /
//! `verify_zk` with the mask table, the padded PIOP layer, the close over
//! the ring-switching vectors, the triple check and the zero-knowledge
//! opening with the masked level-0 Ligerito opening.
//!
//! Three circuits, each with the mask table:
//!
//! - **relay**: a wired chain of relay rows (`out = in`) from a private
//!   input, a second chain from a fixed public word, and a tuple bus that
//!   sends every `in` and receives every `out`;
//! - **wide relay**: the same with relay rows wider than the mask table
//!   (so the mask table is not the registry's first table and its cell-slots
//!   are not its io-schema indices), public columns opened and live slots
//!   packed;
//! - **bit**: two Boolean gadgets exchanging selector-gated bit-field
//!   tuples over a bit bus.
//!
//! Checked: honest proofs verify and survive serialization; the leak audit
//! classifies every field and every wire byte of the bundle, and the
//! coupling of two witnesses makes every non-hash field and byte identical;
//! one flipped bit anywhere in the wire bytes is rejected (by the decoder or
//! by the verifier, counted apart), empty and optional fields included; no
//! proof-of-work nonce can be swapped for another valid one; an unbalanced
//! bus is rejected by the verifier; a wrong witness cannot be proved;
//! unsupported statements and malformed mask tables are refused; a zero
//! grand product restarts the proof; the unpadded messages do not depend on
//! the free region; the private record is wiped.
//!
//! Run with `cargo test --release -p flock-prover --test it zk_e2e::`.

use std::{
    collections::{BTreeMap, BTreeSet},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::OnceLock,
};

use flock_core::{
    challenger::{Challenger, FsChallenger, RandomChallenger},
    circuit::{
        bitbus::BitTerm,
        boolean::{BooleanGate, CircuitBuilder, ColumnRole, ColumnSchema, ColumnVisitor, Var},
        builder::{CircuitShape, CircuitWitness, GateType, ShapeBuilder, SlotId, SlotWitness},
        bus::{BusDirection, BusTerm},
    },
    field::F128,
    lincheck::LincheckCircuit,
    pcs::{PcsParams, ligerito::LigeritoProfile},
    r1cs::{BlockR1cs, SparseBinaryMatrix, WitnessLayout},
    schedule::{FreeRegion, IoWord, TableType},
    test_rng::Rng,
    union::UnionInstance,
    verifier::FlockVerifyError,
    zerocheck::K_SKIP,
    zk::{ZkRandomness, ZkStream},
};
use flock_prover::{
    proof_io::ZkCircuitProofBundle,
    prover::{UnionSlotProverInput, ZkAttemptOptions},
    zk::{
        MaskGate, MaskTable, RestartCause, ZkCircuitError, ZkProveError, ZkProveOptions, ZkProved,
        ZkVerifyError, bit_mask_words, check_zk_circuit, forget_accepted_zk_circuits, prove_zk,
        testing::{
            Category, SpanKind, WireSpan, audited, bundle_from_tree, bundle_tree, couple,
            differences, empty_sequences, leaf_pointers, paths, wire_audited, wire_differences,
            wire_spans,
        },
        verify_zk, zk_free_region, zk_pcs_params,
    },
};
use rayon::prelude::*;
use serde_json::Value;

const DOMAIN: &[u8] = b"flock-zk-e2e-test-v0";
const COINS: u64 = 0x5EED_E2E0;

fn fs() -> FsChallenger {
    FsChallenger::new(DOMAIN)
}

fn coins() -> RandomChallenger {
    RandomChallenger::new(COINS)
}

fn seed(byte: u8) -> [u8; 32] {
    core::array::from_fn(|i| byte ^ (i as u8).wrapping_mul(29))
}

// ---------------------------------------------------------------------------
// The relay gate: `out = in · pin`, word 0 `in`, word 1 `out`, bit 256 pin.
// ---------------------------------------------------------------------------

struct RelayGate {
    nu: usize,
    k_log: usize,
    /// Io words: `[in, out]`, or `[in]` alone (a sink).
    io: usize,
}

impl RelayGate {
    const K_LOG: usize = 9;
    /// The wide relay's rows: wider than the mask table's (`k_log = 11`).
    const WIDE_K_LOG: usize = 12;
    const IN: usize = 0;
    const OUT: usize = 128;
    const PIN: usize = 256;
    const USEFUL_BITS: usize = 257;
    const IN_IO: usize = 0;
    const OUT_IO: usize = 1;

    fn r1cs(nu: usize, k_log: usize) -> BlockR1cs {
        let k = 1usize << k_log;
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
            m: nu + k_log,
            k_log,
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

    /// `(z, a, b, stripe)` of the slot, BatchMajor, dummy rows zero; `outs`
    /// overrides the `out` word of a row (an invalid witness on purpose).
    fn witness(
        rows: &[F128],
        outs: &[(usize, F128)],
        nu: usize,
        k_log: usize,
    ) -> (Vec<F128>, Vec<F128>, Vec<F128>, Vec<u8>) {
        let words = 1usize << (k_log - 7);
        let len = words << nu;
        let (mut z, mut a, mut b) = (
            vec![F128::ZERO; len],
            vec![F128::ZERO; len],
            vec![F128::ZERO; len],
        );
        let ones = F128::new(u64::MAX, u64::MAX);
        let out_of = |j: usize, x: F128| outs.iter().find(|(r, _)| *r == j).map_or(x, |(_, v)| *v);
        for (j, &x) in rows.iter().enumerate() {
            let at = |w: usize| (w << nu) + j;
            z[at(0)] = x;
            z[at(1)] = out_of(j, x);
            z[at(2)] = F128::ONE;
            a[at(0)] = x;
            a[at(1)] = x;
            a[at(2)] = F128::ONE;
            b[at(0)] = ones;
            b[at(1)] = ones;
            b[at(2)] = F128::ONE;
        }
        let k = 1usize << k_log;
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
        let io = [IoWord::input(0), IoWord::output(1)];
        TableType::from_block_r1cs(&Self::r1cs(self.nu, self.k_log))
            .with_io_schema(io[..self.io].to_vec())
    }

    fn eval(&self, inputs: &[F128], _hint: &(), outputs: &mut Vec<F128>) -> F128 {
        if self.io == 2 {
            outputs.push(inputs[0]);
        }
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
const SEND: [(Option<usize>, usize, usize); 2] = [(None, 2, 40), (Some(127), 105, 72)];
const RECV: [(usize, usize, usize); 2] = [(0, 1, 21), (64, 65, 85)];
const BIT_WIDTH: usize = 2;

const RELAY_NU: usize = 10;
const N_RELAY: usize = 40;
const N_PUBLIC_RELAY: usize = 3;
const PUBLIC_WORD: F128 = F128::new(0xC0FF_EE00_1234, 7);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Relay,
    Bit,
    WideRelay,
}

const KINDS: [Kind; 3] = [Kind::Relay, Kind::Bit, Kind::WideRelay];

impl Kind {
    fn relay_k_log(self) -> usize {
        match self {
            Kind::WideRelay => RelayGate::WIDE_K_LOG,
            _ => RelayGate::K_LOG,
        }
    }
}

/// One witness: the private relay input, or the bit gadgets' input words.
#[derive(Clone, Debug)]
enum Wit {
    Relay(F128),
    Bit(Vec<u128>, Vec<u128>),
}

/// How the mask table is attached: the honest way ([`full`]), or with parts
/// left out or malformed (the refusal tests). Called on the builder after
/// the application's slots and ports, once per build.
type Attach<'a> = dyn Fn(&mut ShapeBuilder, &Ctx) -> Option<MaskTable> + 'a;

/// What an attach step knows about the application it attaches to.
struct Ctx {
    kind: Kind,
    nu: usize,
    /// The relay slot (relay kinds).
    relay: Option<SlotId>,
}

/// The honest mask table: the table, then the blinding ports of the bus.
fn full(b: &mut ShapeBuilder, c: &Ctx) -> Option<MaskTable> {
    let mut mask = MaskTable::add(b, c.nu, MaskGate::DEFAULT_ROWS);
    match c.kind {
        Kind::Bit => mask.add_bit_bus_blinding(b, BIT_WIDTH),
        Kind::Relay | Kind::WideRelay => mask.add_bus_blinding(b, 1),
    }
    Some(mask)
}

struct App {
    kind: Kind,
    shape: CircuitShape,
    mask: Option<MaskTable>,
    relay: Option<(SlotId, BlockR1cs, usize)>,
    gadgets: Option<[(SlotId, BooleanGate); 2]>,
    nu: usize,
    public: Vec<F128>,
}

fn build(kind: Kind, free: FreeRegion, attach: &Attach<'_>) -> App {
    match kind {
        Kind::Relay | Kind::WideRelay => {
            let nu = RELAY_NU;
            let k_log = kind.relay_k_log();
            let mut b = ShapeBuilder::new(nu);
            b.free_region(free);
            let relay = b.slot(RelayGate { nu, k_log, io: 2 });
            let mut w = b.input();
            for _ in 0..N_RELAY {
                w = b.gate(relay, &[w])[0];
            }
            let mut v = b.fixed_public_input(PUBLIC_WORD);
            for _ in 0..N_PUBLIC_RELAY {
                v = b.gate(relay, &[v])[0];
            }
            b.bus_port(
                relay,
                BusDirection::Send,
                vec![BusTerm::word(RelayGate::IN_IO)],
            );
            b.bus_port(
                relay,
                BusDirection::Recv,
                vec![BusTerm::word(RelayGate::OUT_IO)],
            );
            let ctx = Ctx {
                kind,
                nu,
                relay: Some(relay),
            };
            let mask = attach(&mut b, &ctx);
            b.prune_unwired();
            if kind == Kind::WideRelay {
                b.open_public_columns();
                b.pack_live_slots();
            }
            App {
                kind,
                shape: b.finish().expect("a valid circuit"),
                mask,
                relay: Some((relay, RelayGate::r1cs(nu, k_log), k_log)),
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
            let ctx = Ctx {
                kind,
                nu,
                relay: None,
            };
            let mask = attach(&mut sb, &ctx);
            let shape = sb.finish().expect("a well-formed circuit");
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

/// The statement with the free region of its pad tape.
fn app_with(kind: Kind, attach: &Attach<'_>) -> App {
    let plain = build(kind, FreeRegion::NONE, attach);
    let free = zk_free_region(&plain.shape);
    build(kind, free, attach)
}

fn app(kind: Kind) -> App {
    app_with(kind, &full)
}

/// An accepted statement is remembered, and only that statement: after the
/// honest circuit has been checked (twice), the same circuit under other
/// parameters and the same circuit without its free region are still
/// checked in full and refused. (The malformed tables of
/// `malformed_mask_tables_are_refused` are each built beside an accepted
/// honest circuit of the same kind.)
#[test]
fn a_remembered_circuit_check_covers_only_its_statement() {
    let honest = app(Kind::Relay);
    let params = honest.params();
    for _ in 0..2 {
        check_zk_circuit(&honest.shape, honest.mask(), &params).expect("the honest circuit");
    }
    // Other parameters.
    let mut clear = params.clone();
    clear.zk = false;
    assert!(check_zk_circuit(&honest.shape, honest.mask(), &clear).is_err());
    let mut fast = params.clone();
    fast.profile = LigeritoProfile::Fast;
    assert!(check_zk_circuit(&honest.shape, honest.mask(), &fast).is_err());
    // The same shape without its free region is another statement.
    let mut bare = app(Kind::Relay);
    bare.shape.set_free_region(FreeRegion::NONE);
    assert!(check_zk_circuit(&bare.shape, bare.mask(), &params).is_err());
    // The honest statement is still accepted.
    check_zk_circuit(&honest.shape, honest.mask(), &params).expect("still accepted");
}

/// Setting the free region on the shape built without one gives the shape
/// that is built with it: same registry layout and digest, same circuit
/// digest, same cell addresses. A circuit can therefore size its free region
/// from one build.
#[test]
fn the_free_region_set_afterwards_is_the_free_region_built_in() {
    for kind in [Kind::Relay, Kind::Bit, Kind::WideRelay] {
        let mut plain = build(kind, FreeRegion::NONE, &full);
        let free = zk_free_region(&plain.shape);
        assert!(!free.is_empty());
        let built = build(kind, free, &full);
        let digest_without = plain.shape.circuit.digest();
        plain.shape.set_free_region(free);
        let (a, b) = (&plain.shape, &built.shape);
        assert_ne!(a.circuit.digest(), digest_without, "the region is bound");
        assert_eq!(a.registry.digest(), b.registry.digest());
        assert_eq!(a.circuit.digest(), b.circuit.digest());
        assert_eq!(a.circuit.registry().digest(), b.registry.digest());
        for (x, y) in [
            (&a.registry, &b.registry),
            (a.circuit.registry(), &b.registry),
        ] {
            assert_eq!(x.free_region(), y.free_region());
            assert_eq!(
                (x.m_total(), x.m_bool(), x.m_free(), x.free_base()),
                (y.m_total(), y.m_bool(), y.m_free(), y.free_base())
            );
            for (s, t) in x.slots().iter().zip(y.slots()) {
                assert_eq!(
                    (s.m_slot, s.offset, s.prefix, s.prefix_bits),
                    (t.m_slot, t.offset, t.prefix, t.prefix_bits)
                );
            }
        }
        assert_eq!(a.counts, b.counts);
        let (ua, ub) = (
            UnionInstance::new(&a.registry, a.counts.clone()),
            UnionInstance::new(&b.registry, b.counts.clone()),
        );
        assert!(a.circuit.check_instance(&ua) && a.circuit.check_instance(&ub));
        assert!(b.circuit.check_instance(&ua));
        // Every gathered cell-slot has the same claim point in both.
        let (ca, cb) = (a.circuit.cells(), b.circuit.cells());
        assert_eq!(
            (ca.mu(), ca.num_gate_slots()),
            (cb.mu(), cb.num_gate_slots())
        );
        let row: Vec<F128> = (0..ca.nu()).map(|i| F128::new(3 + i as u64, 7)).collect();
        for iota in 0..ca.num_gate_slots() {
            assert_eq!(ca.gate_word_addr(iota, 1), cb.gate_word_addr(iota, 1));
            assert_eq!(
                ca.gate_claim_point(iota, &row),
                cb.gate_claim_point(iota, &row)
            );
        }
        // Setting the same region again changes nothing; removing it gives
        // back the first shape.
        plain.shape.set_free_region(free);
        assert_eq!(plain.shape.circuit.digest(), built.shape.circuit.digest());
        plain.shape.set_free_region(FreeRegion::NONE);
        assert_eq!(plain.shape.circuit.digest(), digest_without);
    }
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

/// A witness, evaluated.
struct Run {
    witness: CircuitWitness,
    /// Relay rows whose `out` word is overridden (an invalid witness).
    bad_outs: Vec<(usize, F128)>,
}

impl App {
    fn union(&self) -> UnionInstance<'_> {
        UnionInstance::new(&self.shape.registry, self.shape.counts.clone())
    }

    fn mask(&self) -> &MaskTable {
        self.mask.as_ref().expect("the app has a mask table")
    }

    fn params(&self) -> PcsParams {
        zk_pcs_params(&self.union()).expect("a SecureZk configuration")
    }

    fn witness(&self, seed: u64) -> Wit {
        let mut rng = Rng::new(seed);
        match self.kind {
            Kind::Bit => {
                let (a, b) = bit_inputs(&mut rng);
                Wit::Bit(a, b)
            }
            Kind::Relay | Kind::WideRelay => Wit::Relay(rng.f128()),
        }
    }

    fn run(&self, wit: &Wit) -> Run {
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
        Run {
            witness,
            bad_outs: Vec::new(),
        }
    }

    fn linchecks(&self) -> Vec<&dyn LincheckCircuit> {
        let n = self.shape.registry.num_types();
        let mut v: Vec<Option<&dyn LincheckCircuit>> = vec![None; n];
        if let Some(mask) = &self.mask {
            v[self.shape.registry_slot(mask.slot())] = Some(mask.lincheck_circuit());
        }
        if let Some((s, r1cs, _)) = &self.relay {
            v[self.shape.registry_slot(*s)] = Some(r1cs.csc_lincheck_circuit());
        }
        for (s, gate) in self.gadgets.iter().flatten() {
            v[self.shape.registry_slot(*s)] = Some(gate.r1cs().csc_lincheck_circuit());
        }
        v.into_iter().map(Option::unwrap).collect()
    }

    /// The application's slot inputs, `None` at the mask table's slot.
    fn slots<'a>(&'a self, run: &'a Run) -> Vec<Option<UnionSlotProverInput<'a>>> {
        let n = self.shape.registry.num_types();
        let mut slots: Vec<Option<UnionSlotProverInput<'_>>> = (0..n).map(|_| None).collect();
        if let Some((s, r1cs, k_log)) = &self.relay {
            let rows = run.witness.rows::<RelayGate>(*s).to_vec();
            slots[self.shape.registry_slot(*s)] = Some(UnionSlotProverInput::new(
                RelayGate::witness(&rows, &run.bad_outs, self.nu, *k_log),
                r1cs.csc_lincheck_circuit(),
            ));
        }
        for (id, gate) in self.gadgets.iter().flatten() {
            let rows = run.witness.rows::<BooleanGate>(*id);
            slots[self.shape.registry_slot(*id)] = Some(UnionSlotProverInput::in_place_replayable(
                move |dst| gate.pack_into(rows, dst),
                gate.r1cs().csc_lincheck_circuit(),
            ));
        }
        slots
    }

    fn prove<Ch: Challenger + Clone>(
        &self,
        run: &Run,
        mut source: impl FnMut() -> ZkRandomness,
        attempt: ZkAttemptOptions,
        ch: &mut Ch,
    ) -> Result<ZkProved, ZkProveError> {
        prove_zk(
            &self.shape,
            self.mask(),
            &self.public,
            &self.params(),
            || self.slots(run),
            &mut source,
            ZkProveOptions {
                attempt,
                ..ZkProveOptions::default()
            },
            ch,
        )
    }

    fn verify<Ch: Challenger>(
        &self,
        bundle: &ZkCircuitProofBundle,
        ch: &mut Ch,
    ) -> Result<(), ZkVerifyError> {
        verify_zk(
            &self.shape,
            self.mask(),
            &self.linchecks(),
            &self.public,
            bundle,
            &self.params(),
            ch,
        )
        .map(|_| ())
    }
}

fn traced() -> ZkAttemptOptions {
    ZkAttemptOptions {
        trace: true,
        ..ZkAttemptOptions::default()
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// Honest proofs (fresh randomness, Fiat–Shamir) verify, and survive the
/// bundle's byte encoding, which carries the mode.
#[test]
fn honest_proofs_verify_and_round_trip() {
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0xE2E_0001));
        let proved = a
            .prove(
                &run,
                ZkRandomness::fresh,
                ZkAttemptOptions::default(),
                &mut fs(),
            )
            .expect("an honest proof");
        assert_eq!(proved.attempts, 1);
        a.verify(&proved.bundle, &mut fs()).expect("accepted");
        let bytes = proved.bundle.to_bytes();
        let back = ZkCircuitProofBundle::from_bytes(&bytes).expect("decodes");
        assert!(back.commitment.params.zk, "the mode survives the encoding");
        assert_eq!(back.to_bytes(), bytes);
        a.verify(&back, &mut fs())
            .expect("the decoded proof verifies");
        let sites = flock_core::verifier::zk::zk_challenge_site_count(
            &a.union(),
            &a.shape.circuit,
            &a.params(),
        )
        .expect("challenge site count");
        assert!(sites <= flock_core::zk::ZK_MAX_CHALLENGE_SITES);
        eprintln!(
            "{kind:?}: m = {}, sites = {sites}, {} bytes, paths:",
            a.params().m,
            bytes.len()
        );
        for p in paths(&proved.bundle) {
            eprintln!("  {p}");
        }
    }
}

/// A randomness source that serves one instance (one attempt).
fn once(rand: ZkRandomness) -> impl FnMut() -> ZkRandomness {
    let mut r = Some(rand);
    move || r.take().expect("a single attempt")
}

/// The leak audit and the end-to-end coupling, on both circuits.
///
/// Every leaf of the bundle is classified (the test fails on a field the
/// table does not name). Two witnesses of the same statement under the same
/// coins: with independent randomness every public field is bit-identical;
/// with proof 2's randomness coupled to proof 1's (the simulator's map,
/// [`couple`]) every public and every masked field is bit-identical, and only
/// hashes over salted level-0 leaves differ. All proofs verify.
#[test]
fn leak_audit_and_coupled_witnesses() {
    for kind in KINDS {
        let a = app(kind);
        let (run1, run2) = (a.run(&a.witness(0xA0D1)), a.run(&a.witness(0xA0D2)));
        let s1 = seed(0x11);
        let p1 = a
            .prove(
                &run1,
                once(ZkRandomness::from_seed(s1)),
                traced(),
                &mut coins(),
            )
            .expect("proof 1");
        let p2 = a
            .prove(
                &run2,
                once(ZkRandomness::from_seed(seed(0x22))),
                traced(),
                &mut coins(),
            )
            .expect("proof 2");
        let (l1, l2) = (audited(&p1.bundle), audited(&p2.bundle));
        let d = differences(&l1, &l2);
        assert!(
            !d.contains_key(&Category::Public),
            "{kind:?}: public fields differ: {:#?}",
            d[&Category::Public]
        );
        assert!(
            d.contains_key(&Category::Masked),
            "different witnesses, randomness"
        );
        // The same on the wire bytes: every byte decoded into its field and
        // classified, the shape bytes (header, lengths, tags) public.
        let (w1, w2) = (wire_audited(&p1.bundle), wire_audited(&p2.bundle));
        let wd = wire_differences(&w1, &w2);
        assert!(
            !wd.contains_key(&Category::Public),
            "{kind:?}: public wire bytes differ: {:#?}",
            wd[&Category::Public]
        );

        let coupled = couple(
            &a.shape,
            a.mask(),
            &a.params(),
            s1,
            p1.record.as_ref().expect("traced"),
            |rand| {
                a.prove(&run2, once(rand), traced(), &mut coins())
                    .expect("a probe of proof 2")
                    .record
                    .expect("traced")
            },
        );
        // Both wiring and bus root pairs (and their nonzero witnesses) must
        // couple purely through independent free-region pads, with identical
        // `WIRING_WORD` and `BUS_WORD` across witnesses in `MaskTableRows`
        // (detecting any single-word root correlation).
        let stride = MaskGate::WORDS - 1;
        let base_rows = ZkRandomness::from_seed(s1)
            .words(ZkStream::MaskTableRows, 0, a.mask().rows() * stride)
            .to_vec();
        let coupled_rows = coupled
            .instance()
            .words(ZkStream::MaskTableRows, 0, a.mask().rows() * stride)
            .to_vec();
        for row in 0..a.mask().rows() {
            assert_eq!(base_rows[stride * row], coupled_rows[stride * row]);
            assert_eq!(base_rows[stride * row + 1], coupled_rows[stride * row + 1]);
        }
        let p3 = a
            .prove(&run2, || coupled.instance(), traced(), &mut coins())
            .expect("the coupled proof");
        let l3 = audited(&p3.bundle);
        let d = differences(&l1, &l3);
        assert!(
            !d.contains_key(&Category::Public) && !d.contains_key(&Category::Masked),
            "{kind:?}: coupled proofs differ outside salted hashes: {d:#?}"
        );
        let w3 = wire_audited(&p3.bundle);
        let wd = wire_differences(&w1, &w3);
        assert!(
            !wd.contains_key(&Category::Public) && !wd.contains_key(&Category::Masked),
            "{kind:?}: coupled wire bytes differ outside salted hashes: {wd:#?}"
        );
        assert!(
            wd.get(&Category::SaltedHash)
                .is_some_and(|h| h.contains_key("commitment.cap[][]")),
            "{kind:?}: the caps' bytes differ"
        );
        let mut bytes_of: BTreeMap<Category, usize> = BTreeMap::new();
        let mut differ: usize = 0;
        for (sp, c) in &w1.1 {
            *bytes_of.entry(*c).or_default() += sp.len;
            let r = sp.start..sp.start + sp.len;
            differ += usize::from(w1.0[r.clone()] != w3.0[r]) * sp.len;
        }
        eprintln!(
            "{kind:?}: {} wire bytes, by category {bytes_of:?}; {differ} bytes in differing \
             spans of the coupled pair, all salted hashes",
            w1.0.len()
        );
        assert!(
            d.get(&Category::SaltedHash)
                .is_some_and(|h| h.contains_key("commitment.cap[][]")),
            "{kind:?}: different committed data give different caps"
        );
        assert_ne!(
            p1.record.as_ref().unwrap().record.wiring.unmasked,
            p3.record.as_ref().unwrap().record.wiring.unmasked,
            "different witnesses: different unpadded messages"
        );
        for p in [&p1, &p2, &p3] {
            a.verify(&p.bundle, &mut coins()).expect("accepted");
        }
        eprintln!(
            "{kind:?}: salted-hash differences {:?}",
            d.get(&Category::SaltedHash)
        );
    }
}

/// Regression check for independent blinding of both dual-fingerprint bus
/// roots: with witness, verifier coins, and `MaskTableRows` completely fixed
/// (including `width = 1` on `Kind::Relay`, where a single `MaskTable` column
/// cannot vary two fingerprint roots independently), varying the four bus root
/// pads `(h_root0, h_root1, h_inv0, h_inv1)` independently reaches arbitrary
/// target tuples `(top_lhs, top_lhs2, top_inv, top_inv2)` — moving the second
/// root while holding the first root bit-for-bit fixed — and every resulting
/// proof passes `verify_zk`.
#[test]
fn dual_bus_roots_are_jointly_independent() {
    use flock_core::{product_gkr::DUAL_ROOT_PRODUCT_LABELS, zk::PadChain};
    for kind in [Kind::Relay, Kind::Bit] {
        let a = app(kind);
        let run = a.run(&a.witness(0xB052_0001));
        let s = seed(0x7A);
        let base = a
            .prove(&run, once(ZkRandomness::from_seed(s)), traced(), &mut coins())
            .expect("baseline proof");
        let rec = base.record.as_ref().expect("traced");
        let wiring_range = rec
            .record
            .tape
            .chain_range(PadChain::WIRING)
            .expect("wiring chain");
        let root_triples: Vec<_> = rec
            .record
            .triples
            .iter()
            .filter(|sl| DUAL_ROOT_PRODUCT_LABELS.contains(&sl.label))
            .collect();
        // Two root-nonzero triples for wiring, then two for the bus.
        assert_eq!(root_triples.len(), 4);
        let (bus_t0, bus_t1) = (root_triples[2], root_triples[3]);
        let r0 = rec.record.wiring.unmasked[bus_t0.h_a.0 - wiring_range.start];
        let r1 = rec.record.wiring.unmasked[bus_t1.h_a.0 - wiring_range.start];

        let n_free = a.union().free_word_count();
        let h_base = ZkRandomness::from_seed(s)
            .words(ZkStream::FreeRegion, 0, n_free)
            .to_vec();
        let fixed_r0 = F128::new(0x1111_2222_3333_4444, 0x5555_6666_7777_8888);
        let fixed_inv0 = F128::new(0x9999_AAAA_BBBB_CCCC, 0xDDDD_EEEE_FFFF_0001);
        for (target_r1, target_inv1) in [
            (F128::ZERO, F128::ONE),
            (F128::new(42, 99), F128::new(0xCAFE, 0xBABE)),
        ] {
            let mut h = h_base.clone();
            h[bus_t0.h_a.0] = fixed_r0 + r0;
            h[bus_t1.h_a.0] = target_r1 + r1;
            h[bus_t0.h_b.0] = fixed_inv0 * r0.inv();
            h[bus_t1.h_b.0] = target_inv1 * r1.inv();
            let rand =
                ZkRandomness::from_seed(s).with_explicit_words(ZkStream::FreeRegion, 0, h);
            let p = a
                .prove(&run, once(rand), ZkAttemptOptions::default(), &mut coins())
                .expect("proof with chosen independent bus roots");
            a.verify(&p.bundle, &mut coins()).expect("verifies");
            let bus = p.bundle.proof.wiring.bus.as_ref().expect("a bus");
            assert_eq!((bus.gkr.top_lhs, bus.gkr.top_rhs), (fixed_r0, fixed_r0));
            assert_eq!((bus.gkr.top_lhs2, bus.gkr.top_rhs2), (target_r1, target_r1));
            assert_eq!(bus.gkr.top_inv, fixed_inv0);
            assert_eq!(bus.gkr.top_inv2, target_inv1);
        }
    }
}

/// Set the number at `ptr` (a nonce) to `value`.
fn set_leaf(tree: &mut Value, ptr: &str, value: u64) {
    *tree.pointer_mut(ptr).expect("a leaf") = Value::from(value);
}

/// One flipped bit anywhere in the wire bytes is rejected. The bytes are
/// decoded into spans ([`wire_spans`]): per field path and kind (value,
/// length prefix, option tag, variant index), the first, the last and a
/// random span each get one random bit flipped, and every bit of the header
/// is flipped. A mutated bundle either no longer decodes or is rejected by
/// `verify_zk`; a flip inside a value always decodes, so it always reaches
/// the verifier. Every bundle that decodes re-encodes to the mutated bytes
/// (the encoding is canonical). No nonce has an accepted alternative.
#[test]
fn one_bit_anywhere_in_the_wire_bytes_is_rejected() {
    let mut rng = Rng::new(0xF11B);
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0xF11B_0001 + kind as u64));
        let proved = a
            .prove(
                &run,
                once(ZkRandomness::from_seed(seed(0x33))),
                ZkAttemptOptions::default(),
                &mut fs(),
            )
            .expect("an honest proof");
        a.verify(&proved.bundle, &mut fs()).expect("honest");
        let (bytes, spans) = wire_spans(&proved.bundle);
        let mut groups: BTreeMap<(String, SpanKind), Vec<&WireSpan>> = BTreeMap::new();
        for sp in &spans {
            groups
                .entry((sp.path.clone(), sp.kind))
                .or_default()
                .push(sp);
        }
        // (span, bit) pairs to flip.
        let mut flips: Vec<(&WireSpan, usize)> = Vec::new();
        for ((_, k), group) in &groups {
            if *k == SpanKind::Header {
                flips.extend(
                    group
                        .iter()
                        .flat_map(|sp| (0..8 * sp.len).map(move |b| (*sp, b))),
                );
                continue;
            }
            let mut picks = vec![0, group.len() - 1, rng.below(group.len())];
            picks.sort_unstable();
            picks.dedup();
            for i in picks {
                let sp = group[i];
                flips.push((sp, rng.below(8 * sp.len)));
            }
        }
        // Every flip is an independent decode and verification; run them on
        // all cores and tally the outcomes afterwards.
        enum Outcome {
            Undecodable,
            Rejected,
            Panicked,
        }
        let outcomes: Vec<(SpanKind, Outcome)> = flips
            .par_iter()
            .map(|(sp, bit)| {
                let mut m = bytes.clone();
                m[sp.start + bit / 8] ^= 1 << (bit % 8);
                let Ok(bad) = ZkCircuitProofBundle::from_bytes(&m) else {
                    assert_ne!(
                        sp.kind,
                        SpanKind::Data,
                        "{kind:?}: a flip in the value {} no longer decodes",
                        sp.path
                    );
                    return (sp.kind, Outcome::Undecodable);
                };
                assert_eq!(
                    bad.to_bytes(),
                    m,
                    "{kind:?}: {} decodes to a different encoding",
                    sp.path
                );
                let verdict = catch_unwind(AssertUnwindSafe(|| a.verify(&bad, &mut fs())));
                match verdict {
                    Err(_) => {
                        eprintln!("{kind:?}: the verifier panicked on {} bit {bit}", sp.path);
                        (sp.kind, Outcome::Panicked)
                    }
                    Ok(Ok(())) => panic!(
                        "{kind:?}: flipping bit {bit} of {} ({:?}) was accepted",
                        sp.path, sp.kind
                    ),
                    Ok(Err(_)) => (sp.kind, Outcome::Rejected),
                }
            })
            .collect();
        let mut undecodable: BTreeMap<SpanKind, usize> = BTreeMap::new();
        let mut rejected: BTreeMap<SpanKind, usize> = BTreeMap::new();
        let mut panicked = 0;
        for (k, o) in outcomes {
            match o {
                Outcome::Undecodable => *undecodable.entry(k).or_default() += 1,
                Outcome::Rejected => *rejected.entry(k).or_default() += 1,
                Outcome::Panicked => panicked += 1,
            }
        }
        assert_eq!(panicked, 0, "{kind:?}: no verifier panic");
        let total = |m: &BTreeMap<SpanKind, usize>| m.values().sum::<usize>();
        assert_eq!(total(&undecodable) + total(&rejected), flips.len());
        eprintln!(
            "{kind:?}: {} wire bytes, {} spans in {} field groups; {} one-bit flips: \
             {} rejected by decoding {undecodable:?}, {} reached verify_zk and were \
             rejected {rejected:?}",
            bytes.len(),
            spans.len(),
            groups.len(),
            flips.len(),
            total(&undecodable),
            total(&rejected),
        );
    }
}

/// The always-empty and the optional fields are checked, not skipped: every
/// sequence that is empty in a zero-knowledge bundle is one of the expected
/// ones, and a proof with one element injected into any of them, or with a
/// present optional field removed, is rejected by `verify_zk`.
#[test]
fn empty_and_optional_fields_are_checked() {
    use flock_core::pcs::ligerito::SumcheckMessage;
    let expected: BTreeSet<&str> = [
        "proof.boolean.lincheck.matrix_evals",
        "proof.level_zero.ligerito.fold_grinding_nonces",
        "proof.level_zero.ligerito.ood_values",
        "proof.level_zero.ligerito.sumcheck_transcript",
        "proof.wiring.bus.fingerprint_nonce",
        "proof.wiring.gkr.layers[].rounds",
        "proof.wiring.bus.gkr.layers[].rounds",
    ]
    .into_iter()
    .collect();
    let one = F128::ONE;
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0xE3E7_0001));
        let proved = a
            .prove(
                &run,
                once(ZkRandomness::from_seed(seed(0x3E))),
                ZkAttemptOptions::default(),
                &mut fs(),
            )
            .expect("an honest proof");
        let (_, spans) = wire_spans(&proved.bundle);
        let empty = empty_sequences(&spans);
        assert!(
            empty.iter().all(|p| expected.contains(p.as_str())),
            "{kind:?}: unexpected empty sequences {empty:?}"
        );
        type Mutation = (&'static str, fn(&mut ZkCircuitProofBundle, F128));
        let mutations: [Mutation; 9] = [
            ("matrix_evals", |b, x| {
                b.proof.boolean.lincheck.matrix_evals.push((x, x))
            }),
            ("fold_grinding_nonces", |b, _| {
                b.proof.level_zero.ligerito.fold_grinding_nonces.push(0)
            }),
            ("ood_values", |b, x| {
                b.proof.level_zero.ligerito.ood_values.push(x)
            }),
            ("sumcheck_transcript", |b, x| {
                b.proof
                    .level_zero
                    .ligerito
                    .sumcheck_transcript
                    .push(SumcheckMessage { u_0: x, u_2: x })
            }),
            ("wiring top-layer rounds", |b, x| {
                let l = b
                    .proof
                    .wiring
                    .gkr
                    .layers
                    .iter_mut()
                    .find(|l| l.rounds.is_empty());
                l.expect("a layer without rounds").rounds.push((x, x))
            }),
            ("bus top-layer rounds", |b, x| {
                let bus = b.proof.wiring.bus.as_mut().expect("a bus");
                let l = bus.gkr.layers.iter_mut().find(|l| l.rounds.is_empty());
                if let Some(l) = l {
                    l.rounds.push((x, x))
                } else {
                    bus.gkr.layers.push(bus.gkr.layers[0].clone())
                }
            }),
            ("bus fingerprint_nonce", |b, _| {
                b.proof
                    .wiring
                    .bus
                    .as_mut()
                    .expect("a bus")
                    .fingerprint_nonce
                    .push(0)
            }),
            ("bus removed", |b, _| b.proof.wiring.bus = None),
            ("lane count removed", |b, _| {
                b.commitment.params.num_lanes = None
            }),
        ];
        for (name, mutate) in mutations {
            let mut bad = proved.bundle.clone();
            mutate(&mut bad, one);
            let back = ZkCircuitProofBundle::from_bytes(&bad.to_bytes()).expect("encodes");
            let verdict = catch_unwind(AssertUnwindSafe(|| a.verify(&back, &mut fs())));
            assert!(
                matches!(verdict, Ok(Err(_))),
                "{kind:?}: {name}: rejected without a panic, got {verdict:?}"
            );
        }
        // The enum fields of the commitment's parameters: every other value
        // decodes and reaches the verifier, which rejects it.
        let mut substituted = 0;
        let profiles = [
            LigeritoProfile::Fast,
            LigeritoProfile::Fast100,
            LigeritoProfile::Slim,
            LigeritoProfile::Slim100,
            LigeritoProfile::Secure,
            LigeritoProfile::SecureZk,
        ];
        for profile in profiles {
            for hash in [flock_hash::HashKind::Sha256, flock_hash::HashKind::Blake3] {
                let p = &proved.bundle.commitment.params;
                if (profile, hash) == (p.profile, p.merkle_hash) {
                    continue;
                }
                let mut bad = proved.bundle.clone();
                bad.commitment.params.profile = profile;
                bad.commitment.params.merkle_hash = hash;
                let back = ZkCircuitProofBundle::from_bytes(&bad.to_bytes()).expect("decodes");
                assert!(
                    a.verify(&back, &mut fs()).is_err(),
                    "{kind:?}: {profile:?} / {hash:?} accepted"
                );
                substituted += 1;
            }
        }
        eprintln!(
            "{kind:?}: empty sequences {empty:?}; 8 injections and {substituted} \
             profile/hash substitutions rejected"
        );
    }
}

/// No proof-of-work nonce can be swapped for another one that also meets
/// its target: for the last nonce of every nonce sequence and every scalar
/// nonce (the sites where a challenge can be one an honest proof is
/// indifferent to), sixteen other values are all rejected. In the clear
/// protocol three of these sites accept any valid nonce; zero-knowledge
/// proofs require the least valid one there, so no nonce of a proof can be
/// swapped without recomputing its later messages.
#[test]
fn no_nonce_can_be_swapped() {
    for kind in [Kind::Relay, Kind::Bit] {
        let a = app(kind);
        let run = a.run(&a.witness(0x5A1E_0001));
        let proved = a
            .prove(
                &run,
                once(ZkRandomness::from_seed(seed(0x5A))),
                ZkAttemptOptions::default(),
                &mut fs(),
            )
            .expect("an honest proof");
        let tree = bundle_tree(&proved.bundle);
        let mut last: BTreeMap<String, String> = BTreeMap::new();
        for (path, ptr) in leaf_pointers(&tree) {
            if path.contains("nonce") && tree.pointer(&ptr).is_some_and(Value::is_u64) {
                last.insert(path, ptr);
            }
        }
        let cases: Vec<(&String, &String, u64, u64)> = last
            .iter()
            .flat_map(|(path, ptr)| {
                let honest = tree.pointer(ptr).and_then(Value::as_u64).expect("a nonce");
                (0..17u64)
                    .filter(move |&v| v != honest)
                    .take(16)
                    .map(move |alt| (path, ptr, honest, alt))
            })
            .collect();
        let tried = cases.len();
        // Every alternative is an independent verification; run them on all cores.
        cases.par_iter().for_each(|&(path, ptr, honest, alt)| {
            let mut t = tree.clone();
            set_leaf(&mut t, ptr, alt);
            let bad = bundle_from_tree(t).expect("a nonce decodes");
            assert!(
                a.verify(&bad, &mut fs()).is_err(),
                "{kind:?}: nonce {path} ({ptr}) = {alt} accepted (honest {honest})"
            );
        });
        eprintln!(
            "{kind:?}: {} nonce sites, {tried} alternative nonces, all rejected",
            last.len()
        );
    }
}

/// An unbalanced bit bus: one received key bit changed, every gate still
/// satisfied. The prover's own replay catches it (it panics); with the test
/// switch it emits the proof anyway, and the verifier rejects it at the bus.
#[test]
fn unbalanced_bus_is_rejected_by_the_verifier() {
    let a = app(Kind::Bit);
    let Wit::Bit(inputs, mut outputs) = a.witness(0xBA1A) else {
        unreachable!()
    };
    let (sel, key, _) = RECV[0];
    let row = outputs
        .iter()
        .position(|w| w >> sel & 1 == 1)
        .expect("a selected receive");
    outputs[row] ^= 1 << key;
    let run = a.run(&Wit::Bit(inputs, outputs));
    let refused = catch_unwind(AssertUnwindSafe(|| {
        a.prove(
            &run,
            once(ZkRandomness::from_seed(seed(0x44))),
            ZkAttemptOptions::default(),
            &mut fs(),
        )
    }));
    assert!(
        refused.is_err(),
        "the honest prover refuses an unbalanced bus"
    );
    let proved = a
        .prove(
            &run,
            once(ZkRandomness::from_seed(seed(0x44))),
            ZkAttemptOptions {
                skip_wiring_self_check: true,
                ..ZkAttemptOptions::default()
            },
            &mut fs(),
        )
        .expect("the switch emits the proof");
    let verdict = a.verify(&proved.bundle, &mut fs());
    eprintln!("unbalanced bus: {verdict:?}");
    assert!(
        matches!(
            verdict,
            Err(ZkVerifyError::Proof(FlockVerifyError::Wiring(_)))
        ),
        "rejected at the bus: {verdict:?}"
    );
}

/// A wrong witness cannot be proved: a relay row whose `out` differs from
/// its `in` (gate and wiring violated) either makes the prover fail or
/// yields a proof the verifier rejects; an honest proof does not verify
/// against another public word.
#[test]
fn a_wrong_witness_cannot_be_proved() {
    let a = app(Kind::Relay);
    let mut run = a.run(&a.witness(0xBAD0));
    run.bad_outs = vec![(5, F128::new(0xDEAD, 0xBEEF))];
    let out = catch_unwind(AssertUnwindSafe(|| {
        a.prove(
            &run,
            once(ZkRandomness::from_seed(seed(0x55))),
            ZkAttemptOptions::default(),
            &mut fs(),
        )
    }));
    match out {
        Err(_) => eprintln!("wrong witness: the prover failed"),
        Ok(Err(e)) => eprintln!("wrong witness: the prover refused: {e}"),
        Ok(Ok(p)) => {
            let verdict = a.verify(&p.bundle, &mut fs());
            eprintln!("wrong witness: proof emitted, verifier: {verdict:?}");
            assert!(verdict.is_err());
        }
    }
    let honest = a.run(&a.witness(0xBAD1));
    let p = a
        .prove(
            &honest,
            once(ZkRandomness::from_seed(seed(0x56))),
            ZkAttemptOptions::default(),
            &mut fs(),
        )
        .expect("honest");
    let mut other = a.public.clone();
    other[0].lo ^= 1;
    let verdict = verify_zk(
        &a.shape,
        a.mask(),
        &a.linchecks(),
        &other,
        &p.bundle,
        &a.params(),
        &mut fs(),
    );
    assert!(verdict.is_err(), "another public word");
}

/// Statements outside the zero-knowledge mode are refused with a clear
/// error: no mask table, a bus without blinding, another profile, the flag
/// off, element tables; the clear and deferred verifiers refuse the flag.
#[test]
fn unsupported_statements_are_refused() {
    let full = app(Kind::Relay);
    let params = full.params();
    // A circuit without the mask table. It is smaller than the masked one,
    // so the masked circuit's parameters are not its commitment geometry
    // (and no SecureZk configuration exists at its size): refused either way.
    let bare = app_with(Kind::Relay, &|_, _| None);
    let e = check_zk_circuit(&bare.shape, full.mask(), &params);
    assert!(
        matches!(
            e,
            Err(ZkCircuitError::MaskTable(_))
                | Err(ZkCircuitError::Unsupported(FlockVerifyError::ZkUnsupported(_)))
        ),
        "{e:?}"
    );
    // A tuple bus without the bus blinding ports.
    for kind in KINDS {
        let nb = app_with(kind, &|b, c| {
            let rows = MaskGate::rows_for_claims(2 + usize::from(c.kind == Kind::Bit));
            Some(MaskTable::add(b, c.nu, rows))
        });
        let e = check_zk_circuit(&nb.shape, nb.mask(), &nb.params());
        assert_eq!(
            e,
            Err(ZkCircuitError::MaskTable(match kind {
                Kind::Relay | Kind::WideRelay => "the tuple bus has no blinding ports",
                Kind::Bit => "the bit bus has no blinding ports",
            })),
            "{kind:?}"
        );
    }
    // Another profile, the flag off, and non-BLAKE3 Merkle hashing.
    let mut fast = params.clone();
    fast.profile = LigeritoProfile::Fast;
    let mut off = params.clone();
    off.zk = false;
    let mut sha_merkle = params.clone();
    sha_merkle.merkle_hash = flock_hash::HashKind::Sha256;
    for p in [fast, off, sha_merkle] {
        let e = check_zk_circuit(&full.shape, full.mask(), &p);
        assert!(
            matches!(
                e,
                Err(ZkCircuitError::Unsupported(
                    FlockVerifyError::ZkUnsupported(_)
                ))
            ),
            "{e:?}"
        );
        let run = full.run(&full.witness(1));
        let r = prove_zk(
            &full.shape,
            full.mask(),
            &full.public,
            &p,
            || full.slots(&run),
            ZkRandomness::fresh,
            ZkProveOptions::default(),
            &mut fs(),
        );
        assert!(matches!(r, Err(ZkProveError::Circuit(_))), "prover refuses");
    }
    // Non-BLAKE3 (`Sha256`) and sponge-chained (`with_chained_blake3`)
    // `FsChallenger` instances are refused by both prover and verifier.
    {
        let run = full.run(&full.witness(7));
        let honest = full
            .prove(
                &run,
                once(ZkRandomness::from_seed(seed(0x72))),
                ZkAttemptOptions::default(),
                &mut fs(),
            )
            .expect("honest tree-BLAKE3 ZK proof");
        for mut bad_ch in [
            FsChallenger::with_hash(DOMAIN, flock_hash::HashKind::Sha256),
            FsChallenger::with_chained_blake3(DOMAIN),
        ] {
            let pr = prove_zk(
                &full.shape,
                full.mask(),
                &full.public,
                &params,
                || full.slots(&run),
                ZkRandomness::fresh,
                ZkProveOptions::default(),
                &mut bad_ch,
            );
            assert!(
                matches!(
                    pr,
                    Err(ZkProveError::Circuit(ZkCircuitError::Unsupported(
                        FlockVerifyError::ZkUnsupported(_)
                    )))
                ),
                "prover must refuse unsupported challenger: {pr:?}"
            );
            let vr = full.verify(&honest.bundle, &mut bad_ch);
            assert!(
                matches!(
                    vr,
                    Err(ZkVerifyError::Proof(FlockVerifyError::ZkUnsupported(_)))
                ),
                "verifier must refuse unsupported challenger: {vr:?}"
            );
        }
    }
    // Element tables.
    {
        use flock_core::{
            circuit::Circuit, element_r1cs::ElementTableBuilder, schedule::Registry,
            verifier::zk::check_zk_statement,
        };
        let mut b = ElementTableBuilder::new(2);
        b.free_wire(0).free_wire(1).mult(2, 0, 1);
        let el = std::sync::Arc::new(b.build().expect("an element table"));
        let registry = Registry::new(
            vec![
                TableType::from_block_r1cs(&RelayGate::r1cs(RELAY_NU, RelayGate::K_LOG)),
                TableType::element(el),
            ],
            RELAY_NU,
        );
        let union = UnionInstance::new(&registry, vec![4, 4]);
        let circuit = Circuit::new(&registry, vec![4, 4], 0, Vec::new()).expect("a circuit");
        let e = check_zk_statement(&union, &circuit, &params);
        assert_eq!(
            e,
            Err(FlockVerifyError::ZkUnsupported(
                "element tables have no zero-knowledge mode"
            ))
        );
    }
    // Dual-fingerprint GKR dimension cap (`ZK_MAX_DUAL_GKR_MU == 31`).
    check_dual_gkr_mu_cap_boundary_and_rejection();
    // The clear and the deferred circuit verifiers refuse the flag.
    {
        use flock_core::verifier::{
            verify_ligerito_union_circuit, verify_ligerito_union_circuit_deferred,
        };
        use flock_prover::prover::prove_fast_ligerito_union_circuit_with_free;
        let rows = full.mask().sample_rows(|| F128::ONE);
        let run = full.run(&full.witness(2));
        let union = full.union();
        let mut clear = params.clone();
        clear.zk = false;
        let mut slots = full.slots(&run);
        slots[full.shape.registry_slot(full.mask().slot())] = Some(full.mask().slot_input(&rows));
        let slots = slots.into_iter().map(Option::unwrap).collect();
        let words = vec![F128::ZERO; union.free_word_count()];
        let (proof, commitment, _) = prove_fast_ligerito_union_circuit_with_free(
            &union,
            &full.shape.circuit,
            &full.public,
            &clear,
            slots,
            Vec::new(),
            &words,
            &mut fs(),
        );
        let lc = full.linchecks();
        let e = verify_ligerito_union_circuit(
            &union,
            &full.shape.circuit,
            &full.public,
            &lc,
            &commitment,
            &proof,
            &params,
            &mut fs(),
        );
        assert!(
            matches!(e, Err(FlockVerifyError::ZkUnsupported(_))),
            "{e:?}"
        );
        let e = verify_ligerito_union_circuit_deferred(
            &union,
            &full.shape.circuit,
            &full.public,
            &lc,
            &commitment,
            &proof,
            &params,
            &mut fs(),
        );
        assert!(
            matches!(e, Err(FlockVerifyError::ZkUnsupported(_))),
            "{e:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// The mask-table check on malformed circuits.
// ---------------------------------------------------------------------------

fn check_dual_gkr_mu_cap_boundary_and_rejection() {
    use flock_core::{
        circuit::{
            Circuit,
            bitbus::{BitBus, BitPort, BitTerm},
            bus::{Bus, BusDirection, BusPort, BusTerm},
        },
        schedule::{FreeRegion, Registry},
        verifier::zk::check_zk_statement,
        zk::ZK_MAX_DUAL_GKR_MU,
    };

    assert_eq!(ZK_MAX_DUAL_GKR_MU, 31);
    let nu = 24usize;
    let relay_table = (RelayGate {
        k_log: RelayGate::K_LOG,
        io: 2,
        nu,
    })
    .table();

    let build_with_tables_and_bit_ports = |n_tables: usize, n_send_ports: usize| {
        let mut reg = Registry::new(vec![relay_table.clone(); n_tables], nu);
        reg.set_free_region(FreeRegion::new(1, 1 << 16));
        let counts = vec![1usize; n_tables];
        let mut circuit = Circuit::new(&reg, counts.clone(), 0, Vec::new()).expect("valid circuit");
        if n_send_ports > 0 {
            let ports = (0..n_send_ports)
                .map(|_| BitPort {
                    ty: 0,
                    dir: BusDirection::Send,
                    selector: None,
                    terms: vec![BitTerm::default()],
                })
                .collect();
            circuit = circuit
                .with_bit_bus(BitBus { width: 1, ports })
                .expect("attach bit bus");
        }
        (reg, counts, circuit)
    };

    // 1. Exact cap `mu_w == 31` (`64` tables * `2` IO words = `128` cell-slots -> `c_w = 7`,
    //    `24 + 7 = 31`) and `mu_b == 31` (`128` Send ports -> `c_b = 7`, `24 + 7 = 31`): accepted.
    {
        let (reg, counts, circuit) = build_with_tables_and_bit_ports(64, 128);
        let union = UnionInstance::new(&reg, counts);
        let params = zk_pcs_params(&union).expect("SecureZk PCS config for m");
        assert_eq!(circuit.cells().mu(), ZK_MAX_DUAL_GKR_MU);
        assert_eq!(
            circuit.cells().nu() + circuit.bit_bus().unwrap().c_bits(),
            ZK_MAX_DUAL_GKR_MU
        );
        check_zk_statement(&union, &circuit, &params)
            .expect("statement at exact ZK_MAX_DUAL_GKR_MU == 31 must be accepted");
    }

    // 2. Wiring `mu_w == 32` (`65` tables * `2` IO words = `130` cell-slots -> `c_w = 8`,
    //    `24 + 8 = 32 > 31`, `mu_b == 0`): rejected.
    {
        let (reg, counts, circuit) = build_with_tables_and_bit_ports(65, 0);
        let union = UnionInstance::new(&reg, counts);
        let params = zk_pcs_params(&union).expect("SecureZk PCS config for m");
        assert_eq!(circuit.cells().mu(), ZK_MAX_DUAL_GKR_MU + 1);
        assert_eq!(
            check_zk_statement(&union, &circuit, &params),
            Err(FlockVerifyError::ZkUnsupported(
                "grand-product dimension exceeds dual-fingerprint zero-knowledge bound"
            ))
        );
    }

    // 3. BitBus `mu_b == 32` (`1` table -> `mu_w = 25 <= 31`; `129` Send ports -> `c_b = 8`,
    //    `24 + 8 = 32 > 31`): rejected.
    {
        let (reg, counts, circuit) = build_with_tables_and_bit_ports(1, 129);
        let union = UnionInstance::new(&reg, counts);
        let params = zk_pcs_params(&union).expect("SecureZk PCS config for m");
        assert!(circuit.cells().mu() <= ZK_MAX_DUAL_GKR_MU);
        assert_eq!(
            circuit.cells().nu() + circuit.bit_bus().unwrap().c_bits(),
            ZK_MAX_DUAL_GKR_MU + 1
        );
        assert_eq!(
            check_zk_statement(&union, &circuit, &params),
            Err(FlockVerifyError::ZkUnsupported(
                "grand-product dimension exceeds dual-fingerprint zero-knowledge bound"
            ))
        );
    }

    // 4. Tuple Bus `mu_b == 32` (`1` table -> `mu_w = 25 <= 31`; `129` Send ports -> `c_b = 8`,
    //    `24 + 8 = 32 > 31`): rejected.
    {
        let mut reg = Registry::new(vec![relay_table], nu);
        reg.set_free_region(FreeRegion::new(1, 1 << 16));
        let union = UnionInstance::new(&reg, vec![1]);
        let params = zk_pcs_params(&union).expect("SecureZk PCS config");
        let ports = (0..129)
            .map(|_| BusPort {
                ty: 0,
                dir: BusDirection::Send,
                terms: vec![BusTerm::word(0)],
            })
            .collect();
        let circuit = Circuit::new(&reg, vec![1], 0, Vec::new())
            .unwrap()
            .with_bus(Bus { width: 1, ports })
            .expect("attach tuple bus");
        assert_eq!(
            circuit.cells().nu() + circuit.bus().unwrap().c_bits(),
            ZK_MAX_DUAL_GKR_MU + 1
        );
        assert_eq!(
            check_zk_statement(&union, &circuit, &params),
            Err(FlockVerifyError::ZkUnsupported(
                "grand-product dimension exceeds dual-fingerprint zero-knowledge bound"
            ))
        );
    }
}

#[test]
fn check_zk_statement_enforces_dual_gkr_mu_cap() {
    check_dual_gkr_mu_cap_boundary_and_rejection();
}

/// The table's bus ports as `add_bus_blinding` declares them, with each
/// port's terms given: io-schema indices, as at the builder.
fn tuple_ports(b: &mut ShapeBuilder, slot: SlotId, ports: &[(BusDirection, Vec<BusTerm>)]) {
    for (dir, terms) in ports {
        b.bus_port(slot, *dir, terms.clone());
    }
}

/// The bus blinding word as an integer: the honest bit-port coordinate.
fn bus_word_bits() -> BitTerm {
    let first = (MaskGate::BUS_WORD * 128) as u32;
    BitTerm::integer(first..first + 128, 0)
}

/// `check_zk_circuit` accepts the honest tables (also when a wider table
/// precedes the mask table in the registry, so that its cell-slots are not
/// its io-schema indices) and refuses every malformed one: bus ports that
/// read the wiring blinding word, an extra or an asymmetric port, a pruned
/// wiring blinding word, a wired bus blinding word, a table built for
/// another row capacity, degenerate bit ports (a zero coefficient, a single
/// bit, two cancelling bits, a constant, a selector, an extra port), and a
/// bit bus with fewer rows than its rank bound needs.
#[test]
fn malformed_mask_tables_are_refused() {
    let w = |io| BusTerm::word(io);
    let honest = |dirs: &[BusDirection]| -> Vec<(BusDirection, Vec<BusTerm>)> {
        dirs.iter()
            .map(|&d| (d, vec![w(MaskGate::BUS_IO)]))
            .collect()
    };
    let (send, recv) = (BusDirection::Send, BusDirection::Recv);
    let check = |a: &App| check_zk_circuit(&a.shape, a.mask(), &a.params());
    let refused = |a: &App, why: &str| {
        let e = check(a);
        assert!(
            matches!(e, Err(ZkCircuitError::MaskTable(_))),
            "{why}: {e:?}"
        );
        eprintln!("refused, {why}: {e:?}");
    };

    // Honest tables, the mask table first or not first in the registry.
    for kind in KINDS {
        let a = app(kind);
        assert_eq!(check(&a), Ok(()), "{kind:?}");
        let ty = a.shape.registry_slot(a.mask().slot());
        eprintln!(
            "{kind:?}: mask table at registry slot {ty}, bus blinding cell-slot {}",
            a.mask().bus_cell_slot(&a.shape)
        );
    }
    assert!(
        app(Kind::WideRelay)
            .mask()
            .bus_cell_slot(&app(Kind::WideRelay).shape)
            > 1
    );

    // A one-word table of the mask table's width declared before it: the
    // wiring blinding word's cell-slot is 1, the io-schema index of the bus
    // blinding word. Ports that read the wiring blinding word are refused.
    let a = app_with(Kind::Relay, &|b, c| {
        let sink = b.slot(RelayGate {
            nu: c.nu,
            k_log: MaskGate::K_LOG,
            io: 1,
        });
        let x = b.input();
        b.gate(sink, &[x]);
        let mask = MaskTable::add(b, c.nu, MaskGate::DEFAULT_ROWS);
        tuple_ports(
            b,
            mask.slot(),
            &[
                (send, vec![w(MaskGate::WIRING_IO)]),
                (recv, vec![w(MaskGate::WIRING_IO)]),
            ],
        );
        Some(mask)
    });
    assert_eq!(a.mask().wiring_cell_slot(&a.shape), MaskGate::BUS_IO);
    refused(&a, "bus ports read the wiring blinding word");

    // An extra Send port; an extra Recv port with a constant.
    let a = app_with(Kind::Relay, &|b, c| {
        let mask = MaskTable::add(b, c.nu, MaskGate::DEFAULT_ROWS);
        tuple_ports(b, mask.slot(), &honest(&[send, send, recv]));
        Some(mask)
    });
    refused(&a, "two Send ports and one Recv port");
    let a = app_with(Kind::Relay, &|b, c| {
        let mut mask = MaskTable::add(b, c.nu, MaskGate::DEFAULT_ROWS);
        mask.add_bus_blinding(b, 1);
        tuple_ports(
            b,
            mask.slot(),
            &[(recv, vec![w(MaskGate::BUS_IO).plus(F128::ONE)])],
        );
        Some(mask)
    });
    refused(&a, "a third port with a constant");

    // The wiring blinding word pruned from the grand product after the
    // build.
    let mut a = app(Kind::Relay);
    a.shape.circuit = a.shape.circuit.clone().with_unwired_pruned();
    refused(&a, "the wiring blinding word pruned");

    // The bus blinding word of one row wired into a relay row. The table's
    // rows are declared by hand (to reach their outputs); the `MaskTable`
    // value comes from a twin builder with the same slots.
    let a = app_with(Kind::Relay, &|b, c| {
        let mut twin = ShapeBuilder::new(c.nu);
        twin.slot(RelayGate {
            nu: c.nu,
            k_log: RelayGate::K_LOG,
            io: 2,
        });
        let mask = MaskTable::add(&mut twin, c.nu, MaskGate::DEFAULT_ROWS);
        let slot = b.slot(MaskGate::new(c.nu));
        let outs: Vec<_> = (0..MaskGate::DEFAULT_ROWS)
            .map(|_| b.gate(slot, &[]))
            .collect();
        b.keep_in_wiring(slot, MaskGate::WIRING_IO);
        tuple_ports(b, slot, &honest(&[send, recv]));
        b.gate(c.relay.expect("a relay"), &[outs[0][1]]);
        Some(mask)
    });
    refused(&a, "the bus blinding word wired to a relay row");

    // A table built for another row capacity than the shape's.
    let mut a = app(Kind::Relay);
    let mut twin = ShapeBuilder::new(RELAY_NU - 1);
    twin.slot(RelayGate {
        nu: RELAY_NU - 1,
        k_log: RelayGate::K_LOG,
        io: 2,
    });
    let other = MaskTable::add(&mut twin, RELAY_NU - 1, MaskGate::DEFAULT_ROWS);
    let union = a.union();
    assert_ne!(
        bit_mask_words(&other, &a.shape, &union),
        bit_mask_words(a.mask(), &a.shape, &union),
        "the other capacity names other words"
    );
    drop(union);
    a.mask = Some(other);
    refused(&a, "a table for 2^(nu-1) rows");

    // Bit-bus ports.
    let bit_case = |why: &str,
                    ports: &dyn Fn() -> Vec<(BusDirection, Option<u32>, Vec<BitTerm>)>,
                    rows: usize| {
        let a = app_with(Kind::Bit, &|b, c| {
            let mask = MaskTable::add(b, c.nu, rows);
            for (dir, sel, terms) in ports() {
                b.bit_port(mask.slot(), dir, sel, terms);
            }
            Some(mask)
        });
        refused(&a, why);
    };
    let first = (MaskGate::BUS_WORD * 128) as u32;
    let both = |t: BitTerm| {
        vec![
            (send, None, vec![t.clone(); BIT_WIDTH]),
            (recv, None, vec![t; BIT_WIDTH]),
        ]
    };
    let rows = MaskGate::BIT_BUS_ROWS;
    bit_case(
        "a zero coefficient",
        &|| both(BitTerm::linear([(first, F128::ZERO)])),
        rows,
    );
    bit_case(
        "a single bit",
        &|| both(BitTerm::linear([(first, F128::ONE)])),
        rows,
    );
    bit_case(
        "two cancelling bits",
        &|| both(BitTerm::linear([(first, F128::ONE), (first, F128::ONE)])),
        rows,
    );
    bit_case(
        "a constant on one side",
        &|| {
            vec![
                (send, None, vec![bus_word_bits(); BIT_WIDTH]),
                (recv, None, vec![bus_word_bits().plus(F128::ONE); BIT_WIDTH]),
            ]
        },
        rows,
    );
    bit_case(
        "a selector",
        &|| {
            let mut p = both(bus_word_bits());
            p.iter_mut().for_each(|x| x.1 = Some(first));
            p
        },
        rows,
    );
    bit_case(
        "an extra Recv port",
        &|| {
            let mut p = both(bus_word_bits());
            p.push((recv, None, vec![bus_word_bits(); BIT_WIDTH]));
            p
        },
        rows,
    );
    bit_case(
        "a bit bus with the two-claim row count",
        &|| both(bus_word_bits()),
        MaskGate::DEFAULT_ROWS,
    );
}

// ---------------------------------------------------------------------------
// Restarts, the free region, the private record.
// ---------------------------------------------------------------------------

/// The seed's mask-table words with row 0's word `col` (0: wiring blinding
/// word, 1: bus blinding word) replaced.
fn rows_with(seed: [u8; 32], rows: usize, col: usize, value: F128) -> Vec<F128> {
    let mut w = ZkRandomness::from_seed(seed)
        .words(ZkStream::MaskTableRows, 0, rows * (MaskGate::WORDS - 1))
        .to_vec();
    w[col] = value;
    w
}

/// A zero grand product makes the prover restart with fresh randomness
/// instead of panicking. Under fixed coins a root is affine in one row's
/// blinding word, so two probes give the word that zeroes it; an attempt
/// with that word is discarded (`RestartCause::ZeroProduct`), and the next
/// attempt's proof verifies. Done for the wiring's and the bus's root.
#[test]
fn a_zero_grand_product_restarts_the_proof() {
    let a = app(Kind::Relay);
    let run = a.run(&a.witness(0x2E80_0001));
    let s = seed(0x2E);
    let rows = a.mask().rows();
    let instance = |col: usize, v: F128| {
        ZkRandomness::from_seed(s).with_explicit_words(
            ZkStream::MaskTableRows,
            0,
            rows_with(s, rows, col, v),
        )
    };
    type Root = fn(&ZkCircuitProofBundle) -> F128;
    let roots: [(&str, usize, Root); 4] = [
        ("wiring", 0, |b| b.proof.wiring.gkr.top_inv),
        ("wiring 2", 0, |b| b.proof.wiring.gkr.top_inv2),
        ("bus", 1, |b| {
            b.proof.wiring.bus.as_ref().expect("a bus").gkr.top_inv
        }),
        ("bus 2", 1, |b| {
            b.proof.wiring.bus.as_ref().expect("a bus").gkr.top_inv2
        }),
    ];
    for (name, col, root) in roots {
        let probe = |v: F128| {
            let p = a
                .prove(
                    &run,
                    once(instance(col, v)),
                    ZkAttemptOptions::default(),
                    &mut coins(),
                )
                .expect("a probe");
            root(&p.bundle)
        };
        let c = probe(F128::ZERO);
        let k = probe(F128::ONE) + c;
        let zero = c * k.inv();
        let one_attempt = prove_zk(
            &a.shape,
            a.mask(),
            &a.public,
            &a.params(),
            || a.slots(&run),
            once(instance(col, zero)),
            ZkProveOptions {
                max_attempts: 1,
                ..ZkProveOptions::default()
            },
            &mut coins(),
        );
        match one_attempt {
            Err(ZkProveError::Restarts(e)) => {
                assert_eq!(e.last, RestartCause::ZeroProduct, "{name}")
            }
            other => panic!("{name}: expected a zero-product restart, got {other:?}"),
        }
        let mut sources = vec![instance(col, zero), ZkRandomness::from_seed(seed(0x2F))];
        let p = a
            .prove(
                &run,
                || sources.remove(0),
                ZkAttemptOptions::default(),
                &mut coins(),
            )
            .expect("the second attempt proves");
        assert_eq!(p.attempts, 2, "{name}");
        a.verify(&p.bundle, &mut coins()).expect("accepted");
        eprintln!("{name} root zeroed by its blinding word: restarted, 2 attempts");
    }
}

/// The unpadded messages and the ring-switching vectors do not depend on
/// the free region: two proofs of one witness under the same coins whose
/// randomness differs only in the free-region words have identical
/// unpadded zerocheck, lincheck and wiring messages, identical `s_hat_v`
/// and identical claims, while the padded messages differ.
#[test]
fn unpadded_messages_ignore_the_free_region() {
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0x11_0001));
        let n = a.union().free_word_count();
        let mut rng = Rng::new(0x11_0002 + kind as u64);
        let prove_with = |words: Vec<F128>| {
            let r = ZkRandomness::from_seed(seed(0x11)).with_explicit_words(
                ZkStream::FreeRegion,
                0,
                words,
            );
            a.prove(&run, once(r), traced(), &mut coins())
                .expect("a proof")
        };
        let p1 = prove_with(rng.f128_vec(n));
        let p2 = prove_with(rng.f128_vec(n));
        let (r1, r2) = (p1.record.as_ref().unwrap(), p2.record.as_ref().unwrap());
        assert_eq!(
            r1.record.zerocheck_unmasked, r2.record.zerocheck_unmasked,
            "{kind:?}"
        );
        assert_eq!(
            r1.record.lincheck_unmasked, r2.record.lincheck_unmasked,
            "{kind:?}"
        );
        assert_eq!(
            r1.record.wiring.unmasked, r2.record.wiring.unmasked,
            "{kind:?}"
        );
        let svs = |p: &ZkProved| -> Vec<Vec<F128>> {
            p.bundle
                .proof
                .opening
                .ring_switches
                .iter()
                .map(|r| r.s_hat_v.clone())
                .collect()
        };
        assert_eq!(svs(&p1), svs(&p2), "{kind:?}: s_hat_v");
        assert_eq!(p1.claims, p2.claims, "{kind:?}: claims");
        assert_ne!(
            p1.bundle.proof.boolean.zerocheck.round1_ab,
            p2.bundle.proof.boolean.zerocheck.round1_ab,
            "{kind:?}: the padded messages carry the pads"
        );
        for p in [&p1, &p2] {
            a.verify(&p.bundle, &mut coins()).expect("accepted");
        }
    }
}

/// The prover's private record overwrites its unpadded messages (as it does
/// when it drops).
#[test]
fn the_private_record_is_wiped() {
    let a = app(Kind::Relay);
    let run = a.run(&a.witness(0x3170_0001));
    let p = a
        .prove(
            &run,
            once(ZkRandomness::from_seed(seed(0x31))),
            traced(),
            &mut coins(),
        )
        .expect("a proof");
    let mut attempt = p.record.expect("traced");
    let r = &mut attempt.record;
    let nonzero = |r: &flock_prover::prover::ZkStage1Record| {
        r.zerocheck_unmasked.round1_ab.iter().any(|x| !x.is_zero())
            && r.lincheck_unmasked.iter().any(|x| !x.is_zero())
            && r.wiring.unmasked.iter().any(|x| !x.is_zero())
    };
    assert!(nonzero(r));
    r.wipe_unmasked();
    let zc = &r.zerocheck_unmasked;
    assert!(
        zc.round1_ab.iter().chain(&zc.round1_c).all(|x| x.is_zero())
            && zc
                .multilinear_rounds
                .iter()
                .all(|(x, y)| x.is_zero() && y.is_zero())
            && [zc.final_a_eval, zc.final_b_eval, zc.final_c_eval]
                .iter()
                .all(|x| x.is_zero())
            && r.lincheck_unmasked.iter().all(|x| x.is_zero())
            && r.wiring.unmasked.iter().all(|x| x.is_zero())
    );
}

/// Every low-memory level (1, 2, 3) produces a zero-knowledge proof bundle that
/// is byte-for-byte identical to the default level-0 proof bundle when given
/// the same randomness seed (covering prebuilt, wide-relay, and replayable
/// bit-bus circuits).
#[test]
fn low_memory_levels_match_default_zk_proof_bytes() {
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0x10CA_1E00 ^ kind as u64));
        let prove_at = |level: u8| -> Vec<u8> {
            flock_core::scratch::clear();
            let proved = flock_core::with_low_memory_level(level, || {
                let mut idx = 0u8;
                a.prove(
                    &run,
                    || {
                        idx = idx.wrapping_add(1);
                        ZkRandomness::from_seed(seed(0x40 ^ idx))
                    },
                    ZkAttemptOptions::default(),
                    &mut fs(),
                )
                .expect("a zero-knowledge proof")
            });
            a.verify(&proved.bundle, &mut fs()).expect("proof verifies");
            proved.bundle.to_bytes()
        };
        let baseline = prove_at(0);
        for level in [1u8, 2, 3] {
            let got = prove_at(level);
            assert_eq!(
                got, baseline,
                "{kind:?}: low-memory level {level} ZK proof bytes diverged from level 0"
            );
        }
    }
    flock_core::scratch::clear();
}

/// Every `FLOCK_HUGEPAGES` policy (`Always`, `Dense`, `Off`) produces a
/// zero-knowledge proof bundle that is byte-for-byte identical under a fixed
/// randomness seed across prebuilt, wide-relay, and replayable bit-bus circuits.
#[test]
fn huge_page_policies_match_fixed_seed_zk_proof_bytes() {
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0x406E_9A6E ^ kind as u64));
        let prove_with = |policy: flock_core::HugePagePolicy| -> Vec<u8> {
            flock_core::scratch::clear();
            let proved = flock_core::with_huge_page_policy(policy, || {
                let mut idx = 0u8;
                a.prove(
                    &run,
                    || {
                        idx = idx.wrapping_add(1);
                        ZkRandomness::from_seed(seed(0x52 ^ idx))
                    },
                    ZkAttemptOptions::default(),
                    &mut fs(),
                )
                .expect("a zero-knowledge proof")
            });
            a.verify(&proved.bundle, &mut fs()).expect("proof verifies");
            proved.bundle.to_bytes()
        };
        let old_always = prove_with(flock_core::HugePagePolicy::Always);
        for policy in [
            flock_core::HugePagePolicy::Dense,
            flock_core::HugePagePolicy::Off,
        ] {
            let got = prove_with(policy);
            assert_eq!(
                got, old_always,
                "{kind:?}: page policy {policy:?} ZK proof bytes diverged from Always"
            );
        }
    }
    flock_core::scratch::clear();
}

/// Fused dual product-GKR with virtual leaves (`FLOCK_GKR_FUSE=1`, default)
/// produces a zero-knowledge proof bundle that is byte-for-byte identical to
/// the unfused materialized-leaves path (`FLOCK_GKR_FUSE=0`) under a fixed
/// randomness seed across all circuit shapes and low-memory levels.
#[test]
fn gkr_fuse_matches_unfused_fixed_seed_zk_proof_bytes() {
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0x6B4F_05E0 ^ kind as u64));
        for level in [0u8, 2] {
            let prove_mode = |fused: bool| -> Vec<u8> {
                flock_core::scratch::clear();
                let proved = flock_core::with_low_memory_level(level, || {
                    flock_core::with_gkr_fuse(fused, || {
                        let mut idx = 0u8;
                        a.prove(
                            &run,
                            || {
                                idx = idx.wrapping_add(1);
                                ZkRandomness::from_seed(seed(0x66 ^ idx))
                            },
                            ZkAttemptOptions::default(),
                            &mut fs(),
                        )
                        .expect("a zero-knowledge proof")
                    })
                });
                a.verify(&proved.bundle, &mut fs()).expect("proof verifies");
                proved.bundle.to_bytes()
            };
            let unfused = prove_mode(false);
            let fused = prove_mode(true);
            assert_eq!(
                fused, unfused,
                "{kind:?} level {level}: fused dual product-GKR ZK proof bytes diverged from unfused"
            );
        }
    }
    flock_core::scratch::clear();
}

/// Dual bit-bus hoisted extraction and fused rounds (`FLOCK_BUS_FUSE=1`, default)
/// produce a zero-knowledge proof bundle that is byte-for-byte identical to the
/// unfused path (`FLOCK_BUS_FUSE=0`) under a fixed randomness seed across all
/// circuit shapes and low-memory levels.
#[test]
fn bus_fuse_matches_unfused_fixed_seed_zk_proof_bytes() {
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0xB05F_05E0 ^ kind as u64));
        for level in [0u8, 2] {
            let prove_mode = |fused: bool| -> Vec<u8> {
                flock_core::scratch::clear();
                let proved = flock_core::with_low_memory_level(level, || {
                    flock_core::with_bus_fuse(fused, || {
                        let mut idx = 0u8;
                        a.prove(
                            &run,
                            || {
                                idx = idx.wrapping_add(1);
                                ZkRandomness::from_seed(seed(0x77 ^ idx))
                            },
                            ZkAttemptOptions::default(),
                            &mut fs(),
                        )
                        .expect("a zero-knowledge proof")
                    })
                });
                a.verify(&proved.bundle, &mut fs()).expect("proof verifies");
                proved.bundle.to_bytes()
            };
            let unfused = prove_mode(false);
            let fused = prove_mode(true);
            assert_eq!(
                fused, unfused,
                "{kind:?} level {level}: fused dual bit-bus ZK proof bytes diverged from unfused"
            );
        }
    }
    flock_core::scratch::clear();
}

/// `FLOCK_WITGEN_OPT` and `FLOCK_ZK_COMMIT_PIPE` (enabled by default) produce
/// zero-knowledge proof bundles that are byte-for-byte identical to the
/// unpipelined/legacy fallback (`=0`) under a fixed randomness seed across all
/// circuit shapes and low-memory levels.
#[test]
fn witgen_opt_and_zk_commit_pipe_match_baseline_fixed_seed_zk_proof_bytes() {
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0xC0DE_919E ^ kind as u64));
        for level in [0u8, 2] {
            let prove_mode = |opt: bool| -> Vec<u8> {
                flock_core::scratch::clear();
                let proved = flock_core::with_low_memory_level(level, || {
                    flock_core::with_witgen_opt(opt, || {
                        flock_core::with_zk_commit_pipe(opt, || {
                            let mut idx = 0u8;
                            a.prove(
                                &run,
                                || {
                                    idx = idx.wrapping_add(1);
                                    ZkRandomness::from_seed(seed(0x88 ^ idx))
                                },
                                ZkAttemptOptions::default(),
                                &mut fs(),
                            )
                            .expect("a zero-knowledge proof")
                        })
                    })
                });
                a.verify(&proved.bundle, &mut fs()).expect("proof verifies");
                proved.bundle.to_bytes()
            };
            let legacy = prove_mode(false);
            let optimized = prove_mode(true);
            assert_eq!(
                optimized, legacy,
                "{kind:?} level {level}: witgen_opt / zk_commit_pipe ZK proof bytes diverged"
            );
        }
    }
    flock_core::scratch::clear();
}

/// Lane-truncated dense stack `q` and merged weight `W` (`FLOCK_TRUNCATE_LANES=1`,
/// default) produce zero-knowledge proof bundles that are byte-for-byte
/// identical to the full `2^(dense_m - 7)` stack (`FLOCK_TRUNCATE_LANES=0`)
/// under a fixed randomness seed across all circuit shapes and low-memory levels.
#[test]
fn truncate_lanes_matches_full_stack_fixed_seed_zk_proof_bytes() {
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0x740C_1A4E ^ kind as u64));
        for level in [0u8, 2] {
            let prove_mode = |trunc: bool| -> Vec<u8> {
                flock_core::scratch::clear();
                let proved = flock_core::with_low_memory_level(level, || {
                    flock_core::with_truncate_lanes(trunc, || {
                        let mut idx = 0u8;
                        a.prove(
                            &run,
                            || {
                                idx = idx.wrapping_add(1);
                                ZkRandomness::from_seed(seed(0x99 ^ idx))
                            },
                            ZkAttemptOptions::default(),
                            &mut fs(),
                        )
                        .expect("a zero-knowledge proof")
                    })
                });
                a.verify(&proved.bundle, &mut fs()).expect("proof verifies");
                proved.bundle.to_bytes()
            };
            let full_stack = prove_mode(false);
            let truncated = prove_mode(true);
            assert_eq!(
                truncated, full_stack,
                "{kind:?} level {level}: lane-truncated q/W ZK proof bytes diverged from full stack"
            );
        }
    }
    flock_core::scratch::clear();
}

/// Streaming single-chunk BLAKE3 lane-major commitments (`FLOCK_STREAM_COMMIT=1`,
/// default-on at `FLOCK_LOW_MEMORY >= 1` and default-off at `FLOCK_LOW_MEMORY=0`)
/// with on-demand queried level-0 row recomputation must produce byte-for-byte
/// identical fixed-seed ZK proofs to materialized-codeword commitments
/// (`FLOCK_STREAM_COMMIT=0`) across all circuit shapes and low-memory levels
/// `0`, `1`, and `2`.
#[test]
fn stream_commit_matches_materialized_fixed_seed_zk_proof_bytes() {
    if std::env::var_os("FLOCK_STREAM_COMMIT").is_none() {
        assert!(!flock_core::with_low_memory_level(0, flock_core::stream_commit_enabled));
        assert!(flock_core::with_low_memory_level(1, flock_core::stream_commit_enabled));
        assert!(flock_core::with_low_memory_level(2, flock_core::stream_commit_enabled));
    }
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0x57EA_C0DE ^ kind as u64));
        for level in [0u8, 1, 2] {
            let prove_mode = |stream: bool| -> Vec<u8> {
                flock_core::scratch::clear();
                let proved = flock_core::with_low_memory_level(level, || {
                    flock_core::with_stream_commit(stream, || {
                        let mut idx = 0u8;
                        a.prove(
                            &run,
                            || {
                                idx = idx.wrapping_add(1);
                                ZkRandomness::from_seed(seed(0xA5 ^ idx))
                            },
                            ZkAttemptOptions::default(),
                            &mut fs(),
                        )
                        .expect("a zero-knowledge proof")
                    })
                });
                a.verify(&proved.bundle, &mut fs()).expect("proof verifies");
                proved.bundle.to_bytes()
            };
            let materialized = prove_mode(false);
            let streamed = prove_mode(true);
            assert_eq!(
                streamed, materialized,
                "{kind:?} level {level}: streamed L0 commit ZK proof bytes diverged from materialized"
            );
        }
    }
    flock_core::scratch::clear();
}

/// Streaming dual bit-bus grand-product leaves (`FLOCK_BUS_STREAM=1`, default)
/// over single-pass extracted `(sel, terms)` tables must produce byte-for-byte
/// identical fixed-seed ZK proofs to materialized `ProductLeaves`
/// (`FLOCK_BUS_STREAM=0`) across all circuit shapes and low-memory levels.
#[test]
fn bus_stream_matches_materialized_fixed_seed_zk_proof_bytes() {
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0xB055_7EA1 ^ kind as u64));
        for level in [0u8, 2] {
            let prove_mode = |stream: bool| -> Vec<u8> {
                flock_core::scratch::clear();
                let proved = flock_core::with_low_memory_level(level, || {
                    flock_core::with_bus_stream(stream, || {
                        let mut idx = 0u8;
                        a.prove(
                            &run,
                            || {
                                idx = idx.wrapping_add(1);
                                ZkRandomness::from_seed(seed(0xB7 ^ idx))
                            },
                            ZkAttemptOptions::default(),
                            &mut fs(),
                        )
                        .expect("a zero-knowledge proof")
                    })
                });
                a.verify(&proved.bundle, &mut fs()).expect("proof verifies");
                proved.bundle.to_bytes()
            };
            let materialized = prove_mode(false);
            let streamed = prove_mode(true);
            assert_eq!(
                streamed, materialized,
                "{kind:?} level {level}: FLOCK_BUS_STREAM ZK proof bytes diverged from materialized"
            );
        }
    }
    flock_core::scratch::clear();
}

/// Telescoping sibling-port common-subexpression reuse and register shift-mask
/// bit-bus extraction (`FLOCK_BUS_CSE=1`, default) must produce byte-for-byte
/// identical fixed-seed ZK proofs to independent per-port extraction
/// (`FLOCK_BUS_CSE=0`) across all circuit shapes and low-memory levels.
#[test]
fn bus_cse_matches_per_port_fixed_seed_zk_proof_bytes() {
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0xC5E0_B175 ^ kind as u64));
        for level in [0u8, 2] {
            let prove_mode = |cse: bool| -> Vec<u8> {
                flock_core::scratch::clear();
                let proved = flock_core::with_low_memory_level(level, || {
                    flock_core::with_bus_cse(cse, || {
                        let mut idx = 0u8;
                        a.prove(
                            &run,
                            || {
                                idx = idx.wrapping_add(1);
                                ZkRandomness::from_seed(seed(0xC5 ^ idx))
                            },
                            ZkAttemptOptions::default(),
                            &mut fs(),
                        )
                        .expect("a zero-knowledge proof")
                    })
                });
                a.verify(&proved.bundle, &mut fs()).expect("proof verifies");
                proved.bundle.to_bytes()
            };
            let per_port = prove_mode(false);
            let with_cse = prove_mode(true);
            assert_eq!(
                with_cse, per_port,
                "{kind:?} level {level}: FLOCK_BUS_CSE ZK proof bytes diverged from per-port path"
            );
        }
    }
    flock_core::scratch::clear();
}

/// Selector-first bit-bus extraction with density-threshold fallback
/// (`FLOCK_BUS_SEL_FIRST=1`, default) must produce byte-for-byte identical
/// fixed-seed ZK proofs to all-rows dense CSE extraction
/// (`FLOCK_BUS_SEL_FIRST=0`) across all circuit shapes and low-memory levels.
#[test]
fn bus_sel_first_matches_dense_cse_fixed_seed_zk_proof_bytes() {
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0x5E1F_1257 ^ kind as u64));
        for level in [0u8, 2] {
            let prove_mode = |sel_first: bool| -> Vec<u8> {
                flock_core::scratch::clear();
                let proved = flock_core::with_low_memory_level(level, || {
                    flock_core::with_bus_cse(true, || {
                        flock_core::with_bus_sel_first(sel_first, || {
                            let mut idx = 0u8;
                            a.prove(
                                &run,
                                || {
                                    idx = idx.wrapping_add(1);
                                    ZkRandomness::from_seed(seed(0x5E ^ idx))
                                },
                                ZkAttemptOptions::default(),
                                &mut fs(),
                            )
                            .expect("a zero-knowledge proof")
                        })
                    })
                });
                a.verify(&proved.bundle, &mut fs()).expect("proof verifies");
                proved.bundle.to_bytes()
            };
            let dense_cse = prove_mode(false);
            let sel_first = prove_mode(true);
            assert_eq!(
                sel_first, dense_cse,
                "{kind:?} level {level}: FLOCK_BUS_SEL_FIRST ZK proof bytes diverged from dense CSE"
            );
        }
    }
    flock_core::scratch::clear();
}

/// Transparent [`Challenger`] decorator that enumerates every Fiat--Shamir
/// challenge site drawn across the parent transcript and forked child
/// transcripts (`ch_w` and `ch_a`), without counting internal 256-bit state
/// transfers of [`Challenger::fork`] and [`Challenger::merge_child`] or
/// continuation squeezes belonging to an already-opened site (`zerocheck`'s
/// `r_outer` slice right after `r_skip`, and `F128::ONE` rejection resamples).
#[derive(Clone)]
struct SiteCountingChallenger<Ch> {
    inner: Ch,
    domain: &'static [u8],
    phase: String,
    sites: Vec<(&'static [u8], String, &'static str)>,
    after_pow_vec: bool,
    last_had_one: bool,
    /// The outcome of the first grinding draw in the triple-check phase:
    /// `Some(None)` if its proof of work failed.
    triple_draw: Option<Option<F128>>,
}

impl<Ch: Challenger> SiteCountingChallenger<Ch> {
    fn new(inner: Ch, domain: &'static [u8]) -> Self {
        Self {
            inner,
            domain,
            phase: String::from("entry"),
            sites: Vec::new(),
            after_pow_vec: false,
            last_had_one: false,
            triple_draw: None,
        }
    }

    fn reset_open(&mut self) {
        self.after_pow_vec = false;
        self.last_had_one = false;
    }

    fn record_site(&mut self, kind: &'static str) {
        self.sites.push((self.domain, self.phase.clone(), kind));
    }
}

impl<Ch: Challenger> Challenger for SiteCountingChallenger<Ch> {
    fn supports_fused_pow_squeeze(&self) -> bool {
        self.inner.supports_fused_pow_squeeze()
    }

    fn hash_kind(&self) -> flock_hash::HashKind {
        self.inner.hash_kind()
    }

    fn observe_label(&mut self, label: &[u8]) {
        self.reset_open();
        self.phase = String::from_utf8_lossy(label).into_owned();
        self.inner.observe_label(label);
    }

    fn observe_f128(&mut self, value: F128) {
        self.reset_open();
        self.inner.observe_f128(value);
    }

    fn observe_f128_slice(&mut self, values: &[F128]) {
        self.reset_open();
        self.inner.observe_f128_slice(values);
    }

    fn observe_f256(&mut self, value: flock_core::field::F256) {
        self.reset_open();
        self.inner.observe_f256(value);
    }

    fn observe_bytes(&mut self, bytes: &[u8]) {
        self.reset_open();
        self.inner.observe_bytes(bytes);
    }

    fn sample_f128(&mut self) -> F128 {
        let out = self.inner.sample_f128();
        if !self.last_had_one {
            self.record_site("sample_f128");
        }
        self.after_pow_vec = false;
        self.last_had_one = out == F128::ONE;
        out
    }

    fn sample_f128_vec(&mut self, n: usize) -> Vec<F128> {
        let out = self.inner.sample_f128_vec(n);
        if !self.after_pow_vec {
            self.record_site("sample_f128_vec");
        }
        self.after_pow_vec = false;
        self.last_had_one = out.contains(&F128::ONE);
        out
    }

    fn sample_f256(&mut self) -> flock_core::field::F256 {
        self.reset_open();
        self.record_site("sample_f256");
        self.inner.sample_f256()
    }

    fn grind_pow(&mut self, bits: u32) -> u64 {
        self.reset_open();
        self.record_site("grind_pow");
        self.inner.grind_pow(bits)
    }

    fn verify_pow(&mut self, nonce: u64, bits: u32) -> bool {
        self.reset_open();
        self.record_site("verify_pow");
        self.inner.verify_pow(nonce, bits)
    }

    fn grind_pow_and_sample_f128(&mut self, bits: u32) -> (u64, F128) {
        let (nonce, out) = self.inner.grind_pow_and_sample_f128(bits);
        self.record_site("pow_f128");
        self.after_pow_vec = false;
        self.last_had_one = out == F128::ONE;
        (nonce, out)
    }

    fn verify_pow_and_sample_f128(&mut self, nonce: u64, bits: u32) -> Option<F128> {
        let out = self.inner.verify_pow_and_sample_f128(nonce, bits);
        if self.triple_draw.is_none()
            && self.phase.as_bytes() == flock_core::zk::TRIPLE_CHECK_LABEL
        {
            self.triple_draw = Some(out);
        }
        let out = out?;
        self.record_site("pow_f128");
        self.after_pow_vec = false;
        self.last_had_one = out == F128::ONE;
        Some(out)
    }

    fn pow_nonce_is_least(&mut self, nonce: u64, bits: u32) -> bool {
        self.inner.pow_nonce_is_least(nonce, bits)
    }

    fn grind_pow_below_and_sample_f128(&mut self, target: u64) -> (u64, F128) {
        let (nonce, out) = self.inner.grind_pow_below_and_sample_f128(target);
        self.record_site("pow_below_f128");
        self.after_pow_vec = false;
        self.last_had_one = out == F128::ONE;
        (nonce, out)
    }

    fn verify_pow_below_and_sample_f128(&mut self, nonce: u64, target: u64) -> Option<F128> {
        let out = self.inner.verify_pow_below_and_sample_f128(nonce, target)?;
        self.record_site("pow_below_f128");
        self.after_pow_vec = false;
        self.last_had_one = out == F128::ONE;
        Some(out)
    }

    fn grind_pow_and_sample_f128_vec(&mut self, bits: u32, n: usize) -> (u64, Vec<F128>) {
        let (nonce, out) = self.inner.grind_pow_and_sample_f128_vec(bits, n);
        self.record_site("pow_f128_vec");
        self.after_pow_vec = self.phase == "flock-zerocheck-v0";
        self.last_had_one = out.contains(&F128::ONE);
        (nonce, out)
    }

    fn verify_pow_and_sample_f128_vec(
        &mut self,
        nonce: u64,
        bits: u32,
        n: usize,
    ) -> Option<Vec<F128>> {
        let out = self.inner.verify_pow_and_sample_f128_vec(nonce, bits, n)?;
        self.record_site("pow_f128_vec");
        self.after_pow_vec = self.phase == "flock-zerocheck-v0";
        self.last_had_one = out.contains(&F128::ONE);
        Some(out)
    }

    fn fork_from_seed(&self, seed: [F128; 2], label: &'static [u8]) -> Self {
        Self::new(self.inner.fork_from_seed(seed, label), label)
    }

    fn fork(&mut self, label: &'static [u8]) -> Self {
        self.reset_open();
        Self::new(self.inner.fork(label), label)
    }

    fn merge_child(&mut self, child: Self) {
        self.reset_open();
        self.sites.extend(child.sites);
        self.inner.merge_child(child.inner);
    }
}

/// Build a bus-less wired relay circuit (`bus().is_none() && bit_bus().is_none()`)
/// so the challenge-site counter also exercises the zero-bus branch.
fn app_no_bus_relay() -> App {
    let build_once = |free: FreeRegion| {
        let nu = RELAY_NU;
        let k_log = RelayGate::K_LOG;
        let mut b = ShapeBuilder::new(nu);
        b.free_region(free);
        let relay = b.slot(RelayGate { nu, k_log, io: 2 });
        let mut w = b.input();
        for _ in 0..N_RELAY {
            w = b.gate(relay, &[w])[0];
        }
        let mut v = b.fixed_public_input(PUBLIC_WORD);
        for _ in 0..N_PUBLIC_RELAY {
            v = b.gate(relay, &[v])[0];
        }
        let mask = MaskTable::add(&mut b, nu, MaskGate::DEFAULT_ROWS);
        b.prune_unwired();
        App {
            kind: Kind::Relay,
            shape: b.finish().expect("a valid bus-less circuit"),
            mask: Some(mask),
            relay: Some((relay, RelayGate::r1cs(nu, k_log), k_log)),
            gadgets: None,
            nu,
            public: vec![PUBLIC_WORD],
        }
    };
    let plain = build_once(FreeRegion::NONE);
    let free = zk_free_region(&plain.shape);
    build_once(free)
}

/// Enumerates every actual Fiat--Shamir challenge site drawn in both the prover
/// and verifier transcripts across four circuit shapes (`Relay` tuple bus,
/// `WideRelay` packed multi-slot tuple bus, `Bit` bit bus with linear rows, and
/// a bus-less `Relay` circuit) and asserts exact agreement with
/// [`flock_core::verifier::zk::zk_challenge_site_count`], including the 5
/// level-0 non-fold Ligerito sites (`ζ'`, `ζ`, `queries_0`, `α_0`, `β_0`),
/// plus the `(T + r_max) * 2^-139 * 2^128 / (2^128 - 1) <= max(1, T) * 2^-128`
/// cap `ZK_MAX_CHALLENGE_SITES == 2046`.
#[test]
fn challenge_site_count_matches_prover_and_verifier_transcript() {
    use flock_core::{
        verifier::zk::zk_challenge_site_count,
        zk::{ZK_MAX_CHALLENGE_SITES, ZK_SITE_TARGET_BITS},
    };

    assert_eq!(ZK_SITE_TARGET_BITS, 139);
    assert_eq!(ZK_MAX_CHALLENGE_SITES, 2046);
    // Verify `(T + r_max) * 2^128 <= 2048 * max(1, T) * (2^128 - 1)` in exact
    // 256-bit integer arithmetic (`u128` high/low split) for T = 0..=16.
    for t in 0u128..=16 {
        let lhs_2p128 = t + ZK_MAX_CHALLENGE_SITES as u128;
        let rhs_mult = 2048u128 * t.max(1);
        // `lhs_2p128 * 2^128 <= rhs_mult * (2^128 - 1)` iff
        // `(rhs_mult - lhs_2p128) * 2^128 >= rhs_mult`.
        assert!(
            rhs_mult > lhs_2p128,
            "T={t}: (T + r_max)/2048 must be strictly below max(1, T) to absorb 2^128/(2^128 - 1)"
        );
    }

    let cases: [(&str, App); 4] = [
        ("relay_tuple_bus", app(Kind::Relay)),
        ("wide_relay_tuple_bus", app(Kind::WideRelay)),
        ("bit_bus", app(Kind::Bit)),
        ("relay_no_bus", app_no_bus_relay()),
    ];

    for (name, a) in &cases {
        let union = a.union();
        let params = a.params();
        let formula_sites =
            zk_challenge_site_count(&union, &a.shape.circuit, &params).expect("formula count");
        assert!(formula_sites <= ZK_MAX_CHALLENGE_SITES);

        let run = a.run(&a.witness(0xC001_517E));
        let mut prover_ch = SiteCountingChallenger::new(fs(), DOMAIN);
        let proved = a
            .prove(
                &run,
                once(ZkRandomness::from_seed(seed(0x71))),
                ZkAttemptOptions::default(),
                &mut prover_ch,
            )
            .expect("honest ZK proof");
        assert_eq!(proved.attempts, 1, "{name}: single attempt");

        let mut verifier_ch = SiteCountingChallenger::new(fs(), DOMAIN);
        a.verify(&proved.bundle, &mut verifier_ch)
            .expect("honest ZK proof verifies");

        // Transcript transparency: proof verified under unwrapped `FsChallenger` too.
        a.verify(&proved.bundle, &mut fs())
            .expect("transparent wrapper");

        assert_eq!(
            prover_ch.sites, verifier_ch.sites,
            "{name}: prover and verifier site sequences diverged"
        );
        assert_eq!(
            verifier_ch.sites.len(),
            formula_sites,
            "{name}: actual challenge draws ({}) != zk_challenge_site_count ({formula_sites})",
            verifier_ch.sites.len()
        );

        // Explicitly check the Ligerito tail phase count matches
        // `5 + initial_k + sum(recursive_ks) + 3 * recursive_steps`.
        let lig = params.ligerito_verifier_config().unwrap();
        let expected_lig_sites =
            5 + lig.initial_k + lig.recursive_ks.iter().sum::<usize>() + 3 * lig.recursive_steps;
        let observed_lig_sites = verifier_ch
            .sites
            .iter()
            .filter(|(_, phase, _)| phase == "flock-ligerito-basis-f256-split-zk-l0-v1")
            .count();
        assert_eq!(
            observed_lig_sites, expected_lig_sites,
            "{name}: Ligerito ZK phase draws ({observed_lig_sites}) != formula ({expected_lig_sites})"
        );
        eprintln!(
            "{name}: verified exact site count r = {formula_sites} (Ligerito tail = {observed_lig_sites})"
        );
    }
    flock_core::scratch::clear();
}

/// SHA-256 digests of fixed-seed zero-knowledge proof bundles, one per
/// circuit kind in [`KINDS`] order. Any change of the zero-knowledge
/// transcript or wire format moves them; a deliberate change re-pins them in
/// the same commit.
const PINNED_ZK_BUNDLE_SHA256: [&str; 3] = [
    "55a4634c094c01a5f4d924a8224984cd8a54775b05bf3709470741935dfa4f55",
    "bb503e51670da606cf197f139101b130f0d9c4ba51e5d1f35c38fa9ed06b9618",
    "2baab67b7811b4d1a1ca450553d0f1dfe9d199af1ea0bcaa4e9cf51a8d9baffd",
];

/// A fixed witness and fixed prover randomness give pinned proof bytes.
#[test]
fn fixed_seed_zk_proof_bytes_pinned() {
    use sha2::{Digest, Sha256};
    let mut got = Vec::new();
    for kind in KINDS {
        let a = app(kind);
        let run = a.run(&a.witness(0x0B1D_D16E ^ kind as u64));
        flock_core::scratch::clear();
        let mut idx = 0u8;
        let proved = a
            .prove(
                &run,
                || {
                    idx = idx.wrapping_add(1);
                    ZkRandomness::from_seed(seed(0x9D ^ idx))
                },
                ZkAttemptOptions::default(),
                &mut fs(),
            )
            .expect("a zero-knowledge proof");
        a.verify(&proved.bundle, &mut fs()).expect("proof verifies");
        let bytes = proved.bundle.to_bytes();
        let h: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        eprintln!("{kind:?}: zk bundle {} bytes, sha256 {h}", bytes.len());
        got.push(h);
    }
    flock_core::scratch::clear();
    assert_eq!(got, PINNED_ZK_BUNDLE_SHA256, "zero-knowledge proof bytes changed");
}

/// Padded gather values changed after the fact are rejected, and they are
/// bound before the zero-knowledge close: the verifier's triple-check
/// challenge `ε` moves (or its proof of work fails) when any wiring or
/// tuple-bus gather value changes, so a prover cannot pick them after `ε`
/// and `χ`.
#[test]
fn padded_gathers_are_bound_before_the_close() {
    for kind in [Kind::Relay, Kind::Bit] {
        let a = app(kind);
        let run = a.run(&a.witness(0x6A7E_0001 ^ kind as u64));
        let proved = a
            .prove(
                &run,
                once(ZkRandomness::from_seed(seed(0x6A))),
                ZkAttemptOptions::default(),
                &mut fs(),
            )
            .expect("an honest proof");
        let mut honest_ch = SiteCountingChallenger::new(fs(), DOMAIN);
        a.verify(&proved.bundle, &mut honest_ch)
            .expect("the honest proof verifies");
        let honest_eps = honest_ch
            .triple_draw
            .expect("the triple check draws a challenge")
            .expect("the honest triple-check proof of work passes");
        let n_wiring = proved.bundle.proof.wiring.gather.len();
        let n_bus = proved
            .bundle
            .proof
            .wiring
            .bus
            .as_ref()
            .map_or(0, |b| b.gather.len());
        assert!(n_wiring > 0, "{kind:?}: the wiring has gathers");
        if kind == Kind::Relay {
            assert!(n_bus > 0, "{kind:?}: the tuple bus has gathers");
        }
        for i in 0..n_wiring + n_bus {
            let mut bad = proved.bundle.clone();
            let w = &mut bad.proof.wiring;
            let slot = if i < n_wiring {
                &mut w.gather[i]
            } else {
                &mut w.bus.as_mut().expect("a tuple bus").gather[i - n_wiring]
            };
            *slot += F128::new(1 << (i % 64), 0);
            let mut ch = SiteCountingChallenger::new(fs(), DOMAIN);
            assert!(
                a.verify(&bad, &mut ch).is_err(),
                "{kind:?}: altered gather {i} accepted"
            );
            assert_ne!(
                ch.triple_draw,
                Some(Some(honest_eps)),
                "{kind:?}: gather {i} is not bound before the triple-check challenge"
            );
        }
        eprintln!("{kind:?}: {n_wiring} wiring and {n_bus} bus gathers, all bound and rejected");
    }
    flock_core::scratch::clear();
}

/// Parameters that differ from the statement's commitment geometry (the
/// committed size or the lane-major lane count) are refused by the
/// statement check and by the verifier, whether or not the commitment
/// carries the same wrong parameters.
#[test]
fn mismatched_pcs_params_are_refused() {
    use flock_core::verifier::zk::check_zk_statement;
    let a = app(Kind::Relay);
    let union = a.union();
    let params = a.params();
    check_zk_statement(&union, &a.shape.circuit, &params).expect("the honest parameters");
    let lanes = params.num_lanes.expect("lane-major");
    let run = a.run(&a.witness(0x9A9A_0001));
    let proved = a
        .prove(
            &run,
            once(ZkRandomness::from_seed(seed(0x9A))),
            ZkAttemptOptions::default(),
            &mut fs(),
        )
        .expect("an honest proof");
    let mut variants = Vec::new();
    let mut p = params.clone();
    p.num_lanes = None;
    variants.push(p);
    let mut p = params.clone();
    p.num_lanes = Some(lanes + 1);
    variants.push(p);
    if lanes > 1 {
        let mut p = params.clone();
        p.num_lanes = Some(lanes - 1);
        variants.push(p);
    }
    let mut p = params.clone();
    p.m += 1;
    variants.push(p);
    let mut p = params.clone();
    p.log_batch_size = p.m;
    variants.push(p);
    for p in &variants {
        let e = check_zk_statement(&union, &a.shape.circuit, p);
        assert!(
            matches!(e, Err(FlockVerifyError::ZkUnsupported(_))),
            "{p:?}: {e:?}"
        );
        let verify_with = |bundle: &ZkCircuitProofBundle| {
            verify_zk(
                &a.shape,
                a.mask(),
                &a.linchecks(),
                &a.public,
                bundle,
                p,
                &mut fs(),
            )
        };
        assert!(verify_with(&proved.bundle).is_err(), "{p:?}: honest bundle");
        let mut relabelled = proved.bundle.clone();
        relabelled.commitment.params = p.clone();
        assert!(verify_with(&relabelled).is_err(), "{p:?}: relabelled commitment");
    }
    a.verify(&proved.bundle, &mut fs()).expect("the honest proof still verifies");
    flock_core::scratch::clear();
}

/// A circuit whose wire classes were released after setup keeps verifying
/// while its acceptance is remembered; once that is forgotten (an eviction)
/// the check and the verifier fail cleanly instead of reading the released
/// table, and a shape that still holds its wires re-establishes it.
#[test]
fn released_wires_after_eviction_fail_cleanly() {
    // One more mask row than elsewhere: a statement no other test checks,
    // so concurrent tests cannot re-accept it in between.
    let a = app_with(Kind::Relay, &|b, c| {
        let mut mask = MaskTable::add(b, c.nu, MaskGate::DEFAULT_ROWS + 1);
        mask.add_bus_blinding(b, 1);
        Some(mask)
    });
    let params = a.params();
    let run = a.run(&a.witness(0x3E1E_A5ED));
    let proved = a
        .prove(
            &run,
            once(ZkRandomness::from_seed(seed(0x3E))),
            ZkAttemptOptions::default(),
            &mut fs(),
        )
        .expect("an honest proof");
    let mut released = a.shape.clone();
    check_zk_circuit(&released, a.mask(), &params).expect("the statement is accepted");
    released.circuit.drop_wires();
    assert!(!released.circuit.has_wires());
    let verify_released = || {
        verify_zk(
            &released,
            a.mask(),
            &a.linchecks(),
            &a.public,
            &proved.bundle,
            &params,
            &mut fs(),
        )
    };
    verify_released().expect("remembered: verifies without the wire classes");

    forget_accepted_zk_circuits();
    assert_eq!(
        check_zk_circuit(&released, a.mask(), &params),
        Err(ZkCircuitError::WiresReleased)
    );
    let e = verify_released();
    assert!(
        matches!(e, Err(ZkVerifyError::Circuit(ZkCircuitError::WiresReleased))),
        "{e:?}"
    );

    a.verify(&proved.bundle, &mut fs())
        .expect("the intact shape checks and verifies");
    verify_released().expect("accepted again: the released shape verifies");
    flock_core::scratch::clear();
}
