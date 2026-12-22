//! The wired union circuit of the entropy proof, and its prover and verifier.
//!
//! Rows (each a registry slot of row capacity `2^nu`, several slots per type when needed):
//! - one MCU row per MCU, chained by copy constraints: `state_in` of MCU `m + 1` is the wire
//!   `state_out` of MCU `m` (bit offset and the three DC predictors); `state_in` of MCU 0 and
//!   every `ctl` are fixed public words (zero state; `active = 1`);
//! - one tail row, `fin` wired to the last MCU's `state_out`, `total` the fixed public `N`;
//! - one stream row per 128-bit stream word: `cur` is the public stream word, `prev` the
//!   previous word's wire (zero for word 0), `start` the private start flags.
//!
//! Bit bus (width 1, selector-gated): every coefficient slot of an MCU row and the tail SEND
//! `(end offset, window)` when they emit; every bit position of a stream row RECEIVES
//! `(position, the 27 stream bits before it)` when its start flag is set. Nothing balances
//! the two sides but the tuples themselves.

use std::time::Instant;

use flock_core::{
    circuit::{
        boolean::BooleanGate,
        builder::{CircuitShape, CircuitWitness, FillPlan, ShapeBuilder, SlotId, Wire},
        bus::BusDirection,
    },
    lincheck::LincheckCircuit,
    merkle::HashKind,
    pcs::{
        Commitment, PcsParams,
        ligerito::{LigeritoProfile, embedded_initial_k_or_default},
    },
    proof::R1csProofCircuitMerged,
    union::UnionInstance,
    verifier::{FlockVerifyError, verify_ligerito_union_circuit},
};
use flock_field::F128;
use flock_prover::prover::{UnionSlotProverInput, prove_fast_ligerito_union_circuit};
use flock_transcript::challenger::FsChallenger;
use serde::{Deserialize, Serialize};

use circuits_entropy::token::{COEF_WORDS, OFF_BITS, WIN_WORDS};

use crate::gates::{GateSpec, Gates, stream_port};

/// Fiat-Shamir domain separation label of entropy proofs.
pub const FIAT_SHAMIR_DOMAIN: &[u8] = b"verbatim-jpeg-entropy-v1";

pub fn f128(x: u128) -> F128 {
    F128::new(x as u64, (x >> 64) as u64)
}

pub fn u128_of(x: F128) -> u128 {
    x.lo as u128 | (x.hi as u128) << 64
}

/// What the circuit shape depends on: the public parameters of the statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Statement {
    /// Component of each block of an MCU (`[0,0,0,0,1,2]` for 4:2:0, `[0,0,1,2]` for 4:2:2).
    pub components: Vec<usize>,
    pub mcu_count: usize,
    /// Destuffed stream length in bytes.
    pub n_bytes: usize,
}

impl Statement {
    /// Public stream words: `8 N / 128 + 1`, so that end position `8 N` lies in a word.
    pub fn stream_words(&self) -> usize {
        8 * self.n_bytes / 128 + 1
    }
}

/// Row counts of every type, fixed by the statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Counts {
    /// MCU rows: one per MCU.
    pub mcu: usize,
    /// Tail rows: one.
    pub tail: usize,
    /// Stream rows: one per public stream word.
    pub words: usize,
    /// Token-side ports of all rows: one per coefficient slot, and the tail's.
    pub token_slots: usize,
}

impl Counts {
    pub fn new(st: &Statement, gates: &Gates) -> Self {
        Self {
            mcu: st.mcu_count,
            tail: 1,
            words: st.stream_words(),
            token_slots: st.mcu_count * gates.mcu_slots() + 1,
        }
    }
}

/// The row types in declaration order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Mcu,
    Tail,
    Stream,
}

impl Kind {
    pub const ALL: [Kind; 3] = [Kind::Mcu, Kind::Tail, Kind::Stream];

    pub fn spec(self, g: &Gates) -> &GateSpec {
        match self {
            Kind::Mcu => &g.mcu,
            Kind::Tail => &g.tail,
            Kind::Stream => &g.stream,
        }
    }

    pub fn rows(self, c: &Counts) -> usize {
        match self {
            Kind::Mcu => c.mcu,
            Kind::Tail => c.tail,
            Kind::Stream => c.words,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Mcu => "mcu",
            Kind::Tail => "tail",
            Kind::Stream => "stream",
        }
    }
}

/// Choose the row capacity `2^nu`. The padded boolean extent
/// `sum_t ceil(rows_t / 2^nu) * 2^(nu + k_t)` sizes the prover's `z`, `A z`, `B z` buffers and
/// is smallest for small `nu`, but every extra slot of a type repeats all its bus ports and
/// its per-slot work. The largest `nu` whose extent is within one doubling of the smallest
/// one is taken.
fn plan_nu(types: &[(usize, usize)]) -> usize {
    let max_rows = types.iter().map(|t| t.0).max().unwrap_or(1).max(1);
    let hi = (max_rows.next_power_of_two().trailing_zeros() as usize).max(7);
    let m_of = |nu: usize| -> usize {
        let extent: u128 = types
            .iter()
            .filter(|t| t.0 > 0)
            .map(|&(rows, k)| (rows.div_ceil(1 << nu) as u128) << (nu + k))
            .sum();
        extent.next_power_of_two().trailing_zeros() as usize
    };
    let m_min = (7..=hi).map(m_of).min().unwrap();
    (7..=hi).rev().find(|&nu| m_of(nu) <= m_min + 1).unwrap()
}

/// The source of one value the online phase supplies, in declaration order.
#[derive(Clone, Copy, Debug)]
enum Src {
    Fixed(F128),
    Stream(u32),
    Coef { m: u32, w: u16 },
    Win { m: u32, w: u16 },
    TailWin,
    Start(u32),
}

/// One entry of the public segment, in publication order.
#[derive(Clone, Copy, Debug)]
enum Pub {
    Fixed(F128),
    Stream(u32),
}

/// Every value the prover supplies. Words are `u128` with bit `t` the circuit's column bit `t`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Assignment {
    /// Public stream words (`Statement::stream_words`).
    pub stream: Vec<u128>,
    /// Per MCU: coefficient words, block-major (`COEF_WORDS` per block).
    pub coef: Vec<Vec<u128>>,
    /// Per MCU: window words, block-major (`WIN_WORDS` per block).
    pub win: Vec<Vec<u128>>,
    /// The tail's window word.
    pub tail_win: u128,
    /// Per stream row: start flags (bit `q` for position `128 i + q`).
    pub start: Vec<u128>,
    /// The value supplied for the first MCU's `state_in`. The circuit fixes it to zero; only
    /// tests set anything else.
    pub init_state: u128,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EntropyProof {
    pub commitment: Commitment,
    pub proof: R1csProofCircuitMerged,
}

impl EntropyProof {
    pub fn serialized_size(&self) -> usize {
        bincode::serialized_size(&(&self.commitment, &self.proof)).expect("proof size") as usize
    }
}

/// One declared slot.
struct SlotEntry {
    id: SlotId,
    kind: Kind,
    gate: BooleanGate,
}

/// The circuit for one statement.
pub struct EntropyCircuit {
    pub statement: Statement,
    pub gates: Gates,
    pub counts: Counts,
    pub nu: usize,
    shape: CircuitShape,
    plan: FillPlan,
    slots: Vec<SlotEntry>,
    tape: Vec<Src>,
    publics: Vec<Pub>,
    profile: LigeritoProfile,
}

impl EntropyCircuit {
    pub fn new(statement: Statement) -> Self {
        let gates = Gates::new(&statement.components);
        Self::with_gates(statement, gates)
    }

    pub fn with_gates(statement: Statement, gates: Gates) -> Self {
        Self::with_layout(statement, gates, None)
    }

    /// With an explicit row capacity `2^nu` instead of the planned one.
    pub fn with_layout(statement: Statement, gates: Gates, nu: Option<usize>) -> Self {
        assert!(statement.mcu_count > 0, "no MCUs");
        let nb = statement.components.len();
        assert_eq!(gates.mcu_slots(), 64 * nb, "gates built for another sampling");
        assert!(8 * statement.n_bytes < 1 << OFF_BITS, "stream too long for 28-bit offsets");
        let counts = Counts::new(&statement, &gates);
        let types: Vec<(usize, usize)> =
            Kind::ALL.iter().map(|k| (k.rows(&counts), k.spec(&gates).k_log)).collect();
        let nu = nu.unwrap_or_else(|| plan_nu(&types));
        let cap = 1usize << nu;

        let mut sb = ShapeBuilder::new(nu);
        sb.prune_unwired();
        sb.open_public_columns();
        sb.pack_live_slots();

        let mut slots = Vec::new();
        let mut ids: Vec<Vec<SlotId>> = Vec::new();
        let mut built: Vec<BooleanGate> = Vec::new();
        for kind in Kind::ALL {
            let rows = kind.rows(&counts);
            let gate = kind.spec(&gates).gate(nu);
            built.push(gate.clone());
            let v: Vec<SlotId> = (0..rows.div_ceil(cap))
                .map(|_| {
                    let id = sb.slot(gate.clone());
                    slots.push(SlotEntry { id, kind, gate: gate.clone() });
                    id
                })
                .collect();
            ids.push(v);
        }
        let slot_of = |kind: Kind, row: usize| ids[kind as usize][row / cap];

        let mut tape = Vec::new();
        let mut publics = Vec::new();
        let mut fixed = |sb: &mut ShapeBuilder, tape: &mut Vec<Src>, v: F128| {
            tape.push(Src::Fixed(v));
            publics.push(Pub::Fixed(v));
            sb.fixed_public_input(v)
        };
        let zero = fixed(&mut sb, &mut tape, F128::ZERO);
        let init = fixed(&mut sb, &mut tape, F128::ZERO);
        let active = fixed(&mut sb, &mut tape, F128::new(1, 0));
        let total = fixed(&mut sb, &mut tape, F128::new(statement.n_bytes as u64, 0));
        let words: Vec<Wire> = (0..counts.words)
            .map(|i| {
                tape.push(Src::Stream(i as u32));
                publics.push(Pub::Stream(i as u32));
                sb.public_input()
            })
            .collect();

        // MCUs, chained through `state`.
        let mut state = init;
        for m in 0..counts.mcu {
            let mut ins = vec![active, state];
            for b in 0..nb {
                for w in 0..COEF_WORDS {
                    tape.push(Src::Coef { m: m as u32, w: (b * COEF_WORDS + w) as u16 });
                    ins.push(sb.input());
                }
                for w in 0..WIN_WORDS {
                    tape.push(Src::Win { m: m as u32, w: (b * WIN_WORDS + w) as u16 });
                    ins.push(sb.input());
                }
            }
            state = sb.gate(slot_of(Kind::Mcu, m), &ins)[0];
        }

        // The tail: inputs fin, win, total.
        tape.push(Src::TailWin);
        let win = sb.input();
        sb.gate(slot_of(Kind::Tail, 0), &[state, win, total]);

        // Stream rows: inputs cur, prev, start.
        let mut prev = zero;
        for (i, &cur) in words.iter().enumerate() {
            tape.push(Src::Start(i as u32));
            let start = sb.input();
            sb.gate(slot_of(Kind::Stream, i), &[cur, prev, start]);
            prev = cur;
        }

        // Bus ports. A slot's row `j` is row `(s << nu) + j` of its kind.
        for kind in [Kind::Mcu, Kind::Tail] {
            let ports = kind.spec(&gates).token_ports(&built[kind as usize]);
            for &id in &ids[kind as usize] {
                for port in &ports {
                    sb.bit_port(id, BusDirection::Send, Some(port.selector), vec![port.term.clone()]);
                }
            }
        }
        for (s, &id) in ids[Kind::Stream as usize].iter().enumerate() {
            for q in 0..128 {
                let port = stream_port(&built[Kind::Stream as usize], &gates.stream_cols, q, s << nu);
                sb.bit_port(id, BusDirection::Recv, Some(port.selector), vec![port.term]);
            }
        }

        let shape = sb.finish().expect("entropy circuit is well-formed");
        let plan = shape.fill_plan();
        Self {
            statement,
            gates,
            counts,
            nu,
            shape,
            plan,
            slots,
            tape,
            publics,
            profile: LigeritoProfile::default(),
        }
    }

    /// Number of registry slots of each kind.
    pub fn slots_of(&self, kind: Kind) -> usize {
        self.slots.iter().filter(|s| s.kind == kind).count()
    }

    pub fn union_instance(&self) -> UnionInstance<'_> {
        UnionInstance::new(&self.shape.registry, self.shape.counts.clone())
    }

    pub fn pcs_params(&self, union: &UnionInstance<'_>) -> PcsParams {
        let m = union.dense_m();
        let log_batch_size = embedded_initial_k_or_default(m, self.profile);
        PcsParams {
            m,
            log_inv_rate: self.profile.log_inv_rate(),
            log_batch_size,
            profile: self.profile,
            num_lanes: union.commit_lanes(log_batch_size),
            merkle_hash: HashKind::Blake3,
            zk: false,
        }
    }

    /// The public segment the verifier builds from the public stream words.
    pub fn public_segment(&self, stream: &[u128]) -> Vec<F128> {
        assert_eq!(stream.len(), self.counts.words, "wrong number of stream words");
        self.publics
            .iter()
            .map(|p| match *p {
                Pub::Fixed(v) => v,
                Pub::Stream(i) => f128(stream[i as usize]),
            })
            .collect()
    }

    /// The values of every input wire, in declaration order.
    pub fn inputs(&self, a: &Assignment) -> Vec<F128> {
        self.tape
            .iter()
            .enumerate()
            .map(|(idx, s)| {
                f128(match *s {
                    // The second fixed input is the first MCU's state.
                    Src::Fixed(v) if idx == 1 => a.init_state | u128_of(v),
                    Src::Fixed(v) => u128_of(v),
                    Src::Stream(i) => a.stream[i as usize],
                    Src::Coef { m, w } => a.coef[m as usize][w as usize],
                    Src::Win { m, w } => a.win[m as usize][w as usize],
                    Src::TailWin => a.tail_win,
                    Src::Start(i) => a.start[i as usize],
                })
            })
            .collect()
    }

    /// The online phase: evaluates every gate (panics if a gate's constraints reject).
    pub fn run(&self, a: &Assignment) -> CircuitWitness {
        self.shape.run_filled_deferred(&self.plan, &self.inputs(a), &[])
    }

    /// Every slot's rows (its wired input words), in declaration order.
    pub fn slot_rows(&self, w: &CircuitWitness) -> Vec<Vec<Box<[F128]>>> {
        self.slots.iter().map(|s| w.rows::<BooleanGate>(s.id).to_vec()).collect()
    }

    /// `(slot index in declaration order, row)` of row `r` of a kind.
    pub fn locate(&self, kind: Kind, r: usize) -> (usize, usize) {
        let cap = 1usize << self.nu;
        let first = self.slots.iter().position(|s| s.kind == kind).expect("kind has no slot");
        (first + r / cap, r % cap)
    }

    /// Input word index `name` of a kind's gate.
    pub fn input_index(&self, kind: Kind, name: &str) -> usize {
        let spec = kind.spec(&self.gates);
        spec.inputs.iter().position(|n| n == name).unwrap_or_else(|| panic!("{}: no input {name}", spec.name))
    }

    fn linchecks(&self) -> Vec<&dyn LincheckCircuit> {
        let mut v: Vec<(usize, &dyn LincheckCircuit)> = self
            .slots
            .iter()
            .map(|s| (self.shape.registry_slot(s.id), s.gate.r1cs().csc_lincheck_circuit() as &dyn LincheckCircuit))
            .collect();
        v.sort_by_key(|e| e.0);
        v.into_iter().map(|e| e.1).collect()
    }

    /// Prove from explicit slot rows (declaration order) and an explicit public segment.
    pub fn prove_rows(&self, rows: &[Vec<Box<[F128]>>], public: &[F128]) -> EntropyProof {
        assert_eq!(rows.len(), self.slots.len());
        let union = self.union_instance();
        let pcs = self.pcs_params(&union);
        let mut by_slot: Vec<(usize, UnionSlotProverInput<'_>)> = self
            .slots
            .iter()
            .zip(rows)
            .map(|(s, r)| {
                let gate = &s.gate;
                let r: &[Box<[F128]>] = r;
                (
                    self.shape.registry_slot(s.id),
                    UnionSlotProverInput::in_place(
                        move |dst| gate.pack_into(r, dst),
                        gate.r1cs().csc_lincheck_circuit(),
                    ),
                )
            })
            .collect();
        by_slot.sort_by_key(|e| e.0);
        let inputs = by_slot.into_iter().map(|e| e.1).collect();
        let mut challenger = FsChallenger::new(FIAT_SHAMIR_DOMAIN);
        let (proof, commitment, _) = prove_fast_ligerito_union_circuit(
            &union,
            &self.shape.circuit,
            public,
            &pcs,
            inputs,
            Vec::new(),
            &mut challenger,
        );
        EntropyProof { commitment, proof }
    }

    /// Prove an assignment against its own public stream.
    pub fn prove(&self, a: &Assignment) -> EntropyProof {
        let w = self.run(a);
        self.prove_witness(&w, &self.public_segment(&a.stream))
    }

    /// Prove an evaluated witness against `public`.
    pub fn prove_witness(&self, w: &CircuitWitness, public: &[F128]) -> EntropyProof {
        let union = self.union_instance();
        let pcs = self.pcs_params(&union);
        let mut by_slot: Vec<(usize, UnionSlotProverInput<'_>)> = self
            .slots
            .iter()
            .map(|s| {
                let gate = &s.gate;
                let rows = w.rows::<BooleanGate>(s.id);
                (
                    self.shape.registry_slot(s.id),
                    UnionSlotProverInput::in_place(
                        move |dst| gate.pack_into(rows, dst),
                        gate.r1cs().csc_lincheck_circuit(),
                    ),
                )
            })
            .collect();
        by_slot.sort_by_key(|e| e.0);
        let inputs = by_slot.into_iter().map(|e| e.1).collect();
        let mut challenger = FsChallenger::new(FIAT_SHAMIR_DOMAIN);
        let (proof, commitment, _) = prove_fast_ligerito_union_circuit(
            &union,
            &self.shape.circuit,
            public,
            &pcs,
            inputs,
            Vec::new(),
            &mut challenger,
        );
        EntropyProof { commitment, proof }
    }

    /// Verify a proof against the public stream words.
    pub fn verify(&self, stream: &[u128], proof: &EntropyProof) -> Result<(), FlockVerifyError> {
        let union = self.union_instance();
        let pcs = self.pcs_params(&union);
        let public = self.public_segment(stream);
        let linchecks = self.linchecks();
        let mut challenger = FsChallenger::new(FIAT_SHAMIR_DOMAIN);
        verify_ligerito_union_circuit(
            &union,
            &self.shape.circuit,
            &public,
            &linchecks,
            &proof.commitment,
            &proof.proof,
            &pcs,
            &mut challenger,
        )
        .map(|_| ())
    }

    /// Opening claims of a proof: ring-switched (bit-level) and packed-direct (word-level).
    pub fn opening_claims(&self, proof: &EntropyProof) -> (usize, usize) {
        (
            proof.proof.pcs_open.ring_switches.len(),
            proof.proof.wiring.gather.len() + self.shape.circuit.public_columns().count(),
        )
    }

    /// Size report.
    pub fn report(&self) -> Report {
        let union = self.union_instance();
        let rows = Kind::ALL
            .iter()
            .map(|&k| {
                let spec = k.spec(&self.gates);
                RowReport {
                    kind: k,
                    rows: k.rows(&self.counts),
                    slots: self.slots_of(k),
                    useful_bits: spec.useful_bits,
                    k_log: spec.k_log,
                    constraints: spec.constraints,
                }
            })
            .collect();
        Report {
            nu: self.nu,
            rows,
            dense_words: union.dense_words(),
            dense_m: union.dense_m(),
            m_bool: self.shape.registry.m_bool(),
            bus_ports: self.shape.circuit.bit_bus().map_or(0, |b| b.ports.len()),
        }
    }
}

#[derive(Clone, Debug)]
pub struct RowReport {
    pub kind: Kind,
    pub rows: usize,
    pub slots: usize,
    pub useful_bits: usize,
    pub k_log: usize,
    pub constraints: usize,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub nu: usize,
    pub rows: Vec<RowReport>,
    /// Committed 128-bit words of the dense stack before power-of-two rounding.
    pub dense_words: usize,
    /// `log2` of the committed bits after rounding.
    pub dense_m: usize,
    /// `log2` of the padded boolean domain.
    pub m_bool: usize,
    pub bus_ports: usize,
}

impl Report {
    pub fn useful_bits(&self) -> usize {
        self.rows.iter().map(|r| r.rows * r.useful_bits).sum()
    }
    pub fn constraints(&self) -> usize {
        self.rows.iter().map(|r| r.rows * r.constraints).sum()
    }
}

/// Committed bits by row type, over the whole circuit.
#[derive(Clone, Debug, Default)]
pub struct Breakdown {
    /// The MCU circuit as authored, one row per MCU.
    pub mcu: usize,
    /// Stream rows: `cur`, `prev`, `start` and the constant pin's word.
    pub stream: usize,
    /// The tail row.
    pub tail: usize,
}

impl Breakdown {
    pub fn total(&self) -> usize {
        self.mcu + self.stream + self.tail
    }

    /// From row counts and gate sizes.
    pub fn new(gates: &Gates, counts: &Counts) -> Self {
        Self {
            mcu: counts.mcu * gates.mcu.useful_bits,
            stream: counts.words * gates.stream.useful_bits,
            tail: counts.tail * gates.tail.useful_bits,
        }
    }
}

impl EntropyCircuit {
    pub fn breakdown(&self) -> Breakdown {
        Breakdown::new(&self.gates, &self.counts)
    }
}

/// Wall-clock helper.
pub fn timed<R>(f: impl FnOnce() -> R) -> (R, f64) {
    let t = Instant::now();
    let r = f();
    (r, t.elapsed().as_secs_f64())
}
