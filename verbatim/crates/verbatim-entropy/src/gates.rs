//! The gate types of the entropy proof, each a compiled Boolean circuit wrapped as a Flock
//! [`BooleanGate`], and the bit-bus ports their rows carry.
//!
//! A tuple is one field element: the 28-bit position at coordinates 0..28 (see
//! [`position_coordinate`]) and the 27-bit window at coordinates 28..55. Every port is gated
//! by a selector bit.
//!
//! - [`mcu_gate`]: one MCU, the `circuits_entropy` token circuit. Each coefficient slot sends
//!   `(end offset, window)` when its emit bit is 1; the fields are the slot's committed end
//!   offset and window bits.
//! - [`tail_gate`]: the final-byte padding pseudo-token; sends one tuple when it emits.
//! - [`stream_gate`]: one 128-bit word of the destuffed stream with the previous word. Bit
//!   position `q` receives `(128 i + q, the 27 stream bits before it)` when start bit `q` is 1.
//!   The position is public: a constant per port and a row tag. The window is a bit-field of
//!   the word and its predecessor.

use std::sync::Arc;

use circuits_entropy::eval::{Stats, stats};
use circuits_entropy::stream::TailCircuit;
use circuits_entropy::tables::ScanTables;
use circuits_entropy::token::{McuSchema, OFF_BITS, TOKEN_CHANNEL, WIN_BITS};
use flock_core::circuit::bitbus::{BitTerm, monomial};
use flock_core::circuit::boolean::{
    BooleanCircuit, BooleanGate, CircuitBuilder, ColumnRole, ColumnSchema, ColumnVisitor,
    InteractionDirection, LoweredCircuit, LoweringMode, ValueId, Var,
};
use flock_core::circuit::bus::RowTag;
use flock_field::F128;

use crate::native::{self, Native};

/// Bits of a position that index the bit inside a 128-bit stream word.
pub const POS_LO_BITS: usize = 7;

/// The tuple coordinate of position bit `t`: the word index (bits 7..28) comes first, at
/// coordinates 0..21, where a row tag puts it; the bit index (bits 0..7) follows at 21..28.
pub const fn position_coordinate(t: usize) -> u32 {
    (if t >= POS_LO_BITS { t - POS_LO_BITS } else { OFF_BITS - POS_LO_BITS + t }) as u32
}

/// The tuple coordinate of window bit `p`.
pub const fn window_coordinate(p: usize) -> u32 {
    (OFF_BITS + p) as u32
}

/// A compiled circuit, its wired column names, and its size.
#[derive(Clone)]
pub struct GateSpec {
    pub name: String,
    pub circuit: Arc<BooleanCircuit>,
    pub lowered: Arc<LoweredCircuit>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    /// Bits a row of the lowered relation uses (`useful_bits`).
    pub useful_bits: usize,
    /// `log2` of the row block, `max(7, ceil(log2(useful_bits)))`.
    pub k_log: usize,
    /// Nonlinear rows of the authored circuit (ANDs plus assertions).
    pub constraints: usize,
    /// Native evaluation of the wired outputs for the online phase, if any.
    pub native: Option<Native>,
}

/// One bus port of a gate, in block bit positions.
#[derive(Clone, Debug)]
pub struct Port {
    pub selector: u32,
    pub term: BitTerm,
}

impl GateSpec {
    pub fn new(name: &str, circuit: &BooleanCircuit, outputs: &[&str]) -> Self {
        Self::from_circuit(name, circuit.clone(), outputs)
    }

    /// Build a [`GateSpec`] by consuming `circuit` in place into [`LoweredCircuit`],
    /// avoiding deep copies of large expression and row arenas.
    pub fn from_circuit(name: &str, circuit: BooleanCircuit, outputs: &[&str]) -> Self {
        let inputs = circuit
            .schema()
            .iter()
            .filter(|c| c.role == ColumnRole::Input)
            .map(|c| c.name.clone())
            .collect();
        let s: Stats = flock_core::setup_prof::stage("stats", || stats(&circuit));
        let (shell, lowered) = circuit
            .into_lowered_gate(LoweringMode::RequireIdentityC)
            .expect("identity-C lowering");
        assert!(lowered.c_is_identity());
        let useful_bits = lowered.layout().useful_bits();
        let k_log = (useful_bits.next_power_of_two().trailing_zeros() as usize).max(7);
        Self {
            name: name.into(),
            circuit: Arc::new(shell),
            lowered: Arc::new(lowered),
            inputs,
            outputs: outputs.iter().map(|s| s.to_string()).collect(),
            useful_bits,
            k_log,
            constraints: s.constraints(),
            native: None,
        }
    }

    pub fn with_native(mut self, native: Native) -> Self {
        self.native = Some(native);
        self
    }

    pub fn n_inputs(&self) -> usize {
        self.inputs.len()
    }

    /// Index of a wired word in the gate's io schema (inputs, then outputs).
    pub fn io_index(&self, name: &str) -> usize {
        self.inputs
            .iter()
            .chain(&self.outputs)
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("{}: no wired word {name}", self.name))
    }

    /// The Flock gate type for a registry of row capacity `2^nu`, with its
    /// structural [`WalkPlan`] warmed for prover use.
    pub fn gate(&self, nu: usize) -> BooleanGate {
        let gate = self.gate_unwarmed(nu);
        gate.warm_walk_plan();
        gate
    }

    /// Build the [`BooleanGate`] from the already-lowered circuit without
    /// eagerly compiling its structural [`WalkPlan`], so verifier-only setups
    /// skip walk compilation and prover setups can overlap it with CSC build.
    pub fn gate_unwarmed(&self, nu: usize) -> BooleanGate {
        let inputs: Vec<&str> = self.inputs.iter().map(String::as_str).collect();
        let outputs: Vec<&str> = self.outputs.iter().map(String::as_str).collect();
        let gate = BooleanGate::from_lowered(
            &self.name,
            &self.circuit,
            self.lowered.clone(),
            &inputs,
            &outputs,
            nu,
        )
        .unwrap_or_else(|e| panic!("{}: not a Flock gate: {e:?}", self.name))
        .with_zeroed_linear_words();
        let gate = match &self.native {
            Some(f) => {
                let f = f.clone();
                gate.with_native(move |i, o| f(i, o))
            }
            None => gate,
        };
        assert_eq!(gate.k_log(), self.k_log, "{}: k_log differs from the lowered layout", self.name);
        gate
    }

    /// The sending ports of the circuit's token-channel interactions, in declaration order:
    /// the selector is the interaction's selector bit, the tuple its `end` and `window`
    /// fields at their coordinates.
    pub fn token_ports(&self, gate: &BooleanGate) -> Vec<Port> {
        let at = |v: ValueId| {
            gate.bit_position(v).unwrap_or_else(|| panic!("{}: an interaction bit is not committed", self.name))
        };
        self.circuit
            .interactions()
            .iter()
            .filter(|i| i.channel() == TOKEN_CHANNEL)
            .map(|i| {
                assert_eq!(i.direction(), InteractionDirection::Send, "{}: token receiver", self.name);
                let [end, window] = i.message() else { panic!("{}: token tuple shape", self.name) };
                assert_eq!((end.values().len(), window.values().len()), (OFF_BITS, WIN_BITS));
                let bits = end
                    .values()
                    .iter()
                    .enumerate()
                    .map(|(t, &v)| (at(v), monomial(position_coordinate(t))))
                    .chain(
                        window.values().iter().enumerate().map(|(p, &v)| (at(v), monomial(window_coordinate(p)))),
                    );
                Port { selector: at(i.selector()), term: BitTerm::linear(bits) }
            })
            .collect()
    }
}

/// One MCU of the given block components. Wired inputs: `ctl`, `state_in`, then per block
/// its coefficient and window words. Wired output: `state_out`.
pub fn mcu_gate(components: &[usize]) -> GateSpec {
    let schema = McuSchema::new(components.to_vec(), ScanTables::annex_k());
    let sc = schema.clone();
    let mut tally = circuits_entropy::token::Tally::default();
    let compiled = CircuitBuilder::compile_gate(schema, |b, cols| {
        circuits_entropy::token::eval_mcu(&sc, b, cols, &mut tally)
    });
    GateSpec::from_circuit("entropy.mcu", compiled.into_circuit(), &["state_out"])
        .with_native(native::mcu(components.to_vec(), ScanTables::annex_k()))
}

/// The tail. Wired inputs: `fin`, `win`, `total`.
pub fn tail_gate() -> GateSpec {
    let c = TailCircuit::build();
    GateSpec::from_circuit("entropy.tail", c.compiled.into_circuit(), &[])
}

struct StreamSchema;

/// The stream gate's columns.
#[derive(Clone)]
pub struct StreamCols<T> {
    pub cur: Vec<T>,
    pub prev: Vec<T>,
    pub start: Vec<T>,
}

impl ColumnSchema for StreamSchema {
    type Cols<T> = StreamCols<T>;
    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> StreamCols<V::Value> {
        StreamCols {
            cur: v.bits("cur", ColumnRole::Input, 128, 128),
            prev: v.bits("prev", ColumnRole::Input, 128, 128),
            start: v.bits("start", ColumnRole::Input, 128, 128),
        }
    }
}

/// One stream word: inputs `cur` (stream bits `[128 i, 128 i + 128)`, bit `t` is stream bit
/// `128 i + t`), `prev` (the previous word) and `start` (one flag per bit position). It has no
/// constraints: every tuple field is a committed bit or public.
pub fn stream_gate() -> (GateSpec, StreamCols<ValueId>) {
    let (circuit, cols) =
        CircuitBuilder::compile_gate(StreamSchema, |_: &mut CircuitBuilder, _: &StreamCols<Var>| {})
            .into_parts();
    let spec = GateSpec::from_circuit("entropy.stream", circuit, &[]).with_native(native::none());
    (spec, cols)
}

/// The receiving port of bit position `q` in the stream words of one slot, whose row `j` is
/// stream word `first_word + j`: selector `start_q`, position `128 (first_word + j) + q`,
/// window bit `p` = stream bit `position - 1 - p`, read from `cur` or, before its first bit,
/// from `prev`.
pub fn stream_port(gate: &BooleanGate, cols: &StreamCols<ValueId>, q: usize, first_word: usize) -> Port {
    let at = |v: ValueId| gate.bit_position(v).expect("a stream bit is committed");
    let window = (0..WIN_BITS).map(|p| {
        let rel = q as isize - 1 - p as isize;
        let bit = if rel >= 0 { cols.cur[rel as usize] } else { cols.prev[(128 + rel) as usize] };
        (at(bit), monomial(window_coordinate(p)))
    });
    let bit_index = (0..POS_LO_BITS)
        .filter(|t| q >> t & 1 == 1)
        .fold(F128::ZERO, |acc, t| acc + monomial(position_coordinate(t)));
    Port {
        selector: at(cols.start[q]),
        term: BitTerm::linear(window)
            .plus(bit_index)
            .with_row(RowTag { offset: first_word as u64, div: 1, modulo: 0 }),
    }
}

/// All gate specs of a circuit.
#[derive(Clone)]
pub struct Gates {
    pub mcu: GateSpec,
    pub tail: GateSpec,
    pub stream: GateSpec,
    pub stream_cols: StreamCols<ValueId>,
}

impl Gates {
    pub fn new(components: &[usize]) -> Self {
        let (stream, stream_cols) = stream_gate();
        Self { mcu: mcu_gate(components), tail: tail_gate(), stream, stream_cols }
    }

    /// Token tuples an MCU row can send: one per coefficient slot.
    pub fn mcu_slots(&self) -> usize {
        self.mcu.circuit.interactions().iter().filter(|i| i.channel() == TOKEN_CHANNEL).count()
    }
}
