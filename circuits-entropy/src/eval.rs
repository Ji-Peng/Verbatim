//! Bit-sliced evaluation and checking of a compiled Boolean circuit.
//!
//! The Flock DSL evaluates one instance at a time and only checks the rows it does not itself
//! define. Testing a whole camera file needs two more things: speed (tens of thousands of
//! instances) and the ability to check an arbitrary, possibly malicious, full assignment
//! against every row. [`Program`] flattens the compiled rows into index lists and evaluates
//! 64 instances at once, one per bit of a `u64` lane word. It also extracts the selector-gated
//! interaction tuples so that multiset equalities can be computed directly.

use flock_core::circuit::boolean::{
    BooleanCircuit, InteractionDirection, LoweringMode, RowKind, ValueId,
};

/// Number of instances evaluated together.
pub const LANES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    One,
    Input,
    And,
    Materialize,
    Constraint,
}

#[derive(Clone, Debug)]
struct FlatRow {
    kind: Kind,
    lhs: (u32, u32),
    rhs: (u32, u32),
    result: (u32, u32),
    defined: u32,
}

/// One selector-gated interaction, with its message flattened to value indices.
#[derive(Clone, Debug)]
pub struct FlatInteraction {
    pub channel: String,
    pub send: bool,
    pub selector: u32,
    /// Message bits in field order, each field little-endian as declared.
    pub bits: Vec<u32>,
    /// Width of each field, to check that both sides of a channel agree.
    pub field_widths: Vec<usize>,
}

/// A flattened circuit, evaluated on 64 lanes at a time.
pub struct Program {
    rows: Vec<FlatRow>,
    pool: Vec<u32>,
    pub n_values: usize,
    pub interactions: Vec<FlatInteraction>,
}

/// Counts of the authored and the lowered relation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub inputs: usize,
    pub ands: usize,
    pub materialized: usize,
    pub assertions: usize,
    /// Values of the authored circuit (including the constant one).
    pub values: usize,
}

impl Stats {
    /// Nonlinear constraints: AND definitions plus product assertions.
    pub fn constraints(&self) -> usize {
        self.ands + self.assertions
    }

    /// Committed bits of the identity-C lowering: every value has one row, and every
    /// assertion adds a product bit and a free cancellation bit.
    pub fn witness_bits(&self) -> usize {
        self.values + 2 * self.assertions
    }

    pub fn add(&mut self, o: &Stats) {
        self.inputs += o.inputs;
        self.ands += o.ands;
        self.materialized += o.materialized;
        self.assertions += o.assertions;
        self.values += o.values;
    }
}

impl Program {
    pub fn new(circuit: &BooleanCircuit) -> Self {
        let mut pool = Vec::new();
        let mut push = |id| -> (u32, u32) {
            let start = pool.len() as u32;
            for v in circuit.support(id).expect("expression of this circuit") {
                pool.push(v.index() as u32);
            }
            (start, pool.len() as u32)
        };
        let rows = circuit
            .rows()
            .iter()
            .map(|row| FlatRow {
                kind: match row.kind() {
                    RowKind::One => Kind::One,
                    RowKind::Input => Kind::Input,
                    RowKind::And => Kind::And,
                    RowKind::Materialize => Kind::Materialize,
                    RowKind::Constraint => Kind::Constraint,
                },
                lhs: push(row.lhs()),
                rhs: push(row.rhs()),
                result: push(row.result()),
                defined: row.defined_value().map_or(u32::MAX, |v| v.index() as u32),
            })
            .collect();
        let interactions = circuit
            .interactions()
            .iter()
            .map(|it| FlatInteraction {
                channel: it.channel().to_string(),
                send: it.direction() == InteractionDirection::Send,
                selector: it.selector().index() as u32,
                bits: it
                    .message()
                    .iter()
                    .flat_map(|f| f.values().iter().map(|v| v.index() as u32))
                    .collect(),
                field_widths: it.message().iter().map(|f| f.values().len()).collect(),
            })
            .collect();
        Self {
            rows,
            pool,
            n_values: circuit.value_count(),
            interactions,
        }
    }

    /// A zeroed lane assignment with the constant-one value set on every lane.
    pub fn blank(&self) -> Vec<u64> {
        let mut v = vec![0u64; self.n_values];
        v[0] = u64::MAX;
        v
    }

    #[inline]
    fn lin(&self, values: &[u64], (a, b): (u32, u32)) -> u64 {
        let mut acc = 0u64;
        for &i in &self.pool[a as usize..b as usize] {
            acc ^= values[i as usize];
        }
        acc
    }

    /// Derive every defined value from the inputs already written into `values`, then return
    /// the lanes on which some general constraint row fails, with the first failing row index
    /// per lane.
    pub fn run(&self, values: &mut [u64]) -> Failures {
        let mut f = Failures::default();
        for (idx, row) in self.rows.iter().enumerate() {
            match row.kind {
                Kind::One | Kind::Input => {}
                Kind::And => {
                    values[row.defined as usize] =
                        self.lin(values, row.lhs) & self.lin(values, row.rhs);
                }
                Kind::Materialize => {
                    values[row.defined as usize] = self.lin(values, row.lhs);
                }
                Kind::Constraint => {
                    let bad = (self.lin(values, row.lhs) & self.lin(values, row.rhs))
                        ^ self.lin(values, row.result);
                    f.note(bad, idx);
                }
            }
        }
        f
    }

    /// Check every row of an arbitrary full assignment, including definitional rows.
    pub fn check(&self, values: &[u64]) -> Failures {
        let mut f = Failures::default();
        for (idx, row) in self.rows.iter().enumerate() {
            let bad = match row.kind {
                Kind::One => !values[row.defined as usize],
                Kind::Input => 0,
                Kind::And => {
                    (self.lin(values, row.lhs) & self.lin(values, row.rhs))
                        ^ values[row.defined as usize]
                }
                Kind::Materialize => self.lin(values, row.lhs) ^ values[row.defined as usize],
                Kind::Constraint => {
                    (self.lin(values, row.lhs) & self.lin(values, row.rhs))
                        ^ self.lin(values, row.result)
                }
            };
            f.note(bad, idx);
        }
        f
    }

    /// Evaluate in order, but after defining value `forced` replace it by `forced_value` on the
    /// given lanes; later values are derived from the replaced one. This models a prover that
    /// sets one internal witness bit to a value of its choice and computes the rest honestly.
    pub fn run_forcing(&self, values: &mut [u64], forced: u32, lanes: u64) {
        for row in &self.rows {
            match row.kind {
                Kind::One | Kind::Input => {}
                Kind::And => {
                    values[row.defined as usize] =
                        self.lin(values, row.lhs) & self.lin(values, row.rhs);
                }
                Kind::Materialize => {
                    values[row.defined as usize] = self.lin(values, row.lhs);
                }
                Kind::Constraint => {}
            }
            if row.defined == forced {
                values[forced as usize] ^= lanes;
            }
        }
    }

    /// Append, for every lane in `lanes` and every interaction on `channel` whose selector is
    /// set, the packed message to `out`. Messages are at most 128 bits.
    pub fn tuples(&self, values: &[u64], lanes: u64, channel: &str, send: bool, out: &mut Vec<u128>) {
        for it in self.interactions.iter().filter(|i| i.channel == channel && i.send == send) {
            let sel = values[it.selector as usize] & lanes;
            if sel == 0 {
                continue;
            }
            for lane in 0..LANES {
                if sel >> lane & 1 == 1 {
                    let mut t = 0u128;
                    for (b, &v) in it.bits.iter().enumerate() {
                        t |= ((values[v as usize] >> lane & 1) as u128) << b;
                    }
                    out.push(t);
                }
            }
        }
    }

    /// Field widths of every interaction on a channel (all must agree for a sound bus).
    pub fn channel_widths(&self, channel: &str) -> Vec<Vec<usize>> {
        let mut w: Vec<Vec<usize>> = self
            .interactions
            .iter()
            .filter(|i| i.channel == channel)
            .map(|i| i.field_widths.clone())
            .collect();
        w.dedup();
        w
    }
}

/// Lanes on which some row failed, and the first failing row of each.
#[derive(Clone, Debug, Default)]
pub struct Failures {
    pub lanes: u64,
    pub first_row: Vec<(usize, usize)>,
}

impl Failures {
    fn note(&mut self, bad: u64, row: usize) {
        let new = bad & !self.lanes;
        if new != 0 {
            for lane in 0..LANES {
                if new >> lane & 1 == 1 {
                    self.first_row.push((lane, row));
                }
            }
            self.lanes |= new;
        }
    }

    pub fn any(&self, lanes: u64) -> bool {
        self.lanes & lanes != 0
    }
}

/// Write one bit of a lane assignment.
#[inline]
pub fn set(values: &mut [u64], v: ValueId, lane: usize, bit: bool) {
    let w = &mut values[v.index()];
    *w = (*w & !(1u64 << lane)) | ((bit as u64) << lane);
}

#[inline]
pub fn get(values: &[u64], v: ValueId, lane: usize) -> bool {
    values[v.index()] >> lane & 1 == 1
}

/// Write the low `bits.len()` bits of `x` little-endian.
pub fn set_uint(values: &mut [u64], bits: &[ValueId], lane: usize, x: u64) {
    for (i, &b) in bits.iter().enumerate() {
        set(values, b, lane, x >> i & 1 == 1);
    }
}

pub fn get_uint(values: &[u64], bits: &[ValueId], lane: usize) -> u64 {
    bits.iter()
        .enumerate()
        .fold(0, |acc, (i, &b)| acc | (get(values, b, lane) as u64) << i)
}

/// Count rows by kind over the whole circuit.
pub fn stats(circuit: &BooleanCircuit) -> Stats {
    stats_rows(circuit, 0..circuit.row_count())
}

/// Count rows by kind over a range of row indices (in creation order).
pub fn stats_rows(circuit: &BooleanCircuit, range: std::ops::Range<usize>) -> Stats {
    let mut s = Stats::default();
    for row in &circuit.rows()[range] {
        match row.kind() {
            RowKind::One => s.values += 1,
            RowKind::Input => {
                s.inputs += 1;
                s.values += 1
            }
            RowKind::And => {
                s.ands += 1;
                s.values += 1
            }
            RowKind::Materialize => {
                s.materialized += 1;
                s.values += 1
            }
            RowKind::Constraint => s.assertions += 1,
        }
    }
    s
}

/// Rows and committed bits (with alignment gaps) of the identity-C lowering Flock proves.
pub fn lowered_size(circuit: &BooleanCircuit) -> (usize, usize) {
    let lowered = circuit
        .lower(LoweringMode::RequireIdentityC)
        .expect("identity-C lowering");
    assert!(lowered.c_is_identity());
    (lowered.rows().len(), lowered.layout().useful_bits())
}
