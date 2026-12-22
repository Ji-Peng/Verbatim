//! Combinational Boolean circuits in the Flock R1CS DSL for the pixel stages
//! of baseline JPEG decoding: arithmetic gadgets, dequantization, 8x8 `islow`
//! IDCT, fancy chroma upsampling (`h2v1` and `h2v2`), YCbCr-to-RGB colour
//! conversion, and assembled 4:2:0 / 4:2:2 MCU pixel stages.

pub mod arith;
pub mod colour;
pub mod dequant;
pub mod downsample;
pub mod encode_colour;
pub mod fdct;
pub mod idct;
pub mod idct2x2;
pub mod idct4x4;
pub mod mcu;
pub mod mcu_encode;
pub mod quant;
pub mod resize;
pub mod tone;
pub mod upsample;

use flock_core::circuit::boolean::{
    BooleanCircuit, BooleanGate, BooleanGateError, CircuitBuilder, ColumnRole, ColumnSchema,
    ColumnVisitor, CompiledColumns, EvaluationError, LinearExpr, LoweringMode, PhysicalLayout,
    RowKind, Var, WalkError, WalkPlan,
};
use flock_core::r1cs::BlockR1cs;
use flock_core::zerocheck::K_SKIP;

/// A single Boolean wire inside a [`CircuitEnv`].
///
/// Tracks compile-time constants (`0`/`1`), an estimated normalized-support size
/// (used to choose low-support pivots in carry-save majority gates), and an
/// optional canonical single-wire identity `(wire_id, negated)` so duplicate
/// and complementary pairs fold without allocating AND gates.
#[derive(Clone, Copy, Debug)]
pub struct BitExpr {
    kind: BitKind,
    support_est: u32,
    canon: Option<(u32, bool)>,
}

#[derive(Clone, Copy, Debug)]
enum BitKind {
    Const(bool),
    Count,
    Build(LinearExpr),
    Tape(u32),
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum TapeOp {
    Input(u32),
    Not(u32),
    Xor2(u32, u32),
    Xor3(u32, u32, u32),
    XorMany { start: u32, len: u32 },
    And { wit: u32, a: u32, b: u32 },
    Mat { wit: u32, a: u32 },
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum TapeAssert {
    Zero(u32),
    ZeroProd(u32, u32),
}

#[derive(Clone, Debug, Default)]
pub(crate) struct TapeBuf {
    pub ops: Vec<TapeOp>,
    pub xor_terms: Vec<u32>,
    pub asserts: Vec<TapeAssert>,
}

/// Reusable pure combinational sub-circuit template (zero assertions) recorded
/// on fresh non-aliased inputs with fixed `in_support_est`.
#[derive(Clone, Debug)]
pub(crate) struct PureTemplate {
    pub num_inputs: usize,
    pub in_support_est: Vec<u32>,
    pub ops: Vec<TapeOp>,
    pub xor_terms: Vec<u32>,
    pub witness_count: usize,
    pub and_count: usize,
    pub internal_mat_count: usize,
    /// `(tape_node_idx_or_const, support_est, rel_canon_offset_if_any)`
    pub outputs: Vec<(Result<u32, bool>, u32, Option<(u32, bool)>)>,
    pub total_wires: u32,
}

impl BitExpr {
    /// Returns the compile-time Boolean value if this wire is constant.
    #[inline]
    pub const fn as_const(self) -> Option<bool> {
        match self.kind {
            BitKind::Const(v) => Some(v),
            _ => None,
        }
    }

    #[inline]
    pub(crate) const fn support_est(self) -> u32 {
        self.support_est
    }

    #[inline]
    pub(crate) const fn canon(self) -> Option<(u32, bool)> {
        self.canon
    }
}

enum EnvMode<'a> {
    Count,
    Build {
        builder: &'a mut CircuitBuilder,
        witness: &'a [Var],
        cursor: usize,
    },
    Tape(TapeBuf),
}

/// Two-pass or single-pass tape authoring environment over Flock's [`CircuitBuilder`].
pub struct CircuitEnv<'a> {
    mode: EnvMode<'a>,
    next_wire: u32,
    witness_count: usize,
    and_count: usize,
    internal_mat_count: usize,
    constraint_count: usize,
    tape_inputs: u32,
}

impl<'a> CircuitEnv<'a> {
    fn new_count() -> Self {
        Self {
            mode: EnvMode::Count,
            next_wire: 0,
            witness_count: 0,
            and_count: 0,
            internal_mat_count: 0,
            constraint_count: 0,
            tape_inputs: 0,
        }
    }

    fn new_build(builder: &'a mut CircuitBuilder, witness: &'a [Var]) -> Self {
        Self {
            mode: EnvMode::Build {
                builder,
                witness,
                cursor: 0,
            },
            next_wire: 0,
            witness_count: 0,
            and_count: 0,
            internal_mat_count: 0,
            constraint_count: 0,
            tape_inputs: 0,
        }
    }

    pub(crate) fn new_tape(est_ops: usize) -> Self {
        Self {
            mode: EnvMode::Tape(TapeBuf {
                ops: Vec::with_capacity(est_ops),
                xor_terms: Vec::new(),
                asserts: Vec::new(),
            }),
            next_wire: 0,
            witness_count: 0,
            and_count: 0,
            internal_mat_count: 0,
            constraint_count: 0,
            tape_inputs: 0,
        }
    }

    pub(crate) fn from_tape_state(
        tape: TapeBuf,
        next_wire: u32,
        witness_count: usize,
        and_count: usize,
        internal_mat_count: usize,
        constraint_count: usize,
        tape_inputs: u32,
    ) -> Self {
        Self {
            mode: EnvMode::Tape(tape),
            next_wire,
            witness_count,
            and_count,
            internal_mat_count,
            constraint_count,
            tape_inputs,
        }
    }

    pub(crate) fn into_tape_state(self) -> (TapeBuf, u32, usize, usize, usize, usize, u32) {
        let EnvMode::Tape(tape) = self.mode else {
            unreachable!("expected Tape mode");
        };
        (
            tape,
            self.next_wire,
            self.witness_count,
            self.and_count,
            self.internal_mat_count,
            self.constraint_count,
            self.tape_inputs,
        )
    }

    /// Record a pure combinational template on `in_support_est.len()` fresh inputs.
    pub(crate) fn record_pure_template<F>(in_support_est: &[u32], f: F) -> PureTemplate
    where
        F: FnOnce(&mut CircuitEnv<'_>, &[BitExpr]) -> Vec<BitExpr>,
    {
        let mut env = CircuitEnv::new_tape(in_support_est.len() * 8);
        let ins: Vec<BitExpr> = in_support_est
            .iter()
            .map(|&s| {
                let mut b = env.fresh_input(None);
                b.support_est = s;
                b
            })
            .collect();
        let outs = f(&mut env, &ins);
        assert_eq!(env.constraint_count, 0, "pure template must not emit assertions");
        let out_specs = outs
            .into_iter()
            .map(|b| {
                let node = match b.kind {
                    BitKind::Const(c) => Err(c),
                    BitKind::Tape(tid) => Ok(tid),
                    _ => unreachable!(),
                };
                // Internal wires have `wid >= n_in`; input passthroughs have `wid < n_in`.
                let canon = b.canon;
                (node, b.support_est, canon)
            })
            .collect();
        let (tape, next_wire, witness_count, and_count, internal_mat_count, _, _) =
            env.into_tape_state();
        PureTemplate {
            num_inputs: in_support_est.len(),
            in_support_est: in_support_est.to_vec(),
            ops: tape.ops,
            xor_terms: tape.xor_terms,
            witness_count,
            and_count,
            internal_mat_count,
            outputs: out_specs,
            total_wires: next_wire,
        }
    }

    /// Instantiate `tmpl` on `inputs` when running in `Tape` mode (or fall back to
    /// `fallback` in `Count`/`Build` modes or if any input carries a constant or
    /// non-matching support estimate).
    pub(crate) fn stamp_or_run<F>(
        &mut self,
        tmpl: &PureTemplate,
        inputs: &[BitExpr],
        fallback: F,
    ) -> Vec<BitExpr>
    where
        F: FnOnce(&mut Self, &[BitExpr]) -> Vec<BitExpr>,
    {
        assert_eq!(inputs.len(), tmpl.num_inputs);
        let can_stamp = matches!(self.mode, EnvMode::Tape(_))
            && inputs
                .iter()
                .zip(&tmpl.in_support_est)
                .all(|(b, &s)| matches!(b.kind, BitKind::Tape(_)) && b.support_est == s && b.canon.is_some());
        // Ensure pairwise distinct canonical wire ids across inputs so no cross-input
        // cancellation differs from the prototype recording.
        let distinct_canons = can_stamp && {
            let mut prev_ok = true;
            // Fast check: in monotonic left-to-right wiring (RGB bytes, Y/Cb/Cr planes),
            // check adjacent or small hash/sort only if needed.
            let mut ids: Vec<u32> = inputs.iter().map(|b| b.canon.unwrap().0).collect();
            ids.sort_unstable();
            if ids.windows(2).any(|w| w[0] == w[1]) {
                prev_ok = false;
            }
            prev_ok
        };
        if !distinct_canons {
            return fallback(self, inputs);
        }

        let n_in = tmpl.num_inputs;
        let in_tids: Vec<u32> = inputs
            .iter()
            .map(|b| match b.kind {
                BitKind::Tape(t) => t,
                _ => unreachable!(),
            })
            .collect();
        let base_wit = self.witness_count as u32;
        let base_wid = self.next_wire;
        self.next_wire += tmpl.total_wires - n_in as u32;
        self.witness_count += tmpl.witness_count;
        self.and_count += tmpl.and_count;
        self.internal_mat_count += tmpl.internal_mat_count;

        let EnvMode::Tape(tape) = &mut self.mode else {
            unreachable!();
        };
        // Template ops `0..n_in` are `TapeOp::Input(0..n_in)`; ops `n_in..` are internal.
        let base_tid = tape.ops.len() as u32;
        let map_tid = |t: u32| -> u32 {
            if (t as usize) < n_in {
                in_tids[t as usize]
            } else {
                base_tid + (t - n_in as u32)
            }
        };
        tape.ops.reserve(tmpl.ops.len() - n_in);
        for &op in &tmpl.ops[n_in..] {
            let mapped = match op {
                TapeOp::Input(_) => unreachable!("template inputs precede internal ops"),
                TapeOp::Not(a) => TapeOp::Not(map_tid(a)),
                TapeOp::Xor2(a, b) => TapeOp::Xor2(map_tid(a), map_tid(b)),
                TapeOp::Xor3(a, b, c) => TapeOp::Xor3(map_tid(a), map_tid(b), map_tid(c)),
                TapeOp::XorMany { start, len } => {
                    let new_start = tape.xor_terms.len() as u32;
                    let s = start as usize;
                    tape.xor_terms.reserve(len as usize);
                    for &x in &tmpl.xor_terms[s..s + len as usize] {
                        tape.xor_terms.push(map_tid(x));
                    }
                    TapeOp::XorMany {
                        start: new_start,
                        len,
                    }
                }
                TapeOp::And { wit, a, b } => TapeOp::And {
                    wit: base_wit + wit,
                    a: map_tid(a),
                    b: map_tid(b),
                },
                TapeOp::Mat { wit, a } => TapeOp::Mat {
                    wit: base_wit + wit,
                    a: map_tid(a),
                },
            };
            tape.ops.push(mapped);
        }

        tmpl.outputs
            .iter()
            .map(|&(node, support_est, canon)| {
                let kind = match node {
                    Err(c) => BitKind::Const(c),
                    Ok(t) => BitKind::Tape(map_tid(t)),
                };
                let mapped_canon = canon.map(|(wid, neg)| {
                    if (wid as usize) < n_in {
                        let (orig_id, orig_neg) = inputs[wid as usize].canon.unwrap();
                        (orig_id, orig_neg ^ neg)
                    } else {
                        (base_wid + (wid - n_in as u32), neg)
                    }
                });
                BitExpr {
                    kind,
                    support_est,
                    canon: mapped_canon,
                }
            })
            .collect()
    }

    /// Number of AND gates allocated so far.
    #[inline]
    pub const fn and_count(&self) -> usize {
        self.and_count
    }

    /// Number of internal linear materialization rows allocated so far.
    #[inline]
    pub const fn internal_mat_count(&self) -> usize {
        self.internal_mat_count
    }

    /// Number of assertion constraint rows (`RowKind::Constraint`) emitted so far.
    #[inline]
    pub const fn constraint_count(&self) -> usize {
        self.constraint_count
    }

    /// Constant zero wire (0 ANDs).
    #[inline]
    pub const fn zero(&self) -> BitExpr {
        BitExpr {
            kind: BitKind::Const(false),
            support_est: 0,
            canon: None,
        }
    }

    /// Constant one wire (0 ANDs).
    #[inline]
    pub const fn one(&self) -> BitExpr {
        BitExpr {
            kind: BitKind::Const(true),
            support_est: 0,
            canon: None,
        }
    }

    /// Compile-time constant Boolean wire (0 ANDs).
    #[inline]
    pub const fn const_bit(&self, v: bool) -> BitExpr {
        BitExpr {
            kind: BitKind::Const(v),
            support_est: 0,
            canon: None,
        }
    }

    pub(crate) fn fresh_tape_input(&mut self) -> BitExpr {
        self.fresh_input(None)
    }

    fn fresh_input(&mut self, var: Option<Var>) -> BitExpr {
        let wid = self.next_wire;
        self.next_wire += 1;
        let kind = match (&mut self.mode, var) {
            (EnvMode::Count, None) => BitKind::Count,
            (EnvMode::Build { .. }, Some(v)) => BitKind::Build(v.into()),
            (EnvMode::Tape(tape), None) => {
                let idx = self.tape_inputs;
                self.tape_inputs += 1;
                let tid = tape.ops.len() as u32;
                tape.ops.push(TapeOp::Input(idx));
                BitKind::Tape(tid)
            }
            _ => unreachable!("mode and var mismatch"),
        };
        BitExpr {
            kind,
            support_est: 1,
            canon: Some((wid, false)),
        }
    }

    fn to_linear_expr(builder: &CircuitBuilder, bit: BitExpr) -> LinearExpr {
        match bit.kind {
            BitKind::Const(false) => builder.zero(),
            BitKind::Const(true) => builder.one().into(),
            BitKind::Build(e) => e,
            BitKind::Count | BitKind::Tape(_) => unreachable!("cannot lower non-Build wire directly"),
        }
    }

    /// Bitwise negation (free XOR with constant 1).
    pub fn not(&mut self, a: BitExpr) -> BitExpr {
        match a.kind {
            BitKind::Const(v) => self.const_bit(!v),
            BitKind::Count => BitExpr {
                kind: BitKind::Count,
                support_est: a.support_est.saturating_add(1),
                canon: a.canon.map(|(id, neg)| (id, !neg)),
            },
            BitKind::Build(ea) => {
                let expr = match &mut self.mode {
                    EnvMode::Build { builder, .. } => builder.xor2(builder.one(), ea),
                    _ => unreachable!(),
                };
                BitExpr {
                    kind: BitKind::Build(expr),
                    support_est: a.support_est.saturating_add(1),
                    canon: a.canon.map(|(id, neg)| (id, !neg)),
                }
            }
            BitKind::Tape(ta) => {
                let EnvMode::Tape(tape) = &mut self.mode else {
                    unreachable!();
                };
                let tid = tape.ops.len() as u32;
                tape.ops.push(TapeOp::Not(ta));
                BitExpr {
                    kind: BitKind::Tape(tid),
                    support_est: a.support_est.saturating_add(1),
                    canon: a.canon.map(|(id, neg)| (id, !neg)),
                }
            }
        }
    }

    /// Two-input XOR (0 ANDs).
    pub fn xor2(&mut self, a: BitExpr, b: BitExpr) -> BitExpr {
        if let Some(va) = a.as_const() {
            return if va { self.not(b) } else { b };
        }
        if let Some(vb) = b.as_const() {
            return if vb { self.not(a) } else { a };
        }
        if let (Some((id1, n1)), Some((id2, n2))) = (a.canon, b.canon)
            && id1 == id2 {
                return self.const_bit(n1 != n2);
            }
        let support_est = a.support_est.saturating_add(b.support_est);
        match (&mut self.mode, a.kind, b.kind) {
            (EnvMode::Count, BitKind::Count, BitKind::Count) => BitExpr {
                kind: BitKind::Count,
                support_est,
                canon: None,
            },
            (EnvMode::Build { builder, .. }, BitKind::Build(ea), BitKind::Build(eb)) => {
                let expr = builder.xor2(ea, eb);
                BitExpr {
                    kind: BitKind::Build(expr),
                    support_est,
                    canon: None,
                }
            }
            (EnvMode::Tape(tape), BitKind::Tape(ta), BitKind::Tape(tb)) => {
                let tid = tape.ops.len() as u32;
                tape.ops.push(TapeOp::Xor2(ta, tb));
                BitExpr {
                    kind: BitKind::Tape(tid),
                    support_est,
                    canon: None,
                }
            }
            _ => unreachable!("mode mismatch in xor2"),
        }
    }

    /// Three-input XOR (0 ANDs), folding constants and duplicate pairs.
    pub fn xor3(&mut self, a: BitExpr, b: BitExpr, c: BitExpr) -> BitExpr {
        if a.as_const().is_some() || b.as_const().is_some() || c.as_const().is_some() {
            let ab = self.xor2(a, b);
            return self.xor2(ab, c);
        }
        if let (Some((i1, _)), Some((i2, _))) = (a.canon, b.canon)
            && i1 == i2 {
                let ab = self.xor2(a, b);
                return self.xor2(ab, c);
            }
        if let (Some((i1, _)), Some((i3, _))) = (a.canon, c.canon)
            && i1 == i3 {
                let ac = self.xor2(a, c);
                return self.xor2(ac, b);
            }
        if let (Some((i2, _)), Some((i3, _))) = (b.canon, c.canon)
            && i2 == i3 {
                let bc = self.xor2(b, c);
                return self.xor2(a, bc);
            }
        let support_est = a
            .support_est
            .saturating_add(b.support_est)
            .saturating_add(c.support_est);
        match (&mut self.mode, a.kind, b.kind, c.kind) {
            (EnvMode::Count, BitKind::Count, BitKind::Count, BitKind::Count) => BitExpr {
                kind: BitKind::Count,
                support_est,
                canon: None,
            },
            (
                EnvMode::Build { builder, .. },
                BitKind::Build(ea),
                BitKind::Build(eb),
                BitKind::Build(ec),
            ) => {
                let expr = builder.xor3(ea, eb, ec);
                BitExpr {
                    kind: BitKind::Build(expr),
                    support_est,
                    canon: None,
                }
            }
            (
                EnvMode::Tape(tape),
                BitKind::Tape(ta),
                BitKind::Tape(tb),
                BitKind::Tape(tc),
            ) => {
                let tid = tape.ops.len() as u32;
                tape.ops.push(TapeOp::Xor3(ta, tb, tc));
                BitExpr {
                    kind: BitKind::Tape(tid),
                    support_est,
                    canon: None,
                }
            }
            _ => unreachable!("mode mismatch in xor3"),
        }
    }

    /// Multi-input XOR (0 ANDs).
    pub fn xor_many(&mut self, bits: &[BitExpr]) -> BitExpr {
        let mut const_parity = false;
        let mut dyn_bits: Vec<BitExpr> = Vec::with_capacity(bits.len());
        for &bit in bits {
            if let Some(v) = bit.as_const() {
                const_parity ^= v;
            } else {
                dyn_bits.push(bit);
            }
        }
        // Cancel identical/negated canonical pairs.
        let mut reduced: Vec<BitExpr> = Vec::with_capacity(dyn_bits.len());
        for bit in dyn_bits {
            if let Some((id, neg)) = bit.canon
                && let Some(pos) = reduced
                    .iter()
                    .position(|other| other.canon.is_some_and(|(oid, _)| oid == id))
                {
                    let (_, other_neg) = reduced.swap_remove(pos).canon.unwrap();
                    const_parity ^= neg != other_neg;
                    continue;
                }
            reduced.push(bit);
        }
        let acc = match reduced.len() {
            0 => return self.const_bit(const_parity),
            1 => reduced[0],
            2 => self.xor2(reduced[0], reduced[1]),
            3 => self.xor3(reduced[0], reduced[1], reduced[2]),
            _ => {
                let support_est = reduced
                    .iter()
                    .fold(0u32, |s, b| s.saturating_add(b.support_est));
                match &mut self.mode {
                    EnvMode::Count => BitExpr {
                        kind: BitKind::Count,
                        support_est,
                        canon: None,
                    },
                    EnvMode::Build { builder, .. } => {
                        let exprs: Vec<LinearExpr> = reduced
                            .iter()
                            .map(|&b| Self::to_linear_expr(builder, b))
                            .collect();
                        let expr = builder.xor(exprs);
                        BitExpr {
                            kind: BitKind::Build(expr),
                            support_est,
                            canon: None,
                        }
                    }
                    EnvMode::Tape(tape) => {
                        let start = tape.xor_terms.len() as u32;
                        let len = reduced.len() as u32;
                        for &b in &reduced {
                            let BitKind::Tape(t) = b.kind else {
                                unreachable!();
                            };
                            tape.xor_terms.push(t);
                        }
                        let tid = tape.ops.len() as u32;
                        tape.ops.push(TapeOp::XorMany { start, len });
                        BitExpr {
                            kind: BitKind::Tape(tid),
                            support_est,
                            canon: None,
                        }
                    }
                }
            }
        };
        if const_parity { self.not(acc) } else { acc }
    }

    /// Two-input AND gate (1 witness bit and 1 quadratic constraint unless constant/duplicate).
    pub fn and(&mut self, a: BitExpr, b: BitExpr) -> BitExpr {
        match (a.as_const(), b.as_const()) {
            (Some(false), _) | (_, Some(false)) => return self.zero(),
            (Some(true), _) => return b,
            (_, Some(true)) => return a,
            (None, None) => {}
        }
        if let (Some((id1, n1)), Some((id2, n2))) = (a.canon, b.canon)
            && id1 == id2 {
                return if n1 == n2 { a } else { self.zero() };
            }
        let wid = self.next_wire;
        self.next_wire += 1;
        let wit_idx = self.witness_count as u32;
        self.witness_count += 1;
        self.and_count += 1;
        match (&mut self.mode, a.kind, b.kind) {
            (EnvMode::Count, BitKind::Count, BitKind::Count) => BitExpr {
                kind: BitKind::Count,
                support_est: 1,
                canon: Some((wid, false)),
            },
            (
                EnvMode::Build {
                    builder,
                    witness,
                    cursor,
                },
                BitKind::Build(ea),
                BitKind::Build(eb),
            ) => {
                let var = witness[*cursor];
                *cursor += 1;
                builder.define_and(var, ea, eb);
                BitExpr {
                    kind: BitKind::Build(var.into()),
                    support_est: 1,
                    canon: Some((wid, false)),
                }
            }
            (EnvMode::Tape(tape), BitKind::Tape(ta), BitKind::Tape(tb)) => {
                let tid = tape.ops.len() as u32;
                tape.ops.push(TapeOp::And {
                    wit: wit_idx,
                    a: ta,
                    b: tb,
                });
                BitExpr {
                    kind: BitKind::Tape(tid),
                    support_est: 1,
                    canon: Some((wid, false)),
                }
            }
            _ => unreachable!("mode mismatch in and"),
        }
    }

    /// Two-input OR gate (`~(~a & ~b)`, 1 AND unless constant/duplicate).
    pub fn or(&mut self, a: BitExpr, b: BitExpr) -> BitExpr {
        match (a.as_const(), b.as_const()) {
            (Some(true), _) | (_, Some(true)) => return self.one(),
            (Some(false), _) => return b,
            (_, Some(false)) => return a,
            (None, None) => {}
        }
        if let (Some((id1, n1)), Some((id2, n2))) = (a.canon, b.canon)
            && id1 == id2 {
                return if n1 == n2 { a } else { self.one() };
            }
        let na = self.not(a);
        let nb = self.not(b);
        let prod = self.and(na, nb);
        self.not(prod)
    }

    /// Balanced OR-reduction of a slice of wires (`k - 1` ANDs for `k` dynamic wires).
    pub fn or_many(&mut self, bits: &[BitExpr]) -> BitExpr {
        let mut cur: Vec<BitExpr> = Vec::with_capacity(bits.len());
        for &b in bits {
            match b.as_const() {
                Some(true) => return self.one(),
                Some(false) => {}
                None => cur.push(b),
            }
        }
        if cur.is_empty() {
            return self.zero();
        }
        while cur.len() > 1 {
            let mut next = Vec::with_capacity(cur.len().div_ceil(2));
            let mut i = 0;
            while i + 1 < cur.len() {
                next.push(self.or(cur[i], cur[i + 1]));
                i += 2;
            }
            if i < cur.len() {
                next.push(cur[i]);
            }
            cur = next;
        }
        cur[0]
    }

    /// 2-to-1 multiplexer: returns `if_true` when `sel == 1`, `if_false` when `sel == 0`.
    /// Costs 1 AND gate: `if_false ^ (sel & (if_true ^ if_false))`.
    pub fn mux(&mut self, sel: BitExpr, if_true: BitExpr, if_false: BitExpr) -> BitExpr {
        let diff = self.xor2(if_true, if_false);
        let masked = self.and(sel, diff);
        self.xor2(if_false, masked)
    }

    /// Materialize a virtual XOR expression into a linear witness bit (`RowKind::Materialize`,
    /// 0 AND gates) to cap normalized support sizes across stage boundaries.
    pub fn materialize_bit(&mut self, a: BitExpr) -> BitExpr {
        if a.as_const().is_some() {
            return a;
        }
        if a.support_est <= 1 && matches!(a.canon, Some((_, false))) {
            return a;
        }
        let wid = self.next_wire;
        self.next_wire += 1;
        let wit_idx = self.witness_count as u32;
        self.witness_count += 1;
        self.internal_mat_count += 1;
        match (&mut self.mode, a.kind) {
            (EnvMode::Count, BitKind::Count) => BitExpr {
                kind: BitKind::Count,
                support_est: 1,
                canon: Some((wid, false)),
            },
            (
                EnvMode::Build {
                    builder,
                    witness,
                    cursor,
                },
                BitKind::Build(ea),
            ) => {
                let var = witness[*cursor];
                *cursor += 1;
                builder.define_linear(var, ea);
                BitExpr {
                    kind: BitKind::Build(var.into()),
                    support_est: 1,
                    canon: Some((wid, false)),
                }
            }
            (EnvMode::Tape(tape), BitKind::Tape(ta)) => {
                let tid = tape.ops.len() as u32;
                tape.ops.push(TapeOp::Mat {
                    wit: wit_idx,
                    a: ta,
                });
                BitExpr {
                    kind: BitKind::Tape(tid),
                    support_est: 1,
                    canon: Some((wid, false)),
                }
            }
            _ => unreachable!("mode mismatch in materialize_bit"),
        }
    }

    /// Materialize every bit of a slice if its estimated support exceeds `threshold`.
    pub fn materialize_if_heavy(&mut self, bits: &mut [BitExpr], threshold: u32) {
        for bit in bits.iter_mut() {
            if bit.support_est > threshold {
                *bit = self.materialize_bit(*bit);
            }
        }
    }

    /// Assert `a == 0` via a Flock `RowKind::Constraint` row.
    ///
    /// A compile-time constant `0` is a no-op; any dynamic wire (or constant `1`) emits
    /// one assertion row, which lowers under `RequireIdentityC` to 1 AND + 2 auxiliary bits.
    pub fn assert_zero(&mut self, a: BitExpr) {
        if a.as_const() == Some(false) {
            return;
        }
        self.constraint_count += 1;
        match &mut self.mode {
            EnvMode::Count => {}
            EnvMode::Build { builder, .. } => {
                let expr = Self::to_linear_expr(builder, a);
                builder.assert_zero(expr);
            }
            EnvMode::Tape(tape) => {
                let t = match a.kind {
                    BitKind::Const(true) => u32::MAX,
                    BitKind::Tape(ta) => ta,
                    _ => unreachable!(),
                };
                tape.asserts.push(TapeAssert::Zero(t));
            }
        }
    }

    /// Assert `a & b == 0` via a Flock `RowKind::Constraint` row.
    pub fn assert_zero_product(&mut self, a: BitExpr, b: BitExpr) {
        match (a.as_const(), b.as_const()) {
            (Some(false), _) | (_, Some(false)) => return,
            (Some(true), _) => {
                self.assert_zero(b);
                return;
            }
            (_, Some(true)) => {
                self.assert_zero(a);
                return;
            }
            (None, None) => {}
        }
        if let (Some((i1, n1)), Some((i2, n2))) = (a.canon, b.canon)
            && i1 == i2 {
                if n1 != n2 {
                    return;
                }
                self.assert_zero(a);
                return;
            }
        self.constraint_count += 1;
        match &mut self.mode {
            EnvMode::Count => {}
            EnvMode::Build { builder, .. } => {
                let ea = Self::to_linear_expr(builder, a);
                let eb = Self::to_linear_expr(builder, b);
                builder.assert_zero_product(ea, eb);
            }
            EnvMode::Tape(tape) => {
                let (BitKind::Tape(ta), BitKind::Tape(tb)) = (a.kind, b.kind) else {
                    unreachable!();
                };
                tape.asserts.push(TapeAssert::ZeroProd(ta, tb));
            }
        }
    }
}

/// Column schema for a compiled combinational circuit.
#[derive(Clone, Debug)]
pub struct FlatSchema {
    pub num_inputs: usize,
    pub num_witness: usize,
    pub num_outputs: usize,
    pub aligned_128: bool,
}

/// Resolved column handles for [`FlatSchema`].
pub struct FlatCols<T> {
    pub inputs: Vec<T>,
    pub witness: Vec<T>,
    pub outputs: Vec<T>,
    pub pad_inputs: Vec<T>,
    pub pad_outputs: Vec<T>,
}

impl ColumnSchema for FlatSchema {
    type Cols<T> = FlatCols<T>;

    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> FlatCols<V::Value> {
        if self.aligned_128 {
            let n_in_words = self.num_inputs.div_ceil(128).max(1);
            let mut all_in = Vec::with_capacity(n_in_words * 128);
            for w in 0..n_in_words {
                let word = v.word_aligned::<128>(&format!("in_{w}"), ColumnRole::Input, 128);
                all_in.extend(word);
            }
            let pad_inputs = all_in.split_off(self.num_inputs);

            let witness = if self.num_witness > 0 {
                v.bits("wit", ColumnRole::Witness, self.num_witness, 1)
            } else {
                Vec::new()
            };

            let n_out_words = self.num_outputs.div_ceil(128).max(1);
            let mut all_out = Vec::with_capacity(n_out_words * 128);
            for w in 0..n_out_words {
                let word = v.word_aligned::<128>(&format!("out_{w}"), ColumnRole::Output, 128);
                all_out.extend(word);
            }
            let pad_outputs = all_out.split_off(self.num_outputs);

            FlatCols {
                inputs: all_in,
                witness,
                outputs: all_out,
                pad_inputs,
                pad_outputs,
            }
        } else {
            let inputs = if self.num_inputs > 0 {
                v.bits("in", ColumnRole::Input, self.num_inputs, 1)
            } else {
                Vec::new()
            };
            let witness = if self.num_witness > 0 {
                v.bits("wit", ColumnRole::Witness, self.num_witness, 1)
            } else {
                Vec::new()
            };
            let outputs = if self.num_outputs > 0 {
                v.bits("out", ColumnRole::Output, self.num_outputs, 1)
            } else {
                Vec::new()
            };
            FlatCols {
                inputs,
                witness,
                outputs,
                pad_inputs: Vec::new(),
                pad_outputs: Vec::new(),
            }
        }
    }
}

/// Exact constraint and witness metrics of a compiled circuit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CircuitStats {
    /// Number of nonlinear AND constraints (`RowKind::And`).
    pub and_constraints: usize,
    /// Total linear materialization rows (`RowKind::Materialize`), including outputs and internal breaks.
    pub materialize_rows: usize,
    /// Internal cascade-breaking linear materialization rows (subset of `materialize_rows`).
    pub internal_mat_rows: usize,
    /// Number of input bits (`RowKind::Input`).
    pub input_bits: usize,
    /// Number of semantic output bits.
    pub output_bits: usize,
    /// Total materialized witness bits (`BooleanCircuit::value_count()`, including ONE).
    pub witness_bits: usize,
    /// Physical useful bits after layout placement (`PhysicalLayout::useful_bits()`).
    pub useful_bits: usize,
    /// Smallest `k_log >= 7` with `2^k_log >= useful_bits`.
    pub k_log: usize,
    /// Total nonzeros across all normalized expression supports.
    pub support_terms: usize,
}

/// A compiled combinational circuit artifact with cached layout and bit-sliced walk plan.
pub struct CompiledCircuit {
    compiled: CompiledColumns<FlatSchema>,
    layout: PhysicalLayout,
    plan: WalkPlan,
    output_positions: Vec<usize>,
    num_inputs: usize,
    num_outputs: usize,
    aligned_128: bool,
    authored_and_constraints: usize,
    assertion_rows: usize,
    stats: CircuitStats,
}

impl CompiledCircuit {
    /// Compile a combinational circuit function taking `num_inputs` wires and returning output wires.
    ///
    /// Uses unaligned compact columns (`aligned_128 = false`) for exact minimal witness counts.
    pub fn compile<F>(num_inputs: usize, build_fn: F) -> Self
    where
        F: Fn(&mut CircuitEnv<'_>, &[BitExpr]) -> Vec<BitExpr>,
    {
        Self::compile_with_alignment(num_inputs, false, build_fn)
    }

    /// Compile with 128-bit aligned input/output columns suitable for [`BooleanGate::new`].
    pub fn compile_aligned<F>(num_inputs: usize, build_fn: F) -> Self
    where
        F: Fn(&mut CircuitEnv<'_>, &[BitExpr]) -> Vec<BitExpr>,
    {
        Self::compile_with_alignment(num_inputs, true, build_fn)
    }

    fn compile_with_alignment<F>(num_inputs: usize, aligned_128: bool, build_fn: F) -> Self
    where
        F: Fn(&mut CircuitEnv<'_>, &[BitExpr]) -> Vec<BitExpr>,
    {
        // Pass 1: exact witness count.
        let mut count_env = CircuitEnv::new_count();
        let dummy_in: Vec<BitExpr> = (0..num_inputs).map(|_| count_env.fresh_input(None)).collect();
        let dummy_out = build_fn(&mut count_env, &dummy_in);
        let num_outputs = dummy_out.len();
        let num_witness = count_env.witness_count;
        let expected_and = count_env.and_count;
        let expected_internal_mat = count_env.internal_mat_count;
        let expected_constraints = count_env.constraint_count;

        let schema = FlatSchema {
            num_inputs,
            num_witness,
            num_outputs,
            aligned_128,
        };

        // Pass 2: compile into Flock's CircuitBuilder.
        let compiled = CircuitBuilder::compile(schema, |builder, cols| {
            let mut env = CircuitEnv::new_build(builder, &cols.witness);
            let in_wires: Vec<BitExpr> = cols
                .inputs
                .iter()
                .map(|&v| env.fresh_input(Some(v)))
                .collect();
            let out_wires = build_fn(&mut env, &in_wires);
            assert_eq!(out_wires.len(), num_outputs, "output count changed across passes");
            assert_eq!(env.and_count, expected_and, "AND count changed across passes");
            assert_eq!(
                env.internal_mat_count, expected_internal_mat,
                "internal materialization count changed across passes"
            );
            assert_eq!(
                env.constraint_count, expected_constraints,
                "constraint count changed across passes"
            );
            let cursor = match &env.mode {
                EnvMode::Build { cursor, .. } => *cursor,
                _ => unreachable!(),
            };
            assert_eq!(cursor, cols.witness.len(), "witness count mismatch across passes");
            drop(env);

            for (&out_var, out_bit) in cols.outputs.iter().zip(out_wires) {
                let expr = CircuitEnv::to_linear_expr(builder, out_bit);
                builder.define_linear(out_var, expr);
            }
            for &pad_var in &cols.pad_outputs {
                builder.define_linear(pad_var, builder.zero());
            }
        });

        let circuit = compiled.circuit();
        let resolved_cols = compiled.columns();

        let mut authored_and = 0usize;
        let mut materialize_rows = 0usize;
        let mut input_rows = 0usize;
        let mut assertion_rows = 0usize;
        for row in circuit.rows() {
            match row.kind() {
                RowKind::And => authored_and += 1,
                RowKind::Materialize => materialize_rows += 1,
                RowKind::Input => input_rows += 1,
                RowKind::Constraint => assertion_rows += 1,
                RowKind::One => {}
            }
        }
        assert_eq!(authored_and, expected_and);
        assert_eq!(assertion_rows, expected_constraints);

        let (layout, plan, output_positions, stats) = if assertion_rows == 0 {
            let layout = circuit.layout().expect("valid automatic Boolean layout");
            let plan = circuit
                .walk_plan_with_layout(&layout)
                .expect("valid walk plan");
            let output_positions: Vec<usize> = resolved_cols
                .outputs
                .iter()
                .map(|&vid| layout.value_position(vid).expect("mapped output value"))
                .collect();
            let useful_bits = layout.useful_bits();
            let k_log = (useful_bits.next_power_of_two().trailing_zeros() as usize).max(7);
            let stats = CircuitStats {
                and_constraints: authored_and,
                materialize_rows,
                internal_mat_rows: expected_internal_mat,
                input_bits: input_rows,
                output_bits: num_outputs,
                witness_bits: circuit.value_count(),
                useful_bits,
                k_log,
                support_terms: circuit.normalized_support_terms(),
            };
            (layout, plan, output_positions, stats)
        } else {
            let lowered = circuit
                .lower(LoweringMode::RequireIdentityC)
                .expect("identity-C lowering must succeed");
            assert!(lowered.c_is_identity(), "lowered circuit must have C = I");
            let layout = lowered.layout().clone();
            let plan = lowered.walk_plan().expect("valid lowered walk plan");
            let output_positions: Vec<usize> = resolved_cols
                .outputs
                .iter()
                .map(|&vid| {
                    let mapped = lowered.mapped_value(vid).expect("mapped output id");
                    layout.value_position(mapped).expect("mapped output position")
                })
                .collect();
            let lowered_ands = lowered
                .rows()
                .iter()
                .filter(|r| r.kind() == RowKind::And)
                .count();
            assert_eq!(lowered_ands, authored_and + assertion_rows);
            let useful_bits = layout.useful_bits();
            let k_log = (useful_bits.next_power_of_two().trailing_zeros() as usize).max(7);
            let stats = CircuitStats {
                and_constraints: lowered_ands,
                materialize_rows,
                internal_mat_rows: expected_internal_mat,
                input_bits: input_rows,
                output_bits: num_outputs,
                witness_bits: lowered.value_count(),
                useful_bits,
                k_log,
                support_terms: lowered.normalized_support_terms(),
            };
            (layout, plan, output_positions, stats)
        };

        Self {
            compiled,
            layout,
            plan,
            output_positions,
            num_inputs,
            num_outputs,
            aligned_128,
            authored_and_constraints: authored_and,
            assertion_rows,
            stats,
        }
    }

    pub fn circuit(&self) -> &BooleanCircuit {
        self.compiled.circuit()
    }

    pub fn layout(&self) -> &PhysicalLayout {
        &self.layout
    }

    pub fn walk_plan(&self) -> &WalkPlan {
        &self.plan
    }

    pub const fn stats(&self) -> CircuitStats {
        self.stats
    }

    /// Number of `RowKind::And` gates authored before `RequireIdentityC` lowering.
    pub const fn authored_and_constraints(&self) -> usize {
        self.authored_and_constraints
    }

    /// Number of `RowKind::Constraint` assertion rows authored.
    pub const fn assertion_rows(&self) -> usize {
        self.assertion_rows
    }

    pub const fn num_inputs(&self) -> usize {
        self.num_inputs
    }

    pub const fn num_outputs(&self) -> usize {
        self.num_outputs
    }

    /// Fallible evaluation of one input vector via Flock's native reference evaluator.
    ///
    /// Returns `Err(EvaluationError::UnsatisfiedRow(_))` if any assertion fails.
    pub fn try_eval_one(&self, inputs: &[bool]) -> Result<Vec<bool>, EvaluationError> {
        assert_eq!(inputs.len(), self.num_inputs);
        let total_in = self.circuit().inputs().len();
        let mut padded = Vec::with_capacity(total_in);
        padded.extend_from_slice(inputs);
        padded.resize(total_in, false);
        let logical = self.circuit().evaluate(&padded)?;
        let resolved = self.compiled.columns();
        Ok(resolved
            .outputs
            .iter()
            .map(|vid| logical[vid.index()])
            .collect())
    }

    /// Evaluate one input vector via Flock's native reference evaluator and return output bits.
    pub fn eval_one(&self, inputs: &[bool]) -> Vec<bool> {
        self.try_eval_one(inputs)
            .expect("combinational circuit evaluation must succeed")
    }

    /// Fallible bit-sliced evaluation of up to 64 input vectors in parallel.
    pub fn try_eval_batch_64(&self, input_lanes: &[u64], live: u64) -> Result<Vec<u64>, WalkError> {
        assert_eq!(input_lanes.len(), self.num_inputs);
        let total_in = self.circuit().inputs().len();
        let mut padded = Vec::with_capacity(total_in);
        padded.extend_from_slice(input_lanes);
        padded.resize(total_in, 0);
        let mut z = Vec::new();
        let mut a_z = Vec::new();
        let mut b_z = Vec::new();
        self.plan
            .forward_sliced_compact(&padded, live, &mut z, &mut a_z, &mut b_z)?;
        Ok(self.output_positions.iter().map(|&pos| z[pos] & live).collect())
    }

    /// Evaluate up to 64 input vectors in parallel via Flock's bit-sliced [`WalkPlan::forward_sliced_compact`].
    ///
    /// `input_lanes[i]` packs input bit `i` across up to 64 lanes (bit `r` = lane `r`).
    /// Returns output bit lanes of length `num_outputs`.
    pub fn eval_batch_64(&self, input_lanes: &[u64], live: u64) -> Vec<u64> {
        self.try_eval_batch_64(input_lanes, live)
            .expect("bit-sliced walk evaluation must succeed")
    }

    /// Lower the circuit with `LoweringMode::RequireIdentityC`, build a 1-block [`BlockR1cs`],
    /// verify `c0_is_identity()` and [`BlockR1cs::satisfies`] on the physical witness, and
    /// confirm that corrupting a witness bit makes `satisfies` reject.
    pub fn verify_r1cs_satisfiability(&self, inputs: &[bool]) {
        assert_eq!(inputs.len(), self.num_inputs);
        let total_in = self.circuit().inputs().len();
        let mut padded = Vec::with_capacity(total_in);
        padded.extend_from_slice(inputs);
        padded.resize(total_in, false);

        let lowered = self
            .circuit()
            .lower(LoweringMode::RequireIdentityC)
            .expect("identity-C lowering must succeed");
        assert!(lowered.c_is_identity(), "lowered circuit must have C = I");
        assert_eq!(
            lowered.auxiliaries().len(),
            self.assertion_rows,
            "auxiliary count must equal assertion row count"
        );

        let k_log = self.stats.k_log;
        let r1cs: BlockR1cs = lowered
            .to_block_r1cs(k_log, K_SKIP, 0)
            .expect("BlockR1cs lowering must succeed");
        assert!(r1cs.c0_is_identity(), "BlockR1cs must have C_0 = I");

        let witness = if self.assertion_rows == 0 {
            self.circuit()
                .evaluate_r1cs_with_layout(&padded, k_log, &self.layout)
                .expect("physical witness generation must succeed")
        } else {
            let logical = lowered
                .evaluate(&padded)
                .expect("lowered evaluation must succeed on honest witness");
            let mut physical = vec![false; 1usize << k_log];
            for (&pos, &bit) in lowered.layout().value_positions().iter().zip(&logical) {
                physical[pos] = bit;
            }
            physical
        };
        assert!(
            r1cs.satisfies(&witness),
            "BlockR1cs::satisfies failed on honest witness"
        );

        // Verify that corrupting an output bit (or the first assertion product / ONE bit
        // when the circuit has 0 outputs) violates R1CS.
        let corrupt_pos = self.output_positions.first().copied().unwrap_or_else(|| {
            lowered
                .auxiliaries()
                .first()
                .and_then(|aux| lowered.layout().value_position(aux.product))
                .unwrap_or(lowered.layout().value_positions()[0])
        });
        let mut bad = witness.clone();
        bad[corrupt_pos] ^= true;
        assert!(
            !r1cs.satisfies(&bad),
            "corrupted witness bit unexpectedly satisfied BlockR1cs"
        );
    }

    /// Verify that an invalid input assignment (e.g., off-by-one quantization quotient)
    /// is rejected by both `try_eval_one`, lowered evaluation, and Flock's [`BlockR1cs::satisfies`].
    pub fn verify_r1cs_rejects(&self, bad_inputs: &[bool]) {
        assert_eq!(bad_inputs.len(), self.num_inputs);
        assert!(
            self.assertion_rows > 0,
            "verify_r1cs_rejects requires a circuit with at least one assertion"
        );
        assert!(
            matches!(
                self.try_eval_one(bad_inputs),
                Err(EvaluationError::UnsatisfiedRow(_))
            ),
            "invalid inputs unexpectedly passed try_eval_one"
        );

        let total_in = self.circuit().inputs().len();
        let mut padded = Vec::with_capacity(total_in);
        padded.extend_from_slice(bad_inputs);
        padded.resize(total_in, false);

        let lowered = self
            .circuit()
            .lower(LoweringMode::RequireIdentityC)
            .expect("identity-C lowering must succeed");
        assert!(
            matches!(
                lowered.evaluate(&padded),
                Err(EvaluationError::UnsatisfiedRow(_))
            ),
            "invalid inputs unexpectedly passed lowered.evaluate"
        );

        let k_log = self.stats.k_log;
        let r1cs: BlockR1cs = lowered
            .to_block_r1cs(k_log, K_SKIP, 0)
            .expect("BlockR1cs lowering must succeed");

        // Propagate every definitional row deterministically so only assertion rows can fail,
        // and verify BlockR1cs::satisfies rejects for both cancellation bit polarities.
        let mut logical = vec![false; lowered.value_count()];
        logical[lowered.one().index()] = true;
        for (vid, &b) in lowered.inputs().iter().zip(&padded) {
            logical[vid.index()] = b;
        }
        let eval_expr = |root_id: flock_core::circuit::boolean::LinearExprId, vals: &[bool]| -> bool {
            let mut acc = false;
            let mut stack = vec![root_id];
            while let Some(id) = stack.pop() {
                match lowered.expression(id).expect("valid expr") {
                    flock_core::circuit::boolean::ExpressionNode::Zero => {}
                    flock_core::circuit::boolean::ExpressionNode::Value(v) => acc ^= vals[v.index()],
                    flock_core::circuit::boolean::ExpressionNode::Xor(terms) => {
                        stack.extend_from_slice(terms);
                    }
                }
            }
            acc
        };
        for row in lowered.rows() {
            match row.kind() {
                RowKind::One | RowKind::Input | RowKind::Constraint => {}
                RowKind::And => {
                    let v = eval_expr(row.lhs(), &logical) & eval_expr(row.rhs(), &logical);
                    logical[row.defined_value().unwrap().index()] = v;
                }
                RowKind::Materialize => {
                    let v = eval_expr(row.lhs(), &logical);
                    logical[row.defined_value().unwrap().index()] = v;
                }
            }
        }
        for cancel_val in [false, true] {
            for aux in lowered.auxiliaries() {
                logical[aux.cancellation.index()] = cancel_val;
            }
            let mut physical = vec![false; 1usize << k_log];
            for (&pos, &bit) in lowered.layout().value_positions().iter().zip(&logical) {
                physical[pos] = bit;
            }
            assert!(
                !r1cs.satisfies(&physical),
                "invalid inputs unexpectedly satisfied BlockR1cs (cancel={cancel_val})"
            );
        }
    }

    /// Wrap an aligned circuit (`compile_aligned`) as a Flock [`BooleanGate`].
    pub fn to_boolean_gate(&self, name: &str, nu: usize) -> Result<BooleanGate, BooleanGateError> {
        assert!(
            self.aligned_128,
            "to_boolean_gate requires a circuit compiled with compile_aligned"
        );
        let n_in_words = self.num_inputs.div_ceil(128).max(1);
        let n_out_words = self.num_outputs.div_ceil(128).max(1);
        let in_names: Vec<String> = (0..n_in_words).map(|w| format!("in_{w}")).collect();
        let out_names: Vec<String> = (0..n_out_words).map(|w| format!("out_{w}")).collect();
        let in_refs: Vec<&str> = in_names.iter().map(String::as_str).collect();
        let out_refs: Vec<&str> = out_names.iter().map(String::as_str).collect();
        BooleanGate::new(name, self.circuit(), &in_refs, &out_refs, nu)
    }
}

/// Helper: pack a signed `bits`-wide two's-complement integer into `dst` (little-endian).
pub fn push_signed_bits(dst: &mut Vec<bool>, val: i64, bits: usize) {
    for b in 0..bits {
        dst.push(((val >> b) & 1) != 0);
    }
}

/// Helper: pack an unsigned `bits`-wide integer into `dst` (little-endian).
pub fn push_unsigned_bits(dst: &mut Vec<bool>, val: u64, bits: usize) {
    for b in 0..bits {
        dst.push(((val >> b) & 1) != 0);
    }
}

/// Helper: read a signed two's-complement integer from little-endian bits.
pub fn read_signed_bits(bits: &[bool]) -> i64 {
    let w = bits.len();
    assert!((1..=64).contains(&w));
    let mut u = 0u64;
    for (i, &b) in bits.iter().enumerate() {
        if b {
            u |= 1u64 << i;
        }
    }
    if w < 64 && bits[w - 1] {
        u |= !0u64 << w;
    }
    u as i64
}

/// Helper: read an unsigned integer from little-endian bits.
pub fn read_unsigned_bits(bits: &[bool]) -> u64 {
    assert!(bits.len() <= 64);
    let mut u = 0u64;
    for (i, &b) in bits.iter().enumerate() {
        if b {
            u |= 1u64 << i;
        }
    }
    u
}

/// Helper: pack up to 64 signed integers into bit-sliced `u64` lanes (one lane per bit).
pub fn push_signed_lanes(dst: &mut Vec<u64>, vals: &[i64], bits: usize) {
    assert!(vals.len() <= 64);
    for b in 0..bits {
        let mut lane = 0u64;
        for (idx, &v) in vals.iter().enumerate() {
            if ((v >> b) & 1) != 0 {
                lane |= 1u64 << idx;
            }
        }
        dst.push(lane);
    }
}

/// Helper: pack up to 64 unsigned integers into bit-sliced `u64` lanes.
pub fn push_unsigned_lanes(dst: &mut Vec<u64>, vals: &[u64], bits: usize) {
    assert!(vals.len() <= 64);
    for b in 0..bits {
        let mut lane = 0u64;
        for (idx, &v) in vals.iter().enumerate() {
            if ((v >> b) & 1) != 0 {
                lane |= 1u64 << idx;
            }
        }
        dst.push(lane);
    }
}

/// Helper: unpack one lane `lane_idx` as an unsigned integer from little-endian bit lanes.
pub fn read_unsigned_lane(lanes: &[u64], lane_idx: usize) -> u64 {
    let mut u = 0u64;
    for (b, &w) in lanes.iter().enumerate() {
        if ((w >> lane_idx) & 1) != 0 {
            u |= 1u64 << b;
        }
    }
    u
}

/// Helper: unpack one lane `lane_idx` as a signed two's-complement integer from bit lanes.
pub fn read_signed_lane(lanes: &[u64], lane_idx: usize) -> i64 {
    let w = lanes.len();
    let mut u = read_unsigned_lane(lanes, lane_idx);
    if w < 64 && ((lanes[w - 1] >> lane_idx) & 1) != 0 {
        u |= !0u64 << w;
    }
    u as i64
}
