//! Compact forward and transposed circuit walks.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fmt;

use super::lowering::relation::RelationRef;
use crate::field::F128;
use crate::lincheck::LincheckCircuit;

use super::{
    BooleanCircuit, CircuitId, ExpressionNode, LayoutError, LinearExprId, PhysicalLayout, RowId,
    RowKind, ValueId,
};

mod forward;
mod packed;
mod sliced;

pub use forward::ForwardTrace;
pub(crate) use sliced::{KernelSite, SlicedProgram};

/// A compiled, layout-specific structural circuit walk.
///
/// The plan owns no witness data and can therefore be shared by prover and
/// verifier code. Virtual XOR results use preallocated, reusable temporary
/// slots; materialized values remain boundaries in both directions.
#[derive(Clone, Debug)]
pub struct WalkPlan {
    circuit: CircuitId,
    actions: Vec<Action>,
    xor_terms: Vec<Source>,
    input_positions: Vec<usize>,
    initialized_zero_positions: Vec<usize>,
    one_position: usize,
    useful_bits: usize,
    c_is_identity: bool,
    occupied_positions: Vec<usize>,
    expression_fanout: Vec<usize>,
    stats: WalkStats,
    /// The flat instruction stream of [`Self::forward_sliced_compact`],
    /// built on first use.
    sliced: std::sync::OnceLock<sliced::SlicedProgram>,
}

/// Capacity-bound lincheck view of a structural [`WalkPlan`].
pub struct WalkLincheckCircuit<'a> {
    plan: &'a WalkPlan,
    n_cols: usize,
}

/// Structural cost and temporary-memory bounds for a [`WalkPlan`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkStats {
    /// XOR nodes retained by the compiled plan.
    pub xor_nodes: usize,
    /// Authored XOR term edges plus the three expression edges of each row.
    pub structural_edges: usize,
    /// Number of compact forward/reverse actions.
    pub actions: usize,
    /// Reusable slots needed for all simultaneously live virtual values.
    pub max_live_temporaries: usize,
    /// Bytes occupied by action records and XOR-term payloads, excluding
    /// allocator metadata and spare vector capacity.
    pub action_bytes: usize,
    /// Bytes occupied by the boxed XOR-term payloads within `action_bytes`.
    pub xor_term_bytes: usize,
    /// One boxed term allocation is currently retained per XOR action.
    pub xor_term_allocations: usize,
}

/// A forward or transposed walk request that does not match its compiled plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WalkError {
    InputCount {
        expected: usize,
        actual: usize,
    },
    InvalidKLog(usize),
    Capacity {
        required: usize,
        actual: usize,
    },
    UnsatisfiedRow(RowId),
    WeightCount {
        a: usize,
        b: usize,
        c: usize,
    },
    InvalidTransposeSize(usize),
    BatchSizeOverflow {
        blocks: usize,
        block_capacity: usize,
    },
    BatchCount {
        capacity: usize,
        actual: usize,
    },
    PackedKLog(usize),
    InvalidBatchLog(usize),
    PackedDestinationLength {
        expected: usize,
        z: usize,
        a: usize,
        b: usize,
    },
    UnsatisfiedBatchRow {
        block: usize,
        row: RowId,
    },
    IdentityCRequired,
}

impl fmt::Display for WalkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputCount { expected, actual } => {
                write!(f, "expected {expected} inputs, received {actual}")
            }
            Self::InvalidKLog(k_log) => write!(f, "2^{k_log} does not fit in usize"),
            Self::Capacity { required, actual } => write!(
                f,
                "walk needs capacity {required}, but capacity is {actual}"
            ),
            Self::UnsatisfiedRow(row) => {
                write!(f, "general constraint row {} is not satisfied", row.index())
            }
            Self::WeightCount { a, b, c } => write!(
                f,
                "transpose weights must have one common length (A={a}, B={b}, C={c})"
            ),
            Self::InvalidTransposeSize(size) => {
                write!(f, "transpose weight count {size} is not a power of two")
            }
            Self::BatchSizeOverflow {
                blocks,
                block_capacity,
            } => write!(
                f,
                "{blocks} blocks of {block_capacity} bits exceed the addressable buffer size"
            ),
            Self::BatchCount { capacity, actual } => write!(
                f,
                "batch supplies {actual} blocks, but its capacity is {capacity}"
            ),
            Self::PackedKLog(k_log) => {
                write!(f, "packed forward execution needs k_log >= 7, got {k_log}")
            }
            Self::InvalidBatchLog(n_blocks_log) => {
                write!(f, "2^{n_blocks_log} batch rows do not fit in usize")
            }
            Self::PackedDestinationLength { expected, z, a, b } => write!(
                f,
                "packed destinations must each have {expected} words (z={z}, A={a}, B={b})"
            ),
            Self::UnsatisfiedBatchRow { block, row } => write!(
                f,
                "general constraint row {} is not satisfied in block {block}",
                row.index()
            ),
            Self::IdentityCRequired => {
                f.write_str("identity-C walk requested for a non-identity C relation")
            }
        }
    }
}

impl std::error::Error for WalkError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Zero,
    Value(usize),
    Temporary(usize),
}

#[derive(Clone, Debug)]
enum Action {
    Xor {
        output: usize,
        start: u32,
        len: u32,
    },
    Row {
        id: RowId,
        physical_row: usize,
        kind: RowKind,
        lhs: Source,
        rhs: Source,
        result: Source,
        output: Option<usize>,
    },
}

#[derive(Clone, Copy, Debug)]
enum RawAction {
    Xor(LinearExprId),
    Row(usize),
}

impl BooleanCircuit {
    /// Compile a structural walk with automatic aligned placement.
    pub fn walk_plan(&self) -> Result<WalkPlan, LayoutError> {
        WalkPlan::compile(&self.relation(), &self.layout()?, [])
    }

    /// Compile a structural walk for an explicit physical layout.
    pub fn walk_plan_with_layout(&self, layout: &PhysicalLayout) -> Result<WalkPlan, LayoutError> {
        WalkPlan::compile(&self.relation(), layout, [])
    }
}

impl WalkPlan {
    #[inline]
    fn xor_slice(&self, start: u32, len: u32) -> &[Source] {
        let s = start as usize;
        &self.xor_terms[s..s + len as usize]
    }

    /// Derive an isomorphic [`WalkPlan`] when a contiguous slice `[old_lo, old_hi)`
    /// of input word `[word_start, word_end)` is shifted by `delta` within the
    /// same 128-bit input word (leaving all `RowKind::Input` tautologies intact).
    pub(crate) fn retarget_input_slice(
        &self,
        word_start: usize,
        word_end: usize,
        old_lo: usize,
        old_hi: usize,
        delta: isize,
    ) -> Self {
        let remap = |s: Source| -> Source {
            match s {
                Source::Value(p) if p >= old_lo && p < old_hi => {
                    Source::Value((p as isize + delta) as usize)
                }
                other => other,
            }
        };
        let actions = self
            .actions
            .iter()
            .map(|a| match *a {
                Action::Xor { output, start, len } => Action::Xor { output, start, len },
                Action::Row {
                    id,
                    physical_row,
                    kind,
                    lhs,
                    rhs,
                    result,
                    output,
                } => {
                    if physical_row >= word_start && physical_row < word_end && kind == RowKind::Input {
                        Action::Row {
                            id,
                            physical_row,
                            kind,
                            lhs,
                            rhs,
                            result,
                            output,
                        }
                    } else {
                        Action::Row {
                            id,
                            physical_row,
                            kind,
                            lhs: remap(lhs),
                            rhs: remap(rhs),
                            result: remap(result),
                            output,
                        }
                    }
                }
            })
            .collect();
        let xor_terms = self.xor_terms.iter().map(|&s| remap(s)).collect();
        Self {
            circuit: self.circuit,
            actions,
            xor_terms,
            input_positions: self.input_positions.clone(),
            initialized_zero_positions: self.initialized_zero_positions.clone(),
            one_position: self.one_position,
            useful_bits: self.useful_bits,
            c_is_identity: self.c_is_identity,
            occupied_positions: self.occupied_positions.clone(),
            expression_fanout: self.expression_fanout.clone(),
            stats: self.stats,
            sliced: std::sync::OnceLock::new(),
        }
    }

    pub(super) fn compile(
        circuit: &RelationRef<'_>,
        layout: &PhysicalLayout,
        initialized_zero_values: impl IntoIterator<Item = ValueId>,
    ) -> Result<Self, LayoutError> {
        layout.validate_relation(circuit)?;
        Self::compile_validated(circuit, layout, initialized_zero_values)
    }

    pub(super) fn compile_validated(
        circuit: &RelationRef<'_>,
        layout: &PhysicalLayout,
        initialized_zero_values: impl IntoIterator<Item = ValueId>,
    ) -> Result<Self, LayoutError> {
        let initialized_zero_positions = initialized_zero_values
            .into_iter()
            .map(|value| {
                layout
                    .value_position(value)
                    .ok_or(LayoutError::WrongCircuit)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut raw_actions = Vec::with_capacity(circuit.rows.len() * 2);
        let mut scheduled = vec![false; circuit.expressions.len()];
        let mut dfs_stack = Vec::with_capacity(64);
        for (row_index, row) in circuit.rows.iter().enumerate() {
            for expression in [row.lhs, row.rhs, row.result] {
                schedule_expression(
                    circuit,
                    expression,
                    &mut scheduled,
                    &mut raw_actions,
                    &mut dfs_stack,
                );
            }
            raw_actions.push(RawAction::Row(row_index));
        }

        let mut fanout = vec![0usize; circuit.expressions.len()];
        let mut last_use = vec![u32::MAX; circuit.expressions.len()];
        let mut total_xor_edges = 0usize;
        for (action_index, action) in raw_actions.iter().enumerate() {
            let a_idx = action_index as u32;
            match *action {
                RawAction::Xor(expr_id) => {
                    let ExpressionNode::Xor(terms) = &circuit.expressions[expr_id.index].node else {
                        unreachable!()
                    };
                    total_xor_edges += terms.len();
                    for &term in terms {
                        fanout[term.index] += 1;
                        last_use[term.index] = a_idx;
                    }
                }
                RawAction::Row(row_index) => {
                    let row = &circuit.rows[row_index];
                    for expression in [row.lhs, row.rhs, row.result] {
                        fanout[expression.index] += 1;
                        last_use[expression.index] = a_idx;
                    }
                }
            }
        }

        let mut expression_slots = vec![u32::MAX; circuit.expressions.len()];
        let mut free_slots = BinaryHeap::<Reverse<usize>>::new();
        let mut slot_count = 0usize;
        let mut live_temporaries = 0usize;
        let mut max_live_temporaries = 0usize;
        let mut actions = Vec::with_capacity(raw_actions.len());
        let mut xor_terms = Vec::with_capacity(total_xor_edges);
        let mut xor_nodes = 0usize;
        let mut released_scratch: Vec<usize> = Vec::with_capacity(16);

        for (action_index, raw) in raw_actions.into_iter().enumerate() {
            let a_idx = action_index as u32;
            match raw {
                RawAction::Xor(expression) => {
                    let ExpressionNode::Xor(terms) = &circuit.expressions[expression.index].node
                    else {
                        unreachable!()
                    };
                    let start = u32::try_from(xor_terms.len()).expect("walk xor terms fit in u32");
                    let len = u32::try_from(terms.len()).expect("walk xor arity fits in u32");
                    for &term in terms {
                        xor_terms.push(source(circuit, layout, &expression_slots, term));
                    }
                    // Sources are captured first. The action folds them into a
                    // local value before writing, so its output may reuse a
                    // source slot whose last use is this action.
                    release_last_uses(
                        a_idx,
                        terms,
                        &last_use,
                        &expression_slots,
                        &mut free_slots,
                        &mut live_temporaries,
                        &mut released_scratch,
                    );
                    let output = if let Some(Reverse(slot)) = free_slots.pop() {
                        slot
                    } else {
                        let slot = slot_count;
                        slot_count += 1;
                        slot
                    };
                    expression_slots[expression.index] = output as u32;
                    live_temporaries += 1;
                    max_live_temporaries = max_live_temporaries.max(live_temporaries);
                    xor_nodes += 1;
                    actions.push(Action::Xor { output, start, len });
                }
                RawAction::Row(row_index) => {
                    let row = &circuit.rows[row_index];
                    let expressions = [row.lhs, row.rhs, row.result];
                    let [lhs, rhs, result] =
                        expressions.map(|id| source(circuit, layout, &expression_slots, id));
                    release_last_uses(
                        a_idx,
                        &expressions,
                        &last_use,
                        &expression_slots,
                        &mut free_slots,
                        &mut live_temporaries,
                        &mut released_scratch,
                    );
                    actions.push(Action::Row {
                        id: row.id,
                        physical_row: layout.row_positions[row.id.index],
                        kind: row.kind,
                        lhs,
                        rhs,
                        result,
                        output: row
                            .defined_value
                            .map(|value| layout.value_positions[value.index]),
                    });
                }
            }
        }
        debug_assert_eq!(live_temporaries, 0);

        let c_is_identity = circuit.c_is_identity(layout);
        // `occupied_positions` is only read by non-identity-C transpose walks.
        let occupied_positions = if c_is_identity {
            Vec::new()
        } else {
            let mut occ = Vec::with_capacity(layout.row_positions.len() + layout.value_positions.len());
            occ.extend_from_slice(&layout.row_positions);
            occ.extend_from_slice(&layout.value_positions);
            occ.sort_unstable();
            occ.dedup();
            occ
        };
        let xor_edges = xor_terms.len();
        let xor_term_bytes = xor_edges * std::mem::size_of::<Source>();
        let action_bytes = actions.len() * std::mem::size_of::<Action>() + xor_term_bytes;

        Ok(Self {
            circuit: circuit.id,
            actions,
            xor_terms,
            input_positions: circuit
                .input_values
                .iter()
                .map(|value| layout.value_positions[value.index])
                .collect(),
            initialized_zero_positions,
            one_position: layout.value_positions[circuit.one.index],
            useful_bits: layout.useful_bits,
            c_is_identity,
            occupied_positions,
            expression_fanout: fanout,
            stats: WalkStats {
                xor_nodes,
                structural_edges: xor_edges + circuit.rows.len() * 3,
                actions: circuit.rows.len() + xor_nodes,
                max_live_temporaries,
                action_bytes,
                xor_term_bytes,
                xor_term_allocations: usize::from(xor_edges > 0),
            },
            sliced: std::sync::OnceLock::new(),
        })
    }

    /// Physical prefix containing every real row and materialized value.
    pub const fn useful_bits(&self) -> usize {
        self.useful_bits
    }

    /// Whether this layout's complete C matrix is the identity, including its
    /// padding rows.
    pub const fn c_is_identity(&self) -> bool {
        self.c_is_identity
    }

    pub const fn stats(&self) -> WalkStats {
        self.stats
    }

    /// Number of structural consumers of an expression, including row sides.
    pub fn expression_fanout(&self, expression: LinearExprId) -> Option<usize> {
        if expression.circuit != self.circuit {
            return None;
        }
        self.expression_fanout.get(expression.index).copied()
    }

    /// Bind this layout-specific plan to a lincheck column capacity. The
    /// adapter always carries the plan's statement-level ONE pin.
    pub fn lincheck_circuit(&self, k_log: usize) -> Result<WalkLincheckCircuit<'_>, WalkError> {
        WalkLincheckCircuit::new(self, k_log)
    }

    /// Compute `A^T e_a + B^T e_b + C^T e_c` by reversing the structural DAG.
    pub fn transpose(
        &self,
        e_a: &[F128],
        e_b: &[F128],
        e_c: &[F128],
    ) -> Result<Vec<F128>, WalkError> {
        self.transpose_inner(e_a, e_b, e_c, self.c_is_identity)
    }

    /// Identity-C specialization of [`Self::transpose`]. C contributes by a
    /// direct vector copy instead of traversing its structural row expressions.
    pub fn transpose_identity_c(
        &self,
        e_a: &[F128],
        e_b: &[F128],
        e_c: &[F128],
    ) -> Result<Vec<F128>, WalkError> {
        if !self.c_is_identity {
            return Err(WalkError::IdentityCRequired);
        }
        self.transpose_inner(e_a, e_b, e_c, true)
    }

    fn transpose_inner(
        &self,
        e_a: &[F128],
        e_b: &[F128],
        e_c: &[F128],
        identity_c: bool,
    ) -> Result<Vec<F128>, WalkError> {
        if e_a.len() != e_b.len() || e_a.len() != e_c.len() {
            return Err(WalkError::WeightCount {
                a: e_a.len(),
                b: e_b.len(),
                c: e_c.len(),
            });
        }
        if !e_a.len().is_power_of_two() {
            return Err(WalkError::InvalidTransposeSize(e_a.len()));
        }
        if e_a.len() < self.useful_bits {
            return Err(WalkError::Capacity {
                required: self.useful_bits,
                actual: e_a.len(),
            });
        }

        // Lowering gives C an identity row only at padding positions. Begin
        // with that diagonal contribution, clear every real row or witness
        // column, then add the real C rows during the reverse walk.
        let mut z = e_c.to_vec();
        if !identity_c {
            for &position in &self.occupied_positions {
                z[position] = F128::ZERO;
            }
        }
        let mut temporaries = vec![F128::ZERO; self.stats.max_live_temporaries];

        for action in self.actions.iter().rev() {
            match action {
                Action::Row {
                    physical_row,
                    lhs,
                    rhs,
                    result,
                    ..
                } => {
                    add_f128(*lhs, e_a[*physical_row], &mut z, &mut temporaries);
                    add_f128(*rhs, e_b[*physical_row], &mut z, &mut temporaries);
                    if !identity_c {
                        add_f128(*result, e_c[*physical_row], &mut z, &mut temporaries);
                    }
                }
                Action::Xor { output, start, len } => {
                    let adjoint = std::mem::replace(&mut temporaries[*output], F128::ZERO);
                    for &term in self.xor_slice(*start, *len) {
                        add_f128(term, adjoint, &mut z, &mut temporaries);
                    }
                }
            }
        }
        debug_assert!(temporaries.iter().all(|value| value.is_zero()));
        Ok(z)
    }

    fn fold_alpha_batched(&self, alpha: F128, eq: &[F128]) -> Result<Vec<F128>, WalkError> {
        if !eq.len().is_power_of_two() {
            return Err(WalkError::InvalidTransposeSize(eq.len()));
        }
        if eq.len() < self.useful_bits {
            return Err(WalkError::Capacity {
                required: self.useful_bits,
                actual: eq.len(),
            });
        }

        let mut columns = vec![F128::ZERO; eq.len()];
        let mut temporaries = vec![F128::ZERO; self.stats.max_live_temporaries];
        for action in self.actions.iter().rev() {
            match action {
                Action::Row {
                    physical_row,
                    lhs,
                    rhs,
                    ..
                } => {
                    add_f128(
                        *lhs,
                        alpha * eq[*physical_row],
                        &mut columns,
                        &mut temporaries,
                    );
                    add_f128(*rhs, eq[*physical_row], &mut columns, &mut temporaries);
                }
                Action::Xor { output, start, len } => {
                    let adjoint = std::mem::replace(&mut temporaries[*output], F128::ZERO);
                    for &term in self.xor_slice(*start, *len) {
                        add_f128(term, adjoint, &mut columns, &mut temporaries);
                    }
                }
            }
        }
        debug_assert!(temporaries.iter().all(|value| value.is_zero()));
        Ok(columns)
    }
}

impl<'a> WalkLincheckCircuit<'a> {
    pub fn new(plan: &'a WalkPlan, k_log: usize) -> Result<Self, WalkError> {
        let n_cols = checked_capacity(k_log).ok_or(WalkError::InvalidKLog(k_log))?;
        if n_cols < plan.useful_bits {
            return Err(WalkError::Capacity {
                required: plan.useful_bits,
                actual: n_cols,
            });
        }
        Ok(Self { plan, n_cols })
    }
}

impl LincheckCircuit for WalkLincheckCircuit<'_> {
    fn n_cols(&self) -> usize {
        self.n_cols
    }

    fn fold_alpha_batched(&self, alpha: F128, eq_inner: &[F128]) -> Vec<F128> {
        assert_eq!(
            eq_inner.len(),
            self.n_cols,
            "eq_inner length must equal n_cols"
        );
        self.plan
            .fold_alpha_batched(alpha, eq_inner)
            .expect("adapter construction validated the lincheck capacity")
    }

    fn const_pin_col(&self) -> Option<usize> {
        Some(self.plan.one_position)
    }
}

fn schedule_expression(
    circuit: &RelationRef<'_>,
    root: LinearExprId,
    scheduled: &mut [bool],
    actions: &mut Vec<RawAction>,
    stack: &mut Vec<(LinearExprId, bool)>,
) {
    if scheduled[root.index] {
        return;
    }
    stack.clear();
    stack.push((root, false));
    while let Some((id, expanded)) = stack.pop() {
        if scheduled[id.index] {
            continue;
        }
        match &circuit.expressions[id.index].node {
            ExpressionNode::Xor(_) if expanded => {
                scheduled[id.index] = true;
                actions.push(RawAction::Xor(id));
            }
            ExpressionNode::Xor(terms) => {
                stack.push((id, true));
                stack.extend(terms.iter().rev().map(|&term| (term, false)));
            }
            ExpressionNode::Zero | ExpressionNode::Value(_) => {
                scheduled[id.index] = true;
            }
        }
    }
}

#[inline]
fn source(
    circuit: &RelationRef<'_>,
    layout: &PhysicalLayout,
    expression_slots: &[u32],
    id: LinearExprId,
) -> Source {
    match circuit.expressions[id.index].node {
        ExpressionNode::Zero => Source::Zero,
        ExpressionNode::Value(value) => Source::Value(layout.value_positions[value.index]),
        ExpressionNode::Xor(_) => {
            let slot = expression_slots[id.index];
            debug_assert_ne!(slot, u32::MAX, "XOR source must already be scheduled");
            Source::Temporary(slot as usize)
        }
    }
}

fn release_last_uses(
    action_index: u32,
    expressions: &[LinearExprId],
    last_use: &[u32],
    expression_slots: &[u32],
    free_slots: &mut BinaryHeap<Reverse<usize>>,
    live_temporaries: &mut usize,
    released: &mut Vec<usize>,
) {
    released.clear();
    for expression in expressions {
        if last_use[expression.index] == action_index {
            let slot = expression_slots[expression.index];
            if slot != u32::MAX {
                released.push(slot as usize);
            }
        }
    }
    if released.is_empty() {
        return;
    }
    if released.len() > 1 {
        released.sort_unstable();
        released.dedup();
    }
    for &slot in released.iter() {
        free_slots.push(Reverse(slot));
        *live_temporaries -= 1;
    }
}

#[inline]
fn read_bool(source: Source, values: &[bool], temporaries: &[bool]) -> bool {
    match source {
        Source::Zero => false,
        Source::Value(position) => values[position],
        Source::Temporary(slot) => temporaries[slot],
    }
}

#[inline]
fn add_f128(source: Source, value: F128, values: &mut [F128], temporaries: &mut [F128]) {
    match source {
        Source::Zero => {}
        Source::Value(position) => values[position] += value,
        Source::Temporary(slot) => temporaries[slot] += value,
    }
}

fn checked_capacity(k_log: usize) -> Option<usize> {
    u32::try_from(k_log)
        .ok()
        .and_then(|shift| 1usize.checked_shl(shift))
}

#[cfg(test)]
#[path = "walk/tests.rs"]
mod tests;
