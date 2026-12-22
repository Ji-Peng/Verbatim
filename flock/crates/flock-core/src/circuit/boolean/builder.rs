//! Author-facing circuit construction.

use std::sync::atomic::{AtomicU64, Ordering};

use super::{
    Bit, BooleanCircuit, CircuitId, Expression, ExpressionNode, Interaction, LinearExpr,
    LinearExprId, Row, RowId, RowKind, ValueId, ValueIndex, XorTerms,
};

mod interface;
mod operations;
mod schema;
mod validation;

static NEXT_CIRCUIT_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn fresh_circuit_id() -> CircuitId {
    let raw_id = NEXT_CIRCUIT_ID.fetch_add(1, Ordering::Relaxed);
    assert_ne!(raw_id, 0, "Boolean circuit id space exhausted");
    CircuitId(raw_id)
}

/// Builder for one straight-line Boolean circuit.
#[derive(Debug)]
pub struct CircuitBuilder {
    id: CircuitId,
    expressions: Vec<Expression>,
    rows: Vec<Row>,
    value_count: usize,
    input_values: Vec<ValueId>,
    interactions: Vec<Interaction>,
    one: Bit,
    zero: LinearExpr,
    schema: crate::circuit::boolean::schema::SchemaState,
    pub(super) supports_populated: bool,
}

impl CircuitBuilder {
    /// Start a circuit with canonical zero and verifier-pinned ONE nodes.
    pub(super) fn new() -> Self {
        let id = fresh_circuit_id();

        let zero = LinearExpr {
            id: LinearExprId {
                circuit: id,
                index: 0,
            },
        };
        let one_value = ValueId {
            circuit: id,
            index: 0,
        };
        let one_expression = LinearExprId {
            circuit: id,
            index: 1,
        };
        let one = Bit {
            value: one_value,
            expression: one_expression,
        };
        Self {
            id,
            expressions: vec![
                Expression {
                    node: ExpressionNode::Zero,
                    support: Vec::new(),
                },
                Expression {
                    node: ExpressionNode::Value(one_value),
                    support: vec![ValueIndex::new(one_value.index)],
                },
            ],
            rows: vec![Row {
                id: RowId {
                    circuit: id,
                    index: 0,
                },
                kind: RowKind::One,
                lhs: one_expression,
                rhs: one_expression,
                result: one_expression,
                defined_value: Some(one_value),
            }],
            value_count: 1,
            input_values: Vec::new(),
            interactions: Vec::new(),
            one,
            zero,
            schema: crate::circuit::boolean::schema::SchemaState {
                columns: Vec::new(),
                names: std::collections::HashSet::new(),
                defined: vec![true],
                operations: Vec::new(),
            },
            supports_populated: false,
        }
    }

    /// The distinguished constant-one materialized bit.
    pub const fn one(&self) -> Bit {
        self.one
    }

    /// The virtual zero expression.
    pub const fn zero(&self) -> LinearExpr {
        self.zero
    }

    /// Pre-reserve capacity for upcoming expressions and rows so large single-pass
    /// circuit replays avoid repeated geometric reallocations.
    pub fn reserve_exact(&mut self, extra_expressions: usize, extra_rows: usize) {
        self.expressions.reserve(extra_expressions);
        self.rows.reserve(extra_rows);
    }

    /// Record an authored XOR node without allocating a witness value or row.
    /// Normalized supports are populated once at circuit finalization rather
    /// than eagerly allocating throwaway vectors before column renumbering.
    pub fn xor<T: Into<LinearExpr>>(&mut self, terms: impl IntoIterator<Item = T>) -> LinearExpr {
        let mut iter = terms.into_iter().map(|term| {
            let term = term.into();
            self.assert_available(term);
            term.id
        });
        let xor_terms = match (iter.next(), iter.next(), iter.next(), iter.next()) {
            (None, _, _, _) => XorTerms::empty(),
            (Some(a), None, _, _) => XorTerms::Inline {
                len: 1,
                buf: [a, a, a],
            },
            (Some(a), Some(b), None, _) => XorTerms::pair(a, b),
            (Some(a), Some(b), Some(c), None) => XorTerms::triple(a, b, c),
            (Some(a), Some(b), Some(c), Some(d)) => {
                let mut v = Vec::with_capacity(4 + iter.size_hint().0);
                v.extend_from_slice(&[a, b, c, d]);
                v.extend(iter);
                XorTerms::Heap(v.into_boxed_slice())
            }
        };
        let id = LinearExprId {
            circuit: self.id,
            index: self.expressions.len(),
        };
        self.expressions.push(Expression {
            node: ExpressionNode::Xor(xor_terms),
            support: Vec::new(),
        });
        self.supports_populated = false;
        LinearExpr { id }
    }

    /// Concise two-term XOR accepting either bits or expressions (zero heap allocations).
    #[inline]
    pub fn xor2<A: Into<LinearExpr>, B: Into<LinearExpr>>(&mut self, a: A, b: B) -> LinearExpr {
        let a = a.into();
        let b = b.into();
        self.assert_available(a);
        self.assert_available(b);
        let id = LinearExprId {
            circuit: self.id,
            index: self.expressions.len(),
        };
        self.expressions.push(Expression {
            node: ExpressionNode::Xor(XorTerms::pair(a.id, b.id)),
            support: Vec::new(),
        });
        self.supports_populated = false;
        LinearExpr { id }
    }

    /// Concise three-term XOR accepting either bits or expressions (zero heap allocations).
    #[inline]
    pub fn xor3<A: Into<LinearExpr>, B: Into<LinearExpr>, C: Into<LinearExpr>>(
        &mut self,
        a: A,
        b: B,
        c: C,
    ) -> LinearExpr {
        let a = a.into();
        let b = b.into();
        let c = c.into();
        self.assert_available(a);
        self.assert_available(b);
        self.assert_available(c);
        let id = LinearExprId {
            circuit: self.id,
            index: self.expressions.len(),
        };
        self.expressions.push(Expression {
            node: ExpressionNode::Xor(XorTerms::triple(a.id, b.id, c.id)),
            support: Vec::new(),
        });
        self.supports_populated = false;
        LinearExpr { id }
    }

    /// Bitwise XOR of two equally sized words. Results remain virtual.
    pub fn xor2_words<const N: usize, A: Into<LinearExpr> + Copy, B: Into<LinearExpr> + Copy>(
        &mut self,
        a: [A; N],
        b: [B; N],
    ) -> [LinearExpr; N] {
        std::array::from_fn(|i| self.xor2(a[i], b[i]))
    }

    /// Bitwise XOR of three equally sized words. Results remain virtual.
    pub fn xor3_words<
        const N: usize,
        A: Into<LinearExpr> + Copy,
        B: Into<LinearExpr> + Copy,
        C: Into<LinearExpr> + Copy,
    >(
        &mut self,
        a: [A; N],
        b: [B; N],
        c: [C; N],
    ) -> [LinearExpr; N] {
        std::array::from_fn(|i| self.xor3(a[i], b[i], c[i]))
    }

    /// Rotate a word right without allocating values or rows.
    pub fn rotate_right<const N: usize, E: Into<LinearExpr> + Copy>(
        &self,
        word: [E; N],
        amount: usize,
    ) -> [LinearExpr; N] {
        assert!(N > 0, "cannot rotate an empty word");
        let word = word.map(Into::into);
        for expression in &word {
            self.assert_circuit(expression.id.circuit);
        }
        let amount = amount % N;
        std::array::from_fn(|i| word[(i + amount) % N])
    }

    /// Logical right shift of a little-endian bit word. Shifted-in high bits
    /// are the virtual zero expression; no values or rows are allocated.
    pub fn shift_right<const N: usize, E: Into<LinearExpr> + Copy>(
        &self,
        word: [E; N],
        amount: usize,
    ) -> [LinearExpr; N] {
        let word = word.map(Into::into);
        for expression in &word {
            self.assert_circuit(expression.id.circuit);
        }
        std::array::from_fn(|i| {
            i.checked_add(amount)
                .filter(|&source| source < N)
                .map_or(self.zero, |source| word[source])
        })
    }

    /// Add the general R1CS row `lhs * rhs = result` without allocating a
    /// witness value. This is the non-definitional escape hatch needed for
    /// compact `C != I` relations and rejecting assertions.
    pub fn constrain<L: Into<LinearExpr>, R: Into<LinearExpr>, C: Into<LinearExpr>>(
        &mut self,
        lhs: L,
        rhs: R,
        result: C,
    ) -> RowId {
        let lhs = lhs.into();
        let rhs = rhs.into();
        let result = result.into();
        self.assert_available(lhs);
        self.assert_available(rhs);
        self.assert_available(result);
        let id = RowId {
            circuit: self.id,
            index: self.rows.len(),
        };
        self.rows.push(Row {
            id,
            kind: RowKind::Constraint,
            lhs: lhs.id,
            rhs: rhs.id,
            result: result.id,
            defined_value: None,
        });
        id
    }

    /// Assert `lhs * rhs = 0` without allocating a product bit.
    pub fn assert_zero_product<L: Into<LinearExpr>, R: Into<LinearExpr>>(
        &mut self,
        lhs: L,
        rhs: R,
    ) -> RowId {
        self.constrain(lhs, rhs, self.zero)
    }

    /// Assert `expression = 0` without allocating a copied result bit.
    pub fn assert_zero(&mut self, expression: impl Into<LinearExpr>) -> RowId {
        self.constrain(expression, self.one.expr(), self.zero)
    }

    /// Number of structural nodes currently recorded.
    pub fn expression_count(&self) -> usize {
        self.expressions.len()
    }

    /// Number of materialized values currently allocated.
    pub fn value_count(&self) -> usize {
        self.value_count
    }

    /// Number of constraint rows currently allocated.
    pub fn row_count(&self) -> usize {
        self.rows.len()
    }

    pub(super) fn populate_supports(&mut self) {
        for index in 0..self.expressions.len() {
            let support = match &self.expressions[index].node {
                ExpressionNode::Zero => Vec::new(),
                ExpressionNode::Value(value) => vec![ValueIndex::new(value.index)],
                ExpressionNode::Xor(terms) => xor_supports(
                    terms
                        .iter()
                        .map(|term| self.expressions[term.index].support.as_slice()),
                ),
            };
            self.expressions[index].support = support;
        }
        self.supports_populated = true;
    }

    /// Populate canonical supports for every expression referenced by a row or
    /// schema operation while recycling temporary `Vec<ValueIndex>` buffers of
    /// dead intermediate XOR nodes as soon as their last consumer finishes.
    pub(super) fn populate_row_supports_recycling(&mut self) {
        #[cfg(debug_assertions)]
        {
            self.populate_supports();
        }
        #[cfg(not(debug_assertions))]
        {
            let n = self.expressions.len();
            let mut rem_uses = vec![0u32; n];
            for expr in &self.expressions {
                if let ExpressionNode::Xor(terms) = &expr.node {
                    for term in terms {
                        rem_uses[term.index] = rem_uses[term.index].saturating_add(1);
                    }
                }
            }
            for row in &self.rows {
                for id in [row.lhs, row.rhs, row.result] {
                    rem_uses[id.index] = u32::MAX;
                }
            }
            for op in &self.schema.operations {
                for w in op.inputs.iter().chain(std::iter::once(&op.output)) {
                    for id in &w.expressions {
                        rem_uses[id.index] = u32::MAX;
                    }
                }
            }

            let mut pool: Vec<Vec<ValueIndex>> = Vec::with_capacity(64);
            let mut terms_scratch: Vec<usize> = Vec::with_capacity(16);
            for index in 0..n {
                if rem_uses[index] == 0 {
                    continue;
                }
                match &self.expressions[index].node {
                    ExpressionNode::Zero => {}
                    ExpressionNode::Value(value) => {
                        let mut v = pool.pop().unwrap_or_default();
                        v.clear();
                        v.push(ValueIndex::new(value.index));
                        self.expressions[index].support = v;
                    }
                    ExpressionNode::Xor(terms) => {
                        terms_scratch.clear();
                        terms_scratch.extend(terms.iter().map(|t| t.index));
                        let mut out = pool.pop().unwrap_or_default();
                        out.clear();
                        xor_supports_into(
                            terms_scratch
                                .iter()
                                .map(|&ti| self.expressions[ti].support.as_slice()),
                            &mut out,
                        );
                        for &ti in &terms_scratch {
                            let u = rem_uses[ti];
                            if u != u32::MAX {
                                let next = u - 1;
                                rem_uses[ti] = next;
                                if next == 0 {
                                    let dead = std::mem::take(&mut self.expressions[ti].support);
                                    if dead.capacity() > 0 && pool.len() < 256 {
                                        pool.push(dead);
                                    }
                                }
                            }
                        }
                        self.expressions[index].support = out;
                    }
                }
            }
            self.supports_populated = true;
        }
    }

    /// Complete and validate the circuit.
    fn finish(mut self) -> BooleanCircuit {
        if !self.supports_populated {
            self.populate_supports();
        }
        let definition_rows = self.validate();
        BooleanCircuit {
            id: self.id,
            expressions: self.expressions,
            rows: self.rows,
            definition_rows,
            value_count: self.value_count,
            input_values: self.input_values,
            columns: self.schema.columns,
            interactions: self.interactions,
            one: self.one.value,
        }
    }

    fn push_value_expression(&mut self, value: ValueId) -> LinearExprId {
        let id = LinearExprId {
            circuit: self.id,
            index: self.expressions.len(),
        };
        self.expressions.push(Expression {
            node: ExpressionNode::Value(value),
            support: vec![ValueIndex::new(value.index)],
        });
        id
    }

    fn assert_circuit(&self, circuit: CircuitId) {
        assert_eq!(
            circuit, self.id,
            "expression belongs to another circuit builder"
        );
    }
}

/// Symmetric difference of sorted, duplicate-free lists into a reusable `out` buffer.
fn symmetric_difference_into(lhs: &[ValueIndex], rhs: &[ValueIndex], out: &mut Vec<ValueIndex>) {
    out.clear();
    out.reserve(lhs.len() + rhs.len());
    if crate::merge_branchless_enabled() {
        symmetric_difference_branchless(lhs, rhs, out);
        return;
    }
    let (mut i, mut j) = (0, 0);
    while i < lhs.len() && j < rhs.len() {
        match lhs[i].cmp(&rhs[j]) {
            std::cmp::Ordering::Less => {
                out.push(lhs[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(rhs[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&lhs[i..]);
    out.extend_from_slice(&rhs[j..]);
}

/// The merge of [`symmetric_difference_into`] without data-dependent
/// branches: each step stores the smaller head, keeps it only when the heads
/// differ, and advances the side(s) it came from. The kept values are those
/// of the branching merge, in the same order. `out` is empty with capacity
/// for both inputs.
fn symmetric_difference_branchless(lhs: &[ValueIndex], rhs: &[ValueIndex], out: &mut Vec<ValueIndex>) {
    debug_assert!(out.is_empty() && out.capacity() >= lhs.len() + rhs.len());
    let dst = out.spare_capacity_mut();
    let (mut i, mut j, mut k) = (0usize, 0usize, 0usize);
    while i < lhs.len() && j < rhs.len() {
        let (a, b) = (lhs[i], rhs[j]);
        // `k <= i + j < lhs.len() + rhs.len() <= dst.len()`.
        dst[k].write(a.min(b));
        k += usize::from(a != b);
        i += usize::from(a <= b);
        j += usize::from(b <= a);
    }
    // SAFETY: the first `k` slots were written above.
    unsafe { out.set_len(k) };
    out.extend_from_slice(&lhs[i..]);
    out.extend_from_slice(&rhs[j..]);
}

/// Multi-way symmetric difference written into `out`, reusing `out`'s allocation.
fn xor_supports_into<'a, I>(supports: I, out: &mut Vec<ValueIndex>)
where
    I: IntoIterator<Item = &'a [ValueIndex]>,
{
    out.clear();
    let mut iter = supports.into_iter().filter(|s| !s.is_empty());
    let Some(first) = iter.next() else {
        return;
    };
    let Some(second) = iter.next() else {
        out.extend_from_slice(first);
        return;
    };
    let Some(third) = iter.next() else {
        symmetric_difference_into(first, second, out);
        return;
    };
    if crate::support_merge_enabled() {
        let mut rest: [&[ValueIndex]; SUPPORT_MERGE_MAX - 3] = [&[]; SUPPORT_MERGE_MAX - 3];
        let mut n_rest = 0usize;
        let mut overflow = None;
        for s in iter.by_ref() {
            if n_rest == rest.len() {
                overflow = Some(s);
                break;
            }
            rest[n_rest] = s;
            n_rest += 1;
        }
        if overflow.is_none() {
            merge_supports_into(first, second, third, &rest[..n_rest], out);
            return;
        }
        // Too many operands for pairwise folding: fall through to the sort,
        // feeding back the operands already taken from the iterator.
        sort_supports_into(
            [first, second, third]
                .into_iter()
                .chain(rest)
                .chain(overflow)
                .chain(iter),
            out,
        );
        return;
    }
    sort_supports_into([first, second, third].into_iter().chain(iter), out);
}

/// Operand count up to which [`xor_supports_into`] folds pairwise merges
/// instead of sorting the concatenation.
const SUPPORT_MERGE_MAX: usize = 8;

thread_local! {
    static MERGE_SCRATCH: std::cell::RefCell<(Vec<ValueIndex>, Vec<ValueIndex>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Symmetric difference of `a`, `b`, `c` and `rest` (sorted, duplicate-free)
/// by successive two-way merges through thread-local scratch buffers. The
/// symmetric difference is associative, so this is the canonical sorted parity
/// set that [`sort_supports_into`] computes.
fn merge_supports_into(
    a: &[ValueIndex],
    b: &[ValueIndex],
    c: &[ValueIndex],
    rest: &[&[ValueIndex]],
    out: &mut Vec<ValueIndex>,
) {
    MERGE_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (acc, tmp) = &mut *guard;
        symmetric_difference_into(a, b, acc);
        let (last, middle) = match rest.split_last() {
            Some((&last, init)) => (last, init),
            None => (c, &[][..]),
        };
        if !rest.is_empty() {
            symmetric_difference_into(acc, c, tmp);
            std::mem::swap(acc, tmp);
        }
        for &next in middle {
            symmetric_difference_into(acc, next, tmp);
            std::mem::swap(acc, tmp);
        }
        symmetric_difference_into(acc, last, out);
    });
}

/// Multi-way symmetric difference by sorting the concatenation and keeping
/// the values that occur an odd number of times.
fn sort_supports_into<'a, I>(supports: I, out: &mut Vec<ValueIndex>)
where
    I: Iterator<Item = &'a [ValueIndex]>,
{
    out.clear();
    for s in supports {
        out.extend_from_slice(s);
    }
    out.sort_unstable();
    let mut write = 0usize;
    let mut i = 0usize;
    while i < out.len() {
        let v = out[i];
        let mut j = i + 1;
        while j < out.len() && out[j] == v {
            j += 1;
        }
        if (j - i) & 1 == 1 {
            out[write] = v;
            write += 1;
        }
        i = j;
    }
    out.truncate(write);
}

/// Multi-way symmetric difference of sorted, duplicate-free support slices without
/// intermediate `O(k^2)` vector allocations when folding many operands.
pub(super) fn xor_supports<'a, I>(supports: I) -> Vec<ValueIndex>
where
    I: IntoIterator<Item = &'a [ValueIndex]>,
{
    let mut out = Vec::new();
    xor_supports_into(supports, &mut out);
    out
}

#[cfg(test)]
mod merge_tests {
    use super::{ValueIndex, merge_supports_into, sort_supports_into, symmetric_difference_into};
    use crate::test_rng::Rng;

    fn random_support(rng: &mut Rng, universe: usize, len: usize) -> Vec<ValueIndex> {
        let mut v: Vec<usize> = (0..len).map(|_| rng.below(universe)).collect();
        v.sort_unstable();
        v.dedup();
        v.into_iter().map(ValueIndex::new).collect()
    }

    /// Pairwise merging and the sort of the concatenation agree on 2 to 8
    /// canonical operands, including empty and overlapping ones.
    #[test]
    fn merged_supports_match_sorted() {
        let mut rng = Rng::new(0x5e7);
        for trial in 0..2000 {
            let k = 2 + trial % 7;
            let universe = [4usize, 16, 64, 1000][trial % 4];
            let ops: Vec<Vec<ValueIndex>> = (0..k)
                .map(|_| {
                    let len = rng.below(universe.min(40) + 1);
                    random_support(&mut rng, universe, len)
                })
                .collect();
            let slices: Vec<&[ValueIndex]> = ops.iter().map(Vec::as_slice).collect();
            let mut sorted = Vec::new();
            sort_supports_into(slices.iter().copied(), &mut sorted);
            let mut branchless = Vec::with_capacity(slices[0].len() + slices[1].len());
            super::symmetric_difference_branchless(slices[0], slices[1], &mut branchless);
            let mut pair = Vec::new();
            sort_supports_into(slices[..2].iter().copied(), &mut pair);
            assert_eq!(branchless, pair, "branchless merge");
            let mut merged = Vec::new();
            if k == 2 {
                symmetric_difference_into(slices[0], slices[1], &mut merged);
            } else {
                merge_supports_into(slices[0], slices[1], slices[2], &slices[3..], &mut merged);
            }
            assert_eq!(merged, sorted, "k = {k}");
        }
    }
}
