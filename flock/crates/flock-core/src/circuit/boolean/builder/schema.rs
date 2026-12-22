//! Named column reservation, definitions, and final numbering.

use super::{
    Bit, CircuitBuilder, ExpressionNode, LinearExpr, Row, RowId, RowKind, ValueId,
    fresh_circuit_id,
};
use crate::circuit::boolean::schema::{
    ColumnRole, ColumnSchema, ColumnVisitor, CompiledColumns, SchemaColumn, Var,
};

impl CircuitBuilder {
    pub(super) fn assert_available(&self, expression: LinearExpr) {
        self.assert_circuit(expression.id.circuit);
        if let ExpressionNode::Value(value) = self.expressions[expression.id.index].node {
            assert!(
                self.schema.defined[value.index],
                "structural read before definition"
            );
        }
        // XOR operands were checked when their structural node was recorded.
    }

    /// Reserve the complete schema before recording definitions.
    pub(crate) fn reserve_columns<S: ColumnSchema>(&mut self, schema: &S) -> S::Cols<Var> {
        assert!(
            self.value_count == 1 && self.rows.len() == 1 && self.expressions.len() == 2,
            "columns must be reserved on a fresh builder"
        );
        schema.columns(&mut ReservingVisitor(self))
    }

    /// Define a reserved column as an unconditional product.
    pub fn define_and(
        &mut self,
        output: Var,
        lhs: impl Into<LinearExpr>,
        rhs: impl Into<LinearExpr>,
    ) {
        self.define_column(output, RowKind::And, lhs.into(), rhs.into());
    }

    /// Explicitly materialize a linear expression into a reserved column.
    pub fn define_linear(&mut self, output: Var, value: impl Into<LinearExpr>) {
        self.define_column(output, RowKind::Materialize, value.into(), self.one.expr());
    }

    fn define_column(&mut self, output: Var, kind: RowKind, lhs: LinearExpr, rhs: LinearExpr) {
        self.assert_circuit(output.0.value.circuit);
        self.assert_available(lhs);
        self.assert_available(rhs);
        let schema = &mut self.schema;
        assert!(
            !schema.defined[output.0.value.index],
            "column defined twice"
        );
        schema.defined[output.0.value.index] = true;
        self.rows.push(Row {
            id: RowId {
                circuit: self.id,
                index: self.rows.len(),
            },
            kind,
            lhs: lhs.id,
            rhs: rhs.id,
            result: output.0.expression,
            defined_value: Some(output.0.value),
        });
    }

    /// Canonicalize definition order and retain a resolver for construction handles.
    pub(crate) fn finish_columns<S: ColumnSchema>(self, shape: S) -> CompiledColumns<S> {
        self.finish_columns_inner(shape, false)
    }

    /// [`Self::finish_columns`] specialized for gate compilation: recycles dead
    /// intermediate XOR support buffers once their row-level consumers have been
    /// populated, avoiding millions of live heap allocations across large gates.
    pub(crate) fn finish_columns_for_gate<S: ColumnSchema>(self, shape: S) -> CompiledColumns<S> {
        self.finish_columns_inner(shape, true)
    }

    fn finish_columns_inner<S: ColumnSchema>(
        mut self,
        shape: S,
        recycle_dead_supports: bool,
    ) -> CompiledColumns<S> {
        #[cfg(debug_assertions)]
        self.validate();
        let construction_id = self.id;
        // Reject any construction-era IDs leaked through compatibility metadata APIs.
        let finalized_id = fresh_circuit_id();
        let mut resolved = vec![
            ValueId {
                circuit: finalized_id,
                index: 0
            };
            self.value_count
        ];
        let mut seen_defined = vec![false; self.value_count];
        let mut def_count = 0usize;
        for (index, value) in self
            .rows
            .iter()
            .filter_map(|row| row.defined_value)
            .enumerate()
        {
            assert!(
                value.circuit == construction_id && value.index < self.value_count,
                "row defines an invalid value id"
            );
            assert!(
                !std::mem::replace(&mut seen_defined[value.index], true),
                "materialized value has multiple defining rows"
            );
            resolved[value.index].index = index;
            def_count += 1;
        }
        assert_eq!(
            def_count, self.value_count,
            "materialized value is missing its defining row"
        );
        for expression in &mut self.expressions {
            match &mut expression.node {
                ExpressionNode::Zero => {}
                ExpressionNode::Value(value) => *value = resolved[value.index],
                ExpressionNode::Xor(terms) => {
                    for term in terms {
                        term.circuit = finalized_id;
                    }
                }
            }
        }
        crate::setup_prof::stage("supports", || {
            if recycle_dead_supports {
                self.populate_row_supports_recycling();
            } else {
                self.populate_supports();
            }
        });
        for row in &mut self.rows {
            row.id.circuit = finalized_id;
            row.lhs.circuit = finalized_id;
            row.rhs.circuit = finalized_id;
            row.result.circuit = finalized_id;
            row.defined_value = row.defined_value.map(|value| resolved[value.index]);
        }
        for value in &mut self.input_values {
            *value = resolved[value.index];
        }
        for interaction in &mut self.interactions {
            interaction.selector = resolved[interaction.selector.index];
            for value in &mut interaction.multiplicity {
                *value = resolved[value.index];
            }
            for field in &mut interaction.message {
                for value in &mut field.values {
                    *value = resolved[value.index];
                }
            }
        }
        self.id = finalized_id;
        self.one.value = resolved[0];
        self.one.expression.circuit = finalized_id;
        self.zero.id.circuit = finalized_id;
        for column in &mut self.schema.columns {
            for value in &mut column.values {
                *value = resolved[value.index];
            }
        }
        let mut operations = std::mem::take(&mut self.schema.operations);
        for operation in &mut operations {
            for value in &mut operation.columns {
                *value = resolved[value.index];
            }
            for word in operation
                .inputs
                .iter_mut()
                .chain(std::iter::once(&mut operation.output))
            {
                for expression in &mut word.expressions {
                    expression.circuit = finalized_id;
                }
            }
        }
        let compiled = CompiledColumns {
            construction_id,
            circuit: crate::setup_prof::stage("validate", || self.finish()),
            resolved,
            operations,
            schema: shape,
        };
        // Detect a mismatched or witness-dependent schema traversal immediately.
        if !recycle_dead_supports || cfg!(debug_assertions) {
            compiled.columns();
        }
        compiled
    }
}

struct ReservingVisitor<'a>(&'a mut CircuitBuilder);

impl ColumnVisitor for ReservingVisitor<'_> {
    type Value = Var;

    fn bits(
        &mut self,
        name: &str,
        role: ColumnRole,
        width: usize,
        alignment_bits: usize,
    ) -> Vec<Var> {
        let builder = &mut self.0;
        assert!(width > 0, "schema field must not be empty");
        assert!(
            alignment_bits.is_power_of_two(),
            "schema alignment must be a power of two"
        );
        assert!(
            role != ColumnRole::Witness || alignment_bits == 1,
            "internal columns require alignment one"
        );
        assert!(!name.is_empty(), "schema field name must not be empty");
        assert!(
            builder.schema.names.insert(name.into()),
            "duplicate schema field"
        );
        if let ColumnRole::Advice(kind) = &role {
            assert!(!kind.is_empty(), "empty advice type");
        }
        let vars: Vec<Var> = (0..width)
            .map(|_| {
                let value = ValueId {
                    circuit: builder.id,
                    index: builder.value_count,
                };
                builder.value_count += 1;
                let expression = builder.push_value_expression(value);
                builder.schema.defined.push(false);
                let var = Var(Bit { value, expression });
                if role.is_input() {
                    builder.schema.defined[value.index] = true;
                    builder.rows.push(Row {
                        id: RowId {
                            circuit: builder.id,
                            index: builder.rows.len(),
                        },
                        kind: RowKind::Input,
                        lhs: expression,
                        rhs: builder.one.expression,
                        result: expression,
                        defined_value: Some(value),
                    });
                    builder.input_values.push(value);
                } else if let ColumnRole::Fixed(bit) = role {
                    builder.define_linear(
                        var,
                        if bit {
                            builder.one.expr()
                        } else {
                            builder.zero
                        },
                    );
                }
                var
            })
            .collect();
        let values: Vec<ValueId> = vars.iter().map(|var| var.0.value).collect();
        builder.schema.columns.push(SchemaColumn {
            name: name.into(),
            role,
            values,
            alignment_bits,
        });
        vars
    }
}
