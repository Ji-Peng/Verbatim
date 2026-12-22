//! Borrowed equations shared by sparse lowering and structural walking.
//!
//! This view owns no data and supplies no builder or definition validation.
//! Its owner must validate the relation before exposing it to consumers.

use std::sync::OnceLock;

use crate::circuit::boolean::{
    BooleanCircuit, CircuitId, Expression, LinearExprId, PhysicalLayout, Row, SchemaColumn, ValueId,
};
use crate::r1cs::{BlockR1cs, SparseBinaryMatrix, WitnessLayout};

use super::{R1csBuildError, checked_capacity};

mod evaluate;

pub(crate) struct RelationRef<'a> {
    pub id: CircuitId,
    pub expressions: &'a [Expression],
    pub rows: &'a [Row],
    pub value_count: usize,
    pub input_values: &'a [ValueId],
    pub columns: &'a [SchemaColumn],
    pub one: ValueId,
}

impl BooleanCircuit {
    pub(crate) fn relation(&self) -> RelationRef<'_> {
        RelationRef {
            id: self.id,
            expressions: &self.expressions,
            rows: &self.rows,
            value_count: self.value_count,
            input_values: &self.input_values,
            columns: &self.columns,
            one: self.one,
        }
    }
}

impl RelationRef<'_> {
    pub(crate) fn normalized_support_terms(&self) -> usize {
        self.expressions.iter().map(|expr| expr.support.len()).sum()
    }

    /// The layout must already have passed uniqueness, shape, and bounds checks.
    pub(crate) fn c_is_identity(&self, layout: &PhysicalLayout) -> bool {
        self.rows.len() == self.value_count
            && self.rows.iter().all(|row| {
                let support = &self.expressions[row.result.index].support;
                support.len() == 1
                    && layout.value_positions[support[0].index()]
                        == layout.row_positions[row.id.index]
            })
    }

    pub(crate) fn to_block_r1cs(
        &self,
        k_log: usize,
        k_skip: usize,
        n_log: usize,
        layout: &PhysicalLayout,
    ) -> Result<BlockR1cs, R1csBuildError> {
        layout
            .validate_relation(self)
            .map_err(R1csBuildError::InvalidLayout)?;
        self.to_block_r1cs_validated(k_log, k_skip, n_log, layout)
    }

    pub(crate) fn to_block_r1cs_validated(
        &self,
        k_log: usize,
        k_skip: usize,
        n_log: usize,
        layout: &PhysicalLayout,
    ) -> Result<BlockR1cs, R1csBuildError> {
        use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};

        let k = checked_capacity(k_log).map_err(R1csBuildError::InvalidKLog)?;
        if k_skip > k_log {
            return Err(R1csBuildError::InvalidKSkip { k_log, k_skip });
        }
        let required = layout.useful_bits;
        if k < required {
            return Err(R1csBuildError::Capacity {
                required,
                actual: k,
            });
        }
        let m = k_log
            .checked_add(n_log)
            .ok_or(R1csBuildError::DimensionOverflow)?;
        checked_capacity(m).map_err(|_| R1csBuildError::DimensionOverflow)?;

        let identity_c = self.c_is_identity(layout);
        let mut a_rows = vec![Vec::new(); k];
        let mut b_rows = vec![Vec::new(); k];
        let mut c_rows = vec![Vec::new(); k];

        if k >= 65536 && rayon::current_num_threads() > 1 {
            let mut row_at_phys = vec![u32::MAX; required];
            for row in self.rows {
                row_at_phys[layout.row_positions[row.id.index]] = row.id.index as u32;
            }
            let occupied_columns = if identity_c {
                Vec::new()
            } else {
                let mut occ = vec![false; required];
                for &position in &layout.value_positions {
                    occ[position] = true;
                }
                occ
            };
            const CHUNK: usize = 1024;
            a_rows
                .par_chunks_mut(CHUNK)
                .zip(b_rows.par_chunks_mut(CHUNK))
                .zip(c_rows.par_chunks_mut(CHUNK))
                .enumerate()
                .for_each(|(ci, ((a_ch, b_ch), c_ch))| {
                    let base = ci * CHUNK;
                    for i in 0..a_ch.len() {
                        let phys = base + i;
                        if phys < required {
                            let r_idx = row_at_phys[phys];
                            if r_idx != u32::MAX {
                                let row = &self.rows[r_idx as usize];
                                a_ch[i] = self.support_with_layout(row.lhs, layout);
                                b_ch[i] = self.support_with_layout(row.rhs, layout);
                                if identity_c {
                                    c_ch[i] = vec![phys];
                                } else {
                                    c_ch[i] = self.support_with_layout(row.result, layout);
                                }
                            } else if identity_c || !occupied_columns[phys] {
                                c_ch[i] = vec![phys];
                            }
                        } else {
                            c_ch[i] = vec![phys];
                        }
                    }
                });
        } else {
            let mut occupied_rows = vec![false; required];
            let mut occupied_columns = vec![false; required];
            for &position in &layout.value_positions {
                occupied_columns[position] = true;
            }
            for row in self.rows {
                let physical_row = layout.row_positions[row.id.index];
                occupied_rows[physical_row] = true;
                a_rows[physical_row] = self.support_with_layout(row.lhs, layout);
                b_rows[physical_row] = self.support_with_layout(row.rhs, layout);
                c_rows[physical_row] = if identity_c {
                    vec![physical_row]
                } else {
                    self.support_with_layout(row.result, layout)
                };
            }
            for i in 0..k {
                if i >= required || (!occupied_rows[i] && !occupied_columns[i]) {
                    c_rows[i] = vec![i];
                }
            }
        }

        let a_0 = SparseBinaryMatrix::from_exact_rows(k, k, a_rows);
        let b_0 = SparseBinaryMatrix::from_exact_rows(k, k, b_rows);
        let c_0 = SparseBinaryMatrix::from_exact_rows(k, k, c_rows);

        Ok(BlockR1cs {
            m,
            k_log,
            k_skip,
            useful_bits: required,
            a_0,
            b_0,
            c_0,
            layout: WitnessLayout::RowMajor,
            const_pin: Some(layout.value_positions[self.one.index]),
            digest_cache: OnceLock::new(),
            csc_cache: OnceLock::new(),
        })
    }

    fn support_with_layout(&self, id: LinearExprId, layout: &PhysicalLayout) -> Vec<usize> {
        let src = &self.expressions[id.index].support;
        let mut support = Vec::with_capacity(src.len());
        for value in src {
            support.push(layout.value_positions[value.index()]);
        }
        support.sort_unstable();
        support
    }
}
