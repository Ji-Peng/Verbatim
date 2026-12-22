//! Slots whose live row count is not a multiple of 8, proven from dirty pooled witness
//! buffers: the zerocheck reads rows in groups of eight, so the dead rows of the last group
//! must read as zero whatever the pool held. The test makes the reused memory deterministic by
//! handing the scratch pool a garbage buffer of exactly the witness size before proving.

use flock_core::circuit::{
    boolean::{BooleanGate, CircuitBuilder, ColumnRole, ColumnSchema, ColumnVisitor, Var},
    builder::ShapeBuilder,
};
use flock_core::merkle::HashKind;
use flock_core::pcs::{PcsParams, ligerito::{LigeritoProfile, embedded_initial_k_or_default}};
use flock_core::union::UnionInstance;
use flock_core::verifier::verify_ligerito_union_circuit;
use flock_field::F128;
use flock_prover::prover::{UnionSlotProverInput, prove_fast_ligerito_union_circuit};
use flock_transcript::challenger::FsChallenger;

/// One input word with one bit asserted zero: a row whose relation has a product row, which
/// the zerocheck does not skip.
struct OneWord;

impl ColumnSchema for OneWord {
    type Cols<T> = Vec<T>;
    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> Vec<V::Value> {
        v.bits("t", ColumnRole::Input, 128, 128)
    }
}

/// Prove `rows` rows of that gate (all-zero inputs) with garbage in the pool.
fn prove_rows(rows: usize) -> bool {
    let compiled = CircuitBuilder::compile(OneWord, |b: &mut CircuitBuilder, w: &Vec<Var>| {
        b.assert_zero(w[55]);
    });
    let gate = BooleanGate::new("one-word", compiled.circuit(), &["t"], &[], 8).unwrap();
    let nu = 22 - gate.k_log();
    let gate = BooleanGate::new("one-word", compiled.circuit(), &["t"], &[], nu)
        .unwrap()
        .with_zeroed_linear_words();
    let mut sb = ShapeBuilder::new(nu);
    sb.prune_unwired();
    let id = sb.slot(gate.clone());
    for _ in 0..rows {
        let w = sb.input();
        sb.gate(id, &[w]);
    }
    let shape = sb.finish().unwrap();
    let w = shape.run(&vec![F128::ZERO; rows], &[]);
    let union = UnionInstance::new(&shape.registry, shape.counts.clone());
    let profile = LigeritoProfile::default();
    let m = union.dense_m();
    let lbs = embedded_initial_k_or_default(m, profile);
    let pcs = PcsParams {
        m,
        log_inv_rate: profile.log_inv_rate(),
        log_batch_size: lbs,
        profile,
        num_lanes: union.commit_lanes(lbs),
        merkle_hash: HashKind::Blake3,
        zk: false,
    };
    flock_core::scratch::clear();
    for _ in 0..3 {
        flock_core::scratch::give_f128(vec![F128::new(0xA5A5_A5A5_A5A5_A5A5, 0x5A5A_5A5A_5A5A_5A5A); union.packed_len()]);
    }
    let r = w.rows::<BooleanGate>(id);
    let g = &gate;
    let slot = UnionSlotProverInput::in_place(move |dst| g.pack_into(r, dst), gate.r1cs().csc_lincheck_circuit());
    let mut ch = FsChallenger::new(b"row-granule");
    let (proof, com, _) =
        prove_fast_ligerito_union_circuit(&union, &shape.circuit, &w.public, &pcs, vec![slot], Vec::new(), &mut ch);
    let mut ch = FsChallenger::new(b"row-granule");
    let ok = verify_ligerito_union_circuit(
        &union,
        &shape.circuit,
        &w.public,
        &[gate.r1cs().csc_lincheck_circuit()],
        &com,
        &proof,
        &pcs,
        &mut ch,
    )
    .is_ok();
    flock_core::scratch::clear();
    ok
}

#[test]
fn whole_row_groups_prove_with_dirty_pool() {
    assert!(prove_rows(8));
    assert!(prove_rows(16));
}

#[test]
fn partial_row_groups_prove_with_dirty_pool() {
    assert!(prove_rows(2));
    assert!(prove_rows(70));
}
