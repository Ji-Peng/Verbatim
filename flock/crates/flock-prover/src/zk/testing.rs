//! Test aids for the zero-knowledge circuit proof: the coupling of two
//! witnesses' proofs and the field-by-field audit of the proof bundle.
//!
//! Nothing here is used by the prover or the verifier. The coupling holds
//! secrets in the clear; it exists to check, on real proofs, that every
//! witness-dependent message is masked: with the verifier's coins fixed
//! and the second proof's randomness chosen as the simulator's map
//! prescribes, two proofs of different witnesses agree in every field that
//! is not a hash over salted data.
//!
//! # The coupling
//!
//! Proof 1 is made with the randomness of a seed `S`. Proof 2 (another
//! witness of the same statement) starts from the same seed and replaces,
//! in this order, each of the following objects by its coupled value
//! ([`ZkRandomness::with_explicit_words`]), probing proof 2 once per step
//! under the same coins (every step's input depends only on values fixed by
//! the earlier steps):
//!
//! 1. row 0's bus blinding word, then row 0's wiring blinding word: each
//!    grand-product root is affine in its blinding word, so two probes give
//!    the line, solved for proof 1's root;
//! 2. bits of the bit-mask words, so that every ring-switching vector
//!    `s_hat_v` equals proof 1's (the F₂-linear map of the rank test);
//! 3. the free region: on every pad `h₂ = h₁ + m₁ + m₂` (`m` the unpadded
//!    messages), and per product triple `u₂ = u₁ + ε·Δh_a`,
//!    `v₂ = v₁ + ε·Δh_b`;
//! 4. lane 0's merged-round pads of the level-0 extension, the same way;
//! 5. the claim masks `E_l[t0]`, `E_l[t0 + 1]`, so that `A_l`, `C_l` equal
//!    proof 1's;
//! 6. the query masks `E_l[0 .. s)`, solved so that the opened data symbols
//!    at the `s` distinct level-0 positions equal proof 1's;
//! 7. the mask lanes `g₂ = g₁ + ζ·((f¹₁, S¹₁) − (f¹₂, S¹₂))`.
//!
//! The leaf salts are the seed's in both proofs.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use flock_core::{
    circuit::builder::CircuitShape,
    field::{F128, F256},
    pcs::{PcsParams, ligerito::level_zero_novel_prefix},
    product_gkr::DUAL_ROOT_PRODUCT_LABELS,
    union::UnionInstance,
    zk::{PadChain, ZkRandomness, ZkStream, rank::mask_bit_flips_of_claims},
};
use serde_json::Value;

use super::{MaskGate, MaskTable, bit_mask_words, claim_points};
use crate::{proof_io::ZkCircuitProofBundle, prover::ZkAttempt};

/// The audit categories of a proof-bundle field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Category {
    /// A function of the public statement and the verifier's coins only:
    /// bit-identical across witnesses under the same coins, whatever the
    /// prover's randomness.
    Public,
    /// Masked: bit-identical across witnesses once the prover's randomness
    /// is coupled.
    Masked,
    /// A hash over salted (or otherwise prover-random) data: differs.
    SaltedHash,
}

/// Every leaf of the bundle's serde tree, as `(path, value)`: struct fields
/// by name, enum variants by name, sequence elements as `[]` (so a path
/// names a field, and all elements of a vector share it).
pub fn bundle_leaves(bundle: &ZkCircuitProofBundle) -> Vec<(String, Value)> {
    let v = serde_json::to_value(bundle).expect("the bundle serializes");
    let mut out = Vec::new();
    walk(&v, String::new(), &mut out);
    out
}

fn walk(v: &Value, path: String, out: &mut Vec<(String, Value)>) {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                let p = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                walk(x, p, out);
            }
        }
        // An empty sequence is a leaf of its own, so that a field that is
        // always empty is still named (and classified).
        Value::Array(a) if a.is_empty() => out.push((format!("{path}[]"), v.clone())),
        Value::Array(a) => {
            for x in a {
                walk(x, format!("{path}[]"), out);
            }
        }
        leaf => out.push((path, leaf.clone())),
    }
}

/// The bundle as a serde tree (for mutation tests).
pub fn bundle_tree(bundle: &ZkCircuitProofBundle) -> Value {
    serde_json::to_value(bundle).expect("the bundle serializes")
}

/// The bundle back from a (possibly mutated) serde tree; `None` if it no
/// longer decodes. The commitment's zero-knowledge flag is restored, as the
/// wire decoder does.
pub fn bundle_from_tree(v: Value) -> Option<ZkCircuitProofBundle> {
    let mut b: ZkCircuitProofBundle = serde_json::from_value(v).ok()?;
    b.commitment.params.zk = true;
    Some(b)
}

/// Every leaf of a tree in walk order: `(path, JSON pointer to the leaf)`
/// (an empty sequence is a leaf, as in [`bundle_leaves`]).
pub fn leaf_pointers(v: &Value) -> Vec<(String, String)> {
    fn go(v: &Value, path: String, ptr: String, out: &mut Vec<(String, String)>) {
        match v {
            Value::Object(m) => {
                for (k, x) in m {
                    let p = if path.is_empty() {
                        k.clone()
                    } else {
                        format!("{path}.{k}")
                    };
                    go(x, p, format!("{ptr}/{k}"), out);
                }
            }
            Value::Array(a) if a.is_empty() => out.push((format!("{path}[]"), ptr)),
            Value::Array(a) => {
                for (i, x) in a.iter().enumerate() {
                    go(x, format!("{path}[]"), format!("{ptr}/{i}"), out);
                }
            }
            _ => out.push((path, ptr)),
        }
    }
    let mut out = Vec::new();
    go(v, String::new(), String::new(), &mut out);
    out
}

/// Words of `stream` at `index` from the seed's instance.
fn seed_words(seed: [u8; 32], stream: ZkStream, index: u64, n: usize) -> Vec<F128> {
    ZkRandomness::from_seed(seed)
        .words(stream, index, n)
        .to_vec()
}

/// The randomness of proof 2 of a coupling: the seed plus explicit streams.
#[derive(Clone, Debug)]
pub struct CoupledRandomness {
    pub seed: [u8; 32],
    pub streams: Vec<(ZkStream, u64, Vec<F128>)>,
}

impl CoupledRandomness {
    /// A new instance (one per attempt).
    pub fn instance(&self) -> ZkRandomness {
        self.streams
            .iter()
            .fold(ZkRandomness::from_seed(self.seed), |r, (s, i, w)| {
                r.with_explicit_words(*s, *i, w.clone())
            })
    }

    fn set(&mut self, stream: ZkStream, index: u64, words: Vec<F128>) {
        self.streams.retain(|(s, i, _)| (*s, *i) != (stream, index));
        self.streams.push((stream, index, words));
    }
}

fn flip_bit(x: &mut F128, b: usize) {
    if b < 64 {
        x.lo ^= 1 << b;
    } else {
        x.hi ^= 1 << (b - 64);
    }
}

/// Gauss–Jordan over F128: solves `A·X = B` (`A` square invertible).
fn solve(mut a: Vec<Vec<F128>>, mut b: Vec<Vec<F128>>) -> Vec<Vec<F128>> {
    let n = a.len();
    for col in 0..n {
        let p = (col..n)
            .find(|&r| a[r][col] != F128::ZERO)
            .expect("an invertible system");
        a.swap(col, p);
        b.swap(col, p);
        let inv = a[col][col].inv();
        a[col].iter_mut().for_each(|v| *v *= inv);
        b[col].iter_mut().for_each(|v| *v *= inv);
        let (pa, pb) = (a[col].clone(), b[col].clone());
        for r in 0..n {
            let f = a[r][col];
            if r == col || f == F128::ZERO {
                continue;
            }
            a[r].iter_mut().zip(&pa).for_each(|(v, &p)| *v += f * p);
            b[r].iter_mut().zip(&pb).for_each(|(v, &p)| *v += f * p);
        }
    }
    b
}

/// The padded merged-round words of a proof, flattened as the pads index
/// them (`G(1)`, `G(∞)` per round).
fn merged_words(a: &ZkAttempt) -> Vec<F128> {
    a.proof
        .opening
        .merged_rounds
        .iter()
        .flat_map(|&(x, y)| [x, y])
        .collect()
}

/// The unpadded main-chain messages of an attempt in pad order.
fn main_messages(a: &ZkAttempt) -> Vec<F128> {
    let zc = &a.record.zerocheck_unmasked;
    let mut v = Vec::new();
    v.extend(&zc.round1_ab);
    v.extend(&zc.round1_c);
    for &(x, y) in &zc.multilinear_rounds {
        v.push(x);
        v.push(y);
    }
    v.extend([zc.final_a_eval, zc.final_b_eval, zc.final_c_eval]);
    v.extend(&a.record.lincheck_unmasked);
    v
}

/// Couples proof 2's randomness to proof 1's (see the module
/// documentation). `run1` is proof 1, made with `ZkRandomness::from_seed(
/// seed)` and the level-0 trace on; `prove2` makes proof 2's witness with
/// the given randomness, the same fixed coins and the trace on.
pub fn couple(
    shape: &CircuitShape,
    mask: &MaskTable,
    pcs: &PcsParams,
    seed: [u8; 32],
    run1: &ZkAttempt,
    mut prove2: impl FnMut(ZkRandomness) -> ZkAttempt,
) -> CoupledRandomness {
    let union = UnionInstance::new(&shape.registry, shape.counts.clone());
    let mut cr = CoupledRandomness {
        seed,
        streams: Vec::new(),
    };
    let stride = MaskGate::WORDS - 1;
    let mut rows = seed_words(seed, ZkStream::MaskTableRows, 0, mask.rows() * stride);

    // 1. Both dual-fingerprint root pairs `(top_lhs, top_lhs2)` and nonzero
    //    witnesses `(top_inv, top_inv2)` of the wiring and bus are blinded by
    //    dedicated free-region pads (coupled in step 3 below), so mask-table
    //    blinding words `WIRING_WORD` and `BUS_WORD` remain untouched here.
    // 2. The ring-switching vectors, through the bit-mask words.
    let probe = prove2(cr.instance());
    let words = bit_mask_words(mask, shape, &union);
    let deltas: Vec<Vec<F128>> = run1
        .proof
        .opening
        .ring_switches
        .iter()
        .zip(&probe.proof.opening.ring_switches)
        .map(|(a, b)| {
            a.s_hat_v
                .iter()
                .zip(&b.s_hat_v)
                .map(|(&x, &y)| x + y)
                .collect()
        })
        .collect();
    let delta_refs: Vec<&[F128]> = deltas.iter().map(|d| d.as_slice()).collect();
    let flips = mask_bit_flips_of_claims(&claim_points(run1), &words, &delta_refs)
        .expect("the rank condition holds at these points");
    let mut at: HashMap<usize, (usize, usize)> = HashMap::new();
    for col in MaskGate::BIT_MASK_WORDS {
        for row in 0..mask.rows() {
            at.insert(mask.word_index(shape, &union, col, row), (col, row));
        }
    }
    for (b, set) in flips.iter().enumerate() {
        for w in set {
            let (col, row) = at[w];
            flip_bit(&mut rows[stride * row + 2 + (col - 3)], b);
        }
    }
    cr.set(ZkStream::MaskTableRows, 0, rows);

    // 3. The free region.
    let probe = prove2(cr.instance());
    let n_free = union.free_word_count();
    let h1 = seed_words(seed, ZkStream::FreeRegion, 0, n_free);
    let mut h2 = h1.clone();
    let mut diff = HashMap::new();
    for (chain, m1, m2) in [
        (PadChain::MAIN, main_messages(run1), main_messages(&probe)),
        (
            PadChain::WIRING,
            run1.record.wiring.unmasked.clone(),
            probe.record.wiring.unmasked.clone(),
        ),
    ] {
        let range = run1
            .record
            .tape
            .chain_range(chain)
            .expect("the chain is on the tape");
        assert_eq!(range.len(), m1.len());
        for (i, off) in range.enumerate() {
            h2[off] = h1[off] + m1[i] + m2[i];
            diff.insert(off, m1[i] + m2[i]);
        }
    }
    let wiring_start = run1
        .record
        .tape
        .chain_range(PadChain::WIRING)
        .expect("the wiring chain is on the tape")
        .start;
    for slot in &run1.record.triples {
        if DUAL_ROOT_PRODUCT_LABELS.contains(&slot.label) {
            let root_idx = slot.h_a.0 - wiring_start;
            let r1 = run1.record.wiring.unmasked[root_idx];
            let r2 = probe.record.wiring.unmasked[root_idx];
            let inv_off = slot.h_b.0;
            h2[inv_off] = h1[inv_off] * r1 * r2.inv();
            diff.insert(inv_off, h1[inv_off] + h2[inv_off]);
        }
    }
    let eps = run1.record.eps;
    for slot in &run1.record.triples {
        h2[slot.u.0] = h1[slot.u.0] + eps * diff[&slot.h_a.0];
        h2[slot.v.0] = h1[slot.v.0] + eps * diff[&slot.h_b.0];
    }
    cr.set(ZkStream::FreeRegion, 0, h2);

    // 4. Lane 0's merged-round pads.
    let layout = pcs
        .zk_level_zero_layout()
        .expect("zero-knowledge parameters");
    let r_len = layout.min_ext_len();
    let t = pcs.num_ntts();
    let t0 = layout.level0_queries;
    let mut ext: Vec<Vec<F128>> = (0..t)
        .map(|l| seed_words(seed, ZkStream::LevelZeroExtension, l as u64, r_len))
        .collect();
    let probe = prove2(cr.instance());
    let pads = layout.merged_round_pads();
    for (k, (s1, s2)) in merged_words(run1)
        .into_iter()
        .zip(merged_words(&probe))
        .enumerate()
    {
        // Both proofs so far used the seed's pad `p`: `m = sent + p`.
        ext[0][pads.start + k] += s1 + s2;
    }
    let set_ext = |cr: &mut CoupledRandomness, ext: &[Vec<F128>]| {
        for (l, e) in ext.iter().enumerate() {
            cr.set(ZkStream::LevelZeroExtension, l as u64, e.clone());
        }
    };
    set_ext(&mut cr, &ext);

    // 5. The claim masks.
    let probe = prove2(cr.instance());
    let (tr1, tr2) = (
        run1.level_zero.as_ref().expect("proof 1 has its trace"),
        probe.level_zero.as_ref().expect("the probe has its trace"),
    );
    assert_eq!(tr1.zeta_prime, tr2.zeta_prime, "fixed coins");
    for (l, e) in ext.iter_mut().enumerate() {
        e[t0] += tr1.masked_a[l] + tr2.masked_a[l];
        e[t0 + 1] += tr1.masked_c[l] + tr2.masked_c[l];
    }
    set_ext(&mut cr, &ext);

    // 6. The query masks.
    let probe = prove2(cr.instance());
    let tr2 = probe.level_zero.as_ref().expect("the probe has its trace");
    assert_eq!(tr1.queries_0, tr2.queries_0, "fixed coins");
    let mut first: Vec<(usize, usize)> = Vec::new();
    for (i, &x) in tr1.queries_0.iter().enumerate() {
        if !first.iter().any(|&(y, _)| y == x) {
            first.push((x, i));
        }
    }
    let s = first.len();
    assert!(s <= t0);
    let (log_dim, rate) = (pcs.log_dim(), pcs.log_inv_rate);
    let rows1 = &run1.proof.level_zero.ligerito.initial_proof.opened_rows;
    let rows2 = &probe.proof.level_zero.ligerito.initial_proof.opened_rows;
    let system: Vec<Vec<F128>> = first
        .iter()
        .map(|&(x, _)| level_zero_novel_prefix(log_dim, rate, x, s))
        .collect();
    let rhs: Vec<Vec<F128>> = first
        .iter()
        .map(|&(_, i)| (0..t).map(|l| rows1[i][l] + rows2[i][l]).collect())
        .collect();
    let shift = solve(system, rhs);
    for (j, per_lane) in shift.iter().enumerate() {
        for (l, &v) in per_lane.iter().enumerate() {
            ext[l][j] += v;
        }
    }
    set_ext(&mut cr, &ext);

    // 7. The mask lanes.
    let probe = prove2(cr.instance());
    let tr2 = probe.level_zero.as_ref().expect("the probe has its trace");
    let d = 1usize << log_dim;
    let mut lanes: Vec<Vec<F128>> = (0..2u64)
        .map(|i| seed_words(seed, ZkStream::LevelZeroMaskLane, i, d + r_len))
        .collect();
    let zeta: F256 = tr1.zeta;
    let shift_at = |pos: usize, a: F256, b: F256, lanes: &mut [Vec<F128>]| {
        let delta = zeta * (a + b);
        lanes[0][pos] += delta.c0;
        lanes[1][pos] += delta.c1;
    };
    for i in 0..d {
        shift_at(i, tr1.f1[i], tr2.f1[i], &mut lanes);
    }
    for i in 0..r_len {
        shift_at(d + i, tr1.s1[i], tr2.s1[i], &mut lanes);
    }
    for (i, lane) in lanes.into_iter().enumerate() {
        cr.set(ZkStream::LevelZeroMaskLane, i as u64, lane);
    }
    cr
}

// ---------------------------------------------------------------------------
// The audit table: every field of the bundle and its category.
// ---------------------------------------------------------------------------

/// The category of every leaf path of a zero-knowledge bundle. A path not
/// listed here fails the audit.
pub fn audit_table() -> BTreeMap<&'static str, Category> {
    use Category::*;
    let f128 = |p: &'static str| -> [&'static str; 2] {
        // Leaked strings: the table is built once per test.
        [
            Box::leak(format!("{p}.hi").into_boxed_str()),
            Box::leak(format!("{p}.lo").into_boxed_str()),
        ]
    };
    let f256 = |p: &'static str| -> [&'static str; 4] {
        [
            Box::leak(format!("{p}.c0.hi").into_boxed_str()),
            Box::leak(format!("{p}.c0.lo").into_boxed_str()),
            Box::leak(format!("{p}.c1.hi").into_boxed_str()),
            Box::leak(format!("{p}.c1.lo").into_boxed_str()),
        ]
    };
    let mut t: BTreeMap<&'static str, Category> = BTreeMap::new();
    // The statement's public parameters; the cap is a hash over salted
    // leaves.
    for p in [
        "commitment.params.m",
        "commitment.params.log_inv_rate",
        "commitment.params.log_batch_size",
        "commitment.params.profile",
        "commitment.params.num_lanes",
        "commitment.params.merkle_hash",
    ] {
        t.insert(p, Public);
    }
    t.insert("commitment.cap[][]", SaltedHash);
    // Proof-of-work nonces: functions of the transcript's coins only.
    for p in [
        "proof.boolean.lincheck.grinding_nonces[]",
        "proof.boolean.zerocheck.grinding_nonces[]",
        "proof.level_zero.level_zero.claim_mask_nonce",
        "proof.level_zero.ligerito.claim_batch_grinding_nonces[]",
        "proof.level_zero.ligerito.consistency_batch_grinding_nonces[]",
        "proof.level_zero.ligerito.grinding_nonces[]",
        "proof.opening.batching_nonces[]",
        "proof.opening.frobenius.anchor.grinding_nonces[]",
        "proof.opening.frobenius.gamma_grinding_nonce",
        "proof.opening.frobenius.round_grinding_nonces[]",
        "proof.opening.merged_round_nonces[]",
        "proof.opening.ring_switches[].grinding_nonce",
        "proof.triple_check.batching_nonce",
        "proof.triple_check.triple_nonce",
        "proof.wiring.bus.fingerprint_nonce[]",
        "proof.wiring.bus.gkr.grinding_nonces[]",
        "proof.wiring.gkr.grinding_nonces[]",
        // Always empty in zero-knowledge mode: the lincheck's reported
        // matrix values are omitted, the profile has no fold grinding and
        // no out-of-domain sample, and every Ligerito round is in F256.
        "proof.boolean.lincheck.matrix_evals[]",
        "proof.level_zero.ligerito.fold_grinding_nonces[]",
        "proof.level_zero.ligerito.ood_values[]",
        "proof.level_zero.ligerito.sumcheck_transcript[]",
    ] {
        t.insert(p, Public);
    }
    // The Frobenius / multipoint assist (weights, points and coins only)
    // and the wiring permutation's evaluation (public σ).
    for p in [
        "proof.opening.frobenius.anchor.rounds[][]",
        "proof.opening.frobenius.anchor.v",
        "proof.opening.frobenius.group_values[]",
        "proof.opening.frobenius.rounds[][]",
        "proof.opening.frobenius.values[][]",
        "proof.wiring.gkr.s_sigma_eval",
    ] {
        for q in f128(p) {
            t.insert(q, Public);
        }
    }
    // One-time padded messages, uniform answers and blinded values.
    for p in [
        "proof.boolean.lincheck.rounds[][]",
        "proof.boolean.lincheck.z_partial[]",
        "proof.boolean.zerocheck.final_a_eval",
        "proof.boolean.zerocheck.final_b_eval",
        "proof.boolean.zerocheck.final_c_eval",
        "proof.boolean.zerocheck.multilinear_rounds[][]",
        "proof.boolean.zerocheck.round1_ab[]",
        "proof.boolean.zerocheck.round1_c[]",
        "proof.level_zero.level_zero.tau",
        "proof.level_zero.ligerito.final_proof.opened_rows[][]",
        "proof.level_zero.ligerito.final_proof.yr[]",
        "proof.level_zero.ligerito.initial_proof.opened_rows[][]",
        "proof.level_zero.ligerito.recursive_proofs[].opened_rows[][]",
        "proof.opening.merged_rounds[][]",
        "proof.opening.ring_switches[].s_hat_v[]",
        "proof.triple_check.triple_openings[][]",
        "proof.wiring.bus.gather[]",
        "proof.wiring.bus.gkr.layers[].rounds[][]",
        "proof.wiring.bus.gkr.layers[].vl0",
        "proof.wiring.bus.gkr.layers[].vl0_2",
        "proof.wiring.bus.gkr.layers[].vl1",
        "proof.wiring.bus.gkr.layers[].vl1_2",
        "proof.wiring.bus.gkr.layers[].vr0",
        "proof.wiring.bus.gkr.layers[].vr0_2",
        "proof.wiring.bus.gkr.layers[].vr1",
        "proof.wiring.bus.gkr.layers[].vr1_2",
        "proof.wiring.bus.gkr.top_inv",
        "proof.wiring.bus.gkr.top_inv2",
        "proof.wiring.bus.gkr.top_lhs",
        "proof.wiring.bus.gkr.top_lhs2",
        "proof.wiring.bus.gkr.top_rhs",
        "proof.wiring.bus.gkr.top_rhs2",
        "proof.wiring.gather[]",
        "proof.wiring.gkr.f_eval",
        "proof.wiring.gkr.g_eval",
        "proof.wiring.gkr.layers[].rounds[][]",
        "proof.wiring.gkr.layers[].vl0",
        "proof.wiring.gkr.layers[].vl0_2",
        "proof.wiring.gkr.layers[].vl1",
        "proof.wiring.gkr.layers[].vl1_2",
        "proof.wiring.gkr.layers[].vr0",
        "proof.wiring.gkr.layers[].vr0_2",
        "proof.wiring.gkr.layers[].vr1",
        "proof.wiring.gkr.layers[].vr1_2",
        "proof.wiring.gkr.top_inv",
        "proof.wiring.gkr.top_inv2",
        "proof.wiring.gkr.top_lhs",
        "proof.wiring.gkr.top_lhs2",
        "proof.wiring.gkr.top_rhs",
        "proof.wiring.gkr.top_rhs2",
    ] {
        for q in f128(p) {
            t.insert(q, Masked);
        }
    }
    for p in [
        "proof.level_zero.level_zero.omega",
        "proof.level_zero.level_zero.s_star[]",
        "proof.level_zero.ligerito.sumcheck_transcript_f256[].u_0",
        "proof.level_zero.ligerito.sumcheck_transcript_f256[].u_2",
    ] {
        for q in f256(p) {
            t.insert(q, Masked);
        }
    }
    // The absent bus of a circuit without one (the shape is public).
    t.insert("proof.wiring.bus", Public);
    // A grand-product layer without rounds (the top layer).
    t.insert("proof.wiring.gkr.layers[].rounds[]", Masked);
    t.insert("proof.wiring.bus.gkr.layers[].rounds[]", Masked);
    // Hashes of the levels >= 1, which commit functions of the uniform
    // masked fold `f*` (deterministic, unsalted).
    for p in [
        "proof.level_zero.ligerito.recursive_caps[][][]",
        "proof.level_zero.ligerito.recursive_proofs[].merkle_proof[][]",
        "proof.level_zero.ligerito.final_proof.merkle_proof[][]",
    ] {
        t.insert(p, Masked);
    }
    // Hashes over the salted level-0 leaves.
    for p in [
        "proof.level_zero.ligerito.initial_cap[][]",
        "proof.level_zero.ligerito.initial_proof.merkle_proof[][]",
    ] {
        t.insert(p, SaltedHash);
    }
    t
}

/// Every distinct leaf path of a bundle.
pub fn paths(bundle: &ZkCircuitProofBundle) -> BTreeSet<String> {
    bundle_leaves(bundle).into_iter().map(|(p, _)| p).collect()
}

/// Every leaf of a bundle with its category; panics listing every path the
/// audit table does not classify, and every table entry the bundle lacks.
pub fn audited(bundle: &ZkCircuitProofBundle) -> Vec<(String, Value, Category)> {
    let table = audit_table();
    let leaves = bundle_leaves(bundle);
    let found: BTreeSet<&str> = leaves.iter().map(|(p, _)| p.as_str()).collect();
    let unclassified: Vec<&&str> = found.iter().filter(|p| !table.contains_key(**p)).collect();
    assert!(
        unclassified.is_empty(),
        "fields of the proof bundle without an audit category: {unclassified:#?}"
    );
    // A circuit without a bus has `proof.wiring.bus = None` (one leaf) and
    // none of the bus's fields.
    let no_bus = found.contains("proof.wiring.bus");
    let stale: Vec<&&str> = table
        .keys()
        .filter(|p| !found.contains(**p))
        .filter(|p| !(no_bus && p.starts_with("proof.wiring.bus.")))
        .filter(|p| no_bus || **p != "proof.wiring.bus")
        .collect();
    assert!(
        stale.is_empty(),
        "audit entries for fields the bundle does not have: {stale:#?}"
    );
    leaves
        .into_iter()
        .map(|(p, v)| {
            let c = table[p.as_str()];
            (p, v, c)
        })
        .collect()
}

/// Paths (with counts) where two audited bundles differ, per category.
pub fn differences(
    x: &[(String, Value, Category)],
    y: &[(String, Value, Category)],
) -> BTreeMap<Category, BTreeMap<String, usize>> {
    assert_eq!(x.len(), y.len(), "same shape");
    let mut out: BTreeMap<Category, BTreeMap<String, usize>> = BTreeMap::new();
    for ((p, a, c), (q, b, _)) in x.iter().zip(y) {
        assert_eq!(p, q, "same leaf order");
        if a != b {
            *out.entry(*c).or_default().entry(p.clone()).or_default() += 1;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The wire bytes: every byte of an encoded bundle, by field.
// ---------------------------------------------------------------------------

/// Bytes of the zero-knowledge bundle's header: magic, version, flavor,
/// zero-knowledge format version, mode.
pub const WIRE_HEADER_BYTES: usize = 9;

/// What a span of the wire bytes encodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpanKind {
    /// A header byte (magic, version, flavor, format, mode).
    Header,
    /// The 8-byte length prefix of a sequence (its value is the shape).
    Length,
    /// The 1-byte tag of an optional field (`None` or `Some`).
    OptionTag,
    /// The 4-byte index of an enum variant.
    Variant,
    /// A value: an integer, a bool, a byte of a hash, a word of a field
    /// element.
    Data,
}

/// One encoded primitive of a bundle: the field path (named as in
/// [`bundle_leaves`]), its byte range on the wire, and what it encodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireSpan {
    pub path: String,
    pub start: usize,
    pub len: usize,
    pub kind: SpanKind,
    /// The value of a length prefix (the sequence's length); 0 otherwise.
    pub length: u64,
}

impl WireSpan {
    /// The span's audit category: shape bytes (header, lengths, tags) are
    /// public; a value takes its field's category ([`audit_table`]).
    pub fn category(&self, table: &BTreeMap<&'static str, Category>) -> Category {
        match self.kind {
            SpanKind::Data | SpanKind::Variant => *table
                .get(self.path.as_str())
                .unwrap_or_else(|| panic!("no audit category for wire field {}", self.path)),
            SpanKind::Header | SpanKind::Length | SpanKind::OptionTag => Category::Public,
        }
    }
}

/// A serde serializer that writes the payload exactly as the bundle's
/// bincode encoding does (fixed-width little-endian integers, `u64` lengths,
/// `u32` variant indices, one-byte option tags) and records the span of
/// every primitive under its field path.
struct Recorder {
    out: Vec<u8>,
    spans: Vec<WireSpan>,
    path: String,
}

#[derive(Debug)]
struct RecordError(String);

impl std::fmt::Display for RecordError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RecordError {}

impl serde::ser::Error for RecordError {
    fn custom<T: std::fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

impl Recorder {
    fn put(&mut self, bytes: &[u8], kind: SpanKind, length: u64) {
        self.spans.push(WireSpan {
            path: self.path.clone(),
            start: self.out.len(),
            len: bytes.len(),
            kind,
            length,
        });
        self.out.extend_from_slice(bytes);
    }

    /// Run `f` with `suffix` appended to the path (`.name` or `[]`).
    fn nested<R>(&mut self, suffix: &str, f: impl FnOnce(&mut Self) -> R) -> R {
        let saved = self.path.len();
        if suffix.starts_with('[') || self.path.is_empty() {
            self.path.push_str(suffix);
        } else {
            self.path.push('.');
            self.path.push_str(suffix);
        }
        let r = f(self);
        self.path.truncate(saved);
        r
    }
}

use serde::ser::{
    Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    SerializeTupleStruct, SerializeTupleVariant, Serializer,
};

macro_rules! data {
    ($name:ident, $t:ty) => {
        fn $name(self, v: $t) -> Result<(), RecordError> {
            self.put(&v.to_le_bytes(), SpanKind::Data, 0);
            Ok(())
        }
    };
}

impl Serializer for &mut Recorder {
    type Ok = ();
    type Error = RecordError;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    fn serialize_bool(self, v: bool) -> Result<(), RecordError> {
        self.put(&[u8::from(v)], SpanKind::Data, 0);
        Ok(())
    }
    data!(serialize_i8, i8);
    data!(serialize_i16, i16);
    data!(serialize_i32, i32);
    data!(serialize_i64, i64);
    data!(serialize_i128, i128);
    data!(serialize_u8, u8);
    data!(serialize_u16, u16);
    data!(serialize_u32, u32);
    data!(serialize_u64, u64);
    data!(serialize_u128, u128);
    data!(serialize_f32, f32);
    data!(serialize_f64, f64);
    fn serialize_char(self, v: char) -> Result<(), RecordError> {
        let mut b = [0u8; 4];
        self.put(v.encode_utf8(&mut b).as_bytes(), SpanKind::Data, 0);
        Ok(())
    }
    fn serialize_str(self, v: &str) -> Result<(), RecordError> {
        self.serialize_bytes(v.as_bytes())
    }
    fn serialize_bytes(self, v: &[u8]) -> Result<(), RecordError> {
        self.put(
            &(v.len() as u64).to_le_bytes(),
            SpanKind::Length,
            v.len() as u64,
        );
        self.nested("[]", |r| r.put(v, SpanKind::Data, 0));
        Ok(())
    }
    fn serialize_none(self) -> Result<(), RecordError> {
        self.put(&[0], SpanKind::OptionTag, 0);
        Ok(())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<(), RecordError> {
        self.put(&[1], SpanKind::OptionTag, 0);
        v.serialize(self)
    }
    fn serialize_unit(self) -> Result<(), RecordError> {
        Ok(())
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<(), RecordError> {
        Ok(())
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        index: u32,
        _: &'static str,
    ) -> Result<(), RecordError> {
        self.put(&index.to_le_bytes(), SpanKind::Variant, 0);
        Ok(())
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        v: &T,
    ) -> Result<(), RecordError> {
        v.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        index: u32,
        variant: &'static str,
        v: &T,
    ) -> Result<(), RecordError> {
        self.put(&index.to_le_bytes(), SpanKind::Variant, 0);
        self.nested(variant, |r| v.serialize(r))
    }
    fn serialize_seq(self, len: Option<usize>) -> Result<Self, RecordError> {
        let len = len.ok_or_else(|| RecordError("a sequence without a length".into()))?;
        self.put(&(len as u64).to_le_bytes(), SpanKind::Length, len as u64);
        Ok(self)
    }
    fn serialize_tuple(self, _: usize) -> Result<Self, RecordError> {
        Ok(self)
    }
    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Self, RecordError> {
        Ok(self)
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        index: u32,
        variant: &'static str,
        _: usize,
    ) -> Result<Self, RecordError> {
        self.put(&index.to_le_bytes(), SpanKind::Variant, 0);
        self.path.push('.');
        self.path.push_str(variant);
        Ok(self)
    }
    fn serialize_map(self, len: Option<usize>) -> Result<Self, RecordError> {
        let len = len.ok_or_else(|| RecordError("a map without a length".into()))?;
        self.put(&(len as u64).to_le_bytes(), SpanKind::Length, len as u64);
        Ok(self)
    }
    fn serialize_struct(self, _: &'static str, _: usize) -> Result<Self, RecordError> {
        Ok(self)
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        index: u32,
        variant: &'static str,
        _: usize,
    ) -> Result<Self, RecordError> {
        self.put(&index.to_le_bytes(), SpanKind::Variant, 0);
        self.path.push('.');
        self.path.push_str(variant);
        Ok(self)
    }
}

impl SerializeSeq for &mut Recorder {
    type Ok = ();
    type Error = RecordError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecordError> {
        self.nested("[]", |r| v.serialize(r))
    }
    fn end(self) -> Result<(), RecordError> {
        Ok(())
    }
}

impl SerializeTuple for &mut Recorder {
    type Ok = ();
    type Error = RecordError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecordError> {
        self.nested("[]", |r| v.serialize(r))
    }
    fn end(self) -> Result<(), RecordError> {
        Ok(())
    }
}

impl SerializeTupleStruct for &mut Recorder {
    type Ok = ();
    type Error = RecordError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecordError> {
        self.nested("[]", |r| v.serialize(r))
    }
    fn end(self) -> Result<(), RecordError> {
        Ok(())
    }
}

/// Variant payloads extend the path by the variant's name, which `end`
/// removes again.
fn pop_segment(path: &mut String) {
    let at = path.rfind('.').unwrap_or(0);
    path.truncate(at);
}

impl SerializeTupleVariant for &mut Recorder {
    type Ok = ();
    type Error = RecordError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecordError> {
        self.nested("[]", |r| v.serialize(r))
    }
    fn end(self) -> Result<(), RecordError> {
        pop_segment(&mut self.path);
        Ok(())
    }
}

impl SerializeMap for &mut Recorder {
    type Ok = ();
    type Error = RecordError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, k: &T) -> Result<(), RecordError> {
        self.nested("{key}", |r| k.serialize(r))
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecordError> {
        self.nested("{value}", |r| v.serialize(r))
    }
    fn end(self) -> Result<(), RecordError> {
        Ok(())
    }
}

impl SerializeStruct for &mut Recorder {
    type Ok = ();
    type Error = RecordError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        v: &T,
    ) -> Result<(), RecordError> {
        self.nested(key, |r| v.serialize(r))
    }
    fn end(self) -> Result<(), RecordError> {
        Ok(())
    }
}

impl SerializeStructVariant for &mut Recorder {
    type Ok = ();
    type Error = RecordError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        v: &T,
    ) -> Result<(), RecordError> {
        self.nested(key, |r| v.serialize(r))
    }
    fn end(self) -> Result<(), RecordError> {
        pop_segment(&mut self.path);
        Ok(())
    }
}

/// The wire bytes of `bundle` ([`ZkCircuitProofBundle::to_bytes`]) and the
/// span of every encoded primitive, header included. Panics unless the
/// recorded encoding is byte-identical to the bundle's own and the spans
/// tile the bytes exactly (every byte belongs to one span).
pub fn wire_spans(bundle: &ZkCircuitProofBundle) -> (Vec<u8>, Vec<WireSpan>) {
    let bytes = bundle.to_bytes();
    let header = ["magic"; 5]
        .into_iter()
        .chain(["version", "flavor", "zk_format", "mode"]);
    let mut spans: Vec<WireSpan> = header
        .enumerate()
        .map(|(i, name)| WireSpan {
            path: format!("header.{name}"),
            start: i,
            len: 1,
            kind: SpanKind::Header,
            length: 0,
        })
        .collect();
    let mut rec = Recorder {
        out: bytes[..WIRE_HEADER_BYTES].to_vec(),
        spans: Vec::new(),
        path: String::new(),
    };
    bundle.serialize(&mut rec).expect("the bundle records");
    assert_eq!(
        rec.out, bytes,
        "the recorded encoding is the bundle's wire encoding"
    );
    spans.append(&mut rec.spans);
    let mut at = 0;
    for s in &spans {
        assert_eq!(s.start, at, "spans tile the bytes ({})", s.path);
        at += s.len;
    }
    assert_eq!(at, bytes.len(), "spans cover every byte");
    (bytes, spans)
}

/// [`wire_spans`] with the audit category of every span. Panics on a value
/// whose field the audit table does not classify, and on a table entry that
/// is neither a value of the bundle nor one of its empty sequences.
pub fn wire_audited(bundle: &ZkCircuitProofBundle) -> (Vec<u8>, Vec<(WireSpan, Category)>) {
    let table = audit_table();
    let (bytes, spans) = wire_spans(bundle);
    let mut named: BTreeSet<String> = BTreeSet::new();
    let audited: Vec<(WireSpan, Category)> = spans
        .into_iter()
        .map(|s| {
            match s.kind {
                SpanKind::Data | SpanKind::Variant => {
                    named.insert(s.path.clone());
                }
                // An empty sequence holds no value; its table entry is the
                // field's path with `[]`.
                SpanKind::Length if s.length == 0 => {
                    named.insert(format!("{}[]", s.path));
                }
                // `None` is a value of its own (the shape says the field is
                // absent).
                SpanKind::OptionTag if bytes[s.start] == 0 => {
                    named.insert(s.path.clone());
                }
                _ => {}
            }
            let c = s.category(&table);
            (s, c)
        })
        .collect();
    let no_bus = named.contains("proof.wiring.bus");
    let stale: Vec<&&str> = table
        .keys()
        .filter(|p| !named.contains(**p))
        .filter(|p| !(no_bus && p.starts_with("proof.wiring.bus.")))
        .filter(|p| no_bus || **p != "proof.wiring.bus")
        // A sequence that is empty in one layer and not in another (the
        // grand product's top layer has no rounds) is named by both forms.
        .filter(|p| !p.ends_with("[]") || !named.iter().any(|n| n.starts_with(*p)))
        .collect();
    assert!(
        stale.is_empty(),
        "audit entries the wire bytes do not have: {stale:#?}"
    );
    for (s, _) in audited.iter().filter(|(s, _)| s.kind == SpanKind::Length) {
        // Every length prefix belongs to a field the table knows (by its
        // values or, when empty, by the field's own entry).
        let known = table.contains_key(format!("{}[]", s.path).as_str())
            || table
                .keys()
                .any(|k| k.starts_with(&format!("{}[]", s.path)));
        assert!(
            known,
            "a sequence the audit table does not know: {}",
            s.path
        );
    }
    (bytes, audited)
}

/// The sequences that are empty in `bundle`, by path.
pub fn empty_sequences(spans: &[WireSpan]) -> BTreeSet<String> {
    spans
        .iter()
        .filter(|s| s.kind == SpanKind::Length && s.length == 0)
        .map(|s| s.path.clone())
        .collect()
}

/// Where the wire bytes of two audited bundles differ, per category and
/// path (the count of differing spans). Two bundles of different layout (a
/// different length anywhere) differ in a public shape byte, reported under
/// `"<layout>"`.
pub fn wire_differences(
    x: &(Vec<u8>, Vec<(WireSpan, Category)>),
    y: &(Vec<u8>, Vec<(WireSpan, Category)>),
) -> BTreeMap<Category, BTreeMap<String, usize>> {
    let mut out: BTreeMap<Category, BTreeMap<String, usize>> = BTreeMap::new();
    let layout = |v: &[(WireSpan, Category)]| -> Vec<(String, usize, usize, SpanKind)> {
        v.iter()
            .map(|(s, _)| (s.path.clone(), s.start, s.len, s.kind))
            .collect()
    };
    if x.0.len() != y.0.len() || layout(&x.1) != layout(&y.1) {
        out.entry(Category::Public)
            .or_default()
            .insert("<layout>".to_string(), 1);
        return out;
    }
    for (s, c) in &x.1 {
        let r = s.start..s.start + s.len;
        if x.0[r.clone()] != y.0[r] {
            *out.entry(*c)
                .or_default()
                .entry(s.path.clone())
                .or_default() += 1;
        }
    }
    out
}
