//! Tests of the masked fold of the zero-knowledge level-0 prover.
//!
//! The production opening (claim masks, masked fold, level-0 queries on
//! salted leaves, clear levels `≥ 1`) is checked bit for bit against the
//! test-only reference prover of the level-0 verifier tests, end to end
//! through the zero-knowledge merged opening and its verifier (honest round
//! trip, one-bit tampering of every message class), with a zero mask row
//! against the plain fold, for pad independence (two mask rows, same
//! witness and coins) and for coupling (two committed vectors with the same
//! public claim and coupled randomness give the same messages).

use std::{
    sync::atomic::Ordering,
    time::{Duration, Instant},
};

use super::{
    eq_residual, recursive_verifier_with_basis_succinct_zk, split_coordinates,
    zk_claim_masks::{LaneFoldState, prove_level_zero_claim_masks},
    zk_claim_masks_tests::{
        DENSE_LOG, M, MERGED_LABEL, Merged, claim_of, dot128, flip, fold_low, layout_of, target_of,
    },
    zk_level_zero::{LevelZeroDomain, LevelZeroZkProof},
    zk_level_zero_tests::{
        DOMAIN, Fault, Instance, SEED, Shape, dot, prove, secure_zk_m22, small_shape, word_bytes,
    },
    zk_masked_fold::{
        LevelZeroLeaves, LevelZeroZkOpening, MaskRow, MaskedFoldCoins, masked_fold_with,
        prove_level_zero_zk,
    },
};
use crate::{
    challenger::{Challenger, FsChallenger, RandomChallenger},
    field::{F128, F256},
    merkle::{Hash, cap_layer, merkle_tree_salted},
    ntt::additive_ntt_f128::AdditiveNttF128,
    pcs::{
        DirectEqInd, LOG_PACKING, LevelZeroExtension, MaskedEvalClaim, MergedOpenProof,
        MergedOpenProofZk, OpeningGrinding, PackedDirectClaim, PackedDirectClaimRef, PaddingSpec,
        PcsOpenError, PcsParams, ZkInnerOpenInput,
        commit::{commit_lane_major, commit_lane_major_extended, commit_lane_major_masked},
        ligerito::{
            FOLD_LOOKAHEAD_OVERRIDE, LigeritoProfile, LigeritoProof, LigeritoSecurityConfig,
            embedded_initial_k, embedded_security_config, ligero_commit, prover_config_for,
            verifier_config_for,
        },
        open_batch_merged_with_sparse, open_batch_merged_zk, verify_batch_merged_with_sparse,
        verify_batch_merged_zk,
    },
    test_rng::Rng,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The zero-knowledge level-0 verifier on an instance's public claim.
fn verify_instance<Ch: Challenger>(
    shape: &Shape,
    inst: &Instance,
    ligerito: &LigeritoProof,
    level_zero: &LevelZeroZkProof,
    cap: &[Hash],
    ch: &mut Ch,
) -> bool {
    let d_log = shape.log_dim();
    let mut rho_rot = inst.rho[d_log..].to_vec();
    rho_rot.extend_from_slice(&inst.rho[..d_log]);
    let scale = F256::from(inst.v);
    recursive_verifier_with_basis_succinct_zk(
        &shape.vcfg,
        ligerito,
        level_zero,
        &inst.statement(shape),
        shape.log_n(),
        inst.target,
        cap,
        shape.t(),
        |ris, residual_log| eq_residual(&rho_rot, ris, residual_log, scale),
        ch,
    )
}

/// The production opening through the public entry point, on the masked
/// commit of an instance with mask-row seed `seed`.
fn produce<Ch: Challenger>(
    shape: &Shape,
    inst: &Instance,
    seed: &[u8; 32],
    ch: &mut Ch,
) -> (LevelZeroZkOpening, Vec<Hash>) {
    let (commitment, pd, masks) = commit_lane_major_masked(
        &inst.q,
        &inst.ext,
        shape.ext_len,
        &crate::zk::ZkRandomness::from_seed(*seed),
        &shape.params,
    );
    let ext = LevelZeroExtension::new(&inst.ext, shape.ext_len, layout_of(shape));
    let input = ZkInnerOpenInput {
        q: inst.q.clone(),
        claim: claim_of(inst),
        q_eval: fold_low(&inst.q, &inst.rho)[0],
        lane_values: None,
    };
    let opening = prove_level_zero_zk(&shape.pcfg, input, &ext, &pd, &masks, ch)
        .expect("non-zero challenges");
    (opening, commitment.cap)
}

fn random_mask_row(shape: &Shape, rng: &mut Rng) -> MaskRow {
    let d = 1usize << shape.log_dim();
    MaskRow {
        data: [rng.f128_vec(d), rng.f128_vec(d)],
        ext: [rng.f128_vec(shape.ext_len), rng.f128_vec(shape.ext_len)],
    }
}

fn copy_row(row: &MaskRow) -> MaskRow {
    MaskRow {
        data: row.data.clone(),
        ext: row.ext.clone(),
    }
}

/// `g` as F256 words: `G_0 + u·G_1` over a part of the mask row.
fn as_f256(part: &[Vec<F128>; 2]) -> Vec<F256> {
    part[0]
        .iter()
        .zip(&part[1])
        .map(|(&a, &b)| F256::new(a, b))
        .collect()
}

/// A level-0 commitment built in the test from explicit pieces: the
/// extended data codeword, the mask row encoded like data lanes, the given
/// salt words, and the salted tree over them.
struct Leaves {
    codeword: Vec<F128>,
    tails: Vec<[F128; 3]>,
    tree: Vec<Hash>,
    cap: Vec<Hash>,
}

fn leaves_for(shape: &Shape, q: &[F128], ext: &[F128], row: &MaskRow, salts: &[F128]) -> Leaves {
    let (_, pd) = commit_lane_major_extended(q, ext, shape.ext_len, &shape.params);
    let codeword = pd.codeword.to_vec();
    let two = PcsParams {
        m: LOG_PACKING + 1 + shape.log_dim(),
        log_inv_rate: shape.params.log_inv_rate,
        log_batch_size: 1,
        profile: LigeritoProfile::default(),
        num_lanes: Some(2),
        merkle_hash: shape.params.merkle_hash,
        zk: true,
    };
    let (_, mask_pd) =
        commit_lane_major_extended(&row.data.concat(), &row.ext.concat(), shape.ext_len, &two);
    let n = codeword.len() / shape.t();
    assert_eq!(salts.len(), n);
    let tails: Vec<[F128; 3]> = (0..n)
        .map(|x| {
            [
                mask_pd.codeword[2 * x],
                mask_pd.codeword[2 * x + 1],
                salts[x],
            ]
        })
        .collect();
    let flat: Vec<F128> = tails.iter().flatten().copied().collect();
    let tree = merkle_tree_salted(
        &word_bytes(&codeword),
        n,
        &word_bytes(&flat),
        shape.pcfg.merkle_hash,
    );
    let cap = cap_layer(&tree, n, shape.pcfg.level_zero_cap_depth()).to_vec();
    Leaves {
        codeword,
        tails,
        tree,
        cap,
    }
}

/// Claim masks and lane fold, then the masked fold on explicit leaves.
fn run_explicit<Ch: Challenger>(
    shape: &Shape,
    q: &[F128],
    ext_words: &[F128],
    claim: &MaskedEvalClaim,
    row: MaskRow,
    leaves: &Leaves,
    ch: &mut Ch,
) -> (LaneFoldState, LevelZeroZkOpening, MaskedFoldCoins) {
    let ext = LevelZeroExtension::new(ext_words, shape.ext_len, layout_of(shape));
    let state = prove_level_zero_claim_masks(&shape.pcfg, q, &ext, claim, None, &leaves.cap, ch)
        .expect("non-zero ζ'");
    let tail = |x: usize| leaves.tails[x];
    let level0 = LevelZeroLeaves {
        codeword: &leaves.codeword,
        t: shape.t(),
        tail: &tail,
        tree: &leaves.tree,
    };
    let (opening, coins) =
        masked_fold_with(&shape.pcfg, state.clone(), row, &level0, ch).expect("non-zero ζ");
    (state, opening, coins)
}

/// Solve `A·X = B` over F128 (`A` square and invertible, `B` with several
/// columns) by Gauss–Jordan elimination.
fn solve(mut a: Vec<Vec<F128>>, mut b: Vec<Vec<F128>>) -> Vec<Vec<F128>> {
    let n = a.len();
    for col in 0..n {
        let p = (col..n)
            .find(|&r| !a[r][col].is_zero())
            .expect("invertible system");
        a.swap(col, p);
        b.swap(col, p);
        let inv = a[col][col].inv();
        for v in a[col].iter_mut() {
            *v *= inv;
        }
        for v in b[col].iter_mut() {
            *v *= inv;
        }
        let (pivot_a, pivot_b) = (a[col].clone(), b[col].clone());
        for r in 0..n {
            if r == col || a[r][col].is_zero() {
                continue;
            }
            let f = a[r][col];
            for (v, &p) in a[r].iter_mut().zip(&pivot_a) {
                *v += f * p;
            }
            for (v, &p) in b[r].iter_mut().zip(&pivot_b) {
                *v += f * p;
            }
        }
    }
    b
}

fn flip256(x: F256, bit: usize) -> F256 {
    if bit < 128 {
        F256::new(flip(x.c0, bit), x.c1)
    } else {
        F256::new(x.c0, flip(x.c1, bit - 128))
    }
}

// ---------------------------------------------------------------------------
// Against the reference prover
// ---------------------------------------------------------------------------

/// The production opening (public entry point: claim masks, masked fold,
/// level-0 queries, clear levels with the alternating fold schedule) is the
/// reference prover's opening bit for bit, with the look-ahead schedule
/// forced on and forced off, and the verifier accepts it.
#[test]
fn production_opening_matches_the_reference_prover() {
    for (name, shape, seed) in [
        ("small", small_shape(), 0x5501u64),
        ("secure_zk m22, 3 of 4 lanes", secure_zk_m22(), 0x5502),
    ] {
        let inst = Instance::new(&shape, &mut Rng::new(seed));
        let reference = prove(&shape, &inst, Fault::None);
        for schedule in [1u8, 2] {
            let (opening, cap) = {
                let _serial = crate::acquire_global_test_lock();
                struct ResetGuard;
                impl Drop for ResetGuard {
                    fn drop(&mut self) {
                        FOLD_LOOKAHEAD_OVERRIDE.store(0, Ordering::Relaxed);
                    }
                }
                FOLD_LOOKAHEAD_OVERRIDE.store(schedule, Ordering::Relaxed);
                let _reset = ResetGuard;
                produce(&shape, &inst, &SEED, &mut FsChallenger::new(DOMAIN))
            };
            assert_eq!(opening.ligerito.initial_cap, reference.cap, "{name}: cap");
            if shape.pcfg.level_zero_cap_depth() == shape.params.level_zero_cap_depth() {
                assert_eq!(cap, reference.cap, "{name}: the commitment's cap");
            }
            assert_eq!(opening.level_zero, reference.zk, "{name}: level-0 messages");
            assert_eq!(opening.ligerito, reference.proof, "{name}: whole opening");
            assert!(
                verify_instance(
                    &shape,
                    &inst,
                    &opening.ligerito,
                    &opening.level_zero,
                    &reference.cap,
                    &mut FsChallenger::new(DOMAIN),
                ),
                "{name}: rejected"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Through the zero-knowledge merged opening, production code only
// ---------------------------------------------------------------------------

fn pd_claim(case: &Merged) -> PackedDirectClaim {
    PackedDirectClaim {
        point: case.pd_point.clone(),
        value: case.pd_value(),
        eq_ind: DirectEqInd::EqPoint(case.pd_point.clone()),
    }
}

/// The zero-knowledge merged opening with the production level-0 opening
/// as its inner opening.
fn prove_production(case: &Merged) -> (MergedOpenProofZk, LevelZeroZkOpening) {
    let ext = case.extension();
    let pads = ext.round_pads().to_vec();
    let inner = |inp: ZkInnerOpenInput, ch: &mut FsChallenger| {
        assert!(inp.lane_values.is_some(), "the merged sum-check passes G_l");
        prove_level_zero_zk(&case.pcfg, inp, &ext, &case.prover_data, &case.masks, ch)
            .expect("non-zero challenges")
    };
    let opening = open_batch_merged_zk(
        case.q.clone(),
        None,
        &case.prover_data,
        &case.commitment,
        &[],
        &[],
        &[],
        &[pd_claim(case)],
        case.sparse(),
        &PaddingSpec::dense(M),
        &case.heights,
        case.n_log,
        &case.pcfg,
        case.grinding,
        &pads,
        inner,
        &mut FsChallenger::new(MERGED_LABEL),
    );
    (opening.proof, opening.inner)
}

/// Honest round trip of the merged opening at m = 22 under `SecureZk` with
/// production code only, with and without opening grinding; the opening is
/// the one the reference continuation produces. One flipped bit in `ω`, in
/// any region of `S*`, in any word of an opened level-0 row (data, mask and
/// salt words; the salt of every row), in a level-0 path, in every later
/// sum-check message, in later caps, rows, paths and the residual, and in
/// every nonce is rejected.
#[test]
fn merged_round_trip_with_production_code_and_one_bit_tampering() {
    for (grinding, full) in [
        (OpeningGrinding::disabled(), true),
        (OpeningGrinding::per_challenge_128(), false),
    ] {
        let case = Merged::new(0x5511, grinding);
        let (merged, opening) = prove_production(&case);
        assert!(
            case.verify_parts(&merged, &opening.ligerito, &opening.level_zero),
            "honest opening rejected"
        );
        let (merged_ref, reference) = case.prove();
        assert_eq!(merged, merged_ref, "merged messages");
        assert_eq!(opening.ligerito, reference.proof, "level-0 opening");
        assert_eq!(opening.level_zero, reference.zk);
        if !full {
            continue;
        }
        let t = case.commitment.params.num_ntts();
        let k = case.vcfg.initial_k;
        let t0 = case.vcfg.queries[0];
        let r_len = case.ext_len;
        let mut count = 0usize;
        let mut rejects = |what: &str, mutate: &dyn Fn(&mut LevelZeroZkOpening)| {
            let mut bad = opening.clone();
            mutate(&mut bad);
            assert_ne!(bad, opening, "no-op mutation: {what}");
            assert!(
                !case.verify_parts(&merged, &bad.ligerito, &bad.level_zero),
                "accepted: {what}"
            );
            count += 1;
        };
        // ω and S*.
        for bit in [0usize, 127, 128, 255] {
            rejects("ω", &|op| {
                op.level_zero.omega = flip256(op.level_zero.omega, bit)
            });
        }
        for j in [0, t0 - 1, t0, t0 + 1, t0 + 2, r_len - 1] {
            for bit in [0usize, 200] {
                rejects("S*", &|op| {
                    op.level_zero.s_star[j] = flip256(op.level_zero.s_star[j], bit)
                });
            }
        }
        rejects("τ", &|op| op.level_zero.tau = flip(op.level_zero.tau, 9));
        rejects("ζ' nonce", &|op| op.level_zero.claim_mask_nonce ^= 1 << 7);
        // Level-0 rows: every word of three rows, one algebraic word and the
        // salt of every row.
        let rows = opening.ligerito.initial_proof.opened_rows.len();
        assert_eq!(rows, t0);
        for i in [0, rows / 2, rows - 1] {
            for w in 0..t + 3 {
                for bit in [0usize, 127] {
                    rejects("row word", &|op| {
                        let row = &mut op.ligerito.initial_proof.opened_rows[i];
                        row[w] = flip(row[w], bit)
                    });
                }
            }
        }
        for i in 0..rows {
            rejects("salt", &|op| {
                let row = &mut op.ligerito.initial_proof.opened_rows[i];
                row[t + 2] = flip(row[t + 2], 77)
            });
            rejects("row word", &|op| {
                let row = &mut op.ligerito.initial_proof.opened_rows[i];
                let w = i % (t + 2);
                row[w] = flip(row[w], 3)
            });
        }
        let paths = opening.ligerito.initial_proof.merkle_proof.len();
        for i in [0, paths - 1] {
            rejects("level-0 path", &|op| {
                op.ligerito.initial_proof.merkle_proof[i][0] ^= 1
            });
        }
        // Every later sum-check message (from the code switch of f* on).
        let msgs = opening.ligerito.sumcheck_transcript_f256.len();
        for j in k..msgs {
            for (part, bit) in [(0usize, 1usize), (0, 130), (1, 2), (1, 250)] {
                rejects("later message", &|op| {
                    let m = &mut op.ligerito.sumcheck_transcript_f256[j];
                    if part == 0 {
                        m.u_0 = flip256(m.u_0, bit)
                    } else {
                        m.u_2 = flip256(m.u_2, bit)
                    }
                });
            }
        }
        // Later caps, rows, paths, the residual.
        for level in 0..opening.ligerito.recursive_caps.len() {
            rejects("later cap", &|op| {
                op.ligerito.recursive_caps[level][0][0] ^= 1
            });
        }
        for level in 0..opening.ligerito.recursive_proofs.len() {
            rejects("later row", &|op| {
                let row = &mut op.ligerito.recursive_proofs[level].opened_rows[0];
                row[0] = flip(row[0], 5)
            });
            rejects("later row", &|op| {
                let rows = &mut op.ligerito.recursive_proofs[level].opened_rows;
                let row = rows.last_mut().unwrap();
                let w = row.len() - 1;
                row[w] = flip(row[w], 100)
            });
            rejects("later path", &|op| {
                op.ligerito.recursive_proofs[level].merkle_proof[0][3] ^= 4
            });
        }
        for i in 0..opening.ligerito.final_proof.yr.len() {
            rejects("residual", &|op| {
                let yr = &mut op.ligerito.final_proof.yr;
                yr[i] = flip(yr[i], 11)
            });
        }
        rejects("final row", &|op| {
            let row = &mut op.ligerito.final_proof.opened_rows[0];
            row[0] = flip(row[0], 0)
        });
        rejects("final path", &|op| {
            op.ligerito.final_proof.merkle_proof[0][0] ^= 1
        });
        // Every nonce. The last claim and consistency nonces precede
        // challenges the opening never uses, so only their proof of work is
        // checked: another nonce that happens to meet the grinding target is
        // a valid proof too (probability `2^-bits` per flip). For those two,
        // some single-bit flip must be rejected; for every other nonce, the
        // first one.
        for i in 0..opening.ligerito.grinding_nonces.len() {
            rejects("query nonce", &|op| op.ligerito.grinding_nonces[i] ^= 1);
        }
        let claim_nonces = opening.ligerito.claim_batch_grinding_nonces.len();
        for i in 0..claim_nonces - 1 {
            rejects("claim nonce", &|op| {
                op.ligerito.claim_batch_grinding_nonces[i] ^= 1
            });
        }
        let consistency_nonces = opening.ligerito.consistency_batch_grinding_nonces.len();
        for i in 0..consistency_nonces - 1 {
            rejects("consistency nonce", &|op| {
                op.ligerito.consistency_batch_grinding_nonces[i] ^= 1
            });
        }
        drop(rejects);
        let some_flip_rejected = |nonce_of: &dyn Fn(&mut LevelZeroZkOpening) -> &mut u64| {
            (0..64).any(|b| {
                let mut bad = opening.clone();
                *nonce_of(&mut bad) ^= 1 << b;
                !case.verify_parts(&merged, &bad.ligerito, &bad.level_zero)
            })
        };
        assert!(
            some_flip_rejected(&|op| &mut op.ligerito.claim_batch_grinding_nonces[claim_nonces - 1]),
            "last claim nonce"
        );
        assert!(
            some_flip_rejected(&|op| {
                &mut op.ligerito.consistency_batch_grinding_nonces[consistency_nonces - 1]
            }),
            "last consistency nonce"
        );
        count += 2;
        eprintln!("merged round trip: {count} tampered openings rejected");
    }
}

// ---------------------------------------------------------------------------
// Zero mask row, pad independence, coupling
// ---------------------------------------------------------------------------

/// With a zero mask row the masked fold sends `ω = 0` and `S* = ζ·S¹`, and
/// commits `ζ·f¹` as the level-1 table (the clear fold scaled by `ζ`): the
/// level-1 cap is the cap of the clear level-1 commit of `ζ·f¹`, the opened
/// mask words are zero, and the opening verifies. With a zero extension too,
/// `τ = 0` and `S* = 0`.
#[test]
fn zero_mask_row_reproduces_the_scaled_clear_fold() {
    for (shape, seed) in [(small_shape(), 0x5521u64), (secure_zk_m22(), 0x5522)] {
        for zero_ext in [true, false] {
            let mut inst = Instance::new(&shape, &mut Rng::new(seed));
            if zero_ext {
                inst.ext.fill(F128::ZERO);
                inst.target = target_of(
                    &shape,
                    &inst.q,
                    &inst.ext,
                    &inst.rho,
                    inst.v,
                    &inst.pad_weights,
                );
            }
            let d = 1usize << shape.log_dim();
            let zero = MaskRow {
                data: [vec![F128::ZERO; d], vec![F128::ZERO; d]],
                ext: [
                    vec![F128::ZERO; shape.ext_len],
                    vec![F128::ZERO; shape.ext_len],
                ],
            };
            let n = (1usize << shape.log_dim()) << shape.pcfg.log_inv_rates[0];
            let salts = Rng::new(seed ^ 0x5A17).f128_vec(n);
            let leaves = leaves_for(&shape, &inst.q, &inst.ext, &zero, &salts);
            let claim = claim_of(&inst);
            let (state, opening, coins) = run_explicit(
                &shape,
                &inst.q,
                &inst.ext,
                &claim,
                zero,
                &leaves,
                &mut FsChallenger::new(DOMAIN),
            );
            let zeta = coins.zeta;
            assert_eq!(opening.level_zero.omega, F256::ZERO, "ω");
            let scaled_s1: Vec<F256> = state.s1.iter().map(|&s| zeta * s).collect();
            assert_eq!(opening.level_zero.s_star, scaled_s1, "S* = ζ·S¹");
            if zero_ext {
                assert_eq!(opening.level_zero.tau, F128::ZERO);
                assert!(opening.level_zero.s_star.iter().all(|s| *s == F256::ZERO));
            }
            let t = shape.t();
            for row in &opening.ligerito.initial_proof.opened_rows {
                assert!(row[t].is_zero() && row[t + 1].is_zero(), "mask words");
            }
            // The level-1 table is ζ·f¹: the clear level-1 commit of it.
            let scaled_f1: Vec<F256> = state.f1.iter().map(|&f| zeta * f).collect();
            let cfg = &shape.pcfg;
            let log_lanes = cfg.recursive_ks[0];
            let log_cols = shape.log_dim() + 1 - log_lanes;
            let log_rate = cfg.log_inv_rates[1];
            let level1 = ligero_commit(
                &split_coordinates(&scaled_f1),
                log_cols,
                log_lanes,
                log_rate,
                &AdditiveNttF128::standard(log_cols + log_rate),
                cfg.merkle_hash,
            );
            assert_eq!(
                opening.ligerito.recursive_caps[0],
                level1.cap(cfg.stratified[1].cap_depth()),
                "level-1 cap"
            );
            // ⟨f*, b¹⟩ = ζ·c¹ − ⟨S*, b¹_E⟩ + ω with ω = 0.
            assert_eq!(
                dot(&scaled_f1, &state.data_basis()),
                zeta * state.claim + dot(&opening.level_zero.s_star, &state.ext_basis)
            );
            assert!(verify_instance(
                &shape,
                &inst,
                &opening.ligerito,
                &opening.level_zero,
                &leaves.cap,
                &mut FsChallenger::new(DOMAIN),
            ));
        }
    }
}

/// Pad independence: on the same witness and coins, two independent mask
/// rows. The lane fold, `ζ` and the query positions are the same; `S*`
/// minus its mask is the same vector `ζ·S¹` in both runs; `ω` is exactly the
/// mask row's value on the public basis; the opened data words are the same.
/// Both openings verify.
#[test]
fn mask_row_enters_as_a_one_time_pad() {
    const COINS: u64 = 0x5531;
    for (shape, seed) in [(small_shape(), 0x5532u64), (secure_zk_m22(), 0x5533)] {
        let inst = Instance::new(&shape, &mut Rng::new(seed));
        let mut rng = Rng::new(seed ^ 0x77);
        let n = (1usize << shape.log_dim()) << shape.pcfg.log_inv_rates[0];
        let salts = rng.f128_vec(n);
        let claim = claim_of(&inst);
        let rows = [
            random_mask_row(&shape, &mut rng),
            random_mask_row(&shape, &mut rng),
        ];
        let runs: Vec<_> = rows
            .iter()
            .map(|row| {
                let leaves = leaves_for(&shape, &inst.q, &inst.ext, row, &salts);
                let (state, opening, coins) = run_explicit(
                    &shape,
                    &inst.q,
                    &inst.ext,
                    &claim,
                    copy_row(row),
                    &leaves,
                    &mut RandomChallenger::new(COINS),
                );
                assert!(verify_instance(
                    &shape,
                    &inst,
                    &opening.ligerito,
                    &opening.level_zero,
                    &leaves.cap,
                    &mut RandomChallenger::new(COINS),
                ));
                (state, opening, coins)
            })
            .collect();
        let (s0, o0, c0) = &runs[0];
        let (s1, o1, c1) = &runs[1];
        assert_eq!(s0.transcript, s1.transcript);
        assert_eq!(c0.zeta, c1.zeta);
        assert_eq!(c0.queries_0, c1.queries_0);
        let zeta = c0.zeta;
        for ((state, opening, _), row) in runs.iter().zip(&rows) {
            let g_data = as_f256(&row.data);
            let g_ext = as_f256(&row.ext);
            let unmasked: Vec<F256> = opening
                .level_zero
                .s_star
                .iter()
                .zip(&g_ext)
                .map(|(&s, &g)| s + g)
                .collect();
            let clear: Vec<F256> = state.s1.iter().map(|&s| zeta * s).collect();
            assert_eq!(unmasked, clear, "S* − g|ext = ζ·S¹");
            assert_eq!(
                opening.level_zero.omega,
                dot(&g_data, &state.data_basis()) + dot(&g_ext, &state.ext_basis),
                "ω is the mask row on the public basis"
            );
        }
        assert_ne!(o0.level_zero.s_star, o1.level_zero.s_star);
        assert_ne!(o0.level_zero.omega, o1.level_zero.omega);
        let t = shape.t();
        for (r0, r1) in o0
            .ligerito
            .initial_proof
            .opened_rows
            .iter()
            .zip(&o1.ligerito.initial_proof.opened_rows)
        {
            assert_eq!(r0[..t], r1[..t], "data words do not depend on the mask row");
        }
    }
}

/// Coupling: two committed vectors (every committed word differs) with the
/// same public claim `(ρ, V, λ², c**)`. The second run's randomness is the
/// first's shifted by the witness difference: the claim masks as in the
/// claim-mask tests, the query masks so that the data symbols at the
/// queried positions coincide, and the mask row by `ζ·((f¹, S¹) − (f¹',
/// S¹'))`. Under the same coins every level-0 message (`τ`, the lane fold,
/// `ω`, `S*`), every opened level-0 row (data, mask words, salt) and all of
/// levels `≥ 1` are bit-identical; only the level-0 cap and the sibling
/// digests of the level-0 paths differ. Both openings verify.
#[test]
fn coupled_witnesses_give_identical_openings() {
    const COINS: u64 = 0x5541;
    for (shape, seed) in [(small_shape(), 0x5542u64), (secure_zk_m22(), 0x5543)] {
        let inst = Instance::new(&shape, &mut Rng::new(seed));
        let layout = layout_of(&shape);
        let (t, r_len, t0, d_log) = (shape.t(), shape.ext_len, shape.t0(), shape.log_dim());
        let d = 1usize << d_log;
        let rate_0 = shape.pcfg.log_inv_rates[0];
        let mut rng = Rng::new(seed ^ 0xC0);
        let row1 = random_mask_row(&shape, &mut rng);
        let salts = rng.f128_vec(d << rate_0);
        let claim = claim_of(&inst);
        let leaves1 = leaves_for(&shape, &inst.q, &inst.ext, &row1, &salts);
        let (st1, op1, c1) = run_explicit(
            &shape,
            &inst.q,
            &inst.ext,
            &claim,
            copy_row(&row1),
            &leaves1,
            &mut RandomChallenger::new(COINS),
        );

        // A second stack, different in every committed word; lane 0's first
        // pad absorbs the difference of `V·q̂(ρ)`.
        let mut q2 = inst.q.clone();
        for w in &mut q2[..t * d] {
            *w += rng.nonzero();
        }
        let pads = layout.merged_round_pads();
        let mut ext2 = inst.ext.clone();
        let diff = inst.v * (fold_low(&inst.q, &inst.rho)[0] + fold_low(&q2, &inst.rho)[0]);
        ext2[pads.start] += diff * inst.pad_weights[0].inv();
        assert_eq!(
            target_of(&shape, &q2, &ext2, &inst.rho, inst.v, &inst.pad_weights),
            inst.target,
            "same public claim"
        );
        // Claim masks shifted by the statistics' differences.
        let zp = st1.zeta_prime;
        let g1 = fold_low(&inst.q, &inst.rho[..d_log]);
        let g2 = fold_low(&q2, &inst.rho[..d_log]);
        let ext2_pads = ext2.clone();
        for l in 0..t {
            ext2[l * r_len + t0] += zp * inst.v * (g1[l] + g2[l]);
            let h1 = &inst.ext[l * r_len..(l + 1) * r_len][pads.clone()];
            let h2 = &ext2_pads[l * r_len..(l + 1) * r_len][pads.clone()];
            let dh: Vec<F128> = h1.iter().zip(h2).map(|(&a, &b)| a + b).collect();
            ext2[l * r_len + t0 + 1] += zp * dot128(&inst.pad_weights, &dh);
        }
        // Query masks: the data symbols at the queried positions coincide.
        // The novel-basis polynomials `X_j`, `j < s`, at `s` distinct points
        // form an invertible system.
        let mut positions = c1.queries_0.clone();
        positions.sort_unstable();
        positions.dedup();
        let s = positions.len();
        assert!(s <= t0);
        let domain = LevelZeroDomain::new(d_log, rate_0);
        let (_, pre) = commit_lane_major_extended(&q2, &ext2, r_len, &shape.params);
        let system: Vec<Vec<F128>> = positions
            .iter()
            .map(|&x| domain.novel_prefix(x, s).0)
            .collect();
        let rhs: Vec<Vec<F128>> = positions
            .iter()
            .map(|&x| {
                (0..t)
                    .map(|l| leaves1.codeword[x * t + l] + pre.codeword[x * t + l])
                    .collect()
            })
            .collect();
        let shift = solve(system, rhs);
        for (j, per_lane) in shift.iter().enumerate() {
            for (l, &v) in per_lane.iter().enumerate() {
                ext2[l * r_len + j] += v;
            }
        }
        // The second run's claim masks and lane fold, for its folded pair.
        let ext2_view = LevelZeroExtension::new(&ext2, r_len, layout);
        let st2 = prove_level_zero_claim_masks(
            &shape.pcfg,
            &q2,
            &ext2_view,
            &claim,
            None,
            &leaves1.cap,
            &mut RandomChallenger::new(COINS),
        )
        .expect("non-zero ζ'");
        assert_eq!(st2.transcript, st1.transcript);
        assert_eq!(st2.claim, st1.claim);
        assert_ne!(st2.f1, st1.f1, "the folded data differ");
        // The mask row shifted by `ζ·((f¹, S¹) − (f¹', S¹'))`.
        let zeta = c1.zeta;
        let shifted = |part: &[Vec<F128>; 2], a: &[F256], b: &[F256]| {
            let mut out = part.clone();
            for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
                let delta = zeta * (x + y);
                out[0][i] += delta.c0;
                out[1][i] += delta.c1;
            }
            out
        };
        let row2 = MaskRow {
            data: shifted(&row1.data, &st1.f1, &st2.f1),
            ext: shifted(&row1.ext, &st1.s1, &st2.s1),
        };
        let leaves2 = leaves_for(&shape, &q2, &ext2, &row2, &salts);
        for &x in &positions {
            assert_eq!(
                leaves2.codeword[x * t..(x + 1) * t],
                leaves1.codeword[x * t..(x + 1) * t],
                "data symbols at {x}"
            );
            assert_eq!(leaves2.tails[x], leaves1.tails[x], "mask symbols at {x}");
        }
        let (_, op2, c2) = run_explicit(
            &shape,
            &q2,
            &ext2,
            &claim,
            row2,
            &leaves2,
            &mut RandomChallenger::new(COINS),
        );
        assert_eq!(c2.zeta, zeta);
        assert_eq!(c2.queries_0, c1.queries_0);
        assert_eq!(op2.level_zero, op1.level_zero, "level-0 messages");
        assert_eq!(
            op2.ligerito.initial_proof.opened_rows, op1.ligerito.initial_proof.opened_rows,
            "opened level-0 rows"
        );
        assert_ne!(op2.ligerito.initial_cap, op1.ligerito.initial_cap);
        let mut aligned = op2.ligerito.clone();
        aligned.initial_cap = op1.ligerito.initial_cap.clone();
        aligned.initial_proof.merkle_proof = op1.ligerito.initial_proof.merkle_proof.clone();
        assert_eq!(aligned, op1.ligerito, "everything else is bit-identical");
        for (opening, leaves) in [(&op1, &leaves1), (&op2, &leaves2)] {
            assert!(verify_instance(
                &shape,
                &inst,
                &opening.ligerito,
                &opening.level_zero,
                &leaves.cap,
                &mut RandomChallenger::new(COINS),
            ));
        }
    }
}

// ---------------------------------------------------------------------------
// Cost of the merged opening
// ---------------------------------------------------------------------------

fn median(v: &mut [Duration]) -> f64 {
    v.sort();
    v[v.len() / 2].as_secs_f64() * 1e3
}

/// A clear (non-zero-knowledge) merged opening of the same stack and claims
/// as [`Merged`] under `profile`.
struct ClearCase {
    params: PcsParams,
    pcfg: crate::pcs::ligerito::ProverConfig,
    vcfg: crate::pcs::ligerito::VerifierConfig,
}

impl ClearCase {
    fn new(profile: LigeritoProfile) -> Self {
        let k = embedded_initial_k(M, profile).expect("embedded initial_k");
        let params = PcsParams {
            m: M,
            log_inv_rate: profile.log_inv_rate(),
            log_batch_size: k,
            profile,
            num_lanes: Some(1 << k),
            merkle_hash: Default::default(),
            zk: false,
        };
        Self {
            params,
            pcfg: prover_config_for(DENSE_LOG, k, profile).expect("config"),
            vcfg: verifier_config_for(DENSE_LOG, k, profile).expect("config"),
        }
    }
}

/// Prove and verify time and proof size of the merged opening at m = 22:
/// zero knowledge on (`SecureZk`, masked commit, production level-0
/// opening) against the clear opening under `SecureZk` and under the
/// default Johnson profile `Fast`, on the same stack and claims, in
/// interleaved repetitions. Run with
/// `FLOCK_ZK_OPEN_REPS=21 cargo test --release -p flock-core --lib
/// merged_opening_cost -- --ignored --nocapture`.
#[test]
#[ignore]
fn merged_opening_cost() {
    let reps: usize = std::env::var("FLOCK_ZK_OPEN_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(11);
    let case = Merged::new(0x5551, OpeningGrinding::disabled());
    let sec = LigeritoSecurityConfig::from_toml_str(
        embedded_security_config(M, LigeritoProfile::SecureZk).expect("embedded config"),
    )
    .expect("config parses");
    assert_eq!(sec.zk_ext_len, case.ext_len);
    let clears = [
        ("clear SecureZk", ClearCase::new(LigeritoProfile::SecureZk)),
        (
            "clear Fast (Johnson)",
            ClearCase::new(LigeritoProfile::Fast),
        ),
    ];
    let pd_ref = [PackedDirectClaimRef {
        point: &case.pd_point,
        value: case.pd_value(),
    }];
    // [commit, open, verify] per configuration.
    let mut times: Vec<[Vec<Duration>; 3]> = (0..3).map(|_| Default::default()).collect();
    let mut sizes = [0usize; 3];
    for rep in 0..reps + 1 {
        // Zero knowledge.
        let q = case.q.clone();
        let tc = Instant::now();
        let (commitment, prover_data, masks) = commit_lane_major_masked(
            &q,
            &case.ext,
            case.ext_len,
            &crate::zk::ZkRandomness::from_seed([0x5A; 32]),
            &case.commitment.params,
        );
        let t_commit = tc.elapsed();
        assert_eq!(commitment.cap, case.commitment.cap);
        let ext = case.extension();
        let pads = ext.round_pads().to_vec();
        let to = Instant::now();
        let opening = open_batch_merged_zk(
            q,
            None,
            &prover_data,
            &commitment,
            &[],
            &[],
            &[],
            &[pd_claim(&case)],
            case.sparse(),
            &PaddingSpec::dense(M),
            &case.heights,
            case.n_log,
            &case.pcfg,
            case.grinding,
            &pads,
            |inp: ZkInnerOpenInput, ch: &mut FsChallenger| {
                prove_level_zero_zk(&case.pcfg, inp, &ext, &prover_data, &masks, ch)
                    .expect("non-zero challenges")
            },
            &mut FsChallenger::new(MERGED_LABEL),
        );
        let t_open = to.elapsed();
        let tv = Instant::now();
        let ok = case.verify_parts(
            &opening.proof,
            &opening.inner.ligerito,
            &opening.inner.level_zero,
        );
        let t_verify = tv.elapsed();
        assert!(ok);
        sizes[0] = bincode::serialize(&opening.proof).unwrap().len()
            + bincode::serialize(&opening.inner).unwrap().len();
        if rep > 0 {
            times[0][0].push(t_commit);
            times[0][1].push(t_open);
            times[0][2].push(t_verify);
        }
        // Clear openings.
        for (i, (_, clear)) in clears.iter().enumerate() {
            let q = case.q.clone();
            let tc = Instant::now();
            let (commitment, prover_data) = commit_lane_major(&q, &clear.params);
            let t_commit = tc.elapsed();
            let to = Instant::now();
            let proof: MergedOpenProof = open_batch_merged_with_sparse(
                q,
                None,
                &prover_data,
                &commitment,
                &[],
                &[],
                &[],
                &[],
                &[pd_claim(&case)],
                case.sparse(),
                &PaddingSpec::dense(M),
                &case.heights,
                case.n_log,
                &clear.pcfg,
                case.grinding,
                &mut FsChallenger::new(MERGED_LABEL),
            );
            let t_open = to.elapsed();
            let tv = Instant::now();
            let res: Result<(), PcsOpenError> = verify_batch_merged_with_sparse(
                &commitment,
                &[],
                &[],
                &[],
                &[],
                &pd_ref,
                case.sparse(),
                &case.heights,
                case.n_log,
                &proof,
                &clear.vcfg,
                case.grinding,
                &mut FsChallenger::new(MERGED_LABEL),
            );
            let t_verify = tv.elapsed();
            res.expect("clear opening verifies");
            sizes[i + 1] = bincode::serialize(&proof).unwrap().len();
            if rep > 0 {
                times[i + 1][0].push(t_commit);
                times[i + 1][1].push(t_open);
                times[i + 1][2].push(t_verify);
            }
        }
    }
    let names = ["ZK SecureZk", clears[0].0, clears[1].0];
    eprintln!(
        "merged opening at m = {M} ({} words, 2 columns), {reps} interleaved repetitions, medians:",
        1usize << DENSE_LOG
    );
    eprintln!("| configuration | commit ms | open ms | verify ms | proof bytes |");
    for (i, name) in names.iter().enumerate() {
        let [c, o, v] = &mut times[i];
        eprintln!(
            "| {name} | {:.2} | {:.2} | {:.2} | {} |",
            median(c),
            median(o),
            median(v),
            sizes[i]
        );
    }
}

/// [`verify_batch_merged_zk`] is reachable with the production opening as
/// its only input besides the public claims (no reference prover, no test
/// hook): a smoke check of the public API surface.
#[test]
fn public_entry_points_compose() {
    let case = Merged::new(0x5561, OpeningGrinding::disabled());
    let (merged, opening) = prove_production(&case);
    let bytes = bincode::serialize(&opening).unwrap();
    let decoded: LevelZeroZkOpening = bincode::deserialize(&bytes).unwrap();
    assert_eq!(decoded, opening);
    let pd = [PackedDirectClaimRef {
        point: &case.pd_point,
        value: case.pd_value(),
    }];
    let t = case.commitment.params.num_ntts();
    let k = case.vcfg.initial_k;
    let claim = verify_batch_merged_zk(
        &case.commitment,
        &[],
        &[],
        &[],
        &[],
        &pd,
        case.sparse(),
        &case.heights,
        case.n_log,
        &merged,
        case.grinding,
        |claim: &MaskedEvalClaim, ch: &mut FsChallenger| {
            let statement = claim.level_zero_statement(case.ext_len, k);
            let d_log = DENSE_LOG - k;
            let mut rho_rot = claim.point[d_log..].to_vec();
            rho_rot.extend_from_slice(&claim.point[..d_log]);
            let scale = F256::from(claim.weight);
            recursive_verifier_with_basis_succinct_zk(
                &case.vcfg,
                &decoded.ligerito,
                &decoded.level_zero,
                &statement,
                DENSE_LOG,
                claim.target,
                &case.commitment.cap,
                t,
                |ris, residual_log| eq_residual(&rho_rot, ris, residual_log, scale),
                ch,
            )
            .then_some(())
            .ok_or(PcsOpenError::VirtualOpen)
        },
        &mut FsChallenger::new(MERGED_LABEL),
    );
    assert!(claim.is_ok());
}
