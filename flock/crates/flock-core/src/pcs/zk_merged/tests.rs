//! Tests of the zero-knowledge merged sum-check: the pad coefficients, the
//! level-0 extension layout, the honest round trip with the masked claim
//! checked directly, rejection of every tampered round word, equality with
//! the clear opening under zero pads, pad independence and coupling.

use crate::{
    challenger::{Challenger, FsChallenger, RandomChallenger},
    field::F128,
    lincheck::build_eq_table,
    pcs::{
        Commitment, LOG_PACKING, LevelZeroExtLayout, MaskedEvalClaim, MergedOpenProof,
        MergedOpenProofZk, OpeningGrinding, PackedDirectClaim, PackedDirectClaimRef, PadSource,
        PaddingSpec, PcsOpenError, PcsParams, ProverData, SparseWordClaim, ZeroPads,
        ZkInnerOpenInput, ZkMergedOpening,
        commit::{commit_lane_major, commit_lane_major_masked},
        jagged::fold_round_claim,
        ligerito::{
            LigeritoProfile, LigeritoSecurityConfig, ProverConfig, embedded_initial_k,
            embedded_security_config, prover_config_for, verifier_config_for, zk_min_ext_len,
        },
        merged_round_pad_coeffs, open_batch_merged_with_sparse, open_batch_merged_zk,
        verify_batch_merged_with_sparse, verify_batch_merged_zk,
    },
    test_rng::Rng,
};

const M: usize = 22;
const DENSE_LOG: usize = M - LOG_PACKING;
const PAD_WORDS: usize = 2 * DENSE_LOG;
const PROFILE: LigeritoProfile = LigeritoProfile::SecureZk;
const TRANSCRIPT_LABEL: &[u8] = b"flock-test-zk-merged-v0";

/// `q̂(ρ)` with `ρ[j]` binding bit `j` of the word index, folded as the
/// merged sum-check folds (`v'[x] = v[2x] + r·(v[2x+1] + v[2x])`).
fn mle_lsb_first(q: &[F128], rho: &[F128]) -> F128 {
    let mut v = q.to_vec();
    for &r in rho {
        v = (0..v.len() / 2)
            .map(|x| v[2 * x] + r * (v[2 * x + 1] + v[2 * x]))
            .collect();
    }
    assert_eq!(v.len(), 1);
    v[0]
}

/// The packed-direct claim value: `Σ_c Σ_r eq(z_col, c)·eq(z_row, r)·q[start_c + r]`.
fn jagged_packed_eval(q: &[F128], heights: &[u64], z_row: &[F128], z_col: &[F128]) -> F128 {
    let eq_r = build_eq_table(z_row);
    let eq_c = build_eq_table(z_col);
    let mut acc = F128::ZERO;
    let mut start = 0usize;
    for (c, &h) in heights.iter().enumerate() {
        for r in 0..h as usize {
            acc += eq_c[c] * eq_r[r] * q[start + r];
        }
        start += h as usize;
    }
    acc
}

fn flatten(rounds: &[(F128, F128)]) -> Vec<F128> {
    rounds.iter().flat_map(|&(a, b)| [a, b]).collect()
}

fn add(a: &[F128], b: &[F128]) -> Vec<F128> {
    a.iter().zip(b).map(|(&x, &y)| x + y).collect()
}

/// Flip bit `bit` of a field element.
fn flip(x: F128, bit: usize) -> F128 {
    let mut y = x;
    if bit < 64 {
        y.lo ^= 1 << bit;
    } else {
        y.hi ^= 1 << (bit - 64);
    }
    y
}

/// The level-0 extension layout of the zero-knowledge profile at `M`.
fn layout_and_ext_len() -> (LevelZeroExtLayout, usize) {
    let sec = LigeritoSecurityConfig::from_toml_str(
        embedded_security_config(M, PROFILE).expect("embedded zero-knowledge config"),
    )
    .expect("config parses");
    (
        LevelZeroExtLayout::new(sec.levels[0].queries, DENSE_LOG),
        sec.zk_ext_len,
    )
}

/// A merged opening over a lane-major stack of `2^15` words in two columns
/// (one full, one 100 words short), with one packed-direct claim and one
/// sparse claim on the second column.
struct Case {
    q: Vec<F128>,
    heights: Vec<u64>,
    n_log: usize,
    pd_point: Vec<F128>,
    sparse_entries: Vec<(usize, F128)>,
    grinding: OpeningGrinding,
    commitment: Commitment,
    prover_data: ProverData,
    prover_config: ProverConfig,
    /// The level-0 extension `E` (lane `l` at `[l·R, (l+1)·R)`) for a masked
    /// commitment.
    ext: Option<Vec<F128>>,
    layout: LevelZeroExtLayout,
}

impl Case {
    fn params(zk: bool) -> PcsParams {
        let k = embedded_initial_k(M, PROFILE).expect("embedded initial_k");
        PcsParams {
            m: M,
            log_inv_rate: 1,
            log_batch_size: k,
            profile: PROFILE,
            num_lanes: Some(1 << k),
            merkle_hash: Default::default(),
            zk,
        }
    }

    fn random_stack(rng: &mut Rng, heights: &[u64]) -> Vec<F128> {
        let area: u64 = heights.iter().sum();
        let mut q = rng.f128_vec(1 << DENSE_LOG);
        q[area as usize..].fill(F128::ZERO);
        q
    }

    /// `masked`: commit with the extended lanes, mask lanes and salted leaves
    /// (random extension); otherwise the plain lane-major commit.
    fn new(
        seed: u64,
        q: Option<Vec<F128>>,
        masked: bool,
        zk: bool,
        grinding: OpeningGrinding,
    ) -> Self {
        let n_log = 14usize;
        let heights = vec![1u64 << n_log, (1 << n_log) - 100];
        let mut rng = Rng::new(seed);
        let q = q.unwrap_or_else(|| Self::random_stack(&mut rng, &heights));
        let params = Self::params(zk);
        let (layout, ext_len) = layout_and_ext_len();
        let (commitment, prover_data, ext) = if masked {
            let ext = rng.f128_vec(params.num_ntts() * ext_len);
            let seed = [0x5Au8; 32];
            let (c, pd, _) = commit_lane_major_masked(
                &q,
                &ext,
                ext_len,
                &crate::zk::ZkRandomness::from_seed(seed),
                &params,
            );
            (c, pd, Some(ext))
        } else {
            let (c, pd) = commit_lane_major(&q, &params);
            (c, pd, None)
        };
        let prover_config =
            prover_config_for(DENSE_LOG, params.log_batch_size, PROFILE).expect("config");
        // Fixed (not drawn from `rng`) so that coupled cases share them.
        let mut fixed = Rng::new(0x2C0F_FEE5);
        let pd_point = fixed.f128_vec(n_log + 1);
        let sparse_entries: Vec<(usize, F128)> = (0..40)
            .map(|_| {
                (
                    (1 << n_log) + (fixed.next_u32() as usize) % ((1 << n_log) - 100),
                    fixed.f128(),
                )
            })
            .collect();
        Self {
            q,
            heights,
            n_log,
            pd_point,
            sparse_entries,
            grinding,
            commitment,
            prover_data,
            prover_config,
            ext,
            layout,
        }
    }

    fn pd_value(&self) -> F128 {
        let p = &self.pd_point;
        jagged_packed_eval(&self.q, &self.heights, &p[..self.n_log], &p[self.n_log..])
    }

    fn sparse(&self) -> SparseWordClaim<'_> {
        SparseWordClaim {
            entries: &self.sparse_entries,
            target: self
                .sparse_entries
                .iter()
                .fold(F128::ZERO, |acc, &(d, c)| acc + c * self.q[d]),
        }
    }

    fn pd_claim(&self) -> [PackedDirectClaim; 1] {
        [PackedDirectClaim {
            point: self.pd_point.clone(),
            value: self.pd_value(),
            eq_ind: crate::pcs::DirectEqInd::EqPoint(self.pd_point.clone()),
        }]
    }

    /// Lane 0's merged round pads, from the extension at the layout's
    /// coordinates.
    fn ext_pads(&self) -> Vec<F128> {
        let ext = self.ext.as_ref().expect("masked case");
        let r = ext.len() / self.commitment.params.num_ntts();
        self.layout.lane_zero_pads(&ext[..r]).to_vec()
    }

    /// The zero-knowledge opening. The inner opening only reports the
    /// prover's `q̂(ρ)` and an independent evaluation of it.
    fn prove_zk<Ch: Challenger>(
        &self,
        pads: &dyn PadSource,
        sparse: SparseWordClaim<'_>,
        ch: &mut Ch,
    ) -> ZkMergedOpening<(F128, F128)> {
        open_batch_merged_zk(
            self.q.clone(),
            None,
            &self.prover_data,
            &self.commitment,
            &[],
            &[],
            &[],
            &self.pd_claim(),
            sparse,
            &PaddingSpec::dense(M),
            &self.heights,
            self.n_log,
            &self.prover_config,
            self.grinding,
            pads,
            |inp: ZkInnerOpenInput, _ch: &mut Ch| {
                (inp.q_eval, mle_lsb_first(&inp.q, &inp.claim.point))
            },
            ch,
        )
    }

    /// The zero-knowledge verifier with the test-only inner opening: the
    /// masked claim is checked directly against `q` and `pads`.
    fn verify_zk(
        &self,
        commitment: &Commitment,
        proof: &MergedOpenProofZk,
        pads: &dyn PadSource,
        sparse: SparseWordClaim<'_>,
    ) -> Result<MaskedEvalClaim, PcsOpenError> {
        let pd = [PackedDirectClaimRef {
            point: &self.pd_point,
            value: self.pd_value(),
        }];
        verify_batch_merged_zk(
            commitment,
            &[],
            &[],
            &[],
            &[],
            &pd,
            sparse,
            &self.heights,
            self.n_log,
            proof,
            self.grinding,
            |claim: &MaskedEvalClaim, _ch: &mut FsChallenger| {
                if claim.holds(mle_lsb_first(&self.q, &claim.point), pads) {
                    Ok(())
                } else {
                    Err(PcsOpenError::VirtualOpen)
                }
            },
            &mut FsChallenger::new(TRANSCRIPT_LABEL),
        )
    }

    fn prove_clear(&self) -> MergedOpenProof {
        open_batch_merged_with_sparse(
            self.q.clone(),
            None,
            &self.prover_data,
            &self.commitment,
            &[],
            &[],
            &[],
            &[],
            &self.pd_claim(),
            self.sparse(),
            &PaddingSpec::dense(M),
            &self.heights,
            self.n_log,
            &self.prover_config,
            self.grinding,
            &mut FsChallenger::new(TRANSCRIPT_LABEL),
        )
    }

    fn verify_clear(&self, proof: &MergedOpenProof) -> Result<(), PcsOpenError> {
        let cfg = verifier_config_for(DENSE_LOG, self.commitment.params.log_batch_size, PROFILE)
            .expect("config");
        let pd = [PackedDirectClaimRef {
            point: &self.pd_point,
            value: self.pd_value(),
        }];
        verify_batch_merged_with_sparse(
            &self.commitment,
            &[],
            &[],
            &[],
            &[],
            &pd,
            self.sparse(),
            &self.heights,
            self.n_log,
            proof,
            &cfg,
            self.grinding,
            &mut FsChallenger::new(TRANSCRIPT_LABEL),
        )
    }
}

fn fs() -> FsChallenger {
    FsChallenger::new(TRANSCRIPT_LABEL)
}

/// `λ²` is the coefficient vector of the pads in the fold: folding the true
/// messages equals folding the padded ones plus `⟨λ², h²⟩`.
#[test]
fn pad_coefficients_follow_the_round_fold() {
    let mut rng = Rng::new(0x2C07_0001);
    for rounds in [0usize, 1, 2, 5, 15, 28] {
        let rho = rng.f128_vec(rounds);
        let msgs = rng.f128_vec(2 * rounds);
        let pads = rng.f128_vec(2 * rounds);
        let start = rng.f128();
        let fold = |words: &[F128]| {
            (0..rounds).fold(start, |c, k| {
                fold_round_claim(c, words[2 * k], words[2 * k + 1], rho[k])
            })
        };
        let lambda = merged_round_pad_coeffs(&rho);
        assert_eq!(lambda.len(), 2 * rounds);
        let pad_part = lambda
            .iter()
            .zip(&pads)
            .fold(F128::ZERO, |acc, (&l, &h)| acc + l * h);
        assert_eq!(
            fold(&msgs),
            fold(&add(&msgs, &pads)) + pad_part,
            "rounds = {rounds}"
        );
        // Each pad enters with a non-zero coefficient for these challenges.
        assert!(lambda.iter().all(|&l| l != F128::ZERO));
    }
}

/// The layout's coordinates partition the minimal extension in the order
/// query masks, claim masks, round pads, and its length is the configured
/// extension length of every zero-knowledge profile.
#[test]
fn layout_matches_the_extension_budget() {
    for m in 22..=35usize {
        let sec = LigeritoSecurityConfig::from_toml_str(
            embedded_security_config(m, PROFILE).expect("embedded zero-knowledge config"),
        )
        .expect("config parses");
        let t0 = sec.levels[0].queries;
        let log_n = m - LOG_PACKING;
        let layout = LevelZeroExtLayout::new(t0, log_n);
        assert_eq!(layout.query_masks(), 0..t0);
        assert_eq!(layout.claim_mask_a(), t0);
        assert_eq!(layout.claim_mask_c(), t0 + 1);
        assert_eq!(layout.merged_round_pads(), t0 + 2..t0 + 2 + 2 * log_n);
        assert_eq!(layout.min_ext_len(), zk_min_ext_len(t0, log_n));
        assert_eq!(layout.min_ext_len(), sec.zk_ext_len, "m = {m}");
        let ext: Vec<F128> = (0..sec.zk_ext_len as u64)
            .map(|i| F128 { lo: i, hi: 0 })
            .collect();
        let pads = layout.lane_zero_pads(&ext);
        assert_eq!(pads.len(), 2 * log_n);
        assert_eq!(pads[0].lo as usize, t0 + 2);
    }
}

/// Honest openings verify, with and without grinding, and the verifier's
/// masked claim is the prover's. The pads are lane 0's extension words of a
/// masked commitment. Every padded round word with one flipped bit, a
/// changed pad, a wrong sparse target and a commitment without the
/// zero-knowledge flag are rejected.
#[test]
fn zk_merged_round_trip_and_tampering() {
    for grinding in [
        OpeningGrinding::disabled(),
        OpeningGrinding::per_challenge_128(),
    ] {
        let case = Case::new(0x2C07_0002, None, true, true, grinding);
        let pads = case.ext_pads();
        let sparse = case.sparse();
        let opening = case.prove_zk(&pads, sparse, &mut fs());
        let (q_eval, q_eval_direct) = opening.inner;
        assert_eq!(q_eval, q_eval_direct, "the inner opening receives q̂(ρ)");
        assert!(
            opening.claim.holds(q_eval, &pads),
            "the masked claim holds for the prover"
        );
        assert_eq!(opening.proof.merged_rounds.len(), DENSE_LOG);
        assert_eq!(opening.claim.pad_coeffs.len(), PAD_WORDS);
        let claim = case
            .verify_zk(&case.commitment, &opening.proof, &pads, sparse)
            .expect("honest zero-knowledge opening verifies");
        assert_eq!(claim, opening.claim, "both sides derive the same claim");
        assert_eq!(
            claim.weight * q_eval + claim.pad_part(&pads),
            claim.target,
            "the masked claim with the true pads"
        );

        // A changed pad breaks the masked claim.
        let mut wrong_pads = pads.clone();
        wrong_pads[PAD_WORDS / 2] += F128::ONE;
        assert_eq!(
            case.verify_zk(&case.commitment, &opening.proof, &wrong_pads, sparse),
            Err(PcsOpenError::VirtualOpen)
        );
        // A wrong sparse target.
        let wrong_sparse = SparseWordClaim {
            target: sparse.target + F128::ONE,
            ..sparse
        };
        assert!(
            case.verify_zk(&case.commitment, &opening.proof, &pads, wrong_sparse)
                .is_err()
        );
        // A commitment without the zero-knowledge flag.
        let mut clear_commitment = case.commitment.clone();
        clear_commitment.params.zk = false;
        assert_eq!(
            case.verify_zk(&clear_commitment, &opening.proof, &pads, sparse),
            Err(PcsOpenError::Assist)
        );

        // Every padded round word, one bit flipped.
        if grinding == OpeningGrinding::disabled() {
            for w in 0..PAD_WORDS {
                let mut tampered = opening.proof.clone();
                let (a, b) = &mut tampered.merged_rounds[w / 2];
                let word = if w % 2 == 0 { a } else { b };
                *word = flip(*word, (w * 37) % 128);
                assert!(
                    case.verify_zk(&case.commitment, &tampered, &pads, sparse)
                        .is_err(),
                    "round word {w} with a flipped bit must be rejected"
                );
            }
        } else {
            // With grinding a changed word usually fails its round's PoW
            // first; either rejection is fine.
            let mut tampered = opening.proof.clone();
            tampered.merged_rounds[DENSE_LOG - 1].1 =
                flip(tampered.merged_rounds[DENSE_LOG - 1].1, 5);
            assert!(
                case.verify_zk(&case.commitment, &tampered, &pads, sparse)
                    .is_err()
            );
        }
    }
}

/// With zero pads the zero-knowledge opening sends exactly the clear
/// opening's ring switches, nonces, round messages and assist, and its
/// claim is `c** = V·q̂(ρ)`.
#[test]
fn zero_pads_reproduce_the_clear_opening() {
    for grinding in [
        OpeningGrinding::disabled(),
        OpeningGrinding::per_challenge_128(),
    ] {
        let case = Case::new(0x2C07_0003, None, false, true, grinding);
        let clear = case.prove_clear();
        case.verify_clear(&clear)
            .expect("clear opening in zero-knowledge mode verifies");
        let opening = case.prove_zk(&ZeroPads(PAD_WORDS), case.sparse(), &mut fs());
        let zk = &opening.proof;
        assert_eq!(zk.ring_switches, clear.ring_switches);
        assert_eq!(zk.batching_nonces, clear.batching_nonces);
        assert_eq!(zk.merged_rounds, clear.merged_rounds);
        assert_eq!(zk.merged_round_nonces, clear.merged_round_nonces);
        assert_eq!(zk.frobenius, clear.frobenius);
        assert_eq!(opening.inner.0, clear.q_eval);
        assert_eq!(opening.claim.target, opening.claim.weight * clear.q_eval);
        case.verify_zk(&case.commitment, zk, &ZeroPads(PAD_WORDS), case.sparse())
            .expect("zero pads verify");
    }
}

/// Pad independence: with the same coins (a challenger that ignores the
/// transcript) and two different pad vectors, the unmasked round messages
/// are bit-identical, and equal to the messages sent with zero pads. The
/// public parts of the claim (point, weight, coefficients) are the same,
/// and both claims hold.
#[test]
fn padded_rounds_are_pad_independent() {
    const COINS: u64 = 0x2C07_C015;
    let case = Case::new(0x2C07_0004, None, false, true, OpeningGrinding::disabled());
    let mut rng = Rng::new(0x2C07_0005);
    let h1 = rng.f128_vec(PAD_WORDS);
    let h2 = rng.f128_vec(PAD_WORDS);
    let run = |pads: &dyn PadSource| {
        case.prove_zk(pads, case.sparse(), &mut RandomChallenger::new(COINS))
    };
    let (r1, r2, r0) = (run(&h1), run(&h2), run(&ZeroPads(PAD_WORDS)));
    let m1 = add(&flatten(&r1.proof.merged_rounds), &h1);
    let m2 = add(&flatten(&r2.proof.merged_rounds), &h2);
    let m0 = flatten(&r0.proof.merged_rounds);
    assert_eq!(m1, m2, "unmasked messages must not depend on the pads");
    assert_eq!(m1, m0, "unmasked messages are the clear messages");
    assert_ne!(r1.proof.merged_rounds, r2.proof.merged_rounds);
    for r in [&r1, &r2] {
        assert_eq!(r.claim.point, r0.claim.point);
        assert_eq!(r.claim.weight, r0.claim.weight);
        assert_eq!(r.claim.pad_coeffs, r0.claim.pad_coeffs);
        assert_eq!(r.proof.frobenius, r0.proof.frobenius);
    }
    let q_eval = r0.inner.0;
    assert!(r1.claim.holds(q_eval, &h1));
    assert!(r2.claim.holds(q_eval, &h2));
    assert!(r0.claim.holds(q_eval, &ZeroPads(PAD_WORDS)));
}

/// A second stack with the same claim values as the first: the first plus
/// a difference that the packed-direct weight annihilates, on words the
/// sparse claim does not read.
fn coupled_stack(case: &Case) -> Vec<F128> {
    let p = &case.pd_point;
    let eq_r = build_eq_table(&p[..case.n_log]);
    let mut rng = Rng::new(0x2C07_0006);
    let mut q2 = case.q.clone();
    let rows = [5usize, 77, 1000, 9000];
    let fix = 4242usize;
    let mut acc = F128::ZERO;
    for &r in &rows {
        let d = rng.f128();
        q2[r] += d;
        acc += eq_r[r] * d;
    }
    // Column 0 starts at word 0, so row r is word r and its weight is
    // eq_col[0]·eq_row[r]; the common column factor cancels.
    q2[fix] += acc * eq_r[fix].inv();
    assert_ne!(q2, case.q);
    q2
}

/// Coupling: two different stacks with the same claims and the second run's
/// pads shifted by the message differences give bit-identical proofs and
/// the same masked claim, which holds for each stack with its own pads.
/// Done once with fixed coins and once under Fiat–Shamir.
#[test]
fn coupled_witnesses_give_identical_transcripts() {
    let grinding = OpeningGrinding::disabled();
    let c1 = Case::new(0x2C07_0007, None, false, true, grinding);
    let c2 = Case::new(0x2C07_0007, Some(coupled_stack(&c1)), false, true, grinding);
    assert_eq!(c1.pd_value(), c2.pd_value());
    assert_eq!(c1.sparse(), c2.sparse());
    let h1 = Rng::new(0x2C07_0008).f128_vec(PAD_WORDS);

    // Fixed coins: the clear messages of both stacks under those coins.
    const COINS: u64 = 0x2C07_C016;
    let coins = || RandomChallenger::new(COINS);
    let run1 = c1.prove_zk(&h1, c1.sparse(), &mut coins());
    let m1 = add(&flatten(&run1.proof.merged_rounds), &h1);
    let m2 = flatten(
        &c2.prove_zk(&ZeroPads(PAD_WORDS), c2.sparse(), &mut coins())
            .proof
            .merged_rounds,
    );
    assert_ne!(m1, m2, "the stacks give different messages");
    let h2 = add(&add(&h1, &m1), &m2);
    let run2 = c2.prove_zk(&h2, c2.sparse(), &mut coins());
    assert_eq!(run1.proof, run2.proof, "coupled proofs are bit-identical");
    assert_eq!(run1.claim, run2.claim);
    assert!(run1.claim.holds(run1.inner.0, &h1));
    assert!(run2.claim.holds(run2.inner.0, &h2));
    assert_ne!(
        run1.inner.0, run2.inner.0,
        "q̂(ρ) differs between the stacks"
    );

    // Fiat–Shamir: fix the pads round by round. Once the words of rounds
    // `< k` agree, round `k`'s challenges and true message are those of a
    // run on the first transcript, so one more pad pair makes round `k`
    // agree too.
    let fs1 = c1.prove_zk(&h1, c1.sparse(), &mut fs());
    let s1 = flatten(&fs1.proof.merged_rounds);
    let mut h2 = h1.clone();
    for k in 0..DENSE_LOG {
        let probe = flatten(&c2.prove_zk(&h2, c2.sparse(), &mut fs()).proof.merged_rounds);
        assert_eq!(probe[..2 * k], s1[..2 * k], "rounds before {k} agree");
        for w in [2 * k, 2 * k + 1] {
            let m = probe[w] + h2[w];
            h2[w] = s1[w] + m;
        }
    }
    let fs2 = c2.prove_zk(&h2, c2.sparse(), &mut fs());
    assert_eq!(
        fs1.proof, fs2.proof,
        "coupled Fiat–Shamir proofs are bit-identical"
    );
    assert_eq!(fs1.claim, fs2.claim);
    assert_eq!(
        c1.verify_zk(&c1.commitment, &fs1.proof, &h1, c1.sparse()),
        Ok(fs1.claim.clone())
    );
    assert_eq!(
        c2.verify_zk(&c2.commitment, &fs2.proof, &h2, c2.sparse()),
        Ok(fs2.claim.clone())
    );
}
