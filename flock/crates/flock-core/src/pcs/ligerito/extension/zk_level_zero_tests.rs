//! Tests of the zero-knowledge level-0 verifier.
//!
//! The production level-0 prover does not exist yet, so these tests drive the
//! verifier with a TEST-ONLY REFERENCE PROVER written below from the
//! specification of the opening: it commits with the production masked
//! commit, runs the lane fold on dense extended vectors, applies the masked
//! fold, and then runs levels `≥ 1` with the production sum-check state, as
//! the plain prover does. It is slow, simple and checks its own algebra with
//! assertions; it is not a template for the production prover.

use super::{
    LeafLayout, SumcheckMessage256, SumcheckProver256, base_table, eq_residual,
    grind_and_sample_queries, induced_basis, ligero_commit, merkle_paths_for, observe_message,
    recursive_verifier_with_basis_succinct, recursive_verifier_with_basis_succinct_zk,
    round_msg_fbase, split_basis, split_coordinates,
    zk_level_zero::{
        LevelZeroDomain, LevelZeroZkProof, LevelZeroZkStatement, ZK_LIGERITO_LABEL,
        extension_correction, folded_extension_basis, level_zero_zk_consistency, masked_fold_claim,
        sparse_prefix_at_residual,
    },
};
use crate::{
    challenger::{Challenger, FsChallenger},
    field::{F128, F256},
    lincheck::build_eq_table,
    merkle::{Hash, HashKind, cap_layer, merkle_tree_salted},
    ntt::additive_ntt_f128::AdditiveNttF128,
    pcs::{
        LOG_PACKING,
        commit::{
            LevelZeroMasks, PcsParams, ZK_LEAF_TAIL_WORDS, commit_lane_major_extended,
            commit_lane_major_masked, extension_coset_weights,
        },
        ligerito::{
            FinalProof, LigeritoProfile, LigeritoProof, ProverConfig, RecursiveProof,
            VerifierConfig, ZK_CLAIM_MASK_GRINDING_BITS, ceil_log2, zk_min_ext_len,
        },
    },
    test_rng::Rng,
};

pub(super) const SEED: [u8; 32] = [0x5a; 32];
pub(super) const DOMAIN: &[u8] = b"zk-level-zero-verifier-test";

/// A deliberate deviation of the reference prover from the specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fault {
    None,
    /// `τ` off by one, everything else consistent with the true sum.
    WrongTau,
    /// The level-0 query functional without the correction on the first
    /// `R` entries (the plain evaluation functional).
    OmitCorrection,
    /// The correction with the factor `w_s` instead of `w_s + 1`.
    CorrectionFactorWs,
    /// Mask lane 1 replaced by random symbols, committed consistently in the
    /// salted tree: the mask row is not a codeword.
    MaskLaneNotCodeword,
    /// The level-0 tree over plain data rows; rows of `t` words.
    UnsaltedRows,
    /// The level-0 tree over plain data rows; rows of `t + 3` words.
    UnsaltedTree,
}

pub(super) struct Shape {
    pub(super) params: PcsParams,
    pub(super) pcfg: ProverConfig,
    pub(super) vcfg: VerifierConfig,
    pub(super) ext_len: usize,
    pub(super) n_pads: usize,
}

impl Shape {
    pub(super) fn log_n(&self) -> usize {
        self.params.m - LOG_PACKING
    }
    pub(super) fn initial_k(&self) -> usize {
        self.params.log_batch_size
    }
    pub(super) fn log_dim(&self) -> usize {
        self.log_n() - self.initial_k()
    }
    pub(super) fn t(&self) -> usize {
        self.params.num_ntts()
    }
    pub(super) fn t0(&self) -> usize {
        self.vcfg.queries[0]
    }
}

/// The embedded 128-bit unique-decoding zero-knowledge profile at m = 22:
/// four lanes of `2^13` words, three committed, `R = 358`, 326 level-0
/// queries, three recursive levels.
pub(super) fn secure_zk_m22() -> Shape {
    let m = 22;
    let profile = LigeritoProfile::SecureZk;
    let params = PcsParams {
        m,
        log_inv_rate: profile.log_inv_rate(),
        log_batch_size: crate::pcs::ligerito::embedded_initial_k(m, profile).unwrap(),
        profile,
        num_lanes: Some(3),
        merkle_hash: HashKind::Blake3,
        zk: true,
    };
    let pcfg = params.ligerito_prover_config().unwrap();
    let vcfg = params.ligerito_verifier_config().unwrap();
    let log_n = m - LOG_PACKING;
    Shape {
        ext_len: zk_min_ext_len(vcfg.queries[0], log_n),
        n_pads: 2 * log_n,
        params,
        pcfg,
        vcfg,
    }
}

/// A small hand-made shape: four full lanes of `2^10` words at level-0
/// rate 1/4 (four cosets), 40 level-0 queries, two recursive levels, SHA-256,
/// small grinding on the batching challenges.
pub(super) fn small_shape() -> Shape {
    let (log_n, initial_k, ks) = (12usize, 2usize, [3usize, 3]);
    let r = ks.len();
    let log_inv_rates = vec![2, 2, 3];
    let mut recursive_log_msg_cols = Vec::new();
    let mut dim = log_n - initial_k + 1;
    for &k in &ks {
        recursive_log_msg_cols.push(dim - k);
        dim = dim - k + 1;
    }
    let queries = vec![40usize, 30, 24];
    let pcfg = ProverConfig {
        log_inv_rates: log_inv_rates.clone(),
        recursive_steps: r,
        initial_log_msg_cols: log_n - initial_k,
        initial_log_num_interleaved: initial_k,
        initial_k,
        recursive_log_msg_cols: recursive_log_msg_cols.clone(),
        recursive_ks: ks.to_vec(),
        queries: queries.clone(),
        grinding_bits: vec![0; r + 1],
        fold_grinding_bits: vec![0; r + 1],
        claim_batch_grinding_bits: vec![1; r + 1],
        consistency_batch_grinding_bits: vec![2; r + 1],
        ood_samples: vec![0; r + 1],
        merkle_hash: HashKind::Sha256,
        stratified: vec![],
    }
    .with_default_stratified();
    let vcfg = VerifierConfig {
        log_inv_rates,
        recursive_steps: r,
        initial_log_msg_cols: log_n - initial_k,
        initial_log_num_interleaved: initial_k,
        initial_k,
        recursive_log_msg_cols,
        recursive_ks: ks.to_vec(),
        queries,
        grinding_bits: vec![0; r + 1],
        fold_grinding_bits: vec![0; r + 1],
        claim_batch_grinding_bits: vec![1; r + 1],
        consistency_batch_grinding_bits: vec![2; r + 1],
        ood_samples: vec![0; r + 1],
        merkle_hash: HashKind::Sha256,
        stratified: vec![],
    }
    .with_default_stratified();
    let n_pads = 6;
    Shape {
        params: PcsParams {
            m: log_n + LOG_PACKING,
            log_inv_rate: 2,
            log_batch_size: initial_k,
            profile: LigeritoProfile::default(),
            num_lanes: Some(4),
            merkle_hash: HashKind::Sha256,
            zk: true,
        },
        ext_len: 40 + 2 + n_pads,
        n_pads,
        pcfg,
        vcfg,
    }
}

/// A statement `⟨q, V·eq(ρ, ·)⟩ + ⟨λ², E_0[t0+2 ..]⟩ = c**` with its
/// witness.
pub(super) struct Instance {
    pub(super) q: Vec<F128>,
    pub(super) ext: Vec<F128>,
    pub(super) rho: Vec<F128>,
    pub(super) v: F128,
    pub(super) pad_weights: Vec<F128>,
    pub(super) target: F128,
}

impl Instance {
    pub(super) fn new(shape: &Shape, rng: &mut Rng) -> Self {
        let (log_n, t, r_len) = (shape.log_n(), shape.t(), shape.ext_len);
        let d = 1usize << shape.log_dim();
        let mut q = vec![F128::ZERO; 1 << log_n];
        q[..t * d].copy_from_slice(&rng.f128_vec(t * d));
        let ext = rng.f128_vec(t * r_len);
        let rho = rng.f128_vec(log_n);
        let v = rng.nonzero();
        let pad_weights = rng.f128_vec(shape.n_pads);
        let eq = build_eq_table(&rho);
        let pads = &ext[shape.t0() + 2..shape.t0() + 2 + shape.n_pads];
        let target = q
            .iter()
            .zip(&eq)
            .fold(F128::ZERO, |acc, (&a, &b)| acc + v * a * b)
            + pads
                .iter()
                .zip(&pad_weights)
                .fold(F128::ZERO, |acc, (&h, &l)| acc + h * l);
        Self {
            q,
            ext,
            rho,
            v,
            pad_weights,
            target,
        }
    }

    pub(super) fn statement<'a>(&'a self, shape: &Shape) -> LevelZeroZkStatement<'a> {
        LevelZeroZkStatement {
            ext_len: shape.ext_len,
            weight: self.v,
            rho_lane: &self.rho[shape.log_dim()..],
            pad_weights: &self.pad_weights,
        }
    }
}

#[derive(Clone)]
pub(super) struct ZkOpening {
    pub(super) proof: LigeritoProof,
    pub(super) zk: LevelZeroZkProof,
    pub(super) cap: Vec<Hash>,
    /// The level-0 positions the opening answered (the verifier derives
    /// them from the transcript; kept for the algebra tests).
    queries_0: Vec<usize>,
    /// The lane challenges, `α_0` and `ζ` of the run (for the algebra tests).
    pub(super) lane_challenges: Vec<F256>,
    alpha_0: Vec<F128>,
    zeta: F256,
}

pub(super) fn word_bytes(words: &[F128]) -> Vec<u8> {
    words
        .iter()
        .flat_map(|w| w.lo.to_le_bytes().into_iter().chain(w.hi.to_le_bytes()))
        .collect()
}

pub(super) fn dot(a: &[F256], b: &[F256]) -> F256 {
    a.iter()
        .zip(b)
        .fold(F256::ZERO, |acc, (&x, &y)| acc + x * y)
}

/// Round message of the lane fold over the lowest remaining lane bit, in the
/// `(u_0, u_2)` convention: `u_0 = Σ ⟨f_{2j}, b_{2j}⟩`,
/// `u_2 = Σ ⟨f_{2j} + f_{2j+1}, b_{2j} + b_{2j+1}⟩`.
fn lane_round_msg(f: &[Vec<F256>], b: &[Vec<F256>]) -> SumcheckMessage256 {
    let mut u_0 = F256::ZERO;
    let mut u_2 = F256::ZERO;
    for j in 0..f.len() / 2 {
        u_0 += dot(&f[2 * j], &b[2 * j]);
        let fs: Vec<F256> = f[2 * j]
            .iter()
            .zip(&f[2 * j + 1])
            .map(|(&x, &y)| x + y)
            .collect();
        let bs: Vec<F256> = b[2 * j]
            .iter()
            .zip(&b[2 * j + 1])
            .map(|(&x, &y)| x + y)
            .collect();
        u_2 += dot(&fs, &bs);
    }
    SumcheckMessage256 { u_0, u_2 }
}

/// Bind the lowest lane bit: `x'_j = x_{2j} + r·(x_{2j+1} + x_{2j})`.
fn fold_lanes(v: &mut Vec<Vec<F256>>, r: F256) {
    let half = v.len() / 2;
    for j in 0..half {
        let folded: Vec<F256> = v[2 * j]
            .iter()
            .zip(&v[2 * j + 1])
            .map(|(&x0, &x1)| x0 + r * (x1 + x0))
            .collect();
        v[j] = folded;
    }
    v.truncate(half);
}

/// TEST-ONLY reference prover of the zero-knowledge level-0 opening (see the
/// module comment), with an optional deliberate fault.
pub(super) fn prove(shape: &Shape, inst: &Instance, fault: Fault) -> ZkOpening {
    let cfg = &shape.pcfg;
    let (k, t) = (shape.initial_k(), shape.t());
    let d_log = shape.log_dim();
    let d = 1usize << d_log;
    let (r_len, t0) = (shape.ext_len, shape.t0());
    let rate_0 = cfg.log_inv_rates[0];
    let block_len_0 = 1usize << (d_log + rate_0);
    let kind = cfg.merkle_hash;
    let statement = inst.statement(shape);

    // ---- Commit: extended data lanes, mask lanes, salted leaves.
    let (_, pd, masks) = commit_lane_major_masked(
        &inst.q,
        &inst.ext,
        r_len,
        &crate::zk::ZkRandomness::from_seed(SEED),
        &shape.params,
    );
    let codeword: Vec<F128> = pd.codeword.to_vec();
    let mut tails: Vec<F128> = (0..block_len_0)
        .flat_map(|x| masks.tail_row(x).to_vec())
        .collect();
    if fault == Fault::MaskLaneNotCodeword {
        let mut rng = Rng::new(0xBAD_C0DE);
        for x in 0..block_len_0 {
            tails[x * ZK_LEAF_TAIL_WORDS + 1] = rng.f128();
        }
    }
    let tree = match fault {
        Fault::UnsaltedRows | Fault::UnsaltedTree => {
            let (_, plain) = commit_lane_major_extended(&inst.q, &inst.ext, r_len, &shape.params);
            assert_eq!(*plain.codeword, codeword[..]);
            plain.merkle_tree.to_vec()
        }
        _ => {
            let tree = merkle_tree_salted(
                &word_bytes(&codeword),
                block_len_0,
                &word_bytes(&tails),
                kind,
            );
            if fault == Fault::None {
                assert_eq!(tree[..], pd.merkle_tree[..], "salted tree reference");
            }
            tree
        }
    };
    let cap = cap_layer(&tree, block_len_0, cfg.level_zero_cap_depth()).to_vec();

    let mut ch = FsChallenger::new(DOMAIN);
    ch.observe_label(ZK_LIGERITO_LABEL);
    ch.observe_f128(inst.target);
    ch.observe_f128(inst.v);
    ch.observe_bytes(cap.as_flattened());

    // ---- Claim mask.
    let e = |l: usize, j: usize| inst.ext[l * r_len + j];
    let eq_lane_rho = build_eq_table(statement.rho_lane);
    let mut tau = (0..t).fold(e(0, t0 + 1), |acc, l| acc + eq_lane_rho[l] * e(l, t0));
    if fault == Fault::WrongTau {
        tau += F128::ONE;
    }
    ch.observe_f128(tau);
    let (claim_mask_nonce, zeta_prime) =
        ch.grind_pow_and_sample_f128(ZK_CLAIM_MASK_GRINDING_BITS as u32);
    assert!(!zeta_prime.is_zero());

    // ---- Lane fold on the extended vectors `(F_l, E_l)` with the basis
    // `(ζ'·V·eq(ρ, l·2^D + ·), B^E_l)`.
    let eq_rho = build_eq_table(&inst.rho);
    let mut fv: Vec<Vec<F256>> = (0..1usize << k)
        .map(|l| {
            let mut v = vec![F256::ZERO; d + r_len];
            if l < t {
                for p in 0..d {
                    v[p] = F256::from(inst.q[l * d + p]);
                }
                for j in 0..r_len {
                    v[d + j] = F256::from(e(l, j));
                }
            }
            v
        })
        .collect();
    let mut bv: Vec<Vec<F256>> = (0..1usize << k)
        .map(|l| {
            let mut v = vec![F256::ZERO; d + r_len];
            for p in 0..d {
                v[p] = F256::from(zeta_prime * inst.v * eq_rho[l * d + p]);
            }
            v[d + t0] = F256::from(eq_lane_rho[l]);
            if l == 0 {
                v[d + t0 + 1] = F256::ONE;
                for (i, &lambda) in inst.pad_weights.iter().enumerate() {
                    v[d + t0 + 2 + i] = F256::from(zeta_prime * lambda);
                }
            }
            v
        })
        .collect();
    let sum: F256 = fv
        .iter()
        .zip(&bv)
        .fold(F256::ZERO, |acc, (f, b)| acc + dot(f, b));
    if fault != Fault::WrongTau {
        assert_eq!(
            sum,
            F256::from(zeta_prime * inst.target + tau),
            "claim mask"
        );
    }
    let mut transcript = Vec::new();
    let msg = lane_round_msg(&fv, &bv);
    transcript.push(msg);
    observe_message(&mut ch, msg);
    let mut lane_challenges = Vec::with_capacity(k);
    for j in 0..k {
        let r = ch.sample_f256();
        lane_challenges.push(r);
        fold_lanes(&mut fv, r);
        fold_lanes(&mut bv, r);
        if j + 1 < k {
            let msg = lane_round_msg(&fv, &bv);
            transcript.push(msg);
            observe_message(&mut ch, msg);
        }
    }
    let (f1, s1) = fv[0].split_at(d);
    let (b1, b1_ext) = bv[0].split_at(d);
    let c1 = dot(&fv[0], &bv[0]);
    assert_eq!(
        b1_ext,
        &folded_extension_basis(&lane_challenges, &statement, zeta_prime, t0)[..],
        "folded extension basis"
    );
    let end = LaneFoldEnd {
        tau,
        claim_mask_nonce,
        lane_challenges,
        transcript,
        f1: f1.to_vec(),
        s1: s1.to_vec(),
        b1: b1.to_vec(),
        b1_ext: b1_ext.to_vec(),
        c1,
    };
    finish_reference(
        cfg, t, r_len, &codeword, &tails, &tree, cap, &masks, fault, end, &mut ch,
    )
}

/// The state of a zero-knowledge level-0 opening at the end of the lane
/// fold: the messages so far and the folded pair `(f¹, S¹)` with its basis
/// `(b¹, b¹_E)` and claim `c¹`.
pub(super) struct LaneFoldEnd {
    pub(super) tau: F128,
    pub(super) claim_mask_nonce: u64,
    pub(super) lane_challenges: Vec<F256>,
    /// The lane-fold messages.
    pub(super) transcript: Vec<SumcheckMessage256>,
    pub(super) f1: Vec<F256>,
    pub(super) s1: Vec<F256>,
    pub(super) b1: Vec<F256>,
    pub(super) b1_ext: Vec<F256>,
    pub(super) c1: F256,
}

/// TEST-ONLY reference continuation of a zero-knowledge level-0 opening from
/// the end of the lane fold: the masked fold, the level-0 queries on the
/// salted leaves, and levels `≥ 1` as the plain prover runs them. `codeword`,
/// `tails` and `tree` are the level-0 data codeword, the leaf tails and the
/// tree, `cap` its cap; `ch` continues the transcript of the lane fold.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_reference<Ch: Challenger>(
    cfg: &ProverConfig,
    t: usize,
    r_len: usize,
    codeword: &[F128],
    tails: &[F128],
    tree: &[Hash],
    cap: Vec<Hash>,
    masks: &LevelZeroMasks,
    fault: Fault,
    end: LaneFoldEnd,
    ch: &mut Ch,
) -> ZkOpening {
    let LaneFoldEnd {
        tau,
        claim_mask_nonce,
        lane_challenges,
        mut transcript,
        f1,
        s1,
        b1,
        b1_ext,
        c1,
    } = end;
    let (f1, s1, b1, b1_ext) = (&f1[..], &s1[..], &b1[..], &b1_ext[..]);
    let d_log = cfg.initial_log_msg_cols;
    let rate_0 = cfg.log_inv_rates[0];
    let block_len_0 = 1usize << (d_log + rate_0);
    assert_eq!(f1.len(), 1usize << d_log);
    assert_eq!(codeword.len(), block_len_0 * t);

    // ---- Masked fold.
    let (g0, g0_ext) = masks.mask_lane(0);
    let (g1, g1_ext) = masks.mask_lane(1);
    let g_data: Vec<F256> = g0
        .iter()
        .zip(&g1)
        .map(|(&a, &b)| F256::from(a) + F256::U * b)
        .collect();
    let g_ext: Vec<F256> = g0_ext
        .iter()
        .zip(&g1_ext)
        .map(|(&a, &b)| F256::from(a) + F256::U * b)
        .collect();
    let omega = dot(&g_data, b1) + dot(&g_ext, b1_ext);
    ch.observe_f256(omega);
    let zeta = ch.sample_f256();
    assert_ne!(zeta, F256::ZERO);
    let f_star: Vec<F256> = g_data.iter().zip(f1).map(|(&g, &f)| g + zeta * f).collect();
    let s_star: Vec<F256> = g_ext.iter().zip(s1).map(|(&g, &s)| g + zeta * s).collect();
    for &s in &s_star {
        ch.observe_f256(s);
    }
    assert_eq!(
        dot(&f_star, b1),
        masked_fold_claim(omega, zeta, c1, &s_star, b1_ext),
        "masked fold claim"
    );

    // ---- Level 1 starts on `f*` with the basis `b¹`, as after a plain code
    // switch.
    let f_split: Vec<F256> = split_coordinates(&f_star)
        .into_iter()
        .map(F256::from)
        .collect();
    let b_split = split_basis(b1);
    let msg = round_msg_fbase(&f_split, &b_split);
    transcript.push(msg);
    observe_message(ch, msg);
    let mut sumcheck = SumcheckProver256::from_folded(f_split, b_split, transcript);

    let r_steps = cfg.recursive_steps;
    let strat = |level: usize| &cfg.stratified[level];
    let cap_depth = |level: usize| cfg.stratified[level].cap_depth();
    let claim_bits = |level: usize| cfg.claim_batch_grinding_bits[level] as u32;
    let consistency_bits = |level: usize| cfg.consistency_batch_grinding_bits[level] as u32;
    let commit_split = |values: &[F256], level: usize, split_dim: usize| {
        let log_lanes = cfg.recursive_ks[level - 1];
        let log_cols = split_dim - log_lanes;
        let log_rate = cfg.log_inv_rates[level];
        let ntt = AdditiveNttF128::standard(log_cols + log_rate);
        ligero_commit(
            &base_table(values),
            log_cols,
            log_lanes,
            log_rate,
            &ntt,
            cfg.merkle_hash,
        )
    };
    let mut claim_batch_grinding_nonces = Vec::new();
    let mut consistency_batch_grinding_nonces = Vec::new();
    let mut grinding_nonces = Vec::new();

    let mut current_split_dim = d_log + 1;
    let mut previous = commit_split(sumcheck.f(), 1, current_split_dim);
    let mut recursive_caps = vec![previous.cap(cap_depth(1)).to_vec()];
    ch.observe_bytes(recursive_caps[0].as_flattened());

    // ---- Level-0 queries on the salted leaves.
    let (nonce, queries_0) = grind_and_sample_queries(
        ch,
        cfg.grinding_bits[0] as u32,
        block_len_0,
        cfg.queries[0],
        strat(0),
    );
    grinding_nonces.push(nonce);
    let (nonce, alpha_0) =
        ch.grind_pow_and_sample_f128_vec(consistency_bits(0), ceil_log2(cfg.queries[0]));
    consistency_batch_grinding_nonces.push(nonce);
    let opened_rows_0: Vec<Vec<F128>> = queries_0
        .iter()
        .map(|&x| {
            let mut row = codeword[x * t..(x + 1) * t].to_vec();
            if fault != Fault::UnsaltedRows {
                row.extend_from_slice(&tails[x * ZK_LEAF_TAIL_WORDS..][..ZK_LEAF_TAIL_WORDS]);
            }
            row
        })
        .collect();
    let initial_proof = RecursiveProof {
        opened_rows: opened_rows_0.clone(),
        merkle_proof: merkle_paths_for(tree, block_len_0, &queries_0, strat(0)),
    };
    let domain = LevelZeroDomain::new(d_log, rate_0);
    let standard = induced_basis(d_log, rate_0, &queries_0, &alpha_0);
    let correction = extension_correction(&domain, &queries_0, &alpha_0, r_len);
    let mut true_basis = standard.clone();
    for (dst, &c) in true_basis.iter_mut().zip(&correction) {
        *dst += c;
    }
    let enforced_0 = f_star
        .iter()
        .zip(&true_basis)
        .fold(F256::ZERO, |acc, (&f, &b)| acc + f * b);
    if fault == Fault::None {
        let (from_rows, correction_from_rows) = level_zero_zk_consistency(
            &domain,
            &opened_rows_0,
            &queries_0,
            t,
            &lane_challenges,
            &alpha_0,
            zeta,
            &s_star,
        )
        .expect("well-formed rows");
        assert_eq!(from_rows, enforced_0, "query functional G_x");
        assert_eq!(correction_from_rows, correction);
    }
    let prover_basis = match fault {
        Fault::OmitCorrection => standard,
        Fault::CorrectionFactorWs => {
            let weights = build_eq_table(&alpha_0);
            let mut basis = standard;
            for (&x, &w) in queries_0.iter().zip(&weights) {
                let (xs, w_s) = domain.novel_prefix(x, r_len);
                for (dst, &b) in basis.iter_mut().zip(&xs) {
                    *dst += w * w_s * b;
                }
            }
            basis
        }
        _ => true_basis,
    };
    let msg = sumcheck.introduce_presplit_basis(prover_basis, enforced_0);
    observe_message(ch, msg);
    let (nonce, beta) = ch.grind_pow_and_sample_f128(claim_bits(1));
    claim_batch_grinding_nonces.push(nonce);
    sumcheck.glue(beta);

    // ---- Levels ≥ 1, as the plain prover runs them.
    let mut recursive_proofs = Vec::new();
    for i in 0..r_steps {
        let k = cfg.recursive_ks[i];
        let mut level_challenges = Vec::with_capacity(k);
        for j in 0..k {
            let challenge = ch.sample_f256();
            level_challenges.push(challenge);
            let msg = if j + 1 == k && i + 1 != r_steps {
                sumcheck.drain(challenge, 1);
                sumcheck.code_switch_and_push_message()
            } else if j == 0 {
                sumcheck.fold_after_switch(challenge)
            } else {
                sumcheck.fold(challenge)
            };
            observe_message(ch, msg);
        }
        let extension_dim = current_split_dim - k;
        let level = i + 1;
        if i + 1 == r_steps {
            let yr = split_coordinates(sumcheck.f());
            for &value in &yr {
                ch.observe_f128(value);
            }
            let (nonce, queries) = grind_and_sample_queries(
                ch,
                cfg.grinding_bits[level] as u32,
                previous.block_len,
                cfg.queries[level],
                strat(level),
            );
            grinding_nonces.push(nonce);
            let (nonce, _) = ch.grind_pow_and_sample_f128_vec(
                consistency_bits(level),
                ceil_log2(cfg.queries[level]),
            );
            consistency_batch_grinding_nonces.push(nonce);
            let (nonce, _) = ch.grind_pow_and_sample_f128(claim_bits(level));
            claim_batch_grinding_nonces.push(nonce);
            let opened_rows = queries.iter().map(|&q| previous.row(q).to_vec()).collect();
            let proof = LigeritoProof {
                initial_cap: cap.clone(),
                initial_proof,
                recursive_caps,
                recursive_proofs,
                final_proof: FinalProof {
                    yr,
                    opened_rows,
                    merkle_proof: merkle_paths_for(
                        &previous.tree,
                        previous.block_len,
                        &queries,
                        strat(level),
                    ),
                },
                sumcheck_transcript: Vec::new(),
                sumcheck_transcript_f256: sumcheck.transcript().to_vec(),
                grinding_nonces,
                ood_values: Vec::new(),
                fold_grinding_nonces: Vec::new(),
                claim_batch_grinding_nonces,
                consistency_batch_grinding_nonces,
            };
            return ZkOpening {
                proof,
                zk: LevelZeroZkProof {
                    tau,
                    claim_mask_nonce,
                    omega,
                    s_star,
                },
                cap,
                queries_0,
                lane_challenges,
                alpha_0,
                zeta,
            };
        }
        current_split_dim = extension_dim + 1;
        let next_level = i + 2;
        let next = commit_split(sumcheck.f(), next_level, current_split_dim);
        let level_cap = next.cap(cap_depth(next_level)).to_vec();
        ch.observe_bytes(level_cap.as_flattened());
        recursive_caps.push(level_cap);
        let (nonce, queries) = grind_and_sample_queries(
            ch,
            cfg.grinding_bits[level] as u32,
            previous.block_len,
            cfg.queries[level],
            strat(level),
        );
        grinding_nonces.push(nonce);
        let (nonce, alpha) = ch
            .grind_pow_and_sample_f128_vec(consistency_bits(level), ceil_log2(cfg.queries[level]));
        consistency_batch_grinding_nonces.push(nonce);
        let opened_rows: Vec<Vec<F128>> =
            queries.iter().map(|&q| previous.row(q).to_vec()).collect();
        recursive_proofs.push(RecursiveProof {
            opened_rows: opened_rows.clone(),
            merkle_proof: merkle_paths_for(
                &previous.tree,
                previous.block_len,
                &queries,
                strat(level),
            ),
        });
        let basis = induced_basis(extension_dim, cfg.log_inv_rates[level], &queries, &alpha);
        let enforced = super::induce_enforced_sum(&opened_rows, &level_challenges, &alpha);
        let msg = sumcheck.introduce_presplit_basis(basis, enforced);
        observe_message(ch, msg);
        let (nonce, beta) = ch.grind_pow_and_sample_f128(claim_bits(next_level));
        claim_batch_grinding_nonces.push(nonce);
        sumcheck.glue(beta);
        previous = next;
    }
    unreachable!("the last level returns")
}

pub(super) fn verify_with(
    shape: &Shape,
    inst: &Instance,
    statement: &LevelZeroZkStatement<'_>,
    proof: &LigeritoProof,
    zk: &LevelZeroZkProof,
    cap: &[Hash],
) -> bool {
    verify_raw(
        shape,
        &shape.vcfg,
        shape.t(),
        inst,
        statement,
        proof,
        zk,
        cap,
    )
}

/// [`verify_with`] under an explicit verifier configuration and lane count.
#[allow(clippy::too_many_arguments)]
fn verify_raw(
    shape: &Shape,
    vcfg: &VerifierConfig,
    t: usize,
    inst: &Instance,
    statement: &LevelZeroZkStatement<'_>,
    proof: &LigeritoProof,
    zk: &LevelZeroZkProof,
    cap: &[Hash],
) -> bool {
    let d_log = shape.log_dim();
    let mut rho_rot = inst.rho[d_log..].to_vec();
    rho_rot.extend_from_slice(&inst.rho[..d_log]);
    let scale = F256::from(inst.v);
    let mut ch = FsChallenger::new(DOMAIN);
    recursive_verifier_with_basis_succinct_zk(
        vcfg,
        proof,
        zk,
        statement,
        shape.log_n(),
        inst.target,
        cap,
        t,
        |ris, residual_log| eq_residual(&rho_rot, ris, residual_log, scale),
        &mut ch,
    )
}

pub(super) fn verify(shape: &Shape, inst: &Instance, op: &ZkOpening) -> bool {
    verify_with(
        shape,
        inst,
        &inst.statement(shape),
        &op.proof,
        &op.zk,
        &op.cap,
    )
}

/// Run `mutate` on a copy of the opening and expect the verifier to reject.
fn rejects(
    shape: &Shape,
    inst: &Instance,
    op: &ZkOpening,
    what: &str,
    mutate: impl Fn(&mut LigeritoProof, &mut LevelZeroZkProof),
) {
    let mut proof = op.proof.clone();
    let mut zk = op.zk.clone();
    mutate(&mut proof, &mut zk);
    assert!(
        !verify_with(shape, inst, &inst.statement(shape), &proof, &zk, &op.cap),
        "accepted: {what}"
    );
}

// ---------------------------------------------------------------------------
// Algebra
// ---------------------------------------------------------------------------

/// `[Ŵ_0(x), …, Ŵ_n(x)]` from the recursive definition of the subspace
/// polynomials of the standard basis (`β_i = x^i`), independently of the
/// verifier's recurrence.
fn subspace_polys_at(x: F128, n: usize) -> Vec<F128> {
    let beta = |i: usize| F128::new(1u64 << i, 0);
    let mut vals: Vec<F128> = core::iter::once(x).chain((0..=n).map(beta)).collect();
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let norm = vals[1 + i];
        out.push(vals[0] * norm.inv());
        for v in vals.iter_mut() {
            *v = *v * (*v + norm);
        }
    }
    out
}

#[test]
fn novel_prefix_and_coset_weight_match_the_definitions() {
    let mut rng = Rng::new(0x11);
    for (d_log, rate) in [(4usize, 1usize), (6, 2), (10, 1), (8, 3)] {
        let domain = LevelZeroDomain::new(d_log, rate);
        let weights = extension_coset_weights(d_log, rate);
        let len = (1usize << d_log) - 3;
        for _ in 0..24 {
            let x = rng.below(domain.block_len());
            let (basis, w_s) = domain.novel_prefix(x, len);
            let w = subspace_polys_at(F128::new(x as u64, 0), d_log);
            assert_eq!(w_s, w[d_log], "Ŵ_D at {x}");
            assert_eq!(w_s, weights[x >> d_log], "coset weight at {x}");
            for (j, &b) in basis.iter().enumerate() {
                let direct = (0..d_log)
                    .filter(|&i| (j >> i) & 1 == 1)
                    .fold(F128::ONE, |acc, i| acc * w[i]);
                assert_eq!(b, direct, "X_{j}({x})");
            }
        }
    }
}

/// The level-0 codeword symbol of a lane with only `E_l[j] = 1` is
/// `X_j(x)`, and with only `F_l[j] = 1` (`j < R`) it is `w_s·X_j(x)`: the two
/// facts the query functional `G_x` rests on, read off the production
/// encoder.
#[test]
fn query_functional_matches_the_extended_encoder() {
    let (m, rate, k, t, r_len) = (7 + 8, 2usize, 1usize, 2usize, 12usize);
    let params = PcsParams {
        m,
        log_inv_rate: rate,
        log_batch_size: k,
        profile: LigeritoProfile::default(),
        num_lanes: Some(t),
        merkle_hash: HashKind::Blake3,
        zk: true,
    };
    let d_log = m - LOG_PACKING - k;
    let d = 1usize << d_log;
    let domain = LevelZeroDomain::new(d_log, rate);
    for j in [0usize, 1, 5, r_len - 1] {
        // Lane 0: unit extension at j. Lane 1: unit data word at j.
        let mut q = vec![F128::ZERO; t * d];
        q[d + j] = F128::ONE;
        let mut ext = vec![F128::ZERO; t * r_len];
        ext[j] = F128::ONE;
        let (_, pd) = commit_lane_major_extended(&q, &ext, r_len, &params);
        for x in 0..domain.block_len() {
            let (basis, w_s) = domain.novel_prefix(x, r_len);
            assert_eq!(pd.codeword[x * t], basis[j], "extension word {j} at {x}");
            assert_eq!(
                pd.codeword[x * t + 1],
                w_s * basis[j],
                "data word {j} at {x}"
            );
        }
    }
}

#[test]
fn sparse_prefix_matches_a_dense_fold() {
    let mut rng = Rng::new(0x22);
    for (n_fixed, residual_log, len) in
        [(3usize, 2usize, 19usize), (5, 0, 32), (2, 4, 5), (0, 3, 8)]
    {
        let coeffs = rng.f128_vec(len);
        let fixed: Vec<F256> = (0..n_fixed).map(|_| rng.f256()).collect();
        let mut dense: Vec<F256> = (0..1usize << (n_fixed + residual_log))
            .map(|j| coeffs.get(j).map_or(F256::ZERO, |&c| F256::from(c)))
            .collect();
        for &p in &fixed {
            let half = dense.len() / 2;
            dense = (0..half)
                .map(|j| dense[2 * j] + p * (dense[2 * j + 1] + dense[2 * j]))
                .collect();
        }
        assert_eq!(
            sparse_prefix_at_residual(&coeffs, &fixed, residual_log),
            dense
        );
    }
}

// ---------------------------------------------------------------------------
// Acceptance and rejection
// ---------------------------------------------------------------------------

#[test]
fn honest_openings_verify() {
    for (name, shape, seed) in [
        ("small", small_shape(), 0x31u64),
        ("secure_zk m22", secure_zk_m22(), 0x32),
    ] {
        let inst = Instance::new(&shape, &mut Rng::new(seed));
        let op = prove(&shape, &inst, Fault::None);
        assert_eq!(op.proof.initial_proof.opened_rows[0].len(), shape.t() + 3);
        assert_eq!(op.zk.s_star.len(), shape.ext_len);
        assert!(
            verify(&shape, &inst, &op),
            "{name}: honest opening rejected"
        );
        // The plain verifier never accepts a zero-knowledge opening.
        let d_log = shape.log_dim();
        let mut rho_rot = inst.rho[d_log..].to_vec();
        rho_rot.extend_from_slice(&inst.rho[..d_log]);
        let mut ch = FsChallenger::new(DOMAIN);
        assert!(!recursive_verifier_with_basis_succinct(
            &shape.vcfg,
            &op.proof,
            shape.log_n(),
            inst.target,
            &op.cap,
            Some(shape.t()),
            |ris, residual_log| eq_residual(&rho_rot, ris, residual_log, F256::from(inst.v)),
            &mut ch,
        ));
    }
}

#[test]
fn rejects_wrong_level_zero_messages() {
    let shape = small_shape();
    let inst = Instance::new(&shape, &mut Rng::new(0x41));
    let op = prove(&shape, &inst, Fault::None);
    assert!(verify(&shape, &inst, &op));
    let t0 = shape.t0();
    rejects(&shape, &inst, &op, "τ", |_, zk| zk.tau += F128::ONE);
    rejects(&shape, &inst, &op, "claim-mask nonce", |_, zk| {
        zk.claim_mask_nonce ^= 1 << 40
    });
    rejects(&shape, &inst, &op, "ω", |_, zk| zk.omega += F256::U);
    for j in [0, t0 - 1, t0, t0 + 1, t0 + 2, shape.ext_len - 1] {
        rejects(&shape, &inst, &op, "S*", |_, zk| zk.s_star[j] += F256::ONE);
    }
    rejects(&shape, &inst, &op, "short S*", |_, zk| {
        zk.s_star.pop();
    });
    rejects(&shape, &inst, &op, "long S*", |_, zk| {
        zk.s_star.push(F256::ZERO)
    });
    rejects(&shape, &inst, &op, "level-1 message", |proof, _| {
        proof.sumcheck_transcript_f256[shape.initial_k()].u_0 += F256::ONE
    });
}

#[test]
fn rejects_tampered_level_zero_rows() {
    let shape = small_shape();
    let t = shape.t();
    let inst = Instance::new(&shape, &mut Rng::new(0x51));
    let op = prove(&shape, &inst, Fault::None);
    assert!(verify(&shape, &inst, &op));
    let flip = |i: usize, w: usize| {
        move |proof: &mut LigeritoProof, _: &mut LevelZeroZkProof| {
            proof.initial_proof.opened_rows[i][w] += F128::new(1, 0)
        }
    };
    rejects(&shape, &inst, &op, "data word", flip(3, 0));
    rejects(
        &shape,
        &inst,
        &op,
        "data word of the last lane",
        flip(7, t - 1),
    );
    rejects(&shape, &inst, &op, "mask word g_0", flip(5, t));
    rejects(&shape, &inst, &op, "mask word g_1", flip(5, t + 1));
    rejects(&shape, &inst, &op, "salt", flip(9, t + 2));
    rejects(&shape, &inst, &op, "row without its salt", |proof, _| {
        proof.initial_proof.opened_rows[2].pop();
    });
    rejects(&shape, &inst, &op, "row with an extra word", |proof, _| {
        proof.initial_proof.opened_rows[2].push(F128::ZERO)
    });
    rejects(&shape, &inst, &op, "all rows without salts", |proof, _| {
        for row in &mut proof.initial_proof.opened_rows {
            row.pop();
        }
    });
    rejects(&shape, &inst, &op, "a dropped row", |proof, _| {
        proof.initial_proof.opened_rows.pop();
    });
}

#[test]
fn rejects_deviating_provers() {
    let shape = small_shape();
    let inst = Instance::new(&shape, &mut Rng::new(0x61));
    for fault in [
        Fault::WrongTau,
        Fault::OmitCorrection,
        Fault::CorrectionFactorWs,
        Fault::MaskLaneNotCodeword,
        Fault::UnsaltedRows,
        Fault::UnsaltedTree,
    ] {
        let op = prove(&shape, &inst, fault);
        assert!(!verify(&shape, &inst, &op), "accepted: {fault:?}");
    }
}

#[test]
fn rejects_a_different_statement() {
    let shape = small_shape();
    let inst = Instance::new(&shape, &mut Rng::new(0x71));
    let op = prove(&shape, &inst, Fault::None);
    let statement = inst.statement(&shape);
    let accept =
        |s: &LevelZeroZkStatement<'_>| verify_with(&shape, &inst, s, &op.proof, &op.zk, &op.cap);
    assert!(accept(&statement));
    let mut pads = inst.pad_weights.clone();
    pads[1] += F128::ONE;
    assert!(!accept(&LevelZeroZkStatement {
        pad_weights: &pads,
        ..statement
    }));
    assert!(!accept(&LevelZeroZkStatement {
        pad_weights: &inst.pad_weights[1..],
        ..statement
    }));
    let mut rho_lane = statement.rho_lane.to_vec();
    rho_lane[0] += F128::ONE;
    assert!(!accept(&LevelZeroZkStatement {
        rho_lane: &rho_lane,
        ..statement
    }));
    assert!(!accept(&LevelZeroZkStatement {
        rho_lane: &statement.rho_lane[1..],
        ..statement
    }));
    assert!(!accept(&LevelZeroZkStatement {
        ext_len: shape.ext_len + 1,
        ..statement
    }));
    assert!(!accept(&LevelZeroZkStatement {
        weight: inst.v + F128::ONE,
        ..statement
    }));
    // An extension too short for the query masks, claim masks and pads.
    let mut zk = op.zk.clone();
    zk.s_star.truncate(shape.t0() + 1 + inst.pad_weights.len());
    assert!(!verify_with(
        &shape,
        &inst,
        &LevelZeroZkStatement {
            ext_len: zk.s_star.len(),
            ..statement
        },
        &op.proof,
        &zk,
        &op.cap
    ));
    // A wrong claim value.
    let mut other = Instance::new(&shape, &mut Rng::new(0x71));
    other.target += F128::ONE;
    assert!(!verify(&shape, &other, &op));
}

#[test]
fn consistency_rejects_malformed_rows_and_positions() {
    let shape = small_shape();
    let t = shape.t();
    let inst = Instance::new(&shape, &mut Rng::new(0x81));
    let op = prove(&shape, &inst, Fault::None);
    let domain = LevelZeroDomain::new(shape.log_dim(), shape.vcfg.log_inv_rates[0]);
    let run = |rows: &[Vec<F128>], queries: &[usize]| {
        level_zero_zk_consistency(
            &domain,
            rows,
            queries,
            t,
            &op.lane_challenges,
            &op.alpha_0,
            op.zeta,
            &op.zk.s_star,
        )
    };
    let rows = &op.proof.initial_proof.opened_rows;
    assert!(run(rows, &op.queries_0).is_some());
    let mut outside = op.queries_0.clone();
    outside[4] = domain.block_len();
    assert!(run(rows, &outside).is_none(), "position outside the domain");
    outside[4] = usize::MAX;
    assert!(
        run(rows, &outside).is_none(),
        "position far outside the domain"
    );
    let mut short = rows.clone();
    short[0].truncate(t + 2);
    assert!(run(&short, &op.queries_0).is_none(), "row of t + 2 words");
    let mut long = rows.clone();
    long[0].push(F128::ONE);
    assert!(run(&long, &op.queries_0).is_none(), "row of t + 4 words");
    let plain: Vec<Vec<F128>> = rows.iter().map(|row| row[..t].to_vec()).collect();
    assert!(run(&plain, &op.queries_0).is_none(), "plain-layout rows");
    assert!(run(&rows[1..], &op.queries_0).is_none(), "one row missing");
    assert_eq!(LeafLayout::Salted.row_len(t), t + ZK_LEAF_TAIL_WORDS);
}

/// The salt word is the last word of every opened row and enters only the
/// leaf hash: replacing every salt word by unrelated values leaves the
/// verifier's algebra (enforced value and correction) bit-identical.
#[test]
fn salt_word_never_enters_the_algebra() {
    let shape = small_shape();
    let t = shape.t();
    let inst = Instance::new(&shape, &mut Rng::new(0x91));
    let op = prove(&shape, &inst, Fault::None);
    let domain = LevelZeroDomain::new(shape.log_dim(), shape.vcfg.log_inv_rates[0]);
    let run = |rows: &[Vec<F128>]| {
        level_zero_zk_consistency(
            &domain,
            rows,
            &op.queries_0,
            t,
            &op.lane_challenges,
            &op.alpha_0,
            op.zeta,
            &op.zk.s_star,
        )
        .unwrap()
    };
    let honest = run(&op.proof.initial_proof.opened_rows);
    let mut rng = Rng::new(0x92);
    for fill in [None, Some(F128::ZERO), Some(F128::new(u64::MAX, u64::MAX))] {
        let mut rows = op.proof.initial_proof.opened_rows.clone();
        for row in &mut rows {
            row[t + 2] = fill.unwrap_or_else(|| rng.f128());
        }
        assert_eq!(run(&rows), honest);
    }
    // Control: the mask words do enter it.
    let mut rows = op.proof.initial_proof.opened_rows.clone();
    rows[0][t + 1] += F128::ONE;
    assert_ne!(run(&rows).0, honest.0);
}

/// The lane count and the configuration are part of the statement: another
/// lane count, or a configuration with out-of-domain samples (which the
/// zero-knowledge level 0 does not support), rejects.
#[test]
fn rejects_a_wrong_lane_count_or_configuration() {
    let shape = small_shape();
    let inst = Instance::new(&shape, &mut Rng::new(0xA1));
    let op = prove(&shape, &inst, Fault::None);
    let statement = inst.statement(&shape);
    let run = |vcfg: &VerifierConfig, t: usize| {
        verify_raw(
            &shape, vcfg, t, &inst, &statement, &op.proof, &op.zk, &op.cap,
        )
    };
    assert!(run(&shape.vcfg, shape.t()));
    for t in [0, shape.t() - 1, shape.t() + 1] {
        assert!(!run(&shape.vcfg, t), "lane count {t}");
    }
    for level in 0..shape.vcfg.ood_samples.len() {
        let mut vcfg = shape.vcfg.clone();
        vcfg.ood_samples[level] = 1;
        assert!(
            !run(&vcfg, shape.t()),
            "out-of-domain sample at level {level}"
        );
    }
}
