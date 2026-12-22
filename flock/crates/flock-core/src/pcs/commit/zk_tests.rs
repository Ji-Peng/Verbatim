//! Tests of the zero-knowledge level-0 encoding (extended lanes), of the
//! layout-only lane count, and of the mask lanes, salted leaves and level-0
//! openings.
//!
//! The reference evaluates the novel-basis polynomials directly from their
//! definition (`W_0(z) = z`, `W_i(z) = W_{i-1}(z)·(W_{i-1}(z) + W_{i-1}(β_{i-1}))`,
//! `Ŵ_i = W_i / W_i(β_i)`, `X_j = Π_{i ∈ bits(j)} Ŵ_i`) at the domain points
//! of the standard basis (`β_i = x^i`, position `p` is the field element
//! whose integer encoding is `p`), independently of the transform.

use std::time::Instant;

use super::{
    PcsParams, ZK_LEAF_TAIL_WORDS, commit_lane_major, commit_lane_major_extended,
    commit_lane_major_masked, extension_coset_weights, live_lane_count, salt_word, word_salt,
    zk_leaf_salt, zk_mask_lane,
};
use crate::{
    field::F128,
    merkle::{
        HashKind, cap_layer, hash_pair, hash_salted_leaf, merkle_tree,
        merkle_tree_from_prehashed_level,
    },
    pcs::{
        ligerito::{LeafLayout, LigeritoProfile, open_level_zero_zk, verify_level_opens_with},
        pack::LOG_PACKING,
        stratified::LevelSchedule,
    },
    test_rng::Rng,
    zk::ZkRandomness,
};

fn beta(i: usize) -> F128 {
    F128::new(1u64 << i, 0)
}

fn point(p: usize) -> F128 {
    F128::new(p as u64, 0)
}

/// `[Ŵ_0(x), …, Ŵ_{n-1}(x)]` from the recursive definition.
fn subspace_polys_at(x: F128, n: usize) -> Vec<F128> {
    // vals[0] = W_i(x), vals[1 + k] = W_i(β_k).
    let mut vals: Vec<F128> = core::iter::once(x).chain((0..n).map(beta)).collect();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let norm = vals[1 + i];
        out.push(vals[0] * norm.inv());
        for v in vals.iter_mut() {
            *v = *v * (*v + norm);
        }
    }
    out
}

/// `[X_0(x), …, X_{n_coeffs-1}(x)]`, `n_coeffs` a power of two.
fn novel_basis_at(x: F128, n_coeffs: usize) -> Vec<F128> {
    let bits = n_coeffs.trailing_zeros() as usize;
    let w = subspace_polys_at(x, bits);
    (0..n_coeffs)
        .map(|j| {
            (0..bits)
                .filter(|i| (j >> i) & 1 == 1)
                .fold(F128::ONE, |acc, i| acc * w[i])
        })
        .collect()
}

fn lane_params(m: usize, log_inv_rate: usize, log_batch_size: usize, t: usize) -> PcsParams {
    PcsParams {
        m,
        log_inv_rate,
        log_batch_size,
        profile: Default::default(),
        num_lanes: Some(t),
        merkle_hash: HashKind::Blake3,
        zk: true,
    }
}

/// A full padded lane-major stack with random content in its first `c` lanes.
fn stack(rng: &mut Rng, m: usize, d: usize, c: usize) -> Vec<F128> {
    let mut q = vec![F128::ZERO; 1usize << (m - LOG_PACKING)];
    let content = rng.f128_vec(c * d);
    q[..c * d].copy_from_slice(&content);
    q
}

/// Rank over F_{2^128} by Gaussian elimination.
fn rank(mut rows: Vec<Vec<F128>>) -> usize {
    let n_cols = rows.first().map_or(0, Vec::len);
    let mut r = 0;
    for col in 0..n_cols {
        let Some(pivot) = (r..rows.len()).find(|&i| !rows[i][col].is_zero()) else {
            continue;
        };
        rows.swap(r, pivot);
        let inv = rows[r][col].inv();
        let pivot_row: Vec<F128> = rows[r].iter().map(|&v| v * inv).collect();
        for (i, row) in rows.iter_mut().enumerate() {
            if i != r && !row[col].is_zero() {
                let f = row[col];
                for (v, &p) in row.iter_mut().zip(&pivot_row) {
                    *v += f * p;
                }
            }
        }
        rows[r] = pivot_row;
        r += 1;
    }
    r
}

/// `w_s` is the value of `Ŵ_D` on every point of coset `s`, and 0 on coset 0.
#[test]
fn coset_weights_are_the_subspace_polynomial_on_each_coset() {
    for (log_dim, log_inv_rate) in [(1, 1), (3, 1), (4, 2), (5, 3), (6, 1), (2, 4)] {
        let weights = extension_coset_weights(log_dim, log_inv_rate);
        assert_eq!(weights.len(), 1 << log_inv_rate);
        assert!(weights[0].is_zero());
        let d = 1usize << log_dim;
        for (s, &w) in weights.iter().enumerate() {
            for y in 0..d {
                let w_hat = subspace_polys_at(point(s * d + y), log_dim + 1)[log_dim];
                assert_eq!(w, w_hat, "D={log_dim} r={log_inv_rate} s={s} y={y}");
            }
        }
    }
}

/// The extended commit's codeword is the evaluation of
/// `P_l = Σ_{j<R} E_l[j]·X_j + Σ_{R≤j<2^D} F_l[j]·X_j + Σ_{j<R} F_l[j]·X_{2^D+j}`
/// at every domain point, for every committed lane (data lanes, an all-zero
/// committed lane, and an extension filling the whole lane length), at rates
/// 1/2, 1/4 and 1/8; the cap is the Merkle cap of that codeword. With `R = 0`
/// the same reference reproduces the plain lane-major commit, which checks
/// the reference itself.
#[test]
fn extended_commit_matches_direct_evaluation() {
    let mut rng = Rng::new(0x2E_C0DE);
    // (log_dim, log_inv_rate, log_batch_size, t, content lanes, R)
    for (log_dim, log_inv_rate, log_batch_size, t, c, ext_len) in [
        (5, 1, 2, 3, 3, 9),
        (5, 1, 2, 4, 2, 32),
        (4, 2, 2, 3, 3, 5),
        (4, 3, 1, 2, 1, 16),
        (6, 1, 2, 3, 3, 1),
        (5, 2, 2, 3, 3, 0),
    ] {
        let m = LOG_PACKING + log_batch_size + log_dim;
        let d = 1usize << log_dim;
        let params = lane_params(m, log_inv_rate, log_batch_size, t);
        let q = stack(&mut rng, m, d, c);
        let ext = rng.f128_vec(t * ext_len);
        let (commitment, pd) = commit_lane_major_extended(&q, &ext, ext_len, &params);

        let n_pos = params.n_positions();
        assert_eq!(pd.codeword.len(), n_pos * t);
        let mut expected = vec![F128::ZERO; n_pos * t];
        for l in 0..t {
            let mut coeffs = vec![F128::ZERO; n_pos];
            coeffs[..d].copy_from_slice(&q[l * d..(l + 1) * d]);
            for j in 0..ext_len {
                coeffs[j] = ext[l * ext_len + j];
                coeffs[d + j] = q[l * d + j];
            }
            for p in 0..n_pos {
                let x = novel_basis_at(point(p), n_pos);
                expected[p * t + l] = coeffs
                    .iter()
                    .zip(&x)
                    .fold(F128::ZERO, |acc, (&a, &b)| acc + a * b);
            }
        }
        let ctx = format!("D={log_dim} r={log_inv_rate} t={t} c={c} R={ext_len}");
        assert!(pd.codeword == expected, "codeword ({ctx})");
        let bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(expected.as_ptr() as *const u8, expected.len() * 16)
        };
        let tree = merkle_tree(bytes, params.n_leaves(), params.merkle_hash);
        let cap = cap_layer(&tree, params.n_leaves(), params.level_zero_cap_depth());
        assert_eq!(commitment.cap, cap, "cap ({ctx})");
        assert!(pd.merkle_tree == tree, "tree ({ctx})");
        if ext_len == 0 {
            let plain = PcsParams {
                zk: false,
                ..params.clone()
            };
            let (c_plain, pd_plain) = commit_lane_major(&q, &plain);
            assert_eq!(c_plain.cap, commitment.cap, "plain cap ({ctx})");
            assert!(pd_plain.codeword == pd.codeword, "plain codeword ({ctx})");
        }
    }
}

/// An empty extension commits exactly what the plain lane-major commit does,
/// dead lanes included, at a size where the plain commit takes its skip.
#[test]
fn empty_extension_is_the_plain_lane_major_commit() {
    let mut rng = Rng::new(0xE0_1A4E);
    for (m, log_inv_rate, log_batch_size, t, c) in
        [(15, 1, 4, 15, 7), (14, 2, 3, 7, 0), (16, 1, 6, 64, 64)]
    {
        let d = 1usize << (m - LOG_PACKING - log_batch_size);
        let params = lane_params(m, log_inv_rate, log_batch_size, t);
        let q = stack(&mut rng, m, d, c);
        let (c_ext, pd_ext) = commit_lane_major_extended(&q, &[], 0, &params);
        let plain = PcsParams {
            zk: false,
            ..params
        };
        let (c_plain, pd_plain) = commit_lane_major(&q, &plain);
        assert_eq!(c_ext.cap, c_plain.cap, "cap (m={m}, t={t}, c={c})");
        assert!(pd_ext.codeword == pd_plain.codeword, "codeword (m={m})");
        assert!(pd_ext.merkle_tree == pd_plain.merkle_tree, "tree (m={m})");
    }
}

/// In zero-knowledge mode the lane count is the layout's, whatever the
/// stack holds; outside it the scan still trims the dead lanes. The skip is
/// value-identical, so the plain commit gives the same bytes either way.
#[test]
fn zk_mode_encodes_every_committed_lane() {
    let mut rng = Rng::new(0x5C_A11);
    let (m, log_inv_rate, log_batch_size) = (15, 1, 4);
    let d = 1usize << (m - LOG_PACKING - log_batch_size);
    for (t, c) in [(15, 7), (15, 0), (9, 9)] {
        let zk = lane_params(m, log_inv_rate, log_batch_size, t);
        let clear = PcsParams {
            zk: false,
            ..zk.clone()
        };
        let q = stack(&mut rng, m, d, c);
        assert_eq!(live_lane_count(&q, t, d, &zk), t, "t={t} c={c}");
        if std::env::var_os("FLOCK_NTT_NO_SKIP").is_none() {
            assert_eq!(live_lane_count(&q, t, d, &clear), c, "t={t} c={c}");
        }
        let (c_zk, pd_zk) = commit_lane_major(&q, &zk);
        let (c_clear, pd_clear) = commit_lane_major(&q, &clear);
        assert_eq!(c_zk.cap, c_clear.cap, "t={t} c={c}");
        assert!(pd_zk.codeword == pd_clear.codeword, "t={t} c={c}");
    }
}

/// The codeword depends on the extension linearly, through `X_j(x)`, and for
/// random sets of `t0` distinct positions the dependence on `E_l[0..t0)` has
/// full rank `t0`. Lane `l < t0` carries the unit extension `e_l`, so the
/// difference against the commit without extension is `X_l` on lane `l`
/// (and zero on the other lanes): one commit yields the whole matrix.
#[test]
fn extension_dependence_has_full_rank_on_query_sets() {
    let mut rng = Rng::new(0x7A_4E);
    // 2^8 data words per lane, rate 1/2 (512 positions), 48 committed lanes;
    // t0 = 40 query masks, R = t0 + 54.
    let (log_dim, log_inv_rate, log_batch_size, t) = (8, 1, 6, 48);
    let (t0, ext_len) = (40usize, 94usize);
    let m = LOG_PACKING + log_batch_size + log_dim;
    let d = 1usize << log_dim;
    let params = lane_params(m, log_inv_rate, log_batch_size, t);
    let q = stack(&mut rng, m, d, t);
    let mut unit = vec![F128::ZERO; t * ext_len];
    for l in 0..t0 {
        unit[l * ext_len + l] = F128::ONE;
    }
    let zero = vec![F128::ZERO; t * ext_len];
    let (_, pd_unit) = commit_lane_major_extended(&q, &unit, ext_len, &params);
    let (_, pd_zero) = commit_lane_major_extended(&q, &zero, ext_len, &params);
    let n_pos = params.n_positions();
    let diff: Vec<F128> = pd_unit
        .codeword
        .iter()
        .zip(pd_zero.codeword.iter())
        .map(|(&a, &b)| a + b)
        .collect();
    for p in [0, 1, 77, d, d + 5, n_pos - 1] {
        let x = novel_basis_at(point(p), n_pos);
        for l in 0..t {
            let want = if l < t0 { x[l] } else { F128::ZERO };
            assert_eq!(diff[p * t + l], want, "p={p} l={l}");
        }
    }
    let matrix = |positions: &[usize]| -> Vec<Vec<F128>> {
        positions
            .iter()
            .map(|&p| diff[p * t..p * t + t0].to_vec())
            .collect()
    };
    for trial in 0..40 {
        let perm = rng.permutation(n_pos);
        let positions = &perm[..t0];
        assert_eq!(rank(matrix(positions)), t0, "trial {trial}");
    }
    // Sensitivity: a repeated position loses one rank.
    let mut repeated: Vec<usize> = rng.permutation(n_pos)[..t0].to_vec();
    repeated[t0 - 1] = repeated[0];
    assert_eq!(rank(matrix(&repeated)), t0 - 1);
}

#[test]
#[should_panic(expected = "zero-knowledge mode")]
fn extended_commit_requires_the_zk_flag() {
    let mut params = lane_params(12, 1, 2, 4);
    params.zk = false;
    let q = vec![F128::ZERO; 1 << (12 - LOG_PACKING)];
    let _ = commit_lane_major_extended(&q, &[F128::ZERO; 4], 1, &params);
}

#[test]
#[should_panic(expected = "lane-major layout")]
fn extended_commit_requires_the_lane_major_layout() {
    let mut params = lane_params(12, 1, 2, 4);
    params.num_lanes = None;
    let q = vec![F128::ZERO; 1 << (12 - LOG_PACKING)];
    let _ = commit_lane_major_extended(&q, &[F128::ZERO; 4], 1, &params);
}

#[test]
#[should_panic(expected = "extension words for each")]
fn extended_commit_checks_the_extension_length() {
    let params = lane_params(12, 1, 2, 3);
    let q = vec![F128::ZERO; 1 << (12 - LOG_PACKING)];
    let _ = commit_lane_major_extended(&q, &[F128::ZERO; 4], 1, &params);
}

#[test]
#[should_panic(expected = "exceeds the lane length")]
fn extended_commit_bounds_the_extension_by_the_lane_length() {
    let params = lane_params(12, 1, 2, 1);
    let d = 1usize << (12 - LOG_PACKING - 2);
    let q = vec![F128::ZERO; 1 << (12 - LOG_PACKING)];
    let _ = commit_lane_major_extended(&q, &vec![F128::ZERO; d + 1], d + 1, &params);
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

/// Commit time at 2^22 committed bits (64 lanes of 2^9 words, rate 1/2), in
/// one process with interleaved repetitions: the plain commit with and
/// without the zero-knowledge flag and the extended commit, each on a random
/// and on an all-zero stack. Asserts that the extended commit's time does not
/// depend on the data (zero versus random within a factor 1.5 of the
/// medians). A timing measurement, so it is not part of the default run:
/// `cargo test --release -p flock-core --lib zk_tests::commit_timing -- --ignored --nocapture`.
#[test]
#[ignore = "timing measurement"]
fn commit_timing_is_data_independent_in_zk_mode() {
    let reps: usize = std::env::var("FLOCK_ZK_COMMIT_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(31);
    let (m, log_inv_rate, log_batch_size, t) = (22, 1, 6, 64);
    // Level-0 query count of the 22-variable unique-decoding profile plus the
    // claim masks and the merged-sum-check pads: 298 + 54.
    let ext_len = 352;
    let d = 1usize << (m - LOG_PACKING - log_batch_size);
    let zk = lane_params(m, log_inv_rate, log_batch_size, t);
    let clear = PcsParams {
        zk: false,
        ..zk.clone()
    };
    let mut rng = Rng::new(0x71_3E);
    let q_rand = stack(&mut rng, m, d, t);
    let q_zero = vec![F128::ZERO; q_rand.len()];
    let ext = rng.f128_vec(t * ext_len);
    let ext_zero = vec![F128::ZERO; t * ext_len];

    type Case<'a> = (&'a str, Box<dyn Fn() + 'a>);
    let cases: Vec<Case<'_>> = vec![
        (
            "plain, flag off, random",
            Box::new(|| drop(commit_lane_major(&q_rand, &clear))),
        ),
        (
            "plain, flag off, zero",
            Box::new(|| drop(commit_lane_major(&q_zero, &clear))),
        ),
        (
            "plain, flag on,  random",
            Box::new(|| drop(commit_lane_major(&q_rand, &zk))),
        ),
        (
            "plain, flag on,  zero",
            Box::new(|| drop(commit_lane_major(&q_zero, &zk))),
        ),
        (
            "extended,        random",
            Box::new(|| drop(commit_lane_major_extended(&q_rand, &ext, ext_len, &zk))),
        ),
        (
            "extended,        zero",
            Box::new(|| drop(commit_lane_major_extended(&q_zero, &ext_zero, ext_len, &zk))),
        ),
    ];
    for (_, run) in &cases {
        run(); // warm the scratch pool and the caches
    }
    let mut samples = vec![Vec::with_capacity(reps); cases.len()];
    for _ in 0..reps {
        for (i, (_, run)) in cases.iter().enumerate() {
            let t0 = Instant::now();
            run();
            samples[i].push(t0.elapsed().as_secs_f64() * 1e3);
        }
    }
    let threads = rayon::current_num_threads();
    println!(
        "commit timing, m = {m} (2^22 committed bits), {t} lanes x 2^{} words, rate 1/2, \
         R = {ext_len}, {reps} reps, {threads} threads",
        d.trailing_zeros()
    );
    let mut medians = Vec::new();
    for ((name, _), s) in cases.iter().zip(samples.iter_mut()) {
        let min = s.iter().cloned().fold(f64::INFINITY, f64::min);
        let med = median_ms(s);
        medians.push(med);
        println!("  {name}: median {med:7.3} ms, min {min:7.3} ms");
    }
    let ratio = medians[5] / medians[4];
    println!("  extended zero / random: {ratio:.3}");
    assert!(
        (1.0 / 1.5..1.5).contains(&ratio),
        "extended commit time depends on the data: ratio {ratio:.3}"
    );
}

// ---------------------------------------------------------------------------
// Mask lanes, salted leaves, level-0 openings.
// ---------------------------------------------------------------------------

fn as_bytes(words: &[F128]) -> &[u8] {
    unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 16) }
}

fn seed(byte: u8) -> ZkRandomness {
    let mut s = [0u8; 32];
    for (i, b) in s.iter_mut().enumerate() {
        *b = byte.wrapping_mul(31).wrapping_add(i as u8);
    }
    ZkRandomness::from_seed(s)
}

/// Evaluation at position `p` of the extended-lane polynomial with data
/// `data` (`2^D` words) and extension `ext` (`R` words), from the definition
/// of the novel basis.
fn extended_poly_at(data: &[F128], ext: &[F128], n_pos: usize, p: usize) -> F128 {
    let d = data.len();
    let mut coeffs = vec![F128::ZERO; n_pos];
    coeffs[..d].copy_from_slice(data);
    for (j, &e) in ext.iter().enumerate() {
        coeffs[j] = e;
        coeffs[d + j] = data[j];
    }
    let x = novel_basis_at(point(p), n_pos);
    coeffs
        .iter()
        .zip(&x)
        .fold(F128::ZERO, |acc, (&a, &b)| acc + a * b)
}

/// The masked commit's data codeword is the extended commit's, bit for bit;
/// its tree is the salted tree of the data rows and the leaf tails (checked
/// against a sequential reference built from the scalar leaf specification);
/// the cap is that tree's cap; and the mask symbols are the evaluations of
/// the two seeded polynomials of degree `< 2^D + R`, from the definition of
/// the novel basis. Both hashes, rates 1/2 and 1/4, `R = 0` included.
#[test]
fn masked_commit_is_extended_data_plus_seeded_mask_lanes_under_salted_leaves() {
    let mut rng = Rng::new(0x3A_5C);
    // (log_dim, log_inv_rate, log_batch_size, t, content lanes, R, hash)
    for (log_dim, log_inv_rate, log_batch_size, t, c, ext_len, hash) in [
        (5, 1, 2, 3, 3, 9, HashKind::Blake3),
        (5, 1, 2, 4, 2, 32, HashKind::Sha256),
        (4, 2, 2, 3, 3, 5, HashKind::Blake3),
        (6, 1, 3, 8, 8, 0, HashKind::Blake3),
    ] {
        let m = LOG_PACKING + log_batch_size + log_dim;
        let d = 1usize << log_dim;
        let params = PcsParams {
            merkle_hash: hash,
            ..lane_params(m, log_inv_rate, log_batch_size, t)
        };
        let q = stack(&mut rng, m, d, c);
        let ext = rng.f128_vec(t * ext_len);
        let sd = seed(c as u8 + 1);
        let (com, pd, masks) = commit_lane_major_masked(&q, &ext, ext_len, &sd, &params);
        let (com_ext, pd_ext) = commit_lane_major_extended(&q, &ext, ext_len, &params);
        let ctx = format!("D={log_dim} r={log_inv_rate} t={t} R={ext_len} {hash}");
        assert!(pd.codeword == pd_ext.codeword, "data codeword ({ctx})");
        assert_ne!(com.cap, com_ext.cap, "salted cap differs ({ctx})");

        let n = params.n_positions();
        assert_eq!(masks.num_leaves(), n);
        assert_eq!(masks.ext_len(), ext_len);
        // Mask symbols from the definition.
        for lane in 0..2 {
            let (g, g_ext) = zk_mask_lane(&sd, lane, log_dim, ext_len);
            assert_eq!((g.len(), g_ext.len()), (d, ext_len));
            assert_eq!(masks.mask_lane(lane), (g.clone(), g_ext.clone()));
            for x in 0..n {
                assert_eq!(
                    masks.mask_symbols(x)[lane],
                    extended_poly_at(&g, &g_ext, n, x),
                    "mask lane {lane} at {x} ({ctx})"
                );
            }
        }
        // Salts and the tail layout.
        for x in 0..n {
            let tail = masks.tail_row(x);
            assert_eq!(tail.len(), ZK_LEAF_TAIL_WORDS);
            assert_eq!(masks.salt(x), zk_leaf_salt(&sd, x));
            assert_eq!(tail[2], salt_word(&zk_leaf_salt(&sd, x)));
            assert_eq!(word_salt(tail[2]), masks.salt(x));
        }
        // Sequential reference tree.
        let mut tree: Vec<_> = (0..n)
            .map(|x| {
                hash_salted_leaf(
                    as_bytes(&pd.codeword[x * t..(x + 1) * t]),
                    as_bytes(masks.tail_row(x)),
                    x as u64,
                    hash,
                )
            })
            .collect();
        let (mut start, mut len) = (0, n);
        while len > 1 {
            for i in 0..len / 2 {
                let h = hash_pair(&tree[start + 2 * i], &tree[start + 2 * i + 1], hash);
                tree.push(h);
            }
            start += len;
            len /= 2;
        }
        assert!(pd.merkle_tree == tree, "tree ({ctx})");
        let cap = cap_layer(&tree, n, params.level_zero_cap_depth());
        assert_eq!(com.cap, cap, "cap ({ctx})");
    }
}

/// The seed alone determines the mask lanes and salts: the same seed gives
/// the same commitment, another seed changes every salt and the mask
/// symbols but not the data codeword. Salts of distinct leaves differ.
#[test]
fn mask_lanes_and_salts_come_from_the_seed() {
    let mut rng = Rng::new(0x5EED);
    let (log_dim, log_batch_size, t, ext_len) = (6, 2, 4, 20);
    let m = LOG_PACKING + log_batch_size + log_dim;
    let params = lane_params(m, 1, log_batch_size, t);
    let q = stack(&mut rng, m, 1 << log_dim, t);
    let ext = rng.f128_vec(t * ext_len);
    let (c1, pd1, m1) = commit_lane_major_masked(&q, &ext, ext_len, &seed(1), &params);
    let (c1b, pd1b, m1b) = commit_lane_major_masked(&q, &ext, ext_len, &seed(1), &params);
    let (c2, pd2, m2) = commit_lane_major_masked(&q, &ext, ext_len, &seed(2), &params);
    assert_eq!(c1.cap, c1b.cap);
    assert!(pd1.merkle_tree == pd1b.merkle_tree);
    assert!(pd1.codeword == pd2.codeword);
    assert_ne!(c1.cap, c2.cap);
    let n = m1.num_leaves();
    let mut salts: Vec<_> = (0..n).map(|x| m1.salt(x)).collect();
    for x in 0..n {
        assert_eq!(m1.tail_row(x), m1b.tail_row(x));
        assert_ne!(m1.salt(x), m2.salt(x), "salt {x}");
        assert_ne!(m1.mask_symbols(x), m2.mask_symbols(x), "mask symbols {x}");
    }
    salts.sort();
    salts.dedup();
    assert_eq!(salts.len(), n, "salts repeat");
}

/// Level-0 opening in zero-knowledge mode: rows of `t` data words, two mask
/// words and the salt word, verified against the salted cap at random
/// positions (with a repeated one). Rejected: one changed bit in any data
/// word, in either mask word or in the salt; a salt from another seed; a row
/// without its tail or with an extra word; the plain leaf layout; a path of
/// another position.
#[test]
fn level_zero_zk_opening_round_trips_and_rejects_tampering() {
    let mut rng = Rng::new(0x0FE4);
    for (log_dim, log_inv_rate, log_batch_size, t, ext_len, nq, hash) in [
        (7, 1, 2, 4, 40, 24, HashKind::Blake3),
        (6, 2, 3, 7, 11, 13, HashKind::Sha256),
        (6, 1, 6, 64, 30, 20, HashKind::Blake3),
    ] {
        let m = LOG_PACKING + log_batch_size + log_dim;
        let params = PcsParams {
            merkle_hash: hash,
            ..lane_params(m, log_inv_rate, log_batch_size, t)
        };
        let q = stack(&mut rng, m, 1 << log_dim, t);
        let ext = rng.f128_vec(t * ext_len);
        let (_, pd, masks) = commit_lane_major_masked(&q, &ext, ext_len, &seed(9), &params);
        let (_, _, other) = commit_lane_major_masked(&q, &ext, ext_len, &seed(10), &params);
        let n = params.n_positions();
        let sched = LevelSchedule::decompose(nq, params.k_code());
        let cap = cap_layer(&pd.merkle_tree, n, sched.cap_depth()).to_vec();
        let mut queries: Vec<usize> = (0..nq).map(|_| rng.next_u64() as usize % n).collect();
        queries[nq - 1] = queries[0];
        let proof = open_level_zero_zk(&pd.codeword, &pd.merkle_tree, &masks, t, &queries, &sched);
        assert_eq!(proof.opened_rows.len(), nq);
        assert!(
            proof
                .opened_rows
                .iter()
                .all(|r| r.len() == t + ZK_LEAF_TAIL_WORDS)
        );
        assert_eq!(LeafLayout::Salted.row_len(t), t + 3);
        let verify = |rows: &[Vec<F128>], qs: &[usize], layout: LeafLayout| {
            verify_level_opens_with(
                &cap,
                n,
                qs,
                rows,
                t,
                &proof.merkle_proof,
                hash,
                &sched,
                layout,
            )
        };
        let ctx = format!("D={log_dim} t={t} {hash}");
        assert!(
            verify(&proof.opened_rows, &queries, LeafLayout::Salted),
            "honest ({ctx})"
        );
        assert!(
            !verify(&proof.opened_rows, &queries, LeafLayout::Plain),
            "plain ({ctx})"
        );

        let i = nq / 2;
        for word in [0, t - 1, t, t + 1, t + 2] {
            for bit in [0u32, 63, 64, 127] {
                let mut rows = proof.opened_rows.clone();
                if bit < 64 {
                    rows[i][word].lo ^= 1 << bit;
                } else {
                    rows[i][word].hi ^= 1 << (bit - 64);
                }
                assert!(
                    !verify(&rows, &queries, LeafLayout::Salted),
                    "word {word} bit {bit} ({ctx})"
                );
            }
        }
        let mut rows = proof.opened_rows.clone();
        rows[i][t + 2] = salt_word(&other.salt(queries[i]));
        assert!(
            !verify(&rows, &queries, LeafLayout::Salted),
            "other salt ({ctx})"
        );
        let mut rows = proof.opened_rows.clone();
        rows[i].truncate(t);
        assert!(
            !verify(&rows, &queries, LeafLayout::Salted),
            "no tail ({ctx})"
        );
        assert!(
            !verify(&rows, &queries, LeafLayout::Plain),
            "no tail, plain ({ctx})"
        );
        let mut rows = proof.opened_rows.clone();
        rows[i].push(F128::ZERO);
        assert!(
            !verify(&rows, &queries, LeafLayout::Salted),
            "extra word ({ctx})"
        );
        let mut qs = queries.clone();
        qs[i] ^= 1;
        assert!(
            !verify(&proof.opened_rows, &qs, LeafLayout::Salted),
            "position ({ctx})"
        );
    }
}

/// The leaf position is part of the salted leaf digest. A committed row
/// (data, mask words and its correct salt) whose digest is planted at
/// another position of the tree does not open there; without the position in
/// the outer hash it would, so one hash query could then target every leaf.
#[test]
fn salted_row_does_not_open_at_another_position() {
    let mut rng = Rng::new(0x9051_7104);
    for hash in [HashKind::Blake3, HashKind::Sha256] {
        let (log_dim, log_inv_rate, log_batch_size, t, ext_len) = (6, 1, 2, 4, 12);
        let m = LOG_PACKING + log_batch_size + log_dim;
        let params = PcsParams {
            merkle_hash: hash,
            ..lane_params(m, log_inv_rate, log_batch_size, t)
        };
        let q = stack(&mut rng, m, 1 << log_dim, t);
        let ext = rng.f128_vec(t * ext_len);
        let (_, pd, masks) = commit_lane_major_masked(&q, &ext, ext_len, &seed(4), &params);
        let n = params.n_positions();
        let sched = LevelSchedule::decompose(1, params.k_code());
        let salted = LeafLayout::Salted;
        let opens = |tree: &[_], row: &[F128], at: usize| {
            let cap = cap_layer(tree, n, sched.cap_depth()).to_vec();
            let proof = open_level_zero_zk(&pd.codeword, tree, &masks, t, &[at], &sched);
            verify_level_opens_with(
                &cap,
                n,
                &[at],
                &[row.to_vec()],
                t,
                &proof.merkle_proof,
                hash,
                &sched,
                salted,
            )
        };
        for (x, y) in [(5usize, n - 3), (0, 1), (n - 1, n / 2)] {
            let row_x = masks.opened_row(&pd.codeword, t, x);
            assert!(opens(&pd.merkle_tree, &row_x, x), "honest row ({hash})");
            assert!(
                !opens(&pd.merkle_tree, &row_x, y),
                "row {x} at {y} ({hash})"
            );
            // Plant the digest of row `x` (at its own position) as leaf `y`:
            // the row still does not open at `y`.
            let mut forged = pd.merkle_tree.to_vec();
            forged[y] = salted.leaf_hash(&row_x, t, x, hash);
            let forged = merkle_tree_from_prehashed_level(forged, n, hash, 0);
            assert!(
                !opens(&forged, &row_x, y),
                "planted row {x} at {y} ({hash})"
            );
            // The same row hashed for position `y` would open there: the
            // position alone makes the difference.
            let mut moved = pd.merkle_tree.to_vec();
            moved[y] = salted.leaf_hash(&row_x, t, y, hash);
            let moved = merkle_tree_from_prehashed_level(moved, n, hash, 0);
            assert!(opens(&moved, &row_x, y), "control ({hash})");
            assert_ne!(
                salted.leaf_hash(&row_x, t, x, hash),
                salted.leaf_hash(&row_x, t, y, hash)
            );
            assert_eq!(
                salted.leaf_hash(&row_x, t, x, hash),
                pd.merkle_tree[x],
                "the committed leaf is the digest at its own position"
            );
        }
    }
}

/// Runs the calling test alone in a child process and returns `false`, or returns `true` inside
/// that child. Used by tests that need the process-wide scratch pool to themselves: other tests
/// running concurrently take and return pool buffers without wiping them.
fn in_own_process(name: &str) -> bool {
    const ISOLATED: &str = "FLOCK_CORE_ISOLATED_TEST";
    if std::env::var(ISOLATED).as_deref() == Ok(name) {
        return true;
    }
    let out = std::process::Command::new(std::env::current_exe().expect("current_exe"))
        .args([name, "--exact", "--test-threads=1", "--nocapture"])
        .env(ISOLATED, name)
        .output()
        .expect("spawn the test binary");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("test result: ok. 1 passed"),
        "{name} failed in its own process:\n{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    false
}

/// The masked commit marks its data codeword for wiping, the clear commits
/// do not; a recycled masked codeword comes back from the pool zeroed.
#[test]
fn masked_commit_codeword_is_wiped_before_it_is_recycled() {
    if !in_own_process("pcs::commit::zk_tests::masked_commit_codeword_is_wiped_before_it_is_recycled") {
        return;
    }
    let mut rng = Rng::new(0x3195_C0DE);
    let (log_dim, log_batch_size, t, ext_len) = (8, 2, 4, 20);
    let m = LOG_PACKING + log_batch_size + log_dim;
    let params = lane_params(m, 1, log_batch_size, t);
    let q = stack(&mut rng, m, 1 << log_dim, t);
    let ext = rng.f128_vec(t * ext_len);
    let (_, pd_ext) = commit_lane_major_extended(&q, &ext, ext_len, &params);
    assert!(!pd_ext.wipe_codeword);
    drop(pd_ext);
    let (_, pd, masks) = commit_lane_major_masked(&q, &ext, ext_len, &seed(6), &params);
    assert!(pd.wipe_codeword);
    let super::CodewordBuf::Cpu(v) = &pd.codeword;
    let (ptr, cap) = (v.as_ptr(), v.capacity());
    assert!(pd.codeword.iter().any(|w| !w.is_zero()));
    drop((pd, masks));
    // This process runs no other test, so the next take of this size class
    // returns the wiped codeword unless the pool chose another buffer.
    let v = crate::scratch::take_f128(cap);
    if v.as_ptr() == ptr {
        assert!(v.iter().all(|w| w.is_zero()), "a recycled masked codeword");
    }
    crate::scratch::give_f128(v);
}

#[test]
#[should_panic(expected = "zero-knowledge mode's commitment")]
fn masked_commit_requires_the_zk_flag() {
    let params = PcsParams {
        zk: false,
        ..lane_params(12, 1, 2, 4)
    };
    let q = vec![F128::ZERO; 1 << (12 - LOG_PACKING)];
    let _ = commit_lane_major_masked(&q, &[], 0, &seed(0), &params);
}

/// Commit time with and without the mask lanes and salted leaves at the
/// unique-decoding zero-knowledge shapes m = 22 (4 lanes of 2^13 words,
/// R = 358) and m = 26 (64 lanes of 2^13 words, R = 366, 1-KiB data rows),
/// rate 1/2, BLAKE3, interleaved repetitions in one process: the plain
/// lane-major commit (flag on), the extended commit (unsalted leaves, no
/// mask lanes) and the masked commit, the latter also on an all-zero stack.
/// A timing measurement, so it is not part of the default run:
/// `cargo test --release -p flock-core --lib zk_tests::masked_commit_timing -- --ignored --nocapture`.
#[test]
#[ignore = "timing measurement"]
fn masked_commit_timing() {
    let reps: usize = std::env::var("FLOCK_ZK_COMMIT_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(31);
    for (m, log_batch_size, t, ext_len) in [(22, 2, 4, 358), (26, 6, 64, 366)] {
        let d = 1usize << (m - LOG_PACKING - log_batch_size);
        let zk = PcsParams {
            profile: LigeritoProfile::SecureZk,
            ..lane_params(m, 1, log_batch_size, t)
        };
        let mut rng = Rng::new(0x3A5C_71);
        let q_rand = stack(&mut rng, m, d, t);
        let q_zero = vec![F128::ZERO; q_rand.len()];
        let ext = rng.f128_vec(t * ext_len);
        let ext_zero = vec![F128::ZERO; t * ext_len];
        let sd = seed(3);
        type Case<'a> = (&'a str, Box<dyn Fn() + 'a>);
        let cases: Vec<Case<'_>> = vec![
            (
                "plain (flag on)       ",
                Box::new(|| drop(commit_lane_major(&q_rand, &zk))),
            ),
            (
                "extended, unsalted    ",
                Box::new(|| drop(commit_lane_major_extended(&q_rand, &ext, ext_len, &zk))),
            ),
            (
                "masked + salted       ",
                Box::new(|| drop(commit_lane_major_masked(&q_rand, &ext, ext_len, &sd, &zk))),
            ),
            (
                "masked + salted, zero ",
                Box::new(|| {
                    drop(commit_lane_major_masked(
                        &q_zero, &ext_zero, ext_len, &sd, &zk,
                    ))
                }),
            ),
        ];
        for (_, run) in &cases {
            run();
        }
        let mut samples = vec![Vec::with_capacity(reps); cases.len()];
        for _ in 0..reps {
            for (i, (_, run)) in cases.iter().enumerate() {
                let t0 = Instant::now();
                run();
                samples[i].push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        println!(
            "masked commit timing, m = {m}: {t} lanes x 2^{} words, rate 1/2, R = {ext_len}, \
             {reps} reps, {} threads",
            d.trailing_zeros(),
            rayon::current_num_threads()
        );
        let mut medians = Vec::new();
        for ((name, _), s) in cases.iter().zip(samples.iter_mut()) {
            let min = s.iter().cloned().fold(f64::INFINITY, f64::min);
            let med = median_ms(s);
            medians.push(med);
            println!("  {name}: median {med:7.3} ms, min {min:7.3} ms");
        }
        println!(
            "  masked / extended: {:.3}; masked zero / random: {:.3}",
            medians[2] / medians[1],
            medians[3] / medians[2]
        );
    }
}

/// The mask-lane symbols equal the codeword of the extended commit of a
/// two-lane stack holding the seeded coefficients, on both sides of the
/// size at which the mask transform switches from the scalar to the
/// parallel kernel.
#[test]
fn mask_lanes_match_the_extended_commit_of_their_coefficients() {
    let mut rng = Rng::new(0x3A_57);
    for (log_dim, log_inv_rate, ext_len) in [(9, 1, 40), (15, 1, 300), (14, 2, 17)] {
        let (t, log_batch_size) = (3, 2);
        let m = LOG_PACKING + log_batch_size + log_dim;
        let params = lane_params(m, log_inv_rate, log_batch_size, t);
        let d = 1usize << log_dim;
        let q = stack(&mut rng, m, d, t);
        let ext = rng.f128_vec(t * ext_len);
        let sd = seed(log_dim as u8);
        let (_, _, masks) = commit_lane_major_masked(&q, &ext, ext_len, &sd, &params);
        let (g0, e0) = zk_mask_lane(&sd, 0, log_dim, ext_len);
        let (g1, e1) = zk_mask_lane(&sd, 1, log_dim, ext_len);
        let two = lane_params(LOG_PACKING + 1 + log_dim, log_inv_rate, 1, 2);
        let (_, pd2) =
            commit_lane_major_extended(&[g0, g1].concat(), &[e0, e1].concat(), ext_len, &two);
        let n = params.n_positions();
        assert_eq!(two.n_positions(), n);
        for x in 0..n {
            assert_eq!(
                masks.mask_symbols(x),
                [pd2.codeword[2 * x], pd2.codeword[2 * x + 1]],
                "D={log_dim} r={log_inv_rate} x={x}"
            );
        }
    }
}

/// Differential check: pipelined masked commitment (`FLOCK_ZK_COMMIT_PIPE=1`,
/// default) produces bit-identical `cap`, `codeword`, `merkle_tree`, and
/// `LevelZeroMasks` (`opened_row`, `mask_symbols`, `salt`) to the staged path
/// (`FLOCK_ZK_COMMIT_PIPE=0`) across scalar and parallel mask-lane sizes,
/// integer lane counts `t < 2^log_batch_size`, `ext_len = 0` and `ext_len = d`,
/// and multiple inverse rates.
#[test]
fn pipelined_masked_and_inline_clear_commits_match_staged_bit_for_bit() {
    let mut rng = Rng::new(0x919E_C0DE);
    for &(log_dim, log_batch_size, t, log_inv_rate, ext_len) in &[
        (0, 2, 3, 1, 0),
        (8, 2, 4, 1, 256),
        (10, 4, 11, 1, 73),
        (13, 5, 19, 1, 311),
        (15, 2, 3, 1, 290),
        (12, 3, 5, 2, 41),
    ] {
        let m = LOG_PACKING + log_batch_size + log_dim;
        let mut params = lane_params(m, log_inv_rate, log_batch_size, t);
        params.merkle_hash = HashKind::Blake3;
        let d = 1usize << log_dim;
        let q = stack(&mut rng, m, d, t);
        let ext = rng.f128_vec(t * ext_len);
        let sd = seed((log_dim ^ t ^ ext_len) as u8);

        let (c_stg, pd_stg, m_stg) =
            crate::with_zk_commit_pipe(false, || commit_lane_major_masked(&q, &ext, ext_len, &sd, &params));
        let (c_pip, pd_pip, m_pip) =
            crate::with_zk_commit_pipe(true, || commit_lane_major_masked(&q, &ext, ext_len, &sd, &params));

        assert_eq!(c_pip.cap, c_stg.cap, "cap mismatch m={m} t={t}");
        assert_eq!(pd_pip.codeword, pd_stg.codeword, "codeword mismatch m={m} t={t}");
        assert_eq!(
            pd_pip.merkle_tree, pd_stg.merkle_tree,
            "merkle_tree mismatch m={m} t={t}"
        );
        let n = params.n_positions();
        for x in [0, 1, n / 3, n / 2, n - 1] {
            assert_eq!(
                m_pip.opened_row(&pd_pip.codeword, t, x),
                m_stg.opened_row(&pd_stg.codeword, t, x),
                "opened_row mismatch m={m} t={t} x={x}"
            );
        }

        // Also check inline clear and extended BLAKE3 lane-major commits, plus
        // lane-truncated `q[..t * d]` input stacks.
        let q_trunc = &q[..t * d];
        let (ct_m, pdt_m, mt_m) = commit_lane_major_masked(q_trunc, &ext, ext_len, &sd, &params);
        assert_eq!(ct_m.cap, c_pip.cap);
        assert_eq!(pdt_m.codeword, pd_pip.codeword);
        assert_eq!(pdt_m.merkle_tree, pd_pip.merkle_tree);
        assert_eq!(
            mt_m.opened_row(&pdt_m.codeword, t, 0),
            m_pip.opened_row(&pd_pip.codeword, t, 0)
        );
        let mut clear_params = params.clone();
        clear_params.zk = false;
        let (cc_stg, pdc_stg) =
            crate::with_zk_commit_pipe(false, || super::commit_lane_major(&q, &clear_params));
        let (cc_pip, pdc_pip) =
            crate::with_zk_commit_pipe(true, || super::commit_lane_major(q_trunc, &clear_params));
        assert_eq!(cc_pip.cap, cc_stg.cap, "clear cap m={m} t={t}");
        assert_eq!(pdc_pip.codeword, pdc_stg.codeword, "clear cw m={m} t={t}");
        assert_eq!(pdc_pip.merkle_tree, pdc_stg.merkle_tree, "clear tree m={m} t={t}");
    }
    crate::scratch::clear();
}

/// Differential check for streaming BLAKE3 lane-major commitments: verifies
/// [`super::commit_lane_major_streamed`], [`super::commit_lane_major_masked_streamed`],
/// [`super::recompute_lane_major_queried_rows`], and
/// [`super::recompute_masked_queried_rows`] produce bit-identical `cap`,
/// `merkle_tree`, and queried level-0 rows (including unsorted/duplicate
/// queries and dead-lane tails) across `t = 1, 2, 3, 4, 5, 11, 19, 64`.
#[test]
fn streamed_clear_and_masked_commits_and_queried_rows_match_materialized() {
    let mut rng = Rng::new(0x57EA_407B);
    for &(log_dim, log_batch_size, t, log_inv_rate, ext_len) in &[
        (0, 1, 1, 1, 0),
        (3, 2, 2, 1, 5),
        (7, 2, 3, 2, 0),
        (8, 2, 4, 1, 256),
        (9, 3, 5, 1, 33),
        (10, 4, 11, 1, 73),
        (11, 5, 19, 1, 211),
        (8, 6, 64, 1, 19),
    ] {
        let m = LOG_PACKING + log_batch_size + log_dim;
        let mut params = lane_params(m, log_inv_rate, log_batch_size, t);
        params.merkle_hash = HashKind::Blake3;
        let d = 1usize << log_dim;
        let mut q = stack(&mut rng, m, d, t);
        if t >= 3 {
            // Leave the top committed lane zero to exercise the clear dead-lane skip.
            q[(t - 1) * d..t * d].fill(F128::ZERO);
        }
        let q_trunc = &q[..t * d];
        let ext = rng.f128_vec(t * ext_len);
        let sd = seed((log_dim ^ t ^ ext_len) as u8);

        let (c_mat, pd_mat, m_mat) = commit_lane_major_masked(q_trunc, &ext, ext_len, &sd, &params);
        let (c_str, pd_str, m_str) =
            super::commit_lane_major_masked_streamed(q_trunc, &ext, ext_len, &sd, &params);
        assert!(pd_str.codeword.is_empty());
        assert!(m_str.is_streamed());
        assert_eq!(c_str.cap, c_mat.cap, "masked streamed cap m={m} t={t}");
        assert_eq!(
            pd_str.merkle_tree, pd_mat.merkle_tree,
            "masked streamed tree m={m} t={t}"
        );

        let n = params.n_positions();
        let queries = vec![
            n - 1,
            0,
            (n / 3).min(n - 1),
            0,
            (n / 2).min(n - 1),
            (n.saturating_sub(2)),
            n - 1,
        ];
        let rows_str = super::recompute_masked_queried_rows(
            q_trunc,
            &ext,
            ext_len,
            &m_str,
            t,
            log_dim,
            log_inv_rate,
            &queries,
        );
        let rows_mat: Vec<Vec<F128>> = queries
            .iter()
            .map(|&x| m_mat.opened_row(&pd_mat.codeword, t, x))
            .collect();
        assert_eq!(rows_str, rows_mat, "masked queried rows m={m} t={t}");

        let mut clear_params = params.clone();
        clear_params.zk = false;
        let (cc_mat, pdc_mat) = super::commit_lane_major(q_trunc, &clear_params);
        let (cc_str, pdc_str) = super::commit_lane_major_streamed(q_trunc, &clear_params);
        assert!(pdc_str.codeword.is_empty());
        assert_eq!(cc_str.cap, cc_mat.cap, "clear streamed cap m={m} t={t}");
        assert_eq!(
            pdc_str.merkle_tree, pdc_mat.merkle_tree,
            "clear streamed tree m={m} t={t}"
        );
        let clear_rows_str = super::recompute_lane_major_queried_rows(
            q_trunc,
            t,
            log_dim,
            log_inv_rate,
            &queries,
        );
        let clear_rows_mat: Vec<Vec<F128>> = queries
            .iter()
            .map(|&x| pdc_mat.codeword[x * t..(x + 1) * t].to_vec())
            .collect();
        assert_eq!(
            clear_rows_str, clear_rows_mat,
            "clear queried rows m={m} t={t}"
        );

        // Also force fine sub-coset splitting (`k_split >= 2` and `b_len < ext_len`)
        // and multi-layer query pruning (`fused4` + `eval_queried_subblock`).
        for &tiny_cap in &[t * 4, t * 64] {
            let (c_tiny, pd_tiny, m_tiny) = super::commit_lane_major_masked_streamed_with_cap(
                q_trunc, &ext, ext_len, &sd, &params, tiny_cap,
            );
            assert_eq!(c_tiny.cap, c_mat.cap, "tiny_cap={tiny_cap} masked cap m={m} t={t}");
            assert_eq!(
                pd_tiny.merkle_tree, pd_mat.merkle_tree,
                "tiny_cap={tiny_cap} masked tree m={m} t={t}"
            );
            let rows_tiny = super::recompute_masked_queried_rows_with_cap(
                q_trunc,
                &ext,
                ext_len,
                &m_tiny,
                t,
                log_dim,
                log_inv_rate,
                &queries,
                tiny_cap,
            );
            assert_eq!(
                rows_tiny, rows_mat,
                "tiny_cap={tiny_cap} masked rows m={m} t={t}"
            );

            let (cc_tiny, pdc_tiny) = super::commit_lane_major_streamed_with_cap(
                q_trunc,
                &clear_params,
                tiny_cap,
            );
            assert_eq!(cc_tiny.cap, cc_mat.cap, "tiny_cap={tiny_cap} clear cap m={m} t={t}");
            assert_eq!(
                pdc_tiny.merkle_tree, pdc_mat.merkle_tree,
                "tiny_cap={tiny_cap} clear tree m={m} t={t}"
            );
            let clear_rows_tiny = super::recompute_lane_major_queried_rows_with_cap(
                q_trunc,
                t,
                log_dim,
                log_inv_rate,
                &queries,
                tiny_cap,
            );
            assert_eq!(
                clear_rows_tiny, clear_rows_mat,
                "tiny_cap={tiny_cap} clear rows m={m} t={t}"
            );
        }
    }
    crate::scratch::clear();
}
