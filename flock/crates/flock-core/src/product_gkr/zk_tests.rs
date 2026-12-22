//! The product GKR in zero-knowledge mode: padded layer messages, the
//! verifier on affine forms, and the two products per layer through triple
//! slots.

use crate::{
    challenger::{Challenger, FsChallenger, RandomChallenger},
    field::F128,
    product_gkr::{
        BatchedGrinding, DUAL_LAYER_PRODUCT_LABELS, DUAL_ROOT_PRODUCT_LABELS, LAYER_PRODUCT_LABELS,
        LiveMask, ProductGkrBatchedProof, ProductGkrLeavesProof, ProductLeaves, batched_pad_count,
        dual_batched_pad_count, dual_layer_product_count, dual_layer_value_pad,
        layer_product_count, layer_value_pad, leaves_pad_count, prove_batched_dual_zk,
        prove_batched_with_grinding, prove_batched_zk, prove_leaves, prove_leaves_zk,
        verify_batched_dual_with_live_sigma_in_mode, verify_batched_with_sigma_in_mode,
        verify_leaves_in_mode,
    },
    test_rng::Rng,
    zk::{
        Aff, ConstraintCollector, DeferredTriples, PadChain, PadIndex, PadTape, PaddedInbox,
        TRIPLE_WORDS, TripleSlot, derive_triple_words, plan_triples,
    },
};

const GRINDINGS: [BatchedGrinding; 2] = [
    BatchedGrinding::disabled(),
    BatchedGrinding::per_challenge_128(),
];

/// A masked copy-constraint instance `f = g = w`: a live-only permutation of
/// the live cells of `2^c` groups of `2^nu` rows, `w` constant on each cycle.
fn masked_instance(nu: usize, counts: &[usize], seed: u64) -> (Vec<F128>, Vec<usize>, LiveMask) {
    let mut rng = Rng::new(seed);
    let mask = LiveMask {
        nu,
        counts: counts.to_vec(),
    };
    let n = counts.len() << nu;
    let live: Vec<usize> = (0..n).filter(|&x| mask.is_live(x)).collect();
    let perm = rng.permutation(live.len());
    let mut sigma: Vec<usize> = (0..n).collect();
    for (a, &b) in perm.iter().enumerate() {
        sigma[live[a]] = live[b];
    }
    // Constant on each cycle of σ.
    let mut w = vec![F128::ZERO; n];
    let mut seen = vec![false; n];
    for &x in &live {
        if seen[x] {
            continue;
        }
        let v = rng.f128();
        let mut y = x;
        while !seen[y] {
            seen[y] = true;
            w[y] = v;
            y = sigma[y];
        }
    }
    (w, sigma, mask)
}

/// A tape with the transcript's pads on one chain and its triple words on
/// another, for `products` products.
fn tape(pads: usize, products: usize) -> PadTape {
    PadTape::new(
        0,
        &[
            (PadChain::WIRING, pads),
            (PadChain::WIRING_TRIPLES, TRIPLE_WORDS * products),
        ],
    )
    .unwrap()
}

/// The slots the verifier allocates for `mu` layers: per layer `vl0·vl1`,
/// then `vr0·vr1`, the factors being the boundary values' pads.
fn slots(t: &PadTape, mu: usize) -> Vec<TripleSlot> {
    let pad = |c| t.index(PadChain::WIRING, c).unwrap();
    let factors: Vec<(PadIndex, PadIndex, &'static str)> = (0..mu)
        .flat_map(|k| {
            let v = layer_value_pad(k);
            [
                (pad(v), pad(v + 1), LAYER_PRODUCT_LABELS[0]),
                (pad(v + 2), pad(v + 3), LAYER_PRODUCT_LABELS[1]),
            ]
        })
        .collect();
    plan_triples(t.cursor(PadChain::WIRING_TRIPLES).unwrap(), &factors).unwrap()
}

/// Uniform free words with the derived triple words.
fn words(t: &PadTape, mu: usize, seed: u64) -> Vec<F128> {
    let mut w = Rng::new(seed).f128_vec(t.end());
    derive_triple_words(&slots(t, mu), &mut w).unwrap();
    w
}

/// Every padded element of a batched proof, in pad order.
fn batched_elements(p: &mut ProductGkrBatchedProof) -> Vec<&mut F128> {
    let mut v: Vec<&mut F128> = Vec::new();
    for layer in &mut p.layers {
        for (a, b) in &mut layer.rounds {
            v.push(a);
            v.push(b);
        }
        v.extend([
            &mut layer.vl0,
            &mut layer.vl1,
            &mut layer.vr0,
            &mut layer.vr1,
        ]);
    }
    v.push(&mut p.f_eval);
    v.push(&mut p.g_eval);
    v
}

fn leaves_elements(p: &mut ProductGkrLeavesProof) -> Vec<&mut F128> {
    let mut v: Vec<&mut F128> = Vec::new();
    for layer in &mut p.layers {
        for (a, b) in &mut layer.rounds {
            v.push(a);
            v.push(b);
        }
        v.extend([
            &mut layer.vl0,
            &mut layer.vl1,
            &mut layer.vr0,
            &mut layer.vr1,
        ]);
    }
    v
}

struct BatchedRun {
    proof: ProductGkrBatchedProof,
    f_true: F128,
    unmasked: Vec<F128>,
}

fn prove_masked<C: Challenger>(
    w: &[F128],
    sigma: &[usize],
    mask: &LiveMask,
    grinding: BatchedGrinding,
    t: &PadTape,
    words: &[F128],
    ch: &mut C,
) -> BatchedRun {
    let mut stream = t.stream(PadChain::WIRING, words).unwrap();
    let (proof, claim, unmasked) =
        prove_batched_zk(w, w, sigma, mask, grinding, &mut stream, ch).unwrap();
    assert_eq!(stream.cursor().remaining(), 0, "every pad is used");
    BatchedRun {
        proof,
        f_true: claim.f_eval,
        unmasked,
    }
}

/// The padded verifier's outcome: the claimed `f` as an affine form, the
/// constraints, and the slots it allocated.
fn verify_masked<C: Challenger>(
    mu: usize,
    proof: &ProductGkrBatchedProof,
    sigma: &[usize],
    mask: &LiveMask,
    grinding: BatchedGrinding,
    t: &PadTape,
    ch: &mut C,
) -> Result<(Aff, ConstraintCollector, Vec<TripleSlot>), super::ProductGkrError> {
    let mut inbox = PaddedInbox::new(t.cursor(PadChain::WIRING).unwrap());
    let mut col = ConstraintCollector::new();
    let mut prods = DeferredTriples::new(t.cursor(PadChain::WIRING_TRIPLES).unwrap());
    let claim = verify_batched_with_sigma_in_mode(
        mu,
        proof,
        sigma,
        Some(mask),
        grinding,
        ch,
        &mut inbox,
        &mut col,
        &mut prods,
    )?;
    inbox
        .cursor()
        .expect_consumed(batched_pad_count(mu))
        .unwrap();
    Ok((claim.f_eval, col, prods.into_slots()))
}

const NU: usize = 3;
const COUNTS: [usize; 4] = [8, 5, 0, 3];
const MU: usize = 5;

/// With all-zero pads the padded prover sends the clear proof byte for byte,
/// and its record holds exactly the clear messages.
#[test]
fn zero_pads_give_the_clear_proof() {
    for grinding in GRINDINGS {
        let (w, sigma, mask) = masked_instance(NU, &COUNTS, 0x2C_0001);
        let t = tape(batched_pad_count(MU), layer_product_count(MU));
        let zeros = vec![F128::ZERO; t.end()];
        let run = prove_masked(
            &w,
            &sigma,
            &mask,
            grinding,
            &t,
            &zeros,
            &mut FsChallenger::new(b"gkr-zk"),
        );
        let (clear, claim) = prove_batched_with_grinding(
            &w,
            &w,
            &sigma,
            Some(&mask),
            grinding,
            &mut FsChallenger::new(b"gkr-zk"),
        );
        assert_eq!(run.proof, clear);
        assert_eq!(run.f_true, claim.f_eval);
        let mut c = clear.clone();
        let msgs: Vec<F128> = batched_elements(&mut c).into_iter().map(|x| *x).collect();
        assert_eq!(run.unmasked, msgs);
    }
}

/// Honest round trip under Fiat–Shamir and under fixed coins: the replay
/// consumes exactly the prescribed pads, allocates two triples per layer
/// with the factors `layer_value_pad` predicts, records one gate test per
/// layer and the two input tests, all satisfied by the committed words; the
/// claimed `f` evaluates to the true one. A one-bit change of any padded
/// element under fixed coins violates a recorded constraint.
#[test]
fn padded_round_trip_and_every_element_bound() {
    for grinding in GRINDINGS {
        let (w, sigma, mask) = masked_instance(NU, &COUNTS, 0x2C_0002);
        let t = tape(batched_pad_count(MU), layer_product_count(MU));
        let words = words(&t, MU, 0x2C_0003);
        let at = |i: PadIndex| words[i.0];
        let run = prove_masked(
            &w,
            &sigma,
            &mask,
            grinding,
            &t,
            &words,
            &mut FsChallenger::new(b"gkr-zk"),
        );
        let (f, col, got) = verify_masked(
            MU,
            &run.proof,
            &sigma,
            &mask,
            grinding,
            &t,
            &mut FsChallenger::new(b"gkr-zk"),
        )
        .expect("an honest padded proof replays");
        assert_eq!(got, slots(&t, MU));
        assert_eq!(f.eval(at), run.f_true);
        assert_eq!(col.len(), MU + 2);
        assert_eq!(col.first_violation(at), None);
        // The clear verifier does not accept the padded proof.
        assert!(
            super::verify_batched_with_sigma_and_grinding(
                MU,
                &run.proof,
                &sigma,
                Some(&mask),
                grinding,
                &mut FsChallenger::new(b"gkr-zk")
            )
            .is_err()
        );

        let coins = || RandomChallenger::new(0x2C_0004);
        let run = prove_masked(&w, &sigma, &mask, grinding, &t, &words, &mut coins());
        let n = batched_elements(&mut run.proof.clone()).len();
        assert_eq!(n, batched_pad_count(MU));
        for k in 0..n {
            let mut p = run.proof.clone();
            *batched_elements(&mut p)[k] += F128::new(1 << (k % 64), 0);
            let caught = match verify_masked(MU, &p, &sigma, &mask, grinding, &t, &mut coins()) {
                Err(_) => true,
                Ok((_, col, _)) => col.first_violation(at).is_some(),
            };
            assert!(caught, "padded element {k} of {n}");
        }
    }
}

/// Pad independence: one witness, the same coins, two tapes. The unpadded
/// messages agree; every padded element differs; the roots agree.
#[test]
fn messages_do_not_depend_on_the_pads() {
    let (w, sigma, mask) = masked_instance(NU, &COUNTS, 0x2C_0005);
    let t = tape(batched_pad_count(MU), layer_product_count(MU));
    let coins = || RandomChallenger::new(0x2C_0006);
    let g = BatchedGrinding::per_challenge_128();
    let a = prove_masked(&w, &sigma, &mask, g, &t, &words(&t, MU, 1), &mut coins());
    let b = prove_masked(&w, &sigma, &mask, g, &t, &words(&t, MU, 2), &mut coins());
    assert_eq!(a.unmasked, b.unmasked);
    assert_eq!(
        (a.proof.top_lhs, a.proof.top_rhs),
        (b.proof.top_lhs, b.proof.top_rhs)
    );
    let (mut pa, mut pb) = (a.proof.clone(), b.proof.clone());
    let (ea, eb) = (batched_elements(&mut pa), batched_elements(&mut pb));
    assert!(ea.iter().zip(&eb).all(|(x, y)| **x != **y));
}

/// Leaves: zero pads give the clear proof; an honest padded proof replays
/// with satisfied constraints and two slots per layer; the replayed leaf
/// claims evaluate to the prover's; a one-bit change of any element under
/// fixed coins violates a constraint; an unbalanced pair still fails at the
/// (clear) roots.
#[test]
fn leaves_round_trip_zero_pads_and_binding() {
    let (rows, lens) = (8usize, vec![8usize, 5, 0, 7]);
    let mu = 5;
    let mut rng = Rng::new(0x2C_0007);
    let buf: Vec<F128> = (0..rows * lens.len()).map(|_| rng.f128()).collect();
    let mut rhs_buf = buf.clone();
    rhs_buf.swap(1, 9);
    rhs_buf.swap(3, 24);
    let side = |b: &Vec<F128>| ProductLeaves {
        buf: b.clone(),
        lens: lens.clone(),
        rows,
    };
    let t = tape(leaves_pad_count(mu), layer_product_count(mu));
    let g = BatchedGrinding::per_challenge_128();
    let coins = || RandomChallenger::new(0x2C_0008);
    let prove = |words: &[F128], lhs: &Vec<F128>, rhs: &Vec<F128>| {
        let mut stream = t.stream(PadChain::WIRING, words).unwrap();
        prove_leaves_zk(side(lhs), side(rhs), g, &mut stream, &mut coins()).unwrap()
    };

    let zeros = vec![F128::ZERO; t.end()];
    let (zp, _, _) = prove(&zeros, &buf, &rhs_buf);
    let (clear, _) = prove_leaves(side(&buf), side(&rhs_buf), g, &mut coins());
    assert_eq!(zp, clear);

    let words = words(&t, mu, 0x2C_0009);
    let at = |i: PadIndex| words[i.0];
    let (proof, claim, unmasked) = prove(&words, &buf, &rhs_buf);
    assert_eq!(unmasked.len(), leaves_pad_count(mu));
    let replay = |p: &ProductGkrLeavesProof| {
        let mut inbox = PaddedInbox::new(t.cursor(PadChain::WIRING).unwrap());
        let mut col = ConstraintCollector::new();
        let mut prods = DeferredTriples::new(t.cursor(PadChain::WIRING_TRIPLES).unwrap());
        verify_leaves_in_mode(mu, p, g, &mut coins(), &mut inbox, &mut col, &mut prods)
            .map(|c| (c, col, prods.into_slots()))
    };
    let (c, col, got) = replay(&proof).expect("an honest padded proof replays");
    assert_eq!(got, slots(&t, mu));
    assert_eq!((c.lhs.eval(at), c.rhs.eval(at)), (claim.lhs, claim.rhs));
    assert_eq!(col.len(), mu);
    assert_eq!(col.first_violation(at), None);
    for k in 0..leaves_pad_count(mu) {
        let mut p = proof.clone();
        *leaves_elements(&mut p)[k] += F128::new(0, 1 << (k % 64));
        let caught = match replay(&p) {
            Err(_) => true,
            Ok((_, col, _)) => col.first_violation(at).is_some(),
        };
        assert!(caught, "padded element {k}");
    }

    // Different multisets: the roots differ in the clear.
    let mut other = rhs_buf.clone();
    other[0] += F128::ONE;
    let (bad, _, _) = prove(&words, &buf, &other);
    assert_eq!(
        replay(&bad).err(),
        Some(super::ProductGkrError::ProductMismatch)
    );
}

#[test]
fn dual_batched_round_trip_and_binding() {
    let (w, sigma, mask) = masked_instance(NU, &COUNTS, 0x2C_0010);
    let live_sigma: Vec<Vec<usize>> = mask
        .counts
        .iter()
        .enumerate()
        .map(|(iota, &cnt)| {
            let base = iota << mask.nu;
            sigma[base..base + cnt].to_vec()
        })
        .collect();
    let t = tape(dual_batched_pad_count(MU), dual_layer_product_count(MU));
    let pad = |c| t.index(PadChain::WIRING, c).unwrap();
    let mut factors: Vec<(PadIndex, PadIndex, &'static str)> = vec![
        (pad(0), pad(2), DUAL_ROOT_PRODUCT_LABELS[0]),
        (pad(1), pad(3), DUAL_ROOT_PRODUCT_LABELS[1]),
    ];
    factors.extend((0..MU).flat_map(|k| {
        let v = dual_layer_value_pad(k);
        [
            (pad(v), pad(v + 1), DUAL_LAYER_PRODUCT_LABELS[0]),
            (pad(v + 2), pad(v + 3), DUAL_LAYER_PRODUCT_LABELS[1]),
            (pad(v + 4), pad(v + 5), DUAL_LAYER_PRODUCT_LABELS[2]),
            (pad(v + 6), pad(v + 7), DUAL_LAYER_PRODUCT_LABELS[3]),
        ]
    }));
    let dual_slots = plan_triples(t.cursor(PadChain::WIRING_TRIPLES).unwrap(), &factors).unwrap();
    let mut words = Rng::new(0x2C_0011).f128_vec(t.end());
    derive_triple_words(&dual_slots, &mut words).unwrap();
    let at = |i: PadIndex| words[i.0];

    let g = BatchedGrinding::secure_zk();
    assert_eq!(g.fingerprint_bits, 0);
    let mut stream = t.stream(PadChain::WIRING, &words).unwrap();
    let (proof, claim, unmasked) = prove_batched_dual_zk(
        &w,
        &live_sigma,
        &mask,
        g,
        &mut stream,
        &mut FsChallenger::new(b"gkr-dual"),
    )
    .unwrap();
    assert_eq!(stream.cursor().remaining(), 0);
    assert_eq!(unmasked.len(), dual_batched_pad_count(MU));

    let mut inbox = PaddedInbox::new(t.cursor(PadChain::WIRING).unwrap());
    let mut col = ConstraintCollector::new();
    let mut prods = DeferredTriples::new(t.cursor(PadChain::WIRING_TRIPLES).unwrap());
    let replayed = verify_batched_dual_with_live_sigma_in_mode(
        MU,
        &proof,
        &live_sigma,
        &mask,
        g,
        &mut FsChallenger::new(b"gkr-dual"),
        &mut inbox,
        &mut col,
        &mut prods,
    )
    .expect("dual padded proof replays");
    assert_eq!(prods.into_slots(), dual_slots);
    assert_eq!(replayed.f_eval.eval(at), claim.f_eval);
    assert_eq!(replayed.g_eval.eval(at), claim.g_eval);
    assert_eq!(col.len(), MU + 6);
    assert_eq!(col.first_violation(at), None);
}

#[test]
fn resamples_rho_and_close_equal_to_one_in_clear_and_dual_zk() {
    use crate::challenger::Challenger;

    struct InjectOnes<C> {
        inner: C,
        scalar_draws: usize,
        pow_draws: usize,
        scalar_ones: Vec<usize>,
        pow_ones: Vec<usize>,
    }

    impl<C: Challenger> Challenger for InjectOnes<C> {
        fn observe_label(&mut self, label: &[u8]) {
            self.inner.observe_label(label);
        }
        fn observe_f128(&mut self, value: F128) {
            self.inner.observe_f128(value);
        }
        fn observe_bytes(&mut self, bytes: &[u8]) {
            self.inner.observe_bytes(bytes);
        }
        fn sample_f128(&mut self) -> F128 {
            let idx = self.scalar_draws;
            self.scalar_draws += 1;
            let real = self.inner.sample_f128();
            if self.scalar_ones.contains(&idx) {
                F128::ONE
            } else {
                real
            }
        }
        fn grind_pow_and_sample_f128(&mut self, bits: u32) -> (u64, F128) {
            let idx = self.pow_draws;
            self.pow_draws += 1;
            let (nonce, real) = self.inner.grind_pow_and_sample_f128(bits);
            let val = if self.pow_ones.contains(&idx) {
                F128::ONE
            } else {
                real
            };
            (nonce, val)
        }
        fn verify_pow_and_sample_f128(&mut self, nonce: u64, bits: u32) -> Option<F128> {
            let idx = self.pow_draws;
            self.pow_draws += 1;
            let real = self.inner.verify_pow_and_sample_f128(nonce, bits)?;
            Some(if self.pow_ones.contains(&idx) {
                F128::ONE
            } else {
                real
            })
        }
        fn grind_pow_and_sample_f128_vec(&mut self, bits: u32, n: usize) -> (u64, Vec<F128>) {
            self.inner.grind_pow_and_sample_f128_vec(bits, n)
        }
        fn verify_pow_and_sample_f128_vec(
            &mut self,
            nonce: u64,
            bits: u32,
            n: usize,
        ) -> Option<Vec<F128>> {
            self.inner.verify_pow_and_sample_f128_vec(nonce, bits, n)
        }
        fn fork_from_seed(&self, seed: [F128; 2], domain: &'static [u8]) -> Self {
            Self {
                inner: self.inner.fork_from_seed(seed, domain),
                scalar_draws: 0,
                pow_draws: 0,
                scalar_ones: Vec::new(),
                pow_ones: Vec::new(),
            }
        }
    }

    let (w, sigma, mask) = masked_instance(NU, &COUNTS, 0x2C_0020);
    let live_sigma: Vec<Vec<usize>> = mask
        .counts
        .iter()
        .enumerate()
        .map(|(iota, &cnt)| {
            let base = iota << mask.nu;
            sigma[base..base + cnt].to_vec()
        })
        .collect();

    // Clear (grouped + dense parity) with disabled grinding: alpha(0), beta(1),
    // k=0 lambda(2), c_0(3 -> inject 1, resample 4), k=1 lambda(5), rho_0(6 -> inject 1, resample 7), c_1(8 -> inject 1).
    let mk_clear = || InjectOnes {
        inner: FsChallenger::new(b"gkr-r-eq-one-clear"),
        scalar_draws: 0,
        pow_draws: 0,
        scalar_ones: vec![3, 6, 8],
        pow_ones: vec![],
    };
    let (proof_grp, claim_grp) =
        super::prove_batched(&w, &w, &sigma, Some(&mask), &mut mk_clear());
    let (proof_dense, claim_dense) =
        super::prove_batched_dense_masked_for_tests(&w, &w, &sigma, Some(&mask), &mut mk_clear());
    assert_eq!(proof_grp, proof_dense);
    assert_eq!(claim_grp.rho, claim_dense.rho);
    assert!(claim_grp.rho.iter().all(|&x| x != F128::ONE));
    let verified = super::verify_batched_with_sigma(
        MU,
        &proof_grp,
        &sigma,
        Some(&mask),
        &mut mk_clear(),
    )
    .expect("clear verify with rho/c_k = 1 resample");
    assert_eq!(verified.rho, claim_grp.rho);

    // Dual ZK with PoW grinding: `lam` uses `grind_pow_and_sample_f128_vec`, so
    // `pow_draws` hits every `rho` and `c_k` directly, and `scalar_ones` also
    // injects a second consecutive `1` on the first resample!
    let mk_zk = || InjectOnes {
        inner: FsChallenger::new(b"gkr-r-eq-one-zk"),
        scalar_draws: 0,
        pow_draws: 0,
        scalar_ones: vec![4], // 0..4 are fp[0..4]; draw 4 is the first resample!
        pow_ones: vec![0, 1, 2, 4],
    };
    let t = tape(dual_batched_pad_count(MU), dual_layer_product_count(MU));
    let pad = |c| t.index(PadChain::WIRING, c).unwrap();
    let mut factors: Vec<(PadIndex, PadIndex, &'static str)> = vec![
        (pad(0), pad(2), DUAL_ROOT_PRODUCT_LABELS[0]),
        (pad(1), pad(3), DUAL_ROOT_PRODUCT_LABELS[1]),
    ];
    factors.extend((0..MU).flat_map(|k| {
        let v = dual_layer_value_pad(k);
        [
            (pad(v), pad(v + 1), DUAL_LAYER_PRODUCT_LABELS[0]),
            (pad(v + 2), pad(v + 3), DUAL_LAYER_PRODUCT_LABELS[1]),
            (pad(v + 4), pad(v + 5), DUAL_LAYER_PRODUCT_LABELS[2]),
            (pad(v + 6), pad(v + 7), DUAL_LAYER_PRODUCT_LABELS[3]),
        ]
    }));
    let dual_slots = plan_triples(t.cursor(PadChain::WIRING_TRIPLES).unwrap(), &factors).unwrap();
    let mut words = Rng::new(0x2C_0021).f128_vec(t.end());
    derive_triple_words(&dual_slots, &mut words).unwrap();
    let at = |i: PadIndex| words[i.0];
    let g = BatchedGrinding::secure_zk();
    let mut stream = t.stream(PadChain::WIRING, &words).unwrap();
    let (proof, claim, _) =
        prove_batched_dual_zk(&w, &live_sigma, &mask, g, &mut stream, &mut mk_zk()).unwrap();
    assert!(claim.rho.iter().all(|&x| x != F128::ONE));

    let mut inbox = PaddedInbox::new(t.cursor(PadChain::WIRING).unwrap());
    let mut col = ConstraintCollector::new();
    let mut prods = DeferredTriples::new(t.cursor(PadChain::WIRING_TRIPLES).unwrap());
    let replayed = verify_batched_dual_with_live_sigma_in_mode(
        MU,
        &proof,
        &live_sigma,
        &mask,
        g,
        &mut mk_zk(),
        &mut inbox,
        &mut col,
        &mut prods,
    )
    .expect("dual zk verify with rho/c_k = 1 resample");
    assert_eq!(replayed.rho, claim.rho);
    assert_eq!(col.first_violation(at), None);
}

#[test]
fn dual_gkr_fused_virtual_leaves_matches_unfused_and_rejects_corrupted() {
    let shapes: &[(usize, &[usize])] = &[
        (0, &[0, 1]),
        (0, &[1, 1]),
        (1, &[2]),
        (1, &[1, 0]),
        (1, &[2, 1]),
        (2, &[3]),
        (2, &[0, 4, 1, 3]),
        (3, &[0, 0, 0, 0]),
        (3, &[8, 5, 0, 3]),
        (3, &[1, 8, 7, 0, 4, 8, 2, 6]),
        (6, &[0, 1, 31, 32, 33, 63, 64, 19]),
        (8, &[256]),
        (8, &[0, 256, 96, 1]),
    ];

    for (case_idx, &(nu, counts)) in shapes.iter().enumerate() {
        let n = counts.len() << nu;
        let mu = n.trailing_zeros() as usize;
        let seed_base = 0xD0A1_0000 ^ (case_idx as u64).wrapping_mul(0x9E37_79B9);
        let (mut w, sigma, mask) = masked_instance(nu, counts, seed_base);
        // Include an all-ones constant cycle when at least one cell is live to
        // exercise carryless reduction edge cases.
        if case_idx % 2 == 1
            && let Some(first_live) = (0..n).find(|&x| mask.is_live(x))
        {
            let mut y = first_live;
            loop {
                w[y] = F128::new(!0, !0);
                y = sigma[y];
                if y == first_live {
                    break;
                }
            }
        }
        let live_sigma: Vec<Vec<usize>> = mask
            .counts
            .iter()
            .enumerate()
            .map(|(iota, &cnt)| {
                let base = iota << mask.nu;
                sigma[base..base + cnt].to_vec()
            })
            .collect();

        let t = tape(dual_batched_pad_count(mu), dual_layer_product_count(mu));
        let pad = |c| t.index(PadChain::WIRING, c).unwrap();
        let mut factors: Vec<(PadIndex, PadIndex, &'static str)> = vec![
            (pad(0), pad(2), DUAL_ROOT_PRODUCT_LABELS[0]),
            (pad(1), pad(3), DUAL_ROOT_PRODUCT_LABELS[1]),
        ];
        factors.extend((0..mu).flat_map(|k| {
            let v = dual_layer_value_pad(k);
            [
                (pad(v), pad(v + 1), DUAL_LAYER_PRODUCT_LABELS[0]),
                (pad(v + 2), pad(v + 3), DUAL_LAYER_PRODUCT_LABELS[1]),
                (pad(v + 4), pad(v + 5), DUAL_LAYER_PRODUCT_LABELS[2]),
                (pad(v + 6), pad(v + 7), DUAL_LAYER_PRODUCT_LABELS[3]),
            ]
        }));
        let dual_slots =
            plan_triples(t.cursor(PadChain::WIRING_TRIPLES).unwrap(), &factors).unwrap();
        let mut words = Rng::new(seed_base ^ 0x55AA).f128_vec(t.end());
        derive_triple_words(&dual_slots, &mut words).unwrap();
        let at = |i: PadIndex| words[i.0];

        for g in [BatchedGrinding::disabled(), BatchedGrinding::secure_zk()] {
            if g.round_bits != 0 && n > 512 {
                // Keep PoW grinding iterations fast while still testing both grinding
                // schedules on all shapes up to 512 cells and unground on wider shapes.
                continue;
            }
            let run_one = |fused: bool, low_mem: u8| {
                crate::scratch::clear();
                crate::with_low_memory_level(low_mem, || {
                    crate::with_gkr_fuse(fused, || {
                        let mut stream = t.stream(PadChain::WIRING, &words).unwrap();
                        let mut ch = FsChallenger::new(b"dual-gkr-diff");
                        prove_batched_dual_zk(&w, &live_sigma, &mask, g, &mut stream, &mut ch)
                            .unwrap()
                    })
                })
            };

            let (p_ref, c_ref, u_ref) = run_one(false, 0);
            let (p_fused, c_fused, u_fused) = run_one(true, 0);
            assert_eq!(p_fused, p_ref, "proof mismatch case {case_idx} nu={nu} counts={counts:?}");
            assert_eq!(c_fused, c_ref, "claim mismatch case {case_idx} nu={nu} counts={counts:?}");
            assert_eq!(u_fused, u_ref, "unmasked mismatch case {case_idx}");

            if n <= 64 {
                let (p_lm, c_lm, u_lm) = run_one(true, 1);
                assert_eq!((p_lm, c_lm, u_lm), (p_ref.clone(), c_ref.clone(), u_ref));
            }

            let mut inbox = PaddedInbox::new(t.cursor(PadChain::WIRING).unwrap());
            let mut col = ConstraintCollector::new();
            let mut prods = DeferredTriples::new(t.cursor(PadChain::WIRING_TRIPLES).unwrap());
            let replayed = verify_batched_dual_with_live_sigma_in_mode(
                mu,
                &p_fused,
                &live_sigma,
                &mask,
                g,
                &mut FsChallenger::new(b"dual-gkr-diff"),
                &mut inbox,
                &mut col,
                &mut prods,
            )
            .expect("fused dual proof verifies");
            assert_eq!(replayed.f_eval.eval(at), c_fused.f_eval);
            assert_eq!(replayed.g_eval.eval(at), c_fused.g_eval);
            assert_eq!(col.first_violation(at), None);

            // Negative check: corrupting a live witness word on a non-singleton cycle
            // unbalances the grand product and must be rejected.
            if g.round_bits == 0
                && let Some(x_bad) = (0..n).find(|&x| mask.is_live(x) && sigma[x] != x)
            {
                let mut bad_w = w.clone();
                bad_w[x_bad] += F128::ONE;
                let (bad_proof, _, _) = crate::with_gkr_fuse(true, || {
                    let mut stream = t.stream(PadChain::WIRING, &words).unwrap();
                    let mut ch = FsChallenger::new(b"dual-gkr-bad");
                    prove_batched_dual_zk(&bad_w, &live_sigma, &mask, g, &mut stream, &mut ch)
                        .unwrap()
                });
                let mut inbox = PaddedInbox::new(t.cursor(PadChain::WIRING).unwrap());
                let mut col = ConstraintCollector::new();
                let mut prods =
                    DeferredTriples::new(t.cursor(PadChain::WIRING_TRIPLES).unwrap());
                let err = verify_batched_dual_with_live_sigma_in_mode(
                    mu,
                    &bad_proof,
                    &live_sigma,
                    &mask,
                    g,
                    &mut FsChallenger::new(b"dual-gkr-bad"),
                    &mut inbox,
                    &mut col,
                    &mut prods,
                )
                .expect_err("corrupted cycle witness must fail verification");
                assert_eq!(err, super::ProductGkrError::ProductMismatch);
            }
        }
    }
    crate::scratch::clear();
}

/// Differential test for [`super::prove_virtual_leaves_dual_outbox`] against
/// materialized [`super::prove_leaves_dual_outbox`] across asymmetric
/// `lens_l != lens_r` grouped shapes (`mu = 1..9`, single-group and multi-group,
/// empty/odd/full prefixes), with the first product layer stored or kept
/// virtual and the round-0 fold of streamed layers stored or streamed.
#[test]
fn virtual_dual_leaf_provider_matches_materialized_asymmetric_groups() {
    use crate::product_gkr::{
        DualLeafProvider, Outbox, dual_leaves_pad_count, prove_leaves_dual_outbox,
        prove_virtual_leaves_dual_outbox_opts, verify_leaves_dual_in_mode,
    };

    struct TestProvider {
        rows: usize,
        lens_l: Vec<usize>,
        lens_r: Vec<usize>,
        l0: Vec<F128>,
        l1: Vec<F128>,
        r0: Vec<F128>,
        r1: Vec<F128>,
    }

    impl DualLeafProvider for TestProvider {
        fn rows(&self) -> usize {
            self.rows
        }
        fn lens_l(&self) -> &[usize] {
            &self.lens_l
        }
        fn lens_r(&self) -> &[usize] {
            &self.lens_r
        }
        fn fill_lhs_tile(
            &self,
            group: usize,
            row_start: usize,
            out0: &mut [F128],
            out1: &mut [F128],
        ) {
            let base = group * self.rows + row_start;
            out0.copy_from_slice(&self.l0[base..base + out0.len()]);
            out1.copy_from_slice(&self.l1[base..base + out1.len()]);
        }
        fn fill_rhs_tile(
            &self,
            group: usize,
            row_start: usize,
            out0: &mut [F128],
            out1: &mut [F128],
        ) {
            let base = group * self.rows + row_start;
            out0.copy_from_slice(&self.r0[base..base + out0.len()]);
            out1.copy_from_slice(&self.r1[base..base + out1.len()]);
        }
    }

    let cases: &[(usize, &[usize], &[usize])] = &[
        (1, &[1, 0], &[0, 1]),
        (2, &[2], &[1]),
        (2, &[2, 0], &[1, 2]),
        (4, &[3], &[2]),
        (8, &[7, 0, 5, 1], &[0, 6, 2, 5]),
        (64, &[64, 0, 31, 17], &[19, 63, 0, 64]),
        (256, &[255, 19], &[13, 256]),
        (4, &[4, 1, 0, 3, 2, 4, 0, 4], &[0, 4, 3, 1, 4, 2, 4, 0]),
        (16, &[16, 0, 3, 9, 0, 16, 5, 1], &[2, 16, 0, 7, 11, 0, 16, 4]),
        (32, &[0, 0, 0, 0], &[32, 1, 0, 2]),
        (8, &[8, 3, 5, 0, 1, 8, 7, 2], &[6, 0, 8, 8, 2, 5, 0, 3]),
        (1024, &[1023, 17], &[500, 1024]),
    ];

    for (idx, &(rows, lens_l, lens_r)) in cases.iter().enumerate() {
        let ng = lens_l.len();
        let n = ng * rows;
        let mu = n.trailing_zeros() as usize;
        let mut rng = Rng::new(0xA571_0000 ^ idx as u64);

        let total_l: usize = lens_l.iter().sum();
        let total_r: usize = lens_r.iter().sum();
        let common = total_l.min(total_r);
        let mut vals0: Vec<F128> = (0..common)
            .map(|_| F128::new(rng.next_u64() | 1, rng.next_u64()))
            .collect();
        let mut vals1: Vec<F128> = (0..common)
            .map(|_| F128::new(rng.next_u64() | 1, rng.next_u64()))
            .collect();

        let mut l0 = vec![F128::ONE; n];
        let mut l1 = vec![F128::ONE; n];
        let mut r0 = vec![F128::ONE; n];
        let mut r1 = vec![F128::ONE; n];

        let mut cur_l = 0;
        for (g, &len) in lens_l.iter().enumerate() {
            for j in 0..len {
                if cur_l < common {
                    l0[g * rows + j] = vals0[cur_l];
                    l1[g * rows + j] = vals1[cur_l];
                    cur_l += 1;
                }
            }
        }
        let perm = rng.permutation(common);
        vals0 = perm.iter().map(|&p| vals0[p]).collect();
        vals1 = perm.iter().map(|&p| vals1[p]).collect();
        let mut cur_r = 0;
        for (g, &len) in lens_r.iter().enumerate() {
            for j in 0..len {
                if cur_r < common {
                    r0[g * rows + j] = vals0[cur_r];
                    r1[g * rows + j] = vals1[cur_r];
                    cur_r += 1;
                }
            }
        }

        let t = tape(dual_leaves_pad_count(mu), dual_layer_product_count(mu));
        let pad = |c| t.index(PadChain::WIRING, c).unwrap();
        let mut factors: Vec<(PadIndex, PadIndex, &'static str)> = vec![
            (pad(0), pad(2), DUAL_ROOT_PRODUCT_LABELS[0]),
            (pad(1), pad(3), DUAL_ROOT_PRODUCT_LABELS[1]),
        ];
        factors.extend((0..mu).flat_map(|k| {
            let v = dual_layer_value_pad(k);
            [
                (pad(v), pad(v + 1), DUAL_LAYER_PRODUCT_LABELS[0]),
                (pad(v + 2), pad(v + 3), DUAL_LAYER_PRODUCT_LABELS[1]),
                (pad(v + 4), pad(v + 5), DUAL_LAYER_PRODUCT_LABELS[2]),
                (pad(v + 6), pad(v + 7), DUAL_LAYER_PRODUCT_LABELS[3]),
            ]
        }));
        let dual_slots =
            plan_triples(t.cursor(PadChain::WIRING_TRIPLES).unwrap(), &factors).unwrap();
        let mut words = Rng::new(0xA572_0000 ^ idx as u64).f128_vec(t.end());
        derive_triple_words(&dual_slots, &mut words).unwrap();
        let at = |i: PadIndex| words[i.0];

        let provider = TestProvider {
            rows,
            lens_l: lens_l.to_vec(),
            lens_r: lens_r.to_vec(),
            l0: l0.clone(),
            l1: l1.clone(),
            r0: r0.clone(),
            r1: r1.clone(),
        };

        let (p_mat, c_mat, u_mat) = crate::with_bus_fuse(false, || {
            let mut s = t.stream(PadChain::WIRING, &words).unwrap();
            let mut out = Outbox::padded(&mut s);
            let mut ch = FsChallenger::new(b"provider-diff");
            let (p, c) = prove_leaves_dual_outbox(
                ProductLeaves { buf: l0, lens: lens_l.to_vec(), rows },
                ProductLeaves { buf: r0, lens: lens_r.to_vec(), rows },
                ProductLeaves { buf: l1, lens: lens_l.to_vec(), rows },
                ProductLeaves { buf: r1, lens: lens_r.to_vec(), rows },
                BatchedGrinding::disabled(),
                &mut out,
                &mut ch,
            )
            .unwrap();
            (p, c, out.into_unmasked())
        });

        let prove_vir = |virtual_layer1: bool, vround1: bool| {
            crate::with_bus_vround1(vround1, || {
                let mut s = t.stream(PadChain::WIRING, &words).unwrap();
                let mut out = Outbox::padded(&mut s);
                let mut ch = FsChallenger::new(b"provider-diff");
                let (p, c) = prove_virtual_leaves_dual_outbox_opts(
                    &provider,
                    virtual_layer1,
                    BatchedGrinding::disabled(),
                    &mut out,
                    &mut ch,
                )
                .unwrap();
                (p, c, out.into_unmasked())
            })
        };
        let (p_vir, c_vir, u_vir) = prove_vir(false, false);
        assert_eq!(p_vir, p_mat, "case {idx} proof");
        assert_eq!(c_vir, c_mat, "case {idx} claim");
        assert_eq!(u_vir, u_mat, "case {idx} unmasked");
        for (vl1, vr1) in [(true, false), (false, true), (true, true)] {
            let (p_o, c_o, u_o) = prove_vir(vl1, vr1);
            assert_eq!(p_o, p_mat, "case {idx} proof, virtual layer 1 {vl1}, round 1 {vr1}");
            assert_eq!(c_o, c_mat, "case {idx} claim, virtual layer 1 {vl1}, round 1 {vr1}");
            assert_eq!(u_o, u_mat, "case {idx} unmasked, virtual layer 1 {vl1}, round 1 {vr1}");
        }

        let mut inbox = PaddedInbox::new(t.cursor(PadChain::WIRING).unwrap());
        let mut col = ConstraintCollector::new();
        let mut prods = DeferredTriples::new(t.cursor(PadChain::WIRING_TRIPLES).unwrap());
        let verified = verify_leaves_dual_in_mode(
            mu,
            &p_vir,
            BatchedGrinding::disabled(),
            &mut FsChallenger::new(b"provider-diff"),
            &mut inbox,
            &mut col,
            &mut prods,
        )
        .unwrap();
        assert_eq!(verified.lhs.eval(at), c_vir.lhs);
        assert_eq!(verified.rhs.eval(at), c_vir.rhs);
        assert_eq!(verified.lhs2.eval(at), c_vir.lhs2);
        assert_eq!(verified.rhs2.eval(at), c_vir.rhs2);
        assert_eq!(col.first_violation(at), None);
    }
    crate::scratch::clear();
}
