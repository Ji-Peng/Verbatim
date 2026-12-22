//! Tests of the zerocheck in zero-knowledge mode (padded messages, affine
//! verification) and of the byte identity of the clear mode.

use crate::{
    challenger::{Challenger, FsChallenger, RandomChallenger},
    field::F128,
    test_rng::Rng,
    transcript_record::RecordingChallenger,
    zerocheck::{
        PaddingRun, PaddingSpec, ZerocheckClaim, ZerocheckError, ZerocheckGrinding, ZerocheckProof,
        ZerocheckZkOutput, prove_packed_padded_capture_s_hat_v_c_with_grinding,
        prove_packed_padded_capture_s_hat_v_c_zk, univariate_skip::pack_bits, verify_with_grinding,
        verify_with_grinding_generic, zk_pad_count,
    },
    zk::{
        Aff, ConstraintCollector, DeferredTriples, PadChain, PadTape, PaddedInbox, TRIPLE_WORDS,
        TripleCheckOutcome, TripleCheckProof, TripleSlot, ZkError, derive_triple_words,
        plan_triples, prove_triple_check, verify_triple_check,
    },
};

/// An honest witness `c = a AND b` with `a, b` zero outside the declared
/// support of `spec`.
fn witness(rng: &mut Rng, m: usize, spec: &PaddingSpec) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut useful = vec![false; 1 << m];
    for (s, e) in spec.useful_intervals() {
        useful[s..e].fill(true);
    }
    let a: Vec<bool> = rng
        .bits(1 << m)
        .into_iter()
        .zip(&useful)
        .map(|(x, &u)| x & u)
        .collect();
    let b: Vec<bool> = rng
        .bits(1 << m)
        .into_iter()
        .zip(&useful)
        .map(|(x, &u)| x & u)
        .collect();
    let c: Vec<bool> = a.iter().zip(&b).map(|(x, y)| *x & *y).collect();
    (pack_bits(&a), pack_bits(&b), pack_bits(&c))
}

/// A multi-run spec sparse enough to send round 2 and the tail through the
/// support-proportional kernels.
fn sparse_spec() -> PaddingSpec {
    PaddingSpec::from_runs(vec![
        PaddingRun {
            k_log: 13,
            useful_bits_per_block: 256,
            n_blocks: 3,
        },
        PaddingRun {
            k_log: 13,
            useful_bits_per_block: 0,
            n_blocks: 1,
        },
        PaddingRun {
            k_log: 12,
            useful_bits_per_block: 128,
            n_blocks: 2,
        },
    ])
}

/// The cases every test runs: dimension, padding spec, grinding policy.
fn cases() -> Vec<(usize, PaddingSpec, ZerocheckGrinding)> {
    vec![
        (13, PaddingSpec::dense(13), ZerocheckGrinding::disabled()),
        (
            14,
            PaddingSpec::dense(14),
            ZerocheckGrinding::per_challenge_128(),
        ),
        (16, sparse_spec(), ZerocheckGrinding::per_challenge_128()),
    ]
}

fn digest_words(h: &mut blake3::Hasher, words: &[F128]) {
    for w in words {
        h.update(&w.lo.to_le_bytes());
        h.update(&w.hi.to_le_bytes());
    }
}

/// Digest of everything a clear run produces: the serialized proof, the
/// claim, the captured `s_hat_v_c`, every observed value and every
/// challenge, and the challenger state after the proof.
fn clear_run_digest(
    m: usize,
    spec: &PaddingSpec,
    grinding: ZerocheckGrinding,
    seed: u64,
) -> String {
    let mut rng = Rng::new(seed);
    let (a, b, c) = witness(&mut rng, m, spec);
    let mut ch = RecordingChallenger::new(FsChallenger::new(b"flock-zk-zc-pin"));
    let (proof, claim, s_hat_v_c) =
        prove_packed_padded_capture_s_hat_v_c_with_grinding(&a, &b, &c, m, spec, grinding, &mut ch);
    let mut ch_v = FsChallenger::new(b"flock-zk-zc-pin");
    let claim_v = verify_with_grinding(m, &proof, grinding, &mut ch_v)
        .expect("clear zerocheck proof must verify");
    assert_eq!(claim_v, claim);
    let mut h = blake3::Hasher::new();
    h.update(&bincode::serialize(&proof).unwrap());
    digest_words(&mut h, &[claim.z, claim.a_eval, claim.b_eval, claim.c_eval]);
    digest_words(&mut h, &claim.mlv_challenges);
    digest_words(&mut h, &claim.r_rest);
    digest_words(&mut h, &s_hat_v_c);
    digest_words(&mut h, ch.values());
    digest_words(&mut h, ch.challenges());
    let after = ch.sample_f128();
    digest_words(&mut h, &[after]);
    h.finalize().to_hex().to_string()
}

/// The clear prover's output and transcript are pinned to guard against
/// unintended transcript or round-message drift.
#[test]
fn clear_mode_is_pinned() {
    let got: Vec<String> = cases()
        .iter()
        .enumerate()
        .map(|(k, (m, spec, g))| clear_run_digest(*m, spec, *g, 0x2C_0000 + k as u64))
        .collect();
    // Pinned against `FsChallenger` under `FS_BLAKE3_TRANSCRIPT_CONTEXT` / `FS_BLAKE3_POW_CONTEXT` (BLAKE3 `derive_key` domain separation from `H_M`).
    let pinned: [&str; 3] = [
        "81721c45d59d55b2e41ebd6d39039494c51d6edfa0f58972ad55b74fc68831d2",
        "bd03665634508cd1a8b281168085d4b540d725415eb1942ae36c5c2548ac0451",
        "84942f52862ebe6be72bef6bb39eed5293ce5be8553508512b7c9158c72e3e35",
    ];
    assert_eq!(got, pinned);
}

// ---------------------------------------------------------------------------
// Zero-knowledge mode
// ---------------------------------------------------------------------------

/// Free-region offset of the first zerocheck pad in these tests: a non-zero
/// base checks that nothing assumes the chain starts at offset 0.
const BASE: usize = 5;

/// A tape with the zerocheck's chain and room for one triple.
fn tape(m: usize) -> PadTape {
    PadTape::new(
        BASE,
        &[
            (PadChain::MAIN, zk_pad_count(m)),
            (PadChain::TRIPLES, TRIPLE_WORDS),
        ],
    )
    .unwrap()
}

/// The proof's field elements in pad order.
fn flatten(p: &ZerocheckProof) -> Vec<F128> {
    let mut v = p.round1_ab.clone();
    v.extend_from_slice(&p.round1_c);
    for &(x, y) in &p.multilinear_rounds {
        v.push(x);
        v.push(y);
    }
    v.extend([p.final_a_eval, p.final_b_eval, p.final_c_eval]);
    v
}

/// Inverse of [`flatten`] on the shape of `like`.
fn unflatten(like: &ZerocheckProof, v: &[F128]) -> ZerocheckProof {
    let ell = like.round1_ab.len();
    let n = like.multilinear_rounds.len();
    assert_eq!(v.len(), 2 * ell + 2 * n + 3);
    let r = &v[2 * ell..2 * ell + 2 * n];
    ZerocheckProof {
        round1_ab: v[..ell].to_vec(),
        round1_c: v[ell..2 * ell].to_vec(),
        multilinear_rounds: r.chunks(2).map(|c| (c[0], c[1])).collect(),
        final_a_eval: v[2 * ell + 2 * n],
        final_b_eval: v[2 * ell + 2 * n + 1],
        final_c_eval: v[2 * ell + 2 * n + 2],
        grinding_nonces: like.grinding_nonces.clone(),
    }
}

#[allow(clippy::too_many_arguments)]
fn prove_zk<C: Challenger>(
    abc: &(Vec<u8>, Vec<u8>, Vec<u8>),
    m: usize,
    spec: &PaddingSpec,
    grinding: ZerocheckGrinding,
    tape: &PadTape,
    words: &[F128],
    ch: &mut C,
) -> ZerocheckZkOutput {
    let mut pads = tape.stream(PadChain::MAIN, words).unwrap();
    let out = prove_packed_padded_capture_s_hat_v_c_zk(
        &abc.0, &abc.1, &abc.2, m, spec, grinding, &mut pads, ch,
    )
    .unwrap();
    assert_eq!(pads.cursor().consumed(), zk_pad_count(m));
    out
}

/// Run the verifier on padded messages. Returns the claim, the collected
/// constraints and the triple slots, or the verifier's error.
fn verify_zk<C: Challenger>(
    m: usize,
    proof: &ZerocheckProof,
    grinding: ZerocheckGrinding,
    tape: &PadTape,
    ch: &mut C,
) -> Result<
    (
        ZerocheckClaim<Aff>,
        ConstraintCollector,
        Vec<crate::zk::TripleSlot>,
    ),
    ZerocheckError,
> {
    let mut inbox = PaddedInbox::new(tape.cursor(PadChain::MAIN).unwrap());
    let mut col = ConstraintCollector::new();
    let mut triples = DeferredTriples::new(tape.cursor(PadChain::TRIPLES).unwrap());
    let claim =
        verify_with_grinding_generic(m, proof, grinding, ch, &mut inbox, &mut col, &mut triples);
    let slots = triples.into_slots();
    let claim = claim?;
    inbox.cursor().expect_consumed(zk_pad_count(m)).unwrap();
    Ok((claim, col, slots))
}

/// Set the triple product words `p = h_a·h_b` of `slots` in `words`.
fn fill_products(words: &mut [F128], slots: &[crate::zk::TripleSlot]) {
    for s in slots {
        words[s.p.0] = words[s.h_a.0] * words[s.h_b.0];
    }
}

#[test]
fn pad_count_matches_the_proof_shape() {
    for (k, (m, spec, g)) in cases().into_iter().enumerate() {
        let mut rng = Rng::new(0x2C_1000 + k as u64);
        let abc = witness(&mut rng, m, &spec);
        let mut ch = FsChallenger::new(b"flock-zk-zc");
        let (proof, _, _) = prove_packed_padded_capture_s_hat_v_c_with_grinding(
            &abc.0, &abc.1, &abc.2, m, &spec, g, &mut ch,
        );
        assert_eq!(flatten(&proof).len(), zk_pad_count(m), "m={m}");
        assert_eq!(unflatten(&proof, &flatten(&proof)), proof);
    }
}

/// With all pads zero the padded prover sends exactly the clear proof and
/// produces exactly the clear transcript.
#[test]
fn zero_pads_reproduce_the_clear_run() {
    for (k, (m, spec, g)) in cases().into_iter().enumerate() {
        let mut rng = Rng::new(0x2C_2000 + k as u64);
        let abc = witness(&mut rng, m, &spec);
        let mut ch_clear = RecordingChallenger::new(FsChallenger::new(b"flock-zk-zc"));
        let clear = prove_packed_padded_capture_s_hat_v_c_with_grinding(
            &abc.0,
            &abc.1,
            &abc.2,
            m,
            &spec,
            g,
            &mut ch_clear,
        );
        let t = tape(m);
        let words = vec![F128::ZERO; t.end()];
        let mut ch_zk = RecordingChallenger::new(FsChallenger::new(b"flock-zk-zc"));
        let out = prove_zk(&abc, m, &spec, g, &t, &words, &mut ch_zk);
        assert_eq!(out.proof, clear.0, "m={m}");
        assert_eq!(out.unmasked, clear.0, "m={m}");
        assert_eq!(out.claim, clear.1, "m={m}");
        assert_eq!(out.s_hat_v_c, clear.2, "m={m}");
        assert_eq!(ch_zk.values(), ch_clear.values(), "m={m}");
        assert_eq!(ch_zk.challenges(), ch_clear.challenges(), "m={m}");
        assert_eq!(ch_zk.sample_f128(), ch_clear.sample_f128(), "m={m}");
    }
}

/// Honest padded proof: the transcripts of prover and verifier agree, the
/// verifier's affine claim evaluates to the prover's true claim, the
/// collected constraints hold for the committed pads (and the batched sparse
/// claim too), and the clear verifier rejects the padded proof.
#[test]
fn padded_round_trip_constraints_hold() {
    for (k, (m, spec, g)) in cases().into_iter().enumerate() {
        let mut rng = Rng::new(0x2C_3000 + k as u64);
        let abc = witness(&mut rng, m, &spec);
        let t = tape(m);
        let mut words = rng.f128_vec(t.end());
        let mut ch_p = RecordingChallenger::new(FsChallenger::new(b"flock-zk-zc"));
        let out = prove_zk(&abc, m, &spec, g, &t, &words, &mut ch_p);

        // Sent = message + pad, in pad order.
        let pads = &words[BASE..BASE + zk_pad_count(m)];
        let sent = flatten(&out.proof);
        let msgs = flatten(&out.unmasked);
        for i in 0..sent.len() {
            assert_eq!(sent[i], msgs[i] + pads[i], "m={m} element {i}");
        }

        let mut ch_v = RecordingChallenger::new(FsChallenger::new(b"flock-zk-zc"));
        let (claim, col, slots) = verify_zk(m, &out.proof, g, &t, &mut ch_v).unwrap();
        assert_eq!(ch_v.values(), ch_p.values(), "m={m}");
        assert_eq!(ch_v.challenges(), ch_p.challenges(), "m={m}");
        assert_eq!(ch_v.sample_f128(), ch_p.sample_f128(), "m={m}");

        assert_eq!(slots.len(), 1, "one product: final a times final b");
        fill_products(&mut words, &slots);
        // The c-eval test and the sum-check end test.
        assert_eq!(col.len(), 2, "m={m}");
        assert_eq!(col.first_violation(|i| words[i.0]), None, "m={m}");
        let chi = rng.f128();
        assert!(col.batch(chi).holds(|i| words[i.0]), "m={m}");

        assert_eq!(claim.z, out.claim.z);
        assert_eq!(claim.mlv_challenges, out.claim.mlv_challenges);
        assert_eq!(claim.r_rest, out.claim.r_rest);
        assert_eq!(claim.a_eval.eval_words(&words), out.claim.a_eval);
        assert_eq!(claim.b_eval.eval_words(&words), out.claim.b_eval);
        assert_eq!(claim.c_eval.eval_words(&words), out.claim.c_eval);

        let mut ch_c = FsChallenger::new(b"flock-zk-zc");
        assert!(verify_with_grinding(m, &out.proof, g, &mut ch_c).is_err());
    }
}

/// A one-bit change of any sent field element makes the verifier reject or
/// leaves a collected constraint that the committed pads violate: under
/// Fiat--Shamir (the change also moves the later challenges) and under fixed
/// coins (the change is caught by the affine checks alone).
#[test]
fn padded_one_bit_change_of_any_message_is_caught() {
    for (k, (m, spec, g)) in cases().into_iter().enumerate() {
        let mut rng = Rng::new(0x2C_4000 + k as u64);
        let abc = witness(&mut rng, m, &spec);
        let seed = rng.next_u64();
        tamper_each_element(m, &spec, g, &abc, &mut rng, || {
            FsChallenger::new(b"flock-zk-zc")
        });
        tamper_each_element(m, &spec, g, &abc, &mut rng, || RandomChallenger::new(seed));
    }
}

fn tamper_each_element<C: Challenger>(
    m: usize,
    spec: &PaddingSpec,
    g: ZerocheckGrinding,
    abc: &(Vec<u8>, Vec<u8>, Vec<u8>),
    rng: &mut Rng,
    mk: impl Fn() -> C,
) {
    let t = tape(m);
    let mut words = rng.f128_vec(t.end());
    let out = prove_zk(abc, m, spec, g, &t, &words, &mut mk());
    let sent = flatten(&out.proof);
    let (_, _, slots) = verify_zk(m, &out.proof, g, &t, &mut mk()).unwrap();
    fill_products(&mut words, &slots);

    for pos in 0..sent.len() {
        let bit = (pos % 128) as u32;
        let mut tampered = sent.clone();
        tampered[pos] += if bit < 64 {
            F128 {
                lo: 1 << bit,
                hi: 0,
            }
        } else {
            F128 {
                lo: 0,
                hi: 1 << (bit - 64),
            }
        };
        let bad = unflatten(&out.proof, &tampered);
        match verify_zk(m, &bad, g, &t, &mut mk()) {
            Err(_) => {}
            Ok((_, col, slots_bad)) => {
                assert_eq!(slots_bad, slots, "the triple words do not move");
                assert!(
                    col.first_violation(|i| words[i.0]).is_some(),
                    "m={m}: change of element {pos} not caught"
                );
            }
        }
    }
}

/// Pad independence: with the same verifier coins and two different pad
/// tapes, every message the prover computes is bit-identical, and equal to
/// the clear prover's message under the same coins.
#[test]
fn messages_do_not_depend_on_the_pads() {
    for (k, (m, spec, g)) in cases().into_iter().enumerate() {
        let mut rng = Rng::new(0x2C_5000 + k as u64);
        let abc = witness(&mut rng, m, &spec);
        let t = tape(m);
        let seed = rng.next_u64();
        let w1 = rng.f128_vec(t.end());
        let w2 = rng.f128_vec(t.end());

        let mut ch1 = RecordingChallenger::new(RandomChallenger::new(seed));
        let run1 = prove_zk(&abc, m, &spec, g, &t, &w1, &mut ch1);
        let mut ch2 = RecordingChallenger::new(RandomChallenger::new(seed));
        let run2 = prove_zk(&abc, m, &spec, g, &t, &w2, &mut ch2);
        assert_eq!(run1.unmasked, run2.unmasked, "m={m}");
        assert_eq!(run1.claim, run2.claim, "m={m}");
        assert_eq!(run1.s_hat_v_c, run2.s_hat_v_c, "m={m}");
        assert_eq!(ch1.challenges(), ch2.challenges(), "m={m}");
        // The sent values differ in every position.
        let (s1, s2) = (flatten(&run1.proof), flatten(&run2.proof));
        assert!(s1.iter().zip(&s2).all(|(a, b)| a != b), "m={m}");

        let mut ch_clear = RandomChallenger::new(seed);
        let (clear, claim, s_hat_v_c) = prove_packed_padded_capture_s_hat_v_c_with_grinding(
            &abc.0,
            &abc.1,
            &abc.2,
            m,
            &spec,
            g,
            &mut ch_clear,
        );
        assert_eq!(run1.unmasked, clear, "m={m}");
        assert_eq!(run1.claim, claim, "m={m}");
        assert_eq!(run1.s_hat_v_c, s_hat_v_c, "m={m}");
    }
}

/// Coupling: for two witnesses and the same coins, shifting the second
/// run's pads by the message differences makes the sent proof and the whole
/// recorded transcript bit-identical. The verifier's view is then one and
/// the same, and its constraints hold for both pad assignments.
#[test]
fn coupled_pads_give_identical_transcripts() {
    for (k, (m, spec, g)) in cases().into_iter().enumerate() {
        let mut rng = Rng::new(0x2C_6000 + k as u64);
        let abc1 = witness(&mut rng, m, &spec);
        let abc2 = witness(&mut rng, m, &spec);
        assert_ne!(abc1, abc2);
        let t = tape(m);
        let seed = rng.next_u64();
        let mut w1 = rng.f128_vec(t.end());

        let mut ch1 = RecordingChallenger::new(RandomChallenger::new(seed));
        let run1 = prove_zk(&abc1, m, &spec, g, &t, &w1, &mut ch1);

        // The second witness's messages under the same coins (they do not
        // depend on the pads), then the coupled pads h2 = h1 + m1 − m2.
        let mut ch_clear = RandomChallenger::new(seed);
        let (clear2, _, _) = prove_packed_padded_capture_s_hat_v_c_with_grinding(
            &abc2.0,
            &abc2.1,
            &abc2.2,
            m,
            &spec,
            g,
            &mut ch_clear,
        );
        let (m1, m2) = (flatten(&run1.unmasked), flatten(&clear2));
        assert_ne!(m1, m2);
        let mut w2 = w1.clone();
        for i in 0..m1.len() {
            w2[BASE + i] = w1[BASE + i] + m1[i] + m2[i];
        }

        let mut ch2 = RecordingChallenger::new(RandomChallenger::new(seed));
        let run2 = prove_zk(&abc2, m, &spec, g, &t, &w2, &mut ch2);
        assert_eq!(run2.unmasked, clear2, "m={m}");
        assert_eq!(run1.proof, run2.proof, "m={m}");
        assert_eq!(ch1.values(), ch2.values(), "m={m}");
        assert_eq!(ch1.challenges(), ch2.challenges(), "m={m}");
        assert_eq!(ch1.payloads(), ch2.payloads(), "m={m}");

        let mut ch_v = RandomChallenger::new(seed);
        let (_, col, slots) = verify_zk(m, &run1.proof, g, &t, &mut ch_v).unwrap();
        fill_products(&mut w1, &slots);
        fill_products(&mut w2, &slots);
        assert_eq!(col.first_violation(|i| w1[i.0]), None, "m={m}");
        assert_eq!(col.first_violation(|i| w2[i.0]), None, "m={m}");
    }
}

/// A pad chain that is too short is refused before the transcript moves;
/// the verifier reports exhaustion of its own chain.
#[test]
fn short_pad_chain_is_refused() {
    let (m, spec, g) = cases().swap_remove(0);
    let mut rng = Rng::new(0x2C_7000);
    let abc = witness(&mut rng, m, &spec);
    let short = PadTape::new(0, &[(PadChain::MAIN, zk_pad_count(m) - 1)]).unwrap();
    let words = rng.f128_vec(short.end());
    let mut pads = short.stream(PadChain::MAIN, &words).unwrap();
    let mut ch = RecordingChallenger::new(FsChallenger::new(b"flock-zk-zc"));
    let err = prove_packed_padded_capture_s_hat_v_c_zk(
        &abc.0, &abc.1, &abc.2, m, &spec, g, &mut pads, &mut ch,
    )
    .unwrap_err();
    assert!(matches!(err, ZkError::TapeExhausted { .. }));
    assert!(ch.values().is_empty() && ch.challenges().is_empty());
    assert_eq!(pads.cursor().consumed(), 0);

    let t = tape(m);
    let full = rng.f128_vec(t.end());
    let out = prove_zk(
        &abc,
        m,
        &spec,
        g,
        &t,
        &full,
        &mut FsChallenger::new(b"flock-zk-zc"),
    );
    let mut inbox = PaddedInbox::new(short.cursor(PadChain::MAIN).unwrap());
    let mut col = ConstraintCollector::new();
    let mut triples = DeferredTriples::new(t.cursor(PadChain::TRIPLES).unwrap());
    let res = verify_with_grinding_generic(
        m,
        &out.proof,
        g,
        &mut FsChallenger::new(b"flock-zk-zc"),
        &mut inbox,
        &mut col,
        &mut triples,
    );
    let _ = triples.into_slots();
    assert!(matches!(
        res,
        Err(ZerocheckError::Pad(ZkError::TapeExhausted { .. }))
    ));
}

// ---------------------------------------------------------------------------
// The triple check on the zerocheck's product
// ---------------------------------------------------------------------------

/// The zerocheck's one triple as the prover lays it out before the
/// commitment: the product of the pads of `final_a_eval` and `final_b_eval`,
/// the third- and second-to-last pads of the main chain.
fn zerocheck_triple(t: &PadTape, m: usize) -> Vec<TripleSlot> {
    let n = zk_pad_count(m);
    let pad = |c| t.index(PadChain::MAIN, c).unwrap();
    plan_triples(
        t.cursor(PadChain::TRIPLES).unwrap(),
        &[(pad(n - 3), pad(n - 2), "zerocheck final product")],
    )
    .unwrap()
}

/// The prover's side of the triple check after the padded zerocheck
/// `proof`: it replays the affine verifier on the transcript `ch` (started
/// like the prover's, so it ends where the prover's zerocheck ended) for the
/// constraints, then runs the check on the same transcript. Also returns the
/// zerocheck's own constraints.
fn prove_triples_after<C: Challenger>(
    m: usize,
    proof: &ZerocheckProof,
    g: ZerocheckGrinding,
    t: &PadTape,
    words: &[F128],
    ch: &mut C,
) -> (TripleCheckProof, TripleCheckOutcome, ConstraintCollector) {
    let (_, mut col, slots) = verify_zk(m, proof, g, t, ch).unwrap();
    assert_eq!(slots, zerocheck_triple(t, m), "plan equals the allocation");
    let piop = col.clone();
    let (tp, out) = prove_triple_check(&slots, words, &mut col, ch).unwrap();
    (tp, out, piop)
}

/// The verifier: padded zerocheck, then the triple check on the same
/// transcript.
fn verify_with_triples<C: Challenger>(
    m: usize,
    proof: &ZerocheckProof,
    tp: &TripleCheckProof,
    g: ZerocheckGrinding,
    t: &PadTape,
    ch: &mut C,
) -> Result<(ZerocheckClaim<Aff>, TripleCheckOutcome), ZerocheckError> {
    let (claim, mut col, slots) = verify_zk(m, proof, g, t, ch)?;
    let out = verify_triple_check(&slots, tp, &mut col, ch).map_err(ZerocheckError::Pad)?;
    Ok((claim, out))
}

/// Honest run: the batched claim (zerocheck constraints plus the triple
/// check) holds for the committed free region and both sides agree. A wrong
/// `p` is rejected, and so is a false `b̂` claim for which the prover shifted
/// `p` so that every zerocheck constraint still holds.
#[test]
fn triple_check_discharges_the_zerocheck_product() {
    let fs = || FsChallenger::new(b"flock-zk-zc");
    for (k, (m, spec, g)) in cases().into_iter().enumerate() {
        let mut rng = Rng::new(0x2C_8000 + k as u64);
        let abc = witness(&mut rng, m, &spec);
        let t = tape(m);
        let mut words = rng.f128_vec(t.end());
        let slots = zerocheck_triple(&t, m);
        derive_triple_words(&slots, &mut words).unwrap();

        let mut ch_p = fs();
        let out = prove_zk(&abc, m, &spec, g, &t, &words, &mut ch_p);
        let mut ch_r = fs();
        let (tp, oc_p, _) = prove_triples_after(m, &out.proof, g, &t, &words, &mut ch_r);
        // The replayed transcript is the prover's: the check continues it.
        let (tp2, _) = prove_triple_check(
            &slots,
            &words,
            &mut verify_zk(m, &out.proof, g, &t, &mut fs()).unwrap().1,
            &mut ch_p,
        )
        .unwrap();
        assert_eq!(tp, tp2, "m={m}");
        let mut ch_v = fs();
        let (claim, oc_v) = verify_with_triples(m, &out.proof, &tp, g, &t, &mut ch_v).unwrap();
        assert_eq!(oc_p, oc_v, "m={m}");
        let next = ch_v.sample_f128();
        assert_eq!(ch_p.sample_f128(), next, "m={m}");
        assert_eq!(ch_r.sample_f128(), next, "m={m}");
        assert!(oc_v.claim.holds(|i| words[i.0]), "m={m}");
        assert_eq!(claim.b_eval.eval_words(&words), out.claim.b_eval);

        // A wrong product word.
        let mut bad = words.clone();
        bad[slots[0].p.0] += rng.nonzero();
        let (tp_bad, _, _) = prove_triples_after(m, &out.proof, g, &t, &bad, &mut fs());
        let (_, oc) = verify_with_triples(m, &out.proof, &tp_bad, g, &t, &mut fs()).unwrap();
        assert!(!oc.claim.holds(|i| bad[i.0]), "m={m}: wrong p");

        // A false b̂ claim: send final_b + δ and commit p + δ·â, so that the
        // linearized product still equals the sum-check's final value.
        let delta = rng.nonzero();
        let mut lie = out.proof.clone();
        lie.final_b_eval += delta;
        let mut forged = words.clone();
        forged[slots[0].p.0] += delta * out.claim.a_eval;
        let (tp_l, _, piop) = prove_triples_after(m, &lie, g, &t, &forged, &mut fs());
        assert_eq!(
            piop.first_violation(|i| forged[i.0]),
            None,
            "m={m}: the zerocheck alone accepts the false claim"
        );
        let (claim_l, oc) = verify_with_triples(m, &lie, &tp_l, g, &t, &mut fs()).unwrap();
        assert_eq!(claim_l.b_eval.eval_words(&forged), out.claim.b_eval + delta);
        assert!(!oc.claim.holds(|i| forged[i.0]), "m={m}: false b̂ claim");
    }
}

/// Coupling with the triple check: two witnesses, the same coins, the
/// zerocheck pads coupled as `h2 = h1 + m1 − m2`, and the triple randomness
/// coupled as `u2 = u1 + ε·(h_a1 − h_a2)`, `v2 = v1 + ε·(h_b1 − h_b2)`. The
/// zerocheck proofs, the triple answers, both challenges and the batched
/// claim's coefficients and target are identical, and each claim holds for
/// its own free region: the answers carry nothing about the witness.
#[test]
fn coupled_triples_give_identical_transcripts() {
    let seed = 0x2C_90;
    let fs = || RecordingChallenger::new(RandomChallenger::new(seed));
    for (k, (m, spec, g)) in cases().into_iter().enumerate() {
        let mut rng = Rng::new(0x2C_9000 + k as u64);
        let abc1 = witness(&mut rng, m, &spec);
        let abc2 = witness(&mut rng, m, &spec);
        let t = tape(m);
        let slots = zerocheck_triple(&t, m);
        let sl = slots[0];
        let mut w1 = rng.f128_vec(t.end());
        derive_triple_words(&slots, &mut w1).unwrap();
        let out1 = prove_zk(&abc1, m, &spec, g, &t, &w1, &mut fs());
        // The first run fixes ε, which the coupling of u and v needs.
        let eps = prove_triples_after(m, &out1.proof, g, &t, &w1, &mut fs())
            .1
            .eps;

        // The second witness's messages, then the coupled pads.
        let clear2 = prove_packed_padded_capture_s_hat_v_c_with_grinding(
            &abc2.0,
            &abc2.1,
            &abc2.2,
            m,
            &spec,
            g,
            &mut RandomChallenger::new(seed),
        )
        .0;
        let (m1, m2) = (flatten(&out1.unmasked), flatten(&clear2));
        assert_ne!(m1, m2);
        let mut w2 = w1.clone();
        for i in 0..m1.len() {
            w2[BASE + i] = w1[BASE + i] + m1[i] + m2[i];
        }
        assert_ne!(w1[sl.h_a.0], w2[sl.h_a.0], "m={m}: the factor pads differ");
        w2[sl.u.0] = w1[sl.u.0] + eps * (w1[sl.h_a.0] + w2[sl.h_a.0]);
        w2[sl.v.0] = w1[sl.v.0] + eps * (w1[sl.h_b.0] + w2[sl.h_b.0]);
        derive_triple_words(&slots, &mut w2).unwrap();

        let out2 = prove_zk(&abc2, m, &spec, g, &t, &w2, &mut fs());
        assert_eq!(out2.unmasked, clear2, "m={m}");
        assert_eq!(out1.proof, out2.proof, "m={m}");
        let (mut r1, mut r2) = (fs(), fs());
        let (tp1, oc1, _) = prove_triples_after(m, &out1.proof, g, &t, &w1, &mut r1);
        let (tp2, oc2, _) = prove_triples_after(m, &out2.proof, g, &t, &w2, &mut r2);
        assert_eq!(r1.values(), r2.values(), "m={m}: everything absorbed");
        assert_eq!(tp1, tp2, "m={m}");
        assert_eq!(oc1, oc2, "m={m}");
        assert!(oc1.claim.holds(|i| w1[i.0]), "m={m}");
        assert!(oc2.claim.holds(|i| w2[i.0]), "m={m}");
        let (_, oc_v) = verify_with_triples(m, &out2.proof, &tp2, g, &t, &mut fs()).unwrap();
        assert_eq!(oc_v, oc2, "m={m}");
    }
}

/// Pad independence over the triple randomness: the same witness and coins
/// with different `u`, `v` give the same zerocheck messages and proof, the
/// same `ε`, and answers that differ exactly by the change of `u`, `v`.
#[test]
fn triple_randomness_does_not_reach_the_zerocheck() {
    let coins = || RandomChallenger::new(0x2C_A0);
    for (k, (m, spec, g)) in cases().into_iter().enumerate() {
        let mut rng = Rng::new(0x2C_A000 + k as u64);
        let abc = witness(&mut rng, m, &spec);
        let t = tape(m);
        let slots = zerocheck_triple(&t, m);
        let sl = slots[0];
        let mut w1 = rng.f128_vec(t.end());
        derive_triple_words(&slots, &mut w1).unwrap();
        let mut w2 = w1.clone();
        w2[sl.u.0] = rng.f128();
        w2[sl.v.0] = rng.f128();
        derive_triple_words(&slots, &mut w2).unwrap();

        let out1 = prove_zk(&abc, m, &spec, g, &t, &w1, &mut coins());
        let out2 = prove_zk(&abc, m, &spec, g, &t, &w2, &mut coins());
        assert_eq!(out1.unmasked, out2.unmasked, "m={m}");
        assert_eq!(out1.proof, out2.proof, "m={m}");
        let (tp1, oc1, _) = prove_triples_after(m, &out1.proof, g, &t, &w1, &mut coins());
        let (tp2, oc2, _) = prove_triples_after(m, &out2.proof, g, &t, &w2, &mut coins());
        assert_eq!((oc1.eps, oc1.chi), (oc2.eps, oc2.chi), "m={m}");
        let (a1, b1) = tp1.triple_openings[0];
        let (a2, b2) = tp2.triple_openings[0];
        assert_eq!(a1 + a2, w1[sl.u.0] + w2[sl.u.0], "m={m}");
        assert_eq!(b1 + b2, w1[sl.v.0] + w2[sl.v.0], "m={m}");
        assert!(oc2.claim.holds(|i| w2[i.0]), "m={m}");
    }
}
