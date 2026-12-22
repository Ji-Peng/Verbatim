//! Tests of the triple check: completeness, rejection of wrong triples and of
//! tampered answers, the distribution of the answers, and the structure of
//! the soundness error over `K` products under one challenge.

use core::ops::{Add, Mul};

use crate::{
    challenger::{Challenger, FsChallenger, RandomChallenger},
    field::{F8, F128},
    test_rng::Rng,
    zk::{
        Aff, ConstraintCollector, PadChain, PadIndex, PadTape, TRIPLE_CONSTRAINTS, TRIPLE_WORDS,
        TripleCheckProof, TripleSlot, TripleWords, ZkError, batching_grinding_bits,
        check_triple_slots, derive_triple_words, plan_triples, prove_triple_check,
        triple_grinding_bits, triple_opening, triple_product_holds, triple_words,
        verify_triple_check,
    },
};

// ---------------------------------------------------------------------------
// A setting with K products of two padded messages
// ---------------------------------------------------------------------------

/// `K` products of two padded messages each: the main chain holds the `2K`
/// factor pads (message `2i` times message `2i + 1`), preceded by `extra`
/// pads of other messages; the triple chain holds `5K` words. The free region
/// starts with three unrelated words so that no offset is assumed to be 0.
#[derive(Clone)]
struct Setting {
    tape: PadTape,
    slots: Vec<TripleSlot>,
    /// The free region with every triple derived.
    words: Vec<F128>,
    /// The hidden messages, `2K` factors after `extra` others.
    msgs: Vec<F128>,
    extra: usize,
    /// Per product, what the claimed product value adds to the true one
    /// (zero for an honest statement).
    lies: Vec<F128>,
}

const BASE: usize = 3;

impl Setting {
    fn new(rng: &mut Rng, k: usize, extra: usize) -> Self {
        let tape = PadTape::new(
            BASE,
            &[
                (PadChain::MAIN, extra + 2 * k),
                (PadChain::TRIPLES, TRIPLE_WORDS * k),
            ],
        )
        .unwrap();
        let factors: Vec<_> = (0..k)
            .map(|i| {
                (
                    tape.index(PadChain::MAIN, extra + 2 * i).unwrap(),
                    tape.index(PadChain::MAIN, extra + 2 * i + 1).unwrap(),
                    "factor product",
                )
            })
            .collect();
        let slots = plan_triples(tape.cursor(PadChain::TRIPLES).unwrap(), &factors).unwrap();
        let mut words = rng.f128_vec(tape.end());
        derive_triple_words(&slots, &mut words).unwrap();
        let msgs = rng.f128_vec(extra + 2 * k);
        Self {
            tape,
            slots,
            words,
            msgs,
            extra,
            lies: vec![F128::ZERO; k],
        }
    }

    /// Claim a false value `a·b + δ` for product `j`, and shift its `p` by
    /// `δ` so that the linearized product matches the false value: every
    /// constraint of the PIOP then holds, and only the triple check stands
    /// between the prover and acceptance.
    fn lie(&mut self, j: usize, delta: F128) {
        self.lies[j] += delta;
        let p = self.slots[j].p;
        self.words[p.0] += delta;
    }

    /// The values the prover sends for the messages.
    fn sent(&self) -> Vec<F128> {
        let mut s = self.msgs.clone();
        self.tape
            .stream(PadChain::MAIN, &self.words)
            .unwrap()
            .pad_slice(&mut s)
            .unwrap();
        s
    }

    /// The constraints a verifier records before the triple check: for each
    /// of the `extra` messages, that it equals its true value (a stand-in for
    /// the equality tests of a PIOP), and for each product, that the
    /// linearized product equals the true product.
    fn piop_constraints(&self, sent: &[F128]) -> (ConstraintCollector, Vec<TripleSlot>) {
        let mut inbox = crate::zk::PaddedInbox::new(self.tape.cursor(PadChain::MAIN).unwrap());
        let mut col = ConstraintCollector::new();
        let mut triples =
            crate::zk::DeferredTriples::new(self.tape.cursor(PadChain::TRIPLES).unwrap());
        use crate::zk::{ConstraintSink, MsgInbox, ProductSink};
        let vals: Vec<Aff> = inbox.receive_slice(sent).unwrap();
        for (v, &m) in vals[..self.extra].iter().zip(&self.msgs) {
            col.assert_eq(v, &Aff::constant(m), "message").unwrap();
        }
        let k = self.slots.len();
        for i in 0..k {
            let (a, b) = (&vals[self.extra + 2 * i], &vals[self.extra + 2 * i + 1]);
            let prod = triples.product(a, b, "factor product").unwrap();
            let truth =
                self.msgs[self.extra + 2 * i] * self.msgs[self.extra + 2 * i + 1] + self.lies[i];
            col.assert_eq(&prod, &Aff::constant(truth), "product value")
                .unwrap();
        }
        (col, triples.into_slots())
    }

    fn holds(&self, claim: &crate::zk::SparseClaim, words: &[F128]) -> bool {
        claim.holds(|i| words[i.0])
    }
}

/// Prove and verify the triple check of `s` on fresh transcripts made by
/// `mk`. Returns the proof and the claims of both sides.
fn run<Ch: Challenger>(
    s: &Setting,
    words: &[F128],
    mk: impl Fn() -> Ch,
) -> (
    TripleCheckProof,
    crate::zk::TripleCheckOutcome,
    crate::zk::TripleCheckOutcome,
) {
    let sent = s.sent();
    let (mut col_p, slots) = s.piop_constraints(&sent);
    assert_eq!(slots, s.slots, "plan equals the verifier's allocation");
    let mut ch_p = mk();
    ch_p.observe_f128_slice(&sent);
    let (proof, out_p) = prove_triple_check(&s.slots, words, &mut col_p, &mut ch_p).unwrap();

    let (mut col_v, slots_v) = s.piop_constraints(&sent);
    let mut ch_v = mk();
    ch_v.observe_f128_slice(&sent);
    let out_v = verify_triple_check(&slots_v, &proof, &mut col_v, &mut ch_v).unwrap();
    assert_eq!(ch_p.sample_f128(), ch_v.sample_f128(), "transcripts agree");
    (proof, out_p, out_v)
}

fn fs() -> FsChallenger {
    FsChallenger::new(b"flock-zk-triples-test")
}

// ---------------------------------------------------------------------------
// Completeness
// ---------------------------------------------------------------------------

#[test]
fn derived_triples_pass_for_every_challenge() {
    let mut rng = Rng::new(0x7E1_0001);
    for _ in 0..200 {
        let (h_a, h_b, u, v, eps) = (rng.f128(), rng.f128(), rng.f128(), rng.f128(), rng.f128());
        let t = triple_words(h_a, h_b, u, v);
        let (alpha, beta) = triple_opening(h_a, h_b, u, v, eps);
        assert!(triple_product_holds(t, eps, alpha, beta));
        assert!(triple_product_holds(t, F128::ZERO, u, v));
    }
}

#[test]
fn honest_check_round_trip() {
    for (k, extra) in [(0, 4), (1, 0), (1, 5), (3, 2), (64, 7)] {
        let mut rng = Rng::new(0x7E1_1000 + k as u64);
        let s = Setting::new(&mut rng, k, extra);
        let (proof, out_p, out_v) = run(&s, &s.words, fs);
        assert_eq!(out_p, out_v, "K={k}");
        assert_eq!(proof.triple_openings.len(), k);
        assert!(s.holds(&out_v.claim, &s.words), "K={k}");
        // Every opening uses the one challenge ε.
        for (sl, &(alpha, beta)) in s.slots.iter().zip(&proof.triple_openings) {
            let w = |i: PadIndex| s.words[i.0];
            assert_eq!(alpha, w(sl.u) + out_v.eps * w(sl.h_a));
            assert_eq!(beta, w(sl.v) + out_v.eps * w(sl.h_b));
        }
        // The claim batches every constraint, the triple ones included.
        let (col, _) = s.piop_constraints(&s.sent());
        let mut all = col.clone();
        crate::zk::record_triple_constraints(&s.slots, out_v.eps, &proof.triple_openings, &mut all)
            .unwrap();
        assert_eq!(all.len(), col.len() + TRIPLE_CONSTRAINTS * k);
        assert_eq!(all.first_violation(|i| s.words[i.0]), None);
        assert_eq!(all.batch(out_v.chi), out_v.claim);
    }
}

#[test]
fn plan_matches_the_deferred_allocation_and_slots_are_validated() {
    let mut rng = Rng::new(0x7E1_2000);
    let s = Setting::new(&mut rng, 4, 1);
    assert_eq!(check_triple_slots(&s.slots), Ok(()));
    for (i, sl) in s.slots.iter().enumerate() {
        let base = s.tape.chain_range(PadChain::TRIPLES).unwrap().start + TRIPLE_WORDS * i;
        assert_eq!(
            [sl.p, sl.u, sl.v, sl.w0, sl.w1],
            [base, base + 1, base + 2, base + 3, base + 4].map(PadIndex)
        );
    }
    // A word shared by two slots, or a triple word that is a factor pad.
    let mut bad = s.slots.clone();
    bad[1].w1 = bad[0].u;
    assert_eq!(
        check_triple_slots(&bad),
        Err(ZkError::TripleWordReused(bad[0].u))
    );
    let mut bad = s.slots.clone();
    bad[2].h_b = bad[3].p;
    assert_eq!(
        check_triple_slots(&bad),
        Err(ZkError::TripleWordReused(bad[3].p))
    );
    let mut words = s.words.clone();
    assert!(derive_triple_words(&bad, &mut words).is_err());
    assert_eq!(words, s.words, "nothing written on a refused layout");
    // The same pad for both factors is not a product the layer linearizes.
    let p = PadIndex(0);
    assert_eq!(
        plan_triples(
            s.tape.cursor(PadChain::TRIPLES).unwrap(),
            &[(p, p, "square")]
        ),
        Err(ZkError::NonlinearOperand("square"))
    );
}

// ---------------------------------------------------------------------------
// Soundness
// ---------------------------------------------------------------------------

/// A false product value is rejected even though the prover shifted `p` so
/// that every constraint of the PIOP holds.
#[test]
fn wrong_product_is_rejected() {
    let mut rng = Rng::new(0x7E1_3000);
    let s = Setting::new(&mut rng, 6, 3);
    for j in 0..6 {
        let mut liar = s.clone();
        liar.lie(j, rng.nonzero());
        let (col, _) = liar.piop_constraints(&liar.sent());
        assert_eq!(
            col.first_violation(|i| liar.words[i.0]),
            None,
            "product {j}"
        );
        let (_, out_p, out_v) = run(&liar, &liar.words, fs);
        assert_eq!(out_p, out_v);
        assert!(!liar.holds(&out_v.claim, &liar.words), "product {j}");
    }
}

/// A wrong `u`, `v`, `w0` or `w1` in any one triple of an honest statement is
/// rejected.
#[test]
fn wrong_triple_is_rejected() {
    let mut rng = Rng::new(0x7E1_3100);
    let s = Setting::new(&mut rng, 6, 3);
    for (j, sl) in s.slots.iter().enumerate() {
        for (role, i) in [("u", sl.u), ("v", sl.v), ("w0", sl.w0), ("w1", sl.w1)] {
            let mut words = s.words.clone();
            words[i.0] += rng.nonzero();
            let (_, _, out_v) = run(&s, &words, fs);
            assert!(!s.holds(&out_v.claim, &words), "slot {j} word {role}");
        }
    }
}

/// With a false product and a shifted `p` committed, answers chosen after
/// seeing `ε` cannot satisfy all three constraints of the triple: the honest
/// answers break the product constraint, and an answer solved from the
/// product constraint breaks its opening constraint.
#[test]
fn adaptive_answers_do_not_rescue_a_wrong_triple() {
    let mut rng = Rng::new(0x7E1_4000);
    let mut s = Setting::new(&mut rng, 3, 0);
    s.lie(1, rng.nonzero());
    let (col, slots) = s.piop_constraints(&s.sent());
    assert_eq!(col.first_violation(|i| s.words[i.0]), None);
    let sl = slots[1];
    let w = |i: PadIndex| s.words[i.0];
    for _ in 0..20 {
        let eps = rng.nonzero();
        let honest = crate::zk::triple_openings(&slots, &s.words, eps).unwrap();
        let target = w(sl.w0) + eps * w(sl.w1) + eps * eps * w(sl.p);
        let (alpha, beta) = honest[1];
        let mut cheat_b = honest.clone();
        cheat_b[1].1 = target * alpha.inv();
        let mut cheat_a = honest.clone();
        cheat_a[1].0 = target * beta.inv();
        for (name, answers) in [("honest", honest), ("beta", cheat_b), ("alpha", cheat_a)] {
            let mut c = col.clone();
            crate::zk::record_triple_constraints(&slots, eps, &answers, &mut c).unwrap();
            let bad = c.first_violation(|i| s.words[i.0]).expect(name);
            let rule = c.constraints()[bad].label;
            let expected = match name {
                "honest" => "triple product",
                "beta" => "triple opening beta",
                _ => "triple opening alpha",
            };
            assert_eq!(rule, expected);
        }
    }
}

#[test]
fn tampered_check_messages_are_rejected() {
    let mut rng = Rng::new(0x7E1_5000);
    // 1000 triples: 2 bits of grinding before ε (tight 2/|F| bound), 12 before χ.
    let s = Setting::new(&mut rng, 1000, 2);
    assert_eq!(triple_grinding_bits(1000), 2);
    let (proof, _, out_v) = run(&s, &s.words, fs);
    assert!(s.holds(&out_v.claim, &s.words));
    let sent = s.sent();

    let verify = |p: &TripleCheckProof| {
        let (mut col, slots) = s.piop_constraints(&sent);
        let mut c = fs();
        c.observe_f128_slice(&sent);
        verify_triple_check(&slots, p, &mut col, &mut c)
    };

    // A one-bit change of any answer: under Fiat–Shamir it moves the
    // transcript, so the batching nonce fails or, if it happens to pass,
    // the claim is false for the committed words (checked on a spread of
    // positions, both coordinates).
    for i in [0usize, 1, 499, 998, 999] {
        for coord in 0..2 {
            let mut p = proof.clone();
            if coord == 0 {
                p.triple_openings[i].0 += F128::ONE;
            } else {
                p.triple_openings[i].1 += F128::new(0, 1 << 63);
            }
            match verify(&p) {
                Err(e) => assert_eq!(e, ZkError::GrindingFailed("batching challenge")),
                Ok(out) => assert!(!s.holds(&out.claim, &s.words), "answer {i}.{coord}"),
            }
        }
    }
    // Under fixed coins the same holds with the same χ: the affine checks
    // alone catch the change.
    for i in [0usize, 7, 999] {
        for coord in 0..2 {
            let mut p = proof.clone();
            let x = if coord == 0 {
                &mut p.triple_openings[i].0
            } else {
                &mut p.triple_openings[i].1
            };
            *x += F128::ONE;
            let (mut col, slots) = s.piop_constraints(&sent);
            let out =
                verify_triple_check(&slots, &p, &mut col, &mut RandomChallenger::new(9)).unwrap();
            assert!(!s.holds(&out.claim, &s.words), "answer {i}.{coord}");
        }
    }

    // Wrong number of answers.
    let mut p = proof.clone();
    p.triple_openings.pop();
    assert_eq!(
        verify(&p),
        Err(ZkError::TripleCountMismatch {
            expected: 1000,
            got: 999
        })
    );
    // Wrong grinding nonces.
    let mut p = proof.clone();
    p.triple_nonce = (0u64..)
        .find(|&n| {
            let mut probe = fs();
            probe.observe_f128_slice(&sent);
            probe.observe_label(crate::zk::TRIPLE_CHECK_LABEL);
            !probe.verify_pow(n, triple_grinding_bits(1000))
        })
        .unwrap();
    assert_eq!(verify(&p), Err(ZkError::GrindingFailed("triple challenge")));
    let mut p = proof.clone();
    p.batching_nonce ^= 1 << 40;
    assert_eq!(
        verify(&p),
        Err(ZkError::GrindingFailed("batching challenge"))
    );
    assert!(verify(&proof).is_ok());
}

// ---------------------------------------------------------------------------
// The error over K products under one challenge
// ---------------------------------------------------------------------------

/// A wrong triple whose product constraint, with honest answers, vanishes
/// exactly at `ε ∈ {r1, r2}`: the derived words are shifted by
/// `δ·(ε + r1)·(ε + r2) = δε² + δ(r1 + r2)ε + δr1r2` (characteristic two).
fn bad_triple(h_a: F8, h_b: F8, u: F8, v: F8, delta: F8, r1: F8, r2: F8) -> TripleWords<F8> {
    let t = triple_words(h_a, h_b, u, v);
    TripleWords {
        p: t.p + delta,
        w1: t.w1 + delta * (r1 + r2),
        w0: t.w0 + delta * r1 * r2,
    }
}

fn f8_all() -> impl Iterator<Item = F8> {
    (0..=255u8).map(F8)
}

/// Over a field small enough to enumerate every challenge: one wrong triple
/// passes for at most two challenges; with `K` triples under one challenge
/// the challenges at which some wrong triple passes number at most `2K`
/// (the union bound behind `2K/|F|`), and exactly `2K` when the pairs of
/// roots are disjoint. The prover wins only where every wrong triple passes.
#[test]
fn error_over_k_triples_under_one_challenge() {
    let mut rng = Rng::new(0x7E1_6000);
    let f8 = |rng: &mut Rng| F8(rng.next_u64() as u8);
    // Random wrong triples: at most two passing challenges each.
    for _ in 0..300 {
        let (h_a, h_b, u, v) = (f8(&mut rng), f8(&mut rng), f8(&mut rng), f8(&mut rng));
        let mut t = triple_words(h_a, h_b, u, v);
        t.p += F8(1 + (rng.next_u64() % 255) as u8);
        t.w0 += f8(&mut rng);
        t.w1 += f8(&mut rng);
        let passing = f8_all()
            .filter(|&e| {
                let (a, b) = triple_opening(h_a, h_b, u, v, e);
                triple_product_holds(t, e, a, b)
            })
            .count();
        assert!(passing <= 2, "{passing}");
    }
    // K wrong triples with disjoint root pairs {2i, 2i+1}.
    for k in [1usize, 2, 8, 64, 127] {
        let triples: Vec<_> = (0..k)
            .map(|i| {
                let (h_a, h_b, u, v) = (f8(&mut rng), f8(&mut rng), f8(&mut rng), f8(&mut rng));
                let delta = F8(1 + (rng.next_u64() % 255) as u8);
                let t = bad_triple(h_a, h_b, u, v, delta, F8(2 * i as u8), F8(2 * i as u8 + 1));
                (h_a, h_b, u, v, t)
            })
            .collect();
        let passes = |e: F8, &(h_a, h_b, u, v, t): &(F8, F8, F8, F8, TripleWords<F8>)| {
            let (a, b) = triple_opening(h_a, h_b, u, v, e);
            triple_product_holds(t, e, a, b)
        };
        let some = f8_all()
            .filter(|&e| triples.iter().any(|t| passes(e, t)))
            .count();
        let all = f8_all()
            .filter(|&e| triples.iter().all(|t| passes(e, t)))
            .count();
        assert_eq!(some, 2 * k, "K={k}: the union bound is met with equality");
        assert_eq!(all, if k == 1 { 2 } else { 0 }, "K={k}");
    }
    // The grinding before ε covers the tight 2/|F| intersection bound: 2 < 2^bits.
    for k in (1..5000).chain([1 << 20, (1 << 20) + 1, 3 << 30]) {
        let bits = triple_grinding_bits(k);
        assert!(2u128 < (1u128 << bits), "K={k}");
        assert!(
            2u128 >= (1u128 << (bits - 1)),
            "K={k}: not more than needed"
        );
    }
    assert_eq!(triple_grinding_bits(0), 0);
    assert_eq!(batching_grinding_bits(3), 2);
}

// ---------------------------------------------------------------------------
// Zero knowledge: the answers are independent of the multiplied values
// ---------------------------------------------------------------------------

/// The prime field `Z/7`, to show the identities and the distribution do not
/// depend on the characteristic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Z7(u8);

impl Add for Z7 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self((self.0 + o.0) % 7)
    }
}

impl Mul for Z7 {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self((self.0 * o.0) % 7)
    }
}

/// Exact enumeration over `Z/7`: for every pair of multiplied values `(a, b)`
/// and every challenge, the view `(a + h_a, b + h_b, α, β)` over uniform
/// `(h_a, h_b, u, v)` takes every value exactly once. The derived words pass
/// the check in every case.
#[test]
fn view_is_uniform_for_every_pair_of_values_over_z7() {
    let z = |x: u8| Z7(x);
    for eps in 0..7 {
        for a in 0..7 {
            for b in 0..7 {
                let mut hist = [0u8; 7 * 7 * 7 * 7];
                for ha in 0..7 {
                    for hb in 0..7 {
                        for u in 0..7 {
                            for v in 0..7 {
                                let (h_a, h_b, u, v, e) = (z(ha), z(hb), z(u), z(v), z(eps));
                                let (al, be) = triple_opening(h_a, h_b, u, v, e);
                                assert!(triple_product_holds(
                                    triple_words(h_a, h_b, u, v),
                                    e,
                                    al,
                                    be
                                ));
                                let (sa, sb) = (z(a) + h_a, z(b) + h_b);
                                let cell =
                                    ((sa.0 as usize * 7 + sb.0 as usize) * 7 + al.0 as usize) * 7
                                        + be.0 as usize;
                                hist[cell] += 1;
                            }
                        }
                    }
                }
                assert!(hist.iter().all(|&c| c == 1), "eps={eps} a={a} b={b}");
            }
        }
    }
}

/// Exact enumeration over GF(2^8): the view of one factor, `(a + h_a, α)`,
/// over uniform `(h_a, u)` is uniform for every value `a` and every
/// challenge in a spread (the other factor's part is symmetric and uses
/// independent words).
#[test]
fn view_is_uniform_for_every_value_over_gf256() {
    let mut rng = Rng::new(0x7E1_7000);
    let (h_b, v) = (F8(rng.next_u64() as u8), F8(rng.next_u64() as u8));
    for eps in [0u8, 1, 2, 0x53, 0xCA, 0xFF] {
        for a in f8_all() {
            let mut seen = vec![false; 1 << 16];
            for h_a in f8_all() {
                for u in f8_all() {
                    let (al, _) = triple_opening(h_a, h_b, u, v, F8(eps));
                    let cell = ((a + h_a).0 as usize) << 8 | al.0 as usize;
                    assert!(!seen[cell], "eps={eps} a={}", a.0);
                    seen[cell] = true;
                }
            }
        }
    }
}

/// Chi-square statistic of `hist` against the uniform distribution.
fn chi2(hist: &[u32]) -> f64 {
    let n: u32 = hist.iter().sum();
    let e = n as f64 / hist.len() as f64;
    hist.iter().map(|&c| (c as f64 - e).powi(2) / e).sum()
}

/// Statistical check on the real prover over the protocol field, with fixed
/// coins: the verifier-computable statistics `α + ε·a'` and `β + ε·b'` (with
/// `a'`, `b'` the sent factors) equal `u + ε·a` and `v + ε·b`, so they are
/// uniform whatever the multiplied values are. Their low bytes pass a
/// chi-square test for zero factors and for random ones, and the same test
/// flags a prover whose triples have `u = v = 0` (where they equal `ε·a` and
/// `ε·b`, functions of the hidden values).
#[test]
fn answers_are_independent_of_the_multiplied_values() {
    const N: usize = 1 << 14;
    // 255 degrees of freedom: the 1e-9 quantile is about 410.
    const BOUND: f64 = 410.0;
    let mut rng = Rng::new(0x7E1_8000);
    let fixed = (rng.f128(), rng.f128());
    for (name, values, broken) in [
        ("zero", Some((F128::ZERO, F128::ZERO)), false),
        ("fixed", Some(fixed), false),
        ("random", None, false),
        ("broken", Some(fixed), true),
    ] {
        let mut hist_a = vec![0u32; 256];
        let mut hist_b = vec![0u32; 256];
        for n in 0..N {
            let mut s = Setting::new(&mut rng, 1, 0);
            if let Some((a, b)) = values {
                s.msgs = vec![a, b];
            }
            if broken {
                let sl = s.slots[0];
                s.words[sl.u.0] = F128::ZERO;
                s.words[sl.v.0] = F128::ZERO;
                derive_triple_words(&s.slots, &mut s.words).unwrap();
            }
            let sent = s.sent();
            let (mut col, _) = s.piop_constraints(&sent);
            // Fixed coins: the same ε in every run.
            let mut ch = RandomChallenger::new(0x5EED);
            let (proof, out) = prove_triple_check(&s.slots, &s.words, &mut col, &mut ch).unwrap();
            assert!(s.holds(&out.claim, &s.words), "run {n}");
            let (alpha, beta) = proof.triple_openings[0];
            let sa = alpha + out.eps * sent[0];
            let sb = beta + out.eps * sent[1];
            hist_a[(sa.lo & 0xFF) as usize] += 1;
            hist_b[(sb.lo & 0xFF) as usize] += 1;
        }
        let (ca, cb) = (chi2(&hist_a), chi2(&hist_b));
        if broken {
            assert!(ca > 1e5 && cb > 1e5, "{name}: chi2 {ca}, {cb}");
        } else {
            assert!(ca < BOUND && cb < BOUND, "{name}: chi2 {ca}, {cb}");
        }
    }
}

/// Changing `u` and `v` changes the answers and nothing else: the checks'
/// challenges and the parts `α − u`, `β − v` (which depend only on the
/// factor pads and `ε`) are the same.
#[test]
fn triple_randomness_only_moves_the_answers() {
    let mut rng = Rng::new(0x7E1_9000);
    let s1 = Setting::new(&mut rng, 5, 2);
    let mut words2 = s1.words.clone();
    for sl in &s1.slots {
        words2[sl.u.0] = rng.f128();
        words2[sl.v.0] = rng.f128();
    }
    derive_triple_words(&s1.slots, &mut words2).unwrap();
    let coins = || RandomChallenger::new(0xC0175);
    let (p1, o1, _) = run(&s1, &s1.words, coins);
    let (p2, o2, _) = run(&s1, &words2, coins);
    assert_eq!((o1.eps, o1.chi), (o2.eps, o2.chi));
    for (k, sl) in s1.slots.iter().enumerate() {
        let (a1, b1) = p1.triple_openings[k];
        let (a2, b2) = p2.triple_openings[k];
        assert_ne!((a1, b1), (a2, b2));
        assert_eq!(a1 + s1.words[sl.u.0], a2 + words2[sl.u.0]);
        assert_eq!(b1 + s1.words[sl.v.0], b2 + words2[sl.v.0]);
    }
    // The coefficients of the claim do not depend on the triple randomness.
    let key = |c: &crate::zk::SparseClaim| c.entries.iter().map(|e| e.0).collect::<Vec<_>>();
    assert_eq!(key(&o1.claim), key(&o2.claim));
    assert!(s1.holds(&o2.claim, &words2));
}
