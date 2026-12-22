//! Unit tests of the pad tape, the affine forms, the constraint collector
//! and the product sinks.

use crate::{
    field::F128,
    test_rng::Rng,
    zk::{
        Aff, ClearChecks, ClearInbox, ClearProducts, ConstraintCollector, ConstraintSink,
        DeferredTriples, MsgInbox, MsgValue, PadChain, PadIndex, PadTape, PaddedInbox, ProductSink,
        TRIPLE_WORDS, ZkError, batching_grinding_bits, triple_grinding_bits,
    },
};

fn random_aff(rng: &mut Rng, n_pads: usize, n_terms: usize) -> Aff {
    let terms: Vec<_> = (0..n_terms)
        .map(|_| (PadIndex(rng.below(n_pads)), rng.f128()))
        .collect();
    Aff::from_terms(rng.f128(), terms)
}

fn assert_normalized(a: &Aff) {
    for w in a.terms().windows(2) {
        assert!(w[0].0 < w[1].0, "terms must be strictly sorted");
    }
    assert!(
        a.terms().iter().all(|(_, c)| !c.is_zero()),
        "no zero coefficient"
    );
}

// ---------------------------------------------------------------------------
// Tape
// ---------------------------------------------------------------------------

#[test]
fn tape_lays_out_chains_contiguously_in_declared_order() {
    let tape = PadTape::new(
        10,
        &[
            (PadChain::MAIN, 4),
            (PadChain::WIRING, 0),
            (PadChain::TRIPLES, 3),
        ],
    )
    .unwrap();
    assert_eq!(tape.base(), 10);
    assert_eq!(tape.end(), 17);
    assert_eq!(tape.total_len(), 7);
    assert_eq!(tape.chain_range(PadChain::MAIN).unwrap(), 10..14);
    assert_eq!(tape.chain_range(PadChain::WIRING).unwrap(), 14..14);
    assert_eq!(tape.chain_range(PadChain::TRIPLES).unwrap(), 14..17);
    for k in 0..4 {
        let i = tape.index(PadChain::MAIN, k).unwrap();
        assert_eq!(i, PadIndex(10 + k));
        assert_eq!(tape.owner(i), Some((PadChain::MAIN, k)));
    }
    assert_eq!(tape.index(PadChain::TRIPLES, 2).unwrap(), PadIndex(16));
    assert_eq!(tape.owner(PadIndex(9)), None);
    assert_eq!(tape.owner(PadIndex(17)), None);
    assert_eq!(
        tape.index(PadChain::MAIN, 4),
        Err(ZkError::TapeExhausted {
            chain: PadChain::MAIN,
            capacity: 4
        })
    );
    assert_eq!(
        tape.index(PadChain::WIRING, 0),
        Err(ZkError::TapeExhausted {
            chain: PadChain::WIRING,
            capacity: 0
        })
    );
    assert_eq!(
        tape.index(PadChain(7), 0),
        Err(ZkError::UnknownChain(PadChain(7)))
    );
}

#[test]
fn tape_is_a_function_of_the_layout_only() {
    let layout = [(PadChain::WIRING, 5), (PadChain::MAIN, 2)];
    let a = PadTape::new(3, &layout).unwrap();
    let b = PadTape::new(3, &layout).unwrap();
    assert_eq!(a, b);
    // The order of the layout, not the identifier value, decides the indices.
    assert_eq!(a.index(PadChain::WIRING, 0).unwrap(), PadIndex(3));
    assert_eq!(a.index(PadChain::MAIN, 0).unwrap(), PadIndex(8));
    assert_eq!(
        PadTape::new(0, &[(PadChain::MAIN, 1), (PadChain::MAIN, 1)]),
        Err(ZkError::DuplicateChain(PadChain::MAIN))
    );
    assert_eq!(
        PadTape::new(usize::MAX, &[(PadChain::MAIN, 2)]),
        Err(ZkError::LayoutOverflow)
    );
}

#[test]
fn cursors_are_sequential_and_independent() {
    let tape = PadTape::new(0, &[(PadChain::MAIN, 3), (PadChain::WIRING, 2)]).unwrap();
    let mut main = tape.cursor(PadChain::MAIN).unwrap();
    let mut wiring = tape.cursor(PadChain::WIRING).unwrap();
    assert_eq!(main.next_index().unwrap(), PadIndex(0));
    assert_eq!(wiring.next_index().unwrap(), PadIndex(3));
    assert_eq!(main.next_index().unwrap(), PadIndex(1));
    assert_eq!(wiring.next_index().unwrap(), PadIndex(4));
    assert!(wiring.next_index().is_err());
    assert_eq!(main.consumed(), 2);
    assert_eq!(main.remaining(), 1);
    assert!(main.expect_consumed(2).is_ok());
    assert_eq!(
        main.expect_consumed(3),
        Err(ZkError::PadCountMismatch {
            chain: PadChain::MAIN,
            expected: 3,
            consumed: 2
        })
    );
    // Every counter equals the pure map.
    let mut c = tape.cursor(PadChain::MAIN).unwrap();
    for k in 0..3 {
        assert_eq!(
            c.next_index().unwrap(),
            tape.index(PadChain::MAIN, k).unwrap()
        );
    }
}

#[test]
fn stream_pads_with_the_word_at_the_tape_index() {
    let mut rng = Rng::new(0x5A_D7_A9E);
    let words = rng.f128_vec(12);
    let tape = PadTape::new(2, &[(PadChain::MAIN, 4), (PadChain::WIRING, 6)]).unwrap();
    let mut s = tape.stream(PadChain::WIRING, &words).unwrap();
    let mut ms = rng.f128_vec(3);
    let orig = ms.clone();
    s.pad_slice(&mut ms).unwrap();
    for k in 0..3 {
        assert_eq!(ms[k], orig[k] + words[6 + k]);
    }
    let m = rng.f128();
    assert_eq!(s.pad(m).unwrap(), m + words[9]);
    assert_eq!(s.cursor().consumed(), 4);
    // A free region shorter than the chain is refused up front.
    assert_eq!(
        tape.stream(PadChain::WIRING, &words[..11]).unwrap_err(),
        ZkError::PadOutOfRange {
            index: PadIndex(11),
            len: 11
        }
    );
}

// ---------------------------------------------------------------------------
// Affine forms
// ---------------------------------------------------------------------------

#[test]
fn aff_operations_are_linear() {
    let mut rng = Rng::new(0xAFF_0001);
    let n_pads = 40;
    for _ in 0..200 {
        let pads = rng.f128_vec(n_pads);
        let (na, nb) = (rng.below(12), rng.below(12));
        let a = random_aff(&mut rng, n_pads, na);
        let b = random_aff(&mut rng, n_pads, nb);
        let s = rng.f128();
        let c = rng.f128();
        let ev = |x: &Aff| x.eval_words(&pads);

        let sum = &a + &b;
        assert_normalized(&sum);
        assert_eq!(ev(&sum), ev(&a) + ev(&b));
        assert_eq!(ev(&(a.clone() - b.clone())), ev(&a) + ev(&b));
        assert_eq!(ev(&(a.clone() * s)), ev(&a) * s);
        assert_eq!(ev(&(a.clone() + c)), ev(&a) + c);
        // (a + b)·s = a·s + b·s, as forms.
        assert_eq!(sum.scale(s), a.scale(s) + b.scale(s));
        // a + a = 0 in characteristic two.
        assert_eq!(&a + &a, Aff::zero());
        let mut acc = a.clone();
        acc += &b;
        acc *= s;
        assert_eq!(acc, (&a + &b) * s);
        assert_normalized(&acc);
    }
}

#[test]
fn aff_normalization_and_accessors() {
    let x = F128::new(7, 0);
    let y = F128::new(9, 1);
    let a = Aff::from_terms(
        x,
        [
            (PadIndex(5), y),
            (PadIndex(2), x),
            (PadIndex(5), y),
            (PadIndex(3), F128::ZERO),
        ],
    );
    assert_eq!(a.terms(), &[(PadIndex(2), x)]);
    assert_eq!(a.coeff(PadIndex(2)), x);
    assert_eq!(a.coeff(PadIndex(5)), F128::ZERO);
    assert_eq!(a.as_single_pad(), Some((x, PadIndex(2), x)));
    assert_eq!(a.as_constant(), None);
    assert_eq!(Aff::constant(y).as_constant(), Some(y));
    assert_eq!(Aff::term(PadIndex(1), F128::ZERO), Aff::zero());
    assert_eq!(a.scale(F128::ZERO), Aff::zero());
    assert_eq!(Aff::from(y), Aff::constant(y));
}

#[test]
fn received_form_evaluates_to_the_hidden_message() {
    let mut rng = Rng::new(0xAFF_0002);
    let pads = rng.f128_vec(8);
    let tape = PadTape::new(0, &[(PadChain::MAIN, 8)]).unwrap();
    let msgs = rng.f128_vec(8);
    let mut sent = msgs.clone();
    tape.stream(PadChain::MAIN, &pads)
        .unwrap()
        .pad_slice(&mut sent)
        .unwrap();
    let mut inbox = PaddedInbox::new(tape.cursor(PadChain::MAIN).unwrap());
    let views = inbox.receive_slice(&sent).unwrap();
    for (v, m) in views.iter().zip(&msgs) {
        assert_eq!(v.eval_words(&pads), *m);
    }
    assert!(inbox.receive(F128::ONE).is_err(), "the chain is exhausted");
    assert_eq!(ClearInbox.receive_slice(&msgs).unwrap(), msgs);
}

// ---------------------------------------------------------------------------
// Constraints
// ---------------------------------------------------------------------------

#[test]
fn constant_tests_resolve_immediately() {
    let mut col = ConstraintCollector::new();
    let a = Aff::constant(F128::new(3, 0));
    assert!(col.assert_eq(&a, &a, "equal constants").is_ok());
    assert_eq!(
        col.assert_eq(&a, &Aff::constant(F128::ONE), "different constants"),
        Err(ZkError::CheckFailed("different constants"))
    );
    // Equal forms with pads cancel to zero and record nothing.
    let p = Aff::received(F128::new(5, 5), PadIndex(4));
    assert!(col.assert_eq(&p, &p.clone(), "same form").is_ok());
    assert!(col.is_empty());
    assert!(
        ClearChecks
            .assert_eq(&F128::ONE, &F128::ONE, "clear")
            .is_ok()
    );
    assert_eq!(
        ClearChecks.assert_eq(&F128::ONE, &F128::ZERO, "clear"),
        Err(ZkError::CheckFailed("clear"))
    );
}

#[test]
fn constraints_from_explicit_pads_hold_and_break_after_one_pad_changes() {
    let mut rng = Rng::new(0xC0_11EC7);
    let n_pads = 30;
    let pads = rng.f128_vec(n_pads);
    let mut col = ConstraintCollector::new();
    // Each constraint states `form = value of form at the honest pads`.
    for k in 0..20 {
        let n_terms = 1 + rng.below(6);
        let form = random_aff(&mut rng, n_pads, n_terms);
        let value = Aff::constant(form.eval_words(&pads));
        col.assert_eq(&form, &value, if k % 2 == 0 { "even" } else { "odd" })
            .unwrap();
    }
    assert_eq!(col.len(), 20);
    assert_eq!(col.first_violation(|i| pads[i.0]), None);
    let chi = rng.f128();
    let claim = col.batch(chi);
    assert!(claim.holds(|i| pads[i.0]));

    // Changing any pad that occurs in a constraint violates it, and the
    // batched claim (for a random χ) as well.
    for j in 0..n_pads {
        let occurs = col
            .constraints()
            .iter()
            .any(|c| c.terms.iter().any(|t| t.0.0 == j));
        if !occurs {
            continue;
        }
        let mut bad = pads.clone();
        bad[j] += F128::ONE;
        let first = col
            .first_violation(|i| bad[i.0])
            .expect("a constraint must break");
        assert!(col.constraints()[first].terms.iter().any(|t| t.0.0 == j));
        assert!(
            !claim.holds(|i| bad[i.0]),
            "batched claim must break for pad {j}"
        );
    }
}

#[test]
fn batching_matches_the_powers_of_chi() {
    let mut rng = Rng::new(0xBA7C4);
    let n_pads = 10;
    let mut col = ConstraintCollector::new();
    let forms: Vec<Aff> = (0..5).map(|_| random_aff(&mut rng, n_pads, 4)).collect();
    for f in &forms {
        if !f.is_constant() {
            col.assert_zero(f, "random").unwrap();
        }
    }
    let chi = rng.f128();
    let claim = col.batch(chi);
    for w in claim.entries.windows(2) {
        assert!(w[0].0 < w[1].0);
    }
    // For any pad vector, ⟨λ,h⟩ − c* = Σ χ^i (⟨a_i,h⟩ − c_i).
    for _ in 0..10 {
        let pads = rng.f128_vec(n_pads);
        let lhs = claim
            .entries
            .iter()
            .fold(claim.target, |acc, &(i, a)| acc + a * pads[i.0]);
        let mut rhs = F128::ZERO;
        let mut power = F128::ONE;
        for c in col.constraints() {
            let d = c
                .terms
                .iter()
                .fold(c.rhs, |acc, &(i, a)| acc + a * pads[i.0]);
            rhs += power * d;
            power *= chi;
        }
        assert_eq!(lhs, rhs);
    }
    let dense = claim.to_dense(|i| 1000 + 2 * i.0);
    assert_eq!(dense.len(), claim.entries.len());
    for (d, e) in dense.iter().zip(&claim.entries) {
        assert_eq!(d.0, 1000 + 2 * e.0.0);
        assert_eq!(d.1, e.1);
    }
    // Appending keeps the order: the appended constraints get the next powers.
    let mut joined = ConstraintCollector::new();
    let mut second = ConstraintCollector::new();
    let (head, tail) = col.constraints().split_at(2);
    for c in head {
        joined
            .assert_zero(&Aff::from_terms(c.rhs, c.terms.clone()), c.label)
            .unwrap();
    }
    for c in tail {
        second
            .assert_zero(&Aff::from_terms(c.rhs, c.terms.clone()), c.label)
            .unwrap();
    }
    joined.append(second);
    assert_eq!(joined.batch(chi), claim);
}

#[test]
fn grinding_bit_counts() {
    assert_eq!(batching_grinding_bits(0), 0);
    assert_eq!(batching_grinding_bits(1), 1);
    assert_eq!(batching_grinding_bits(2), 2);
    assert_eq!(batching_grinding_bits(3), 2);
    assert_eq!(batching_grinding_bits(4), 3);
    assert_eq!(batching_grinding_bits(3000), 12);
    assert_eq!(triple_grinding_bits(0), 0);
    assert_eq!(triple_grinding_bits(1), 2);
    assert_eq!(triple_grinding_bits(120), 2);
}

// ---------------------------------------------------------------------------
// Products
// ---------------------------------------------------------------------------

#[test]
fn deferred_triples_linearize_products_of_padded_messages() {
    let mut rng = Rng::new(0x7219_1E5);
    let tape = PadTape::new(
        0,
        &[(PadChain::MAIN, 4), (PadChain::TRIPLES, 2 * TRIPLE_WORDS)],
    )
    .unwrap();
    let mut words = rng.f128_vec(tape.end());
    let mut sink = DeferredTriples::new(tape.cursor(PadChain::TRIPLES).unwrap());

    let (ma, mb) = (rng.f128(), rng.f128());
    let a = Aff::received(ma + words[0], PadIndex(0)).scale(F128::new(3, 0));
    let b = Aff::received(mb + words[1], PadIndex(1));
    let prod = sink.product(&a, &b, "a·b").unwrap();
    let slot = sink.slots()[0];
    assert_eq!((slot.h_a, slot.h_b), (PadIndex(0), PadIndex(1)));
    assert_eq!(
        [slot.p, slot.u, slot.v, slot.w0, slot.w1],
        [4, 5, 6, 7, 8].map(PadIndex),
        "triple words in the order p, u, v, w0, w1"
    );
    // With the honest p = h_a·h_b the form evaluates to the true product.
    words[slot.p.0] = words[0] * words[1];
    assert_eq!(
        prod.eval_words(&words),
        a.eval_words(&words) * b.eval_words(&words)
    );
    assert_eq!(prod.eval_words(&words), ma * F128::new(3, 0) * mb);
    // A wrong p changes the value.
    let mut bad = words.clone();
    bad[slot.p.0] += F128::ONE;
    assert_ne!(prod.eval_words(&bad), prod.eval_words(&words));

    // A constant factor needs no triple.
    let k = rng.f128();
    let scaled = sink.product(&Aff::constant(k), &b, "k·b").unwrap();
    assert_eq!(scaled, b.scale(k));
    assert_eq!(sink.slots().len(), 1);

    // Operands that are not single-pad forms are refused.
    let two = &a + &Aff::pad(PadIndex(2));
    assert_eq!(
        sink.product(&two, &b, "two pads"),
        Err(ZkError::NonlinearOperand("two pads"))
    );
    assert_eq!(
        sink.product(&a, &a, "square"),
        Err(ZkError::NonlinearOperand("square"))
    );
    assert_eq!(sink.slots().len(), 1);

    // The second triple fits, a third one exhausts the chain.
    let c = Aff::received(rng.f128(), PadIndex(2));
    let d = Aff::received(rng.f128(), PadIndex(3));
    sink.product(&c, &d, "c·d").unwrap();
    assert!(matches!(
        sink.product(&a, &d, "a·d"),
        Err(ZkError::TapeExhausted { .. })
    ));
    let slots = sink.into_slots();
    assert_eq!(slots.len(), 2);
    assert_eq!(slots[1].p, PadIndex(9));
}

#[test]
fn clear_products_multiply() {
    let mut rng = Rng::new(0xC1EA2);
    let (a, b) = (rng.f128(), rng.f128());
    assert_eq!(ClearProducts.product(&a, &b, "a·b").unwrap(), a * b);
}

// ---------------------------------------------------------------------------
// One verifier routine, two value types
// ---------------------------------------------------------------------------

/// A toy verifier in the shape of a sum-check over two variables of degree
/// one, with a final product test: messages `g_r(1)` per round, the
/// substitution `g_r(0) = claim − g_r(1)`, the update
/// `claim ← g_r(0) + r·(g_r(0) + g_r(1))`, and the end test
/// `claim = f·g` for two sent final values.
fn toy_verify<I, S, P>(
    inbox: &mut I,
    sink: &mut S,
    products: &mut P,
    sent: &[F128; 4],
    claim0: F128,
    challenges: &[F128; 2],
) -> Result<(), ZkError>
where
    I: MsgInbox,
    S: ConstraintSink<I::Value>,
    P: ProductSink<I::Value>,
{
    let mut claim = I::Value::from_public(claim0);
    for (r, &m) in challenges.iter().zip(&sent[..2]) {
        let g1 = inbox.receive(m)?;
        let g0 = claim.clone() + g1.clone();
        claim = g0.clone() + (g0 + g1) * *r;
    }
    let f = inbox.receive(sent[2])?;
    let g = inbox.receive(sent[3])?;
    let fg = products.product(&f, &g, "final product")?;
    sink.assert_eq(&claim, &fg, "final claim")
}

/// An honest prover for [`toy_verify`]: it picks the round messages and the
/// two final values freely and solves for the initial claim, so that the
/// clear verifier accepts.
fn toy_messages(rng: &mut Rng, challenges: &[F128; 2]) -> ([F128; 4], F128) {
    let f = rng.f128();
    let g = rng.f128();
    let g1_0 = rng.f128();
    let g1_1 = rng.f128();
    // Run the recurrence backwards from the final value f·g: pick the round
    // messages freely and solve for the initial claim.
    // claim_{r+1} = (claim_r + g1) + r·claim_r  ⇒  claim_r = (claim_{r+1} + g1)/(1 + r).
    let one = F128::ONE;
    let c2 = f * g;
    let c1 = (c2 + g1_1) * (one + challenges[1]).inv();
    let c0 = (c1 + g1_0) * (one + challenges[0]).inv();
    ([g1_0, g1_1, f, g], c0)
}

#[test]
fn one_verifier_runs_in_the_clear_and_on_padded_messages() {
    let mut rng = Rng::new(0x70_E7);
    for _ in 0..20 {
        let challenges = [rng.f128(), rng.f128()];
        let (msgs, claim0) = toy_messages(&mut rng, &challenges);

        // Clear run accepts; a corrupted message is rejected.
        assert!(
            toy_verify(
                &mut ClearInbox,
                &mut ClearChecks,
                &mut ClearProducts,
                &msgs,
                claim0,
                &challenges
            )
            .is_ok()
        );
        let mut bad = msgs;
        bad[0] += F128::ONE;
        assert!(
            toy_verify(
                &mut ClearInbox,
                &mut ClearChecks,
                &mut ClearProducts,
                &bad,
                claim0,
                &challenges
            )
            .is_err()
        );

        // Padded run: the prover pads with the free-region words; the
        // verifier records constraints that hold exactly for those words.
        let tape =
            PadTape::new(0, &[(PadChain::MAIN, 4), (PadChain::TRIPLES, TRIPLE_WORDS)]).unwrap();
        let mut words = rng.f128_vec(tape.end());
        let mut sent = msgs;
        tape.stream(PadChain::MAIN, &words)
            .unwrap()
            .pad_slice(&mut sent)
            .unwrap();
        let mut inbox = PaddedInbox::new(tape.cursor(PadChain::MAIN).unwrap());
        let mut col = ConstraintCollector::new();
        let mut triples = DeferredTriples::new(tape.cursor(PadChain::TRIPLES).unwrap());
        toy_verify(
            &mut inbox,
            &mut col,
            &mut triples,
            &sent,
            claim0,
            &challenges,
        )
        .unwrap();
        inbox.cursor().expect_consumed(4).unwrap();
        let slots = triples.into_slots();
        assert_eq!(slots.len(), 1);
        words[slots[0].p.0] = words[slots[0].h_a.0] * words[slots[0].h_b.0];
        assert_eq!(col.len(), 1);
        assert_eq!(col.first_violation(|i| words[i.0]), None);

        // A one-bit change of any sent message violates the constraint.
        for k in 0..4 {
            let mut tampered = sent;
            tampered[k] += F128::ONE;
            let mut inbox = PaddedInbox::new(tape.cursor(PadChain::MAIN).unwrap());
            let mut col = ConstraintCollector::new();
            let mut tr = DeferredTriples::new(tape.cursor(PadChain::TRIPLES).unwrap());
            toy_verify(
                &mut inbox,
                &mut col,
                &mut tr,
                &tampered,
                claim0,
                &challenges,
            )
            .unwrap();
            let _ = tr.into_slots();
            assert!(col.first_violation(|i| words[i.0]).is_some(), "message {k}");
        }
    }
}

// ---------------------------------------------------------------------------
// The zero-knowledge flag
// ---------------------------------------------------------------------------

mod flag {
    use serde::Serialize;

    use crate::{
        challenger::{Challenger, FsChallenger},
        field::F128,
        merkle::HashKind,
        pcs::{Commitment, PcsParams, ligerito::LigeritoProfile},
        r1cs::SparseBinaryMatrix,
        schedule::{Registry, TableClass, TableType},
        union::{UnionInstance, publics_digest},
    };

    fn ty(k_log: usize, useful_bits: usize) -> TableType {
        let stub = || SparseBinaryMatrix::new(0, 0, Vec::new());
        TableType {
            k_log,
            useful_bits,
            a_0: stub(),
            b_0: stub(),
            c_0: stub(),
            const_pin: None,
            class: TableClass::Boolean,
            io_schema: Vec::new(),
            zeroed_word_cols: Vec::new(),
        }
    }

    fn params(zk: bool) -> PcsParams {
        PcsParams {
            m: 14,
            log_inv_rate: 1,
            log_batch_size: 6,
            profile: LigeritoProfile::Fast,
            num_lanes: Some(3),
            merkle_hash: HashKind::Blake3,
            zk,
        }
    }

    fn commitment(zk: bool) -> Commitment {
        Commitment {
            cap: vec![[0x5C; 32], [0xA7; 32]],
            params: params(zk),
        }
    }

    /// The observations the union binding made before the flag existed.
    fn legacy_bind(ch: &mut FsChallenger, union: &UnionInstance<'_>, c: &Commitment) {
        ch.observe_label(b"flock-mixed-v1");
        ch.observe_bytes(&union.registry().digest());
        let counts: Vec<u8> = union
            .counts()
            .iter()
            .flat_map(|&n| (n as u64).to_le_bytes())
            .collect();
        ch.observe_bytes(&counts);
        ch.observe_bytes(c.cap.as_flattened());
    }

    #[test]
    fn binding_with_the_flag_off_is_the_legacy_binding() {
        let reg = Registry::new(vec![ty(10, 700), ty(9, 300)], 3);
        let union = UnionInstance::new(&reg, vec![5, 3]);
        let off = commitment(false);

        let mut a = FsChallenger::new(b"flock-test-v0");
        union.bind_statement(&mut a, &off);
        let mut b = FsChallenger::new(b"flock-test-v0");
        legacy_bind(&mut b, &union, &off);
        assert_eq!(a.sample_f128(), b.sample_f128());

        let public = [F128::new(1, 2), F128::new(3, 4)];
        let digest = [0x3D; 32];
        let mut a = FsChallenger::new(b"flock-test-v0");
        union.bind_statement_circuit(&mut a, &off, &digest, &public);
        let mut b = FsChallenger::new(b"flock-test-v0");
        legacy_bind(&mut b, &union, &off);
        b.observe_label(b"flock-circuit-stmt-v2");
        b.observe_bytes(&digest);
        b.observe_bytes(&publics_digest(&public));
        assert_eq!(a.sample_f128(), b.sample_f128());
    }

    /// In zero-knowledge mode the binding absorbs every commitment
    /// parameter and the instance's dense geometry; with the flag off none
    /// of them is absorbed (the clear transcript is unchanged).
    #[test]
    fn zk_binding_absorbs_the_commitment_geometry() {
        let reg = Registry::new(vec![ty(10, 700), ty(9, 300)], 3);
        let union = UnionInstance::new(&reg, vec![5, 3]);
        let sample = |u: &UnionInstance<'_>, p: &PcsParams| {
            let mut ch = FsChallenger::new(b"flock-test-v0");
            let c = Commitment {
                cap: vec![[0x5C; 32], [0xA7; 32]],
                params: p.clone(),
            };
            u.bind_statement(&mut ch, &c);
            ch.sample_f128()
        };
        let base = params(true);
        let honest = sample(&union, &base);
        let mut variants = Vec::new();
        for f in [
            |p: &mut PcsParams| p.m += 1,
            |p: &mut PcsParams| p.log_inv_rate += 1,
            |p: &mut PcsParams| p.log_batch_size -= 1,
            |p: &mut PcsParams| p.profile = LigeritoProfile::SecureZk,
            |p: &mut PcsParams| p.num_lanes = Some(4),
            |p: &mut PcsParams| p.num_lanes = None,
            |p: &mut PcsParams| p.merkle_hash = HashKind::Sha256,
        ] {
            let mut p = base.clone();
            f(&mut p);
            variants.push(p);
        }
        for p in &variants {
            assert_ne!(sample(&union, p), honest, "{p:?} must bind");
            let mut clear = p.clone();
            clear.zk = false;
            let mut clear_base = base.clone();
            clear_base.zk = false;
            // The clear binding absorbs none of the parameters.
            assert_eq!(sample(&union, &clear), sample(&union, &clear_base));
        }
        let mut full = union.clone();
        full.set_full_height_commit();
        assert_ne!(sample(&full, &base), honest, "the full-height flag must bind");
        let mut clear_base = base.clone();
        clear_base.zk = false;
        assert_eq!(sample(&full, &clear_base), sample(&union, &clear_base));
        // The geometry bytes carry the dense floor after the parameters.
        let g = union.zk_geometry_bytes(&base);
        assert_eq!(&g[..56], &base.canonical_bytes());
        assert_eq!(&g[56..64], &0u64.to_le_bytes());
        assert_eq!(&full.zk_geometry_bytes(&base)[64..], &1u64.to_le_bytes());
    }

    #[test]
    fn binding_absorbs_the_flag() {
        let reg = Registry::new(vec![ty(10, 700), ty(9, 300)], 3);
        let union = UnionInstance::new(&reg, vec![5, 3]);
        let sample = |zk: bool| {
            let mut ch = FsChallenger::new(b"flock-test-v0");
            union.bind_statement(&mut ch, &commitment(zk));
            ch.sample_f128()
        };
        assert_eq!(sample(true), sample(true), "deterministic");
        assert_ne!(sample(true), sample(false), "the mode must bind");

        let circuit = |zk: bool| {
            let mut ch = FsChallenger::new(b"flock-test-v0");
            union.bind_statement_circuit(&mut ch, &commitment(zk), &[7; 32], &[F128::ONE]);
            ch.sample_f128()
        };
        assert_ne!(
            circuit(true),
            circuit(false),
            "the mode must bind circuits too"
        );
    }

    /// The field layout of the parameters before the flag existed.
    #[derive(Serialize)]
    struct LegacyParams {
        m: usize,
        log_inv_rate: usize,
        log_batch_size: usize,
        profile: LigeritoProfile,
        num_lanes: Option<usize>,
        merkle_hash: HashKind,
    }

    #[test]
    fn flag_is_off_by_default_and_not_serialized() {
        let p = params(false);
        let legacy = LegacyParams {
            m: p.m,
            log_inv_rate: p.log_inv_rate,
            log_batch_size: p.log_batch_size,
            profile: p.profile,
            num_lanes: p.num_lanes,
            merkle_hash: p.merkle_hash,
        };
        let bytes = bincode::serialize(&legacy).unwrap();
        assert_eq!(bincode::serialize(&params(false)).unwrap(), bytes);
        assert_eq!(bincode::serialize(&params(true)).unwrap(), bytes);
        let back: PcsParams = bincode::deserialize(&bytes).unwrap();
        assert!(!back.zk, "a deserialized flag reads as off");
        assert_eq!(back, params(false));
        // The parameter equality a verifier applies sees the flag, so a
        // deserialized commitment fails a verifier that expects zero knowledge.
        assert_ne!(back, params(true));
        // Default for the field type (used by serde) is off.
        assert!(!bool::default());
    }
}
