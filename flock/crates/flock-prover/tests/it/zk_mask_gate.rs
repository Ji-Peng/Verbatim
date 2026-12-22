//! The mask table blinds the wiring and bus grand-product roots.
//!
//! The application here is a chain of relay rows (`out = in`, each row's
//! `in` wired to the previous row's `out`, the first `in` a private input)
//! with a bus that sends every `in` and receives every `out`. The circuit
//! prunes unwired words. Most tests run the wiring argument alone on a
//! hand-built committed buffer, with coins that ignore the transcript, so
//! that the roots can be compared across witnesses and mask draws; one test
//! proves and verifies the whole statement at the smallest committed size.
//!
//! What is checked:
//! - one witness, fresh mask rows each time: both roots take a new value
//!   every time, and every proof verifies;
//! - two different witnesses: mask rows can be chosen so that both roots
//!   coincide (the roots carry no information about the witness);
//! - without the table, or with its wiring word pruned, the root is a
//!   function of the witness;
//! - one column feeding both products makes the two roots affinely related;
//!   two distinct columns do not;
//! - the blinding never repairs an unbalanced bus;
//! - the whole statement proves and verifies, and the circuit keeps exactly
//!   the wiring word in the wiring product;
//! - the bit-mask words pass the ring-switching rank test at random claim
//!   points with the protocol's fixed coordinates, one class of them never
//!   does, and they can be chosen so that two witnesses give the same
//!   `s_hat_v` (the vectors carry no information about the witness);
//! - the restart loop draws fresh rows until the rank test passes.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::OnceLock,
    time::Instant,
};

use flock_core::{
    challenger::RandomChallenger,
    circuit::{
        CellSlot, Circuit, WiringError,
        builder::{CircuitShape, GateType, ShapeBuilder, SlotId, SlotWitness},
        bus::{BusDirection, BusTerm},
        prove_wiring, verify_wiring,
    },
    field::F128,
    lincheck::{QuirkyPoint, SkipPoint},
    pcs::{
        PcsParams,
        ligerito::{LevelZeroZkRestart, LigeritoProfile, embedded_initial_k_or_default},
    },
    product_gkr::ProductGkrError,
    r1cs::{BlockR1cs, SparseBinaryMatrix, WitnessLayout},
    test_rng::Rng,
    zerocheck::K_SKIP,
    zk::{
        ZkRandomness, ZkStream,
        rank::{
            FULL_RANK, bit_mask_rank, check_bit_mask_rank, claim_value_from_s_hat_v,
            mask_bit_flips, zerocheck_r_outer_len, zerocheck_r_rest,
        },
    },
};
use flock_prover::{
    challenger::FsChallenger,
    lincheck::LincheckCircuit,
    prover::{UnionSlotProverInput, prove_fast_ligerito_union_circuit},
    schedule::{IoWord, TableType},
    union::UnionInstance,
    verifier::verify_ligerito_union_circuit,
    zk::{
        DEFAULT_MAX_ATTEMPTS, MaskGate, MaskRow, MaskTable, RestartCause, bit_mask_words,
        check_boolean_claims, prove_with_mask_restart,
    },
};
use rayon::prelude::*;

const DOMAIN: &[u8] = b"flock-zk-mask-gate-v0";
const COINS: u64 = 0x3A5C_C015;

// ---------------------------------------------------------------------------
// The application: a relay chain on a bus.
// ---------------------------------------------------------------------------

/// `out = in · pin`: word 0 `in`, word 1 `out`, bit 256 the pin.
struct RelayGate {
    nu: usize,
}

impl RelayGate {
    const K_LOG: usize = 9;
    const IN: usize = 0;
    const OUT: usize = 128;
    const PIN: usize = 256;
    const USEFUL_BITS: usize = 257;
    /// Io-schema indices.
    const IN_IO: usize = 0;
    const OUT_IO: usize = 1;

    fn r1cs(nu: usize) -> BlockR1cs {
        let k = 1usize << Self::K_LOG;
        let mut a: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut b: Vec<Vec<usize>> = vec![Vec::new(); k];
        for j in 0..128 {
            a[Self::IN + j] = vec![Self::IN + j];
            b[Self::IN + j] = vec![Self::PIN];
            a[Self::OUT + j] = vec![Self::IN + j];
            b[Self::OUT + j] = vec![Self::PIN];
        }
        a[Self::PIN] = vec![Self::PIN];
        b[Self::PIN] = vec![Self::PIN];
        let id: Vec<Vec<usize>> = (0..k).map(|i| vec![i]).collect();
        let m = |rows| SparseBinaryMatrix::new(k, k, rows);
        BlockR1cs {
            m: nu + Self::K_LOG,
            k_log: Self::K_LOG,
            k_skip: K_SKIP,
            useful_bits: Self::USEFUL_BITS,
            a_0: m(a),
            b_0: m(b),
            c_0: m(id),
            layout: WitnessLayout::BatchMajor,
            const_pin: Some(Self::PIN),
            digest_cache: OnceLock::new(),
            csc_cache: OnceLock::new(),
        }
    }

    /// `(z, a, b, stripe)` of the slot, BatchMajor, dummy rows zero.
    fn witness(rows: &[F128], nu: usize) -> (Vec<F128>, Vec<F128>, Vec<F128>, Vec<u8>) {
        let words = 1usize << (Self::K_LOG - 7);
        let len = words << nu;
        let (mut z, mut a, mut b) = (
            vec![F128::ZERO; len],
            vec![F128::ZERO; len],
            vec![F128::ZERO; len],
        );
        let ones = F128::new(u64::MAX, u64::MAX);
        for (j, &x) in rows.iter().enumerate() {
            let at = |w: usize| (w << nu) + j;
            z[at(0)] = x;
            z[at(1)] = x;
            z[at(2)] = F128::ONE;
            a[at(0)] = x;
            a[at(1)] = x;
            a[at(2)] = F128::ONE;
            b[at(0)] = ones;
            b[at(1)] = ones;
            b[at(2)] = F128::ONE;
        }
        let k = 1usize << Self::K_LOG;
        let mut stripe = vec![0u8; (1usize << nu) / 8 * k];
        for (j, &x) in rows.iter().enumerate() {
            let (g, r) = (j / 8, j % 8);
            for c in 0..Self::USEFUL_BITS {
                let bit = match c {
                    c if c < 256 => {
                        let i = c % 128;
                        (if i < 64 { x.lo >> i } else { x.hi >> (i - 64) }) & 1
                    }
                    _ => 1,
                };
                stripe[g * k + c] |= (bit as u8) << r;
            }
        }
        (z, a, b, stripe)
    }
}

impl GateType for RelayGate {
    type Row = F128;
    type Hint = ();

    fn table(&self) -> TableType {
        TableType::from_block_r1cs(&Self::r1cs(self.nu))
            .with_io_schema(vec![IoWord::input(0), IoWord::output(1)])
    }

    fn eval(&self, inputs: &[F128], _hint: &(), outputs: &mut Vec<F128>) -> F128 {
        outputs.push(inputs[0]);
        inputs[0]
    }

    fn witness(&self, _rows: &[F128], _nu: usize) -> SlotWitness {
        SlotWitness::DeferredToRows
    }
}

/// How the mask table enters the circuit.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mask {
    /// No mask table.
    None,
    /// [`MaskTable::add`] plus bus blinding: distinct columns, wiring word
    /// kept.
    Blinded,
    /// The mask gate with its bus ports but without keeping the wiring word,
    /// so pruning drops it.
    Unkept,
    /// One column for both roles: the wiring word is kept and the bus ports
    /// read it too.
    Shared,
}

struct App {
    shape: CircuitShape,
    relay: SlotId,
    mask_slot: Option<SlotId>,
    table: Option<MaskTable>,
    relay_r1cs: BlockR1cs,
    nu: usize,
    n_relay: usize,
}

fn build_app(nu: usize, n_relay: usize, mask: Mask, mask_rows: usize) -> App {
    let mut b = ShapeBuilder::new(nu);
    let relay = b.slot(RelayGate { nu });
    let mut w = b.input();
    for _ in 0..n_relay {
        w = b.gate(relay, &[w])[0];
    }
    b.bus_port(
        relay,
        BusDirection::Send,
        vec![BusTerm::word(RelayGate::IN_IO)],
    );
    b.bus_port(
        relay,
        BusDirection::Recv,
        vec![BusTerm::word(RelayGate::OUT_IO)],
    );
    let (mut table, mut mask_slot) = (None, None);
    match mask {
        Mask::None => {}
        Mask::Blinded => {
            let mut t = MaskTable::add(&mut b, nu, mask_rows);
            t.add_bus_blinding(&mut b, 1);
            mask_slot = Some(t.slot());
            table = Some(t);
        }
        Mask::Unkept | Mask::Shared => {
            let s = b.slot(MaskGate::new(nu));
            for _ in 0..mask_rows {
                b.gate(s, &[]);
            }
            let io = if mask == Mask::Shared {
                b.keep_in_wiring(s, MaskGate::WIRING_IO);
                MaskGate::WIRING_IO
            } else {
                MaskGate::BUS_IO
            };
            b.bus_port(s, BusDirection::Send, vec![BusTerm::word(io)]);
            b.bus_port(s, BusDirection::Recv, vec![BusTerm::word(io)]);
            mask_slot = Some(s);
        }
    }
    b.prune_unwired();
    App {
        shape: b.finish().expect("a valid circuit"),
        relay,
        mask_slot,
        table,
        relay_r1cs: RelayGate::r1cs(nu),
        nu,
        n_relay,
    }
}

impl App {
    /// The gate cell-slot of word column `word_col` of declared slot `s`.
    fn iota(&self, s: SlotId, word_col: usize) -> usize {
        let ty = self.shape.registry_slot(s);
        let cells = self.shape.circuit.cells();
        (0..cells.num_gate_slots())
            .find(|&i| {
                matches!(cells.slots()[i], CellSlot::Gate { ty: t, word }
                    if t == ty && word.word_col == word_col)
            })
            .expect("an io word of the slot")
    }

    /// The relay rows for private input `x`.
    fn relay_rows(&self, x: F128) -> Vec<F128> {
        let w = self.shape.run(&[x], &[]);
        assert!(w.public.is_empty());
        w.rows::<RelayGate>(self.relay).to_vec()
    }

    /// The padded buffer the wiring argument reads: the relay's `in`/`out`
    /// words and the mask table's two blinding words.
    fn packed(&self, x: F128, mask: &[MaskRow]) -> Vec<F128> {
        let cells = self.shape.circuit.cells();
        let mut packed = vec![F128::ZERO; 1usize << (self.shape.registry.m_total() - 7)];
        let (i_in, i_out) = (self.iota(self.relay, 0), self.iota(self.relay, 1));
        for (j, &v) in self.relay_rows(x).iter().enumerate() {
            packed[cells.gate_word_addr(i_in, j)] = v;
            packed[cells.gate_word_addr(i_out, j)] = v;
        }
        if let Some(s) = self.mask_slot {
            let (i_w, i_b) = (
                self.iota(s, MaskGate::WIRING_WORD),
                self.iota(s, MaskGate::BUS_WORD),
            );
            for (j, row) in mask.iter().enumerate() {
                packed[cells.gate_word_addr(i_w, j)] = row.wiring();
                packed[cells.gate_word_addr(i_b, j)] = row.bus();
            }
        }
        packed
    }

    /// Prove the wiring (and bus) on `packed` with fixed coins; return the
    /// two roots and whether the proof verifies under the same coins.
    fn roots(&self, packed: &[F128]) -> (F128, F128, Result<(), WiringError>) {
        let circuit: &Circuit = &self.shape.circuit;
        let (proof, _) = prove_wiring(circuit, packed, &[], &mut RandomChallenger::new(COINS));
        assert_eq!(proof.gkr.top_lhs, proof.gkr.top_rhs);
        let bus = proof.bus.as_ref().expect("the circuit has a bus");
        let verified =
            verify_wiring(circuit, &[], &proof, &mut RandomChallenger::new(COINS)).map(|_| ());
        (proof.gkr.top_lhs, bus.gkr.top_lhs, verified)
    }
}

fn mask_rows(n: usize, rng: &mut Rng) -> Vec<MaskRow> {
    (0..n)
        .map(|_| MaskRow::sample(&mut || rng.f128()))
        .collect()
}

fn key(v: F128) -> (u64, u64) {
    (v.lo, v.hi)
}

// ---------------------------------------------------------------------------
// Root tests (wiring argument alone).
// ---------------------------------------------------------------------------

/// One witness, fixed coins, 10^4 fresh mask draws: both roots take 10^4
/// distinct values and every proof verifies.
#[test]
fn roots_take_a_new_value_for_every_mask_draw() {
    let (nu, n_relay, rows) = (7, 5, MaskGate::DEFAULT_ROWS);
    let app = build_app(nu, n_relay, Mask::Blinded, rows);
    let x = F128::new(0x1234, 0x5678);
    let mut rng = Rng::new(0x3A5C_0101);
    const DRAWS: usize = 10_000;
    let (mut wiring, mut bus) = (HashSet::new(), HashSet::new());
    for i in 0..DRAWS {
        let (w, b, ok) = app.roots(&app.packed(x, &mask_rows(rows, &mut rng)));
        if i % 100 == 0 {
            ok.expect("a blinded proof verifies");
        }
        wiring.insert(key(w));
        bus.insert(key(b));
    }
    assert_eq!(wiring.len(), DRAWS, "a wiring root repeated");
    assert_eq!(bus.len(), DRAWS, "a bus root repeated");
}

/// Coupling: for two different witnesses under the same coins, mask rows
/// exist that make both roots equal. They are found by moving one wiring
/// word and one bus word: each root is affine in each of its blinding words,
/// so two evaluations give the line and the target fixes the word.
#[test]
fn coupled_masks_make_the_roots_of_two_witnesses_equal() {
    let (nu, n_relay, rows) = (7, 5, MaskGate::DEFAULT_ROWS);
    let app = build_app(nu, n_relay, Mask::Blinded, rows);
    let (x1, x2) = (F128::new(11, 0), F128::new(0, 22));
    let mut rng = Rng::new(0x3A5C_0102);
    let m1 = mask_rows(rows, &mut rng);
    let (w1, b1, ok) = app.roots(&app.packed(x1, &m1));
    ok.expect("verifies");

    let mut m2 = mask_rows(rows, &mut rng);
    let (w2, b2, _) = app.roots(&app.packed(x2, &m2));
    assert_ne!((w1, b1), (w2, b2));

    // The bus root is affine in row 0's bus word (and does not read the
    // wiring word).
    let bus_at = |m: &mut Vec<MaskRow>, v: F128| {
        m[0].set_bus(v);
        app.roots(&app.packed(x2, m)).1
    };
    let c = bus_at(&mut m2, F128::ZERO);
    let k = bus_at(&mut m2, F128::ONE) + c;
    m2[0].set_bus((b1 + c) * k.inv());
    // Then the wiring root, affine in row 0's wiring word.
    let wiring_at = |m: &mut Vec<MaskRow>, v: F128| {
        m[0].set_wiring(v);
        app.roots(&app.packed(x2, m)).0
    };
    let c = wiring_at(&mut m2, F128::ZERO);
    let k = wiring_at(&mut m2, F128::ONE) + c;
    m2[0].set_wiring((w1 + c) * k.inv());

    let (w2, b2, ok) = app.roots(&app.packed(x2, &m2));
    ok.expect("the coupled proof verifies");
    assert_eq!(w2, w1, "coupled wiring roots differ");
    assert_eq!(b2, b1, "coupled bus roots differ");
    assert_ne!(app.relay_rows(x1), app.relay_rows(x2));
}

/// Without blinding the roots are functions of the witness: no table, or a
/// table whose wiring word pruning drops. Two witnesses give different
/// roots, and one witness gives the same wiring root whatever the mask rows.
#[test]
fn without_blinding_the_roots_follow_the_witness() {
    let (nu, n_relay, rows) = (7, 5, MaskGate::DEFAULT_ROWS);
    let (x1, x2) = (F128::new(11, 0), F128::new(0, 22));

    let plain = build_app(nu, n_relay, Mask::None, rows);
    let (w1, b1, ok) = plain.roots(&plain.packed(x1, &[]));
    ok.expect("verifies");
    let (w2, b2, _) = plain.roots(&plain.packed(x2, &[]));
    assert_ne!(w1, w2, "two witnesses, one wiring root");
    assert_ne!(b1, b2, "two witnesses, one bus root");
    assert_eq!(plain.roots(&plain.packed(x1, &[])).0, w1);

    // The keep-list is what holds the wiring word in: without it pruning
    // drops the column, and the wiring root stops moving with the mask.
    let unkept = build_app(nu, n_relay, Mask::Unkept, rows);
    let mask_slot = unkept.mask_slot.unwrap();
    let gathered = unkept.shape.circuit.gathered_slots();
    assert!(!gathered.contains(&unkept.iota(mask_slot, MaskGate::WIRING_WORD)));
    let mut rng = Rng::new(0x3A5C_0103);
    let (mut wiring, mut bus) = (HashSet::new(), HashSet::new());
    for _ in 0..50 {
        let (w, b, ok) = unkept.roots(&unkept.packed(x1, &mask_rows(rows, &mut rng)));
        ok.expect("verifies");
        wiring.insert(key(w));
        bus.insert(key(b));
    }
    assert_eq!(
        wiring.len(),
        1,
        "an unkept wiring word still moved the root"
    );
    assert_eq!(bus.len(), 50);
}

/// One column for both roles: with one live row, the bus root is a fixed
/// affine function of the wiring root, so any three draws are collinear.
/// With distinct columns they are not.
#[test]
fn a_shared_blinding_column_correlates_the_roots() {
    let (nu, n_relay) = (7, 5);
    let x = F128::new(0xAB, 0xCD);
    let collinear = |app: &App, rng: &mut Rng| {
        let p: Vec<(F128, F128)> = (0..3)
            .map(|_| {
                let (w, b, ok) = app.roots(&app.packed(x, &mask_rows(1, rng)));
                ok.expect("verifies");
                (w, b)
            })
            .collect();
        (p[1].1 + p[0].1) * (p[2].0 + p[0].0) == (p[2].1 + p[0].1) * (p[1].0 + p[0].0)
    };
    let mut rng = Rng::new(0x3A5C_0104);
    let shared = build_app(nu, n_relay, Mask::Shared, 1);
    let distinct = build_app(nu, n_relay, Mask::Blinded, 1);
    for _ in 0..20 {
        assert!(
            collinear(&shared, &mut rng),
            "shared column: roots not related"
        );
        assert!(
            !collinear(&distinct, &mut rng),
            "distinct columns: roots related"
        );
    }
}

/// The blinding rows add the same tuples to both sides of the bus, so an
/// unbalanced application bus stays unbalanced whatever the mask holds.
#[test]
fn blinding_does_not_repair_an_unbalanced_bus() {
    let (nu, n_relay, rows) = (7, 5, MaskGate::DEFAULT_ROWS);
    let app = build_app(nu, n_relay, Mask::Blinded, rows);
    let x = F128::new(5, 6);
    let mut rng = Rng::new(0x3A5C_0105);
    let last_out = app
        .shape
        .circuit
        .cells()
        .gate_word_addr(app.iota(app.relay, 1), app.n_relay - 1);
    for _ in 0..10 {
        let mut packed = app.packed(x, &mask_rows(rows, &mut rng));
        packed[last_out] += F128::ONE; // unwired: only the bus sees it
        assert_eq!(
            app.roots(&packed).2,
            Err(WiringError::BusGkr(ProductGkrError::ProductMismatch))
        );
    }
}

// ---------------------------------------------------------------------------
// The whole statement.
// ---------------------------------------------------------------------------

/// The relay chain with the mask table proves and verifies at the smallest
/// committed size, the table's committed words are the rows it was given
/// (the bus root moves with them), and the circuit keeps the wiring word in
/// the wiring product while pruning drops the bus word.
#[test]
fn mask_table_full_proof_roundtrip() {
    let (nu, n_relay) = (10, 40);
    let app = build_app(nu, n_relay, Mask::Blinded, MaskGate::DEFAULT_ROWS);
    let table = app.table.as_ref().unwrap();
    let shape = &app.shape;
    let gathered = shape.circuit.gathered_slots();
    assert!(gathered.contains(&table.wiring_cell_slot(shape)));
    assert!(!gathered.contains(&table.bus_cell_slot(shape)));
    assert_eq!(
        table.wiring_cell_slot(shape),
        app.iota(table.slot(), MaskGate::WIRING_WORD)
    );
    let plain = build_app(nu, n_relay, Mask::None, 0);
    assert_ne!(shape.circuit.digest(), plain.shape.circuit.digest());
    assert_eq!(table.bit_mask_classes(shape, &app.union()).len(), 13 * 2);

    let x = F128::new(0xFACE, 0xF00D);
    let relay_rows = app.relay_rows(x);
    let rows = table.rows_from(&ZkRandomness::from_seed([0x5E; 32]));
    let union = app.union();
    assert_eq!(union.dense_m(), 22, "smallest committed size");
    let pcs_params = pcs_params(&union);
    let lc_mask: &dyn LincheckCircuit = table.lincheck_circuit();
    let lc_relay: &dyn LincheckCircuit = app.relay_r1cs.csc_lincheck_circuit();
    let mut lincheck = [lc_relay; 2];
    lincheck[shape.registry_slot(table.slot())] = lc_mask;
    lincheck[shape.registry_slot(app.relay)] = lc_relay;

    let prove = |rows: &[MaskRow]| {
        let mut slots: Vec<Option<UnionSlotProverInput<'_>>> = vec![None, None];
        slots[shape.registry_slot(table.slot())] = Some(table.slot_input(rows));
        slots[shape.registry_slot(app.relay)] = Some(UnionSlotProverInput::new(
            RelayGate::witness(&relay_rows, app.nu),
            lc_relay,
        ));
        prove_fast_ligerito_union_circuit(
            &union,
            &shape.circuit,
            &[],
            &pcs_params,
            slots.into_iter().map(Option::unwrap).collect(),
            Vec::new(),
            &mut FsChallenger::new(DOMAIN),
        )
    };
    let fs = || FsChallenger::new(DOMAIN);
    let (proof, commitment, _) = prove(&rows);
    verify_ligerito_union_circuit(
        &union,
        &shape.circuit,
        &[],
        &lincheck,
        &commitment,
        &proof,
        &pcs_params,
        &mut fs(),
    )
    .expect("a circuit with the mask table verifies");

    // Other rows: another commitment, another bus root, still a valid proof.
    let rows2 = table.rows_from(&ZkRandomness::from_seed([0x5F; 32]));
    let (proof2, commitment2, _) = prove(&rows2);
    assert_ne!(commitment.cap, commitment2.cap);
    let root =
        |p: &flock_core::proof::R1csProofCircuitMerged| p.wiring.bus.as_ref().unwrap().gkr.top_lhs;
    assert_ne!(root(&proof), root(&proof2));
    verify_ligerito_union_circuit(
        &union,
        &shape.circuit,
        &[],
        &lincheck,
        &commitment2,
        &proof2,
        &pcs_params,
        &mut fs(),
    )
    .expect("verifies");
    // The proof does not verify against the other rows' commitment.
    assert!(
        verify_ligerito_union_circuit(
            &union,
            &shape.circuit,
            &[],
            &lincheck,
            &commitment2,
            &proof,
            &pcs_params,
            &mut fs(),
        )
        .is_err()
    );
}

impl App {
    fn union(&self) -> UnionInstance<'_> {
        UnionInstance::new(&self.shape.registry, self.shape.counts.clone())
    }
}

fn pcs_params(union: &UnionInstance<'_>) -> PcsParams {
    let log_batch_size = embedded_initial_k_or_default(union.dense_m(), LigeritoProfile::Fast);
    PcsParams {
        m: union.dense_m(),
        log_inv_rate: 1,
        log_batch_size,
        profile: LigeritoProfile::Fast,
        num_lanes: union.commit_lanes(log_batch_size),
        merkle_hash: Default::default(),
        zk: false,
    }
}

// ---------------------------------------------------------------------------
// Bit masks: the rank test behind uniform `s_hat_v`.
// ---------------------------------------------------------------------------

/// Claim points distributed as in a proof over `union`: the C point from the
/// zerocheck's eq point (seven protocol constants, then uniform coordinates),
/// the AB point from uniform zerocheck round challenges (its row part) and
/// uniform lincheck challenges (its column part). Built with the union's own
/// point constructors, so the address mapping is the protocol's.
fn sample_claim_points(union: &UnionInstance<'_>, rng: &mut Rng) -> (QuirkyPoint, QuirkyPoint) {
    let m_bool = union.m_bool();
    let mlv = rng.f128_vec(m_bool - K_SKIP);
    let x_ab = union.x_ab_from_multilinear_values(SkipPoint::Phi8(rng.f128()), &mlv);
    let r_inner_rest = rng.f128_vec(1 + union.boolean_col_log());
    let ab = union.ab_claim_point(SkipPoint::Phi8(rng.f128()), &r_inner_rest, &x_ab.x_outer);
    let r_rest = zerocheck_r_rest(&rng.f128_vec(zerocheck_r_outer_len(m_bool)));
    let c = union.c_claim_point(SkipPoint::Phi8(rng.f128()), &r_rest);
    (ab, c)
}

/// Rank statistics of `words` over `samples` independent claim-point draws:
/// the number of draws below full rank, and histograms of the full rank and
/// of the C-side rank. Parallel over chunks with independent generators.
struct RankStats {
    samples: usize,
    failures: usize,
    rank: BTreeMap<usize, usize>,
    c_rank: BTreeMap<usize, usize>,
    ab_rank: BTreeMap<usize, usize>,
}

fn rank_stats(union: &UnionInstance<'_>, words: &[usize], samples: usize, seed: u64) -> RankStats {
    rank_stats_with(union, words, samples, seed, true)
}

/// [`rank_stats`]; without `halves` only the prover's test runs (the two
/// half-rank histograms stay empty), which is four times cheaper.
fn rank_stats_with(
    union: &UnionInstance<'_>,
    words: &[usize],
    samples: usize,
    seed: u64,
    halves: bool,
) -> RankStats {
    const CHUNK: usize = 1000;
    let chunks: Vec<_> = (0..samples.div_ceil(CHUNK))
        .into_par_iter()
        .map(|ci| {
            let mut rng = Rng::new(seed ^ (ci as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut s = RankStats {
                samples: 0,
                failures: 0,
                rank: BTreeMap::new(),
                c_rank: BTreeMap::new(),
                ab_rank: BTreeMap::new(),
            };
            for _ in 0..CHUNK.min(samples - ci * CHUNK) {
                let (ab, c) = sample_claim_points(union, &mut rng);
                s.samples += 1;
                if !halves {
                    let rank =
                        check_bit_mask_rank(&ab, &c, words).map_or_else(|e| e.rank, |()| FULL_RANK);
                    s.failures += usize::from(rank != FULL_RANK);
                    *s.rank.entry(rank).or_default() += 1;
                    continue;
                }
                let r = bit_mask_rank(&ab, &c, words);
                // The prover's test agrees with the diagnostic.
                assert_eq!(check_bit_mask_rank(&ab, &c, words).is_ok(), r.is_full());
                s.failures += usize::from(!r.is_full());
                *s.rank.entry(r.rank).or_default() += 1;
                *s.c_rank.entry(r.c_rank).or_default() += 1;
                *s.ab_rank.entry(r.ab_rank).or_default() += 1;
            }
            s
        })
        .collect();
    let mut out = RankStats {
        samples: 0,
        failures: 0,
        rank: BTreeMap::new(),
        c_rank: BTreeMap::new(),
        ab_rank: BTreeMap::new(),
    };
    for s in chunks {
        out.samples += s.samples;
        out.failures += s.failures;
        for (k, v) in s.rank {
            *out.rank.entry(k).or_default() += v;
        }
        for (k, v) in s.c_rank {
            *out.c_rank.entry(k).or_default() += v;
        }
        for (k, v) in s.ab_rank {
            *out.ab_rank.entry(k).or_default() += v;
        }
    }
    out
}

/// Number of claim-point draws for the statistics tests; `FLOCK_RANK_SAMPLES`
/// overrides it.
fn rank_samples(default: usize) -> usize {
    std::env::var("FLOCK_RANK_SAMPLES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

/// The placement of the mask table: 13 bit-mask columns × 2 blocks of 64
/// rows = 26 classes of 64 words. Over 10^5 draws of the claim points at the
/// smallest instance the rank is always 256. One class of the same table
/// (64 words that differ only in the six fixed C coordinates) never reaches
/// it: its C-side rank is that of the fixed space, at most 64.
#[test]
fn bit_mask_rank_statistics_for_the_placement() {
    let app = build_app(7, 5, Mask::Blinded, MaskGate::DEFAULT_ROWS);
    let table = app.table.as_ref().unwrap();
    let union = app.union();
    let classes = table.bit_mask_classes(&app.shape, &union);
    assert_eq!(classes.len(), 26);
    assert!(classes.iter().all(|c| c.len() == 64));
    let words = bit_mask_words(table, &app.shape, &union);
    assert_eq!(words.len(), 1664);

    let n = rank_samples(100_000);
    let t = Instant::now();
    let s = rank_stats(&union, &words, n, 0xB17_0001);
    eprintln!(
        "placement (26 classes, M_bool = {}): {} / {} below full rank, {:.1} µs per draw (parallel)",
        union.m_bool(),
        s.failures,
        s.samples,
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
    assert_eq!(s.failures, 0, "rank histogram {:?}", s.rank);
    assert_eq!(s.c_rank.keys().copied().collect::<Vec<_>>(), vec![128]);
    assert_eq!(s.ab_rank.keys().copied().collect::<Vec<_>>(), vec![128]);

    let one = rank_stats(&union, &classes[0], n, 0xB17_0002);
    eprintln!(
        "one class: rank {:?}, C-side rank {:?}",
        one.rank, one.c_rank
    );
    assert_eq!(one.failures, one.samples, "one class must always fail");
    // The fixed space has dimension exactly 64 (one class's C half is that
    // space times a non-zero scalar), which the failure bound uses.
    assert_eq!(one.c_rank.keys().copied().collect::<Vec<_>>(), vec![64]);
}

/// Single-draw timing of the prover's test (one thread), for the cost
/// report.
#[test]
fn bit_mask_rank_test_cost() {
    let app = build_app(7, 5, Mask::Blinded, MaskGate::DEFAULT_ROWS);
    let union = app.union();
    let words = bit_mask_words(app.table.as_ref().unwrap(), &app.shape, &union);
    let mut rng = Rng::new(0xB17_0003);
    let pts: Vec<_> = (0..200)
        .map(|_| sample_claim_points(&union, &mut rng))
        .collect();
    let t = Instant::now();
    for (ab, c) in &pts {
        check_bit_mask_rank(ab, c, &words).expect("full rank");
    }
    eprintln!(
        "check_bit_mask_rank: {:.1} µs per call (one thread)",
        t.elapsed().as_secs_f64() * 1e6 / pts.len() as f64
    );
}

/// The measurement behind the restart-rate statement: the placement at three
/// address-space sizes, the failure rate as a function of the number of
/// classes, the dimension of the fixed C-side space and the deficiency of two
/// classes that differ only in row bit 6. Long; run with `--ignored
/// --nocapture` (`FLOCK_RANK_SAMPLES` sets the draws per size).
#[test]
#[ignore = "measurement; run explicitly"]
fn bit_mask_rank_measurement() {
    let n = rank_samples(1_000_000);
    for nu in [7usize, 12, 16] {
        let app = build_app(nu, 5, Mask::Blinded, MaskGate::DEFAULT_ROWS);
        let union = app.union();
        let words = bit_mask_words(app.table.as_ref().unwrap(), &app.shape, &union);
        let t = Instant::now();
        let s = rank_stats_with(&union, &words, n, 0xB17_1000 + nu as u64, false);
        eprintln!(
            "nu = {nu:2}, M_bool = {:2}, M = {:2}: {} / {} draws below rank 256 (ranks {:?}) in {:.1} s",
            union.m_bool(),
            union.m_total(),
            s.failures,
            s.samples,
            s.rank,
            t.elapsed().as_secs_f64()
        );
    }

    let app = build_app(7, 5, Mask::Blinded, MaskGate::DEFAULT_ROWS);
    let union = app.union();
    let classes = app
        .table
        .as_ref()
        .unwrap()
        .bit_mask_classes(&app.shape, &union);
    // Classes in table order: (column 3, rows 0–63), (column 3, rows 64–127),
    // (column 4, rows 0–63), ...
    let n_curve = rank_samples(1_000_000).min(1_000_000);
    for k in [1usize, 2, 3, 4, 5, 6, 7, 8] {
        let words: Vec<usize> = classes[..k].concat();
        let s = rank_stats(&union, &words, n_curve, 0xB17_2000 + k as u64);
        eprintln!(
            "first {k} classes: {} / {} below rank 256; ranks {:?}; C-side {:?}",
            s.failures, s.samples, s.rank, s.c_rank
        );
    }
    // Same column, both row blocks: the C side is V + t·V for one random t.
    let pair: Vec<usize> = classes[..2].concat();
    let s = rank_stats(&union, &pair, n_curve, 0xB17_3000);
    let hist: HashMap<usize, usize> = s.c_rank.iter().map(|(&r, &c)| (128 - r, c)).collect();
    let mut hist: Vec<_> = hist.into_iter().collect();
    hist.sort();
    eprintln!("two classes of one column: C-side deficiency 128 − rank histogram {hist:?}");
    // One class: the C side is the fixed space V (up to a scalar).
    let one = rank_stats(&union, &classes[0], 1000, 0xB17_4000);
    eprintln!("dim V (C-side rank of one class): {:?}", one.c_rank);
}

/// Coupling on `s_hat_v` (fixed coins, so both runs see the same claim
/// points): two witnesses with the same mask rows give different `s_hat_v`;
/// flipping the bits that [`mask_bit_flips`] selects in the second run's
/// bit-mask words makes both vectors bit-identical to the first run's, and
/// the coupled proof still verifies. This also checks, end to end, that the
/// rank matrix uses the same addresses and coordinates as the prover's ring
/// switching.
#[test]
fn coupled_bit_masks_make_s_hat_v_of_two_witnesses_equal() {
    let (nu, n_relay) = (10, 40);
    let app = build_app(nu, n_relay, Mask::Blinded, MaskGate::DEFAULT_ROWS);
    let table = app.table.as_ref().unwrap();
    let shape = &app.shape;
    let union = app.union();
    let pcs_params = pcs_params(&union);
    let lc_mask: &dyn LincheckCircuit = table.lincheck_circuit();
    let lc_relay: &dyn LincheckCircuit = app.relay_r1cs.csc_lincheck_circuit();
    let mut lincheck = [lc_relay; 2];
    lincheck[shape.registry_slot(table.slot())] = lc_mask;
    let words = bit_mask_words(table, shape, &union);
    // Padded address -> (column, row) of the mask table.
    let mut at: HashMap<usize, (usize, usize)> = HashMap::new();
    for col in MaskGate::BIT_MASK_WORDS {
        for row in 0..table.rows() {
            at.insert(table.word_index(shape, &union, col, row), (col, row));
        }
    }

    let prove = |x: F128, rows: &[MaskRow]| {
        let relay_rows = app.relay_rows(x);
        let mut slots: Vec<Option<UnionSlotProverInput<'_>>> = vec![None, None];
        slots[shape.registry_slot(table.slot())] = Some(table.slot_input(rows));
        slots[shape.registry_slot(app.relay)] = Some(UnionSlotProverInput::new(
            RelayGate::witness(&relay_rows, app.nu),
            lc_relay,
        ));
        let (proof, commitment, claims) = prove_fast_ligerito_union_circuit(
            &union,
            &shape.circuit,
            &[],
            &pcs_params,
            slots.into_iter().map(Option::unwrap).collect(),
            Vec::new(),
            &mut RandomChallenger::new(COINS),
        );
        let b = claims.boolean.expect("Boolean claims");
        let rs = &proof.pcs_open.ring_switches;
        let (s_ab, s_c) = (rs[0].s_hat_v.clone(), rs[1].s_hat_v.clone());
        (proof, commitment, b, s_ab, s_c)
    };

    let (x1, x2) = (F128::new(0xA1, 0xB2), F128::new(0xC3, 0xD4));
    let rows = table.rows_from(&ZkRandomness::from_seed([0x61; 32]));
    let (_, _, claim1, ab1, c1) = prove(x1, &rows);
    let (_, _, claim2, ab2, c2) = prove(x2, &rows);
    assert_eq!(claim1.ab.point, claim2.ab.point, "fixed coins, same points");
    assert_eq!(claim1.c.point, claim2.c.point, "fixed coins, same points");
    assert_ne!((&ab1, &c1), (&ab2, &c2), "the witness moves s_hat_v");
    check_boolean_claims(&words, &claim1).expect("these coins pass the rank test");

    // The claim values are the public functions of `s_hat_v` the opening
    // checks, which is what ties padded PIOP values to them.
    assert_eq!(
        claim_value_from_s_hat_v(&claim1.ab.point, &ab1),
        claim1.ab.value
    );
    assert_eq!(
        claim_value_from_s_hat_v(&claim1.c.point, &c1),
        claim1.c.value
    );

    // The C point's six lowest word coordinates are the protocol constants.
    let c_words = flock_core::zk::rank::word_coordinates(&claim1.c.point);
    assert_eq!(&c_words[..6], &zerocheck_r_rest(&[])[1..7]);

    let d_ab: Vec<F128> = ab1.iter().zip(&ab2).map(|(&a, &b)| a + b).collect();
    let d_c: Vec<F128> = c1.iter().zip(&c2).map(|(&a, &b)| a + b).collect();
    let flips = mask_bit_flips(&claim1.ab.point, &claim1.c.point, &words, &d_ab, &d_c)
        .expect("full rank reaches every shift");
    let mut masks: Vec<[F128; 13]> = rows
        .iter()
        .map(|r| r.words()[3..].try_into().expect("13 bit-mask words"))
        .collect();
    let mut flipped = 0;
    for (b, list) in flips.iter().enumerate() {
        for e in list {
            let (col, row) = at[e];
            let w = &mut masks[row][col - 3];
            if b < 64 {
                w.lo ^= 1 << b;
            } else {
                w.hi ^= 1 << (b - 64);
            }
            flipped += 1;
        }
    }
    assert!(flipped > 0);
    let rows2: Vec<MaskRow> = rows
        .iter()
        .zip(&masks)
        .map(|(r, m)| MaskRow::new(r.wiring(), r.bus(), *m))
        .collect();
    let (proof3, commitment3, claim3, ab3, c3) = prove(x2, &rows2);
    assert_eq!(claim3.ab.point, claim1.ab.point);
    assert_eq!(ab3, ab1, "AB s_hat_v coupled");
    assert_eq!(c3, c1, "C s_hat_v coupled");
    verify_ligerito_union_circuit(
        &union,
        &shape.circuit,
        &[],
        &lincheck,
        &commitment3,
        &proof3,
        &pcs_params,
        &mut RandomChallenger::new(COINS),
    )
    .expect("the coupled proof verifies");
}

/// A full proof of the relay statement inside the restart loop, on
/// randomness from `source`; returns the accepted output, the number of
/// attempts and, per attempt, the first free-region word of its randomness
/// (a fingerprint of the instance).
#[allow(clippy::type_complexity)]
fn restart_loop_proof(
    app: &App,
    source: impl FnMut() -> ZkRandomness,
) -> (
    (
        flock_core::proof::R1csProofCircuitMerged,
        flock_core::pcs::Commitment,
        flock_core::proof::UnionClassClaims,
    ),
    usize,
    Vec<F128>,
) {
    let table = app.table.as_ref().unwrap();
    let shape = &app.shape;
    let union = app.union();
    let pcs_params = pcs_params(&union);
    let lc_relay: &dyn LincheckCircuit = app.relay_r1cs.csc_lincheck_circuit();
    let words = bit_mask_words(table, shape, &union);
    let relay_rows = app.relay_rows(F128::new(0xFACE, 0xF00D));
    let mut used = Vec::new();
    let out = prove_with_mask_restart(
        &words,
        DEFAULT_MAX_ATTEMPTS,
        source,
        |rand| {
            used.push(rand.words(ZkStream::FreeRegion, 0, 1)[0]);
            let rows = table.rows_from(rand);
            let mut slots: Vec<Option<UnionSlotProverInput<'_>>> = vec![None, None];
            slots[shape.registry_slot(table.slot())] = Some(table.slot_input(&rows));
            slots[shape.registry_slot(app.relay)] = Some(UnionSlotProverInput::new(
                RelayGate::witness(&relay_rows, app.nu),
                lc_relay,
            ));
            Ok(prove_fast_ligerito_union_circuit(
                &union,
                &shape.circuit,
                &[],
                &pcs_params,
                slots.into_iter().map(Option::unwrap).collect(),
                Vec::new(),
                &mut FsChallenger::new(DOMAIN),
            ))
        },
        |(_, _, claims)| {
            let b = claims.boolean.as_ref().expect("Boolean claims");
            (&b.ab.point, &b.c.point)
        },
    )
    .expect("the placement passes");
    (out.output, out.attempts, used)
}

/// The restart loop on the full statement: each attempt derives its rows
/// from a new randomness instance and starts a fresh transcript; the
/// accepted proof verifies. With the table's placement the first attempt
/// passes.
#[test]
fn restart_loop_on_a_full_proof() {
    let app = build_app(10, 40, Mask::Blinded, MaskGate::DEFAULT_ROWS);
    let table = app.table.as_ref().unwrap();
    let shape = &app.shape;
    let union = app.union();
    let pcs_params = pcs_params(&union);
    let lc_mask: &dyn LincheckCircuit = table.lincheck_circuit();
    let lc_relay: &dyn LincheckCircuit = app.relay_r1cs.csc_lincheck_circuit();
    let mut lincheck = [lc_relay; 2];
    lincheck[shape.registry_slot(table.slot())] = lc_mask;
    let words = bit_mask_words(table, shape, &union);

    let mut seeds = Rng::new(0xB17_5000);
    let ((proof, commitment, claims), attempts, used) = restart_loop_proof(&app, || {
        let mut s = [0u8; 32];
        s.chunks_mut(8)
            .for_each(|c| c.copy_from_slice(&seeds.next_u64().to_le_bytes()));
        ZkRandomness::from_seed(s)
    });
    assert_eq!(attempts, 1);
    assert_eq!(used.len(), 1);
    check_boolean_claims(&words, claims.boolean.as_ref().unwrap()).expect("verifier side");
    verify_ligerito_union_circuit(
        &union,
        &shape.circuit,
        &[],
        &lincheck,
        &commitment,
        &proof,
        &pcs_params,
        &mut FsChallenger::new(DOMAIN),
    )
    .expect("the accepted attempt verifies");
}

/// Two proofs of the same statement, each from the operating system's
/// randomness: the instances differ, so do the mask rows, the commitment and
/// the blinded bus root; both proofs verify. From one fixed seed the proof
/// is reproduced byte for byte.
#[test]
fn two_proofs_of_one_statement_use_fresh_randomness() {
    let app = build_app(10, 40, Mask::Blinded, MaskGate::DEFAULT_ROWS);
    let table = app.table.as_ref().unwrap();
    let shape = &app.shape;
    let union = app.union();
    let pcs_params = pcs_params(&union);
    let lc_mask: &dyn LincheckCircuit = table.lincheck_circuit();
    let lc_relay: &dyn LincheckCircuit = app.relay_r1cs.csc_lincheck_circuit();
    let mut lincheck = [lc_relay; 2];
    lincheck[shape.registry_slot(table.slot())] = lc_mask;

    let (p1, _, used1) = restart_loop_proof(&app, ZkRandomness::fresh);
    let (p2, _, used2) = restart_loop_proof(&app, ZkRandomness::fresh);
    assert_ne!(used1, used2, "a new instance per proof");
    assert_ne!(p1.1.cap, p2.1.cap, "new mask rows, new commitment");
    let root =
        |p: &flock_core::proof::R1csProofCircuitMerged| p.wiring.bus.as_ref().unwrap().gkr.top_lhs;
    assert_ne!(root(&p1.0), root(&p2.0), "new blinding, new bus root");
    for (proof, commitment, _) in [&p1, &p2] {
        verify_ligerito_union_circuit(
            &union,
            &shape.circuit,
            &[],
            &lincheck,
            commitment,
            proof,
            &pcs_params,
            &mut FsChallenger::new(DOMAIN),
        )
        .expect("a proof on fresh randomness verifies");
    }
    let fixed = || ZkRandomness::from_seed([0x42; 32]);
    let (a, _, _) = restart_loop_proof(&app, fixed);
    let (b, _, _) = restart_loop_proof(&app, fixed);
    assert_eq!(a.1.cap, b.1.cap, "deterministic from a fixed seed");
    assert_eq!(
        bincode::serialize(&a.0).unwrap(),
        bincode::serialize(&b.0).unwrap(),
        "deterministic from a fixed seed"
    );
}

/// The restart loop's control flow on synthetic claim points: a failing
/// attempt (rank test, or a zero level-0 challenge) is dropped and the next
/// one, on a new randomness instance, is returned; a placement that can
/// never pass exhausts the attempts with an error instead of returning a
/// proof whose `s_hat_v` is not uniform.
#[test]
fn restart_loop_retries_and_gives_up() {
    let app = build_app(7, 5, Mask::Blinded, MaskGate::DEFAULT_ROWS);
    let table = app.table.as_ref().unwrap();
    let union = app.union();
    let words = bit_mask_words(table, &app.shape, &union);
    let one_class = table.bit_mask_classes(&app.shape, &union)[0].clone();
    let mut rng = Rng::new(0xB17_6000);
    let mut counter = 0u8;
    let mut fresh = || {
        counter += 1;
        ZkRandomness::from_seed([counter; 32])
    };
    let fingerprint = |rand: &ZkRandomness| rand.words(ZkStream::FreeRegion, 0, 1)[0];

    // Attempt 1: a C point whose random coordinates are zero, so every
    // bit-mask word outside address 0 has C coefficient zero (rank ≤ 128).
    let mut seen = Vec::new();
    let out = prove_with_mask_restart(
        &words,
        DEFAULT_MAX_ATTEMPTS,
        &mut fresh,
        |rand| {
            seen.push(fingerprint(rand));
            let (ab, mut c) = sample_claim_points(&union, &mut rng);
            if seen.len() == 1 {
                c.x_outer.iter_mut().for_each(|x| *x = F128::ZERO);
            }
            Ok((fingerprint(rand), ab, c))
        },
        |(_, ab, c)| (ab, c),
    )
    .expect("the second attempt passes");
    assert_eq!(out.attempts, 2);
    assert_eq!(
        out.output.0, seen[1],
        "the output is the accepted attempt's"
    );
    assert_ne!(seen[0], seen[1], "a new instance per attempt");

    // Attempts 1 and 2: a zero `ζ'`, then a zero `ζ`; attempt 3 passes.
    let mut seen = Vec::new();
    let out = prove_with_mask_restart(
        &words,
        DEFAULT_MAX_ATTEMPTS,
        &mut fresh,
        |rand| {
            seen.push(fingerprint(rand));
            match seen.len() {
                1 => Err(LevelZeroZkRestart::ClaimMaskChallenge),
                2 => Err(LevelZeroZkRestart::MaskedFoldChallenge),
                _ => Ok(sample_claim_points(&union, &mut rng)),
            }
        },
        |(ab, c)| (ab, c),
    )
    .expect("the third attempt passes");
    assert_eq!(out.attempts, 3);
    assert!(seen[0] != seen[1] && seen[1] != seen[2] && seen[0] != seen[2]);

    // One class can never pass.
    let err = prove_with_mask_restart(
        &one_class,
        3,
        &mut fresh,
        |_| Ok(sample_claim_points(&union, &mut rng)),
        |(ab, c)| (ab, c),
    )
    .expect_err("one class always fails");
    assert_eq!(err.attempts, 3);
    assert!(matches!(err.last, RestartCause::RankDeficient(r) if r.rank < FULL_RANK));
    let err = prove_with_mask_restart(
        &words,
        2,
        &mut fresh,
        |_| Err::<(QuirkyPoint, QuirkyPoint), _>(LevelZeroZkRestart::MaskedFoldChallenge),
        |(ab, c)| (ab, c),
    )
    .expect_err("every challenge is zero");
    assert_eq!(
        err.last,
        RestartCause::ZeroChallenge(LevelZeroZkRestart::MaskedFoldChallenge)
    );
}
