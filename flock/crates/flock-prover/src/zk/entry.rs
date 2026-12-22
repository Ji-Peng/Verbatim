//! The zero-knowledge proving and verifying entries for union circuit
//! proofs: [`prove_zk`] and [`verify_zk`].
//!
//! # What an application does to switch a circuit to zero-knowledge mode
//!
//! 1. Build the circuit with a [`ShapeBuilder`] as usual (Boolean tables,
//!    wiring, at most one tuple bus or bit bus; no element tables), then
//!    add the mask table *after* the application's slots and ports:
//!    `let mut mask = MaskTable::add(&mut b, nu, MaskGate::DEFAULT_ROWS);`
//!    and, if the circuit has a tuple bus, `mask.add_bus_blinding(&mut b,
//!    width)`, or with a bit bus `mask.add_bit_bus_blinding(&mut b, width)`.
//!    `nu ≥ 7` (128 mask rows).
//! 2. Give the registry the free region of the pad tape: build the shape
//!    without it, then set it,
//!    `shape.set_free_region(zk_free_region(&shape))` ([`zk_free_region`],
//!    [`CircuitShape::set_free_region`]). The region depends only on the
//!    public shape. (Building the shape a second time with
//!    `b.free_region(..)` gives the same shape.)
//! 3. Parameters: [`zk_pcs_params`] (profile
//!    [`LigeritoProfile::SecureZk`], lane-major commitment, `zk = true`).
//! 4. Prove with [`prove_zk`], passing the application's slot inputs with
//!    `None` at the mask table's slot (the entry fills it with fresh mask
//!    rows on every attempt), a randomness source (`ZkRandomness::fresh`),
//!    and the Fiat–Shamir challenger. The public words are the circuit's
//!    public segment, exactly as in the clear mode; nothing else becomes
//!    public, except the shape-dependent sizes (free region, mask table).
//! 5. Verify with [`verify_zk`], passing the per-slot lincheck circuits with
//!    [`MaskTable::lincheck_circuit`] at the mask table's slot. Serialize
//!    with [`crate::proof_io::ZkCircuitProofBundle`].

use core::fmt;

use flock_core::{
    challenger::Challenger,
    circuit::{
        CellSlot,
        bitbus::{BitPort, BitTerm},
        builder::{CircuitShape, GateType},
        bus::{BusDirection, BusPort, BusTerm},
    },
    field::F128,
    lincheck::{LincheckCircuit, QuirkyPoint},
    pcs::{
        PcsParams,
        ligerito::{LigeritoProfile, embedded_initial_k},
    },
    proof::UnionClassClaims,
    schedule::{FreeRegion, Registry},
    union::UnionInstance,
    verifier::{
        FlockVerifyError,
        zk::{check_zk_statement, verify_ligerito_union_circuit_zk},
        zk_stage1::zk_free_region as core_zk_free_region,
    },
    zk::{Exhausted, ZkRandomness, restart_with_fresh_randomness},
};

use super::{MaskGate, MaskTable, RestartCause, bit_mask_words};
use crate::{
    proof_io::ZkCircuitProofBundle,
    prover::{
        UnionSlotProverInput, ZkAttempt, ZkAttemptOptions,
        prove_fast_ligerito_union_circuit_zk_attempt,
    },
};

/// Why a circuit cannot be proved in zero-knowledge mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZkCircuitError {
    /// The mask table is missing, malformed or not connected as required.
    MaskTable(&'static str),
    /// The statement or the parameters are outside the zero-knowledge mode
    /// (element tables, another profile, the flag off, no free region...).
    Unsupported(FlockVerifyError),
    /// The circuit's wire classes were released ([`Circuit::drop_wires`])
    /// and this process holds no earlier acceptance of the statement, so the
    /// check cannot run again. Check the circuit before releasing its wires
    /// (and again, on a fresh shape, if this is reported).
    ///
    /// [`Circuit::drop_wires`]: flock_core::circuit::Circuit::drop_wires
    WiresReleased,
}

impl fmt::Display for ZkCircuitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MaskTable(m) => write!(f, "mask table: {m}"),
            Self::Unsupported(e) => write!(f, "not supported in zero-knowledge mode: {e:?}"),
            Self::WiresReleased => write!(
                f,
                "the circuit's wire classes were released before this statement was checked"
            ),
        }
    }
}

impl std::error::Error for ZkCircuitError {}

/// Why [`prove_zk`] produced no proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZkProveError {
    Circuit(ZkCircuitError),
    /// Every attempt was discarded (rank test or zero level-0 challenge).
    Restarts(Exhausted<RestartCause>),
}

impl fmt::Display for ZkProveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Circuit(e) => write!(f, "{e}"),
            Self::Restarts(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ZkProveError {}

/// Why [`verify_zk`] rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZkVerifyError {
    Circuit(ZkCircuitError),
    Proof(FlockVerifyError),
}

/// The free region a zero-knowledge circuit's registry must carry: the pad
/// tape of the shape (computed on the shape built without a free region; a
/// shape that already has one gives the same answer).
pub fn zk_free_region(shape: &CircuitShape) -> FreeRegion {
    let union = UnionInstance::new(&shape.registry, shape.counts.clone());
    core_zk_free_region(&union, &shape.circuit)
}

/// The commitment parameters of zero-knowledge mode for `union`: profile
/// [`LigeritoProfile::SecureZk`], rate 1/2, the embedded `initial_k`, the
/// lane-major commitment, BLAKE3 leaves, `zk = true`. `None` if no
/// `SecureZk` configuration exists for the size.
pub fn zk_pcs_params(union: &UnionInstance<'_>) -> Option<PcsParams> {
    let m = union.dense_m();
    let profile = LigeritoProfile::SecureZk;
    let log_batch_size = embedded_initial_k(m, profile)?;
    let params = PcsParams {
        m,
        log_inv_rate: profile.log_inv_rate(),
        log_batch_size,
        profile,
        num_lanes: Some(union.commit_lanes(log_batch_size)?),
        merkle_hash: Default::default(),
        zk: true,
    };
    params.zk_ext_len().map(|_| params)
}

/// Checks that `shape` carries the mask table `mask` as zero-knowledge
/// mode requires, and that the statement and `pcs_params` are supported:
///
/// - `mask` was built for this shape's row capacity, and the registry type
///   at its slot is the mask gate's, with `mask.rows()` live rows and at
///   least [`MaskGate::rows_for_claims`] of the proof's ring-switched claims
///   (the rank-test placement);
/// - its wiring blinding word is a cell-slot of the wiring's grand product
///   (not pruned, not a public column) and neither blinding word is wired
///   to any other cell, so each blinding cell is a fixed point of σ that
///   only the table itself constrains;
/// - with a tuple bus: the table has exactly one Send and one Recv port, each
///   reading the bus blinding word in every coordinate (no constant, no row
///   tag); with a bit bus: exactly one Send and one Recv bit port without a
///   selector, each coordinate being the bus blinding word's 128 bits read
///   as an integer. So each live row adds one tuple to both sides, and the
///   tuple is a uniform word (never the wiring blinding word);
/// - the refusals of [`check_zk_statement`].
///
/// The verdict is a function of the statement alone, and the check walks
/// every wire class of the circuit. A statement that was accepted is
/// therefore remembered (by a digest of everything the check reads, in a
/// bounded least-recently-used set), and checking it again returns at once:
/// an application checks its circuit once at setup, and the proving and
/// verifying entries, which check on every call, then find it known. A
/// circuit whose wire classes were released after setup cannot be checked
/// again; if its acceptance is no longer remembered the check fails with
/// [`ZkCircuitError::WiresReleased`] instead of reading the released table.
pub fn check_zk_circuit(
    shape: &CircuitShape,
    mask: &MaskTable,
    pcs_params: &PcsParams,
) -> Result<(), ZkCircuitError> {
    // No key for a mask table handle that names no slot of this shape: the
    // full check then decides, as it always did.
    let key = accepted::key(shape, mask, pcs_params);
    if key.as_ref().is_some_and(accepted::contains) {
        return Ok(());
    }
    if !shape.circuit.has_wires() {
        return Err(ZkCircuitError::WiresReleased);
    }
    check_zk_circuit_in_full(shape, mask, pcs_params)?;
    if let Some(key) = key {
        accepted::insert(key);
    }
    Ok(())
}

/// The statements [`check_zk_circuit`] has accepted in this process.
mod accepted {
    use std::sync::Mutex;

    use flock_core::{circuit::builder::CircuitShape, pcs::PcsParams};

    use crate::zk::MaskTable;

    /// Keys kept; a process proves a handful of circuits.
    pub(super) const CAPACITY: usize = 4096;
    static KEYS: Mutex<Lru> = Mutex::new(Lru::new(CAPACITY));

    /// A bounded set of keys that evicts the least recently used one: a key
    /// that is looked up often (a long-lived application's own circuit)
    /// stays while one-off statements come and go.
    pub(super) struct Lru {
        capacity: usize,
        /// Oldest first.
        keys: Vec<[u8; 32]>,
    }

    impl Lru {
        pub(super) const fn new(capacity: usize) -> Self {
            Self {
                capacity,
                keys: Vec::new(),
            }
        }

        /// Whether `key` is held; a hit becomes the most recent key.
        pub(super) fn touch(&mut self, key: &[u8; 32]) -> bool {
            match self.keys.iter().position(|k| k == key) {
                Some(i) => {
                    let k = self.keys.remove(i);
                    self.keys.push(k);
                    true
                }
                None => false,
            }
        }

        pub(super) fn insert(&mut self, key: [u8; 32]) {
            if self.touch(&key) {
                return;
            }
            if self.keys.len() >= self.capacity {
                self.keys.remove(0);
            }
            self.keys.push(key);
        }

        #[cfg(any(test, feature = "zk-test-aids"))]
        pub(super) fn clear(&mut self) {
            self.keys.clear();
        }
    }

    /// A digest of everything the check reads: the circuit (its digest
    /// covers the cell space, the wire classes, the kept and opened columns
    /// and the bus ports), the registry (table types, row capacity, free
    /// region), the row counts, the mask table's place, row capacity and
    /// live rows, and the commitment parameters (their canonical encoding).
    pub(super) fn key(
        shape: &CircuitShape,
        mask: &MaskTable,
        pcs_params: &PcsParams,
    ) -> Option<[u8; 32]> {
        let ty = shape.find_registry_slot(mask.slot())?;
        let mut h = blake3::Hasher::new();
        h.update(b"flock-zk-circuit-check-v2");
        h.update(&shape.circuit.digest());
        h.update(&shape.registry.digest());
        h.update(&(shape.counts.len() as u64).to_le_bytes());
        for &n in &shape.counts {
            h.update(&(n as u64).to_le_bytes());
        }
        for field in [ty, mask.nu(), mask.rows()] {
            h.update(&(field as u64).to_le_bytes());
        }
        h.update(&pcs_params.canonical_bytes());
        Some(*h.finalize().as_bytes())
    }

    fn keys() -> std::sync::MutexGuard<'static, Lru> {
        KEYS.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn contains(key: &[u8; 32]) -> bool {
        keys().touch(key)
    }

    pub(super) fn insert(key: [u8; 32]) {
        keys().insert(key);
    }

    /// Forgets every accepted statement (as a full eviction would).
    #[cfg(any(test, feature = "zk-test-aids"))]
    pub(super) fn forget_all() {
        keys().clear();
    }

    #[cfg(test)]
    mod tests {
        use super::Lru;

        #[test]
        fn the_least_recently_used_key_is_evicted() {
            let k = |i: u8| [i; 32];
            let mut lru = Lru::new(3);
            for i in 0..3 {
                lru.insert(k(i));
            }
            // A lookup keeps key 0 recent; key 1 is then the oldest.
            assert!(lru.touch(&k(0)));
            lru.insert(k(3));
            assert!(!lru.touch(&k(1)), "the least recently used key goes");
            for i in [0, 2, 3] {
                assert!(lru.touch(&k(i)), "key {i} stays");
            }
            // Re-inserting a held key does not evict another.
            lru.insert(k(2));
            for i in [0, 2, 3] {
                assert!(lru.touch(&k(i)), "key {i} stays after a re-insert");
            }
            lru.clear();
            assert!(!lru.touch(&k(0)));
        }
    }
}

/// Test aid: forgets every statement [`check_zk_circuit`] has accepted in
/// this process, as an eviction from its bounded set would.
#[cfg(any(test, feature = "zk-test-aids"))]
pub fn forget_accepted_zk_circuits() {
    accepted::forget_all();
}

fn check_zk_circuit_in_full(
    shape: &CircuitShape,
    mask: &MaskTable,
    pcs_params: &PcsParams,
) -> Result<(), ZkCircuitError> {
    let union = UnionInstance::new(&shape.registry, shape.counts.clone());
    check_zk_statement(&union, &shape.circuit, pcs_params).map_err(ZkCircuitError::Unsupported)?;
    let types = shape.registry.types();
    let nu = shape.registry.nu();
    // The table's word addresses (the rank test's rows) and its lincheck
    // circuit are laid out for `mask.nu()` rows per block.
    if mask.nu() != nu {
        return Err(ZkCircuitError::MaskTable(
            "the mask table was built for another row capacity",
        ));
    }
    let digest_of = |t| Registry::new(vec![t], nu).digest();
    let mask_type = MaskGate::new(nu).table();
    let want = digest_of(mask_type.clone());
    // Only types of the mask gate's width and schema can be it; the digest
    // (which hashes the constraint matrices) settles the candidates.
    let tables: Vec<usize> = (0..types.len())
        .filter(|&i| {
            types[i].k_log == mask_type.k_log
                && types[i].io_schema == mask_type.io_schema
                && digest_of(types[i].clone()) == want
        })
        .collect();
    if tables.is_empty() {
        return Err(ZkCircuitError::MaskTable("the circuit has no mask table"));
    }
    let ty = shape.registry_slot(mask.slot());
    if !tables.contains(&ty) {
        return Err(ZkCircuitError::MaskTable("not the mask gate's table"));
    }
    let circuit = &shape.circuit;
    let claims = 2 + usize::from(circuit.bit_bus().is_some());
    if shape.counts[ty] != mask.rows() || mask.rows() < MaskGate::rows_for_claims(claims) {
        return Err(ZkCircuitError::MaskTable(
            "fewer live rows than the bit-mask placement needs",
        ));
    }
    let cells = circuit.cells();
    // Bus terms and the grand product name cell-slots by their global index
    // (the table's place in the registry plus the io-schema index).
    let slot_of = |io: usize| {
        let word = MaskGate::io_schema()[io];
        cells
            .slots()
            .iter()
            .position(|s| matches!(s, CellSlot::Gate { ty: t, word: w } if *t == ty && *w == word))
    };
    let (Some(wiring_slot), Some(bus_slot)) =
        (slot_of(MaskGate::WIRING_IO), slot_of(MaskGate::BUS_IO))
    else {
        return Err(ZkCircuitError::MaskTable(
            "the mask table's blinding words are not cell-slots",
        ));
    };
    if !circuit.gathered_slots().contains(&wiring_slot) {
        return Err(ZkCircuitError::MaskTable(
            "the wiring blinding word is not in the wiring argument",
        ));
    }
    // A fixed point of σ is a cell in no wire class (the classes are cell
    // indices, before any packing of the grand product's slots). Each slot's
    // live rows form a contiguous cell-index range `[slot << nu, (slot << nu) + mask.rows())`.
    let n_mask = mask.rows();
    let w_lo = cells.cell_index(flock_core::circuit::Cell::new(wiring_slot, 0));
    let b_lo = cells.cell_index(flock_core::circuit::Cell::new(bus_slot, 0));
    let hits = circuit.wire_class_hits_two_ranges((w_lo, n_mask), (b_lo, n_mask));
    if hits & 1 != 0 {
        return Err(ZkCircuitError::MaskTable(
            "the wiring blinding word is wired to another cell",
        ));
    }
    if hits & 2 != 0 {
        return Err(ZkCircuitError::MaskTable(
            "the bus blinding word is wired to another cell",
        ));
    }
    // Exactly one port per direction: then every live row adds the same
    // tuple to both sides, and the multiset statement of the application's
    // ports is unchanged.
    let one_each = |dirs: &[BusDirection]| {
        dirs.len() == 2 && dirs.contains(&BusDirection::Send) && dirs.contains(&BusDirection::Recv)
    };
    match (circuit.bus(), circuit.bit_bus()) {
        (Some(bus), None) => {
            let mine: Vec<&BusPort> = bus.ports.iter().filter(|p| p.ty == ty).collect();
            if mine.is_empty() {
                return Err(ZkCircuitError::MaskTable(
                    "the tuple bus has no blinding ports",
                ));
            }
            let dirs: Vec<BusDirection> = mine.iter().map(|p| p.dir).collect();
            if !one_each(&dirs) {
                return Err(ZkCircuitError::MaskTable(
                    "the mask table needs exactly one Send and one Recv bus port",
                ));
            }
            let want = vec![BusTerm::word(bus_slot); bus.width];
            if mine.iter().any(|p| p.terms != want) {
                return Err(ZkCircuitError::MaskTable(
                    "a mask-table bus port must read the bus blinding word in every coordinate",
                ));
            }
        }
        (None, Some(bus)) => {
            let mine: Vec<&BitPort> = bus.ports.iter().filter(|p| p.ty == ty).collect();
            if mine.is_empty() {
                return Err(ZkCircuitError::MaskTable(
                    "the bit bus has no blinding ports",
                ));
            }
            let dirs: Vec<BusDirection> = mine.iter().map(|p| p.dir).collect();
            if !one_each(&dirs) {
                return Err(ZkCircuitError::MaskTable(
                    "the mask table needs exactly one Send and one Recv bit port",
                ));
            }
            let first = (MaskGate::BUS_WORD * 128) as u32;
            let want = vec![BitTerm::integer(first..first + 128, 0); bus.width];
            if mine.iter().any(|p| p.selector.is_some() || p.terms != want) {
                return Err(ZkCircuitError::MaskTable(
                    "a mask-table bit port must read the bus blinding word as an integer \
                     in every coordinate, without a selector",
                ));
            }
        }
        (None, None) => {}
        (Some(_), Some(_)) => {
            return Err(ZkCircuitError::MaskTable("a tuple bus and a bit bus"));
        }
    }
    Ok(())
}

/// Options of [`prove_zk`].
#[derive(Clone, Copy, Debug)]
pub struct ZkProveOptions {
    /// Attempts before giving up (see [`super::DEFAULT_MAX_ATTEMPTS`]).
    pub max_attempts: usize,
    /// Test aids passed to each attempt; the default is production.
    pub attempt: ZkAttemptOptions,
}

impl Default for ZkProveOptions {
    fn default() -> Self {
        Self {
            max_attempts: super::DEFAULT_MAX_ATTEMPTS,
            attempt: ZkAttemptOptions::default(),
        }
    }
}

/// A zero-knowledge proof and how it was made.
#[derive(Debug)]
pub struct ZkProved {
    /// The serializable proof with its commitment.
    pub bundle: ZkCircuitProofBundle,
    /// The claims (public values).
    pub claims: UnionClassClaims,
    /// Attempts made (1 unless a restart occurred).
    pub attempts: usize,
    /// The prover's private record of the accepted attempt (never sent; it
    /// holds the unpadded messages, which are wiped when it drops): only
    /// when the attempt options ask for it, which only tests and the
    /// `zk-test-aids` feature can. Always `None` in a production build.
    pub record: Option<ZkAttempt>,
}

/// The ring-switched claim points of an attempt: AB, C, and a bit bus's.
pub fn claim_points(attempt: &ZkAttempt) -> Vec<&QuirkyPoint> {
    let b = attempt
        .claims
        .boolean
        .as_ref()
        .expect("zero-knowledge proofs have the Boolean class");
    let mut v = vec![&b.ab.point, &b.c.point];
    v.extend(attempt.bus_point.as_ref());
    v
}

/// Proves `shape` in zero-knowledge mode.
///
/// - `slots()` returns one prover input per registry slot, in registry
///   order, with `None` at the mask table's slot; it is called once per
///   attempt (inputs are consumed).
/// - `source()` returns a new [`ZkRandomness`] per attempt: in production
///   `ZkRandomness::fresh`. Every random object of the attempt (mask rows,
///   pads and triple words, level-0 extensions, mask lanes, salts) derives
///   from it.
/// - `challenger` is the initial Fiat–Shamir state; every attempt starts
///   from a copy of it, and on success it holds the accepted attempt's final
///   state.
///
/// An attempt is discarded and the proof restarted from fresh randomness
/// when a level-0 challenge is zero, when a grand product is zero, or when
/// the bit-mask rank test fails at the attempt's claim points (the AB, C and
/// bit-bus points). Refuses circuits that [`check_zk_circuit`] rejects. This
/// is the only way to make a zero-knowledge proof.
#[allow(clippy::too_many_arguments)]
pub fn prove_zk<'a, Ch: Challenger + Clone>(
    shape: &CircuitShape,
    mask: &MaskTable,
    public: &[F128],
    pcs_params: &PcsParams,
    mut slots: impl FnMut() -> Vec<Option<UnionSlotProverInput<'a>>>,
    source: impl FnMut() -> ZkRandomness,
    options: ZkProveOptions,
    challenger: &mut Ch,
) -> Result<ZkProved, ZkProveError> {
    // Phase lines of the entry itself, beside the prover's (`PCS_TRACE`).
    let trace = std::env::var_os("PCS_TRACE").is_some();
    let lap = |what: &str, t: std::time::Instant| {
        if trace {
            eprintln!(
                "  [prove_zk] {what}: {:7.2} ms",
                t.elapsed().as_secs_f64() * 1e3
            );
        }
    };
    let t = std::time::Instant::now();
    if challenger.hash_kind() != flock_core::merkle::HashKind::Blake3
        || challenger.supports_fused_pow_squeeze()
    {
        return Err(ZkProveError::Circuit(ZkCircuitError::Unsupported(
            FlockVerifyError::ZkUnsupported(
                "zero-knowledge proofs require the non-chained BLAKE3 Fiat-Shamir challenger",
            ),
        )));
    }
    check_zk_circuit(shape, mask, pcs_params).map_err(ZkProveError::Circuit)?;
    lap("circuit check", t);
    let t = std::time::Instant::now();
    let union = UnionInstance::new(&shape.registry, shape.counts.clone());
    let words = bit_mask_words(mask, shape, &union);
    let ty = shape.registry_slot(mask.slot());
    let start = challenger.clone();
    lap("union instance and bit-mask words", t);
    let accepted = restart_with_fresh_randomness(options.max_attempts, source, |rand| {
        let t = std::time::Instant::now();
        let rows = mask.rows_from(rand);
        let mut inputs: Vec<Option<UnionSlotProverInput<'_>>> = slots();
        lap("mask rows and slot inputs", t);
        assert_eq!(
            inputs.len(),
            shape.registry.num_types(),
            "one input per registry slot"
        );
        assert!(
            inputs[ty].is_none(),
            "the mask table's input is supplied by the zero-knowledge entry"
        );
        inputs[ty] = Some(mask.slot_input(&rows));
        let inputs: Vec<UnionSlotProverInput<'_>> = inputs
            .into_iter()
            .map(|i| i.expect("an input for every application slot"))
            .collect();
        let mut ch = start.clone();
        // The attempt runs the rank test on `words` itself and returns no
        // proof unless every sent value is masked.
        let attempt = prove_fast_ligerito_union_circuit_zk_attempt(
            &union,
            &shape.circuit,
            public,
            pcs_params,
            inputs,
            rand,
            &words,
            options.attempt,
            &mut ch,
        )?;
        Ok((attempt, ch))
    })
    .map_err(ZkProveError::Restarts)?;
    let (attempt, ch) = accepted.output;
    *challenger = ch;
    let t = std::time::Instant::now();
    let proved = ZkProved {
        bundle: ZkCircuitProofBundle {
            commitment: attempt.commitment.clone(),
            proof: attempt.proof.clone(),
        },
        claims: attempt.claims.clone(),
        attempts: accepted.attempts,
        record: options.attempt.tracing().then_some(attempt),
    };
    lap("bundle", t);
    Ok(proved)
}

/// Verifies a zero-knowledge proof of `shape` (made by [`prove_zk`]).
/// `circuits` holds one lincheck circuit per registry slot, with
/// [`MaskTable::lincheck_circuit`] at the mask table's slot. Refuses circuits
/// that [`check_zk_circuit`] rejects. The verifier does not run the bit-mask
/// rank test: it concerns only the prover's zero knowledge.
pub fn verify_zk<Ch: Challenger>(
    shape: &CircuitShape,
    mask: &MaskTable,
    circuits: &[&dyn LincheckCircuit],
    public: &[F128],
    bundle: &ZkCircuitProofBundle,
    pcs_params: &PcsParams,
    challenger: &mut Ch,
) -> Result<UnionClassClaims, ZkVerifyError> {
    check_zk_circuit(shape, mask, pcs_params).map_err(ZkVerifyError::Circuit)?;
    let union = UnionInstance::new(&shape.registry, shape.counts.clone());
    verify_ligerito_union_circuit_zk(
        &union,
        &shape.circuit,
        public,
        circuits,
        &bundle.commitment,
        &bundle.proof,
        pcs_params,
        challenger,
    )
    .map_err(ZkVerifyError::Proof)
}
