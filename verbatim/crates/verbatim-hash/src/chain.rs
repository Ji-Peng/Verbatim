//! Chained SHA-256 circuit over a private message of public byte length.
//!
//! Builds a Flock wired union circuit for hashing an arbitrary byte slice of
//! public length `L`:
//! - Block `0` receives `H_in = SHA256_IV` via `fixed_public_input`.
//! - Every block `i` wires `H_out[i]` to `H_in[i + 1]`.
//! - The final block's `H_out[N - 1]` is published as the 2-word public digest.
//! - Private message words enter as unconstrained private witness inputs.
//! - All SHA-256 padding words (`0x80`, zero fill, 64-bit big-endian bit
//!   length) are wired to `fixed_public_input` constants. When `L % 16 != 0`,
//!   the single partial 128-bit boundary word is produced by [`pad_word_gate`],
//!   which copies bytes `0..rem` from the private witness and forces bytes
//!   `rem..16` to equal the fixed public padding constant.

use flock_core::{
    circuit::{
        boolean::BooleanGate,
        builder::{CircuitShape, CircuitWitness, FillPlan, ShapeBuilder, SlotId, Wire},
    },
    lincheck::LincheckCircuit,
    merkle::HashKind,
    pcs::{
        Commitment, PcsParams,
        ligerito::{LigeritoProfile, embedded_initial_k_or_default},
    },
    proof::R1csProofCircuitMerged,
    schedule::FreeRegion,
    union::UnionInstance,
    verifier::{FlockVerifyError, verify_ligerito_union_circuit},
    zk::ZkRandomness,
};
use flock_field::F128;
use flock_prover::{
    proof_io::ZkCircuitProofBundle,
    prover::{UnionSlotProverInput, prove_fast_ligerito_union_circuit},
    r1cs_hashes::sha2::{self, Compression},
    zk::{
        MaskGate, MaskTable, ZkProveError, ZkProveOptions, ZkProved, ZkVerifyError, prove_zk,
        verify_zk, zk_free_region, zk_pcs_params,
    },
};
use flock_transcript::challenger::FsChallenger;
use serde::{Deserialize, Serialize};

use crate::{
    encoding::{
        MessageWordKind, PaddingPlan, digest_bytes_to_words, digest_words_to_bytes,
        pack_chunk16_bytes, pack_state,
    },
    gate::{PAD_WORD_K_LOG, Sha256Gate, pad_word_gate},
};

/// Fiat-Shamir domain separation label for `verbatim-hash` SHA-256 chain proofs.
pub const FIAT_SHAMIR_DOMAIN: &[u8] = b"verbatim-sha256-chain-v1";

/// Serialized proof bundle for a SHA-256 hash chain.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sha256ChainProof {
    pub commitment: Commitment,
    pub proof: R1csProofCircuitMerged,
}

impl Sha256ChainProof {
    /// Exact serialized byte length of `(commitment, proof)` under bincode.
    pub fn serialized_size(&self) -> usize {
        bincode::serialized_size(&(&self.commitment, &self.proof))
            .expect("proof serialization size fits in u64") as usize
    }
}

/// Choose `(nu, n_sha_slots)` for `n_blocks` SHA-256 compressions and an
/// optional 1-row `pad_word_gate` slot.
///
/// The minimum `nu` is 7 so that even a 1-block circuit has `M >= 22`
/// (`MIN_DENSE_M`, the smallest embedded Ligerito security config) and
/// satisfies `nu >= 6` (`zerocheck_reads_exact`). When `has_pad_gate` is true,
/// placing a single SHA-256 slot at `2^nu_single` would push the boolean
/// extent `2^(nu_single + 15) + 2^(nu_single + 9)` past the next power of two,
/// doubling `m_bool` (and witness/zerocheck RAM). Searching up to three steps
/// below `nu_single` splits SHA-256 across a small number of slots whenever
/// doing so keeps `m_bool` one bit smaller (e.g., 21,872 blocks uses 3 slots
/// at `nu = 13` so `m_bool = 30` instead of `31`).
fn plan_layout(n_blocks: usize, has_pad_gate: bool) -> (usize, usize) {
    let nu_single = n_blocks.next_power_of_two().trailing_zeros().max(7) as usize;
    if !has_pad_gate {
        return (nu_single, 1);
    }
    let min_nu = nu_single.saturating_sub(3).max(7);
    let mut best: Option<(usize, usize, usize)> = None; // (m_bool, n_slots, nu)
    for nu in min_nu..=nu_single {
        let slots = n_blocks.div_ceil(1usize << nu);
        let bool_extent =
            slots * (1usize << (nu + sha2::K_LOG)) + (1usize << (nu + PAD_WORD_K_LOG));
        let m_bool = bool_extent.next_power_of_two().trailing_zeros() as usize;
        let cand = (m_bool, slots, nu);
        if best.is_none_or(|b| (cand.0, cand.1) < (b.0, b.1)) {
            best = Some(cand);
        }
    }
    let (_, slots, nu) = best.unwrap();
    (nu, slots)
}

/// Reusable circuit shape for proving SHA-256 of any private message of fixed
/// public byte length `message_len`.
pub struct Sha256ChainCircuit {
    message_len: usize,
    padding: PaddingPlan,
    nu: usize,
    shape: CircuitShape,
    plan: FillPlan,
    sha_slots: Vec<SlotId>,
    pad_slot: Option<(SlotId, BooleanGate)>,
    /// Fixed public values in public-segment prefix order (IV followed by
    /// deduplicated padding constants). The final two entries of the circuit's
    /// public segment are the 256-bit SHA-256 digest.
    fixed_public_values: Vec<F128>,
    profile: LigeritoProfile,
    /// Zero-knowledge mode: the mask table (its registry slot and lincheck
    /// circuit). `None` for the clear circuit.
    mask: Option<MaskTable>,
}

impl Sha256ChainCircuit {
    /// Build the SHA-256 chain circuit for a public message byte length using
    /// the default 128-bit security profile ([`LigeritoProfile::Fast`]).
    pub fn new(message_len: usize) -> Self {
        Self::with_profile(message_len, LigeritoProfile::default())
    }

    /// Build the SHA-256 chain circuit with an explicit [`LigeritoProfile`].
    pub fn with_profile(message_len: usize, profile: LigeritoProfile) -> Self {
        Self::build(message_len, profile, None)
    }

    /// Build the SHA-256 chain circuit for zero-knowledge proofs
    /// ([`Self::prove_zk`]): the same chain plus the mask table, over a
    /// registry with the free region of the zero-knowledge pad tape, under
    /// the `SecureZk` profile. The message stays private; the public words
    /// are the same as in the clear circuit (IV, padding constants, digest).
    pub fn new_zk(message_len: usize) -> Self {
        let plain = Self::build(
            message_len,
            LigeritoProfile::SecureZk,
            Some(FreeRegion::NONE),
        );
        let free = zk_free_region(&plain.shape);
        Self::build(message_len, LigeritoProfile::SecureZk, Some(free))
    }

    /// `zk`: `None` for the clear circuit, else the free region of the
    /// zero-knowledge circuit (the mask table is added).
    fn build(message_len: usize, profile: LigeritoProfile, zk: Option<FreeRegion>) -> Self {
        let padding = PaddingPlan::for_length(message_len);
        let n_blocks = padding.n_blocks;
        let (nu, n_sha_slots) = plan_layout(n_blocks, padding.has_partial_word());
        let capacity = 1usize << nu;

        let mut sb = ShapeBuilder::new(nu);
        if let Some(free) = zk {
            sb.free_region(free);
        }
        sb.prune_unwired();
        sb.open_public_columns();
        sb.pack_live_slots();

        let sha_gate = Sha256Gate::new();
        let sha_slots: Vec<SlotId> = (0..n_sha_slots).map(|_| sb.slot(sha_gate)).collect();
        let pad_slot = if padding.has_partial_word() {
            let gate = pad_word_gate(padding.rem, nu).expect("valid pad_word_gate");
            let id = sb.slot(gate.clone());
            Some((id, gate))
        } else {
            None
        };

        // Public prefix: IV words first (always indices 0, 1), followed by
        // deduplicated fixed padding constants.
        let mut fixed_public_values: Vec<F128> = Vec::new();
        let iv_vals = pack_state(&sha2::SHA256_IV);
        let iv_wires = [
            {
                fixed_public_values.push(iv_vals[0]);
                sb.fixed_public_input(iv_vals[0])
            },
            {
                fixed_public_values.push(iv_vals[1]);
                sb.fixed_public_input(iv_vals[1])
            },
        ];

        let mut pad_const_wires: Vec<(F128, Wire)> = Vec::new();
        let mut fixed_pad_wire = |sb: &mut ShapeBuilder, val: F128| -> Wire {
            if let Some(&(_, w)) = pad_const_wires.iter().find(|&&(v, _)| v == val) {
                return w;
            }
            fixed_public_values.push(val);
            let w = sb.fixed_public_input(val);
            pad_const_wires.push((val, w));
            w
        };

        // Pre-declare every fixed padding constant before any private inputs so
        // the input slice passed to `shape.run` is simply `[fixed..., private...]`.
        let mut partial_pad_wire: Option<Wire> = None;
        let mut fixed_tail_wires: Vec<Option<Wire>> = Vec::with_capacity(padding.tail_words.len());
        for &kind in &padding.tail_words {
            match kind {
                MessageWordKind::Private => unreachable!("tail words contain padding"),
                MessageWordKind::Partial { pad_const, .. } => {
                    let pw = fixed_pad_wire(&mut sb, pad_const);
                    partial_pad_wire = Some(pw);
                    fixed_tail_wires.push(None);
                }
                MessageWordKind::Fixed(val) => {
                    fixed_tail_wires.push(Some(fixed_pad_wire(&mut sb, val)));
                }
            }
        }

        // Private witness inputs: full 16-byte message words, plus one raw word
        // for the partial boundary word if `message_len % 16 != 0`.
        let full_msg_wires: Vec<Wire> = (0..padding.full_msg_words).map(|_| sb.input()).collect();
        let boundary_word_wire: Option<Wire> = if let Some((pad_id, _)) = &pad_slot {
            let raw_wire = sb.input();
            let pad_wire = partial_pad_wire.expect("partial word has a fixed padding constant");
            let out = sb.gate(*pad_id, &[raw_wire, pad_wire]);
            Some(out[0])
        } else {
            None
        };

        // Chain the N SHA-256 compressions: H_in[0] = IV, H_in[i+1] = H_out[i].
        let mut cv = iv_wires;
        for block_idx in 0..n_blocks {
            let slot = sha_slots[block_idx / capacity];
            let m_wires: [Wire; 4] = std::array::from_fn(|k| {
                let word_idx = 4 * block_idx + k;
                if word_idx < padding.full_msg_words {
                    full_msg_wires[word_idx]
                } else {
                    let tail_idx = word_idx - padding.full_msg_words;
                    match padding.tail_words[tail_idx] {
                        MessageWordKind::Private => unreachable!(),
                        MessageWordKind::Partial { .. } => {
                            boundary_word_wire.expect("partial word routed through pad_word_gate")
                        }
                        MessageWordKind::Fixed(_) => {
                            fixed_tail_wires[tail_idx].expect("fixed padding wire declared")
                        }
                    }
                }
            });
            let out = sb.gate(
                slot,
                &[cv[0], cv[1], m_wires[0], m_wires[1], m_wires[2], m_wires[3]],
            );
            cv = [out[0], out[1]];
        }

        // Publish final chaining value as the public 256-bit digest.
        sb.publish(cv[0]);
        sb.publish(cv[1]);

        // Zero-knowledge mode: the mask table after the application's slots
        // (the chain has no bus, so no bus blinding).
        let mask = zk.map(|_| MaskTable::add(&mut sb, nu, MaskGate::DEFAULT_ROWS));

        let shape = sb.finish().expect("SHA-256 chain circuit is well-formed");
        let plan = shape.fill_plan();

        Self {
            message_len,
            padding,
            nu,
            shape,
            plan,
            sha_slots,
            pad_slot,
            fixed_public_values,
            profile,
            mask,
        }
    }

    /// Public message byte length this circuit is specialized to.
    pub fn message_len(&self) -> usize {
        self.message_len
    }

    /// Number of SHA-256 compressions for a message of `message_len` bytes.
    pub fn compressions_for(message_len: usize) -> usize {
        PaddingPlan::for_length(message_len).n_blocks
    }

    /// Number of SHA-256 compression gates in the chain.
    pub fn n_compressions(&self) -> usize {
        self.padding.n_blocks
    }

    /// Uniform slot row-capacity exponent `nu` (each slot holds up to `2^nu` rows).
    pub fn nu(&self) -> usize {
        self.nu
    }

    /// Number of SHA-256 slots used in the registry.
    pub fn n_sha_slots(&self) -> usize {
        self.sha_slots.len()
    }

    /// Whether the circuit includes a `pad_word_gate` for a partial boundary word.
    pub fn has_pad_gate(&self) -> bool {
        self.pad_slot.is_some()
    }

    /// Underlying Flock [`CircuitShape`].
    pub fn shape(&self) -> &CircuitShape {
        &self.shape
    }

    /// Underlying [`UnionInstance`] for this circuit.
    pub fn union_instance(&self) -> UnionInstance<'_> {
        UnionInstance::new(&self.shape.registry, self.shape.counts.clone())
    }

    /// Ligerito PCS parameters for this circuit under its configured profile.
    pub fn pcs_params(&self, union: &UnionInstance<'_>) -> PcsParams {
        if self.mask.is_some() {
            return zk_pcs_params(union).expect("a SecureZk configuration for this size");
        }
        let m = union.dense_m();
        let log_batch_size = embedded_initial_k_or_default(m, self.profile);
        PcsParams {
            m,
            log_inv_rate: self.profile.log_inv_rate(),
            log_batch_size,
            profile: self.profile,
            num_lanes: union.commit_lanes(log_batch_size),
            merkle_hash: HashKind::Blake3,
            zk: false,
        }
    }

    /// Assemble the public word segment for a claimed 32-byte digest.
    pub fn public_segment(&self, digest: &[u8; 32]) -> Vec<F128> {
        let mut public = Vec::with_capacity(self.fixed_public_values.len() + 2);
        public.extend_from_slice(&self.fixed_public_values);
        public.extend_from_slice(&digest_bytes_to_words(digest));
        public
    }

    /// Assemble the full input vector (`[fixed_public..., private_message...]`)
    /// for evaluating the circuit on `message`.
    fn build_inputs(&self, message: &[u8]) -> Vec<F128> {
        assert_eq!(
            message.len(),
            self.message_len,
            "message length {} does not match circuit length {}",
            message.len(),
            self.message_len
        );
        let n_priv = self.padding.full_msg_words + usize::from(self.padding.has_partial_word());
        let mut inputs = Vec::with_capacity(self.fixed_public_values.len() + n_priv);
        inputs.extend_from_slice(&self.fixed_public_values);
        for w in 0..self.padding.full_msg_words {
            let chunk: &[u8; 16] = message[16 * w..16 * w + 16].try_into().unwrap();
            inputs.push(pack_chunk16_bytes(chunk));
        }
        if self.padding.has_partial_word() {
            let mut buf = [0u8; 16];
            let start = 16 * self.padding.full_msg_words;
            buf[..self.padding.rem].copy_from_slice(&message[start..]);
            inputs.push(pack_chunk16_bytes(&buf));
        }
        inputs
    }

    /// Evaluate the circuit online to produce gate rows and public words.
    pub fn evaluate_witness(&self, message: &[u8]) -> (CircuitWitness, [u8; 32]) {
        let inputs = self.build_inputs(message);
        let witness = self.shape.run_filled_deferred(&self.plan, &inputs, &[]);
        let n_pub = witness.public.len();
        let digest = digest_words_to_bytes([witness.public[n_pub - 2], witness.public[n_pub - 1]]);
        (witness, digest)
    }

    /// Lincheck circuits in registry slot order.
    fn lincheck_circuits(&self) -> Vec<&dyn LincheckCircuit> {
        let mut by_slot: Vec<(usize, &dyn LincheckCircuit)> = Vec::new();
        for &id in &self.sha_slots {
            by_slot.push((self.shape.registry_slot(id), Sha256Gate::lincheck_circuit()));
        }
        if let Some((id, gate)) = &self.pad_slot {
            by_slot.push((
                self.shape.registry_slot(*id),
                gate.r1cs().csc_lincheck_circuit(),
            ));
        }
        if let Some(mask) = &self.mask {
            by_slot.push((
                self.shape.registry_slot(mask.slot()),
                mask.lincheck_circuit(),
            ));
        }
        by_slot.sort_by_key(|&(reg, _)| reg);
        by_slot.into_iter().map(|(_, lc)| lc).collect()
    }

    /// Whether this is the zero-knowledge circuit ([`Self::new_zk`]).
    pub fn is_zk(&self) -> bool {
        self.mask.is_some()
    }

    /// The application's slot inputs in registry order, `None` at the mask
    /// table's slot (zero-knowledge circuit only).
    fn zk_slot_inputs<'a>(
        &'a self,
        witness: &'a CircuitWitness,
    ) -> Vec<Option<UnionSlotProverInput<'a>>> {
        let n = self.shape.registry.num_types();
        let mut slots: Vec<Option<UnionSlotProverInput<'a>>> = (0..n).map(|_| None).collect();
        let nu = self.nu;
        for &id in &self.sha_slots {
            let rows = witness.rows::<Sha256Gate>(id);
            slots[self.shape.registry_slot(id)] = Some(UnionSlotProverInput::in_place(
                move |dst| Sha256Gate::pack_into(rows, nu, dst),
                Sha256Gate::lincheck_circuit(),
            ));
        }
        if let Some((id, gate)) = &self.pad_slot {
            let rows = witness.rows::<BooleanGate>(*id);
            slots[self.shape.registry_slot(*id)] = Some(UnionSlotProverInput::in_place(
                move |dst| gate.pack_into(rows, dst),
                gate.r1cs().csc_lincheck_circuit(),
            ));
        }
        slots
    }

    /// Prove in zero-knowledge mode that the private `message` hashes to the
    /// returned digest. The circuit must come from [`Self::new_zk`]. All
    /// prover randomness comes from the operating system's generator.
    pub fn prove_zk(
        &self,
        message: &[u8],
    ) -> Result<(ZkCircuitProofBundle, [u8; 32]), ZkProveError> {
        self.prove_zk_with(message, ZkRandomness::fresh, ZkProveOptions::default())
            .map(|(p, d)| (p.bundle, d))
    }

    /// [`Self::prove_zk`] with an explicit randomness source and options (one
    /// new instance per attempt; tests use seeded or coupled instances).
    pub fn prove_zk_with(
        &self,
        message: &[u8],
        source: impl FnMut() -> ZkRandomness,
        options: ZkProveOptions,
    ) -> Result<(ZkProved, [u8; 32]), ZkProveError> {
        let mask = self
            .mask
            .as_ref()
            .expect("a zero-knowledge circuit (new_zk)");
        let (witness, digest) = self.evaluate_witness(message);
        let union = self.union_instance();
        let pcs = self.pcs_params(&union);
        let mut challenger = FsChallenger::new(FIAT_SHAMIR_DOMAIN);
        prove_zk(
            &self.shape,
            mask,
            &witness.public,
            &pcs,
            || self.zk_slot_inputs(&witness),
            source,
            options,
            &mut challenger,
        )
        .map(|p| (p, digest))
    }

    /// [`Self::prove_zk_with`] with a caller-supplied challenger (tests fix
    /// the verifier's coins this way).
    #[doc(hidden)]
    pub fn prove_zk_with_challenger<Ch: flock_core::challenger::Challenger + Clone>(
        &self,
        message: &[u8],
        source: impl FnMut() -> ZkRandomness,
        options: ZkProveOptions,
        challenger: &mut Ch,
    ) -> Result<ZkProved, ZkProveError> {
        let mask = self
            .mask
            .as_ref()
            .expect("a zero-knowledge circuit (new_zk)");
        let (witness, _) = self.evaluate_witness(message);
        let union = self.union_instance();
        let pcs = self.pcs_params(&union);
        prove_zk(
            &self.shape,
            mask,
            &witness.public,
            &pcs,
            || self.zk_slot_inputs(&witness),
            source,
            options,
            challenger,
        )
    }

    /// Verify a zero-knowledge proof against a claimed 32-byte digest.
    pub fn verify_zk(
        &self,
        digest: &[u8; 32],
        bundle: &ZkCircuitProofBundle,
    ) -> Result<(), ZkVerifyError> {
        let mut challenger = FsChallenger::new(FIAT_SHAMIR_DOMAIN);
        self.verify_zk_with_challenger(digest, bundle, &mut challenger)
    }

    /// [`Self::verify_zk`] with a caller-supplied challenger.
    #[doc(hidden)]
    pub fn verify_zk_with_challenger<Ch: flock_core::challenger::Challenger>(
        &self,
        digest: &[u8; 32],
        bundle: &ZkCircuitProofBundle,
        challenger: &mut Ch,
    ) -> Result<(), ZkVerifyError> {
        let mask = self
            .mask
            .as_ref()
            .expect("a zero-knowledge circuit (new_zk)");
        let union = self.union_instance();
        let pcs = self.pcs_params(&union);
        let public = self.public_segment(digest);
        let linchecks = self.lincheck_circuits();
        verify_zk(
            &self.shape,
            mask,
            &linchecks,
            &public,
            bundle,
            &pcs,
            challenger,
        )
        .map(|_| ())
    }

    /// The mask table of the zero-knowledge circuit.
    pub fn mask_table(&self) -> Option<&MaskTable> {
        self.mask.as_ref()
    }

    /// Build in-place slot prover inputs from owned per-slot row vectors.
    fn prove_from_slot_rows(
        &self,
        sha_rows: &[Vec<Compression>],
        pad_rows: Option<&[Box<[F128]>]>,
        public: &[F128],
    ) -> Sha256ChainProof {
        assert_eq!(sha_rows.len(), self.sha_slots.len());
        let union = self.union_instance();
        let pcs = self.pcs_params(&union);
        let nu = self.nu;

        let mut by_slot: Vec<(usize, UnionSlotProverInput<'_>)> = Vec::new();
        for (&id, rows) in self.sha_slots.iter().zip(sha_rows.iter()) {
            let rows_slice: &[Compression] = rows.as_slice();
            by_slot.push((
                self.shape.registry_slot(id),
                UnionSlotProverInput::in_place(
                    move |dst| Sha256Gate::pack_into(rows_slice, nu, dst),
                    Sha256Gate::lincheck_circuit(),
                ),
            ));
        }
        if let Some((id, gate)) = &self.pad_slot {
            let rows_slice = pad_rows.expect("pad_rows required when circuit has pad_slot");
            by_slot.push((
                self.shape.registry_slot(*id),
                UnionSlotProverInput::in_place(
                    move |dst| gate.pack_into(rows_slice, dst),
                    gate.r1cs().csc_lincheck_circuit(),
                ),
            ));
        }
        by_slot.sort_by_key(|&(reg, _)| reg);
        let slot_inputs: Vec<UnionSlotProverInput<'_>> =
            by_slot.into_iter().map(|(_, inp)| inp).collect();

        let mut challenger = FsChallenger::new(FIAT_SHAMIR_DOMAIN);
        let (proof, commitment, _claims) = prove_fast_ligerito_union_circuit(
            &union,
            &self.shape.circuit,
            public,
            &pcs,
            slot_inputs,
            Vec::new(),
            &mut challenger,
        );
        Sha256ChainProof { commitment, proof }
    }

    /// Prove that the private `message` hashes under SHA-256 to the returned
    /// public 32-byte digest.
    pub fn prove(&self, message: &[u8]) -> (Sha256ChainProof, [u8; 32]) {
        assert!(
            !self.is_zk(),
            "a zero-knowledge circuit is proved with prove_zk"
        );
        let (witness, digest) = self.evaluate_witness(message);
        let union = self.union_instance();
        let pcs = self.pcs_params(&union);
        let nu = self.nu;

        let mut by_slot: Vec<(usize, UnionSlotProverInput<'_>)> = Vec::new();
        for &id in &self.sha_slots {
            let rows = witness.rows::<Sha256Gate>(id);
            by_slot.push((
                self.shape.registry_slot(id),
                UnionSlotProverInput::in_place(
                    move |dst| Sha256Gate::pack_into(rows, nu, dst),
                    Sha256Gate::lincheck_circuit(),
                ),
            ));
        }
        if let Some((id, gate)) = &self.pad_slot {
            let rows = witness.rows::<BooleanGate>(*id);
            by_slot.push((
                self.shape.registry_slot(*id),
                UnionSlotProverInput::in_place(
                    move |dst| gate.pack_into(rows, dst),
                    gate.r1cs().csc_lincheck_circuit(),
                ),
            ));
        }
        by_slot.sort_by_key(|&(reg, _)| reg);
        let slot_inputs: Vec<UnionSlotProverInput<'_>> =
            by_slot.into_iter().map(|(_, inp)| inp).collect();

        let mut challenger = FsChallenger::new(FIAT_SHAMIR_DOMAIN);
        let (proof, commitment, _claims) = prove_fast_ligerito_union_circuit(
            &union,
            &self.shape.circuit,
            &witness.public,
            &pcs,
            slot_inputs,
            Vec::new(),
            &mut challenger,
        );
        (Sha256ChainProof { commitment, proof }, digest)
    }

    /// Verify a [`Sha256ChainProof`] against a claimed 32-byte SHA-256 digest.
    pub fn verify(
        &self,
        digest: &[u8; 32],
        proof: &Sha256ChainProof,
    ) -> Result<(), FlockVerifyError> {
        let union = self.union_instance();
        let pcs = self.pcs_params(&union);
        let public = self.public_segment(digest);
        let linchecks = self.lincheck_circuits();
        let mut challenger = FsChallenger::new(FIAT_SHAMIR_DOMAIN);
        verify_ligerito_union_circuit(
            &union,
            &self.shape.circuit,
            &public,
            &linchecks,
            &proof.commitment,
            &proof.proof,
            &pcs,
            &mut challenger,
        )
        .map(|_| ())
    }

    /// Prove with caller-supplied mutations to the witness rows and/or claimed
    /// digest. Intended for adversarial tamper tests.
    pub fn prove_tampered(
        &self,
        message: &[u8],
        digest_override: Option<[u8; 32]>,
        mutate_sha: impl FnOnce(&mut [Vec<Compression>]),
        mutate_pad: impl FnOnce(&mut [Box<[F128]>]),
    ) -> (Sha256ChainProof, [u8; 32]) {
        let (witness, honest_digest) = self.evaluate_witness(message);
        let mut sha_rows: Vec<Vec<Compression>> = self
            .sha_slots
            .iter()
            .map(|&id| witness.rows::<Sha256Gate>(id).to_vec())
            .collect();
        let mut pad_rows: Option<Vec<Box<[F128]>>> = self
            .pad_slot
            .as_ref()
            .map(|(id, _)| witness.rows::<BooleanGate>(*id).to_vec());

        mutate_sha(&mut sha_rows);
        if let Some(pr) = pad_rows.as_mut() {
            mutate_pad(pr);
        }

        let claimed_digest = digest_override.unwrap_or(honest_digest);
        let public = self.public_segment(&claimed_digest);
        let proof = self.prove_from_slot_rows(&sha_rows, pad_rows.as_deref(), &public);
        (proof, claimed_digest)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use ::sha2::{Digest, Sha256};

    use super::*;
    use crate::{
        encoding::digest_to_hex,
        exclude::{apply_exclusions, parse_exclusions},
    };

    fn ref_sha256(data: &[u8]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(data);
        h.finalize().into()
    }

    fn deterministic_bytes(len: usize) -> Vec<u8> {
        let mut x = 0x5EED_CAFE_1234_5678u64 ^ (len as u64);
        (0..len)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (x >> 33) as u8
            })
            .collect()
    }

    fn read_peak_rss_kib() -> Option<u64> {
        flock_core::memstat::peak_rss_kib()
    }

    #[test]
    fn padding_and_reference_lengths_prove_and_verify() {
        let lengths = [0usize, 1, 55, 56, 63, 64, 119, 120, 1000];
        for len in lengths {
            let msg = deterministic_bytes(len);
            let expected = ref_sha256(&msg);
            let circuit = Sha256ChainCircuit::new(len);
            let (proof, digest) = circuit.prove(&msg);
            assert_eq!(
                digest,
                expected,
                "digest mismatch for len={len}: got {}, want {}",
                digest_to_hex(&digest),
                digest_to_hex(&expected)
            );
            circuit
                .verify(&digest, &proof)
                .unwrap_or_else(|e| panic!("honest proof rejected for len={len}: {e:?}"));
            flock_core::scratch::clear();
        }
    }

    #[test]
    fn tampered_witness_message_bit_or_digest_fails() {
        // Length 55 exercises a partial 128-bit boundary word containing private
        // message bytes, the 0x80 marker, and the 64-bit bit length; length 120
        // exercises multi-block chaining plus a two-block padding tail.
        let msg = deterministic_bytes(120);
        let circuit = Sha256ChainCircuit::new(msg.len());
        let (honest_proof, honest_digest) = circuit.prove(&msg);
        circuit
            .verify(&honest_digest, &honest_proof)
            .expect("honest proof must verify");

        // (1) Tamper one bit of the claimed digest during verification.
        let mut bad_digest = honest_digest;
        bad_digest[0] ^= 0x01;
        assert!(
            circuit.verify(&bad_digest, &honest_proof).is_err(),
            "verification must reject a tampered digest"
        );

        // (2) Tamper one witness message bit in block 0 while keeping block 1+
        // and the claimed digest unchanged: each SHA-256 gate remains valid
        // locally, but the H_out[0] == H_in[1] chain wiring breaks.
        let (tampered_chain_proof, _) = circuit.prove_tampered(
            &msg,
            None,
            |sha_rows| {
                sha_rows[0][0].1[0] ^= 1;
            },
            |_| {},
        );
        assert!(
            circuit
                .verify(&honest_digest, &tampered_chain_proof)
                .is_err(),
            "verification must reject a proof with one witness message bit flipped"
        );

        // (3) Re-hash a message with one bit flipped end-to-end (valid chain)
        // while claiming the original digest: final published digest breaks.
        let mut msg_flipped = msg.clone();
        msg_flipped[7] ^= 0x80;
        let (rehashed_proof, _) =
            circuit.prove_tampered(&msg_flipped, Some(honest_digest), |_| {}, |_| {});
        assert!(
            circuit.verify(&honest_digest, &rehashed_proof).is_err(),
            "verification must reject a valid chain whose digest disagrees with the claimed digest"
        );

        // (4) Tamper a padding bit inside a partial 128-bit boundary word
        // (L = 55: word 3 holds 7 message bytes + 0x80 + 8-byte length) and
        // claim the resulting bogus SHA-256 digest: pad_word_gate wiring must
        // reject the forged padding even when the claimed digest matches the
        // corrupted compression output.
        let msg55 = deterministic_bytes(55);
        let circuit55 = Sha256ChainCircuit::new(55);
        let (_, mut bogus_rows) = {
            let (w, d) = circuit55.evaluate_witness(&msg55);
            (d, w.rows::<Sha256Gate>(circuit55.sha_slots[0]).to_vec())
        };
        // Flip the LSB of the 64-bit length field in M[15] (word 3).
        bogus_rows[0].1[15] ^= 1;
        let bogus_h_out = sha2::sha256_compress(&bogus_rows[0].0, &bogus_rows[0].1);
        let bogus_digest = crate::encoding::state_to_digest_bytes(&bogus_h_out);
        let (forged_pad_proof, _) = circuit55.prove_tampered(
            &msg55,
            Some(bogus_digest),
            |sha_rows| {
                sha_rows[0][0].1[15] ^= 1;
            },
            |_| {},
        );
        assert!(
            circuit55.verify(&bogus_digest, &forged_pad_proof).is_err(),
            "verification must reject a forged padding bit inside a partial 128-bit word"
        );

        flock_core::scratch::clear();
    }

    #[test]
    #[ignore = "hashes pixel10-1.jpg (~21.9k SHA-256 compressions); run explicitly with --ignored --nocapture"]
    fn pixel10_c2pa_exclusion_hash_proves_and_verifies() {
        let corpus_dir = std::env::var("CORPUS_DIR")
            .or_else(|_| std::env::var("VERBATIM_CORPUS_DIR"))
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../corpus/real"));
        let path = corpus_dir.join("pixel10-1.jpg");
        assert!(path.exists(), "expected corpus image at {}", path.display());
        let raw = std::fs::read(&path).expect("read pixel10-1.jpg");
        let excl = parse_exclusions("6:11572,11596:4924,17126:1158,18288:65458,83750:7742")
            .expect("parse exclusions");
        let hashed_bytes = apply_exclusions(&raw, &excl).expect("apply exclusions");

        let t_setup = Instant::now();
        let circuit = Sha256ChainCircuit::new(hashed_bytes.len());
        let setup_s = t_setup.elapsed().as_secs_f64();

        let t_prove = Instant::now();
        let (proof, digest) = circuit.prove(&hashed_bytes);
        let prove_s = t_prove.elapsed().as_secs_f64();

        let expected_hex = "fa08f733d42eadab458e6aad3533802caec50b6f1f630c584bb115e2e8f0e1d5";
        let got_hex = digest_to_hex(&digest);
        assert_eq!(got_hex, expected_hex, "digest mismatch for pixel10-1.jpg");

        let t_verify = Instant::now();
        circuit
            .verify(&digest, &proof)
            .expect("pixel10-1.jpg proof must verify");
        let verify_s = t_verify.elapsed().as_secs_f64();

        let proof_bytes = proof.serialized_size();
        let peak_rss_kib = read_peak_rss_kib();
        eprintln!(
            "pixel10-1.jpg: bytes={} compressions={} nu={} sha_slots={} setup={:.3}s prove={:.3}s verify={:.3}s proof={} B peak_rss={:?} KiB digest={}",
            hashed_bytes.len(),
            circuit.n_compressions(),
            circuit.nu(),
            circuit.n_sha_slots(),
            setup_s,
            prove_s,
            verify_s,
            proof_bytes,
            peak_rss_kib,
            got_hex,
        );
        flock_core::scratch::clear();
    }
}
