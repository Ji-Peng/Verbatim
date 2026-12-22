//! PCS commit phase: pack → RS encode (additive NTT) → Merkle root.
//!
//! Uses [`AdditiveNttF128`], the binius-style LCH NTT with neighbors-last
//! pairing. The commit produces a non-systematic RS codeword (treating the
//! packed witness as novel-basis coefficients, zero-padded to the larger
//! domain, then forward-NTT'd).
//!
//! ## Layout
//!
//! With parameters `(m, log_inv_rate)`:
//! - `log_msg_len = m − LOG_PACKING` (= log2 of packed witness length)
//! - `k_code      = log_msg_len + log_inv_rate` (= log2 of codeword length)
//!
//! The codeword is a flat sequence of `2^k_code` F_{2^128} elements. Each
//! Merkle leaf is **one** F_{2^128} element = 16 bytes.

use core::{mem::size_of, slice::from_raw_parts};
use std::{env::var_os, mem::take, ptr::write_bytes, thread::scope};

use merkle::{cap_layer, merkle_tree, merkle_tree_salted};
use rayon::{
    current_num_threads,
    prelude::{
        IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator, ParallelSlice,
        ParallelSliceMut,
    },
};
use serde::{Deserialize, Serialize};

use crate::{
    alloc_uninit_f128_vec,
    element_r1cs::Grinding,
    field::F128,
    lincheck::LincheckGrinding,
    matrix_fold::FoldGrinding,
    merkle::{self, Hash, HashKind},
    ntt::{AdditiveNttF128, DeepPassHook},
    pcs::{
        OpeningGrinding,
        ligerito::{
            LigeritoProfile, ProverConfig, VerifierConfig, ZK_MASK_LANES, prover_config_for,
            udr_queries, verifier_config_for,
        },
        pack::LOG_PACKING,
        stratified::LevelSchedule,
    },
    product_gkr::BatchedGrinding,
    scratch::{ZkScratchGuard, give_f128, give_f128_unchecked, take_f128, try_take_f128},
    zerocheck::ZerocheckGrinding,
    zk::{ZkRandomness, ZkStream, wipe_vec},
};

/// PCS configuration. Polynomial-basis subspace `{1, x, x², …}` for the NTT.
///
/// Interleaved RS: the packed witness is split into `2^log_batch_size`
/// independent sub-NTTs of size `2^log_dim` each. Each Merkle leaf holds one
/// codeword position across all `2^log_batch_size` lanes
/// (`2^log_batch_size · 16` bytes per leaf). This trades leaf-call SHA-256
/// overhead (was 16 B leaves, now 512 B leaves at default `log_batch_size=5`)
/// for much fewer Merkle nodes and better scaling to large `m`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PcsParams {
    pub m: usize,
    pub log_inv_rate: usize,
    /// Number of parallel sub-NTTs = `2^log_batch_size`. Default 5 (= 32 lanes).
    pub log_batch_size: usize,
    /// Ligerito parameter profile (fast/slim/secure). Selects which embedded
    /// security config (queries, OOD samples, grinding schedule) drives the
    /// PCS opening; must agree with `log_inv_rate`
    /// (`profile.log_inv_rate() == log_inv_rate`). Defaults to `Fast`.
    #[serde(default)]
    pub profile: LigeritoProfile,
    /// **Lane layout** of the committed grid. `None` (the default) is the
    /// power-of-two scheme: all `2^log_batch_size` lanes, lane = the LOW
    /// index bits (lane `l` holds words `l, l + 2^log_batch_size, …`).
    ///
    /// `Some(t)` with `1 ≤ t ≤ 2^log_batch_size` is the LANE-MAJOR layout
    /// ([`commit_lane_major`]): lane = the HIGH index bits (lane `l` is the
    /// contiguous block `q[l·2^log_dim .. (l+1)·2^log_dim)`), and only the
    /// first `t` lanes are committed, so the encode + Merkle work of the
    /// `2^log_batch_size − t` zero lanes disappears. The per-lane codeword
    /// length (`n_positions = 2^k_code`, hence `n_leaves`) is UNCHANGED; only
    /// the leaf width (`t` F128 = `t·16` bytes) and the total codeword length
    /// shrink. The Ligerito `initial_k` stays `log_batch_size`; lanes
    /// `[t, 2^log_batch_size)` are definitionally zero on the opening side.
    ///
    /// `Some(2^log_batch_size)` is lane-major too — a full grid in the
    /// rotated order, NOT the `None` grid: the opener and every verifier
    /// read the layout from [`Self::lane_major`], never from `t`. (Only the
    /// low-bit [`commit`] function ignores `num_lanes` at full width.)
    #[serde(default)]
    pub num_lanes: Option<usize>,
    /// Hash backing the Merkle commitment. Defaults to SHA-256, so params
    /// serialized before this option existed deserialize unchanged.
    ///
    /// The verifier must be given the same value the prover committed under —
    /// it is carried in [`Commitment`] alongside the root for exactly that
    /// reason.
    #[serde(default)]
    pub merkle_hash: HashKind,
    /// Zero-knowledge mode (see [`crate::zk`]). Off by default; with the flag
    /// off every proof and transcript is byte-identical to one made before
    /// the flag existed. When on, the union statement binding absorbs
    /// [`crate::zk::ZK_STATEMENT_LABEL`], so a proof never verifies under the
    /// other mode.
    ///
    /// The verifier takes the mode from its own expected parameters, which
    /// must equal the commitment's. The flag is **not serialized**, so the
    /// bincode encoding of parameters and commitments is unchanged; a
    /// deserialized commitment always reads as "off" and therefore fails the
    /// parameter check of a verifier that expects zero knowledge (it fails
    /// closed). A serialized format that carries the mode belongs to the
    /// versioned proof-bundle format.
    #[serde(skip)]
    pub zk: bool,
}

impl PcsParams {
    /// Canonical fixed-width encoding of every field, `zk` included: seven
    /// little-endian `u64` words `m`, `log_inv_rate`, `log_batch_size`, the
    /// profile code, `num_lanes` (`0` for `None`; a lane count is at least
    /// one), the Merkle hash code and the zero-knowledge flag. Unlike the
    /// serialized form it is independent of serde and `Debug` formatting, so
    /// it can be absorbed into a transcript or hashed into a cache key.
    pub fn canonical_bytes(&self) -> [u8; 56] {
        let profile = match self.profile {
            LigeritoProfile::Fast => 0u64,
            LigeritoProfile::Fast100 => 1,
            LigeritoProfile::Slim => 2,
            LigeritoProfile::Slim100 => 3,
            LigeritoProfile::Secure => 4,
            LigeritoProfile::SecureZk => 5,
        };
        let hash = match self.merkle_hash {
            HashKind::Sha256 => 0u64,
            HashKind::Blake3 => 1,
        };
        let words = [
            self.m as u64,
            self.log_inv_rate as u64,
            self.log_batch_size as u64,
            profile,
            self.num_lanes.map_or(0, |t| t as u64),
            hash,
            u64::from(self.zk),
        ];
        let mut out = [0u8; 56];
        for (dst, w) in out.as_chunks_mut::<8>().0.iter_mut().zip(words) {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Grinding policy for the Boolean zerocheck PIOP.
    ///
    /// `Fast`, `Slim`, `Secure` and `SecureZk` enable strict 128-bit
    /// work-normalized grinding for this challenge family. The `*100`
    /// compatibility profiles retain the historical transcript shape.
    /// Boolean, element, and PCS-transport policies are selected independently
    /// because they protect Fiat--Shamir challenges with different degree
    /// bounds. Ligerito derives its own schedule from the selected profile.
    pub fn zerocheck_grinding(&self) -> ZerocheckGrinding {
        match (self.profile, self.zk) {
            (LigeritoProfile::SecureZk, true) => ZerocheckGrinding::secure_zk(),
            (
                LigeritoProfile::Fast
                | LigeritoProfile::Slim
                | LigeritoProfile::Secure
                | LigeritoProfile::SecureZk,
                _,
            ) => ZerocheckGrinding::per_challenge_128(),
            (LigeritoProfile::Fast100 | LigeritoProfile::Slim100, _) => {
                ZerocheckGrinding::disabled()
            }
        }
    }

    /// Grinding policy for the Boolean lincheck PIOP.
    ///
    /// Kept separate from [`Self::zerocheck_grinding`] because the two
    /// protocols have different challenge degrees and therefore different
    /// schedules. `Fast`, `Slim`, and `Secure` enable both; `SecureZk` with
    /// `zk = true` raises every site to [`crate::zk::ZK_SITE_TARGET_BITS`]
    /// work bits; the `*100` profiles retain their legacy transcript shape.
    pub fn lincheck_grinding(&self) -> LincheckGrinding {
        match (self.profile, self.zk) {
            (LigeritoProfile::SecureZk, true) => LincheckGrinding::secure_zk(),
            (
                LigeritoProfile::Fast
                | LigeritoProfile::Slim
                | LigeritoProfile::Secure
                | LigeritoProfile::SecureZk,
                _,
            ) => LincheckGrinding::per_challenge_128(),
            (LigeritoProfile::Fast100 | LigeritoProfile::Slim100, _) => {
                LincheckGrinding::disabled()
            }
        }
    }

    /// Grinding policy for the large-field element/dense PIOP.
    pub fn element_grinding(&self) -> Grinding {
        match self.profile {
            LigeritoProfile::Fast
            | LigeritoProfile::Slim
            | LigeritoProfile::Secure
            | LigeritoProfile::SecureZk => Grinding::per_challenge_128(),
            LigeritoProfile::Fast100 | LigeritoProfile::Slim100 => Grinding::disabled(),
        }
    }

    /// Grinding policy for the ring-switch / merged-jagged PCS transport.
    ///
    /// This is deliberately separate from Ligerito's own query and fold
    /// policy: the challenges here are sampled before the recursive PCS is
    /// entered, and their algebraic degrees come from the ring-switch and
    /// jagged reductions rather than the proximity protocol.
    pub fn opening_grinding(&self) -> OpeningGrinding {
        match (self.profile, self.zk) {
            (LigeritoProfile::SecureZk, true) => OpeningGrinding::secure_zk(),
            (
                LigeritoProfile::Fast
                | LigeritoProfile::Slim
                | LigeritoProfile::Secure
                | LigeritoProfile::SecureZk,
                _,
            ) => OpeningGrinding::per_challenge_128(),
            (LigeritoProfile::Fast100 | LigeritoProfile::Slim100, _) => OpeningGrinding::disabled(),
        }
    }

    /// Grinding policy for the circuit-wiring Product-GKR permutation check.
    ///
    /// Zero-knowledge mode (`SecureZk` with `zk = true`) uses two independent
    /// post-commitment `F_{2^128}` fingerprint challenges per grand product
    /// (`WiringProofZk`), eliminating fingerprint PoW grinding while keeping
    /// per-round grinding on the shared GKR reduction.
    pub fn product_gkr_grinding(&self) -> BatchedGrinding {
        match (self.profile, self.zk) {
            (LigeritoProfile::SecureZk, true) => BatchedGrinding::secure_zk(),
            (
                LigeritoProfile::Fast
                | LigeritoProfile::Slim
                | LigeritoProfile::Secure
                | LigeritoProfile::SecureZk,
                _,
            ) => BatchedGrinding::per_challenge_128(),
            (LigeritoProfile::Fast100 | LigeritoProfile::Slim100, _) => BatchedGrinding::disabled(),
        }
    }

    /// Grinding policy for recursive dense/sigma/jagged accumulation folds.
    pub fn matrix_fold_grinding(&self) -> FoldGrinding {
        match self.profile {
            LigeritoProfile::Fast
            | LigeritoProfile::Slim
            | LigeritoProfile::Secure
            | LigeritoProfile::SecureZk => FoldGrinding::per_challenge_128(),
            LigeritoProfile::Fast100 | LigeritoProfile::Slim100 => FoldGrinding::disabled(),
        }
    }

    /// Total log message length (= log2 packed witness length).
    pub fn log_msg_len(&self) -> usize {
        self.m - LOG_PACKING
    }
    /// Per-sub-NTT log dimension (= number of "position" coords).
    pub fn log_dim(&self) -> usize {
        self.log_msg_len() - self.log_batch_size
    }
    /// Codeword size (log) per sub-NTT.
    pub fn k_code(&self) -> usize {
        self.log_dim() + self.log_inv_rate
    }
    /// Number of Merkle leaves (= per-sub-NTT codeword length).
    pub fn n_positions(&self) -> usize {
        1usize << self.k_code()
    }
    /// Number of interleaved lanes actually committed: `num_lanes` when set
    /// (integer-lane commit), else `2^log_batch_size` (the full power-of-two
    /// scheme). Always in `[1, 2^log_batch_size]`.
    pub fn num_ntts(&self) -> usize {
        self.num_lanes.unwrap_or(1usize << self.log_batch_size)
    }
    /// Whether the committed grid is lane-major (lane = high index bits):
    /// exactly when `num_lanes` is set, whatever its value. The opening and
    /// every verifier — native and in-circuit — dispatch on this.
    pub fn lane_major(&self) -> bool {
        self.num_lanes.is_some()
    }
    /// Committed message length in F_{2^128} words = `num_ntts() · 2^log_dim`.
    /// Equals `2^log_msg_len` on the power-of-two path (`num_lanes == None`).
    pub fn msg_len_f128(&self) -> usize {
        self.num_ntts() << self.log_dim()
    }
    /// Total codeword length in F_{2^128} elements
    /// (= `n_positions() * num_ntts()`).
    pub fn codeword_len_f128(&self) -> usize {
        self.n_positions() * self.num_ntts()
    }
    /// Number of initial-tree Merkle leaves = per-lane codeword length
    /// `2^k_code` (= `n_positions()`). UNCHANGED by the integer-lane commit —
    /// only the leaf WIDTH shrinks, not the leaf count.
    pub fn n_leaves(&self) -> usize {
        self.n_positions()
    }
    /// Merkle leaf size in bytes = `num_ntts() * 16`.
    pub fn leaf_size_bytes(&self) -> usize {
        self.num_ntts() * size_of::<F128>()
    }

    /// Ligerito prover config for these params.
    ///
    /// Prefer this over calling [`ligerito::prover_config_for`] directly: the
    /// embedded security config carries its own `hash` field, but the Merkle
    /// hash the opening must use is the one the *commitment* was built under.
    /// This stamps `self.merkle_hash` over it, so the L0 tree and every
    /// recursive level cannot end up on different hashes.
    ///
    /// [`ligerito::prover_config_for`]: crate::pcs::ligerito::prover_config_for
    pub fn ligerito_prover_config(&self) -> Result<ProverConfig, String> {
        let mut cfg = prover_config_for(self.log_msg_len(), self.log_batch_size, self.profile)?;
        cfg.merkle_hash = self.merkle_hash;
        Ok(cfg)
    }

    /// Verifier-side counterpart to [`Self::ligerito_prover_config`], stamped
    /// with the same Merkle hash for the same reason.
    pub fn ligerito_verifier_config(&self) -> Result<VerifierConfig, String> {
        let mut cfg = verifier_config_for(self.log_msg_len(), self.log_batch_size, self.profile)?;
        cfg.merkle_hash = self.merkle_hash;
        Ok(cfg)
    }

    /// `R`, the number of random coefficients each committed lane carries at
    /// level 0 in zero-knowledge mode: the level-0 query masks, the two claim
    /// masks and two pads per merged sum-check round. `None` unless the
    /// profile is [`LigeritoProfile::SecureZk`] and its configuration exists.
    pub fn zk_ext_len(&self) -> Option<usize> {
        self.zk_level_zero_layout().map(|l| l.min_ext_len())
    }

    /// The coordinates of the level-0 extension in zero-knowledge mode (see
    /// [`Self::zk_ext_len`]).
    pub fn zk_level_zero_layout(&self) -> Option<crate::pcs::LevelZeroExtLayout> {
        if self.profile != LigeritoProfile::SecureZk {
            return None;
        }
        let cfg = self.ligerito_prover_config().ok()?;
        let layout = crate::pcs::LevelZeroExtLayout::new(cfg.queries[0], self.log_msg_len());
        (layout.min_ext_len() <= 1usize << cfg.initial_log_msg_cols).then_some(layout)
    }

    /// Cap depth of the L0 commitment tree — the opener config's own rule
    /// ([`ligerito::ProverConfig::level_zero_cap_depth`]): the stratified schedule's
    /// cap when the config opts in, else the legacy `min(⌈log2 q₀⌉,
    /// k_code)`. The `udr_queries` fallback mirrors the opener's config
    /// fallback, so commit-time cap sizing always agrees with the opener.
    pub fn level_zero_cap_depth(&self) -> usize {
        match self.ligerito_prover_config() {
            Ok(cfg) => cfg.level_zero_cap_depth(),
            // The fallback mirrors `default_config`, which is stratified
            // since the flip: the schedule of the udr count.
            Err(_) => {
                LevelSchedule::decompose(udr_queries(self.log_inv_rate), self.k_code()).cap_depth()
            }
        }
    }

    fn validate(&self) {
        assert!(
            self.m >= LOG_PACKING + self.log_batch_size,
            "m={} too small (need m ≥ LOG_PACKING + log_batch_size = {})",
            self.m,
            LOG_PACKING + self.log_batch_size,
        );
        assert!(
            self.log_inv_rate >= 1,
            "log_inv_rate must be ≥ 1 for a non-trivial RS code",
        );
        if let Some(t) = self.num_lanes {
            assert!(
                t >= 1 && t <= (1usize << self.log_batch_size),
                "num_lanes={t} out of range [1, 2^log_batch_size={}]",
                1usize << self.log_batch_size,
            );
        }
    }
}

/// Public commitment (Merkle CAP + params). The cap is the `2^c` tree nodes
/// at depth `c = params.level_zero_cap_depth()` below the root — the commitment IS
/// the cap; there is no root (a 32-byte id, if ever needed externally, is
/// just a hash of the cap and lives outside the protocol). Openings
/// authenticate leaf → cap node in `k_code − c` siblings.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Commitment {
    pub cap: Vec<Hash>,
    pub params: PcsParams,
}

/// Prover-side state retained after commit for use in the opening phase.
///
/// **The packed witness is NOT stored here.** The caller is responsible for
/// retaining its own copy of the packed witness across commit + open. This
/// avoids ~4 GB of duplication at large `m`, dropping peak commit memory by
/// a factor of ~1.5 (e.g. at m=35: 13 GB → 9 GB).
pub struct ProverData {
    pub codeword: CodewordBuf,
    pub merkle_tree: MerkleTreeBuf,
    /// Set by the zero-knowledge (masked) commit: the codeword holds secret
    /// unopened symbols and is wiped before its buffer is recycled.
    pub(crate) wipe_codeword: bool,
}

impl ProverData {
    /// Release the codeword and Merkle tree immediately to the OS when
    /// cross-prove witness pooling is inactive, using `MADV_DONTNEED` under
    /// zero-knowledge wiping so gigabytes of `rep stosb` DRAM writes are
    /// avoided before unmapping.
    pub fn release_to_os(mut self) {
        if crate::witgen_opt_enabled() && !crate::keep_witness_pool() {
            let CodewordBuf::Cpu(v) = take(&mut self.codeword);
            if self.wipe_codeword || crate::scratch::wiping_give_backs() {
                crate::zk::wipe::wipe_and_release_vec(v);
            } else {
                drop(v);
            }
        }
        drop(self);
    }
}

// Recycle the codeword buffer (the prover's largest single allocation —
// 128 MB at m = 29) through the scratch pool instead of unmapping it.
impl Drop for ProverData {
    fn drop(&mut self) {
        let CodewordBuf::Cpu(mut v) = take(&mut self.codeword);
        if self.wipe_codeword {
            if crate::scratch::deferring_zk_wipes() {
                give_f128(v);
            } else {
                wipe_vec(&mut v);
                give_f128_unchecked(v);
            }
        } else {
            give_f128(v);
        }
    }
}

/// The level-0 codeword. Derefs to `[F128]`.
pub enum CodewordBuf {
    Cpu(Vec<F128>),
}

/// The level-0 Merkle tree, like [`CodewordBuf`].
pub enum MerkleTreeBuf {
    Cpu(Vec<Hash>),
}

impl Default for CodewordBuf {
    fn default() -> Self {
        Self::Cpu(Vec::new())
    }
}

impl core::ops::Deref for CodewordBuf {
    type Target = [F128];
    fn deref(&self) -> &[F128] {
        match self {
            Self::Cpu(v) => v,
        }
    }
}

impl core::ops::Deref for MerkleTreeBuf {
    type Target = [Hash];
    fn deref(&self) -> &[Hash] {
        match self {
            Self::Cpu(v) => v,
        }
    }
}

impl From<Vec<F128>> for CodewordBuf {
    fn from(v: Vec<F128>) -> Self {
        Self::Cpu(v)
    }
}

impl From<Vec<Hash>> for MerkleTreeBuf {
    fn from(v: Vec<Hash>) -> Self {
        Self::Cpu(v)
    }
}

impl core::fmt::Debug for CodewordBuf {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CodewordBuf")
            .field("len", &self.len())
            .finish()
    }
}

impl core::fmt::Debug for MerkleTreeBuf {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MerkleTreeBuf")
            .field("len", &self.len())
            .finish()
    }
}

impl PartialEq for CodewordBuf {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl PartialEq<Vec<F128>> for CodewordBuf {
    fn eq(&self, other: &Vec<F128>) -> bool {
        **self == **other
    }
}

impl PartialEq for MerkleTreeBuf {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl PartialEq<Vec<Hash>> for MerkleTreeBuf {
    fn eq(&self, other: &Vec<Hash>) -> bool {
        **self == **other
    }
}

/// Commit to a witness in **F_{2^128}-packed** form (polynomial basis: bit
/// `r` of `z_packed[i]` = logical bit `i·128 + r`).
///
/// Uses **interleaved RS encoding**: `num_ntts = 2^log_batch_size` independent
/// sub-NTTs share the same domain and twiddles, processed via the SoA
/// interleaved transform. The codeword is stored position-major SoA
/// (`codeword[pos · num_ntts + lane]`); each Merkle leaf is one position =
/// `num_ntts` F_{2^128} = `num_ntts · 16` bytes.
///
/// **Takes the witness by reference**. The returned [`ProverData`] does NOT
/// retain a copy of the packed witness — the caller is responsible for
/// keeping its own copy across commit + open. This frees ~4 GB during the
/// NTT/Merkle phase at large `m`.
///
/// `z_packed.len()` must equal `2^(m - LOG_PACKING) = 2^(m - 7)`.
pub fn commit(z_packed: &[F128], params: &PcsParams) -> (Commitment, ProverData) {
    params.validate();
    assert_eq!(z_packed.len(), params.msg_len_f128());

    let num_ntts = params.num_ntts();
    let n_positions = params.n_positions();
    let codeword_len = n_positions * num_ntts;

    // ---- Codeword buffer (SoA): codeword[pos * num_ntts + lane].
    // Copy first 2^log_msg_len positions from packed witness; zero-pad the rest.
    //
    // At large m the codeword buffer is huge (128 MB at m=29, 512 MB at m=31).
    // `vec![F128::ZERO; n]` would eagerly zero all 128 MB upfront, then
    // immediately overwrite the lower half with `z_packed` — half the zero-fill
    // is wasted. Instead allocate uninit, write each half exactly once: copy
    // `z_packed` into the lower half, and zero-fill JUST the upper half (the
    // RS-encoding zero coefficients that the NTT's first-layer butterfly will
    // read). Saves ~64 MB of memory writes at m=29 (~9 ms).
    let codeword = take_f128(codeword_len);
    commit_into(z_packed, params, codeword)
}

/// Like [`commit`], but reuses a caller-provided codeword buffer instead of
/// allocating its own. The buffer must have length `codeword_len`; its
/// CONTENTS may be arbitrary (uninit/stale) — every slot is written here:
/// `z_packed` is replicated into all `2^log_inv_rate` sub-blocks (the exact
/// state after the first `log_inv_rate` NTT layers on `[z, 0, …, 0]`), in
/// parallel. Buffers from [`prefault_codeword_during`] or the scratch pool
/// are already resident, so no write faults.
pub fn commit_into(
    z_packed: &[F128],
    params: &PcsParams,
    codeword: Vec<F128>,
) -> (Commitment, ProverData) {
    params.validate();
    assert_eq!(z_packed.len(), params.msg_len_f128());
    let codeword_len = params.n_positions() * params.num_ntts();
    assert_eq!(
        codeword.len(),
        codeword_len,
        "commit_into: prebuilt codeword buffer has wrong length"
    );

    if leaf_pipeline_enabled(params) {
        return commit_into_pipelined(z_packed, params, codeword);
    }
    let codeword = commit_encode_into(z_packed, params, codeword);
    commit_merkle(codeword, params)
}

/// Stage 1 of the staged commit: replicate-fill + NTT, returning the encoded
/// codeword (Merkle via [`commit_merkle`]).
pub fn commit_encode_into(
    z_packed: &[F128],
    params: &PcsParams,
    mut codeword: Vec<F128>,
) -> Vec<F128> {
    params.validate();
    assert_eq!(z_packed.len(), params.msg_len_f128());
    let codeword_len = params.n_positions() * params.num_ntts();
    assert_eq!(codeword.len(), codeword_len);
    // RS encoding of [z, 0, …, 0] starts with `log_inv_rate` butterfly layers
    // whose bottom inputs are all zero — each is a pure copy, so after those
    // layers the buffer holds 2^log_inv_rate replicas of z. Write that state
    // directly (replicating z costs the same writes as the zero-fill it
    // replaces) and start the NTT at layer `log_inv_rate`, skipping those
    // layers' full-buffer reads and multiplies.
    let t_fill = std::time::Instant::now();
    replicate_message_fill(&mut codeword, z_packed);
    if std::env::var_os("FLOCK_COMMIT_TIMING").is_some() {
        eprintln!(
            "[commit-timing] replicate-fill: {:.2} ms",
            t_fill.elapsed().as_secs_f64() * 1e3
        );
    }
    commit_encode_finish(codeword, params.num_ntts(), params)
}

/// [`commit_encode_into`] with a pool/fresh buffer.
pub fn commit_encode(z_packed: &[F128], params: &PcsParams) -> Vec<F128> {
    params.validate();
    assert_eq!(z_packed.len(), params.msg_len_f128());
    let codeword = crate::scratch::take_f128(params.n_positions() * params.num_ntts());
    commit_encode_into(z_packed, params, codeword)
}

/// Whether the streaming (pipelined-leaf) commit applies: BLAKE3 leaves, a
/// codeword big enough to have a deep-pass split worth pipelining, and a
/// parallel pool. Shape-only — certified by two-binary A/B, no env switch.
pub fn commit_leaf_pipeline_shape(params: &PcsParams) -> bool {
    params.merkle_hash == crate::merkle::HashKind::Blake3
        && params.num_ntts().is_power_of_two() // integer lanes go lane-major
        && params.n_positions() * params.num_ntts() >= (1 << 22) // >= 64 MB
}

fn leaf_pipeline_enabled(params: &PcsParams) -> bool {
    commit_leaf_pipeline_shape(params) && rayon::current_num_threads() > 1
}

/// [`leaf_pipeline_enabled`] for [`commit_lane_major`]: any lane count
/// streams, since the deep pass's sub-groups are whole positions whatever the
/// stride. `FLOCK_NO_LANE_PIPELINE=1` keeps the staged NTT-then-Merkle path
/// (the A/B knob; the tree is byte-identical either way).
///
/// macOS only: the helpers rely on utility QoS to land on the E-cores
/// ([`crate::set_utility_qos`] is a no-op elsewhere), so on Linux/x86 they
/// would oversubscribe the transform's cores. Unmeasured there; lift the
/// gate once a server A/B shows it pays.
fn lane_pipeline_enabled(params: &PcsParams) -> bool {
    cfg!(target_os = "macos")
        && params.merkle_hash == crate::merkle::HashKind::Blake3
        && params.n_positions() * params.num_ntts() >= (1 << 22)
        && rayon::current_num_threads() > 1
        && var_os("FLOCK_NO_LANE_PIPELINE").is_none_or(|v| v != *"1")
}

/// Inline sub-group leaf + local-parent hashing on non-macOS hosts where
/// spawning extra helper threads would oversubscribe the Rayon pool: each
/// deep-NTT worker hashes its freshly finished ~1–2 MiB sub-group while it is
/// still hot in L2 cache, avoiding a second DRAM sweep over the codeword.
fn inline_lane_pipeline_enabled(params: &PcsParams) -> bool {
    !cfg!(target_os = "macos")
        && crate::zk_commit_pipe_enabled()
        && params.merkle_hash == crate::merkle::HashKind::Blake3
        && params.n_positions() >= 2
        && params.n_positions() * params.num_ntts() >= (1 << 20)
        && rayon::current_num_threads() > 1
        && var_os("FLOCK_NO_LANE_PIPELINE").is_none_or(|v| v != *"1")
}

fn pipelined_commit_inline_blake3(
    mut codeword: Vec<F128>,
    wipe_codeword: bool,
    params: &PcsParams,
    transform: impl FnOnce(&mut [F128], DeepPassHook<'_>),
) -> (Commitment, ProverData) {
    use core::sync::atomic::{AtomicUsize, Ordering};
    let timing = var_os("FLOCK_COMMIT_TIMING").is_some();
    let num_ntts = params.num_ntts();
    let n_leaves = params.n_leaves();
    let leaf_size = params.leaf_size_bytes();
    let job_leaves = (1usize << 11).min(n_leaves);
    let mut tree: Vec<Hash> = crate::alloc_uninit_vec(2 * n_leaves - 1);
    let min_local_levels = AtomicUsize::new(usize::MAX);
    let tree_ptr = tree.as_mut_ptr() as usize;

    let t_ntt = std::time::Instant::now();
    {
        let on_sub = |start_elem: usize, sub: &[F128]| {
            let base = start_elem / num_ntts;
            let total = sub.len() / num_ntts;
            let mut off = 0usize;
            while off < total {
                let len = job_leaves.min(total - off);
                let leaf_start = base + off;
                assert!(
                    len.is_power_of_two() && leaf_start.is_multiple_of(len),
                    "inline leaf job ({leaf_start}, {len}) is not an aligned power of two"
                );
                // SAFETY: each sub-group owns a disjoint aligned `[leaf_start, leaf_start + len)`
                // range of `tree` and local parent subtrees; `sub` is finalized.
                unsafe {
                    let slice_words = &sub[off * num_ntts..(off + len) * num_ntts];
                    let bytes =
                        from_raw_parts(slice_words.as_ptr() as *const u8, len * leaf_size);
                    let outs = core::slice::from_raw_parts_mut(
                        (tree_ptr as *mut Hash).add(leaf_start),
                        len,
                    );
                    merkle::hash_leaves_serial(bytes, leaf_size, outs, HashKind::Blake3);
                    let local_parent_levels = len.trailing_zeros() as usize;
                    min_local_levels.fetch_min(local_parent_levels, Ordering::Relaxed);
                    let mut read_level_start = 0usize;
                    let mut read_level_len = n_leaves;
                    let mut local_start = leaf_start;
                    let mut local_len = len;
                    for _ in 0..local_parent_levels {
                        let write_level_start = read_level_start + read_level_len;
                        let read = from_raw_parts(
                            (tree_ptr as *const Hash).add(read_level_start + local_start),
                            local_len,
                        );
                        let write = core::slice::from_raw_parts_mut(
                            (tree_ptr as *mut Hash).add(write_level_start + (local_start >> 1)),
                            local_len >> 1,
                        );
                        merkle::hash_parents_serial(read, write);
                        read_level_start = write_level_start;
                        read_level_len >>= 1;
                        local_start >>= 1;
                        local_len >>= 1;
                    }
                }
                off += len;
            }
        };
        transform(
            &mut codeword,
            DeepPassHook {
                on_sub: &on_sub,
                caller_pool_only: false,
            },
        );
    }
    let dt_ntt = t_ntt.elapsed();
    let t_top = std::time::Instant::now();
    let prehashed_levels = min_local_levels.load(Ordering::Relaxed);
    assert!(
        prehashed_levels <= job_leaves.trailing_zeros() as usize,
        "no inline leaf job ran"
    );
    let merkle_tree = merkle::merkle_tree_from_prehashed_level(
        tree,
        n_leaves,
        HashKind::Blake3,
        prehashed_levels,
    );
    let cap = merkle::cap_layer(&merkle_tree, n_leaves, params.level_zero_cap_depth()).to_vec();
    if timing {
        eprintln!(
            "[commit-timing] inline ntt+leaves {:.2} ms | merkle top {:.2} ms",
            dt_ntt.as_secs_f64() * 1e3,
            t_top.elapsed().as_secs_f64() * 1e3,
        );
    }
    (
        Commitment {
            cap,
            params: params.clone(),
        },
        ProverData {
            codeword: codeword.into(),
            merkle_tree: merkle_tree.into(),
            wipe_codeword,
        },
    )
}

/// [`pipelined_commit`] over the from-message transform: the replicate fill
/// is fused into the first top pass.
fn commit_into_pipelined(
    z_packed: &[F128],
    params: &PcsParams,
    codeword: Vec<F128>,
) -> (Commitment, ProverData) {
    let num_ntts = params.num_ntts();
    let ntt = AdditiveNttF128::standard(params.k_code());
    // Fill fused into the first top pass (from-message): the prep arm
    // overlaps the ENTIRE encode+leaves window instead of a standalone
    // replicate stage burning the overlap budget first — this, not E-core
    // count, is where the challenge tree's commit wall comes from.
    pipelined_commit(codeword, params, |codeword, hook| {
        ntt.forward_transform_interleaved_from_message_with(
            codeword,
            z_packed,
            num_ntts,
            Some(hook),
        );
    })
}

/// Streaming commit (challenge-tree architecture): `transform` encodes
/// `codeword` in place, and its deep NTT pass publishes each finished
/// sub-group (through the hook it is handed) as ~1-MiB leaf jobs into a small
/// bounded queue drained by utility-QoS helper threads — on Apple Silicon
/// the scheduler runs those on the efficiency cores, so leaf hashing (plus
/// each job's aligned local parent subtree, hashed while its lines are hot)
/// rides BESIDE the P-core transform instead of costing a serial Merkle
/// stage after it. A full queue makes the publisher hash inline, bounding
/// the unhashed window without ever blocking the NTT. Every job, helper or
/// inline, takes its cluster's SME2 unit when it is free (M4). Tree and root
/// are bit-identical to the staged path (same leaves, same shape).
fn pipelined_commit(
    mut codeword: Vec<F128>,
    params: &PcsParams,
    transform: impl FnOnce(&mut [F128], DeepPassHook<'_>),
) -> (Commitment, ProverData) {
    use crate::merkle;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::{TrySendError, sync_channel};
    let timing = std::env::var_os("FLOCK_COMMIT_TIMING").is_some();

    let num_ntts = params.num_ntts();
    let n_leaves = params.n_leaves();
    let leaf_size = params.leaf_size_bytes();
    debug_assert_eq!(leaf_size, num_ntts * core::mem::size_of::<F128>());
    // ~1 MiB of leaves per job at the production 1 KB leaf: big enough to
    // amortize dispatch, small enough that only a few MB of finished
    // codeword ever awaits hashing. A job never spans two NTT sub-groups,
    // and the deep pass's sub-groups shrink with the pool size (down to
    // `MIN_SUB_LOG` rows), so a job can be SMALLER than this cap: each job
    // hashes exactly `log2(len)` local parent levels, and the tree is
    // finished from the shallowest level any job reached.
    let job_leaves = (1usize << 10).min(n_leaves);
    let mut tree: Vec<Hash> = crate::alloc_uninit_vec(2 * n_leaves - 1);
    let min_local_levels = AtomicUsize::new(usize::MAX);
    // Leaf jobs hashed by [helpers, the publisher inline, the tail drain].
    let jobs_by: [AtomicUsize; 3] = Default::default();

    let t_ntt = std::time::Instant::now();
    {
        let kind = params.merkle_hash;
        let cw_ptr = codeword.as_mut_ptr() as usize;
        let tree_ptr = tree.as_mut_ptr() as usize;
        // Jobs are (leaf_start, leaf_len), aligned to `job_leaves`. SAFETY
        // (all raw access below): the NTT publishes a job only after the
        // corresponding codeword range is finalized and never written again;
        // job leaf ranges are pairwise disjoint and cover the tree's leaf
        // level exactly once, and each job's local parent subtree writes are
        // confined to its aligned range at every level. The channel
        // synchronizes the publisher's writes with the helper's reads.
        let hash_job = |(leaf_start, leaf_len): (usize, usize)| unsafe {
            let bytes = core::slice::from_raw_parts(
                (cw_ptr as *const F128).add(leaf_start * num_ntts) as *const u8,
                leaf_len * leaf_size,
            );
            let outs =
                core::slice::from_raw_parts_mut((tree_ptr as *mut Hash).add(leaf_start), leaf_len);
            merkle::hash_leaves_serial(bytes, leaf_size, outs, kind);
            // Aligned power-of-two jobs are what make each local subtree
            // self-contained; any other shape would leave parent slots of
            // the uninitialized tree buffer unwritten.
            assert!(
                leaf_len.is_power_of_two() && leaf_start % leaf_len == 0,
                "leaf job ({leaf_start}, {leaf_len}) is not an aligned power of two"
            );
            let local_parent_levels = leaf_len.trailing_zeros() as usize;
            min_local_levels.fetch_min(local_parent_levels, Ordering::Relaxed);
            let mut read_level_start = 0usize;
            let mut read_level_len = n_leaves;
            let mut local_start = leaf_start;
            let mut local_len = leaf_len;
            for _ in 0..local_parent_levels {
                let write_level_start = read_level_start + read_level_len;
                let read = core::slice::from_raw_parts(
                    (tree_ptr as *const Hash).add(read_level_start + local_start),
                    local_len,
                );
                let write = core::slice::from_raw_parts_mut(
                    (tree_ptr as *mut Hash).add(write_level_start + (local_start >> 1)),
                    local_len >> 1,
                );
                merkle::hash_parents_serial(read, write);
                read_level_start = write_level_start;
                read_level_len >>= 1;
                local_start >>= 1;
                local_len >>= 1;
            }
        };

        // Utility QoS steers the helpers off the P-cores the transform (and
        // the AB-prep join partner) occupy. Without SME2: two helpers (this
        // host's E-core count on M1 Max), and the deep pass also hops onto
        // every core. With SME2 and leaves it takes (whole words, at most 1 KiB:
        // 64 lanes) the E-cores hash instead of transforming: a
        // helper on every core outside the caller's pool but one (left to
        // the OS; on M4 all six measured no better), one of them on the E-cluster's
        // SME2 unit (M4: 4.8 GB/s against 1.5 for an E-core's NEON), while
        // the deep pass stays on the caller's P-cores. At the blake3_proof
        // 2^18 commit (M4) the E-side then hashes 95-99% of the leaves
        // inside the transform: ntt+leaves 135 ms against 130 for the P-core
        // transform alone, and 141 with the all-core deep pass and two
        // helpers. Queue depth 2× helpers bounds the unhashed window.
        //
        // The split needs spare cores: the all-core pool at least two
        // threads wider than the caller's pool, and the caller's pool at
        // least as wide as the P-cluster (a narrower one would pin the deep
        // pass to a few P-cores while helpers took the rest). The helpers
        // never outnumber the E-cores. So the split runs only when the
        // caller's pool is the P-core pool:
        // - `init_perf_thread_pool` on a chip with fewer E- than P-cores
        //   (M4 Max: 10P+4E);
        // - a caller that installs a P-core-wide pool of its own (the
        //   measurement above).
        // It is off under the default pool on the M4 (4P+6E):
        // `init_perf_thread_pool` builds an all-core global pool there, so
        // `spare_cores = 0`. It is also off under `RAYON_NUM_THREADS`, which
        // sizes both pools alike. The commit then takes the other arm: the
        // deep pass on the global pool (every core) plus two helpers, 12
        // threads on 10 cores on the M4. That arm is the 141 ms above,
        // against 135 for the split.
        let spare_cores = crate::all_core_pool()
            .current_num_threads()
            .saturating_sub(current_num_threads())
            .min(crate::efficiency_core_count());
        let e_core_hashing = merkle::blake3_sme2_takes_leaves(leaf_size)
            && current_num_threads() >= crate::perf_core_count_cached()
            && spare_cores >= 2;
        let n_helpers = if e_core_hashing { spare_cores - 1 } else { 2 };
        // Shallow queue: bounds the unhashed (cache-warm) window; a full
        // queue makes the publisher hash inline on the transform worker.
        // (A deep queue was measured WORSE: by drain time the codeword is
        // DRAM-cold and the staged Merkle read is back, plus overhead.)
        let queue_capacity = 2 * n_helpers;
        let (sender, receiver) = sync_channel::<(usize, usize)>(queue_capacity);
        let receiver = Mutex::new(receiver);
        std::thread::scope(|scope| {
            for _ in 0..n_helpers {
                scope.spawn(|| {
                    crate::set_utility_qos();
                    loop {
                        let job = receiver.lock().unwrap().recv();
                        match job {
                            Ok(j) => {
                                hash_job(j);
                                jobs_by[0].fetch_add(1, Ordering::Relaxed);
                            }
                            Err(_) => break,
                        }
                    }
                });
            }
            let on_sub = |start_elem: usize, sub: &[F128]| {
                let base = start_elem / num_ntts;
                let total = sub.len() / num_ntts;
                let mut off = 0usize;
                while off < total {
                    let len = job_leaves.min(total - off);
                    match sender.try_send((base + off, len)) {
                        Ok(()) => {}
                        Err(TrySendError::Full(j) | TrySendError::Disconnected(j)) => {
                            hash_job(j);
                            jobs_by[1].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    off += len;
                }
            };
            transform(
                &mut codeword,
                DeepPassHook {
                    on_sub: &on_sub,
                    caller_pool_only: e_core_hashing,
                },
            );
            drop(sender);
            // No more jobs can arrive; pull the queued tail onto the main
            // pool while already-claimed helper jobs complete concurrently.
            let mut tail = Vec::with_capacity(queue_capacity);
            {
                let r = receiver.lock().unwrap();
                while let Ok(j) = r.try_recv() {
                    tail.push(j);
                }
            }
            use rayon::prelude::{IntoParallelIterator, ParallelIterator};
            jobs_by[2].fetch_add(tail.len(), Ordering::Relaxed);
            tail.into_par_iter().for_each(hash_job);
        });
    }
    if timing {
        let [helpers, inline, tail] = jobs_by.each_ref().map(|n| n.load(Ordering::Relaxed));
        eprintln!(
            "[commit-timing] ntt+leaves: {:.2} ms (leaf jobs: helpers {helpers}, inline {inline}, tail {tail})",
            t_ntt.elapsed().as_secs_f64() * 1e3
        );
    }
    let t_parents = std::time::Instant::now();
    // Every leaf belongs to exactly one job and a job with `len` leaves
    // completes parent levels `1..=log2(len)` over its aligned range, so
    // the shallowest level any job reached is complete across the tree.
    let prehashed_levels = min_local_levels.load(Ordering::Relaxed);
    assert!(
        prehashed_levels <= job_leaves.trailing_zeros() as usize,
        "no leaf job ran"
    );
    let merkle_tree = merkle::merkle_tree_from_prehashed_level(
        tree,
        n_leaves,
        params.merkle_hash,
        prehashed_levels,
    );
    let cap = merkle::cap_layer(&merkle_tree, n_leaves, params.level_zero_cap_depth()).to_vec();
    if timing {
        eprintln!(
            "[commit-timing] merkle top: {:.2} ms",
            t_parents.elapsed().as_secs_f64() * 1e3
        );
    }

    (
        Commitment {
            cap,
            params: params.clone(),
        },
        ProverData {
            codeword: codeword.into(),
            merkle_tree: merkle_tree.into(),
            wipe_codeword: false,
        },
    )
}

// ---------------------------------------------------------------------------
// High-bit lanes: the layout that makes the integer-lane commit reachable.
//
// The zero padding of a committed stack `q` is a contiguous TAIL (`q` holds
// `dense_words` real words inside a power-of-two array). Ligerito's lane index
// is by construction the LOW `log_batch_size` bits of the message index
// (`ligero_commit`: "the first log_num_interleaved LSB variables ARE the lane
// indices"), so under that labelling the zero tail SMEARS across every lane
// and no lane is wholly zero — there is nothing to drop.
//
// Relabel the lane as the HIGH `log_batch_size` bits instead — lane `l` owns
// the contiguous logical block `q[l·D .. (l+1)·D)`, `D = 2^log_dim` — and the
// tail becomes WHOLE zero lanes `l ≥ t = ceil(dense_words / D)`, which the
// commit simply does not encode or hash. Crucially the relabelling is a
// **variable rotation** of the index bits, so every multilinear extension
// downstream (the jagged weight `f̂_t`, the assist, `b_tilde`) survives it by
// permuting its evaluation point — unlike a tight stride-`t` packing, whose
// `e = t·p + l` is not multilinear in the index bits at all.
//
// [`lane_grid_from_lane_major`] converts the lane-major dense stack into the
// LSB-lane "grid" array Ligerito folds; [`commit_lane_major`] encodes it while
// dropping the zero lanes. See `pcs::open_batch_merged`.
// ---------------------------------------------------------------------------

/// Number of nonzero high-bit lanes of a dense stack: `ceil(dense_words / D)`
/// with `D = 2^log_dim`. Lanes `[t, 2^log_batch_size)` are wholly zero and are
/// not committed. Returns `2^log_batch_size` when the stack is full — still
/// a lane-major `num_lanes`, not the low-bit `None` grid (see
/// `PcsParams::num_lanes`).
pub fn dense_lanes(dense_words: usize, log_batch_size: usize, log_dim: usize) -> usize {
    dense_words
        .div_ceil(1usize << log_dim)
        .clamp(1, 1usize << log_batch_size)
}

/// Transpose the lane-major dense stack `q` (lane `l` = the contiguous block
/// `q[l·D .. (l+1)·D)`) into the LSB-lane grid `g[p·2^log_batch_size + l] =
/// q[l·D + p]` that Ligerito folds — i.e. rotate the index bits so the high
/// `log_batch_size` lane bits become the low ones.
///
/// Cache-blocked over position tiles (one tile is `TILE · 2^log_batch_size`
/// words, which stays in L2), so it runs at near-memcpy speed despite the
/// strided writes.
pub fn lane_grid_from_lane_major(q: &[F128], log_batch_size: usize) -> Vec<F128> {
    let lanes = 1usize << log_batch_size;
    assert!(q.len().is_multiple_of(lanes), "dense stack must fill lanes");
    let d = q.len() >> log_batch_size;
    let mut grid = take_f128(q.len());
    const TILE: usize = 64; // positions per tile
    grid.par_chunks_mut(TILE * lanes)
        .enumerate()
        .for_each(|(tile, out)| {
            let p0 = tile * TILE;
            let n = TILE.min(d - p0);
            for lane in 0..lanes {
                let src = &q[lane * d + p0..lane * d + p0 + n];
                for (p, &v) in src.iter().enumerate() {
                    out[p * lanes + lane] = v;
                }
            }
        });
    grid
}

/// [`commit`] for a LANE-MAJOR message: `q` is the full `2^log_msg_len`-word
/// dense stack, lane `l` being its contiguous block `q[l·D .. (l+1)·D)`.
/// Lanes `[t, 2^log_batch_size)` — the stack's zero tail, `t =
/// params.num_ntts()` — must be identically zero and are neither encoded nor
/// hashed.
///
/// Equivalent to `commit(&extract, params)` on the compacted interleaved
/// message `extract[p·t + l] = q[l·D + p]`, but the transpose happens inside
/// the codeword fill, so it costs no extra pass and no intermediate buffer.
pub fn commit_lane_major(q: &[F128], params: &PcsParams) -> (Commitment, ProverData) {
    params.validate();
    let lanes = 1usize << params.log_batch_size;
    let t = params.num_ntts();
    let d = 1usize << params.log_dim();
    let full_len = 1usize << params.log_msg_len();
    assert!(
        q.len() == full_len || q.len() == t * d,
        "lane-major message length {} must be 2^log_msg_len ({full_len}) or t·2^log_dim ({})",
        q.len(),
        t * d
    );
    debug_assert!(
        q[t * d..].iter().all(|w| w.is_zero()),
        "lanes >= num_lanes must be identically zero"
    );
    let _ = lanes;
    // THE DEAD-LANE NTT SKIP: trailing all-zero lanes UNDER the committed
    // count — a pinned lane count (the envelope's `lanes*`) covering members
    // whose content needs fewer — are fixed points of every butterfly, so
    // the transform runs on the live prefix only. Value-identical: the fill
    // below still writes the dead slots as zeros and the Merkle hashes the
    // same bytes; only the dead lanes' arithmetic and traffic are skipped.
    // The scan reads only the dead lanes plus the first live one from the
    // top (early-exit on the first nonzero word). `FLOCK_NTT_NO_SKIP=1`
    // disables the skip (live = t, the pre-skip behavior) — the
    // CERTIFICATION knob for alternating A/B benches; the byte-identity
    // oracles pin that both settings produce the same commitment. In
    // zero-knowledge mode the skip is off (see [`live_lane_count`]).
    let live = live_lane_count(q, t, d, params);
    let codeword_len = params.n_positions() * t;
    let timing = std::env::var_os("FLOCK_COMMIT_TIMING").is_some();
    // RANKED TOP: with every lane live and the rate-1/2 radix-8 shape, the
    // transposed message is built ONCE (half the replicate fill's writes) and
    // the dual-destination first pass sources both replicas from it — the
    // fill and the first top sweep's re-read are gone. Same butterflies,
    // byte-identical codeword.
    let ntt = AdditiveNttF128::standard(params.k_code());
    let log_d = params.k_code();
    if live == t && ntt.ranked_top_from_message_applies(log_d, t, 1 << params.log_inv_rate) {
        let t_fill = std::time::Instant::now();
        let mut msg = crate::scratch::take_f128(t * d);
        replicate_lane_major_fill(&mut msg, q, t, d);
        let t_fill = t_fill.elapsed();
        let mut codeword = crate::scratch::take_f128(codeword_len);
        if lane_pipeline_enabled(params) {
            if timing {
                eprintln!(
                    "[commit-timing] transpose {:.2} ms",
                    t_fill.as_secs_f64() * 1e3
                );
            }
            // The ranked top's deep pass takes the leaf hook, so it streams
            // like the paths below: same leaves, same tree.
            let committed = pipelined_commit(codeword, params, |codeword, hook| {
                ntt.forward_transform_interleaved_from_message_with(codeword, &msg, t, Some(hook));
            });
            crate::scratch::give_f128(msg);
            return committed;
        }
        let t_ntt = std::time::Instant::now();
        ntt.forward_transform_interleaved_from_message_with(&mut codeword, &msg, t, None);
        if timing {
            eprintln!(
                "[commit-timing] transpose {:.2} ms | ranked ntt: {:.2} ms",
                t_fill.as_secs_f64() * 1e3,
                t_ntt.elapsed().as_secs_f64() * 1e3
            );
        }
        crate::scratch::give_f128(msg);
        return commit_merkle(codeword, params);
    }
    let t_take = std::time::Instant::now();
    let mut codeword = crate::scratch::take_f128(codeword_len);
    let t_take = t_take.elapsed();
    let t_fill = std::time::Instant::now();
    replicate_lane_major_fill(&mut codeword, q, t, d);
    if timing {
        eprintln!(
            "[commit-timing] scan+take {:.2} ms | lane fill {:.2} ms",
            t_take.as_secs_f64() * 1e3,
            t_fill.elapsed().as_secs_f64() * 1e3
        );
    }
    if lane_pipeline_enabled(params) {
        // Hash finished deep sub-groups while the transform continues, as
        // the power-of-two commit does: same leaves, same tree.
        let ntt = AdditiveNttF128::standard(params.k_code());
        return pipelined_commit(codeword, params, |codeword, hook| {
            ntt.forward_transform_interleaved_live_from_layer_with(
                codeword,
                t,
                live,
                params.log_inv_rate,
                Some(hook),
            );
        });
    }
    if inline_lane_pipeline_enabled(params) {
        let ntt = AdditiveNttF128::standard(params.k_code());
        return pipelined_commit_inline_blake3(codeword, false, params, |codeword, hook| {
            ntt.forward_transform_interleaved_live_from_layer_with(
                codeword,
                t,
                live,
                params.log_inv_rate,
                Some(hook),
            );
        });
    }
    finalize_commit(codeword, live, params)
}

/// Number of leading lanes of a lane-major stack the transform must encode;
/// lanes `[live, t)` are all zero and ride through it untouched.
///
/// Outside zero-knowledge mode the trailing all-zero lanes under the
/// committed count are found by scanning from the top lane down, stopping at
/// the first nonzero word. That scan's running time depends on where the last
/// nonzero word sits, and whether a lane is all zero can depend on the
/// witness. In zero-knowledge mode the count therefore comes from the layout
/// alone (`num_lanes`): every committed lane is encoded, whatever it holds.
/// The skip is value-identical, so with the flag on the codeword is the same
/// as with it off; only the time no longer depends on the data.
fn live_lane_count(q: &[F128], t: usize, d: usize, params: &PcsParams) -> usize {
    if params.zk || var_os("FLOCK_NTT_NO_SKIP").is_some() {
        return t;
    }
    let mut live = t;
    while live > 0 && q[(live - 1) * d..live * d].iter().all(|w| w.is_zero()) {
        live -= 1;
    }
    live
}

// ---------------------------------------------------------------------------
// Zero-knowledge level-0 encoding: extended lanes.
//
// In zero-knowledge mode lane `l` carries, besides its `2^D` data words
// `F_l = q[l·2^D .. (l+1)·2^D)` (`D = log_dim`), `R` extension words `E_l`
// chosen by the prover (uniform randomness, or values a later protocol step
// needs to hide). Its codeword is the evaluation, on the UNCHANGED level-0
// domain, of
//
//   P_l = Σ_{j<R} E_l[j]·X_j + Σ_{R≤j<2^D} F_l[j]·X_j + Ŵ_D·Σ_{j<R} F_l[j]·X_j
//
// with `X_j` the novel-basis polynomials of the transform (`deg X_j = j`,
// `X_{2^D + j} = Ŵ_D·X_j` for `j < 2^D`) and `Ŵ_D` the normalized subspace
// polynomial of the first `D` basis elements. The extension takes the `R`
// lowest coefficients, and the first `R` data words move up to coefficients
// `2^D + j`, so `deg P_l < 2^D + R`. Any `t0 ≤ R` codeword symbols of a lane
// at distinct points then depend on `E_l[0..t0)` through a `t0 × t0`
// Vandermonde-like matrix in the novel basis, which has full rank because
// `{X_j}_{j<t0}` spans the polynomials of degree `< t0`.
//
// `Ŵ_D` vanishes on the span of the first `D` basis elements and is
// F₂-linear, so it is a constant `w_s` on each coset `s` of that span (the
// codeword's sub-block `[s·2^D, (s+1)·2^D)`). On coset `s`, `P_l` therefore
// agrees with the degree-`< 2^D` polynomial whose coefficient `j < R` is
// `E_l[j] + w_s·F_l[j]` and whose other coefficients are `F_l[j]`. The
// encoder runs the ordinary commit — the replicate fill, which leaves one
// copy of the message per coset, then the transform from layer
// `log_inv_rate` — after overwriting those `R` words of every copy. The
// extension costs `R·t·2^log_inv_rate` multiplications and no transform work;
// domain, twiddles and kernels are unchanged.
// ---------------------------------------------------------------------------

/// The constant value `w_s` of `Ŵ_D` (`D = log_dim`, normalized so that
/// `Ŵ_D(β_D) = 1`) on each coset `s` of the level-0 domain, in codeword
/// order: entry `s` belongs to positions `[s·2^D, (s+1)·2^D)`. There are
/// `2^log_inv_rate` entries; entry 0 is zero.
///
/// The transform's layer `log_inv_rate − 1` is the one that splits by `Ŵ_D`:
/// its butterfly sends `(u, v)` to `(u + τ·v, u + (τ + 1)·v)`, `τ` being the
/// layer's twiddle for the block, so the lower sub-block of block `b` lies
/// where `Ŵ_D = τ_b` and the upper one where `Ŵ_D = τ_b + 1`.
pub fn extension_coset_weights(log_dim: usize, log_inv_rate: usize) -> Vec<F128> {
    assert!(log_inv_rate >= 1, "the extended code needs a rate below 1");
    let ntt = AdditiveNttF128::standard(log_dim + log_inv_rate);
    (0..1usize << log_inv_rate)
        .map(|s| {
            let tau = ntt.twiddle(log_inv_rate - 1, s >> 1);
            if s & 1 == 1 { tau + F128::ONE } else { tau }
        })
        .collect()
}

/// Overwrite, in every coset copy of the replicated message, the first
/// `ext_len` words of each lane with `E_l[j] + w_s·F_l[j]` (see the section
/// comment above). `codeword` is the replicate fill of the `t`-lane
/// interleaved message (`codeword[(s·2^D + p)·t + l]`); `q` the lane-major
/// stack (`F_l[j] = q[l·d + j]`); `ext[l·ext_len + j] = E_l[j]`.
fn inject_lane_extension(
    codeword: &mut [F128],
    q: &[F128],
    ext: &[F128],
    ext_len: usize,
    t: usize,
    d: usize,
    weights: &[F128],
) {
    debug_assert_eq!(codeword.len(), weights.len() * d * t);
    // Serial on purpose: the work is `ext_len·t·2^log_inv_rate`
    // multiplications (tens of thousands), which does not grow with the
    // instance, and a parallel split measured slower than this loop.
    for (copy, &w) in codeword.chunks_exact_mut(d * t).zip(weights) {
        for (j, row) in copy[..ext_len * t].chunks_exact_mut(t).enumerate() {
            for (l, word) in row.iter_mut().enumerate() {
                *word = ext[l * ext_len + j] + w * q[l * d + j];
            }
        }
    }
}

/// The zero-knowledge level-0 commit: [`commit_lane_major`] with every
/// committed lane encoded as the extended polynomial `P_l` of the section
/// comment above, `E_l = ext[l·ext_len .. (l+1)·ext_len)` for `l < t =
/// params.num_ntts()`.
///
/// Requirements: `params.zk` (the flag tells the opening and the verifier to
/// expect the extended code), the lane-major layout (`num_lanes` set), `q`
/// the full padded stack with lanes `[t, 2^log_batch_size)` zero, `ext.len()
/// == t·ext_len` and `ext_len ≤ 2^log_dim`.
///
/// Every committed lane is encoded and gets its extension, including lanes
/// whose data is zero: the lane count comes from the layout only and no
/// content-dependent shortcut is taken, so the running time does not depend
/// on `q` or `ext`. The Merkle leaves are the plain `t`-lane rows of the
/// extended codeword. This commit runs on the CPU only; it never hands the
/// work to a GPU backend. With `ext_len = 0` it commits exactly what
/// [`commit_lane_major`] commits.
pub fn commit_lane_major_extended(
    q: &[F128],
    ext: &[F128],
    ext_len: usize,
    params: &PcsParams,
) -> (Commitment, ProverData) {
    params.validate();
    assert!(
        params.zk,
        "the extended level-0 code is the zero-knowledge mode's code"
    );
    assert!(
        params.lane_major(),
        "the extended commit needs the lane-major layout (num_lanes set)"
    );
    let t = params.num_ntts();
    let d = 1usize << params.log_dim();
    let full_len = 1usize << params.log_msg_len();
    assert!(
        q.len() == full_len || q.len() == t * d,
        "lane-major message length {} must be 2^log_msg_len ({full_len}) or t·2^log_dim ({})",
        q.len(),
        t * d
    );
    debug_assert!(
        q[t * d..].iter().all(|w| w.is_zero()),
        "lanes >= num_lanes must be identically zero"
    );
    assert!(
        ext_len <= d,
        "extension length {ext_len} exceeds the lane length 2^log_dim = {d}"
    );
    assert_eq!(
        ext.len(),
        t * ext_len,
        "need ext_len extension words for each of the {t} committed lanes"
    );
    let timing = std::env::var_os("FLOCK_COMMIT_TIMING").is_some();
    let t_fill = std::time::Instant::now();
    let weights = extension_coset_weights(params.log_dim(), params.log_inv_rate);
    let mut codeword = crate::scratch::take_f128(params.n_positions() * t);
    replicate_lane_major_fill(&mut codeword, q, t, d);
    let t_fill = t_fill.elapsed();
    let t_ext = std::time::Instant::now();
    inject_lane_extension(&mut codeword, q, ext, ext_len, t, d, &weights);
    if timing {
        eprintln!(
            "[commit-timing] weights+take+lane fill {:.3} ms | extension {:.3} ms",
            t_fill.as_secs_f64() * 1e3,
            t_ext.elapsed().as_secs_f64() * 1e3
        );
    }
    if lane_pipeline_enabled(params) {
        let ntt = AdditiveNttF128::standard(params.k_code());
        return pipelined_commit(codeword, params, |codeword, hook| {
            ntt.forward_transform_interleaved_live_from_layer_with(
                codeword,
                t,
                t,
                params.log_inv_rate,
                Some(hook),
            );
        });
    }
    if inline_lane_pipeline_enabled(params) {
        let ntt = AdditiveNttF128::standard(params.k_code());
        return pipelined_commit_inline_blake3(codeword, false, params, |codeword, hook| {
            ntt.forward_transform_interleaved_live_from_layer_with(
                codeword,
                t,
                t,
                params.log_inv_rate,
                Some(hook),
            );
        });
    }
    finalize_commit(codeword, t, params)
}

// ---------------------------------------------------------------------------
// Zero-knowledge level-0 commitment: mask lanes and salted leaves.
//
// Besides its `t` extended data lanes, the zero-knowledge level-0 commitment
// carries `ZK_MASK_LANES = 2` MASK LANES: the codewords of two uniform
// polynomials `g_0, g_1` of degree `< 2^D + R` (`R = ext_len`), the parts of
// the mask `g = g_0 + u·g_1` that the opening adds to the folded witness. A
// mask lane is encoded exactly like a data lane — uniform data words
// `G_i ∈ F128^(2^D)` and uniform extension words `G_i^ext ∈ F128^R` through
// the extended encoding above — which spans precisely the polynomials of
// degree `< 2^D + R` in the novel basis (`X_{2^D + j} = Ŵ_D·X_j`). Both parts
// are expanded from the proof's randomness ([`ZkRandomness`], stream
// [`ZkStream::LevelZeroMaskLane`]), so the opening regenerates the
// coefficients from it; only the mask lanes' codeword symbols are kept.
//
// Every level-0 leaf is SALTED: leaf `x` is
//
//   H( H(data row x) ‖ g_0(x) ‖ g_1(x) ‖ salt_x ‖ x as u64 LE )
//
// with a fresh 16-byte salt per leaf from the same randomness (stream
// [`ZkStream::LevelZeroLeafSalt`]). The data row stays a single hash input of
// `t·16 ≤ 1,024` bytes at up to 64 lanes, so both hashes run on the batched
// leaf paths; the outer input is 32 + 48 + 8 = 88 bytes (two compressions
// of either hash). Unopened leaves then reveal nothing about their rows
// beyond what a random oracle on a salted input reveals, and the position
// makes each leaf a separate target: one oracle query can match at most one
// leaf.
//
// The codeword of the data lanes is stored exactly as in the plain commit
// (`t` words per position), so the opening reads data rows as before. The
// three trailing words of each leaf — `g_0(x)`, `g_1(x)` and the salt, the
// latter as the field word whose little-endian bytes are the salt — are kept
// beside it in [`LevelZeroMasks`], position-major, which is also the byte
// layout the outer hash consumes. An opened level-0 row in zero-knowledge
// mode is the concatenation: `t` data words, two mask words, the salt word.
// ---------------------------------------------------------------------------

/// Words a zero-knowledge level-0 leaf carries after its `t` data words:
/// the two mask-lane symbols and the salt.
pub const ZK_LEAF_TAIL_WORDS: usize = ZK_MASK_LANES + 1;

/// Bytes of a level-0 leaf salt.
pub const ZK_SALT_BYTES: usize = 16;

/// The field word that carries a salt in an opened row: the little-endian
/// pair `(lo, hi)` of its bytes, so that the word's in-memory bytes (the
/// bytes the leaf hash reads) are the salt itself.
pub fn salt_word(salt: &[u8; ZK_SALT_BYTES]) -> F128 {
    F128::new(
        u64::from_le_bytes(salt[..8].try_into().unwrap()),
        u64::from_le_bytes(salt[8..].try_into().unwrap()),
    )
}

/// The salt carried by a row word: the inverse of [`salt_word`].
pub fn word_salt(word: F128) -> [u8; ZK_SALT_BYTES] {
    let mut s = [0u8; ZK_SALT_BYTES];
    s[..8].copy_from_slice(&word.lo.to_le_bytes());
    s[8..].copy_from_slice(&word.hi.to_le_bytes());
    s
}

/// Coefficients of mask lane `lane` (`0` or `1`) for lanes of `2^log_dim`
/// data words and `ext_len` extension words, from `rand` (stream
/// [`ZkStream::LevelZeroMaskLane`], index `lane`): the data part `G_lane`
/// (words `0 .. 2^log_dim`) and the extension part `G_lane^ext` (the next
/// `ext_len` words), both uniform. The lane's codeword is the extended
/// encoding of this pair, the evaluation of a uniform polynomial of degree
/// `< 2^log_dim + ext_len`. The caller wipes the vectors when done.
pub fn zk_mask_lane(
    rand: &ZkRandomness,
    lane: usize,
    log_dim: usize,
    ext_len: usize,
) -> (Vec<F128>, Vec<F128>) {
    assert!(lane < ZK_MASK_LANES, "mask lane {lane} out of range");
    let d = 1usize << log_dim;
    let mut data = vec![F128::ZERO; d];
    let mut ext = vec![F128::ZERO; ext_len];
    rand.fill_words(ZkStream::LevelZeroMaskLane, lane as u64, 0, &mut data);
    rand.fill_words(ZkStream::LevelZeroMaskLane, lane as u64, d, &mut ext);
    (data, ext)
}

/// Salt of level-0 leaf `x`, from `rand` (stream
/// [`ZkStream::LevelZeroLeafSalt`], word `x`).
pub fn zk_leaf_salt(rand: &ZkRandomness, x: usize) -> [u8; ZK_SALT_BYTES] {
    let mut w = [F128::ZERO];
    rand.fill_words(ZkStream::LevelZeroLeafSalt, 0, x, &mut w);
    word_salt(w[0])
}

/// Prover-side state of the zero-knowledge level-0 commitment beyond
/// [`ProverData`]: the mask-lane symbols and salts of every leaf, and the
/// randomness the mask lanes are regenerated from.
///
/// The randomness must be fresh for every proof (and every restart of a
/// proof); it is secret and never enters the transcript. The leaf tails and
/// the randomness are wiped when the value drops.
pub struct LevelZeroMasks {
    rand: ZkRandomness,
    log_dim: usize,
    ext_len: usize,
    num_leaves: usize,
    num_lanes: usize,
    /// `tail[x·3 .. x·3 + 3] = [g_0(x), g_1(x), salt word of leaf x]`, or
    /// empty when the commitment streamed the mask lanes directly into the
    /// salted Merkle tree.
    tail: Vec<F128>,
}

impl Drop for LevelZeroMasks {
    fn drop(&mut self) {
        // The salts of unopened leaves are what hides those leaves.
        if crate::wipe_once_enabled() {
            crate::zk::wipe::wipe_and_release_in_place(&mut self.tail);
        } else {
            wipe_vec(&mut self.tail);
        }
    }
}

impl LevelZeroMasks {
    /// Release the leaf-tail buffer immediately to the OS via `MADV_DONTNEED`
    /// when cross-prove witness pooling is inactive, then drop `self` (wiping
    /// the randomness seed).
    pub fn release_to_os(mut self) {
        if crate::witgen_opt_enabled() && !crate::keep_witness_pool() {
            crate::zk::wipe::wipe_and_release_vec(take(&mut self.tail));
        }
        drop(self);
    }

    /// Extension length `R` the commitment was made with.
    pub fn ext_len(&self) -> usize {
        self.ext_len
    }

    /// Number of level-0 leaves (codeword positions).
    pub fn num_leaves(&self) -> usize {
        self.num_leaves
    }

    /// Number of committed data lanes `t`.
    pub fn num_lanes(&self) -> usize {
        self.num_lanes
    }

    /// Whether the commitment streamed its data codeword and leaf tails into
    /// the salted Merkle tree without retaining them in memory.
    pub fn is_streamed(&self) -> bool {
        self.tail.is_empty()
    }

    /// Randomness handle from which mask-lane coefficients and leaf salts are
    /// derived.
    pub fn randomness(&self) -> &ZkRandomness {
        &self.rand
    }

    /// The trailing words of leaf `x`: `[g_0(x), g_1(x), salt word]`.
    pub fn tail_row(&self, x: usize) -> &[F128] {
        &self.tail[x * ZK_LEAF_TAIL_WORDS..(x + 1) * ZK_LEAF_TAIL_WORDS]
    }

    /// Mask-lane symbols `g_0(x), g_1(x)` of leaf `x`.
    pub fn mask_symbols(&self, x: usize) -> [F128; ZK_MASK_LANES] {
        let row = self.tail_row(x);
        [row[0], row[1]]
    }

    /// Salt of leaf `x`.
    pub fn salt(&self, x: usize) -> [u8; ZK_SALT_BYTES] {
        word_salt(self.tail_row(x)[ZK_MASK_LANES])
    }

    /// Coefficients `(G_lane, G_lane^ext)` of mask lane `lane`, regenerated
    /// from the randomness (see [`zk_mask_lane`]). The caller wipes them.
    pub fn mask_lane(&self, lane: usize) -> (Vec<F128>, Vec<F128>) {
        zk_mask_lane(&self.rand, lane, self.log_dim, self.ext_len)
    }

    /// The opened level-0 row at position `x` in zero-knowledge mode: the
    /// `t` data words of `codeword` (the [`ProverData`] codeword, `t` words
    /// per position), then `g_0(x)`, `g_1(x)` and the salt word.
    pub fn opened_row(&self, codeword: &[F128], t: usize, x: usize) -> Vec<F128> {
        let mut row = Vec::with_capacity(t + ZK_LEAF_TAIL_WORDS);
        row.extend_from_slice(&codeword[x * t..(x + 1) * t]);
        row.extend_from_slice(self.tail_row(x));
        row
    }
}

/// Mask-lane codewords up to this many words are transformed on the scalar
/// kernel.
const MASK_LANES_SCALAR_WORDS: usize = 1 << 16;

/// The leaf tails of the zero-knowledge level-0 commitment, position-major
/// (`[g_0(x), g_1(x), salt word]` per position `x < n`): the two mask lanes
/// expanded from `rand` and encoded like data lanes (replicate fill,
/// extension, transform from layer `log_inv_rate`), and the salts. Every
/// temporary is wiped before it is freed.
fn mask_lane_tails(
    rand: &ZkRandomness,
    d: usize,
    ext_len: usize,
    n: usize,
    weights: &[F128],
    ntt: &AdditiveNttF128,
    log_inv_rate: usize,
) -> Vec<F128> {
    let log_dim = d.trailing_zeros() as usize;
    let mut msg = vec![F128::ZERO; ZK_MASK_LANES * d];
    let mut ext = vec![F128::ZERO; ZK_MASK_LANES * ext_len];
    for lane in 0..ZK_MASK_LANES {
        let (mut g, mut g_ext) = zk_mask_lane(rand, lane, log_dim, ext_len);
        msg[lane * d..(lane + 1) * d].copy_from_slice(&g);
        ext[lane * ext_len..(lane + 1) * ext_len].copy_from_slice(&g_ext);
        if crate::wipe_once_enabled() {
            crate::zk::wipe::wipe_and_release_vec(g);
            crate::zk::wipe::wipe_and_release_vec(g_ext);
        } else {
            wipe_vec(&mut g);
            wipe_vec(&mut g_ext);
        }
    }
    // Replicate fill of the two-lane message, serial: two lanes are too
    // narrow for the tiled parallel fill to pay for its task dispatch.
    let mut cw = vec![F128::ZERO; n * ZK_MASK_LANES];
    let (first, rest) = cw.split_at_mut(ZK_MASK_LANES * d);
    for (p, pair) in first
        .as_chunks_mut::<ZK_MASK_LANES>()
        .0
        .iter_mut()
        .enumerate()
    {
        pair[0] = msg[p];
        pair[1] = msg[d + p];
    }
    for copy in rest.chunks_exact_mut(ZK_MASK_LANES * d) {
        copy.copy_from_slice(first);
    }
    inject_lane_extension(&mut cw, &msg, &ext, ext_len, ZK_MASK_LANES, d, weights);
    // Small transforms run on the scalar kernel (one task, no dispatch
    // latency); both kernels compute the same codeword.
    if cw.len() <= MASK_LANES_SCALAR_WORDS {
        ntt.forward_transform_interleaved_scalar_from_layer(&mut cw, ZK_MASK_LANES, log_inv_rate);
    } else {
        ntt.forward_transform_interleaved_live_from_layer(
            &mut cw,
            ZK_MASK_LANES,
            ZK_MASK_LANES,
            log_inv_rate,
        );
    }
    if crate::wipe_once_enabled() {
        crate::zk::wipe::wipe_and_release_vec(msg);
        crate::zk::wipe::wipe_and_release_vec(ext);
    } else {
        wipe_vec(&mut msg);
        wipe_vec(&mut ext);
    }
    let mut salts = vec![F128::ZERO; n];
    rand.fill_words(ZkStream::LevelZeroLeafSalt, 0, 0, &mut salts);
    let mut tail = vec![F128::ZERO; n * ZK_LEAF_TAIL_WORDS];
    tail.par_chunks_mut(ZK_LEAF_TAIL_WORDS)
        .zip(cw.par_chunks(ZK_MASK_LANES))
        .zip(salts.par_iter())
        .for_each(|((row, g), &s)| {
            row[..ZK_MASK_LANES].copy_from_slice(g);
            row[ZK_MASK_LANES] = s;
        });
    if crate::wipe_once_enabled() {
        crate::zk::wipe::wipe_and_release_vec(cw);
        crate::zk::wipe::wipe_and_release_vec(salts);
    } else {
        wipe_vec(&mut cw);
        wipe_vec(&mut salts);
    }
    tail
}

/// Fused replicate-fill + extension injection for `t` extended lanes: writes
/// every slot of `codeword` once (avoiding overwriting the first `ext_len`
/// positions of each coset copy).
/// Worker tasks for the masked commit's data fill when it runs beside the
/// mask branch (`FLOCK_FILL_TASKS`, default 4; `0` = split as finely as the
/// unrestricted fill). The fill is a copy and transpose bounded by memory
/// bandwidth, which two cores already saturate on one memory domain; held to
/// a few workers, it leaves the others to the arithmetic of the mask branch.
fn fill_tasks() -> usize {
    static TASKS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *TASKS.get_or_init(|| {
        std::env::var("FLOCK_FILL_TASKS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4)
    })
}

/// [`replicate_lane_major_fill_extended`] on at most `tasks` rayon workers
/// (same words): the transpose of the first replica's positions and then the
/// copies into the other replicas are each cut into `tasks` serial pieces.
#[allow(clippy::too_many_arguments)]
fn replicate_lane_major_fill_extended_tasks(
    codeword: &mut [F128],
    q: &[F128],
    ext: &[F128],
    ext_len: usize,
    t: usize,
    d: usize,
    weights: &[F128],
    tasks: usize,
) {
    if tasks == 0 || ext_len == 0 {
        replicate_lane_major_fill_extended(codeword, q, ext, ext_len, t, d, weights);
        return;
    }
    let msg_len = t * d;
    debug_assert_eq!(codeword.len(), weights.len() * msg_len);
    let (first, rest) = codeword.split_at_mut(msg_len);
    let w0 = weights[0];
    for (j, row) in first[..ext_len * t].chunks_exact_mut(t).enumerate() {
        for (l, word) in row.iter_mut().enumerate() {
            *word = ext[l * ext_len + j] + w0 * q[l * d + j];
        }
    }
    for (rep, &w) in rest.chunks_mut(msg_len).zip(&weights[1..]) {
        for (j, row) in rep[..ext_len * t].chunks_exact_mut(t).enumerate() {
            for (l, word) in row.iter_mut().enumerate() {
                *word = ext[l * ext_len + j] + w * q[l * d + j];
            }
        }
    }
    if ext_len < d {
        // Transpose positions `ext_len..d`, `tasks` contiguous ranges, each
        // in position tiles of one contiguous run per lane.
        const TILE: usize = 1024;
        let npos = d - ext_len;
        let per = npos.div_ceil(tasks).next_multiple_of(TILE.min(npos.max(1)));
        first[ext_len * t..]
            .par_chunks_mut(per * t)
            .enumerate()
            .for_each(|(i, out)| {
                let base = ext_len + i * per;
                for (k, tile_out) in out.chunks_mut(TILE * t).enumerate() {
                    let p0 = base + k * TILE;
                    let n = tile_out.len() / t;
                    for lane in 0..t {
                        let src = &q[lane * d + p0..lane * d + p0 + n];
                        for (p, &v) in src.iter().enumerate() {
                            tile_out[p * t + lane] = v;
                        }
                    }
                }
            });
    }
    let first_tail = &first[ext_len * t..];
    let tail_len = first_tail.len();
    if tail_len == 0 {
        return;
    }
    // The replica tails as one list of (replica, range) pieces of about
    // equal size, `tasks` of them.
    let reps = weights.len() - 1;
    let total = reps * tail_len;
    let per = total.div_ceil(tasks);
    let rest_ptr = rest.as_mut_ptr() as usize;
    use rayon::prelude::IntoParallelIterator;
    (0..total.div_ceil(per)).into_par_iter().for_each(|i| {
        let (lo, hi) = (i * per, ((i + 1) * per).min(total));
        let mut at = lo;
        while at < hi {
            let (r, off) = (at / tail_len, at % tail_len);
            let n = (tail_len - off).min(hi - at);
            // SAFETY: piece `i` writes words `[lo, hi)` of the concatenated
            // replica tails, disjoint from every other piece, each inside
            // replica `r`'s tail `[r·msg_len + ext_len·t, (r + 1)·msg_len)`.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(
                    (rest_ptr as *mut F128).add(r * msg_len + ext_len * t + off),
                    n,
                )
            };
            crate::copy_nontemporal(dst, &first_tail[off..off + n]);
            at += n;
        }
    });
}

fn replicate_lane_major_fill_extended(
    codeword: &mut [F128],
    q: &[F128],
    ext: &[F128],
    ext_len: usize,
    t: usize,
    d: usize,
    weights: &[F128],
) {
    if ext_len == 0 {
        replicate_lane_major_fill(codeword, q, t, d);
        return;
    }
    let msg_len = t * d;
    debug_assert_eq!(codeword.len(), weights.len() * msg_len);
    let (first, rest) = codeword.split_at_mut(msg_len);
    let w0 = weights[0];
    for (j, row) in first[..ext_len * t].chunks_exact_mut(t).enumerate() {
        for (l, word) in row.iter_mut().enumerate() {
            *word = ext[l * ext_len + j] + w0 * q[l * d + j];
        }
    }
    if ext_len < d {
        transpose_lane_major_positions(first, q, t, d, ext_len..d);
    }
    let first_tail = &first[ext_len * t..];
    const COPY_CHUNK: usize = 1 << 16;
    rest.par_chunks_mut(msg_len)
        .zip(weights[1..].par_iter())
        .for_each(|(rep, &w)| {
            let (rep_ext, rep_tail) = rep.split_at_mut(ext_len * t);
            for (j, row) in rep_ext.chunks_exact_mut(t).enumerate() {
                for (l, word) in row.iter_mut().enumerate() {
                    *word = ext[l * ext_len + j] + w * q[l * d + j];
                }
            }
            if !rep_tail.is_empty() {
                rep_tail
                    .par_chunks_mut(COPY_CHUNK)
                    .zip(first_tail.par_chunks(COPY_CHUNK))
                    .for_each(|(dst, src)| crate::copy_nontemporal(dst, src));
            }
        });
}

/// Parallel uninit counterpart of [`mask_lane_tails`]: avoids serial zero-fills
/// on `msg`/`cw`/`salts`/`tail`, streams leaf salts directly into `tail` in
/// parallel chunks without a `n`-word intermediate allocation, and releases
/// temporaries via `MADV_DONTNEED`.
fn mask_lane_tails_fast(
    rand: &ZkRandomness,
    d: usize,
    ext_len: usize,
    n: usize,
    weights: &[F128],
    ntt: &AdditiveNttF128,
    log_inv_rate: usize,
) -> Vec<F128> {
    let laps = var_os("FLOCK_COMMIT_TIMING").is_some().then(std::time::Instant::now);
    let lap = |name: &str| {
        if let Some(t0) = laps {
            eprintln!("[commit-timing]   mask lanes: {name} done at {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
    };
    let mut msg: Vec<F128> = crate::alloc_uninit_vec(ZK_MASK_LANES * d);
    let mut ext_m: Vec<F128> = crate::alloc_uninit_vec(ZK_MASK_LANES * ext_len);
    {
        let (m0, m1) = msg.split_at_mut(d);
        let (e0, e1) = ext_m.split_at_mut(ext_len);
        rayon::join(
            || {
                rand.fill_words(ZkStream::LevelZeroMaskLane, 0, 0, m0);
                rand.fill_words(ZkStream::LevelZeroMaskLane, 0, d, e0);
            },
            || {
                rand.fill_words(ZkStream::LevelZeroMaskLane, 1, 0, m1);
                rand.fill_words(ZkStream::LevelZeroMaskLane, 1, d, e1);
            },
        );
    }
    lap("randomness");
    let mut cw: Vec<F128> = crate::alloc_uninit_vec(n * ZK_MASK_LANES);
    replicate_lane_major_fill_extended(&mut cw, &msg, &ext_m, ext_len, ZK_MASK_LANES, d, weights);
    crate::zk::wipe::wipe_and_release_vec(msg);
    crate::zk::wipe::wipe_and_release_vec(ext_m);

    lap("replicate fill");
    if cw.len() <= MASK_LANES_SCALAR_WORDS {
        ntt.forward_transform_interleaved_scalar_from_layer(&mut cw, ZK_MASK_LANES, log_inv_rate);
    } else {
        ntt.forward_transform_interleaved_live_from_layer(
            &mut cw,
            ZK_MASK_LANES,
            ZK_MASK_LANES,
            log_inv_rate,
        );
    }

    lap("transform");
    let mut tail: Vec<F128> = crate::alloc_uninit_vec(n * ZK_LEAF_TAIL_WORDS);
    const SALT_CH: usize = 4096;
    tail.par_chunks_mut(SALT_CH * ZK_LEAF_TAIL_WORDS)
        .zip(cw.par_chunks(SALT_CH * ZK_MASK_LANES))
        .enumerate()
        .for_each(|(ci, (t_chunk, g_chunk))| {
            let leaves = g_chunk.len() / ZK_MASK_LANES;
            let base_leaf = ci * SALT_CH;
            let mut salt_buf = [F128::ZERO; 256];
            let mut off = 0;
            while off < leaves {
                let m = (leaves - off).min(256);
                rand.fill_words_serial(
                    ZkStream::LevelZeroLeafSalt,
                    0,
                    base_leaf + off,
                    &mut salt_buf[..m],
                );
                for i in 0..m {
                    let p = off + i;
                    t_chunk[p * ZK_LEAF_TAIL_WORDS] = g_chunk[p * ZK_MASK_LANES];
                    t_chunk[p * ZK_LEAF_TAIL_WORDS + 1] = g_chunk[p * ZK_MASK_LANES + 1];
                    t_chunk[p * ZK_LEAF_TAIL_WORDS + 2] = salt_buf[i];
                }
                off += m;
            }
            crate::zk::wipe::wipe_slice(&mut salt_buf);
        });
    lap("salts and tails");
    crate::zk::wipe::wipe_and_release_vec(cw);
    lap("release");
    tail
}

/// Pipelined salted BLAKE3 commitment: hashes each deep-NTT sub-group's salted
/// leaves and local parent subtree inline on the worker that just finished
/// transforming `sub_data` while `sub_data` is still hot in L2 cache, avoiding
/// a separate DRAM-cold `merkle_tree_salted` sweep over the full codeword.
#[allow(clippy::too_many_arguments)]
fn commit_lane_major_masked_pipelined(
    q: &[F128],
    ext: &[F128],
    ext_len: usize,
    rand: &ZkRandomness,
    d: usize,
    n: usize,
    t: usize,
    weights: &[F128],
    ntt: &AdditiveNttF128,
    params: &PcsParams,
) -> (Commitment, ProverData, LevelZeroMasks) {
    use core::sync::atomic::{AtomicUsize, Ordering};
    let timing = var_os("FLOCK_COMMIT_TIMING").is_some();

    // The mask lanes and leaf tails do not read `q`: they are built beside
    // the data fill. The fill is a memory-bound copy and transpose, the mask
    // branch mostly arithmetic (randomness expansion and the two-lane
    // transform), so the two overlap well on one memory domain.
    let ((tail, dt_mask), (mut codeword, dt_fill)) = rayon::join(
        || {
            let t0 = std::time::Instant::now();
            let tail = mask_lane_tails_fast(rand, d, ext_len, n, weights, ntt, params.log_inv_rate);
            (tail, t0.elapsed())
        },
        || {
            let t0 = std::time::Instant::now();
            let mut codeword = crate::scratch::take_f128(n * t);
            replicate_lane_major_fill_extended_tasks(
                &mut codeword,
                q,
                ext,
                ext_len,
                t,
                d,
                weights,
                fill_tasks(),
            );
            (codeword, t0.elapsed())
        },
    );

    let n_leaves = params.n_leaves();
    let leaf_size = params.leaf_size_bytes();
    let suffix_size = ZK_LEAF_TAIL_WORDS * size_of::<F128>();
    let job_leaves = (1usize << 11).min(n_leaves);
    let mut tree: Vec<Hash> = crate::alloc_uninit_vec(2 * n_leaves - 1);
    let min_local_levels = AtomicUsize::new(usize::MAX);
    let tree_ptr = tree.as_mut_ptr() as usize;

    let t_ntt0 = std::time::Instant::now();
    {
        let tail_ref = &tail;
        let on_sub = |start_elem: usize, sub: &[F128]| {
            let base = start_elem / t;
            let total = sub.len() / t;
            let mut off = 0usize;
            while off < total {
                let len = job_leaves.min(total - off);
                let leaf_start = base + off;
                assert!(
                    len.is_power_of_two() && leaf_start.is_multiple_of(len),
                    "salted leaf job ({leaf_start}, {len}) is not an aligned power of two"
                );
                // SAFETY: each sub-group owns a disjoint aligned `[leaf_start, leaf_start + len)`
                // slice of `tree` and its local parent subtree; `sub` and `tail_ref` are finalized
                // `F128` slices (`16` initialized bytes per word).
                unsafe {
                    let data_words = &sub[off * t..(off + len) * t];
                    let data_bytes =
                        from_raw_parts(data_words.as_ptr() as *const u8, len * leaf_size);
                    let suf_words = &tail_ref[leaf_start * ZK_LEAF_TAIL_WORDS
                        ..(leaf_start + len) * ZK_LEAF_TAIL_WORDS];
                    let suf_bytes =
                        from_raw_parts(suf_words.as_ptr() as *const u8, len * suffix_size);
                    let outs = core::slice::from_raw_parts_mut(
                        (tree_ptr as *mut Hash).add(leaf_start),
                        len,
                    );
                    merkle::hash_salted_leaves_serial(
                        data_bytes,
                        leaf_size,
                        suf_bytes,
                        suffix_size,
                        leaf_start as u64,
                        outs,
                        HashKind::Blake3,
                    );
                    let local_parent_levels = len.trailing_zeros() as usize;
                    min_local_levels.fetch_min(local_parent_levels, Ordering::Relaxed);
                    let mut read_level_start = 0usize;
                    let mut read_level_len = n_leaves;
                    let mut local_start = leaf_start;
                    let mut local_len = len;
                    for _ in 0..local_parent_levels {
                        let write_level_start = read_level_start + read_level_len;
                        let read = from_raw_parts(
                            (tree_ptr as *const Hash).add(read_level_start + local_start),
                            local_len,
                        );
                        let write = core::slice::from_raw_parts_mut(
                            (tree_ptr as *mut Hash).add(write_level_start + (local_start >> 1)),
                            local_len >> 1,
                        );
                        merkle::hash_parents_serial(read, write);
                        read_level_start = write_level_start;
                        read_level_len >>= 1;
                        local_start >>= 1;
                        local_len >>= 1;
                    }
                }
                off += len;
            }
        };
        ntt.forward_transform_interleaved_live_from_layer_with(
            &mut codeword,
            t,
            t,
            params.log_inv_rate,
            Some(DeepPassHook {
                on_sub: &on_sub,
                caller_pool_only: false,
            }),
        );
    }
    let dt_ntt = t_ntt0.elapsed();

    let t_top0 = std::time::Instant::now();
    let prehashed_levels = min_local_levels.load(Ordering::Relaxed);
    assert!(
        prehashed_levels <= job_leaves.trailing_zeros() as usize,
        "no salted leaf job ran"
    );
    let tree = merkle::merkle_tree_from_prehashed_level(
        tree,
        n_leaves,
        HashKind::Blake3,
        prehashed_levels,
    );
    let cap = cap_layer(&tree, n_leaves, params.level_zero_cap_depth()).to_vec();
    if timing {
        eprintln!(
            "[commit-timing] zk mask+salts {:.3} ms | fill+ext {:.3} ms (concurrent) | pipelined ntt+salted-leaves {:.3} ms | merkle top {:.3} ms",
            dt_mask.as_secs_f64() * 1e3,
            dt_fill.as_secs_f64() * 1e3,
            dt_ntt.as_secs_f64() * 1e3,
            t_top0.elapsed().as_secs_f64() * 1e3,
        );
    }
    (
        Commitment {
            cap,
            params: params.clone(),
        },
        ProverData {
            codeword: codeword.into(),
            merkle_tree: tree.into(),
            wipe_codeword: true,
        },
        LevelZeroMasks {
            rand: rand.duplicate(),
            log_dim: params.log_dim(),
            ext_len,
            num_leaves: n,
            num_lanes: t,
            tail,
        },
    )
}

/// The zero-knowledge level-0 commit: the extended data lanes of
/// [`commit_lane_major_extended`] (same `q`, `ext`, `ext_len`, same
/// requirements), plus the two mask lanes and salted leaves of the section
/// comment above, all expanded from `rand` (fresh for every proof attempt).
///
/// Returns the commitment (the cap of the salted tree), the prover data
/// (codeword of the `t` data lanes, exactly as the extended commit produces
/// it, and the salted tree) and the [`LevelZeroMasks`]. The data codeword,
/// the mask lanes and the salts are all computed for every position and
/// every lane, with no content-dependent shortcut. CPU only, staged
/// (transform, then tree). The data codeword is wiped when the prover data
/// drop, the leaf tails when the masks drop; scratch buffers given back
/// during the commit are wiped ([`ZkScratchGuard`]).
pub fn commit_lane_major_masked(
    q: &[F128],
    ext: &[F128],
    ext_len: usize,
    rand: &ZkRandomness,
    params: &PcsParams,
) -> (Commitment, ProverData, LevelZeroMasks) {
    let _wipe = ZkScratchGuard::enter();
    params.validate();
    assert!(
        params.zk,
        "mask lanes and salted leaves are the zero-knowledge mode's commitment"
    );
    assert!(
        params.lane_major(),
        "the masked commit needs the lane-major layout (num_lanes set)"
    );
    let t = params.num_ntts();
    let d = 1usize << params.log_dim();
    let full_len = 1usize << params.log_msg_len();
    assert!(
        q.len() == full_len || q.len() == t * d,
        "lane-major message length {} must be 2^log_msg_len ({full_len}) or t·2^log_dim ({})",
        q.len(),
        t * d
    );
    debug_assert!(
        q[t * d..].iter().all(|w| w.is_zero()),
        "lanes >= num_lanes must be identically zero"
    );
    assert!(
        ext_len <= d,
        "extension length {ext_len} exceeds the lane length 2^log_dim = {d}"
    );
    assert_eq!(
        ext.len(),
        t * ext_len,
        "need ext_len extension words for each of the {t} committed lanes"
    );
    let timing = var_os("FLOCK_COMMIT_TIMING").is_some();
    let n = params.n_positions();
    let weights = extension_coset_weights(params.log_dim(), params.log_inv_rate);
    let ntt = AdditiveNttF128::standard(params.k_code());

    if crate::zk_commit_pipe_enabled()
        && params.merkle_hash == HashKind::Blake3
        && n >= 2
    {
        return commit_lane_major_masked_pipelined(
            q, ext, ext_len, rand, d, n, t, &weights, &ntt, params,
        );
    }

    // The data lanes and the mask lanes (with the leaf tails) are
    // independent; the mask branch is small (two lanes) and runs beside the
    // data transform instead of after it.
    let ((codeword, t_data), (tail, t_mask)) = rayon::join(
        || {
            let t0 = std::time::Instant::now();
            let mut codeword = crate::scratch::take_f128(n * t);
            replicate_lane_major_fill(&mut codeword, q, t, d);
            inject_lane_extension(&mut codeword, q, ext, ext_len, t, d, &weights);
            ntt.forward_transform_interleaved_live_from_layer(
                &mut codeword,
                t,
                t,
                params.log_inv_rate,
            );
            (codeword, t0.elapsed())
        },
        || {
            let t0 = std::time::Instant::now();
            let tail = mask_lane_tails(rand, d, ext_len, n, &weights, &ntt, params.log_inv_rate);
            (tail, t0.elapsed())
        },
    );

    // Salted tree.
    let t_tree = std::time::Instant::now();
    let as_bytes = |words: &[F128]| -> &[u8] {
        // SAFETY: `F128` is `repr(C, align(16))` with two `u64` fields and no
        // padding, so a slice of `n` words is `16·n` initialized bytes.
        unsafe { from_raw_parts(words.as_ptr() as *const u8, size_of_val(words)) }
    };
    let tree = merkle_tree_salted(
        as_bytes(&codeword),
        params.n_leaves(),
        as_bytes(&tail),
        params.merkle_hash,
    );
    let cap = cap_layer(&tree, params.n_leaves(), params.level_zero_cap_depth()).to_vec();
    if timing {
        eprintln!(
            "[commit-timing] zk data lanes {:.3} ms | mask lanes + salts {:.3} ms (concurrent) \
             | salted tree {:.3} ms",
            t_data.as_secs_f64() * 1e3,
            t_mask.as_secs_f64() * 1e3,
            t_tree.elapsed().as_secs_f64() * 1e3
        );
    }
    (
        Commitment {
            cap,
            params: params.clone(),
        },
        ProverData {
            codeword: codeword.into(),
            merkle_tree: tree.into(),
            wipe_codeword: true,
        },
        LevelZeroMasks {
            rand: rand.duplicate(),
            log_dim: params.log_dim(),
            ext_len,
            num_leaves: n,
            num_lanes: t,
            tail,
        },
    )
}

/// Maximum `F128` words in a single sub-coset position tile (`576 MiB`, sizing
/// `2^20 × 34` lanes to `544 MiB` on 2x downscale while keeping all `t` lanes
/// contiguous per leaf so 16-way SIMD BLAKE3 and `fused4` NTT kernels engage).
const MAX_STREAM_TILE_WORDS: usize = 36 << 20;

/// Choose `(k_split, b_len)` (`b_len = 2^(log_dim - k_split)`) so each
/// `b_len × t` sub-coset position tile fits within `max_tile_words` (down to
/// `b_len = 1` when `max_tile_words < t`).
fn subcoset_split_with_cap(log_dim: usize, t: usize, max_tile_words: usize) -> (usize, usize) {
    let cap = max_tile_words.max(t);
    let mut k_split = 0usize;
    while k_split < log_dim && ((1usize << (log_dim - k_split)) * t) > cap {
        k_split += 1;
    }
    (k_split, 1usize << (log_dim - k_split))
}

/// Linear combination coefficients `alpha[0..2^k_split]` (`alpha[0] == 1`) that
/// layers `log_inv_rate .. log_inv_rate + k_split` of `ntt` apply to the
/// `2^k_split` length-`b_len` chunks of coset `subcoset_idx >> k_split` to
/// form sub-coset `subcoset_idx`.
fn subcoset_alphas(
    ntt: &AdditiveNttF128,
    log_inv_rate: usize,
    k_split: usize,
    subcoset_idx: usize,
) -> Vec<F128> {
    let k_len = 1usize << k_split;
    let mut alpha = vec![F128::ZERO; k_len];
    alpha[0] = F128::ONE;
    let mut cur = 1usize;
    for j in (0..k_split).rev() {
        let bit = (subcoset_idx >> (k_split - 1 - j)) & 1;
        let blk = subcoset_idx >> (k_split - j);
        let mut m = ntt.twiddle(log_inv_rate + j, blk);
        if bit == 1 {
            m += F128::ONE;
        }
        for i in 0..cur {
            alpha[cur + i] = alpha[i] * m;
        }
        cur <<= 1;
    }
    alpha
}

/// Transpose and fold `(q, ext)` directly into a `b_len × t` sub-coset tile
/// (`tile[u * t + l]`), fusing the message transpose, optional ZK coset
/// extension `ext[l*ext_len + p] + w_s * q[l*d + p]` (`p < ext_len`), and the
/// top `k_split` butterfly layers (`alphas`) into a single write pass.
#[allow(clippy::too_many_arguments)]
fn fill_subcoset_tile(
    tile: &mut [F128],
    q: &[F128],
    ext: &[F128],
    ext_len: usize,
    w_s: F128,
    alphas: &[F128],
    t: usize,
    live: usize,
    d: usize,
    b_len: usize,
) {
    use crate::field::F256Unreduced;
    debug_assert_eq!(tile.len(), b_len * t);
    debug_assert_eq!(alphas.len() * b_len, d);
    debug_assert!(live <= t);
    let threads = rayon::current_num_threads().max(1);
    let pos_tile = (b_len / (4 * threads)).clamp(64, 1024);
    let k_len = alphas.len();

    tile.par_chunks_mut(pos_tile * t)
        .enumerate()
        .for_each(|(ti, out)| {
            let u0 = ti * pos_tile;
            let cnt = out.len() / t;
            if k_len == 1 && u0 >= ext_len {
                for l in 0..live {
                    let src = &q[l * d + u0..l * d + u0 + cnt];
                    for (r, &v) in src.iter().enumerate() {
                        out[r * t + l] = v;
                    }
                }
            } else if u0 >= ext_len {
                for l in 0..live {
                    let lane_q = &q[l * d..(l + 1) * d];
                    for r in 0..cnt {
                        let u = u0 + r;
                        let mut acc = F256Unreduced::ZERO;
                        for (k_minus_1, &ak) in alphas[1..].iter().enumerate() {
                            acc ^= ak.mul_unreduced(lane_q[(k_minus_1 + 1) * b_len + u]);
                        }
                        out[r * t + l] = lane_q[u] + acc.reduce();
                    }
                }
            } else {
                for l in 0..live {
                    let lane_q = &q[l * d..(l + 1) * d];
                    let lane_ext = if ext_len > 0 {
                        &ext[l * ext_len..(l + 1) * ext_len]
                    } else {
                        &[]
                    };
                    let word_at = |p: usize| -> F128 {
                        if p < ext_len {
                            lane_ext[p] + w_s * lane_q[p]
                        } else {
                            lane_q[p]
                        }
                    };
                    for r in 0..cnt {
                        let u = u0 + r;
                        let mut acc = F256Unreduced::ZERO;
                        for (k_minus_1, &ak) in alphas[1..].iter().enumerate() {
                            acc ^= ak.mul_unreduced(word_at((k_minus_1 + 1) * b_len + u));
                        }
                        out[r * t + l] = word_at(u) + acc.reduce();
                    }
                }
            }
            if live < t {
                for r in 0..cnt {
                    out[r * t + live..(r + 1) * t].fill(F128::ZERO);
                }
            }
        });
}

/// Hash `log2(len)` local parent levels above an aligned `[leaf_start,
/// leaf_start + len)` leaf range inside `tree` while its leaf chaining values
/// are hot in L1/L2 cache.
///
/// # Safety
/// `tree_ptr` must point to an allocation of `2 * n_leaves - 1` `Hash` slots,
/// `len` must be a power of two dividing `leaf_start` with `leaf_start + len <=
/// n_leaves`, and no concurrent task may access the same aligned subtree.
unsafe fn hash_local_parent_levels_raw(
    tree_ptr: usize,
    n_leaves: usize,
    leaf_start: usize,
    len: usize,
) -> usize {
    let local_parent_levels = len.trailing_zeros() as usize;
    let mut read_level_start = 0usize;
    let mut read_level_len = n_leaves;
    let mut local_start = leaf_start;
    let mut local_len = len;
    for _ in 0..local_parent_levels {
        let write_level_start = read_level_start + read_level_len;
        let read = unsafe {
            from_raw_parts(
                (tree_ptr as *const Hash).add(read_level_start + local_start),
                local_len,
            )
        };
        let write = unsafe {
            core::slice::from_raw_parts_mut(
                (tree_ptr as *mut Hash).add(write_level_start + (local_start >> 1)),
                local_len >> 1,
            )
        };
        merkle::hash_parents_serial(read, write);
        read_level_start = write_level_start;
        read_level_len >>= 1;
        local_start >>= 1;
        local_len >>= 1;
    }
    local_parent_levels
}

/// Streaming lane-major commitment for single-chunk BLAKE3 leaves (`t <= 64`
/// lanes, up to 1,024 B per leaf): encodes `q` over bounded `b_len × t`
/// sub-coset position tiles (keeping all `t` lanes contiguous per leaf so the
/// full-width AVX-512 NTT and 16-way SIMD BLAKE3 leaf hasher run without
/// scalar block fallbacks), hashes finished leaves and local parent levels
/// while L2-hot, and never allocates or retains the `n · t` codeword.
///
/// The returned [`ProverData`] has an empty `codeword`; Ligerito recomputes
/// only the queried level-0 rows at opening time via
/// [`recompute_lane_major_queried_rows`]. Commitment and Merkle tree are
/// bit-for-bit identical to [`commit_lane_major`].
pub fn commit_lane_major_streamed(q: &[F128], params: &PcsParams) -> (Commitment, ProverData) {
    commit_lane_major_streamed_with_cap(q, params, MAX_STREAM_TILE_WORDS)
}

fn commit_lane_major_streamed_with_cap(
    q: &[F128],
    params: &PcsParams,
    max_tile_words: usize,
) -> (Commitment, ProverData) {
    use core::sync::atomic::{AtomicUsize, Ordering};
    params.validate();
    if !params.lane_major()
        || params.merkle_hash != HashKind::Blake3
        || params.num_ntts() > 64
        || params.n_positions() < 2
    {
        return commit_lane_major(q, params);
    }
    let t = params.num_ntts();
    let d = 1usize << params.log_dim();
    let full_len = 1usize << params.log_msg_len();
    assert!(
        q.len() == full_len || q.len() == t * d,
        "lane-major message length {} must be 2^log_msg_len ({full_len}) or t·2^log_dim ({})",
        q.len(),
        t * d
    );
    debug_assert!(
        q[t * d..].iter().all(|w| w.is_zero()),
        "lanes >= num_lanes must be identically zero"
    );

    let timing = var_os("FLOCK_COMMIT_TIMING").is_some();
    let t0 = std::time::Instant::now();
    let live = live_lane_count(q, t, d, params);
    let n = params.n_positions();
    let n_leaves = params.n_leaves();
    let leaf_size = params.leaf_size_bytes();
    debug_assert_eq!(n, n_leaves);
    let (k_split, b_len) = subcoset_split_with_cap(params.log_dim(), t, max_tile_words);
    let subblock_layer = params.log_inv_rate + k_split;
    let n_tiles = n / b_len;

    let mut tile_buf = crate::scratch::take_f128(b_len * t);
    let job_leaves = (1usize << 11).min(b_len);
    let mut tree: Vec<Hash> = crate::alloc_uninit_vec(2 * n_leaves - 1);
    let tree_ptr = tree.as_mut_ptr() as usize;
    let min_local_levels = AtomicUsize::new(usize::MAX);
    let ntt = AdditiveNttF128::standard(params.k_code());

    for c in 0..n_tiles {
        let leaf_base = c * b_len;
        let alphas = subcoset_alphas(&ntt, params.log_inv_rate, k_split, c);
        fill_subcoset_tile(&mut tile_buf, q, &[], 0, F128::ZERO, &alphas, t, live, d, b_len);
        let on_sub = |start_elem: usize, sub: &[F128]| {
            let base = start_elem / t;
            let total = sub.len() / t;
            let mut off = 0usize;
            while off < total {
                let len = job_leaves.min(total - off);
                let leaf_start = leaf_base + base + off;
                assert!(
                    len.is_power_of_two() && leaf_start.is_multiple_of(len),
                    "streamed leaf job ({leaf_start}, {len}) is not an aligned power of two"
                );
                // SAFETY: each sub-group across sub-cosets owns a disjoint aligned
                // `[leaf_start, leaf_start + len)` slice of `tree`; `sub` holds finalized
                // `t`-lane `F128` rows.
                unsafe {
                    let sub_words = &sub[off * t..(off + len) * t];
                    let bytes =
                        from_raw_parts(sub_words.as_ptr() as *const u8, len * leaf_size);
                    let outs = core::slice::from_raw_parts_mut(
                        (tree_ptr as *mut Hash).add(leaf_start),
                        len,
                    );
                    merkle::hash_leaves_serial(bytes, leaf_size, outs, HashKind::Blake3);
                    let lvl =
                        hash_local_parent_levels_raw(tree_ptr, n_leaves, leaf_start, len);
                    min_local_levels.fetch_min(lvl, Ordering::Relaxed);
                }
                off += len;
            }
        };
        ntt.forward_transform_subblock_live_with(
            &mut tile_buf,
            t,
            live,
            subblock_layer,
            c,
            Some(DeepPassHook {
                on_sub: &on_sub,
                caller_pool_only: false,
            }),
        );
    }
    crate::scratch::release_f128(tile_buf);
    let dt_tiles = t0.elapsed();

    let t_top = std::time::Instant::now();
    let prehashed_levels = min_local_levels.load(Ordering::Relaxed);
    assert!(
        prehashed_levels <= job_leaves.trailing_zeros() as usize,
        "no streamed leaf job ran"
    );
    let merkle_tree = merkle::merkle_tree_from_prehashed_level(
        tree,
        n_leaves,
        HashKind::Blake3,
        prehashed_levels,
    );
    let cap = cap_layer(&merkle_tree, n_leaves, params.level_zero_cap_depth()).to_vec();
    if timing {
        eprintln!(
            "[commit-timing] streamed clear tiles ({n_tiles}×2^{}, {t} lanes) {:.2} ms | merkle top {:.2} ms",
            b_len.trailing_zeros(),
            dt_tiles.as_secs_f64() * 1e3,
            t_top.elapsed().as_secs_f64() * 1e3,
        );
    }
    (
        Commitment {
            cap,
            params: params.clone(),
        },
        ProverData {
            codeword: Vec::new().into(),
            merkle_tree: merkle_tree.into(),
            wipe_codeword: false,
        },
    )
}

/// Streaming zero-knowledge level-0 commitment for single-chunk BLAKE3 data
/// leaves (`t <= 64` lanes): evaluates bounded `b_len × t` sub-coset position
/// tiles (alongside the matching `b_len × 2` mask-lane sub-coset tile and
/// stack-streamed leaf salts) so each finished deep-NTT sub-group hashes its
/// salted BLAKE3 leaves and local parent levels in a single 16-way SIMD pass
/// without ever holding the `n · t` data codeword or `n · 3` `LevelZeroMasks`
/// tail buffer in RAM.
///
/// Commitment and salted Merkle tree are bit-for-bit identical to
/// [`commit_lane_major_masked`]; queried level-0 rows are recomputed at opening
/// time via [`recompute_masked_queried_rows`].
pub fn commit_lane_major_masked_streamed(
    q: &[F128],
    ext: &[F128],
    ext_len: usize,
    rand: &ZkRandomness,
    params: &PcsParams,
) -> (Commitment, ProverData, LevelZeroMasks) {
    commit_lane_major_masked_streamed_with_cap(q, ext, ext_len, rand, params, MAX_STREAM_TILE_WORDS)
}

fn commit_lane_major_masked_streamed_with_cap(
    q: &[F128],
    ext: &[F128],
    ext_len: usize,
    rand: &ZkRandomness,
    params: &PcsParams,
    max_tile_words: usize,
) -> (Commitment, ProverData, LevelZeroMasks) {
    use core::sync::atomic::{AtomicUsize, Ordering};
    let _wipe = ZkScratchGuard::enter();
    params.validate();
    assert!(
        params.zk,
        "mask lanes and salted leaves are the zero-knowledge mode's commitment"
    );
    assert!(
        params.lane_major(),
        "the masked commit needs the lane-major layout (num_lanes set)"
    );
    if params.merkle_hash != HashKind::Blake3
        || params.num_ntts() > 64
        || params.n_positions() < 2
    {
        return commit_lane_major_masked(q, ext, ext_len, rand, params);
    }
    let t = params.num_ntts();
    let d = 1usize << params.log_dim();
    let full_len = 1usize << params.log_msg_len();
    assert!(
        q.len() == full_len || q.len() == t * d,
        "lane-major message length {} must be 2^log_msg_len ({full_len}) or t·2^log_dim ({})",
        q.len(),
        t * d
    );
    debug_assert!(
        q[t * d..].iter().all(|w| w.is_zero()),
        "lanes >= num_lanes must be identically zero"
    );
    assert!(
        ext_len <= d,
        "extension length {ext_len} exceeds the lane length 2^log_dim = {d}"
    );
    assert_eq!(
        ext.len(),
        t * ext_len,
        "need ext_len extension words for each of the {t} committed lanes"
    );

    let timing = var_os("FLOCK_COMMIT_TIMING").is_some();
    let t_tiles0 = std::time::Instant::now();
    let n = params.n_positions();
    let n_leaves = params.n_leaves();
    let leaf_size = params.leaf_size_bytes();
    let suffix_size = ZK_LEAF_TAIL_WORDS * size_of::<F128>();
    debug_assert_eq!(n, n_leaves);
    let weights = extension_coset_weights(params.log_dim(), params.log_inv_rate);
    let ntt = AdditiveNttF128::standard(params.k_code());
    let (k_split, b_len) = subcoset_split_with_cap(params.log_dim(), t, max_tile_words);
    let subblock_layer = params.log_inv_rate + k_split;
    let n_tiles = n / b_len;

    let mut mask_msg: Vec<F128> = crate::alloc_uninit_vec(ZK_MASK_LANES * d);
    let mut mask_ext: Vec<F128> = crate::alloc_uninit_vec(ZK_MASK_LANES * ext_len);
    {
        let (m0, m1) = mask_msg.split_at_mut(d);
        let (e0, e1) = mask_ext.split_at_mut(ext_len);
        rayon::join(
            || {
                rand.fill_words(ZkStream::LevelZeroMaskLane, 0, 0, m0);
                rand.fill_words(ZkStream::LevelZeroMaskLane, 0, d, e0);
            },
            || {
                rand.fill_words(ZkStream::LevelZeroMaskLane, 1, 0, m1);
                rand.fill_words(ZkStream::LevelZeroMaskLane, 1, d, e1);
            },
        );
    }

    let mut tile_buf = crate::scratch::take_f128(b_len * t);
    let mut mask_tile: Vec<F128> = crate::alloc_uninit_vec(b_len * ZK_MASK_LANES);
    let job_leaves = (1usize << 11).min(b_len);
    let mut tree: Vec<Hash> = crate::alloc_uninit_vec(2 * n_leaves - 1);
    let tree_ptr = tree.as_mut_ptr() as usize;
    let min_local_levels = AtomicUsize::new(usize::MAX);

    for c in 0..n_tiles {
        let leaf_base = c * b_len;
        let w_s = weights[c >> k_split];
        let alphas = subcoset_alphas(&ntt, params.log_inv_rate, k_split, c);

        fill_subcoset_tile(
            &mut mask_tile,
            &mask_msg,
            &mask_ext,
            ext_len,
            w_s,
            &alphas,
            ZK_MASK_LANES,
            ZK_MASK_LANES,
            d,
            b_len,
        );
        ntt.forward_transform_subblock_live_with(
            &mut mask_tile,
            ZK_MASK_LANES,
            ZK_MASK_LANES,
            subblock_layer,
            c,
            None,
        );

        fill_subcoset_tile(&mut tile_buf, q, ext, ext_len, w_s, &alphas, t, t, d, b_len);
        let mask_ref: &[F128] = &mask_tile;
        let on_sub = |start_elem: usize, sub: &[F128]| {
            let base = start_elem / t;
            let total = sub.len() / t;
            let mut salt_buf = [F128::ZERO; 256];
            let mut suf_words = [F128::ZERO; 256 * ZK_LEAF_TAIL_WORDS];
            let mut off = 0usize;
            while off < total {
                let len = job_leaves.min(total - off);
                let local_base = base + off;
                let leaf_start = leaf_base + local_base;
                assert!(
                    len.is_power_of_two() && leaf_start.is_multiple_of(len),
                    "streamed salted leaf job ({leaf_start}, {len}) is not an aligned power of two"
                );
                let mut s_off = 0usize;
                while s_off < len {
                    let m = (len - s_off).min(256);
                    rand.fill_words_serial(
                        ZkStream::LevelZeroLeafSalt,
                        0,
                        leaf_start + s_off,
                        &mut salt_buf[..m],
                    );
                    for i in 0..m {
                        let p = local_base + s_off + i;
                        suf_words[i * ZK_LEAF_TAIL_WORDS] = mask_ref[p * ZK_MASK_LANES];
                        suf_words[i * ZK_LEAF_TAIL_WORDS + 1] = mask_ref[p * ZK_MASK_LANES + 1];
                        suf_words[i * ZK_LEAF_TAIL_WORDS + 2] = salt_buf[i];
                    }
                    let data_words = &sub[(off + s_off) * t..(off + s_off + m) * t];
                    // SAFETY: each sub-group owns a disjoint `[leaf_start, leaf_start + len)`
                    // slice of `tree`; `data_words` and `suf_words[..m*3]` are initialized.
                    unsafe {
                        let data_bytes =
                            from_raw_parts(data_words.as_ptr() as *const u8, m * leaf_size);
                        let suf_bytes =
                            from_raw_parts(suf_words.as_ptr() as *const u8, m * suffix_size);
                        let outs = core::slice::from_raw_parts_mut(
                            (tree_ptr as *mut Hash).add(leaf_start + s_off),
                            m,
                        );
                        merkle::hash_salted_leaves_serial(
                            data_bytes,
                            leaf_size,
                            suf_bytes,
                            suffix_size,
                            (leaf_start + s_off) as u64,
                            outs,
                            HashKind::Blake3,
                        );
                    }
                    s_off += m;
                }
                let lvl =
                    unsafe { hash_local_parent_levels_raw(tree_ptr, n_leaves, leaf_start, len) };
                min_local_levels.fetch_min(lvl, Ordering::Relaxed);
                off += len;
            }
            crate::zk::wipe::wipe_slice(&mut salt_buf);
            crate::zk::wipe::wipe_slice(&mut suf_words);
        };
        ntt.forward_transform_subblock_live_with(
            &mut tile_buf,
            t,
            t,
            subblock_layer,
            c,
            Some(DeepPassHook {
                on_sub: &on_sub,
                caller_pool_only: false,
            }),
        );
    }
    crate::zk::wipe::wipe_and_release_vec(mask_msg);
    crate::zk::wipe::wipe_and_release_vec(mask_ext);
    crate::zk::wipe::wipe_and_release_vec(mask_tile);
    crate::scratch::release_f128(tile_buf);
    let dt_tiles = t_tiles0.elapsed();

    let t_top0 = std::time::Instant::now();
    let prehashed_levels = min_local_levels.load(Ordering::Relaxed);
    assert!(
        prehashed_levels <= job_leaves.trailing_zeros() as usize,
        "no streamed salted leaf job ran"
    );
    let tree = merkle::merkle_tree_from_prehashed_level(
        tree,
        n_leaves,
        HashKind::Blake3,
        prehashed_levels,
    );
    let cap = cap_layer(&tree, n_leaves, params.level_zero_cap_depth()).to_vec();
    if timing {
        eprintln!(
            "[commit-timing] zk streamed tiles ({n_tiles}×2^{}, {t} lanes) {:.3} ms | merkle top {:.3} ms",
            b_len.trailing_zeros(),
            dt_tiles.as_secs_f64() * 1e3,
            t_top0.elapsed().as_secs_f64() * 1e3,
        );
    }
    (
        Commitment {
            cap,
            params: params.clone(),
        },
        ProverData {
            codeword: Vec::new().into(),
            merkle_tree: tree.into(),
            wipe_codeword: false,
        },
        LevelZeroMasks {
            rand: rand.duplicate(),
            log_dim: params.log_dim(),
            ext_len,
            num_leaves: n,
            num_lanes: t,
            tail: Vec::new(),
        },
    )
}

/// Recompute only the queried level-0 rows (`t` lanes per position) of a
/// streamed clear lane-major commitment, evaluating only sub-cosets containing
/// queries and pruning unqueried halves at every butterfly layer.
pub fn recompute_lane_major_queried_rows(
    q: &[F128],
    t: usize,
    log_dim: usize,
    log_inv_rate: usize,
    queries: &[usize],
) -> Vec<Vec<F128>> {
    recompute_lane_major_queried_rows_with_cap(
        q,
        t,
        log_dim,
        log_inv_rate,
        queries,
        MAX_STREAM_TILE_WORDS,
    )
}

fn recompute_lane_major_queried_rows_with_cap(
    q: &[F128],
    t: usize,
    log_dim: usize,
    log_inv_rate: usize,
    queries: &[usize],
    max_tile_words: usize,
) -> Vec<Vec<F128>> {
    if queries.is_empty() {
        return Vec::new();
    }
    let d = 1usize << log_dim;
    let log_d = log_dim + log_inv_rate;
    let n = 1usize << log_d;
    assert!(
        q.len() >= t * d,
        "lane-major stack length {} is shorter than t·2^log_dim ({})",
        q.len(),
        t * d
    );
    let mut uniq: Vec<usize> = queries.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    assert!(*uniq.last().unwrap() < n, "query index out of range");

    let mut live = t;
    if var_os("FLOCK_NTT_NO_SKIP").is_none() {
        while live > 0 && q[(live - 1) * d..live * d].iter().all(|w| w.is_zero()) {
            live -= 1;
        }
    }
    let mut uniq_rows: Vec<Vec<F128>> = (0..uniq.len()).map(|_| vec![F128::ZERO; t]).collect();
    if live > 0 {
        let (k_split, b_len) = subcoset_split_with_cap(log_dim, t, max_tile_words);
        let subblock_layer = log_inv_rate + k_split;
        let n_tiles = n / b_len;
        let ntt = AdditiveNttF128::standard(log_d);
        let mut tile_buf = crate::scratch::take_f128(b_len * t);

        for c in 0..n_tiles {
            let p_lo = c * b_len;
            let p_hi = p_lo + b_len;
            let q0 = uniq.partition_point(|&p| p < p_lo);
            let q1 = uniq.partition_point(|&p| p < p_hi);
            if q0 == q1 {
                continue;
            }
            let local_qs: Vec<usize> = uniq[q0..q1].iter().map(|&p| p - p_lo).collect();
            let alphas = subcoset_alphas(&ntt, log_inv_rate, k_split, c);
            fill_subcoset_tile(&mut tile_buf, q, &[], 0, F128::ZERO, &alphas, t, live, d, b_len);
            ntt.forward_transform_subblock_queried(
                &mut tile_buf,
                t,
                live,
                subblock_layer,
                c,
                &local_qs,
            );
            for (row, &lp) in uniq_rows[q0..q1].iter_mut().zip(&local_qs) {
                row[..live].copy_from_slice(&tile_buf[lp * t..lp * t + live]);
            }
        }
        crate::scratch::release_f128(tile_buf);
    }

    queries
        .iter()
        .map(|&pos| {
            let idx = uniq.binary_search(&pos).expect("pos in uniq");
            uniq_rows[idx].clone()
        })
        .collect()
}

/// Recompute only the queried level-0 rows (`t` extended data symbols, two
/// mask-lane symbols, and the leaf salt word) of a streamed zero-knowledge
/// lane-major commitment, evaluating only sub-cosets containing queries and
/// pruning unqueried halves at every butterfly layer.
#[allow(clippy::too_many_arguments)]
pub fn recompute_masked_queried_rows(
    q: &[F128],
    ext: &[F128],
    ext_len: usize,
    masks: &LevelZeroMasks,
    t: usize,
    log_dim: usize,
    log_inv_rate: usize,
    queries: &[usize],
) -> Vec<Vec<F128>> {
    recompute_masked_queried_rows_with_cap(
        q,
        ext,
        ext_len,
        masks,
        t,
        log_dim,
        log_inv_rate,
        queries,
        MAX_STREAM_TILE_WORDS,
    )
}

#[allow(clippy::too_many_arguments)]
fn recompute_masked_queried_rows_with_cap(
    q: &[F128],
    ext: &[F128],
    ext_len: usize,
    masks: &LevelZeroMasks,
    t: usize,
    log_dim: usize,
    log_inv_rate: usize,
    queries: &[usize],
    max_tile_words: usize,
) -> Vec<Vec<F128>> {
    let _wipe = ZkScratchGuard::enter();
    if queries.is_empty() {
        return Vec::new();
    }
    let d = 1usize << log_dim;
    let log_d = log_dim + log_inv_rate;
    let n = 1usize << log_d;
    assert!(
        q.len() >= t * d && ext.len() == t * ext_len && ext_len <= d,
        "invalid streamed masked row recomputation dimensions"
    );
    let mut uniq: Vec<usize> = queries.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    assert!(*uniq.last().unwrap() < n, "query index out of range");

    let row_len = t + ZK_LEAF_TAIL_WORDS;
    let mut uniq_rows: Vec<Vec<F128>> =
        (0..uniq.len()).map(|_| vec![F128::ZERO; row_len]).collect();
    let weights = extension_coset_weights(log_dim, log_inv_rate);
    let ntt = AdditiveNttF128::standard(log_d);
    let (k_split, b_len) = subcoset_split_with_cap(log_dim, t, max_tile_words);
    let subblock_layer = log_inv_rate + k_split;
    let n_tiles = n / b_len;

    let rand = masks.randomness();
    let mut mask_msg: Vec<F128> = crate::alloc_uninit_vec(ZK_MASK_LANES * d);
    let mut mask_ext: Vec<F128> = crate::alloc_uninit_vec(ZK_MASK_LANES * ext_len);
    {
        let (m0, m1) = mask_msg.split_at_mut(d);
        let (e0, e1) = mask_ext.split_at_mut(ext_len);
        rayon::join(
            || {
                rand.fill_words(ZkStream::LevelZeroMaskLane, 0, 0, m0);
                rand.fill_words(ZkStream::LevelZeroMaskLane, 0, d, e0);
            },
            || {
                rand.fill_words(ZkStream::LevelZeroMaskLane, 1, 0, m1);
                rand.fill_words(ZkStream::LevelZeroMaskLane, 1, d, e1);
            },
        );
    }

    let mut tile_buf = crate::scratch::take_f128(b_len * t);
    let mut mask_tile: Vec<F128> = crate::alloc_uninit_vec(b_len * ZK_MASK_LANES);

    for c in 0..n_tiles {
        let p_lo = c * b_len;
        let p_hi = p_lo + b_len;
        let q0 = uniq.partition_point(|&p| p < p_lo);
        let q1 = uniq.partition_point(|&p| p < p_hi);
        if q0 == q1 {
            continue;
        }
        let local_qs: Vec<usize> = uniq[q0..q1].iter().map(|&p| p - p_lo).collect();
        let w_s = weights[c >> k_split];
        let alphas = subcoset_alphas(&ntt, log_inv_rate, k_split, c);

        fill_subcoset_tile(&mut tile_buf, q, ext, ext_len, w_s, &alphas, t, t, d, b_len);
        ntt.forward_transform_subblock_queried(&mut tile_buf, t, t, subblock_layer, c, &local_qs);

        fill_subcoset_tile(
            &mut mask_tile,
            &mask_msg,
            &mask_ext,
            ext_len,
            w_s,
            &alphas,
            ZK_MASK_LANES,
            ZK_MASK_LANES,
            d,
            b_len,
        );
        ntt.forward_transform_subblock_queried(
            &mut mask_tile,
            ZK_MASK_LANES,
            ZK_MASK_LANES,
            subblock_layer,
            c,
            &local_qs,
        );

        for ((row, &pos), &lp) in uniq_rows[q0..q1]
            .iter_mut()
            .zip(&uniq[q0..q1])
            .zip(&local_qs)
        {
            row[..t].copy_from_slice(&tile_buf[lp * t..(lp + 1) * t]);
            row[t..t + ZK_MASK_LANES]
                .copy_from_slice(&mask_tile[lp * ZK_MASK_LANES..(lp + 1) * ZK_MASK_LANES]);
            row[t + ZK_MASK_LANES] = salt_word(&zk_leaf_salt(rand, pos));
        }
    }
    crate::zk::wipe::wipe_and_release_vec(mask_msg);
    crate::zk::wipe::wipe_and_release_vec(mask_ext);
    crate::zk::wipe::wipe_and_release_vec(mask_tile);
    crate::scratch::release_f128(tile_buf);

    let out = queries
        .iter()
        .map(|&pos| {
            let idx = uniq.binary_search(&pos).expect("pos in uniq");
            uniq_rows[idx].clone()
        })
        .collect();
    for row in &mut uniq_rows {
        wipe_vec(row);
    }
    out
}

/// Transpose message positions `pos` of the lane-major stack `q` into the
/// interleaved message `msg[p·t + l] = q[l·D + p]` (a ranged
/// fill), cache-blocked over position tiles like
/// [`replicate_lane_major_fill`].
fn transpose_lane_major_positions(
    msg: &mut [F128],
    q: &[F128],
    t: usize,
    d: usize,
    pos: core::ops::Range<usize>,
) {
    let threads = rayon::current_num_threads().max(1);
    let tile = (pos.len() / (4 * threads)).clamp(64, 1024);
    msg[pos.start * t..pos.end * t]
        .par_chunks_mut(tile * t)
        .enumerate()
        .for_each(|(i, out)| {
            let p0 = pos.start + i * tile;
            let n = out.len() / t;
            for lane in 0..t {
                let src = &q[lane * d + p0..lane * d + p0 + n];
                for (p, &v) in src.iter().enumerate() {
                    out[p * t + lane] = v;
                }
            }
        });
}

/// [`replicate_message_fill`] for a lane-major message: fill `codeword` with
/// `2^r` replicas of the transposed `t`-lane extract, `msg[p·t + l] =
/// q[l·D + p]`. Cache-blocked over position tiles (see
/// [`lane_grid_from_lane_major`]).
fn replicate_lane_major_fill(codeword: &mut [F128], q: &[F128], t: usize, d: usize) {
    let msg_len = t * d;
    debug_assert!(codeword.len().is_multiple_of(msg_len));
    // Positions per tile. Each tile reads ONE contiguous run per lane, so the
    // tile length IS the read burst length: at 64 positions that is a 1 KiB
    // burst per lane, and with `t` lanes whose regions sit `d` elements apart
    // the hardware prefetcher never establishes a stream — measured ~9 GB/s
    // for what is a pure copy. Longer bursts fix that: at m=32 ST the fill
    // goes 136 -> 94 ms median (64 -> 1024 positions; 4096 is slightly worse).
    // At MT it is a wash (bandwidth-saturated across 8 workers either way),
    // so this is an ST/low-thread win taken at zero MT cost.
    //
    // Sized against the work, not fixed: keep at least ~4 tiles per worker so
    // small commits do not lose their parallelism to one huge tile.
    let threads = rayon::current_num_threads().max(1);
    let tile = (d / (4 * threads)).clamp(64, 1024);
    // TRANSPOSE ONCE. Only the first replica is transposed out of the
    // lane-major stack; the others are straight copies of it. The strided
    // transposition is the expensive part (one read stream per lane), the
    // copies run at memcpy speed: at rate 1/4, 31 lanes, 2^17 positions the
    // fill goes 14 → ~9 ms at one thread.
    let (first, rest) = codeword.split_at_mut(msg_len);
    first
        .par_chunks_mut(tile * t)
        .enumerate()
        .for_each(|(tile_idx, out)| {
            let p0 = tile_idx * tile;
            let n = tile.min(d - p0);
            for lane in 0..t {
                let src = &q[lane * d + p0..lane * d + p0 + n];
                for (p, &v) in src.iter().enumerate() {
                    out[p * t + lane] = v;
                }
            }
        });
    let first = &*first;
    const COPY_CHUNK: usize = 1 << 16;
    rest.par_chunks_mut(msg_len).for_each(|rep| {
        rep.par_chunks_mut(COPY_CHUNK)
            .zip(first.par_chunks(COPY_CHUNK))
            .for_each(|(dst, src)| dst.copy_from_slice(src));
    });
}

/// Fill `codeword` with `2^r` replicas of `msg` (`r = log2(codeword.len() /
/// msg.len())`) — the exact state after the first `r` forward-NTT layers on
/// the zero-padded coefficient vector `[msg, 0, …, 0]`. Pair with
/// `forward_transform_interleaved_from_layer(…, r)`. Every slot of `codeword`
/// is written (input contents may be stale/uninit).
pub(crate) fn replicate_message_fill(codeword: &mut [F128], msg: &[F128]) {
    let msg_len = msg.len();
    debug_assert!(codeword.len().is_multiple_of(msg_len));
    const COPY_CHUNK: usize = 1 << 16;
    // Fast finer-grained path only when the chunk size divides `msg_len` (so a
    // COPY_CHUNK-aligned slice never straddles a replica boundary). On the
    // integer-lane commit `msg_len = t · 2^log_dim` is not a power of two, but
    // for real commit sizes `2^log_dim ≥ 2^16 = COPY_CHUNK` still divides it;
    // the guard falls back to per-replica copies otherwise.
    if msg_len >= COPY_CHUNK && msg_len.is_multiple_of(COPY_CHUNK) {
        codeword
            .par_chunks_mut(COPY_CHUNK)
            .enumerate()
            .for_each(|(i, dst)| {
                let src_off = (i * COPY_CHUNK) % msg_len;
                dst.copy_from_slice(&msg[src_off..src_off + dst.len()]);
            });
    } else {
        // One full copy of `msg` per replica (parallel across replicas). Each
        // chunk is exactly `msg_len` long since `codeword.len()` is a multiple.
        codeword.par_chunks_mut(msg_len).for_each(|rep| {
            rep.copy_from_slice(msg);
        });
    }
}

/// Shared tail of [`commit`] / [`commit_into`]: interleaved forward additive
/// NTT (RS-encode every lane) then the initial Merkle tree over codeword rows.
fn finalize_commit(
    codeword: Vec<F128>,
    live_lanes: usize,
    params: &PcsParams,
) -> (Commitment, ProverData) {
    let codeword = commit_encode_finish(codeword, live_lanes, params);
    commit_merkle(codeword, params)
}

/// Stage-1 tail: the interleaved forward NTT only (live-lane aware),
/// returning the encoded codeword (Merkle via [`commit_merkle`]).
fn commit_encode_finish(
    mut codeword: Vec<F128>,
    live_lanes: usize,
    params: &PcsParams,
) -> Vec<F128> {
    let timing = std::env::var_os("FLOCK_COMMIT_TIMING").is_some();
    let t_ntt = std::time::Instant::now();
    // ---- Interleaved forward additive NTT: 2^log_batch_size independent
    // sub-NTTs with shared twiddles. Each sub-NTT operates on its lane of the
    // SoA buffer. The first `log_inv_rate` layers were pre-applied by the
    // caller's replicate-fill (commit_into), so start past them. Lanes
    // `live_lanes..num_ntts` are identically zero (the caller's contract) and
    // ride through untouched — zero lanes encode to zero codewords, so the
    // buffer the Merkle hashes is byte-identical to the full transform's.
    let ntt = AdditiveNttF128::standard(params.k_code());
    ntt.forward_transform_interleaved_live_from_layer(
        &mut codeword,
        params.num_ntts(),
        live_lanes,
        params.log_inv_rate,
    );
    if timing {
        eprintln!(
            "[commit-timing] ntt: {:.2} ms",
            t_ntt.elapsed().as_secs_f64() * 1e3
        );
    }
    codeword
}

/// Stage 2 of the commit: Merkle tree over the encoded codeword.
pub fn commit_merkle(codeword: Vec<F128>, params: &PcsParams) -> (Commitment, ProverData) {
    let timing = std::env::var_os("FLOCK_COMMIT_TIMING").is_some();
    let t_merkle = std::time::Instant::now();

    // ---- Merkle commitment: one leaf per codeword position = num_ntts F128.
    // Zero-copy: cast the codeword Vec<F128> directly to &[u8]. F128 is
    // repr(C, align(16)) with two u64s laid out little-endian — same bytes
    // as the explicit lo.to_le_bytes() + hi.to_le_bytes() serialization.
    let codeword_bytes: &[u8] = unsafe {
        from_raw_parts(
            codeword.as_ptr() as *const u8,
            codeword.len() * size_of::<F128>(),
        )
    };
    // Initial tree: one leaf per codeword position, each containing the
    // row-batch lanes (num_ntts F_{2^128} values = 2^log_batch_size). This is
    // Ligerito's L0 commitment.
    let merkle_tree = merkle_tree(codeword_bytes, params.n_leaves(), params.merkle_hash);
    let cap = cap_layer(
        &merkle_tree,
        params.n_leaves(),
        params.level_zero_cap_depth(),
    )
    .to_vec();
    if timing {
        eprintln!(
            "[commit-timing] merkle: {:.2} ms",
            t_merkle.elapsed().as_secs_f64() * 1e3
        );
    }

    (
        Commitment {
            cap,
            params: params.clone(),
        },
        ProverData {
            codeword: codeword.into(),
            merkle_tree: merkle_tree.into(),
            wipe_codeword: false,
        },
    )
}

/// Tag the current thread as background QoS. On macOS the scheduler then
/// strongly prefers efficiency (E) cores — ideal for the fault/bandwidth-bound
/// codeword pre-fault, which we want OFF the performance cores running witness
/// generation. No-op on other platforms.
#[cfg(target_os = "macos")]
fn set_background_qos() {
    // QOS_CLASS_BACKGROUND = 0x09. Declared inline to avoid a libc dependency.
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    unsafe {
        let _ = pthread_set_qos_class_self_np(0x09, 0);
    }
}
#[cfg(not(target_os = "macos"))]
fn set_background_qos() {}

/// Allocate + zero-fill (pre-fault) the codeword buffer that [`commit_into`]
/// will consume, on a background-QoS (E-core) thread, **while** `gen` runs on
/// the caller's performance threads. Returns `(Some(buf), gen_result)`.
///
/// The codeword alloc is page-fault-bound (first-touch of a fresh 64–512 MB
/// buffer) and scales ~1.0×, so overlapping it with witness generation hides it
/// almost entirely (measured ~99% at m=29 — see `benches/ecore_offload_probe`).
///
/// **Gated for honest single-threaded behavior:** when the rayon pool has ≤ 1
/// thread (i.e. `RAYON_NUM_THREADS=1`), this spawns **zero** OS threads — it
/// runs `gen` and returns `None`, leaving [`commit`] to allocate inline. The
/// whole offload is therefore invisible to truly-serial runs.
pub fn prefault_codeword_during<R>(
    params: &PcsParams,
    generate: impl FnOnce() -> R,
) -> (Option<Vec<F128>>, R) {
    if current_num_threads() <= 1 || var_os("FLOCK_NO_PREFAULT").is_some() {
        // Truly single-threaded (or explicitly disabled): no extra OS thread;
        // commit allocates inline. FLOCK_NO_PREFAULT lets benchmarks A/B the
        // offload and keeps fixed-thread-count sweeps honest.
        return (None, generate());
    }
    let codeword_len = params.n_positions() * params.num_ntts();
    // Warm path: a pooled buffer is already resident — there is nothing to
    // pre-fault, and commit_into writes every slot itself. Skip the thread.
    if let Some(buf) = try_take_f128(codeword_len) {
        return (Some(buf), generate());
    }
    // Cold path: allocate + first-touch on a background-QoS thread, hidden
    // under witness generation. (commit_into rewrites all slots, so the
    // zero values themselves don't matter — the page faults do.)
    scope(|s| {
        let h = s.spawn(move || {
            set_background_qos();
            let mut buf: Vec<F128> = alloc_uninit_f128_vec(codeword_len);
            unsafe {
                write_bytes(buf.as_mut_ptr(), 0u8, codeword_len);
            }
            buf
        });
        let r = generate();
        (Some(h.join().unwrap()), r)
    })
}

#[cfg(test)]
mod tests {
    use core::slice::from_raw_parts;

    use crate::{
        merkle::{cap_layer, merkle_tree},
        ntt::AdditiveNttF128,
        pcs::{
            commit::{
                BatchedGrinding, F128, FoldGrinding, Grinding, HashKind, LOG_PACKING,
                LincheckGrinding, OpeningGrinding, PcsParams, ZerocheckGrinding, commit,
                commit_encode, commit_into_pipelined, commit_lane_major, commit_merkle,
                dense_lanes, finalize_commit, lane_grid_from_lane_major, lane_pipeline_enabled,
                replicate_lane_major_fill,
            },
            ligerito::LigeritoProfile,
            pack::pack_witness,
        },
        scratch::take_f128,
        test_rng::Rng,
    };

    /// The Ligerito configs derived from `PcsParams` must carry the params'
    /// Merkle hash, not the embedded security config's `hash` field. If they
    /// diverge, the L0 commitment and the recursive levels are built under
    /// different hashes and nothing verifies — silently, and only at the
    /// geometries that reach recursion.
    #[test]
    fn ligerito_configs_inherit_the_params_merkle_hash() {
        let mut params = default_params(22);
        params.log_batch_size = 6;

        assert_eq!(params.merkle_hash, HashKind::Blake3);
        assert_eq!(
            params.ligerito_prover_config().unwrap().merkle_hash,
            HashKind::Blake3
        );

        params.merkle_hash = HashKind::Sha256;
        assert_eq!(
            params.ligerito_prover_config().unwrap().merkle_hash,
            HashKind::Sha256,
            "prover config must follow PcsParams, not the embedded TOML"
        );
        assert_eq!(
            params.ligerito_verifier_config().unwrap().merkle_hash,
            HashKind::Sha256,
            "verifier config must follow PcsParams, not the embedded TOML"
        );
    }

    fn default_params(m: usize) -> PcsParams {
        PcsParams {
            m,
            log_inv_rate: 1,
            log_batch_size: 1,
            profile: Default::default(),
            num_lanes: None,
            merkle_hash: Default::default(),
            zk: false,
        }
    }

    #[test]
    fn fast_slim_and_secure_enable_every_non_ligerito_grinding_family() {
        for profile in [
            LigeritoProfile::Fast,
            LigeritoProfile::Slim,
            LigeritoProfile::Secure,
            LigeritoProfile::SecureZk,
        ] {
            let mut params = default_params(22);
            params.profile = profile;
            assert_eq!(
                params.zerocheck_grinding(),
                ZerocheckGrinding::per_challenge_128()
            );
            assert_eq!(
                params.lincheck_grinding(),
                LincheckGrinding::per_challenge_128()
            );
            assert_eq!(params.element_grinding(), Grinding::per_challenge_128());
            assert_eq!(
                params.opening_grinding(),
                OpeningGrinding::per_challenge_128()
            );
            assert_eq!(
                params.product_gkr_grinding(),
                BatchedGrinding::per_challenge_128()
            );
            assert_eq!(
                params.matrix_fold_grinding(),
                FoldGrinding::per_challenge_128()
            );
        }
    }

    #[test]
    fn hundred_bit_profiles_keep_non_ligerito_grinding_disabled() {
        for profile in [LigeritoProfile::Fast100, LigeritoProfile::Slim100] {
            let mut params = default_params(22);
            params.profile = profile;
            assert_eq!(params.zerocheck_grinding(), ZerocheckGrinding::disabled());
            assert_eq!(params.lincheck_grinding(), LincheckGrinding::disabled());
            assert_eq!(params.element_grinding(), Grinding::disabled());
            assert_eq!(params.opening_grinding(), OpeningGrinding::disabled());
            assert_eq!(params.product_gkr_grinding(), BatchedGrinding::disabled());
            assert_eq!(params.matrix_fold_grinding(), FoldGrinding::disabled());
        }
    }

    /// The replicate-fill + start-at-layer-`log_inv_rate` fast path must be
    /// byte-identical to the definitional encoding: zero-padded coefficients
    /// through the FULL forward NTT. Covers rate 1/2 and 1/4 and both
    /// interleaving widths.
    /// Leaf-fused commit == staged commit, bit for bit (root, tree,
    /// codeword) — m=22 exercises the scalar-fallback hook (one whole-buffer
    /// callback), m=25 the deep-pass per-sub-group hooks. The pool size
    /// sets the deep pass's sub-group size (256 rows at 128 threads for
    /// m=25), so every job shape the publisher can emit — the 1024-leaf cap
    /// and sub-group-sized jobs below it — is covered.
    #[test]
    fn pipelined_commit_matches_staged() {
        for threads in [2usize, 8, 32, 128] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                for m in [22usize, 25] {
                    let mut params = default_params(m);
                    params.merkle_hash = HashKind::Blake3;
                    params.log_batch_size = 5;
                    let mut rng = Rng::new(0xF05E ^ m as u64);
                    let bits = rng.bits(1 << m);
                    let z_packed = crate::pcs::pack::pack_witness(&bits, m);
                    let (c_a, d_a) = {
                        let cw = commit_encode(&z_packed, &params);
                        commit_merkle(cw, &params)
                    };
                    let buf = crate::scratch::take_f128(params.codeword_len_f128());
                    let (c_b, d_b) = commit_into_pipelined(&z_packed, &params, buf);
                    assert_eq!(c_a.cap, c_b.cap, "m={m} threads={threads}: cap mismatch");
                    assert_eq!(
                        d_a.merkle_tree, d_b.merkle_tree,
                        "m={m} threads={threads}: tree mismatch"
                    );
                    assert_eq!(
                        d_a.codeword, d_b.codeword,
                        "m={m} threads={threads}: codeword mismatch"
                    );
                }
            });
        }
    }

    /// The streaming integer-lane commit (`lane_pipeline_enabled`) builds the
    /// same codeword, tree and cap as the staged full transform, over pool
    /// sizes that change the deep pass's sub-group (hence leaf-job) shapes,
    /// with every lane live, with dead lanes, and with an all-zero message
    /// (no transform; the hook sees the whole buffer once). The leaf jobs
    /// take SME2 claims where the machine has the unit.
    #[test]
    fn lane_pipelined_commit_matches_staged() {
        // 2^17 positions x 33 lanes, just over the streaming threshold, with
        // all, some and no lanes live (the live-lane transform); then 34
        // lanes at rate 1/2, all live (the ranked radix-8 top on aarch64).
        for (m, log_inv_rate, t, contents) in [(28, 2, 33, &[33, 20, 0][..]), (29, 1, 34, &[34])] {
            lane_pipeline_case(m, log_inv_rate, t, contents);
        }
    }

    fn lane_pipeline_case(m: usize, log_inv_rate: usize, t: usize, contents: &[usize]) {
        let log_batch_size = 6;
        let params = PcsParams {
            m,
            log_inv_rate,
            log_batch_size,
            profile: Default::default(),
            num_lanes: Some(t),
            merkle_hash: HashKind::Blake3,
            zk: false,
        };
        let ranked = AdditiveNttF128::standard(params.k_code()).ranked_top_from_message_applies(
            params.k_code(),
            t,
            1 << log_inv_rate,
        );
        let ranked_target = cfg!(all(target_arch = "aarch64", target_feature = "aes"));
        assert_eq!(
            ranked,
            ranked_target && t.is_multiple_of(2),
            "ranked top (t={t})"
        );
        let d = 1usize << (m - LOG_PACKING - log_batch_size);
        let mut rng = Rng::new(0x1A4E_5EED);
        for &c in contents {
            let mut q = vec![F128::ZERO; 1usize << (m - LOG_PACKING)];
            let content = rng.f128_vec(c * d);
            q[..c * d].copy_from_slice(&content);
            let mut codeword = take_f128(params.codeword_len_f128());
            replicate_lane_major_fill(&mut codeword, &q, t, d);
            let (c_ref, pd_ref) = finalize_commit(codeword, t, &params);
            // The P-core count is the width that takes the E-core hashing
            // split (where SME2 and spare E-cores exist); 2 is narrower, 32
            // wider than any all-core pool.
            for threads in [2usize, crate::perf_core_count_cached(), 8, 32] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                pool.install(|| {
                    assert_eq!(
                        lane_pipeline_enabled(&params),
                        cfg!(target_os = "macos"),
                        "shape must stream on macOS"
                    );
                    let (c_pipe, pd_pipe) = commit_lane_major(&q, &params);
                    assert_eq!(c_pipe.cap, c_ref.cap, "cap (c={c}, threads={threads})");
                    assert!(
                        pd_pipe.codeword == pd_ref.codeword,
                        "codeword (c={c}, threads={threads})"
                    );
                    assert!(
                        pd_pipe.merkle_tree == pd_ref.merkle_tree,
                        "tree (c={c}, threads={threads})"
                    );
                });
            }
        }
    }

    #[test]
    fn commit_matches_full_ntt_oracle() {
        let mut rng = Rng::new(0xFEED);
        for (m, log_inv_rate, log_batch_size) in [(10, 1, 1), (12, 1, 2), (12, 2, 1), (14, 2, 3)] {
            let params = PcsParams {
                m,
                log_inv_rate,
                log_batch_size,
                profile: Default::default(),
                num_lanes: None,
                merkle_hash: Default::default(),
                zk: false,
            };
            let z = rng.bits(1 << m);
            let z_packed = pack_witness(&z, m);

            let (commitment, pd) = commit(&z_packed, &params);

            // Oracle: explicit [z, 0, …, 0] coefficients, full NTT from layer 0.
            let mut oracle = vec![F128::ZERO; params.codeword_len_f128()];
            oracle[..z_packed.len()].copy_from_slice(&z_packed);
            let ntt = AdditiveNttF128::standard(params.k_code());
            ntt.forward_transform_interleaved(&mut oracle, params.num_ntts());

            assert_eq!(
                pd.codeword, oracle,
                "codeword mismatch at m={m} r={log_inv_rate}"
            );
            let oracle_bytes: &[u8] =
                unsafe { from_raw_parts(oracle.as_ptr() as *const u8, oracle.len() * 16) };
            let oracle_tree = merkle_tree(oracle_bytes, params.n_leaves(), params.merkle_hash);
            let oracle_cap = cap_layer(
                &oracle_tree,
                params.n_leaves(),
                params.level_zero_cap_depth(),
            );
            assert_eq!(
                commitment.cap, oracle_cap,
                "cap mismatch at m={m} r={log_inv_rate}"
            );
        }
    }

    /// The low-bit [`commit`] function ignores `num_lanes` at full width:
    /// `Some(2^log_batch_size)` commits the same bytes — root, codeword and
    /// full Merkle tree — as `None`. (The OPENING does not: `Some` of any
    /// value means the lane-major grid, which [`commit_lane_major`] builds;
    /// see `PcsParams::num_lanes`.)
    #[test]
    fn commit_pow2_num_lanes_byte_identical() {
        let mut rng = Rng::new(0xA0C1);
        for (m, log_inv_rate, log_batch_size) in [(10, 1, 1), (12, 1, 2), (12, 2, 1), (14, 2, 3)] {
            let full = 1usize << log_batch_size;
            let base = PcsParams {
                m,
                log_inv_rate,
                log_batch_size,
                profile: Default::default(),
                num_lanes: None,
                merkle_hash: Default::default(),
                zk: false,
            };
            let explicit = PcsParams {
                num_lanes: Some(full),
                ..base.clone()
            };
            let z = rng.bits(1 << m);
            let z_packed = pack_witness(&z, m);
            let (c_none, pd_none) = commit(&z_packed, &base);
            let (c_full, pd_full) = commit(&z_packed, &explicit);
            assert_eq!(c_none.cap, c_full.cap, "cap diverged (m={m})");
            assert_eq!(pd_none.codeword, pd_full.codeword, "codeword diverged");
            assert_eq!(pd_none.merkle_tree, pd_full.merkle_tree, "tree diverged");
        }
    }

    /// THE DEAD-LANE NTT SKIP is invisible at the commit level: a lane-major
    /// commit whose top CONTENT lanes are zero (a pinned lane count above the
    /// content's — the envelope's `lanes*` covering a smaller member)
    /// produces the byte-identical (Commitment, ProverData) that the full
    /// transform does — codeword, Merkle tree and cap alike.
    #[test]
    fn commit_lane_major_dead_lane_skip_byte_identical() {
        let mut rng = Rng::new(0xDEAD_1A6E);
        for (m, log_inv_rate, log_batch_size) in [(12, 1, 3), (14, 2, 3), (15, 1, 4)] {
            let full = 1usize << log_batch_size;
            let log_dim = (m - LOG_PACKING) - log_batch_size;
            let d = 1usize << log_dim;
            // Committed lanes t (the pin), content lanes c ≤ t (the member).
            for (t, c) in [
                (full - 1, full / 2),
                (full - 1, full - 2),
                (full / 2 + 1, 1),
                (full - 1, 0),
            ] {
                let params = PcsParams {
                    m,
                    log_inv_rate,
                    log_batch_size,
                    profile: Default::default(),
                    num_lanes: Some(t),
                    merkle_hash: Default::default(),
                    zk: false,
                };
                // Lane-major full stack: the content lanes are exactly the
                // first c·d words; lanes c..t are the dead-but-committed
                // region, lanes t.. never commit.
                let mut q = vec![F128::ZERO; 1usize << (m - LOG_PACKING)];
                let content = rng.f128_vec(c * d);
                q[..c * d].copy_from_slice(&content);

                let (c_skip, pd_skip) = commit_lane_major(&q, &params);
                // The full-transform reference: the same fill, live = t.
                let mut codeword = take_f128(params.codeword_len_f128());
                replicate_lane_major_fill(&mut codeword, &q, t, d);
                let (c_ref, pd_ref) = finalize_commit(codeword, t, &params);
                assert_eq!(c_skip.cap, c_ref.cap, "cap (m={m}, t={t}, c={c})");
                assert_eq!(
                    pd_skip.codeword, pd_ref.codeword,
                    "codeword (m={m}, t={t}, c={c})"
                );
                assert_eq!(
                    pd_skip.merkle_tree, pd_ref.merkle_tree,
                    "tree (m={m}, t={t}, c={c})"
                );
            }
        }
    }

    /// Oracle 2 (integer-lane encode correctness) at the commit level: the
    /// `t`-lane commit of a dense message `q` (length `t·2^log_dim`) produces
    /// a codeword whose real lane `l` is byte-identical to lane `l` of the
    /// `2^log_batch_size`-lane commit of `q` zero-padded in the lane
    /// dimension. The committed codeword and Merkle tree are strictly smaller
    /// (t < 2^log_batch_size lanes), and the root is over `t·16`-byte leaves.
    #[test]
    fn commit_integer_lanes_encode_oracle() {
        let mut rng = Rng::new(0x1A6E_C0);
        // (m, log_inv_rate, log_batch_size) with several non-power-of-two t.
        for (m, log_inv_rate, log_batch_size) in [(12, 1, 3), (14, 2, 3), (15, 1, 4)] {
            let full = 1usize << log_batch_size;
            let log_dim = (m - LOG_PACKING) - log_batch_size;
            let dim = 1usize << log_dim;
            for t in [full / 2 + 1, full - 1, (full * 3) / 4] {
                let t_params = PcsParams {
                    m,
                    log_inv_rate,
                    log_batch_size,
                    profile: Default::default(),
                    num_lanes: Some(t),
                    merkle_hash: Default::default(),
                    zk: false,
                };
                let full_params = PcsParams {
                    num_lanes: None,
                    ..t_params.clone()
                };

                // Dense t-lane message q[pos*t + lane].
                let q = rng.f128_vec(t * dim);
                // Zero-pad the lane dimension to `full` lanes.
                let mut q_padded = vec![F128::ZERO; full * dim];
                for pos in 0..dim {
                    for lane in 0..t {
                        q_padded[pos * full + lane] = q[pos * t + lane];
                    }
                }

                let (_c_t, pd_t) = commit(&q, &t_params);
                let (_c_full, pd_full) = commit(&q_padded, &full_params);

                assert_eq!(pd_t.codeword.len(), t_params.codeword_len_f128());
                assert!(
                    pd_t.codeword.len() < pd_full.codeword.len(),
                    "integer-lane codeword must be smaller"
                );
                assert!(
                    pd_t.merkle_tree.len() < pd_full.merkle_tree.len()
                        || t_params.n_leaves() == full_params.n_leaves(),
                    "n_leaves unchanged, so tree node count matches"
                );
                assert_eq!(t_params.n_leaves(), full_params.n_leaves());

                let n_positions = t_params.n_positions();
                for pos in 0..n_positions {
                    for lane in 0..t {
                        assert_eq!(
                            pd_t.codeword[pos * t + lane],
                            pd_full.codeword[pos * full + lane],
                            "lane {lane} pos {pos} diverged (m={m}, t={t})"
                        );
                    }
                }

                // Root is the Merkle tree over t-wide leaves of pd_t.codeword.
                let bytes: &[u8] = unsafe {
                    from_raw_parts(
                        pd_t.codeword.as_ptr() as *const u8,
                        pd_t.codeword.len() * 16,
                    )
                };
                let tree = merkle_tree(bytes, t_params.n_leaves(), t_params.merkle_hash);
                let cap = cap_layer(&tree, t_params.n_leaves(), t_params.level_zero_cap_depth());
                assert_eq!(cap, _c_t.cap, "cap must be over t-wide leaves");
            }
        }
    }

    /// High-bit lanes (Oracle 3): the lane-grid commit of a lane-major dense
    /// stack `q` — whose real data is the contiguous prefix `q[..dense]`, so
    /// lanes `≥ t` are wholly zero — is byte-identical to the plain `t`-lane
    /// commit of the compacted message. I.e. `commit_lane_major` really is
    /// "encode the `t` real lanes and nothing else", and the transpose
    /// `lane_grid_from_lane_major` is its inverse-consistent partner.
    ///
    /// Also pins the two structural facts the whole scheme rests on: the
    /// transpose is a pure index-bit rotation (`g[p·L + l] = q[l·D + p]`), and
    /// a CONTIGUOUS zero tail of `q` becomes WHOLE zero lanes of `g` — which
    /// is exactly what today's LSB-lane labelling fails to give.
    #[test]
    fn lane_grid_commit_matches_compacted_message() {
        for (m, log_inv_rate, log_batch_size) in [(12, 1, 3), (14, 2, 3), (15, 1, 4)] {
            let lanes = 1usize << log_batch_size;
            let log_dim = (m - LOG_PACKING) - log_batch_size;
            let d = 1usize << log_dim;
            // A dense stack that leaves the top few lanes empty.
            for spare in [1usize, 2, lanes / 2] {
                let t = lanes - spare;
                let dense = (t - 1) * d + d / 3; // real prefix, mid-lane end
                let mut q = vec![F128::ZERO; lanes * d];
                for (i, w) in q[..dense].iter_mut().enumerate() {
                    *w = F128 {
                        lo: i as u64 + 1,
                        hi: 0xA5,
                    };
                }
                assert_eq!(dense_lanes(dense, log_batch_size, log_dim), t);

                let grid = lane_grid_from_lane_major(&q, log_batch_size);
                // The rotation, and the whole-zero-lane property.
                for lane in 0..lanes {
                    for p in 0..d {
                        assert_eq!(grid[p * lanes + lane], q[lane * d + p]);
                    }
                }
                for chunk in grid.chunks(lanes) {
                    assert!(
                        chunk[t..].iter().all(|w| w.is_zero()),
                        "lanes >= t must be wholly zero"
                    );
                }

                let params = PcsParams {
                    m,
                    log_inv_rate,
                    log_batch_size,
                    profile: Default::default(),
                    num_lanes: Some(t),
                    merkle_hash: Default::default(),
                    zk: false,
                };
                // Reference: the plain t-lane commit of the compacted message.
                let mut extract = vec![F128::ZERO; t * d];
                for p in 0..d {
                    extract[p * t..(p + 1) * t].copy_from_slice(&grid[p * lanes..p * lanes + t]);
                }
                let (c_ref, pd_ref) = commit(&extract, &params);
                let (c_grid, pd_grid) = commit_lane_major(&q, &params);
                assert_eq!(c_ref.cap, c_grid.cap, "cap diverged (m={m}, t={t})");
                assert_eq!(pd_ref.codeword, pd_grid.codeword, "codeword diverged");
                assert_eq!(pd_ref.merkle_tree, pd_grid.merkle_tree, "tree diverged");
            }
        }
    }

    #[test]
    fn commit_runs_and_produces_root() {
        let mut rng = Rng::new(42);
        for m in [8usize, 10, 12] {
            let z = rng.bits(1 << m);
            let z_packed = pack_witness(&z, m);
            let params = default_params(m);
            let (commitment, prover_data) = commit(&z_packed, &params);
            assert_eq!(prover_data.codeword.len(), params.codeword_len_f128());
            assert_eq!(
                cap_layer(
                    &prover_data.merkle_tree,
                    params.n_leaves(),
                    params.level_zero_cap_depth(),
                ),
                commitment.cap
            );
            assert_eq!(z_packed.len(), 1 << params.log_msg_len());
        }
    }

    #[test]
    fn commit_is_deterministic() {
        let mut rng = Rng::new(7);
        let m = 10;
        let z = rng.bits(1 << m);
        let z_packed = pack_witness(&z, m);
        let params = default_params(m);
        let (c1, _) = commit(&z_packed, &params);
        let (c2, _) = commit(&z_packed, &params);
        assert_eq!(c1.cap, c2.cap);
    }

    #[test]
    fn commit_root_sensitive_to_witness() {
        let mut rng = Rng::new(99);
        let m = 10;
        let mut z = rng.bits(1 << m);
        let params = default_params(m);
        let (c1, _) = commit(&pack_witness(&z, m), &params);
        z[7] ^= true;
        let (c2, _) = commit(&pack_witness(&z, m), &params);
        assert_ne!(c1.cap, c2.cap);
    }

    #[test]
    fn rs_encoding_is_linear() {
        let mut rng = Rng::new(123);
        let m = 9;
        let params = default_params(m);
        let z1 = rng.bits(1 << m);
        let z2 = rng.bits(1 << m);
        let z_xor: Vec<bool> = z1.iter().zip(&z2).map(|(a, b)| a ^ b).collect();
        let pack = |z: &[bool]| pack_witness(z, m);
        let (_, pd1) = commit(&pack(&z1), &params);
        let (_, pd2) = commit(&pack(&z2), &params);
        let (_, pd_x) = commit(&pack(&z_xor), &params);
        for (i, (&c1, &c2)) in pd1.codeword.iter().zip(pd2.codeword.iter()).enumerate() {
            assert_eq!(c1 + c2, pd_x.codeword[i], "linearity fails at i={i}");
        }
    }

    #[test]
    fn codeword_doubles_message_length() {
        let mut rng = Rng::new(2);
        let m = 10;
        let params = default_params(m);
        let z = rng.bits(1 << m);
        let z_packed = pack_witness(&z, m);
        let (_, pd) = commit(&z_packed, &params);
        assert_eq!(pd.codeword.len(), 2 * z_packed.len());
    }
}

#[cfg(test)]
mod zk_tests;
