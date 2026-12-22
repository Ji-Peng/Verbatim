//! Provenance verification glue linking a `verbatim-jpeg` edit proof to a C2PA `PublicClaim`.

use std::fmt;

use der::{DateTime, Decode, Encode};
use verbatim_jpeg::layout::APP11;
use verbatim_jpeg::{Edit, EditProof, ProofMode, PublicHeader, ResizeFilter, StatementFile};
use x509_cert::Certificate;

use crate::claim::{
    HardBindingKind, ParsedBoxHash, PublicClaim, is_decoding_box_name,
    is_digital_capture_source_type, marker_box_name, strict_action_rejection_reason,
};
use crate::error::C2paError;
use crate::verify::{
    AssertionHashStatus, ChainStatus, ClaimVerification, ClaimVerifyOptions, SignatureStatus,
    TimeStatus, TrustAnchorStatus, verify_public_claim_with_options,
};
use crate::x509::{
    CertSigOutcome, check_cert_validity_at, count_subordinate_icas, load_trust_anchors_pem,
    verify_cert_issued_by_with_depth,
};

/// Error returned when end-to-end provenance verification fails.
#[derive(Debug)]
pub enum ProvenanceError {
    /// Statement JSON could not be decoded or had an invalid digest.
    InvalidStatement(String),
    /// Statement's `mode` disagrees with the verifier policy's required proof profile.
    ModeMismatch {
        required: ProofMode,
        statement_mode: ProofMode,
    },
    /// Statement's resize filter disagrees with the verifier policy's required resize filter
    /// (or the statement is not a resize edit while a resize filter policy is configured).
    FilterMismatch {
        required: ResizeFilter,
        statement_filter: Option<ResizeFilter>,
        edit_description: String,
    },
    /// Proof bytes could not be decoded for the verifier policy's required mode.
    InvalidProof(String),
    /// `verbatim-jpeg` edit-proof verification failed (header, edit, published JPEG, or proof).
    EditProofRejected(String),
    /// `.c2pa-claim` decoding or structural parsing error.
    C2pa(C2paError),
    /// C2PA manifest cryptographic checks failed (detailed report included).
    ClaimRejected {
        reason: String,
        verification: Box<ClaimVerification>,
    },
    /// Statement digest does not match the manifest's hard-binding asset hash.
    DigestMismatch {
        statement_digest: [u8; 32],
        manifest_alg: String,
        manifest_hash: Vec<u8>,
    },
    /// Statement exclusion ranges do not match the manifest's hard-binding exclusions.
    ExclusionsMismatch {
        statement_exclusions: Vec<(usize, usize)>,
        manifest_exclusions: Vec<(usize, usize)>,
    },
    /// Statement covered byte range does not match the manifest's bound byte range.
    CoveredRangeMismatch {
        statement_covered_len: usize,
        manifest_covered_len: usize,
    },
    /// Statement per-box byte intervals do not match the manifest's `c2pa.hash.boxes` tiling.
    BoxesMismatch {
        statement_boxes: Vec<(usize, usize)>,
        manifest_boxes: Vec<(usize, usize)>,
    },
}

impl fmt::Display for ProvenanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidStatement(e) => write!(f, "invalid statement: {e}"),
            Self::ModeMismatch {
                required,
                statement_mode,
            } => write!(
                f,
                "proof mode mismatch: verifier policy requires {} ({required:?}) but statement declares {} ({statement_mode:?})",
                required.name(),
                statement_mode.name()
            ),
            Self::FilterMismatch {
                required,
                statement_filter: Some(got),
                ..
            } => write!(
                f,
                "resize filter mismatch: verifier policy requires {} but statement declares {}",
                required.as_str(),
                got.as_str()
            ),
            Self::FilterMismatch {
                required,
                statement_filter: None,
                edit_description,
            } => write!(
                f,
                "resize filter mismatch: verifier policy requires resize filter {} but statement edit is {edit_description}",
                required.as_str()
            ),
            Self::InvalidProof(e) => write!(f, "invalid proof: {e}"),
            Self::EditProofRejected(e) => write!(f, "edit proof rejected: {e}"),
            Self::C2pa(e) => write!(f, "C2PA error: {e}"),
            Self::ClaimRejected { reason, .. } => write!(f, "C2PA claim rejected: {reason}"),
            Self::DigestMismatch {
                statement_digest,
                manifest_alg,
                manifest_hash,
            } => write!(
                f,
                "digest mismatch: statement has sha256={} but manifest has {manifest_alg}={}",
                hex(statement_digest),
                hex(manifest_hash)
            ),
            Self::ExclusionsMismatch {
                statement_exclusions,
                manifest_exclusions,
            } => write!(
                f,
                "exclusion ranges mismatch: statement has {statement_exclusions:?} but manifest has {manifest_exclusions:?}"
            ),
            Self::CoveredRangeMismatch {
                statement_covered_len,
                manifest_covered_len,
            } => write!(
                f,
                "covered range mismatch: statement covers 0..{statement_covered_len} but manifest covers 0..{manifest_covered_len}"
            ),
            Self::BoxesMismatch {
                statement_boxes,
                manifest_boxes,
            } => write!(
                f,
                "box layout mismatch: statement has boxes {statement_boxes:?} but manifest resolves to {manifest_boxes:?}"
            ),
        }
    }
}

impl std::error::Error for ProvenanceError {}

/// Policy options controlling end-to-end provenance verification.
///
/// By default ([`Self::default`], [`Self::strict`], and [`Self::allow_untrusted`]), the verifier
/// requires `required_mode == ProofMode::ZeroKnowledge` (the 128-bit zero-knowledge `SecureZk`
/// profile) from its own policy and rejects any `Clear` proof downgrade in `statement_json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyOptions {
    /// Required proof profile enforced by the verifier's own policy (default:
    /// [`ProofMode::ZeroKnowledge`]). Never inferred from untrusted statement JSON.
    pub required_mode: ProofMode,
    /// Optional required resize filter enforced by the verifier's own policy (`None` by default,
    /// permitting any edit; `Some(f)` requires the statement to be a resize edit with filter `f`,
    /// rejecting non-resize edits and resize edits with any other filter).
    pub required_filter: Option<ResizeFilter>,
    /// When `false` (the default), verification rejects unless the certificate chain anchors to
    /// a caller-supplied trust anchor. When `true`, an unanchored chain is accepted as
    /// [`ProvenanceOutcome::CryptographicallyValidUntrusted`] if no trust anchors were supplied;
    /// if trust anchors are supplied and fail to match, verification still rejects.
    pub allow_untrusted: bool,
    /// Trusted RFC 3161 Time Stamping Authority (TSA) root/anchor certificates used to verify
    /// optional `sigTst`/`sigTst2` tokens. When empty, certificate validity is checked at
    /// `verification_time` (or current UTC wall-clock time).
    pub tsa_trust_anchors: Vec<Certificate>,
    /// Explicit verification time (UTC) used when no cryptographically verified RFC 3161
    /// timestamp exists; `None` uses the current system UTC clock.
    pub verification_time: Option<DateTime>,
    /// When `false` (the default in [`Self::strict`] and [`Self::allow_untrusted`]), C2PA
    /// claim-signing leaf certificates must include `ExtendedKeyUsage` asserting `documentSigning`
    /// or `emailProtection` per C2PA §14.4.1.
    pub allow_missing_leaf_eku: bool,
    /// When `true` (the default in [`Self::strict`]), reject claims whose `c2pa.actions` /
    /// `digitalSourceType` disclose a non-capture origin (e.g. AI or software creation) or
    /// post-capture software editing actions.
    pub require_capture_origin: bool,
    /// Optional allow-list of permitted camera signer certificates (pinned leaf certificates
    /// and/or camera-issuing intermediate or root CA certificates). When non-empty, verification
    /// rejects unless the validated active certificate path matches or chains to at least one
    /// allow-listed certificate.
    pub camera_signer_allowlist: Vec<Certificate>,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self::strict()
    }
}

impl VerifyOptions {
    /// Strict default policy requiring [`ProofMode::ZeroKnowledge`], mandatory C2PA leaf EKU,
    /// digital-capture origin policy on `c2pa.actions` / `digitalSourceType`, and anchoring to
    /// caller-supplied trust anchors.
    pub const fn strict() -> Self {
        Self {
            required_mode: ProofMode::ZeroKnowledge,
            required_filter: None,
            allow_untrusted: false,
            tsa_trust_anchors: Vec::new(),
            verification_time: None,
            allow_missing_leaf_eku: false,
            require_capture_origin: true,
            camera_signer_allowlist: Vec::new(),
        }
    }

    /// Explicit opt-out policy permitting unanchored claims when no trust anchors are supplied,
    /// while still requiring [`ProofMode::ZeroKnowledge`] and mandatory C2PA leaf EKU.
    pub const fn allow_untrusted() -> Self {
        Self {
            required_mode: ProofMode::ZeroKnowledge,
            required_filter: None,
            allow_untrusted: true,
            tsa_trust_anchors: Vec::new(),
            verification_time: None,
            allow_missing_leaf_eku: false,
            require_capture_origin: false,
            camera_signer_allowlist: Vec::new(),
        }
    }

    /// Override the verifier policy's required proof profile (for explicit testing/benchmarking).
    pub fn with_required_mode(mut self, mode: ProofMode) -> Self {
        self.required_mode = mode;
        self
    }

    /// Require the proven edit to be a resize using `filter`, rejecting non-resize edits and
    /// resize edits using any other filter.
    pub fn with_required_filter(mut self, filter: ResizeFilter) -> Self {
        self.required_filter = Some(filter);
        self
    }

    /// Configure trusted RFC 3161 TSA anchor certificates for timestamp token verification.
    pub fn with_tsa_trust_anchors(mut self, anchors: Vec<Certificate>) -> Self {
        self.tsa_trust_anchors = anchors;
        self
    }

    /// Pin an explicit UTC verification time when no verified RFC 3161 timestamp exists.
    pub fn with_verification_time(mut self, time: DateTime) -> Self {
        self.verification_time = Some(time);
        self
    }

    /// Permit legacy/test claim-signing leaf certificates that omit `ExtendedKeyUsage`
    /// (`false` in [`Self::strict`] and [`Self::allow_untrusted`]).
    pub fn with_allow_missing_leaf_eku(mut self, allow: bool) -> Self {
        self.allow_missing_leaf_eku = allow;
        self
    }

    /// Require (`true`, the default in [`Self::strict`]) or waive (`false`) digital-capture
    /// origin enforcement on `c2pa.actions` and `digitalSourceType`.
    pub fn with_require_capture_origin(mut self, require: bool) -> Self {
        self.require_capture_origin = require;
        self
    }

    /// Restrict accepted signers to claims whose validated certification path matches or is
    /// issued by at least one certificate in `allowlist` (pinned camera leaves or camera CAs).
    pub fn with_camera_signer_allowlist(mut self, allowlist: Vec<Certificate>) -> Self {
        self.camera_signer_allowlist = allowlist;
        self
    }
}

/// Verification report for a provenance check whose cryptographic and hard-binding checks passed.
#[derive(Clone, Debug)]
pub struct ProvenanceReport {
    pub mode: ProofMode,
    /// Structured edit verified by the proof.
    pub edit: Edit,
    /// Resize filter verified by the proof (`Some(filter)` for resize edits, `None` otherwise).
    pub resize_filter: Option<ResizeFilter>,
    pub edit_description: String,
    /// Single-chain SHA-256 digest (or `box_digests[0]` when bound via `c2pa.hash.boxes`).
    pub digest: [u8; 32],
    /// Per-box SHA-256 digests when bound via `c2pa.hash.boxes` (`empty` for single-chain bindings).
    pub box_digests: Vec<[u8; 32]>,
    /// Non-excluded primary-JPEG box byte intervals `(start, length)` when bound via `c2pa.hash.boxes`.
    pub boxes: Vec<(usize, usize)>,
    pub published_blocks: usize,
    pub exclusions: Vec<(usize, usize)>,
    pub claim: ClaimVerification,
}

/// Outcome of an accepted end-to-end provenance verification.
///
/// Explicitly separates claims whose certificate chain anchored to a caller-supplied trust
/// anchor ([`Self::Trusted`]) from claims that are cryptographically valid but have no
/// established trust anchor ([`Self::CryptographicallyValidUntrusted`]).
#[derive(Clone, Debug)]
pub enum ProvenanceOutcome {
    /// Cryptographically valid, hard-binding matched, and chain anchored to a supplied trust anchor.
    Trusted(ProvenanceReport),
    /// Cryptographically valid and hard-binding matched, but trust was not established because
    /// no trust anchors were supplied (accepted only under [`VerifyOptions::allow_untrusted`]).
    CryptographicallyValidUntrusted(ProvenanceReport),
}

impl ProvenanceOutcome {
    /// Borrow the underlying verification report.
    pub fn report(&self) -> &ProvenanceReport {
        match self {
            Self::Trusted(r) | Self::CryptographicallyValidUntrusted(r) => r,
        }
    }

    /// Consume the outcome and return the underlying verification report.
    pub fn into_report(self) -> ProvenanceReport {
        match self {
            Self::Trusted(r) | Self::CryptographicallyValidUntrusted(r) => r,
        }
    }

    /// `true` iff the certificate chain anchored to a caller-supplied trust anchor.
    pub fn is_trusted(&self) -> bool {
        matches!(self, Self::Trusted(_))
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Verify both the `verbatim-jpeg` edit proof (without the original file) and its link to
/// a C2PA `PublicClaim` under the strict default trust policy (requiring trust anchors):
/// 1. Run `StatementFile::statement().verify_published(...)` (the same check `verify-edit` runs).
/// 2. Verify the C2PA `PublicClaim` (assertion hash, COSE signature, certificate chain,
///    trust anchor, optional timestamp validity). Rejects if `trust_anchors_pem` is `None`.
/// 3. Check that the statement's public SHA-256 digest and exclusion ranges equal the
///    manifest's hard-binding asset hash and exclusions.
///
/// To accept cryptographically valid claims without trust anchors, call
/// [`verify_provenance_with_options`] with [`VerifyOptions::allow_untrusted()`].
pub fn verify_provenance(
    proof_bytes: &[u8],
    statement_json: &str,
    edited_jpeg: &[u8],
    claim_cbor: &[u8],
    trust_anchors_pem: Option<&[u8]>,
) -> Result<ProvenanceOutcome, ProvenanceError> {
    verify_provenance_with_options(
        proof_bytes,
        statement_json,
        edited_jpeg,
        claim_cbor,
        trust_anchors_pem,
        VerifyOptions::strict(),
    )
}

fn check_filter_policy(
    edit: &Edit,
    required_filter: Option<ResizeFilter>,
) -> Result<(), ProvenanceError> {
    if let Some(required) = required_filter {
        // A reduced-size IDCT policy covers every factor (half-scale for 2, scaled for 4 and 8).
        let statement_filter = edit.resize.map(|_| edit.resize_filter);
        if edit.resize.is_none() || statement_filter != edit.resize.map(|f| required.for_factor(f)) {
            return Err(ProvenanceError::FilterMismatch {
                required,
                statement_filter,
                edit_description: edit.describe(),
            });
        }
    }
    Ok(())
}

/// Verify end-to-end provenance with explicit [`VerifyOptions`].
pub fn verify_provenance_with_options(
    proof_bytes: &[u8],
    statement_json: &str,
    edited_jpeg: &[u8],
    claim_cbor: &[u8],
    trust_anchors_pem: Option<&[u8]>,
    options: VerifyOptions,
) -> Result<ProvenanceOutcome, ProvenanceError> {
    let sf = StatementFile::from_json(statement_json).map_err(ProvenanceError::InvalidStatement)?;
    if sf.mode != options.required_mode {
        return Err(ProvenanceError::ModeMismatch {
            required: options.required_mode,
            statement_mode: sf.mode,
        });
    }
    check_filter_policy(&sf.edit, options.required_filter)?;
    // Decode proof bytes strictly under `options.required_mode` (never `sf.mode`).
    let proof = EditProof::from_bytes(options.required_mode, proof_bytes)
        .map_err(ProvenanceError::InvalidProof)?;
    let claim = PublicClaim::from_cbor(claim_cbor).map_err(ProvenanceError::C2pa)?;
    let anchors = match trust_anchors_pem {
        Some(pem) => {
            let loaded = load_trust_anchors_pem(pem).map_err(ProvenanceError::C2pa)?;
            if loaded.is_empty() {
                return Err(ProvenanceError::C2pa(C2paError::InvalidTrustAnchor(
                    "trust anchors PEM contains no certificates".into(),
                )));
            }
            loaded
        }
        None => Vec::new(),
    };
    verify_provenance_parsed_with_options(&sf, &proof, edited_jpeg, &claim, &anchors, options)
}

/// Verify end-to-end provenance from already-parsed inputs under the strict default trust policy
/// (requiring [`ProofMode::ZeroKnowledge`] and rejecting when `trust_anchors` is empty).
pub fn verify_provenance_parsed(
    statement: &StatementFile,
    proof: &EditProof,
    edited_jpeg: &[u8],
    public_claim: &PublicClaim,
    trust_anchors: &[Certificate],
) -> Result<ProvenanceOutcome, ProvenanceError> {
    verify_provenance_parsed_with_options(
        statement,
        proof,
        edited_jpeg,
        public_claim,
        trust_anchors,
        VerifyOptions::strict(),
    )
}

/// Derive the expected primary-JPEG `(boxes, box_digests, exclusions, prim_box_count)` from a
/// verified [`PublicHeader`] and a signed [`ParsedBoxHash`].
///
/// Each non-excluded primary box `(s_b, L_b)` records its full segment-aligned interval in
/// `manifest_boxes`, while `manifest_exclusions` collects both excluded `"C2PA"` manifest segments
/// and per-box interior `APPn`/`COM` payload slices `[s, s + l) \subseteq [off(g) + 4, end(g)]` so
/// each box digest binds `SHA-256(F[s_b .. s_b + L_b] \ manifest_exclusions)`.
fn expected_boxes_from_header(
    header: &PublicHeader,
    parsed_boxes: &ParsedBoxHash,
) -> Result<(Vec<(usize, usize)>, Vec<[u8; 32]>, Vec<(usize, usize)>, usize), ProvenanceError> {
    let cov = header.coverage();
    let mut units: Vec<(String, usize, usize)> = Vec::with_capacity(header.segments.len() + 2);
    units.push(("SOI".into(), 0, 2));
    let mut i = 0usize;
    while i < header.segments.len() {
        let seg = &header.segments[i];
        if seg.marker == APP11 && cov.to_hashed(seg.offset).is_none() {
            let start = seg.offset;
            let mut end = seg.end();
            i += 1;
            while i < header.segments.len()
                && header.segments[i].marker == APP11
                && cov.to_hashed(header.segments[i].offset).is_none()
            {
                end = header.segments[i].end();
                i += 1;
            }
            units.push(("C2PA".into(), start, end));
        } else if i + 1 == header.segments.len() {
            units.push(("SOS".into(), seg.offset, header.eoi));
            i += 1;
        } else {
            let name = marker_box_name(seg.marker).ok_or_else(|| {
                ProvenanceError::EditProofRejected(format!(
                    "unsupported segment marker 0xFF{:02X} in statement header",
                    seg.marker
                ))
            })?;
            units.push((name, seg.offset, seg.end()));
            i += 1;
        }
    }
    units.push(("EOI".into(), header.eoi, header.eoi + 2));

    let mut manifest_boxes = Vec::new();
    let mut manifest_digests = Vec::new();
    let mut manifest_exclusions = Vec::new();
    let mut box_idx = 0usize;
    let mut unit_idx = 0usize;

    while unit_idx < units.len() {
        let entry = parsed_boxes.boxes.get(box_idx).ok_or_else(|| {
            ProvenanceError::C2pa(C2paError::InvalidAssertion(format!(
                "c2pa.hash.boxes ends before covering statement segment {:?}",
                units[unit_idx].0
            )))
        })?;
        let m = entry.names.len();
        if unit_idx + m > units.len() {
            return Err(ProvenanceError::C2pa(C2paError::InvalidAssertion(format!(
                "c2pa.hash.boxes boxes[{box_idx}] ({:?}) extends beyond statement EOI",
                entry.names
            ))));
        }
        for t in 0..m {
            if units[unit_idx + t].0 != entry.names[t] {
                return Err(ProvenanceError::BoxesMismatch {
                    statement_boxes: header.boxes.clone(),
                    manifest_boxes,
                });
            }
        }
        let b_start = units[unit_idx].1;
        let b_end = units[unit_idx + m - 1].2;
        let b_len = b_end - b_start;
        if entry.excluded {
            manifest_exclusions.push((b_start, b_len));
        } else {
            for ex in &entry.exclusions {
                let (base, target_u) = match ex.box_index {
                    Some(bi) => {
                        let u = &units[unit_idx + bi];
                        (u.1, Some(u))
                    }
                    None => (b_start, None),
                };
                let abs_s = base.checked_add(ex.start).ok_or_else(|| {
                    ProvenanceError::C2pa(C2paError::InvalidAssertion(
                        "box exclusion offset overflows".into(),
                    ))
                })?;
                let abs_e = abs_s.checked_add(ex.length).ok_or_else(|| {
                    ProvenanceError::C2pa(C2paError::InvalidAssertion(
                        "box exclusion end overflows".into(),
                    ))
                })?;
                if abs_e > b_end {
                    return Err(ProvenanceError::C2pa(C2paError::InvalidAssertion(
                        "box exclusion exceeds box end".into(),
                    )));
                }
                let target_u = match target_u {
                    Some(u) => u,
                    None => units[unit_idx..unit_idx + m]
                        .iter()
                        .find(|&&(_, us, ue)| us <= abs_s && abs_s < ue)
                        .ok_or_else(|| {
                            ProvenanceError::C2pa(C2paError::InvalidAssertion(
                                "box exclusion outside box units".into(),
                            ))
                        })?,
                };
                if is_decoding_box_name(&target_u.0)
                    || target_u.0 == "C2PA"
                    || abs_s < target_u.1 + 4
                    || abs_e > target_u.2
                {
                    return Err(ProvenanceError::C2pa(C2paError::InvalidAssertion(
                        "box exclusion overlaps marker header or decoding segment".into(),
                    )));
                }
                manifest_exclusions.push((abs_s, ex.length));
            }
            let d: [u8; 32] = entry.hash.as_slice().try_into().map_err(|_| {
                ProvenanceError::C2pa(C2paError::InvalidAssertion(
                    "expected 32-byte sha256 box digest".into(),
                ))
            })?;
            manifest_boxes.push((b_start, b_len));
            manifest_digests.push(d);
        }
        unit_idx += m;
        box_idx += 1;
    }
    manifest_exclusions.sort_unstable();
    for w in manifest_exclusions.windows(2) {
        if w[0].0 + w[0].1 > w[1].0 {
            return Err(ProvenanceError::C2pa(C2paError::InvalidAssertion(
                "overlapping exclusions inside c2pa.hash.boxes".into(),
            )));
        }
    }
    Ok((manifest_boxes, manifest_digests, manifest_exclusions, box_idx))
}

/// Verify end-to-end provenance from already-parsed inputs with explicit [`VerifyOptions`].
pub fn verify_provenance_parsed_with_options(
    statement: &StatementFile,
    proof: &EditProof,
    edited_jpeg: &[u8],
    public_claim: &PublicClaim,
    trust_anchors: &[Certificate],
    options: VerifyOptions,
) -> Result<ProvenanceOutcome, ProvenanceError> {
    if statement.mode != options.required_mode {
        return Err(ProvenanceError::ModeMismatch {
            required: options.required_mode,
            statement_mode: statement.mode,
        });
    }
    check_filter_policy(&statement.edit, options.required_filter)?;
    match (options.required_mode, proof) {
        (ProofMode::ZeroKnowledge, EditProof::Zk(_))
        | (ProofMode::Clear(_), EditProof::Clear(_)) => {}
        _ => {
            return Err(ProvenanceError::InvalidProof(format!(
                "proof bundle variant does not match required verifier mode {}",
                options.required_mode.name()
            )));
        }
    }

    let stmt = statement.statement();
    let (stmt_primary_digest, stmt_box_digests) = if statement.header.boxes.is_empty() {
        let digest = statement
            .digest_bytes()
            .map_err(ProvenanceError::InvalidStatement)?;
        (digest, Vec::new())
    } else {
        let bds = statement
            .box_digest_bytes()
            .map_err(ProvenanceError::InvalidStatement)?;
        (bds[0], bds)
    };

    // Step 1: verify the C2PA public claim (assertion hashes, COSE signature, chain constraints,
    // trust anchor, signer/origin policy, and mandatory validity check) before paying R1CS setup.
    let claim_opts = ClaimVerifyOptions {
        tsa_trust_anchors: options.tsa_trust_anchors.clone(),
        verification_time: options.verification_time,
        allow_missing_leaf_eku: options.allow_missing_leaf_eku,
    };
    let cv = verify_public_claim_with_options(public_claim, trust_anchors, &claim_opts)
        .map_err(ProvenanceError::C2pa)?;
    if let Some(reason) = rejection_reason(&cv, &options) {
        return Err(ProvenanceError::ClaimRejected {
            reason,
            verification: Box::new(cv),
        });
    }

    // Step 2: run the fast clear-text header check and bind the statement's digest(s), boxes,
    // covered range, and exclusions to the verified C2PA manifest before compiling any gates.
    let _ = statement
        .header
        .check()
        .map_err(ProvenanceError::EditProofRejected)?;
    if cv.binding.kind == HardBindingKind::Boxes {
        let parsed_boxes = cv
            .binding
            .boxes
            .as_ref()
            .expect("Boxes binding carries ParsedBoxHash");
        let (manifest_boxes, manifest_digests, manifest_exclusions, prim_box_count) =
            expected_boxes_from_header(&statement.header, parsed_boxes)?;
        if statement.header.boxes != manifest_boxes {
            return Err(ProvenanceError::BoxesMismatch {
                statement_boxes: statement.header.boxes.clone(),
                manifest_boxes,
            });
        }
        if statement.header.exclusions != manifest_exclusions {
            return Err(ProvenanceError::ExclusionsMismatch {
                statement_exclusions: statement.header.exclusions.clone(),
                manifest_exclusions,
            });
        }
        if stmt_box_digests.len() != manifest_digests.len() {
            return Err(ProvenanceError::BoxesMismatch {
                statement_boxes: statement.header.boxes.clone(),
                manifest_boxes,
            });
        }
        for (sd, md) in stmt_box_digests.iter().zip(manifest_digests.iter()) {
            if sd != md {
                return Err(ProvenanceError::DigestMismatch {
                    statement_digest: *sd,
                    manifest_alg: "sha256".into(),
                    manifest_hash: md.to_vec(),
                });
            }
        }
        let eoi_end = statement.header.eoi + 2;
        if parsed_boxes.boxes.len() == prim_box_count && statement.header.file_len != eoi_end {
            return Err(ProvenanceError::CoveredRangeMismatch {
                statement_covered_len: statement.header.file_len,
                manifest_covered_len: eoi_end,
            });
        }
    } else {
        if !statement.header.boxes.is_empty() {
            return Err(ProvenanceError::BoxesMismatch {
                statement_boxes: statement.header.boxes.clone(),
                manifest_boxes: Vec::new(),
            });
        }
        let alg_ok = matches!(
            cv.binding.alg.to_ascii_lowercase().as_str(),
            "sha256" | "sha-256"
        );
        if !alg_ok || cv.binding.hash.as_slice() != stmt_primary_digest.as_slice() {
            return Err(ProvenanceError::DigestMismatch {
                statement_digest: stmt_primary_digest,
                manifest_alg: cv.binding.alg,
                manifest_hash: cv.binding.hash,
            });
        }
        if cv.binding.exclusions != statement.header.exclusions {
            return Err(ProvenanceError::ExclusionsMismatch {
                statement_exclusions: statement.header.exclusions.clone(),
                manifest_exclusions: cv.binding.exclusions,
            });
        }
        match cv.binding.covered_len {
            Some(primary_end) => {
                if statement.header.covered_end() != primary_end {
                    return Err(ProvenanceError::CoveredRangeMismatch {
                        statement_covered_len: statement.header.covered_end(),
                        manifest_covered_len: primary_end,
                    });
                }
                if statement.header.eoi.checked_add(2) != Some(primary_end) {
                    return Err(ProvenanceError::EditProofRejected(format!(
                        "multi-asset primary part length {primary_end} does not end at statement EOI {}",
                        statement.header.eoi.saturating_add(2)
                    )));
                }
            }
            None => {
                if let Some(cov) = statement.header.covered_len {
                    return Err(ProvenanceError::CoveredRangeMismatch {
                        statement_covered_len: cov,
                        manifest_covered_len: statement.header.file_len,
                    });
                }
            }
        }
    }

    // Step 3: verify the edit proof using the verifier policy's `options.required_mode`
    // (applies identically to single-chain, multi-asset, and `c2pa.hash.boxes` statements).
    let (primary_digest, box_digests, published_blocks) = if statement.header.boxes.is_empty() {
        let public = stmt
            .verify_published(options.required_mode, &stmt_primary_digest, edited_jpeg, proof)
            .map_err(ProvenanceError::EditProofRejected)?;
        (stmt_primary_digest, Vec::new(), public.blocks.len())
    } else {
        let public = stmt
            .verify_published_boxes(options.required_mode, &stmt_box_digests, edited_jpeg, proof)
            .map_err(ProvenanceError::EditProofRejected)?;
        (stmt_primary_digest, stmt_box_digests, public.blocks.len())
    };

    let report = ProvenanceReport {
        mode: options.required_mode,
        resize_filter: stmt.edit.resize.map(|_| stmt.edit.resize_filter),
        edit_description: stmt.edit.describe(),
        edit: stmt.edit,
        digest: primary_digest,
        box_digests,
        boxes: statement.header.boxes.clone(),
        published_blocks,
        exclusions: statement.header.exclusions.clone(),
        claim: cv,
    };
    match report.claim.trust_anchor {
        TrustAnchorStatus::Anchored { .. } => Ok(ProvenanceOutcome::Trusted(report)),
        TrustAnchorStatus::NotChecked => {
            Ok(ProvenanceOutcome::CryptographicallyValidUntrusted(report))
        }
        TrustAnchorStatus::Untrusted { .. } => {
            unreachable!("untrusted chains are rejected by rejection_reason")
        }
    }
}

/// Apply the verifier's claim policy (`options`) to a claim verification report and return the
/// first rejection reason, or `None` if the claim passes. This is the same policy that
/// [`verify_provenance_parsed_with_options`] applies before checking the edit proof.
pub fn claim_policy_rejection(cv: &ClaimVerification, options: &VerifyOptions) -> Option<String> {
    rejection_reason(cv, options)
}

fn rejection_reason(cv: &ClaimVerification, options: &VerifyOptions) -> Option<String> {
    match &cv.assertion_hash {
        AssertionHashStatus::Valid { .. } => {}
        AssertionHashStatus::MissingReference => {
            return Some("claim does not reference hard-binding assertion".into());
        }
        AssertionHashStatus::UnsupportedAlgorithm { alg, .. } => {
            return Some(format!("unsupported assertion hash algorithm: {alg}"));
        }
        AssertionHashStatus::Mismatch { alg, uri } => {
            return Some(format!("assertion hash mismatch ({alg}) for {uri}"));
        }
    }
    match &cv.signature {
        SignatureStatus::Valid { .. } => {}
        SignatureStatus::UnsupportedAlgorithm { alg } => {
            return Some(format!("unsupported COSE signature algorithm: {}", alg.name()));
        }
        SignatureStatus::Invalid { alg, reason } => {
            return Some(format!("invalid COSE signature ({}): {reason}", alg.name()));
        }
        SignatureStatus::MissingLeafCertificate => {
            return Some("no leaf certificate in x5chain".into());
        }
    }
    match &cv.chain {
        ChainStatus::Valid { .. } => {}
        ChainStatus::MissingChain => return Some("missing x5chain".into()),
        ChainStatus::MalformedCertificate { index, reason } => {
            return Some(format!("malformed certificate at index {index}: {reason}"));
        }
        ChainStatus::InvalidCertificate { index, reason } => {
            return Some(format!("invalid certificate at index {index}: {reason}"));
        }
        ChainStatus::InvalidLink { index, reason } => {
            return Some(format!(
                "certificate chain link {index}->{}: {reason}",
                index + 1
            ));
        }
        ChainStatus::UnsupportedAlgorithm { index, alg } => {
            return Some(format!(
                "unsupported certificate signature algorithm at index {index}: {alg}"
            ));
        }
    }
    match &cv.trust_anchor {
        TrustAnchorStatus::Anchored { .. } => {}
        TrustAnchorStatus::Untrusted { reason } => {
            return Some(format!("chain not anchored to supplied trust anchors: {reason}"));
        }
        TrustAnchorStatus::NotChecked => {
            if !options.allow_untrusted {
                return Some(
                    "no trust anchors supplied (trust not established; supply trust anchors or opt in to unanchored verification)"
                        .into(),
                );
            }
        }
    }
    match &cv.leaf_validity {
        TimeStatus::ValidAtTimestamp { .. } | TimeStatus::ValidAtVerificationTime { .. } => {}
        TimeStatus::OutsideValidity {
            source,
            timestamp,
            not_before,
            not_after,
        } => {
            return Some(format!(
                "certificate chain invalid at {source} time {timestamp} (valid {not_before} .. {not_after})"
            ));
        }
        TimeStatus::InvalidTimestamp { source, reason } => {
            return Some(format!("RFC 3161 timestamp ({source}) invalid: {reason}"));
        }
        TimeStatus::NotChecked { reason } => {
            return Some(format!("certificate validity was not checked: {reason}"));
        }
    }
    if options.require_capture_origin {
        if let Some(ref dst) = cv.view.digital_source_type
            && !is_digital_capture_source_type(dst)
        {
            return Some(format!(
                "claim digitalSourceType {dst:?} is not a digital-capture type"
            ));
        }
        for act in &cv.view.actions {
            if let Some(reason) = strict_action_rejection_reason(act) {
                return Some(reason);
            }
        }
    }
    if !options.camera_signer_allowlist.is_empty()
        && !signer_matches_allowlist(cv, &options.camera_signer_allowlist)
    {
        return Some(
            "claim signer certificate path does not match any entry in the camera signer allow-list"
                .into(),
        );
    }
    None
}

fn signer_matches_allowlist(cv: &ClaimVerification, allowlist: &[Certificate]) -> bool {
    let active_len = cv
        .details
        .active_cert_count
        .min(cv.view.x5chain_der.len());
    if active_len == 0 {
        return false;
    }
    let active_ders = &cv.view.x5chain_der[..active_len];
    let allow_ders: Vec<Option<Vec<u8>>> = allowlist.iter().map(|c| c.to_der().ok()).collect();

    for c_der in active_ders {
        if allow_ders
            .iter()
            .any(|a_der| a_der.as_deref() == Some(c_der.as_slice()))
        {
            return true;
        }
    }
    if let Some(ref anchor_der) = cv.details.matched_anchor_der
        && allow_ders
            .iter()
            .any(|a_der| a_der.as_deref() == Some(anchor_der.as_slice()))
    {
        return true;
    }

    let check_time = match cv.leaf_validity {
        TimeStatus::ValidAtTimestamp { timestamp, .. } => Some(timestamp),
        TimeStatus::ValidAtVerificationTime {
            verification_time, ..
        } => Some(verification_time),
        _ => None,
    };
    let mut active_certs = Vec::with_capacity(active_len);
    for der_bytes in active_ders {
        let Ok(c) = Certificate::from_der(der_bytes) else {
            return false;
        };
        active_certs.push(c);
    }
    for (i, cert) in active_certs.iter().enumerate() {
        let sub_icas = count_subordinate_icas(&active_certs, i + 1);
        for allow_cert in allowlist {
            if matches!(
                verify_cert_issued_by_with_depth(cert, allow_cert, sub_icas),
                CertSigOutcome::Valid
            ) && check_time.is_none_or(|t| check_cert_validity_at(allow_cert, t).is_ok())
            {
                return true;
            }
        }
    }
    false
}
