//! Verification of a `PublicClaim` without access to the original JPEG file.

use der::{DateTime, Decode, Encode};
use sha2::{Digest, Sha256, Sha384, Sha512};
use x509_cert::Certificate;

use crate::claim::{
    AssetBinding, ClaimAction, ClaimVersion, ClaimView, HardBindingKind, HashedUri, PartHashRef,
    PublicClaim, VerifiedTimestampToken, assertion_label_from_uri, is_boxes_hash_uri,
    is_data_hash_part_label, is_hard_binding_uri, is_multi_asset_uri, manifest_label_from_uri,
    parse_claim, parse_public_claim_binding, verify_and_parse_actions,
};
use crate::cose::{
    CoseAlgorithm, CoseVerifyResult, ExtractedTimestamp, MAX_X5CHAIN_LEN, X5ChainLocation,
    canonicalize_cose_sign1, parse_cose_sign1, verify_cose_signature,
    verify_rfc3161_timestamp_for_claim,
};
use crate::error::C2paError;
use crate::jumbf::{ResolvedJpegBoxes, resolve_jpeg_boxes};
use crate::x509::{
    CertSigOutcome, check_cert_validity_at, count_subordinate_icas, current_utc_datetime,
    validate_c2pa_leaf_certificate_with_options, verify_cert_issued_by_with_depth,
};

/// (a) Status of the hard-binding assertion hash check against the claim's hashed URI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssertionHashStatus {
    /// The claim lists `c2pa.hash.data` and its digest equals the hash of the supplied
    /// assertion superbox content bytes.
    Valid { alg: String, uri: String },
    /// The claim does not list a `c2pa.hash.data` assertion reference.
    MissingReference,
    /// The claim lists `c2pa.hash.data` with a hash algorithm not supported by this verifier.
    UnsupportedAlgorithm { alg: String, uri: String },
    /// The computed hash of the supplied assertion bytes does not equal the claim's hash.
    Mismatch { alg: String, uri: String },
}

/// (b) Status of the COSE_Sign1 signature verification under the leaf certificate's key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SignatureStatus {
    /// Signature verified over `["Signature1", protected, h'', claim_cbor]`.
    Valid { alg: CoseAlgorithm },
    /// COSE algorithm is not supported by this verifier (not a failure of the file).
    UnsupportedAlgorithm { alg: CoseAlgorithm },
    /// Cryptographic verification failed or key/signature format did not match.
    Invalid { alg: CoseAlgorithm, reason: String },
    /// No leaf certificate was present in `x5chain`.
    MissingLeafCertificate,
}

/// (c1) Consistency and RFC 5280 / C2PA extension profile of the `x5chain` embedded in COSE.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChainStatus {
    /// Leaf certificate satisfies the C2PA leaf profile (`KeyUsage digitalSignature`, C2PA
    /// claim-signing EKU unless explicitly opted out, `cA != true`), and every issuer
    /// `chain[i + 1]` satisfies RFC 5280 CA rules (`BasicConstraints cA=true`,
    /// `pathLenConstraint`, `KeyUsage keyCertSign`) and validly signs `chain[i]`.
    Valid { length: usize },
    /// No certificates were found in `x5chain`.
    MissingChain,
    /// A certificate in `x5chain` could not be parsed as X.509 DER.
    MalformedCertificate { index: usize, reason: String },
    /// Certificate `index` violated leaf/CA X.509 extension constraints (`KeyUsage`, EKU,
    /// `BasicConstraints`, or an unrecognized critical extension).
    InvalidCertificate { index: usize, reason: String },
    /// Certificate `index` failed signature, DN, or issuer CA verification against `index + 1`.
    InvalidLink { index: usize, reason: String },
    /// Certificate `index` uses a signature algorithm not supported by this verifier.
    UnsupportedAlgorithm { index: usize, alg: String },
}

/// (c2) Trust anchor check against caller-supplied PEM trust anchors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrustAnchorStatus {
    /// Caller supplied no trust anchors; chain anchoring was not checked.
    NotChecked,
    /// The chain terminates at or is validly signed by a supplied trust anchor.
    Anchored { anchor_subject: String },
    /// Caller supplied trust anchors, but the chain did not anchor to any of them.
    Untrusted { reason: String },
}

/// (c3) Certificate chain validity window check at a cryptographically verified RFC 3161 TSA
/// timestamp, or at verification time when no verified timestamp exists.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TimeStatus {
    /// Every certificate in the active chain is valid at the `genTime` of a cryptographically
    /// verified RFC 3161 timestamp token anchored in caller-supplied TSA trust anchors.
    ValidAtTimestamp {
        source: &'static str,
        timestamp: DateTime,
        not_before: DateTime,
        not_after: DateTime,
    },
    /// No cryptographically verified RFC 3161 timestamp existed; every certificate in the active
    /// chain is valid at verification time (`verification_time`).
    ValidAtVerificationTime {
        verification_time: DateTime,
        not_before: DateTime,
        not_after: DateTime,
    },
    /// A certificate in the active chain (leaf, intermediate CA, or trust anchor) fell outside
    /// its `[not_before, not_after]` validity window at the effective check time (`timestamp`).
    OutsideValidity {
        source: &'static str,
        timestamp: DateTime,
        not_before: DateTime,
        not_after: DateTime,
    },
    /// A present RFC 3161 timestamp header failed parsing, cryptographic verification, TSA
    /// anchoring, or claim-version policy when `tsa_trust_anchors` were supplied.
    InvalidTimestamp {
        source: &'static str,
        reason: String,
    },
    /// Time could not be checked because no leaf certificate was present.
    NotChecked { reason: String },
}

/// Options controlling timestamp, validity-time, and leaf-EKU verification in
/// [`verify_public_claim_with_options`].
#[derive(Clone, Debug, Default)]
pub struct ClaimVerifyOptions {
    /// Trusted RFC 3161 Time Stamping Authority (TSA) root/anchor certificates. When empty
    /// (the default), unsigned `sigTst`/`sigTst2` tokens cannot be verified and certificate
    /// validity is checked at `verification_time` (or current UTC wall-clock time).
    pub tsa_trust_anchors: Vec<Certificate>,
    /// Explicit verification time (UTC) used when no cryptographically verified RFC 3161
    /// timestamp exists. `None` uses the current system UTC clock.
    pub verification_time: Option<DateTime>,
    /// When `false` (the default), C2PA claim-signing leaf certificates must include an
    /// `ExtendedKeyUsage` extension asserting `documentSigning` or `emailProtection` per
    /// C2PA §14.4.1. Set `true` only for legacy/test certificates that omit `ExtendedKeyUsage`.
    pub allow_missing_leaf_eku: bool,
}

impl ClaimVerifyOptions {
    /// Permit legacy/test claim-signing leaf certificates that omit `ExtendedKeyUsage`.
    pub fn with_allow_missing_leaf_eku(mut self, allow: bool) -> Self {
        self.allow_missing_leaf_eku = allow;
        self
    }
}

/// Informative details extracted from the signed claim and canonicalized COSE headers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimDetails {
    pub claim_version: ClaimVersion,
    pub instance_id: Option<String>,
    pub dc_title: Option<String>,
    pub claim_generator: Option<String>,
    pub actions: Vec<ClaimAction>,
    pub digital_source_type: Option<String>,
    pub assertion_ref_count: usize,
    pub x5chain_location: X5ChainLocation,
    pub cert_subjects: Vec<String>,
    pub cert_issuers: Vec<String>,
    pub cert_der_sizes: Vec<usize>,
    /// Number of leading certificates in `view.x5chain_der` on the validated certification path.
    pub active_cert_count: usize,
    /// DER bytes of the matched trust anchor when `trust_anchor` is `Anchored`.
    pub matched_anchor_der: Option<Vec<u8>>,
}

/// Complete verification report for a [`PublicClaim`].
///
/// Every check carries a distinct status so the caller can display exactly what was verified
/// and what was skipped or unsupported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimVerification {
    pub assertion_hash: AssertionHashStatus,
    pub signature: SignatureStatus,
    pub chain: ChainStatus,
    pub trust_anchor: TrustAnchorStatus,
    pub leaf_validity: TimeStatus,
    pub binding: AssetBinding,
    pub view: ClaimView,
    pub details: ClaimDetails,
}

impl ClaimVerification {
    /// `true` iff assertion hash, COSE signature, and X.509 chain constraints all verified
    /// cleanly, trust anchoring did not fail (either anchored or not checked), and certificate
    /// validity succeeded at either a verified TSA timestamp or verification time.
    pub fn is_cryptographically_valid(&self) -> bool {
        matches!(self.assertion_hash, AssertionHashStatus::Valid { .. })
            && matches!(self.signature, SignatureStatus::Valid { .. })
            && matches!(self.chain, ChainStatus::Valid { .. })
            && !matches!(self.trust_anchor, TrustAnchorStatus::Untrusted { .. })
            && matches!(
                self.leaf_validity,
                TimeStatus::ValidAtTimestamp { .. } | TimeStatus::ValidAtVerificationTime { .. }
            )
    }

    /// `true` iff [`Self::is_cryptographically_valid`] holds AND the chain anchored to a
    /// caller-supplied trust anchor.
    pub fn is_fully_trusted(&self) -> bool {
        self.is_cryptographically_valid()
            && matches!(self.trust_anchor, TrustAnchorStatus::Anchored { .. })
    }
}

/// Hash `bytes` with a C2PA hash algorithm name (`"sha256"`, `"sha384"`, `"sha512"`).
pub fn hash_with_alg(alg: &str, bytes: &[u8]) -> Option<Vec<u8>> {
    match alg.to_ascii_lowercase().as_str() {
        "sha256" | "sha-256" => Some(Sha256::digest(bytes).to_vec()),
        "sha384" | "sha-384" => Some(Sha384::digest(bytes).to_vec()),
        "sha512" | "sha-512" => Some(Sha512::digest(bytes).to_vec()),
        _ => None,
    }
}

/// Compute the C2PA hard-binding asset hash over `file` with `exclusions` omitted.
pub fn compute_asset_hash(
    file: &[u8],
    alg: &str,
    exclusions: &[(usize, usize)],
) -> Result<Vec<u8>, C2paError> {
    let mut sorted = exclusions.to_vec();
    sorted.sort_unstable();
    let mut prev_end = 0usize;
    for &(s, l) in &sorted {
        let end = s
            .checked_add(l)
            .ok_or_else(|| C2paError::InvalidAssertion("exclusion overflow".into()))?;
        if s < prev_end || end > file.len() {
            return Err(C2paError::InvalidAssertion(format!(
                "exclusion {s}:{l} overlapping or beyond file length {}",
                file.len()
            )));
        }
        prev_end = end;
    }

    let mut covered = Vec::with_capacity(file.len());
    let mut pos = 0usize;
    for &(s, l) in &sorted {
        if s > pos {
            covered.extend_from_slice(&file[pos..s]);
        }
        pos = s + l;
    }
    if pos < file.len() {
        covered.extend_from_slice(&file[pos..]);
    }
    hash_with_alg(alg, &covered).ok_or_else(|| {
        C2paError::InvalidAssertion(format!("unsupported asset hash algorithm {alg:?}"))
    })
}

/// Compute the C2PA asset hash specified by an [`AssetBinding`], restricting coverage to
/// `&file[..primary_end]` when `binding.covered_len` is `Some(primary_end)`.
/// For `HardBindingKind::Boxes`, use [`verify_jpeg_box_hashes`].
pub fn compute_binding_hash(file: &[u8], binding: &AssetBinding) -> Result<Vec<u8>, C2paError> {
    if binding.kind == HardBindingKind::Boxes {
        return Err(C2paError::InvalidAssertion(
            "c2pa.hash.boxes binds multiple per-box digests; use verify_jpeg_box_hashes".into(),
        ));
    }
    let slice = match binding.covered_len {
        Some(primary_end) => file.get(..primary_end).ok_or_else(|| {
            C2paError::InvalidAssertion(format!(
                "file length {} is shorter than c2pa.hash.multi-asset primary part length {primary_end}",
                file.len()
            ))
        })?,
        None => file,
    };
    compute_asset_hash(slice, &binding.alg, &binding.exclusions)
}

/// Resolve a `c2pa.hash.boxes` [`AssetBinding`] against `jpeg` and verify that **every**
/// non-excluded box (both primary JPEG and any post-`EOI` boxes) matches its SHA-256 digest.
pub fn verify_jpeg_box_hashes(
    jpeg: &[u8],
    binding: &AssetBinding,
) -> Result<ResolvedJpegBoxes, C2paError> {
    let parsed = binding.boxes.as_ref().ok_or_else(|| {
        C2paError::InvalidAssertion("binding is not a c2pa.hash.boxes assertion".into())
    })?;
    let resolved = resolve_jpeg_boxes(jpeg, parsed)?;
    let _ = resolved.verify_all_digests()?;
    Ok(resolved)
}

fn check_hashed_uri_bytes(h_ref: &HashedUri, bytes: &[u8]) -> AssertionHashStatus {
    match hash_with_alg(&h_ref.alg, bytes) {
        None => AssertionHashStatus::UnsupportedAlgorithm {
            alg: h_ref.alg.clone(),
            uri: h_ref.url.clone(),
        },
        Some(computed) if computed == h_ref.hash => AssertionHashStatus::Valid {
            alg: h_ref.alg.clone(),
            uri: h_ref.url.clone(),
        },
        Some(_) => AssertionHashStatus::Mismatch {
            alg: h_ref.alg.clone(),
            uri: h_ref.url.clone(),
        },
    }
}

/// Verify a [`PublicClaim`] without access to the original JPEG file, checking certificate
/// validity at the current UTC wall-clock time unless a verified TSA timestamp is configured via
/// [`verify_public_claim_with_options`].
pub fn verify_public_claim(
    public_claim: &PublicClaim,
    trust_anchors: &[Certificate],
) -> Result<ClaimVerification, C2paError> {
    verify_public_claim_with_options(public_claim, trust_anchors, &ClaimVerifyOptions::default())
}

/// Verify a [`PublicClaim`] with explicit [`ClaimVerifyOptions`] (TSA trust anchors and/or
/// verification time).
pub fn verify_public_claim_with_options(
    public_claim: &PublicClaim,
    trust_anchors: &[Certificate],
    options: &ClaimVerifyOptions,
) -> Result<ClaimVerification, C2paError> {
    let parsed_claim = parse_claim(&public_claim.claim_cbor)?;
    for g in &parsed_claim.gathered_assertions {
        if is_hard_binding_uri(&g.url)
            || is_multi_asset_uri(&g.url)
            || is_boxes_hash_uri(&g.url)
            || assertion_label_from_uri(&g.url).is_some_and(is_data_hash_part_label)
        {
            return Err(C2paError::InvalidClaim(format!(
                "hard-binding assertion {:?} must appear in created_assertions, not gathered_assertions",
                g.url
            )));
        }
    }
    let (actions_hash_failure, verified_actions, verified_dst) =
        verify_and_parse_actions(public_claim, &parsed_claim)?;
    let (binding, parsed_multi_asset) =
        parse_public_claim_binding(public_claim, &parsed_claim.default_alg)?;
    let raw_cose = parse_cose_sign1(&public_claim.cose_sign1)?;
    let canonical_cose_bytes = canonicalize_cose_sign1(&public_claim.cose_sign1)?;
    let parsed_cose = parse_cose_sign1(&canonical_cose_bytes)?;
    let tsa_outcome: Result<Option<(&'static str, DateTime, Vec<u8>)>, (&'static str, String)> =
        if options.tsa_trust_anchors.is_empty() {
            Ok(None)
        } else {
            match &raw_cose.timestamp {
                ExtractedTimestamp::Absent => Ok(None),
                ExtractedTimestamp::Unparseable { source, reason } => {
                    Err((*source, reason.clone()))
                }
                ExtractedTimestamp::Unverified { source, token_der } => {
                    verify_rfc3161_timestamp_for_claim(
                        parsed_claim.version,
                        source,
                        token_der,
                        &parsed_cose.protected_bytes,
                        &public_claim.claim_cbor,
                        &parsed_cose.signature,
                        &options.tsa_trust_anchors,
                    )
                    .map(|gt| Some((*source, gt, token_der.clone())))
                    .map_err(|e| (*source, e))
                }
            }
        };
    let verified_tsa = tsa_outcome.as_ref().ok().and_then(Clone::clone);
    let view = ClaimView {
        protected_bytes: parsed_cose.protected_bytes.clone(),
        claim_cbor: public_claim.claim_cbor.clone(),
        signature: parsed_cose.signature.clone(),
        x5chain_der: parsed_cose.x5chain_der.clone(),
        rfc3161_token: verified_tsa
            .as_ref()
            .map(|(source, _, token_der)| VerifiedTimestampToken {
                source,
                token_der: token_der.clone(),
            }),
        actions: verified_actions.clone(),
        digital_source_type: verified_dst.clone(),
    };

    // (a) Check claim -> hard-binding assertion hash in `created_assertions` (and for
    // `c2pa.hash.multi-asset`, also the digest binding of the primary part's nested
    // `c2pa.hash.data.part*` superbox).
    let mut assertion_hash = if let Some(ma) = parsed_multi_asset.as_ref() {
        let part_bytes = public_claim
            .part_binding_assertion
            .as_deref()
            .expect("verified present by parse_public_claim_binding");
        let ma_refs: Vec<_> = parsed_claim
            .created_assertions
            .iter()
            .filter(|a| is_multi_asset_uri(&a.url))
            .collect();
        match ma_refs.as_slice() {
            [] => AssertionHashStatus::MissingReference,
            [ma_ref] => match check_hashed_uri_bytes(ma_ref, &public_claim.hard_binding_assertion) {
                AssertionHashStatus::Valid { alg, uri } => {
                    let primary = ma.primary();
                    if let (Some(m1), Some(m2)) = (
                        manifest_label_from_uri(&ma_ref.url),
                        manifest_label_from_uri(primary.hash_ref.url()),
                    ) && m1 != m2
                    {
                        return Err(C2paError::InvalidAssertion(format!(
                            "c2pa.hash.multi-asset URI manifest {m1:?} differs from primary part URI manifest {m2:?}"
                        )));
                    }
                    let claim_part_refs: Vec<_> = parsed_claim
                        .created_assertions
                        .iter()
                        .filter(|a| {
                            assertion_label_from_uri(&a.url)
                                == Some(primary.assertion_label.as_str())
                        })
                        .collect();
                    if claim_part_refs.len() > 1 {
                        return Err(C2paError::InvalidClaim(format!(
                            "claim references multiple {:?} assertions",
                            primary.assertion_label
                        )));
                    }
                    if let (Some(m1), [cp_ref]) =
                        (manifest_label_from_uri(&ma_ref.url), claim_part_refs.as_slice())
                        && let Some(m3) = manifest_label_from_uri(&cp_ref.url)
                        && m1 != m3
                    {
                        return Err(C2paError::InvalidClaim(format!(
                            "claim part assertion manifest {m3:?} differs from multi-asset manifest {m1:?}"
                        )));
                    }
                    match (&primary.hash_ref, claim_part_refs.as_slice()) {
                        (PartHashRef::HashedUri(h_uri), extra) => {
                            let st = check_hashed_uri_bytes(h_uri, part_bytes);
                            if !matches!(st, AssertionHashStatus::Valid { .. }) {
                                st
                            } else if let [cp_ref] = extra {
                                let st2 = check_hashed_uri_bytes(cp_ref, part_bytes);
                                if !matches!(st2, AssertionHashStatus::Valid { .. }) {
                                    st2
                                } else {
                                    AssertionHashStatus::Valid { alg, uri }
                                }
                            } else {
                                AssertionHashStatus::Valid { alg, uri }
                            }
                        }
                        (PartHashRef::UriOnly(_), [cp_ref]) => {
                            let st = check_hashed_uri_bytes(cp_ref, part_bytes);
                            if matches!(st, AssertionHashStatus::Valid { .. }) {
                                AssertionHashStatus::Valid { alg, uri }
                            } else {
                                st
                            }
                        }
                        (PartHashRef::UriOnly(u), []) => {
                            return Err(C2paError::InvalidAssertion(format!(
                                "c2pa.hash.multi-asset primary hashAssertion {u:?} omits digest and is not listed in claim assertions"
                            )));
                        }
                        (PartHashRef::UriOnly(_), _) => unreachable!("handled len > 1 above"),
                    }
                }
                other => other,
            },
            _ => {
                return Err(C2paError::InvalidClaim(
                    "claim references multiple c2pa.hash.multi-asset assertions".into(),
                ));
            }
        }
    } else if binding.kind == HardBindingKind::Boxes {
        let bh_refs: Vec<_> = parsed_claim
            .created_assertions
            .iter()
            .filter(|a| is_boxes_hash_uri(&a.url))
            .collect();
        match bh_refs.as_slice() {
            [] => AssertionHashStatus::MissingReference,
            [bh_ref] => check_hashed_uri_bytes(bh_ref, &public_claim.hard_binding_assertion),
            _ => {
                return Err(C2paError::InvalidClaim(
                    "claim references multiple c2pa.hash.boxes assertions".into(),
                ));
            }
        }
    } else {
        let hb_refs: Vec<_> = parsed_claim
            .created_assertions
            .iter()
            .filter(|a| is_hard_binding_uri(&a.url))
            .collect();
        match hb_refs.as_slice() {
            [] => AssertionHashStatus::MissingReference,
            [hb_ref] => check_hashed_uri_bytes(hb_ref, &public_claim.hard_binding_assertion),
            _ => {
                return Err(C2paError::InvalidClaim(
                    "claim references multiple c2pa.hash.data assertions".into(),
                ));
            }
        }
    };
    if matches!(assertion_hash, AssertionHashStatus::Valid { .. })
        && let Some(bad_actions_status) = actions_hash_failure
    {
        assertion_hash = bad_actions_status;
    }

    // Parse certificates in x5chain.
    if parsed_cose.x5chain_der.len() > MAX_X5CHAIN_LEN {
        return Err(C2paError::InvalidCose(format!(
            "x5chain length {} exceeds maximum {MAX_X5CHAIN_LEN}",
            parsed_cose.x5chain_der.len()
        )));
    }
    let cert_der_sizes: Vec<usize> = parsed_cose.x5chain_der.iter().map(Vec::len).collect();
    let mut certs: Vec<Certificate> = Vec::with_capacity(parsed_cose.x5chain_der.len());
    let mut parse_err: Option<(usize, String)> = None;
    for (idx, der_bytes) in parsed_cose.x5chain_der.iter().enumerate() {
        match Certificate::from_der(der_bytes) {
            Ok(c) => certs.push(c),
            Err(e) => {
                parse_err = Some((idx, e.to_string()));
                break;
            }
        }
    }

    let cert_subjects: Vec<String> = certs
        .iter()
        .map(|c| c.tbs_certificate.subject.to_string())
        .collect();
    let cert_issuers: Vec<String> = certs
        .iter()
        .map(|c| c.tbs_certificate.issuer.to_string())
        .collect();

    // (b) COSE signature check with leaf certificate's public key.
    let signature = if let Some(leaf) = certs.first() {
        match verify_cose_signature(&parsed_cose, &public_claim.claim_cbor, leaf)? {
            CoseVerifyResult::Valid => SignatureStatus::Valid {
                alg: parsed_cose.algorithm,
            },
            CoseVerifyResult::UnsupportedAlgorithm(alg) => {
                SignatureStatus::UnsupportedAlgorithm { alg }
            }
            CoseVerifyResult::Invalid(reason) => SignatureStatus::Invalid {
                alg: parsed_cose.algorithm,
                reason,
            },
        }
    } else {
        SignatureStatus::MissingLeafCertificate
    };

    // (c1) Leaf X.509 profile (`KeyUsage digitalSignature`, mandatory C2PA EKU unless opted out,
    //      `cA != true`) and internal `x5chain` CA links (`BasicConstraints cA=true`, `pathLen`,
    //      `keyCertSign`).
    let chain = if parsed_cose.x5chain_der.is_empty() {
        ChainStatus::MissingChain
    } else if let Some((index, reason)) = parse_err {
        ChainStatus::MalformedCertificate { index, reason }
    } else if let Err(reason) =
        validate_c2pa_leaf_certificate_with_options(&certs[0], options.allow_missing_leaf_eku)
    {
        ChainStatus::InvalidCertificate { index: 0, reason }
    } else {
        let mut status = ChainStatus::Valid {
            length: certs.len(),
        };
        for i in 0..certs.len().saturating_sub(1) {
            let sub_icas = count_subordinate_icas(&certs, i + 1);
            match verify_cert_issued_by_with_depth(&certs[i], &certs[i + 1], sub_icas) {
                CertSigOutcome::Valid => {}
                CertSigOutcome::Invalid(reason) => {
                    status = ChainStatus::InvalidLink { index: i, reason };
                    break;
                }
                CertSigOutcome::UnsupportedAlgorithm(alg) => {
                    status = ChainStatus::UnsupportedAlgorithm { index: i, alg };
                    break;
                }
            }
        }
        status
    };

    // (c2) Trust anchor check (respecting CA BasicConstraints, pathLenConstraint, and KeyUsage).
    let mut active_top: usize = certs.len().saturating_sub(1);
    let mut matched_anchor: Option<&Certificate> = None;

    let trust_anchor = if trust_anchors.is_empty() {
        TrustAnchorStatus::NotChecked
    } else if !matches!(chain, ChainStatus::Valid { .. }) {
        TrustAnchorStatus::Untrusted {
            reason: format!("certificate chain itself is incomplete or invalid: {chain:?}"),
        }
    } else {
        let anchors_der: Vec<Option<Vec<u8>>> =
            trust_anchors.iter().map(|a| a.to_der().ok()).collect();
        let mut found_anchor: Option<(usize, &Certificate)> = None;
        let mut anchor_reject_reason: Option<String> = None;

        // First check verbatim DER matches in `certs` (e.g., pinned cert or included root CA).
        for (i, c_der) in parsed_cose.x5chain_der.iter().enumerate() {
            for (a_der, anchor) in anchors_der.iter().zip(trust_anchors.iter()) {
                if a_der.as_deref() == Some(c_der.as_slice()) {
                    found_anchor = Some((i, anchor));
                    break;
                }
            }
            if found_anchor.is_some() {
                break;
            }
        }

        // Otherwise check if any certificate `certs[i]` in the validated chain is issued by a
        // supplied CA trust anchor (enforcing CA BasicConstraints, pathLenConstraint across
        // subordinate ICAs `1..=i`, and KeyUsage keyCertSign on `anchor`).
        if found_anchor.is_none() {
            for (i, cert) in certs.iter().enumerate() {
                let sub_icas_for_anchor = count_subordinate_icas(&certs, i + 1);
                for anchor in trust_anchors {
                    match verify_cert_issued_by_with_depth(cert, anchor, sub_icas_for_anchor) {
                        CertSigOutcome::Valid => {
                            found_anchor = Some((i, anchor));
                            break;
                        }
                        CertSigOutcome::Invalid(r) => {
                            if cert.tbs_certificate.issuer == anchor.tbs_certificate.subject {
                                anchor_reject_reason = Some(r);
                            }
                        }
                        CertSigOutcome::UnsupportedAlgorithm(a) => {
                            if cert.tbs_certificate.issuer == anchor.tbs_certificate.subject {
                                anchor_reject_reason =
                                    Some(format!("unsupported issuer signature algorithm {a}"));
                            }
                        }
                    }
                }
                if found_anchor.is_some() {
                    break;
                }
            }
        }

        if let Some((top_idx, anchor)) = found_anchor {
            active_top = top_idx;
            matched_anchor = Some(anchor);
            TrustAnchorStatus::Anchored {
                anchor_subject: anchor.tbs_certificate.subject.to_string(),
            }
        } else {
            let top_issuer = certs
                .last()
                .map(|c| c.tbs_certificate.issuer.to_string())
                .unwrap_or_default();
            let reason = anchor_reject_reason.unwrap_or_else(|| {
                format!("no supplied trust anchor verifies chain (top issuer: {top_issuer})")
            });
            TrustAnchorStatus::Untrusted { reason }
        }
    };

    // (c3) Validity window check on every certificate in the active path: at the time given by a
    // cryptographically verified RFC 3161 TSA timestamp, or at `verification_time` (defaulting to
    // current UTC wall-clock time) when no valid timestamp exists. Never skipped when a leaf is
    // present.
    let leaf_validity = if let Err((source, reason)) = tsa_outcome {
        TimeStatus::InvalidTimestamp { source, reason }
    } else if let Some(leaf) = certs.first() {
        let (source, check_time, is_tsa) = match verified_tsa {
            Some((src, gt, _)) => (src, gt, true),
            None => {
                let now = match options.verification_time {
                    Some(t) => t,
                    None => current_utc_datetime()?,
                };
                ("verification_time", now, false)
            }
        };

        let (leaf_nb, leaf_na) = match check_cert_validity_at(leaf, check_time) {
            Ok(bounds) => bounds,
            Err((nb, na)) => (nb, na),
        };

        let mut failed_bounds: Option<(DateTime, DateTime)> = None;
        for cert in certs.iter().take(active_top + 1) {
            if let Err(bounds) = check_cert_validity_at(cert, check_time) {
                failed_bounds = Some(bounds);
                break;
            }
        }
        if failed_bounds.is_none()
            && let Some(anchor) = matched_anchor
            && let Err(bounds) = check_cert_validity_at(anchor, check_time)
        {
            failed_bounds = Some(bounds);
        }

        if let Some((not_before, not_after)) = failed_bounds {
            TimeStatus::OutsideValidity {
                source,
                timestamp: check_time,
                not_before,
                not_after,
            }
        } else if is_tsa {
            TimeStatus::ValidAtTimestamp {
                source,
                timestamp: check_time,
                not_before: leaf_nb,
                not_after: leaf_na,
            }
        } else {
            TimeStatus::ValidAtVerificationTime {
                verification_time: check_time,
                not_before: leaf_nb,
                not_after: leaf_na,
            }
        }
    } else {
        TimeStatus::NotChecked {
            reason: "no leaf certificate".into(),
        }
    };

    let active_cert_count = if certs.is_empty() { 0 } else { active_top + 1 };
    let matched_anchor_der = matched_anchor.and_then(|a| a.to_der().ok());

    let details = ClaimDetails {
        claim_version: parsed_claim.version,
        instance_id: parsed_claim.instance_id,
        dc_title: parsed_claim.dc_title,
        claim_generator: parsed_claim.claim_generator,
        actions: verified_actions,
        digital_source_type: verified_dst,
        assertion_ref_count: parsed_claim.assertions.len(),
        x5chain_location: parsed_cose.x5chain_location,
        cert_subjects,
        cert_issuers,
        cert_der_sizes,
        active_cert_count,
        matched_anchor_der,
    };

    Ok(ClaimVerification {
        assertion_hash,
        signature,
        chain,
        trust_anchor,
        leaf_validity,
        binding,
        view,
        details,
    })
}
