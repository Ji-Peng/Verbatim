//! COSE_Sign1 parsing, Sig_structure encoding, signature verification, and RFC 3161
//! timestamp `genTime` extraction.

use ciborium::Value;
use der::asn1::{ObjectIdentifier, OctetStringRef, UintRef};
use der::{
    DateTime, Decode, DecodeValue, Encode, FixedTag, Header, Length, Reader, SliceReader, Tag,
    TagNumber,
};
use p256::ecdsa::signature::Verifier as _;
use rsa::Pss;
use rsa::traits::PublicKeyParts as _;
use sha2::{Digest, Sha256, Sha384, Sha512};
use spki::{AlgorithmIdentifierRef, DecodePublicKey};
use x509_cert::Certificate;
use x509_cert::name::Name;
use x509_cert::serial_number::SerialNumber;

use crate::claim::{ClaimVersion, decode_cbor_value, map_get_text};
use crate::error::C2paError;
use crate::x509::{
    CertSigOutcome, HashKind, check_cert_validity_at, extract_subject_key_identifier,
    validate_tsa_leaf_certificate, verify_cert_issued_by_with_depth,
    verify_signed_bytes_with_cert,
};

/// COSE algorithm identifier from protected header parameter 1 (`alg`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoseAlgorithm {
    /// ES256 (ECDSA w/ SHA-256 on P-256), COSE alg `-7`.
    Es256,
    /// ES384 (ECDSA w/ SHA-384 on P-384), COSE alg `-35`.
    Es384,
    /// PS256 (RSASSA-PSS w/ SHA-256, salt length 32), COSE alg `-37`.
    Ps256,
    /// PS384 (RSASSA-PSS w/ SHA-384, salt length 48), COSE alg `-38`.
    Ps384,
    /// PS512 (RSASSA-PSS w/ SHA-512, salt length 64), COSE alg `-39`.
    Ps512,
    /// Any other COSE algorithm identifier (reported as unsupported, not a file failure).
    Other(i128),
}

impl CoseAlgorithm {
    pub fn from_cose_id(id: i128) -> Self {
        match id {
            -7 => Self::Es256,
            -35 => Self::Es384,
            -37 => Self::Ps256,
            -38 => Self::Ps384,
            -39 => Self::Ps512,
            other => Self::Other(other),
        }
    }

    pub fn name(self) -> String {
        match self {
            Self::Es256 => "ES256 (-7)".into(),
            Self::Es384 => "ES384 (-35)".into(),
            Self::Ps256 => "PS256 (-37)".into(),
            Self::Ps384 => "PS384 (-38)".into(),
            Self::Ps512 => "PS512 (-39)".into(),
            Self::Other(id) => format!("unsupported ({id})"),
        }
    }
}

/// Where `x5chain` was located inside the COSE_Sign1 headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X5ChainLocation {
    /// Protected header, integer key `33` (C2PA v2 / RFC 9360).
    ProtectedInt33,
    /// Protected header, text key `"x5chain"`.
    ProtectedText,
    /// Unprotected header, integer key `33`.
    UnprotectedInt33,
    /// Unprotected header, text key `"x5chain"` (C2PA v1 / Nikon, Truepic).
    UnprotectedText,
    /// Absent from both headers.
    Missing,
}

impl X5ChainLocation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ProtectedInt33 => "protected[33]",
            Self::ProtectedText => "protected[\"x5chain\"]",
            Self::UnprotectedInt33 => "unprotected[33]",
            Self::UnprotectedText => "unprotected[\"x5chain\"]",
            Self::Missing => "missing",
        }
    }
}

/// Result of inspecting an optional RFC 3161 timestamp header (`sigTst` / `sigTst2`) in the
/// unsigned COSE unprotected header.
///
/// Because the COSE unprotected header is unsigned, raw timestamp tokens are NEVER trusted as
/// validation timestamps unless cryptographically verified (CMS signature, `TSTInfo.messageImprint`
/// bound to the signed COSE payload/signature, and TSA certificate chain anchored in
/// caller-supplied TSA trust anchors).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExtractedTimestamp {
    /// No `sigTst` or `sigTst2` field in the unprotected header.
    Absent,
    /// Raw DER timestamp token extracted from the unsigned header; untrusted until
    /// cryptographically verified against TSA trust anchors.
    Unverified {
        /// Header key (`"sigTst"` or `"sigTst2"`).
        source: &'static str,
        /// Raw DER bytes of the RFC 3161 `TimeStampResp` or CMS `ContentInfo`.
        token_der: Vec<u8>,
    },
    /// Timestamp header was present, but its CBOR container could not be unpacked cleanly.
    Unparseable {
        source: &'static str,
        reason: String,
    },
}

/// Parsed fields of a C2PA `COSE_Sign1` signature box after unprotected-header canonicalization.
#[derive(Clone, Debug)]
pub struct ParsedCoseSign1 {
    pub algorithm: CoseAlgorithm,
    /// Exact raw bytes of the protected header byte string (used verbatim in `Sig_structure`).
    pub protected_bytes: Vec<u8>,
    pub x5chain_location: X5ChainLocation,
    /// Raw DER-encoded certificates in `x5chain` (leaf first), treated as untrusted input
    /// validated against caller trust anchors.
    pub x5chain_der: Vec<Vec<u8>>,
    pub signature: Vec<u8>,
    /// Candidate untrusted timestamp token from the unprotected header (ignored unless
    /// cryptographically verified against TSA trust anchors).
    pub timestamp: ExtractedTimestamp,
}

fn map_get_int(map: &[(Value, Value)], key: i128) -> Option<&Value> {
    map.iter().find_map(|(k, v)| {
        k.as_integer()
            .and_then(|i| (i128::from(i) == key).then_some(v))
    })
}

/// Ensure every key in a COSE header map is a valid COSE label (`int` or `tstr`, RFC 9052 §3.1)
/// and that no label appears more than once.
fn validate_cose_header_keys(map: &[(Value, Value)], header_name: &str) -> Result<(), C2paError> {
    let mut seen_ints: Vec<i128> = Vec::new();
    let mut seen_texts: Vec<&str> = Vec::new();
    for (k, _) in map {
        if let Some(i) = k.as_integer().map(i128::from) {
            if seen_ints.contains(&i) {
                return Err(C2paError::InvalidCose(format!(
                    "COSE_Sign1 {header_name} contains duplicate integer label {i}"
                )));
            }
            seen_ints.push(i);
        } else if let Some(s) = k.as_text() {
            if seen_texts.contains(&s) {
                return Err(C2paError::InvalidCose(format!(
                    "COSE_Sign1 {header_name} contains duplicate text label {s:?}"
                )));
            }
            seen_texts.push(s);
        } else {
            return Err(C2paError::InvalidCose(format!(
                "COSE_Sign1 {header_name} contains non-int/non-tstr map key"
            )));
        }
    }
    Ok(())
}

/// Enforce RFC 9052 §3.1 `crit` (parameter `2`) rules:
/// - `crit` MUST NOT appear in the unprotected header;
/// - if present in the protected header, `crit` MUST be a non-empty array of `int`/`tstr` labels,
///   each present in the protected header and understood by this verifier (`1` `alg`, `33` /
///   `"x5chain"`). Unknown critical header parameters are rejected.
fn validate_crit_headers(
    protected_map: &[(Value, Value)],
    unprotected_map: &[(Value, Value)],
) -> Result<(), C2paError> {
    if map_get_int(unprotected_map, 2).is_some()
        || map_get_text(unprotected_map, "crit").is_some()
    {
        return Err(C2paError::InvalidCose(
            "COSE_Sign1 crit parameter is forbidden in unprotected header".into(),
        ));
    }
    if map_get_text(protected_map, "crit").is_some() {
        return Err(C2paError::InvalidCose(
            "COSE_Sign1 protected header must encode crit with integer label 2".into(),
        ));
    }
    let Some(crit_val) = map_get_int(protected_map, 2) else {
        return Ok(());
    };
    let arr = crit_val.as_array().ok_or_else(|| {
        C2paError::InvalidCose("COSE_Sign1 protected crit parameter (2) is not an array".into())
    })?;
    if arr.is_empty() {
        return Err(C2paError::InvalidCose(
            "COSE_Sign1 protected crit parameter (2) must not be empty".into(),
        ));
    }

    let mut seen_ints: Vec<i128> = Vec::new();
    let mut seen_texts: Vec<&str> = Vec::new();
    for item in arr {
        if let Some(i) = item.as_integer().map(i128::from) {
            if seen_ints.contains(&i) {
                return Err(C2paError::InvalidCose(format!(
                    "duplicate integer label {i} in COSE_Sign1 crit array"
                )));
            }
            seen_ints.push(i);
            if map_get_int(protected_map, i).is_none() {
                return Err(C2paError::InvalidCose(format!(
                    "critical COSE header parameter {i} is missing from protected header"
                )));
            }
            if !matches!(i, 1 | 33) {
                return Err(C2paError::InvalidCose(format!(
                    "unknown critical COSE header parameter {i}"
                )));
            }
        } else if let Some(s) = item.as_text() {
            if s.is_empty() {
                return Err(C2paError::InvalidCose(
                    "empty text label in COSE_Sign1 crit array".into(),
                ));
            }
            if seen_texts.contains(&s) {
                return Err(C2paError::InvalidCose(format!(
                    "duplicate text label {s:?} in COSE_Sign1 crit array"
                )));
            }
            seen_texts.push(s);
            if map_get_text(protected_map, s).is_none() {
                return Err(C2paError::InvalidCose(format!(
                    "critical COSE header parameter {s:?} is missing from protected header"
                )));
            }
            if s != "x5chain" {
                return Err(C2paError::InvalidCose(format!(
                    "unknown critical COSE header parameter {s:?}"
                )));
            }
        } else {
            return Err(C2paError::InvalidCose(
                "COSE_Sign1 crit array element must be an integer or text string".into(),
            ));
        }
    }
    Ok(())
}

/// Maximum number of certificates accepted in a C2PA `x5chain` header.
pub const MAX_X5CHAIN_LEN: usize = 8;

/// Maximum number of embedded certificates accepted in an RFC 3161 CMS `SignedData` payload.
pub const MAX_TSA_EMBEDDED_CERTS: usize = 16;

fn parse_x5chain_value(val: &Value) -> Result<Vec<Vec<u8>>, C2paError> {
    if let Some(b) = val.as_bytes() {
        return Ok(vec![b.to_vec()]);
    }
    if let Some(arr) = val.as_array() {
        if arr.is_empty() {
            return Err(C2paError::InvalidCose(
                "x5chain array must not be empty".into(),
            ));
        }
        if arr.len() > MAX_X5CHAIN_LEN {
            return Err(C2paError::InvalidCose(format!(
                "x5chain length {} exceeds maximum {MAX_X5CHAIN_LEN}",
                arr.len()
            )));
        }
        let mut certs = Vec::with_capacity(arr.len());
        for item in arr {
            let b = item.as_bytes().ok_or_else(|| {
                C2paError::InvalidCose("x5chain array element is not a byte string".into())
            })?;
            certs.push(b.to_vec());
        }
        return Ok(certs);
    }
    Err(C2paError::InvalidCose(
        "x5chain is neither a byte string nor an array of byte strings".into(),
    ))
}

fn decode_cose_cbor(bytes: &[u8]) -> Result<Value, C2paError> {
    decode_cbor_value(bytes).map_err(|err| match err {
        C2paError::InvalidCbor(msg) if msg.contains("duplicate key") => C2paError::InvalidCose(msg),
        other => other,
    })
}

/// Parse a `c2pa.signature` COSE_Sign1 CBOR payload, rejecting unknown critical headers and
/// ignoring unsigned unprotected fields (`pad`, `pad2`, extra map entries).
pub fn parse_cose_sign1(cose_bytes: &[u8]) -> Result<ParsedCoseSign1, C2paError> {
    let val = decode_cose_cbor(cose_bytes)?;
    let arr_val = match &val {
        Value::Tag(18, inner) => inner.as_ref(),
        Value::Tag(other, _) => {
            return Err(C2paError::InvalidCose(format!(
                "expected CBOR tag 18 (COSE_Sign1), found tag {other}"
            )));
        }
        other => other,
    };
    let arr = arr_val
        .as_array()
        .ok_or_else(|| C2paError::InvalidCose("COSE_Sign1 is not a 4-element array".into()))?;
    if arr.len() != 4 {
        return Err(C2paError::InvalidCose(format!(
            "COSE_Sign1 array has {} elements (expected 4)",
            arr.len()
        )));
    }
    let protected_bytes = arr[0]
        .as_bytes()
        .ok_or_else(|| C2paError::InvalidCose("COSE_Sign1 protected header is not bstr".into()))?
        .to_vec();
    let unprotected_map = arr[1]
        .as_map()
        .ok_or_else(|| C2paError::InvalidCose("COSE_Sign1 unprotected header is not a map".into()))?;
    if !arr[2].is_null() {
        return Err(C2paError::InvalidCose(
            "COSE_Sign1 payload must be null (detached claim payload)".into(),
        ));
    }
    let signature = arr[3]
        .as_bytes()
        .ok_or_else(|| C2paError::InvalidCose("COSE_Sign1 signature is not bstr".into()))?
        .to_vec();

    let protected_map_val = if protected_bytes.is_empty() {
        Value::Map(Vec::new())
    } else {
        decode_cose_cbor(&protected_bytes)?
    };
    let protected_map = protected_map_val.as_map().ok_or_else(|| {
        C2paError::InvalidCose("COSE_Sign1 protected header bytes did not decode to a map".into())
    })?;

    validate_cose_header_keys(protected_map, "protected header")?;
    validate_cose_header_keys(unprotected_map, "unprotected header")?;
    validate_crit_headers(protected_map, unprotected_map)?;

    let alg_id: i128 = map_get_int(protected_map, 1)
        .and_then(Value::as_integer)
        .map(i128::from)
        .ok_or_else(|| {
            C2paError::InvalidCose("COSE_Sign1 protected header missing integer alg (key 1)".into())
        })?;
    let algorithm = CoseAlgorithm::from_cose_id(alg_id);

    if map_get_int(protected_map, 33).is_some() && map_get_text(protected_map, "x5chain").is_some()
    {
        return Err(C2paError::InvalidCose(
            "COSE_Sign1 protected header contains both integer 33 and text \"x5chain\"".into(),
        ));
    }
    if map_get_int(unprotected_map, 33).is_some()
        && map_get_text(unprotected_map, "x5chain").is_some()
    {
        return Err(C2paError::InvalidCose(
            "COSE_Sign1 unprotected header contains both integer 33 and text \"x5chain\"".into(),
        ));
    }

    let (x5chain_location, x5chain_der) = if let Some(v) = map_get_int(protected_map, 33) {
        (X5ChainLocation::ProtectedInt33, parse_x5chain_value(v)?)
    } else if let Some(v) = map_get_text(protected_map, "x5chain") {
        (X5ChainLocation::ProtectedText, parse_x5chain_value(v)?)
    } else if let Some(v) = map_get_int(unprotected_map, 33) {
        (X5ChainLocation::UnprotectedInt33, parse_x5chain_value(v)?)
    } else if let Some(v) = map_get_text(unprotected_map, "x5chain") {
        (X5ChainLocation::UnprotectedText, parse_x5chain_value(v)?)
    } else {
        (X5ChainLocation::Missing, Vec::new())
    };

    let timestamp = extract_raw_timestamp_from_unprotected(unprotected_map);

    Ok(ParsedCoseSign1 {
        algorithm,
        protected_bytes,
        x5chain_location,
        x5chain_der,
        signature,
        timestamp,
    })
}

/// Canonicalize a `COSE_Sign1` byte string by stripping all unsigned unprotected header fields
/// (`pad`, `pad2`, `sigTst`, `sigTst2`, and any extra keys).
///
/// Preserves the exact signed `protected_bytes` (`arr[0]`) and `signature` (`arr[3]`), and
/// retains in `arr[1]` at most `(33, x5chain)` when the certificate chain was supplied only via
/// the C2PA v1 unprotected header (normalized to integer label `33` and an array of DER `bstr`s).
pub fn canonicalize_cose_sign1(cose_bytes: &[u8]) -> Result<Vec<u8>, C2paError> {
    let parsed = parse_cose_sign1(cose_bytes)?;
    let unprotected = match parsed.x5chain_location {
        X5ChainLocation::UnprotectedInt33 | X5ChainLocation::UnprotectedText => {
            let certs: Vec<Value> = parsed
                .x5chain_der
                .into_iter()
                .map(Value::Bytes)
                .collect();
            Value::Map(vec![(Value::Integer(33.into()), Value::Array(certs))])
        }
        X5ChainLocation::ProtectedInt33
        | X5ChainLocation::ProtectedText
        | X5ChainLocation::Missing => Value::Map(Vec::new()),
    };
    let canonical = Value::Tag(
        18,
        Box::new(Value::Array(vec![
            Value::Bytes(parsed.protected_bytes),
            unprotected,
            Value::Null,
            Value::Bytes(parsed.signature),
        ])),
    );
    let mut out = Vec::new();
    ciborium::into_writer(&canonical, &mut out)
        .map_err(|e| C2paError::InvalidCose(format!("failed to encode canonical COSE_Sign1: {e}")))?;
    Ok(out)
}

/// Strip all unprotected COSE_Sign1 header entries other than normalized `(33, x5chain)` (when
/// `x5chain` was supplied in the unprotected header) and a parseable RFC 3161 timestamp header
/// (`"sigTst"` or `"sigTst2"`, normalized to `{ "tstTokens": [{ "val": token_der }] }`).
///
/// Used by [`crate::jumbf::extract_public_claim`] so `pad`, `pad2`, and arbitrary unsigned
/// unprotected keys never enter [`crate::claim::PublicClaim::cose_sign1`], while preserving any
/// candidate RFC 3161 timestamp token for optional TSA verification.
pub fn strip_cose_unprotected_extras(cose_bytes: &[u8]) -> Result<Vec<u8>, C2paError> {
    let parsed = parse_cose_sign1(cose_bytes)?;
    let mut unprotected_entries = Vec::new();
    if matches!(
        parsed.x5chain_location,
        X5ChainLocation::UnprotectedInt33 | X5ChainLocation::UnprotectedText
    ) {
        let certs: Vec<Value> = parsed
            .x5chain_der
            .into_iter()
            .map(Value::Bytes)
            .collect();
        unprotected_entries.push((Value::Integer(33.into()), Value::Array(certs)));
    }
    match parsed.timestamp {
        ExtractedTimestamp::Unverified { source, token_der } => {
            unprotected_entries.push((
                Value::Text(source.into()),
                Value::Map(vec![(
                    Value::Text("tstTokens".into()),
                    Value::Array(vec![Value::Map(vec![(
                        Value::Text("val".into()),
                        Value::Bytes(token_der),
                    )])]),
                )]),
            ));
        }
        ExtractedTimestamp::Unparseable { source, .. } => {
            let raw_val = decode_cbor_value(cose_bytes).ok().and_then(|v| {
                let inner = match v {
                    Value::Tag(18, b) => *b,
                    other => other,
                };
                let arr = inner.into_array().ok()?;
                let map = arr.into_iter().nth(1)?.into_map().ok()?;
                map.into_iter()
                    .find(|(k, _)| k.as_text() == Some(source))
                    .map(|(_, val)| val)
            });
            if let Some(val) = raw_val {
                unprotected_entries.push((Value::Text(source.into()), val));
            }
        }
        ExtractedTimestamp::Absent => {}
    }
    let stripped = Value::Tag(
        18,
        Box::new(Value::Array(vec![
            Value::Bytes(parsed.protected_bytes),
            Value::Map(unprotected_entries),
            Value::Null,
            Value::Bytes(parsed.signature),
        ])),
    );
    let mut out = Vec::new();
    ciborium::into_writer(&stripped, &mut out)
        .map_err(|e| C2paError::InvalidCose(format!("failed to encode stripped COSE_Sign1: {e}")))?;
    Ok(out)
}

/// Encode the COSE `Sig_structure = ["Signature1", body_protected, external_aad = h'', payload]`.
pub fn encode_sig_structure(protected_bytes: &[u8], payload: &[u8]) -> Result<Vec<u8>, C2paError> {
    let structure = Value::Array(vec![
        Value::Text("Signature1".to_string()),
        Value::Bytes(protected_bytes.to_vec()),
        Value::Bytes(Vec::new()),
        Value::Bytes(payload.to_vec()),
    ]);
    let mut out = Vec::with_capacity(protected_bytes.len() + payload.len() + 32);
    ciborium::into_writer(&structure, &mut out)
        .map_err(|e| C2paError::InvalidCose(format!("failed to encode Sig_structure: {e}")))?;
    Ok(out)
}

/// Outcome of verifying a COSE_Sign1 signature against the leaf certificate's public key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoseVerifyResult {
    Valid,
    Invalid(String),
    UnsupportedAlgorithm(CoseAlgorithm),
}

/// Verify the COSE_Sign1 signature over `Sig_structure` using the leaf certificate's public key.
pub fn verify_cose_signature(
    cose: &ParsedCoseSign1,
    claim_cbor: &[u8],
    leaf_cert: &Certificate,
) -> Result<CoseVerifyResult, C2paError> {
    let sig_structure = encode_sig_structure(&cose.protected_bytes, claim_cbor)?;
    let spki_der = der::Encode::to_der(&leaf_cert.tbs_certificate.subject_public_key_info)
        .map_err(|e| C2paError::InvalidCose(format!("leaf SPKI encode failed: {e}")))?;

    match cose.algorithm {
        CoseAlgorithm::Es256 => {
            let Ok(vk) = p256::ecdsa::VerifyingKey::from_public_key_der(&spki_der) else {
                return Ok(CoseVerifyResult::Invalid(
                    "leaf certificate public key is not a valid P-256 key for ES256".into(),
                ));
            };
            // RFC 8152/9052: ES256 signature is raw 64-byte (r || s).
            let Ok(sig) = p256::ecdsa::Signature::from_slice(&cose.signature) else {
                return Ok(CoseVerifyResult::Invalid(format!(
                    "ES256 signature must be 64 raw bytes (got {})",
                    cose.signature.len()
                )));
            };
            match vk.verify(&sig_structure, &sig) {
                Ok(()) => Ok(CoseVerifyResult::Valid),
                Err(_) => Ok(CoseVerifyResult::Invalid(
                    "ES256 signature verification failed".into(),
                )),
            }
        }
        CoseAlgorithm::Es384 => {
            let Ok(vk) = p384::ecdsa::VerifyingKey::from_public_key_der(&spki_der) else {
                return Ok(CoseVerifyResult::Invalid(
                    "leaf certificate public key is not a valid P-384 key for ES384".into(),
                ));
            };
            let Ok(sig) = p384::ecdsa::Signature::from_slice(&cose.signature) else {
                return Ok(CoseVerifyResult::Invalid(format!(
                    "ES384 signature must be 96 raw bytes (got {})",
                    cose.signature.len()
                )));
            };
            match vk.verify(&sig_structure, &sig) {
                Ok(()) => Ok(CoseVerifyResult::Valid),
                Err(_) => Ok(CoseVerifyResult::Invalid(
                    "ES384 signature verification failed".into(),
                )),
            }
        }
        CoseAlgorithm::Ps256 => {
            let Ok(pub_key) = rsa::RsaPublicKey::from_public_key_der(&spki_der) else {
                return Ok(CoseVerifyResult::Invalid(
                    "leaf certificate public key is not a valid RSA key for PS256".into(),
                ));
            };
            if cose.signature.len() != pub_key.size()
                || rsa::BigUint::from_bytes_be(&cose.signature) >= *pub_key.n()
            {
                return Ok(CoseVerifyResult::Invalid(
                    "PS256 signature representative out of canonical range".into(),
                ));
            }
            let digest = Sha256::digest(&sig_structure);
            match pub_key.verify(Pss::new_with_salt::<Sha256>(32), &digest, &cose.signature) {
                Ok(()) => Ok(CoseVerifyResult::Valid),
                Err(_) => Ok(CoseVerifyResult::Invalid(
                    "PS256 signature verification failed".into(),
                )),
            }
        }
        CoseAlgorithm::Ps384 => {
            let Ok(pub_key) = rsa::RsaPublicKey::from_public_key_der(&spki_der) else {
                return Ok(CoseVerifyResult::Invalid(
                    "leaf certificate public key is not a valid RSA key for PS384".into(),
                ));
            };
            if cose.signature.len() != pub_key.size()
                || rsa::BigUint::from_bytes_be(&cose.signature) >= *pub_key.n()
            {
                return Ok(CoseVerifyResult::Invalid(
                    "PS384 signature representative out of canonical range".into(),
                ));
            }
            let digest = Sha384::digest(&sig_structure);
            match pub_key.verify(Pss::new_with_salt::<Sha384>(48), &digest, &cose.signature) {
                Ok(()) => Ok(CoseVerifyResult::Valid),
                Err(_) => Ok(CoseVerifyResult::Invalid(
                    "PS384 signature verification failed".into(),
                )),
            }
        }
        CoseAlgorithm::Ps512 => {
            let Ok(pub_key) = rsa::RsaPublicKey::from_public_key_der(&spki_der) else {
                return Ok(CoseVerifyResult::Invalid(
                    "leaf certificate public key is not a valid RSA key for PS512".into(),
                ));
            };
            if cose.signature.len() != pub_key.size()
                || rsa::BigUint::from_bytes_be(&cose.signature) >= *pub_key.n()
            {
                return Ok(CoseVerifyResult::Invalid(
                    "PS512 signature representative out of canonical range".into(),
                ));
            }
            let digest = Sha512::digest(&sig_structure);
            match pub_key.verify(Pss::new_with_salt::<Sha512>(64), &digest, &cose.signature) {
                Ok(()) => Ok(CoseVerifyResult::Valid),
                Err(_) => Ok(CoseVerifyResult::Invalid(
                    "PS512 signature verification failed".into(),
                )),
            }
        }
        other @ CoseAlgorithm::Other(_) => Ok(CoseVerifyResult::UnsupportedAlgorithm(other)),
    }
}

// --- Cryptographic RFC 3161 TimeStampToken verification & TSTInfo parsing ---

const OID_SIGNED_DATA: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.7.2");
const OID_TST_INFO: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.16.1.4");
const OID_CONTENT_TYPE: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.3");
const OID_MESSAGE_DIGEST: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.4");
const OID_SIGNING_CERTIFICATE_V2: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.16.2.47");

/// Encode the COSE countersignature `Sig_structure` that an RFC 3161 timestamp in a C2PA
/// `COSE_Sign1` imprints: `["CounterSignature", body_protected, external_aad = h'', payload]`.
/// For a v1 `sigTst` the payload is the detached claim bytes; for a v2 `sigTst2` it is the
/// CBOR encoding of the `COSE_Sign1` signature as a byte string (C2PA 2.x, as produced and
/// checked by the c2pa-rs reference implementation). Both forms were checked against the
/// timestamp tokens of shipping signers (Truepic v1, Google Pixel v2).
pub fn encode_countersign_structure(
    protected_bytes: &[u8],
    payload: &[u8],
) -> Result<Vec<u8>, C2paError> {
    let structure = Value::Array(vec![
        Value::Text("CounterSignature".to_string()),
        Value::Bytes(protected_bytes.to_vec()),
        Value::Bytes(Vec::new()),
        Value::Bytes(payload.to_vec()),
    ]);
    let mut out = Vec::with_capacity(protected_bytes.len() + payload.len() + 32);
    ciborium::into_writer(&structure, &mut out).map_err(|e| {
        C2paError::InvalidCose(format!("failed to encode CounterSignature structure: {e}"))
    })?;
    Ok(out)
}

/// The bytes a v1 `sigTst` timestamp imprints (see [`encode_countersign_structure`]).
pub fn encode_sigtst_structure(
    protected_bytes: &[u8],
    claim_cbor: &[u8],
) -> Result<Vec<u8>, C2paError> {
    encode_countersign_structure(protected_bytes, claim_cbor)
}

/// The bytes a v2 `sigTst2` timestamp imprints (see [`encode_countersign_structure`]).
pub fn encode_sigtst2_structure(
    protected_bytes: &[u8],
    cose_signature: &[u8],
) -> Result<Vec<u8>, C2paError> {
    let mut sig_bstr = Vec::with_capacity(cose_signature.len() + 4);
    ciborium::into_writer(&Value::Bytes(cose_signature.to_vec()), &mut sig_bstr).map_err(|e| {
        C2paError::InvalidCose(format!("failed to encode signature byte string: {e}"))
    })?;
    encode_countersign_structure(protected_bytes, &sig_bstr)
}

fn extract_raw_timestamp_from_unprotected(unprotected: &[(Value, Value)]) -> ExtractedTimestamp {
    let v2_tst = map_get_text(unprotected, "sigTst2");
    let v1_tst = map_get_text(unprotected, "sigTst");
    if v2_tst.is_some() && v1_tst.is_some() {
        return ExtractedTimestamp::Unparseable {
            source: "sigTst",
            reason: "COSE unprotected header contains both sigTst and sigTst2".into(),
        };
    }
    let found = v2_tst
        .map(|v| ("sigTst2", v))
        .or_else(|| v1_tst.map(|v| ("sigTst", v)));

    let Some((source, val)) = found else {
        return ExtractedTimestamp::Absent;
    };

    let Some(map) = val.as_map() else {
        return ExtractedTimestamp::Unparseable {
            source,
            reason: "timestamp header value is not a CBOR map".into(),
        };
    };
    let Some(tokens) = map_get_text(map, "tstTokens").and_then(Value::as_array) else {
        return ExtractedTimestamp::Unparseable {
            source,
            reason: "timestamp header missing tstTokens array".into(),
        };
    };
    if tokens.is_empty() {
        return ExtractedTimestamp::Unparseable {
            source,
            reason: "tstTokens array is empty".into(),
        };
    }
    if tokens.len() > 4 {
        return ExtractedTimestamp::Unparseable {
            source,
            reason: format!("tstTokens array length {} exceeds maximum 4", tokens.len()),
        };
    }
    let mut first_der: Option<Vec<u8>> = None;
    for tok in tokens {
        let token_bytes = tok
            .as_map()
            .and_then(|m| map_get_text(m, "val"))
            .and_then(Value::as_bytes)
            .or_else(|| tok.as_bytes());
        let Some(token_bytes) = token_bytes else {
            return ExtractedTimestamp::Unparseable {
                source,
                reason: "timestamp token missing val byte string".into(),
            };
        };
        if let Err(reason) = parse_rfc3161_gen_time(token_bytes) {
            return ExtractedTimestamp::Unparseable { source, reason };
        }
        if first_der.is_none() {
            first_der = Some(token_bytes.to_vec());
        }
    }

    ExtractedTimestamp::Unverified {
        source,
        token_der: first_der.expect("tokens is non-empty"),
    }
}

/// Extract `TSTInfo.genTime` from DER bytes containing either a CMS `ContentInfo`
/// (as in Pixel `sigTst2`) or an RFC 3161 `TimeStampResp` wrapping `PKIStatusInfo` +
/// `ContentInfo` (as in Truepic `sigTst`). Does NOT validate the TSA signature or digest.
fn parse_rfc3161_gen_time(der_bytes: &[u8]) -> Result<DateTime, String> {
    let mut outer = SliceReader::new(der_bytes).map_err(|e| format!("DER reader: {e}"))?;
    outer
        .sequence(|seq| {
            let first_tag = seq.peek_tag()?;
            if first_tag == Tag::ObjectIdentifier {
                // Direct CMS ContentInfo: { contentType, [0] EXPLICIT SignedData }.
                parse_signed_data_content_info_body(seq)
            } else if first_tag == Tag::Sequence {
                // RFC 3161 TimeStampResp: { status PKIStatusInfo, timeStampToken ContentInfo }.
                let _status_tlv = seq.tlv_bytes()?;
                seq.sequence(parse_signed_data_content_info_body)
            } else {
                Err(der::Error::new(
                    der::ErrorKind::TagUnexpected {
                        expected: Some(Tag::ObjectIdentifier),
                        actual: first_tag,
                    },
                    seq.position(),
                ))
            }
        })
        .map_err(|e| format!("RFC 3161 DER parse failed: {e}"))
}

struct RawSequence<'a>(&'a [u8]);

impl<'a> FixedTag for RawSequence<'a> {
    const TAG: Tag = Tag::Sequence;
}

impl<'a> DecodeValue<'a> for RawSequence<'a> {
    fn decode_value<R: Reader<'a>>(reader: &mut R, header: Header) -> der::Result<Self> {
        Ok(Self(reader.read_slice(header.length)?))
    }
}

fn parse_signed_data_content_info_body<'a, R: Reader<'a>>(
    seq: &mut R,
) -> der::Result<DateTime> {
    let content_type = ObjectIdentifier::decode(seq)?;
    if content_type != OID_SIGNED_DATA {
        return Err(der::Error::new(
            der::ErrorKind::Value {
                tag: Tag::ObjectIdentifier,
            },
            seq.position(),
        ));
    }
    let signed_data_seq: RawSequence<'a> = seq
        .context_specific(TagNumber::N0, der::TagMode::Explicit)?
        .ok_or_else(|| der::Error::new(der::ErrorKind::Failed, seq.position()))?;
    let mut sd_reader = SliceReader::new(signed_data_seq.0)?;
    // SignedData: version INTEGER, digestAlgorithms SET, encapContentInfo SEQUENCE, ...
    let _version = sd_reader.tlv_bytes()?;
    let _digest_algs = sd_reader.tlv_bytes()?;
    let tst_info_bytes = sd_reader.sequence(|eci| {
        let e_type = ObjectIdentifier::decode(eci)?;
        if e_type != OID_TST_INFO {
            return Err(der::Error::new(
                der::ErrorKind::Value {
                    tag: Tag::ObjectIdentifier,
                },
                eci.position(),
            ));
        }
        let e_content: OctetStringRef<'_> = eci
            .context_specific(TagNumber::N0, der::TagMode::Explicit)?
            .ok_or_else(|| der::Error::new(der::ErrorKind::Failed, eci.position()))?;
        Ok(e_content.as_bytes())
    })?;
    parse_tst_info_gen_time(tst_info_bytes)
}

fn parse_tst_info_gen_time(tst_info_der: &[u8]) -> der::Result<DateTime> {
    let (_, _, gen_time) = parse_tst_info_fields(tst_info_der)?;
    Ok(gen_time)
}

/// Decode an RFC 3161 §2.4.2 `GeneralizedTime` (`YYYYMMDDHHMMSS[.s...]Z`), supporting optional
/// fractional seconds emitted by production TSAs (truncated to 1-second `der::DateTime`).
fn decode_rfc3161_generalized_time<'a, R: Reader<'a>>(seq: &mut R) -> der::Result<DateTime> {
    let pos = seq.position();
    let hdr = Header::decode(seq)?;
    if hdr.tag != Tag::GeneralizedTime {
        return Err(der::Error::new(
            der::ErrorKind::TagUnexpected {
                expected: Some(Tag::GeneralizedTime),
                actual: hdr.tag,
            },
            pos,
        ));
    }
    let raw = seq.read_slice(hdr.length)?;
    if raw.len() < 15 || *raw.last().unwrap() != b'Z' {
        return Err(der::Error::new(
            der::ErrorKind::Value {
                tag: Tag::GeneralizedTime,
            },
            pos,
        ));
    }
    if !raw[..14].iter().all(|b| b.is_ascii_digit()) {
        return Err(der::Error::new(
            der::ErrorKind::Value {
                tag: Tag::GeneralizedTime,
            },
            pos,
        ));
    }
    if raw.len() > 15 {
        let frac = &raw[14..raw.len() - 1];
        if frac[0] != b'.'
            || frac.len() < 2
            || frac.len() > 10
            || !frac[1..].iter().all(|b| b.is_ascii_digit())
        {
            return Err(der::Error::new(
                der::ErrorKind::Value {
                    tag: Tag::GeneralizedTime,
                },
                pos,
            ));
        }
    }
    let dec2 = |s: &[u8]| -> u8 { (s[0] - b'0') * 10 + (s[1] - b'0') };
    let year = (dec2(&raw[0..2]) as u16) * 100 + (dec2(&raw[2..4]) as u16);
    let month = dec2(&raw[4..6]);
    let day = dec2(&raw[6..8]);
    let hour = dec2(&raw[8..10]);
    let min = dec2(&raw[10..12]);
    let sec = dec2(&raw[12..14]);
    DateTime::new(year, month, day, hour, min, sec)
}

fn parse_tst_info_fields(
    tst_info_der: &[u8],
) -> der::Result<(ObjectIdentifier, Vec<u8>, DateTime)> {
    let mut reader = SliceReader::new(tst_info_der)?;
    reader.sequence(|seq| {
        // TSTInfo ::= SEQUENCE {
        //   version        INTEGER { v1(1) },
        //   policy         TSAPolicyId (OID),
        //   messageImprint MessageImprint (SEQUENCE { hashAlgorithm, hashedMessage }),
        //   serialNumber   INTEGER,
        //   genTime        GeneralizedTime,
        //   ...
        // }
        let ver = UintRef::decode(seq)?;
        if ver.as_bytes() != [1u8] {
            return Err(der::Error::new(
                der::ErrorKind::Value {
                    tag: Tag::Integer,
                },
                seq.position(),
            ));
        }
        let _policy = ObjectIdentifier::decode(seq)?;
        let (imprint_alg, imprint_hash) = seq.sequence(|mi| {
            let alg = AlgorithmIdentifierRef::decode(mi)?;
            let hashed = OctetStringRef::decode(mi)?;
            Ok((alg.oid, hashed.as_bytes().to_vec()))
        })?;
        let _serial_number = seq.tlv_bytes()?;
        let gen_time = decode_rfc3161_generalized_time(seq)?;
        while !seq.is_finished() {
            let _ = seq.tlv_bytes()?;
        }
        Ok((imprint_alg, imprint_hash, gen_time))
    })
}

enum SignerSid {
    IssuerAndSerial(Name, SerialNumber),
    SubjectKeyId(Vec<u8>),
}

/// Cryptographically verify an RFC 3161 timestamp token (`sigTst` or `sigTst2`) against
/// `tsa_trust_anchors`:
/// 1. Check `PKIStatusInfo` (when wrapped in `TimeStampResp`) is `granted` (0) or `grantedWithMods` (1).
/// 2. Check `TSTInfo.version == 1` and verify `TSTInfo.messageImprint` equals the hash of the
///    countersignature structure over the claim (`"sigTst"`) or over the signature (`"sigTst2"`);
///    see [`encode_countersign_structure`].
/// 3. Verify CMS `SignedData` `signedAttrs` (`contentType == id-ct-TSTInfo`, `messageDigest ==
///    Hash(tst_info_der)`) and `SignerInfo` signature under the matched TSA leaf certificate.
/// 4. Validate the TSA leaf (`critical ExtendedKeyUsage == [id-kp-timeStamping]`, `cA != true`),
///    validate its X.509 certification path (`BasicConstraints cA=true`, `pathLenConstraint`,
///    `KeyUsage keyCertSign`) to an anchor in `tsa_trust_anchors`, and verify that every
///    certificate in the TSA path is within `[not_before, not_after]` at `genTime`.
///
/// Like [`verify_rfc3161_timestamp`], additionally enforcing that C2PA v2 (`c2pa.claim.v2`)
/// manifests use the signature-bound `sigTst2` rather than legacy payload-only `sigTst`.
pub fn verify_rfc3161_timestamp_for_claim(
    claim_version: ClaimVersion,
    source: &str,
    token_der: &[u8],
    protected_bytes: &[u8],
    claim_cbor: &[u8],
    cose_signature: &[u8],
    tsa_trust_anchors: &[Certificate],
) -> Result<DateTime, String> {
    if claim_version == ClaimVersion::V2 && source == "sigTst" {
        return Err(
            "legacy v1 sigTst payload-only timestamp is not permitted on C2PA v2 claims (expected sigTst2)"
                .into(),
        );
    }
    verify_rfc3161_timestamp(
        source,
        token_der,
        protected_bytes,
        claim_cbor,
        cose_signature,
        tsa_trust_anchors,
    )
}

pub fn verify_rfc3161_timestamp(
    source: &str,
    token_der: &[u8],
    protected_bytes: &[u8],
    claim_cbor: &[u8],
    cose_signature: &[u8],
    tsa_trust_anchors: &[Certificate],
) -> Result<DateTime, String> {
    if tsa_trust_anchors.is_empty() {
        return Err("no TSA trust anchors supplied".into());
    }

    let expected_payload = match source {
        "sigTst" => encode_sigtst_structure(protected_bytes, claim_cbor).map_err(|e| e.to_string())?,
        "sigTst2" => encode_sigtst2_structure(protected_bytes, cose_signature)
            .map_err(|e| e.to_string())?,
        other => return Err(format!("unsupported timestamp header source {other:?}")),
    };

    let mut outer = SliceReader::new(token_der).map_err(|e| format!("DER reader: {e}"))?;
    let signed_data_bytes: Vec<u8> = outer
        .sequence(|seq| {
            let first_tag = seq.peek_tag()?;
            if first_tag == Tag::ObjectIdentifier {
                extract_signed_data_seq_bytes(seq)
            } else if first_tag == Tag::Sequence {
                // TimeStampResp ::= SEQUENCE { status PKIStatusInfo, timeStampToken ContentInfo }
                seq.sequence(|pki_status| {
                    let status_int = UintRef::decode(pki_status)?;
                    let status_bytes = status_int.as_bytes();
                    if status_bytes != [0u8] && status_bytes != [1u8] {
                        return Err(der::Error::new(
                            der::ErrorKind::Value {
                                tag: Tag::Integer,
                            },
                            pki_status.position(),
                        ));
                    }
                    while !pki_status.is_finished() {
                        let _ = pki_status.tlv_bytes()?;
                    }
                    Ok(())
                })?;
                seq.sequence(extract_signed_data_seq_bytes)
            } else {
                Err(der::Error::new(
                    der::ErrorKind::TagUnexpected {
                        expected: Some(Tag::ObjectIdentifier),
                        actual: first_tag,
                    },
                    seq.position(),
                ))
            }
        })
        .map_err(|e| format!("RFC 3161 ContentInfo parse failed: {e}"))?;

    let mut sd_reader =
        SliceReader::new(&signed_data_bytes).map_err(|e| format!("SignedData reader: {e}"))?;
    let _version = sd_reader
        .tlv_bytes()
        .map_err(|e| format!("SignedData version: {e}"))?;
    let _digest_algs = sd_reader
        .tlv_bytes()
        .map_err(|e| format!("SignedData digestAlgorithms: {e}"))?;
    let tst_info_bytes: Vec<u8> = sd_reader
        .sequence(|eci| {
            let e_type = ObjectIdentifier::decode(eci)?;
            if e_type != OID_TST_INFO {
                return Err(der::Error::new(
                    der::ErrorKind::Value {
                        tag: Tag::ObjectIdentifier,
                    },
                    eci.position(),
                ));
            }
            let e_content: OctetStringRef<'_> = eci
                .context_specific(TagNumber::N0, der::TagMode::Explicit)?
                .ok_or_else(|| der::Error::new(der::ErrorKind::Failed, eci.position()))?;
            Ok(e_content.as_bytes().to_vec())
        })
        .map_err(|e| format!("SignedData encapContentInfo: {e}"))?;

    // Optional certificates [0] IMPLICIT CertificateSet (tag 0xA0).
    let mut embedded_certs: Vec<Certificate> = Vec::new();
    let tag_certs = Tag::ContextSpecific {
        constructed: true,
        number: TagNumber::N0,
    };
    if sd_reader.peek_tag().ok() == Some(tag_certs) {
        let hdr = Header::decode(&mut sd_reader).map_err(|e| format!("certificates header: {e}"))?;
        let certs_slice = sd_reader
            .read_slice(hdr.length)
            .map_err(|e| format!("certificates slice: {e}"))?;
        let mut cr = SliceReader::new(certs_slice).map_err(|e| format!("certs reader: {e}"))?;
        while !cr.is_finished() {
            let tlv = cr.tlv_bytes().map_err(|e| format!("cert choice TLV: {e}"))?;
            if tlv.first() == Some(&0x30) {
                if embedded_certs.len() >= MAX_TSA_EMBEDDED_CERTS {
                    return Err(format!(
                        "TSA SignedData exceeds maximum {MAX_TSA_EMBEDDED_CERTS} embedded certificates"
                    ));
                }
                let cert =
                    Certificate::from_der(tlv).map_err(|e| format!("embedded TSA cert DER: {e}"))?;
                embedded_certs.push(cert);
            }
        }
    }

    // Optional crls [1] IMPLICIT RevocationInfoChoices (tag 0xA1).
    let tag_crls = Tag::ContextSpecific {
        constructed: true,
        number: TagNumber::N1,
    };
    if sd_reader.peek_tag().ok() == Some(tag_crls) {
        let _ = sd_reader
            .tlv_bytes()
            .map_err(|e| format!("SignedData crls: {e}"))?;
    }

    // signerInfos SET OF SignerInfo (tag 0x31).
    let si_hdr = Header::decode(&mut sd_reader).map_err(|e| format!("signerInfos header: {e}"))?;
    if si_hdr.tag != Tag::Set {
        return Err(format!("expected SET for signerInfos, got {:?}", si_hdr.tag));
    }
    let si_set_bytes = sd_reader
        .read_slice(si_hdr.length)
        .map_err(|e| format!("signerInfos slice: {e}"))?;
    let mut si_set_reader =
        SliceReader::new(si_set_bytes).map_err(|e| format!("signerInfos reader: {e}"))?;
    if si_set_reader.is_finished() {
        return Err("SignedData signerInfos SET is empty".into());
    }

    let (sid, digest_alg_oid, signed_attrs_body, sig_alg_der, sig_bytes) = si_set_reader
        .sequence(|si| {
            let _si_ver = UintRef::decode(si)?;
            let sid_tag = si.peek_tag()?;
            let sid = if sid_tag == Tag::Sequence {
                si.sequence(|ias| {
                    let issuer = Name::decode(ias)?;
                    let serial = SerialNumber::decode(ias)?;
                    Ok(SignerSid::IssuerAndSerial(issuer, serial))
                })?
            } else if sid_tag
                == (Tag::ContextSpecific {
                    constructed: false,
                    number: TagNumber::N0,
                })
            {
                let hdr = Header::decode(si)?;
                let ski = si.read_slice(hdr.length)?.to_vec();
                SignerSid::SubjectKeyId(ski)
            } else {
                return Err(der::Error::new(
                    der::ErrorKind::TagUnexpected {
                        expected: Some(Tag::Sequence),
                        actual: sid_tag,
                    },
                    si.position(),
                ));
            };

            let digest_alg = AlgorithmIdentifierRef::decode(si)?;

            // RFC 5652 §5.3: signedAttrs [0] IMPLICIT MUST be present when eContentType != id-data.
            let sa_tag = Tag::ContextSpecific {
                constructed: true,
                number: TagNumber::N0,
            };
            if si.peek_tag()? != sa_tag {
                return Err(der::Error::new(
                    der::ErrorKind::TagUnexpected {
                        expected: Some(sa_tag),
                        actual: si.peek_tag()?,
                    },
                    si.position(),
                ));
            }
            let sa_hdr = Header::decode(si)?;
            let sa_body = si.read_slice(sa_hdr.length)?.to_vec();

            let sig_alg_tlv = si.tlv_bytes()?.to_vec();
            let sig_os = OctetStringRef::decode(si)?;
            let sig_vec = sig_os.as_bytes().to_vec();
            while !si.is_finished() {
                let _ = si.tlv_bytes()?;
            }
            Ok((sid, digest_alg.oid, sa_body, sig_alg_tlv, sig_vec))
        })
        .map_err(|e| format!("SignerInfo parse failed: {e}"))?;
    if !si_set_reader.is_finished() {
        return Err("RFC 3161 SignedData must contain exactly one SignerInfo".into());
    }

    // 1. Verify TSTInfo version, messageImprint against signed C2PA bytes, and extract genTime.
    let (imprint_alg_oid, imprint_hash, gen_time) =
        parse_tst_info_fields(&tst_info_bytes).map_err(|e| format!("TSTInfo parse failed: {e}"))?;
    let imprint_hk = HashKind::from_oid(imprint_alg_oid)
        .ok_or_else(|| format!("unsupported TSTInfo messageImprint hash OID {imprint_alg_oid}"))?;
    let expected_imprint = imprint_hk.digest(&expected_payload);
    if imprint_hash != expected_imprint {
        return Err("TSTInfo messageImprint does not match signed C2PA payload/signature".into());
    }

    // 2. Locate TSA signer leaf certificate so `signingCertificateV2` (if present) can be bound.
    let matches_sid = |cert: &Certificate| -> bool {
        match &sid {
            SignerSid::IssuerAndSerial(issuer, serial) => {
                &cert.tbs_certificate.issuer == issuer
                    && &cert.tbs_certificate.serial_number == serial
            }
            SignerSid::SubjectKeyId(ski) => {
                extract_subject_key_identifier(cert).as_deref() == Some(ski.as_slice())
            }
        }
    };
    let tsa_leaf = embedded_certs
        .iter()
        .chain(tsa_trust_anchors.iter())
        .find(|c| matches_sid(c))
        .ok_or_else(|| "TSA signing certificate matching SignerIdentifier not found".to_string())?;
    let tsa_leaf_der = tsa_leaf
        .to_der()
        .map_err(|e| format!("TSA leaf DER encode: {e}"))?;

    // 3. Verify CMS signedAttrs (contentType == OID_TST_INFO, messageDigest == Hash(tst_info_bytes),
    //    and RFC 5816 signingCertificateV2 when present).
    let digest_hk = HashKind::from_oid(digest_alg_oid)
        .ok_or_else(|| format!("unsupported SignerInfo digestAlgorithm OID {digest_alg_oid}"))?;
    let expected_tst_digest = digest_hk.digest(&tst_info_bytes);
    verify_cms_signed_attrs(&signed_attrs_body, &expected_tst_digest, &tsa_leaf_der)?;

    // Re-encode signedAttrs with universal SET OF tag (0x31) per RFC 5652 §5.4.
    let set_hdr = Header::new(
        Tag::Set,
        Length::try_from(signed_attrs_body.len()).map_err(|e| format!("signedAttrs len: {e}"))?,
    )
    .map_err(|e| format!("signedAttrs SET header: {e}"))?;
    let mut signed_attrs_der = set_hdr
        .to_der()
        .map_err(|e| format!("signedAttrs header encode: {e}"))?;
    signed_attrs_der.extend_from_slice(&signed_attrs_body);

    let sig_alg = AlgorithmIdentifierRef::from_der(&sig_alg_der)
        .map_err(|e| format!("SignerInfo signatureAlgorithm decode: {e}"))?;
    match verify_signed_bytes_with_cert(
        tsa_leaf,
        &sig_alg,
        Some(digest_alg_oid),
        &signed_attrs_der,
        &sig_bytes,
    ) {
        CertSigOutcome::Valid => {}
        CertSigOutcome::Invalid(r) => return Err(format!("TSA CMS signature invalid: {r}")),
        CertSigOutcome::UnsupportedAlgorithm(a) => {
            return Err(format!("unsupported TSA signature algorithm: {a}"));
        }
    }

    // 4. Validate TSA leaf extensions, TSA chain to `tsa_trust_anchors`, and validity at `gen_time`.
    validate_tsa_leaf_certificate(tsa_leaf)?;
    verify_tsa_chain_to_anchor(tsa_leaf, &embedded_certs, tsa_trust_anchors, gen_time)?;

    Ok(gen_time)
}

fn extract_signed_data_seq_bytes<'a, R: Reader<'a>>(seq: &mut R) -> der::Result<Vec<u8>> {
    let content_type = ObjectIdentifier::decode(seq)?;
    if content_type != OID_SIGNED_DATA {
        return Err(der::Error::new(
            der::ErrorKind::Value {
                tag: Tag::ObjectIdentifier,
            },
            seq.position(),
        ));
    }
    let signed_data_seq: RawSequence<'a> = seq
        .context_specific(TagNumber::N0, der::TagMode::Explicit)?
        .ok_or_else(|| der::Error::new(der::ErrorKind::Failed, seq.position()))?;
    Ok(signed_data_seq.0.to_vec())
}

fn verify_cms_signed_attrs(
    attrs_body: &[u8],
    expected_digest: &[u8],
    tsa_leaf_der: &[u8],
) -> Result<(), String> {
    let mut reader = SliceReader::new(attrs_body).map_err(|e| format!("signedAttrs reader: {e}"))?;
    let mut saw_content_type = false;
    let mut saw_message_digest = false;
    while !reader.is_finished() {
        reader
            .sequence(|attr| {
                let oid = ObjectIdentifier::decode(attr)?;
                let val_hdr = Header::decode(attr)?;
                if val_hdr.tag != Tag::Set {
                    return Err(der::Error::new(
                        der::ErrorKind::TagUnexpected {
                            expected: Some(Tag::Set),
                            actual: val_hdr.tag,
                        },
                        attr.position(),
                    ));
                }
                let vals_slice = attr.read_slice(val_hdr.length)?;
                let mut vr = SliceReader::new(vals_slice)?;
                if oid == OID_CONTENT_TYPE {
                    if saw_content_type {
                        return Err(der::Error::new(der::ErrorKind::Failed, attr.position()));
                    }
                    let ct = ObjectIdentifier::decode(&mut vr)?;
                    if !vr.is_finished() || ct != OID_TST_INFO {
                        return Err(der::Error::new(der::ErrorKind::Failed, attr.position()));
                    }
                    saw_content_type = true;
                } else if oid == OID_MESSAGE_DIGEST {
                    if saw_message_digest {
                        return Err(der::Error::new(der::ErrorKind::Failed, attr.position()));
                    }
                    let md = OctetStringRef::decode(&mut vr)?;
                    if !vr.is_finished() || md.as_bytes() != expected_digest {
                        return Err(der::Error::new(der::ErrorKind::Failed, attr.position()));
                    }
                    saw_message_digest = true;
                } else if oid == OID_SIGNING_CERTIFICATE_V2 {
                    // SigningCertificateV2 ::= SEQUENCE { certs SEQUENCE OF ESSCertIDv2, ... }
                    // ESSCertIDv2 ::= SEQUENCE { hashAlgorithm AlgorithmIdentifier DEFAULT sha256, certHash OCTET STRING, ... }
                    vr.sequence(|sc| {
                        sc.sequence(|certs| {
                            certs.sequence(|ess| {
                                let next_tag = ess.peek_tag()?;
                                let hk = if next_tag == Tag::Sequence {
                                    let alg = AlgorithmIdentifierRef::decode(ess)?;
                                    HashKind::from_oid(alg.oid).ok_or_else(|| {
                                        der::Error::new(der::ErrorKind::Failed, ess.position())
                                    })?
                                } else {
                                    HashKind::Sha256
                                };
                                let cert_hash = OctetStringRef::decode(ess)?;
                                if cert_hash.as_bytes() != hk.digest(tsa_leaf_der).as_slice() {
                                    return Err(der::Error::new(
                                        der::ErrorKind::Failed,
                                        ess.position(),
                                    ));
                                }
                                while !ess.is_finished() {
                                    let _ = ess.tlv_bytes()?;
                                }
                                Ok(())
                            })?;
                            while !certs.is_finished() {
                                let _ = certs.tlv_bytes()?;
                            }
                            Ok(())
                        })?;
                        while !sc.is_finished() {
                            let _ = sc.tlv_bytes()?;
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            })
            .map_err(|_| {
                "invalid CMS signedAttrs (contentType, messageDigest, or signingCertificateV2 check failed)"
                    .to_string()
            })?;
    }
    if !saw_content_type || !saw_message_digest {
        return Err("CMS signedAttrs missing required contentType or messageDigest attribute".into());
    }
    Ok(())
}

fn verify_tsa_chain_to_anchor(
    tsa_leaf: &Certificate,
    embedded_certs: &[Certificate],
    tsa_anchors: &[Certificate],
    gen_time: DateTime,
) -> Result<(), String> {
    check_cert_validity_at(tsa_leaf, gen_time)
        .map_err(|(nb, na)| format!("TSA leaf certificate outside validity ({nb} .. {na}) at genTime {gen_time}"))?;

    let leaf_der = tsa_leaf
        .to_der()
        .map_err(|e| format!("TSA leaf DER encode: {e}"))?;
    let anchor_ders: Vec<Option<Vec<u8>>> = tsa_anchors.iter().map(|a| a.to_der().ok()).collect();
    let embedded_with_der: Vec<(&Certificate, Vec<u8>)> = embedded_certs
        .iter()
        .filter_map(|c| c.to_der().ok().map(|d| (c, d)))
        .collect();

    fn dfs<'a>(
        chain: &mut Vec<&'a Certificate>,
        chain_ders: &mut Vec<Vec<u8>>,
        embedded: &'a [(&'a Certificate, Vec<u8>)],
        tsa_anchors: &'a [Certificate],
        anchor_ders: &[Option<Vec<u8>>],
        gen_time: DateTime,
    ) -> bool {
        let cur = *chain.last().unwrap();
        let cur_der = chain_ders.last().unwrap();

        for (a_der, anchor) in anchor_ders.iter().zip(tsa_anchors.iter()) {
            if a_der.as_deref() == Some(cur_der.as_slice())
                && check_cert_validity_at(anchor, gen_time).is_ok()
            {
                return true;
            }
        }

        let icas_below = chain[1..]
            .iter()
            .filter(|c| c.tbs_certificate.subject != c.tbs_certificate.issuer)
            .count();

        for anchor in tsa_anchors {
            if matches!(
                verify_cert_issued_by_with_depth(cur, anchor, icas_below),
                CertSigOutcome::Valid
            ) && check_cert_validity_at(anchor, gen_time).is_ok()
            {
                return true;
            }
        }

        if chain.len() >= 8 {
            return false;
        }

        for (cand, c_der) in embedded {
            if chain_ders.contains(c_der) {
                continue;
            }
            if matches!(
                verify_cert_issued_by_with_depth(cur, cand, icas_below),
                CertSigOutcome::Valid
            ) && check_cert_validity_at(cand, gen_time).is_ok()
            {
                chain.push(cand);
                chain_ders.push(c_der.clone());
                if dfs(
                    chain,
                    chain_ders,
                    embedded,
                    tsa_anchors,
                    anchor_ders,
                    gen_time,
                ) {
                    return true;
                }
                chain.pop();
                chain_ders.pop();
            }
        }
        false
    }

    let mut chain = vec![tsa_leaf];
    let mut chain_ders = vec![leaf_der];
    if dfs(
        &mut chain,
        &mut chain_ders,
        &embedded_with_der,
        tsa_anchors,
        &anchor_ders,
        gen_time,
    ) {
        Ok(())
    } else {
        Err("TSA signing certificate does not chain to any supplied TSA trust anchor".into())
    }
}
