//! `PublicClaim` container, CBOR serialization (`.c2pa-claim`), and C2PA claim /
//! hard-binding assertion (`c2pa.hash.data` and primary-part `c2pa.hash.multi-asset`) parsing.

use ciborium::Value;
use serde::{Deserialize, Serialize};
use x509_cert::Certificate;

use crate::cose::{
    ExtractedTimestamp, canonicalize_cose_sign1, parse_cose_sign1,
    verify_rfc3161_timestamp_for_claim,
};
use crate::error::C2paError;
use crate::jumbf::{extract_public_claim, parse_assertion_superbox_content};

/// Container format version for `.c2pa-claim` CBOR files.
pub const PUBLIC_CLAIM_VERSION: u8 = 1;

/// Maximum accepted byte length for untrusted CBOR payloads (`.c2pa-claim`, claims, assertions).
pub const MAX_CBOR_BYTES: usize = 16 * 1024 * 1024;

/// Maximum nesting depth permitted in untrusted CBOR containers and tags.
pub const MAX_CBOR_DEPTH: usize = 32;

mod serde_cbor_bytes {
    use serde::{Deserializer, Serializer, de};

    pub fn serialize<S: Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(bytes)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        struct BytesVisitor;
        impl<'de> de::Visitor<'de> for BytesVisitor {
            type Value = Vec<u8>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "a CBOR byte string")
            }
            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                Ok(v.to_vec())
            }
            fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                Ok(v)
            }
        }
        d.deserialize_byte_buf(BytesVisitor)
    }
}

mod serde_opt_cbor_bytes {
    use serde::{Deserializer, Serializer, de};

    pub fn serialize<S: Serializer>(opt: &Option<Vec<u8>>, s: S) -> Result<S::Ok, S::Error> {
        match opt {
            Some(bytes) => s.serialize_bytes(bytes),
            None => s.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Vec<u8>>, D::Error> {
        struct OptBytesVisitor;
        impl<'de> de::Visitor<'de> for OptBytesVisitor {
            type Value = Option<Vec<u8>>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "an optional CBOR byte string")
            }
            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_some<D2: Deserializer<'de>>(self, d2: D2) -> Result<Self::Value, D2::Error> {
                super::serde_cbor_bytes::deserialize(d2).map(Some)
            }
            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                Ok(Some(v.to_vec()))
            }
            fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                Ok(Some(v))
            }
        }
        d.deserialize_option(OptBytesVisitor)
    }
}

mod serde_vec_cbor_bytes {
    use serde::ser::SerializeSeq;
    use serde::{Deserializer, Serializer, de};

    pub fn serialize<S: Serializer>(vecs: &[Vec<u8>], s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_seq(Some(vecs.len()))?;
        for item in vecs {
            seq.serialize_element(&serde_bytes_ref(item))?;
        }
        seq.end()
    }

    struct BytesRef<'a>(&'a [u8]);
    fn serde_bytes_ref(b: &[u8]) -> BytesRef<'_> {
        BytesRef(b)
    }
    impl serde::Serialize for BytesRef<'_> {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            s.serialize_bytes(self.0)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Vec<u8>>, D::Error> {
        struct ElemDe(Vec<u8>);
        impl<'de> serde::Deserialize<'de> for ElemDe {
            fn deserialize<D2: Deserializer<'de>>(d2: D2) -> Result<Self, D2::Error> {
                super::serde_cbor_bytes::deserialize(d2).map(ElemDe)
            }
        }
        struct SeqVisitor;
        impl<'de> de::Visitor<'de> for SeqVisitor {
            type Value = Vec<Vec<u8>>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "a CBOR array of byte strings")
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::new();
                while let Some(ElemDe(b)) = seq.next_element()? {
                    out.push(b);
                }
                Ok(out)
            }
        }
        d.deserialize_seq(SeqVisitor)
    }
}

/// Everything revealed by the public-claim C2PA configuration, and nothing else:
/// the active manifest's claim CBOR bytes, its COSE_Sign1 signature bytes, the
/// hard-binding assertion's (`c2pa.hash.data`, `c2pa.hash.boxes`, or `c2pa.hash.multi-asset`
/// plus its primary part's `c2pa.hash.data.part*`) JUMBF superbox content bytes, and any
/// `c2pa.actions` / `c2pa.actions.v2` assertion superbox content bytes referenced by the claim.
///
/// No thumbnails, EXIF assertions, or other private assertion bodies are included.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicClaim {
    /// Format version (must equal [`PUBLIC_CLAIM_VERSION`]).
    pub version: u8,
    /// Raw CBOR bytes of `c2pa.claim` (v1) or `c2pa.claim.v2` (v2).
    #[serde(with = "serde_cbor_bytes")]
    pub claim_cbor: Vec<u8>,
    /// Raw CBOR bytes of the `c2pa.signature` COSE_Sign1 structure.
    #[serde(with = "serde_cbor_bytes")]
    pub cose_sign1: Vec<u8>,
    /// Raw JUMBF superbox content bytes (`jumd` + content boxes, excluding outer 8-byte `jumb`
    /// header) of the top-level binding assertion (`c2pa.hash.data`, `c2pa.hash.boxes`, or
    /// `c2pa.hash.multi-asset`). Hashing these bytes reproduces the digest listed in the claim.
    #[serde(with = "serde_cbor_bytes")]
    pub hard_binding_assertion: Vec<u8>,
    /// For `c2pa.hash.multi-asset`, the raw JUMBF superbox content bytes (`jumd` + content boxes)
    /// of the primary part's `c2pa.hash.data.part*` assertion; `None` for other bindings.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "serde_opt_cbor_bytes"
    )]
    pub part_binding_assertion: Option<Vec<u8>>,
    /// Raw JUMBF superbox content bytes (`jumd` + content boxes) of each `c2pa.actions` /
    /// `c2pa.actions.v2` assertion referenced by the signed claim, in claim reference order.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "serde_vec_cbor_bytes"
    )]
    pub actions_assertions: Vec<Vec<u8>>,
}

impl PublicClaim {
    pub fn new(
        claim_cbor: Vec<u8>,
        cose_sign1: Vec<u8>,
        hard_binding_assertion: Vec<u8>,
    ) -> Self {
        Self {
            version: PUBLIC_CLAIM_VERSION,
            claim_cbor,
            cose_sign1,
            hard_binding_assertion,
            part_binding_assertion: None,
            actions_assertions: Vec::new(),
        }
    }

    pub fn new_multi_asset(
        claim_cbor: Vec<u8>,
        cose_sign1: Vec<u8>,
        multi_asset_assertion: Vec<u8>,
        part_binding_assertion: Vec<u8>,
    ) -> Self {
        Self {
            version: PUBLIC_CLAIM_VERSION,
            claim_cbor,
            cose_sign1,
            hard_binding_assertion: multi_asset_assertion,
            part_binding_assertion: Some(part_binding_assertion),
            actions_assertions: Vec::new(),
        }
    }

    /// Attach hash-bound `c2pa.actions` / `c2pa.actions.v2` assertion superbox content bytes.
    pub fn with_actions_assertions(mut self, actions_assertions: Vec<Vec<u8>>) -> Self {
        self.actions_assertions = actions_assertions;
        self
    }

    /// Extract a `PublicClaim` from a JPEG file's raw bytes.
    pub fn from_jpeg(jpeg: &[u8]) -> Result<Self, C2paError> {
        extract_public_claim(jpeg)
    }

    /// Serialize to compact CBOR (`.c2pa-claim` wire format).
    pub fn to_cbor(&self) -> Result<Vec<u8>, C2paError> {
        let mut out = Vec::new();
        ciborium::into_writer(self, &mut out)
            .map_err(|e| C2paError::Serialization(format!("CBOR encode failed: {e}")))?;
        Ok(out)
    }

    /// Decode from compact CBOR (`.c2pa-claim` wire format).
    pub fn from_cbor(bytes: &[u8]) -> Result<Self, C2paError> {
        validate_cbor_structure(bytes)
            .map_err(|e| C2paError::Serialization(format!("CBOR decode failed: {e}")))?;
        let mut cursor = std::io::Cursor::new(bytes);
        let claim: Self = ciborium::from_reader(&mut cursor)
            .map_err(|e| C2paError::Serialization(format!("CBOR decode failed: {e}")))?;
        if cursor.position() as usize != bytes.len() {
            return Err(C2paError::Serialization(format!(
                "trailing bytes after PublicClaim CBOR ({} of {} bytes consumed)",
                cursor.position(),
                bytes.len()
            )));
        }
        if claim.version != PUBLIC_CLAIM_VERSION {
            return Err(C2paError::Serialization(format!(
                "unsupported PublicClaim version {} (expected {PUBLIC_CLAIM_VERSION})",
                claim.version
            )));
        }
        Ok(claim)
    }

    /// Return a canonicalized [`PublicClaim`] whose `cose_sign1` has all unsigned unprotected
    /// header fields (`pad`, `pad2`, `sigTst`, `sigTst2`, and extra keys) stripped.
    pub fn canonicalize(&self) -> Result<Self, C2paError> {
        Ok(Self {
            version: self.version,
            claim_cbor: self.claim_cbor.clone(),
            cose_sign1: canonicalize_cose_sign1(&self.cose_sign1)?,
            hard_binding_assertion: self.hard_binding_assertion.clone(),
            part_binding_assertion: self.part_binding_assertion.clone(),
            actions_assertions: self.actions_assertions.clone(),
        })
    }

    /// Project this [`PublicClaim`] to its canonical public claim view `View(M)` ([`ClaimView`])
    /// without TSA trust anchors (`rfc3161_token` is `None` since no timestamp token is verified).
    pub fn view(&self) -> Result<ClaimView, C2paError> {
        self.view_with_tsa_anchors(&[])
    }

    /// Project this [`PublicClaim`] to its canonical public claim view `View(M)` ([`ClaimView`]),
    /// including any hash-verified `c2pa.actions` / `digitalSourceType` disclosures and the
    /// optional RFC 3161 timestamp token if and only if it cryptographically verifies against
    /// `tsa_trust_anchors`.
    pub fn view_with_tsa_anchors(
        &self,
        tsa_trust_anchors: &[Certificate],
    ) -> Result<ClaimView, C2paError> {
        let parsed = parse_cose_sign1(&self.cose_sign1)?;
        let (claim_version, actions, digital_source_type) = match parse_claim(&self.claim_cbor) {
            Ok(pc) => {
                let (status, acts, dst) = verify_and_parse_actions(self, &pc)?;
                if let Some(bad) = status {
                    return Err(C2paError::InvalidAssertion(format!(
                        "c2pa.actions assertion hash verification failed: {bad:?}"
                    )));
                }
                (Some(pc.version), acts, dst)
            }
            Err(_) if self.actions_assertions.is_empty() && tsa_trust_anchors.is_empty() => {
                (None, Vec::new(), None)
            }
            Err(e) => return Err(e),
        };
        let rfc3161_token = if tsa_trust_anchors.is_empty() {
            None
        } else {
            let ver = claim_version.expect("parsed above when tsa_trust_anchors is non-empty");
            match parsed.timestamp {
                ExtractedTimestamp::Absent => None,
                ExtractedTimestamp::Unparseable { source, reason } => {
                    return Err(C2paError::InvalidCose(format!(
                        "invalid {source} RFC 3161 timestamp header: {reason}"
                    )));
                }
                ExtractedTimestamp::Unverified { source, token_der } => {
                    verify_rfc3161_timestamp_for_claim(
                        ver,
                        source,
                        &token_der,
                        &parsed.protected_bytes,
                        &self.claim_cbor,
                        &parsed.signature,
                        tsa_trust_anchors,
                    )
                    .map_err(|e| {
                        C2paError::InvalidCose(format!("RFC 3161 {source} verification failed: {e}"))
                    })?;
                    Some(VerifiedTimestampToken { source, token_der })
                }
            }
        };
        Ok(ClaimView {
            protected_bytes: parsed.protected_bytes,
            claim_cbor: self.claim_cbor.clone(),
            signature: parsed.signature,
            x5chain_der: parsed.x5chain_der,
            rfc3161_token,
            actions,
            digital_source_type,
        })
    }
}

/// One parsed action entry from a verified `c2pa.actions` or `c2pa.actions.v2` assertion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimAction {
    /// C2PA action identifier (e.g., `"c2pa.created"`, `"c2pa.edited"`, `"c2pa.opened"`).
    pub action: String,
    /// Resolved `digitalSourceType` URI or token (from the action itself or a matching template).
    pub digital_source_type: Option<String>,
    /// Human-readable `softwareAgent` summary, if recorded on the action or template.
    pub software_agent: Option<String>,
    /// `true` if the action's `parameters` reference one or more prior ingredient assertions.
    pub has_ingredients: bool,
}

/// Cryptographically verified RFC 3161 timestamp token retained in [`ClaimView`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedTimestampToken {
    /// COSE unprotected header key (`"sigTst"` or `"sigTst2"`).
    pub source: &'static str,
    /// Raw DER bytes of the verified RFC 3161 `TimeStampResp` or CMS `ContentInfo`.
    pub token_der: Vec<u8>,
}

/// Public claim view `View(M)` containing ONLY the signed COSE/claim bytes (`protected_bytes`,
/// `claim_cbor`, `signature`), the certificate chain `x5chain_der` (validated against caller
/// trust anchors), the optional RFC 3161 timestamp token (`rfc3161_token`) when
/// cryptographically verified against caller TSA trust anchors, and hash-verified `c2pa.actions`
/// / `digitalSourceType` disclosures bound to `claim_cbor`.
///
/// Unverified timestamp headers and all other unsigned COSE unprotected header entries (`pad`,
/// `pad2`, and extra map keys) are excluded from `ClaimView`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimView {
    /// Exact raw bytes of the signed COSE_Sign1 protected header (`body_protected`).
    pub protected_bytes: Vec<u8>,
    /// Exact raw CBOR bytes of the signed C2PA claim (`c2pa.claim` or `c2pa.claim.v2`).
    pub claim_cbor: Vec<u8>,
    /// Raw COSE_Sign1 signature bytes (`arr[3]`).
    pub signature: Vec<u8>,
    /// Raw DER-encoded certificate chain (leaf first), treated as untrusted input validated
    /// against caller-supplied trust anchors.
    pub x5chain_der: Vec<Vec<u8>>,
    /// Optional RFC 3161 timestamp token, present if and only if verified against TSA trust anchors.
    pub rfc3161_token: Option<VerifiedTimestampToken>,
    /// Verified actions extracted from `c2pa.actions` / `c2pa.actions.v2` assertions referenced
    /// by `claim_cbor`.
    pub actions: Vec<ClaimAction>,
    /// Primary origin `digitalSourceType` from `c2pa.actions` (first `c2pa.created` source type,
    /// or the first action specifying `digitalSourceType`), if present.
    pub digital_source_type: Option<String>,
}

impl ClaimView {
    /// `true` iff the signed message tuple `(protected_bytes, claim_cbor)` authenticated by
    /// `COSE_Sign1` `Sig_structure` is byte-for-byte identical.
    pub fn signed_payload_eq(&self, other: &Self) -> bool {
        self.protected_bytes == other.protected_bytes && self.claim_cbor == other.claim_cbor
    }
}

/// C2PA claim schema version inferred from the claim map keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimVersion {
    V1,
    V2,
}

/// One hashed URI assertion reference inside a C2PA claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HashedUri {
    pub url: String,
    pub hash: Vec<u8>,
    pub alg: String,
}

/// Parsed fields of `c2pa.claim` or `c2pa.claim.v2`.
#[derive(Clone, Debug)]
pub struct ParsedClaim {
    pub version: ClaimVersion,
    pub default_alg: String,
    /// All assertion references in the claim (`assertions` in v1; `created_assertions` followed by
    /// `gathered_assertions` in v2).
    pub assertions: Vec<HashedUri>,
    /// Assertion references created in this manifest (`assertions` in v1; `created_assertions` in v2).
    /// Hard-binding assertions must reside here.
    pub created_assertions: Vec<HashedUri>,
    /// Gathered assertion references in v2 claims (empty in v1).
    pub gathered_assertions: Vec<HashedUri>,
    pub instance_id: Option<String>,
    pub dc_title: Option<String>,
    pub claim_generator: Option<String>,
}

/// Which C2PA hard-binding structure produced an [`AssetBinding`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HardBindingKind {
    /// Direct `c2pa.hash.data` assertion over the entire asset `[0, file_len)`.
    Data,
    /// `c2pa.hash.multi-asset` primary part `[0, primary_end)` via a nested `c2pa.hash.data.part*` assertion.
    MultiAssetPrimaryData,
    /// `c2pa.hash.boxes` General Box Hash assertion over ordered JPEG marker segments.
    Boxes,
}

/// One byte-range exclusion inside a `c2pa.hash.boxes` entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoxExclusion {
    pub start: usize,
    pub length: usize,
    pub box_index: Option<usize>,
}

/// One parsed `box-hash-map` entry in a `c2pa.hash.boxes` assertion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoxHashEntry {
    pub names: Vec<String>,
    pub alg: String,
    pub hash: Vec<u8>,
    pub excluded: bool,
    pub exclusions: Vec<BoxExclusion>,
}

/// Parsed and structurally validated `c2pa.hash.boxes` assertion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedBoxHash {
    pub boxes: Vec<BoxHashEntry>,
}

/// Parsed C2PA hard-binding assertion mapped to `(alg, hash, exclusions, covered_len)` or
/// per-box digests (`boxes`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssetBinding {
    /// Which C2PA assertion structure supplied this binding.
    pub kind: HardBindingKind,
    /// Hash algorithm name (e.g. `"sha256"`).
    pub alg: String,
    /// Expected digest over the covered bytes of the asset (or primary part); empty for `Boxes`.
    pub hash: Vec<u8>,
    /// Sorted, disjoint `(start, length)` byte exclusion ranges (`Data` / `MultiAssetPrimaryData`).
    pub exclusions: Vec<(usize, usize)>,
    /// Exclusive end offset `primary_end` when coverage is restricted to the primary JPEG byte
    /// range `[0, primary_end)` by `c2pa.hash.multi-asset`; `None` when `c2pa.hash.data` covers
    /// the entire file or when `boxes` carries a `ParsedBoxHash`.
    pub covered_len: Option<usize>,
    /// Parsed box-hash entries when `kind == HardBindingKind::Boxes`.
    pub boxes: Option<ParsedBoxHash>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum CborMapKey<'a> {
    Uint(u64),
    Nint(u64),
    Bytes(&'a [u8]),
    Text(&'a [u8]),
    Bool(bool),
    Null,
    Raw(&'a [u8]),
}

fn read_cbor_arg(bytes: &[u8], pos: &mut usize, ai: u8) -> Result<u64, String> {
    match ai {
        0..=23 => Ok(ai as u64),
        24 => {
            let b = *bytes.get(*pos).ok_or("unexpected EOF in 1-byte CBOR header")?;
            *pos += 1;
            Ok(b as u64)
        }
        25 => {
            let s = bytes
                .get(*pos..*pos + 2)
                .ok_or("unexpected EOF in 2-byte CBOR header")?;
            *pos += 2;
            Ok(u16::from_be_bytes([s[0], s[1]]) as u64)
        }
        26 => {
            let s = bytes
                .get(*pos..*pos + 4)
                .ok_or("unexpected EOF in 4-byte CBOR header")?;
            *pos += 4;
            Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]) as u64)
        }
        27 => {
            let s = bytes
                .get(*pos..*pos + 8)
                .ok_or("unexpected EOF in 8-byte CBOR header")?;
            *pos += 8;
            Ok(u64::from_be_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        }
        other => Err(format!("invalid CBOR additional information {other}")),
    }
}

fn check_no_duplicate_map_keys(mut keys: Vec<CborMapKey<'_>>) -> Result<(), String> {
    keys.sort_unstable();
    if keys.windows(2).any(|w| w[0] == w[1]) {
        return Err("CBOR map contains duplicate key".into());
    }
    Ok(())
}

fn validate_cbor_item<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
    depth: usize,
) -> Result<CborMapKey<'a>, String> {
    if depth > MAX_CBOR_DEPTH {
        return Err(format!("CBOR nesting depth exceeds maximum {MAX_CBOR_DEPTH}"));
    }
    let item_start = *pos;
    let ib = *bytes.get(*pos).ok_or("unexpected EOF reading CBOR item")?;
    *pos += 1;
    let major = ib >> 5;
    let ai = ib & 0x1F;

    if ai == 31 {
        match major {
            2 | 3 => {
                while *bytes
                    .get(*pos)
                    .ok_or("unterminated indefinite CBOR string")?
                    != 0xFF
                {
                    let chunk_ib = bytes[*pos];
                    if (chunk_ib >> 5) != major || (chunk_ib & 0x1F) == 31 {
                        return Err("invalid chunk inside indefinite CBOR string".into());
                    }
                    let _ = validate_cbor_item(bytes, pos, depth + 1)?;
                }
                *pos += 1;
                return Ok(CborMapKey::Raw(&bytes[item_start..*pos]));
            }
            4 => {
                while *bytes
                    .get(*pos)
                    .ok_or("unterminated indefinite CBOR array")?
                    != 0xFF
                {
                    let _ = validate_cbor_item(bytes, pos, depth + 1)?;
                }
                *pos += 1;
                return Ok(CborMapKey::Raw(&bytes[item_start..*pos]));
            }
            5 => {
                let mut keys = Vec::new();
                while *bytes.get(*pos).ok_or("unterminated indefinite CBOR map")? != 0xFF {
                    keys.push(validate_cbor_item(bytes, pos, depth + 1)?);
                    let _ = validate_cbor_item(bytes, pos, depth + 1)?;
                }
                *pos += 1;
                check_no_duplicate_map_keys(keys)?;
                return Ok(CborMapKey::Raw(&bytes[item_start..*pos]));
            }
            _ => return Err("unexpected CBOR indefinite-length or break byte".into()),
        }
    }

    let arg = read_cbor_arg(bytes, pos, ai)?;
    let rem = bytes.len() - *pos;
    match major {
        0 => Ok(CborMapKey::Uint(arg)),
        1 => Ok(CborMapKey::Nint(arg)),
        2 => {
            if arg > rem as u64 {
                return Err(format!(
                    "CBOR byte string length {arg} exceeds remaining input bytes {rem}"
                ));
            }
            let n = arg as usize;
            let slice = &bytes[*pos..*pos + n];
            *pos += n;
            Ok(CborMapKey::Bytes(slice))
        }
        3 => {
            if arg > rem as u64 {
                return Err(format!(
                    "CBOR text string length {arg} exceeds remaining input bytes {rem}"
                ));
            }
            let n = arg as usize;
            let slice = &bytes[*pos..*pos + n];
            *pos += n;
            Ok(CborMapKey::Text(slice))
        }
        4 => {
            if arg > rem as u64 {
                return Err(format!(
                    "CBOR array length {arg} exceeds remaining input bytes {rem}"
                ));
            }
            for _ in 0..(arg as usize) {
                let _ = validate_cbor_item(bytes, pos, depth + 1)?;
            }
            Ok(CborMapKey::Raw(&bytes[item_start..*pos]))
        }
        5 => {
            if arg > (rem / 2) as u64 {
                return Err(format!(
                    "CBOR map length {arg} exceeds remaining input capacity {}",
                    rem / 2
                ));
            }
            let count = arg as usize;
            let mut keys = Vec::with_capacity(count);
            for _ in 0..count {
                keys.push(validate_cbor_item(bytes, pos, depth + 1)?);
                let _ = validate_cbor_item(bytes, pos, depth + 1)?;
            }
            check_no_duplicate_map_keys(keys)?;
            Ok(CborMapKey::Raw(&bytes[item_start..*pos]))
        }
        6 => {
            let _ = validate_cbor_item(bytes, pos, depth + 1)?;
            Ok(CborMapKey::Raw(&bytes[item_start..*pos]))
        }
        7 => match ai {
            20 => Ok(CborMapKey::Bool(false)),
            21 => Ok(CborMapKey::Bool(true)),
            22 => Ok(CborMapKey::Null),
            0..=19 | 23..=27 => Ok(CborMapKey::Raw(&bytes[item_start..*pos])),
            _ => Err(format!("invalid CBOR simple/float info {ai}")),
        },
        _ => unreachable!(),
    }
}

/// Pre-validate CBOR framing, size hints, nesting depth, and duplicate map keys before invoking
/// `ciborium::from_reader`, preventing untrusted `size_hint` OOM allocations and key shadowing.
pub(crate) fn validate_cbor_structure(bytes: &[u8]) -> Result<(), C2paError> {
    if bytes.is_empty() {
        return Err(C2paError::InvalidCbor("empty CBOR input".into()));
    }
    if bytes.len() > MAX_CBOR_BYTES {
        return Err(C2paError::InvalidCbor(format!(
            "CBOR payload size {} bytes exceeds maximum {MAX_CBOR_BYTES}",
            bytes.len()
        )));
    }
    let mut pos = 0usize;
    let _ = validate_cbor_item(bytes, &mut pos, 0).map_err(C2paError::InvalidCbor)?;
    if pos != bytes.len() {
        return Err(C2paError::InvalidCbor(format!(
            "trailing bytes after CBOR value ({pos} of {} bytes consumed)",
            bytes.len()
        )));
    }
    Ok(())
}

pub(crate) fn decode_cbor_value(bytes: &[u8]) -> Result<Value, C2paError> {
    validate_cbor_structure(bytes)?;
    let mut cursor = std::io::Cursor::new(bytes);
    let val: Value = ciborium::from_reader(&mut cursor)
        .map_err(|e| C2paError::InvalidCbor(format!("{e}")))?;
    if cursor.position() as usize != bytes.len() {
        return Err(C2paError::InvalidCbor(format!(
            "trailing bytes after CBOR value ({} of {} bytes consumed)",
            cursor.position(),
            bytes.len()
        )));
    }
    Ok(val)
}

pub(crate) fn map_get_text<'a>(map: &'a [(Value, Value)], key: &str) -> Option<&'a Value> {
    map.iter()
        .find_map(|(k, v)| (k.as_text() == Some(key)).then_some(v))
}

fn value_to_usize(v: &Value, field: &str) -> Result<usize, C2paError> {
    let i = v
        .as_integer()
        .ok_or_else(|| C2paError::InvalidAssertion(format!("{field} is not an integer")))?;
    let n: i128 = i.into();
    usize::try_from(n)
        .map_err(|_| C2paError::InvalidAssertion(format!("{field} ({n}) out of usize range")))
}

/// Decode a byte sequence encoded either as a CBOR `bstr` or as a CBOR array of `0..=255`
/// unsigned integers (the latter is emitted by `c2pa-rs` 0.27.x in Nikon `c2pa.hash.boxes`).
pub(crate) fn value_to_bytes_flexible(v: &Value) -> Option<Vec<u8>> {
    if let Some(b) = v.as_bytes() {
        return Some(b.to_vec());
    }
    let arr = v.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for elem in arr {
        let i = elem.as_integer()?;
        let n: i128 = i.into();
        out.push(u8::try_from(n).ok()?);
    }
    Some(out)
}

/// Map a JPEG marker byte (following `0xFF`) to its ISO 10918-1 / C2PA §18.7 box name.
pub fn marker_box_name(marker: u8) -> Option<String> {
    match marker {
        0xD8 => Some("SOI".into()),
        0xD9 => Some("EOI".into()),
        0xDA => Some("SOS".into()),
        0xDB => Some("DQT".into()),
        0xC4 => Some("DHT".into()),
        0xDD => Some("DRI".into()),
        0xCC => Some("DAC".into()),
        0xC8 => Some("JPG".into()),
        0xFE => Some("COM".into()),
        0xE0..=0xEF => Some(format!("APP{}", marker - 0xE0)),
        0xD0..=0xD7 => Some(format!("RST{}", marker - 0xD0)),
        0xC0..=0xCF => Some(format!("SOF{}", marker - 0xC0)),
        _ => None,
    }
}

/// Returns `true` if `name` is a recognized JPEG 1 box name in C2PA §18.7.
pub fn is_jpeg_box_name(name: &str) -> bool {
    if matches!(
        name,
        "SOI" | "EOI" | "SOS" | "DQT" | "DHT" | "DRI" | "DAC" | "JPG" | "COM" | "C2PA" | "c2pa.after"
    ) {
        return true;
    }
    if let Some(s) = name.strip_prefix("APP") {
        return s.parse::<u8>().is_ok_and(|n| n <= 15);
    }
    if let Some(s) = name.strip_prefix("RST") {
        return s.parse::<u8>().is_ok_and(|n| n <= 7);
    }
    if let Some(s) = name.strip_prefix("SOF") {
        return s
            .parse::<u8>()
            .is_ok_and(|n| n <= 15 && !matches!(n, 4 | 8 | 12));
    }
    false
}

/// Returns `true` if `name` is a JPEG marker/segment that affects decoding or codestream framing
/// (`SOI`, `EOI`, `SOS`, `DQT`, `DHT`, `DRI`, `DAC`, `JPG`, `SOFn`, `RSTn`) and therefore must
/// never be excluded.
pub fn is_decoding_box_name(name: &str) -> bool {
    matches!(
        name,
        "SOI" | "EOI" | "SOS" | "DQT" | "DHT" | "DRI" | "DAC" | "JPG" | "APP14"
    ) || name.starts_with("SOF")
        || name.starts_with("RST")
}

fn parse_hashed_uri_list(
    arr: &[Value],
    default_alg: &str,
    out: &mut Vec<HashedUri>,
) -> Result<(), C2paError> {
    for item in arr {
        let map = item
            .as_map()
            .ok_or_else(|| C2paError::InvalidClaim("assertion entry is not a CBOR map".into()))?;
        let url = map_get_text(map, "url")
            .and_then(Value::as_text)
            .ok_or_else(|| C2paError::InvalidClaim("assertion entry missing string url".into()))?
            .to_string();
        let hash = map_get_text(map, "hash")
            .and_then(Value::as_bytes)
            .ok_or_else(|| C2paError::InvalidClaim("assertion entry missing byte hash".into()))?
            .to_vec();
        let alg = map_get_text(map, "alg")
            .and_then(Value::as_text)
            .filter(|s| !s.is_empty())
            .unwrap_or(default_alg)
            .to_string();
        out.push(HashedUri { url, hash, alg });
    }
    Ok(())
}

/// Extract a human-readable summary of `claim_generator` / `claim_generator_info`.
fn extract_generator(map: &[(Value, Value)]) -> Option<String> {
    if let Some(s) = map_get_text(map, "claim_generator").and_then(Value::as_text) {
        return Some(s.to_string());
    }
    let info = map_get_text(map, "claim_generator_info")?;
    let extract_obj = |m: &[(Value, Value)]| -> Option<String> {
        let name = map_get_text(m, "name").and_then(Value::as_text)?;
        match map_get_text(m, "version").and_then(Value::as_text) {
            Some(ver) => Some(format!("{name}/{ver}")),
            None => Some(name.to_string()),
        }
    };
    if let Some(m) = info.as_map() {
        return extract_obj(m);
    }
    if let Some(arr) = info.as_array() {
        for elem in arr {
            if let Some(m) = elem.as_map()
                && let Some(s) = extract_obj(m)
            {
                return Some(s);
            }
        }
    }
    None
}

/// Parse a C2PA claim CBOR payload (supporting both v1 `c2pa.claim` and v2 `c2pa.claim.v2`).
pub fn parse_claim(claim_cbor: &[u8]) -> Result<ParsedClaim, C2paError> {
    let val = decode_cbor_value(claim_cbor)?;
    let map = val
        .as_map()
        .ok_or_else(|| C2paError::InvalidClaim("claim CBOR root is not a map".into()))?;

    let default_alg = map_get_text(map, "alg")
        .and_then(Value::as_text)
        .filter(|s| !s.is_empty())
        .unwrap_or("sha256")
        .to_string();

    let has_v2 = map_get_text(map, "created_assertions").is_some()
        || map_get_text(map, "gathered_assertions").is_some();
    let has_v1 = map_get_text(map, "assertions").is_some();

    if has_v1 && has_v2 {
        return Err(C2paError::InvalidClaim(
            "claim mixes v1 assertions and v2 created_assertions/gathered_assertions".into(),
        ));
    }

    let version = if has_v2 {
        ClaimVersion::V2
    } else if has_v1 {
        ClaimVersion::V1
    } else {
        return Err(C2paError::InvalidClaim(
            "claim has neither assertions (v1) nor created_assertions/gathered_assertions (v2)"
                .into(),
        ));
    };

    let mut created_assertions = Vec::new();
    let mut gathered_assertions = Vec::new();
    match version {
        ClaimVersion::V1 => {
            if let Some(v) = map_get_text(map, "assertions") {
                let arr = v.as_array().ok_or_else(|| {
                    C2paError::InvalidClaim("claim field \"assertions\" is not a CBOR array".into())
                })?;
                parse_hashed_uri_list(arr, &default_alg, &mut created_assertions)?;
            }
        }
        ClaimVersion::V2 => {
            if let Some(v) = map_get_text(map, "created_assertions") {
                let arr = v.as_array().ok_or_else(|| {
                    C2paError::InvalidClaim(
                        "claim field \"created_assertions\" is not a CBOR array".into(),
                    )
                })?;
                parse_hashed_uri_list(arr, &default_alg, &mut created_assertions)?;
            }
            if let Some(v) = map_get_text(map, "gathered_assertions") {
                let arr = v.as_array().ok_or_else(|| {
                    C2paError::InvalidClaim(
                        "claim field \"gathered_assertions\" is not a CBOR array".into(),
                    )
                })?;
                parse_hashed_uri_list(arr, &default_alg, &mut gathered_assertions)?;
            }
        }
    }

    let mut seen_manifest: Option<&str> = None;
    for a in &created_assertions {
        if let Some(m) = manifest_label_from_uri(&a.url) {
            if let Some(prev) = seen_manifest {
                if prev != m {
                    return Err(C2paError::InvalidClaim(format!(
                        "created_assertions mix distinct manifest labels {prev:?} and {m:?}"
                    )));
                }
            } else {
                seen_manifest = Some(m);
            }
        }
    }

    let mut assertions = Vec::with_capacity(created_assertions.len() + gathered_assertions.len());
    assertions.extend(created_assertions.iter().cloned());
    assertions.extend(gathered_assertions.iter().cloned());

    let instance_id = map_get_text(map, "instanceID")
        .and_then(Value::as_text)
        .map(str::to_string);
    let dc_title = map_get_text(map, "dc:title")
        .and_then(Value::as_text)
        .map(str::to_string);
    let claim_generator = extract_generator(map);

    Ok(ParsedClaim {
        version,
        default_alg,
        assertions,
        created_assertions,
        gathered_assertions,
        instance_id,
        dc_title,
        claim_generator,
    })
}

/// Extract the assertion superbox label from a C2PA JUMBF URI targeting `c2pa.assertions/<label>`
/// (either manifest-relative `self#jumbf=c2pa.assertions/<label>` or store-qualified
/// `self#jumbf=/c2pa/<manifest>/c2pa.assertions/<label>`).
pub fn assertion_label_from_uri(url: &str) -> Option<&str> {
    let path = match url.strip_prefix("self#jumbf=") {
        Some(p) => p,
        None if !url.contains("://") && !url.contains('#') => url,
        None => return None,
    };
    if path.contains("..") || path.contains('?') || path.contains('#') {
        return None;
    }
    let label = if let Some(l) = path.strip_prefix("c2pa.assertions/") {
        l
    } else if let Some((prefix, l)) = path.rsplit_once("/c2pa.assertions/") {
        let p = prefix.strip_prefix('/').unwrap_or(prefix);
        let m = p.strip_prefix("c2pa/")?;
        if m.is_empty() || m.contains('/') {
            return None;
        }
        l
    } else {
        return None;
    };
    (!label.is_empty() && !label.contains('/')).then_some(label)
}

/// Extract the manifest label from a store-qualified JUMBF URI
/// (`self#jumbf=/c2pa/<manifest>/c2pa.assertions/<label>`), or `None` if manifest-relative.
pub(crate) fn manifest_label_from_uri(url: &str) -> Option<&str> {
    let path = url.strip_prefix("self#jumbf=").unwrap_or(url);
    let (prefix, _) = path.rsplit_once("/c2pa.assertions/")?;
    let p = prefix.strip_prefix('/').unwrap_or(prefix);
    let m = p.strip_prefix("c2pa/")?;
    (!m.is_empty() && !m.contains('/')).then_some(m)
}

/// Returns `true` if a hashed URI points to the exact `c2pa.hash.data` assertion
/// (and not e.g. `c2pa.hash.data.part` or `c2pa.hash.multi-asset`).
pub fn is_hard_binding_uri(url: &str) -> bool {
    assertion_label_from_uri(url) == Some("c2pa.hash.data")
}

/// Returns `true` if a hashed URI points to the exact `c2pa.hash.multi-asset` assertion.
pub fn is_multi_asset_uri(url: &str) -> bool {
    assertion_label_from_uri(url) == Some("c2pa.hash.multi-asset")
}

/// Returns `true` if `label` is a valid C2PA part data-hash label (`c2pa.hash.data.part` or
/// `c2pa.hash.data.part__<digits>`).
pub fn is_data_hash_part_label(label: &str) -> bool {
    if label == "c2pa.hash.data.part" {
        return true;
    }
    if let Some(suffix) = label.strip_prefix("c2pa.hash.data.part__") {
        return !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

/// Returns `true` if `label` is a top-level C2PA General Box Hash label (`c2pa.hash.boxes` or
/// `c2pa.hash.boxes__<digits>`).
pub fn is_top_boxes_hash_label(label: &str) -> bool {
    label == "c2pa.hash.boxes"
        || label
            .strip_prefix("c2pa.hash.boxes__")
            .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
}

/// Returns `true` if a hashed URI points to a top-level `c2pa.hash.boxes` assertion.
pub fn is_boxes_hash_uri(url: &str) -> bool {
    assertion_label_from_uri(url).is_some_and(is_top_boxes_hash_label)
}

/// Returns `true` if `label` is a C2PA actions assertion label (`c2pa.actions`, `c2pa.actions.v2`,
/// or numbered multi-instance variants `c2pa.actions__<digits>` / `c2pa.actions.v2__<digits>`).
pub fn is_actions_assertion_label(label: &str) -> bool {
    label == "c2pa.actions"
        || label == "c2pa.actions.v2"
        || label
            .strip_prefix("c2pa.actions__")
            .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        || label
            .strip_prefix("c2pa.actions.v2__")
            .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
}

/// Returns `true` if a hashed URI points to a `c2pa.actions` or `c2pa.actions.v2` assertion.
pub fn is_actions_uri(url: &str) -> bool {
    assertion_label_from_uri(url).is_some_and(is_actions_assertion_label)
}

/// Returns `true` if `source_type` is an IPTC / C2PA camera capture digital source type
/// (`digitalCapture`, `computationalCapture`, or `compositeCapture`).
pub fn is_digital_capture_source_type(source_type: &str) -> bool {
    let trimmed = source_type.trim().trim_end_matches('/');
    matches!(
        trimmed,
        "digitalCapture"
            | "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"
            | "https://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"
            | "computationalCapture"
            | "http://cv.iptc.org/newscodes/digitalsourcetype/computationalCapture"
            | "https://cv.iptc.org/newscodes/digitalsourcetype/computationalCapture"
            | "compositeCapture"
            | "http://cv.iptc.org/newscodes/digitalsourcetype/compositeCapture"
            | "https://cv.iptc.org/newscodes/digitalsourcetype/compositeCapture"
    )
}

/// Inspect a [`ClaimAction`] under strict camera-capture origin policy. Returns `Some(reason)` if
/// the action discloses a non-capture `digitalSourceType`, prior ingredients, or software
/// creation/editing operations.
pub fn strict_action_rejection_reason(act: &ClaimAction) -> Option<String> {
    if let Some(ref dst) = act.digital_source_type
        && !is_digital_capture_source_type(dst)
    {
        return Some(format!(
            "action {:?} declares non-capture digitalSourceType {dst:?}",
            act.action
        ));
    }
    if act.has_ingredients {
        return Some(format!(
            "action {:?} references prior ingredient asset(s)",
            act.action
        ));
    }
    if act.action != "c2pa.created" {
        return Some(format!(
            "claim action {:?} indicates software editing or post-capture processing",
            act.action
        ));
    }
    None
}

fn format_agent_value(v: &Value) -> Option<String> {
    if let Some(s) = v.as_text() {
        return (!s.is_empty()).then(|| s.to_string());
    }
    let m = v.as_map()?;
    let name = map_get_text(m, "name").and_then(Value::as_text)?;
    match map_get_text(m, "version").and_then(Value::as_text) {
        Some(ver) if !ver.is_empty() => Some(format!("{name}/{ver}")),
        _ => Some(name.to_string()),
    }
}

struct ActionTemplateInfo {
    action: String,
    digital_source_type: Option<String>,
    software_agent: Option<String>,
}

fn collect_actions_recursive(
    arr: &[Value],
    templates: &[ActionTemplateInfo],
    software_agents: &[Option<String>],
    depth: usize,
    out: &mut Vec<ClaimAction>,
) -> Result<(), C2paError> {
    if depth > 8 {
        return Err(C2paError::InvalidAssertion(
            "c2pa.actions related-action nesting exceeds maximum depth 8".into(),
        ));
    }
    for item in arr {
        let m = item.as_map().ok_or_else(|| {
            C2paError::InvalidAssertion("c2pa.actions entry is not a CBOR map".into())
        })?;
        let action = map_get_text(m, "action")
            .and_then(Value::as_text)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                C2paError::InvalidAssertion("c2pa.actions entry missing non-empty action string".into())
            })?
            .to_string();
        let tpl = templates.iter().find(|t| t.action == action);

        let digital_source_type = match map_get_text(m, "digitalSourceType") {
            Some(v) => Some(
                v.as_text()
                    .ok_or_else(|| {
                        C2paError::InvalidAssertion(
                            "c2pa.actions digitalSourceType is not a string".into(),
                        )
                    })?
                    .to_string(),
            ),
            None => tpl.and_then(|t| t.digital_source_type.clone()),
        };

        let direct_agent = map_get_text(m, "softwareAgent").and_then(format_agent_value);
        let indexed_agent = map_get_text(m, "softwareAgentIndex")
            .and_then(|v| value_to_usize(v, "softwareAgentIndex").ok())
            .and_then(|idx| software_agents.get(idx).and_then(Clone::clone));
        let software_agent = direct_agent
            .or(indexed_agent)
            .or_else(|| tpl.and_then(|t| t.software_agent.clone()));

        let has_ingredients = map_get_text(m, "parameters")
            .and_then(Value::as_map)
            .is_some_and(|pm| {
                ["ingredient", "ingredients", "ingredientIds", "org.cai.ingredientIds"]
                    .iter()
                    .any(|k| map_get_text(pm, k).is_some())
            });

        out.push(ClaimAction {
            action,
            digital_source_type,
            software_agent,
            has_ingredients,
        });

        if let Some(rel) = map_get_text(m, "related") {
            let rel_arr = rel.as_array().ok_or_else(|| {
                C2paError::InvalidAssertion("c2pa.actions related field is not an array".into())
            })?;
            collect_actions_recursive(rel_arr, templates, software_agents, depth + 1, out)?;
        }
    }
    Ok(())
}

/// Parse a `c2pa.actions` or `c2pa.actions.v2` assertion JUMBF superbox body into ordered
/// [`ClaimAction`] entries (resolving v2 `templates`, `softwareAgents`, and `related` actions).
pub fn parse_actions_assertion(superbox_content: &[u8]) -> Result<Vec<ClaimAction>, C2paError> {
    let (label, cbor_bytes) = parse_assertion_superbox_content(superbox_content)?;
    let Some(lbl) = label.as_deref() else {
        return Err(C2paError::InvalidAssertion(
            "c2pa.actions assertion superbox is missing jumd label".into(),
        ));
    };
    if !is_actions_assertion_label(lbl) {
        return Err(C2paError::InvalidAssertion(format!(
            "expected c2pa.actions assertion label, found {lbl:?}"
        )));
    }
    let val = decode_cbor_value(&cbor_bytes)?;
    let map = val
        .as_map()
        .ok_or_else(|| C2paError::InvalidAssertion(format!("{lbl} CBOR is not a map")))?;

    let software_agents: Vec<Option<String>> = match map_get_text(map, "softwareAgents") {
        Some(v) => v
            .as_array()
            .ok_or_else(|| {
                C2paError::InvalidAssertion(format!("{lbl} softwareAgents is not an array"))
            })?
            .iter()
            .map(format_agent_value)
            .collect(),
        None => Vec::new(),
    };

    let mut templates = Vec::new();
    if let Some(tpl_val) = map_get_text(map, "templates") {
        let tpl_arr = tpl_val.as_array().ok_or_else(|| {
            C2paError::InvalidAssertion(format!("{lbl} templates is not an array"))
        })?;
        for t in tpl_arr {
            let tm = t.as_map().ok_or_else(|| {
                C2paError::InvalidAssertion(format!("{lbl} template entry is not a map"))
            })?;
            let Some(action) = map_get_text(tm, "action").and_then(Value::as_text) else {
                continue;
            };
            let digital_source_type = map_get_text(tm, "digitalSourceType")
                .and_then(Value::as_text)
                .map(str::to_string);
            let software_agent = map_get_text(tm, "softwareAgent")
                .and_then(format_agent_value)
                .or_else(|| {
                    map_get_text(tm, "softwareAgentIndex")
                        .and_then(|v| value_to_usize(v, "softwareAgentIndex").ok())
                        .and_then(|idx| software_agents.get(idx).and_then(Clone::clone))
                });
            templates.push(ActionTemplateInfo {
                action: action.to_string(),
                digital_source_type,
                software_agent,
            });
        }
    }

    let actions_arr = map_get_text(map, "actions")
        .and_then(Value::as_array)
        .ok_or_else(|| C2paError::InvalidAssertion(format!("{lbl} missing actions array")))?;
    let mut out = Vec::with_capacity(actions_arr.len());
    collect_actions_recursive(actions_arr, &templates, &software_agents, 0, &mut out)?;
    Ok(out)
}

pub(crate) fn primary_digital_source_type(actions: &[ClaimAction]) -> Option<String> {
    actions
        .iter()
        .find(|a| a.action == "c2pa.created" && a.digital_source_type.is_some())
        .or_else(|| actions.iter().find(|a| a.digital_source_type.is_some()))
        .and_then(|a| a.digital_source_type.clone())
}

/// Verify `public_claim.actions_assertions` against the signed `c2pa.actions` / `c2pa.actions.v2`
/// references in `parsed_claim`, returning `(first_non_valid_hash_status, actions, primary_dst)`.
pub(crate) fn verify_and_parse_actions(
    public_claim: &PublicClaim,
    parsed_claim: &ParsedClaim,
) -> Result<
    (
        Option<crate::verify::AssertionHashStatus>,
        Vec<ClaimAction>,
        Option<String>,
    ),
    C2paError,
> {
    let action_refs: Vec<&HashedUri> = parsed_claim
        .assertions
        .iter()
        .filter(|a| is_actions_uri(&a.url))
        .collect();
    if public_claim.actions_assertions.len() != action_refs.len() {
        return Err(C2paError::InvalidClaim(format!(
            "claim references {} c2pa.actions assertion(s), but PublicClaim carries {}",
            action_refs.len(),
            public_claim.actions_assertions.len()
        )));
    }
    let mut all_actions = Vec::new();
    for (aref, abody) in action_refs.iter().zip(&public_claim.actions_assertions) {
        let expected_label = assertion_label_from_uri(&aref.url).ok_or_else(|| {
            C2paError::InvalidClaim(format!("invalid c2pa.actions URI {:?}", aref.url))
        })?;
        let (actual_label, _) = parse_assertion_superbox_content(abody)?;
        if actual_label.as_deref() != Some(expected_label) {
            return Err(C2paError::InvalidAssertion(format!(
                "expected actions assertion label {expected_label:?}, found {actual_label:?}"
            )));
        }
        match crate::verify::hash_with_alg(&aref.alg, abody) {
            None => {
                return Ok((
                    Some(crate::verify::AssertionHashStatus::UnsupportedAlgorithm {
                        alg: aref.alg.clone(),
                        uri: aref.url.clone(),
                    }),
                    Vec::new(),
                    None,
                ));
            }
            Some(computed) if computed != aref.hash => {
                return Ok((
                    Some(crate::verify::AssertionHashStatus::Mismatch {
                        alg: aref.alg.clone(),
                        uri: aref.url.clone(),
                    }),
                    Vec::new(),
                    None,
                ));
            }
            Some(_) => {}
        }
        let parsed = parse_actions_assertion(abody)?;
        all_actions.extend(parsed);
    }
    let dst = primary_digital_source_type(&all_actions);
    Ok((None, all_actions, dst))
}

/// Returns `true` if `label` is a C2PA General Box Hash label (`c2pa.hash.boxes` or `.part` /
/// multi-instance variants).
pub fn is_boxes_hash_label(label: &str) -> bool {
    is_top_boxes_hash_label(label)
        || label == "c2pa.hash.boxes.part"
        || label
            .strip_prefix("c2pa.hash.boxes.part__")
            .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
}

/// Reason why a non-supported `c2pa.hash.*` label is rejected, or `None` if it is not a
/// recognized unsupported hash assertion label.
pub(crate) fn unsupported_hash_label_reason(label: &str) -> Option<String> {
    if is_boxes_hash_label(label) && !is_top_boxes_hash_label(label) {
        return Some(format!(
            "{label} part-scoped box hashing is not supported (expected top-level c2pa.hash.boxes or c2pa.hash.data.part)"
        ));
    }
    if label == "c2pa.hash.bmff" || label.starts_with("c2pa.hash.bmff.") || label.starts_with("c2pa.hash.bmff__") {
        return Some(format!(
            "{label} is not supported: BMFF Merkle/box hashing does not apply to baseline JPEG byte-stream statements"
        ));
    }
    if label == "c2pa.hash.collection.data" || label.starts_with("c2pa.hash.collection.data__") {
        return Some(format!("{label} collection hash binding is not supported"));
    }
    if label.starts_with("c2pa.hash.")
        && label != "c2pa.hash.data"
        && label != "c2pa.hash.multi-asset"
        && !is_top_boxes_hash_label(label)
        && !label.contains(".part")
    {
        return Some(format!("unsupported C2PA hash assertion label {label:?}"));
    }
    None
}

/// Reference to a part's hash assertion inside `c2pa.hash.multi-asset`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PartHashRef {
    /// Normative C2PA `$hashed-uri-map` carrying `url`, `hash`, and optional `alg`.
    HashedUri(HashedUri),
    /// Bare JUMBF URI string (accepted only when the enclosing claim's signed assertion list
    /// supplies the `HashedUri` digest for that exact assertion).
    UriOnly(String),
}

impl PartHashRef {
    pub fn url(&self) -> &str {
        match self {
            Self::HashedUri(h) => &h.url,
            Self::UriOnly(u) => u,
        }
    }
}

/// One validated entry in `c2pa.hash.multi-asset`'s `parts` array.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiAssetPart {
    pub byte_offset: usize,
    pub length: usize,
    pub optional: bool,
    pub assertion_label: String,
    pub hash_ref: PartHashRef,
}

/// Parsed and structurally validated `c2pa.hash.multi-asset` assertion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedMultiAsset {
    pub parts: Vec<MultiAssetPart>,
    pub primary_end: usize,
    pub total_len: usize,
}

impl ParsedMultiAsset {
    pub fn primary(&self) -> &MultiAssetPart {
        &self.parts[0]
    }
}

fn parse_data_hash_cbor(
    cbor_bytes: &[u8],
    context: &str,
    default_alg: &str,
    covered_len: Option<usize>,
    kind: HardBindingKind,
) -> Result<AssetBinding, C2paError> {
    let val = decode_cbor_value(cbor_bytes)?;
    let map = val
        .as_map()
        .ok_or_else(|| C2paError::InvalidAssertion(format!("{context} CBOR is not a map")))?;

    for pad_key in ["pad", "pad2"] {
        if let Some(p) = map_get_text(map, pad_key)
            && p.as_bytes().is_none()
        {
            return Err(C2paError::InvalidAssertion(format!(
                "{context} {pad_key} field is not a byte string"
            )));
        }
    }

    let alg = map_get_text(map, "alg")
        .map(|v| {
            v.as_text()
                .ok_or_else(|| C2paError::InvalidAssertion(format!("{context} alg is not a string")))
        })
        .transpose()?
        .filter(|s| !s.is_empty())
        .unwrap_or(default_alg)
        .to_string();

    let hash = map_get_text(map, "hash")
        .and_then(Value::as_bytes)
        .ok_or_else(|| C2paError::InvalidAssertion(format!("{context} missing hash bytes")))?
        .to_vec();
    if hash.is_empty() {
        return Err(C2paError::InvalidAssertion(format!(
            "{context} hash is empty"
        )));
    }

    let mut exclusions = Vec::new();
    if let Some(excl_val) = map_get_text(map, "exclusions") {
        let arr = excl_val
            .as_array()
            .ok_or_else(|| C2paError::InvalidAssertion("exclusions is not an array".into()))?;
        for entry in arr {
            let emap = entry
                .as_map()
                .ok_or_else(|| C2paError::InvalidAssertion("exclusion entry is not a map".into()))?;
            let start = value_to_usize(
                map_get_text(emap, "start")
                    .ok_or_else(|| C2paError::InvalidAssertion("exclusion missing start".into()))?,
                "exclusions[].start",
            )?;
            let length = value_to_usize(
                map_get_text(emap, "length").ok_or_else(|| {
                    C2paError::InvalidAssertion("exclusion missing length".into())
                })?,
                "exclusions[].length",
            )?;
            if length == 0 {
                return Err(C2paError::InvalidAssertion(
                    "exclusion length must be non-zero".into(),
                ));
            }
            let end = start
                .checked_add(length)
                .ok_or_else(|| C2paError::InvalidAssertion("exclusion start+length overflows".into()))?;
            if let Some(limit) = covered_len
                && end > limit
            {
                return Err(C2paError::InvalidAssertion(format!(
                    "exclusion {start}:{length} in {context} exceeds part length {limit}"
                )));
            }
            exclusions.push((start, length));
        }
    }
    exclusions.sort_unstable();
    for w in exclusions.windows(2) {
        if w[0].0 + w[0].1 > w[1].0 {
            return Err(C2paError::InvalidAssertion(format!(
                "overlapping exclusion ranges {}:{} and {}:{}",
                w[0].0, w[0].1, w[1].0, w[1].1
            )));
        }
    }

    Ok(AssetBinding {
        kind,
        alg,
        hash,
        exclusions,
        covered_len,
        boxes: None,
    })
}

/// Parse a `c2pa.hash.multi-asset` superbox content payload and validate its part layout.
pub fn parse_multi_asset_assertion(
    superbox_content: &[u8],
    default_alg: &str,
) -> Result<ParsedMultiAsset, C2paError> {
    let (label, cbor_bytes) = parse_assertion_superbox_content(superbox_content)?;
    if let Some(lbl) = label.as_deref()
        && let Some(reason) = unsupported_hash_label_reason(lbl)
    {
        return Err(C2paError::UnsupportedBinding(reason));
    }
    if label.as_deref() != Some("c2pa.hash.multi-asset") {
        return Err(C2paError::InvalidAssertion(format!(
            "expected assertion label \"c2pa.hash.multi-asset\", found {label:?}"
        )));
    }
    let val = decode_cbor_value(&cbor_bytes)?;
    let map = val.as_map().ok_or_else(|| {
        C2paError::InvalidAssertion("c2pa.hash.multi-asset CBOR is not a map".into())
    })?;

    let inherited_alg = map_get_text(map, "alg")
        .map(|v| {
            v.as_text().ok_or_else(|| {
                C2paError::InvalidAssertion("c2pa.hash.multi-asset alg is not a string".into())
            })
        })
        .transpose()?
        .filter(|s| !s.is_empty())
        .unwrap_or(default_alg);

    let parts_arr = map_get_text(map, "parts")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            C2paError::InvalidAssertion("c2pa.hash.multi-asset missing parts array".into())
        })?;
    if parts_arr.is_empty() {
        return Err(C2paError::InvalidAssertion(
            "c2pa.hash.multi-asset parts array is empty".into(),
        ));
    }

    let mut parts = Vec::with_capacity(parts_arr.len());
    let mut expected_offset = 0usize;

    for (idx, item) in parts_arr.iter().enumerate() {
        let pmap = item.as_map().ok_or_else(|| {
            C2paError::InvalidAssertion(format!("c2pa.hash.multi-asset parts[{idx}] is not a map"))
        })?;

        let optional = match map_get_text(pmap, "optional") {
            None => false,
            Some(v) => v.as_bool().ok_or_else(|| {
                C2paError::InvalidAssertion(format!(
                    "c2pa.hash.multi-asset parts[{idx}].optional is not a boolean"
                ))
            })?,
        };
        if idx == 0 && optional {
            return Err(C2paError::UnsupportedBinding(
                "c2pa.hash.multi-asset primary JPEG part cannot be marked optional".into(),
            ));
        }

        let loc = map_get_text(pmap, "location")
            .and_then(Value::as_map)
            .ok_or_else(|| {
                C2paError::InvalidAssertion(format!(
                    "c2pa.hash.multi-asset parts[{idx}] missing location map"
                ))
            })?;
        if map_get_text(loc, "bmffBox").is_some() {
            return Err(C2paError::UnsupportedBinding(format!(
                "c2pa.hash.multi-asset parts[{idx}] uses bmffBox locator (expected JPEG byteOffset/length)"
            )));
        }
        let byte_offset = value_to_usize(
            map_get_text(loc, "byteOffset").ok_or_else(|| {
                C2paError::InvalidAssertion(format!(
                    "c2pa.hash.multi-asset parts[{idx}].location missing byteOffset"
                ))
            })?,
            "parts[].location.byteOffset",
        )?;
        let length = value_to_usize(
            map_get_text(loc, "length").ok_or_else(|| {
                C2paError::InvalidAssertion(format!(
                    "c2pa.hash.multi-asset parts[{idx}].location missing length"
                ))
            })?,
            "parts[].location.length",
        )?;
        if length == 0 {
            return Err(C2paError::InvalidAssertion(format!(
                "c2pa.hash.multi-asset parts[{idx}] has zero length"
            )));
        }
        if byte_offset != expected_offset {
            return Err(C2paError::InvalidAssertion(format!(
                "c2pa.hash.multi-asset parts[{idx}] byteOffset {byte_offset} is not contiguous with expected offset {expected_offset}"
            )));
        }
        expected_offset = byte_offset.checked_add(length).ok_or_else(|| {
            C2paError::InvalidAssertion(format!(
                "c2pa.hash.multi-asset parts[{idx}] byteOffset+length overflows"
            ))
        })?;

        let ha_val = map_get_text(pmap, "hashAssertion").ok_or_else(|| {
            C2paError::InvalidAssertion(format!(
                "c2pa.hash.multi-asset parts[{idx}] missing hashAssertion"
            ))
        })?;
        let hash_ref = if let Some(hmap) = ha_val.as_map() {
            let url = map_get_text(hmap, "url")
                .and_then(Value::as_text)
                .ok_or_else(|| {
                    C2paError::InvalidAssertion(format!(
                        "c2pa.hash.multi-asset parts[{idx}].hashAssertion missing string url"
                    ))
                })?
                .to_string();
            let hash = map_get_text(hmap, "hash")
                .and_then(Value::as_bytes)
                .ok_or_else(|| {
                    C2paError::InvalidAssertion(format!(
                        "c2pa.hash.multi-asset parts[{idx}].hashAssertion missing byte hash"
                    ))
                })?
                .to_vec();
            if hash.is_empty() {
                return Err(C2paError::InvalidAssertion(format!(
                    "c2pa.hash.multi-asset parts[{idx}].hashAssertion has empty hash"
                )));
            }
            let alg = map_get_text(hmap, "alg")
                .map(|v| {
                    v.as_text().ok_or_else(|| {
                        C2paError::InvalidAssertion(format!(
                            "c2pa.hash.multi-asset parts[{idx}].hashAssertion alg is not a string"
                        ))
                    })
                })
                .transpose()?
                .filter(|s| !s.is_empty())
                .unwrap_or(inherited_alg)
                .to_string();
            PartHashRef::HashedUri(HashedUri { url, hash, alg })
        } else if let Some(s) = ha_val.as_text() {
            PartHashRef::UriOnly(s.to_string())
        } else {
            return Err(C2paError::InvalidAssertion(format!(
                "c2pa.hash.multi-asset parts[{idx}].hashAssertion must be a hashed-uri map or URI string"
            )));
        };

        let part_label = assertion_label_from_uri(hash_ref.url()).ok_or_else(|| {
            C2paError::InvalidAssertion(format!(
                "c2pa.hash.multi-asset parts[{idx}].hashAssertion has invalid JUMBF URI {:?}",
                hash_ref.url()
            ))
        })?;

        if idx == 0 {
            if is_boxes_hash_label(part_label) {
                return Err(C2paError::UnsupportedBinding(format!(
                    "c2pa.hash.multi-asset primary part uses {part_label}: per-box SHA-256 digests cannot be mapped soundly to a single contiguous SHA-256 byte-stream statement"
                )));
            }
            if !is_data_hash_part_label(part_label) {
                return Err(C2paError::UnsupportedBinding(format!(
                    "c2pa.hash.multi-asset primary part uses unsupported hash assertion {part_label:?} (expected c2pa.hash.data.part)"
                )));
            }
        } else if !part_label.contains(".part") {
            return Err(C2paError::InvalidAssertion(format!(
                "c2pa.hash.multi-asset parts[{idx}] hashAssertion label {part_label:?} is missing .part suffix"
            )));
        }

        parts.push(MultiAssetPart {
            byte_offset,
            length,
            optional,
            assertion_label: part_label.to_string(),
            hash_ref,
        });
    }

    let primary_end = parts[0].length;
    Ok(ParsedMultiAsset {
        parts,
        primary_end,
        total_len: expected_offset,
    })
}

/// Parse the primary JPEG part's `c2pa.hash.data.part*` superbox content bytes into an
/// [`AssetBinding`] restricted to `[0, primary_end)`, enforcing SHA-256.
pub fn parse_data_hash_part_assertion(
    superbox_content: &[u8],
    expected_label: &str,
    primary_end: usize,
    default_alg: &str,
) -> Result<AssetBinding, C2paError> {
    let (label, cbor_bytes) = parse_assertion_superbox_content(superbox_content)?;
    if label.as_deref() != Some(expected_label) {
        return Err(C2paError::InvalidAssertion(format!(
            "expected part assertion label {expected_label:?}, found {label:?}"
        )));
    }
    if !is_data_hash_part_label(expected_label) {
        return Err(C2paError::UnsupportedBinding(format!(
            "unsupported primary-part hash assertion label {expected_label:?}"
        )));
    }
    let binding = parse_data_hash_cbor(
        &cbor_bytes,
        expected_label,
        default_alg,
        Some(primary_end),
        HardBindingKind::MultiAssetPrimaryData,
    )?;
    if !matches!(binding.alg.to_ascii_lowercase().as_str(), "sha256" | "sha-256") {
        return Err(C2paError::UnsupportedBinding(format!(
            "c2pa.hash.multi-asset primary part uses unsupported hash algorithm {:?} (expected sha256)",
            binding.alg
        )));
    }
    if binding.hash.len() != 32 {
        return Err(C2paError::InvalidAssertion(format!(
            "sha256 digest in {expected_label} has {} bytes (expected 32)",
            binding.hash.len()
        )));
    }
    Ok(binding)
}

/// Parse a `c2pa.hash.boxes` superbox content payload for JPEG 1 and validate its marker entries.
pub fn parse_boxes_assertion(
    superbox_content: &[u8],
    default_alg: &str,
) -> Result<(AssetBinding, ParsedBoxHash), C2paError> {
    let (label, cbor_bytes) = parse_assertion_superbox_content(superbox_content)?;
    let Some(lbl) = label.as_deref() else {
        return Err(C2paError::InvalidAssertion(
            "c2pa.hash.boxes assertion superbox is missing jumd label".into(),
        ));
    };
    if let Some(reason) = unsupported_hash_label_reason(lbl) {
        return Err(C2paError::UnsupportedBinding(reason));
    }
    if !is_top_boxes_hash_label(lbl) {
        return Err(C2paError::InvalidAssertion(format!(
            "expected assertion label \"c2pa.hash.boxes\", found {lbl:?}"
        )));
    }

    let val = decode_cbor_value(&cbor_bytes)?;
    let map = val
        .as_map()
        .ok_or_else(|| C2paError::InvalidAssertion("c2pa.hash.boxes CBOR is not a map".into()))?;

    for pad_key in ["pad", "pad2"] {
        if let Some(p) = map_get_text(map, pad_key)
            && value_to_bytes_flexible(p).is_none()
        {
            return Err(C2paError::InvalidAssertion(format!(
                "c2pa.hash.boxes {pad_key} field is not a byte string or byte array"
            )));
        }
    }

    let inherited_alg = map_get_text(map, "alg")
        .map(|v| {
            v.as_text()
                .ok_or_else(|| C2paError::InvalidAssertion("c2pa.hash.boxes alg is not a string".into()))
        })
        .transpose()?
        .filter(|s| !s.is_empty())
        .unwrap_or(default_alg);

    let boxes_arr = map_get_text(map, "boxes")
        .and_then(Value::as_array)
        .ok_or_else(|| C2paError::InvalidAssertion("c2pa.hash.boxes missing boxes array".into()))?;
    if boxes_arr.is_empty() {
        return Err(C2paError::InvalidAssertion(
            "c2pa.hash.boxes boxes array is empty".into(),
        ));
    }

    let mut boxes = Vec::with_capacity(boxes_arr.len());
    let mut saw_primary_eoi = false;
    let mut c2pa_count = 0usize;
    let mut saw_dqt = false;
    let mut saw_dht = false;
    let mut saw_sof = false;
    let mut saw_sos = false;

    for (idx, item) in boxes_arr.iter().enumerate() {
        let bmap = item.as_map().ok_or_else(|| {
            C2paError::InvalidAssertion(format!("c2pa.hash.boxes boxes[{idx}] is not a map"))
        })?;

        for pad_key in ["pad", "pad2"] {
            if let Some(p) = map_get_text(bmap, pad_key)
                && value_to_bytes_flexible(p).is_none()
            {
                return Err(C2paError::InvalidAssertion(format!(
                    "c2pa.hash.boxes boxes[{idx}].{pad_key} is not a byte string or byte array"
                )));
            }
        }

        let names_arr = map_get_text(bmap, "names")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                C2paError::InvalidAssertion(format!("c2pa.hash.boxes boxes[{idx}] missing names array"))
            })?;
        if names_arr.is_empty() {
            return Err(C2paError::InvalidAssertion(format!(
                "c2pa.hash.boxes boxes[{idx}].names is empty"
            )));
        }
        let mut names = Vec::with_capacity(names_arr.len());
        for nval in names_arr {
            let s = nval.as_text().ok_or_else(|| {
                C2paError::InvalidAssertion(format!(
                    "c2pa.hash.boxes boxes[{idx}].names entry is not a string"
                ))
            })?;
            if !is_jpeg_box_name(s) {
                return Err(C2paError::UnsupportedBinding(format!(
                    "c2pa.hash.boxes boxes[{idx}] uses non-JPEG box name {s:?}"
                )));
            }
            names.push(s.to_string());
        }

        if names.iter().any(|n| n == "c2pa.after")
            && (!saw_primary_eoi || idx + 1 != boxes_arr.len() || names.len() != 1) {
                return Err(C2paError::InvalidAssertion(
                    "c2pa.hash.boxes \"c2pa.after\" must appear alone as the final box after primary EOI".into(),
                ));
            }

        let alg = map_get_text(bmap, "alg")
            .map(|v| {
                v.as_text().ok_or_else(|| {
                    C2paError::InvalidAssertion(format!(
                        "c2pa.hash.boxes boxes[{idx}].alg is not a string"
                    ))
                })
            })
            .transpose()?
            .filter(|s| !s.is_empty())
            .unwrap_or(inherited_alg)
            .to_string();

        let excluded_flag = match map_get_text(bmap, "excluded") {
            None => false,
            Some(v) => v.as_bool().ok_or_else(|| {
                C2paError::InvalidAssertion(format!(
                    "c2pa.hash.boxes boxes[{idx}].excluded is not a boolean"
                ))
            })?,
        };

        let hash = map_get_text(bmap, "hash")
            .and_then(value_to_bytes_flexible)
            .unwrap_or_default();

        let is_c2pa = names.iter().any(|n| n == "C2PA");
        let excluded = if is_c2pa {
            if names.len() != 1 {
                return Err(C2paError::InvalidAssertion(format!(
                    "c2pa.hash.boxes boxes[{idx}] cannot combine \"C2PA\" with other segments ({names:?})"
                )));
            }
            if saw_primary_eoi {
                return Err(C2paError::InvalidAssertion(
                    "c2pa.hash.boxes \"C2PA\" box cannot appear after primary EOI".into(),
                ));
            }
            if !excluded_flag && hash.as_slice() != [0x00] && !hash.is_empty() {
                return Err(C2paError::InvalidAssertion(
                    "c2pa.hash.boxes \"C2PA\" manifest box must be excluded (hash=[0] or excluded=true)".into(),
                ));
            }
            c2pa_count += 1;
            true
        } else if excluded_flag || hash.as_slice() == [0x00] {
            if names.iter().any(|n| is_decoding_box_name(n)) {
                return Err(C2paError::InvalidAssertion(format!(
                    "c2pa.hash.boxes boxes[{idx}] ({names:?}) excludes a required JPEG decoding/framing marker"
                )));
            }
            if !saw_primary_eoi {
                return Err(C2paError::UnsupportedBinding(format!(
                    "c2pa.hash.boxes boxes[{idx}] ({names:?}) excludes whole non-manifest segment headers in primary JPEG"
                )));
            }
            true
        } else {
            false
        };

        if !excluded {
            if !matches!(alg.to_ascii_lowercase().as_str(), "sha256" | "sha-256") {
                return Err(C2paError::UnsupportedBinding(format!(
                    "c2pa.hash.boxes boxes[{idx}] uses unsupported hash algorithm {alg:?} (expected sha256)"
                )));
            }
            if hash.len() != 32 {
                return Err(C2paError::InvalidAssertion(format!(
                    "c2pa.hash.boxes boxes[{idx}] sha256 digest has {} bytes (expected 32)",
                    hash.len()
                )));
            }
        }

        let mut exclusions = Vec::new();
        if let Some(excl_val) = map_get_text(bmap, "exclusions") {
            if excluded {
                return Err(C2paError::InvalidAssertion(format!(
                    "c2pa.hash.boxes boxes[{idx}] carries both excluded=true and inner exclusions"
                )));
            }
            let arr = excl_val.as_array().ok_or_else(|| {
                C2paError::InvalidAssertion(format!(
                    "c2pa.hash.boxes boxes[{idx}].exclusions is not an array"
                ))
            })?;
            for entry in arr {
                let emap = entry.as_map().ok_or_else(|| {
                    C2paError::InvalidAssertion("box exclusion entry is not a map".into())
                })?;
                let start = value_to_usize(
                    map_get_text(emap, "start")
                        .ok_or_else(|| C2paError::InvalidAssertion("box exclusion missing start".into()))?,
                    "boxes[].exclusions[].start",
                )?;
                let length = value_to_usize(
                    map_get_text(emap, "length")
                        .ok_or_else(|| C2paError::InvalidAssertion("box exclusion missing length".into()))?,
                    "boxes[].exclusions[].length",
                )?;
                if length == 0 {
                    return Err(C2paError::InvalidAssertion(
                        "box exclusion length must be non-zero".into(),
                    ));
                }
                let _ = start
                    .checked_add(length)
                    .ok_or_else(|| C2paError::InvalidAssertion("box exclusion start+length overflows".into()))?;
                let box_index = match map_get_text(emap, "boxIndex") {
                    None => None,
                    Some(v) => {
                        let bi = value_to_usize(v, "boxes[].exclusions[].boxIndex")?;
                        if bi >= names.len() {
                            return Err(C2paError::InvalidAssertion(format!(
                                "c2pa.hash.boxes boxes[{idx}] exclusion boxIndex {bi} >= names.len() {}",
                                names.len()
                            )));
                        }
                        if is_decoding_box_name(&names[bi]) {
                            return Err(C2paError::InvalidAssertion(format!(
                                "c2pa.hash.boxes boxes[{idx}] exclusion targets decoding marker {:?}",
                                names[bi]
                            )));
                        }
                        Some(bi)
                    }
                };
                if names.iter().any(|n| n == "c2pa.after") {
                    return Err(C2paError::InvalidAssertion(format!(
                        "c2pa.hash.boxes boxes[{idx}] (\"c2pa.after\") cannot carry byte exclusions"
                    )));
                }
                if box_index.is_none() && names.iter().all(|n| is_decoding_box_name(n)) {
                    return Err(C2paError::InvalidAssertion(format!(
                        "c2pa.hash.boxes boxes[{idx}] ({names:?}) cannot carry byte exclusions"
                    )));
                }
                exclusions.push(BoxExclusion {
                    start,
                    length,
                    box_index,
                });
            }
        }

        if !saw_primary_eoi {
            if idx == 0 && names[0] != "SOI" {
                return Err(C2paError::InvalidAssertion(format!(
                    "c2pa.hash.boxes first box must start with \"SOI\", found {:?}",
                    names[0]
                )));
            }
            for (ni, n) in names.iter().enumerate() {
                if n == "SOI" && !(idx == 0 && ni == 0) {
                    return Err(C2paError::InvalidAssertion(
                        "c2pa.hash.boxes contains duplicate \"SOI\" before primary \"EOI\"".into(),
                    ));
                }
                if n == "DQT" {
                    saw_dqt = true;
                } else if n == "DHT" {
                    saw_dht = true;
                } else if n.starts_with("SOF") {
                    saw_sof = true;
                } else if n == "SOS" {
                    if saw_sos {
                        return Err(C2paError::UnsupportedBinding(
                            "c2pa.hash.boxes primary JPEG contains multiple SOS scans".into(),
                        ));
                    }
                    saw_sos = true;
                } else if n == "EOI" {
                    if !saw_sos {
                        return Err(C2paError::InvalidAssertion(
                            "c2pa.hash.boxes primary \"EOI\" appears before \"SOS\"".into(),
                        ));
                    }
                    if ni + 1 != names.len() {
                        return Err(C2paError::InvalidAssertion(format!(
                            "c2pa.hash.boxes primary \"EOI\" must end its box entry, found {names:?}"
                        )));
                    }
                    saw_primary_eoi = true;
                } else if saw_sos && !n.starts_with("RST") {
                    return Err(C2paError::InvalidAssertion(format!(
                        "c2pa.hash.boxes unexpected marker {n:?} between \"SOS\" and \"EOI\""
                    )));
                }
            }
        }

        boxes.push(BoxHashEntry {
            names,
            alg,
            hash,
            excluded,
            exclusions,
        });
    }

    if !saw_primary_eoi {
        return Err(C2paError::InvalidAssertion(
            "c2pa.hash.boxes does not reach primary JPEG \"EOI\"".into(),
        ));
    }
    if c2pa_count != 1 {
        return Err(C2paError::InvalidAssertion(format!(
            "c2pa.hash.boxes primary JPEG must contain exactly one \"C2PA\" box, found {c2pa_count}"
        )));
    }
    if !saw_dqt || !saw_dht || !saw_sof || !saw_sos {
        return Err(C2paError::InvalidAssertion(
            "c2pa.hash.boxes primary JPEG is missing required DQT/DHT/SOF/SOS markers".into(),
        ));
    }

    let parsed = ParsedBoxHash { boxes };
    let binding = AssetBinding {
        kind: HardBindingKind::Boxes,
        alg: "sha256".into(),
        hash: Vec::new(),
        exclusions: Vec::new(),
        covered_len: None,
        boxes: Some(parsed.clone()),
    };
    Ok((binding, parsed))
}

/// Parse the `c2pa.hash.data` superbox content bytes into an [`AssetBinding`].
pub fn parse_hard_binding(
    superbox_content: &[u8],
    default_alg: &str,
) -> Result<AssetBinding, C2paError> {
    let (label, cbor_bytes) = parse_assertion_superbox_content(superbox_content)?;
    if let Some(lbl) = label.as_deref()
        && let Some(reason) = unsupported_hash_label_reason(lbl)
    {
        return Err(C2paError::UnsupportedBinding(reason));
    }
    if label.as_deref() == Some("c2pa.hash.multi-asset") {
        return Err(C2paError::InvalidAssertion(
            "c2pa.hash.multi-asset requires a nested part_binding_assertion (use parse_public_claim_binding)".into(),
        ));
    }
    if label.as_deref().is_some_and(is_top_boxes_hash_label) {
        return parse_boxes_assertion(superbox_content, default_alg).map(|(b, _)| b);
    }
    if label.as_deref() != Some("c2pa.hash.data") {
        return Err(C2paError::InvalidAssertion(format!(
            "expected assertion label \"c2pa.hash.data\", found {label:?}"
        )));
    }
    parse_data_hash_cbor(
        &cbor_bytes,
        "c2pa.hash.data",
        default_alg,
        None,
        HardBindingKind::Data,
    )
}

/// Parse the hard-binding assertion(s) stored in a [`PublicClaim`] into an [`AssetBinding`],
/// handling direct `c2pa.hash.data`, primary-part `c2pa.hash.multi-asset`, and `c2pa.hash.boxes`.
pub fn parse_public_claim_binding(
    public_claim: &PublicClaim,
    default_alg: &str,
) -> Result<(AssetBinding, Option<ParsedMultiAsset>), C2paError> {
    let (label, _) = parse_assertion_superbox_content(&public_claim.hard_binding_assertion)?;
    if label.as_deref() == Some("c2pa.hash.multi-asset") {
        let part_bytes = public_claim
            .part_binding_assertion
            .as_ref()
            .ok_or(C2paError::MissingComponent(
                "c2pa.hash.data.part assertion for c2pa.hash.multi-asset",
            ))?;
        let ma = parse_multi_asset_assertion(&public_claim.hard_binding_assertion, default_alg)?;
        let binding = parse_data_hash_part_assertion(
            part_bytes,
            &ma.primary().assertion_label,
            ma.primary_end,
            default_alg,
        )?;
        Ok((binding, Some(ma)))
    } else if label.as_deref().is_some_and(is_top_boxes_hash_label) {
        if public_claim.part_binding_assertion.is_some() {
            return Err(C2paError::InvalidAssertion(
                "unexpected part_binding_assertion present alongside c2pa.hash.boxes".into(),
            ));
        }
        let (binding, _) = parse_boxes_assertion(&public_claim.hard_binding_assertion, default_alg)?;
        Ok((binding, None))
    } else {
        if public_claim.part_binding_assertion.is_some() {
            return Err(C2paError::InvalidAssertion(
                "unexpected part_binding_assertion present alongside non-multi-asset hard binding"
                    .into(),
            ));
        }
        let binding = parse_hard_binding(&public_claim.hard_binding_assertion, default_alg)?;
        Ok((binding, None))
    }
}
