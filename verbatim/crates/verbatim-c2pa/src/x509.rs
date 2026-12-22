//! X.509 certificate chain verification, RFC 5280 BasicConstraints / KeyUsage / EKU checks,
//! PEM trust anchor loading, validity window checks, and certificate/CMS signature verification
//! (P-256, P-384, RSA PKCS#1 v1.5, and RSASSA-PSS).

use std::time::{SystemTime, UNIX_EPOCH};

use der::asn1::{ObjectIdentifier, OctetStringRef, UintRef};
use der::{DateTime, Decode, Encode, Reader, SliceReader, TagMode, TagNumber};
use p256::ecdsa::signature::Verifier as _;
use p256::ecdsa::signature::hazmat::PrehashVerifier as _;
use rsa::traits::PublicKeyParts as _;
use rsa::{BigUint, Pkcs1v15Sign, Pss, RsaPublicKey};
use sha2::{Digest, Sha256, Sha384, Sha512};
use spki::{AlgorithmIdentifierRef, DecodePublicKey};
use x509_cert::Certificate;
use x509_cert::certificate::Version;
use x509_cert::ext::pkix::{BasicConstraints, ExtendedKeyUsage, KeyUsage};
use x509_cert::time::Time;

use crate::error::C2paError;

// Signature and public-key algorithm OIDs.
pub(crate) const OID_RSA_ENCRYPTION: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.1");
pub(crate) const OID_ECDSA_WITH_SHA256: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.2.840.10045.4.3.2");
pub(crate) const OID_ECDSA_WITH_SHA384: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.2.840.10045.4.3.3");
pub(crate) const OID_ECDSA_WITH_SHA512: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.2.840.10045.4.3.4");
pub(crate) const OID_RSA_PKCS1_SHA256: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.11");
pub(crate) const OID_RSA_PKCS1_SHA384: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.12");
pub(crate) const OID_RSA_PKCS1_SHA512: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.13");
pub(crate) const OID_RSASSA_PSS: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.10");

// Curve and hash OIDs.
pub(crate) const OID_EC_PUBLIC_KEY: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.2.840.10045.2.1");
const OID_SECP256R1: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.10045.3.1.7");
const OID_SECP384R1: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.3.132.0.34");
pub(crate) const OID_SHA256: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.2.1");
pub(crate) const OID_SHA384: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.2.2");
pub(crate) const OID_SHA512: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.2.3");
const OID_MGF1: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.8");

// Standard X.509v3 extension OIDs (RFC 5280).
const OID_SUBJECT_KEY_IDENTIFIER: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("2.5.29.14");
const OID_KEY_USAGE: ObjectIdentifier = ObjectIdentifier::new_unwrap("2.5.29.15");
const OID_BASIC_CONSTRAINTS: ObjectIdentifier = ObjectIdentifier::new_unwrap("2.5.29.19");
const OID_EXT_KEY_USAGE: ObjectIdentifier = ObjectIdentifier::new_unwrap("2.5.29.37");
const OID_ANY_EXT_KEY_USAGE: ObjectIdentifier = ObjectIdentifier::new_unwrap("2.5.29.37.0");

// Extended Key Usage purpose OIDs (RFC 5280 / RFC 9336 / RFC 3161 / C2PA §14.4.1).
/// `id-kp-emailProtection` (`1.3.6.1.5.5.7.3.4`, C2PA v1 legacy claim-signing EKU).
pub const OID_KP_EMAIL_PROTECTION: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.3.6.1.5.5.7.3.4");
/// `id-kp-timeStamping` (`1.3.6.1.5.5.7.3.8`, RFC 3161 TSA signing EKU).
pub const OID_KP_TIME_STAMPING: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.3.6.1.5.5.7.3.8");
/// `id-kp-OCSPSigning` (`1.3.6.1.5.5.7.3.9`).
pub const OID_KP_OCSP_SIGNING: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.3.6.1.5.5.7.3.9");
/// `id-kp-documentSigning` (`1.3.6.1.5.5.7.3.36`, RFC 9336 / C2PA v2 claim-signing EKU).
pub const OID_KP_DOCUMENT_SIGNING: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.3.6.1.5.5.7.3.36");

/// Parse one or more X.509 certificates from a PEM byte slice.
pub fn load_trust_anchors_pem(pem: &[u8]) -> Result<Vec<Certificate>, C2paError> {
    if pem.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(Vec::new());
    }
    Certificate::load_pem_chain(pem)
        .map_err(|e| C2paError::InvalidTrustAnchor(format!("PEM parse failed: {e}")))
}

/// Convert an X.509 `Time` (UTCTime or GeneralizedTime) into a comparable `der::DateTime`.
pub fn x509_time_to_datetime(t: &Time) -> DateTime {
    match t {
        Time::UtcTime(u) => u.to_date_time(),
        Time::GeneralTime(g) => g.to_date_time(),
    }
}

/// Current UTC wall-clock time as a `der::DateTime`.
pub fn current_utc_datetime() -> Result<DateTime, C2paError> {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| C2paError::InvalidClaim(format!("system clock before UNIX_EPOCH: {e}")))?;
    // Truncate sub-second nanos because `der::DateTime` has 1-second resolution.
    DateTime::from_unix_duration(std::time::Duration::from_secs(dur.as_secs()))
        .map_err(|e| C2paError::InvalidClaim(format!("system clock out of ASN.1 DateTime range: {e}")))
}

/// Check that `check_time` lies within `cert`'s inclusive `[not_before, not_after]` window.
/// Returns `Ok((not_before, not_after))` when valid, or `Err((not_before, not_after))` otherwise.
pub fn check_cert_validity_at(
    cert: &Certificate,
    check_time: DateTime,
) -> Result<(DateTime, DateTime), (DateTime, DateTime)> {
    let not_before = x509_time_to_datetime(&cert.tbs_certificate.validity.not_before);
    let not_after = x509_time_to_datetime(&cert.tbs_certificate.validity.not_after);
    if check_time >= not_before && check_time <= not_after {
        Ok((not_before, not_after))
    } else {
        Err((not_before, not_after))
    }
}

/// Extract a certificate's `SubjectKeyIdentifier` (`2.5.29.14`) raw key-identifier bytes, if present.
pub(crate) fn extract_subject_key_identifier(cert: &Certificate) -> Option<Vec<u8>> {
    let exts = cert.tbs_certificate.extensions.as_ref()?;
    let ext = exts.iter().find(|e| e.extn_id == OID_SUBJECT_KEY_IDENTIFIER)?;
    OctetStringRef::from_der(ext.extn_value.as_bytes())
        .ok()
        .map(|os| os.as_bytes().to_vec())
}

struct ParsedExtensions {
    basic_constraints: Option<BasicConstraints>,
    key_usage: Option<KeyUsage>,
    ext_key_usage: Option<(bool, ExtendedKeyUsage)>,
}

/// Parse security-relevant X.509v3 extensions, rejecting duplicate extension OIDs, extensions in
/// non-v3 certificates, malformed extension DER, and any unrecognized `critical = TRUE` extension
/// (RFC 5280 §4.2).
fn parse_and_check_extensions(cert: &Certificate) -> Result<ParsedExtensions, String> {
    let Some(exts) = cert.tbs_certificate.extensions.as_ref() else {
        return Ok(ParsedExtensions {
            basic_constraints: None,
            key_usage: None,
            ext_key_usage: None,
        });
    };
    if cert.tbs_certificate.version != Version::V3 {
        return Err(format!(
            "certificate contains X.509v3 extensions but has version {:?}",
            cert.tbs_certificate.version
        ));
    }

    let mut seen_oids: Vec<ObjectIdentifier> = Vec::with_capacity(exts.len());
    let mut basic_constraints = None;
    let mut key_usage = None;
    let mut ext_key_usage = None;

    for ext in exts {
        if seen_oids.contains(&ext.extn_id) {
            return Err(format!(
                "certificate contains duplicate extension OID {}",
                ext.extn_id
            ));
        }
        seen_oids.push(ext.extn_id);

        if ext.extn_id == OID_BASIC_CONSTRAINTS {
            let bc = BasicConstraints::from_der(ext.extn_value.as_bytes())
                .map_err(|e| format!("malformed BasicConstraints extension: {e}"))?;
            basic_constraints = Some(bc);
        } else if ext.extn_id == OID_KEY_USAGE {
            let ku = KeyUsage::from_der(ext.extn_value.as_bytes())
                .map_err(|e| format!("malformed KeyUsage extension: {e}"))?;
            key_usage = Some(ku);
        } else if ext.extn_id == OID_EXT_KEY_USAGE {
            let eku = ExtendedKeyUsage::from_der(ext.extn_value.as_bytes())
                .map_err(|e| format!("malformed ExtendedKeyUsage extension: {e}"))?;
            if eku.0.is_empty() {
                return Err("ExtendedKeyUsage sequence must not be empty".into());
            }
            ext_key_usage = Some((ext.critical, eku));
        } else if ext.critical {
            return Err(format!(
                "unrecognized critical X.509 extension {}",
                ext.extn_id
            ));
        }
    }

    Ok(ParsedExtensions {
        basic_constraints,
        key_usage,
        ext_key_usage,
    })
}

/// Validate a non-leaf (CA / issuer) certificate per RFC 5280 §4.2.1.3, §4.2.1.9, §6.1.4(k)-(m):
/// - must be X.509 v3 with `BasicConstraints` `cA = TRUE`;
/// - if `pathLenConstraint` is set, `non_self_issued_icas_below <= pathLenConstraint`;
/// - must have `KeyUsage` asserting `keyCertSign`;
/// - must have no unrecognized critical extensions.
pub fn validate_ca_certificate(
    issuer: &Certificate,
    non_self_issued_icas_below: usize,
) -> Result<(), String> {
    let parsed = parse_and_check_extensions(issuer)?;
    let bc = parsed
        .basic_constraints
        .ok_or_else(|| "issuer certificate is missing BasicConstraints (cA=true required)".to_string())?;
    if !bc.ca {
        return Err("issuer certificate has BasicConstraints cA=false (end-entity cannot act as CA)".into());
    }
    if let Some(max_len) = bc.path_len_constraint
        && non_self_issued_icas_below > max_len as usize
    {
        return Err(format!(
            "issuer BasicConstraints pathLenConstraint ({max_len}) exceeded by {non_self_issued_icas_below} subordinate CA certificate(s)"
        ));
    }
    let ku = parsed
        .key_usage
        .ok_or_else(|| "issuer certificate is missing KeyUsage (keyCertSign required)".to_string())?;
    if !ku.key_cert_sign() {
        return Err("issuer certificate KeyUsage does not assert keyCertSign".into());
    }
    Ok(())
}

/// Validate a C2PA claim-signing leaf certificate per RFC 5280 and the C2PA trust model (§14.4.1):
/// - `BasicConstraints`, if present, must have `cA = FALSE`;
/// - `KeyUsage` must be present and assert `digitalSignature`;
/// - `ExtendedKeyUsage` must be present, must NOT contain `anyExtendedKeyUsage`, `timeStamping`,
///   or `OCSPSigning`, and must contain `id-kp-documentSigning` (`1.3.6.1.5.5.7.3.36`) or C2PA v1
///   `id-kp-emailProtection` (`1.3.6.1.5.5.7.3.4`);
/// - must have no unrecognized critical extensions.
pub fn validate_c2pa_leaf_certificate(leaf: &Certificate) -> Result<(), String> {
    validate_c2pa_leaf_certificate_with_options(leaf, false)
}

/// Validate a C2PA claim-signing leaf certificate, optionally permitting legacy/test leaf
/// certificates that omit `ExtendedKeyUsage` when `allow_missing_eku` is `true`.
pub fn validate_c2pa_leaf_certificate_with_options(
    leaf: &Certificate,
    allow_missing_eku: bool,
) -> Result<(), String> {
    let parsed = parse_and_check_extensions(leaf)?;
    if let Some(bc) = parsed.basic_constraints
        && bc.ca
    {
        return Err("leaf claim-signing certificate must not have BasicConstraints cA=true".into());
    }
    let ku = parsed
        .key_usage
        .ok_or_else(|| "leaf certificate is missing KeyUsage (digitalSignature required)".to_string())?;
    if !ku.digital_signature() {
        return Err("leaf certificate KeyUsage does not assert digitalSignature".into());
    }
    match parsed.ext_key_usage {
        Some((_, eku)) => {
            if eku.0.contains(&OID_ANY_EXT_KEY_USAGE) {
                return Err("leaf ExtendedKeyUsage must not contain anyExtendedKeyUsage".into());
            }
            if eku.0.contains(&OID_KP_TIME_STAMPING) || eku.0.contains(&OID_KP_OCSP_SIGNING) {
                return Err(
                    "leaf ExtendedKeyUsage contains forbidden timeStamping/OCSPSigning purpose"
                        .into(),
                );
            }
            let has_c2pa_eku = eku
                .0
                .iter()
                .any(|oid| *oid == OID_KP_DOCUMENT_SIGNING || *oid == OID_KP_EMAIL_PROTECTION);
            if !has_c2pa_eku {
                return Err(
                    "leaf ExtendedKeyUsage does not include C2PA documentSigning (1.3.6.1.5.5.7.3.36) or emailProtection (1.3.6.1.5.5.7.3.4)"
                        .into(),
                );
            }
        }
        None if !allow_missing_eku => {
            return Err(
                "leaf certificate is missing required ExtendedKeyUsage (C2PA documentSigning or emailProtection)"
                    .into(),
            );
        }
        None => {}
    }
    Ok(())
}

/// Validate an RFC 3161 Time Stamping Authority (TSA) leaf signing certificate per RFC 3161 §2.3:
/// - `BasicConstraints`, if present, must have `cA = FALSE`;
/// - `KeyUsage`, if present, must assert `digitalSignature` or `nonRepudiation`;
/// - `ExtendedKeyUsage` MUST be present, marked `critical = TRUE`, and contain ONLY
///   `id-kp-timeStamping` (`1.3.6.1.5.5.7.3.8`).
pub fn validate_tsa_leaf_certificate(tsa_leaf: &Certificate) -> Result<(), String> {
    let parsed = parse_and_check_extensions(tsa_leaf)?;
    if let Some(bc) = parsed.basic_constraints
        && bc.ca
    {
        return Err("TSA leaf certificate must not have BasicConstraints cA=true".into());
    }
    if let Some(ku) = parsed.key_usage
        && !ku.digital_signature()
        && !ku.non_repudiation()
    {
        return Err("TSA leaf certificate KeyUsage does not permit digital signatures".into());
    }
    let Some((critical, eku)) = parsed.ext_key_usage else {
        return Err("TSA leaf certificate is missing required critical ExtendedKeyUsage".into());
    };
    if !critical {
        return Err("TSA leaf ExtendedKeyUsage must be marked critical (RFC 3161 §2.3)".into());
    }
    if eku.0.as_slice() != [OID_KP_TIME_STAMPING] {
        return Err(
            "TSA leaf ExtendedKeyUsage must contain exclusively id-kp-timeStamping (1.3.6.1.5.5.7.3.8)"
                .into(),
        );
    }
    Ok(())
}

/// Count non-self-issued intermediate CA certificates strictly below `issuer_index` (`1..issuer_index`)
/// in a leaf-first chain `certs[0..=top]`.
pub(crate) fn count_subordinate_icas(certs: &[Certificate], issuer_index: usize) -> usize {
    certs
        .get(1..issuer_index)
        .unwrap_or(&[])
        .iter()
        .filter(|c| c.tbs_certificate.subject != c.tbs_certificate.issuer)
        .count()
}

/// Outcome of verifying one certificate's signature and issuer CA constraints under a candidate
/// issuer certificate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CertSigOutcome {
    Valid,
    Invalid(String),
    UnsupportedAlgorithm(String),
}

/// Check that `issuer` is an authorized CA certificate (`BasicConstraints cA=true`, `KeyUsage
/// keyCertSign`), that `child`'s issuer DN equals `issuer`'s subject DN, and that `child`'s
/// signature over its DER-encoded `TBSCertificate` verifies under `issuer`'s public key.
pub fn verify_cert_issued_by(child: &Certificate, issuer: &Certificate) -> CertSigOutcome {
    verify_cert_issued_by_with_depth(child, issuer, 0)
}

/// Like [`verify_cert_issued_by`], additionally enforcing `BasicConstraints.pathLenConstraint`
/// against `non_self_issued_icas_below` subordinate intermediate CAs below `issuer`.
pub fn verify_cert_issued_by_with_depth(
    child: &Certificate,
    issuer: &Certificate,
    non_self_issued_icas_below: usize,
) -> CertSigOutcome {
    if child.signature_algorithm != child.tbs_certificate.signature {
        return CertSigOutcome::Invalid(
            "certificate outer signatureAlgorithm does not match TBSCertificate.signature".into(),
        );
    }
    if child.tbs_certificate.issuer != issuer.tbs_certificate.subject {
        return CertSigOutcome::Invalid(format!(
            "issuer DN ({}) does not match parent subject DN ({})",
            child.tbs_certificate.issuer, issuer.tbs_certificate.subject
        ));
    }
    if let Err(reason) = validate_ca_certificate(issuer, non_self_issued_icas_below) {
        return CertSigOutcome::Invalid(reason);
    }
    if child.signature.unused_bits() != 0 {
        return CertSigOutcome::Invalid("certificate signature bitstring has unused bits".into());
    }
    let tbs_der = match child.tbs_certificate.to_der() {
        Ok(b) => b,
        Err(e) => return CertSigOutcome::Invalid(format!("TBSCertificate encode error: {e}")),
    };
    let alg = AlgorithmIdentifierRef {
        oid: child.signature_algorithm.oid,
        parameters: child
            .signature_algorithm
            .parameters
            .as_ref()
            .map(der::AnyRef::from),
    };
    verify_signed_bytes_with_cert(issuer, &alg, None, &tbs_der, child.signature.raw_bytes())
}

#[derive(Clone, Copy)]
pub(crate) enum HashKind {
    Sha256,
    Sha384,
    Sha512,
}

impl HashKind {
    pub(crate) fn from_oid(oid: ObjectIdentifier) -> Option<Self> {
        match oid {
            OID_SHA256 => Some(Self::Sha256),
            OID_SHA384 => Some(Self::Sha384),
            OID_SHA512 => Some(Self::Sha512),
            _ => None,
        }
    }

    pub(crate) fn digest(self, data: &[u8]) -> Vec<u8> {
        match self {
            Self::Sha256 => Sha256::digest(data).to_vec(),
            Self::Sha384 => Sha384::digest(data).to_vec(),
            Self::Sha512 => Sha512::digest(data).to_vec(),
        }
    }
}

/// Verify DER/PKCS#1/PSS signature `sig_bytes` over `signed_bytes` using `signer`'s public key.
/// `fallback_digest_oid` is used by CMS `SignerInfo` when `sig_alg.oid` specifies a bare key type
/// (`rsaEncryption` or `id-ecPublicKey`) alongside a separate `digestAlgorithm`.
pub(crate) fn verify_signed_bytes_with_cert(
    signer: &Certificate,
    sig_alg: &AlgorithmIdentifierRef<'_>,
    fallback_digest_oid: Option<ObjectIdentifier>,
    signed_bytes: &[u8],
    sig_bytes: &[u8],
) -> CertSigOutcome {
    let spki_der = match signer.tbs_certificate.subject_public_key_info.to_der() {
        Ok(b) => b,
        Err(e) => return CertSigOutcome::Invalid(format!("signer SPKI encode error: {e}")),
    };

    match sig_alg.oid {
        OID_ECDSA_WITH_SHA256 => {
            verify_ecdsa_cert_sig(&spki_der, signer, signed_bytes, sig_bytes, HashKind::Sha256)
        }
        OID_ECDSA_WITH_SHA384 => {
            verify_ecdsa_cert_sig(&spki_der, signer, signed_bytes, sig_bytes, HashKind::Sha384)
        }
        OID_ECDSA_WITH_SHA512 => {
            verify_ecdsa_cert_sig(&spki_der, signer, signed_bytes, sig_bytes, HashKind::Sha512)
        }
        OID_RSA_PKCS1_SHA256 => {
            verify_rsa_pkcs1_sig(&spki_der, signed_bytes, sig_bytes, HashKind::Sha256)
        }
        OID_RSA_PKCS1_SHA384 => {
            verify_rsa_pkcs1_sig(&spki_der, signed_bytes, sig_bytes, HashKind::Sha384)
        }
        OID_RSA_PKCS1_SHA512 => {
            verify_rsa_pkcs1_sig(&spki_der, signed_bytes, sig_bytes, HashKind::Sha512)
        }
        OID_RSASSA_PSS => {
            let params_der = sig_alg.parameters.as_ref().map(|p| p.to_der()).transpose();
            match params_der {
                Ok(p) => verify_rsa_pss_sig(&spki_der, signed_bytes, sig_bytes, p.as_deref()),
                Err(e) => {
                    CertSigOutcome::Invalid(format!("RSASSA-PSS parameters encode error: {e}"))
                }
            }
        }
        OID_RSA_ENCRYPTION => match fallback_digest_oid.and_then(HashKind::from_oid) {
            Some(hk) => verify_rsa_pkcs1_sig(&spki_der, signed_bytes, sig_bytes, hk),
            None => CertSigOutcome::UnsupportedAlgorithm(format!(
                "rsaEncryption with digest {:?}",
                fallback_digest_oid
            )),
        },
        OID_EC_PUBLIC_KEY => match fallback_digest_oid.and_then(HashKind::from_oid) {
            Some(hk) => verify_ecdsa_cert_sig(&spki_der, signer, signed_bytes, sig_bytes, hk),
            None => CertSigOutcome::UnsupportedAlgorithm(format!(
                "ecPublicKey with digest {:?}",
                fallback_digest_oid
            )),
        },
        other => CertSigOutcome::UnsupportedAlgorithm(other.to_string()),
    }
}

fn issuer_ec_curve(issuer: &Certificate) -> Option<ObjectIdentifier> {
    let spki = &issuer.tbs_certificate.subject_public_key_info;
    if spki.algorithm.oid != OID_EC_PUBLIC_KEY {
        return None;
    }
    spki.algorithm
        .parameters
        .as_ref()
        .and_then(|p| p.decode_as::<ObjectIdentifier>().ok())
}

fn verify_ecdsa_cert_sig(
    spki_der: &[u8],
    issuer: &Certificate,
    tbs_der: &[u8],
    sig_der: &[u8],
    hash: HashKind,
) -> CertSigOutcome {
    let Some(curve) = issuer_ec_curve(issuer) else {
        return CertSigOutcome::Invalid("issuer key is not an EC key for ECDSA signature".into());
    };
    match curve {
        OID_SECP256R1 => {
            let Ok(vk) = p256::ecdsa::VerifyingKey::from_public_key_der(spki_der) else {
                return CertSigOutcome::Invalid("failed to decode issuer P-256 public key".into());
            };
            let Ok(sig) = p256::ecdsa::Signature::from_der(sig_der) else {
                return CertSigOutcome::Invalid("malformed DER ECDSA P-256 signature".into());
            };
            let res = match hash {
                HashKind::Sha256 => vk.verify(tbs_der, &sig),
                HashKind::Sha384 => vk.verify_prehash(&Sha384::digest(tbs_der), &sig),
                HashKind::Sha512 => vk.verify_prehash(&Sha512::digest(tbs_der), &sig),
            };
            match res {
                Ok(()) => CertSigOutcome::Valid,
                Err(_) => CertSigOutcome::Invalid("ECDSA P-256 certificate signature invalid".into()),
            }
        }
        OID_SECP384R1 => {
            let Ok(vk) = p384::ecdsa::VerifyingKey::from_public_key_der(spki_der) else {
                return CertSigOutcome::Invalid("failed to decode issuer P-384 public key".into());
            };
            let Ok(sig) = p384::ecdsa::Signature::from_der(sig_der) else {
                return CertSigOutcome::Invalid("malformed DER ECDSA P-384 signature".into());
            };
            let res = match hash {
                HashKind::Sha384 => vk.verify(tbs_der, &sig),
                HashKind::Sha256 => vk.verify_prehash(&Sha256::digest(tbs_der), &sig),
                HashKind::Sha512 => vk.verify_prehash(&Sha512::digest(tbs_der), &sig),
            };
            match res {
                Ok(()) => CertSigOutcome::Valid,
                Err(_) => CertSigOutcome::Invalid("ECDSA P-384 certificate signature invalid".into()),
            }
        }
        other => CertSigOutcome::UnsupportedAlgorithm(format!("EC curve {other}")),
    }
}

/// Maximum `saltLength` accepted in DER `RSASSA-PSS-params` (`512` bytes, bounding up to RSA-4096).
pub const MAX_RSA_PSS_SALT_LEN: usize = 512;

fn verify_rsa_pkcs1_sig(
    spki_der: &[u8],
    tbs_der: &[u8],
    sig: &[u8],
    hash: HashKind,
) -> CertSigOutcome {
    let Ok(pk) = RsaPublicKey::from_public_key_der(spki_der) else {
        return CertSigOutcome::Invalid("failed to decode issuer RSA public key".into());
    };
    if sig.len() != pk.size() || BigUint::from_bytes_be(sig) >= *pk.n() {
        return CertSigOutcome::Invalid(
            "RSA PKCS#1 v1.5 signature representative out of canonical range".into(),
        );
    }
    let res = match hash {
        HashKind::Sha256 => pk.verify(Pkcs1v15Sign::new::<Sha256>(), &Sha256::digest(tbs_der), sig),
        HashKind::Sha384 => pk.verify(Pkcs1v15Sign::new::<Sha384>(), &Sha384::digest(tbs_der), sig),
        HashKind::Sha512 => pk.verify(Pkcs1v15Sign::new::<Sha512>(), &Sha512::digest(tbs_der), sig),
    };
    match res {
        Ok(()) => CertSigOutcome::Valid,
        Err(_) => CertSigOutcome::Invalid("RSA PKCS#1 v1.5 certificate signature invalid".into()),
    }
}

/// Parsed subset of RFC 4055 `RSASSA-PSS-params`.
struct PssParams {
    hash_oid: ObjectIdentifier,
    mgf_hash_oid: ObjectIdentifier,
    salt_len: usize,
}

fn parse_pss_params(params_der: Option<&[u8]>) -> Result<PssParams, String> {
    // RFC 4055 defaults are SHA-1 / MGF1-SHA1 / saltLength 20.
    let mut hash_oid = ObjectIdentifier::new_unwrap("1.3.14.3.2.26"); // SHA-1
    let mut mgf_hash_oid = hash_oid;
    let mut salt_len: usize = 20;

    let Some(bytes) = params_der else {
        return Ok(PssParams {
            hash_oid,
            mgf_hash_oid,
            salt_len,
        });
    };

    let mut reader = SliceReader::new(bytes).map_err(|e| format!("PSS params reader: {e}"))?;
    reader
        .sequence(|seq| {
            // [0] hashAlgorithm AlgorithmIdentifier OPTIONAL
            if let Some(alg) = seq
                .context_specific::<AlgorithmIdentifierRef<'_>>(TagNumber::N0, TagMode::Explicit)?
            {
                hash_oid = alg.oid;
            }
            // [1] maskGenAlgorithm AlgorithmIdentifier OPTIONAL
            if let Some(mgf) = seq
                .context_specific::<AlgorithmIdentifierRef<'_>>(TagNumber::N1, TagMode::Explicit)?
            {
                if mgf.oid != OID_MGF1 {
                    return Err(der::Error::new(
                        der::ErrorKind::Value {
                            tag: der::Tag::ObjectIdentifier,
                        },
                        seq.position(),
                    ));
                }
                let inner = mgf
                    .parameters
                    .ok_or_else(|| der::Error::new(der::ErrorKind::Failed, seq.position()))?
                    .decode_as::<AlgorithmIdentifierRef<'_>>()?;
                mgf_hash_oid = inner.oid;
            }
            // [2] saltLength INTEGER OPTIONAL
            if let Some(salt_u) =
                seq.context_specific::<UintRef<'_>>(TagNumber::N2, TagMode::Explicit)?
            {
                let mut v = 0usize;
                for &b in salt_u.as_bytes() {
                    v = v
                        .checked_shl(8)
                        .and_then(|x| x.checked_add(b as usize))
                        .ok_or_else(|| der::Error::new(der::ErrorKind::Overflow, seq.position()))?;
                    if v > MAX_RSA_PSS_SALT_LEN {
                        return Err(der::Error::new(der::ErrorKind::Overflow, seq.position()));
                    }
                }
                salt_len = v;
            }
            // [3] trailerField INTEGER OPTIONAL (must be 1 if present)
            if let Some(tr) =
                seq.context_specific::<UintRef<'_>>(TagNumber::N3, TagMode::Explicit)?
                && tr.as_bytes() != [1u8] {
                    return Err(der::Error::new(
                        der::ErrorKind::Value {
                            tag: der::Tag::Integer,
                        },
                        seq.position(),
                    ));
                }
            Ok(())
        })
        .map_err(|e| format!("invalid RSASSA-PSS-params: {e}"))?;

    Ok(PssParams {
        hash_oid,
        mgf_hash_oid,
        salt_len,
    })
}

fn verify_rsa_pss_sig(
    spki_der: &[u8],
    tbs_der: &[u8],
    sig: &[u8],
    params_der: Option<&[u8]>,
) -> CertSigOutcome {
    let params = match parse_pss_params(params_der) {
        Ok(p) => p,
        Err(e) => return CertSigOutcome::Invalid(e),
    };
    if params.hash_oid != params.mgf_hash_oid {
        return CertSigOutcome::UnsupportedAlgorithm(format!(
            "RSASSA-PSS mismatched hash {} and MGF1 hash {}",
            params.hash_oid, params.mgf_hash_oid
        ));
    }
    let h_len = match params.hash_oid {
        OID_SHA256 => 32usize,
        OID_SHA384 => 48usize,
        OID_SHA512 => 64usize,
        other => {
            return CertSigOutcome::UnsupportedAlgorithm(format!("RSASSA-PSS hash {other}"));
        }
    };
    let Ok(pk) = RsaPublicKey::from_public_key_der(spki_der) else {
        return CertSigOutcome::Invalid("failed to decode issuer RSA public key".into());
    };
    let em_bits = pk.n().bits().saturating_sub(1);
    let em_len = em_bits.div_ceil(8);
    let Some(min_em_len) = h_len
        .checked_add(params.salt_len)
        .and_then(|x| x.checked_add(2))
    else {
        return CertSigOutcome::Invalid("RSASSA-PSS saltLength overflows encoded message length".into());
    };
    if em_len < min_em_len {
        return CertSigOutcome::Invalid(format!(
            "RSASSA-PSS saltLength {} exceeds key capacity (emLen={em_len}, hLen={h_len})",
            params.salt_len
        ));
    }
    if sig.len() != pk.size() || BigUint::from_bytes_be(sig) >= *pk.n() {
        return CertSigOutcome::Invalid(
            "RSASSA-PSS signature representative out of canonical range".into(),
        );
    }
    let res = match params.hash_oid {
        OID_SHA256 => pk.verify(
            Pss::new_with_salt::<Sha256>(params.salt_len),
            &Sha256::digest(tbs_der),
            sig,
        ),
        OID_SHA384 => pk.verify(
            Pss::new_with_salt::<Sha384>(params.salt_len),
            &Sha384::digest(tbs_der),
            sig,
        ),
        OID_SHA512 => pk.verify(
            Pss::new_with_salt::<Sha512>(params.salt_len),
            &Sha512::digest(tbs_der),
            sig,
        ),
        _ => unreachable!(),
    };
    match res {
        Ok(()) => CertSigOutcome::Valid,
        Err(_) => CertSigOutcome::Invalid("RSASSA-PSS certificate signature invalid".into()),
    }
}
