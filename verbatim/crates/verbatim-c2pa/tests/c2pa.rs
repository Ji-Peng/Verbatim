//! Integration tests for `verbatim-c2pa`:
//! - Real camera corpus verification (Google Pixel 10, Nikon Z 9, Truepic Lens), skipped
//!   gracefully when the corpus directory is absent.
//! - Negative tampering tests (claim, assertion, signature, exclusions, mismatched claim
//!   assertion hash, unsupported COSE algorithm, broken cert chain, expired leaf).
//! - Clean "no manifest" reporting on a synthetic JPEG without C2PA metadata.
//! - Minimal test-only C2PA v2 manifest builder (self-signed P-256 test cert generated at test
//!   time) exercising the full flow `prove-edit` -> `extract-claim` -> `verify-provenance`
//!   in both clear and zero-knowledge modes, plus cross-file claim rejection.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;
use std::sync::OnceLock;

use ciborium::Value;
use der::asn1::{BitString, ObjectIdentifier, UtcTime};
use der::pem::LineEnding;
use der::{DateTime, Decode, Encode, EncodePem};
use p256::ecdsa::signature::Signer as _;
use p256::ecdsa::{DerSignature, Signature as P256Sig, SigningKey};
use sha2::{Digest, Sha256};
use spki::{AlgorithmIdentifierOwned, EncodePublicKey, SubjectPublicKeyInfoOwned};
use verbatim_c2pa::cose::{encode_sig_structure, encode_sigtst_structure, encode_sigtst2_structure};
use verbatim_c2pa::jumbf::{
    UUID_ASSERTION_STORE, UUID_CBOR, UUID_CLAIM, UUID_MANIFEST_STORE, UUID_SIGNATURE,
    UUID_STANDARD_MANIFEST,
};
use verbatim_c2pa::{
    AssertionHashStatus, C2paError, ChainStatus, ClaimVerifyOptions, ClaimVersion, CoseAlgorithm,
    HardBindingKind, OID_KP_DOCUMENT_SIGNING, OID_KP_EMAIL_PROTECTION, OID_KP_TIME_STAMPING,
    ProvenanceError, ProvenanceOutcome, PublicClaim, SignatureStatus, TimeStatus,
    TrustAnchorStatus, VerifyOptions, compute_asset_hash, compute_binding_hash,
    load_trust_anchors_pem, verify_jpeg_box_hashes, verify_provenance,
    verify_provenance_with_options, verify_public_claim, verify_public_claim_with_options,
};
use verbatim_jpeg::{
    CropRect, Edit, EditStatement, ProofMode, PublicHeader, ResizeFilter, StatementFile,
    prove_edit_boxes_mode, prove_edit_mode, prove_edit_mode_covered,
};
use x509_cert::Certificate;
use x509_cert::certificate::{TbsCertificate, Version};
use x509_cert::ext::{AsExtension as _, Extension};
use x509_cert::ext::pkix::{BasicConstraints, ExtendedKeyUsage, KeyUsage, KeyUsages};
use x509_cert::name::Name;
use x509_cert::serial_number::SerialNumber;
use x509_cert::time::{Time, Validity};

const OID_ECDSA_WITH_SHA256: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.10045.4.3.2");

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn corpus_dir() -> PathBuf {
    std::env::var("CORPUS_DIR")
        .or_else(|_| std::env::var("VERBATIM_CORPUS_DIR"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../corpus/real"))
}

fn cbor_encode(v: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    ciborium::into_writer(v, &mut out).expect("CBOR encode");
    out
}

// --- Minimal test-only X.509 & C2PA v2 manifest builder ---

struct TestCert {
    signing_key: SigningKey,
    cert_der: Vec<u8>,
    cert_pem: String,
}

fn make_p256_cert_with_exts(
    key_seed: u8,
    subject_dn: &str,
    issuer_dn: &str,
    issuer_key: Option<&SigningKey>,
    not_before: DateTime,
    not_after: DateTime,
    extensions: Option<Vec<Extension>>,
) -> TestCert {
    // Deterministic valid P-256 scalar derived from SHA-256(seed) at test time.
    let mut scalar = [0u8; 32];
    scalar.copy_from_slice(&Sha256::digest([b"verbatim-c2pa-test-key".as_slice(), &[key_seed]].concat()));
    let signing_key = SigningKey::from_slice(&scalar).expect("valid P-256 scalar");
    let verifying_key = *signing_key.verifying_key();
    let spki_doc = verifying_key
        .to_public_key_der()
        .expect("SPKI DER encode");
    let spki = SubjectPublicKeyInfoOwned::from_der(spki_doc.as_bytes()).expect("SPKI decode");

    let sig_alg = AlgorithmIdentifierOwned {
        oid: OID_ECDSA_WITH_SHA256,
        parameters: None,
    };
    let tbs = TbsCertificate {
        version: Version::V3,
        serial_number: SerialNumber::from(1000u32 + key_seed as u32),
        signature: sig_alg.clone(),
        issuer: Name::from_str(issuer_dn).expect("issuer DN"),
        validity: Validity {
            not_before: Time::UtcTime(UtcTime::from_date_time(not_before).expect("not_before")),
            not_after: Time::UtcTime(UtcTime::from_date_time(not_after).expect("not_after")),
        },
        subject: Name::from_str(subject_dn).expect("subject DN"),
        subject_public_key_info: spki,
        issuer_unique_id: None,
        subject_unique_id: None,
        extensions,
    };

    let tbs_der = tbs.to_der().expect("TBS DER");
    let signer = issuer_key.unwrap_or(&signing_key);
    let der_sig: DerSignature = signer.sign(&tbs_der);
    let cert = Certificate {
        tbs_certificate: tbs,
        signature_algorithm: sig_alg,
        signature: BitString::from_bytes(der_sig.as_bytes()).expect("sig bitstring"),
    };
    let cert_der = cert.to_der().expect("cert DER");
    let cert_pem = cert.to_pem(LineEnding::LF).expect("cert PEM");
    TestCert {
        signing_key,
        cert_der,
        cert_pem,
    }
}

fn make_p256_cert(
    key_seed: u8,
    subject_dn: &str,
    issuer_dn: &str,
    issuer_key: Option<&SigningKey>,
    not_before: DateTime,
    not_after: DateTime,
) -> TestCert {
    let subj = Name::from_str(subject_dn).expect("subject DN");
    let exts = vec![
        BasicConstraints {
            ca: false,
            path_len_constraint: None,
        }
        .to_extension(&subj, &[])
        .expect("leaf BasicConstraints"),
        KeyUsage(KeyUsages::DigitalSignature.into())
            .to_extension(&subj, &[])
            .expect("leaf KeyUsage"),
        ExtendedKeyUsage(vec![OID_KP_DOCUMENT_SIGNING])
            .to_extension(&subj, &[])
            .expect("leaf EKU"),
    ];
    make_p256_cert_with_exts(
        key_seed,
        subject_dn,
        issuer_dn,
        issuer_key,
        not_before,
        not_after,
        Some(exts),
    )
}

fn make_p256_ca_cert(
    key_seed: u8,
    subject_dn: &str,
    issuer_dn: &str,
    issuer_key: Option<&SigningKey>,
    not_before: DateTime,
    not_after: DateTime,
    path_len_constraint: Option<u8>,
) -> TestCert {
    let subj = Name::from_str(subject_dn).expect("CA subject DN");
    let exts = vec![
        BasicConstraints {
            ca: true,
            path_len_constraint,
        }
        .to_extension(&subj, &[])
        .expect("CA BasicConstraints"),
        KeyUsage(KeyUsages::KeyCertSign | KeyUsages::CRLSign)
            .to_extension(&subj, &[])
            .expect("CA KeyUsage"),
    ];
    make_p256_cert_with_exts(
        key_seed,
        subject_dn,
        issuer_dn,
        issuer_key,
        not_before,
        not_after,
        Some(exts),
    )
}

fn make_box(box_type: [u8; 4], body: &[u8]) -> Vec<u8> {
    let total = (8 + body.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(&box_type);
    out.extend_from_slice(body);
    out
}

fn make_jumd(uuid: [u8; 16], label: &str) -> Vec<u8> {
    let mut body = Vec::with_capacity(17 + label.len() + 1);
    body.extend_from_slice(&uuid);
    body.push(0x03); // requestable + label present
    body.extend_from_slice(label.as_bytes());
    body.push(0x00);
    make_box(*b"jumd", &body)
}

fn make_jumb(uuid: [u8; 16], label: &str, children: &[Vec<u8>]) -> Vec<u8> {
    let mut body = make_jumd(uuid, label);
    for c in children {
        body.extend_from_slice(c);
    }
    make_box(*b"jumb", &body)
}

fn make_jumb_body(uuid: [u8; 16], label: &str, children: &[Vec<u8>]) -> Vec<u8> {
    let mut body = make_jumd(uuid, label);
    for c in children {
        body.extend_from_slice(c);
    }
    body
}

/// Wrap a raw JUMBF manifest store box into one or more JPEG APP11 (`FF EB`) segments.
fn wrap_app11(jumb_box: &[u8], en: u16, max_chunk: usize) -> Vec<u8> {
    assert!(jumb_box.len() >= 8);
    assert!(max_chunk > 16);
    let hdr = &jumb_box[0..8];
    let mut out = Vec::new();
    let mut off = 0usize;
    let mut z = 1u32;
    while off < jumb_box.len() {
        let payload_chunk = if z == 1 {
            let take = max_chunk.min(jumb_box.len());
            off = take;
            jumb_box[0..take].to_vec()
        } else {
            let body_max = max_chunk - 8;
            let take = body_max.min(jumb_box.len() - off);
            let mut v = Vec::with_capacity(8 + take);
            v.extend_from_slice(hdr);
            v.extend_from_slice(&jumb_box[off..off + take]);
            off += take;
            v
        };
        let seg_len = (2 + 2 + 2 + 4 + payload_chunk.len()) as u16;
        out.extend_from_slice(&[0xFF, 0xEB]);
        out.extend_from_slice(&seg_len.to_be_bytes());
        out.extend_from_slice(b"JP");
        out.extend_from_slice(&en.to_be_bytes());
        out.extend_from_slice(&z.to_be_bytes());
        out.extend_from_slice(&payload_chunk);
        z += 1;
    }
    out
}

fn build_c2pa_v2_manifest_box(
    manifest_label: &str,
    instance_id: &str,
    signer: &SigningKey,
    x5chain_der: &[Vec<u8>],
    exclusions: &[(usize, usize)],
    asset_hash: &[u8; 32],
    override_assertion_hash: Option<[u8; 32]>,
    override_cose_alg: Option<i128>,
) -> Vec<u8> {
    // 1. Hard-binding assertion c2pa.hash.data (CBOR map inside cbor box inside jumb superbox).
    let excl_vals: Vec<Value> = exclusions
        .iter()
        .map(|&(s, l)| {
            Value::Map(vec![
                (Value::Text("start".into()), Value::Integer((s as u64).into())),
                (Value::Text("length".into()), Value::Integer((l as u64).into())),
            ])
        })
        .collect();
    let hd_cbor = cbor_encode(&Value::Map(vec![
        (Value::Text("exclusions".into()), Value::Array(excl_vals)),
        (Value::Text("alg".into()), Value::Text("sha256".into())),
        (Value::Text("hash".into()), Value::Bytes(asset_hash.to_vec())),
        (Value::Text("pad".into()), Value::Bytes(vec![0u8; 16])),
    ]));
    let hd_jumb_body = make_jumb_body(UUID_CBOR, "c2pa.hash.data", &[make_box(*b"cbor", &hd_cbor)]);
    let hd_digest: [u8; 32] = override_assertion_hash
        .unwrap_or_else(|| Sha256::digest(&hd_jumb_body).into());
    let hd_superbox = make_box(*b"jumb", &hd_jumb_body);

    // 2. Claim v2 CBOR.
    let claim_cbor = cbor_encode(&Value::Map(vec![
        (Value::Text("instanceID".into()), Value::Text(instance_id.into())),
        (
            Value::Text("claim_generator_info".into()),
            Value::Map(vec![
                (Value::Text("name".into()), Value::Text("verbatim-c2pa-test".into())),
                (Value::Text("version".into()), Value::Text("0.1".into())),
            ]),
        ),
        (
            Value::Text("created_assertions".into()),
            Value::Array(vec![Value::Map(vec![
                (
                    Value::Text("url".into()),
                    Value::Text("self#jumbf=c2pa.assertions/c2pa.hash.data".into()),
                ),
                (Value::Text("hash".into()), Value::Bytes(hd_digest.to_vec())),
            ])]),
        ),
        (
            Value::Text("signature".into()),
            Value::Text("self#jumbf=c2pa.signature".into()),
        ),
        (Value::Text("alg".into()), Value::Text("sha256".into())),
    ]));

    // 3. COSE_Sign1 (tag 18), ES256 (-7) with x5chain in protected[33].
    let alg_id = override_cose_alg.unwrap_or(-7);
    let x5_vals: Vec<Value> = x5chain_der.iter().map(|c| Value::Bytes(c.clone())).collect();
    let protected_bytes = cbor_encode(&Value::Map(vec![
        (Value::Integer(1.into()), Value::Integer(alg_id.try_into().unwrap())),
        (Value::Integer(33.into()), Value::Array(x5_vals)),
    ]));
    let sig_structure = encode_sig_structure(&protected_bytes, &claim_cbor).expect("Sig_structure");
    let sig: P256Sig = signer.sign(&sig_structure);
    let sig_bytes = sig.to_bytes().to_vec(); // 64-byte raw r || s

    let cose_sign1 = cbor_encode(&Value::Tag(
        18,
        Box::new(Value::Array(vec![
            Value::Bytes(protected_bytes),
            Value::Map(Vec::new()),
            Value::Null,
            Value::Bytes(sig_bytes),
        ])),
    ));

    // 4. Assemble manifest superbox.
    let assertions_box = make_jumb(UUID_ASSERTION_STORE, "c2pa.assertions", &[hd_superbox]);
    let claim_box = make_jumb(UUID_CLAIM, "c2pa.claim.v2", &[make_box(*b"cbor", &claim_cbor)]);
    let sig_box = make_jumb(
        UUID_SIGNATURE,
        "c2pa.signature",
        &[make_box(*b"cbor", &cose_sign1)],
    );
    make_jumb(
        UUID_STANDARD_MANIFEST,
        manifest_label,
        &[sig_box, claim_box, assertions_box],
    )
}

/// Embed a signed C2PA v2 manifest in an APP11 segment right after SOI of `base_jpeg`, with
/// `c2pa.hash.data` excluding exactly that APP11 segment `[2, 2 + app11.len())`.
fn embed_signed_manifest(
    base_jpeg: &[u8],
    cert: &TestCert,
    instance_id: &str,
    max_app11_chunk: usize,
) -> (Vec<u8>, (usize, usize)) {
    assert_eq!(&base_jpeg[0..2], &[0xFF, 0xD8]);
    let rest = &base_jpeg[2..];
    // Covered bytes are SOI + rest, independent of the excluded APP11 segment.
    let mut hasher = Sha256::new();
    hasher.update(&base_jpeg[0..2]);
    hasher.update(rest);
    let asset_hash: [u8; 32] = hasher.finalize().into();

    // Pass 1: measure APP11 length with a placeholder length in 256..65535 (3-byte CBOR uint).
    let dummy_manifest = build_c2pa_v2_manifest_box(
        "urn:c2pa:test-manifest-1",
        instance_id,
        &cert.signing_key,
        std::slice::from_ref(&cert.cert_der),
        &[(2, 1000)],
        &asset_hash,
        None,
        None,
    );
    let dummy_store = make_jumb(UUID_MANIFEST_STORE, "c2pa", &[dummy_manifest]);
    let dummy_app11 = wrap_app11(&dummy_store, 1, max_app11_chunk);
    let app11_len = dummy_app11.len();

    // Pass 2: build with exact exclusion (2, app11_len).
    let manifest = build_c2pa_v2_manifest_box(
        "urn:c2pa:test-manifest-1",
        instance_id,
        &cert.signing_key,
        std::slice::from_ref(&cert.cert_der),
        &[(2, app11_len)],
        &asset_hash,
        None,
        None,
    );
    let store = make_jumb(UUID_MANIFEST_STORE, "c2pa", &[manifest]);
    let app11 = wrap_app11(&store, 1, max_app11_chunk);
    assert_eq!(app11.len(), app11_len, "APP11 length stabilized in one pass");

    let mut out = Vec::with_capacity(base_jpeg.len() + app11.len());
    out.extend_from_slice(&base_jpeg[0..2]);
    out.extend_from_slice(&app11);
    out.extend_from_slice(rest);
    (out, (2, app11_len))
}

/// Generate a small baseline 4:2:0 JPEG using Pillow (matching `verbatim-jpeg`'s tests).
fn synthetic_jpeg(w: u32, h: u32, seed: u32) -> Vec<u8> {
    // A path no other call in this process uses: tests run in parallel and several share
    // the same size and seed, so a shared path could be read while another test rewrites it.
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let out = tmp(&format!("c2pa_synth_{}_{seq}_{w}x{h}_s{seed}.jpg", std::process::id()));
    let script = r#"
import sys, random
from PIL import Image
w, h, seed, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
random.seed(seed)
img = Image.new('RGB', (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        base = ((x * 7 + y * 5 + seed * 19) % 256, (x * 3 + y * 11 + seed * 7) % 256, (x * 13 + y * 3) % 256)
        n = random.randint(-55, 55) if random.random() < 0.35 else 0
        px[x, y] = tuple(max(0, min(255, c + n)) for c in base)
img.save(out, 'JPEG', quality=80, subsampling=2, optimize=False)
"#;
    let status = Command::new("python3")
        .args(["-I", "-c", script, &w.to_string(), &h.to_string(), &seed.to_string(), out.to_str().unwrap()])
        .output()
        .expect("run python3 with Pillow");
    assert!(
        status.status.success(),
        "python3 Pillow failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );
    std::fs::read(&out).expect("read generated synthetic JPEG")
}

fn find_verbatim_jpeg_example(name: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    for dir in exe.ancestors().skip(1) {
        let candidate = dir.join("examples").join(name);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

// =========================================================================
// Test 1: Real camera corpus verification (skips gracefully if absent)
// =========================================================================

#[test]
fn corpus_real_files_extraction_and_verification() {
    let dir = corpus_dir();
    if !dir.is_dir() {
        eprintln!("skipping real corpus test: {} not present", dir.display());
        return;
    }

    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read corpus dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            matches!(
                p.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                Some("jpg" | "jpeg")
            )
        })
        .collect();
    files.sort();
    assert!(!files.is_empty(), "corpus directory had no JPEG files");

    let unrelated_cert = make_p256_cert(
        99,
        "CN=Unrelated Anchor,O=Test",
        "CN=Unrelated Anchor,O=Test",
        None,
        DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2030, 1, 1, 0, 0, 0).unwrap(),
    );
    let unrelated_anchors = load_trust_anchors_pem(unrelated_cert.cert_pem.as_bytes()).unwrap();

    for path in &files {
        let fname = path.file_name().unwrap().to_string_lossy();
        let jpeg = std::fs::read(path).expect("read corpus JPEG");

        let claim = PublicClaim::from_jpeg(&jpeg)
            .unwrap_or_else(|e| panic!("{fname}: extraction failed: {e}"));
        let cbor_wire = claim.to_cbor().expect("serialize PublicClaim");
        let roundtrip = PublicClaim::from_cbor(&cbor_wire).expect("deserialize PublicClaim");
        assert_eq!(claim, roundtrip, "{fname}: .c2pa-claim roundtrip mismatch");
        assert!(
            cbor_wire.len() < 32_000,
            "{fname}: .c2pa-claim unexpectedly large ({} B); thumbnail leaked?",
            cbor_wire.len()
        );

        let cv = verify_public_claim(&claim, &[])
            .unwrap_or_else(|e| panic!("{fname}: verify_public_claim error: {e}"));

        // Print full verification facts for NOTES-c2pa.md and diagnostics.
        eprintln!(
            "CORPUS {fname}: claim_ver={:?} claim={}B cose={}B assertion={}B wire={}B x5loc={} certs={:?} alg={} assert_hash={:?} sig={:?} chain={:?} anchor={:?} time={:?} excl={:?} asset_hash={} instance_id={:?} dc_title={:?} gen={:?}",
            cv.details.claim_version,
            claim.claim_cbor.len(),
            claim.cose_sign1.len(),
            claim.hard_binding_assertion.len(),
            cbor_wire.len(),
            cv.details.x5chain_location.as_str(),
            cv.details.cert_der_sizes,
            match cv.signature {
                SignatureStatus::Valid { alg }
                | SignatureStatus::Invalid { alg, .. }
                | SignatureStatus::UnsupportedAlgorithm { alg } => alg.name(),
                SignatureStatus::MissingLeafCertificate => "missing".into(),
            },
            cv.assertion_hash,
            cv.signature,
            cv.chain,
            cv.trust_anchor,
            cv.leaf_validity,
            cv.binding.exclusions,
            hex(&cv.binding.hash),
            cv.details.instance_id,
            cv.details.dc_title,
            cv.details.claim_generator,
        );

        assert!(
            matches!(cv.assertion_hash, AssertionHashStatus::Valid { .. }),
            "{fname}: assertion hash failed: {:?}",
            cv.assertion_hash
        );
        assert!(
            matches!(cv.signature, SignatureStatus::Valid { .. }),
            "{fname}: COSE signature failed: {:?}",
            cv.signature
        );
        assert!(
            matches!(cv.chain, ChainStatus::Valid { length: 2 }),
            "{fname}: cert chain check failed: {:?}",
            cv.chain
        );
        assert_eq!(
            cv.trust_anchor,
            TrustAnchorStatus::NotChecked,
            "{fname}: expected NotChecked without anchors"
        );
        // Without TSA trust anchors, validity is never skipped: it is checked at current UTC
        // verification time (historical 2022/2023 corpus leaves report OutsideValidity unless
        // verified TSA anchors or historical verification_time are supplied).
        assert!(
            matches!(
                cv.leaf_validity,
                TimeStatus::ValidAtVerificationTime { .. } | TimeStatus::OutsideValidity { .. }
            ),
            "{fname}: validity must be checked (never NotChecked), got {:?}",
            cv.leaf_validity
        );
        assert!(!cv.is_fully_trusted(), "{fname}: cannot be fully trusted without anchors");

        // Recompute SHA-256 over the bound range(s) and match manifest digest(s).
        if cv.binding.kind == HardBindingKind::Boxes {
            verify_jpeg_box_hashes(&jpeg, &cv.binding)
                .unwrap_or_else(|e| panic!("{fname}: verify_jpeg_box_hashes failed: {e}"));
        } else {
            let recomputed = compute_binding_hash(&jpeg, &cv.binding)
                .unwrap_or_else(|e| panic!("{fname}: compute_binding_hash failed: {e}"));
            assert_eq!(
                recomputed, cv.binding.hash,
                "{fname}: recomputed asset hash differs from c2pa.hash.data"
            );
        }

        // Known ground truth for pixel10-1.jpg.
        if fname == "pixel10-1.jpg" {
            assert_eq!(
                hex(&cv.binding.hash),
                "fa08f733d42eadab458e6aad3533802caec50b6f1f630c584bb115e2e8f0e1d5"
            );
            assert_eq!(
                cv.binding.exclusions,
                vec![
                    (6, 11572),
                    (11596, 4924),
                    (17126, 1158),
                    (18288, 65458),
                    (83750, 7742),
                ]
            );
            assert_eq!(cv.details.claim_version, ClaimVersion::V2);
        }

        // Unrelated trust anchor must report Untrusted.
        let cv_untrusted = verify_public_claim(&claim, &unrelated_anchors).unwrap();
        assert!(
            matches!(cv_untrusted.trust_anchor, TrustAnchorStatus::Untrusted { .. }),
            "{fname}: expected Untrusted with unrelated anchor"
        );
        assert!(!cv_untrusted.is_cryptographically_valid());

        // Real root CA test for Nikon if GlobalSign Root CA - R3 is present on the host.
        let gs_r3 = Path::new("/etc/ssl/certs/GlobalSign_Root_CA_-_R3.pem");
        if fname.starts_with("nikon-") && gs_r3.exists() {
            let pem = std::fs::read(gs_r3).unwrap();
            let anchors = load_trust_anchors_pem(&pem).unwrap();
            let cv_anchored = verify_public_claim(&claim, &anchors).unwrap();
            assert!(
                matches!(cv_anchored.trust_anchor, TrustAnchorStatus::Anchored { .. }),
                "{fname}: expected anchored to GlobalSign Root CA - R3, got {:?}",
                cv_anchored.trust_anchor
            );
            assert!(cv_anchored.is_fully_trusted());
            eprintln!("  {fname}: full 3-cert chain anchored to {:?}", cv_anchored.trust_anchor);
        }
    }
}

// =========================================================================
// Test 2: Negative tampering, unsupported alg, multi-manifest, multi-packet
// =========================================================================

#[test]
fn negative_tampering_and_edge_cases() {
    let base = synthetic_jpeg(48, 32, 11);
    let cert = make_p256_cert(
        1,
        "CN=Test Camera Leaf,O=Verbatim",
        "CN=Test Camera Leaf,O=Verbatim",
        None,
        DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2027, 1, 1, 0, 0, 0).unwrap(),
    );
    let (signed_jpeg, excl) = embed_signed_manifest(&base, &cert, "iid:test-neg-0001", 60000);
    let claim = PublicClaim::from_jpeg(&signed_jpeg).expect("extract synthetic claim");
    let anchors = load_trust_anchors_pem(cert.cert_pem.as_bytes()).unwrap();
    let cv = verify_public_claim(&claim, &anchors).expect("verify honest synthetic claim");
    assert!(cv.is_fully_trusted());
    assert_eq!(cv.binding.exclusions, vec![excl]);
    assert_eq!(
        compute_asset_hash(&signed_jpeg, &cv.binding.alg, &cv.binding.exclusions).unwrap(),
        cv.binding.hash
    );

    // 1. One bit flipped in the claim (inside instanceID string so CBOR remains valid).
    {
        let mut bad = claim.clone();
        let needle = b"iid:test-neg-0001";
        let pos = bad
            .claim_cbor
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("instanceID bytes in claim");
        bad.claim_cbor[pos + needle.len() - 1] ^= 0x01;
        let r = verify_public_claim(&bad, &anchors).expect("claim still parses as CBOR");
        assert!(
            matches!(r.signature, SignatureStatus::Invalid { .. }),
            "bit flip in claim must fail signature: {:?}",
            r.signature
        );
        assert!(!r.is_cryptographically_valid());
    }

    // 2. One bit flipped in the assertion (inside pad bytes so CBOR remains valid).
    {
        let mut bad = claim.clone();
        let last = bad.hard_binding_assertion.len() - 1;
        bad.hard_binding_assertion[last] ^= 0x01;
        let r = verify_public_claim(&bad, &anchors).expect("assertion still parses");
        assert!(
            matches!(r.assertion_hash, AssertionHashStatus::Mismatch { .. }),
            "bit flip in assertion must fail assertion hash: {:?}",
            r.assertion_hash
        );
        assert!(matches!(r.signature, SignatureStatus::Valid { .. }));
        assert!(!r.is_cryptographically_valid());
    }

    // 3. One bit flipped in the COSE signature (last byte of COSE_Sign1 is last byte of sig).
    {
        let mut bad = claim.clone();
        let last = bad.cose_sign1.len() - 1;
        bad.cose_sign1[last] ^= 0x01;
        let r = verify_public_claim(&bad, &anchors).expect("COSE still parses");
        assert!(
            matches!(r.signature, SignatureStatus::Invalid { .. }),
            "bit flip in signature must fail verification: {:?}",
            r.signature
        );
        assert!(!r.is_cryptographically_valid());
    }

    // 4. Exclusion range altered inside the assertion (rebuilt with length + 1).
    {
        let mut bad = claim.clone();
        let altered_hd_cbor = cbor_encode(&Value::Map(vec![
            (
                Value::Text("exclusions".into()),
                Value::Array(vec![Value::Map(vec![
                    (Value::Text("start".into()), Value::Integer((excl.0 as u64).into())),
                    (
                        Value::Text("length".into()),
                        Value::Integer(((excl.1 + 1) as u64).into()),
                    ),
                ])]),
            ),
            (Value::Text("alg".into()), Value::Text("sha256".into())),
            (Value::Text("hash".into()), Value::Bytes(cv.binding.hash.clone())),
            (Value::Text("pad".into()), Value::Bytes(vec![0u8; 16])),
        ]));
        bad.hard_binding_assertion = make_jumb_body(
            UUID_CBOR,
            "c2pa.hash.data",
            &[make_box(*b"cbor", &altered_hd_cbor)],
        );
        let r = verify_public_claim(&bad, &anchors).expect("altered assertion parses");
        assert!(
            matches!(r.assertion_hash, AssertionHashStatus::Mismatch { .. }),
            "altered exclusion range must fail assertion hash: {:?}",
            r.assertion_hash
        );
        assert!(!r.is_cryptographically_valid());
    }

    // 5. Claim signed cleanly, but referencing a different assertion hash.
    {
        let fake_hash = [0xAAu8; 32];
        let asset_hash: [u8; 32] = cv.binding.hash.as_slice().try_into().unwrap();
        let m_box = build_c2pa_v2_manifest_box(
            "urn:c2pa:bad-ref",
            "iid:bad-ref",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            &[excl],
            &asset_hash,
            Some(fake_hash),
            None,
        );
        let store = make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_box]);
        let app11 = wrap_app11(&store, 1, 60000);
        let mut jpeg = Vec::new();
        jpeg.extend_from_slice(&base[0..2]);
        jpeg.extend_from_slice(&app11);
        jpeg.extend_from_slice(&base[2..]);
        let bad_claim = PublicClaim::from_jpeg(&jpeg).expect("extract bad-ref claim");
        let r = verify_public_claim(&bad_claim, &anchors).unwrap();
        assert!(matches!(r.signature, SignatureStatus::Valid { .. }));
        assert!(matches!(r.assertion_hash, AssertionHashStatus::Mismatch { .. }));
        assert!(!r.is_cryptographically_valid());
    }

    // 6. Unsupported COSE algorithm (-8 = EdDSA): reported as UnsupportedAlgorithm, not an error.
    {
        let asset_hash: [u8; 32] = cv.binding.hash.as_slice().try_into().unwrap();
        let m_box = build_c2pa_v2_manifest_box(
            "urn:c2pa:eddsa",
            "iid:eddsa",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            &[excl],
            &asset_hash,
            None,
            Some(-8),
        );
        let store = make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_box]);
        let app11 = wrap_app11(&store, 1, 60000);
        let mut jpeg = Vec::new();
        jpeg.extend_from_slice(&base[0..2]);
        jpeg.extend_from_slice(&app11);
        jpeg.extend_from_slice(&base[2..]);
        let c = PublicClaim::from_jpeg(&jpeg).unwrap();
        let r = verify_public_claim(&c, &anchors).unwrap();
        assert_eq!(
            r.signature,
            SignatureStatus::UnsupportedAlgorithm {
                alg: CoseAlgorithm::Other(-8)
            }
        );
        assert!(matches!(r.assertion_hash, AssertionHashStatus::Valid { .. }));
    }

    // 7. Two-certificate chain (leaf -> ICA) + tampered leaf signature link.
    {
        let ica = make_p256_ca_cert(
            20,
            "CN=Test ICA,O=Verbatim",
            "CN=Test ICA,O=Verbatim",
            None,
            DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2030, 1, 1, 0, 0, 0).unwrap(),
            None,
        );
        let leaf = make_p256_cert(
            21,
            "CN=Test Leaf,O=Verbatim",
            "CN=Test ICA,O=Verbatim",
            Some(&ica.signing_key),
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2027, 1, 1, 0, 0, 0).unwrap(),
        );
        let asset_hash = [0x11u8; 32];
        let good_m = build_c2pa_v2_manifest_box(
            "urn:c2pa:chain-ok",
            "iid:chain-ok",
            &leaf.signing_key,
            &[leaf.cert_der.clone(), ica.cert_der.clone()],
            &[(2, 500)],
            &asset_hash,
            None,
            None,
        );
        let store = make_jumb(UUID_MANIFEST_STORE, "c2pa", &[good_m]);
        let app11 = wrap_app11(&store, 1, 60000);
        let mut jpeg = Vec::new();
        jpeg.extend_from_slice(&base[0..2]);
        jpeg.extend_from_slice(&app11);
        jpeg.extend_from_slice(&base[2..]);
        let c = PublicClaim::from_jpeg(&jpeg).unwrap();
        let ica_anchors = load_trust_anchors_pem(ica.cert_pem.as_bytes()).unwrap();
        let r = verify_public_claim(&c, &ica_anchors).unwrap();
        assert!(matches!(r.chain, ChainStatus::Valid { length: 2 }));
        assert!(r.is_fully_trusted());

        // Now corrupt 1 bit in leaf's DER signature (near the end of leaf_der) and re-sign COSE.
        let mut bad_leaf_der = leaf.cert_der.clone();
        let n = bad_leaf_der.len();
        bad_leaf_der[n - 2] ^= 0x01;
        let bad_m = build_c2pa_v2_manifest_box(
            "urn:c2pa:chain-bad",
            "iid:chain-bad",
            &leaf.signing_key,
            &[bad_leaf_der, ica.cert_der.clone()],
            &[(2, 500)],
            &asset_hash,
            None,
            None,
        );
        let store = make_jumb(UUID_MANIFEST_STORE, "c2pa", &[bad_m]);
        let app11 = wrap_app11(&store, 1, 60000);
        let mut jpeg2 = Vec::new();
        jpeg2.extend_from_slice(&base[0..2]);
        jpeg2.extend_from_slice(&app11);
        jpeg2.extend_from_slice(&base[2..]);
        let c2 = PublicClaim::from_jpeg(&jpeg2).unwrap();
        let r2 = verify_public_claim(&c2, &ica_anchors).unwrap();
        assert!(
            matches!(r2.chain, ChainStatus::InvalidLink { index: 0, .. }),
            "tampered leaf cert signature must fail chain check: {:?}",
            r2.chain
        );
        assert!(!r2.is_cryptographically_valid());
    }

    // 8. Multi-manifest store (active manifest = last one) + multi-packet APP11 reassembly.
    {
        let h_old = [0x22u8; 32];
        let h_active = [0x33u8; 32];
        let m1 = build_c2pa_v2_manifest_box(
            "urn:c2pa:old-manifest",
            "iid:old",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            &[(2, 100)],
            &h_old,
            None,
            None,
        );
        let m2 = build_c2pa_v2_manifest_box(
            "urn:c2pa:active-manifest",
            "iid:active",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            &[(2, 200)],
            &h_active,
            None,
            None,
        );
        let store = make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m1, m2]);
        // Force splitting across multiple APP11 packets (500-byte chunks) with repeated 8B headers.
        let app11 = wrap_app11(&store, 7, 500);
        let mut jpeg = Vec::new();
        jpeg.extend_from_slice(&base[0..2]);
        jpeg.extend_from_slice(&app11);
        jpeg.extend_from_slice(&base[2..]);
        let c = PublicClaim::from_jpeg(&jpeg).expect("multi-packet multi-manifest extract");
        let r = verify_public_claim(&c, &anchors).unwrap();
        assert!(r.is_fully_trusted());
        assert_eq!(r.binding.hash, h_active);
        assert_eq!(r.details.instance_id.as_deref(), Some("iid:active"));
    }
}

// =========================================================================
// Test 3: Synthetic JPEG with NO manifest must report "no manifest" cleanly
// =========================================================================

#[test]
fn no_manifest_synthetic_jpeg_reports_cleanly() {
    let jpeg = synthetic_jpeg(32, 32, 42);
    let err = PublicClaim::from_jpeg(&jpeg).expect_err("expected NoManifest");
    assert!(
        matches!(err, C2paError::NoManifest),
        "expected C2paError::NoManifest, got {err:?}"
    );
    assert!(err.to_string().to_lowercase().contains("no c2pa manifest"));

    // Also test the `extract-claim` CLI on the same manifest-free JPEG.
    let in_path = tmp("no_manifest.jpg");
    let out_path = tmp("no_manifest.c2pa-claim");
    std::fs::write(&in_path, &jpeg).unwrap();
    let _ = std::fs::remove_file(&out_path);
    let out = Command::new(env!("CARGO_BIN_EXE_extract-claim"))
        .args([in_path.to_str().unwrap(), out_path.to_str().unwrap()])
        .output()
        .expect("run extract-claim");
    assert!(!out.status.success(), "extract-claim must fail when no manifest exists");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.to_lowercase().contains("no c2pa manifest"),
        "unexpected stderr: {stderr}"
    );
    assert!(!out_path.exists(), "must not create output file on failure");
}

// =========================================================================
// Test 4: End-to-end prove-edit -> extract-claim -> verify-provenance
//         (clear mode + zero-knowledge mode + cross-file claim rejection)
// =========================================================================

#[test]
fn end_to_end_synthetic_provenance_clear_and_zk() {
    let base_a = synthetic_jpeg(48, 32, 101);
    let base_b = synthetic_jpeg(48, 32, 202);
    let cert_a = make_p256_cert(
        31,
        "CN=Synthetic Camera A,O=Verbatim",
        "CN=Synthetic Camera A,O=Verbatim",
        None,
        DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2027, 1, 1, 0, 0, 0).unwrap(),
    );
    let cert_b = make_p256_cert(
        32,
        "CN=Synthetic Camera B,O=Verbatim",
        "CN=Synthetic Camera B,O=Verbatim",
        None,
        DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2027, 1, 1, 0, 0, 0).unwrap(),
    );

    let (jpg_a, excl_a) = embed_signed_manifest(&base_a, &cert_a, "iid:e2e-img-a", 60000);
    let (jpg_b, _excl_b) = embed_signed_manifest(&base_b, &cert_b, "iid:e2e-img-b", 60000);

    let path_a = tmp("e2e_orig_a.jpg");
    let path_b = tmp("e2e_orig_b.jpg");
    let claim_a_path = tmp("e2e_a.c2pa-claim");
    let claim_b_path = tmp("e2e_b.c2pa-claim");
    let anchor_a_path = tmp("e2e_anchor_a.pem");
    let anchor_b_path = tmp("e2e_anchor_b.pem");
    std::fs::write(&path_a, &jpg_a).unwrap();
    std::fs::write(&path_b, &jpg_b).unwrap();
    std::fs::write(&anchor_a_path, &cert_a.cert_pem).unwrap();
    std::fs::write(&anchor_b_path, &cert_b.cert_pem).unwrap();

    // 1. Run `extract-claim` CLI on both images.
    for (src, dst) in [(&path_a, &claim_a_path), (&path_b, &claim_b_path)] {
        let out = Command::new(env!("CARGO_BIN_EXE_extract-claim"))
            .args([src.to_str().unwrap(), dst.to_str().unwrap()])
            .output()
            .expect("run extract-claim");
        assert!(
            out.status.success(),
            "extract-claim failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let edit = Edit::crop(CropRect {
        x: 0,
        y: 0,
        w: 32,
        h: 16,
    });
    let excl_arg = format!("{}:{}", excl_a.0, excl_a.1);
    let prove_cli = find_verbatim_jpeg_example("prove-edit");

    for (label, mode, extra_cli_flag) in [
        ("clear", ProofMode::default(), None),
        ("zk", ProofMode::ZeroKnowledge, Some("--zk")),
    ] {
        let proof_path = tmp(&format!("e2e_{label}.proof"));
        let stmt_path = tmp(&format!("e2e_{label}.proof.json"));
        let edited_path = tmp(&format!("e2e_{label}.edited.jpg"));

        // Prefer invoking the actual `prove-edit` CLI when built; otherwise prove via library.
        if let Some(ref bin) = prove_cli {
            let mut args = vec![
                path_a.to_str().unwrap(),
                "--exclude",
                &excl_arg,
                "--crop",
                "0,0,32,16",
                "--out",
                edited_path.to_str().unwrap(),
                "--proof-out",
                proof_path.to_str().unwrap(),
            ];
            if let Some(flag) = extra_cli_flag {
                args.push(flag);
            }
            let out = Command::new(bin).args(&args).output().expect("run prove-edit");
            assert!(
                out.status.success(),
                "{label}: prove-edit failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        } else {
            let (stmt, public, proof) =
                prove_edit_mode(&jpg_a, &[excl_a], edit.clone(), mode).expect("prove_edit_mode");
            let params = stmt.header.check().unwrap();
            let plan = stmt.edit.plan(&params).unwrap();
            let edited = plan.write_jpeg(&params, &public.blocks).unwrap();
            std::fs::write(&proof_path, proof.to_bytes()).unwrap();
            std::fs::write(&stmt_path, StatementFile::new(mode, &stmt, &public.digest).to_json())
                .unwrap();
            std::fs::write(&edited_path, edited).unwrap();
        }

        // For clear proofs, default `verify-provenance` (which enforces `--mode zk` from verifier
        // policy) must reject the downgrade unless `--mode fast` is explicitly supplied, while
        // standalone `verify-edit` always requires an explicit `--mode`.
        let verify_mode_args: &[&str] = if label == "clear" {
            let out_downgrade = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
                .args([
                    proof_path.to_str().unwrap(),
                    stmt_path.to_str().unwrap(),
                    edited_path.to_str().unwrap(),
                    claim_a_path.to_str().unwrap(),
                    "--trust",
                    anchor_a_path.to_str().unwrap(),
                ])
                .output()
                .expect("run verify-provenance default ZK policy against clear proof");
            let stderr_dg = String::from_utf8_lossy(&out_downgrade.stderr);
            assert!(
                !out_downgrade.status.success() && stderr_dg.contains("proof mode mismatch"),
                "clear proof must be rejected under default ZK policy, got: {stderr_dg}"
            );
            &["--mode", "fast"]
        } else {
            &[]
        };

        // Verify `verify-edit` requires explicit `--mode`, rejects `--mode zk` on clear proofs,
        // and prints the non-provenance notice on success.
        if let Some(verify_edit_bin) = find_verbatim_jpeg_example("verify-edit") {
            let no_mode = Command::new(&verify_edit_bin)
                .args([
                    proof_path.to_str().unwrap(),
                    stmt_path.to_str().unwrap(),
                    edited_path.to_str().unwrap(),
                ])
                .output()
                .expect("run verify-edit without --mode");
            let no_mode_err = String::from_utf8_lossy(&no_mode.stderr);
            assert!(
                !no_mode.status.success() && no_mode_err.contains("missing required --mode"),
                "verify-edit must require --mode explicitly, got: {no_mode_err}"
            );
            if label == "clear" {
                let dg = Command::new(&verify_edit_bin)
                    .args([
                        proof_path.to_str().unwrap(),
                        stmt_path.to_str().unwrap(),
                        edited_path.to_str().unwrap(),
                        "--mode",
                        "zk",
                    ])
                    .output()
                    .expect("run verify-edit --mode zk against clear proof");
                let dg_err = String::from_utf8_lossy(&dg.stderr);
                assert!(
                    !dg.status.success() && dg_err.contains("proof mode mismatch"),
                    "verify-edit --mode zk must reject clear proof: {dg_err}"
                );
            }
            let ve_mode: &[&str] = if label == "clear" {
                &["--mode", "fast"]
            } else {
                &["--mode", "zk"]
            };
            let out = Command::new(&verify_edit_bin)
                .args([
                    proof_path.to_str().unwrap(),
                    stmt_path.to_str().unwrap(),
                    edited_path.to_str().unwrap(),
                ])
                .args(ve_mode)
                .output()
                .expect("run verify-edit");
            let ve_stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && ve_stdout.contains("edit proof only"),
                "{label}: verify-edit failed: {} / {ve_stdout}",
                String::from_utf8_lossy(&out.stderr)
            );
        }

        // 2a. `verify-provenance` WITHOUT --trust or --allow-untrusted: rejected by default.
        let out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
            .args([
                proof_path.to_str().unwrap(),
                stmt_path.to_str().unwrap(),
                edited_path.to_str().unwrap(),
                claim_a_path.to_str().unwrap(),
            ])
            .args(verify_mode_args)
            .output()
            .expect("run verify-provenance default no-trust");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{label}: no-trust without --allow-untrusted was accepted");
        assert!(
            stderr.contains("no trust anchors supplied"),
            "{label}: unexpected default no-trust stderr: {stderr}"
        );

        // 2a'. `verify-provenance` WITH --allow-untrusted: accepted, explicitly reported as
        //      cryptographically valid with trust not established.
        let out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
            .args([
                proof_path.to_str().unwrap(),
                stmt_path.to_str().unwrap(),
                edited_path.to_str().unwrap(),
                claim_a_path.to_str().unwrap(),
                "--allow-untrusted",
            ])
            .args(verify_mode_args)
            .output()
            .expect("run verify-provenance --allow-untrusted");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{label} --allow-untrusted failed: {stderr}");
        assert!(stdout.contains("chain not anchored"), "{label}: {stdout}");
        assert!(
            stdout.contains("cryptographically valid, trust not established"),
            "{label}: {stdout}"
        );
        assert!(!stdout.contains("accepted (trusted)"), "{label}: {stdout}");

        // 2b. `verify-provenance` WITH matching --trust anchor A: accepted & trusted.
        let out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
            .args([
                proof_path.to_str().unwrap(),
                stmt_path.to_str().unwrap(),
                edited_path.to_str().unwrap(),
                claim_a_path.to_str().unwrap(),
                "--trust",
                anchor_a_path.to_str().unwrap(),
            ])
            .args(verify_mode_args)
            .output()
            .expect("run verify-provenance --trust A");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{label} trust-A failed: {stderr}");
        assert!(stdout.contains("trust anchor: anchored"), "{label}: {stdout}");
        assert!(stdout.contains("accepted (trusted)"), "{label}: {stdout}");

        // 2c. `verify-provenance` WITH wrong --trust anchor B: rejected.
        let out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
            .args([
                proof_path.to_str().unwrap(),
                stmt_path.to_str().unwrap(),
                edited_path.to_str().unwrap(),
                claim_a_path.to_str().unwrap(),
                "--trust",
                anchor_b_path.to_str().unwrap(),
            ])
            .args(verify_mode_args)
            .output()
            .expect("run verify-provenance --trust B");
        assert!(!out.status.success(), "{label}: wrong trust anchor was accepted");

        // 2c'. Combining --trust and --allow-untrusted is rejected.
        let out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
            .args([
                proof_path.to_str().unwrap(),
                stmt_path.to_str().unwrap(),
                edited_path.to_str().unwrap(),
                claim_a_path.to_str().unwrap(),
                "--trust",
                anchor_a_path.to_str().unwrap(),
                "--allow-untrusted",
            ])
            .args(verify_mode_args)
            .output()
            .expect("run verify-provenance --trust --allow-untrusted");
        assert!(!out.status.success(), "{label}: conflicting flags were accepted");

        // 2d. Cross-file claim rejection: proof for file A paired with file B's valid trusted claim!
        let out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
            .args([
                proof_path.to_str().unwrap(),
                stmt_path.to_str().unwrap(),
                edited_path.to_str().unwrap(),
                claim_b_path.to_str().unwrap(),
                "--trust",
                anchor_b_path.to_str().unwrap(),
            ])
            .args(verify_mode_args)
            .output()
            .expect("run verify-provenance cross-file");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{label}: cross-file claim was accepted");
        assert!(
            stderr.contains("digest mismatch") || stderr.contains("exclusion"),
            "{label}: unexpected cross-file stderr: {stderr}"
        );

        // Library check for cross-file rejection returns DigestMismatch specifically.
        let proof_bytes = std::fs::read(&proof_path).unwrap();
        let stmt_json = std::fs::read_to_string(&stmt_path).unwrap();
        let edited_bytes = std::fs::read(&edited_path).unwrap();
        let claim_b_bytes = std::fs::read(&claim_b_path).unwrap();
        let err = verify_provenance_with_options(
            &proof_bytes,
            &stmt_json,
            &edited_bytes,
            &claim_b_bytes,
            Some(cert_b.cert_pem.as_bytes()),
            VerifyOptions::strict().with_required_mode(mode),
        )
        .expect_err("cross-file claim must error");
        assert!(
            matches!(err, ProvenanceError::DigestMismatch { .. }),
            "{label}: expected DigestMismatch, got {err:?}"
        );

        // 2e. Altered exclusion range in statement JSON must be rejected.
        let mut bad_sf = StatementFile::from_json(&stmt_json).unwrap();
        bad_sf.header.exclusions[0].1 -= 1;
        let bad_stmt_path = tmp(&format!("e2e_{label}_bad_excl.json"));
        std::fs::write(&bad_stmt_path, bad_sf.to_json()).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
            .args([
                proof_path.to_str().unwrap(),
                bad_stmt_path.to_str().unwrap(),
                edited_path.to_str().unwrap(),
                claim_a_path.to_str().unwrap(),
                "--trust",
                anchor_a_path.to_str().unwrap(),
            ])
            .args(verify_mode_args)
            .output()
            .expect("run verify-provenance altered exclusion");
        assert!(
            !out.status.success(),
            "{label}: altered exclusion range in statement was accepted"
        );

        // 2f. Tampered .c2pa-claim file (1 bit flipped in COSE signature) must be rejected.
        let mut tampered_claim = PublicClaim::from_cbor(&std::fs::read(&claim_a_path).unwrap()).unwrap();
        let last = tampered_claim.cose_sign1.len() - 1;
        tampered_claim.cose_sign1[last] ^= 0x01;
        let bad_claim_path = tmp(&format!("e2e_{label}_bad_claim.c2pa-claim"));
        std::fs::write(&bad_claim_path, tampered_claim.to_cbor().unwrap()).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
            .args([
                proof_path.to_str().unwrap(),
                stmt_path.to_str().unwrap(),
                edited_path.to_str().unwrap(),
                bad_claim_path.to_str().unwrap(),
                "--trust",
                anchor_a_path.to_str().unwrap(),
            ])
            .args(verify_mode_args)
            .output()
            .expect("run verify-provenance tampered claim");
        assert!(
            !out.status.success(),
            "{label}: tampered .c2pa-claim was accepted"
        );

        eprintln!(
            "E2E {label}: prove_cli={} ok, verify-provenance (default-reject, allow-untrusted, trust-A, wrong-trust, conflict-flags, cross-file, bad-excl, bad-claim) passed",
            prove_cli.is_some()
        );
    }
}

// =========================================================================
// Test 5: Trust-anchor policy outcomes (one test per outcome)
// =========================================================================

struct ProvenanceFixture {
    proof_bytes: Vec<u8>,
    stmt_json: String,
    edited_bytes: Vec<u8>,
    claim_bytes: Vec<u8>,
    good_anchor_pem: Vec<u8>,
    wrong_anchor_pem: Vec<u8>,
}

fn provenance_fixture() -> &'static ProvenanceFixture {
    static FIXTURE: OnceLock<ProvenanceFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let base = synthetic_jpeg(32, 32, 303);
        let cert = make_p256_cert(
            41,
            "CN=Synthetic Camera Trust Test,O=Verbatim",
            "CN=Synthetic Camera Trust Test,O=Verbatim",
            None,
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2027, 1, 1, 0, 0, 0).unwrap(),
        );
        let wrong_cert = make_p256_cert(
            42,
            "CN=Unrelated Camera Anchor,O=Verbatim",
            "CN=Unrelated Camera Anchor,O=Verbatim",
            None,
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2027, 1, 1, 0, 0, 0).unwrap(),
        );
        let (signed_jpeg, excl) = embed_signed_manifest(&base, &cert, "iid:trust-outcomes", 60000);
        let claim_bytes = PublicClaim::from_jpeg(&signed_jpeg).unwrap().to_cbor().unwrap();

        let edit = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });
        let (stmt, public, proof) =
            prove_edit_mode(&signed_jpeg, &[excl], edit, ProofMode::ZeroKnowledge).expect("prove");
        let params = stmt.header.check().unwrap();
        let plan = stmt.edit.plan(&params).unwrap();
        let edited_bytes = plan.write_jpeg(&params, &public.blocks).unwrap();
        let stmt_json = StatementFile::new(ProofMode::ZeroKnowledge, &stmt, &public.digest).to_json();
        let proof_bytes = proof.to_bytes();

        ProvenanceFixture {
            proof_bytes,
            stmt_json,
            edited_bytes,
            claim_bytes,
            good_anchor_pem: cert.cert_pem.into_bytes(),
            wrong_anchor_pem: wrong_cert.cert_pem.into_bytes(),
        }
    })
}

#[test]
fn provenance_unanchored_rejected_by_default() {
    let f = provenance_fixture();
    let err = verify_provenance(&f.proof_bytes, &f.stmt_json, &f.edited_bytes, &f.claim_bytes, None)
        .expect_err("verify_provenance without trust anchors must reject by default");
    match err {
        ProvenanceError::ClaimRejected { reason, verification } => {
            assert!(reason.contains("no trust anchors"), "unexpected reason: {reason}");
            assert_eq!(verification.trust_anchor, TrustAnchorStatus::NotChecked);
        }
        other => panic!("expected ClaimRejected, got {other:?}"),
    }

    // Empty trust-anchor PEM must also be rejected rather than silently treated as absent.
    let empty_err = verify_provenance(
        &f.proof_bytes,
        &f.stmt_json,
        &f.edited_bytes,
        &f.claim_bytes,
        Some(b"   \n"),
    )
    .expect_err("empty PEM must be rejected");
    assert!(
        matches!(empty_err, ProvenanceError::C2pa(C2paError::InvalidTrustAnchor(_))),
        "expected InvalidTrustAnchor for empty PEM, got {empty_err:?}"
    );
}

#[test]
fn provenance_cryptographically_valid_untrusted_when_opted_in() {
    let f = provenance_fixture();
    let outcome = verify_provenance_with_options(
        &f.proof_bytes,
        &f.stmt_json,
        &f.edited_bytes,
        &f.claim_bytes,
        None,
        VerifyOptions::allow_untrusted(),
    )
    .expect("verify_provenance_with_options(allow_untrusted) must accept cryptographically valid claim");
    assert!(!outcome.is_trusted());
    match outcome {
        ProvenanceOutcome::CryptographicallyValidUntrusted(report) => {
            assert_eq!(report.claim.trust_anchor, TrustAnchorStatus::NotChecked);
            assert!(report.claim.is_cryptographically_valid());
            assert!(!report.claim.is_fully_trusted());
        }
        ProvenanceOutcome::Trusted(_) => panic!("unanchored claim must not report Trusted"),
    }
}

#[test]
fn provenance_trusted_when_anchored() {
    let f = provenance_fixture();
    let outcome = verify_provenance(
        &f.proof_bytes,
        &f.stmt_json,
        &f.edited_bytes,
        &f.claim_bytes,
        Some(&f.good_anchor_pem),
    )
    .expect("verify_provenance with matching trust anchor must succeed");
    assert!(outcome.is_trusted());
    match outcome {
        ProvenanceOutcome::Trusted(report) => {
            assert!(matches!(
                report.claim.trust_anchor,
                TrustAnchorStatus::Anchored { .. }
            ));
            assert!(report.claim.is_fully_trusted());
        }
        ProvenanceOutcome::CryptographicallyValidUntrusted(_) => {
            panic!("anchored claim must report Trusted")
        }
    }
}

#[test]
fn provenance_wrong_trust_anchor_rejected_even_with_allow_untrusted() {
    let f = provenance_fixture();
    for opts in [VerifyOptions::strict(), VerifyOptions::allow_untrusted()] {
        let err = verify_provenance_with_options(
            &f.proof_bytes,
            &f.stmt_json,
            &f.edited_bytes,
            &f.claim_bytes,
            Some(&f.wrong_anchor_pem),
            opts,
        )
        .expect_err("mismatched trust anchor must always be rejected");
        match err {
            ProvenanceError::ClaimRejected { verification, .. } => {
                assert!(matches!(
                    verification.trust_anchor,
                    TrustAnchorStatus::Untrusted { .. }
                ));
            }
            other => panic!("expected ClaimRejected(Untrusted), got {other:?}"),
        }
    }
}

// =========================================================================
// Test 6: c2pa.hash.multi-asset primary JPEG + interior APP1 GPS exclusions
// =========================================================================

#[allow(clippy::too_many_arguments)]
fn build_multi_asset_manifest_box(
    manifest_label: &str,
    instance_id: &str,
    signer: &SigningKey,
    x5chain_der: &[Vec<u8>],
    primary_len: usize,
    gain_len: usize,
    gain_optional: bool,
    primary_part_label: &str,
    primary_alg: &str,
    primary_exclusions: &[(usize, usize)],
    primary_hash: &[u8],
    uri_only_hash_assertion: bool,
    include_part_in_claim: bool,
    extra_assertions: &[Vec<u8>],
) -> Vec<u8> {
    let excl_vals: Vec<Value> = primary_exclusions
        .iter()
        .map(|&(s, l)| {
            Value::Map(vec![
                (Value::Text("start".into()), Value::Integer((s as u64).into())),
                (Value::Text("length".into()), Value::Integer((l as u64).into())),
            ])
        })
        .collect();
    let p0_cbor = cbor_encode(&Value::Map(vec![
        (Value::Text("exclusions".into()), Value::Array(excl_vals)),
        (Value::Text("alg".into()), Value::Text(primary_alg.into())),
        (Value::Text("hash".into()), Value::Bytes(primary_hash.to_vec())),
        (Value::Text("pad".into()), Value::Bytes(vec![0u8; 16])),
    ]));
    let p0_body = make_jumb_body(UUID_CBOR, primary_part_label, &[make_box(*b"cbor", &p0_cbor)]);
    let p0_digest: [u8; 32] = Sha256::digest(&p0_body).into();
    let p0_box = make_box(*b"jumb", &p0_body);
    let p0_url = format!("self#jumbf=c2pa.assertions/{primary_part_label}");

    let p1_cbor = cbor_encode(&Value::Map(vec![
        (Value::Text("alg".into()), Value::Text("sha256".into())),
        (Value::Text("hash".into()), Value::Bytes(vec![0x55u8; 32])),
        (Value::Text("pad".into()), Value::Bytes(vec![0u8; 8])),
    ]));
    let p1_body = make_jumb_body(
        UUID_CBOR,
        "c2pa.hash.data.part__2",
        &[make_box(*b"cbor", &p1_cbor)],
    );
    let p1_digest: [u8; 32] = Sha256::digest(&p1_body).into();
    let p1_box = make_box(*b"jumb", &p1_body);

    let p0_ha = if uri_only_hash_assertion {
        Value::Text(p0_url.clone())
    } else {
        Value::Map(vec![
            (Value::Text("url".into()), Value::Text(p0_url.clone())),
            (Value::Text("hash".into()), Value::Bytes(p0_digest.to_vec())),
            (Value::Text("alg".into()), Value::Text("sha256".into())),
        ])
    };
    let p1_ha = Value::Map(vec![
        (
            Value::Text("url".into()),
            Value::Text("self#jumbf=c2pa.assertions/c2pa.hash.data.part__2".into()),
        ),
        (Value::Text("hash".into()), Value::Bytes(p1_digest.to_vec())),
    ]);

    let ma_cbor = cbor_encode(&Value::Map(vec![(
        Value::Text("parts".into()),
        Value::Array(vec![
            Value::Map(vec![
                (
                    Value::Text("location".into()),
                    Value::Map(vec![
                        (Value::Text("byteOffset".into()), Value::Integer(0.into())),
                        (
                            Value::Text("length".into()),
                            Value::Integer((primary_len as u64).into()),
                        ),
                    ]),
                ),
                (Value::Text("hashAssertion".into()), p0_ha),
            ]),
            Value::Map(vec![
                (
                    Value::Text("location".into()),
                    Value::Map(vec![
                        (
                            Value::Text("byteOffset".into()),
                            Value::Integer((primary_len as u64).into()),
                        ),
                        (
                            Value::Text("length".into()),
                            Value::Integer((gain_len as u64).into()),
                        ),
                    ]),
                ),
                (Value::Text("hashAssertion".into()), p1_ha),
                (Value::Text("optional".into()), Value::Bool(gain_optional)),
            ]),
        ]),
    )]));
    let ma_body = make_jumb_body(
        UUID_CBOR,
        "c2pa.hash.multi-asset",
        &[make_box(*b"cbor", &ma_cbor)],
    );
    let ma_digest: [u8; 32] = Sha256::digest(&ma_body).into();
    let ma_box = make_box(*b"jumb", &ma_body);

    let mut created_assertions = vec![Value::Map(vec![
        (
            Value::Text("url".into()),
            Value::Text("self#jumbf=c2pa.assertions/c2pa.hash.multi-asset".into()),
        ),
        (Value::Text("hash".into()), Value::Bytes(ma_digest.to_vec())),
    ])];
    if include_part_in_claim {
        created_assertions.push(Value::Map(vec![
            (Value::Text("url".into()), Value::Text(p0_url)),
            (Value::Text("hash".into()), Value::Bytes(p0_digest.to_vec())),
        ]));
    }

    let claim_cbor = cbor_encode(&Value::Map(vec![
        (Value::Text("instanceID".into()), Value::Text(instance_id.into())),
        (
            Value::Text("claim_generator_info".into()),
            Value::Map(vec![
                (Value::Text("name".into()), Value::Text("Pixel Camera".into())),
                (Value::Text("version".into()), Value::Text("10.2".into())),
            ]),
        ),
        (
            Value::Text("created_assertions".into()),
            Value::Array(created_assertions),
        ),
        (
            Value::Text("signature".into()),
            Value::Text("self#jumbf=c2pa.signature".into()),
        ),
        (Value::Text("alg".into()), Value::Text("sha256".into())),
    ]));

    let x5_vals: Vec<Value> = x5chain_der.iter().map(|c| Value::Bytes(c.clone())).collect();
    let protected_bytes = cbor_encode(&Value::Map(vec![
        (Value::Integer(1.into()), Value::Integer((-7).into())),
        (Value::Integer(33.into()), Value::Array(x5_vals)),
    ]));
    let sig_structure = encode_sig_structure(&protected_bytes, &claim_cbor).unwrap();
    let sig: P256Sig = signer.sign(&sig_structure);
    let cose_sign1 = cbor_encode(&Value::Tag(
        18,
        Box::new(Value::Array(vec![
            Value::Bytes(protected_bytes),
            Value::Map(Vec::new()),
            Value::Null,
            Value::Bytes(sig.to_bytes().to_vec()),
        ])),
    ));

    let mut assertion_children = vec![ma_box, p0_box, p1_box];
    assertion_children.extend_from_slice(extra_assertions);
    let assertions_box = make_jumb(UUID_ASSERTION_STORE, "c2pa.assertions", &assertion_children);
    let claim_box = make_jumb(UUID_CLAIM, "c2pa.claim.v2", &[make_box(*b"cbor", &claim_cbor)]);
    let sig_box = make_jumb(
        UUID_SIGNATURE,
        "c2pa.signature",
        &[make_box(*b"cbor", &cose_sign1)],
    );
    make_jumb(
        UUID_STANDARD_MANIFEST,
        manifest_label,
        &[sig_box, claim_box, assertions_box],
    )
}

#[test]
fn multi_asset_primary_jpeg_and_interior_gps_end_to_end() {
    let base = synthetic_jpeg(32, 32, 505);
    let gain_map = synthetic_jpeg(16, 16, 606);
    let cert = make_p256_cert(
        61,
        "CN=Pixel MultiAsset Leaf,O=Verbatim",
        "CN=Pixel MultiAsset Leaf,O=Verbatim",
        None,
        DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
    );
    let anchors = load_trust_anchors_pem(cert.cert_pem.as_bytes()).unwrap();

    // Build an APP1 EXIF segment at offset 2 whose 4-byte marker+length header [2, 6) is
    // covered, with two interior EXIF GPS exclusions inside [6, 206) (65 B + 66 B = 131 B).
    let mut app1_seg = vec![0xFF, 0xE1];
    app1_seg.extend_from_slice(&202u16.to_be_bytes());
    app1_seg.extend_from_slice(b"Exif\x00\x00");
    app1_seg.resize(204, 0x3C);
    let gps1 = (20usize, 65usize);
    let gps2 = (100usize, 66usize);
    let app11_off = 2 + app1_seg.len(); // 206

    // Extra assertions that must NOT leak into `.c2pa-claim`: a 12 KB thumbnail and a
    // whole-asset `c2pa.hash.boxes` companion assertion (C2PA 2.3 Section 18.9.3 layout).
    let big_thumb = make_jumb(
        UUID_CBOR,
        "c2pa.thumbnail.claim.jpeg",
        &[make_box(*b"jp2c", &vec![0xABu8; 12_000])],
    );
    let companion_boxes_cbor = cbor_encode(&Value::Map(vec![
        (Value::Text("alg".into()), Value::Text("sha256".into())),
        (
            Value::Text("boxes".into()),
            Value::Array(vec![Value::Map(vec![
                (
                    Value::Text("names".into()),
                    Value::Array(vec![Value::Text("C2PA".into())]),
                ),
                (Value::Text("hash".into()), Value::Bytes(vec![0u8])),
                (Value::Text("pad".into()), Value::Bytes(Vec::new())),
            ])]),
        ),
    ]));
    let companion_boxes = make_jumb(
        UUID_CBOR,
        "c2pa.hash.boxes",
        &[make_box(*b"cbor", &companion_boxes_cbor)],
    );
    let extras = [big_thumb, companion_boxes];

    // Covered bytes of the primary JPEG (independent of the excluded APP11 segment and GPS slices).
    let mut pre_primary = Vec::new();
    pre_primary.extend_from_slice(&base[0..2]);
    pre_primary.extend_from_slice(&app1_seg);
    pre_primary.extend_from_slice(&base[2..]);
    let primary_hash: [u8; 32] =
        compute_asset_hash(&pre_primary, "sha256", &[gps1, gps2])
            .unwrap()
            .try_into()
            .unwrap();

    // Pass 1: measure APP11 byte length with placeholder 3-byte uint lengths.
    let dummy_m = build_multi_asset_manifest_box(
        "urn:c2pa:pixel-ma-1",
        "iid:pixel-ma-1",
        &cert.signing_key,
        std::slice::from_ref(&cert.cert_der),
        pre_primary.len() + 2000,
        gain_map.len(),
        true,
        "c2pa.hash.data.part__1",
        "sha256",
        &[gps1, gps2, (app11_off, 2000)],
        &primary_hash,
        false,
        true,
        &extras,
    );
    let dummy_app11 = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[dummy_m]), 1, 60000);
    let app11_len = dummy_app11.len();
    let primary_end = pre_primary.len() + app11_len;
    let primary_excl = vec![gps1, gps2, (app11_off, app11_len)];

    // Pass 2: build exact manifest with stabilized `primary_end` and `app11_len`.
    let real_m = build_multi_asset_manifest_box(
        "urn:c2pa:pixel-ma-1",
        "iid:pixel-ma-1",
        &cert.signing_key,
        std::slice::from_ref(&cert.cert_der),
        primary_end,
        gain_map.len(),
        true,
        "c2pa.hash.data.part__1",
        "sha256",
        &primary_excl,
        &primary_hash,
        false,
        true,
        &extras,
    );
    let app11 = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[real_m]), 1, 60000);
    assert_eq!(app11.len(), app11_len);

    let mut full_jpeg = Vec::with_capacity(primary_end + gain_map.len());
    full_jpeg.extend_from_slice(&base[0..2]);
    full_jpeg.extend_from_slice(&app1_seg);
    full_jpeg.extend_from_slice(&app11);
    full_jpeg.extend_from_slice(&base[2..]);
    assert_eq!(full_jpeg.len(), primary_end);
    full_jpeg.extend_from_slice(&gain_map);

    // 1. Extract PublicClaim from full multi-asset file (primary JPEG + gain map).
    let claim = PublicClaim::from_jpeg(&full_jpeg).expect("extract multi-asset claim");
    assert!(claim.part_binding_assertion.is_some());
    let claim_cbor_wire = claim.to_cbor().unwrap();
    assert!(
        claim_cbor_wire.len() < 4_000,
        "thumbnail leaked into multi-asset .c2pa-claim ({} B)",
        claim_cbor_wire.len()
    );
    assert_eq!(PublicClaim::from_cbor(&claim_cbor_wire).unwrap(), claim);

    // 2. Verify PublicClaim without original JPEG and check `compute_binding_hash`.
    let cv = verify_public_claim(&claim, &anchors).expect("verify multi-asset claim");
    assert!(cv.is_fully_trusted());
    assert_eq!(cv.binding.kind, HardBindingKind::MultiAssetPrimaryData);
    assert_eq!(cv.binding.covered_len, Some(primary_end));
    assert_eq!(cv.binding.exclusions, primary_excl);
    assert_eq!(cv.binding.hash, primary_hash);
    assert_eq!(
        compute_binding_hash(&full_jpeg, &cv.binding).unwrap(),
        primary_hash
    );

    // 3. Optional secondary gain-map part stripped -> still extracts and hashes identically.
    let stripped_claim = PublicClaim::from_jpeg(&full_jpeg[..primary_end])
        .expect("extract multi-asset claim after stripping optional gain map");
    assert_eq!(stripped_claim, claim);
    assert_eq!(
        compute_binding_hash(&full_jpeg[..primary_end], &cv.binding).unwrap(),
        primary_hash
    );

    // 4. End-to-end edit proof directly on the UNTRUNCATED `full_jpeg` (`file_len > primary_end`)
    //    with `covered_len = Some(primary_end)` and interior GPS exclusions!
    let edit = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });
    let (stmt, public, proof) = prove_edit_mode_covered(
        &full_jpeg,
        &cv.binding.exclusions,
        cv.binding.covered_len,
        edit,
        ProofMode::ZeroKnowledge,
    )
    .expect("prove_edit_mode_covered on full multi-asset file with gain map");
    assert_eq!(public.digest, primary_hash);
    assert_eq!(stmt.header.file_len, full_jpeg.len());
    assert_eq!(stmt.header.covered_len, Some(primary_end));
    assert_eq!(stmt.header.covered_end(), primary_end);

    let params = stmt.header.check().unwrap();
    let plan = stmt.edit.plan(&params).unwrap();
    let edited_bytes = plan.write_jpeg(&params, &public.blocks).unwrap();
    let stmt_sf = StatementFile::new(ProofMode::ZeroKnowledge, &stmt, &public.digest);
    let stmt_json = stmt_sf.to_json();
    let proof_bytes = proof.to_bytes();

    let outcome = verify_provenance(
        &proof_bytes,
        &stmt_json,
        &edited_bytes,
        &claim_cbor_wire,
        Some(cert.cert_pem.as_bytes()),
    )
    .expect("end-to-end verify_provenance on full multi-asset file (file_len > primary_end)");
    assert!(outcome.is_trusted());

    // Stripped file (`file_len == primary_end`, `covered_len == None`) also verifies against the
    // same multi-asset claim because `covered_end() == primary_end == eoi + 2`.
    let mut stripped_sf = stmt_sf.clone();
    stripped_sf.header.file_len = primary_end;
    stripped_sf.header.covered_len = None;
    let outcome_stripped = verify_provenance(
        &proof_bytes,
        &stripped_sf.to_json(),
        &edited_bytes,
        &claim_cbor_wire,
        Some(cert.cert_pem.as_bytes()),
    )
    .expect("verify_provenance on stripped primary JPEG");
    assert!(outcome_stripped.is_trusted());

    // 5. Tampering checks on multi-asset PublicClaim and covered range.
    {
        // 5a. Flip 1 bit in nested `part_binding_assertion`.
        let mut bad = claim.clone();
        let pb = bad.part_binding_assertion.as_mut().unwrap();
        let last = pb.len() - 1;
        pb[last] ^= 0x01;
        let r = verify_public_claim(&bad, &anchors).unwrap();
        assert!(matches!(r.assertion_hash, AssertionHashStatus::Mismatch { .. }));
        assert!(!r.is_cryptographically_valid());
    }
    {
        // 5b. Flip 1 bit in outer `c2pa.hash.multi-asset` assertion.
        let mut bad = claim.clone();
        let last = bad.hard_binding_assertion.len() - 1;
        bad.hard_binding_assertion[last] ^= 0x01;
        if let Ok(r) = verify_public_claim(&bad, &anchors) {
            assert!(!r.is_cryptographically_valid());
        }
    }
    {
        // 5c. Multi-asset manifest whose `parts[0].length` (`primary_end + 16`) does NOT end at
        //     the primary JPEG's EOI must be rejected by `PublicClaim::from_jpeg`, and if wrapped
        //     directly into a `PublicClaim` wire bundle, must be rejected by `verify_provenance`
        //     with `CoveredRangeMismatch`.
        let m_wrong_len = build_multi_asset_manifest_box(
            "urn:c2pa:pixel-ma-wrong-len",
            "iid:pixel-ma-wrong-len",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            primary_end + 16,
            gain_map.len() - 16,
            true,
            "c2pa.hash.data.part",
            "sha256",
            &primary_excl,
            &primary_hash,
            false,
            true,
            &[],
        );
        let s_wrong = make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_wrong_len]);
        let mut jpg_wrong = Vec::new();
        jpg_wrong.extend_from_slice(&full_jpeg[..app11_off]);
        jpg_wrong.extend_from_slice(&wrap_app11(&s_wrong, 1, 60000));
        jpg_wrong.extend_from_slice(&full_jpeg[app11_off + app11_len..]);
        let delta = (primary_end + gain_map.len()) as isize - jpg_wrong.len() as isize;
        if delta > 0 {
            jpg_wrong.extend(std::iter::repeat_n(0u8, delta as usize));
        } else if delta < 0 {
            jpg_wrong.truncate(primary_end + gain_map.len());
        }
        let eo_err = PublicClaim::from_jpeg(&jpg_wrong)
            .expect_err("primary_end past primary EOI must be rejected on extraction");
        assert!(
            matches!(eo_err, C2paError::InvalidAssertion(ref s) if s.contains("EOI")),
            "expected primary EOI error, got {eo_err:?}"
        );

        // Also test `verify_provenance` rejecting a valid multi-asset claim whose `primary_end`
        // differs from `statement.header.covered_end()` (using a 48x32 image with identical
        // `primary_excl` and `primary_hash` so `CoveredRangeMismatch` fires directly).
        let base2 = synthetic_jpeg(48, 32, 808);
        let p2_len = 2 + app1_seg.len() + app11_len + (base2.len() - 2);
        let m_other_len = build_multi_asset_manifest_box(
            "urn:c2pa:pixel-ma-1",
            "iid:pixel-ma-1",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            p2_len,
            gain_map.len(),
            true,
            "c2pa.hash.data.part__1",
            "sha256",
            &primary_excl,
            &primary_hash,
            false,
            true,
            &extras,
        );
        let app_o = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_other_len]), 1, 60000);
        assert_eq!(app_o.len(), app11_len);
        let mut jpg_o = Vec::new();
        jpg_o.extend_from_slice(&base2[0..2]);
        jpg_o.extend_from_slice(&app1_seg);
        jpg_o.extend_from_slice(&app_o);
        jpg_o.extend_from_slice(&base2[2..]);
        let claim_other_len = PublicClaim::from_jpeg(&jpg_o).unwrap();
        let err = verify_provenance(
            &proof_bytes,
            &stmt_json,
            &edited_bytes,
            &claim_other_len.to_cbor().unwrap(),
            Some(cert.cert_pem.as_bytes()),
        )
        .expect_err("mismatched primary_end must be rejected");
        assert!(
            matches!(err, ProvenanceError::CoveredRangeMismatch { .. }),
            "expected CoveredRangeMismatch, got {err:?}"
        );
    }

    // 6. Bare URI `hashAssertion` works iff signed in `claim.created_assertions`, and rejects
    //    when omitted from `claim.created_assertions`.
    {
        let m_uri_signed = build_multi_asset_manifest_box(
            "urn:c2pa:uri-signed",
            "iid:uri-signed",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            base.len() + 1500,
            64,
            true,
            "c2pa.hash.data.part",
            "sha256",
            &[(2, 1500)],
            &[0x22u8; 32],
            true,
            true,
            &[],
        );
        let app = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_uri_signed]), 1, 60000);
        let m_uri_signed = build_multi_asset_manifest_box(
            "urn:c2pa:uri-signed",
            "iid:uri-signed",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            base.len() + app.len(),
            64,
            true,
            "c2pa.hash.data.part",
            "sha256",
            &[(2, app.len())],
            &[0x22u8; 32],
            true,
            true,
            &[],
        );
        let app = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_uri_signed]), 1, 60000);
        let mut jpg = Vec::new();
        jpg.extend_from_slice(&base[0..2]);
        jpg.extend_from_slice(&app);
        jpg.extend_from_slice(&base[2..]);
        let c = PublicClaim::from_jpeg(&jpg).unwrap();
        assert!(verify_public_claim(&c, &anchors).unwrap().is_fully_trusted());

        // Same with `include_part_in_claim = false` -> unhashed part URI MUST be rejected!
        let m_uri_unsigned = build_multi_asset_manifest_box(
            "urn:c2pa:uri-unsigned",
            "iid:uri-unsigned",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            base.len() + 1500,
            64,
            true,
            "c2pa.hash.data.part",
            "sha256",
            &[(2, 1500)],
            &[0x22u8; 32],
            true,
            false,
            &[],
        );
        let app_u = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_uri_unsigned]), 1, 60000);
        let m_uri_unsigned = build_multi_asset_manifest_box(
            "urn:c2pa:uri-unsigned",
            "iid:uri-unsigned",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            base.len() + app_u.len(),
            64,
            true,
            "c2pa.hash.data.part",
            "sha256",
            &[(2, app_u.len())],
            &[0x22u8; 32],
            true,
            false,
            &[],
        );
        let app_u = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_uri_unsigned]), 1, 60000);
        let mut jpg_u = Vec::new();
        jpg_u.extend_from_slice(&base[0..2]);
        jpg_u.extend_from_slice(&app_u);
        jpg_u.extend_from_slice(&base[2..]);
        let c_u = PublicClaim::from_jpeg(&jpg_u).unwrap();
        assert!(verify_public_claim(&c_u, &anchors).is_err());
    }
}

// =========================================================================
// Test 7: Strict rejection of c2pa.hash.boxes and unsupported multi-asset forms
// =========================================================================

#[test]
fn unsupported_and_malformed_bindings_strictly_rejected() {
    let base = synthetic_jpeg(32, 32, 707);
    let cert = make_p256_cert(
        71,
        "CN=Unsupported Binding Test,O=Verbatim",
        "CN=Unsupported Binding Test,O=Verbatim",
        None,
        DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
    );

    let wrap_single_assertion = |label: &str, assertion_cbor: Vec<u8>| -> (Vec<u8>, Vec<u8>) {
        let a_body = make_jumb_body(UUID_CBOR, label, &[make_box(*b"cbor", &assertion_cbor)]);
        let a_digest: [u8; 32] = Sha256::digest(&a_body).into();
        let a_box = make_box(*b"jumb", &a_body);
        let claim_cbor = cbor_encode(&Value::Map(vec![
            (Value::Text("instanceID".into()), Value::Text("iid:unsup".into())),
            (
                Value::Text("created_assertions".into()),
                Value::Array(vec![Value::Map(vec![
                    (
                        Value::Text("url".into()),
                        Value::Text(format!("self#jumbf=c2pa.assertions/{label}")),
                    ),
                    (Value::Text("hash".into()), Value::Bytes(a_digest.to_vec())),
                ])]),
            ),
            (Value::Text("alg".into()), Value::Text("sha256".into())),
        ]));
        let protected = cbor_encode(&Value::Map(vec![
            (Value::Integer(1.into()), Value::Integer((-7).into())),
            (
                Value::Integer(33.into()),
                Value::Array(vec![Value::Bytes(cert.cert_der.clone())]),
            ),
        ]));
        let sig: P256Sig = cert
            .signing_key
            .sign(&encode_sig_structure(&protected, &claim_cbor).unwrap());
        let cose = cbor_encode(&Value::Tag(
            18,
            Box::new(Value::Array(vec![
                Value::Bytes(protected),
                Value::Map(Vec::new()),
                Value::Null,
                Value::Bytes(sig.to_bytes().to_vec()),
            ])),
        ));
        let m = make_jumb(
            UUID_STANDARD_MANIFEST,
            "urn:c2pa:unsup",
            &[
                make_jumb(UUID_SIGNATURE, "c2pa.signature", &[make_box(*b"cbor", &cose)]),
                make_jumb(UUID_CLAIM, "c2pa.claim.v2", &[make_box(*b"cbor", &claim_cbor)]),
                make_jumb(UUID_ASSERTION_STORE, "c2pa.assertions", &[a_box]),
            ],
        );
        let app11 = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m]), 1, 60000);
        let mut jpg = Vec::new();
        jpg.extend_from_slice(&base[0..2]);
        jpg.extend_from_slice(&app11);
        jpg.extend_from_slice(&base[2..]);
        let pc = PublicClaim::new(claim_cbor, cose, a_body);
        (jpg, pc.to_cbor().unwrap())
    };

    // 1. `c2pa.hash.boxes` with non-JPEG (BMFF) box names rejected with `UnsupportedBinding`,
    //    and JPEG `c2pa.hash.boxes` omitting an existing segment (`APP0` gap) rejected with
    //    `InvalidAssertion`.
    {
        let bmff_boxes_cbor = cbor_encode(&Value::Map(vec![
            (Value::Text("alg".into()), Value::Text("sha256".into())),
            (
                Value::Text("boxes".into()),
                Value::Array(vec![Value::Map(vec![
                    (Value::Text("names".into()), Value::Array(vec![Value::Text("ftyp".into())])),
                    (Value::Text("hash".into()), Value::Bytes(vec![0x11u8; 32])),
                ])]),
            ),
        ]));
        let (jpg_bmff, claim_wire_bmff) = wrap_single_assertion("c2pa.hash.boxes", bmff_boxes_cbor);
        let err_bmff = PublicClaim::from_jpeg(&jpg_bmff).unwrap_err();
        assert!(
            matches!(err_bmff, C2paError::UnsupportedBinding(_)),
            "expected UnsupportedBinding for non-JPEG box name, got {err_bmff:?}"
        );
        let pc_bmff = PublicClaim::from_cbor(&claim_wire_bmff).unwrap();
        assert!(matches!(
            verify_public_claim(&pc_bmff, &[]).unwrap_err(),
            C2paError::UnsupportedBinding(_)
        ));

        // Missing `APP0` between `C2PA` and `DQT` creates an unhashed gap -> `InvalidAssertion`.
        let gap_boxes_cbor = cbor_encode(&Value::Map(vec![
            (Value::Text("alg".into()), Value::Text("sha256".into())),
            (
                Value::Text("boxes".into()),
                Value::Array(vec![
                    Value::Map(vec![
                        (Value::Text("names".into()), Value::Array(vec![Value::Text("SOI".into())])),
                        (Value::Text("hash".into()), Value::Bytes(vec![0x11u8; 32])),
                        (Value::Text("pad".into()), Value::Bytes(Vec::new())),
                    ]),
                    Value::Map(vec![
                        (Value::Text("names".into()), Value::Array(vec![Value::Text("C2PA".into())])),
                        (Value::Text("hash".into()), Value::Bytes(vec![0u8])),
                        (Value::Text("pad".into()), Value::Bytes(Vec::new())),
                    ]),
                    Value::Map(vec![
                        (
                            Value::Text("names".into()),
                            Value::Array(vec![
                                Value::Text("DQT".into()),
                                Value::Text("SOF0".into()),
                                Value::Text("DHT".into()),
                                Value::Text("SOS".into()),
                                Value::Text("EOI".into()),
                            ]),
                        ),
                        (Value::Text("hash".into()), Value::Bytes(vec![0x22u8; 32])),
                        (Value::Text("pad".into()), Value::Bytes(Vec::new())),
                    ]),
                ]),
            ),
        ]));
        let (jpg_gap, _) = wrap_single_assertion("c2pa.hash.boxes", gap_boxes_cbor);
        let err_gap = PublicClaim::from_jpeg(&jpg_gap).unwrap_err();
        assert!(
            matches!(err_gap, C2paError::InvalidAssertion(_)),
            "expected InvalidAssertion for c2pa.hash.boxes with unlisted APP0 gap, got {err_gap:?}"
        );
    }

    // 2. Standalone `c2pa.hash.bmff.v3` and `c2pa.hash.collection.data` rejected cleanly.
    for lbl in ["c2pa.hash.bmff.v3", "c2pa.hash.collection.data", "c2pa.hash.fake"] {
        let (jpg, _) = wrap_single_assertion(lbl, cbor_encode(&Value::Map(Vec::new())));
        let err = PublicClaim::from_jpeg(&jpg).unwrap_err();
        assert!(
            matches!(err, C2paError::UnsupportedBinding(_)),
            "expected UnsupportedBinding for {lbl}, got {err:?}"
        );
    }

    // 3. `c2pa.hash.multi-asset` whose primary part uses `c2pa.hash.boxes.part`, `bmffBox`,
    //    `optional: true`, `sha384`, non-zero `byteOffset`, out-of-range exclusion, or missing
    //    non-optional secondary part must all be rejected.
    {
        // 3a. Primary part referencing `c2pa.hash.boxes.part`.
        let ma_boxes_part = cbor_encode(&Value::Map(vec![(
            Value::Text("parts".into()),
            Value::Array(vec![Value::Map(vec![
                (
                    Value::Text("location".into()),
                    Value::Map(vec![
                        (Value::Text("byteOffset".into()), Value::Integer(0.into())),
                        (Value::Text("length".into()), Value::Integer(500.into())),
                    ]),
                ),
                (
                    Value::Text("hashAssertion".into()),
                    Value::Text("self#jumbf=c2pa.assertions/c2pa.hash.boxes.part".into()),
                ),
            ])]),
        )]));
        let (jpg, _) = wrap_single_assertion("c2pa.hash.multi-asset", ma_boxes_part);
        let err = PublicClaim::from_jpeg(&jpg).unwrap_err();
        assert!(matches!(err, C2paError::UnsupportedBinding(_)), "got {err:?}");
    }
    {
        // 3b. Primary part using `bmffBox` locator.
        let ma_bmff = cbor_encode(&Value::Map(vec![(
            Value::Text("parts".into()),
            Value::Array(vec![Value::Map(vec![
                (
                    Value::Text("location".into()),
                    Value::Map(vec![(
                        Value::Text("bmffBox".into()),
                        Value::Text("/mdat".into()),
                    )]),
                ),
                (
                    Value::Text("hashAssertion".into()),
                    Value::Text("self#jumbf=c2pa.assertions/c2pa.hash.data.part".into()),
                ),
            ])]),
        )]));
        let (jpg, _) = wrap_single_assertion("c2pa.hash.multi-asset", ma_bmff);
        let err = PublicClaim::from_jpeg(&jpg).unwrap_err();
        assert!(matches!(err, C2paError::UnsupportedBinding(_)), "got {err:?}");
    }
    {
        // 3c. Primary part marked `optional: true`.
        let ma_opt = cbor_encode(&Value::Map(vec![(
            Value::Text("parts".into()),
            Value::Array(vec![Value::Map(vec![
                (
                    Value::Text("location".into()),
                    Value::Map(vec![
                        (Value::Text("byteOffset".into()), Value::Integer(0.into())),
                        (Value::Text("length".into()), Value::Integer(500.into())),
                    ]),
                ),
                (Value::Text("optional".into()), Value::Bool(true)),
                (
                    Value::Text("hashAssertion".into()),
                    Value::Text("self#jumbf=c2pa.assertions/c2pa.hash.data.part".into()),
                ),
            ])]),
        )]));
        let (jpg, _) = wrap_single_assertion("c2pa.hash.multi-asset", ma_opt);
        let err = PublicClaim::from_jpeg(&jpg).unwrap_err();
        assert!(matches!(err, C2paError::UnsupportedBinding(_)), "got {err:?}");
    }
    {
        // 3d. Primary part using `sha384` instead of `sha256`.
        let m_384 = build_multi_asset_manifest_box(
            "urn:c2pa:sha384",
            "iid:sha384",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            base.len() + 1500,
            64,
            true,
            "c2pa.hash.data.part",
            "sha384",
            &[(2, 1500)],
            &[0x44u8; 48],
            false,
            true,
            &[],
        );
        let app = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_384]), 1, 60000);
        let m_384 = build_multi_asset_manifest_box(
            "urn:c2pa:sha384",
            "iid:sha384",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            base.len() + app.len(),
            64,
            true,
            "c2pa.hash.data.part",
            "sha384",
            &[(2, app.len())],
            &[0x44u8; 48],
            false,
            true,
            &[],
        );
        let app = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_384]), 1, 60000);
        let mut jpg = Vec::new();
        jpg.extend_from_slice(&base[0..2]);
        jpg.extend_from_slice(&app);
        jpg.extend_from_slice(&base[2..]);
        let err = PublicClaim::from_jpeg(&jpg).unwrap_err();
        assert!(matches!(err, C2paError::UnsupportedBinding(_)), "got {err:?}");
    }
    {
        // 3e. Exclusion inside `c2pa.hash.data.part` extending past `primary_end` into gain map,
        //     and stripped required (`optional: false`) secondary part.
        let m_oob = build_multi_asset_manifest_box(
            "urn:c2pa:oob",
            "iid:oob",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            base.len() + 1500,
            100,
            false,
            "c2pa.hash.data.part",
            "sha256",
            &[(2, 1500), (base.len() + 1490, 50)],
            &[0x44u8; 32],
            false,
            true,
            &[],
        );
        let app = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_oob]), 1, 60000);
        let p_end = base.len() + app.len();
        let m_oob = build_multi_asset_manifest_box(
            "urn:c2pa:oob",
            "iid:oob",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            p_end,
            100,
            false,
            "c2pa.hash.data.part",
            "sha256",
            &[(2, app.len()), (p_end - 10, 50)],
            &[0x44u8; 32],
            false,
            true,
            &[],
        );
        let app = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_oob]), 1, 60000);
        let mut jpg = Vec::new();
        jpg.extend_from_slice(&base[0..2]);
        jpg.extend_from_slice(&app);
        jpg.extend_from_slice(&base[2..]);
        jpg.extend_from_slice(&[0u8; 100]);
        let err = PublicClaim::from_jpeg(&jpg).unwrap_err();
        assert!(matches!(err, C2paError::InvalidAssertion(_)), "got {err:?}");

        // Valid exclusions, but `optional: false` on secondary part and secondary part stripped!
        let m_req = build_multi_asset_manifest_box(
            "urn:c2pa:req",
            "iid:req",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            base.len() + 1500,
            100,
            false,
            "c2pa.hash.data.part",
            "sha256",
            &[(2, 1500)],
            &[0x44u8; 32],
            false,
            true,
            &[],
        );
        let app_r = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_req]), 1, 60000);
        let m_req = build_multi_asset_manifest_box(
            "urn:c2pa:req",
            "iid:req",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            base.len() + app_r.len(),
            100,
            false,
            "c2pa.hash.data.part",
            "sha256",
            &[(2, app_r.len())],
            &[0x44u8; 32],
            false,
            true,
            &[],
        );
        let app_r = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_req]), 1, 60000);
        let mut jpg_stripped = Vec::new();
        jpg_stripped.extend_from_slice(&base[0..2]);
        jpg_stripped.extend_from_slice(&app_r);
        jpg_stripped.extend_from_slice(&base[2..]);
        // Required 100 B secondary part omitted -> must reject!
        let err_req = PublicClaim::from_jpeg(&jpg_stripped).unwrap_err();
        assert!(matches!(err_req, C2paError::InvalidAssertion(_)), "got {err_req:?}");
    }
}

// =========================================================================
// Test 8: COSE unprotected header canonicalization, View(M), and crit headers
// =========================================================================

#[test]
fn cose_unprotected_header_canonicalized_and_unknown_crit_rejected() {
    use verbatim_c2pa::cose::parse_cose_sign1;

    let base = synthetic_jpeg(32, 32, 809);
    let cert = make_p256_cert(
        81,
        "CN=COSE Harden Leaf,O=Verbatim",
        "CN=COSE Harden Leaf,O=Verbatim",
        None,
        DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
    );
    let anchors = load_trust_anchors_pem(cert.cert_pem.as_bytes()).unwrap();
    let (signed_jpeg, _excl) = embed_signed_manifest(&base, &cert, "iid:cose-harden", 60000);
    let honest_claim = PublicClaim::from_jpeg(&signed_jpeg).expect("extract honest claim");
    let honest_view = honest_claim.view().expect("honest ClaimView");
    let honest_cv = verify_public_claim(&honest_claim, &anchors).expect("verify honest claim");
    assert!(honest_cv.is_fully_trusted());
    assert_eq!(honest_cv.view, honest_view);

    // 1. Mutate COSE_Sign1 unprotected header (`pad`, `pad2`, unverified `sigTst`, extra keys,
    //    and omitted outer Tag 18): `View(M)`, `canonicalize()`, and `ClaimVerification` must be
    //    completely invariant.
    let parsed_honest = parse_cose_sign1(&honest_claim.cose_sign1).unwrap();
    let malleated_unprotected = Value::Map(vec![
        (Value::Text("pad".into()), Value::Bytes(vec![0u8; 512])),
        (Value::Text("pad2".into()), Value::Bytes(vec![0xAAu8; 73])),
        (
            Value::Text("sigTst".into()),
            Value::Map(vec![(
                Value::Text("tstTokens".into()),
                Value::Array(vec![Value::Map(vec![(
                    Value::Text("val".into()),
                    Value::Bytes(vec![0x30, 0x00]),
                )])]),
            )]),
        ),
        (
            Value::Text("attacker_note".into()),
            Value::Text("unsigned-header-malleation".into()),
        ),
        (Value::Integer((-999).into()), Value::Bytes(vec![1, 2, 3, 4])),
    ]);
    // Untag outer CBOR tag 18 as well to confirm tag canonicalization.
    let malleated_cose = cbor_encode(&Value::Array(vec![
        Value::Bytes(parsed_honest.protected_bytes.clone()),
        malleated_unprotected,
        Value::Null,
        Value::Bytes(parsed_honest.signature.clone()),
    ]));
    let mut malleated_claim = honest_claim.clone();
    malleated_claim.cose_sign1 = malleated_cose;

    assert_ne!(malleated_claim.cose_sign1, honest_claim.cose_sign1);
    assert_eq!(
        malleated_claim.view().expect("malleated ClaimView"),
        honest_view,
        "View(M) must exclude all unsigned unprotected header fields"
    );
    assert_eq!(
        malleated_claim.canonicalize().expect("canonicalize malleated"),
        honest_claim.canonicalize().expect("canonicalize honest"),
        "canonicalized PublicClaim must strip all unsigned unprotected fields"
    );
    let malleated_cv =
        verify_public_claim(&malleated_claim, &anchors).expect("verify malleated claim");
    assert_eq!(
        malleated_cv, honest_cv,
        "no unsigned unprotected header byte may influence ClaimVerification"
    );

    // 2. C2PA v1 unprotected `x5chain`: `"x5chain"` single-bstr vs integer `33` array-of-bstr
    //    canonicalize to the exact same `COSE_Sign1`, `View(M)`, and `ClaimVerification`.
    let v1_prot = cbor_encode(&Value::Map(vec![(
        Value::Integer(1.into()),
        Value::Integer((-7).into()),
    )]));
    let v1_sig: P256Sig = cert
        .signing_key
        .sign(&encode_sig_structure(&v1_prot, &honest_claim.claim_cbor).unwrap());
    let v1_sig_bytes = v1_sig.to_bytes().to_vec();

    let v1_cose_text = cbor_encode(&Value::Tag(
        18,
        Box::new(Value::Array(vec![
            Value::Bytes(v1_prot.clone()),
            Value::Map(vec![
                (
                    Value::Text("x5chain".into()),
                    Value::Bytes(cert.cert_der.clone()),
                ),
                (Value::Text("pad".into()), Value::Bytes(vec![0u8; 64])),
            ]),
            Value::Null,
            Value::Bytes(v1_sig_bytes.clone()),
        ])),
    ));
    let v1_cose_int33 = cbor_encode(&Value::Array(vec![
        Value::Bytes(v1_prot.clone()),
        Value::Map(vec![
            (
                Value::Integer(33.into()),
                Value::Array(vec![Value::Bytes(cert.cert_der.clone())]),
            ),
            (
                Value::Text("extra".into()),
                Value::Integer(12345.into()),
            ),
        ]),
        Value::Null,
        Value::Bytes(v1_sig_bytes.clone()),
    ]));
    let mut v1_a = honest_claim.clone();
    v1_a.cose_sign1 = v1_cose_text.clone();
    let mut v1_b = honest_claim.clone();
    v1_b.cose_sign1 = v1_cose_int33;
    assert_eq!(v1_a.view().unwrap(), v1_b.view().unwrap());
    assert_eq!(v1_a.canonicalize().unwrap(), v1_b.canonicalize().unwrap());
    assert_eq!(
        verify_public_claim(&v1_a, &anchors).unwrap(),
        verify_public_claim(&v1_b, &anchors).unwrap()
    );

    // 2b. `extract_public_claim` (`PublicClaim::from_jpeg`) strips `pad`, `pad2`, and arbitrary
    //     unprotected keys at extraction time, keeping only normalized `(33, x5chain)` (when
    //     unprotected) and a parseable `sigTst`/`sigTst2` token.
    {
        let tsa_tmp = make_p256_cert_with_exts(
            82,
            "CN=Extract Strip TSA,O=Verbatim",
            "CN=Extract Strip TSA,O=Verbatim",
            None,
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
            Some(vec![
                KeyUsage(KeyUsages::DigitalSignature.into())
                    .to_extension(&Name::from_str("CN=Extract Strip TSA,O=Verbatim").unwrap(), &[])
                    .unwrap(),
                Extension {
                    extn_id: ObjectIdentifier::new_unwrap("2.5.29.37"),
                    critical: true,
                    extn_value: der::asn1::OctetString::new(
                        ExtendedKeyUsage(vec![OID_KP_TIME_STAMPING]).to_der().unwrap(),
                    )
                    .unwrap(),
                },
            ]),
        );
        let cs0 = encode_sigtst2_structure(&v1_prot, &v1_sig_bytes).unwrap();
        let imprint: [u8; 32] = Sha256::digest(&cs0).into();
        let tst_der = build_rfc3161_tst_token(
            &tsa_tmp,
            std::slice::from_ref(&tsa_tmp.cert_der),
            &imprint,
            DateTime::new(2026, 6, 1, 0, 0, 0).unwrap(),
        );
        let bloated_cose = cbor_encode(&Value::Array(vec![
            Value::Bytes(v1_prot.clone()),
            Value::Map(vec![
                (
                    Value::Text("x5chain".into()),
                    Value::Bytes(cert.cert_der.clone()),
                ),
                (Value::Text("pad".into()), Value::Bytes(vec![0u8; 256])),
                (Value::Text("pad2".into()), Value::Bytes(vec![0xFFu8; 64])),
                (
                    Value::Text("attacker_note".into()),
                    Value::Text("strip-me".into()),
                ),
                (Value::Integer((-777).into()), Value::Bytes(vec![9, 9, 9])),
                (
                    Value::Text("sigTst2".into()),
                    Value::Map(vec![
                        (
                            Value::Text("tstTokens".into()),
                            Value::Array(vec![Value::Map(vec![(
                                Value::Text("val".into()),
                                Value::Bytes(tst_der.clone()),
                            )])]),
                        ),
                        (
                            Value::Text("extra_tst_key".into()),
                            Value::Text("strip-me-too".into()),
                        ),
                    ]),
                ),
            ]),
            Value::Null,
            Value::Bytes(v1_sig_bytes.clone()),
        ]));
        let hd_box = make_box(*b"jumb", &honest_claim.hard_binding_assertion);
        let assertions_box = make_jumb(UUID_ASSERTION_STORE, "c2pa.assertions", &[hd_box]);
        let claim_box = make_jumb(
            UUID_CLAIM,
            "c2pa.claim.v2",
            &[make_box(*b"cbor", &honest_claim.claim_cbor)],
        );
        let sig_box = make_jumb(
            UUID_SIGNATURE,
            "c2pa.signature",
            &[make_box(*b"cbor", &bloated_cose)],
        );
        let m_box = make_jumb(
            UUID_STANDARD_MANIFEST,
            "urn:c2pa:strip-test",
            &[sig_box, claim_box, assertions_box],
        );
        let app11 = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_box]), 1, 60000);
        let mut bloated_jpg = Vec::new();
        bloated_jpg.extend_from_slice(&base[0..2]);
        bloated_jpg.extend_from_slice(&app11);
        bloated_jpg.extend_from_slice(&base[2..]);

        let extracted = PublicClaim::from_jpeg(&bloated_jpg).expect("extract stripped claim");
        assert!(extracted.cose_sign1.len() < bloated_cose.len());
        let decoded: Value = ciborium::from_reader(extracted.cose_sign1.as_slice()).unwrap();
        let Value::Tag(18, inner) = decoded else {
            panic!("expected Tag(18), got {decoded:?}");
        };
        let unprot = inner.as_array().unwrap()[1].as_map().unwrap();
        assert_eq!(
            unprot.len(),
            2,
            "only (33, x5chain) and sigTst2 may remain in unprotected map: {unprot:?}"
        );
        assert_eq!(unprot[0].0, Value::Integer(33.into()));
        assert_eq!(unprot[1].0, Value::Text("sigTst2".into()));
        assert_eq!(unprot[1].1.as_map().unwrap().len(), 1);
    }

    // 3. Critical COSE header (`crit`, parameter 2) enforcement.
    let make_signed_cose = |prot_entries: Vec<(Value, Value)>, unprot_entries: Vec<(Value, Value)>| {
        let prot = cbor_encode(&Value::Map(prot_entries));
        let sig: P256Sig = cert
            .signing_key
            .sign(&encode_sig_structure(&prot, &honest_claim.claim_cbor).unwrap());
        let cose = cbor_encode(&Value::Tag(
            18,
            Box::new(Value::Array(vec![
                Value::Bytes(prot),
                Value::Map(unprot_entries),
                Value::Null,
                Value::Bytes(sig.to_bytes().to_vec()),
            ])),
        ));
        let mut c = honest_claim.clone();
        c.cose_sign1 = cose;
        c
    };

    // 3a. Understood critical headers `[1, 33]` present in protected header -> accepted.
    let ok_crit = make_signed_cose(
        vec![
            (Value::Integer(1.into()), Value::Integer((-7).into())),
            (
                Value::Integer(2.into()),
                Value::Array(vec![Value::Integer(1.into()), Value::Integer(33.into())]),
            ),
            (
                Value::Integer(33.into()),
                Value::Array(vec![Value::Bytes(cert.cert_der.clone())]),
            ),
        ],
        vec![],
    );
    assert!(verify_public_claim(&ok_crit, &anchors).unwrap().is_fully_trusted());

    // 3b. Unknown critical integer header (`3` = content_type, or `-777`), unknown critical text
    //     header (`"c2pa.unknown"`), empty `crit` array, `crit` referencing a header only in
    //     `unprotected`, `crit` placed in `unprotected`, and duplicate keys must all be rejected.
    let bad_cose_cases = [
        // Unknown critical integer header 3 (content_type)
        make_signed_cose(
            vec![
                (Value::Integer(1.into()), Value::Integer((-7).into())),
                (
                    Value::Integer(2.into()),
                    Value::Array(vec![Value::Integer(3.into())]),
                ),
                (
                    Value::Integer(3.into()),
                    Value::Text("application/c2pa-claim-cbor".into()),
                ),
                (
                    Value::Integer(33.into()),
                    Value::Array(vec![Value::Bytes(cert.cert_der.clone())]),
                ),
            ],
            vec![],
        ),
        // Unknown critical text header
        make_signed_cose(
            vec![
                (Value::Integer(1.into()), Value::Integer((-7).into())),
                (
                    Value::Integer(2.into()),
                    Value::Array(vec![Value::Text("c2pa.unknown.ext".into())]),
                ),
                (
                    Value::Text("c2pa.unknown.ext".into()),
                    Value::Bool(true),
                ),
                (
                    Value::Integer(33.into()),
                    Value::Array(vec![Value::Bytes(cert.cert_der.clone())]),
                ),
            ],
            vec![],
        ),
        // Empty crit array
        make_signed_cose(
            vec![
                (Value::Integer(1.into()), Value::Integer((-7).into())),
                (Value::Integer(2.into()), Value::Array(vec![])),
                (
                    Value::Integer(33.into()),
                    Value::Array(vec![Value::Bytes(cert.cert_der.clone())]),
                ),
            ],
            vec![],
        ),
        // crit lists 33, but 33 is only in unprotected
        make_signed_cose(
            vec![
                (Value::Integer(1.into()), Value::Integer((-7).into())),
                (
                    Value::Integer(2.into()),
                    Value::Array(vec![Value::Integer(33.into())]),
                ),
            ],
            vec![(
                Value::Integer(33.into()),
                Value::Array(vec![Value::Bytes(cert.cert_der.clone())]),
            )],
        ),
        // crit placed in unprotected header (forbidden by RFC 9052 §3.1)
        make_signed_cose(
            vec![
                (Value::Integer(1.into()), Value::Integer((-7).into())),
                (
                    Value::Integer(33.into()),
                    Value::Array(vec![Value::Bytes(cert.cert_der.clone())]),
                ),
            ],
            vec![(
                Value::Integer(2.into()),
                Value::Array(vec![Value::Integer(1.into())]),
            )],
        ),
        // Duplicate key in protected header
        make_signed_cose(
            vec![
                (Value::Integer(1.into()), Value::Integer((-7).into())),
                (Value::Integer(1.into()), Value::Integer((-35).into())),
                (
                    Value::Integer(33.into()),
                    Value::Array(vec![Value::Bytes(cert.cert_der.clone())]),
                ),
            ],
            vec![],
        ),
    ];

    for (idx, bad) in bad_cose_cases.iter().enumerate() {
        let err = verify_public_claim(bad, &anchors)
            .expect_err(&format!("bad COSE case {idx} must be rejected"));
        assert!(
            matches!(err, C2paError::InvalidCose(_)),
            "case {idx}: expected InvalidCose, got {err:?}"
        );
    }
}

// =========================================================================
// Test 9: X.509 BasicConstraints / pathLen / KeyUsage / EKU & mandatory validity
// =========================================================================

/// Build a minimal valid RFC 3161 CMS `ContentInfo` (`SignedData` over `TSTInfo`) signed by
/// `tsa_leaf` (with `tsa_chain_certs` embedded in `SignedData.certificates`).
fn build_rfc3161_tst_token(
    tsa_leaf: &TestCert,
    embedded_certs_der: &[Vec<u8>],
    imprint_sha256: &[u8; 32],
    gen_time: DateTime,
) -> Vec<u8> {
    use der::asn1::{GeneralizedTime, OctetString};
    use der::{Header, Length, Tag};

    fn der_tlv(tag: u8, body: &[u8]) -> Vec<u8> {
        let mut out = vec![tag];
        let len = body.len();
        if len < 128 {
            out.push(len as u8);
        } else if len < 256 {
            out.extend_from_slice(&[0x81, len as u8]);
        } else {
            assert!(len < 65536);
            out.extend_from_slice(&[0x82, (len >> 8) as u8, len as u8]);
        }
        out.extend_from_slice(body);
        out
    }

    let oid_signed_data = ObjectIdentifier::new_unwrap("1.2.840.113549.1.7.2");
    let oid_tst_info = ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.16.1.4");
    let oid_sha256 = ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.2.1");
    let oid_content_type = ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.3");
    let oid_message_digest = ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.4");
    let oid_tsa_policy = ObjectIdentifier::new_unwrap("1.3.6.1.4.1.55555.1.1");

    let sha256_alg_der = AlgorithmIdentifierOwned {
        oid: oid_sha256,
        parameters: None,
    }
    .to_der()
    .unwrap();
    let ecdsa_sha256_alg_der = AlgorithmIdentifierOwned {
        oid: OID_ECDSA_WITH_SHA256,
        parameters: None,
    }
    .to_der()
    .unwrap();

    // TSTInfo ::= SEQUENCE { version INTEGER(1), policy OID, messageImprint, serial INTEGER, genTime }
    let mut mi_body = Vec::new();
    mi_body.extend_from_slice(&sha256_alg_der);
    mi_body.extend_from_slice(&OctetString::new(*imprint_sha256).unwrap().to_der().unwrap());
    let mi_der = der_tlv(0x30, &mi_body);

    let mut tst_body = Vec::new();
    tst_body.extend_from_slice(&[0x02, 0x01, 0x01]); // version = 1
    tst_body.extend_from_slice(&oid_tsa_policy.to_der().unwrap());
    tst_body.extend_from_slice(&mi_der);
    tst_body.extend_from_slice(&[0x02, 0x01, 0x2A]); // serialNumber = 42
    tst_body.extend_from_slice(
        &GeneralizedTime::from_date_time(gen_time)
            .to_der()
            .unwrap(),
    );
    let tst_info_der = der_tlv(0x30, &tst_body);
    let tst_digest: [u8; 32] = Sha256::digest(&tst_info_der).into();

    // signedAttrs: Attribute(contentType = OID_TST_INFO), Attribute(messageDigest = tst_digest)
    let attr_ct = {
        let val_set = der_tlv(0x31, &oid_tst_info.to_der().unwrap());
        let mut b = oid_content_type.to_der().unwrap();
        b.extend_from_slice(&val_set);
        der_tlv(0x30, &b)
    };
    let attr_md = {
        let md_os = OctetString::new(tst_digest).unwrap().to_der().unwrap();
        let val_set = der_tlv(0x31, &md_os);
        let mut b = oid_message_digest.to_der().unwrap();
        b.extend_from_slice(&val_set);
        der_tlv(0x30, &b)
    };
    // Order DER SET OF elements by encoded bytes so DER is canonical.
    let mut attrs = [attr_ct, attr_md];
    attrs.sort();
    let mut attrs_body = Vec::new();
    for a in &attrs {
        attrs_body.extend_from_slice(a);
    }

    // Sign universal SET OF (0x31 || len || attrs_body) per RFC 5652 §5.4.
    let set_hdr = Header::new(Tag::Set, Length::try_from(attrs_body.len()).unwrap())
        .unwrap()
        .to_der()
        .unwrap();
    let mut attrs_for_sig = set_hdr;
    attrs_for_sig.extend_from_slice(&attrs_body);
    let cms_sig: DerSignature = tsa_leaf.signing_key.sign(&attrs_for_sig);

    // SignerIdentifier: IssuerAndSerialNumber from `tsa_leaf`.
    let leaf_parsed = Certificate::from_der(&tsa_leaf.cert_der).unwrap();
    let mut ias_body = leaf_parsed.tbs_certificate.issuer.to_der().unwrap();
    ias_body.extend_from_slice(&leaf_parsed.tbs_certificate.serial_number.to_der().unwrap());
    let ias_der = der_tlv(0x30, &ias_body);

    // SignerInfo ::= SEQUENCE { version(1), sid, digestAlg, [0] IMPLICIT signedAttrs, sigAlg, sig }
    let mut si_body = vec![0x02, 0x01, 0x01];
    si_body.extend_from_slice(&ias_der);
    si_body.extend_from_slice(&sha256_alg_der);
    si_body.extend_from_slice(&der_tlv(0xA0, &attrs_body));
    si_body.extend_from_slice(&ecdsa_sha256_alg_der);
    si_body.extend_from_slice(&OctetString::new(cms_sig.as_bytes()).unwrap().to_der().unwrap());
    let signer_infos_der = der_tlv(0x31, &der_tlv(0x30, &si_body));

    // EncapsulatedContentInfo ::= SEQUENCE { OID_TST_INFO, [0] EXPLICIT OCTET STRING(tst_info_der) }
    let e_oct = OctetString::new(tst_info_der).unwrap().to_der().unwrap();
    let mut eci_body = oid_tst_info.to_der().unwrap();
    eci_body.extend_from_slice(&der_tlv(0xA0, &e_oct));
    let eci_der = der_tlv(0x30, &eci_body);

    // SignedData ::= SEQUENCE { version(3), digestAlgorithms, encapContentInfo, [0] certs, signerInfos }
    let mut sd_body = vec![0x02, 0x01, 0x03];
    sd_body.extend_from_slice(&der_tlv(0x31, &sha256_alg_der));
    sd_body.extend_from_slice(&eci_der);
    if !embedded_certs_der.is_empty() {
        let mut certs_concat = Vec::new();
        for c in embedded_certs_der {
            certs_concat.extend_from_slice(c);
        }
        sd_body.extend_from_slice(&der_tlv(0xA0, &certs_concat));
    }
    sd_body.extend_from_slice(&signer_infos_der);
    let sd_der = der_tlv(0x30, &sd_body);

    // ContentInfo ::= SEQUENCE { OID_SIGNED_DATA, [0] EXPLICIT SignedData }
    let mut ci_body = oid_signed_data.to_der().unwrap();
    ci_body.extend_from_slice(&der_tlv(0xA0, &sd_der));
    der_tlv(0x30, &ci_body)
}

#[test]
fn x509_chain_constraints_eku_and_mandatory_validity() {
    let base = synthetic_jpeg(32, 32, 910);
    let asset_hash = [0x77u8; 32];
    let t_now = DateTime::new(2026, 11, 22, 0, 0, 0).unwrap();
    let opts_now = ClaimVerifyOptions {
        tsa_trust_anchors: Vec::new(),
        verification_time: Some(t_now),
        ..Default::default()
    };

    let build_claim_for_chain = |leaf: &TestCert, chain_der: &[Vec<u8>]| -> PublicClaim {
        let m_box = build_c2pa_v2_manifest_box(
            "urn:c2pa:x509-test",
            "iid:x509-test",
            &leaf.signing_key,
            chain_der,
            &[(2, 500)],
            &asset_hash,
            None,
            None,
        );
        let store = make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_box]);
        let app11 = wrap_app11(&store, 1, 60000);
        let mut jpg = Vec::new();
        jpg.extend_from_slice(&base[0..2]);
        jpg.extend_from_slice(&app11);
        jpg.extend_from_slice(&base[2..]);
        PublicClaim::from_jpeg(&jpg).expect("extract claim")
    };

    // 1. End-entity certificate used as CA MUST FAIL (both as an intermediate in `x5chain` and
    //    when placed directly in `trust_anchors` to sign a child rogue leaf).
    {
        let root_ca = make_p256_ca_cert(
            101,
            "CN=Honest Root CA,O=Verbatim",
            "CN=Honest Root CA,O=Verbatim",
            None,
            DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2030, 1, 1, 0, 0, 0).unwrap(),
            None,
        );
        // End-entity cert issued by `root_ca` (`cA = FALSE`, even if attacker-friendly KeyCertSign
        // were set or normal leaf KeyUsage is set).
        let ee_dn = Name::from_str("CN=Compromised End Entity,O=Verbatim").unwrap();
        let ee_as_ca = make_p256_cert_with_exts(
            102,
            "CN=Compromised End Entity,O=Verbatim",
            "CN=Honest Root CA,O=Verbatim",
            Some(&root_ca.signing_key),
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
            Some(vec![
                BasicConstraints {
                    ca: false,
                    path_len_constraint: None,
                }
                .to_extension(&ee_dn, &[])
                .unwrap(),
                KeyUsage(KeyUsages::DigitalSignature | KeyUsages::KeyCertSign)
                    .to_extension(&ee_dn, &[])
                    .unwrap(),
            ]),
        );
        let rogue_leaf = make_p256_cert(
            103,
            "CN=Rogue Camera Leaf,O=Attacker",
            "CN=Compromised End Entity,O=Verbatim",
            Some(&ee_as_ca.signing_key),
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
        );

        let root_anchors = load_trust_anchors_pem(root_ca.cert_pem.as_bytes()).unwrap();
        let claim_3 = build_claim_for_chain(
            &rogue_leaf,
            &[
                rogue_leaf.cert_der.clone(),
                ee_as_ca.cert_der.clone(),
                root_ca.cert_der.clone(),
            ],
        );
        let cv = verify_public_claim_with_options(&claim_3, &root_anchors, &opts_now).unwrap();
        assert!(
            matches!(cv.chain, ChainStatus::InvalidLink { index: 0, ref reason } if reason.contains("cA=false")),
            "end-entity used as intermediate CA must fail BasicConstraints cA=true: {:?}",
            cv.chain
        );
        assert!(!cv.is_cryptographically_valid());
        assert!(!cv.is_fully_trusted());

        // Also reject if `ee_as_ca` has NO BasicConstraints extension at all.
        let ee_no_bc = make_p256_cert_with_exts(
            104,
            "CN=No-BC Intermediate,O=Verbatim",
            "CN=Honest Root CA,O=Verbatim",
            Some(&root_ca.signing_key),
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
            Some(vec![
                KeyUsage(KeyUsages::KeyCertSign.into())
                    .to_extension(&Name::from_str("CN=No-BC Intermediate,O=Verbatim").unwrap(), &[])
                    .unwrap(),
            ]),
        );
        let rogue_leaf2 = make_p256_cert(
            105,
            "CN=Rogue Leaf 2,O=Attacker",
            "CN=No-BC Intermediate,O=Verbatim",
            Some(&ee_no_bc.signing_key),
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
        );
        let claim_no_bc = build_claim_for_chain(
            &rogue_leaf2,
            &[rogue_leaf2.cert_der.clone(), ee_no_bc.cert_der.clone()],
        );
        let cv_no_bc =
            verify_public_claim_with_options(&claim_no_bc, &root_anchors, &opts_now).unwrap();
        assert!(matches!(cv_no_bc.chain, ChainStatus::InvalidLink { index: 0, .. }));
        assert!(!cv_no_bc.is_cryptographically_valid());

        // Also reject if `ee_as_ca` is passed directly in `trust_anchors` to sign `rogue_leaf`.
        let ee_anchors = load_trust_anchors_pem(ee_as_ca.cert_pem.as_bytes()).unwrap();
        let claim_1 = build_claim_for_chain(&rogue_leaf, std::slice::from_ref(&rogue_leaf.cert_der));
        let cv_ee_anchor =
            verify_public_claim_with_options(&claim_1, &ee_anchors, &opts_now).unwrap();
        assert!(matches!(
            cv_ee_anchor.trust_anchor,
            TrustAnchorStatus::Untrusted { .. }
        ));
        assert!(!cv_ee_anchor.is_fully_trusted());
    }

    // 2. CA with `cA=true` but missing `KeyUsage::keyCertSign`, and `pathLenConstraint` enforcement.
    {
        let ca_dn = Name::from_str("CN=CA Without KeyCertSign,O=Verbatim").unwrap();
        let ca_no_kcs = make_p256_cert_with_exts(
            106,
            "CN=CA Without KeyCertSign,O=Verbatim",
            "CN=CA Without KeyCertSign,O=Verbatim",
            None,
            DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2030, 1, 1, 0, 0, 0).unwrap(),
            Some(vec![
                BasicConstraints {
                    ca: true,
                    path_len_constraint: None,
                }
                .to_extension(&ca_dn, &[])
                .unwrap(),
                KeyUsage(KeyUsages::DigitalSignature.into())
                    .to_extension(&ca_dn, &[])
                    .unwrap(),
            ]),
        );
        let leaf = make_p256_cert(
            107,
            "CN=Leaf Under Bad KU CA,O=Verbatim",
            "CN=CA Without KeyCertSign,O=Verbatim",
            Some(&ca_no_kcs.signing_key),
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
        );
        let anchors = load_trust_anchors_pem(ca_no_kcs.cert_pem.as_bytes()).unwrap();
        let c = build_claim_for_chain(&leaf, &[leaf.cert_der.clone(), ca_no_kcs.cert_der.clone()]);
        let cv = verify_public_claim_with_options(&c, &anchors, &opts_now).unwrap();
        assert!(
            matches!(cv.chain, ChainStatus::InvalidLink { index: 0, ref reason } if reason.contains("keyCertSign")),
            "CA without keyCertSign must fail: {:?}",
            cv.chain
        );

        // pathLenConstraint = 0 on Root CA forbids an intermediate CA below it, while pathLen = 1 allows 1 ICA.
        let root_pl0 = make_p256_ca_cert(
            108,
            "CN=Root PL0,O=Verbatim",
            "CN=Root PL0,O=Verbatim",
            None,
            DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2030, 1, 1, 0, 0, 0).unwrap(),
            Some(0),
        );
        let ica_under_pl0 = make_p256_ca_cert(
            109,
            "CN=Sub ICA,O=Verbatim",
            "CN=Root PL0,O=Verbatim",
            Some(&root_pl0.signing_key),
            DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2030, 1, 1, 0, 0, 0).unwrap(),
            None,
        );
        let leaf_pl0 = make_p256_cert(
            110,
            "CN=Leaf Under Sub ICA,O=Verbatim",
            "CN=Sub ICA,O=Verbatim",
            Some(&ica_under_pl0.signing_key),
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
        );
        let pl0_anchors = load_trust_anchors_pem(root_pl0.cert_pem.as_bytes()).unwrap();
        let c_pl0_in_chain = build_claim_for_chain(
            &leaf_pl0,
            &[
                leaf_pl0.cert_der.clone(),
                ica_under_pl0.cert_der.clone(),
                root_pl0.cert_der.clone(),
            ],
        );
        let cv_pl0 =
            verify_public_claim_with_options(&c_pl0_in_chain, &pl0_anchors, &opts_now).unwrap();
        assert!(
            matches!(cv_pl0.chain, ChainStatus::InvalidLink { index: 1, ref reason } if reason.contains("pathLenConstraint")),
            "Root pathLen=0 with subordinate ICA in x5chain must fail: {:?}",
            cv_pl0.chain
        );
        // Same violation when Root(pathLen=0) is only in `trust_anchors` and `x5chain = [leaf, ica]`.
        let c_pl0_ext = build_claim_for_chain(
            &leaf_pl0,
            &[leaf_pl0.cert_der.clone(), ica_under_pl0.cert_der.clone()],
        );
        let cv_pl0_ext =
            verify_public_claim_with_options(&c_pl0_ext, &pl0_anchors, &opts_now).unwrap();
        assert!(matches!(
            cv_pl0_ext.trust_anchor,
            TrustAnchorStatus::Untrusted { .. }
        ));

        // Positive control: Root(pathLen=1) -> ICA(pathLen=0) -> Leaf MUST succeed!
        let root_pl1 = make_p256_ca_cert(
            111,
            "CN=Root PL1,O=Verbatim",
            "CN=Root PL1,O=Verbatim",
            None,
            DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2030, 1, 1, 0, 0, 0).unwrap(),
            Some(1),
        );
        let ica_pl0 = make_p256_ca_cert(
            112,
            "CN=ICA PL0,O=Verbatim",
            "CN=Root PL1,O=Verbatim",
            Some(&root_pl1.signing_key),
            DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2030, 1, 1, 0, 0, 0).unwrap(),
            Some(0),
        );
        let leaf_ok = make_p256_cert(
            113,
            "CN=Leaf PL OK,O=Verbatim",
            "CN=ICA PL0,O=Verbatim",
            Some(&ica_pl0.signing_key),
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
        );
        let pl1_anchors = load_trust_anchors_pem(root_pl1.cert_pem.as_bytes()).unwrap();
        let c_pl_ok = build_claim_for_chain(
            &leaf_ok,
            &[
                leaf_ok.cert_der.clone(),
                ica_pl0.cert_der.clone(),
                root_pl1.cert_der.clone(),
            ],
        );
        let cv_pl_ok =
            verify_public_claim_with_options(&c_pl_ok, &pl1_anchors, &opts_now).unwrap();
        assert!(cv_pl_ok.is_fully_trusted(), "got {cv_pl_ok:?}");
    }

    // 3. Leaf KeyUsage (`digitalSignature`), C2PA EKU, `cA=false`, and unknown critical extensions.
    {
        let ca = make_p256_ca_cert(
            114,
            "CN=Leaf Profile CA,O=Verbatim",
            "CN=Leaf Profile CA,O=Verbatim",
            None,
            DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2030, 1, 1, 0, 0, 0).unwrap(),
            None,
        );
        let ca_anchors = load_trust_anchors_pem(ca.cert_pem.as_bytes()).unwrap();
        let leaf_dn = Name::from_str("CN=Profile Test Leaf,O=Verbatim").unwrap();

        let oid_server_auth = ObjectIdentifier::new_unwrap("1.3.6.1.5.5.7.3.1");
        let oid_any_eku = ObjectIdentifier::new_unwrap("2.5.29.37.0");
        let oid_unknown_crit = ObjectIdentifier::new_unwrap("1.3.6.1.4.1.99999.77.1");

        // Reject: missing KeyUsage, KeyUsage without digitalSignature, leaf with cA=true,
        // omitted EKU under strict verification, non-C2PA EKU (serverAuth), anyExtendedKeyUsage,
        // TSA EKU on claim leaf, unknown critical ext.
        let bad_leaf_ext_sets: Vec<Option<Vec<Extension>>> = vec![
            None,
            Some(vec![
                KeyUsage(KeyUsages::KeyEncipherment.into())
                    .to_extension(&leaf_dn, &[])
                    .unwrap(),
            ]),
            Some(vec![
                BasicConstraints {
                    ca: true,
                    path_len_constraint: None,
                }
                .to_extension(&leaf_dn, &[])
                .unwrap(),
                KeyUsage(KeyUsages::DigitalSignature | KeyUsages::KeyCertSign)
                    .to_extension(&leaf_dn, &[])
                    .unwrap(),
            ]),
            Some(vec![
                KeyUsage(KeyUsages::DigitalSignature.into())
                    .to_extension(&leaf_dn, &[])
                    .unwrap(),
            ]),
            Some(vec![
                KeyUsage(KeyUsages::DigitalSignature.into())
                    .to_extension(&leaf_dn, &[])
                    .unwrap(),
                ExtendedKeyUsage(vec![oid_server_auth])
                    .to_extension(&leaf_dn, &[])
                    .unwrap(),
            ]),
            Some(vec![
                KeyUsage(KeyUsages::DigitalSignature.into())
                    .to_extension(&leaf_dn, &[])
                    .unwrap(),
                ExtendedKeyUsage(vec![oid_any_eku, OID_KP_DOCUMENT_SIGNING])
                    .to_extension(&leaf_dn, &[])
                    .unwrap(),
            ]),
            Some(vec![
                KeyUsage(KeyUsages::DigitalSignature.into())
                    .to_extension(&leaf_dn, &[])
                    .unwrap(),
                ExtendedKeyUsage(vec![OID_KP_TIME_STAMPING])
                    .to_extension(&leaf_dn, &[])
                    .unwrap(),
            ]),
            Some(vec![
                KeyUsage(KeyUsages::DigitalSignature.into())
                    .to_extension(&leaf_dn, &[])
                    .unwrap(),
                Extension {
                    extn_id: oid_unknown_crit,
                    critical: true,
                    extn_value: der::asn1::OctetString::new([0x05, 0x00]).unwrap(),
                },
            ]),
        ];

        for (idx, exts) in bad_leaf_ext_sets.into_iter().enumerate() {
            let bad_leaf = make_p256_cert_with_exts(
                115 + idx as u8,
                "CN=Profile Test Leaf,O=Verbatim",
                "CN=Leaf Profile CA,O=Verbatim",
                Some(&ca.signing_key),
                DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
                DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
                exts,
            );
            let c = build_claim_for_chain(&bad_leaf, &[bad_leaf.cert_der.clone(), ca.cert_der.clone()]);
            let cv = verify_public_claim_with_options(&c, &ca_anchors, &opts_now).unwrap();
            assert!(
                matches!(cv.chain, ChainStatus::InvalidCertificate { index: 0, .. }),
                "bad leaf case {idx} must be rejected: {:?}",
                cv.chain
            );
            assert!(!cv.is_cryptographically_valid());
        }

        // Accept: C2PA v1 `emailProtection` EKU under strict verification, and omitted EKU only
        // when explicitly opted in via `with_allow_missing_leaf_eku(true)`.
        let email_leaf = make_p256_cert_with_exts(
            125,
            "CN=Profile Test Leaf,O=Verbatim",
            "CN=Leaf Profile CA,O=Verbatim",
            Some(&ca.signing_key),
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
            Some(vec![
                KeyUsage(KeyUsages::DigitalSignature.into())
                    .to_extension(&leaf_dn, &[])
                    .unwrap(),
                ExtendedKeyUsage(vec![OID_KP_EMAIL_PROTECTION])
                    .to_extension(&leaf_dn, &[])
                    .unwrap(),
            ]),
        );
        let c_email = build_claim_for_chain(&email_leaf, &[email_leaf.cert_der.clone(), ca.cert_der.clone()]);
        let cv_email = verify_public_claim_with_options(&c_email, &ca_anchors, &opts_now).unwrap();
        assert!(cv_email.is_fully_trusted(), "valid emailProtection leaf rejected: {cv_email:?}");

        let no_eku_leaf = make_p256_cert_with_exts(
            126,
            "CN=Profile Test Leaf,O=Verbatim",
            "CN=Leaf Profile CA,O=Verbatim",
            Some(&ca.signing_key),
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
            Some(vec![
                KeyUsage(KeyUsages::DigitalSignature.into())
                    .to_extension(&leaf_dn, &[])
                    .unwrap(),
            ]),
        );
        let c_no_eku = build_claim_for_chain(&no_eku_leaf, &[no_eku_leaf.cert_der.clone(), ca.cert_der.clone()]);
        let cv_no_eku_strict = verify_public_claim_with_options(&c_no_eku, &ca_anchors, &opts_now).unwrap();
        assert!(matches!(
            cv_no_eku_strict.chain,
            ChainStatus::InvalidCertificate { index: 0, ref reason } if reason.contains("missing required ExtendedKeyUsage")
        ));
        let opts_legacy_eku = ClaimVerifyOptions {
            tsa_trust_anchors: Vec::new(),
            verification_time: opts_now.verification_time,
            allow_missing_leaf_eku: true,
        };
        let cv_no_eku_legacy =
            verify_public_claim_with_options(&c_no_eku, &ca_anchors, &opts_legacy_eku).unwrap();
        assert!(cv_no_eku_legacy.is_fully_trusted(), "legacy EKU opt-out failed: {cv_no_eku_legacy:?}");
    }

    // 4. Expired leaf WITHOUT TSA (sigTst absent or stripped) MUST FAIL, and expired leaf WITH a
    //    verified RFC 3161 TSA token MUST SUCCEED (while untrusted/mismatched TSA tokens FAIL).
    {
        let cam_ca = make_p256_ca_cert(
            130,
            "CN=Camera Root CA,O=Verbatim",
            "CN=Camera Root CA,O=Verbatim",
            None,
            DateTime::new(2020, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2035, 1, 1, 0, 0, 0).unwrap(),
            None,
        );
        // Leaf valid ONLY in 2024-01-01 .. 2025-01-01 (expired at t_now = 2026-11-22 AND at real wall clock).
        let expired_leaf = make_p256_cert(
            131,
            "CN=2024 Camera Leaf,O=Verbatim",
            "CN=Camera Root CA,O=Verbatim",
            Some(&cam_ca.signing_key),
            DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
        );
        let cam_anchors = load_trust_anchors_pem(cam_ca.cert_pem.as_bytes()).unwrap();
        let (signed_expired_jpg, excl) =
            embed_signed_manifest(&base, &expired_leaf, "iid:expired-no-tsa", 60000);
        // Rebuild claim with full [expired_leaf, cam_ca] chain.
        let orig_claim = PublicClaim::from_jpeg(&signed_expired_jpg).unwrap();
        let parsed_orig_cose =
            verbatim_c2pa::cose::parse_cose_sign1(&orig_claim.cose_sign1).unwrap();
        let prot = cbor_encode(&Value::Map(vec![
            (Value::Integer(1.into()), Value::Integer((-7).into())),
            (
                Value::Integer(33.into()),
                Value::Array(vec![
                    Value::Bytes(expired_leaf.cert_der.clone()),
                    Value::Bytes(cam_ca.cert_der.clone()),
                ]),
            ),
        ]));
        let sig: P256Sig = expired_leaf
            .signing_key
            .sign(&encode_sig_structure(&prot, &orig_claim.claim_cbor).unwrap());
        let sig_bytes = sig.to_bytes().to_vec();
        let _ = parsed_orig_cose;

        let make_cose_with_unprot = |unprot: Vec<(Value, Value)>| -> PublicClaim {
            let cose = cbor_encode(&Value::Tag(
                18,
                Box::new(Value::Array(vec![
                    Value::Bytes(prot.clone()),
                    Value::Map(unprot),
                    Value::Null,
                    Value::Bytes(sig_bytes.clone()),
                ])),
            ));
            PublicClaim::new(
                orig_claim.claim_cbor.clone(),
                cose,
                orig_claim.hard_binding_assertion.clone(),
            )
        };

        let expired_no_tsa = make_cose_with_unprot(vec![]);

        // 4a. Default wall-clock verification AND pinned 2026 verification without TSA -> MUST FAIL!
        let cv_wall = verify_public_claim(&expired_no_tsa, &cam_anchors).unwrap();
        assert!(
            matches!(
                cv_wall.leaf_validity,
                TimeStatus::OutsideValidity {
                    source: "verification_time",
                    ..
                }
            ),
            "expired leaf without TSA must fail at verification_time, got {:?}",
            cv_wall.leaf_validity
        );
        assert!(!cv_wall.is_cryptographically_valid());
        assert!(!cv_wall.is_fully_trusted());

        // End-to-end `verify_provenance_with_options` must also reject the expired leaf!
        let edit = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });
        let (stmt, public, proof) =
            prove_edit_mode(&signed_expired_jpg, &[excl], edit, ProofMode::ZeroKnowledge)
                .expect("prove ZK on expired-leaf JPEG");
        let params = stmt.header.check().unwrap();
        let edited_bytes = stmt
            .edit
            .plan(&params)
            .unwrap()
            .write_jpeg(&params, &public.blocks)
            .unwrap();
        let stmt_json =
            StatementFile::new(ProofMode::ZeroKnowledge, &stmt, &public.digest).to_json();
        let proof_bytes = proof.to_bytes();

        let prov_err = verify_provenance(
            &proof_bytes,
            &stmt_json,
            &edited_bytes,
            &expired_no_tsa.to_cbor().unwrap(),
            Some(cam_ca.cert_pem.as_bytes()),
        )
        .expect_err("verify_provenance must reject expired leaf without TSA");
        assert!(
            matches!(prov_err, ProvenanceError::ClaimRejected { ref reason, .. } if reason.contains("invalid at verification_time")),
            "expected ClaimRejected for expired leaf, got {prov_err:?}"
        );

        // 4b. Trusted RFC 3161 TSA token at `gen_time = 2024-06-15` -> ACCEPTED when TSA anchor is
        //     supplied, and REJECTED if TSA anchor is absent/wrong or `messageImprint` mismatches!
        let tsa_ca = make_p256_ca_cert(
            132,
            "CN=Trusted TSA Root CA,O=Verbatim",
            "CN=Trusted TSA Root CA,O=Verbatim",
            None,
            DateTime::new(2020, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2035, 1, 1, 0, 0, 0).unwrap(),
            Some(0),
        );
        let tsa_leaf_dn = Name::from_str("CN=Trusted TSA Responder,O=Verbatim").unwrap();
        let tsa_leaf = make_p256_cert_with_exts(
            133,
            "CN=Trusted TSA Responder,O=Verbatim",
            "CN=Trusted TSA Root CA,O=Verbatim",
            Some(&tsa_ca.signing_key),
            DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2026, 1, 1, 0, 0, 0).unwrap(),
            Some(vec![
                BasicConstraints {
                    ca: false,
                    path_len_constraint: None,
                }
                .to_extension(&tsa_leaf_dn, &[])
                .unwrap(),
                KeyUsage(KeyUsages::DigitalSignature.into())
                    .to_extension(&tsa_leaf_dn, &[])
                    .unwrap(),
                // RFC 3161 §2.3: ExtendedKeyUsage MUST be critical and contain ONLY id-kp-timeStamping.
                Extension {
                    extn_id: ObjectIdentifier::new_unwrap("2.5.29.37"),
                    critical: true,
                    extn_value: der::asn1::OctetString::new(
                        ExtendedKeyUsage(vec![OID_KP_TIME_STAMPING]).to_der().unwrap(),
                    )
                    .unwrap(),
                },
            ]),
        );

        let cs0 = encode_sigtst2_structure(&prot, &sig_bytes).unwrap();
        let imprint: [u8; 32] = Sha256::digest(&cs0).into();
        let gen_time = DateTime::new(2024, 6, 15, 12, 0, 0).unwrap();
        let tst_der = build_rfc3161_tst_token(
            &tsa_leaf,
            std::slice::from_ref(&tsa_leaf.cert_der),
            &imprint,
            gen_time,
        );
        let claim_with_tsa = make_cose_with_unprot(vec![(
            Value::Text("sigTst2".into()),
            Value::Map(vec![(
                Value::Text("tstTokens".into()),
                Value::Array(vec![Value::Map(vec![(
                    Value::Text("val".into()),
                    Value::Bytes(tst_der.clone()),
                )])]),
            )]),
        )]);

        // Without `tsa_trust_anchors`, `sigTst2` is untrusted -> excluded from View(M) and
        // still rejected at verification_time!
        assert_eq!(claim_with_tsa.view().unwrap().rfc3161_token, None);
        let cv_untrusted_tsa =
            verify_public_claim_with_options(&claim_with_tsa, &cam_anchors, &opts_now).unwrap();
        assert_eq!(cv_untrusted_tsa.view.rfc3161_token, None);
        assert!(matches!(
            cv_untrusted_tsa.leaf_validity,
            TimeStatus::OutsideValidity {
                source: "verification_time",
                ..
            }
        ));
        assert!(!cv_untrusted_tsa.is_cryptographically_valid());

        // With `tsa_trust_anchors = [tsa_ca]`, `sigTst2` verifies, enters View(M), and anchors
        // leaf validity at 2024-06-15!
        let tsa_anchors = load_trust_anchors_pem(tsa_ca.cert_pem.as_bytes()).unwrap();
        let opts_with_tsa = ClaimVerifyOptions {
            tsa_trust_anchors: tsa_anchors.clone(),
            verification_time: Some(t_now),
            ..Default::default()
        };
        let cv_verified_tsa =
            verify_public_claim_with_options(&claim_with_tsa, &cam_anchors, &opts_with_tsa)
                .unwrap();
        assert_eq!(
            cv_verified_tsa.view.rfc3161_token,
            Some(verbatim_c2pa::VerifiedTimestampToken {
                source: "sigTst2",
                token_der: tst_der.clone(),
            })
        );
        assert_eq!(
            claim_with_tsa
                .view_with_tsa_anchors(&tsa_anchors)
                .unwrap(),
            cv_verified_tsa.view
        );
        assert_eq!(
            cv_verified_tsa.leaf_validity,
            TimeStatus::ValidAtTimestamp {
                source: "sigTst2",
                timestamp: gen_time,
                not_before: DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
                not_after: DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            }
        );
        assert!(cv_verified_tsa.is_fully_trusted());

        let prov_ok = verify_provenance_with_options(
            &proof_bytes,
            &stmt_json,
            &edited_bytes,
            &claim_with_tsa.to_cbor().unwrap(),
            Some(cam_ca.cert_pem.as_bytes()),
            VerifyOptions::strict()
                .with_tsa_trust_anchors(tsa_anchors.clone())
                .with_verification_time(t_now),
        )
        .expect("expired leaf with verified RFC 3161 TSA token must succeed");
        assert!(prov_ok.is_trusted());

        // Wrong messageImprint (replayed TSA token from another signature) -> rejected and
        // excluded from View(M)!
        let wrong_imprint = [0xFFu8; 32];
        let bad_tst_der = build_rfc3161_tst_token(
            &tsa_leaf,
            std::slice::from_ref(&tsa_leaf.cert_der),
            &wrong_imprint,
            gen_time,
        );
        let claim_bad_imprint = make_cose_with_unprot(vec![(
            Value::Text("sigTst2".into()),
            Value::Map(vec![(
                Value::Text("tstTokens".into()),
                Value::Array(vec![Value::Map(vec![(
                    Value::Text("val".into()),
                    Value::Bytes(bad_tst_der),
                )])]),
            )]),
        )]);
        let cv_bad_imprint =
            verify_public_claim_with_options(&claim_bad_imprint, &cam_anchors, &opts_with_tsa)
                .unwrap();
        assert_eq!(cv_bad_imprint.view.rfc3161_token, None);
        assert!(matches!(
            cv_bad_imprint.leaf_validity,
            TimeStatus::InvalidTimestamp {
                source: "sigTst2",
                ..
            }
        ));
        assert!(!cv_bad_imprint.is_cryptographically_valid());
    }
}

// =========================================================================
// Test 10: Verifier policy enforces ZK ProofMode and rejects Clear downgrade
// =========================================================================

#[test]
fn proof_mode_downgrade_rejected_by_policy() {
    use verbatim_c2pa::{verify_provenance_parsed, verify_provenance_parsed_with_options};

    let base = synthetic_jpeg(32, 32, 950);
    let ca = make_p256_ca_cert(
        140,
        "CN=Mode Policy Root CA,O=Verbatim",
        "CN=Mode Policy Root CA,O=Verbatim",
        None,
        DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2030, 1, 1, 0, 0, 0).unwrap(),
        None,
    );
    let leaf = make_p256_cert(
        141,
        "CN=Mode Policy Leaf,O=Verbatim",
        "CN=Mode Policy Root CA,O=Verbatim",
        Some(&ca.signing_key),
        DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
    );
    let anchors = load_trust_anchors_pem(ca.cert_pem.as_bytes()).unwrap();

    // Build signed JPEG with [leaf, ca] chain.
    let rest = &base[2..];
    let mut hasher = Sha256::new();
    hasher.update(&base[0..2]);
    hasher.update(rest);
    let asset_hash: [u8; 32] = hasher.finalize().into();
    let chain_der = [leaf.cert_der.clone(), ca.cert_der.clone()];
    let dummy_m = build_c2pa_v2_manifest_box(
        "urn:c2pa:mode-policy",
        "iid:mode-policy",
        &leaf.signing_key,
        &chain_der,
        &[(2, 1000)],
        &asset_hash,
        None,
        None,
    );
    let app11_len = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[dummy_m]), 1, 60000).len();
    let real_m = build_c2pa_v2_manifest_box(
        "urn:c2pa:mode-policy",
        "iid:mode-policy",
        &leaf.signing_key,
        &chain_der,
        &[(2, app11_len)],
        &asset_hash,
        None,
        None,
    );
    let app11 = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[real_m]), 1, 60000);
    let mut signed_jpeg = Vec::with_capacity(base.len() + app11.len());
    signed_jpeg.extend_from_slice(&base[0..2]);
    signed_jpeg.extend_from_slice(&app11);
    signed_jpeg.extend_from_slice(rest);

    let claim = PublicClaim::from_jpeg(&signed_jpeg).unwrap();
    let claim_bytes = claim.to_cbor().unwrap();
    let edit = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });

    // 1. Honest attacker-generated `Clear(Fast)` proof and statement JSON: cryptographically
    //    valid for Clear(Fast), but MUST be rejected by default/strict/allow_untrusted policies!
    let clear_fast = ProofMode::parse("fast").unwrap();
    let (stmt_fast, pub_fast, proof_fast) =
        prove_edit_mode(&signed_jpeg, &[(2, app11_len)], edit.clone(), clear_fast)
            .expect("prove clear fast");
    let params = stmt_fast.header.check().unwrap();
    let edited_bytes = stmt_fast
        .edit
        .plan(&params)
        .unwrap()
        .write_jpeg(&params, &pub_fast.blocks)
        .unwrap();
    let sf_fast = StatementFile::new(clear_fast, &stmt_fast, &pub_fast.digest);
    let sf_fast_json = sf_fast.to_json();
    let proof_fast_bytes = proof_fast.to_bytes();

    for (name, opts) in [
        ("VerifyOptions::default()", VerifyOptions::default()),
        ("VerifyOptions::strict()", VerifyOptions::strict()),
        ("VerifyOptions::allow_untrusted()", VerifyOptions::allow_untrusted()),
    ] {
        assert_eq!(opts.required_mode, ProofMode::ZeroKnowledge, "{name}");
        let err = verify_provenance_with_options(
            &proof_fast_bytes,
            &sf_fast_json,
            &edited_bytes,
            &claim_bytes,
            Some(ca.cert_pem.as_bytes()),
            opts,
        )
        .expect_err(&format!("{name} must reject Clear(Fast) downgrade"));
        assert!(
            matches!(
                err,
                ProvenanceError::ModeMismatch {
                    required: ProofMode::ZeroKnowledge,
                    statement_mode
                } if statement_mode == clear_fast
            ),
            "{name}: expected ModeMismatch, got {err:?}"
        );
    }

    // Direct `verify_provenance` and `verify_provenance_parsed` must also reject `Clear(Fast)`.
    let err_direct = verify_provenance(
        &proof_fast_bytes,
        &sf_fast_json,
        &edited_bytes,
        &claim_bytes,
        Some(ca.cert_pem.as_bytes()),
    )
    .expect_err("verify_provenance must reject Clear(Fast)");
    assert!(matches!(err_direct, ProvenanceError::ModeMismatch { .. }));

    let err_parsed = verify_provenance_parsed(
        &sf_fast,
        &proof_fast,
        &edited_bytes,
        &claim,
        &anchors,
    )
    .expect_err("verify_provenance_parsed must reject Clear(Fast)");
    assert!(matches!(err_parsed, ProvenanceError::ModeMismatch { .. }));

    // 2. Spoofing `"mode": "zk"` in `statement_json` while supplying `Clear(Fast)` proof bytes
    //    (or calling `verify_provenance_parsed_with_options` with `EditProof::Clear`) must fail!
    let mut sf_spoofed = sf_fast.clone();
    sf_spoofed.mode = ProofMode::ZeroKnowledge;
    let err_spoofed_bytes = verify_provenance(
        &proof_fast_bytes,
        &sf_spoofed.to_json(),
        &edited_bytes,
        &claim_bytes,
        Some(ca.cert_pem.as_bytes()),
    )
    .expect_err("Clear proof bytes with spoofed zk statement must fail decoding");
    assert!(
        matches!(err_spoofed_bytes, ProvenanceError::InvalidProof(_)),
        "expected InvalidProof, got {err_spoofed_bytes:?}"
    );
    let err_spoofed_parsed = verify_provenance_parsed_with_options(
        &sf_spoofed,
        &proof_fast,
        &edited_bytes,
        &claim,
        &anchors,
        VerifyOptions::strict(),
    )
    .expect_err("EditProof::Clear with spoofed zk StatementFile must fail");
    assert!(
        matches!(err_spoofed_parsed, ProvenanceError::InvalidProof(_)),
        "expected InvalidProof, got {err_spoofed_parsed:?}"
    );

    // 3. `Clear(SecureZk)` (non-ZK circuit under SecureZk Ligerito profile) declared in statement
    //    JSON must also be rejected when `ZeroKnowledge` is required!
    let clear_szk = ProofMode::parse("secure_zk").unwrap();
    let mut sf_clear_szk = sf_fast.clone();
    sf_clear_szk.mode = clear_szk;
    let err_szk = verify_provenance(
        &proof_fast_bytes,
        &sf_clear_szk.to_json(),
        &edited_bytes,
        &claim_bytes,
        Some(ca.cert_pem.as_bytes()),
    )
    .expect_err("Clear(SecureZk) must be rejected when ZeroKnowledge is required");
    assert!(matches!(
        err_szk,
        ProvenanceError::ModeMismatch {
            required: ProofMode::ZeroKnowledge,
            statement_mode
        } if statement_mode == clear_szk
    ));

    // 4. Explicit verifier policy opt-in (`with_required_mode(clear_fast)`) accepts `Clear(Fast)`,
    //    and default `verify_provenance` accepts a genuine `ProofMode::ZeroKnowledge` proof!
    let ok_explicit_clear = verify_provenance_with_options(
        &proof_fast_bytes,
        &sf_fast_json,
        &edited_bytes,
        &claim_bytes,
        Some(ca.cert_pem.as_bytes()),
        VerifyOptions::strict().with_required_mode(clear_fast),
    )
    .expect("explicit verifier policy for Clear(Fast) must accept");
    assert_eq!(ok_explicit_clear.report().mode, clear_fast);

    let (stmt_zk, pub_zk, proof_zk) =
        prove_edit_mode(&signed_jpeg, &[(2, app11_len)], edit, ProofMode::ZeroKnowledge)
            .expect("prove ZK");
    let sf_zk_json =
        StatementFile::new(ProofMode::ZeroKnowledge, &stmt_zk, &pub_zk.digest).to_json();
    let ok_zk = verify_provenance(
        &proof_zk.to_bytes(),
        &sf_zk_json,
        &edited_bytes,
        &claim_bytes,
        Some(ca.cert_pem.as_bytes()),
    )
    .expect("genuine ZeroKnowledge proof must succeed under default strict policy");
    assert!(ok_zk.is_trusted());
    assert_eq!(ok_zk.report().mode, ProofMode::ZeroKnowledge);
}

// =========================================================================
// Test 11: End-to-end c2pa.hash.boxes (grouped Nikon + per-segment + negatives)
// =========================================================================

fn build_boxes_manifest_box(
    manifest_label: &str,
    instance_id: &str,
    signer: &SigningKey,
    x5chain_der: &[Vec<u8>],
    box_entries: Vec<Value>,
) -> Vec<u8> {
    let bh_cbor = cbor_encode(&Value::Map(vec![(
        Value::Text("boxes".into()),
        Value::Array(box_entries),
    )]));
    let bh_body = make_jumb_body(UUID_CBOR, "c2pa.hash.boxes", &[make_box(*b"cbor", &bh_cbor)]);
    let bh_digest: [u8; 32] = Sha256::digest(&bh_body).into();
    let bh_superbox = make_box(*b"jumb", &bh_body);

    let claim_cbor = cbor_encode(&Value::Map(vec![
        (Value::Text("instanceID".into()), Value::Text(instance_id.into())),
        (
            Value::Text("assertions".into()),
            Value::Array(vec![Value::Map(vec![
                (
                    Value::Text("url".into()),
                    Value::Text("self#jumbf=c2pa.assertions/c2pa.hash.boxes".into()),
                ),
                (Value::Text("hash".into()), Value::Bytes(bh_digest.to_vec())),
            ])]),
        ),
        (Value::Text("alg".into()), Value::Text("sha256".into())),
    ]));

    let x5_vals: Vec<Value> = x5chain_der.iter().map(|c| Value::Bytes(c.clone())).collect();
    let protected = cbor_encode(&Value::Map(vec![
        (Value::Integer(1.into()), Value::Integer((-7).into())),
        (Value::Integer(33.into()), Value::Array(x5_vals)),
    ]));
    let sig: P256Sig = signer.sign(&encode_sig_structure(&protected, &claim_cbor).unwrap());
    let cose = cbor_encode(&Value::Tag(
        18,
        Box::new(Value::Array(vec![
            Value::Bytes(protected),
            Value::Map(Vec::new()),
            Value::Null,
            Value::Bytes(sig.to_bytes().to_vec()),
        ])),
    ));

    make_jumb(
        UUID_STANDARD_MANIFEST,
        manifest_label,
        &[
            make_jumb(UUID_SIGNATURE, "c2pa.signature", &[make_box(*b"cbor", &cose)]),
            make_jumb(UUID_CLAIM, "c2pa.claim", &[make_box(*b"cbor", &claim_cbor)]),
            make_jumb(UUID_ASSERTION_STORE, "c2pa.assertions", &[bh_superbox]),
        ],
    )
}

fn cbor_u8_array(bytes: &[u8]) -> Value {
    Value::Array(bytes.iter().map(|&b| Value::Integer(b.into())).collect())
}

#[test]
fn box_hash_end_to_end_grouped_and_per_segment_with_negatives() {
    use jpeg_ref::parse::parse_jpeg;
    use verbatim_c2pa::claim::marker_box_name;
    use verbatim_c2pa::cose::parse_cose_sign1;

    let base = synthetic_jpeg(32, 32, 909);
    let preview = synthetic_jpeg(16, 16, 910);
    let cert = make_p256_cert(
        82,
        "CN=Nikon BoxHash Test Leaf,O=Verbatim",
        "CN=Nikon BoxHash Test Leaf,O=Verbatim",
        None,
        DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2028, 1, 1, 0, 0, 0).unwrap(),
    );
    let anchors = load_trust_anchors_pem(cert.cert_pem.as_bytes()).unwrap();

    // Strip Pillow's initial APP0 so we control the exact marker sequence after SOI.
    let parsed_base = parse_jpeg(&base).unwrap();
    let first_dec_off = parsed_base
        .segments
        .iter()
        .find(|s| verbatim_jpeg::layout::is_decoding(s.marker))
        .unwrap()
        .offset;
    let dec_to_eoi = &base[first_dec_off..];
    let mut dec_names = Vec::new();
    for s in &parsed_base.segments {
        if s.offset >= first_dec_off {
            if s.marker == 0xD9 {
                dec_names.push("EOI".to_string());
                break;
            }
            dec_names.push(marker_box_name(s.marker).unwrap());
        }
    }

    // Build prefix: SOI (2 B) + APP1 (54 B) + APP2 (38 B) = 94 B.
    let mut prefix = vec![0xFF, 0xD8];
    prefix.extend_from_slice(&[0xFF, 0xE1, 0x00, 52]);
    prefix.extend_from_slice(&[0x31u8; 50]);
    prefix.extend_from_slice(&[0xFF, 0xE2, 0x00, 36]);
    prefix.extend_from_slice(&[0x52u8; 34]);
    assert_eq!(prefix.len(), 94);

    // Build post-EOI MPF preview splits: `["SOI", "APP0"]` and `["DQT", ..., "EOI"]`.
    let parsed_prev = parse_jpeg(&preview).unwrap();
    let prev_first_dec = parsed_prev
        .segments
        .iter()
        .find(|s| verbatim_jpeg::layout::is_decoding(s.marker))
        .unwrap()
        .offset;
    let prev_hdr = &preview[..prev_first_dec];
    let prev_body = &preview[prev_first_dec..];
    let mut prev_hdr_names = vec!["SOI".to_string()];
    let mut prev_body_names = Vec::new();
    for s in &parsed_prev.segments[1..] {
        if s.offset < prev_first_dec {
            prev_hdr_names.push(marker_box_name(s.marker).unwrap());
        } else if s.marker == 0xD9 {
            prev_body_names.push("EOI".to_string());
            break;
        } else {
            prev_body_names.push(marker_box_name(s.marker).unwrap());
        }
    }

    // --- 1. Grouped Nikon Z 9 Ver.A5.0d layout (with CBOR uint[32] hashes + MPF preview) ---
    let h_box0: [u8; 32] = Sha256::digest(&prefix).into();
    let h_box2: [u8; 32] = Sha256::digest(dec_to_eoi).into();
    let h_box3: [u8; 32] = Sha256::digest(prev_hdr).into();
    let h_box4: [u8; 32] = Sha256::digest(prev_body).into();

    let box_entries = vec![
        Value::Map(vec![
            (
                Value::Text("names".into()),
                Value::Array(
                    ["SOI", "APP1", "APP2"]
                        .into_iter()
                        .map(|s| Value::Text(s.into()))
                        .collect(),
                ),
            ),
            (Value::Text("alg".into()), Value::Text("sha256".into())),
            // Encode `hash` as a CBOR array of `uint` (0..=255) matching Nikon c2pa-rs/0.27.1!
            (Value::Text("hash".into()), cbor_u8_array(&h_box0)),
            (Value::Text("pad".into()), Value::Bytes(Vec::new())),
        ]),
        Value::Map(vec![
            (Value::Text("names".into()), Value::Array(vec![Value::Text("C2PA".into())])),
            (Value::Text("hash".into()), cbor_u8_array(&[0u8])),
            (Value::Text("pad".into()), Value::Bytes(Vec::new())),
        ]),
        Value::Map(vec![
            (
                Value::Text("names".into()),
                Value::Array(dec_names.iter().cloned().map(Value::Text).collect()),
            ),
            (Value::Text("alg".into()), Value::Text("sha256".into())),
            (Value::Text("hash".into()), cbor_u8_array(&h_box2)),
            (Value::Text("pad".into()), Value::Bytes(Vec::new())),
        ]),
        Value::Map(vec![
            (
                Value::Text("names".into()),
                Value::Array(prev_hdr_names.iter().cloned().map(Value::Text).collect()),
            ),
            (Value::Text("alg".into()), Value::Text("sha256".into())),
            (Value::Text("hash".into()), cbor_u8_array(&h_box3)),
        ]),
        Value::Map(vec![
            (
                Value::Text("names".into()),
                Value::Array(prev_body_names.iter().cloned().map(Value::Text).collect()),
            ),
            (Value::Text("alg".into()), Value::Text("sha256".into())),
            (Value::Text("hash".into()), cbor_u8_array(&h_box4)),
        ]),
    ];

    let m_grouped = build_boxes_manifest_box(
        "urn:c2pa:nikon-boxes-test",
        "iid:nikon-boxes-test",
        &cert.signing_key,
        std::slice::from_ref(&cert.cert_der),
        box_entries,
    );
    let app11_grouped = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_grouped]), 1, 60000);

    let mut nikon_jpeg = Vec::new();
    nikon_jpeg.extend_from_slice(&prefix);
    nikon_jpeg.extend_from_slice(&app11_grouped);
    nikon_jpeg.extend_from_slice(dec_to_eoi);
    let primary_end = nikon_jpeg.len();
    // 64 zero-fill MPF alignment bytes between primary EOI and secondary MPF preview SOI.
    nikon_jpeg.extend_from_slice(&[0u8; 64]);
    nikon_jpeg.extend_from_slice(&preview);

    let claim = PublicClaim::from_jpeg(&nikon_jpeg).expect("extract Nikon box-hash PublicClaim");
    let claim_wire = claim.to_cbor().unwrap();
    let cv = verify_public_claim(&claim, &anchors).expect("verify Nikon box-hash PublicClaim");
    assert!(cv.is_fully_trusted());
    assert_eq!(cv.binding.kind, HardBindingKind::Boxes);

    // Verify `ClaimView` and `canonicalize()` invariance on `c2pa.hash.boxes` claims as well.
    let parsed_cose = parse_cose_sign1(&claim.cose_sign1).unwrap();
    let mut malleated_box_claim = claim.clone();
    malleated_box_claim.cose_sign1 = cbor_encode(&Value::Array(vec![
        Value::Bytes(parsed_cose.protected_bytes.clone()),
        Value::Map(vec![
            (Value::Text("pad".into()), Value::Bytes(vec![0u8; 128])),
            (Value::Text("extra".into()), Value::Text("ignored".into())),
        ]),
        Value::Null,
        Value::Bytes(parsed_cose.signature.clone()),
    ]));
    assert_eq!(malleated_box_claim.view().unwrap(), claim.view().unwrap());
    assert_eq!(malleated_box_claim.canonicalize().unwrap(), claim.canonicalize().unwrap());
    assert_eq!(verify_public_claim(&malleated_box_claim, &anchors).unwrap(), cv);

    let resolved = verify_jpeg_box_hashes(&nikon_jpeg, &cv.binding)
        .expect("all 4 non-excluded boxes (2 primary + 2 MPF) must match");
    assert_eq!(resolved.verify_all_digests().unwrap(), 4);
    assert_eq!(resolved.primary_end, primary_end);
    assert_eq!(
        resolved.primary_boxes,
        vec![(0, prefix.len()), (prefix.len() + app11_grouped.len(), dec_to_eoi.len())]
    );
    assert_eq!(resolved.primary_exclusions, vec![(prefix.len(), app11_grouped.len())]);
    assert_eq!(resolved.primary_box_digests, vec![h_box0, h_box2]);

    let edit = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });
    let mut grouped_clear_bundle: Option<(String, Vec<u8>, Vec<u8>)> = None;
    for mode in [ProofMode::default(), ProofMode::ZeroKnowledge] {
        let (stmt, pub_boxes, proof) = prove_edit_boxes_mode(
            &nikon_jpeg,
            &resolved.primary_exclusions,
            Some(resolved.primary_end),
            &resolved.primary_boxes,
            edit.clone(),
            mode,
        )
        .unwrap_or_else(|e| panic!("prove_edit_boxes_mode ({}): {e}", mode.name()));
        assert_eq!(pub_boxes.box_digests, vec![h_box0, h_box2]);

        let params = stmt.header.check().unwrap();
        let plan = stmt.edit.plan(&params).unwrap();
        let edited_bytes = plan.write_jpeg(&params, &pub_boxes.blocks).unwrap();
        let sf = StatementFile::new_boxes(mode, &stmt, &pub_boxes.box_digests);
        let stmt_json = sf.to_json();
        let proof_bytes = proof.to_bytes();
        if mode == ProofMode::default() {
            grouped_clear_bundle = Some((stmt_json.clone(), proof_bytes.clone(), edited_bytes.clone()));
        }

        // Default `verify_provenance` enforces ZK policy on `c2pa.hash.boxes` claims as well!
        let outcome = if mode == ProofMode::ZeroKnowledge {
            verify_provenance(
                &proof_bytes,
                &stmt_json,
                &edited_bytes,
                &claim_wire,
                Some(cert.cert_pem.as_bytes()),
            )
            .unwrap_or_else(|e| panic!("verify_provenance ({}): {e}", mode.name()))
        } else {
            let dg_err = verify_provenance(
                &proof_bytes,
                &stmt_json,
                &edited_bytes,
                &claim_wire,
                Some(cert.cert_pem.as_bytes()),
            )
            .expect_err("default ZK policy must reject Clear(Fast) box-hash downgrade");
            assert!(
                matches!(
                    dg_err,
                    ProvenanceError::ModeMismatch {
                        required: ProofMode::ZeroKnowledge,
                        ..
                    }
                ),
                "expected ModeMismatch on box-hash downgrade, got {dg_err:?}"
            );
            verify_provenance_with_options(
                &proof_bytes,
                &stmt_json,
                &edited_bytes,
                &claim_wire,
                Some(cert.cert_pem.as_bytes()),
                VerifyOptions::strict().with_required_mode(mode),
            )
            .unwrap_or_else(|e| panic!("verify_provenance_with_options ({}): {e}", mode.name()))
        };
        assert!(outcome.is_trusted());
        assert_eq!(outcome.report().box_digests, vec![h_box0, h_box2]);
        assert_eq!(outcome.report().boxes, resolved.primary_boxes);

        // Non-canonical `edited_bytes` (unread trailing byte inside ECS before EOI) must also be
        // rejected for `c2pa.hash.boxes` provenance!
        let mut non_canon_edited = edited_bytes[..edited_bytes.len() - 2].to_vec();
        non_canon_edited.push(0x7F);
        non_canon_edited.extend_from_slice(&[0xFF, 0xD9]);
        let nc_err = verify_provenance_with_options(
            &proof_bytes,
            &stmt_json,
            &non_canon_edited,
            &claim_wire,
            Some(cert.cert_pem.as_bytes()),
            VerifyOptions::strict().with_required_mode(mode),
        )
        .expect_err("non-canonical F' must be rejected for box-hash provenance");
        assert!(matches!(nc_err, ProvenanceError::EditProofRejected(_)));

        // Negative 1a: Wrong box digest in statement JSON (1 bit flipped in box_digests[0] or [1]).
        // Pre-setup manifest binding in `verify_provenance_with_options` rejects the mismatched
        // statement digest before circuit setup (`DigestMismatch`), while direct edit-proof
        // verification (`verify_published_boxes`) rejects via Ligerito public-segment binding.
        for bi in [0usize, 1usize] {
            let mut bad_digests = pub_boxes.box_digests.clone();
            bad_digests[bi][0] ^= 0x01;
            assert!(
                stmt.verify_published_boxes(mode, &bad_digests, &edited_bytes, &proof)
                    .is_err(),
                "direct edit-proof verification must reject flipped box_digest[{bi}]"
            );
            let bad_sf = StatementFile::new_boxes(mode, &stmt, &bad_digests);
            let err = verify_provenance_with_options(
                &proof_bytes,
                &bad_sf.to_json(),
                &edited_bytes,
                &claim_wire,
                Some(cert.cert_pem.as_bytes()),
                VerifyOptions::strict().with_required_mode(mode),
            )
            .expect_err("wrong box digest in statement must be rejected");
            assert!(
                matches!(err, ProvenanceError::DigestMismatch { .. }),
                "expected DigestMismatch for flipped box_digest[{bi}], got {err:?}"
            );
        }
    }

    // Negative 1b: Honest proof for a modified JPEG paired with original `c2pa.hash.boxes` claim
    // -> rejected at provenance binding (`DigestMismatch`).
    let clear_policy = VerifyOptions::strict().with_required_mode(ProofMode::default());
    {
        let mut tampered_jpg = nikon_jpeg.clone();
        tampered_jpg[10] ^= 0x80; // flip covered byte inside APP1 of box[0]
        assert!(
            verify_jpeg_box_hashes(&tampered_jpg, &cv.binding).is_err(),
            "verify_jpeg_box_hashes must catch tampered primary box[0] byte"
        );
        let (t_stmt, t_pub, t_proof) = prove_edit_boxes_mode(
            &tampered_jpg,
            &resolved.primary_exclusions,
            Some(resolved.primary_end),
            &resolved.primary_boxes,
            edit.clone(),
            ProofMode::default(),
        )
        .unwrap();
        let params = t_stmt.header.check().unwrap();
        let edited_bytes = t_stmt.edit.plan(&params).unwrap().write_jpeg(&params, &t_pub.blocks).unwrap();
        let t_sf = StatementFile::new_boxes(ProofMode::default(), &t_stmt, &t_pub.box_digests);
        let err = verify_provenance_with_options(
            &t_proof.to_bytes(),
            &t_sf.to_json(),
            &edited_bytes,
            &claim_wire,
            Some(cert.cert_pem.as_bytes()),
            clear_policy.clone(),
        )
        .expect_err("proof over tampered box[0] must fail provenance DigestMismatch");
        assert!(
            matches!(err, ProvenanceError::DigestMismatch { .. }),
            "expected DigestMismatch, got {err:?}"
        );

        // Also flip 1 byte inside post-EOI MPF preview box[4] -> caught by `verify_jpeg_box_hashes`!
        let mut tampered_mpf = nikon_jpeg.clone();
        let last = tampered_mpf.len() - 4;
        tampered_mpf[last] ^= 0x01;
        assert!(
            verify_jpeg_box_hashes(&tampered_mpf, &cv.binding).is_err(),
            "verify_jpeg_box_hashes must catch tampered post-EOI MPF box"
        );
    }

    // --- 2. Per-segment `c2patool` layout (standalone SOI, APP1 w/ interior GPS excl, C2PA,
    //        individual DQT/SOF0/DHT, standalone SOS, standalone EOI) ---
    {
        let gps_rel_start = 12usize;
        let gps_rel_len = 20usize;
        let app1_slice = &prefix[2..56]; // 54 B APP1
        let app2_slice = &prefix[56..94]; // 38 B APP2
        let h_soi: [u8; 32] = Sha256::digest(&prefix[0..2]).into();
        let h_app1 = compute_asset_hash(app1_slice, "sha256", &[(gps_rel_start, gps_rel_len)]).unwrap();
        let h_app2: [u8; 32] = Sha256::digest(app2_slice).into();

        let mut per_entries = vec![
            Value::Map(vec![
                (Value::Text("names".into()), Value::Array(vec![Value::Text("SOI".into())])),
                (Value::Text("hash".into()), Value::Bytes(h_soi.to_vec())),
            ]),
            Value::Map(vec![
                (Value::Text("names".into()), Value::Array(vec![Value::Text("APP1".into())])),
                (Value::Text("hash".into()), Value::Bytes(h_app1.clone())),
                (
                    Value::Text("exclusions".into()),
                    Value::Array(vec![Value::Map(vec![
                        (Value::Text("start".into()), Value::Integer((gps_rel_start as u64).into())),
                        (Value::Text("length".into()), Value::Integer((gps_rel_len as u64).into())),
                    ])]),
                ),
            ]),
            Value::Map(vec![
                (Value::Text("names".into()), Value::Array(vec![Value::Text("APP2".into())])),
                (Value::Text("hash".into()), Value::Bytes(h_app2.to_vec())),
            ]),
            Value::Map(vec![
                (Value::Text("names".into()), Value::Array(vec![Value::Text("C2PA".into())])),
                (Value::Text("hash".into()), Value::Bytes(vec![0u8])),
            ]),
        ];

        for s in &parsed_base.segments {
            if s.offset < first_dec_off {
                continue;
            }
            if s.marker == 0xD9 {
                let h_eoi: [u8; 32] = Sha256::digest([0xFF, 0xD9]).into();
                per_entries.push(Value::Map(vec![
                    (Value::Text("names".into()), Value::Array(vec![Value::Text("EOI".into())])),
                    (Value::Text("hash".into()), Value::Bytes(h_eoi.to_vec())),
                ]));
                break;
            } else if s.marker == 0xDA {
                let sos_to_eoi = &base[s.offset..parsed_base.eoi_offset];
                let h_sos: [u8; 32] = Sha256::digest(sos_to_eoi).into();
                per_entries.push(Value::Map(vec![
                    (Value::Text("names".into()), Value::Array(vec![Value::Text("SOS".into())])),
                    (Value::Text("hash".into()), Value::Bytes(h_sos.to_vec())),
                ]));
            } else {
                let seg_bytes = &base[s.offset..s.offset + 2 + s.length];
                let h_seg: [u8; 32] = Sha256::digest(seg_bytes).into();
                let name = marker_box_name(s.marker).unwrap();
                per_entries.push(Value::Map(vec![
                    (Value::Text("names".into()), Value::Array(vec![Value::Text(name)])),
                    (Value::Text("hash".into()), Value::Bytes(h_seg.to_vec())),
                ]));
            }
        }

        let m_per = build_boxes_manifest_box(
            "urn:c2pa:per-seg-boxes",
            "iid:per-seg-boxes",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            per_entries.clone(),
        );
        let app11_per = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[m_per]), 1, 60000);
        let mut per_jpeg = Vec::new();
        per_jpeg.extend_from_slice(&prefix);
        per_jpeg.extend_from_slice(&app11_per);
        per_jpeg.extend_from_slice(dec_to_eoi);

        let per_claim = PublicClaim::from_jpeg(&per_jpeg).expect("extract per-segment box claim");
        let per_cv = verify_public_claim(&per_claim, &anchors).unwrap();
        let per_res = verify_jpeg_box_hashes(&per_jpeg, &per_cv.binding)
            .expect("verify all per-segment box hashes");
        assert!(per_res.primary_boxes.len() >= 9);

        let (p_stmt, p_pub, p_proof) = prove_edit_boxes_mode(
            &per_jpeg,
            &per_res.primary_exclusions,
            None,
            &per_res.primary_boxes,
            edit.clone(),
            ProofMode::default(),
        )
        .expect("prove per-segment box-hashed JPEG (standalone SOS + standalone EOI)");
        let p_params = p_stmt.header.check().unwrap();
        let p_edited = p_stmt
            .edit
            .plan(&p_params)
            .unwrap()
            .write_jpeg(&p_params, &p_pub.blocks)
            .unwrap();
        let p_sf = StatementFile::new_boxes(ProofMode::default(), &p_stmt, &p_pub.box_digests);
        let p_out = verify_provenance_with_options(
            &p_proof.to_bytes(),
            &p_sf.to_json(),
            &p_edited,
            &per_claim.to_cbor().unwrap(),
            Some(cert.cert_pem.as_bytes()),
            clear_policy.clone(),
        )
        .expect("verify_provenance_with_options on per-segment box-hashed JPEG");
        assert!(p_out.is_trusted());

        // Negative 2: Reordered boxes in `c2pa.hash.boxes` (`APP2` swapped before `APP1`)
        // -> rejected on extraction AND rejected by `verify_provenance` (`BoxesMismatch`)!
        let mut swapped_entries = per_entries.clone();
        swapped_entries.swap(1, 2);
        let m_swapped = build_boxes_manifest_box(
            "urn:c2pa:swapped-boxes",
            "iid:swapped-boxes",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            swapped_entries,
        );
        let app11_swapped =
            wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", std::slice::from_ref(&m_swapped)), 1, 60000);
        let mut swapped_jpeg = Vec::new();
        swapped_jpeg.extend_from_slice(&prefix);
        swapped_jpeg.extend_from_slice(&app11_swapped);
        swapped_jpeg.extend_from_slice(dec_to_eoi);
        assert!(
            PublicClaim::from_jpeg(&swapped_jpeg).is_err(),
            "reordered boxes in c2pa.hash.boxes must be rejected by PublicClaim::from_jpeg"
        );
        // Even if an attacker builds a `PublicClaim` directly without `from_jpeg`, `verify_provenance`
        // catches the marker-order mismatch against `statement.header.segments`!
        let (_, m_children) = verbatim_c2pa::jumbf::parse_superbox_body(&m_swapped[8..]).unwrap();
        let raw_cose = verbatim_c2pa::jumbf::parse_superbox_body(m_children[0].body).unwrap().1[0].body.to_vec();
        let raw_claim = verbatim_c2pa::jumbf::parse_superbox_body(m_children[1].body).unwrap().1[0].body.to_vec();
        let raw_assert = verbatim_c2pa::jumbf::parse_superbox_body(m_children[2].body).unwrap().1[0].body.to_vec();
        let forged_pc = PublicClaim::new(raw_claim, raw_cose, raw_assert);
        let err_swap = verify_provenance_with_options(
            &p_proof.to_bytes(),
            &p_sf.to_json(),
            &p_edited,
            &forged_pc.to_cbor().unwrap(),
            Some(cert.cert_pem.as_bytes()),
            clear_policy,
        )
        .expect_err("reordered boxes in PublicClaim must fail verify_provenance");
        assert!(
            matches!(err_swap, ProvenanceError::BoxesMismatch { .. }),
            "expected BoxesMismatch, got {err_swap:?}"
        );

        // Negative 3: Reordered or segment-crossing `boxes` in `PublicHeader` -> rejected!
        let mut reordered_boxes = per_res.primary_boxes.clone();
        reordered_boxes.swap(0, 1);
        assert!(
            PublicHeader::from_file_boxes(&per_jpeg, &per_res.primary_exclusions, None, &reordered_boxes).is_err(),
            "out-of-order boxes must be rejected by PublicHeader::from_file_boxes"
        );
        // Box crossing mid-APP1 at offset 30 (`[0, 30)` + `[30, 94)`) -> rejected!
        let mut cross_boxes = vec![(0, 30), (30, 64)];
        cross_boxes.extend_from_slice(&per_res.primary_boxes[3..]);
        let cross_err =
            PublicHeader::from_file_boxes(&per_jpeg, &per_res.primary_exclusions, None, &cross_boxes)
                .expect_err("box crossing APP1 segment boundary must be rejected");
        assert!(cross_err.contains("segment boundary"), "got {cross_err}");

        // Negative 4: Grouped box `["SOI", "APP1", "APP2"]` with `boxIndex=1` (`APP1`, 54 B)
        // whose `start` (60) overflows `APP1` into `APP2` -> rejected by `resolve_jpeg_boxes`
        // AND by `verify_provenance` (`InvalidAssertion`)!
        let mut bad_boxidx_entries = vec![
            Value::Map(vec![
                (
                    Value::Text("names".into()),
                    Value::Array(vec![
                        Value::Text("SOI".into()),
                        Value::Text("APP1".into()),
                        Value::Text("APP2".into()),
                    ]),
                ),
                (Value::Text("hash".into()), Value::Bytes(vec![0x11; 32])),
                (
                    Value::Text("exclusions".into()),
                    Value::Array(vec![Value::Map(vec![
                        (Value::Text("boxIndex".into()), Value::Integer(1u64.into())),
                        (Value::Text("start".into()), Value::Integer(60u64.into())),
                        (Value::Text("length".into()), Value::Integer(10u64.into())),
                    ])]),
                ),
            ]),
        ];
        bad_boxidx_entries.extend_from_slice(&per_entries[3..]);
        let m_bad_bi = build_boxes_manifest_box(
            "urn:c2pa:bad-boxidx",
            "iid:bad-boxidx",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            bad_boxidx_entries,
        );
        let app11_bad_bi =
            wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", std::slice::from_ref(&m_bad_bi)), 1, 60000);
        let mut bad_bi_jpeg = Vec::new();
        bad_bi_jpeg.extend_from_slice(&prefix);
        bad_bi_jpeg.extend_from_slice(&app11_bad_bi);
        bad_bi_jpeg.extend_from_slice(dec_to_eoi);
        assert!(
            matches!(PublicClaim::from_jpeg(&bad_bi_jpeg), Err(C2paError::InvalidAssertion(_))),
            "boxIndex=1 overflowing APP1 into APP2 must be rejected"
        );
        let (_, bi_children) = verbatim_c2pa::jumbf::parse_superbox_body(&m_bad_bi[8..]).unwrap();
        let bi_pc = PublicClaim::new(
            verbatim_c2pa::jumbf::parse_superbox_body(bi_children[1].body).unwrap().1[0].body.to_vec(),
            verbatim_c2pa::jumbf::parse_superbox_body(bi_children[0].body).unwrap().1[0].body.to_vec(),
            verbatim_c2pa::jumbf::parse_superbox_body(bi_children[2].body).unwrap().1[0].body.to_vec(),
        );
        let (g_stmt_json, g_proof_bytes, g_edited_bytes) =
            grouped_clear_bundle.as_ref().expect("grouped clear bundle recorded");
        let err_bi_prov = verify_provenance_with_options(
            g_proof_bytes,
            g_stmt_json,
            g_edited_bytes,
            &bi_pc.to_cbor().unwrap(),
            Some(cert.cert_pem.as_bytes()),
            VerifyOptions::strict().with_required_mode(ProofMode::default()),
        )
        .expect_err("forged PublicClaim with overflowing boxIndex must fail verify_provenance");
        assert!(
            matches!(err_bi_prov, ProvenanceError::C2pa(C2paError::InvalidAssertion(_))),
            "expected InvalidAssertion on overflowing boxIndex, got {err_bi_prov:?}"
        );

        // Negative 5: Overlapping interior exclusions in a box entry AND inner exclusions on
        // `"c2pa.after"` -> rejected with `InvalidAssertion`!
        let mut overlap_entries = per_entries.clone();
        overlap_entries[1] = Value::Map(vec![
            (Value::Text("names".into()), Value::Array(vec![Value::Text("APP1".into())])),
            (Value::Text("hash".into()), Value::Bytes(h_app1.clone())),
            (
                Value::Text("exclusions".into()),
                Value::Array(vec![
                    Value::Map(vec![
                        (Value::Text("start".into()), Value::Integer(10u64.into())),
                        (Value::Text("length".into()), Value::Integer(20u64.into())),
                    ]),
                    Value::Map(vec![
                        (Value::Text("start".into()), Value::Integer(20u64.into())),
                        (Value::Text("length".into()), Value::Integer(15u64.into())),
                    ]),
                ]),
            ),
        ]);
        let m_ov = build_boxes_manifest_box(
            "urn:c2pa:overlap-box-excl",
            "iid:overlap-box-excl",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            overlap_entries,
        );
        let (_, ov_children) = verbatim_c2pa::jumbf::parse_superbox_body(&m_ov[8..]).unwrap();
        let ov_pc = PublicClaim::new(
            verbatim_c2pa::jumbf::parse_superbox_body(ov_children[1].body).unwrap().1[0].body.to_vec(),
            verbatim_c2pa::jumbf::parse_superbox_body(ov_children[0].body).unwrap().1[0].body.to_vec(),
            verbatim_c2pa::jumbf::parse_superbox_body(ov_children[2].body).unwrap().1[0].body.to_vec(),
        );
        let err_ov = verify_provenance_with_options(
            &p_proof.to_bytes(),
            &p_sf.to_json(),
            &p_edited,
            &ov_pc.to_cbor().unwrap(),
            Some(cert.cert_pem.as_bytes()),
            VerifyOptions::strict().with_required_mode(ProofMode::default()),
        )
        .expect_err("overlapping interior box exclusions must fail verify_provenance");
        assert!(
            matches!(err_ov, ProvenanceError::C2pa(C2paError::InvalidAssertion(_))),
            "expected InvalidAssertion on overlapping box exclusions, got {err_ov:?}"
        );

        let mut after_excl_entries = per_entries.clone();
        after_excl_entries.push(Value::Map(vec![
            (Value::Text("names".into()), Value::Array(vec![Value::Text("c2pa.after".into())])),
            (Value::Text("hash".into()), Value::Bytes(vec![0x22; 32])),
            (
                Value::Text("exclusions".into()),
                Value::Array(vec![Value::Map(vec![
                    (Value::Text("start".into()), Value::Integer(4u64.into())),
                    (Value::Text("length".into()), Value::Integer(8u64.into())),
                ])]),
            ),
        ]));
        let m_after_excl = build_boxes_manifest_box(
            "urn:c2pa:after-excl",
            "iid:after-excl",
            &cert.signing_key,
            std::slice::from_ref(&cert.cert_der),
            after_excl_entries,
        );
        let (_, ae_children) = verbatim_c2pa::jumbf::parse_superbox_body(&m_after_excl[8..]).unwrap();
        let ae_assert = verbatim_c2pa::jumbf::parse_superbox_body(ae_children[2].body).unwrap().1[0].body;
        assert!(
            matches!(
                verbatim_c2pa::claim::parse_boxes_assertion(ae_assert, "sha256"),
                Err(C2paError::InvalidAssertion(_))
            ),
            "c2pa.after with inner exclusions must be rejected by parse_boxes_assertion"
        );
    }

    // --- 3. Real Nikon Z 9 Ver.A5.0d (`nikon-z9-fwA5.0d-boxhash.jpg`) check if present ---
    let real_nikon = corpus_dir().join("nikon-z9-fwA5.0d-boxhash.jpg");
    if real_nikon.is_file() {
        let jpg = std::fs::read(real_nikon).expect("read nikon-z9-fwA5.0d-boxhash.jpg");
        let pc = PublicClaim::from_jpeg(&jpg).expect("extract real Nikon box-hash PublicClaim");
        let mut cv = verify_public_claim(&pc, &[]).expect("verify real Nikon box-hash PublicClaim");
        if let TimeStatus::OutsideValidity { not_before, .. } = cv.leaf_validity {
            // Historical camera capture without TSA anchors: verify cryptographic chain at its
            // certificate validity start so both X.509 constraints and validity checking run.
            cv = verify_public_claim_with_options(
                &pc,
                &[],
                &ClaimVerifyOptions {
                    tsa_trust_anchors: Vec::new(),
                    verification_time: Some(not_before),
                    ..Default::default()
                },
            )
            .expect("verify real Nikon box-hash PublicClaim at cert validity time");
        }
        assert!(cv.is_cryptographically_valid(), "real Nikon claim failed: {cv:?}");
        assert_eq!(cv.binding.kind, HardBindingKind::Boxes);
        let res = verify_jpeg_box_hashes(&jpg, &cv.binding)
            .expect("all 6 non-excluded boxes of nikon-z9-fwA5.0d-boxhash.jpg must match");
        assert_eq!(res.verify_all_digests().unwrap(), 6);
        assert_eq!(res.primary_end, 9_330_282);
        assert_eq!(res.primary_boxes, vec![(0, 103_426), (1_152_002, 8_178_280)]);
        assert_eq!(res.primary_exclusions, vec![(103_426, 1_048_576)]);

        let hdr = PublicHeader::from_file_boxes(
            &jpg,
            &res.primary_exclusions,
            Some(res.primary_end),
            &res.primary_boxes,
        )
        .expect("real Nikon PublicHeader::from_file_boxes");
        let stmt = EditStatement {
            header: hdr,
            edit: Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 }),
            nu: None,
        };
        let (_, layout) = stmt.prepare(ProofMode::ZeroKnowledge).expect("real Nikon statement prepare");
        assert_eq!(layout.chains.len(), 2);
    }
}

// =========================================================================
// Test 12: `verify-provenance` CLI `--tsa-trust <PEM>` RFC 3161 verification
// =========================================================================

#[test]
fn verify_provenance_cli_tsa_trust() {
    let base = synthetic_jpeg(32, 32, 951);
    let cam_ca = make_p256_ca_cert(
        180,
        "CN=CLI Camera Root CA,O=Verbatim",
        "CN=CLI Camera Root CA,O=Verbatim",
        None,
        DateTime::new(2020, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2035, 1, 1, 0, 0, 0).unwrap(),
        None,
    );
    // Short-lived / expired leaf valid only in 2024, mirroring Pixel 10 per-capture leaves.
    let expired_leaf = make_p256_cert(
        181,
        "CN=CLI Expired Camera Leaf,O=Verbatim",
        "CN=CLI Camera Root CA,O=Verbatim",
        Some(&cam_ca.signing_key),
        DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
    );
    let tsa_ca = make_p256_ca_cert(
        182,
        "CN=CLI Trusted TSA Root CA,O=Verbatim",
        "CN=CLI Trusted TSA Root CA,O=Verbatim",
        None,
        DateTime::new(2020, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2035, 1, 1, 0, 0, 0).unwrap(),
        Some(0),
    );
    let wrong_tsa_ca = make_p256_ca_cert(
        184,
        "CN=CLI Unrelated TSA Root CA,O=Verbatim",
        "CN=CLI Unrelated TSA Root CA,O=Verbatim",
        None,
        DateTime::new(2020, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2035, 1, 1, 0, 0, 0).unwrap(),
        Some(0),
    );
    let tsa_leaf_dn = Name::from_str("CN=CLI Trusted TSA Responder,O=Verbatim").unwrap();
    let tsa_leaf = make_p256_cert_with_exts(
        183,
        "CN=CLI Trusted TSA Responder,O=Verbatim",
        "CN=CLI Trusted TSA Root CA,O=Verbatim",
        Some(&tsa_ca.signing_key),
        DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2026, 1, 1, 0, 0, 0).unwrap(),
        Some(vec![
            BasicConstraints {
                ca: false,
                path_len_constraint: None,
            }
            .to_extension(&tsa_leaf_dn, &[])
            .unwrap(),
            KeyUsage(KeyUsages::DigitalSignature.into())
                .to_extension(&tsa_leaf_dn, &[])
                .unwrap(),
            Extension {
                extn_id: ObjectIdentifier::new_unwrap("2.5.29.37"),
                critical: true,
                extn_value: der::asn1::OctetString::new(
                    ExtendedKeyUsage(vec![OID_KP_TIME_STAMPING]).to_der().unwrap(),
                )
                .unwrap(),
            },
        ]),
    );

    let (signed_jpg, excl) =
        embed_signed_manifest(&base, &expired_leaf, "iid:cli-tsa-trust", 60000);
    let orig_claim = PublicClaim::from_jpeg(&signed_jpg).unwrap();

    let prot = cbor_encode(&Value::Map(vec![
        (Value::Integer(1.into()), Value::Integer((-7).into())),
        (
            Value::Integer(33.into()),
            Value::Array(vec![
                Value::Bytes(expired_leaf.cert_der.clone()),
                Value::Bytes(cam_ca.cert_der.clone()),
            ]),
        ),
    ]));
    let sig: P256Sig = expired_leaf
        .signing_key
        .sign(&encode_sig_structure(&prot, &orig_claim.claim_cbor).unwrap());
    let sig_bytes = sig.to_bytes().to_vec();

    let cs0 = encode_sigtst2_structure(&prot, &sig_bytes).unwrap();
    let imprint: [u8; 32] = Sha256::digest(&cs0).into();
    let gen_time = DateTime::new(2024, 6, 15, 12, 0, 0).unwrap();
    let tst_der = build_rfc3161_tst_token(
        &tsa_leaf,
        std::slice::from_ref(&tsa_leaf.cert_der),
        &imprint,
        gen_time,
    );
    let cose_with_tsa = cbor_encode(&Value::Tag(
        18,
        Box::new(Value::Array(vec![
            Value::Bytes(prot),
            Value::Map(vec![(
                Value::Text("sigTst2".into()),
                Value::Map(vec![(
                    Value::Text("tstTokens".into()),
                    Value::Array(vec![Value::Map(vec![(
                        Value::Text("val".into()),
                        Value::Bytes(tst_der),
                    )])]),
                )]),
            )]),
            Value::Null,
            Value::Bytes(sig_bytes),
        ])),
    ));
    let claim_with_tsa = PublicClaim::new(
        orig_claim.claim_cbor,
        cose_with_tsa,
        orig_claim.hard_binding_assertion,
    );

    let mode = ProofMode::parse("fast").unwrap();
    let edit = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });
    let (stmt, public, proof) =
        prove_edit_mode(&signed_jpg, &[excl], edit, mode).expect("prove clear crop for CLI test");
    let params = stmt.header.check().unwrap();
    let edited_bytes = stmt
        .edit
        .plan(&params)
        .unwrap()
        .write_jpeg(&params, &public.blocks)
        .unwrap();

    let proof_path = tmp("cli_tsa.proof");
    let stmt_path = tmp("cli_tsa.proof.json");
    let edited_path = tmp("cli_tsa.edited.jpg");
    let claim_path = tmp("cli_tsa.c2pa-claim");
    let cam_ca_path = tmp("cli_tsa_cam_ca.pem");
    let tsa_ca_path = tmp("cli_tsa_root_ca.pem");
    let wrong_tsa_path = tmp("cli_tsa_wrong_ca.pem");
    let empty_pem_path = tmp("cli_tsa_empty.pem");

    std::fs::write(&proof_path, proof.to_bytes()).unwrap();
    std::fs::write(&stmt_path, StatementFile::new(mode, &stmt, &public.digest).to_json()).unwrap();
    std::fs::write(&edited_path, &edited_bytes).unwrap();
    std::fs::write(&claim_path, claim_with_tsa.to_cbor().unwrap()).unwrap();
    std::fs::write(&cam_ca_path, &cam_ca.cert_pem).unwrap();
    std::fs::write(&tsa_ca_path, &tsa_ca.cert_pem).unwrap();
    std::fs::write(&wrong_tsa_path, &wrong_tsa_ca.cert_pem).unwrap();
    std::fs::write(&empty_pem_path, "   \n").unwrap();

    let base_args = [
        proof_path.to_str().unwrap(),
        stmt_path.to_str().unwrap(),
        edited_path.to_str().unwrap(),
        claim_path.to_str().unwrap(),
        "--mode",
        "fast",
    ];

    // 1. Without `--tsa-trust`: expired leaf is checked at current UTC time and rejected.
    let out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
        .args(base_args)
        .args(["--trust", cam_ca_path.to_str().unwrap()])
        .output()
        .expect("run verify-provenance without --tsa-trust");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && stderr.contains("invalid at verification_time"),
        "expected expired-leaf rejection without --tsa-trust, got status={} stderr={stderr}",
        out.status
    );

    // 2. With unrelated `--tsa-trust`: timestamp token is untrusted, so expired leaf is still rejected.
    let out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
        .args(base_args)
        .args([
            "--trust",
            cam_ca_path.to_str().unwrap(),
            "--tsa-trust",
            wrong_tsa_path.to_str().unwrap(),
        ])
        .output()
        .expect("run verify-provenance with wrong --tsa-trust");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && stderr.contains("RFC 3161 timestamp"),
        "expected timestamp rejection with wrong --tsa-trust, got status={} stderr={stderr}",
        out.status
    );

    // 3. With empty `--tsa-trust` PEM: rejected cleanly.
    let out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
        .args(base_args)
        .args([
            "--trust",
            cam_ca_path.to_str().unwrap(),
            "--tsa-trust",
            empty_pem_path.to_str().unwrap(),
        ])
        .output()
        .expect("run verify-provenance with empty --tsa-trust");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && stderr.contains("contains no certificates"),
        "expected empty PEM error, got status={} stderr={stderr}",
        out.status
    );

    // 4. With matching `--trust` and `--tsa-trust`: accepted & trusted at verified sigTst2 genTime.
    let out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
        .args(base_args)
        .args([
            "--trust",
            cam_ca_path.to_str().unwrap(),
            "--tsa-trust",
            tsa_ca_path.to_str().unwrap(),
        ])
        .output()
        .expect("run verify-provenance with matching --tsa-trust");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "expected acceptance with --tsa-trust, stderr={stderr}"
    );
    assert!(
        stdout.contains("valid at verified sigTst2 timestamp 2024-06-15"),
        "missing verified timestamp line in stdout: {stdout}"
    );
    assert!(stdout.contains("trust anchor: anchored"), "stdout: {stdout}");
    assert!(stdout.contains("accepted (trusted)"), "stdout: {stdout}");

    // 5. With `--allow-untrusted` and matching `--tsa-trust`: accepted (untrusted) at verified timestamp.
    let out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
        .args(base_args)
        .args([
            "--allow-untrusted",
            "--tsa-trust",
            tsa_ca_path.to_str().unwrap(),
        ])
        .output()
        .expect("run verify-provenance --allow-untrusted --tsa-trust");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "expected acceptance with --allow-untrusted --tsa-trust, stderr={stderr}"
    );
    assert!(
        stdout.contains("valid at verified sigTst2 timestamp 2024-06-15"),
        "stdout: {stdout}"
    );
    assert!(
        stdout.contains("accepted (cryptographically valid, trust not established)"),
        "stdout: {stdout}"
    );
}

// =========================================================================
// Test 14: Capture-origin actions/digitalSourceType policy, gathered_assertions
//          hard-binding rejection, and camera-signer allow-list enforcement
// =========================================================================

#[test]
fn capture_origin_and_signer_policy_enforced() {
    let base = synthetic_jpeg(32, 32, 901);
    let root_ca = make_p256_ca_cert(
        150,
        "CN=Shared C2PA Root CA,O=Verbatim",
        "CN=Shared C2PA Root CA,O=Verbatim",
        None,
        DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2035, 1, 1, 0, 0, 0).unwrap(),
        Some(1),
    );
    let ai_ica = make_p256_ca_cert(
        151,
        "CN=Cloud AI Generator ICA,O=Verbatim",
        "CN=Shared C2PA Root CA,O=Verbatim",
        Some(&root_ca.signing_key),
        DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2032, 1, 1, 0, 0, 0).unwrap(),
        Some(0),
    );
    let ai_leaf = make_p256_cert(
        152,
        "CN=Cloud AI Signer,O=Verbatim",
        "CN=Cloud AI Generator ICA,O=Verbatim",
        Some(&ai_ica.signing_key),
        DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2029, 1, 1, 0, 0, 0).unwrap(),
    );

    let mode = ProofMode::parse("fast").unwrap();
    let edit = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });

    // Helper building a signed JPEG with a custom `c2pa.actions.v2` payload and claim map layout.
    let build_signed_with_actions = |actions_cbor: Option<Vec<u8>>, put_hb_in_gathered: bool| -> (Vec<u8>, (usize, usize)) {
        let rest = &base[2..];
        let mut hasher = Sha256::new();
        hasher.update(&base[0..2]);
        hasher.update(rest);
        let asset_hash: [u8; 32] = hasher.finalize().into();

        let make_manifest = |excl_len: usize| -> Vec<u8> {
            let hd_cbor = cbor_encode(&Value::Map(vec![
                (
                    Value::Text("exclusions".into()),
                    Value::Array(vec![Value::Map(vec![
                        (Value::Text("start".into()), Value::Integer(2.into())),
                        (Value::Text("length".into()), Value::Integer((excl_len as u64).into())),
                    ])]),
                ),
                (Value::Text("alg".into()), Value::Text("sha256".into())),
                (Value::Text("hash".into()), Value::Bytes(asset_hash.to_vec())),
                (Value::Text("pad".into()), Value::Bytes(vec![0u8; 16])),
            ]));
            let hd_body = make_jumb_body(UUID_CBOR, "c2pa.hash.data", &[make_box(*b"cbor", &hd_cbor)]);
            let hd_digest: [u8; 32] = Sha256::digest(&hd_body).into();
            let mut assertion_boxes = vec![make_box(*b"jumb", &hd_body)];
            let mut created = Vec::new();
            let mut gathered = Vec::new();

            let hb_ref = Value::Map(vec![
                (Value::Text("url".into()), Value::Text("self#jumbf=c2pa.assertions/c2pa.hash.data".into())),
                (Value::Text("hash".into()), Value::Bytes(hd_digest.to_vec())),
            ]);
            if put_hb_in_gathered {
                gathered.push(hb_ref);
            } else {
                created.push(hb_ref);
            }

            if let Some(ref act_bytes) = actions_cbor {
                let act_body = make_jumb_body(UUID_CBOR, "c2pa.actions.v2", &[make_box(*b"cbor", act_bytes)]);
                let act_digest: [u8; 32] = Sha256::digest(&act_body).into();
                assertion_boxes.push(make_box(*b"jumb", &act_body));
                created.push(Value::Map(vec![
                    (Value::Text("url".into()), Value::Text("self#jumbf=c2pa.assertions/c2pa.actions.v2".into())),
                    (Value::Text("hash".into()), Value::Bytes(act_digest.to_vec())),
                ]));
            }

            let mut claim_entries = vec![
                (Value::Text("instanceID".into()), Value::Text("iid:origin-policy".into())),
                (Value::Text("created_assertions".into()), Value::Array(created)),
                (Value::Text("alg".into()), Value::Text("sha256".into())),
            ];
            if !gathered.is_empty() {
                claim_entries.push((Value::Text("gathered_assertions".into()), Value::Array(gathered)));
            }
            let claim_cbor = cbor_encode(&Value::Map(claim_entries));
            let prot = cbor_encode(&Value::Map(vec![
                (Value::Integer(1.into()), Value::Integer((-7).into())),
                (
                    Value::Integer(33.into()),
                    Value::Array(vec![
                        Value::Bytes(ai_leaf.cert_der.clone()),
                        Value::Bytes(ai_ica.cert_der.clone()),
                    ]),
                ),
            ]));
            let sig: P256Sig = ai_leaf
                .signing_key
                .sign(&encode_sig_structure(&prot, &claim_cbor).unwrap());
            let cose = cbor_encode(&Value::Tag(
                18,
                Box::new(Value::Array(vec![
                    Value::Bytes(prot),
                    Value::Map(Vec::new()),
                    Value::Null,
                    Value::Bytes(sig.to_bytes().to_vec()),
                ])),
            ));
            make_jumb(
                UUID_STANDARD_MANIFEST,
                "urn:c2pa:origin-test",
                &[
                    make_jumb(UUID_SIGNATURE, "c2pa.signature", &[make_box(*b"cbor", &cose)]),
                    make_jumb(UUID_CLAIM, "c2pa.claim.v2", &[make_box(*b"cbor", &claim_cbor)]),
                    make_jumb(UUID_ASSERTION_STORE, "c2pa.assertions", &assertion_boxes),
                ],
            )
        };

        let dummy_app11 = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[make_manifest(1200)]), 1, 60000);
        let app11_len = dummy_app11.len();
        let app11 = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[make_manifest(app11_len)]), 1, 60000);
        assert_eq!(app11.len(), app11_len);
        let mut out = Vec::with_capacity(base.len() + app11_len);
        out.extend_from_slice(&base[0..2]);
        out.extend_from_slice(&app11);
        out.extend_from_slice(rest);
        (out, (2, app11_len))
    };

    // 1. AI-generated image (`trainedAlgorithmicMedia`) signed under shared root CA MUST be rejected in strict mode,
    //    while `ClaimView` surfaces `actions` and `digital_source_type`, and stripping/tampering `actions_assertions` fails.
    let ai_actions = cbor_encode(&Value::Map(vec![(
        Value::Text("actions".into()),
        Value::Array(vec![Value::Map(vec![
            (Value::Text("action".into()), Value::Text("c2pa.created".into())),
            (
                Value::Text("digitalSourceType".into()),
                Value::Text("http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia".into()),
            ),
            (Value::Text("softwareAgent".into()), Value::Text("SynthGen/2.0".into())),
        ])]),
    )]));
    let (ai_jpg, ai_excl) = build_signed_with_actions(Some(ai_actions), false);
    let ai_claim = PublicClaim::from_jpeg(&ai_jpg).expect("extract AI claim");
    assert_eq!(ai_claim.actions_assertions.len(), 1);
    let ai_view = ai_claim.view().expect("AI ClaimView");
    assert_eq!(
        ai_view.digital_source_type.as_deref(),
        Some("http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia")
    );
    assert_eq!(ai_view.actions.len(), 1);
    assert_eq!(ai_view.actions[0].action, "c2pa.created");
    assert_eq!(ai_view.actions[0].software_agent.as_deref(), Some("SynthGen/2.0"));

    // Stripping `actions_assertions` from a signed claim that references `c2pa.actions.v2` must be rejected.
    let mut stripped_ai = ai_claim.clone();
    stripped_ai.actions_assertions.clear();
    assert!(verify_public_claim(&stripped_ai, &[]).is_err());

    // Mutating `actions_assertions` must fail `AssertionHashStatus::Mismatch`.
    let mut tampered_ai = ai_claim.clone();
    let last_b = tampered_ai.actions_assertions[0].len() - 1;
    tampered_ai.actions_assertions[0][last_b] ^= 0x01;
    let tampered_cv = verify_public_claim(&tampered_ai, &[]).unwrap();
    assert!(matches!(tampered_cv.assertion_hash, AssertionHashStatus::Mismatch { .. }));

    let (stmt, public, proof) = prove_edit_mode(&ai_jpg, &[ai_excl], edit.clone(), mode).unwrap();
    let params = stmt.header.check().unwrap();
    let edited = stmt.edit.plan(&params).unwrap().write_jpeg(&params, &public.blocks).unwrap();
    let stmt_json = StatementFile::new(mode, &stmt, &public.digest).to_json();
    let proof_bytes = proof.to_bytes();

    let ai_err = verify_provenance_with_options(
        &proof_bytes,
        &stmt_json,
        &edited,
        &ai_claim.to_cbor().unwrap(),
        Some(root_ca.cert_pem.as_bytes()),
        VerifyOptions::strict().with_required_mode(mode),
    )
    .expect_err("strict provenance verification must reject trainedAlgorithmicMedia origin");
    assert!(
        matches!(ai_err, ProvenanceError::ClaimRejected { ref reason, .. } if reason.contains("digitalSourceType")),
        "expected digitalSourceType rejection, got {ai_err:?}"
    );

    // 2. Software creation (`digitalCreation`) and software editing (`c2pa.edited`) must also be rejected in strict mode.
    for bad_actions in [
        cbor_encode(&Value::Map(vec![(
            Value::Text("actions".into()),
            Value::Array(vec![Value::Map(vec![
                (Value::Text("action".into()), Value::Text("c2pa.created".into())),
                (
                    Value::Text("digitalSourceType".into()),
                    Value::Text("http://cv.iptc.org/newscodes/digitalsourcetype/digitalCreation".into()),
                ),
            ])]),
        )])),
        cbor_encode(&Value::Map(vec![(
            Value::Text("actions".into()),
            Value::Array(vec![
                Value::Map(vec![
                    (Value::Text("action".into()), Value::Text("c2pa.created".into())),
                    (
                        Value::Text("digitalSourceType".into()),
                        Value::Text("http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture".into()),
                    ),
                ]),
                Value::Map(vec![
                    (Value::Text("action".into()), Value::Text("c2pa.edited".into())),
                    (Value::Text("softwareAgent".into()), Value::Text("PhotoEditor/4.0".into())),
                ]),
            ]),
        )])),
    ] {
        let (sw_jpg, sw_excl) = build_signed_with_actions(Some(bad_actions), false);
        let sw_claim = PublicClaim::from_jpeg(&sw_jpg).unwrap();
        let (sw_stmt, sw_pub, sw_proof) = prove_edit_mode(&sw_jpg, &[sw_excl], edit.clone(), mode).unwrap();
        let sw_p = sw_stmt.header.check().unwrap();
        let sw_ed = sw_stmt.edit.plan(&sw_p).unwrap().write_jpeg(&sw_p, &sw_pub.blocks).unwrap();
        let sw_err = verify_provenance_with_options(
            &sw_proof.to_bytes(),
            &StatementFile::new(mode, &sw_stmt, &sw_pub.digest).to_json(),
            &sw_ed,
            &sw_claim.to_cbor().unwrap(),
            Some(root_ca.cert_pem.as_bytes()),
            VerifyOptions::strict().with_required_mode(mode),
        )
        .expect_err("strict mode must reject software-created or software-edited claims");
        assert!(matches!(sw_err, ProvenanceError::ClaimRejected { .. }), "got {sw_err:?}");
    }

    // 3. Hard-binding assertion placed in v2 `gathered_assertions` (and hybrid v1+v2 claims) must be rejected.
    let (gath_jpg, _) = build_signed_with_actions(None, true);
    let gath_claim = PublicClaim::from_jpeg(&gath_jpg).unwrap();
    let gath_err = verify_public_claim(&gath_claim, &[]).expect_err("gathered hard-binding must fail");
    assert!(matches!(gath_err, C2paError::InvalidClaim(ref s) if s.contains("gathered_assertions")));

    let hybrid_claim_cbor = cbor_encode(&Value::Map(vec![
        (Value::Text("assertions".into()), Value::Array(Vec::new())),
        (Value::Text("created_assertions".into()), Value::Array(Vec::new())),
    ]));
    assert!(verbatim_c2pa::claim::parse_claim(&hybrid_claim_cbor).is_err());

    // 4. Camera captures (`digitalCapture`, Pixel-style `computationalCapture`, and legacy `c2pa.created`
    //    without `digitalSourceType`) are accepted in strict mode, and `--camera-allowlist` pins
    //    camera signers while rejecting sibling non-camera ICAs under the same root CA.
    let cam_ica = make_p256_ca_cert(
        153,
        "CN=Hardware Camera ICA,O=Verbatim",
        "CN=Shared C2PA Root CA,O=Verbatim",
        Some(&root_ca.signing_key),
        DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2032, 1, 1, 0, 0, 0).unwrap(),
        Some(0),
    );
    let cam_leaf = make_p256_cert(
        154,
        "CN=Hardware Camera Unit 42,O=Verbatim",
        "CN=Hardware Camera ICA,O=Verbatim",
        Some(&cam_ica.signing_key),
        DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2029, 1, 1, 0, 0, 0).unwrap(),
    );

    // Non-camera leaf claiming `digitalCapture` is still rejected when `camera_signer_allowlist = [cam_ica]`.
    let fake_cap_actions = cbor_encode(&Value::Map(vec![(
        Value::Text("actions".into()),
        Value::Array(vec![Value::Map(vec![
            (Value::Text("action".into()), Value::Text("c2pa.created".into())),
            (
                Value::Text("digitalSourceType".into()),
                Value::Text("http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture".into()),
            ),
        ])]),
    )]));
    let (fake_cap_jpg, fake_cap_excl) = build_signed_with_actions(Some(fake_cap_actions), false);
    let fake_cap_claim = PublicClaim::from_jpeg(&fake_cap_jpg).unwrap();
    let (fc_stmt, fc_pub, fc_proof) = prove_edit_mode(&fake_cap_jpg, &[fake_cap_excl], edit.clone(), mode).unwrap();
    let fc_p = fc_stmt.header.check().unwrap();
    let fc_ed = fc_stmt.edit.plan(&fc_p).unwrap().write_jpeg(&fc_p, &fc_pub.blocks).unwrap();
    let cam_ica_certs = load_trust_anchors_pem(cam_ica.cert_pem.as_bytes()).unwrap();
    let allow_err = verify_provenance_with_options(
        &fc_proof.to_bytes(),
        &StatementFile::new(mode, &fc_stmt, &fc_pub.digest).to_json(),
        &fc_ed,
        &fake_cap_claim.to_cbor().unwrap(),
        Some(root_ca.cert_pem.as_bytes()),
        VerifyOptions::strict()
            .with_required_mode(mode)
            .with_camera_signer_allowlist(cam_ica_certs.clone()),
    )
    .expect_err("non-allow-listed ICA must be rejected when camera_signer_allowlist is configured");
    assert!(
        matches!(allow_err, ProvenanceError::ClaimRejected { ref reason, .. } if reason.contains("allow-list")),
        "expected allow-list rejection, got {allow_err:?}"
    );

    // Build genuine camera capture signed by `cam_leaf -> cam_ica -> root_ca` with `computationalCapture`.
    for dst_opt in [
        Some("http://cv.iptc.org/newscodes/digitalsourcetype/computationalCapture"),
        Some("https://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"),
        None,
    ] {
        let mut act_map = vec![(Value::Text("action".into()), Value::Text("c2pa.created".into()))];
        if let Some(d) = dst_opt {
            act_map.push((Value::Text("digitalSourceType".into()), Value::Text(d.into())));
        }
        let act_cbor = cbor_encode(&Value::Map(vec![(
            Value::Text("actions".into()),
            Value::Array(vec![Value::Map(act_map)]),
        )]));
        let rest = &base[2..];
        let mut hasher = Sha256::new();
        hasher.update(&base[0..2]);
        hasher.update(rest);
        let asset_hash: [u8; 32] = hasher.finalize().into();

        let make_cam_m = |excl_len: usize| -> Vec<u8> {
            let hd_cbor = cbor_encode(&Value::Map(vec![
                (
                    Value::Text("exclusions".into()),
                    Value::Array(vec![Value::Map(vec![
                        (Value::Text("start".into()), Value::Integer(2.into())),
                        (Value::Text("length".into()), Value::Integer((excl_len as u64).into())),
                    ])]),
                ),
                (Value::Text("alg".into()), Value::Text("sha256".into())),
                (Value::Text("hash".into()), Value::Bytes(asset_hash.to_vec())),
            ]));
            let hd_body = make_jumb_body(UUID_CBOR, "c2pa.hash.data", &[make_box(*b"cbor", &hd_cbor)]);
            let hd_digest: [u8; 32] = Sha256::digest(&hd_body).into();
            let act_body = make_jumb_body(UUID_CBOR, "c2pa.actions.v2", &[make_box(*b"cbor", &act_cbor)]);
            let act_digest: [u8; 32] = Sha256::digest(&act_body).into();
            let claim_cbor = cbor_encode(&Value::Map(vec![
                (Value::Text("instanceID".into()), Value::Text("iid:cam-capture".into())),
                (
                    Value::Text("created_assertions".into()),
                    Value::Array(vec![
                        Value::Map(vec![
                            (Value::Text("url".into()), Value::Text("self#jumbf=c2pa.assertions/c2pa.hash.data".into())),
                            (Value::Text("hash".into()), Value::Bytes(hd_digest.to_vec())),
                        ]),
                        Value::Map(vec![
                            (Value::Text("url".into()), Value::Text("self#jumbf=c2pa.assertions/c2pa.actions.v2".into())),
                            (Value::Text("hash".into()), Value::Bytes(act_digest.to_vec())),
                        ]),
                    ]),
                ),
                (Value::Text("alg".into()), Value::Text("sha256".into())),
            ]));
            let prot = cbor_encode(&Value::Map(vec![
                (Value::Integer(1.into()), Value::Integer((-7).into())),
                (
                    Value::Integer(33.into()),
                    Value::Array(vec![
                        Value::Bytes(cam_leaf.cert_der.clone()),
                        Value::Bytes(cam_ica.cert_der.clone()),
                    ]),
                ),
            ]));
            let sig: P256Sig = cam_leaf.signing_key.sign(&encode_sig_structure(&prot, &claim_cbor).unwrap());
            let cose = cbor_encode(&Value::Tag(
                18,
                Box::new(Value::Array(vec![
                    Value::Bytes(prot),
                    Value::Map(Vec::new()),
                    Value::Null,
                    Value::Bytes(sig.to_bytes().to_vec()),
                ])),
            ));
            make_jumb(
                UUID_STANDARD_MANIFEST,
                "urn:c2pa:cam-1",
                &[
                    make_jumb(UUID_SIGNATURE, "c2pa.signature", &[make_box(*b"cbor", &cose)]),
                    make_jumb(UUID_CLAIM, "c2pa.claim.v2", &[make_box(*b"cbor", &claim_cbor)]),
                    make_jumb(
                        UUID_ASSERTION_STORE,
                        "c2pa.assertions",
                        &[make_box(*b"jumb", &hd_body), make_box(*b"jumb", &act_body)],
                    ),
                ],
            )
        };
        let d_app = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[make_cam_m(1200)]), 1, 60000);
        let app_len = d_app.len();
        let app = wrap_app11(&make_jumb(UUID_MANIFEST_STORE, "c2pa", &[make_cam_m(app_len)]), 1, 60000);
        let mut cam_jpg = Vec::with_capacity(base.len() + app_len);
        cam_jpg.extend_from_slice(&base[0..2]);
        cam_jpg.extend_from_slice(&app);
        cam_jpg.extend_from_slice(rest);

        let cam_claim = PublicClaim::from_jpeg(&cam_jpg).unwrap();
        let (c_stmt, c_pub, c_proof) = prove_edit_mode(&cam_jpg, &[(2, app_len)], edit.clone(), mode).unwrap();
        let c_p = c_stmt.header.check().unwrap();
        let c_ed = c_stmt.edit.plan(&c_p).unwrap().write_jpeg(&c_p, &c_pub.blocks).unwrap();
        let c_stmt_json = StatementFile::new(mode, &c_stmt, &c_pub.digest).to_json();
        let c_proof_bytes = c_proof.to_bytes();

        let outcome = verify_provenance_with_options(
            &c_proof_bytes,
            &c_stmt_json,
            &c_ed,
            &cam_claim.to_cbor().unwrap(),
            Some(root_ca.cert_pem.as_bytes()),
            VerifyOptions::strict()
                .with_required_mode(mode)
                .with_camera_signer_allowlist(cam_ica_certs.clone()),
        )
        .expect("camera capture matching camera ICA allow-list must succeed");
        assert!(outcome.is_trusted());
        assert_eq!(outcome.report().claim.view.digital_source_type.as_deref(), dst_opt);

        if dst_opt == Some("http://cv.iptc.org/newscodes/digitalsourcetype/computationalCapture") {
            let p_pf = tmp("cli_allow_ok.proof");
            let s_pf = tmp("cli_allow_ok.json");
            let e_pf = tmp("cli_allow_ok.jpg");
            let c_pf = tmp("cli_allow_ok.c2pa-claim");
            let c_bad_pf = tmp("cli_allow_bad.c2pa-claim");
            let root_pf = tmp("cli_allow_root.pem");
            let allow_pf = tmp("cli_allow_cam.pem");
            std::fs::write(&p_pf, &c_proof_bytes).unwrap();
            std::fs::write(&s_pf, &c_stmt_json).unwrap();
            std::fs::write(&e_pf, &c_ed).unwrap();
            std::fs::write(&c_pf, cam_claim.to_cbor().unwrap()).unwrap();
            std::fs::write(&c_bad_pf, fake_cap_claim.to_cbor().unwrap()).unwrap();
            std::fs::write(&root_pf, &root_ca.cert_pem).unwrap();
            std::fs::write(&allow_pf, &cam_ica.cert_pem).unwrap();

            let ok_out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
                .args([
                    p_pf.to_str().unwrap(),
                    s_pf.to_str().unwrap(),
                    e_pf.to_str().unwrap(),
                    c_pf.to_str().unwrap(),
                    "--trust",
                    root_pf.to_str().unwrap(),
                    "--camera-allowlist",
                    allow_pf.to_str().unwrap(),
                    "--mode",
                    "fast",
                ])
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&ok_out.stdout);
            assert!(ok_out.status.success(), "stderr={}", String::from_utf8_lossy(&ok_out.stderr));
            assert!(stdout.contains("digital source type: http://cv.iptc.org/newscodes/digitalsourcetype/computationalCapture"));
            assert!(stdout.contains("actions: c2pa.created"));
            assert!(stdout.contains("accepted (trusted)"));

            let bad_out = Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
                .args([
                    p_pf.to_str().unwrap(),
                    s_pf.to_str().unwrap(),
                    e_pf.to_str().unwrap(),
                    c_bad_pf.to_str().unwrap(),
                    "--trust",
                    root_pf.to_str().unwrap(),
                    "--camera-allowlist",
                    allow_pf.to_str().unwrap(),
                    "--mode",
                    "fast",
                ])
                .output()
                .unwrap();
            assert!(!bad_out.status.success());
        }
    }
}

// =========================================================================
// Test 15: DoS caps (redact count, x5chain length, RSASSA-PSS saltLength,
//          CBOR size_hint & duplicate keys, clear bincode bounds) and
//          pre-setup claim/binding verification order
// =========================================================================

#[test]
fn dos_caps_and_pre_setup_claim_verification() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::time::Instant;

    let base = synthetic_jpeg(32, 32, 950);
    let base_hdr = PublicHeader::from_file(&base, &[]).unwrap();
    let base_params = base_hdr.check().unwrap();

    // 1. Redaction rectangle count cap: 2,000 rectangles must be rejected immediately.
    let many_rects = vec![CropRect { x: 0, y: 0, w: 16, h: 16 }; 2_000];
    assert!(
        Edit::redact(many_rects).plan(&base_params).is_err(),
        "Edit::plan must cap redaction rectangle count"
    );

    // 2. x5chain length cap: a COSE header carrying 9 certificates must be rejected.
    let cert = make_p256_cert(
        160,
        "CN=Chain Cap Test,O=Verbatim",
        "CN=Chain Cap Test,O=Verbatim",
        None,
        DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2029, 1, 1, 0, 0, 0).unwrap(),
    );
    let long_x5: Vec<Value> = (0..9).map(|_| Value::Bytes(cert.cert_der.clone())).collect();
    let long_prot = cbor_encode(&Value::Map(vec![
        (Value::Integer(1.into()), Value::Integer((-7).into())),
        (Value::Integer(33.into()), Value::Array(long_x5)),
    ]));
    let long_cose = cbor_encode(&Value::Tag(
        18,
        Box::new(Value::Array(vec![
            Value::Bytes(long_prot),
            Value::Map(Vec::new()),
            Value::Null,
            Value::Bytes(vec![0u8; 64]),
        ])),
    ));
    assert!(
        verbatim_c2pa::cose::parse_cose_sign1(&long_cose).is_err(),
        "parse_cose_sign1 must reject x5chain longer than 8 certificates"
    );

    // 3. RSASSA-PSS unbounded saltLength (`usize::MAX - 32`) on an X.509 certificate must return
    //    `CertSigOutcome::Invalid` cleanly without panicking on arithmetic overflow or slice bounds.
    {
        // Build a minimal self-signed certificate carrying an RSA-2048 SPKI and RSASSA-PSS
        // signatureAlgorithm with `[2] EXPLICIT INTEGER (usize::MAX - 32)`.
        // Pre-encoded valid 2048-bit RSA public key SPKI (`n = 2^2047 + 1`, `e = 65537`).
        let mut modulus = vec![0u8; 256];
        modulus[0] = 0x80;
        modulus[255] = 0x01;
        let rsa_pub = rsa::RsaPublicKey::new(
            rsa::BigUint::from_bytes_be(&modulus),
            rsa::BigUint::from(65537u32),
        )
        .unwrap();
        let spki_doc = rsa_pub.to_public_key_der().unwrap();
        let spki = SubjectPublicKeyInfoOwned::from_der(spki_doc.as_bytes()).unwrap();

        // RSASSA-PSS-params SEQUENCE: [0] SHA-256, [1] MGF1(SHA-256), [2] INTEGER (usize::MAX - 32).
        let salt_be = (usize::MAX - 32).to_be_bytes();
        // Leading byte has MSB set (0xFF), so prepend 0x00 for positive ASN.1 INTEGER.
        let mut salt_int_tlv = vec![0x02, (salt_be.len() + 1) as u8, 0x00];
        salt_int_tlv.extend_from_slice(&salt_be);
        let mut tag2 = vec![0xA2, salt_int_tlv.len() as u8];
        tag2.extend_from_slice(&salt_int_tlv);
        // [0] EXPLICIT AlgorithmIdentifier(SHA-256): A0 0D 30 0B 06 09 60 86 48 01 65 03 04 02 01
        let tag0 = [
            0xA0, 0x0D, 0x30, 0x0B, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02,
            0x01,
        ];
        // [1] EXPLICIT AlgorithmIdentifier(MGF1, AlgorithmIdentifier(SHA-256)):
        let tag1 = [
            0xA1, 0x1A, 0x30, 0x18, 0x06, 0x09, 0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01,
            0x08, 0x30, 0x0B, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01,
        ];
        let mut seq_body = Vec::new();
        seq_body.extend_from_slice(&tag0);
        seq_body.extend_from_slice(&tag1);
        seq_body.extend_from_slice(&tag2);
        let mut pss_params_der = vec![0x30, seq_body.len() as u8];
        pss_params_der.extend_from_slice(&seq_body);

        let pss_alg = AlgorithmIdentifierOwned {
            oid: ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.10"),
            parameters: Some(der::asn1::Any::from_der(&pss_params_der).unwrap()),
        };
        let dn = Name::from_str("CN=RSA PSS Overflow CA,O=Verbatim").unwrap();
        let exts = vec![
            BasicConstraints { ca: true, path_len_constraint: None }
                .to_extension(&dn, &[])
                .unwrap(),
            KeyUsage(KeyUsages::KeyCertSign.into())
                .to_extension(&dn, &[])
                .unwrap(),
        ];
        let tbs = TbsCertificate {
            version: Version::V3,
            serial_number: SerialNumber::from(77u32),
            signature: pss_alg.clone(),
            issuer: dn.clone(),
            validity: Validity {
                not_before: Time::UtcTime(
                    UtcTime::from_date_time(DateTime::new(2025, 1, 1, 0, 0, 0).unwrap()).unwrap(),
                ),
                not_after: Time::UtcTime(
                    UtcTime::from_date_time(DateTime::new(2030, 1, 1, 0, 0, 0).unwrap()).unwrap(),
                ),
            },
            subject: dn,
            subject_public_key_info: spki,
            issuer_unique_id: None,
            subject_unique_id: None,
            extensions: Some(exts),
        };
        let pss_cert = Certificate {
            tbs_certificate: tbs,
            signature_algorithm: pss_alg,
            signature: BitString::from_bytes(&vec![0x01u8; 256]).unwrap(),
        };
        let res = catch_unwind(AssertUnwindSafe(|| {
            verbatim_c2pa::x509::verify_cert_issued_by(&pss_cert, &pss_cert)
        }));
        assert!(
            res.is_ok(),
            "verify_cert_issued_by panicked on huge RSASSA-PSS saltLength"
        );
        assert!(matches!(
            res.unwrap(),
            verbatim_c2pa::x509::CertSigOutcome::Invalid(_)
        ));
    }

    // 4. Clear-mode proof deserialization must reject trailing bytes.
    let clear_mode = ProofMode::parse("fast").unwrap();
    let (_, _, clear_proof) =
        prove_edit_mode(&base, &[], Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 }), clear_mode)
            .unwrap();
    let clear_proof_bytes = clear_proof.to_bytes();
    drop(clear_proof);
    {
        let mut wire = clear_proof_bytes.clone();
        wire.extend_from_slice(b"TRAILING");
        assert!(
            verbatim_jpeg::EditProof::from_bytes(clear_mode, &wire).is_err(),
            "EditProof::from_bytes(Clear) must reject trailing bytes"
        );
    }

    // 5. Provenance check must verify the C2PA claim & manifest digest BEFORE paying circuit setup
    //    on a large 30 MP statement.
    {
        let (signed_jpg, _) = embed_signed_manifest(&base, &cert, "iid:order-check", 60000);
        let valid_small_claim = PublicClaim::from_jpeg(&signed_jpg).unwrap();
        let wrong_anchor = make_p256_cert(
            161,
            "CN=Wrong Root,O=Verbatim",
            "CN=Wrong Root,O=Verbatim",
            None,
            DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
            DateTime::new(2029, 1, 1, 0, 0, 0).unwrap(),
        );

        let mut huge_hdr = base_hdr.clone();
        let sof = huge_hdr
            .segments
            .iter_mut()
            .find(|s| s.marker == verbatim_jpeg::layout::SOF0)
            .unwrap();
        let p = sof.payload.as_mut().unwrap();
        p[1..3].copy_from_slice(&5000u16.to_be_bytes());
        p[3..5].copy_from_slice(&6000u16.to_be_bytes());
        huge_hdr.eoi = huge_hdr.sos_end() + 28_000_000;
        huge_hdr.file_len = huge_hdr.eoi + 2;
        huge_hdr.n_destuffed = 28_000_000;

        let huge_stmt = EditStatement {
            header: huge_hdr,
            edit: Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 }),
            nu: Some(15),
        };
        let huge_sf = StatementFile::with_nu(clear_mode, &huge_stmt, 15, &[0xAB; 32]);

        let t0 = Instant::now();
        let err = verify_provenance_with_options(
            &clear_proof_bytes,
            &huge_sf.to_json(),
            &base,
            &valid_small_claim.to_cbor().unwrap(),
            Some(wrong_anchor.cert_pem.as_bytes()),
            VerifyOptions::strict().with_required_mode(clear_mode),
        )
        .expect_err("untrusted claim on huge statement must fail");
        let elapsed = t0.elapsed().as_secs_f64();
        assert!(
            matches!(err, ProvenanceError::ClaimRejected { .. }),
            "expected ClaimRejected before setup, got {err:?}"
        );
        assert!(
            elapsed < 0.15,
            "untrusted claim took {elapsed:.3}s (circuit setup ran before claim check!)"
        );
    }

    // 6. 9-byte CBOR size_hint OOM bombs (`Array(1 << 40)` and `Map(1 << 40)`), deep CBOR
    //    nesting, duplicate CBOR map keys, 48-byte Clear bincode `Vec(1 << 40)` bomb, and X.509
    //    outer/inner `signatureAlgorithm` mismatch must all fail fast without OOM or panic.
    {
        let cbor_arr_bomb = [0x9Bu8, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00];
        let cbor_map_bomb = [0xBBu8, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00];
        let cbor_bstr_bomb = [0x5Bu8, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00];
        for bomb in [&cbor_arr_bomb[..], &cbor_map_bomb[..], &cbor_bstr_bomb[..]] {
            assert!(PublicClaim::from_cbor(bomb).is_err());
            assert!(verbatim_c2pa::claim::parse_claim(bomb).is_err());
        }

        // Deeply nested 1-element CBOR arrays `[0x81; 64]` + `0x00` exceeding MAX_CBOR_DEPTH.
        let mut deep_cbor = vec![0x81u8; 64];
        deep_cbor.push(0x00);
        assert!(PublicClaim::from_cbor(&deep_cbor).is_err());

        // Duplicate CBOR map keys in a claim payload must be rejected.
        let mut dup_map_cbor = vec![0xA2]; // map(2)
        dup_map_cbor.extend_from_slice(&cbor_encode(&Value::Text("alg".into())));
        dup_map_cbor.extend_from_slice(&cbor_encode(&Value::Text("sha256".into())));
        dup_map_cbor.extend_from_slice(&cbor_encode(&Value::Text("alg".into())));
        dup_map_cbor.extend_from_slice(&cbor_encode(&Value::Text("sha512".into())));
        assert!(
            verbatim_c2pa::claim::parse_claim(&dup_map_cbor).is_err(),
            "duplicate CBOR map keys in claim must be rejected"
        );

        // Clear-mode bincode length-prefix OOM bomb (`u64::MAX / 4` Vec length prefix in 64 bytes).
        let mut bincode_bomb = vec![0u8; 64];
        bincode_bomb[0..8].copy_from_slice(&(1u64 << 42).to_le_bytes());
        bincode_bomb[8..16].copy_from_slice(&(1u64 << 42).to_le_bytes());
        assert!(
            verbatim_jpeg::EditProof::from_bytes(ProofMode::parse("fast").unwrap(), &bincode_bomb)
                .is_err(),
            "Clear bincode length-prefix bomb must return Err cleanly without OOM"
        );

        // X.509 outer signatureAlgorithm != tbsCertificate.signature must be rejected.
        let mut mismatch_cert = Certificate::from_der(&cert.cert_der).unwrap();
        mismatch_cert.signature_algorithm.oid =
            ObjectIdentifier::new_unwrap("1.2.840.10045.4.3.3"); // ecdsa-with-SHA384 != SHA256
        assert!(matches!(
            verbatim_c2pa::x509::verify_cert_issued_by(&mismatch_cert, &mismatch_cert),
            verbatim_c2pa::x509::CertSigOutcome::Invalid(_)
        ));
    }
}

// =========================================================================
// Test 16: RFC 3161 errors are not swallowed, fractional-second genTime is
//          supported, and payload-only v1 sigTst is rejected on v2 claims
// =========================================================================

#[test]
fn rfc3161_errors_not_swallowed_and_v1_sigtst_rejected_on_v2() {
    let base = synthetic_jpeg(32, 32, 960);
    let cam_ca = make_p256_ca_cert(
        170,
        "CN=Timestamp Test Camera CA,O=Verbatim",
        "CN=Timestamp Test Camera CA,O=Verbatim",
        None,
        DateTime::new(2020, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2035, 1, 1, 0, 0, 0).unwrap(),
        None,
    );
    let live_leaf = make_p256_cert(
        171,
        "CN=Live Camera Leaf,O=Verbatim",
        "CN=Timestamp Test Camera CA,O=Verbatim",
        Some(&cam_ca.signing_key),
        DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2030, 1, 1, 0, 0, 0).unwrap(),
    );
    let expired_leaf = make_p256_cert(
        172,
        "CN=Expired Camera Leaf,O=Verbatim",
        "CN=Timestamp Test Camera CA,O=Verbatim",
        Some(&cam_ca.signing_key),
        DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2025, 1, 1, 0, 0, 0).unwrap(),
    );
    let tsa_ca = make_p256_ca_cert(
        173,
        "CN=Timestamp Test TSA Root,O=Verbatim",
        "CN=Timestamp Test TSA Root,O=Verbatim",
        None,
        DateTime::new(2020, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2035, 1, 1, 0, 0, 0).unwrap(),
        Some(0),
    );
    let tsa_leaf_dn = Name::from_str("CN=Timestamp Test TSA Responder,O=Verbatim").unwrap();
    let tsa_leaf = make_p256_cert_with_exts(
        174,
        "CN=Timestamp Test TSA Responder,O=Verbatim",
        "CN=Timestamp Test TSA Root,O=Verbatim",
        Some(&tsa_ca.signing_key),
        DateTime::new(2024, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2026, 1, 1, 0, 0, 0).unwrap(),
        Some(vec![
            BasicConstraints { ca: false, path_len_constraint: None }
                .to_extension(&tsa_leaf_dn, &[])
                .unwrap(),
            KeyUsage(KeyUsages::DigitalSignature.into())
                .to_extension(&tsa_leaf_dn, &[])
                .unwrap(),
            Extension {
                extn_id: ObjectIdentifier::new_unwrap("2.5.29.37"),
                critical: true,
                extn_value: der::asn1::OctetString::new(
                    ExtendedKeyUsage(vec![OID_KP_TIME_STAMPING]).to_der().unwrap(),
                )
                .unwrap(),
            },
        ]),
    );

    let cam_anchors = load_trust_anchors_pem(cam_ca.cert_pem.as_bytes()).unwrap();
    let tsa_anchors = load_trust_anchors_pem(tsa_ca.cert_pem.as_bytes()).unwrap();
    let opts_with_tsa = ClaimVerifyOptions {
        tsa_trust_anchors: tsa_anchors.clone(),
        verification_time: Some(DateTime::new(2026, 11, 22, 0, 0, 0).unwrap()),
        allow_missing_leaf_eku: false,
    };

    // 1. Live (non-expired) leaf + forged/mismatched `sigTst2` when `tsa_trust_anchors` is configured:
    //    MUST NOT swallow the RFC 3161 failure and fall back to wall-clock acceptance!
    let (live_jpg, _) = embed_signed_manifest(&base, &live_leaf, "iid:live-bad-tsa", 60000);
    let base_claim = PublicClaim::from_jpeg(&live_jpg).unwrap();
    let prot_live = cbor_encode(&Value::Map(vec![
        (Value::Integer(1.into()), Value::Integer((-7).into())),
        (
            Value::Integer(33.into()),
            Value::Array(vec![
                Value::Bytes(live_leaf.cert_der.clone()),
                Value::Bytes(cam_ca.cert_der.clone()),
            ]),
        ),
    ]));
    let sig_live: P256Sig = live_leaf
        .signing_key
        .sign(&encode_sig_structure(&prot_live, &base_claim.claim_cbor).unwrap());
    let bad_tst = build_rfc3161_tst_token(
        &tsa_leaf,
        std::slice::from_ref(&tsa_leaf.cert_der),
        &[0xDEu8; 32], // wrong messageImprint
        DateTime::new(2025, 6, 1, 0, 0, 0).unwrap(),
    );
    let live_cose_bad_tsa = cbor_encode(&Value::Tag(
        18,
        Box::new(Value::Array(vec![
            Value::Bytes(prot_live.clone()),
            Value::Map(vec![(
                Value::Text("sigTst2".into()),
                Value::Map(vec![(
                    Value::Text("tstTokens".into()),
                    Value::Array(vec![Value::Map(vec![(
                        Value::Text("val".into()),
                        Value::Bytes(bad_tst),
                    )])]),
                )]),
            )]),
            Value::Null,
            Value::Bytes(sig_live.to_bytes().to_vec()),
        ])),
    ));
    let live_claim_bad_tsa = PublicClaim::new(
        base_claim.claim_cbor.clone(),
        live_cose_bad_tsa,
        base_claim.hard_binding_assertion.clone(),
    );
    let cv_live_bad =
        verify_public_claim_with_options(&live_claim_bad_tsa, &cam_anchors, &opts_with_tsa)
            .unwrap();
    assert!(
        !cv_live_bad.is_cryptographically_valid(),
        "forged sigTst2 on live leaf must NOT be swallowed when tsa_trust_anchors are supplied: {:?}",
        cv_live_bad.leaf_validity
    );
    assert!(live_claim_bad_tsa.view_with_tsa_anchors(&tsa_anchors).is_err());

    // 2. Unparseable `sigTst2` DER bytes when `tsa_trust_anchors` is configured must also fail.
    let live_cose_unparseable = cbor_encode(&Value::Tag(
        18,
        Box::new(Value::Array(vec![
            Value::Bytes(prot_live),
            Value::Map(vec![(
                Value::Text("sigTst2".into()),
                Value::Map(vec![(
                    Value::Text("tstTokens".into()),
                    Value::Array(vec![Value::Map(vec![(
                        Value::Text("val".into()),
                        Value::Bytes(vec![0x30, 0x00]),
                    )])]),
                )]),
            )]),
            Value::Null,
            Value::Bytes(sig_live.to_bytes().to_vec()),
        ])),
    ));
    let live_claim_unparseable = PublicClaim::new(
        base_claim.claim_cbor.clone(),
        live_cose_unparseable,
        base_claim.hard_binding_assertion.clone(),
    );
    let cv_unparseable =
        verify_public_claim_with_options(&live_claim_unparseable, &cam_anchors, &opts_with_tsa)
            .unwrap();
    assert!(
        !cv_unparseable.is_cryptographically_valid(),
        "unparseable sigTst2 must NOT be swallowed when tsa_trust_anchors are supplied"
    );

    // 3. Payload-only v1 `sigTst` downgrade on a C2PA v2 (`c2pa.claim.v2`) claim MUST be rejected
    //    (preventing post-expiry key-compromise replay using a pre-obtained payload timestamp).
    let prot_exp = cbor_encode(&Value::Map(vec![
        (Value::Integer(1.into()), Value::Integer((-7).into())),
        (
            Value::Integer(33.into()),
            Value::Array(vec![
                Value::Bytes(expired_leaf.cert_der.clone()),
                Value::Bytes(cam_ca.cert_der.clone()),
            ]),
        ),
    ]));
    let sig_exp: P256Sig = expired_leaf
        .signing_key
        .sign(&encode_sig_structure(&prot_exp, &base_claim.claim_cbor).unwrap());
    let claim_imprint: [u8; 32] = Sha256::digest(&base_claim.claim_cbor).into();
    let gen_2024 = DateTime::new(2024, 6, 15, 12, 0, 0).unwrap();
    let v1_tst_over_v2_claim = build_rfc3161_tst_token(
        &tsa_leaf,
        std::slice::from_ref(&tsa_leaf.cert_der),
        &claim_imprint,
        gen_2024,
    );
    let v2_downgraded_cose = cbor_encode(&Value::Tag(
        18,
        Box::new(Value::Array(vec![
            Value::Bytes(prot_exp.clone()),
            Value::Map(vec![(
                Value::Text("sigTst".into()),
                Value::Map(vec![(
                    Value::Text("tstTokens".into()),
                    Value::Array(vec![Value::Map(vec![(
                        Value::Text("val".into()),
                        Value::Bytes(v1_tst_over_v2_claim.clone()),
                    )])]),
                )]),
            )]),
            Value::Null,
            Value::Bytes(sig_exp.to_bytes().to_vec()),
        ])),
    ));
    let v2_downgraded_claim = PublicClaim::new(
        base_claim.claim_cbor.clone(),
        v2_downgraded_cose,
        base_claim.hard_binding_assertion.clone(),
    );
    let cv_v2_downgrade =
        verify_public_claim_with_options(&v2_downgraded_claim, &cam_anchors, &opts_with_tsa)
            .unwrap();
    assert!(
        !cv_v2_downgrade.is_cryptographically_valid(),
        "v1 payload-only sigTst MUST be rejected on C2PA v2 claims: {:?}",
        cv_v2_downgrade.leaf_validity
    );
    assert!(matches!(
        cv_v2_downgrade.leaf_validity,
        TimeStatus::InvalidTimestamp { source: "sigTst", .. }
    ));

    // 4. Genuine C2PA v1 claim (`assertions` instead of `created_assertions`) with `sigTst` STILL succeeds.
    let hd_digest: [u8; 32] = Sha256::digest(&base_claim.hard_binding_assertion).into();
    let v1_claim_cbor = cbor_encode(&Value::Map(vec![
        (Value::Text("instanceID".into()), Value::Text("iid:v1-sigtst-ok".into())),
        (
            Value::Text("assertions".into()),
            Value::Array(vec![Value::Map(vec![
                (Value::Text("url".into()), Value::Text("self#jumbf=c2pa.assertions/c2pa.hash.data".into())),
                (Value::Text("hash".into()), Value::Bytes(hd_digest.to_vec())),
            ])]),
        ),
        (Value::Text("alg".into()), Value::Text("sha256".into())),
    ]));
    let v1_sig: P256Sig = expired_leaf
        .signing_key
        .sign(&encode_sig_structure(&prot_exp, &v1_claim_cbor).unwrap());
    let v1_imprint: [u8; 32] =
        Sha256::digest(encode_sigtst_structure(&prot_exp, &v1_claim_cbor).unwrap()).into();
    let v1_tst = build_rfc3161_tst_token(
        &tsa_leaf,
        std::slice::from_ref(&tsa_leaf.cert_der),
        &v1_imprint,
        gen_2024,
    );
    let v1_cose = cbor_encode(&Value::Tag(
        18,
        Box::new(Value::Array(vec![
            Value::Bytes(prot_exp.clone()),
            Value::Map(vec![(
                Value::Text("sigTst".into()),
                Value::Map(vec![(
                    Value::Text("tstTokens".into()),
                    Value::Array(vec![Value::Map(vec![(
                        Value::Text("val".into()),
                        Value::Bytes(v1_tst),
                    )])]),
                )]),
            )]),
            Value::Null,
            Value::Bytes(v1_sig.to_bytes().to_vec()),
        ])),
    ));
    let v1_claim = PublicClaim::new(v1_claim_cbor, v1_cose, base_claim.hard_binding_assertion.clone());
    let cv_v1_ok =
        verify_public_claim_with_options(&v1_claim, &cam_anchors, &opts_with_tsa).unwrap();
    assert!(cv_v1_ok.is_fully_trusted(), "valid v1 sigTst claim rejected: {cv_v1_ok:?}");

    // 5. Fractional-second RFC 3161 `genTime` (`20240615120000.523Z`) is preserved by extraction
    //    and verified cleanly by `verify_public_claim_with_options`.
    let cs0 = encode_sigtst2_structure(&prot_exp, sig_exp.to_bytes().as_slice()).unwrap();
    let cs0_imprint: [u8; 32] = Sha256::digest(&cs0).into();
    let mut frac_tst = build_rfc3161_tst_token(
        &tsa_leaf,
        std::slice::from_ref(&tsa_leaf.cert_der),
        &cs0_imprint,
        gen_2024,
    );
    // Splice `.523` into GeneralizedTime `18 0F "20240615120000Z"` and re-sign `signedAttrs`.
    let gt_needle = b"\x18\x0F20240615120000Z";
    assert!(frac_tst.windows(gt_needle.len()).any(|w| w == gt_needle));
    // Verify `strip_cose_unprotected_extras` directly on a fractional-second TSTInfo via helper:
    // rebuild TSTInfo with `18 13 "20240615120000.523Z"`.
    {
        use der::asn1::OctetString;
        use der::{Header, Length, Tag};
        let der_tlv = |tag: u8, body: &[u8]| -> Vec<u8> {
            let mut out = vec![tag];
            let len = body.len();
            if len < 128 {
                out.push(len as u8);
            } else if len < 256 {
                out.extend_from_slice(&[0x81, len as u8]);
            } else {
                out.extend_from_slice(&[0x82, (len >> 8) as u8, len as u8]);
            }
            out.extend_from_slice(body);
            out
        };
        let oid_signed_data = ObjectIdentifier::new_unwrap("1.2.840.113549.1.7.2");
        let oid_tst_info = ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.16.1.4");
        let oid_sha256 = ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.2.1");
        let oid_content_type = ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.3");
        let oid_message_digest = ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.4");
        let oid_tsa_policy = ObjectIdentifier::new_unwrap("1.3.6.1.4.1.55555.1.1");
        let sha256_alg_der = AlgorithmIdentifierOwned { oid: oid_sha256, parameters: None }.to_der().unwrap();
        let ecdsa_sha256_alg_der = AlgorithmIdentifierOwned { oid: OID_ECDSA_WITH_SHA256, parameters: None }.to_der().unwrap();

        let mut mi_body = sha256_alg_der.clone();
        mi_body.extend_from_slice(&OctetString::new(cs0_imprint).unwrap().to_der().unwrap());
        let mut tst_body = vec![0x02, 0x01, 0x01];
        tst_body.extend_from_slice(&oid_tsa_policy.to_der().unwrap());
        tst_body.extend_from_slice(&der_tlv(0x30, &mi_body));
        tst_body.extend_from_slice(&[0x02, 0x01, 0x2B]);
        tst_body.extend_from_slice(&der_tlv(0x18, b"20240615120000.523Z"));
        let tst_info_der = der_tlv(0x30, &tst_body);
        let tst_digest: [u8; 32] = Sha256::digest(&tst_info_der).into();

        let attr_ct = {
            let mut b = oid_content_type.to_der().unwrap();
            b.extend_from_slice(&der_tlv(0x31, &oid_tst_info.to_der().unwrap()));
            der_tlv(0x30, &b)
        };
        let attr_md = {
            let mut b = oid_message_digest.to_der().unwrap();
            b.extend_from_slice(&der_tlv(0x31, &OctetString::new(tst_digest).unwrap().to_der().unwrap()));
            der_tlv(0x30, &b)
        };
        let mut attrs = [attr_ct, attr_md];
        attrs.sort();
        let mut attrs_body = Vec::new();
        for a in &attrs {
            attrs_body.extend_from_slice(a);
        }
        let mut attrs_for_sig = Header::new(Tag::Set, Length::try_from(attrs_body.len()).unwrap()).unwrap().to_der().unwrap();
        attrs_for_sig.extend_from_slice(&attrs_body);
        let cms_sig: DerSignature = tsa_leaf.signing_key.sign(&attrs_for_sig);

        let leaf_parsed = Certificate::from_der(&tsa_leaf.cert_der).unwrap();
        let mut ias_body = leaf_parsed.tbs_certificate.issuer.to_der().unwrap();
        ias_body.extend_from_slice(&leaf_parsed.tbs_certificate.serial_number.to_der().unwrap());
        let mut si_body = vec![0x02, 0x01, 0x01];
        si_body.extend_from_slice(&der_tlv(0x30, &ias_body));
        si_body.extend_from_slice(&sha256_alg_der);
        si_body.extend_from_slice(&der_tlv(0xA0, &attrs_body));
        si_body.extend_from_slice(&ecdsa_sha256_alg_der);
        si_body.extend_from_slice(&OctetString::new(cms_sig.as_bytes()).unwrap().to_der().unwrap());

        let mut eci_body = oid_tst_info.to_der().unwrap();
        eci_body.extend_from_slice(&der_tlv(0xA0, &OctetString::new(tst_info_der).unwrap().to_der().unwrap()));
        let mut sd_body = vec![0x02, 0x01, 0x03];
        sd_body.extend_from_slice(&der_tlv(0x31, &sha256_alg_der));
        sd_body.extend_from_slice(&der_tlv(0x30, &eci_body));
        sd_body.extend_from_slice(&der_tlv(0xA0, &tsa_leaf.cert_der));
        sd_body.extend_from_slice(&der_tlv(0x31, &der_tlv(0x30, &si_body)));
        let mut ci_body = oid_signed_data.to_der().unwrap();
        ci_body.extend_from_slice(&der_tlv(0xA0, &der_tlv(0x30, &sd_body)));
        frac_tst = der_tlv(0x30, &ci_body);
    }

    let frac_cose = cbor_encode(&Value::Tag(
        18,
        Box::new(Value::Array(vec![
            Value::Bytes(prot_exp),
            Value::Map(vec![(
                Value::Text("sigTst2".into()),
                Value::Map(vec![(
                    Value::Text("tstTokens".into()),
                    Value::Array(vec![Value::Map(vec![(
                        Value::Text("val".into()),
                        Value::Bytes(frac_tst),
                    )])]),
                )]),
            )]),
            Value::Null,
            Value::Bytes(sig_exp.to_bytes().to_vec()),
        ])),
    ));
    let stripped_frac = verbatim_c2pa::strip_cose_unprotected_extras(&frac_cose)
        .expect("strip_cose_unprotected_extras must preserve fractional-second sigTst2");
    let frac_claim = PublicClaim::new(
        base_claim.claim_cbor,
        stripped_frac,
        base_claim.hard_binding_assertion,
    );
    let cv_frac = verify_public_claim_with_options(&frac_claim, &cam_anchors, &opts_with_tsa).unwrap();
    assert!(cv_frac.is_fully_trusted(), "fractional-second sigTst2 rejected: {cv_frac:?}");
}

// =========================================================================
// Resize-filter policy enforcement in `VerifyOptions` and `verify-provenance`
// =========================================================================

#[test]
fn verify_provenance_resize_filter_policy() {
    let base = synthetic_jpeg(32, 32, 773);
    let cert = make_p256_cert(
        211,
        "CN=Filter Policy Camera,O=Verbatim",
        "CN=Filter Policy Camera,O=Verbatim",
        None,
        DateTime::new(2020, 1, 1, 0, 0, 0).unwrap(),
        DateTime::new(2035, 1, 1, 0, 0, 0).unwrap(),
    );
    let (signed_jpg, excl) = embed_signed_manifest(&base, &cert, "iid:filter-policy", 60000);
    let claim = PublicClaim::from_jpeg(&signed_jpg).expect("extract claim");
    let claim_cbor = claim.to_cbor().expect("encode claim");
    let trust_pem = cert.cert_pem.as_bytes();

    let mode = ProofMode::parse("fast").unwrap();
    let edit_box = Edit::resize(2);
    let edit_hs = Edit::resize_with_filter(2, ResizeFilter::HalfScaleIdct);
    let edit_crop = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });

    let make_bundle = |edit: &Edit| -> (Vec<u8>, String, Vec<u8>) {
        let (stmt, public, proof) =
            prove_edit_mode(&signed_jpg, &[excl], edit.clone(), mode).expect("prove edit");
        let params = stmt.header.check().unwrap();
        let edited = stmt
            .edit
            .plan(&params)
            .unwrap()
            .write_jpeg(&params, &public.blocks)
            .unwrap();
        let stmt_json = StatementFile::new(mode, &stmt, &public.digest).to_json();
        (proof.to_bytes(), stmt_json, edited)
    };

    let (box_proof, box_stmt, box_jpg) = make_bundle(&edit_box);
    let (hs_proof, hs_stmt, hs_jpg) = make_bundle(&edit_hs);
    let (crop_proof, crop_stmt, crop_jpg) = make_bundle(&edit_crop);

    // 1. Library API: no filter policy accepts both and reports structured `edit` + `resize_filter`.
    let base_opts = VerifyOptions::strict().with_required_mode(mode);
    let out_box = verify_provenance_with_options(
        &box_proof,
        &box_stmt,
        &box_jpg,
        &claim_cbor,
        Some(trust_pem),
        base_opts.clone(),
    )
    .expect("box accepted without filter policy");
    assert!(out_box.is_trusted());
    assert_eq!(out_box.report().edit, edit_box);
    assert_eq!(out_box.report().resize_filter, Some(ResizeFilter::Box));

    let out_hs = verify_provenance_with_options(
        &hs_proof,
        &hs_stmt,
        &hs_jpg,
        &claim_cbor,
        Some(trust_pem),
        base_opts.clone(),
    )
    .expect("halfscale accepted without filter policy");
    assert!(out_hs.is_trusted());
    assert_eq!(out_hs.report().edit, edit_hs);
    assert_eq!(out_hs.report().resize_filter, Some(ResizeFilter::HalfScaleIdct));

    // 2. Matching filter policy accepts.
    assert!(
        verify_provenance_with_options(
            &box_proof,
            &box_stmt,
            &box_jpg,
            &claim_cbor,
            Some(trust_pem),
            base_opts.clone().with_required_filter(ResizeFilter::Box),
        )
        .expect("box accepted when box required")
        .is_trusted()
    );
    assert!(
        verify_provenance_with_options(
            &hs_proof,
            &hs_stmt,
            &hs_jpg,
            &claim_cbor,
            Some(trust_pem),
            base_opts.clone().with_required_filter(ResizeFilter::HalfScaleIdct),
        )
        .expect("halfscale accepted when halfscale required")
        .is_trusted()
    );

    // 3. Cross-filter policy rejects: halfscale rejected when box is required and vice versa.
    let err_hs_as_box = verify_provenance_with_options(
        &hs_proof,
        &hs_stmt,
        &hs_jpg,
        &claim_cbor,
        Some(trust_pem),
        base_opts.clone().with_required_filter(ResizeFilter::Box),
    )
    .expect_err("halfscale bundle must be rejected when box filter is required");
    assert!(
        matches!(
            err_hs_as_box,
            ProvenanceError::FilterMismatch {
                required: ResizeFilter::Box,
                statement_filter: Some(ResizeFilter::HalfScaleIdct),
                ..
            }
        ),
        "unexpected error for halfscale-as-box: {err_hs_as_box:?}"
    );

    let err_box_as_hs = verify_provenance_with_options(
        &box_proof,
        &box_stmt,
        &box_jpg,
        &claim_cbor,
        Some(trust_pem),
        base_opts.clone().with_required_filter(ResizeFilter::HalfScaleIdct),
    )
    .expect_err("box bundle must be rejected when halfscale filter is required");
    assert!(
        matches!(
            err_box_as_hs,
            ProvenanceError::FilterMismatch {
                required: ResizeFilter::HalfScaleIdct,
                statement_filter: Some(ResizeFilter::Box),
                ..
            }
        ),
        "unexpected error for box-as-halfscale: {err_box_as_hs:?}"
    );

    // 4. Non-resize edit is rejected when a resize filter is required, and reports `resize_filter = None`
    //    when no filter policy is set.
    let out_crop = verify_provenance_with_options(
        &crop_proof,
        &crop_stmt,
        &crop_jpg,
        &claim_cbor,
        Some(trust_pem),
        base_opts.clone(),
    )
    .expect("crop accepted without filter policy");
    assert_eq!(out_crop.report().edit, edit_crop);
    assert_eq!(out_crop.report().resize_filter, None);

    let err_crop = verify_provenance_with_options(
        &crop_proof,
        &crop_stmt,
        &crop_jpg,
        &claim_cbor,
        Some(trust_pem),
        base_opts.with_required_filter(ResizeFilter::Box),
    )
    .expect_err("non-resize edit must be rejected when resize filter is required");
    assert!(
        matches!(
            err_crop,
            ProvenanceError::FilterMismatch {
                required: ResizeFilter::Box,
                statement_filter: None,
                ..
            }
        ),
        "unexpected error for crop-with-filter: {err_crop:?}"
    );

    // 5. `verify-provenance` CLI `--filter <box|halfscale>` policy checks.
    let pid = std::process::id();
    let box_p = tmp(&format!("fp_{pid}_box.proof"));
    let box_s = tmp(&format!("fp_{pid}_box.json"));
    let box_e = tmp(&format!("fp_{pid}_box.jpg"));
    let hs_p = tmp(&format!("fp_{pid}_hs.proof"));
    let hs_s = tmp(&format!("fp_{pid}_hs.json"));
    let hs_e = tmp(&format!("fp_{pid}_hs.jpg"));
    let claim_p = tmp(&format!("fp_{pid}.c2pa-claim"));
    let trust_p = tmp(&format!("fp_{pid}_trust.pem"));

    std::fs::write(&box_p, &box_proof).unwrap();
    std::fs::write(&box_s, &box_stmt).unwrap();
    std::fs::write(&box_e, &box_jpg).unwrap();
    std::fs::write(&hs_p, &hs_proof).unwrap();
    std::fs::write(&hs_s, &hs_stmt).unwrap();
    std::fs::write(&hs_e, &hs_jpg).unwrap();
    std::fs::write(&claim_p, &claim_cbor).unwrap();
    std::fs::write(&trust_p, trust_pem).unwrap();

    let run_cli = |p: &Path, s: &Path, e: &Path, filter: &str| {
        Command::new(env!("CARGO_BIN_EXE_verify-provenance"))
            .args([
                p.to_str().unwrap(),
                s.to_str().unwrap(),
                e.to_str().unwrap(),
                claim_p.to_str().unwrap(),
                "--trust",
                trust_p.to_str().unwrap(),
                "--mode",
                "fast",
                "--filter",
                filter,
            ])
            .output()
            .expect("run verify-provenance")
    };

    let ok_box = run_cli(&box_p, &box_s, &box_e, "box");
    assert!(
        ok_box.status.success() && String::from_utf8_lossy(&ok_box.stdout).contains("resize filter: box"),
        "verify-provenance --filter box rejected box bundle: {}",
        String::from_utf8_lossy(&ok_box.stderr)
    );
    let ok_hs = run_cli(&hs_p, &hs_s, &hs_e, "halfscale");
    assert!(
        ok_hs.status.success() && String::from_utf8_lossy(&ok_hs.stdout).contains("resize filter: halfscale"),
        "verify-provenance --filter halfscale rejected halfscale bundle: {}",
        String::from_utf8_lossy(&ok_hs.stderr)
    );

    let bad_hs_as_box = run_cli(&hs_p, &hs_s, &hs_e, "box");
    assert!(
        !bad_hs_as_box.status.success()
            && String::from_utf8_lossy(&bad_hs_as_box.stderr).contains("resize filter mismatch"),
        "verify-provenance --filter box accepted halfscale bundle"
    );
    let bad_box_as_hs = run_cli(&box_p, &box_s, &box_e, "halfscale");
    assert!(
        !bad_box_as_hs.status.success()
            && String::from_utf8_lossy(&bad_box_as_hs.stderr).contains("resize filter mismatch"),
        "verify-provenance --filter halfscale accepted box bundle"
    );
    let bad_flag = run_cli(&box_p, &box_s, &box_e, "bicubic");
    assert!(!bad_flag.status.success(), "unknown --filter value must fail");
}
