//! Generate synthetic baseline sequential JPEGs matching the camera profile used in tests
//! (8-bit SOF0, single scan, no restart markers, ITU-T T.81 Annex K Huffman tables, 4:2:0 and
//! 4:2:2) with an embedded C2PA v2 `c2pa.hash.data` manifest signed by a throw-away ES256 key
//! generated on the spot.
//!
//! Usage:
//!   gen-synthetic [--out-dir DIR] [--sizes WxH,...] [--samplings 420,422] [--quality Q] [--seed N]

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use ciborium::Value;
use der::asn1::{BitString, ObjectIdentifier, UtcTime};
use der::pem::LineEnding;
use der::{DateTime, Decode, Encode, EncodePem};
use jpeg_ref::RgbImage;
use jpeg_ref::encode::encode_rgb_blocks;
use jpeg_ref::entropy::{EncodeTables, encode_tokens, restuff_ecs};
use jpeg_ref::parse::{
    ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
    ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
    ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS, Sampling, parse_jpeg,
};
use p256::ecdsa::signature::Signer as _;
use p256::ecdsa::{DerSignature, Signature as P256Sig, SigningKey};
use sha2::{Digest, Sha256};
use spki::{AlgorithmIdentifierOwned, EncodePublicKey, SubjectPublicKeyInfoOwned};
use verbatim_c2pa::cose::encode_sig_structure;
use verbatim_c2pa::jumbf::{
    UUID_ASSERTION_STORE, UUID_CBOR, UUID_CLAIM, UUID_MANIFEST_STORE, UUID_SIGNATURE,
    UUID_STANDARD_MANIFEST,
};
use verbatim_c2pa::{
    OID_KP_DOCUMENT_SIGNING, PublicClaim, compute_asset_hash, load_trust_anchors_pem,
    verify_public_claim,
};
use verbatim_jpeg::PublicHeader;
use x509_cert::Certificate;
use x509_cert::certificate::{TbsCertificate, Version};
use x509_cert::ext::AsExtension as _;
use x509_cert::ext::pkix::{BasicConstraints, ExtendedKeyUsage, KeyUsage, KeyUsages};
use x509_cert::name::Name;
use x509_cert::serial_number::SerialNumber;
use x509_cert::time::{Time, Validity};

const OID_ECDSA_WITH_SHA256: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.10045.4.3.2");

/// ITU-T T.81 Table K.1 luminance quantization table in zig-zag order.
const ANNEX_K_LUMINANCE_ZZ: [u16; 64] = [
    16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16, 19, 24, 40, 26, 24, 22, 22, 24, 49, 35,
    37, 29, 40, 58, 51, 61, 60, 57, 51, 56, 55, 64, 72, 92, 78, 64, 68, 87, 69, 55, 56, 80, 109,
    81, 87, 95, 98, 103, 104, 103, 62, 77, 113, 121, 112, 100, 120, 92, 101, 103, 99,
];

/// ITU-T T.81 Table K.2 chrominance quantization table in zig-zag order.
const ANNEX_K_CHROMINANCE_ZZ: [u16; 64] = [
    17, 18, 18, 24, 21, 24, 47, 26, 26, 47, 99, 66, 56, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

const USAGE: &str = "usage: gen-synthetic [--out-dir DIR] [--sizes WxH,...] [--samplings 420,422] [--quality Q] [--seed N]";

fn fail(msg: String) -> ! {
    eprintln!("gen-synthetic: {msg}");
    std::process::exit(1);
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn scale_qtable(base: &[u16; 64], quality: u8) -> [u16; 64] {
    let q = (quality as u32).clamp(1, 100);
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    std::array::from_fn(|i| (((base[i] as u32 * scale + 50) / 100).clamp(1, 255)) as u16)
}

fn cbor_encode(v: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    ciborium::into_writer(v, &mut out).expect("CBOR encode");
    out
}

struct TestCert {
    signing_key: SigningKey,
    x5chain_der: Vec<Vec<u8>>,
    ca_pem: String,
}

fn generate_es256_key(seed: Option<u64>, role_salt: u64) -> SigningKey {
    if let Some(s) = seed {
        let mut ctr = 0u64;
        loop {
            let mut hasher = Sha256::new();
            hasher.update(b"verbatim-artifact-synthetic-es256-key");
            hasher.update(s.to_le_bytes());
            hasher.update(role_salt.to_le_bytes());
            hasher.update(ctr.to_le_bytes());
            let scalar: [u8; 32] = hasher.finalize().into();
            if let Ok(key) = SigningKey::from_slice(&scalar) {
                return key;
            }
            ctr += 1;
        }
    }
    let mut urandom = File::open("/dev/urandom")
        .unwrap_or_else(|e| fail(format!("open /dev/urandom for throw-away ES256 key: {e}")));
    let mut scalar = [0u8; 32];
    loop {
        urandom
            .read_exact(&mut scalar)
            .unwrap_or_else(|e| fail(format!("read /dev/urandom: {e}")));
        if let Ok(key) = SigningKey::from_slice(&scalar) {
            return key;
        }
    }
}

fn make_synthetic_p256_pki(seed: Option<u64>) -> TestCert {
    let ca_key = generate_es256_key(seed, 0);
    let leaf_key = generate_es256_key(seed, 1);

    let sig_alg = AlgorithmIdentifierOwned {
        oid: OID_ECDSA_WITH_SHA256,
        parameters: None,
    };
    let ca_dn = Name::from_str("CN=Synthetic Camera Test Root CA,O=Artifact Evaluation")
        .expect("CA DN");
    let leaf_dn = Name::from_str("CN=Synthetic Camera Test Leaf,O=Artifact Evaluation")
        .expect("leaf DN");
    let not_before = DateTime::new(2025, 1, 1, 0, 0, 0).expect("not_before");
    let not_after = DateTime::new(2035, 1, 1, 0, 0, 0).expect("not_after");
    let validity = Validity {
        not_before: Time::UtcTime(UtcTime::from_date_time(not_before).expect("not_before")),
        not_after: Time::UtcTime(UtcTime::from_date_time(not_after).expect("not_after")),
    };

    // 1. Root CA certificate (`cA = TRUE`, `pathLenConstraint = 0`, `KeyUsage = keyCertSign | cRLSign`).
    let ca_spki_doc = ca_key.verifying_key().to_public_key_der().expect("CA SPKI");
    let ca_spki = SubjectPublicKeyInfoOwned::from_der(ca_spki_doc.as_bytes()).expect("CA SPKI");
    let ca_exts = vec![
        BasicConstraints {
            ca: true,
            path_len_constraint: Some(0),
        }
        .to_extension(&ca_dn, &[])
        .expect("CA BasicConstraints"),
        KeyUsage(KeyUsages::KeyCertSign | KeyUsages::CRLSign)
            .to_extension(&ca_dn, &[])
            .expect("CA KeyUsage"),
    ];
    let ca_tbs = TbsCertificate {
        version: Version::V3,
        serial_number: SerialNumber::from(1000u32),
        signature: sig_alg.clone(),
        issuer: ca_dn.clone(),
        validity,
        subject: ca_dn.clone(),
        subject_public_key_info: ca_spki,
        issuer_unique_id: None,
        subject_unique_id: None,
        extensions: Some(ca_exts),
    };
    let ca_sig: DerSignature = ca_key.sign(&ca_tbs.to_der().expect("CA TBS DER"));
    let ca_cert = Certificate {
        tbs_certificate: ca_tbs,
        signature_algorithm: sig_alg.clone(),
        signature: BitString::from_bytes(ca_sig.as_bytes()).expect("CA sig"),
    };
    let ca_der = ca_cert.to_der().expect("CA cert DER");
    let ca_pem = ca_cert.to_pem(LineEnding::LF).expect("CA cert PEM");

    // 2. Claim-signing leaf certificate (`cA = FALSE`, `KeyUsage = digitalSignature`,
    //    `ExtendedKeyUsage = [id-kp-documentSigning]`).
    let leaf_spki_doc = leaf_key
        .verifying_key()
        .to_public_key_der()
        .expect("leaf SPKI");
    let leaf_spki =
        SubjectPublicKeyInfoOwned::from_der(leaf_spki_doc.as_bytes()).expect("leaf SPKI");
    let leaf_exts = vec![
        BasicConstraints {
            ca: false,
            path_len_constraint: None,
        }
        .to_extension(&leaf_dn, &[])
        .expect("leaf BasicConstraints"),
        KeyUsage(KeyUsages::DigitalSignature.into())
            .to_extension(&leaf_dn, &[])
            .expect("leaf KeyUsage"),
        ExtendedKeyUsage(vec![OID_KP_DOCUMENT_SIGNING])
            .to_extension(&leaf_dn, &[])
            .expect("leaf EKU"),
    ];
    let leaf_tbs = TbsCertificate {
        version: Version::V3,
        serial_number: SerialNumber::from(1001u32),
        signature: sig_alg.clone(),
        issuer: ca_dn,
        validity,
        subject: leaf_dn,
        subject_public_key_info: leaf_spki,
        issuer_unique_id: None,
        subject_unique_id: None,
        extensions: Some(leaf_exts),
    };
    let leaf_sig: DerSignature = ca_key.sign(&leaf_tbs.to_der().expect("leaf TBS DER"));
    let leaf_cert = Certificate {
        tbs_certificate: leaf_tbs,
        signature_algorithm: sig_alg,
        signature: BitString::from_bytes(leaf_sig.as_bytes()).expect("leaf sig"),
    };
    let leaf_der = leaf_cert.to_der().expect("leaf cert DER");

    TestCert {
        signing_key: leaf_key,
        x5chain_der: vec![leaf_der, ca_der],
        ca_pem,
    }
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
    body.push(0x03);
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
) -> Vec<u8> {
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
    let hd_digest: [u8; 32] = Sha256::digest(&hd_jumb_body).into();
    let hd_superbox = make_box(*b"jumb", &hd_jumb_body);

    let claim_cbor = cbor_encode(&Value::Map(vec![
        (Value::Text("instanceID".into()), Value::Text(instance_id.into())),
        (
            Value::Text("claim_generator_info".into()),
            Value::Map(vec![
                (Value::Text("name".into()), Value::Text("verbatim-c2pa-synthetic".into())),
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

    let x5_vals: Vec<Value> = x5chain_der.iter().map(|c| Value::Bytes(c.clone())).collect();
    let protected_bytes = cbor_encode(&Value::Map(vec![
        (Value::Integer(1.into()), Value::Integer((-7i128).try_into().unwrap())),
        (Value::Integer(33.into()), Value::Array(x5_vals)),
    ]));
    let sig_structure = encode_sig_structure(&protected_bytes, &claim_cbor).expect("Sig_structure");
    let sig: P256Sig = signer.sign(&sig_structure);
    let sig_bytes = sig.to_bytes().to_vec();

    let cose_sign1 = cbor_encode(&Value::Tag(
        18,
        Box::new(Value::Array(vec![
            Value::Bytes(protected_bytes),
            Value::Map(Vec::new()),
            Value::Null,
            Value::Bytes(sig_bytes),
        ])),
    ));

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
/// `c2pa.hash.data` excluding exactly `[2, 2 + app11.len())`.
fn embed_signed_manifest(
    base_jpeg: &[u8],
    cert: &TestCert,
    instance_id: &str,
) -> (Vec<u8>, (usize, usize), [u8; 32]) {
    assert_eq!(&base_jpeg[0..2], &[0xFF, 0xD8]);
    let rest = &base_jpeg[2..];
    let mut hasher = Sha256::new();
    hasher.update(&base_jpeg[0..2]);
    hasher.update(rest);
    let asset_hash: [u8; 32] = hasher.finalize().into();

    let dummy_manifest = build_c2pa_v2_manifest_box(
        "urn:c2pa:synthetic-manifest-1",
        instance_id,
        &cert.signing_key,
        &cert.x5chain_der,
        &[(2, 1000)],
        &asset_hash,
    );
    let dummy_store = make_jumb(UUID_MANIFEST_STORE, "c2pa", &[dummy_manifest]);
    let dummy_app11 = wrap_app11(&dummy_store, 1, 60000);
    let app11_len = dummy_app11.len();

    let manifest = build_c2pa_v2_manifest_box(
        "urn:c2pa:synthetic-manifest-1",
        instance_id,
        &cert.signing_key,
        &cert.x5chain_der,
        &[(2, app11_len)],
        &asset_hash,
    );
    let store = make_jumb(UUID_MANIFEST_STORE, "c2pa", &[manifest]);
    let app11 = wrap_app11(&store, 1, 60000);
    assert_eq!(app11.len(), app11_len, "APP11 length stabilized in one pass");

    let mut out = Vec::with_capacity(base_jpeg.len() + app11.len());
    out.extend_from_slice(&base_jpeg[0..2]);
    out.extend_from_slice(&app11);
    out.extend_from_slice(rest);
    (out, (2, app11_len), asset_hash)
}

/// Synthesize a natural-like RGB test image with smooth gradients, structured regions, and
/// localized fine texture so compression matches camera photos (~0.8-1.5 bits/pixel) while
/// still triggering `0xFF 0x00` byte stuffing and diverse Huffman tokens even at 512x512.
fn make_rgb_image(w: u32, h: u32) -> RgbImage {
    let mut sin_tab = [0i32; 256];
    for (i, slot) in sin_tab.iter_mut().enumerate() {
        let angle = (i as f64) * std::f64::consts::TAU / 256.0;
        *slot = (angle.sin() * 120.0).round() as i32;
    }

    let wu = w as usize;
    let hu = h as usize;
    let w_den = (wu.saturating_sub(1)).max(1);
    let h_den = (hu.saturating_sub(1)).max(1);
    let mut data = vec![0u8; wu * hu * 3];

    for y in 0..hu {
        let v = ((y * 255) / h_den) as i32;
        let ty = y >> 6;
        let fine_y = y >> 5;
        let row_off = y * wu * 3;
        for x in 0..wu {
            let u = ((x * 255) / w_den) as i32;
            let tx = x >> 6;
            let fine_x = x >> 5;

            let w1 = sin_tab[((x >> 2) + (y >> 3)) & 255] / 4;
            let w2 = sin_tab[((y >> 2) + ((x >> 4) * 3)) & 255] / 4;
            let w3 = sin_tab[((x + y) >> 3) & 255] / 5;

            let tile_hash = ((tx.wrapping_mul(31) ^ ty.wrapping_mul(17)) & 31) as i32 - 16;

            // Add high-contrast detail in 1/16 of 32x32 tiles so stuffed 0xFF 0x00 bytes and
            // long AC runs occur at every image size without inflating 12.5 MP ECS size.
            let detail = if ((fine_x ^ fine_y) & 15) == 0 {
                let hval = ((x.wrapping_mul(13) ^ y.wrapping_mul(29) ^ (x >> 1)) & 63) as i32 - 32;
                hval * 2
            } else {
                0
            };

            let r = (40 + (u * 3) / 4 + w1 + tile_hash + detail).clamp(0, 255) as u8;
            let g = (50 + (v * 3) / 4 + w2 - tile_hash / 2 + detail / 2).clamp(0, 255) as u8;
            let b = (195 - ((u + v) / 3) + w3 + tile_hash - detail / 2).clamp(0, 255) as u8;

            let idx = row_off + x * 3;
            data[idx] = r;
            data[idx + 1] = g;
            data[idx + 2] = b;
        }
    }

    RgbImage {
        width: w,
        height: h,
        data,
    }
}

fn push_dqt(out: &mut Vec<u8>, id: u8, table_zz: &[u16; 64]) {
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, id]);
    for &v in table_zz {
        out.push(v as u8);
    }
}

fn push_dht(out: &mut Vec<u8>, class: u8, id: u8, bits: &[u8; 16], vals: &[u8]) {
    let len = (2 + 1 + 16 + vals.len()) as u16;
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&len.to_be_bytes());
    out.push((class << 4) | id);
    out.extend_from_slice(bits);
    out.extend_from_slice(vals);
}

/// Encode `img` into a baseline sequential JPEG (SOF0, 8-bit, single scan, no DRI, Annex K DHT,
/// covered EXIF APP1 stub, 64 trailing bytes after EOI).
fn encode_baseline_jpeg(img: &RgbImage, sampling: Sampling, quality: u8) -> Vec<u8> {
    let y_dqt = scale_qtable(&ANNEX_K_LUMINANCE_ZZ, quality);
    let c_dqt = scale_qtable(&ANNEX_K_CHROMINANCE_ZZ, quality);
    let blocks = encode_rgb_blocks(img, sampling, &y_dqt, &c_dqt);

    let (hs, vs): (u8, u8) = match sampling {
        Sampling::Yuv420 => (2, 2),
        Sampling::Yuv422 => (2, 1),
        other => fail(format!("unsupported synthetic sampling {other}")),
    };

    let mut header = Vec::with_capacity(1024);
    // SOI
    header.extend_from_slice(&[0xFF, 0xD8]);

    // Covered APP1 EXIF metadata stub (256-byte payload)
    let mut exif_payload = b"Exif\x00\x00".to_vec();
    for i in 0..250usize {
        exif_payload.push(((i * 37 + 13) % 251) as u8);
    }
    let app1_len = (2 + exif_payload.len()) as u16;
    header.extend_from_slice(&[0xFF, 0xE1]);
    header.extend_from_slice(&app1_len.to_be_bytes());
    header.extend_from_slice(&exif_payload);

    // DQT 0 (luma) and DQT 1 (chroma)
    push_dqt(&mut header, 0, &y_dqt);
    push_dqt(&mut header, 1, &c_dqt);

    // SOF0: 8-bit baseline, 3 components (Y, Cb, Cr)
    let h = u16::try_from(img.height).unwrap_or_else(|_| fail("height > u16::MAX".into()));
    let w = u16::try_from(img.width).unwrap_or_else(|_| fail("width > u16::MAX".into()));
    header.extend_from_slice(&[0xFF, 0xC0, 0x00, 17, 8]);
    header.extend_from_slice(&h.to_be_bytes());
    header.extend_from_slice(&w.to_be_bytes());
    header.extend_from_slice(&[
        3,
        1,
        (hs << 4) | vs,
        0,
        2,
        0x11,
        1,
        3,
        0x11,
        1,
    ]);

    // Standard ITU-T T.81 Annex K Huffman tables (K.3, K.4, K.5, K.6)
    push_dht(&mut header, 0, 0, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS);
    push_dht(&mut header, 0, 1, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS);
    push_dht(&mut header, 1, 0, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS);
    push_dht(&mut header, 1, 1, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS);

    // Single-scan SOS
    header.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0,
    ]);

    let mut skeleton = header.clone();
    skeleton.extend_from_slice(&[0xFF, 0xD9]);
    let parsed = parse_jpeg(&skeleton).expect("parse synthetic header skeleton");
    let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&parsed))
        .expect("encode synthetic blocks");
    let stuffed = restuff_ecs(&enc.bytes, &[]);

    let mut jpeg = Vec::with_capacity(header.len() + stuffed.len() + 2 + 64);
    jpeg.extend_from_slice(&header);
    jpeg.extend_from_slice(&stuffed);
    jpeg.extend_from_slice(&[0xFF, 0xD9]);
    // 64 deterministic trailing bytes after EOI (covered by C2PA data hash)
    for i in 0..64usize {
        jpeg.push(((i * 53 + 7) & 0xFF) as u8);
    }
    jpeg
}

fn parse_size(s: &str) -> (u32, u32) {
    let parts: Vec<&str> = s.split('x').collect();
    if parts.len() == 1 {
        let v: u32 = parts[0]
            .parse()
            .unwrap_or_else(|_| fail(format!("invalid size {s}")));
        return (v, v);
    }
    if parts.len() != 2 {
        fail(format!("invalid size {s} (expected WxH)"));
    }
    let w: u32 = parts[0]
        .parse()
        .unwrap_or_else(|_| fail(format!("invalid width in {s}")));
    let h: u32 = parts[1]
        .parse()
        .unwrap_or_else(|_| fail(format!("invalid height in {s}")));
    if w == 0 || h == 0 || !w.is_multiple_of(2) || !h.is_multiple_of(2) {
        fail(format!("size {s} must have positive even dimensions"));
    }
    (w, h)
}

fn parse_sampling(s: &str) -> (&'static str, Sampling) {
    match s {
        "420" | "4:2:0" => ("420", Sampling::Yuv420),
        "422" | "4:2:2" => ("422", Sampling::Yuv422),
        other => fail(format!("unsupported sampling {other} (expected 420 or 422)")),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out_dir = PathBuf::from("corpus/synthetic");
    let mut sizes_arg = String::from("512x512,1024x1024,3072x4080");
    let mut samplings_arg = String::from("420,422");
    let mut quality: u8 = 75;
    let mut seed: Option<u64> = None;

    let mut i = 0;
    let value = |i: &mut usize, name: &str| -> String {
        *i += 1;
        args.get(*i)
            .cloned()
            .unwrap_or_else(|| fail(format!("{name} needs a value\n{USAGE}")))
    };
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" => out_dir = PathBuf::from(value(&mut i, "--out-dir")),
            "--sizes" => sizes_arg = value(&mut i, "--sizes"),
            "--samplings" => samplings_arg = value(&mut i, "--samplings"),
            "--quality" => {
                let v = value(&mut i, "--quality");
                quality = v
                    .parse()
                    .unwrap_or_else(|_| fail(format!("invalid --quality {v}")));
            }
            "--seed" => {
                let v = value(&mut i, "--seed");
                seed = Some(
                    v.parse()
                        .unwrap_or_else(|_| fail(format!("invalid --seed {v}"))),
                );
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                return;
            }
            other => fail(format!("unknown argument {other}\n{USAGE}")),
        }
        i += 1;
    }

    let sizes: Vec<(u32, u32)> = sizes_arg
        .split(',')
        .filter(|s| !s.is_empty())
        .map(parse_size)
        .collect();
    let samplings: Vec<(&'static str, Sampling)> = samplings_arg
        .split(',')
        .filter(|s| !s.is_empty())
        .map(parse_sampling)
        .collect();

    fs::create_dir_all(&out_dir)
        .unwrap_or_else(|e| fail(format!("create {}: {e}", out_dir.display())));

    // Generate a throw-away ES256 CA + leaf PKI on the spot.
    let cert = make_synthetic_p256_pki(seed);
    let ca_path = out_dir.join("test-ca.pem");
    fs::write(&ca_path, &cert.ca_pem)
        .unwrap_or_else(|e| fail(format!("write {}: {e}", ca_path.display())));
    let anchors = load_trust_anchors_pem(cert.ca_pem.as_bytes()).expect("load test CA PEM");

    let mut manifest_lines = vec![
        "filename\twidth\theight\tsampling\tfile_bytes\tecs_bytes\tstuffed_zeros\texclusions\tasset_hash"
            .to_string(),
    ];

    println!("test CA: {}", ca_path.display());
    println!(
        "{:<26} {:>10} {:>6} {:>10} {:>10} {:>8} {:>12} asset_hash",
        "file", "dims", "samp", "file_B", "ecs_B", "stuffed", "exclusions"
    );

    for &(w, h) in &sizes {
        let img = make_rgb_image(w, h);
        for &(tag, sampling) in &samplings {
            let base = encode_baseline_jpeg(&img, sampling, quality);
            let fname = format!("synth-{w}x{h}-{tag}.jpg");
            let iid = format!("iid:synthetic-{w}x{h}-{tag}");
            let (signed, excl, expected_hash) = embed_signed_manifest(&base, &cert, &iid);

            // Self-check C2PA manifest and JPEG header layout before writing.
            let claim = PublicClaim::from_jpeg(&signed)
                .unwrap_or_else(|e| fail(format!("{fname}: extract_claim failed: {e}")));
            let cv = verify_public_claim(&claim, &anchors)
                .unwrap_or_else(|e| fail(format!("{fname}: verify_public_claim failed: {e}")));
            assert!(cv.is_fully_trusted(), "{fname}: synthetic claim must be trusted");
            assert_eq!(cv.binding.exclusions, vec![excl]);
            assert_eq!(cv.binding.hash, expected_hash);
            assert_eq!(
                compute_asset_hash(&signed, &cv.binding.alg, &cv.binding.exclusions).unwrap(),
                expected_hash
            );

            let hdr = PublicHeader::from_file(&signed, &cv.binding.exclusions)
                .unwrap_or_else(|e| fail(format!("{fname}: PublicHeader::from_file failed: {e}")));
            hdr.check()
                .unwrap_or_else(|e| fail(format!("{fname}: PublicHeader::check failed: {e}")));

            let parsed = parse_jpeg(&signed).expect("parse signed synthetic JPEG");
            if sampling == Sampling::Yuv420 {
                jpeg_ref::resize::check_resize_rules(&parsed, 2)
                    .unwrap_or_else(|e| fail(format!("{fname}: check_resize_rules failed: {e}")));
            }
            let ecs_bytes = parsed.ecs_range.len();
            let stuffed_zeros = signed[parsed.ecs_range.clone()]
                .windows(2)
                .filter(|w| w == &[0xFF, 0x00])
                .count();

            let out_path: PathBuf = Path::new(&out_dir).join(&fname);
            fs::write(&out_path, &signed)
                .unwrap_or_else(|e| fail(format!("write {}: {e}", out_path.display())));

            let excl_str = format!("{}:{}", excl.0, excl.1);
            let hash_hex = hex(&expected_hash);
            println!(
                "{:<26} {:>10} {:>6} {:>10} {:>10} {:>8} {:>12} {}",
                fname,
                format!("{w}x{h}"),
                sampling,
                signed.len(),
                ecs_bytes,
                stuffed_zeros,
                excl_str,
                hash_hex
            );
            manifest_lines.push(format!(
                "{fname}\t{w}\t{h}\t{sampling}\t{}\t{ecs_bytes}\t{stuffed_zeros}\t{excl_str}\t{hash_hex}",
                signed.len()
            ));
        }
    }

    let manifest_path = out_dir.join("manifest.tsv");
    fs::write(&manifest_path, manifest_lines.join("\n") + "\n")
        .unwrap_or_else(|e| fail(format!("write {}: {e}", manifest_path.display())));
}
