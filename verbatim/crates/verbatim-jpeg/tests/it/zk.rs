//! Zero-knowledge mode of the edit proof (`ProofMode::ZeroKnowledge`, `prove-edit --zk`,
//! `verify-edit`).
//!
//! - `clear_proof_bytes_pinned`: the clear mode is unchanged (pinned proof hashes).
//! - `honest_zk_edits_through_bundle_and_cli`: crop, grayscale and redaction on 4:2:0 and
//!   4:2:2 images, proved with `prove-edit --zk --proof-out`, verified by `verify-edit` from
//!   the bundle, the statement JSON and the published JPEG; tampered bundles, statements and
//!   published files are rejected.
//! - `zk_negatives`: every negative case of `tests/it/crop.rs` and `tests/it/edits.rs` in
//!   zero-knowledge mode.
//! - `application_leakage_and_coupling`: two source files with one public statement (they
//!   differ in hidden coefficients outside the published region, and in one pair also in the
//!   number of tokens) give the same circuit, row counts and public segment except the digest;
//!   with coupled randomness and fixed verifier coins their bundles agree in every field the
//!   layer's audit classifies as public or masked.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

use flock_core::challenger::RandomChallenger;
use flock_core::zk::ZkRandomness;
use flock_field::F128;
use flock_prover::proof_io::ZkCircuitProofBundle;
use flock_prover::prover::ZkAttemptOptions;
use flock_prover::zk::ZkProveOptions;
use flock_prover::zk::testing::{Category, audited, couple, differences};
use flock_transcript::challenger::FsChallenger;
use jpeg_ref::entropy::{EncodeTables, decode_ecs, encode_tokens, restuff_ecs};
use jpeg_ref::parse::{Sampling, parse_jpeg};
use sha2::{Digest, Sha256};
use verbatim_jpeg::circuit::{FIAT_SHAMIR_DOMAIN, Kind, SlotRows};
use verbatim_jpeg::{
    CropRect, Edit, EditProof, EditPublic, EditStatement, JpegCircuit, ProofMode, PublicHeader, StatementFile,
    Witness, prove_edit, prove_edit_zk,
};
use crate::common::{tmp, fresh_tmp, python, run, reference_digest, stuffed_zeros, reencode_with_blocks};

const ZK: ProofMode = ProofMode::ZeroKnowledge;

/// A baseline JPEG from Pillow (the generator of `tests/it/crop.rs`).
fn pillow_jpeg(w: u32, h: u32, quality: u32, subsampling: u32, exif: usize, trailing: usize) -> Vec<u8> {
    let out = fresh_tmp(&format!("zk_{w}x{h}_q{quality}_s{subsampling}_e{exif}_t{trailing}.jpg"));
    let script = r#"
import sys, random
from PIL import Image
w, h, q, ss, exif, trailing, out = [int(a) for a in sys.argv[1:7]] + [sys.argv[7]]
random.seed(7)
img = Image.new('RGB', (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        if (x // 24 + y // 24) % 3 == 0:
            px[x, y] = (90, 140, 200)
            continue
        base = ((x * 7 + y * 3) % 256, (x * x + y) % 256, (y * 5 + x) % 256)
        n = random.randint(-60, 60) if random.random() < 0.25 else 0
        if x % 13 == 0:
            n += 70
        px[x, y] = tuple(max(0, min(255, c + n)) for c in base)
kw = {}
if exif:
    kw['exif'] = b'Exif\x00\x00' + bytes(i % 251 for i in range(exif - 6))
img.save(out, 'JPEG', quality=q, subsampling=ss, optimize=False, **kw)
if trailing:
    open(out, 'ab').write(bytes((i * 37 + 11) % 256 for i in range(trailing)))
"#;
    let mut args: Vec<String> = [w, h, quality, subsampling, exif as u32, trailing as u32].map(|v| v.to_string()).to_vec();
    args.push(out.to_string_lossy().into_owned());
    python(script, &args);
    std::fs::read(&out).expect("read generated JPEG")
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Build a deterministic baseline JPEG with `jpeg-ref` (Annex K Huffman tables, an optional
/// `exif`-byte APP1 segment, `trailing` bytes after EOI, and at least one `0xFF00` stuffed
/// byte in the entropy-coded segment).
fn ref_jpeg_with_stuffing(w: u16, h: u16, sampling: Sampling, exif: usize, trailing: usize) -> Vec<u8> {
    use jpeg_ref::RgbImage;
    use jpeg_ref::encode::encode_rgb_blocks;
    use jpeg_ref::parse::{
        ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
        ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
        ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS,
    };

    let y_hv = match sampling {
        Sampling::Yuv420 => 0x22u8,
        Sampling::Yuv422 => 0x21u8,
        _ => panic!("unsupported sampling: {sampling:?}"),
    };

    let mut hdr = vec![0xFF, 0xD8];
    if exif > 0 {
        assert!(exif >= 6);
        hdr.extend([0xFF, 0xE1]);
        hdr.extend(((2 + exif) as u16).to_be_bytes());
        hdr.extend_from_slice(b"Exif\x00\x00");
        hdr.extend((0..exif - 6).map(|i| (i % 251) as u8));
    }
    for (id, val) in [(0u8, 8u8), (1u8, 10u8)] {
        hdr.extend([0xFF, 0xDB, 0x00, 67, id]);
        hdr.extend([val; 64]);
    }
    hdr.extend([0xFF, 0xC0, 0x00, 17, 8]);
    hdr.extend(h.to_be_bytes());
    hdr.extend(w.to_be_bytes());
    hdr.extend([3, 1, y_hv, 0, 2, 0x11, 1, 3, 0x11, 1]);
    for (tc_th, bits, vals) in [
        (0x00u8, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
        (0x01u8, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS[..]),
        (0x10u8, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
        (0x11u8, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS[..]),
    ] {
        let len = (2 + 1 + 16 + vals.len()) as u16;
        hdr.extend([0xFF, 0xC4]);
        hdr.extend(len.to_be_bytes());
        hdr.push(tc_th);
        hdr.extend_from_slice(bits);
        hdr.extend_from_slice(vals);
    }
    hdr.extend([0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]);

    let mut skel = hdr.clone();
    skel.extend([0xFF, 0xD9]);
    let parsed = parse_jpeg(&skel).expect("parse JPEG header skeleton");
    let tables = EncodeTables::from_parsed(&parsed);
    let y_dqt = [8u16; 64];
    let c_dqt = [10u16; 64];

    for seed in 0..32u64 {
        let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ seed.wrapping_add(1);
        let mut data = Vec::with_capacity(w as usize * h as usize * 3);
        for y in 0..h as usize {
            for x in 0..w as usize {
                if (x / 24 + y / 24) % 3 == 0 {
                    data.extend_from_slice(&[90, 140, 200]);
                    continue;
                }
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let noise = if state & 3 == 0 { ((state >> 8) % 121) as i32 - 60 } else { 0 };
                let stripe = if x % 13 == 0 { 70 } else { 0 };
                let base = [
                    ((x * 7 + y * 3) % 256) as i32,
                    ((x * x + y) % 256) as i32,
                    ((y * 5 + x) % 256) as i32,
                ];
                for c in base {
                    data.push((c + noise + stripe).clamp(0, 255) as u8);
                }
            }
        }
        let img = RgbImage { width: w as u32, height: h as u32, data };
        let blocks = encode_rgb_blocks(&img, sampling, &y_dqt, &c_dqt);
        let enc = encode_tokens(&blocks, &tables).expect("encode tokens");
        let ecs = restuff_ecs(&enc.bytes, &[]);
        if ecs.windows(2).any(|win| win == [0xFF, 0x00]) {
            let mut file = hdr;
            file.extend(ecs);
            file.extend([0xFF, 0xD9]);
            file.extend((0..trailing).map(|i| ((i * 37 + 11) % 256) as u8));
            return file;
        }
    }
    panic!("failed to produce a {sampling:?} JPEG with stuffed ECS bytes across 32 seeds");
}

/// The clear mode is unchanged: the clear proof of a fixed input has the bytes it had before
/// the zero-knowledge mode was added.
#[test]
fn clear_proof_bytes_pinned() {
    let _slot = crate::common::test_slot();
    let f420 = ref_jpeg_with_stuffing(64, 48, Sampling::Yuv420, 600, 37);
    let f422 = ref_jpeg_with_stuffing(70, 43, Sampling::Yuv422, 300, 19);
    let mut hashes = Vec::new();
    for (file, edit) in [
        (&f420, Edit::crop(CropRect { x: 16, y: 16, w: 32, h: 16 })),
        (&f422, Edit::compose(None, true, vec![CropRect { x: 16, y: 8, w: 16, h: 8 }])),
    ] {
        let (stmt, public, proof) = prove_edit(file, &[], edit).expect("prove");
        stmt.verify(&public, &proof).expect("verify");
        let bytes = bincode::serialize(&(&proof.commitment, &proof.proof)).unwrap();
        let h = hex(&Sha256::digest(&bytes));
        eprintln!("clear proof: {} bytes, sha256 {h}", bytes.len());
        hashes.push(h);
        flock_core::scratch::clear();
    }
    // Pinned against the parallel BLAKE3 tree registry/circuit digest,
    // `FsChallenger` under `FS_BLAKE3_TRANSCRIPT_CONTEXT` / `FS_BLAKE3_POW_CONTEXT`,
    // and the token-compacted entropy circuit.
    assert_eq!(
        hashes,
        [
            "4712fdc5604a02b0b51c0243d6e578ac88bc9c8b2292c784bbb8f450a9994469",
            "7ef9ebefe6bfd3b3ca78ce74376a86430aea8ceb8716317283dd2008e97c14b6"
        ],
        "clear proof bytes changed"
    );
}

/// Honest zero-knowledge proofs of crop, grayscale and redaction on 4:2:0 and 4:2:2 images,
/// through the CLI: `prove-edit --zk --proof-out` writes the bundle and the statement,
/// `verify-edit` accepts them with the published JPEG. Tampered inputs are rejected.
#[test]
fn honest_zk_edits_through_bundle_and_cli() {
    let _slot = crate::common::test_slot();
    let f420 = pillow_jpeg(70, 54, 85, 2, 600, 37);
    let mut f422 = pillow_jpeg(70, 43, 90, 1, 300, 19);
    let h420 = PublicHeader::from_file(&f420, &[]).unwrap();
    let h422 = PublicHeader::from_file(&f422, &[]).unwrap();
    assert!(stuffed_zeros(&f420, &h420) > 0 && stuffed_zeros(&f422, &h422) > 0, "test images need stuffed bytes");
    let app = |h: &PublicHeader| h.segments.iter().find(|s| s.marker == 0xE1).unwrap().clone();
    let (a420, a422) = (app(&h420), app(&h422));
    // Whole-segment header+payload exclusion is permitted for APP11 manifest segments;
    // interior payload exclusion (`offset + 10 .. end()`) is permitted for APP1 EXIF.
    f422[a422.offset + 1] = 0xEB;
    let excl420 = format!("{}:{}", a420.offset + 10, a420.end() - (a420.offset + 10));
    let excl422 = format!("{}:{}", a422.offset, a422.end() - a422.offset);
    let cases: Vec<(&str, &[u8], String, Vec<&str>)> = vec![
        ("420-crop", &f420, excl420.clone(), vec!["--crop", "16,16,32,32"]),
        ("420-gray", &f420, excl420.clone(), vec!["--grayscale"]),
        ("420-redact", &f420, excl420.clone(), vec!["--redact", "16,16,16,16;48,32,22,22"]),
        ("422-crop", &f422, excl422.clone(), vec!["--crop", "48,8,22,32"]),
        ("422-gray", &f422, excl422.clone(), vec!["--grayscale", "--crop", "16,8,54,35"]),
        ("422-redact", &f422, excl422.clone(), vec!["--redact", "0,8,16,16;48,32,22,11"]),
    ];
    let mut outputs = Vec::new();
    for (name, file, excl, edit) in &cases {
        let src = tmp(&format!("zkcli_{name}.jpg"));
        std::fs::write(&src, file).unwrap();
        let (proof, out) = (tmp(&format!("zkcli_{name}.bundle")), tmp(&format!("zkcli_{name}.out.jpg")));
        let mut args = vec![src.to_str().unwrap(), "--zk", "--exclude", excl, "--proof-out", proof.to_str().unwrap(), "--out", out.to_str().unwrap()];
        args.extend(edit.iter().copied());
        let (ok, stdout, stderr) = run("prove-edit", &args);
        assert!(ok, "{name}: prove-edit --zk failed: {stderr}");
        assert!(stdout.contains("verify: ") && stdout.contains("(accepted)"), "{name}: {stdout}");
        assert!(!stdout.contains("tokens:"), "{name}: the zero-knowledge CLI prints the token count");
        let stmt_path = format!("{}.json", proof.to_str().unwrap());
        let (ok, stdout, stderr) = run("verify-edit", &[proof.to_str().unwrap(), &stmt_path, out.to_str().unwrap(), "--mode", "zk"]);
        assert!(ok && stdout.contains("accepted"), "{name}: verify-edit rejected: {stderr}");
        // The statement's digest is SHA-256 over the covered bytes.
        let sf = StatementFile::from_json(&std::fs::read_to_string(&stmt_path).unwrap()).unwrap();
        assert_eq!(sf.mode, ZK);
        let excl = verbatim_jpeg::layout::parse_exclusions(excl).unwrap();
        assert_eq!(sf.digest_bytes().unwrap(), reference_digest(file, &excl), "{name}: digest");
        eprintln!("{name}: proved and verified from the bundle ({} B)", std::fs::metadata(&proof).unwrap().len());
        outputs.push((name.to_string(), proof, PathBuf::from(stmt_path), out));
    }

    // Tampering, on the 4:2:0 crop.
    let (_, proof, stmt_path, out) = &outputs[0];
    let reject = |what: &str, p: &PathBuf, s: &PathBuf, o: &PathBuf| {
        let (ok, _, stderr) = run("verify-edit", &[p.to_str().unwrap(), s.to_str().unwrap(), o.to_str().unwrap(), "--mode", "zk"]);
        assert!(!ok, "{what}: accepted");
        assert!(stderr.contains("verify-edit:"), "{what}: no clean rejection: {stderr}");
        eprintln!("  {what:<48} rejected: {}", stderr.trim());
    };
    // Bundle bytes flipped at several places (header, commitment, deep in the opening, last).
    let bytes = std::fs::read(proof).unwrap();
    for at in [3usize, 9, 40, bytes.len() / 3, bytes.len() / 2, bytes.len() - 1] {
        let mut b = bytes.clone();
        b[at] ^= 0x10;
        let bad = tmp("zkcli_bad.bundle");
        std::fs::write(&bad, &b).unwrap();
        reject(&format!("bundle byte {at} flipped"), &bad, stmt_path, out);
    }
    // Statement: another digest, another destuffed length, another exclusion; the published
    // file of another edit.
    let sf = StatementFile::from_json(&std::fs::read_to_string(stmt_path).unwrap()).unwrap();
    let mut variants = Vec::new();
    let mut d = sf.clone();
    d.digest.replace_range(0..1, if d.digest.starts_with('0') { "1" } else { "0" });
    variants.push(("statement with another digest", d));
    let mut d = sf.clone();
    d.header.n_destuffed -= 1;
    variants.push(("statement with N - 1", d));
    let mut d = sf.clone();
    d.header.exclusions[0].1 -= 1;
    variants.push(("statement with a shorter exclusion", d));
    let mut d = sf.clone();
    d.edit = Edit::crop(CropRect { x: 0, y: 16, w: 32, h: 32 });
    variants.push(("statement with another crop", d));
    for (what, v) in variants {
        let s = tmp("zkcli_bad.json");
        std::fs::write(&s, v.to_json()).unwrap();
        reject(what, proof, &s, out);
    }
    reject("published file of another edit", proof, stmt_path, &outputs[1].3);
    // A clear statement for a zero-knowledge bundle.
    let mut d = sf.clone();
    d.mode = ProofMode::default();
    let s = tmp("zkcli_bad.json");
    std::fs::write(&s, d.to_json()).unwrap();
    reject("zero-knowledge bundle read as a clear proof", proof, &s, out);
    // `prove-crop --zk` writes the same kind of bundle.
    let src = tmp("zkcli_420-crop.jpg");
    let (pc, oc) = (tmp("zkcli_prove-crop.bundle"), tmp("zkcli_prove-crop.out.jpg"));
    let (ok, stdout, stderr) =
        run("prove-crop", &[src.to_str().unwrap(), "--zk", "--crop", "16,16,32,32", "--proof-out", pc.to_str().unwrap(), "--out", oc.to_str().unwrap()]);
    assert!(ok && stdout.contains("mode: zk") && stdout.contains("decodes to the public blocks"), "prove-crop --zk: {stderr}");
    let (ok, _, stderr) = run("verify-edit", &[pc.to_str().unwrap(), &format!("{}.json", pc.to_str().unwrap()), oc.to_str().unwrap(), "--mode", "zk"]);
    assert!(ok, "verify-edit of prove-crop --zk: {stderr}");
    // A misaligned rectangle is refused by the zero-knowledge prover CLI.
    let (ok, _, stderr) = run("prove-edit", &[src.to_str().unwrap(), "--zk", "--redact", "8,0,16,16"]);
    assert!(!ok && stderr.contains("not aligned"), "misaligned rectangle: {stderr}");
    flock_core::scratch::clear();
}

/// The clear circuit under the 128-bit unique-decoding profile (`--profile secure_zk`, the
/// PCS parameters of the zero-knowledge mode without masking): the CLI proof verifies under
/// `--mode secure_zk`, is rejected under every other mode, and tampered bundles are rejected.
#[test]
fn clear_secure_zk_profile_through_cli() {
    let _slot = crate::common::test_slot();
    let f = pillow_jpeg(70, 54, 85, 2, 600, 37);
    let src = tmp("szk_clear.jpg");
    std::fs::write(&src, &f).unwrap();
    let (proof, out) = (tmp("szk_clear.bundle"), tmp("szk_clear.out.jpg"));
    let args = [
        src.to_str().unwrap(), "--profile", "secure_zk", "--crop", "16,16,32,32",
        "--proof-out", proof.to_str().unwrap(), "--out", out.to_str().unwrap(),
    ];
    let (ok, stdout, stderr) = run("prove-edit", &args);
    assert!(ok && stdout.contains("(accepted)"), "prove-edit --profile secure_zk: {stderr}");
    let stmt = format!("{}.json", proof.to_str().unwrap());
    let verify = |p: &str, mode: &str| run("verify-edit", &[p, &stmt, out.to_str().unwrap(), "--mode", mode]);
    let (ok, stdout, stderr) = verify(proof.to_str().unwrap(), "secure_zk");
    assert!(ok && stdout.contains("accepted"), "verify-edit --mode secure_zk: {stderr}");
    let sf = StatementFile::from_json(&std::fs::read_to_string(&stmt).unwrap()).unwrap();
    assert_eq!(sf.mode, ProofMode::parse("secure_zk").unwrap());
    for mode in ["fast", "zk"] {
        let (ok, _, _) = verify(proof.to_str().unwrap(), mode);
        assert!(!ok, "secure_zk proof accepted under --mode {mode}");
    }
    let bytes = std::fs::read(&proof).unwrap();
    for at in [3usize, 40, bytes.len() / 3, bytes.len() / 2, bytes.len() - 1] {
        let mut b = bytes.clone();
        b[at] ^= 0x10;
        let bad = tmp("szk_clear_bad.bundle");
        std::fs::write(&bad, &b).unwrap();
        let (ok, _, stderr) = verify(bad.to_str().unwrap(), "secure_zk");
        assert!(!ok && stderr.contains("verify-edit:"), "byte {at} flipped: accepted or unclean: {stderr}");
    }
    flock_core::scratch::clear();
}

/// The zero-knowledge proof of a witness, made with the production entry but with the
/// prover's own wiring self-check off (so that an unbalanced bus reaches the verifier), or
/// `None` if the prover refuses or panics.
fn zk_prove(c: &JpegCircuit, w: &flock_core::circuit::builder::CircuitWitness, seg: &[F128]) -> Option<ZkCircuitProofBundle> {
    let opts = ZkProveOptions {
        attempt: ZkAttemptOptions { skip_wiring_self_check: true, ..ZkAttemptOptions::default() },
        ..ZkProveOptions::default()
    };
    catch_unwind(AssertUnwindSafe(|| {
        c.prove_witness_zk_with(w, seg, ZkRandomness::fresh, opts, &mut FsChallenger::new(FIAT_SHAMIR_DOMAIN))
    }))
    .ok()?
    .ok()
    .map(|p| p.bundle)
}

fn zk_prove_wit(c: &JpegCircuit, wit: &Witness, public: &EditPublic) -> Option<ZkCircuitProofBundle> {
    let w = catch_unwind(AssertUnwindSafe(|| c.run(wit))).ok()?;
    let seg = c.public_segment(&public.digest, &public.blocks).ok()?;
    zk_prove(c, &w, &seg)
}

fn verify_circuit_proof(c: &JpegCircuit, public: &EditPublic, proof: &EditProof) -> Result<(), String> {
    let seg = c.public_segment(&public.digest, &public.blocks)?;
    match (proof, c.is_zk()) {
        (EditProof::Clear(p), false) => c.verify_segment(&seg, p).map_err(|e| format!("proof rejected: {e:?}")),
        (EditProof::Zk(b), true) => c.verify_segment_zk(&seg, b).map_err(|e| format!("proof rejected: {e:?}")),
        _ => Err("the proof's mode is not the circuit's".into()),
    }
}

fn verdict(_stmt: &EditStatement, c: &JpegCircuit, public: &EditPublic, b: Option<ZkCircuitProofBundle>) -> &'static str {
    match b {
        None => "prover",
        Some(b) => {
            // Through the wire format, as a verifier receives it.
            let p = EditProof::from_bytes(ZK, &b.to_bytes()).expect("an honest encoding decodes");
            match verify_circuit_proof(c, public, &p) {
                Err(_) => "verifier",
                Ok(()) => panic!("a false statement was accepted"),
            }
        }
    }
}

fn verifier_rejects(_stmt: &EditStatement, c: &JpegCircuit, public: &EditPublic, b: &ZkCircuitProofBundle) -> bool {
    verify_circuit_proof(c, public, &EditProof::Zk(b.clone())).is_err()
}

/// Flip the sign of the first nonzero AC coefficient of a block of MCU `m` (of component
/// `comp` if given), adapting the token's window so that every circuit holds.
fn flip_ac_sign(c: &JpegCircuit, wit: &mut Witness, m: usize, comp: Option<usize>) {
    use circuits_entropy::token::{AC_MAG_BITS, WIN_BITS, WIN_WORDS, coef_bit};
    let nb = c.layout.components.len();
    let (b, k) = (0..nb)
        .filter(|&b| comp.is_none_or(|x| c.layout.components[b] == x))
        .flat_map(|b| (1..64).map(move |k| (b, k)))
        .find(|&(b, k)| wit.blocks[m * nb + b][k] != 0)
        .expect("a nonzero AC coefficient");
    let g = m * nb + b;
    let v = wit.blocks[g][k];
    let size = 16 - v.unsigned_abs().leading_zeros() as usize;
    assert!(size <= AC_MAG_BITS);
    wit.blocks[g][k] = -v;
    let at = 6 * 128 * b + coef_bit(k);
    wit.coef[m][at / 128] ^= 1u128 << (at % 128);
    let w = 128 * WIN_WORDS * b + WIN_BITS * k;
    for p in 0..size {
        let t = w + p;
        wit.win[m][t / 128] ^= 1u128 << (t % 128);
    }
}

/// Every negative case of the clear tests (`tests/it/crop.rs` `negatives`, `tests/it/edits.rs`
/// `edit_negatives_and_cli`), in zero-knowledge mode.
#[test]
fn zk_negatives() {
    let _slot = crate::common::test_slot();
    let file = pillow_jpeg(64, 48, 75, 2, 600, 37);
    let mut report: Vec<(String, &'static str)> = Vec::new();

    // ---- Crop (64x48 4:2:0, crop 32x16) ----
    let crop = CropRect { x: 16, y: 16, w: 32, h: 16 };
    let (stmt, public, bundle) = prove_edit_zk(&file, &[], Edit::crop(crop)).expect("prove");
    let (params, c) = stmt.setup_mode(ZK).unwrap();
    assert!(c.is_zk());
    verify_circuit_proof(&c, &public, &EditProof::Zk(bundle.clone())).expect("honest proof");
    let honest_wit = Witness::new(&file, &c.layout).unwrap();

    // A changed file byte: the changed file proves another digest, rejected against h.
    let app1 = stmt.header.segments.iter().find(|s| s.marker == 0xE1).unwrap();
    for (name, pos) in [
        ("ECS byte", stmt.header.ecs().start + 40),
        ("APP1 payload byte", app1.offset + 30),
        ("trailing byte", stmt.header.eoi + 5),
    ] {
        let mut f = file.clone();
        f[pos] ^= 0x10;
        let r = match catch_unwind(AssertUnwindSafe(|| prove_edit_zk(&f, &[], Edit::crop(crop)))) {
            Ok(Ok((_, p2, b2))) => {
                assert_ne!(p2.digest, public.digest, "{name}: digest unchanged");
                let forged = EditPublic { digest: public.digest, blocks: p2.blocks.clone() };
                assert!(verifier_rejects(&stmt, &c, &forged, &b2), "{name}: accepted against the original digest");
                "digest"
            }
            _ => "prover",
        };
        report.push((format!("changed file: {name}"), r));
    }

    // One ECS message bit changed in a SHA-256 row only.
    {
        let w = c.run(&honest_wit);
        let mut rows = c.slot_rows(&w);
        let blk = c.layout.stuff_first + 1;
        let (s, r) = c.locate(Kind::Sha, blk);
        let SlotRows::Sha(v) = &mut rows[s] else { unreachable!() };
        v[r].1[3] ^= 1 << 9;
        let seg = c.public_segment(&public.digest, &public.blocks).unwrap();
        let opts = ZkProveOptions {
            attempt: ZkAttemptOptions { skip_wiring_self_check: true, ..ZkAttemptOptions::default() },
            ..ZkProveOptions::default()
        };
        let b = catch_unwind(AssertUnwindSafe(|| {
            c.prove_rows_zk_with(&rows, &seg, ZkRandomness::fresh, opts, &mut FsChallenger::new(FIAT_SHAMIR_DOMAIN))
        }))
        .ok()
        .and_then(|r| r.ok())
        .map(|p| p.bundle);
        report.push(("ECS bit changed in the hash row only".into(), verdict(&stmt, &c, &public, b)));
    }

    // Wrong public header fields: swapped dimensions (same MCU count), other sampling.
    {
        let mut h = stmt.header.clone();
        let sof = h.segments.iter_mut().find(|s| s.marker == 0xC0).unwrap();
        let p = sof.payload.as_mut().unwrap();
        p.swap(1, 3);
        p.swap(2, 4);
        let swapped = EditStatement { header: h, edit: Edit::crop(crop), nu: None };
        let (_, sc) = swapped.setup_mode(ZK).expect("the swapped header is well formed");
        assert_eq!(sc.layout.mcu_count(), c.layout.mcu_count());
        assert!(verifier_rejects(&swapped, &sc, &public, &bundle), "swapped dimensions accepted");
        report.push(("swapped width and height".into(), "verifier"));

        let mut h = stmt.header.clone();
        let sof = h.segments.iter_mut().find(|s| s.marker == 0xC0).unwrap();
        sof.payload.as_mut().unwrap()[7] = 0x21;
        let other = EditStatement { header: h, edit: Edit::crop(crop), nu: None };
        let r = match catch_unwind(AssertUnwindSafe(|| {
            other.verify_published(ZK, &public.digest, &c.layout.plan.write_jpeg(&params, &public.blocks).unwrap(), &EditProof::Zk(bundle.clone()))
        })) {
            Ok(Err(_)) => "verifier",
            Ok(Ok(_)) => panic!("other sampling accepted"),
            Err(_) => panic!("the verifier panicked on another sampling"),
        };
        report.push(("4:2:2 sampling claimed for a 4:2:0 file".into(), r));
    }

    // A coefficient changed inside and outside the crop, the window adapted; and unadapted.
    let rect = c.layout.crop;
    let nb = c.layout.components.len();
    let has_ac = |m: usize| (0..nb).any(|b| honest_wit.blocks[m * nb + b][1..].iter().any(|&v| v != 0));
    let mcus = 0..c.layout.mcu_count();
    let inside = mcus.clone().find(|&m| rect.index(m, c.layout.mcu_cols).is_some() && has_ac(m)).unwrap();
    let outside = mcus.clone().find(|&m| rect.index(m, c.layout.mcu_cols).is_none() && has_ac(m)).unwrap();
    for (name, m) in [("coefficient changed inside the crop", inside), ("coefficient changed outside the crop", outside)] {
        let mut wit = honest_wit.clone();
        flip_ac_sign(&c, &mut wit, m, None);
        let p = EditPublic { digest: public.digest, blocks: wit.published_blocks(&c.layout) };
        assert_eq!(p.blocks != public.blocks, m == inside);
        report.push((name.into(), verdict(&stmt, &c, &p, zk_prove_wit(&c, &wit, &p))));
    }
    {
        let mut wit = honest_wit.clone();
        flip_ac_sign(&c, &mut wit, inside, None);
        wit.win = honest_wit.win.clone();
        let p = EditPublic { digest: public.digest, blocks: wit.published_blocks(&c.layout) };
        report.push(("coefficient changed, window unchanged".into(), verdict(&stmt, &c, &p, zk_prove_wit(&c, &wit, &p))));
    }

    // A stuffed zero kept as data.
    {
        let parsed = parse_jpeg(&file).unwrap();
        let destuffed = decode_ecs(&file, &parsed).unwrap().destuffed.bytes;
        let d = destuffed.iter().position(|&b| b == 0xFF).expect("a stuffed byte");
        let mut kept = destuffed[..=d].to_vec();
        kept.push(0x00);
        kept.extend_from_slice(&destuffed[d + 1..destuffed.len() - 1]);
        let mut wit = honest_wit.clone();
        for (i, w) in wit.cur.iter_mut().enumerate() {
            let s = (16 * i).min(kept.len());
            *w = kept[s..(s + 16).min(kept.len())].iter().enumerate().fold(0, |acc, (b, &x)| acc | (x.reverse_bits() as u128) << (8 * b));
        }
        report.push(("stuffed zero kept in the stream".into(), verdict(&stmt, &c, &public, zk_prove_wit(&c, &wit, &public))));
    }

    // Valid flags: cleared on a sent byte; set on byte index N.
    {
        let mut wit = honest_wit.clone();
        wit.valid[2] &= !(1 << 5);
        report.push(("valid flag cleared on a sent byte".into(), verdict(&stmt, &c, &public, zk_prove_wit(&c, &wit, &public))));
        let mut wit = honest_wit.clone();
        let n = c.layout.n_destuffed;
        let last = wit.valid.len() - 1;
        wit.valid[last] |= 1 << (n - 16 * last);
        report.push(("valid flag set on byte index N".into(), verdict(&stmt, &c, &public, zk_prove_wit(&c, &wit, &public))));
    }

    // Wrong public coefficients, wrong digest, against the honest bundle.
    for (name, at) in [("wrong public AC coefficient", 7), ("wrong public DC value", 0)] {
        let mut p = public.clone();
        p.blocks[3][at] += 1;
        assert!(verifier_rejects(&stmt, &c, &p, &bundle), "{name} accepted");
        report.push((name.into(), "verifier"));
    }
    {
        let mut p = public.clone();
        p.digest[0] ^= 1;
        assert!(verifier_rejects(&stmt, &c, &p, &bundle), "wrong digest accepted");
        report.push(("wrong digest".into(), "verifier"));
    }

    // A published file with another coefficient: `verify_published` reads the blocks off it,
    // so the proof is checked against them and rejects.
    {
        let mut blocks = public.blocks.clone();
        blocks[0][5] += 1;
        let f = c.layout.plan.write_jpeg(&params, &blocks).unwrap();
        assert!(stmt.verify_published(ZK, &public.digest, &f, &EditProof::Zk(bundle.clone())).is_err());
        let honest = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
        stmt.verify_published(ZK, &public.digest, &honest, &EditProof::Zk(bundle.clone())).expect("honest published file");
        report.push(("published file with another coefficient".into(), "verifier"));
    }

    // A tampered bundle: bits flipped in fields of every part of the proof.
    {
        let bytes = bundle.to_bytes();
        let n = bytes.len();
        let mut rejected = 0;
        for at in [0, 5, 7, 8, 30, 200, n / 7, n / 5, n / 3, n / 2, 2 * n / 3, n - 40, n - 1] {
            let mut b = bytes.clone();
            b[at] ^= 1 << (at % 8);
            let ok = match ZkCircuitProofBundle::from_bytes(&b) {
                Err(_) => false,
                Ok(d) => verify_circuit_proof(&c, &public, &EditProof::Zk(d)).is_ok(),
            };
            assert!(!ok, "bundle with byte {at} flipped accepted");
            rejected += 1;
        }
        report.push((format!("tampered bundle ({rejected} single-bit flips)"), "decoder or verifier"));
    }
    flock_core::scratch::clear();

    // ---- Grayscale (64x48 4:2:0, whole image) ----
    {
        let (stmt, public, bundle) = prove_edit_zk(&file, &[], Edit::grayscale()).unwrap();
        let (params, c) = stmt.setup_mode(ZK).unwrap();
        verify_circuit_proof(&c, &public, &EditProof::Zk(bundle.clone())).unwrap();
        let honest_wit = Witness::new(&file, &c.layout).unwrap();
        for (name, slot) in [("grayscale: wrong public Y AC", 5), ("grayscale: wrong public Y DC", 0)] {
            let mut p = public.clone();
            p.blocks[2][slot] += 1;
            assert!(verifier_rejects(&stmt, &c, &p, &bundle), "{name} accepted");
            report.push((name.into(), "verifier"));
        }
        let y_mcu = (0..c.layout.mcu_count())
            .find(|&m| (0..4).any(|b| honest_wit.blocks[m * 6 + b][1..].iter().any(|&v| v != 0)))
            .unwrap();
        {
            let mut wit = honest_wit.clone();
            flip_ac_sign(&c, &mut wit, y_mcu, Some(0));
            let p = EditPublic { digest: public.digest, blocks: wit.published_blocks(&c.layout) };
            assert_ne!(p.blocks, public.blocks);
            report.push(("grayscale: Y coef changed in witness".into(), verdict(&stmt, &c, &p, zk_prove_wit(&c, &wit, &p))));
        }
        let (c_mcu, c_comp) = (0..c.layout.mcu_count())
            .find_map(|m| {
                (4..6).find_map(|b| honest_wit.blocks[m * 6 + b][1..].iter().any(|&v| v != 0).then_some((m, c.layout.components[b])))
            })
            .expect("a chroma block with a nonzero AC coefficient");
        {
            let mut wit = honest_wit.clone();
            flip_ac_sign(&c, &mut wit, c_mcu, Some(c_comp));
            let p = EditPublic { digest: public.digest, blocks: wit.published_blocks(&c.layout) };
            assert_eq!(p.blocks, public.blocks);
            report.push(("grayscale: chroma coef changed in witness".into(), verdict(&stmt, &c, &p, zk_prove_wit(&c, &wit, &p))));
        }
        {
            let mut seg = c.public_segment(&public.digest, &public.blocks).unwrap();
            let y0_dc: u128 =
                (0..4).fold(0u128, |acc, b| acc | ((public.blocks[b][0] as i32 as u32 & 0xFFF) as u128) << (12 * b));
            let pos = seg.iter().position(|w| (w.lo as u128 | (w.hi as u128) << 64) == y0_dc).expect("MCU 0's masked DC word");
            seg[pos].lo ^= 1 << 48;
            assert!(c.verify_segment_zk(&seg, &bundle).is_err(), "nonzero chroma DC bit accepted");
            report.push(("grayscale: chroma DC bit forced in public segment".into(), "verifier"));
        }
        {
            let mut bad = public.blocks.clone();
            bad[1][4] += 1;
            let f = c.layout.plan.write_jpeg(&params, &bad).unwrap();
            assert!(c.layout.plan.check_file(&f, &params, &public.blocks).is_err());
            assert!(stmt.verify_published(ZK, &public.digest, &f, &EditProof::Zk(bundle.clone())).is_err());
            report.push(("grayscale: output JPEG Y coef changed".into(), "file check / verifier"));
        }
        flock_core::scratch::clear();
    }

    // ---- Redaction (64x48 4:2:0, one 32x16 rectangle) ----
    {
        let edit = Edit::redact(vec![CropRect { x: 16, y: 16, w: 32, h: 16 }]);
        let (stmt, public, bundle) = prove_edit_zk(&file, &[], edit).unwrap();
        let (params, c) = stmt.setup_mode(ZK).unwrap();
        verify_circuit_proof(&c, &public, &EditProof::Zk(bundle.clone())).unwrap();
        let honest_wit = Witness::new(&file, &c.layout).unwrap();
        {
            let good = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
            let parsed = parse_jpeg(&good).unwrap();
            let mut decoded = decode_ecs(&good, &parsed).unwrap().blocks;
            let red_m = params.mcu_cols + 1;
            for (name, slot) in [("redaction: redacted MCU non-constant DC", 0), ("redaction: redacted MCU non-constant AC", 3)] {
                let mut m = decoded.clone();
                m[red_m * 6][slot] = 7;
                let bad = reencode_with_blocks(&good, &m);
                assert!(stmt.verify_published(ZK, &public.digest, &bad, &EditProof::Zk(bundle.clone())).is_err(), "{name}");
                report.push((name.into(), "file check"));
            }
            decoded[0][5] += 1;
            let bad = reencode_with_blocks(&good, &decoded);
            assert!(stmt.verify_published(ZK, &public.digest, &bad, &EditProof::Zk(bundle.clone())).is_err());
            report.push(("redaction: non-redacted MCU altered in JPEG".into(), "verifier"));
        }
        for (name, slot) in [("redaction: wrong public non-redacted AC", 6), ("redaction: wrong public non-redacted DC", 0)] {
            let mut p = public.clone();
            p.blocks[0][slot] += 1;
            assert!(verifier_rejects(&stmt, &c, &p, &bundle), "{name} accepted");
            report.push((name.into(), "verifier"));
        }
        let pick = |published: bool| {
            (0..c.layout.mcu_count())
                .find(|&m| {
                    (c.layout.plan.by_mcu[m].dc_mask != 0) == published
                        && (0..6).any(|b| honest_wit.blocks[m * 6 + b][1..].iter().any(|&v| v != 0))
                })
                .unwrap()
        };
        for (name, m, published) in [
            ("redaction: non-redacted MCU changed in witness", pick(true), true),
            ("redaction: redacted MCU changed in witness", pick(false), false),
        ] {
            let mut wit = honest_wit.clone();
            flip_ac_sign(&c, &mut wit, m, None);
            let p = EditPublic { digest: public.digest, blocks: wit.published_blocks(&c.layout) };
            assert_eq!(p.blocks != public.blocks, published);
            report.push((name.into(), verdict(&stmt, &c, &p, zk_prove_wit(&c, &wit, &p))));
        }
        flock_core::scratch::clear();
    }

    // ---- Misaligned rectangles: refused at setup, before any circuit is built ----
    {
        let h420 = PublicHeader::from_file(&file, &[]).unwrap();
        for bad in [(8, 0, 16, 16), (0, 8, 16, 16), (0, 0, 24, 16), (0, 0, 16, 24), (48, 32, 32, 16), (0, 0, 0, 16)] {
            let s = EditStatement { header: h420.clone(), edit: Edit::redact(vec![CropRect { x: bad.0, y: bad.1, w: bad.2, h: bad.3 }]), nu: None };
            assert!(s.setup_mode(ZK).is_err(), "misaligned redaction {bad:?} accepted");
        }
        for bad in [(4, 0, 16, 16), (0, 0, 12, 8)] {
            let s = EditStatement { header: h420.clone(), edit: Edit::grayscale_crop(CropRect { x: bad.0, y: bad.1, w: bad.2, h: bad.3 }), nu: None };
            assert!(s.setup_mode(ZK).is_err(), "misaligned grayscale crop {bad:?} accepted");
        }
        let f422 = pillow_jpeg(64, 48, 80, 1, 0, 0);
        let h422 = PublicHeader::from_file(&f422, &[]).unwrap();
        for bad in [(8, 0, 16, 8), (0, 0, 24, 8), (0, 4, 16, 8), (0, 0, 16, 4)] {
            let s = EditStatement { header: h422.clone(), edit: Edit::redact(vec![CropRect { x: bad.0, y: bad.1, w: bad.2, h: bad.3 }]), nu: None };
            assert!(s.setup_mode(ZK).is_err(), "4:2:2 misaligned redaction {bad:?} accepted");
        }
        report.push(("misaligned rectangles (4:2:0, 4:2:2, grayscale)".into(), "setup"));
    }

    for (name, by) in &report {
        eprintln!("  {name:<52} rejected by {by}");
    }
}

const COINS: u64 = 0x0A11_CE5E_ED00_0001;

/// Everything the verifier holds besides the proof, for one circuit: the circuit and
/// registry digests (cell space, wiring, bus ports with their row tags, fixed constants,
/// mask table, free region), the row count of every registry slot, the public word count and
/// the commitment parameters.
fn public_shape(c: &JpegCircuit) -> ([u8; 32], [u8; 32], Vec<usize>, usize, String) {
    let shape = c.shape();
    let union = c.union_instance();
    (
        shape.circuit.digest(),
        shape.registry.digest(),
        shape.counts.clone(),
        c.report().public_words,
        format!("{:?}", c.pcs_params(&union)),
    )
}

/// A file with the public statement of `f1` (for `edit`) whose hidden coefficients differ:
/// AC coefficients of blocks that are not published, re-encoded. With `tokens = false` one
/// coefficient's sign is flipped (same token count); with `tokens = true` the number of
/// tokens changes: one change (a zero becomes 1 or -1, a 1 or -1 becomes 0), or if none fits,
/// two changes in the last hidden blocks (also magnitudes by one), whose bit-length changes
/// cancel within the final byte. Kept only if the file length, the layout and the destuffed
/// length are unchanged, i.e. the public header is the same. Returns the file and the two
/// token counts.
fn same_statement_variant(f1: &[u8], stmt: &EditStatement, c: &JpegCircuit, tokens: bool, comp: Option<usize>) -> (Vec<u8>, usize, usize) {
    let excl = &stmt.header.exclusions;
    let blocks = decode_ecs(f1, &parse_jpeg(f1).unwrap()).unwrap().blocks;
    assert_eq!(reencode_with_blocks(f1, &blocks), f1, "the re-encoder reproduces the source file");
    let t1 = Witness::new(f1, &c.layout).unwrap().tokens;
    let nb = c.layout.components.len();
    // Candidate single changes `(block index, coefficient, new value)`, last blocks first.
    let mut singles = Vec::new();
    for m in (0..c.layout.mcu_count()).rev() {
        for b in 0..nb {
            if c.layout.plan.block_pub_idx[m * nb + b].is_some() || comp.is_some_and(|x| c.layout.components[b] != x) {
                continue;
            }
            for k in (1..64).rev() {
                let v = blocks[m * nb + b][k];
                let news: Vec<i16> = match (tokens, v) {
                    (false, 0) => continue,
                    (false, _) => vec![-v],
                    (true, 0) => vec![1, -1],
                    (true, 1 | -1) => vec![0, 2 * v],
                    (true, _) => vec![v + v.signum(), v - v.signum()],
                };
                singles.extend(news.into_iter().map(|n| (m * nb + b, k, n)));
            }
        }
    }
    let try_file = |changes: &[(usize, usize, i16)]| -> Option<(Vec<u8>, usize)> {
        let mut bl = blocks.clone();
        for &(g, k, n) in changes {
            bl[g][k] = n;
        }
        let f2 = reencode_with_blocks(f1, &bl);
        if f2.len() != f1.len() || PublicHeader::from_file(&f2, excl).ok()? != stmt.header {
            return None;
        }
        let t2 = Witness::new(&f2, &c.layout).unwrap().tokens;
        (tokens == (t1 != t2)).then_some((f2, t2))
    };
    let describe = |ch: &[(usize, usize, i16)]| {
        ch.iter().map(|&(g, k, n)| format!("block {g} coefficient {k}: {} -> {n}", blocks[g][k])).collect::<Vec<_>>().join(", ")
    };
    for ch in &singles {
        if let Some((f2, t2)) = try_file(&[*ch]) {
            eprintln!("  variant: {}; tokens {t1} -> {t2}", describe(&[*ch]));
            return (f2, t1, t2);
        }
    }
    if tokens {
        let near = &singles[..singles.len().min(400)];
        for (i, a) in near.iter().enumerate() {
            for b2 in &near[i + 1..] {
                if (a.0, a.1) == (b2.0, b2.1) {
                    continue;
                }
                if let Some((f2, t2)) = try_file(&[*a, *b2]) {
                    eprintln!("  variant: {}; tokens {t1} -> {t2}", describe(&[*a, *b2]));
                    return (f2, t1, t2);
                }
            }
        }
    }
    panic!("no hidden coefficient change keeps the public statement");
}

/// The coupling of two source files of one public statement (see the module documentation).
fn coupled_pair(name: &str, f1: &[u8], excl: &[(usize, usize)], edit: Edit, tokens: bool, comp: Option<usize>) {
    eprintln!("{name}:");
    let stmt1 = EditStatement { header: PublicHeader::from_file(f1, excl).unwrap(), edit: edit.clone(), nu: None };
    let (params, c) = stmt1.setup_mode(ZK).unwrap();
    let (f2, t1, t2) = same_statement_variant(f1, &stmt1, &c, tokens, comp);
    assert_ne!(f1, &f2[..]);

    // Everything the verifier receives besides the proof and the digest is identical: the
    // public header (file length, exclusions, segment layout, decoding segments, EOI offset,
    // N, hence the ECS length and the number of stuffed bytes), the edit, the published
    // blocks and the published JPEG; and so is every circuit parameter built from them.
    let stmt2 = EditStatement { header: PublicHeader::from_file(&f2, excl).unwrap(), edit, nu: None };
    assert_eq!(stmt1, stmt2, "one public statement");
    let (_, c2) = stmt2.setup_mode(ZK).unwrap();
    assert_eq!(public_shape(&c), public_shape(&c2), "the circuit is a function of the statement");
    let (wit1, wit2) = (Witness::new(f1, &c.layout).unwrap(), Witness::new(&f2, &c.layout).unwrap());
    let (pub1, pub2) = (
        EditPublic { digest: wit1.digest, blocks: wit1.published_blocks(&c.layout) },
        EditPublic { digest: wit2.digest, blocks: wit2.published_blocks(&c.layout) },
    );
    assert_eq!(pub1.blocks, pub2.blocks, "the published blocks");
    assert_ne!(pub1.digest, pub2.digest);
    let plan = &c.layout.plan;
    assert_eq!(plan.write_jpeg(&params, &pub1.blocks).unwrap(), plan.write_jpeg(&params, &pub2.blocks).unwrap());
    let seg1 = c.public_segment(&pub1.digest, &pub1.blocks).unwrap();
    let seg2 = c.public_segment(&pub2.digest, &pub2.blocks).unwrap();
    let differing: Vec<usize> = (0..seg1.len()).filter(|&i| seg1[i] != seg2[i]).collect();
    assert!(!differing.is_empty() && differing.len() <= 2, "public words other than the digest differ: {differing:?}");
    let d1 = verbatim_hash::encoding::digest_bytes_to_words(&pub1.digest);
    assert!(differing.iter().all(|&i| d1.contains(&seg1[i])), "a differing public word is not a digest word");
    if tokens {
        assert_ne!(t1, t2, "the pair differs in the number of tokens");
    }

    let (w1, w2) = (c.run(&wit1), c.run(&wit2));
    let seeds = [core::array::from_fn(|i| 0x5A ^ (3 * i) as u8), [0x3C; 32]];
    let mut dtau = Vec::new();
    for seed in seeds {
        let r = coupling(&c, (&w1, &seg1), (&w2, &seg2), seed);
        let masked: Vec<&String> = r.masked.keys().collect();
        assert_eq!(
            masked,
            ["proof.level_zero.level_zero.tau.hi", "proof.level_zero.level_zero.tau.lo"],
            "{name}: masked fields other than the claim-mask sum differ: {:#?}",
            r.masked
        );
        eprintln!("  seed {:02x}..: {} leaves; differ: tau, and {} salted-hash leaves", seed[0], r.leaves, r.salted);
        dtau.push(r.dtau);
    }
    // The difference of `tau` is the same for two prover seeds: it does not depend on the
    // prover's randomness (nor on the witnesses beyond the statement, see the control in
    // `same_statement_free_bit_coupling`), only on the two statements and the coins.
    assert_ne!(dtau[0], F128::ZERO);
    assert_eq!(dtau[0], dtau[1], "{name}: the tau difference depends on the prover's randomness");
    flock_core::scratch::clear();
}

/// The result of one coupling: masked-field differences, salted-hash leaf count, `tau`
/// difference (coupled proof 2 minus proof 1).
struct Coupled {
    masked: std::collections::BTreeMap<String, usize>,
    salted: usize,
    leaves: usize,
    dtau: F128,
}

/// Proof 1 of `(w1, seg1)` from `seed`, proof 2 of `(w2, seg2)` with randomness coupled to
/// it by the layer's `testing::couple`, both under fixed coins; checks that no public field
/// differs (also without coupling), that the coupled proofs differ in salted hashes, that all
/// proofs verify against their own segment, and that the bundles have one length.
fn coupling(
    c: &JpegCircuit,
    (w1, seg1): (&flock_core::circuit::builder::CircuitWitness, &[F128]),
    (w2, seg2): (&flock_core::circuit::builder::CircuitWitness, &[F128]),
    seed: [u8; 32],
) -> Coupled {
    let pcs = c.pcs_params(&c.union_instance());
    let prove = |w: &flock_core::circuit::builder::CircuitWitness, seg: &[F128], rand: ZkRandomness| {
        let mut r = Some(rand);
        c.prove_witness_zk_with(
            w,
            seg,
            move || r.take().expect("one attempt"),
            ZkProveOptions { attempt: ZkAttemptOptions { trace: true, ..ZkAttemptOptions::default() }, ..ZkProveOptions::default() },
            &mut RandomChallenger::new(COINS),
        )
        .expect("an honest proof")
    };
    let p1 = prove(w1, seg1, ZkRandomness::from_seed(seed));
    let p2 = prove(w2, seg2, ZkRandomness::from_seed([0x99; 32]));
    let (l1, l2) = (audited(&p1.bundle), audited(&p2.bundle));
    let d = differences(&l1, &l2);
    assert!(!d.contains_key(&Category::Public), "public fields differ without coupling: {d:#?}");
    assert!(d.contains_key(&Category::Masked));
    let coupled = couple(c.shape(), c.mask_table().unwrap(), &pcs, seed, p1.record.as_ref().expect("traced"), |rand| {
        prove(w2, seg2, rand).record.expect("traced")
    });
    let p3 = prove(w2, seg2, coupled.instance());
    let l3 = audited(&p3.bundle);
    let d = differences(&l1, &l3);
    assert!(!d.contains_key(&Category::Public), "coupled proofs differ in public fields: {d:#?}");
    assert!(d[&Category::SaltedHash].contains_key("commitment.cap[][]"));
    assert_ne!(
        p1.record.as_ref().unwrap().record.zerocheck_unmasked,
        p3.record.as_ref().unwrap().record.zerocheck_unmasked,
        "different witnesses"
    );
    let len = p1.bundle.to_bytes().len();
    assert!(len == p2.bundle.to_bytes().len() && len == p3.bundle.to_bytes().len(), "proof length");
    let verify = |seg: &[F128], b: &ZkCircuitProofBundle| c.verify_segment_zk_with(seg, b, &mut RandomChallenger::new(COINS));
    verify(seg1, &p1.bundle).expect("proof 1");
    verify(seg2, &p2.bundle).expect("proof 2");
    verify(seg2, &p3.bundle).expect("the coupled proof");
    if seg1 != seg2 {
        assert!(verify(seg1, &p3.bundle).is_err(), "the coupled proof against the other statement");
    }
    Coupled {
        masked: d.get(&Category::Masked).cloned().unwrap_or_default(),
        salted: d[&Category::SaltedHash].values().sum(),
        leaves: l1.len(),
        dtau: p3.bundle.proof.level_zero.level_zero.tau + p1.bundle.proof.level_zero.level_zero.tau,
    }
}

/// Control for the coupling of two source files: two witnesses of one and the same public
/// statement (one digest), differing in a committed bit that no constraint reads (bit 127 of
/// the last destuffed-stream word lies past `8 N`, and the last word has no successor that
/// copies it). Here the coupled bundles agree in every public and masked field, `tau`
/// included: exact coupling. So the `tau` difference of the two-file pairs comes from their
/// statements (the digest), not from the witnesses.
#[test]
fn same_statement_free_bit_coupling() {
    let _slot = crate::common::test_slot();
    let f420 = pillow_jpeg(64, 48, 75, 2, 600, 37);
    let stmt = EditStatement { header: PublicHeader::from_file(&f420, &[]).unwrap(), edit: Edit::crop(CropRect { x: 0, y: 0, w: 32, h: 32 }), nu: None };
    let (_, c) = stmt.setup_mode(ZK).unwrap();
    let wit1 = Witness::new(&f420, &c.layout).unwrap();
    let mut wit2 = wit1.clone();
    let last = wit2.cur.len() - 1;
    assert!(8 * c.layout.n_destuffed < 128 * last + 127, "bit 127 of the last stream word lies past 8N");
    wit2.cur[last] ^= 1 << 127;
    let public = EditPublic { digest: wit1.digest, blocks: wit1.published_blocks(&c.layout) };
    let seg = c.public_segment(&public.digest, &public.blocks).unwrap();
    let (w1, w2) = (c.run(&wit1), c.run(&wit2));
    let r = coupling(&c, (&w1, &seg), (&w2, &seg), core::array::from_fn(|i| 0x5A ^ (3 * i) as u8));
    assert!(r.masked.is_empty(), "same statement: masked fields differ: {:#?}", r.masked);
    assert_eq!(r.dtau, F128::ZERO);
    eprintln!("same statement, free bit: {} leaves; differ only in {} salted-hash leaves", r.leaves, r.salted);
    flock_core::scratch::clear();
}

/// The application-level leakage check and the coupling test (module documentation).
#[test]
fn application_leakage_and_coupling() {
    let _slot = crate::common::test_slot();
    let f420 = pillow_jpeg(64, 48, 75, 2, 600, 37);
    let crop = Edit::crop(CropRect { x: 0, y: 0, w: 32, h: 32 });
    coupled_pair("4:2:0 crop, sign of a hidden coefficient", &f420, &[], crop.clone(), false, None);
    coupled_pair("4:2:0 crop, one hidden token more or fewer", &f420, &[], crop, true, None);
    let mut f422 = pillow_jpeg(70, 43, 90, 1, 300, 19);
    let h = PublicHeader::from_file(&f422, &[]).unwrap();
    let app11 = h.segments.iter().find(|s| s.marker == 0xE1).unwrap();
    f422[app11.offset + 1] = 0xEB;
    let excl = [(app11.offset, app11.end() - app11.offset)];
    let redact = Edit::redact(vec![CropRect { x: 0, y: 24, w: 70, h: 19 }]);
    coupled_pair("4:2:2 grayscale, a chroma coefficient's sign", &f422, &excl, Edit::grayscale(), false, Some(1));
    coupled_pair("4:2:2 redaction, a redacted coefficient changes the token count", &f422, &excl, redact, true, None);
}

/// Every `FLOCK_LOW_MEMORY` level (1, 2, 3) produces a zero-knowledge proof that is
/// byte-for-byte identical to the default level-0 proof when given the same randomness seed,
/// and works after `release_setup_buffers` has dropped setup/online-only structures.
#[test]
fn low_memory_levels_produce_byte_identical_zk_proofs() {
    let _slot = crate::common::test_slot();
    let f420 = ref_jpeg_with_stuffing(64, 48, Sampling::Yuv420, 600, 37);
    let stmt = EditStatement {
        header: PublicHeader::from_file(&f420, &[]).unwrap(),
        edit: Edit::crop(CropRect { x: 0, y: 0, w: 32, h: 32 }),
        nu: None,
    };
    let (_, mut c) = stmt.setup_mode(ZK).unwrap();
    let wit = Witness::new(&f420, &c.layout).unwrap();
    let public = EditPublic { digest: wit.digest, blocks: wit.published_blocks(&c.layout) };
    let w = c.run(&wit);
    drop(wit);
    c.release_setup_buffers();
    let seg = c.public_segment(&public.digest, &public.blocks).unwrap();
    let fixed_seed: [u8; 32] = core::array::from_fn(|i| 0xA7 ^ (i as u8).wrapping_mul(19));

    let prove_at_level = |level: u8| -> Vec<u8> {
        flock_core::scratch::clear();
        let out = flock_core::with_low_memory_level(level, || {
            let mut counter = 0u8;
            let mut ch = FsChallenger::new(FIAT_SHAMIR_DOMAIN);
            c.prove_witness_zk_with(
                &w,
                &seg,
                || {
                    let mut s = fixed_seed;
                    s[0] ^= counter;
                    counter = counter.wrapping_add(1);
                    ZkRandomness::from_seed(s)
                },
                ZkProveOptions::default(),
                &mut ch,
            )
            .expect("zero-knowledge proof succeeds")
        });
        c.verify_segment_zk(&seg, &out.bundle).expect("zero-knowledge proof verifies");
        out.bundle.to_bytes()
    };

    let baseline = prove_at_level(0);
    for level in [1u8, 2, 3] {
        let got = prove_at_level(level);
        assert_eq!(
            got, baseline,
            "low-memory level {level} ZK proof bytes diverged from level 0"
        );
    }
    flock_core::scratch::clear();
}
