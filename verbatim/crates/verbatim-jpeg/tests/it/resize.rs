//! The pixel-domain edit: a downscale by 2 (2x2 box filter) of a hidden, hashed 4:2:0 JPEG,
//! re-encoded with the source's quantization tables.
//!
//! - `honest_resize_clear_and_zk`: 64x64, 128x96 and 256x256 sources (EXIF segment with an
//!   exclusion, trailing bytes); clear proofs through the library, zero-knowledge proofs
//!   through `prove-edit --zk --proof-out` and `verify-edit`; the published JPEG equals the
//!   reference pipeline's output byte for byte, and equals Pillow's (libjpeg-turbo decode,
//!   numpy box filter, libjpeg-turbo encode with the same tables) with its APP0 removed.
//! - `resize_negatives`: changed source coefficients, off-by-one output coefficients,
//!   dequantized values out of range (crafted files and forced rows), a wrong neighbour
//!   sample at an MCU border and at the image border, a wrong public quantization table, a
//!   tampered zero-knowledge bundle, and the edit's preconditions.

use std::panic::{AssertUnwindSafe, catch_unwind};

use flock_field::F128;
use jpeg_ref::entropy::{EncodeTables, decode_ecs, encode_tokens, restuff_ecs};
use jpeg_ref::parse::parse_jpeg;
use verbatim_jpeg::circuit::{Kind, SlotRows};
use verbatim_jpeg::{
    Edit, EditProof, EditPublic, EditStatement, JpegCircuit, JpegProof, ProofMode, PublicHeader, Witness, prove_edit,
};
use crate::common::{tmp, fresh_tmp, python, run, reference_digest, reencode_with_blocks, app1_excl};

/// A 4:2:0 baseline JPEG from Pillow (the generator of `tests/it/crop.rs`), with an EXIF APP1
/// segment of `exif` payload bytes and `trailing` bytes after EOI.
fn pillow_jpeg(w: u32, h: u32, quality: u32, subsampling: u32, exif: usize, trailing: usize) -> Vec<u8> {
    let out = fresh_tmp(&format!("rs_{w}x{h}_q{quality}_s{subsampling}_e{exif}_t{trailing}.jpg"));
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

/// The Pillow pipeline on `src`: libjpeg-turbo decode, numpy `(a + b + c + d + 2) >> 2`,
/// libjpeg-turbo encode at 4:2:0 with the source's tables, `optimize=False`.
fn pillow_resized(src: &[u8], name: &str) -> Vec<u8> {
    let (a, b) = (tmp(&format!("{name}.src.jpg")), tmp(&format!("{name}.pillow.jpg")));
    std::fs::write(&a, src).unwrap();
    let script = r#"
import sys
import numpy as np
from PIL import Image
src, out = sys.argv[1], sys.argv[2]
im = Image.open(src)
a = np.asarray(im.convert('RGB'), dtype=np.uint16)
s = a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2]
Image.fromarray(((s + 2) >> 2).astype(np.uint8), 'RGB').save(out, 'JPEG', qtables=im.quantization, subsampling=2, optimize=False)
"#;
    python(script, &[a.to_string_lossy().into_owned(), b.to_string_lossy().into_owned()]);
    std::fs::read(&b).unwrap()
}

/// `file` without its APPn and COM segments.
fn strip_app(file: &[u8]) -> Vec<u8> {
    let parsed = parse_jpeg(file).unwrap();
    let mut out = file[..2].to_vec();
    let mut pos = 2;
    for s in &parsed.segments[1..] {
        if s.offset < pos || s.marker == 0xD9 {
            continue;
        }
        let end = s.offset + 2 + s.length;
        if !(0xE0..=0xEF).contains(&s.marker) && s.marker != 0xFE {
            out.extend_from_slice(&file[s.offset..end]);
        }
        pos = end;
        if s.marker == 0xDA {
            break;
        }
    }
    out.extend_from_slice(&file[parsed.ecs_range.start..parsed.eoi_offset + 2]);
    out
}

#[test]
fn honest_resize_clear_and_zk() {
    let _slot = crate::common::test_slot();
    for (i, (w, h)) in [(64u32, 64u32), (128, 96), (256, 256)].into_iter().enumerate() {
        let file = pillow_jpeg(w, h, 75, 2, 520, 1000);
        let excl = [app1_excl(&file)];
        let excl_arg = format!("{}:{}", excl[0].0, excl[0].1);
        let name = format!("{w}x{h}");
        // Clear mode, through the library.
        let (stmt, public, proof) = prove_edit(&file, &excl, Edit::resize(2)).expect("prove");
        assert_eq!(public.digest, reference_digest(&file, &excl));
        let (params, c) = stmt.setup().unwrap();
        verify_circuit(&c, &public, &proof).expect("honest proof rejected");
        let plan = &c.layout.plan;
        let published = plan.write_jpeg(&params, &public.blocks).expect("write");
        plan.check_file(&published, &params, &public.blocks).expect("file check");
        // The reference pipeline (jpeg-ref: decode, box, encode) gives the same blocks, so the
        // same published file; Pillow's pipeline gives the same file up to its APP0 segment.
        let reference = jpeg_ref::resize::resize_box(&file, 2).expect("reference");
        assert_eq!(public.blocks, reference.blocks, "{name}: output blocks differ from the reference pipeline");
        let ref_file = plan.write_jpeg(&params, &reference.blocks).unwrap();
        assert_eq!(published, ref_file);
        let pillow = pillow_resized(&file, &name);
        assert_eq!(strip_app(&pillow), published, "{name}: published file differs from Pillow's (APP0 removed)");
        let p = EditProof::Clear(proof);
        let v = stmt.verify_published(ProofMode::default(), &public.digest, &published, &p).expect("verify from the file");
        assert_eq!(v.blocks, public.blocks);
        eprintln!(
            "{name}: clear proof {} B verifies; published {} B = reference = Pillow without APP0; {} output blocks",
            p.size(),
            published.len(),
            public.blocks.len()
        );

        // Zero-knowledge mode, through the CLIs, on the first size only: the ZK
        // prover does not depend on the geometry beyond the circuit the clear
        // leg already checks at every size.
        if i > 0 {
            continue;
        }
        let src = tmp(&format!("{name}.zk.jpg"));
        std::fs::write(&src, &file).unwrap();
        let (proof_p, out_p) = (tmp(&format!("{name}.zk.bin")), tmp(&format!("{name}.zk.out.jpg")));
        let (s, p_, e) = (src.to_str().unwrap(), proof_p.to_str().unwrap(), out_p.to_str().unwrap());
        let (ok, stdout, stderr) = run("prove-edit", &[s, "--exclude", &excl_arg, "--resize", "2", "--zk", "--proof-out", p_, "--out", e]);
        assert!(ok, "prove-edit --zk failed: {stdout}\n{stderr}");
        assert!(stdout.contains("(accepted)"));
        assert_eq!(std::fs::read(&out_p).unwrap(), published, "{name}: the zero-knowledge run published another file");
        let stmt_p = format!("{p_}.json");
        let (ok, stdout, stderr) = run("verify-edit", &[p_, &stmt_p, e, "--mode", "zk"]);
        assert!(ok, "verify-edit rejected an honest bundle: {stdout}\n{stderr}");
        eprintln!("{name}: zero-knowledge bundle {} B verified by verify-edit", std::fs::metadata(&proof_p).unwrap().len());
        flock_core::scratch::clear();
    }
}

#[test]
fn honest_resize_partial_mcu_clear_and_zk() {
    let _slot = crate::common::test_slot();
    for (i, (w, h)) in [(48u32, 48u32), (32, 48), (48, 32)].into_iter().enumerate() {
        let file = pillow_jpeg(w, h, 75, 2, 520, 1000);
        let excl = [app1_excl(&file)];
        let excl_arg = format!("{}:{}", excl[0].0, excl[0].1);
        let name = format!("{w}x{h}");
        // Clear mode, through the library.
        let (stmt, public, proof) = prove_edit(&file, &excl, Edit::resize(2)).expect("prove");
        assert_eq!(public.digest, reference_digest(&file, &excl));
        let (params, c) = stmt.setup().unwrap();
        let rp = c.layout.plan.resize.as_ref().unwrap();
        assert_eq!(c.rows(Kind::FdctY), 4 * rp.out_mcus(), "{name}: expected 4 FdctY rows per output MCU");
        assert_eq!(c.rows(Kind::FdctCb), 2 * rp.out_mcus(), "{name}: expected 2 FdctCb rows per output MCU");
        verify_circuit(&c, &public, &proof).expect("honest proof rejected");
        let plan = &c.layout.plan;
        let published = plan.write_jpeg(&params, &public.blocks).expect("write");
        plan.check_file(&published, &params, &public.blocks).expect("file check");

        let reference = jpeg_ref::resize::resize_box(&file, 2).expect("reference");
        assert_eq!(public.blocks, reference.blocks, "{name}: output blocks differ from the reference pipeline");
        let ref_file = jpeg_ref::resize::resize_jpeg(&file, 2).expect("reference jpeg");
        assert_eq!(published, ref_file, "{name}: published file differs from resize_jpeg");
        let pillow = pillow_resized(&file, &name);
        assert_eq!(strip_app(&pillow), published, "{name}: published file differs from Pillow's (APP0 removed)");
        let p = EditProof::Clear(proof);
        let v = stmt.verify_published(ProofMode::default(), &public.digest, &published, &p).expect("verify from the file");
        assert_eq!(v.blocks, public.blocks);
        let rep = c.report();
        let fy = rep.rows.iter().find(|r| r.kind == Kind::FdctY).unwrap();
        let fc = rep.rows.iter().find(|r| r.kind == Kind::FdctCb).unwrap();
        assert!(fy.k_log <= 15 && fc.k_log <= 15, "{name}: expected per-block FDCT gates at k_log <= 15");
        eprintln!(
            "{name}: clear proof {} B verifies; published {} B = reference = Pillow without APP0; {} output blocks (fdct-y {} [bits={}, k_log={}, cons={}], fdct-cb {} [bits={}, k_log={}, cons={}])",
            p.size(),
            published.len(),
            public.blocks.len(),
            c.rows(Kind::FdctY),
            fy.useful_bits,
            fy.k_log,
            fy.constraints,
            c.rows(Kind::FdctCb),
            fc.useful_bits,
            fc.k_log,
            fc.constraints,
        );

        // Zero-knowledge mode, through the CLIs, on the first size only: the ZK
        // prover does not depend on the geometry beyond the circuit the clear
        // leg already checks at every size.
        if i > 0 {
            continue;
        }
        let src = tmp(&format!("{name}.zk.jpg"));
        std::fs::write(&src, &file).unwrap();
        let (proof_p, out_p) = (tmp(&format!("{name}.zk.bin")), tmp(&format!("{name}.zk.out.jpg")));
        let (s, p_, e) = (src.to_str().unwrap(), proof_p.to_str().unwrap(), out_p.to_str().unwrap());
        let (ok, stdout, stderr) =
            run("prove-edit", &[s, "--exclude", &excl_arg, "--resize", "2", "--zk", "--proof-out", p_, "--out", e]);
        assert!(ok, "prove-edit --zk failed: {stdout}\n{stderr}");
        assert!(stdout.contains("(accepted)"));
        assert_eq!(std::fs::read(&out_p).unwrap(), published, "{name}: the zero-knowledge run published another file");
        let stmt_p = format!("{p_}.json");
        let (ok, stdout, stderr) = run("verify-edit", &[p_, &stmt_p, e, "--mode", "zk"]);
        assert!(ok, "verify-edit rejected an honest bundle: {stdout}\n{stderr}");
        eprintln!("{name}: zero-knowledge bundle {} B verified by verify-edit", std::fs::metadata(&proof_p).unwrap().len());
        flock_core::scratch::clear();
    }
}

fn verify_circuit(c: &JpegCircuit, public: &EditPublic, proof: &JpegProof) -> Result<(), String> {
    let seg = c.public_segment(&public.digest, &public.blocks)?;
    c.verify_segment(&seg, proof).map_err(|e| format!("proof rejected: {e:?}"))
}

fn verdict(_stmt: &EditStatement, c: &JpegCircuit, public: &EditPublic, proof: Option<JpegProof>) -> &'static str {
    match proof {
        None => "prover",
        Some(p) => match verify_circuit(c, public, &p) {
            Err(_) => "verifier",
            Ok(()) => panic!("a false statement was accepted"),
        },
    }
}

fn prove_wit(c: &JpegCircuit, wit: &Witness, public: &EditPublic) -> Option<JpegProof> {
    let w = catch_unwind(AssertUnwindSafe(|| c.run(wit))).ok()?;
    let seg = c.public_segment(&public.digest, &public.blocks).ok()?;
    catch_unwind(AssertUnwindSafe(|| c.prove_witness(&w, &seg))).ok()
}

/// Prove tampered rows; `None` if the prover (the packer's walk of a gate) rejects them.
fn prove_rows(c: &JpegCircuit, rows: &[SlotRows], public: &EditPublic) -> Option<JpegProof> {
    let seg = c.public_segment(&public.digest, &public.blocks).ok()?;
    catch_unwind(AssertUnwindSafe(|| c.prove_rows(rows, &seg))).ok()
}

/// Row `r` of `kind` in `rows`, input word `name`.
fn row_word<'a>(c: &JpegCircuit, rows: &'a mut [SlotRows], kind: Kind, r: usize, name: &str) -> &'a mut F128 {
    let (s, j) = c.locate(kind, r);
    let i = c.input_index(kind, name);
    let SlotRows::Bool(v) = &mut rows[s] else { unreachable!() };
    &mut v[j][i]
}

fn xor(w: &mut F128, bit: usize) {
    let v = (w.lo as u128 | (w.hi as u128) << 64) ^ (1u128 << bit);
    *w = F128::new(v as u64, (v >> 64) as u64);
}

fn set_bits(w: &mut F128, at: usize, n: usize, val: u64) {
    let mut v = w.lo as u128 | (w.hi as u128) << 64;
    v &= !(((1u128 << n) - 1) << at);
    v |= (val as u128) << at;
    *w = F128::new(v as u64, (v >> 64) as u64);
}

/// Flip the sign of the first nonzero AC coefficient of MCU `m`, with the window of its token
/// adapted so that the entropy circuit holds.
fn flip_ac_sign(wit: &mut Witness, m: usize) {
    use circuits_entropy::token::{WIN_BITS, WIN_WORDS, coef_bit};
    let (b, k) = (0..6).flat_map(|b| (1..64).map(move |k| (b, k))).find(|&(b, k)| wit.blocks[m * 6 + b][k] != 0).unwrap();
    let v = wit.blocks[m * 6 + b][k];
    let size = 16 - v.unsigned_abs().leading_zeros() as usize;
    wit.blocks[m * 6 + b][k] = -v;
    let at = 6 * 128 * b + coef_bit(k);
    wit.coef[m][at / 128] ^= 1u128 << (at % 128);
    let w = 128 * WIN_WORDS * b + WIN_BITS * k;
    for p in 0..size {
        wit.win[m][(w + p) / 128] ^= 1u128 << ((w + p) % 128);
    }
}

#[test]
fn resize_negatives() {
    let _slot = crate::common::test_slot();
    crate::common::quiet_panics();
    let file = pillow_jpeg(64, 64, 75, 2, 520, 37);
    let excl = [app1_excl(&file)];
    let excl_arg = format!("{}:{}", excl[0].0, excl[0].1);
    let (stmt, public, proof) = prove_edit(&file, &excl, Edit::resize(2)).expect("prove");
    let (params, c) = stmt.setup().unwrap();
    verify_circuit(&c, &public, &proof).expect("honest proof");
    let honest = Witness::new(&file, &c.layout).unwrap();
    let parsed = parse_jpeg(&file).unwrap();
    let blocks = decode_ecs(&file, &parsed).unwrap().blocks;
    let honest_rows = c.slot_rows(&c.run(&honest));
    let mut report: Vec<(String, &'static str)> = Vec::new();
    let mut rejected = |name: &str, by: &'static str| report.push((name.to_string(), by));

    // 1. One source coefficient changed in the file: another digest; that file's proof does not
    //    verify against the original digest (with its own or the original output).
    {
        let mut b2 = blocks.clone();
        let (g, k) = (0..b2.len()).flat_map(|g| (1..64).map(move |k| (g, k))).find(|&(g, k)| b2[g][k] != 0).unwrap();
        b2[g][k] += 1;
        let f2 = reencode_with_blocks(&file, &b2);
        let (_, p2, proof2) = prove_edit(&f2, &excl, Edit::resize(2)).expect("the changed file proves its own digest");
        assert_ne!(p2.digest, public.digest);
        for blocks in [&p2.blocks, &public.blocks] {
            let forged = EditPublic { digest: public.digest, blocks: blocks.clone() };
            assert!(verify_circuit(&c, &forged, &proof2).is_err(), "changed file accepted against the original digest");
        }
        rejected("source coefficient changed in the file", "digest");
    }
    // 2. The same change in the witness only (window adapted, output recomputed): the hidden
    //    stream does not encode it.
    {
        let mut wit = honest.clone();
        flip_ac_sign(&mut wit, 5);
        wit.refresh_resize(&c.layout).unwrap();
        let p = EditPublic { digest: public.digest, blocks: wit.published_blocks(&c.layout) };
        rejected("source coefficient changed in the witness, output recomputed", verdict(&stmt, &c, &p, prove_wit(&c, &wit, &p)));
    }
    // 3. One output coefficient off by one in either direction: against the honest proof, in a
    //    prover's witness, in the encode row itself, and in the published file.
    for d in [1i16, -1] {
        for (blk, z) in [(0usize, 0usize), (4, 1), (23, 5)] {
            let mut p = public.clone();
            p.blocks[blk][z] += d;
            assert!(verify_circuit(&c, &p, &proof).is_err(), "off-by-one output accepted");
            let mut wit = honest.clone();
            wit.out_blocks[blk][z] += d;
            assert!(prove_wit(&c, &wit, &p).is_none(), "the prover's native accepted an off-by-one output");
            let mut rows = honest_rows.clone();
            let (om, b) = (blk / 6, blk % 6);
            let at = circuits_pixel::quant::coef_bit(z);
            let mag = (p.blocks[blk][z].unsigned_abs()) as u64;
            let (kind, row) = if b < 4 { (Kind::FdctY, 4 * om + b) } else { (Kind::FdctCb, 2 * om + (b - 4)) };
            let wname = format!("in_{}", 4 + at / 128);
            let wd = row_word(&c, &mut rows, kind, row, &wname);
            // Rewrite sign and magnitude (they may straddle a word boundary only for slots that
            // start near bit 128 multiples; the chosen slots do not).
            assert!(at % 128 + if z == 0 { 12 } else { 11 } <= 128);
            set_bits(wd, at % 128, 1, (p.blocks[blk][z] < 0) as u64);
            set_bits(wd, at % 128 + 1, if z == 0 { 11 } else { 10 }, mag);
            assert!(prove_rows(&c, &rows, &p).is_none(), "the FDCT row accepted an off-by-one output");
            let f = c.layout.plan.write_jpeg(&params, &p.blocks).unwrap();
            assert!(stmt.verify_published(ProofMode::default(), &public.digest, &f, &EditProof::Clear(proof.clone())).is_err());
        }
        let s = if d > 0 { "+1" } else { "-1" };
        rejected(&format!("output coefficient {s} (public blocks / published file)"), "verifier");
        rejected(&format!("output coefficient {s} (prover's witness)"), "prover (encode native)");
        rejected(&format!("output coefficient {s} (encode row)"), "prover (encode circuit)");
    }
    // 4. Dequantized values out of range. A crafted file whose luma DC table entry is 255: the
    //    witness is refused (not decoded); the circuit for its header builds.
    {
        let mut f = file.clone();
        let dqt = parsed.segments.iter().find(|s| s.marker == 0xDB).unwrap();
        assert_eq!(f[dqt.offset + 4] & 0xF0, 0);
        f[dqt.offset + 5] = 255;
        let e = prove_edit(&f, &excl, Edit::resize(2)).expect_err("out-of-range file proved");
        assert!(e.contains("outside"), "{e}");
        rejected("crafted DQT: luma DC entry 255", "prover (range check)");
        // Its statement sets up: the circuit is the one for that header.
        let h = PublicHeader::from_file(&f, &excl).unwrap();
        EditStatement { header: h, edit: Edit::resize(2), nu: None }.setup().expect("setup");
    }
    // A crafted file whose quantized AC coefficient is just above floor(2047 / Q).
    {
        let tables = jpeg_ref::resize::component_tables(&parsed).unwrap();
        let z = (1..64).find(|&z| tables[0][z] >= 3).unwrap();
        let mut b2 = blocks.clone();
        b2[0][z] = (2047 / tables[0][z] + 1) as i16;
        let f = reencode_with_blocks(&file, &b2);
        let e = prove_edit(&f, &excl, Edit::resize(2)).expect_err("out-of-range coefficient proved");
        assert!(e.contains("outside"), "{e}");
        rejected("crafted ECS: AC coefficient Q*c > 2047", "prover (range check)");
        // The reference decoder refuses it too.
        assert!(matches!(jpeg_ref::resize::resize_box(&f, 2), Err(jpeg_ref::JpegError::DequantRange { .. })));
    }
    // The range check in the circuit: a dequantization row whose coefficient word holds an
    // out-of-range magnitude (the MCU row unchanged) is refused by the row's own constraints.
    {
        let tables = jpeg_ref::resize::component_tables(&parsed).unwrap();
        let z = (1..64).find(|&z| tables[0][z] >= 3).unwrap();
        let at = circuits_pixel::quant::coef_bit(z);
        let mut rows = honest_rows.clone();
        let wd = row_word(&c, &mut rows, Kind::DqY1, 3, &format!("in_{}", at / 128));
        set_bits(wd, (at + 1) % 128, 10, (2047 / tables[0][z] + 1) as u64);
        assert!(at % 128 + 11 <= 128);
        assert!(prove_rows(&c, &rows, &public).is_none(), "an out-of-range coefficient passed the dequantization row");
        rejected("dequantization row with an out-of-range coefficient", "prover (dequant circuit)");
    }
    // 5. A wrong neighbour sample: the top halo of an MCU in the second MCU row (a vertical
    //    neighbour 4 MCUs back), and the replicated top halo of MCU 0 at the image border.
    for (name, m, word) in [("wrong neighbour sample at an MCU border", 5usize, 20usize), ("wrong replicated sample at the image border", 0, 20), ("wrong corner sample (Cr bottom-right)", 6, 39)] {
        let mut rows = honest_rows.clone();
        xor(row_word(&c, &mut rows, Kind::Pixel, m, &format!("in_{word}")), 3);
        rejected(name, verdict(&stmt, &c, &public, prove_rows(&c, &rows, &public)));
    }
    // An IDCT output changed in a pixel row's luma input (the dequantization row unchanged).
    {
        let mut rows = honest_rows.clone();
        xor(row_word(&c, &mut rows, Kind::Pixel, 9, "in_2"), 77);
        rejected("luma sample changed in the pixel row only", verdict(&stmt, &c, &public, prove_rows(&c, &rows, &public)));
    }
    // 6. A wrong public quantization table (the statement's DQT payload changed).
    {
        let mut h = stmt.header.clone();
        let dqt = h.segments.iter_mut().find(|s| s.marker == 0xDB).unwrap();
        dqt.payload.as_mut().unwrap()[10] += 1;
        let other = EditStatement { header: h, edit: Edit::resize(2), nu: None };
        let r = match catch_unwind(AssertUnwindSafe(|| other.verify(&public, &proof))) {
            Ok(Err(_)) => "verifier",
            Ok(Ok(())) => panic!("a wrong quantization table was accepted"),
            Err(_) => panic!("the verifier panicked on another table"),
        };
        rejected("wrong public quantization table", r);
    }
    // 7. A tampered zero-knowledge bundle, and a published file with another coefficient.
    {
        let src = tmp("neg.zk.jpg");
        std::fs::write(&src, &file).unwrap();
        let (proof_p, out_p) = (tmp("neg.zk.bin"), tmp("neg.zk.out.jpg"));
        let (s, p_, e) = (src.to_str().unwrap(), proof_p.to_str().unwrap(), out_p.to_str().unwrap());
        let (ok, so, se) = run("prove-edit", &[s, "--exclude", &excl_arg, "--resize", "2", "--zk", "--proof-out", p_, "--out", e]);
        assert!(ok, "{so}\n{se}");
        let stmt_p = format!("{p_}.json");
        assert!(run("verify-edit", &[p_, &stmt_p, e, "--mode", "zk"]).0);
        let bundle = std::fs::read(&proof_p).unwrap();
        for at in [0usize, 9, bundle.len() / 3, bundle.len() / 2, bundle.len() - 1] {
            let mut b = bundle.clone();
            b[at] ^= 0x04;
            let bad = tmp("neg.zk.bad.bin");
            std::fs::write(&bad, &b).unwrap();
            assert!(!run("verify-edit", &[bad.to_str().unwrap(), &stmt_p, e, "--mode", "zk"]).0, "tampered bundle (byte {at}) accepted");
        }
        rejected("tampered zero-knowledge bundle (5 byte flips)", "verify-edit");
        let mut blocks = public.blocks.clone();
        blocks[7][3] += 1;
        let f = c.layout.plan.write_jpeg(&params, &blocks).unwrap();
        let badf = tmp("neg.zk.badout.jpg");
        std::fs::write(&badf, &f).unwrap();
        assert!(!run("verify-edit", &[p_, &stmt_p, badf.to_str().unwrap(), "--mode", "zk"]).0);
        rejected("zero-knowledge: published file with another coefficient", "verify-edit");
    }
    // 8. The edit's preconditions.
    {
        let check = |f: &[u8], e: Edit| -> bool {
            let h = PublicHeader::from_file(f, &[]).unwrap();
            EditStatement { header: h, edit: e, nu: None }.setup().is_err()
        };
        assert!(!check(&pillow_jpeg(48, 64, 75, 2, 0, 0), Edit::resize(2)), "48x64 rejected");
        assert!(!check(&pillow_jpeg(40, 64, 75, 2, 0, 0), Edit::resize(2)), "40x64 rejected");
        assert!(check(&pillow_jpeg(41, 64, 75, 2, 0, 0), Edit::resize(2)), "41x64 accepted");
        assert!(check(&pillow_jpeg(64, 41, 75, 2, 0, 0), Edit::resize(2)), "64x41 accepted");
        assert!(check(&pillow_jpeg(64, 56, 75, 1, 0, 0), Edit::resize(2)), "4:2:2 with 7 MCU rows accepted");
        assert!(!check(&pillow_jpeg(64, 64, 75, 0, 0, 0), Edit::resize(2)), "4:4:4 64x64 rejected");
        assert!(check(&pillow_jpeg(64, 41, 75, 0, 0, 0), Edit::resize(2)), "4:4:4 64x41 accepted");
        assert!(check(&file, Edit::resize(3)), "factor 3 accepted");
        let mut e = Edit::resize(2);
        e.grayscale = true;
        assert!(check(&file, e), "resize with grayscale accepted");
        let (ok, _, _) = run("prove-edit", &[tmp("neg.zk.jpg").to_str().unwrap(), "--resize", "2", "--grayscale"]);
        assert!(!ok, "prove-edit accepted --resize with --grayscale");
        rejected("41x64, 64x41, 4:2:2 64x56, 4:4:4 64x41, factor 3, resize with grayscale", "setup / CLI");
    }
    for (name, by) in &report {
        eprintln!("  {name:<62} rejected by {by}");
    }
    flock_core::scratch::clear();
}

#[test]
fn resize_partial_mcu_replicated_sample_negative() {
    let _slot = crate::common::test_slot();
    crate::common::quiet_panics();
    let file = pillow_jpeg(48, 48, 75, 2, 520, 37);
    let excl = [app1_excl(&file)];
    let (stmt, public, proof) = prove_edit(&file, &excl, Edit::resize(2)).expect("prove 48x48");
    let (_, c) = stmt.setup().unwrap();
    assert_eq!((c.rows(Kind::Pixel), c.rows(Kind::PixelEdge)), (6, 3));
    assert_eq!((c.rows(Kind::FdctY), c.rows(Kind::FdctCb), c.rows(Kind::FdctCr)), (16, 8, 0));
    verify_circuit(&c, &public, &proof).expect("honest 48x48 proof");
    let honest = Witness::new(&file, &c.layout).unwrap();
    let honest_rows = c.slot_rows(&c.run(&honest));
    let tables = c.layout.plan.resize.as_ref().unwrap().tables;

    let read_u128 = |w: F128| -> u128 { w.lo as u128 | (w.hi as u128) << 64 };
    let write_u128 = |w: &mut F128, v: u128| *w = F128::new(v as u64, (v >> 64) as u64);

    // 1. Alter a replicated right-edge chroma sample in FdctCb row 2 (MCU (1,0) Cb, Q01 = Cb_right
    //    at in_1) without changing the public output blocks: rejected.
    {
        let mut rows = honest_rows.clone();
        xor(row_word(&c, &mut rows, Kind::FdctCb, 2, "in_1"), 7);
        let by = verdict(&stmt, &c, &public, prove_rows(&c, &rows, &public));
        eprintln!("  replicated right-edge sample altered (output unchanged): rejected by {by}");
    }

    // 2. Adaptive forgery on a replicated right-edge sample: alter Q01 in FdctCb row 2 (MCU (1,0)
    //    Cb) AND recompute output block 10 so FdctCb's internal FDCT + quantization constraints
    //    hold. The copy constraint tying Q01 to PixelEdge row 0's Cb_right rejects at the verifier.
    {
        let mut rows = honest_rows.clone();
        xor(row_word(&c, &mut rows, Kind::FdctCb, 2, "in_1"), 7);
        let quads: Vec<u128> =
            (0..4).map(|i| read_u128(*row_word(&c, &mut rows, Kind::FdctCb, 2, &format!("in_{i}")))).collect();
        let forged_blk = circuits_pixel::resize::fdct_quant_c_block(&quads, true, &tables[1]);
        for (w, cw) in verbatim_jpeg::witness::coef_words(&forged_blk).into_iter().enumerate() {
            write_u128(row_word(&c, &mut rows, Kind::FdctCb, 2, &format!("in_{}", 4 + w)), cw);
        }
        let mut forged_pub = public.clone();
        forged_pub.blocks[10] = forged_blk;
        let forged_proof = prove_rows(&c, &rows, &forged_pub);
        assert!(forged_proof.is_some(), "FdctCb internal check rejected consistent recomputed block");
        assert_eq!(verdict(&stmt, &c, &forged_pub, forged_proof), "verifier");
        eprintln!("  replicated right-edge sample altered (output recomputed): rejected by verifier (copy constraint)");
    }

    // 3. Adaptive forgery on a replicated bottom-edge sample: alter row 3 of Q00 (byte 12 of in_0,
    //    replicated into rows 4..8 when has_bottom = 0) in FdctCb row 4 (MCU (0,1) Cb) AND
    //    recompute output block 16. The copy constraint tying Q00 to Pixel(0,2) rejects at the verifier.
    {
        let mut rows = honest_rows.clone();
        xor(row_word(&c, &mut rows, Kind::FdctCb, 4, "in_0"), 12 * 8 + 7);
        let quads: Vec<u128> =
            (0..4).map(|i| read_u128(*row_word(&c, &mut rows, Kind::FdctCb, 4, &format!("in_{i}")))).collect();
        let forged_blk = circuits_pixel::resize::fdct_quant_c_block(&quads, false, &tables[1]);
        for (w, cw) in verbatim_jpeg::witness::coef_words(&forged_blk).into_iter().enumerate() {
            write_u128(row_word(&c, &mut rows, Kind::FdctCb, 4, &format!("in_{}", 4 + w)), cw);
        }
        let mut forged_pub = public.clone();
        forged_pub.blocks[16] = forged_blk;
        let forged_proof = prove_rows(&c, &rows, &forged_pub);
        assert!(forged_proof.is_some(), "FdctCb internal check rejected consistent recomputed block");
        assert_eq!(verdict(&stmt, &c, &forged_pub, forged_proof), "verifier");
        eprintln!("  replicated bottom-edge sample altered (output recomputed): rejected by verifier (copy constraint)");
    }

    // 4. Alter a dummy luma block (Y01 of MCU (1,0), block 7, FdctY row 5): DC mismatch with Y00
    //    or nonzero AC is rejected by FdctY's dummy-block constraint.
    for (label, slot, delta) in [("dummy luma DC +1", 0usize, 1i16), ("dummy luma AC +1", 1usize, 1i16)] {
        let mut rows = honest_rows.clone();
        let mut forged_pub = public.clone();
        forged_pub.blocks[7][slot] += delta;
        for (w, cw) in verbatim_jpeg::witness::coef_words(&forged_pub.blocks[7]).into_iter().enumerate() {
            write_u128(row_word(&c, &mut rows, Kind::FdctY, 5, &format!("in_{}", 4 + w)), cw);
        }
        assert!(verify_circuit(&c, &forged_pub, &proof).is_err());
        assert!(prove_rows(&c, &rows, &forged_pub).is_none(), "{label} passed FdctY");
        eprintln!("  {label}: rejected by prover (fdct-y circuit) and verifier");
    }

    // 5. Selector mutations on FdctY (in_10) and FdctCb (in_10).
    {
        let mut rows = honest_rows.clone();
        xor(row_word(&c, &mut rows, Kind::FdctY, 5, "in_10"), 1);
        assert!(prove_rows(&c, &rows, &public).is_none(), "invalid FdctY selector accepted");

        let mut rows = honest_rows.clone();
        xor(row_word(&c, &mut rows, Kind::FdctCb, 4, "in_10"), 1);
        assert!(prove_rows(&c, &rows, &public).is_none(), "invalid FdctCb selector accepted");

        // Valid-but-wrong FdctCb selector: flip row 4 has_bottom from 0 to 1 and recompute block 16.
        let mut rows = honest_rows.clone();
        write_u128(row_word(&c, &mut rows, Kind::FdctCb, 4, "in_10"), 1);
        let quads: Vec<u128> =
            (0..4).map(|i| read_u128(*row_word(&c, &mut rows, Kind::FdctCb, 4, &format!("in_{i}")))).collect();
        let forged_blk = circuits_pixel::resize::fdct_quant_c_block(&quads, true, &tables[1]);
        for (w, cw) in verbatim_jpeg::witness::coef_words(&forged_blk).into_iter().enumerate() {
            write_u128(row_word(&c, &mut rows, Kind::FdctCb, 4, &format!("in_{}", 4 + w)), cw);
        }
        let mut forged_pub = public.clone();
        forged_pub.blocks[16] = forged_blk;
        let p = prove_rows(&c, &rows, &forged_pub);
        assert!(p.is_some(), "consistent wrong FdctCb selector should pass R1CS");
        assert_eq!(verdict(&stmt, &c, &forged_pub, p), "verifier");
        eprintln!("  selector mutations on FdctY and FdctCb: rejected");
    }

    flock_core::scratch::clear();
}

#[test]
fn honest_resize_any_even_clear_and_zk() {
    let _slot = crate::common::test_slot();
    for (i, (w, h)) in [(40u32, 24u32), (24, 40), (56, 72)].into_iter().enumerate() {
        let file = pillow_jpeg(w, h, 75, 2, 520, 1000);
        let excl = [app1_excl(&file)];
        let excl_arg = format!("{}:{}", excl[0].0, excl[0].1);
        let name = format!("{w}x{h}");

        // Clear mode, through the library.
        let (stmt, public, proof) = prove_edit(&file, &excl, Edit::resize(2)).expect("prove");
        assert_eq!(public.digest, reference_digest(&file, &excl));
        let (params, c) = stmt.setup().unwrap();
        let rp = c.layout.plan.resize.as_ref().unwrap();
        assert!(c.rows(Kind::PixelEdge) > 0, "{name}: expected partial source MCU rows");
        assert_eq!(c.rows(Kind::FdctY), 4 * rp.out_mcus(), "{name}: expected 4 FdctY rows per output MCU");
        assert_eq!(c.rows(Kind::FdctCb), 2 * rp.out_mcus(), "{name}: expected 2 FdctCb rows per output MCU");
        verify_circuit(&c, &public, &proof).expect("honest proof rejected");
        let plan = &c.layout.plan;
        let published = plan.write_jpeg(&params, &public.blocks).expect("write");
        plan.check_file(&published, &params, &public.blocks).expect("file check");

        let reference = jpeg_ref::resize::resize_box(&file, 2).expect("reference");
        assert_eq!(public.blocks, reference.blocks, "{name}: output blocks differ from the reference pipeline");
        let ref_file = jpeg_ref::resize::resize_jpeg(&file, 2).expect("reference jpeg");
        assert_eq!(published, ref_file, "{name}: published file differs from resize_jpeg");
        let pillow = pillow_resized(&file, &name);
        assert_eq!(strip_app(&pillow), published, "{name}: published file differs from Pillow's (APP0 removed)");
        let p = EditProof::Clear(proof);
        let v = stmt.verify_published(ProofMode::default(), &public.digest, &published, &p).expect("verify from the file");
        assert_eq!(v.blocks, public.blocks);

        let rep = c.report();
        let pe = rep.rows.iter().find(|r| r.kind == Kind::PixelEdge).unwrap();
        let fy = rep.rows.iter().find(|r| r.kind == Kind::FdctY).unwrap();
        let fc = rep.rows.iter().find(|r| r.kind == Kind::FdctCb).unwrap();
        assert!(fy.k_log <= 15 && fc.k_log <= 15, "{name}: expected per-block FDCT gates at k_log <= 15");
        eprintln!(
            "{name}: clear proof {} B verifies; published {} B = reference = Pillow without APP0; src MCUs {} full + {} partial [bits={}, k_log={}, cons={}]; fdct-y {} [bits={}, k_log={}, cons={}]; fdct-cb {} [bits={}, k_log={}, cons={}]",
            p.size(),
            published.len(),
            c.rows(Kind::Pixel),
            c.rows(Kind::PixelEdge),
            pe.useful_bits,
            pe.k_log,
            pe.constraints,
            c.rows(Kind::FdctY),
            fy.useful_bits,
            fy.k_log,
            fy.constraints,
            c.rows(Kind::FdctCb),
            fc.useful_bits,
            fc.k_log,
            fc.constraints,
        );

        // Zero-knowledge mode, through the CLIs, on the first size only: the ZK
        // prover does not depend on the geometry beyond the circuit the clear
        // leg already checks at every size.
        if i > 0 {
            continue;
        }
        let src = tmp(&format!("{name}.zk.jpg"));
        std::fs::write(&src, &file).unwrap();
        let (proof_p, out_p) = (tmp(&format!("{name}.zk.bin")), tmp(&format!("{name}.zk.out.jpg")));
        let (s, p_, e) = (src.to_str().unwrap(), proof_p.to_str().unwrap(), out_p.to_str().unwrap());
        let (ok, stdout, stderr) =
            run("prove-edit", &[s, "--exclude", &excl_arg, "--resize", "2", "--zk", "--proof-out", p_, "--out", e]);
        assert!(ok, "prove-edit --zk failed: {stdout}\n{stderr}");
        assert!(stdout.contains("(accepted)"));
        assert_eq!(std::fs::read(&out_p).unwrap(), published, "{name}: the zero-knowledge run published another file");
        let stmt_p = format!("{p_}.json");
        let (ok, stdout, stderr) = run("verify-edit", &[p_, &stmt_p, e, "--mode", "zk"]);
        assert!(ok, "verify-edit rejected an honest bundle: {stdout}\n{stderr}");
        eprintln!("{name}: zero-knowledge bundle {} B verified by verify-edit", std::fs::metadata(&proof_p).unwrap().len());
        flock_core::scratch::clear();
    }
}

/// Assemble a baseline 4:2:0 Annex-K JPEG from explicit quantization tables and quantized blocks.
fn build_420_jpeg(w: u16, h: u16, tables: &[[u16; 64]; 3], blocks: &[[i16; 64]]) -> Vec<u8> {
    use jpeg_ref::parse::{
        ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
        ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
        ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS,
    };
    let mut hdr = vec![0xFF, 0xD8];
    for (id, tbl) in tables.iter().enumerate() {
        hdr.extend([0xFF, 0xDB, 0x00, 67, id as u8]);
        hdr.extend(tbl.iter().map(|&v| v as u8));
    }
    hdr.extend([0xFF, 0xC0, 0x00, 17, 8]);
    hdr.extend(h.to_be_bytes());
    hdr.extend(w.to_be_bytes());
    hdr.extend([3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 2]);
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
    let parsed = parse_jpeg(&skel).unwrap();
    let enc = encode_tokens(blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
    hdr.extend(restuff_ecs(&enc.bytes, &[]));
    hdr.extend([0xFF, 0xD9]);
    hdr
}

/// Zig-zag quantized block for Q = 1 whose `dequantize_and_idct` is identically zero on all
/// 64 samples.
fn zero_q1_block() -> [i16; 64] {
    let mut c = [0i16; 64];
    c[0] = -1024;
    assert_eq!(jpeg_ref::idct::dequantize_and_idct(&c, &[1u16; 64]), [0u8; 64]);
    c
}

/// Zig-zag quantized block for Q = 1 whose `dequantize_and_idct` equals `val` at `idx` and
/// exact `0` at every other position `i != idx`.
fn impulse_q1_block(idx: usize, val: u8) -> [i16; 64] {
    let q1 = [1u16; 64];
    let mut want = [0u8; 64];
    want[idx] = val;
    for dc_bias in [8i16, 16, 24, 32] {
        for amp_off in -4i32..=8 {
            let mut target = [0u8; 64];
            target[idx] = (val as i32 + amp_off).clamp(0, 255) as u8;
            let mut c = jpeg_ref::fdct::fdct_and_quantize(&target, &q1);
            c[0] = (c[0] - dc_bias).max(-2047);
            if jpeg_ref::idct::dequantize_and_idct(&c, &q1) == want {
                return c;
            }
        }
    }
    panic!("impulse_q1_block({idx}, {val}) did not find an exact Q=1 block");
}

/// Run `prove_rows` and capture either the proof or the exact panic message(s) from R1CS packing
/// (including worker-thread panics forwarded through `flock-parallel`).
fn prove_rows_result(c: &JpegCircuit, rows: &[SlotRows], public: &EditPublic) -> Result<JpegProof, String> {
    let seg = c.public_segment(&public.digest, &public.blocks)?;
    // Tests run concurrently: one capture at a time, so no other capture clears this
    // one's log. Panics of other tests may add messages; the callers only test for
    // the messages they expect.
    static CAPTURE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _capture = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    if let Ok(mut log) = crate::common::CAPTURED_PANICS.lock() {
        log.clear();
    }
    catch_unwind(AssertUnwindSafe(|| c.prove_rows(rows, &seg))).map_err(|payload| {
        let mut msgs: Vec<String> = crate::common::CAPTURED_PANICS.lock().map(|g| g.clone()).unwrap_or_default();
        if let Some(s) = payload.downcast_ref::<String>() {
            msgs.push(s.clone());
        } else if let Some(s) = payload.downcast_ref::<&str>() {
            msgs.push((*s).to_string());
        }
        msgs.join(" | ")
    })
}

fn read_u128(w: F128) -> u128 {
    w.lo as u128 | (w.hi as u128) << 64
}

fn write_u128(w: &mut F128, v: u128) {
    *w = F128::new(v as u64, (v >> 64) as u64);
}

#[test]
fn resize_cache_separates_fnv1a_colliding_tables_end_to_end() {
    let _slot = crate::common::test_slot();
    const P1: [u16; 9] = [37, 132, 76, 1, 35, 199, 53, 1, 179];
    const P2: [u16; 9] = [37, 1, 66, 118, 79, 1, 209, 215, 163];
    let mut t1 = [[16u16; 64], [17u16; 64], [17u16; 64]];
    let mut t2 = [[16u16; 64], [17u16; 64], [17u16; 64]];
    t1[0][..9].copy_from_slice(&P1);
    t2[0][..9].copy_from_slice(&P2);

    let fnv = |t: &[[u16; 64]; 3]| -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in t.iter().flatten() {
            h = (h ^ *v as u64).wrapping_mul(0x100_0000_01b3);
        }
        h
    };
    assert_ne!(t1, t2);
    assert_eq!(fnv(&t1), fnv(&t2));

    let img_data: Vec<u8> = (0..32 * 32 * 3)
        .map(|i| ((i * 29 + (i / 3) * 13 + 47) % 256) as u8)
        .collect();
    let img = jpeg_ref::RgbImage { width: 32, height: 32, data: img_data };
    let b1 = jpeg_ref::encode::encode_rgb_blocks_tables(&img, jpeg_ref::parse::Sampling::Yuv420, &t1[0], &t1[1], &t1[2]);
    let b2 = jpeg_ref::encode::encode_rgb_blocks_tables(&img, jpeg_ref::parse::Sampling::Yuv420, &t2[0], &t2[1], &t2[2]);
    let f1 = build_420_jpeg(32, 32, &t1, &b1);
    let f2 = build_420_jpeg(32, 32, &t2, &b2);

    // Prove and verify f1 first (warming the process-wide lowered gate cache for t1).
    let (stmt1, pub1, proof1) = prove_edit(&f1, &[], Edit::resize(2)).expect("prove f1");
    let (_, c1) = stmt1.setup().expect("setup f1");
    stmt1.verify(&pub1, &proof1).expect("verify f1");

    // Now set up and verify f2 in the same process at the same nu.
    let (stmt2, pub2, proof2) = prove_edit(&f2, &[], Edit::resize(2)).expect("prove f2");
    assert_eq!(stmt1.nu, stmt2.nu);
    let (_, c2) = stmt2.setup().expect("setup f2");
    assert_ne!(
        c1.shape().registry.digest(),
        c2.shape().registry.digest(),
        "FNV-1a colliding tables produced identical circuit registry digests"
    );
    assert_ne!(pub1.blocks, pub2.blocks, "colliding tables should produce distinct resize outputs");
    assert_eq!(pub2.blocks, jpeg_ref::resize::resize_box(&f2, 2).unwrap().blocks);
    stmt2.verify(&pub2, &proof2).expect("verify f2");
    assert!(stmt2.verify(&pub1, &proof1).is_err(), "f1 proof accepted under colliding table f2");
    assert!(stmt1.verify(&pub2, &proof2).is_err(), "f2 proof accepted under colliding table f1");
    flock_core::scratch::clear();
}

#[test]
fn resize_any_even_padding_and_true_edge_negatives() {
    let _slot = crate::common::test_slot();
    use circuits_pixel::resize::{
        fdct_quant_c_block, fdct_quant_y_block, pixel_edge_mode, pixel_edge_native,
    };

    crate::common::quiet_panics();
    // 42x38 Q = 1 baseline 4:2:0 source (3x3 source MCUs; 21x19 output = 2x2 output MCUs):
    // - Pixel rows (4): (0,0), (1,0), (0,1), (1,1)
    // - PixelEdge rows (5):
    //     row 0 = MCU 2 (2,0) 10x16 (cw=5, ch=8): Y01 cols 2..8 & Cb/Cr cols 5..8 are intra-word padding
    //     row 1 = MCU 5 (2,1) 10x16 (cw=5, ch=8)
    //     row 2 = MCU 6 (0,2) 16x6  (cw=8, ch=3): Cb/Cr row 3 sits in bytes 8..16 of wired word in_17/in_29
    //     row 3 = MCU 7 (1,2) 16x6  (cw=8, ch=3)
    //     row 4 = MCU 8 (2,2) 10x6  (cw=5, ch=3)
    // - FdctY rows (16 = 4 per output MCU, with 1-bit is_dummy selector at in_10):
    //     MCU 0 (0,0): rows 0..4 valid
    //     MCU 1 (1,0): row 4 (Y00) valid, row 5 (Y01) dummy, row 6 (Y10) valid, row 7 (Y11) dummy
    //     MCU 2 (0,1): row 8 (Y00) valid, row 9 (Y01) valid, row 10 (Y10) dummy, row 11 (Y11) dummy
    //     MCU 3 (1,1): row 12 (Y00) valid, rows 13..16 dummy
    // - FdctCb rows (8 = 2 per output MCU, shared Cb/Cr with has_bottom selector at in_10):
    //     MCU 0 (0,0): rows 0, 1 (has_bottom = 1)
    //     MCU 1 (1,0): rows 2, 3 (has_bottom = 1, Q01/Q11 from PixelEdge Cb_right/Cr_right)
    //     MCU 2 (0,1): rows 4, 5 (has_bottom = 0)
    //     MCU 3 (1,1): rows 6, 7 (has_bottom = 0)
    let q1 = [[1u16; 64]; 3];
    // Textured base blocks across the 3x3 MCUs, with the four targeted border blocks set to
    // exact all-zero Q=1 blocks so single-bit 0x00 -> 0x80 impulses perturb exactly one sample
    // in the committed Dq -> PixelEdge witness without disturbing any other byte.
    let mut base_blocks: Vec<[i16; 64]> = (0..9 * 6)
        .map(|g| {
            let (m, blk) = (g / 6, g % 6);
            let px: [u8; 64] = std::array::from_fn(|i| {
                if blk < 4 {
                    (((m * 31 + blk * 17 + i * 7) % 160) + 48) as u8
                } else {
                    (((m * 19 + blk * 11 + i * 5) % 80) + 88) as u8
                }
            });
            jpeg_ref::fdct::fdct_and_quantize(&px, &q1[0])
        })
        .collect();
    // Anchor the four blocks where single-bit true-edge and intra-word padding impulses live:
    // MCU 2 (2,0): Y01 (blk 1), Cb (blk 4), Cr (blk 5); MCU 6 (0,2): Y00 (blk 0), Cb (blk 4), Cr (blk 5).
    for (m, blk) in [(2usize, 1usize), (2, 4), (2, 5), (6, 0), (6, 4), (6, 5)] {
        base_blocks[m * 6 + blk] = zero_q1_block();
    }

    let file_base = build_420_jpeg(42, 38, &q1, &base_blocks);
    let (stmt, public, proof) = prove_edit(&file_base, &[], Edit::resize(2)).expect("prove 42x38 base");
    let (_, c) = stmt.setup().unwrap();
    assert_eq!((c.rows(Kind::Pixel), c.rows(Kind::PixelEdge)), (4, 5));
    assert_eq!((c.rows(Kind::FdctY), c.rows(Kind::FdctCb), c.rows(Kind::FdctCr)), (16, 8, 0));
    verify_circuit(&c, &public, &proof).expect("honest 42x38 proof");
    assert_eq!(public.blocks, jpeg_ref::resize::resize_box(&file_base, 2).unwrap().blocks);
    let honest = Witness::new(&file_base, &c.layout).unwrap();
    let honest_rows = c.slot_rows(&c.run(&honest));

    // 1. Padding invariance (real intra-word single-bit padding in committed Q=1 JPEG + unwired
    //    slot words):
    //    Alter intra-word luma padding (Y01 col 2 in wired word in_4 of MCU 2), intra-word
    //    horizontal chroma padding (Cb/Cr col 5 in wired words in_16/in_28 of MCU 2), and
    //    intra-word vertical chroma padding (Cb/Cr row 3 in bytes 8..16 of wired words
    //    in_17/in_29 of MCU 6). Every valid sample remains bit-identical.
    {
        let mut pad_blocks = base_blocks.clone();
        pad_blocks[2 * 6 + 1] = impulse_q1_block(2, 0x80); // Y01 (col=2, row=0): intra-word luma padding in in_4
        pad_blocks[2 * 6 + 4] = impulse_q1_block(5, 0x80); // Cb (col=5, row=0): intra-word horizontal padding in in_16
        pad_blocks[2 * 6 + 5] = impulse_q1_block(5, 0x80); // Cr (col=5, row=0): intra-word horizontal padding in in_28
        pad_blocks[6 * 6 + 4] = impulse_q1_block(3 * 8, 0x80); // Cb (col=0, row=3): intra-word vertical padding in in_17 bytes 8..16
        pad_blocks[6 * 6 + 5] = impulse_q1_block(3 * 8, 0x80); // Cr (col=0, row=3): intra-word vertical padding in in_29 bytes 8..16
        let file_pad = build_420_jpeg(42, 38, &q1, &pad_blocks);
        let (stmt_pad, pub_pad, proof_pad) = prove_edit(&file_pad, &[], Edit::resize(2)).expect("prove 42x38 pad");
        assert_ne!(pub_pad.digest, public.digest);
        assert_eq!(pub_pad.blocks, public.blocks, "intra-word source padding altered published blocks");
        stmt_pad.verify(&pub_pad, &proof_pad).expect("padded source must verify");

        // Confirm each single-bit intra-word padding mutation entered PixelEdge's committed witness.
        let (_, c_pad) = stmt_pad.setup().unwrap();
        let pad_rows = c_pad.slot_rows(&c_pad.run(&Witness::new(&file_pad, &c_pad.layout).unwrap()));
        let mut h_copy = honest_rows.clone();
        let mut p_copy = pad_rows;
        for (pe_row, word) in [(0usize, "in_4"), (0, "in_16"), (0, "in_28"), (2, "in_17"), (2, "in_29")] {
            let w0 = read_u128(*row_word(&c, &mut h_copy, Kind::PixelEdge, pe_row, word));
            let w1 = read_u128(*row_word(&c_pad, &mut p_copy, Kind::PixelEdge, pe_row, word));
            assert_eq!((w0 ^ w1).count_ones(), 1, "expected 1-bit intra-word padding diff in PixelEdge row {pe_row} {word}");
        }
        eprintln!("  intra-word luma/chroma 1-bit padding altered in committed 42x38 JPEG (output unchanged): verified");

        // Unwired whole-word padding inputs on PixelEdge must also leave the proof valid.
        let mut rows = honest_rows.clone();
        set_bits(row_word(&c, &mut rows, Kind::PixelEdge, 0, "in_23"), 0, 64, 0xDEAD_BEEF_CAFE_BABE);
        set_bits(row_word(&c, &mut rows, Kind::PixelEdge, 2, "in_3"), 0, 64, 0xA5A5_5A5A_C3C3_3C3C);
        set_bits(row_word(&c, &mut rows, Kind::PixelEdge, 2, "in_18"), 0, 64, 0x1234_5678_9ABC_DEF0);
        set_bits(row_word(&c, &mut rows, Kind::PixelEdge, 2, "in_21"), 0, 64, 0xFEDC_BA98_7654_3210);
        let p = prove_rows_result(&c, &rows, &public).expect("prover must accept altered unwired padding words");
        verify_circuit(&c, &public, &p).expect("verifier must accept altered unwired padding words");
        eprintln!("  unwired PixelEdge padding words altered in slot witness (output unchanged): verified");
    }

    // 2. True-edge single-bit sensitivity through the R1CS constraint system (not Dq copy
    //    constraints and not a native Witness pre-check):
    //    Each variant is a valid 42x38 Q=1 JPEG whose committed Dq outputs match `file_base` on
    //    every single pixel except ONE single bit (0x00 -> 0x80) of ONE true border sample of a
    //    partial source MCU. Every wire up to FdctY/FdctCb is consistent; pairing with
    //    `file_base`'s unchanged output blocks must fail inside `jpeg.fdct_y_edge` or
    //    `jpeg.fdct_c_edge`'s R1CS constraints.
    for (label, mcu, blk, px_idx, pe_row, pe_word, out_om) in [
        ("true right-edge luma (41,0) 1-bit flip", 2usize, 1usize, 1usize, 0usize, "in_4", 1usize),
        ("true right-edge Cb (20,0) 1-bit flip", 2, 4, 4, 0, "in_16", 1),
        ("true bottom-edge luma (0,37) 1-bit flip", 6, 0, 5 * 8, 2, "in_2", 2),
        ("true bottom-edge Cb (0,18) 1-bit flip", 6, 4, 2 * 8, 2, "in_17", 2),
    ] {
        let mut edge_blocks = base_blocks.clone();
        edge_blocks[mcu * 6 + blk] = impulse_q1_block(px_idx, 0x80);
        let file_edge = build_420_jpeg(42, 38, &q1, &edge_blocks);
        let hdr_edge = PublicHeader::from_file(&file_edge, &[]).unwrap();
        let stmt_edge = EditStatement { header: hdr_edge, edit: Edit::resize(2), nu: stmt.nu };
        let (_, c_edge) = stmt_edge.setup().unwrap();
        let wit_edge = Witness::new(&file_edge, &c_edge.layout).unwrap();
        assert_ne!(
            wit_edge.out_blocks[6 * out_om..6 * (out_om + 1)],
            public.blocks[6 * out_om..6 * (out_om + 1)],
            "{label}: true edge flip did not affect output blocks"
        );
        let mut rows_edge = c_edge.slot_rows(&c_edge.run(&wit_edge));

        // Verify exactly one bit changed in the targeted PixelEdge word and zero bits elsewhere.
        let mut h_copy = honest_rows.clone();
        let w_base = read_u128(*row_word(&c, &mut h_copy, Kind::PixelEdge, pe_row, pe_word));
        let w_edge = read_u128(*row_word(&c_edge, &mut rows_edge, Kind::PixelEdge, pe_row, pe_word));
        assert_eq!((w_base ^ w_edge).count_ones(), 1, "{label}: expected single-bit diff in {pe_word}");

        // Overwrite FdctY and FdctCb public output coefficient words with `file_base`'s unchanged output.
        for b in 0..4 {
            for (w, cw) in verbatim_jpeg::witness::coef_words(&public.blocks[6 * out_om + b]).into_iter().enumerate() {
                write_u128(row_word(&c_edge, &mut rows_edge, Kind::FdctY, 4 * out_om + b, &format!("in_{}", 4 + w)), cw);
            }
        }
        for c_idx in 0..2 {
            for (w, cw) in verbatim_jpeg::witness::coef_words(&public.blocks[6 * out_om + 4 + c_idx]).into_iter().enumerate() {
                write_u128(row_word(&c_edge, &mut rows_edge, Kind::FdctCb, 2 * out_om + c_idx, &format!("in_{}", 4 + w)), cw);
            }
        }
        let forged_pub = EditPublic { digest: wit_edge.digest, blocks: public.blocks.clone() };
        let err = prove_rows_result(&c_edge, &rows_edge, &forged_pub)
            .err()
            .unwrap_or_else(|| panic!("{label}: unchanged output accepted"));
        assert!(
            (err.contains("jpeg.fdct_y_edge") || err.contains("jpeg.fdct_c_edge")) && err.contains("constraints reject"),
            "{label}: expected R1CS rejection from fdct_y_edge/fdct_c_edge, got: {err}"
        );
        eprintln!("  {label} (committed witness, output unchanged): rejected by FDCT R1CS");
    }

    // 3. Negative tests on `FdctY` (`fdct_quant_y_gate`) and `FdctCb` (`fdct_quant_c_gate`):
    // 3a. Altered replicated edge sample (naive R1CS rejection and adaptive copy-constraint rejection).
    {
        // Replicated right-edge luma pixel (7,0) in FdctY row 4 (MCU 1, Y00, byte 7 of in_0).
        let mut rows = honest_rows.clone();
        xor(row_word(&c, &mut rows, Kind::FdctY, 4, "in_0"), 7 * 8 + 7);
        let err = prove_rows_result(&c, &rows, &public)
            .err()
            .unwrap_or_else(|| panic!("replicated right-edge luma (naive): accepted"));
        assert!(err.contains("jpeg.fdct_y_edge") && err.contains("constraints reject"), "{err}");

        let y_words: Vec<u128> =
            (0..4).map(|i| read_u128(*row_word(&c, &mut rows, Kind::FdctY, 4, &format!("in_{i}")))).collect();
        let forged_y00 = fdct_quant_y_block(&y_words, &q1[0]);
        assert_ne!(forged_y00, public.blocks[6]);
        let y00_cw = verbatim_jpeg::witness::coef_words(&forged_y00);
        for (w, &cw) in y00_cw.iter().enumerate() {
            write_u128(row_word(&c, &mut rows, Kind::FdctY, 4, &format!("in_{}", 4 + w)), cw);
        }
        // Keep dummy Y01 (row 5) consistent with Y00's new DC so FdctY R1CS holds everywhere.
        let mut forged_y01 = [0i16; 64];
        forged_y01[0] = forged_y00[0];
        write_u128(row_word(&c, &mut rows, Kind::FdctY, 5, "in_0"), y00_cw[0]);
        for (w, cw) in verbatim_jpeg::witness::coef_words(&forged_y01).into_iter().enumerate() {
            write_u128(row_word(&c, &mut rows, Kind::FdctY, 5, &format!("in_{}", 4 + w)), cw);
        }
        let mut forged_pub = public.clone();
        forged_pub.blocks[6] = forged_y00;
        forged_pub.blocks[7] = forged_y01;
        let forged_proof = prove_rows_result(&c, &rows, &forged_pub)
            .expect("FdctY R1CS should accept consistent recomputed block");
        assert!(verify_circuit(&c, &forged_pub, &forged_proof).is_err(), "adaptive luma forgery accepted");
        eprintln!("  replicated right-edge luma in FdctY row 4: naive -> fdct_y_edge R1CS; adaptive -> verifier (copy constraint)");
    }
    {
        // Replicated bottom-edge chroma row 3 col 0 in FdctCb row 4 (MCU 2, Cb, byte 12 of in_0).
        let mut rows = honest_rows.clone();
        xor(row_word(&c, &mut rows, Kind::FdctCb, 4, "in_0"), 12 * 8 + 7);
        let err = prove_rows_result(&c, &rows, &public)
            .err()
            .unwrap_or_else(|| panic!("replicated bottom-edge chroma (naive): accepted"));
        assert!(err.contains("jpeg.fdct_c_edge") && err.contains("constraints reject"), "{err}");

        let quads: Vec<u128> =
            (0..4).map(|i| read_u128(*row_word(&c, &mut rows, Kind::FdctCb, 4, &format!("in_{i}")))).collect();
        let forged_cb = fdct_quant_c_block(&quads, false, &q1[1]);
        assert_ne!(forged_cb, public.blocks[16]);
        for (w, cw) in verbatim_jpeg::witness::coef_words(&forged_cb).into_iter().enumerate() {
            write_u128(row_word(&c, &mut rows, Kind::FdctCb, 4, &format!("in_{}", 4 + w)), cw);
        }
        let mut forged_pub = public.clone();
        forged_pub.blocks[16] = forged_cb;
        let forged_proof = prove_rows_result(&c, &rows, &forged_pub)
            .expect("FdctCb R1CS should accept consistent recomputed block");
        assert!(verify_circuit(&c, &forged_pub, &forged_proof).is_err(), "adaptive chroma forgery accepted");
        eprintln!("  replicated bottom-edge chroma in FdctCb row 4: naive -> fdct_c_edge R1CS; adaptive -> verifier (copy constraint)");
    }

    // 3b. Altered dummy-block coefficients across all three dummy positions (Y01, Y10, Y11): DC +1,
    //     AC +1, and intra-word -0 sign flip.
    for (label, out_om, blk, slot, delta) in [
        ("dummy Y01 DC +1 (MCU 1)", 1usize, 1usize, 0usize, 1i16),
        ("dummy Y01 AC +1 (MCU 1)", 1, 1, 1, 1),
        ("dummy Y10 DC +1 (MCU 2)", 2, 2, 0, 1),
        ("dummy Y10 AC +1 (MCU 2)", 2, 2, 1, 1),
        ("dummy Y11 DC +1 (MCU 3)", 3, 3, 0, 1),
        ("dummy Y11 AC +1 (MCU 3)", 3, 3, 1, 1),
    ] {
        let mut rows = honest_rows.clone();
        let mut forged_pub = public.clone();
        let g = 6 * out_om + blk;
        forged_pub.blocks[g][slot] += delta;
        for (w, cw) in verbatim_jpeg::witness::coef_words(&forged_pub.blocks[g]).into_iter().enumerate() {
            write_u128(row_word(&c, &mut rows, Kind::FdctY, 4 * out_om + blk, &format!("in_{}", 4 + w)), cw);
        }
        assert!(verify_circuit(&c, &forged_pub, &proof).is_err());
        let err = prove_rows_result(&c, &rows, &forged_pub)
            .err()
            .unwrap_or_else(|| panic!("{label}: accepted by FdctY"));
        assert!(
            err.contains("jpeg.fdct_y_edge") && err.contains("constraints reject"),
            "{label}: unexpected error {err}"
        );
        eprintln!("  {label}: rejected by fdct_y_edge R1CS and verifier");
    }
    // Intra-word single-bit -0 sign flip on dummy Y01 AC slot 1 (FdctY row 5) and on a zero AC
    // slot of valid Y00 (FdctY row 4).
    {
        let mut rows = honest_rows.clone();
        let at = circuits_pixel::quant::coef_bit(1);
        xor(row_word(&c, &mut rows, Kind::FdctY, 5, &format!("in_{}", 4 + at / 128)), at % 128);
        let err = prove_rows_result(&c, &rows, &public).expect_err("dummy -0 accepted");
        assert!(err.contains("jpeg.fdct_y_edge") && err.contains("constraints reject"), "{err}");

        if let Some(z0) = (1..64).find(|&z| public.blocks[6][z] == 0) {
            let mut rows = honest_rows.clone();
            let at = circuits_pixel::quant::coef_bit(z0);
            xor(row_word(&c, &mut rows, Kind::FdctY, 4, &format!("in_{}", 4 + at / 128)), at % 128);
            let err = prove_rows_result(&c, &rows, &public).expect_err("valid -0 accepted");
            assert!(err.contains("jpeg.fdct_y_edge") && err.contains("constraints reject"), "{err}");
        }
        eprintln!("  intra-word -0 sign flip in FdctY (dummy & valid): rejected by fdct_y_edge R1CS");
    }

    // 3c. Altered selector words on FdctY (in_10), FdctCb (in_10), and PixelEdge (in_40):
    //     - invalid selector words rejected by each gate's R1CS selector constraint;
    //     - valid-but-wrong selector word with consistently recomputed outputs rejected by verifier.
    {
        let mut rows = honest_rows.clone();
        xor(row_word(&c, &mut rows, Kind::FdctY, 5, "in_10"), 1);
        let err = prove_rows_result(&c, &rows, &public).expect_err("FdctY nonzero upper selector bit accepted");
        assert!(err.contains("jpeg.fdct_y_edge") && err.contains("constraints reject"), "{err}");

        let mut rows = honest_rows.clone();
        xor(row_word(&c, &mut rows, Kind::FdctCb, 4, "in_10"), 1);
        let err = prove_rows_result(&c, &rows, &public).expect_err("FdctCb nonzero upper selector bit accepted");
        assert!(err.contains("jpeg.fdct_c_edge") && err.contains("constraints reject"), "{err}");
        eprintln!("  FdctY / FdctCb invalid selector upper bits: rejected by R1CS");
    }
    {
        // Valid-but-wrong FdctCb selector: change row 4 (MCU 2, Cb) has_bottom from 0 to 1 and
        // recompute block 16 so FdctCb R1CS holds; fixed public input binding rejects at verifier.
        let mut rows = honest_rows.clone();
        write_u128(row_word(&c, &mut rows, Kind::FdctCb, 4, "in_10"), 1);
        let quads: Vec<u128> =
            (0..4).map(|i| read_u128(*row_word(&c, &mut rows, Kind::FdctCb, 4, &format!("in_{i}")))).collect();
        let forged_cb = fdct_quant_c_block(&quads, true, &q1[1]);
        for (w, cw) in verbatim_jpeg::witness::coef_words(&forged_cb).into_iter().enumerate() {
            write_u128(row_word(&c, &mut rows, Kind::FdctCb, 4, &format!("in_{}", 4 + w)), cw);
        }
        let mut forged_pub = public.clone();
        forged_pub.blocks[16] = forged_cb;
        let p = prove_rows_result(&c, &rows, &forged_pub).expect("consistent wrong selector should pass gate R1CS");
        assert!(verify_circuit(&c, &forged_pub, &p).is_err(), "wrong FdctCb selector accepted by verifier");
        eprintln!("  FdctCb valid-but-wrong selector (has_bottom 0 -> 1, output recomputed): rejected by verifier");
    }
    for (label, pe_row, bit) in [
        ("PixelEdge non-thermometer keep_x", 0usize, 6usize),
        ("PixelEdge replicate with cw>2", 0, 14),
        ("PixelEdge nonzero upper bit 15", 0, 15),
    ] {
        let mut rows = honest_rows.clone();
        xor(row_word(&c, &mut rows, Kind::PixelEdge, pe_row, "in_40"), bit);
        let err = prove_rows_result(&c, &rows, &public)
            .err()
            .unwrap_or_else(|| panic!("{label}: accepted"));
        assert!(
            err.contains("jpeg.pixel_edge") && err.contains("constraints reject"),
            "{label}: unexpected error {err}"
        );
        eprintln!("  {label}: rejected by pixel_edge R1CS");
    }
    {
        // Valid-but-wrong PixelEdge selector: change row 0 from (5,8) to (4,8), propagate its
        // 8-word output into FdctY (row 4) and FdctCb (rows 2, 3), and recompute output MCU 1's
        // blocks (Y00, dummy Y01, Cb, Cr) so every gate's R1CS holds; fixed public input binding
        // on in_40 rejects at verifier.
        let mut rows = honest_rows.clone();
        write_u128(row_word(&c, &mut rows, Kind::PixelEdge, 0, "in_40"), pixel_edge_mode(4, 8, false));
        let pe_inp: Vec<u128> =
            (0..41).map(|i| read_u128(*row_word(&c, &mut rows, Kind::PixelEdge, 0, &format!("in_{i}")))).collect();
        let new_tile = pixel_edge_native(&pe_inp).unwrap();
        let mut forged_pub = public.clone();

        // Update Y00 (FdctY row 4) and chained dummy Y01 (FdctY row 5).
        for (w, &tw) in new_tile[..4].iter().enumerate() {
            write_u128(row_word(&c, &mut rows, Kind::FdctY, 4, &format!("in_{w}")), tw);
        }
        let forged_y00 = fdct_quant_y_block(&new_tile[..4], &q1[0]);
        let y00_cw = verbatim_jpeg::witness::coef_words(&forged_y00);
        for (w, &cw) in y00_cw.iter().enumerate() {
            write_u128(row_word(&c, &mut rows, Kind::FdctY, 4, &format!("in_{}", 4 + w)), cw);
        }
        forged_pub.blocks[6] = forged_y00;
        let mut forged_y01 = [0i16; 64];
        forged_y01[0] = forged_y00[0];
        write_u128(row_word(&c, &mut rows, Kind::FdctY, 5, "in_0"), y00_cw[0]);
        for (w, cw) in verbatim_jpeg::witness::coef_words(&forged_y01).into_iter().enumerate() {
            write_u128(row_word(&c, &mut rows, Kind::FdctY, 5, &format!("in_{}", 4 + w)), cw);
        }
        forged_pub.blocks[7] = forged_y01;

        // Update Cb (FdctCb row 2, block 10) and Cr (FdctCb row 3, block 11).
        for (c_idx, (fc_row, blk_idx)) in [(2usize, 10usize), (3usize, 11usize)].into_iter().enumerate() {
            write_u128(row_word(&c, &mut rows, Kind::FdctCb, fc_row, "in_0"), new_tile[4 + c_idx]);
            write_u128(row_word(&c, &mut rows, Kind::FdctCb, fc_row, "in_1"), new_tile[6 + c_idx]);
            let quads: Vec<u128> = (0..4)
                .map(|i| read_u128(*row_word(&c, &mut rows, Kind::FdctCb, fc_row, &format!("in_{i}"))))
                .collect();
            let forged_c = fdct_quant_c_block(&quads, true, &q1[1 + c_idx]);
            for (w, cw) in verbatim_jpeg::witness::coef_words(&forged_c).into_iter().enumerate() {
                write_u128(row_word(&c, &mut rows, Kind::FdctCb, fc_row, &format!("in_{}", 4 + w)), cw);
            }
            forged_pub.blocks[blk_idx] = forged_c;
        }

        let p = prove_rows_result(&c, &rows, &forged_pub).expect("consistent wrong PixelEdge selector should pass R1CS");
        assert!(verify_circuit(&c, &forged_pub, &p).is_err(), "wrong PixelEdge selector accepted by verifier");
        eprintln!("  PixelEdge valid-but-wrong selector (5,8 -> 4,8, tile+output recomputed): rejected by verifier");
    }

    // 4. Odd dimensions are refused with a clear rule error.
    for (ow, oh) in [(41u32, 24u32), (40, 25), (37, 53)] {
        let odd = pillow_jpeg(ow, oh, 75, 2, 0, 0);
        let h = PublicHeader::from_file(&odd, &[]).unwrap();
        let err = EditStatement { header: h, edit: Edit::resize(2), nu: None }.setup().err().expect("odd accepted");
        assert!(err.contains("even"), "unexpected odd error: {err}");
    }

    flock_core::scratch::clear();
}
