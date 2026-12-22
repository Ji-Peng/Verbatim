//! Composed pixel-domain edits: a 2x downscale of an MCU-aligned crop window, re-encoding at a
//! new public quality, and the requantization (no downscale) of the whole image or a window.
//!
//! - `honest_crop_resize`: interior, corner and border windows (with partial source MCUs) of
//!   4:2:0 sources; the output equals the reference pipeline (decode the whole source, crop,
//!   2x2 box average, encode) and Pillow's (libjpeg-turbo) pipeline byte for byte, and the
//!   whole-image window gives the whole-image downscale's blocks; one zero-knowledge proof
//!   through the CLIs.
//! - `honest_resize_quality`: whole-image and windowed downscales at IJG qualities 75 and 90
//!   and at explicit tables; the output's DQT carries the new tables and the file equals
//!   Pillow's `quality=Q` output (APP0 removed).
//! - `honest_requantize`: 4:2:0, 4:2:2 and 4:4:4 sources, whole image and window, against the
//!   reference requantization; zero-knowledge through the CLIs.
//! - `compose_negatives`: a statement with another window, other tables or the source's tables,
//!   published files with another coefficient or the source's DQT, a wrong chroma sample from
//!   a neighbour outside the window, an oversize window, and the CLI's flag rules.

use std::panic::{AssertUnwindSafe, catch_unwind};

use flock_field::F128;
use jpeg_ref::entropy::decode_ecs;
use jpeg_ref::parse::parse_jpeg;
use jpeg_ref::resize::{McuWindow, ijg_quality_tables, requantize_window_blocks, resize_window_blocks};
use verbatim_jpeg::circuit::{Kind, SlotRows};
use verbatim_jpeg::{
    CropRect, Edit, EditProof, EditPublic, EditStatement, JpegCircuit, JpegProof, OutputQuant, ProofMode, PublicHeader,
    prove_edit,
};

use crate::common::{app1_excl, fresh_tmp, python, reference_digest, run, tmp};

/// A baseline JPEG from Pillow with an EXIF APP1 segment (`subsampling` 2 = 4:2:0, 1 = 4:2:2,
/// 0 = 4:4:4) and trailing bytes.
fn pillow_src(w: u32, h: u32, quality: u32, subsampling: u32) -> Vec<u8> {
    let out = fresh_tmp(&format!("cmp_{w}x{h}_q{quality}_s{subsampling}.jpg"));
    let script = r#"
import sys, random
from PIL import Image
w, h, q, ss, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
random.seed(11)
img = Image.new('RGB', (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        base = ((x * 5 + y * 3) % 256, (x * x + 2 * y) % 256, (y * 7 + x) % 256)
        n = random.randint(-50, 50) if random.random() < 0.3 else 0
        if (x // 20 + y // 20) % 3 == 0:
            base = (200, 60, 90)
        px[x, y] = tuple(max(0, min(255, c + n)) for c in base)
exif = b'Exif\x00\x00' + bytes(i % 251 for i in range(300))
img.save(out, 'JPEG', quality=q, subsampling=ss, optimize=False, exif=exif)
open(out, 'ab').write(bytes(range(40)))
"#;
    let args = vec![w.to_string(), h.to_string(), quality.to_string(), subsampling.to_string(), out.to_string_lossy().into_owned()];
    python(script, &args);
    std::fs::read(&out).unwrap()
}

/// Pillow's pipeline: libjpeg-turbo decode of the whole source, crop `(x, y, w, h)`, numpy
/// `(a + b + c + d + 2) >> 2`, libjpeg-turbo 4:2:0 encode with the source's tables or at
/// `quality`, `optimize=False`; APP0 removed.
fn pillow_crop_resized(src: &[u8], rect: CropRect, quality: Option<u8>) -> Vec<u8> {
    let (a, b) = (fresh_tmp("cmp_pillow_src.jpg"), fresh_tmp("cmp_pillow_out.jpg"));
    std::fs::write(&a, src).unwrap();
    let script = r#"
import sys
import numpy as np
from PIL import Image
src, out, x, y, w, h, q = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
im = Image.open(src)
a = np.asarray(im.convert('RGB'), dtype=np.uint16)[y:y + h, x:x + w]
s = a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2]
o = Image.fromarray(((s + 2) >> 2).astype(np.uint8), 'RGB')
if q > 0:
    o.save(out, 'JPEG', quality=q, subsampling=2, optimize=False)
else:
    o.save(out, 'JPEG', qtables=im.quantization, subsampling=2, optimize=False)
"#;
    let q = quality.map_or(0, |q| q as u32);
    let args: Vec<String> = [a.to_string_lossy().into_owned(), b.to_string_lossy().into_owned()]
        .into_iter()
        .chain([rect.x, rect.y, rect.w, rect.h].map(|v| v.to_string()))
        .chain([q.to_string()])
        .collect();
    python(script, &args);
    strip_app(&std::fs::read(&b).unwrap())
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

fn verify_circuit(c: &JpegCircuit, public: &EditPublic, proof: &JpegProof) -> Result<(), String> {
    let seg = c.public_segment(&public.digest, &public.blocks)?;
    c.verify_segment(&seg, proof).map_err(|e| format!("proof rejected: {e:?}"))
}

/// Clear proof through the library: verifies, the published file round-trips through
/// `verify_published`. Returns the statement, public values, proof and published file.
fn prove_and_publish(file: &[u8], excl: &[(usize, usize)], edit: Edit) -> (EditStatement, EditPublic, JpegProof, Vec<u8>) {
    let (stmt, public, proof) = prove_edit(file, excl, edit).expect("prove");
    assert_eq!(public.digest, reference_digest(file, excl));
    let (params, c) = stmt.setup().unwrap();
    verify_circuit(&c, &public, &proof).expect("honest proof rejected");
    let plan = &c.layout.plan;
    let published = plan.write_jpeg(&params, &public.blocks).expect("write");
    plan.check_file(&published, &params, &public.blocks).expect("file check");
    let v = stmt
        .verify_published(ProofMode::default(), &public.digest, &published, &EditProof::Clear(proof.clone()))
        .expect("verify from the published file");
    assert_eq!(v.blocks, public.blocks);
    (stmt, public, proof, published)
}

fn rect(x: usize, y: usize, w: usize, h: usize) -> CropRect {
    CropRect { x, y, w, h }
}

/// The zero-knowledge path through `prove-edit` and `verify-edit`; returns the published file.
fn zk_cli(file: &[u8], excl: (usize, usize), name: &str, flags: &[&str]) -> Vec<u8> {
    let src = tmp(&format!("cmp_{name}.zk.jpg"));
    std::fs::write(&src, file).unwrap();
    let (proof_p, out_p) = (tmp(&format!("cmp_{name}.zk.bin")), tmp(&format!("cmp_{name}.zk.out.jpg")));
    let (s, p_, e) = (src.to_str().unwrap(), proof_p.to_str().unwrap(), out_p.to_str().unwrap());
    let excl_arg = format!("{}:{}", excl.0, excl.1);
    let mut args = vec![s, "--exclude", &excl_arg];
    args.extend_from_slice(flags);
    args.extend(["--zk", "--proof-out", p_, "--out", e]);
    let (ok, stdout, stderr) = run("prove-edit", &args);
    assert!(ok, "prove-edit --zk failed: {stdout}\n{stderr}");
    assert!(stdout.contains("(accepted)"));
    let stmt_p = format!("{p_}.json");
    let (ok, stdout, stderr) = run("verify-edit", &[p_, &stmt_p, e, "--mode", "zk"]);
    assert!(ok, "verify-edit rejected an honest bundle: {stdout}\n{stderr}");
    std::fs::read(&out_p).unwrap()
}

#[test]
fn honest_crop_resize() {
    let _slot = crate::common::test_slot();
    // (image, window): interior with an odd number of window MCU rows, the top-left corner, an
    // odd number of window MCU columns, and windows reaching a right / bottom edge off the
    // 16-pixel grid (partial source MCUs).
    let cases: [((u32, u32), CropRect); 6] = [
        ((96, 96), rect(32, 16, 32, 48)),
        ((96, 96), rect(0, 0, 48, 32)),
        ((96, 80), rect(16, 32, 48, 32)),
        ((72, 56), rect(32, 16, 40, 40)),
        ((72, 56), rect(0, 32, 72, 24)),
        ((64, 64), rect(16, 16, 16, 16)),
    ];
    for ((w, h), r) in cases {
        let file = pillow_src(w, h, 80, 2);
        let excl = [app1_excl(&file)];
        let name = format!("{w}x{h} window {},{},{}x{}", r.x, r.y, r.w, r.h);
        let (stmt, public, proof, published) = prove_and_publish(&file, &excl, Edit::resize_window(Some(r), 2, None));
        let parsed = parse_jpeg(&file).unwrap();
        let blocks = decode_ecs(&file, &parsed).unwrap().blocks;
        let reference = resize_window_blocks(&parsed, &blocks, 2, (r.x, r.y, r.w, r.h), None).expect("reference");
        assert_eq!(public.blocks, reference.blocks, "{name}: output blocks differ from the reference pipeline");
        // The reference decodes only the window and its neighbours: the whole decode, cropped,
        // gives the same pixels.
        let full = jpeg_ref::decode(&file).expect("full decode");
        for yy in 0..r.h {
            let row = &full.data[3 * ((r.y + yy) * w as usize + r.x)..3 * ((r.y + yy) * w as usize + r.x + r.w)];
            assert_eq!(row, &reference.source_rgb.data[3 * yy * r.w..3 * (yy + 1) * r.w], "{name}: window row {yy}");
        }
        assert_eq!(pillow_crop_resized(&file, r, None), published, "{name}: published file differs from Pillow's");
        let (_, c) = stmt.setup().unwrap();
        eprintln!(
            "{name}: clear proof {} B; {} output blocks; rows dq-y0 {} dq-cb {} pixel {} pix-edge {} fdct-y {} fdct-cb {} fdct-cr {}",
            EditProof::Clear(proof).size(),
            public.blocks.len(),
            c.rows(Kind::DqY0),
            c.rows(Kind::DqCb),
            c.rows(Kind::Pixel),
            c.rows(Kind::PixelEdge),
            c.rows(Kind::FdctY),
            c.rows(Kind::FdctCb),
            c.rows(Kind::FdctCr)
        );
    }
    // 4:2:2 sources (16x8 MCUs; windows of whole MCUs, multiples of 16 pixels): an interior
    // window with an odd number of MCU columns and a bottom output MCU row of 8 pixels, the
    // whole image, a window spanning the width, and one at quality 85.
    for ((w, h), r, q) in [
        ((96u32, 96u32), rect(32, 16, 48, 48), None),
        ((64, 48), rect(0, 0, 64, 48), None),
        ((96, 64), rect(0, 16, 96, 32), None),
        ((80, 64), rect(16, 8, 32, 32), Some(85u8)),
    ] {
        let file = pillow_src(w, h, 85, 1);
        let excl = [app1_excl(&file)];
        let name = format!("4:2:2 {w}x{h} window {},{},{}x{} quality {q:?}", r.x, r.y, r.w, r.h);
        let edit = Edit::resize_window(Some(r), 2, q.map(OutputQuant::Quality));
        let (_, public, _, published) = prove_and_publish(&file, &excl, edit);
        let parsed = parse_jpeg(&file).unwrap();
        let blocks = decode_ecs(&file, &parsed).unwrap().blocks;
        let t = q.map(|q| {
            let [l, c] = ijg_quality_tables(q).unwrap();
            [l, c, c]
        });
        let reference = resize_window_blocks(&parsed, &blocks, 2, (r.x, r.y, r.w, r.h), t.as_ref()).expect("reference");
        assert_eq!(public.blocks, reference.blocks, "{name}: output blocks differ from the reference pipeline");
        assert_eq!(pillow_crop_resized(&file, r, q), published, "{name}: published file differs from Pillow's");
        eprintln!("{name}: {} output blocks = reference = Pillow", public.blocks.len());
    }
    let file = pillow_src(64, 64, 85, 1);
    let e = prove_edit(&file, &[app1_excl(&file)], Edit::resize_window(Some(rect(0, 8, 64, 40)), 2, None)).unwrap_err();
    assert!(e.contains("multiple-of-16"), "{e}");
    // The whole-image window: the same blocks as the whole-image downscale.
    let file = pillow_src(64, 48, 80, 2);
    let excl = [app1_excl(&file)];
    let (_, whole, _, _) = prove_and_publish(&file, &excl, Edit::resize(2));
    let (_, win, _, _) = prove_and_publish(&file, &excl, Edit::resize_window(Some(rect(0, 0, 64, 48)), 2, None));
    assert_eq!(whole.blocks, win.blocks);
    // Zero knowledge, through the CLIs.
    let file = pillow_src(96, 96, 80, 2);
    let excl = app1_excl(&file);
    let zk = zk_cli(&file, excl, "cropresize", &["--crop", "32,16,32,48", "--resize", "2"]);
    assert_eq!(zk, pillow_crop_resized(&file, rect(32, 16, 32, 48), None));
    flock_core::scratch::clear();
}

#[test]
fn honest_resize_quality() {
    let _slot = crate::common::test_slot();
    let file = pillow_src(96, 64, 92, 2);
    let excl = [app1_excl(&file)];
    let parsed = parse_jpeg(&file).unwrap();
    let blocks = decode_ecs(&file, &parsed).unwrap().blocks;
    let whole = rect(0, 0, 96, 64);
    for (crop, q) in [(None, 75u8), (None, 90), (Some(rect(16, 16, 64, 48)), 75), (Some(rect(48, 32, 48, 32)), 90)] {
        let r = crop.unwrap_or(whole);
        let name = format!("window {},{},{}x{} at quality {q}", r.x, r.y, r.w, r.h);
        let (_, public, _, published) =
            prove_and_publish(&file, &excl, Edit::resize_window(crop, 2, Some(OutputQuant::Quality(q))));
        let [l, c] = ijg_quality_tables(q).unwrap();
        let reference = resize_window_blocks(&parsed, &blocks, 2, (r.x, r.y, r.w, r.h), Some(&[l, c, c])).unwrap();
        assert_eq!(public.blocks, reference.blocks, "{name}: output blocks differ from the reference pipeline");
        let out = parse_jpeg(&published).unwrap();
        assert_eq!(out.dqt[0].as_ref().unwrap().values_zigzag, l, "{name}: luma DQT");
        assert_eq!(out.dqt[1].as_ref().unwrap().values_zigzag, c, "{name}: chroma DQT");
        assert_eq!(pillow_crop_resized(&file, r, Some(q)), published, "{name}: published file differs from Pillow's");
        eprintln!("{name}: {} B published = Pillow quality={q} (APP0 removed)", published.len());
    }
    // Explicit tables (distinct luma and chroma), whole image.
    let luma: Vec<u16> = (0..64).map(|z| 3 + (z as u16 * 7) % 40).collect();
    let chroma: Vec<u16> = (0..64).map(|z| 5 + (z as u16 * 3) % 60).collect();
    let quant = OutputQuant::Tables { luma: luma.clone(), chroma: chroma.clone() };
    let (_, public, _, published) = prove_and_publish(&file, &excl, Edit::resize_window(None, 2, Some(quant)));
    let t = [luma.clone().try_into().unwrap(), chroma.clone().try_into().unwrap(), chroma.try_into().unwrap()];
    let reference = resize_window_blocks(&parsed, &blocks, 2, (0, 0, 96, 64), Some(&t)).unwrap();
    assert_eq!(public.blocks, reference.blocks);
    assert_eq!(parse_jpeg(&published).unwrap().dqt[0].as_ref().unwrap().values_zigzag.to_vec(), luma);
    // Zero knowledge, through the CLIs, on a window at quality 90.
    let excl = app1_excl(&file);
    let zk = zk_cli(&file, excl, "quality", &["--crop", "16,16,64,48", "--resize", "2", "--quality", "90"]);
    assert_eq!(zk, pillow_crop_resized(&file, rect(16, 16, 64, 48), Some(90)));
    flock_core::scratch::clear();
}

#[test]
fn honest_requantize() {
    let _slot = crate::common::test_slot();
    // (image, subsampling, window, quality)
    let cases: [((u32, u32), u32, Option<CropRect>, u8); 6] = [
        ((64, 48), 2, None, 50),
        ((72, 56), 2, Some(rect(16, 16, 56, 40)), 90),
        ((64, 48), 1, None, 60),
        ((64, 48), 1, Some(rect(16, 8, 32, 24)), 85),
        ((40, 24), 0, None, 30),
        ((48, 40), 0, Some(rect(8, 16, 24, 16)), 95),
    ];
    for ((w, h), ss, crop, q) in cases {
        let file = pillow_src(w, h, 93, ss);
        let excl = [app1_excl(&file)];
        let name = format!("{w}x{h} subsampling {ss} {crop:?} quality {q}");
        let (stmt, public, _, published) = prove_and_publish(&file, &excl, Edit::requantize(crop, OutputQuant::Quality(q)));
        let parsed = parse_jpeg(&file).unwrap();
        let blocks = decode_ecs(&file, &parsed).unwrap().blocks;
        let r = crop.unwrap_or(rect(0, 0, w as usize, h as usize));
        let win = McuWindow::of_rect(&parsed, r.x, r.y, r.w, r.h).unwrap();
        let [l, c] = ijg_quality_tables(q).unwrap();
        let reference = requantize_window_blocks(&parsed, &blocks, &win, &[l, c, c]).unwrap();
        assert_eq!(public.blocks, reference, "{name}: output blocks differ from the reference requantization");
        // The published file decodes (Pillow) to the window's size, and its pixels stay close
        // to the source's (a requantization, not another image).
        let out = parse_jpeg(&published).unwrap();
        assert_eq!((out.sof.width as usize, out.sof.height as usize), (r.w, r.h));
        assert_eq!(out.sof.sampling, parsed.sof.sampling);
        let (_, circ) = stmt.setup().unwrap();
        eprintln!("{name}: {} output blocks, {} requantization rows per block position", public.blocks.len(), circ.rows(Kind::DqY0));
    }
    let file = pillow_src(64, 48, 93, 2);
    let excl = app1_excl(&file);
    let zk = zk_cli(&file, excl, "requant", &["--crop", "16,16,32,32", "--requantize", "70"]);
    let (_, _, _, clear) = prove_and_publish(&file, &[excl], Edit::requantize(Some(rect(16, 16, 32, 32)), OutputQuant::Quality(70)));
    assert_eq!(zk, clear);
    flock_core::scratch::clear();
}


fn xor(w: &mut F128, bit: usize) {
    let v = (w.lo as u128 | (w.hi as u128) << 64) ^ (1u128 << bit);
    *w = F128::new(v as u64, (v >> 64) as u64);
}

#[test]
fn compose_negatives() {
    let _slot = crate::common::test_slot();
    crate::common::quiet_panics();
    let file = pillow_src(96, 96, 80, 2);
    let excl = [app1_excl(&file)];
    let win = rect(32, 32, 32, 32);
    let edit = Edit::resize_window(Some(win), 2, Some(OutputQuant::Quality(75)));
    let (stmt, public, proof, published) = prove_and_publish(&file, &excl, edit.clone());
    let p = EditProof::Clear(proof.clone());
    let verify_as = |e: Edit| -> Result<(), String> {
        let other = EditStatement { header: stmt.header.clone(), edit: e, nu: stmt.nu };
        match catch_unwind(AssertUnwindSafe(|| other.verify(&public, &proof))) {
            Ok(r) => r,
            Err(_) => Err("verifier panicked".into()),
        }
    };
    // 1. Another window of the same size (the proof's output blocks are not that window's).
    assert!(verify_as(Edit::resize_window(Some(rect(16, 32, 32, 32)), 2, Some(OutputQuant::Quality(75)))).is_err());
    assert!(verify_as(Edit::resize_window(Some(rect(32, 16, 32, 32)), 2, Some(OutputQuant::Quality(75)))).is_err());
    // 2. Other output tables, or the source's.
    assert!(verify_as(Edit::resize_window(Some(win), 2, Some(OutputQuant::Quality(76)))).is_err());
    assert!(verify_as(Edit::resize_window(Some(win), 2, None)).is_err());
    let mut t = ijg_quality_tables(75).unwrap();
    t[1][7] += 1;
    assert!(verify_as(Edit::resize_window(Some(win), 2, Some(OutputQuant::Tables { luma: t[0].to_vec(), chroma: t[1].to_vec() }))).is_err());
    // 3. Published files: another coefficient; the source's DQT instead of the output's; the
    //    output's tables with the source-table coefficients.
    let (params, c) = stmt.setup().unwrap();
    let plan = &c.layout.plan;
    let mut b2 = public.blocks.clone();
    b2[3][2] += 1;
    let f = plan.write_jpeg(&params, &b2).unwrap();
    assert!(stmt.verify_published(ProofMode::default(), &public.digest, &f, &p).is_err());
    let (_, src_pub, _, src_file) = prove_and_publish(&file, &excl, Edit::resize_window(Some(win), 2, None));
    assert!(stmt.verify_published(ProofMode::default(), &public.digest, &src_file, &p).is_err());
    let f = plan.write_jpeg(&params, &src_pub.blocks).unwrap();
    assert!(stmt.verify_published(ProofMode::default(), &public.digest, &f, &p).is_err());
    assert!(stmt.verify_published(ProofMode::default(), &public.digest, &published, &p).is_ok());
    // 4. A wrong chroma sample from a neighbour outside the window (the pixel row's halo
    //    input, connected to that neighbour's chroma dequantization row): every word of the
    //    eight Cb halo words of the window's first pixel row.
    let honest = verbatim_jpeg::Witness::new(&file, &c.layout).unwrap();
    let rows = c.slot_rows(&c.run(&honest));
    let seg = c.public_segment(&public.digest, &public.blocks).unwrap();
    for halo in 0..8 {
        let mut r2 = rows.clone();
        let (s, j) = c.locate(Kind::Pixel, 0);
        let i = c.input_index(Kind::Pixel, &format!("in_{}", 16 + 4 + halo));
        let SlotRows::Bool(v) = &mut r2[s] else { unreachable!() };
        xor(&mut v[j][i], 5);
        let proved = catch_unwind(AssertUnwindSafe(|| c.prove_rows(&r2, &seg))).ok();
        if let Some(pf) = proved {
            assert!(verify_circuit(&c, &public, &pf).is_err(), "a wrong halo sample {halo} was accepted");
        }
    }
    // 5. The window must be MCU-aligned; no grayscale or redaction. A frame above 65,536 MCUs
    //    (the former cap) plans as a whole-image or windowed pixel-domain edit.
    let check = |f: &[u8], e: Edit| -> Result<(), String> {
        let h = PublicHeader::from_file(f, &[]).unwrap();
        EditStatement { header: h, edit: e, nu: None }.prepare(ProofMode::default()).map(|_| ())
    };
    assert!(check(&file, Edit::resize_window(Some(rect(8, 0, 32, 32)), 2, None)).is_err());
    assert!(check(&file, Edit::resize_window(Some(rect(0, 0, 40, 32)), 2, None)).is_err());
    let mut e = Edit::resize_window(Some(win), 2, None);
    e.redact = vec![win];
    assert!(check(&file, e).is_err());
    assert!(check(&file, Edit::requantize(None, OutputQuant::Quality(0))).is_err());
    assert!(OutputQuant::parse("101").is_err());
    let big = fresh_tmp("cmp_big.jpg");
    python(
        "import sys\nfrom PIL import Image\nImage.new('RGB', (4112, 4112), (90, 120, 30)).save(sys.argv[1], 'JPEG', quality=50, subsampling=2)",
        &[big.to_string_lossy().into_owned()],
    );
    let big = std::fs::read(&big).unwrap();
    check(&big, Edit::resize_window(None, 2, None)).unwrap();
    check(&big, Edit::requantize(None, OutputQuant::Quality(50))).unwrap();
    check(&big, Edit::resize_window(Some(rect(0, 0, 4096, 4096)), 2, None)).unwrap();
    check(&big, Edit::resize_window(Some(rect(16, 0, 4096, 4112)), 2, None)).unwrap();
    // CLI flag rules.
    let src = tmp("cmp_neg.jpg");
    std::fs::write(&src, &file).unwrap();
    let s = src.to_str().unwrap();
    for flags in [&["--quality", "80"][..], &["--resize", "2", "--requantize", "80"], &["--resize", "2", "--quality", "80", "--requantize", "80"], &["--requantize", "0"]] {
        let mut args = vec![s];
        args.extend_from_slice(flags);
        assert!(!run("prove-edit", &args).0, "prove-edit accepted {flags:?}");
    }
    flock_core::scratch::clear();
}
