//! The RGB 2x2 box downscale (`Edit::resize(2)`, default filter) of 4:4:4 sources. Each 2x2
//! group of 8x8 source MCUs (16x16 pixels) gets one pixel row, the counterpart of one 4:2:0
//! source MCU; the output is 4:2:0.
//!
//! - `honest_box444_clear_and_zk`: whole images with width and height `16 k`, `16 k + 8` and
//!   off the 8-pixel grid, an odd number of group columns, and MCU-aligned windows (at an odd
//!   MCU origin, reaching the right and bottom edge, with new output tables); clear proofs through
//!   the library and zero-knowledge proofs through the library and `prove-edit --zk` /
//!   `verify-edit`. The published blocks equal `jpeg_ref::resize` and the published file equals
//!   Pillow's (libjpeg-turbo decode, numpy box filter, libjpeg-turbo encode) without APP0.
//! - `box444_negatives`: tampered output coefficients (verifier, prover, published file),
//!   recomputed FDCT rows fed by forged pixel outputs, a tampered pixel-edge selector, the
//!   cross-filter statements (box against half-scale), a wrong public quantization table, and
//!   odd image and window dimensions.

use std::panic::{AssertUnwindSafe, catch_unwind};

use flock_field::F128;
use jpeg_ref::parse::{Sampling, parse_jpeg};
use verbatim_jpeg::circuit::{Kind, SlotRows};
use verbatim_jpeg::{
    CropRect, Edit, EditProof, EditPublic, EditStatement, JpegCircuit, JpegProof, OutputQuant, ProofMode, PublicHeader,
    ResizeFilter, Witness, prove_edit, prove_edit_zk,
};

use crate::common::{app1_excl, fresh_tmp, python, reference_digest, run};

/// A 4:4:4 baseline JPEG from Pillow with an EXIF APP1 segment and trailing bytes.
fn pillow_444(w: u32, h: u32, quality: u32) -> Vec<u8> {
    let out = fresh_tmp(&format!("b444_{w}x{h}_q{quality}.jpg"));
    let script = r#"
import sys, random
from PIL import Image
w, h, q, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
random.seed(13)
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
img.save(out, 'JPEG', quality=q, subsampling=0, optimize=False, exif=exif)
open(out, 'ab').write(bytes(range(40)))
"#;
    python(script, &[w.to_string(), h.to_string(), quality.to_string(), out.to_string_lossy().into_owned()]);
    let file = std::fs::read(&out).unwrap();
    assert_eq!(parse_jpeg(&file).unwrap().sof.sampling, Sampling::Yuv444);
    file
}

/// Pillow's pipeline: libjpeg-turbo decode of the whole source, crop `rect`, numpy
/// `(a + b + c + d + 2) >> 2`, libjpeg-turbo 4:2:0 encode with the source's tables or at
/// `quality`, `optimize=False`; APPn and COM segments removed.
fn pillow_box(src: &[u8], rect: CropRect, quality: Option<u8>) -> Vec<u8> {
    let (a, b) = (fresh_tmp("b444_pillow_src.jpg"), fresh_tmp("b444_pillow_out.jpg"));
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

fn rect(x: usize, y: usize, w: usize, h: usize) -> CropRect {
    CropRect { x, y, w, h }
}

fn box_window(r: Option<CropRect>, quant: Option<OutputQuant>) -> Edit {
    Edit {
        rotate: None,
        crop: r,
        grayscale: false,
        redact: Vec::new(),
        resize: Some(2),
        resize_filter: ResizeFilter::Box,
        quant,
        tone: None,
    }
}

fn verify_circuit(c: &JpegCircuit, public: &EditPublic, proof: &JpegProof) -> Result<(), String> {
    let seg = c.public_segment(&public.digest, &public.blocks)?;
    c.verify_segment(&seg, proof).map_err(|e| format!("proof rejected: {e:?}"))
}

fn prove_wit(c: &JpegCircuit, wit: &Witness, public: &EditPublic) -> Option<JpegProof> {
    let w = catch_unwind(AssertUnwindSafe(|| c.run(wit))).ok()?;
    let seg = c.public_segment(&public.digest, &public.blocks).ok()?;
    catch_unwind(AssertUnwindSafe(|| c.prove_witness(&w, &seg))).ok()
}

fn prove_rows(c: &JpegCircuit, rows: &[SlotRows], public: &EditPublic) -> Option<JpegProof> {
    let seg = c.public_segment(&public.digest, &public.blocks).ok()?;
    catch_unwind(AssertUnwindSafe(|| c.prove_rows(rows, &seg))).ok()
}

fn row_word<'a>(c: &JpegCircuit, rows: &'a mut [SlotRows], kind: Kind, r: usize, name: &str) -> &'a mut F128 {
    let (s, j) = c.locate(kind, r);
    let i = c.input_index(kind, name);
    let SlotRows::Bool(v) = &mut rows[s] else { unreachable!() };
    &mut v[j][i]
}

fn read_u128(w: F128) -> u128 {
    w.lo as u128 | (w.hi as u128) << 64
}

fn write_u128(w: &mut F128, v: u128) {
    *w = F128::new(v as u64, (v >> 64) as u64);
}


/// The expected `(Pixel, PixelEdge)` row counts of a `win_w x win_h` 4:4:4 box window: the
/// complete 2x2 MCU groups, not counting the rightmost column of an odd number of group
/// columns, take the complete pixel gate.
fn group_rows(win_w: usize, win_h: usize) -> (usize, usize) {
    let (gw, gh) = (win_w.div_ceil(16), win_h.div_ceil(16));
    let full_cols = if gw % 2 == 1 { gw - 1 } else { win_w / 16 };
    let full = full_cols * (win_h / 16);
    (full, gw * gh - full)
}

/// Clear proof through the library: the proof verifies, the published blocks equal the jpeg-ref
/// window resize, the published file equals Pillow's and round-trips through `verify_published`.
fn check_clear(file: &[u8], excl: &[(usize, usize)], r: CropRect, quality: Option<u8>, name: &str) -> Vec<u8> {
    let quant = quality.map(OutputQuant::Quality);
    let whole = r.x == 0 && r.y == 0 && {
        let p = parse_jpeg(file).unwrap();
        (r.w, r.h) == (p.sof.width as usize, p.sof.height as usize)
    };
    let edit = box_window((!whole).then_some(r), quant.clone());
    let (stmt, public, proof) = prove_edit(file, excl, edit).unwrap_or_else(|e| panic!("{name}: prove: {e}"));
    assert_eq!(public.digest, reference_digest(file, excl));
    let (params, c) = stmt.setup().unwrap();
    verify_circuit(&c, &public, &proof).unwrap_or_else(|e| panic!("{name}: honest proof rejected: {e}"));

    let rp = c.layout.plan.resize.as_ref().unwrap();
    assert!(rp.is_box_444(), "{name}: not the 4:4:4 box plan");
    let (full, edge) = group_rows(r.w, r.h);
    assert_eq!((c.rows(Kind::Pixel), c.rows(Kind::PixelEdge)), (full, edge), "{name}: pixel row counts");
    for b in 0..3 {
        assert_eq!(c.rows(Kind::dq(b)), rp.win.count(), "{name}: dq rows of block {b}");
    }
    for b in 3..6 {
        assert_eq!(c.rows(Kind::dq(b)), 0, "{name}: unused dq block {b}");
    }
    let out_mcus = (r.w / 2).div_ceil(16) * (r.h / 2).div_ceil(16);
    assert_eq!(c.rows(Kind::FdctY), 4 * out_mcus, "{name}: FdctY rows");

    let parsed = parse_jpeg(file).unwrap();
    let decoded = jpeg_ref::entropy::decode_ecs(file, &parsed).unwrap();
    let tables = quant.as_ref().map(|q| q.tables().unwrap());
    let reference = jpeg_ref::resize::resize_window_blocks(&parsed, &decoded.blocks, 2, (r.x, r.y, r.w, r.h), tables.as_ref())
        .expect("jpeg-ref window resize");
    assert_eq!(public.blocks, reference.blocks, "{name}: blocks differ from jpeg-ref");
    if whole {
        assert_eq!(jpeg_ref::resize::resize_box(file, 2).unwrap().blocks, public.blocks, "{name}: resize_box differs");
    }

    let plan = &c.layout.plan;
    let published = plan.write_jpeg(&params, &public.blocks).expect("write");
    plan.check_file(&published, &params, &public.blocks).expect("file check");
    let out_parsed = parse_jpeg(&published).unwrap();
    assert_eq!(out_parsed.sof.sampling, Sampling::Yuv420, "{name}: output sampling");
    assert_eq!((out_parsed.sof.width as usize, out_parsed.sof.height as usize), (r.w / 2, r.h / 2));
    assert_eq!(published, pillow_box(file, r, quality), "{name}: published file differs from Pillow's");
    let v = stmt
        .verify_published(ProofMode::default(), &public.digest, &published, &EditProof::Clear(proof))
        .expect("verify from the published file");
    assert_eq!(v.blocks, public.blocks);
    published
}

#[test]
fn honest_box444_clear_and_zk() {
    let _slot = crate::common::test_slot();
    // Whole images: (w, h, ZK through the CLI).
    for (w, h, zk) in [
        (64u32, 64u32, false),
        (40, 24, true),
        (24, 40, false),
        (72, 56, false),
        (48, 48, false),
        (42, 26, false),
        (16, 16, false),
    ] {
        let file = pillow_444(w, h, 75);
        let excl = [app1_excl(&file)];
        let name = format!("b444_{w}x{h}");
        let published = check_clear(&file, &excl, rect(0, 0, w as usize, h as usize), None, &name);
        if zk {
            let src = fresh_tmp(&format!("{name}.zk.jpg"));
            std::fs::write(&src, &file).unwrap();
            let (proof_p, out_p) = (fresh_tmp(&format!("{name}.zk.bin")), fresh_tmp(&format!("{name}.zk.out.jpg")));
            let (s, p_, e) = (src.to_str().unwrap(), proof_p.to_str().unwrap(), out_p.to_str().unwrap());
            let excl_arg = format!("{}:{}", excl[0].0, excl[0].1);
            let (ok, stdout, stderr) =
                run("prove-edit", &[s, "--exclude", &excl_arg, "--resize", "2", "--zk", "--proof-out", p_, "--out", e]);
            assert!(ok, "{name}: prove-edit --resize 2 --zk failed: {stdout}\n{stderr}");
            assert!(stdout.contains("(accepted)"));
            assert_eq!(std::fs::read(&out_p).unwrap(), published, "{name}: ZK published file differs");
            let stmt_p = format!("{p_}.json");
            let (ok, stdout, stderr) = run("verify-edit", &[p_, &stmt_p, e, "--mode", "zk"]);
            assert!(ok && stdout.contains("accepted"), "{name}: verify-edit rejected honest ZK: {stderr}");
            let (ok, _, _) = run("verify-edit", &[p_, &stmt_p, e, "--mode", "zk", "--filter", "halfscale"]);
            assert!(!ok, "{name}: verify-edit --filter halfscale accepted a box bundle");
        }
        flock_core::scratch::clear();
    }

    // Windows: (image, window, output quality, ZK through the library).
    for (w, h, r, q, zk) in [
        (72u32, 56u32, rect(8, 16, 40, 24), None, true),
        (72, 56, rect(16, 8, 32, 32), Some(60u8), false),
        (72, 56, rect(24, 24, 48, 32), None, false),
        (42, 26, rect(8, 8, 34, 18), Some(80), true),
    ] {
        let file = pillow_444(w, h, 75);
        let excl = [app1_excl(&file)];
        let name = format!("b444_{w}x{h}_win{}_{}_{}_{}", r.x, r.y, r.w, r.h);
        let published = check_clear(&file, &excl, r, q, &name);
        if zk {
            let (stmt, public, bundle) =
                prove_edit_zk(&file, &excl, box_window(Some(r), q.map(OutputQuant::Quality))).expect("zk window");
            stmt.verify_published(ProofMode::ZeroKnowledge, &public.digest, &published, &EditProof::Zk(bundle))
                .unwrap_or_else(|e| panic!("{name}: ZK window rejected: {e}"));
        }
        flock_core::scratch::clear();
    }
}

#[test]
fn box444_negatives() {
    let _slot = crate::common::test_slot();
    crate::common::quiet_panics();
    // 40x24: three group columns (the right one 8 pixels wide), two group rows (the bottom one 8
    // pixels high); two output MCUs, the second with a dummy right luma column.
    let file = pillow_444(40, 24, 75);
    let excl = [app1_excl(&file)];
    let edit = Edit::resize(2);
    let (stmt, public, proof) = prove_edit(&file, &excl, edit.clone()).expect("prove 40x24");
    let (params, c) = stmt.setup().unwrap();
    verify_circuit(&c, &public, &proof).expect("honest proof");
    assert_eq!((c.rows(Kind::Pixel), c.rows(Kind::PixelEdge)), group_rows(40, 24));
    let honest_wit = Witness::new(&file, &c.layout).unwrap();
    let honest_rows = c.slot_rows(&c.run(&honest_wit));

    // 1. Tampered output coefficients (luma DC, luma AC, chroma AC): rejected by the verifier,
    //    by the prover's own constraints, and by the published-file check.
    for d in [1i16, -1] {
        for (blk, z) in [(0usize, 0usize), (0, 3), (4, 1), (5, 2)] {
            let mut p = public.clone();
            p.blocks[blk][z] += d;
            assert!(verify_circuit(&c, &p, &proof).is_err(), "tampered output ({blk},{z}) accepted");
            let mut wit = honest_wit.clone();
            wit.out_blocks[blk][z] += d;
            assert!(prove_wit(&c, &wit, &p).is_none(), "prover accepted tampered output ({blk},{z})");
            let bad = c.layout.plan.write_jpeg(&params, &p.blocks).unwrap();
            assert!(
                stmt.verify_published(ProofMode::default(), &public.digest, &bad, &EditProof::Clear(proof.clone())).is_err(),
                "verify_published accepted tampered output ({blk},{z})"
            );
        }
    }

    // 2. A forged pixel output entering the first luma FDCT row, with the output block recomputed
    //    so the row's own constraints hold: the copy constraints to the pixel row reject it.
    {
        let tables = c.layout.plan.resize.as_ref().unwrap().tables;
        let mut rows = honest_rows.clone();
        let w0 = row_word(&c, &mut rows, Kind::FdctY, 0, "in_0");
        write_u128(w0, read_u128(*w0) ^ (1u128 << 5));
        let y_words: Vec<u128> =
            (0..4).map(|i| read_u128(*row_word(&c, &mut rows, Kind::FdctY, 0, &format!("in_{i}")))).collect();
        let forged = circuits_pixel::resize::fdct_quant_y_block(&y_words, &tables[0]);
        assert_ne!(forged, public.blocks[0], "the forged pixel must change the block");
        for (w, cw) in verbatim_jpeg::witness::coef_words(&forged).into_iter().enumerate() {
            write_u128(row_word(&c, &mut rows, Kind::FdctY, 0, &format!("in_{}", 4 + w)), cw);
        }
        let mut forged_pub = public.clone();
        forged_pub.blocks[0] = forged;
        if let Some(p) = prove_rows(&c, &rows, &forged_pub) {
            assert!(verify_circuit(&c, &forged_pub, &p).is_err(), "forged FDCT input accepted");
        }
    }

    // 3. A tampered shape selector of a pixel-edge row (a public constant): rejected.
    {
        let mut rows = honest_rows.clone();
        let sel = row_word(&c, &mut rows, Kind::PixelEdge, 0, &format!("in_{}", circuits_pixel::resize::PIXEL_444_IN_WORDS));
        write_u128(sel, read_u128(*sel) ^ 1);
        if let Some(p) = prove_rows(&c, &rows, &public) {
            assert!(verify_circuit(&c, &public, &p).is_err(), "tampered pixel-edge selector accepted");
        }
    }

    // 4. Cross-filter and statement binding.
    {
        let edit_hs = Edit::resize_with_filter(2, ResizeFilter::HalfScaleIdct);
        let (stmt_hs, pub_hs, proof_hs) = prove_edit(&file, &excl, edit_hs).expect("prove hs");
        let (_, c_hs) = stmt_hs.setup().unwrap();
        assert_ne!(c.circuit_digest(), c_hs.circuit_digest());
        assert!(stmt.verify(&pub_hs, &proof_hs).is_err(), "box statement accepted a half-scale proof");
        assert!(stmt_hs.verify(&public, &proof).is_err(), "half-scale statement accepted a box proof");
        assert!(stmt_hs.verify(&pub_hs, &proof).is_err(), "half-scale statement accepted a box proof");

        let mut h = stmt.header.clone();
        let dqt = h.segments.iter_mut().find(|s| s.marker == 0xDB).unwrap();
        dqt.payload.as_mut().unwrap()[10] += 1;
        let bad_dqt = EditStatement { header: h, edit: edit.clone(), nu: None };
        assert!(bad_dqt.verify(&public, &proof).is_err(), "wrong DQT accepted");
        let gray = EditStatement { header: stmt.header.clone(), edit: Edit::grayscale(), nu: None };
        assert!(gray.verify(&public, &proof).is_err(), "grayscale statement accepted a box proof");
    }

    // 5. Odd image and window dimensions are refused at setup (an image with an odd dimension
    //    refuses every window, as for the other samplings).
    {
        let setup_err = |f: &[u8], e: Edit| {
            let h = PublicHeader::from_file(f, &[]).unwrap();
            assert!(EditStatement { header: h, edit: e, nu: None }.setup().is_err(), "invalid 4:4:4 box edit accepted");
        };
        setup_err(&pillow_444(42, 25, 75), Edit::resize(2));
        setup_err(&pillow_444(41, 26, 75), Edit::resize(2));
        let f43 = pillow_444(43, 26, 75);
        setup_err(&f43, box_window(Some(rect(8, 8, 35, 18)), None));
        setup_err(&f43, box_window(Some(rect(8, 8, 16, 18)), None));
    }
    flock_core::scratch::clear();
}

/// Planning of whole-image 4:4:4 box downscales at camera sizes (synthetic headers: the SOF0
/// dimensions and the entropy-coded length of a small Pillow file are rewritten): every one
/// fits the committed-size cap in clear and zero-knowledge mode. Prints the planned sizes.
#[test]
fn box444_plan_camera_sizes() {
    let _slot = crate::common::test_slot();
    let file = pillow_444(64, 64, 75);
    let base = PublicHeader::from_file(&file, &[]).unwrap();
    for (w, h, ecs_len) in [
        (4000u16, 2672u16, 6_000_000usize),
        (3864, 3864, 8_000_000),
        (2160, 1440, 2_000_000),
        (6000, 5000, 8_000_000),
        (6000, 5000, 20_000_000),
    ] {
        let mut hdr = base.clone();
        let sof = hdr.segments.iter_mut().find(|s| s.marker == verbatim_jpeg::layout::SOF0).unwrap();
        let p = sof.payload.as_mut().unwrap();
        p[1..3].copy_from_slice(&h.to_be_bytes());
        p[3..5].copy_from_slice(&w.to_be_bytes());
        hdr.eoi = hdr.sos_end() + ecs_len;
        hdr.file_len = hdr.eoi + 2;
        hdr.n_destuffed = ecs_len;
        for mode in [ProofMode::default(), ProofMode::ZeroKnowledge] {
            let stmt = EditStatement { header: hdr.clone(), edit: Edit::resize(2), nu: None };
            let (_, layout) = stmt.prepare(mode).unwrap_or_else(|e| panic!("{w}x{h} {mode:?}: {e}"));
            let rp = layout.plan.resize.as_ref().unwrap();
            assert!(rp.is_box_444());
            let planned = verbatim_jpeg::plan_circuit(&layout, None, mode)
                .unwrap_or_else(|e| panic!("{w}x{h} ECS {ecs_len} {mode:?} plan: {e}"));
            eprintln!(
                "4:4:4 box {w}x{h} ECS {ecs_len} B {mode:?}: m = {}, nu = {}, dense words = {}, constraints = {}, pixel rows {} + {} edge, dq rows 3 x {}",
                planned.dense_m,
                planned.nu,
                planned.dense_words,
                planned.constraints,
                rp.full_src_mcus(),
                rp.edge_src_mcus(),
                rp.dq_rows(0)
            );
            assert!(planned.dense_m <= verbatim_jpeg::MAX_RESIZE_DENSE_M);
        }
    }
}
