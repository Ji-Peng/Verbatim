//! The public tone curve (`Edit::tone`): a 256-entry table applied to every decoded luma sample,
//! with the requantization (whole image or window, source or new tables) and with the
//! half-scale downscale.
//!
//! - `honest_tone_requantize`: 4:2:0, 4:2:2 and 4:4:4 sources (width and height `0` or `8`
//!   modulo 16), whole images and windows, parametric curves and an explicit table; the output
//!   equals `jpeg_ref::resize::tone_requantize_window_blocks`; zero knowledge through the CLIs
//!   (a parametric spec and a table file).
//! - `honest_tone_halfscale`: the same against `resize_halfscale_window_blocks_tone`; zero
//!   knowledge through the CLIs.
//! - `tone_negatives`: a statement with another table, without the curve, with the curve on a
//!   plain proof, with another factor or filter; a tampered output coefficient; statement JSON
//!   and digest binding; planning and CLI rules.
//! - `tone_plan_camera_sizes`: the committed size `m` at 12.5 MP (4080x3072) and 30 MP
//!   (6000x5000) 4:2:0, next to the edits without the curve.

use std::panic::{AssertUnwindSafe, catch_unwind};

use jpeg_ref::entropy::decode_ecs;
use jpeg_ref::parse::parse_jpeg;
use jpeg_ref::resize::{McuWindow, component_tables, ijg_quality_tables, resize_halfscale_window_blocks_tone, tone_requantize_window_blocks};
use verbatim_jpeg::{
    CropRect, Edit, EditProof, EditPublic, EditStatement, JpegProof, OutputQuant, ProofMode, PublicHeader, ResizeFilter,
    StatementFile, ToneMap, prove_edit,
};

use crate::common::{app1_excl, fresh_tmp, python, reference_digest, run};

/// A baseline JPEG from Pillow with an EXIF APP1 segment (`subsampling` 2 = 4:2:0, 1 = 4:2:2,
/// 0 = 4:4:4) and trailing bytes.
fn pillow_src(w: u32, h: u32, quality: u32, subsampling: u32) -> Vec<u8> {
    let out = fresh_tmp(&format!("tone_{w}x{h}_q{quality}_s{subsampling}.jpg"));
    let script = r#"
import sys, random
from PIL import Image
w, h, q, ss, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
random.seed(23)
img = Image.new('RGB', (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        base = ((x * 5 + y * 3) % 256, (x * x + 2 * y) % 256, (y * 7 + x) % 256)
        n = random.randint(-50, 50) if random.random() < 0.3 else 0
        if (x // 20 + y // 20) % 3 == 0:
            base = (240, 230, 20) if (x + y) % 2 else (10, 20, 30)
        px[x, y] = tuple(max(0, min(255, c + n)) for c in base)
exif = b'Exif\x00\x00' + bytes(i % 251 for i in range(300))
img.save(out, 'JPEG', quality=q, subsampling=ss, optimize=False, exif=exif)
open(out, 'ab').write(bytes(range(40)))
"#;
    let args = vec![w.to_string(), h.to_string(), quality.to_string(), subsampling.to_string(), out.to_string_lossy().into_owned()];
    python(script, &args);
    std::fs::read(&out).unwrap()
}

fn rect(x: usize, y: usize, w: usize, h: usize) -> CropRect {
    CropRect { x, y, w, h }
}

fn tone(spec: &str) -> ToneMap {
    ToneMap::parse(spec).unwrap()
}

/// Clear proof through the library: verifies, the published file round-trips through
/// `verify_published`. Returns the statement, public values, proof and published file.
fn prove_and_publish(file: &[u8], excl: &[(usize, usize)], edit: Edit) -> (EditStatement, EditPublic, JpegProof, Vec<u8>) {
    let (stmt, public, proof) = prove_edit(file, excl, edit).expect("prove");
    assert_eq!(public.digest, reference_digest(file, excl));
    let (params, c) = stmt.setup().unwrap();
    let seg = c.public_segment(&public.digest, &public.blocks).unwrap();
    c.verify_segment(&seg, &proof).expect("honest proof rejected");
    let plan = &c.layout.plan;
    let published = plan.write_jpeg(&params, &public.blocks).expect("write");
    plan.check_file(&published, &params, &public.blocks).expect("file check");
    let v = stmt
        .verify_published(ProofMode::default(), &public.digest, &published, &EditProof::Clear(proof.clone()))
        .expect("verify from the published file");
    assert_eq!(v.blocks, public.blocks);
    (stmt, public, proof, published)
}

/// The zero-knowledge path through `prove-edit` and `verify-edit`; returns the published file.
fn zk_cli(file: &[u8], excl: (usize, usize), flags: &[&str]) -> Vec<u8> {
    let src = fresh_tmp("tone_zk_src.jpg");
    std::fs::write(&src, file).unwrap();
    let (proof_p, out_p) = (fresh_tmp("tone_zk.bin"), fresh_tmp("tone_zk.out.jpg"));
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

/// The output tables `[Y, Cb, Cr]` of `quality` (`None`: the source's).
fn out_tables(file: &[u8], quality: Option<u8>) -> [[u16; 64]; 3] {
    match quality {
        Some(q) => {
            let [l, c] = ijg_quality_tables(q).unwrap();
            [l, c, c]
        }
        None => {
            let t = component_tables(&parse_jpeg(file).unwrap()).unwrap();
            [t[0], t[1], t[2]]
        }
    }
}

#[test]
fn honest_tone_requantize() {
    let _slot = crate::common::test_slot();
    let mut rnd = 77u32;
    let table: Vec<String> = (0..256)
        .map(|_| {
            rnd = rnd.wrapping_mul(1_103_515_245).wrapping_add(12345);
            ((rnd >> 16) % 256).to_string()
        })
        .collect();
    let lut_spec = format!("lut:{}", table.join(","));
    // (image, subsampling, window, spec, output quality)
    let cases: [((u32, u32), u32, Option<CropRect>, &str, Option<u8>); 7] = [
        ((64, 48), 2, None, "contrast:3/2", None),
        ((72, 56), 2, Some(rect(16, 16, 56, 40)), "brightness:+32", Some(80)),
        ((64, 40), 1, None, "gamma:1/2", Some(70)),
        ((64, 48), 1, Some(rect(16, 8, 32, 24)), "levels:16/235", None),
        ((40, 24), 0, None, "gamma:7/3", None),
        ((48, 40), 0, Some(rect(8, 16, 24, 16)), "brightness:-40", Some(90)),
        ((48, 32), 2, Some(rect(0, 16, 48, 16)), &lut_spec, None),
    ];
    for ((w, h), ss, crop, spec, q) in cases {
        let file = pillow_src(w, h, 92, ss);
        let excl = [app1_excl(&file)];
        let short = if spec.starts_with("lut:") { "lut:<random>" } else { spec };
        let name = format!("{w}x{h} subsampling {ss} {crop:?} {short} quality {q:?}");
        let t = tone(spec);
        let edit = Edit::tone(crop, t.clone(), q.map(OutputQuant::Quality));
        let (_, public, proof, published) = prove_and_publish(&file, &excl, edit);
        let parsed = parse_jpeg(&file).unwrap();
        let blocks = decode_ecs(&file, &parsed).unwrap().blocks;
        let r = crop.unwrap_or(rect(0, 0, w as usize, h as usize));
        let win = McuWindow::of_rect(&parsed, r.x, r.y, r.w, r.h).unwrap();
        let lut = t.table().unwrap();
        let reference = tone_requantize_window_blocks(&parsed, &blocks, &win, &out_tables(&file, q), Some(&lut)).unwrap();
        assert_eq!(public.blocks, reference, "{name}: output blocks differ from the reference");
        let out = parse_jpeg(&published).unwrap();
        assert_eq!((out.sof.width as usize, out.sof.height as usize), (r.w, r.h));
        assert_eq!(out.sof.sampling, parsed.sof.sampling);
        eprintln!("{name}: {} output blocks = reference; clear proof {} B", public.blocks.len(), EditProof::Clear(proof).size());
    }
    // Zero knowledge through the CLIs: a parametric spec on a window, and a table file.
    let file = pillow_src(64, 48, 92, 2);
    let excl = app1_excl(&file);
    let zk = zk_cli(&file, excl, &["--crop", "16,16,32,32", "--tone", "contrast:3/2", "--quality", "75"]);
    let (_, _, _, clear) = prove_and_publish(
        &file,
        &[excl],
        Edit::tone(Some(rect(16, 16, 32, 32)), tone("contrast:3/2"), Some(OutputQuant::Quality(75))),
    );
    assert_eq!(zk, clear, "zero-knowledge and clear proofs publish different files");
    let lut_file = fresh_tmp("tone_table.txt");
    std::fs::write(&lut_file, table.join("\n")).unwrap();
    let flag = format!("lut:{}", lut_file.to_str().unwrap());
    let zk = zk_cli(&file, excl, &["--tone", &flag]);
    let (_, _, _, clear) = prove_and_publish(&file, &[excl], Edit::tone(None, tone(&lut_spec), None));
    assert_eq!(zk, clear);
    flock_core::scratch::clear();
}

#[test]
fn honest_tone_halfscale() {
    let _slot = crate::common::test_slot();
    // (image, subsampling, window, spec, output quality)
    let cases: [((u32, u32), u32, Option<CropRect>, &str, Option<u8>); 5] = [
        ((72, 56), 2, None, "contrast:3/2", None),
        ((96, 64), 2, Some(rect(32, 16, 48, 32)), "gamma:1/2", Some(80)),
        ((64, 48), 1, Some(rect(16, 8, 32, 24)), "brightness:+32", None),
        ((64, 40), 1, None, "levels:16/235", Some(85)),
        ((40, 24), 0, None, "gamma:3/1", None),
    ];
    for ((w, h), ss, crop, spec, q) in cases {
        let file = pillow_src(w, h, 92, ss);
        let excl = [app1_excl(&file)];
        let name = format!("half-scale {w}x{h} subsampling {ss} {crop:?} {spec} quality {q:?}");
        let t = tone(spec);
        let edit = Edit { tone: Some(t.clone()), ..Edit::resize_window_with_filter(crop, 2, ResizeFilter::HalfScaleIdct, q.map(OutputQuant::Quality)) };
        let (_, public, proof, published) = prove_and_publish(&file, &excl, edit);
        let parsed = parse_jpeg(&file).unwrap();
        let blocks = decode_ecs(&file, &parsed).unwrap().blocks;
        let r = crop.unwrap_or(rect(0, 0, w as usize, h as usize));
        let lut = t.table().unwrap();
        let reference = resize_halfscale_window_blocks_tone(&parsed, &blocks, 2, (r.x, r.y, r.w, r.h), Some(&out_tables(&file, q)), Some(&lut)).unwrap();
        assert_eq!(public.blocks, reference.blocks, "{name}: output blocks differ from the reference");
        let out = parse_jpeg(&published).unwrap();
        assert_eq!((out.sof.width as usize, out.sof.height as usize), (r.w / 2, r.h / 2));
        assert_eq!(out.sof.sampling, parsed.sof.sampling);
        eprintln!("{name}: {} output blocks = reference; clear proof {} B", public.blocks.len(), EditProof::Clear(proof).size());
    }
    let file = pillow_src(96, 64, 92, 2);
    let excl = app1_excl(&file);
    let zk = zk_cli(&file, excl, &["--crop", "32,16,48,32", "--resize", "2", "--filter", "halfscale", "--tone", "gamma:1/2"]);
    let edit = Edit { tone: Some(tone("gamma:1/2")), ..Edit::resize_window_with_filter(Some(rect(32, 16, 48, 32)), 2, ResizeFilter::HalfScaleIdct, None) };
    let (_, _, _, clear) = prove_and_publish(&file, &[excl], edit);
    assert_eq!(zk, clear);
    flock_core::scratch::clear();
}

#[test]
fn tone_negatives() {
    let _slot = crate::common::test_slot();
    let file = pillow_src(64, 48, 92, 2);
    let excl = [app1_excl(&file)];
    let win = Some(rect(16, 16, 32, 32));
    let q = Some(OutputQuant::Quality(75));
    let t = tone("contrast:3/2");
    let (stmt, public, proof, published) = prove_and_publish(&file, &excl, Edit::tone(win, t.clone(), q.clone()));
    let p = EditProof::Clear(proof.clone());
    // Verify `proof` (made with column count `nu`) under the statement with edit `e`.
    let verify_nu = |e: Edit, nu: Option<usize>, public: &EditPublic, proof: &JpegProof| -> Result<(), String> {
        let other = EditStatement { header: stmt.header.clone(), edit: e, nu };
        match catch_unwind(AssertUnwindSafe(|| other.verify(public, proof))) {
            Ok(r) => r,
            Err(_) => Err("verifier panicked".into()),
        }
    };
    let verify_as = |e: Edit, public: &EditPublic, proof: &JpegProof| verify_nu(e, stmt.nu, public, proof);
    verify_as(Edit::tone(win, t.clone(), q.clone()), &public, &proof).expect("the honest statement");
    // 1. Another table: another curve, and the same curve with one entry changed.
    assert!(verify_as(Edit::tone(win, tone("contrast:4/3"), q.clone()), &public, &proof).is_err());
    let mut lut = t.table().unwrap();
    let x = (0..256).find(|&x| lut[x] < 255 && lut[x] > 0).unwrap() + 40;
    lut[x] = lut[x].wrapping_add(1);
    assert!(verify_as(Edit::tone(win, ToneMap::from_lut(&lut), q.clone()), &public, &proof).is_err(), "a one-entry change of T accepted");
    // 2. The tone proof under the statement without the curve, and the plain proof under the
    //    tone statement.
    assert!(verify_as(Edit::requantize(win, OutputQuant::Quality(75)), &public, &proof).is_err());
    let (plain_stmt, plain_pub, plain_proof, _) = prove_and_publish(&file, &excl, Edit::requantize(win, OutputQuant::Quality(75)));
    assert_ne!(plain_pub.blocks, public.blocks);
    assert!(verify_nu(Edit::tone(win, t.clone(), q.clone()), plain_stmt.nu, &plain_pub, &plain_proof).is_err());
    assert!(verify_as(Edit::tone(win, t.clone(), q.clone()), &plain_pub, &proof).is_err());
    // 3. A tampered output coefficient: in the public values, and in the published file.
    let mut b2 = public.blocks.clone();
    b2[0][1] += 1;
    let tampered = EditPublic { digest: public.digest, blocks: b2.clone() };
    assert!(verify_as(Edit::tone(win, t.clone(), q.clone()), &tampered, &proof).is_err());
    let (params, c) = stmt.setup().unwrap();
    let f = c.layout.plan.write_jpeg(&params, &b2).unwrap();
    assert!(stmt.verify_published(ProofMode::default(), &public.digest, &f, &p).is_err());
    assert!(stmt.verify_published(ProofMode::default(), &public.digest, &published, &p).is_ok());
    // 4. Half-scale with the curve: the proof under the statement without the curve, with
    //    another curve, as a requantization (another factor), and the other way round.
    let hs = |t: Option<ToneMap>| Edit { tone: t, ..Edit::resize_window_with_filter(win, 2, ResizeFilter::HalfScaleIdct, None) };
    let (hs_stmt, hs_pub, hs_proof, _) = prove_and_publish(&file, &excl, hs(Some(t.clone())));
    let hs_nu = hs_stmt.nu;
    assert!(verify_nu(hs(Some(t.clone())), hs_nu, &hs_pub, &hs_proof).is_ok());
    assert!(verify_nu(hs(None), hs_nu, &hs_pub, &hs_proof).is_err());
    assert!(verify_nu(hs(Some(tone("brightness:+32"))), hs_nu, &hs_pub, &hs_proof).is_err());
    assert!(verify_nu(Edit::tone(win, t.clone(), None), hs_nu, &hs_pub, &hs_proof).is_err());
    assert!(verify_as(hs(Some(t.clone())), &public, &proof).is_err());
    // 5. Statement encoding: the curve is omitted when absent (encodings of other edits are
    //    unchanged), carried and round-tripped when present, and changes the digest.
    let sf_plain = StatementFile::new(ProofMode::default(), &plain_stmt, &public.digest).to_json();
    let sf_tone = StatementFile::new(ProofMode::default(), &stmt, &public.digest).to_json();
    assert!(!sf_plain.contains("tone"), "{sf_plain}");
    assert!(sf_tone.contains("\"tone\":["), "{sf_tone}");
    assert_eq!(StatementFile::from_json(&sf_tone).unwrap().statement(), stmt);
    assert_ne!(plain_stmt.digest(), stmt.digest());
    let other = EditStatement { header: stmt.header.clone(), edit: Edit::tone(win, ToneMap::from_lut(&lut), q.clone()), nu: stmt.nu };
    assert_ne!(other.digest(), stmt.digest());
    let (_, c_other) = other.setup().unwrap();
    assert_ne!(c.circuit_digest(), c_other.circuit_digest(), "the circuit digest must bind the table");
    // 6. Planning rules: not with the box filter, grayscale or redaction; a table of 255
    //    entries; the half-scale factor stays 2.
    let check = |e: Edit| -> Result<(), String> {
        let h = PublicHeader::from_file(&file, &[]).unwrap();
        EditStatement { header: h, edit: e, nu: None }.prepare(ProofMode::default()).map(|_| ())
    };
    assert!(check(Edit { tone: Some(t.clone()), ..Edit::resize(2) }).is_err());
    assert!(check(Edit { tone: Some(t.clone()), ..Edit::grayscale() }).is_err());
    assert!(check(Edit { tone: Some(t.clone()), ..Edit::redact(vec![rect(0, 0, 16, 16)]) }).is_err());
    assert!(check(Edit { tone: Some(t.clone()), ..Edit::resize_with_filter(3, ResizeFilter::HalfScaleIdct) }).is_err());
    let short: ToneMap = serde_json::from_str(&format!("[{}]", vec!["1"; 255].join(","))).unwrap();
    assert!(check(Edit::tone(None, short, None)).is_err());
    check(Edit::tone(None, t.clone(), None)).unwrap();
    // 7. CLI rules and spec parsing.
    for bad in ["brightness:300", "contrast:0/1", "contrast:3/256", "levels:20/10", "gamma:8/1", "gamma:1/0", "lut:1,2,3", "sepia:1"] {
        assert!(ToneMap::parse(bad).is_err(), "{bad} accepted");
    }
    let src = fresh_tmp("tone_neg.jpg");
    std::fs::write(&src, &file).unwrap();
    let s = src.to_str().unwrap();
    for flags in [&["--tone", "contrast:3/2", "--resize", "2"][..], &["--tone", "gamma:9/1"], &["--tone", "contrast:3/2", "--grayscale"], &["--tone", "lut:/nonexistent/table"]] {
        let mut args = vec![s, "--no-prove"];
        args.extend_from_slice(flags);
        assert!(!run("prove-edit", &args).0, "prove-edit accepted {flags:?}");
    }
    flock_core::scratch::clear();
}

#[test]
fn tone_plan_camera_sizes() {
    let _slot = crate::common::test_slot();
    let file = pillow_src(64, 64, 75, 2);
    let base = PublicHeader::from_file(&file, &[]).unwrap();
    let t = tone("contrast:3/2");
    for (w, h, ecs_len) in [(4080u16, 3072u16, 5_000_000usize), (6000, 5000, 12_000_000)] {
        let mut hdr = base.clone();
        let sof = hdr.segments.iter_mut().find(|s| s.marker == verbatim_jpeg::layout::SOF0).unwrap();
        let p = sof.payload.as_mut().unwrap();
        p[1..3].copy_from_slice(&h.to_be_bytes());
        p[3..5].copy_from_slice(&w.to_be_bytes());
        hdr.eoi = hdr.sos_end() + ecs_len;
        hdr.file_len = hdr.eoi + 2;
        hdr.n_destuffed = ecs_len;
        let crop30 = (w == 6000).then_some(rect(1488, 1248, 3008, 2512));
        let hs = |t: Option<ToneMap>| Edit { tone: t, ..Edit::resize_with_filter(2, ResizeFilter::HalfScaleIdct) };
        let mut edits = vec![
            ("tone", Edit::tone(None, t.clone(), None)),
            ("requantize", Edit::requantize(None, OutputQuant::Quality(75))),
            ("half-scale tone", hs(Some(t.clone()))),
            ("half-scale", hs(None)),
        ];
        if let Some(r) = crop30 {
            edits.push(("crop tone", Edit::tone(Some(r), t.clone(), None)));
        }
        for (label, edit) in edits {
            for mode in [ProofMode::default(), ProofMode::ZeroKnowledge] {
                let stmt = EditStatement { header: hdr.clone(), edit: edit.clone(), nu: None };
                let (_, layout) = stmt.prepare(mode).unwrap_or_else(|e| panic!("{w}x{h} {label} {mode:?}: {e}"));
                let planned = verbatim_jpeg::plan_circuit(&layout, None, mode)
                    .unwrap_or_else(|e| panic!("{w}x{h} ECS {ecs_len} {label} {mode:?} plan: {e}"));
                eprintln!(
                    "{label} {w}x{h} 4:2:0 ECS {ecs_len} B {mode:?}: m = {}, nu = {}, dense words = {}, constraints = {}",
                    planned.dense_m, planned.nu, planned.dense_words, planned.constraints
                );
                assert!(planned.dense_m <= verbatim_jpeg::MAX_RESIZE_DENSE_M);
            }
        }
    }
}
