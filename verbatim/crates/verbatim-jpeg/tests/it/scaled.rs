//! The scaled IDCT downscale by 4 and 8 (`Edit { resize: Some(4 | 8), resize_filter:
//! ResizeFilter::ScaledIdct, .. }`; `jpeg_idct_2x2` / `jpeg_idct_1x1` per YCbCr plane):
//!
//! - `honest_scaled_clear`: 4:2:0, 4:2:2 and 4:4:4 sources whose sizes have many residues modulo
//!   64 (including outputs smaller than one MCU), whole images and MCU-aligned windows, output
//!   tables and tone curves; clear proofs through the library. The output blocks equal
//!   `jpeg_ref::resize::resize_scaled_window_blocks_tone`, the published whole-image files equal
//!   `resize_jpeg_with_filter`, and every in-image luma block of the published file equals
//!   libjpeg-turbo's (Pillow) grayscale encode of its scaled luma decode (`draft('L')`).
//! - `honest_scaled_zk_cli`: zero-knowledge proofs through `prove-edit --resize 4|8 --filter
//!   halfscale --zk` and `verify-edit`, with a window, a tone curve and output tables; the
//!   published files equal the clear ones.
//! - `scaled_negatives`: factor binding (2, 4 and 8 proofs cross-rejected, in the library and
//!   through `verify-edit` with a forged statement), tampered output coefficients (verifier,
//!   prover witness, published file), another table or no table change, tone curve mismatches,
//!   out-of-range source coefficients the reduced IDCT never reads, statement encoding, and
//!   planning rules.
//! - `scaled_plan_camera_sizes`: the committed size `m` at 12.5 MP (4080x3072) and 30 MP
//!   (6000x5000) 4:2:0 per factor, and 4x on the 30 MP crop window.

use std::panic::{AssertUnwindSafe, catch_unwind};

use jpeg_ref::entropy::decode_ecs;
use jpeg_ref::idct::ZIGZAG_TO_NATURAL;
use jpeg_ref::parse::{Sampling, parse_jpeg};
use jpeg_ref::resize::{component_tables, ijg_quality_tables, resize_jpeg_with_filter, resize_scaled_window_blocks_tone};
use verbatim_jpeg::circuit::Kind;
use verbatim_jpeg::{
    CropRect, Edit, EditProof, EditPublic, EditStatement, JpegProof, OutputQuant, ProofMode, PublicHeader, ResizeFilter,
    StatementFile, ToneMap, Witness, prove_edit,
};

use crate::common::{app1_excl, fresh_tmp, python, reencode_with_blocks, reference_digest, run};

/// A baseline JPEG from Pillow with an EXIF APP1 segment (`subsampling` 2 = 4:2:0, 1 = 4:2:2,
/// 0 = 4:4:4) and trailing bytes: gradients, noise and saturated patches.
fn pillow_src(w: u32, h: u32, quality: u32, subsampling: u32) -> Vec<u8> {
    let out = fresh_tmp(&format!("scaled_{w}x{h}_q{quality}_s{subsampling}.jpg"));
    let script = r#"
import sys, random
from PIL import Image
w, h, q, ss, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
random.seed(w * 31 + h + ss)
img = Image.new('RGB', (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        base = ((x * 5 + y * 3) % 256, (x * x + 2 * y) % 256, (y * 7 + x) % 256)
        n = random.randint(-60, 60) if random.random() < 0.3 else 0
        if (x // 12 + y // 12) % 4 == 0:
            base = (250, 240, 5) if (x + y) % 2 else (5, 10, 250)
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

fn scaled(factor: usize, crop: Option<CropRect>, q: Option<u8>, t: Option<ToneMap>) -> Edit {
    let filter = ResizeFilter::ScaledIdct.for_factor(factor);
    Edit { tone: t, ..Edit::resize_window_with_filter(crop, factor, filter, q.map(OutputQuant::Quality)) }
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

/// Clear proof through the library: verifies, the published file round-trips through
/// `verify_published`. Returns the statement, public values, proof and published file.
fn prove_and_publish(file: &[u8], excl: &[(usize, usize)], edit: Edit) -> (EditStatement, EditPublic, JpegProof, Vec<u8>) {
    let (stmt, public, proof) = prove_edit(file, excl, edit).expect("prove");
    assert_eq!(public.digest, reference_digest(file, excl));
    let (params, c) = stmt.setup().unwrap();
    assert_eq!(c.rows(Kind::Pixel) + c.rows(Kind::PixelEdge), 0, "the scaled IDCT has no pixel rows");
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

/// libjpeg-turbo (Pillow): the scaled luma decode (`draft('L')`) of `src` at `1 / factor`,
/// cropped to `rect / factor` (offset `x / factor`, size `ceil(w / factor)`), mapped by `lut`,
/// encoded as a grayscale JPEG with the zig-zag luma table `table`.
fn pillow_scaled_luma_jpeg(src: &[u8], factor: usize, r: CropRect, lut: Option<&[u8; 256]>, table: &[u16; 64]) -> Vec<u8> {
    let (src_p, out_p) = (fresh_tmp("scaled_oracle_src.jpg"), fresh_tmp("scaled_oracle.jpg"));
    std::fs::write(&src_p, src).unwrap();
    let script = r#"
import sys
from PIL import Image, features
assert features.check_feature("libjpeg_turbo"), "Pillow must link libjpeg-turbo"
src, f, x, y, w, h, lut, tab, out = sys.argv[1], *[int(a) for a in sys.argv[2:7]], sys.argv[7], sys.argv[8], sys.argv[9]
order = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63]
nat = [0] * 64
for z, n in enumerate(order):
    nat[n] = int(tab.split(',')[z])
with Image.open(src) as im:
    W, H = im.size
    assert im.draft('L', (W // f, H // f)) is not None
    assert im.size == ((W + f - 1) // f, (H + f - 1) // f), im.size
    im.load()
    ow, oh = (w + f - 1) // f, (h + f - 1) // f
    im = im.crop((x // f, y // f, x // f + ow, y // f + oh))
    if lut != '-':
        t = [int(v) for v in lut.split(',')]
        im = im.point(t)
    im.save(out, 'JPEG', qtables=[nat], optimize=False)
"#;
    let lut_s = lut.map_or("-".to_string(), |t| t.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
    let tab = table.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
    let mut args = vec![src_p.to_string_lossy().into_owned(), factor.to_string()];
    args.extend([r.x, r.y, r.w, r.h].map(|v| v.to_string()));
    args.extend([lut_s, tab, out_p.to_string_lossy().into_owned()]);
    python(script, &args);
    std::fs::read(&out_p).unwrap()
}

/// Every luma block of the published file `out` that lies wholly inside the image equals the
/// raster-order block of the grayscale `oracle`; returns how many were compared.
fn check_luma_blocks(out: &[u8], oracle: &[u8], name: &str) -> usize {
    let p = parse_jpeg(out).unwrap();
    let blocks = decode_ecs(out, &p).unwrap().blocks;
    let op = parse_jpeg(oracle).unwrap();
    let (w, h) = (p.sof.width as usize, p.sof.height as usize);
    assert_eq!((op.sof.width as usize, op.sof.height as usize), (w, h), "{name}: oracle size");
    let ob = decode_ecs(oracle, &op).unwrap().blocks;
    let (hs, vs) = (p.sof.components[0].h_sampling as usize, p.sof.components[0].v_sampling as usize);
    let nb = hs * vs + 2;
    let mcu_cols = w.div_ceil(8 * hs);
    let gcols = w.div_ceil(8);
    let mut n = 0;
    for (i, blk) in blocks.iter().enumerate() {
        let (m, b) = (i / nb, i % nb);
        if b >= hs * vs {
            continue;
        }
        let bx = (m % mcu_cols) * hs + b % hs;
        let by = (m / mcu_cols) * vs + b / hs;
        if 8 * (bx + 1) <= w && 8 * (by + 1) <= h {
            assert_eq!(*blk, ob[by * gcols + bx], "{name}: luma block ({bx}, {by}) differs from libjpeg-turbo");
            n += 1;
        }
    }
    n
}

#[test]
fn honest_scaled_clear() {
    let _slot = crate::common::test_slot();
    // (image, subsampling, factor, window, tone, output quality)
    type Case = ((u32, u32), u32, usize, Option<CropRect>, Option<&'static str>, Option<u8>);
    let cases: [Case; 18] = [
        ((64, 64), 2, 4, None, None, None),
        ((264, 200), 2, 4, None, Some("contrast:3/2"), None),
        ((520, 264), 1, 8, None, None, Some(85)),
        ((136, 104), 2, 8, None, None, None),
        ((72, 40), 2, 4, None, None, None),
        ((13, 9), 2, 8, None, None, None),
        ((13, 9), 2, 4, None, None, None),
        ((100, 36), 2, 8, None, Some("gamma:1/2"), None),
        ((160, 96), 2, 4, Some(rect(32, 16, 96, 64)), Some("contrast:3/2"), Some(80)),
        ((200, 136), 2, 8, Some(rect(64, 32, 136, 104)), None, Some(70)),
        ((64, 48), 1, 4, None, None, None),
        ((57, 83), 1, 8, None, Some("levels:16/235"), None),
        ((128, 64), 1, 4, Some(rect(16, 8, 96, 48)), None, Some(75)),
        ((120, 72), 1, 8, None, None, Some(90)),
        ((40, 24), 0, 4, None, None, None),
        ((30, 22), 0, 8, None, Some("brightness:+32"), None),
        ((96, 72), 0, 4, Some(rect(8, 16, 80, 56)), Some("gamma:7/3"), None),
        ((88, 40), 0, 8, Some(rect(16, 8, 72, 32)), None, Some(60)),
    ];
    for ((w, h), ss, f, crop, spec, q) in cases {
        let name = format!("{w}x{h} subsampling {ss} 1/{f} {crop:?} {spec:?} quality {q:?}");
        let file = pillow_src(w, h, 90, ss);
        let excl = [app1_excl(&file)];
        let t = spec.map(tone);
        let (stmt, public, proof, published) = prove_and_publish(&file, &excl, scaled(f, crop, q, t.clone()));
        let json = StatementFile::new(ProofMode::default(), &stmt, &public.digest).to_json();
        assert!(json.contains("\"resize_filter\":\"scaled_idct\"") && json.contains(&format!("\"resize\":{f}")), "{json}");
        let parsed = parse_jpeg(&file).unwrap();
        let blocks = decode_ecs(&file, &parsed).unwrap().blocks;
        let r = crop.unwrap_or(rect(0, 0, w as usize, h as usize));
        let lut = t.as_ref().map(|t| t.table().unwrap());
        let tables = out_tables(&file, q);
        let reference =
            resize_scaled_window_blocks_tone(&parsed, &blocks, f, (r.x, r.y, r.w, r.h), Some(&tables), lut.as_ref()).unwrap();
        assert_eq!(public.blocks, reference.blocks, "{name}: output blocks differ from jpeg-ref");
        let out = parse_jpeg(&published).unwrap();
        assert_eq!((out.sof.width as usize, out.sof.height as usize), (r.w.div_ceil(f), r.h.div_ceil(f)), "{name}");
        assert_eq!(out.sof.sampling, parsed.sof.sampling, "{name}");
        if crop.is_none() && q.is_none() && t.is_none() {
            let ref_file = resize_jpeg_with_filter(&file, f, jpeg_ref::resize::ResizeFilter::ScaledIdct).unwrap();
            assert_eq!(published, ref_file, "{name}: published file differs from jpeg-ref");
        }
        let oracle = pillow_scaled_luma_jpeg(&file, f, r, lut.as_ref(), &tables[0]);
        let n = check_luma_blocks(&published, &oracle, &name);
        eprintln!(
            "{name}: {} output blocks = jpeg-ref, {n} luma blocks = libjpeg-turbo; clear proof {} B",
            public.blocks.len(),
            EditProof::Clear(proof).size()
        );
        flock_core::scratch::clear();
    }
}

/// The zero-knowledge path through `prove-edit` and `verify-edit`; returns the published file
/// and the proof and statement paths.
fn zk_cli(file: &[u8], excl: (usize, usize), flags: &[&str]) -> (Vec<u8>, String, String, String) {
    let src = fresh_tmp("scaled_zk_src.jpg");
    std::fs::write(&src, file).unwrap();
    let (proof_p, out_p) = (fresh_tmp("scaled_zk.bin"), fresh_tmp("scaled_zk.out.jpg"));
    let (s, p_, e) = (src.to_str().unwrap(), proof_p.to_str().unwrap(), out_p.to_str().unwrap());
    let excl_arg = format!("{}:{}", excl.0, excl.1);
    let mut args = vec![s, "--exclude", &excl_arg];
    args.extend_from_slice(flags);
    args.extend(["--zk", "--proof-out", p_, "--out", e]);
    let (ok, stdout, stderr) = run("prove-edit", &args);
    assert!(ok, "prove-edit --zk {flags:?} failed: {stdout}\n{stderr}");
    assert!(stdout.contains("(accepted)"));
    let stmt_p = format!("{p_}.json");
    let (ok, stdout, stderr) = run("verify-edit", &[p_, &stmt_p, e, "--mode", "zk", "--filter", "halfscale"]);
    assert!(ok, "verify-edit rejected an honest bundle: {stdout}\n{stderr}");
    (std::fs::read(&out_p).unwrap(), p_.to_string(), stmt_p, e.to_string())
}

#[test]
fn honest_scaled_zk_cli() {
    let _slot = crate::common::test_slot();
    // (image, subsampling, factor, CLI flags, the same edit)
    type Case = ((u32, u32), u32, usize, &'static [&'static str], Option<CropRect>, Option<&'static str>, Option<u8>);
    let cases: [Case; 5] = [
        ((72, 40), 2, 4, &[], None, None, None),
        ((136, 104), 2, 8, &["--tone", "gamma:1/2"], None, Some("gamma:1/2"), None),
        ((160, 96), 2, 4, &["--crop", "32,16,96,64", "--quality", "80", "--tone", "contrast:3/2"], Some(rect(32, 16, 96, 64)), Some("contrast:3/2"), Some(80)),
        ((57, 83), 1, 8, &[], None, None, None),
        ((40, 24), 0, 4, &["--quality", "70"], None, None, Some(70)),
    ];
    for ((w, h), ss, f, flags, crop, spec, q) in cases {
        let file = pillow_src(w, h, 90, ss);
        let excl = app1_excl(&file);
        let fs = f.to_string();
        let mut all = vec!["--resize", fs.as_str(), "--filter", "halfscale"];
        all.extend_from_slice(flags);
        let (zk, ..) = zk_cli(&file, excl, &all);
        let (_, _, _, clear) = prove_and_publish(&file, &[excl], scaled(f, crop, q, spec.map(tone)));
        assert_eq!(zk, clear, "{w}x{h} 1/{f} {flags:?}: zero-knowledge and clear proofs publish different files");
        flock_core::scratch::clear();
    }
}

#[test]
fn scaled_negatives() {
    let _slot = crate::common::test_slot();
    crate::common::quiet_panics();
    let file = pillow_src(136, 104, 90, 2);
    let excl = [app1_excl(&file)];
    let (r, win) = (rect(0, 0, 136, 104), None);
    let t = tone("contrast:3/2");
    let header = PublicHeader::from_file(&file, &excl).unwrap();
    let verify_as = |e: Edit, nu: Option<usize>, public: &EditPublic, proof: &JpegProof| -> Result<(), String> {
        let other = EditStatement { header: header.clone(), edit: e, nu };
        match catch_unwind(AssertUnwindSafe(|| other.verify(public, proof))) {
            Ok(res) => res,
            Err(_) => Err("verifier panicked".into()),
        }
    };

    // 1. Factor binding: the proofs of 2, 4 and 8 (each verifies under its own statement) are
    //    rejected under the statements of the other factors; the circuit digests differ.
    let mut proofs = Vec::new();
    for f in [2usize, 4, 8] {
        let (stmt, public, proof, published) = prove_and_publish(&file, &excl, scaled(f, win, None, None));
        let (_, c) = stmt.setup().unwrap();
        proofs.push((f, stmt, public, proof, published, c.circuit_digest()));
    }
    for (f, stmt, public, proof, _, d) in &proofs {
        for (g, other, other_pub, _, _, d2) in &proofs {
            if f == g {
                verify_as(scaled(*g, win, None, None), stmt.nu, public, proof).expect("honest statement");
                continue;
            }
            assert_ne!(d, d2, "1/{f} and 1/{g} share a circuit digest");
            assert!(verify_as(scaled(*g, win, None, None), stmt.nu, public, proof).is_err(), "1/{f} proof accepted as 1/{g}");
            assert!(verify_as(scaled(*g, win, None, None), other.nu, other_pub, proof).is_err(), "1/{f} proof accepted as 1/{g}");
            assert!(other.verify(public, proof).is_err());
        }
        // The same factor under the box filter or the other reduced-IDCT filter name.
        assert!(verify_as(Edit::resize(2), stmt.nu, public, proof).is_err() || *f != 2);
        let wrong = Edit { resize_filter: if *f == 2 { ResizeFilter::ScaledIdct } else { ResizeFilter::HalfScaleIdct }, ..scaled(*f, win, None, None) };
        assert!(verify_as(wrong, stmt.nu, public, proof).is_err(), "1/{f} proof accepted under the other filter name");
    }
    // Through the CLIs: a 4x bundle whose statement JSON claims factor 8 (or 2) is rejected.
    {
        let (_, p4, s4, o4) = zk_cli(&file, excl[0], &["--resize", "4", "--filter", "halfscale"]);
        let (_, p8, s8, o8) = zk_cli(&file, excl[0], &["--resize", "8", "--filter", "scaled"]);
        assert!(!run("verify-edit", &[&p4, &s8, &o4, "--mode", "zk"]).0, "4x proof accepted under the 8x statement");
        assert!(!run("verify-edit", &[&p8, &s4, &o8, "--mode", "zk"]).0, "8x proof accepted under the 4x statement");
        for (f, filter) in [(8usize, ResizeFilter::ScaledIdct), (2, ResizeFilter::HalfScaleIdct)] {
            let mut sf = StatementFile::from_json(&std::fs::read_to_string(&s4).unwrap()).unwrap();
            sf.edit.resize = Some(f);
            sf.edit.resize_filter = filter;
            let forged = fresh_tmp("scaled_forged.json");
            std::fs::write(&forged, sf.to_json()).unwrap();
            assert!(!run("verify-edit", &[&p4, forged.to_str().unwrap(), &o4, "--mode", "zk"]).0, "forged factor {f} accepted");
        }
        assert!(!run("verify-edit", &[&p4, &s4, &o4, "--mode", "zk", "--filter", "box"]).0);
        flock_core::scratch::clear();
    }

    // 2. A tampered output coefficient: rejected by the verifier, the prover (witness) and the
    //    published-file check, for both factors.
    for (f, stmt, public, proof, published, _) in proofs.iter().filter(|p| p.0 != 2) {
        let (params, c) = stmt.setup().unwrap();
        let honest = Witness::new(&file, &c.layout).unwrap();
        for d in [1i16, -1] {
            for (blk, z) in [(0usize, 0usize), (1, 1), (4, 0), (5, 3), (public.blocks.len() - 1, 2)] {
                let mut p = public.clone();
                p.blocks[blk][z] += d;
                assert!(verify_as(scaled(*f, win, None, None), stmt.nu, &p, proof).is_err(), "1/{f}: tampered block {blk} accepted");
                let mut wit = honest.clone();
                wit.out_blocks[blk][z] += d;
                let w = catch_unwind(AssertUnwindSafe(|| c.run(&wit))).ok();
                let seg = c.public_segment(&p.digest, &p.blocks).unwrap();
                let proved = w.and_then(|w| catch_unwind(AssertUnwindSafe(|| c.prove_witness(&w, &seg))).ok());
                assert!(proved.is_none(), "1/{f}: prover accepted tampered block {blk}");
                let bad = c.layout.plan.write_jpeg(&params, &p.blocks).unwrap();
                let pr = EditProof::Clear(proof.clone());
                assert!(stmt.verify_published(ProofMode::default(), &public.digest, &bad, &pr).is_err());
            }
        }
        assert!(stmt.verify_published(ProofMode::default(), &public.digest, published, &EditProof::Clear(proof.clone())).is_ok());
    }

    // 3. Tables and tone curves: the proof with new tables under the statement with the source's
    //    tables or other tables; the tone proof under no curve, another curve, a one-entry
    //    change; the plain proof under the tone statement.
    for f in [4usize, 8] {
        let (qs, qp, qproof, _) = prove_and_publish(&file, &excl, scaled(f, win, Some(70), None));
        verify_as(scaled(f, win, Some(70), None), qs.nu, &qp, &qproof).expect("honest tables");
        assert!(verify_as(scaled(f, win, None, None), qs.nu, &qp, &qproof).is_err(), "1/{f}: tables dropped");
        assert!(verify_as(scaled(f, win, Some(71), None), qs.nu, &qp, &qproof).is_err(), "1/{f}: other tables");
        let (ts, tp, tproof, _) = prove_and_publish(&file, &excl, scaled(f, win, None, Some(t.clone())));
        verify_as(scaled(f, win, None, Some(t.clone())), ts.nu, &tp, &tproof).expect("honest tone");
        assert!(verify_as(scaled(f, win, None, None), ts.nu, &tp, &tproof).is_err(), "1/{f}: curve dropped");
        assert!(verify_as(scaled(f, win, None, Some(tone("contrast:4/3"))), ts.nu, &tp, &tproof).is_err());
        let mut lut = t.table().unwrap();
        let x = (60..256).find(|&x| lut[x] > 0 && lut[x] < 255).unwrap();
        lut[x] += 1;
        assert!(verify_as(scaled(f, win, None, Some(ToneMap::from_lut(&lut))), ts.nu, &tp, &tproof).is_err(), "1/{f}: one-entry change");
        let plain = &proofs[if f == 4 { 1 } else { 2 }];
        assert!(verify_as(scaled(f, win, None, Some(t.clone())), plain.1.nu, &plain.2, &plain.3).is_err(), "1/{f}: plain proof as tone");
        assert!(verify_as(scaled(f, win, None, None), plain.1.nu, &tp, &plain.3).is_err(), "1/{f}: tone blocks under the plain proof");
        flock_core::scratch::clear();
    }

    // 4. Out-of-range source coefficients, including slots the reduced IDCT never reads
    //    (row 2 for 4x, any AC for 8x) and the DC.
    {
        let parsed = parse_jpeg(&file).unwrap();
        let blocks = decode_ecs(&file, &parsed).unwrap().blocks;
        let tables = component_tables(&parsed).unwrap();
        let z_row2 = (1..64).find(|&z| ZIGZAG_TO_NATURAL[z] / 8 == 2 && tables[0][z] >= 3).unwrap();
        let z_ac = (1..64).find(|&z| tables[1][z] >= 3).unwrap();
        for (f, b, z, t) in [(4usize, 0usize, z_row2, 0usize), (8, 4, z_ac, 1), (8, 0, z_row2, 0)] {
            let mut b2 = blocks.clone();
            b2[6 * 3 + b][z] = (2047 / tables[t][z] + 1) as i16;
            let bad = reencode_with_blocks(&file, &b2);
            let e = prove_edit(&bad, &excl, scaled(f, win, None, None)).expect_err("out-of-range coefficient proved");
            assert!(e.contains("outside"), "1/{f}: {e}");
        }
        flock_core::scratch::clear();
    }

    // 5. Statement encoding: the scaled IDCT carries its filter name and factor; the 2x
    //    half-scale encoding is unchanged; the digests differ.
    {
        let s = |f: usize| EditStatement { header: header.clone(), edit: scaled(f, win, None, None), nu: None };
        let (j2, j4) = (serde_json::to_string(&s(2).edit).unwrap(), serde_json::to_string(&s(4).edit).unwrap());
        assert!(j2.contains("\"resize_filter\":\"halfscale\"") && j2.contains("\"resize\":2"), "{j2}");
        assert!(j4.contains("\"resize_filter\":\"scaled_idct\"") && j4.contains("\"resize\":4"), "{j4}");
        assert_ne!(s(4).digest(), s(8).digest());
        assert_ne!(s(2).digest(), s(4).digest());
        assert_eq!(scaled(4, win, None, None).describe(), "resize(1/4, scaled_idct)");
        let _ = r;
    }

    // 6. Planning rules: the scaled filter takes 4 and 8 (2 is the half-scale filter, which
    //    takes only 2); windows on the MCU grid; not with grayscale or redaction; a 4:2:0 source
    //    of any size.
    let check = |f: &[u8], e: Edit| -> Result<(), String> {
        let h = PublicHeader::from_file(f, &[]).unwrap();
        EditStatement { header: h, edit: e, nu: None }.prepare(ProofMode::default()).map(|_| ())
    };
    for f in [2usize, 3, 16, 1] {
        assert!(check(&file, Edit::resize_with_filter(f, ResizeFilter::ScaledIdct)).is_err(), "scaled factor {f} planned");
    }
    for f in [4usize, 8] {
        assert!(check(&file, Edit::resize_with_filter(f, ResizeFilter::HalfScaleIdct)).is_err(), "half-scale factor {f} planned");
        check(&file, scaled(f, None, None, None)).unwrap();
        assert!(check(&file, scaled(f, Some(rect(8, 0, 32, 32)), None, None)).is_err(), "off-grid window planned");
        assert!(check(&file, Edit { grayscale: true, ..scaled(f, None, None, None) }).is_err());
        assert!(check(&file, Edit { redact: vec![rect(0, 0, 16, 16)], ..scaled(f, None, None, None) }).is_err());
    }
    let odd = pillow_src(41, 27, 85, 2);
    check(&odd, scaled(4, None, None, None)).unwrap();
    check(&odd, scaled(8, None, None, None)).unwrap();
    assert!(check(&odd, scaled(2, None, None, None)).is_err(), "half-scale of an odd size planned");
    let src = fresh_tmp("scaled_cli.jpg");
    std::fs::write(&src, &file).unwrap();
    let s = src.to_str().unwrap();
    for flags in [&["--resize", "3", "--filter", "scaled"][..], &["--resize", "16", "--filter", "halfscale"], &["--filter", "scaled"], &["--resize", "4", "--filter", "scaled", "--grayscale"]] {
        let mut args = vec![s, "--no-prove"];
        args.extend_from_slice(flags);
        assert!(!run("prove-edit", &args).0, "prove-edit accepted {flags:?}");
    }
    assert_eq!(parse_jpeg(&file).unwrap().sof.sampling, Sampling::Yuv420);
    flock_core::scratch::clear();
}

#[test]
fn scaled_plan_camera_sizes() {
    let _slot = crate::common::test_slot();
    let file = pillow_src(64, 64, 75, 2);
    let base = PublicHeader::from_file(&file, &[]).unwrap();
    for (w, h, ecs_len) in [(4080u16, 3072u16, 5_000_000usize), (6000, 5000, 12_000_000)] {
        let mut hdr = base.clone();
        let sof = hdr.segments.iter_mut().find(|s| s.marker == verbatim_jpeg::layout::SOF0).unwrap();
        let p = sof.payload.as_mut().unwrap();
        p[1..3].copy_from_slice(&h.to_be_bytes());
        p[3..5].copy_from_slice(&w.to_be_bytes());
        hdr.eoi = hdr.sos_end() + ecs_len;
        hdr.file_len = hdr.eoi + 2;
        hdr.n_destuffed = ecs_len;
        let mut edits: Vec<(String, Edit)> = Vec::new();
        for f in [2usize, 4, 8] {
            edits.push((format!("1/{f}"), scaled(f, None, None, None)));
            edits.push((format!("1/{f} tone"), scaled(f, None, None, Some(tone("contrast:3/2")))));
        }
        if w == 6000 {
            for f in [2usize, 4, 8] {
                edits.push((format!("1/{f} crop"), scaled(f, Some(rect(1488, 1248, 3008, 2512)), None, None)));
            }
        }
        for (label, edit) in edits {
            for mode in [ProofMode::default(), ProofMode::ZeroKnowledge] {
                let stmt = EditStatement { header: hdr.clone(), edit: edit.clone(), nu: None };
                let (_, layout) = stmt.prepare(mode).unwrap_or_else(|e| panic!("{w}x{h} {label} {mode:?}: {e}"));
                let planned = verbatim_jpeg::plan_circuit(&layout, None, mode)
                    .unwrap_or_else(|e| panic!("{w}x{h} ECS {ecs_len} {label} {mode:?} plan: {e}"));
                eprintln!(
                    "scaled plan {label} {w}x{h} 4:2:0 ECS {ecs_len} B {mode:?}: m = {}, nu = {}, dense words = {}, constraints = {}",
                    planned.dense_m, planned.nu, planned.dense_words, planned.constraints
                );
                assert!(planned.dense_m <= verbatim_jpeg::MAX_RESIZE_DENSE_M);
            }
        }
    }
}
