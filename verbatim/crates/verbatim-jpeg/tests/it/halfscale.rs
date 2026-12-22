//! Half-scale 4x4 IDCT downscale (`Edit { resize: Some(2), resize_filter: ResizeFilter::HalfScaleIdct, .. }`):
//!
//! - `honest_halfscale_clear_and_zk`: 4:2:0 sources covering even MCU counts (`64x64`), odd MCU
//!   counts (`48x48`, `32x48`), partial edges (`40x24`, `42x26`), custom output quality (`Q=60`),
//!   and an MCU-aligned crop window (`16,16,32,32`); clear proofs through the library and
//!   zero-knowledge proofs through `prove-edit --resize 2 --filter halfscale --zk` and
//!   `verify-edit --mode zk --filter halfscale`. Verifies byte-for-byte agreement with
//!   `jpeg_ref::resize::resize_halfscale` / `resize_jpeg_with_filter`, `Pixel`/`PixelEdge` row
//!   counts equal to 0, and `DqY0..DqCr` at `k_log <= 14`.
//! - `halfscale_negatives`: tampered output coefficients, cross-filter statement mismatch (box
//!   statement presented for halfscale proof and vice versa, in both clear and ZK modes and via
//!   `verify-edit`), out-of-range source coefficients (including unused row-4/col-4 slots),
//!   tampered tile words with adaptive output recomputation, tampered dummy luma blocks, wrong
//!   public quantization table, and edit preconditions (box rejects odd 4:4:4 dimensions, odd
//!   dimensions across 4:2:0/4:2:2/4:4:4, factor 3, `--filter` without `--resize`, `--resize`
//!   with `--grayscale`).
//! - `honest_halfscale_444_and_422_clear_and_zk`: 4:4:4 and 4:2:2 sources covering `64x64`,
//!   `BottomHalfOnly`, `DummyOnly` (4:2:2), odd-MCU and non-multiple-of-8 half geometries, and
//!   MCU-aligned crop windows with custom quality, in clear and ZK modes.
//! - `halfscale_444_and_422_negatives`: flipped output coefficients, adaptive tile wiring
//!   forgery, wrong statement/filter binding (including cross-filter box vs half-scale on 4:2:2
//!   and 4:4:4),
//!   and 4:2:2 odd-width dummy luma block tampering.

use std::panic::{AssertUnwindSafe, catch_unwind};

use circuits_pixel::resize::FourTileMode;
use flock_field::F128;
use jpeg_ref::RgbImage;
use jpeg_ref::encode::encode_rgb_blocks;
use jpeg_ref::entropy::{EncodeTables, decode_ecs, encode_tokens, restuff_ecs};
use jpeg_ref::idct::ZIGZAG_TO_NATURAL;
use jpeg_ref::parse::{
    ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
    ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
    ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS, Sampling, parse_jpeg,
};
use verbatim_jpeg::circuit::{Kind, SlotRows};
use verbatim_jpeg::layout::{APP11, DRI, SOS};
use verbatim_jpeg::{
    CropRect, Edit, EditProof, EditPublic, EditStatement, JpegCircuit, JpegProof, OutputQuant,
    ProofMode, PublicHeader, ResizeFilter, StatementFile, Witness, prove_edit,
    prove_edit_boxes_mode, prove_edit_zk,
};

use crate::common::{app1_excl, fresh_tmp, python, reencode_with_blocks, reference_digest, run};

fn pillow_jpeg(w: u32, h: u32, quality: u32, subsampling: u32, exif: usize, trailing: usize) -> Vec<u8> {
    let out = fresh_tmp(&format!("hs_{w}x{h}_q{quality}_s{subsampling}_e{exif}_t{trailing}.jpg"));
    let script = r#"
import sys, random
from PIL import Image
w, h, q, ss, exif, trailing, out = [int(a) for a in sys.argv[1:7]] + [sys.argv[7]]
random.seed(11)
img = Image.new('RGB', (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        if (x // 24 + y // 24) % 3 == 0:
            px[x, y] = (80, 150, 210)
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
    let mut args: Vec<String> = [w, h, quality, subsampling, exif as u32, trailing as u32]
        .map(|v| v.to_string())
        .to_vec();
    args.push(out.to_string_lossy().into_owned());
    python(script, &args);
    std::fs::read(&out).expect("read generated JPEG")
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

fn read_u128(w: F128) -> u128 {
    w.lo as u128 | (w.hi as u128) << 64
}

fn write_u128(w: &mut F128, v: u128) {
    *w = F128::new(v as u64, (v >> 64) as u64);
}

#[test]
fn honest_halfscale_clear_and_zk() {
    let _slot = crate::common::test_slot();
    let edit_hs = Edit::resize_with_filter(2, ResizeFilter::HalfScaleIdct);

    // Even MCUs (64x64), odd MCU counts (48x48, 32x48), and partial edges (40x24, 42x26).
    for (w, h, run_zk) in [
        (64u32, 64u32, true),
        (48, 48, false),
        (32, 48, false),
        (40, 24, true),
        (42, 26, false),
    ] {
        let file = pillow_jpeg(w, h, 75, 2, 520, 100);
        let excl = [app1_excl(&file)];
        let excl_arg = format!("{}:{}", excl[0].0, excl[0].1);
        let name = format!("hs_{w}x{h}");

        let (stmt, public, proof) = prove_edit(&file, &excl, edit_hs.clone()).expect("prove halfscale");
        assert_eq!(public.digest, reference_digest(&file, &excl));
        let (params, c) = stmt.setup().unwrap();
        assert_eq!(c.rows(Kind::Pixel), 0, "{name}: halfscale must not allocate Pixel rows");
        assert_eq!(c.rows(Kind::PixelEdge), 0, "{name}: halfscale must not allocate PixelEdge rows");
        let rep = c.report();
        for dq_kind in [Kind::DqY0, Kind::DqY1, Kind::DqY2, Kind::DqY3, Kind::DqCb, Kind::DqCr] {
            if let Some(row) = rep.rows.iter().find(|r| r.kind == dq_kind && r.rows > 0) {
                assert!(row.k_log <= 14, "{name}: {dq_kind:?} k_log={} > 14", row.k_log);
            }
        }
        for fk in [Kind::FdctY, Kind::FdctCb, Kind::FdctCr] {
            if let Some(row) = rep.rows.iter().find(|r| r.kind == fk && r.rows > 0) {
                assert!(row.k_log <= 15, "{name}: {fk:?} k_log={} > 15", row.k_log);
            }
        }

        verify_circuit(&c, &public, &proof).expect("honest halfscale proof rejected");
        let plan = &c.layout.plan;
        let published = plan.write_jpeg(&params, &public.blocks).expect("write jpeg");
        plan.check_file(&published, &params, &public.blocks).expect("file check");

        let reference = jpeg_ref::resize::resize_halfscale(&file, 2).expect("jpeg-ref halfscale");
        assert_eq!(public.blocks, reference.blocks, "{name}: blocks differ from jpeg-ref");
        let ref_file = jpeg_ref::resize::resize_jpeg_with_filter(
            &file,
            2,
            jpeg_ref::resize::ResizeFilter::HalfScaleIdct,
        )
        .expect("jpeg-ref halfscale file");
        assert_eq!(published, ref_file, "{name}: published JPEG differs from jpeg-ref");

        let v = stmt
            .verify_published(ProofMode::default(), &public.digest, &published, &EditProof::Clear(proof))
            .expect("verify_published");
        assert_eq!(v.blocks, public.blocks);

        if run_zk {
            let src = fresh_tmp(&format!("{name}.zk.jpg"));
            std::fs::write(&src, &file).unwrap();
            let (proof_p, out_p) = (
                fresh_tmp(&format!("{name}.zk.bin")),
                fresh_tmp(&format!("{name}.zk.out.jpg")),
            );
            let (s, p_, e) = (src.to_str().unwrap(), proof_p.to_str().unwrap(), out_p.to_str().unwrap());
            let (ok, stdout, stderr) = run(
                "prove-edit",
                &[
                    s,
                    "--exclude",
                    &excl_arg,
                    "--resize",
                    "2",
                    "--filter",
                    "halfscale",
                    "--zk",
                    "--proof-out",
                    p_,
                    "--out",
                    e,
                ],
            );
            assert!(ok, "{name}: prove-edit --filter halfscale --zk failed: {stdout}\n{stderr}");
            assert!(stdout.contains("(accepted)"));
            assert_eq!(std::fs::read(&out_p).unwrap(), published, "{name}: ZK published file differs");

            let stmt_p = format!("{p_}.json");
            let (ok, stdout, stderr) =
                run("verify-edit", &[p_, &stmt_p, e, "--mode", "zk", "--filter", "halfscale"]);
            assert!(ok && stdout.contains("accepted"), "{name}: verify-edit rejected honest ZK: {stderr}");

            // Policy check: verify-edit --filter box must reject a halfscale bundle.
            let (ok, _, _) = run("verify-edit", &[p_, &stmt_p, e, "--mode", "zk", "--filter", "box"]);
            assert!(!ok, "{name}: verify-edit --filter box accepted a halfscale bundle");
        }
        flock_core::scratch::clear();
    }

    // Custom output quality + MCU-aligned crop window with HalfScaleIdct.
    {
        let file = pillow_jpeg(64, 64, 75, 2, 0, 0);
        let edit_q = Edit {
            rotate: None,
            crop: Some(CropRect { x: 16, y: 16, w: 32, h: 32 }),
            grayscale: false,
            redact: Vec::new(),
            resize: Some(2),
            resize_filter: ResizeFilter::HalfScaleIdct,
            quant: Some(OutputQuant::Quality(60)),
            tone: None,
        };
        let (stmt, public, proof) = prove_edit(&file, &[], edit_q).expect("prove crop+halfscale+Q60");
        let (params, c) = stmt.setup().unwrap();
        verify_circuit(&c, &public, &proof).expect("verify crop+halfscale+Q60");
        let parsed = parse_jpeg(&file).unwrap();
        let decoded = decode_ecs(&file, &parsed).unwrap();
        let q60 = OutputQuant::Quality(60).tables().unwrap();
        let reference = jpeg_ref::resize::resize_halfscale_window_blocks(
            &parsed,
            &decoded.blocks,
            2,
            (16, 16, 32, 32),
            Some(&q60),
        )
        .expect("jpeg-ref halfscale window");
        assert_eq!(public.blocks, reference.blocks);
        let published = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
        stmt.verify_published(ProofMode::default(), &public.digest, &published, &EditProof::Clear(proof))
            .expect("verify_published crop+halfscale+Q60");
        flock_core::scratch::clear();
    }
}

#[test]
fn halfscale_negatives() {
    let _slot = crate::common::test_slot();
    crate::common::quiet_panics();
    let file = pillow_jpeg(64, 64, 75, 2, 520, 37);
    let excl = [app1_excl(&file)];
    let excl_arg = format!("{}:{}", excl[0].0, excl[0].1);

    let edit_hs = Edit::resize_with_filter(2, ResizeFilter::HalfScaleIdct);
    let edit_box = Edit::resize(2);

    let (stmt_hs, pub_hs, proof_hs) = prove_edit(&file, &excl, edit_hs.clone()).expect("prove halfscale");
    let (params_hs, c_hs) = stmt_hs.setup().unwrap();
    verify_circuit(&c_hs, &pub_hs, &proof_hs).expect("honest halfscale proof");

    let (stmt_box, pub_box, proof_box) = prove_edit(&file, &excl, edit_box.clone()).expect("prove box");
    let (_, c_box) = stmt_box.setup().unwrap();
    verify_circuit(&c_box, &pub_box, &proof_box).expect("honest box proof");

    let honest_wit = Witness::new(&file, &c_hs.layout).unwrap();
    let honest_rows = c_hs.slot_rows(&c_hs.run(&honest_wit));
    let parsed = parse_jpeg(&file).unwrap();
    let blocks = decode_ecs(&file, &parsed).unwrap().blocks;

    // 1. Cross-filter statement binding (clear mode): circuit digests differ and neither proof
    //    verifies under the other filter's statement.
    assert_ne!(c_hs.circuit_digest(), c_box.circuit_digest(), "box and halfscale share circuit digest");
    assert!(stmt_box.verify(&pub_hs, &proof_hs).is_err(), "box statement accepted halfscale proof");
    assert!(stmt_box.verify(&pub_box, &proof_hs).is_err(), "box statement accepted halfscale proof with box public");
    assert!(stmt_hs.verify(&pub_box, &proof_box).is_err(), "halfscale statement accepted box proof");
    assert!(stmt_hs.verify(&pub_hs, &proof_box).is_err(), "halfscale statement accepted box proof with hs public");

    // 2. Cross-filter statement binding (ZK mode + CLI): tampering statement JSON filter field
    //    in either direction is rejected by verify-edit.
    {
        let (stmt_hs_zk, pub_hs_zk, bundle_hs) = prove_edit_zk(&file, &excl, edit_hs.clone()).expect("zk hs");
        let (stmt_box_zk, pub_box_zk, bundle_box) = prove_edit_zk(&file, &excl, edit_box.clone()).expect("zk box");
        let (_, c_hs_zk) = stmt_hs_zk.setup_mode(ProofMode::ZeroKnowledge).unwrap();
        let (_, c_box_zk) = stmt_box_zk.setup_mode(ProofMode::ZeroKnowledge).unwrap();
        assert!(c_box_zk
            .verify_segment_zk(&c_box_zk.public_segment(&pub_hs_zk.digest, &pub_hs_zk.blocks).unwrap(), &bundle_hs)
            .is_err());
        assert!(c_hs_zk
            .verify_segment_zk(&c_hs_zk.public_segment(&pub_box_zk.digest, &pub_box_zk.blocks).unwrap(), &bundle_box)
            .is_err());

        let src = fresh_tmp("hs_cross.jpg");
        std::fs::write(&src, &file).unwrap();
        let (p_hs, o_hs) = (fresh_tmp("hs_cross_hs.bin"), fresh_tmp("hs_cross_hs.out.jpg"));
        let (p_bx, o_bx) = (fresh_tmp("hs_cross_bx.bin"), fresh_tmp("hs_cross_bx.out.jpg"));
        let (ok, _, se) = run(
            "prove-edit",
            &[
                src.to_str().unwrap(),
                "--exclude",
                &excl_arg,
                "--resize",
                "2",
                "--filter",
                "halfscale",
                "--zk",
                "--proof-out",
                p_hs.to_str().unwrap(),
                "--out",
                o_hs.to_str().unwrap(),
            ],
        );
        assert!(ok, "prove-edit hs zk: {se}");
        let (ok, _, se) = run(
            "prove-edit",
            &[
                src.to_str().unwrap(),
                "--exclude",
                &excl_arg,
                "--resize",
                "2",
                "--filter",
                "box",
                "--zk",
                "--proof-out",
                p_bx.to_str().unwrap(),
                "--out",
                o_bx.to_str().unwrap(),
            ],
        );
        assert!(ok, "prove-edit box zk: {se}");

        let s_hs = format!("{}.json", p_hs.to_str().unwrap());
        let s_bx = format!("{}.json", p_bx.to_str().unwrap());
        assert!(run("verify-edit", &[p_hs.to_str().unwrap(), &s_hs, o_hs.to_str().unwrap(), "--mode", "zk", "--filter", "halfscale"]).0);
        assert!(run("verify-edit", &[p_bx.to_str().unwrap(), &s_bx, o_bx.to_str().unwrap(), "--mode", "zk", "--filter", "box"]).0);

        // Box statement presented for halfscale proof, and halfscale statement presented for box proof.
        assert!(!run("verify-edit", &[p_hs.to_str().unwrap(), &s_bx, o_hs.to_str().unwrap(), "--mode", "zk"]).0);
        assert!(!run("verify-edit", &[p_hs.to_str().unwrap(), &s_bx, o_bx.to_str().unwrap(), "--mode", "zk"]).0);
        assert!(!run("verify-edit", &[p_bx.to_str().unwrap(), &s_hs, o_bx.to_str().unwrap(), "--mode", "zk"]).0);
        assert!(!run("verify-edit", &[p_bx.to_str().unwrap(), &s_hs, o_hs.to_str().unwrap(), "--mode", "zk"]).0);

        // Mutating the statement JSON's filter field in place fails cryptographic verification.
        let mut sf_hs = StatementFile::from_json(&std::fs::read_to_string(&s_hs).unwrap()).unwrap();
        sf_hs.edit.resize_filter = ResizeFilter::Box;
        let forged_s = fresh_tmp("hs_cross_forged.json");
        std::fs::write(&forged_s, sf_hs.to_json()).unwrap();
        assert!(!run("verify-edit", &[p_hs.to_str().unwrap(), forged_s.to_str().unwrap(), o_hs.to_str().unwrap(), "--mode", "zk"]).0);
    }

    // 3. Tampered output coefficient (+1 / -1 on DC and AC of Y and Cb blocks): rejected by
    //    verifier, prover witness, FDCT row constraints, and published file check.
    for d in [1i16, -1] {
        for (blk, z) in [(0usize, 0usize), (4, 1), (23, 5)] {
            let mut p = pub_hs.clone();
            p.blocks[blk][z] += d;
            assert!(verify_circuit(&c_hs, &p, &proof_hs).is_err(), "tampered output accepted");
            let mut wit = honest_wit.clone();
            wit.out_blocks[blk][z] += d;
            assert!(prove_wit(&c_hs, &wit, &p).is_none(), "prover accepted tampered output");
            let mut rows = honest_rows.clone();
            let (om, b) = (blk / 6, blk % 6);
            let at = circuits_pixel::quant::coef_bit(z);
            let mag = p.blocks[blk][z].unsigned_abs() as u64;
            let (kind, row) = if b < 4 { (Kind::FdctY, 4 * om + b) } else { (Kind::FdctCb, 2 * om + (b - 4)) };
            let wd = row_word(&c_hs, &mut rows, kind, row, &format!("in_{}", 4 + at / 128));
            assert!(at % 128 + if z == 0 { 12 } else { 11 } <= 128);
            set_bits(wd, at % 128, 1, (p.blocks[blk][z] < 0) as u64);
            set_bits(wd, at % 128 + 1, if z == 0 { 11 } else { 10 }, mag);
            assert!(prove_rows(&c_hs, &rows, &p).is_none(), "FDCT row accepted tampered output");
            let bad_jpg = c_hs.layout.plan.write_jpeg(&params_hs, &p.blocks).unwrap();
            assert!(stmt_hs.verify_published(ProofMode::default(), &pub_hs.digest, &bad_jpg, &EditProof::Clear(proof_hs.clone())).is_err());
        }
    }

    // 4. Out-of-range source coefficient in crafted file and in DqY1 row (including an unused
    //    row-4 / col-4 zig-zag slot, proving source range binding is unchanged).
    {
        let tables = jpeg_ref::resize::component_tables(&parsed).unwrap();
        let z_row4 = (1..64)
            .find(|&z| {
                let nat = ZIGZAG_TO_NATURAL[z];
                (nat / 8 == 4 || nat % 8 == 4) && tables[0][z] >= 3
            })
            .unwrap();
        let mut b2 = blocks.clone();
        b2[0][z_row4] = (2047 / tables[0][z_row4] + 1) as i16;
        let bad_file = reencode_with_blocks(&file, &b2);
        let e = prove_edit(&bad_file, &excl, edit_hs.clone()).expect_err("out-of-range row4 proved");
        assert!(e.contains("outside"), "{e}");

        // Directly mutate DqY1 row's coefficient word at an active or row-4 slot.
        let at = circuits_pixel::quant::coef_bit(z_row4);
        assert!(at % 128 + 11 <= 128);
        let mut rows = honest_rows.clone();
        let wd = row_word(&c_hs, &mut rows, Kind::DqY1, 1, &format!("in_{}", at / 128));
        set_bits(wd, (at + 1) % 128, 10, (2047 / tables[0][z_row4] + 1) as u64);
        assert!(prove_rows(&c_hs, &rows, &pub_hs).is_none(), "Dq4x4 row accepted out-of-range row-4 slot");
    }

    // 5. Adaptive forgery on a tile word wired from DqY0 to FdctY: alter `in_0` in FdctY row 0
    //    AND recompute output block 0 so FdctY's local constraints pass; the wiring copy constraint
    //    must reject at the verifier.
    {
        let tables = c_hs.layout.plan.resize.as_ref().unwrap().tables;
        let mut rows = honest_rows.clone();
        xor(row_word(&c_hs, &mut rows, Kind::FdctY, 0, "in_0"), 7);
        let tiles: [u128; 4] = std::array::from_fn(|i| {
            read_u128(*row_word(&c_hs, &mut rows, Kind::FdctY, 0, &format!("in_{i}")))
        });
        let forged_blk = circuits_pixel::resize::fdct_quant_4tile_block(&tiles, 8, 8, &tables[0]);
        for (w, cw) in verbatim_jpeg::witness::coef_words(&forged_blk).into_iter().enumerate() {
            write_u128(row_word(&c_hs, &mut rows, Kind::FdctY, 0, &format!("in_{}", 4 + w)), cw);
        }
        let mut forged_pub = pub_hs.clone();
        forged_pub.blocks[0] = forged_blk;
        let forged_proof = prove_rows(&c_hs, &rows, &forged_pub)
            .expect("recomputed FdctY row should pass local constraints");
        assert!(
            verify_circuit(&c_hs, &forged_pub, &forged_proof).is_err(),
            "tile wiring mismatch accepted by verifier"
        );
    }

    // 6. Odd-MCU dummy luma block tampering on 48x48 (Y01 of MCU (1,0) is dummy, block 7, FdctY row 5).
    {
        let f48 = pillow_jpeg(48, 48, 75, 2, 0, 0);
        let (s48, p48, pr48) = prove_edit(&f48, &[], edit_hs.clone()).expect("prove 48x48 hs");
        let (_, c48) = s48.setup().unwrap();
        let w48 = Witness::new(&f48, &c48.layout).unwrap();
        let r48 = c48.slot_rows(&c48.run(&w48));
        for (slot, delta) in [(0usize, 1i16), (1, 1)] {
            let mut rows = r48.clone();
            let mut bad_pub = p48.clone();
            bad_pub.blocks[7][slot] += delta;
            for (w, cw) in verbatim_jpeg::witness::coef_words(&bad_pub.blocks[7]).into_iter().enumerate() {
                write_u128(row_word(&c48, &mut rows, Kind::FdctY, 5, &format!("in_{}", 4 + w)), cw);
            }
            assert!(verify_circuit(&c48, &bad_pub, &pr48).is_err());
            assert!(prove_rows(&c48, &rows, &bad_pub).is_none());
        }
    }

    // 7. Wrong public quantization table rejected by verifier.
    {
        let mut h = stmt_hs.header.clone();
        let dqt = h.segments.iter_mut().find(|s| s.marker == 0xDB).unwrap();
        dqt.payload.as_mut().unwrap()[10] += 1;
        let other = EditStatement { header: h, edit: edit_hs.clone(), nu: None };
        assert!(other.verify(&pub_hs, &proof_hs).is_err());
    }

    // 8. Preconditions: box rejects an odd-height 4:4:4 source; half-scale rejects odd dimensions (across 4:2:0,
    //    4:2:2, and 4:4:4), factor 3, --filter without --resize, and --resize --filter halfscale
    //    --grayscale.
    {
        let setup_err = |f: &[u8], e: Edit| -> String {
            let h = PublicHeader::from_file(f, &[]).unwrap();
            let stmt = EditStatement { header: h, edit: e, nu: None };
            match stmt.setup() {
                Ok(_) => panic!("invalid edit accepted"),
                Err(err) => err,
            }
        };
        let _ = setup_err(&pillow_jpeg(64, 41, 75, 0, 0, 0), edit_box.clone());
        for ss in [2u32, 1, 0] {
            let _ = setup_err(&pillow_jpeg(41, 64, 75, ss, 0, 0), edit_hs.clone());
            let _ = setup_err(&pillow_jpeg(64, 41, 75, ss, 0, 0), edit_hs.clone());
        }
        let _ = setup_err(&file, Edit::resize_with_filter(3, ResizeFilter::HalfScaleIdct));
        let mut gray = edit_hs.clone();
        gray.grayscale = true;
        let _ = setup_err(&file, gray);

        let src = fresh_tmp("hs_precond.jpg");
        std::fs::write(&src, &file).unwrap();
        assert!(!run("prove-edit", &[src.to_str().unwrap(), "--filter", "halfscale", "--grayscale"]).0);
        assert!(!run("prove-edit", &[src.to_str().unwrap(), "--resize", "2", "--filter", "halfscale", "--grayscale"]).0);
    }

    flock_core::scratch::clear();
}

/// Build a deterministic 4:2:0 baseline JPEG with optional `APP11` excluded segment and optional
/// `DRI` restart interval (`Some(ri)` emits `FF DD 00 04 ri` and `RSTm` markers).
fn build_420_dri_jpeg(
    w: u16,
    h: u16,
    dri: Option<u16>,
    app11_body_len: usize,
) -> (Vec<u8>, Vec<(usize, usize)>) {
    let mut hdr = vec![0xFF, 0xD8];
    let mut exclusions = Vec::new();
    if app11_body_len > 0 {
        let off = hdr.len();
        hdr.extend([0xFF, APP11]);
        hdr.extend(((2 + app11_body_len) as u16).to_be_bytes());
        hdr.extend((0..app11_body_len).map(|i| ((i * 29 + 7) & 0xFF) as u8));
        exclusions.push((off, hdr.len() - off));
    }
    if let Some(ri) = dri {
        hdr.extend([0xFF, DRI, 0x00, 0x04]);
        hdr.extend(ri.to_be_bytes());
    }
    for (id, val) in [(0u8, 8u8), (1u8, 10u8)] {
        hdr.extend([0xFF, 0xDB, 0x00, 67, id]);
        hdr.extend([val; 64]);
    }
    hdr.extend([0xFF, 0xC0, 0x00, 17, 8]);
    hdr.extend(h.to_be_bytes());
    hdr.extend(w.to_be_bytes());
    hdr.extend([3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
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
    let parsed = parse_jpeg(&skel).expect("parse header skeleton");
    let tables = EncodeTables::from_parsed(&parsed);
    let y_dqt = [8u16; 64];
    let c_dqt = [10u16; 64];

    let mut state = 0x5eed_cafe_1234_5678u64;
    let mut data = Vec::with_capacity(w as usize * h as usize * 3);
    for y in 0..h as usize {
        for x in 0..w as usize {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = ((state >> 8) % 91) as i32 - 45;
            let stripe = if (x + y) % 7 == 0 { 65 } else { 0 };
            for base in [
                ((x * 11 + y * 5) % 256) as i32,
                ((x * x + y * 3) % 256) as i32,
                ((y * 13 + x * 7) % 256) as i32,
            ] {
                data.push((base + noise + stripe).clamp(0, 255) as u8);
            }
        }
    }
    let img = RgbImage { width: w as u32, height: h as u32, data };
    let blocks = encode_rgb_blocks(&img, Sampling::Yuv420, &y_dqt, &c_dqt);
    let enc = encode_tokens(&blocks, &tables).expect("encode_tokens");
    let ecs = restuff_ecs(&enc.bytes, &enc.restart_byte_offsets);
    hdr.extend(ecs);
    hdr.extend([0xFF, 0xD9]);
    (hdr, exclusions)
}

#[test]
fn halfscale_edge_modes_dri_window_and_boxes() {
    let _slot = crate::common::test_slot();
    let edit_hs = Edit::resize_with_filter(2, ResizeFilter::HalfScaleIdct);

    // 1. `34x18` (`src_w % 16 == 2, src_h % 16 == 2` -> `out = 17x9`, luma `vw = 1, vh = 1`
    //    and chroma `cw = 1`): exercises `Edge { allow_dummy: true }` for Y and
    //    `Edge { allow_dummy: false }` for C.
    {
        let file = pillow_jpeg(34, 18, 75, 2, 0, 0);
        let (stmt, public, proof) = prove_edit(&file, &[], edit_hs.clone()).expect("prove 34x18 hs");
        let (params, c) = stmt.setup().unwrap();
        let rp = c.layout.plan.resize.as_ref().unwrap();
        assert_eq!(rp.halfscale_y_mode(), FourTileMode::Edge { allow_dummy: true });
        assert_eq!(rp.halfscale_c_mode(), FourTileMode::Edge { allow_dummy: false });
        assert_eq!(c.rows(Kind::Pixel), 0);
        verify_circuit(&c, &public, &proof).expect("verify 34x18 hs");
        let published = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
        let reference = jpeg_ref::resize::resize_halfscale(&file, 2).unwrap();
        assert_eq!(public.blocks, reference.blocks);
        assert_eq!(
            published,
            jpeg_ref::resize::resize_jpeg_with_filter(
                &file,
                2,
                jpeg_ref::resize::ResizeFilter::HalfScaleIdct,
            )
            .unwrap()
        );
        stmt.verify_published(ProofMode::default(), &public.digest, &published, &EditProof::Clear(proof))
            .expect("verify_published 34x18 hs");
        flock_core::scratch::clear();
    }

    // 2. `32x16` (`out = 16x8`, `out_c = 8x4`): exercises `DummyOnly` for Y and
    //    `BottomHalfOnly` for C (exact mode pair used by 12.5 MP `3072x4080`).
    {
        let file = pillow_jpeg(32, 16, 75, 2, 0, 0);
        let (stmt, public, proof) = prove_edit(&file, &[], edit_hs.clone()).expect("prove 32x16 hs");
        let (params, c) = stmt.setup().unwrap();
        let rp = c.layout.plan.resize.as_ref().unwrap();
        assert_eq!(rp.halfscale_y_mode(), FourTileMode::DummyOnly);
        assert_eq!(rp.halfscale_c_mode(), FourTileMode::BottomHalfOnly);
        assert_eq!(c.rows(Kind::Pixel), 0);
        verify_circuit(&c, &public, &proof).expect("verify 32x16 hs");
        let published = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
        let reference = jpeg_ref::resize::resize_halfscale(&file, 2).unwrap();
        assert_eq!(public.blocks, reference.blocks);
        stmt.verify_published(ProofMode::default(), &public.digest, &published, &EditProof::Clear(proof))
            .expect("verify_published 32x16 hs");
        flock_core::scratch::clear();
    }

    // 3. DRI restart intervals (`DRI = 2` on `64x48` 4:2:0, 12 source MCUs -> 5 restarts) +
    //    MCU-aligned crop window `(16, 16, 32, 32)` in both clear and ZK modes.
    {
        let (file, excl) = build_420_dri_jpeg(64, 48, Some(2), 180);
        let edit_win = Edit {
            rotate: None,
            crop: Some(CropRect { x: 16, y: 16, w: 32, h: 32 }),
            grayscale: false,
            redact: Vec::new(),
            resize: Some(2),
            resize_filter: ResizeFilter::HalfScaleIdct,
            quant: None,
            tone: None,
        };
        let parsed = parse_jpeg(&file).unwrap();
        assert_eq!(parsed.restart_interval, 2);
        let src_blocks = decode_ecs(&file, &parsed).unwrap().blocks;
        let expected = jpeg_ref::resize::resize_halfscale_window_blocks(
            &parsed,
            &src_blocks,
            2,
            (16, 16, 32, 32),
            None,
        )
        .expect("jpeg-ref halfscale window on DRI");

        let (stmt, public, proof) = prove_edit(&file, &excl, edit_win.clone()).expect("clear DRI+win hs");
        let (params, c) = stmt.setup().unwrap();
        assert_eq!(c.rows(Kind::Restart), 5);
        assert_eq!(c.rows(Kind::Pixel), 0);
        assert_eq!(public.blocks, expected.blocks);
        let published = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
        assert_eq!(parse_jpeg(&published).unwrap().restart_interval, 0);
        stmt.verify_published(ProofMode::default(), &public.digest, &published, &EditProof::Clear(proof))
            .expect("verify_published clear DRI+win hs");

        let (stmt_zk, pub_zk, bundle_zk) = prove_edit_zk(&file, &excl, edit_win).expect("zk DRI+win hs");
        assert_eq!(pub_zk.blocks, expected.blocks);
        stmt_zk
            .verify_published(
                ProofMode::ZeroKnowledge,
                &pub_zk.digest,
                &published,
                &EditProof::Zk(bundle_zk),
            )
            .expect("verify_published zk DRI+win hs");
        flock_core::scratch::clear();
    }

    // 4. Per-segment `c2pa.hash.boxes` with an excluded `APP11` manifest segment in clear and ZK modes.
    {
        let (file, excl) = build_420_dri_jpeg(48, 32, None, 180);
        let hdr = PublicHeader::from_file(&file, &excl).unwrap();
        let mut boxes = vec![(0usize, 2usize)];
        for seg in &hdr.segments {
            if seg.marker == APP11 {
                continue;
            }
            if seg.marker == SOS {
                boxes.push((seg.offset, hdr.eoi - seg.offset));
            } else {
                boxes.push((seg.offset, seg.end() - seg.offset));
            }
        }
        boxes.push((hdr.eoi, 2));

        let reference = jpeg_ref::resize::resize_halfscale(&file, 2).unwrap();
        for mode in [ProofMode::default(), ProofMode::ZeroKnowledge] {
            let (stmt, pub_b, proof_b) = prove_edit_boxes_mode(
                &file,
                &excl,
                Some(hdr.eoi + 2),
                &boxes,
                edit_hs.clone(),
                mode,
            )
            .expect("prove_edit_boxes_mode halfscale");
            assert_eq!(pub_b.blocks, reference.blocks);
            let (params, c) = stmt.setup_mode(mode).unwrap();
            assert_eq!(c.rows(Kind::Pixel), 0);
            let published = c.layout.plan.write_jpeg(&params, &pub_b.blocks).unwrap();
            stmt.verify_published_boxes(mode, &pub_b.box_digests, &published, &proof_b)
                .expect("verify_published_boxes halfscale");

            // Tampered output block rejected under `c2pa.hash.boxes`.
            let mut bad_blocks = pub_b.blocks.clone();
            bad_blocks[0][0] += 1;
            let bad_jpg = c.layout.plan.write_jpeg(&params, &bad_blocks).unwrap();
            assert!(
                stmt.verify_published_boxes(mode, &pub_b.box_digests, &bad_jpg, &proof_b).is_err(),
                "tampered boxes halfscale output accepted"
            );
            flock_core::scratch::clear();
        }
    }
}

#[test]
fn honest_halfscale_444_and_422_clear_and_zk() {
    let _slot = crate::common::test_slot();
    let edit_hs = Edit::resize_with_filter(2, ResizeFilter::HalfScaleIdct);

    // 4:4:4 (subsampling=0) and 4:2:2 (subsampling=1): whole-image 64x64, BottomHalfOnly,
    // DummyOnly (4:2:2), odd-MCU and non-multiple-of-8 half geometries, in clear and ZK modes.
    let cases_444 = [
        (64u32, 64u32, FourTileMode::Plain, FourTileMode::Plain, true),
        (64, 40, FourTileMode::BottomHalfOnly, FourTileMode::BottomHalfOnly, false),
        (40, 24, FourTileMode::Edge { allow_dummy: false }, FourTileMode::Edge { allow_dummy: false }, true),
        (24, 40, FourTileMode::Edge { allow_dummy: false }, FourTileMode::Edge { allow_dummy: false }, false),
        (72, 56, FourTileMode::Edge { allow_dummy: false }, FourTileMode::Edge { allow_dummy: false }, false),
        (42, 26, FourTileMode::Edge { allow_dummy: false }, FourTileMode::Edge { allow_dummy: false }, false),
    ];
    let cases_422 = [
        (64u32, 64u32, FourTileMode::Plain, FourTileMode::Plain, true),
        (48, 32, FourTileMode::DummyOnly, FourTileMode::Edge { allow_dummy: false }, false),
        (64, 40, FourTileMode::BottomHalfOnly, FourTileMode::BottomHalfOnly, false),
        (40, 24, FourTileMode::Edge { allow_dummy: true }, FourTileMode::Edge { allow_dummy: false }, true),
        (24, 40, FourTileMode::Edge { allow_dummy: false }, FourTileMode::Edge { allow_dummy: false }, false),
        (72, 56, FourTileMode::Edge { allow_dummy: true }, FourTileMode::Edge { allow_dummy: false }, false),
        (42, 26, FourTileMode::Edge { allow_dummy: true }, FourTileMode::Edge { allow_dummy: false }, false),
    ];

    for (tag, ss, sampling, nb, cases) in [
        ("444", 0u32, Sampling::Yuv444, 3usize, &cases_444[..]),
        ("422", 1u32, Sampling::Yuv422, 4usize, &cases_422[..]),
    ] {
        for &(w, h, want_y_mode, want_c_mode, run_zk) in cases {
            let file = pillow_jpeg(w, h, 75, ss, 520, 100);
            let excl = [app1_excl(&file)];
            let excl_arg = format!("{}:{}", excl[0].0, excl[0].1);
            let name = format!("hs_{tag}_{w}x{h}");

            let (stmt, public, proof) = prove_edit(&file, &excl, edit_hs.clone())
                .unwrap_or_else(|e| panic!("{name}: prove_edit failed: {e}"));
            assert_eq!(public.digest, reference_digest(&file, &excl));
            let (params, c) = stmt.setup().unwrap();
            let rp = c.layout.plan.resize.as_ref().unwrap();
            assert_eq!(rp.nb, nb, "{name}: unexpected nb");
            assert_eq!(rp.halfscale_y_mode(), want_y_mode, "{name}: unexpected y_mode");
            assert_eq!(rp.halfscale_c_mode(), want_c_mode, "{name}: unexpected c_mode");
            assert_eq!(c.rows(Kind::Pixel), 0, "{name}: must not allocate Pixel rows");
            assert_eq!(c.rows(Kind::PixelEdge), 0, "{name}: must not allocate PixelEdge rows");
            for b in nb..6 {
                assert_eq!(c.rows(Kind::dq(b)), 0, "{name}: unused Dq block {b} must have 0 rows");
            }

            verify_circuit(&c, &public, &proof).expect("honest halfscale proof rejected");
            let plan = &c.layout.plan;
            let published = plan.write_jpeg(&params, &public.blocks).expect("write jpeg");
            plan.check_file(&published, &params, &public.blocks).expect("file check");

            let out_parsed = parse_jpeg(&published).expect("parse published jpeg");
            assert_eq!(out_parsed.sof.sampling, sampling, "{name}: output sampling changed");
            assert_eq!((out_parsed.sof.width as u32, out_parsed.sof.height as u32), (w / 2, h / 2));

            let reference = jpeg_ref::resize::resize_halfscale(&file, 2).expect("jpeg-ref halfscale");
            assert_eq!(public.blocks, reference.blocks, "{name}: blocks differ from jpeg-ref");
            let ref_file = jpeg_ref::resize::resize_jpeg_with_filter(
                &file,
                2,
                jpeg_ref::resize::ResizeFilter::HalfScaleIdct,
            )
            .expect("jpeg-ref halfscale file");
            assert_eq!(published, ref_file, "{name}: published JPEG differs from jpeg-ref");

            let v = stmt
                .verify_published(ProofMode::default(), &public.digest, &published, &EditProof::Clear(proof))
                .expect("verify_published");
            assert_eq!(v.blocks, public.blocks);

            if run_zk {
                let src = fresh_tmp(&format!("{name}.zk.jpg"));
                std::fs::write(&src, &file).unwrap();
                let (proof_p, out_p) = (
                    fresh_tmp(&format!("{name}.zk.bin")),
                    fresh_tmp(&format!("{name}.zk.out.jpg")),
                );
                let (s, p_, e) = (src.to_str().unwrap(), proof_p.to_str().unwrap(), out_p.to_str().unwrap());
                let (ok, stdout, stderr) = run(
                    "prove-edit",
                    &[
                        s,
                        "--exclude",
                        &excl_arg,
                        "--resize",
                        "2",
                        "--filter",
                        "halfscale",
                        "--zk",
                        "--proof-out",
                        p_,
                        "--out",
                        e,
                    ],
                );
                assert!(ok, "{name}: prove-edit --filter halfscale --zk failed: {stdout}\n{stderr}");
                assert!(stdout.contains("(accepted)"));
                assert_eq!(std::fs::read(&out_p).unwrap(), published, "{name}: ZK published file differs");

                let stmt_p = format!("{p_}.json");
                let (ok, stdout, stderr) =
                    run("verify-edit", &[p_, &stmt_p, e, "--mode", "zk", "--filter", "halfscale"]);
                assert!(ok && stdout.contains("accepted"), "{name}: verify-edit rejected honest ZK: {stderr}");

                let (ok, _, _) = run("verify-edit", &[p_, &stmt_p, e, "--mode", "zk", "--filter", "box"]);
                assert!(!ok, "{name}: verify-edit --filter box accepted a halfscale bundle");
            }
            flock_core::scratch::clear();
        }
    }

    // MCU-aligned crop windows with custom output quality on 4:4:4 and 4:2:2 (clear + ZK).
    for (tag, ss, rect) in [
        ("444", 0u32, CropRect { x: 8, y: 16, w: 40, h: 24 }),
        ("422", 1u32, CropRect { x: 16, y: 8, w: 32, h: 40 }),
    ] {
        let file = pillow_jpeg(64, 64, 75, ss, 0, 0);
        let edit_win = Edit {
            rotate: None,
            crop: Some(rect),
            grayscale: false,
            redact: Vec::new(),
            resize: Some(2),
            resize_filter: ResizeFilter::HalfScaleIdct,
            quant: Some(OutputQuant::Quality(60)),
            tone: None,
        };
        let parsed = parse_jpeg(&file).unwrap();
        let decoded = decode_ecs(&file, &parsed).unwrap();
        let q60 = OutputQuant::Quality(60).tables().unwrap();
        let reference = jpeg_ref::resize::resize_halfscale_window_blocks(
            &parsed,
            &decoded.blocks,
            2,
            (rect.x, rect.y, rect.w, rect.h),
            Some(&q60),
        )
        .expect("jpeg-ref halfscale window");

        let (stmt, public, proof) = prove_edit(&file, &[], edit_win.clone())
            .unwrap_or_else(|e| panic!("hs_{tag}_win clear: {e}"));
        let (params, c) = stmt.setup().unwrap();
        verify_circuit(&c, &public, &proof).expect("verify crop+halfscale clear");
        assert_eq!(public.blocks, reference.blocks, "hs_{tag}_win: blocks differ from jpeg-ref");
        let published = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
        stmt.verify_published(ProofMode::default(), &public.digest, &published, &EditProof::Clear(proof))
            .expect("verify_published crop+halfscale clear");

        let (stmt_zk, pub_zk, bundle_zk) = prove_edit_zk(&file, &[], edit_win)
            .unwrap_or_else(|e| panic!("hs_{tag}_win zk: {e}"));
        assert_eq!(pub_zk.blocks, reference.blocks);
        stmt_zk
            .verify_published(
                ProofMode::ZeroKnowledge,
                &pub_zk.digest,
                &published,
                &EditProof::Zk(bundle_zk),
            )
            .expect("verify_published crop+halfscale zk");
        flock_core::scratch::clear();
    }
}

#[test]
fn halfscale_444_and_422_negatives() {
    let _slot = crate::common::test_slot();
    crate::common::quiet_panics();
    let edit_hs = Edit::resize_with_filter(2, ResizeFilter::HalfScaleIdct);
    let edit_box = Edit::resize(2);

    for (tag, ss, nb) in [("444", 0u32, 3usize), ("422", 1u32, 4usize)] {
        let file = pillow_jpeg(64, 64, 75, ss, 520, 37);
        let excl = [app1_excl(&file)];

        let (stmt_hs, pub_hs, proof_hs) = prove_edit(&file, &excl, edit_hs.clone()).expect("prove hs");
        let (params_hs, c_hs) = stmt_hs.setup().unwrap();
        verify_circuit(&c_hs, &pub_hs, &proof_hs).expect("honest hs proof");

        let honest_wit = Witness::new(&file, &c_hs.layout).unwrap();
        let honest_rows = c_hs.slot_rows(&c_hs.run(&honest_wit));
        let y_per_mcu = nb - 2;

        // 1. Flipped output coefficient (+1 / -1 on DC and AC of Y and Cb blocks): rejected by
        //    verifier, prover witness, FDCT row constraints, and published file check.
        for d in [1i16, -1] {
            for (blk, z) in [(0usize, 0usize), (y_per_mcu, 1), (nb * 2 + y_per_mcu, 5)] {
                let mut p = pub_hs.clone();
                p.blocks[blk][z] += d;
                assert!(verify_circuit(&c_hs, &p, &proof_hs).is_err(), "{tag}: tampered output accepted");
                let mut wit = honest_wit.clone();
                wit.out_blocks[blk][z] += d;
                assert!(prove_wit(&c_hs, &wit, &p).is_none(), "{tag}: prover accepted tampered output");
                let mut rows = honest_rows.clone();
                let (om, b) = (blk / nb, blk % nb);
                let at = circuits_pixel::quant::coef_bit(z);
                let mag = p.blocks[blk][z].unsigned_abs() as u64;
                let (kind, row) = if b < y_per_mcu {
                    (Kind::FdctY, y_per_mcu * om + b)
                } else {
                    (Kind::FdctCb, 2 * om + (b - y_per_mcu))
                };
                let wd = row_word(&c_hs, &mut rows, kind, row, &format!("in_{}", 4 + at / 128));
                assert!(at % 128 + if z == 0 { 12 } else { 11 } <= 128);
                set_bits(wd, at % 128, 1, (p.blocks[blk][z] < 0) as u64);
                set_bits(wd, at % 128 + 1, if z == 0 { 11 } else { 10 }, mag);
                assert!(prove_rows(&c_hs, &rows, &p).is_none(), "{tag}: FDCT row accepted tampered output");
                let bad_jpg = c_hs.layout.plan.write_jpeg(&params_hs, &p.blocks).unwrap();
                assert!(
                    stmt_hs
                        .verify_published(
                            ProofMode::default(),
                            &pub_hs.digest,
                            &bad_jpg,
                            &EditProof::Clear(proof_hs.clone()),
                        )
                        .is_err(),
                    "{tag}: verify_published accepted tampered output"
                );
            }
        }

        // 2. Adaptive tile wiring forgery: perturb FdctY row 0 `in_0`, recompute block 0 so local
        //    FDCT constraints pass; copy constraint wiring must reject at verifier.
        {
            let tables = c_hs.layout.plan.resize.as_ref().unwrap().tables;
            let mut rows = honest_rows.clone();
            xor(row_word(&c_hs, &mut rows, Kind::FdctY, 0, "in_0"), 7);
            let tiles: [u128; 4] = std::array::from_fn(|i| {
                read_u128(*row_word(&c_hs, &mut rows, Kind::FdctY, 0, &format!("in_{i}")))
            });
            let forged_blk = circuits_pixel::resize::fdct_quant_4tile_block(&tiles, 8, 8, &tables[0]);
            for (w, cw) in verbatim_jpeg::witness::coef_words(&forged_blk).into_iter().enumerate() {
                write_u128(row_word(&c_hs, &mut rows, Kind::FdctY, 0, &format!("in_{}", 4 + w)), cw);
            }
            let mut forged_pub = pub_hs.clone();
            forged_pub.blocks[0] = forged_blk;
            let forged_proof = prove_rows(&c_hs, &rows, &forged_pub)
                .expect("recomputed FdctY row should pass local constraints");
            assert!(
                verify_circuit(&c_hs, &forged_pub, &forged_proof).is_err(),
                "{tag}: tile wiring mismatch accepted"
            );
        }

        // 3. Wrong statement / filter binding:
        //    - Wrong public DQT rejected.
        //    - Wrong edit statement (e.g., grayscale or box on 4:2:2) rejected.
        {
            let mut h = stmt_hs.header.clone();
            let dqt = h.segments.iter_mut().find(|s| s.marker == 0xDB).unwrap();
            dqt.payload.as_mut().unwrap()[10] += 1;
            let bad_dqt = EditStatement { header: h, edit: edit_hs.clone(), nu: None };
            assert!(bad_dqt.verify(&pub_hs, &proof_hs).is_err(), "{tag}: wrong DQT accepted");

            let wrong_edit = EditStatement {
                header: stmt_hs.header.clone(),
                edit: Edit::grayscale(),
                nu: None,
            };
            assert!(wrong_edit.verify(&pub_hs, &proof_hs).is_err(), "{tag}: grayscale statement accepted hs proof");

            {
                // 4:2:2 and 4:4:4 64x64 are valid under both box and half-scale: cross-filter
                // statements must reject each other's proofs in both clear and ZK modes.
                let (stmt_box, pub_box, proof_box) = prove_edit(&file, &excl, edit_box.clone()).expect("prove box");
                let (_, c_box) = stmt_box.setup().unwrap();
                assert_ne!(c_hs.circuit_digest(), c_box.circuit_digest());
                assert!(stmt_box.verify(&pub_hs, &proof_hs).is_err(), "{tag}: box statement accepted hs proof");
                assert!(stmt_box.verify(&pub_box, &proof_hs).is_err(), "{tag}: box statement accepted hs proof with box public");
                assert!(stmt_hs.verify(&pub_box, &proof_box).is_err(), "{tag}: hs statement accepted box proof");
                assert!(stmt_hs.verify(&pub_hs, &proof_box).is_err(), "{tag}: hs statement accepted box proof with hs public");

                let (stmt_hs_zk, pub_hs_zk, bundle_hs) = prove_edit_zk(&file, &excl, edit_hs.clone()).expect("zk hs");
                let (stmt_box_zk, pub_box_zk, bundle_box) = prove_edit_zk(&file, &excl, edit_box.clone()).expect("zk box");
                let (_, c_hs_zk) = stmt_hs_zk.setup_mode(ProofMode::ZeroKnowledge).unwrap();
                let (_, c_box_zk) = stmt_box_zk.setup_mode(ProofMode::ZeroKnowledge).unwrap();
                // Half-scale keeps the source sampling (4:2:2: 32 blocks, 4:4:4: 48 blocks) while box
                // outputs 4:2:0 (24 blocks), so cross-filter public block lists are rejected at
                // segment construction and cross-filter proofs are rejected even with
                // matching-shape public segments.
                assert!(c_box_zk.public_segment(&pub_hs_zk.digest, &pub_hs_zk.blocks).is_err());
                assert!(c_hs_zk.public_segment(&pub_box_zk.digest, &pub_box_zk.blocks).is_err());
                assert!(c_box_zk
                    .verify_segment_zk(&c_box_zk.public_segment(&pub_box_zk.digest, &pub_box_zk.blocks).unwrap(), &bundle_hs)
                    .is_err());
                assert!(c_hs_zk
                    .verify_segment_zk(&c_hs_zk.public_segment(&pub_hs_zk.digest, &pub_hs_zk.blocks).unwrap(), &bundle_box)
                    .is_err());
            }
        }
        flock_core::scratch::clear();
    }

    // 4. 4:2:2 odd-width dummy luma block tampering on 48x32 (out 24x16, out_mcu_cols = 2;
    //    Y1 of output MCU (1, 0) is dummy: block 5, FdctY row 3).
    {
        let f48 = pillow_jpeg(48, 32, 75, 1, 0, 0);
        let (s48, p48, pr48) = prove_edit(&f48, &[], edit_hs).expect("prove 422 48x32 hs");
        let (_, c48) = s48.setup().unwrap();
        let w48 = Witness::new(&f48, &c48.layout).unwrap();
        let r48 = c48.slot_rows(&c48.run(&w48));
        for (slot, delta) in [(0usize, 1i16), (1, 1)] {
            let mut rows = r48.clone();
            let mut bad_pub = p48.clone();
            bad_pub.blocks[5][slot] += delta;
            for (w, cw) in verbatim_jpeg::witness::coef_words(&bad_pub.blocks[5]).into_iter().enumerate() {
                write_u128(row_word(&c48, &mut rows, Kind::FdctY, 3, &format!("in_{}", 4 + w)), cw);
            }
            assert!(verify_circuit(&c48, &bad_pub, &pr48).is_err());
            assert!(prove_rows(&c48, &rows, &bad_pub).is_none());
        }
        flock_core::scratch::clear();
    }
}
