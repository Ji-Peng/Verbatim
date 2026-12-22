//! Rotation proof and public-file checks.

use crate::common::{fresh_tmp, python, reencode_with_blocks, test_slot};
use jpeg_ref::{entropy::decode_ecs, parse::parse_jpeg};
use verbatim_jpeg::{CropRect, Edit, EditStatement, ProofMode, PublicHeader, prove_edit_mode_with_nu};

fn fixture(subsampling: u8) -> Vec<u8> {
    let path = fresh_tmp("rotate.jpg");
    let script = r#"
from PIL import Image
import sys
im = Image.new('RGB', (32, 16))
im.putdata([((x*7+y*3)%256, (x*5+y*9)%256, (x*2+y*11)%256) for y in range(16) for x in range(32)])
im.save(sys.argv[1], quality=85, subsampling=int(sys.argv[2]))
"#;
    python(script, &[path.to_string_lossy().into_owned(), subsampling.to_string()]);
    std::fs::read(path).unwrap()
}

fn edit(angle: u16) -> Edit {
    Edit { rotate: Some(angle), ..Edit::compose(None, false, Vec::new()) }
}

fn prove_rotate(mode: ProofMode) {
    let file = fixture(2);
    let (stmt, public, proof) = prove_edit_mode_with_nu(&file, &[], edit(90), mode, None).unwrap();
    let params = stmt.header.check().unwrap();
    let plan = stmt.edit.plan(&params).unwrap();
    let output = plan.write_jpeg(&params, &public.blocks).unwrap();
    stmt.verify_published(mode, &public.digest, &output, &proof).unwrap();
    let parsed = parse_jpeg(&output).unwrap();
    let mut blocks = decode_ecs(&output, &parsed).unwrap().blocks;
    blocks[0][0] += 1;
    let tampered = reencode_with_blocks(&output, &blocks);
    assert!(stmt.verify_published(mode, &public.digest, &tampered, &proof).is_err());
    let mut wrong = stmt.clone();
    wrong.edit.rotate = Some(270);
    assert!(wrong.verify_published(mode, &public.digest, &output, &proof).is_err());
}

#[test]
fn clear() {
    let _slot = test_slot();
    prove_rotate(ProofMode::default());
}

#[test]
fn zk() {
    let _slot = test_slot();
    prove_rotate(ProofMode::ZeroKnowledge);
}

#[test]
fn rejects_422() {
    let _slot = test_slot();
    let file = fixture(1);
    let params = PublicHeader::from_file(&file, &[]).unwrap().check().unwrap();
    assert!(edit(90).plan(&params).unwrap_err().contains("4:2:2"));
}

#[test]
fn circuit_binds_angle() {
    let _slot = test_slot();
    let file = fixture(2);
    let header = PublicHeader::from_file(&file, &[]).unwrap();
    let a = EditStatement { header: header.clone(), edit: edit(90), nu: None };
    let b = EditStatement { header, edit: edit(270), nu: None };
    assert_ne!(a.digest(), b.digest());
    let (_, ca) = a.setup().unwrap();
    let (_, cb) = b.setup().unwrap();
    assert_ne!(ca.circuit_digest(), cb.circuit_digest());
}

#[test]
fn crop_and_all_angles_444() {
    let _slot = test_slot();
    let file = fixture(0);
    let parsed = parse_jpeg(&file).unwrap();
    let source = decode_ecs(&file, &parsed).unwrap().blocks;
    let params = PublicHeader::from_file(&file, &[]).unwrap().check().unwrap();
    let crop = CropRect { x: 8, y: 0, w: 16, h: 8 };
    for angle in [90, 180, 270] {
        let mut edit = edit(angle);
        edit.crop = Some(crop);
        let plan = edit.plan(&params).unwrap();
        let public: Vec<_> = plan.published.iter().map(|b| source[b.mcu * 3 + b.blk]).collect();
        let output = plan.write_jpeg(&params, &public).unwrap();
        assert_eq!(plan.published_from_file(&output, &params).unwrap(), public);
        let decoded = parse_jpeg(&output).unwrap();
        let dims = if angle == 180 { (16, 8) } else { (8, 16) };
        assert_eq!((decoded.sof.width, decoded.sof.height), dims);
        let out_blocks = decode_ecs(&output, &decoded).unwrap().blocks;
        let rotation = match angle {
            90 => jpeg_ref::rotate::Rotation::R90,
            180 => jpeg_ref::rotate::Rotation::R180,
            _ => jpeg_ref::rotate::Rotation::R270,
        };
        let order = if angle == 90 { [1, 2] } else { [2, 1] };
        for (out_mcu, src_mcu) in order.into_iter().enumerate() {
            for component in 0..3 {
                assert_eq!(out_blocks[out_mcu * 3 + component], rotation.block(&source[src_mcu * 3 + component]).unwrap());
            }
        }
        for (src, dst) in parsed.dqt.iter().zip(&decoded.dqt) {
            if let (Some(src), Some(dst)) = (src, dst) {
                let expected = if angle == 180 { src.values_zigzag } else { jpeg_ref::rotate::transpose_table(&src.values_zigzag) };
                assert_eq!(dst.values_zigzag, expected);
            }
        }
    }
}

#[test]
fn positions_420() {
    let _slot = test_slot();
    let file = fixture(2);
    let parsed = parse_jpeg(&file).unwrap();
    let source = decode_ecs(&file, &parsed).unwrap().blocks;
    let params = PublicHeader::from_file(&file, &[]).unwrap().check().unwrap();
    for (angle, mcus, local) in [
        (90, [0, 1], [2, 0, 3, 1, 4, 5]),
        (180, [1, 0], [3, 2, 1, 0, 4, 5]),
        (270, [1, 0], [1, 3, 0, 2, 4, 5]),
    ] {
        let plan = edit(angle).plan(&params).unwrap();
        let output = plan.write_jpeg(&params, &source).unwrap();
        let parsed = parse_jpeg(&output).unwrap();
        let out = decode_ecs(&output, &parsed).unwrap().blocks;
        let r = match angle {
            90 => jpeg_ref::rotate::Rotation::R90,
            180 => jpeg_ref::rotate::Rotation::R180,
            _ => jpeg_ref::rotate::Rotation::R270,
        };
        for m in 0..2 {
            for b in 0..6 {
                assert_eq!(out[m * 6 + b], r.block(&source[mcus[m] * 6 + local[b]]).unwrap());
            }
        }
    }
}
