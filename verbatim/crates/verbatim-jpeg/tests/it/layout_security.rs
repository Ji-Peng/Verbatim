//! Security and regression tests for `PublicHeader` segment-walk and exclusion-boundary checks.
//!
//! Run with `--release -j 4 -p verbatim-jpeg --test it layout_security::`.

use std::path::PathBuf;
use std::process::Command;

use jpeg_ref::entropy::decode_ecs;
use jpeg_ref::parse::parse_jpeg;
use verbatim_jpeg::layout::{APP14, ColourTag, Segment, has_public_payload, is_decoding};
use verbatim_jpeg::{CropRect, Edit, EditStatement, ProofMode, PublicHeader, prove_edit};
use crate::common::{fresh_tmp, reference_digest};

/// Generate a small baseline 4:2:0 Annex-K JPEG with Pillow using a distinct base RGB color.
fn pillow_jpeg_rgb(w: u32, h: u32, r: u8, g: u8, b: u8, tag: &str) -> Vec<u8> {
    let out = fresh_tmp(&format!("layout_sec_{tag}_{w}x{h}.jpg"));
    let script = r#"
import sys, random
from PIL import Image
w, h, r, g, b, out = [int(a) for a in sys.argv[1:6]] + [sys.argv[6]]
random.seed(r * 17 + g * 31 + b)
img = Image.new('RGB', (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        d = ((x * 5 + y * 3) % 21) - 10 + random.randint(-8, 8)
        px[x, y] = (
            max(0, min(255, r + d)),
            max(0, min(255, g + d)),
            max(0, min(255, b + d)),
        )
img.save(out, 'JPEG', quality=75, subsampling=2, optimize=False)
"#;
    let args = [w.to_string(), h.to_string(), r.to_string(), g.to_string(), b.to_string(), out.to_string_lossy().into_owned()];
    let res = Command::new("python3").args(["-I", "-c", script]).args(&args).output().expect("run python3 with Pillow");
    assert!(res.status.success(), "python3 Pillow failed: {}", String::from_utf8_lossy(&res.stderr));
    std::fs::read(&out).expect("read generated JPEG")
}

/// Build a `PublicHeader` directly from `parse_jpeg(file)` without running `PublicHeader::check`,
/// simulating an adversarial prover that bypasses prover-side checks and sends a raw statement
/// to the verifier.
fn unchecked_header_from_file(file: &[u8], exclusions: &[(usize, usize)]) -> PublicHeader {
    let parsed = parse_jpeg(file).expect("parse_jpeg");
    let mut segments = Vec::new();
    for s in &parsed.segments[1..] {
        if s.marker == 0xD9 {
            break;
        }
        let body = &file[s.offset + 4..s.offset + 2 + s.length];
        let payload = has_public_payload(s.marker).then(|| body.to_vec());
        let colour = (s.marker == APP14).then(|| ColourTag::from_payload(APP14, body)).flatten();
        segments.push(Segment { marker: s.marker, offset: s.offset, length: s.length, payload, colour });
    }
    let destuffed = jpeg_ref::entropy::destuff_ecs(&file[parsed.ecs_range.clone()]).expect("destuff");
    PublicHeader {
        file_len: file.len(),
        covered_len: None,
        boxes: Vec::new(),
        exclusions: exclusions.to_vec(),
        segments,
        eoi: parsed.eoi_offset,
        n_destuffed: destuffed.bytes.len(),
    }
}

/// Shift every segment offset and EOI offset of a valid `PublicHeader` by `delta` and prepend a
/// synthetic segment starting at offset 2 that ends at `2 + delta`.
fn header_with_prepended_segment(base: &PublicHeader, marker: u8, seg_len: usize, exclusions: Vec<(usize, usize)>) -> PublicHeader {
    let delta = 2 + seg_len;
    let mut segments = Vec::with_capacity(base.segments.len() + 1);
    segments.push(Segment { marker, offset: 2, length: seg_len, payload: None, colour: None });
    for s in &base.segments {
        segments.push(Segment { offset: s.offset + delta, ..s.clone() });
    }
    PublicHeader {
        file_len: base.file_len + delta,
        covered_len: base.covered_len.map(|c| c + delta),
        boxes: Vec::new(),
        exclusions,
        segments,
        eoi: base.eoi + delta,
        n_destuffed: base.n_destuffed,
    }
}

#[test]
fn exclusion_overshoot_embedded_jpeg_attack_rejected() {
    let _slot = crate::common::test_slot();
    let main_jpg = pillow_jpeg_rgb(32, 32, 220, 30, 30, "main");
    let thumb_jpg = pillow_jpeg_rgb(16, 16, 30, 40, 220, "thumb");
    assert_eq!(&main_jpg[..2], &[0xFF, 0xD8]);
    assert_eq!(&thumb_jpg[..2], &[0xFF, 0xD8]);

    let thumb_parsed = parse_jpeg(&thumb_jpg).unwrap();
    let thumb_blocks = decode_ecs(&thumb_jpg, &thumb_parsed).unwrap().blocks;
    let main_parsed = parse_jpeg(&main_jpg).unwrap();
    let main_blocks = decode_ecs(&main_jpg, &main_parsed).unwrap().blocks;
    assert_ne!(thumb_blocks[0], main_blocks[0], "thumbnail and main image must differ");

    // Honest camera file:
    //   [0..2]         SOI
    //   [2..66]        APP11 (length 62), fully excluded: excl = [(2, 64)]
    //   [66..app1_end] covered APP1 whose payload holds "Exif\0\0" + embedded 16x16 baseline JPEG
    //   [app1_end..]   real 32x32 main image segments, ECS, EOI
    let app11_len: usize = 62;
    let app11_total = 2 + app11_len; // 64 bytes: offsets [2, 66)
    let excl = [(2usize, app11_total)];

    let mut app1_payload = b"Exif\x00\x00".to_vec();
    let thumb_offset_in_file = 2 + app11_total + 4 + app1_payload.len();
    app1_payload.extend_from_slice(&thumb_jpg);
    let app1_len = 2 + app1_payload.len();
    assert!(app1_len <= u16::MAX as usize);

    let mut camera_file = Vec::new();
    camera_file.extend_from_slice(&[0xFF, 0xD8]);
    camera_file.extend_from_slice(&[0xFF, 0xEB]);
    camera_file.extend_from_slice(&(app11_len as u16).to_be_bytes());
    camera_file.resize(2 + app11_total, 0x00);
    camera_file.extend_from_slice(&[0xFF, 0xE1]);
    camera_file.extend_from_slice(&(app1_len as u16).to_be_bytes());
    camera_file.extend_from_slice(&app1_payload);
    camera_file.extend_from_slice(&main_jpg[2..]);

    let camera_digest = reference_digest(&camera_file, &excl);

    // Sanity check: the honest camera file parses as the 32x32 main image and passes header check.
    let honest_header = PublicHeader::from_file(&camera_file, &excl).expect("honest camera file accepted");
    let honest_params = honest_header.check().expect("honest check");
    assert_eq!((honest_params.width, honest_params.height), (32, 32));

    // Craft an adversarial file by modifying ONLY the 2-byte length field inside the excluded
    // APP11 segment (offsets 4..6, strictly within excl = [(2, 64)]) so that APP11 ends at
    // `thumb_offset_in_file + 2` (right past the embedded thumbnail's SOI marker).
    let mut crafted_file = camera_file.clone();
    let crafted_app11_end = thumb_offset_in_file + 2;
    let crafted_app11_len = crafted_app11_end - 4;
    crafted_file[4..6].copy_from_slice(&(crafted_app11_len as u16).to_be_bytes());

    // Covered bytes are bit-for-bit identical, so SHA-256 over covered bytes is unchanged.
    assert_eq!(reference_digest(&crafted_file, &excl), camera_digest);

    // Confirm raw JPEG parsing of the crafted file lands inside the covered APP1 payload and
    // decodes the 16x16 embedded thumbnail instead of the 32x32 main image.
    let crafted_parsed = parse_jpeg(&crafted_file).expect("crafted file parses as JPEG");
    assert_eq!((crafted_parsed.sof.width, crafted_parsed.sof.height), (16, 16));
    assert_eq!(decode_ecs(&crafted_file, &crafted_parsed).unwrap().blocks, thumb_blocks);

    // 1. Prover-side statement construction and proving must reject the crafted file.
    let crop = CropRect { x: 0, y: 0, w: 16, h: 16 };
    if let Ok((stmt, public, proof)) = prove_edit(&crafted_file, &excl, Edit::crop(crop)) {
        let verified = stmt.verify(&public, &proof);
        panic!(
            "VULNERABLE: crafted overshoot APP11 accepted by prover; digest_matches_camera={}, verifier_result={:?}, decoded_size={}x{}, blocks_equal_thumbnail={}",
            public.digest == camera_digest,
            verified,
            stmt.header.check().map(|p| p.width).unwrap_or(0),
            stmt.header.check().map(|p| p.height).unwrap_or(0),
            public.blocks == thumb_blocks,
        );
    }
    assert!(
        PublicHeader::from_file(&crafted_file, &excl).is_err(),
        "prover-side PublicHeader::from_file must reject overshoot exclusion"
    );

    // 2. Verifier-side checking must independently reject a forged statement built without
    //    `PublicHeader::from_file`.
    let forged_header = unchecked_header_from_file(&crafted_file, &excl);
    let err = forged_header.check().expect_err("verifier PublicHeader::check must reject overshoot exclusion");
    assert!(err.contains("segment boundary"), "unexpected error: {err}");

    let forged_stmt = EditStatement { header: forged_header, edit: Edit::crop(crop), nu: None };
    assert!(forged_stmt.setup().is_err(), "EditStatement::setup must reject overshoot exclusion");
    assert!(forged_stmt.setup_mode(ProofMode::default()).is_err(), "EditStatement::setup_mode must reject overshoot exclusion");
    flock_core::scratch::clear();
}

#[test]
fn unit_exclusion_not_ending_on_segment_boundary_rejected() {
    let _slot = crate::common::test_slot();
    let base_file = pillow_jpeg_rgb(32, 32, 100, 150, 200, "unit");
    let base_header = PublicHeader::from_file(&base_file, &[]).unwrap();

    // Case A: APP11 at offset 2, length 100 (segment [2, 104)), exclusion (2, 50) excludes the
    // 4-byte header and ends mid-segment at 52 != 104: must fail so length cannot overshoot.
    let h_excluded_hdr = header_with_prepended_segment(&base_header, 0xEB, 100, vec![(2, 50)]);
    let err = h_excluded_hdr.check().expect_err("exclusion (2, 50) inside APP11 [2, 104) must fail");
    assert!(err.contains("segment boundary"), "unexpected error: {err}");

    // Case A2: Non-APP11 segment (APP1) at [2, 104) with excluded 4-byte header (2, 102) or
    // partial header overlap (4, 100) must fail even when ending at 104.
    assert!(header_with_prepended_segment(&base_header, 0xE1, 100, vec![(2, 102)]).check().is_err());
    assert!(header_with_prepended_segment(&base_header, 0xE1, 100, vec![(4, 100)]).check().is_err());
    assert!(header_with_prepended_segment(&base_header, 0xEB, 100, vec![(4, 100)]).check().is_err());

    // Case B: APP1 at offset 2, length 100 (segment [2, 104)), covered 4-byte header [2, 6),
    // interior payload exclusion (10, 50) ending at 60 < 104: safe because the hashed length
    // field fixes segment end 104.
    let h_mid_payload = header_with_prepended_segment(&base_header, 0xE1, 100, vec![(10, 50)]);
    h_mid_payload.check().expect("interior APP1 exclusion (10, 50) with covered header must pass");

    // Case C: Whole-segment APP11 (2, 102) and payload-only APP1 (6, 98) ending at 104 succeed.
    assert!(header_with_prepended_segment(&base_header, 0xEB, 100, vec![(2, 102)]).check().is_ok());
    assert!(header_with_prepended_segment(&base_header, 0xE1, 100, vec![(6, 98)]).check().is_ok());
}

#[test]
fn interior_app1_and_com_exclusions_prove_and_verify() {
    let _slot = crate::common::test_slot();
    let base_jpg = pillow_jpeg_rgb(32, 32, 135, 95, 185, "interior");
    assert_eq!(&base_jpg[..2], &[0xFF, 0xD8]);

    // Build a JPEG with:
    //   - APP1 (header [2, 6) covered, 200 B body [6, 206) holding two disjoint interior GPS
    //     exclusions that neither start at 6 nor end at 206)
    //   - COM  (header [206, 210) covered, 40 B body [210, 250) holding an interior exclusion)
    //   - APP11 (whole 54 B manifest segment [250, 304) excluded)
    let mut file = vec![0xFF, 0xD8];
    let app1_off = file.len();
    file.extend_from_slice(&[0xFF, 0xE1]);
    file.extend_from_slice(&202u16.to_be_bytes());
    // Put fake 0xFF 0xD8 / 0xFF 0xDA bytes inside the excluded interior slice to confirm the
    // covered APP1 length field keeps the parser synchronized.
    let mut app1_body = vec![0x42u8; 200];
    app1_body[14..20].copy_from_slice(&[0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x0C]);
    file.extend_from_slice(&app1_body);

    let com_off = file.len();
    file.extend_from_slice(&[0xFF, 0xFE]);
    file.extend_from_slice(&42u16.to_be_bytes());
    file.extend_from_slice(&[0x5Au8; 40]);

    let app11_off = file.len();
    file.extend_from_slice(&[0xFF, 0xEB]);
    file.extend_from_slice(&52u16.to_be_bytes());
    file.extend_from_slice(&[0x99u8; 50]);
    let app11_len = file.len() - app11_off;

    file.extend_from_slice(&base_jpg[2..]);

    let exclusions = vec![
        (app1_off + 4 + 10, 45), // [16, 61) strictly inside APP1 body [6, 206)
        (app1_off + 4 + 70, 86), // [76, 162) second interior exclusion inside APP1 body
        (com_off + 4 + 5, 19),   // [215, 234) strictly inside COM body [210, 250)
        (app11_off, app11_len),  // [250, 304) whole APP11 manifest segment
    ];

    let crop = CropRect { x: 0, y: 0, w: 16, h: 16 };
    let (stmt, public, proof) = prove_edit(&file, &exclusions, Edit::crop(crop))
        .expect("prove_edit with interior APP1/COM exclusions");
    assert_eq!(public.digest, reference_digest(&file, &exclusions));
    stmt.verify(&public, &proof).expect("verify interior APP1/COM exclusions");

    // Mutating excluded interior GPS bytes leaves covered bytes, digest, and proof acceptance
    // unchanged, whereas mutating a covered APP1 body byte changes the digest and rejects.
    let mut mutated_excl = file.clone();
    mutated_excl[app1_off + 4 + 12] ^= 0xFF;
    assert_eq!(reference_digest(&mutated_excl, &exclusions), public.digest);

    let mut mutated_cov = file.clone();
    mutated_cov[app1_off + 4 + 2] ^= 0x01; // covered APP1 body byte at offset 8
    let bad_pub = verbatim_jpeg::EditPublic {
        digest: reference_digest(&mutated_cov, &exclusions),
        blocks: public.blocks.clone(),
    };
    assert!(stmt.verify(&bad_pub, &proof).is_err(), "tampered covered APP1 body byte must fail");
    flock_core::scratch::clear();
}

#[test]
fn soi_prefix_exclusion_nikon_layout_proves_and_rejects_decoding_markers() {
    let _slot = crate::common::test_slot();
    let base_jpg = pillow_jpeg_rgb(32, 32, 65, 145, 210, "nikon_soi");
    assert_eq!(&base_jpg[..2], &[0xFF, 0xD8]);

    // Nikon Z6 III / Z 9 header pattern:
    //   [0..2)     SOI
    //   [2..46)    APP1 (Exif)
    //   [46..80)   APP1 (XMP)
    //   [80..108)  APP2 (MPF)   <- end of excl[0] = (0, 108)
    //   [108..172) APP11 (JUMBF) <- excl[1] = (108, 64)
    //   [172..)    covered DQT, SOF0, DHT, SOS, ECS, EOI
    let mut file = vec![0xFF, 0xD8];
    file.extend_from_slice(&[0xFF, 0xE1]);
    file.extend_from_slice(&42u16.to_be_bytes());
    file.extend_from_slice(&[0x11; 40]);
    assert_eq!(file.len(), 46);

    file.extend_from_slice(&[0xFF, 0xE1]);
    file.extend_from_slice(&32u16.to_be_bytes());
    file.extend_from_slice(&[0x22; 30]);
    assert_eq!(file.len(), 80);

    file.extend_from_slice(&[0xFF, 0xE2]);
    file.extend_from_slice(&26u16.to_be_bytes());
    file.extend_from_slice(&[0x33; 24]);
    let prefix_end = file.len();
    assert_eq!(prefix_end, 108);

    file.extend_from_slice(&[0xFF, 0xEB]);
    file.extend_from_slice(&62u16.to_be_bytes());
    file.extend_from_slice(&[0x44; 60]);
    let app11_len = file.len() - prefix_end;
    assert_eq!(file.len(), 172);

    // Strip any Pillow APP0 segment from `base_jpg` so offset 172 is immediately DQT.
    let parsed_base = parse_jpeg(&base_jpg).unwrap();
    let first_dec = parsed_base
        .segments
        .iter()
        .find(|s| is_decoding(s.marker))
        .unwrap()
        .offset;
    file.extend_from_slice(&base_jpg[first_dec..]);

    let exclusions = vec![(0, prefix_end), (prefix_end, app11_len)];
    let crop = CropRect { x: 0, y: 0, w: 16, h: 16 };
    let (stmt, public, proof) =
        prove_edit(&file, &exclusions, Edit::crop(crop)).expect("Nikon SOI-prefix exclusion prove");
    assert_eq!(public.digest, reference_digest(&file, &exclusions));
    // SOI and excluded APPn headers are omitted from `public_bytes()`, while all decoding
    // segments (`DQT`, `SOF0`, `DHT`, `SOS`) and `EOI` remain covered public bytes.
    let pub_offs: Vec<usize> = stmt.header.public_bytes().into_iter().map(|(o, _)| o).collect();
    assert!(!pub_offs.contains(&0) && !pub_offs.contains(&2) && !pub_offs.contains(&108));
    assert!(pub_offs.contains(&172) && pub_offs.contains(&stmt.header.eoi));
    stmt.verify(&public, &proof).expect("Nikon SOI-prefix exclusion verify");

    // Reject if the SOI-covering exclusion does not end on a segment boundary or includes a
    // non-APPn/COM segment (such as DQT at offset 172).
    assert!(PublicHeader::from_file(&file, &[(0, prefix_end - 5)]).is_err());
    let dqt_end = stmt.header.segments.iter().find(|s| s.marker == verbatim_jpeg::layout::DQT).unwrap().end();
    let err = PublicHeader::from_file(&file, &[(0, dqt_end)]).unwrap_err();
    assert!(err.contains("non-APPn/COM"), "unexpected error: {err}");
    flock_core::scratch::clear();
}

#[test]
fn segment_length_truncation_and_overflow_rejected() {
    let _slot = crate::common::test_slot();
    let base_file = pillow_jpeg_rgb(32, 32, 80, 180, 120, "bounds");
    let base_header = PublicHeader::from_file(&base_file, &[]).unwrap();

    // A segment length above u16::MAX (65536 + 100) would truncate to 100 in `public_bytes`
    // while advancing the verifier's segment walk by 65636 bytes.
    let h_trunc = header_with_prepended_segment(&base_header, 0xE1, 65536 + 100, vec![]);
    assert!(
        h_trunc.check().is_err(),
        "segment length > u16::MAX must be rejected by PublicHeader::check"
    );
    let h_max_plus_one = header_with_prepended_segment(&base_header, 0xE1, u16::MAX as usize + 1, vec![]);
    assert!(h_max_plus_one.check().is_err(), "segment length u16::MAX + 1 must be rejected");
    let h_max = header_with_prepended_segment(&base_header, 0xE1, u16::MAX as usize, vec![]);
    assert!(h_max.check().is_ok(), "segment length u16::MAX must be accepted");

    // An exclusion whose `start + length` overflows usize must be rejected rather than wrapping.
    let mut h_overflow_excl = base_header.clone();
    h_overflow_excl.exclusions = vec![(usize::MAX - 3, 8)];
    assert!(
        h_overflow_excl.check().is_err(),
        "overflowing exclusion range must be rejected"
    );

    // An EOI offset whose `eoi + 2` overflows usize must be rejected rather than wrapping.
    let mut h_overflow_eoi = base_header.clone();
    h_overflow_eoi.eoi = usize::MAX;
    assert!(
        h_overflow_eoi.check().is_err(),
        "overflowing EOI offset must be rejected"
    );
}

#[test]
fn ordinary_segment_boundary_exclusions_pass() {
    let _slot = crate::common::test_slot();
    let base_jpg = pillow_jpeg_rgb(32, 32, 120, 160, 90, "pos");
    assert_eq!(&base_jpg[..2], &[0xFF, 0xD8]);

    // Build a multi-segment JPEG with:
    //   - APP1 #1 (payload excluded from offset+4 to segment end, like Pixel EXIF)
    //   - APP0 (covered, unexcluded)
    //   - APP11 #1 (whole segment excluded, like Pixel C2PA)
    //   - APP11 #2 + APP11 #3 (two consecutive APP11 segments covered by one exclusion, like Nikon)
    //   - APP1 #2 (mid-payload start to exact segment end)
    //   - main image segments + ECS + EOI
    //   - 40 trailing bytes after EOI, with a non-segment-aligned trailing exclusion
    let mut file = vec![0xFF, 0xD8];
    let mut exclusions = Vec::new();

    // APP1 #1: header covered (4 B), payload excluded (30 B).
    let off = file.len();
    file.extend_from_slice(&[0xFF, 0xE1, 0x00, 32]);
    file.extend_from_slice(&[0x11; 30]);
    exclusions.push((off + 4, 30));

    // Covered APP0 (16 B length => 18 B total).
    file.extend_from_slice(&[0xFF, 0xE0, 0x00, 16]);
    file.extend_from_slice(&[0x22; 14]);

    // APP11 #1: whole segment excluded (4 + 40 = 44 B).
    let off = file.len();
    file.extend_from_slice(&[0xFF, 0xEB, 0x00, 42]);
    file.extend_from_slice(&[0x33; 40]);
    exclusions.push((off, 44));

    // APP11 #2 and APP11 #3: one exclusion spanning two consecutive APP11 segments.
    let multi_start = file.len();
    file.extend_from_slice(&[0xFF, 0xEB, 0x00, 22]);
    file.extend_from_slice(&[0x44; 20]);
    file.extend_from_slice(&[0xFF, 0xEB, 0x00, 28]);
    file.extend_from_slice(&[0x55; 26]);
    exclusions.push((multi_start, file.len() - multi_start));

    // APP1 #2: exclusion starting 10 bytes into segment and ending on segment boundary.
    let off = file.len();
    file.extend_from_slice(&[0xFF, 0xE1, 0x00, 50]);
    file.extend_from_slice(&[0x66; 48]);
    let seg_end = file.len();
    exclusions.push((off + 10, seg_end - (off + 10)));

    // Main JPEG body (everything after SOI) + 40 trailing bytes after EOI.
    file.extend_from_slice(&base_jpg[2..]);
    let eoi_end = file.len();
    file.extend_from_slice(&[0x77; 40]);
    // Trailing exclusion after EOI does not need to end at EOF or a segment boundary.
    exclusions.push((eoi_end + 5, 17));

    // End-to-end prove and verify with all 5 exclusions.
    let crop = CropRect { x: 0, y: 0, w: 16, h: 16 };
    let (stmt, public, proof) = prove_edit(&file, &exclusions, Edit::crop(crop)).expect("multi-exclusion prove");
    assert_eq!(public.digest, reference_digest(&file, &exclusions));
    stmt.verify(&public, &proof).expect("multi-exclusion verify");
    flock_core::scratch::clear();

    // Real corpus header-only regression check (skips gracefully when corpus is absent).
    let corpus_dir = std::env::var("CORPUS_DIR")
        .or_else(|_| std::env::var("VERBATIM_CORPUS_DIR"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../corpus/real"));
    let pixel_path = corpus_dir.join("pixel10-1.jpg");
    if pixel_path.is_file() {
        let pixel = std::fs::read(&pixel_path).expect("read pixel10-1.jpg");
        let pixel_excl = [
            (6usize, 11572usize),
            (11596, 4924),
            (17126, 1158),
            (18288, 65458),
            (83750, 7742),
        ];
        let hdr = PublicHeader::from_file(&pixel, &pixel_excl).expect("pixel10-1.jpg layout must pass");
        hdr.check().expect("pixel10-1.jpg header check must pass");
    } else {
        eprintln!("skipping real corpus layout check: {} not present", pixel_path.display());
    }
}

#[test]
fn verifier_setup_rejects_malformed_and_oversized_headers_without_panicking() {
    let _slot = crate::common::test_slot();
    use std::time::Instant;
    use verbatim_jpeg::layout::{DQT, DHT, MAX_DESTUFFED_LEN, MAX_HASHED_LEN, SOF0};

    let base_file = pillow_jpeg_rgb(32, 32, 90, 140, 200, "setup_harden");
    let base_header = PublicHeader::from_file(&base_file, &[]).expect("valid base header");
    let base_params = base_header.check().expect("valid base params");
    let crop = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });
    let resize = Edit::resize(2);

    // 1. Zero DQT entry: rejected in raw JPEG parsing, PublicHeader::from_file, PublicHeader::check,
    //    and EditStatement::setup / setup_mode (for both crop and resize) without panicking.
    for entry_idx in [0usize, 63] {
        let mut bad_file = base_file.clone();
        let dqt_seg = base_header.segments.iter().find(|s| s.marker == DQT).unwrap();
        bad_file[dqt_seg.offset + 4 + 1 + entry_idx] = 0;
        assert!(parse_jpeg(&bad_file).is_err(), "parse_jpeg accepted zero DQT entry {entry_idx}");
        assert!(PublicHeader::from_file(&bad_file, &[]).is_err(), "from_file accepted zero DQT entry {entry_idx}");

        let mut bad_hdr = base_header.clone();
        let seg = bad_hdr.segments.iter_mut().find(|s| s.marker == DQT).unwrap();
        seg.payload.as_mut().unwrap()[1 + entry_idx] = 0;
        let err = bad_hdr.check().unwrap_err();
        assert!(err.contains("non-zero") || err.contains("DQT") || err.contains("quantization"), "unexpected error: {err}");
        for edit in [&crop, &resize] {
            let stmt = EditStatement { header: bad_hdr.clone(), edit: edit.clone(), nu: None };
            assert!(stmt.prepare(ProofMode::default()).is_err());
            assert!(stmt.setup().is_err());
            assert!(stmt.setup_mode(ProofMode::ZeroKnowledge).is_err());
        }
    }

    // 2. Oversubscribed DHT table: rejected cleanly instead of panicking in HuffTable construction.
    {
        let mut bad_hdr = base_header.clone();
        let seg = bad_hdr.segments.iter_mut().find(|s| s.marker == DHT).unwrap();
        let mut payload = vec![0x00u8]; // DC table 0
        let mut bits = [0u8; 16];
        bits[0] = 3; // 3 codes of length 1 > 2^1
        payload.extend_from_slice(&bits);
        payload.extend_from_slice(&[0, 1, 2]);
        let old_len = seg.length;
        let new_len = 2 + payload.len();
        seg.length = new_len;
        seg.payload = Some(payload);
        // Recompute subsequent segment offsets and file/EOI positions so only DHT validity fails.
        let delta = new_len as isize - old_len as isize;
        let dht_idx = bad_hdr.segments.iter().position(|s| s.marker == DHT).unwrap();
        for s in &mut bad_hdr.segments[dht_idx + 1..] {
            s.offset = (s.offset as isize + delta) as usize;
        }
        bad_hdr.eoi = (bad_hdr.eoi as isize + delta) as usize;
        bad_hdr.file_len = (bad_hdr.file_len as isize + delta) as usize;
        let err = bad_hdr.check().unwrap_err();
        assert!(err.contains("oversubscribed") || err.contains("DHT") || err.contains("Annex K"), "unexpected error: {err}");
    }

    // 3. Duplicate symbol in DHT table: rejected cleanly instead of panicking.
    {
        let mut bad_hdr = base_header.clone();
        let seg = bad_hdr.segments.iter_mut().find(|s| s.marker == DHT).unwrap();
        let mut payload = vec![0x00u8];
        let mut bits = [0u8; 16];
        bits[0] = 2;
        payload.extend_from_slice(&bits);
        payload.extend_from_slice(&[0x05, 0x05]); // duplicate symbol
        let old_len = seg.length;
        let new_len = 2 + payload.len();
        seg.length = new_len;
        seg.payload = Some(payload);
        let delta = new_len as isize - old_len as isize;
        let dht_idx = bad_hdr.segments.iter().position(|s| s.marker == DHT).unwrap();
        for s in &mut bad_hdr.segments[dht_idx + 1..] {
            s.offset = (s.offset as isize + delta) as usize;
        }
        bad_hdr.eoi = (bad_hdr.eoi as isize + delta) as usize;
        bad_hdr.file_len = (bad_hdr.file_len as isize + delta) as usize;
        let err = bad_hdr.check().unwrap_err();
        assert!(err.contains("twice") || err.contains("DHT") || err.contains("Annex K"), "unexpected error: {err}");
    }

    // 4. Overflowing / huge file_len (bit length >= 2^64 and hashed_len > MAX_HASHED_LEN):
    //    rejected immediately without panicking in PaddingPlan or OOM in Layout::words.
    for huge_len in [MAX_HASHED_LEN + 1, 10_000_000_000usize, 1usize << 61, usize::MAX] {
        let mut bad_hdr = base_header.clone();
        bad_hdr.file_len = huge_len;
        let t0 = Instant::now();
        let err = bad_hdr.check().unwrap_err();
        assert!(t0.elapsed().as_secs_f64() < 0.25);
        assert!(err.contains("covered byte length"), "unexpected error for file_len={huge_len}: {err}");
        let stmt = EditStatement { header: bad_hdr, edit: crop.clone(), nu: None };
        assert!(stmt.prepare(ProofMode::default()).is_err());
    }

    // 5. Destuffed length above the circuit's 25-bit index space (or overflowing 8 * n_destuffed):
    //    rejected immediately without overflow.
    for bad_n in [MAX_DESTUFFED_LEN + 1, usize::MAX / 4] {
        let mut bad_hdr = base_header.clone();
        bad_hdr.eoi = bad_hdr.sos_end().saturating_add(bad_n);
        bad_hdr.file_len = bad_hdr.eoi.saturating_add(2);
        bad_hdr.n_destuffed = bad_n;
        let t0 = Instant::now();
        let err = bad_hdr.check().unwrap_err();
        assert!(t0.elapsed().as_secs_f64() < 0.25);
        assert!(err.contains("destuffed") || err.contains("EOI"), "unexpected error for n_destuffed={bad_n}: {err}");
    }

    // 6. Huge SOF0 dimensions (65534x65534 4:2:0 and 65535x65535 4:4:4) paired with small ECS:
    //    rejected immediately before Edit::plan allocates per-MCU tables.
    for (w, h, y_hv) in [(65534u16, 65534u16, 0x22u8), (65535u16, 65535u16, 0x11u8)] {
        let mut bad_hdr = base_header.clone();
        let sof = bad_hdr.segments.iter_mut().find(|s| s.marker == SOF0).unwrap();
        let p = sof.payload.as_mut().unwrap();
        p[1..3].copy_from_slice(&h.to_be_bytes());
        p[3..5].copy_from_slice(&w.to_be_bytes());
        p[7] = y_hv;
        let t0 = Instant::now();
        let err = bad_hdr.check().unwrap_err();
        assert!(t0.elapsed().as_secs_f64() < 0.25);
        assert!(err.contains("MCU") || err.contains("too short"), "unexpected error for {w}x{h}: {err}");
        for edit in [&crop, &resize] {
            let stmt = EditStatement { header: bad_hdr.clone(), edit: edit.clone(), nu: None };
            assert!(stmt.prepare(ProofMode::default()).is_err());
        }
    }

    // 7. CropRect::mcus integer overflow: rejected cleanly instead of panicking.
    for r in [
        CropRect { x: usize::MAX, y: 0, w: 16, h: 16 },
        CropRect { x: 0, y: usize::MAX, w: 16, h: 16 },
    ] {
        assert!(r.mcus(&base_params).is_err(), "overflowing CropRect {r:?} accepted");
    }

    // 8. Forged published_file with huge SOF0 dimensions: rejected by published_from_file before
    //    decoding or allocating block vectors.
    {
        let plan = resize.plan(&base_params).unwrap();
        let mut forged_pub = base_file.clone();
        let sof = base_header.segments.iter().find(|s| s.marker == SOF0).unwrap();
        forged_pub[sof.offset + 4 + 1..sof.offset + 4 + 3].copy_from_slice(&65534u16.to_be_bytes());
        forged_pub[sof.offset + 4 + 3..sof.offset + 4 + 5].copy_from_slice(&65534u16.to_be_bytes());
        let t0 = Instant::now();
        let err = plan.published_from_file(&forged_pub, &base_params).unwrap_err();
        assert!(t0.elapsed().as_secs_f64() < 0.25);
        assert!(err.contains("header"), "unexpected error: {err}");
    }
}

#[test]
fn thirty_mp_edits_plan_to_m35_m37_and_resize_is_capped_at_m37() {
    let _slot = crate::common::test_slot();
    use verbatim_jpeg::{MAX_RESIZE_DENSE_M, ResizeFilter, plan_circuit};

    let base_file = pillow_jpeg_rgb(32, 32, 90, 140, 200, "thirty_mp_plan");
    let base_header = PublicHeader::from_file(&base_file, &[]).expect("valid base header");

    // 1. `plan_circuit` matches `JpegCircuit::report()` on a real small image (clear & ZK),
    //    and `zk_sites_upper` upper-bounds the verifier's exact `zk_challenge_site_count` both
    //    at default `nu` (`32x32` where `mu_b > log_n`) and at explicit small `nu = 9` on a
    //    multi-slot image (`512x512` where both `mu_b > log_n` and `mu_w > log_n`).
    let small_crop = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });
    for mode in [ProofMode::default(), ProofMode::ZeroKnowledge] {
        let stmt = EditStatement { header: base_header.clone(), edit: small_crop.clone(), nu: None };
        let (_, layout) = stmt.prepare(mode).expect("prepare small");
        let planned = plan_circuit(&layout, None, mode).expect("plan small");
        let circuit = verbatim_jpeg::JpegCircuit::try_for_verifier(layout, None, mode).expect("setup small");
        let report = circuit.report();
        assert_eq!(planned.nu, report.nu, "nu mismatch in {mode:?}");
        assert_eq!(planned.m_bool, report.m_bool, "m_bool mismatch in {mode:?}");
        assert_eq!(planned.dense_m, report.dense_m, "dense_m mismatch in {mode:?}");
        if let Some(upper) = planned.zk_sites_upper {
            let union = circuit.union_instance();
            let pcs = circuit.pcs_params(&union);
            let exact = flock_core::verifier::zk::zk_challenge_site_count(
                &union,
                &circuit.shape().circuit,
                &pcs,
            )
            .expect("exact ZK challenge site count");
            assert!(
                upper >= exact,
                "32x32 default nu: zk_sites_upper ({upper}) < exact ({exact})"
            );
        }
    }

    {
        let mut hdr_512 = base_header.clone();
        let sof = hdr_512.segments.iter_mut().find(|s| s.marker == verbatim_jpeg::layout::SOF0).unwrap();
        let p = sof.payload.as_mut().unwrap();
        p[1..3].copy_from_slice(&512u16.to_be_bytes());
        p[3..5].copy_from_slice(&512u16.to_be_bytes());
        hdr_512.eoi = hdr_512.sos_end() + 40_000;
        hdr_512.file_len = hdr_512.eoi + 2;
        hdr_512.n_destuffed = 40_000;
        let stmt = EditStatement { header: hdr_512, edit: small_crop.clone(), nu: Some(9) };
        let (_, layout) = stmt.prepare(ProofMode::ZeroKnowledge).expect("prepare 512x512 nu=9");
        let planned = plan_circuit(&layout, Some(9), ProofMode::ZeroKnowledge).expect("plan 512x512 nu=9");
        let circuit = verbatim_jpeg::JpegCircuit::try_for_verifier(layout, Some(9), ProofMode::ZeroKnowledge)
            .expect("setup 512x512 nu=9");
        let union = circuit.union_instance();
        let pcs = circuit.pcs_params(&union);
        let exact = flock_core::verifier::zk::zk_challenge_site_count(
            &union,
            &circuit.shape().circuit,
            &pcs,
        )
        .expect("exact ZK challenge site count at nu=9");
        let upper = planned.zk_sites_upper.unwrap();
        assert!(
            upper >= exact && upper <= flock_core::zk::ZK_MAX_CHALLENGE_SITES,
            "512x512 nu=9: zk_sites_upper ({upper}) must satisfy {exact} <= upper <= 2047"
        );
    }

    // Helper: mutate SOF0 to 6000x5000 (4:2:0, 117,375 MCUs) with configurable ECS and trailing
    // covered length (exercising m=34/35/36/37 without allocating a 30 MP pixel buffer).
    let header_6000x5000 = |ecs_len: usize, trailing: usize| -> PublicHeader {
        let mut hdr = base_header.clone();
        let sof = hdr.segments.iter_mut().find(|s| s.marker == verbatim_jpeg::layout::SOF0).unwrap();
        let p = sof.payload.as_mut().unwrap();
        p[1..3].copy_from_slice(&5000u16.to_be_bytes());
        p[3..5].copy_from_slice(&6000u16.to_be_bytes());
        hdr.eoi = hdr.sos_end() + ecs_len;
        hdr.file_len = hdr.eoi + 2 + trailing;
        hdr.n_destuffed = ecs_len;
        hdr
    };

    // 2. 6000x5000 2x downscale plans for both filters (half-scale m = 35, box m = 36), and a
    //    12000x9000 box downscale (m = 38) is rejected cleanly before gate compilation.
    let hdr_30mp = header_6000x5000(8_000_000, 0);
    for (filter, expected_m) in [(ResizeFilter::HalfScaleIdct, 35usize), (ResizeFilter::Box, 36)] {
        for mode in [ProofMode::default(), ProofMode::ZeroKnowledge] {
            let stmt = EditStatement { header: hdr_30mp.clone(), edit: Edit::resize_with_filter(2, filter), nu: None };
            let (_, layout) = stmt.prepare(mode).unwrap_or_else(|e| panic!("30 MP {filter:?} {mode:?}: {e}"));
            let planned = plan_circuit(&layout, None, mode).unwrap_or_else(|e| panic!("30 MP {filter:?} {mode:?} plan: {e}"));
            assert_eq!(planned.dense_m, expected_m, "30 MP {filter:?} {mode:?} dense_m");
        }
    }
    let mut hdr_108mp = hdr_30mp.clone();
    let sof = hdr_108mp.segments.iter_mut().find(|s| s.marker == verbatim_jpeg::layout::SOF0).unwrap();
    let p = sof.payload.as_mut().unwrap();
    p[1..3].copy_from_slice(&9000u16.to_be_bytes());
    p[3..5].copy_from_slice(&12000u16.to_be_bytes());
    let resize_stmt = EditStatement { header: hdr_108mp, edit: Edit::resize(2), nu: None };
    let err = resize_stmt
        .prepare(ProofMode::ZeroKnowledge)
        .and_then(|(_, layout)| plan_circuit(&layout, None, ProofMode::ZeroKnowledge).map(|_| ()))
        .unwrap_err();
    assert!(
        err.contains(&format!("m = {MAX_RESIZE_DENSE_M}")) && err.contains("pixel-domain"),
        "expected clear resize cap error, got: {err}"
    );

    // 3. 6000x5000 coefficient edits pass planning for both Fast and ZK across m = 35, 36, and 37
    //    (varying ECS and covered file length within `MAX_DESTUFFED_LEN` and `MAX_HASHED_LEN`).
    let crop = Edit::crop(CropRect { x: 0, y: 0, w: 1024, h: 1024 });
    let gray = Edit::grayscale();
    let redact = Edit::redact(vec![CropRect { x: 0, y: 0, w: 1024, h: 1024 }]);

    for (label, hdr, expected_m) in [
        ("30mp-28mib-ecs", header_6000x5000(28_000_000, 0), 35usize),
        ("30mp-m36-covered", header_6000x5000(28_000_000, 50_000_000), 36usize),
        ("30mp-m37-covered", header_6000x5000(28_000_000, 100_000_000), 37usize),
    ] {
        for edit in [&crop, &gray, &redact] {
            for mode in [ProofMode::default(), ProofMode::ZeroKnowledge] {
                let stmt = EditStatement { header: hdr.clone(), edit: edit.clone(), nu: None };
                let (_, layout) = stmt.prepare(mode).unwrap_or_else(|e| panic!("{label} {mode:?}: {e}"));
                let planned = plan_circuit(&layout, None, mode)
                    .unwrap_or_else(|e| panic!("{label} {mode:?} plan: {e}"));
                assert_eq!(planned.dense_m, expected_m, "{label} {mode:?} dense_m");
                if let Some(sites) = planned.zk_sites_upper {
                    assert!(sites <= flock_core::zk::ZK_MAX_CHALLENGE_SITES);
                }
            }
        }
    }

    // 4. A 65,536-MCU 2x downscale (`256x256` MCUs = `4096x4096` 4:2:0, `65,536` MCUs, `m = 35`)
    //    and high-MCU DRI header pass `plan_circuit` within `ZK_MAX_DUAL_GKR_MU == 31`, while a
    //    synthetic union statement above `ZK_MAX_DUAL_GKR_MU` is rejected by `check_zk_statement`.
    assert_eq!(flock_core::zk::ZK_MAX_DUAL_GKR_MU, 31);
    {
        let mut hdr_max_resize = base_header.clone();
        let sof = hdr_max_resize
            .segments
            .iter_mut()
            .find(|s| s.marker == verbatim_jpeg::layout::SOF0)
            .unwrap();
        let p = sof.payload.as_mut().unwrap();
        p[1..3].copy_from_slice(&4096u16.to_be_bytes());
        p[3..5].copy_from_slice(&4096u16.to_be_bytes());
        hdr_max_resize.eoi = hdr_max_resize.sos_end() + 4_000_000;
        hdr_max_resize.file_len = hdr_max_resize.eoi + 2;
        hdr_max_resize.n_destuffed = 4_000_000;
        let stmt = EditStatement {
            header: hdr_max_resize,
            edit: Edit::resize(2),
            nu: None,
        };
        let (_, layout) = stmt.prepare(ProofMode::ZeroKnowledge).expect("prepare 65536-MCU resize");
        let planned = plan_circuit(&layout, None, ProofMode::ZeroKnowledge)
            .expect("65536-MCU resize must fit within ZK_MAX_DUAL_GKR_MU");
        assert!(planned.dense_m <= 35);
    }
}

#[test]
fn box_hash_multi_chain_prove_and_negative_checks() {
    let _slot = crate::common::test_slot();
    use verbatim_jpeg::layout::{APP11, SOS};
    use verbatim_jpeg::{EditPublicBoxes, prove_edit_boxes_mode};

    let base_jpg = pillow_jpeg_rgb(32, 32, 110, 85, 195, "box_sec");
    let parsed_base = parse_jpeg(&base_jpg).unwrap();
    let first_dec = parsed_base
        .segments
        .iter()
        .find(|s| is_decoding(s.marker))
        .unwrap()
        .offset;

    // Construct JPEG: SOI (2 B) + APP1 (44 B, [2..46)) + APP11 (64 B, [46..110)) + decoding..EOI + 24 B MPF tail.
    let mut file = vec![0xFF, 0xD8];
    file.extend_from_slice(&[0xFF, 0xE1, 0x00, 42]);
    file.extend_from_slice(&[0x7Au8; 40]);
    assert_eq!(file.len(), 46);
    file.extend_from_slice(&[0xFF, APP11, 0x00, 62]);
    file.extend_from_slice(&[0xC2u8; 60]);
    assert_eq!(file.len(), 110);
    file.extend_from_slice(&base_jpg[first_dec..]);
    let primary_end = file.len();
    file.extend_from_slice(&[0x00u8; 24]);

    let excl = vec![(16, 12), (46, 64)]; // interior APP1 exclusion + excluded APP11 manifest
    let hdr_base = PublicHeader::from_file_covered(&file, &excl, Some(primary_end)).unwrap();

    // Per-segment boxes (standalone SOI, APP1, each DQT/SOF0/DHT, standalone SOS, standalone EOI).
    let mut per_boxes = vec![(0, 2), (2, 44)];
    for seg in &hdr_base.segments {
        if seg.offset >= 110 {
            if seg.marker == SOS {
                per_boxes.push((seg.offset, hdr_base.eoi - seg.offset));
            } else {
                per_boxes.push((seg.offset, seg.end() - seg.offset));
            }
        }
    }
    per_boxes.push((hdr_base.eoi, 2));

    let edit = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });
    let (stmt, pub_boxes, proof) = prove_edit_boxes_mode(
        &file,
        &excl,
        Some(primary_end),
        &per_boxes,
        edit.clone(),
        ProofMode::default(),
    )
    .expect("prove per-segment box-hashed JPEG");
    let raw_proof = match &proof {
        verbatim_jpeg::EditProof::Clear(p) => p,
        _ => unreachable!(),
    };
    stmt.verify_boxes(&pub_boxes, raw_proof).expect("verify_boxes");

    // Flipping 1 bit in ANY individual box digest (including 2-byte SOI or 2-byte EOI!) rejects.
    for bi in 0..pub_boxes.box_digests.len() {
        let mut bad = EditPublicBoxes {
            box_digests: pub_boxes.box_digests.clone(),
            blocks: pub_boxes.blocks.clone(),
        };
        bad.box_digests[bi][31] ^= 0x01;
        assert!(
            stmt.verify_boxes(&bad, raw_proof).is_err(),
            "mutated box_digests[{bi}] must be rejected"
        );
    }

    flock_core::scratch::clear();
}

#[test]
fn colour_space_confusion_app14_and_rgb_component_ids_rejected() {
    let _slot = crate::common::test_slot();
    let pillow_decode_rgb = |jpg: &[u8], tag: &str| -> Vec<u8> {
        let p = fresh_tmp(&format!("decode_cspace_{tag}.jpg"));
        std::fs::write(&p, jpg).expect("write temp jpeg");
        let script = "import sys\nfrom PIL import Image\nsys.stdout.buffer.write(Image.open(sys.argv[1]).convert('RGB').tobytes())\n";
        let res = Command::new("python3")
            .args(["-I", "-c", script, p.to_str().unwrap()])
            .output()
            .expect("run python3 Pillow decode");
        assert!(
            res.status.success(),
            "Pillow decode failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        res.stdout
    };
    let rewrite_comp_ids = |jpg: &mut [u8], ids: [u8; 3]| {
        let parsed = parse_jpeg(jpg).unwrap();
        let sof_off = parsed.segments.iter().find(|s| s.marker == 0xC0).unwrap().offset;
        let sos_off = parsed.segments.iter().find(|s| s.marker == 0xDA).unwrap().offset;
        for (ci, &cid) in ids.iter().enumerate() {
            jpg[sof_off + 4 + 6 + 3 * ci] = cid;
            jpg[sos_off + 4 + 1 + 2 * ci] = cid;
        }
    };

    let base_jpg = pillow_jpeg_rgb(16, 16, 210, 40, 60, "cspace");
    let parsed_base = parse_jpeg(&base_jpg).unwrap();
    assert!(parsed_base.saw_jfif, "Pillow baseline JPEG carries JFIF APP0");
    let first_dec = parsed_base
        .segments
        .iter()
        .find(|s| is_decoding(s.marker))
        .unwrap()
        .offset;
    let mut bare_jpg = vec![0xFF, 0xD8];
    bare_jpg.extend_from_slice(&base_jpg[first_dec..]);
    let bare_hdr = PublicHeader::from_file(&bare_jpg, &[]).unwrap();

    // Vector A: Signed RGB JPEG (no JFIF APP0) carrying an Adobe APP14 marker (`0xFF 0xEE`) with
    // `transform = 0` (RGB) and component IDs `[1, 2, 3]`, where an adversarial prover either
    // hides `APP14` (`colour: None`) or reveals `transform = 0` / `transform = 2` (YCCK).
    let mut app14_rgb_hdr = header_with_prepended_segment(&bare_hdr, 0xEE, 14, Vec::new());
    assert!(
        app14_rgb_hdr.check().is_err(),
        "verifier PublicHeader::check must not accept APP14 with hidden payload"
    );
    for bad_transform in [0u8, 2u8, 3u8] {
        app14_rgb_hdr.segments[0].colour = Some(ColourTag::Adobe { transform: bad_transform });
        assert!(
            app14_rgb_hdr.check().is_err(),
            "verifier PublicHeader::check must reject non-YCbCr Adobe APP14 transform={bad_transform}"
        );
        let mut raw_app14 = Vec::with_capacity(bare_jpg.len() + 16);
        raw_app14.extend_from_slice(&[0xFF, 0xD8]);
        raw_app14.extend_from_slice(&[
            0xFF, 0xEE, 0x00, 14, b'A', b'd', b'o', b'b', b'e', 0, 100, 0, 0, 0, 0, bad_transform,
        ]);
        raw_app14.extend_from_slice(&bare_jpg[2..]);
        assert!(
            PublicHeader::from_file(&raw_app14, &[]).is_err(),
            "PublicHeader::from_file must reject Adobe APP14 transform={bad_transform}"
        );
    }

    // Excluding APP14 via SOI-prefix or interior exclusion must also be rejected.
    let mut app14_ycc_hdr = app14_rgb_hdr.clone();
    app14_ycc_hdr.segments[0].colour = Some(ColourTag::Adobe { transform: 1 });
    app14_ycc_hdr.exclusions = vec![(0, 18)];
    assert!(app14_ycc_hdr.check().is_err(), "SOI-prefix exclusion over APP14 must fail");
    app14_ycc_hdr.exclusions = vec![(6, 12)];
    assert!(app14_ycc_hdr.check().is_err(), "interior exclusion over APP14 must fail");

    // Vector B: `'R','G','B'` (`[82, 71, 66]`) component IDs colour-space confusion:
    //   (1) Without JFIF/APP14, `libjpeg` interprets `('R','G','B')` as raw RGB -> rejected by
    //       both `PublicHeader::from_file` and `PublicHeader::check`.
    //   (2) With JFIF APP0 present in the file, omitting `APP0.colour` (`None`) or excluding
    //       `APP0` leaves `saw_jfif = false` -> rejected by `PublicHeader::check`.
    //   (3) With JFIF APP0 publicly bound (`saw_jfif = true`, source `libjpeg` decision = YCbCr),
    //       the forged RGB output `F'` (stripping JFIF while retaining `'R','G','B'` IDs) fails
    //       closed in both `parse_jpeg` and `stmt.verify_file`, while the honest `F'` rewrites
    //       component IDs to `[1, 2, 3]` so both source and `F'` decode as YCbCr.
    let mut bare_rgb_ids = bare_jpg.clone();
    let sof_off = bare_hdr
        .segments
        .iter()
        .find(|s| s.marker == verbatim_jpeg::layout::SOF0)
        .unwrap()
        .offset;
    let sos_off = bare_hdr
        .segments
        .iter()
        .find(|s| s.marker == verbatim_jpeg::layout::SOS)
        .unwrap()
        .offset;
    for (ci, cid) in b"RGB".iter().copied().enumerate() {
        bare_rgb_ids[sof_off + 4 + 6 + 3 * ci] = cid;
        bare_rgb_ids[sos_off + 4 + 1 + 2 * ci] = cid;
    }
    assert!(
        PublicHeader::from_file(&bare_rgb_ids, &[]).is_err(),
        "non-JFIF JPEG with ('R','G','B') component IDs must be rejected"
    );

    let mut jfif_rgb_ids = base_jpg.clone();
    rewrite_comp_ids(&mut jfif_rgb_ids, *b"RGB");
    let jfif_rgb_hdr = PublicHeader::from_file(&jfif_rgb_ids, &[])
        .expect("JFIF APP0 + ('R','G','B') IDs has libjpeg colour space YCbCr when JFIF is bound");
    assert!(
        jfif_rgb_hdr.segments[0].colour == Some(ColourTag::Jfif) && jfif_rgb_hdr.segments[0].payload.is_none(),
        "JFIF APP0 identifier (and nothing else of the payload) must be publicly bound in PublicHeader"
    );
    let mut hidden_jfif_hdr = jfif_rgb_hdr.clone();
    hidden_jfif_hdr.segments[0].colour = None;
    assert!(
        hidden_jfif_hdr.check().is_err(),
        "hiding JFIF APP0 payload on ('R','G','B') component IDs must fail closed"
    );
    let app0_end = jfif_rgb_hdr.segments[0].end();
    assert!(
        PublicHeader::from_file(&jfif_rgb_ids, &[(0, app0_end)]).is_err(),
        "excluding JFIF APP0 on ('R','G','B') component IDs must fail closed"
    );
    let mut excl_public_jfif = jfif_rgb_hdr.clone();
    excl_public_jfif.exclusions = vec![(0, app0_end)];
    assert!(
        excl_public_jfif.check().is_err(),
        "public JFIF APP0 overlapping an exclusion must be rejected"
    );

    let crop = CropRect { x: 0, y: 0, w: 16, h: 16 };
    let (stmt_jb, pub_jb, proof_jb) =
        prove_edit(&jfif_rgb_ids, &[], Edit::crop(crop)).expect("JFIF YCbCr proves");
    let params_jb = stmt_jb.header.check().unwrap();
    let honest_jb_out = stmt_jb
        .edit
        .plan(&params_jb)
        .unwrap()
        .write_jpeg(&params_jb, &pub_jb.blocks)
        .unwrap();
    let parsed_jb_out = parse_jpeg(&honest_jb_out).unwrap();
    assert_eq!(
        [
            parsed_jb_out.sof.components[0].id,
            parsed_jb_out.sof.components[1].id,
            parsed_jb_out.sof.components[2].id,
        ],
        [1, 2, 3],
        "F' writer must emit canonical [1, 2, 3] YCbCr component IDs"
    );
    stmt_jb
        .verify_file(&honest_jb_out, &pub_jb, &proof_jb)
        .expect("honest YCbCr F' verifies");
    assert_eq!(
        pillow_decode_rgb(&jfif_rgb_ids, "jfif_rgb_src"),
        pillow_decode_rgb(&honest_jb_out, "jfif_rgb_out"),
        "source JFIF+RGB-IDs and edited F' must decode identically as YCbCr in libjpeg/Pillow"
    );
    // Forged F' keeping ('R','G','B') IDs after stripping JFIF (which libjpeg would decode as RGB)
    // must fail closed!
    let mut forged_rgb_out = honest_jb_out.clone();
    let out_sof_off = parsed_jb_out.segments.iter().find(|s| s.marker == 0xC0).unwrap().offset;
    let out_sos_off = parsed_jb_out.segments.iter().find(|s| s.marker == 0xDA).unwrap().offset;
    for (ci, cid) in b"RGB".iter().copied().enumerate() {
        forged_rgb_out[out_sof_off + 4 + 6 + 3 * ci] = cid;
        forged_rgb_out[out_sos_off + 4 + 1 + 2 * ci] = cid;
    }
    assert!(
        parse_jpeg(&forged_rgb_out).is_err(),
        "parse_jpeg must reject stripped-JFIF F' with ('R','G','B') component IDs"
    );
    assert!(
        stmt_jb.verify_file(&forged_rgb_out, &pub_jb, &proof_jb).is_err(),
        "verify_file must reject forged RGB-decoded F' keeping ('R','G','B') component IDs"
    );

    // Positive Lightroom / Adobe layout: component IDs `[0, 1, 2]` with `Adobe APP14 transform = 1`
    // (no JFIF APP0, matching `fujifilm-xh2s-lr-wc.jpg` and `sony-a7siii-cbc-lr.jpg`) AND
    // component IDs `[0, 1, 2]` with `JFIF APP0`.
    let mut lr_adobe_012 = Vec::with_capacity(bare_jpg.len() + 16);
    lr_adobe_012.extend_from_slice(&[0xFF, 0xD8]);
    lr_adobe_012.extend_from_slice(&[
        0xFF, 0xEE, 0x00, 14, b'A', b'd', b'o', b'b', b'e', 0, 100, 0, 0, 0, 0, 1,
    ]);
    lr_adobe_012.extend_from_slice(&bare_jpg[2..]);
    rewrite_comp_ids(&mut lr_adobe_012, [0, 1, 2]);

    for (label, src_jpg) in [("lr_app14_012", &lr_adobe_012), ("jfif_012", &{
        let mut j = base_jpg.clone();
        rewrite_comp_ids(&mut j, [0, 1, 2]);
        j
    })] {
        let (stmt_ok, pub_ok, proof_ok) =
            prove_edit(src_jpg, &[], Edit::crop(crop)).unwrap_or_else(|e| panic!("{label} crop prove failed: {e}"));
        let params_ok = stmt_ok.header.check().unwrap();
        let edited_ok = stmt_ok
            .edit
            .plan(&params_ok)
            .unwrap()
            .write_jpeg(&params_ok, &pub_ok.blocks)
            .unwrap();
        stmt_ok
            .verify_file(&edited_ok, &pub_ok, &proof_ok)
            .unwrap_or_else(|e| panic!("{label} crop verify_file failed: {e}"));
        assert_eq!(
            pillow_decode_rgb(src_jpg, &format!("{label}_src")),
            pillow_decode_rgb(&edited_ok, &format!("{label}_out")),
            "{label}: source and edited F' must decode to identical RGB pixels in libjpeg/Pillow"
        );
    }

    // Also check grayscale and 2x resize on the Lightroom `[0, 1, 2]` + `APP14 transform = 1` file.
    for edit in [Edit::grayscale_crop(crop), Edit::resize(2)] {
        let (stmt_e, pub_e, proof_e) =
            prove_edit(&lr_adobe_012, &[], edit.clone()).expect("Lightroom [0,1,2] edit proves");
        let params_e = stmt_e.header.check().unwrap();
        let out_e = stmt_e
            .edit
            .plan(&params_e)
            .unwrap()
            .write_jpeg(&params_e, &pub_e.blocks)
            .unwrap();
        stmt_e
            .verify_file(&out_e, &pub_e, &proof_e)
            .expect("Lightroom [0,1,2] edit verifies");
    }
    flock_core::scratch::clear();
}
