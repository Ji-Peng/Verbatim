//! Tests for libjpeg-turbo half-scale 4x4 IDCT (`jpeg_idct_4x4`) and half-scale JPEG resize.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use jpeg_ref::encode::encode_rgb_blocks_tables;
use jpeg_ref::entropy::{EncodeTables, decode_ecs, encode_tokens, restuff_ecs};
use jpeg_ref::idct::idct_4x4;
use jpeg_ref::parse::{
    ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
    ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
    ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS, Sampling, parse_jpeg,
};
use jpeg_ref::resize::{
    IDCT_IN_MAX, ResizeFilter, check_resize_rules, decode_halfscale_planes, ijg_quality_tables,
    resize_box, resize_halfscale, resize_halfscale_blocks, resize_halfscale_window_blocks,
    resize_jpeg, resize_jpeg_with_filter,
};
use jpeg_ref::{JpegError, RgbImage};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// Bit-exactness of `jpeg_idct_4x4` and `decode_halfscale_planes` against libjpeg-turbo's
/// `Image.draft('L', (w/2, h/2))` oracle fixtures (full MCUs, odd MCU counts, and
/// non-multiple-of-16 dimensions).
#[test]
fn halfscale_y_plane_matches_libjpeg_turbo_oracle() {
    let dir = fixtures_dir();
    for (stem, src_w, src_h) in [
        ("halfscale_64x64_q75", 64u32, 64u32),
        ("halfscale_48x80_q85", 48, 80),
        ("halfscale_42x26_q90", 42, 26),
    ] {
        let jpg = fs::read(dir.join(format!("{stem}.jpg"))).expect("read fixture jpeg");
        let oracle_y = fs::read(dir.join(format!("{stem}.y.bin"))).expect("read oracle Y plane");
        let parsed = parse_jpeg(&jpg).expect("parse fixture jpeg");
        assert_eq!((parsed.sof.width as u32, parsed.sof.height as u32), (src_w, src_h));
        assert_eq!(parsed.sof.sampling, Sampling::Yuv420);

        let planes = decode_halfscale_planes(&jpg).expect("decode half-scale planes");
        assert_eq!((planes.width, planes.height), (src_w / 2, src_h / 2));
        assert_eq!(
            (planes.chroma_width, planes.chroma_height),
            ((src_w / 2).div_ceil(2), (src_h / 2).div_ceil(2))
        );
        assert_eq!(
            planes.y.len(),
            oracle_y.len(),
            "{stem}: Y plane byte length mismatch"
        );
        let diffs = planes.y.iter().zip(&oracle_y).filter(|(a, b)| a != b).count();
        assert_eq!(
            diffs, 0,
            "{stem}: {diffs} pixels differ from libjpeg-turbo half-scale Y oracle"
        );
    }
}

/// In `jpeg_idct_4x4`, row 4 and column 4 of the 8x8 dequantized block (15 coefficients) are
/// mathematically zero in the pairwise-averaged basis and never read.
#[test]
fn idct_4x4_ignores_row4_and_col4() {
    let mut base = [0i32; 64];
    for i in 0..64 {
        base[i] = ((i as i32 * 37) % 211) - 105;
    }
    let expected = idct_4x4(&base);

    let mut perturbed = base;
    for r in 0..8 {
        for c in 0..8 {
            if r == 4 || c == 4 {
                perturbed[r * 8 + c] = if (r + c) % 2 == 0 { IDCT_IN_MAX } else { -IDCT_IN_MAX };
            }
        }
    }
    assert_eq!(idct_4x4(&perturbed), expected);
}

/// Build a minimal synthetic baseline JPEG with the given sampling (`Yuv420`, `Yuv422`, `Yuv444`)
/// using `jpeg-ref`'s own encoder.
fn build_synthetic_jpeg(w: u16, h: u16, sampling: Sampling, quality: u8) -> Vec<u8> {
    let [y_q, c_q] = ijg_quality_tables(quality).unwrap();
    let mut data = vec![0u8; (w as usize) * (h as usize) * 3];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let off = (y * w as usize + x) * 3;
            data[off] = ((x * 9 + y * 5) % 256) as u8;
            data[off + 1] = ((x * 3 + y * 11 + 40) % 256) as u8;
            data[off + 2] = ((x * 13 + y * 7 + 90) % 256) as u8;
        }
    }
    let rgb = RgbImage {
        width: w as u32,
        height: h as u32,
        data,
    };
    let blocks = encode_rgb_blocks_tables(&rgb, sampling, &y_q, &c_q, &c_q);

    let y_hv: u8 = match sampling {
        Sampling::Yuv420 => 0x22,
        Sampling::Yuv422 => 0x21,
        Sampling::Yuv444 => 0x11,
        Sampling::Grayscale => panic!("expected 3-component sampling"),
    };
    let mut hdr = vec![0xFF, 0xD8];
    for (id, tbl) in [(0u8, &y_q), (1u8, &c_q)] {
        hdr.extend([0xFF, 0xDB, 0x00, 67, id]);
        hdr.extend(tbl.iter().map(|&v| v as u8));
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
    let parsed = parse_jpeg(&skel).unwrap();
    let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
    hdr.extend(restuff_ecs(&enc.bytes, &[]));
    hdr.extend([0xFF, 0xD9]);
    hdr
}

/// Round-trip check of `resize_halfscale` and `resize_jpeg_with_filter` on 4:2:0 fixtures and a
/// 4:2:2 source: output keeps source sampling, carries `(w/2, h/2)` in SOF0, matches window
/// resize, ignores source padding blocks, and keeps `ResizeFilter::Box` byte-identical to
/// `resize_jpeg`.
#[test]
fn halfscale_resize_roundtrip_and_sampling() {
    let dir = fixtures_dir();
    for stem in ["halfscale_64x64_q75", "halfscale_48x80_q85", "halfscale_42x26_q90"] {
        let jpg = fs::read(dir.join(format!("{stem}.jpg"))).unwrap();
        let src_parsed = parse_jpeg(&jpg).unwrap();
        let src_blocks = decode_ecs(&jpg, &src_parsed).unwrap().blocks;

        // Default Box filter stays byte-identical.
        assert_eq!(
            resize_jpeg_with_filter(&jpg, 2, ResizeFilter::Box).unwrap(),
            resize_jpeg(&jpg, 2).unwrap()
        );

        let resized = resize_halfscale(&jpg, 2).unwrap();
        let out_jpg = resize_jpeg_with_filter(&jpg, 2, ResizeFilter::HalfScaleIdct).unwrap();
        let out_parsed = parse_jpeg(&out_jpg).unwrap();
        assert_eq!(out_parsed.sof.sampling, Sampling::Yuv420);
        assert_eq!(
            (out_parsed.sof.width, out_parsed.sof.height),
            (src_parsed.sof.width / 2, src_parsed.sof.height / 2)
        );
        let out_blocks = decode_ecs(&out_jpg, &out_parsed).unwrap().blocks;
        assert_eq!(out_blocks, resized.blocks);

        // Full-image window resize matches whole-image resize bit-for-bit.
        let win_full = resize_halfscale_window_blocks(
            &src_parsed,
            &src_blocks,
            2,
            (0, 0, src_parsed.sof.width as usize, src_parsed.sof.height as usize),
            None,
        )
        .unwrap();
        assert_eq!(win_full, resized);
    }

    // 4:2:2 source preserves 4:2:2 sampling and exact half-scale dimensions.
    let jpg_422 = build_synthetic_jpeg(48, 40, Sampling::Yuv422, 80);
    let out_422 = resize_jpeg_with_filter(&jpg_422, 2, ResizeFilter::HalfScaleIdct).unwrap();
    let parsed_422 = parse_jpeg(&out_422).unwrap();
    assert_eq!(parsed_422.sof.sampling, Sampling::Yuv422);
    assert_eq!((parsed_422.sof.width, parsed_422.sof.height), (24, 20));
    assert_eq!(parsed_422.sof.mcu_cols, 2);
    assert_eq!(parsed_422.sof.mcu_rows, 3);

    // 4:4:4 source preserves 4:4:4 sampling and exact half-scale dimensions.
    let jpg_444 = build_synthetic_jpeg(40, 24, Sampling::Yuv444, 80);
    let out_444 = resize_jpeg_with_filter(&jpg_444, 2, ResizeFilter::HalfScaleIdct).unwrap();
    let parsed_444 = parse_jpeg(&out_444).unwrap();
    assert_eq!(parsed_444.sof.sampling, Sampling::Yuv444);
    assert_eq!((parsed_444.sof.width, parsed_444.sof.height), (20, 12));
    assert_eq!(parsed_444.sof.mcu_cols, 3);
    assert_eq!(parsed_444.sof.mcu_rows, 2);

    // Interior window on 64x64 depends ONLY on window MCUs (no ring/halo dependency).
    let jpg_64 = fs::read(dir.join("halfscale_64x64_q75.jpg")).unwrap();
    let p64 = parse_jpeg(&jpg_64).unwrap();
    let b64 = decode_ecs(&jpg_64, &p64).unwrap().blocks;
    let base_win = resize_halfscale_window_blocks(&p64, &b64, 2, (16, 16, 32, 32), None).unwrap();
    let mut b64_perturbed = b64.clone();
    // Perturb every block outside the (1..3, 1..3) MCU window.
    for m in 0..p64.sof.mcu_count {
        let (mx, my) = (m % p64.sof.mcu_cols, m / p64.sof.mcu_cols);
        if !(1..3).contains(&mx) || !(1..3).contains(&my) {
            for b in 0..6 {
                b64_perturbed[6 * m + b][0] ^= 15;
                b64_perturbed[6 * m + b][1] ^= 7;
            }
        }
    }
    let pert_win = resize_halfscale_window_blocks(&p64, &b64_perturbed, 2, (16, 16, 32, 32), None).unwrap();
    assert_eq!(pert_win, base_win);

    // Source padding blocks beyond true dimensions do not affect 40x24 half-scale resize.
    let jpg_40x24 = build_synthetic_jpeg(40, 24, Sampling::Yuv420, 75);
    let p40 = parse_jpeg(&jpg_40x24).unwrap();
    let mut b40 = decode_ecs(&jpg_40x24, &p40).unwrap().blocks;
    let base_40 = resize_halfscale_blocks(&p40, &b40, 2, None).unwrap();
    for my in 0..p40.sof.mcu_rows {
        for mx in 0..p40.sof.mcu_cols {
            let m = my * p40.sof.mcu_cols + mx;
            if mx + 1 == p40.sof.mcu_cols {
                b40[6 * m + 1][1] ^= 5;
                b40[6 * m + 3][2] ^= 3;
            }
            if my + 1 == p40.sof.mcu_rows {
                b40[6 * m + 2][1] ^= 4;
                b40[6 * m + 3][0] = 0;
            }
        }
    }
    assert_eq!(resize_halfscale_blocks(&p40, &b40, 2, None).unwrap(), base_40);
}

/// Precondition rejections for half-scale resize: bad factor, odd dimensions, grayscale source;
/// both filters accept an even-sized 4:4:4 source, and box resize rejects an odd-sized one.
#[test]
fn halfscale_rejects_invalid_inputs() {
    let jpg_444 = build_synthetic_jpeg(32, 32, Sampling::Yuv444, 75);
    let parsed_444 = parse_jpeg(&jpg_444).unwrap();
    assert!(check_resize_rules(&parsed_444, 2).is_ok());
    assert!(resize_box(&jpg_444, 2).is_ok());
    assert!(resize_halfscale(&jpg_444, 2).is_ok());
    let jpg_444_odd = build_synthetic_jpeg(31, 32, Sampling::Yuv444, 75);
    assert!(matches!(resize_box(&jpg_444_odd, 2), Err(JpegError::EditRule(_))));

    for sampling in [Sampling::Yuv420, Sampling::Yuv422, Sampling::Yuv444] {
        let jpg_odd_w = build_synthetic_jpeg(31, 32, sampling, 75);
        assert!(matches!(resize_halfscale(&jpg_odd_w, 2), Err(JpegError::EditRule(_))));

        let jpg_odd_h = build_synthetic_jpeg(32, 31, sampling, 75);
        assert!(matches!(resize_halfscale(&jpg_odd_h, 2), Err(JpegError::EditRule(_))));
    }

    let jpg_ok = build_synthetic_jpeg(32, 32, Sampling::Yuv420, 75);
    assert!(matches!(resize_halfscale(&jpg_ok, 3), Err(JpegError::EditRule(_))));

    // Grayscale source is rejected by half-scale resize.
    let [y_q, _] = ijg_quality_tables(75).unwrap();
    let mut gray_hdr = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0];
    gray_hdr.extend(y_q.iter().map(|&v| v as u8));
    gray_hdr.extend([0xFF, 0xC0, 0x00, 11, 8, 0, 16, 0, 16, 1, 1, 0x11, 0]);
    for (tc_th, bits, vals) in [
        (0x00u8, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
        (0x10u8, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
    ] {
        let len = (2 + 1 + 16 + vals.len()) as u16;
        gray_hdr.extend([0xFF, 0xC4]);
        gray_hdr.extend(len.to_be_bytes());
        gray_hdr.push(tc_th);
        gray_hdr.extend_from_slice(bits);
        gray_hdr.extend_from_slice(vals);
    }
    gray_hdr.extend([0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0x00, 0x3F, 0x00]);
    let mut skel = gray_hdr.clone();
    skel.extend([0xFF, 0xD9]);
    let gray_parsed = parse_jpeg(&skel).unwrap();
    let enc = encode_tokens(&vec![[0i16; 64]; 4], &EncodeTables::from_parsed(&gray_parsed)).unwrap();
    gray_hdr.extend(restuff_ecs(&enc.bytes, &[]));
    gray_hdr.extend([0xFF, 0xD9]);
    assert!(matches!(resize_halfscale(&gray_hdr, 2), Err(JpegError::EditRule(_))));
}

/// Bit-exactness of 4:4:4 and 4:2:2 half-scale IDCT decode and resize against Pillow /
/// libjpeg-turbo (`Image.draft('L', (w/2, h/2))` for both samplings, and
/// `Image.draft('YCbCr', (w/2, h/2))` for all three planes of 4:4:4), plus window isolation and
/// custom output quantization tables.
#[test]
fn halfscale_444_and_422_match_pillow_oracle() {
    let tmp_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let pid = std::process::id();

    let pillow_gen_and_oracle = |w: u32, h: u32, q: u32, ss: u32, want_ycc: bool| -> (Vec<u8>, Vec<u8>, Option<Vec<u8>>) {
        let tag = format!("hs_ref_{pid}_{w}x{h}_q{q}_s{ss}");
        let jpg_path = tmp_dir.join(format!("{tag}.jpg"));
        let y_path = tmp_dir.join(format!("{tag}.y.bin"));
        let ycc_path = tmp_dir.join(format!("{tag}.ycc.bin"));
        let script = r#"
import sys, random
from PIL import Image, features
assert features.check_feature("libjpeg_turbo"), "Pillow must link libjpeg-turbo"
w, h, q, ss = [int(a) for a in sys.argv[1:5]]
want_ycc = sys.argv[5] == "1"
jpg_path, y_path, ycc_path = sys.argv[6:9]
rng = random.Random(31 + w * 7 + h * 13 + ss)
img = Image.new("RGB", (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        if (x // 24 + y // 24) % 3 == 0:
            px[x, y] = (90, 140, 200)
            continue
        base = ((x * 7 + y * 3) % 256, (x * x + y) % 256, (y * 5 + x) % 256)
        n = rng.randint(-60, 60) if rng.random() < 0.25 else 0
        if x % 13 == 0:
            n += 70
        px[x, y] = tuple(max(0, min(255, c + n)) for c in base)
img.save(jpg_path, "JPEG", quality=q, subsampling=ss, optimize=False)

ow, oh = (w + 1) // 2, (h + 1) // 2
with Image.open(jpg_path) as im:
    assert im.draft("L", (ow, oh)) is not None
    assert im.mode == "L" and im.size == (ow, oh)
    im.load()
    open(y_path, "wb").write(im.tobytes())

if want_ycc:
    with Image.open(jpg_path) as im:
        assert im.draft("YCbCr", (ow, oh)) is not None
        assert im.mode == "YCbCr" and im.size == (ow, oh)
        im.load()
        open(ycc_path, "wb").write(im.tobytes())
"#;
        let status = Command::new("python3")
            .arg("-c")
            .arg(script)
            .args([
                w.to_string(),
                h.to_string(),
                q.to_string(),
                ss.to_string(),
                if want_ycc { "1".to_string() } else { "0".to_string() },
                jpg_path.to_string_lossy().into_owned(),
                y_path.to_string_lossy().into_owned(),
                ycc_path.to_string_lossy().into_owned(),
            ])
            .status()
            .expect("invoke python3/Pillow");
        assert!(status.success(), "Pillow oracle failed for {w}x{h} ss={ss}");
        let jpg = fs::read(&jpg_path).unwrap();
        let y_oracle = fs::read(&y_path).unwrap();
        let ycc_oracle = want_ycc.then(|| fs::read(&ycc_path).unwrap());
        (jpg, y_oracle, ycc_oracle)
    };

    for (ss, sampling, nb) in [(0u32, Sampling::Yuv444, 3usize), (1u32, Sampling::Yuv422, 4usize)] {
        for (w, h, q) in [(64u32, 64u32, 75u32), (40, 24, 80), (24, 40, 85), (72, 56, 75), (42, 26, 90)] {
            let want_ycc = sampling == Sampling::Yuv444;
            let (jpg, y_oracle, ycc_oracle) = pillow_gen_and_oracle(w, h, q, ss, want_ycc);
            let src_parsed = parse_jpeg(&jpg).unwrap();
            assert_eq!(src_parsed.sof.sampling, sampling);
            let src_blocks = decode_ecs(&jpg, &src_parsed).unwrap().blocks;

            let planes = decode_halfscale_planes(&jpg).expect("decode_halfscale_planes");
            assert_eq!((planes.width, planes.height), (w / 2, h / 2));
            assert_eq!(planes.y, y_oracle, "{sampling:?} {w}x{h}: Y plane differs from libjpeg-turbo");

            if let Some(ycc) = ycc_oracle {
                let n = (w as usize / 2) * (h as usize / 2);
                assert_eq!(ycc.len(), 3 * n);
                let y_exp: Vec<u8> = ycc.iter().step_by(3).copied().collect();
                let cb_exp: Vec<u8> = ycc.iter().skip(1).step_by(3).copied().collect();
                let cr_exp: Vec<u8> = ycc.iter().skip(2).step_by(3).copied().collect();
                assert_eq!(planes.y, y_exp, "4:4:4 {w}x{h}: Y plane differs from YCbCr draft");
                assert_eq!(planes.cb, cb_exp, "4:4:4 {w}x{h}: Cb plane differs from libjpeg-turbo");
                assert_eq!(planes.cr, cr_exp, "4:4:4 {w}x{h}: Cr plane differs from libjpeg-turbo");
            }

            let resized = resize_halfscale(&jpg, 2).expect("resize_halfscale");
            let out_jpg = resize_jpeg_with_filter(&jpg, 2, ResizeFilter::HalfScaleIdct).unwrap();
            let out_parsed = parse_jpeg(&out_jpg).unwrap();
            assert_eq!(out_parsed.sof.sampling, sampling);
            assert_eq!((out_parsed.sof.width as u32, out_parsed.sof.height as u32), (w / 2, h / 2));
            let out_blocks = decode_ecs(&out_jpg, &out_parsed).unwrap().blocks;
            assert_eq!(out_blocks, resized.blocks);

            let win_full = resize_halfscale_window_blocks(
                &src_parsed,
                &src_blocks,
                2,
                (0, 0, w as usize, h as usize),
                None,
            )
            .expect("full-image window halfscale");
            assert_eq!(win_full, resized);
        }

        // Interior window isolation + custom quantization tables on 64x64.
        let (jpg, _, _) = pillow_gen_and_oracle(64, 64, 75, ss, false);
        let p64 = parse_jpeg(&jpg).unwrap();
        let b64 = decode_ecs(&jpg, &p64).unwrap().blocks;
        let [q_y, q_c] = ijg_quality_tables(60).unwrap();
        let out_t = [q_y, q_c, q_c];
        let base_win =
            resize_halfscale_window_blocks(&p64, &b64, 2, (16, 16, 32, 32), Some(&out_t)).unwrap();
        let mut b64_pert = b64.clone();
        let (mcu_w, mcu_h) = (
            8 * p64.sof.max_h_sampling as usize,
            8 * p64.sof.max_v_sampling as usize,
        );
        let (x0, x1) = (16 / mcu_w, 48 / mcu_w);
        let (y0, y1) = (16 / mcu_h, 48 / mcu_h);
        for m in 0..p64.sof.mcu_count {
            let (mx, my) = (m % p64.sof.mcu_cols, m / p64.sof.mcu_cols);
            if !(x0..x1).contains(&mx) || !(y0..y1).contains(&my) {
                for b in 0..nb {
                    b64_pert[nb * m + b][0] ^= 15;
                    b64_pert[nb * m + b][1] ^= 7;
                }
            }
        }
        let pert_win =
            resize_halfscale_window_blocks(&p64, &b64_pert, 2, (16, 16, 32, 32), Some(&out_t))
                .unwrap();
        assert_eq!(pert_win, base_win);
    }
}

/// `decode_halfscale_planes` and the `halfscale-y` CLI must enforce `check_dequant_range`
/// (`|c[z] * q[z]| <= 2047`) on all 64 slots (including row-4/col-4 slots) consistently with
/// `resize_halfscale` and the proof circuit.
#[test]
fn decode_halfscale_planes_and_cli_reject_out_of_range_dequant() {
    let build_with_tables_and_blocks = |q_y: &[u16; 64], blocks: &[[i16; 64]]| -> Vec<u8> {
        let q_c = [16u16; 64];
        let mut hdr = vec![0xFF, 0xD8];
        for (id, tbl) in [(0u8, q_y), (1u8, &q_c)] {
            hdr.extend([0xFF, 0xDB, 0x00, 67, id]);
            hdr.extend(tbl.iter().map(|&v| v as u8));
        }
        hdr.extend([0xFF, 0xC0, 0x00, 17, 8, 0, 16, 0, 16, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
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
    };

    // 1. Out-of-range DC (`DC = 500, Q[0] = 200 -> 100_000 > 2047`).
    let mut q_hi = [16u16; 64];
    q_hi[0] = 200;
    let mut blocks_dc = vec![[0i16; 64]; 6];
    blocks_dc[0][0] = 500;
    let bad_dc = build_with_tables_and_blocks(&q_hi, &blocks_dc);
    assert!(
        matches!(
            decode_halfscale_planes(&bad_dc),
            Err(JpegError::DequantRange { block: 0, zigzag: 0, value: 100_000 })
        ),
        "decode_halfscale_planes accepted out-of-range DC"
    );
    assert!(matches!(
        resize_halfscale(&bad_dc, 2),
        Err(JpegError::DequantRange { block: 0, zigzag: 0, value: 100_000 })
    ));

    // 2. Out-of-range AC on both an active slot (`z = 1`) and a row-4 slot (`z = 10`, nat `(4,0)`).
    let q_16 = [16u16; 64];
    for z in [1usize, 10] {
        let mut blocks_ac = vec![[0i16; 64]; 6];
        blocks_ac[0][z] = (IDCT_IN_MAX / 16 + 1) as i16; // 128 * 16 = 2048 > 2047
        let bad_ac = build_with_tables_and_blocks(&q_16, &blocks_ac);
        assert!(
            matches!(
                decode_halfscale_planes(&bad_ac),
                Err(JpegError::DequantRange { block: 0, zigzag, value: 2048 }) if zigzag == z
            ),
            "decode_halfscale_planes accepted out-of-range AC at zig-zag slot {z}"
        );
    }

    // 3. `halfscale-y` CLI matches the oracle fixture on valid input and rejects out-of-range input.
    let tmp_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let pid = std::process::id();
    let ok_in = fixtures_dir().join("halfscale_64x64_q75.jpg");
    let ok_oracle = fs::read(fixtures_dir().join("halfscale_64x64_q75.y.bin")).unwrap();
    let ok_out = tmp_dir.join(format!("halfscale_y_{pid}_ok.y.bin"));
    let out = Command::new(env!("CARGO_BIN_EXE_halfscale-y"))
        .args([ok_in.to_str().unwrap(), ok_out.to_str().unwrap()])
        .output()
        .expect("run halfscale-y on valid fixture");
    assert!(
        out.status.success(),
        "halfscale-y failed on valid fixture: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(fs::read(&ok_out).unwrap(), ok_oracle);

    let bad_in = tmp_dir.join(format!("halfscale_y_{pid}_bad.jpg"));
    let bad_out = tmp_dir.join(format!("halfscale_y_{pid}_bad.y.bin"));
    fs::write(&bad_in, &bad_dc).unwrap();
    let out_bad = Command::new(env!("CARGO_BIN_EXE_halfscale-y"))
        .args([bad_in.to_str().unwrap(), bad_out.to_str().unwrap()])
        .output()
        .expect("run halfscale-y on out-of-range JPEG");
    assert!(
        !out_bad.status.success(),
        "halfscale-y must reject out-of-range JPEG"
    );
    assert!(!bad_out.exists(), "halfscale-y should not write output file on error");
}
