//! The scaled IDCT downscale by 4 and 8 (`jpeg_idct_2x2`, `jpeg_idct_1x1`; `ResizeFilter::ScaledIdct`)
//! against libjpeg-turbo through Pillow:
//!
//! - the scaled luma plane equals libjpeg-turbo's scaled decode (`Image.draft('L', ..)`, which
//!   decodes the luma component alone at `1 / factor`) for 4:2:0, 4:2:2 and 4:4:4 sources over
//!   sizes with many residues modulo 64, including outputs smaller than one MCU;
//! - for 4:4:4 sources all three planes equal `Image.draft('YCbCr', ..)`, and the re-encoded
//!   blocks equal libjpeg-turbo's encode of those planes (`Image.frombytes('YCbCr', ..)` saved at
//!   4:4:4 with the same tables), block for block;
//! - for every sampling, every in-image luma block of the re-encoded output (with and without a
//!   tone curve, with source or new tables) equals libjpeg-turbo's grayscale encode of the
//!   (mapped) scaled luma plane;
//! - factor 2 of the generic model is the half-scale downscale; a window's planes are the crop
//!   of the whole image's and do not depend on blocks outside the window; invalid inputs are
//!   rejected.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use jpeg_ref::entropy::decode_ecs;
use jpeg_ref::idct::{idct_1x1, idct_2x2};
use jpeg_ref::parse::{parse_jpeg, ParsedJpeg, Sampling};
use jpeg_ref::resize::{
    check_resize_rules_with_filter, component_tables, decode_scaled_planes, ijg_quality_tables,
    resize_halfscale_window_blocks_tone, resize_jpeg_with_filter, resize_scaled_window_blocks_tone,
    scaled_window_planes, ResizeFilter, IDCT_IN_MAX,
};
use jpeg_ref::tone::ToneSpec;
use jpeg_ref::JpegError;

fn tmp(name: &str) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("jpeg_ref_scaled_{}", std::process::id()));
    fs::create_dir_all(&d).unwrap();
    d.join(format!("{n}_{name}"))
}

fn python(script: &str, args: &[String]) -> String {
    let out = Command::new("python3").args(["-I", "-c", script]).args(args).output().expect("run python3");
    assert!(out.status.success(), "python failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

/// A Pillow JPEG of `w x h` at `quality` with Pillow's `subsampling` (`0` = 4:4:4, `1` = 4:2:2,
/// `2` = 4:2:0): smooth gradients, noise, and saturated checker patches (so that the scaled
/// IDCT's clamping is exercised).
fn pillow_src(w: u32, h: u32, ss: u32, quality: u32) -> Vec<u8> {
    let out = tmp(&format!("src_{w}x{h}_s{ss}_q{quality}.jpg"));
    let script = r#"
import sys, random
from PIL import Image
w, h, ss, q, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
random.seed(w * 131 + h * 7 + ss)
img = Image.new('RGB', (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        base = ((x * 7 + y * 3) % 256, (x * x + y) % 256, (y * 5 + x) % 256)
        n = random.randint(-70, 70) if random.random() < 0.3 else 0
        if (x // 8 + y // 8) % 5 == 0:
            base = (255, 250, 0) if (x + y) % 2 else (0, 5, 255)
        px[x, y] = tuple(max(0, min(255, c + n)) for c in base)
img.save(out, 'JPEG', quality=q, subsampling=ss, optimize=False)
"#;
    python(script, &[w, h, ss, quality].map(|v| v.to_string()).into_iter().chain([out.to_string_lossy().into_owned()]).collect::<Vec<_>>());
    fs::read(&out).unwrap()
}

/// libjpeg-turbo's scaled decode of `src` at `1 / factor`: the luma plane (`draft('L')`) and,
/// when `ycc`, the interleaved YCbCr planes (`draft('YCbCr')`).
fn pillow_scaled(src: &[u8], factor: usize, ycc: bool) -> (Vec<u8>, Option<Vec<u8>>) {
    let (src_p, y_p, ycc_p) = (tmp("scaled_src.jpg"), tmp("scaled.y"), tmp("scaled.ycc"));
    fs::write(&src_p, src).unwrap();
    let script = r#"
import sys
from PIL import Image, features
assert features.check_feature("libjpeg_turbo"), "Pillow must link libjpeg-turbo"
src, f, ycc, y_out, ycc_out = sys.argv[1], int(sys.argv[2]), sys.argv[3] == '1', sys.argv[4], sys.argv[5]
for mode, path in [('L', y_out)] + ([('YCbCr', ycc_out)] if ycc else []):
    with Image.open(src) as im:
        w, h = im.size
        assert w >= f and h >= f
        assert im.draft(mode, (w // f, h // f)) is not None
        want = ((w + f - 1) // f, (h + f - 1) // f)
        assert im.mode == mode and im.size == want, (im.mode, im.size, want)
        im.load()
        open(path, 'wb').write(im.tobytes())
"#;
    python(
        script,
        &[
            src_p.to_string_lossy().into_owned(),
            factor.to_string(),
            if ycc { "1".into() } else { "0".into() },
            y_p.to_string_lossy().into_owned(),
            ycc_p.to_string_lossy().into_owned(),
        ],
    );
    (fs::read(&y_p).unwrap(), ycc.then(|| fs::read(&ycc_p).unwrap()))
}

/// libjpeg-turbo's grayscale encode (Pillow, `optimize=False`) of the `w x h` plane `y` with the
/// luma table `table` (zig-zag).
fn pillow_gray_encode(y: &[u8], w: usize, h: usize, table: &[u16; 64]) -> Vec<u8> {
    let (in_p, out_p) = (tmp("gray.y"), tmp("gray.jpg"));
    fs::write(&in_p, y).unwrap();
    let script = r#"
import sys
from PIL import Image
inp, w, h, tab, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
zz = [int(v) for v in tab.split(',')]
# Pillow takes tables in natural (row-major) order.
order = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63]
nat = [0] * 64
for z, n in enumerate(order):
    nat[n] = zz[z]
Image.frombytes('L', (w, h), open(inp, 'rb').read()).save(out, 'JPEG', qtables=[nat], optimize=False)
"#;
    let tab = table.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
    python(
        script,
        &[in_p.to_string_lossy().into_owned(), w.to_string(), h.to_string(), tab, out_p.to_string_lossy().into_owned()],
    );
    fs::read(&out_p).unwrap()
}

/// libjpeg-turbo's 4:4:4 encode (Pillow) of interleaved YCbCr samples with tables `[luma,
/// chroma]` (zig-zag); returns its decoded blocks.
fn pillow_ycc444_encode_blocks(ycc: &[u8], w: usize, h: usize, luma: &[u16; 64], chroma: &[u16; 64]) -> Vec<[i16; 64]> {
    let (in_p, out_p) = (tmp("ycc.raw"), tmp("ycc.jpg"));
    fs::write(&in_p, ycc).unwrap();
    let script = r#"
import sys
from PIL import Image
inp, w, h, lt, ct, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
order = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63]
def nat(s):
    zz = [int(v) for v in s.split(',')]
    n = [0] * 64
    for z, i in enumerate(order):
        n[i] = zz[z]
    return n
img = Image.frombytes('YCbCr', (w, h), open(inp, 'rb').read())
img.save(out, 'JPEG', qtables=[nat(lt), nat(ct)], subsampling=0, optimize=False)
"#;
    let s = |t: &[u16; 64]| t.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
    python(
        script,
        &[in_p.to_string_lossy().into_owned(), w.to_string(), h.to_string(), s(luma), s(chroma), out_p.to_string_lossy().into_owned()],
    );
    let f = fs::read(&out_p).unwrap();
    let p = parse_jpeg(&f).unwrap();
    assert_eq!(p.sof.sampling, Sampling::Yuv444);
    decode_ecs(&f, &p).unwrap().blocks
}

/// Every luma block of `blocks` (MCU scan order of a `w x h` image at the sampling of `parsed`)
/// that lies wholly inside the image equals the raster-order block of the grayscale `oracle`.
fn check_luma_blocks(parsed: &ParsedJpeg, blocks: &[[i16; 64]], w: usize, h: usize, oracle: &[u8], name: &str) -> usize {
    let op = parse_jpeg(oracle).unwrap();
    assert_eq!((op.sof.width as usize, op.sof.height as usize), (w, h), "{name}: oracle size");
    let ob = decode_ecs(oracle, &op).unwrap().blocks;
    let (hs, vs) = (parsed.sof.components[0].h_sampling as usize, parsed.sof.components[0].v_sampling as usize);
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
            assert_eq!(*blk, ob[by * gcols + bx], "{name}: luma block ({bx}, {by}) differs from Pillow");
            n += 1;
        }
    }
    n
}

fn sampling_of(ss: u32) -> Sampling {
    match ss {
        0 => Sampling::Yuv444,
        1 => Sampling::Yuv422,
        _ => Sampling::Yuv420,
    }
}

/// `jpeg_idct_2x2` reads only rows and columns `0, 1, 3, 5, 7`; `jpeg_idct_1x1` only the DC.
#[test]
fn scaled_idcts_read_only_their_coefficients() {
    let base: [i32; 64] = std::array::from_fn(|i| ((i as i32 * 53) % 401) - 200);
    let want = idct_2x2(&base);
    let mut pert = base;
    for r in 0..8 {
        for c in 0..8 {
            if [2, 4, 6].contains(&r) || [2, 4, 6].contains(&c) {
                pert[r * 8 + c] = if (r + c) % 2 == 0 { IDCT_IN_MAX } else { -IDCT_IN_MAX };
            }
        }
    }
    assert_eq!(idct_2x2(&pert), want);
    // A flat block: every sample of every reduced size is the DC average.
    let mut flat = [0i32; 64];
    flat[0] = 8 * 40;
    assert_eq!(idct_2x2(&flat), [168; 4]);
    assert_eq!(idct_1x1(8 * 40), 168);
    assert_eq!(idct_1x1(-2047), 0);
    assert_eq!(idct_1x1(2047), 255);
    assert_eq!(idct_1x1(-4), 128);
    assert_eq!(idct_1x1(-5), 127);
}

#[test]
fn scaled_planes_match_libjpeg_turbo() {
    // (w, h): residues modulo 64 of 0, 8, 16, odd values, and outputs smaller than one MCU.
    let sizes: [(u32, u32); 9] =
        [(64, 64), (128, 72), (72, 128), (42, 26), (100, 36), (13, 9), (8, 8), (136, 120), (57, 83)];
    let mut compared = 0usize;
    for ss in [2u32, 1, 0] {
        for &(w, h) in &sizes {
            let src = pillow_src(w, h, ss, 85);
            let parsed = parse_jpeg(&src).unwrap();
            assert_eq!(parsed.sof.sampling, sampling_of(ss));
            for factor in [4usize, 8] {
                if (w as usize) < factor || (h as usize) < factor {
                    continue;
                }
                let name = format!("{w}x{h} s{ss} 1/{factor}");
                let planes = decode_scaled_planes(&src, factor).unwrap();
                let (ow, oh) = ((w as usize).div_ceil(factor), (h as usize).div_ceil(factor));
                assert_eq!((planes.width as usize, planes.height as usize), (ow, oh), "{name}");
                let (y, ycc) = pillow_scaled(&src, factor, ss == 0);
                assert_eq!(planes.y, y, "{name}: luma plane differs from libjpeg-turbo");
                compared += 1;
                if let Some(ycc) = ycc {
                    let cb: Vec<u8> = ycc.iter().skip(1).step_by(3).copied().collect();
                    let cr: Vec<u8> = ycc.iter().skip(2).step_by(3).copied().collect();
                    assert_eq!(planes.cb, cb, "{name}: Cb plane differs from libjpeg-turbo");
                    assert_eq!(planes.cr, cr, "{name}: Cr plane differs from libjpeg-turbo");
                    // The re-encode equals libjpeg-turbo's encode of the same planes.
                    let t = component_tables(&parsed).unwrap();
                    let ours =
                        resize_scaled_window_blocks_tone(&parsed, &decode_ecs(&src, &parsed).unwrap().blocks, factor, (0, 0, w as usize, h as usize), None, None)
                            .unwrap();
                    assert_eq!(ours.blocks, pillow_ycc444_encode_blocks(&ycc, ow, oh, &t[0], &t[1]), "{name}: 4:4:4 blocks");
                    // The published file decodes to the same blocks.
                    let file = resize_jpeg_with_filter(&src, factor, ResizeFilter::ScaledIdct).unwrap();
                    let fp = parse_jpeg(&file).unwrap();
                    assert_eq!((fp.sof.width as usize, fp.sof.height as usize, fp.sof.sampling), (ow, oh, Sampling::Yuv444));
                    assert_eq!(decode_ecs(&file, &fp).unwrap().blocks, ours.blocks);
                }
            }
        }
    }
    assert!(compared >= 40, "only {compared} planes compared");
}

#[test]
fn scaled_resize_luma_blocks_match_libjpeg_turbo() {
    // (w, h, subsampling, window, factor, tone, output quality; 0 keeps the source's tables)
    type Case = (u32, u32, u32, (usize, usize, usize, usize), usize, Option<&'static str>, u8);
    let cases: [Case; 10] = [
        (128, 128, 2, (0, 0, 128, 128), 4, None, 0),
        (136, 104, 2, (0, 0, 136, 104), 8, None, 0),
        (160, 96, 2, (32, 16, 96, 64), 4, Some("gamma:1/2"), 80),
        (200, 136, 2, (64, 32, 136, 104), 8, Some("contrast:3/2"), 0),
        (128, 64, 1, (16, 8, 96, 48), 4, None, 75),
        (120, 72, 1, (0, 0, 120, 72), 8, Some("brightness:+32"), 0),
        (96, 72, 0, (8, 16, 80, 56), 4, Some("levels:16/235"), 0),
        (88, 40, 0, (0, 0, 88, 40), 8, None, 90),
        (264, 200, 2, (0, 0, 264, 200), 8, None, 60),
        (72, 40, 1, (0, 0, 72, 40), 4, Some("gamma:7/3"), 0),
    ];
    for (w, h, ss, rect, factor, tone, q) in cases {
        let name = format!("{w}x{h} s{ss} {rect:?} 1/{factor} {tone:?} q{q}");
        let src = pillow_src(w, h, ss, 88);
        let parsed = parse_jpeg(&src).unwrap();
        let blocks = decode_ecs(&src, &parsed).unwrap().blocks;
        let src_t = component_tables(&parsed).unwrap();
        let out_t = if q == 0 {
            [src_t[0], src_t[1], src_t[2]]
        } else {
            let [l, c] = ijg_quality_tables(q).unwrap();
            [l, c, c]
        };
        let lut = tone.map(|s| ToneSpec::parse(s).unwrap().lut());
        let out = resize_scaled_window_blocks_tone(&parsed, &blocks, factor, rect, Some(&out_t), lut.as_ref()).unwrap();
        let plain = resize_scaled_window_blocks_tone(&parsed, &blocks, factor, rect, Some(&out_t), None).unwrap();
        let (ow, oh) = (rect.2.div_ceil(factor), rect.3.div_ceil(factor));
        assert_eq!((out.planes.width as usize, out.planes.height as usize), (ow, oh));

        // The window's planes are the crop of the whole image's.
        let full = decode_scaled_planes(&src, factor).unwrap();
        let fw = full.width as usize;
        let (ox, oy) = (rect.0 / factor, rect.1 / factor);
        let crop: Vec<u8> = (oy..oy + oh).flat_map(|r| full.y[r * fw + ox..r * fw + ox + ow].to_vec()).collect();
        assert_eq!(plain.planes.y, crop, "{name}: window luma plane");
        let hr = (parsed.sof.max_h_sampling / parsed.sof.components[1].h_sampling) as usize;
        let vr = (parsed.sof.max_v_sampling / parsed.sof.components[1].v_sampling) as usize;
        let (cw, ch, fcw) = (ow.div_ceil(hr), oh.div_ceil(vr), full.chroma_width as usize);
        let ccrop: Vec<u8> = (oy / vr..oy / vr + ch).flat_map(|r| full.cb[r * fcw + ox / hr..r * fcw + ox / hr + cw].to_vec()).collect();
        assert_eq!(plain.planes.cb, ccrop, "{name}: window Cb plane");

        // The curve maps luma only.
        let mapped: Vec<u8> = match &lut {
            Some(t) => plain.planes.y.iter().map(|&v| t[v as usize]).collect(),
            None => plain.planes.y.clone(),
        };
        assert_eq!(out.planes.y, mapped, "{name}: mapped luma");
        assert_eq!((&out.planes.cb, &out.planes.cr), (&plain.planes.cb, &plain.planes.cr));

        // libjpeg-turbo: scaled luma decode of the whole image, cropped, mapped, grayscale encode.
        let (y_full, _) = pillow_scaled(&src, factor, false);
        assert_eq!(y_full, full.y, "{name}: whole-image luma plane");
        let oracle = pillow_gray_encode(&mapped, ow, oh, &out_t[0]);
        let n = check_luma_blocks(&parsed, &out.blocks, ow, oh, &oracle, &name);
        assert!(n > 0 || ow < 8 || oh < 8, "{name}: no luma block compared");
        eprintln!("{name}: {n} luma blocks equal libjpeg-turbo's");

        // Blocks outside the window do not matter.
        let cols = parsed.sof.mcu_cols;
        let nb = blocks.len() / parsed.sof.mcu_count;
        let (mw, mh) = (8 * parsed.sof.max_h_sampling as usize, 8 * parsed.sof.max_v_sampling as usize);
        let mut pert = blocks.clone();
        for m in 0..parsed.sof.mcu_count {
            let (mx, my) = (m % cols, m / cols);
            let inside = (rect.0 / mw..(rect.0 + rect.2).div_ceil(mw)).contains(&mx)
                && (rect.1 / mh..(rect.1 + rect.3).div_ceil(mh)).contains(&my);
            if !inside {
                for b in 0..nb {
                    pert[m * nb + b][0] ^= 9;
                    pert[m * nb + b][3] = 1000;
                }
            }
        }
        let again = resize_scaled_window_blocks_tone(&parsed, &pert, factor, rect, Some(&out_t), lut.as_ref()).unwrap();
        assert_eq!(again, out, "{name}: depends on blocks outside the window");
    }
}

#[test]
fn scaled_factor_two_is_the_half_scale_downscale() {
    for (w, h, ss, rect) in [
        (64u32, 48u32, 2u32, (0usize, 0usize, 64usize, 48usize)),
        (96, 64, 2, (16, 16, 64, 48)),
        (64, 32, 1, (16, 8, 32, 24)),
        (40, 24, 0, (8, 8, 32, 16)),
        (42, 26, 2, (0, 0, 42, 26)),
    ] {
        let src = pillow_src(w, h, ss, 80);
        let parsed = parse_jpeg(&src).unwrap();
        let blocks = decode_ecs(&src, &parsed).unwrap().blocks;
        let lut = ToneSpec::parse("gamma:2/3").unwrap().lut();
        for tone in [None, Some(&lut)] {
            let a = resize_scaled_window_blocks_tone(&parsed, &blocks, 2, rect, None, tone).unwrap();
            let b = resize_halfscale_window_blocks_tone(&parsed, &blocks, 2, rect, None, tone).unwrap();
            assert_eq!(a, b, "{w}x{h} s{ss} {rect:?}: factor 2 differs from half-scale");
        }
    }
}

#[test]
fn scaled_rejects_invalid_inputs() {
    let src = pillow_src(64, 48, 2, 75);
    let parsed = parse_jpeg(&src).unwrap();
    let blocks = decode_ecs(&src, &parsed).unwrap().blocks;
    for f in [3usize, 16, 1] {
        assert!(matches!(check_resize_rules_with_filter(&parsed, f, ResizeFilter::ScaledIdct), Err(JpegError::EditRule(_))));
    }
    // The scaled filter itself is for 4 and 8; the generic model also takes 2 (half-scale).
    assert!(check_resize_rules_with_filter(&parsed, 2, ResizeFilter::ScaledIdct).is_err());
    assert!(check_resize_rules_with_filter(&parsed, 4, ResizeFilter::ScaledIdct).is_ok());
    // Odd sizes are fine for 4 and 8 but not for 2.
    let odd = pillow_src(41, 27, 2, 75);
    let op = parse_jpeg(&odd).unwrap();
    let ob = decode_ecs(&odd, &op).unwrap().blocks;
    assert!(resize_scaled_window_blocks_tone(&op, &ob, 8, (0, 0, 41, 27), None, None).is_ok());
    assert!(resize_scaled_window_blocks_tone(&op, &ob, 2, (0, 0, 41, 27), None, None).is_err());
    // A window off the MCU grid.
    assert!(scaled_window_planes(&parsed, &blocks, 4, (8, 0, 32, 32)).is_err());
    // Out-of-range coefficients in a window block (including one the IDCT never reads).
    for (z, f) in [(0usize, 4usize), (10, 4), (5, 8)] {
        let mut bad = blocks.clone();
        bad[0][z] = 2047;
        assert!(matches!(
            resize_scaled_window_blocks_tone(&parsed, &bad, f, (0, 0, 64, 48), None, None),
            Err(JpegError::DequantRange { .. })
        ));
        // Outside the window it is ignored.
        assert!(resize_scaled_window_blocks_tone(&parsed, &bad, f, (16, 16, 48, 32), None, None).is_ok());
    }
}
