//! The public tone curve (`jpeg_ref::tone`) and its two reference edits against an independent
//! Pillow (libjpeg-turbo) pipeline:
//!
//! - every parametric form's table equals the one Python computes from the documented formula
//!   (the gamma form with exact `Fraction` arithmetic, `T[v] = #{ t : ((2t - 1) / 510)^D <=
//!   (v / 255)^N }`, and also checked to be `255 (v / 255)^(N / D)` rounded half up in 60-digit
//!   decimal arithmetic);
//! - the tone requantization's luma blocks equal Pillow's: libjpeg-turbo decodes the source's
//!   `Y` plane (`draft('L')`, which copies the luma component without colour conversion),
//!   Python applies `T`, and libjpeg-turbo encodes that plane as a grayscale JPEG with the output
//!   luma table; every 8x8 luma block inside the image must match coefficient for coefficient.
//!   Chroma blocks equal the plain requantization's;
//! - the tone half-scale downscale's luma blocks equal the same pipeline on libjpeg-turbo's
//!   half-scale `Y` plane (`draft('L', (w / 2, h / 2))`);
//! - for 4:2:0, 4:2:2 and 4:4:4 sources, whole images and MCU-aligned windows.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use jpeg_ref::entropy::decode_ecs;
use jpeg_ref::parse::{parse_jpeg, ParsedJpeg};
use jpeg_ref::resize::{
    component_tables, ijg_quality_tables, requantize_window_blocks, resize_halfscale_window_blocks,
    resize_halfscale_window_blocks_tone, tone_requantize_window_blocks, McuWindow,
};
use jpeg_ref::tone::{is_identity, ToneLut, ToneSpec};

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("jpeg_ref_tone_{}", std::process::id()));
    fs::create_dir_all(&d).unwrap();
    d.join(name)
}

fn python(script: &str, args: &[String]) -> String {
    let out = Command::new("python3").args(["-I", "-c", script]).args(args).output().expect("run python3");
    assert!(out.status.success(), "python failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

/// A Pillow JPEG of `w x h` at quality 90 with Pillow's `subsampling` (`0` = 4:4:4, `1` = 4:2:2,
/// `2` = 4:2:0).
fn pillow_src(w: u32, h: u32, ss: u32) -> Vec<u8> {
    let out = tmp(&format!("src_{w}x{h}_s{ss}.jpg"));
    let script = r#"
import sys, random
from PIL import Image
w, h, ss, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
random.seed(5)
img = Image.new('RGB', (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        base = ((x * 7 + y * 3) % 256, (x * x + y) % 256, (y * 5 + x) % 256)
        n = random.randint(-60, 60) if random.random() < 0.25 else 0
        if (x // 16 + y // 16) % 4 == 0:
            base = (250, 240, 10) if x % 2 else (5, 10, 20)
        px[x, y] = tuple(max(0, min(255, c + n)) for c in base)
img.save(out, 'JPEG', quality=90, subsampling=ss, optimize=False)
"#;
    python(script, &[w.to_string(), h.to_string(), ss.to_string(), out.to_string_lossy().into_owned()]);
    fs::read(&out).unwrap()
}

/// Python's table for `spec` (independent of the Rust conversion) and libjpeg-turbo's
/// grayscale encode of `T` applied to the source's luma plane at `scale` (1, or 2 for the
/// half-scale decode), cropped to the source window `rect`, with the source's luma table
/// (`quality = 0`) or IJG quality `quality`.
fn pillow_tone(src: &[u8], spec: &str, scale: u32, rect: (usize, usize, usize, usize), quality: u8) -> (ToneLut, Vec<u8>) {
    let (src_p, lut_p, out_p) = (tmp("tone_src.jpg"), tmp("tone_lut.bin"), tmp("tone_out.jpg"));
    let (src_p, lut_p, out_p) = (
        src_p.with_extension(format!("{}.jpg", rand_tag())),
        lut_p.with_extension(format!("{}.bin", rand_tag())),
        out_p.with_extension(format!("{}.jpg", rand_tag())),
    );
    fs::write(&src_p, src).unwrap();
    let script = r#"
import sys
from decimal import Decimal, getcontext, ROUND_FLOOR
from fractions import Fraction
from PIL import Image
src, spec, scale, x, y, w, h, q, lut_out, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), *map(int, sys.argv[4:9]), sys.argv[9], sys.argv[10]
kind, arg = spec.split(':', 1)
clamp = lambda v: max(0, min(255, v))
if kind == 'brightness':
    b = int(arg)
    lut = [clamp(x + b) for x in range(256)]
elif kind == 'contrast':
    n, d = map(int, arg.split('/'))
    lut = [clamp((2 * n * (x - 128) + d) // (2 * d) + 128) for x in range(256)]
elif kind == 'levels':
    lo, hi = map(int, arg.split('/'))
    r = hi - lo
    lut = [clamp((510 * (x - lo) + r) // (2 * r)) for x in range(256)]
elif kind == 'gamma':
    n, d = map(int, arg.split('/'))
    lut = [sum(1 for t in range(1, 256) if Fraction(2 * t - 1, 510) ** d <= Fraction(x, 255) ** n) for x in range(256)]
    getcontext().prec = 60
    e = Decimal(n) / Decimal(d)
    dec = [int(((Decimal(x) / 255) ** e * 255 + Decimal('0.5')).to_integral_value(rounding=ROUND_FLOOR)) if x else 0 for x in range(256)]
    assert dec == lut, 'gamma: the exact count is not the rounded power law' 
elif kind == 'lut':
    lut = [int(v) for v in arg.split(',')]
else:
    raise SystemExit('unknown kind')
assert len(lut) == 256 and all(0 <= v <= 255 for v in lut)
open(lut_out, 'wb').write(bytes(lut))
with Image.open(src) as im:
    qt = im.quantization
    sw, sh = (im.size[0] + scale - 1) // scale, (im.size[1] + scale - 1) // scale
    assert im.draft('L', (sw, sh)) is not None
    assert im.mode == 'L' and im.size == (sw, sh), (im.mode, im.size)
    im.load()
    yp = im.crop((x // scale, y // scale, (x + w) // scale, (y + h) // scale))
mapped = yp.point(lut)
if q == 0:
    mapped.save(out, 'JPEG', qtables=[qt[0]], optimize=False)
else:
    mapped.save(out, 'JPEG', quality=q, optimize=False)
"#;
    let mut args = vec![src_p.to_string_lossy().into_owned(), spec.to_string(), scale.to_string()];
    args.extend([rect.0, rect.1, rect.2, rect.3].map(|v| v.to_string()));
    args.extend([quality.to_string(), lut_p.to_string_lossy().into_owned(), out_p.to_string_lossy().into_owned()]);
    python(script, &args);
    let lut: ToneLut = fs::read(&lut_p).unwrap().try_into().unwrap();
    (lut, fs::read(&out_p).unwrap())
}

fn rand_tag() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Compare the luma blocks of `blocks` (MCU scan order of a `w x h` image with the sampling of
/// `parsed`) that lie wholly inside the image with the raster-order blocks of the grayscale
/// `oracle` file; checks the oracle's luma table is `table`. Returns how many blocks matched.
fn check_luma_blocks(parsed: &ParsedJpeg, blocks: &[[i16; 64]], w: usize, h: usize, oracle: &[u8], table: &[u16; 64], name: &str) -> usize {
    let op = parse_jpeg(oracle).unwrap();
    assert_eq!(op.sof.components.len(), 1, "{name}: oracle is grayscale");
    assert_eq!(op.dqt[op.sof.components[0].quant_table_id as usize].as_ref().unwrap().values_zigzag, *table, "{name}: oracle luma table");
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
    assert!(n > 0, "{name}: no luma block compared");
    n
}

#[test]
fn tone_lut_formulas_match_python() {
    let src = pillow_src(16, 16, 2);
    let ident: String = (0..256).map(|v| ((v * 37 + 11) % 256).to_string()).collect::<Vec<_>>().join(",");
    let specs = [
        "brightness:+32".to_string(),
        "brightness:-80".into(),
        "contrast:3/2".into(),
        "contrast:2/3".into(),
        "contrast:1/255".into(),
        "contrast:255/1".into(),
        "levels:16/235".into(),
        "levels:0/1".into(),
        "gamma:1/2".into(),
        "gamma:5/7".into(),
        "gamma:7/3".into(),
        "gamma:7/1".into(),
        "gamma:1/7".into(),
        format!("lut:{ident}"),
    ];
    for spec in specs {
        let (py, _) = pillow_tone(&src, &spec, 1, (0, 0, 16, 16), 0);
        let ours = ToneSpec::parse(&spec).unwrap().lut();
        assert_eq!(ours.to_vec(), py.to_vec(), "{spec}: table differs from Python's");
    }
}

#[test]
fn tone_requantize_matches_pillow() {
    // (w, h, subsampling, window, spec, output quality; 0 = the source's tables)
    let cases: [(u32, u32, u32, (usize, usize, usize, usize), &str, u8); 6] = [
        (64, 48, 2, (0, 0, 64, 48), "brightness:+32", 80),
        (48, 40, 2, (0, 0, 48, 40), "contrast:3/2", 0),
        (80, 64, 2, (16, 16, 48, 32), "gamma:1/2", 75),
        (64, 32, 1, (16, 8, 32, 16), "gamma:7/3", 90),
        (40, 24, 0, (0, 0, 40, 24), "levels:16/235", 0),
        (48, 40, 0, (8, 16, 24, 16), "brightness:-40", 60),
    ];
    for (w, h, ss, rect, spec, q) in cases {
        let name = format!("{w}x{h} s{ss} {rect:?} {spec} q{q}");
        let src = pillow_src(w, h, ss);
        let parsed = parse_jpeg(&src).unwrap();
        let blocks = decode_ecs(&src, &parsed).unwrap().blocks;
        let src_t = component_tables(&parsed).unwrap();
        let out_t = if q == 0 {
            [src_t[0], src_t[1], src_t[2]]
        } else {
            let [l, c] = ijg_quality_tables(q).unwrap();
            [l, c, c]
        };
        let lut = ToneSpec::parse(spec).unwrap().lut();
        let win = McuWindow::of_rect(&parsed, rect.0, rect.1, rect.2, rect.3).unwrap();
        let toned = tone_requantize_window_blocks(&parsed, &blocks, &win, &out_t, Some(&lut)).unwrap();
        let plain = requantize_window_blocks(&parsed, &blocks, &win, &out_t).unwrap();
        assert_eq!(toned.len(), plain.len());
        let (hs, vs) = (parsed.sof.components[0].h_sampling as usize, parsed.sof.components[0].v_sampling as usize);
        let nb = hs * vs + 2;
        for (i, (a, b)) in toned.iter().zip(&plain).enumerate() {
            if i % nb >= hs * vs {
                assert_eq!(a, b, "{name}: chroma block {i} changed");
            }
        }
        assert_ne!(toned, plain, "{name}: the curve changed nothing");
        let (py_lut, oracle) = pillow_tone(&src, spec, 1, rect, q);
        assert_eq!(py_lut.to_vec(), lut.to_vec(), "{name}: table");
        let n = check_luma_blocks(&parsed, &toned, rect.2, rect.3, &oracle, &out_t[0], &name);
        eprintln!("{name}: {n} luma blocks equal Pillow's");
    }
    // The identity table is the plain requantization.
    let src = pillow_src(48, 32, 2);
    let parsed = parse_jpeg(&src).unwrap();
    let blocks = decode_ecs(&src, &parsed).unwrap().blocks;
    let win = McuWindow::of_rect(&parsed, 0, 0, 48, 32).unwrap();
    let [l, c] = ijg_quality_tables(70).unwrap();
    let ident: ToneLut = std::array::from_fn(|x| x as u8);
    assert!(is_identity(&ident));
    assert_eq!(
        tone_requantize_window_blocks(&parsed, &blocks, &win, &[l, c, c], Some(&ident)).unwrap(),
        requantize_window_blocks(&parsed, &blocks, &win, &[l, c, c]).unwrap()
    );
}

#[test]
fn tone_halfscale_matches_pillow() {
    // (w, h, subsampling, window, spec, output quality; 0 = the source's tables)
    let cases: [(u32, u32, u32, (usize, usize, usize, usize), &str, u8); 5] = [
        (64, 64, 2, (0, 0, 64, 64), "gamma:2/1", 85),
        (96, 64, 2, (32, 16, 48, 32), "brightness:30", 0),
        (64, 32, 1, (16, 0, 32, 32), "contrast:5/4", 80),
        (48, 32, 0, (0, 0, 48, 32), "levels:30/200", 0),
        (64, 48, 0, (16, 16, 32, 32), "gamma:3/5", 70),
    ];
    for (w, h, ss, rect, spec, q) in cases {
        let name = format!("half-scale {w}x{h} s{ss} {rect:?} {spec} q{q}");
        let src = pillow_src(w, h, ss);
        let parsed = parse_jpeg(&src).unwrap();
        let blocks = decode_ecs(&src, &parsed).unwrap().blocks;
        let src_t = component_tables(&parsed).unwrap();
        let out_t = if q == 0 {
            [src_t[0], src_t[1], src_t[2]]
        } else {
            let [l, c] = ijg_quality_tables(q).unwrap();
            [l, c, c]
        };
        let lut = ToneSpec::parse(spec).unwrap().lut();
        let toned = resize_halfscale_window_blocks_tone(&parsed, &blocks, 2, rect, Some(&out_t), Some(&lut)).unwrap();
        let plain = resize_halfscale_window_blocks(&parsed, &blocks, 2, rect, Some(&out_t)).unwrap();
        let mapped: Vec<u8> = plain.planes.y.iter().map(|&v| lut[v as usize]).collect();
        assert_eq!(toned.planes.y, mapped, "{name}: mapped half-scale luma plane");
        assert_eq!((toned.planes.cb.clone(), toned.planes.cr.clone()), (plain.planes.cb, plain.planes.cr));
        let (hs, vs) = (parsed.sof.components[0].h_sampling as usize, parsed.sof.components[0].v_sampling as usize);
        let nb = hs * vs + 2;
        for (i, (a, b)) in toned.blocks.iter().zip(&plain.blocks).enumerate() {
            if i % nb >= hs * vs {
                assert_eq!(a, b, "{name}: chroma block {i} changed");
            }
        }
        let (_, oracle) = pillow_tone(&src, spec, 2, rect, q);
        let n = check_luma_blocks(&parsed, &toned.blocks, rect.2 / 2, rect.3 / 2, &oracle, &out_t[0], &name);
        eprintln!("{name}: {n} luma blocks equal Pillow's");
    }
}
