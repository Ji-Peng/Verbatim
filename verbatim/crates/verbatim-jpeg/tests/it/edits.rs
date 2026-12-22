//! Completeness, soundness, and CLI tests for coefficient-domain edits (`--grayscale`,
//! `--redact`, `--crop`, and their compositions) on synthetic Pillow JPEGs (4:2:0 and 4:2:2,
//! odd dimensions, stuffed bytes).

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::Command;

use jpeg_ref::entropy::decode_ecs;
use jpeg_ref::parse::parse_jpeg;
use verbatim_jpeg::{
    CropRect, Edit, EditPublic, EditStatement, JpegCircuit, JpegProof, PublicHeader, REDACTED_BLOCK, Witness,
    prove_edit,
};
use crate::common::{tmp, fresh_tmp, python, example_bin, reference_digest, stuffed_zeros, reencode_with_blocks};

/// A baseline JPEG from Pillow with varied textures (to force stuffed `0xFF 0x00` bytes),
/// an optional EXIF APP1 segment, and optional trailing bytes after EOI.
/// `subsampling`: 1 = 4:2:2, 2 = 4:2:0.
fn pillow_jpeg(w: u32, h: u32, quality: u32, subsampling: u32, exif: usize, trailing: usize) -> Vec<u8> {
    let out = fresh_tmp(&format!("edit_{w}x{h}_q{quality}_s{subsampling}_e{exif}_t{trailing}.jpg"));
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
            px[x, y] = (90, 140, 200)
            continue
        base = ((x * 7 + y * 3) % 256, (x * x + y) % 256, (y * 5 + x) % 256)
        n = random.randint(-70, 70) if random.random() < 0.30 else 0
        if x % 11 == 0:
            n += 80
        px[x, y] = tuple(max(0, min(255, c + n)) for c in base)
kw = {}
if exif:
    kw['exif'] = b'Exif\x00\x00' + bytes(i % 251 for i in range(exif - 6))
img.save(out, 'JPEG', quality=q, subsampling=ss, optimize=False, **kw)
if trailing:
    open(out, 'ab').write(bytes((i * 37 + 11) % 256 for i in range(trailing)))
"#;
    let mut args: Vec<String> = [w, h, quality, subsampling, exif as u32, trailing as u32].map(|v| v.to_string()).to_vec();
    args.push(out.to_string_lossy().into_owned());
    python(script, &args);
    std::fs::read(&out).expect("read generated JPEG")
}

/// Compare Pillow's raw Y plane of `orig` (via `draft('YCbCr')`, NOT `.convert('L')`) cropped to
/// `region` against Pillow's native `'L'` decode of `gray_jpg`. Returns differing pixel count.
fn pillow_compare_grayscale(orig: &[u8], gray_jpg: &[u8], region: CropRect) -> usize {
    let (a, b) = (fresh_tmp("cmp_gray_orig.jpg"), fresh_tmp("cmp_gray_out.jpg"));
    std::fs::write(&a, orig).unwrap();
    std::fs::write(&b, gray_jpg).unwrap();
    let script = r#"
import sys
from PIL import Image
a, b, x, y, w, h = sys.argv[1], sys.argv[2], *[int(v) for v in sys.argv[3:7]]
im_a = Image.open(a)
im_a.draft('YCbCr', im_a.size)
assert im_a.mode == 'YCbCr', f"expected YCbCr, got {im_a.mode}"
y_plane = im_a.crop((x, y, x + w, y + h)).getchannel('Y')

im_b = Image.open(b)
assert im_b.mode == 'L', f"expected grayscale L, got {im_b.mode}"
assert im_b.size == (w, h), f"size {im_b.size} != {(w, h)}"
diff = sum(p != q for p, q in zip(y_plane.getdata(), im_b.getdata()))
print(diff)
"#;
    let mut args = vec![a.to_string_lossy().into_owned(), b.to_string_lossy().into_owned()];
    args.extend([region.x, region.y, region.w, region.h].map(|v| v.to_string()));
    python(script, &args).trim().parse().unwrap()
}

/// Compare Pillow's decode of a color-redacted (possibly cropped) JPEG against the original:
/// returns `(y_diff_outside, y_diff_inside_from_128, rgb_diff_outside_interior, rgb_diff_inside_interior)`.
/// "interior" excludes pixels within 1 pixel of the crop border or any redaction rectangle border
/// (where libjpeg's fancy triangle chroma upsampling blends across boundaries in 4:2:0 / 4:2:2).
fn pillow_compare_redacted(orig: &[u8], redacted: &[u8], region: CropRect, rects: &[CropRect]) -> (usize, usize, usize, usize) {
    let (a, b) = (fresh_tmp("cmp_red_orig.jpg"), fresh_tmp("cmp_red_out.jpg"));
    std::fs::write(&a, orig).unwrap();
    std::fs::write(&b, redacted).unwrap();
    let rect_str = rects
        .iter()
        .map(|r| format!("{},{},{},{}", r.x, r.y, r.w, r.h))
        .collect::<Vec<_>>()
        .join(";");
    let script = r#"
import sys
from PIL import Image
a, b, rx, ry, rw, rh, rect_str = sys.argv[1], sys.argv[2], *[int(v) for v in sys.argv[3:7]], sys.argv[7]
rects = [tuple(int(v) for v in s.split(',')) for s in rect_str.split(';') if s]
def in_any(px, py):
    return any(x <= px < x + w and y <= py < y + h for x, y, w, h in rects)
def near_boundary(px, py):
    if px <= rx or px >= rx + rw - 1 or py <= ry or py >= ry + rh - 1:
        return True
    for x, y, w, h in rects:
        if x - 1 <= px <= x + w and y - 1 <= py <= y + h:
            if not (x + 1 <= px <= x + w - 2 and y + 1 <= py <= y + h - 2):
                return True
    return False

im_a = Image.open(a); im_a.draft('YCbCr', im_a.size); assert im_a.mode == 'YCbCr'
im_b = Image.open(b); im_b.draft('YCbCr', im_b.size); assert im_b.mode == 'YCbCr'
assert im_b.size == (rw, rh)
ya = list(im_a.crop((rx, ry, rx + rw, ry + rh)).getchannel('Y').getdata())
yb = list(im_b.getchannel('Y').getdata())
y_out = y_in = 0
for i, (p, q) in enumerate(zip(ya, yb)):
    px, py = rx + i % rw, ry + i // rw
    if in_any(px, py):
        if q != 128: y_in += 1
    else:
        if p != q: y_out += 1

ra = list(Image.open(a).convert('RGB').crop((rx, ry, rx + rw, ry + rh)).getdata())
rb = list(Image.open(b).convert('RGB').getdata())
rgb_out = rgb_in = 0
for i, (p, q) in enumerate(zip(ra, rb)):
    px, py = rx + i % rw, ry + i // rw
    if near_boundary(px, py):
        continue
    if in_any(px, py):
        if q != (128, 128, 128): rgb_in += 1
    else:
        if p != q: rgb_out += 1
print(y_out, y_in, rgb_out, rgb_in)
"#;
    let mut args = vec![a.to_string_lossy().into_owned(), b.to_string_lossy().into_owned()];
    args.extend([region.x, region.y, region.w, region.h].map(|v| v.to_string()));
    args.push(rect_str);
    let out = python(script, &args);
    let v: Vec<usize> = out.split_whitespace().map(|s| s.parse().unwrap()).collect();
    (v[0], v[1], v[2], v[3])
}

/// Compare Pillow's `'L'` decode of a grayscale + redacted JPEG against original `Y` plane
/// (exact everywhere, including 1-pixel borders, because grayscale has no chroma upsampling).
fn pillow_compare_gray_redacted(orig: &[u8], out_jpg: &[u8], region: CropRect, rects: &[CropRect]) -> (usize, usize) {
    let (a, b) = (fresh_tmp("cmp_gr_orig.jpg"), fresh_tmp("cmp_gr_out.jpg"));
    std::fs::write(&a, orig).unwrap();
    std::fs::write(&b, out_jpg).unwrap();
    let rect_str = rects
        .iter()
        .map(|r| format!("{},{},{},{}", r.x, r.y, r.w, r.h))
        .collect::<Vec<_>>()
        .join(";");
    let script = r#"
import sys
from PIL import Image
a, b, rx, ry, rw, rh, rect_str = sys.argv[1], sys.argv[2], *[int(v) for v in sys.argv[3:7]], sys.argv[7]
rects = [tuple(int(v) for v in s.split(',')) for s in rect_str.split(';') if s]
def in_any(px, py):
    return any(x <= px < x + w and y <= py < y + h for x, y, w, h in rects)
im_a = Image.open(a); im_a.draft('YCbCr', im_a.size); assert im_a.mode == 'YCbCr'
ya = list(im_a.crop((rx, ry, rx + rw, ry + rh)).getchannel('Y').getdata())
im_b = Image.open(b); assert im_b.mode == 'L' and im_b.size == (rw, rh)
yb = list(im_b.getdata())
y_out = y_in = 0
for i, (p, q) in enumerate(zip(ya, yb)):
    px, py = rx + i % rw, ry + i // rw
    if in_any(px, py):
        if q != 128: y_in += 1
    else:
        if p != q: y_out += 1
print(y_out, y_in)
"#;
    let mut args = vec![a.to_string_lossy().into_owned(), b.to_string_lossy().into_owned()];
    args.extend([region.x, region.y, region.w, region.h].map(|v| v.to_string()));
    args.push(rect_str);
    let out = python(script, &args);
    let v: Vec<usize> = out.split_whitespace().map(|s| s.parse().unwrap()).collect();
    (v[0], v[1])
}

/// Independent coefficient-level check of a grayscale output against the original via `jpeg-ref`.
fn check_grayscale_coeffs(orig: &[u8], gray: &[u8], region: CropRect, redact: &[CropRect]) {
    let po = parse_jpeg(orig).unwrap();
    let do_ = decode_ecs(orig, &po).unwrap();
    let pg = parse_jpeg(gray).unwrap();
    let dg = decode_ecs(gray, &pg).unwrap();
    assert_eq!(pg.sof.components.len(), 1);
    assert_eq!((pg.sof.width as usize, pg.sof.height as usize), (region.w, region.h));
    let hs = po.sof.max_h_sampling as usize;
    let vs = po.sof.max_v_sampling as usize;
    let nb = po.sof.blocks_per_mcu;
    let bx0 = region.x / 8;
    let by0 = region.y / 8;
    let bw = region.w.div_ceil(8);
    let bh = region.h.div_ceil(8);
    assert_eq!(dg.blocks.len(), bw * bh);
    for dy in 0..bh {
        for dx in 0..bw {
            let (bx, by) = (bx0 + dx, by0 + dy);
            let redacted = redact.iter().any(|r| {
                bx >= r.x / 8 && bx < (r.x + r.w).div_ceil(8) && by >= r.y / 8 && by < (r.y + r.h).div_ceil(8)
            });
            let got = dg.blocks[dy * bw + dx];
            if redacted {
                assert_eq!(got, REDACTED_BLOCK, "redacted Y block ({bx},{by}) is not constant");
            } else {
                let m = (by / vs) * po.sof.mcu_cols + (bx / hs);
                let blk = (by % vs) * hs + (bx % hs);
                assert_eq!(got, do_.blocks[m * nb + blk], "Y block ({bx},{by}) differs from original");
            }
        }
    }
}

/// Independent coefficient-level check of a color redacted (and optionally cropped) output via `jpeg-ref`.
fn check_redacted_coeffs(orig: &[u8], edited: &[u8], region: CropRect, redact: &[CropRect]) {
    let po = parse_jpeg(orig).unwrap();
    let do_ = decode_ecs(orig, &po).unwrap();
    let pe = parse_jpeg(edited).unwrap();
    let de = decode_ecs(edited, &pe).unwrap();
    assert_eq!(pe.sof.sampling, po.sof.sampling);
    assert_eq!((pe.sof.width as usize, pe.sof.height as usize), (region.w, region.h));
    let mcu_w = 8 * po.sof.max_h_sampling as usize;
    let mcu_h = 8 * po.sof.max_v_sampling as usize;
    let nb = po.sof.blocks_per_mcu;
    let mx0 = region.x / mcu_w;
    let my0 = region.y / mcu_h;
    let mw = region.w.div_ceil(mcu_w);
    let mh = region.h.div_ceil(mcu_h);
    assert_eq!(de.blocks.len(), mw * mh * nb);
    for dy in 0..mh {
        for dx in 0..mw {
            let (mx, my) = (mx0 + dx, my0 + dy);
            let redacted = redact.iter().any(|r| {
                mx >= r.x / mcu_w
                    && mx < (r.x + r.w).div_ceil(mcu_w)
                    && my >= r.y / mcu_h
                    && my < (r.y + r.h).div_ceil(mcu_h)
            });
            let dst_m = dy * mw + dx;
            let src_m = my * po.sof.mcu_cols + mx;
            for blk in 0..nb {
                let got = de.blocks[dst_m * nb + blk];
                if redacted {
                    assert_eq!(got, REDACTED_BLOCK, "redacted MCU ({mx},{my}) blk {blk} not constant");
                } else {
                    assert_eq!(got, do_.blocks[src_m * nb + blk], "MCU ({mx},{my}) blk {blk} differs");
                }
            }
        }
    }
}

fn prove_witness(c: &JpegCircuit, wit: &Witness, public: &EditPublic) -> Option<JpegProof> {
    let w = catch_unwind(AssertUnwindSafe(|| c.run(wit))).ok()?;
    let seg = c.public_segment(&public.digest, &public.blocks).ok()?;
    Some(c.prove_witness(&w, &seg))
}

fn verify_circuit(c: &JpegCircuit, public: &EditPublic, proof: &JpegProof) -> Result<(), String> {
    let seg = c.public_segment(&public.digest, &public.blocks)?;
    c.verify_segment(&seg, proof).map_err(|e| format!("proof rejected: {e:?}"))
}

fn verdict(_stmt: &EditStatement, c: &JpegCircuit, public: &EditPublic, proof: Option<JpegProof>) -> &'static str {
    match proof {
        None => "prover",
        Some(p) => match verify_circuit(c, public, &p) {
            Err(_) => "verifier",
            Ok(()) => panic!("a false statement was accepted"),
        },
    }
}

/// Flip the sign of the first nonzero AC coefficient in a block of component `want_comp` inside
/// MCU `m` (or any block if `want_comp` is `None`), adapting its token window so the MCU circuit
/// still holds.
fn flip_ac_sign_comp(c: &JpegCircuit, wit: &mut Witness, m: usize, want_comp: Option<usize>) -> (usize, usize) {
    use circuits_entropy::token::{AC_MAG_BITS, WIN_BITS, WIN_WORDS, coef_bit};
    let nb = c.layout.components.len();
    let (b, k) = (0..nb)
        .filter(|&b| want_comp.is_none_or(|wc| c.layout.components[b] == wc))
        .flat_map(|b| (1..64).map(move |k| (b, k)))
        .find(|&(b, k)| wit.blocks[m * nb + b][k] != 0)
        .expect("a nonzero AC coefficient for requested component");
    let g = m * nb + b;
    let v = wit.blocks[g][k];
    let size = 16 - v.unsigned_abs().leading_zeros() as usize;
    assert!(size <= AC_MAG_BITS);
    wit.blocks[g][k] = -v;
    let at = 6 * 128 * b + coef_bit(k);
    wit.coef[m][at / 128] ^= 1u128 << (at % 128);
    let w = 128 * WIN_WORDS * b + WIN_BITS * k;
    for p in 0..size {
        let t = w + p;
        wit.win[m][t / 128] ^= 1u128 << (t % 128);
    }
    (g, k)
}

#[test]
fn grayscale_420_and_422_odd_dimensions_and_crop() {
    let _slot = crate::common::test_slot();
    // 1. 4:2:0 with odd width & odd height (70x54: ceil(70/8)=9, ceil(54/8)=7 -> drops both
    //    right padding Y-block col and bottom padding Y-block row, exercising all 4 DC masks).
    let f420 = pillow_jpeg(70, 54, 85, 2, 600, 37);
    let h420 = PublicHeader::from_file(&f420, &[]).unwrap();
    assert!(stuffed_zeros(&f420, &h420) > 0, "4:2:0 test image has no stuffed bytes");
    let app1 = h420.segments.iter().find(|s| s.marker == 0xE1).unwrap();
    let excl = [(app1.offset + 10, app1.end() - (app1.offset + 10))];

    // Whole-image grayscale on 70x54 4:2:0.
    {
        let (stmt, public, proof) = prove_edit(&f420, &excl, Edit::grayscale()).expect("prove gray 4:2:0");
        assert_eq!(public.digest, reference_digest(&f420, &excl));
        let (params, c) = stmt.setup().unwrap();
        assert_eq!(c.layout.plan.published.len(), 9 * 7);
        assert!(c.layout.plan.published.iter().all(|pb| params.components[pb.blk] == 0));
        assert_eq!(c.layout.plan.partial_dc_masks(params.components.len()).len(), 4);
        verify_circuit(&c, &public, &proof).expect("verify gray 4:2:0");
        let gray = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
        stmt.verify_file(&gray, &public, &proof).expect("verify_file gray 4:2:0");
        check_grayscale_coeffs(&f420, &gray, CropRect { x: 0, y: 0, w: 70, h: 54 }, &[]);
        assert_eq!(pillow_compare_grayscale(&f420, &gray, CropRect { x: 0, y: 0, w: 70, h: 54 }), 0);
        flock_core::scratch::clear();
    }

    // Grayscale + 8px-aligned crop reaching odd right & bottom edges on 70x54 4:2:0.
    {
        let crop = CropRect { x: 8, y: 8, w: 62, h: 46 };
        let (stmt, public, proof) = prove_edit(&f420, &excl, Edit::grayscale_crop(crop)).expect("prove gray+crop 4:2:0");
        let (params, c) = stmt.setup().unwrap();
        verify_circuit(&c, &public, &proof).expect("verify gray+crop 4:2:0");
        let gray = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
        c.layout.plan.check_file(&gray, &params, &public.blocks).expect("check gray+crop 4:2:0");
        check_grayscale_coeffs(&f420, &gray, crop, &[]);
        assert_eq!(pillow_compare_grayscale(&f420, &gray, crop), 0);
        flock_core::scratch::clear();
    }

    // 2. 4:2:2 with odd width & non-multiple-of-8 height (70x43: ceil(70/8)=9 -> drops right
    //    padding Y-block col; ceil(43/8)=6).
    let mut f422 = pillow_jpeg(70, 43, 90, 1, 300, 19);
    let h422 = PublicHeader::from_file(&f422, &[]).unwrap();
    assert!(stuffed_zeros(&f422, &h422) > 0, "4:2:2 test image has no stuffed bytes");
    let app11 = h422.segments.iter().find(|s| s.marker == 0xE1).unwrap();
    f422[app11.offset + 1] = 0xEB;
    let excl = [(app11.offset, app11.end() - app11.offset)];

    for (edit, region) in [
        (Edit::grayscale(), CropRect { x: 0, y: 0, w: 70, h: 43 }),
        (Edit::grayscale_crop(CropRect { x: 16, y: 8, w: 54, h: 35 }), CropRect { x: 16, y: 8, w: 54, h: 35 }),
    ] {
        let (stmt, public, proof) = prove_edit(&f422, &excl, edit).expect("prove gray 4:2:2");
        assert_eq!(public.digest, reference_digest(&f422, &excl));
        let (params, c) = stmt.setup().unwrap();
        verify_circuit(&c, &public, &proof).expect("verify gray 4:2:2");
        let gray = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
        c.layout.plan.check_file(&gray, &params, &public.blocks).expect("check gray 4:2:2");
        check_grayscale_coeffs(&f422, &gray, region, &[]);
        assert_eq!(pillow_compare_grayscale(&f422, &gray, region), 0);
        flock_core::scratch::clear();
    }
}

#[test]
fn redaction_420_and_422_multi_rect_and_compositions() {
    let _slot = crate::common::test_slot();
    // 1. 4:2:0 odd dimensions (70x54): two redaction rectangles (one reaching the odd corner).
    let f420 = pillow_jpeg(70, 54, 85, 2, 500, 29);
    let h420 = PublicHeader::from_file(&f420, &[]).unwrap();
    assert!(stuffed_zeros(&f420, &h420) > 0, "4:2:0 redaction image has no stuffed bytes");
    let rects = vec![CropRect { x: 16, y: 16, w: 16, h: 16 }, CropRect { x: 48, y: 32, w: 22, h: 22 }];

    {
        let (stmt, public, proof) = prove_edit(&f420, &[], Edit::redact(rects.clone())).expect("prove redact 4:2:0");
        assert_eq!(public.digest, reference_digest(&f420, &[]));
        let (params, c) = stmt.setup().unwrap();
        verify_circuit(&c, &public, &proof).expect("verify redact 4:2:0");
        let edited = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
        c.layout.plan.check_file(&edited, &params, &public.blocks).expect("check redact 4:2:0");
        let full = CropRect { x: 0, y: 0, w: 70, h: 54 };
        check_redacted_coeffs(&f420, &edited, full, &rects);
        let (y_out, y_in, rgb_out, rgb_in) = pillow_compare_redacted(&f420, &edited, full, &rects);
        assert_eq!((y_out, y_in, rgb_out, rgb_in), (0, 0, 0, 0), "Pillow mismatch on 4:2:0 redaction");
        flock_core::scratch::clear();
    }

    // Crop + redaction composition (color).
    {
        let crop = CropRect { x: 16, y: 0, w: 54, h: 54 };
        let r = vec![CropRect { x: 32, y: 16, w: 16, h: 16 }];
        let edit = Edit::compose(Some(crop), false, r.clone());
        let (stmt, public, proof) = prove_edit(&f420, &[], edit).expect("prove crop+redact");
        let (params, c) = stmt.setup().unwrap();
        verify_circuit(&c, &public, &proof).expect("verify crop+redact");
        let edited = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
        c.layout.plan.check_file(&edited, &params, &public.blocks).expect("check crop+redact");
        check_redacted_coeffs(&f420, &edited, crop, &r);
        let (y_out, y_in, rgb_out, rgb_in) = pillow_compare_redacted(&f420, &edited, crop, &r);
        assert_eq!((y_out, y_in, rgb_out, rgb_in), (0, 0, 0, 0), "Pillow mismatch on crop+redaction");
        flock_core::scratch::clear();
    }

    // Grayscale + crop + redaction composition.
    {
        let crop = CropRect { x: 8, y: 8, w: 62, h: 46 };
        let r = vec![CropRect { x: 16, y: 16, w: 16, h: 16 }];
        let edit = Edit::compose(Some(crop), true, r.clone());
        let (stmt, public, proof) = prove_edit(&f420, &[], edit).expect("prove gray+crop+redact");
        let (params, c) = stmt.setup().unwrap();
        verify_circuit(&c, &public, &proof).expect("verify gray+crop+redact");
        let edited = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
        c.layout.plan.check_file(&edited, &params, &public.blocks).expect("check gray+crop+redact");
        check_grayscale_coeffs(&f420, &edited, crop, &r);
        assert_eq!(pillow_compare_gray_redacted(&f420, &edited, crop, &r), (0, 0));
        flock_core::scratch::clear();
    }

    // 2. 4:2:2 odd dimensions (70x43): two redaction rectangles reaching edges.
    let f422 = pillow_jpeg(70, 43, 90, 1, 300, 0);
    let h422 = PublicHeader::from_file(&f422, &[]).unwrap();
    assert!(stuffed_zeros(&f422, &h422) > 0, "4:2:2 redaction image has no stuffed bytes");
    let rects = vec![CropRect { x: 0, y: 8, w: 16, h: 16 }, CropRect { x: 48, y: 32, w: 22, h: 11 }];
    let (stmt, public, proof) = prove_edit(&f422, &[], Edit::redact(rects.clone())).expect("prove redact 4:2:2");
    let (params, c) = stmt.setup().unwrap();
    verify_circuit(&c, &public, &proof).expect("verify redact 4:2:2");
    let edited = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
    c.layout.plan.check_file(&edited, &params, &public.blocks).expect("check redact 4:2:2");
    let full = CropRect { x: 0, y: 0, w: 70, h: 43 };
    check_redacted_coeffs(&f422, &edited, full, &rects);
    let (y_out, y_in, rgb_out, rgb_in) = pillow_compare_redacted(&f422, &edited, full, &rects);
    assert_eq!((y_out, y_in, rgb_out, rgb_in), (0, 0, 0, 0), "Pillow mismatch on 4:2:2 redaction");
    flock_core::scratch::clear();
}

#[test]
fn dc_privacy_and_chroma_hash_binding() {
    let _slot = crate::common::test_slot();
    let f1 = pillow_jpeg(64, 48, 75, 2, 400, 17);
    let p1 = parse_jpeg(&f1).unwrap();
    let d1 = decode_ecs(&f1, &p1).unwrap();
    let nb = p1.sof.blocks_per_mcu;

    // 1. Changing a redacted MCU's DC and AC leaves the published blocks and redacted output JPEG
    //    bit-identical (no DC prediction leakage across redacted boundaries), while changing the
    //    SHA-256 digest so the new proof fails against the original digest.
    {
        let edit = Edit::redact(vec![CropRect { x: 16, y: 16, w: 16, h: 16 }]);
        let mut blocks2 = d1.blocks.clone();
        let red_m = p1.sof.mcu_cols + 1;
        blocks2[red_m * nb][0] += 35; // shift Y DC of redacted MCU
        blocks2[red_m * nb + 4][0] -= 20; // shift Cb DC of redacted MCU
        blocks2[red_m * nb + 1][5] ^= 1; // perturb AC of redacted MCU
        let f2 = reencode_with_blocks(&f1, &blocks2);

        let (stmt1, pub1, proof1) = prove_edit(&f1, &[], edit.clone()).unwrap();
        let (stmt2, pub2, proof2) = prove_edit(&f2, &[], edit).unwrap();
        let (par1, c1) = stmt1.setup().unwrap();
        let (par2, c2) = stmt2.setup().unwrap();
        verify_circuit(&c1, &pub1, &proof1).unwrap();
        verify_circuit(&c2, &pub2, &proof2).unwrap();

        assert_eq!(pub1.blocks, pub2.blocks, "redacted MCU leaked into published blocks");
        let out1 = c1.layout.plan.write_jpeg(&par1, &pub1.blocks).unwrap();
        let out2 = c2.layout.plan.write_jpeg(&par2, &pub2.blocks).unwrap();
        assert_eq!(out1, out2, "redacted MCU leaked into published JPEG");
        assert_ne!(pub1.digest, pub2.digest, "changing redacted MCU must change digest");
        let forged = EditPublic { digest: pub1.digest, blocks: pub2.blocks.clone() };
        assert!(verify_circuit(&c2, &forged, &proof2).is_err());
        flock_core::scratch::clear();
    }

    // 2. Changing a chroma coefficient in a grayscale proof leaves the published Y blocks and
    //    grayscale output JPEG bit-identical (does not affect verification of the public output),
    //    but changes the file's digest and fails verification against the original digest.
    {
        let mut blocks2 = d1.blocks.clone();
        blocks2[4][0] += 25; // Cb DC of MCU 0
        blocks2[nb + 5][3] = if blocks2[nb + 5][3] == 0 { 5 } else { -blocks2[nb + 5][3] }; // Cr AC of MCU 1
        let f2 = reencode_with_blocks(&f1, &blocks2);

        let (stmt1, pub1, proof1) = prove_edit(&f1, &[], Edit::grayscale()).unwrap();
        let (stmt2, pub2, proof2) = prove_edit(&f2, &[], Edit::grayscale()).unwrap();
        let (par1, c1) = stmt1.setup().unwrap();
        let (par2, c2) = stmt2.setup().unwrap();
        verify_circuit(&c1, &pub1, &proof1).unwrap();
        verify_circuit(&c2, &pub2, &proof2).unwrap();

        assert_eq!(pub1.blocks, pub2.blocks, "chroma change altered grayscale public Y blocks");
        let out1 = c1.layout.plan.write_jpeg(&par1, &pub1.blocks).unwrap();
        let out2 = c2.layout.plan.write_jpeg(&par2, &pub2.blocks).unwrap();
        assert_eq!(out1, out2, "chroma change altered grayscale JPEG");
        assert!(c1.layout.plan.check_file(&out2, &par1, &pub1.blocks).is_ok());
        assert_ne!(pub1.digest, pub2.digest, "chroma change must alter SHA-256 digest");
        let forged = EditPublic { digest: pub1.digest, blocks: pub2.blocks.clone() };
        assert!(verify_circuit(&c2, &forged, &proof2).is_err());
        flock_core::scratch::clear();
    }
}

#[test]
fn edit_negatives_and_cli() {
    let _slot = crate::common::test_slot();
    let f420 = pillow_jpeg(64, 48, 75, 2, 600, 37);
    let mut report: Vec<(String, &'static str)> = Vec::new();

    // --- Grayscale negatives ---
    {
        let (stmt, public, proof) = prove_edit(&f420, &[], Edit::grayscale()).unwrap();
        let (params, c) = stmt.setup().unwrap();
        verify_circuit(&c, &public, &proof).unwrap();
        let honest_wit = Witness::new(&f420, &c.layout).unwrap();

        // Published Y AC and Y DC tampered against the honest proof.
        for (name, slot) in [("grayscale: wrong public Y AC", 5), ("grayscale: wrong public Y DC", 0)] {
            let mut p = public.clone();
            p.blocks[2][slot] += 1;
            assert!(verify_circuit(&c, &p, &proof).is_err(), "{name} accepted");
            report.push((name.into(), "verifier"));
        }

        // Witness Y coefficient changed (window adapted, published as changed).
        let y_mcu = (0..c.layout.mcu_count())
            .find(|&m| (0..4).any(|b| honest_wit.blocks[m * 6 + b][1..].iter().any(|&v| v != 0)))
            .unwrap();
        {
            let mut wit = honest_wit.clone();
            flip_ac_sign_comp(&c, &mut wit, y_mcu, Some(0));
            let p = EditPublic { digest: public.digest, blocks: wit.published_blocks(&c.layout) };
            assert_ne!(p.blocks, public.blocks);
            report.push(("grayscale: Y coef changed in witness".into(), verdict(&stmt, &c, &p, prove_witness(&c, &wit, &p))));
        }

        // Hidden chroma coefficient changed in witness (window adapted, public unchanged) -> bus rejects.
        let (c_mcu, c_comp) = (0..c.layout.mcu_count())
            .find_map(|m| {
                (4..6).find_map(|b| {
                    honest_wit.blocks[m * 6 + b][1..]
                        .iter()
                        .any(|&v| v != 0)
                        .then_some((m, c.layout.components[b]))
                })
            })
            .expect("a chroma block with a nonzero AC coefficient");
        {
            let mut wit = honest_wit.clone();
            flip_ac_sign_comp(&c, &mut wit, c_mcu, Some(c_comp));
            let p = EditPublic { digest: public.digest, blocks: wit.published_blocks(&c.layout) };
            assert_eq!(p.blocks, public.blocks);
            report.push(("grayscale: chroma coef changed in witness".into(), verdict(&stmt, &c, &p, prove_witness(&c, &wit, &p))));
        }

        // Verify chroma DC bits (48..128) are zeroed in the masked DC output: flipping a chroma
        // DC bit directly in the public segment must be rejected by the verifier.
        {
            let mut seg = c.public_segment(&public.digest, &public.blocks).unwrap();
            let last_dc_idx = seg.len() - 1; // last MaskDc output or last Redact output; flip bit 48 on a known MaskDc word
            // Find any word whose value matches MCU 0's masked Y DC word.
            let y0_dc: u128 = (0..4).fold(0u128, |acc, b| {
                acc | ((public.blocks[b][0] as i32 as u32 & 0xFFF) as u128) << (12 * b)
            });
            let dc_pos = seg.iter().position(|w| (w.lo as u128 | ((w.hi as u128) << 64)) == y0_dc).unwrap_or(last_dc_idx);
            let orig_word = seg[dc_pos].lo as u128 | ((seg[dc_pos].hi as u128) << 64);
            assert_eq!(orig_word >> 48, 0, "grayscale DC word has nonzero chroma bits");
            let bad = orig_word | (1u128 << 48);
            seg[dc_pos] = flock_field::F128::new(bad as u64, (bad >> 64) as u64);
            assert!(c.verify_segment(&seg, &proof).is_err(), "nonzero chroma DC bit accepted");
            report.push(("grayscale: chroma DC bit forced in public segment".into(), "verifier"));
        }

        // Published grayscale JPEG with a Y coefficient altered -> file check rejects.
        {
            let mut bad_blocks = public.blocks.clone();
            bad_blocks[1][4] += 1;
            let bad_jpg = c.layout.plan.write_jpeg(&params, &bad_blocks).unwrap();
            assert!(c.layout.plan.check_file(&bad_jpg, &params, &public.blocks).is_err());
            report.push(("grayscale: output JPEG Y coef changed".into(), "file check"));
        }
        flock_core::scratch::clear();
    }

    // --- Redaction negatives ---
    {
        let redact_rect = CropRect { x: 16, y: 16, w: 32, h: 16 };
        let edit = Edit::redact(vec![redact_rect]);
        let (stmt, public, proof) = prove_edit(&f420, &[], edit).unwrap();
        let (params, c) = stmt.setup().unwrap();
        verify_circuit(&c, &public, &proof).unwrap();
        let honest_wit = Witness::new(&f420, &c.layout).unwrap();

        // Redacted MCU in published JPEG whose pattern is not the constant -> file check rejects.
        {
            let good_jpg = c.layout.plan.write_jpeg(&params, &public.blocks).unwrap();
            let parsed = parse_jpeg(&good_jpg).unwrap();
            let mut decoded = decode_ecs(&good_jpg, &parsed).unwrap().blocks;
            let red_m = params.mcu_cols + 1; // MCU (1, 1) is inside redact_rect
            for (name, slot) in [("redaction: redacted MCU non-constant DC", 0), ("redaction: redacted MCU non-constant AC", 3)] {
                let mut mutated = decoded.clone();
                mutated[red_m * 6][slot] = 7;
                let bad_jpg = reencode_with_blocks(&good_jpg, &mutated);
                assert!(c.layout.plan.check_file(&bad_jpg, &params, &public.blocks).is_err(), "{name} accepted");
                report.push((name.into(), "file check"));
            }
            // Non-redacted MCU in published JPEG with a wrong coefficient -> file check rejects.
            decoded[0][5] += 1;
            let bad_jpg = reencode_with_blocks(&good_jpg, &decoded);
            assert!(c.layout.plan.check_file(&bad_jpg, &params, &public.blocks).is_err());
            report.push(("redaction: non-redacted MCU altered in JPEG".into(), "file check"));
        }

        // Non-redacted MCU wrong AC / DC in public blocks against honest proof.
        for (name, slot) in [("redaction: wrong public non-redacted AC", 6), ("redaction: wrong public non-redacted DC", 0)] {
            let mut p = public.clone();
            p.blocks[0][slot] += 1;
            assert!(verify_circuit(&c, &p, &proof).is_err(), "{name} accepted");
            report.push((name.into(), "verifier"));
        }

        // Non-redacted MCU changed in witness (window adapted, published as changed).
        let non_red = (0..c.layout.mcu_count())
            .find(|&m| c.layout.plan.by_mcu[m].dc_mask != 0 && (0..6).any(|b| honest_wit.blocks[m * 6 + b][1..].iter().any(|&v| v != 0)))
            .unwrap();
        {
            let mut wit = honest_wit.clone();
            flip_ac_sign_comp(&c, &mut wit, non_red, None);
            let p = EditPublic { digest: public.digest, blocks: wit.published_blocks(&c.layout) };
            report.push(("redaction: non-redacted MCU changed in witness".into(), verdict(&stmt, &c, &p, prove_witness(&c, &wit, &p))));
        }

        // Redacted MCU changed in witness (window adapted, public unchanged) -> bus rejects.
        let red_m = (0..c.layout.mcu_count())
            .find(|&m| c.layout.plan.by_mcu[m].dc_mask == 0 && (0..6).any(|b| honest_wit.blocks[m * 6 + b][1..].iter().any(|&v| v != 0)))
            .unwrap();
        {
            let mut wit = honest_wit.clone();
            flip_ac_sign_comp(&c, &mut wit, red_m, None);
            let p = EditPublic { digest: public.digest, blocks: wit.published_blocks(&c.layout) };
            assert_eq!(p.blocks, public.blocks);
            report.push(("redaction: redacted MCU changed in witness".into(), verdict(&stmt, &c, &p, prove_witness(&c, &wit, &p))));
        }
        flock_core::scratch::clear();
    }

    // --- Alignment rejection in verifier (`Edit::plan` / `EditStatement::setup`) ---
    {
        let h420 = PublicHeader::from_file(&f420, &[]).unwrap();
        for bad in [(8, 0, 16, 16), (0, 8, 16, 16), (0, 0, 24, 16), (0, 0, 16, 24), (48, 32, 32, 16), (0, 0, 0, 16)] {
            let s = EditStatement {
                header: h420.clone(),
                edit: Edit::redact(vec![CropRect { x: bad.0, y: bad.1, w: bad.2, h: bad.3 }]),
                nu: None,
            };
            assert!(s.setup().is_err(), "4:2:0 misaligned redaction {bad:?} accepted");
        }
        report.push(("redaction: 4:2:0 misaligned rects".into(), "verifier"));

        let f422 = pillow_jpeg(64, 48, 80, 1, 0, 0);
        let h422 = PublicHeader::from_file(&f422, &[]).unwrap();
        for bad in [(8, 0, 16, 8), (0, 0, 24, 8), (0, 4, 16, 8), (0, 0, 16, 4)] {
            let s = EditStatement {
                header: h422.clone(),
                edit: Edit::redact(vec![CropRect { x: bad.0, y: bad.1, w: bad.2, h: bad.3 }]),
                nu: None,
            };
            assert!(s.setup().is_err(), "4:2:2 misaligned redaction {bad:?} accepted");
        }
        report.push(("redaction: 4:2:2 misaligned rects".into(), "verifier"));

        // Grayscale allows 8x8 alignment but rejects non-8x8 alignment.
        for bad in [(4, 0, 16, 16), (0, 0, 12, 8)] {
            let s = EditStatement {
                header: h420.clone(),
                edit: Edit::grayscale_crop(CropRect { x: bad.0, y: bad.1, w: bad.2, h: bad.3 }),
                nu: None,
            };
            assert!(s.setup().is_err(), "grayscale misaligned crop {bad:?} accepted");
        }
        report.push(("grayscale: non-8x8 aligned crop".into(), "verifier"));
    }

    // --- CLI checks (`prove-edit` and `prove-crop`) ---
    let jpg_path = tmp("cli_test_64x48.jpg");
    std::fs::write(&jpg_path, &f420).unwrap();
    let prove_edit_bin = example_bin("prove-edit");
    assert!(
        prove_edit_bin.exists(),
        "build examples first: `cargo build --release -p verbatim-jpeg --examples` (missing {prove_edit_bin:?})"
    );
    // Misaligned redaction rejected by CLI.
    let bad_cli = Command::new(&prove_edit_bin)
        .args([jpg_path.to_str().unwrap(), "--redact", "8,0,16,16"])
        .output()
        .expect("run prove-edit");
    assert!(!bad_cli.status.success(), "CLI accepted misaligned redaction");
    let stderr = String::from_utf8_lossy(&bad_cli.stderr);
    assert!(stderr.contains("not aligned"), "unexpected CLI stderr: {stderr}");
    report.push(("redaction: misaligned rect via prove-edit CLI".into(), "CLI"));

    // Valid `--grayscale` via CLI succeeds and produces a valid grayscale JPEG.
    let gray_out = tmp("cli_out.gray.jpg");
    let ok_cli = Command::new(&prove_edit_bin)
        .args([jpg_path.to_str().unwrap(), "--grayscale", "--out", gray_out.to_str().unwrap()])
        .output()
        .expect("run prove-edit --grayscale");
    assert!(ok_cli.status.success(), "prove-edit --grayscale failed: {}", String::from_utf8_lossy(&ok_cli.stderr));
    let gray_bytes = std::fs::read(&gray_out).unwrap();
    assert_eq!(pillow_compare_grayscale(&f420, &gray_bytes, CropRect { x: 0, y: 0, w: 64, h: 48 }), 0);

    // Backwards-compatible `prove-crop` CLI still works with identical output format.
    let prove_crop_bin = example_bin("prove-crop");
    assert!(prove_crop_bin.exists(), "missing {prove_crop_bin:?}");
    let crop_out = tmp("cli_out.crop.jpg");
    let crop_cli = Command::new(&prove_crop_bin)
        .args([jpg_path.to_str().unwrap(), "--crop", "16,16,32,16", "--out", crop_out.to_str().unwrap()])
        .output()
        .expect("run prove-crop");
    assert!(crop_cli.status.success(), "prove-crop failed: {}", String::from_utf8_lossy(&crop_cli.stderr));
    let stdout = String::from_utf8_lossy(&crop_cli.stdout);
    assert!(stdout.contains("crop: CropRect { x: 16, y: 16, w: 32, h: 16 }"));
    assert!(stdout.contains("cropped file:"));
    assert!(stdout.contains("decodes to the public blocks"));

    for (name, by) in &report {
        eprintln!("  {name:<48} rejected by {by}");
    }
    flock_core::scratch::clear();
}
