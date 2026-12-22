//! Completeness and soundness of the hash-bound crop proof on deterministic `jpeg-ref` JPEGs
//! (Annex K tables, 4:2:0 and 4:2:2), cross-checked against Pillow's decoder.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use jpeg_ref::parse::Sampling;
use verbatim_jpeg::circuit::{Kind, SlotRows};
use verbatim_jpeg::crop::{check_cropped_file, write_cropped_jpeg};
use verbatim_jpeg::layout::{ColourTag, Segment};
use verbatim_jpeg::{CropPublic, CropRect, CropStatement, JpegCircuit, JpegProof, PublicHeader, Witness, prove_crop};
use crate::common::{python, reference_digest, stuffed_zeros};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn tmp_unique(prefix: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{prefix}_{pid}_{seq}.{ext}"))
}

/// Pillow's decode of the crop region of the original against its decode of the cropped file:
/// the number of differing pixels in luma (YCbCr without colour conversion), in RGB, and in RGB
/// away from the crop's one-pixel border.
fn pillow_compare(orig: &[u8], cropped: &[u8], c: &CropRect) -> (usize, usize, usize) {
    let (a, b) = (tmp_unique("cmp_orig", "jpg"), tmp_unique("cmp_crop", "jpg"));
    std::fs::write(&a, orig).unwrap();
    std::fs::write(&b, cropped).unwrap();
    let script = r#"
import sys
from PIL import Image
a, b, x, y, w, h = sys.argv[1], sys.argv[2], *[int(v) for v in sys.argv[3:7]]
def pixels(im):
    return im.get_flattened_data() if hasattr(im, 'get_flattened_data') else im.getdata()
def load(p, mode):
    with Image.open(p) as im:
        if mode == 'YCbCr':
            im.draft('YCbCr', im.size)
            assert im.mode == 'YCbCr'
        out = im.convert(mode) if im.mode != mode else im.copy()
        return out
A, B = load(a, 'YCbCr').crop((x, y, x + w, y + h)), load(b, 'YCbCr')
assert B.size == (w, h)
luma = sum(p[0] != q[0] for p, q in zip(pixels(A), pixels(B)))
A, B = load(a, 'RGB').crop((x, y, x + w, y + h)), load(b, 'RGB')
rgb = inner = 0
for i, (p, q) in enumerate(zip(pixels(A), pixels(B))):
    if p != q:
        rgb += 1
        if 0 < i % w < w - 1 and 0 < i // w < h - 1:
            inner += 1
print(luma, rgb, inner)
"#;
    let mut args = vec![a.to_string_lossy().into_owned(), b.to_string_lossy().into_owned()];
    args.extend([c.x, c.y, c.w, c.h].map(|v| v.to_string()));
    let out = python(script, &args);
    let _ = std::fs::remove_file(&a);
    let _ = std::fs::remove_file(&b);
    let v: Vec<usize> = out.split_whitespace().map(|s| s.parse().unwrap()).collect();
    (v[0], v[1], v[2])
}

/// Prove, verify, write and check the cropped file, compare with Pillow; returns the statement.
fn honest(file: &[u8], exclusions: &[(usize, usize)], crop: CropRect) -> CropStatement {
    let (stmt, public, proof) = prove_crop(file, exclusions, crop).expect("prove");
    assert_eq!(public.digest, reference_digest(file, exclusions), "digest differs from SHA-256 over the covered bytes");
    stmt.verify(&public, &proof).expect("honest proof rejected");
    let params = stmt.header.check().unwrap();
    let cropped = write_cropped_jpeg(&params, &crop, &public.blocks).expect("write cropped file");
    check_cropped_file(&cropped, &params, &crop, &public.blocks).expect("cropped file check");
    let (luma, rgb, inner) = pillow_compare(file, &cropped, &crop);
    eprintln!("crop {crop:?}: Pillow differences luma {luma}, RGB {rgb} (all on the one-pixel border: {})", inner == 0);
    assert_eq!(luma, 0, "luma of the cropped file differs from the original region");
    assert_eq!(inner, 0, "RGB of the cropped file differs inside the crop");
    flock_core::scratch::clear();
    stmt
}

/// Build a deterministic baseline JPEG with `jpeg-ref` (Annex K Huffman tables, an
/// `exif`-byte APP1 segment, `trailing` bytes after EOI, and at least one `0xFF00` stuffed
/// byte in the entropy-coded segment).
fn ref_jpeg_with_stuffing(w: u16, h: u16, sampling: Sampling, exif: usize, trailing: usize) -> Vec<u8> {
    use jpeg_ref::RgbImage;
    use jpeg_ref::encode::encode_rgb_blocks;
    use jpeg_ref::entropy::{EncodeTables, encode_tokens, restuff_ecs};
    use jpeg_ref::parse::{
        ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
        ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
        ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS, parse_jpeg,
    };

    let y_hv = match sampling {
        Sampling::Yuv420 => 0x22u8,
        Sampling::Yuv422 => 0x21u8,
        other => panic!("unsupported sampling for test fixture: {other:?}"),
    };

    let mut hdr = vec![0xFF, 0xD8];
    if exif > 0 {
        assert!(exif >= 6);
        hdr.extend([0xFF, 0xE1]);
        hdr.extend(((2 + exif) as u16).to_be_bytes());
        hdr.extend_from_slice(b"Exif\x00\x00");
        hdr.extend((0..exif - 6).map(|i| (i % 251) as u8));
    }
    for (id, val) in [(0u8, 8u8), (1u8, 10u8)] {
        hdr.extend([0xFF, 0xDB, 0x00, 67, id]);
        hdr.extend([val; 64]);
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
    let parsed = parse_jpeg(&skel).expect("parse JPEG header skeleton");
    let tables = EncodeTables::from_parsed(&parsed);
    let y_dqt = [8u16; 64];
    let c_dqt = [10u16; 64];

    for seed in 0..32u64 {
        let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ seed.wrapping_add(1);
        let mut data = Vec::with_capacity(w as usize * h as usize * 3);
        for y in 0..h as usize {
            for x in 0..w as usize {
                if (x / 24 + y / 24) % 3 == 0 {
                    data.extend_from_slice(&[90, 140, 200]);
                    continue;
                }
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let noise = if state & 3 == 0 { ((state >> 8) % 121) as i32 - 60 } else { 0 };
                let stripe = if x % 13 == 0 { 70 } else { 0 };
                let base = [
                    ((x * 7 + y * 3) % 256) as i32,
                    ((x * x + y) % 256) as i32,
                    ((y * 5 + x) % 256) as i32,
                ];
                for c in base {
                    data.push((c + noise + stripe).clamp(0, 255) as u8);
                }
            }
        }
        let img = RgbImage { width: w as u32, height: h as u32, data };
        let blocks = encode_rgb_blocks(&img, sampling, &y_dqt, &c_dqt);
        let enc = encode_tokens(&blocks, &tables).expect("encode tokens");
        let ecs = restuff_ecs(&enc.bytes, &[]);
        if ecs.windows(2).any(|win| win == [0xFF, 0x00]) {
            let mut file = hdr;
            file.extend(ecs);
            file.extend([0xFF, 0xD9]);
            file.extend((0..trailing).map(|i| ((i * 37 + 11) % 256) as u8));
            return file;
        }
    }
    panic!("failed to produce a {sampling:?} JPEG with stuffed ECS bytes across 32 seeds");
}

#[test]
fn honest_420_app_stuffing_trailing_exclusion() {
    let _slot = crate::common::test_slot();
    let file = ref_jpeg_with_stuffing(64, 48, Sampling::Yuv420, 600, 37);
    let header = PublicHeader::from_file(&file, &[]).unwrap();
    assert!(header.segments.iter().any(|s| s.marker == 0xE1), "no APP1 segment");
    assert!(stuffed_zeros(&file, &header) > 0, "no stuffed bytes in the ECS");
    assert_eq!(file.len() - header.eoi - 2, 37);
    // An exclusion inside the APP1 payload, ending on its segment boundary.
    let app1 = header.segments.iter().find(|s| s.marker == 0xE1).unwrap();
    let excl = [(app1.offset + 10, app1.end() - (app1.offset + 10))];
    let stmt = honest(&file, &excl, CropRect { x: 16, y: 16, w: 32, h: 32 });
    // The trailing bytes and the APP1 payload are private: not among the public bytes.
    let public: std::collections::HashSet<usize> = stmt.header.public_bytes().iter().map(|p| p.0).collect();
    assert!(!public.contains(&(header.eoi + 2)) && !public.contains(&(app1.offset + 4)));
    // A crop at the origin and the whole image.
    honest(&file, &excl, CropRect { x: 0, y: 0, w: 16, h: 16 });
    honest(&file, &[], CropRect { x: 0, y: 0, w: 64, h: 48 });
}

#[test]
fn honest_422_partial_edge_and_whole_segment_exclusion() {
    let _slot = crate::common::test_slot();
    // 72x40 4:2:2: MCUs are 16x8, the last MCU column is partial.
    let mut file = ref_jpeg_with_stuffing(72, 40, Sampling::Yuv422, 300, 0);
    let header = PublicHeader::from_file(&file, &[]).unwrap();
    assert!(stuffed_zeros(&file, &header) > 0, "no stuffed bytes in the ECS");
    // Exclude a whole APP11 manifest segment, marker and length included.
    let app11 = header.segments.iter().find(|s| s.marker == 0xE1).unwrap();
    file[app11.offset + 1] = 0xEB;
    let excl = [(app11.offset, app11.end() - app11.offset)];
    honest(&file, &excl, CropRect { x: 48, y: 8, w: 24, h: 32 });
    honest(&file, &excl, CropRect { x: 16, y: 0, w: 32, h: 16 });
}

#[test]
fn header_and_crop_checks() {
    let _slot = crate::common::test_slot();
    let file = ref_jpeg_with_stuffing(64, 48, Sampling::Yuv420, 600, 37);
    let header = PublicHeader::from_file(&file, &[]).unwrap();
    let params = header.check().unwrap();
    // Misaligned crops.
    for c in [(8, 0, 16, 16), (0, 0, 24, 16), (0, 0, 16, 40), (48, 32, 32, 16)] {
        assert!(CropRect { x: c.0, y: c.1, w: c.2, h: c.3 }.mcus(&params).is_err(), "crop {c:?} accepted");
    }
    // Exclusions over decoding data.
    let sof = header.segments.iter().find(|s| s.marker == 0xC0).unwrap().offset;
    for excl in [vec![(sof, 4)], vec![(header.ecs().start + 3, 5)], vec![(header.eoi, 2)], vec![(0, 2)]] {
        assert!(PublicHeader { exclusions: excl.clone(), ..header.clone() }.check().is_err(), "{excl:?} accepted");
    }
    // A DRI segment or a second SOF in the layout.
    let mut h = header.clone();
    h.segments.insert(1, Segment { marker: 0xDD, offset: 0, length: 4, payload: None, colour: None });
    assert!(h.check().is_err());
}

/// The proof of an evaluated (possibly tampered) witness, or `None` if the prover rejects.
fn prove_witness(c: &JpegCircuit, wit: &Witness, public: &CropPublic) -> Option<JpegProof> {
    let w = catch_unwind(AssertUnwindSafe(|| c.run(wit))).ok()?;
    let seg = c.public_segment(&public.digest, &public.blocks).ok()?;
    Some(c.prove_witness(&w, &seg))
}

fn verify_circuit(c: &JpegCircuit, public: &CropPublic, proof: &JpegProof) -> Result<(), String> {
    let seg = c.public_segment(&public.digest, &public.blocks)?;
    c.verify_segment(&seg, proof).map_err(|e| format!("proof rejected: {e:?}"))
}

fn verdict(c: &JpegCircuit, public: &CropPublic, proof: Option<JpegProof>) -> &'static str {
    match proof {
        None => "prover",
        Some(p) => match verify_circuit(c, public, &p) {
            Err(_) => "verifier",
            Ok(()) => panic!("a false statement was accepted"),
        },
    }
}

/// Flip the sign of the first nonzero AC coefficient of MCU `m`, with the window of its token
/// adapted so that every circuit holds. Returns the block index in the file and the slot.
fn flip_ac_sign(c: &JpegCircuit, wit: &mut Witness, m: usize) -> (usize, usize) {
    use circuits_entropy::token::{AC_MAG_BITS, WIN_BITS, WIN_WORDS, coef_bit};
    let nb = c.layout.components.len();
    let (b, k) = (0..nb)
        .flat_map(|b| (1..64).map(move |k| (b, k)))
        .find(|&(b, k)| wit.blocks[m * nb + b][k] != 0)
        .expect("a nonzero AC coefficient");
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
fn negatives() {
    let _slot = crate::common::test_slot();
    let file = ref_jpeg_with_stuffing(64, 48, Sampling::Yuv420, 600, 37);
    let crop = CropRect { x: 16, y: 16, w: 32, h: 16 };
    let (stmt, public, proof) = prove_crop(&file, &[], crop).expect("prove");
    let (params, c) = stmt.setup().unwrap();
    verify_circuit(&c, &public, &proof).expect("honest proof");
    let honest_wit = Witness::new(&file, &c.layout).unwrap();
    let mut report: Vec<(String, &'static str)> = Vec::new();

    // A changed file byte (ECS, APP1 payload, trailing): the changed file either has no witness
    // or proves a different digest; its proof does not verify against the original digest.
    let app1 = stmt.header.segments.iter().find(|s| s.marker == 0xE1).unwrap();
    for (name, pos) in [
        ("ECS byte", stmt.header.ecs().start + 40),
        ("APP1 payload byte", app1.offset + 30),
        ("trailing byte", stmt.header.eoi + 5),
    ] {
        let mut f = file.clone();
        f[pos] ^= 0x10;
        let r = match catch_unwind(AssertUnwindSafe(|| prove_crop(&f, &[], crop))) {
            Ok(Ok((_, p2, proof2))) => {
                assert_ne!(p2.digest, public.digest, "{name}: digest unchanged");
                let forged = CropPublic { digest: public.digest, blocks: p2.blocks.clone() };
                if verify_circuit(&c, &forged, &proof2).is_ok() {
                    panic!("{name}: accepted against the original digest");
                }
                "digest"
            }
            _ => "prover",
        };
        report.push((name.into(), r));
    }

    // One ECS message bit changed in a SHA-256 row only: the stuffing row reads the same wire.
    {
        let w = c.run(&honest_wit);
        let mut rows = c.slot_rows(&w);
        let blk = c.layout.stuff_first + 1;
        let (s, r) = c.locate(Kind::Sha, blk);
        let SlotRows::Sha(v) = &mut rows[s] else { unreachable!() };
        v[r].1[3] ^= 1 << 9;
        let seg = c.public_segment(&public.digest, &public.blocks).unwrap();
        report.push(("ECS bit changed in the hash row only".into(), verdict(&c, &public, Some(c.prove_rows(&rows, &seg)))));
    }

    // Wrong public header fields: swapped dimensions (same MCU count), other sampling.
    {
        let mut h = stmt.header.clone();
        let sof = h.segments.iter_mut().find(|s| s.marker == 0xC0).unwrap();
        let p = sof.payload.as_mut().unwrap();
        p.swap(1, 3);
        p.swap(2, 4);
        let swapped = CropStatement { header: h, crop };
        let (sp, sc) = swapped.setup().expect("the swapped header is well formed");
        assert_eq!((sp.width, sp.height), (48, 64));
        assert_eq!(sc.layout.mcu_count(), c.layout.mcu_count());
        report.push(("swapped width and height".into(), if swapped.verify(&public, &proof).is_err() { "verifier" } else { panic!("accepted") }));

        let mut h = stmt.header.clone();
        let sof = h.segments.iter_mut().find(|s| s.marker == 0xC0).unwrap();
        sof.payload.as_mut().unwrap()[7] = 0x21; // Y sampling 2x1: 4:2:2
        let other = CropStatement { header: h, crop };
        let r = match catch_unwind(AssertUnwindSafe(|| other.verify(&public, &proof))) {
            Ok(Err(_)) => "verifier",
            Ok(Ok(())) => panic!("other sampling accepted"),
            Err(_) => panic!("the verifier panicked on another sampling"),
        };
        report.push(("4:2:2 sampling claimed for a 4:2:0 file".into(), r));
    }

    // A coefficient changed inside the crop (published as changed) and outside it, with the
    // token's window adapted so that every circuit holds.
    let rect = c.layout.crop;
    let nb = c.layout.components.len();
    let has_ac = |m: usize| (0..nb).any(|b| honest_wit.blocks[m * nb + b][1..].iter().any(|&v| v != 0));
    let mcus = 0..c.layout.mcu_count();
    let inside = mcus.clone().find(|&m| rect.index(m, c.layout.mcu_cols).is_some() && has_ac(m)).unwrap();
    let outside = mcus.clone().find(|&m| rect.index(m, c.layout.mcu_cols).is_none() && has_ac(m)).unwrap();
    for (name, m) in [("coefficient changed inside the crop", inside), ("coefficient changed outside the crop", outside)] {
        let mut wit = honest_wit.clone();
        flip_ac_sign(&c, &mut wit, m);
        let p = CropPublic { digest: public.digest, blocks: wit.crop_blocks(&c.layout) };
        assert_eq!(p.blocks != public.blocks, m == inside);
        report.push((name.into(), verdict(&c, &p, prove_witness(&c, &wit, &p))));
    }
    // The same without adapting the window.
    {
        let mut wit = honest_wit.clone();
        flip_ac_sign(&c, &mut wit, inside);
        wit.win = honest_wit.win.clone();
        let p = CropPublic { digest: public.digest, blocks: wit.crop_blocks(&c.layout) };
        report.push(("coefficient changed, window unchanged".into(), verdict(&c, &p, prove_witness(&c, &wit, &p))));
    }

    // A stuffed zero kept as data: the stream carries the 00 after an FF, the rest shifted.
    {
        let parsed = jpeg_ref::parse::parse_jpeg(&file).unwrap();
        let destuffed = jpeg_ref::entropy::decode_ecs(&file, &parsed).unwrap().destuffed.bytes;
        let d = destuffed.iter().position(|&b| b == 0xFF).expect("a stuffed byte");
        let mut kept = destuffed[..=d].to_vec();
        kept.push(0x00);
        kept.extend_from_slice(&destuffed[d + 1..destuffed.len() - 1]);
        let mut wit = honest_wit.clone();
        for (i, w) in wit.cur.iter_mut().enumerate() {
            let s = (16 * i).min(kept.len());
            *w = kept[s..(s + 16).min(kept.len())].iter().enumerate().fold(0, |acc, (b, &x)| acc | (x.reverse_bits() as u128) << (8 * b));
        }
        report.push(("stuffed zero kept in the stream".into(), verdict(&c, &public, prove_witness(&c, &wit, &public))));
    }

    // A stream byte that no file byte sends: valid flag cleared on a byte that is sent.
    {
        let mut wit = honest_wit.clone();
        wit.valid[2] &= !(1 << 5);
        report.push(("valid flag cleared on a sent byte".into(), verdict(&c, &public, prove_witness(&c, &wit, &public))));
        // And set on a position at or past N, which no file byte sends.
        let mut wit = honest_wit.clone();
        let n = c.layout.n_destuffed;
        let last = wit.valid.len() - 1;
        wit.valid[last] |= 1 << (n - 16 * last);
        report.push(("valid flag set on byte index N".into(), verdict(&c, &public, prove_witness(&c, &wit, &public))));
    }

    // Wrong public crop coefficients against the honest proof: an AC value, a DC value.
    for (name, at) in [("wrong public AC coefficient", 7), ("wrong public DC value", 0)] {
        let mut p = public.clone();
        p.blocks[3][at] += 1;
        report.push((name.into(), if verify_circuit(&c, &p, &proof).is_err() { "verifier" } else { panic!("{name} accepted") }));
    }

    // A wrong digest.
    {
        let mut p = public.clone();
        p.digest[0] ^= 1;
        report.push(("wrong digest".into(), if verify_circuit(&c, &p, &proof).is_err() { "verifier" } else { panic!("accepted") }));
    }

    // A cropped file that differs from the public blocks.
    {
        let mut blocks = public.blocks.clone();
        blocks[0][5] += 1;
        let f = write_cropped_jpeg(&params, &crop, &blocks).unwrap();
        assert!(check_cropped_file(&f, &params, &crop, &public.blocks).is_err());
        report.push(("published file with another coefficient".into(), "file check"));
    }

    for (name, by) in &report {
        eprintln!("  {name:<45} rejected by {by}");
    }
    flock_core::scratch::clear();
}

/// `ref_jpeg_with_stuffing` output with an `APP0` and an `APP14` segment inserted after SOI.
fn with_app0_app14(base: &[u8], app0: &[u8], app14: &[u8]) -> Vec<u8> {
    let mut f = vec![0xFF, 0xD8];
    for (marker, payload) in [(0xE0u8, app0), (0xEEu8, app14)] {
        f.extend([0xFF, marker]);
        f.extend(((payload.len() + 2) as u16).to_be_bytes());
        f.extend_from_slice(payload);
    }
    f.extend_from_slice(&base[2..]);
    f
}

/// A `JFIF` `APP0` payload: version 1.02, `units`, square `density`, a 2x1 thumbnail.
fn jfif_payload(ident: &[u8; 5], units: u8, density: u16, thumb: u8) -> Vec<u8> {
    let mut p = ident.to_vec();
    p.extend([1, 2, units]);
    p.extend(density.to_be_bytes());
    p.extend(density.to_be_bytes());
    p.extend([2, 1]);
    p.extend((0..6u8).map(|i| thumb.wrapping_add(i.wrapping_mul(37))));
    p
}

/// An `Adobe` `APP14` payload: version 100, `flags0`, `flags1 = 0`, colour `transform`.
fn adobe_payload(flags0: u8, transform: u8) -> Vec<u8> {
    vec![b'A', b'd', b'o', b'b', b'e', 0, 100, flags0, 0, 0, 0, transform]
}

/// Two files that differ only in the JFIF units, densities and thumbnail and the Adobe flags.
fn colour_pair(base: &[u8]) -> (Vec<u8>, Vec<u8>) {
    (
        with_app0_app14(base, &jfif_payload(b"JFIF\0", 1, 72, 0x10), &adobe_payload(0x40, 1)),
        with_app0_app14(base, &jfif_payload(b"JFIF\0", 2, 300, 0xA5), &adobe_payload(0x00, 1)),
    )
}

/// The public header publishes only the colour-space fields of `JFIF` `APP0` and `Adobe` `APP14`:
/// two files that differ only in the JFIF units, densities and thumbnail and the Adobe flags have
/// identical public headers and different digests.
#[test]
fn colour_fields_public_rest_private() {
    let base = ref_jpeg_with_stuffing(64, 48, Sampling::Yuv420, 0, 0);
    let (fa, fb) = colour_pair(&base);
    assert_eq!(fa.len(), fb.len());
    let ha = PublicHeader::from_file(&fa, &[]).unwrap();
    let hb = PublicHeader::from_file(&fb, &[]).unwrap();
    assert_eq!(ha, hb, "public headers differ in hidden JFIF/Adobe bytes");
    assert_eq!(serde_json::to_string(&ha).unwrap(), serde_json::to_string(&hb).unwrap());
    assert_ne!(reference_digest(&fa, &[]), reference_digest(&fb, &[]));
    let (app0, app14) = (&ha.segments[0], &ha.segments[1]);
    assert_eq!((app0.marker, &app0.payload, &app0.colour), (0xE0, &None, &Some(ColourTag::Jfif)));
    assert_eq!((app14.marker, &app14.payload, &app14.colour), (0xEE, &None, &Some(ColourTag::Adobe { transform: 1 })));
    let public: std::collections::HashSet<usize> = ha.public_bytes().iter().map(|p| p.0).collect();
    let (p0, p14) = (app0.offset + 4, app14.offset + 4);
    assert!((app0.offset..p0 + 5).all(|o| public.contains(&o)), "APP0 header and JFIF identifier are public");
    assert!((p0 + 5..app0.end()).all(|o| !public.contains(&o)), "JFIF version, units, densities, thumbnail are private");
    assert!((app14.offset..p14 + 5).all(|o| public.contains(&o)) && public.contains(&(p14 + 11)));
    assert!((p14 + 5..p14 + 11).all(|o| !public.contains(&o)), "Adobe version and flags are private");
    ha.check().expect("the shared header passes the clear header check");
}

/// Both files of [`colour_pair`] prove under their shared header. A public colour-space field
/// that disagrees with the hashed bytes is rejected: the honest proof does not verify under the
/// forged statement, and a proof of the forged statement from the real file is rejected by the
/// prover or the verifier (the public bytes enter the in-circuit SHA-256).
#[test]
fn colour_fields_bound_by_hash() {
    let _slot = crate::common::test_slot();
    let base = ref_jpeg_with_stuffing(64, 48, Sampling::Yuv420, 0, 0);
    let crop = CropRect { x: 16, y: 16, w: 16, h: 16 };
    let (fa, fb) = colour_pair(&base);
    let ha = PublicHeader::from_file(&fa, &[]).unwrap();
    for f in [&fa, &fb] {
        let (stmt, public, proof) = prove_crop(f, &[], crop).expect("prove");
        assert_eq!(stmt.header, ha);
        assert_eq!(public.digest, reference_digest(f, &[]));
        stmt.verify(&public, &proof).expect("honest proof rejected");
        flock_core::scratch::clear();
    }

    // Forged colour fields over the real hashed bytes: an Adobe transform 1 claimed over a
    // hashed 0 (JFIF keeps the file YCbCr, so the honest file proves), and a JFIF identifier
    // claimed over a hashed `JFXX` (Adobe transform 1 keeps that file YCbCr).
    let fc = with_app0_app14(&base, &jfif_payload(b"JFIF\0", 1, 72, 0x10), &adobe_payload(0x40, 0));
    let fd = with_app0_app14(&base, &jfif_payload(b"JFXX\0", 1, 72, 0x10), &adobe_payload(0x40, 1));
    let forge_c = |h: &mut PublicHeader| h.segments[1].colour = Some(ColourTag::Adobe { transform: 1 });
    let forge_d = |h: &mut PublicHeader| h.segments[0].colour = Some(ColourTag::Jfif);
    let mut report = Vec::new();
    for (name, f, forge) in [
        ("Adobe transform 1 over hashed 0", &fc, &forge_c as &dyn Fn(&mut PublicHeader)),
        ("JFIF identifier over hashed JFXX", &fd, &forge_d),
    ] {
        let (stmt, public, proof) = prove_crop(f, &[], crop).expect("prove");
        stmt.verify(&public, &proof).expect("honest proof rejected");
        let mut forged = stmt.header.clone();
        forge(&mut forged);
        assert_ne!(forged, stmt.header);
        forged.check().expect("the forged header passes the clear header check");
        let forged_stmt = CropStatement { header: forged, crop };
        assert!(forged_stmt.verify(&public, &proof).is_err(), "{name}: honest proof accepted under forged header");
        let (_, c) = forged_stmt.setup().unwrap();
        let wit = Witness::new(f, &c.layout).unwrap();
        let by = verdict(&c, &public, prove_witness(&c, &wit, &public));
        report.push((name, by));
        flock_core::scratch::clear();
    }
    for (name, by) in &report {
        eprintln!("  {name:<45} rejected by {by}");
    }
}
