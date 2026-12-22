//! Completeness: the generated witness satisfies every circuit, every copy constraint and
//! boundary value, and both multiset equalities, for synthetic and real camera files.

mod common;

use circuits_entropy::harness::{Circuits, CompactedCircuits, CompactedWitness, verify, verify_compacted};
use circuits_entropy::tables::ScanTables;
use circuits_entropy::witness::from_jpeg;

/// Features a test set must exercise.
#[derive(Default, Debug)]
struct Coverage {
    zrl: usize,
    full_blocks: usize,
    empty_ac_blocks: usize,
    stuffed: usize,
    padded_files: usize,
    max_ac_size: u32,
    max_dc_size: u32,
}

fn bits(x: u16) -> u32 {
    16 - x.leading_zeros()
}

fn check(c: &Circuits, cc: &CompactedCircuits, bytes: &[u8], label: &str, pad: usize, cov: &mut Coverage) {
    let mut w = from_jpeg(bytes).unwrap_or_else(|e| panic!("{label}: witness: {e}"));
    for m in &w.mcus {
        for b in &m.blocks {
            let last = (1..64).rev().find(|&k| b.mag[k] != 0).unwrap_or(0);
            let mut run = 0;
            for k in 1..=last {
                if b.mag[k] == 0 {
                    run += 1;
                    if run == 16 {
                        cov.zrl += 1;
                        run = 0;
                    }
                } else {
                    run = 0;
                    cov.max_ac_size = cov.max_ac_size.max(bits(b.mag[k]));
                }
            }
            cov.full_blocks += (b.mag[63] != 0) as usize;
            cov.empty_ac_blocks += (last == 0) as usize;
            cov.max_dc_size = cov.max_dc_size.max(bits(b.mag[0]));
        }
    }
    cov.stuffed += w.destuffed.iter().filter(|&&x| x == 0xFF).count();
    cov.padded_files += !w.o_final.is_multiple_of(8) as usize;
    w.pad_mcus(pad);
    let o = verify(c, &w);
    let pad_token = !w.o_final.is_multiple_of(8) as usize;
    println!(
        "{label}: {} MCUs (+{pad} inactive), N = {}, tokens {} (+{pad_token} padding), stream words {}, \
         stuffing instances {}, byte tuples {}",
        w.public.mcu_count,
        w.public.n_bytes,
        w.ref_tokens,
        w.stream.len(),
        w.stuffing.len(),
        o.byte_sends
    );
    assert!(o.row_failures.is_empty(), "{label}: {:?}", &o.row_failures[..o.row_failures.len().min(5)]);
    assert!(o.copy_failures.is_empty(), "{label}: {:?}", o.copy_failures);
    assert!(o.boundary_failures.is_empty(), "{label}: {:?}", o.boundary_failures);
    assert_eq!(o.token_sends, w.ref_tokens + pad_token, "{label}: token count");
    assert!(o.token_multiset_equal, "{label}: token multiset ({} sent, {} received)", o.token_sends, o.token_recvs);
    assert_eq!(o.byte_sends, w.public.n_bytes);
    assert!(o.byte_multiset_equal, "{label}: byte multiset");
    assert!(o.accepted());

    let cw = CompactedWitness::from_file_witness(&w, &w.tables);
    let oc = verify_compacted(cc, &cw);
    assert!(oc.row_failures.is_empty(), "{label} (compacted): {:?}", &oc.row_failures[..oc.row_failures.len().min(5)]);
    assert!(oc.copy_failures.is_empty(), "{label} (compacted): {:?}", oc.copy_failures);
    assert!(oc.boundary_failures.is_empty(), "{label} (compacted): {:?}", oc.boundary_failures);
    assert_eq!(oc.scan_sends, w.ref_tokens, "{label} (compacted): scan count");
    assert!(oc.scan_multiset_equal, "{label} (compacted): scan multiset");
    assert_eq!(oc.token_sends, w.ref_tokens + pad_token, "{label} (compacted): token count");
    assert!(oc.token_multiset_equal, "{label} (compacted): token multiset");
    assert!(oc.byte_multiset_equal, "{label} (compacted): byte multiset");
    assert!(oc.accepted());
}

#[test]
fn synthetic_pillow_files() {
    let c420 = Circuits::new(&[0, 0, 0, 0, 1, 2], ScanTables::annex_k());
    let cc420 = CompactedCircuits::new(&[0, 0, 0, 0, 1, 2], ScanTables::annex_k());
    let c422 = Circuits::new(&[0, 0, 1, 2], ScanTables::annex_k());
    let cc422 = CompactedCircuits::new(&[0, 0, 1, 2], ScanTables::annex_k());
    let sizes = [(64, 48), (37, 53), (17, 9), (1, 1), (130, 33)];
    let mut cov = Coverage::default();
    for (ss, c, cc) in [(2u32, &c420, &cc420), (1u32, &c422, &cc422)] {
        for q in [30u32, 50, 75, 90, 100] {
            for (i, &(w, h)) in sizes.iter().enumerate() {
                let bytes = common::pillow_jpeg(w, h, q, ss, i as u32 + q);
                check(c, cc, &bytes, &format!("{w}x{h} q{q} ss{ss}"), 3, &mut cov);
            }
        }
        for q in [95u32, 100] {
            let bytes = common::pillow_contrast_jpeg(72, 40, q, ss);
            check(c, cc, &bytes, &format!("contrast 72x40 q{q} ss{ss}"), 1, &mut cov);
        }
    }
    println!("coverage: {cov:?}");
    assert!(cov.zrl > 0 && cov.full_blocks > 0 && cov.empty_ac_blocks > 0);
    assert!(cov.stuffed > 0 && cov.padded_files > 0);
    assert!(cov.max_ac_size == 10 && cov.max_dc_size == 11, "{cov:?}");
}

#[test]
fn real_camera_files() {
    for (name, comps) in [
        ("pixel10-1.jpg", vec![0, 0, 0, 0, 1, 2]),
        ("nikon-20221019-building.jpeg", vec![0, 0, 1, 2]),
    ] {
        let Some(bytes) = common::corpus_file(name) else {
            println!("{name}: absent, skipped");
            continue;
        };
        let c = Circuits::new(&comps, ScanTables::annex_k());
        let cc = CompactedCircuits::new(&comps, ScanTables::annex_k());
        let t = std::time::Instant::now();
        let mut cov = Coverage::default();
        check(&c, &cc, &bytes, name, 0, &mut cov);
        println!("{name}: coverage {cov:?}");
        println!("{name}: verified in {:.1} s", t.elapsed().as_secs_f64());
    }
}

#[test]
fn custom_dht_profiles_with_and_without_dri() {
    use jpeg_ref::entropy::{EncodeTables, encode_tokens, restuff_ecs};
    use jpeg_ref::parse::{
        ANNEX_K_AC_LUMINANCE_BITS, ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_LUMINANCE_BITS,
        ANNEX_K_DC_LUMINANCE_VALS, parse_jpeg,
    };

    let push_dht = |hdr: &mut Vec<u8>, tc_th: u8, bits: &[u8; 16], vals: &[u8]| {
        let len = (2 + 1 + 16 + vals.len()) as u16;
        hdr.extend([0xFF, 0xC4]);
        hdr.extend(len.to_be_bytes());
        hdr.push(tc_th);
        hdr.extend_from_slice(bits);
        hdr.extend_from_slice(vals);
    };

    // Profile 1: 4:4:4 with Capture-One-style 1-bit single-symbol chroma tables (`DC = [0]`,
    // `AC = [0x00]`, exercising `min_p_free = 1`, `tok_in_bits = 58`, `tok_batch_words = 15`)
    // and sparse Y tables omitting DC 11, both with `DRI = 0` and `DRI = 3`.
    let mut y_dc_bits = [0u8; 16];
    y_dc_bits[1] = 1;
    y_dc_bits[2] = 4;
    y_dc_bits[3] = 3;
    y_dc_bits[4] = 1;
    y_dc_bits[5] = 1;
    y_dc_bits[6] = 1;
    let y_dc_vals = [2u8, 0, 1, 3, 4, 5, 6, 7, 8, 9, 10];
    let mut bits1 = [0u8; 16];
    bits1[0] = 1;

    for dri in [None, Some(3u16)] {
        let mut hdr = vec![0xFF, 0xD8];
        if let Some(ri) = dri {
            hdr.extend([0xFF, 0xDD, 0x00, 0x04]);
            hdr.extend(ri.to_be_bytes());
        }
        for (id, val) in [(0u8, 8u8), (1u8, 12u8)] {
            hdr.extend([0xFF, 0xDB, 0x00, 67, id]);
            hdr.extend([val; 64]);
        }
        // 32x16 4:4:4 = 8 MCUs (24 blocks)
        hdr.extend([0xFF, 0xC0, 0x00, 17, 8, 0, 16, 0, 32, 3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
        push_dht(&mut hdr, 0x00, &y_dc_bits, &y_dc_vals);
        push_dht(&mut hdr, 0x10, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS);
        push_dht(&mut hdr, 0x01, &bits1, &[0]);
        push_dht(&mut hdr, 0x11, &bits1, &[0x00]);
        hdr.extend([0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]);

        let mut skel = hdr.clone();
        skel.extend([0xFF, 0xD9]);
        let parsed = parse_jpeg(&skel).unwrap();
        let mut blocks = vec![[0i16; 64]; 8 * 3];
        for m in 0..8 {
            let y_blk = &mut blocks[m * 3];
            y_blk[0] = (m as i16 * 17) - 40;
            y_blk[1] = if m % 2 == 0 { 5 } else { -3 };
            y_blk[18] = (m as i16) - 2;
        }
        let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
        hdr.extend(restuff_ecs(&enc.bytes, &enc.restart_byte_offsets));
        hdr.extend([0xFF, 0xD9]);

        let mut w = from_jpeg(&hdr).expect("from_jpeg 1-bit custom DHT");
        w.pad_mcus(2);
        let comps = vec![0, 1, 2];
        let c = Circuits::new(&comps, w.tables.clone());
        let cc = CompactedCircuits::new(&comps, w.tables.clone());
        assert_eq!(cc.tok.schema.tok_batch_words(), 15);
        assert!(verify(&c, &w).accepted());
        let cw = CompactedWitness::from_file_witness(&w, &w.tables);
        assert!(verify_compacted(&cc, &cw).accepted());
    }

    // Profile 2: 3 distinct component tables (`Y: 0, Cb: 1, Cr: 2`) on 4:2:0, including a
    // length-16 DC codeword on Cr (`cl = 16, s = 11 -> 27-bit token`) and a 1..=12 staircase
    // DC table on Cb.
    let mut cb_dc_bits = [0u8; 16];
    for l in 0..12 {
        cb_dc_bits[l] = 1;
    }
    let dc_vals_0_11: [u8; 12] = std::array::from_fn(|i| i as u8);

    let mut cr_dc_bits = [0u8; 16];
    for l in 0..11 {
        cr_dc_bits[l] = 1;
    }
    cr_dc_bits[15] = 1; // length 16 for category 11 -> 27-bit DC token

    let mut hdr = vec![0xFF, 0xD8, 0xFF, 0xDD, 0x00, 0x04, 0x00, 0x02]; // DRI = 2
    for (id, val) in [(0u8, 1u8), (1u8, 1u8)] {
        hdr.extend([0xFF, 0xDB, 0x00, 67, id]);
        hdr.extend([val; 64]);
    }
    // 32x32 4:2:0 = 4 MCUs (24 blocks), DRI = 2 -> 1 interior + optional trailing RST1
    hdr.extend([0xFF, 0xC0, 0x00, 17, 8, 0, 32, 0, 32, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
    push_dht(&mut hdr, 0x00, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS);
    push_dht(&mut hdr, 0x01, &cb_dc_bits, &dc_vals_0_11);
    push_dht(&mut hdr, 0x02, &cr_dc_bits, &dc_vals_0_11);
    push_dht(&mut hdr, 0x10, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS);
    push_dht(&mut hdr, 0x11, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS);
    push_dht(&mut hdr, 0x12, &bits1, &[0x00]); // Cr AC only defines 1-bit EOB!
    hdr.extend([0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x22, 0x00, 0x3F, 0x00]);

    let mut skel = hdr.clone();
    skel.extend([0xFF, 0xD9]);
    let parsed = parse_jpeg(&skel).unwrap();
    let mut blocks = vec![[0i16; 64]; 4 * 6];
    blocks[5][0] = 1500; // Cr MCU 0: DC diff = +1500 (category 11 -> 16-bit code + 11-bit amp = 27 bits!)
    blocks[11][0] = -525; // Cr MCU 1: DC diff = -2025 (category 11 -> 27 bits!)
    blocks[4][0] = -1400; // Cb MCU 0: category 11 -> all-1s leaf `11111111111`!
    let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
    let mut rst_offs = enc.restart_byte_offsets.clone();
    rst_offs.push(enc.bytes.len()); // trailing RST
    hdr.extend(restuff_ecs(&enc.bytes, &rst_offs));
    hdr.extend([0xFF, 0xD9]);

    let w = from_jpeg(&hdr).expect("from_jpeg 3-table 27-bit DC");
    let comps = vec![0, 0, 0, 0, 1, 2];
    let c = Circuits::new(&comps, w.tables.clone());
    let cc = CompactedCircuits::new(&comps, w.tables.clone());
    assert!(verify(&c, &w).accepted());
    let cw = CompactedWitness::from_file_witness(&w, &w.tables);
    assert!(verify_compacted(&cc, &cw).accepted());
}
