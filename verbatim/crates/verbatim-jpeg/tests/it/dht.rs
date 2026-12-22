//! End-to-end completeness and soundness tests for baseline JPEGs with custom (non-Annex-K)
//! `DHT` (`0xFFC4`) Huffman tables:
//! - Positive profiles across `4:2:0`, `4:2:2`, and `4:4:4`, with and without `DRI` (`0xFFDD`),
//!   in both clear and zero-knowledge modes, including:
//!   1. `1`-bit single-symbol tables (`DC = [0]`, `AC = [0x00]`, exercising `min_p_free = 1`,
//!      `tok_in_bits = 58`, `tok_batch_words = 15`, and an extreme all-1-bit `6` bits/MCU scan);
//!   2. Sparse `DHT` tables (omitting DC `11` and unused AC symbols, packed in a single bundled
//!      `DHT` segment) across `crop`, `grayscale`, `redact`, and `--resize 2`, verifying canonical
//!      Annex-K output re-encoding while Annex-K sources stay byte-for-byte unchanged;
//!   3. Three distinct component tables (`Y != Cb != Cr`) with length-16 DC/AC codewords
//!      (`27`-bit DC token and `26`-bit `0xFFFE` AC token at `Kraft == 65,535`) and
//!      `c2pa.hash.boxes`.
//! - Negative soundness tests: tampered `DHT` payload in `PublicHeader`, omitted symbol (`len = 0`
//!   token erasure), swapped defined symbol, swapped component (`Cb` vs `Cr` under distinct tables),
//!   free-tail padding bit forgery at `p = 1` (`min_len = 1`) and `p = 26` (`27`-bit length-16 DC),
//!   and non-canonical custom-`DHT` published output JPEG.

use std::panic::{AssertUnwindSafe, catch_unwind};

use circuits_entropy::compact::{
    TOK_IN_ACT, TOK_IN_COMP, TOK_IN_IS_DC, TOK_IN_PAD, TOK_IN_SYM,
};
use circuits_entropy::tables::ScanTables;
use flock_core::circuit::builder::GateType;
use flock_field::F128;
use jpeg_ref::RgbImage;
use jpeg_ref::encode::encode_rgb_blocks;
use jpeg_ref::entropy::{EncodeTables, decode_ecs, encode_tokens, restuff_ecs};
use jpeg_ref::parse::{
    ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
    ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
    ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS, Sampling, parse_jpeg,
};
use verbatim_jpeg::circuit::{Kind, SlotRows};
use verbatim_jpeg::layout::{APP11, DHT, DQT, DRI, SOF0, SOS};
use verbatim_jpeg::util::{f128, u128_of};
use verbatim_jpeg::{
    CropRect, Edit, EditProof, EditStatement, ProofMode, PublicHeader, Witness, plan_circuit,
    prove_edit, prove_edit_boxes_mode, prove_edit_zk,
};
use crate::common::{reference_digest};

fn push_dht_seg(dst: &mut Vec<u8>, tc_th: u8, bits: &[u8; 16], vals: &[u8]) {
    let len = (2 + 1 + 16 + vals.len()) as u16;
    dst.extend([0xFF, DHT]);
    dst.extend(len.to_be_bytes());
    dst.push(tc_th);
    dst.extend_from_slice(bits);
    dst.extend_from_slice(vals);
}

/// Build a canonical valid Huffman `(BITS, HUFFVAL)` pair for a non-empty list of unique symbols
/// using a flat code length `k <= 9` chosen strictly above `ceil(log2(n))` so Kraft sum `<= 32,768`
/// (`< 65,536`, never assigning the reserved all-ones codeword).
fn canonical_table_for_symbols(syms: &[u8]) -> ([u8; 16], Vec<u8>) {
    let mut unique = Vec::new();
    for &s in syms {
        if !unique.contains(&s) {
            unique.push(s);
        }
    }
    assert!(!unique.is_empty() && unique.len() <= 162);
    let n = unique.len();
    let mut bits = [0u8; 16];
    if n == 1 {
        bits[0] = 1;
        return (bits, unique);
    }
    let k = (usize::BITS - (n - 1).leading_zeros()) as usize + 1; // `n <= 2^(k-1) < 2^k`, `k <= 9`
    bits[k - 1] = n as u8;
    (bits, unique)
}

fn assert_prove_and_verify_custom_dht(
    file: &[u8],
    excl: &[(usize, usize)],
    edit: Edit,
    check_zk: bool,
) {
    let (stmt, public, clear_proof) = prove_edit(file, excl, edit.clone()).expect("clear prove");
    assert_eq!(public.digest, reference_digest(file, excl));

    let (params, layout) = stmt.prepare(ProofMode::default()).expect("prepare clear");
    assert_ne!(params.tables, ScanTables::annex_k(), "expected custom non-Annex-K ScanTables");
    let planned_clear = plan_circuit(&layout, stmt.nu, ProofMode::default()).expect("plan clear");
    let (_, clear_circuit) = stmt.setup().expect("clear setup");
    let rep_clear = clear_circuit.report();
    assert_eq!(planned_clear.nu, rep_clear.nu);
    assert_eq!(planned_clear.m_bool, rep_clear.m_bool);
    assert_eq!(planned_clear.dense_m, rep_clear.dense_m);
    assert_eq!(planned_clear.constraints, rep_clear.constraints());

    let edited = clear_circuit
        .layout
        .plan
        .write_jpeg(&params, &public.blocks)
        .expect("write edited JPEG");
    let parsed_edited = parse_jpeg(&edited).expect("parse edited JPEG");
    assert_eq!(parsed_edited.restart_interval, 0, "edited output must omit DRI");
    assert!(
        parsed_edited.all_dht_annex_k_default(),
        "edited output of custom-DHT source must canonicalize DHT to Annex K"
    );

    stmt.verify(&public, &clear_proof).expect("clear verify");
    stmt.verify_published(
        ProofMode::default(),
        &public.digest,
        &edited,
        &EditProof::Clear(clear_proof),
    )
    .expect("clear verify_published");

    if check_zk {
        let base_zk = EditStatement {
            header: stmt.header.clone(),
            edit: edit.clone(),
            nu: None,
        };
        let (_, lay_zk) = base_zk.prepare(ProofMode::ZeroKnowledge).expect("prepare zk");
        let planned_zk =
            plan_circuit(&lay_zk, None, ProofMode::ZeroKnowledge).expect("plan zk");
        let (zk_stmt, zk_pub, zk_bundle) =
            prove_edit_zk(file, excl, edit).expect("zk prove");
        assert_eq!(zk_pub, public);
        assert_eq!(zk_stmt.nu, Some(planned_zk.nu));
        let (_, zk_circuit) = zk_stmt
            .setup_verifier_mode(ProofMode::ZeroKnowledge)
            .expect("zk verifier setup");
        assert_eq!(planned_zk.constraints, zk_circuit.report().constraints());
        let union = zk_circuit.union_instance();
        let pcs = zk_circuit.pcs_params(&union);
        let exact_sites = flock_core::verifier::zk::zk_challenge_site_count(
            &union,
            &zk_circuit.shape().circuit,
            &pcs,
        )
        .expect("exact zk sites");
        assert!(
            planned_zk.zk_sites_upper.unwrap() >= exact_sites,
            "zk_sites_upper ({:?}) < exact ({exact_sites})",
            planned_zk.zk_sites_upper
        );
        zk_stmt
            .verify_published(
                ProofMode::ZeroKnowledge,
                &zk_pub.digest,
                &edited,
                &EditProof::Zk(zk_bundle),
            )
            .expect("zk verify_published");
    }
    flock_core::scratch::clear();
}

#[test]
fn dht_positive_profiles_edits_zk_dri_and_code_length_edges() {
    let _slot = crate::common::test_slot();
    let mut bits1 = [0u8; 16];
    bits1[0] = 1;

    // -----------------------------------------------------------------------
    // 1. Capture-One-style `min_len = 1` single-symbol chroma tables (`DC = [0]`,
    //    `AC = [0x00]`, `tok_in_bits = 58`, `tok_batch_words = 15`), tested with
    //    `DRI = 0` and `DRI = 3`, in Clear and ZeroKnowledge modes, plus an extreme
    //    all-1-bit scan (`max_len == 1 == min_len`, 6 bits/MCU).
    // -----------------------------------------------------------------------
    let mut y_dc_bits = [0u8; 16];
    y_dc_bits[1] = 1;
    y_dc_bits[2] = 4;
    y_dc_bits[3] = 3;
    y_dc_bits[4] = 1;
    y_dc_bits[5] = 1;
    y_dc_bits[6] = 1;
    let y_dc_vals = [2u8, 0, 1, 3, 4, 5, 6, 7, 8, 9, 10]; // omits category 11

    for (dri, check_zk) in [(None, true), (Some(3u16), true)] {
        let mut hdr = vec![0xFF, 0xD8, 0xFF, APP11, 0x00, 34];
        hdr.extend([0x5Au8; 32]);
        let excl = vec![(2usize, 36usize)];
        if let Some(ri) = dri {
            hdr.extend([0xFF, DRI, 0x00, 0x04]);
            hdr.extend(ri.to_be_bytes());
        }
        for (id, val) in [(0u8, 4u8), (1u8, 8u8)] {
            hdr.extend([0xFF, DQT, 0x00, 67, id]);
            hdr.extend([val; 64]);
        }
        // 32x24 4:4:4 = 12 MCUs
        hdr.extend([0xFF, SOF0, 0x00, 17, 8, 0, 24, 0, 32, 3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
        push_dht_seg(&mut hdr, 0x00, &y_dc_bits, &y_dc_vals);
        push_dht_seg(&mut hdr, 0x10, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS);
        push_dht_seg(&mut hdr, 0x01, &bits1, &[0]);
        push_dht_seg(&mut hdr, 0x11, &bits1, &[0x00]);
        hdr.extend([0xFF, SOS, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]);

        let mut skel = hdr.clone();
        skel.extend([0xFF, 0xD9]);
        let parsed = parse_jpeg(&skel).unwrap();
        let mut blocks = vec![[0i16; 64]; 12 * 3];
        // Include sharp Y DC jumps across rows so a cropped output wraps with |DC diff| >= 1024
        // (category 11, which is omitted in `y_dc_vals` and requires canonical Annex-K output!).
        for m in 0..12 {
            let y_blk = &mut blocks[m * 3];
            y_blk[0] = -600 + (m as i16) * 110; // spans -600..+610 (step 110 <= 1023; crop wrap > 1024!)
            y_blk[1] = (m as i16 % 5) - 2;
            y_blk[17] = if m % 3 == 0 { 4 } else { 0 };
        }
        let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
        let mut rst_offs = enc.restart_byte_offsets.clone();
        if dri == Some(3) {
            rst_offs.push(enc.bytes.len()); // trailing RST3 (12 % 3 == 0)
        }
        hdr.extend(restuff_ecs(&enc.bytes, &rst_offs));
        hdr.extend([0xFF, 0xD9]);

        let parsed_hdr = PublicHeader::from_file(&hdr, &excl).unwrap();
        let (_, lay) = (EditStatement {
            header: parsed_hdr,
            edit: Edit::crop(CropRect { x: 8, y: 0, w: 16, h: 24 }),
            nu: None,
        })
        .prepare(ProofMode::default())
        .unwrap();
        assert_eq!(lay.tok_batch_words, 15);
        assert_eq!(lay.tok_in_bits, 58);
        assert_eq!(lay.min_p_free, 1);

        assert_prove_and_verify_custom_dht(
            &hdr,
            &excl,
            Edit::crop(CropRect { x: 8, y: 0, w: 16, h: 24 }),
            check_zk,
        );
        assert_prove_and_verify_custom_dht(&hdr, &excl, Edit::grayscale(), false);
        assert_prove_and_verify_custom_dht(
            &hdr,
            &excl,
            Edit::redact(vec![CropRect { x: 8, y: 8, w: 16, h: 8 }]),
            false,
        );
    }

    // Extreme edge case: ALL three components (`Y, Cb, Cr`) use 1-bit single-symbol `DC = [0]`
    // and 1-bit single-symbol `AC = [0x00]` (`max_len == 1 == min_len`, 6 bits per MCU).
    {
        let mut all1 = vec![0xFF, 0xD8];
        for (id, val) in [(0u8, 10u8), (1u8, 10u8)] {
            all1.extend([0xFF, DQT, 0x00, 67, id]);
            all1.extend([val; 64]);
        }
        all1.extend([0xFF, SOF0, 0x00, 17, 8, 0, 16, 0, 32, 3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
        push_dht_seg(&mut all1, 0x00, &bits1, &[0]);
        push_dht_seg(&mut all1, 0x01, &bits1, &[0]);
        push_dht_seg(&mut all1, 0x10, &bits1, &[0x00]);
        push_dht_seg(&mut all1, 0x11, &bits1, &[0x00]);
        all1.extend([0xFF, SOS, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]);
        let mut skel = all1.clone();
        skel.extend([0xFF, 0xD9]);
        let parsed = parse_jpeg(&skel).unwrap();
        let blocks = vec![[0i16; 64]; 8 * 3]; // 8 * 6 = 48 bits = 6 bytes!
        let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
        assert_eq!(enc.bytes.len(), 6);
        all1.extend(restuff_ecs(&enc.bytes, &[]));
        all1.extend([0xFF, 0xD9]);
        assert_prove_and_verify_custom_dht(
            &all1,
            &[],
            Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 }),
            false,
        );
    }

    // -----------------------------------------------------------------------
    // 2. Sparse bundled custom `DHT` on 4:2:0 (`64x48`, `DRI = 2`) tested on
    //    `crop`, `grayscale`, `redact`, AND pixel-domain `--resize 2`!
    // -----------------------------------------------------------------------
    {
        let (w, h) = (64u16, 48u16);
        let mut data = Vec::with_capacity(w as usize * h as usize * 3);
        let mut st = 0xCAFE_BABE_1234_5678u64;
        for y in 0..h as usize {
            for x in 0..w as usize {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                let r = ((x * 9 + y * 5 + (st as usize & 31)) % 256) as u8;
                let g = ((x * 3 + y * 11 + ((st >> 8) as usize & 31)) % 256) as u8;
                let b = ((x * 13 + y * 7 + ((st >> 16) as usize & 31)) % 256) as u8;
                data.extend([r, g, b]);
            }
        }
        let img = RgbImage { width: w as u32, height: h as u32, data };
        let y_dqt = [8u16; 64];
        let c_dqt = [12u16; 64];
        let blocks = encode_rgb_blocks(&img, Sampling::Yuv420, &y_dqt, &c_dqt);

        // First tokenize with Annex K + DRI = 2 to collect ONLY the exact symbols emitted by this
        // source image, building image-minimal sparse DHT tables that omit ~100+ unused AC symbols!
        let mut tmp_hdr = vec![0xFF, 0xD8, 0xFF, DRI, 0x00, 0x04, 0x00, 0x02];
        for (id, q) in [(0u8, &y_dqt), (1u8, &c_dqt)] {
            tmp_hdr.extend([0xFF, DQT, 0x00, 67, id]);
            tmp_hdr.extend(q.iter().map(|&v| v as u8));
        }
        tmp_hdr.extend([0xFF, SOF0, 0x00, 17, 8]);
        tmp_hdr.extend(h.to_be_bytes());
        tmp_hdr.extend(w.to_be_bytes());
        tmp_hdr.extend([3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        push_dht_seg(&mut tmp_hdr, 0x00, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS);
        push_dht_seg(&mut tmp_hdr, 0x01, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS);
        push_dht_seg(&mut tmp_hdr, 0x10, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS);
        push_dht_seg(&mut tmp_hdr, 0x11, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS);
        tmp_hdr.extend([0xFF, SOS, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00, 0xFF, 0xD9]);
        let tmp_parsed = parse_jpeg(&tmp_hdr).unwrap();
        let tmp_enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&tmp_parsed)).unwrap();
        let mut full_tmp = tmp_hdr[..tmp_hdr.len() - 2].to_vec();
        full_tmp.extend(restuff_ecs(&tmp_enc.bytes, &tmp_enc.restart_byte_offsets));
        full_tmp.extend([0xFF, 0xD9]);
        let dec = decode_ecs(&full_tmp, &parse_jpeg(&full_tmp).unwrap()).unwrap();

        let mut y_dc_syms = vec![0u8];
        let mut c_dc_syms = vec![0u8];
        let mut y_ac_syms = vec![0x00u8];
        let mut c_ac_syms = vec![0x00u8];
        for tok in &dec.tokens {
            let is_dc = matches!(tok.kind, jpeg_ref::entropy::TokenKind::Dc);
            let is_luma = (tok.block_index % 6) < 4;
            match (is_luma, is_dc) {
                (true, true) => y_dc_syms.push(tok.symbol),
                (false, true) => c_dc_syms.push(tok.symbol),
                (true, false) => y_ac_syms.push(tok.symbol),
                (false, false) => c_ac_syms.push(tok.symbol),
            }
        }
        let (yd_b, yd_v) = canonical_table_for_symbols(&y_dc_syms);
        let (cd_b, cd_v) = canonical_table_for_symbols(&c_dc_syms);
        let (ya_b, ya_v) = canonical_table_for_symbols(&y_ac_syms);
        let (ca_b, ca_v) = canonical_table_for_symbols(&c_ac_syms);
        assert!(ya_v.len() < 80 && ca_v.len() < 80, "expected sparse AC tables");

        // Pack all 4 custom tables into a SINGLE bundled `DHT` segment (Lightroom style).
        let mut sparse_jpg = vec![0xFF, 0xD8, 0xFF, DRI, 0x00, 0x04, 0x00, 0x02];
        for (id, q) in [(0u8, &y_dqt), (1u8, &c_dqt)] {
            sparse_jpg.extend([0xFF, DQT, 0x00, 67, id]);
            sparse_jpg.extend(q.iter().map(|&v| v as u8));
        }
        sparse_jpg.extend([0xFF, SOF0, 0x00, 17, 8]);
        sparse_jpg.extend(h.to_be_bytes());
        sparse_jpg.extend(w.to_be_bytes());
        sparse_jpg.extend([3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        let mut dht_payload = Vec::new();
        for (tc_th, b, v) in [
            (0x00u8, &yd_b, &yd_v[..]),
            (0x01, &cd_b, &cd_v[..]),
            (0x10, &ya_b, &ya_v[..]),
            (0x11, &ca_b, &ca_v[..]),
        ] {
            dht_payload.push(tc_th);
            dht_payload.extend_from_slice(b);
            dht_payload.extend_from_slice(v);
        }
        sparse_jpg.extend([0xFF, DHT]);
        sparse_jpg.extend(((2 + dht_payload.len()) as u16).to_be_bytes());
        sparse_jpg.extend_from_slice(&dht_payload);
        sparse_jpg.extend([0xFF, SOS, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]);
        let mut skel = sparse_jpg.clone();
        skel.extend([0xFF, 0xD9]);
        let sp_parsed = parse_jpeg(&skel).unwrap();
        let sp_enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&sp_parsed)).unwrap();
        sparse_jpg.extend(restuff_ecs(&sp_enc.bytes, &sp_enc.restart_byte_offsets));
        sparse_jpg.extend([0xFF, 0xD9]);

        assert_prove_and_verify_custom_dht(
            &sparse_jpg,
            &[],
            Edit::crop(CropRect { x: 16, y: 16, w: 32, h: 32 }),
            false,
        );
        assert_prove_and_verify_custom_dht(&sparse_jpg, &[], Edit::grayscale(), false);
        assert_prove_and_verify_custom_dht(
            &sparse_jpg,
            &[],
            Edit::redact(vec![CropRect { x: 0, y: 0, w: 32, h: 32 }]),
            false,
        );
        assert_prove_and_verify_custom_dht(&sparse_jpg, &[], Edit::resize(2), false);
        let ref_resized = jpeg_ref::resize::resize_jpeg(&sparse_jpg, 2)
            .expect("jpeg_ref::resize::resize_jpeg canonicalizes sparse custom DHT");
        let (rs_stmt, rs_pub, _) = prove_edit(&sparse_jpg, &[], Edit::resize(2)).unwrap();
        let (rs_params, rs_circ) = rs_stmt.setup().unwrap();
        let proved_resized = rs_circ.layout.plan.write_jpeg(&rs_params, &rs_pub.blocks).unwrap();
        assert_eq!(proved_resized, ref_resized, "Edit::resize(2) output must match resize_jpeg byte-for-byte");
    }

    // -----------------------------------------------------------------------
    // 3. 3 distinct component tables (`Y: 0, Cb: 1, Cr: 2`) on `4:2:2`, with:
    //    - length-16 Cr DC codeword (`cl = 16, s = 11 -> 27-bit token`),
    //    - length-16 Cr AC codeword `0xFFFE` (`Kraft == 65,535`, `cl = 16, sym = 0x2A -> 26-bit token`),
    //    - distinct 1..=12 staircase Cb DC table,
    //    - both single-chain and `c2pa.hash.boxes`!
    // -----------------------------------------------------------------------
    {
        let mut cb_dc_bits = [0u8; 16];
        for l in 0..12 {
            cb_dc_bits[l] = 1;
        }
        let dc_0_11: [u8; 12] = std::array::from_fn(|i| i as u8);

        let mut cr_dc_bits = [0u8; 16];
        for l in 0..11 {
            cr_dc_bits[l] = 1;
        }
        cr_dc_bits[15] = 1; // cl = 16 for s = 11 -> 27-bit DC token!

        let mut cr_ac_bits = [0u8; 16];
        for l in 0..15 {
            cr_ac_bits[l] = 1;
        }
        cr_ac_bits[15] = 1; // cl = 16 for the 16th symbol `0x2A` (run=2, size=10 -> 26-bit AC token)!
        let cr_ac_vals = [
            0x00u8, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
            0x08, 0x09, 0x0A, 0x11, 0x12, 0x13, 0xF0, 0x2A,
        ];

        let mut jpg3 = vec![0xFF, 0xD8, 0xFF, DRI, 0x00, 0x04, 0x00, 0x02];
        for (id, val) in [(0u8, 1u8), (1u8, 1u8)] {
            jpg3.extend([0xFF, DQT, 0x00, 67, id]);
            jpg3.extend([val; 64]);
        }
        // 48x16 4:2:2 = 6 MCUs (`3x2`), 4 blocks/MCU (`Y0, Y1, Cb, Cr`)
        jpg3.extend([0xFF, SOF0, 0x00, 17, 8, 0, 16, 0, 48, 3, 1, 0x21, 0, 2, 0x11, 1, 3, 0x11, 1]);
        push_dht_seg(&mut jpg3, 0x00, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS);
        push_dht_seg(&mut jpg3, 0x01, &cb_dc_bits, &dc_0_11);
        push_dht_seg(&mut jpg3, 0x02, &cr_dc_bits, &dc_0_11);
        push_dht_seg(&mut jpg3, 0x10, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS);
        push_dht_seg(&mut jpg3, 0x11, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS);
        push_dht_seg(&mut jpg3, 0x12, &cr_ac_bits, &cr_ac_vals);
        jpg3.extend([0xFF, SOS, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x22, 0x00, 0x3F, 0x00]);

        let mut skel = jpg3.clone();
        skel.extend([0xFF, 0xD9]);
        let parsed = parse_jpeg(&skel).unwrap();
        let mut blocks = vec![[0i16; 64]; 6 * 4];
        blocks[2][0] = -1400; // MCU 0 Cb: category 11 (`len = 12` code + `11`-bit amp = 23-bit token)!
        blocks[3][0] = 1600;  // MCU 0 Cr: category 11 -> 16-bit code + 11-bit amp = 27-bit token!
        blocks[3][3] = -700;  // MCU 0 Cr: 2 zeros (`k=1,2`) + size 10 at `k=3` (`0x2A`) -> 26-bit AC token!
        blocks[7][0] = -400;  // MCU 1 Cr: diff = -2000 -> category 11 (27-bit token)!
        let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
        jpg3.extend(restuff_ecs(&enc.bytes, &enc.restart_byte_offsets));
        jpg3.extend([0xFF, 0xD9]);

        let edit = Edit::crop(CropRect { x: 0, y: 0, w: 32, h: 16 });
        assert_prove_and_verify_custom_dht(&jpg3, &[], edit.clone(), true);

        // Per-segment `c2pa.hash.boxes` on the 3-table custom-DHT + DRI file.
        let hdr = PublicHeader::from_file(&jpg3, &[]).unwrap();
        let mut boxes = vec![(0usize, 2usize)];
        for seg in &hdr.segments {
            if seg.marker == SOS {
                boxes.push((seg.offset, hdr.eoi - seg.offset));
            } else {
                boxes.push((seg.offset, seg.end() - seg.offset));
            }
        }
        boxes.push((hdr.eoi, 2));
        let (b_stmt, b_pub, b_proof) = prove_edit_boxes_mode(
            &jpg3,
            &[],
            Some(hdr.eoi + 2),
            &boxes,
            edit,
            ProofMode::default(),
        )
        .expect("prove_edit_boxes_mode on 3-table custom DHT");
        let (b_params, b_circuit) = b_stmt.setup().unwrap();
        let b_edited = b_circuit.layout.plan.write_jpeg(&b_params, &b_pub.blocks).unwrap();
        b_stmt
            .verify_published_boxes(ProofMode::default(), &b_pub.box_digests, &b_edited, &b_proof)
            .expect("verify_published_boxes on 3-table custom DHT");
        flock_core::scratch::clear();
    }
}

#[test]
fn dht_negatives_tampered_table_wrong_symbol_and_window_edges() {
    let _slot = crate::common::test_slot();
    // Build a 32x16 4:4:4 (`4` MCUs, `12` blocks) custom-DHT JPEG with:
    // - `min_len = 1` on Cb (`DC = [0]` 1-bit, `AC = [0x00, 0x01]` 1-bit + 2-bit),
    // - distinct Cr table (`Cr != Cb`) with a length-16 DC code for `s = 11` (`27`-bit token)
    //   and omitted AC `0x21`,
    // - Y DC omitting category `11` and defining `sym = 1` (`3` bits) and `sym = 2` (`3` bits).
    let mut y_dc_bits = [0u8; 16];
    y_dc_bits[1] = 1; // sym 0 -> 2b ("00")
    y_dc_bits[2] = 2; // sym 1 -> 3b ("010"), sym 2 -> 3b ("011")
    y_dc_bits[3] = 7; // syms 3..=9 -> 4b
    y_dc_bits[4] = 1; // sym 10 -> 5b (Kraft = 63,488 < 65,536; omits 11!)
    let y_dc_vals = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

    let mut bits1 = [0u8; 16];
    bits1[0] = 1;
    let mut cb_ac_bits = [0u8; 16];
    cb_ac_bits[0] = 1; // 0x00 -> 1b ("0")
    cb_ac_bits[1] = 1; // 0x01 -> 2b ("10") + 1b amp = 3b (`> 1`, so `p = 1` is masked!)

    let mut cr_dc_bits = [0u8; 16];
    for l in 0..11 {
        cr_dc_bits[l] = 1;
    }
    cr_dc_bits[15] = 1; // s = 11 -> 16-bit code `1111111111100000` (`len = 27`)
    let dc_0_11: [u8; 12] = std::array::from_fn(|i| i as u8);

    let cr_ac_vals: Vec<u8> = ANNEX_K_AC_CHROMINANCE_VALS
        .iter()
        .copied()
        .filter(|&s| s != 0x21)
        .collect();
    assert_eq!(cr_ac_vals.len(), 161);
    let mut cr_ac_bits = ANNEX_K_AC_CHROMINANCE_BITS;
    cr_ac_bits[15] -= 1; // drop one length-16 entry for omitted `0x21`

    let mut file = vec![0xFF, 0xD8];
    for (id, val) in [(0u8, 1u8), (1u8, 1u8)] {
        file.extend([0xFF, DQT, 0x00, 67, id]);
        file.extend([val; 64]);
    }
    file.extend([0xFF, SOF0, 0x00, 17, 8, 0, 16, 0, 32, 3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
    push_dht_seg(&mut file, 0x00, &y_dc_bits, &y_dc_vals);
    push_dht_seg(&mut file, 0x01, &bits1, &[0]);
    push_dht_seg(&mut file, 0x02, &cr_dc_bits, &dc_0_11);
    push_dht_seg(&mut file, 0x10, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS);
    push_dht_seg(&mut file, 0x11, &cb_ac_bits, &[0x00, 0x01]);
    push_dht_seg(&mut file, 0x12, &cr_ac_bits, &cr_ac_vals);
    file.extend([0xFF, SOS, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x22, 0x00, 0x3F, 0x00]);

    let mut skel = file.clone();
    skel.extend([0xFF, 0xD9]);
    let parsed = parse_jpeg(&skel).unwrap();
    let mut blocks = vec![[0i16; 64]; 8 * 3]; // 32x16 4:4:4 = 8 MCUs (`4x2`)
    blocks[0][0] = 3;    // MCU 0 Y: DC sym = 2 (3b code + 2b amp = 5b)
    blocks[0][1] = 2;    // MCU 0 Y: AC `0x02` (2b code + 2b amp = 4b)
    blocks[0][2] = 1;    // MCU 0 Y: AC `0x01` (2b code + 1b amp = 3b); note `0x11` is 4b + 1b = 5b!
    blocks[1][1] = 1;    // MCU 0 Cb: AC `0x01` (2b code + 1b amp = 3b -> `p = 1` is masked inside `min_len = 1` circuit!)
    blocks[2][0] = 1500; // MCU 0 Cr: DC sym = 11 (`cl = 16, s = 11 -> len = 27`, `p = 26` MSB masked!)
    let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
    file.extend(restuff_ecs(&enc.bytes, &[]));
    file.extend([0xFF, 0xD9]);

    let edit = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });
    let (honest_stmt, honest_pub, honest_proof) =
        prove_edit(&file, &[], edit.clone()).expect("honest custom-DHT proof");
    let (honest_params, honest_circuit) = honest_stmt.setup().expect("honest setup");
    assert_eq!(honest_circuit.layout.tok_batch_words, 15);
    assert_eq!(honest_circuit.layout.tok_in_bits, 58);
    assert_eq!(honest_circuit.layout.min_p_free, 1);
    let honest_wit = Witness::new(&file, &honest_circuit.layout).unwrap();
    let honest_seg = honest_circuit
        .public_segment(&honest_pub.digest, &honest_pub.blocks)
        .unwrap();
    let honest_cw = honest_circuit.run(&honest_wit);
    let honest_rows = honest_circuit.slot_rows(&honest_cw);
    let edited_canon = honest_circuit
        .layout
        .plan
        .write_jpeg(&honest_params, &honest_pub.blocks)
        .unwrap();
    honest_stmt
        .verify_published(
            ProofMode::default(),
            &honest_pub.digest,
            &edited_canon,
            &EditProof::Clear(honest_proof.clone()),
        )
        .expect("honest baseline passes");

    let tok_in_bits = honest_circuit.layout.tok_in_bits;
    let tok_in0_idx = honest_circuit.input_index(Kind::Token, "tok_in0");
    let (tok_slot, _) = honest_circuit.locate(Kind::Token, 0);

    let set_tok_bit = |rows: &mut [SlotRows], slot_t: usize, bit_off: usize, val: bool| {
        let bit_at = slot_t * tok_in_bits + bit_off;
        let w_idx = tok_in0_idx + bit_at / 128;
        let b_idx = bit_at % 128;
        let SlotRows::Bool(v) = &mut rows[tok_slot] else { unreachable!() };
        let mut word = u128_of(v[0][w_idx]);
        if val {
            word |= 1u128 << b_idx;
        } else {
            word &= !(1u128 << b_idx);
        }
        v[0][w_idx] = f128(word);
    };
    let flip_tok_bit = |rows: &mut [SlotRows], slot_t: usize, bit_off: usize| {
        let bit_at = slot_t * tok_in_bits + bit_off;
        let w_idx = tok_in0_idx + bit_at / 128;
        let b_idx = bit_at % 128;
        let SlotRows::Bool(v) = &mut rows[tok_slot] else { unreachable!() };
        let word = u128_of(v[0][w_idx]) ^ (1u128 << b_idx);
        v[0][w_idx] = f128(word);
    };
    let set_tok_u8 = |rows: &mut [SlotRows], slot_t: usize, base_off: usize, width: usize, val: u8| {
        for u in 0..width {
            set_tok_bit(rows, slot_t, base_off + u, ((val >> u) & 1) == 1);
        }
    };

    // -----------------------------------------------------------------------
    // Negative 1: Tampered `DHT` table in `PublicHeader` (swapping two valid
    // symbols `1` and `2` of equal code length in Y DC `DHT`, so the tampered
    // header still passes `PublicHeader::check()`).
    // -----------------------------------------------------------------------
    {
        let mut tampered_hdr = honest_stmt.header.clone();
        let y_dc_seg = tampered_hdr
            .segments
            .iter_mut()
            .find(|s| s.marker == DHT && s.payload.as_ref().unwrap()[0] == 0x00)
            .unwrap();
        let payload = y_dc_seg.payload.as_mut().unwrap();
        // `payload[0] = 0x00`, `payload[1..17] = bits`, `payload[17..] = [0, 1, 2, ...]`.
        assert_eq!((payload[18], payload[19]), (1, 2));
        payload.swap(18, 19);
        tampered_hdr.check().expect("swapped HUFFVAL header is syntactically valid");

        let bad_stmt = EditStatement {
            header: tampered_hdr,
            edit: edit.clone(),
            nu: honest_stmt.nu,
        };
        assert!(
            bad_stmt.verify(&honest_pub, &honest_proof).is_err(),
            "verifier accepted proof under tampered PublicHeader DHT"
        );
        assert!(
            bad_stmt
                .verify_published(
                    ProofMode::default(),
                    &honest_pub.digest,
                    &edited_canon,
                    &EditProof::Clear(honest_proof.clone()),
                )
                .is_err(),
            "verify_published accepted proof under tampered PublicHeader DHT"
        );

        // Even if the attacker builds the circuit for `bad_stmt` and feeds the honest witness
        // bytes, SHA-256 / `Splice` rejects because `DHT` is unexcluded!
        let (_, bad_circuit) = bad_stmt.setup().unwrap();
        let bad_seg = bad_circuit
            .public_segment(&honest_pub.digest, &honest_pub.blocks)
            .unwrap();
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let w = bad_circuit.run(&honest_wit);
            bad_circuit.prove_witness(&w, &bad_seg)
        }));
        if let Ok(forged_proof) = outcome {
            assert!(
                bad_circuit.verify_segment(&bad_seg, &forged_proof).is_err(),
                "tampered DHT circuit accepted original file SHA-256 digest"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Negative 2a: Omitted symbol (`sym = 11` on Y DC, or `sym = 0x21` on Cr AC)
    // forged in `TokenRow` (`len = 0` token-erasure attempt).
    // -----------------------------------------------------------------------
    for (slot_t, is_dc, comp, bad_sym) in [(0usize, true, 0u8, 11u8), (6usize, false, 2u8, 0x21u8)] {
        let mut bad_inputs = honest_circuit.inputs(&honest_wit);
        // Also test direct row mutation (`prove_rows` -> `verify_segment`) AND online `eval_walk`:
        let mut rows = honest_rows.clone();
        set_tok_bit(&mut rows, slot_t, TOK_IN_ACT, true);
        set_tok_bit(&mut rows, slot_t, TOK_IN_IS_DC, is_dc);
        set_tok_u8(&mut rows, slot_t, TOK_IN_COMP, 2, comp);
        set_tok_u8(&mut rows, slot_t, TOK_IN_SYM, 8, bad_sym);

        // Check `BooleanGate::eval_walk` directly rejects the forged `TokenRow` input words:
        let SlotRows::Bool(v) = &rows[tok_slot] else { unreachable!() };
        let tok_gate_in: Vec<F128> = (0..1 + honest_circuit.layout.tok_batch_words)
            .map(|i| v[0][i])
            .collect();
        let tok_cg = verbatim_jpeg::gates::compile_jpeg_gate(
            verbatim_jpeg::gates::GateKey::TokenRow {
                tables: honest_circuit.layout.tables.clone(),
            },
            honest_circuit.nu,
            true,
        );
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                tok_cg.gate.eval_walk(&tok_gate_in, &mut Vec::new());
            }))
            .is_err(),
            "TokenRow WalkPlan failed to reject omitted symbol 0x{bad_sym:02X} on comp {comp}"
        );

        // And if a malicious prover bypasses `eval_walk` and calls `prove_rows` directly on the
        // un-re-evaluated row, either `pack_into` rejects the unsatisfied R1CS row or `verify_segment` rejects!
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            honest_circuit.prove_rows(&rows, &honest_seg)
        }));
        if let Ok(forged_proof) = outcome {
            assert!(
                honest_circuit.verify_segment(&honest_seg, &forged_proof).is_err(),
                "verifier accepted forged omitted symbol 0x{bad_sym:02X} on comp {comp}"
            );
        }
        let _ = &mut bad_inputs;
    }

    // -----------------------------------------------------------------------
    // Negative 2b: Wrong defined symbol of equal total length (`Y` AC `0x02`
    // [`cl = 2, s = 2 -> len = 4`] replaced by `Y` AC `0x00` `EOB` [`cl = 4, s = 0 -> len = 4`]).
    // Re-evaluating `TokenRow` satisfies every local R1CS constraint and keeps the
    // outgoing 28-bit bit-offset identical, so `BitBus` (`SCAN_CHANNEL` and
    // `TOKEN_CHANNEL` multiset checks) must reject the forged proof.
    // -----------------------------------------------------------------------
    {
        // Slot 0 = MCU 0 Y DC (`sym=2`), Slot 1 = MCU 0 Y AC k=1 (`sym=0x02`, total len = 4).
        let mut rows = honest_rows.clone();
        set_tok_u8(&mut rows, 1, TOK_IN_SYM, 8, 0x00); // replace `0x02` (len 4) with `0x00` EOB (len 4)
        let tok_cg = verbatim_jpeg::gates::compile_jpeg_gate(
            verbatim_jpeg::gates::GateKey::TokenRow {
                tables: honest_circuit.layout.tables.clone(),
            },
            honest_circuit.nu,
            true,
        );
        {
            let SlotRows::Bool(v) = &mut rows[tok_slot] else { unreachable!() };
            let inp: Vec<F128> = (0..1 + honest_circuit.layout.tok_batch_words)
                .map(|i| v[0][i])
                .collect();
            v[0] = tok_cg.gate.eval(&inp, &(), &mut Vec::new());
        }
        let forged_proof = honest_circuit.prove_rows(&rows, &honest_seg);
        assert!(
            honest_circuit.verify_segment(&honest_seg, &forged_proof).is_err(),
            "verifier accepted wrong defined symbol of identical 4-bit total length"
        );
    }

    // -----------------------------------------------------------------------
    // Negative 2c: Wrong component (`Cb` `comp = 1` forged as `Cr` `comp = 2`
    // under distinct `Cb != Cr` custom `DHT`s).
    // -----------------------------------------------------------------------
    {
        // MCU 0 Y emits 4 tokens (DC, k=1, k=2, EOB at k=3 -> slots 0..4); slot 4 is MCU 0 Cb DC (`comp = 1, sym = 0`).
        // Notice both Cb (`comp = 1`) and Cr (`comp = 2`) define DC `sym = 0` with a 1-bit code `0` (`len = 1`),
        // so re-evaluating `TokenRow` satisfies every local R1CS constraint and keeps `state_out` identical,
        // leaving `SCAN_CHANNEL` (`comp` mismatch) to reject the forged proof!
        let mut rows = honest_rows.clone();
        set_tok_u8(&mut rows, 4, TOK_IN_COMP, 2, 2); // forge Cb (`1`) as Cr (`2`)!
        let tok_cg = verbatim_jpeg::gates::compile_jpeg_gate(
            verbatim_jpeg::gates::GateKey::TokenRow {
                tables: honest_circuit.layout.tables.clone(),
            },
            honest_circuit.nu,
            true,
        );
        {
            let SlotRows::Bool(v) = &mut rows[tok_slot] else { unreachable!() };
            let inp: Vec<F128> = (0..1 + honest_circuit.layout.tok_batch_words)
                .map(|i| v[0][i])
                .collect();
            v[0] = tok_cg.gate.eval(&inp, &(), &mut Vec::new());
        }
        let forged_proof = honest_circuit.prove_rows(&rows, &honest_seg);
        assert!(
            honest_circuit.verify_segment(&honest_seg, &forged_proof).is_err(),
            "verifier accepted Cb token forged as Cr under distinct custom DHTs"
        );
    }

    // -----------------------------------------------------------------------
    // Negative 3 (`min_len = 1` window edge `p = 1` and length-16 `27`-bit DC
    // window MSB `p = 26`):
    // Flipping both `Stream` bit `end - 1 - p` and `pad_in[p - min_p_free]` in
    // `TokenRow` (and re-evaluating both gadgets so all local R1CS constraints
    // hold) attempts to disguise a corrupted in-token stream bit as free-tail
    // padding. Because `mask_p == 1` at `p = 1` on a 3-bit token (`len > 1`)
    // and at `p = 26` on a 27-bit token (`len > 26`), `free_win` vanishes and
    // `verify_segment` rejects via `TOKEN_CHANNEL` / `BYTE_CHANNEL` mismatch.
    // -----------------------------------------------------------------------
    {
        let tok_cg = verbatim_jpeg::gates::compile_jpeg_gate(
            verbatim_jpeg::gates::GateKey::TokenRow {
                tables: honest_circuit.layout.tables.clone(),
            },
            honest_circuit.nu,
            true,
        );
        let cur_idx = honest_circuit.input_index(Kind::Stream, "cur");
        let prev_idx = honest_circuit.input_index(Kind::Stream, "prev");
        let (stream_slot, _) = honest_circuit.locate(Kind::Stream, 0);

        // Compute exact end bit offsets of MCU 0 tokens:
        // Slot 0: Y DC sym=2 (`3 + 2 = 5` -> end = 5)
        // Slot 1: Y AC 0x02 (`2 + 2 = 4` -> end = 9)
        // Slot 2: Y AC 0x01 (`2 + 1 = 3` -> end = 12)
        // Slot 3: Y AC 0x00 (`4` -> end = 16)
        // Slot 4: Cb DC sym=0 (`1` -> end = 17)
        // Slot 5: Cb AC 0x01 (`2 + 1 = 3` -> end = 20; `p = 1` is stream bit `20 - 1 - 1 = 18`)
        // Slot 6: Cb AC 0x00 (`1` -> end = 21)
        // Slot 7: Cr DC sym=11 (`16 + 11 = 27` -> end = 48; `p = 26` is stream bit `48 - 1 - 26 = 21`)
        for (slot_t, end_bit, p_masked, label) in [
            (5usize, 20usize, 1usize, "min_len=1 p=1 on 3-bit token"),
            (7usize, 48usize, 26usize, "length-16 DC p=26 on 27-bit token"),
        ] {
            let stream_bit_pos = end_bit - 1 - p_masked;
            assert!(stream_bit_pos < 128);
            let mut rows = honest_rows.clone();
            // Flip `pad_in[p_masked - 1]` in `TokenRow` and re-evaluate `TokenRow` witness columns:
            flip_tok_bit(&mut rows, slot_t, TOK_IN_PAD + (p_masked - 1));
            {
                let SlotRows::Bool(v) = &mut rows[tok_slot] else { unreachable!() };
                let inp: Vec<F128> = (0..1 + honest_circuit.layout.tok_batch_words)
                    .map(|i| v[0][i])
                    .collect();
                v[0] = tok_cg.gate.eval(&inp, &(), &mut Vec::new());
            }
            // Flip `stream_bit_pos` in `Stream` row 0 (`cur`) and row 1 (`prev` if present):
            {
                let SlotRows::Bool(sv) = &mut rows[stream_slot] else { unreachable!() };
                let stream_cg = verbatim_jpeg::gates::compile_jpeg_gate(
                    verbatim_jpeg::gates::GateKey::Stream,
                    honest_circuit.nu,
                    true,
                );
                let mut s0_in: Vec<F128> = (0..4).map(|i| sv[0][i]).collect();
                s0_in[cur_idx] = f128(u128_of(s0_in[cur_idx]) ^ (1u128 << stream_bit_pos));
                sv[0] = stream_cg.gate.eval(&s0_in, &(), &mut Vec::new());
                if sv.len() > 1 {
                    let mut s1_in: Vec<F128> = (0..4).map(|i| sv[1][i]).collect();
                    s1_in[prev_idx] = f128(u128_of(s1_in[prev_idx]) ^ (1u128 << stream_bit_pos));
                    sv[1] = stream_cg.gate.eval(&s1_in, &(), &mut Vec::new());
                }
            }
            let forged_proof = honest_circuit.prove_rows(&rows, &honest_seg);
            assert!(
                honest_circuit.verify_segment(&honest_seg, &forged_proof).is_err(),
                "verifier accepted forged stream + pad_in bit flip at {label}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Negative 4: Published edited JPEG still carrying custom `DHT` instead of
    // canonical Annex-K `DHT` must be rejected by `published_from_file`,
    // `check_file`, and `verify_published`.
    // -----------------------------------------------------------------------
    {
        // Encode the exact `honest_pub.blocks` using the source's custom `DHT` header (cropped to 16x16).
        let mut non_canon_edited = honest_params.skeleton[..honest_params.skeleton.len() - 2].to_vec();
        // Patch SOF0 width (32 -> 16) in `non_canon_edited`.
        let mut pos = 2usize;
        while pos + 4 <= non_canon_edited.len() {
            let marker = non_canon_edited[pos + 1];
            let len = u16::from_be_bytes([non_canon_edited[pos + 2], non_canon_edited[pos + 3]]) as usize;
            if marker == SOF0 {
                non_canon_edited[pos + 5..pos + 7].copy_from_slice(&16u16.to_be_bytes());
                non_canon_edited[pos + 7..pos + 9].copy_from_slice(&16u16.to_be_bytes());
                break;
            }
            pos += 2 + len;
        }
        let mut nc_skel = non_canon_edited.clone();
        nc_skel.extend([0xFF, 0xD9]);
        let nc_parsed = parse_jpeg(&nc_skel).unwrap();
        let nc_enc = encode_tokens(&honest_pub.blocks, &EncodeTables::from_parsed(&nc_parsed)).unwrap();
        non_canon_edited.extend(restuff_ecs(&nc_enc.bytes, &[]));
        non_canon_edited.extend([0xFF, 0xD9]);
        assert_eq!(
            decode_ecs(&non_canon_edited, &parse_jpeg(&non_canon_edited).unwrap())
                .unwrap()
                .blocks,
            honest_pub.blocks
        );

        assert!(
            honest_circuit
                .layout
                .plan
                .published_from_file(&non_canon_edited, &honest_params)
                .is_err(),
            "published_from_file accepted edited JPEG with non-canonical custom DHT"
        );
        assert!(
            honest_circuit
                .layout
                .plan
                .check_file(&non_canon_edited, &honest_params, &honest_pub.blocks)
                .is_err(),
            "check_file accepted edited JPEG with non-canonical custom DHT"
        );
        assert!(
            honest_stmt
                .verify_published(
                    ProofMode::default(),
                    &honest_pub.digest,
                    &non_canon_edited,
                    &EditProof::Clear(honest_proof),
                )
                .is_err(),
            "verify_published accepted edited JPEG with non-canonical custom DHT"
        );
    }

    flock_core::scratch::clear();
}

#[test]
fn dht_redefinition_unreferenced_slots_and_all_ones_codeword() {
    let _slot = crate::common::test_slot();
    use circuits_entropy::compact::TOK_INACTIVE_SYM;
    let _ = TOK_INACTIVE_SYM;

    let mut bits1 = [0u8; 16];
    bits1[0] = 1;
    let mut bits2 = [0u8; 16];
    bits2[1] = 2;

    // Helper: assemble a 16x16 4:2:0 JPEG (`1` MCU = `6` blocks) with caller-supplied pre-SOF0
    // DHT segments, post-SOF0 (between SOF0 and SOS) DHT segments, and SOS `(Td, Ta)` bytes.
    let make_16x16 = |pre_sof_dhts: &[(u8, [u8; 16], Vec<u8>)],
                      post_sof_dhts: &[(u8, [u8; 16], Vec<u8>)],
                      sos_td_ta: [u8; 3],
                      blocks: &[[i16; 64]]|
     -> Result<Vec<u8>, String> {
        let mut hdr = vec![0xFF, 0xD8];
        for (id, val) in [(0u8, 8u8), (1u8, 10u8)] {
            hdr.extend([0xFF, DQT, 0x00, 67, id]);
            hdr.extend([val; 64]);
        }
        for (tc_th, b, v) in pre_sof_dhts {
            push_dht_seg(&mut hdr, *tc_th, b, v);
        }
        hdr.extend([0xFF, SOF0, 0x00, 17, 8, 0, 16, 0, 16, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        for (tc_th, b, v) in post_sof_dhts {
            push_dht_seg(&mut hdr, *tc_th, b, v);
        }
        hdr.extend([
            0xFF, SOS, 0x00, 12, 3, 1, sos_td_ta[0], 2, sos_td_ta[1], 3, sos_td_ta[2], 0x00, 0x3F,
            0x00,
        ]);
        let mut skel = hdr.clone();
        skel.extend([0xFF, 0xD9]);
        let parsed = parse_jpeg(&skel).map_err(|e| e.to_string())?;
        let enc = encode_tokens(blocks, &EncodeTables::from_parsed(&parsed))
            .map_err(|e| e.to_string())?;
        hdr.extend(restuff_ecs(&enc.bytes, &[]));
        hdr.extend([0xFF, 0xD9]);
        Ok(hdr)
    };

    let std_dhts = vec![
        (0x00u8, ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS.to_vec()),
        (0x01u8, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS.to_vec()),
        (0x10u8, ANNEX_K_AC_LUMINANCE_BITS, ANNEX_K_AC_LUMINANCE_VALS.to_vec()),
        (0x11u8, ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS.to_vec()),
    ];
    let mut blocks = vec![[0i16; 64]; 6];
    blocks[0][0] = 5;
    blocks[0][1] = -3;

    // Raw header builder that attaches caller-supplied ECS bytes directly (so even unreferenced or
    // overwritten malformed `DHT` tables that `HuffmanEncoder::from_dht` itself rejects still reach
    // `PublicHeader::from_file` and `circuits_entropy::witness::from_jpeg`).
    let make_raw_with_ecs = |pre_sof_dhts: &[(u8, [u8; 16], Vec<u8>)],
                             post_sof_dhts: &[(u8, [u8; 16], Vec<u8>)],
                             sos_td_ta: [u8; 3],
                             ecs_bytes: &[u8]|
     -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        for (id, val) in [(0u8, 8u8), (1u8, 10u8)] {
            out.extend([0xFF, DQT, 0x00, 67, id]);
            out.extend([val; 64]);
        }
        for (tc_th, b, v) in pre_sof_dhts {
            push_dht_seg(&mut out, *tc_th, b, v);
        }
        out.extend([0xFF, SOF0, 0x00, 17, 8, 0, 16, 0, 16, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        for (tc_th, b, v) in post_sof_dhts {
            push_dht_seg(&mut out, *tc_th, b, v);
        }
        out.extend([
            0xFF, SOS, 0x00, 12, 3, 1, sos_td_ta[0], 2, sos_td_ta[1], 3, sos_td_ta[2], 0x00, 0x3F,
            0x00,
        ]);
        out.extend_from_slice(ecs_bytes);
        out.extend([0xFF, 0xD9]);
        out
    };
    let ref_ak_jpg = make_16x16(&[], &std_dhts, [0x00, 0x11, 0x11], &blocks).unwrap();
    let ref_ak_parsed = parse_jpeg(&ref_ak_jpg).unwrap();
    let ref_ak_ecs = ref_ak_jpg[ref_ak_parsed.ecs_range].to_vec();

    // -----------------------------------------------------------------------
    // 1. Invalid unreferenced `Th = 2, 3` slots AND invalid overwritten `DHT`
    //    entries (before `SOF0`, later overwritten by Annex K after `SOF0`)
    //    must be rejected by both `PublicHeader::from_file`/`check()` and
    //    `circuits_entropy::witness::from_jpeg`.
    // -----------------------------------------------------------------------
    let mut bits_all_ones_1 = [0u8; 16];
    bits_all_ones_1[0] = 2; // 1-bit all-ones codeword `"1"`
    let mut bits_all_ones_16 = [1u8; 16];
    bits_all_ones_16[15] = 2; // 16-bit all-ones codeword `0xFFFF`
    let vals_17_ac: Vec<u8> = [
        0x00u8, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x11, 0x12, 0x13,
        0x14, 0x15, 0xF0,
    ]
    .to_vec();

    for (bad_tc_th, bad_bits, bad_vals, desc) in [
        (0x03u8, [0u8; 16], vec![], "empty 0-symbol unreferenced DC Th=3"),
        (0x03u8, bits1, vec![12], "DC category 12 on unreferenced Th=3"),
        (0x03u8, bits1, vec![0xFF], "DC symbol 0xFF on unreferenced Th=3"),
        (0x12u8, bits1, vec![0x10], "progressive EOB1 (0x10) on unreferenced AC Th=2"),
        (0x13u8, bits1, vec![0x0B], "AC size 11 (0x0B) on unreferenced AC Th=3"),
        (0x13u8, bits1, vec![0xF0], "ZRL-only AC on unreferenced AC Th=3"),
        (0x02u8, bits2, vec![4, 4], "duplicate HUFFVAL on unreferenced DC Th=2"),
        (0x03u8, bits_all_ones_1, vec![0, 1], "all-ones 1-bit code on unreferenced DC Th=3"),
        (0x13u8, bits_all_ones_16, vals_17_ac.clone(), "all-ones 16-bit 0xFFFF on unreferenced AC Th=3"),
    ] {
        let mut post = std_dhts.clone();
        post.push((bad_tc_th, bad_bits, bad_vals.clone()));
        let jpg = make_raw_with_ecs(&[], &post, [0x00, 0x11, 0x11], &ref_ak_ecs);
        assert!(
            PublicHeader::from_file(&jpg, &[]).is_err(),
            "PublicHeader::from_file accepted {desc}"
        );
        assert!(
            circuits_entropy::witness::from_jpeg(&jpg).is_err(),
            "circuits_entropy::witness::from_jpeg accepted {desc}"
        );

        // Same malformed table placed in `(0, 0)` or `(1, 0)` BEFORE `SOF0` and overwritten by
        // valid Annex K AFTER `SOF0`: must STILL be rejected!
        let overwritten_tc_th = bad_tc_th & 0xF0;
        let jpg_over = make_raw_with_ecs(
            &[(overwritten_tc_th, bad_bits, bad_vals)],
            &std_dhts,
            [0x00, 0x11, 0x11],
            &ref_ak_ecs,
        );
        assert!(
            PublicHeader::from_file(&jpg_over, &[]).is_err(),
            "PublicHeader::from_file accepted overwritten malformed DHT ({desc})"
        );
        assert!(
            circuits_entropy::witness::from_jpeg(&jpg_over).is_err(),
            "circuits_entropy::witness::from_jpeg accepted overwritten malformed DHT ({desc})"
        );
    }

    // Active-scan all-ones 16-bit codeword `0xFFFF` is rejected by `encode_tokens`, `decode_ecs`,
    // `PublicHeader::from_file`, and `circuits_entropy::witness::from_jpeg`.
    {
        let mut bad_active = std_dhts.clone();
        bad_active[2] = (0x10, bits_all_ones_16, vals_17_ac);
        assert!(
            make_16x16(&[], &bad_active, [0x00, 0x11, 0x11], &blocks).is_err(),
            "encode_tokens must reject active 0xFFFF all-ones codeword"
        );
        let raw_bad_active = make_raw_with_ecs(&[], &bad_active, [0x00, 0x11, 0x11], &ref_ak_ecs);
        let parsed_bad = parse_jpeg(&raw_bad_active).unwrap();
        assert!(decode_ecs(&raw_bad_active, &parsed_bad).is_err());
        assert!(PublicHeader::from_file(&raw_bad_active, &[]).is_err());
        assert!(circuits_entropy::witness::from_jpeg(&raw_bad_active).is_err());
    }

    // -----------------------------------------------------------------------
    // 2. Valid `DHT` redefinition between `SOF0` and `SOS`, valid unreferenced
    //    `Th = 3` table, and Annex-K tables bound to `Th = 2, 3`:
    //    - Proving succeeds;
    //    - Even when the final active scan tables equal Annex K, edited outputs
    //      (`crop`, `grayscale`, `--resize 2`) strip extra/overwritten `DHT`s
    //      and canonicalize to pure 4-table Annex K!
    // -----------------------------------------------------------------------
    let mut custom_dc_bits = [0u8; 16];
    custom_dc_bits[1] = 1; // sym 2 -> 2b
    custom_dc_bits[2] = 3; // syms 0, 1, 3 -> 3b
    let custom_dc_vals = vec![2u8, 0, 1, 3];

    // (a) Custom `(0, 0)` before `SOF0`, redefined to Annex-K `K.3` between `SOF0` and `SOS`:
    {
        let jpg_redef_to_ak = make_16x16(
            &[(0x00, custom_dc_bits, custom_dc_vals.clone())],
            &std_dhts,
            [0x00, 0x11, 0x11],
            &blocks,
        )
        .unwrap();
        let src_parsed = parse_jpeg(&jpg_redef_to_ak).unwrap();
        assert!(!src_parsed.is_pure_annex_k());

        for edit in [
            Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 }),
            Edit::grayscale(),
            Edit::resize(2),
        ] {
            let (stmt, pub_v, proof) = prove_edit(&jpg_redef_to_ak, &[], edit.clone())
                .expect("prove valid DHT redefinition to Annex K");
            let (params, circ) = stmt.setup().unwrap();
            assert_eq!(params.tables, ScanTables::annex_k());
            let edited = circ.layout.plan.write_jpeg(&params, &pub_v.blocks).unwrap();
            let ed_parsed = parse_jpeg(&edited).unwrap();
            if !edit.grayscale {
                assert!(
                    ed_parsed.is_pure_annex_k(),
                    "edited color output must strip overwritten pre-SOF0 DHT and emit pure 4-table Annex K"
                );
            } else {
                assert!(ed_parsed.all_dht_annex_k_default() && ed_parsed.dht_tables.len() == 2);
            }
            if edit.resize.is_some() {
                assert_eq!(
                    edited,
                    jpeg_ref::resize::resize_jpeg(&jpg_redef_to_ak, 2).unwrap()
                );
            }
            stmt.verify_published(
                ProofMode::default(),
                &pub_v.digest,
                &edited,
                &EditProof::Clear(proof),
            )
            .expect("verify_published after DHT redefinition");
        }
    }

    // (b) Annex-K `K.3` before `SOF0`, redefined to `custom_dc` between `SOF0` and `SOS`:
    //     proving uses the post-SOF0 table, and rejects ECS encoded under the pre-SOF0 table!
    {
        let pre = vec![std_dhts[0].clone()];
        let post = vec![
            (0x00u8, custom_dc_bits, custom_dc_vals.clone()),
            std_dhts[1].clone(),
            std_dhts[2].clone(),
            std_dhts[3].clone(),
        ];
        let jpg_redef_custom = make_16x16(&pre, &post, [0x00, 0x11, 0x11], &blocks).unwrap();
        assert_prove_and_verify_custom_dht(
            &jpg_redef_custom,
            &[],
            Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 }),
            false,
        );

        // Now craft a file with the SAME header (`pre` + `post`), but whose ECS was encoded
        // using the overwritten pre-SOF0 Annex-K table (`blocks[0][0] = 0`: `00` 2b in K.3 vs
        // `010` 3b in `custom_dc`!): `prove_edit` must reject!
        let pure_ak = make_16x16(&[], &std_dhts, [0x00, 0x11, 0x11], &blocks).unwrap();
        let ak_parsed = parse_jpeg(&pure_ak).unwrap();
        let redef_parsed = parse_jpeg(&jpg_redef_custom).unwrap();
        let mut wrong_ecs_file = jpg_redef_custom[..redef_parsed.ecs_range.start].to_vec();
        wrong_ecs_file.extend_from_slice(&pure_ak[ak_parsed.ecs_range.start..]);
        assert!(
            prove_edit(
                &wrong_ecs_file,
                &[],
                Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 }),
            )
            .is_err(),
            "prover accepted ECS encoded under overwritten pre-SOF0 DHT"
        );
    }

    // (c) Valid unreferenced `Th = 3` table OR Annex-K tables placed in `Th = 2, 3` (`SOS`
    //     `0x22, 0x33, 0x33`): both prove cleanly and emit pure 4-table `(0,0)/(1,1)` Annex K!
    {
        let mut with_unreferenced = std_dhts.clone();
        with_unreferenced.push((0x03, custom_dc_bits, custom_dc_vals));
        let jpg_unref = make_16x16(&[], &with_unreferenced, [0x00, 0x11, 0x11], &blocks).unwrap();

        let remapped_ak = vec![
            (0x02u8, ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS.to_vec()),
            (0x03u8, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS.to_vec()),
            (0x12u8, ANNEX_K_AC_LUMINANCE_BITS, ANNEX_K_AC_LUMINANCE_VALS.to_vec()),
            (0x13u8, ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS.to_vec()),
        ];
        let jpg_th23 = make_16x16(&[], &remapped_ak, [0x22, 0x33, 0x33], &blocks).unwrap();

        for jpg in [&jpg_unref, &jpg_th23] {
            assert!(!parse_jpeg(jpg).unwrap().is_pure_annex_k());
            for edit in [
                Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 }),
                Edit::grayscale(),
                Edit::resize(2),
            ] {
                let (stmt, pub_v, proof) = prove_edit(jpg, &[], edit.clone()).unwrap();
                let (params, circ) = stmt.setup().unwrap();
                let edited = circ.layout.plan.write_jpeg(&params, &pub_v.blocks).unwrap();
                let ed_parsed = parse_jpeg(&edited).unwrap();
                if !edit.grayscale {
                    assert!(ed_parsed.is_pure_annex_k());
                } else {
                    assert!(ed_parsed.all_dht_annex_k_default() && ed_parsed.dht_tables.len() == 2);
                }
                stmt.verify_published(
                    ProofMode::default(),
                    &pub_v.digest,
                    &edited,
                    &EditProof::Clear(proof),
                )
                .unwrap();
            }
        }
    }

    flock_core::scratch::clear();
}

#[test]
fn dri_and_custom_dht_forgeries_rejected() {
    let _slot = crate::common::test_slot();
    use circuits_entropy::compact::TOK_INACTIVE_SYM;

    // Build a 32x16 4:4:4 (`8` MCUs) JPEG with `DRI = 2` (`3` interior restarts `RST0..RST2` at
    // MCU boundaries `2, 4, 6`) and `min_len = 1` custom `DHT` (`tok_batch_words = 15`):
    // - Y (`comp = 0`): omits DC `11`
    // - Cb (`comp = 1`): 1-bit `DC = [0]`, `AC = [0x00 (1b), 0x01 (2b)]`
    // - Cr (`comp = 2`): 1-bit `DC = [0]`, 1-bit `AC = [0x00]`
    let mut y_dc_bits = [0u8; 16];
    y_dc_bits[1] = 1; // sym 0 -> 2b
    y_dc_bits[2] = 2; // sym 1, 2 -> 3b
    y_dc_bits[3] = 7; // sym 3..=9 -> 4b
    y_dc_bits[4] = 1; // sym 10 -> 5b (omits 11)
    let y_dc_vals = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

    let mut bits1 = [0u8; 16];
    bits1[0] = 1;
    let mut cb_ac_bits = [0u8; 16];
    cb_ac_bits[0] = 1; // 0x00 -> 1b ("0")
    cb_ac_bits[1] = 1; // 0x01 -> 2b ("10") + 1b amp = 3b

    let mut file = vec![0xFF, 0xD8, 0xFF, DRI, 0x00, 0x04, 0x00, 0x02];
    for (id, val) in [(0u8, 4u8), (1u8, 4u8)] {
        file.extend([0xFF, DQT, 0x00, 67, id]);
        file.extend([val; 64]);
    }
    file.extend([0xFF, SOF0, 0x00, 17, 8, 0, 16, 0, 32, 3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
    push_dht_seg(&mut file, 0x00, &y_dc_bits, &y_dc_vals);
    push_dht_seg(&mut file, 0x01, &bits1, &[0]);
    push_dht_seg(&mut file, 0x02, &bits1, &[0]);
    push_dht_seg(&mut file, 0x10, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS);
    push_dht_seg(&mut file, 0x11, &cb_ac_bits, &[0x00, 0x01]);
    push_dht_seg(&mut file, 0x12, &bits1, &[0x00]);
    file.extend([0xFF, SOS, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x22, 0x00, 0x3F, 0x00]);

    let mut skel = file.clone();
    skel.extend([0xFF, 0xD9]);
    let parsed = parse_jpeg(&skel).unwrap();
    let mut blocks = vec![[0i16; 64]; 8 * 3];
    blocks[0][0] = 3; // MCU 0 Y: DC sym=2 (`5`b) + EOB (`4`b) = 9b
    blocks[1][1] = 1; // MCU 0 Cb: DC sym=0 (`1`b) + AC `0x01` (`3`b) + EOB (`1`b) = 5b
    // MCU 0 Cr: DC `1`b + EOB `1`b = 2b -> MCU 0 total = 16b;
    // MCU 1 Y: DC diff=-3 (`5`b) + EOB (`4`b) = 9b, Cb = 2b, Cr = 2b -> MCU 1 total = 13b;
    // End of interval 0 (before `RST0`): `16 + 13 = 29` bits (`pad_0 = 3` `1`-bits to 32b!).
    let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
    assert_eq!(enc.restart_byte_offsets.len(), 3);
    file.extend(restuff_ecs(&enc.bytes, &enc.restart_byte_offsets));
    file.extend([0xFF, 0xD9]);

    let edit = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });
    let (stmt, pub_v, proof) = prove_edit(&file, &[], edit).expect("honest DRI + custom DHT proof");
    let (_, circuit) = stmt.setup().unwrap();
    assert_eq!(circuit.layout.tok_batch_words, 15);
    assert_eq!(circuit.layout.expected_restarts(), 3);
    let wit = Witness::new(&file, &circuit.layout).unwrap();
    let seg = circuit.public_segment(&pub_v.digest, &pub_v.blocks).unwrap();
    let cw = circuit.run(&wit);
    let honest_rows = circuit.slot_rows(&cw);
    circuit.verify_segment(&seg, &proof).expect("honest proof verifies");

    let tok_in_bits = circuit.layout.tok_in_bits;
    let tok_in0_idx = circuit.input_index(Kind::Token, "tok_in0");
    let (tok_slot, _) = circuit.locate(Kind::Token, 0);
    let tok_dri_cg = verbatim_jpeg::gates::compile_jpeg_gate(
        verbatim_jpeg::gates::GateKey::TokenRowDri {
            tables: circuit.layout.tables.clone(),
        },
        circuit.nu,
        true,
    );

    let set_tok_bit = |rows: &mut [SlotRows], slot_t: usize, bit_off: usize, val: bool| {
        let bit_at = slot_t * tok_in_bits + bit_off;
        let w_idx = tok_in0_idx + bit_at / 128;
        let b_idx = bit_at % 128;
        let SlotRows::Bool(v) = &mut rows[tok_slot] else { unreachable!() };
        let mut word = u128_of(v[0][w_idx]);
        if val {
            word |= 1u128 << b_idx;
        } else {
            word &= !(1u128 << b_idx);
        }
        v[0][w_idx] = f128(word);
    };
    let set_tok_u8 = |rows: &mut [SlotRows], slot_t: usize, base_off: usize, width: usize, val: u8| {
        for u in 0..width {
            set_tok_bit(rows, slot_t, base_off + u, ((val >> u) & 1) == 1);
        }
    };

    // 1. Omitted DC category `11` forged on `TokenRowDri` slot 0: rejected by `eval_walk` and
    //    `prove_rows` / `verify_segment`!
    {
        let mut rows = honest_rows.clone();
        set_tok_bit(&mut rows, 0, TOK_IN_IS_DC, true);
        set_tok_u8(&mut rows, 0, TOK_IN_COMP, 2, 0);
        set_tok_u8(&mut rows, 0, TOK_IN_SYM, 8, 11);
        let SlotRows::Bool(v) = &rows[tok_slot] else { unreachable!() };
        let inp: Vec<F128> = (0..1 + circuit.layout.tok_batch_words).map(|i| v[0][i]).collect();
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                tok_dri_cg.gate.eval_walk(&inp, &mut Vec::new());
            }))
            .is_err(),
            "TokenRowDri WalkPlan accepted omitted DC category 11"
        );
        let outcome = catch_unwind(AssertUnwindSafe(|| circuit.prove_rows(&rows, &seg)));
        if let Ok(forged) = outcome {
            assert!(circuit.verify_segment(&seg, &forged).is_err());
        }
    }

    // 2. Normal 1-bit token slot forged into a `comp = 3` restart-alignment slot (and vice versa:
    //    `RST0` alignment slot forged into a normal `comp = 1` 1-bit token slot): local
    //    `TokenRowDri` R1CS holds after re-evaluation, and `BitBus` (`SCAN_CHANNEL` /
    //    `RST_ALIGN_CHANNEL` / `TOKEN_CHANNEL`) rejects!
    //    In MCU 0..2:
    //    - MCU 0 emits 7 tokens: Y(2) + Cb(3: DC, 0x01, EOB) + Cr(2) = slots 0..7
    //    - MCU 1 emits 6 tokens: Y(2) + Cb(2) + Cr(2) = slots 7..13
    //    - `RST0` alignment slot is slot 13 (`comp = 3, is_dc = false, sym = TOK_INACTIVE_SYM`)!
    {
        // (a) Forge normal 1-bit Cr EOB at slot 6 (`comp=2, is_dc=false, sym=0x00`) into `comp=3`:
        let mut rows_a = honest_rows.clone();
        set_tok_bit(&mut rows_a, 6, TOK_IN_IS_DC, false);
        set_tok_u8(&mut rows_a, 6, TOK_IN_COMP, 2, 3);
        set_tok_u8(&mut rows_a, 6, TOK_IN_SYM, 8, TOK_INACTIVE_SYM);
        {
            let SlotRows::Bool(v) = &mut rows_a[tok_slot] else { unreachable!() };
            let inp: Vec<F128> = (0..1 + circuit.layout.tok_batch_words).map(|i| v[0][i]).collect();
            v[0] = tok_dri_cg.gate.eval(&inp, &(), &mut Vec::new());
        }
        let outcome_a = catch_unwind(AssertUnwindSafe(|| circuit.prove_rows(&rows_a, &seg)));
        if let Ok(forged_a) = outcome_a {
            assert!(
                circuit.verify_segment(&seg, &forged_a).is_err(),
                "verifier accepted normal token forged as DRI restart-alignment slot"
            );
        }

        // (b) Forge `RST0` alignment slot 13 (`comp=3`) into a normal `comp=1` 1-bit EOB (`0x00`):
        let mut rows_b = honest_rows.clone();
        set_tok_bit(&mut rows_b, 13, TOK_IN_IS_DC, false);
        set_tok_u8(&mut rows_b, 13, TOK_IN_COMP, 2, 1);
        set_tok_u8(&mut rows_b, 13, TOK_IN_SYM, 8, 0x00);
        {
            let SlotRows::Bool(v) = &mut rows_b[tok_slot] else { unreachable!() };
            let inp: Vec<F128> = (0..1 + circuit.layout.tok_batch_words).map(|i| v[0][i]).collect();
            v[0] = tok_dri_cg.gate.eval(&inp, &(), &mut Vec::new());
        }
        let outcome_b = catch_unwind(AssertUnwindSafe(|| circuit.prove_rows(&rows_b, &seg)));
        if let Ok(forged_b) = outcome_b {
            assert!(
                circuit.verify_segment(&seg, &forged_b).is_err(),
                "verifier accepted DRI restart-alignment slot forged as normal 1-bit token"
            );
        }
    }

    // 3. `min_len = 1` window edge `p = 1` forgery inside `TokenRowDri` (slot 3 = MCU 0 Cb AC
    //    `0x01`, `len = 3` ending at bit `9 + 1 + 3 = 13`, so `p = 1` is stream bit `11`):
    {
        let mut rows = honest_rows.clone();
        let bit_at = 3 * tok_in_bits + TOK_IN_PAD; // `p = 1` -> `pad_in[0]`
        {
            let SlotRows::Bool(v) = &mut rows[tok_slot] else { unreachable!() };
            let w_idx = tok_in0_idx + bit_at / 128;
            v[0][w_idx] = f128(u128_of(v[0][w_idx]) ^ (1u128 << (bit_at % 128)));
            let inp: Vec<F128> = (0..1 + circuit.layout.tok_batch_words).map(|i| v[0][i]).collect();
            v[0] = tok_dri_cg.gate.eval(&inp, &(), &mut Vec::new());
        }
        let cur_idx = circuit.input_index(Kind::Stream, "cur");
        let prev_idx = circuit.input_index(Kind::Stream, "prev");
        let (stream_slot, _) = circuit.locate(Kind::Stream, 0);
        {
            let stream_cg = verbatim_jpeg::gates::compile_jpeg_gate(
                verbatim_jpeg::gates::GateKey::Stream,
                circuit.nu,
                true,
            );
            let SlotRows::Bool(sv) = &mut rows[stream_slot] else { unreachable!() };
            let mut s0_in: Vec<F128> = (0..4).map(|i| sv[0][i]).collect();
            s0_in[cur_idx] = f128(u128_of(s0_in[cur_idx]) ^ (1u128 << 11));
            sv[0] = stream_cg.gate.eval(&s0_in, &(), &mut Vec::new());
            if sv.len() > 1 {
                let mut s1_in: Vec<F128> = (0..4).map(|i| sv[1][i]).collect();
                s1_in[prev_idx] = f128(u128_of(s1_in[prev_idx]) ^ (1u128 << 11));
                sv[1] = stream_cg.gate.eval(&s1_in, &(), &mut Vec::new());
            }
        }
        let forged = circuit.prove_rows(&rows, &seg);
        assert!(
            circuit.verify_segment(&seg, &forged).is_err(),
            "TokenRowDri accepted p=1 stream + pad_in bit flip on 3-bit token"
        );
    }

    // 4. Corrupted `0` restart-padding bit before `RST0` (`29` bits in interval 0 -> `3` `1`-bits
    //    at bits `29..32`): flipping the LSB of `Restart` row 0's `win` must be rejected!
    {
        let mut rows = honest_rows;
        let win_idx = circuit.input_index(Kind::Restart, "win");
        let (rst_slot, _) = circuit.locate(Kind::Restart, 0);
        let rst_cg = verbatim_jpeg::gates::compile_jpeg_gate(
            verbatim_jpeg::gates::GateKey::Restart,
            circuit.nu,
            true,
        );
        let SlotRows::Bool(rv) = &mut rows[rst_slot] else { unreachable!() };
        let mut r_in: Vec<F128> = (0..4).map(|i| rv[0][i]).collect();
        r_in[win_idx] = f128(u128_of(r_in[win_idx]) ^ 1);
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                rst_cg.gate.eval_walk(&r_in, &mut Vec::new());
            }))
            .is_err(),
            "Restart WalkPlan accepted 0 padding bit before RST0 on custom-DHT scan"
        );
        rv[0][win_idx] = r_in[win_idx];
        let outcome = catch_unwind(AssertUnwindSafe(|| circuit.prove_rows(&rows, &seg)));
        if let Ok(forged) = outcome {
            assert!(circuit.verify_segment(&seg, &forged).is_err());
        }
    }

    flock_core::scratch::clear();
}
