//! End-to-end completeness and soundness tests for baseline JPEGs with `DRI` (`0xFFDD`) and
//! `RST0..RST7` (`0xFFD0..0xFFD7`) restart markers across all three corpus sampling factors
//! (`4:2:0`, `4:2:2`, `4:4:4`), clear and zero-knowledge modes, coefficient and pixel-domain
//! edits, `c2pa.hash.boxes`, and adversarial witness/row mutations.

use std::panic::{AssertUnwindSafe, catch_unwind};

use jpeg_ref::RgbImage;
use jpeg_ref::encode::encode_rgb_blocks;
use jpeg_ref::entropy::{EncodeTables, decode_ecs, encode_tokens, restuff_ecs};
use jpeg_ref::parse::{
    ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
    ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
    ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS, Sampling, parse_jpeg,
};
use verbatim_jpeg::circuit::{Kind, SlotRows};
use verbatim_jpeg::layout::{APP11, DRI, SOS};
use verbatim_jpeg::{
    CropRect, Edit, EditProof, EditPublic, EditStatement, ProofMode, PublicHeader, Witness,
    plan_circuit, prove_edit, prove_edit_boxes_mode, prove_edit_zk,
};
use crate::common::{reference_digest};

/// Build a deterministic `jpeg-ref` baseline JPEG with Annex K tables, optional `DRI` segment
/// (`Some(ri)` emits `FF DD 00 04 ri`; `None` omits `DRI`), optional `APP11` manifest segment,
/// optional trailing `RST(K mod 8)` right before `EOI`, and at least one `0xFF 0x00` stuffed byte
/// in the ECS when `require_stuffing` is true.
fn build_dri_jpeg(
    w: u16,
    h: u16,
    sampling: Sampling,
    dri: Option<u16>,
    trailing_rst: bool,
    app11_body_len: usize,
    trailing_bytes: usize,
    require_stuffing: bool,
) -> (Vec<u8>, Vec<(usize, usize)>) {
    let y_hv = match sampling {
        Sampling::Yuv420 => 0x22u8,
        Sampling::Yuv422 => 0x21u8,
        Sampling::Yuv444 => 0x11u8,
        Sampling::Grayscale => panic!("expected 3-component YCbCr sampling"),
    };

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
    for (id, val) in [(0u8, 6u8), (1u8, 8u8)] {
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
    let parsed = parse_jpeg(&skel).expect("parse header skeleton");
    let tables = EncodeTables::from_parsed(&parsed);
    let y_dqt = [6u16; 64];
    let c_dqt = [8u16; 64];

    for seed in 0..64u64 {
        let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ seed.wrapping_mul(0x517C_C1B7_2722_0A95);
        let mut data = Vec::with_capacity(w as usize * h as usize * 3);
        for y in 0..h as usize {
            for x in 0..w as usize {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let noise = ((state >> 8) % 101) as i32 - 50;
                let stripe = if (x + y) % 9 == 0 { 85 } else { 0 };
                let base = [
                    ((x * 11 + y * 5) % 256) as i32,
                    ((x * x + y * 7) % 256) as i32,
                    ((y * 13 + x * 3) % 256) as i32,
                ];
                for c in base {
                    data.push((c + noise + stripe).clamp(0, 255) as u8);
                }
            }
        }
        let img = RgbImage { width: w as u32, height: h as u32, data };
        let blocks = encode_rgb_blocks(&img, sampling, &y_dqt, &c_dqt);
        let enc = encode_tokens(&blocks, &tables).expect("encode_tokens");
        let mut rst_offs = enc.restart_byte_offsets.clone();
        if trailing_rst {
            rst_offs.push(enc.bytes.len());
        }
        let ecs = restuff_ecs(&enc.bytes, &rst_offs);
        let has_stuffed = ecs.windows(2).any(|win| win == [0xFF, 0x00]);
        let has_padded_rst = enc.restart_byte_offsets.is_empty() || !enc.active_bits.is_multiple_of(8);
        if (!require_stuffing || has_stuffed) && has_padded_rst {
            let mut file = hdr;
            file.extend(ecs);
            file.extend([0xFF, 0xD9]);
            file.extend((0..trailing_bytes).map(|i| ((i * 37 + 19) & 0xFF) as u8));
            return (file, exclusions);
        }
    }
    panic!("failed to synthesize {sampling:?} {w}x{h} DRI={dri:?} JPEG with stuffed 0xFF00");
}

fn assert_prove_and_verify_both_modes(
    file: &[u8],
    excl: &[(usize, usize)],
    edit: Edit,
    check_zk: bool,
) {
    let (stmt, public, clear_proof) = prove_edit(file, excl, edit.clone()).expect("clear prove");
    assert_eq!(public.digest, reference_digest(file, excl));

    let (params, layout) = stmt.prepare(ProofMode::default()).expect("prepare clear");
    let planned_clear = plan_circuit(&layout, stmt.nu, ProofMode::default()).expect("plan clear");
    let (_, clear_circuit) = stmt.setup().expect("clear setup");
    let rep_clear = clear_circuit.report();
    assert_eq!(planned_clear.nu, rep_clear.nu);
    assert_eq!(planned_clear.m_bool, rep_clear.m_bool);
    assert_eq!(planned_clear.dense_m, rep_clear.dense_m);

    let edited = clear_circuit
        .layout
        .plan
        .write_jpeg(&params, &public.blocks)
        .expect("write edited JPEG");
    // Published edited JPEG must be a canonical no-DRI baseline JPEG.
    let parsed_edited = parse_jpeg(&edited).expect("parse edited JPEG");
    assert_eq!(parsed_edited.restart_interval, 0, "edited output JPEG must omit DRI");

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
        let (_, zk_circuit) = zk_stmt.setup_verifier_mode(ProofMode::ZeroKnowledge).expect("zk verifier setup");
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
fn dri_positive_all_three_sampling_factors_edits_zk_and_boxes() {
    let _slot = crate::common::test_slot();
    // 1. 4:2:0 (`64x48`, 12 MCUs): `Ri = 1` (`11` interior restarts cycling `RST0..RST7, RST0..RST2`)
    //    and `Ri = 2` with trailing `RST5` (`M % Ri == 0`, Sony/CBC pattern).
    let (jpg_420_ri1, excl_420) =
        build_dri_jpeg(64, 48, Sampling::Yuv420, Some(1), false, 60, 24, true);
    assert_prove_and_verify_both_modes(
        &jpg_420_ri1,
        &excl_420,
        Edit::crop(CropRect { x: 16, y: 16, w: 32, h: 32 }),
        true,
    );
    assert_prove_and_verify_both_modes(&jpg_420_ri1, &excl_420, Edit::grayscale(), false);
    assert_prove_and_verify_both_modes(
        &jpg_420_ri1,
        &excl_420,
        Edit::redact(vec![CropRect { x: 16, y: 0, w: 32, h: 32 }]),
        false,
    );
    // Pixel-domain `--resize 2` on 4:2:0 with `DRI`: exercises `build_resize` predictor resets!
    assert_prove_and_verify_both_modes(&jpg_420_ri1, &excl_420, Edit::resize(2), false);

    let (jpg_420_trail, excl_420_tr) =
        build_dri_jpeg(64, 48, Sampling::Yuv420, Some(2), true, 48, 0, true);
    assert_prove_and_verify_both_modes(
        &jpg_420_trail,
        &excl_420_tr,
        Edit::crop(CropRect { x: 0, y: 0, w: 32, h: 32 }),
        false,
    );

    // 2. 4:2:2 (`64x32`, 16 MCUs): `Ri = 3` (`5` interior restarts, `16 % 3 != 0`).
    let (jpg_422, excl_422) =
        build_dri_jpeg(64, 32, Sampling::Yuv422, Some(3), false, 52, 19, true);
    assert_prove_and_verify_both_modes(
        &jpg_422,
        &excl_422,
        Edit::crop(CropRect { x: 16, y: 8, w: 32, h: 16 }),
        false,
    );

    // 3. 4:4:4 (`40x32`, 20 MCUs): `Ri = 2` (`9` interior restarts + trailing `RST1`), plus
    //    per-segment `c2pa.hash.boxes` (standalone `SOI`, `DRI`, `DQT`s, `SOF0`, `DHT`s,
    //    standalone `SOS`, standalone `EOI`).
    let (jpg_444, excl_444) =
        build_dri_jpeg(40, 32, Sampling::Yuv444, Some(2), true, 44, 0, true);
    assert_prove_and_verify_both_modes(
        &jpg_444,
        &excl_444,
        Edit::crop(CropRect { x: 8, y: 8, w: 24, h: 16 }),
        false,
    );

    let hdr_444 = PublicHeader::from_file_covered(&jpg_444, &excl_444, Some(jpg_444.len())).unwrap();
    let mut per_boxes = vec![(0, 2)];
    for seg in &hdr_444.segments {
        if seg.marker == APP11 {
            continue;
        }
        if seg.marker == SOS {
            per_boxes.push((seg.offset, hdr_444.eoi - seg.offset));
        } else {
            per_boxes.push((seg.offset, seg.end() - seg.offset));
        }
    }
    per_boxes.push((hdr_444.eoi, 2));
    let crop_444 = Edit::crop(CropRect { x: 8, y: 8, w: 16, h: 16 });
    let (b_stmt, b_pub, b_proof) = prove_edit_boxes_mode(
        &jpg_444,
        &excl_444,
        Some(jpg_444.len()),
        &per_boxes,
        crop_444,
        ProofMode::ZeroKnowledge,
    )
    .expect("prove_edit_boxes_mode ZK on 4:4:4 DRI");
    let (b_params, b_circ) = b_stmt.setup_verifier_mode(ProofMode::ZeroKnowledge).unwrap();
    let b_edited = b_circ.layout.plan.write_jpeg(&b_params, &b_pub.blocks).unwrap();
    b_stmt
        .verify_published_boxes(ProofMode::ZeroKnowledge, &b_pub.box_digests, &b_edited, &b_proof)
        .expect("verify_published_boxes ZK on 4:4:4 DRI");
    flock_core::scratch::clear();

    // 4. Boundary DRI cases: `Ri = 0` (restart disabled), `Ri = 12 == M` (with & without trailing RST0),
    //    and `Ri = 32 > M` (`0` restarts).
    for (ri, tr) in [(0u16, false), (12, false), (12, true), (32, false)] {
        let (jpg_edge, excl_edge) =
            build_dri_jpeg(64, 48, Sampling::Yuv420, Some(ri), tr, 0, 0, false);
        assert_prove_and_verify_both_modes(
            &jpg_edge,
            &excl_edge,
            Edit::crop(CropRect { x: 0, y: 0, w: 32, h: 32 }),
            false,
        );
    }
}

#[test]
fn dri_resize_jpeg_roundtrip_matches_published_and_verifies() {
    let _slot = crate::common::test_slot();
    // 1. Single-DRI 4:2:0 source (`Ri = 1`, 12 MCUs -> resized `32x24`, 4 MCUs, where the old
    //    unscaled `DRI = 1` emitted 3 RST markers in `jpeg_ref::resize::resize_jpeg`).
    let (jpg_ri1, excl_ri1) =
        build_dri_jpeg(64, 48, Sampling::Yuv420, Some(1), false, 60, 24, true);
    let ref_resized = jpeg_ref::resize::resize_jpeg(&jpg_ri1, 2).expect("resize_jpeg on DRI source");
    let parsed_ref = parse_jpeg(&ref_resized).expect("parse resize_jpeg output");
    assert_eq!(parsed_ref.restart_interval, 0, "resize_jpeg must emit canonical no-DRI output");

    let (stmt, public, clear_proof) =
        prove_edit(&jpg_ri1, &excl_ri1, Edit::resize(2)).expect("clear prove resize on DRI source");
    let (params, clear_circ) = stmt.setup().expect("clear setup");
    let published = clear_circ
        .layout
        .plan
        .write_jpeg(&params, &public.blocks)
        .expect("plan write_jpeg");
    assert_eq!(ref_resized, published, "resize_jpeg output must match plan.write_jpeg byte-for-byte");
    clear_circ
        .layout
        .plan
        .check_file(&ref_resized, &params, &public.blocks)
        .expect("check_file must accept resize_jpeg output");
    stmt.verify_published(
        ProofMode::default(),
        &public.digest,
        &ref_resized,
        &EditProof::Clear(clear_proof),
    )
    .expect("verify_published Clear must accept resize_jpeg output");

    let (zk_stmt, zk_pub, zk_proof) =
        prove_edit_zk(&jpg_ri1, &excl_ri1, Edit::resize(2)).expect("zk prove resize on DRI source");
    zk_stmt
        .verify_published(
            ProofMode::ZeroKnowledge,
            &zk_pub.digest,
            &ref_resized,
            &EditProof::Zk(zk_proof),
        )
        .expect("verify_published ZK must accept resize_jpeg output");

    // 2. Multi-DRI source header (`DRI = 5` followed by `DRI = 2`, trailing RST enabled): both
    //    `DRI` segments must be stripped identically by `resize_jpeg` and `plan.write_jpeg`.
    let (jpg_ri2, _) = build_dri_jpeg(64, 48, Sampling::Yuv420, Some(2), true, 0, 0, true);
    let mut multi_dri = vec![0xFF, 0xD8, 0xFF, DRI, 0x00, 0x04, 0x00, 0x05];
    multi_dri.extend_from_slice(&jpg_ri2[2..]);
    let ref_multi = jpeg_ref::resize::resize_jpeg(&multi_dri, 2).expect("resize_jpeg on multi-DRI");
    let (m_stmt, m_pub, m_proof) =
        prove_edit(&multi_dri, &[], Edit::resize(2)).expect("prove resize on multi-DRI");
    let (m_params, m_circ) = m_stmt.setup().unwrap();
    assert_eq!(ref_multi, m_circ.layout.plan.write_jpeg(&m_params, &m_pub.blocks).unwrap());
    m_stmt
        .verify_published(
            ProofMode::default(),
            &m_pub.digest,
            &ref_multi,
            &EditProof::Clear(m_proof),
        )
        .expect("verify_published must accept resize_jpeg output on multi-DRI source");
    flock_core::scratch::clear();
}

#[test]
fn dri_negatives_missing_misplaced_wrong_k_no_reset_and_bad_padding() {
    let _slot = crate::common::test_slot();
    let (base_jpg, _) = build_dri_jpeg(48, 32, Sampling::Yuv420, Some(1), false, 0, 0, true);
    let crop = Edit::crop(CropRect { x: 16, y: 16, w: 32, h: 16 });

    let (stmt, honest_pub, honest_proof) =
        prove_edit(&base_jpg, &[], crop.clone()).expect("honest DRI prove");
    let (_, circuit) = stmt.setup().expect("setup");
    stmt.verify(&honest_pub, &honest_proof).expect("honest DRI verify");
    let honest_wit = Witness::new(&base_jpg, &circuit.layout).expect("honest witness");

    let parsed = parse_jpeg(&base_jpg).unwrap();
    let decoded = decode_ecs(&base_jpg, &parsed).unwrap();
    let orig_rst_offs: Vec<usize> = decoded.destuffed.restart_markers.iter().map(|&(o, _)| o).collect();
    assert_eq!(orig_rst_offs.len(), 5, "48x32 4:2:0 Ri=1 has 6 MCUs and 5 interior restarts");

    let repack_ecs = |destuffed: &[u8], rst_markers: &[(usize, u8)]| -> Vec<u8> {
        let mut out = base_jpg[..parsed.ecs_range.start].to_vec();
        let mut r_idx = 0usize;
        for (pos, &b) in destuffed.iter().enumerate() {
            while r_idx < rst_markers.len() && rst_markers[r_idx].0 == pos {
                out.push(0xFF);
                out.push(rst_markers[r_idx].1);
                r_idx += 1;
            }
            out.push(b);
            if b == 0xFF {
                out.push(0x00);
            }
        }
        while r_idx < rst_markers.len() && rst_markers[r_idx].0 == destuffed.len() {
            out.push(0xFF);
            out.push(rst_markers[r_idx].1);
            r_idx += 1;
        }
        out.extend_from_slice(&[0xFF, 0xD9]);
        out
    };

    // -----------------------------------------------------------------------
    // 1. Missing RST marker (drop last interior RST4, or drop middle RST2).
    // -----------------------------------------------------------------------
    {
        let mut fewer = decoded.destuffed.restart_markers.clone();
        fewer.pop();
        let bad_missing = repack_ecs(&decoded.destuffed.bytes, &fewer);
        assert!(prove_edit(&bad_missing, &[], crop.clone()).is_err(), "missing RST4 must be rejected");

        // Extra trailing RST when `M % Ri != 0` (`6 % 4 == 2 != 0`): rejected!
        let (bad_tr_jpg, _) = build_dri_jpeg(48, 32, Sampling::Yuv420, Some(4), true, 0, 0, false);
        assert!(
            prove_edit(&bad_tr_jpg, &[], crop.clone()).is_err(),
            "trailing RST when M % Ri != 0 must be rejected"
        );
    }

    // -----------------------------------------------------------------------
    // 2. Misplaced RST marker (shift `RST0` by +1 destuffed byte on identical stream,
    //    AND forge witness `restart_fin[0]` / `TokenRowDri` against the circuit).
    // -----------------------------------------------------------------------
    {
        let mut shifted = decoded.destuffed.restart_markers.clone();
        shifted[0].0 += 1;
        let bad_misplaced = repack_ecs(&decoded.destuffed.bytes, &shifted);
        assert!(
            prove_edit(&bad_misplaced, &[], crop.clone()).is_err(),
            "misplaced RST0 (+1 byte) must be rejected"
        );

        // Direct witness forgery: claim `d_0 + 1` in `restart_fin[0]` -> `Restart` R1CS panics in `run`.
        let mut bad_wit = honest_wit.clone();
        bad_wit.restart_fin[0] += 1u128 << circuits_entropy::stream::RST_FIN_D;
        assert!(
            catch_unwind(AssertUnwindSafe(|| circuit.run(&bad_wit))).is_err(),
            "forged restart_fin d_0 + 1 must fail Restart R1CS"
        );
    }

    // -----------------------------------------------------------------------
    // 3. Wrong `k mod 8` (`RST1` `0xFFD1` changed to `0xFFD2` or `0xFFD0`).
    // -----------------------------------------------------------------------
    {
        for wrong_marker in [0xD0u8, 0xD2u8, 0xD7u8] {
            let mut wrong_k = decoded.destuffed.restart_markers.clone();
            wrong_k[1].1 = wrong_marker;
            let bad_k_jpg = repack_ecs(&decoded.destuffed.bytes, &wrong_k);
            assert!(
                prove_edit(&bad_k_jpg, &[], crop.clone()).is_err(),
                "wrong RST1 marker 0xFF{wrong_marker:02X} must be rejected"
            );
        }
    }

    // -----------------------------------------------------------------------
    // 4. Omitted DC predictor reset at interval boundary (`MCU 1`):
    //    Construct `SlotRows` where `McuScan[1]` receives non-zero incoming predictor `pred_Y = 1`
    //    instead of `0`; `BooleanGate::pack_into` derives a 100% locally-valid `McuScan` witness
    //    row from those inputs, and the verifier MUST reject via Flock's wiring check (`state_in`
    //    wired to fixed `zero`)!
    // -----------------------------------------------------------------------
    {
        let w = circuit.run(&honest_wit);
        let mut rows = circuit.slot_rows(&w);
        let state_in_idx = circuit.input_index(Kind::Mcu, "state_in");
        let (mcu_slot, mcu1_row) = circuit.locate(Kind::Mcu, 1);
        if let SlotRows::Bool(ref mut v) = rows[mcu_slot] {
            v[mcu1_row][state_in_idx] = flock_field::F128::new(1u64 << 28, 0);
        } else {
            unreachable!();
        }
        let seg = circuit
            .public_segment(&honest_pub.digest, &honest_pub.blocks)
            .unwrap();
        let forged_proof = circuit.prove_rows(&rows, &seg);
        assert!(
            circuit.verify_segment(&seg, &forged_proof).is_err(),
            "omitted DC predictor reset at MCU 1 satisfying local R1CS MUST be rejected by verifier!"
        );
    }

    // -----------------------------------------------------------------------
    // 5. Bad padding (`0`-bit instead of `1`-bit before `RSTk`):
    //    (a) File with a `0` padding bit before `RSTk` is rejected by `prove_edit`.
    //    (b) Forged witness keeping `restart_win[k]` all-1s (satisfying `Restart` local R1CS!)
    //        on the `0`-padded file is rejected by the verifier via `BitBus` (`TOKEN_CHANNEL`)!
    // -----------------------------------------------------------------------
    {
        let k_pad = (0..orig_rst_offs.len())
            .find(|&k| (honest_wit.restart_fin[k] & 7) != 0)
            .expect("at least one restart interval has pad_k > 0");
        let d_k = orig_rst_offs[k_pad];
        let mut bad_destuffed = decoded.destuffed.bytes.clone();
        bad_destuffed[d_k - 1] ^= 0x01; // flip last padding bit in byte `d_k - 1` from 1 to 0!
        let bad_pad_jpg = repack_ecs(&bad_destuffed, &decoded.destuffed.restart_markers);

        // (a) Honest prover rejects bad padding bit.
        assert!(
            prove_edit(&bad_pad_jpg, &[], crop.clone()).is_err(),
            "0-bit padding before RST{k_pad} must be rejected by prover"
        );

        // (b) Cheating prover builds circuit for `bad_pad_jpg`'s header + SHA-256 chain, supplies
        //     the `0`-padded stream to `Sha`/`StuffDri`/`Stream` (so SHA-256 + `BYTE_CHANNEL` hold!),
        //     and lies in `restart_win[k_pad] |= 1` so `Restart` R1CS ALSO holds!
        let bad_hdr = PublicHeader::from_file(&bad_pad_jpg, &[]).unwrap();
        let bad_stmt = EditStatement { header: bad_hdr, edit: crop, nu: stmt.nu };
        let (_, bad_circ) = bad_stmt.setup().unwrap();
        let mut forged_wit = honest_wit.clone();
        forged_wit.hashed = bad_circ.layout.coverage.hashed_bytes(&bad_pad_jpg);
        let (h_in, bad_digest) = verbatim_jpeg::witness::sha_chain(&forged_wit.hashed);
        forged_wit.h_in = h_in;
        forged_wit.digest = bad_digest;
        // Flip bit `8 * d_k - 1` in `forged_wit.cur` to match `bad_destuffed` (so `BYTE_CHANNEL` holds!),
        // while leaving `forged_wit.restart_win[k_pad]` with `1`-bits (so `Restart` R1CS holds!).
        let bit_pos = 8 * d_k - 1;
        forged_wit.cur[bit_pos / 128] ^= 1u128 << (bit_pos % 128);

        let w_forged = bad_circ.run(&forged_wit); // passes 100% of local gate walks!
        let bad_pub = EditPublic {
            digest: bad_digest,
            blocks: honest_pub.blocks.clone(),
        };
        let bad_seg = bad_circ.public_segment(&bad_pub.digest, &bad_pub.blocks).unwrap();
        let forged_pad_proof = bad_circ.prove_witness(&w_forged, &bad_seg);
        assert!(
            bad_circ.verify_segment(&bad_seg, &forged_pad_proof).is_err(),
            "forged 0-bit restart padding satisfying local R1CS MUST be rejected by BitBus!"
        );
    }

    flock_core::scratch::clear();
}

#[test]
fn dri_r1cs_and_bus_layer_negatives() {
    let _slot = crate::common::test_slot();
    use circuits_entropy::compact::{
        SCAN_DELTA_BITS, TOK_BATCH, TOK_BATCH_WORDS, TOK_IN_ACT, TOK_IN_BITS, TOK_IN_COMP,
        TOK_IN_DELTA,
    };
    use circuits_entropy::stream::{RST_FIN_D, TAIL_DRI_WIN_HAS_TR};
    use circuits_entropy::stuffing::{RST_ORD_BITS, ST_RST_CNT, byte_bit};
    use flock_field::F128;

    let f128_u128 = |x: u128| F128::new(x as u64, (x >> 64) as u64);
    let u128_f128 = |x: F128| (x.lo as u128) | ((x.hi as u128) << 64);

    let (base_jpg, _) = build_dri_jpeg(48, 32, Sampling::Yuv420, Some(1), false, 0, 0, true);
    let crop = Edit::crop(CropRect { x: 16, y: 16, w: 32, h: 16 });
    let (stmt, honest_pub, _) = prove_edit(&base_jpg, &[], crop.clone()).expect("honest prove");
    let (_, circuit) = stmt.setup().expect("setup");
    let honest_wit = Witness::new(&base_jpg, &circuit.layout).expect("honest witness");
    let honest_w = circuit.run(&honest_wit);
    let base_rows = circuit.slot_rows(&honest_w);
    let seg = circuit
        .public_segment(&honest_pub.digest, &honest_pub.blocks)
        .expect("public segment");

    // -----------------------------------------------------------------------
    // 1. Tampered `Restart`:
    //    (a) Swap `(fin, win)` between `Restart` rows 0 and 1 while keeping `state_in` untouched:
    //        every `Restart` row satisfies lowered R1CS (`prove_rows` succeeds!), `Restart`
    //        `state_in -> state_out` wire copies hold, and `TOKEN_CHANNEL` multiset is unchanged,
    //        so the verifier rejects specifically via `BitBus` (`RowTag` on `RST_MARKER_CHANNEL`
    //        and `RST_ALIGN_CHANNEL`).
    //    (b) Increment `d_0` in `Restart` row 0's `fin` input in `SlotRows`: `BooleanGate::pack_into`
    //        rejects inside `Restart`'s lowered R1CS walk (`o_end + pad == 8 * d_k`).
    // -----------------------------------------------------------------------
    {
        let fin_idx = circuit.input_index(Kind::Restart, "fin");
        let win_idx = circuit.input_index(Kind::Restart, "win");
        let (s0, r0) = circuit.locate(Kind::Restart, 0);
        let (s1, r1) = circuit.locate(Kind::Restart, 1);
        assert_eq!(s0, s1);

        let mut swapped_rows = base_rows.clone();
        if let SlotRows::Bool(ref mut v) = swapped_rows[s0] {
            assert_ne!(v[r0][fin_idx], v[r1][fin_idx], "d_0 and d_1 must differ");
            let tmp_fin = v[r0][fin_idx];
            let tmp_win = v[r0][win_idx];
            v[r0][fin_idx] = v[r1][fin_idx];
            v[r0][win_idx] = v[r1][win_idx];
            v[r1][fin_idx] = tmp_fin;
            v[r1][win_idx] = tmp_win;
        } else {
            unreachable!();
        }
        let swapped_proof = circuit.prove_rows(&swapped_rows, &seg);
        assert!(
            circuit.verify_segment(&seg, &swapped_proof).is_err(),
            "swapped Restart (fin, win) rows satisfying local R1CS and wiring MUST be rejected by BitBus RowTag!"
        );

        let mut bad_r1cs_rows = base_rows.clone();
        if let SlotRows::Bool(ref mut v) = bad_r1cs_rows[s0] {
            let cur = u128_f128(v[r0][fin_idx]);
            v[r0][fin_idx] = f128_u128(cur + (1u128 << RST_FIN_D));
        }
        assert!(
            catch_unwind(AssertUnwindSafe(|| circuit.prove_rows(&bad_r1cs_rows, &seg))).is_err(),
            "Restart lowered R1CS walk must reject o_end + pad != 8 * d_k"
        );
    }

    // -----------------------------------------------------------------------
    // 2. Tampered `TailDri`:
    //    (a) When `M % Ri != 0` (`6 % 4 == 2 != 0`, `allow_trailing_rst == 0`), setting
    //        `has_trailing_rst = 1` in `Tail` `win` (even while also incrementing `stuff_fin.rst_cnt`
    //        to `K + 1`) is rejected directly by `TailDri`'s lowered R1CS (`~allow_tr & has_tr == 0`).
    //    (b) When `M % Ri == 0` (`12 % 2 == 0`, `allow_trailing_rst == 1`) on a file WITHOUT a
    //        trailing `RST` (`rst_cnt == 5`), forging `has_trailing_rst = 1` in `Tail.win` and
    //        `rst_cnt = 6` in `Tail.stuff_fin` satisfies `TailDri` local R1CS (`prove_rows`
    //        succeeds!) and is rejected by the verifier (`RST_MARKER_CHANNEL` + `stuff_fin` copy).
    // -----------------------------------------------------------------------
    {
        let (jpg_ri4, _) = build_dri_jpeg(48, 32, Sampling::Yuv420, Some(4), false, 0, 0, false);
        let (stmt_ri4, pub_ri4, _) = prove_edit(&jpg_ri4, &[], crop.clone()).unwrap();
        let (_, circ_ri4) = stmt_ri4.setup().unwrap();
        let wit_ri4 = Witness::new(&jpg_ri4, &circ_ri4.layout).unwrap();
        let w_ri4 = circ_ri4.run(&wit_ri4);
        let mut rows_ri4 = circ_ri4.slot_rows(&w_ri4);
        let seg_ri4 = circ_ri4.public_segment(&pub_ri4.digest, &pub_ri4.blocks).unwrap();

        let win_idx = circ_ri4.input_index(Kind::Tail, "win");
        let sfin_idx = circ_ri4.input_index(Kind::Tail, "stuff_fin");
        let (tail_slot, tail_row) = circ_ri4.locate(Kind::Tail, 0);
        if let SlotRows::Bool(ref mut v) = rows_ri4[tail_slot] {
            v[tail_row][win_idx] = f128_u128(u128_f128(v[tail_row][win_idx]) | (1u128 << TAIL_DRI_WIN_HAS_TR));
            let sf = u128_f128(v[tail_row][sfin_idx]);
            let cnt = ((sf >> ST_RST_CNT) & ((1u128 << RST_ORD_BITS) - 1)) + 1;
            let cleared = sf & !(((1u128 << RST_ORD_BITS) - 1) << ST_RST_CNT);
            v[tail_row][sfin_idx] = f128_u128(cleared | (cnt << ST_RST_CNT));
        }
        assert!(
            catch_unwind(AssertUnwindSafe(|| circ_ri4.prove_rows(&rows_ri4, &seg_ri4))).is_err(),
            "TailDri lowered R1CS must reject has_trailing_rst = 1 when M % Ri != 0"
        );

        let (jpg_no_tr, _) = build_dri_jpeg(64, 48, Sampling::Yuv420, Some(2), false, 0, 0, false);
        let (stmt_nt, pub_nt, _) = prove_edit(&jpg_no_tr, &[], crop.clone()).unwrap();
        let (_, circ_nt) = stmt_nt.setup().unwrap();
        let wit_nt = Witness::new(&jpg_no_tr, &circ_nt.layout).unwrap();
        let w_nt = circ_nt.run(&wit_nt);
        let mut rows_nt = circ_nt.slot_rows(&w_nt);
        let seg_nt = circ_nt.public_segment(&pub_nt.digest, &pub_nt.blocks).unwrap();
        let win_idx_nt = circ_nt.input_index(Kind::Tail, "win");
        let sfin_idx_nt = circ_nt.input_index(Kind::Tail, "stuff_fin");
        let (ts_nt, tr_nt) = circ_nt.locate(Kind::Tail, 0);
        if let SlotRows::Bool(ref mut v) = rows_nt[ts_nt] {
            v[tr_nt][win_idx_nt] = f128_u128(u128_f128(v[tr_nt][win_idx_nt]) | (1u128 << TAIL_DRI_WIN_HAS_TR));
            let sf = u128_f128(v[tr_nt][sfin_idx_nt]);
            let cnt = ((sf >> ST_RST_CNT) & ((1u128 << RST_ORD_BITS) - 1)) + 1;
            let cleared = sf & !(((1u128 << RST_ORD_BITS) - 1) << ST_RST_CNT);
            v[tr_nt][sfin_idx_nt] = f128_u128(cleared | (cnt << ST_RST_CNT));
        }
        let forged_nt_proof = circ_nt.prove_rows(&rows_nt, &seg_nt);
        assert!(
            circ_nt.verify_segment(&seg_nt, &forged_nt_proof).is_err(),
            "forged TailDri trailing RST claim when allow_tr == 1 MUST be rejected by verifier!"
        );
    }

    // -----------------------------------------------------------------------
    // 3. Tampered `StuffDri` lowered R1CS:
    //    Flip `0xD1 -> 0xD2` on `RST1` directly inside `Kind::Stuff`'s `msg{w}` input word in
    //    `SlotRows` and confirm `StuffDri`'s lowered Boolean R1CS (`ym_prev ^ stuf ^ rst == 0`)
    //    rejects during `prove_rows`.
    // -----------------------------------------------------------------------
    {
        let ecs = stmt.header.ecs();
        let ecs_h_start = circuit.layout.coverage.to_hashed(ecs.start).unwrap();
        let ecs_h_end = circuit.layout.coverage.to_hashed(ecs.end).unwrap();
        let rst1_h = (ecs_h_start..ecs_h_end - 1)
            .find(|&p| honest_wit.hashed[p] == 0xFF && honest_wit.hashed[p + 1] == 0xD1)
            .expect("find RST1 (0xFF 0xD1) in hashed ECS")
            + 1;
        let blk = rst1_h / 64;
        let byte_in_blk = rst1_h % 64;
        let stuff_j = blk - circuit.layout.stuff_first;
        let (w_idx, _) = byte_bit(byte_in_blk, 0);
        let msg_col = circuit.input_index(Kind::Stuff, &format!("msg{w_idx}"));
        let (stuff_slot, stuff_row) = circuit.locate(Kind::Stuff, stuff_j);

        let mut bad_stuff_rows = base_rows.clone();
        if let SlotRows::Bool(ref mut v) = bad_stuff_rows[stuff_slot] {
            let mut word = u128_f128(v[stuff_row][msg_col]);
            // Flip `0xD1 ^ 0xD2 = 0x03` at bits `u = 0, 1` of `byte_in_blk`.
            for u in 0..2 {
                let (_, bit_pos) = byte_bit(byte_in_blk, u);
                word ^= 1u128 << bit_pos;
            }
            v[stuff_row][msg_col] = f128_u128(word);
        }
        assert!(
            catch_unwind(AssertUnwindSafe(|| circuit.prove_rows(&bad_stuff_rows, &seg))).is_err(),
            "StuffDri lowered R1CS must reject wrong RST1 marker 0xFF 0xD2"
        );
    }

    // -----------------------------------------------------------------------
    // 4. Tampered `TokenRowDri` `rst_act` placement:
    //    Move an `rst_act = 1` (`comp == 3`) slot's scan key from `key_rst(k)` to `key_rst(k) - 1`
    //    by decrementing its 9-bit `delta` by 1 and incrementing the immediately following slot's
    //    `delta` by 1. Every `TokenRowDri` R1CS constraint, `state_out`, `SCAN_CHANNEL` tuple,
    //    `TOKEN_CHANNEL` tuple, and wire copy check across the entire circuit still holds 100%
    //    (`prove_rows` succeeds!), and the verifier MUST reject purely via `RST_ALIGN_CHANNEL`.
    // -----------------------------------------------------------------------
    {
        let tok_word_idxs: [usize; TOK_BATCH_WORDS] =
            std::array::from_fn(|w| circuit.input_index(Kind::Token, &format!("tok_in{w}")));
        let get_bits = |words: &[u128; TOK_BATCH_WORDS], at: usize, n: usize| -> u64 {
            let (w, s) = (at / 128, at % 128);
            let mut v = words[w] >> s;
            if s + n > 128 {
                v |= words[w + 1] << (128 - s);
            }
            (v & ((1u128 << n) - 1)) as u64
        };
        let set_bits = |words: &mut [u128; TOK_BATCH_WORDS], at: usize, n: usize, val: u64| {
            let mask = (1u128 << n) - 1;
            let (w, s) = (at / 128, at % 128);
            words[w] = (words[w] & !(mask << s)) | (((val as u128) & mask) << s);
            if s + n > 128 {
                let rem = s + n - 128;
                let hi_mask = (1u128 << rem) - 1;
                words[w + 1] =
                    (words[w + 1] & !hi_mask) | (((val as u128) & mask) >> (128 - s));
            }
        };

        let mut moved_rows = base_rows.clone();
        let mut mutated = false;
        for batch in 0..circuit.rows(Kind::Token) {
            let (ts, tr) = circuit.locate(Kind::Token, batch);
            let SlotRows::Bool(ref mut v) = moved_rows[ts] else { unreachable!() };
            let mut packed: [u128; TOK_BATCH_WORDS] =
                std::array::from_fn(|w| u128_f128(v[tr][tok_word_idxs[w]]));
            for t in 0..(TOK_BATCH - 1) {
                let base_t = t * TOK_IN_BITS;
                let base_n = (t + 1) * TOK_IN_BITS;
                let act_t = get_bits(&packed, base_t + TOK_IN_ACT, 1);
                let comp_t = get_bits(&packed, base_t + TOK_IN_COMP, 2);
                let act_n = get_bits(&packed, base_n + TOK_IN_ACT, 1);
                if act_t == 1 && comp_t == 3 && act_n == 1 {
                    let delta_t = get_bits(&packed, base_t + TOK_IN_DELTA, SCAN_DELTA_BITS);
                    let delta_n = get_bits(&packed, base_n + TOK_IN_DELTA, SCAN_DELTA_BITS);
                    assert!(delta_t >= 1, "slot_ord <= 383 guarantees delta_t >= 127 >= 1");
                    set_bits(&mut packed, base_t + TOK_IN_DELTA, SCAN_DELTA_BITS, delta_t - 1);
                    set_bits(&mut packed, base_n + TOK_IN_DELTA, SCAN_DELTA_BITS, delta_n + 1);
                    for w in 0..TOK_BATCH_WORDS {
                        v[tr][tok_word_idxs[w]] = f128_u128(packed[w]);
                    }
                    mutated = true;
                    break;
                }
            }
            if mutated {
                break;
            }
        }
        assert!(mutated, "must locate an interior rst_act = 1 slot with a following active slot");
        let moved_proof = circuit.prove_rows(&moved_rows, &seg);
        assert!(
            circuit.verify_segment(&seg, &moved_proof).is_err(),
            "misplaced TokenRowDri rst_act key satisfying local R1CS and wiring MUST be rejected by RST_ALIGN_CHANNEL!"
        );
    }

    // -----------------------------------------------------------------------
    // 5. Missing DC predictor reset in `build_resize` (`Edit::resize(2)`):
    //    Supply non-zero incoming predictor `pred_Y = 1` to `McuScan[1]` (`m = 1 == Ri`) in an
    //    `Edit::resize(2)` circuit (`McuScan` local R1CS holds, `prove_rows` succeeds!) and
    //    confirm the verifier rejects via wiring (`state_in` wired to fixed `zero` in `build_resize`).
    // -----------------------------------------------------------------------
    {
        let (jpg_rsz, _) = build_dri_jpeg(64, 48, Sampling::Yuv420, Some(1), false, 0, 0, true);
        let (rsz_stmt, rsz_pub, _) =
            prove_edit(&jpg_rsz, &[], Edit::resize(2)).expect("honest resize prove on DRI");
        let (_, rsz_circ) = rsz_stmt.setup().expect("resize setup");
        let rsz_wit = Witness::new(&jpg_rsz, &rsz_circ.layout).expect("resize witness");
        let rsz_w = rsz_circ.run(&rsz_wit);
        let mut rsz_rows = rsz_circ.slot_rows(&rsz_w);
        let state_in_idx = rsz_circ.input_index(Kind::Mcu, "state_in");
        let (mcu_slot, mcu1_row) = rsz_circ.locate(Kind::Mcu, 1);
        if let SlotRows::Bool(ref mut v) = rsz_rows[mcu_slot] {
            v[mcu1_row][state_in_idx] = F128::new(1u64 << 28, 0);
        } else {
            unreachable!();
        }
        let rsz_seg = rsz_circ
            .public_segment(&rsz_pub.digest, &rsz_pub.blocks)
            .expect("resize public segment");
        let forged_rsz_proof = rsz_circ.prove_rows(&rsz_rows, &rsz_seg);
        assert!(
            rsz_circ.verify_segment(&rsz_seg, &forged_rsz_proof).is_err(),
            "omitted DC predictor reset at MCU 1 in build_resize MUST be rejected by verifier!"
        );
    }

    flock_core::scratch::clear();
}
