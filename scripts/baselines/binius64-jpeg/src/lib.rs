//! Binius64 same-statement baseline for Verbatim's SHA-256 + baseline JPEG entropy decoding.

// Circuit builders index several bit-plane arrays with one loop variable and take many wires.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

pub mod circuit;
pub mod jpeg;
pub mod prover;

#[cfg(test)]
mod tests {
    use std::{array, fs, path::PathBuf};

    use binius_core::word::Word;
    use binius_frontend::CircuitBuilder;
    use jpeg_ref::{
        entropy::{EncodeTables, decode_ecs, encode_tokens, restuff_ecs},
        parse::{
            ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
            ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
            ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS, parse_jpeg,
        },
    };
    use sha2::{Digest, Sha256};

    use crate::{
        circuit::{build_jpeg_circuit, populate_jpeg_witness, transpose_8x64, transpose_32x64},
        jpeg::{parse_covered_ranges, prepare_jpeg},
        prover::{HashSuiteArg, prove_and_verify},
    };

    fn fixture_bytes(name: &str) -> Vec<u8> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../jpeg-ref/tests/fixtures")
            .join(name);
        fs::read(&path).unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()))
    }

    #[test]
    fn test_transpose_8x64_exact() {
        let b = CircuitBuilder::new();
        let in_wires: [_; 8] = array::from_fn(|_| b.add_witness());
        let out_wires = transpose_8x64(&b, in_wires);
        let exp_wires: [_; 8] = array::from_fn(|_| b.add_inout());
        for i in 0..8 {
            b.assert_eq(format!("t8[{i}]"), out_wires[i], exp_wires[i]);
        }
        let circuit = b.build();

        let syms: [u8; 64] = array::from_fn(|k| ((k * 37 + 13) & 0xFF) as u8);
        let mut planes = [0u64; 8];
        for k in 0..64 {
            for bit in 0..8 {
                if ((syms[k] >> bit) & 1) != 0 {
                    planes[bit] |= 1u64 << k;
                }
            }
        }
        let mut expected = [0u64; 8];
        for j in 0..8 {
            for g in 0..8 {
                expected[j] |= (syms[8 * g + j] as u64) << (8 * g);
            }
        }

        let mut filler = circuit.new_witness_filler();
        for i in 0..8 {
            filler[in_wires[i]] = Word(planes[i]);
            filler[exp_wires[i]] = Word(expected[i]);
        }
        circuit.populate_wire_witness(&mut filler).unwrap();
        circuit
            .constraint_system()
            .verify(&filler.into_value_vec())
            .unwrap();
    }

    #[test]
    fn test_transpose_32x64_exact() {
        let b = CircuitBuilder::new();
        let in_wires: [_; 32] = array::from_fn(|_| b.add_witness());
        let out_wires = transpose_32x64(&b, in_wires);
        let exp_wires: [_; 32] = array::from_fn(|_| b.add_inout());
        for i in 0..32 {
            b.assert_eq(format!("t32[{i}]"), out_wires[i], exp_wires[i]);
        }
        let circuit = b.build();

        let vals: [u32; 64] =
            array::from_fn(|k| ((k as u32).wrapping_mul(0x9E37_79B9)) ^ 0xA5A5_5A5A);
        let mut planes = [0u64; 32];
        for k in 0..64 {
            for bit in 0..32 {
                if ((vals[k] >> bit) & 1) != 0 {
                    planes[bit] |= 1u64 << k;
                }
            }
        }
        let expected: [u64; 32] =
            array::from_fn(|j| (vals[j] as u64) | ((vals[j + 32] as u64) << 32));

        let mut filler = circuit.new_witness_filler();
        for i in 0..32 {
            filler[in_wires[i]] = Word(planes[i]);
            filler[exp_wires[i]] = Word(expected[i]);
        }
        circuit.populate_wire_witness(&mut filler).unwrap();
        circuit
            .constraint_system()
            .verify(&filler.into_value_vec())
            .unwrap();
    }

    #[test]
    fn test_honest_accept_and_reject_tampered_fixture() {
        let bytes = fixture_bytes("halfscale_42x26_q90.jpg");
        let covered = parse_covered_ranges(None, bytes.len()).unwrap();
        let (stmt, wit, _parsed) = prepare_jpeg(&bytes, &covered).unwrap();

        let (circuit, wires) = build_jpeg_circuit(&stmt);

        // 1. Honest witness must satisfy all constraints.
        let value_vec = populate_jpeg_witness(&circuit, &wires, &wit)
            .expect("honest witness should populate cleanly");
        circuit
            .constraint_system()
            .verify(&value_vec)
            .expect("honest witness should verify cleanly");

        // 2. Flip a scan bit (and update the public SHA-256 digest to match the tampered file)
        //    so SHA-256 passes while the entropy check MUST reject.
        let mut flipped_scan = wit.clone();
        // Pick an ECS byte that is not 0xFF and not preceded by 0xFF so destuffing stays valid
        // while the destuffed scan bitstream differs by 1 bit.
        let mut flip_idx = None;
        for idx in (stmt.ecs_covered_range.start + 1)..stmt.ecs_covered_range.end {
            let prev = flipped_scan.covered_bytes[idx - 1];
            let cur = flipped_scan.covered_bytes[idx];
            if prev != 0xFF && cur != 0xFF && (cur ^ 1) != 0xFF {
                flip_idx = Some(idx);
                break;
            }
        }
        let flip_idx = flip_idx.expect("fixture should have a non-0xFF ECS byte");
        flipped_scan.covered_bytes[flip_idx] ^= 1;
        let new_digest = Sha256::digest(&flipped_scan.covered_bytes);
        for i in 0..8 {
            flipped_scan.digest_u32[i] =
                u32::from_be_bytes(new_digest[4 * i..4 * i + 4].try_into().unwrap());
        }
        assert!(
            populate_jpeg_witness(&circuit, &wires, &flipped_scan).is_err(),
            "flipped scan bit must be rejected by the entropy check"
        );

        // 3. Flip a token amplitude bit (keeping the honest file & digest): MUST reject.
        let mut flipped_amp = wit.clone();
        let amp_tok_idx = flipped_amp
            .tokens
            .iter()
            .position(|t| (t.symbol & 0x0F) > 0)
            .expect("fixture should have a token with nonzero amplitude size");
        flipped_amp.tokens[amp_tok_idx].amplitude_bits ^= 1;
        assert!(
            populate_jpeg_witness(&circuit, &wires, &flipped_amp).is_err(),
            "flipped token amplitude must be rejected by the circuit"
        );
    }

    #[test]
    fn test_covered_exclusions_and_end_to_end_prove_verify() {
        let orig = fixture_bytes("halfscale_42x26_q90.jpg");
        // Insert a dummy APP1 segment right after SOI (offset 2) and exclude its payload from
        // covered bytes via `--covered`.
        let payload = vec![0xABu8; 64];
        let seg_len = (payload.len() + 2) as u16;
        let mut with_app1 = Vec::with_capacity(orig.len() + 4 + payload.len());
        with_app1.extend_from_slice(&orig[..2]); // SOI
        with_app1.extend_from_slice(&[0xFF, 0xE1]); // APP1 marker
        with_app1.extend_from_slice(&seg_len.to_be_bytes());
        with_app1.extend_from_slice(&payload);
        with_app1.extend_from_slice(&orig[2..]);

        // Exclude the 64-byte APP1 payload (offsets 6..70), covering 0:6 and 70:(len-70).
        let spec = format!("0:6,70:{}", with_app1.len() - 70);
        let covered = parse_covered_ranges(Some(&spec), with_app1.len()).unwrap();
        let (stmt, wit, _parsed) = prepare_jpeg(&with_app1, &covered).unwrap();

        let (circuit, wires) = build_jpeg_circuit(&stmt);
        let value_vec = populate_jpeg_witness(&circuit, &wires, &wit).unwrap();
        circuit.constraint_system().verify(&value_vec).unwrap();

        // Full Binius64 prove + verify round-trip.
        let cs = circuit.constraint_system().clone();
        let res = prove_and_verify(cs, &value_vec, HashSuiteArg::Sha256, 1, false).unwrap();
        assert!(res.proof_bytes > 0);
    }

    #[test]
    fn test_restart_interval_dri_honest_and_tampered() {
        // Re-encode `halfscale_42x26_q90.jpg` with restart interval DRI = 2.
        let orig = fixture_bytes("halfscale_42x26_q90.jpg");
        let parsed = parse_jpeg(&orig).unwrap();
        let decoded = decode_ecs(&orig, &parsed).unwrap();

        let ri: u16 = 2;
        let mut tables = EncodeTables::from_parsed(&parsed);
        tables.restart_interval = ri;
        let encoded = encode_tokens(&decoded.blocks, &tables).unwrap();
        let raw_ecs = restuff_ecs(&encoded.bytes, &encoded.restart_byte_offsets);

        // Assemble a minimal valid baseline JPEG carrying DRI = 2 and the original headers.
        let mut jpg = Vec::new();
        jpg.extend_from_slice(&[0xFF, 0xD8]); // SOI
        // Copy DQT and SOF0 from original segments.
        for seg in &parsed.segments {
            if matches!(seg.marker, 0xDB | 0xC0) {
                let end = seg.offset + 2 + seg.length;
                jpg.extend_from_slice(&orig[seg.offset..end]);
            }
        }
        // Emit DRI = 2.
        jpg.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04]);
        jpg.extend_from_slice(&ri.to_be_bytes());
        // Emit Annex K DHT tables (matching original).
        let emit_dht = |out: &mut Vec<u8>, tc_th: u8, bits: &[u8; 16], vals: &[u8]| {
            let len = (2 + 1 + 16 + vals.len()) as u16;
            out.extend_from_slice(&[0xFF, 0xC4]);
            out.extend_from_slice(&len.to_be_bytes());
            out.push(tc_th);
            out.extend_from_slice(bits);
            out.extend_from_slice(vals);
        };
        emit_dht(
            &mut jpg,
            0x00,
            &ANNEX_K_DC_LUMINANCE_BITS,
            &ANNEX_K_DC_LUMINANCE_VALS,
        );
        emit_dht(
            &mut jpg,
            0x01,
            &ANNEX_K_DC_CHROMINANCE_BITS,
            &ANNEX_K_DC_CHROMINANCE_VALS,
        );
        emit_dht(
            &mut jpg,
            0x10,
            &ANNEX_K_AC_LUMINANCE_BITS,
            &ANNEX_K_AC_LUMINANCE_VALS,
        );
        emit_dht(
            &mut jpg,
            0x11,
            &ANNEX_K_AC_CHROMINANCE_BITS,
            &ANNEX_K_AC_CHROMINANCE_VALS,
        );
        // Copy SOS header.
        for seg in &parsed.segments {
            if seg.marker == 0xDA {
                let end = seg.offset + 2 + seg.length;
                jpg.extend_from_slice(&orig[seg.offset..end]);
            }
        }
        jpg.extend_from_slice(&raw_ecs);
        jpg.extend_from_slice(&[0xFF, 0xD9]); // EOI

        let covered = parse_covered_ranges(None, jpg.len()).unwrap();
        let (stmt, wit, _p2) = prepare_jpeg(&jpg, &covered).unwrap();
        assert_eq!(stmt.restart_interval, 2);

        let (circuit, wires) = build_jpeg_circuit(&stmt);
        let value_vec =
            populate_jpeg_witness(&circuit, &wires, &wit).expect("honest DRI=2 witness must pass");
        circuit.constraint_system().verify(&value_vec).unwrap();

        // Tamper amplitude in DRI=2 witness -> must reject.
        let mut bad = wit.clone();
        let idx = bad
            .tokens
            .iter()
            .position(|t| (t.symbol & 0x0F) > 0)
            .unwrap();
        bad.tokens[idx].amplitude_bits ^= 1;
        assert!(populate_jpeg_witness(&circuit, &wires, &bad).is_err());
    }
}
