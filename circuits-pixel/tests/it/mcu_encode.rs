use std::fs;
use std::path::PathBuf;

use circuits_pixel::mcu_encode::{
    mcu_420_encode_const, mcu_420_encode_const_input_bits, mcu_420_encode_private,
    mcu_420_encode_private_input_bits, mcu_422_encode_const, mcu_422_encode_const_input_bits,
    mcu_422_encode_private, mcu_422_encode_private_input_bits, push_block_sign_mag_bits,
    push_block_sign_mag_lanes, read_block_sign_mag_lane, unpack_mcu_420_encode_inputs,
    unpack_mcu_422_encode_inputs,
};
use circuits_pixel::quant::{COEF_BITS_PER_BLOCK, QUANT_BITS};
use circuits_pixel::{CompiledCircuit, push_unsigned_bits, push_unsigned_lanes};
use jpeg_ref::encode::{encode_mcu_420, encode_mcu_422};

fn pixel10_path() -> PathBuf {
    let dir = std::env::var("CORPUS_DIR")
        .or_else(|_| std::env::var("VERBATIM_CORPUS_DIR"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../corpus/real"));
    dir.join("pixel10-1.jpg")
}

const ANNEX_K_Y: [u8; 64] = [
    16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16, 19, 24, 40,
    26, 24, 22, 22, 24, 49, 35, 37, 29, 40, 58, 51, 61, 60, 57, 51,
    56, 55, 64, 72, 92, 78, 64, 68, 87, 69, 55, 56, 80, 109, 81, 87,
    95, 98, 103, 104, 103, 62, 77, 113, 121, 112, 100, 120, 92, 101, 103, 99,
];

const ANNEX_K_C: [u8; 64] = [
    17, 18, 18, 24, 21, 24, 47, 26, 26, 47, 99, 66, 56, 66, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

struct SplitMix64(u64);
impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }
}

fn gen_420_cases(seed: u64) -> Vec<[[u8; 3]; 256]> {
    let mut rng = SplitMix64::new(seed);
    let mut cases = Vec::with_capacity(2060);
    // Edge MCUs: all 0, all 255, all 128, pure R/G/B, checkerboard.
    cases.push([[0, 0, 0]; 256]);
    cases.push([[255, 255, 255]; 256]);
    cases.push([[128, 128, 128]; 256]);
    cases.push([[255, 0, 0]; 256]);
    cases.push([[0, 255, 0]; 256]);
    cases.push([[0, 0, 255]; 256]);
    cases.push(std::array::from_fn(|i| {
        if (((i / 16) ^ (i % 16)) & 1) == 0 {
            [0, 255, 0]
        } else {
            [255, 0, 255]
        }
    }));
    for _ in 0..2048 {
        cases.push(std::array::from_fn(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8()]));
    }
    cases
}

fn gen_422_cases(seed: u64) -> Vec<[[u8; 3]; 128]> {
    let mut rng = SplitMix64::new(seed);
    let mut cases = Vec::with_capacity(2060);
    cases.push([[0, 0, 0]; 128]);
    cases.push([[255, 255, 255]; 128]);
    cases.push([[128, 128, 128]; 128]);
    cases.push([[255, 0, 0]; 128]);
    cases.push([[0, 255, 0]; 128]);
    cases.push([[0, 0, 255]; 128]);
    cases.push(std::array::from_fn(|i| {
        if (((i / 16) ^ (i % 16)) & 1) == 0 {
            [0, 255, 0]
        } else {
            [255, 0, 255]
        }
    }));
    for _ in 0..2048 {
        cases.push(std::array::from_fn(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8()]));
    }
    cases
}

#[test]
fn test_mcu_420_encode_const_bit_exact_real_and_r1cs() {
    let circ = CompiledCircuit::compile(mcu_420_encode_const_input_bits(), |env, inp| {
        let (parsed, _) = unpack_mcu_420_encode_inputs(inp, false);
        mcu_420_encode_const(env, &parsed, &ANNEX_K_Y, &ANNEX_K_C)
            .into_iter()
            .flatten()
            .collect()
    });
    assert!(
        circ.stats().and_constraints <= 240_000,
        "4:2:0 MCU encode (const DQT) ANDs {} exceeded 240,000 target",
        circ.stats().and_constraints
    );

    let y_u16: [u16; 64] = ANNEX_K_Y.map(|v| v as u16);
    let c_u16: [u16; 64] = ANNEX_K_C.map(|v| v as u16);

    let mut cases = gen_420_cases(0x0420_E4C0);
    // Add 64 real 4:2:0 MCUs from pixel10-1.jpg (512x512 crop) if present.
    let pixel10 = pixel10_path();
    if pixel10.is_file() {
        let bytes = fs::read(&pixel10).expect("read pixel10-1.jpg");
        let img = jpeg_ref::decode(&bytes).expect("decode pixel10-1.jpg");
        let w = img.width as usize;
        let x0 = (w / 4).min(w - 512);
        let y0 = ((img.height as usize) / 4).min((img.height as usize) - 512);
        for my in (0..32).step_by(4) {
            for mx in (0..32).step_by(4) {
                let mut mcu = [[0u8; 3]; 256];
                for r in 0..16 {
                    for c in 0..16 {
                        let s = ((y0 + my * 16 + r) * w + (x0 + mx * 16 + c)) * 3;
                        mcu[r * 16 + c] = [img.data[s], img.data[s + 1], img.data[s + 2]];
                    }
                }
                cases.push(mcu);
            }
        }
    }

    for chunk in cases.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let expected: Vec<[[i16; 64]; 6]> = chunk
            .iter()
            .map(|rgb| encode_mcu_420(rgb, &y_u16, &c_u16))
            .collect();

        let mut lanes = Vec::with_capacity(mcu_420_encode_const_input_bits());
        for px in 0..256 {
            for ch in 0..3 {
                let vals: Vec<u64> = chunk.iter().map(|m| m[px][ch] as u64).collect();
                push_unsigned_lanes(&mut lanes, &vals, 8);
            }
        }
        for b in 0..6 {
            let blks: Vec<[i16; 64]> = expected.iter().map(|e| e[b]).collect();
            push_block_sign_mag_lanes(&mut lanes, &blks);
        }

        let out = circ.eval_batch_64(&lanes, live);
        for (li, exp) in expected.iter().enumerate() {
            for b in 0..6 {
                let got = read_block_sign_mag_lane(
                    &out[b * COEF_BITS_PER_BLOCK..(b + 1) * COEF_BITS_PER_BLOCK],
                    li,
                );
                assert_eq!(got, exp[b], "4:2:0 MCU const output mismatch in block {b}");
            }
        }
    }

    // R1CS satisfiability + corruption rejection + off-by-one rejection + BooleanGate wrapping!
    let sample_rgb = &cases[15];
    let sample_q = encode_mcu_420(sample_rgb, &y_u16, &c_u16);
    let pack = |rgb: &[[u8; 3]; 256], blks: &[[i16; 64]; 6]| -> Vec<bool> {
        let mut v = Vec::with_capacity(mcu_420_encode_const_input_bits());
        for px in rgb {
            for &ch in px {
                push_unsigned_bits(&mut v, ch as u64, 8);
            }
        }
        for b in blks {
            push_block_sign_mag_bits(&mut v, b);
        }
        v
    };
    circ.verify_r1cs_satisfiability(&pack(sample_rgb, &sample_q));

    let mut bad_q = sample_q;
    bad_q[4][0] += 1; // Cb DC off by +1
    circ.verify_r1cs_rejects(&pack(sample_rgb, &bad_q));
    let mut bad_q2 = sample_q;
    bad_q2[2][5] -= 1; // Y10 AC slot 5 off by -1
    circ.verify_r1cs_rejects(&pack(sample_rgb, &bad_q2));

    let aligned = CompiledCircuit::compile_aligned(mcu_420_encode_const_input_bits(), |env, inp| {
        let (parsed, _) = unpack_mcu_420_encode_inputs(inp, false);
        mcu_420_encode_const(env, &parsed, &ANNEX_K_Y, &ANNEX_K_C)
            .into_iter()
            .flatten()
            .collect()
    });
    aligned
        .to_boolean_gate("mcu_420_encode_const", 0)
        .expect("BooleanGate::new mcu_420_encode_const");
}

#[test]
fn test_mcu_420_encode_private_bit_exact_and_r1cs() {
    let circ = CompiledCircuit::compile(mcu_420_encode_private_input_bits(), |env, inp| {
        let (parsed, dqt) = unpack_mcu_420_encode_inputs(inp, true);
        mcu_420_encode_private(env, &parsed, dqt.as_ref().unwrap())
            .into_iter()
            .flatten()
            .collect()
    });
    assert!(
        circ.stats().and_constraints <= 240_000,
        "4:2:0 MCU encode (private DQT) ANDs {} exceeded 240,000 target",
        circ.stats().and_constraints
    );

    let mut rng = SplitMix64::new(0x0420_F11E);
    let cases = gen_420_cases(0x0420_D071);

    // Test 2,055 MCUs with varying random 8-bit quantization tables (including Q=1 and Q=255)!
    for chunk in cases.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut y_dqts = Vec::with_capacity(n);
        let mut c_dqts = Vec::with_capacity(n);
        let mut expected = Vec::with_capacity(n);
        for (i, rgb) in chunk.iter().enumerate() {
            let yd: [u8; 64] = if i == 0 {
                [1u8; 64]
            } else if i == 1 {
                ANNEX_K_Y
            } else {
                std::array::from_fn(|_| ((rng.next_u64() % 255) + 1) as u8)
            };
            let cd: [u8; 64] = if i == 0 {
                [255u8; 64]
            } else if i == 1 {
                ANNEX_K_C
            } else {
                std::array::from_fn(|_| ((rng.next_u64() % 255) + 1) as u8)
            };
            let y16 = yd.map(|v| v as u16);
            let c16 = cd.map(|v| v as u16);
            expected.push(encode_mcu_420(rgb, &y16, &c16));
            y_dqts.push(yd);
            c_dqts.push(cd);
        }

        let mut lanes = Vec::with_capacity(mcu_420_encode_private_input_bits());
        for px in 0..256 {
            for ch in 0..3 {
                let vals: Vec<u64> = chunk.iter().map(|m| m[px][ch] as u64).collect();
                push_unsigned_lanes(&mut lanes, &vals, 8);
            }
        }
        for b in 0..6 {
            let blks: Vec<[i16; 64]> = expected.iter().map(|e| e[b]).collect();
            push_block_sign_mag_lanes(&mut lanes, &blks);
        }
        for z in 0..64 {
            let vals: Vec<u64> = y_dqts.iter().map(|d| d[z] as u64).collect();
            push_unsigned_lanes(&mut lanes, &vals, QUANT_BITS);
        }
        for z in 0..64 {
            let vals: Vec<u64> = c_dqts.iter().map(|d| d[z] as u64).collect();
            push_unsigned_lanes(&mut lanes, &vals, QUANT_BITS);
        }

        let out = circ.eval_batch_64(&lanes, live);
        for (li, exp) in expected.iter().enumerate() {
            for b in 0..6 {
                let got = read_block_sign_mag_lane(
                    &out[b * COEF_BITS_PER_BLOCK..(b + 1) * COEF_BITS_PER_BLOCK],
                    li,
                );
                assert_eq!(got, exp[b], "4:2:0 MCU private output mismatch in block {b}");
            }
        }
    }

    let y16 = ANNEX_K_Y.map(|v| v as u16);
    let c16 = ANNEX_K_C.map(|v| v as u16);
    let sample_rgb = &cases[12];
    let sample_q = encode_mcu_420(sample_rgb, &y16, &c16);
    let pack = |rgb: &[[u8; 3]; 256], blks: &[[i16; 64]; 6], yd: &[u8; 64], cd: &[u8; 64]| -> Vec<bool> {
        let mut v = Vec::with_capacity(mcu_420_encode_private_input_bits());
        for px in rgb {
            for &ch in px {
                push_unsigned_bits(&mut v, ch as u64, 8);
            }
        }
        for b in blks {
            push_block_sign_mag_bits(&mut v, b);
        }
        for &q in yd {
            push_unsigned_bits(&mut v, q as u64, QUANT_BITS);
        }
        for &q in cd {
            push_unsigned_bits(&mut v, q as u64, QUANT_BITS);
        }
        v
    };
    circ.verify_r1cs_satisfiability(&pack(sample_rgb, &sample_q, &ANNEX_K_Y, &ANNEX_K_C));

    // Reject off-by-one coefficient and zero DQT entry!
    let mut bad_q = sample_q;
    bad_q[5][1] += 1;
    circ.verify_r1cs_rejects(&pack(sample_rgb, &bad_q, &ANNEX_K_Y, &ANNEX_K_C));
    let mut bad_dqt = ANNEX_K_Y;
    bad_dqt[10] = 0;
    circ.verify_r1cs_rejects(&pack(sample_rgb, &sample_q, &bad_dqt, &ANNEX_K_C));

    let aligned =
        CompiledCircuit::compile_aligned(mcu_420_encode_private_input_bits(), |env, inp| {
            let (parsed, dqt) = unpack_mcu_420_encode_inputs(inp, true);
            mcu_420_encode_private(env, &parsed, dqt.as_ref().unwrap())
                .into_iter()
                .flatten()
                .collect()
        });
    aligned
        .to_boolean_gate("mcu_420_encode_private", 0)
        .expect("BooleanGate::new mcu_420_encode_private");
}

#[test]
fn test_mcu_422_encode_const_and_private_bit_exact_and_r1cs() {
    let y16 = ANNEX_K_Y.map(|v| v as u16);
    let c16 = ANNEX_K_C.map(|v| v as u16);

    let circ_c = CompiledCircuit::compile(mcu_422_encode_const_input_bits(), |env, inp| {
        let (parsed, _) = unpack_mcu_422_encode_inputs(inp, false);
        mcu_422_encode_const(env, &parsed, &ANNEX_K_Y, &ANNEX_K_C)
            .into_iter()
            .flatten()
            .collect()
    });
    let circ_p = CompiledCircuit::compile(mcu_422_encode_private_input_bits(), |env, inp| {
        let (parsed, dqt) = unpack_mcu_422_encode_inputs(inp, true);
        mcu_422_encode_private(env, &parsed, dqt.as_ref().unwrap())
            .into_iter()
            .flatten()
            .collect()
    });

    let cases = gen_422_cases(0x0422_E4C0);
    for chunk in cases.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let expected: Vec<[[i16; 64]; 4]> = chunk
            .iter()
            .map(|rgb| encode_mcu_422(rgb, &y16, &c16))
            .collect();

        let mut lanes = Vec::with_capacity(mcu_422_encode_private_input_bits());
        for px in 0..128 {
            for ch in 0..3 {
                let vals: Vec<u64> = chunk.iter().map(|m| m[px][ch] as u64).collect();
                push_unsigned_lanes(&mut lanes, &vals, 8);
            }
        }
        for b in 0..4 {
            let blks: Vec<[i16; 64]> = expected.iter().map(|e| e[b]).collect();
            push_block_sign_mag_lanes(&mut lanes, &blks);
        }

        let out_c = circ_c.eval_batch_64(&lanes, live);
        for (li, exp) in expected.iter().enumerate() {
            for b in 0..4 {
                let got = read_block_sign_mag_lane(
                    &out_c[b * COEF_BITS_PER_BLOCK..(b + 1) * COEF_BITS_PER_BLOCK],
                    li,
                );
                assert_eq!(got, exp[b], "4:2:2 MCU const mismatch in block {b}");
            }
        }

        for z in 0..64 {
            push_unsigned_lanes(&mut lanes, &vec![ANNEX_K_Y[z] as u64; n], QUANT_BITS);
        }
        for z in 0..64 {
            push_unsigned_lanes(&mut lanes, &vec![ANNEX_K_C[z] as u64; n], QUANT_BITS);
        }
        let out_p = circ_p.eval_batch_64(&lanes, live);
        for (li, exp) in expected.iter().enumerate() {
            for b in 0..4 {
                let got = read_block_sign_mag_lane(
                    &out_p[b * COEF_BITS_PER_BLOCK..(b + 1) * COEF_BITS_PER_BLOCK],
                    li,
                );
                assert_eq!(got, exp[b], "4:2:2 MCU private mismatch in block {b}");
            }
        }
    }

    let sample_rgb = &cases[10];
    let sample_q = encode_mcu_422(sample_rgb, &y16, &c16);
    let mut sc = Vec::with_capacity(mcu_422_encode_const_input_bits());
    for px in sample_rgb {
        for &ch in px {
            push_unsigned_bits(&mut sc, ch as u64, 8);
        }
    }
    for b in &sample_q {
        push_block_sign_mag_bits(&mut sc, b);
    }
    circ_c.verify_r1cs_satisfiability(&sc);

    let mut sp = sc.clone();
    for &q in &ANNEX_K_Y {
        push_unsigned_bits(&mut sp, q as u64, QUANT_BITS);
    }
    for &q in &ANNEX_K_C {
        push_unsigned_bits(&mut sp, q as u64, QUANT_BITS);
    }
    circ_p.verify_r1cs_satisfiability(&sp);

    let mut bad_q = sample_q;
    bad_q[3][0] -= 1;
    let mut sc_bad = Vec::with_capacity(mcu_422_encode_const_input_bits());
    for px in sample_rgb {
        for &ch in px {
            push_unsigned_bits(&mut sc_bad, ch as u64, 8);
        }
    }
    for b in &bad_q {
        push_block_sign_mag_bits(&mut sc_bad, b);
    }
    circ_c.verify_r1cs_rejects(&sc_bad);

    let aligned_c = CompiledCircuit::compile_aligned(mcu_422_encode_const_input_bits(), |env, inp| {
        let (parsed, _) = unpack_mcu_422_encode_inputs(inp, false);
        mcu_422_encode_const(env, &parsed, &ANNEX_K_Y, &ANNEX_K_C)
            .into_iter()
            .flatten()
            .collect()
    });
    aligned_c
        .to_boolean_gate("mcu_422_encode_const", 0)
        .expect("BooleanGate::new mcu_422_encode_const");

    let aligned_p =
        CompiledCircuit::compile_aligned(mcu_422_encode_private_input_bits(), |env, inp| {
            let (parsed, dqt) = unpack_mcu_422_encode_inputs(inp, true);
            mcu_422_encode_private(env, &parsed, dqt.as_ref().unwrap())
                .into_iter()
                .flatten()
                .collect()
        });
    aligned_p
        .to_boolean_gate("mcu_422_encode_private", 0)
        .expect("BooleanGate::new mcu_422_encode_private");
}
