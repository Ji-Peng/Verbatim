use circuits_pixel::upsample::{H2v1Halo, H2v2Halo, upsample_h2v1_mcu, upsample_h2v2_mcu};
use circuits_pixel::{
    BitExpr, CompiledCircuit, push_unsigned_bits, push_unsigned_lanes, read_unsigned_lane,
};
use jpeg_ref::upsample::{upsample_h2v1_fancy, upsample_h2v2_fancy};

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

#[test]
fn test_upsample_h2v1_mcu_bit_exact() {
    // Inputs: 64 bytes block + 8 bytes left_col + 8 bytes right_col = 80 bytes = 640 bits.
    let circ = CompiledCircuit::compile(80 * 8, |env, inp| {
        let mut off = 0;
        let mut take = || -> [BitExpr; 8] {
            let b: [BitExpr; 8] = inp[off..off + 8].try_into().unwrap();
            off += 8;
            b
        };
        let block = std::array::from_fn(|_| take());
        let halo = H2v1Halo {
            left_col: std::array::from_fn(|_| take()),
            right_col: std::array::from_fn(|_| take()),
        };
        upsample_h2v1_mcu(env, &block, &halo)
            .into_iter()
            .flatten()
            .collect()
    });

    let mut rng = SplitMix64::new(0x0021_0001);
    // Test 2048+ cases: interior MCU (in 3-MCU-wide 24x8 chroma -> 48x8 image) + left & right borders + edges.
    let mut inputs: Vec<([u8; 80], [u8; 128])> = Vec::with_capacity(2100);

    let add_case = |plane: &[u8; 24 * 8], mcu_col: usize, out: &mut Vec<([u8; 80], [u8; 128])>| {
        let ref_up = upsample_h2v1_fancy(plane, 24, 48, 8);
        let mut inp = [0u8; 80];
        for r in 0..8 {
            for c in 0..8 {
                inp[r * 8 + c] = plane[r * 24 + mcu_col * 8 + c];
            }
            // Left halo: column 7 of left MCU, or replicated col 0 at image left border.
            let lc = if mcu_col == 0 { 0 } else { mcu_col * 8 - 1 };
            inp[64 + r] = plane[r * 24 + lc];
            // Right halo: column 0 of right MCU, or replicated col 7 at image right border.
            let rc = if mcu_col == 2 { 23 } else { (mcu_col + 1) * 8 };
            inp[72 + r] = plane[r * 24 + rc];
        }
        let mut expect = [0u8; 128];
        for r in 0..8 {
            for x in 0..16 {
                expect[r * 16 + x] = ref_up[r * 48 + mcu_col * 16 + x];
            }
        }
        out.push((inp, expect));
    };

    // Edge cases: all zero, all 255, checkerboard, ramp.
    for val in [0u8, 1, 127, 128, 254, 255] {
        let plane = [val; 24 * 8];
        for mc in 0..3 {
            add_case(&plane, mc, &mut inputs);
        }
    }
    let mut checker = [0u8; 24 * 8];
    for r in 0..8 {
        for c in 0..24 {
            checker[r * 24 + c] = if (r + c) % 2 == 0 { 0 } else { 255 };
        }
    }
    for mc in 0..3 {
        add_case(&checker, mc, &mut inputs);
    }

    for k in 0..2048 {
        let mut plane = [0u8; 24 * 8];
        for b in &mut plane {
            *b = rng.next_u8();
        }
        add_case(&plane, k % 3, &mut inputs);
    }

    for chunk in inputs.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::with_capacity(80 * 8);
        for byte_idx in 0..80 {
            let vals: Vec<u64> = chunk.iter().map(|(inp, _)| inp[byte_idx] as u64).collect();
            push_unsigned_lanes(&mut lanes, &vals, 8);
        }
        let out = circ.eval_batch_64(&lanes, live);
        for (lane_i, (_, expect)) in chunk.iter().enumerate() {
            for pix in 0..128 {
                let got = read_unsigned_lane(&out[pix * 8..(pix + 1) * 8], lane_i) as u8;
                assert_eq!(got, expect[pix], "h2v1 mismatch at pix {pix}");
            }
        }
    }

    // Verify R1CS satisfiability and BooleanGate wrapping.
    let mut sample = Vec::new();
    for &b in &inputs[20].0 {
        push_unsigned_bits(&mut sample, b as u64, 8);
    }
    circ.verify_r1cs_satisfiability(&sample);

    let aligned = CompiledCircuit::compile_aligned(80 * 8, |env, inp| {
        let mut off = 0;
        let mut take = || -> [BitExpr; 8] {
            let b: [BitExpr; 8] = inp[off..off + 8].try_into().unwrap();
            off += 8;
            b
        };
        let block = std::array::from_fn(|_| take());
        let halo = H2v1Halo {
            left_col: std::array::from_fn(|_| take()),
            right_col: std::array::from_fn(|_| take()),
        };
        upsample_h2v1_mcu(env, &block, &halo)
            .into_iter()
            .flatten()
            .collect()
    });
    let _gate = aligned
        .to_boolean_gate("upsample_h2v1_mcu", 3)
        .expect("BooleanGate::new must succeed for upsample_h2v1_mcu");
}

#[test]
fn test_upsample_h2v2_mcu_bit_exact() {
    // Inputs: 64 bytes block + 36 bytes halo = 100 bytes = 800 bits.
    let circ = CompiledCircuit::compile(100 * 8, |env, inp| {
        let mut off = 0;
        let mut take = || -> [BitExpr; 8] {
            let b: [BitExpr; 8] = inp[off..off + 8].try_into().unwrap();
            off += 8;
            b
        };
        let block = std::array::from_fn(|_| take());
        let halo = H2v2Halo {
            top_row: std::array::from_fn(|_| take()),
            bottom_row: std::array::from_fn(|_| take()),
            left_col: std::array::from_fn(|_| take()),
            right_col: std::array::from_fn(|_| take()),
            top_left: take(),
            top_right: take(),
            bottom_left: take(),
            bottom_right: take(),
        };
        upsample_h2v2_mcu(env, &block, &halo)
            .into_iter()
            .flatten()
            .collect()
    });

    let mut rng = SplitMix64::new(0x0022_0002);
    let mut inputs: Vec<([u8; 100], [u8; 256])> = Vec::with_capacity(2100);

    let add_case = |plane: &[u8; 24 * 24],
                    mcu_row: usize,
                    mcu_col: usize,
                    out: &mut Vec<([u8; 100], [u8; 256])>| {
        let ref_up = upsample_h2v2_fancy(plane, 24, 48, 48);
        let at = |r: isize, c: isize| -> u8 {
            let rr = r.clamp(0, 23) as usize;
            let cc = c.clamp(0, 23) as usize;
            plane[rr * 24 + cc]
        };
        let r0 = (mcu_row * 8) as isize;
        let c0 = (mcu_col * 8) as isize;
        let mut inp = [0u8; 100];
        for r in 0..8 {
            for c in 0..8 {
                inp[r * 8 + c] = at(r0 + r as isize, c0 + c as isize);
            }
        }
        for c in 0..8 {
            inp[64 + c] = at(r0 - 1, c0 + c as isize); // top_row
            inp[72 + c] = at(r0 + 8, c0 + c as isize); // bottom_row
        }
        for r in 0..8 {
            inp[80 + r] = at(r0 + r as isize, c0 - 1); // left_col
            inp[88 + r] = at(r0 + r as isize, c0 + 8); // right_col
        }
        inp[96] = at(r0 - 1, c0 - 1); // top_left
        inp[97] = at(r0 - 1, c0 + 8); // top_right
        inp[98] = at(r0 + 8, c0 - 1); // bottom_left
        inp[99] = at(r0 + 8, c0 + 8); // bottom_right

        let mut expect = [0u8; 256];
        for y in 0..16 {
            for x in 0..16 {
                expect[y * 16 + x] = ref_up[(mcu_row * 16 + y) * 48 + (mcu_col * 16 + x)];
            }
        }
        out.push((inp, expect));
    };

    // Edge cases: constant planes + checkerboard across all 9 MCU positions (corners, edges, interior).
    for val in [0u8, 128, 255] {
        let plane = [val; 24 * 24];
        for mr in 0..3 {
            for mc in 0..3 {
                add_case(&plane, mr, mc, &mut inputs);
            }
        }
    }
    let mut checker = [0u8; 24 * 24];
    for r in 0..24 {
        for c in 0..24 {
            checker[r * 24 + c] = if (r + c) % 2 == 0 { 0 } else { 255 };
        }
    }
    for mr in 0..3 {
        for mc in 0..3 {
            add_case(&checker, mr, mc, &mut inputs);
        }
    }

    for k in 0..2048 {
        let mut plane = [0u8; 24 * 24];
        for b in &mut plane {
            *b = rng.next_u8();
        }
        add_case(&plane, (k / 3) % 3, k % 3, &mut inputs);
    }

    for chunk in inputs.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::with_capacity(100 * 8);
        for byte_idx in 0..100 {
            let vals: Vec<u64> = chunk.iter().map(|(inp, _)| inp[byte_idx] as u64).collect();
            push_unsigned_lanes(&mut lanes, &vals, 8);
        }
        let out = circ.eval_batch_64(&lanes, live);
        for (lane_i, (_, expect)) in chunk.iter().enumerate() {
            for pix in 0..256 {
                let got = read_unsigned_lane(&out[pix * 8..(pix + 1) * 8], lane_i) as u8;
                assert_eq!(got, expect[pix], "h2v2 mismatch at pix {pix}");
            }
        }
    }

    let mut sample = Vec::new();
    for &b in &inputs[36].0 {
        push_unsigned_bits(&mut sample, b as u64, 8);
    }
    circ.verify_r1cs_satisfiability(&sample);

    let aligned = CompiledCircuit::compile_aligned(100 * 8, |env, inp| {
        let mut off = 0;
        let mut take = || -> [BitExpr; 8] {
            let b: [BitExpr; 8] = inp[off..off + 8].try_into().unwrap();
            off += 8;
            b
        };
        let block = std::array::from_fn(|_| take());
        let halo = H2v2Halo {
            top_row: std::array::from_fn(|_| take()),
            bottom_row: std::array::from_fn(|_| take()),
            left_col: std::array::from_fn(|_| take()),
            right_col: std::array::from_fn(|_| take()),
            top_left: take(),
            top_right: take(),
            bottom_left: take(),
            bottom_right: take(),
        };
        upsample_h2v2_mcu(env, &block, &halo)
            .into_iter()
            .flatten()
            .collect()
    });
    let _gate = aligned
        .to_boolean_gate("upsample_h2v2_mcu", 3)
        .expect("BooleanGate::new must succeed for upsample_h2v2_mcu");
}
