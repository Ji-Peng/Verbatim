
use circuits_pixel::idct::{IDCT_I16_BITS, IDCT_NOMINAL_BITS};
use circuits_pixel::mcu::{
    mcu_420_input_bits, mcu_420_pixel_stage, mcu_422_input_bits, mcu_422_pixel_stage,
    unpack_mcu_420_inputs, unpack_mcu_422_inputs,
};
use circuits_pixel::{
    CompiledCircuit, push_signed_bits, push_signed_lanes, push_unsigned_bits, push_unsigned_lanes,
    read_unsigned_lane,
};
use jpeg_ref::colour::{YccRgbTables, ycc_planes_to_rgb};
use jpeg_ref::entropy;
use jpeg_ref::idct::{dequantize_block, idct_islow};
use jpeg_ref::parse::{self, Sampling};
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
    fn next_signed(&mut self, bits: usize) -> i32 {
        let raw = self.next_u64() & ((1u64 << bits) - 1);
        let sign_bit = 1u64 << (bits - 1);
        if (raw & sign_bit) != 0 {
            (raw | (!0u64 << bits)) as i64 as i32
        } else {
            raw as i32
        }
    }
    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }
}

struct Mcu420Case {
    y_blocks: [[i32; 64]; 4],
    cb_block: [i32; 64],
    cr_block: [i32; 64],
    cb_halo: [u8; 36],
    cr_halo: [u8; 36],
    expect_rgb: [u8; 256 * 3],
}

fn reference_mcu_420(
    y_blocks: &[[i32; 64]; 4],
    cb_block: &[i32; 64],
    cr_block: &[i32; 64],
    cb_halo: &[u8; 36],
    cr_halo: &[u8; 36],
) -> [u8; 256 * 3] {
    // Assemble a 24x24 chroma plane with our MCU in the center (1, 1) and halo around it.
    let assemble_chroma_plane = |blk: &[i32; 64], halo: &[u8; 36]| -> Vec<u8> {
        let spatial = idct_islow(blk);
        let mut plane = vec![0u8; 24 * 24];
        for r in 0..8 {
            for c in 0..8 {
                plane[(8 + r) * 24 + (8 + c)] = spatial[r * 8 + c];
            }
        }
        for c in 0..8 {
            plane[7 * 24 + (8 + c)] = halo[c]; // top_row
            plane[16 * 24 + (8 + c)] = halo[8 + c]; // bottom_row
        }
        for r in 0..8 {
            plane[(8 + r) * 24 + 7] = halo[16 + r]; // left_col
            plane[(8 + r) * 24 + 16] = halo[24 + r]; // right_col
        }
        plane[7 * 24 + 7] = halo[32]; // top_left
        plane[7 * 24 + 16] = halo[33]; // top_right
        plane[16 * 24 + 7] = halo[34]; // bottom_left
        plane[16 * 24 + 16] = halo[35]; // bottom_right
        upsample_h2v2_fancy(&plane, 24, 48, 48)
    };

    let cb_up_full = assemble_chroma_plane(cb_block, cb_halo);
    let cr_up_full = assemble_chroma_plane(cr_block, cr_halo);

    let mut y_plane = [0u8; 256];
    for bv in 0..2 {
        for bh in 0..2 {
            let sp = idct_islow(&y_blocks[bv * 2 + bh]);
            for r in 0..8 {
                for c in 0..8 {
                    y_plane[(bv * 8 + r) * 16 + (bh * 8 + c)] = sp[r * 8 + c];
                }
            }
        }
    }
    let tables = YccRgbTables::new();
    let mut rgb = [0u8; 256 * 3];
    for y in 0..16 {
        for x in 0..16 {
            let cb = cb_up_full[(16 + y) * 48 + (16 + x)];
            let cr = cr_up_full[(16 + y) * 48 + (16 + x)];
            let p = tables.ycc_to_rgb(y_plane[y * 16 + x], cb, cr);
            let idx = (y * 16 + x) * 3;
            rgb[idx] = p[0];
            rgb[idx + 1] = p[1];
            rgb[idx + 2] = p[2];
        }
    }
    rgb
}

fn run_mcu_420_tests(in_bits: usize) {
    let circ = CompiledCircuit::compile(mcu_420_input_bits(in_bits), |env, inp| {
        let parsed = unpack_mcu_420_inputs(inp, in_bits);
        mcu_420_pixel_stage(env, &parsed, in_bits)
            .into_iter()
            .flatten()
            .flatten()
            .collect()
    });
    assert!(
        circ.stats().and_constraints < 250_000,
        "4:2:0 MCU ({in_bits}b) ANDs {} exceeded 250,000 stretch target",
        circ.stats().and_constraints
    );

    let min_v = -(1i32 << (in_bits - 1));
    let max_v = (1i32 << (in_bits - 1)) - 1;
    let mut rng = SplitMix64::new(0x0420_0000 ^ in_bits as u64);
    let mut cases = Vec::with_capacity(2060);

    // Edge cases: all zero, all max, all min, saturating combinations.
    for &(y_val, cb_val, cr_val, h_val) in &[
        (0, 0, 0, 0u8),
        (max_v, max_v, max_v, 255),
        (min_v, min_v, min_v, 0),
        (max_v, min_v, max_v, 128),
        (min_v, max_v, min_v, 255),
    ] {
        let y_blocks = [[y_val; 64]; 4];
        let cb_block = [cb_val; 64];
        let cr_block = [cr_val; 64];
        let cb_halo = [h_val; 36];
        let cr_halo = [255 - h_val; 36];
        let expect_rgb = reference_mcu_420(&y_blocks, &cb_block, &cr_block, &cb_halo, &cr_halo);
        cases.push(Mcu420Case {
            y_blocks,
            cb_block,
            cr_block,
            cb_halo,
            cr_halo,
            expect_rgb,
        });
    }

    // 2048 random MCUs (mix of full-range and JPEG-like sparse blocks).
    for k in 0..2048 {
        let bits = if k % 2 == 0 { in_bits } else { in_bits.min(10) };
        let gen_blk = |rng: &mut SplitMix64| -> [i32; 64] {
            std::array::from_fn(|_| rng.next_signed(bits))
        };
        let y_blocks = std::array::from_fn(|_| gen_blk(&mut rng));
        let cb_block = gen_blk(&mut rng);
        let cr_block = gen_blk(&mut rng);
        let cb_halo = std::array::from_fn(|_| rng.next_u8());
        let cr_halo = std::array::from_fn(|_| rng.next_u8());
        let expect_rgb = reference_mcu_420(&y_blocks, &cb_block, &cr_block, &cb_halo, &cr_halo);
        cases.push(Mcu420Case {
            y_blocks,
            cb_block,
            cr_block,
            cb_halo,
            cr_halo,
            expect_rgb,
        });
    }

    for chunk in cases.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::with_capacity(mcu_420_input_bits(in_bits));
        for b in 0..4 {
            for idx in 0..64 {
                let vals: Vec<i64> = chunk.iter().map(|c| c.y_blocks[b][idx] as i64).collect();
                push_signed_lanes(&mut lanes, &vals, in_bits);
            }
        }
        for idx in 0..64 {
            let vals: Vec<i64> = chunk.iter().map(|c| c.cb_block[idx] as i64).collect();
            push_signed_lanes(&mut lanes, &vals, in_bits);
        }
        for idx in 0..64 {
            let vals: Vec<i64> = chunk.iter().map(|c| c.cr_block[idx] as i64).collect();
            push_signed_lanes(&mut lanes, &vals, in_bits);
        }
        for idx in 0..36 {
            let vals: Vec<u64> = chunk.iter().map(|c| c.cb_halo[idx] as u64).collect();
            push_unsigned_lanes(&mut lanes, &vals, 8);
        }
        for idx in 0..36 {
            let vals: Vec<u64> = chunk.iter().map(|c| c.cr_halo[idx] as u64).collect();
            push_unsigned_lanes(&mut lanes, &vals, 8);
        }
        let out = circ.eval_batch_64(&lanes, live);
        for (lane_i, case) in chunk.iter().enumerate() {
            for byte_idx in 0..256 * 3 {
                let got = read_unsigned_lane(&out[byte_idx * 8..(byte_idx + 1) * 8], lane_i) as u8;
                assert_eq!(got, case.expect_rgb[byte_idx], "4:2:0 MCU mismatch at byte {byte_idx}");
            }
        }
    }

    // Verify Flock's BlockR1cs::satisfies on one full MCU witness!
    let mut sample = Vec::with_capacity(mcu_420_input_bits(in_bits));
    let c0 = &cases[10];
    for b in 0..4 {
        for &v in &c0.y_blocks[b] {
            push_signed_bits(&mut sample, v as i64, in_bits);
        }
    }
    for &v in &c0.cb_block {
        push_signed_bits(&mut sample, v as i64, in_bits);
    }
    for &v in &c0.cr_block {
        push_signed_bits(&mut sample, v as i64, in_bits);
    }
    for &v in &c0.cb_halo {
        push_unsigned_bits(&mut sample, v as u64, 8);
    }
    for &v in &c0.cr_halo {
        push_unsigned_bits(&mut sample, v as u64, 8);
    }
    circ.verify_r1cs_satisfiability(&sample);
}

#[test]
fn test_mcu_420_14bit() {
    run_mcu_420_tests(IDCT_NOMINAL_BITS);
}

#[test]
fn test_mcu_420_16bit() {
    run_mcu_420_tests(IDCT_I16_BITS);
}

#[test]
fn test_mcu_422_14bit() {
    let in_bits = IDCT_NOMINAL_BITS;
    let circ = CompiledCircuit::compile(mcu_422_input_bits(in_bits), |env, inp| {
        let parsed = unpack_mcu_422_inputs(inp, in_bits);
        mcu_422_pixel_stage(env, &parsed, in_bits)
            .into_iter()
            .flatten()
            .flatten()
            .collect()
    });

    let min_v = -(1i32 << (in_bits - 1));
    let max_v = (1i32 << (in_bits - 1)) - 1;
    let mut rng = SplitMix64::new(0x0422_0014);

    struct Mcu422Case {
        y_blocks: [[i32; 64]; 2],
        cb_block: [i32; 64],
        cr_block: [i32; 64],
        cb_halo: [u8; 16],
        cr_halo: [u8; 16],
        expect_rgb: [u8; 128 * 3],
    }

    let ref_422 = |y_blocks: &[[i32; 64]; 2],
                   cb_block: &[i32; 64],
                   cr_block: &[i32; 64],
                   cb_halo: &[u8; 16],
                   cr_halo: &[u8; 16]|
     -> [u8; 128 * 3] {
        let up = |blk: &[i32; 64], halo: &[u8; 16]| -> Vec<u8> {
            let sp = idct_islow(blk);
            let mut plane = vec![0u8; 24 * 8];
            for r in 0..8 {
                for c in 0..8 {
                    plane[r * 24 + 8 + c] = sp[r * 8 + c];
                }
                plane[r * 24 + 7] = halo[r];
                plane[r * 24 + 16] = halo[8 + r];
            }
            upsample_h2v1_fancy(&plane, 24, 48, 8)
        };
        let cb_u = up(cb_block, cb_halo);
        let cr_u = up(cr_block, cr_halo);
        let mut y_plane = [0u8; 128];
        for bh in 0..2 {
            let sp = idct_islow(&y_blocks[bh]);
            for r in 0..8 {
                for c in 0..8 {
                    y_plane[r * 16 + bh * 8 + c] = sp[r * 8 + c];
                }
            }
        }
        let mut cb_m = [0u8; 128];
        let mut cr_m = [0u8; 128];
        for r in 0..8 {
            for x in 0..16 {
                cb_m[r * 16 + x] = cb_u[r * 48 + 16 + x];
                cr_m[r * 16 + x] = cr_u[r * 48 + 16 + x];
            }
        }
        ycc_planes_to_rgb(&y_plane, &cb_m, &cr_m).try_into().unwrap()
    };

    let mut cases = Vec::with_capacity(2060);
    for &(yv, cbv, crv, hv) in &[
        (0, 0, 0, 0u8),
        (max_v, max_v, max_v, 255),
        (min_v, min_v, min_v, 0),
        (max_v, min_v, max_v, 128),
    ] {
        let y_blocks = [[yv; 64]; 2];
        let cb_block = [cbv; 64];
        let cr_block = [crv; 64];
        let cb_halo = [hv; 16];
        let cr_halo = [255 - hv; 16];
        let expect_rgb = ref_422(&y_blocks, &cb_block, &cr_block, &cb_halo, &cr_halo);
        cases.push(Mcu422Case {
            y_blocks,
            cb_block,
            cr_block,
            cb_halo,
            cr_halo,
            expect_rgb,
        });
    }
    for k in 0..2048 {
        let bits = if k % 2 == 0 { in_bits } else { 10 };
        let gen_blk = |rng: &mut SplitMix64| std::array::from_fn(|_| rng.next_signed(bits));
        let y_blocks = [gen_blk(&mut rng), gen_blk(&mut rng)];
        let cb_block = gen_blk(&mut rng);
        let cr_block = gen_blk(&mut rng);
        let cb_halo = std::array::from_fn(|_| rng.next_u8());
        let cr_halo = std::array::from_fn(|_| rng.next_u8());
        let expect_rgb = ref_422(&y_blocks, &cb_block, &cr_block, &cb_halo, &cr_halo);
        cases.push(Mcu422Case {
            y_blocks,
            cb_block,
            cr_block,
            cb_halo,
            cr_halo,
            expect_rgb,
        });
    }

    for chunk in cases.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::with_capacity(mcu_422_input_bits(in_bits));
        for b in 0..2 {
            for idx in 0..64 {
                let vals: Vec<i64> = chunk.iter().map(|c| c.y_blocks[b][idx] as i64).collect();
                push_signed_lanes(&mut lanes, &vals, in_bits);
            }
        }
        for idx in 0..64 {
            let vals: Vec<i64> = chunk.iter().map(|c| c.cb_block[idx] as i64).collect();
            push_signed_lanes(&mut lanes, &vals, in_bits);
        }
        for idx in 0..64 {
            let vals: Vec<i64> = chunk.iter().map(|c| c.cr_block[idx] as i64).collect();
            push_signed_lanes(&mut lanes, &vals, in_bits);
        }
        for idx in 0..16 {
            let vals: Vec<u64> = chunk.iter().map(|c| c.cb_halo[idx] as u64).collect();
            push_unsigned_lanes(&mut lanes, &vals, 8);
        }
        for idx in 0..16 {
            let vals: Vec<u64> = chunk.iter().map(|c| c.cr_halo[idx] as u64).collect();
            push_unsigned_lanes(&mut lanes, &vals, 8);
        }
        let out = circ.eval_batch_64(&lanes, live);
        for (lane_i, case) in chunk.iter().enumerate() {
            for byte_idx in 0..128 * 3 {
                let got = read_unsigned_lane(&out[byte_idx * 8..(byte_idx + 1) * 8], lane_i) as u8;
                assert_eq!(got, case.expect_rgb[byte_idx], "4:2:2 MCU mismatch at byte {byte_idx}");
            }
        }
    }

    let mut sample = Vec::with_capacity(mcu_422_input_bits(in_bits));
    let c0 = &cases[10];
    for b in 0..2 {
        for &v in &c0.y_blocks[b] {
            push_signed_bits(&mut sample, v as i64, in_bits);
        }
    }
    for &v in &c0.cb_block {
        push_signed_bits(&mut sample, v as i64, in_bits);
    }
    for &v in &c0.cr_block {
        push_signed_bits(&mut sample, v as i64, in_bits);
    }
    for &v in &c0.cb_halo {
        push_unsigned_bits(&mut sample, v as u64, 8);
    }
    for &v in &c0.cr_halo {
        push_unsigned_bits(&mut sample, v as u64, 8);
    }
    circ.verify_r1cs_satisfiability(&sample);
}

#[test]
fn test_mcu_boolean_gate_wrapping() {
    let in_bits = IDCT_NOMINAL_BITS;
    let aligned = CompiledCircuit::compile_aligned(mcu_422_input_bits(in_bits), |env, inp| {
        let parsed = unpack_mcu_422_inputs(inp, in_bits);
        mcu_422_pixel_stage(env, &parsed, in_bits)
            .into_iter()
            .flatten()
            .flatten()
            .collect()
    });
    let _gate = aligned
        .to_boolean_gate("mcu_422_14b", 3)
        .expect("BooleanGate::new must succeed for mcu_422_14b");
}

#[test]
fn test_mcu_420_real_jpeg_end_to_end() {
    let corpus_dir = std::env::var("CORPUS_DIR")
        .or_else(|_| std::env::var("VERBATIM_CORPUS_DIR"))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../corpus/real"));
    let path = corpus_dir.join("pixel10-1.jpg");
    if !path.exists() {
        eprintln!("skipping real JPEG MCU test: {} not present", path.display());
        return;
    }
    let bytes = std::fs::read(&path).expect("read pixel10-1.jpg");
    let parsed = parse::parse_jpeg(&bytes).expect("parse pixel10-1.jpg");
    assert_eq!(parsed.sof.sampling, Sampling::Yuv420);
    let decoded = entropy::decode_ecs(&bytes, &parsed).expect("decode ECS");
    let ref_img = jpeg_ref::reconstruct_rgb(&parsed, &decoded.blocks, jpeg_ref::UpsampleMode::Fancy)
        .expect("reconstruct RGB");

    // Reconstruct chroma planes to supply exact neighbour halos for sampled MCUs (including borders & corners!).
    let mcu_cols = parsed.sof.mcu_cols;
    let mcu_rows = parsed.sof.mcu_rows;
    let cw = mcu_cols * 8;
    let ch = mcu_rows * 8;
    let q_y = &parsed.dqt[parsed.sof.components[0].quant_table_id as usize]
        .as_ref()
        .unwrap()
        .values_zigzag;
    let q_cb = &parsed.dqt[parsed.sof.components[1].quant_table_id as usize]
        .as_ref()
        .unwrap()
        .values_zigzag;
    let q_cr = &parsed.dqt[parsed.sof.components[2].quant_table_id as usize]
        .as_ref()
        .unwrap()
        .values_zigzag;

    let mut cb_plane = vec![0u8; cw * ch];
    let mut cr_plane = vec![0u8; cw * ch];
    for mr in 0..mcu_rows {
        for mc in 0..mcu_cols {
            let base = (mr * mcu_cols + mc) * 6;
            let cb_sp = idct_islow(&dequantize_block(&decoded.blocks[base + 4], q_cb));
            let cr_sp = idct_islow(&dequantize_block(&decoded.blocks[base + 5], q_cr));
            for r in 0..8 {
                let dst = (mr * 8 + r) * cw + mc * 8;
                cb_plane[dst..dst + 8].copy_from_slice(&cb_sp[r * 8..r * 8 + 8]);
                cr_plane[dst..dst + 8].copy_from_slice(&cr_sp[r * 8..r * 8 + 8]);
            }
        }
    }

    // Check 64 real MCUs including all 4 image corners, 4 edges, and 56 interior MCUs!
    let mut coords: Vec<(usize, usize)> = vec![
        (0, 0),
        (0, mcu_cols - 1),
        (mcu_rows - 1, 0),
        (mcu_rows - 1, mcu_cols - 1),
        (0, mcu_cols / 2),
        (mcu_rows - 1, mcu_cols / 2),
        (mcu_rows / 2, 0),
        (mcu_rows / 2, mcu_cols - 1),
    ];
    for k in 0..56 {
        let mr = (k * 17 + 5) % mcu_rows;
        let mc = (k * 23 + 7) % mcu_cols;
        coords.push((mr, mc));
    }

    let in_bits = IDCT_NOMINAL_BITS;
    let circ = CompiledCircuit::compile(mcu_420_input_bits(in_bits), |env, inp| {
        let parsed = unpack_mcu_420_inputs(inp, in_bits);
        mcu_420_pixel_stage(env, &parsed, in_bits)
            .into_iter()
            .flatten()
            .flatten()
            .collect()
    });

    let halo_of = |plane: &[u8], mr: usize, mc: usize| -> [u8; 36] {
        let at = |r: isize, c: isize| -> u8 {
            let rr = r.clamp(0, (ch - 1) as isize) as usize;
            let cc = c.clamp(0, (cw - 1) as isize) as usize;
            plane[rr * cw + cc]
        };
        let r0 = (mr * 8) as isize;
        let c0 = (mc * 8) as isize;
        let mut h = [0u8; 36];
        for c in 0..8 {
            h[c] = at(r0 - 1, c0 + c as isize);
            h[8 + c] = at(r0 + 8, c0 + c as isize);
        }
        for r in 0..8 {
            h[16 + r] = at(r0 + r as isize, c0 - 1);
            h[24 + r] = at(r0 + r as isize, c0 + 8);
        }
        h[32] = at(r0 - 1, c0 - 1);
        h[33] = at(r0 - 1, c0 + 8);
        h[34] = at(r0 + 8, c0 - 1);
        h[35] = at(r0 + 8, c0 + 8);
        h
    };

    let mut y_dq = Vec::with_capacity(64);
    let mut cb_dq = Vec::with_capacity(64);
    let mut cr_dq = Vec::with_capacity(64);
    let mut cb_h = Vec::with_capacity(64);
    let mut cr_h = Vec::with_capacity(64);
    for &(mr, mc) in &coords {
        let base = (mr * mcu_cols + mc) * 6;
        y_dq.push([
            dequantize_block(&decoded.blocks[base], q_y),
            dequantize_block(&decoded.blocks[base + 1], q_y),
            dequantize_block(&decoded.blocks[base + 2], q_y),
            dequantize_block(&decoded.blocks[base + 3], q_y),
        ]);
        cb_dq.push(dequantize_block(&decoded.blocks[base + 4], q_cb));
        cr_dq.push(dequantize_block(&decoded.blocks[base + 5], q_cr));
        cb_h.push(halo_of(&cb_plane, mr, mc));
        cr_h.push(halo_of(&cr_plane, mr, mc));
    }

    let mut lanes = Vec::with_capacity(mcu_420_input_bits(in_bits));
    for b in 0..4 {
        for idx in 0..64 {
            let vals: Vec<i64> = y_dq.iter().map(|y| y[b][idx] as i64).collect();
            push_signed_lanes(&mut lanes, &vals, in_bits);
        }
    }
    for idx in 0..64 {
        let vals: Vec<i64> = cb_dq.iter().map(|c| c[idx] as i64).collect();
        push_signed_lanes(&mut lanes, &vals, in_bits);
    }
    for idx in 0..64 {
        let vals: Vec<i64> = cr_dq.iter().map(|c| c[idx] as i64).collect();
        push_signed_lanes(&mut lanes, &vals, in_bits);
    }
    for idx in 0..36 {
        let vals: Vec<u64> = cb_h.iter().map(|h| h[idx] as u64).collect();
        push_unsigned_lanes(&mut lanes, &vals, 8);
    }
    for idx in 0..36 {
        let vals: Vec<u64> = cr_h.iter().map(|h| h[idx] as u64).collect();
        push_unsigned_lanes(&mut lanes, &vals, 8);
    }

    let out = circ.eval_batch_64(&lanes, u64::MAX);
    let img_w = parsed.sof.width as usize;
    for (lane_i, &(mr, mc)) in coords.iter().enumerate() {
        for y in 0..16 {
            for x in 0..16 {
                let gx = mc * 16 + x;
                let gy = mr * 16 + y;
                let ref_off = (gy * img_w + gx) * 3;
                let pix_off = (y * 16 + x) * 3;
                for ch_i in 0..3 {
                    let b_idx = pix_off + ch_i;
                    let got = read_unsigned_lane(&out[b_idx * 8..(b_idx + 1) * 8], lane_i) as u8;
                    assert_eq!(
                        got, ref_img.data[ref_off + ch_i],
                        "real pixel10-1.jpg MCU({mr},{mc}) pixel ({x},{y}) ch {ch_i} mismatch"
                    );
                }
            }
        }
    }
}
