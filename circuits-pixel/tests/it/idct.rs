
use circuits_pixel::idct::{
    IDCT_ADVERSARIAL_BITS, IDCT_I16_BITS, IDCT_NOMINAL_BITS, IdctWidths, idct_1d_pass, idct_block,
    idct_block_bounded,
};
use circuits_pixel::{
    BitExpr, CompiledCircuit, push_signed_bits, push_signed_lanes, read_signed_lane,
    read_unsigned_lane,
};
use jpeg_ref::entropy;
use jpeg_ref::idct::{dequantize_block, idct_islow};
use jpeg_ref::parse;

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
}

fn compile_idct(in_bits: usize) -> CompiledCircuit {
    CompiledCircuit::compile(64 * in_bits, |env, inp| {
        let block: [Vec<BitExpr>; 64] =
            std::array::from_fn(|i| inp[i * in_bits..(i + 1) * in_bits].to_vec());
        idct_block(env, &block, in_bits)
            .into_iter()
            .flatten()
            .collect()
    })
}

fn check_idct_blocks(circ: &CompiledCircuit, in_bits: usize, blocks: &[[i32; 64]]) {
    for chunk in blocks.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::with_capacity(64 * in_bits);
        for coeff_idx in 0..64 {
            let vals: Vec<i64> = chunk.iter().map(|b| b[coeff_idx] as i64).collect();
            push_signed_lanes(&mut lanes, &vals, in_bits);
        }
        let out = circ.eval_batch_64(&lanes, live);
        for (lane_i, blk) in chunk.iter().enumerate() {
            let expect = idct_islow(blk);
            for pix in 0..64 {
                let got = read_unsigned_lane(&out[pix * 8..(pix + 1) * 8], lane_i) as u8;
                assert_eq!(
                    got, expect[pix],
                    "IDCT({in_bits}b) mismatch at pix {pix}: got {got}, expect {}",
                    expect[pix]
                );
            }
        }
    }
}

fn build_edge_and_random_blocks(in_bits: usize, seed: u64) -> Vec<[i32; 64]> {
    let min_v = -(1i32 << (in_bits - 1));
    let max_v = (1i32 << (in_bits - 1)) - 1;
    let mut blocks = Vec::with_capacity(2200);

    // Edge cases: all zero, all min, all max, DC-only (tests zero-column shortcut identity!).
    blocks.push([0; 64]);
    blocks.push([min_v; 64]);
    blocks.push([max_v; 64]);
    for dc in [min_v, -1024, -1, 1, 1023, max_v] {
        let mut b = [0; 64];
        b[0] = dc;
        blocks.push(b);
    }
    // Zero-column blocks: only row 0 populated across all 8 columns (verifies zero-AC-column identity).
    let mut dc_row = [0; 64];
    for c in 0..8 {
        dc_row[c] = if c % 2 == 0 { 500 } else { -500 };
    }
    blocks.push(dc_row);
    // Single-impulse at every position (r, c).
    for idx in 0..64 {
        let mut b = [0; 64];
        b[idx] = max_v;
        blocks.push(b);
    }
    // Checkerboard min/max.
    let mut chk = [0; 64];
    for i in 0..64 {
        chk[i] = if (i / 8 + i % 8) % 2 == 0 { max_v } else { min_v };
    }
    blocks.push(chk);

    let mut rng = SplitMix64::new(seed);
    // 1024 full-range adversarial random blocks + 1024 sparse/JPEG-like random blocks.
    for _ in 0..1024 {
        let mut b = [0; 64];
        for v in &mut b {
            *v = rng.next_signed(in_bits);
        }
        blocks.push(b);
    }
    for _ in 0..1024 {
        let mut b = [0; 64];
        let active = (rng.next_u64() % 16) as usize + 1;
        for i in 0..active {
            // Mix full-range and small values to exercise rounding boundaries.
            b[i] = rng.next_signed(in_bits.min(11));
        }
        blocks.push(b);
    }
    blocks
}

#[test]
fn test_idct_1d_passes_bit_exact() {
    // Reference 1-D islow butterfly matching jpeg-ref::idct::idct_1d_islow.
    let ref_1d = |x: [i64; 8]| -> [i64; 8] {
        use jpeg_ref::idct::*;
        let z2 = x[2];
        let z3 = x[6];
        let z1 = (z2 + z3) * FIX_0_541196100;
        let tmp2 = z1 + z3 * (-FIX_1_847759065);
        let tmp3 = z1 + z2 * FIX_0_765366865;
        let tmp0 = (x[0] + x[4]) << CONST_BITS;
        let tmp1 = (x[0] - x[4]) << CONST_BITS;
        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        let (o0, o1, o2, o3) = (x[7], x[5], x[3], x[1]);
        let oz1 = (o0 + o3) * (-FIX_0_899976223);
        let oz2 = (o1 + o2) * (-FIX_2_562915447);
        let oz5 = (o0 + o1 + o2 + o3) * FIX_1_175875602;
        let oz3 = (o0 + o2) * (-FIX_1_961570560) + oz5;
        let oz4 = (o1 + o3) * (-FIX_0_390180644) + oz5;
        let t0 = o0 * FIX_0_298631336 + oz1 + oz3;
        let t1 = o1 * FIX_2_053119869 + oz2 + oz4;
        let t2 = o2 * FIX_3_072711026 + oz2 + oz3;
        let t3 = o3 * FIX_1_501321110 + oz1 + oz4;
        [
            tmp10 + t3,
            tmp11 + t2,
            tmp12 + t1,
            tmp13 + t0,
            tmp13 - t0,
            tmp12 - t1,
            tmp11 - t2,
            tmp10 - t3,
        ]
    };

    let w = IdctWidths::for_input_bits(IDCT_NOMINAL_BITS);
    let p1 = CompiledCircuit::compile(8 * IDCT_NOMINAL_BITS, |env, inp| {
        let x: [Vec<BitExpr>; 8] = std::array::from_fn(|k| {
            inp[k * IDCT_NOMINAL_BITS..(k + 1) * IDCT_NOMINAL_BITS].to_vec()
        });
        idct_1d_pass(env, &x, w.max_in, false)
            .into_iter()
            .flatten()
            .collect()
    });
    let p2 = CompiledCircuit::compile(8 * w.ws_bits, |env, inp| {
        let x: [Vec<BitExpr>; 8] =
            std::array::from_fn(|k| inp[k * w.ws_bits..(k + 1) * w.ws_bits].to_vec());
        idct_1d_pass(env, &x, w.max_ws, true)
            .into_iter()
            .flatten()
            .collect()
    });

    let mut rng = SplitMix64::new(0x1D00_1D00);
    let min14 = -(1i64 << 13);
    let max14 = (1i64 << 13) - 1;
    let mut vecs1: Vec<[i64; 8]> = vec![[0; 8], [min14; 8], [max14; 8], [max14, 0, 0, 0, 0, 0, 0, 0]];
    for _ in 0..2048 {
        vecs1.push(std::array::from_fn(|_| rng.next_signed(IDCT_NOMINAL_BITS) as i64));
    }
    for chunk in vecs1.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::new();
        for k in 0..8 {
            let vals: Vec<i64> = chunk.iter().map(|v| v[k]).collect();
            push_signed_lanes(&mut lanes, &vals, IDCT_NOMINAL_BITS);
        }
        let out = p1.eval_batch_64(&lanes, live);
        for (i, v) in chunk.iter().enumerate() {
            let expect = ref_1d(*v);
            for k in 0..8 {
                let got = read_signed_lane(&out[k * w.ws_bits..(k + 1) * w.ws_bits], i);
                assert_eq!(got, jpeg_ref::idct::descale(expect[k], 11));
            }
        }
    }
    let mut s1 = Vec::new();
    for &v in &vecs1[10] {
        push_signed_bits(&mut s1, v, IDCT_NOMINAL_BITS);
    }
    p1.verify_r1cs_satisfiability(&s1);

    let min_ws = -w.max_ws as i64;
    let max_ws = w.max_ws as i64;
    let mut vecs2: Vec<[i64; 8]> = vec![[0; 8], [min_ws; 8], [max_ws; 8]];
    for _ in 0..2048 {
        vecs2.push(std::array::from_fn(|_| {
            (rng.next_signed(w.ws_bits) as i64).clamp(min_ws, max_ws)
        }));
    }
    for chunk in vecs2.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::new();
        for k in 0..8 {
            let vals: Vec<i64> = chunk.iter().map(|v| v[k]).collect();
            push_signed_lanes(&mut lanes, &vals, w.ws_bits);
        }
        let out = p2.eval_batch_64(&lanes, live);
        for (i, v) in chunk.iter().enumerate() {
            let expect = ref_1d(*v);
            for k in 0..8 {
                let got =
                    read_signed_lane(&out[k * w.pass2_out_bits..(k + 1) * w.pass2_out_bits], i);
                assert_eq!(got, jpeg_ref::idct::descale(expect[k], 18) + 128);
            }
        }
    }
    let mut s2 = Vec::new();
    for &v in &vecs2[10] {
        push_signed_bits(&mut s2, v, w.ws_bits);
    }
    p2.verify_r1cs_satisfiability(&s2);
}

#[test]
fn test_idct_nominal_14bit_and_r1cs() {
    let circ = compile_idct(IDCT_NOMINAL_BITS);
    assert!(
        circ.stats().and_constraints < 30_000,
        "14-bit IDCT ANDs {} exceeded 30,000 stretch goal",
        circ.stats().and_constraints
    );
    let blocks = build_edge_and_random_blocks(IDCT_NOMINAL_BITS, 0x1DC7_0014);
    check_idct_blocks(&circ, IDCT_NOMINAL_BITS, &blocks);

    let mut sample = Vec::new();
    for &c in &blocks[100] {
        push_signed_bits(&mut sample, c as i64, IDCT_NOMINAL_BITS);
    }
    circ.verify_r1cs_satisfiability(&sample);

    let aligned = CompiledCircuit::compile_aligned(64 * IDCT_NOMINAL_BITS, |env, inp| {
        let block: [Vec<BitExpr>; 64] = std::array::from_fn(|i| {
            inp[i * IDCT_NOMINAL_BITS..(i + 1) * IDCT_NOMINAL_BITS].to_vec()
        });
        idct_block(env, &block, IDCT_NOMINAL_BITS)
            .into_iter()
            .flatten()
            .collect()
    });
    let _gate = aligned
        .to_boolean_gate("idct_block_14b", 3)
        .expect("BooleanGate::new must succeed for idct_block_14b");
}

#[test]
fn test_idct_i16_16bit_and_r1cs() {
    let circ = compile_idct(IDCT_I16_BITS);
    assert!(
        circ.stats().and_constraints < 30_000,
        "16-bit IDCT ANDs {} exceeded 30,000 stretch goal",
        circ.stats().and_constraints
    );
    let blocks = build_edge_and_random_blocks(IDCT_I16_BITS, 0x1DC7_0016);
    check_idct_blocks(&circ, IDCT_I16_BITS, &blocks);

    let mut sample = Vec::new();
    for &c in &blocks[100] {
        push_signed_bits(&mut sample, c as i64, IDCT_I16_BITS);
    }
    circ.verify_r1cs_satisfiability(&sample);
}

#[test]
fn test_idct_adversarial_20bit_and_r1cs() {
    let circ = compile_idct(IDCT_ADVERSARIAL_BITS);
    assert!(
        circ.stats().and_constraints < 45_000,
        "20-bit IDCT ANDs {} exceeded 45,000 target",
        circ.stats().and_constraints
    );
    let blocks = build_edge_and_random_blocks(IDCT_ADVERSARIAL_BITS, 0x1DC7_0020);
    check_idct_blocks(&circ, IDCT_ADVERSARIAL_BITS, &blocks);

    let mut sample = Vec::new();
    for &c in &blocks[100] {
        push_signed_bits(&mut sample, c as i64, IDCT_ADVERSARIAL_BITS);
    }
    circ.verify_r1cs_satisfiability(&sample);
}

#[test]
fn test_idct_real_jpeg_pixel10_blocks() {
    let corpus_dir = std::env::var("CORPUS_DIR")
        .or_else(|_| std::env::var("VERBATIM_CORPUS_DIR"))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../corpus/real"));
    let path = corpus_dir.join("pixel10-1.jpg");
    if !path.exists() {
        eprintln!("skipping real JPEG IDCT test: {} not present", path.display());
        return;
    }
    let bytes = std::fs::read(&path).expect("read pixel10-1.jpg");
    let parsed = parse::parse_jpeg(&bytes).expect("parse pixel10-1.jpg");
    let decoded = entropy::decode_ecs(&bytes, &parsed).expect("decode ECS");

    // Collect >= 6400 real dequantized blocks (both luma and chroma) across the whole image.
    let mut qtables = Vec::new();
    for comp in &parsed.sof.components {
        qtables.push(&parsed.dqt[comp.quant_table_id as usize].as_ref().unwrap().values_zigzag);
    }

    let mut real_blocks: Vec<[i32; 64]> = Vec::new();
    let mut min_dq = i32::MAX;
    let mut max_dq = i32::MIN;
    let mut block_cursor = 0usize;
    let total_mcus = parsed.sof.mcu_count;
    // Sample MCUs evenly across the image so we cover diverse sky/edge/texture regions.
    let target_blocks = 6400usize;
    let stride = (total_mcus / (target_blocks / 6).max(1)).max(1);
    for mcu_idx in 0..total_mcus {
        let take_mcu = (mcu_idx % stride == 0) && real_blocks.len() < target_blocks;
        for sc in &parsed.sos.components {
            let comp = &parsed.sof.components[sc.sof_index];
            let count = (comp.h_sampling as usize) * (comp.v_sampling as usize);
            let qtab = qtables[sc.sof_index];
            for _ in 0..count {
                let dq = dequantize_block(&decoded.blocks[block_cursor], qtab);
                block_cursor += 1;
                for &v in &dq {
                    min_dq = min_dq.min(v);
                    max_dq = max_dq.max(v);
                }
                if take_mcu {
                    real_blocks.push(dq);
                }
            }
        }
    }
    eprintln!(
        "pixel10-1.jpg: {} total blocks, dequant range [{min_dq}, {max_dq}], checked {} blocks",
        block_cursor,
        real_blocks.len()
    );
    assert!(real_blocks.len() >= 5000);
    assert!(
        min_dq >= -(1 << (IDCT_NOMINAL_BITS - 1)) && max_dq < (1 << (IDCT_NOMINAL_BITS - 1)),
        "real image dequantized range [{min_dq}, {max_dq}] exceeds 14-bit nominal width"
    );

    let circ = compile_idct(IDCT_NOMINAL_BITS);
    check_idct_blocks(&circ, IDCT_NOMINAL_BITS, &real_blocks);
}

#[test]
fn test_idct_block_bounded_worst_case() {
    use circuits_pixel::arith::bits_needed_signed;

    // Mixed per-entry magnitude bounds: 11-bit (1023), 12-bit (2040..2047), and zero entries.
    let max_in: [i128; 64] = std::array::from_fn(|i| match i % 5 {
        0 => 1023,
        1 => 2046,
        2 => 2040,
        3 => 2047,
        _ => 1023,
    });
    let widths: [usize; 64] = std::array::from_fn(|i| bits_needed_signed(-max_in[i], max_in[i]));
    let total_in: usize = widths.iter().sum();

    let circ = CompiledCircuit::compile(total_in, |env, inp| {
        let mut off = 0usize;
        let block: [Vec<BitExpr>; 64] = std::array::from_fn(|i| {
            let w = widths[i];
            let v = inp[off..off + w].to_vec();
            off += w;
            v
        });
        idct_block_bounded(env, &block, &max_in)
            .into_iter()
            .flatten()
            .collect()
    });

    let mut blocks: Vec<[i32; 64]> = vec![
        [0; 64],
        std::array::from_fn(|i| max_in[i] as i32),
        std::array::from_fn(|i| -(max_in[i] as i32)),
        std::array::from_fn(|i| if (i / 8 + i % 8) % 2 == 0 { max_in[i] as i32 } else { -(max_in[i] as i32) }),
        std::array::from_fn(|i| if i % 2 == 0 { max_in[i] as i32 } else { -(max_in[i] as i32) }),
    ];
    let mut rng = SplitMix64::new(0x55AA_33CC_1234_5678);
    for _ in 0..128 {
        blocks.push(std::array::from_fn(|i| {
            let m = max_in[i] as u64;
            (rng.next_u64() % (2 * m + 1)) as i32 - m as i32
        }));
    }

    for chunk in blocks.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::with_capacity(total_in);
        for coeff_idx in 0..64 {
            let vals: Vec<i64> = chunk.iter().map(|b| b[coeff_idx] as i64).collect();
            push_signed_lanes(&mut lanes, &vals, widths[coeff_idx]);
        }
        let out = circ.eval_batch_64(&lanes, live);
        for (lane_i, blk) in chunk.iter().enumerate() {
            let expect = idct_islow(blk);
            for pix in 0..64 {
                let got = read_unsigned_lane(&out[pix * 8..(pix + 1) * 8], lane_i) as u8;
                assert_eq!(got, expect[pix], "bounded IDCT mismatch at pix {pix}");
            }
        }
    }
}
