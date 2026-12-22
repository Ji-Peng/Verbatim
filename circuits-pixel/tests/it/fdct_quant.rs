use std::fs;
use std::path::PathBuf;

use circuits_pixel::fdct::{FDCT_OUT_BITS, FdctPassMode, fdct_1d_pass, fdct_block};
use circuits_pixel::quant::{
    AC_MAG_BITS, COEF_BITS_PER_BLOCK, DC_MAG_BITS, QUANT_BITS, quantize_block_const_err,
    quantize_block_private_err, quantize_check_const, quantize_check_private,
};
use circuits_pixel::mcu_encode::{push_block_sign_mag_bits, push_block_sign_mag_lanes};
use circuits_pixel::{
    BitExpr, CompiledCircuit, push_signed_bits, push_signed_lanes, push_unsigned_bits,
    push_unsigned_lanes, read_signed_lane,
};
use jpeg_ref::downsample::downsample_h2v2;
use jpeg_ref::encode_colour::rgb_to_ycc_planes;
use jpeg_ref::fdct::{
    fdct_1d_pass1, fdct_1d_pass2, fdct_islow, quantize_block_zigzag, quantize_coeff,
};

fn pixel10_path() -> PathBuf {
    let dir = std::env::var("CORPUS_DIR")
        .or_else(|_| std::env::var("VERBATIM_CORPUS_DIR"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../corpus/real"));
    dir.join("pixel10-1.jpg")
}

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
    fn next_range(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as i64
    }
}

#[test]
fn test_fdct_1d_passes_bit_exact_and_r1cs() {
    let mut rng = SplitMix64::new(0xFDCE_1D00);

    // Pass 1 (full 13-bit outputs matching fdct_1d_pass1)
    let p1_lens = std::cell::Cell::new([0usize; 8]);
    let p1_circ = CompiledCircuit::compile(8 * 8, |env, inp| {
        let x: [Vec<BitExpr>; 8] = std::array::from_fn(|k| inp[k * 8..(k + 1) * 8].to_vec());
        let outs = fdct_1d_pass(env, &x, 128, FdctPassMode::Pass1Full);
        p1_lens.set(std::array::from_fn(|k| outs[k].len()));
        outs.into_iter().flatten().collect()
    });
    let p1_lens = p1_lens.get();
    let mut p1_cases: Vec<[i64; 8]> = Vec::with_capacity(2100);
    p1_cases.push([0; 8]);
    p1_cases.push([-128; 8]);
    p1_cases.push([127; 8]);
    for k in 0..8 {
        let mut v = [0i64; 8];
        v[k] = 127;
        p1_cases.push(v);
        v[k] = -128;
        p1_cases.push(v);
    }
    for mask in 0..256 {
        p1_cases.push(std::array::from_fn(|i| if (mask >> i) & 1 != 0 { 127 } else { -128 }));
    }
    for _ in 0..2048 {
        p1_cases.push(std::array::from_fn(|_| rng.next_range(-128, 127)));
    }
    for chunk in p1_cases.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::with_capacity(64);
        for k in 0..8 {
            let vals: Vec<i64> = chunk.iter().map(|c| c[k]).collect();
            push_signed_lanes(&mut lanes, &vals, 8);
        }
        let out = p1_circ.eval_batch_64(&lanes, live);
        for (li, case) in chunk.iter().enumerate() {
            let exp = fdct_1d_pass1(*case);
            let mut off = 0;
            for k in 0..8 {
                let got = read_signed_lane(&out[off..off + p1_lens[k]], li);
                off += p1_lens[k];
                assert_eq!(got, exp[k], "FDCT Pass 1 mismatch at idx {k} for {case:?}");
            }
        }
    }
    let mut s1 = Vec::with_capacity(64);
    for &v in &p1_cases[300] {
        push_signed_bits(&mut s1, v, 8);
    }
    p1_circ.verify_r1cs_satisfiability(&s1);

    // Pass 2 regular (13-bit inputs in [-3769, 3769])
    let p2_lens = std::cell::Cell::new([0usize; 8]);
    let p2_circ = CompiledCircuit::compile(8 * 13, |env, inp| {
        let x: [Vec<BitExpr>; 8] = std::array::from_fn(|k| inp[k * 13..(k + 1) * 13].to_vec());
        let outs = fdct_1d_pass(env, &x, 3769, FdctPassMode::Pass2Regular);
        p2_lens.set(std::array::from_fn(|k| outs[k].len()));
        outs.into_iter().flatten().collect()
    });
    let p2_lens = p2_lens.get();
    let mut p2_cases: Vec<[i64; 8]> = Vec::with_capacity(2100);
    p2_cases.push([0; 8]);
    p2_cases.push([-3769; 8]);
    p2_cases.push([3769; 8]);
    for mask in 0..256 {
        p2_cases.push(std::array::from_fn(|i| if (mask >> i) & 1 != 0 { 3769 } else { -3769 }));
    }
    for _ in 0..2048 {
        p2_cases.push(std::array::from_fn(|_| rng.next_range(-3769, 3769)));
    }
    for chunk in p2_cases.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::with_capacity(8 * 13);
        for k in 0..8 {
            let vals: Vec<i64> = chunk.iter().map(|c| c[k]).collect();
            push_signed_lanes(&mut lanes, &vals, 13);
        }
        let out = p2_circ.eval_batch_64(&lanes, live);
        for (li, case) in chunk.iter().enumerate() {
            let exp = fdct_1d_pass2(*case);
            let mut off = 0;
            for k in 0..8 {
                let got = read_signed_lane(&out[off..off + p2_lens[k]], li);
                off += p2_lens[k];
                assert_eq!(got, exp[k], "FDCT Pass 2 regular mismatch at idx {k}");
            }
        }
    }
    let mut s2 = Vec::with_capacity(8 * 13);
    for &v in &p2_cases[300] {
        push_signed_bits(&mut s2, v, 13);
    }
    p2_circ.verify_r1cs_satisfiability(&s2);

    // Pass 2 col 0/4 shortcut (11-bit unshifted inputs representing multiples of 4)
    let p2c_lens = std::cell::Cell::new([0usize; 8]);
    let p2c_circ = CompiledCircuit::compile(8 * 11, |env, inp| {
        let x: [Vec<BitExpr>; 8] = std::array::from_fn(|k| inp[k * 11..(k + 1) * 11].to_vec());
        let outs = fdct_1d_pass(env, &x, 1024, FdctPassMode::Pass2Col04);
        p2c_lens.set(std::array::from_fn(|k| outs[k].len()));
        outs.into_iter().flatten().collect()
    });
    let p2c_lens = p2c_lens.get();
    let mut p2c_cases: Vec<[i64; 8]> = Vec::with_capacity(2100);
    p2c_cases.push([0; 8]);
    p2c_cases.push([-1024; 8]);
    p2c_cases.push([1016; 8]);
    for _ in 0..2048 {
        p2c_cases.push(std::array::from_fn(|_| rng.next_range(-1024, 1020)));
    }
    for chunk in p2c_cases.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::with_capacity(8 * 11);
        for k in 0..8 {
            let vals: Vec<i64> = chunk.iter().map(|c| c[k]).collect();
            push_signed_lanes(&mut lanes, &vals, 11);
        }
        let out = p2c_circ.eval_batch_64(&lanes, live);
        for (li, case) in chunk.iter().enumerate() {
            let shifted_in: [i64; 8] = case.map(|v| v << 2);
            let exp = fdct_1d_pass2(shifted_in);
            let mut off = 0;
            for k in 0..8 {
                let got = read_signed_lane(&out[off..off + p2c_lens[k]], li);
                off += p2c_lens[k];
                assert_eq!(got, exp[k], "FDCT Pass 2 col04 mismatch at idx {k}");
            }
        }
    }
}

#[test]
fn test_fdct_8x8_block_bit_exact_real_and_r1cs() {
    let circ = CompiledCircuit::compile(64 * 8, |env, inp| {
        let blk: [[BitExpr; 8]; 64] =
            std::array::from_fn(|k| inp[k * 8..(k + 1) * 8].try_into().unwrap());
        fdct_block(env, &blk).into_iter().flatten().collect()
    });
    assert!(
        circ.stats().and_constraints <= 26_000,
        "FDCT 8x8 ANDs {} exceeded 26,000 target",
        circ.stats().and_constraints
    );

    let mut rng = SplitMix64::new(0xFDCE_8888);
    let mut blocks: Vec<[u8; 64]> = Vec::with_capacity(2200);
    // Edge blocks: all 0, all 128, all 255, checkerboard, quadrants, all 64 impulses.
    blocks.push([0; 64]);
    blocks.push([128; 64]);
    blocks.push([255; 64]);
    blocks.push(std::array::from_fn(|i| if (((i / 8) ^ (i % 8)) & 1) == 0 { 0 } else { 255 }));
    blocks.push(std::array::from_fn(|i| if ((i / 8) < 4) ^ ((i % 8) < 4) { 0 } else { 255 }));
    for k in 0..64 {
        let mut b = [128u8; 64];
        b[k] = 255;
        blocks.push(b);
        b[k] = 0;
        blocks.push(b);
    }
    for _ in 0..2048 {
        blocks.push(std::array::from_fn(|_| rng.next_u8()));
    }

    // Real blocks from pixel10-1.jpg (512x512 crop -> Y and downsampled Cb/Cr blocks) if available.
    let pixel10 = pixel10_path();
    if pixel10.is_file() {
        let bytes = fs::read(&pixel10).expect("read pixel10-1.jpg");
        let img = jpeg_ref::decode(&bytes).expect("decode pixel10-1.jpg");
        let w = img.width as usize;
        let x0 = (w / 4).min(w - 512);
        let y0 = ((img.height as usize) / 4).min((img.height as usize) - 512);
        let mut crop = Vec::with_capacity(512 * 512 * 3);
        for r in 0..512 {
            let src = ((y0 + r) * w + x0) * 3;
            crop.extend_from_slice(&img.data[src..src + 512 * 3]);
        }
        let (y_pl, cb_pl, cr_pl) = rgb_to_ycc_planes(&crop);
        let cb_ds = downsample_h2v2(&cb_pl, 512, 512);
        let cr_ds = downsample_h2v2(&cr_pl, 512, 512);
        // Sample 128 real Y blocks + 64 Cb + 64 Cr blocks across the 512x512 crop.
        for idx in (0..64 * 64).step_by(32) {
            let by = idx / 64;
            let bx = idx % 64;
            let mut blk = [0u8; 64];
            for r in 0..8 {
                let s = (by * 8 + r) * 512 + bx * 8;
                blk[r * 8..r * 8 + 8].copy_from_slice(&y_pl[s..s + 8]);
            }
            blocks.push(blk);
        }
        for idx in (0..32 * 32).step_by(16) {
            let by = idx / 32;
            let bx = idx % 32;
            let mut bcb = [0u8; 64];
            let mut bcr = [0u8; 64];
            for r in 0..8 {
                let s = (by * 8 + r) * 256 + bx * 8;
                bcb[r * 8..r * 8 + 8].copy_from_slice(&cb_ds[s..s + 8]);
                bcr[r * 8..r * 8 + 8].copy_from_slice(&cr_ds[s..s + 8]);
            }
            blocks.push(bcb);
            blocks.push(bcr);
        }
    }

    for chunk in blocks.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::with_capacity(64 * 8);
        for k in 0..64 {
            let vals: Vec<u64> = chunk.iter().map(|b| b[k] as u64).collect();
            push_unsigned_lanes(&mut lanes, &vals, 8);
        }
        let out = circ.eval_batch_64(&lanes, live);
        for (li, blk) in chunk.iter().enumerate() {
            let exp = fdct_islow(blk);
            for k in 0..64 {
                let got = read_signed_lane(&out[k * FDCT_OUT_BITS..(k + 1) * FDCT_OUT_BITS], li) as i32;
                assert_eq!(got, exp[k], "FDCT 8x8 mismatch at pos {k}");
            }
        }
    }

    let mut sample = Vec::with_capacity(64 * 8);
    for &px in &blocks[200] {
        push_unsigned_bits(&mut sample, px as u64, 8);
    }
    circ.verify_r1cs_satisfiability(&sample);

    let aligned = CompiledCircuit::compile_aligned(64 * 8, |env, inp| {
        let blk: [[BitExpr; 8]; 64] =
            std::array::from_fn(|k| inp[k * 8..(k + 1) * 8].try_into().unwrap());
        fdct_block(env, &blk).into_iter().flatten().collect()
    });
    aligned
        .to_boolean_gate("fdct_block", 0)
        .expect("BooleanGate::new fdct_block");
}

#[test]
fn test_quantize_const_and_private_positive_and_negative() {
    let mut rng = SplitMix64::new(0x0000_0A47_C0DE);

    // 1. Constant Q checks across pow2 (1, 16, 128) and non-pow2 (3, 11, 12, 99, 171, 255).
    for &(q_val, mag_w) in &[
        (1u8, DC_MAG_BITS),
        (1u8, AC_MAG_BITS),
        (3u8, AC_MAG_BITS),
        (11u8, AC_MAG_BITS),
        (12u8, AC_MAG_BITS),
        (16u8, DC_MAG_BITS),
        (99u8, AC_MAG_BITS),
        (128u8, AC_MAG_BITS),
        (171u8, AC_MAG_BITS),
        (255u8, AC_MAG_BITS),
    ] {
        let circ = CompiledCircuit::compile(FDCT_OUT_BITS + 1 + mag_w, |env, inp| {
            quantize_check_const(
                env,
                &inp[..FDCT_OUT_BITS],
                inp[FDCT_OUT_BITS],
                &inp[FDCT_OUT_BITS + 1..],
                q_val,
            );
            Vec::new()
        });

        let max_valid_d = if q_val == 1 && mag_w == AC_MAG_BITS {
            8160i32
        } else {
            8191i32
        };
        let min_valid_d = if q_val == 1 && mag_w == AC_MAG_BITS {
            -8160i32
        } else {
            -8192i32
        };

        let q_i = q_val as i32;
        let mut ds: Vec<i32> = vec![
            0,
            1,
            -1,
            4 * q_i - 1,
            4 * q_i,
            4 * q_i + 1,
            -(4 * q_i - 1),
            -(4 * q_i),
            -(4 * q_i + 1),
            (12 * q_i - 1).min(max_valid_d),
            (12 * q_i).min(max_valid_d),
            (12 * q_i + 1).min(max_valid_d),
            (-(12 * q_i - 1)).max(min_valid_d),
            (-(12 * q_i)).max(min_valid_d),
            (-(12 * q_i + 1)).max(min_valid_d),
            min_valid_d,
            max_valid_d,
        ];
        for _ in 0..2048 {
            ds.push(rng.next_range(min_valid_d as i64, max_valid_d as i64) as i32);
        }

        // Batch-verify all 2,065 honest cases via bit-sliced WalkPlan!
        for chunk in ds.chunks(64) {
            let n = chunk.len();
            let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
            let mut lanes = Vec::with_capacity(FDCT_OUT_BITS + 1 + mag_w);
            let d_vals: Vec<i64> = chunk.iter().map(|&d| d as i64).collect();
            let q_vals: Vec<i16> = chunk.iter().map(|&d| quantize_coeff(d, q_val as u16)).collect();
            push_signed_lanes(&mut lanes, &d_vals, FDCT_OUT_BITS);
            let mut sign_lane = 0u64;
            let mut mags = Vec::with_capacity(n);
            for (idx, &qv) in q_vals.iter().enumerate() {
                if qv < 0 {
                    sign_lane |= 1u64 << idx;
                }
                mags.push(qv.unsigned_abs() as u64);
            }
            lanes.push(sign_lane);
            push_unsigned_lanes(&mut lanes, &mags, mag_w);
            circ.eval_batch_64(&lanes, live);
        }

        let pack_one = |d: i32, sign: bool, mag: u64| -> Vec<bool> {
            let mut v = Vec::with_capacity(FDCT_OUT_BITS + 1 + mag_w);
            push_signed_bits(&mut v, d as i64, FDCT_OUT_BITS);
            v.push(sign);
            push_unsigned_bits(&mut v, mag, mag_w);
            v
        };

        // Positive R1CS check + negative off-by-one tests (q+1 and q-1) + non-canonical -0!
        for &d in &[0, 4 * q_i, -(4 * q_i), 4 * q_i - 1, -(4 * q_i - 1), max_valid_d, min_valid_d] {
            let q_true = quantize_coeff(d, q_val as u16);
            let good = pack_one(d, q_true < 0, q_true.unsigned_abs() as u64);
            circ.verify_r1cs_satisfiability(&good);

            let max_mag = (1i32 << mag_w) - 1;
            for delta in [-1i32, 1i32] {
                let q_bad = (q_true as i32) + delta;
                if q_bad.abs() <= max_mag {
                    let bad = pack_one(d, q_bad < 0, q_bad.unsigned_abs() as u64);
                    circ.verify_r1cs_rejects(&bad);
                }
            }
            // Non-canonical negative zero (sign = 1, mag = 0) must ALWAYS be rejected!
            let neg_zero = pack_one(d, true, 0);
            circ.verify_r1cs_rejects(&neg_zero);
        }

        // For AC (mag_w = 10) with Q = 1, verify range rejection: dct = -8192 (true q = -1024) has NO valid 10-bit mag!
        if q_val == 1 && mag_w == AC_MAG_BITS {
            for mag_try in [0u64, 1023, 1022] {
                let bad = pack_one(-8192, true, mag_try);
                circ.verify_r1cs_rejects(&bad);
            }
        }
    }

    // 2. Private 8-bit Q check (both DC 1+11 and AC 1+10).
    for &(label, mag_w) in &[("DC", DC_MAG_BITS), ("AC", AC_MAG_BITS)] {
        let circ = CompiledCircuit::compile(FDCT_OUT_BITS + 1 + mag_w + QUANT_BITS, |env, inp| {
            let q_off = FDCT_OUT_BITS + 1 + mag_w;
            quantize_check_private(
                env,
                &inp[..FDCT_OUT_BITS],
                inp[FDCT_OUT_BITS],
                &inp[FDCT_OUT_BITS + 1..q_off],
                &inp[q_off..],
            );
            Vec::new()
        });

        let mut cases: Vec<(i32, u8)> = Vec::with_capacity(2600);
        // Every Q in 1..=255 at exact +/-4*Q ties and boundaries!
        for q in 1u8..=255 {
            let qi = q as i32;
            cases.push((4 * qi, q));
            cases.push((-(4 * qi), q));
            cases.push((4 * qi - 1, q));
            cases.push((-(4 * qi - 1), q));
        }
        if mag_w == DC_MAG_BITS {
            cases.push((-8192, 1));
            cases.push((8128, 1));
            cases.push((-8192, 255));
        } else {
            cases.push((-8160, 1));
            cases.push((8160, 1));
        }
        for _ in 0..2048 {
            let q = rng.next_range(1, 255) as u8;
            let lo = if q == 1 && mag_w == AC_MAG_BITS { -8160 } else { -8192 };
            let hi = if q == 1 && mag_w == AC_MAG_BITS { 8160 } else { 8191 };
            cases.push((rng.next_range(lo, hi) as i32, q));
        }

        for chunk in cases.chunks(64) {
            let n = chunk.len();
            let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
            let mut lanes = Vec::with_capacity(FDCT_OUT_BITS + 1 + mag_w + QUANT_BITS);
            let d_vals: Vec<i64> = chunk.iter().map(|&(d, _)| d as i64).collect();
            let q_entries: Vec<u64> = chunk.iter().map(|&(_, q)| q as u64).collect();
            let q_res: Vec<i16> = chunk
                .iter()
                .map(|&(d, q)| quantize_coeff(d, q as u16))
                .collect();
            push_signed_lanes(&mut lanes, &d_vals, FDCT_OUT_BITS);
            let mut sign_lane = 0u64;
            let mut mags = Vec::with_capacity(n);
            for (idx, &qv) in q_res.iter().enumerate() {
                if qv < 0 {
                    sign_lane |= 1u64 << idx;
                }
                mags.push(qv.unsigned_abs() as u64);
            }
            lanes.push(sign_lane);
            push_unsigned_lanes(&mut lanes, &mags, mag_w);
            push_unsigned_lanes(&mut lanes, &q_entries, QUANT_BITS);
            circ.eval_batch_64(&lanes, live);
        }

        let pack_priv = |d: i32, sign: bool, mag: u64, q: u8| -> Vec<bool> {
            let mut v = Vec::with_capacity(FDCT_OUT_BITS + 1 + mag_w + QUANT_BITS);
            push_signed_bits(&mut v, d as i64, FDCT_OUT_BITS);
            v.push(sign);
            push_unsigned_bits(&mut v, mag, mag_w);
            push_unsigned_bits(&mut v, q as u64, QUANT_BITS);
            v
        };

        // Positive + off-by-one negative + Q=0 + overflow-guard (large m * large Q) negative tests!
        for &(d, q) in &[
            (0i32, 16u8),
            (64, 16),
            (-64, 16),
            (63, 16),
            (-63, 16),
            (8128, 1),
            (-8160, 1),
            (5000, 99),
            (-5000, 255),
        ] {
            let qt = quantize_coeff(d, q as u16);
            circ.verify_r1cs_satisfiability(&pack_priv(d, qt < 0, qt.unsigned_abs() as u64, q));
            let max_mag = (1i32 << mag_w) - 1;
            for delta in [-1i32, 1i32] {
                let qb = (qt as i32) + delta;
                if qb.abs() <= max_mag {
                    circ.verify_r1cs_rejects(&pack_priv(d, qb < 0, qb.unsigned_abs() as u64, q));
                }
            }
            // Non-canonical -0
            circ.verify_r1cs_rejects(&pack_priv(d, true, 0, q));
        }
        // Q == 0 must be rejected!
        circ.verify_r1cs_rejects(&pack_priv(0, false, 0, 0));
        // Adversarial huge m * Q trying to wrap 16-bit arithmetic (e.g., m=1023, Q=255 -> 260,865)
        circ.verify_r1cs_rejects(&pack_priv(0, false, (1u64 << mag_w) - 1, 255));
        circ.verify_r1cs_rejects(&pack_priv(4096, false, 512, 16));

        // Aligned BooleanGate check
        let aligned =
            CompiledCircuit::compile_aligned(FDCT_OUT_BITS + 1 + mag_w + QUANT_BITS, |env, inp| {
                let q_off = FDCT_OUT_BITS + 1 + mag_w;
                quantize_check_private(
                    env,
                    &inp[..FDCT_OUT_BITS],
                    inp[FDCT_OUT_BITS],
                    &inp[FDCT_OUT_BITS + 1..q_off],
                    &inp[q_off..],
                );
                Vec::new()
            });
        aligned
            .to_boolean_gate(&format!("quantize_private_{label}"), 0)
            .expect("BooleanGate::new quantize_private");
    }

    // 3. Full 64-coeff block quantization check (const & private)
    let annex_k_y: [u8; 64] = [
        16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16, 19, 24, 40,
        26, 24, 22, 22, 24, 49, 35, 37, 29, 40, 58, 51, 61, 60, 57, 51,
        56, 55, 64, 72, 92, 78, 64, 68, 87, 69, 55, 56, 80, 109, 81, 87,
        95, 98, 103, 104, 103, 62, 77, 113, 121, 112, 100, 120, 92, 101, 103, 99,
    ];
    let dqt_u16: [u16; 64] = annex_k_y.map(|x| x as u16);

    let blk_const = CompiledCircuit::compile(64 * FDCT_OUT_BITS + COEF_BITS_PER_BLOCK, |e, i| {
        let dct: [Vec<BitExpr>; 64] =
            std::array::from_fn(|k| i[k * FDCT_OUT_BITS..(k + 1) * FDCT_OUT_BITS].to_vec());
        let err = quantize_block_const_err(e, &dct, &i[64 * FDCT_OUT_BITS..], &annex_k_y);
        e.assert_zero(err);
        Vec::new()
    });
    let blk_priv = CompiledCircuit::compile(
        64 * FDCT_OUT_BITS + COEF_BITS_PER_BLOCK + 64 * QUANT_BITS,
        |e, i| {
            let dct: [Vec<BitExpr>; 64] =
                std::array::from_fn(|k| i[k * FDCT_OUT_BITS..(k + 1) * FDCT_OUT_BITS].to_vec());
            let coef_off = 64 * FDCT_OUT_BITS;
            let dqt_off = coef_off + COEF_BITS_PER_BLOCK;
            let dqt: [[BitExpr; QUANT_BITS]; 64] = std::array::from_fn(|k| {
                i[dqt_off + k * QUANT_BITS..dqt_off + (k + 1) * QUANT_BITS]
                    .try_into()
                    .unwrap()
            });
            let err = quantize_block_private_err(e, &dct, &i[coef_off..dqt_off], &dqt, true);
            e.assert_zero(err);
            Vec::new()
        },
    );

    let mut dcts: Vec<[i32; 64]> = Vec::with_capacity(128);
    for _ in 0..128 {
        let blk: [u8; 64] = std::array::from_fn(|_| rng.next_u8());
        dcts.push(fdct_islow(&blk));
    }
    for chunk in dcts.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let qblks: Vec<[i16; 64]> = chunk
            .iter()
            .map(|d| quantize_block_zigzag(d, &dqt_u16))
            .collect();
        let mut lanes = Vec::with_capacity(64 * FDCT_OUT_BITS + COEF_BITS_PER_BLOCK);
        for k in 0..64 {
            let vals: Vec<i64> = chunk.iter().map(|d| d[k] as i64).collect();
            push_signed_lanes(&mut lanes, &vals, FDCT_OUT_BITS);
        }
        push_block_sign_mag_lanes(&mut lanes, &qblks);
        blk_const.eval_batch_64(&lanes, live);

        for z in 0..64 {
            let vals = vec![annex_k_y[z] as u64; n];
            push_unsigned_lanes(&mut lanes, &vals, QUANT_BITS);
        }
        blk_priv.eval_batch_64(&lanes, live);
    }

    // Single-block R1CS positive & off-by-one negative check!
    let mut sample_c = Vec::new();
    let q0 = quantize_block_zigzag(&dcts[0], &dqt_u16);
    for &v in &dcts[0] {
        push_signed_bits(&mut sample_c, v as i64, FDCT_OUT_BITS);
    }
    push_block_sign_mag_bits(&mut sample_c, &q0);
    blk_const.verify_r1cs_satisfiability(&sample_c);
    let mut q0_bad = q0;
    q0_bad[7] += 1;
    let mut sample_c_bad = Vec::new();
    for &v in &dcts[0] {
        push_signed_bits(&mut sample_c_bad, v as i64, FDCT_OUT_BITS);
    }
    push_block_sign_mag_bits(&mut sample_c_bad, &q0_bad);
    blk_const.verify_r1cs_rejects(&sample_c_bad);

    let mut sample_p = sample_c.clone();
    for &q in &annex_k_y {
        push_unsigned_bits(&mut sample_p, q as u64, QUANT_BITS);
    }
    blk_priv.verify_r1cs_satisfiability(&sample_p);
}
