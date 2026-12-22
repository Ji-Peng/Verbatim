use circuits_pixel::downsample::{downsample_h2v1_mcu, downsample_h2v2_mcu};
use circuits_pixel::encode_colour::rgb_to_ycbcr;
use circuits_pixel::{
    BitExpr, CompiledCircuit, push_unsigned_bits, push_unsigned_lanes, read_unsigned_lane,
};
use jpeg_ref::downsample::{downsample_h2v1_mcu as ref_h2v1, downsample_h2v2_mcu as ref_h2v2};
use jpeg_ref::encode_colour::RgbYccTables;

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
fn test_rgb_to_ycbcr_bit_exact_and_r1cs() {
    let circ = CompiledCircuit::compile(24, |env, inp| {
        let r: [BitExpr; 8] = inp[0..8].try_into().unwrap();
        let g: [BitExpr; 8] = inp[8..16].try_into().unwrap();
        let b: [BitExpr; 8] = inp[16..24].try_into().unwrap();
        rgb_to_ycbcr(env, &r, &g, &b).into_iter().flatten().collect()
    });
    assert!(
        circ.stats().and_constraints <= 250,
        "RGB->YCbCr ANDs {} exceeded 250 target",
        circ.stats().and_constraints
    );

    let tables = RgbYccTables::new();
    let mut rng = SplitMix64::new(0xC010_E4C0);
    let mut cases: Vec<[u8; 3]> = Vec::with_capacity(4200);

    // Exhaustive cube corners and axis boundaries (all 27 combos of {0, 128, 255}) + all 256 grays + pure channels.
    for &r in &[0u8, 1, 127, 128, 254, 255] {
        for &g in &[0u8, 1, 127, 128, 254, 255] {
            for &b in &[0u8, 1, 127, 128, 254, 255] {
                cases.push([r, g, b]);
            }
        }
    }
    for v in 0u8..=255 {
        cases.push([v, v, v]);
        cases.push([v, 0, 255 - v]);
        cases.push([255 - v, v, 0]);
        cases.push([0, 255 - v, v]);
    }
    for _ in 0..3000 {
        cases.push([rng.next_u8(), rng.next_u8(), rng.next_u8()]);
    }

    for chunk in cases.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::with_capacity(24);
        let rs: Vec<u64> = chunk.iter().map(|p| p[0] as u64).collect();
        let gs: Vec<u64> = chunk.iter().map(|p| p[1] as u64).collect();
        let bs: Vec<u64> = chunk.iter().map(|p| p[2] as u64).collect();
        push_unsigned_lanes(&mut lanes, &rs, 8);
        push_unsigned_lanes(&mut lanes, &gs, 8);
        push_unsigned_lanes(&mut lanes, &bs, 8);
        let out = circ.eval_batch_64(&lanes, live);
        for (i, &[r, g, b]) in chunk.iter().enumerate() {
            let got = [
                read_unsigned_lane(&out[0..8], i) as u8,
                read_unsigned_lane(&out[8..16], i) as u8,
                read_unsigned_lane(&out[16..24], i) as u8,
            ];
            let exp = tables.rgb_to_ycc(r, g, b);
            assert_eq!(got, exp, "RGB->YCbCr mismatch at ({r},{g},{b})");
        }
    }

    // Exhaustively verify the reduced-shift Cb and Cr algebraic identities across all 256^3 RGB?
    // Verify via the exact (d_rg, d_bg) domain (all 16,777,216 RGB triples in fast Rust loop!).
    for r in 0u16..256 {
        for g in 0u16..256 {
            let d_rg = (r as i32) - (g as i32);
            let m9 = 9 * d_rg;
            let m153 = 17 * m9;
            for b in 0u16..256 {
                let d_bg = (b as i32) - (g as i32);
                let m7 = 7 * d_bg;
                let m111 = (m7 << 4) - d_bg;
                let y = (((g as i32) << 16) + (m153 << 7) + m9 + (d_rg << 1) + (m111 << 6) + m111 + (d_bg << 8) + 32768) >> 16;
                let cb = ((d_bg << 14) - (m153 << 5) - m153 - (d_rg << 9) + (d_rg << 5) + 16351 + (128 << 15)) >> 15;
                let cr = ((d_rg << 15) - (m111 << 6) + (m111 << 4) - d_bg + 32703 + (128 << 16)) >> 16;
                let exp = tables.rgb_to_ycc(r as u8, g as u8, b as u8);
                debug_assert_eq!([y as u8, cb as u8, cr as u8], exp);
                assert_eq!([y, cb, cr], [exp[0] as i32, exp[1] as i32, exp[2] as i32]);
            }
        }
    }

    // R1CS satisfiability + corruption rejection + BooleanGate wrapping.
    let mut sample = Vec::with_capacity(24);
    push_unsigned_bits(&mut sample, 197, 8);
    push_unsigned_bits(&mut sample, 43, 8);
    push_unsigned_bits(&mut sample, 229, 8);
    circ.verify_r1cs_satisfiability(&sample);

    let aligned = CompiledCircuit::compile_aligned(24, |env, inp| {
        let r: [BitExpr; 8] = inp[0..8].try_into().unwrap();
        let g: [BitExpr; 8] = inp[8..16].try_into().unwrap();
        let b: [BitExpr; 8] = inp[16..24].try_into().unwrap();
        rgb_to_ycbcr(env, &r, &g, &b).into_iter().flatten().collect()
    });
    aligned
        .to_boolean_gate("rgb_to_ycbcr", 0)
        .expect("BooleanGate::new must succeed");
}

#[test]
fn test_downsample_h2v1_and_h2v2_bit_exact_and_r1cs() {
    let mut rng = SplitMix64::new(0xD000_5A49);

    // 1. h2v1 (16x8 -> 8x8)
    let circ_h2v1 = CompiledCircuit::compile(128 * 8, |env, inp| {
        let tile: [[BitExpr; 8]; 128] =
            std::array::from_fn(|k| inp[k * 8..(k + 1) * 8].try_into().unwrap());
        downsample_h2v1_mcu(env, &tile)
            .into_iter()
            .flatten()
            .collect()
    });

    let mut cases_1: Vec<[u8; 128]> = Vec::with_capacity(2060);
    for &v in &[0u8, 1, 127, 128, 254, 255] {
        cases_1.push([v; 128]);
    }
    cases_1.push(std::array::from_fn(|i| if (i & 1) == 0 { 0 } else { 255 }));
    cases_1.push(std::array::from_fn(|i| if (i & 1) == 0 { 255 } else { 0 }));
    cases_1.push(std::array::from_fn(|i| (i * 2) as u8));
    for _ in 0..2048 {
        cases_1.push(std::array::from_fn(|_| rng.next_u8()));
    }

    for chunk in cases_1.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::with_capacity(128 * 8);
        for k in 0..128 {
            let vals: Vec<u64> = chunk.iter().map(|t| t[k] as u64).collect();
            push_unsigned_lanes(&mut lanes, &vals, 8);
        }
        let out = circ_h2v1.eval_batch_64(&lanes, live);
        for (li, tile) in chunk.iter().enumerate() {
            let exp = ref_h2v1(tile);
            for k in 0..64 {
                let got = read_unsigned_lane(&out[k * 8..(k + 1) * 8], li) as u8;
                assert_eq!(got, exp[k], "h2v1 mismatch at pixel {k}");
            }
        }
    }

    let mut sample1 = Vec::with_capacity(128 * 8);
    for &b in &cases_1[12] {
        push_unsigned_bits(&mut sample1, b as u64, 8);
    }
    circ_h2v1.verify_r1cs_satisfiability(&sample1);

    let aligned_h2v1 = CompiledCircuit::compile_aligned(128 * 8, |env, inp| {
        let tile: [[BitExpr; 8]; 128] =
            std::array::from_fn(|k| inp[k * 8..(k + 1) * 8].try_into().unwrap());
        downsample_h2v1_mcu(env, &tile)
            .into_iter()
            .flatten()
            .collect()
    });
    aligned_h2v1
        .to_boolean_gate("downsample_h2v1_mcu", 0)
        .expect("BooleanGate::new h2v1");

    // 2. h2v2 (16x16 -> 8x8)
    let circ_h2v2 = CompiledCircuit::compile(256 * 8, |env, inp| {
        let tile: [[BitExpr; 8]; 256] =
            std::array::from_fn(|k| inp[k * 8..(k + 1) * 8].try_into().unwrap());
        downsample_h2v2_mcu(env, &tile)
            .into_iter()
            .flatten()
            .collect()
    });

    let mut cases_2: Vec<[u8; 256]> = Vec::with_capacity(2060);
    for &v in &[0u8, 1, 127, 128, 254, 255] {
        cases_2.push([v; 256]);
    }
    cases_2.push(std::array::from_fn(|i| {
        if (((i / 16) ^ (i % 16)) & 1) == 0 { 0 } else { 255 }
    }));
    cases_2.push(std::array::from_fn(|i| i as u8));
    for _ in 0..2048 {
        cases_2.push(std::array::from_fn(|_| rng.next_u8()));
    }

    for chunk in cases_2.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::with_capacity(256 * 8);
        for k in 0..256 {
            let vals: Vec<u64> = chunk.iter().map(|t| t[k] as u64).collect();
            push_unsigned_lanes(&mut lanes, &vals, 8);
        }
        let out = circ_h2v2.eval_batch_64(&lanes, live);
        for (li, tile) in chunk.iter().enumerate() {
            let exp = ref_h2v2(tile);
            for k in 0..64 {
                let got = read_unsigned_lane(&out[k * 8..(k + 1) * 8], li) as u8;
                assert_eq!(got, exp[k], "h2v2 mismatch at pixel {k}");
            }
        }
    }

    let mut sample2 = Vec::with_capacity(256 * 8);
    for &b in &cases_2[12] {
        push_unsigned_bits(&mut sample2, b as u64, 8);
    }
    circ_h2v2.verify_r1cs_satisfiability(&sample2);

    let aligned_h2v2 = CompiledCircuit::compile_aligned(256 * 8, |env, inp| {
        let tile: [[BitExpr; 8]; 256] =
            std::array::from_fn(|k| inp[k * 8..(k + 1) * 8].try_into().unwrap());
        downsample_h2v2_mcu(env, &tile)
            .into_iter()
            .flatten()
            .collect()
    });
    aligned_h2v2
        .to_boolean_gate("downsample_h2v2_mcu", 0)
        .expect("BooleanGate::new h2v2");
}
