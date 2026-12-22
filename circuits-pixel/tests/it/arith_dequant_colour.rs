use circuits_pixel::arith::{
    BitHeap, add_mod, add_signed_exact, add_unsigned_exact, butterfly_signed,
    clamp_s10_ge_neg256_to_u8, clamp_signed_to_u8, descale_heap, full_adder, half_adder,
    lt_signed, lt_unsigned, sub_mod, sub_signed_exact,
};
use circuits_pixel::colour::ycbcr_to_rgb;
use circuits_pixel::dequant::{
    COEFF_BITS, DEQUANT_MAX_BITS, QUANT_BITS, dequant_block_const, dequant_block_private,
    dequant_const_sign_mag, dequant_const_twos_comp, dequant_private_sign_mag,
    dequant_private_twos_comp,
};
use circuits_pixel::{
    BitExpr, CompiledCircuit, push_signed_bits, push_signed_lanes, push_unsigned_bits,
    push_unsigned_lanes, read_signed_bits, read_signed_lane, read_unsigned_bits,
    read_unsigned_lane,
};
use jpeg_ref::colour::YccRgbTables;
use jpeg_ref::idct::dequantize_block;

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
    fn next_signed(&mut self, bits: usize) -> i64 {
        let raw = self.next_u64() & ((1u64 << bits) - 1);
        let sign_bit = 1u64 << (bits - 1);
        if (raw & sign_bit) != 0 {
            (raw | (!0u64 << bits)) as i64
        } else {
            raw as i64
        }
    }
    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }
}

#[test]
fn test_arithmetic_gadgets() {
    // 1. Half adder & full adder exhaustive (all 4 / 8 truth-table rows) + R1CS.
    let fa_circ = CompiledCircuit::compile(3, |env, inp| {
        let (hs, hc) = half_adder(env, inp[0], inp[1]);
        let (fs, fc) = full_adder(env, inp[0], inp[1], inp[2]);
        vec![hs, hc, fs, fc]
    });
    assert_eq!(fa_circ.stats().and_constraints, 2);
    for a in 0..2 {
        for b in 0..2 {
            for c in 0..2 {
                let out = fa_circ.eval_one(&[a != 0, b != 0, c != 0]);
                assert_eq!(out[0], ((a + b) & 1) != 0);
                assert_eq!(out[1], ((a + b) >> 1) != 0);
                assert_eq!(out[2], ((a + b + c) & 1) != 0);
                assert_eq!(out[3], ((a + b + c) >> 1) != 0);
            }
        }
    }
    fa_circ.verify_r1cs_satisfiability(&[true, true, true]);

    // 2. Ripple-carry add/sub, exact add/sub, comparators, butterfly (12-bit operands).
    let w = 12usize;
    let ops_circ = CompiledCircuit::compile(2 * w, |env, inp| {
        let a = &inp[0..w];
        let b = &inp[w..2 * w];
        let am = add_mod(env, a, b);
        let sm = sub_mod(env, a, b);
        let ae = add_signed_exact(env, a, b);
        let se = sub_signed_exact(env, a, b);
        let au = add_unsigned_exact(env, a, b);
        let (bf_s, bf_d) = butterfly_signed(env, a, b, w + 1, 0);
        let ltu = lt_unsigned(env, a, b);
        let lts = lt_signed(env, a, b);
        let mut out = Vec::new();
        out.extend(am);
        out.extend(sm);
        out.extend(ae);
        out.extend(se);
        out.extend(au);
        out.extend(bf_s);
        out.extend(bf_d);
        out.push(ltu);
        out.push(lts);
        out
    });

    let mut rng = SplitMix64::new(0xA117_0001);
    let mut pairs: Vec<(i64, i64)> = vec![
        (0, 0),
        (-2048, -2048),
        (2047, 2047),
        (-2048, 2047),
        (2047, -2048),
        (-1, 1),
        (1, -1),
        (-1, -1),
    ];
    for _ in 0..2048 {
        pairs.push((rng.next_signed(w), rng.next_signed(w)));
    }
    for chunk in pairs.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let a_vals: Vec<i64> = chunk.iter().map(|&(a, _)| a).collect();
        let b_vals: Vec<i64> = chunk.iter().map(|&(_, b)| b).collect();
        let mut lanes = Vec::new();
        push_signed_lanes(&mut lanes, &a_vals, w);
        push_signed_lanes(&mut lanes, &b_vals, w);
        let out = ops_circ.eval_batch_64(&lanes, live);
        for (i, &(a, b)) in chunk.iter().enumerate() {
            let au = (a as u64) & 0xFFF;
            let bu = (b as u64) & 0xFFF;
            let mut off = 0;
            assert_eq!(read_unsigned_lane(&out[off..off + w], i), (au + bu) & 0xFFF);
            off += w;
            assert_eq!(
                read_unsigned_lane(&out[off..off + w], i),
                au.wrapping_sub(bu) & 0xFFF
            );
            off += w;
            assert_eq!(read_signed_lane(&out[off..off + w + 1], i), a + b);
            off += w + 1;
            assert_eq!(read_signed_lane(&out[off..off + w + 1], i), a - b);
            off += w + 1;
            assert_eq!(read_unsigned_lane(&out[off..off + w + 1], i), au + bu);
            off += w + 1;
            assert_eq!(read_signed_lane(&out[off..off + w + 1], i), a + b);
            off += w + 1;
            assert_eq!(read_signed_lane(&out[off..off + w + 1], i), a - b);
            off += w + 1;
            assert_eq!(((out[off] >> i) & 1) != 0, au < bu);
            off += 1;
            assert_eq!(((out[off] >> i) & 1) != 0, a < b);
        }
    }
    let mut sample_in = Vec::new();
    push_signed_bits(&mut sample_in, -1234, w);
    push_signed_bits(&mut sample_in, 1789, w);
    ops_circ.verify_r1cs_satisfiability(&sample_in);

    // 3. BitHeap CSD linear combination + descale_heap + both clamp variants.
    let heap_circ = CompiledCircuit::compile(3 * 12, |env, inp| {
        let x0 = &inp[0..12];
        let x1 = &inp[12..24];
        let x2 = &inp[24..36];
        // Compute descale(11363*x0 - 6436*x1 + 2260*x2 + 128<<13, 13) -> signed 16-bit -> clamp [0,255]
        let mut heap = BitHeap::new(29);
        heap.add_signed_const_mul(env, x0, 11_363);
        heap.add_signed_const_mul(env, x1, -6_436);
        heap.add_signed_const_mul(env, x2, 2_260);
        heap.add_const(128i128 << 13);
        let shifted = descale_heap(env, heap, 13);
        let clamped = clamp_signed_to_u8(env, &shifted);
        let mut out = shifted;
        out.extend(clamped);
        out
    });
    let mut triples = vec![
        (0, 0, 0),
        (-2048, -2048, -2048),
        (2047, 2047, 2047),
        (2047, -2048, 2047),
        (-2048, 2047, -2048),
    ];
    for _ in 0..2048 {
        triples.push((rng.next_signed(12), rng.next_signed(12), rng.next_signed(12)));
    }
    for chunk in triples.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut lanes = Vec::new();
        push_signed_lanes(&mut lanes, &chunk.iter().map(|t| t.0).collect::<Vec<_>>(), 12);
        push_signed_lanes(&mut lanes, &chunk.iter().map(|t| t.1).collect::<Vec<_>>(), 12);
        push_signed_lanes(&mut lanes, &chunk.iter().map(|t| t.2).collect::<Vec<_>>(), 12);
        let out = heap_circ.eval_batch_64(&lanes, live);
        for (i, &(a, b, c)) in chunk.iter().enumerate() {
            let exact = (11_363 * a - 6_436 * b + 2_260 * c + (128 << 13) + (1 << 12)) >> 13;
            assert_eq!(read_signed_lane(&out[0..16], i), exact);
            assert_eq!(read_unsigned_lane(&out[16..24], i) as u8, exact.clamp(0, 255) as u8);
        }
    }
    let mut h_in = Vec::new();
    push_signed_bits(&mut h_in, 100, 12);
    push_signed_bits(&mut h_in, -200, 12);
    push_signed_bits(&mut h_in, 300, 12);
    heap_circ.verify_r1cs_satisfiability(&h_in);

    // 4. Exhaustive check of fast clamp_s10_ge_neg256_to_u8 on [-256, 511]
    //    and general clamp_signed_to_u8 on all signed 10-bit [-512, 511].
    let clamp10_fast = CompiledCircuit::compile(10, |env, inp| {
        clamp_s10_ge_neg256_to_u8(env, inp).to_vec()
    });
    assert_eq!(clamp10_fast.stats().and_constraints, 8);
    let clamp10_gen = CompiledCircuit::compile(10, |env, inp| clamp_signed_to_u8(env, inp).to_vec());
    assert_eq!(clamp10_gen.stats().and_constraints, 9);
    for v in -512i64..=511 {
        let mut bits = Vec::new();
        push_signed_bits(&mut bits, v, 10);
        let got_gen = read_unsigned_bits(&clamp10_gen.eval_one(&bits)) as u8;
        assert_eq!(got_gen, v.clamp(0, 255) as u8);
        if v >= -256 {
            let got_fast = read_unsigned_bits(&clamp10_fast.eval_one(&bits)) as u8;
            assert_eq!(got_fast, v.clamp(0, 255) as u8);
        }
    }
    let mut b = Vec::new();
    push_signed_bits(&mut b, -179, 10);
    clamp10_fast.verify_r1cs_satisfiability(&b);
    clamp10_gen.verify_r1cs_satisfiability(&b);
}

#[test]
fn test_dequantization_const_and_private() {
    let mut rng = SplitMix64::new(0xDE00_0002);

    // 1. Constant quantization (both two's complement and sign-magnitude) across representative q values.
    for q in [1u8, 2, 3, 16, 17, 51, 99, 127, 171, 255] {
        let c_tc = CompiledCircuit::compile(COEFF_BITS, |env, inp| {
            dequant_const_twos_comp(env, inp, q, Some(DEQUANT_MAX_BITS))
        });
        let c_sm = CompiledCircuit::compile(12, |env, inp| {
            dequant_const_sign_mag(env, inp[11], &inp[0..11], q, Some(DEQUANT_MAX_BITS))
        });
        let mut vals = vec![-2047i64, -2046, -1, 0, 1, 127, 1024, 2047];
        for _ in 0..2048 {
            // Restrict to [-2047, 2047] so sign-magnitude represents every value too.
            let mut v = rng.next_signed(COEFF_BITS);
            if v == -2048 {
                v = -2047;
            }
            vals.push(v);
        }
        for chunk in vals.chunks(64) {
            let n = chunk.len();
            let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
            let mut lanes_tc = Vec::new();
            push_signed_lanes(&mut lanes_tc, chunk, COEFF_BITS);
            let out_tc = c_tc.eval_batch_64(&lanes_tc, live);

            let mags: Vec<u64> = chunk.iter().map(|&v| v.unsigned_abs()).collect();
            let signs: Vec<u64> = chunk.iter().map(|&v| u64::from(v < 0)).collect();
            let mut lanes_sm = Vec::new();
            push_unsigned_lanes(&mut lanes_sm, &mags, 11);
            push_unsigned_lanes(&mut lanes_sm, &signs, 1);
            let out_sm = c_sm.eval_batch_64(&lanes_sm, live);

            for (i, &v) in chunk.iter().enumerate() {
                let expect = v * (q as i64);
                assert_eq!(read_signed_lane(&out_tc, i), expect, "const tc q={q} v={v}");
                assert_eq!(read_signed_lane(&out_sm, i), expect, "const sm q={q} v={v}");
            }
        }
        // Also test -2048 specifically on two's complement and -0 on sign-magnitude.
        let mut b_min = Vec::new();
        push_signed_bits(&mut b_min, -2048, COEFF_BITS);
        assert_eq!(read_signed_bits(&c_tc.eval_one(&b_min)), -2048 * (q as i64));
        c_tc.verify_r1cs_satisfiability(&b_min);

        let mut b_neg0 = vec![false; 12];
        b_neg0[11] = true;
        assert_eq!(read_signed_bits(&c_sm.eval_one(&b_neg0)), 0);
        c_sm.verify_r1cs_satisfiability(&b_neg0);
    }

    // 2. Private 8-bit quantization (both two's complement and fused sign-magnitude).
    let priv_tc = CompiledCircuit::compile(COEFF_BITS + QUANT_BITS, |env, inp| {
        dequant_private_twos_comp(env, &inp[0..COEFF_BITS], &inp[COEFF_BITS..])
    });
    let priv_sm = CompiledCircuit::compile(12 + QUANT_BITS, |env, inp| {
        dequant_private_sign_mag(env, inp[11], &inp[0..11], &inp[12..])
    });

    let mut cases: Vec<(i64, u8)> = vec![
        (0, 0),
        (0, 255),
        (-2047, 255),
        (2047, 255),
        (-2047, 1),
        (2047, 1),
        (-1, 255),
        (1, 255),
    ];
    for _ in 0..2500 {
        let mut c = rng.next_signed(COEFF_BITS);
        if c == -2048 {
            c = -2047;
        }
        cases.push((c, rng.next_u8()));
    }
    for chunk in cases.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let cs: Vec<i64> = chunk.iter().map(|&(c, _)| c).collect();
        let qs: Vec<u64> = chunk.iter().map(|&(_, q)| q as u64).collect();
        let mut lanes_tc = Vec::new();
        push_signed_lanes(&mut lanes_tc, &cs, COEFF_BITS);
        push_unsigned_lanes(&mut lanes_tc, &qs, QUANT_BITS);
        let out_tc = priv_tc.eval_batch_64(&lanes_tc, live);

        let mags: Vec<u64> = cs.iter().map(|&c| c.unsigned_abs()).collect();
        let signs: Vec<u64> = cs.iter().map(|&c| u64::from(c < 0)).collect();
        let mut lanes_sm = Vec::new();
        push_unsigned_lanes(&mut lanes_sm, &mags, 11);
        push_unsigned_lanes(&mut lanes_sm, &signs, 1);
        push_unsigned_lanes(&mut lanes_sm, &qs, QUANT_BITS);
        let out_sm = priv_sm.eval_batch_64(&lanes_sm, live);

        for (i, &(c, q)) in chunk.iter().enumerate() {
            let expect = c * (q as i64);
            assert_eq!(read_signed_lane(&out_tc, i), expect);
            assert_eq!(read_signed_lane(&out_sm, i), expect);
        }
    }
    let mut edge_tc = Vec::new();
    push_signed_bits(&mut edge_tc, -2048, COEFF_BITS);
    push_unsigned_bits(&mut edge_tc, 255, QUANT_BITS);
    assert_eq!(read_signed_bits(&priv_tc.eval_one(&edge_tc)), -2048 * 255);
    priv_tc.verify_r1cs_satisfiability(&edge_tc);

    let mut edge_sm = Vec::new();
    push_unsigned_bits(&mut edge_sm, 2047, 11);
    edge_sm.push(true);
    push_unsigned_bits(&mut edge_sm, 255, QUANT_BITS);
    assert_eq!(read_signed_bits(&priv_sm.eval_one(&edge_sm)), -2047 * 255);
    priv_sm.verify_r1cs_satisfiability(&edge_sm);

    // 3. Full 64-coefficient zig-zag -> natural block dequantization matching jpeg_ref::idct::dequantize_block.
    let annex_k_luma: [u8; 64] = [
        16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16, 19, 24, 40,
        26, 24, 22, 22, 24, 49, 35, 37, 29, 40, 58, 51, 61, 60, 57, 51,
        56, 55, 64, 72, 92, 78, 64, 68, 87, 69, 55, 56, 80, 109, 81, 87,
        95, 98, 103, 104, 103, 62, 77, 113, 121, 112, 100, 120, 92, 101, 103, 99,
    ];
    let blk_const = CompiledCircuit::compile(64 * COEFF_BITS, |env, inp| {
        let coeffs: [Vec<BitExpr>; 64] =
            std::array::from_fn(|z| inp[z * COEFF_BITS..(z + 1) * COEFF_BITS].to_vec());
        let nat = dequant_block_const(env, &coeffs, &annex_k_luma, DEQUANT_MAX_BITS);
        nat.into_iter().flatten().collect()
    });
    let blk_priv = CompiledCircuit::compile(64 * (COEFF_BITS + QUANT_BITS), |env, inp| {
        let coeffs: [Vec<BitExpr>; 64] =
            std::array::from_fn(|z| inp[z * COEFF_BITS..(z + 1) * COEFF_BITS].to_vec());
        let base = 64 * COEFF_BITS;
        let qs: [Vec<BitExpr>; 64] =
            std::array::from_fn(|z| inp[base + z * QUANT_BITS..base + (z + 1) * QUANT_BITS].to_vec());
        let nat = dequant_block_private(env, &coeffs, &qs);
        nat.into_iter().flatten().collect()
    });

    let mut q_u16 = [0u16; 64];
    for z in 0..64 {
        q_u16[z] = annex_k_luma[z] as u16;
    }
    let mut test_blk = [0i16; 64];
    for z in 0..64 {
        test_blk[z] = rng.next_signed(COEFF_BITS) as i16;
    }
    let expect = dequantize_block(&test_blk, &q_u16);
    let mut in_c = Vec::new();
    for &c in &test_blk {
        push_signed_bits(&mut in_c, c as i64, COEFF_BITS);
    }
    let out_c = blk_const.eval_one(&in_c);
    for i in 0..64 {
        assert_eq!(
            read_signed_bits(&out_c[i * DEQUANT_MAX_BITS..(i + 1) * DEQUANT_MAX_BITS]) as i32,
            expect[i]
        );
    }
    blk_const.verify_r1cs_satisfiability(&in_c);

    let mut in_p = in_c.clone();
    for &q in &annex_k_luma {
        push_unsigned_bits(&mut in_p, q as u64, QUANT_BITS);
    }
    let out_p = blk_priv.eval_one(&in_p);
    for i in 0..64 {
        assert_eq!(
            read_signed_bits(&out_p[i * DEQUANT_MAX_BITS..(i + 1) * DEQUANT_MAX_BITS]) as i32,
            expect[i]
        );
    }
    blk_priv.verify_r1cs_satisfiability(&in_p);
}

#[test]
fn test_colour_ycbcr_to_rgb_exhaustive_chroma_and_r1cs() {
    let tables = YccRgbTables::new();
    let circ = CompiledCircuit::compile(24, |env, inp| {
        let y: [BitExpr; 8] = inp[0..8].try_into().unwrap();
        let cb: [BitExpr; 8] = inp[8..16].try_into().unwrap();
        let cr: [BitExpr; 8] = inp[16..24].try_into().unwrap();
        let [r, g, b] = ycbcr_to_rgb(env, &y, &cb, &cr);
        let mut out = Vec::with_capacity(24);
        out.extend(r);
        out.extend(g);
        out.extend(b);
        out
    });
    assert!(
        circ.stats().and_constraints < 300,
        "colour ANDs {} exceeded 300 stretch target",
        circ.stats().and_constraints
    );

    // Exhaustive over all 65,536 (cb, cr) pairs with varied y, plus edge cases & 2048 random.
    let mut rng = SplitMix64::new(0xC010_0003);
    let mut pixels: Vec<(u8, u8, u8)> = vec![
        (0, 0, 0),
        (255, 255, 255),
        (0, 255, 255),
        (255, 0, 0),
        (0, 0, 255),
        (0, 255, 0),
        (255, 255, 0),
        (255, 0, 255),
        (128, 128, 128),
        (0, 128, 128),
        (255, 128, 128),
    ];
    for cb in 0u16..256 {
        for cr in 0u16..256 {
            let y = ((cb.wrapping_mul(37).wrapping_add(cr.wrapping_mul(73))) & 0xFF) as u8;
            pixels.push((y, cb as u8, cr as u8));
        }
    }
    for _ in 0..4096 {
        pixels.push((rng.next_u8(), rng.next_u8(), rng.next_u8()));
    }

    for chunk in pixels.chunks(64) {
        let n = chunk.len();
        let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let ys: Vec<u64> = chunk.iter().map(|p| p.0 as u64).collect();
        let cbs: Vec<u64> = chunk.iter().map(|p| p.1 as u64).collect();
        let crs: Vec<u64> = chunk.iter().map(|p| p.2 as u64).collect();
        let mut lanes = Vec::with_capacity(24);
        push_unsigned_lanes(&mut lanes, &ys, 8);
        push_unsigned_lanes(&mut lanes, &cbs, 8);
        push_unsigned_lanes(&mut lanes, &crs, 8);
        let out = circ.eval_batch_64(&lanes, live);
        for (i, &(y, cb, cr)) in chunk.iter().enumerate() {
            let got = [
                read_unsigned_lane(&out[0..8], i) as u8,
                read_unsigned_lane(&out[8..16], i) as u8,
                read_unsigned_lane(&out[16..24], i) as u8,
            ];
            let expect = tables.ycc_to_rgb(y, cb, cr);
            assert_eq!(got, expect, "mismatch for (y={y}, cb={cb}, cr={cr})");
        }
    }

    // Also verify Flock R1CS satisfiability AND BooleanGate wrapping.
    let mut sample = Vec::new();
    push_unsigned_bits(&mut sample, 173, 8);
    push_unsigned_bits(&mut sample, 42, 8);
    push_unsigned_bits(&mut sample, 231, 8);
    circ.verify_r1cs_satisfiability(&sample);

    let aligned = CompiledCircuit::compile_aligned(24, |env, inp| {
        let y: [BitExpr; 8] = inp[0..8].try_into().unwrap();
        let cb: [BitExpr; 8] = inp[8..16].try_into().unwrap();
        let cr: [BitExpr; 8] = inp[16..24].try_into().unwrap();
        let [r, g, b] = ycbcr_to_rgb(env, &y, &cb, &cr);
        [r, g, b].into_iter().flatten().collect()
    });
    let _gate = aligned
        .to_boolean_gate("ycbcr_to_rgb", 3)
        .expect("BooleanGate::new must succeed for ycbcr_to_rgb");
}
