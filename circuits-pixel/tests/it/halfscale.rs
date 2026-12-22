//! Half-scale 4x4 IDCT (`dequant_idct_4x4_gate`) and 4-tile FDCT+quantize
//! (`fdct_quant_4tile_gate`) gates against their native evaluations and `jpeg-ref`, evaluated
//! through Flock's gate walk (`BooleanGate::eval_walk`).

use std::panic::{AssertUnwindSafe, catch_unwind};

use circuits_pixel::resize::{
    COEF_WORDS, DQ_IN_WORDS, DQ_MAX, FDCT_4TILE_IN_WORDS, FourTileMode, TILE_4X4_WORDS, WordCircuit,
    dequant_idct_4x4_gate, dequant_idct_4x4_native, fdct_quant_4tile_block, fdct_quant_4tile_gate,
    fdct_quant_4tile_native, fdct_quant_c_block, four_tile_edge_mode, pack_bytes,
};
use flock_core::circuit::boolean::BooleanGate;
use flock_core::field::F128;
use jpeg_ref::encode::encode_ycc_planes_tables;
use jpeg_ref::idct::{ZIGZAG_TO_NATURAL, dequantize_and_idct_4x4};
use jpeg_ref::parse::Sampling;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn gate(c: &WordCircuit, name: &str) -> BooleanGate {
    let i: Vec<&str> = c.inputs.iter().map(String::as_str).collect();
    let o: Vec<&str> = c.outputs.iter().map(String::as_str).collect();
    BooleanGate::new(name, &c.circuit, &i, &o, 7).expect("a Flock gate")
}

fn f(words: &[u128]) -> Vec<F128> {
    words.iter().map(|&w| F128::new(w as u64, (w >> 64) as u64)).collect()
}

fn u(words: &[F128]) -> Vec<u128> {
    words.iter().map(|w| w.lo as u128 | (w.hi as u128) << 64).collect()
}

fn walk(g: &BooleanGate, inp: &[u128]) -> Option<Vec<u128>> {
    static QUIET: std::sync::Once = std::sync::Once::new();
    QUIET.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !info.to_string().contains("constraints reject") {
                prev(info);
            }
        }));
    });
    let fi = f(inp);
    let mut out = Vec::new();
    catch_unwind(AssertUnwindSafe(|| g.eval_walk(&fi, &mut out))).ok().map(|_| u(&out))
}

fn coef_words(c: &[i16; 64]) -> [u128; COEF_WORDS] {
    let mut w = [0u128; COEF_WORDS];
    let mut set = |at: usize, n: usize, v: u64| {
        for t in 0..n {
            if v >> t & 1 == 1 {
                w[(at + t) / 128] |= 1u128 << ((at + t) % 128);
            }
        }
    };
    for (k, &x) in c.iter().enumerate() {
        let at = circuits_pixel::quant::coef_bit(k);
        set(at, 1, (x < 0) as u64);
        set(at + 1, if k == 0 { 11 } else { 10 }, x.unsigned_abs() as u64);
    }
    w
}

fn scaled(t: &[u16; 64], quality: u32) -> [u16; 64] {
    let s = if quality < 50 { 5000 / quality } else { 200 - 2 * quality };
    t.map(|v| ((v as u32 * s + 50) / 100).clamp(1, 255) as u16)
}

const ANNEX_K_Y: [u16; 64] = [
    16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16, 19, 24, 40, 26, 24, 22, 22, 24, 49, 35, 37, 29, 40, 58, 51, 61, 60,
    57, 51, 56, 55, 64, 72, 92, 78, 64, 68, 87, 69, 55, 56, 80, 109, 81, 87, 95, 98, 103, 104, 103, 62, 77, 113, 121, 112,
    100, 120, 92, 101, 103, 99,
];

fn dq_inputs(rng: &mut Rng, c: &[i16; 64], dc: i32, blk: usize) -> Vec<u128> {
    let mut cc = *c;
    cc[0] = rng.below(2047) as i16 - 1023;
    let mut w = coef_words(&cc).to_vec();
    let mut dcw = (rng.next() as u128) << 64 | rng.next() as u128;
    dcw &= !(0xFFFu128 << (12 * blk));
    dcw |= ((dc as u32 & 0xFFF) as u128) << (12 * blk);
    w.push(dcw);
    w
}

#[test]
fn dequant_idct_4x4_matches_native_and_rejects_out_of_range() {
    let mut rng = Rng(0x4a4c_1d37_9e37_79b9);
    let ramp: [u16; 64] = std::array::from_fn(|z| (z as u16) + 1);
    let low_y: [u16; 64] = [
        3, 3, 4, 2, 5, 1, 1, 4, 4, 1, 1, 4, 4, 4, 1, 3, 4, 4, 4, 3, 3, 6, 6, 5, 5, 5, 6, 7, 8, 8, 7, 7,
        7, 7, 7, 8, 7, 8, 9, 8, 8, 9, 10, 10, 9, 9, 11, 9, 7, 8, 11, 11, 11, 10, 12, 12, 12, 9, 10, 12,
        11, 11, 11, 10,
    ];
    let tables: [(&str, [u16; 64], &[usize]); 10] = [
        ("q75", scaled(&ANNEX_K_Y, 75), &[0, 3, 4, 5]),
        ("q10", scaled(&ANNEX_K_Y, 10), &[0, 4]),
        ("ones", [1u16; 64], &[0, 1, 5]),
        ("q99", scaled(&ANNEX_K_Y, 99), &[0, 4]),
        ("q255", [255u16; 64], &[0]),
        ("q2", [2u16; 64], &[0]),
        ("q8", [8u16; 64], &[0]),
        ("q16", [16u16; 64], &[0]),
        ("ramp_1_64", ramp, &[0]),
        ("low_y", low_y, &[0]),
    ];

    // Identify zig-zag slots that map to row 4 or col 4 in natural 8x8 order (ignored by 4x4 IDCT,
    // but still range-checked by dequantization).
    let row4_col4_slots: Vec<usize> = (1..64)
        .filter(|&z| {
            let nat = ZIGZAG_TO_NATURAL[z];
            nat / 8 == 4 || nat % 8 == 4
        })
        .collect();
    assert_eq!(row4_col4_slots.len(), 15);

    for (label, q, blocks) in tables {
        let bdc = (DQ_MAX / q[0] as u32) as i32;
        let bounds: [i16; 64] = std::array::from_fn(|z| {
            if z == 0 {
                bdc as i16
            } else {
                (DQ_MAX / q[z] as u32).min(1023) as i16
            }
        });
        for &blk in blocks {
            let c = dequant_idct_4x4_gate(&q, blk);
            assert_eq!(c.inputs.len(), DQ_IN_WORDS);
            assert_eq!(c.outputs.len(), TILE_4X4_WORDS);
            let g = gate(&c, "dq4x4");
            let useful_bits = g.r1cs().useful_bits;
            assert!(
                useful_bits <= (1 << 14),
                "{label} blk {blk}: useful_bits {useful_bits} exceeded k_log = 14 (16384)"
            );

            // Adversarial extreme sign patterns at the exact ±dequant range limit plus random/sparse blocks.
            let mut cases: Vec<([i16; 64], i32)> = vec![
                (bounds, bdc),
                (bounds.map(|b| -b), -bdc),
                (std::array::from_fn(|z| if z.is_multiple_of(2) { bounds[z] } else { -bounds[z] }), bdc),
                (std::array::from_fn(|z| if z.is_multiple_of(2) { -bounds[z] } else { bounds[z] }), -bdc),
                (
                    std::array::from_fn(|z| {
                        let nat = ZIGZAG_TO_NATURAL[z];
                        if (nat / 8 + nat % 8).is_multiple_of(2) { bounds[z] } else { -bounds[z] }
                    }),
                    bdc,
                ),
                (
                    std::array::from_fn(|z| {
                        let nat = ZIGZAG_TO_NATURAL[z];
                        if (nat / 8).is_multiple_of(2) { bounds[z] } else { -bounds[z] }
                    }),
                    -bdc,
                ),
                ([0i16; 64], 0),
            ];
            for case in 0..32 {
                let dc = (rng.below(2 * bdc as u64 + 1) as i32) - bdc;
                let coef = std::array::from_fn(|z| {
                    if z == 0 || (case % 3 == 2 && rng.below(3) > 0) {
                        0
                    } else {
                        let b = bounds[z] as u64;
                        (rng.below(2 * b + 1) as i64 - b as i64) as i16
                    }
                });
                cases.push((coef, dc));
            }

            for (idx, (coef, dc)) in cases.iter().enumerate() {
                let inp = dq_inputs(&mut rng, coef, *dc, blk);
                let native = dequant_idct_4x4_native(&inp, &q, blk).expect("in range");
                assert_eq!(
                    walk(&g, &inp).as_deref(),
                    Some(&[native][..]),
                    "{label} blk {blk} case {idx}"
                );
                let mut zz = *coef;
                zz[0] = *dc as i16;
                let tile = dequantize_and_idct_4x4(&zz, &q);
                assert_eq!(
                    native,
                    pack_bytes(&tile)[0],
                    "{label} blk {blk} case {idx}: native differs from jpeg-ref"
                );
            }

            // In-range perturbation of row-4 / col-4 coefficients leaves the 4x4 output unchanged.
            {
                let base_coef = cases[7].0;
                let base_dc = cases[7].1;
                let mut pert_coef = base_coef;
                for &z in &row4_col4_slots {
                    pert_coef[z] = if base_coef[z] >= 0 { -bounds[z] } else { bounds[z] };
                }
                let inp_a = dq_inputs(&mut rng, &base_coef, base_dc, blk);
                let inp_b = dq_inputs(&mut rng, &pert_coef, base_dc, blk);
                let out_a = walk(&g, &inp_a).expect("base accepted");
                let out_b = walk(&g, &inp_b).expect("row4/col4-perturbed accepted");
                assert_eq!(out_a, out_b, "{label} blk {blk}: row-4/col-4 affected 4x4 output");
            }

            // Negative zero (sign=1, mag=0) on AC slots maps identically to +0.
            {
                let mut inp = dq_inputs(&mut rng, &[0i16; 64], 0, blk);
                for z in [1usize, 10, 14, 17, 63] {
                    let at = circuits_pixel::quant::coef_bit(z);
                    inp[at / 128] |= 1u128 << (at % 128);
                }
                let native = dequant_idct_4x4_native(&inp, &q, blk).expect("-0 in range");
                assert_eq!(walk(&g, &inp).as_deref(), Some(&[native][..]), "{label} blk {blk} -0 AC");
            }

            // Negatives: one entry just outside ±floor(2047/q) is rejected on DC, active AC slots,
            // AND unused row-4 / col-4 AC slots (proving full 64-entry source range binding).
            let mut neg_slots = vec![0usize, 1, 17, 63];
            neg_slots.extend_from_slice(&row4_col4_slots[..3]);
            for z in neg_slots {
                let over = (DQ_MAX / q[z] as u32) as i32 + 1;
                if z > 0 && over > 1023 {
                    continue;
                }
                for sign in [1i32, -1] {
                    let mut coef = [0i16; 64];
                    let mut dc = 0i32;
                    if z == 0 {
                        if sign * over < -2048 || sign * over > 2047 {
                            continue;
                        }
                        dc = sign * over;
                    } else {
                        coef[z] = (sign * over) as i16;
                    }
                    let inp = dq_inputs(&mut rng, &coef, dc, blk);
                    assert!(
                        dequant_idct_4x4_native(&inp, &q, blk).is_err(),
                        "{label} blk {blk} z={z} sign={sign}: native accepted out-of-range"
                    );
                    assert!(
                        walk(&g, &inp).is_none(),
                        "{label} blk {blk} z={z} sign={sign}: gate accepted out-of-range"
                    );
                }
            }
        }
        eprintln!("{label}: dequant_idct_4x4_gate matches native and jpeg-ref (k_log <= 14); negatives rejected");
    }
}

#[test]
fn fdct_quant_4tile_matches_native_and_rejects_bad() {
    let mut rng = Rng(0x7654_3210_fedc_ba98);
    let qy = scaled(&ANNEX_K_Y, 75);
    let qc = scaled(&[17; 64], 75);
    let q1 = [1u16; 64];

    let modes = [
        FourTileMode::Plain,
        FourTileMode::DummyOnly,
        FourTileMode::BottomHalfOnly,
        FourTileMode::Edge { allow_dummy: false },
        FourTileMode::Edge { allow_dummy: true },
    ];

    for (qlabel, q) in [("q75_y", qy), ("q75_c", qc), ("ones", q1)] {
        for mode in modes {
            let c = fdct_quant_4tile_gate(&q, mode);
            assert_eq!(c.inputs.len(), mode.in_words());
            assert_eq!(c.outputs.len(), 0);
            let g = gate(&c, "fdct4t");
            let useful_bits = g.r1cs().useful_bits;
            assert!(
                useful_bits <= (1 << 15),
                "{qlabel} {mode:?}: useful_bits {useful_bits} exceeded k_log = 15 (32768)"
            );

            let rand_tiles = |rng: &mut Rng, kind: usize| -> [u128; 4] {
                std::array::from_fn(|_| {
                    let b: [u8; 16] = std::array::from_fn(|i| match kind % 3 {
                        0 => rng.next() as u8,
                        1 => [0u8, 255][rng.below(2) as usize],
                        _ => 64 + ((i as u64 * 17 + rng.below(128)) % 128) as u8,
                    });
                    pack_bytes(&b)[0]
                })
            };

            match mode {
                FourTileMode::Plain => {
                    for case in 0..12 {
                        let tiles = rand_tiles(&mut rng, case);
                        let blk = fdct_quant_4tile_block(&tiles, 8, 8, &q);
                        assert_eq!(blk, fdct_quant_c_block(&tiles, true, &q));
                        let mut inp = tiles.to_vec();
                        inp.extend(coef_words(&blk));
                        assert!(fdct_quant_4tile_native(&inp, &q, mode).is_ok());
                        assert!(walk(&g, &inp).is_some(), "{qlabel} Plain case {case}");

                        // Off-by-one coefficient rejected.
                        let z = (case * 7) % 64;
                        let mut bad = blk;
                        bad[z] += if bad[z] >= if z == 0 { 2047 } else { 1023 } { -1 } else { 1 };
                        let mut bad_inp = tiles.to_vec();
                        bad_inp.extend(coef_words(&bad));
                        assert!(fdct_quant_4tile_native(&bad_inp, &q, mode).is_err());
                        assert!(walk(&g, &bad_inp).is_none());

                        // Negative zero on an AC zero slot rejected.
                        if let Some(z0) = (1..64).find(|&k| blk[k] == 0) {
                            let mut nz = inp.clone();
                            let at = circuits_pixel::quant::coef_bit(z0);
                            nz[4 + at / 128] |= 1u128 << (at % 128);
                            assert!(fdct_quant_4tile_native(&nz, &q, mode).is_err());
                            assert!(walk(&g, &nz).is_none());
                        }
                    }
                }
                FourTileMode::BottomHalfOnly => {
                    for has_bottom in [true, false] {
                        let vh = if has_bottom { 8 } else { 4 };
                        for case in 0..6 {
                            let tiles = rand_tiles(&mut rng, case);
                            let blk = fdct_quant_4tile_block(&tiles, 8, vh, &q);
                            assert_eq!(blk, fdct_quant_c_block(&tiles, has_bottom, &q));
                            let mut inp = tiles.to_vec();
                            inp.extend(coef_words(&blk));
                            inp.push(has_bottom as u128);
                            assert!(fdct_quant_4tile_native(&inp, &q, mode).is_ok());
                            assert!(walk(&g, &inp).is_some());

                            // Mode bit >= 2 rejected.
                            let mut bad_mode = inp.clone();
                            bad_mode[FDCT_4TILE_IN_WORDS] |= 2;
                            assert!(fdct_quant_4tile_native(&bad_mode, &q, mode).is_err());
                            assert!(walk(&g, &bad_mode).is_none());

                            // Off-by-one rejected.
                            let mut bad = blk;
                            bad[0] += if bad[0] >= 2047 { -1 } else { 1 };
                            let mut bad_inp = tiles.to_vec();
                            bad_inp.extend(coef_words(&bad));
                            bad_inp.push(has_bottom as u128);
                            assert!(fdct_quant_4tile_native(&bad_inp, &q, mode).is_err());
                            assert!(walk(&g, &bad_inp).is_none());
                        }
                    }
                }
                FourTileMode::DummyOnly => {
                    for case in 0..8 {
                        let tiles = rand_tiles(&mut rng, case);
                        let blk = fdct_quant_4tile_block(&tiles, 8, 8, &q);
                        let cw = coef_words(&blk);
                        let mut inp = tiles.to_vec();
                        inp.extend(cw);
                        inp.push(0);
                        assert!(fdct_quant_4tile_native(&inp, &q, mode).is_ok());
                        assert!(walk(&g, &inp).is_some());

                        // Dummy mode (is_dummy = 1): DC matches in_0[0..12], AC = 0.
                        let mut dummy_blk = [0i16; 64];
                        dummy_blk[0] = blk[0];
                        let mut inp_d = vec![cw[0], 0, 0, 0];
                        inp_d.extend(coef_words(&dummy_blk));
                        inp_d.push(1);
                        assert!(fdct_quant_4tile_native(&inp_d, &q, mode).is_ok());
                        assert!(walk(&g, &inp_d).is_some());

                        // Dummy DC mismatch rejected.
                        let mut bad_dc = dummy_blk;
                        bad_dc[0] += if bad_dc[0] >= 2047 { -1 } else { 1 };
                        let mut bad_dc_inp = vec![cw[0], 0, 0, 0];
                        bad_dc_inp.extend(coef_words(&bad_dc));
                        bad_dc_inp.push(1);
                        assert!(fdct_quant_4tile_native(&bad_dc_inp, &q, mode).is_err());
                        assert!(walk(&g, &bad_dc_inp).is_none());

                        // Dummy nonzero AC and negative-zero AC rejected.
                        let mut bad_ac = dummy_blk;
                        bad_ac[1] = 1;
                        let mut bad_ac_inp = vec![cw[0], 0, 0, 0];
                        bad_ac_inp.extend(coef_words(&bad_ac));
                        bad_ac_inp.push(1);
                        assert!(fdct_quant_4tile_native(&bad_ac_inp, &q, mode).is_err());
                        assert!(walk(&g, &bad_ac_inp).is_none());

                        let mut bad_nz = inp_d.clone();
                        let at1 = circuits_pixel::quant::coef_bit(1);
                        bad_nz[4 + at1 / 128] |= 1u128 << (at1 % 128);
                        assert!(fdct_quant_4tile_native(&bad_nz, &q, mode).is_err());
                        assert!(walk(&g, &bad_nz).is_none());

                        // Invalid mode bit rejected.
                        let mut bad_m = inp_d;
                        bad_m[FDCT_4TILE_IN_WORDS] |= 2;
                        assert!(fdct_quant_4tile_native(&bad_m, &q, mode).is_err());
                        assert!(walk(&g, &bad_m).is_none());
                    }
                }
                FourTileMode::Edge { allow_dummy } => {
                    for &(vw, vh) in &[
                        (8usize, 8usize),
                        (4, 8),
                        (8, 4),
                        (4, 4),
                        (5, 5),
                        (3, 7),
                        (7, 3),
                        (1, 8),
                        (8, 1),
                        (1, 1),
                    ] {
                        let tiles = rand_tiles(&mut rng, 2);
                        let blk = fdct_quant_4tile_block(&tiles, vw, vh, &q);
                        let cw = coef_words(&blk);
                        let mword = four_tile_edge_mode(vw, vh, false);
                        let mut inp = tiles.to_vec();
                        inp.extend(cw);
                        inp.push(mword);
                        assert!(fdct_quant_4tile_native(&inp, &q, mode).is_ok());
                        assert!(walk(&g, &inp).is_some(), "{qlabel} {mode:?} ({vw},{vh})");

                        // Out-of-bounds padding invariance: corrupting every pixel at c >= vw or r >= vh
                        // must leave the gate accepting the exact same output coefficients.
                        if vw < 8 || vh < 8 {
                            let mut pad_tiles = tiles;
                            for r in 0..8 {
                                for col in 0..8 {
                                    if col >= vw || r >= vh {
                                        let qidx = (r / 4) * 2 + (col / 4);
                                        let bidx = (r % 4) * 4 + (col % 4);
                                        pad_tiles[qidx] ^= 0xFFu128 << (8 * bidx);
                                    }
                                }
                            }
                            let mut pad_inp = pad_tiles.to_vec();
                            pad_inp.extend(cw);
                            pad_inp.push(mword);
                            assert!(fdct_quant_4tile_native(&pad_inp, &q, mode).is_ok());
                            assert!(walk(&g, &pad_inp).is_some(), "{qlabel} {mode:?} ({vw},{vh}) pad invariance");
                        }

                        // Off-by-one output coefficient rejected.
                        let mut bad = blk;
                        bad[0] += if bad[0] >= 2047 { -1 } else { 1 };
                        let mut bad_inp = tiles.to_vec();
                        bad_inp.extend(coef_words(&bad));
                        bad_inp.push(mword);
                        assert!(fdct_quant_4tile_native(&bad_inp, &q, mode).is_err());
                        assert!(walk(&g, &bad_inp).is_none());

                        // Invalid mode encodings: non-monotonic keep_x, non-monotonic keep_y, upper bit.
                        for bad_mword in [
                            0b000_0010_u128,        // keep_x[0]=0, keep_x[1]=1
                            0b000_0010_u128 << 7,   // keep_y[0]=0, keep_y[1]=1
                            mword | (1u128 << 15),  // upper bit set
                            mword | (1u128 << 127),
                        ] {
                            let mut bm = inp.clone();
                            bm[FDCT_4TILE_IN_WORDS] = bad_mword;
                            assert!(fdct_quant_4tile_native(&bm, &q, mode).is_err());
                            assert!(walk(&g, &bm).is_none());
                        }
                    }

                    // Dummy mode bit 14 checks.
                    let tiles = rand_tiles(&mut rng, 0);
                    let blk = fdct_quant_4tile_block(&tiles, 8, 8, &q);
                    let cw = coef_words(&blk);
                    let mut dummy_blk = [0i16; 64];
                    dummy_blk[0] = blk[0];
                    let mut inp_d = vec![cw[0], 0, 0, 0];
                    inp_d.extend(coef_words(&dummy_blk));
                    inp_d.push(four_tile_edge_mode(1, 1, true));
                    if allow_dummy {
                        assert!(fdct_quant_4tile_native(&inp_d, &q, mode).is_ok());
                        assert!(walk(&g, &inp_d).is_some(), "{qlabel} Edge(true) dummy");
                        // is_dummy with vw > 1 or vh > 1 rejected.
                        for bad_m in [1u128 | (1u128 << 14), (1u128 << 7) | (1u128 << 14)] {
                            let mut bm = inp_d.clone();
                            bm[FDCT_4TILE_IN_WORDS] = bad_m;
                            assert!(fdct_quant_4tile_native(&bm, &q, mode).is_err());
                            assert!(walk(&g, &bm).is_none());
                        }
                        // Dummy DC mismatch and nonzero AC rejected.
                        let mut bad_dc = dummy_blk;
                        bad_dc[0] += if bad_dc[0] >= 2047 { -1 } else { 1 };
                        let mut bad_dc_inp = vec![cw[0], 0, 0, 0];
                        bad_dc_inp.extend(coef_words(&bad_dc));
                        bad_dc_inp.push(four_tile_edge_mode(1, 1, true));
                        assert!(walk(&g, &bad_dc_inp).is_none());
                    } else {
                        assert!(fdct_quant_4tile_native(&inp_d, &q, mode).is_err());
                        assert!(walk(&g, &inp_d).is_none(), "{qlabel} Edge(false) accepted dummy");
                    }
                }
            }
        }
    }

    // Full-grid conformance against jpeg_ref::encode::encode_ycc_planes_tables for 4:2:0 across
    // multiple output dimensions including odd MCUs and arbitrary partial edges.
    let gy = gate(&fdct_quant_4tile_gate(&qy, FourTileMode::Edge { allow_dummy: true }), "fdct4t-y");
    let gc = gate(&fdct_quant_4tile_gate(&qc, FourTileMode::Edge { allow_dummy: false }), "fdct4t-c");
    for (ow, oh) in [
        (32usize, 32usize),
        (24, 24),
        (16, 24),
        (24, 16),
        (20, 12),
        (21, 13),
        (9, 15),
        (8, 8),
        (2, 2),
        (1, 1),
    ] {
        let (ocw, och) = (ow.div_ceil(2), oh.div_ceil(2));
        let y_plane: Vec<u8> = (0..ow * oh).map(|_| rng.next() as u8).collect();
        let cb_plane: Vec<u8> = (0..ocw * och).map(|_| rng.next() as u8).collect();
        let cr_plane: Vec<u8> = (0..ocw * och).map(|_| rng.next() as u8).collect();
        let ref_blocks = encode_ycc_planes_tables(&y_plane, &cb_plane, &cr_plane, ow, oh, Sampling::Yuv420, &qy, &qc, &qc);

        let pack_tile = |plane: &[u8], pw: usize, ph: usize, tx: usize, ty: usize| -> u128 {
            let mut b = [0u8; 16];
            for r in 0..4 {
                for col in 0..4 {
                    let (gx, gy_) = (4 * tx + col, 4 * ty + r);
                    if gx < pw && gy_ < ph {
                        b[4 * r + col] = plane[gy_ * pw + gx];
                    }
                }
            }
            pack_bytes(&b)[0]
        };

        let (mcols, mrows) = (ow.div_ceil(16), oh.div_ceil(16));
        let (y_tx, y_ty) = (ow.div_ceil(8), oh.div_ceil(8));
        for oy in 0..mrows {
            for ox in 0..mcols {
                let om = oy * mcols + ox;
                let mut prev_cw0 = 0u128;
                for b in 0..4 {
                    let (bv, bh) = (b / 2, b % 2);
                    let (bx, by) = (2 * ox + bh, 2 * oy + bv);
                    let valid = bx < y_tx && by < y_ty;
                    let want = ref_blocks[6 * om + b];
                    let cw = coef_words(&want);
                    let inp = if valid {
                        let vw = (ow - 8 * bx).min(8);
                        let vh = (oh - 8 * by).min(8);
                        let tiles = [
                            pack_tile(&y_plane, ow, oh, 2 * bx, 2 * by),
                            pack_tile(&y_plane, ow, oh, 2 * bx + 1, 2 * by),
                            pack_tile(&y_plane, ow, oh, 2 * bx, 2 * by + 1),
                            pack_tile(&y_plane, ow, oh, 2 * bx + 1, 2 * by + 1),
                        ];
                        let mut v = tiles.to_vec();
                        v.extend(cw);
                        v.push(four_tile_edge_mode(vw, vh, false));
                        v
                    } else {
                        let mut v = vec![prev_cw0, 0, 0, 0];
                        v.extend(cw);
                        v.push(four_tile_edge_mode(1, 1, true));
                        v
                    };
                    assert!(
                        fdct_quant_4tile_native(&inp, &qy, FourTileMode::Edge { allow_dummy: true }).is_ok(),
                        "{ow}x{oh} MCU ({ox},{oy}) Y{b} native"
                    );
                    assert!(walk(&gy, &inp).is_some(), "{ow}x{oh} MCU ({ox},{oy}) Y{b} gate");
                    prev_cw0 = cw[0];
                }
                for (ci, plane) in [&cb_plane, &cr_plane].into_iter().enumerate() {
                    let vw = (ocw - 8 * ox).min(8);
                    let vh = (och - 8 * oy).min(8);
                    let tiles = [
                        pack_tile(plane, ocw, och, 2 * ox, 2 * oy),
                        pack_tile(plane, ocw, och, 2 * ox + 1, 2 * oy),
                        pack_tile(plane, ocw, och, 2 * ox, 2 * oy + 1),
                        pack_tile(plane, ocw, och, 2 * ox + 1, 2 * oy + 1),
                    ];
                    let want = ref_blocks[6 * om + 4 + ci];
                    let mut inp = tiles.to_vec();
                    inp.extend(coef_words(&want));
                    inp.push(four_tile_edge_mode(vw, vh, false));
                    assert!(
                        fdct_quant_4tile_native(&inp, &qc, FourTileMode::Edge { allow_dummy: false }).is_ok(),
                        "{ow}x{oh} MCU ({ox},{oy}) C{ci} native"
                    );
                    assert!(walk(&gc, &inp).is_some(), "{ow}x{oh} MCU ({ox},{oy}) C{ci} gate");
                }
            }
        }
    }
}
