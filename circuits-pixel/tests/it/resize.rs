//! The downscale edit's gate types against their native evaluations and `jpeg-ref`: the
//! gates are evaluated by Flock's own walk (`BooleanGate::eval_walk`, which panics when an
//! assertion rejects), as the online phase does without a native evaluation.

use std::panic::{AssertUnwindSafe, catch_unwind};

use circuits_pixel::resize::{
    COEF_WORDS, DQ_IN_WORDS, DQ_MAX, EDGE_WORDS, FDCT_C_422_EDGE_IN_WORDS, FDCT_C_422_IN_WORDS,
    FDCT_C_EDGE_IN_WORDS, FDCT_C_IN_WORDS, FDCT_Y_DUMMY_IN_WORDS, FDCT_Y_IN_WORDS, PIX_WORDS,
    PIXEL_422_IN_WORDS, PIXEL_422_OUT_WORDS, PIXEL_EDGE_IN_WORDS, PIXEL_EDGE_OUT_WORDS, PIXEL_IN_WORDS,
    PIXEL_OUT_WORDS, WordCircuit, byte_of, dequant_idct_gate, dequant_idct_native, edge_words,
    fdct_quant_c_422_block, fdct_quant_c_422_gate, fdct_quant_c_422_native, fdct_quant_c_block,
    fdct_quant_c_gate, fdct_quant_c_native, fdct_quant_y_block, fdct_quant_y_gate, fdct_quant_y_native,
    halo_sources, pack_bytes, pixel_422_gate, pixel_422_native, pixel_444_edge_gate, pixel_444_edge_native,
    pixel_444_gate, pixel_444_native, pixel_edge_gate, pixel_edge_mode, pixel_edge_native, pixel_gate,
    pixel_native, PIXEL_444_EDGE_IN_WORDS, PIXEL_444_IN_WORDS,
};
use flock_core::circuit::boolean::BooleanGate;
use flock_core::field::F128;
use jpeg_ref::RgbImage;
use jpeg_ref::encode::{encode_mcu_420, encode_rgb_blocks_tables};
use jpeg_ref::encode_colour::RgbYccTables;
use jpeg_ref::idct::dequantize_and_idct;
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

/// Walk the gate; `None` if its constraints reject the inputs (the rejection's panic message
/// is silenced).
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

/// Coefficient words in the entropy layout (slot 0: sign and 11 magnitude bits).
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

/// The inputs of a dequant+IDCT row: the block's coefficient words (slot 0 holds a junk DC
/// difference, which the gate ignores) and a `dc_out` word holding `dc` at block `blk` and
/// junk elsewhere.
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
fn dequant_idct_matches_native_and_rejects_out_of_range() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for (label, q) in [("q75", scaled(&ANNEX_K_Y, 75)), ("q10", scaled(&ANNEX_K_Y, 10)), ("ones", [1u16; 64]), ("q99", scaled(&ANNEX_K_Y, 99))] {
        for (blk, edges) in [(0usize, false), (3, false), (4, true), (5, true)] {
            let c = dequant_idct_gate(&q, blk, edges);
            let g = gate(&c, "dq");
            assert_eq!(c.inputs.len(), DQ_IN_WORDS);
            assert_eq!(c.outputs.len(), PIX_WORDS + if edges { EDGE_WORDS } else { 0 });
            for case in 0..60 {
                // Coefficients inside the bound, with the extremes on some cases.
                let mut coef = [0i16; 64];
                for z in 1..64 {
                    let b = (DQ_MAX / q[z] as u32).min(1023) as i64;
                    coef[z] = match case % 4 {
                        0 => b as i16,
                        1 => -(b as i16),
                        _ => (rng.below(2 * b as u64 + 1) as i64 - b) as i16,
                    };
                    if case % 3 == 2 && rng.below(3) > 0 {
                        coef[z] = 0;
                    }
                }
                let bdc = (DQ_MAX / q[0] as u32) as i64;
                let dc = match case % 4 {
                    0 => bdc,
                    1 => -bdc,
                    _ => rng.below(2 * bdc as u64 + 1) as i64 - bdc,
                } as i32;
                let inp = dq_inputs(&mut rng, &coef, dc, blk);
                let native = dequant_idct_native(&inp, &q, blk, edges).expect("in range");
                assert_eq!(walk(&g, &inp).as_deref(), Some(&native[..]), "{label} block {blk} case {case}");
                let mut zz = coef;
                zz[0] = dc as i16;
                let px = dequantize_and_idct(&zz, &q);
                assert_eq!(native[..PIX_WORDS], pack_bytes(&px)[..], "native differs from jpeg-ref");
                if edges {
                    assert_eq!(native[PIX_WORDS..], edge_words(&px)[..]);
                }
            }
            // One entry just outside the bound: rejected by the gate and the native.
            for z in [0usize, 1, 17, 63] {
                let b = (DQ_MAX / q[z] as u32) as i64 + 1;
                if z > 0 && b > 1023 {
                    continue;
                }
                for sign in [1i64, -1] {
                    let mut coef = [0i16; 64];
                    let mut dc = 0;
                    if z == 0 {
                        if sign * b < -2048 || sign * b > 2047 {
                            continue;
                        }
                        dc = (sign * b) as i32;
                    } else {
                        coef[z] = (sign * b) as i16;
                    }
                    let inp = dq_inputs(&mut rng, &coef, dc, blk);
                    assert!(dequant_idct_native(&inp, &q, blk, edges).is_err(), "{label} slot {z}: native accepted");
                    assert!(walk(&g, &inp).is_none(), "{label} block {blk} slot {z} sign {sign}: gate accepted");
                }
            }
        }
        eprintln!("{label}: dequant+IDCT gates agree with the native and jpeg-ref; out-of-range entries rejected");
    }
}

#[test]
fn dequant_idct_per_entry_widths_and_pow2_worst_case() {
    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    // Cover every power-of-two Q (1..=128), maximum Q=255, a heterogeneous 1..=64 ramp,
    // and low-Q camera tables with mixed Q=1..12 entries.
    let ramp: [u16; 64] = std::array::from_fn(|z| (z as u16) + 1);
    let low_y: [u16; 64] = [
        3, 3, 4, 2, 5, 1, 1, 4, 4, 1, 1, 4, 4, 4, 1, 3, 4, 4, 4, 3, 3, 6, 6, 5, 5, 5, 6, 7, 8, 8, 7, 7,
        7, 7, 7, 8, 7, 8, 9, 8, 8, 9, 10, 10, 9, 9, 11, 9, 7, 8, 11, 11, 11, 10, 12, 12, 12, 9, 10, 12,
        11, 11, 11, 10,
    ];
    let low_c: [u16; 64] = [
        3, 3, 3, 5, 4, 5, 7, 6, 6, 7, 11, 8, 8, 8, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
        11, 12, 12, 11, 11, 11, 11, 12, 12, 12, 12, 12, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
        12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    ];
    let tables: Vec<(&str, [u16; 64])> = vec![
        ("q1", [1u16; 64]),
        ("q2", [2u16; 64]),
        ("q4", [4u16; 64]),
        ("q8", [8u16; 64]),
        ("q16", [16u16; 64]),
        ("q32", [32u16; 64]),
        ("q64", [64u16; 64]),
        ("q128", [128u16; 64]),
        ("q255", [255u16; 64]),
        ("ramp_1_64", ramp),
        ("low_y", low_y),
        ("low_c", low_c),
    ];
    for (label, q) in tables {
        let edges = label == "low_c" || label == "ramp_1_64";
        let c = dequant_idct_gate(&q, 0, edges);
        let g = gate(&c, "dq_wc");
        let bdc = (DQ_MAX / q[0] as u32) as i32;
        let bounds: [i16; 64] = std::array::from_fn(|z| {
            if z == 0 {
                bdc as i16
            } else {
                (DQ_MAX / q[z] as u32).min(1023) as i16
            }
        });

        // Worst-case extreme sign patterns at the exact ±range limit for every Q entry:
        // all +bound, all -bound, checkerboard ±bound, row-alternating, col-alternating, zero,
        // plus random full-range samples.
        let mut cases: Vec<([i16; 64], i32)> = vec![
            (bounds, bdc),
            (bounds.map(|b| -b), -bdc),
            (std::array::from_fn(|z| if z % 2 == 0 { bounds[z] } else { -bounds[z] }), bdc),
            (std::array::from_fn(|z| if z % 2 == 0 { -bounds[z] } else { bounds[z] }), -bdc),
            (std::array::from_fn(|z| if (z / 8) % 2 == 0 { bounds[z] } else { -bounds[z] }), bdc),
            ([0i16; 64], 0),
        ];
        for _ in 0..8 {
            let dc = (rng.below(2 * bdc as u64 + 1) as i32) - bdc;
            let coef = std::array::from_fn(|z| {
                if z == 0 {
                    0
                } else {
                    let b = bounds[z] as u64;
                    (rng.below(2 * b + 1) as i64 - b as i64) as i16
                }
            });
            cases.push((coef, dc));
        }

        for (idx, (coef, dc)) in cases.iter().enumerate() {
            let inp = dq_inputs(&mut rng, coef, *dc, 0);
            let native = dequant_idct_native(&inp, &q, 0, edges).expect("worst-case in range");
            assert_eq!(walk(&g, &inp).as_deref(), Some(&native[..]), "{label} worst-case {idx}");
        }

        // Verify negative zero (sign=1, mag=0) on AC slots maps identically to +0.
        {
            let mut inp = dq_inputs(&mut rng, &[0i16; 64], 0, 0);
            for z in [1usize, 5, 17, 63] {
                let at = circuits_pixel::quant::coef_bit(z);
                inp[at / 128] |= 1u128 << (at % 128);
            }
            let native = dequant_idct_native(&inp, &q, 0, edges).expect("-0 in range");
            assert_eq!(walk(&g, &inp).as_deref(), Some(&native[..]), "{label} -0 AC");
        }

        // Verify +1 / -1 outside the exact bound is rejected on DC and AC.
        for z in [0usize, 1, 31, 63] {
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
                let inp = dq_inputs(&mut rng, &coef, dc, 0);
                assert!(walk(&g, &inp).is_none(), "{label} z={z} sign={sign}: out-of-range accepted");
            }
        }
    }
}

#[test]
fn pixel_gate_matches_native() {
    let c = pixel_gate();
    assert_eq!(c.inputs.len(), PIXEL_IN_WORDS);
    assert_eq!(c.outputs.len(), PIXEL_OUT_WORDS);
    let g = gate(&c, "pixel");
    let mut rng = Rng(77);
    for case in 0..200 {
        let inp: Vec<u128> = (0..PIXEL_IN_WORDS)
            .map(|_| match case % 3 {
                0 => (rng.next() as u128) << 64 | rng.next() as u128,
                1 => u128::MAX,
                _ => 0x8080_8080_8080_8080_8080_8080_8080_8080 ^ (rng.below(1 << 20) as u128),
            })
            .collect();
        assert_eq!(walk(&g, &inp).as_deref(), Some(&pixel_native(&inp)[..]), "case {case}");
    }
}

#[test]
fn pixel_422_gate_matches_native() {
    let c = pixel_422_gate();
    assert_eq!(c.inputs.len(), PIXEL_422_IN_WORDS);
    assert_eq!(c.outputs.len(), PIXEL_422_OUT_WORDS);
    let g = gate(&c, "pixel-422");
    let mut rng = Rng(177);
    for case in 0..100 {
        let inp: Vec<u128> = (0..PIXEL_422_IN_WORDS)
            .map(|_| match case % 3 {
                0 => (rng.next() as u128) << 64 | rng.next() as u128,
                1 => u128::MAX,
                _ => 0x8080_8080_8080_8080_8080_8080_8080_8080 ^ (rng.below(1 << 20) as u128),
            })
            .collect();
        assert_eq!(walk(&g, &inp).as_deref(), Some(&pixel_422_native(&inp)[..]), "case {case}");
    }
}

#[test]
fn pixel_444_gate_matches_native() {
    let c = pixel_444_gate();
    assert_eq!(c.inputs.len(), PIXEL_444_IN_WORDS);
    assert_eq!(c.outputs.len(), PIXEL_OUT_WORDS);
    let g = gate(&c, "pixel-444");
    let mut rng = Rng(4444);
    for case in 0..60 {
        let inp: Vec<u128> = (0..PIXEL_444_IN_WORDS)
            .map(|_| match case % 3 {
                0 => (rng.next() as u128) << 64 | rng.next() as u128,
                1 => u128::MAX,
                _ => 0x8080_8080_8080_8080_8080_8080_8080_8080 ^ (rng.below(1 << 20) as u128),
            })
            .collect();
        assert_eq!(walk(&g, &inp).as_deref(), Some(&pixel_444_native(&inp)[..]), "case {case}");
    }
}

/// The 4:4:4 edge gate equals its native evaluation for every shape class, equals the complete
/// gate at `(8, 8)`, ignores every source sample past the valid region, depends on the last
/// valid one, and rejects malformed selectors (including the 4:2:0 replicate bit).
#[test]
fn pixel_444_edge_gate_matches_native_and_padding_invariance() {
    let mut rng = Rng(4445);
    let pc = pixel_444_edge_gate();
    assert_eq!(pc.inputs.len(), PIXEL_444_EDGE_IN_WORDS);
    assert_eq!(pc.outputs.len(), PIXEL_EDGE_OUT_WORDS);
    let pg = gate(&pc, "pixel-444-edge");
    let xor_byte = |words: &mut [u128], comp: usize, xx: usize, yy: usize, mask: u8| {
        let blk = 4 * comp + (yy / 8) * 2 + xx / 8;
        let byte = 8 * (yy % 8) + xx % 8;
        words[PIX_WORDS * blk + byte / 16] ^= (mask as u128) << (8 * (byte % 16));
    };
    for &(vw, vh) in &[(8usize, 8usize), (4, 8), (8, 4), (4, 4), (5, 8), (8, 5), (5, 3), (1, 7), (1, 1), (7, 2)] {
        let mut inp: Vec<u128> = (0..PIXEL_444_IN_WORDS)
            .map(|_| {
                let bytes: [u8; 16] = std::array::from_fn(|_| 64 + (rng.next() % 128) as u8);
                pack_bytes(&bytes)[0]
            })
            .collect();
        inp.push(pixel_edge_mode(vw, vh, false));
        let want = pixel_444_edge_native(&inp).expect("valid 4:4:4 pixel-edge mode");
        assert_eq!(walk(&pg, &inp).as_deref(), Some(&want[..]), "pixel-444-edge ({vw},{vh})");
        if (vw, vh) == (8, 8) {
            assert_eq!(&want[..PIXEL_OUT_WORDS], &pixel_444_native(&inp[..PIXEL_444_IN_WORDS])[..]);
        }
        let (w_src, h_src) = (2 * vw, 2 * vh);
        let mut pad = inp.clone();
        for comp in 0..3 {
            for yy in 0..16 {
                for xx in 0..16 {
                    if xx >= w_src || yy >= h_src {
                        xor_byte(&mut pad, comp, xx, yy, 0xA5);
                    }
                }
            }
        }
        assert_eq!(walk(&pg, &pad).as_deref(), Some(&want[..]), "padding altered pixel-444-edge ({vw},{vh})");
        for comp in 0..3 {
            for (xx, yy) in [(w_src - 1, 0), (0, h_src - 1), (w_src - 1, h_src - 1)] {
                let mut e = inp.clone();
                xor_byte(&mut e, comp, xx, yy, 0x40);
                assert_ne!(walk(&pg, &e).expect("valid input"), want, "comp {comp} ({xx},{yy}) ignored at ({vw},{vh})");
            }
        }
    }
    for bad_m in [0b0101u128, 0b0101u128 << 7, 1u128 << 14, (1u128 << 14) | 0b1, 1u128 << 15, 1u128 << 127] {
        let mut bad: Vec<u128> = (0..PIXEL_444_IN_WORDS).map(|_| rng.next() as u128).collect();
        bad.push(bad_m);
        assert!(pixel_444_edge_native(&bad).is_err());
        assert!(walk(&pg, &bad).is_none(), "invalid 4:4:4 pixel-edge mode {bad_m:#x} accepted");
    }
}

/// Helper: convert an `8x8` RGB sub-tile (from an `ow x oh` RGB image, with valid width/height
/// `(vw_t, vh_t)`) into `[Y(4), Cb(1), Cr(1), Cb_right(1), Cr_right(1)]` matching `pixel_edge_gate`.
fn rgb_tile_to_ycc_words(data: &[u8], ow: usize, oh: usize, bx: usize, by: usize) -> [u128; 8] {
    let rgb_ycc = RgbYccTables::new();
    let vw_t = (ow - 8 * bx).min(8);
    let vh_t = (oh - 8 * by).min(8);
    let mut y_tile = [0u8; 64];
    let mut cb_tile = [0u8; 64];
    let mut cr_tile = [0u8; 64];
    for r in 0..vh_t {
        for c in 0..vw_t {
            let src = ((8 * by + r) * ow + 8 * bx + c) * 3;
            let [yy, cb, cr] = rgb_ycc.rgb_to_ycc(data[src], data[src + 1], data[src + 2]);
            y_tile[8 * r + c] = yy;
            cb_tile[8 * r + c] = cb;
            cr_tile[8 * r + c] = cr;
        }
    }
    for plane in [&mut y_tile, &mut cb_tile, &mut cr_tile] {
        for r in 0..vh_t {
            let edge = plane[8 * r + vw_t - 1];
            plane[8 * r + vw_t..8 * r + 8].fill(edge);
        }
        for r in vh_t..8 {
            plane.copy_within(8 * (vh_t - 1)..8 * vh_t, 8 * r);
        }
    }
    let ds_tile = |p: &[u8; 64]| -> [u8; 16] {
        let mut out = [0u8; 16];
        for r in 0..4 {
            for c in 0..4 {
                let s = p[(2 * r) * 8 + 2 * c] as u32
                    + p[(2 * r) * 8 + 2 * c + 1] as u32
                    + p[(2 * r + 1) * 8 + 2 * c] as u32
                    + p[(2 * r + 1) * 8 + 2 * c + 1] as u32
                    + 1
                    + (c & 1) as u32;
                out[4 * r + c] = (s >> 2) as u8;
            }
        }
        out
    };
    let ds_right = |p: &[u8; 64]| -> [u8; 16] {
        let mut out = [0u8; 16];
        for dr in 0..4 {
            let s = p[(2 * dr) * 8 + 7] as u32 + p[(2 * dr + 1) * 8 + 7] as u32;
            let (e0, e1) = ((s >> 1) as u8, ((s + 1) >> 1) as u8);
            out[4 * dr..4 * dr + 4].copy_from_slice(&[e0, e1, e0, e1]);
        }
        out
    };
    let mut cb_ds = ds_tile(&cb_tile);
    let mut cr_ds = ds_tile(&cr_tile);
    let mut cb_r = ds_right(&cb_tile);
    let mut cr_r = ds_right(&cr_tile);
    let ch_valid = vh_t.div_ceil(2);
    for ds in [&mut cb_ds, &mut cr_ds, &mut cb_r, &mut cr_r] {
        for dr in ch_valid..4 {
            ds.copy_within(4 * (ch_valid - 1)..4 * ch_valid, 4 * dr);
        }
    }
    let yw = pack_bytes(&y_tile);
    [
        yw[0],
        yw[1],
        yw[2],
        yw[3],
        pack_bytes(&cb_ds)[0],
        pack_bytes(&cr_ds)[0],
        pack_bytes(&cb_r)[0],
        pack_bytes(&cr_r)[0],
    ]
}

#[test]
fn fdct_quant_y_and_c_gates_match_reference_and_reject_mutations() {
    let mut rng = Rng(1234);
    let qy = scaled(&ANNEX_K_Y, 75);
    let qc = scaled(&[17; 64], 75);
    let qr = scaled(&[29; 64], 60);
    let tables = [qy, qc, qr];

    let cy_plain = fdct_quant_y_gate(&qy, false);
    assert_eq!(cy_plain.inputs.len(), FDCT_Y_IN_WORDS);
    assert_eq!(cy_plain.outputs.len(), 0);
    let gy_plain = gate(&cy_plain, "fdct-y");

    let cy_dummy = fdct_quant_y_gate(&qy, true);
    assert_eq!(cy_dummy.inputs.len(), FDCT_Y_DUMMY_IN_WORDS);
    assert_eq!(cy_dummy.outputs.len(), 0);
    let gy_dummy = gate(&cy_dummy, "fdct-y-edge");

    let cc_plain = fdct_quant_c_gate(&qc, false);
    assert_eq!(cc_plain.inputs.len(), FDCT_C_IN_WORDS);
    let gc_plain = gate(&cc_plain, "fdct-c");

    let cc_edge = fdct_quant_c_gate(&qc, true);
    assert_eq!(cc_edge.inputs.len(), FDCT_C_EDGE_IN_WORDS);
    let gc_edge = gate(&cc_edge, "fdct-c-edge");

    let cr_edge = fdct_quant_c_gate(&qr, true);
    let gr_edge = gate(&cr_edge, "fdct-cr-edge");

    let c422_plain = fdct_quant_c_422_gate(&qc, false);
    assert_eq!(c422_plain.inputs.len(), FDCT_C_422_IN_WORDS);
    let g422_plain = gate(&c422_plain, "fdct-c-422");

    let c422_edge = fdct_quant_c_422_gate(&qc, true);
    assert_eq!(c422_edge.inputs.len(), FDCT_C_422_EDGE_IN_WORDS);
    let g422_edge = gate(&c422_edge, "fdct-c-422-edge");

    // 1. Random single-block tests for FdctY (plain + dummy) and FdctC (plain + bottom edge + 4:2:2).
    for case in 0..30 {
        let y_bytes: Vec<u8> = (0..64)
            .map(|i| match case % 3 {
                0 => rng.next() as u8,
                1 => ((i * 7 + case * 13) % 256) as u8,
                _ => [0u8, 255][rng.below(2) as usize],
            })
            .collect();
        let yw = pack_bytes(&y_bytes);
        let blk = fdct_quant_y_block(&yw, &qy);
        let cw = coef_words(&blk);

        let mut inp_plain = yw.clone();
        inp_plain.extend(cw);
        assert!(fdct_quant_y_native(&inp_plain, &qy, false).is_ok());
        assert!(walk(&gy_plain, &inp_plain).is_some(), "fdct-y plain case {case}");

        let mut inp_valid = inp_plain.clone();
        inp_valid.push(0);
        assert!(fdct_quant_y_native(&inp_valid, &qy, true).is_ok());
        assert!(walk(&gy_dummy, &inp_valid).is_some(), "fdct-y valid case {case}");

        // Off-by-one on a coefficient slot rejected by both plain and dummy-capable gates.
        let z = (case * 11) % 64;
        for d in [1i16, -1] {
            let mut bad = blk;
            bad[z] += d;
            if bad[z].unsigned_abs() > if z == 0 { 2047 } else { 1023 } {
                continue;
            }
            let mut bad_plain = yw.clone();
            bad_plain.extend(coef_words(&bad));
            assert!(fdct_quant_y_native(&bad_plain, &qy, false).is_err());
            assert!(walk(&gy_plain, &bad_plain).is_none());
            let mut bad_edge = bad_plain;
            bad_edge.push(0);
            assert!(fdct_quant_y_native(&bad_edge, &qy, true).is_err());
            assert!(walk(&gy_dummy, &bad_edge).is_none());
        }

        // Dummy block mode (is_dummy = 1): DC matches prev_coef_0, AC = 0.
        let mut dummy_blk = [0i16; 64];
        dummy_blk[0] = blk[0];
        let mut inp_dummy = vec![cw[0], 0, 0, 0];
        inp_dummy.extend(coef_words(&dummy_blk));
        inp_dummy.push(1);
        assert!(fdct_quant_y_native(&inp_dummy, &qy, true).is_ok());
        assert!(walk(&gy_dummy, &inp_dummy).is_some(), "fdct-y dummy case {case}");

        // Dummy DC mismatch, dummy AC nonzero, dummy AC -0, and invalid mode bits rejected.
        let mut bad_dc = dummy_blk;
        bad_dc[0] = if bad_dc[0] >= 2047 { bad_dc[0] - 1 } else { bad_dc[0] + 1 };
        let mut bad_dc_inp = vec![cw[0], 0, 0, 0];
        bad_dc_inp.extend(coef_words(&bad_dc));
        bad_dc_inp.push(1);
        assert!(fdct_quant_y_native(&bad_dc_inp, &qy, true).is_err());
        assert!(walk(&gy_dummy, &bad_dc_inp).is_none());

        let mut bad_ac = dummy_blk;
        bad_ac[1] = 1;
        let mut bad_ac_inp = vec![cw[0], 0, 0, 0];
        bad_ac_inp.extend(coef_words(&bad_ac));
        bad_ac_inp.push(1);
        assert!(fdct_quant_y_native(&bad_ac_inp, &qy, true).is_err());
        assert!(walk(&gy_dummy, &bad_ac_inp).is_none());

        let mut bad_neg0 = inp_dummy.clone();
        let at1 = circuits_pixel::quant::coef_bit(1);
        bad_neg0[PIX_WORDS + at1 / 128] ^= 1u128 << (at1 % 128);
        assert!(fdct_quant_y_native(&bad_neg0, &qy, true).is_err());
        assert!(walk(&gy_dummy, &bad_neg0).is_none());

        let mut bad_mode = inp_dummy;
        bad_mode[FDCT_Y_IN_WORDS] |= 2;
        assert!(fdct_quant_y_native(&bad_mode, &qy, true).is_err());
        assert!(walk(&gy_dummy, &bad_mode).is_none());

        // 4:2:2 chroma gate checks (full and bottom-edge).
        let halves: Vec<u128> = (0..8)
            .map(|_| {
                let b: [u8; 8] = std::array::from_fn(|_| rng.next() as u8);
                let mut padded = [0u8; 16];
                padded[..8].copy_from_slice(&b);
                pack_bytes(&padded)[0]
            })
            .collect();
        for has_bottom in [true, false] {
            let cblk = fdct_quant_c_422_block(&halves, has_bottom, &qc);
            let mut inp = halves.clone();
            inp.extend(coef_words(&cblk));
            if has_bottom {
                assert!(fdct_quant_c_422_native(&inp, &qc, false).is_ok());
                assert!(walk(&g422_plain, &inp).is_some());
            }
            inp.push(has_bottom as u128);
            assert!(fdct_quant_c_422_native(&inp, &qc, true).is_ok());
            assert!(walk(&g422_edge, &inp).is_some());
            let mut bad_mode = inp;
            bad_mode[FDCT_C_422_IN_WORDS] |= 2;
            assert!(fdct_quant_c_422_native(&bad_mode, &qc, true).is_err());
            assert!(walk(&g422_edge, &bad_mode).is_none());
        }
    }

    // 2. Full grid conformance against jpeg_ref::encode::encode_rgb_blocks_tables across even,
    //    odd-width, odd-height, and arbitrary partial dimensions.
    for (ow, oh) in [
        (32usize, 32usize),
        (24, 24),
        (16, 24),
        (24, 16),
        (20, 12),
        (12, 20),
        (21, 13),
        (9, 15),
        (8, 8),
        (2, 2),
        (1, 3),
    ] {
        let data: Vec<u8> = (0..ow * oh * 3).map(|_| rng.next() as u8).collect();
        let img = RgbImage { width: ow as u32, height: oh as u32, data: data.clone() };
        let ref_blocks = encode_rgb_blocks_tables(&img, Sampling::Yuv420, &tables[0], &tables[1], &tables[2]);
        let (tx, ty) = (ow.div_ceil(8), oh.div_ceil(8));
        let data_ref: &[u8] = &data;
        let tiles: Vec<[u128; 8]> = (0..ty)
            .flat_map(|by| (0..tx).map(move |bx| rgb_tile_to_ycc_words(data_ref, ow, oh, bx, by)))
            .collect();
        let (mcols, mrows) = (ow.div_ceil(16), oh.div_ceil(16));
        for oy in 0..mrows {
            for ox in 0..mcols {
                let om = oy * mcols + ox;
                let has_right = 2 * ox + 1 < tx;
                let has_bottom = 2 * oy + 1 < ty;
                let sx0 = 2 * ox;
                let sx1 = (2 * ox + 1).min(tx - 1);
                let sy0 = 2 * oy;
                let sy1 = (2 * oy + 1).min(ty - 1);

                let mut prev_cw0 = 0u128;
                for b in 0..4 {
                    let (bv, bh) = (b / 2, b % 2);
                    let valid = (bh == 0 || has_right) && (bv == 0 || has_bottom);
                    let want = ref_blocks[6 * om + b];
                    let cw = coef_words(&want);
                    let mut inp = if valid {
                        let sx = if bh == 0 { sx0 } else { sx1 };
                        let sy = if bv == 0 { sy0 } else { sy1 };
                        tiles[sy * tx + sx][..PIX_WORDS].to_vec()
                    } else {
                        vec![prev_cw0, 0, 0, 0]
                    };
                    inp.extend(cw);
                    inp.push((!valid) as u128);
                    assert!(fdct_quant_y_native(&inp, &qy, true).is_ok(), "{ow}x{oh} MCU ({ox},{oy}) Y{b}");
                    assert!(walk(&gy_dummy, &inp).is_some(), "{ow}x{oh} MCU ({ox},{oy}) Y{b} rejected");
                    prev_cw0 = cw[0];
                }
                for c in 0..2 {
                    let ci = PIX_WORDS + c;
                    let cri = PIX_WORDS + 2 + c;
                    let q00 = tiles[sy0 * tx + sx0][ci];
                    let q01 = if has_right { tiles[sy0 * tx + sx1][ci] } else { tiles[sy0 * tx + sx0][cri] };
                    let (q10, q11) = if has_bottom {
                        let l = tiles[sy1 * tx + sx0][ci];
                        let r = if has_right { tiles[sy1 * tx + sx1][ci] } else { tiles[sy1 * tx + sx0][cri] };
                        (l, r)
                    } else {
                        (0, 0)
                    };
                    let want = ref_blocks[6 * om + 4 + c];
                    let mut inp = vec![q00, q01, q10, q11];
                    inp.extend(coef_words(&want));
                    if has_bottom && c == 0 {
                        assert!(fdct_quant_c_native(&inp, &qc, false).is_ok());
                        assert!(walk(&gc_plain, &inp).is_some());
                    }
                    inp.push(has_bottom as u128);
                    let q = &tables[1 + c];
                    let g = if c == 0 { &gc_edge } else { &gr_edge };
                    assert!(fdct_quant_c_native(&inp, q, true).is_ok(), "{ow}x{oh} MCU ({ox},{oy}) C{c}");
                    assert!(walk(g, &inp).is_some(), "{ow}x{oh} MCU ({ox},{oy}) C{c} rejected");

                    // Off-by-one and invalid mode checks on chroma edge gate.
                    if (ow, oh) == (21, 13) || (ow, oh) == (1, 3) {
                        let mut bad = want;
                        bad[0] += if bad[0] >= 2047 { -1 } else { 1 };
                        let mut bad_inp = vec![q00, q01, q10, q11];
                        bad_inp.extend(coef_words(&bad));
                        bad_inp.push(has_bottom as u128);
                        assert!(fdct_quant_c_native(&bad_inp, q, true).is_err());
                        assert!(walk(g, &bad_inp).is_none());

                        let mut bad_mode = inp;
                        bad_mode[FDCT_C_IN_WORDS] |= 2;
                        assert!(fdct_quant_c_native(&bad_mode, q, true).is_err());
                        assert!(walk(g, &bad_mode).is_none());
                    }
                }
            }
        }
    }

    // 3. Cross-check 16x16 RGB MCU directly against jpeg_ref::encode::encode_mcu_420.
    let data: Vec<u8> = (0..16 * 16 * 3).map(|_| rng.next() as u8).collect();
    let rgb: [[u8; 3]; 256] = std::array::from_fn(|i| [data[3 * i], data[3 * i + 1], data[3 * i + 2]]);
    let ref_mcu = encode_mcu_420(&rgb, &qy, &qc);
    let t: [[u128; 8]; 4] = [
        rgb_tile_to_ycc_words(&data, 16, 16, 0, 0),
        rgb_tile_to_ycc_words(&data, 16, 16, 1, 0),
        rgb_tile_to_ycc_words(&data, 16, 16, 0, 1),
        rgb_tile_to_ycc_words(&data, 16, 16, 1, 1),
    ];
    for b in 0..4 {
        assert_eq!(fdct_quant_y_block(&t[b][..PIX_WORDS], &qy), ref_mcu[b]);
    }
    assert_eq!(fdct_quant_c_block(&[t[0][4], t[1][4], t[2][4], t[3][4]], true, &qc), ref_mcu[4]);
    assert_eq!(fdct_quant_c_block(&[t[0][5], t[1][5], t[2][5], t[3][5]], true, &qc), ref_mcu[5]);
}

/// Every halo byte the pixel gate reads, taken from the edge words of the source blocks
/// `halo_sources` names, equals the clamped neighbouring sample of the chroma plane.
#[test]
fn halo_sources_match_the_clamped_plane() {
    let mut rng = Rng(5);
    for (cols, rows) in [(2usize, 2usize), (3, 2), (4, 5), (1, 3)] {
        let (cw, ch) = (8 * cols, 8 * rows);
        let plane: Vec<u8> = (0..cw * ch).map(|_| rng.next() as u8).collect();
        let block = |m: usize| -> [u8; 64] {
            let (mx, my) = (m % cols, m / cols);
            std::array::from_fn(|i| plane[(8 * my + i / 8) * cw + 8 * mx + i % 8])
        };
        let sample = |x: isize, y: isize| plane[y.clamp(0, ch as isize - 1) as usize * cw + x.clamp(0, cw as isize - 1) as usize];
        for my in 0..rows {
            for mx in 0..cols {
                let src = halo_sources(mx, my, cols, rows);
                let w: Vec<u128> = src.iter().map(|s| edge_words(&block(s.mcu))[s.edge]).collect();
                let (x0, y0) = (8 * mx as isize, 8 * my as isize);
                for i in 0..8 {
                    let i_ = i as isize;
                    assert_eq!(byte_of(&w[0..1], i), sample(x0 + i_, y0 - 1), "top");
                    assert_eq!(byte_of(&w[1..2], i), sample(x0 + i_, y0 + 8), "bottom");
                    assert_eq!(byte_of(&w[2..3], i), sample(x0 - 1, y0 + i_), "left");
                    assert_eq!(byte_of(&w[3..4], i), sample(x0 + 8, y0 + i_), "right");
                }
                assert_eq!(byte_of(&w[4..5], 8), sample(x0 - 1, y0 - 1), "top-left");
                assert_eq!(byte_of(&w[5..6], 8), sample(x0 + 8, y0 - 1), "top-right");
                assert_eq!(byte_of(&w[6..7], 8), sample(x0 - 1, y0 + 8), "bottom-left");
                assert_eq!(byte_of(&w[7..8], 8), sample(x0 + 8, y0 + 8), "bottom-right");
            }
        }
    }
}

#[test]
fn pixel_edge_gate_matches_reference_and_padding_invariance() {
    let mut rng = Rng(2026);
    let pc = pixel_edge_gate();
    assert_eq!(pc.inputs.len(), PIXEL_EDGE_IN_WORDS);
    assert_eq!(pc.outputs.len(), PIXEL_EDGE_OUT_WORDS);
    let pg = gate(&pc, "pixel-edge");

    let xor_word_byte = |words: &mut [u128], word: usize, byte: usize, mask: u8| {
        words[word] ^= (mask as u128) << (8 * byte);
    };

    for &(cw_mcu, ch_mcu, rep) in &[
        (8usize, 8usize, false),
        (4, 8, false),
        (8, 4, false),
        (4, 4, false),
        (5, 8, false),
        (8, 5, false),
        (5, 3, false),
        (6, 5, false),
        (1, 7, false),
        (2, 4, true),
        (1, 1, true),
    ] {
        // Use mid-range inputs (bytes in [64, 191]) so single-bit flips on true border samples
        // do not saturate the [0, 255] RGB clamp and visibly affect the output tile.
        let mut inp: Vec<u128> = (0..PIXEL_IN_WORDS)
            .map(|_| {
                let bytes: [u8; 16] = std::array::from_fn(|_| 64 + (rng.next() % 128) as u8);
                pack_bytes(&bytes)[0]
            })
            .collect();
        inp.push(pixel_edge_mode(cw_mcu, ch_mcu, rep));
        let want = pixel_edge_native(&inp).expect("valid pixel-edge mode");
        assert_eq!(walk(&pg, &inp).as_deref(), Some(&want[..]), "pixel-edge ({cw_mcu},{ch_mcu},{rep})");
        if (cw_mcu, ch_mcu, rep) == (8, 8, false) {
            // Complete (8,8,false) pixel-edge output prefix must equal pixel_native bit-for-bit.
            assert_eq!(&want[..PIXEL_OUT_WORDS], &pixel_native(&inp[..PIXEL_IN_WORDS])[..]);
        }

        // Perturbing both unwired whole-word padding and intra-word padding bytes must leave all
        // 8 output words of `pixel_edge_gate` bit-identical.
        let mut inp_pad = inp.clone();
        let (w_src, h_src) = (2 * cw_mcu, 2 * ch_mcu);
        for blk in 0..4 {
            let (bv, bh) = (blk / 2, blk % 2);
            for r in 0..8 {
                for c in 0..8 {
                    let gx = 8 * bh + c;
                    let gy = 8 * bv + r;
                    if gx >= w_src || gy >= h_src {
                        let w = PIX_WORDS * blk + r / 2;
                        let byte = (r % 2) * 8 + c;
                        xor_word_byte(&mut inp_pad, w, byte, 0x80);
                    }
                }
            }
        }
        for comp in 0..2 {
            let base = 4 * PIX_WORDS + comp * (PIX_WORDS + 8);
            for r in 0..8 {
                for c in 0..8 {
                    if c >= cw_mcu || r >= ch_mcu {
                        let w = base + r / 2;
                        let byte = (r % 2) * 8 + c;
                        xor_word_byte(&mut inp_pad, w, byte, 0x80);
                    }
                }
            }
            let h = base + PIX_WORDS;
            for c in cw_mcu..8 {
                xor_word_byte(&mut inp_pad, h, c, 0x80);
            }
            for r in ch_mcu..8 {
                xor_word_byte(&mut inp_pad, h + 2, r, 0x80);
            }
            if cw_mcu < 8 {
                inp_pad[h + 3] ^= u128::MAX;
                inp_pad[h + 5] ^= u128::MAX;
                inp_pad[h + 7] ^= u128::MAX;
            }
            if ch_mcu < 8 {
                inp_pad[h + 1] ^= u128::MAX;
                inp_pad[h + 6] ^= u128::MAX;
            }
        }
        assert_eq!(
            walk(&pg, &inp_pad).as_deref(),
            Some(&want[..]),
            "intra-word or whole-word padding altered pixel-edge ({cw_mcu},{ch_mcu},{rep}) output"
        );

        // True border single-bit sensitivity: flipping bit 6 (^= 0x40) of the true right-edge or
        // bottom-edge luma pixel or Cb sample must change `pixel_edge_gate`'s output.
        for (label, word, byte) in [
            (
                "true right-edge luma",
                PIX_WORDS * ((w_src - 1) / 8),
                (w_src - 1) % 8,
            ),
            (
                "true bottom-edge luma",
                PIX_WORDS * (2 * ((h_src - 1) / 8)) + ((h_src - 1) % 8) / 2,
                (((h_src - 1) % 8) % 2) * 8,
            ),
            (
                "true right-edge Cb",
                4 * PIX_WORDS,
                cw_mcu - 1,
            ),
            (
                "true bottom-edge Cb",
                4 * PIX_WORDS + (ch_mcu - 1) / 2,
                ((ch_mcu - 1) % 2) * 8,
            ),
        ] {
            let mut inp_edge = inp.clone();
            xor_word_byte(&mut inp_edge, word, byte, 0x40);
            let got = walk(&pg, &inp_edge).expect("valid perturbed true edge");
            assert_ne!(
                got, want,
                "{label} single-bit flip did not change pixel-edge ({cw_mcu},{ch_mcu},{rep}) output"
            );
        }
    }
    // Reject non-thermometer, upper-bit, and replicate-with-cw>2 modes.
    for bad_m in [0b0101u128, (0b0101u128 << 7), (1u128 << 14) | 0b11, 1u128 << 15] {
        let mut bad_inp: Vec<u128> = (0..PIXEL_IN_WORDS).map(|_| rng.next() as u128).collect();
        bad_inp.push(bad_m);
        assert!(pixel_edge_native(&bad_inp).is_err());
        assert!(walk(&pg, &bad_inp).is_none(), "invalid pixel-edge mode {bad_m:#x} accepted");
    }
}
