//! The scaled IDCT downscale's gates (factor 4: `dequant_idct_2x2_quad_gate`; factor 8:
//! `range_check_gate` and `dc8_group_gate`) against their native evaluations and `jpeg-ref`'s
//! `idct_2x2` / `idct_1x1`, evaluated through Flock's gate walk (`BooleanGate::eval_walk`):
//! honest inputs over several tables, layouts, samplings and tone curves, and out-of-range
//! coefficients (read or not by the reduced IDCT) rejected. Prints each gate's cost.

use std::panic::{AssertUnwindSafe, catch_unwind};

use circuits_pixel::resize::{
    COEF_WORDS, DC8_IN_WORDS, DQ_MAX, QuadLayout, WordCircuit, dc8_group_gate, dc8_group_native, dc8_out_words,
    dc8_sample_map, dequant_idct_2x2_quad_gate, dequant_idct_2x2_quad_native, pack_bytes, range_check_gate,
    range_check_in_words, range_check_native,
};
use flock_core::circuit::boolean::BooleanGate;
use flock_core::field::F128;
use jpeg_ref::idct::{ZIGZAG_TO_NATURAL, idct_1x1, idct_2x2};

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
    let fi: Vec<F128> = inp.iter().map(|&w| F128::new(w as u64, (w >> 64) as u64)).collect();
    let mut out = Vec::new();
    catch_unwind(AssertUnwindSafe(|| g.eval_walk(&fi, &mut out)))
        .ok()
        .map(|_| out.iter().map(|w| w.lo as u128 | (w.hi as u128) << 64).collect())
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

/// A random block within the range bounds of `q` (some entries at the bounds); `dc` separately.
fn block(rng: &mut Rng, q: &[u16; 64]) -> ([i16; 64], i32) {
    let mut c = [0i16; 64];
    for z in 1..64 {
        let b = (DQ_MAX / q[z] as u32).min(1023) as i64;
        let v = match rng.below(6) {
            0 => b,
            1 => -b,
            2 | 3 => 0,
            _ => rng.below(2 * b as u64 + 1) as i64 - b,
        };
        c[z] = v as i16;
    }
    let bdc = (DQ_MAX / q[0] as u32) as i64;
    let dc = match rng.below(4) {
        0 => bdc,
        1 => -bdc,
        _ => rng.below(2 * bdc as u64 + 1) as i64 - bdc,
    };
    // Slot 0 of the coefficient words holds the DC difference, which the gates ignore.
    c[0] = rng.below(2047) as i16 - 1023;
    (c, dc as i32)
}

fn dequant(c: &[i16; 64], dc: i32, q: &[u16; 64]) -> [i32; 64] {
    let mut d = [0i32; 64];
    for z in 0..64 {
        d[ZIGZAG_TO_NATURAL[z]] = if z == 0 { dc } else { c[z] as i32 } * q[z] as i32;
    }
    d
}

fn set_dc(word: &mut u128, field: usize, dc: i32) {
    *word &= !(0xFFFu128 << (12 * field));
    *word |= ((dc as u32 & 0xFFF) as u128) << (12 * field);
}

fn lut_of(seed: u64) -> [u8; 256] {
    let mut r = Rng(seed);
    std::array::from_fn(|_| r.below(256) as u8)
}

#[test]
fn quad_2x2_gate_matches_native_and_rejects_out_of_range() {
    let mut rng = Rng(0x2b2b_9e37_79b9_1d37);
    let ramp: [u16; 64] = std::array::from_fn(|z| (z as u16) + 1);
    let tables: [(&str, [u16; 64]); 5] = [
        ("q75", scaled(&ANNEX_K_Y, 75)),
        ("q10", scaled(&ANNEX_K_Y, 10)),
        ("ones", [1u16; 64]),
        ("q99", scaled(&ANNEX_K_Y, 99)),
        ("ramp", ramp),
    ];
    let layouts = [QuadLayout::Mcu420, QuadLayout::Pair422, QuadLayout::Group { blk: 4 }, QuadLayout::Group { blk: 2 }];
    let lut = lut_of(7);
    for (label, q) in tables {
        for layout in layouts {
            for tone in [None, Some(&lut)] {
                if tone.is_some() && label != "q75" {
                    continue;
                }
                let c = dequant_idct_2x2_quad_gate(&q, layout, tone);
                let g = gate(&c, "dq2x2");
                if label == "q75" {
                    eprintln!(
                        "dq2x2 {layout:?} tone={}: ands {} materialized {} useful bits {}",
                        tone.is_some(),
                        c.ands,
                        c.materialized,
                        c.useful_bits()
                    );
                }
                for trial in 0..6 {
                    let mut inp = vec![0u128; layout.in_words()];
                    for w in 4 * COEF_WORDS..layout.in_words() {
                        inp[w] = (rng.next() as u128) << 64 | rng.next() as u128;
                    }
                    let mut want = [0u8; 16];
                    for k in 0..4 {
                        let (cc, dc) = block(&mut rng, &q);
                        inp[COEF_WORDS * k..COEF_WORDS * (k + 1)].copy_from_slice(&coef_words(&cc));
                        let (w, f) = layout.dc_of(k);
                        set_dc(&mut inp[4 * COEF_WORDS + w], f, dc);
                        let px = idct_2x2(&dequant(&cc, dc, &q));
                        for r in 0..2 {
                            for col in 0..2 {
                                let v = px[2 * r + col];
                                want[(2 * (k / 2) + r) * 4 + 2 * (k % 2) + col] = tone.map_or(v, |t| t[v as usize]);
                            }
                        }
                    }
                    let want = pack_bytes(&want)[0];
                    let native = dequant_idct_2x2_quad_native(&inp, &q, layout, tone).expect("in range");
                    assert_eq!(native, want, "{label} {layout:?} trial {trial}: native");
                    let got = walk(&g, &inp).expect("honest quad rejected");
                    assert_eq!(got, vec![want], "{label} {layout:?} trial {trial}: walk");

                    // One coefficient out of range (any slot, read by the 2x2 IDCT or not).
                    let k = rng.below(4) as usize;
                    let z = 1 + rng.below(63) as usize;
                    let b = DQ_MAX / q[z] as u32;
                    if b < 1023 {
                        let mut bad = inp.clone();
                        let mut cc = [0i16; 64];
                        cc[z] = -((b + 1) as i16);
                        let words = coef_words(&cc);
                        bad[COEF_WORDS * k..COEF_WORDS * (k + 1)].copy_from_slice(&words);
                        assert!(dequant_idct_2x2_quad_native(&bad, &q, layout, tone).is_err());
                        assert!(walk(&g, &bad).is_none(), "{label} {layout:?}: AC slot {z} out of range accepted");
                    }
                    let bdc = DQ_MAX / q[0] as u32;
                    if bdc < 2047 {
                        let mut bad = inp.clone();
                        let (w, f) = layout.dc_of(k);
                        set_dc(&mut bad[4 * COEF_WORDS + w], f, (bdc + 1) as i32);
                        assert!(dequant_idct_2x2_quad_native(&bad, &q, layout, tone).is_err());
                        assert!(walk(&g, &bad).is_none(), "{label} {layout:?}: DC out of range accepted");
                    }
                }
            }
        }
    }
}

#[test]
fn range_check_gate_accepts_in_range_and_rejects_every_slot() {
    let mut rng = Rng(0x7777_1234_5678_9abc);
    let (y, c) = (scaled(&ANNEX_K_Y, 50), scaled(&ANNEX_K_Y, 30));
    for nb in [6usize, 4, 3] {
        let tables: Vec<[u16; 64]> = (0..nb).map(|b| if b + 2 < nb { y } else { c }).collect();
        let circ = range_check_gate(&tables);
        eprintln!("range nb={nb}: ands {} useful bits {}", circ.ands, circ.useful_bits());
        let g = gate(&circ, "range");
        for _ in 0..4 {
            let mut inp = vec![0u128; range_check_in_words(nb)];
            inp[COEF_WORDS * nb] = (rng.next() as u128) << 64 | rng.next() as u128;
            for (b, q) in tables.iter().enumerate() {
                let (cc, dc) = block(&mut rng, q);
                inp[COEF_WORDS * b..COEF_WORDS * (b + 1)].copy_from_slice(&coef_words(&cc));
                set_dc(&mut inp[COEF_WORDS * nb], b, dc);
            }
            range_check_native(&inp, &tables).expect("in range");
            assert_eq!(walk(&g, &inp), Some(Vec::new()), "nb={nb}: honest MCU rejected");
            for z in [0usize, 1, 10, 36, 63] {
                let b = rng.below(nb as u64) as usize;
                let mut bad = inp.clone();
                if z == 0 {
                    set_dc(&mut bad[COEF_WORDS * nb], b, -((DQ_MAX / tables[b][0] as u32) as i32) - 1);
                } else {
                    let mut cc = [0i16; 64];
                    cc[z] = ((DQ_MAX / tables[b][z] as u32) + 1).min(1023) as i16;
                    if (DQ_MAX / tables[b][z] as u32) >= 1023 {
                        continue;
                    }
                    bad[COEF_WORDS * b..COEF_WORDS * (b + 1)].copy_from_slice(&coef_words(&cc));
                }
                assert!(range_check_native(&bad, &tables).is_err());
                assert!(walk(&g, &bad).is_none(), "nb={nb}: slot {z} of block {b} out of range accepted");
            }
        }
    }
}

#[test]
fn dc8_group_gate_matches_native_and_idct_1x1() {
    let mut rng = Rng(0x0dc8_0dc8_1234_4321);
    let lut = lut_of(11);
    for nb in [6usize, 4, 3] {
        for (dc_q, tone) in [([8u16, 9, 9], None), ([1, 1, 1], None), ([255, 17, 3], None), ([16, 17, 17], Some(&lut))] {
            let circ = dc8_group_gate(nb, dc_q, tone);
            eprintln!(
                "dc8 nb={nb} q={dc_q:?} tone={}: ands {} useful bits {}",
                tone.is_some(),
                circ.ands,
                circ.useful_bits()
            );
            let g = gate(&circ, "dc8");
            let map = dc8_sample_map(nb);
            assert_eq!(map.len(), 16 * nb);
            let n_out = dc8_out_words(nb);
            for _ in 0..4 {
                let mut inp: Vec<u128> = (0..DC8_IN_WORDS).map(|_| (rng.next() as u128) << 64 | rng.next() as u128).collect();
                let mut want = vec![0u8; 16 * n_out];
                for &(word, byte, w, f) in &map {
                    let comp = if word < n_out - 2 { 0 } else { word - (n_out - 2) + 1 };
                    let b = (DQ_MAX / dc_q[comp] as u32) as i64;
                    let dc = (rng.below(2 * b as u64 + 1) as i64 - b) as i32;
                    set_dc(&mut inp[w], f, dc);
                    let v = idct_1x1(dc * dc_q[comp] as i32);
                    want[16 * word + byte] = if comp == 0 { tone.map_or(v, |t| t[v as usize]) } else { v };
                }
                let want = pack_bytes(&want);
                assert_eq!(dc8_group_native(&inp, nb, dc_q, tone), want, "nb={nb}: native");
                assert_eq!(walk(&g, &inp).expect("honest group rejected"), want, "nb={nb}: walk");
            }
        }
    }
}
