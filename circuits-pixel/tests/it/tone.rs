//! Public tone curves: the lookup-table programs of `circuits_pixel::tone` against their tables,
//! and the tone requantization gate (`tone_requant_gate`) and tone half-scale IDCT gate
//! (`dequant_idct_4x4_tone_gate`) against their native evaluations and `jpeg-ref`, evaluated
//! through Flock's gate walk. Prints the cost of each gate next to the gate without the curve.

use std::panic::{AssertUnwindSafe, catch_unwind};

use circuits_pixel::resize::{
    COEF_WORDS, DQ_MAX, WordCircuit, dequant_idct_4x4_gate, dequant_idct_4x4_tone_gate, dequant_idct_4x4_tone_native,
    requant_block, requant_gate, tone_requant_block, tone_requant_gate, tone_requant_native,
};
use circuits_pixel::tone::{eval_program, lut_program};
use flock_core::circuit::boolean::BooleanGate;
use flock_core::field::F128;
use jpeg_ref::idct::{ZIGZAG_TO_NATURAL, idct_4x4};
use jpeg_ref::resize::ijg_quality_tables;
use jpeg_ref::tone::ToneSpec;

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

/// Source-block inputs (coefficient words with a random DC difference in slot 0, and the
/// `dc_out` word with the block's absolute DC at field `blk`).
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

/// Random in-range source blocks (dense, sparse, and DC-only) for table `q`.
fn blocks(rng: &mut Rng, q: &[u16; 64], n: usize) -> Vec<([i16; 64], i32)> {
    let bdc = (DQ_MAX / q[0] as u32) as i32;
    (0..n)
        .map(|case| {
            let dc = (rng.below(2 * bdc as u64 + 1) as i32) - bdc;
            let coef = std::array::from_fn(|z| {
                if z == 0 || case % 4 == 3 || (case % 4 == 2 && rng.below(4) > 0) {
                    0
                } else {
                    let b = (DQ_MAX / q[z] as u32).min(1023) as u64;
                    let b = if case % 4 == 1 { b.min(6) } else { b };
                    (rng.below(2 * b + 1) as i64 - b as i64) as i16
                }
            });
            (coef, dc)
        })
        .collect()
}

fn specs() -> Vec<(String, [u8; 256])> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let random: [u8; 256] = std::array::from_fn(|_| rng.next() as u8);
    let mut out: Vec<(String, [u8; 256])> = ["brightness:+32", "contrast:3/2", "gamma:1/2", "levels:16/235", "gamma:7/3"]
        .iter()
        .map(|s| (s.to_string(), ToneSpec::parse(s).unwrap().lut()))
        .collect();
    out.push(("random".into(), random));
    out
}

#[test]
fn lut_programs_are_exact() {
    for (name, t) in specs() {
        let p = lut_program(&t);
        for x in 0..=255u8 {
            assert_eq!(eval_program(&p, x), t[x as usize], "{name}: x = {x}");
        }
        eprintln!("{name}: {} ANDs per sample (outer bits {:#010b})", p.ands(), p.outer);
    }
}

#[test]
fn tone_requant_gate_matches_native() {
    let mut rng = Rng(0x7a3d_1f00_5eed_0001);
    let [l75, _] = ijg_quality_tables(75).unwrap();
    let [l50, _] = ijg_quality_tables(50).unwrap();
    let plain = requant_gate(&l75, &l50, 0);
    let pg = gate(&plain, "rq0");
    eprintln!(
        "requant (q75 -> q50): {} ANDs, {} materialized, {} assertions, useful bits {}",
        plain.ands,
        plain.materialized,
        plain.assertions,
        pg.r1cs().useful_bits
    );
    for (name, lut) in specs() {
        for blk in [0usize, 3] {
            let c = tone_requant_gate(&l75, &l50, blk, &lut);
            let g = gate(&c, "tq");
            if blk == 0 {
                eprintln!(
                    "tone requant {name}: {} ANDs (+{}), {} materialized (+{}), useful bits {} (+{})",
                    c.ands,
                    c.ands - plain.ands,
                    c.materialized,
                    c.materialized as i64 - plain.materialized as i64,
                    g.r1cs().useful_bits,
                    g.r1cs().useful_bits as i64 - pg.r1cs().useful_bits as i64
                );
            }
            for (i, (coef, dc)) in blocks(&mut rng, &l75, 12).into_iter().enumerate() {
                let src = dq_inputs(&mut rng, &coef, dc, blk);
                let out = tone_requant_block(&src, &l75, &l50, blk, &lut).unwrap();
                // jpeg-ref: dequantize, IDCT, the curve, FDCT, quantize.
                let mut zz = coef;
                zz[0] = dc as i16;
                let mut nat = [0i32; 64];
                for z in 0..64 {
                    nat[ZIGZAG_TO_NATURAL[z]] = zz[z] as i32 * l75[z] as i32;
                }
                let px = jpeg_ref::idct::idct_islow(&nat).map(|v| lut[v as usize]);
                assert_eq!(out, jpeg_ref::fdct::fdct_and_quantize(&px, &l50), "{name} blk {blk} case {i}: native vs jpeg-ref");
                let mut inp = src.clone();
                inp.extend(coef_words(&out));
                tone_requant_native(&inp, &l75, &l50, blk, &lut).unwrap();
                assert!(walk(&g, &inp).is_some(), "{name} blk {blk} case {i}: honest row rejected");
                // A tampered output coefficient, and the block without the curve (when it differs).
                let mut bad = out;
                bad[(i * 7) % 64] += 1;
                let mut inp_bad = src.clone();
                inp_bad.extend(coef_words(&bad));
                assert!(walk(&g, &inp_bad).is_none(), "{name} blk {blk} case {i}: tampered coefficient accepted");
                let untoned = requant_block(&src, &l75, &l50, blk).unwrap();
                if untoned != out {
                    let mut inp_u = src.clone();
                    inp_u.extend(coef_words(&untoned));
                    assert!(walk(&g, &inp_u).is_none(), "{name} blk {blk} case {i}: block without the curve accepted");
                }
            }
        }
    }
}

#[test]
fn tone_dequant_idct_4x4_gate_matches_native() {
    let mut rng = Rng(0x7a3d_1f00_5eed_0002);
    let [l75, _] = ijg_quality_tables(75).unwrap();
    let plain = dequant_idct_4x4_gate(&l75, 0);
    let pg = gate(&plain, "dq4x4");
    eprintln!("dq4x4 (q75): {} ANDs, {} materialized, useful bits {}", plain.ands, plain.materialized, pg.r1cs().useful_bits);
    for (name, lut) in specs() {
        for blk in [0usize, 2] {
            let c = dequant_idct_4x4_tone_gate(&l75, blk, &lut);
            let g = gate(&c, "dq4x4t");
            if blk == 0 {
                eprintln!(
                    "tone dq4x4 {name}: {} ANDs (+{}), {} materialized, useful bits {} (+{})",
                    c.ands,
                    c.ands - plain.ands,
                    c.materialized,
                    g.r1cs().useful_bits,
                    g.r1cs().useful_bits as i64 - pg.r1cs().useful_bits as i64
                );
            }
            for (i, (coef, dc)) in blocks(&mut rng, &l75, 12).into_iter().enumerate() {
                let inp = dq_inputs(&mut rng, &coef, dc, blk);
                let native = dequant_idct_4x4_tone_native(&inp, &l75, blk, &lut).unwrap();
                let mut zz = coef;
                zz[0] = dc as i16;
                let mut nat = [0i32; 64];
                for z in 0..64 {
                    nat[ZIGZAG_TO_NATURAL[z]] = zz[z] as i32 * l75[z] as i32;
                }
                let tile = idct_4x4(&nat).map(|v| lut[v as usize]);
                assert_eq!(native, circuits_pixel::resize::pack_bytes(&tile)[0], "{name} blk {blk} case {i}: native vs jpeg-ref");
                assert_eq!(walk(&g, &inp).as_deref(), Some(&[native][..]), "{name} blk {blk} case {i}");
            }
        }
    }
}
