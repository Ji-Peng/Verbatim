//! `report_resize_counts [file.jpg]`: AND gates, assertions, committed bits per row and
//! compile time of the downscale edit's gate types, for the quantization tables of a 4:2:0
//! file (default: the Annex K tables scaled to quality 75, as libjpeg's `jpeg_set_quality`).

use std::time::Instant;

use circuits_pixel::idct::idct_block;
use circuits_pixel::idct4x4::idct_4x4_block;
use circuits_pixel::resize::{
    DQ_BITS, FourTileMode, WordCircuit, compile_words, dequant_idct_4x4_gate, dequant_idct_gate,
    fdct_quant_4tile_gate, fdct_quant_c_422_gate, fdct_quant_c_gate, fdct_quant_y_gate,
    pixel_422_gate, pixel_edge_gate, pixel_gate,
};

/// Annex K luminance and chrominance tables in zig-zag order.
const ANNEX_K_Y: [u16; 64] = [
    16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16, 19, 24, 40, 26, 24, 22, 22, 24, 49, 35, 37, 29, 40, 58, 51, 61, 60,
    57, 51, 56, 55, 64, 72, 92, 78, 64, 68, 87, 69, 55, 56, 80, 109, 81, 87, 95, 98, 103, 104, 103, 62, 77, 113, 121, 112,
    100, 120, 92, 101, 103, 99,
];
const ANNEX_K_C: [u16; 64] = [
    17, 18, 18, 24, 21, 24, 47, 26, 26, 47, 99, 66, 56, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99,
];

fn scaled(t: &[u16; 64], quality: u32) -> [u16; 64] {
    let s = if quality < 50 { 5000 / quality } else { 200 - 2 * quality };
    t.map(|v| ((v as u32 * s + 50) / 100).clamp(1, 255) as u16)
}

fn row(name: &str, c: &WordCircuit, secs: f64) {
    let useful = c.useful_bits();
    let k = (useful.next_power_of_two().trailing_zeros() as usize).max(7);
    println!(
        "| {name:<28} | {:>3} / {:>2} | {:>7} | {:>2} | {:>8} | {:>7} | {:>5.1} % | {:>5.2} s |",
        c.inputs.len(),
        c.outputs.len(),
        c.ands + c.assertions,
        c.assertions,
        c.materialized,
        useful,
        100.0 * useful as f64 / (1u64 << k) as f64,
        secs
    );
}

fn main() {
    let tables: [[u16; 64]; 3] = match std::env::args().nth(1) {
        Some(p) => {
            let bytes = std::fs::read(&p).expect("read the file");
            let parsed = jpeg_ref::parse::parse_jpeg(&bytes).expect("parse");
            let t = jpeg_ref::resize::component_tables(&parsed).expect("tables");
            [t[0], t[1], t[2]]
        }
        None => [scaled(&ANNEX_K_Y, 75), scaled(&ANNEX_K_C, 75), scaled(&ANNEX_K_C, 75)],
    };
    println!("| gate | in / out words | ANDs (lowered) | assertions | materialized | useful bits | of 2^k | compile |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    let timed = |f: &dyn Fn() -> WordCircuit| {
        let t = Instant::now();
        let c = f();
        (c, t.elapsed().as_secs_f64())
    };
    let (c, s) = timed(&|| {
        compile_words(6, 4, |env, inp| {
            let x: [Vec<_>; 64] = std::array::from_fn(|i| inp[DQ_BITS * i..DQ_BITS * (i + 1)].to_vec());
            idct_block(env, &x, DQ_BITS).iter().flatten().copied().collect()
        })
    });
    row("IDCT alone, 12-bit input", &c, s);
    let (c, s) = timed(&|| dequant_idct_gate(&tables[0], 0, false));
    row("dequant+IDCT, luma", &c, s);
    let (c, s) = timed(&|| dequant_idct_gate(&tables[1], 4, true));
    row("dequant+IDCT, chroma (edges)", &c, s);
    let (c, s) = timed(&pixel_gate);
    row("pixel (upsample+ycc+ds)", &c, s);
    let (c, s) = timed(&pixel_edge_gate);
    row("pixel-edge (partial/right)", &c, s);
    let (c, s) = timed(&pixel_422_gate);
    row("pixel-422 (h2v1+ycc+ds)", &c, s);
    let (c, s) = timed(&|| fdct_quant_y_gate(&tables[0], false));
    row("fdct-quant-y (plain)", &c, s);
    let (c, s) = timed(&|| fdct_quant_y_gate(&tables[0], true));
    row("fdct-quant-y (with dummy)", &c, s);
    let (c, s) = timed(&|| fdct_quant_c_gate(&tables[1], false));
    row("fdct-quant-c (plain)", &c, s);
    let (c, s) = timed(&|| fdct_quant_c_gate(&tables[1], true));
    row("fdct-quant-c (bottom edge)", &c, s);
    let (c, s) = timed(&|| fdct_quant_c_422_gate(&tables[1], true));
    row("fdct-quant-c-422 (edge)", &c, s);
    let (c, s) = timed(&|| {
        compile_words(6, 1, |env, inp| {
            let x: [Vec<_>; 64] = std::array::from_fn(|i| inp[DQ_BITS * i..DQ_BITS * (i + 1)].to_vec());
            idct_4x4_block(env, &x, DQ_BITS).iter().flatten().copied().collect()
        })
    });
    row("IDCT 4x4 alone, 12-bit in", &c, s);
    let (c, s) = timed(&|| dequant_idct_4x4_gate(&tables[0], 0));
    row("dequant+IDCT 4x4, luma", &c, s);
    let (c, s) = timed(&|| dequant_idct_4x4_gate(&tables[1], 4));
    row("dequant+IDCT 4x4, chroma", &c, s);
    let (c, s) = timed(&|| fdct_quant_4tile_gate(&tables[0], FourTileMode::DummyOnly));
    row("fdct-4tile-y (dummy only)", &c, s);
    let (c, s) = timed(&|| fdct_quant_4tile_gate(&tables[0], FourTileMode::Edge { allow_dummy: true }));
    row("fdct-4tile-y (edge+dummy)", &c, s);
    let (c, s) = timed(&|| fdct_quant_4tile_gate(&tables[1], FourTileMode::Edge { allow_dummy: false }));
    row("fdct-4tile-c (edge)", &c, s);
}
