//! Prints exact compiled AND-constraint counts, witness bit counts, and baseline
//! comparisons for every gadget and stage in `circuits-pixel`.

use circuits_pixel::arith::{
    add_mod, add_signed_exact, clamp_s10_ge_neg256_to_u8, clamp_signed_to_u8, full_adder,
    half_adder,
};
use circuits_pixel::colour::{ycbcr_to_rgb, ycbcr_to_rgb_naive};
use circuits_pixel::dequant::{
    COEFF_BITS, DEQUANT_MAX_BITS, QUANT_BITS, dequant_block_const, dequant_block_private,
    dequant_const_sign_mag, dequant_const_twos_comp, dequant_private_sign_mag,
    dequant_private_twos_comp,
};
use circuits_pixel::idct::{
    IDCT_ADVERSARIAL_BITS, IDCT_I16_BITS, IDCT_NOMINAL_BITS, IdctWidths, idct_1d_pass,
    idct_1d_pass_naive, idct_block,
};
use circuits_pixel::mcu::{
    mcu_420_input_bits, mcu_420_pixel_stage, mcu_422_input_bits, mcu_422_pixel_stage,
    unpack_mcu_420_inputs, unpack_mcu_422_inputs,
};
use circuits_pixel::upsample::{
    H2v1Halo, H2v2Halo, upsample_h2v1_mcu, upsample_h2v1_mcu_naive, upsample_h2v2_mcu,
    upsample_h2v2_mcu_naive,
};
use circuits_pixel::{BitExpr, CircuitStats, CompiledCircuit};

fn row(name: &str, s: CircuitStats) {
    println!(
        "| {name:<40} | {:>9} | {:>10} | {:>9} | {:>9} | {:>9} | {:>5} | {:>11} |",
        s.and_constraints,
        s.witness_bits,
        s.input_bits,
        s.output_bits,
        s.internal_mat_rows,
        s.k_log,
        s.support_terms
    );
}

fn main() {
    println!(
        "| {:<40} | {:>9} | {:>10} | {:>9} | {:>9} | {:>9} | {:>5} | {:>11} |",
        "Gadget / Stage",
        "ANDs",
        "Witness",
        "In bits",
        "Out bits",
        "Int.Mat",
        "k_log",
        "Supp.Terms"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");

    // 1. Arithmetic primitives
    row(
        "half_adder (2:2)",
        CompiledCircuit::compile(2, |e, i| {
            let (s, c) = half_adder(e, i[0], i[1]);
            vec![s, c]
        })
        .stats(),
    );
    row(
        "full_adder (3:2)",
        CompiledCircuit::compile(3, |e, i| {
            let (s, c) = full_adder(e, i[0], i[1], i[2]);
            vec![s, c]
        })
        .stats(),
    );
    row(
        "add_mod (16-bit)",
        CompiledCircuit::compile(32, |e, i| add_mod(e, &i[0..16], &i[16..32])).stats(),
    );
    row(
        "add_signed_exact (16-bit -> 17-bit)",
        CompiledCircuit::compile(32, |e, i| add_signed_exact(e, &i[0..16], &i[16..32])).stats(),
    );
    row(
        "clamp_s10_ge_neg256_to_u8",
        CompiledCircuit::compile(10, |e, i| clamp_s10_ge_neg256_to_u8(e, i).to_vec()).stats(),
    );
    row(
        "clamp_signed_to_u8 (17-bit)",
        CompiledCircuit::compile(17, |e, i| clamp_signed_to_u8(e, i).to_vec()).stats(),
    );

    // 2. Dequantization
    row(
        "dequant const (12s * q=16, pow2)",
        CompiledCircuit::compile(COEFF_BITS, |e, i| dequant_const_twos_comp(e, i, 16, None))
            .stats(),
    );
    row(
        "dequant const (12s * q=99, 2's comp)",
        CompiledCircuit::compile(COEFF_BITS, |e, i| dequant_const_twos_comp(e, i, 99, None))
            .stats(),
    );
    row(
        "dequant const (12s * q=171, worst CSD=4)",
        CompiledCircuit::compile(COEFF_BITS, |e, i| dequant_const_twos_comp(e, i, 171, None))
            .stats(),
    );
    row(
        "dequant const (12sm * q=99, sign-mag)",
        CompiledCircuit::compile(12, |e, i| {
            dequant_const_sign_mag(e, i[11], &i[0..11], 99, None)
        })
        .stats(),
    );
    row(
        "dequant private (12s * 8u, Baugh-Wooley)",
        CompiledCircuit::compile(COEFF_BITS + QUANT_BITS, |e, i| {
            dequant_private_twos_comp(e, &i[0..COEFF_BITS], &i[COEFF_BITS..])
        })
        .stats(),
    );
    row(
        "dequant private (12sm * 8u, fused SM)",
        CompiledCircuit::compile(12 + QUANT_BITS, |e, i| {
            dequant_private_sign_mag(e, i[11], &i[0..11], &i[12..])
        })
        .stats(),
    );
    let annex_k_luma: [u8; 64] = [
        16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16, 19, 24, 40,
        26, 24, 22, 22, 24, 49, 35, 37, 29, 40, 58, 51, 61, 60, 57, 51,
        56, 55, 64, 72, 92, 78, 64, 68, 87, 69, 55, 56, 80, 109, 81, 87,
        95, 98, 103, 104, 103, 62, 77, 113, 121, 112, 100, 120, 92, 101, 103, 99,
    ];
    row(
        "dequant block const (Annex K Q50, 64x)",
        CompiledCircuit::compile(64 * COEFF_BITS, |e, i| {
            let cs: [Vec<BitExpr>; 64] =
                std::array::from_fn(|z| i[z * COEFF_BITS..(z + 1) * COEFF_BITS].to_vec());
            dequant_block_const(e, &cs, &annex_k_luma, DEQUANT_MAX_BITS)
                .into_iter()
                .flatten()
                .collect()
        })
        .stats(),
    );
    row(
        "dequant block private (64x 12s*8u)",
        CompiledCircuit::compile(64 * (COEFF_BITS + QUANT_BITS), |e, i| {
            let cs: [Vec<BitExpr>; 64] =
                std::array::from_fn(|z| i[z * COEFF_BITS..(z + 1) * COEFF_BITS].to_vec());
            let base = 64 * COEFF_BITS;
            let qs: [Vec<BitExpr>; 64] = std::array::from_fn(|z| {
                i[base + z * QUANT_BITS..base + (z + 1) * QUANT_BITS].to_vec()
            });
            dequant_block_private(e, &cs, &qs)
                .into_iter()
                .flatten()
                .collect()
        })
        .stats(),
    );

    // 3. IDCT (1-D passes and 8x8 blocks across 14b, 16b, 20b + naive comparison)
    for &(label, in_bits) in &[
        ("14b nominal", IDCT_NOMINAL_BITS),
        ("16b i16", IDCT_I16_BITS),
        ("20b adversarial", IDCT_ADVERSARIAL_BITS),
    ] {
        let w = IdctWidths::for_input_bits(in_bits);
        let p1 = CompiledCircuit::compile(8 * in_bits, |e, i| {
            let x: [Vec<BitExpr>; 8] =
                std::array::from_fn(|k| i[k * in_bits..(k + 1) * in_bits].to_vec());
            idct_1d_pass(e, &x, w.max_in, false)
                .into_iter()
                .flatten()
                .collect()
        })
        .stats();
        let p2 = CompiledCircuit::compile(8 * w.ws_bits, |e, i| {
            let x: [Vec<BitExpr>; 8] =
                std::array::from_fn(|k| i[k * w.ws_bits..(k + 1) * w.ws_bits].to_vec());
            idct_1d_pass(e, &x, w.max_ws, true)
                .into_iter()
                .flatten()
                .collect()
        })
        .stats();
        let blk = CompiledCircuit::compile(64 * in_bits, |e, i| {
            let b: [Vec<BitExpr>; 64] =
                std::array::from_fn(|k| i[k * in_bits..(k + 1) * in_bits].to_vec());
            idct_block(e, &b, in_bits).into_iter().flatten().collect()
        })
        .stats();
        row(&format!("IDCT 1D Pass1 ({label})"), p1);
        row(&format!("IDCT 1D Pass2 ({label})"), p2);
        row(&format!("IDCT 8x8 block ({label})"), blk);
    }
    // Naive IDCT 1D Pass 1 & Pass 2 for 14b, 16b, 20b baseline comparison
    for &(label, in_bits) in &[
        ("14b", IDCT_NOMINAL_BITS),
        ("16b", IDCT_I16_BITS),
        ("20b", IDCT_ADVERSARIAL_BITS),
    ] {
        let w = IdctWidths::for_input_bits(in_bits);
        let p1_n = CompiledCircuit::compile(8 * in_bits, |e, i| {
            let x: [Vec<BitExpr>; 8] =
                std::array::from_fn(|k| i[k * in_bits..(k + 1) * in_bits].to_vec());
            idct_1d_pass_naive(e, &x, w.max_in, false)
                .into_iter()
                .flatten()
                .collect()
        })
        .stats();
        let p2_n = CompiledCircuit::compile(8 * w.ws_bits, |e, i| {
            let x: [Vec<BitExpr>; 8] =
                std::array::from_fn(|k| i[k * w.ws_bits..(k + 1) * w.ws_bits].to_vec());
            idct_1d_pass_naive(e, &x, w.max_ws, true)
                .into_iter()
                .flatten()
                .collect()
        })
        .stats();
        row(&format!("NAIVE IDCT 1D Pass1 ({label})"), p1_n);
        row(&format!("NAIVE IDCT 1D Pass2 ({label})"), p2_n);
    }

    // 4. Upsampling (h2v1 & h2v2, optimized vs naive)
    let build_h2v1 = |naive: bool| {
        CompiledCircuit::compile(80 * 8, |e, i| {
            let mut off = 0;
            let mut take = || -> [BitExpr; 8] {
                let b: [BitExpr; 8] = i[off..off + 8].try_into().unwrap();
                off += 8;
                b
            };
            let blk = std::array::from_fn(|_| take());
            let halo = H2v1Halo {
                left_col: std::array::from_fn(|_| take()),
                right_col: std::array::from_fn(|_| take()),
            };
            let res = if naive {
                upsample_h2v1_mcu_naive(e, &blk, &halo)
            } else {
                upsample_h2v1_mcu(e, &blk, &halo)
            };
            res.into_iter().flatten().collect()
        })
        .stats()
    };
    let build_h2v2 = |naive: bool| {
        CompiledCircuit::compile(100 * 8, |e, i| {
            let mut off = 0;
            let mut take = || -> [BitExpr; 8] {
                let b: [BitExpr; 8] = i[off..off + 8].try_into().unwrap();
                off += 8;
                b
            };
            let blk = std::array::from_fn(|_| take());
            let halo = H2v2Halo {
                top_row: std::array::from_fn(|_| take()),
                bottom_row: std::array::from_fn(|_| take()),
                left_col: std::array::from_fn(|_| take()),
                right_col: std::array::from_fn(|_| take()),
                top_left: take(),
                top_right: take(),
                bottom_left: take(),
                bottom_right: take(),
            };
            let res = if naive {
                upsample_h2v2_mcu_naive(e, &blk, &halo)
            } else {
                upsample_h2v2_mcu(e, &blk, &halo)
            };
            res.into_iter().flatten().collect()
        })
        .stats()
    };
    row("upsample h2v1 (1 chroma ch / MCU)", build_h2v1(false));
    row("NAIVE upsample h2v1 (1 ch / MCU)", build_h2v1(true));
    row("upsample h2v2 (1 chroma ch / MCU)", build_h2v2(false));
    row("NAIVE upsample h2v2 (1 ch / MCU)", build_h2v2(true));

    // 5. Colour (optimized vs naive)
    row(
        "YCbCr -> RGB (per pixel)",
        CompiledCircuit::compile(24, |e, i| {
            let y: [BitExpr; 8] = i[0..8].try_into().unwrap();
            let cb: [BitExpr; 8] = i[8..16].try_into().unwrap();
            let cr: [BitExpr; 8] = i[16..24].try_into().unwrap();
            ycbcr_to_rgb(e, &y, &cb, &cr).into_iter().flatten().collect()
        })
        .stats(),
    );
    row(
        "NAIVE YCbCr -> RGB (per pixel)",
        CompiledCircuit::compile(24, |e, i| {
            let y: [BitExpr; 8] = i[0..8].try_into().unwrap();
            let cb: [BitExpr; 8] = i[8..16].try_into().unwrap();
            let cr: [BitExpr; 8] = i[16..24].try_into().unwrap();
            ycbcr_to_rgb_naive(e, &y, &cb, &cr)
                .into_iter()
                .flatten()
                .collect()
        })
        .stats(),
    );

    // 6. Full MCU pixel stages
    for &(label, in_bits) in &[
        ("14b nominal", IDCT_NOMINAL_BITS),
        ("16b i16", IDCT_I16_BITS),
        ("20b adversarial", IDCT_ADVERSARIAL_BITS),
    ] {
        row(
            &format!("MCU 4:2:0 pixel stage ({label})"),
            CompiledCircuit::compile(mcu_420_input_bits(in_bits), |e, i| {
                let p = unpack_mcu_420_inputs(i, in_bits);
                mcu_420_pixel_stage(e, &p, in_bits)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .collect()
            })
            .stats(),
        );
        row(
            &format!("MCU 4:2:2 pixel stage ({label})"),
            CompiledCircuit::compile(mcu_422_input_bits(in_bits), |e, i| {
                let p = unpack_mcu_422_inputs(i, in_bits);
                mcu_422_pixel_stage(e, &p, in_bits)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .collect()
            })
            .stats(),
        );
    }
}
