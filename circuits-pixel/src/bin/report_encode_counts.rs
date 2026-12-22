//! Prints exact compiled AND-constraint counts, witness bit counts, and baseline
//! comparisons for every encode-direction gadget and stage in `circuits-pixel`.

use circuits_pixel::downsample::{
    downsample_h2v1_mcu, downsample_h2v1_mcu_naive, downsample_h2v2_mcu, downsample_h2v2_mcu_naive,
};
use circuits_pixel::encode_colour::{rgb_to_ycbcr, rgb_to_ycbcr_naive};
use circuits_pixel::fdct::{FDCT_OUT_BITS, FdctPassMode, fdct_1d_pass, fdct_1d_pass_naive, fdct_block};
use circuits_pixel::mcu_encode::{
    mcu_420_encode_const, mcu_420_encode_const_input_bits, mcu_420_encode_private,
    mcu_420_encode_private_input_bits, mcu_422_encode_const, mcu_422_encode_const_input_bits,
    mcu_422_encode_private, mcu_422_encode_private_input_bits, unpack_mcu_420_encode_inputs,
    unpack_mcu_422_encode_inputs,
};
use circuits_pixel::quant::{
    AC_MAG_BITS, COEF_BITS_PER_BLOCK, DC_MAG_BITS, QUANT_BITS, quantize_block_const_err,
    quantize_block_private_err, quantize_check_const, quantize_check_const_naive_err,
    quantize_check_private, quantize_check_private_naive_err,
};
use circuits_pixel::{BitExpr, CompiledCircuit};

fn row(name: &str, c: &CompiledCircuit) {
    let s = c.stats();
    println!(
        "| {name:<44} | {:>9} | {:>10} | {:>9} | {:>9} | {:>8} | {:>5} | {:>11} |",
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
        "| {:<44} | {:>9} | {:>10} | {:>9} | {:>9} | {:>8} | {:>5} | {:>11} |",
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

    // 1. RGB -> YCbCr (optimized vs naive)
    row(
        "RGB -> YCbCr (per pixel)",
        &CompiledCircuit::compile(24, |e, i| {
            let r: [BitExpr; 8] = i[0..8].try_into().unwrap();
            let g: [BitExpr; 8] = i[8..16].try_into().unwrap();
            let b: [BitExpr; 8] = i[16..24].try_into().unwrap();
            rgb_to_ycbcr(e, &r, &g, &b).into_iter().flatten().collect()
        }),
    );
    row(
        "NAIVE RGB -> YCbCr (per pixel)",
        &CompiledCircuit::compile(24, |e, i| {
            let r: [BitExpr; 8] = i[0..8].try_into().unwrap();
            let g: [BitExpr; 8] = i[8..16].try_into().unwrap();
            let b: [BitExpr; 8] = i[16..24].try_into().unwrap();
            rgb_to_ycbcr_naive(e, &r, &g, &b)
                .into_iter()
                .flatten()
                .collect()
        }),
    );

    // 2. Chroma downsampling (h2v1 & h2v2, optimized vs naive)
    row(
        "downsample h2v1 (1 ch / MCU, 16x8->8x8)",
        &CompiledCircuit::compile(128 * 8, |e, i| {
            let tile: [[BitExpr; 8]; 128] =
                std::array::from_fn(|k| i[k * 8..(k + 1) * 8].try_into().unwrap());
            downsample_h2v1_mcu(e, &tile).into_iter().flatten().collect()
        }),
    );
    row(
        "NAIVE downsample h2v1 (1 ch / MCU)",
        &CompiledCircuit::compile(128 * 8, |e, i| {
            let tile: [[BitExpr; 8]; 128] =
                std::array::from_fn(|k| i[k * 8..(k + 1) * 8].try_into().unwrap());
            downsample_h2v1_mcu_naive(e, &tile)
                .into_iter()
                .flatten()
                .collect()
        }),
    );
    row(
        "downsample h2v2 (1 ch / MCU, 16x16->8x8)",
        &CompiledCircuit::compile(256 * 8, |e, i| {
            let tile: [[BitExpr; 8]; 256] =
                std::array::from_fn(|k| i[k * 8..(k + 1) * 8].try_into().unwrap());
            downsample_h2v2_mcu(e, &tile).into_iter().flatten().collect()
        }),
    );
    row(
        "NAIVE downsample h2v2 (1 ch / MCU)",
        &CompiledCircuit::compile(256 * 8, |e, i| {
            let tile: [[BitExpr; 8]; 256] =
                std::array::from_fn(|k| i[k * 8..(k + 1) * 8].try_into().unwrap());
            downsample_h2v2_mcu_naive(e, &tile)
                .into_iter()
                .flatten()
                .collect()
        }),
    );

    // 3. Forward DCT (1-D passes & 8x8 block, optimized vs naive)
    row(
        "FDCT 1-D Pass 1 (8b rows)",
        &CompiledCircuit::compile(8 * 8, |e, i| {
            let x: [Vec<BitExpr>; 8] = std::array::from_fn(|k| i[k * 8..(k + 1) * 8].to_vec());
            fdct_1d_pass(e, &x, 128, FdctPassMode::Pass1Compact)
                .into_iter()
                .flatten()
                .collect()
        }),
    );
    row(
        "FDCT 1-D Pass 2 (11b cols 0/4)",
        &CompiledCircuit::compile(8 * 11, |e, i| {
            let x: [Vec<BitExpr>; 8] = std::array::from_fn(|k| i[k * 11..(k + 1) * 11].to_vec());
            fdct_1d_pass(e, &x, 1024, FdctPassMode::Pass2Col04)
                .into_iter()
                .flatten()
                .collect()
        }),
    );
    row(
        "FDCT 1-D Pass 2 (13b cols 1,3,5,7)",
        &CompiledCircuit::compile(8 * 13, |e, i| {
            let x: [Vec<BitExpr>; 8] = std::array::from_fn(|k| i[k * 13..(k + 1) * 13].to_vec());
            fdct_1d_pass(e, &x, 3697, FdctPassMode::Pass2Regular)
                .into_iter()
                .flatten()
                .collect()
        }),
    );
    row(
        "FDCT 1-D Pass 2 (13b cols 2,6)",
        &CompiledCircuit::compile(8 * 13, |e, i| {
            let x: [Vec<BitExpr>; 8] = std::array::from_fn(|k| i[k * 13..(k + 1) * 13].to_vec());
            fdct_1d_pass(e, &x, 3769, FdctPassMode::Pass2Regular)
                .into_iter()
                .flatten()
                .collect()
        }),
    );
    row(
        "NAIVE FDCT 1-D Pass 1 (8b rows)",
        &CompiledCircuit::compile(8 * 8, |e, i| {
            let x: [Vec<BitExpr>; 8] = std::array::from_fn(|k| i[k * 8..(k + 1) * 8].to_vec());
            fdct_1d_pass_naive(e, &x, 128, false)
                .into_iter()
                .flatten()
                .collect()
        }),
    );
    row(
        "NAIVE FDCT 1-D Pass 2 (13b cols)",
        &CompiledCircuit::compile(8 * 13, |e, i| {
            let x: [Vec<BitExpr>; 8] = std::array::from_fn(|k| i[k * 13..(k + 1) * 13].to_vec());
            fdct_1d_pass_naive(e, &x, 4096, true)
                .into_iter()
                .flatten()
                .collect()
        }),
    );
    row(
        "FDCT 8x8 block (full, 14b out)",
        &CompiledCircuit::compile(64 * 8, |e, i| {
            let blk: [[BitExpr; 8]; 64] =
                std::array::from_fn(|k| i[k * 8..(k + 1) * 8].try_into().unwrap());
            fdct_block(e, &blk).into_iter().flatten().collect()
        }),
    );

    // 4. Quantization checks (single coeff const/private & full block const/private)
    for &(label, q_val, mag_w) in &[
        ("quant const (DC 1+11, q=1, pow2)", 1u8, DC_MAG_BITS),
        ("quant const (DC 1+11, q=16, pow2)", 16u8, DC_MAG_BITS),
        ("quant const (AC 1+10, q=11)", 11u8, AC_MAG_BITS),
        ("quant const (AC 1+10, q=99)", 99u8, AC_MAG_BITS),
        ("quant const (AC 1+10, q=171, worst CSD)", 171u8, AC_MAG_BITS),
    ] {
        row(
            label,
            &CompiledCircuit::compile(FDCT_OUT_BITS + 1 + mag_w, |e, i| {
                quantize_check_const(e, &i[..FDCT_OUT_BITS], i[FDCT_OUT_BITS], &i[FDCT_OUT_BITS + 1..], q_val);
                Vec::new()
            }),
        );
    }
    row(
        "NAIVE quant const (AC 1+10, q=99)",
        &CompiledCircuit::compile(FDCT_OUT_BITS + 1 + AC_MAG_BITS, |e, i| {
            let err = quantize_check_const_naive_err(
                e,
                &i[..FDCT_OUT_BITS],
                i[FDCT_OUT_BITS],
                &i[FDCT_OUT_BITS + 1..],
                99,
            );
            e.assert_zero(err);
            Vec::new()
        }),
    );
    row(
        "quant private (DC 1+11, 8u Q)",
        &CompiledCircuit::compile(FDCT_OUT_BITS + 1 + DC_MAG_BITS + QUANT_BITS, |e, i| {
            let q_off = FDCT_OUT_BITS + 1 + DC_MAG_BITS;
            quantize_check_private(
                e,
                &i[..FDCT_OUT_BITS],
                i[FDCT_OUT_BITS],
                &i[FDCT_OUT_BITS + 1..q_off],
                &i[q_off..],
            );
            Vec::new()
        }),
    );
    row(
        "quant private (AC 1+10, 8u Q)",
        &CompiledCircuit::compile(FDCT_OUT_BITS + 1 + AC_MAG_BITS + QUANT_BITS, |e, i| {
            let q_off = FDCT_OUT_BITS + 1 + AC_MAG_BITS;
            quantize_check_private(
                e,
                &i[..FDCT_OUT_BITS],
                i[FDCT_OUT_BITS],
                &i[FDCT_OUT_BITS + 1..q_off],
                &i[q_off..],
            );
            Vec::new()
        }),
    );
    row(
        "NAIVE quant private (AC 1+10, 8u Q)",
        &CompiledCircuit::compile(FDCT_OUT_BITS + 1 + AC_MAG_BITS + QUANT_BITS, |e, i| {
            let q_off = FDCT_OUT_BITS + 1 + AC_MAG_BITS;
            let err = quantize_check_private_naive_err(
                e,
                &i[..FDCT_OUT_BITS],
                i[FDCT_OUT_BITS],
                &i[FDCT_OUT_BITS + 1..q_off],
                &i[q_off..],
            );
            e.assert_zero(err);
            Vec::new()
        }),
    );

    // Standard Annex K Q50 tables in zig-zag order.
    let annex_k_y: [u8; 64] = [
        16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16, 19, 24, 40,
        26, 24, 22, 22, 24, 49, 35, 37, 29, 40, 58, 51, 61, 60, 57, 51,
        56, 55, 64, 72, 92, 78, 64, 68, 87, 69, 55, 56, 80, 109, 81, 87,
        95, 98, 103, 104, 103, 62, 77, 113, 121, 112, 100, 120, 92, 101, 103, 99,
    ];
    let annex_k_c: [u8; 64] = [
        17, 18, 18, 24, 21, 24, 47, 26, 26, 47, 99, 66, 56, 66, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    ];
    let all_ones: [u8; 64] = [1u8; 64];

    row(
        "quant block const (Annex K Y Q50, 64x)",
        &CompiledCircuit::compile(64 * FDCT_OUT_BITS + COEF_BITS_PER_BLOCK, |e, i| {
            let dct: [Vec<BitExpr>; 64] =
                std::array::from_fn(|k| i[k * FDCT_OUT_BITS..(k + 1) * FDCT_OUT_BITS].to_vec());
            let err = quantize_block_const_err(e, &dct, &i[64 * FDCT_OUT_BITS..], &annex_k_y);
            e.assert_zero(err);
            Vec::new()
        }),
    );
    row(
        "quant block const (Annex K C Q50, 64x)",
        &CompiledCircuit::compile(64 * FDCT_OUT_BITS + COEF_BITS_PER_BLOCK, |e, i| {
            let dct: [Vec<BitExpr>; 64] =
                std::array::from_fn(|k| i[k * FDCT_OUT_BITS..(k + 1) * FDCT_OUT_BITS].to_vec());
            let err = quantize_block_const_err(e, &dct, &i[64 * FDCT_OUT_BITS..], &annex_k_c);
            e.assert_zero(err);
            Vec::new()
        }),
    );
    row(
        "quant block const (all Q=1, 64x)",
        &CompiledCircuit::compile(64 * FDCT_OUT_BITS + COEF_BITS_PER_BLOCK, |e, i| {
            let dct: [Vec<BitExpr>; 64] =
                std::array::from_fn(|k| i[k * FDCT_OUT_BITS..(k + 1) * FDCT_OUT_BITS].to_vec());
            let err = quantize_block_const_err(e, &dct, &i[64 * FDCT_OUT_BITS..], &all_ones);
            e.assert_zero(err);
            Vec::new()
        }),
    );
    row(
        "quant block private (64x, shared Q!=0)",
        &CompiledCircuit::compile(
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
                let err = quantize_block_private_err(
                    e,
                    &dct,
                    &i[coef_off..dqt_off],
                    &dqt,
                    false,
                );
                e.assert_zero(err);
                Vec::new()
            },
        ),
    );

    // 5. Full MCU encode stages (4:2:0 and 4:2:2, const Annex K Q50 and private DQT)
    row(
        "MCU 4:2:0 encode (const Annex K Q50)",
        &CompiledCircuit::compile(mcu_420_encode_const_input_bits(), |e, i| {
            let (inp, _) = unpack_mcu_420_encode_inputs(i, false);
            mcu_420_encode_const(e, &inp, &annex_k_y, &annex_k_c)
                .into_iter()
                .flatten()
                .collect()
        }),
    );
    row(
        "MCU 4:2:0 encode (private 8-bit DQT)",
        &CompiledCircuit::compile(mcu_420_encode_private_input_bits(), |e, i| {
            let (inp, dqt) = unpack_mcu_420_encode_inputs(i, true);
            mcu_420_encode_private(e, &inp, dqt.as_ref().unwrap())
                .into_iter()
                .flatten()
                .collect()
        }),
    );
    row(
        "MCU 4:2:2 encode (const Annex K Q50)",
        &CompiledCircuit::compile(mcu_422_encode_const_input_bits(), |e, i| {
            let (inp, _) = unpack_mcu_422_encode_inputs(i, false);
            mcu_422_encode_const(e, &inp, &annex_k_y, &annex_k_c)
                .into_iter()
                .flatten()
                .collect()
        }),
    );
    row(
        "MCU 4:2:2 encode (private 8-bit DQT)",
        &CompiledCircuit::compile(mcu_422_encode_private_input_bits(), |e, i| {
            let (inp, dqt) = unpack_mcu_422_encode_inputs(i, true);
            mcu_422_encode_private(e, &inp, dqt.as_ref().unwrap())
                .into_iter()
                .flatten()
                .collect()
        }),
    );
}
