//! Assembled MCU encode-stage circuits from RGB pixels to quantized zig-zag coefficients
//! in `circuits-entropy`'s sign-magnitude format (`705` bits per block: DC `1+11` bits,
//! 63 AC slots `1+10` bits, canonical zero, zig-zag order):
//! - 4:2:0 (`mcu_420_encode_const` / `mcu_420_encode_private`): `16x16` RGB -> 6 blocks `[Y00, Y01, Y10, Y11, Cb, Cr]`.
//! - 4:2:2 (`mcu_422_encode_const` / `mcu_422_encode_private`): `16x8` RGB -> 4 blocks `[Y0, Y1, Cb, Cr]`.

use crate::downsample::{downsample_h2v1_mcu, downsample_h2v2_mcu};
use crate::encode_colour::rgb_to_ycbcr;
use crate::fdct::fdct_block;
use crate::quant::{
    COEF_BITS_PER_BLOCK, QUANT_BITS, quantize_block_const_err, quantize_block_private_err,
};
use crate::{BitExpr, CircuitEnv};

/// Inputs to one 4:2:0 MCU encode stage (`16x16` RGB pixels + nondeterministic quantized coefficients).
pub struct Mcu420EncodeInputs {
    /// `16x16` row-major RGB pixels (`[R, G, B]`, each 8-bit unsigned), length `256`.
    pub rgb: Vec<[[BitExpr; 8]; 3]>,
    /// Six witness-supplied zig-zag sign-magnitude blocks `[Y00, Y01, Y10, Y11, Cb, Cr]`,
    /// each `705` bits in `circuits-entropy/src/token.rs` layout.
    pub witness_blocks: [Vec<BitExpr>; 6],
}

/// Inputs to one 4:2:2 MCU encode stage (`16x8` RGB pixels + nondeterministic quantized coefficients).
pub struct Mcu422EncodeInputs {
    /// `16x8` row-major RGB pixels (`[R, G, B]`, each 8-bit unsigned), length `128`.
    pub rgb: Vec<[[BitExpr; 8]; 3]>,
    /// Four witness-supplied zig-zag sign-magnitude blocks `[Y0, Y1, Cb, Cr]`,
    /// each `705` bits in `circuits-entropy/src/token.rs` layout.
    pub witness_blocks: [Vec<BitExpr>; 4],
}

/// Private 8-bit zig-zag quantization tables for luma and chroma (`2 x 64 x 8 = 1,024` bits).
pub struct PrivateDqtTables {
    pub y_dqt: [[BitExpr; QUANT_BITS]; 64],
    pub c_dqt: [[BitExpr; QUANT_BITS]; 64],
}

fn break_byte_cascade(env: &mut CircuitEnv<'_>, bytes: &mut [[BitExpr; 8]]) {
    for b in bytes.iter_mut() {
        env.materialize_if_heavy(b, 4);
    }
}

fn break_dct_cascade(env: &mut CircuitEnv<'_>, block: &mut [[BitExpr; 14]; 64]) {
    // Only materialize extreme-support FDCT bits; quantization consumes each bit once in a
    // shallow bit-heap, and avoiding unnecessary materializations keeps even the private-DQT
    // 4:2:0 MCU inside k_log = 18 (<= 262,144 witness bits).
    for c in block.iter_mut() {
        env.materialize_if_heavy(c, 128);
    }
}

/// Check that every entry of a private 64-entry 8-bit quantization table is non-zero (`Q >= 1`).
fn check_dqt_nonzero_err(env: &mut CircuitEnv<'_>, dqt: &[[BitExpr; QUANT_BITS]; 64]) -> BitExpr {
    let mut errs = Vec::with_capacity(64);
    for entry in dqt {
        let nz = env.or_many(entry);
        errs.push(env.not(nz));
    }
    env.or_many(&errs)
}

fn rgb_to_ycbcr_cached(
    env: &mut CircuitEnv<'_>,
    r: &[BitExpr; 8],
    g: &[BitExpr; 8],
    b: &[BitExpr; 8],
) -> [[BitExpr; 8]; 3] {
    static TMPL: std::sync::OnceLock<crate::PureTemplate> = std::sync::OnceLock::new();
    let tmpl = TMPL.get_or_init(|| {
        CircuitEnv::record_pure_template(&[1u32; 24], |e, ins| {
            let rr: [BitExpr; 8] = ins[0..8].try_into().unwrap();
            let gg: [BitExpr; 8] = ins[8..16].try_into().unwrap();
            let bb: [BitExpr; 8] = ins[16..24].try_into().unwrap();
            let [y, cb, cr] = rgb_to_ycbcr(e, &rr, &gg, &bb);
            let mut out = Vec::with_capacity(24);
            out.extend_from_slice(&y);
            out.extend_from_slice(&cb);
            out.extend_from_slice(&cr);
            out
        })
    });
    let mut flat = [r[0]; 24];
    flat[0..8].copy_from_slice(r);
    flat[8..16].copy_from_slice(g);
    flat[16..24].copy_from_slice(b);
    let outs = env.stamp_or_run(tmpl, &flat, |e, ins| {
        let rr: [BitExpr; 8] = ins[0..8].try_into().unwrap();
        let gg: [BitExpr; 8] = ins[8..16].try_into().unwrap();
        let bb: [BitExpr; 8] = ins[16..24].try_into().unwrap();
        let [y, cb, cr] = rgb_to_ycbcr(e, &rr, &gg, &bb);
        let mut out = Vec::with_capacity(24);
        out.extend_from_slice(&y);
        out.extend_from_slice(&cb);
        out.extend_from_slice(&cr);
        out
    });
    [
        outs[0..8].try_into().unwrap(),
        outs[8..16].try_into().unwrap(),
        outs[16..24].try_into().unwrap(),
    ]
}

fn fdct_block_cached(
    env: &mut CircuitEnv<'_>,
    blk: &[[BitExpr; 8]; 64],
    tmpl_cell: &std::sync::OnceLock<crate::PureTemplate>,
) -> [Vec<BitExpr>; 64] {
    let mut flat = Vec::with_capacity(512);
    for px in blk {
        flat.extend_from_slice(px);
    }
    let tmpl = tmpl_cell.get_or_init(|| {
        let profile: Vec<u32> = flat.iter().map(|b| b.support_est()).collect();
        CircuitEnv::record_pure_template(&profile, |e, ins| {
            let b64: [[BitExpr; 8]; 64] =
                std::array::from_fn(|i| ins[8 * i..8 * i + 8].try_into().unwrap());
            let mut d = fdct_block(e, &b64);
            break_dct_cascade(e, &mut d);
            let mut out = Vec::with_capacity(64 * 14);
            for coeff in &d {
                out.extend_from_slice(coeff);
            }
            out
        })
    });
    let outs = env.stamp_or_run(tmpl, &flat, |e, ins| {
        let b64: [[BitExpr; 8]; 64] =
            std::array::from_fn(|i| ins[8 * i..8 * i + 8].try_into().unwrap());
        let mut d = fdct_block(e, &b64);
        break_dct_cascade(e, &mut d);
        let mut out = Vec::with_capacity(64 * 14);
        for coeff in &d {
            out.extend_from_slice(coeff);
        }
        out
    });
    std::array::from_fn(|i| outs[14 * i..14 * (i + 1)].to_vec())
}

/// Compute the 6 natural-order 14-bit FDCT blocks `[Y00, Y01, Y10, Y11, Cb, Cr]` of a 4:2:0 MCU.
pub(crate) fn mcu_420_fdct_blocks(
    env: &mut CircuitEnv<'_>,
    rgb: &[[[BitExpr; 8]; 3]],
) -> Vec<[Vec<BitExpr>; 64]> {
    assert_eq!(rgb.len(), 256);
    let mut y_tile = vec![[env.zero(); 8]; 256];
    let mut cb_tile = Box::new([[env.zero(); 8]; 256]);
    let mut cr_tile = Box::new([[env.zero(); 8]; 256]);

    for i in 0..256 {
        let [y, cb, cr] = rgb_to_ycbcr_cached(env, &rgb[i][0], &rgb[i][1], &rgb[i][2]);
        y_tile[i] = y;
        cb_tile[i] = cb;
        cr_tile[i] = cr;
    }
    break_byte_cascade(env, &mut y_tile);
    break_byte_cascade(env, cb_tile.as_mut());
    break_byte_cascade(env, cr_tile.as_mut());

    static CHROMA_DS_FDCT_TMPL: std::sync::OnceLock<crate::PureTemplate> =
        std::sync::OnceLock::new();
    let run_chroma = |env: &mut CircuitEnv<'_>, plane: &[[BitExpr; 8]; 256]| -> [Vec<BitExpr>; 64] {
        let mut flat = Vec::with_capacity(2048);
        for px in plane {
            flat.extend_from_slice(px);
        }
        let tmpl = CHROMA_DS_FDCT_TMPL.get_or_init(|| {
            let profile: Vec<u32> = flat.iter().map(|b| b.support_est()).collect();
            CircuitEnv::record_pure_template(&profile, |e, ins| {
                let p256: [[BitExpr; 8]; 256] =
                    std::array::from_fn(|i| ins[8 * i..8 * i + 8].try_into().unwrap());
                let ds = downsample_h2v2_mcu(e, &p256);
                let mut d = fdct_block(e, &ds);
                break_dct_cascade(e, &mut d);
                let mut out = Vec::with_capacity(64 * 14);
                for coeff in &d {
                    out.extend_from_slice(coeff);
                }
                out
            })
        });
        let outs = env.stamp_or_run(tmpl, &flat, |e, ins| {
            let p256: [[BitExpr; 8]; 256] =
                std::array::from_fn(|i| ins[8 * i..8 * i + 8].try_into().unwrap());
            let ds = downsample_h2v2_mcu(e, &p256);
            let mut d = fdct_block(e, &ds);
            break_dct_cascade(e, &mut d);
            let mut out = Vec::with_capacity(64 * 14);
            for coeff in &d {
                out.extend_from_slice(coeff);
            }
            out
        });
        std::array::from_fn(|i| outs[14 * i..14 * (i + 1)].to_vec())
    };

    // Preserve exact evaluation order: downsample Cb/Cr first, then 4 luma FDCTs, then Cb/Cr FDCTs.
    // Note `run_chroma` fuses `downsample + fdct`, which would reorder witness columns relative to
    // the 4 luma FDCTs if run before them! So keep `downsample_h2v2_mcu` here (tiny, ~1,200 ANDs)
    // and stamp the 6 expensive 2D `fdct_block`s in exact authored order!
    let _ = run_chroma;
    let cb_ds = downsample_h2v2_mcu(env, &cb_tile);
    let cr_ds = downsample_h2v2_mcu(env, &cr_tile);

    static LUMA_FDCT_TMPL: std::sync::OnceLock<crate::PureTemplate> = std::sync::OnceLock::new();
    static CHROMA_FDCT_TMPL: std::sync::OnceLock<crate::PureTemplate> = std::sync::OnceLock::new();

    let mut fdcts: Vec<[Vec<BitExpr>; 64]> = Vec::with_capacity(6);

    for bv in 0..2 {
        for bh in 0..2 {
            let mut blk = [[env.zero(); 8]; 64];
            for r in 0..8 {
                let src = (bv * 8 + r) * 16 + bh * 8;
                for c in 0..8 {
                    blk[r * 8 + c] = y_tile[src + c];
                }
            }
            fdcts.push(fdct_block_cached(env, &blk, &LUMA_FDCT_TMPL));
        }
    }

    fdcts.push(fdct_block_cached(env, &cb_ds, &CHROMA_FDCT_TMPL));
    fdcts.push(fdct_block_cached(env, &cr_ds, &CHROMA_FDCT_TMPL));

    fdcts
}

/// Compute the 4 natural-order 14-bit FDCT blocks `[Y0, Y1, Cb, Cr]` of a 4:2:2 MCU.
fn mcu_422_fdct_blocks(
    env: &mut CircuitEnv<'_>,
    rgb: &[[[BitExpr; 8]; 3]],
) -> Vec<[Vec<BitExpr>; 64]> {
    assert_eq!(rgb.len(), 128);
    let mut y_tile = vec![[env.zero(); 8]; 128];
    let mut cb_tile = Box::new([[env.zero(); 8]; 128]);
    let mut cr_tile = Box::new([[env.zero(); 8]; 128]);

    for i in 0..128 {
        let [y, cb, cr] = rgb_to_ycbcr(env, &rgb[i][0], &rgb[i][1], &rgb[i][2]);
        y_tile[i] = y;
        cb_tile[i] = cb;
        cr_tile[i] = cr;
    }
    break_byte_cascade(env, &mut y_tile);
    break_byte_cascade(env, cb_tile.as_mut());
    break_byte_cascade(env, cr_tile.as_mut());

    let cb_ds = downsample_h2v1_mcu(env, &cb_tile);
    let cr_ds = downsample_h2v1_mcu(env, &cr_tile);

    let mut fdcts: Vec<[Vec<BitExpr>; 64]> = Vec::with_capacity(4);

    for bh in 0..2 {
        let mut blk = [[env.zero(); 8]; 64];
        for r in 0..8 {
            let src = r * 16 + bh * 8;
            for c in 0..8 {
                blk[r * 8 + c] = y_tile[src + c];
            }
        }
        let mut d = fdct_block(env, &blk);
        break_dct_cascade(env, &mut d);
        fdcts.push(d.map(|w| w.to_vec()));
    }

    let mut d_cb = fdct_block(env, &cb_ds);
    break_dct_cascade(env, &mut d_cb);
    fdcts.push(d_cb.map(|w| w.to_vec()));

    let mut d_cr = fdct_block(env, &cr_ds);
    break_dct_cascade(env, &mut d_cr);
    fdcts.push(d_cr.map(|w| w.to_vec()));

    fdcts
}

/// Assembled 4:2:0 MCU encode stage with compile-time constant DQT tables (`y_dqt_zigzag`, `c_dqt_zigzag`).
///
/// Asserts that every witness coefficient matches exact libjpeg `RGB -> YCbCr -> h2v2 -> FDCT -> quantize`
/// and fits `circuits-entropy`'s canonical sign-magnitude representation; returns the verified
/// `6 * 705` output bits in block scan order `[Y00, Y01, Y10, Y11, Cb, Cr]`.
pub fn mcu_420_encode_const(
    env: &mut CircuitEnv<'_>,
    inp: &Mcu420EncodeInputs,
    y_dqt_zigzag: &[u8; 64],
    c_dqt_zigzag: &[u8; 64],
) -> [Vec<BitExpr>; 6] {
    let fdcts = mcu_420_fdct_blocks(env, &inp.rgb);
    let mut errs = Vec::with_capacity(6);
    for b in 0..4 {
        errs.push(quantize_block_const_err(
            env,
            &fdcts[b],
            &inp.witness_blocks[b],
            y_dqt_zigzag,
        ));
    }
    errs.push(quantize_block_const_err(
        env,
        &fdcts[4],
        &inp.witness_blocks[4],
        c_dqt_zigzag,
    ));
    errs.push(quantize_block_const_err(
        env,
        &fdcts[5],
        &inp.witness_blocks[5],
        c_dqt_zigzag,
    ));
    let any_err = env.or_many(&errs);
    env.assert_zero(any_err);
    inp.witness_blocks.clone()
}

/// Assembled 4:2:0 MCU encode stage with private 8-bit DQT tables.
pub fn mcu_420_encode_private(
    env: &mut CircuitEnv<'_>,
    inp: &Mcu420EncodeInputs,
    dqt: &PrivateDqtTables,
) -> [Vec<BitExpr>; 6] {
    let fdcts = mcu_420_fdct_blocks(env, &inp.rgb);
    let mut errs = Vec::with_capacity(8);
    // Check Q >= 1 once per table entry (shared across all 4 luma and 2 chroma blocks).
    errs.push(check_dqt_nonzero_err(env, &dqt.y_dqt));
    errs.push(check_dqt_nonzero_err(env, &dqt.c_dqt));
    for b in 0..4 {
        errs.push(quantize_block_private_err(
            env,
            &fdcts[b],
            &inp.witness_blocks[b],
            &dqt.y_dqt,
            false,
        ));
    }
    errs.push(quantize_block_private_err(
        env,
        &fdcts[4],
        &inp.witness_blocks[4],
        &dqt.c_dqt,
        false,
    ));
    errs.push(quantize_block_private_err(
        env,
        &fdcts[5],
        &inp.witness_blocks[5],
        &dqt.c_dqt,
        false,
    ));
    let any_err = env.or_many(&errs);
    env.assert_zero(any_err);
    inp.witness_blocks.clone()
}

/// Assembled 4:2:2 MCU encode stage with compile-time constant DQT tables.
pub fn mcu_422_encode_const(
    env: &mut CircuitEnv<'_>,
    inp: &Mcu422EncodeInputs,
    y_dqt_zigzag: &[u8; 64],
    c_dqt_zigzag: &[u8; 64],
) -> [Vec<BitExpr>; 4] {
    let fdcts = mcu_422_fdct_blocks(env, &inp.rgb);
    let mut errs = Vec::with_capacity(4);
    for b in 0..2 {
        errs.push(quantize_block_const_err(
            env,
            &fdcts[b],
            &inp.witness_blocks[b],
            y_dqt_zigzag,
        ));
    }
    errs.push(quantize_block_const_err(
        env,
        &fdcts[2],
        &inp.witness_blocks[2],
        c_dqt_zigzag,
    ));
    errs.push(quantize_block_const_err(
        env,
        &fdcts[3],
        &inp.witness_blocks[3],
        c_dqt_zigzag,
    ));
    let any_err = env.or_many(&errs);
    env.assert_zero(any_err);
    inp.witness_blocks.clone()
}

/// Assembled 4:2:2 MCU encode stage with private 8-bit DQT tables.
pub fn mcu_422_encode_private(
    env: &mut CircuitEnv<'_>,
    inp: &Mcu422EncodeInputs,
    dqt: &PrivateDqtTables,
) -> [Vec<BitExpr>; 4] {
    let fdcts = mcu_422_fdct_blocks(env, &inp.rgb);
    let mut errs = Vec::with_capacity(6);
    errs.push(check_dqt_nonzero_err(env, &dqt.y_dqt));
    errs.push(check_dqt_nonzero_err(env, &dqt.c_dqt));
    for b in 0..2 {
        errs.push(quantize_block_private_err(
            env,
            &fdcts[b],
            &inp.witness_blocks[b],
            &dqt.y_dqt,
            false,
        ));
    }
    errs.push(quantize_block_private_err(
        env,
        &fdcts[2],
        &inp.witness_blocks[2],
        &dqt.c_dqt,
        false,
    ));
    errs.push(quantize_block_private_err(
        env,
        &fdcts[3],
        &inp.witness_blocks[3],
        &dqt.c_dqt,
        false,
    ));
    let any_err = env.or_many(&errs);
    env.assert_zero(any_err);
    inp.witness_blocks.clone()
}

/// Total input bit count for `mcu_420_encode_const` (`256 * 24 + 6 * 705 = 10,374`).
pub const fn mcu_420_encode_const_input_bits() -> usize {
    256 * 24 + 6 * COEF_BITS_PER_BLOCK
}

/// Total input bit count for `mcu_420_encode_private` (`256 * 24 + 6 * 705 + 2 * 64 * 8 = 11,398`).
pub const fn mcu_420_encode_private_input_bits() -> usize {
    mcu_420_encode_const_input_bits() + 2 * 64 * QUANT_BITS
}

/// Total input bit count for `mcu_422_encode_const` (`128 * 24 + 4 * 705 = 5,892`).
pub const fn mcu_422_encode_const_input_bits() -> usize {
    128 * 24 + 4 * COEF_BITS_PER_BLOCK
}

/// Total input bit count for `mcu_422_encode_private` (`128 * 24 + 4 * 705 + 2 * 64 * 8 = 6,916`).
pub const fn mcu_422_encode_private_input_bits() -> usize {
    mcu_422_encode_const_input_bits() + 2 * 64 * QUANT_BITS
}

/// Unpack a flat input wire slice into [`Mcu420EncodeInputs`] (and optional [`PrivateDqtTables`]).
pub fn unpack_mcu_420_encode_inputs(
    wires: &[BitExpr],
    has_private_dqt: bool,
) -> (Mcu420EncodeInputs, Option<PrivateDqtTables>) {
    let expected = if has_private_dqt {
        mcu_420_encode_private_input_bits()
    } else {
        mcu_420_encode_const_input_bits()
    };
    assert_eq!(wires.len(), expected);
    let mut off = 0usize;
    let take_byte = |off: &mut usize| -> [BitExpr; 8] {
        let b: [BitExpr; 8] = wires[*off..*off + 8].try_into().unwrap();
        *off += 8;
        b
    };
    let rgb: Vec<[[BitExpr; 8]; 3]> = (0..256)
        .map(|_| std::array::from_fn(|_| take_byte(&mut off)))
        .collect();
    let witness_blocks: [Vec<BitExpr>; 6] = std::array::from_fn(|_| {
        let b = wires[off..off + COEF_BITS_PER_BLOCK].to_vec();
        off += COEF_BITS_PER_BLOCK;
        b
    });
    let dqt = if has_private_dqt {
        let y_dqt = std::array::from_fn(|_| take_byte(&mut off));
        let c_dqt = std::array::from_fn(|_| take_byte(&mut off));
        Some(PrivateDqtTables { y_dqt, c_dqt })
    } else {
        None
    };
    assert_eq!(off, wires.len());
    (Mcu420EncodeInputs { rgb, witness_blocks }, dqt)
}

/// Unpack a flat input wire slice into [`Mcu422EncodeInputs`] (and optional [`PrivateDqtTables`]).
pub fn unpack_mcu_422_encode_inputs(
    wires: &[BitExpr],
    has_private_dqt: bool,
) -> (Mcu422EncodeInputs, Option<PrivateDqtTables>) {
    let expected = if has_private_dqt {
        mcu_422_encode_private_input_bits()
    } else {
        mcu_422_encode_const_input_bits()
    };
    assert_eq!(wires.len(), expected);
    let mut off = 0usize;
    let take_byte = |off: &mut usize| -> [BitExpr; 8] {
        let b: [BitExpr; 8] = wires[*off..*off + 8].try_into().unwrap();
        *off += 8;
        b
    };
    let rgb: Vec<[[BitExpr; 8]; 3]> = (0..128)
        .map(|_| std::array::from_fn(|_| take_byte(&mut off)))
        .collect();
    let witness_blocks: [Vec<BitExpr>; 4] = std::array::from_fn(|_| {
        let b = wires[off..off + COEF_BITS_PER_BLOCK].to_vec();
        off += COEF_BITS_PER_BLOCK;
        b
    });
    let dqt = if has_private_dqt {
        let y_dqt = std::array::from_fn(|_| take_byte(&mut off));
        let c_dqt = std::array::from_fn(|_| take_byte(&mut off));
        Some(PrivateDqtTables { y_dqt, c_dqt })
    } else {
        None
    };
    assert_eq!(off, wires.len());
    (Mcu422EncodeInputs { rgb, witness_blocks }, dqt)
}

/// Pack one zig-zag block `[i16; 64]` into `705` canonical sign-magnitude bits matching `circuits-entropy`.
pub fn push_block_sign_mag_bits(dst: &mut Vec<bool>, coeffs_zigzag: &[i16; 64]) {
    for z in 0..64 {
        let v = coeffs_zigzag[z];
        let sign = v < 0;
        let mag = v.unsigned_abs() as u64;
        let mag_w = crate::quant::slot_mag_bits(z);
        assert!(mag < (1u64 << mag_w), "coefficient {v} overflows slot {z} ({mag_w} mag bits)");
        dst.push(sign);
        crate::push_unsigned_bits(dst, mag, mag_w);
    }
}

/// Pack up to 64 zig-zag blocks into `705` bit-sliced `u64` lanes matching `circuits-entropy`.
pub fn push_block_sign_mag_lanes(dst: &mut Vec<u64>, blocks: &[[i16; 64]]) {
    assert!(blocks.len() <= 64);
    for z in 0..64 {
        let mag_w = crate::quant::slot_mag_bits(z);
        let mut sign_lane = 0u64;
        let mut mags = Vec::with_capacity(blocks.len());
        for (idx, blk) in blocks.iter().enumerate() {
            let v = blk[z];
            if v < 0 {
                sign_lane |= 1u64 << idx;
            }
            mags.push(v.unsigned_abs() as u64);
        }
        dst.push(sign_lane);
        crate::push_unsigned_lanes(dst, &mags, mag_w);
    }
}

/// Unpack one lane of `705` sign-magnitude bit lanes back into `[i16; 64]`.
pub fn read_block_sign_mag_lane(lanes: &[u64], lane_idx: usize) -> [i16; 64] {
    assert_eq!(lanes.len(), COEF_BITS_PER_BLOCK);
    let mut out = [0i16; 64];
    for z in 0..64 {
        let off = crate::quant::coef_bit(z);
        let mag_w = crate::quant::slot_mag_bits(z);
        let sign = ((lanes[off] >> lane_idx) & 1) != 0;
        let mag = crate::read_unsigned_lane(&lanes[off + 1..off + 1 + mag_w], lane_idx) as i16;
        out[z] = if sign { -mag } else { mag };
    }
    out
}
