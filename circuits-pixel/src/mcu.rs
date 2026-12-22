//! Assembled MCU pixel-stage circuits from dequantized DCT coefficients to RGB pixels:
//! - 4:2:0 (`mcu_420`): 4 luma blocks + Cb + Cr (+ 36-byte Cb/Cr halos) -> `16x16` RGB pixels.
//! - 4:2:2 (`mcu_422`): 2 luma blocks + Cb + Cr (+ 16-byte Cb/Cr halos) -> `16x8` RGB pixels.

use crate::colour::ycbcr_to_rgb;
use crate::idct::idct_block;
use crate::upsample::{H2v1Halo, H2v2Halo, upsample_h2v1_mcu, upsample_h2v2_mcu};
use crate::{BitExpr, CircuitEnv};

/// Inputs to one 4:2:0 MCU pixel stage (`16x16` pixels).
pub struct Mcu420Inputs {
    /// Four 8x8 luma dequantized blocks in scan order: `[Y00 (TL), Y01 (TR), Y10 (BL), Y11 (BR)]`.
    pub y_blocks: [[Vec<BitExpr>; 64]; 4],
    /// One 8x8 Cb dequantized block.
    pub cb_block: [Vec<BitExpr>; 64],
    /// One 8x8 Cr dequantized block.
    pub cr_block: [Vec<BitExpr>; 64],
    /// 36-byte neighbour chroma halo for Cb `h2v2` fancy upsampling.
    pub cb_halo: H2v2Halo,
    /// 36-byte neighbour chroma halo for Cr `h2v2` fancy upsampling.
    pub cr_halo: H2v2Halo,
}

/// Inputs to one 4:2:2 MCU pixel stage (`16x8` pixels).
pub struct Mcu422Inputs {
    /// Two 8x8 luma dequantized blocks in scan order: `[Y0 (left), Y1 (right)]`.
    pub y_blocks: [[Vec<BitExpr>; 64]; 2],
    /// One 8x8 Cb dequantized block.
    pub cb_block: [Vec<BitExpr>; 64],
    /// One 8x8 Cr dequantized block.
    pub cr_block: [Vec<BitExpr>; 64],
    /// 16-byte neighbour chroma halo for Cb `h2v1` fancy upsampling.
    pub cb_halo: H2v1Halo,
    /// 16-byte neighbour chroma halo for Cr `h2v1` fancy upsampling.
    pub cr_halo: H2v1Halo,
}

/// Materialize an 8-bit pixel slice if any bit exceeds support threshold, bounding
/// Flock R1CS support growth across stage boundaries (0 AND gates).
fn break_byte_cascade(env: &mut CircuitEnv<'_>, bytes: &mut [[BitExpr; 8]]) {
    for b in bytes.iter_mut() {
        env.materialize_if_heavy(b, 4);
    }
}

/// Assembled 4:2:0 MCU pixel stage: dequantized coefficients -> `16x16` row-major RGB (`256` `[R, G, B]` pixels).
pub fn mcu_420_pixel_stage(
    env: &mut CircuitEnv<'_>,
    inp: &Mcu420Inputs,
    in_bits: usize,
) -> [[[BitExpr; 8]; 3]; 256] {
    // 1. 4x Luma IDCT -> assemble 16x16 Y plane.
    let mut y_plane = [[env.zero(); 8]; 256];
    for bv in 0..2 {
        for bh in 0..2 {
            let mut spatial = idct_block(env, &inp.y_blocks[bv * 2 + bh], in_bits);
            break_byte_cascade(env, &mut spatial);
            for r in 0..8 {
                let dst_y = bv * 8 + r;
                let dst_x0 = bh * 8;
                for c in 0..8 {
                    y_plane[dst_y * 16 + dst_x0 + c] = spatial[r * 8 + c];
                }
            }
        }
    }

    // 2. 2x Chroma IDCT -> 8x8 Cb and Cr blocks.
    let mut cb_spatial = idct_block(env, &inp.cb_block, in_bits);
    break_byte_cascade(env, &mut cb_spatial);
    let mut cr_spatial = idct_block(env, &inp.cr_block, in_bits);
    break_byte_cascade(env, &mut cr_spatial);

    // 3. 2x h2v2 fancy upsampling -> 16x16 Cb and Cr planes.
    let mut cb_up = upsample_h2v2_mcu(env, &cb_spatial, &inp.cb_halo);
    break_byte_cascade(env, &mut cb_up);
    let mut cr_up = upsample_h2v2_mcu(env, &cr_spatial, &inp.cr_halo);
    break_byte_cascade(env, &mut cr_up);

    // 4. 256x YCbCr -> RGB colour conversion.
    std::array::from_fn(|i| ycbcr_to_rgb(env, &y_plane[i], &cb_up[i], &cr_up[i]))
}

/// Assembled 4:2:2 MCU pixel stage: dequantized coefficients -> `16x8` row-major RGB (`128` `[R, G, B]` pixels).
pub fn mcu_422_pixel_stage(
    env: &mut CircuitEnv<'_>,
    inp: &Mcu422Inputs,
    in_bits: usize,
) -> [[[BitExpr; 8]; 3]; 128] {
    // 1. 2x Luma IDCT -> assemble 16x8 Y plane.
    let mut y_plane = [[env.zero(); 8]; 128];
    for bh in 0..2 {
        let mut spatial = idct_block(env, &inp.y_blocks[bh], in_bits);
        break_byte_cascade(env, &mut spatial);
        for r in 0..8 {
            let dst_x0 = bh * 8;
            for c in 0..8 {
                y_plane[r * 16 + dst_x0 + c] = spatial[r * 8 + c];
            }
        }
    }

    // 2. 2x Chroma IDCT -> 8x8 Cb and Cr blocks.
    let mut cb_spatial = idct_block(env, &inp.cb_block, in_bits);
    break_byte_cascade(env, &mut cb_spatial);
    let mut cr_spatial = idct_block(env, &inp.cr_block, in_bits);
    break_byte_cascade(env, &mut cr_spatial);

    // 3. 2x h2v1 fancy upsampling -> 16x8 Cb and Cr planes.
    let mut cb_up = upsample_h2v1_mcu(env, &cb_spatial, &inp.cb_halo);
    break_byte_cascade(env, &mut cb_up);
    let mut cr_up = upsample_h2v1_mcu(env, &cr_spatial, &inp.cr_halo);
    break_byte_cascade(env, &mut cr_up);

    // 4. 128x YCbCr -> RGB colour conversion.
    std::array::from_fn(|i| ycbcr_to_rgb(env, &y_plane[i], &cb_up[i], &cr_up[i]))
}

/// Helper: total input bit count for `mcu_420_pixel_stage(in_bits)`.
pub const fn mcu_420_input_bits(in_bits: usize) -> usize {
    6 * 64 * in_bits + 2 * 36 * 8
}

/// Helper: total input bit count for `mcu_422_pixel_stage(in_bits)`.
pub const fn mcu_422_input_bits(in_bits: usize) -> usize {
    4 * 64 * in_bits + 2 * 16 * 8
}

/// Unpack a flat input wire slice into [`Mcu420Inputs`].
pub fn unpack_mcu_420_inputs(wires: &[BitExpr], in_bits: usize) -> Mcu420Inputs {
    assert_eq!(wires.len(), mcu_420_input_bits(in_bits));
    let mut off = 0usize;
    let take_block = |off: &mut usize| -> [Vec<BitExpr>; 64] {
        std::array::from_fn(|_| {
            let w = wires[*off..*off + in_bits].to_vec();
            *off += in_bits;
            w
        })
    };
    let take_byte = |off: &mut usize| -> [BitExpr; 8] {
        let b: [BitExpr; 8] = wires[*off..*off + 8].try_into().unwrap();
        *off += 8;
        b
    };
    let y_blocks = std::array::from_fn(|_| take_block(&mut off));
    let cb_block = take_block(&mut off);
    let cr_block = take_block(&mut off);
    let take_halo = |off: &mut usize| -> H2v2Halo {
        let top_row = std::array::from_fn(|_| take_byte(off));
        let bottom_row = std::array::from_fn(|_| take_byte(off));
        let left_col = std::array::from_fn(|_| take_byte(off));
        let right_col = std::array::from_fn(|_| take_byte(off));
        let top_left = take_byte(off);
        let top_right = take_byte(off);
        let bottom_left = take_byte(off);
        let bottom_right = take_byte(off);
        H2v2Halo {
            top_row,
            bottom_row,
            left_col,
            right_col,
            top_left,
            top_right,
            bottom_left,
            bottom_right,
        }
    };
    let cb_halo = take_halo(&mut off);
    let cr_halo = take_halo(&mut off);
    assert_eq!(off, wires.len());
    Mcu420Inputs {
        y_blocks,
        cb_block,
        cr_block,
        cb_halo,
        cr_halo,
    }
}

/// Unpack a flat input wire slice into [`Mcu422Inputs`].
pub fn unpack_mcu_422_inputs(wires: &[BitExpr], in_bits: usize) -> Mcu422Inputs {
    assert_eq!(wires.len(), mcu_422_input_bits(in_bits));
    let mut off = 0usize;
    let take_block = |off: &mut usize| -> [Vec<BitExpr>; 64] {
        std::array::from_fn(|_| {
            let w = wires[*off..*off + in_bits].to_vec();
            *off += in_bits;
            w
        })
    };
    let take_byte = |off: &mut usize| -> [BitExpr; 8] {
        let b: [BitExpr; 8] = wires[*off..*off + 8].try_into().unwrap();
        *off += 8;
        b
    };
    let y_blocks = std::array::from_fn(|_| take_block(&mut off));
    let cb_block = take_block(&mut off);
    let cr_block = take_block(&mut off);
    let take_halo = |off: &mut usize| -> H2v1Halo {
        let left_col = std::array::from_fn(|_| take_byte(off));
        let right_col = std::array::from_fn(|_| take_byte(off));
        H2v1Halo {
            left_col,
            right_col,
        }
    };
    let cb_halo = take_halo(&mut off);
    let cr_halo = take_halo(&mut off);
    assert_eq!(off, wires.len());
    Mcu422Inputs {
        y_blocks,
        cb_block,
        cr_block,
        cb_halo,
        cr_halo,
    }
}
