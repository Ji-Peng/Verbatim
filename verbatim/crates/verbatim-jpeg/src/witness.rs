//! The prover's witness from a file: every value the online phase supplies, computed in
//! parallel where the work is per MCU, per stream word or per block.
//!
//! Chains (SHA-256 chaining values, stuffing state, MCU state) are computed here once, so
//! every row of the online phase reads only supplied values.

use circuits_entropy::stream::{RST_FIN_D, TAIL_DRI_WIN_HAS_TR};
use circuits_entropy::stuffing::{ST_RST_CNT, ST_Y, ST_YM};
use circuits_entropy::token::{
    AC_MAG_BITS, COEF_WORDS, DC_BITS, DC_MAG_BITS, OFF_BITS, WIN_BITS, WIN_WORDS, coef_bit, st_pred,
};
use circuits_entropy::witness::encode_block;
use flock_prover::r1cs_hashes::sha2::{SHA256_IV, sha256_compress};
use rayon::prelude::*;

use crate::circuit::Layout;

/// The coefficient words of a block whose slot 0 holds the DC difference.
pub fn coef_words(coef: &[i16; 64]) -> [u128; COEF_WORDS] {
    let mut w = [0u128; COEF_WORDS];
    let mut set = |at: usize, n: usize, v: u64| {
        for t in 0..n {
            if v >> t & 1 == 1 {
                w[(at + t) / 128] |= 1u128 << ((at + t) % 128);
            }
        }
    };
    for (k, &c) in coef.iter().enumerate() {
        let at = coef_bit(k);
        set(at, 1, (c < 0) as u64);
        set(at + 1, if k == 0 { DC_MAG_BITS } else { AC_MAG_BITS }, c.unsigned_abs() as u64);
    }
    w
}

/// Everything the prover supplies.
#[derive(Clone, Debug)]
pub struct Witness {
    /// The covered bytes of the file.
    pub hashed: Vec<u8>,
    /// Incoming chaining value of every SHA-256 block.
    pub h_in: Vec<[u32; 8]>,
    pub digest: [u8; 32],
    /// Per-box SHA-256 digests when `Layout::chains` is non-empty (`empty` in single-chain mode).
    pub box_digests: Vec<[u8; 32]>,
    /// Incoming state word of every stuffing row.
    pub stuff_in: Vec<u128>,
    /// Per MCU: incoming state word, coefficient words, window words.
    pub state_in: Vec<u128>,
    pub coef: Vec<Vec<u128>>,
    pub win: Vec<Vec<u128>>,
    /// Per interior restart `0..K`: packed `(o_end_k, d_k)` (`fin`) and 27-bit window (`win`).
    pub restart_fin: Vec<u128>,
    pub restart_win: Vec<u128>,
    /// Per stream word: the word, the start flags, the byte-valid flags.
    pub cur: Vec<u128>,
    pub start: Vec<u128>,
    pub valid: Vec<u128>,
    pub tail_win: u128,
    /// Decoded quantized coefficients (absolute DC), in scan order.
    pub blocks: Vec<[i16; 64]>,
    /// Emitted tokens, the final-byte padding pseudo-token included.
    pub tokens: usize,
    /// Downscale edit: per MCU the eight edge words of its chroma IDCT rows (Cb, then Cr).
    pub edges: Vec<[u128; 8]>,
    /// Downscale edit: the output's quantized blocks in output scan order (absolute DC).
    pub out_blocks: Vec<[i16; 64]>,
}

/// The requantization, natively and in parallel, exactly as its gates compute it: per block of
/// a window MCU the dequantization with the range check, the IDCT, the FDCT and the
/// quantization with the output table. Returns the output blocks in window scan order, or the
/// first range violation.
fn requant_witness(
    lay: &Layout,
    rp: &crate::edit::ResizePlan,
    coef: &[Vec<u128>],
    blocks: &[[i16; 64]],
) -> Result<Vec<[i16; 64]>, String> {
    use circuits_pixel::resize::{requant_block, tone_requant_block};
    let nb = lay.components.len();
    let cols = lay.mcu_cols;
    let w = rp.win;
    let out: Vec<Vec<[i16; 64]>> = (0..w.count())
        .into_par_iter()
        .map(|om| -> Result<Vec<[i16; 64]>, String> {
            let m = (w.y0 + om / w.w) * cols + w.x0 + om % w.w;
            let dc = (0..nb).fold(0u128, |acc, b| {
                acc | ((blocks[m * nb + b][0] as i32 as u32 & ((1 << DC_BITS) - 1)) as u128) << (DC_BITS * b)
            });
            (0..nb)
                .map(|b| {
                    let mut inp = coef[m][COEF_WORDS * b..COEF_WORDS * (b + 1)].to_vec();
                    inp.push(dc);
                    let c = lay.components[b];
                    match rp.tone {
                        Some(lut) if c == 0 => {
                            tone_requant_block(&inp, &rp.src_tables[c], &rp.tables[c], b, &lut)
                        }
                        _ => requant_block(&inp, &rp.src_tables[c], &rp.tables[c], b),
                    }
                    .map_err(|e| format!("MCU {m} block {b}: {e}"))
                })
                .collect()
        })
        .collect::<Result<_, _>>()?;
    Ok(out.into_iter().flatten().collect())
}

/// [`resize_witness`] of a 4:2:2 source: per window MCU the dequantization and IDCT of its four
/// blocks and its pixel row (`8x4` Y + `4x2` chroma half-quadrants), per MCU left or right of a
/// window row the dequantization and IDCT of its chroma blocks; per output MCU the per-block
/// luma and chroma FDCT+quantization.
fn resize_422_witness(
    lay: &Layout,
    rp: &crate::edit::ResizePlan,
    blocks: &[[i16; 64]],
    coef: &[Vec<u128>],
) -> Result<(Vec<[u128; 8]>, Vec<[i16; 64]>), String> {
    use circuits_pixel::resize::{
        EDGE_C0, EDGE_C7, EDGE_WORDS, PIX_WORDS, dequant_idct_native, fdct_quant_c_422_block, fdct_quant_y_block,
        pixel_422_native,
    };
    let (cols, rows) = (lay.mcu_cols, lay.mcu_rows);
    let nb = 4;
    let win = rp.win;
    let (wc, wr) = (win.w, win.h);
    type Px = (Vec<Vec<u128>>, [u128; 8]);
    let px: Vec<Px> = (0..cols * rows)
        .into_par_iter()
        .map(|m| -> Result<Px, String> {
            let in_win = rp.in_window(m);
            if !in_win && !rp.in_ring(m) {
                return Ok((Vec::new(), [0; 8]));
            }
            let dc = (0..nb).fold(0u128, |w, b| {
                w | ((blocks[m * nb + b][0] as i32 as u32 & ((1 << DC_BITS) - 1)) as u128) << (DC_BITS * b)
            });
            let mut out = vec![Vec::new(); nb];
            let mut edges = [0u128; 8];
            for b in (if in_win { 0 } else { 2 })..nb {
                let mut inp = coef[m][COEF_WORDS * b..COEF_WORDS * (b + 1)].to_vec();
                inp.push(dc);
                let q = &rp.src_tables[lay.components[b]];
                let o = dequant_idct_native(&inp, q, b, b >= 2).map_err(|e| format!("MCU {m} block {b}: {e}"))?;
                if b >= 2 {
                    edges[EDGE_WORDS * (b - 2)..EDGE_WORDS * (b - 1)].copy_from_slice(&o[PIX_WORDS..]);
                }
                out[b] = o[..PIX_WORDS].to_vec();
            }
            Ok((out, edges))
        })
        .collect::<Result<_, _>>()?;
    let half: Vec<Vec<u128>> = (0..wc * wr)
        .into_par_iter()
        .map(|t| {
            let (mx, my) = (win.x0 + t % wc, win.y0 + t / wc);
            let m = my * cols + mx;
            let left = my * cols + mx.saturating_sub(1);
            let right = my * cols + (mx + 1).min(cols - 1);
            let mut inp: Vec<u128> = px[m].0[0].iter().chain(&px[m].0[1]).copied().collect();
            for c in 0..2 {
                inp.extend(&px[m].0[2 + c]);
                inp.push(px[left].1[EDGE_WORDS * c + if mx == 0 { EDGE_C0 } else { EDGE_C7 }]);
                inp.push(px[right].1[EDGE_WORDS * c + if mx + 1 == cols { EDGE_C7 } else { EDGE_C0 }]);
            }
            pixel_422_native(&inp)
        })
        .collect();
    let out: Vec<[[i16; 64]; 6]> = (0..rp.out_mcus())
        .into_par_iter()
        .map(|om| {
            let (ox, oy) = (om % rp.out_mcu_cols, om / rp.out_mcu_cols);
            let (has_right, has_bottom) = rp.out_mcu_shape(ox, oy);
            let sx0 = 2 * ox;
            let sx1 = (2 * ox + 1).min(wc - 1);
            let sy_top = 4 * oy;
            let sy_bot = 4 * oy + 2;
            let mut mcu_out = [[0i16; 64]; 6];
            let mut prev_dc = 0i16;
            for b in 0..4 {
                let (bv, bh) = (b / 2, b % 2);
                let valid = (bh == 0 || has_right) && (bv == 0 || has_bottom);
                if valid {
                    let sx = if bh == 0 { sx0 } else { sx1 };
                    let sy = if bv == 0 { sy_top } else { sy_bot };
                    let y_words = [
                        half[sy * wc + sx][0],
                        half[sy * wc + sx][1],
                        half[(sy + 1) * wc + sx][0],
                        half[(sy + 1) * wc + sx][1],
                    ];
                    mcu_out[b] = fdct_quant_y_block(&y_words, &rp.tables[0]);
                } else {
                    mcu_out[b][0] = prev_dc;
                }
                prev_dc = mcu_out[b][0];
            }
            for c in 0..2 {
                let ci = 2 + c;
                let cri = 4 + c;
                let q00_t = half[sy_top * wc + sx0][ci];
                let q00_b = half[(sy_top + 1) * wc + sx0][ci];
                let (q01_t, q01_b) = if has_right {
                    (half[sy_top * wc + sx1][ci], half[(sy_top + 1) * wc + sx1][ci])
                } else {
                    (half[sy_top * wc + sx0][cri], half[(sy_top + 1) * wc + sx0][cri])
                };
                let (q10_t, q10_b, q11_t, q11_b) = if has_bottom {
                    let l_t = half[sy_bot * wc + sx0][ci];
                    let l_b = half[(sy_bot + 1) * wc + sx0][ci];
                    let (r_t, r_b) = if has_right {
                        (half[sy_bot * wc + sx1][ci], half[(sy_bot + 1) * wc + sx1][ci])
                    } else {
                        (half[sy_bot * wc + sx0][cri], half[(sy_bot + 1) * wc + sx0][cri])
                    };
                    (l_t, l_b, r_t, r_b)
                } else {
                    (0, 0, 0, 0)
                };
                let halves = [q00_t, q00_b, q01_t, q01_b, q10_t, q10_b, q11_t, q11_b];
                mcu_out[4 + c] = fdct_quant_c_422_block(&halves, has_bottom, &rp.tables[1 + c]);
            }
            mcu_out
        })
        .collect();
    Ok((px.into_iter().map(|p| p.1).collect(), out.into_iter().flatten().collect()))
}

/// [`resize_witness`] of the box downscale of a 4:4:4 source: per window MCU the dequantization
/// and IDCT of its three blocks; per 2x2 group of window MCUs its pixel row (the complete gate,
/// or the edge gate for a partial or odd-width rightmost group, with zero words for MCUs past
/// the window); per output MCU the per-block luma and chroma FDCT+quantization, as for 4:2:0.
fn resize_444_witness(
    lay: &Layout,
    rp: &crate::edit::ResizePlan,
    blocks: &[[i16; 64]],
    coef: &[Vec<u128>],
) -> Result<(Vec<[u128; 8]>, Vec<[i16; 64]>), String> {
    use circuits_pixel::resize::{
        PIX_WORDS, PIXEL_444_EDGE_IN_WORDS, dequant_idct_native, fdct_quant_c_block, fdct_quant_y_block,
        pixel_444_edge_native, pixel_444_native, pixel_edge_mode,
    };
    let cols = lay.mcu_cols;
    let nb = 3;
    let win = rp.win;
    let (wc, wr) = (win.w, win.h);
    let (gw, gh) = (rp.group_cols(), rp.group_rows());
    let px: Vec<[[u128; PIX_WORDS]; 3]> = (0..wc * wr)
        .into_par_iter()
        .map(|t| -> Result<[[u128; PIX_WORDS]; 3], String> {
            let m = (win.y0 + t / wc) * cols + win.x0 + t % wc;
            let dc = (0..nb).fold(0u128, |w, b| {
                w | ((blocks[m * nb + b][0] as i32 as u32 & ((1 << DC_BITS) - 1)) as u128) << (DC_BITS * b)
            });
            let mut out = [[0u128; PIX_WORDS]; 3];
            for (b, o) in out.iter_mut().enumerate() {
                let mut inp = coef[m][COEF_WORDS * b..COEF_WORDS * (b + 1)].to_vec();
                inp.push(dc);
                let q = &rp.src_tables[lay.components[b]];
                let words = dequant_idct_native(&inp, q, b, false).map_err(|e| format!("MCU {m} block {b}: {e}"))?;
                o.copy_from_slice(&words[..PIX_WORDS]);
            }
            Ok(out)
        })
        .collect::<Result<_, _>>()?;
    let tiles: Vec<Vec<u128>> = (0..gw * gh)
        .into_par_iter()
        .map(|g| -> Result<Vec<u128>, String> {
            let (gx, gy) = (g % gw, g / gw);
            let (w_src, h_src) = rp.group_pixels(gx, gy);
            let need_right = gw % 2 == 1 && gx == gw - 1;
            let mut inp: Vec<u128> = Vec::with_capacity(PIXEL_444_EDGE_IN_WORDS);
            for comp in 0..3 {
                for s in 0..4 {
                    let (sv, sh) = (s / 2, s % 2);
                    if 8 * sh < w_src && 8 * sv < h_src {
                        inp.extend_from_slice(&px[(2 * gy + sv) * wc + 2 * gx + sh][comp]);
                    } else {
                        inp.extend_from_slice(&[0; PIX_WORDS]);
                    }
                }
            }
            if w_src == 16 && h_src == 16 && !need_right {
                Ok(pixel_444_native(&inp))
            } else {
                inp.push(pixel_edge_mode(w_src / 2, h_src / 2, false));
                pixel_444_edge_native(&inp)
            }
        })
        .collect::<Result<_, _>>()?;
    let out: Vec<[[i16; 64]; 6]> = (0..rp.out_mcus())
        .into_par_iter()
        .map(|om| {
            let (ox, oy) = (om % rp.out_mcu_cols, om / rp.out_mcu_cols);
            let has_right = 2 * ox + 1 < gw;
            let has_bottom = 2 * oy + 1 < gh;
            let sx0 = 2 * ox;
            let sx1 = (2 * ox + 1).min(gw - 1);
            let sy0 = 2 * oy;
            let sy1 = (2 * oy + 1).min(gh - 1);
            let mut mcu_out = [[0i16; 64]; 6];
            let mut prev_dc = 0i16;
            for b in 0..4 {
                let (bv, bh) = (b / 2, b % 2);
                let valid = (bh == 0 || has_right) && (bv == 0 || has_bottom);
                if valid {
                    let sx = if bh == 0 { sx0 } else { sx1 };
                    let sy = if bv == 0 { sy0 } else { sy1 };
                    mcu_out[b] = fdct_quant_y_block(&tiles[sy * gw + sx][..PIX_WORDS], &rp.tables[0]);
                } else {
                    mcu_out[b][0] = prev_dc;
                }
                prev_dc = mcu_out[b][0];
            }
            for c in 0..2 {
                let ci = PIX_WORDS + c;
                let cri = PIX_WORDS + 2 + c;
                let q00 = tiles[sy0 * gw + sx0][ci];
                let q01 = if has_right { tiles[sy0 * gw + sx1][ci] } else { tiles[sy0 * gw + sx0][cri] };
                let (q10, q11) = if has_bottom {
                    let l = tiles[sy1 * gw + sx0][ci];
                    let r = if has_right { tiles[sy1 * gw + sx1][ci] } else { tiles[sy1 * gw + sx0][cri] };
                    (l, r)
                } else {
                    (0, 0)
                };
                mcu_out[4 + c] = fdct_quant_c_block(&[q00, q01, q10, q11], has_bottom, &rp.tables[1 + c]);
            }
            mcu_out
        })
        .collect();
    Ok((Vec::new(), out.into_iter().flatten().collect()))
}

/// Scaled IDCT downscale witness (factor 4 or 8) mirroring the circuit's rows: the tiles of
/// every component (factor 4: the quad gate per tile; factor 8: the range check per window MCU
/// and the DC-group gate per 4x4 MCU group), then the 4-tile FDCT+quantize per output block
/// (dummy luma blocks repeat the previous block's DC). Returns the output blocks or the first
/// range violation.
fn resize_scaled_witness(
    lay: &Layout,
    rp: &crate::edit::ResizePlan,
    blocks: &[[i16; 64]],
    coef: &[Vec<u128>],
) -> Result<(Vec<[u128; 8]>, Vec<[i16; 64]>), String> {
    use circuits_pixel::resize::{
        DC8_IN_WORDS, dc8_group_native, dc8_out_words, dequant_idct_2x2_quad_native, fdct_quant_4tile_block,
        range_check_native,
    };
    let cols = lay.mcu_cols;
    let nb = lay.components.len();
    if !matches!(nb, 3 | 4 | 6) || !matches!(rp.factor, 4 | 8) {
        return Err("the scaled IDCT downscale needs a 4:2:0, 4:2:2 or 4:4:4 source and factor 4 or 8".into());
    }
    let win = rp.win;
    let mcu_of = |mx: usize, my: usize| (win.y0 + my) * cols + win.x0 + mx;
    let dc_word = |m: usize| {
        (0..nb).fold(0u128, |w, b| w | ((blocks[m * nb + b][0] as i32 as u32 & ((1 << DC_BITS) - 1)) as u128) << (DC_BITS * b))
    };
    let src = &rp.src_tables;
    let grid: [(usize, usize); 3] = std::array::from_fn(|c| rp.scaled_t_grid(c));
    let mut tiles: [Vec<u128>; 3] = std::array::from_fn(|c| vec![0u128; grid[c].0 * grid[c].1]);
    if rp.factor == 4 {
        for (c, t) in tiles.iter_mut().enumerate() {
            let (tw, _) = grid[c];
            let layout = rp.scaled_quad_layout(c);
            let lut = if c == 0 { rp.tone } else { None };
            t.par_iter_mut().enumerate().try_for_each(|(i, out)| -> Result<(), String> {
                let (tx, ty) = (i % tw, i / tw);
                let mut inp = Vec::with_capacity(layout.in_words());
                for k in 0..4 {
                    match rp.scaled_block(c, 2 * tx + k % 2, 2 * ty + k / 2) {
                        Some((mx, my, blk)) => {
                            inp.extend_from_slice(&coef[mcu_of(mx, my)][COEF_WORDS * blk..COEF_WORDS * (blk + 1)])
                        }
                        None => inp.extend_from_slice(&[0u128; COEF_WORDS]),
                    }
                }
                for mcu in rp.scaled_quad_mcus(c, tx, ty) {
                    inp.push(mcu.map_or(0, |(mx, my)| dc_word(mcu_of(mx, my))));
                }
                *out = dequant_idct_2x2_quad_native(&inp, &src[c], layout, lut.as_ref())
                    .map_err(|e| format!("component {c} tile ({tx}, {ty}): {e}"))?;
                Ok(())
            })?;
        }
    } else {
        let tables: Vec<[u16; 64]> = (0..nb).map(|b| src[rp.components[b]]).collect();
        (0..win.count()).into_par_iter().try_for_each(|i| -> Result<(), String> {
            let m = mcu_of(i % win.w, i / win.w);
            let mut inp = coef[m][..nb * COEF_WORDS].to_vec();
            inp.push(dc_word(m));
            range_check_native(&inp, &tables).map_err(|e| format!("MCU {m}: {e}"))
        })?;
        let (gw, gh) = rp.scaled_dc8_groups();
        let n8 = dc8_out_words(nb);
        let dc_q = [src[0][0], src[1][0], src[2][0]];
        let groups: Vec<Vec<u128>> = (0..gw * gh)
            .into_par_iter()
            .map(|g| {
                let (gx, gy) = (g % gw, g / gw);
                let inp: Vec<u128> = (0..DC8_IN_WORDS)
                    .map(|i| {
                        let (mx, my) = (4 * gx + i % 4, 4 * gy + i / 4);
                        if mx < win.w && my < win.h { dc_word(mcu_of(mx, my)) } else { 0 }
                    })
                    .collect();
                dc8_group_native(&inp, nb, dc_q, rp.tone.as_ref())
            })
            .collect();
        for (g, out) in groups.iter().enumerate() {
            let (gx, gy) = (g % gw, g / gw);
            for (w, &word) in out.iter().enumerate() {
                let c = if w + 2 < n8 { 0 } else { w + 3 - n8 };
                let (h, v) = rp.comp_hv(c);
                let wl = if c == 0 { w } else { 0 };
                let (tx, ty) = (gx * h + wl % h, gy * v + wl / h);
                let (tw, th) = grid[c];
                if tx < tw && ty < th {
                    tiles[c][ty * tw + tx] = word;
                }
            }
        }
    }
    let out: Vec<Vec<[i16; 64]>> = (0..rp.out_mcus())
        .into_par_iter()
        .map(|om| {
            let (ox, oy) = (om % rp.out_mcu_cols, om / rp.out_mcu_cols);
            let mut mcu_out = vec![[0i16; 64]; nb];
            for blk in 0..nb {
                let (c, obx, oby, valid) = rp.idct_out_block(ox, oy, blk);
                match valid {
                    Some((vw, vh)) => {
                        let tw = grid[c].0;
                        let t = |i: usize, j: usize| tiles[c][(2 * oby + j) * tw + 2 * obx + i];
                        let q = [
                            t(0, 0),
                            if vw > 4 { t(1, 0) } else { 0 },
                            if vh > 4 { t(0, 1) } else { 0 },
                            if vw > 4 && vh > 4 { t(1, 1) } else { 0 },
                        ];
                        mcu_out[blk] = fdct_quant_4tile_block(&q, vw, vh, &rp.tables[c]);
                    }
                    None => mcu_out[blk][0] = mcu_out[blk - 1][0],
                }
            }
            mcu_out
        })
        .collect();
    Ok((Vec::new(), out.into_iter().flatten().collect()))
}

/// Half-scale IDCT downscale witness for a 4:2:0, 4:2:2, or 4:4:4 source: per window MCU, run
/// `dequant_idct_4x4` on each of its `nb` blocks (enforcing all 64 range checks per block); per
/// output MCU, assemble each output block from its four 4x4 tiles with edge replication and dummy
/// luma blocks matching `jpeg_ref::encode::encode_ycc_planes_tables`.
fn resize_halfscale_witness(
    lay: &Layout,
    rp: &crate::edit::ResizePlan,
    blocks: &[[i16; 64]],
    coef: &[Vec<u128>],
) -> Result<(Vec<[u128; 8]>, Vec<[i16; 64]>), String> {
    use circuits_pixel::resize::{dequant_idct_4x4_native, dequant_idct_4x4_tone_native, fdct_quant_4tile_block};
    let cols = lay.mcu_cols;
    let nb = lay.components.len();
    if !matches!(nb, 3 | 4 | 6) {
        return Err("half-scale IDCT downscale requires a 4:2:0, 4:2:2, or 4:4:4 source".into());
    }
    let win = rp.win;
    let (wc, wr) = (win.w, win.h);
    let (out_cw, out_ch) = rp.halfscale_chroma_dims();

    let tiles: Vec<[u128; 6]> = (0..wc * wr)
        .into_par_iter()
        .map(|t| -> Result<[u128; 6], String> {
            let (tx, ty) = (t % wc, t / wc);
            let m = (win.y0 + ty) * cols + (win.x0 + tx);
            let dc = (0..nb).fold(0u128, |w, b| {
                w | ((blocks[m * nb + b][0] as i32 as u32 & ((1 << DC_BITS) - 1)) as u128) << (DC_BITS * b)
            });
            let mut out = [0u128; 6];
            for b in 0..nb {
                let mut inp = coef[m][COEF_WORDS * b..COEF_WORDS * (b + 1)].to_vec();
                inp.push(dc);
                let q = &rp.src_tables[lay.components[b]];
                out[b] = match rp.tone {
                    Some(lut) if b < nb - 2 => dequant_idct_4x4_tone_native(&inp, q, b, &lut),
                    _ => dequant_idct_4x4_native(&inp, q, b),
                }
                .map_err(|e| format!("MCU {m} block {b}: {e}"))?;
            }
            Ok(out)
        })
        .collect::<Result<_, _>>()?;

    let out_blocks: Vec<[i16; 64]> = match nb {
        6 => {
            let out: Vec<[[i16; 64]; 6]> = (0..rp.out_mcus())
                .into_par_iter()
                .map(|om| {
                    let (ox, oy) = (om % rp.out_mcu_cols, om / rp.out_mcu_cols);
                    let has_right = 2 * ox + 1 < wc;
                    let has_bottom = 2 * oy + 1 < wr;
                    let mut mcu_out = [[0i16; 64]; 6];
                    let mut prev_dc = 0i16;
                    for blk in 0..4 {
                        let (bv, bh) = (blk / 2, blk % 2);
                        let tx = 2 * ox + bh;
                        let ty = 2 * oy + bv;
                        if tx < wc && ty < wr {
                            let vw = (rp.out_w - 8 * tx).min(8);
                            let vh = (rp.out_h - 8 * ty).min(8);
                            let t = &tiles[ty * wc + tx];
                            let y_tiles = [
                                t[0],
                                if vw > 4 { t[1] } else { 0 },
                                if vh > 4 { t[2] } else { 0 },
                                if vw > 4 && vh > 4 { t[3] } else { 0 },
                            ];
                            mcu_out[blk] = fdct_quant_4tile_block(&y_tiles, vw, vh, &rp.tables[0]);
                        } else {
                            mcu_out[blk][0] = prev_dc;
                        }
                        prev_dc = mcu_out[blk][0];
                    }
                    let sx0 = 2 * ox;
                    let sx1 = 2 * ox + 1;
                    let cw = (out_cw - 8 * ox).min(8);
                    let ch = (out_ch - 8 * oy).min(8);
                    for c in 0..2 {
                        let q00 = tiles[(2 * oy) * wc + sx0][4 + c];
                        let q01 = if has_right && cw > 4 { tiles[(2 * oy) * wc + sx1][4 + c] } else { 0 };
                        let q10 = if has_bottom && ch > 4 { tiles[(2 * oy + 1) * wc + sx0][4 + c] } else { 0 };
                        let q11 = if has_right && has_bottom && cw > 4 && ch > 4 {
                            tiles[(2 * oy + 1) * wc + sx1][4 + c]
                        } else {
                            0
                        };
                        mcu_out[4 + c] = fdct_quant_4tile_block(&[q00, q01, q10, q11], cw, ch, &rp.tables[1 + c]);
                    }
                    mcu_out
                })
                .collect();
            out.into_iter().flatten().collect()
        }
        4 => {
            let out: Vec<[[i16; 64]; 4]> = (0..rp.out_mcus())
                .into_par_iter()
                .map(|om| {
                    let (ox, oy) = (om % rp.out_mcu_cols, om / rp.out_mcu_cols);
                    let has_right = 2 * ox + 1 < wc;
                    let has_bottom = 2 * oy + 1 < wr;
                    let mut mcu_out = [[0i16; 64]; 4];
                    let mut prev_dc = 0i16;
                    for bh in 0..2 {
                        let tx = 2 * ox + bh;
                        if tx < wc {
                            let vw = (rp.out_w - 8 * tx).min(8);
                            let vh = (rp.out_h - 8 * oy).min(8);
                            let t_top = &tiles[(2 * oy) * wc + tx];
                            let y_tiles = [
                                t_top[0],
                                if vw > 4 { t_top[1] } else { 0 },
                                if has_bottom && vh > 4 { tiles[(2 * oy + 1) * wc + tx][0] } else { 0 },
                                if has_bottom && vw > 4 && vh > 4 { tiles[(2 * oy + 1) * wc + tx][1] } else { 0 },
                            ];
                            mcu_out[bh] = fdct_quant_4tile_block(&y_tiles, vw, vh, &rp.tables[0]);
                        } else {
                            mcu_out[bh][0] = prev_dc;
                        }
                        prev_dc = mcu_out[bh][0];
                    }
                    let sx0 = 2 * ox;
                    let sx1 = 2 * ox + 1;
                    let cw = (out_cw - 8 * ox).min(8);
                    let ch = (out_ch - 8 * oy).min(8);
                    for c in 0..2 {
                        let q00 = tiles[(2 * oy) * wc + sx0][2 + c];
                        let q01 = if has_right && cw > 4 { tiles[(2 * oy) * wc + sx1][2 + c] } else { 0 };
                        let q10 = if has_bottom && ch > 4 { tiles[(2 * oy + 1) * wc + sx0][2 + c] } else { 0 };
                        let q11 = if has_right && has_bottom && cw > 4 && ch > 4 {
                            tiles[(2 * oy + 1) * wc + sx1][2 + c]
                        } else {
                            0
                        };
                        mcu_out[2 + c] = fdct_quant_4tile_block(&[q00, q01, q10, q11], cw, ch, &rp.tables[1 + c]);
                    }
                    mcu_out
                })
                .collect();
            out.into_iter().flatten().collect()
        }
        3 => {
            let out: Vec<[[i16; 64]; 3]> = (0..rp.out_mcus())
                .into_par_iter()
                .map(|om| {
                    let (ox, oy) = (om % rp.out_mcu_cols, om / rp.out_mcu_cols);
                    let sx0 = 2 * ox;
                    let sx1 = 2 * ox + 1;
                    let has_right = sx1 < wc;
                    let has_bottom = 2 * oy + 1 < wr;
                    let vw = (rp.out_w - 8 * ox).min(8);
                    let vh = (rp.out_h - 8 * oy).min(8);
                    let mut mcu_out = [[0i16; 64]; 3];
                    for comp in 0..3 {
                        let q00 = tiles[(2 * oy) * wc + sx0][comp];
                        let q01 = if has_right && vw > 4 { tiles[(2 * oy) * wc + sx1][comp] } else { 0 };
                        let q10 = if has_bottom && vh > 4 { tiles[(2 * oy + 1) * wc + sx0][comp] } else { 0 };
                        let q11 = if has_right && has_bottom && vw > 4 && vh > 4 {
                            tiles[(2 * oy + 1) * wc + sx1][comp]
                        } else {
                            0
                        };
                        mcu_out[comp] = fdct_quant_4tile_block(&[q00, q01, q10, q11], vw, vh, &rp.tables[comp]);
                    }
                    mcu_out
                })
                .collect();
            out.into_iter().flatten().collect()
        }
        _ => unreachable!(),
    };
    Ok((Vec::new(), out_blocks))
}

/// The downscale's pixel stage, natively and in parallel, exactly as its gates compute it:
/// per window MCU the dequantization with the range check and the IDCT of its six blocks,
/// then its upsampling, colour conversion, box filter, RGB -> YCbCr, and local chroma downsample
/// (per MCU adjacent to the window the dequantization and IDCT of its chroma blocks); per output
/// MCU the per-block luma and chroma FDCT+quantization. Returns the chroma edge words of every
/// MCU (zero outside the window and its neighbours) and the output blocks, or the first range
/// violation.
fn resize_witness(
    lay: &Layout,
    rp: &crate::edit::ResizePlan,
    blocks: &[[i16; 64]],
    coef: &[Vec<u128>],
) -> Result<(Vec<[u128; 8]>, Vec<[i16; 64]>), String> {
    use circuits_pixel::resize::{
        EDGE_WORDS, PIX_WORDS, dequant_idct_native, fdct_quant_c_block, fdct_quant_y_block, halo_sources,
        pixel_edge_mode, pixel_edge_native, pixel_native,
    };
    let (cols, rows) = (lay.mcu_cols, lay.mcu_rows);
    let replicate = rp.src_w <= 4;
    let nb = lay.components.len();
    if rp.is_requant() {
        return Ok((Vec::new(), requant_witness(lay, rp, coef, blocks)?));
    }
    if rp.filter.is_scaled() {
        return resize_scaled_witness(lay, rp, blocks, coef);
    }
    if rp.filter.is_halfscale() {
        return resize_halfscale_witness(lay, rp, blocks, coef);
    }
    if rp.is_box_444() {
        return resize_444_witness(lay, rp, blocks, coef);
    }
    if !rp.v2 {
        return resize_422_witness(lay, rp, blocks, coef);
    }
    let win = rp.win;
    let (wc, wr) = (win.w, win.h);
    type Px = (Vec<Vec<u128>>, [u128; 8]);
    let px: Vec<Px> = (0..cols * rows)
        .into_par_iter()
        .map(|m| -> Result<Px, String> {
            let in_win = rp.in_window(m);
            if !in_win && !rp.in_ring(m) {
                return Ok((Vec::new(), [0; 8]));
            }
            let dc = (0..nb).fold(0u128, |w, b| {
                w | ((blocks[m * nb + b][0] as i32 as u32 & ((1 << DC_BITS) - 1)) as u128) << (DC_BITS * b)
            });
            let mut out = Vec::with_capacity(nb);
            let mut edges = [0u128; 8];
            for b in 0..nb {
                if !in_win && b < 4 {
                    out.push(Vec::new());
                    continue;
                }
                let mut inp = coef[m][COEF_WORDS * b..COEF_WORDS * (b + 1)].to_vec();
                inp.push(dc);
                let q = &rp.src_tables[lay.components[b]];
                let o = dequant_idct_native(&inp, q, b, b >= 4).map_err(|e| format!("MCU {m} block {b}: {e}"))?;
                if b >= 4 {
                    edges[EDGE_WORDS * (b - 4)..EDGE_WORDS * (b - 3)].copy_from_slice(&o[PIX_WORDS..]);
                }
                out.push(o[..PIX_WORDS].to_vec());
            }
            Ok((out, edges))
        })
        .collect::<Result<_, _>>()?;
    let tiles: Vec<Vec<u128>> = (0..wc * wr)
        .into_par_iter()
        .map(|t| -> Result<Vec<u128>, String> {
            let (tx, ty) = (t % wc, t / wc);
            let (mx, my) = (win.x0 + tx, win.y0 + ty);
            let m = my * cols + mx;
            let (w_src, h_src) = rp.src_mcu_pixels(mx, my);
            let src = halo_sources(mx, my, cols, rows);
            let need_right = wc % 2 == 1 && tx == wc - 1;
            if !replicate && w_src == 16 && h_src == 16 && !need_right {
                let mut inp: Vec<u128> = (0..4).flat_map(|b| px[m].0[b].clone()).collect();
                for c in 0..2 {
                    inp.extend(&px[m].0[4 + c]);
                    inp.extend(src.iter().map(|h| px[h.mcu].1[EDGE_WORDS * c + h.edge]));
                }
                Ok(pixel_native(&inp))
            } else {
                let (cw_mcu, ch_mcu) = (w_src / 2, h_src / 2);
                let mut inp: Vec<u128> = Vec::with_capacity(41);
                for b in 0..4 {
                    let (bv, bh) = (b / 2, b % 2);
                    for w in 0..PIX_WORDS {
                        inp.push(if 8 * bh < w_src && 8 * bv + 2 * w < h_src { px[m].0[b][w] } else { 0 });
                    }
                }
                for c in 0..2 {
                    for w in 0..PIX_WORDS {
                        inp.push(if 2 * w < ch_mcu { px[m].0[4 + c][w] } else { 0 });
                    }
                    for (h_idx, h) in src.iter().enumerate() {
                        let live = match h_idx {
                            0 | 2 | 4 => true,
                            1 | 6 => ch_mcu == 8,
                            3 | 5 => cw_mcu == 8,
                            7 => cw_mcu == 8 && ch_mcu == 8,
                            _ => unreachable!(),
                        };
                        inp.push(if live { px[h.mcu].1[EDGE_WORDS * c + h.edge] } else { 0 });
                    }
                }
                inp.push(pixel_edge_mode(cw_mcu, ch_mcu, replicate));
                pixel_edge_native(&inp)
            }
        })
        .collect::<Result<_, _>>()?;
    let out: Vec<[[i16; 64]; 6]> = (0..rp.out_mcus())
        .into_par_iter()
        .map(|om| {
            let (ox, oy) = (om % rp.out_mcu_cols, om / rp.out_mcu_cols);
            let has_right = 2 * ox + 1 < wc;
            let has_bottom = 2 * oy + 1 < wr;
            let sx0 = 2 * ox;
            let sx1 = (2 * ox + 1).min(wc - 1);
            let sy0 = 2 * oy;
            let sy1 = (2 * oy + 1).min(wr - 1);
            let mut mcu_out = [[0i16; 64]; 6];
            let mut prev_dc = 0i16;
            for b in 0..4 {
                let (bv, bh) = (b / 2, b % 2);
                let valid = (bh == 0 || has_right) && (bv == 0 || has_bottom);
                if valid {
                    let sx = if bh == 0 { sx0 } else { sx1 };
                    let sy = if bv == 0 { sy0 } else { sy1 };
                    mcu_out[b] = fdct_quant_y_block(&tiles[sy * wc + sx][..PIX_WORDS], &rp.tables[0]);
                } else {
                    mcu_out[b][0] = prev_dc;
                }
                prev_dc = mcu_out[b][0];
            }
            for c in 0..2 {
                let ci = PIX_WORDS + c;
                let cri = PIX_WORDS + 2 + c;
                let q00 = tiles[sy0 * wc + sx0][ci];
                let q01 = if has_right { tiles[sy0 * wc + sx1][ci] } else { tiles[sy0 * wc + sx0][cri] };
                let (q10, q11) = if has_bottom {
                    let l = tiles[sy1 * wc + sx0][ci];
                    let r = if has_right { tiles[sy1 * wc + sx1][ci] } else { tiles[sy1 * wc + sx0][cri] };
                    (l, r)
                } else {
                    (0, 0)
                };
                mcu_out[4 + c] = fdct_quant_c_block(&[q00, q01, q10, q11], has_bottom, &rp.tables[1 + c]);
            }
            mcu_out
        })
        .collect();
    Ok((px.into_iter().map(|p| p.1).collect(), out.into_iter().flatten().collect()))
}

/// The 27 stream bits ending at `e` from the stream words, bit `p` = stream bit `e - 1 - p`
/// (zero before the stream).
fn window(cur: &[u128], e: usize) -> u32 {
    let s = e.saturating_sub(WIN_BITS);
    if e == s {
        return 0;
    }
    let (w, o) = (s / 128, s % 128);
    let mut v = cur[w] >> o;
    if o + WIN_BITS > 128 && w + 1 < cur.len() {
        v |= cur[w + 1] << (128 - o);
    }
    let field = (v as u32) & ((1 << (e - s)) - 1);
    field.reverse_bits() >> (32 - (e - s))
}

/// Reverse the bits of a byte: stream order puts the most significant bit first.
fn stream_byte(b: u8) -> u128 {
    b.reverse_bits() as u128
}

/// SHA-256 of `msg` with the incoming chaining value of every block.
pub fn sha_chain(msg: &[u8]) -> (Vec<[u32; 8]>, [u8; 32]) {
    let mut padded = msg.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&(8 * msg.len() as u64).to_be_bytes());
    let mut h = SHA256_IV;
    let mut h_in = Vec::with_capacity(padded.len() / 64);
    for blk in padded.chunks(64) {
        h_in.push(h);
        let m: [u32; 16] = std::array::from_fn(|i| u32::from_be_bytes(blk[4 * i..4 * i + 4].try_into().unwrap()));
        h = sha256_compress(&h, &m);
    }
    let mut digest = [0u8; 32];
    for (i, w) in h.iter().enumerate() {
        digest[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
    }
    (h_in, digest)
}

impl Witness {
    /// The witness of `file` for a circuit of layout `lay`.
    pub fn new(file: &[u8], lay: &Layout) -> Result<Self, String> {
        let trace = std::env::var("VERBATIM_TRACE").is_ok();
        let t0 = std::time::Instant::now();
        let lap = |what: &str| {
            if trace {
                eprintln!("  [witness] {what}: {:.3} s", t0.elapsed().as_secs_f64());
            }
        };
        let hashed = lay.coverage.hashed_bytes(file);
        assert_eq!(hashed.len(), lay.hashed_len());
        let ((h_in, digest, box_digests), decoded) = rayon::join(
            || {
                if lay.chains.is_empty() {
                    let (h_in, digest) = sha_chain(&hashed);
                    (h_in, digest, Vec::new())
                } else {
                    let per_box: Vec<(Vec<[u32; 8]>, [u8; 32])> = lay
                        .chains
                        .par_iter()
                        .map(|c| sha_chain(&hashed[c.cov_byte_offset..c.cov_byte_offset + c.hashed_len]))
                        .collect();
                    let mut h_in = Vec::with_capacity(lay.total_sha_blocks());
                    let mut box_digests = Vec::with_capacity(per_box.len());
                    for (bh, bd) in per_box {
                        h_in.extend(bh);
                        box_digests.push(bd);
                    }
                    let first = box_digests[0];
                    (h_in, first, box_digests)
                }
            },
            || -> Result<_, String> {
                let parsed = jpeg_ref::parse::parse_jpeg(file).map_err(|e| format!("parse: {e}"))?;
                jpeg_ref::entropy::decode_ecs(file, &parsed).map_err(|e| format!("decode: {e}"))
            },
        );
        let decoded = decoded?;
        lap("SHA-256 chain beside the Huffman decode");
        let stream = &decoded.destuffed.bytes;
        let n = stream.len();
        if n != lay.n_destuffed {
            return Err(format!("destuffed length {n}, the header says {}", lay.n_destuffed));
        }
        let nb = lay.components.len();
        let mcus = lay.mcu_count();
        if decoded.blocks.len() != mcus * nb {
            return Err("block count differs from the MCU grid".into());
        }
        let ri = lay.restart_interval as usize;
        let expected_restarts = lay.expected_restarts();
        let allow_trailing_rst = lay.allow_trailing_rst();
        let rm = &decoded.destuffed.restart_markers;
        let has_trailing_rst = if ri == 0 {
            if !rm.is_empty() {
                return Err("unexpected restart marker with restart_interval = 0".into());
            }
            false
        } else {
            if rm.len() < expected_restarts
                || rm.len() > expected_restarts + (allow_trailing_rst as usize)
            {
                return Err(format!(
                    "restart marker count {} out of expected range {}..={}",
                    rm.len(),
                    expected_restarts,
                    expected_restarts + (allow_trailing_rst as usize)
                ));
            }
            for (idx, &(_, marker)) in rm.iter().enumerate() {
                let want = 0xD0 + ((idx % 8) as u8);
                if marker != want {
                    return Err(format!(
                        "restart marker {idx}: found 0xFF{marker:02X}, expected 0xFF{want:02X}"
                    ));
                }
            }
            if rm.len() == expected_restarts + 1 {
                if rm[expected_restarts].0 != n {
                    return Err(
                        "trailing restart marker does not occur at the end of the destuffed stream"
                            .into(),
                    );
                }
                true
            } else {
                false
            }
        };

        // Stuffing rows: incoming state, checking the rules on the way.
        let mut stuff_in = Vec::with_capacity(lay.stuff_rows());
        if ri == 0 {
            let (mut d, mut y, mut ym) = (0u32, false, false);
            for j in 0..lay.stuff_rows() {
                stuff_in.push(d as u128 | (y as u128) << ST_Y | (ym as u128) << ST_YM);
                let flags = lay.stuff_flags(j);
                for t in 0..64 {
                    let p = 64 * (lay.stuff_first + j) + t;
                    let byte = lay.stuff_block_byte(&hashed, j, t);
                    let (mask, endf) = (flags >> t & 1 == 1, flags >> (64 + t) & 1 == 1);
                    let x = y && byte == 0;
                    if ym != x || (endf && byte != 0xFF) {
                        return Err(format!("byte-stuffing rule violated at hashed byte {p}"));
                    }
                    d += (mask ^ x) as u32;
                    ym = mask && byte == 0xFF;
                    y = ym ^ endf;
                }
            }
            if y || ym {
                return Err("unstuffed 0xFF at the end of the entropy-coded segment".into());
            }
            if d as usize != n {
                return Err(format!("stuffing keeps {d} bytes, the stream has {n}"));
            }
        } else {
            let (mut d, mut y_end, mut ym, mut rst_cnt) = (0u32, false, false, 0u32);
            for j in 0..lay.stuff_rows() {
                stuff_in.push(
                    (d as u128)
                        | ((y_end as u128) << ST_Y)
                        | ((ym as u128) << ST_YM)
                        | ((rst_cnt as u128) << ST_RST_CNT),
                );
                let flags = lay.stuff_flags(j);
                for t in 0..64 {
                    let p = 64 * (lay.stuff_first + j) + t;
                    let byte = lay.stuff_block_byte(&hashed, j, t);
                    let (mask, endf) = (flags >> t & 1 == 1, flags >> (64 + t) & 1 == 1);
                    let stuf = ym && mask && byte == 0x00;
                    let rst = ym && mask && byte == 0xD0 + ((rst_cnt & 7) as u8);
                    if ym != (stuf ^ rst) || (endf && byte != 0xFF) || (y_end && byte == 0x00) {
                        return Err(format!("byte-stuffing/restart rule violated at hashed byte {p}"));
                    }
                    let norm = mask && byte != 0xFF && !ym;
                    if norm ^ stuf {
                        d += 1;
                    }
                    if rst {
                        rst_cnt += 1;
                    }
                    y_end = endf;
                    ym = mask && byte == 0xFF;
                }
            }
            if y_end || ym {
                return Err("unstuffed 0xFF at the end of the entropy-coded segment".into());
            }
            if d as usize != n {
                return Err(format!("stuffing keeps {d} bytes, the stream has {n}"));
            }
            if rst_cnt as usize != expected_restarts + (has_trailing_rst as usize) {
                return Err(format!("stuffing saw {rst_cnt} restart markers, expected {}", expected_restarts + (has_trailing_rst as usize)));
            }
        }

        lap("stuffing states");
        // Token side, pass 1 (per MCU): DC differences and token lengths.
        let tables = &lay.tables;
        let comps = &lay.components;
        // Position of the previous block of the same component inside an MCU, or in the
        // previous MCU (`None` before the first block of that component in a restart interval).
        let prev_in_mcu: Vec<Option<usize>> = (0..nb).map(|b| (0..b).rev().find(|&p| comps[p] == comps[b])).collect();
        let last_of: Vec<usize> = (0..3).map(|c| (0..nb).rev().find(|&p| comps[p] == c).unwrap()).collect();
        let pred_of = |m: usize, b: usize| -> i16 {
            match prev_in_mcu[b] {
                Some(p) => decoded.blocks[m * nb + p][0],
                None if m > 0 && !(ri > 0 && m.is_multiple_of(ri)) => {
                    decoded.blocks[(m - 1) * nb + last_of[comps[b]]][0]
                }
                None => 0,
            }
        };
        type Pass1 = (Vec<[i16; 64]>, Vec<(u16, u8)>, u64);
        let pass1: Vec<Pass1> = (0..mcus)
            .into_par_iter()
            .map(|m| -> Result<Pass1, String> {
                let mut diffs = Vec::with_capacity(nb);
                let mut toks = Vec::new();
                let mut bits = 0u64;
                for b in 0..nb {
                    let mut c = decoded.blocks[m * nb + b];
                    c[0] = c[0].wrapping_sub(pred_of(m, b));
                    let t = encode_block(&c, &tables.per_component[comps[b]])?;
                    for (k, tok) in t.iter().enumerate() {
                        if let Some(tok) = tok {
                            toks.push(((64 * b + k) as u16, tok.len));
                            bits += tok.len as u64;
                        }
                    }
                    diffs.push(c);
                }
                Ok((diffs, toks, bits))
            })
            .collect::<Result<_, _>>()?;
        let mut offsets = Vec::with_capacity(mcus + 1);
        let mut restart_ends: Vec<(usize, usize)> = Vec::with_capacity(expected_restarts);
        let mut o = 0u64;
        for (m, p) in pass1.iter().enumerate() {
            if ri > 0 && m > 0 && m.is_multiple_of(ri) {
                let k = m / ri - 1;
                let d_k = rm[k].0;
                let o_end = o as usize;
                let pad_k = (8 - o_end % 8) % 8;
                if o_end + pad_k != 8 * d_k {
                    return Err(format!(
                        "restart {k} at MCU {m}: offset {o_end} + pad {pad_k} != 8 * {d_k}"
                    ));
                }
                if (o_end..8 * d_k)
                    .any(|t| circuits_entropy::witness::stream_bit(stream, t as isize) != 1)
                {
                    return Err(format!("restart {k} padding bit is not 1"));
                }
                restart_ends.push((o_end, d_k));
                o = (8 * d_k) as u64;
            }
            offsets.push(o);
            o += p.2;
        }
        let o_final = o as usize;
        if o_final >= 1 << OFF_BITS {
            return Err("stream too long for 28-bit offsets".into());
        }
        let pad = (8 - o_final % 8) % 8;
        if o_final + pad != 8 * n {
            return Err(format!("final offset {o_final} does not end in the last byte of {n}"));
        }
        if (o_final..8 * n).any(|t| circuits_entropy::witness::stream_bit(stream, t as isize) != 1) {
            return Err("final padding bit is not 1".into());
        }

        lap("token lengths");
        // Stream words.
        let words = lay.stream_words();
        let cur: Vec<u128> = (0..words)
            .into_par_iter()
            .map(|i| {
                stream[(16 * i).min(n)..(16 * i + 16).min(n)]
                    .iter()
                    .enumerate()
                    .fold(0u128, |w, (b, &x)| w | stream_byte(x) << (8 * b))
            })
            .collect();
        // Pass 2 (per MCU): words and token end positions.
        type Pass2 = (u128, Vec<u128>, Vec<u128>, Vec<u32>);
        let pass2: Vec<Pass2> = (0..mcus)
            .into_par_iter()
            .map(|m| {
                let (diffs, toks, _) = &pass1[m];
                let mut state = offsets[m] as u128;
                for c in 0..3 {
                    // The predictor of component c entering MCU m: 0 at interval start, else last DC.
                    let p = if m == 0 || (ri > 0 && m.is_multiple_of(ri)) {
                        0
                    } else {
                        decoded.blocks[(m - 1) * nb + last_of[c]][0]
                    };
                    state |= ((p as i32 as u32 & ((1 << DC_BITS) - 1)) as u128) << st_pred(c);
                }
                let coef: Vec<u128> = diffs.iter().flat_map(coef_words).collect();
                let mut win = vec![0u128; nb * WIN_WORDS];
                let mut ends = Vec::with_capacity(toks.len());
                let mut e = offsets[m] as usize;
                for &(slot, len) in toks {
                    e += len as usize;
                    let (b, k) = (slot as usize / 64, slot as usize % 64);
                    let w = window(&cur, e) as u128;
                    let at = 128 * WIN_WORDS * b + WIN_BITS * k;
                    win[at / 128] |= w << (at % 128);
                    if at % 128 + WIN_BITS > 128 {
                        win[at / 128 + 1] |= w >> (128 - at % 128);
                    }
                    ends.push(e as u32);
                }
                (state, coef, win, ends)
            })
            .collect();

        lap("coefficient and window words");
        let valid: Vec<u128> = (0..words).map(|i| (1u128 << n.saturating_sub(16 * i).min(16)) - 1).collect();
        let mut start = vec![0u128; words];
        let mut tokens = 0;
        for (_, _, _, ends) in &pass2 {
            for &e in ends {
                start[e as usize / 128] |= 1u128 << (e % 128);
            }
            tokens += ends.len();
        }
        let mut restart_fin = Vec::with_capacity(restart_ends.len());
        let mut restart_win = Vec::with_capacity(restart_ends.len());
        for &(o_end, d_k) in &restart_ends {
            let end_bit = 8 * d_k;
            restart_fin.push((o_end as u128) | ((d_k as u128) << RST_FIN_D));
            restart_win.push(window(&cur, end_bit) as u128);
            if o_end % 8 != 0 {
                start[end_bit / 128] |= 1u128 << (end_bit % 128);
                tokens += 1;
            }
        }
        let mut tail_win = if pad > 0 {
            start[8 * n / 128] |= 1u128 << (8 * n % 128);
            tokens += 1;
            window(&cur, 8 * n) as u128
        } else {
            0
        };
        if has_trailing_rst {
            tail_win |= 1u128 << TAIL_DRI_WIN_HAS_TR;
        }

        lap("stream words and flags");
        let (edges, out_blocks) = match &lay.plan.resize {
            None => (Vec::new(), Vec::new()),
            Some(rp) => {
                let coef: Vec<Vec<u128>> = pass2.iter().map(|p| p.1.clone()).collect();
                let r = resize_witness(lay, rp, &decoded.blocks, &coef)?;
                lap("downscale pixel stage");
                r
            }
        };
        let mut state_in = Vec::with_capacity(mcus);
        let mut coef = Vec::with_capacity(mcus);
        let mut win = Vec::with_capacity(mcus);
        for (s, c, w, _) in pass2 {
            state_in.push(s);
            coef.push(c);
            win.push(w);
        }
        Ok(Self {
            hashed,
            h_in,
            digest,
            box_digests,
            stuff_in,
            state_in,
            coef,
            win,
            restart_fin,
            restart_win,
            cur,
            start,
            valid,
            tail_win,
            blocks: decoded.blocks,
            tokens,
            edges,
            out_blocks,
        })
    }

    /// Recompute the downscale's edge words and output blocks from `self.coef` and
    /// `self.blocks` (tests change coefficients in a witness and keep it consistent).
    #[doc(hidden)]
    pub fn refresh_resize(&mut self, lay: &Layout) -> Result<(), String> {
        if let Some(rp) = &lay.plan.resize {
            (self.edges, self.out_blocks) = resize_witness(lay, rp, &self.blocks, &self.coef)?;
        }
        Ok(())
    }

    /// The edit's published coefficient blocks in `lay.plan.published` order (for the
    /// downscale: the output blocks in output scan order).
    pub fn published_blocks(&self, lay: &Layout) -> Vec<[i16; 64]> {
        if lay.plan.resize.is_some() {
            return self.out_blocks.clone();
        }
        let nb = lay.components.len();
        lay.plan.published.iter().map(|p| self.blocks[p.mcu * nb + p.blk]).collect()
    }

    /// Backwards-compatible alias for [`Self::published_blocks`].
    pub fn crop_blocks(&self, lay: &Layout) -> Vec<[i16; 64]> {
        self.published_blocks(lay)
    }
}
