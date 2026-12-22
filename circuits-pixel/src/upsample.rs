//! Bit-exact fancy (triangle-filter) chroma upsampling for one MCU, matching
//! `jpeg_ref::upsample::upsample_h2v1_fancy` and `upsample_h2v2_fancy` (`jdsample.c`).
//!
//! # Neighbour Inputs and Image Borders
//!
//! In baseline JPEG, one MCU contains one `8x8` chroma block per chroma component (`Cb`, `Cr`).
//!
//! ## `h2v1` (4:2:2, `8x8` chroma -> `16x8` upsampled)
//! - Extra neighbour inputs required:
//!   - `left_col: [[BitExpr; 8]; 8]` — rightmost column (`col 7`) of the left neighbour MCU's chroma block (8 bytes).
//!   - `right_col: [[BitExpr; 8]; 8]` — leftmost column (`col 0`) of the right neighbour MCU's chroma block (8 bytes).
//!   - No top, bottom, or corner neighbours are needed.
//! - Image borders:
//!   - Left image border (`mcu_col == 0`): supply `left_col[r] = block[r][0]`. Since
//!     `(3*v + v + 1) >> 2 == v`, this matches `jdsample.c` bit-for-bit.
//!   - Right image border (`mcu_col == mcu_cols - 1`): when the image width is a multiple of 16
//!     (`cw` a multiple of 8), supply `right_col[r] = block[r][7]` (`(3*v + v + 2) >> 2 == v`).
//!     For partial right-edge MCUs with `cw_in_mcu < 8`, `jdsample.c` clamps the neighbour index
//!     to `c_last = cw_in_mcu - 1` (requiring either replicated padding columns `c > c_last` or
//!     a border-masked variant; also note `jinit_upsampler` falls back to plain replication when
//!     the entire image has `downsampled_width <= 2`, i.e., `width <= 4`).
//!
//! ## `h2v2` (4:2:0, `8x8` chroma -> `16x16` upsampled)
//! - Extra neighbour inputs required (forming a complete `10x10` chroma tile with the `8x8` MCU interior):
//!   - `top_row: [[BitExpr; 8]; 8]` — bottom row (`row 7`) of the top neighbour MCU's chroma block.
//!   - `bottom_row: [[BitExpr; 8]; 8]` — top row (`row 0`) of the bottom neighbour MCU's chroma block.
//!   - `left_col: [[BitExpr; 8]; 8]` — rightmost column (`col 7`) of the left neighbour MCU's chroma block.
//!   - `right_col: [[BitExpr; 8]; 8]` — leftmost column (`col 0`) of the right neighbour MCU's chroma block.
//!   - Four corner samples:
//!     - `top_left: [BitExpr; 8]` — `(row 7, col 7)` of the top-left diagonal neighbour MCU.
//!     - `top_right: [BitExpr; 8]` — `(row 7, col 0)` of the top-right diagonal neighbour MCU.
//!     - `bottom_left: [BitExpr; 8]` — `(row 0, col 7)` of the bottom-left diagonal neighbour MCU.
//!     - `bottom_right: [BitExpr; 8]` — `(row 0, col 0)` of the bottom-right diagonal neighbour MCU.
//!
//!   Total halo: `8 + 8 + 8 + 8 + 4 = 36` chroma bytes per chroma component per MCU.
//! - Image borders:
//!   - Replicate the nearest valid boundary sample in each direction (top border copies `row 0`,
//!     bottom border copies `row 7`, left copies `col 0`, right copies `col 7`, and corners copy
//!     the clamped corner). Check: `colsum = 4*v`, `(4*colsum + 8) >> 4 == (16*v + 8) >> 4 == v`
//!     and `(4*colsum + 7) >> 4 == (16*v + 7) >> 4 == v`, matching `jdsample.c` bit-for-bit.
//!   - Same partial-edge caveat as `h2v1` when `width % 16 != 0` or `height % 16 != 0`.

use crate::arith::{BitHeap, add_mod, const_unsigned, shl, zero_extend};
use crate::{BitExpr, CircuitEnv};

/// Halo samples needed for one `8x8` chroma block in `h2v1` (4:2:2) fancy upsampling.
#[derive(Clone, Debug)]
pub struct H2v1Halo {
    /// Column 7 of the left neighbour MCU (`r = 0..8`).
    pub left_col: [[BitExpr; 8]; 8],
    /// Column 0 of the right neighbour MCU (`r = 0..8`).
    pub right_col: [[BitExpr; 8]; 8],
}

/// Halo samples needed for one `8x8` chroma block in `h2v2` (4:2:0) fancy upsampling.
#[derive(Clone, Debug)]
pub struct H2v2Halo {
    /// Row 7 of the top neighbour MCU (`c = 0..8`).
    pub top_row: [[BitExpr; 8]; 8],
    /// Row 0 of the bottom neighbour MCU (`c = 0..8`).
    pub bottom_row: [[BitExpr; 8]; 8],
    /// Column 7 of the left neighbour MCU (`r = 0..8`).
    pub left_col: [[BitExpr; 8]; 8],
    /// Column 0 of the right neighbour MCU (`r = 0..8`).
    pub right_col: [[BitExpr; 8]; 8],
    /// Corner `(row 7, col 7)` of the top-left neighbour MCU.
    pub top_left: [BitExpr; 8],
    /// Corner `(row 7, col 0)` of the top-right neighbour MCU.
    pub top_right: [BitExpr; 8],
    /// Corner `(row 0, col 7)` of the bottom-left neighbour MCU.
    pub bottom_left: [BitExpr; 8],
    /// Corner `(row 0, col 0)` of the bottom-right neighbour MCU.
    pub bottom_right: [BitExpr; 8],
}

/// Fancy `h2v1` upsampling for one `8x8` chroma block -> `16x8` row-major output (`128` bytes).
///
/// Exact integer semantics:
/// - `out[r * 16 + 2*c]     = (3 * center + left  + 1) >> 2`
/// - `out[r * 16 + 2*c + 1] = (3 * center + right + 2) >> 2`
///
/// Optimization: precompute `base = 3 * center + 1` (unsigned 10-bit in `[1, 766]`, only 7 ANDs
/// because `center[0] + 1` and `center[1] + 2*center[0]` simplify with 0 ANDs), then:
/// - `even = (base + left) >> 2`      (10-bit + 8-bit, no constant bias)
/// - `odd  = (base + right + 1) >> 2` (10-bit + 8-bit + 1 at bit 0, avoiding carry doubling).
pub fn upsample_h2v1_mcu(
    env: &mut CircuitEnv<'_>,
    block: &[[BitExpr; 8]; 64],
    halo: &H2v1Halo,
) -> [[BitExpr; 8]; 128] {
    let mut out = [[env.zero(); 8]; 128];
    for r in 0..8 {
        for c in 0..8 {
            let center = &block[r * 8 + c];
            let left = if c == 0 {
                &halo.left_col[r]
            } else {
                &block[r * 8 + (c - 1)]
            };
            let right = if c == 7 {
                &halo.right_col[r]
            } else {
                &block[r * 8 + (c + 1)]
            };

            // base = 3 * center + 1 in [1, 766] (unsigned 10-bit).
            let mut h_base = BitHeap::new(10);
            h_base.add_unsigned_shifted(center, 1);
            h_base.add_unsigned_shifted(center, 0);
            h_base.add_const(1);
            let base = h_base.reduce(env);

            // even = (base + left) >> 2, sum in [1, 1021] (unsigned 10-bit).
            let mut h_even = BitHeap::new(10);
            h_even.add_unsigned_shifted(&base, 0);
            h_even.add_unsigned_shifted(left, 0);
            let even = h_even.reduce_drop_low(env, 2);

            // odd = (base + right + 1) >> 2, sum in [2, 1022] (unsigned 10-bit).
            let mut h_odd = BitHeap::new(10);
            h_odd.add_unsigned_shifted(&base, 0);
            h_odd.add_unsigned_shifted(right, 0);
            h_odd.add_const(1);
            let odd = h_odd.reduce_drop_low(env, 2);

            let dst = r * 16 + 2 * c;
            out[dst] = even.try_into().expect("8-bit even output");
            out[dst + 1] = odd.try_into().expect("8-bit odd output");
        }
    }
    out
}

/// Fancy `h2v2` upsampling for one `8x8` chroma block -> `16x16` row-major output (`256` bytes).
///
/// Exact integer semantics:
/// For each chroma row `r in 0..8`:
/// - Upper row `y = 2*r`:   `near = tile[r+1]`, `far = tile[r]`
/// - Lower row `y = 2*r+1`: `near = tile[r+1]`, `far = tile[r+2]`
///
/// Within each output row, for `c in 0..10` (`tile` columns):
/// - `colsum[c] = 3 * near[c] + far[c]` (unsigned 10-bit in `[0, 1020]`)
///
/// And for each interior chroma column `k in 0..8` (`colsum` index `c = k + 1`):
/// - `out[y * 16 + 2*k]     = (3 * colsum[c] + colsum[c - 1] + 8) >> 4`
/// - `out[y * 16 + 2*k + 1] = (3 * colsum[c] + colsum[c + 1] + 7) >> 4`
///
/// Optimizations:
/// 1. Share `tri[r][c] = 3 * tile[r+1][c]` (unsigned 10-bit in `[0, 765]`) between the upper
///    and lower vertical `colsum`s for all 80 samples (`r in 0..8, c in 0..10`).
/// 2. Share `hbase = 3 * colsum[c] + 7` (unsigned 12-bit in `[7, 3067]`) between the even
///    (`(hbase + left_sum + 1) >> 4`) and odd (`(hbase + right_sum) >> 4`) pixels, eliminating
///    carry doubling from `+7`/`+8` in the horizontal adders.
pub fn upsample_h2v2_mcu(
    env: &mut CircuitEnv<'_>,
    block: &[[BitExpr; 8]; 64],
    halo: &H2v2Halo,
) -> [[BitExpr; 8]; 256] {
    // Assemble 10x10 chroma tile: tile[ty][tx] for ty in 0..10, tx in 0..10.
    // Interior MCU block lives at ty in 1..=8, tx in 1..=8.
    let mut tile = [[[env.zero(); 8]; 10]; 10];
    tile[0][0] = halo.top_left;
    tile[0][9] = halo.top_right;
    tile[9][0] = halo.bottom_left;
    tile[9][9] = halo.bottom_right;
    for c in 0..8 {
        tile[0][c + 1] = halo.top_row[c];
        tile[9][c + 1] = halo.bottom_row[c];
    }
    for r in 0..8 {
        tile[r + 1][0] = halo.left_col[r];
        tile[r + 1][9] = halo.right_col[r];
        for c in 0..8 {
            tile[r + 1][c + 1] = block[r * 8 + c];
        }
    }

    upsample_h2v2_from_tile(env, &tile)
}

/// Fancy `h2v2` upsampling from an already-assembled `10x10` chroma neighbourhood tile
/// (`tile[1..=8][1..=8]` interior, border rows/columns `0` and `9` neighbour context).
pub(crate) fn upsample_h2v2_from_tile(
    env: &mut CircuitEnv<'_>,
    tile: &[[[BitExpr; 8]; 10]; 10],
) -> [[BitExpr; 8]; 256] {
    let mut out = [[env.zero(); 8]; 256];

    for r in 0..8 {
        // Precompute tri[tx] = 3 * tile[r+1][tx] (10-bit unsigned in [0, 765]) once for both rows.
        let mut tri: [Vec<BitExpr>; 10] = std::array::from_fn(|_| Vec::new());
        for tx in 0..10 {
            let mut h = BitHeap::new(10);
            h.add_unsigned_shifted(&tile[r + 1][tx], 1);
            h.add_unsigned_shifted(&tile[r + 1][tx], 0);
            tri[tx] = h.reduce(env);
        }

        // Generate upper row (y = 2*r, far = tile[r]) and lower row (y = 2*r + 1, far = tile[r+2]).
        for (sub, far_ty) in [(0usize, r), (1usize, r + 2)] {
            let y = 2 * r + sub;

            // Compute colsum[tx] = tri[tx] + tile[far_ty][tx] (unsigned 10-bit in [0, 1020]).
            let mut colsum: [Vec<BitExpr>; 10] = std::array::from_fn(|_| Vec::new());
            for tx in 0..10 {
                let mut h = BitHeap::new(10);
                h.add_unsigned_shifted(&tri[tx], 0);
                h.add_unsigned_shifted(&tile[far_ty][tx], 0);
                colsum[tx] = h.reduce(env);
            }

            // Compute 16 output pixels from colsum[0..10].
            for k in 0..8 {
                let c = k + 1;
                // hbase = 3 * colsum[c] + 7 (unsigned 12-bit in [7, 3067]).
                let mut h_base = BitHeap::new(12);
                h_base.add_unsigned_shifted(&colsum[c], 1);
                h_base.add_unsigned_shifted(&colsum[c], 0);
                h_base.add_const(7);
                let hbase = h_base.reduce(env);

                // even = (hbase + colsum[c - 1] + 1) >> 4, sum in [8, 4088] (unsigned 12-bit).
                let mut h_even = BitHeap::new(12);
                h_even.add_unsigned_shifted(&hbase, 0);
                h_even.add_unsigned_shifted(&colsum[c - 1], 0);
                h_even.add_const(1);
                let even = h_even.reduce_drop_low(env, 4);

                // odd = (hbase + colsum[c + 1]) >> 4, sum in [7, 4087] (unsigned 12-bit).
                let mut h_odd = BitHeap::new(12);
                h_odd.add_unsigned_shifted(&hbase, 0);
                h_odd.add_unsigned_shifted(&colsum[c + 1], 0);
                let odd = h_odd.reduce_drop_low(env, 4);

                let dst = y * 16 + 2 * k;
                out[dst] = even.try_into().expect("8-bit even output");
                out[dst + 1] = odd.try_into().expect("8-bit odd output");
            }
        }
    }

    out
}

/// Naive ripple-carry `h2v1` upsampling baseline (no sharing, separate adders) for benchmark comparison.
pub fn upsample_h2v1_mcu_naive(
    env: &mut CircuitEnv<'_>,
    block: &[[BitExpr; 8]; 64],
    halo: &H2v1Halo,
) -> [[BitExpr; 8]; 128] {
    let mut out = [[env.zero(); 8]; 128];
    let one10 = const_unsigned(env, 1, 10);
    let two10 = const_unsigned(env, 2, 10);
    for r in 0..8 {
        for c in 0..8 {
            let center = &block[r * 8 + c];
            let left = if c == 0 {
                &halo.left_col[r]
            } else {
                &block[r * 8 + (c - 1)]
            };
            let right = if c == 7 {
                &halo.right_col[r]
            } else {
                &block[r * 8 + (c + 1)]
            };
            let c10 = zero_extend(env, center, 10);
            let c2_10 = zero_extend(env, &shl(env, center, 1), 10);
            let c3 = add_mod(env, &c2_10, &c10);
            let l10 = zero_extend(env, left, 10);
            let r10 = zero_extend(env, right, 10);

            let e1 = add_mod(env, &c3, &l10);
            let e2 = add_mod(env, &e1, &one10);
            let o1 = add_mod(env, &c3, &r10);
            let o2 = add_mod(env, &o1, &two10);

            let dst = r * 16 + 2 * c;
            out[dst] = e2[2..10].try_into().unwrap();
            out[dst + 1] = o2[2..10].try_into().unwrap();
        }
    }
    out
}

/// Naive ripple-carry `h2v2` upsampling baseline (no `tri` or `hbase` sharing) for benchmark comparison.
pub fn upsample_h2v2_mcu_naive(
    env: &mut CircuitEnv<'_>,
    block: &[[BitExpr; 8]; 64],
    halo: &H2v2Halo,
) -> [[BitExpr; 8]; 256] {
    let mut tile = [[[env.zero(); 8]; 10]; 10];
    tile[0][0] = halo.top_left;
    tile[0][9] = halo.top_right;
    tile[9][0] = halo.bottom_left;
    tile[9][9] = halo.bottom_right;
    for c in 0..8 {
        tile[0][c + 1] = halo.top_row[c];
        tile[9][c + 1] = halo.bottom_row[c];
    }
    for r in 0..8 {
        tile[r + 1][0] = halo.left_col[r];
        tile[r + 1][9] = halo.right_col[r];
        for c in 0..8 {
            tile[r + 1][c + 1] = block[r * 8 + c];
        }
    }
    let seven12 = const_unsigned(env, 7, 12);
    let eight12 = const_unsigned(env, 8, 12);
    let mut out = [[env.zero(); 8]; 256];
    for r in 0..8 {
        for (sub, far_ty) in [(0usize, r), (1usize, r + 2)] {
            let y = 2 * r + sub;
            let mut colsum: [Vec<BitExpr>; 10] = std::array::from_fn(|_| Vec::new());
            for tx in 0..10 {
                let n10 = zero_extend(env, &tile[r + 1][tx], 10);
                let n2_10 = zero_extend(env, &shl(env, &tile[r + 1][tx], 1), 10);
                let f10 = zero_extend(env, &tile[far_ty][tx], 10);
                let t = add_mod(env, &n2_10, &n10);
                colsum[tx] = add_mod(env, &t, &f10);
            }
            for k in 0..8 {
                let c = k + 1;
                let cs12 = zero_extend(env, &colsum[c], 12);
                let cs2_12 = zero_extend(env, &shl(env, &colsum[c], 1), 12);
                let cs3 = add_mod(env, &cs2_12, &cs12);
                let l12 = zero_extend(env, &colsum[c - 1], 12);
                let r12 = zero_extend(env, &colsum[c + 1], 12);
                let e_pre = add_mod(env, &cs3, &l12);
                let e = add_mod(env, &e_pre, &eight12);
                let o_pre = add_mod(env, &cs3, &r12);
                let o = add_mod(env, &o_pre, &seven12);
                let dst = y * 16 + 2 * k;
                out[dst] = e[4..12].try_into().unwrap();
                out[dst + 1] = o[4..12].try_into().unwrap();
            }
        }
    }
    out
}
