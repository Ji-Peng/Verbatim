//! Gate circuits of the downscale-by-2 edit of a 4:2:0, 4:2:2 or 4:4:4 JPEG, with 128-bit word
//! interfaces for wiring into a union circuit, and their native evaluations on words.
//!
//! The pixel stage of one source MCU and the per-block encode stage are split into compact gates:
//!
//! 1. [`dequant_idct_gate`] (one row per source block; six types for 4:2:0, one per block position
//!    of the MCU, since the quantization table is a per-file constant and the absolute DC sits at
//!    the block's position in the MCU's `dc_out` word):
//!    - inputs: the block's six coefficient words in the entropy circuit's layout (zig-zag
//!      sign-magnitude, slot 0 holds the DC *difference* and is ignored), and the MCU's
//!      `dc_out` word (12-bit two's-complement absolute DC of block `b` at bits `12 b ..`);
//!    - range check: every dequantized value `coefficient * Q` must satisfy
//!      `|value| <= DQ_MAX = 2047`, checked as a constant bound on the coefficient's magnitude
//!      (`|c| <= floor(2047 / Q)`), one assertion per gate;
//!    - the dequantized values modulo `2^12` (exact given the check) feed the 12-bit `islow`
//!      IDCT;
//!    - outputs: four pixel words (64 samples, row-major, byte `8 r + c`); chroma types also
//!      output four edge words (see [`EDGE_WORDS`]).
//! 2. [`pixel_gate`] (one row per complete source MCU): fancy `h2v2` upsampling of Cb and Cr with
//!    their neighbour samples, YCbCr -> RGB for 256 pixels, 2x2 RGB box filter
//!    `(a + b + c + d + 2) >> 2` per channel, RGB -> YCbCr for the 8x8 tile, and local `h2v2`
//!    chroma downsampling; output: 6 words (`4` words of 8x8 Y, `1` word of 4x4 Cb, `1` word of
//!    4x4 Cr). [`pixel_edge_gate`] handles partial source MCUs and odd-width rightmost source MCUs
//!    with edge replication, outputting 2 additional words of right-edge-replicated 4x4 Cb/Cr.
//!    For a 4:4:4 source, [`pixel_444_gate`] and [`pixel_444_edge_gate`] take a 2x2 group of
//!    source MCUs (16x16 pixels, twelve IDCT blocks, no upsampling) and have the same outputs.
//! 3. [`fdct_quant_y_gate`] (one row per output luma block): `islow` FDCT and constant-table
//!    quantization check against one 6-word output block (optionally supporting a 1-bit `is_dummy`
//!    selector that enforces `DC = prev_dc, AC = 0` for dummy luma blocks on partial output MCUs).
//! 4. [`fdct_quant_c_gate`] (one row per output chroma block): assembles four 4x4 chroma quadrants
//!    into an 8x8 block (optionally supporting a 1-bit `has_bottom` selector that replicates row 3
//!    of the top quadrants into rows `4..8` on bottom-edge output MCUs), followed by `islow` FDCT
//!    and constant-table quantization check.
//!
//! Edge words of a chroma block (each holds one line of 8 samples at bytes `0..8` and one
//! corner sample at byte 8): `[row 0 | (0,0)]`, `[row 7 | (7,7)]`, `[col 0 | (7,0)]`,
//! `[col 7 | (0,7)]`. Every neighbour sample a block's upsampling reads, including the
//! replicated samples at the image border, is then the line or corner field of some block's
//! edge word, always at the same position (see [`halo_sources`]).

use flock_core::circuit::boolean::{
    BooleanCircuit, CircuitBuilder, ColumnRole, ColumnSchema, ColumnVisitor, LoweringMode,
};
use jpeg_ref::colour::YccRgbTables;
use jpeg_ref::encode_colour::RgbYccTables;
use jpeg_ref::fdct::fdct_and_quantize;
use jpeg_ref::idct::{ZIGZAG_TO_NATURAL, idct_4x4, idct_islow};
use jpeg_ref::resize::{upsample_h2v2_tile, upsample_h2v2_tile_clamped};

use crate::arith::{BitHeap, bits_needed_signed, bits_needed_unsigned, csd};
use crate::colour::ycbcr_to_rgb;
use crate::encode_colour::rgb_to_ycbcr;
use crate::fdct::fdct_block;
use crate::idct::idct_block_bounded;
use crate::idct4x4::idct_4x4_block_bounded;
use crate::quant::{COEF_BITS_PER_BLOCK, coef_bit, ge_unsigned_const, quantize_block_const_err};
use crate::upsample::{H2v2Halo, upsample_h2v2_from_tile, upsample_h2v2_mcu};
use crate::{BitExpr, CircuitEnv};

/// Coefficient words of one block (the entropy circuit's layout).
pub const COEF_WORDS: usize = 6;
/// Bits of one absolute DC field in an MCU's `dc_out` word.
pub const DC_BITS: usize = 12;
/// Signed width of the IDCT's input (a dequantized coefficient).
pub const DQ_BITS: usize = 12;
/// Largest dequantized magnitude the statement accepts: `|coefficient * Q| <= DQ_MAX`.
pub const DQ_MAX: u32 = (1 << (DQ_BITS - 1)) - 1;
/// Words of one 8x8 block of 8-bit samples.
pub const PIX_WORDS: usize = 4;
/// Edge words of one chroma block.
pub const EDGE_WORDS: usize = 4;
/// Words of one 4x4 half-scale sample tile (16 bytes, row-major).
pub const TILE_4X4_WORDS: usize = 1;
/// Words of one 4x4 downsampled chroma quadrant (16 bytes, row-major).
pub const CHROMA_QUAD_WORDS: usize = 1;
/// Output words of [`pixel_gate`]: 8x8 Y (`4` words), 4x4 Cb (`1` word), 4x4 Cr (`1` word).
pub const PIXEL_OUT_WORDS: usize = PIX_WORDS + 2 * CHROMA_QUAD_WORDS;
/// Output words of [`pixel_edge_gate`]: [`PIXEL_OUT_WORDS`] plus right-edge-replicated 4x4 Cb and Cr.
pub const PIXEL_EDGE_OUT_WORDS: usize = PIXEL_OUT_WORDS + 2 * CHROMA_QUAD_WORDS;
/// Input words of [`dequant_idct_gate`].
pub const DQ_IN_WORDS: usize = COEF_WORDS + 1;
/// Input words of [`pixel_gate`]: four luma blocks, then per chroma component its block and
/// eight halo words `[top, bottom, left, right, top-left, top-right, bottom-left,
/// bottom-right]`.
pub const PIXEL_IN_WORDS: usize = 4 * PIX_WORDS + 2 * (PIX_WORDS + 8);
/// Input words of [`pixel_edge_gate`]: [`PIXEL_IN_WORDS`] plus one public shape-selector word.
pub const PIXEL_EDGE_IN_WORDS: usize = PIXEL_IN_WORDS + 1;
/// Input words of [`fdct_quant_y_gate`] without dummy-block mode: 8x8 Y (`4` words) plus output
/// coefficient words (`6` words).
pub const FDCT_Y_IN_WORDS: usize = PIX_WORDS + COEF_WORDS;
/// Input words of [`fdct_quant_y_gate`] with dummy-block mode: [`FDCT_Y_IN_WORDS`] plus one
/// 1-bit `is_dummy` selector word.
pub const FDCT_Y_DUMMY_IN_WORDS: usize = FDCT_Y_IN_WORDS + 1;
/// Input words of [`fdct_quant_c_gate`] without bottom-edge mode: four 4x4 chroma quadrants
/// `[Q00, Q01, Q10, Q11]` plus output coefficient words (`6` words).
pub const FDCT_C_IN_WORDS: usize = 4 * CHROMA_QUAD_WORDS + COEF_WORDS;
/// Input words of [`fdct_quant_c_gate`] with bottom-edge mode: [`FDCT_C_IN_WORDS`] plus one
/// 1-bit `has_bottom` selector word.
pub const FDCT_C_EDGE_IN_WORDS: usize = FDCT_C_IN_WORDS + 1;
/// Input words of [`fdct_quant_c_422_gate`] without bottom-edge mode: eight 4x2 chroma
/// half-quadrant words `[Q00_t, Q00_b, Q01_t, Q01_b, Q10_t, Q10_b, Q11_t, Q11_b]` plus output
/// coefficient words (`6` words).
pub const FDCT_C_422_IN_WORDS: usize = 8 + COEF_WORDS;
/// Input words of [`fdct_quant_c_422_gate`] with bottom-edge mode: [`FDCT_C_422_IN_WORDS`] plus
/// one 1-bit `has_bottom` selector word.
pub const FDCT_C_422_EDGE_IN_WORDS: usize = FDCT_C_422_IN_WORDS + 1;
/// Input words of [`fdct_quant_4tile_gate`] in [`FourTileMode::Plain`]: four 4x4 tile words
/// `[T00, T01, T10, T11]` plus six output coefficient words.
pub const FDCT_4TILE_IN_WORDS: usize = 4 * TILE_4X4_WORDS + COEF_WORDS;
/// Input words of [`fdct_quant_4tile_gate`] with a mode/selector word.
pub const FDCT_4TILE_MODE_IN_WORDS: usize = FDCT_4TILE_IN_WORDS + 1;

/// Edge and dummy-block handling mode for [`fdct_quant_4tile_gate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FourTileMode {
    /// Complete 8x8 block assembled from four 4x4 tiles `[T00, T01, T10, T11]` (`10` input words).
    Plain,
    /// Complete valid 8x8 blocks plus optional dummy luma blocks (`11` input words; `in_10` is a
    /// 1-bit `is_dummy` selector with upper bits `1..128` asserted zero).
    DummyOnly,
    /// Optional bottom-half replication (`11` input words; `in_10` is a 1-bit `has_bottom`
    /// selector with upper bits `1..128` asserted zero, replicating row 3 of `T00`/`T01` into
    /// rows `4..8` when `has_bottom == 0`).
    BottomHalfOnly,
    /// Arbitrary partial `(vw, vh)` in `1..=8` edge replication matching `expand_edges` (`11`
    /// input words; `in_10` packed via [`four_tile_edge_mode`]).
    Edge { allow_dummy: bool },
}

impl FourTileMode {
    pub const fn in_words(self) -> usize {
        match self {
            Self::Plain => FDCT_4TILE_IN_WORDS,
            Self::DummyOnly | Self::BottomHalfOnly | Self::Edge { .. } => FDCT_4TILE_MODE_IN_WORDS,
        }
    }
}

/// Pack valid block dimensions `(vw, vh)` (`1..=8`) and `is_dummy` into the public selector word
/// of [`fdct_quant_4tile_gate`] in [`FourTileMode::Edge`]:
/// - bits `0..7`: thermometer `(1 << (vw - 1)) - 1` (`bit i` iff `vw >= i + 2`),
/// - bits `7..14`: thermometer `(1 << (vh - 1)) - 1` (`bit 7 + i` iff `vh >= i + 2`),
/// - bit `14`: `is_dummy` (requires `vw == 1 && vh == 1` when set).
pub const fn four_tile_edge_mode(vw: usize, vh: usize, is_dummy: bool) -> u128 {
    assert!(vw >= 1 && vw <= 8 && vh >= 1 && vh <= 8);
    assert!(!is_dummy || (vw == 1 && vh == 1));
    let kx = (1u128 << (vw - 1)) - 1;
    let ky = (1u128 << (vh - 1)) - 1;
    kx | (ky << 7) | ((is_dummy as u128) << 14)
}

/// Unpack and validate [`four_tile_edge_mode`].
pub fn unpack_four_tile_edge_mode(mode: u128, allow_dummy: bool) -> Result<(usize, usize, bool), String> {
    if mode >> 15 != 0 {
        return Err(format!("invalid 4-tile edge mode {mode:#x}: upper bits nonzero"));
    }
    let kx = (mode & 0x7f) as u8;
    let ky = ((mode >> 7) & 0x7f) as u8;
    if (kx & (kx + 1)) != 0 || (ky & (ky + 1)) != 0 {
        return Err(format!("invalid 4-tile edge mode {mode:#x}: non-thermometer mask"));
    }
    let vw = 1 + kx.count_ones() as usize;
    let vh = 1 + ky.count_ones() as usize;
    let is_dummy = (mode >> 14) & 1 != 0;
    if is_dummy && !allow_dummy {
        return Err(format!("invalid 4-tile edge mode {mode:#x}: dummy bit set when disallowed"));
    }
    if is_dummy && (vw != 1 || vh != 1) {
        return Err(format!("invalid 4-tile edge mode {mode:#x}: dummy requires vw=1, vh=1"));
    }
    Ok((vw, vh, is_dummy))
}

/// Pack valid chroma dimensions `(cw_mcu, ch_mcu)` (`1..=8`) and `replicate` (`downsampled_width <= 2`)
/// into the public selector word of [`pixel_edge_gate`]:
/// - bits `0..7`: thermometer `(1 << (cw_mcu - 1)) - 1` (`bit i` iff `cw_mcu >= i + 2`),
/// - bits `7..14`: thermometer `(1 << (ch_mcu - 1)) - 1` (`bit 7 + i` iff `ch_mcu >= i + 2`),
/// - bit `14`: `replicate` (only allowed when `cw_mcu <= 2`).
pub const fn pixel_edge_mode(cw_mcu: usize, ch_mcu: usize, replicate: bool) -> u128 {
    assert!(cw_mcu >= 1 && cw_mcu <= 8 && ch_mcu >= 1 && ch_mcu <= 8);
    assert!(!replicate || cw_mcu <= 2);
    let kx = (1u128 << (cw_mcu - 1)) - 1;
    let ky = (1u128 << (ch_mcu - 1)) - 1;
    kx | (ky << 7) | ((replicate as u128) << 14)
}

/// Unpack and validate [`pixel_edge_mode`].
pub fn unpack_pixel_edge_mode(mode: u128) -> Result<(usize, usize, bool), String> {
    if mode >> 15 != 0 {
        return Err(format!("invalid pixel-edge mode {mode:#x}: upper bits nonzero"));
    }
    let kx = (mode & 0x7f) as u8;
    let ky = ((mode >> 7) & 0x7f) as u8;
    if (kx & (kx + 1)) != 0 || (ky & (ky + 1)) != 0 {
        return Err(format!("invalid pixel-edge mode {mode:#x}: non-thermometer mask"));
    }
    let cw_mcu = 1 + kx.count_ones() as usize;
    let ch_mcu = 1 + ky.count_ones() as usize;
    let replicate = (mode >> 14) & 1 != 0;
    if replicate && cw_mcu > 2 {
        return Err(format!("invalid pixel-edge mode {mode:#x}: replicate with cw_mcu={cw_mcu}"));
    }
    Ok((cw_mcu, ch_mcu, replicate))
}

/// Edge word index: row 0 with corner `(0, 0)`.
pub const EDGE_R0: usize = 0;
/// Edge word index: row 7 with corner `(7, 7)`.
pub const EDGE_R7: usize = 1;
/// Edge word index: column 0 with corner `(7, 0)`.
pub const EDGE_C0: usize = 2;
/// Edge word index: column 7 with corner `(0, 7)`.
pub const EDGE_C7: usize = 3;

// ---------------------------------------------------------------------------
// Word-interface compilation
// ---------------------------------------------------------------------------

struct WordSchema {
    in_words: usize,
    n_witness: usize,
    out_words: usize,
}

struct WordCols<T> {
    inputs: Vec<T>,
    witness: Vec<T>,
    outputs: Vec<T>,
}

impl ColumnSchema for WordSchema {
    type Cols<T> = WordCols<T>;

    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> WordCols<V::Value> {
        let mut inputs = Vec::with_capacity(128 * self.in_words);
        for w in 0..self.in_words {
            inputs.extend(v.word_aligned::<128>(&format!("in_{w}"), ColumnRole::Input, 128));
        }
        let witness = if self.n_witness > 0 { v.bits("wit", ColumnRole::Witness, self.n_witness, 1) } else { Vec::new() };
        let mut outputs = Vec::with_capacity(128 * self.out_words);
        for w in 0..self.out_words {
            outputs.extend(v.word_aligned::<128>(&format!("out_{w}"), ColumnRole::Output, 128));
        }
        WordCols { inputs, witness, outputs }
    }
}

/// A compiled circuit with 128-bit word inputs `in_0..` and outputs `out_0..`.
#[derive(Clone)]
pub struct WordCircuit {
    pub circuit: BooleanCircuit,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    /// Authored AND gates.
    pub ands: usize,
    /// Assertion rows (each lowers to one more AND and two more committed bits).
    pub assertions: usize,
    /// Linear materializations inside the circuit (cascade breaks).
    pub materialized: usize,
}

impl WordCircuit {
    /// Bits a row of the identity-`C` lowered relation uses.
    pub fn useful_bits(&self) -> usize {
        self.circuit.lower(LoweringMode::RequireIdentityC).expect("identity-C lowering").layout().useful_bits()
    }
}

/// Compile `build` over `in_words` input words in a single tape-recording pass;
/// its result (at most `128 out_words` bits) is zero-padded to whole words.
pub fn compile_words<F>(in_words: usize, out_words: usize, build: F) -> WordCircuit
where
    F: Fn(&mut CircuitEnv<'_>, &[BitExpr]) -> Vec<BitExpr>,
{
    let mut env = CircuitEnv::new_tape(128 * in_words * 8);
    let ins: Vec<BitExpr> = (0..128 * in_words)
        .map(|_| env.fresh_tape_input())
        .collect();
    let outs = build(&mut env, &ins);
    assert!(
        outs.len() <= 128 * out_words,
        "{} output bits exceed {out_words} words",
        outs.len()
    );
    let (tape, _, n_witness, ands, mats, cons, _) = env.into_tape_state();
    replay_word_tape(in_words, out_words, n_witness, ands, mats, cons, &tape, &outs)
}

fn replay_word_tape(
    in_words: usize,
    out_words: usize,
    n_witness: usize,
    ands: usize,
    mats: usize,
    cons: usize,
    tape: &crate::TapeBuf,
    outs: &[BitExpr],
) -> WordCircuit {
    use flock_core::circuit::boolean::LinearExpr;
    use crate::{BitKind, TapeAssert, TapeOp};

    let schema = WordSchema {
        in_words,
        n_witness,
        out_words,
    };
    let compiled = CircuitBuilder::compile_gate(schema, |builder, cols| {
        let extra_exprs = tape.ops.len().saturating_sub(cols.inputs.len()) + 16;
        let extra_rows = n_witness + cols.outputs.len() + tape.asserts.len();
        builder.reserve_exact(extra_exprs, extra_rows);

        let one: LinearExpr = builder.one().into();
        let mut exprs: Vec<LinearExpr> = Vec::with_capacity(tape.ops.len());
        for &op in &tape.ops {
            let e = match op {
                TapeOp::Input(idx) => cols.inputs[idx as usize].into(),
                TapeOp::Not(a) => builder.xor2(one, exprs[a as usize]),
                TapeOp::Xor2(a, b) => builder.xor2(exprs[a as usize], exprs[b as usize]),
                TapeOp::Xor3(a, b, c) => {
                    builder.xor3(exprs[a as usize], exprs[b as usize], exprs[c as usize])
                }
                TapeOp::XorMany { start, len } => {
                    let s = start as usize;
                    builder.xor(
                        tape.xor_terms[s..s + len as usize]
                            .iter()
                            .map(|&t| exprs[t as usize]),
                    )
                }
                TapeOp::And { wit, a, b } => {
                    let v = cols.witness[wit as usize];
                    builder.define_and(v, exprs[a as usize], exprs[b as usize]);
                    v.into()
                }
                TapeOp::Mat { wit, a } => {
                    let v = cols.witness[wit as usize];
                    builder.define_linear(v, exprs[a as usize]);
                    v.into()
                }
            };
            exprs.push(e);
        }
        for &asrt in &tape.asserts {
            match asrt {
                TapeAssert::Zero(u32::MAX) => {
                    builder.assert_zero(one);
                }
                TapeAssert::Zero(a) => {
                    builder.assert_zero(exprs[a as usize]);
                }
                TapeAssert::ZeroProd(a, b) => {
                    builder.assert_zero_product(exprs[a as usize], exprs[b as usize]);
                }
            }
        }
        let mut first_out: Vec<Option<flock_core::circuit::boolean::Var>> =
            vec![None; tape.ops.len()];
        for (i, &o) in cols.outputs.iter().enumerate() {
            match outs.get(i) {
                Some(&b) => match b.kind {
                    BitKind::Const(false) => builder.define_linear(o, builder.zero()),
                    BitKind::Const(true) => builder.define_linear(o, one),
                    BitKind::Tape(t) => {
                        if let Some(prev) = first_out[t as usize] {
                            builder.define_linear(o, prev);
                        } else {
                            builder.define_linear(o, exprs[t as usize]);
                            first_out[t as usize] = Some(o);
                        }
                    }
                    _ => unreachable!(),
                },
                None => builder.define_linear(o, builder.zero()),
            }
        }
    });
    WordCircuit {
        circuit: compiled.into_circuit(),
        inputs: (0..in_words).map(|w| format!("in_{w}")).collect(),
        outputs: (0..out_words).map(|w| format!("out_{w}")).collect(),
        ands,
        assertions: cons,
        materialized: mats,
    }
}

fn byte_at(inp: &[BitExpr], word: usize, byte: usize) -> [BitExpr; 8] {
    std::array::from_fn(|u| inp[128 * word + 8 * byte + u])
}

/// Support-estimate threshold for materializing dequantized coefficients before IDCT Pass 1.
///
/// Dequantized bits have small XOR supports (`<= 20`) and are absorbed by IDCT Pass 1 before
/// the Pass-1 -> Pass-2 workspace barrier, so skipping these materializations trims dense
/// witness columns with a modest R1CS nonzero increase.
pub const DEQUANT_MAT_THRESHOLD: u32 = 32;

/// Support-estimate threshold for materializing upsampled chroma bytes before `ycbcr_to_rgb`.
///
/// Higher thresholds save committed witness columns in `pixel_gate` at the cost of wider
/// XOR supports entering the four constant multiplies inside `ycbcr_to_rgb`.
pub const PIXEL_UPSAMPLE_MAT_THRESHOLD: u32 = 24;

/// Support-estimate threshold for materializing non-sign FDCT output bits before quantization.
///
/// Each non-sign FDCT output bit enters `quantize_block_const_err` with low fanout, whereas the
/// sign bit fans out across all 14 bits of the conditional negation and is guarded separately by
/// [`FDCT_OUT_SIGN_MAT_THRESHOLD`].
pub const FDCT_OUT_MAT_THRESHOLD: u32 = 4096;

/// Support-estimate threshold for materializing the high-fanout FDCT sign bit before quantization.
pub const FDCT_OUT_SIGN_MAT_THRESHOLD: u32 = 128;

fn break_byte_cascade_with(env: &mut CircuitEnv<'_>, bytes: &mut [[BitExpr; 8]], threshold: u32) {
    for b in bytes.iter_mut() {
        env.materialize_if_heavy(b, threshold);
    }
}

fn break_byte_cascade(env: &mut CircuitEnv<'_>, bytes: &mut [[BitExpr; 8]]) {
    break_byte_cascade_with(env, bytes, 4);
}

fn materialize_fdct_coeff(env: &mut CircuitEnv<'_>, coeff: &mut [BitExpr]) {
    if let Some((sign, mag_bits)) = coeff.split_last_mut() {
        env.materialize_if_heavy(mag_bits, FDCT_OUT_MAT_THRESHOLD);
        env.materialize_if_heavy(std::slice::from_mut(sign), FDCT_OUT_SIGN_MAT_THRESHOLD);
    }
}

// ---------------------------------------------------------------------------
// Dequantization with the range check, and the IDCT
// ---------------------------------------------------------------------------

/// `v = (-1)^s * m * q` in exact minimal two's-complement width for an AC magnitude `m`
/// range-checked to `0 <= m <= min(1023, floor(DQ_MAX / q))` and constant `q in 1..=255`.
///
/// Exploits three exact-spec reductions:
/// - `mag` is truncated to `active = ceil(log2(bound + 1))` bits (higher bits are asserted zero
///   by `ac_range_err`).
/// - Trailing zeros `tz = q.trailing_zeros()` are emitted directly as compile-time zero bits.
/// - Power-of-two `q = 2^tz` uses the ripple two's-complement `(m ^ s) + s` (`active` ANDs,
///   support estimate `<= 3` on every bit so no materialization is triggered).
fn sign_mag_times_const(env: &mut CircuitEnv<'_>, sign: BitExpr, mag: &[BitExpr], q: u16) -> (Vec<BitExpr>, i128) {
    let bound = (DQ_MAX / q as u32).min(1023);
    let active = bits_needed_unsigned(bound as u128).min(mag.len());
    let max_v = (bound * q as u32) as i128;
    let w = bits_needed_signed(-max_v, max_v);
    let tz = q.trailing_zeros() as usize;
    let q_odd = q >> tz;
    let w_hi = w - tz;

    if q_odd == 1 {
        debug_assert_eq!(w_hi, active + 1);
        let mut out = Vec::with_capacity(w);
        out.resize(tz, env.zero());
        out.push(mag[0]);
        let nm0 = env.not(mag[0]);
        let mut carry = env.and(nm0, sign);
        for &mi in &mag[1..active] {
            let flipped = env.xor2(mi, sign);
            out.push(env.xor2(flipped, carry));
            let nmi = env.not(mi);
            carry = env.and(nmi, carry);
        }
        out.push(env.xor2(sign, carry));
        return (out, max_v);
    }

    let flipped: Vec<BitExpr> = mag[..active].iter().map(|&b| env.xor2(b, sign)).collect();
    let mut heap = BitHeap::new(w_hi);
    heap.add_unsigned_const_mul(env, &flipped, q_odd as i64);
    let corr = (((1u64 << active) - 1) * q_odd as u64) & ((1u64 << w_hi) - 1);
    let nsign = env.not(sign);
    for b in 0..w_hi {
        if corr >> b & 1 == 1 {
            // -s 2^b = (~s - 1) 2^b
            heap.push_bit(b, nsign);
            heap.add_const(-(1i128 << b));
        }
    }
    let hi = heap.reduce(env);
    let mut out = Vec::with_capacity(w);
    out.resize(tz, env.zero());
    out.extend(hi);
    (out, max_v)
}

/// `dc * q` in exact minimal two's-complement width for a 12-bit signed `dc` range-checked to
/// `|dc| <= floor(DQ_MAX / q)` and constant `q in 1..=255`.
fn twos_times_const(env: &mut CircuitEnv<'_>, dc: &[BitExpr], q: u16) -> (Vec<BitExpr>, i128) {
    let bound = (DQ_MAX / q as u32) as i128;
    let dc_active = bits_needed_signed(-bound, bound).min(dc.len());
    let max_v = bound * q as i128;
    let w = bits_needed_signed(-max_v, max_v);
    let tz = q.trailing_zeros() as usize;
    let q_odd = q >> tz;
    let w_hi = w - tz;

    if q_odd == 1 {
        let mut out = Vec::with_capacity(w);
        out.resize(tz, env.zero());
        out.extend_from_slice(&dc[..w_hi]);
        return (out, max_v);
    }
    let mut heap = BitHeap::new(w_hi);
    for (shift, sgn) in csd(q_odd as i64) {
        if sgn > 0 {
            heap.add_signed_shifted(env, &dc[..dc_active], shift);
        } else {
            heap.sub_signed_shifted(env, &dc[..dc_active], shift);
        }
    }
    let hi = heap.reduce(env);
    let mut out = Vec::with_capacity(w);
    out.resize(tz, env.zero());
    out.extend(hi);
    (out, max_v)
}

/// The range check of one AC entry: `1` iff `mag > floor(DQ_MAX / q)`.
fn ac_range_err(env: &mut CircuitEnv<'_>, mag: &[BitExpr], q: u16) -> Option<BitExpr> {
    let bound = (DQ_MAX / q as u32) as u64;
    (bound + 1 < 1 << mag.len()).then(|| ge_unsigned_const(env, mag, bound + 1))
}

/// The range check of the DC entry: `1` iff `|dc| > floor(DQ_MAX / q)` (`dc` two's complement).
fn dc_range_err(env: &mut CircuitEnv<'_>, dc: &[BitExpr], q: u16) -> BitExpr {
    let bound = (DQ_MAX / q as u32) as u64;
    // u = dc + 2^11 is unsigned; the accepted range is [2^11 - bound, 2^11 + bound].
    let mut u = dc.to_vec();
    u[DC_BITS - 1] = env.not(dc[DC_BITS - 1]);
    let half = 1u64 << (DC_BITS - 1);
    let in_low = ge_unsigned_const(env, &u, half - bound);
    let below = env.not(in_low);
    if half + bound + 1 < 1 << DC_BITS {
        let above = ge_unsigned_const(env, &u, half + bound + 1);
        env.or(below, above)
    } else {
        below
    }
}

/// The 64 dequantized values (natural order, minimal two's-complement width per entry) of a
/// block given its coefficient bits (`coef`, entropy layout; slot 0 ignored) and its absolute DC
/// (`dc`), their per-entry magnitude bounds `max_in`, and the range-check error bits.
fn dequantize(
    env: &mut CircuitEnv<'_>,
    coef: &[BitExpr],
    dc: &[BitExpr],
    q: &[u16; 64],
) -> ([Vec<BitExpr>; 64], [i128; 64], Vec<BitExpr>) {
    let mut out: [Vec<BitExpr>; 64] = std::array::from_fn(|_| Vec::new());
    let mut max_in = [0i128; 64];
    let mut errs = Vec::new();
    for z in 0..64 {
        assert!((1..=255).contains(&q[z]), "an 8-bit quantization entry");
        let (mut v, mv) = if z == 0 {
            errs.push(dc_range_err(env, dc, q[0]));
            twos_times_const(env, dc, q[0])
        } else {
            let at = coef_bit(z);
            let (sign, mag) = (coef[at], &coef[at + 1..at + 11]);
            errs.extend(ac_range_err(env, mag, q[z]));
            sign_mag_times_const(env, sign, mag, q[z])
        };
        env.materialize_if_heavy(&mut v, DEQUANT_MAT_THRESHOLD);
        let nat = ZIGZAG_TO_NATURAL[z];
        out[nat] = v;
        max_in[nat] = mv;
    }
    (out, max_in, errs)
}

/// The edge words of a chroma block's samples (see the module documentation).
fn edge_bits(env: &CircuitEnv<'_>, px: &[[BitExpr; 8]; 64]) -> Vec<BitExpr> {
    let mut out = Vec::with_capacity(128 * EDGE_WORDS);
    let fields: [([usize; 8], usize); 4] = [
        (std::array::from_fn(|c| c), 0),           // row 0, (0,0)
        (std::array::from_fn(|c| 56 + c), 63),     // row 7, (7,7)
        (std::array::from_fn(|r| 8 * r), 56),      // col 0, (7,0)
        (std::array::from_fn(|r| 8 * r + 7), 7),   // col 7, (0,7)
    ];
    for (line, corner) in fields {
        for i in line {
            out.extend(px[i]);
        }
        out.extend(px[corner]);
        out.extend(std::iter::repeat_n(env.zero(), 128 - 72));
    }
    out
}

/// One block's dequantization (per-file constant table `q`, zig-zag order) with the range
/// check, and its 12-bit IDCT. `blk` is the block's position in the MCU (which 12-bit field
/// of the `dc_out` input holds its absolute DC); `edges` adds the four edge words.
pub fn dequant_idct_gate(q: &[u16; 64], blk: usize, edges: bool) -> WordCircuit {
    let q = *q;
    let out_words = PIX_WORDS + if edges { EDGE_WORDS } else { 0 };
    compile_words(DQ_IN_WORDS, out_words, move |env, inp| {
        let coef = &inp[..128 * COEF_WORDS];
        let dc = &inp[128 * COEF_WORDS + DC_BITS * blk..128 * COEF_WORDS + DC_BITS * (blk + 1)];
        let (deq, max_in, errs) = dequantize(env, coef, dc, &q);
        let err = env.or_many(&errs);
        env.assert_zero(err);
        let px = idct_block_bounded(env, &deq, &max_in);
        // Output columns `out_0..out_3` materialize every pixel bit directly via
        // `define_linear`, and `replay_word_tape` aliases repeated edge bits in
        // `out_4..out_7` to those committed output columns.
        let mut out: Vec<BitExpr> = px.iter().flatten().copied().collect();
        if edges {
            out.extend(edge_bits(env, &px));
        }
        out
    })
}

/// Like [`dequantize`], checking all 64 source coefficients against `[-DQ_MAX, DQ_MAX]`
/// (preserving exact source-coefficient binding) while computing dequantized products only for
/// the 49 natural positions (`row != 4 && col != 4`) consumed by `jpeg_idct_4x4`.
fn dequantize_4x4(
    env: &mut CircuitEnv<'_>,
    coef: &[BitExpr],
    dc: &[BitExpr],
    q: &[u16; 64],
) -> ([Vec<BitExpr>; 64], [i128; 64], Vec<BitExpr>) {
    let mut out: [Vec<BitExpr>; 64] = std::array::from_fn(|_| Vec::new());
    let mut max_in = [0i128; 64];
    let mut errs = Vec::new();
    for z in 0..64 {
        assert!((1..=255).contains(&q[z]), "an 8-bit quantization entry");
        let nat = ZIGZAG_TO_NATURAL[z];
        let active = nat / 8 != 4 && nat % 8 != 4;
        if z == 0 {
            errs.push(dc_range_err(env, dc, q[0]));
            let (mut v, mv) = twos_times_const(env, dc, q[0]);
            env.materialize_if_heavy(&mut v, DEQUANT_MAT_THRESHOLD);
            out[nat] = v;
            max_in[nat] = mv;
        } else {
            let at = coef_bit(z);
            let (sign, mag) = (coef[at], &coef[at + 1..at + 11]);
            errs.extend(ac_range_err(env, mag, q[z]));
            if active {
                let (mut v, mv) = sign_mag_times_const(env, sign, mag, q[z]);
                env.materialize_if_heavy(&mut v, DEQUANT_MAT_THRESHOLD);
                out[nat] = v;
                max_in[nat] = mv;
            }
        }
    }
    (out, max_in, errs)
}

/// One block's dequantization (per-file constant table `q`, zig-zag order) with the full 64-entry
/// range check, followed by the bit-exact 8x8-to-4x4 `jpeg_idct_4x4` and clamping.
///
/// Emits [`TILE_4X4_WORDS`] = 1 word containing the 16 row-major `u8` samples.
pub fn dequant_idct_4x4_gate(q: &[u16; 64], blk: usize) -> WordCircuit {
    let q = *q;
    compile_words(DQ_IN_WORDS, TILE_4X4_WORDS, move |env, inp| {
        let coef = &inp[..128 * COEF_WORDS];
        let dc = &inp[128 * COEF_WORDS + DC_BITS * blk..128 * COEF_WORDS + DC_BITS * (blk + 1)];
        let (deq, max_in, errs) = dequantize_4x4(env, coef, dc, &q);
        let err = env.or_many(&errs);
        env.assert_zero(err);
        let tile = idct_4x4_block_bounded(env, &deq, &max_in);
        tile.iter().flatten().copied().collect()
    })
}

/// Input words of [`requant_gate`]: the source block's six coefficient words, the MCU's
/// `dc_out` word, then the output block's six coefficient words (slot 0 the absolute DC).
pub const REQUANT_IN_WORDS: usize = DQ_IN_WORDS + COEF_WORDS;

/// One block's requantization: dequantization with the source table `q_src` (with the range
/// check), the 12-bit `islow` IDCT (level shift and clamping to the decoder's 8-bit samples),
/// the `islow` FDCT of those samples and the quantization check against the output block with
/// the output table `q_out` (both per-file constants, zig-zag order). `blk` is the block's
/// position in the MCU (which 12-bit field of the `dc_out` input holds its absolute DC).
pub fn requant_gate(q_src: &[u16; 64], q_out: &[u16; 64], blk: usize) -> WordCircuit {
    let q = *q_src;
    let t8: [u8; 64] = q_out.map(|v| u8::try_from(v).expect("an 8-bit quantization entry"));
    assert!(t8.iter().all(|&v| v >= 1), "an 8-bit quantization entry");
    compile_words(REQUANT_IN_WORDS, 0, move |env, inp| {
        let coef = &inp[..128 * COEF_WORDS];
        let dc = &inp[128 * COEF_WORDS + DC_BITS * blk..128 * COEF_WORDS + DC_BITS * (blk + 1)];
        let (deq, max_in, mut errs) = dequantize(env, coef, dc, &q);
        let mut px = idct_block_bounded(env, &deq, &max_in);
        break_byte_cascade(env, &mut px);
        let fd = fdct_block(env, &px);
        let fd: [Vec<BitExpr>; 64] = std::array::from_fn(|i| {
            let mut v = fd[i].to_vec();
            materialize_fdct_coeff(env, &mut v);
            v
        });
        let at = 128 * DQ_IN_WORDS;
        errs.push(quantize_block_const_err(env, &fd, &inp[at..at + COEF_BITS_PER_BLOCK], &t8));
        let err = env.or_many(&errs);
        env.assert_zero(err);
        Vec::new()
    })
}

/// The requantized block of [`requant_gate`]'s source inputs (`DQ_IN_WORDS` words), or the
/// range error.
pub fn requant_block(inp: &[u128], q_src: &[u16; 64], q_out: &[u16; 64], blk: usize) -> Result<[i16; 64], String> {
    let px = idct_islow(&dequantize_words(&inp[..DQ_IN_WORDS], q_src, blk)?);
    Ok(fdct_and_quantize(&px, q_out))
}

/// Native [`requant_gate`]: `Ok` iff the output coefficient words are the requantized block.
pub fn requant_native(inp: &[u128], q_src: &[u16; 64], q_out: &[u16; 64], blk: usize) -> Result<(), String> {
    assert_eq!(inp.len(), REQUANT_IN_WORDS);
    let want = requant_block(inp, q_src, q_out, blk)?;
    let out = &inp[DQ_IN_WORDS..];
    let got = coef_from_words(out);
    if got != want {
        return Err("the output block is not the requantized source block".into());
    }
    if (0..64).any(|k| got[k] == 0 && word_bits(out, coef_bit(k), 1) == 1) {
        return Err("the output block has a negative zero".into());
    }
    Ok(())
}

/// Apply the public tone curve `lut` to 8-bit samples in `env` with the program
/// [`crate::tone::lut_program`] of the table: the inputs are materialized first when their
/// supports are heavy (they feed several products each), the outputs before the FDCT.
fn tone_bytes(env: &mut CircuitEnv<'_>, prog: &crate::tone::LutProgram, px: &mut [[BitExpr; 8]]) {
    break_byte_cascade(env, px);
    for b in px.iter_mut() {
        *b = crate::tone::lut_bits(env, prog, b);
    }
    break_byte_cascade(env, px);
}

/// [`requant_gate`] of a luma block with the public tone curve `lut` applied to its 64 decoded
/// samples between the IDCT and the FDCT (same inputs and checks; the table is a constant of
/// the gate).
pub fn tone_requant_gate(q_src: &[u16; 64], q_out: &[u16; 64], blk: usize, lut: &[u8; 256]) -> WordCircuit {
    let q = *q_src;
    let t8: [u8; 64] = q_out.map(|v| u8::try_from(v).expect("an 8-bit quantization entry"));
    assert!(t8.iter().all(|&v| v >= 1), "an 8-bit quantization entry");
    let prog = crate::tone::lut_program(lut);
    compile_words(REQUANT_IN_WORDS, 0, move |env, inp| {
        let coef = &inp[..128 * COEF_WORDS];
        let dc = &inp[128 * COEF_WORDS + DC_BITS * blk..128 * COEF_WORDS + DC_BITS * (blk + 1)];
        let (deq, max_in, mut errs) = dequantize(env, coef, dc, &q);
        let mut px = idct_block_bounded(env, &deq, &max_in);
        tone_bytes(env, &prog, &mut px);
        let fd = fdct_block(env, &px);
        let fd: [Vec<BitExpr>; 64] = std::array::from_fn(|i| {
            let mut v = fd[i].to_vec();
            materialize_fdct_coeff(env, &mut v);
            v
        });
        let at = 128 * DQ_IN_WORDS;
        errs.push(quantize_block_const_err(env, &fd, &inp[at..at + COEF_BITS_PER_BLOCK], &t8));
        let err = env.or_many(&errs);
        env.assert_zero(err);
        Vec::new()
    })
}

/// The block of [`tone_requant_gate`]'s source inputs (`DQ_IN_WORDS` words), or the range error.
pub fn tone_requant_block(inp: &[u128], q_src: &[u16; 64], q_out: &[u16; 64], blk: usize, lut: &[u8; 256]) -> Result<[i16; 64], String> {
    let px = idct_islow(&dequantize_words(&inp[..DQ_IN_WORDS], q_src, blk)?).map(|v| lut[v as usize]);
    Ok(fdct_and_quantize(&px, q_out))
}

/// Native [`tone_requant_gate`]: `Ok` iff the output coefficient words are the block.
pub fn tone_requant_native(inp: &[u128], q_src: &[u16; 64], q_out: &[u16; 64], blk: usize, lut: &[u8; 256]) -> Result<(), String> {
    assert_eq!(inp.len(), REQUANT_IN_WORDS);
    let want = tone_requant_block(inp, q_src, q_out, blk, lut)?;
    let out = &inp[DQ_IN_WORDS..];
    let got = coef_from_words(out);
    if got != want {
        return Err("the output block is not the tone-mapped requantized source block".into());
    }
    if (0..64).any(|k| got[k] == 0 && word_bits(out, coef_bit(k), 1) == 1) {
        return Err("the output block has a negative zero".into());
    }
    Ok(())
}

/// [`dequant_idct_4x4_gate`] of a luma block with the public tone curve `lut` applied to the 16
/// half-scale samples (the table is a constant of the gate).
pub fn dequant_idct_4x4_tone_gate(q: &[u16; 64], blk: usize, lut: &[u8; 256]) -> WordCircuit {
    let q = *q;
    let prog = crate::tone::lut_program(lut);
    compile_words(DQ_IN_WORDS, TILE_4X4_WORDS, move |env, inp| {
        let coef = &inp[..128 * COEF_WORDS];
        let dc = &inp[128 * COEF_WORDS + DC_BITS * blk..128 * COEF_WORDS + DC_BITS * (blk + 1)];
        let (deq, max_in, errs) = dequantize_4x4(env, coef, dc, &q);
        let err = env.or_many(&errs);
        env.assert_zero(err);
        let mut tile = idct_4x4_block_bounded(env, &deq, &max_in);
        tone_bytes(env, &prog, &mut tile);
        tile.iter().flatten().copied().collect()
    })
}

/// Native [`dequant_idct_4x4_tone_gate`]: the tile word with `lut` applied, or the range error.
pub fn dequant_idct_4x4_tone_native(inp: &[u128], q: &[u16; 64], blk: usize, lut: &[u8; 256]) -> Result<u128, String> {
    let tile = idct_4x4(&dequantize_words(inp, q, blk)?).map(|v| lut[v as usize]);
    Ok(pack_bytes(&tile)[0])
}

// ---------------------------------------------------------------------------
// The scaled IDCT downscale by 4 and 8 (`jpeg_idct_2x2`, `jpeg_idct_1x1`)
// ---------------------------------------------------------------------------
//
// Both factors produce whole 4x4 sample tiles (one 128-bit word, row-major, the layout of
// [`TILE_4X4_WORDS`]), so the per-output-block encode is [`fdct_quant_4tile_gate`] unchanged:
// - factor 4: a 4x4 tile is the 2x2 output tiles of a 2x2 group of source blocks of one
//   component, decoded by one [`dequant_idct_2x2_quad_gate`] row (see [`QuadLayout`]);
// - factor 8: a 4x4 tile is the DC samples of a 4x4 group of source blocks of one component;
//   one [`dc8_group_gate`] row decodes a 4x4 group of source MCUs (every component's tiles),
//   and one [`range_check_gate`] row per source MCU applies the dequantization range check to
//   all of its coefficients.

/// Which four source blocks one [`dequant_idct_2x2_quad_gate`] row decodes, in tile order
/// `[top-left, top-right, bottom-left, bottom-right]`, and where their absolute DC values are.
/// The inputs are the four blocks' coefficient words (`6` each, entropy layout), then the
/// `dc_out` words ([`Self::dc_words`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuadLayout {
    /// The four luma blocks of one 4:2:0 MCU (one `dc_out` word, fields `0..4`).
    Mcu420,
    /// Luma blocks 0 and 1 of two vertically adjacent 4:2:2 MCUs (`dc_out` of the top MCU, then
    /// of the bottom MCU; fields 0 and 1).
    Pair422,
    /// Block position `blk` of a 2x2 group of MCUs in raster order (four `dc_out` words, field
    /// `blk` each).
    Group { blk: usize },
}

impl QuadLayout {
    /// The number of `dc_out` input words.
    pub const fn dc_words(self) -> usize {
        match self {
            Self::Mcu420 => 1,
            Self::Pair422 => 2,
            Self::Group { .. } => 4,
        }
    }

    /// Input words of the gate.
    pub const fn in_words(self) -> usize {
        4 * COEF_WORDS + self.dc_words()
    }

    /// `(dc word, field)` of tile `k`.
    pub const fn dc_of(self, k: usize) -> (usize, usize) {
        match self {
            Self::Mcu420 => (0, k),
            Self::Pair422 => (k / 2, k % 2),
            Self::Group { blk } => (k, blk),
        }
    }
}

/// Like [`dequantize`], range-checking all 64 coefficients against `[-DQ_MAX, DQ_MAX]` while
/// computing dequantized products only for the 25 natural positions `jpeg_idct_2x2` reads.
fn dequantize_2x2(
    env: &mut CircuitEnv<'_>,
    coef: &[BitExpr],
    dc: &[BitExpr],
    q: &[u16; 64],
) -> ([Vec<BitExpr>; 64], [i128; 64], Vec<BitExpr>) {
    use crate::idct2x2::IDCT_2X2_TAPS;
    let mut out: [Vec<BitExpr>; 64] = std::array::from_fn(|_| Vec::new());
    let mut max_in = [0i128; 64];
    let mut errs = Vec::new();
    for z in 0..64 {
        assert!((1..=255).contains(&q[z]), "an 8-bit quantization entry");
        let nat = ZIGZAG_TO_NATURAL[z];
        let active = IDCT_2X2_TAPS.contains(&(nat / 8)) && IDCT_2X2_TAPS.contains(&(nat % 8));
        if z == 0 {
            errs.push(dc_range_err(env, dc, q[0]));
            let (mut v, mv) = twos_times_const(env, dc, q[0]);
            env.materialize_if_heavy(&mut v, DEQUANT_MAT_THRESHOLD);
            out[nat] = v;
            max_in[nat] = mv;
        } else {
            let at = coef_bit(z);
            let (sign, mag) = (coef[at], &coef[at + 1..at + 11]);
            errs.extend(ac_range_err(env, mag, q[z]));
            if active {
                let (mut v, mv) = sign_mag_times_const(env, sign, mag, q[z]);
                env.materialize_if_heavy(&mut v, DEQUANT_MAT_THRESHOLD);
                out[nat] = v;
                max_in[nat] = mv;
            }
        }
    }
    (out, max_in, errs)
}

/// Byte index in a 4x4 tile word of sample `(r, c)` of 2x2 tile `k` (quadrant `(k / 2, k % 2)`).
const fn quad_byte(k: usize, r: usize, c: usize) -> usize {
    (2 * (k / 2) + r) * 4 + 2 * (k % 2) + c
}

/// Four source blocks' dequantization (constant table `q`, zig-zag) with the full 64-entry range
/// check each, their bit-exact `jpeg_idct_2x2`, and (for luma, `lut`) the public tone curve on the
/// 16 samples: one 4x4 tile word whose quadrant `k` is block `k`'s 2x2 tile (see
/// [`QuadLayout`] for the inputs).
pub fn dequant_idct_2x2_quad_gate(q: &[u16; 64], layout: QuadLayout, lut: Option<&[u8; 256]>) -> WordCircuit {
    let q = *q;
    let prog = lut.map(crate::tone::lut_program);
    compile_words(layout.in_words(), TILE_4X4_WORDS, move |env, inp| {
        let mut errs = Vec::new();
        let mut tile = [[env.zero(); 8]; 16];
        for k in 0..4 {
            let coef = &inp[128 * COEF_WORDS * k..128 * COEF_WORDS * (k + 1)];
            let (w, f) = layout.dc_of(k);
            let at = 128 * (4 * COEF_WORDS + w) + DC_BITS * f;
            let (deq, max_in, e) = dequantize_2x2(env, coef, &inp[at..at + DC_BITS], &q);
            errs.extend(e);
            let px = crate::idct2x2::idct_2x2_block_bounded(env, &deq, &max_in);
            for r in 0..2 {
                for c in 0..2 {
                    tile[quad_byte(k, r, c)] = px[2 * r + c];
                }
            }
        }
        let err = env.or_many(&errs);
        env.assert_zero(err);
        if let Some(prog) = &prog {
            tone_bytes(env, prog, &mut tile);
        }
        tile.iter().flatten().copied().collect()
    })
}

/// The `DQ_IN_WORDS` input of block `k` of a quad gate: its coefficient words and its `dc_out`
/// word, the DC in field `field`.
fn quad_block_input(inp: &[u128], layout: QuadLayout, k: usize) -> (Vec<u128>, usize) {
    let (w, f) = layout.dc_of(k);
    let mut v = inp[COEF_WORDS * k..COEF_WORDS * (k + 1)].to_vec();
    v.push(inp[4 * COEF_WORDS + w]);
    (v, f)
}

/// Native [`dequant_idct_2x2_quad_gate`]: the 4x4 tile word, or the first range error.
pub fn dequant_idct_2x2_quad_native(inp: &[u128], q: &[u16; 64], layout: QuadLayout, lut: Option<&[u8; 256]>) -> Result<u128, String> {
    assert_eq!(inp.len(), layout.in_words());
    let mut tile = [0u8; 16];
    for k in 0..4 {
        let (v, f) = quad_block_input(inp, layout, k);
        let px = jpeg_ref::idct::idct_2x2(&dequantize_words(&v, q, f).map_err(|e| format!("tile {k}: {e}"))?);
        for r in 0..2 {
            for c in 0..2 {
                tile[quad_byte(k, r, c)] = px[2 * r + c];
            }
        }
    }
    if let Some(t) = lut {
        tile = tile.map(|v| t[v as usize]);
    }
    Ok(pack_bytes(&tile)[0])
}

/// Input words of [`range_check_gate`] for `nb` blocks per MCU: their coefficient words, then
/// the MCU's `dc_out` word.
pub const fn range_check_in_words(nb: usize) -> usize {
    nb * COEF_WORDS + 1
}

/// The dequantization range check of one source MCU of `tables.len()` blocks (block `b` with
/// constant table `tables[b]`): every coefficient times its quantization entry lies in
/// `[-DQ_MAX, DQ_MAX]` (the DC read from field `b` of the `dc_out` word). No outputs.
pub fn range_check_gate(tables: &[[u16; 64]]) -> WordCircuit {
    let tables = tables.to_vec();
    let nb = tables.len();
    compile_words(range_check_in_words(nb), 0, move |env, inp| {
        let mut errs = Vec::new();
        for (b, q) in tables.iter().enumerate() {
            let coef = &inp[128 * COEF_WORDS * b..128 * COEF_WORDS * (b + 1)];
            let at = 128 * COEF_WORDS * nb + DC_BITS * b;
            errs.push(dc_range_err(env, &inp[at..at + DC_BITS], q[0]));
            for z in 1..64 {
                assert!((1..=255).contains(&q[z]), "an 8-bit quantization entry");
                let at = coef_bit(z);
                errs.extend(ac_range_err(env, &coef[at + 1..at + 11], q[z]));
            }
        }
        let err = env.or_many(&errs);
        env.assert_zero(err);
        Vec::new()
    })
}

/// Native [`range_check_gate`]: `Ok` iff every block is in range.
pub fn range_check_native(inp: &[u128], tables: &[[u16; 64]]) -> Result<(), String> {
    let nb = tables.len();
    assert_eq!(inp.len(), range_check_in_words(nb));
    for (b, q) in tables.iter().enumerate() {
        let mut v = inp[COEF_WORDS * b..COEF_WORDS * (b + 1)].to_vec();
        v.push(inp[COEF_WORDS * nb]);
        dequantize_words(&v, q, b).map_err(|e| format!("block {b}: {e}"))?;
    }
    Ok(())
}

/// Input words of [`dc8_group_gate`]: the `dc_out` words of a 4x4 group of MCUs, raster order.
pub const DC8_IN_WORDS: usize = 16;

/// Luma blocks per MCU `(h, v)` of a three-component source with `nb` blocks per MCU (4:2:0,
/// 4:2:2 or 4:4:4).
pub const fn luma_blocks_hv(nb: usize) -> (usize, usize) {
    match nb {
        6 => (2, 2),
        4 => (2, 1),
        3 => (1, 1),
        _ => panic!("a 4:2:0, 4:2:2 or 4:4:4 source"),
    }
}

/// Output words of [`dc8_group_gate`]: the luma tiles (`h * v` of them, raster order), then one
/// Cb and one Cr tile.
pub const fn dc8_out_words(nb: usize) -> usize {
    let (h, v) = luma_blocks_hv(nb);
    h * v + 2
}

/// `(output word, byte, input word, dc field)` of every sample a [`dc8_group_gate`] row emits:
/// component `c`'s block `(bx, by)` of the group (`4 h_c x 4 v_c` blocks) is the DC sample of
/// MCU `(bx / h_c, by / v_c)`, block `(by % v_c) h_c + bx % h_c` of that MCU (chroma: `nb - 2`
/// or `nb - 1`), and lands in tile `(bx / 4, by / 4)` of the component at byte `4 (by % 4) +
/// bx % 4`.
pub fn dc8_sample_map(nb: usize) -> Vec<(usize, usize, usize, usize)> {
    let (hy, vy) = luma_blocks_hv(nb);
    let mut out = Vec::with_capacity(16 * nb);
    let mut word0 = 0;
    for comp in 0..3 {
        let (hc, vc) = if comp == 0 { (hy, vy) } else { (1, 1) };
        for by in 0..4 * vc {
            for bx in 0..4 * hc {
                let (mx, my) = (bx / hc, by / vc);
                let field = if comp == 0 { (by % vc) * hc + bx % hc } else { nb - 3 + comp };
                let word = word0 + (by / 4) * hc + bx / 4;
                out.push((word, 4 * (by % 4) + bx % 4, 4 * my + mx, field));
            }
        }
        word0 += hc * vc;
    }
    out
}

/// One 4x4 group of source MCUs at factor 8: every block's `jpeg_idct_1x1` (`clamp(((dc *
/// q[0] + 4) >> 3) + 128)` with its component's DC quantization entry `dc_q[c]`) from the
/// `dc_out` words, and (`lut`) the public tone curve on the luma samples; outputs
/// [`dc8_out_words`] 4x4 tile words ([`dc8_sample_map`]). The DC values are bounded by the
/// [`range_check_gate`] of their MCU (same `dc_out` wires), so they are not checked here.
pub fn dc8_group_gate(nb: usize, dc_q: [u16; 3], lut: Option<&[u8; 256]>) -> WordCircuit {
    let prog = lut.map(crate::tone::lut_program);
    let map = dc8_sample_map(nb);
    let n_out = dc8_out_words(nb);
    let n_luma = n_out - 2;
    compile_words(DC8_IN_WORDS, n_out, move |env, inp| {
        let mut out = vec![[env.zero(); 8]; 16 * n_out];
        for &(word, byte, w, f) in &map {
            let comp = if word < n_luma { 0 } else { word - n_luma + 1 };
            let q = dc_q[comp];
            assert!((1..=255).contains(&q), "an 8-bit quantization entry");
            let at = 128 * w + DC_BITS * f;
            let (v, mv) = twos_times_const(env, &inp[at..at + DC_BITS], q);
            out[16 * word + byte] = crate::idct2x2::idct_1x1_bounded(env, &v, mv);
        }
        if let Some(prog) = &prog {
            tone_bytes(env, prog, &mut out[..16 * n_luma]);
        }
        out.iter().flatten().copied().collect()
    })
}

/// Native [`dc8_group_gate`] (no range check: see [`range_check_native`]).
pub fn dc8_group_native(inp: &[u128], nb: usize, dc_q: [u16; 3], lut: Option<&[u8; 256]>) -> Vec<u128> {
    assert_eq!(inp.len(), DC8_IN_WORDS);
    let n_out = dc8_out_words(nb);
    let n_luma = n_out - 2;
    let mut bytes = vec![0u8; 16 * n_out];
    for (word, byte, w, f) in dc8_sample_map(nb) {
        let comp = if word < n_luma { 0 } else { word - n_luma + 1 };
        let raw = word_bits(&inp[w..w + 1], DC_BITS * f, DC_BITS) as i32;
        let dc = if raw >= 1 << (DC_BITS - 1) { raw - (1 << DC_BITS) } else { raw };
        let mut v = jpeg_ref::idct::idct_1x1(dc * dc_q[comp] as i32);
        if let (true, Some(t)) = (word < n_luma, lut) {
            v = t[v as usize];
        }
        bytes[16 * word + byte] = v;
    }
    pack_bytes(&bytes)
}

// ---------------------------------------------------------------------------
// Upsampling, colour conversion, box filter, RGB -> YCbCr, chroma downsample
// ---------------------------------------------------------------------------

/// Local `h2v2` chroma downsampling of one `8x8` tile into a `4x4` quadrant (`16` bytes),
/// matching `jpeg_ref::downsample::downsample_h2v2_mcu` (alternating bias `1 + (c & 1)`).
fn downsample_h2v2_tile(env: &mut CircuitEnv<'_>, tile: &[[BitExpr; 8]; 64]) -> [[BitExpr; 8]; 16] {
    let mut out = [[env.zero(); 8]; 16];
    for r in 0..4 {
        let r0 = (2 * r) * 8;
        let r1 = (2 * r + 1) * 8;
        for c in 0..4 {
            let bias = (1 + (c & 1)) as i128;
            let mut h = BitHeap::new(10);
            h.add_unsigned_shifted(&tile[r0 + 2 * c], 0);
            h.add_unsigned_shifted(&tile[r0 + 2 * c + 1], 0);
            h.add_unsigned_shifted(&tile[r1 + 2 * c], 0);
            h.add_unsigned_shifted(&tile[r1 + 2 * c + 1], 0);
            h.add_const(bias);
            out[r * 4 + c] = h.reduce_drop_low(env, 2).try_into().expect("8-bit h2v2 tile");
        }
    }
    out
}

/// Right-edge replicated `h2v2` chroma pairs `[e0[dr], e1[dr]]` for `dr in 0..4` from column 7 of
/// an `8x8` chroma tile:
/// - `e0 = (2 * a + 2 * b + 1) >> 2 = (a + b) >> 1` (even output chroma columns)
/// - `e1 = (2 * a + 2 * b + 2) >> 2 = (a + b + 1) >> 1` (odd output chroma columns)
fn downsample_h2v2_right_pairs(env: &mut CircuitEnv<'_>, tile: &[[BitExpr; 8]; 64]) -> [[[BitExpr; 8]; 2]; 4] {
    std::array::from_fn(|dr| {
        let a = &tile[(2 * dr) * 8 + 7];
        let b = &tile[(2 * dr + 1) * 8 + 7];
        let mut h0 = BitHeap::new(9);
        h0.add_unsigned_shifted(a, 0);
        h0.add_unsigned_shifted(b, 0);
        let e0: [BitExpr; 8] = h0.reduce_drop_low(env, 1).try_into().expect("8-bit h2v2 right e0");
        let mut h1 = BitHeap::new(9);
        h1.add_unsigned_shifted(a, 0);
        h1.add_unsigned_shifted(b, 0);
        h1.add_const(1);
        let e1: [BitExpr; 8] = h1.reduce_drop_low(env, 1).try_into().expect("8-bit h2v2 right e1");
        [e0, e1]
    })
}

/// Local `h2v2` chroma downsampling of one `8x4` half tile (4:2:2) into a `4x2` half-quadrant
/// (`8` bytes), matching `jpeg_ref::downsample::downsample_h2v2_mcu`.
fn downsample_h2v2_half_tile(env: &mut CircuitEnv<'_>, tile: &[[BitExpr; 8]; 32]) -> [[BitExpr; 8]; 8] {
    let mut out = [[env.zero(); 8]; 8];
    for r in 0..2 {
        let r0 = (2 * r) * 8;
        let r1 = (2 * r + 1) * 8;
        for c in 0..4 {
            let bias = (1 + (c & 1)) as i128;
            let mut h = BitHeap::new(10);
            h.add_unsigned_shifted(&tile[r0 + 2 * c], 0);
            h.add_unsigned_shifted(&tile[r0 + 2 * c + 1], 0);
            h.add_unsigned_shifted(&tile[r1 + 2 * c], 0);
            h.add_unsigned_shifted(&tile[r1 + 2 * c + 1], 0);
            h.add_const(bias);
            out[r * 4 + c] = h.reduce_drop_low(env, 2).try_into().expect("8-bit h2v2 half tile");
        }
    }
    out
}

/// Right-edge replicated `h2v2` chroma `4x2` half-quadrant (`8` bytes) from column 7 of an `8x4`
/// chroma half tile (4:2:2).
fn downsample_h2v2_half_right_col(env: &mut CircuitEnv<'_>, tile: &[[BitExpr; 8]; 32]) -> [[BitExpr; 8]; 8] {
    let mut out = [[env.zero(); 8]; 8];
    for dr in 0..2 {
        let a = &tile[(2 * dr) * 8 + 7];
        let b = &tile[(2 * dr + 1) * 8 + 7];
        let mut h0 = BitHeap::new(9);
        h0.add_unsigned_shifted(a, 0);
        h0.add_unsigned_shifted(b, 0);
        let e0: [BitExpr; 8] = h0.reduce_drop_low(env, 1).try_into().expect("8-bit h2v2 half right e0");
        let mut h1 = BitHeap::new(9);
        h1.add_unsigned_shifted(a, 0);
        h1.add_unsigned_shifted(b, 0);
        h1.add_const(1);
        let e1: [BitExpr; 8] = h1.reduce_drop_low(env, 1).try_into().expect("8-bit h2v2 half right e1");
        out[dr * 4] = e0;
        out[dr * 4 + 1] = e1;
        out[dr * 4 + 2] = e0;
        out[dr * 4 + 3] = e1;
    }
    out
}

fn stamp_rgb_to_ycbcr(
    env: &mut CircuitEnv<'_>,
    tmpl_cell: &std::sync::OnceLock<crate::PureTemplate>,
    rgb: &[[BitExpr; 8]; 3],
) -> [[BitExpr; 8]; 3] {
    let mut flat = [rgb[0][0]; 24];
    flat[0..8].copy_from_slice(&rgb[0]);
    flat[8..16].copy_from_slice(&rgb[1]);
    flat[16..24].copy_from_slice(&rgb[2]);
    let tmpl = tmpl_cell.get_or_init(|| {
        let profile: [u32; 24] = std::array::from_fn(|i| flat[i].support_est());
        CircuitEnv::record_pure_template(&profile, |e, ins| {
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

/// One complete source MCU's upsampling, YCbCr -> RGB, 2x2 RGB box filter, RGB -> YCbCr, and
/// tile-local 2x2 chroma downsampling (file-independent).
///
/// Outputs [`PIXEL_OUT_WORDS`] = 6 words: `out_0..out_3` hold the `8x8` output Y block, `out_4`
/// holds the `4x4` downsampled Cb quadrant, and `out_5` holds the `4x4` downsampled Cr quadrant.
pub fn pixel_gate() -> WordCircuit {
    compile_words(PIXEL_IN_WORDS, PIXEL_OUT_WORDS, |env, inp| {
        static UP_TMPL: std::sync::OnceLock<crate::PureTemplate> = std::sync::OnceLock::new();
        static YCC_RGB_TMPL: std::sync::OnceLock<crate::PureTemplate> = std::sync::OnceLock::new();
        static RGB_YCC_TMPL: std::sync::OnceLock<crate::PureTemplate> = std::sync::OnceLock::new();

        let mut y = [[env.zero(); 8]; 256];
        for b in 0..4 {
            let (bv, bh) = (b / 2, b % 2);
            for i in 0..64 {
                y[(8 * bv + i / 8) * 16 + 8 * bh + i % 8] = byte_at(inp, PIX_WORDS * b, i);
            }
        }
        let up_tmpl = UP_TMPL.get_or_init(|| {
            CircuitEnv::record_pure_template(&[1u32; 8 * (64 + 36)], |e, ins| {
                let block: [[BitExpr; 8]; 64] =
                    std::array::from_fn(|i| ins[8 * i..8 * i + 8].try_into().unwrap());
                let mut off = 512;
                let mut next8 = || -> [BitExpr; 8] {
                    let b: [BitExpr; 8] = ins[off..off + 8].try_into().unwrap();
                    off += 8;
                    b
                };
                let halo = H2v2Halo {
                    top_row: std::array::from_fn(|_| next8()),
                    bottom_row: std::array::from_fn(|_| next8()),
                    left_col: std::array::from_fn(|_| next8()),
                    right_col: std::array::from_fn(|_| next8()),
                    top_left: next8(),
                    top_right: next8(),
                    bottom_left: next8(),
                    bottom_right: next8(),
                };
                let mut u = upsample_h2v2_mcu(e, &block, &halo);
                break_byte_cascade_with(e, &mut u, PIXEL_UPSAMPLE_MAT_THRESHOLD);
                let mut out = Vec::with_capacity(256 * 8);
                for px in &u {
                    out.extend_from_slice(px);
                }
                out
            })
        });
        let mut up: Vec<Vec<[BitExpr; 8]>> = Vec::with_capacity(2);
        for comp in 0..2 {
            let base = 4 * PIX_WORDS + comp * (PIX_WORDS + 8);
            let h = base + PIX_WORDS;
            let mut flat = Vec::with_capacity(8 * (64 + 36));
            for i in 0..64 {
                flat.extend_from_slice(&byte_at(inp, base, i));
            }
            for c in 0..8 {
                flat.extend_from_slice(&byte_at(inp, h, c));
            }
            for c in 0..8 {
                flat.extend_from_slice(&byte_at(inp, h + 1, c));
            }
            for r in 0..8 {
                flat.extend_from_slice(&byte_at(inp, h + 2, r));
            }
            for r in 0..8 {
                flat.extend_from_slice(&byte_at(inp, h + 3, r));
            }
            for k in 4..8 {
                flat.extend_from_slice(&byte_at(inp, h + k, 8));
            }
            let outs = env.stamp_or_run(up_tmpl, &flat, |_, _| unreachable!("fresh pixel inputs"));
            let plane: Vec<[BitExpr; 8]> = (0..256)
                .map(|i| outs[8 * i..8 * i + 8].try_into().unwrap())
                .collect();
            up.push(plane);
        }

        let mut ycc_profile = [1u32; 24];
        for b in 0..8 {
            ycc_profile[8 + b] = up[0][0][b].support_est();
            ycc_profile[16 + b] = up[1][0][b].support_est();
        }
        let ycc_tmpl = YCC_RGB_TMPL.get_or_init(|| {
            CircuitEnv::record_pure_template(&ycc_profile, |e, ins| {
                let yy: [BitExpr; 8] = ins[0..8].try_into().unwrap();
                let cb: [BitExpr; 8] = ins[8..16].try_into().unwrap();
                let cr: [BitExpr; 8] = ins[16..24].try_into().unwrap();
                let px = ycbcr_to_rgb(e, &yy, &cb, &cr);
                let mut out = Vec::with_capacity(24);
                for ch in &px {
                    out.extend_from_slice(ch);
                }
                out
            })
        });
        let rgb: Vec<[[BitExpr; 8]; 3]> = (0..256)
            .map(|i| {
                let mut flat = [y[i][0]; 24];
                flat[0..8].copy_from_slice(&y[i]);
                flat[8..16].copy_from_slice(&up[0][i]);
                flat[16..24].copy_from_slice(&up[1][i]);
                let outs = env.stamp_or_run(ycc_tmpl, &flat, |e, ins| {
                    let yy: [BitExpr; 8] = ins[0..8].try_into().unwrap();
                    let cb: [BitExpr; 8] = ins[8..16].try_into().unwrap();
                    let cr: [BitExpr; 8] = ins[16..24].try_into().unwrap();
                    let px = ycbcr_to_rgb(e, &yy, &cb, &cr);
                    let mut out = Vec::with_capacity(24);
                    for ch in &px {
                        out.extend_from_slice(ch);
                    }
                    out
                });
                [
                    outs[0..8].try_into().unwrap(),
                    outs[8..16].try_into().unwrap(),
                    outs[16..24].try_into().unwrap(),
                ]
            })
            .collect();

        let mut y_tile = [[env.zero(); 8]; 64];
        let mut cb_tile = [[env.zero(); 8]; 64];
        let mut cr_tile = [[env.zero(); 8]; 64];
        for r in 0..8 {
            for c in 0..8 {
                let box_rgb: [[BitExpr; 8]; 3] = std::array::from_fn(|ch| {
                    let mut heap = BitHeap::new(10);
                    for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        heap.add_unsigned_shifted(&rgb[(2 * r + dy) * 16 + 2 * c + dx][ch], 0);
                    }
                    heap.add_const(2);
                    heap.reduce_drop_low(env, 2).try_into().expect("8-bit box rgb")
                });
                let [yy, cb, cr] = stamp_rgb_to_ycbcr(env, &RGB_YCC_TMPL, &box_rgb);
                y_tile[8 * r + c] = yy;
                cb_tile[8 * r + c] = cb;
                cr_tile[8 * r + c] = cr;
            }
        }
        let cb_ds = downsample_h2v2_tile(env, &cb_tile);
        let cr_ds = downsample_h2v2_tile(env, &cr_tile);

        let mut out = Vec::with_capacity(128 * PIXEL_OUT_WORDS);
        for px in &y_tile {
            out.extend_from_slice(px);
        }
        for px in &cb_ds {
            out.extend_from_slice(px);
        }
        for px in &cr_ds {
            out.extend_from_slice(px);
        }
        out
    })
}

/// Output words of [`pixel_422_gate`]: `2` words of `8x4` Y, `1` word of `4x2` Cb (bytes `0..8`),
/// `1` word of `4x2` Cr (bytes `0..8`), `1` word of right-edge `4x2` Cb (bytes `0..8`), and
/// `1` word of right-edge `4x2` Cr (bytes `0..8`).
pub const PIXEL_422_OUT_WORDS: usize = 6;
/// Input words of [`pixel_422_gate`]: the two luma blocks, then per chroma component its block,
/// the left neighbour's column 7 and the right neighbour's column 0 (edge words
/// [`EDGE_C7`] and [`EDGE_C0`]; at the image border, the block's own column).
pub const PIXEL_422_IN_WORDS: usize = 2 * PIX_WORDS + 2 * (PIX_WORDS + 2);

/// One complete 16x8 source MCU of a 4:2:2 image: fancy `h2v1` upsampling of Cb and Cr with
/// the neighbours' edge columns, YCbCr -> RGB for 128 pixels, 2x2 RGB box filter (`8x4` tile),
/// RGB -> YCbCr, and `h2v2` chroma downsampling (interior and right-edge replicated `4x2`
/// half-quadrants); output: [`PIXEL_422_OUT_WORDS`] = 6 words.
pub fn pixel_422_gate() -> WordCircuit {
    compile_words(PIXEL_422_IN_WORDS, PIXEL_422_OUT_WORDS, |env, inp| {
        static RGB_YCC_422_TMPL: std::sync::OnceLock<crate::PureTemplate> = std::sync::OnceLock::new();

        let mut y = [[env.zero(); 8]; 128];
        for b in 0..2 {
            for i in 0..64 {
                y[(i / 8) * 16 + 8 * b + i % 8] = byte_at(inp, PIX_WORDS * b, i);
            }
        }
        let mut up: Vec<[[BitExpr; 8]; 128]> = Vec::with_capacity(2);
        for comp in 0..2 {
            let base = 2 * PIX_WORDS + comp * (PIX_WORDS + 2);
            let block: [[BitExpr; 8]; 64] = std::array::from_fn(|i| byte_at(inp, base, i));
            let halo = crate::upsample::H2v1Halo {
                left_col: std::array::from_fn(|r| byte_at(inp, base + PIX_WORDS, r)),
                right_col: std::array::from_fn(|r| byte_at(inp, base + PIX_WORDS + 1, r)),
            };
            let mut u = crate::upsample::upsample_h2v1_mcu(env, &block, &halo);
            break_byte_cascade_with(env, &mut u, PIXEL_UPSAMPLE_MAT_THRESHOLD);
            up.push(u);
        }
        let rgb: Vec<[[BitExpr; 8]; 3]> = (0..128).map(|i| ycbcr_to_rgb(env, &y[i], &up[0][i], &up[1][i])).collect();

        let mut y_half = [[env.zero(); 8]; 32];
        let mut cb_half = [[env.zero(); 8]; 32];
        let mut cr_half = [[env.zero(); 8]; 32];
        for r in 0..4 {
            for c in 0..8 {
                let box_rgb: [[BitExpr; 8]; 3] = std::array::from_fn(|ch| {
                    let mut heap = BitHeap::new(10);
                    for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        heap.add_unsigned_shifted(&rgb[(2 * r + dy) * 16 + 2 * c + dx][ch], 0);
                    }
                    heap.add_const(2);
                    heap.reduce_drop_low(env, 2).try_into().expect("8-bit 422 box rgb")
                });
                let [yy, cb, cr] = stamp_rgb_to_ycbcr(env, &RGB_YCC_422_TMPL, &box_rgb);
                y_half[8 * r + c] = yy;
                cb_half[8 * r + c] = cb;
                cr_half[8 * r + c] = cr;
            }
        }
        let cb_ds = downsample_h2v2_half_tile(env, &cb_half);
        let cr_ds = downsample_h2v2_half_tile(env, &cr_half);
        let cb_r_ds = downsample_h2v2_half_right_col(env, &cb_half);
        let cr_r_ds = downsample_h2v2_half_right_col(env, &cr_half);

        let mut out = Vec::with_capacity(128 * PIXEL_422_OUT_WORDS);
        for px in &y_half {
            out.extend_from_slice(px);
        }
        for half in [&cb_ds, &cr_ds, &cb_r_ds, &cr_r_ds] {
            for px in half {
                out.extend_from_slice(px);
            }
            out.extend(std::iter::repeat_n(env.zero(), 64));
        }
        out
    })
}

/// Native [`pixel_422_gate`]: `[Y_half(2), Cb_4x2(1), Cr_4x2(1), Cb_r_4x2(1), Cr_r_4x2(1)]`.
pub fn pixel_422_native(inp: &[u128]) -> Vec<u128> {
    assert_eq!(inp.len(), PIXEL_422_IN_WORDS);
    let mut up = [[0u8; 128]; 2];
    for (comp, plane) in up.iter_mut().enumerate() {
        let base = 2 * PIX_WORDS + comp * (PIX_WORDS + 2);
        let blk = &inp[base..base + PIX_WORDS];
        let (left, right) = (&inp[base + PIX_WORDS..base + PIX_WORDS + 1], &inp[base + PIX_WORDS + 1..base + PIX_WORDS + 2]);
        for r in 0..8 {
            let row: [u32; 10] = std::array::from_fn(|x| match x {
                0 => byte_of(left, r) as u32,
                9 => byte_of(right, r) as u32,
                _ => byte_of(blk, 8 * r + x - 1) as u32,
            });
            for c in 0..8 {
                plane[16 * r + 2 * c] = ((3 * row[c + 1] + row[c] + 1) >> 2) as u8;
                plane[16 * r + 2 * c + 1] = ((3 * row[c + 1] + row[c + 2] + 2) >> 2) as u8;
            }
        }
    }
    let ycc_rgb = YccRgbTables::new();
    let rgb_ycc = RgbYccTables::new();
    let rgb: Vec<[u8; 3]> = (0..128)
        .map(|i| {
            let (yy, xx) = (i / 16, i % 16);
            let b = xx / 8;
            let y = byte_of(&inp[PIX_WORDS * b..PIX_WORDS * (b + 1)], 8 * yy + xx % 8);
            ycc_rgb.ycc_to_rgb(y, up[0][i], up[1][i])
        })
        .collect();
    let mut y_half = [0u8; 32];
    let mut cb_half = [0u8; 32];
    let mut cr_half = [0u8; 32];
    for r in 0..4 {
        for c in 0..8 {
            let mut ch_box = [0u8; 3];
            for ch in 0..3 {
                let s: u32 = [(0, 0), (0, 1), (1, 0), (1, 1)]
                    .iter()
                    .map(|&(dy, dx)| rgb[(2 * r + dy) * 16 + 2 * c + dx][ch] as u32)
                    .sum();
                ch_box[ch] = ((s + 2) >> 2) as u8;
            }
            let [yy, cb, cr] = rgb_ycc.rgb_to_ycc(ch_box[0], ch_box[1], ch_box[2]);
            y_half[8 * r + c] = yy;
            cb_half[8 * r + c] = cb;
            cr_half[8 * r + c] = cr;
        }
    }
    let cb_ds = downsample_h2v2_half_tile_native(&cb_half);
    let cr_ds = downsample_h2v2_half_tile_native(&cr_half);
    let cb_r_ds = downsample_h2v2_half_right_col_native(&cb_half);
    let cr_r_ds = downsample_h2v2_half_right_col_native(&cr_half);
    let mut out = pack_bytes(&y_half);
    for half in [&cb_ds, &cr_ds, &cb_r_ds, &cr_r_ds] {
        let mut padded = [0u8; 16];
        padded[..8].copy_from_slice(half);
        out.push(pack_bytes(&padded)[0]);
    }
    out
}

/// Input words of [`pixel_444_gate`]: the luma blocks of a 2x2 group of 4:4:4 source MCUs
/// (16x16 source pixels; block `s = 2 sv + sh` covers pixels `(8 sh.., 8 sv..)`), then the four
/// Cb blocks and the four Cr blocks in the same order.
pub const PIXEL_444_IN_WORDS: usize = 12 * PIX_WORDS;
/// Input words of [`pixel_444_edge_gate`]: [`PIXEL_444_IN_WORDS`] plus one public shape-selector
/// word ([`pixel_edge_mode`] with `replicate` clear).
pub const PIXEL_444_EDGE_IN_WORDS: usize = PIXEL_444_IN_WORDS + 1;

/// Sample `(xx, yy)` (`0..16`) of plane `comp` (`0 = Y, 1 = Cb, 2 = Cr`) of a 4:4:4 group.
fn group_444_byte(inp: &[BitExpr], comp: usize, xx: usize, yy: usize) -> [BitExpr; 8] {
    let blk = 4 * comp + (yy / 8) * 2 + xx / 8;
    byte_at(inp, PIX_WORDS * blk, 8 * (yy % 8) + xx % 8)
}

/// YCbCr -> RGB of the 256 pixels of a 4:4:4 group, 2x2 RGB box filter, and RGB -> YCbCr of the
/// `8x8` output tile: the output `[Y, Cb, Cr]` tiles (row-major).
fn group_444_tiles(
    env: &mut CircuitEnv<'_>,
    inp: &[BitExpr],
    ycc_cell: &std::sync::OnceLock<crate::PureTemplate>,
    rgb_cell: &std::sync::OnceLock<crate::PureTemplate>,
) -> [[[BitExpr; 8]; 64]; 3] {
    let ycc_rgb = |e: &mut CircuitEnv<'_>, ins: &[BitExpr]| -> Vec<BitExpr> {
        let yy: [BitExpr; 8] = ins[0..8].try_into().unwrap();
        let cb: [BitExpr; 8] = ins[8..16].try_into().unwrap();
        let cr: [BitExpr; 8] = ins[16..24].try_into().unwrap();
        let px = ycbcr_to_rgb(e, &yy, &cb, &cr);
        let mut out = Vec::with_capacity(24);
        for ch in &px {
            out.extend_from_slice(ch);
        }
        out
    };
    let rgb: Vec<[[BitExpr; 8]; 3]> = (0..256)
        .map(|i| {
            let (yy, xx) = (i / 16, i % 16);
            let mut flat = [env.zero(); 24];
            for comp in 0..3 {
                flat[8 * comp..8 * comp + 8].copy_from_slice(&group_444_byte(inp, comp, xx, yy));
            }
            let tmpl = ycc_cell.get_or_init(|| {
                let profile: [u32; 24] = std::array::from_fn(|k| flat[k].support_est());
                CircuitEnv::record_pure_template(&profile, ycc_rgb)
            });
            let outs = env.stamp_or_run(tmpl, &flat, ycc_rgb);
            [outs[0..8].try_into().unwrap(), outs[8..16].try_into().unwrap(), outs[16..24].try_into().unwrap()]
        })
        .collect();
    let mut tiles = [[[env.zero(); 8]; 64]; 3];
    for r in 0..8 {
        for c in 0..8 {
            let box_rgb: [[BitExpr; 8]; 3] = std::array::from_fn(|ch| {
                let mut heap = BitHeap::new(10);
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    heap.add_unsigned_shifted(&rgb[(2 * r + dy) * 16 + 2 * c + dx][ch], 0);
                }
                heap.add_const(2);
                heap.reduce_drop_low(env, 2).try_into().expect("8-bit 444 box rgb")
            });
            let ycc = stamp_rgb_to_ycbcr(env, rgb_cell, &box_rgb);
            for (plane, v) in tiles.iter_mut().zip(ycc) {
                plane[8 * r + c] = v;
            }
        }
    }
    tiles
}

/// One complete 2x2 group of 4:4:4 source MCUs (16x16 source pixels, no chroma upsampling):
/// YCbCr -> RGB for 256 pixels, 2x2 RGB box filter, RGB -> YCbCr for the `8x8` output tile, and
/// local `h2v2` chroma downsampling. Same outputs as [`pixel_gate`] ([`PIXEL_OUT_WORDS`] = 6
/// words: `8x8` Y, `4x4` Cb, `4x4` Cr), so the 4:2:0 FDCT+quantize rows consume them unchanged.
pub fn pixel_444_gate() -> WordCircuit {
    compile_words(PIXEL_444_IN_WORDS, PIXEL_OUT_WORDS, |env, inp| {
        static YCC_RGB_444_TMPL: std::sync::OnceLock<crate::PureTemplate> = std::sync::OnceLock::new();
        static RGB_YCC_444_TMPL: std::sync::OnceLock<crate::PureTemplate> = std::sync::OnceLock::new();
        let [y_tile, cb_tile, cr_tile] = group_444_tiles(env, inp, &YCC_RGB_444_TMPL, &RGB_YCC_444_TMPL);
        let cb_ds = downsample_h2v2_tile(env, &cb_tile);
        let cr_ds = downsample_h2v2_tile(env, &cr_tile);
        let mut out = Vec::with_capacity(128 * PIXEL_OUT_WORDS);
        for px in &y_tile {
            out.extend_from_slice(px);
        }
        for px in cb_ds.iter().chain(&cr_ds) {
            out.extend_from_slice(px);
        }
        out
    })
}

/// A partial (or odd-width rightmost) 2x2 group of 4:4:4 source MCUs, parameterized by a public
/// shape-selector word ([`pixel_edge_mode`]`(vw, vh, false)`, where `(vw, vh)` (`1..=8`) are the
/// valid output columns and rows of the group's `8x8` output tile, i.e. half its valid source
/// columns and rows): [`pixel_444_gate`]'s colour conversion and box filter, then edge
/// replication of the output tile from column `vw - 1` and row `vh - 1`, local `h2v2` chroma
/// downsampling (normal and right-edge replicated quadrants), and replication of downsampled
/// chroma rows `dr >= ceil(vh / 2)` from row `ceil(vh / 2) - 1`. Source samples past the valid
/// region never affect an output bit. Outputs [`PIXEL_EDGE_OUT_WORDS`] = 8 words:
/// `[Y(4), Cb(1), Cr(1), Cb_right(1), Cr_right(1)]`, as [`pixel_edge_gate`].
pub fn pixel_444_edge_gate() -> WordCircuit {
    compile_words(PIXEL_444_EDGE_IN_WORDS, PIXEL_EDGE_OUT_WORDS, |env, inp| {
        static YCC_RGB_444E_TMPL: std::sync::OnceLock<crate::PureTemplate> = std::sync::OnceLock::new();
        static RGB_YCC_444E_TMPL: std::sync::OnceLock<crate::PureTemplate> = std::sync::OnceLock::new();

        let mode_base = 128 * PIXEL_444_IN_WORDS;
        let keep_x: [BitExpr; 7] = std::array::from_fn(|i| inp[mode_base + i]);
        let keep_y: [BitExpr; 7] = std::array::from_fn(|i| inp[mode_base + 7 + i]);
        let mut errs = Vec::with_capacity(12 + (128 - 14));
        for i in 0..6 {
            let nx = env.not(keep_x[i]);
            errs.push(env.and(nx, keep_x[i + 1]));
            let ny = env.not(keep_y[i]);
            errs.push(env.and(ny, keep_y[i + 1]));
        }
        // The replicate bit (14) and the upper bits are zero.
        errs.extend_from_slice(&inp[mode_base + 14..128 * PIXEL_444_EDGE_IN_WORDS]);
        let mode_err = env.or_many(&errs);
        env.assert_zero(mode_err);

        let [mut y_tile, mut cb_tile, mut cr_tile] =
            group_444_tiles(env, &inp[..mode_base], &YCC_RGB_444E_TMPL, &RGB_YCC_444E_TMPL);
        for plane in [&mut y_tile, &mut cb_tile, &mut cr_tile] {
            for r in 0..8 {
                for c in 1..8 {
                    let keep = keep_x[c - 1];
                    let prev = plane[8 * r + c - 1];
                    let cur = plane[8 * r + c];
                    let mut m: [BitExpr; 8] = std::array::from_fn(|u| env.mux(keep, cur[u], prev[u]));
                    if c == 4 || c == 7 {
                        env.materialize_if_heavy(&mut m, 4);
                    }
                    plane[8 * r + c] = m;
                }
            }
            for r in 1..8 {
                let keep = keep_y[r - 1];
                for c in 0..8 {
                    let prev = plane[8 * (r - 1) + c];
                    let cur = plane[8 * r + c];
                    let mut m: [BitExpr; 8] = std::array::from_fn(|u| env.mux(keep, cur[u], prev[u]));
                    if r == 4 || r == 7 {
                        env.materialize_if_heavy(&mut m, 4);
                    }
                    plane[8 * r + c] = m;
                }
            }
        }

        let mut cb_ds = downsample_h2v2_tile(env, &cb_tile);
        let mut cr_ds = downsample_h2v2_tile(env, &cr_tile);
        let mut cb_r_pairs = downsample_h2v2_right_pairs(env, &cb_tile);
        let mut cr_r_pairs = downsample_h2v2_right_pairs(env, &cr_tile);
        for ds in [&mut cb_ds, &mut cr_ds] {
            for dr in 1..4 {
                let keep = keep_y[2 * dr - 1];
                for c in 0..4 {
                    let prev = ds[4 * (dr - 1) + c];
                    let cur = ds[4 * dr + c];
                    ds[4 * dr + c] = std::array::from_fn(|u| env.mux(keep, cur[u], prev[u]));
                }
            }
        }
        for pairs in [&mut cb_r_pairs, &mut cr_r_pairs] {
            for dr in 1..4 {
                let keep = keep_y[2 * dr - 1];
                for k in 0..2 {
                    let prev = pairs[dr - 1][k];
                    let cur = pairs[dr][k];
                    pairs[dr][k] = std::array::from_fn(|u| env.mux(keep, cur[u], prev[u]));
                }
            }
        }

        let mut out = Vec::with_capacity(128 * PIXEL_EDGE_OUT_WORDS);
        for px in &y_tile {
            out.extend_from_slice(px);
        }
        for px in cb_ds.iter().chain(&cr_ds) {
            out.extend_from_slice(px);
        }
        for pairs in [&cb_r_pairs, &cr_r_pairs] {
            for row in pairs {
                out.extend_from_slice(&row[0]);
                out.extend_from_slice(&row[1]);
                out.extend_from_slice(&row[0]);
                out.extend_from_slice(&row[1]);
            }
        }
        out
    })
}

/// The `8x8` output `[Y, Cb, Cr]` tiles of a 4:4:4 group (natively), computing the first `vw`
/// columns and `vh` rows (`1..=8`); the other entries are zero.
fn group_444_tiles_native(inp: &[u128], vw: usize, vh: usize) -> [[u8; 64]; 3] {
    let ycc_rgb = YccRgbTables::new();
    let rgb_ycc = RgbYccTables::new();
    let sample = |comp: usize, xx: usize, yy: usize| -> u8 {
        let blk = 4 * comp + (yy / 8) * 2 + xx / 8;
        byte_of(&inp[PIX_WORDS * blk..PIX_WORDS * (blk + 1)], 8 * (yy % 8) + xx % 8)
    };
    let mut tiles = [[0u8; 64]; 3];
    for r in 0..vh {
        for c in 0..vw {
            let mut sum = [0u32; 3];
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let (yy, xx) = (2 * r + dy, 2 * c + dx);
                let px = ycc_rgb.ycc_to_rgb(sample(0, xx, yy), sample(1, xx, yy), sample(2, xx, yy));
                for ch in 0..3 {
                    sum[ch] += px[ch] as u32;
                }
            }
            let ycc = rgb_ycc.rgb_to_ycc(
                ((sum[0] + 2) >> 2) as u8,
                ((sum[1] + 2) >> 2) as u8,
                ((sum[2] + 2) >> 2) as u8,
            );
            for (plane, v) in tiles.iter_mut().zip(ycc) {
                plane[8 * r + c] = v;
            }
        }
    }
    tiles
}

/// Native [`pixel_444_gate`]: `[Y(4), Cb_4x4(1), Cr_4x4(1)]` (`PIXEL_OUT_WORDS` = 6 words).
pub fn pixel_444_native(inp: &[u128]) -> Vec<u128> {
    assert_eq!(inp.len(), PIXEL_444_IN_WORDS);
    let [y_tile, cb_tile, cr_tile] = group_444_tiles_native(inp, 8, 8);
    let mut out = pack_bytes(&y_tile);
    out.push(pack_bytes(&downsample_h2v2_tile_native(&cb_tile))[0]);
    out.push(pack_bytes(&downsample_h2v2_tile_native(&cr_tile))[0]);
    out
}

/// Native [`pixel_444_edge_gate`]: `[Y(4), Cb_4x4(1), Cr_4x4(1), Cb_r_4x4(1), Cr_r_4x4(1)]`
/// (`PIXEL_EDGE_OUT_WORDS` = 8 words), or a selector error.
pub fn pixel_444_edge_native(inp: &[u128]) -> Result<Vec<u128>, String> {
    assert_eq!(inp.len(), PIXEL_444_EDGE_IN_WORDS);
    let (vw, vh, replicate) = unpack_pixel_edge_mode(inp[PIXEL_444_IN_WORDS])?;
    if replicate {
        return Err("the 4:4:4 pixel-edge selector has the replicate bit set".into());
    }
    let [mut y_tile, mut cb_tile, mut cr_tile] = group_444_tiles_native(&inp[..PIXEL_444_IN_WORDS], vw, vh);
    for plane in [&mut y_tile, &mut cb_tile, &mut cr_tile] {
        for r in 0..vh {
            let edge = plane[8 * r + vw - 1];
            plane[8 * r + vw..8 * r + 8].fill(edge);
        }
        for r in vh..8 {
            plane.copy_within(8 * (vh - 1)..8 * vh, 8 * r);
        }
    }
    let mut cb_ds = downsample_h2v2_tile_native(&cb_tile);
    let mut cr_ds = downsample_h2v2_tile_native(&cr_tile);
    let mut cb_r_ds = downsample_h2v2_right_col_native(&cb_tile);
    let mut cr_r_ds = downsample_h2v2_right_col_native(&cr_tile);
    let ch_valid = vh.div_ceil(2);
    for ds in [&mut cb_ds, &mut cr_ds, &mut cb_r_ds, &mut cr_r_ds] {
        for dr in ch_valid..4 {
            ds.copy_within(4 * (ch_valid - 1)..4 * ch_valid, 4 * dr);
        }
    }
    let mut out = pack_bytes(&y_tile);
    out.push(pack_bytes(&cb_ds)[0]);
    out.push(pack_bytes(&cr_ds)[0]);
    out.push(pack_bytes(&cb_r_ds)[0]);
    out.push(pack_bytes(&cr_r_ds)[0]);
    Ok(out)
}

/// Partial (or odd-width rightmost) source MCU's upsampling, YCbCr -> RGB, 2x2 RGB box filter,
/// RGB -> YCbCr, edge replication across out-of-bounds pixels, and local `h2v2` chroma
/// downsampling (both normal and right-edge replicated quadrants), parameterized by a public
/// shape-selector word ([`pixel_edge_mode`]).
///
/// Out-of-bounds chroma samples and unused border halos are overwritten with the nearest valid
/// border sample (`cw_mcu - 1` horizontally, `ch_mcu - 1` vertically) before fancy upsampling
/// (or plain replication when `replicate` is set for `width <= 4`). After RGB -> YCbCr,
/// out-of-bounds positions (`c >= cw_mcu` or `r >= ch_mcu`) are overwritten by edge replication
/// from `cw_mcu - 1` / `ch_mcu - 1`, and downsampled chroma rows `dr >= ceil(ch_mcu / 2)` replicate
/// row `ceil(ch_mcu / 2) - 1`, so padding samples never affect any output bit.
///
/// Outputs [`PIXEL_EDGE_OUT_WORDS`] = 8 words: `[Y(4), Cb(1), Cr(1), Cb_right(1), Cr_right(1)]`.
pub fn pixel_edge_gate() -> WordCircuit {
    compile_words(PIXEL_EDGE_IN_WORDS, PIXEL_EDGE_OUT_WORDS, |env, inp| {
        static RGB_YCC_EDGE_TMPL: std::sync::OnceLock<crate::PureTemplate> = std::sync::OnceLock::new();

        let mode_base = 128 * PIXEL_IN_WORDS;
        let keep_x: [BitExpr; 7] = std::array::from_fn(|i| inp[mode_base + i]);
        let keep_y: [BitExpr; 7] = std::array::from_fn(|i| inp[mode_base + 7 + i]);
        let replicate = inp[mode_base + 14];

        let mut errs = Vec::with_capacity(13 + (128 - 15));
        for i in 0..6 {
            let nx = env.not(keep_x[i]);
            errs.push(env.and(nx, keep_x[i + 1]));
            let ny = env.not(keep_y[i]);
            errs.push(env.and(ny, keep_y[i + 1]));
        }
        errs.push(env.and(replicate, keep_x[1]));
        errs.extend_from_slice(&inp[mode_base + 15..128 * PIXEL_EDGE_IN_WORDS]);
        let mode_err = env.or_many(&errs);
        env.assert_zero(mode_err);

        let mut y = [[env.zero(); 8]; 256];
        for b in 0..4 {
            let (bv, bh) = (b / 2, b % 2);
            for i in 0..64 {
                y[(8 * bv + i / 8) * 16 + 8 * bh + i % 8] = byte_at(inp, PIX_WORDS * b, i);
            }
        }
        let mut up = Vec::with_capacity(2);
        for comp in 0..2 {
            let base = 4 * PIX_WORDS + comp * (PIX_WORDS + 8);
            let block: [[BitExpr; 8]; 64] = std::array::from_fn(|i| byte_at(inp, base, i));
            let h = base + PIX_WORDS;
            let halo = H2v2Halo {
                top_row: std::array::from_fn(|c| byte_at(inp, h, c)),
                bottom_row: std::array::from_fn(|c| byte_at(inp, h + 1, c)),
                left_col: std::array::from_fn(|r| byte_at(inp, h + 2, r)),
                right_col: std::array::from_fn(|r| byte_at(inp, h + 3, r)),
                top_left: byte_at(inp, h + 4, 8),
                top_right: byte_at(inp, h + 5, 8),
                bottom_left: byte_at(inp, h + 6, 8),
                bottom_right: byte_at(inp, h + 7, 8),
            };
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
            for row in &mut tile {
                for tx in 2..=9 {
                    let keep = keep_x[tx.min(8) - 2];
                    let prev = row[tx - 1];
                    let cur = row[tx];
                    let mut m: [BitExpr; 8] = std::array::from_fn(|u| env.mux(keep, cur[u], prev[u]));
                    if tx == 5 || tx == 9 {
                        env.materialize_if_heavy(&mut m, 4);
                    }
                    row[tx] = m;
                }
            }
            for ty in 2..=9 {
                let keep = keep_y[ty.min(8) - 2];
                for tx in 0..10 {
                    let prev = tile[ty - 1][tx];
                    let cur = tile[ty][tx];
                    let mut m: [BitExpr; 8] = std::array::from_fn(|u| env.mux(keep, cur[u], prev[u]));
                    if ty == 5 || ty == 9 {
                        env.materialize_if_heavy(&mut m, 4);
                    }
                    tile[ty][tx] = m;
                }
            }
            let fancy = upsample_h2v2_from_tile(env, &tile);
            let mut u: Vec<[BitExpr; 8]> = (0..256)
                .map(|i| {
                    let (yy, xx) = (i / 16, i % 16);
                    let rep = tile[(yy / 2) + 1][(xx / 2) + 1];
                    let fn_px = fancy[i];
                    std::array::from_fn(|u_bit| env.mux(replicate, rep[u_bit], fn_px[u_bit]))
                })
                .collect();
            break_byte_cascade_with(env, &mut u, PIXEL_UPSAMPLE_MAT_THRESHOLD);
            up.push(u);
        }
        let rgb: Vec<[[BitExpr; 8]; 3]> = (0..256).map(|i| ycbcr_to_rgb(env, &y[i], &up[0][i], &up[1][i])).collect();

        let mut y_tile = [[env.zero(); 8]; 64];
        let mut cb_tile = [[env.zero(); 8]; 64];
        let mut cr_tile = [[env.zero(); 8]; 64];
        for r in 0..8 {
            for c in 0..8 {
                let box_rgb: [[BitExpr; 8]; 3] = std::array::from_fn(|ch| {
                    let mut heap = BitHeap::new(10);
                    for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        heap.add_unsigned_shifted(&rgb[(2 * r + dy) * 16 + 2 * c + dx][ch], 0);
                    }
                    heap.add_const(2);
                    heap.reduce_drop_low(env, 2).try_into().expect("8-bit edge box rgb")
                });
                let [yy, cb, cr] = stamp_rgb_to_ycbcr(env, &RGB_YCC_EDGE_TMPL, &box_rgb);
                y_tile[8 * r + c] = yy;
                cb_tile[8 * r + c] = cb;
                cr_tile[8 * r + c] = cr;
            }
        }

        // Replicate valid pixels horizontally (from cw_mcu - 1 across cw_mcu..8) and vertically
        // (from ch_mcu - 1 across ch_mcu..8) across all three 8x8 planes.
        for plane in [&mut y_tile, &mut cb_tile, &mut cr_tile] {
            for r in 0..8 {
                for c in 1..8 {
                    let keep = keep_x[c - 1];
                    let prev = plane[8 * r + c - 1];
                    let cur = plane[8 * r + c];
                    let mut m: [BitExpr; 8] = std::array::from_fn(|u| env.mux(keep, cur[u], prev[u]));
                    if c == 4 || c == 7 {
                        env.materialize_if_heavy(&mut m, 4);
                    }
                    plane[8 * r + c] = m;
                }
            }
            for r in 1..8 {
                let keep = keep_y[r - 1];
                for c in 0..8 {
                    let prev = plane[8 * (r - 1) + c];
                    let cur = plane[8 * r + c];
                    let mut m: [BitExpr; 8] = std::array::from_fn(|u| env.mux(keep, cur[u], prev[u]));
                    if r == 4 || r == 7 {
                        env.materialize_if_heavy(&mut m, 4);
                    }
                    plane[8 * r + c] = m;
                }
            }
        }

        let mut cb_ds = downsample_h2v2_tile(env, &cb_tile);
        let mut cr_ds = downsample_h2v2_tile(env, &cr_tile);
        let mut cb_r_pairs = downsample_h2v2_right_pairs(env, &cb_tile);
        let mut cr_r_pairs = downsample_h2v2_right_pairs(env, &cr_tile);

        // Post-downsample vertical replication: downsampled rows dr >= ceil(ch_mcu / 2) replicate
        // row ceil(ch_mcu / 2) - 1 (matching libjpeg's expand_bottom_edge on downsampled chroma).
        for ds in [&mut cb_ds, &mut cr_ds] {
            for dr in 1..4 {
                let keep = keep_y[2 * dr - 1];
                for c in 0..4 {
                    let prev = ds[4 * (dr - 1) + c];
                    let cur = ds[4 * dr + c];
                    ds[4 * dr + c] = std::array::from_fn(|u| env.mux(keep, cur[u], prev[u]));
                }
            }
        }
        for pairs in [&mut cb_r_pairs, &mut cr_r_pairs] {
            for dr in 1..4 {
                let keep = keep_y[2 * dr - 1];
                for k in 0..2 {
                    let prev = pairs[dr - 1][k];
                    let cur = pairs[dr][k];
                    pairs[dr][k] = std::array::from_fn(|u| env.mux(keep, cur[u], prev[u]));
                }
            }
        }

        let mut out = Vec::with_capacity(128 * PIXEL_EDGE_OUT_WORDS);
        for px in &y_tile {
            out.extend_from_slice(px);
        }
        for px in &cb_ds {
            out.extend_from_slice(px);
        }
        for px in &cr_ds {
            out.extend_from_slice(px);
        }
        for pairs in [&cb_r_pairs, &cr_r_pairs] {
            for row in pairs {
                out.extend_from_slice(&row[0]);
                out.extend_from_slice(&row[1]);
                out.extend_from_slice(&row[0]);
                out.extend_from_slice(&row[1]);
            }
        }
        out
    })
}

// ---------------------------------------------------------------------------
// Per-block FDCT + quantization encode gates
// ---------------------------------------------------------------------------

/// Cached photo-independent prefix of a single-block FDCT+quantize gate: the input wires and
/// the `8x8` `islow` FDCT (plus any bottom-edge chroma replication muxes), leaving only the
/// DQT-dependent quantization check and optional dummy-block check to append per table.
struct FdctPrefix {
    tape: crate::TapeBuf,
    next_wire: u32,
    witness_count: usize,
    and_count: usize,
    internal_mat_count: usize,
    constraint_count: usize,
    tape_inputs: u32,
    inp: Vec<BitExpr>,
    fdct: [Vec<BitExpr>; 64],
}

fn record_fdct_prefix<F>(in_words: usize, build_block: F) -> FdctPrefix
where
    F: FnOnce(&mut CircuitEnv<'_>, &[BitExpr]) -> [[BitExpr; 8]; 64],
{
    let mut env = CircuitEnv::new_tape(60_000);
    let inp: Vec<BitExpr> = (0..128 * in_words).map(|_| env.fresh_tape_input()).collect();
    let blk = build_block(&mut env, &inp);
    let mut d = fdct_block(&mut env, &blk);
    for coeff in d.iter_mut() {
        materialize_fdct_coeff(&mut env, coeff);
    }
    let fdct: [Vec<BitExpr>; 64] = d.map(|w| w.to_vec());
    let (tape, next_wire, witness_count, and_count, internal_mat_count, constraint_count, tape_inputs) =
        env.into_tape_state();
    FdctPrefix {
        tape,
        next_wire,
        witness_count,
        and_count,
        internal_mat_count,
        constraint_count,
        tape_inputs,
        inp,
        fdct,
    }
}

fn cached_fdct_y_prefix(with_dummy: bool) -> &'static FdctPrefix {
    static PLAIN: std::sync::OnceLock<FdctPrefix> = std::sync::OnceLock::new();
    static DUMMY: std::sync::OnceLock<FdctPrefix> = std::sync::OnceLock::new();
    let cell = if with_dummy { &DUMMY } else { &PLAIN };
    let in_words = if with_dummy { FDCT_Y_DUMMY_IN_WORDS } else { FDCT_Y_IN_WORDS };
    cell.get_or_init(|| {
        record_fdct_prefix(in_words, |_env, inp| {
            std::array::from_fn(|i| byte_at(inp, 0, i))
        })
    })
}

fn cached_fdct_c_prefix(with_bottom_edge: bool) -> &'static FdctPrefix {
    static PLAIN: std::sync::OnceLock<FdctPrefix> = std::sync::OnceLock::new();
    static EDGE: std::sync::OnceLock<FdctPrefix> = std::sync::OnceLock::new();
    let cell = if with_bottom_edge { &EDGE } else { &PLAIN };
    let in_words = if with_bottom_edge { FDCT_C_EDGE_IN_WORDS } else { FDCT_C_IN_WORDS };
    cell.get_or_init(|| {
        record_fdct_prefix(in_words, |env, inp| {
            let has_bottom = with_bottom_edge.then(|| inp[128 * FDCT_C_IN_WORDS]);
            let mut blk = [[env.zero(); 8]; 64];
            for r in 0..4 {
                for c in 0..4 {
                    blk[8 * r + c] = byte_at(inp, 0, 4 * r + c);
                    blk[8 * r + 4 + c] = byte_at(inp, 1, 4 * r + c);
                }
            }
            for r in 0..4 {
                for c in 0..4 {
                    let q10 = byte_at(inp, 2, 4 * r + c);
                    let q11 = byte_at(inp, 3, 4 * r + c);
                    if let Some(hb) = has_bottom {
                        let rep0 = byte_at(inp, 0, 12 + c);
                        let rep1 = byte_at(inp, 1, 12 + c);
                        blk[8 * (4 + r) + c] = std::array::from_fn(|u| env.mux(hb, q10[u], rep0[u]));
                        blk[8 * (4 + r) + 4 + c] = std::array::from_fn(|u| env.mux(hb, q11[u], rep1[u]));
                    } else {
                        blk[8 * (4 + r) + c] = q10;
                        blk[8 * (4 + r) + 4 + c] = q11;
                    }
                }
            }
            blk
        })
    })
}

fn cached_fdct_c_422_prefix(with_bottom_edge: bool) -> &'static FdctPrefix {
    static PLAIN: std::sync::OnceLock<FdctPrefix> = std::sync::OnceLock::new();
    static EDGE: std::sync::OnceLock<FdctPrefix> = std::sync::OnceLock::new();
    let cell = if with_bottom_edge { &EDGE } else { &PLAIN };
    let in_words = if with_bottom_edge { FDCT_C_422_EDGE_IN_WORDS } else { FDCT_C_422_IN_WORDS };
    cell.get_or_init(|| {
        record_fdct_prefix(in_words, |env, inp| {
            let has_bottom = with_bottom_edge.then(|| inp[128 * FDCT_C_422_IN_WORDS]);
            let mut blk = [[env.zero(); 8]; 64];
            // Words 0..8: [Q00_top, Q00_bot, Q01_top, Q01_bot, Q10_top, Q10_bot, Q11_top, Q11_bot],
            // each holding 2 chroma rows x 4 cols in bytes 0..8.
            for r in 0..2 {
                for c in 0..4 {
                    blk[8 * r + c] = byte_at(inp, 0, 4 * r + c);
                    blk[8 * (2 + r) + c] = byte_at(inp, 1, 4 * r + c);
                    blk[8 * r + 4 + c] = byte_at(inp, 2, 4 * r + c);
                    blk[8 * (2 + r) + 4 + c] = byte_at(inp, 3, 4 * r + c);
                }
            }
            for r in 0..2 {
                for c in 0..4 {
                    let q10_t = byte_at(inp, 4, 4 * r + c);
                    let q10_b = byte_at(inp, 5, 4 * r + c);
                    let q11_t = byte_at(inp, 6, 4 * r + c);
                    let q11_b = byte_at(inp, 7, 4 * r + c);
                    if let Some(hb) = has_bottom {
                        let rep0 = byte_at(inp, 1, 4 + c);
                        let rep1 = byte_at(inp, 3, 4 + c);
                        blk[8 * (4 + r) + c] = std::array::from_fn(|u| env.mux(hb, q10_t[u], rep0[u]));
                        blk[8 * (6 + r) + c] = std::array::from_fn(|u| env.mux(hb, q10_b[u], rep0[u]));
                        blk[8 * (4 + r) + 4 + c] = std::array::from_fn(|u| env.mux(hb, q11_t[u], rep1[u]));
                        blk[8 * (6 + r) + 4 + c] = std::array::from_fn(|u| env.mux(hb, q11_b[u], rep1[u]));
                    } else {
                        blk[8 * (4 + r) + c] = q10_t;
                        blk[8 * (6 + r) + c] = q10_b;
                        blk[8 * (4 + r) + 4 + c] = q11_t;
                        blk[8 * (6 + r) + 4 + c] = q11_b;
                    }
                }
            }
            blk
        })
    })
}

fn cached_fdct_4tile_dummy_prefix() -> &'static FdctPrefix {
    static DUMMY: std::sync::OnceLock<FdctPrefix> = std::sync::OnceLock::new();
    DUMMY.get_or_init(|| {
        record_fdct_prefix(FDCT_4TILE_MODE_IN_WORDS, |env, inp| {
            let mut blk = [[env.zero(); 8]; 64];
            for r in 0..4 {
                for c in 0..4 {
                    blk[8 * r + c] = byte_at(inp, 0, 4 * r + c);
                    blk[8 * r + 4 + c] = byte_at(inp, 1, 4 * r + c);
                    blk[8 * (4 + r) + c] = byte_at(inp, 2, 4 * r + c);
                    blk[8 * (4 + r) + 4 + c] = byte_at(inp, 3, 4 * r + c);
                }
            }
            blk
        })
    })
}

fn cached_fdct_4tile_edge_prefix() -> &'static FdctPrefix {
    static EDGE: std::sync::OnceLock<FdctPrefix> = std::sync::OnceLock::new();
    EDGE.get_or_init(|| {
        record_fdct_prefix(FDCT_4TILE_MODE_IN_WORDS, |env, inp| {
            let mode_base = 128 * FDCT_4TILE_IN_WORDS;
            let keep_x: [BitExpr; 7] = std::array::from_fn(|i| inp[mode_base + i]);
            let keep_y: [BitExpr; 7] = std::array::from_fn(|i| inp[mode_base + 7 + i]);

            let mut blk = [[env.zero(); 8]; 64];
            for r in 0..4 {
                for c in 0..4 {
                    blk[8 * r + c] = byte_at(inp, 0, 4 * r + c);
                    blk[8 * r + 4 + c] = byte_at(inp, 1, 4 * r + c);
                    blk[8 * (4 + r) + c] = byte_at(inp, 2, 4 * r + c);
                    blk[8 * (4 + r) + 4 + c] = byte_at(inp, 3, 4 * r + c);
                }
            }
            // Horizontal edge replication matching `expand_edges`: columns >= vw copy column vw - 1.
            for r in 0..8 {
                for c in 1..8 {
                    let prev = blk[8 * r + c - 1];
                    let cur = blk[8 * r + c];
                    blk[8 * r + c] = std::array::from_fn(|u| env.mux(keep_x[c - 1], cur[u], prev[u]));
                }
            }
            // Vertical edge replication matching `expand_edges`: rows >= vh copy row vh - 1.
            for r in 1..8 {
                for c in 0..8 {
                    let prev = blk[8 * (r - 1) + c];
                    let cur = blk[8 * r + c];
                    blk[8 * r + c] = std::array::from_fn(|u| env.mux(keep_y[r - 1], cur[u], prev[u]));
                }
            }
            blk
        })
    })
}

/// One output 8x8 block assembled from four `4x4` tile words `[T00, T01, T10, T11]` (`in_0..in_3`),
/// `islow` FDCT, and constant-table quantization check against six output coefficient words
/// (`in_4..in_9`, `q` in zig-zag order), with edge/dummy handling selected by `mode`.
pub fn fdct_quant_4tile_gate(q: &[u16; 64], mode: FourTileMode) -> WordCircuit {
    match mode {
        FourTileMode::Plain => return fdct_quant_c_gate(q, false),
        FourTileMode::BottomHalfOnly => return fdct_quant_c_gate(q, true),
        FourTileMode::DummyOnly | FourTileMode::Edge { .. } => {}
    }
    let t8: [u8; 64] = q.map(|v| u8::try_from(v).expect("an 8-bit quantization entry"));
    assert!(t8.iter().all(|&v| v >= 1), "an 8-bit quantization entry");
    let pfx = match mode {
        FourTileMode::DummyOnly => cached_fdct_4tile_dummy_prefix(),
        FourTileMode::Edge { .. } => cached_fdct_4tile_edge_prefix(),
        FourTileMode::Plain | FourTileMode::BottomHalfOnly => unreachable!(),
    };
    let mut env = CircuitEnv::from_tape_state(
        pfx.tape.clone(),
        pfx.next_wire,
        pfx.witness_count,
        pfx.and_count,
        pfx.internal_mat_count,
        pfx.constraint_count,
        pfx.tape_inputs,
    );
    let coef_start = 128 * 4;
    let cb = &pfx.inp[coef_start..coef_start + COEF_BITS_PER_BLOCK];
    let q_err = quantize_block_const_err(&mut env, &pfx.fdct, cb, &t8);
    let mode_base = 128 * FDCT_4TILE_IN_WORDS;

    let dummy_check = |env: &mut CircuitEnv<'_>, is_dummy: BitExpr| -> BitExpr {
        let mut d_errs = Vec::with_capacity(COEF_BITS_PER_BLOCK);
        for t in 0..DC_BITS {
            d_errs.push(env.xor2(cb[t], pfx.inp[t]));
        }
        d_errs.extend_from_slice(&cb[DC_BITS..COEF_BITS_PER_BLOCK]);
        let dummy_err = env.or_many(&d_errs);
        env.mux(is_dummy, dummy_err, q_err)
    };

    match mode {
        FourTileMode::DummyOnly => {
            let is_dummy = pfx.inp[mode_base];
            let blk_err = dummy_check(&mut env, is_dummy);
            let mut errs = Vec::with_capacity(128);
            errs.push(blk_err);
            errs.extend_from_slice(&pfx.inp[mode_base + 1..128 * FDCT_4TILE_MODE_IN_WORDS]);
            let err = env.or_many(&errs);
            env.assert_zero(err);
        }
        FourTileMode::Edge { allow_dummy } => {
            let keep_x: [BitExpr; 7] = std::array::from_fn(|i| pfx.inp[mode_base + i]);
            let keep_y: [BitExpr; 7] = std::array::from_fn(|i| pfx.inp[mode_base + 7 + i]);
            let is_dummy = pfx.inp[mode_base + 14];

            let mut errs = Vec::with_capacity(140);
            for i in 0..6 {
                let nx = env.not(keep_x[i]);
                errs.push(env.and(nx, keep_x[i + 1]));
                let ny = env.not(keep_y[i]);
                errs.push(env.and(ny, keep_y[i + 1]));
            }
            if allow_dummy {
                errs.push(env.and(is_dummy, keep_x[0]));
                errs.push(env.and(is_dummy, keep_y[0]));
                errs.push(dummy_check(&mut env, is_dummy));
                errs.extend_from_slice(&pfx.inp[mode_base + 15..128 * FDCT_4TILE_MODE_IN_WORDS]);
            } else {
                errs.push(q_err);
                errs.extend_from_slice(&pfx.inp[mode_base + 14..128 * FDCT_4TILE_MODE_IN_WORDS]);
            }
            let err = env.or_many(&errs);
            env.assert_zero(err);
        }
        FourTileMode::Plain | FourTileMode::BottomHalfOnly => unreachable!(),
    }
    let (tape, _, n_witness, ands, mats, cons, _) = env.into_tape_state();
    replay_word_tape(FDCT_4TILE_MODE_IN_WORDS, 0, n_witness, ands, mats, cons, &tape, &[])
}

/// One output luma block's `islow` FDCT and constant-table quantization check against six output
/// coefficient words (`q` in zig-zag order).
///
/// When `with_dummy` is `true`, input word `in_10` is a 1-bit selector `is_dummy` (upper bits
/// `1..128` asserted zero): when `is_dummy == 0`, enforces exact FDCT+quantization of `in_0..in_3`
/// against `in_4..in_9`; when `is_dummy == 1`, enforces that `in_4..in_9` is a dummy luma block
/// matching `prev_dc` in `in_0[0..12]` with all AC bits `12..705` equal to zero.
pub fn fdct_quant_y_gate(q: &[u16; 64], with_dummy: bool) -> WordCircuit {
    let t8: [u8; 64] = q.map(|v| u8::try_from(v).expect("an 8-bit quantization entry"));
    assert!(t8.iter().all(|&v| v >= 1), "an 8-bit quantization entry");
    let pfx = cached_fdct_y_prefix(with_dummy);
    let mut env = CircuitEnv::from_tape_state(
        pfx.tape.clone(),
        pfx.next_wire,
        pfx.witness_count,
        pfx.and_count,
        pfx.internal_mat_count,
        pfx.constraint_count,
        pfx.tape_inputs,
    );
    let coef_start = 128 * PIX_WORDS;
    let cb = &pfx.inp[coef_start..coef_start + COEF_BITS_PER_BLOCK];
    let q_err = quantize_block_const_err(&mut env, &pfx.fdct, cb, &t8);
    if with_dummy {
        let mode_base = 128 * FDCT_Y_IN_WORDS;
        let is_dummy = pfx.inp[mode_base];
        let mut d_errs = Vec::with_capacity(COEF_BITS_PER_BLOCK);
        for t in 0..DC_BITS {
            d_errs.push(env.xor2(cb[t], pfx.inp[t]));
        }
        d_errs.extend_from_slice(&cb[DC_BITS..COEF_BITS_PER_BLOCK]);
        let dummy_err = env.or_many(&d_errs);
        let blk_err = env.mux(is_dummy, dummy_err, q_err);
        let mut errs = Vec::with_capacity(128);
        errs.push(blk_err);
        errs.extend_from_slice(&pfx.inp[mode_base + 1..128 * FDCT_Y_DUMMY_IN_WORDS]);
        let err = env.or_many(&errs);
        env.assert_zero(err);
    } else {
        env.assert_zero(q_err);
    }
    let in_words = if with_dummy { FDCT_Y_DUMMY_IN_WORDS } else { FDCT_Y_IN_WORDS };
    let (tape, _, n_witness, ands, mats, cons, _) = env.into_tape_state();
    replay_word_tape(in_words, 0, n_witness, ands, mats, cons, &tape, &[])
}

/// One output chroma block's assembly from four `4x4` quadrants (`in_0..in_3` = `[Q00, Q01, Q10,
/// Q11]`), `islow` FDCT, and constant-table quantization check against six output coefficient
/// words (`in_4..in_9`, `q` in zig-zag order).
///
/// When `with_bottom_edge` is `true`, input word `in_10` is a 1-bit selector `has_bottom` (upper
/// bits `1..128` asserted zero): when `has_bottom == 0`, rows `4..8` replicate row 3 of `Q00`
/// and `Q01` (`in_2` and `in_3` are ignored).
pub fn fdct_quant_c_gate(q: &[u16; 64], with_bottom_edge: bool) -> WordCircuit {
    let t8: [u8; 64] = q.map(|v| u8::try_from(v).expect("an 8-bit quantization entry"));
    assert!(t8.iter().all(|&v| v >= 1), "an 8-bit quantization entry");
    let pfx = cached_fdct_c_prefix(with_bottom_edge);
    let mut env = CircuitEnv::from_tape_state(
        pfx.tape.clone(),
        pfx.next_wire,
        pfx.witness_count,
        pfx.and_count,
        pfx.internal_mat_count,
        pfx.constraint_count,
        pfx.tape_inputs,
    );
    let coef_start = 128 * 4;
    let cb = &pfx.inp[coef_start..coef_start + COEF_BITS_PER_BLOCK];
    let q_err = quantize_block_const_err(&mut env, &pfx.fdct, cb, &t8);
    if with_bottom_edge {
        let mode_base = 128 * FDCT_C_IN_WORDS;
        let mut errs = Vec::with_capacity(128);
        errs.push(q_err);
        errs.extend_from_slice(&pfx.inp[mode_base + 1..128 * FDCT_C_EDGE_IN_WORDS]);
        let err = env.or_many(&errs);
        env.assert_zero(err);
    } else {
        env.assert_zero(q_err);
    }
    let in_words = if with_bottom_edge { FDCT_C_EDGE_IN_WORDS } else { FDCT_C_IN_WORDS };
    let (tape, _, n_witness, ands, mats, cons, _) = env.into_tape_state();
    replay_word_tape(in_words, 0, n_witness, ands, mats, cons, &tape, &[])
}

/// One 4:2:2 output chroma block's assembly from eight `4x2` half-quadrant words (`in_0..in_7`,
/// bytes `0..8` of each), `islow` FDCT, and constant-table quantization check against six output
/// coefficient words (`in_8..in_13`, `q` in zig-zag order), with optional 1-bit `has_bottom`
/// selector at `in_14`.
pub fn fdct_quant_c_422_gate(q: &[u16; 64], with_bottom_edge: bool) -> WordCircuit {
    let t8: [u8; 64] = q.map(|v| u8::try_from(v).expect("an 8-bit quantization entry"));
    assert!(t8.iter().all(|&v| v >= 1), "an 8-bit quantization entry");
    let pfx = cached_fdct_c_422_prefix(with_bottom_edge);
    let mut env = CircuitEnv::from_tape_state(
        pfx.tape.clone(),
        pfx.next_wire,
        pfx.witness_count,
        pfx.and_count,
        pfx.internal_mat_count,
        pfx.constraint_count,
        pfx.tape_inputs,
    );
    let coef_start = 128 * 8;
    let cb = &pfx.inp[coef_start..coef_start + COEF_BITS_PER_BLOCK];
    let q_err = quantize_block_const_err(&mut env, &pfx.fdct, cb, &t8);
    if with_bottom_edge {
        let mode_base = 128 * FDCT_C_422_IN_WORDS;
        let mut errs = Vec::with_capacity(128);
        errs.push(q_err);
        errs.extend_from_slice(&pfx.inp[mode_base + 1..128 * FDCT_C_422_EDGE_IN_WORDS]);
        let err = env.or_many(&errs);
        env.assert_zero(err);
    } else {
        env.assert_zero(q_err);
    }
    let in_words = if with_bottom_edge { FDCT_C_422_EDGE_IN_WORDS } else { FDCT_C_422_IN_WORDS };
    let (tape, _, n_witness, ands, mats, cons, _) = env.into_tape_state();
    replay_word_tape(in_words, 0, n_witness, ands, mats, cons, &tape, &[])
}

// ---------------------------------------------------------------------------
// Halo wiring
// ---------------------------------------------------------------------------

/// Where one halo word of a chroma block comes from: the MCU and its edge word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HaloSource {
    pub mcu: usize,
    pub edge: usize,
}

/// The eight halo words of the chroma block of MCU `(mx, my)` in a `cols x rows` MCU grid
/// (4:2:0, whole MCUs), in the order `[top, bottom, left, right, top-left, top-right,
/// bottom-left, bottom-right]`. A neighbour sample outside the image is the nearest sample
/// inside it (libjpeg's edge replication: context rows at the top and bottom, the
/// `4 * colsum` edge columns of `h2v2_fancy_upsample`).
pub fn halo_sources(mx: usize, my: usize, cols: usize, rows: usize) -> [HaloSource; 8] {
    // The block holding the clamped chroma sample (x, y) and the sample's local position.
    let at = |x: isize, y: isize| -> (usize, usize, usize) {
        let x = x.clamp(0, 8 * cols as isize - 1) as usize;
        let y = y.clamp(0, 8 * rows as isize - 1) as usize;
        ((y / 8) * cols + x / 8, y % 8, x % 8)
    };
    let (x0, y0) = (8 * mx as isize, 8 * my as isize);
    let row = |y: isize| {
        let (m, r, _) = at(x0, y);
        HaloSource { mcu: m, edge: if r == 0 { EDGE_R0 } else { assert_eq!(r, 7); EDGE_R7 } }
    };
    let col = |x: isize| {
        let (m, _, c) = at(x, y0);
        HaloSource { mcu: m, edge: if c == 0 { EDGE_C0 } else { assert_eq!(c, 7); EDGE_C7 } }
    };
    let corner = |x: isize, y: isize| {
        let (m, r, c) = at(x, y);
        let edge = match (r, c) {
            (0, 0) => EDGE_R0,
            (7, 7) => EDGE_R7,
            (7, 0) => EDGE_C0,
            (0, 7) => EDGE_C7,
            _ => unreachable!("a halo corner is a block corner"),
        };
        HaloSource { mcu: m, edge }
    };
    [
        row(y0 - 1),
        row(y0 + 8),
        col(x0 - 1),
        col(x0 + 8),
        corner(x0 - 1, y0 - 1),
        corner(x0 + 8, y0 - 1),
        corner(x0 - 1, y0 + 8),
        corner(x0 + 8, y0 + 8),
    ]
}

// ---------------------------------------------------------------------------
// Native evaluations on words
// ---------------------------------------------------------------------------

/// Bits `at..at + n` (`n <= 64`) of consecutive words.
pub fn word_bits(words: &[u128], at: usize, n: usize) -> u64 {
    let (w, s) = (at / 128, at % 128);
    let mut v = words[w] >> s;
    if s + n > 128 {
        v |= words[w + 1] << (128 - s);
    }
    (v & ((1u128 << n) - 1)) as u64
}

/// Pack bytes into words (byte `i` at bits `8 i ..`).
pub fn pack_bytes(bytes: &[u8]) -> Vec<u128> {
    let mut w = vec![0u128; bytes.len().div_ceil(16)];
    for (i, &b) in bytes.iter().enumerate() {
        w[i / 16] |= (b as u128) << (8 * (i % 16));
    }
    w
}

/// Byte `i` of consecutive words.
pub fn byte_of(words: &[u128], i: usize) -> u8 {
    (words[i / 16] >> (8 * (i % 16))) as u8
}

/// The zig-zag coefficients of a coefficient-word group (slot 0 read as sign-magnitude with
/// 11 magnitude bits; the AC slots with 10).
pub fn coef_from_words(words: &[u128]) -> [i16; 64] {
    std::array::from_fn(|k| {
        let at = coef_bit(k);
        let sign = word_bits(words, at, 1) == 1;
        let mag = word_bits(words, at + 1, if k == 0 { 11 } else { 10 }) as i16;
        if sign { -mag } else { mag }
    })
}

/// The edge words of a block of 64 samples.
pub fn edge_words(px: &[u8; 64]) -> [u128; EDGE_WORDS] {
    let pick = |line: [usize; 8], corner: usize| -> u128 {
        let mut b = [0u8; 16];
        for (j, i) in line.into_iter().enumerate() {
            b[j] = px[i];
        }
        b[8] = px[corner];
        pack_bytes(&b)[0]
    };
    [
        pick(std::array::from_fn(|c| c), 0),
        pick(std::array::from_fn(|c| 56 + c), 63),
        pick(std::array::from_fn(|r| 8 * r), 56),
        pick(std::array::from_fn(|r| 8 * r + 7), 7),
    ]
}

/// The dequantized natural-order block of [`dequant_idct_gate`]'s inputs, or the first entry
/// outside the range.
pub fn dequantize_words(inp: &[u128], q: &[u16; 64], blk: usize) -> Result<[i32; 64], String> {
    assert_eq!(inp.len(), DQ_IN_WORDS);
    let c = coef_from_words(&inp[..COEF_WORDS]);
    let dc_raw = word_bits(&inp[COEF_WORDS..], DC_BITS * blk, DC_BITS) as i32;
    let dc = if dc_raw >= 1 << (DC_BITS - 1) { dc_raw - (1 << DC_BITS) } else { dc_raw };
    let mut out = [0i32; 64];
    for z in 0..64 {
        let v = if z == 0 { dc } else { c[z] as i32 } * q[z] as i32;
        if v.unsigned_abs() > DQ_MAX {
            return Err(format!("dequantized coefficient {v} (zig-zag slot {z}) outside [-{DQ_MAX}, {DQ_MAX}]"));
        }
        out[ZIGZAG_TO_NATURAL[z]] = v;
    }
    Ok(out)
}

/// Native [`dequant_idct_gate`]: the output words, or the range error.
pub fn dequant_idct_native(inp: &[u128], q: &[u16; 64], blk: usize, edges: bool) -> Result<Vec<u128>, String> {
    let px = idct_islow(&dequantize_words(inp, q, blk)?);
    let mut out = pack_bytes(&px);
    if edges {
        out.extend(edge_words(&px));
    }
    Ok(out)
}

/// Native [`dequant_idct_4x4_gate`]: the single 128-bit word of 16 row-major 4x4 samples,
/// or the range error.
pub fn dequant_idct_4x4_native(inp: &[u128], q: &[u16; 64], blk: usize) -> Result<u128, String> {
    let tile = idct_4x4(&dequantize_words(inp, q, blk)?);
    Ok(pack_bytes(&tile)[0])
}

fn downsample_h2v2_tile_native(tile: &[u8; 64]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for r in 0..4 {
        let r0 = (2 * r) * 8;
        let r1 = (2 * r + 1) * 8;
        for c in 0..4 {
            let bias = 1u32 + (c & 1) as u32;
            let s = tile[r0 + 2 * c] as u32
                + tile[r0 + 2 * c + 1] as u32
                + tile[r1 + 2 * c] as u32
                + tile[r1 + 2 * c + 1] as u32
                + bias;
            out[4 * r + c] = (s >> 2) as u8;
        }
    }
    out
}

fn downsample_h2v2_right_col_native(tile: &[u8; 64]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for dr in 0..4 {
        let s = tile[(2 * dr) * 8 + 7] as u32 + tile[(2 * dr + 1) * 8 + 7] as u32;
        let e0 = (s >> 1) as u8;
        let e1 = ((s + 1) >> 1) as u8;
        out[4 * dr] = e0;
        out[4 * dr + 1] = e1;
        out[4 * dr + 2] = e0;
        out[4 * dr + 3] = e1;
    }
    out
}

fn downsample_h2v2_half_tile_native(tile: &[u8; 32]) -> [u8; 8] {
    let mut out = [0u8; 8];
    for r in 0..2 {
        let r0 = (2 * r) * 8;
        let r1 = (2 * r + 1) * 8;
        for c in 0..4 {
            let bias = 1u32 + (c & 1) as u32;
            let s = tile[r0 + 2 * c] as u32
                + tile[r0 + 2 * c + 1] as u32
                + tile[r1 + 2 * c] as u32
                + tile[r1 + 2 * c + 1] as u32
                + bias;
            out[4 * r + c] = (s >> 2) as u8;
        }
    }
    out
}

fn downsample_h2v2_half_right_col_native(tile: &[u8; 32]) -> [u8; 8] {
    let mut out = [0u8; 8];
    for dr in 0..2 {
        let s = tile[(2 * dr) * 8 + 7] as u32 + tile[(2 * dr + 1) * 8 + 7] as u32;
        let e0 = (s >> 1) as u8;
        let e1 = ((s + 1) >> 1) as u8;
        out[4 * dr] = e0;
        out[4 * dr + 1] = e1;
        out[4 * dr + 2] = e0;
        out[4 * dr + 3] = e1;
    }
    out
}

/// Native [`pixel_gate`]: `[Y(4), Cb_4x4(1), Cr_4x4(1)]` (`PIXEL_OUT_WORDS` = 6 words).
pub fn pixel_native(inp: &[u128]) -> Vec<u128> {
    assert_eq!(inp.len(), PIXEL_IN_WORDS);
    let mut up = Vec::with_capacity(2);
    for comp in 0..2 {
        let base = 4 * PIX_WORDS + comp * (PIX_WORDS + 8);
        let h = base + PIX_WORDS;
        let hb = |k: usize, i: usize| byte_of(&inp[h + k..h + k + 1], i);
        let tile: [[u8; 10]; 10] = std::array::from_fn(|ty| {
            std::array::from_fn(|tx| match (ty, tx) {
                (0, 0) => hb(4, 8),
                (0, 9) => hb(5, 8),
                (9, 0) => hb(6, 8),
                (9, 9) => hb(7, 8),
                (0, x) => hb(0, x - 1),
                (9, x) => hb(1, x - 1),
                (y, 0) => hb(2, y - 1),
                (y, 9) => hb(3, y - 1),
                (y, x) => byte_of(&inp[base..base + PIX_WORDS], 8 * (y - 1) + x - 1),
            })
        });
        up.push(upsample_h2v2_tile(&tile));
    }
    let ycc_rgb = YccRgbTables::new();
    let rgb_ycc = RgbYccTables::new();
    let rgb: Vec<[u8; 3]> = (0..256)
        .map(|i| {
            let (yy, xx) = (i / 16, i % 16);
            let b = (yy / 8) * 2 + xx / 8;
            let y = byte_of(&inp[PIX_WORDS * b..PIX_WORDS * (b + 1)], 8 * (yy % 8) + xx % 8);
            ycc_rgb.ycc_to_rgb(y, up[0][i], up[1][i])
        })
        .collect();
    let mut y_tile = [0u8; 64];
    let mut cb_tile = [0u8; 64];
    let mut cr_tile = [0u8; 64];
    for r in 0..8 {
        for c in 0..8 {
            let mut ch_box = [0u8; 3];
            for ch in 0..3 {
                let s: u32 = [(0, 0), (0, 1), (1, 0), (1, 1)]
                    .iter()
                    .map(|&(dy, dx)| rgb[(2 * r + dy) * 16 + 2 * c + dx][ch] as u32)
                    .sum();
                ch_box[ch] = ((s + 2) >> 2) as u8;
            }
            let [yy, cb, cr] = rgb_ycc.rgb_to_ycc(ch_box[0], ch_box[1], ch_box[2]);
            y_tile[8 * r + c] = yy;
            cb_tile[8 * r + c] = cb;
            cr_tile[8 * r + c] = cr;
        }
    }
    let cb_ds = downsample_h2v2_tile_native(&cb_tile);
    let cr_ds = downsample_h2v2_tile_native(&cr_tile);
    let mut out = pack_bytes(&y_tile);
    out.push(pack_bytes(&cb_ds)[0]);
    out.push(pack_bytes(&cr_ds)[0]);
    out
}

/// Native [`pixel_edge_gate`]: `[Y(4), Cb_4x4(1), Cr_4x4(1), Cb_r_4x4(1), Cr_r_4x4(1)]`
/// (`PIXEL_EDGE_OUT_WORDS` = 8 words), or a selector error.
pub fn pixel_edge_native(inp: &[u128]) -> Result<Vec<u128>, String> {
    assert_eq!(inp.len(), PIXEL_EDGE_IN_WORDS);
    let (cw_mcu, ch_mcu, replicate) = unpack_pixel_edge_mode(inp[PIXEL_IN_WORDS])?;
    let mut up = Vec::with_capacity(2);
    for comp in 0..2 {
        let base = 4 * PIX_WORDS + comp * (PIX_WORDS + 8);
        let h = base + PIX_WORDS;
        let hb = |k: usize, i: usize| byte_of(&inp[h + k..h + k + 1], i);
        let tile: [[u8; 10]; 10] = std::array::from_fn(|ty| {
            std::array::from_fn(|tx| match (ty, tx) {
                (0, 0) => hb(4, 8),
                (0, 9) => hb(5, 8),
                (9, 0) => hb(6, 8),
                (9, 9) => hb(7, 8),
                (0, x) => hb(0, x - 1),
                (9, x) => hb(1, x - 1),
                (y, 0) => hb(2, y - 1),
                (y, 9) => hb(3, y - 1),
                (y, x) => byte_of(&inp[base..base + PIX_WORDS], 8 * (y - 1) + x - 1),
            })
        });
        up.push(upsample_h2v2_tile_clamped(&tile, cw_mcu, ch_mcu, replicate));
    }
    let ycc_rgb = YccRgbTables::new();
    let rgb_ycc = RgbYccTables::new();
    let mut y_tile = [0u8; 64];
    let mut cb_tile = [0u8; 64];
    let mut cr_tile = [0u8; 64];
    for r in 0..ch_mcu {
        for c in 0..cw_mcu {
            let mut sum = [0u32; 3];
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let (yy, xx) = (2 * r + dy, 2 * c + dx);
                let b = (yy / 8) * 2 + xx / 8;
                let y = byte_of(&inp[PIX_WORDS * b..PIX_WORDS * (b + 1)], 8 * (yy % 8) + xx % 8);
                let i = yy * 16 + xx;
                let px = ycc_rgb.ycc_to_rgb(y, up[0][i], up[1][i]);
                for ch in 0..3 {
                    sum[ch] += px[ch] as u32;
                }
            }
            let [yy, cb, cr] = rgb_ycc.rgb_to_ycc(
                ((sum[0] + 2) >> 2) as u8,
                ((sum[1] + 2) >> 2) as u8,
                ((sum[2] + 2) >> 2) as u8,
            );
            y_tile[8 * r + c] = yy;
            cb_tile[8 * r + c] = cb;
            cr_tile[8 * r + c] = cr;
        }
    }
    for plane in [&mut y_tile, &mut cb_tile, &mut cr_tile] {
        for r in 0..ch_mcu {
            let edge = plane[8 * r + cw_mcu - 1];
            plane[8 * r + cw_mcu..8 * r + 8].fill(edge);
        }
        for r in ch_mcu..8 {
            plane.copy_within(8 * (ch_mcu - 1)..8 * ch_mcu, 8 * r);
        }
    }
    let mut cb_ds = downsample_h2v2_tile_native(&cb_tile);
    let mut cr_ds = downsample_h2v2_tile_native(&cr_tile);
    let mut cb_r_ds = downsample_h2v2_right_col_native(&cb_tile);
    let mut cr_r_ds = downsample_h2v2_right_col_native(&cr_tile);
    let ch_valid = ch_mcu.div_ceil(2);
    for ds in [&mut cb_ds, &mut cr_ds, &mut cb_r_ds, &mut cr_r_ds] {
        for dr in ch_valid..4 {
            ds.copy_within(4 * (ch_valid - 1)..4 * ch_valid, 4 * dr);
        }
    }
    let mut out = pack_bytes(&y_tile);
    out.push(pack_bytes(&cb_ds)[0]);
    out.push(pack_bytes(&cr_ds)[0]);
    out.push(pack_bytes(&cb_r_ds)[0]);
    out.push(pack_bytes(&cr_r_ds)[0]);
    Ok(out)
}

/// Quantized zig-zag block for one `8x8` luma block packed into [`PIX_WORDS`] words.
pub fn fdct_quant_y_block(y_words: &[u128], q: &[u16; 64]) -> [i16; 64] {
    assert_eq!(y_words.len(), PIX_WORDS);
    let px: [u8; 64] = std::array::from_fn(|i| byte_of(y_words, i));
    fdct_and_quantize(&px, q)
}

/// Native [`fdct_quant_y_gate`]: `Ok` iff the selector word (when `with_dummy`) is valid and the
/// output coefficient words match either the quantized FDCT block or the dummy-block rule.
pub fn fdct_quant_y_native(inp: &[u128], q: &[u16; 64], with_dummy: bool) -> Result<(), String> {
    let expected = if with_dummy { FDCT_Y_DUMMY_IN_WORDS } else { FDCT_Y_IN_WORDS };
    assert_eq!(inp.len(), expected);
    let is_dummy = if with_dummy {
        let mode = inp[FDCT_Y_IN_WORDS];
        if mode > 1 {
            return Err(format!("invalid fdct-y mode {mode:#x}"));
        }
        mode == 1
    } else {
        false
    };
    let out = &inp[PIX_WORDS..PIX_WORDS + COEF_WORDS];
    if is_dummy {
        let prev_dc_bits = inp[0] & ((1u128 << DC_BITS) - 1);
        let got_dc_bits = out[0] & ((1u128 << DC_BITS) - 1);
        if got_dc_bits != prev_dc_bits {
            return Err("dummy luma block DC does not match previous luma block DC".into());
        }
        for k in 1..64 {
            let at = coef_bit(k);
            if word_bits(out, at, 11) != 0 {
                return Err(format!("dummy luma block has nonzero AC slot {k}"));
            }
        }
        return Ok(());
    }
    let want = fdct_quant_y_block(&inp[..PIX_WORDS], q);
    let got = coef_from_words(out);
    if got != want {
        return Err("output luma block is not the quantized FDCT of the Y tile".into());
    }
    if (0..64).any(|k| got[k] == 0 && word_bits(out, coef_bit(k), 1) == 1) {
        return Err("output luma block has a negative zero".into());
    }
    Ok(())
}

/// Assemble an `8x8` block from four `4x4` tile words `[T00, T01, T10, T11]`, apply `expand_edges`
/// replication beyond `(vw, vh)` (`1..=8`), and return its quantized zig-zag block.
pub fn fdct_quant_4tile_block(tiles: &[u128; 4], vw: usize, vh: usize, q: &[u16; 64]) -> [i16; 64] {
    assert!((1..=8).contains(&vw) && (1..=8).contains(&vh));
    let mut px = [0u8; 64];
    for r in 0..4 {
        for c in 0..4 {
            px[8 * r + c] = byte_of(&tiles[0..1], 4 * r + c);
            px[8 * r + 4 + c] = byte_of(&tiles[1..2], 4 * r + c);
            px[8 * (4 + r) + c] = byte_of(&tiles[2..3], 4 * r + c);
            px[8 * (4 + r) + 4 + c] = byte_of(&tiles[3..4], 4 * r + c);
        }
    }
    for r in 0..vh {
        let edge = px[8 * r + vw - 1];
        px[8 * r + vw..8 * r + 8].fill(edge);
    }
    for r in vh..8 {
        px.copy_within(8 * (vh - 1)..8 * vh, 8 * r);
    }
    fdct_and_quantize(&px, q)
}

/// Native [`fdct_quant_4tile_gate`]: `Ok` iff the mode word (if any) is valid and the output
/// coefficient words match either the quantized FDCT of the 4-tile block (with edge replication)
/// or the dummy-luma-block rule.
pub fn fdct_quant_4tile_native(inp: &[u128], q: &[u16; 64], mode: FourTileMode) -> Result<(), String> {
    assert_eq!(inp.len(), mode.in_words());
    match mode {
        FourTileMode::Plain => return fdct_quant_c_native(inp, q, false),
        FourTileMode::BottomHalfOnly => return fdct_quant_c_native(inp, q, true),
        FourTileMode::DummyOnly | FourTileMode::Edge { .. } => {}
    }
    let (vw, vh, is_dummy) = match mode {
        FourTileMode::DummyOnly => {
            let m = inp[FDCT_4TILE_IN_WORDS];
            if m > 1 {
                return Err(format!("invalid 4-tile dummy mode {m:#x}"));
            }
            (8, 8, m == 1)
        }
        FourTileMode::Edge { allow_dummy } => unpack_four_tile_edge_mode(inp[FDCT_4TILE_IN_WORDS], allow_dummy)?,
        FourTileMode::Plain | FourTileMode::BottomHalfOnly => unreachable!(),
    };
    let out = &inp[4..4 + COEF_WORDS];
    if is_dummy {
        let prev_dc_bits = inp[0] & ((1u128 << DC_BITS) - 1);
        let got_dc_bits = out[0] & ((1u128 << DC_BITS) - 1);
        if got_dc_bits != prev_dc_bits {
            return Err("dummy luma block DC does not match previous luma block DC".into());
        }
        for k in 1..64 {
            let at = coef_bit(k);
            if word_bits(out, at, 11) != 0 {
                return Err(format!("dummy luma block has nonzero AC slot {k}"));
            }
        }
        return Ok(());
    }
    let tiles: [u128; 4] = inp[..4].try_into().unwrap();
    let want = fdct_quant_4tile_block(&tiles, vw, vh, q);
    let got = coef_from_words(out);
    if got != want {
        return Err("output block is not the quantized FDCT of the 4x4 tiles".into());
    }
    if (0..64).any(|k| got[k] == 0 && word_bits(out, coef_bit(k), 1) == 1) {
        return Err("output block has a negative zero".into());
    }
    Ok(())
}

/// Assemble an `8x8` chroma block from four `4x4` quadrant words `[Q00, Q01, Q10, Q11]`
/// (replicating row 3 of `Q00` and `Q01` into rows `4..8` when `!has_bottom`) and return its
/// quantized zig-zag block.
pub fn fdct_quant_c_block(quads: &[u128], has_bottom: bool, q: &[u16; 64]) -> [i16; 64] {
    assert_eq!(quads.len(), 4);
    let mut px = [0u8; 64];
    for r in 0..4 {
        for c in 0..4 {
            px[8 * r + c] = byte_of(&quads[0..1], 4 * r + c);
            px[8 * r + 4 + c] = byte_of(&quads[1..2], 4 * r + c);
        }
    }
    for r in 0..4 {
        for c in 0..4 {
            if has_bottom {
                px[8 * (4 + r) + c] = byte_of(&quads[2..3], 4 * r + c);
                px[8 * (4 + r) + 4 + c] = byte_of(&quads[3..4], 4 * r + c);
            } else {
                px[8 * (4 + r) + c] = byte_of(&quads[0..1], 12 + c);
                px[8 * (4 + r) + 4 + c] = byte_of(&quads[1..2], 12 + c);
            }
        }
    }
    fdct_and_quantize(&px, q)
}

/// Native [`fdct_quant_c_gate`]: `Ok` iff the selector word (when `with_bottom_edge`) is valid
/// and the output coefficient words match [`fdct_quant_c_block`].
pub fn fdct_quant_c_native(inp: &[u128], q: &[u16; 64], with_bottom_edge: bool) -> Result<(), String> {
    let expected = if with_bottom_edge { FDCT_C_EDGE_IN_WORDS } else { FDCT_C_IN_WORDS };
    assert_eq!(inp.len(), expected);
    let has_bottom = if with_bottom_edge {
        let mode = inp[FDCT_C_IN_WORDS];
        if mode > 1 {
            return Err(format!("invalid fdct-c mode {mode:#x}"));
        }
        mode == 1
    } else {
        true
    };
    let want = fdct_quant_c_block(&inp[..4], has_bottom, q);
    let out = &inp[4..4 + COEF_WORDS];
    let got = coef_from_words(out);
    if got != want {
        return Err("output chroma block is not the quantized FDCT of the quadrants".into());
    }
    if (0..64).any(|k| got[k] == 0 && word_bits(out, coef_bit(k), 1) == 1) {
        return Err("output chroma block has a negative zero".into());
    }
    Ok(())
}

/// Assemble an `8x8` chroma block from eight `4x2` half-quadrant words
/// `[Q00_t, Q00_b, Q01_t, Q01_b, Q10_t, Q10_b, Q11_t, Q11_b]` (bytes `0..8` of each, replicating
/// row 3 of `Q00_b` and `Q01_b` into rows `4..8` when `!has_bottom`) and return its quantized
/// zig-zag block.
pub fn fdct_quant_c_422_block(halves: &[u128], has_bottom: bool, q: &[u16; 64]) -> [i16; 64] {
    assert_eq!(halves.len(), 8);
    let mut px = [0u8; 64];
    for r in 0..2 {
        for c in 0..4 {
            px[8 * r + c] = byte_of(&halves[0..1], 4 * r + c);
            px[8 * (2 + r) + c] = byte_of(&halves[1..2], 4 * r + c);
            px[8 * r + 4 + c] = byte_of(&halves[2..3], 4 * r + c);
            px[8 * (2 + r) + 4 + c] = byte_of(&halves[3..4], 4 * r + c);
        }
    }
    for r in 0..2 {
        for c in 0..4 {
            if has_bottom {
                px[8 * (4 + r) + c] = byte_of(&halves[4..5], 4 * r + c);
                px[8 * (6 + r) + c] = byte_of(&halves[5..6], 4 * r + c);
                px[8 * (4 + r) + 4 + c] = byte_of(&halves[6..7], 4 * r + c);
                px[8 * (6 + r) + 4 + c] = byte_of(&halves[7..8], 4 * r + c);
            } else {
                let r0 = byte_of(&halves[1..2], 4 + c);
                let r1 = byte_of(&halves[3..4], 4 + c);
                px[8 * (4 + r) + c] = r0;
                px[8 * (6 + r) + c] = r0;
                px[8 * (4 + r) + 4 + c] = r1;
                px[8 * (6 + r) + 4 + c] = r1;
            }
        }
    }
    fdct_and_quantize(&px, q)
}

/// Native [`fdct_quant_c_422_gate`]: `Ok` iff the selector word (when `with_bottom_edge`) is
/// valid and the output coefficient words match [`fdct_quant_c_422_block`].
pub fn fdct_quant_c_422_native(inp: &[u128], q: &[u16; 64], with_bottom_edge: bool) -> Result<(), String> {
    let expected = if with_bottom_edge { FDCT_C_422_EDGE_IN_WORDS } else { FDCT_C_422_IN_WORDS };
    assert_eq!(inp.len(), expected);
    let has_bottom = if with_bottom_edge {
        let mode = inp[FDCT_C_422_IN_WORDS];
        if mode > 1 {
            return Err(format!("invalid fdct-c-422 mode {mode:#x}"));
        }
        mode == 1
    } else {
        true
    };
    let want = fdct_quant_c_422_block(&inp[..8], has_bottom, q);
    let out = &inp[8..8 + COEF_WORDS];
    let got = coef_from_words(out);
    if got != want {
        return Err("output 4:2:2 chroma block is not the quantized FDCT of the half quadrants".into());
    }
    if (0..64).any(|k| got[k] == 0 && word_bits(out, coef_bit(k), 1) == 1) {
        return Err("output 4:2:2 chroma block has a negative zero".into());
    }
    Ok(())
}
