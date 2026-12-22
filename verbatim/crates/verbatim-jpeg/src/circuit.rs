//! The union circuit binding a hashed JPEG file to its hidden coefficients, its prover and its
//! verifier.
//!
//! Rows (each a registry slot of row capacity `2^nu`, several slots per type when needed):
//! - SHA-256: one compression per 64 hashed bytes, chained by copy constraints from the fixed
//!   IV; the last chaining value is the published digest. Message words are private inputs,
//!   public header words, splice outputs (words mixing public and private bytes) or the
//!   FIPS 180-4 padding (fixed, and the boundary word through the pad gate);
//! - stuffing: one row per SHA-256 block that holds a byte of the ECS or one of the two bytes
//!   after it; its message words are the same wires as the compression's, its state
//!   (destuffed index, previous-byte flags) is chained from the fixed zero word, and the last
//!   state is published (it must equal `N`);
//! - stream: one private 128-bit word of the destuffed stream per row, with the previous
//!   word copied in (zero for row 0);
//! - MCU: one row per MCU, state (bit offset, three DC predictors) chained from the fixed zero
//!   word; for the MCUs of the crop the coefficient words 1..5 are public inputs and `dc_out`
//!   is published;
//! - redact: for every block of the crop, its first coefficient word with the DC difference
//!   cleared, published;
//! - tail: final-byte padding, fed by the last MCU's state;
//! - for the downscale edit, the pixel stage (`circuits_pixel::resize`): per source block a
//!   dequantization row (with the range check) and IDCT reading the MCU row's coefficient
//!   words and its `dc_out` word; per source MCU a pixel row (upsampling with neighbouring
//!   chroma samples, colour conversion, 2x2 box filter, RGB -> YCbCr, and local 2x2 chroma
//!   downsampling) reading the IDCT outputs and outputting the 8x8 Y block and 4x4 Cb/Cr
//!   quadrants; per output block a luma or chroma FDCT+quantization row reading the pixel row
//!   outputs and checking against the public output coefficients. The neighbouring chroma samples
//!   are fresh inputs connected to the edge words of the neighbours' chroma IDCT rows. With a crop
//!   window only the window's MCUs get pixel rows; the MCUs next to the window get their chroma
//!   IDCT rows (the halo sources). A 4:2:2 source has four IDCT rows and an h2v1 pixel row
//!   (outputting an 8x4 Y half-tile and 4x2 chroma half-quadrants) per MCU; two vertically
//!   adjacent half tiles feed each 8x8 luma or chroma FDCT+quantization row. A 4:4:4 source has
//!   three IDCT rows per window MCU (no edge words: no upsampling) and one pixel row per 2x2
//!   group of window MCUs (16x16 source pixels), with the 4:2:0 pixel row's outputs and output
//!   stage;
//! - for the requantization edit, per block of a window MCU one row that dequantizes, inverse
//!   and forward transforms and checks the quantization against the public output block.
//!
//! Bit bus: MCU slots and the tail send token tuples, stream slots receive them; stuffing
//! slots send byte tuples (gated by `keep`), stream slots receive them (gated by the private
//! `valid` flags).
//!
//! Every chain (SHA-256 chaining value, stuffing state, MCU state) is expressed as a fresh input
//! connected to the previous row's output. The wiring is the same as a direct wire (the class
//! holds the same cells); the gain is that every row reads only inputs, so the online phase
//! evaluates the rows in parallel islands.

use std::collections::HashMap;

use flock_core::{
    circuit::{
        boolean::BooleanGate,
        builder::{CircuitShape, CircuitWitness, FillPlan, ShapeBuilder, SlotId, Wire},
        bus::{BusDirection, RowTag},
    },
    lincheck::LincheckCircuit,
    merkle::HashKind,
    pcs::{
        Commitment, LOG_PACKING, PcsParams,
        ligerito::{LigeritoProfile, embedded_initial_k, embedded_security_config, verifier_config_for},
    },
    proof::R1csProofCircuitMerged,
    schedule::FreeRegion,
    union::{MIN_DENSE_M, UnionInstance},
    verifier::{FlockVerifyError, verify_ligerito_union_circuit},
    zerocheck::K_SKIP,
    zk::{ZK_MAX_CHALLENGE_SITES, ZK_MAX_DUAL_GKR_MU, ZkRandomness},
};
use flock_field::F128;
use flock_prover::{
    proof_io::ZkCircuitProofBundle,
    prover::{UnionSlotProverInput, prove_fast_ligerito_union_circuit},
    r1cs_hashes::sha2::{self, Compression},
    zk::{
        MaskGate, MaskTable, ZkProveError, ZkProveOptions, ZkProved, ZkVerifyError, check_zk_circuit, prove_zk,
        verify_zk,
        zk_free_region, zk_pcs_params,
    },
};
use flock_transcript::challenger::{Challenger, FsChallenger};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use circuits_entropy::compact::{
    MAX_TOK_BATCH_WORDS, MCU_ORD_BITS, SCAN_DELTA_BITS, SLOT_ORD_BITS, TOK_BATCH, TOK_IN_ACT,
    TOK_IN_AMP, TOK_IN_COMP, TOK_IN_DELTA, TOK_IN_IS_DC, TOK_IN_PAD, TOK_IN_SYM, TOK_INACTIVE_SYM,
    TOK_ST_HAS_PREV, TOK_ST_INACTIVE, TOK_ST_KEY, TokenRowSchema, max_emitted_tokens_for_tables,
    token_batch_rows_for_tables, token_dri_batch_rows_for_tables, token_expected_code_win,
};
use circuits_entropy::stream::{RST_CTL_STEP, TAIL_DRI_TOT_ALLOW_TR, TAIL_DRI_TOT_EXPECTED};
use circuits_entropy::tables::ScanTables;
use circuits_entropy::token::{
    AC_MAG_BITS, COEF_WORDS, DC_BITS, DC_MAG_BITS, OFF_BITS, WIN_BITS, WIN_WORDS, coef_bit,
};
use verbatim_hash::encoding::{
    MessageWordKind, PaddingPlan, digest_bytes_to_words, pack_state, padded_block_count,
};
use verbatim_hash::gate::{Sha256Gate, pad_word_gate_for, warm_sha256_gate_for};

use crate::edit::{EditPlan, MAX_RESIZE_DENSE_M, MAX_WINDOW_DENSE_M};

/// Compiled resize / requantization gate bundle at `nu = 0`.
struct ResizeCompiledGates {
    dq: Vec<CompiledGate>,
    pix: Option<CompiledGate>,
    pix_edge: Option<CompiledGate>,
    fdct_y: Option<CompiledGate>,
    fdct_cb: Option<CompiledGate>,
    fdct_cr: Option<CompiledGate>,
}

/// The requantization's gates at `nu = 0`: one dequantization-requantization gate per block
/// position of the MCU (the source and output tables of the block's component, and for luma
/// blocks the tone curve when the edit has one), no pixel or FDCT+quantize gates.
fn requant_gates(rp: &crate::edit::ResizePlan, warm_walk: bool) -> ResizeCompiledGates {
    let dq = (0..rp.nb)
        .into_par_iter()
        .map(|b| {
            let c = rp.components[b];
            let (src, out) = (rp.src_tables[c], rp.tables[c]);
            let key = match rp.tone {
                Some(lut) if c == 0 => GateKey::ToneRequant { block: b, src, out, lut },
                _ => GateKey::Requant { block: b, src, out },
            };
            compile_resize_gate(key, 0, warm_walk)
        })
        .collect();
    ResizeCompiledGates { dq, pix: None, pix_edge: None, fdct_y: None, fdct_cb: None, fdct_cr: None }
}

/// The 4:2:2 downscale's gates at `nu = 0`: dequantization+IDCT per block position (luma
/// blocks 0 and 1; chroma blocks 2 and 3 with edge words), the 4:2:2 pixel gate (in the
/// `Pixel` rows), and the per-block luma and 4:2:2 chroma FDCT+quantize gates.
fn resize_422_gates(
    rp: &crate::edit::ResizePlan,
    rows: &[usize; Kind::N],
    warm_walk: bool,
) -> ResizeCompiledGates {
    let (src, tables) = (rp.src_tables, rp.tables);
    let with_dummy = rp.has_dummy_luma();
    let with_bottom_edge = rp.has_bottom_edge();
    let dq = (0..4)
        .into_par_iter()
        .map(|b| {
            let key = GateKey::Dequant { block: b, edges: b >= 2, table: src[[0, 0, 1, 2][b]] };
            compile_resize_gate(key, 0, warm_walk)
        })
        .collect();
    let pix = (rows[Kind::Pixel as usize] > 0).then(|| compile_resize_gate(GateKey::Pixel422, 0, warm_walk));
    let fdct_y = (rows[Kind::FdctY as usize] > 0)
        .then(|| compile_resize_gate(GateKey::FdctY { with_dummy, table: tables[0] }, 0, warm_walk));
    let fdct_cb = (rows[Kind::FdctCb as usize] > 0)
        .then(|| compile_resize_gate(GateKey::FdctC422 { with_bottom_edge, table: tables[1] }, 0, warm_walk));
    let fdct_cr = (rows[Kind::FdctCr as usize] > 0)
        .then(|| compile_resize_gate(GateKey::FdctC422 { with_bottom_edge, table: tables[2] }, 0, warm_walk));
    ResizeCompiledGates { dq, pix, pix_edge: None, fdct_y, fdct_cb, fdct_cr }
}

/// The 4:4:4 box downscale's gates at `nu = 0`: dequantization+IDCT per block position (Y, Cb,
/// Cr; no edge words, since a 4:4:4 source is not upsampled), the 4:4:4 group pixel gates (in
/// the `Pixel` and `PixelEdge` rows), and the 4:2:0 luma and chroma FDCT+quantize gates.
fn resize_444_gates(
    rp: &crate::edit::ResizePlan,
    rows: &[usize; Kind::N],
    warm_walk: bool,
) -> ResizeCompiledGates {
    let (src, tables) = (rp.src_tables, rp.tables);
    let with_dummy = rp.has_dummy_luma();
    let with_bottom_edge = rp.has_bottom_edge();
    let dq = (0..3)
        .into_par_iter()
        .map(|b| compile_resize_gate(GateKey::Dequant { block: b, edges: false, table: src[b] }, 0, warm_walk))
        .collect();
    let pix = (rows[Kind::Pixel as usize] > 0).then(|| compile_resize_gate(GateKey::Pixel444, 0, warm_walk));
    let pix_edge =
        (rows[Kind::PixelEdge as usize] > 0).then(|| compile_resize_gate(GateKey::PixelEdge444, 0, warm_walk));
    let fdct_y = (rows[Kind::FdctY as usize] > 0)
        .then(|| compile_resize_gate(GateKey::FdctY { with_dummy, table: tables[0] }, 0, warm_walk));
    let fdct_cb = (rows[Kind::FdctCb as usize] > 0)
        .then(|| compile_resize_gate(GateKey::FdctC { with_bottom_edge, table: tables[1] }, 0, warm_walk));
    let fdct_cr = (rows[Kind::FdctCr as usize] > 0)
        .then(|| compile_resize_gate(GateKey::FdctC { with_bottom_edge, table: tables[2] }, 0, warm_walk));
    ResizeCompiledGates { dq, pix, pix_edge, fdct_y, fdct_cb, fdct_cr }
}

/// The scaled IDCT downscale's gates at `nu = 0` (see `ResizePlan::scaled_t_grid`): at factor
/// 4 one `dequant_idct_2x2` quad gate per component (the luma one with the tone curve, if any);
/// at factor 8 the per-MCU range-check gate and the DC-group gate (with the tone curve on its
/// luma samples); the 4-tile FDCT+quantize gates of the half-scale downscale.
fn resize_scaled_gates(
    rp: &crate::edit::ResizePlan,
    rows: &[usize; Kind::N],
    warm_walk: bool,
) -> ResizeCompiledGates {
    let (src, tables) = (rp.src_tables, rp.tables);
    let keys: Vec<GateKey> = match rp.factor {
        4 => (0..3)
            .map(|c| GateKey::Dequant2x2Quad {
                layout: rp.scaled_quad_layout(c),
                table: src[c],
                lut: if c == 0 { rp.tone } else { None },
            })
            .collect(),
        8 => vec![
            GateKey::RangeCheck { tables: (0..rp.nb).map(|b| src[rp.components[b]]).collect() },
            GateKey::Dc8Group { nb: rp.nb, dc_q: [src[0][0], src[1][0], src[2][0]], lut: rp.tone },
        ],
        f => unreachable!("scaled IDCT factor {f}"),
    };
    let fdct_keys = [
        (Kind::FdctY, GateKey::Fdct4Tile { mode: rp.halfscale_y_mode(), table: tables[0] }),
        (Kind::FdctCb, GateKey::Fdct4Tile { mode: rp.halfscale_c_mode(), table: tables[1] }),
        (Kind::FdctCr, GateKey::Fdct4Tile { mode: rp.halfscale_c_mode(), table: tables[2] }),
    ];
    let (dq, fdct): (Vec<CompiledGate>, Vec<Option<CompiledGate>>) = rayon::join(
        || keys.into_par_iter().map(|k| compile_resize_gate(k, 0, warm_walk)).collect(),
        || {
            fdct_keys
                .into_par_iter()
                .map(|(k, key)| (rows[k as usize] > 0).then(|| compile_resize_gate(key, 0, warm_walk)))
                .collect()
        },
    );
    let [fdct_y, fdct_cb, fdct_cr]: [Option<CompiledGate>; 3] = fdct.try_into().unwrap_or_else(|_| unreachable!());
    ResizeCompiledGates { dq, pix: None, pix_edge: None, fdct_y, fdct_cb, fdct_cr }
}

/// The half-scale IDCT downscale's gates at `nu = 0`: `dequant_idct_4x4` per source block
/// position (`6 / 4 / 3` blocks for `4:2:0 / 4:2:2 / 4:4:4`, retargeting blocks that share a
/// quantization table in `O(1)`), no pixel/upsample gate, and per-output-block 4-tile
/// FDCT+quantize gates (`FdctY`, `FdctCb`, optional `FdctCr`).
fn resize_halfscale_gates(
    rp: &crate::edit::ResizePlan,
    rows: &[usize; Kind::N],
    warm_walk: bool,
) -> ResizeCompiledGates {
    let (src, tables) = (rp.src_tables, rp.tables);
    let y_mode = rp.halfscale_y_mode();
    let c_mode = rp.halfscale_c_mode();
    let same_src_y_cb = src[1] == src[0];
    let same_src_cb_cr = src[2] == src[1];
    let same_src_y_cr = src[2] == src[0];

    let ((dq_y0, (dq_cb0_opt, dq_cr0_opt)), (fdct_y, (fdct_cb, fdct_cr))) = rayon::join(
        || {
            rayon::join(
                || compile_resize_gate(GateKey::Dequant4x4 { block: 0, table: src[0] }, 0, warm_walk),
                || {
                    rayon::join(
                        || {
                            (!same_src_y_cb).then(|| {
                                compile_resize_gate(GateKey::Dequant4x4 { block: 0, table: src[1] }, 0, warm_walk)
                            })
                        },
                        || {
                            (!same_src_cb_cr && !same_src_y_cr).then(|| {
                                compile_resize_gate(GateKey::Dequant4x4 { block: 0, table: src[2] }, 0, warm_walk)
                            })
                        },
                    )
                },
            )
        },
        || {
            rayon::join(
                || {
                    (rows[Kind::FdctY as usize] > 0).then(|| {
                        compile_resize_gate(GateKey::Fdct4Tile { mode: y_mode, table: tables[0] }, 0, warm_walk)
                    })
                },
                || {
                    rayon::join(
                        || {
                            (rows[Kind::FdctCb as usize] > 0).then(|| {
                                compile_resize_gate(
                                    GateKey::Fdct4Tile { mode: c_mode, table: tables[1] },
                                    0,
                                    warm_walk,
                                )
                            })
                        },
                        || {
                            (rows[Kind::FdctCr as usize] > 0).then(|| {
                                compile_resize_gate(
                                    GateKey::Fdct4Tile { mode: c_mode, table: tables[2] },
                                    0,
                                    warm_walk,
                                )
                            })
                        },
                    )
                },
            )
        },
    );
    let dq_cb_base = dq_cb0_opt.as_ref().unwrap_or(&dq_y0);
    let dq_cr_base = if let Some(ref g) = dq_cr0_opt {
        g
    } else if same_src_cb_cr {
        dq_cb_base
    } else {
        &dq_y0
    };
    let mut dq = Vec::with_capacity(rp.nb);
    if let Some(lut) = rp.tone {
        // The luma gates carry the tone curve: one gate per luma block position, compiled
        // directly; the chroma gates are the plain ones (block 0's gate is the base of both).
        let ys = rp.nb - 2;
        dq = (0..rp.nb)
            .into_par_iter()
            .map(|b| {
                let c = rp.components[b];
                if b < ys {
                    compile_resize_gate(GateKey::ToneDequant4x4 { block: b, table: src[c], lut }, 0, warm_walk)
                } else {
                    let base = match c {
                        1 => dq_cb_base,
                        _ => dq_cr_base,
                    };
                    crate::gates::retarget_compiled_dq4x4(base, 0, b, &src[c], 0, warm_walk)
                }
            })
            .collect();
        return ResizeCompiledGates { dq, pix: None, pix_edge: None, fdct_y, fdct_cb, fdct_cr };
    }
    dq.push(dq_y0.clone());
    let derived: Vec<_> = (1..rp.nb)
        .into_par_iter()
        .map(|b| {
            let c = rp.components[b];
            let base = match c {
                0 => &dq_y0,
                1 => dq_cb_base,
                2 => dq_cr_base,
                _ => unreachable!("three-component half-scale source"),
            };
            crate::gates::retarget_compiled_dq4x4(base, 0, b, &src[c], 0, warm_walk)
        })
        .collect();
    dq.extend(derived);
    ResizeCompiledGates { dq, pix: None, pix_edge: None, fdct_y, fdct_cb, fdct_cr }
}

/// The committed-size cap of a pixel-domain edit (`None` for coefficient-domain edits).
fn pixel_dense_cap(plan: &EditPlan) -> Option<usize> {
    plan.resize.as_ref().map(|r| if r.whole_image() { MAX_RESIZE_DENSE_M } else { MAX_WINDOW_DENSE_M })
}
use crate::gates::{
    CompiledGate, GateKey, compile_jpeg_gate, compile_resize_gate, stream_byte_port, stream_token_port,
};
use crate::layout::{Coverage, DecodeParams, MAX_HASHED_LEN, PublicHeader};
use crate::util::{byte_mask, f128, trim_heap, u128_of};
use crate::witness::{Witness, coef_words};

/// Fiat-Shamir domain separation label.
pub const FIAT_SHAMIR_DOMAIN: &[u8] = b"verbatim-jpeg-edit-v1";

/// Rows per island of the online phase, by row type (the downscale's rows follow the MCU
/// islands, which then hold up to two MCU rows each).
const ISLAND_ROWS: [usize; Kind::N] =
    [512, 1, 1, 512, 64, 64, 512, 1, 2048, 2048, 2048, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];

/// A rectangle of MCUs: columns `x0..x0 + w`, rows `y0..y0 + h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McuRect {
    pub x0: usize,
    pub y0: usize,
    pub w: usize,
    pub h: usize,
}

impl McuRect {
    pub fn count(&self) -> usize {
        self.w * self.h
    }

    /// Index in the crop (raster order) of MCU `m` of a grid `cols` wide.
    pub fn index(&self, m: usize, cols: usize) -> Option<usize> {
        let (x, y) = (m % cols, m / cols);
        (x >= self.x0 && x < self.x0 + self.w && y >= self.y0 && y < self.y0 + self.h)
            .then(|| (y - self.y0) * self.w + (x - self.x0))
    }
}

/// What one hashed message word is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WordSrc {
    Private,
    Public(u128),
    /// Public bytes `public` under `mask`, private bytes elsewhere.
    Mixed { public: u128, mask: u128 },
}

/// Per-box independent SHA-256 chain parameters when `PublicHeader::boxes` is non-empty.
#[derive(Clone, Debug)]
pub struct BoxChain {
    /// File byte range `start..end` of this box.
    pub file_range: std::ops::Range<usize>,
    /// Start offset inside `coverage.hashed_bytes(file)`.
    pub cov_byte_offset: usize,
    /// Number of covered bytes in this box (`> 0`).
    pub hashed_len: usize,
    /// Start word offset inside `Layout::words`.
    pub word_offset: usize,
    /// Number of 16-byte message words (`hashed_len.div_ceil(16)`) in `Layout::words`.
    pub n_words: usize,
    /// Start SHA-256 compression block index in `0..total_sha_blocks`.
    pub block_offset: usize,
    /// FIPS 180-4 padding plan for `hashed_len` bytes.
    pub padding: PaddingPlan,
}

/// Everything the circuit shape depends on, derived from the public header and the edit plan.
#[derive(Clone, Debug)]
pub struct Layout {
    /// The public header this layout was derived from.
    pub header: PublicHeader,
    pub coverage: Coverage,
    pub padding: PaddingPlan,
    /// Independent per-box SHA-256 chains (`empty` in single-chain mode).
    pub chains: Vec<BoxChain>,
    /// Index in `chains` of the box containing the ECS (`0` in single-chain mode).
    pub ecs_chain: usize,
    /// Whether the 2-byte `EOI` marker immediately follows the ECS inside the same SHA-256 chain
    /// (`false` only when `"SOS"` and `"EOI"` are separate boxes in `c2pa.hash.boxes`).
    pub ecs_has_eoi: bool,
    /// Message words `0..ceil(L / 16)` (or sum of per-box message words) of the hashed stream
    /// (cleared after circuit build).
    pub words: Vec<WordSrc>,
    /// Mixed public/private message word count (`Splice` rows).
    pub n_mixed: usize,
    /// The ECS in global `m_wires` byte coordinates (`64 * block + byte_in_block`).
    pub ecs_h: std::ops::Range<usize>,
    /// SHA-256 blocks covered by stuffing rows.
    pub stuff_first: usize,
    pub stuff_last: usize,
    pub n_destuffed: usize,
    /// Public restart interval `Ri` from `DRI` (`0` when restart intervals are disabled).
    pub restart_interval: u16,
    /// Validated per-component Huffman tables `(Y, Cb, Cr)` from `PublicHeader`.
    pub tables: ScanTables,
    /// Packed bits per token slot inside `TokenRow` (`57` when `min_len >= 2`, `58` when `min_len == 1`).
    pub tok_in_bits: usize,
    /// Number of 128-bit `tok_in` words per `TokenRow` batch (`14` when `min_len >= 2`, `15` when `min_len == 1`).
    pub tok_batch_words: usize,
    /// First window position `p` carrying a free-tail padding bit (`2` when `min_len >= 2`, `1` when `min_len == 1`).
    pub min_p_free: usize,
    pub components: Vec<usize>,
    pub mcu_cols: usize,
    pub mcu_rows: usize,
    /// Bounding source-MCU rectangle of the edit region.
    pub crop: McuRect,
    /// Resolved edit plan determining published blocks and DC masks.
    pub plan: EditPlan,
}

fn padded_stream_byte(msg: &[u8], pos: usize) -> u8 {
    let l = msg.len();
    if pos < l {
        return msg[pos];
    }
    if pos == l {
        return 0x80;
    }
    let total = 64 * padded_block_count(l);
    if pos >= total - 8 && pos < total {
        let bit_len = (l as u64 * 8).to_be_bytes();
        return bit_len[pos - (total - 8)];
    }
    0
}

impl Layout {
    pub(crate) fn try_new(header: &PublicHeader, params: &DecodeParams, plan: EditPlan) -> Result<Self, String> {
        let coverage = header.coverage();
        let l = coverage.hashed_len;
        if l == 0 || l > MAX_HASHED_LEN {
            return Err(format!("covered byte length {l} exceeds maximum {MAX_HASHED_LEN}"));
        }
        let padding = PaddingPlan::for_length(l);
        let (chains, ecs_chain, ecs_has_eoi, words, n_mixed, ecs_h, stuff_first, stuff_last) =
            if header.boxes.is_empty() {
                let n_words = l.div_ceil(16);
                let mut words = vec![WordSrc::Private; n_words];
                let mut touched: HashMap<usize, ([u8; 16], u16)> = HashMap::new();
                for (off, v) in header.public_bytes() {
                    let h = coverage.to_hashed(off).ok_or("public byte is not covered")?;
                    let (w, b) = (h / 16, h % 16);
                    let entry = touched.entry(w).or_insert(([0u8; 16], 0u16));
                    entry.0[b] = v;
                    entry.1 |= 1u16 << b;
                }
                let mut n_mixed = 0usize;
                for (w, (chunk, bits)) in touched {
                    let value = crate::util::pack_chunk(&chunk);
                    words[w] = if bits == u16::MAX {
                        WordSrc::Public(value)
                    } else {
                        n_mixed += 1;
                        WordSrc::Mixed {
                            public: value,
                            mask: byte_mask((0..16).filter(|&b| (bits >> b) & 1 == 1)),
                        }
                    };
                }
                let ecs = header.ecs();
                let ecs_start = coverage.to_hashed(ecs.start).ok_or("ECS start is not covered")?;
                let ecs_end = coverage.to_hashed(ecs.end).ok_or("EOI is not covered")?;
                let ecs_h = ecs_start..ecs_end;
                if ecs_h.len() != ecs.len() {
                    return Err("the ECS is not covered as one contiguous run".into());
                }
                let stuff_first = ecs_h.start / 64;
                let stuff_last = ecs_h
                    .end
                    .checked_add(1)
                    .ok_or("EOI hashed offset overflows")?
                    / 64;
                (Vec::new(), 0usize, true, words, n_mixed, ecs_h, stuff_first, stuff_last)
            } else {
                let mut chains = Vec::with_capacity(header.boxes.len());
                let mut word_offset = 0usize;
                let mut block_offset = 0usize;
                for &(b_start, b_len) in &header.boxes {
                    let b_end = b_start
                        .checked_add(b_len)
                        .ok_or("box byte range overflows")?;
                    let h_start = coverage
                        .to_hashed(b_start)
                        .ok_or("box start byte is not covered")?;
                    let h_end = coverage
                        .runs
                        .iter()
                        .filter_map(|&(rs, re, rh)| {
                            let s = rs.max(b_start);
                            let e = re.min(b_end);
                            (s < e).then_some(rh + (e - rs))
                        })
                        .next_back()
                        .ok_or("box has zero covered bytes")?;
                    let box_hashed_len = h_end.saturating_sub(h_start);
                    if box_hashed_len == 0 {
                        return Err("box has zero covered bytes".into());
                    }
                    let box_pad = PaddingPlan::for_length(box_hashed_len);
                    let n_box_words = box_hashed_len.div_ceil(16);
                    let n_box_blocks = box_pad.n_blocks;
                    chains.push(BoxChain {
                        file_range: b_start..b_end,
                        cov_byte_offset: h_start,
                        hashed_len: box_hashed_len,
                        word_offset,
                        n_words: n_box_words,
                        block_offset,
                        padding: box_pad,
                    });
                    word_offset += n_box_words;
                    block_offset += n_box_blocks;
                }
                if chains.iter().map(|c| c.hashed_len).sum::<usize>() != l {
                    return Err("box covered lengths do not sum to total covered length".into());
                }

                let mut words = vec![WordSrc::Private; word_offset];
                let mut touched: HashMap<usize, ([u8; 16], u16)> = HashMap::new();
                for (off, v) in header.public_bytes() {
                    let h = coverage.to_hashed(off).ok_or("public byte is not covered")?;
                    let ci = chains.partition_point(|c| c.cov_byte_offset + c.hashed_len <= h);
                    let chain = chains.get(ci).ok_or("public byte outside box chains")?;
                    let local_h = h - chain.cov_byte_offset;
                    let (w, b) = (chain.word_offset + local_h / 16, local_h % 16);
                    let entry = touched.entry(w).or_insert(([0u8; 16], 0u16));
                    entry.0[b] = v;
                    entry.1 |= 1u16 << b;
                }
                let mut n_mixed = 0usize;
                for chain in &chains {
                    for j in 0..chain.padding.full_msg_words {
                        let w = chain.word_offset + j;
                        if let Some(&(chunk, bits)) = touched.get(&w) {
                            let value = crate::util::pack_chunk(&chunk);
                            words[w] = if bits == u16::MAX {
                                WordSrc::Public(value)
                            } else {
                                n_mixed += 1;
                                WordSrc::Mixed {
                                    public: value,
                                    mask: byte_mask((0..16).filter(|&b| (bits >> b) & 1 == 1)),
                                }
                            };
                        }
                    }
                    if let Some(&MessageWordKind::Partial { rem, pad_const }) =
                        chain.padding.tail_words.first()
                    {
                        let w = chain.word_offset + chain.padding.full_msg_words;
                        let (chunk, bits) = touched.get(&w).copied().unwrap_or(([0u8; 16], 0u16));
                        let value = crate::util::pack_chunk(&chunk) | u128_of(pad_const);
                        let full_prefix_bits = (1u16 << rem) - 1;
                        words[w] = if bits == full_prefix_bits {
                            WordSrc::Public(value)
                        } else {
                            n_mixed += 1;
                            let pub_mask = byte_mask((0..rem).filter(|&b| (bits >> b) & 1 == 1));
                            let pad_mask = byte_mask(rem..16);
                            WordSrc::Mixed {
                                public: value,
                                mask: pub_mask | pad_mask,
                            }
                        };
                    }
                }

                let ecs = header.ecs();
                let ecs_cov_start = coverage.to_hashed(ecs.start).ok_or("ECS start is not covered")?;
                let ecs_chain = chains.partition_point(|c| c.cov_byte_offset + c.hashed_len <= ecs_cov_start);
                let c_ecs = chains.get(ecs_chain).ok_or("ECS is outside box chains")?;
                if ecs.start < c_ecs.file_range.start || ecs.end > c_ecs.file_range.end {
                    return Err("ECS crosses a box boundary".into());
                }
                let ecs_local_start = ecs_cov_start - c_ecs.cov_byte_offset;
                let ecs_local_end = ecs_local_start
                    .checked_add(ecs.len())
                    .ok_or("ECS local offset overflows")?;
                if ecs_local_end > c_ecs.hashed_len {
                    return Err("the ECS is not covered as one contiguous run".into());
                }
                let ecs_has_eoi = if c_ecs.file_range.end >= header.eoi + 2 {
                    let eoi_cov = coverage.to_hashed(header.eoi).ok_or("EOI is not covered")?;
                    if eoi_cov - c_ecs.cov_byte_offset != ecs_local_end {
                        return Err("the ECS is not covered as one contiguous run".into());
                    }
                    true
                } else if c_ecs.file_range.end == header.eoi && ecs_local_end == c_ecs.hashed_len {
                    false
                } else {
                    return Err("box containing ECS must end at EOI or include EOI".into());
                };
                let base_m = 64 * c_ecs.block_offset;
                let ecs_h = (base_m + ecs_local_start)..(base_m + ecs_local_end);
                let stuff_first = ecs_h.start / 64;
                let stuff_last = if ecs_has_eoi {
                    ecs_h.end.checked_add(1).ok_or("EOI hashed offset overflows")? / 64
                } else {
                    (ecs_h.end - 1) / 64
                };
                (chains, ecs_chain, ecs_has_eoi, words, n_mixed, ecs_h, stuff_first, stuff_last)
            };

        let r = plan.region;
        let x0 = r.x / params.mcu_w;
        let y0 = r.y / params.mcu_h;
        let crop = McuRect {
            x0,
            y0,
            w: (r.x + r.w).div_ceil(params.mcu_w) - x0,
            h: (r.y + r.h).div_ceil(params.mcu_h) - y0,
        };
        let tok_schema = TokenRowSchema::new(params.tables.clone());
        let tok_in_bits = tok_schema.tok_in_bits();
        let tok_batch_words = tok_schema.tok_batch_words();
        let min_p_free = tok_schema.min_p_free();
        Ok(Self {
            header: header.clone(),
            padding,
            chains,
            ecs_chain,
            ecs_has_eoi,
            words,
            n_mixed,
            stuff_first,
            stuff_last,
            ecs_h,
            n_destuffed: header.n_destuffed,
            restart_interval: params.parsed.restart_interval,
            tables: params.tables.clone(),
            tok_in_bits,
            tok_batch_words,
            min_p_free,
            components: params.components.clone(),
            mcu_cols: params.mcu_cols,
            mcu_rows: params.mcu_rows,
            crop,
            plan,
            coverage,
        })
    }

    pub fn new(header: &PublicHeader, params: &DecodeParams, plan: EditPlan) -> Self {
        Self::try_new(header, params, plan).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn hashed_len(&self) -> usize {
        self.coverage.hashed_len
    }

    pub fn total_sha_blocks(&self) -> usize {
        if self.chains.is_empty() {
            self.padding.n_blocks
        } else {
            self.chains.iter().map(|c| c.padding.n_blocks).sum()
        }
    }

    #[inline]
    pub(crate) fn pack_msg_word(&self, hashed: &[u8], w: usize) -> u128 {
        let mut chunk = [0u8; 16];
        if self.chains.is_empty() {
            let s = 16 * w;
            let e = (s + 16).min(hashed.len());
            chunk[..e - s].copy_from_slice(&hashed[s..e]);
        } else {
            let idx = self.chains.partition_point(|c| c.word_offset + c.n_words <= w);
            let c = &self.chains[idx];
            let j = w - c.word_offset;
            let s = c.cov_byte_offset + 16 * j;
            let e = (s + 16).min(c.cov_byte_offset + c.hashed_len);
            chunk[..e - s].copy_from_slice(&hashed[s..e]);
        }
        crate::util::pack_chunk(&chunk)
    }

    #[inline]
    pub(crate) fn stuff_block_byte(&self, hashed: &[u8], j: usize, t: usize) -> u8 {
        if self.chains.is_empty() {
            padded_stream_byte(hashed, 64 * (self.stuff_first + j) + t)
        } else {
            let c = &self.chains[self.ecs_chain];
            let slice = &hashed[c.cov_byte_offset..c.cov_byte_offset + c.hashed_len];
            let local_blk = self.stuff_first + j - c.block_offset;
            padded_stream_byte(slice, 64 * local_blk + t)
        }
    }

    pub fn mcu_count(&self) -> usize {
        self.mcu_cols * self.mcu_rows
    }

    /// Number of interior restart-interval boundaries `K = floor((M - 1) / Ri)` (`0` when `Ri == 0`
    /// or `Ri >= M`).
    pub fn expected_restarts(&self) -> usize {
        let ri = self.restart_interval as usize;
        let m = self.mcu_count();
        if ri > 0 && m > 0 { (m - 1) / ri } else { 0 }
    }

    /// Whether a trailing `RST(K mod 8)` marker at `d == N` right before `EOI` is permitted
    /// (`Ri > 0` and `M % Ri == 0`).
    pub fn allow_trailing_rst(&self) -> bool {
        let ri = self.restart_interval as usize;
        let m = self.mcu_count();
        ri > 0 && m > 0 && m.is_multiple_of(ri)
    }

    /// Fixed packed token-batch row capacity (`ceil((T_max + K) / TOK_BATCH)`) derived purely from
    /// public `(tables, components, mcu_count, n_destuffed, restart_interval)`.
    pub fn token_rows(&self) -> usize {
        let k = self.expected_restarts();
        if k > 0 {
            token_dri_batch_rows_for_tables(
                &self.tables,
                &self.components,
                self.mcu_count(),
                self.n_destuffed,
                k,
            )
        } else {
            token_batch_rows_for_tables(
                &self.tables,
                &self.components,
                self.mcu_count(),
                self.n_destuffed,
            )
        }
    }

    /// Stream words: `n_destuffed / 16 + 1`, so that end bit position `8 * n_destuffed` lies in a word.
    pub fn stream_words(&self) -> usize {
        self.n_destuffed / 16 + 1
    }

    pub fn stuff_rows(&self) -> usize {
        self.stuff_last - self.stuff_first + 1
    }

    /// The public flags word of stuffing row `j`: bit `t` = `m_wires` byte `64 b + t` lies in the
    /// ECS, bit `64 + t` = it is the `0xFF` byte of `EOI` right after the ECS (`b` the row's
    /// SHA-256 block; `0` when `"EOI"` is hashed in a separate box).
    pub fn stuff_flags(&self, j: usize) -> u128 {
        let base = 64 * (self.stuff_first + j);
        let lo = self.ecs_h.start.saturating_sub(base).min(64);
        let hi = self.ecs_h.end.saturating_sub(base).min(64);
        let ecs_mask = if hi > lo {
            ((1u128 << (hi - lo)) - 1) << lo
        } else {
            0
        };
        let end_bit = if self.ecs_has_eoi && self.ecs_h.end >= base && self.ecs_h.end < base + 64 {
            1u128 << (64 + self.ecs_h.end - base)
        } else {
            0
        };
        ecs_mask | end_bit
    }
}

/// Row counts of every type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Counts {
    pub rows: [usize; Kind::N],
}

/// The row types in declaration order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Sha,
    Pad,
    Splice,
    Stuff,
    Mcu,
    Token,
    Restart,
    Tail,
    Stream,
    Redact,
    MaskDc,
    /// Dequantization and IDCT of block position 0..6 of a 4:2:0 MCU (downscale edit).
    DqY0,
    DqY1,
    DqY2,
    DqY3,
    DqCb,
    DqCr,
    /// Upsampling, colour conversion, box filter, RGB -> YCbCr, and chroma downsampling of one
    /// complete 16x16 source MCU (downscale edit).
    Pixel,
    /// Per-block output luma FDCT and quantization check (plus optional dummy-block check).
    FdctY,
    /// Per-block output Cb (or shared Cb+Cr) chroma assembly, FDCT, and quantization check.
    FdctCb,
    /// Per-block output Cr chroma assembly, FDCT, and quantization check when `Q_Cr != Q_Cb`.
    FdctCr,
    /// Border-clamped upsampling, colour conversion, box filter, RGB -> YCbCr, edge replication,
    /// and chroma downsampling of one partial or odd-width rightmost source MCU.
    PixelEdge,
}

impl Kind {
    pub const N: usize = 22;

    pub const ALL: [Kind; Kind::N] = [
        Kind::Sha,
        Kind::Pad,
        Kind::Splice,
        Kind::Stuff,
        Kind::Mcu,
        Kind::Token,
        Kind::Restart,
        Kind::Tail,
        Kind::Stream,
        Kind::Redact,
        Kind::MaskDc,
        Kind::DqY0,
        Kind::DqY1,
        Kind::DqY2,
        Kind::DqY3,
        Kind::DqCb,
        Kind::DqCr,
        Kind::Pixel,
        Kind::FdctY,
        Kind::FdctCb,
        Kind::FdctCr,
        Kind::PixelEdge,
    ];

    pub fn name(self) -> &'static str {
        [
            "sha256",
            "sha-pad",
            "splice",
            "stuffing",
            "mcu",
            "token",
            "restart",
            "tail",
            "stream",
            "redact",
            "mask-dc",
            "dq-y0",
            "dq-y1",
            "dq-y2",
            "dq-y3",
            "dq-cb",
            "dq-cr",
            "pixel",
            "fdct-y",
            "fdct-cb",
            "fdct-cr",
            "pix-edge",
        ][self as usize]
    }

    /// The dequantization and IDCT row type of block position `b`.
    pub fn dq(b: usize) -> Kind {
        [Kind::DqY0, Kind::DqY1, Kind::DqY2, Kind::DqY3, Kind::DqCb, Kind::DqCr][b]
    }

    /// The block position of a dequantization row type.
    pub fn dq_block(self) -> Option<usize> {
        (Kind::DqY0 as usize..=Kind::DqCr as usize).contains(&(self as usize)).then(|| self as usize - Kind::DqY0 as usize)
    }

    /// Row types with one slot family per type (all but the per-mask `MaskDc`).
    fn regular(self) -> bool {
        self != Kind::MaskDc
    }
}

/// Minimum row-capacity exponent accepted by the planner and prover (`2^7 = 128` rows per slot).
/// Above Flock's exact-window zerocheck and lincheck thresholds (`nu >= 6`) and guarantees
/// `m_bool >= 24 >= MIN_DENSE_M` for every JPEG circuit.
pub const MIN_NU: usize = 7;

/// Hard upper bound on the row-capacity exponent (`2^20 = 1,048,576` rows per slot), preventing
/// shift overflows and unbounded cell-space allocations in `Circuit::new`.
pub const MAX_NU: usize = 20;

/// Maximum number of registry slots permitted for a statement, preventing slot-explosion setups
/// when a large header is paired with a small `nu`.
pub const MAX_SLOTS: usize = 1024;

/// Minimum row-capacity exponent required by `mode` before accounting for a statement's own row
/// counts: `MIN_NU` in clear mode, or `ceil(log2(MaskGate::rows_for_claims(3))) = 9` in
/// zero-knowledge mode so the bit-bus mask table fits in a single slot.
pub fn min_nu_for_mode(mode: ProofMode) -> usize {
    match mode {
        ProofMode::Clear(_) => MIN_NU,
        ProofMode::ZeroKnowledge => {
            let need = MaskGate::rows_for_claims(3);
            (need.next_power_of_two().trailing_zeros() as usize).max(MIN_NU)
        }
    }
}

/// Row counts of every regular table type and every distinct partial DC-mask table, derived
/// directly from `(header, params, plan)` in `O(public_bytes + mcu_count)` time without
/// allocating `Layout::words` or compiling any gates.
pub(crate) fn row_counts_from_header(
    header: &PublicHeader,
    params: &DecodeParams,
    plan: &EditPlan,
) -> Result<(Counts, Vec<(u8, usize)>), String> {
    let coverage = header.coverage();
    if coverage.hashed_len == 0 || coverage.hashed_len > MAX_HASHED_LEN {
        return Err(format!(
            "covered byte length {} exceeds maximum {MAX_HASHED_LEN}",
            coverage.hashed_len
        ));
    }
    let (n_blocks, n_pad, n_mixed, stuff_rows) = if header.boxes.is_empty() {
        let padding = PaddingPlan::for_length(coverage.hashed_len);
        let mut chunk_pubs: HashMap<usize, u8> = HashMap::new();
        for (off, _) in header.public_bytes() {
            let h = coverage.to_hashed(off).ok_or("public byte is not covered")?;
            *chunk_pubs.entry(h / 16).or_insert(0) += 1;
        }
        let n_mixed = chunk_pubs.values().filter(|&&c| c < 16).count();
        let ecs = header.ecs();
        let ecs_start_h = coverage.to_hashed(ecs.start).ok_or("ECS start is not covered")?;
        let ecs_end_h = coverage.to_hashed(ecs.end).ok_or("EOI is not covered")?;
        if ecs_end_h < ecs_start_h {
            return Err("EOI precedes ECS start".into());
        }
        let stuff_last = ecs_end_h.checked_add(1).ok_or("EOI hashed offset overflows")? / 64;
        let stuff_rows = stuff_last
            .checked_sub(ecs_start_h / 64)
            .and_then(|d| d.checked_add(1))
            .ok_or("stuffing row count overflows")?;
        (padding.n_blocks, padding.has_partial_word() as usize, n_mixed, stuff_rows)
    } else {
        // `(cov_start, hashed_len, block_offset, file_end)` per box.
        let mut box_meta: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(header.boxes.len());
        let mut n_blocks = 0usize;
        for &(b_start, b_len) in &header.boxes {
            let b_end = b_start.checked_add(b_len).ok_or("box byte range overflows")?;
            let h_start = coverage.to_hashed(b_start).ok_or("box start byte is not covered")?;
            let h_end = coverage
                .runs
                .iter()
                .filter_map(|&(rs, re, rh)| {
                    let s = rs.max(b_start);
                    let e = re.min(b_end);
                    (s < e).then_some(rh + (e - rs))
                })
                .next_back()
                .ok_or("box has zero covered bytes")?;
            let bl = h_end.saturating_sub(h_start);
            if bl == 0 {
                return Err("box has zero covered bytes".into());
            }
            box_meta.push((h_start, bl, n_blocks, b_end));
            n_blocks += padded_block_count(bl);
        }
        let mut chunk_pubs: HashMap<(usize, usize), u8> = HashMap::new();
        for (off, _) in header.public_bytes() {
            let h = coverage.to_hashed(off).ok_or("public byte is not covered")?;
            let ci = box_meta.partition_point(|&(cs, cl, _, _)| cs + cl <= h);
            let &(cs, _, _, _) = box_meta.get(ci).ok_or("public byte outside box chains")?;
            *chunk_pubs.entry((ci, (h - cs) / 16)).or_insert(0) += 1;
        }
        let mut n_mixed = 0usize;
        for (&(ci, j), &c) in &chunk_pubs {
            let full_words = box_meta[ci].1 / 16;
            if j < full_words && c < 16 {
                n_mixed += 1;
            }
        }
        for (ci, &(_, bl, _, _)) in box_meta.iter().enumerate() {
            let rem = bl % 16;
            if rem != 0 {
                let c = chunk_pubs.get(&(ci, bl / 16)).copied().unwrap_or(0) as usize;
                if c < rem {
                    n_mixed += 1;
                }
            }
        }
        let ecs = header.ecs();
        let ecs_cov_start = coverage.to_hashed(ecs.start).ok_or("ECS start is not covered")?;
        let ecs_ci = box_meta.partition_point(|&(cs, cl, _, _)| cs + cl <= ecs_cov_start);
        let &(cs, cl, blk_off, file_end) = box_meta.get(ecs_ci).ok_or("ECS is outside box chains")?;
        let ecs_local_start = ecs_cov_start - cs;
        let ecs_local_end = ecs_local_start.checked_add(ecs.len()).ok_or("ECS local offset overflows")?;
        if ecs_local_end > cl {
            return Err("the ECS is not covered as one contiguous run".into());
        }
        let ecs_has_eoi = file_end >= header.eoi + 2;
        let base_m = 64 * blk_off;
        let stuff_first = (base_m + ecs_local_start) / 64;
        let stuff_last = if ecs_has_eoi {
            (base_m + ecs_local_end).checked_add(1).ok_or("EOI hashed offset overflows")? / 64
        } else {
            (base_m + ecs_local_end - 1) / 64
        };
        let stuff_rows = stuff_last
            .checked_sub(stuff_first)
            .and_then(|d| d.checked_add(1))
            .ok_or("stuffing row count overflows")?;
        (n_blocks, 0usize, n_mixed, stuff_rows)
    };
    let mcu_count = params.mcu_count();
    let ri = params.parsed.restart_interval as usize;
    let expected_restarts = if ri > 0 && mcu_count > 0 { (mcu_count - 1) / ri } else { 0 };
    let tok_rows = if expected_restarts > 0 {
        token_dri_batch_rows_for_tables(
            &params.tables,
            &params.components,
            mcu_count,
            header.n_destuffed,
            expected_restarts,
        )
    } else {
        token_batch_rows_for_tables(
            &params.tables,
            &params.components,
            mcu_count,
            header.n_destuffed,
        )
    };
    let nb = params.components.len();
    let partial_masks = plan.partial_dc_masks(nb);
    let n_mask_dc: usize = partial_masks.iter().map(|&(_, c)| c).sum();
    let dq_rows = |b: usize| plan.resize.as_ref().map_or(0, |r| r.dq_rows(b));
    let pixel_rows = plan.resize.as_ref().map_or(0, |r| r.full_src_mcus());
    let pixel_edge_rows = plan.resize.as_ref().map_or(0, |r| r.edge_src_mcus());
    let fdct_y_rows = plan.resize.as_ref().map_or(0, |r| r.fdct_y_rows());
    let fdct_cb_rows = plan.resize.as_ref().map_or(0, |r| r.fdct_cb_rows());
    let fdct_cr_rows = plan.resize.as_ref().map_or(0, |r| r.fdct_cr_rows());
    let rows = [
        n_blocks,
        n_pad,
        n_mixed,
        stuff_rows,
        mcu_count,
        tok_rows,
        expected_restarts,
        1,
        header.n_destuffed / 16 + 1,
        plan.published.len(),
        n_mask_dc,
        dq_rows(0),
        dq_rows(1),
        dq_rows(2),
        dq_rows(3),
        dq_rows(4),
        dq_rows(5),
        pixel_rows,
        fdct_y_rows,
        fdct_cb_rows,
        fdct_cr_rows,
        pixel_edge_rows,
    ];
    Ok((Counts { rows }, partial_masks))
}

/// Row counts of every regular table type and every distinct partial DC-mask table, derived
/// purely from `layout` without compiling any gates.
pub(crate) fn row_counts(layout: &Layout) -> (Counts, Vec<(u8, usize)>) {
    let nb = layout.components.len();
    let partial_masks = layout.plan.partial_dc_masks(nb);
    let n_mask_dc: usize = partial_masks.iter().map(|&(_, c)| c).sum();
    let n_blocks = layout.total_sha_blocks();
    let n_pad = if layout.chains.is_empty() {
        layout.padding.has_partial_word() as usize
    } else {
        0
    };
    let n_mixed = layout.n_mixed;
    let dq_rows = |b: usize| layout.plan.resize.as_ref().map_or(0, |r| r.dq_rows(b));
    let pixel_rows = layout.plan.resize.as_ref().map_or(0, |r| r.full_src_mcus());
    let pixel_edge_rows = layout.plan.resize.as_ref().map_or(0, |r| r.edge_src_mcus());
    let fdct_y_rows = layout.plan.resize.as_ref().map_or(0, |r| r.fdct_y_rows());
    let fdct_cb_rows = layout.plan.resize.as_ref().map_or(0, |r| r.fdct_cb_rows());
    let fdct_cr_rows = layout.plan.resize.as_ref().map_or(0, |r| r.fdct_cr_rows());
    let rows = [
        n_blocks,
        n_pad,
        n_mixed,
        layout.stuff_rows(),
        layout.mcu_count(),
        layout.token_rows(),
        layout.expected_restarts(),
        1,
        layout.stream_words(),
        layout.plan.published.len(),
        n_mask_dc,
        dq_rows(0),
        dq_rows(1),
        dq_rows(2),
        dq_rows(3),
        dq_rows(4),
        dq_rows(5),
        pixel_rows,
        fdct_y_rows,
        fdct_cb_rows,
        fdct_cr_rows,
        pixel_edge_rows,
    ];
    (Counts { rows }, partial_masks)
}

/// Total registry slots (including the zero-knowledge mask slot when `mode` is zero-knowledge)
/// needed for `counts`/`partial_masks` at row-capacity exponent `nu` (`nu <= MAX_NU`).
fn total_slots_for(counts: &Counts, partial_masks: &[(u8, usize)], mode: ProofMode, nu: usize) -> usize {
    let cap = 1usize << nu;
    let mut slots = 0usize;
    for &kind in Kind::ALL.iter().filter(|k| k.regular()) {
        let n = counts.rows[kind as usize];
        if n > 0 {
            slots = slots.saturating_add(n.div_ceil(cap));
        }
    }
    for &(_mask, count) in partial_masks {
        if count > 0 {
            slots = slots.saturating_add(count.div_ceil(cap));
        }
    }
    if matches!(mode, ProofMode::ZeroKnowledge) {
        slots = slots.saturating_add(1);
    }
    slots
}

/// Largest live row count across every table of `counts`/`partial_masks` and `mode` (including
/// the mask table in zero-knowledge mode).
fn max_table_rows(counts: &Counts, partial_masks: &[(u8, usize)], mode: ProofMode) -> usize {
    let mut max_rows = Kind::ALL
        .iter()
        .filter(|k| k.regular())
        .map(|&k| counts.rows[k as usize])
        .max()
        .unwrap_or(1);
    if let Some(m) = partial_masks.iter().map(|&(_, c)| c).max() {
        max_rows = max_rows.max(m);
    }
    if matches!(mode, ProofMode::ZeroKnowledge) {
        max_rows = max_rows.max(MaskGate::rows_for_claims(3));
    }
    max_rows.max(1)
}

fn nu_bounds_from_counts(
    counts: &Counts,
    partial_masks: &[(u8, usize)],
    mode: ProofMode,
) -> Result<(usize, usize), String> {
    let mode_min = min_nu_for_mode(mode);
    let max_rows = max_table_rows(counts, partial_masks, mode);
    let single_slot_nu = if max_rows <= (1usize << mode_min) {
        mode_min
    } else if max_rows >= (1usize << MAX_NU) {
        MAX_NU
    } else {
        max_rows.next_power_of_two().trailing_zeros() as usize
    };
    let max_nu = single_slot_nu.saturating_add(1).min(MAX_NU);
    let min_nu = (mode_min..=max_nu)
        .find(|&nu| total_slots_for(counts, partial_masks, mode, nu) <= MAX_SLOTS)
        .ok_or_else(|| {
            let slots = total_slots_for(counts, partial_masks, mode, MAX_NU);
            format!(
                "statement requires {slots} registry slots even at maximum nu = {MAX_NU} (limit {MAX_SLOTS})"
            )
        })?;
    Ok((min_nu, max_nu))
}

fn validate_nu_from_counts(
    counts: &Counts,
    partial_masks: &[(u8, usize)],
    mode: ProofMode,
    nu: usize,
) -> Result<(), String> {
    if nu < MIN_NU {
        return Err(format!("row-capacity exponent nu = {nu} is below minimum {MIN_NU}"));
    }
    if nu > MAX_NU {
        return Err(format!("row-capacity exponent nu = {nu} exceeds maximum {MAX_NU}"));
    }
    let mode_min = min_nu_for_mode(mode);
    if nu < mode_min {
        let need = MaskGate::rows_for_claims(3);
        return Err(format!(
            "row-capacity exponent nu = {nu} (capacity {}) is smaller than the {need} live rows required in {} mode (minimum nu = {mode_min})",
            1usize << nu,
            mode.name(),
        ));
    }
    let max_rows = max_table_rows(counts, partial_masks, mode);
    let (min_nu, max_nu) = nu_bounds_from_counts(counts, partial_masks, mode)?;
    if nu > max_nu {
        return Err(format!(
            "row-capacity exponent nu = {nu} exceeds upper bound {max_nu} for this statement (largest table has {max_rows} rows)"
        ));
    }
    let slots = total_slots_for(counts, partial_masks, mode, nu);
    if slots > MAX_SLOTS {
        return Err(format!(
            "row-capacity exponent nu = {nu} requires {slots} registry slots, exceeding limit {MAX_SLOTS} (minimum nu = {min_nu} for this statement)"
        ));
    }
    Ok(())
}

/// Accepted inclusive range `(min_nu, max_nu)` for `(header, params, plan, mode)`, computed
/// before allocating `Layout::words` or compiling gates.
pub(crate) fn nu_bounds_for_header(
    header: &PublicHeader,
    params: &DecodeParams,
    plan: &EditPlan,
    mode: ProofMode,
) -> Result<(usize, usize), String> {
    let (counts, partial_masks) = row_counts_from_header(header, params, plan)?;
    nu_bounds_from_counts(&counts, &partial_masks, mode)
}

/// Validate `nu` against `(header, params, plan, mode)` before allocating `Layout::words` or
/// compiling gates.
pub(crate) fn validate_nu_for_header(
    header: &PublicHeader,
    params: &DecodeParams,
    plan: &EditPlan,
    mode: ProofMode,
    nu: usize,
) -> Result<(), String> {
    let (counts, partial_masks) = row_counts_from_header(header, params, plan)?;
    validate_nu_from_counts(&counts, &partial_masks, mode, nu)
}

/// Accepted inclusive range `(min_nu, max_nu)` for `(layout, mode)`, computed before any gate
/// compilation or circuit setup.
///
/// - `min_nu` enforces the mode floor (`MIN_NU` clear, `9` for the 512-row zero-knowledge mask
///   table) and the statement's `MAX_SLOTS` slot-count budget.
/// - `max_nu` is `(single_slot_nu + 1).min(MAX_NU)`, where `single_slot_nu` is the smallest
///   exponent `>= mode_min_nu` that fits the largest table in one slot.
pub fn nu_bounds(layout: &Layout, mode: ProofMode) -> Result<(usize, usize), String> {
    let (counts, partial_masks) = row_counts(layout);
    nu_bounds_from_counts(&counts, &partial_masks, mode)
}

/// Validate a caller-supplied or statement-recorded row-capacity exponent `nu` before setup.
pub fn validate_nu(layout: &Layout, mode: ProofMode, nu: usize) -> Result<(), String> {
    let (counts, partial_masks) = row_counts(layout);
    validate_nu_from_counts(&counts, &partial_masks, mode, nu)
}

/// Lightweight pre-setup size plan derived from a [`Layout`] and [`ProofMode`] without
/// building the full wire graph or allocating witness buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CircuitPlan {
    /// Planned (or validated caller-supplied) row-capacity exponent `nu`.
    pub nu: usize,
    /// Padded Boolean union domain exponent `m_bool`.
    pub m_bool: usize,
    /// Committed dense-stack words (live table rows + ZK mask table + ZK free-region estimate).
    pub dense_words: usize,
    /// Committed size exponent `m` (`log2(committed_words) + 7`) selecting the Ligerito PCS config.
    pub dense_m: usize,
    /// Total nonlinear R1CS constraints across all live table rows (matching `Report::constraints()`).
    pub constraints: usize,
    /// Ligerito PCS profile used for this mode.
    pub profile: LigeritoProfile,
    /// Upper bound on interactive Fiat--Shamir challenge sites in ZK mode (`None` in clear mode).
    pub zk_sites_upper: Option<usize>,
}

/// Plan `nu`, `m_bool`, and `dense_m` for `(layout, nu, mode)` and verify that the resulting
/// committed size has a registered Ligerito PCS configuration (and fits within the 2x downscale
/// memory cap and ZK challenge-site budget), without constructing the full circuit wire graph.
pub fn plan_circuit(layout: &Layout, nu: Option<usize>, mode: ProofMode) -> Result<CircuitPlan, String> {
    match nu {
        Some(n) => validate_nu(layout, mode, n)?,
        None => {
            let _ = nu_bounds(layout, mode)?;
        }
    }
    if let Some(rp) = layout.plan.resize.as_ref()
        && rp.tables.iter().chain(&rp.src_tables).flatten().any(|&v| v == 0 || v > 255)
    {
        return Err("quantization table entry outside 1..=255".into());
    }
    let (counts, partial_masks) = row_counts(layout);
    let rows = counts.rows;
    let is_zk = matches!(mode, ProofMode::ZeroKnowledge);
    let profile = match mode {
        ProofMode::Clear(p) => p,
        ProofMode::ZeroKnowledge => LigeritoProfile::SecureZk,
    };

    let has_dri = layout.restart_interval > 0;
    let expected_restarts = layout.expected_restarts();
    let tok_key = if expected_restarts > 0 {
        GateKey::TokenRowDri { tables: layout.tables.clone() }
    } else {
        GateKey::TokenRow { tables: layout.tables.clone() }
    };
    let stuff_key = if has_dri { GateKey::StuffDri } else { GateKey::Stuff };
    let tail_key = if has_dri { GateKey::TailDri } else { GateKey::Tail };

    // Compile lightweight gate metadata at nu = 0 (skipping walk plans and unused resize gates).
    let (((((), mcu_cg), tok_cg), rst_cg), (stuff_cg, (stream_cg, (tail_cg, (splice_cg, redact_cg))))) = rayon::join(
        || {
            rayon::join(
                || {
                    rayon::join(
                        || {
                            rayon::join(
                                || {
                                    if rows[Kind::Sha as usize] > 0 {
                                        warm_sha256_gate_for(!flock_core::verifier_sparse_lc_enabled());
                                    }
                                },
                                || compile_jpeg_gate(GateKey::McuScan { components: layout.components.clone() }, 0, false),
                            )
                        },
                        || compile_jpeg_gate(tok_key.clone(), 0, false),
                    )
                },
                || (expected_restarts > 0).then(|| compile_jpeg_gate(GateKey::Restart, 0, false)),
            )
        },
        || {
            rayon::join(
                || compile_jpeg_gate(stuff_key.clone(), 0, false),
                || {
                    rayon::join(
                        || compile_jpeg_gate(GateKey::Stream, 0, false),
                        || {
                            rayon::join(
                                || compile_jpeg_gate(tail_key.clone(), 0, false),
                                || {
                                    rayon::join(
                                        || compile_jpeg_gate(GateKey::Splice, 0, false),
                                        || compile_jpeg_gate(GateKey::Redact, 0, false),
                                    )
                                },
                            )
                        },
                    )
                },
            )
        },
    );
    let resize_cgs = layout.plan.resize.as_ref().map(|rp| {
        if rp.is_requant() {
            return requant_gates(rp, false);
        }
        if rp.filter.is_scaled() {
            return resize_scaled_gates(rp, &rows, false);
        }
        if rp.filter.is_halfscale() {
            return resize_halfscale_gates(rp, &rows, false);
        }
        if rp.is_box_444() {
            return resize_444_gates(rp, &rows, false);
        }
        if !rp.v2 {
            return resize_422_gates(rp, &rows, false);
        }
        let tables = rp.tables;
        let src_tables = rp.src_tables;
        let with_dummy = rp.has_dummy_luma();
        let with_bottom_edge = rp.has_bottom_edge();
        let dq_key = |b: usize| GateKey::Dequant { block: b, edges: b >= 4, table: src_tables[[0, 0, 0, 0, 1, 2][b]] };
        let ((dq, (pix, pix_edge)), (fdct_y, (fdct_cb, fdct_cr))) = rayon::join(
            || {
                rayon::join(
                    || (0..6usize).into_par_iter().map(|b| compile_resize_gate(dq_key(b), 0, false)).collect::<Vec<_>>(),
                    || {
                        rayon::join(
                            || (rows[Kind::Pixel as usize] > 0).then(|| compile_resize_gate(GateKey::Pixel, 0, false)),
                            || (rows[Kind::PixelEdge as usize] > 0).then(|| compile_resize_gate(GateKey::PixelEdge, 0, false)),
                        )
                    },
                )
            },
            || {
                rayon::join(
                    || (rows[Kind::FdctY as usize] > 0).then(|| compile_resize_gate(GateKey::FdctY { with_dummy, table: tables[0] }, 0, false)),
                    || {
                        rayon::join(
                            || (rows[Kind::FdctCb as usize] > 0).then(|| compile_resize_gate(GateKey::FdctC { with_bottom_edge, table: tables[1] }, 0, false)),
                            || (rows[Kind::FdctCr as usize] > 0).then(|| compile_resize_gate(GateKey::FdctC { with_bottom_edge, table: tables[2] }, 0, false)),
                        )
                    },
                )
            },
        );
        ResizeCompiledGates { dq, pix, pix_edge, fdct_y, fdct_cb, fdct_cr }
    });

    let r1cs_nonlinear = |r1cs: &flock_core::r1cs::BlockR1cs| -> usize {
        let pin = r1cs.const_pin;
        r1cs.b_0
            .rows
            .iter()
            .filter(|r| !r.is_empty() && !(r.len() == 1 && Some(r[0]) == pin))
            .count()
    };
    let sha_nonlinear = if rows[Kind::Sha as usize] > 0 {
        let t = <Sha256Gate as flock_core::circuit::builder::GateType>::table(&Sha256Gate::new());
        let pin = t.const_pin;
        t.b_0
            .rows
            .iter()
            .filter(|r| !r.is_empty() && !(r.len() == 1 && Some(r[0]) == pin))
            .count()
    } else {
        0
    };

    // (k_log, useful_bits, nonlinear) per Kind.
    let spec_dim = |k: Kind| -> (usize, usize, usize) {
        let gate_dim = |cg: &CompiledGate| {
            (cg.gate.k_log(), cg.gate.useful_bits(), r1cs_nonlinear(cg.gate.r1cs()))
        };
        match k {
            Kind::Sha => (sha2::K_LOG, sha2::USEFUL_BITS, sha_nonlinear),
            Kind::Pad => (verbatim_hash::gate::PAD_WORD_K_LOG, 385, 0),
            Kind::Splice => gate_dim(&splice_cg),
            Kind::Stuff => gate_dim(&stuff_cg),
            Kind::Mcu => gate_dim(&mcu_cg),
            Kind::Token => gate_dim(&tok_cg),
            Kind::Restart => rst_cg.as_ref().map_or((7, 0, 0), gate_dim),
            Kind::Tail => gate_dim(&tail_cg),
            Kind::Stream => gate_dim(&stream_cg),
            Kind::Redact | Kind::MaskDc => gate_dim(&redact_cg),
            Kind::Pixel
            | Kind::PixelEdge
            | Kind::FdctY
            | Kind::FdctCb
            | Kind::FdctCr
            | Kind::DqY0
            | Kind::DqY1
            | Kind::DqY2
            | Kind::DqY3
            | Kind::DqCb
            | Kind::DqCr => match &resize_cgs {
                None => (7, 0, 0),
                Some(rcg) => match (k, k.dq_block()) {
                    (_, Some(b)) => rcg.dq.get(b).map_or((7, 0, 0), gate_dim),
                    (Kind::Pixel, _) => rcg.pix.as_ref().map_or((7, 0, 0), gate_dim),
                    (Kind::PixelEdge, _) => rcg.pix_edge.as_ref().map_or((7, 0, 0), gate_dim),
                    (Kind::FdctY, _) => rcg.fdct_y.as_ref().map_or((7, 0, 0), gate_dim),
                    (Kind::FdctCb, _) => rcg.fdct_cb.as_ref().map_or((7, 0, 0), gate_dim),
                    (Kind::FdctCr, _) => rcg.fdct_cr.as_ref().map_or((7, 0, 0), gate_dim),
                    _ => (7, 0, 0),
                },
            },
        }
    };

    let mut types: Vec<(usize, usize)> =
        Kind::ALL.iter().filter(|k| k.regular()).map(|&k| (rows[k as usize], spec_dim(k).0)).collect();
    for &(_mask, count) in &partial_masks {
        types.push((count, spec_dim(Kind::MaskDc).0));
    }
    let planned_nu = match nu {
        Some(n) => n,
        None => {
            let lo = (MIN_NU..=MAX_NU)
                .find(|&n| total_slots_for(&counts, &partial_masks, mode, n) <= MAX_SLOTS)
                .unwrap_or(MAX_NU);
            let mut n = plan_nu(&types, lo);
            if is_zk {
                let need = MaskGate::rows_for_claims(3);
                while (1usize << n) < need {
                    n += 1;
                }
            }
            n
        }
    };

    let mut padded_bits: u128 = types
        .iter()
        .filter(|t| t.0 > 0)
        .map(|&(r, k_log)| (r.div_ceil(1usize << planned_nu) as u128) << (planned_nu + k_log))
        .sum();
    if is_zk {
        padded_bits += 1u128 << (planned_nu + MaskGate::K_LOG);
    }
    let m_bool = (padded_bits.next_power_of_two().trailing_zeros() as usize).max(MIN_DENSE_M);

    let mut slot_dense_words: usize = 0;
    let mut constraints: usize = 0;
    for &k in Kind::ALL.iter().filter(|k| k.regular()) {
        let r = rows[k as usize];
        if r > 0 {
            let (k_log, useful, nl) = spec_dim(k);
            let used_cols = useful.div_ceil(128).min(1usize << (k_log - 7));
            slot_dense_words = slot_dense_words.saturating_add(r.saturating_add(0).saturating_mul(used_cols));
            constraints = constraints.saturating_add(r.saturating_mul(nl));
        }
    }
    let (mask_k_log, mask_useful, mask_nl) = spec_dim(Kind::MaskDc);
    let mask_used_cols = mask_useful.div_ceil(128).min(1usize << (mask_k_log - 7));
    for &(_mask, count) in &partial_masks {
        slot_dense_words = slot_dense_words.saturating_add(count.saturating_mul(mask_used_cols));
        constraints = constraints.saturating_add(count.saturating_mul(mask_nl));
    }
    if is_zk {
        let mask_rows = MaskGate::rows_for_claims(3);
        let mask_words = MaskGate::USEFUL_BITS.div_ceil(128);
        slot_dense_words = slot_dense_words.saturating_add(mask_rows * mask_words);
    }

    // In ZK mode, the free region holds the pad tape (a few thousand words); include a small
    // conservative allowance so boundary cases near a power-of-two word count are reflected.
    let free_words_est = if is_zk { 4096 } else { 0 };
    let dense_words = slot_dense_words.saturating_add(free_words_est);
    let floor_words = 1usize << (MIN_DENSE_M - 7);
    let packed_len = 1usize << (m_bool - 7);
    let committed_words = dense_words.next_power_of_two().max(floor_words).min(packed_len);
    let dense_m = committed_words.trailing_zeros() as usize + 7;

    if let Some(cap) = pixel_dense_cap(&layout.plan)
        && dense_m > cap
    {
        return Err(format!(
            "the pixel-domain edit requires committed size m = {dense_m}, above the largest supported m = {cap}"
        ));
    }

    if embedded_security_config(dense_m, profile).is_none() {
        return Err(format!(
            "no {} PCS configuration registered for planned committed size m = {dense_m}",
            profile.as_str()
        ));
    }

    let zk_sites_upper = if is_zk {
        let log_n = dense_m - LOG_PACKING;
        let initial_k = embedded_initial_k(dense_m, LigeritoProfile::SecureZk)
            .ok_or_else(|| format!("no SecureZk PCS configuration for committed size m = {dense_m}"))?;
        let lig = verifier_config_for(log_n, initial_k, LigeritoProfile::SecureZk)?;
        let gkr_sites = |mu: usize| 1 + 2 * mu + mu * mu.saturating_sub(1) / 2;
        let cap = 1usize << planned_nu;
        let nb = layout.components.len();

        // Exact BitBus port counts per side (including the ZK MaskTable's 1 Send + 1 Recv port).
        let tok_send_per_slot = if expected_restarts > 0 { 2 * TOK_BATCH } else { TOK_BATCH };
        let stuff_send_per_slot = if has_dri { 128 } else { 64 };
        let rst_slots = if expected_restarts > 0 { rows[Kind::Restart as usize].div_ceil(cap) } else { 0 };
        let send_ports = rows[Kind::Mcu as usize].div_ceil(cap) * (64 * nb)
            + rows[Kind::Token as usize].div_ceil(cap) * tok_send_per_slot
            + rst_slots
            + rows[Kind::Tail as usize].div_ceil(cap)
            + rows[Kind::Stuff as usize].div_ceil(cap) * stuff_send_per_slot
            + 1;
        let recv_ports = rows[Kind::Token as usize].div_ceil(cap) * TOK_BATCH
            + rst_slots * 2
            + if has_dri { rows[Kind::Tail as usize].div_ceil(cap) } else { 0 }
            + rows[Kind::Stream as usize].div_ceil(cap) * (128 + 16)
            + 1;
        let c_bus = send_ports.max(recv_ports).max(1).next_power_of_two().trailing_zeros() as usize;
        let mu_b = planned_nu + c_bus;

        // Guaranteed upper bound on `CellSpace::mu()` (`planned_nu + ceil(log2(gate_io_slots + public_slots))`),
        // accounting for unpruned per-slot IO word columns plus public/fixed-public segment words.
        let is_halfscale = layout.plan.resize.as_ref().is_some_and(|r| r.filter.is_halfscale());
        let scaled = layout.plan.resize.as_ref().filter(|r| r.filter.is_scaled());
        let is_box_444 = layout.plan.resize.as_ref().is_some_and(|r| r.is_box_444());
        let io_words_upper = |k: Kind| -> usize {
            match k {
                Kind::Sha => 8,
                Kind::Pad => 3,
                Kind::Splice => 4,
                Kind::Stuff => 7,
                Kind::Mcu => 4 + nb * COEF_WORDS,
                Kind::Token => 2 + layout.tok_batch_words,
                Kind::Restart => 5,
                Kind::Tail => if has_dri { 4 } else { 3 },
                Kind::Stream => 4,
                Kind::Redact | Kind::MaskDc => 2,
                Kind::DqY0 | Kind::DqY1 | Kind::DqY2 | Kind::DqY3 | Kind::DqCb | Kind::DqCr => match scaled {
                    Some(r) => r.scaled_dq_io_words(k.dq_block().unwrap_or(0)),
                    None if is_halfscale => 8,
                    None => 19,
                },
                Kind::Pixel => if is_box_444 { 54 } else { 46 },
                Kind::PixelEdge => if is_box_444 { 57 } else { 49 },
                Kind::FdctY => 11,
                Kind::FdctCb | Kind::FdctCr => if is_halfscale || scaled.is_some() { 11 } else { 15 },
            }
        };
        let mut gate_cell_slots: usize = Kind::ALL
            .iter()
            .filter(|k| k.regular() && rows[**k as usize] > 0)
            .map(|&k| rows[k as usize].div_ceil(cap) * io_words_upper(k))
            .sum();
        for &(_mask, count) in &partial_masks {
            gate_cell_slots += count.div_ceil(cap) * io_words_upper(Kind::MaskDc);
        }
        let pub_words_upper = layout.words.len()
            + layout.stuff_rows()
            + 256
            + 4 * layout.chains.len()
            + layout.plan.published.len() * COEF_WORDS
            + layout.plan.published_mcus
            + layout.plan.resize.as_ref().map_or(0, |r| r.out_blocks() * COEF_WORDS);
        let total_cell_slots = gate_cell_slots.saturating_add(pub_words_upper.div_ceil(cap)).max(1);
        let c_w = total_cell_slots.next_power_of_two().trailing_zeros() as usize;
        let mu_w = planned_nu + c_w;
        if mu_w > ZK_MAX_DUAL_GKR_MU || mu_b > ZK_MAX_DUAL_GKR_MU {
            return Err(format!(
                "planned ZK grand-product dimension (mu_w = {mu_w}, mu_b = {mu_b}) exceeds ZK_MAX_DUAL_GKR_MU ({ZK_MAX_DUAL_GKR_MU})"
            ));
        }

        let kappa = m_bool.saturating_sub(LOG_PACKING + planned_nu);
        let total_slots = total_slots_for(&counts, &partial_masks, mode, planned_nu);
        let sites = gkr_sites(mu_w)
            + (gkr_sites(mu_b) + 1 + mu_b + 1 + kappa + 1)
            + (2 + m_bool.saturating_sub(K_SKIP))
            + (1 + 1 + total_slots + m_bool.saturating_sub(planned_nu + K_SKIP) + 1)
            + 2
            + (3 + 4 + 4 * log_n)
            + (5 + lig.initial_k + lig.recursive_ks.iter().sum::<usize>() + 3 * lig.recursive_steps);
        if sites > ZK_MAX_CHALLENGE_SITES {
            return Err(format!(
                "planned ZK challenge sites upper bound {sites} exceeds ZK_MAX_CHALLENGE_SITES ({ZK_MAX_CHALLENGE_SITES})"
            ));
        }
        Some(sites)
    } else {
        None
    };

    Ok(CircuitPlan {
        nu: planned_nu,
        m_bool,
        dense_words,
        dense_m,
        constraints,
        profile,
        zk_sites_upper,
    })
}

/// Choose the row capacity `2^nu` in `lo..=hi` (`lo >= MIN_NU`, `hi <= MAX_NU`): prefers the
/// largest `nu` achieving the minimum padded Boolean extent `m_min` whenever it uses `<= 32`
/// registry slots (avoiding gratuitous `m_bool` doubling at 12.5 MP), falling back to `m_min + 1`
/// only when `m_min` would require `> 32` slots.
fn plan_nu(types: &[(usize, usize)], lo: usize) -> usize {
    let lo = lo.clamp(MIN_NU, MAX_NU);
    let max_rows = types.iter().map(|t| t.0).max().unwrap_or(1).max(1);
    let hi = if max_rows >= (1usize << MAX_NU) {
        MAX_NU
    } else {
        (max_rows.next_power_of_two().trailing_zeros() as usize).max(lo).min(MAX_NU)
    };
    let m_of = |nu: usize| -> usize {
        let extent: u128 =
            types.iter().filter(|t| t.0 > 0).map(|&(rows, k)| (rows.div_ceil(1 << nu) as u128) << (nu + k)).sum();
        extent.next_power_of_two().trailing_zeros() as usize
    };
    let slots_of = |nu: usize| -> usize {
        types.iter().filter(|t| t.0 > 0).map(|&(rows, _)| rows.div_ceil(1 << nu)).sum()
    };
    let m_min = (lo..=hi).map(m_of).min().unwrap_or(0);
    if let Some(nu) = (lo..=hi).rev().find(|&nu| m_of(nu) == m_min && slots_of(nu) <= 32) {
        return nu;
    }
    (lo..=hi).rev().find(|&nu| m_of(nu) <= m_min + 1).unwrap_or(lo)
}

/// The source of one input value the online phase supplies, in declaration order.
#[derive(Clone, Copy, Debug)]
enum Src {
    /// A value fixed by the statement (constants, public header words).
    Value(F128),
    /// Hashed message word `w` with the bytes outside `keep` cleared.
    Msg { w: u32, keep: u128 },
    ShaIn { block: u32, half: u8 },
    StuffIn(u32),
    StateIn(u32),
    Coef { m: u32, w: u16 },
    TokStateIn(u32),
    TokIn { batch: u32, word: u8 },
    RstKeyIn(u32),
    RstFin(u32),
    RstWin(u32),
    Cur(u32),
    Start(u32),
    Valid(u32),
    TailWin,
    /// Edge word `k` (`4 * chroma component + edge`) of MCU `m`'s chroma IDCT rows.
    Edge { m: u32, k: u8 },
    /// Coefficient word `w` of output block `idx` (downscale edit).
    OutCoef { idx: u32, w: u8 },
}

/// One entry of the public segment, in publication order.
#[derive(Clone, Copy, Debug)]
enum Pub {
    Value(F128),
    Digest(u8),
    BoxDigest { box_idx: u16, half: u8 },
    /// Coefficient word `w` (1..6) of published block `idx`.
    BlockCoef { idx: u32, w: u16 },
    /// The redacted first coefficient word of published block `idx`.
    BlockAc0(u32),
    /// The absolute DC values (full or masked) of published MCU ordinal `ord`.
    McuDc(u32),
    /// Coefficient word `w` of output block `idx` of the downscale (absolute DC in slot 0).
    OutCoef { idx: u32, w: u8 },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JpegProof {
    pub commitment: Commitment,
    pub proof: R1csProofCircuitMerged,
}

impl JpegProof {
    pub fn serialized_size(&self) -> usize {
        bincode::serialized_size(&(&self.commitment, &self.proof)).expect("proof size") as usize
    }

    /// The serialized commitment and proof (the bytes [`Self::serialized_size`] counts).
    pub fn to_bytes(&self) -> Vec<u8> {
        bincode::serialize(&(&self.commitment, &self.proof)).expect("proof bytes")
    }
}

/// One declared slot.
struct SlotEntry {
    id: SlotId,
    kind: Kind,
    /// The Boolean gadget, `None` for SHA-256.
    gate: Option<BooleanGate>,
}

/// The rows of one slot, as the prover packs them.
#[derive(Clone, Debug)]
pub enum SlotRows {
    Sha(Vec<Compression>),
    Bool(Vec<Box<[F128]>>),
}

#[derive(Clone, Copy)]
enum RowsRef<'a> {
    Sha(&'a [Compression]),
    Bool(&'a [Box<[F128]>]),
}

/// The shape-building state: the builder and the two tapes kept in sync with it.
struct Build {
    sb: ShapeBuilder,
    tape: Vec<Src>,
    publics: Vec<Pub>,
    fixed: HashMap<u128, Wire>,
    record_tape: bool,
    fast_gate: bool,
}

impl Build {
    #[inline]
    fn gate0(&mut self, slot: SlotId, inputs: &[Wire]) {
        if self.fast_gate {
            self.sb.gate0(slot, inputs);
        } else {
            let _ = self.sb.gate(slot, inputs);
        }
    }

    #[inline]
    fn gate1(&mut self, slot: SlotId, inputs: &[Wire]) -> Wire {
        if self.fast_gate {
            self.sb.gate1(slot, inputs)
        } else {
            self.sb.gate(slot, inputs)[0]
        }
    }

    #[inline]
    fn gate_array<const N: usize>(&mut self, slot: SlotId, inputs: &[Wire]) -> [Wire; N] {
        if self.fast_gate {
            self.sb.gate_array(slot, inputs)
        } else {
            let o = self.sb.gate(slot, inputs);
            std::array::from_fn(|i| o[i])
        }
    }

    #[inline]
    fn gate_into(&mut self, slot: SlotId, inputs: &[Wire], out: &mut [Wire]) {
        if self.fast_gate {
            self.sb.gate_into(slot, inputs, out);
        } else {
            let o = self.sb.gate(slot, inputs);
            out.copy_from_slice(&o);
        }
    }
    #[inline]
    fn input(&mut self, s: Src) -> Wire {
        if self.record_tape {
            self.tape.push(s);
        }
        self.sb.input()
    }

    fn fixed(&mut self, v: u128) -> Wire {
        if let Some(&w) = self.fixed.get(&v) {
            return w;
        }
        if self.record_tape {
            self.tape.push(Src::Value(f128(v)));
        }
        self.publics.push(Pub::Value(f128(v)));
        let w = self.sb.fixed_public_input(f128(v));
        self.fixed.insert(v, w);
        w
    }

    #[inline]
    fn public(&mut self, s: Src, p: Pub) -> Wire {
        if self.record_tape {
            self.tape.push(s);
        }
        self.publics.push(p);
        self.sb.public_input()
    }

    #[inline]
    fn publish(&mut self, w: Wire, p: Pub) {
        self.publics.push(p);
        self.sb.publish(w);
    }

    /// A fresh input holding the value of `prev`, which the wiring makes equal to it.
    #[inline]
    fn chained(&mut self, s: Src, prev: Wire) -> Wire {
        let w = self.input(s);
        self.sb.connect(w, prev);
        w
    }
}

/// The circuit for one public header and edit plan.
pub struct JpegCircuit {
    pub layout: Layout,
    pub counts: Counts,
    pub nu: usize,
    shape: CircuitShape,
    plan: Option<FillPlan>,
    slots: Vec<SlotEntry>,
    input_names: [Vec<String>; Kind::N],
    tape: Vec<Src>,
    publics: Vec<Pub>,
    profile: LigeritoProfile,
    /// Zero-knowledge mode: the mask table (its slot and lincheck circuit). `None` for the
    /// clear circuit.
    mask: Option<MaskTable>,
    /// True when built via [`Self::try_for_verifier`]; allows the verifier to
    /// fold base matrices directly in row-major order without building CSC
    /// transposes.
    verifier_only: bool,
}

/// How an edit proof is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProofMode {
    /// The clear circuit under a Ligerito profile (the default profile is `Fast`).
    Clear(LigeritoProfile),
    /// The zero-knowledge circuit: the mask table with the bit-bus blinding ports, the free
    /// region of the pad tape, the `SecureZk` profile. The proof reveals nothing beyond the
    /// public statement; note that custom `DHT` tables are public statement data (signed header
    /// bytes) and may reveal symbol statistics of the whole source image, including hidden
    /// regions, whereas Annex K files reveal nothing extra.
    ZeroKnowledge,
}

impl Default for ProofMode {
    fn default() -> Self {
        Self::Clear(LigeritoProfile::default())
    }
}

impl ProofMode {
    /// `fast`, `secure_zk` (clear circuits under those profiles) or `zk`.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "fast" => Ok(Self::Clear(LigeritoProfile::Fast)),
            "secure_zk" => Ok(Self::Clear(LigeritoProfile::SecureZk)),
            "zk" => Ok(Self::ZeroKnowledge),
            _ => Err(format!("unknown proof mode {s} (fast, secure_zk, zk)")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Clear(LigeritoProfile::Fast) => "fast",
            Self::Clear(LigeritoProfile::SecureZk) => "secure_zk",
            Self::Clear(_) => "clear-other",
            Self::ZeroKnowledge => "zk",
        }
    }
}

impl JpegCircuit {
    pub fn new(header: &PublicHeader, params: &DecodeParams, plan: EditPlan) -> Self {
        Self::with_nu(Layout::new(header, params, plan), None)
    }

    /// The circuit for `mode`, validating any explicit `nu` (and the statement's slot budget)
    /// before compiling or lowering any gates.
    pub fn try_with_mode(layout: Layout, nu: Option<usize>, mode: ProofMode) -> Result<Self, String> {
        Self::try_build_mode(layout, nu, mode, false)
    }

    /// Build a [`JpegCircuit`] configured solely for verification: identical
    /// `Registry`, `Circuit`, `sigma`, `public_columns`, `bit_bus`, and digests,
    /// while skipping prover-only [`WalkPlan`], step/input tapes, and [`FillPlan`].
    pub fn try_for_verifier(layout: Layout, nu: Option<usize>, mode: ProofMode) -> Result<Self, String> {
        Self::try_build_mode(layout, nu, mode, true)
    }

    fn try_build_mode(
        layout: Layout,
        nu: Option<usize>,
        mode: ProofMode,
        verifier_only: bool,
    ) -> Result<Self, String> {
        match nu {
            Some(n) => validate_nu(&layout, mode, n)?,
            None => {
                let _ = nu_bounds(&layout, mode)?;
            }
        }
        match mode {
            ProofMode::Clear(profile) => {
                let mut c = Self::build(layout, nu, None, verifier_only)?;
                c.profile = profile;
                let union = c.union_instance();
                let _ = c.try_pcs_params(&union)?;
                Ok(c)
            }
            ProofMode::ZeroKnowledge => Self::build_zk(layout, nu, verifier_only),
        }
    }

    /// The circuit for `mode`: [`Self::with_nu`] under the mode's profile, or
    /// [`Self::with_nu_zk`]. Panics if an explicit `nu` is out of range (prefer
    /// [`Self::try_with_mode`] for untrusted statements).
    pub fn with_mode(layout: Layout, nu: Option<usize>, mode: ProofMode) -> Self {
        Self::try_with_mode(layout, nu, mode).unwrap_or_else(|e| panic!("{e}"))
    }

    /// The clear circuit under the default profile.
    pub fn with_nu(layout: Layout, nu: Option<usize>) -> Self {
        Self::with_mode(layout, nu, ProofMode::default())
    }

    /// The zero-knowledge circuit: the clear circuit's tables, wiring, bus ports and public
    /// segment, plus the mask table (with one Send and one Recv blinding port on the bit bus)
    /// over a registry carrying the free region of the pad tape; proved under `SecureZk`.
    /// The free region is a function of the public shape: the shape is built once without
    /// it, the pad tape is measured on that shape, and the region is then set on it.
    pub fn with_nu_zk(layout: Layout, nu: Option<usize>) -> Self {
        Self::with_mode(layout, nu, ProofMode::ZeroKnowledge)
    }

    fn build_zk(layout: Layout, nu: Option<usize>, verifier_only: bool) -> Result<Self, String> {
        let trace = flock_core::setup_trace_enabled();
        let mut circuit = Self::build(layout, nu, Some(FreeRegion::NONE), verifier_only)?;
        let t0 = std::time::Instant::now();
        let mut prev = t0;
        let mut lap = |what: &str| {
            if trace {
                let now = std::time::Instant::now();
                eprintln!(
                    "  [setup] zk/{what}: +{:.3} s ({:.3} s)",
                    now.duration_since(prev).as_secs_f64(),
                    now.duration_since(t0).as_secs_f64()
                );
                prev = now;
            }
        };
        let free = zk_free_region(&circuit.shape);
        lap("free_region");
        circuit.shape.set_free_region(free);
        lap("set_free_region+digests");
        let union = circuit.union_instance();
        if let Some(cap) = pixel_dense_cap(&circuit.layout.plan)
            && union.dense_m() > cap
        {
            return Err(format!(
                "the pixel-domain edit requires committed size m = {}, above the largest supported m = {cap}",
                union.dense_m()
            ));
        }
        let mask = circuit.mask.as_ref().ok_or("missing zero-knowledge mask table")?;
        let params = zk_pcs_params(&union).ok_or_else(|| {
            format!("no SecureZk PCS configuration for committed size m = {}", union.dense_m())
        })?;
        // Pre-populate the mask lincheck (when using CSC) and walk every wire class once
        // during setup so verification fails early with an error on unsupported shapes.
        if !verifier_only || !flock_core::verifier_sparse_lc_enabled() {
            let _ = mask.lincheck_circuit();
        }
        lap("mask lincheck");
        check_zk_circuit(&circuit.shape, mask, &params)
            .map_err(|e| format!("zero-knowledge circuit rejected: {e:?}"))?;
        lap("check_zk_circuit");
        if verifier_only {
            circuit.shape.drop_online_metadata();
            circuit.shape.circuit.drop_wires();
        }
        trim_heap();
        lap("drop+trim");
        Ok(circuit)
    }

    /// `zk`: `None` for the clear circuit, else the free region of the zero-knowledge circuit
    /// (the mask table is added). Any explicit `Some(nu)` must already have been validated.
    fn build(
        mut layout: Layout,
        nu: Option<usize>,
        zk: Option<FreeRegion>,
        verifier_only: bool,
    ) -> Result<Self, String> {
        let trace = std::env::var("VERBATIM_TRACE").is_ok() || flock_core::setup_trace_enabled();
        let t0 = std::time::Instant::now();
        let mut prev = t0;
        let mut lap = |what: &str| {
            if trace {
                let now = std::time::Instant::now();
                eprintln!(
                    "  [setup] {what}: +{:.3} s ({:.3} s)",
                    now.duration_since(prev).as_secs_f64(),
                    now.duration_since(t0).as_secs_f64()
                );
                prev = now;
            }
        };
        if let Some(rp) = layout.plan.resize.as_ref()
            && rp.tables.iter().chain(&rp.src_tables).flatten().any(|&v| v == 0 || v > 255)
        {
            return Err("quantization table entry outside 1..=255".into());
        }
        let nb = layout.components.len();
        let all_mask = ((1u16 << nb) - 1) as u8;
        let (counts, partial_masks) = row_counts(&layout);
        let rows = counts.rows;
        let n_blocks = rows[Kind::Sha as usize];
        let pixel_edge_rows = rows[Kind::PixelEdge as usize];
        let warm_walk = !verifier_only;
        let warm_csc = !verifier_only || !flock_core::verifier_sparse_lc_enabled();

        let has_dri = layout.restart_interval > 0;
        let expected_restarts = layout.expected_restarts();
        let tok_key = if expected_restarts > 0 {
            GateKey::TokenRowDri { tables: layout.tables.clone() }
        } else {
            GateKey::TokenRow { tables: layout.tables.clone() }
        };
        let stuff_key = if has_dri { GateKey::StuffDri } else { GateKey::Stuff };
        let tail_key = if has_dri { GateKey::TailDri } else { GateKey::Tail };

        let sub_trace = flock_core::setup_trace_enabled();
        // Compile and lower needed Boolean gates once at nu = 0 (and warm SHA-256 base R1CS)
        // concurrently across the thread pool, dropping each transient `GateSpec` immediately
        // after lowering and deriving isomorphic dequant block positions (`dq1..3` from `dq0`,
        // `dq5` from `dq4` when chroma tables match) without rebuilding R1CS.
        let (
            (((((), mcu_cg), tok_cg), rst_cg), (stuff_cg, (stream_cg, (tail_cg, (splice_cg, redact_cg))))),
            resize_cgs,
        ) = rayon::join(
            || {
                rayon::join(
                    || {
                        rayon::join(
                            || {
                                rayon::join(
                                    || {
                                        rayon::join(
                                            || {
                                                if n_blocks > 0 {
                                                    let t = std::time::Instant::now();
                                                    let _ = flock_core::setup_prof::take();
                                                    warm_sha256_gate_for(warm_csc);
                                                    if sub_trace {
                                                        eprintln!(
                                                            "  [setup] gate-compile sha256 (r1cs{}): +{:.3} s ({})",
                                                            if warm_csc { "+csc" } else { "" },
                                                            t.elapsed().as_secs_f64(),
                                                            flock_core::setup_prof::take_formatted()
                                                        );
                                                    }
                                                }
                                            },
                                            || compile_jpeg_gate(GateKey::McuScan { components: layout.components.clone() }, 0, warm_walk),
                                        )
                                    },
                                    || compile_jpeg_gate(tok_key, 0, warm_walk),
                                )
                            },
                            || (expected_restarts > 0).then(|| compile_jpeg_gate(GateKey::Restart, 0, warm_walk)),
                        )
                    },
                    || {
                        rayon::join(
                            || compile_jpeg_gate(stuff_key, 0, warm_walk),
                            || {
                                rayon::join(
                                    || compile_jpeg_gate(GateKey::Stream, 0, warm_walk),
                                    || {
                                        rayon::join(
                                            || compile_jpeg_gate(tail_key, 0, warm_walk),
                                            || {
                                                rayon::join(
                                                    || compile_jpeg_gate(GateKey::Splice, 0, warm_walk),
                                                    || compile_jpeg_gate(GateKey::Redact, 0, warm_walk),
                                                )
                                            },
                                        )
                                    },
                                )
                            },
                        )
                    },
                )
            },
            || {
                layout.plan.resize.as_ref().map(|rp| {
                    if rp.is_requant() {
                        return requant_gates(rp, warm_walk);
                    }
                    if rp.filter.is_scaled() {
                        return resize_scaled_gates(rp, &rows, warm_walk);
                    }
                    if rp.filter.is_halfscale() {
                        return resize_halfscale_gates(rp, &rows, warm_walk);
                    }
                    if rp.is_box_444() {
                        return resize_444_gates(rp, &rows, warm_walk);
                    }
                    if !rp.v2 {
                        return resize_422_gates(rp, &rows, warm_walk);
                    }
                    let tables = rp.tables;
                    let src_tables = rp.src_tables;
                    let same_chroma = src_tables[1] == src_tables[2];
                    let with_dummy = rp.has_dummy_luma();
                    let with_bottom_edge = rp.has_bottom_edge();
                    let dq_key = |b: usize| GateKey::Dequant {
                        block: b,
                        edges: b >= 4,
                        table: src_tables[[0, 0, 0, 0, 1, 2][b]],
                    };
                    let (((dq0, (dq4, dq5_opt)), (pix, pix_edge)), (fdct_y, (fdct_cb, fdct_cr))) = rayon::join(
                        || {
                            rayon::join(
                                || {
                                    rayon::join(
                                        || compile_resize_gate(dq_key(0), 0, warm_walk),
                                        || {
                                            rayon::join(
                                                || compile_resize_gate(dq_key(4), 0, warm_walk),
                                                || (!same_chroma).then(|| compile_resize_gate(dq_key(5), 0, warm_walk)),
                                            )
                                        },
                                    )
                                },
                                || {
                                    rayon::join(
                                        || (rows[Kind::Pixel as usize] > 0).then(|| compile_resize_gate(GateKey::Pixel, 0, warm_walk)),
                                        || (pixel_edge_rows > 0).then(|| compile_resize_gate(GateKey::PixelEdge, 0, warm_walk)),
                                    )
                                },
                            )
                        },
                        || {
                            rayon::join(
                                || {
                                    (rows[Kind::FdctY as usize] > 0).then(|| {
                                        compile_resize_gate(GateKey::FdctY { with_dummy, table: tables[0] }, 0, warm_walk)
                                    })
                                },
                                || {
                                    rayon::join(
                                        || {
                                            (rows[Kind::FdctCb as usize] > 0).then(|| {
                                                compile_resize_gate(
                                                    GateKey::FdctC { with_bottom_edge, table: tables[1] },
                                                    0,
                                                    warm_walk,
                                                )
                                            })
                                        },
                                        || {
                                            (rows[Kind::FdctCr as usize] > 0).then(|| {
                                                compile_resize_gate(
                                                    GateKey::FdctC { with_bottom_edge, table: tables[2] },
                                                    0,
                                                    warm_walk,
                                                )
                                            })
                                        },
                                    )
                                },
                            )
                        },
                    );
                    let t_retarget = std::time::Instant::now();
                    let mut dq = Vec::with_capacity(6);
                    dq.push(dq0.clone());
                    let derived_luma: Vec<_> = [1usize, 2, 3]
                        .into_par_iter()
                        .map(|b| crate::gates::retarget_compiled_dq(&dq0, 0, b, &src_tables[0], false, 0, warm_walk))
                        .collect();
                    dq.extend(derived_luma);
                    dq.push(dq4.clone());
                    let dq5 = match dq5_opt {
                        Some(cg) => cg,
                        None => crate::gates::retarget_compiled_dq(&dq4, 4, 5, &src_tables[2], true, 0, warm_walk),
                    };
                    dq.push(dq5);
                    if sub_trace {
                        eprintln!(
                            "  [setup] gate-retarget dq1..3+dq5: +{:.3} s",
                            t_retarget.elapsed().as_secs_f64()
                        );
                    }
                    ResizeCompiledGates { dq, pix, pix_edge, fdct_y, fdct_cb, fdct_cr }
                })
            },
        );
        trim_heap();
        lap("gates compiled and lowered");
        let spec_k = |k: Kind| -> usize {
            match k {
                Kind::Sha => sha2::K_LOG,
                Kind::Pad => verbatim_hash::gate::PAD_WORD_K_LOG,
                Kind::Splice => splice_cg.gate.k_log(),
                Kind::Stuff => stuff_cg.gate.k_log(),
                Kind::Mcu => mcu_cg.gate.k_log(),
                Kind::Token => tok_cg.gate.k_log(),
                Kind::Restart => rst_cg.as_ref().map_or(7, |g| g.gate.k_log()),
                Kind::Tail => tail_cg.gate.k_log(),
                Kind::Stream => stream_cg.gate.k_log(),
                Kind::Redact | Kind::MaskDc => redact_cg.gate.k_log(),
                Kind::Pixel
                | Kind::PixelEdge
                | Kind::FdctY
                | Kind::FdctCb
                | Kind::FdctCr
                | Kind::DqY0
                | Kind::DqY1
                | Kind::DqY2
                | Kind::DqY3
                | Kind::DqCb
                | Kind::DqCr => match &resize_cgs {
                    None => 7,
                    Some(rcg) => match (k, k.dq_block()) {
                        (_, Some(b)) => rcg.dq.get(b).map_or(7, |g| g.gate.k_log()),
                        (Kind::Pixel, _) => rcg.pix.as_ref().map_or(7, |g| g.gate.k_log()),
                        (Kind::PixelEdge, _) => rcg.pix_edge.as_ref().map_or(7, |g| g.gate.k_log()),
                        (Kind::FdctY, _) => rcg.fdct_y.as_ref().map_or(7, |g| g.gate.k_log()),
                        (Kind::FdctCb, _) => rcg.fdct_cb.as_ref().map_or(7, |g| g.gate.k_log()),
                        (Kind::FdctCr, _) => rcg.fdct_cr.as_ref().map_or(7, |g| g.gate.k_log()),
                        _ => 7,
                    },
                },
            }
        };
        let mut types: Vec<(usize, usize)> =
            Kind::ALL.iter().filter(|k| k.regular()).map(|&k| (rows[k as usize], spec_k(k))).collect();
        for &(_mask, count) in &partial_masks {
            types.push((count, spec_k(Kind::MaskDc)));
        }
        let nu = match nu {
            // An explicit value was already validated and is never silently adjusted.
            Some(n) => n,
            None => {
                let slot_mode = if zk.is_some() { ProofMode::ZeroKnowledge } else { ProofMode::default() };
                let lo = (MIN_NU..=MAX_NU)
                    .find(|&n| total_slots_for(&counts, &partial_masks, slot_mode, n) <= MAX_SLOTS)
                    .unwrap_or(MAX_NU);
                let mut n = plan_nu(&types, lo);
                // Zero-knowledge mode: the mask table of a bit-bus circuit needs enough live rows
                // for the rank condition on its three claim points, so the planned capacity is
                // raised to hold them (this affects small images only).
                if zk.is_some() {
                    let need = MaskGate::rows_for_claims(3);
                    while (1usize << n) < need {
                        n += 1;
                    }
                }
                n
            }
        };
        let cap = 1usize << nu;

        let mut input_names: [Vec<String>; Kind::N] = std::array::from_fn(|_| Vec::new());
        let mut set_inputs = |k: Kind, cg: &CompiledGate| {
            input_names[k as usize] = cg.inputs.clone();
        };
        set_inputs(Kind::Splice, &splice_cg);
        set_inputs(Kind::Stuff, &stuff_cg);
        set_inputs(Kind::Mcu, &mcu_cg);
        set_inputs(Kind::Token, &tok_cg);
        if let Some(g) = &rst_cg {
            set_inputs(Kind::Restart, g);
        }
        set_inputs(Kind::Tail, &tail_cg);
        set_inputs(Kind::Stream, &stream_cg);
        set_inputs(Kind::Redact, &redact_cg);
        set_inputs(Kind::MaskDc, &redact_cg);
        if let Some(rcg) = &resize_cgs {
            for (b, g) in rcg.dq.iter().enumerate() {
                set_inputs(Kind::dq(b), g);
            }
            if let Some(g) = &rcg.pix {
                set_inputs(Kind::Pixel, g);
            }
            if let Some(g) = &rcg.pix_edge {
                set_inputs(Kind::PixelEdge, g);
            }
            if let Some(g) = &rcg.fdct_y {
                set_inputs(Kind::FdctY, g);
            }
            if let Some(g) = &rcg.fdct_cb {
                set_inputs(Kind::FdctCb, g);
            }
            if let Some(g) = &rcg.fdct_cr {
                set_inputs(Kind::FdctCr, g);
            }
        }

        let bool_gate = |k: Kind| -> Result<Option<BooleanGate>, String> {
            match k {
                Kind::Sha | Kind::MaskDc => Ok(None),
                Kind::Pad => pad_word_gate_for(layout.padding.rem, nu, warm_walk)
                    .map(Some)
                    .map_err(|e| format!("pad gate: {e:?}")),
                Kind::Splice => Ok(Some(splice_cg.gate.with_nu(nu))),
                Kind::Stuff => Ok(Some(stuff_cg.gate.with_nu(nu))),
                Kind::Mcu => Ok(Some(mcu_cg.gate.with_nu(nu))),
                Kind::Token => Ok(Some(tok_cg.gate.with_nu(nu))),
                Kind::Restart => Ok(Some(
                    rst_cg.as_ref().ok_or("missing restart gate")?.gate.with_nu(nu),
                )),
                Kind::Tail => Ok(Some(tail_cg.gate.with_nu(nu))),
                Kind::Stream => Ok(Some(stream_cg.gate.with_nu(nu))),
                Kind::Redact => Ok(Some(redact_cg.gate.with_nu(nu))),
                _ => {
                    let rcg = resize_cgs.as_ref().ok_or("missing downscale gates")?;
                    Ok(Some(match (k, k.dq_block()) {
                        (_, Some(b)) => rcg.dq.get(b).ok_or("missing dequantization gate")?.gate.with_nu(nu),
                        (Kind::Pixel, _) => rcg.pix.as_ref().ok_or("missing pixel gate")?.gate.with_nu(nu),
                        (Kind::PixelEdge, _) => {
                            rcg.pix_edge.as_ref().ok_or("missing pixel-edge gate")?.gate.with_nu(nu)
                        }
                        (Kind::FdctY, _) => {
                            rcg.fdct_y.as_ref().ok_or("missing fdct-y gate")?.gate.with_nu(nu)
                        }
                        (Kind::FdctCb, _) => {
                            rcg.fdct_cb.as_ref().ok_or("missing fdct-cb gate")?.gate.with_nu(nu)
                        }
                        (Kind::FdctCr, _) => {
                            rcg.fdct_cr.as_ref().ok_or("missing fdct-cr gate")?.gate.with_nu(nu)
                        }
                        _ => return Err(format!("unexpected gate kind {k:?}")),
                    }))
                }
            }
        };

        // Rebind already-lowered gates to the planned `nu` in `O(1)`.
        let (built, mask_dc_gates) = rayon::join(
            || -> Result<Vec<Option<BooleanGate>>, String> {
                Kind::ALL
                    .par_iter()
                    .map(|&k| {
                        if k.regular() && rows[k as usize] > 0 {
                            bool_gate(k)
                        } else {
                            Ok(None)
                        }
                    })
                    .collect()
            },
            || -> Vec<(u8, usize, BooleanGate)> {
                partial_masks
                    .par_iter()
                    .map(|&(mask, count)| {
                        let g = compile_jpeg_gate(GateKey::MaskDc { block_mask: mask }, nu, warm_walk).gate;
                        (mask, count, g)
                    })
                    .collect()
            },
        );
        let built = built?;
        let mcu_ports = {
            let cg = mcu_cg;
            cg.ports
        };
        let (tok_send_ports, tok_recv_ports) = {
            let cg = tok_cg;
            (cg.ports, cg.recv_ports)
        };
        let (rst_send_ports, rst_recv_ports, rst_tag_recv_ports) = match rst_cg {
            Some(cg) => (cg.ports, cg.recv_ports, cg.row_tag_recv_ports),
            None => (Vec::new(), Vec::new(), Vec::new()),
        };
        let (tail_ports, tail_recv_ports) = {
            let cg = tail_cg;
            (cg.ports, cg.recv_ports)
        };
        let stuff_ports = {
            let cg = stuff_cg;
            cg.ports
        };
        let stream_cols = {
            let cg = stream_cg;
            cg.stream_cols.expect("stream columns")
        };
        drop((splice_cg, redact_cg, resize_cgs));
        lap("gates rebound");
        let mut sb = ShapeBuilder::new(nu);
        if verifier_only {
            sb.verifier_only();
        }
        if let Some(free) = zk {
            sb.free_region(free);
            if free.is_empty() {
                // `build_zk` immediately updates the free region and warms digests there.
                sb.defer_digest();
            }
        }
        sb.prune_unwired();
        sb.open_public_columns();
        sb.pack_live_slots();

        // Pre-size builder and tape capacities from exact row counts to avoid
        // repeated vector reallocations across millions of wires.
        let mcu_count = layout.mcu_count();
        let token_rows = layout.token_rows();
        let tok_batch_words = layout.tok_batch_words;
        let stream_words = layout.stream_words();
        let mcu_io = nb * COEF_WORDS;
        let est_wires = 4 * n_blocks
            + 3 * n_blocks
            + 2 * layout.stuff_rows()
            + mcu_count * (3 + mcu_io)
            + (2 + tok_batch_words) * token_rows
            + 4 * expected_restarts
            + 3 * stream_words
            + layout.plan.published.len()
            + if layout.plan.resize.is_some() { 72 * mcu_count } else { 0 };
        let est_publics = 64
            + 4 * layout.chains.len()
            + layout.plan.published.len() * COEF_WORDS
            + layout.plan.published_mcus
            + layout.plan.resize.as_ref().map_or(0, |r| r.out_blocks() * COEF_WORDS);
        let est_steps: usize = rows.iter().sum::<usize>() + 512;
        let est_step_ins = if layout.plan.resize.is_some() {
            144 * mcu_count + (1 + tok_batch_words) * token_rows + 4 * expected_restarts + 6 * n_blocks + 6 * layout.stuff_rows() + 4 * stream_words
        } else {
            (2 + mcu_io) * mcu_count + (1 + tok_batch_words) * token_rows + 4 * expected_restarts + 6 * n_blocks + 6 * layout.stuff_rows() + 4 * stream_words
        };
        sb.reserve_capacities(est_wires, est_publics, est_steps, est_step_ins, est_steps * 2);

        let mut slots = Vec::new();
        let mut ids: Vec<Vec<SlotId>> = vec![Vec::new(); Kind::N];
        for &kind in Kind::ALL.iter().filter(|k| k.regular()) {
            let n = rows[kind as usize];
            if n == 0 {
                continue;
            }
            let gate = built[kind as usize].clone();
            for _ in 0..n.div_ceil(cap) {
                let id = match &gate {
                    None => sb.slot(Sha256Gate::new()),
                    Some(g) => sb.slot(g.clone()),
                };
                slots.push(SlotEntry { id, kind, gate: gate.clone() });
                ids[kind as usize].push(id);
            }
        }
        let mut mask_dc_ids: HashMap<u8, Vec<SlotId>> = HashMap::new();
        for (mask, count, gate) in &mask_dc_gates {
            let entry = mask_dc_ids.entry(*mask).or_default();
            for _ in 0..count.div_ceil(cap) {
                let id = sb.slot(gate.clone());
                slots.push(SlotEntry { id, kind: Kind::MaskDc, gate: Some(gate.clone()) });
                entry.push(id);
            }
        }
        let slot_of = |kind: Kind, row: usize| ids[kind as usize][row / cap];

        let mut b = Build {
            sb,
            tape: if verifier_only { Vec::new() } else { Vec::with_capacity(est_wires) },
            publics: Vec::with_capacity(est_publics),
            fixed: HashMap::with_capacity(256),
            record_tape: !verifier_only,
            fast_gate: flock_core::flat_wires_enabled(),
        };
        if let Some(angle) = layout.plan.edit.rotate {
            b.fixed((0x726f74617465u128 << 16) | u128::from(angle));
        }
        let zero = b.fixed(0);
        let iv = pack_state(&sha2::SHA256_IV).map(u128_of);
        let iv = [b.fixed(iv[0]), b.fixed(iv[1])];
        let active = b.fixed(1);
        let total_val = if has_dri {
            (layout.n_destuffed as u128)
                | ((layout.allow_trailing_rst() as u128) << TAIL_DRI_TOT_ALLOW_TR)
                | ((expected_restarts as u128) << TAIL_DRI_TOT_EXPECTED)
        } else {
            layout.n_destuffed as u128
        };
        let total = b.fixed(total_val);

        // Message words; splices and boundary padding words run before the islands.
        let mut splice_row = 0;
        let mut msg_word = |b: &mut Build, w: usize| -> Wire {
            match layout.words[w] {
                WordSrc::Private => b.input(Src::Msg { w: w as u32, keep: !0 }),
                WordSrc::Public(v) => b.public(Src::Value(f128(v)), Pub::Value(f128(v))),
                WordSrc::Mixed { public, mask } => {
                    let raw = b.input(Src::Msg { w: w as u32, keep: !mask });
                    let p = b.public(Src::Value(f128(public)), Pub::Value(f128(public)));
                    let mk = b.fixed(mask);
                    let out = b.gate1(slot_of(Kind::Splice, splice_row), &[raw, p, mk]);
                    splice_row += 1;
                    out
                }
            }
        };
        let mut m_wires = Vec::with_capacity(4 * n_blocks);
        if layout.chains.is_empty() {
            let full = layout.padding.full_msg_words;
            for w in 0..4 * n_blocks {
                if w < full {
                    m_wires.push(msg_word(&mut b, w));
                    continue;
                }
                match layout.padding.tail_words[w - full] {
                    MessageWordKind::Private => unreachable!("tail words hold padding"),
                    MessageWordKind::Partial { pad_const, .. } => {
                        let raw = msg_word(&mut b, w);
                        let pad = b.fixed(u128_of(pad_const));
                        m_wires.push(b.gate1(slot_of(Kind::Pad, 0), &[raw, pad]));
                    }
                    MessageWordKind::Fixed(v) => m_wires.push(b.fixed(u128_of(v))),
                }
            }
        } else {
            for chain in &layout.chains {
                for j in 0..chain.padding.full_msg_words {
                    m_wires.push(msg_word(&mut b, chain.word_offset + j));
                }
                for tw in &chain.padding.tail_words {
                    match *tw {
                        MessageWordKind::Private => unreachable!("tail words hold padding"),
                        MessageWordKind::Partial { .. } => {
                            m_wires.push(msg_word(&mut b, chain.word_offset + chain.padding.full_msg_words));
                        }
                        MessageWordKind::Fixed(v) => m_wires.push(b.fixed(u128_of(v))),
                    }
                }
            }
        }
        // `layout.words` is setup-only and never read after `m_wires` is constructed.
        layout.words = Vec::new();

        // SHA-256 chain (single chain, or independent per-box chains reset to `SHA256_IV` at
        // every box boundary).
        let sha_step = ISLAND_ROWS[Kind::Sha as usize];
        if layout.chains.is_empty() {
            let mut cv = iv;
            for lo in (0..n_blocks).step_by(sha_step) {
                let isl = b.sb.begin_island();
                for i in lo..(lo + sha_step).min(n_blocks) {
                    let h = if i == 0 {
                        cv
                    } else {
                        let h0 = b.chained(Src::ShaIn { block: i as u32, half: 0 }, cv[0]);
                        let h1 = b.chained(Src::ShaIn { block: i as u32, half: 1 }, cv[1]);
                        [h0, h1]
                    };
                    let m = &m_wires[4 * i..4 * i + 4];
                    cv = b.gate_array::<2>(slot_of(Kind::Sha, i), &[h[0], h[1], m[0], m[1], m[2], m[3]]);
                }
                b.sb.end_island(isl);
            }
            b.publish(cv[0], Pub::Digest(0));
            b.publish(cv[1], Pub::Digest(1));
        } else {
            let mut cv = iv;
            let mut chain_idx = 0usize;
            let mut box_outs: Vec<(u16, [Wire; 2])> = Vec::with_capacity(layout.chains.len());
            for lo in (0..n_blocks).step_by(sha_step) {
                let isl = b.sb.begin_island();
                for i in lo..(lo + sha_step).min(n_blocks) {
                    while chain_idx + 1 < layout.chains.len()
                        && i >= layout.chains[chain_idx].block_offset + layout.chains[chain_idx].padding.n_blocks
                    {
                        chain_idx += 1;
                    }
                    let chain = &layout.chains[chain_idx];
                    let h = if i == chain.block_offset {
                        iv
                    } else {
                        let h0 = b.chained(Src::ShaIn { block: i as u32, half: 0 }, cv[0]);
                        let h1 = b.chained(Src::ShaIn { block: i as u32, half: 1 }, cv[1]);
                        [h0, h1]
                    };
                    let m = &m_wires[4 * i..4 * i + 4];
                    cv = b.gate_array::<2>(slot_of(Kind::Sha, i), &[h[0], h[1], m[0], m[1], m[2], m[3]]);
                    if i + 1 == chain.block_offset + chain.padding.n_blocks {
                        box_outs.push((chain_idx as u16, cv));
                    }
                }
                b.sb.end_island(isl);
            }
            for (bi, out_cv) in box_outs {
                b.publish(out_cv[0], Pub::BoxDigest { box_idx: bi, half: 0 });
                b.publish(out_cv[1], Pub::BoxDigest { box_idx: bi, half: 1 });
            }
        }

        // Stuffing chain over the blocks that hold the ECS and the two bytes after it.
        let stuff_rows = layout.stuff_rows();
        let flags: Vec<u128> = (0..stuff_rows).map(|j| layout.stuff_flags(j)).collect();
        let flag_wires: Vec<Wire> = flags.iter().map(|&f| b.fixed(f)).collect();
        let mut st = zero;
        let stuff_step = ISLAND_ROWS[Kind::Stuff as usize];
        for lo in (0..stuff_rows).step_by(stuff_step) {
            let isl = b.sb.begin_island();
            for j in lo..(lo + stuff_step).min(stuff_rows) {
                let s_in = if j == 0 { zero } else { b.chained(Src::StuffIn(j as u32), st) };
                let blk = layout.stuff_first + j;
                let m = &m_wires[4 * blk..4 * blk + 4];
                st = b.gate1(slot_of(Kind::Stuff, j), &[m[0], m[1], m[2], m[3], s_in, flag_wires[j]]);
            }
            b.sb.end_island(isl);
        }
        if !has_dri {
            b.publish(st, Pub::Value(f128(layout.n_destuffed as u128)));
        }

        // MCUs, chained through their state (reset to `zero` at every restart-interval boundary);
        // published blocks have public AC words and published (possibly masked) absolute DC values.
        let ri = layout.restart_interval as usize;
        let mut state = zero;
        let mut coef0: Vec<(u32, Wire)> = Vec::new();
        let mut mask_dc_row: HashMap<u8, usize> = HashMap::new();
        if let Some(rp) = layout.plan.resize.as_ref() {
            if rp.is_requant() {
                Self::build_requant(&mut b, &layout, rp, nb, active, zero, &slot_of);
            } else if rp.filter.is_scaled() {
                let _ = Self::build_resize_scaled(&mut b, &layout, rp, active, zero, &slot_of)?;
            } else if rp.filter.is_halfscale() {
                let _ = Self::build_resize_halfscale(&mut b, &layout, rp, nb, active, zero, &slot_of)?;
            } else if rp.is_box_444() {
                Self::build_resize_444(&mut b, &layout, rp, nb, active, zero, &slot_of)?;
            } else if !rp.v2 {
                Self::build_resize_422(&mut b, &layout, rp, nb, active, zero, &slot_of)?;
            } else {
                let _ = Self::build_resize(&mut b, &layout, rp, nb, active, zero, &slot_of)?;
            }
        } else {
            let mut ins = Vec::with_capacity(2 + nb * COEF_WORDS);
            let mcu_step = ISLAND_ROWS[Kind::Mcu as usize];
            let n_mcus = layout.mcu_count();
            for lo in (0..n_mcus).step_by(mcu_step) {
                let isl = b.sb.begin_island();
                let mut island_mask_dc: Vec<(u8, u32, Wire)> = Vec::new();
                for m in lo..(lo + mcu_step).min(n_mcus) {
                    let mpub = layout.plan.by_mcu[m];
                    let reset_pred = m == 0 || (ri > 0 && m.is_multiple_of(ri));
                    let s_in = if reset_pred { zero } else { b.chained(Src::StateIn(m as u32), state) };
                    ins.clear();
                    ins.push(active);
                    ins.push(s_in);
                    for blk in 0..nb {
                        let pub_idx = layout.plan.block_pub_idx[m * nb + blk].map(|i| i as u32);
                        for w in 0..COEF_WORDS {
                            let src = Src::Coef { m: m as u32, w: (blk * COEF_WORDS + w) as u16 };
                            let wire = match pub_idx {
                                Some(idx) if w > 0 => b.public(src, Pub::BlockCoef { idx, w: w as u16 }),
                                _ => b.input(src),
                            };
                            if let (Some(idx), 0) = (pub_idx, w) {
                                coef0.push((idx, wire));
                            }
                            ins.push(wire);
                        }
                    }
                    let [next_state, dc_out] = b.gate_array::<2>(slot_of(Kind::Mcu, m), &ins);
                    state = next_state;
                    if let Some(ord) = mpub.dc_ord {
                        if mpub.dc_mask == all_mask {
                            b.publish(dc_out, Pub::McuDc(ord as u32));
                        } else {
                            island_mask_dc.push((mpub.dc_mask, ord as u32, dc_out));
                        }
                    }
                }
                for (mask, ord, wire) in island_mask_dc {
                    let r = mask_dc_row.entry(mask).or_insert(0);
                    let slot = mask_dc_ids[&mask][*r / cap];
                    *r += 1;
                    let out = b.gate1(slot, &[wire]);
                    b.publish(out, Pub::McuDc(ord));
                }
                b.sb.end_island(isl);
            }
        }

        // Compacted packed token batches (`0..token_rows`), chained from fixed zero state.
        let mut tok_state = zero;
        let mut tok_ins = Vec::with_capacity(1 + tok_batch_words);
        let tok_step = ISLAND_ROWS[Kind::Token as usize];
        for lo in (0..token_rows).step_by(tok_step) {
            let isl = b.sb.begin_island();
            for t in lo..(lo + tok_step).min(token_rows) {
                let ts_in = if t == 0 { zero } else { b.chained(Src::TokStateIn(t as u32), tok_state) };
                tok_ins.clear();
                tok_ins.push(ts_in);
                for w in 0..tok_batch_words {
                    tok_ins.push(b.input(Src::TokIn { batch: t as u32, word: w as u8 }));
                }
                tok_state = b.gate1(slot_of(Kind::Token, t), &tok_ins);
            }
            b.sb.end_island(isl);
        }

        // Interior restart-interval boundary rows (`0..expected_restarts`), chained through `key_rst`.
        if expected_restarts > 0 {
            let rst_ctl = b.fixed(1u128 | (((ri as u128) << SLOT_ORD_BITS) << RST_CTL_STEP));
            let mut rst_key = b.fixed((((ri - 1) as u128) << SLOT_ORD_BITS) | 511);
            let rst_step = ISLAND_ROWS[Kind::Restart as usize];
            for lo in (0..expected_restarts).step_by(rst_step) {
                let isl = b.sb.begin_island();
                for k in lo..(lo + rst_step).min(expected_restarts) {
                    let rk_in =
                        if k == 0 { rst_key } else { b.chained(Src::RstKeyIn(k as u32), rst_key) };
                    let r_fin = b.input(Src::RstFin(k as u32));
                    let r_win = b.input(Src::RstWin(k as u32));
                    rst_key = b.gate1(slot_of(Kind::Restart, k), &[rst_ctl, rk_in, r_fin, r_win]);
                }
                b.sb.end_island(isl);
            }
        }

        // Stream words.
        let mut prev = zero;
        let stream_step = ISLAND_ROWS[Kind::Stream as usize];
        let n_stream = layout.stream_words();
        for lo in (0..n_stream).step_by(stream_step) {
            let isl = b.sb.begin_island();
            for i in lo..(lo + stream_step).min(n_stream) {
                let cur = b.input(Src::Cur(i as u32));
                let start = b.input(Src::Start(i as u32));
                let valid = b.input(Src::Valid(i as u32));
                b.gate0(slot_of(Kind::Stream, i), &[cur, prev, start, valid]);
                prev = cur;
            }
            b.sb.end_island(isl);
        }

        // Redacted first coefficient words of published blocks (DC difference cleared).
        for (c, chunk) in coef0.chunks(ISLAND_ROWS[Kind::Redact as usize]).enumerate() {
            let isl = b.sb.begin_island();
            for (r, &(idx, wire)) in chunk.iter().enumerate() {
                let row = c * ISLAND_ROWS[Kind::Redact as usize] + r;
                let out = b.gate1(slot_of(Kind::Redact, row), &[wire]);
                b.publish(out, Pub::BlockAc0(idx));
            }
            b.sb.end_island(isl);
        }

        // The tail, after the islands: it reads the last token row's outgoing offset state
        // (and, when `has_dri`, the final `StuffDri` state `st`).
        let win = b.input(Src::TailWin);
        if has_dri {
            b.gate0(slot_of(Kind::Tail, 0), &[tok_state, win, total, st]);
        } else {
            b.gate0(slot_of(Kind::Tail, 0), &[tok_state, win, total]);
        }

        lap("gates instantiated");
        // Bit-bus ports. A slot's row `j` is row `(s << nu) + j` of its kind.
        assert!(
            mcu_count <= (1usize << MCU_ORD_BITS),
            "MCU count {mcu_count} exceeds 20-bit scan-key capacity"
        );
        let mut sb = b.sb;
        for (s, &id) in ids[Kind::Mcu as usize].iter().enumerate() {
            let tag = RowTag { offset: (s << nu) as u64, div: 1, modulo: 0 };
            for p in &mcu_ports {
                sb.bit_port(id, BusDirection::Send, Some(p.selector), vec![p.term.clone().with_row(tag)]);
            }
        }
        for &id in &ids[Kind::Token as usize] {
            for p in &tok_send_ports {
                sb.bit_port(id, BusDirection::Send, Some(p.selector), vec![p.term.clone()]);
            }
            for p in &tok_recv_ports {
                sb.bit_port(id, BusDirection::Recv, Some(p.selector), vec![p.term.clone()]);
            }
        }
        for (s, &id) in ids[Kind::Restart as usize].iter().enumerate() {
            let tag = RowTag { offset: (s << nu) as u64, div: 1, modulo: 0 };
            for p in &rst_send_ports {
                sb.bit_port(id, BusDirection::Send, Some(p.selector), vec![p.term.clone()]);
            }
            for p in &rst_recv_ports {
                sb.bit_port(id, BusDirection::Recv, Some(p.selector), vec![p.term.clone()]);
            }
            for p in &rst_tag_recv_ports {
                sb.bit_port(
                    id,
                    BusDirection::Recv,
                    Some(p.selector),
                    vec![p.term.clone().with_row(tag)],
                );
            }
        }
        for &id in &ids[Kind::Tail as usize] {
            for p in &tail_ports {
                sb.bit_port(id, BusDirection::Send, Some(p.selector), vec![p.term.clone()]);
            }
            for p in &tail_recv_ports {
                sb.bit_port(id, BusDirection::Recv, Some(p.selector), vec![p.term.clone()]);
            }
        }
        let sg = built[Kind::Stream as usize].as_ref().ok_or("missing stream gate")?;
        for (s, &id) in ids[Kind::Stream as usize].iter().enumerate() {
            for q in 0..128 {
                let p = stream_token_port(sg, &stream_cols, q, s << nu);
                sb.bit_port(id, BusDirection::Recv, Some(p.selector), vec![p.term]);
            }
            for byte in 0..16 {
                let p = stream_byte_port(sg, &stream_cols, byte, s << nu);
                sb.bit_port(id, BusDirection::Recv, Some(p.selector), vec![p.term]);
            }
        }
        for &id in &ids[Kind::Stuff as usize] {
            for p in &stuff_ports {
                sb.bit_port(id, BusDirection::Send, Some(p.selector), vec![p.term.clone()]);
            }
        }
        drop((
            built,
            mask_dc_gates,
            mcu_ports,
            tok_send_ports,
            tok_recv_ports,
            rst_send_ports,
            rst_recv_ports,
            rst_tag_recv_ports,
            tail_ports,
            tail_recv_ports,
            stuff_ports,
            stream_cols,
            m_wires,
        ));

        // Zero-knowledge mode: the mask table after the application's slots and ports, with
        // the blinding ports of the bit bus (whose tuples have one coordinate).
        let mask = zk.map(|_| {
            let mut m = MaskTable::add(&mut sb, nu, MaskGate::DEFAULT_ROWS);
            m.add_bit_bus_blinding(&mut sb, 1);
            m
        });

        lap("bus ports declared");
        let mut shape = sb.finish().map_err(|e| format!("circuit build failed: {e:?}"))?;
        lap("shape finished");
        // Pre-populate the registry digest during setup so verification timing measures only
        // proof verification rather than lazy matrix hashing (`build_zk` computes the final
        // digests right after `set_free_region`).
        if zk.is_none() {
            let _ = shape.registry.digest();
            if verifier_only {
                shape.drop_online_metadata();
                shape.circuit.drop_wires();
            }
        }
        let plan = (!verifier_only).then(|| shape.take_fill_plan());
        trim_heap();
        lap("fill plan compiled");
        Ok(Self {
            layout,
            counts,
            nu,
            shape,
            plan,
            slots,
            input_names,
            tape: b.tape,
            publics: b.publics,
            profile: if zk.is_some() { LigeritoProfile::SecureZk } else { LigeritoProfile::default() },
            mask,
            verifier_only,
        })
    }

    /// The MCU rows and the downscale's pixel stage, in islands of up to two window MCU rows
    /// (one output MCU row): per window MCU its entropy row, six dequantization+IDCT rows
    /// reading the MCU row's coefficient words and `dc_out`, and its pixel row (`Y(4), Cb(1),
    /// Cr(1)` plus right-edge `Cb_r(1), Cr_r(1)` for partial or odd-width rightmost MCUs); per
    /// MCU adjacent to the window its entropy row and its two chroma dequantization+IDCT rows
    /// (whose edge words the window's upsampling reads); per other MCU its entropy row only;
    /// then per output MCU four luma FDCT+quantize rows and two chroma FDCT+quantize rows whose
    /// output coefficient words are public. The chroma neighbours of a pixel row are fresh
    /// inputs connected, after every row exists, to the neighbours' edge words. Returns the
    /// last MCU's state.
    fn build_resize(
        b: &mut Build,
        layout: &Layout,
        rp: &crate::edit::ResizePlan,
        nb: usize,
        active: Wire,
        zero: Wire,
        slot_of: &dyn Fn(Kind, usize) -> SlotId,
    ) -> Result<Wire, String> {
        use circuits_pixel::resize::{
            EDGE_WORDS, FDCT_C_EDGE_IN_WORDS, FDCT_Y_DUMMY_IN_WORDS, PIX_WORDS, PIXEL_EDGE_OUT_WORDS,
            PIXEL_OUT_WORDS, halo_sources, pixel_edge_mode,
        };
        if nb != 6 {
            return Err("the downscale requires a 4:2:0 source".into());
        }
        let (cols, rows) = (layout.mcu_cols, layout.mcu_rows);
        let win = rp.win;
        let (wc, wr) = (win.w, win.h);
        let ri = layout.restart_interval as usize;
        let replicate = rp.src_w <= 4;
        let same_chroma = rp.same_chroma_table();
        let has_dummy = rp.has_dummy_luma();
        let has_bottom_edge = rp.has_bottom_edge();
        let mut state = zero;
        let mut edge_out: Vec<[Option<Wire>; 2 * EDGE_WORDS]> = vec![[None; 2 * EDGE_WORDS]; cols * rows];
        let mut pending: Vec<(Wire, usize, usize)> = Vec::with_capacity(16 * wc * wr);
        let mut pix_row = 0usize;
        let mut pix_edge_row = 0usize;
        let mut fdct_y_row = 0usize;
        let mut fdct_cb_row = 0usize;
        let mut fdct_cr_row = 0usize;
        let mut dq_row = [0usize; 6];
        let mut tile_ring: Vec<[Wire; PIXEL_EDGE_OUT_WORDS]> = vec![[zero; PIXEL_EDGE_OUT_WORDS]; 2 * wc];
        let mut mcu_ins: Vec<Wire> = Vec::with_capacity(2 + 6 * COEF_WORDS);
        let mut dq_ins: [Wire; COEF_WORDS + 1] = [zero; COEF_WORDS + 1];
        let mut pix_ins: Vec<Wire> = Vec::with_capacity(41);
        let mut fdct_y_ins: Vec<Wire> = Vec::with_capacity(FDCT_Y_DUMMY_IN_WORDS);
        let mut fdct_c_ins: Vec<Wire> = Vec::with_capacity(FDCT_C_EDGE_IN_WORDS);
        // The MCU rows of the window's neighbourhood; the rows outside it hold entropy rows only.
        let ry0 = win.y0.saturating_sub(1);
        let ry1 = (win.y0 + wr + 1).min(rows);
        let mut mcu_row = |b: &mut Build, m: usize, state: &mut Wire, mcu_ins: &mut Vec<Wire>| -> ([[Wire; COEF_WORDS]; 6], Wire) {
            let reset_pred = m == 0 || (ri > 0 && m.is_multiple_of(ri));
            let s_in = if reset_pred { zero } else { b.chained(Src::StateIn(m as u32), *state) };
            mcu_ins.clear();
            mcu_ins.push(active);
            mcu_ins.push(s_in);
            let mut coef: [[Wire; COEF_WORDS]; 6] = [[zero; COEF_WORDS]; 6];
            for (blk, coef_blk) in coef.iter_mut().enumerate() {
                for (w, cw) in coef_blk.iter_mut().enumerate() {
                    let wire = b.input(Src::Coef { m: m as u32, w: (blk * COEF_WORDS + w) as u16 });
                    *cw = wire;
                    mcu_ins.push(wire);
                }
            }
            let [next_state, dc_out] = b.gate_array::<2>(slot_of(Kind::Mcu, m), mcu_ins);
            *state = next_state;
            (coef, dc_out)
        };
        let plain = |b: &mut Build, range: std::ops::Range<usize>, state: &mut Wire, mcu_ins: &mut Vec<Wire>, mcu_row: &mut dyn FnMut(&mut Build, usize, &mut Wire, &mut Vec<Wire>) -> ([[Wire; COEF_WORDS]; 6], Wire)| {
            let step = ISLAND_ROWS[Kind::Mcu as usize];
            for lo in (range.start..range.end).step_by(step) {
                let isl = b.sb.begin_island();
                for m in lo..(lo + step).min(range.end) {
                    let _ = mcu_row(b, m, state, mcu_ins);
                }
                b.sb.end_island(isl);
            }
        };
        plain(b, 0..ry0 * cols, &mut state, &mut mcu_ins, &mut mcu_row);
        for pair in 0..rp.out_mcu_rows {
            let isl = b.sb.begin_island();
            let y_base = win.y0 + 2 * pair;
            let y_end = (y_base + 2).min(win.y0 + wr);
            let row_lo = if pair == 0 { ry0 } else { y_base };
            let row_hi = if pair + 1 == rp.out_mcu_rows { ry1 } else { y_end };
            for m in (row_lo * cols)..(row_hi * cols) {
                let (coef, dc) = mcu_row(b, m, &mut state, &mut mcu_ins);
                let in_win = rp.in_window(m);
                if !in_win && !rp.in_ring(m) {
                    continue;
                }
                let mut luma_px = [[zero; PIX_WORDS]; 4];
                if in_win {
                    for blk in 0..4 {
                        dq_ins[..COEF_WORDS].copy_from_slice(&coef[blk]);
                        dq_ins[COEF_WORDS] = dc;
                        b.gate_into(slot_of(Kind::dq(blk), dq_row[blk]), &dq_ins, &mut luma_px[blk]);
                        dq_row[blk] += 1;
                    }
                }
                let mut chroma_px = [[zero; PIX_WORDS]; 2];
                let mut chroma_dq_out = [zero; PIX_WORDS + EDGE_WORDS];
                for c in 0..2 {
                    let blk = 4 + c;
                    dq_ins[..COEF_WORDS].copy_from_slice(&coef[blk]);
                    dq_ins[COEF_WORDS] = dc;
                    b.gate_into(slot_of(Kind::dq(blk), dq_row[blk]), &dq_ins, &mut chroma_dq_out);
                    dq_row[blk] += 1;
                    chroma_px[c].copy_from_slice(&chroma_dq_out[..PIX_WORDS]);
                    for e in 0..EDGE_WORDS {
                        edge_out[m][EDGE_WORDS * c + e] = Some(chroma_dq_out[PIX_WORDS + e]);
                    }
                }
                if !in_win {
                    continue;
                }
                let (mx, my) = (m % cols, m / cols);
                let tx = mx - win.x0;
                let (w_src, h_src) = rp.src_mcu_pixels(mx, my);
                let src = halo_sources(mx, my, cols, rows);
                pix_ins.clear();
                let tile_slot = &mut tile_ring[(my - y_base) * wc + tx];
                let need_right = wc % 2 == 1 && tx == wc - 1;
                if !replicate && w_src == 16 && h_src == 16 && !need_right {
                    for blk in 0..4 {
                        pix_ins.extend_from_slice(&luma_px[blk]);
                    }
                    for c in 0..2 {
                        pix_ins.extend_from_slice(&chroma_px[c]);
                        for h in &src {
                            let k = EDGE_WORDS * c + h.edge;
                            let w = b.input(Src::Edge { m: h.mcu as u32, k: k as u8 });
                            pending.push((w, h.mcu, k));
                            pix_ins.push(w);
                        }
                    }
                    b.gate_into(slot_of(Kind::Pixel, pix_row), &pix_ins, &mut tile_slot[..PIXEL_OUT_WORDS]);
                    pix_row += 1;
                } else {
                    let (cw_mcu, ch_mcu) = (w_src / 2, h_src / 2);
                    for blk in 0..4 {
                        let (bv, bh) = (blk / 2, blk % 2);
                        for w in 0..PIX_WORDS {
                            if 8 * bh < w_src && 8 * bv + 2 * w < h_src {
                                pix_ins.push(luma_px[blk][w]);
                            } else {
                                pix_ins.push(b.input(Src::Value(F128::ZERO)));
                            }
                        }
                    }
                    for c in 0..2 {
                        for w in 0..PIX_WORDS {
                            if 2 * w < ch_mcu {
                                pix_ins.push(chroma_px[c][w]);
                            } else {
                                pix_ins.push(b.input(Src::Value(F128::ZERO)));
                            }
                        }
                        for (h_idx, h) in src.iter().enumerate() {
                            let live = match h_idx {
                                0 | 2 | 4 => true,
                                1 | 6 => ch_mcu == 8,
                                3 | 5 => cw_mcu == 8,
                                7 => cw_mcu == 8 && ch_mcu == 8,
                                _ => unreachable!(),
                            };
                            if live {
                                let k = EDGE_WORDS * c + h.edge;
                                let w = b.input(Src::Edge { m: h.mcu as u32, k: k as u8 });
                                pending.push((w, h.mcu, k));
                                pix_ins.push(w);
                            } else {
                                pix_ins.push(b.input(Src::Value(F128::ZERO)));
                            }
                        }
                    }
                    pix_ins.push(b.fixed(pixel_edge_mode(cw_mcu, ch_mcu, replicate)));
                    b.gate_into(slot_of(Kind::PixelEdge, pix_edge_row), &pix_ins, tile_slot);
                    pix_edge_row += 1;
                }
            }
            let has_bottom = y_end - y_base == 2;
            for ox in 0..rp.out_mcu_cols {
                let om = pair * rp.out_mcu_cols + ox;
                let has_right = 2 * ox + 1 < wc;
                let sx0 = 2 * ox;
                let sx1 = (2 * ox + 1).min(wc - 1);
                let mut out_coef = [[zero; COEF_WORDS]; 6];
                for (blk, blk_wires) in out_coef.iter_mut().enumerate() {
                    let idx = (6 * om + blk) as u32;
                    for (w, slot) in blk_wires.iter_mut().enumerate() {
                        *slot = b.public(Src::OutCoef { idx, w: w as u8 }, Pub::OutCoef { idx, w: w as u8 });
                    }
                }
                for blk in 0..4 {
                    let (bv, bh) = (blk / 2, blk % 2);
                    let valid = (bh == 0 || has_right) && (bv == 0 || has_bottom);
                    fdct_y_ins.clear();
                    if valid {
                        let sx = if bh == 0 { sx0 } else { sx1 };
                        fdct_y_ins.extend_from_slice(&tile_ring[bv * wc + sx][..PIX_WORDS]);
                        fdct_y_ins.extend_from_slice(&out_coef[blk]);
                        if has_dummy {
                            fdct_y_ins.push(zero);
                        }
                    } else {
                        fdct_y_ins.push(out_coef[blk - 1][0]);
                        fdct_y_ins.extend_from_slice(&[zero, zero, zero]);
                        fdct_y_ins.extend_from_slice(&out_coef[blk]);
                        fdct_y_ins.push(active);
                    }
                    b.gate0(slot_of(Kind::FdctY, fdct_y_row), &fdct_y_ins);
                    fdct_y_row += 1;
                }
                for c in 0..2 {
                    let ci = PIX_WORDS + c;
                    let cri = PIX_WORDS + 2 + c;
                    let q00 = tile_ring[sx0][ci];
                    let q01 = if has_right { tile_ring[sx1][ci] } else { tile_ring[sx0][cri] };
                    let (q10, q11) = if has_bottom {
                        let l = tile_ring[wc + sx0][ci];
                        let r = if has_right { tile_ring[wc + sx1][ci] } else { tile_ring[wc + sx0][cri] };
                        (l, r)
                    } else {
                        (zero, zero)
                    };
                    fdct_c_ins.clear();
                    fdct_c_ins.extend_from_slice(&[q00, q01, q10, q11]);
                    fdct_c_ins.extend_from_slice(&out_coef[4 + c]);
                    if has_bottom_edge {
                        fdct_c_ins.push(if has_bottom { active } else { zero });
                    }
                    if same_chroma || c == 0 {
                        b.gate0(slot_of(Kind::FdctCb, fdct_cb_row), &fdct_c_ins);
                        fdct_cb_row += 1;
                    } else {
                        b.gate0(slot_of(Kind::FdctCr, fdct_cr_row), &fdct_c_ins);
                        fdct_cr_row += 1;
                    }
                }
            }
            b.sb.end_island(isl);
        }
        plain(b, ry1 * cols..cols * rows, &mut state, &mut mcu_ins, &mut mcu_row);
        for (blk, &n) in dq_row.iter().enumerate() {
            debug_assert_eq!(n, rp.dq_rows(blk));
        }
        debug_assert_eq!(pix_row, rp.full_src_mcus());
        debug_assert_eq!(pix_edge_row, rp.edge_src_mcus());
        debug_assert_eq!(fdct_y_row, rp.fdct_y_rows());
        debug_assert_eq!(fdct_cb_row, rp.fdct_cb_rows());
        debug_assert_eq!(fdct_cr_row, rp.fdct_cr_rows());
        for (w, m, k) in pending {
            let target = edge_out[m][k].ok_or("missing chroma edge word wire")?;
            b.sb.connect(w, target);
        }
        Ok(state)
    }

    /// The MCU rows and the scaled IDCT downscale stage (factor 4 or 8; see
    /// `ResizePlan::scaled_t_grid`), in islands of one output MCU row (`factor` window MCU
    /// rows): the window MCUs' entropy rows, the band's dequantization rows (factor 4: one quad
    /// row per tile; factor 8: one range-check row per MCU and one DC-group row per 4x4 MCU
    /// group), and per output MCU one 4-tile FDCT+quantize row per output block.
    fn build_resize_scaled(
        b: &mut Build,
        layout: &Layout,
        rp: &crate::edit::ResizePlan,
        active: Wire,
        zero: Wire,
        slot_of: &dyn Fn(Kind, usize) -> SlotId,
    ) -> Result<Wire, String> {
        use circuits_pixel::resize::{FDCT_4TILE_MODE_IN_WORDS, FourTileMode, dc8_out_words, four_tile_edge_mode};
        let (cols, rows) = (layout.mcu_cols, layout.mcu_rows);
        let (win, nb, f) = (rp.win, rp.nb, rp.factor);
        if !matches!(nb, 3 | 4 | 6) || !matches!(f, 4 | 8) {
            return Err("the scaled IDCT downscale needs a 4:2:0, 4:2:2 or 4:4:4 source and factor 4 or 8".into());
        }
        let ri = layout.restart_interval as usize;
        let same_chroma = rp.same_chroma_table();
        let modes = [rp.halfscale_y_mode(), rp.halfscale_c_mode()];
        // Tile rows per band (one output MCU row) of each component.
        let t_band: [usize; 3] = std::array::from_fn(|c| 2 * rp.comp_hv(c).1);
        let t_grid: [(usize, usize); 3] = std::array::from_fn(|c| rp.scaled_t_grid(c));
        let mut state = zero;
        let mut dq_row = [0usize; 3];
        let (mut fdct_y_row, mut fdct_cb_row, mut fdct_cr_row) = (0usize, 0usize, 0usize);
        let mut mcu_ins: Vec<Wire> = Vec::with_capacity(2 + nb * COEF_WORDS);
        let mut ins: Vec<Wire> = Vec::with_capacity(64);
        let mut fdct_ins: Vec<Wire> = Vec::with_capacity(FDCT_4TILE_MODE_IN_WORDS);
        // The band's window MCUs: coefficient words and `dc_out`.
        let mut band: Vec<(Vec<Wire>, Wire)> = Vec::with_capacity(f * win.w);
        // The band's tiles per component (band-local rows).
        let mut tiles: [Vec<Wire>; 3] = std::array::from_fn(|c| vec![zero; t_band[c] * t_grid[c].0]);
        let zero_coef = vec![zero; nb * COEF_WORDS];
        let n8 = dc8_out_words(nb);
        let mut out8 = vec![zero; n8];

        let mcu_row = |b: &mut Build, m: usize, state: &mut Wire, mcu_ins: &mut Vec<Wire>| -> (Vec<Wire>, Wire) {
            let reset_pred = m == 0 || (ri > 0 && m.is_multiple_of(ri));
            let s_in = if reset_pred { zero } else { b.chained(Src::StateIn(m as u32), *state) };
            mcu_ins.clear();
            mcu_ins.push(active);
            mcu_ins.push(s_in);
            for w in 0..nb * COEF_WORDS {
                let wire = b.input(Src::Coef { m: m as u32, w: w as u16 });
                mcu_ins.push(wire);
            }
            let coef = mcu_ins[2..].to_vec();
            let [next_state, dc_out] = b.gate_array::<2>(slot_of(Kind::Mcu, m), mcu_ins);
            *state = next_state;
            (coef, dc_out)
        };
        let step = ISLAND_ROWS[Kind::Mcu as usize];
        let plain = |b: &mut Build, range: std::ops::Range<usize>, state: &mut Wire, mcu_ins: &mut Vec<Wire>| {
            for lo in range.clone().step_by(step) {
                let isl = b.sb.begin_island();
                for m in lo..(lo + step).min(range.end) {
                    let _ = mcu_row(b, m, state, mcu_ins);
                }
                b.sb.end_island(isl);
            }
        };
        plain(b, 0..win.y0 * cols, &mut state, &mut mcu_ins);
        for orow in 0..rp.out_mcu_rows {
            let isl = b.sb.begin_island();
            let (r0, r1) = (win.y0 + f * orow, (win.y0 + f * (orow + 1)).min(win.y0 + win.h));
            band.clear();
            for m in r0 * cols..r1 * cols {
                let (coef, dc) = mcu_row(b, m, &mut state, &mut mcu_ins);
                if rp.in_window(m) {
                    band.push((coef, dc));
                }
            }
            let band_rows = r1 - r0;
            // Window MCU (column, window row) of the band, or None.
            let at = |mx: usize, my: usize| -> Option<usize> {
                let ly = my.checked_sub(f * orow)?;
                (mx < win.w && ly < band_rows).then_some(ly * win.w + mx)
            };
            for t in tiles.iter_mut() {
                t.fill(zero);
            }
            if f == 4 {
                for c in 0..3 {
                    let (tw, th) = t_grid[c];
                    let ty0 = t_band[c] * orow;
                    for lty in 0..t_band[c].min(th.saturating_sub(ty0)) {
                        let ty = ty0 + lty;
                        for tx in 0..tw {
                            ins.clear();
                            for k in 0..4 {
                                let (bx, by) = (2 * tx + k % 2, 2 * ty + k / 2);
                                match rp.scaled_block(c, bx, by).and_then(|(mx, my, blk)| at(mx, my).map(|i| (i, blk))) {
                                    Some((i, blk)) => ins.extend_from_slice(&band[i].0[blk * COEF_WORDS..(blk + 1) * COEF_WORDS]),
                                    None => ins.extend_from_slice(&zero_coef[..COEF_WORDS]),
                                }
                            }
                            for mcu in rp.scaled_quad_mcus(c, tx, ty) {
                                ins.push(mcu.and_then(|(mx, my)| at(mx, my)).map_or(zero, |i| band[i].1));
                            }
                            tiles[c][lty * tw + tx] = b.gate1(slot_of(Kind::dq(c), dq_row[c]), &ins);
                            dq_row[c] += 1;
                        }
                    }
                }
            } else {
                for (coef, dc) in &band {
                    ins.clear();
                    ins.extend_from_slice(coef);
                    ins.push(*dc);
                    b.gate0(slot_of(Kind::dq(0), dq_row[0]), &ins);
                    dq_row[0] += 1;
                }
                let (gw, _) = rp.scaled_dc8_groups();
                for lgy in 0..band_rows.div_ceil(4) {
                    let gy = 2 * orow + lgy;
                    for gx in 0..gw {
                        ins.clear();
                        for i in 0..16 {
                            ins.push(at(4 * gx + i % 4, 4 * gy + i / 4).map_or(zero, |j| band[j].1));
                        }
                        b.gate_into(slot_of(Kind::dq(1), dq_row[1]), &ins, &mut out8);
                        dq_row[1] += 1;
                        // Output word `w` is tile `(w % h, w / h)` of the group's component tiles.
                        for w in 0..n8 {
                            let c = if w + 2 < n8 { 0 } else { w + 3 - n8 };
                            let (h, v) = rp.comp_hv(c);
                            let wl = if c == 0 { w } else { 0 };
                            let (tx, lty) = (gx * h + wl % h, lgy * v + wl / h);
                            let tw = t_grid[c].0;
                            if tx < tw && lty < t_band[c] {
                                tiles[c][lty * tw + tx] = out8[w];
                            }
                        }
                    }
                }
            }
            for ox in 0..rp.out_mcu_cols {
                let om = orow * rp.out_mcu_cols + ox;
                let out_coef: Vec<[Wire; COEF_WORDS]> = (0..nb)
                    .map(|blk| {
                        let idx = (nb * om + blk) as u32;
                        std::array::from_fn(|w| b.public(Src::OutCoef { idx, w: w as u8 }, Pub::OutCoef { idx, w: w as u8 }))
                    })
                    .collect();
                for (blk, oc) in out_coef.iter().enumerate() {
                    let (c, obx, oby, valid) = rp.idct_out_block(ox, orow, blk);
                    let mode = modes[(c > 0) as usize];
                    fdct_ins.clear();
                    match valid {
                        Some((vw, vh)) => {
                            let tw = t_grid[c].0;
                            let t = |i: usize, j: usize| tiles[c][(2 * oby + j - t_band[c] * orow) * tw + 2 * obx + i];
                            fdct_ins.push(t(0, 0));
                            fdct_ins.push(if vw > 4 { t(1, 0) } else { zero });
                            fdct_ins.push(if vh > 4 { t(0, 1) } else { zero });
                            fdct_ins.push(if vw > 4 && vh > 4 { t(1, 1) } else { zero });
                            fdct_ins.extend_from_slice(oc);
                            match mode {
                                FourTileMode::Plain => {}
                                FourTileMode::DummyOnly => fdct_ins.push(zero),
                                FourTileMode::BottomHalfOnly => fdct_ins.push(if vh > 4 { active } else { zero }),
                                FourTileMode::Edge { .. } => fdct_ins.push(b.fixed(four_tile_edge_mode(vw, vh, false))),
                            }
                        }
                        None => {
                            fdct_ins.push(out_coef[blk - 1][0]);
                            fdct_ins.extend_from_slice(&[zero, zero, zero]);
                            fdct_ins.extend_from_slice(oc);
                            match mode {
                                FourTileMode::DummyOnly => fdct_ins.push(active),
                                FourTileMode::Edge { allow_dummy: true } => {
                                    fdct_ins.push(b.fixed(four_tile_edge_mode(1, 1, true)));
                                }
                                _ => return Err("a dummy luma block needs a dummy-enabled FDCT mode".into()),
                            }
                        }
                    }
                    match c {
                        0 => {
                            b.gate0(slot_of(Kind::FdctY, fdct_y_row), &fdct_ins);
                            fdct_y_row += 1;
                        }
                        1 => {
                            b.gate0(slot_of(Kind::FdctCb, fdct_cb_row), &fdct_ins);
                            fdct_cb_row += 1;
                        }
                        _ if same_chroma => {
                            b.gate0(slot_of(Kind::FdctCb, fdct_cb_row), &fdct_ins);
                            fdct_cb_row += 1;
                        }
                        _ => {
                            b.gate0(slot_of(Kind::FdctCr, fdct_cr_row), &fdct_ins);
                            fdct_cr_row += 1;
                        }
                    }
                }
            }
            b.sb.end_island(isl);
        }
        plain(b, (win.y0 + win.h) * cols..cols * rows, &mut state, &mut mcu_ins);
        for (k, &n) in dq_row.iter().enumerate() {
            debug_assert_eq!(n, rp.dq_rows(k));
        }
        debug_assert_eq!(fdct_y_row, rp.fdct_y_rows());
        debug_assert_eq!(fdct_cb_row, rp.fdct_cb_rows());
        debug_assert_eq!(fdct_cr_row, rp.fdct_cr_rows());
        Ok(state)
    }

    /// The MCU rows and the half-scale IDCT downscale stage for 4:2:0 (`nb == 6`), 4:2:2
    /// (`nb == 4`), or 4:4:4 (`nb == 3`) sources, in islands of up to two window MCU rows (one
    /// output MCU row).
    fn build_resize_halfscale(
        b: &mut Build,
        layout: &Layout,
        rp: &crate::edit::ResizePlan,
        nb: usize,
        active: Wire,
        zero: Wire,
        slot_of: &dyn Fn(Kind, usize) -> SlotId,
    ) -> Result<Wire, String> {
        match nb {
            6 => Self::build_resize_halfscale_420(b, layout, rp, active, zero, slot_of),
            4 => Self::build_resize_halfscale_422(b, layout, rp, active, zero, slot_of),
            3 => Self::build_resize_halfscale_444(b, layout, rp, active, zero, slot_of),
            _ => Err("half-scale IDCT downscale requires a 4:2:0, 4:2:2, or 4:4:4 source".into()),
        }
    }

    /// 4:2:0 half-scale IDCT downscale: per window MCU its entropy row and six `dequant_idct_4x4`
    /// rows; per output MCU four luma 4-tile FDCT+quantize rows (each fed by one source MCU's four
    /// luma tiles) and two chroma 4-tile FDCT+quantize rows (each fed by a 2x2 group of source MCU
    /// chroma tiles).
    fn build_resize_halfscale_420(
        b: &mut Build,
        layout: &Layout,
        rp: &crate::edit::ResizePlan,
        active: Wire,
        zero: Wire,
        slot_of: &dyn Fn(Kind, usize) -> SlotId,
    ) -> Result<Wire, String> {
        use circuits_pixel::resize::{FDCT_4TILE_MODE_IN_WORDS, FourTileMode, four_tile_edge_mode};
        let (cols, rows) = (layout.mcu_cols, layout.mcu_rows);
        let win = rp.win;
        let (wc, wr) = (win.w, win.h);
        let ri = layout.restart_interval as usize;
        let same_chroma = rp.same_chroma_table();
        let y_mode = rp.halfscale_y_mode();
        let c_mode = rp.halfscale_c_mode();
        let out_cw = rp.out_w.div_ceil(2);
        let out_ch = rp.out_h.div_ceil(2);
        let mut state = zero;
        let mut dq_row = [0usize; 6];
        let mut fdct_y_row = 0usize;
        let mut fdct_cb_row = 0usize;
        let mut fdct_cr_row = 0usize;
        let mut tile_ring: Vec<[Wire; 6]> = vec![[zero; 6]; 2 * wc];
        let mut mcu_ins: Vec<Wire> = Vec::with_capacity(2 + 6 * COEF_WORDS);
        let mut dq_ins: [Wire; COEF_WORDS + 1] = [zero; COEF_WORDS + 1];
        let mut fdct_ins: Vec<Wire> = Vec::with_capacity(FDCT_4TILE_MODE_IN_WORDS);

        let mut mcu_row = |b: &mut Build,
                           m: usize,
                           state: &mut Wire,
                           mcu_ins: &mut Vec<Wire>|
         -> ([[Wire; COEF_WORDS]; 6], Wire) {
            let reset_pred = m == 0 || (ri > 0 && m.is_multiple_of(ri));
            let s_in = if reset_pred { zero } else { b.chained(Src::StateIn(m as u32), *state) };
            mcu_ins.clear();
            mcu_ins.push(active);
            mcu_ins.push(s_in);
            let mut coef: [[Wire; COEF_WORDS]; 6] = [[zero; COEF_WORDS]; 6];
            for (blk, coef_blk) in coef.iter_mut().enumerate() {
                for (w, cw) in coef_blk.iter_mut().enumerate() {
                    let wire = b.input(Src::Coef { m: m as u32, w: (blk * COEF_WORDS + w) as u16 });
                    *cw = wire;
                    mcu_ins.push(wire);
                }
            }
            let [next_state, dc_out] = b.gate_array::<2>(slot_of(Kind::Mcu, m), mcu_ins);
            *state = next_state;
            (coef, dc_out)
        };
        let plain = |b: &mut Build,
                     range: std::ops::Range<usize>,
                     state: &mut Wire,
                     mcu_ins: &mut Vec<Wire>,
                     mcu_row: &mut dyn FnMut(&mut Build, usize, &mut Wire, &mut Vec<Wire>) -> ([[Wire; COEF_WORDS]; 6], Wire)| {
            let step = ISLAND_ROWS[Kind::Mcu as usize];
            for lo in (range.start..range.end).step_by(step) {
                let isl = b.sb.begin_island();
                for m in lo..(lo + step).min(range.end) {
                    let _ = mcu_row(b, m, state, mcu_ins);
                }
                b.sb.end_island(isl);
            }
        };

        plain(b, 0..win.y0 * cols, &mut state, &mut mcu_ins, &mut mcu_row);
        for pair in 0..rp.out_mcu_rows {
            let isl = b.sb.begin_island();
            let y_base = win.y0 + 2 * pair;
            let y_end = (y_base + 2).min(win.y0 + wr);
            for m in (y_base * cols)..(y_end * cols) {
                let (coef, dc) = mcu_row(b, m, &mut state, &mut mcu_ins);
                if !rp.in_window(m) {
                    continue;
                }
                let (mx, my) = (m % cols, m / cols);
                let tx = mx - win.x0;
                let slot = &mut tile_ring[(my - y_base) * wc + tx];
                for blk in 0..6 {
                    dq_ins[..COEF_WORDS].copy_from_slice(&coef[blk]);
                    dq_ins[COEF_WORDS] = dc;
                    slot[blk] = b.gate1(slot_of(Kind::dq(blk), dq_row[blk]), &dq_ins);
                    dq_row[blk] += 1;
                }
            }
            let has_bottom = y_end - y_base == 2;
            for ox in 0..rp.out_mcu_cols {
                let om = pair * rp.out_mcu_cols + ox;
                let has_right = 2 * ox + 1 < wc;
                let mut out_coef = [[zero; COEF_WORDS]; 6];
                for (blk, blk_wires) in out_coef.iter_mut().enumerate() {
                    let idx = (6 * om + blk) as u32;
                    for (w, slot) in blk_wires.iter_mut().enumerate() {
                        *slot = b.public(Src::OutCoef { idx, w: w as u8 }, Pub::OutCoef { idx, w: w as u8 });
                    }
                }
                for blk in 0..4 {
                    let (bv, bh) = (blk / 2, blk % 2);
                    let tx = 2 * ox + bh;
                    let ty = 2 * pair + bv;
                    let valid = tx < wc && ty < wr;
                    fdct_ins.clear();
                    if valid {
                        let vw = (rp.out_w - 8 * tx).min(8);
                        let vh = (rp.out_h - 8 * ty).min(8);
                        let t = &tile_ring[bv * wc + tx];
                        fdct_ins.push(t[0]);
                        fdct_ins.push(if vw > 4 { t[1] } else { zero });
                        fdct_ins.push(if vh > 4 { t[2] } else { zero });
                        fdct_ins.push(if vw > 4 && vh > 4 { t[3] } else { zero });
                        fdct_ins.extend_from_slice(&out_coef[blk]);
                        match y_mode {
                            FourTileMode::Plain => {}
                            FourTileMode::DummyOnly => fdct_ins.push(zero),
                            FourTileMode::Edge { .. } => {
                                fdct_ins.push(b.fixed(four_tile_edge_mode(vw, vh, false)));
                            }
                            FourTileMode::BottomHalfOnly => unreachable!("luma uses DummyOnly or Edge"),
                        }
                    } else {
                        fdct_ins.push(out_coef[blk - 1][0]);
                        fdct_ins.extend_from_slice(&[zero, zero, zero]);
                        fdct_ins.extend_from_slice(&out_coef[blk]);
                        match y_mode {
                            FourTileMode::DummyOnly => fdct_ins.push(active),
                            FourTileMode::Edge { allow_dummy: true } => {
                                fdct_ins.push(b.fixed(four_tile_edge_mode(1, 1, true)));
                            }
                            _ => unreachable!("dummy luma block requires dummy-enabled mode"),
                        }
                    }
                    b.gate0(slot_of(Kind::FdctY, fdct_y_row), &fdct_ins);
                    fdct_y_row += 1;
                }
                let sx0 = 2 * ox;
                let sx1 = 2 * ox + 1;
                let cw = (out_cw - 8 * ox).min(8);
                let ch = (out_ch - 8 * pair).min(8);
                for c in 0..2 {
                    let q00 = tile_ring[sx0][4 + c];
                    let q01 = if has_right && cw > 4 { tile_ring[sx1][4 + c] } else { zero };
                    let q10 = if has_bottom && ch > 4 { tile_ring[wc + sx0][4 + c] } else { zero };
                    let q11 = if has_right && has_bottom && cw > 4 && ch > 4 {
                        tile_ring[wc + sx1][4 + c]
                    } else {
                        zero
                    };
                    fdct_ins.clear();
                    fdct_ins.extend_from_slice(&[q00, q01, q10, q11]);
                    fdct_ins.extend_from_slice(&out_coef[4 + c]);
                    match c_mode {
                        FourTileMode::Plain => {}
                        FourTileMode::BottomHalfOnly => {
                            fdct_ins.push(if has_bottom { active } else { zero });
                        }
                        FourTileMode::Edge { allow_dummy: false } => {
                            fdct_ins.push(b.fixed(four_tile_edge_mode(cw, ch, false)));
                        }
                        _ => unreachable!("chroma uses Plain, BottomHalfOnly, or Edge(false)"),
                    }
                    if same_chroma || c == 0 {
                        b.gate0(slot_of(Kind::FdctCb, fdct_cb_row), &fdct_ins);
                        fdct_cb_row += 1;
                    } else {
                        b.gate0(slot_of(Kind::FdctCr, fdct_cr_row), &fdct_ins);
                        fdct_cr_row += 1;
                    }
                }
            }
            b.sb.end_island(isl);
        }
        plain(b, (win.y0 + wr) * cols..cols * rows, &mut state, &mut mcu_ins, &mut mcu_row);
        for (blk, &n) in dq_row.iter().enumerate() {
            debug_assert_eq!(n, rp.dq_rows(blk));
        }
        debug_assert_eq!(fdct_y_row, rp.fdct_y_rows());
        debug_assert_eq!(fdct_cb_row, rp.fdct_cb_rows());
        debug_assert_eq!(fdct_cr_row, rp.fdct_cr_rows());
        Ok(state)
    }

    /// 4:2:2 half-scale IDCT downscale: per window MCU its entropy row and four `dequant_idct_4x4`
    /// rows (`Y0, Y1, Cb, Cr`); per output MCU (`16x8`) two luma 4-tile FDCT+quantize rows (each
    /// fed by the top and bottom source MCUs' `Y0, Y1` strips) and two chroma 4-tile FDCT+quantize
    /// rows (each fed by a 2x2 group of source MCU chroma tiles).
    fn build_resize_halfscale_422(
        b: &mut Build,
        layout: &Layout,
        rp: &crate::edit::ResizePlan,
        active: Wire,
        zero: Wire,
        slot_of: &dyn Fn(Kind, usize) -> SlotId,
    ) -> Result<Wire, String> {
        use circuits_pixel::resize::{FDCT_4TILE_MODE_IN_WORDS, FourTileMode, four_tile_edge_mode};
        let (cols, rows) = (layout.mcu_cols, layout.mcu_rows);
        let win = rp.win;
        let (wc, wr) = (win.w, win.h);
        let ri = layout.restart_interval as usize;
        let same_chroma = rp.same_chroma_table();
        let y_mode = rp.halfscale_y_mode();
        let c_mode = rp.halfscale_c_mode();
        let (out_cw, out_ch) = rp.halfscale_chroma_dims();
        let mut state = zero;
        let mut dq_row = [0usize; 4];
        let mut fdct_y_row = 0usize;
        let mut fdct_cb_row = 0usize;
        let mut fdct_cr_row = 0usize;
        let mut tile_ring: Vec<[Wire; 4]> = vec![[zero; 4]; 2 * wc];
        let mut mcu_ins: Vec<Wire> = Vec::with_capacity(2 + 4 * COEF_WORDS);
        let mut dq_ins: [Wire; COEF_WORDS + 1] = [zero; COEF_WORDS + 1];
        let mut fdct_ins: Vec<Wire> = Vec::with_capacity(FDCT_4TILE_MODE_IN_WORDS);

        let mut mcu_row = |b: &mut Build,
                           m: usize,
                           state: &mut Wire,
                           mcu_ins: &mut Vec<Wire>|
         -> ([[Wire; COEF_WORDS]; 4], Wire) {
            let reset_pred = m == 0 || (ri > 0 && m.is_multiple_of(ri));
            let s_in = if reset_pred { zero } else { b.chained(Src::StateIn(m as u32), *state) };
            mcu_ins.clear();
            mcu_ins.push(active);
            mcu_ins.push(s_in);
            let mut coef: [[Wire; COEF_WORDS]; 4] = [[zero; COEF_WORDS]; 4];
            for (blk, coef_blk) in coef.iter_mut().enumerate() {
                for (w, cw) in coef_blk.iter_mut().enumerate() {
                    let wire = b.input(Src::Coef { m: m as u32, w: (blk * COEF_WORDS + w) as u16 });
                    *cw = wire;
                    mcu_ins.push(wire);
                }
            }
            let [next_state, dc_out] = b.gate_array::<2>(slot_of(Kind::Mcu, m), mcu_ins);
            *state = next_state;
            (coef, dc_out)
        };
        let plain = |b: &mut Build,
                     range: std::ops::Range<usize>,
                     state: &mut Wire,
                     mcu_ins: &mut Vec<Wire>,
                     mcu_row: &mut dyn FnMut(&mut Build, usize, &mut Wire, &mut Vec<Wire>) -> ([[Wire; COEF_WORDS]; 4], Wire)| {
            let step = ISLAND_ROWS[Kind::Mcu as usize];
            for lo in (range.start..range.end).step_by(step) {
                let isl = b.sb.begin_island();
                for m in lo..(lo + step).min(range.end) {
                    let _ = mcu_row(b, m, state, mcu_ins);
                }
                b.sb.end_island(isl);
            }
        };

        plain(b, 0..win.y0 * cols, &mut state, &mut mcu_ins, &mut mcu_row);
        for pair in 0..rp.out_mcu_rows {
            let isl = b.sb.begin_island();
            let y_base = win.y0 + 2 * pair;
            let y_end = (y_base + 2).min(win.y0 + wr);
            for m in (y_base * cols)..(y_end * cols) {
                let (coef, dc) = mcu_row(b, m, &mut state, &mut mcu_ins);
                if !rp.in_window(m) {
                    continue;
                }
                let (mx, my) = (m % cols, m / cols);
                let tx = mx - win.x0;
                let slot = &mut tile_ring[(my - y_base) * wc + tx];
                for blk in 0..4 {
                    dq_ins[..COEF_WORDS].copy_from_slice(&coef[blk]);
                    dq_ins[COEF_WORDS] = dc;
                    slot[blk] = b.gate1(slot_of(Kind::dq(blk), dq_row[blk]), &dq_ins);
                    dq_row[blk] += 1;
                }
            }
            let has_bottom = y_end - y_base == 2;
            for ox in 0..rp.out_mcu_cols {
                let om = pair * rp.out_mcu_cols + ox;
                let has_right = 2 * ox + 1 < wc;
                let mut out_coef = [[zero; COEF_WORDS]; 4];
                for (blk, blk_wires) in out_coef.iter_mut().enumerate() {
                    let idx = (4 * om + blk) as u32;
                    for (w, slot) in blk_wires.iter_mut().enumerate() {
                        *slot = b.public(Src::OutCoef { idx, w: w as u8 }, Pub::OutCoef { idx, w: w as u8 });
                    }
                }
                for bh in 0..2 {
                    let tx = 2 * ox + bh;
                    let valid = tx < wc;
                    fdct_ins.clear();
                    if valid {
                        let vw = (rp.out_w - 8 * tx).min(8);
                        let vh = (rp.out_h - 8 * pair).min(8);
                        let t_top = &tile_ring[tx];
                        fdct_ins.push(t_top[0]);
                        fdct_ins.push(if vw > 4 { t_top[1] } else { zero });
                        fdct_ins.push(if has_bottom && vh > 4 { tile_ring[wc + tx][0] } else { zero });
                        fdct_ins.push(if has_bottom && vw > 4 && vh > 4 { tile_ring[wc + tx][1] } else { zero });
                        fdct_ins.extend_from_slice(&out_coef[bh]);
                        match y_mode {
                            FourTileMode::Plain => {}
                            FourTileMode::DummyOnly => fdct_ins.push(zero),
                            FourTileMode::BottomHalfOnly => {
                                fdct_ins.push(if has_bottom { active } else { zero });
                            }
                            FourTileMode::Edge { .. } => {
                                fdct_ins.push(b.fixed(four_tile_edge_mode(vw, vh, false)));
                            }
                        }
                    } else {
                        fdct_ins.push(out_coef[bh - 1][0]);
                        fdct_ins.extend_from_slice(&[zero, zero, zero]);
                        fdct_ins.extend_from_slice(&out_coef[bh]);
                        match y_mode {
                            FourTileMode::DummyOnly => fdct_ins.push(active),
                            FourTileMode::Edge { allow_dummy: true } => {
                                fdct_ins.push(b.fixed(four_tile_edge_mode(1, 1, true)));
                            }
                            _ => unreachable!("dummy luma block requires dummy-enabled mode"),
                        }
                    }
                    b.gate0(slot_of(Kind::FdctY, fdct_y_row), &fdct_ins);
                    fdct_y_row += 1;
                }
                let sx0 = 2 * ox;
                let sx1 = 2 * ox + 1;
                let cw = (out_cw - 8 * ox).min(8);
                let ch = (out_ch - 8 * pair).min(8);
                for c in 0..2 {
                    let q00 = tile_ring[sx0][2 + c];
                    let q01 = if has_right && cw > 4 { tile_ring[sx1][2 + c] } else { zero };
                    let q10 = if has_bottom && ch > 4 { tile_ring[wc + sx0][2 + c] } else { zero };
                    let q11 = if has_right && has_bottom && cw > 4 && ch > 4 {
                        tile_ring[wc + sx1][2 + c]
                    } else {
                        zero
                    };
                    fdct_ins.clear();
                    fdct_ins.extend_from_slice(&[q00, q01, q10, q11]);
                    fdct_ins.extend_from_slice(&out_coef[2 + c]);
                    match c_mode {
                        FourTileMode::Plain => {}
                        FourTileMode::BottomHalfOnly => {
                            fdct_ins.push(if has_bottom { active } else { zero });
                        }
                        FourTileMode::Edge { allow_dummy: false } => {
                            fdct_ins.push(b.fixed(four_tile_edge_mode(cw, ch, false)));
                        }
                        _ => unreachable!("chroma uses Plain, BottomHalfOnly, or Edge(false)"),
                    }
                    if same_chroma || c == 0 {
                        b.gate0(slot_of(Kind::FdctCb, fdct_cb_row), &fdct_ins);
                        fdct_cb_row += 1;
                    } else {
                        b.gate0(slot_of(Kind::FdctCr, fdct_cr_row), &fdct_ins);
                        fdct_cr_row += 1;
                    }
                }
            }
            b.sb.end_island(isl);
        }
        plain(b, (win.y0 + wr) * cols..cols * rows, &mut state, &mut mcu_ins, &mut mcu_row);
        for (blk, &n) in dq_row.iter().enumerate() {
            debug_assert_eq!(n, rp.dq_rows(blk));
        }
        debug_assert_eq!(fdct_y_row, rp.fdct_y_rows());
        debug_assert_eq!(fdct_cb_row, rp.fdct_cb_rows());
        debug_assert_eq!(fdct_cr_row, rp.fdct_cr_rows());
        Ok(state)
    }

    /// 4:4:4 half-scale IDCT downscale: per window MCU its entropy row and three `dequant_idct_4x4`
    /// rows (`Y, Cb, Cr`); per output MCU (`8x8`) one luma and two chroma 4-tile FDCT+quantize
    /// rows, each fed by its component's tiles from a 2x2 group of source MCUs.
    fn build_resize_halfscale_444(
        b: &mut Build,
        layout: &Layout,
        rp: &crate::edit::ResizePlan,
        active: Wire,
        zero: Wire,
        slot_of: &dyn Fn(Kind, usize) -> SlotId,
    ) -> Result<Wire, String> {
        use circuits_pixel::resize::{FDCT_4TILE_MODE_IN_WORDS, FourTileMode, four_tile_edge_mode};
        let (cols, rows) = (layout.mcu_cols, layout.mcu_rows);
        let win = rp.win;
        let (wc, wr) = (win.w, win.h);
        let ri = layout.restart_interval as usize;
        let same_chroma = rp.same_chroma_table();
        let y_mode = rp.halfscale_y_mode();
        let c_mode = rp.halfscale_c_mode();
        let mut state = zero;
        let mut dq_row = [0usize; 3];
        let mut fdct_y_row = 0usize;
        let mut fdct_cb_row = 0usize;
        let mut fdct_cr_row = 0usize;
        let mut tile_ring: Vec<[Wire; 3]> = vec![[zero; 3]; 2 * wc];
        let mut mcu_ins: Vec<Wire> = Vec::with_capacity(2 + 3 * COEF_WORDS);
        let mut dq_ins: [Wire; COEF_WORDS + 1] = [zero; COEF_WORDS + 1];
        let mut fdct_ins: Vec<Wire> = Vec::with_capacity(FDCT_4TILE_MODE_IN_WORDS);

        let mut mcu_row = |b: &mut Build,
                           m: usize,
                           state: &mut Wire,
                           mcu_ins: &mut Vec<Wire>|
         -> ([[Wire; COEF_WORDS]; 3], Wire) {
            let reset_pred = m == 0 || (ri > 0 && m.is_multiple_of(ri));
            let s_in = if reset_pred { zero } else { b.chained(Src::StateIn(m as u32), *state) };
            mcu_ins.clear();
            mcu_ins.push(active);
            mcu_ins.push(s_in);
            let mut coef: [[Wire; COEF_WORDS]; 3] = [[zero; COEF_WORDS]; 3];
            for (blk, coef_blk) in coef.iter_mut().enumerate() {
                for (w, cw) in coef_blk.iter_mut().enumerate() {
                    let wire = b.input(Src::Coef { m: m as u32, w: (blk * COEF_WORDS + w) as u16 });
                    *cw = wire;
                    mcu_ins.push(wire);
                }
            }
            let [next_state, dc_out] = b.gate_array::<2>(slot_of(Kind::Mcu, m), mcu_ins);
            *state = next_state;
            (coef, dc_out)
        };
        let plain = |b: &mut Build,
                     range: std::ops::Range<usize>,
                     state: &mut Wire,
                     mcu_ins: &mut Vec<Wire>,
                     mcu_row: &mut dyn FnMut(&mut Build, usize, &mut Wire, &mut Vec<Wire>) -> ([[Wire; COEF_WORDS]; 3], Wire)| {
            let step = ISLAND_ROWS[Kind::Mcu as usize];
            for lo in (range.start..range.end).step_by(step) {
                let isl = b.sb.begin_island();
                for m in lo..(lo + step).min(range.end) {
                    let _ = mcu_row(b, m, state, mcu_ins);
                }
                b.sb.end_island(isl);
            }
        };

        plain(b, 0..win.y0 * cols, &mut state, &mut mcu_ins, &mut mcu_row);
        for pair in 0..rp.out_mcu_rows {
            let isl = b.sb.begin_island();
            let y_base = win.y0 + 2 * pair;
            let y_end = (y_base + 2).min(win.y0 + wr);
            for m in (y_base * cols)..(y_end * cols) {
                let (coef, dc) = mcu_row(b, m, &mut state, &mut mcu_ins);
                if !rp.in_window(m) {
                    continue;
                }
                let (mx, my) = (m % cols, m / cols);
                let tx = mx - win.x0;
                let slot = &mut tile_ring[(my - y_base) * wc + tx];
                for blk in 0..3 {
                    dq_ins[..COEF_WORDS].copy_from_slice(&coef[blk]);
                    dq_ins[COEF_WORDS] = dc;
                    slot[blk] = b.gate1(slot_of(Kind::dq(blk), dq_row[blk]), &dq_ins);
                    dq_row[blk] += 1;
                }
            }
            let has_bottom = y_end - y_base == 2;
            for ox in 0..rp.out_mcu_cols {
                let om = pair * rp.out_mcu_cols + ox;
                let sx0 = 2 * ox;
                let sx1 = 2 * ox + 1;
                let has_right = sx1 < wc;
                let vw = (rp.out_w - 8 * ox).min(8);
                let vh = (rp.out_h - 8 * pair).min(8);
                let mut out_coef = [[zero; COEF_WORDS]; 3];
                for (blk, blk_wires) in out_coef.iter_mut().enumerate() {
                    let idx = (3 * om + blk) as u32;
                    for (w, slot) in blk_wires.iter_mut().enumerate() {
                        *slot = b.public(Src::OutCoef { idx, w: w as u8 }, Pub::OutCoef { idx, w: w as u8 });
                    }
                }
                for comp in 0..3 {
                    let q00 = tile_ring[sx0][comp];
                    let q01 = if has_right && vw > 4 { tile_ring[sx1][comp] } else { zero };
                    let q10 = if has_bottom && vh > 4 { tile_ring[wc + sx0][comp] } else { zero };
                    let q11 = if has_right && has_bottom && vw > 4 && vh > 4 {
                        tile_ring[wc + sx1][comp]
                    } else {
                        zero
                    };
                    fdct_ins.clear();
                    fdct_ins.extend_from_slice(&[q00, q01, q10, q11]);
                    fdct_ins.extend_from_slice(&out_coef[comp]);
                    let mode = if comp == 0 { y_mode } else { c_mode };
                    match mode {
                        FourTileMode::Plain => {}
                        FourTileMode::BottomHalfOnly => {
                            fdct_ins.push(if has_bottom { active } else { zero });
                        }
                        FourTileMode::Edge { allow_dummy: false } => {
                            fdct_ins.push(b.fixed(four_tile_edge_mode(vw, vh, false)));
                        }
                        _ => unreachable!("4:4:4 uses Plain, BottomHalfOnly, or Edge(false)"),
                    }
                    if comp == 0 {
                        b.gate0(slot_of(Kind::FdctY, fdct_y_row), &fdct_ins);
                        fdct_y_row += 1;
                    } else if same_chroma || comp == 1 {
                        b.gate0(slot_of(Kind::FdctCb, fdct_cb_row), &fdct_ins);
                        fdct_cb_row += 1;
                    } else {
                        b.gate0(slot_of(Kind::FdctCr, fdct_cr_row), &fdct_ins);
                        fdct_cr_row += 1;
                    }
                }
            }
            b.sb.end_island(isl);
        }
        plain(b, (win.y0 + wr) * cols..cols * rows, &mut state, &mut mcu_ins, &mut mcu_row);
        for (blk, &n) in dq_row.iter().enumerate() {
            debug_assert_eq!(n, rp.dq_rows(blk));
        }
        debug_assert_eq!(fdct_y_row, rp.fdct_y_rows());
        debug_assert_eq!(fdct_cb_row, rp.fdct_cb_rows());
        debug_assert_eq!(fdct_cr_row, rp.fdct_cr_rows());
        Ok(state)
    }

    /// The MCU rows and the 4:2:2 downscale's pixel stage, in islands of up to four window MCU
    /// rows (one output MCU row): per window MCU its entropy row, four dequantization+IDCT rows
    /// (luma 0 and 1, chroma 2 and 3 with edge words) and its pixel row (`8x4` Y + `4x2` chroma
    /// half-quadrants); per MCU directly left or right of a window row its entropy row and its
    /// two chroma rows; per other MCU its entropy row only. Each output MCU emits four luma
    /// FDCT+quantize rows and two 4:2:2 chroma FDCT+quantize rows.
    fn build_resize_422(
        b: &mut Build,
        layout: &Layout,
        rp: &crate::edit::ResizePlan,
        nb: usize,
        active: Wire,
        zero: Wire,
        slot_of: &dyn Fn(Kind, usize) -> SlotId,
    ) -> Result<(), String> {
        use circuits_pixel::resize::{
            EDGE_C0, EDGE_C7, EDGE_WORDS, FDCT_C_422_EDGE_IN_WORDS, FDCT_Y_DUMMY_IN_WORDS, PIX_WORDS,
            PIXEL_422_OUT_WORDS,
        };
        if nb != 4 || rp.has_partial_source_mcu() {
            return Err("the 4:2:2 downscale needs a 4:2:2 window of whole MCUs".into());
        }
        let (cols, rows) = (layout.mcu_cols, layout.mcu_rows);
        let win = rp.win;
        let (wc, wr) = (win.w, win.h);
        let ri = layout.restart_interval as usize;
        let same_chroma = rp.same_chroma_table();
        let has_dummy = rp.has_dummy_luma();
        let has_bottom_edge = rp.has_bottom_edge();
        let mut state = zero;
        let mut edge_out: Vec<[Option<Wire>; 2 * EDGE_WORDS]> = vec![[None; 2 * EDGE_WORDS]; cols * rows];
        let mut pending: Vec<(Wire, usize, usize)> = Vec::with_capacity(4 * wc * wr);
        let mut dq_row = [0usize; 4];
        let mut pix_row = 0usize;
        let mut fdct_y_row = 0usize;
        let mut fdct_cb_row = 0usize;
        let mut fdct_cr_row = 0usize;
        let mut half: Vec<[Wire; PIXEL_422_OUT_WORDS]> = vec![[zero; PIXEL_422_OUT_WORDS]; 4 * wc];
        let mut ins: Vec<Wire> = Vec::with_capacity(2 + 4 * COEF_WORDS);
        let mut dq_ins: [Wire; COEF_WORDS + 1] = [zero; COEF_WORDS + 1];
        let mut pix_ins: Vec<Wire> = Vec::with_capacity(20);
        let mut fdct_y_ins: Vec<Wire> = Vec::with_capacity(FDCT_Y_DUMMY_IN_WORDS);
        let mut fdct_c_ins: Vec<Wire> = Vec::with_capacity(FDCT_C_422_EDGE_IN_WORDS);
        let mcu = |b: &mut Build, m: usize, state: &mut Wire, ins: &mut Vec<Wire>| -> Wire {
            let reset_pred = m == 0 || (ri > 0 && m.is_multiple_of(ri));
            let s_in = if reset_pred { zero } else { b.chained(Src::StateIn(m as u32), *state) };
            ins.clear();
            ins.push(active);
            ins.push(s_in);
            for w in 0..4 * COEF_WORDS {
                ins.push(b.input(Src::Coef { m: m as u32, w: w as u16 }));
            }
            let [next_state, dc_out] = b.gate_array::<2>(slot_of(Kind::Mcu, m), ins);
            *state = next_state;
            dc_out
        };
        let mcu_step = ISLAND_ROWS[Kind::Mcu as usize];
        for lo in (0..win.y0 * cols).step_by(mcu_step) {
            let isl = b.sb.begin_island();
            for m in lo..(lo + mcu_step).min(win.y0 * cols) {
                let _ = mcu(b, m, &mut state, &mut ins);
            }
            b.sb.end_island(isl);
        }
        let mut chroma_dq_out = [zero; PIX_WORDS + EDGE_WORDS];
        for orow in 0..rp.out_mcu_rows {
            let isl = b.sb.begin_island();
            let y_base = win.y0 + 4 * orow;
            let y_end = (y_base + 4).min(win.y0 + wr);
            for m in (y_base * cols)..(y_end * cols) {
                let dc = mcu(b, m, &mut state, &mut ins);
                let in_win = rp.in_window(m);
                if !in_win && !rp.in_ring(m) {
                    continue;
                }
                let mut px = [[zero; PIX_WORDS]; 4];
                for blk in (if in_win { 0 } else { 2 })..4 {
                    dq_ins[..COEF_WORDS].copy_from_slice(&ins[2 + blk * COEF_WORDS..2 + (blk + 1) * COEF_WORDS]);
                    dq_ins[COEF_WORDS] = dc;
                    if blk >= 2 {
                        b.gate_into(slot_of(Kind::dq(blk), dq_row[blk]), &dq_ins, &mut chroma_dq_out);
                        px[blk].copy_from_slice(&chroma_dq_out[..PIX_WORDS]);
                        for e in 0..EDGE_WORDS {
                            edge_out[m][EDGE_WORDS * (blk - 2) + e] = Some(chroma_dq_out[PIX_WORDS + e]);
                        }
                    } else {
                        b.gate_into(slot_of(Kind::dq(blk), dq_row[blk]), &dq_ins, &mut px[blk]);
                    }
                    dq_row[blk] += 1;
                }
                if !in_win {
                    continue;
                }
                let (mx, my) = (m % cols, m / cols);
                let left = my * cols + mx.saturating_sub(1);
                let right = my * cols + (mx + 1).min(cols - 1);
                pix_ins.clear();
                pix_ins.extend(px[0]);
                pix_ins.extend(px[1]);
                for c in 0..2 {
                    pix_ins.extend(px[2 + c]);
                    // The left neighbour's column 7 (the block's own column 0 at the left image
                    // border), and the right neighbour's column 0 (own column 7 at the right).
                    let (lk, rk) = (
                        EDGE_WORDS * c + if mx == 0 { EDGE_C0 } else { EDGE_C7 },
                        EDGE_WORDS * c + if mx + 1 == cols { EDGE_C7 } else { EDGE_C0 },
                    );
                    for (nm, k) in [(left, lk), (right, rk)] {
                        let w = b.input(Src::Edge { m: nm as u32, k: k as u8 });
                        pending.push((w, nm, k));
                        pix_ins.push(w);
                    }
                }
                b.gate_into(
                    slot_of(Kind::Pixel, pix_row),
                    &pix_ins,
                    &mut half[(my - y_base) * wc + (mx - win.x0)],
                );
                pix_row += 1;
            }
            let has_bottom = y_end - y_base == 4;
            for ox in 0..rp.out_mcu_cols {
                let om = orow * rp.out_mcu_cols + ox;
                let has_right = 2 * ox + 1 < wc;
                let sx0 = 2 * ox;
                let sx1 = (2 * ox + 1).min(wc - 1);
                let mut out_coef = [[zero; COEF_WORDS]; 6];
                for (blk, blk_wires) in out_coef.iter_mut().enumerate() {
                    let idx = (6 * om + blk) as u32;
                    for (w, slot) in blk_wires.iter_mut().enumerate() {
                        *slot = b.public(Src::OutCoef { idx, w: w as u8 }, Pub::OutCoef { idx, w: w as u8 });
                    }
                }
                for blk in 0..4 {
                    let (bv, bh) = (blk / 2, blk % 2);
                    let valid = (bh == 0 || has_right) && (bv == 0 || has_bottom);
                    fdct_y_ins.clear();
                    if valid {
                        let sx = if bh == 0 { sx0 } else { sx1 };
                        let sy = 2 * bv;
                        fdct_y_ins.push(half[sy * wc + sx][0]);
                        fdct_y_ins.push(half[sy * wc + sx][1]);
                        fdct_y_ins.push(half[(sy + 1) * wc + sx][0]);
                        fdct_y_ins.push(half[(sy + 1) * wc + sx][1]);
                        fdct_y_ins.extend_from_slice(&out_coef[blk]);
                        if has_dummy {
                            fdct_y_ins.push(zero);
                        }
                    } else {
                        fdct_y_ins.push(out_coef[blk - 1][0]);
                        fdct_y_ins.extend_from_slice(&[zero, zero, zero]);
                        fdct_y_ins.extend_from_slice(&out_coef[blk]);
                        fdct_y_ins.push(active);
                    }
                    b.gate0(slot_of(Kind::FdctY, fdct_y_row), &fdct_y_ins);
                    fdct_y_row += 1;
                }
                for c in 0..2 {
                    let ci = 2 + c;
                    let cri = 4 + c;
                    let q00_t = half[sx0][ci];
                    let q00_b = half[wc + sx0][ci];
                    let (q01_t, q01_b) = if has_right {
                        (half[sx1][ci], half[wc + sx1][ci])
                    } else {
                        (half[sx0][cri], half[wc + sx0][cri])
                    };
                    let (q10_t, q10_b, q11_t, q11_b) = if has_bottom {
                        let l_t = half[2 * wc + sx0][ci];
                        let l_b = half[3 * wc + sx0][ci];
                        let (r_t, r_b) = if has_right {
                            (half[2 * wc + sx1][ci], half[3 * wc + sx1][ci])
                        } else {
                            (half[2 * wc + sx0][cri], half[3 * wc + sx0][cri])
                        };
                        (l_t, l_b, r_t, r_b)
                    } else {
                        (zero, zero, zero, zero)
                    };
                    fdct_c_ins.clear();
                    fdct_c_ins.extend_from_slice(&[q00_t, q00_b, q01_t, q01_b, q10_t, q10_b, q11_t, q11_b]);
                    fdct_c_ins.extend_from_slice(&out_coef[4 + c]);
                    if has_bottom_edge {
                        fdct_c_ins.push(if has_bottom { active } else { zero });
                    }
                    if same_chroma || c == 0 {
                        b.gate0(slot_of(Kind::FdctCb, fdct_cb_row), &fdct_c_ins);
                        fdct_cb_row += 1;
                    } else {
                        b.gate0(slot_of(Kind::FdctCr, fdct_cr_row), &fdct_c_ins);
                        fdct_cr_row += 1;
                    }
                }
            }
            b.sb.end_island(isl);
        }
        let tail_start = (win.y0 + wr) * cols;
        let total_mcus = cols * rows;
        for lo in (tail_start..total_mcus).step_by(mcu_step) {
            let isl = b.sb.begin_island();
            for m in lo..(lo + mcu_step).min(total_mcus) {
                let _ = mcu(b, m, &mut state, &mut ins);
            }
            b.sb.end_island(isl);
        }
        for (blk, &n) in dq_row.iter().enumerate() {
            debug_assert_eq!(n, rp.dq_rows(blk));
        }
        debug_assert_eq!(pix_row, rp.full_src_mcus());
        debug_assert_eq!(fdct_y_row, rp.fdct_y_rows());
        debug_assert_eq!(fdct_cb_row, rp.fdct_cb_rows());
        debug_assert_eq!(fdct_cr_row, rp.fdct_cr_rows());
        for (w, m, k) in pending {
            let target = edge_out[m][k].ok_or("missing chroma edge word wire")?;
            b.sb.connect(w, target);
        }
        Ok(())
    }

    /// The MCU rows and the 4:4:4 box downscale, in islands of up to four window MCU rows (one
    /// output MCU row): per window MCU its entropy row and three dequantization+IDCT rows (Y, Cb,
    /// Cr); per 2x2 group of window MCUs (16x16 source pixels, the counterpart of one 4:2:0
    /// source MCU) its pixel row (`Y(4), Cb(1), Cr(1)`, plus right-edge `Cb_r(1), Cr_r(1)` for a
    /// partial or odd-width rightmost group, whose MCUs past the window enter as the constant
    /// zero word, ignored by the gate); per other MCU its entropy row only; then per output MCU
    /// four luma and two chroma FDCT+quantize rows wired as for a 4:2:0 source.
    fn build_resize_444(
        b: &mut Build,
        layout: &Layout,
        rp: &crate::edit::ResizePlan,
        nb: usize,
        active: Wire,
        zero: Wire,
        slot_of: &dyn Fn(Kind, usize) -> SlotId,
    ) -> Result<(), String> {
        use circuits_pixel::resize::{
            FDCT_C_EDGE_IN_WORDS, FDCT_Y_DUMMY_IN_WORDS, PIX_WORDS, PIXEL_444_EDGE_IN_WORDS, PIXEL_EDGE_OUT_WORDS,
            PIXEL_OUT_WORDS, pixel_edge_mode,
        };
        if nb != 3 || !rp.is_box_444() {
            return Err("the 4:4:4 downscale needs a three-block MCU".into());
        }
        let (cols, rows) = (layout.mcu_cols, layout.mcu_rows);
        let win = rp.win;
        let (wc, wr) = (win.w, win.h);
        let (gw, gh) = (rp.group_cols(), rp.group_rows());
        let ri = layout.restart_interval as usize;
        let same_chroma = rp.same_chroma_table();
        let has_dummy = rp.has_dummy_luma();
        let has_bottom_edge = rp.has_bottom_edge();
        let mut state = zero;
        let mut dq_row = [0usize; 3];
        let mut pix_row = 0usize;
        let mut pix_edge_row = 0usize;
        let mut fdct_y_row = 0usize;
        let mut fdct_cb_row = 0usize;
        let mut fdct_cr_row = 0usize;
        // The IDCT outputs `[Y, Cb, Cr]` of the window MCUs of the current output MCU row.
        let mut px: Vec<[[Wire; PIX_WORDS]; 3]> = vec![[[zero; PIX_WORDS]; 3]; 4 * wc];
        let mut tile_ring: Vec<[Wire; PIXEL_EDGE_OUT_WORDS]> = vec![[zero; PIXEL_EDGE_OUT_WORDS]; 2 * gw];
        let mut ins: Vec<Wire> = Vec::with_capacity(2 + 3 * COEF_WORDS);
        let mut dq_ins: [Wire; COEF_WORDS + 1] = [zero; COEF_WORDS + 1];
        let mut pix_ins: Vec<Wire> = Vec::with_capacity(PIXEL_444_EDGE_IN_WORDS);
        let mut fdct_y_ins: Vec<Wire> = Vec::with_capacity(FDCT_Y_DUMMY_IN_WORDS);
        let mut fdct_c_ins: Vec<Wire> = Vec::with_capacity(FDCT_C_EDGE_IN_WORDS);
        let mcu = |b: &mut Build, m: usize, state: &mut Wire, ins: &mut Vec<Wire>| -> Wire {
            let reset_pred = m == 0 || (ri > 0 && m.is_multiple_of(ri));
            let s_in = if reset_pred { zero } else { b.chained(Src::StateIn(m as u32), *state) };
            ins.clear();
            ins.push(active);
            ins.push(s_in);
            for w in 0..3 * COEF_WORDS {
                ins.push(b.input(Src::Coef { m: m as u32, w: w as u16 }));
            }
            let [next_state, dc_out] = b.gate_array::<2>(slot_of(Kind::Mcu, m), ins);
            *state = next_state;
            dc_out
        };
        let mcu_step = ISLAND_ROWS[Kind::Mcu as usize];
        for lo in (0..win.y0 * cols).step_by(mcu_step) {
            let isl = b.sb.begin_island();
            for m in lo..(lo + mcu_step).min(win.y0 * cols) {
                let _ = mcu(b, m, &mut state, &mut ins);
            }
            b.sb.end_island(isl);
        }
        for orow in 0..rp.out_mcu_rows {
            let isl = b.sb.begin_island();
            let y_base = win.y0 + 4 * orow;
            let y_end = (y_base + 4).min(win.y0 + wr);
            for m in (y_base * cols)..(y_end * cols) {
                let dc = mcu(b, m, &mut state, &mut ins);
                if !rp.in_window(m) {
                    continue;
                }
                let (mx, my) = (m % cols, m / cols);
                let t = (my - y_base) * wc + (mx - win.x0);
                for blk in 0..3 {
                    dq_ins[..COEF_WORDS].copy_from_slice(&ins[2 + blk * COEF_WORDS..2 + (blk + 1) * COEF_WORDS]);
                    dq_ins[COEF_WORDS] = dc;
                    b.gate_into(slot_of(Kind::dq(blk), dq_row[blk]), &dq_ins, &mut px[t][blk]);
                    dq_row[blk] += 1;
                }
            }
            let g_rows = (gh - 2 * orow).min(2);
            for gyl in 0..g_rows {
                let gy = 2 * orow + gyl;
                for gx in 0..gw {
                    let (w_src, h_src) = rp.group_pixels(gx, gy);
                    let need_right = gw % 2 == 1 && gx == gw - 1;
                    pix_ins.clear();
                    for comp in 0..3 {
                        for s in 0..4 {
                            let (sv, sh) = (s / 2, s % 2);
                            if 8 * sh < w_src && 8 * sv < h_src {
                                let t = (2 * gyl + sv) * wc + 2 * gx + sh;
                                pix_ins.extend_from_slice(&px[t][comp]);
                            } else {
                                pix_ins.extend_from_slice(&[zero; PIX_WORDS]);
                            }
                        }
                    }
                    let tile_slot = &mut tile_ring[gyl * gw + gx];
                    if w_src == 16 && h_src == 16 && !need_right {
                        b.gate_into(slot_of(Kind::Pixel, pix_row), &pix_ins, &mut tile_slot[..PIXEL_OUT_WORDS]);
                        pix_row += 1;
                    } else {
                        pix_ins.push(b.fixed(pixel_edge_mode(w_src / 2, h_src / 2, false)));
                        b.gate_into(slot_of(Kind::PixelEdge, pix_edge_row), &pix_ins, tile_slot);
                        pix_edge_row += 1;
                    }
                }
            }
            let has_bottom = g_rows == 2;
            for ox in 0..rp.out_mcu_cols {
                let om = orow * rp.out_mcu_cols + ox;
                let has_right = 2 * ox + 1 < gw;
                let sx0 = 2 * ox;
                let sx1 = (2 * ox + 1).min(gw - 1);
                let mut out_coef = [[zero; COEF_WORDS]; 6];
                for (blk, blk_wires) in out_coef.iter_mut().enumerate() {
                    let idx = (6 * om + blk) as u32;
                    for (w, slot) in blk_wires.iter_mut().enumerate() {
                        *slot = b.public(Src::OutCoef { idx, w: w as u8 }, Pub::OutCoef { idx, w: w as u8 });
                    }
                }
                for blk in 0..4 {
                    let (bv, bh) = (blk / 2, blk % 2);
                    let valid = (bh == 0 || has_right) && (bv == 0 || has_bottom);
                    fdct_y_ins.clear();
                    if valid {
                        let sx = if bh == 0 { sx0 } else { sx1 };
                        fdct_y_ins.extend_from_slice(&tile_ring[bv * gw + sx][..PIX_WORDS]);
                        fdct_y_ins.extend_from_slice(&out_coef[blk]);
                        if has_dummy {
                            fdct_y_ins.push(zero);
                        }
                    } else {
                        fdct_y_ins.push(out_coef[blk - 1][0]);
                        fdct_y_ins.extend_from_slice(&[zero, zero, zero]);
                        fdct_y_ins.extend_from_slice(&out_coef[blk]);
                        fdct_y_ins.push(active);
                    }
                    b.gate0(slot_of(Kind::FdctY, fdct_y_row), &fdct_y_ins);
                    fdct_y_row += 1;
                }
                for c in 0..2 {
                    let ci = PIX_WORDS + c;
                    let cri = PIX_WORDS + 2 + c;
                    let q00 = tile_ring[sx0][ci];
                    let q01 = if has_right { tile_ring[sx1][ci] } else { tile_ring[sx0][cri] };
                    let (q10, q11) = if has_bottom {
                        let l = tile_ring[gw + sx0][ci];
                        let r = if has_right { tile_ring[gw + sx1][ci] } else { tile_ring[gw + sx0][cri] };
                        (l, r)
                    } else {
                        (zero, zero)
                    };
                    fdct_c_ins.clear();
                    fdct_c_ins.extend_from_slice(&[q00, q01, q10, q11]);
                    fdct_c_ins.extend_from_slice(&out_coef[4 + c]);
                    if has_bottom_edge {
                        fdct_c_ins.push(if has_bottom { active } else { zero });
                    }
                    if same_chroma || c == 0 {
                        b.gate0(slot_of(Kind::FdctCb, fdct_cb_row), &fdct_c_ins);
                        fdct_cb_row += 1;
                    } else {
                        b.gate0(slot_of(Kind::FdctCr, fdct_cr_row), &fdct_c_ins);
                        fdct_cr_row += 1;
                    }
                }
            }
            b.sb.end_island(isl);
        }
        let tail_start = (win.y0 + wr) * cols;
        let total_mcus = cols * rows;
        for lo in (tail_start..total_mcus).step_by(mcu_step) {
            let isl = b.sb.begin_island();
            for m in lo..(lo + mcu_step).min(total_mcus) {
                let _ = mcu(b, m, &mut state, &mut ins);
            }
            b.sb.end_island(isl);
        }
        for (blk, &n) in dq_row.iter().enumerate() {
            debug_assert_eq!(n, rp.dq_rows(blk));
        }
        debug_assert_eq!(pix_row, rp.full_src_mcus());
        debug_assert_eq!(pix_edge_row, rp.edge_src_mcus());
        debug_assert_eq!(fdct_y_row, rp.fdct_y_rows());
        debug_assert_eq!(fdct_cb_row, rp.fdct_cb_rows());
        debug_assert_eq!(fdct_cr_row, rp.fdct_cr_rows());
        Ok(())
    }

    /// The MCU rows and the requantization, in islands of MCUs: per MCU its entropy row and,
    /// for a window MCU, one dequantization-requantization row per block reading the block's
    /// coefficient words, the MCU's `dc_out` and the output block's public coefficient words
    /// (output blocks in window scan order).
    fn build_requant(
        b: &mut Build,
        layout: &Layout,
        rp: &crate::edit::ResizePlan,
        nb: usize,
        active: Wire,
        zero: Wire,
        slot_of: &dyn Fn(Kind, usize) -> SlotId,
    ) {
        let cols = layout.mcu_cols;
        let ri = layout.restart_interval as usize;
        let mut state = zero;
        let mut ins = Vec::with_capacity(2 + nb * COEF_WORDS);
        let mut rq_ins = Vec::with_capacity(2 * COEF_WORDS + 1);
        let mut rq_row = 0usize;
        let mcu_step = ISLAND_ROWS[Kind::Mcu as usize];
        let n_mcus = layout.mcu_count();
        for lo in (0..n_mcus).step_by(mcu_step) {
            let isl = b.sb.begin_island();
            for m in lo..(lo + mcu_step).min(n_mcus) {
                let reset_pred = m == 0 || (ri > 0 && m.is_multiple_of(ri));
                let s_in = if reset_pred { zero } else { b.chained(Src::StateIn(m as u32), state) };
                ins.clear();
                ins.push(active);
                ins.push(s_in);
                for w in 0..nb * COEF_WORDS {
                    ins.push(b.input(Src::Coef { m: m as u32, w: w as u16 }));
                }
                let [next_state, dc_out] = b.gate_array::<2>(slot_of(Kind::Mcu, m), &ins);
                state = next_state;
                if !rp.in_window(m) {
                    continue;
                }
                let (mx, my) = (m % cols, m / cols);
                let om = (my - rp.win.y0) * rp.win.w + (mx - rp.win.x0);
                for blk in 0..nb {
                    rq_ins.clear();
                    rq_ins.extend_from_slice(&ins[2 + blk * COEF_WORDS..2 + (blk + 1) * COEF_WORDS]);
                    rq_ins.push(dc_out);
                    let idx = (nb * om + blk) as u32;
                    for w in 0..COEF_WORDS as u8 {
                        rq_ins.push(b.public(Src::OutCoef { idx, w }, Pub::OutCoef { idx, w }));
                    }
                    b.gate0(slot_of(Kind::dq(blk), rq_row), &rq_ins);
                }
                rq_row += 1;
            }
            b.sb.end_island(isl);
        }
        debug_assert_eq!(rq_row, rp.win.count());
    }

    fn fiat_shamir_domain(&self) -> &'static [u8] {
        if let Some(r) = self.layout.plan.resize.as_ref().filter(|r| r.filter.is_scaled()) {
            // The factor (and the tone curve's presence) select the domain; the tables and the
            // curve are bound through the gates' constants (circuit digest).
            return match (r.factor, r.tone.is_some()) {
                (4, false) => b"verbatim-jpeg-scale-4-v1",
                (4, true) => b"verbatim-jpeg-scale-4-tone-v1",
                (8, false) => b"verbatim-jpeg-scale-8-v1",
                _ => b"verbatim-jpeg-scale-8-tone-v1",
            };
        }
        if self.layout.plan.edit.tone.is_some() {
            // The table itself is bound through the luma gates' constants (circuit digest).
            return b"verbatim-jpeg-tone-v1";
        }
        match self.layout.plan.edit.rotate {
            Some(90) => b"verbatim-jpeg-rotate-90-v1",
            Some(180) => b"verbatim-jpeg-rotate-180-v1",
            Some(270) => b"verbatim-jpeg-rotate-270-v1",
            _ => FIAT_SHAMIR_DOMAIN,
        }
    }

    /// The circuit digest bound into the statement (it absorbs the registry
    /// digest, hence every gate's matrices and io schema).
    pub fn circuit_digest(&self) -> [u8; 32] {
        self.shape.circuit.digest()
    }

    /// Whether this is the zero-knowledge circuit.
    pub fn is_zk(&self) -> bool {
        self.mask.is_some()
    }

    /// The mode the circuit proves in.
    pub fn mode(&self) -> ProofMode {
        if self.is_zk() { ProofMode::ZeroKnowledge } else { ProofMode::Clear(self.profile) }
    }

    /// The mask table of the zero-knowledge circuit.
    pub fn mask_table(&self) -> Option<&MaskTable> {
        self.mask.as_ref()
    }

    /// The circuit shape.
    pub fn shape(&self) -> &CircuitShape {
        &self.shape
    }

    pub fn rows(&self, kind: Kind) -> usize {
        self.counts.rows[kind as usize]
    }

    pub fn slots_of(&self, kind: Kind) -> usize {
        self.slots.iter().filter(|s| s.kind == kind).count()
    }

    pub fn union_instance(&self) -> UnionInstance<'_> {
        UnionInstance::new(&self.shape.registry, self.shape.counts.clone())
    }

    pub fn try_pcs_params(&self, union: &UnionInstance<'_>) -> Result<PcsParams, String> {
        let m = union.dense_m();
        if let Some(cap) = pixel_dense_cap(&self.layout.plan)
            && m > cap
        {
            return Err(format!(
                "the pixel-domain edit requires committed size m = {m}, above the largest supported m = {cap}"
            ));
        }
        if self.mask.is_some() {
            return zk_pcs_params(union).ok_or_else(|| {
                format!("no SecureZk PCS configuration for committed size m = {m}")
            });
        }
        let log_batch_size = embedded_initial_k(m, self.profile).ok_or_else(|| {
            format!("no {} PCS configuration for committed size m = {m}", self.profile.as_str())
        })?;
        Ok(PcsParams {
            m,
            log_inv_rate: self.profile.log_inv_rate(),
            log_batch_size,
            profile: self.profile,
            num_lanes: union.commit_lanes(log_batch_size),
            merkle_hash: HashKind::Blake3,
            zk: false,
        })
    }

    pub fn pcs_params(&self, union: &UnionInstance<'_>) -> PcsParams {
        self.try_pcs_params(union).unwrap_or_else(|e| panic!("{e}"))
    }

    /// The public segment the verifier builds from the digest and the published coefficient
    /// blocks (in `self.layout.plan.published` order, with absolute DC values).
    pub fn public_segment(&self, digest: &[u8; 32], blocks: &[[i16; 64]]) -> Result<Vec<F128>, String> {
        if !self.layout.chains.is_empty() {
            return Err("box-hashed circuit requires public_segment_boxes".into());
        }
        self.build_public_segment(Some(digest), &[], blocks)
    }

    /// The public segment for a box-hashed statement (`PublicHeader::boxes` non-empty), binding
    /// each non-excluded box `k` to `box_digests[k]`.
    pub fn public_segment_boxes(
        &self,
        box_digests: &[[u8; 32]],
        blocks: &[[i16; 64]],
    ) -> Result<Vec<F128>, String> {
        if self.layout.chains.is_empty() {
            let [single] = box_digests else {
                return Err(format!(
                    "single-chain circuit expects 1 digest, received {}",
                    box_digests.len()
                ));
            };
            return self.build_public_segment(Some(single), &[], blocks);
        }
        if box_digests.len() != self.layout.chains.len() {
            return Err(format!(
                "{} box digests supplied, circuit expects {}",
                box_digests.len(),
                self.layout.chains.len()
            ));
        }
        self.build_public_segment(None, box_digests, blocks)
    }

    fn build_public_segment(
        &self,
        single_digest: Option<&[u8; 32]>,
        box_digests: &[[u8; 32]],
        blocks: &[[i16; 64]],
    ) -> Result<Vec<F128>, String> {
        let plan = &self.layout.plan;
        if blocks.len() != plan.public_blocks() {
            return Err(format!("{} published blocks, expected {}", blocks.len(), plan.public_blocks()));
        }
        for (i, blk) in blocks.iter().enumerate() {
            if !(-(1 << (DC_BITS - 1))..1 << (DC_BITS - 1)).contains(&(blk[0] as i32)) {
                return Err(format!("published block {i}: DC {} outside 12 bits", blk[0]));
            }
            // The downscale's output words hold the absolute DC as sign and 11 magnitude bits.
            if plan.resize.is_some() && blk[0] == -(1 << (DC_BITS - 1)) {
                return Err(format!("output block {i}: DC {} outside 11 magnitude bits", blk[0]));
            }
            if blk[1..].iter().any(|&c| c.unsigned_abs() > 1023) {
                return Err(format!("published block {i}: an AC coefficient outside 10 magnitude bits"));
            }
        }
        // AC words: the coefficient words of each published block with a zero DC difference.
        let ac: Vec<[u128; COEF_WORDS]> = blocks
            .par_iter()
            .map(|blk| {
                let mut c = *blk;
                c[0] = 0;
                coef_words(&c)
            })
            .collect();
        // Per-MCU packed absolute DC words (unpublished block slots stay 0, matching `dc_mask_gate`).
        let mut dc = vec![0u128; plan.published_mcus];
        for (idx, pb) in plan.published.iter().enumerate() {
            let ord = plan.by_mcu[pb.mcu].dc_ord.expect("published block's MCU has a dc_ord");
            let val = (blocks[idx][0] as i32 as u32 & ((1 << DC_BITS) - 1)) as u128;
            dc[ord] |= val << (DC_BITS * pb.blk);
        }
        // The downscale's output blocks: every coefficient word, slot 0 the absolute DC.
        let out: Vec<[u128; COEF_WORDS]> =
            if plan.resize.is_some() { blocks.par_iter().map(coef_words).collect() } else { Vec::new() };
        let d = single_digest.map(digest_bytes_to_words).unwrap_or([F128::ZERO; 2]);
        let bd: Vec<[F128; 2]> = box_digests.iter().map(digest_bytes_to_words).collect();
        Ok(self
            .publics
            .iter()
            .map(|p| match *p {
                Pub::Value(v) => v,
                Pub::Digest(i) => d[i as usize],
                Pub::BoxDigest { box_idx, half } => bd[box_idx as usize][half as usize],
                Pub::BlockCoef { idx, w } => f128(ac[idx as usize][w as usize]),
                Pub::BlockAc0(idx) => f128(ac[idx as usize][0]),
                Pub::McuDc(ord) => f128(dc[ord as usize]),
                Pub::OutCoef { idx, w } => f128(out[idx as usize][w as usize]),
            })
            .collect())
    }

    /// The values of every input wire, in declaration order.
    pub fn inputs(&self, wit: &Witness) -> Vec<F128> {
        let (tok_state_in, tok_in) = compacted_token_inputs(&self.layout, wit);
        let pred_mask = !((1u128 << OFF_BITS) - 1);
        let ri = self.layout.restart_interval as usize;
        self.tape
            .par_iter()
            .map(|s| match *s {
                Src::Value(v) => v,
                Src::Msg { w, keep } => f128(self.layout.pack_msg_word(&wit.hashed, w as usize) & keep),
                Src::ShaIn { block, half } => pack_state(&wit.h_in[block as usize])[half as usize],
                Src::StuffIn(j) => f128(wit.stuff_in[j as usize]),
                Src::StateIn(m) => f128(wit.state_in[m as usize] & pred_mask),
                Src::Coef { m, w } => f128(wit.coef[m as usize][w as usize]),
                Src::TokStateIn(t) => f128(tok_state_in[t as usize]),
                Src::TokIn { batch, word } => f128(tok_in[batch as usize][word as usize]),
                Src::RstKeyIn(k) => {
                    let key_rst = ((((k as usize + 1) * ri - 1) as u128) << SLOT_ORD_BITS) | 511;
                    f128(key_rst)
                }
                Src::RstFin(k) => f128(wit.restart_fin[k as usize]),
                Src::RstWin(k) => f128(wit.restart_win[k as usize]),
                Src::Cur(i) => f128(wit.cur[i as usize]),
                Src::Start(i) => f128(wit.start[i as usize]),
                Src::Valid(i) => f128(wit.valid[i as usize]),
                Src::TailWin => f128(wit.tail_win),
                Src::Edge { m, k } => f128(wit.edges[m as usize][k as usize]),
                Src::OutCoef { idx, w } => f128(coef_words(&wit.out_blocks[idx as usize])[w as usize]),
            })
            .collect()
    }

    /// The online phase: evaluates every gate (panics if a gate's constraints reject).
    pub fn run(&self, wit: &Witness) -> CircuitWitness {
        let plan = self
            .plan
            .as_ref()
            .expect("JpegCircuit::run requires a prover circuit before setup buffers are released");
        let mut w = self.shape.run_filled_deferred(plan, &self.inputs(wit), &[]);
        // `JpegCircuit` constructs its public segment via `public_segment`; drop the duplicate copy.
        w.public = Vec::new();
        w
    }

    /// Drop setup-only and online-evaluation buffers (`FillPlan`, input `tape`, `CircuitShape`
    /// step/input metadata, and `Circuit::wires`) once witness evaluation is complete and only
    /// proving and/or verification remain.
    pub fn release_setup_buffers(&mut self) {
        self.plan = None;
        self.tape = Vec::new();
        self.shape.drop_online_metadata();
        self.shape.circuit.drop_wires();
        trim_heap();
        let union = self.union_instance();
        let padding_unread = !union.has_element()
            && !union.compaction_is_identity()
            && union.m_total() - union.n_log() >= 7
            && union.zerocheck_reads_exact();
        union.prefault_witness_buffers(padding_unread);
    }

    /// Every slot's rows, in declaration order.
    pub fn slot_rows(&self, w: &CircuitWitness) -> Vec<SlotRows> {
        self.slots
            .iter()
            .map(|s| match s.gate {
                None => SlotRows::Sha(w.rows::<Sha256Gate>(s.id).to_vec()),
                Some(_) => SlotRows::Bool(w.rows::<BooleanGate>(s.id).to_vec()),
            })
            .collect()
    }

    /// Move every slot's rows out of `w` in declaration order, consuming `w`.
    fn take_slot_rows(&self, mut w: CircuitWitness) -> Vec<SlotRows> {
        self.slots
            .iter()
            .map(|s| match s.gate {
                None => SlotRows::Sha(w.take_rows_of::<Compression>(s.id)),
                Some(_) => SlotRows::Bool(w.take_rows_of::<Box<[F128]>>(s.id)),
            })
            .collect()
    }

    /// `(slot index in declaration order, row)` of row `r` of a kind.
    pub fn locate(&self, kind: Kind, r: usize) -> (usize, usize) {
        let cap = 1usize << self.nu;
        let first = self.slots.iter().position(|s| s.kind == kind).expect("kind has no slot");
        (first + r / cap, r % cap)
    }

    /// Input word index `name` of a Boolean kind's gate.
    pub fn input_index(&self, kind: Kind, name: &str) -> usize {
        if kind == Kind::PixelEdge && self.input_names[kind as usize].is_empty() {
            let cg = compile_resize_gate(GateKey::PixelEdge, self.nu, false);
            return cg
                .inputs
                .iter()
                .position(|n| n == name)
                .unwrap_or_else(|| panic!("{}: no input {name}", kind.name()));
        }
        let inputs = &self.input_names[kind as usize];
        assert!(!inputs.is_empty(), "{kind:?} has no gate spec in this circuit");
        inputs
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("{}: no input {name}", kind.name()))
    }

    fn linchecks(&self) -> Vec<&dyn LincheckCircuit> {
        let use_row_major = self.verifier_only && flock_core::verifier_sparse_lc_enabled();
        let mut v: Vec<(usize, &dyn LincheckCircuit)> = self
            .slots
            .iter()
            .map(|s| {
                let lc: &dyn LincheckCircuit = match &s.gate {
                    None if use_row_major => Sha256Gate::row_major_lincheck_circuit(),
                    None => Sha256Gate::lincheck_circuit(),
                    Some(g) if use_row_major => g.r1cs().row_major_lincheck_circuit(),
                    Some(g) => g.r1cs().csc_lincheck_circuit(),
                };
                (self.shape.registry_slot(s.id), lc)
            })
            .collect();
        if let Some(mask) = &self.mask {
            let lc: &dyn LincheckCircuit = if use_row_major {
                mask.row_major_lincheck_circuit()
            } else {
                mask.lincheck_circuit()
            };
            v.push((self.shape.registry_slot(mask.slot()), lc));
        }
        v.sort_by_key(|e| e.0);
        v.into_iter().map(|e| e.1).collect()
    }

    /// The application's slot inputs keyed by registry slot.
    fn slot_inputs<'a>(&'a self, rows: &[RowsRef<'a>]) -> Vec<(usize, UnionSlotProverInput<'a>)> {
        assert_eq!(rows.len(), self.slots.len());
        let nu = self.nu;
        self.slots
            .iter()
            .zip(rows.iter().copied())
            .map(|(s, r)| {
                let input = match (&s.gate, r) {
                    (None, RowsRef::Sha(r)) => UnionSlotProverInput::in_place_replayable(
                        move |dst| Sha256Gate::pack_into(r, nu, dst),
                        Sha256Gate::lincheck_circuit(),
                    ),
                    (Some(g), RowsRef::Bool(r)) => {
                        UnionSlotProverInput::in_place_replayable(move |dst| g.pack_into(r, dst), g.r1cs().csc_lincheck_circuit())
                    }
                    _ => panic!("rows of the wrong kind for a slot"),
                };
                (self.shape.registry_slot(s.id), input)
            })
            .collect()
    }

    fn prove_refs(&self, rows: Vec<RowsRef<'_>>, public: &[F128]) -> JpegProof {
        assert!(!self.is_zk(), "a zero-knowledge circuit is proved with prove_witness_zk");
        let trace = std::env::var_os("PCS_TRACE").is_some()
            || std::env::var_os("VERBATIM_TRACE").is_some();
        let t_slots = std::time::Instant::now();
        let union = self.union_instance();
        let pcs = self.pcs_params(&union);
        let mut by_slot = self.slot_inputs(&rows);
        by_slot.sort_by_key(|e| e.0);
        let inputs = by_slot.into_iter().map(|e| e.1).collect();
        if trace {
            eprintln!(
                "  [prove_edit] slot_inputs (borrowed): {:7.2} ms",
                t_slots.elapsed().as_secs_f64() * 1e3
            );
        }
        let mut challenger = FsChallenger::new(self.fiat_shamir_domain());
        let (proof, commitment, _) =
            prove_fast_ligerito_union_circuit(&union, &self.shape.circuit, public, &pcs, inputs, Vec::new(), &mut challenger);
        JpegProof { commitment, proof }
    }

    fn rows_of<'a>(&self, w: &'a CircuitWitness) -> Vec<RowsRef<'a>> {
        self.slots
            .iter()
            .map(|s| match s.gate {
                None => RowsRef::Sha(w.rows::<Sha256Gate>(s.id)),
                Some(_) => RowsRef::Bool(w.rows::<BooleanGate>(s.id)),
            })
            .collect()
    }

    fn refs_of(rows: &[SlotRows]) -> Vec<RowsRef<'_>> {
        rows.iter()
            .map(|r| match r {
                SlotRows::Sha(v) => RowsRef::Sha(v),
                SlotRows::Bool(v) => RowsRef::Bool(v),
            })
            .collect()
    }

    /// Zero-knowledge proof from slot rows: the slot inputs in registry order with `None` at
    /// the mask table's slot (the entry fills it with fresh mask rows on every attempt).
    fn prove_refs_zk<Ch: Challenger + Clone>(
        &self,
        rows: Vec<RowsRef<'_>>,
        public: &[F128],
        source: impl FnMut() -> ZkRandomness,
        options: ZkProveOptions,
        challenger: &mut Ch,
    ) -> Result<ZkProved, ZkProveError> {
        let mask = self.mask.as_ref().expect("a zero-knowledge circuit (with_nu_zk)");
        let union = self.union_instance();
        let pcs = self.pcs_params(&union);
        let n = self.shape.registry.num_types();
        prove_zk(
            &self.shape,
            mask,
            public,
            &pcs,
            || {
                let mut v: Vec<Option<UnionSlotProverInput<'_>>> = (0..n).map(|_| None).collect();
                for (reg, input) in self.slot_inputs(&rows) {
                    v[reg] = Some(input);
                }
                v
            },
            source,
            options,
            challenger,
        )
    }

    /// Prove an evaluated witness against `public` in zero-knowledge mode, consuming `w` so
    /// per-slot witness rows are dropped immediately when proving finishes.
    pub fn prove_witness_zk_owned(
        &self,
        w: CircuitWitness,
        public: &[F128],
    ) -> Result<ZkCircuitProofBundle, ZkProveError> {
        let trace = std::env::var_os("PCS_TRACE").is_some()
            || std::env::var_os("VERBATIM_TRACE").is_some();
        let t_rows = std::time::Instant::now();
        let rows = self.take_slot_rows(w);
        trim_heap();
        if trace {
            eprintln!(
                "  [prove_edit] take_slot_rows + trim_heap: {:7.2} ms",
                t_rows.elapsed().as_secs_f64() * 1e3
            );
        }
        let mut challenger = FsChallenger::new(self.fiat_shamir_domain());
        let res = self
            .prove_refs_zk(
                Self::refs_of(&rows),
                public,
                ZkRandomness::fresh,
                ZkProveOptions::default(),
                &mut challenger,
            )
            .map(|p| p.bundle);
        drop(rows);
        res
    }

    /// Prove an evaluated witness against `public` in zero-knowledge mode, with fresh
    /// randomness from the operating system and the Fiat-Shamir challenger.
    pub fn prove_witness_zk(&self, w: &CircuitWitness, public: &[F128]) -> Result<ZkCircuitProofBundle, ZkProveError> {
        let mut challenger = FsChallenger::new(self.fiat_shamir_domain());
        self.prove_refs_zk(self.rows_of(w), public, ZkRandomness::fresh, ZkProveOptions::default(), &mut challenger)
            .map(|p| p.bundle)
    }

    /// [`Self::prove_witness_zk`] with an explicit randomness source, options and challenger
    /// (tests fix the verifier's coins and couple the randomness this way).
    #[doc(hidden)]
    pub fn prove_witness_zk_with<Ch: Challenger + Clone>(
        &self,
        w: &CircuitWitness,
        public: &[F128],
        source: impl FnMut() -> ZkRandomness,
        options: ZkProveOptions,
        challenger: &mut Ch,
    ) -> Result<ZkProved, ZkProveError> {
        self.prove_refs_zk(self.rows_of(w), public, source, options, challenger)
    }

    /// Zero-knowledge proof from explicit slot rows (declaration order); tests use it for
    /// tampered rows.
    #[doc(hidden)]
    pub fn prove_rows_zk_with<Ch: Challenger + Clone>(
        &self,
        rows: &[SlotRows],
        public: &[F128],
        source: impl FnMut() -> ZkRandomness,
        options: ZkProveOptions,
        challenger: &mut Ch,
    ) -> Result<ZkProved, ZkProveError> {
        self.prove_refs_zk(Self::refs_of(rows), public, source, options, challenger)
    }

    /// Verify a zero-knowledge proof against a public segment (Fiat-Shamir).
    pub fn verify_segment_zk(&self, public: &[F128], bundle: &ZkCircuitProofBundle) -> Result<(), ZkVerifyError> {
        let mut challenger = FsChallenger::new(self.fiat_shamir_domain());
        self.verify_segment_zk_with(public, bundle, &mut challenger)
    }

    /// [`Self::verify_segment_zk`] with a caller-supplied challenger.
    #[doc(hidden)]
    pub fn verify_segment_zk_with<Ch: Challenger>(
        &self,
        public: &[F128],
        bundle: &ZkCircuitProofBundle,
        challenger: &mut Ch,
    ) -> Result<(), ZkVerifyError> {
        let mask = self.mask.as_ref().expect("a zero-knowledge circuit (with_nu_zk)");
        let union = self.union_instance();
        let pcs = self.pcs_params(&union);
        verify_zk(&self.shape, mask, &self.linchecks(), public, bundle, &pcs, challenger).map(|_| ())
    }

    /// Prove an evaluated witness against `public`, consuming `w` so each slot's rows move
    /// into its packer closure and are freed as soon as witness packing finishes (before
    /// zerocheck, lincheck, wiring, and PCS opening).
    pub fn prove_witness_owned(&self, w: CircuitWitness, public: &[F128]) -> JpegProof {
        assert!(!self.is_zk(), "a zero-knowledge circuit is proved with prove_witness_zk");
        let trace = std::env::var_os("PCS_TRACE").is_some()
            || std::env::var_os("VERBATIM_TRACE").is_some();
        let t_rows = std::time::Instant::now();
        let rows = self.take_slot_rows(w);
        trim_heap();
        if trace {
            eprintln!(
                "  [prove_edit] take_slot_rows + trim_heap: {:7.2} ms",
                t_rows.elapsed().as_secs_f64() * 1e3
            );
        }
        let union = self.union_instance();
        let pcs = self.pcs_params(&union);
        let nu = self.nu;
        let mut by_slot: Vec<(usize, UnionSlotProverInput<'_>)> = self
            .slots
            .iter()
            .zip(rows)
            .map(|(s, r)| {
                let input = match (&s.gate, r) {
                    (None, SlotRows::Sha(r)) => UnionSlotProverInput::in_place_replayable(
                        move |dst| Sha256Gate::pack_into(&r, nu, dst),
                        Sha256Gate::lincheck_circuit(),
                    ),
                    (Some(g), SlotRows::Bool(r)) => UnionSlotProverInput::in_place_replayable(
                        move |dst| g.pack_into(&r, dst),
                        g.r1cs().csc_lincheck_circuit(),
                    ),
                    _ => panic!("rows of the wrong kind for a slot"),
                };
                (self.shape.registry_slot(s.id), input)
            })
            .collect();
        by_slot.sort_by_key(|e| e.0);
        let inputs = by_slot.into_iter().map(|e| e.1).collect();
        let mut challenger = FsChallenger::new(self.fiat_shamir_domain());
        let (proof, commitment, _) = prove_fast_ligerito_union_circuit(
            &union,
            &self.shape.circuit,
            public,
            &pcs,
            inputs,
            Vec::new(),
            &mut challenger,
        );
        JpegProof { commitment, proof }
    }

    /// Prove an evaluated witness against `public`.
    pub fn prove_witness(&self, w: &CircuitWitness, public: &[F128]) -> JpegProof {
        self.prove_refs(self.rows_of(w), public)
    }

    /// Prove from explicit slot rows (declaration order).
    pub fn prove_rows(&self, rows: &[SlotRows], public: &[F128]) -> JpegProof {
        self.prove_refs(Self::refs_of(rows), public)
    }

    /// Verify a proof against a public segment.
    pub fn verify_segment(&self, public: &[F128], proof: &JpegProof) -> Result<(), FlockVerifyError> {
        let union = self.union_instance();
        let pcs = self.pcs_params(&union);
        let linchecks = self.linchecks();
        let mut challenger = FsChallenger::new(self.fiat_shamir_domain());
        verify_ligerito_union_circuit(
            &union,
            &self.shape.circuit,
            public,
            &linchecks,
            &proof.commitment,
            &proof.proof,
            &pcs,
            &mut challenger,
        )
        .map(|_| ())
    }

    /// Opening claims of a proof: ring-switched (bit-level) and packed-direct (word-level).
    pub fn opening_claims(&self, proof: &JpegProof) -> (usize, usize) {
        (
            proof.proof.pcs_open.ring_switches.len(),
            proof.proof.wiring.gather.len() + self.shape.circuit.public_columns().count(),
        )
    }

    /// Opening claims of a zero-knowledge proof: ring-switched and packed-direct (padded
    /// gathers and public columns).
    pub fn opening_claims_zk(&self, bundle: &ZkCircuitProofBundle) -> (usize, usize) {
        (
            bundle.proof.opening.ring_switches.len(),
            bundle.proof.wiring.gather.len() + self.shape.circuit.public_columns().count(),
        )
    }

    /// Size report.
    pub fn report(&self) -> Report {
        let union = self.union_instance();
        let reg = &self.shape.registry;
        let rows = Kind::ALL
            .iter()
            .filter(|&&k| self.rows(k) > 0)
            .map(|&k| {
                let s = self.slots.iter().find(|s| s.kind == k).unwrap();
                let t = &reg.types()[self.shape.registry_slot(s.id)];
                let pin = t.const_pin;
                let nonlinear = t
                    .b_0
                    .rows
                    .iter()
                    .filter(|r| !r.is_empty() && !(r.len() == 1 && Some(r[0]) == pin))
                    .count();
                RowReport {
                    kind: k,
                    rows: self.rows(k),
                    slots: self.slots_of(k),
                    useful_bits: t.useful_bits,
                    k_log: t.k_log,
                    constraints: nonlinear,
                }
            })
            .collect();
        Report {
            nu: self.nu,
            rows,
            dense_words: union.dense_words(),
            dense_m: union.dense_m(),
            m_bool: self.shape.registry.m_bool(),
            bus_ports: self.shape.circuit.bit_bus().map_or(0, |b| b.ports.len()),
            public_words: self.publics.len(),
            free_words: union.free_word_count(),
            mask_bits: self.mask.as_ref().map_or(0, |m| m.rows() * MaskGate::USEFUL_BITS),
            ext_words: {
                let pcs = self.pcs_params(&union);
                pcs.zk_ext_len().filter(|_| self.is_zk()).map_or(0, |r| r * pcs.num_lanes.unwrap_or(0))
            },
            lanes: self.pcs_params(&union).num_lanes.unwrap_or(0),
        }
    }
}

#[derive(Clone, Debug)]
pub struct RowReport {
    pub kind: Kind,
    pub rows: usize,
    pub slots: usize,
    pub useful_bits: usize,
    pub k_log: usize,
    /// Rows of the type's R1CS with a nonlinear `B` row.
    pub constraints: usize,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub nu: usize,
    pub rows: Vec<RowReport>,
    /// Committed 128-bit words of the dense stack before power-of-two rounding.
    pub dense_words: usize,
    /// `log2` of the committed bits after rounding.
    pub dense_m: usize,
    /// `log2` of the padded boolean domain.
    pub m_bool: usize,
    pub bus_ports: usize,
    pub public_words: usize,
    /// Committed words of the free region (zero-knowledge pad tape; 0 in clear mode).
    pub free_words: usize,
    /// Useful bits of the mask table (0 in clear mode).
    pub mask_bits: usize,
    /// Level-0 extension words: `zk_ext_len` random coefficients per committed lane (0 in
    /// clear mode). They raise the degree of each lane's message inside the same codeword
    /// domain; the leaf also carries two mask lanes.
    pub ext_words: usize,
    /// Committed lanes of the dense stack.
    pub lanes: usize,
}

impl Report {
    pub fn useful_bits(&self) -> usize {
        self.rows.iter().map(|r| r.rows * r.useful_bits).sum()
    }
    pub fn constraints(&self) -> usize {
        self.rows.iter().map(|r| r.rows * r.constraints).sum()
    }
}

#[inline]
fn slice_bits(words: &[u128], at: usize, n: usize) -> u64 {
    let (w, s) = (at / 128, at % 128);
    let mut v = words[w] >> s;
    if s + n > 128 {
        v |= words[w + 1] << (128 - s);
    }
    (v & ((1u128 << n) - 1)) as u64
}

/// Derive `(tok_state_in, tok_in)` of length `lay.token_rows()` (`TOK_BATCH = 31` packed tokens
/// per batch row across `lay.tok_batch_words` (`14` or `15`) 128-bit input words) directly from
/// `(wit.coef, wit.win)`.
fn compacted_token_inputs(lay: &Layout, wit: &Witness) -> (Vec<u128>, Vec<[u128; MAX_TOK_BATCH_WORDS]>) {
    let tables = &lay.tables;
    let tok_in_bits = lay.tok_in_bits;
    let min_p_free = lay.min_p_free as u8;
    let nb = lay.components.len();
    let mcus = lay.mcu_count();
    let ri = lay.restart_interval as usize;
    let expected_restarts = lay.expected_restarts();
    let t_cap = max_emitted_tokens_for_tables(tables, &lay.components, mcus, lay.n_destuffed)
        .saturating_add(expected_restarts);
    let n_batches = lay.token_rows();

    // `(packed_without_delta, key, Some(len) | None for restart alignment)` per MCU.
    let per_mcu: Vec<Vec<(u64, u32, Option<u8>)>> = (0..mcus)
        .into_par_iter()
        .map(|m| {
            let mut out = Vec::with_capacity(8 * nb + 1);
            if ri > 0 && m > 0 && m.is_multiple_of(ri) {
                let rst_base = (1u64 << TOK_IN_ACT)
                    | (3u64 << TOK_IN_COMP)
                    | ((TOK_INACTIVE_SYM as u64) << TOK_IN_SYM);
                let key_rst = (((m - 1) as u32) << SLOT_ORD_BITS) | 511;
                out.push((rst_base, key_rst, None));
            }
            let coef_m = &wit.coef[m];
            let win_m = &wit.win[m];
            for b in 0..nb {
                let comp = lay.components[b];
                let cw = &coef_m[b * COEF_WORDS..(b + 1) * COEF_WORDS];
                let ww = &win_m[b * WIN_WORDS..(b + 1) * WIN_WORDS];

                let mut sign = [false; 64];
                let mut mag = [0u16; 64];
                for k in 0..64 {
                    let at = coef_bit(k);
                    sign[k] = slice_bits(cw, at, 1) == 1;
                    mag[k] = slice_bits(cw, at + 1, if k == 0 { DC_MAG_BITS } else { AC_MAG_BITS }) as u16;
                    assert!(!sign[k] || mag[k] != 0, "mcu_scan: negative zero");
                }

                let pack_tok = |k: usize, is_dc: bool, sym: u8, amp: u16| -> (u64, u32, Option<u8>) {
                    let (len, code_sh) = token_expected_code_win(tables, comp, is_dc, sym)
                        .expect("defined Huffman symbol");
                    let tok_val = code_sh ^ (amp as u32);
                    let win = slice_bits(ww, WIN_BITS * k, WIN_BITS) as u32;
                    let mut pad_in = 0u64;
                    for p in min_p_free..WIN_BITS as u8 {
                        if p >= len && (((win >> p) ^ (tok_val >> p)) & 1) == 1 {
                            pad_in |= 1u64 << (p - min_p_free);
                        }
                    }
                    let packed = (1u64 << TOK_IN_ACT)
                        | ((is_dc as u64) << TOK_IN_IS_DC)
                        | ((comp as u64) << TOK_IN_COMP)
                        | ((sym as u64) << TOK_IN_SYM)
                        | ((amp as u64) << TOK_IN_AMP)
                        | (pad_in << TOK_IN_PAD);
                    let key = ((m as u32) << SLOT_ORD_BITS) | (64 * b + k) as u32;
                    (packed, key, Some(len))
                };

                // DC slot (k = 0).
                let sz0 = if mag[0] == 0 { 0u8 } else { (16 - mag[0].leading_zeros()) as u8 };
                assert!(sz0 <= DC_MAG_BITS as u8, "token: DC diff out of range");
                let amp0 = if sign[0] { mag[0] ^ ((1u16 << sz0) - 1) } else { mag[0] };
                out.push(pack_tok(0, true, sz0, amp0));

                // AC slots (k = 1..64).
                let last_nz = (1..64).rev().find(|&k| mag[k] != 0);
                match last_nz {
                    None => {
                        out.push(pack_tok(1, false, 0x00, 0));
                    }
                    Some(last) => {
                        let mut run = 0u8;
                        for k in 1..=last {
                            if mag[k] == 0 {
                                run += 1;
                                if run == 16 {
                                    out.push(pack_tok(k, false, 0xF0, 0));
                                    run = 0;
                                }
                            } else {
                                let sz = (16 - mag[k].leading_zeros()) as u8;
                                let amp = if sign[k] { mag[k] ^ ((1u16 << sz) - 1) } else { mag[k] };
                                out.push(pack_tok(k, false, (run << 4) | sz, amp));
                                run = 0;
                            }
                        }
                        if last < 63 {
                            out.push(pack_tok(last + 1, false, 0x00, 0));
                        }
                    }
                }
            }
            out
        })
        .collect();

    let total_emit: usize = per_mcu.iter().map(Vec::len).sum();
    assert!(
        total_emit <= t_cap,
        "emitted token count {total_emit} exceeds public bound {t_cap}"
    );

    let mut tok_state_in = Vec::with_capacity(n_batches);
    let mut tok_in = vec![[0u128; MAX_TOK_BATCH_WORDS]; n_batches];
    let mut st_off = 0u64;
    let mut st_key = 0u64;
    let mut st_inact = false;
    let mut st_has_prev = false;
    let mut flat_iter = per_mcu.into_iter().flatten();

    for batch_idx in 0..n_batches {
        tok_state_in.push(
            (st_off as u128)
                | ((st_key as u128) << TOK_ST_KEY)
                | ((st_inact as u128) << TOK_ST_INACTIVE)
                | ((st_has_prev as u128) << TOK_ST_HAS_PREV),
        );
        let words = &mut tok_in[batch_idx];
        for t in 0..TOK_BATCH {
            if let Some((base_bits, key, len_opt)) = flat_iter.next() {
                let delta = if !st_has_prev {
                    key as u64
                } else {
                    debug_assert!(key as u64 > st_key);
                    let d = key as u64 - st_key - 1;
                    debug_assert!(d < (1u64 << SCAN_DELTA_BITS));
                    d
                };
                let full_tok = (base_bits | (delta << TOK_IN_DELTA)) as u128;
                let bit_at = t * tok_in_bits;
                let (w, s) = (bit_at / 128, bit_at % 128);
                words[w] |= full_tok << s;
                if s + tok_in_bits > 128 {
                    words[w + 1] |= full_tok >> (128 - s);
                }
                st_off += match len_opt {
                    Some(len) => len as u64,
                    None => (8 - (st_off % 8)) % 8,
                };
                st_key = key as u64;
                st_inact = false;
                st_has_prev = true;
            } else {
                let inact_tok = (TOK_INACTIVE_SYM as u128) << TOK_IN_SYM;
                let bit_at = t * tok_in_bits;
                let (w, s) = (bit_at / 128, bit_at % 128);
                words[w] |= inact_tok << s;
                if s + tok_in_bits > 128 {
                    words[w + 1] |= inact_tok >> (128 - s);
                }
                st_inact = true;
                st_has_prev = true;
            }
        }
    }
    debug_assert!(flat_iter.next().is_none());
    (tok_state_in, tok_in)
}
