//! Gate types of the hash-bound JPEG proof and the bit-bus ports their rows carry.
//!
//! One bit bus carries two kinds of tuples, both one field element wide:
//! - token tuples `(end offset 28 bits, window 27 bits)` at coordinates 0..55, exactly as in
//!   `verbatim_entropy::gates`;
//! - byte tuples `(destuffed index 25 bits, byte 8 bits)`: index bits 4..25 (the stream word)
//!   at coordinates 0..21, index bits 0..4 at 21..25, the byte (most significant bit first) at
//!   25..33, and the constant `x^63` that no token tuple has. Token and byte tuples therefore
//!   never collide.
//!
//! Gate types (Boolean gadgets unless noted):
//! - MCU (`circuits_entropy::token`): wired outputs `state_out` and `dc_out` (absolute DC of
//!   every block), token sends;
//! - tail (`circuits_entropy::stream::TailCircuit`): final-byte padding, one token send;
//! - stream: one 128-bit word of the destuffed stream, private, with its predecessor, start
//!   flags and byte-valid flags; 128 token receives and 16 byte receives;
//! - stuffing (`circuits_entropy::stuffing`): 64 hashed bytes, the message words of one SHA-256
//!   block; 64 byte sends gated by the keep flags;
//! - splice: one hashed message word made of public bytes and private bytes;
//! - redact: a block's first coefficient word with the DC difference cleared;
//! - SHA-256 compression (`verbatim_hash::gate::Sha256Gate`, not a Boolean gadget) and the
//!   SHA-256 boundary padding word (`verbatim_hash::gate::pad_word_gate`);
//! - the downscale edit's pixel stage (`circuits_pixel::resize`, [`ResizeGates`]): per source
//!   block dequantization with the range check and the IDCT, per source MCU upsampling, colour
//!   conversion and the box filter, per output MCU the encode stage with the quantization
//!   check.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use circuits_entropy::compact::{
    LinearPortDesc, MCU_ORD_BITS, McuScanCols, McuScanSchema, SCAN_DELTA_BITS, SCAN_KEY_BITS,
    SLOT_ORD_BITS, TOK_BATCH, TOK_IN_ACT, TOK_IN_AMP, TOK_IN_COMP, TOK_IN_DELTA, TOK_IN_IS_DC,
    TOK_IN_PAD, TOK_IN_SYM, TOK_INACTIVE_SYM, TOK_ST_HAS_PREV, TOK_ST_INACTIVE, TOK_ST_KEY,
    TOK_ST_OFF, TokenRowCols, TokenRowSchema, eval_mcu_scan, eval_token_row, mcu_scan_port_descs,
    token_expected_code_win, token_row_port_descs, token_row_port_descs_all,
    validate_mcu_scan_schema,
};
use circuits_entropy::stream::{
    INDEX_BITS, RST_CTL_STEP, RST_FIN_D, RestartCircuit, TailDriCircuit, restart_port_descs,
    tail_dri_rst_port_desc,
};
use circuits_entropy::stuffing::{
    BYTE_CHANNEL, RST_ORD_BITS, ST_RST_CNT, ST_Y, ST_YM, StuffCircuit, StuffDriCircuit, byte_bit,
    stuff_dri_port_descs,
};
use circuits_entropy::tables::ScanTables;
use circuits_entropy::token::{
    AC_MAG_BITS, COEF_WORDS, DC_BITS, DC_MAG_BITS, McuSchema, OFF_BITS, WIN_BITS, WIN_WORDS, coef_bit,
    st_pred,
};
use circuits_entropy::witness::encode_block;
use flock_core::circuit::bitbus::{BitTerm, monomial};
use flock_core::circuit::boolean::{
    BooleanGate, CircuitBuilder, ColumnRole, ColumnSchema, ColumnVisitor, InteractionDirection, ValueId, Var,
};
use flock_core::circuit::bus::RowTag;
use flock_field::F128;
use verbatim_entropy::gates::{GateSpec, Port, position_coordinate, tail_gate, window_coordinate};
use verbatim_entropy::native::{self as entropy_native, Native};

use crate::util::{f128, u128_of};

/// The coordinate that tags byte tuples.
pub const BYTE_TAG: u32 = 63;
/// The coordinate that tags internal `(McuScan -> TokenRow)` scan tuples (`bits 62=1, 63=0`).
pub const SCAN_TAG: u32 = 62;
/// The coordinate that tags `(StuffDri -> Restart / TailDri)` restart-marker tuples.
pub const RST_MARKER_TAG: u32 = 64;
/// The coordinate that tags `(TokenRowDri -> Restart)` restart-alignment tuples.
pub const RST_ALIGN_TAG: u32 = 65;
/// Scan-tuple coordinate of `is_dc` (`0..20` = `mcu_ord`, `20..29` = `slot_ord`).
pub const SCAN_IS_DC_COORD: u32 = SCAN_KEY_BITS as u32;
/// Scan-tuple coordinate of `is_chroma`.
pub const SCAN_IS_CHROMA_COORD: u32 = SCAN_IS_DC_COORD + 1;
/// First scan-tuple coordinate of the 8-bit Huffman symbol `sym`.
pub const SCAN_SYM_COORD: u32 = SCAN_IS_CHROMA_COORD + 1;
/// First scan-tuple coordinate of the 11-bit ones'-complement amplitude `amp`.
pub const SCAN_AMP_COORD: u32 = SCAN_SYM_COORD + 8;
/// First coordinate of the byte value in a byte tuple.
pub const BYTE_VALUE_COORD: u32 = 25;
/// Bits of the first coefficient word holding the DC difference (sign and 11 magnitude bits).
pub const DC_DIFF_BITS: usize = 1 + DC_MAG_BITS;

/// Scan-tuple coordinate of `key` bit `t` (`0..9` = `slot_ord` at `20..29`; `9..29` = `mcu_ord`
/// at `0..20`, matching `RowTag` on `McuScan` slots).
pub const fn scan_key_coordinate(t: usize) -> u32 {
    (if t >= SLOT_ORD_BITS { t - SLOT_ORD_BITS } else { MCU_ORD_BITS + t }) as u32
}

/// The tuple coordinate of destuffed-index bit `t`.
pub const fn byte_index_coordinate(t: usize) -> u32 {
    (if t >= 4 { t - 4 } else { INDEX_BITS - 4 + t }) as u32
}

/// Bits `at..at + n` (`n <= 64`) of consecutive words, least significant first.
fn bits(words: &[F128], at: usize, n: usize) -> u64 {
    let (w, s) = (at / 128, at % 128);
    let mut v = u128_of(words[w]) >> s;
    if s + n > 128 {
        v |= u128_of(words[w + 1]) << (128 - s);
    }
    (v & ((1u128 << n) - 1)) as u64
}

// ---------------------------------------------------------------------------
// MCU
// ---------------------------------------------------------------------------

/// The MCU gate's native evaluation: inputs `ctl, state_in`, then per block `COEF_WORDS`
/// coefficient and `WIN_WORDS` window words; outputs `state_out` and `dc_out`.
fn mcu_native(components: Vec<usize>, tables: ScanTables) -> Native {
    Arc::new(move |inp: &[F128], out: &mut Vec<F128>| {
        let per_block = COEF_WORDS + WIN_WORDS;
        assert_eq!(inp.len(), 2 + per_block * components.len(), "mcu: input count");
        let active = u128_of(inp[0]) & 1 == 1;
        let st = &inp[1..2];
        let mut offset = bits(st, 0, OFF_BITS) as u32;
        let mut pred: [i32; 3] = std::array::from_fn(|c| {
            let p = bits(st, st_pred(c), DC_BITS) as i32;
            if p >= 1 << (DC_BITS - 1) { p - (1 << DC_BITS) } else { p }
        });
        let mut dc_out = 0u128;
        for (b, &comp) in components.iter().enumerate() {
            let base = 2 + b * per_block;
            let coef_w = &inp[base..base + COEF_WORDS];
            let win_w = &inp[base + COEF_WORDS..base + per_block];
            let mut coef = [0i16; 64];
            for k in 0..64 {
                let at = coef_bit(k);
                let sign = bits(coef_w, at, 1) == 1;
                let mag = bits(coef_w, at + 1, if k == 0 { DC_MAG_BITS } else { AC_MAG_BITS }) as i16;
                assert!(!sign || mag != 0, "mcu: negative zero");
                coef[k] = if sign { -mag } else { mag };
            }
            if active {
                let dc = pred[comp] + coef[0] as i32;
                assert!((-(1 << (DC_BITS - 1))..1 << (DC_BITS - 1)).contains(&dc), "mcu: DC out of range");
                pred[comp] = dc;
                let t = encode_block(&coef, &tables.per_component[comp]).unwrap_or_else(|e| panic!("mcu: {e}"));
                for k in 0..64 {
                    if let Some(tok) = t[k] {
                        let w = bits(win_w, WIN_BITS * k, WIN_BITS) as u32;
                        let mask = (1u32 << tok.len) - 1;
                        assert_eq!(w & mask, tok.value, "mcu: window differs from the token");
                        offset += tok.len as u32;
                        assert!(offset < 1 << OFF_BITS, "mcu: bit offset overflows");
                    }
                }
            } else {
                assert!(coef.iter().all(|&c| c == 0), "mcu: inactive MCU with a nonzero coefficient");
            }
            dc_out |= ((pred[comp] as u32 & ((1 << DC_BITS) - 1)) as u128) << (DC_BITS * b);
        }
        let mut state = offset as u128;
        for (c, &p) in pred.iter().enumerate() {
            state |= ((p as u32 & ((1 << DC_BITS) - 1)) as u128) << st_pred(c);
        }
        out.push(f128(state));
        out.push(f128(dc_out));
    })
}

/// One MCU of the given block components, wired outputs `state_out` and `dc_out`.
pub fn mcu_gate(components: &[usize]) -> GateSpec {
    let schema = McuSchema::new(components.to_vec(), ScanTables::annex_k());
    let sc = schema.clone();
    let mut tally = circuits_entropy::token::Tally::default();
    let compiled = CircuitBuilder::compile_gate(schema, |b, cols| {
        circuits_entropy::token::eval_mcu(&sc, b, cols, &mut tally)
    });
    GateSpec::from_circuit("jpeg.mcu", compiled.into_circuit(), &["state_out", "dc_out"])
        .with_native(mcu_native(components.to_vec(), ScanTables::annex_k()))
}

// ---------------------------------------------------------------------------
// Token-compacted MCU scanner (`McuScan`) and packed token batch (`TokenBatch`)
// ---------------------------------------------------------------------------

fn scan_bus_coord(logical_c: u32) -> u32 {
    if (logical_c as usize) < SCAN_KEY_BITS {
        scan_key_coordinate(logical_c as usize)
    } else {
        logical_c
    }
}

fn tok_bus_coord(logical_c: u32) -> u32 {
    if (logical_c as usize) < OFF_BITS {
        position_coordinate(logical_c as usize)
    } else {
        window_coordinate(logical_c as usize - OFF_BITS)
    }
}

fn byte_bus_coord(logical_c: u32) -> u32 {
    if (logical_c as usize) < INDEX_BITS {
        byte_index_coordinate(logical_c as usize)
    } else {
        BYTE_VALUE_COORD + (logical_c - INDEX_BITS as u32)
    }
}

fn identity_bus_coord(logical_c: u32) -> u32 {
    logical_c
}

fn lin_desc_to_port(
    gate: &BooleanGate,
    desc: &LinearPortDesc,
    map_coord: fn(u32) -> u32,
    base_const: F128,
) -> Port {
    let at = |v: ValueId| gate.bit_position(v).expect("compacted interaction bit must be committed");
    let mut constant = base_const;
    let mut coeff_by_pos: BTreeMap<u32, F128> = BTreeMap::new();
    for (logical_c, lf) in &desc.coords {
        let m = monomial(map_coord(*logical_c));
        if lf.const_one {
            constant += m;
        }
        for &v in &lf.vars {
            *coeff_by_pos.entry(at(v)).or_insert(F128::ZERO) += m;
        }
    }
    let bits = coeff_by_pos.into_iter().filter(|&(_, a)| a != F128::ZERO);
    Port { selector: at(desc.selector), term: BitTerm::linear(bits).plus(constant) }
}

/// Native evaluation of [`mcu_scan_gate`]: inputs `ctl, state_in`, then per block `COEF_WORDS`
/// coefficient words; outputs `state_out` (three 12-bit DC predictors at `st_pred(0..3)`) and
/// `dc_out` (packed 12-bit absolute DC values).
fn mcu_scan_native(components: Vec<usize>) -> Native {
    Arc::new(move |inp: &[F128], out: &mut Vec<F128>| {
        assert_eq!(inp.len(), 2 + COEF_WORDS * components.len(), "mcu_scan: input count");
        let active = u128_of(inp[0]) & 1 == 1;
        let st = &inp[1..2];
        let mut pred: [i32; 3] = std::array::from_fn(|c| {
            let p = bits(st, st_pred(c), DC_BITS) as i32;
            if p >= 1 << (DC_BITS - 1) { p - (1 << DC_BITS) } else { p }
        });
        let mut dc_out = 0u128;
        for (b, &comp) in components.iter().enumerate() {
            let base = 2 + b * COEF_WORDS;
            let coef_w = &inp[base..base + COEF_WORDS];
            let mut coef = [0i16; 64];
            for k in 0..64 {
                let at = coef_bit(k);
                let sign = bits(coef_w, at, 1) == 1;
                let mag = bits(coef_w, at + 1, if k == 0 { DC_MAG_BITS } else { AC_MAG_BITS }) as i16;
                assert!(!sign || mag != 0, "mcu_scan: negative zero");
                coef[k] = if sign { -mag } else { mag };
            }
            if active {
                let dc = pred[comp] + coef[0] as i32;
                assert!((-(1 << (DC_BITS - 1))..1 << (DC_BITS - 1)).contains(&dc), "mcu_scan: DC out of range");
                pred[comp] = dc;
            } else {
                assert!(coef.iter().all(|&c| c == 0), "mcu_scan: inactive MCU with a nonzero coefficient");
            }
            dc_out |= ((pred[comp] as u32 & ((1 << DC_BITS) - 1)) as u128) << (DC_BITS * b);
        }
        let mut state = 0u128;
        for (c, &p) in pred.iter().enumerate() {
            state |= ((p as u32 & ((1 << DC_BITS) - 1)) as u128) << st_pred(c);
        }
        out.push(f128(state));
        out.push(f128(dc_out));
    })
}

/// Compacted spatial zero-run scanner for one MCU (`38` input words in 4:2:0, zero window words),
/// plus its `64 * B` linear `SCAN_CHANNEL` port descriptors.
pub fn mcu_scan_gate(components: &[usize]) -> (GateSpec, Vec<LinearPortDesc>) {
    let schema = McuScanSchema::new(components.to_vec());
    validate_mcu_scan_schema(&schema);
    let sc = schema.clone();
    let (circuit, cols): (_, McuScanCols<ValueId>) =
        CircuitBuilder::compile_gate(schema.clone(), |b, cols| eval_mcu_scan(&sc, b, cols)).into_parts();
    let descs = mcu_scan_port_descs(&schema, &cols, false);
    assert_eq!(descs.len(), 64 * components.len());
    let spec = GateSpec::from_circuit("jpeg.mcu_scan", circuit, &["state_out", "dc_out"])
        .with_native(mcu_scan_native(components.to_vec()));
    (spec, descs)
}

/// Native evaluation of [`token_batch_gate`]: inputs `state_in, tok_in0..tok_in{W-1}` (`W = 14`
/// when `min_len >= 2`, `15` when `min_len == 1`), output `state_out`.
fn token_batch_native(tables: ScanTables) -> Native {
    let schema = TokenRowSchema::new(tables.clone());
    let tok_in_bits = schema.tok_in_bits();
    let tok_batch_words = schema.tok_batch_words();
    let n_pad = WIN_BITS - schema.min_p_free();
    Arc::new(move |inp: &[F128], out: &mut Vec<F128>| {
        assert_eq!(inp.len(), 1 + tok_batch_words, "token: input count");
        let st = &inp[0..1];
        let tk = &inp[1..];
        let off_in0 = bits(st, TOK_ST_OFF, OFF_BITS) as u32;
        let key_in0 = bits(st, TOK_ST_KEY, SCAN_KEY_BITS) as u32;
        let mut off_cur = off_in0;
        let mut key_cur = key_in0;
        let mut inact = bits(st, TOK_ST_INACTIVE, 1) == 1;
        let has_prev0 = bits(st, TOK_ST_HAS_PREV, 1) == 1;

        for t in 0..TOK_BATCH {
            let base = t * tok_in_bits;
            let tok_act = bits(tk, base + TOK_IN_ACT, 1) == 1;
            let is_dc = bits(tk, base + TOK_IN_IS_DC, 1) == 1;
            let comp = bits(tk, base + TOK_IN_COMP, 2) as usize;
            let sym = bits(tk, base + TOK_IN_SYM, 8) as u8;
            let _amp = bits(tk, base + TOK_IN_AMP, DC_MAG_BITS) as u32;
            let delta = bits(tk, base + TOK_IN_DELTA, SCAN_DELTA_BITS) as u32;
            let _pad = bits(tk, base + TOK_IN_PAD, n_pad) as u32;

            assert!(!(inact && tok_act), "token: active slot after inactive slot");
            let inc0 = if t == 0 { (tok_act && has_prev0) as u32 } else { tok_act as u32 };
            key_cur = (key_cur + delta + inc0) & ((1u32 << SCAN_KEY_BITS) - 1);
            if tok_act {
                assert!(comp < 3, "token: component index >= 3");
                let (len, _code_sh) = token_expected_code_win(&tables, comp, is_dc, sym)
                    .expect("token: undefined Huffman symbol");
                off_cur = (off_cur + len as u32) & ((1u32 << OFF_BITS) - 1);
            } else {
                assert!(
                    !is_dc && (sym & 0xF) == (TOK_INACTIVE_SYM & 0xF),
                    "token: non-canonical inactive slot symbol"
                );
            }
            inact = !tok_act;
        }

        assert!(
            !((off_in0 >> (OFF_BITS - 1)) == 1 && (off_cur >> (OFF_BITS - 1)) == 0),
            "token: 28-bit offset wraparound"
        );
        assert!(
            !((key_in0 >> (SCAN_KEY_BITS - 1)) == 1 && (key_cur >> (SCAN_KEY_BITS - 1)) == 0),
            "token: 29-bit scan-key wraparound"
        );

        let state_out = (off_cur as u128)
            | ((key_cur as u128) << TOK_ST_KEY)
            | ((inact as u128) << TOK_ST_INACTIVE)
            | (1u128 << TOK_ST_HAS_PREV);
        out.push(f128(state_out));
    })
}

/// Compacted packed token-batch gate specialized to `tables` (`state_in` plus `14` or `15` packed
/// input words, `1` output `state_out`), plus its `31` `TOKEN_CHANNEL` send and `31` `SCAN_CHANNEL`
/// receive descriptors.
pub fn token_batch_gate(tables: ScanTables) -> (GateSpec, Vec<LinearPortDesc>, Vec<LinearPortDesc>) {
    let schema = TokenRowSchema::new(tables.clone());
    let sc = schema.clone();
    let (circuit, cols): (_, TokenRowCols<ValueId>) =
        CircuitBuilder::compile_gate(schema.clone(), |b, cols| eval_token_row(&sc, b, cols)).into_parts();
    let (send_descs, recv_descs) = token_row_port_descs(&schema, &cols);
    let spec = GateSpec::from_circuit("jpeg.token", circuit, &["state_out"])
        .with_native(token_batch_native(tables));
    (spec, send_descs, recv_descs)
}

fn token_batch_dri_native(tables: ScanTables) -> Native {
    let schema = TokenRowSchema::with_restarts(tables.clone());
    let tok_in_bits = schema.tok_in_bits();
    let tok_batch_words = schema.tok_batch_words();
    let n_pad = WIN_BITS - schema.min_p_free();
    Arc::new(move |inp: &[F128], out: &mut Vec<F128>| {
        assert_eq!(inp.len(), 1 + tok_batch_words, "token_dri: input count");
        let st = &inp[0..1];
        let tk = &inp[1..];
        let off_in0 = bits(st, TOK_ST_OFF, OFF_BITS) as u32;
        let key_in0 = bits(st, TOK_ST_KEY, SCAN_KEY_BITS) as u32;
        let mut off_cur = off_in0;
        let mut key_cur = key_in0;
        let mut inact = bits(st, TOK_ST_INACTIVE, 1) == 1;
        let has_prev0 = bits(st, TOK_ST_HAS_PREV, 1) == 1;

        for t in 0..TOK_BATCH {
            let base = t * tok_in_bits;
            let tok_act = bits(tk, base + TOK_IN_ACT, 1) == 1;
            let is_dc = bits(tk, base + TOK_IN_IS_DC, 1) == 1;
            let comp = bits(tk, base + TOK_IN_COMP, 2) as usize;
            let sym = bits(tk, base + TOK_IN_SYM, 8) as u8;
            let delta = bits(tk, base + TOK_IN_DELTA, SCAN_DELTA_BITS) as u32;
            let _pad = bits(tk, base + TOK_IN_PAD, n_pad) as u32;

            assert!(!(inact && tok_act), "token_dri: active slot after inactive slot");
            let inc0 = if t == 0 { (tok_act && has_prev0) as u32 } else { tok_act as u32 };
            key_cur = (key_cur + delta + inc0) & ((1u32 << SCAN_KEY_BITS) - 1);
            if tok_act {
                if comp < 3 {
                    let (len, _) = token_expected_code_win(&tables, comp, is_dc, sym)
                        .expect("token_dri: undefined Huffman symbol");
                    off_cur = (off_cur + len as u32) & ((1u32 << OFF_BITS) - 1);
                } else {
                    assert!(
                        !is_dc && (sym & 0xF) == (TOK_INACTIVE_SYM & 0xF),
                        "token_dri: non-canonical restart slot symbol"
                    );
                    let pad = (8 - (off_cur % 8)) % 8;
                    off_cur = (off_cur + pad) & ((1u32 << OFF_BITS) - 1);
                }
            } else {
                assert!(
                    !is_dc && (sym & 0xF) == (TOK_INACTIVE_SYM & 0xF),
                    "token_dri: non-canonical inactive slot symbol"
                );
            }
            inact = !tok_act;
        }

        assert!(
            !((off_in0 >> (OFF_BITS - 1)) == 1 && (off_cur >> (OFF_BITS - 1)) == 0),
            "token_dri: 28-bit offset wraparound"
        );
        assert!(
            !((key_in0 >> (SCAN_KEY_BITS - 1)) == 1 && (key_cur >> (SCAN_KEY_BITS - 1)) == 0),
            "token_dri: 29-bit scan-key wraparound"
        );

        let state_out = (off_cur as u128)
            | ((key_cur as u128) << TOK_ST_KEY)
            | ((inact as u128) << TOK_ST_INACTIVE)
            | (1u128 << TOK_ST_HAS_PREV);
        out.push(f128(state_out));
    })
}

/// DRI-enabled packed token-batch gate specialized to `tables` (`comp == 3` interleaves
/// restart-boundary byte alignment), returning `(spec, send_tok, recv_scan, send_rst_align)`.
pub fn token_batch_dri_gate(
    tables: ScanTables,
) -> (
    GateSpec,
    Vec<LinearPortDesc>,
    Vec<LinearPortDesc>,
    Vec<LinearPortDesc>,
) {
    let schema = TokenRowSchema::with_restarts(tables.clone());
    let sc = schema.clone();
    let (circuit, cols): (_, TokenRowCols<ValueId>) =
        CircuitBuilder::compile_gate(schema.clone(), |b, cols| eval_token_row(&sc, b, cols))
            .into_parts();
    let (send_tok, recv_scan, send_align) = token_row_port_descs_all(&schema, &cols);
    let spec = GateSpec::from_circuit("jpeg.token_dri", circuit, &["state_out"])
        .with_native(token_batch_dri_native(tables));
    (spec, send_tok, recv_scan, send_align)
}

fn restart_native() -> Native {
    Arc::new(|inp: &[F128], out: &mut Vec<F128>| {
        assert_eq!(inp.len(), 4, "restart: input count");
        let act = bits(&inp[0..1], 0, 1) == 1;
        let step = bits(&inp[0..1], RST_CTL_STEP, SCAN_KEY_BITS) as u32;
        let key_in = bits(&inp[1..2], 0, SCAN_KEY_BITS) as u32;
        let o_end = bits(&inp[2..3], 0, OFF_BITS) as u32;
        let d_k = bits(&inp[2..3], RST_FIN_D, INDEX_BITS) as u32;
        let win = bits(&inp[3..4], 0, WIN_BITS) as u32;
        if act {
            let pad = (8 - (o_end % 8)) % 8;
            assert_eq!(
                o_end as u64 + pad as u64,
                8 * d_k as u64,
                "restart: bit offset does not align to 8 * d_k"
            );
            let mask = (1u32 << pad) - 1;
            assert_eq!(win & mask, mask, "restart: padding bits are not all 1");
        }
        let key_out = key_in.wrapping_add(step) & ((1u32 << SCAN_KEY_BITS) - 1);
        out.push(f128(key_out as u128));
    })
}

/// Interior restart-interval boundary gadget (`1` row per interior restart `0..K`), returning
/// `(spec, tok_send, rst_align_recv, rst_marker_recv)`.
pub fn restart_gate() -> (GateSpec, LinearPortDesc, LinearPortDesc, LinearPortDesc) {
    let c = RestartCircuit::build();
    let (tok_send, align_recv, marker_recv) = restart_port_descs(&c.ids, false);
    let spec = GateSpec::from_circuit("jpeg.restart", c.compiled.into_circuit(), &["state_out"])
        .with_native(restart_native());
    (spec, tok_send, align_recv, marker_recv)
}

/// Final-interval tail gadget for DRI scans, verifying `StuffDri` final state and optional
/// trailing `RST(K mod 8)` at `d == N` when `M % Ri == 0`.
pub fn tail_dri_gate() -> (GateSpec, LinearPortDesc) {
    let c = TailDriCircuit::build();
    let rst_recv = tail_dri_rst_port_desc(&c.ids);
    let spec = GateSpec::from_circuit("jpeg.tail_dri", c.compiled.into_circuit(), &[]);
    (spec, rst_recv)
}

// ---------------------------------------------------------------------------
// Stream
// ---------------------------------------------------------------------------

struct StreamSchema;

/// The stream gate's columns.
#[derive(Clone)]
pub struct StreamCols<T> {
    pub cur: Vec<T>,
    pub prev: Vec<T>,
    pub start: Vec<T>,
    pub valid: Vec<T>,
}

impl ColumnSchema for StreamSchema {
    type Cols<T> = StreamCols<T>;
    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> StreamCols<V::Value> {
        StreamCols {
            cur: v.bits("cur", ColumnRole::Input, 128, 128),
            prev: v.bits("prev", ColumnRole::Input, 128, 128),
            start: v.bits("start", ColumnRole::Input, 128, 128),
            valid: v.bits("valid", ColumnRole::Input, 128, 128),
        }
    }
}

/// One private stream word: `cur` (stream bits `[128 i, 128 i + 128)`), `prev` (the previous
/// word), `start` (one flag per bit position: a token ends here), `valid` (bits 0..16: byte
/// `16 i + b` is received). No constraints: every tuple field is a committed bit or public.
pub fn stream_gate() -> (GateSpec, StreamCols<ValueId>) {
    let (circuit, cols) =
        CircuitBuilder::compile_gate(StreamSchema, |_: &mut CircuitBuilder, _: &StreamCols<Var>| {})
            .into_parts();
    let spec = GateSpec::from_circuit("jpeg.stream", circuit, &[]).with_native(entropy_native::none());
    (spec, cols)
}

/// The token receive port of bit position `q` in a stream slot whose row `j` is stream word
/// `first_word + j`: selector `start_q`, position `128 (first_word + j) + q`, window bit `p` =
/// stream bit `position - 1 - p` read from `cur` or, before its first bit, from `prev`.
pub fn stream_token_port(gate: &BooleanGate, cols: &StreamCols<ValueId>, q: usize, first_word: usize) -> Port {
    let at = |v: ValueId| gate.bit_position(v).expect("a stream bit is committed");
    let window = (0..WIN_BITS).map(|p| {
        let rel = q as isize - 1 - p as isize;
        let bit = if rel >= 0 { cols.cur[rel as usize] } else { cols.prev[(128 + rel) as usize] };
        (at(bit), monomial(window_coordinate(p)))
    });
    let bit_index = (0..7).filter(|t| q >> t & 1 == 1).fold(F128::ZERO, |acc, t| acc + monomial(position_coordinate(t)));
    Port {
        selector: at(cols.start[q]),
        term: BitTerm::linear(window)
            .plus(bit_index)
            .with_row(RowTag { offset: first_word as u64, div: 1, modulo: 0 }),
    }
}

/// The byte receive port of byte `b` of a stream slot whose row `j` is stream word
/// `first_word + j`: selector `valid_b`, tuple `(16 (first_word + j) + b, cur[8b .. 8b + 8])`.
pub fn stream_byte_port(gate: &BooleanGate, cols: &StreamCols<ValueId>, b: usize, first_word: usize) -> Port {
    let at = |v: ValueId| gate.bit_position(v).expect("a stream bit is committed");
    let value = (0..8).map(|u| (at(cols.cur[8 * b + u]), monomial(BYTE_VALUE_COORD + u as u32)));
    let low = (0..4).filter(|t| b >> t & 1 == 1).fold(F128::ZERO, |acc, t| acc + monomial(byte_index_coordinate(t)));
    Port {
        selector: at(cols.valid[b]),
        term: BitTerm::linear(value)
            .plus(low + monomial(BYTE_TAG))
            .with_row(RowTag { offset: first_word as u64, div: 1, modulo: 0 }),
    }
}

// ---------------------------------------------------------------------------
// Stuffing
// ---------------------------------------------------------------------------

/// Native evaluation of the stuffing gate: inputs `msg0..msg3, state_in, flags`, output
/// `state_out` (destuffed index, `y`, `ym`). Panics where the circuit rejects.
fn stuff_native() -> Native {
    Arc::new(|inp: &[F128], out: &mut Vec<F128>| {
        assert_eq!(inp.len(), 6, "stuffing: input count");
        let st = u128_of(inp[4]);
        let flags = u128_of(inp[5]);
        let mut d = (st & ((1 << INDEX_BITS) - 1)) as u32;
        let mut y = st >> ST_Y & 1 == 1;
        let mut ym = st >> ST_YM & 1 == 1;
        for j in 0..64 {
            let byte = (0..8).fold(0u8, |acc, u| {
                let (w, p) = byte_bit(j, u);
                acc | ((u128_of(inp[w]) >> p) as u8 & 1) << u
            });
            let mask = flags >> j & 1 == 1;
            let endf = flags >> (64 + j) & 1 == 1;
            let ymj = mask && byte == 0xFF;
            let x = y && byte == 0x00;
            assert_eq!(ym, x, "stuffing: FF not followed by a stuffed 00, or a stuffed 00 after the closing FF");
            assert!(!endf || byte == 0xFF, "stuffing: the byte after the region is not FF");
            if mask ^ x {
                d += 1;
                assert!(d < 1 << INDEX_BITS, "stuffing: destuffed index overflows");
            }
            y = ymj ^ endf;
            ym = ymj;
        }
        out.push(f128(d as u128 | (y as u128) << ST_Y | (ym as u128) << ST_YM));
    })
}

/// The stuffing gate: wired inputs `msg0..msg3, state_in, flags`, output `state_out`.
pub fn stuff_gate() -> GateSpec {
    let c = StuffCircuit::build();
    GateSpec::from_circuit("jpeg.stuffing", c.compiled.into_circuit(), &["state_out"])
        .with_native(stuff_native())
}

fn stuff_dri_native() -> Native {
    Arc::new(|inp: &[F128], out: &mut Vec<F128>| {
        assert_eq!(inp.len(), 6, "stuffing_dri: input count");
        let st = u128_of(inp[4]);
        let flags = u128_of(inp[5]);
        let mut d = (st & ((1 << INDEX_BITS) - 1)) as u32;
        let mut y_end = (st >> ST_Y) & 1 == 1;
        let mut ym = (st >> ST_YM) & 1 == 1;
        let mut rst_cnt = ((st >> ST_RST_CNT) & ((1 << RST_ORD_BITS) - 1)) as u32;
        for j in 0..64 {
            let byte = (0..8).fold(0u8, |acc, u| {
                let (w, p) = byte_bit(j, u);
                acc | ((u128_of(inp[w]) >> p) as u8 & 1) << u
            });
            let mask = (flags >> j) & 1 == 1;
            let endf = (flags >> (64 + j)) & 1 == 1;
            let stuf = ym && mask && byte == 0x00;
            let rst = ym && mask && byte == 0xD0 + ((rst_cnt & 7) as u8);
            assert_eq!(
                ym,
                stuf ^ rst,
                "stuffing_dri: FF inside ECS not followed by 00 or expected RSTm"
            );
            assert!(!endf || byte == 0xFF, "stuffing_dri: byte after ECS is not FF");
            assert!(!(y_end && byte == 0x00), "stuffing_dri: closing FF followed by 00");
            let norm = mask && byte != 0xFF && !ym;
            if norm ^ stuf {
                d += 1;
                assert!(d < 1 << INDEX_BITS, "stuffing_dri: destuffed index overflows");
            }
            if rst {
                rst_cnt += 1;
                assert!(rst_cnt < 1 << RST_ORD_BITS, "stuffing_dri: restart counter overflows");
            }
            y_end = endf;
            ym = mask && byte == 0xFF;
        }
        out.push(f128(
            (d as u128)
                | ((y_end as u128) << ST_Y)
                | ((ym as u128) << ST_YM)
                | ((rst_cnt as u128) << ST_RST_CNT),
        ));
    })
}

/// DRI-enabled stuffing gate (`64` `BYTE_CHANNEL` send ports + `64` `RST_MARKER_CHANNEL` send ports).
pub fn stuff_dri_gate() -> (GateSpec, Vec<LinearPortDesc>, Vec<LinearPortDesc>) {
    let c = StuffDriCircuit::build();
    let (byte_ports, rst_ports) = stuff_dri_port_descs(&c.ids);
    let spec = GateSpec::from_circuit("jpeg.stuffing_dri", c.compiled.into_circuit(), &["state_out"])
        .with_native(stuff_dri_native());
    (spec, byte_ports, rst_ports)
}

/// The byte send ports of the stuffing gate, one per byte, from its interactions: selector
/// `keep`, tuple `(d, byte)`.
pub fn stuff_ports(spec: &GateSpec, gate: &BooleanGate) -> Vec<Port> {
    let at = |v: ValueId| gate.bit_position(v).expect("a stuffing interaction bit is committed");
    spec.circuit
        .interactions()
        .iter()
        .filter(|i| i.channel() == BYTE_CHANNEL)
        .map(|i| {
            assert_eq!(i.direction(), InteractionDirection::Send);
            let [index, byte] = i.message() else { panic!("stuffing tuple shape") };
            assert_eq!((index.values().len(), byte.values().len()), (INDEX_BITS, 8));
            let terms = index
                .values()
                .iter()
                .enumerate()
                .map(|(t, &v)| (at(v), monomial(byte_index_coordinate(t))))
                .chain(byte.values().iter().enumerate().map(|(u, &v)| (at(v), monomial(BYTE_VALUE_COORD + u as u32))));
            Port { selector: at(i.selector()), term: BitTerm::linear(terms).plus(monomial(BYTE_TAG)) }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Splice and redact
// ---------------------------------------------------------------------------

struct SpliceSchema;

struct SpliceCols<T> {
    raw: Vec<T>,
    public: Vec<T>,
    mask: Vec<T>,
    out: Vec<T>,
}

impl ColumnSchema for SpliceSchema {
    type Cols<T> = SpliceCols<T>;
    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> SpliceCols<V::Value> {
        SpliceCols {
            raw: v.bits("raw", ColumnRole::Input, 128, 128),
            public: v.bits("public", ColumnRole::Input, 128, 128),
            mask: v.bits("mask", ColumnRole::Input, 128, 128),
            out: v.bits("out", ColumnRole::Output, 128, 128),
        }
    }
}

/// `out = raw XOR public` with `mask AND raw = 0`: wired to a public `mask` (1 on the bits of
/// public bytes) and a public `public` word (0 on the other bits), `out` equals `public` on
/// the public bytes and the private `raw` elsewhere.
pub fn splice_gate() -> GateSpec {
    let compiled = CircuitBuilder::compile_gate(SpliceSchema, |b: &mut CircuitBuilder, c: &SpliceCols<Var>| {
        for t in 0..128 {
            b.assert_zero_product(c.mask[t], c.raw[t]);
            let o = b.xor2(c.raw[t], c.public[t]);
            b.define_linear(c.out[t], o);
        }
    });
    let native: Native = Arc::new(|inp: &[F128], out: &mut Vec<F128>| {
        let (raw, public, mask) = (u128_of(inp[0]), u128_of(inp[1]), u128_of(inp[2]));
        assert_eq!(raw & mask, 0, "splice: private bits under the public mask");
        out.push(f128(raw ^ public));
    });
    GateSpec::from_circuit("jpeg.splice", compiled.into_circuit(), &["out"]).with_native(native)
}

struct RedactSchema;

struct RedactCols<T> {
    inp: Vec<T>,
    out: Vec<T>,
}

impl ColumnSchema for RedactSchema {
    type Cols<T> = RedactCols<T>;
    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> RedactCols<V::Value> {
        RedactCols { inp: v.bits("inp", ColumnRole::Input, 128, 128), out: v.bits("out", ColumnRole::Output, 128, 128) }
    }
}

/// Linear gate `out = inp AND mask` for a constant 128-bit `mask`: 0 nonlinear R1CS rows and
/// 384 useful bits (`k_log = 9`).
pub fn bitmask_gate(name: &'static str, mask: u128) -> GateSpec {
    let compiled = CircuitBuilder::compile_gate(RedactSchema, |b: &mut CircuitBuilder, c: &RedactCols<Var>| {
        for t in 0..128 {
            let e = if (mask >> t) & 1 == 1 { c.inp[t].into() } else { b.zero() };
            b.define_linear(c.out[t], e);
        }
    });
    let native: Native = Arc::new(move |inp: &[F128], out: &mut Vec<F128>| {
        out.push(f128(u128_of(inp[0]) & mask));
    });
    GateSpec::from_circuit(name, compiled.into_circuit(), &["out"]).with_native(native)
}

/// The first coefficient word of a block with its DC-difference bits cleared: what an edit
/// publishes of that word (the AC coefficients it holds).
pub fn redact_gate() -> GateSpec {
    bitmask_gate("jpeg.redact", !((1u128 << DC_DIFF_BITS) - 1))
}

/// 128-bit mask keeping the 12-bit DC slot of every block `b` with `(block_mask >> b) & 1 == 1`.
pub const fn dc_bitmask(block_mask: u8) -> u128 {
    let mut m = 0u128;
    let slot = (1u128 << DC_BITS) - 1;
    let mut b = 0usize;
    while b < 8 {
        if (block_mask >> b) & 1 == 1 {
            m |= slot << (DC_BITS * b);
        }
        b += 1;
    }
    m
}

/// Linear gate clearing unpublished blocks' 12-bit slots in an MCU's `dc_out` word, cached per
/// `block_mask`.
pub fn dc_mask_gate(block_mask: u8) -> Arc<GateSpec> {
    static CACHE: OnceLock<Mutex<HashMap<u8, Arc<GateSpec>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(g) = cache.lock().unwrap().get(&block_mask) {
        return g.clone();
    }
    let g = Arc::new(bitmask_gate("jpeg.mask_dc", dc_bitmask(block_mask)));
    cache.lock().unwrap().insert(block_mask, g.clone());
    g
}

// ---------------------------------------------------------------------------
// The set of gates, cached
// ---------------------------------------------------------------------------

/// All Boolean gate specs of a circuit for one MCU layout.
#[derive(Clone)]
pub struct JpegGates {
    pub mcu: GateSpec,
    pub tail: GateSpec,
    pub stream: GateSpec,
    pub stream_cols: StreamCols<ValueId>,
    pub stuff: GateSpec,
    pub splice: GateSpec,
    pub redact: GateSpec,
}

impl JpegGates {
    /// Compile every gate; the large MCU circuit in parallel with the rest.
    pub fn build(components: &[usize]) -> Self {
        let trace = flock_core::setup_trace_enabled();
        let (mcu, (tail, ((stream, stream_cols), (stuff, (splice, redact))))) = rayon::join(
            || {
                let t = std::time::Instant::now();
                let g = mcu_gate(components);
                if trace {
                    eprintln!("    [gate-compile] jpeg.mcu: {:.3} s", t.elapsed().as_secs_f64());
                }
                g
            },
            || rayon::join(tail_gate, || rayon::join(stream_gate, || rayon::join(stuff_gate, || rayon::join(splice_gate, redact_gate)))),
        );
        Self { mcu, tail, stream, stream_cols, stuff, splice, redact }
    }

    /// The gates of a layout, compiled once per process.
    pub fn cached(components: &[usize]) -> Arc<Self> {
        static CACHE: OnceLock<Mutex<HashMap<Vec<usize>, Arc<JpegGates>>>> = OnceLock::new();
        let cache = CACHE.get_or_init(Default::default);
        if let Some(g) = cache.lock().unwrap().get(components) {
            return g.clone();
        }
        let g = Arc::new(Self::build(components));
        cache.lock().unwrap().insert(components.to_vec(), g.clone());
        g
    }
}

/// Exact cache key for a lowered [`BooleanGate`], recording every public constant the gate's
/// R1CS depends on. Paired with the row-capacity exponent `nu` in [`lowered`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum GateKey {
    Splice,
    Stuff,
    StuffDri,
    Mcu { components: Vec<usize> },
    McuScan { components: Vec<usize> },
    TokenRow { tables: ScanTables },
    TokenRowDri { tables: ScanTables },
    Restart,
    Tail,
    TailDri,
    Stream,
    Redact,
    MaskDc { block_mask: u8 },
    Dequant { block: usize, edges: bool, table: [u16; 64] },
    /// Dequantization + 4x4 reduced IDCT (`jpeg_idct_4x4`) for half-scale downscale.
    Dequant4x4 { block: usize, table: [u16; 64] },
    /// The requantization of block position `block` from table `src` to table `out`.
    Requant { block: usize, src: [u16; 64], out: [u16; 64] },
    /// The requantization of luma block position `block` with the public tone curve `lut`
    /// applied to its decoded samples.
    ToneRequant { block: usize, src: [u16; 64], out: [u16; 64], lut: [u8; 256] },
    /// Dequantization + 4x4 reduced IDCT of luma block position `block` with the public tone
    /// curve `lut` applied to its 16 half-scale samples.
    ToneDequant4x4 { block: usize, table: [u16; 64], lut: [u8; 256] },
    Pixel,
    PixelEdge,
    /// The pixel stage of a complete 4:2:2 source MCU.
    Pixel422,
    /// The pixel stage of a complete 2x2 group of 4:4:4 source MCUs.
    Pixel444,
    /// The pixel stage of a partial (or odd-width rightmost) 2x2 group of 4:4:4 source MCUs.
    PixelEdge444,
    /// Per-block luma FDCT+quantize gate (optionally with 1-bit `is_dummy` selector).
    FdctY { with_dummy: bool, table: [u16; 64] },
    /// Per-block 4:2:0 chroma FDCT+quantize gate (optionally with 1-bit `has_bottom` selector).
    FdctC { with_bottom_edge: bool, table: [u16; 64] },
    /// Per-block 4:2:2 chroma FDCT+quantize gate (optionally with 1-bit `has_bottom` selector).
    FdctC422 { with_bottom_edge: bool, table: [u16; 64] },
    /// Per-block 4-tile FDCT+quantize gate for half-scale downscale.
    Fdct4Tile { mode: circuits_pixel::resize::FourTileMode, table: [u16; 64] },
    /// Factor-4 scaled IDCT: dequantization + `jpeg_idct_2x2` of four source blocks into one
    /// 4x4 tile (with the tone curve `lut` on luma tiles).
    Dequant2x2Quad { layout: circuits_pixel::resize::QuadLayout, table: [u16; 64], lut: Option<[u8; 256]> },
    /// Factor-8 scaled IDCT: the dequantization range check of one source MCU (block `b` with
    /// table `tables[b]`).
    RangeCheck { tables: Vec<[u16; 64]> },
    /// Factor-8 scaled IDCT: `jpeg_idct_1x1` of the blocks of a 4x4 group of source MCUs with
    /// `nb` blocks each (DC quantization entries `dc_q` of `Y, Cb, Cr`; the tone curve `lut` on
    /// luma samples).
    Dc8Group { nb: usize, dc_q: [u16; 3], lut: Option<[u8; 256]> },
}

impl GateKey {
    fn expected_name(&self) -> String {
        use circuits_pixel::resize::FourTileMode;
        match self {
            Self::Splice => "jpeg.splice".into(),
            Self::Stuff => "jpeg.stuffing".into(),
            Self::StuffDri => "jpeg.stuffing_dri".into(),
            Self::Mcu { .. } => "jpeg.mcu".into(),
            Self::McuScan { .. } => "jpeg.mcu_scan".into(),
            Self::TokenRow { .. } => "jpeg.token".into(),
            Self::TokenRowDri { .. } => "jpeg.token_dri".into(),
            Self::Restart => "jpeg.restart".into(),
            Self::Tail => "entropy.tail".into(),
            Self::TailDri => "jpeg.tail_dri".into(),
            Self::Stream => "jpeg.stream".into(),
            Self::Redact => "jpeg.redact".into(),
            Self::MaskDc { .. } => "jpeg.mask_dc".into(),
            Self::Dequant { block, .. } => format!("jpeg.dq{block}"),
            Self::Dequant4x4 { block, .. } => format!("jpeg.dq4x4_{block}"),
            Self::Requant { block, .. } => format!("jpeg.rq{block}"),
            Self::ToneRequant { block, .. } => format!("jpeg.tq{block}"),
            Self::ToneDequant4x4 { block, .. } => format!("jpeg.dq4x4t_{block}"),
            Self::Pixel => "jpeg.pixel".into(),
            Self::PixelEdge => "jpeg.pixel_edge".into(),
            Self::Pixel422 => "jpeg.pixel_422".into(),
            Self::Pixel444 => "jpeg.pixel_444".into(),
            Self::PixelEdge444 => "jpeg.pixel_444_edge".into(),
            Self::FdctY { with_dummy: false, .. } => "jpeg.fdct_y".into(),
            Self::FdctY { with_dummy: true, .. } => "jpeg.fdct_y_edge".into(),
            Self::FdctC { with_bottom_edge: false, .. } => "jpeg.fdct_c".into(),
            Self::FdctC { with_bottom_edge: true, .. } => "jpeg.fdct_c_edge".into(),
            Self::FdctC422 { with_bottom_edge: false, .. } => "jpeg.fdct_c_422".into(),
            Self::FdctC422 { with_bottom_edge: true, .. } => "jpeg.fdct_c_422_edge".into(),
            Self::Fdct4Tile { mode: FourTileMode::Plain, .. } => "jpeg.fdct_4tile".into(),
            Self::Fdct4Tile { mode: FourTileMode::DummyOnly, .. } => "jpeg.fdct_4tile_dummy".into(),
            Self::Fdct4Tile { mode: FourTileMode::BottomHalfOnly, .. } => "jpeg.fdct_4tile_bottom".into(),
            Self::Fdct4Tile { mode: FourTileMode::Edge { allow_dummy: false }, .. } => {
                "jpeg.fdct_4tile_edge".into()
            }
            Self::Fdct4Tile { mode: FourTileMode::Edge { allow_dummy: true }, .. } => {
                "jpeg.fdct_4tile_edge_dummy".into()
            }
            Self::Dequant2x2Quad { layout, lut, .. } => {
                use circuits_pixel::resize::QuadLayout;
                let l = match layout {
                    QuadLayout::Mcu420 => "mcu420".to_string(),
                    QuadLayout::Pair422 => "pair422".to_string(),
                    QuadLayout::Group { blk } => format!("group{blk}"),
                };
                format!("jpeg.dq2x2_{l}{}", if lut.is_some() { "_tone" } else { "" })
            }
            Self::RangeCheck { tables } => format!("jpeg.dq_range{}", tables.len()),
            Self::Dc8Group { nb, lut, .. } => format!("jpeg.dc8_group{nb}{}", if lut.is_some() { "_tone" } else { "" }),
        }
    }
}

/// Lowered gate artifact cached without retaining the authored [`BooleanCircuit`] AST.
#[derive(Clone)]
pub struct CompiledGate {
    pub gate: BooleanGate,
    pub inputs: Vec<String>,
    pub ports: Vec<Port>,
    pub recv_ports: Vec<Port>,
    pub row_tag_recv_ports: Vec<Port>,
    pub stream_cols: Option<StreamCols<ValueId>>,
}

#[derive(Default)]
struct CompiledGateCache {
    map: HashMap<GateKey, CompiledGate>,
    /// Deterministic LRU queue (`front` = least-recently-used, `back` = most-recently-used)
    /// bounding non-Annex-K `TokenRow` / `TokenRowDri` entries.
    custom_lru: VecDeque<GateKey>,
}

static COMPILED_GATE_CACHE: OnceLock<Mutex<CompiledGateCache>> = OnceLock::new();

/// Maximum number of non-Annex-K `TokenRow` / `TokenRowDri` entries retained in
/// `COMPILED_GATE_CACHE` before deterministically evicting the least-recently-used custom entry
/// (Annex-K and fixed gates stay permanently pinned).
pub const MAX_CUSTOM_TOKEN_GATE_CACHE: usize = 32;

fn is_custom_token_key(key: &GateKey) -> bool {
    match key {
        GateKey::TokenRow { tables } | GateKey::TokenRowDri { tables } => {
            *tables != ScanTables::annex_k()
        }
        _ => false,
    }
}

fn touch_custom_lru(lru: &mut VecDeque<GateKey>, key: &GateKey) {
    if let Some(pos) = lru.iter().position(|k| k == key) {
        lru.remove(pos);
    }
    lru.push_back(key.clone());
}

/// Transient port/column metadata attached during initial compilation of a [`GateKey`].
pub enum GateExtra {
    None,
    Stream(StreamCols<ValueId>),
    McuScan(Vec<LinearPortDesc>),
    TokenBatch {
        send: Vec<LinearPortDesc>,
        recv: Vec<LinearPortDesc>,
    },
    TokenBatchDri {
        send_tok: Vec<LinearPortDesc>,
        recv_scan: Vec<LinearPortDesc>,
        send_align: Vec<LinearPortDesc>,
    },
    Restart {
        tok_send: LinearPortDesc,
        align_recv: LinearPortDesc,
        marker_recv: LinearPortDesc,
    },
    StuffDri {
        byte_send: Vec<LinearPortDesc>,
        rst_send: Vec<LinearPortDesc>,
    },
    TailDri {
        rst_recv: LinearPortDesc,
    },
}

/// Compile, lower, and cache `(BooleanGate, inputs, ports)` once per [`GateKey`], dropping
/// the transient `GateSpec` (`BooleanCircuit` AST) immediately after lowering and rebinding
/// `nu` in `O(1)` via [`BooleanGate::with_nu`]. When `warm_walk` is true, warms the structural
/// [`WalkPlan`] in parallel with CSC matrix transposition (releasing the lowered DAG as well).
pub fn compiled_gate_with(
    key: GateKey,
    nu: usize,
    warm_walk: bool,
    build: impl FnOnce() -> (GateSpec, GateExtra),
) -> CompiledGate {
    let cache = COMPILED_GATE_CACHE.get_or_init(Default::default);
    let cached = {
        let mut guard = cache.lock().unwrap();
        let found = guard.map.get(&key).cloned();
        if found.is_some() && is_custom_token_key(&key) {
            touch_custom_lru(&mut guard.custom_lru, &key);
        }
        found
    };
    let warm_csc = warm_walk || !flock_core::verifier_sparse_lc_enabled();
    if let Some(mut entry) = cached {
        if warm_walk && !entry.gate.has_walk_plan() {
            // Derived dequant gates drop `LoweredCircuit` on creation; re-derive with
            // `warm_walk = true` from the base block if a verifier-only call cached it first.
            if let GateKey::Dequant { block, edges, table } = key {
                let base_block = if !edges { 0 } else { 4 };
                if block != base_block {
                    let base = compile_resize_gate(
                        GateKey::Dequant { block: base_block, edges, table },
                        0,
                        true,
                    );
                    return retarget_compiled_dq(&base, base_block, block, &table, edges, nu, true);
                }
            }
            if let GateKey::Dequant4x4 { block, table } = key
                && block != 0
            {
                let base = compile_resize_gate(GateKey::Dequant4x4 { block: 0, table }, 0, true);
                return retarget_compiled_dq4x4(&base, 0, block, &table, nu, true);
            }
            entry.gate.warm_walk_plan();
        }
        if warm_csc {
            let _ = entry.gate.r1cs().csc_lincheck_circuit();
        }
        entry.gate = entry.gate.with_nu(nu);
        return entry;
    }
    let trace = flock_core::setup_trace_enabled();
    let _ = flock_core::setup_prof::take();
    let t_compile = flock_core::setup_prof::clock();
    let (spec, extra) = build();
    let compile_s = flock_core::setup_prof::clock() - t_compile;
    if trace {
        eprintln!(
            "  [setup] gate-compile {}: +{compile_s:.3} s ({})",
            spec.name,
            flock_core::setup_prof::take_formatted()
        );
    }
    debug_assert_eq!(spec.name, key.expected_name(), "lowered gate spec/key mismatch");
    let t_lower = flock_core::setup_prof::clock();
    let gate0 = spec.gate_unwarmed(0);
    let r1cs_s = flock_core::setup_prof::clock() - t_lower;
    let (csc_s, walk_s) = rayon::join(
        || {
            let t = flock_core::setup_prof::clock();
            if warm_csc {
                let _ = gate0.r1cs().csc_lincheck_circuit();
            }
            flock_core::setup_prof::clock() - t
        },
        || {
            let t = flock_core::setup_prof::clock();
            if warm_walk {
                gate0.warm_walk_plan();
            }
            flock_core::setup_prof::clock() - t
        },
    );
    let lower_s = flock_core::setup_prof::clock() - t_lower;
    if trace {
        eprintln!(
            "  [setup] gate-lower {}: +{lower_s:.3} s (r1cs {r1cs_s:.3} s, csc {csc_s:.3} s, walk {walk_s:.3} s)",
            spec.name
        );
    }
    let mut stream_cols = None;
    let mut row_tag_recv_ports = Vec::new();
    let (ports, recv_ports) = match (&key, extra) {
        (GateKey::Mcu { .. } | GateKey::Tail, _) => (spec.token_ports(&gate0), Vec::new()),
        (GateKey::TailDri, GateExtra::TailDri { rst_recv }) => (
            spec.token_ports(&gate0),
            vec![lin_desc_to_port(&gate0, &rst_recv, identity_bus_coord, monomial(RST_MARKER_TAG))],
        ),
        (GateKey::McuScan { .. }, GateExtra::McuScan(descs)) => (
            descs
                .iter()
                .map(|d| lin_desc_to_port(&gate0, d, scan_bus_coord, monomial(SCAN_TAG)))
                .collect(),
            Vec::new(),
        ),
        (GateKey::TokenRow { .. }, GateExtra::TokenBatch { send, recv }) => (
            send.iter().map(|d| lin_desc_to_port(&gate0, d, tok_bus_coord, F128::ZERO)).collect(),
            recv.iter().map(|d| lin_desc_to_port(&gate0, d, scan_bus_coord, monomial(SCAN_TAG))).collect(),
        ),
        (
            GateKey::TokenRowDri { .. },
            GateExtra::TokenBatchDri { send_tok, recv_scan, send_align },
        ) => {
            let mut sends: Vec<Port> = send_tok
                .iter()
                .map(|d| lin_desc_to_port(&gate0, d, tok_bus_coord, F128::ZERO))
                .collect();
            sends.extend(
                send_align
                    .iter()
                    .map(|d| lin_desc_to_port(&gate0, d, identity_bus_coord, monomial(RST_ALIGN_TAG))),
            );
            let recvs: Vec<Port> = recv_scan
                .iter()
                .map(|d| lin_desc_to_port(&gate0, d, scan_bus_coord, monomial(SCAN_TAG)))
                .collect();
            (sends, recvs)
        }
        (
            GateKey::Restart,
            GateExtra::Restart { tok_send, align_recv, marker_recv },
        ) => {
            row_tag_recv_ports.push(lin_desc_to_port(
                &gate0,
                &marker_recv,
                identity_bus_coord,
                monomial(RST_MARKER_TAG),
            ));
            (
                vec![lin_desc_to_port(&gate0, &tok_send, tok_bus_coord, F128::ZERO)],
                vec![lin_desc_to_port(&gate0, &align_recv, identity_bus_coord, monomial(RST_ALIGN_TAG))],
            )
        }
        (GateKey::Stuff, _) => (stuff_ports(&spec, &gate0), Vec::new()),
        (GateKey::StuffDri, GateExtra::StuffDri { byte_send, rst_send }) => {
            let mut sends: Vec<Port> = byte_send
                .iter()
                .map(|d| lin_desc_to_port(&gate0, d, byte_bus_coord, monomial(BYTE_TAG)))
                .collect();
            sends.extend(
                rst_send
                    .iter()
                    .map(|d| lin_desc_to_port(&gate0, d, identity_bus_coord, monomial(RST_MARKER_TAG))),
            );
            (sends, Vec::new())
        }
        (_, GateExtra::Stream(sc)) => {
            stream_cols = Some(sc);
            (Vec::new(), Vec::new())
        }
        _ => (Vec::new(), Vec::new()),
    };
    let inputs = {
        let s = spec;
        s.inputs
    };
    let base = CompiledGate {
        gate: gate0,
        inputs,
        ports,
        recv_ports,
        row_tag_recv_ports,
        stream_cols,
    };
    let chosen = {
        let mut guard = cache.lock().unwrap();
        let CompiledGateCache { map, custom_lru } = &mut *guard;
        match map.get(&key) {
            Some(existing) if existing.gate.has_walk_plan() || !base.gate.has_walk_plan() => {
                let out_cg = existing.clone();
                if is_custom_token_key(&key) {
                    touch_custom_lru(custom_lru, &key);
                }
                out_cg
            }
            Some(_) => {
                if is_custom_token_key(&key) {
                    touch_custom_lru(custom_lru, &key);
                }
                map.insert(key, base.clone());
                base
            }
            None => {
                if is_custom_token_key(&key) {
                    while custom_lru.len() >= MAX_CUSTOM_TOKEN_GATE_CACHE {
                        if let Some(oldest) = custom_lru.pop_front() {
                            map.remove(&oldest);
                        }
                    }
                    custom_lru.push_back(key.clone());
                }
                map.insert(key, base.clone());
                base
            }
        }
    };
    let mut out = chosen;
    out.gate = out.gate.with_nu(nu);
    out
}

/// Derive dequant+IDCT gate `block` (`1..4`, or `5` when `Cb`/`Cr` share `table`)
/// from an already-compiled `base` (`block = 0` or `4`) by retargeting the 12-bit
/// DC field inside `in_6`, caching the result in `COMPILED_GATE_CACHE`.
pub fn retarget_compiled_dq(
    base: &CompiledGate,
    base_block: usize,
    block: usize,
    table: &[u16; 64],
    edges: bool,
    nu: usize,
    warm_walk: bool,
) -> CompiledGate {
    use circuits_pixel::resize as rz;
    let key = GateKey::Dequant {
        block,
        edges,
        table: *table,
    };
    let cache = COMPILED_GATE_CACHE.get_or_init(Default::default);
    if let Some(mut entry) = cache.lock().unwrap().map.get(&key).cloned()
        && (!warm_walk || entry.gate.has_walk_plan()) {
            if warm_walk || !flock_core::verifier_sparse_lc_enabled() {
                let _ = entry.gate.r1cs().csc_lincheck_circuit();
            }
            entry.gate = entry.gate.with_nu(nu);
            return entry;
        }
    if warm_walk && !base.gate.has_walk_plan() {
        base.gate.warm_walk_plan();
    }
    let trace = flock_core::setup_trace_enabled();
    let t_retarget = std::time::Instant::now();
    let q = *table;
    let name = format!("jpeg.dq{block}");
    let gate0 = base
        .gate
        .retarget_input_word_bits(&name, 6, 12 * base_block, 12 * block, 12, 0, warm_walk)
        .with_native(move |inp, out| {
            let o = rz::dequant_idct_native(&words_of(inp), &q, block, edges)
                .unwrap_or_else(|e| panic!("dequant: {e}"));
            out.extend(o.into_iter().map(f128));
        });
    if trace {
        eprintln!(
            "  [setup] gate-retarget {name}: +{:.3} s",
            t_retarget.elapsed().as_secs_f64()
        );
    }
    let cg = CompiledGate {
        gate: gate0,
        inputs: base.inputs.clone(),
        ports: Vec::new(),
        recv_ports: Vec::new(),
        row_tag_recv_ports: Vec::new(),
        stream_cols: None,
    };
    let mut out = cg.clone();
    out.gate = out.gate.with_nu(nu);
    {
        let mut guard = cache.lock().unwrap();
        let keep_existing = guard
            .map
            .get(&key)
            .is_some_and(|e| e.gate.has_walk_plan() && !cg.gate.has_walk_plan());
        if !keep_existing {
            guard.map.insert(key, cg);
        }
    }
    out
}

/// Derive half-scale dequant+4x4-IDCT gate `block` from an already-compiled `base` (`base_block`)
/// sharing the same quantization table by retargeting the 12-bit DC slice inside `in_6`.
pub fn retarget_compiled_dq4x4(
    base: &CompiledGate,
    base_block: usize,
    block: usize,
    table: &[u16; 64],
    nu: usize,
    warm_walk: bool,
) -> CompiledGate {
    use circuits_pixel::resize as rz;
    let key = GateKey::Dequant4x4 { block, table: *table };
    let cache = COMPILED_GATE_CACHE.get_or_init(Default::default);
    if let Some(mut entry) = cache.lock().unwrap().map.get(&key).cloned()
        && (!warm_walk || entry.gate.has_walk_plan())
    {
        if warm_walk || !flock_core::verifier_sparse_lc_enabled() {
            let _ = entry.gate.r1cs().csc_lincheck_circuit();
        }
        entry.gate = entry.gate.with_nu(nu);
        return entry;
    }
    if warm_walk && !base.gate.has_walk_plan() {
        base.gate.warm_walk_plan();
    }
    let trace = flock_core::setup_trace_enabled();
    let t_retarget = std::time::Instant::now();
    let q = *table;
    let name = format!("jpeg.dq4x4_{block}");
    let gate0 = base
        .gate
        .retarget_input_word_bits(&name, 6, 12 * base_block, 12 * block, 12, 0, warm_walk)
        .with_native(move |inp, out| {
            let o = rz::dequant_idct_4x4_native(&words_of(inp), &q, block)
                .unwrap_or_else(|e| panic!("dequant4x4: {e}"));
            out.push(f128(o));
        });
    if trace {
        eprintln!(
            "  [setup] gate-retarget {name}: +{:.3} s",
            t_retarget.elapsed().as_secs_f64()
        );
    }
    let cg = CompiledGate {
        gate: gate0,
        inputs: base.inputs.clone(),
        ports: Vec::new(),
        recv_ports: Vec::new(),
        row_tag_recv_ports: Vec::new(),
        stream_cols: None,
    };
    let mut out = cg.clone();
    out.gate = out.gate.with_nu(nu);
    {
        let mut guard = cache.lock().unwrap();
        let keep_existing = guard
            .map
            .get(&key)
            .is_some_and(|e| e.gate.has_walk_plan() && !cg.gate.has_walk_plan());
        if !keep_existing {
            guard.map.insert(key, cg);
        }
    }
    out
}

/// `spec.gate(nu)`, lowered once per process for each `key` and specialized to
/// `nu` in `O(1)` via [`BooleanGate::with_nu`].
pub fn lowered(spec: &GateSpec, key: GateKey, nu: usize) -> BooleanGate {
    lowered_for(spec, key, nu, true)
}

/// [`lowered`], warming the structural [`WalkPlan`] only when `warm_walk` is
/// true (prover setups warm it in parallel with CSC matrix transposition;
/// verifier-only setups skip [`WalkPlan`] compilation completely).
pub fn lowered_for(spec: &GateSpec, key: GateKey, nu: usize, warm_walk: bool) -> BooleanGate {
    debug_assert_eq!(spec.name, key.expected_name(), "lowered gate spec/key mismatch");
    if let GateKey::Dequant { block, edges: false, table } = key
        && block != 0
    {
        let base_key = GateKey::Dequant {
            block: 0,
            edges: false,
            table,
        };
        let mut base_spec = spec.clone();
        base_spec.name = "jpeg.dq0".into();
        let base_cg = compiled_gate_with(base_key, 0, warm_walk, || (base_spec, GateExtra::None));
        return retarget_compiled_dq(&base_cg, 0, block, &table, false, nu, warm_walk).gate;
    }
    compiled_gate_with(key, nu, warm_walk, || (spec.clone(), GateExtra::None)).gate
}

// ---------------------------------------------------------------------------
// The downscale edit's pixel stage
// ---------------------------------------------------------------------------

fn words_of(inp: &[F128]) -> Vec<u128> {
    inp.iter().map(|&w| u128_of(w)).collect()
}

fn word_spec(name: &str, c: circuits_pixel::resize::WordCircuit) -> GateSpec {
    let outs: Vec<&str> = c.outputs.iter().map(String::as_str).collect();
    let spec = GateSpec::from_circuit(name, c.circuit, &outs);
    debug_assert_eq!(spec.inputs, c.inputs);
    spec
}

/// `cell.get_or_init(init)` without holding the cell while `init` runs. The initializers
/// here compile circuits with rayon; a rayon worker that waits inside an initializer can
/// steal a job that waits on the same cell, which deadlocks. Racing callers build the same
/// value and the first one stored wins.
fn init_once<T>(cell: &OnceLock<T>, init: impl FnOnce() -> T) -> &T {
    if let Some(v) = cell.get() {
        return v;
    }
    let v = init();
    let _ = cell.set(v);
    cell.get().expect("set above")
}

/// The file-independent gate of the downscale: one source MCU's upsampling, colour conversion
/// and box filter, compiled once per process.
pub fn pixel_gate() -> GateSpec {
    static CACHE: OnceLock<GateSpec> = OnceLock::new();
    init_once(&CACHE, || {
        let native: Native = Arc::new(|inp: &[F128], out: &mut Vec<F128>| {
            out.extend(circuits_pixel::resize::pixel_native(&words_of(inp)).into_iter().map(f128));
        });
        word_spec("jpeg.pixel", circuits_pixel::resize::pixel_gate()).with_native(native)
    })
    .clone()
}

/// File-independent partial-source-MCU gate: border-clamped chroma upsampling, colour conversion
/// and masked 2x2 box filter, compiled once on demand per process.
pub fn pixel_edge_gate() -> GateSpec {
    static CACHE: OnceLock<GateSpec> = OnceLock::new();
    init_once(&CACHE, || {
        let native: Native = Arc::new(|inp: &[F128], out: &mut Vec<F128>| {
            let o = circuits_pixel::resize::pixel_edge_native(&words_of(inp))
                .unwrap_or_else(|e| panic!("pixel-edge: {e}"));
            out.extend(o.into_iter().map(f128));
        });
        word_spec("jpeg.pixel_edge", circuits_pixel::resize::pixel_edge_gate()).with_native(native)
    })
    .clone()
}

/// The downscale edit's gate specs for one file's quantization tables (`Y, Cb, Cr`, zig-zag):
/// `dq[b]` for block position `b` of a 4:2:0 MCU (luma tables for 0..4, edge words for the
/// chroma blocks 4 and 5), the pixel gate, and the per-block luma and chroma FDCT+quantize gates.
pub struct ResizeGates {
    pub dq: Vec<GateSpec>,
    pub pixel: GateSpec,
    pub fdct_y: GateSpec,
    pub fdct_cb: GateSpec,
    pub fdct_cr: GateSpec,
    tables: [[u16; 64]; 3],
    with_dummy: bool,
    with_bottom_edge: bool,
}

impl ResizeGates {
    pub fn build(tables: &[[u16; 64]; 3]) -> Self {
        Self::build_with_edges(tables, false, false)
    }

    pub fn build_with_edges(
        tables: &[[u16; 64]; 3],
        with_dummy: bool,
        with_bottom_edge: bool,
    ) -> Self {
        use circuits_pixel::resize as rz;
        let trace = flock_core::setup_trace_enabled();
        let tables = *tables;
        let same_chroma = tables[1] == tables[2];

        let make_dq_native = |q: [u16; 64], b: usize, edges: bool| -> Native {
            Arc::new(move |inp: &[F128], out: &mut Vec<F128>| {
                let o = rz::dequant_idct_native(&words_of(inp), &q, b, edges)
                    .unwrap_or_else(|e| panic!("dequant: {e}"));
                out.extend(o.into_iter().map(f128));
            })
        };
        let make_fdct_c = |q: [u16; 64]| -> GateSpec {
            let name = if with_bottom_edge { "jpeg.fdct_c_edge" } else { "jpeg.fdct_c" };
            let native: Native = Arc::new(move |inp: &[F128], _out: &mut Vec<F128>| {
                rz::fdct_quant_c_native(&words_of(inp), &q, with_bottom_edge)
                    .unwrap_or_else(|e| panic!("fdct-c: {e}"));
            });
            word_spec(name, rz::fdct_quant_c_gate(&q, with_bottom_edge)).with_native(native)
        };

        let (((dq0, (dq4, dq5_opt)), pixel), (fdct_y, (fdct_cb, fdct_cr_opt))) = rayon::join(
            || {
                rayon::join(
                    || {
                        rayon::join(
                            || {
                                let t = std::time::Instant::now();
                                let q = tables[0];
                                let spec = word_spec("jpeg.dq0", rz::dequant_idct_gate(&q, 0, false))
                                    .with_native(make_dq_native(q, 0, false));
                                if trace {
                                    eprintln!("    [gate-compile] jpeg.dq0 (shared y0..y3): {:.3} s", t.elapsed().as_secs_f64());
                                }
                                spec
                            },
                            || {
                                rayon::join(
                                    || {
                                        let t = std::time::Instant::now();
                                        let q = tables[1];
                                        let spec = word_spec("jpeg.dq4", rz::dequant_idct_gate(&q, 4, true))
                                            .with_native(make_dq_native(q, 4, true));
                                        if trace {
                                            eprintln!("    [gate-compile] jpeg.dq4: {:.3} s", t.elapsed().as_secs_f64());
                                        }
                                        spec
                                    },
                                    || {
                                        (!same_chroma).then(|| {
                                            let t = std::time::Instant::now();
                                            let q = tables[2];
                                            let spec = word_spec("jpeg.dq5", rz::dequant_idct_gate(&q, 5, true))
                                                .with_native(make_dq_native(q, 5, true));
                                            if trace {
                                                eprintln!("    [gate-compile] jpeg.dq5: {:.3} s", t.elapsed().as_secs_f64());
                                            }
                                            spec
                                        })
                                    },
                                )
                            },
                        )
                    },
                    || {
                        let t = std::time::Instant::now();
                        let g = pixel_gate();
                        if trace {
                            eprintln!("    [gate-compile] jpeg.pixel: {:.3} s", t.elapsed().as_secs_f64());
                        }
                        g
                    },
                )
            },
            || {
                rayon::join(
                    || {
                        let t = std::time::Instant::now();
                        let q = tables[0];
                        let name = if with_dummy { "jpeg.fdct_y_edge" } else { "jpeg.fdct_y" };
                        let native: Native = Arc::new(move |inp: &[F128], _out: &mut Vec<F128>| {
                            rz::fdct_quant_y_native(&words_of(inp), &q, with_dummy)
                                .unwrap_or_else(|e| panic!("fdct-y: {e}"));
                        });
                        let g = word_spec(name, rz::fdct_quant_y_gate(&q, with_dummy)).with_native(native);
                        if trace {
                            eprintln!("    [gate-compile] {name}: {:.3} s", t.elapsed().as_secs_f64());
                        }
                        g
                    },
                    || {
                        rayon::join(
                            || {
                                let t = std::time::Instant::now();
                                let g = make_fdct_c(tables[1]);
                                if trace {
                                    eprintln!("    [gate-compile] {}: {:.3} s", g.name, t.elapsed().as_secs_f64());
                                }
                                g
                            },
                            || (!same_chroma).then(|| make_fdct_c(tables[2])),
                        )
                    },
                )
            },
        );

        let mut dq = Vec::with_capacity(6);
        dq.push(dq0.clone());
        for b in 1..4 {
            let mut derived = dq0.clone();
            derived.name = format!("jpeg.dq{b}");
            derived = derived.with_native(make_dq_native(tables[0], b, false));
            dq.push(derived);
        }
        dq.push(dq4.clone());
        let dq5 = match dq5_opt {
            Some(spec) => spec,
            None => {
                let mut derived = dq4;
                derived.name = "jpeg.dq5".into();
                derived.with_native(make_dq_native(tables[2], 5, true))
            }
        };
        dq.push(dq5);
        let fdct_cr = fdct_cr_opt.unwrap_or_else(|| fdct_cb.clone());

        Self { dq, pixel, fdct_y, fdct_cb, fdct_cr, tables, with_dummy, with_bottom_edge }
    }

    /// Whether chroma block 5 (`Cr`) shares block 4 (`Cb`)'s quantization table.
    pub fn same_chroma_table(&self) -> bool {
        self.tables[1] == self.tables[2]
    }

    /// Derive lowered dequant+IDCT gate `block` (`1..4`, or `5` when chroma tables
    /// match) from an already-lowered `base_gate` (`block = 0` or `4`) by shifting
    /// the 12-bit DC field inside `in_6`.
    pub fn retarget_dq(
        &self,
        base_gate: &BooleanGate,
        base_block: usize,
        block: usize,
        nu: usize,
        warm_walk: bool,
    ) -> BooleanGate {
        let base_cg = CompiledGate {
            gate: base_gate.clone(),
            inputs: self.dq[base_block].inputs.clone(),
            ports: Vec::new(),
            recv_ports: Vec::new(),
            row_tag_recv_ports: Vec::new(),
            stream_cols: None,
        };
        let table = self.tables[[0, 0, 0, 0, 1, 2][block]];
        retarget_compiled_dq(&base_cg, base_block, block, &table, block >= 4, nu, warm_walk).gate
    }

    /// The exact `[Y, Cb, Cr]` zig-zag quantization tables baked into these gates.
    pub fn tables(&self) -> &[[u16; 64]; 3] {
        &self.tables
    }

    /// Exact lowering cache key for dequantization+IDCT block position `block` (`0..6`).
    pub fn dq_key(&self, block: usize) -> GateKey {
        GateKey::Dequant {
            block,
            edges: block >= 4,
            table: self.tables[[0, 0, 0, 0, 1, 2][block]],
        }
    }

    /// Exact lowering cache key for the luma FDCT+quantize gate.
    pub fn fdct_y_key(&self) -> GateKey {
        GateKey::FdctY { with_dummy: self.with_dummy, table: self.tables[0] }
    }

    /// Exact lowering cache key for chroma component `c` (`0 = Cb`, `1 = Cr`).
    pub fn fdct_c_key(&self, comp: usize) -> GateKey {
        GateKey::FdctC { with_bottom_edge: self.with_bottom_edge, table: self.tables[1 + comp] }
    }

    /// The gates of one set of tables, compiled once per process.
    pub fn cached(tables: &[[u16; 64]; 3]) -> Arc<Self> {
        Self::cached_with_edges(tables, false, false)
    }

    /// [`Self::cached`] with explicit `(with_dummy, with_bottom_edge)` flags.
    pub fn cached_with_edges(
        tables: &[[u16; 64]; 3],
        with_dummy: bool,
        with_bottom_edge: bool,
    ) -> Arc<Self> {
        type Key = ([[u16; 64]; 3], bool, bool);
        static CACHE: OnceLock<Mutex<HashMap<Key, Arc<ResizeGates>>>> = OnceLock::new();
        let cache = CACHE.get_or_init(Default::default);
        let key = (*tables, with_dummy, with_bottom_edge);
        if let Some(g) = cache.lock().unwrap().get(&key).cloned() {
            return g;
        }
        let g = Arc::new(Self::build_with_edges(tables, with_dummy, with_bottom_edge));
        cache.lock().unwrap().insert(key, g.clone());
        g
    }
}

/// Compile and lower a single resize gate directly from quantization tables without keeping
/// `ResizeGates`'s full set of `GateSpec` ASTs resident.
pub fn compile_resize_gate(key: GateKey, nu: usize, warm_walk: bool) -> CompiledGate {
    use circuits_pixel::resize as rz;
    if let GateKey::Dequant { block, edges: false, table } = key
        && block != 0
    {
        let base = compile_resize_gate(
            GateKey::Dequant { block: 0, edges: false, table },
            0,
            warm_walk,
        );
        return retarget_compiled_dq(&base, 0, block, &table, false, nu, warm_walk);
    }
    if let GateKey::Dequant4x4 { block, table } = key
        && block != 0
    {
        let base = compile_resize_gate(GateKey::Dequant4x4 { block: 0, table }, 0, warm_walk);
        return retarget_compiled_dq4x4(&base, 0, block, &table, nu, warm_walk);
    }
    compiled_gate_with(key.clone(), nu, warm_walk, || {
        let spec = match key {
            GateKey::Dequant { block, edges, table } => {
                let native: Native = Arc::new(move |inp: &[F128], out: &mut Vec<F128>| {
                    let o = rz::dequant_idct_native(&words_of(inp), &table, block, edges)
                        .unwrap_or_else(|e| panic!("dequant: {e}"));
                    out.extend(o.into_iter().map(f128));
                });
                word_spec(&format!("jpeg.dq{block}"), rz::dequant_idct_gate(&table, block, edges))
                    .with_native(native)
            }
            GateKey::Dequant4x4 { block, table } => {
                let native: Native = Arc::new(move |inp: &[F128], out: &mut Vec<F128>| {
                    let o = rz::dequant_idct_4x4_native(&words_of(inp), &table, block)
                        .unwrap_or_else(|e| panic!("dequant4x4: {e}"));
                    out.push(f128(o));
                });
                word_spec(&format!("jpeg.dq4x4_{block}"), rz::dequant_idct_4x4_gate(&table, block))
                    .with_native(native)
            }
            GateKey::Requant { block, src, out } => {
                let native: Native = Arc::new(move |inp: &[F128], _out: &mut Vec<F128>| {
                    rz::requant_native(&words_of(inp), &src, &out, block)
                        .unwrap_or_else(|e| panic!("requant: {e}"));
                });
                word_spec(&format!("jpeg.rq{block}"), rz::requant_gate(&src, &out, block)).with_native(native)
            }
            GateKey::ToneRequant { block, src, out, lut } => {
                let native: Native = Arc::new(move |inp: &[F128], _out: &mut Vec<F128>| {
                    rz::tone_requant_native(&words_of(inp), &src, &out, block, &lut)
                        .unwrap_or_else(|e| panic!("tone requant: {e}"));
                });
                word_spec(&format!("jpeg.tq{block}"), rz::tone_requant_gate(&src, &out, block, &lut)).with_native(native)
            }
            GateKey::ToneDequant4x4 { block, table, lut } => {
                let native: Native = Arc::new(move |inp: &[F128], out: &mut Vec<F128>| {
                    let o = rz::dequant_idct_4x4_tone_native(&words_of(inp), &table, block, &lut)
                        .unwrap_or_else(|e| panic!("tone dequant4x4: {e}"));
                    out.push(f128(o));
                });
                word_spec(&format!("jpeg.dq4x4t_{block}"), rz::dequant_idct_4x4_tone_gate(&table, block, &lut))
                    .with_native(native)
            }
            GateKey::Pixel => {
                let native: Native = Arc::new(|inp: &[F128], out: &mut Vec<F128>| {
                    out.extend(rz::pixel_native(&words_of(inp)).into_iter().map(f128));
                });
                word_spec("jpeg.pixel", rz::pixel_gate()).with_native(native)
            }
            GateKey::PixelEdge => {
                let native: Native = Arc::new(|inp: &[F128], out: &mut Vec<F128>| {
                    let o = rz::pixel_edge_native(&words_of(inp))
                        .unwrap_or_else(|e| panic!("pixel-edge: {e}"));
                    out.extend(o.into_iter().map(f128));
                });
                word_spec("jpeg.pixel_edge", rz::pixel_edge_gate()).with_native(native)
            }
            GateKey::Pixel422 => {
                let native: Native = Arc::new(|inp: &[F128], out: &mut Vec<F128>| {
                    out.extend(rz::pixel_422_native(&words_of(inp)).into_iter().map(f128));
                });
                word_spec("jpeg.pixel_422", rz::pixel_422_gate()).with_native(native)
            }
            GateKey::Pixel444 => {
                let native: Native = Arc::new(|inp: &[F128], out: &mut Vec<F128>| {
                    out.extend(rz::pixel_444_native(&words_of(inp)).into_iter().map(f128));
                });
                word_spec("jpeg.pixel_444", rz::pixel_444_gate()).with_native(native)
            }
            GateKey::PixelEdge444 => {
                let native: Native = Arc::new(|inp: &[F128], out: &mut Vec<F128>| {
                    let o = rz::pixel_444_edge_native(&words_of(inp))
                        .unwrap_or_else(|e| panic!("pixel-444-edge: {e}"));
                    out.extend(o.into_iter().map(f128));
                });
                word_spec("jpeg.pixel_444_edge", rz::pixel_444_edge_gate()).with_native(native)
            }
            GateKey::FdctY { with_dummy, table } => {
                let name = if with_dummy { "jpeg.fdct_y_edge" } else { "jpeg.fdct_y" };
                let native: Native = Arc::new(move |inp: &[F128], _out: &mut Vec<F128>| {
                    rz::fdct_quant_y_native(&words_of(inp), &table, with_dummy)
                        .unwrap_or_else(|e| panic!("fdct-y: {e}"));
                });
                word_spec(name, rz::fdct_quant_y_gate(&table, with_dummy)).with_native(native)
            }
            GateKey::FdctC { with_bottom_edge, table } => {
                let name = if with_bottom_edge { "jpeg.fdct_c_edge" } else { "jpeg.fdct_c" };
                let native: Native = Arc::new(move |inp: &[F128], _out: &mut Vec<F128>| {
                    rz::fdct_quant_c_native(&words_of(inp), &table, with_bottom_edge)
                        .unwrap_or_else(|e| panic!("fdct-c: {e}"));
                });
                word_spec(name, rz::fdct_quant_c_gate(&table, with_bottom_edge)).with_native(native)
            }
            GateKey::FdctC422 { with_bottom_edge, table } => {
                let name = if with_bottom_edge { "jpeg.fdct_c_422_edge" } else { "jpeg.fdct_c_422" };
                let native: Native = Arc::new(move |inp: &[F128], _out: &mut Vec<F128>| {
                    rz::fdct_quant_c_422_native(&words_of(inp), &table, with_bottom_edge)
                        .unwrap_or_else(|e| panic!("fdct-c-422: {e}"));
                });
                word_spec(name, rz::fdct_quant_c_422_gate(&table, with_bottom_edge)).with_native(native)
            }
            GateKey::Fdct4Tile { mode, table } => {
                let name = GateKey::Fdct4Tile { mode, table }.expected_name();
                let native: Native = Arc::new(move |inp: &[F128], _out: &mut Vec<F128>| {
                    rz::fdct_quant_4tile_native(&words_of(inp), &table, mode)
                        .unwrap_or_else(|e| panic!("fdct-4tile: {e}"));
                });
                word_spec(&name, rz::fdct_quant_4tile_gate(&table, mode)).with_native(native)
            }
            GateKey::Dequant2x2Quad { layout, table, lut } => {
                let name = GateKey::Dequant2x2Quad { layout, table, lut }.expected_name();
                let native: Native = Arc::new(move |inp: &[F128], out: &mut Vec<F128>| {
                    let o = rz::dequant_idct_2x2_quad_native(&words_of(inp), &table, layout, lut.as_ref())
                        .unwrap_or_else(|e| panic!("dequant2x2: {e}"));
                    out.push(f128(o));
                });
                word_spec(&name, rz::dequant_idct_2x2_quad_gate(&table, layout, lut.as_ref())).with_native(native)
            }
            GateKey::RangeCheck { tables } => {
                let name = GateKey::RangeCheck { tables: tables.clone() }.expected_name();
                let t = tables.clone();
                let native: Native = Arc::new(move |inp: &[F128], _out: &mut Vec<F128>| {
                    rz::range_check_native(&words_of(inp), &t).unwrap_or_else(|e| panic!("range check: {e}"));
                });
                word_spec(&name, rz::range_check_gate(&tables)).with_native(native)
            }
            GateKey::Dc8Group { nb, dc_q, lut } => {
                let name = GateKey::Dc8Group { nb, dc_q, lut }.expected_name();
                let native: Native = Arc::new(move |inp: &[F128], out: &mut Vec<F128>| {
                    out.extend(rz::dc8_group_native(&words_of(inp), nb, dc_q, lut.as_ref()).into_iter().map(f128));
                });
                word_spec(&name, rz::dc8_group_gate(nb, dc_q, lut.as_ref())).with_native(native)
            }
            other => panic!("not a resize GateKey: {other:?}"),
        };
        (spec, GateExtra::None)
    })
}

/// Compile and lower a single non-resize JPEG gate directly without retaining `GateSpec` ASTs.
pub fn compile_jpeg_gate(key: GateKey, nu: usize, warm_walk: bool) -> CompiledGate {
    compiled_gate_with(key.clone(), nu, warm_walk, || match key {
        GateKey::Mcu { components } => (mcu_gate(&components), GateExtra::None),
        GateKey::McuScan { components } => {
            let (spec, descs) = mcu_scan_gate(&components);
            (spec, GateExtra::McuScan(descs))
        }
        GateKey::TokenRow { tables } => {
            let (spec, send, recv) = token_batch_gate(tables);
            (spec, GateExtra::TokenBatch { send, recv })
        }
        GateKey::TokenRowDri { tables } => {
            let (spec, send_tok, recv_scan, send_align) = token_batch_dri_gate(tables);
            (spec, GateExtra::TokenBatchDri { send_tok, recv_scan, send_align })
        }
        GateKey::Restart => {
            let (spec, tok_send, align_recv, marker_recv) = restart_gate();
            (spec, GateExtra::Restart { tok_send, align_recv, marker_recv })
        }
        GateKey::Tail => (tail_gate(), GateExtra::None),
        GateKey::TailDri => {
            let (spec, rst_recv) = tail_dri_gate();
            (spec, GateExtra::TailDri { rst_recv })
        }
        GateKey::Stream => {
            let (spec, cols) = stream_gate();
            (spec, GateExtra::Stream(cols))
        }
        GateKey::Stuff => (stuff_gate(), GateExtra::None),
        GateKey::StuffDri => {
            let (spec, byte_send, rst_send) = stuff_dri_gate();
            (spec, GateExtra::StuffDri { byte_send, rst_send })
        }
        GateKey::Splice => (splice_gate(), GateExtra::None),
        GateKey::Redact => (redact_gate(), GateExtra::None),
        GateKey::MaskDc { block_mask } => {
            (bitmask_gate("jpeg.mask_dc", dc_bitmask(block_mask)), GateExtra::None)
        }
        other => panic!("not a base JPEG GateKey: {other:?}"),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn fnv1a_64_tables(tables: &[[u16; 64]; 3]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in tables.iter().flatten() {
            h = (h ^ *v as u64).wrapping_mul(0x100_0000_01b3);
        }
        h
    }

    /// Two valid 8-bit quantization table sets that collide under 64-bit FNV-1a.
    fn fnv1a_colliding_tables() -> ([[u16; 64]; 3], [[u16; 64]; 3]) {
        const P1: [u16; 9] = [37, 132, 76, 1, 35, 199, 53, 1, 179];
        const P2: [u16; 9] = [37, 1, 66, 118, 79, 1, 209, 215, 163];
        let mut t1 = [[16u16; 64], [17u16; 64], [17u16; 64]];
        let mut t2 = [[16u16; 64], [17u16; 64], [17u16; 64]];
        t1[0][..9].copy_from_slice(&P1);
        t2[0][..9].copy_from_slice(&P2);
        assert_ne!(t1, t2);
        assert_eq!(fnv1a_64_tables(&t1), fnv1a_64_tables(&t2));
        (t1, t2)
    }

    #[test]
    fn gate_key_property_perturbations_and_random_pairs() {
        let mut state = 0x5eed_cafe_1234_5678u64;
        let mut next = || -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut rand_tables = || -> [[u16; 64]; 3] {
            std::array::from_fn(|_| std::array::from_fn(|_| (next() % 255 + 1) as u16))
        };

        // 1. Random distinct table pairs produce distinct cache keys for every FDCT+quant gate.
        for _ in 0..500 {
            let t1 = rand_tables();
            let t2 = rand_tables();
            if t1[0] != t2[0] {
                for with_dummy in [false, true] {
                    assert_ne!(
                        (GateKey::FdctY { with_dummy, table: t1[0] }, 7usize),
                        (GateKey::FdctY { with_dummy, table: t2[0] }, 7usize),
                    );
                }
            }
            if t1[1] != t2[1] {
                for with_bottom_edge in [false, true] {
                    assert_ne!(
                        (GateKey::FdctC { with_bottom_edge, table: t1[1] }, 7usize),
                        (GateKey::FdctC { with_bottom_edge, table: t2[1] }, 7usize),
                    );
                    assert_ne!(
                        (GateKey::FdctC422 { with_bottom_edge, table: t1[1] }, 7usize),
                        (GateKey::FdctC422 { with_bottom_edge, table: t2[1] }, 7usize),
                    );
                }
            }
        }

        // 2. Every single-entry perturbation across all 192 entries changes the FDCT+quant key
        //    and the affected Dequant block key(s).
        let base = rand_tables();
        for c in 0..3 {
            for z in 0..64 {
                let mut pert = base;
                pert[c][z] = if pert[c][z] == 255 { 1 } else { pert[c][z] + 1 };
                if c == 0 {
                    for with_dummy in [false, true] {
                        assert_ne!(
                            GateKey::FdctY { with_dummy, table: base[0] },
                            GateKey::FdctY { with_dummy, table: pert[0] },
                            "fdct-y key unchanged after perturbing ({c},{z})"
                        );
                    }
                } else {
                    for with_bottom_edge in [false, true] {
                        assert_ne!(
                            GateKey::FdctC { with_bottom_edge, table: base[c] },
                            GateKey::FdctC { with_bottom_edge, table: pert[c] },
                            "fdct-c key unchanged after perturbing ({c},{z})"
                        );
                        assert_ne!(
                            GateKey::FdctC422 { with_bottom_edge, table: base[c] },
                            GateKey::FdctC422 { with_bottom_edge, table: pert[c] },
                            "fdct-c-422 key unchanged after perturbing ({c},{z})"
                        );
                    }
                }
                let blk = [0usize, 4, 5][c];
                assert_ne!(
                    GateKey::Dequant { block: blk, edges: blk >= 4, table: base[c] },
                    GateKey::Dequant { block: blk, edges: blk >= 4, table: pert[c] },
                    "dequant key unchanged after perturbing ({c},{z})"
                );
            }
        }

        // 3. Every other defining constant (edge flag, block index, edges flag, component layout,
        //    DC mask, fixed variant, row-capacity exponent nu) yields pairwise distinct keys.
        let mut distinct: HashSet<(GateKey, usize)> = HashSet::new();
        let insert = |set: &mut HashSet<(GateKey, usize)>, k: (GateKey, usize)| {
            assert!(set.insert(k.clone()), "duplicate cache key: {k:?}");
        };
        for nu in [7usize, 8, 9, 12] {
            for fixed in [
                GateKey::Splice,
                GateKey::Stuff,
                GateKey::StuffDri,
                GateKey::TokenRow { tables: ScanTables::annex_k() },
                GateKey::TokenRowDri { tables: ScanTables::annex_k() },
                GateKey::Restart,
                GateKey::Tail,
                GateKey::TailDri,
                GateKey::Stream,
                GateKey::Redact,
                GateKey::Pixel,
                GateKey::PixelEdge,
                GateKey::Pixel422,
                GateKey::Pixel444,
                GateKey::PixelEdge444,
            ] {
                insert(&mut distinct, (fixed, nu));
            }
            for comps in [vec![0, 0, 0, 0, 1, 2], vec![0, 0, 1, 2], vec![0, 1, 2], vec![0, 1, 2, 0]] {
                insert(&mut distinct, (GateKey::Mcu { components: comps.clone() }, nu));
                insert(&mut distinct, (GateKey::McuScan { components: comps }, nu));
            }
            for mask in 0u8..=255 {
                insert(&mut distinct, (GateKey::MaskDc { block_mask: mask }, nu));
            }
            for block in 0..6 {
                for edges in [false, true] {
                    insert(&mut distinct, (GateKey::Dequant { block, edges, table: base[0] }, nu));
                }
                insert(&mut distinct, (GateKey::Dequant4x4 { block, table: base[0] }, nu));
            }
            for flag in [false, true] {
                insert(&mut distinct, (GateKey::FdctY { with_dummy: flag, table: base[0] }, nu));
                insert(&mut distinct, (GateKey::FdctC { with_bottom_edge: flag, table: base[1] }, nu));
                insert(&mut distinct, (GateKey::FdctC422 { with_bottom_edge: flag, table: base[1] }, nu));
            }
            for mode in [
                circuits_pixel::resize::FourTileMode::Plain,
                circuits_pixel::resize::FourTileMode::DummyOnly,
                circuits_pixel::resize::FourTileMode::BottomHalfOnly,
                circuits_pixel::resize::FourTileMode::Edge { allow_dummy: false },
                circuits_pixel::resize::FourTileMode::Edge { allow_dummy: true },
            ] {
                insert(&mut distinct, (GateKey::Fdct4Tile { mode, table: base[0] }, nu));
            }
            use circuits_pixel::resize::QuadLayout;
            for layout in [QuadLayout::Mcu420, QuadLayout::Pair422, QuadLayout::Group { blk: 0 }, QuadLayout::Group { blk: 4 }] {
                for lut in [None, Some([7u8; 256])] {
                    insert(&mut distinct, (GateKey::Dequant2x2Quad { layout, table: base[0], lut }, nu));
                }
            }
            for nb in [3usize, 4, 6] {
                insert(&mut distinct, (GateKey::RangeCheck { tables: vec![base[0]; nb] }, nu));
                for lut in [None, Some([7u8; 256])] {
                    insert(&mut distinct, (GateKey::Dc8Group { nb, dc_q: [base[0][0], base[1][0], base[2][0]], lut }, nu));
                }
            }
        }
    }

    #[test]
    fn lowered_cache_separates_fnv1a_colliding_tables() {
        let (t1, t2) = fnv1a_colliding_tables();
        let rg1 = ResizeGates::cached(&t1);
        let rg2 = ResizeGates::cached(&t2);
        assert_ne!(rg1.dq_key(0), rg2.dq_key(0));
        assert_ne!(rg1.fdct_y_key(), rg2.fdct_y_key());

        // Lower t1 first to populate the process-wide cache, then lower t2 at the same nu.
        let dq1 = lowered(&rg1.dq[0], rg1.dq_key(0), 7);
        let dq2 = lowered(&rg2.dq[0], rg2.dq_key(0), 7);
        assert!(
            dq1.r1cs().useful_bits != dq2.r1cs().useful_bits
                || dq1.r1cs().a_0.rows != dq2.r1cs().a_0.rows
                || dq1.r1cs().b_0.rows != dq2.r1cs().b_0.rows,
            "FNV-1a colliding tables shared a lowered dequant gate"
        );

        let enc1 = lowered(&rg1.fdct_y, rg1.fdct_y_key(), 7);
        let enc2 = lowered(&rg2.fdct_y, rg2.fdct_y_key(), 7);
        assert!(
            enc1.r1cs().useful_bits != enc2.r1cs().useful_bits
                || enc1.r1cs().a_0.rows != enc2.r1cs().a_0.rows
                || enc1.r1cs().b_0.rows != enc2.r1cs().b_0.rows,
            "FNV-1a colliding tables shared a lowered fdct-y gate"
        );
    }

    #[test]
    fn custom_token_gate_key_sensitivity_and_bounded_cache_eviction() {
        let base_ht = ScanTables::annex_k();
        for c in 0..3 {
            for sym in [0u8, 5, 11] {
                let mut pert = base_ht.clone();
                pert.per_component[c].dc = pert.per_component[c].dc.without(sym);
                assert_ne!(
                    GateKey::TokenRow { tables: base_ht.clone() },
                    GateKey::TokenRow { tables: pert.clone() }
                );
                assert_ne!(
                    GateKey::TokenRowDri { tables: base_ht.clone() },
                    GateKey::TokenRowDri { tables: pert }
                );
            }
            for sym in [0x01u8, 0x23, 0xF0] {
                let mut pert = base_ht.clone();
                pert.per_component[c].ac = pert.per_component[c].ac.without(sym);
                assert_ne!(
                    GateKey::TokenRow { tables: base_ht.clone() },
                    GateKey::TokenRow { tables: pert.clone() }
                );
                assert_ne!(
                    GateKey::TokenRowDri { tables: base_ht.clone() },
                    GateKey::TokenRowDri { tables: pert }
                );
            }
        }

        // Populate both Annex K token gates, then verify deterministic LRU eviction:
        // compile `MAX_CUSTOM_TOKEN_GATE_CACHE` custom keys `k[0..32]`, touch `k[0]` via a cache
        // hit to promote it to most-recently-used, then compile `6` new keys `k[32..38]` and
        // assert `k[1..7]` were deterministically evicted while `k[0]`, `k[7..38]`, and Annex K
        // entries remain resident.
        let ak_key = GateKey::TokenRow { tables: base_ht.clone() };
        let ak_dri_key = GateKey::TokenRowDri { tables: base_ht.clone() };
        let _ = compile_jpeg_gate(ak_key.clone(), 7, false);
        let _ = compile_jpeg_gate(ak_dri_key.clone(), 7, false);

        {
            let mut guard = COMPILED_GATE_CACHE.get().unwrap().lock().unwrap();
            while let Some(old) = guard.custom_lru.pop_front() {
                guard.map.remove(&old);
            }
        }

        let total_keys = MAX_CUSTOM_TOKEN_GATE_CACHE + 6;
        let keys: Vec<GateKey> = (0..total_keys)
            .map(|idx| {
                let mut custom = base_ht.clone();
                let run = (idx % 16) as u8;
                let sz = ((idx / 16) % 10 + 1) as u8;
                custom.per_component[idx % 3].ac =
                    custom.per_component[idx % 3].ac.without((run << 4) | sz);
                if idx % 2 == 0 {
                    GateKey::TokenRow { tables: custom }
                } else {
                    GateKey::TokenRowDri { tables: custom }
                }
            })
            .collect();

        for key in &keys[..MAX_CUSTOM_TOKEN_GATE_CACHE] {
            let _ = compile_jpeg_gate(key.clone(), 7, false);
        }
        // Touch `keys[0]` with `warm_walk = true` so it moves to the MRU tail and warms `WalkPlan`.
        let _ = compile_jpeg_gate(keys[0].clone(), 7, true);
        for key in &keys[MAX_CUSTOM_TOKEN_GATE_CACHE..] {
            let _ = compile_jpeg_gate(key.clone(), 7, false);
        }

        let guard = COMPILED_GATE_CACHE.get().unwrap().lock().unwrap();
        let custom_cnt = guard.map.keys().filter(|k| is_custom_token_key(k)).count();
        assert_eq!(custom_cnt, MAX_CUSTOM_TOKEN_GATE_CACHE);
        assert_eq!(guard.custom_lru.len(), MAX_CUSTOM_TOKEN_GATE_CACHE);
        assert!(guard.map.contains_key(&keys[0]), "MRU-promoted keys[0] was wrongly evicted");
        assert!(guard.map[&keys[0]].gate.has_walk_plan(), "keys[0] WalkPlan was lost");
        for evicted in &keys[1..7] {
            assert!(!guard.map.contains_key(evicted), "LRU entry {evicted:?} was not evicted");
        }
        for kept in &keys[7..] {
            assert!(guard.map.contains_key(kept), "recent entry {kept:?} was wrongly evicted");
        }
        assert!(guard.map.contains_key(&ak_key), "Annex K TokenRow was evicted from cache");
        assert!(guard.map.contains_key(&ak_dri_key), "Annex K TokenRowDri was evicted from cache");
    }
}
