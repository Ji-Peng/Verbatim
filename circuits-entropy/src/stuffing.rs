//! Byte-stuffing layer between the hashed file bytes and the destuffed stream.
//!
//! One instance covers 64 consecutive file bytes, laid out exactly as the four message words
//! of one SHA-256 compression (32-bit big-endian words, bits little-endian), so its input words
//! can be copy-constrained to the hash instance that absorbs the same bytes.
//!
//! Inside the entropy-coded region a byte `FF` is always followed by a stuffed `00`, which the
//! decoder removes. Per byte `i`, with public flags `mask_i` (byte lies in the region) and
//! `end_i` (byte is the first one after the region):
//! - `ym_i = mask_i AND (byte_i = FF)` marks an in-region `FF`; `y_i = ym_i XOR end_i` also
//!   marks the byte after the region, which must be `FF` (`end_i AND NOT FF_i = 0`).
//! - `x_i = y_{i-1} AND (byte_i = 00)`.
//! - Rule `ym_{i-1} XOR x_i = 0`: after an in-region `FF` the next byte is `00`, and after the
//!   `FF` that follows the region the next byte is not `00`. So no marker occurs inside the
//!   region, the region does not end on `FF` (its last byte is followed by `FF`, not `00`), and
//!   the region is followed by a real marker `FF xx` with `xx != 00`. A padded final `FF` keeps
//!   its stuffed `00` inside the region.
//! - `keep_i = mask_i XOR x_i` (an `x_i = 1` byte is always in the region by the rule).
//! - The destuffed index runs `d_{i+1} = d_i + keep_i` in 25 bits, carry out forced to 0.
//! - Kept bytes are sent as `(d_i, byte_i)` on the byte channel.
//!
//! The byte before the first instance is treated as not `FF` (public zero state); the
//! verifier checks that the last instance ends with `d = N`.

use flock_core::circuit::boolean::{
    CircuitBuilder, ColumnRole, ColumnSchema, ColumnVisitor, CompiledColumns, InteractionDirection,
    InteractionField, InteractionScope, LinearExpr, ValueId, Var,
};

use crate::compact::{LinForm, LinearPortDesc};
use crate::stream::INDEX_BITS;
use crate::token::not;

/// Channel carrying `(destuffed index, byte)` tuples between stuffing layer and stream side.
pub const BYTE_CHANNEL: &str = "ecs-byte";
/// Channel carrying `(restart ordinal, destuffed byte index)` tuples from `StuffDriCircuit` to
/// `RestartCircuit` (and optional trailing restart check in `TailDriCircuit`).
pub const RST_MARKER_CHANNEL: &str = "ecs-rst-marker";
/// Bit width of the restart-marker ordinal (`<= 2^20` MCUs + optional trailing marker `< 2^21`).
pub const RST_ORD_BITS: usize = 21;
/// State word layout: destuffed index, then `y` and `ym` of the last byte (followed by
/// `RST_ORD_BITS` restart counter bits in [`StuffDriCircuit`]).
pub const ST_Y: usize = INDEX_BITS;
pub const ST_YM: usize = INDEX_BITS + 1;
pub const ST_RST_CNT: usize = INDEX_BITS + 2;

/// Bit `u` (LSB = 0) of byte `j` of an instance: word `j / 16`, bit position inside the word
/// as in the SHA-256 message schedule input.
pub const fn byte_bit(j: usize, u: usize) -> (usize, usize) {
    let r = j % 16;
    (j / 16, 32 * (r / 4) + 8 * (3 - r % 4) + u)
}

pub struct ByteCols<T> {
    /// AND tree for `byte = FF`; the last entry is the flag.
    pub ff: Vec<T>,
    /// AND tree for `byte = 00` over the complemented bits.
    pub zz: Vec<T>,
    pub ym: T,
    pub x: T,
    pub keep: T,
    pub carry: Vec<T>,
    pub next: Vec<T>,
}

pub struct StuffCols<T> {
    pub msg: Vec<Vec<T>>,
    pub state_in: Vec<T>,
    /// Public: `mask` in bits 0..64, `end` in bits 64..128.
    pub flags: Vec<T>,
    pub bytes: Vec<ByteCols<T>>,
    pub state_out: Vec<T>,
}

#[derive(Clone, Copy, Debug)]
pub struct StuffSchema;

impl ColumnSchema for StuffSchema {
    type Cols<T> = StuffCols<T>;
    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> StuffCols<V::Value> {
        let msg = (0..4)
            .map(|w| v.bits(&format!("msg{w}"), ColumnRole::Input, 128, 128))
            .collect();
        let state_in = v.bits("state_in", ColumnRole::Input, 128, 128);
        let flags = v.bits("flags", ColumnRole::Input, 128, 128);
        let bytes = (0..64)
            .map(|j| ByteCols {
                ff: v.bits(&format!("b{j}.ff"), ColumnRole::Witness, 7, 1),
                zz: v.bits(&format!("b{j}.zz"), ColumnRole::Witness, 7, 1),
                ym: v.bit(&format!("b{j}.ym"), ColumnRole::Witness),
                x: v.bit(&format!("b{j}.x"), ColumnRole::Witness),
                keep: v.bit(&format!("b{j}.keep"), ColumnRole::Witness),
                carry: v.bits(&format!("b{j}.carry"), ColumnRole::Witness, INDEX_BITS - 1, 1),
                next: v.bits(&format!("b{j}.next"), ColumnRole::Witness, INDEX_BITS, 1),
            })
            .collect();
        let state_out = v.bits("state_out", ColumnRole::Output, 128, 128);
        StuffCols { msg, state_in, flags, bytes, state_out }
    }
}

/// Balanced AND tree over 8 inputs: 7 ANDs, the last one is the result.
fn and8(b: &mut CircuitBuilder, x: &[LinearExpr; 8], out: &[Var]) -> LinearExpr {
    for i in 0..4 {
        b.define_and(out[i], x[2 * i], x[2 * i + 1]);
    }
    b.define_and(out[4], out[0], out[1]);
    b.define_and(out[5], out[2], out[3]);
    b.define_and(out[6], out[4], out[5]);
    out[6].into()
}

pub fn eval_stuffing(b: &mut CircuitBuilder, cols: &StuffCols<Var>) {
    let bit = |j: usize, u: usize| {
        let (w, p) = byte_bit(j, u);
        cols.msg[w][p]
    };
    let mut d: Vec<LinearExpr> = cols.state_in[..INDEX_BITS].iter().map(|&v| v.into()).collect();
    let mut y_prev: LinearExpr = cols.state_in[ST_Y].into();
    let mut ym_prev: LinearExpr = cols.state_in[ST_YM].into();
    let one = b.one();
    for j in 0..64 {
        let c = &cols.bytes[j];
        let mask = cols.flags[j];
        let endf = cols.flags[64 + j];
        let raw: [LinearExpr; 8] = std::array::from_fn(|u| bit(j, u).into());
        let is_ff = and8(b, &raw, &c.ff);
        let inv: [LinearExpr; 8] = std::array::from_fn(|u| not(b, raw[u]));
        let is_00 = and8(b, &inv, &c.zz);
        b.define_and(c.ym, mask, is_ff);
        b.define_and(c.x, y_prev, is_00);
        let rule = b.xor2(ym_prev, c.x);
        b.assert_zero(rule);
        let not_ff = not(b, is_ff);
        b.assert_zero_product(endf, not_ff);
        let keep = b.xor2(mask, c.x);
        b.define_linear(c.keep, keep);
        // Send (d_i, byte_i), byte most significant bit first as in the stream.
        let sel = b.column_selector(c.keep);
        let index: Vec<Var> = if j == 0 {
            cols.state_in[..INDEX_BITS].to_vec()
        } else {
            cols.bytes[j - 1].next.clone()
        };
        b.interaction(
            BYTE_CHANNEL,
            "byte",
            InteractionDirection::Send,
            [
                InteractionField::column_bits("index", index),
                InteractionField::column_bits("byte", (0..8).rev().map(|u| bit(j, u))),
            ],
            [one],
            sel,
            InteractionScope::new("stuffing", j),
        );
        // d + keep, 25-bit incrementer.
        let mut carry: LinearExpr = c.keep.into();
        for t in 0..INDEX_BITS {
            let s = b.xor2(d[t], carry);
            b.define_linear(c.next[t], s);
            if t + 1 < INDEX_BITS {
                b.define_and(c.carry[t], d[t], carry);
                carry = c.carry[t].into();
            } else {
                b.assert_zero_product(d[t], carry);
            }
        }
        d = c.next.iter().map(|&v| v.into()).collect();
        y_prev = b.xor2(c.ym, endf);
        ym_prev = c.ym.into();
    }
    for i in 0..128 {
        let e = if i < INDEX_BITS {
            d[i]
        } else if i == ST_Y {
            y_prev
        } else if i == ST_YM {
            ym_prev
        } else {
            b.zero()
        };
        b.define_linear(cols.state_out[i], e);
    }
}

pub struct StuffCircuit {
    pub compiled: CompiledColumns<StuffSchema>,
    pub ids: StuffCols<ValueId>,
}

impl StuffCircuit {
    pub fn build() -> Self {
        let compiled = CircuitBuilder::compile(StuffSchema, eval_stuffing);
        let ids = compiled.columns();
        Self { compiled, ids }
    }
}

// ---------------------------------------------------------------------------
// StuffDriCircuit: 1-byte lookahead destuffing with sequential RST0..RST7 markers
// ---------------------------------------------------------------------------
//
// Enforces canonical 2-byte `0xFF 0xDm` (`m = rst_cnt mod 8`) restart markers without optional
// ITU-T T.81 §B.1.1.2 `0xFF` fill bytes: inside the entropy-coded segment, every `0xFF` byte must
// be followed immediately by either `0x00` (stuffed literal `0xFF`) or `0xD0 + (rst_cnt mod 8)`.

pub struct ByteDriCols<T> {
    pub ff: Vec<T>,
    pub zz: Vec<T>,
    pub rm: Vec<T>,
    pub ym_in: T,
    pub stuf: T,
    pub rst: T,
    pub m_nff: T,
    pub norm: T,
    pub keep: T,
    pub ym: T,
    pub d_carry: Vec<T>,
    pub r_carry: Vec<T>,
}

pub struct StuffDriCols<T> {
    pub msg: Vec<Vec<T>>,
    pub state_in: Vec<T>,
    /// Public: `mask` in bits 0..64, `end` in bits 64..128.
    pub flags: Vec<T>,
    pub bytes: Vec<ByteDriCols<T>>,
    pub state_out: Vec<T>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StuffDriSchema;

impl ColumnSchema for StuffDriSchema {
    type Cols<T> = StuffDriCols<T>;

    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> StuffDriCols<V::Value> {
        let msg = (0..4)
            .map(|w| v.bits(&format!("msg{w}"), ColumnRole::Input, 128, 128))
            .collect();
        let state_in = v.bits("state_in", ColumnRole::Input, 128, 128);
        let flags = v.bits("flags", ColumnRole::Input, 128, 128);
        let bytes = (0..64)
            .map(|j| ByteDriCols {
                ff: v.bits(&format!("b{j}.ff"), ColumnRole::Witness, 7, 1),
                zz: v.bits(&format!("b{j}.zz"), ColumnRole::Witness, 7, 1),
                rm: v.bits(&format!("b{j}.rm"), ColumnRole::Witness, 7, 1),
                ym_in: v.bit(&format!("b{j}.ym_in"), ColumnRole::Witness),
                stuf: v.bit(&format!("b{j}.stuf"), ColumnRole::Witness),
                rst: v.bit(&format!("b{j}.rst"), ColumnRole::Witness),
                m_nff: v.bit(&format!("b{j}.m_nff"), ColumnRole::Witness),
                norm: v.bit(&format!("b{j}.norm"), ColumnRole::Witness),
                keep: v.bit(&format!("b{j}.keep"), ColumnRole::Witness),
                ym: v.bit(&format!("b{j}.ym"), ColumnRole::Witness),
                d_carry: v.bits(&format!("b{j}.dc"), ColumnRole::Witness, INDEX_BITS - 1, 1),
                r_carry: v.bits(&format!("b{j}.rc"), ColumnRole::Witness, RST_ORD_BITS - 1, 1),
            })
            .collect();
        let state_out = v.bits("state_out", ColumnRole::Output, 128, 128);
        StuffDriCols { msg, state_in, flags, bytes, state_out }
    }
}

pub fn eval_stuffing_dri(b: &mut CircuitBuilder, cols: &StuffDriCols<Var>) {
    let bit = |j: usize, u: usize| {
        let (w, p) = byte_bit(j, u);
        cols.msg[w][p]
    };
    let mut d: Vec<LinearExpr> = cols.state_in[..INDEX_BITS].iter().map(|&v| v.into()).collect();
    let mut y_end_prev: LinearExpr = cols.state_in[ST_Y].into();
    let mut ym_prev: LinearExpr = cols.state_in[ST_YM].into();
    let mut r: Vec<LinearExpr> = cols.state_in[ST_RST_CNT..ST_RST_CNT + RST_ORD_BITS]
        .iter()
        .map(|&v| v.into())
        .collect();

    for j in 0..64 {
        let c = &cols.bytes[j];
        let mask = cols.flags[j];
        let endf = cols.flags[64 + j];
        let raw: [LinearExpr; 8] = std::array::from_fn(|u| bit(j, u).into());
        let is_ff = and8(b, &raw, &c.ff);
        let inv: [LinearExpr; 8] = std::array::from_fn(|u| not(b, raw[u]));
        let is_00 = and8(b, &inv, &c.zz);

        // `raw == (0xD0 | r[0..3])`: `0xD0 = 0b1101_0000`.
        let eq0 = {
            let x = b.xor2(raw[0], r[0]);
            not(b, x)
        };
        let eq1 = {
            let x = b.xor2(raw[1], r[1]);
            not(b, x)
        };
        let eq2 = {
            let x = b.xor2(raw[2], r[2]);
            not(b, x)
        };
        let rst_bits: [LinearExpr; 8] = [eq0, eq1, eq2, inv[3], raw[4], inv[5], raw[6], raw[7]];
        let is_rst_match = and8(b, &rst_bits, &c.rm);

        b.define_and(c.ym_in, ym_prev, mask);
        b.define_and(c.stuf, c.ym_in, is_00);
        b.define_and(c.rst, c.ym_in, is_rst_match);
        let rule = b.xor3(ym_prev, c.stuf, c.rst);
        b.assert_zero(rule);

        let not_ff = not(b, is_ff);
        b.assert_zero_product(endf, not_ff);
        b.assert_zero_product(y_end_prev, is_00);

        b.define_and(c.m_nff, mask, not_ff);
        let not_ym_prev = not(b, ym_prev);
        b.define_and(c.norm, c.m_nff, not_ym_prev);
        let keep_e = b.xor2(c.norm, c.stuf);
        b.define_linear(c.keep, keep_e);
        b.define_and(c.ym, mask, is_ff);

        let mut carry: LinearExpr = c.keep.into();
        for t in 0..INDEX_BITS {
            let next_dt = b.xor2(d[t], carry);
            if t + 1 < INDEX_BITS {
                b.define_and(c.d_carry[t], d[t], carry);
                carry = c.d_carry[t].into();
            } else {
                b.assert_zero_product(d[t], carry);
            }
            d[t] = next_dt;
        }

        let mut rcarry: LinearExpr = c.rst.into();
        for t in 0..RST_ORD_BITS {
            let next_rt = b.xor2(r[t], rcarry);
            if t + 1 < RST_ORD_BITS {
                b.define_and(c.r_carry[t], r[t], rcarry);
                rcarry = c.r_carry[t].into();
            } else {
                b.assert_zero_product(r[t], rcarry);
            }
            r[t] = next_rt;
        }

        y_end_prev = endf.into();
        ym_prev = c.ym.into();
    }

    for i in 0..128 {
        let e = if i < INDEX_BITS {
            d[i]
        } else if i == ST_Y {
            y_end_prev
        } else if i == ST_YM {
            ym_prev
        } else if i < ST_RST_CNT + RST_ORD_BITS {
            r[i - ST_RST_CNT]
        } else {
            b.zero()
        };
        b.define_linear(cols.state_out[i], e);
    }
}

/// Build `(byte_send_ports, rst_marker_send_ports)` (`64` each) for [`StuffDriCircuit`].
/// - `byte_send_ports[j]` (`BYTE_CHANNEL`, `selector = keep`): logical `0..25` = `d`, `25..33` =
///   `byte` MSB-first (`raw[7 - m] ^ stuf`, emitting `0xFF` on a stuffed `0xFF 0x00` pair).
/// - `rst_marker_send_ports[j]` (`RST_MARKER_CHANNEL`, `selector = rst`): logical `0..21` =
///   `rst_cnt`, `21..46` = `d`.
pub fn stuff_dri_port_descs(
    cols: &StuffDriCols<ValueId>,
) -> (Vec<LinearPortDesc>, Vec<LinearPortDesc>) {
    let bit = |j: usize, u: usize| {
        let (w, p) = byte_bit(j, u);
        cols.msg[w][p]
    };
    let mut d_forms: Vec<LinForm> = cols.state_in[..INDEX_BITS]
        .iter()
        .map(|&v| LinForm::var(v))
        .collect();
    let mut r_forms: Vec<LinForm> = cols.state_in[ST_RST_CNT..ST_RST_CNT + RST_ORD_BITS]
        .iter()
        .map(|&v| LinForm::var(v))
        .collect();

    let mut byte_ports = Vec::with_capacity(64);
    let mut rst_ports = Vec::with_capacity(64);

    for j in 0..64 {
        let c = &cols.bytes[j];
        let stuf_f = LinForm::var(c.stuf);

        let mut b_coords = Vec::with_capacity(INDEX_BITS + 8);
        for (t, df) in d_forms.iter().enumerate() {
            b_coords.push((t as u32, df.clone()));
        }
        for m in 0..8 {
            let raw_bit = LinForm::var(bit(j, 7 - m));
            b_coords.push(((INDEX_BITS + m) as u32, LinForm::xor2(&raw_bit, &stuf_f)));
        }
        byte_ports.push(LinearPortDesc { selector: c.keep, coords: b_coords });

        let mut r_coords = Vec::with_capacity(RST_ORD_BITS + INDEX_BITS);
        for (t, rf) in r_forms.iter().enumerate() {
            r_coords.push((t as u32, rf.clone()));
        }
        for (t, df) in d_forms.iter().enumerate() {
            r_coords.push(((RST_ORD_BITS + t) as u32, df.clone()));
        }
        rst_ports.push(LinearPortDesc { selector: c.rst, coords: r_coords });

        d_forms[0].xor_assign(&LinForm::var(c.keep));
        for t in 1..INDEX_BITS {
            d_forms[t].xor_assign(&LinForm::var(c.d_carry[t - 1]));
        }
        r_forms[0].xor_assign(&LinForm::var(c.rst));
        for t in 1..RST_ORD_BITS {
            r_forms[t].xor_assign(&LinForm::var(c.r_carry[t - 1]));
        }
    }

    (byte_ports, rst_ports)
}

pub struct StuffDriCircuit {
    pub compiled: CompiledColumns<StuffDriSchema>,
    pub ids: StuffDriCols<ValueId>,
}

impl StuffDriCircuit {
    pub fn build() -> Self {
        let compiled = CircuitBuilder::compile(StuffDriSchema, eval_stuffing_dri);
        let ids = compiled.columns();
        Self { compiled, ids }
    }
}
