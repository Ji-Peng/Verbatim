//! Stream side: the destuffed entropy-coded bits, one 128-bit word per instance.
//!
//! Instance `i` holds stream bits `[128 i, 128 i + 128)` in stream order (bit `t` of the
//! word is stream bit `128 i + t`; inside a byte the most significant bit comes first). For
//! every end position `e = 128 i + q`, `q` in `0..128`, it offers the tuple
//! `(e, stream[e - 27, e))` on the token channel, gated by a private start flag that says "a
//! token ends here". Window bit `p` is stream bit `e - 1 - p`, so the window is read from the
//! end backwards exactly as on the token side. Bits before position 0 are zero.
//!
//! The window of the first 27 positions reaches into the previous word. Instead of a
//! look-behind buffer the instance takes the whole previous word as an input `prev`, which
//! the wiring copy-constrains to the previous instance's `cur` (and to the public zero word
//! on instance 0). That is the only copy constraint per instance: one wire, two cells.
//!
//! The instance also receives the 16 destuffed bytes it holds from the stuffing layer as
//! `(byte index, byte)` tuples on the byte channel, gated by a public flag that is 1 exactly
//! for byte indices below the public destuffed length `N`.
//!
//! The position `e` and the byte index are public functions of the instance number: their low
//! bits are constants of the circuit, the high bits come from the public `pos` word (in the
//! backend these are row tags). Every tuple field is a committed or public bit, so the
//! instance has no constraints at all.
//!
//! The circuit does not need to know where the coded data ends. The token side ends its offset
//! chain at `o_final`, and the tail gadget below proves `8 N - 7 <= o_final <= 8 N` and that
//! the bits in between are 1 by emitting them as one more token that ends at `8 N`. Since
//! every start flag must be matched by a token, no start flag beyond `8 N` can be set.

use flock_core::circuit::boolean::{
    CircuitBuilder, ColumnRole, ColumnSchema, ColumnVisitor, CompiledColumns, InteractionDirection,
    InteractionField, InteractionScope, LinearExpr, ValueId, Var,
};

use crate::compact::{LinForm, LinearPortDesc, SCAN_KEY_BITS};
use crate::stuffing::{BYTE_CHANNEL, RST_ORD_BITS, ST_RST_CNT, ST_Y, ST_YM};
use crate::token::{OFF_BITS, TOKEN_CHANNEL, WIN_BITS, not};

/// Bits of the instance number in the `pos` word (2^21 words of 128 bits = 2^28 bits).
pub const POS_BITS: usize = OFF_BITS - 7;
/// The 16 valid-byte flags of the `pos` word start here.
pub const VALID_BIT: usize = 32;
/// Byte indices are 25-bit (destuffed streams up to 32 MiB).
pub const INDEX_BITS: usize = 25;

pub struct StreamCols<T> {
    pub cur: Vec<T>,
    pub prev: Vec<T>,
    pub start: Vec<T>,
    /// Public: instance number in bits 0..21, valid-byte flags in bits 32..48.
    pub pos: Vec<T>,
    pub zero: T,
    pub one: T,
}

#[derive(Clone, Copy, Debug)]
pub struct StreamSchema;

impl ColumnSchema for StreamSchema {
    type Cols<T> = StreamCols<T>;
    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> StreamCols<V::Value> {
        StreamCols {
            cur: v.bits("cur", ColumnRole::Input, 128, 128),
            prev: v.bits("prev", ColumnRole::Input, 128, 128),
            start: v.bits("start", ColumnRole::Input, 128, 128),
            pos: v.bits("pos", ColumnRole::Input, 128, 128),
            zero: v.bit("zero", ColumnRole::Fixed(false)),
            one: v.bit("one", ColumnRole::Fixed(true)),
        }
    }
}

fn constant_bits(cols: &StreamCols<Var>, x: usize, n: usize) -> Vec<Var> {
    (0..n).map(|t| if x >> t & 1 == 1 { cols.one } else { cols.zero }).collect()
}

pub fn eval_stream(b: &mut CircuitBuilder, cols: &StreamCols<Var>) {
    let one = b.one();
    for q in 0..128 {
        let mut end = constant_bits(cols, q, 7);
        end.extend_from_slice(&cols.pos[..POS_BITS]);
        let window: Vec<Var> = (0..WIN_BITS)
            .map(|p| {
                let rel = q as isize - 1 - p as isize;
                if rel >= 0 { cols.cur[rel as usize] } else { cols.prev[(128 + rel) as usize] }
            })
            .collect();
        let sel = b.column_selector(cols.start[q]);
        b.interaction(
            TOKEN_CHANNEL,
            "token",
            InteractionDirection::Receive,
            [
                InteractionField::column_bits("end", end),
                InteractionField::column_bits("window", window),
            ],
            [one],
            sel,
            InteractionScope::new("stream", q),
        );
    }
    for byte in 0..16 {
        let mut index = constant_bits(cols, byte, 4);
        index.extend_from_slice(&cols.pos[..INDEX_BITS - 4]);
        let sel = b.column_selector(cols.pos[VALID_BIT + byte]);
        b.interaction(
            BYTE_CHANNEL,
            "byte",
            InteractionDirection::Receive,
            [
                InteractionField::column_bits("index", index),
                InteractionField::column_bits("byte", cols.cur[8 * byte..8 * byte + 8].iter().copied()),
            ],
            [one],
            sel,
            InteractionScope::new("stream", 128 + byte),
        );
    }
}

pub struct StreamCircuit {
    pub compiled: CompiledColumns<StreamSchema>,
    pub ids: StreamCols<ValueId>,
}

impl StreamCircuit {
    pub fn build() -> Self {
        let compiled = CircuitBuilder::compile(StreamSchema, eval_stream);
        let ids = compiled.columns();
        Self { compiled, ids }
    }
}

/// The final-byte padding rule as one more token.
///
/// T.81 pads the last partial byte with 1-bits. With `pad = (-o_final) mod 8` the tail proves
/// `o_final + pad = 8 N` (so `8 N - 7 <= o_final <= 8 N`) and, when `pad > 0`, sends the
/// tuple `(8 N, W)` with `W_p = 1` for `p < pad`. The stream side matches it like any token,
/// so the padding bits are exactly the stream bits `[o_final, 8 N)` and are all 1.
pub struct TailCols<T> {
    /// The last MCU's `state_out` (bit offset in bits 0..28).
    pub fin: Vec<T>,
    pub win: Vec<T>,
    /// Public: destuffed length `N` in bits 0..25.
    pub total: Vec<T>,
    pub zero: T,
    /// `NOT (o_0 OR o_1)`.
    pub nlow: T,
    /// `NOT (o_0 OR o_1 OR o_2)`, the complement of the emit flag.
    pub nemit: T,
    pub emit: T,
    pub carry: Vec<T>,
    /// Thermometer helpers for `mask_p = [pad > p]`.
    pub therm: Vec<T>,
}

/// The tail instance.
#[derive(Clone, Copy, Debug, Default)]
pub struct TailSchema;

impl ColumnSchema for TailSchema {
    type Cols<T> = TailCols<T>;
    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> TailCols<V::Value> {
        let fin = v.bits("fin", ColumnRole::Input, 128, 128);
        let win = v.bits("win", ColumnRole::Input, 128, 128);
        let total = v.bits("total", ColumnRole::Input, 128, 128);
        TailCols {
            fin,
            win,
            total,
            zero: v.bit("zero", ColumnRole::Fixed(false)),
            nlow: v.bit("nlow", ColumnRole::Witness),
            nemit: v.bit("nemit", ColumnRole::Witness),
            emit: v.bit("emit", ColumnRole::Witness),
            carry: v.bits("carry", ColumnRole::Witness, INDEX_BITS - 1, 1),
            therm: v.bits("therm", ColumnRole::Witness, 7, 1),
        }
    }
}

pub fn eval_tail(b: &mut CircuitBuilder, cols: &TailCols<Var>) {
    let o = &cols.fin[..OFF_BITS];
    // pad = (-o) mod 8: pad_0 = o_0, pad_1 = o_1 ^ o_0, pad_2 = o_2 ^ (o_0 | o_1).
    let n0 = not(b, o[0]);
    let n1 = not(b, o[1]);
    b.define_and(cols.nlow, n0, n1);
    let low = not(b, cols.nlow); // o_0 | o_1
    let n2 = not(b, o[2]);
    b.define_and(cols.nemit, cols.nlow, n2);
    let emit_e = not(b, cols.nemit);
    b.define_linear(cols.emit, emit_e);
    let pad0: LinearExpr = o[0].into();
    let pad1 = b.xor2(o[1], o[0]);
    let pad2 = b.xor2(o[2], low);
    // o + pad has low three bits 0 and carries `emit` into bit 3, so
    // (o >> 3) + emit must equal N, with no carry out of the top.
    let mut c: LinearExpr = cols.emit.into();
    for t in 0..INDEX_BITS {
        let h = o[3 + t];
        let s = b.xor2(h, c);
        let d = b.xor2(s, cols.total[t]);
        b.assert_zero(d);
        if t + 1 < INDEX_BITS {
            b.define_and(cols.carry[t], h, c);
            c = cols.carry[t].into();
        } else {
            b.assert_zero_product(h, c);
        }
    }
    // mask_p = [pad > p] for p = 0..6.
    let th = &cols.therm;
    b.define_and(th[0], pad1, pad0); // p1 & p0
    let t1 = {
        let n2 = not(b, pad2);
        let n1 = not(b, pad1);
        b.define_and(th[1], n2, n1); // NOT (p2 | p1)
        not(b, th[1])
    };
    let t2 = {
        let n2 = not(b, pad2);
        let n = not(b, th[0]);
        b.define_and(th[2], n2, n); // NOT (p2 | (p1 & p0))
        not(b, th[2])
    };
    let t4 = {
        let n1 = not(b, pad1);
        let n0 = not(b, pad0);
        b.define_and(th[3], n1, n0); // NOT (p1 | p0)
        let or10 = not(b, th[3]);
        b.define_and(th[4], pad2, or10); // p2 & (p1 | p0)
        th[4].into()
    };
    b.define_and(th[5], pad2, pad1); // p2 & p1
    b.define_and(th[6], th[5], pad0); // p2 & p1 & p0
    let mask: [LinearExpr; 7] = [cols.emit.into(), t1, t2, pad2, t4, th[5].into(), th[6].into()];
    let one = b.one();
    for (p, m) in mask.into_iter().enumerate() {
        let d = b.xor2(cols.win[p], one);
        b.assert_zero_product(m, d);
    }
    let mut end = vec![cols.zero; 3];
    end.extend_from_slice(&cols.total[..INDEX_BITS]);
    let sel = b.column_selector(cols.emit);
    b.interaction(
        TOKEN_CHANNEL,
        "token",
        InteractionDirection::Send,
        [
            InteractionField::column_bits("end", end),
            InteractionField::column_bits("window", cols.win[..WIN_BITS].iter().copied()),
        ],
        [one],
        sel,
        InteractionScope::new("tail", 0),
    );
}

pub struct TailCircuit {
    pub compiled: CompiledColumns<TailSchema>,
    pub ids: TailCols<ValueId>,
}

impl TailCircuit {
    pub fn build() -> Self {
        let compiled = CircuitBuilder::compile(TailSchema, eval_tail);
        let ids = compiled.columns();
        Self { compiled, ids }
    }
}

// ---------------------------------------------------------------------------
// RestartCircuit & TailDriCircuit: interior & final restart-interval padding/alignment
// ---------------------------------------------------------------------------

/// `ctl` bit offset of the 29-bit scan-key increment `Ri << 9` in [`RestartCircuit`].
pub const RST_CTL_STEP: usize = 64;
/// `fin` bit offset of the 25-bit destuffed byte offset `d_k` in [`RestartCircuit`].
pub const RST_FIN_D: usize = 32;
/// `win` bit offset of the private `has_trailing_rst` flag in [`TailDriCircuit`].
pub const TAIL_DRI_WIN_HAS_TR: usize = 64;
/// `total` bit offset of the public `allow_trailing_rst` flag in [`TailDriCircuit`].
pub const TAIL_DRI_TOT_ALLOW_TR: usize = 32;
/// `total` bit offset of the 21-bit `expected_restarts` count in [`TailDriCircuit`].
pub const TAIL_DRI_TOT_EXPECTED: usize = 33;

pub struct RestartCols<T> {
    /// Bit 0 = `act`; bits `1..1 + RST_ORD_BITS` = `rst_ord` (standalone harness); bits
    /// `64..64 + SCAN_KEY_BITS` = `step` (`Ri << 9`).
    pub ctl: Vec<T>,
    /// Bits `0..SCAN_KEY_BITS` = `key_rst(k)`.
    pub state_in: Vec<T>,
    /// Bits `0..OFF_BITS` = `o_end_k`; bits `32..32 + INDEX_BITS` = `d_k`.
    pub fin: Vec<T>,
    /// Bits `0..WIN_BITS` = `win_k`.
    pub win: Vec<T>,
    pub nlow: T,
    pub nemit: T,
    pub act_emit: T,
    pub carry: Vec<T>,
    pub top_carry: T,
    pub therm: Vec<T>,
    pub act_mask: Vec<T>,
    pub key_carry: Vec<T>,
    pub state_out: Vec<T>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RestartSchema;

impl ColumnSchema for RestartSchema {
    type Cols<T> = RestartCols<T>;

    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> RestartCols<V::Value> {
        let ctl = v.bits("ctl", ColumnRole::Input, 128, 128);
        let state_in = v.bits("state_in", ColumnRole::Input, 128, 128);
        let fin = v.bits("fin", ColumnRole::Input, 128, 128);
        let win = v.bits("win", ColumnRole::Input, 128, 128);
        let nlow = v.bit("nlow", ColumnRole::Witness);
        let nemit = v.bit("nemit", ColumnRole::Witness);
        let act_emit = v.bit("act_emit", ColumnRole::Witness);
        let carry = v.bits("carry", ColumnRole::Witness, INDEX_BITS - 1, 1);
        let top_carry = v.bit("top_carry", ColumnRole::Witness);
        let therm = v.bits("therm", ColumnRole::Witness, 7, 1);
        let act_mask = v.bits("act_mask", ColumnRole::Witness, 7, 1);
        let key_carry = v.bits("key_carry", ColumnRole::Witness, SCAN_KEY_BITS - 1, 1);
        let state_out = v.bits("state_out", ColumnRole::Output, 128, 128);
        RestartCols {
            ctl,
            state_in,
            fin,
            win,
            nlow,
            nemit,
            act_emit,
            carry,
            top_carry,
            therm,
            act_mask,
            key_carry,
            state_out,
        }
    }
}

pub fn eval_restart(b: &mut CircuitBuilder, cols: &RestartCols<Var>) {
    let act = cols.ctl[0];
    let o = &cols.fin[..OFF_BITS];
    let d_k = &cols.fin[RST_FIN_D..RST_FIN_D + INDEX_BITS];

    let n0 = not(b, o[0]);
    let n1 = not(b, o[1]);
    b.define_and(cols.nlow, n0, n1);
    let low = not(b, cols.nlow);
    let n2 = not(b, o[2]);
    b.define_and(cols.nemit, cols.nlow, n2);
    let emit_raw = not(b, cols.nemit);
    b.define_and(cols.act_emit, act, emit_raw);

    let pad0: LinearExpr = o[0].into();
    let pad1 = b.xor2(o[1], o[0]);
    let pad2 = b.xor2(o[2], low);

    // Gated alignment check: `act * (((o >> 3) + emit_raw) ^ d_k) == 0` with no 25-bit carry-out.
    let mut c: LinearExpr = emit_raw;
    for t in 0..INDEX_BITS {
        let h = o[3 + t];
        let s = b.xor2(h, c);
        let diff = b.xor2(s, d_k[t]);
        b.assert_zero_product(act, diff);
        if t + 1 < INDEX_BITS {
            b.define_and(cols.carry[t], h, c);
            c = cols.carry[t].into();
        } else {
            b.define_and(cols.top_carry, h, c);
            b.assert_zero_product(act, cols.top_carry);
        }
    }

    let th = &cols.therm;
    b.define_and(th[0], pad1, pad0);
    let t1 = {
        let np2 = not(b, pad2);
        let np1 = not(b, pad1);
        b.define_and(th[1], np2, np1);
        not(b, th[1])
    };
    let t2 = {
        let np2 = not(b, pad2);
        let n = not(b, th[0]);
        b.define_and(th[2], np2, n);
        not(b, th[2])
    };
    let t4 = {
        let np1 = not(b, pad1);
        let np0 = not(b, pad0);
        b.define_and(th[3], np1, np0);
        let or10 = not(b, th[3]);
        b.define_and(th[4], pad2, or10);
        th[4].into()
    };
    b.define_and(th[5], pad2, pad1);
    b.define_and(th[6], th[5], pad0);
    let mask: [LinearExpr; 7] = [emit_raw, t1, t2, pad2, t4, th[5].into(), th[6].into()];
    let one = b.one();
    for (p, m) in mask.into_iter().enumerate() {
        b.define_and(cols.act_mask[p], act, m);
        let d = b.xor2(cols.win[p], one);
        b.assert_zero_product(cols.act_mask[p], d);
    }

    // Advance `key_rst(k + 1) = (key_rst(k) + step) mod 2^29`.
    let mut kc = b.zero();
    let mut key_next = vec![b.zero(); SCAN_KEY_BITS];
    for i in 0..SCAN_KEY_BITS {
        let a = cols.state_in[i];
        let step_i = cols.ctl[RST_CTL_STEP + i];
        key_next[i] = b.xor3(a, step_i, kc);
        if i + 1 < SCAN_KEY_BITS {
            let x = b.xor2(a, kc);
            let y = b.xor2(step_i, kc);
            b.define_and(cols.key_carry[i], x, y);
            kc = b.xor2(cols.key_carry[i], kc);
        }
    }

    for i in 0..128 {
        let e = if i < SCAN_KEY_BITS { key_next[i] } else { b.zero() };
        b.define_linear(cols.state_out[i], e);
    }
}

/// Build `(tok_send_port, rst_align_recv_port, rst_marker_recv_port)` for [`RestartCircuit`].
pub fn restart_port_descs(
    cols: &RestartCols<ValueId>,
    include_ctl_rst_ord: bool,
) -> (LinearPortDesc, LinearPortDesc, LinearPortDesc) {
    let mut tok_coords = Vec::with_capacity(OFF_BITS + WIN_BITS);
    for i in 0..3 {
        tok_coords.push((i as u32, LinForm::zero()));
    }
    for i in 0..INDEX_BITS {
        tok_coords.push(((3 + i) as u32, LinForm::var(cols.fin[RST_FIN_D + i])));
    }
    for p in 0..WIN_BITS {
        tok_coords.push(((OFF_BITS + p) as u32, LinForm::var(cols.win[p])));
    }
    let tok_send = LinearPortDesc { selector: cols.act_emit, coords: tok_coords };

    let mut align_coords = Vec::with_capacity(SCAN_KEY_BITS + OFF_BITS);
    for i in 0..SCAN_KEY_BITS {
        align_coords.push((i as u32, LinForm::var(cols.state_in[i])));
    }
    for i in 0..OFF_BITS {
        align_coords.push(((SCAN_KEY_BITS + i) as u32, LinForm::var(cols.fin[i])));
    }
    let align_recv = LinearPortDesc { selector: cols.ctl[0], coords: align_coords };

    let mut marker_coords = Vec::with_capacity(RST_ORD_BITS + INDEX_BITS);
    if include_ctl_rst_ord {
        for i in 0..RST_ORD_BITS {
            marker_coords.push((i as u32, LinForm::var(cols.ctl[1 + i])));
        }
    }
    for i in 0..INDEX_BITS {
        marker_coords.push(((RST_ORD_BITS + i) as u32, LinForm::var(cols.fin[RST_FIN_D + i])));
    }
    let marker_recv = LinearPortDesc { selector: cols.ctl[0], coords: marker_coords };

    (tok_send, align_recv, marker_recv)
}

pub struct RestartCircuit {
    pub compiled: CompiledColumns<RestartSchema>,
    pub ids: RestartCols<ValueId>,
}

impl RestartCircuit {
    pub fn build() -> Self {
        let compiled = CircuitBuilder::compile(RestartSchema, eval_restart);
        let ids = compiled.columns();
        Self { compiled, ids }
    }
}

pub struct TailDriCols<T> {
    pub fin: Vec<T>,
    pub win: Vec<T>,
    pub total: Vec<T>,
    pub stuff_fin: Vec<T>,
    pub zero: T,
    pub nlow: T,
    pub nemit: T,
    pub emit: T,
    pub carry: Vec<T>,
    pub therm: Vec<T>,
    pub rst_carry: Vec<T>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TailDriSchema;

impl ColumnSchema for TailDriSchema {
    type Cols<T> = TailDriCols<T>;

    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> TailDriCols<V::Value> {
        let fin = v.bits("fin", ColumnRole::Input, 128, 128);
        let win = v.bits("win", ColumnRole::Input, 128, 128);
        let total = v.bits("total", ColumnRole::Input, 128, 128);
        let stuff_fin = v.bits("stuff_fin", ColumnRole::Input, 128, 128);
        TailDriCols {
            fin,
            win,
            total,
            stuff_fin,
            zero: v.bit("zero", ColumnRole::Fixed(false)),
            nlow: v.bit("nlow", ColumnRole::Witness),
            nemit: v.bit("nemit", ColumnRole::Witness),
            emit: v.bit("emit", ColumnRole::Witness),
            carry: v.bits("carry", ColumnRole::Witness, INDEX_BITS - 1, 1),
            therm: v.bits("therm", ColumnRole::Witness, 7, 1),
            rst_carry: v.bits("rst_carry", ColumnRole::Witness, RST_ORD_BITS - 1, 1),
        }
    }
}

pub fn eval_tail_dri(b: &mut CircuitBuilder, cols: &TailDriCols<Var>) {
    let o = &cols.fin[..OFF_BITS];
    let n0 = not(b, o[0]);
    let n1 = not(b, o[1]);
    b.define_and(cols.nlow, n0, n1);
    let low = not(b, cols.nlow);
    let n2 = not(b, o[2]);
    b.define_and(cols.nemit, cols.nlow, n2);
    let emit_e = not(b, cols.nemit);
    b.define_linear(cols.emit, emit_e);
    let pad0: LinearExpr = o[0].into();
    let pad1 = b.xor2(o[1], o[0]);
    let pad2 = b.xor2(o[2], low);

    let mut c: LinearExpr = cols.emit.into();
    for t in 0..INDEX_BITS {
        let h = o[3 + t];
        let s = b.xor2(h, c);
        let d = b.xor2(s, cols.total[t]);
        b.assert_zero(d);
        if t + 1 < INDEX_BITS {
            b.define_and(cols.carry[t], h, c);
            c = cols.carry[t].into();
        } else {
            b.assert_zero_product(h, c);
        }
    }

    let th = &cols.therm;
    b.define_and(th[0], pad1, pad0);
    let t1 = {
        let np2 = not(b, pad2);
        let np1 = not(b, pad1);
        b.define_and(th[1], np2, np1);
        not(b, th[1])
    };
    let t2 = {
        let np2 = not(b, pad2);
        let n = not(b, th[0]);
        b.define_and(th[2], np2, n);
        not(b, th[2])
    };
    let t4 = {
        let np1 = not(b, pad1);
        let np0 = not(b, pad0);
        b.define_and(th[3], np1, np0);
        let or10 = not(b, th[3]);
        b.define_and(th[4], pad2, or10);
        th[4].into()
    };
    b.define_and(th[5], pad2, pad1);
    b.define_and(th[6], th[5], pad0);
    let mask: [LinearExpr; 7] = [cols.emit.into(), t1, t2, pad2, t4, th[5].into(), th[6].into()];
    let one = b.one();
    for (p, m) in mask.into_iter().enumerate() {
        let d = b.xor2(cols.win[p], one);
        b.assert_zero_product(m, d);
    }

    // Verify `StuffDri` final state: `d == N`, `y_end == 0`, `ym == 0`, and
    // `rst_cnt == expected_restarts + has_trailing_rst` with `~allow_tr & has_tr == 0`.
    for t in 0..INDEX_BITS {
        let diff = b.xor2(cols.stuff_fin[t], cols.total[t]);
        b.assert_zero(diff);
    }
    b.assert_zero(cols.stuff_fin[ST_Y]);
    b.assert_zero(cols.stuff_fin[ST_YM]);

    let allow_tr = cols.total[TAIL_DRI_TOT_ALLOW_TR];
    let has_tr = cols.win[TAIL_DRI_WIN_HAS_TR];
    let not_allow = not(b, allow_tr);
    b.assert_zero_product(not_allow, has_tr);

    let mut rc: LinearExpr = has_tr.into();
    for t in 0..RST_ORD_BITS {
        let exp_t = cols.total[TAIL_DRI_TOT_EXPECTED + t];
        let s = b.xor2(exp_t, rc);
        let diff = b.xor2(cols.stuff_fin[ST_RST_CNT + t], s);
        b.assert_zero(diff);
        if t + 1 < RST_ORD_BITS {
            b.define_and(cols.rst_carry[t], exp_t, rc);
            rc = cols.rst_carry[t].into();
        } else {
            b.assert_zero_product(exp_t, rc);
        }
    }

    let mut end = vec![cols.zero; 3];
    end.extend_from_slice(&cols.total[..INDEX_BITS]);
    let sel = b.column_selector(cols.emit);
    b.interaction(
        TOKEN_CHANNEL,
        "token",
        InteractionDirection::Send,
        [
            InteractionField::column_bits("end", end),
            InteractionField::column_bits("window", cols.win[..WIN_BITS].iter().copied()),
        ],
        [one],
        sel,
        InteractionScope::new("tail_dri", 0),
    );
}

/// Optional trailing-`RST(K mod 8)` `RST_MARKER_CHANNEL` Receive port descriptor for [`TailDriCircuit`].
pub fn tail_dri_rst_port_desc(cols: &TailDriCols<ValueId>) -> LinearPortDesc {
    let mut coords = Vec::with_capacity(RST_ORD_BITS + INDEX_BITS);
    for i in 0..RST_ORD_BITS {
        coords.push((i as u32, LinForm::var(cols.total[TAIL_DRI_TOT_EXPECTED + i])));
    }
    for i in 0..INDEX_BITS {
        coords.push(((RST_ORD_BITS + i) as u32, LinForm::var(cols.total[i])));
    }
    LinearPortDesc {
        selector: cols.win[TAIL_DRI_WIN_HAS_TR],
        coords,
    }
}

pub struct TailDriCircuit {
    pub compiled: CompiledColumns<TailDriSchema>,
    pub ids: TailDriCols<ValueId>,
}

impl TailDriCircuit {
    pub fn build() -> Self {
        let compiled = CircuitBuilder::compile(TailDriSchema, eval_tail_dri);
        let ids = compiled.columns();
        Self { compiled, ids }
    }
}
