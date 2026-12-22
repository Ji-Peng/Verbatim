//! Token side: the encode direction of baseline Huffman coding, checked per coefficient slot.
//!
//! One instance is one MCU: a list of 8x8 blocks, each tagged with its component. Every block
//! has 64 coefficient slots in zig-zag order. A slot emits at most one token and the circuit
//! never decodes; it *encodes* the committed coefficients and checks the result against a
//! committed 27-bit stream window.
//!
//! Per slot `k` the circuit derives, with the symbol table as a build-time constant:
//! - the size category as a one-hot vector from a prefix-OR chain over the magnitude, whose
//!   prefix bits are also the amplitude mask;
//! - for AC slots the zero-run length as a one-hot vector over 16 states;
//! - one *symbol line* per defined symbol: `run_i AND size_j` for AC, the size line itself
//!   for DC, plus EOB and ZRL lines. At most one line is 1, and none is 1 unless the slot
//!   emits, so emit flag, token length, token bits and mask are XORs of lines (free), a
//!   non-emitting slot has length 0, and no undefined or empty symbol can be formed;
//! - the token right-aligned at its end offset, so bit `p` of the window counts back from the
//!   end of the token: amplitude in bits `[0, size)`, code in `[size, size + code_len)`;
//! - the end offset `o_end = o + len` in 28 bits, with the carry out of the top bit forced 0.
//!
//! It then requires `mask_p AND (W_p XOR tok_p) = 0` for the committed window `W` and sends
//! the tuple `(o_end, W)` on the token channel when the slot emits.
//!
//! The tuple is declared as an interaction on [`TOKEN_CHANNEL`], gated by the slot's emit bit:
//! its fields are the committed end-offset bits and window bits themselves, so a backend bus
//! with selectors and bit-field terms needs no further columns.

use flock_core::circuit::boolean::{
    CircuitBuilder, ColumnRole, ColumnSchema, ColumnVisitor, CompiledColumns, InteractionDirection,
    InteractionField, InteractionScope, LinearExpr, ValueId, Var,
};

use crate::tables::{ComponentTables, HuffTable, ScanTables};

/// Bit offsets are 28-bit (streams up to 2^28 bits = 32 MiB destuffed).
pub const OFF_BITS: usize = 28;
/// Every window holds the 27 stream bits that end at a token's end offset.
pub const WIN_BITS: usize = 27;
/// DC values and predictors are 12-bit two's complement.
pub const DC_BITS: usize = 12;
/// DC differences carry 11 magnitude bits (size categories 0..11).
pub const DC_MAG_BITS: usize = 11;
/// AC coefficients carry 10 magnitude bits (size categories 1..10).
pub const AC_MAG_BITS: usize = 10;
/// Words of coefficient input per block: DC 1+11 bits, 63 AC slots of 1+10 bits.
pub const COEF_WORDS: usize = 6;
/// Words of window input per block: 64 windows of 27 bits.
pub const WIN_WORDS: usize = 14;
/// Channel carrying `(end offset, window)` tuples between token and stream side.
pub const TOKEN_CHANNEL: &str = "ecs-token";

/// First bit (the sign) of slot `k` in a block's coefficient words; magnitude follows LSB first.
pub const fn coef_bit(k: usize) -> usize {
    if k == 0 { 0 } else { 12 + 11 * (k - 1) }
}

/// Number of run-length states that can occur before AC slot `k` (1-based): the run counts
/// zero coefficients since the previous token, so it is at most `k - 1` (and below 16).
pub const fn runs_at(k: usize) -> usize {
    if k < 16 { k } else { 16 }
}

/// State word layout: bit offset, then the three DC predictors.
pub const ST_OFFSET: usize = 0;
pub const fn st_pred(component: usize) -> usize {
    OFF_BITS + DC_BITS * component
}

pub struct DcSlotCols<T> {
    /// Complemented prefix-OR of the magnitude, bits 0..10 (bit 10 is the magnitude MSB).
    pub npre: Vec<T>,
    /// `sign AND prefix_i` for i = 1..=10 (for i = 0 it equals the sign).
    pub amp: Vec<T>,
    /// Carries of the 13-bit predictor addition.
    pub dc_carry: Vec<T>,
    pub carry: Vec<T>,
    /// End offset.
    pub end: Vec<T>,
}

pub struct AcSlotCols<T> {
    pub npre: Vec<T>,
    pub amp: Vec<T>,
    /// Complement of the suffix flag `s_k = OR_{j >= k} nz_j` (absent at slot 63).
    pub nsuf: Option<T>,
    /// Per-size F_2 basis products `(XOR_{i < R-1} b_i * run_i) AND size_j` (`j = 1..=10`).
    pub lines: Vec<Vec<T>>,
    pub zrl: Option<T>,
    /// Emit flag.
    pub emit: T,
    /// `run_next[i] = run_i AND NOT nz_k` for `i = 0..runs_at(k) - 1` (`k < 63`).
    pub run_next: Vec<T>,
    pub carry: Vec<T>,
    /// End offset.
    pub end: Vec<T>,
}

pub struct BlockCols<T> {
    pub coef: Vec<Vec<T>>,
    pub win: Vec<Vec<T>>,
    pub dc: DcSlotCols<T>,
    pub ac: Vec<AcSlotCols<T>>,
}

pub struct McuCols<T> {
    /// Public control word: bit 0 is `active`.
    pub ctl: Vec<T>,
    /// Incoming state (bit offset, predictors), copied from the previous MCU's `state_out`.
    pub state_in: Vec<T>,
    pub blocks: Vec<BlockCols<T>>,
    pub state_out: Vec<T>,
    /// Absolute DC value of block `b` at bits `12 b .. 12 b + 12`.
    pub dc_out: Vec<T>,
}

impl<T: Copy> BlockCols<T> {
    pub fn coef_bits(&self) -> Vec<T> {
        self.coef.iter().flatten().copied().collect()
    }
    pub fn win_bits(&self) -> Vec<T> {
        self.win.iter().flatten().copied().collect()
    }
}

/// One MCU instance: the component of each block, and the scan tables.
#[derive(Clone, Debug)]
pub struct McuSchema {
    pub components: Vec<usize>,
    pub tables: ScanTables,
}

impl McuSchema {
    /// MCU of the given block components.
    pub fn new(components: Vec<usize>, tables: ScanTables) -> Self {
        Self { components, tables }
    }
    /// 4:2:0 interleaving: four luminance blocks, then Cb, then Cr.
    pub fn yuv420(tables: ScanTables) -> Self {
        Self::new(vec![0, 0, 0, 0, 1, 2], tables)
    }
    /// 4:2:2 interleaving (H=2, V=1): two luminance blocks, then Cb, then Cr.
    pub fn yuv422(tables: ScanTables) -> Self {
        Self::new(vec![0, 0, 1, 2], tables)
    }
    /// A single luminance block (the block circuit).
    pub fn single_block(tables: ScanTables) -> Self {
        Self::new(vec![0], tables)
    }
}

fn word<V: ColumnVisitor>(v: &mut V, name: &str, role: ColumnRole) -> Vec<V::Value> {
    v.bits(name, role, 128, 128)
}

fn wit<V: ColumnVisitor>(v: &mut V, name: String, n: usize) -> Vec<V::Value> {
    if n == 0 { Vec::new() } else { v.bits(&name, ColumnRole::Witness, n, 1) }
}

/// Compile-time F_2 subspace factorization of AC slot `k`'s `(run, size)` Huffman table.
///
/// Because `XOR_{i = 0}^{R - 1} run_i = 1` holds on every slot (`R = runs_at(k)`), eliminating
/// `run_{R - 1} = 1 XOR XOR_{i < R - 1} run_i` rewrites every slot output (`emit`, 5-bit `len`,
/// `max_len` codeword bits, `max_len` mask bits) in column `j` (`size = 1..=10`) as
/// `F(R - 1, j) * size_j XOR ((u_{F,j} . run[0..R - 1]) AND size_j)`. Taking the reduced
/// row-echelon basis of `{u_{F,j}}_F` per `j` cuts the 160-AND `run x size` crossbar to its
/// exact per-size F_2 rank (`95` ANDs at `R = 16` on Annex K luma, `94` on chroma; `0` at `k = 1`).
struct AcSlotPlan {
    r_states: usize,
    max_len: usize,
    /// Per `j_idx` (`0..10`), reduced row-echelon basis `(mask, pivot_bit)` in `F_2^{R - 1}`.
    basis: [Vec<(u16, u8)>; AC_MAG_BITS],
    /// Per `j_idx`, `F_f(R - 1, j)` across the `1 + 5 + 2 * max_len` slot functions.
    top_bits: [Vec<bool>; AC_MAG_BITS],
    /// Per `j_idx`, `(R - 1)`-bit difference mask `F_f(i, j) ^ F_f(R - 1, j)` per function.
    diff_masks: [Vec<u16>; AC_MAG_BITS],
    /// Per `j_idx`, bitmask of `i in 0..R` where symbol `(i, j)` is undefined in `ac`.
    undef_runs: [u16; AC_MAG_BITS],
}

impl AcSlotPlan {
    fn build(k: usize, ac: &HuffTable) -> Self {
        let r_states = runs_at(k);
        let has_zrl = (16..63).contains(&k);
        let mut max_len = 0usize;
        for i in 0..r_states {
            for j in 1..=AC_MAG_BITS {
                if let Some((_, cl)) = ac.code((i as u8) << 4 | j as u8) {
                    max_len = max_len.max(cl as usize + j);
                }
            }
        }
        if has_zrl && let Some((_, cl)) = ac.code(0xF0) {
            max_len = max_len.max(cl as usize);
        }
        if let Some((_, cl)) = ac.code(0x00) {
            max_len = max_len.max(cl as usize);
        }
        assert!(max_len <= WIN_BITS, "token longer than the window");

        let n_fns = 6 + 2 * max_len;
        let eval_entry = |i: usize, j: usize, f: usize| -> bool {
            let Some((code, cl)) = ac.code((i as u8) << 4 | j as u8) else {
                return false;
            };
            let total = cl as usize + j;
            if f == 0 {
                true
            } else if f < 6 {
                let t = f - 1;
                (total >> t) & 1 == 1
            } else if f < 6 + max_len {
                let p = f - 6;
                p >= j && p < total && ((code >> (p - j)) & 1) == 1
            } else {
                let p = f - 6 - max_len;
                total > p
            }
        };

        let mut basis: [Vec<(u16, u8)>; AC_MAG_BITS] = std::array::from_fn(|_| Vec::new());
        let mut top_bits: [Vec<bool>; AC_MAG_BITS] = std::array::from_fn(|_| Vec::with_capacity(n_fns));
        let mut diff_masks: [Vec<u16>; AC_MAG_BITS] = std::array::from_fn(|_| Vec::with_capacity(n_fns));
        let mut undef_runs = [0u16; AC_MAG_BITS];

        for j_idx in 0..AC_MAG_BITS {
            let j = j_idx + 1;
            for i in 0..r_states {
                if ac.code((i as u8) << 4 | j as u8).is_none() {
                    undef_runs[j_idx] |= 1u16 << i;
                }
            }
            let mut rref: Vec<(u16, u8)> = Vec::new();
            for f in 0..n_fns {
                let top = eval_entry(r_states - 1, j, f);
                let mut u = 0u16;
                for i in 0..r_states - 1 {
                    if eval_entry(i, j, f) != top {
                        u |= 1u16 << i;
                    }
                }
                top_bits[j_idx].push(top);
                diff_masks[j_idx].push(u);

                let mut x = u;
                for &(b_vec, piv) in &rref {
                    if (x >> piv) & 1 == 1 {
                        x ^= b_vec;
                    }
                }
                if x != 0 {
                    let piv = (15 - x.leading_zeros()) as u8;
                    for (b_vec, _) in &mut rref {
                        if (*b_vec >> piv) & 1 == 1 {
                            *b_vec ^= x;
                        }
                    }
                    let pos = rref.partition_point(|&(_, p)| p > piv);
                    rref.insert(pos, (x, piv));
                }
            }
            #[cfg(debug_assertions)]
            for &u in &diff_masks[j_idx] {
                let recon = rref.iter().fold(0u16, |acc, &(b_vec, piv)| {
                    if (u >> piv) & 1 == 1 { acc ^ b_vec } else { acc }
                });
                debug_assert_eq!(recon, u, "RREF decomposition mismatch");
            }
            basis[j_idx] = rref;
        }

        Self { r_states, max_len, basis, top_bits, diff_masks, undef_runs }
    }
}

impl ColumnSchema for McuSchema {
    type Cols<T> = McuCols<T>;

    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> McuCols<V::Value> {
        let ctl = word(v, "ctl", ColumnRole::Input);
        let state_in = word(v, "state_in", ColumnRole::Input);
        let mut inputs = Vec::new();
        for b in 0..self.components.len() {
            let coef: Vec<_> = (0..COEF_WORDS)
                .map(|w| word(v, &format!("b{b}.coef{w}"), ColumnRole::Input))
                .collect();
            let win: Vec<_> = (0..WIN_WORDS)
                .map(|w| word(v, &format!("b{b}.win{w}"), ColumnRole::Input))
                .collect();
            inputs.push((coef, win));
        }
        let mut blocks = Vec::new();
        for (b, (coef, win)) in inputs.into_iter().enumerate() {
            let ac_tab = &self.tables.per_component[self.components[b]].ac;
            let p = format!("b{b}");
            let dc = DcSlotCols {
                npre: wit(v, format!("{p}.s0.npre"), DC_MAG_BITS - 1),
                amp: wit(v, format!("{p}.s0.amp"), DC_MAG_BITS - 1),
                dc_carry: wit(v, format!("{p}.s0.dc_carry"), DC_BITS),
                carry: wit(v, format!("{p}.s0.carry"), OFF_BITS - 1),
                end: wit(v, format!("{p}.s0.end"), OFF_BITS),
            };
            let ac = (1..64)
                .map(|k| {
                    let plan = AcSlotPlan::build(k, ac_tab);
                    let q = format!("{p}.s{k}");
                    let npre = wit(v, format!("{q}.npre"), AC_MAG_BITS - 1);
                    let amp = wit(v, format!("{q}.amp"), AC_MAG_BITS - 1);
                    let nsuf = (k < 63).then(|| v.bit(&format!("{q}.nsuf"), ColumnRole::Witness));
                    let lines = (0..AC_MAG_BITS)
                        .map(|j_idx| wit(v, format!("{q}.line{j_idx}"), plan.basis[j_idx].len()))
                        .collect();
                    let zrl =
                        (16..63).contains(&k).then(|| v.bit(&format!("{q}.zrl"), ColumnRole::Witness));
                    let emit = v.bit(&format!("{q}.emit"), ColumnRole::Witness);
                    let run_next =
                        if k < 63 { wit(v, format!("{q}.run_next"), runs_at(k) - 1) } else { Vec::new() };
                    let carry = wit(v, format!("{q}.carry"), OFF_BITS - 1);
                    let end = wit(v, format!("{q}.end"), OFF_BITS);
                    AcSlotCols { npre, amp, nsuf, lines, zrl, emit, run_next, carry, end }
                })
                .collect();
            blocks.push(BlockCols { coef, win, dc, ac });
        }
        let state_out = word(v, "state_out", ColumnRole::Output);
        let dc_out = word(v, "dc_out", ColumnRole::Output);
        McuCols { ctl, state_in, blocks, state_out, dc_out }
    }
}

/// Row ranges recorded while building, attributed to (block, slot); slot 64 = block glue.
#[derive(Default, Debug, Clone)]
pub struct Tally {
    pub segments: Vec<(std::ops::Range<usize>, usize, usize)>,
}

struct Scope<'a> {
    b: &'a mut CircuitBuilder,
    tally: &'a mut Tally,
}

impl Scope<'_> {
    fn track<R>(&mut self, block: usize, slot: usize, f: impl FnOnce(&mut CircuitBuilder) -> R) -> R {
        let start = self.b.row_count();
        let r = f(self.b);
        let end = self.b.row_count();
        if end > start {
            self.tally.segments.push((start..end, block, slot));
        }
        r
    }
}

pub(crate) fn not(b: &mut CircuitBuilder, x: impl Into<LinearExpr>) -> LinearExpr {
    let one = b.one();
    b.xor2(one, x)
}

pub(crate) fn xor_all(b: &mut CircuitBuilder, terms: &[LinearExpr]) -> LinearExpr {
    match terms.len() {
        0 => b.zero(),
        1 => terms[0],
        _ => b.xor(terms.iter().copied()),
    }
}

/// Prefix-OR from the most significant magnitude bit down: `P_i = OR_{t >= i} m_t`, built as
/// `NOT P_i = NOT m_i AND NOT P_{i+1}`, one AND per bit below the top. `P_0` is the nonzero
/// flag, `P_i XOR P_{i+1}` is the one-hot size category `i + 1`, and `P_i` is the amplitude
/// mask bit `i`.
fn prefix_or(b: &mut CircuitBuilder, mag: &[Var], npre: &[Var]) -> Vec<LinearExpr> {
    let n = mag.len();
    let mut p = vec![b.zero(); n + 1];
    p[n - 1] = mag[n - 1].into();
    for i in (0..n - 1).rev() {
        let lhs = not(b, mag[i]);
        let rhs = not(b, p[i + 1]);
        b.define_and(npre[i], lhs, rhs);
        p[i] = not(b, npre[i]);
    }
    p
}

/// Amplitude bits: `m_i XOR (sign AND P_i)`, the magnitude for a positive value and its
/// ones' complement within `size` bits for a negative one. `sign AND P_0 = sign` because zero
/// has the canonical positive sign.
fn amplitude(b: &mut CircuitBuilder, sign: Var, mag: &[Var], p: &[LinearExpr], amp: &[Var]) -> Vec<LinearExpr> {
    let mut out = vec![b.xor2(mag[0], sign)];
    for i in 1..mag.len() {
        b.define_and(amp[i - 1], sign, p[i]);
        out.push(b.xor2(mag[i], amp[i - 1]));
    }
    out
}

/// One symbol line with its constant token shape.
#[derive(Clone, Copy)]
struct Line {
    expr: LinearExpr,
    code: u16,
    code_len: u8,
    size: u8,
}

impl Line {
    fn len(&self) -> usize {
        self.code_len as usize + self.size as usize
    }
    /// Code bit at window position `p` (amplitude positions excluded).
    fn code_bit(&self, p: usize) -> bool {
        let s = self.size as usize;
        p >= s && p < self.len() && (self.code >> (p - s)) & 1 == 1
    }
}

/// Token length bits, token bits, the mask constraint and the end offset for one slot.
/// Returns the end offset.
fn emit_token(
    b: &mut CircuitBuilder,
    lines: &[Line],
    amp: &[LinearExpr],
    win: &[Var],
    offset: &[LinearExpr],
    carry: &[Var],
    end: &[Var],
) -> Vec<LinearExpr> {
    let max_len = lines.iter().map(Line::len).max().unwrap_or(0);
    assert!(max_len <= WIN_BITS, "token longer than the window");
    for p in 0..max_len {
        let mask: Vec<LinearExpr> = lines.iter().filter(|l| l.len() > p).map(|l| l.expr).collect();
        let mut tok: Vec<LinearExpr> =
            lines.iter().filter(|l| l.code_bit(p)).map(|l| l.expr).collect();
        if p < amp.len() {
            tok.push(amp[p]);
        }
        tok.push(win[p].into());
        let mask = xor_all(b, &mask);
        let diff = xor_all(b, &tok);
        b.assert_zero_product(mask, diff);
    }
    let len: Vec<LinearExpr> = (0..5)
        .map(|t| {
            let terms: Vec<LinearExpr> =
                lines.iter().filter(|l| l.len() >> t & 1 == 1).map(|l| l.expr).collect();
            xor_all(b, &terms)
        })
        .collect();
    add_offset(b, offset, &len, carry, end)
}

/// `end = offset + len` mod 2^28 for a 5-bit `len`: full adders on bits 0..4, half adders
/// above. Wraparound past 2^28 across an MCU's monotone offset chain (total added bits per
/// MCU <= 384 * 26 = 9,984 << 2^27) is ruled out by a single MSB check in [`eval_mcu`].
fn add_offset(
    b: &mut CircuitBuilder,
    offset: &[LinearExpr],
    len: &[LinearExpr],
    carry: &[Var],
    end: &[Var],
) -> Vec<LinearExpr> {
    let mut c = b.zero();
    for i in 0..OFF_BITS {
        let l = if i < len.len() { len[i] } else { b.zero() };
        let s = b.xor3(offset[i], l, c);
        b.define_linear(end[i], s);
        if i + 1 == OFF_BITS {
            // Top carry out of bit 27 is caught at the MCU boundary (`offset_in[27] & ~offset_out[27] = 0`).
        } else if i == 0 {
            b.define_and(carry[0], offset[0], l);
            c = carry[0].into();
        } else if i < len.len() {
            // majority(o, l, c) = ((o ^ c) & (l ^ c)) ^ c
            let x = b.xor2(offset[i], c);
            let y = b.xor2(l, c);
            b.define_and(carry[i], x, y);
            c = b.xor2(carry[i], c);
        } else {
            b.define_and(carry[i], offset[i], c);
            c = carry[i].into();
        }
    }
    end.iter().map(|&v| v.into()).collect()
}

fn send_token(b: &mut CircuitBuilder, end: &[Var], win: &[Var], selector: Var, block: usize, slot: usize) {
    let sel = b.column_selector(selector);
    let one = b.one();
    b.interaction(
        TOKEN_CHANNEL,
        "token",
        InteractionDirection::Send,
        [
            InteractionField::column_bits("end", end.iter().copied()),
            InteractionField::column_bits("window", win.iter().copied()),
        ],
        [one],
        sel,
        InteractionScope::new("mcu", block * 64 + slot),
    );
}

/// Everything one block contributes; returns the outgoing offset and the block's DC value.
#[allow(clippy::too_many_arguments)]
fn eval_block(
    s: &mut Scope<'_>,
    bi: usize,
    cols: &BlockCols<Var>,
    tab: &ComponentTables,
    active: Var,
    offset_in: Vec<LinearExpr>,
    pred: &[LinearExpr],
    dc_out: &[Var],
) -> (Vec<LinearExpr>, Vec<LinearExpr>) {
    let coef = cols.coef_bits();
    let win = cols.win_bits();
    let sign = |k: usize| coef[coef_bit(k)];
    let mag = |k: usize, n: usize| coef[coef_bit(k) + 1..coef_bit(k) + 1 + n].to_vec();
    let w = |k: usize| win[WIN_BITS * k..WIN_BITS * (k + 1)].to_vec();

    // ---- DC slot: the committed value is the difference to the predictor. ----
    let dc = &cols.dc;
    let (offset, dc_value) = s.track(bi, 0, |b| {
        let m = mag(0, DC_MAG_BITS);
        let p = prefix_or(b, &m, &dc.npre);
        let nz = p[0];
        // Zero has the positive sign.
        let nnz = not(b, nz);
        b.assert_zero_product(sign(0), nnz);
        // An inactive instance carries a zero difference and all-zero AC coefficients, so it
        // emits nothing and passes offset and predictors through unchanged.
        let inactive = not(b, active);
        b.assert_zero_product(inactive, nz);
        let amp = amplitude(b, sign(0), &m, &p, &dc.amp);
        // Size lines: category 0 is `active AND NOT nz`, which equals `active XOR nz` because
        // nz implies active; category j is `P_{j-1} XOR P_j`.
        let mut lines = Vec::new();
        for size in 0..=DC_MAG_BITS {
            let expr = if size == 0 { b.xor2(active, nz) } else { b.xor2(p[size - 1], p[size]) };
            match tab.dc.code(size as u8) {
                Some((code, code_len)) => lines.push(Line { expr, code, code_len, size: size as u8 }),
                None => {
                    b.assert_zero(expr);
                }
            }
        }
        let offset = emit_token(b, &lines, &amp, &w(0), &offset_in, &dc.carry, &dc.end);
        // DC = pred + diff, diff = (-1)^sign * mag = (mag XOR sign) + sign in 13-bit two's
        // complement; the result must fit in 12 bits (bit 12 equals bit 11).
        let mut c: LinearExpr = sign(0).into();
        let mut sum = Vec::new();
        for i in 0..=DC_BITS {
            let a = pred[i.min(DC_BITS - 1)];
            let d: LinearExpr = if i < DC_MAG_BITS { b.xor2(m[i], sign(0)) } else { sign(0).into() };
            sum.push(b.xor3(a, d, c));
            if i < DC_BITS {
                let x = b.xor2(a, c);
                let y = b.xor2(d, c);
                b.define_and(dc.dc_carry[i], x, y);
                c = b.xor2(dc.dc_carry[i], c);
            }
        }
        let top = b.xor2(sum[DC_BITS], sum[DC_BITS - 1]);
        b.assert_zero(top);
        for i in 0..DC_BITS {
            b.define_linear(dc_out[i], sum[i]);
        }
        (offset, dc_out.iter().map(|&v| v.into()).collect::<Vec<LinearExpr>>())
    });
    send_token(s.b, &dc.end, &w(0), active, bi, 0);

    // ---- AC slots, pass 1: size, amplitude, canonical zero. ----
    let mut p_all = vec![Vec::new(); 64];
    let mut amp_all = vec![Vec::new(); 64];
    for k in 1..64 {
        let c = &cols.ac[k - 1];
        let (p, amp) = s.track(bi, k, |b| {
            let m = mag(k, AC_MAG_BITS);
            let p = prefix_or(b, &m, &c.npre);
            let nnz = not(b, p[0]);
            b.assert_zero_product(sign(k), nnz);
            let amp = amplitude(b, sign(k), &m, &p, &c.amp);
            (p, amp)
        });
        p_all[k] = p;
        amp_all[k] = amp;
    }

    // ---- Pass 2: suffix flags s_k = OR_{j >= k} nz_j, with s_0 = active. ----
    let mut suf = vec![s.b.zero(); 65];
    suf[63] = p_all[63][0];
    for k in (1..63).rev() {
        let nsuf = cols.ac[k - 1].nsuf.unwrap();
        suf[k] = s.track(bi, k, |b| {
            let lhs = not(b, p_all[k][0]);
            let rhs = not(b, suf[k + 1]);
            b.define_and(nsuf, lhs, rhs);
            not(b, nsuf)
        });
    }
    suf[0] = active.into();
    s.track(bi, 64, |b| {
        let inactive = not(b, active);
        b.assert_zero_product(inactive, suf[1]);
    });

    // ---- Pass 3: run counter, subspace-factored symbol lines, tokens, offsets. ----
    let mut run: Vec<LinearExpr> = vec![s.b.one().into()];
    let mut offset = offset;
    for k in 1..64 {
        let plan = AcSlotPlan::build(k, &tab.ac);
        let c = &cols.ac[k - 1];
        let p = &p_all[k];
        let nz = p[0];
        let wk = w(k);
        let (new_offset, new_run) = s.track(bi, k, |b| {
            let size: Vec<LinearExpr> = (1..=AC_MAG_BITS).map(|j| b.xor2(p[j - 1], p[j])).collect();
            debug_assert_eq!(run.len(), plan.r_states);
            for j_idx in 0..AC_MAG_BITS {
                let undef = plan.undef_runs[j_idx];
                if undef != 0 {
                    for (i, &r_expr) in run.iter().enumerate() {
                        if (undef >> i) & 1 == 1 {
                            b.assert_zero_product(r_expr, size[j_idx]);
                        }
                    }
                }
                for (r_idx, &(b_mask, _piv)) in plan.basis[j_idx].iter().enumerate() {
                    let terms: Vec<LinearExpr> = (0..plan.r_states - 1)
                        .filter(|&i| (b_mask >> i) & 1 == 1)
                        .map(|i| run[i])
                        .collect();
                    let lhs = xor_all(b, &terms);
                    b.define_and(c.lines[j_idx][r_idx], lhs, size[j_idx]);
                }
            }

            let mut specials: Vec<Line> = Vec::with_capacity(2);
            // ZRL at a zero slot reached with run 15 when a later coefficient is nonzero:
            // NOT nz_k AND s_{k+1} = s_k XOR nz_k.
            if let Some(z) = c.zrl {
                let later = b.xor2(suf[k], nz);
                b.define_and(z, run[15], later);
                match tab.ac.code(0xF0) {
                    Some((code, code_len)) => specials.push(Line { expr: z.into(), code, code_len, size: 0 }),
                    None => {
                        b.assert_zero(z);
                    }
                }
            }
            // EOB at the first slot after the last nonzero: s_{k-1} AND NOT s_k, which is
            // s_{k-1} XOR s_k because the suffix flags are monotone.
            let eob = b.xor2(suf[k - 1], suf[k]);
            match tab.ac.code(0x00) {
                Some((code, code_len)) => specials.push(Line { expr: eob, code, code_len, size: 0 }),
                None => {
                    b.assert_zero(eob);
                }
            }

            let push_ac_terms = |f: usize, terms: &mut Vec<LinearExpr>| {
                for j_idx in 0..AC_MAG_BITS {
                    if plan.top_bits[j_idx][f] {
                        terms.push(size[j_idx]);
                    }
                    let u = plan.diff_masks[j_idx][f];
                    if u != 0 {
                        for (r_idx, &(_b_mask, piv)) in plan.basis[j_idx].iter().enumerate() {
                            if (u >> piv) & 1 == 1 {
                                terms.push(c.lines[j_idx][r_idx].into());
                            }
                        }
                    }
                }
            };

            let mut terms: Vec<LinearExpr> = Vec::with_capacity(32);
            push_ac_terms(0, &mut terms);
            terms.extend(specials.iter().map(|l| l.expr));
            let emit = xor_all(b, &terms);
            b.define_linear(c.emit, emit);

            for pos in 0..plan.max_len {
                terms.clear();
                push_ac_terms(6 + plan.max_len + pos, &mut terms);
                terms.extend(specials.iter().filter(|l| l.len() > pos).map(|l| l.expr));
                let mask = xor_all(b, &terms);

                terms.clear();
                push_ac_terms(6 + pos, &mut terms);
                terms.extend(specials.iter().filter(|l| l.code_bit(pos)).map(|l| l.expr));
                if pos < amp_all[k].len() {
                    terms.push(amp_all[k][pos]);
                }
                terms.push(wk[pos].into());
                let diff = xor_all(b, &terms);
                b.assert_zero_product(mask, diff);
            }

            let len: Vec<LinearExpr> = (0..5)
                .map(|t| {
                    terms.clear();
                    push_ac_terms(1 + t, &mut terms);
                    terms.extend(specials.iter().filter(|l| (l.len() >> t) & 1 == 1).map(|l| l.expr));
                    xor_all(b, &terms)
                })
                .collect();
            let off = add_offset(b, &offset, &len, &c.carry, &c.end);

            // Next run state: `run_next[i] = run[i] AND NOT nz` for `i < R - 1`, and
            // `stay_{R - 1} = NOT nz XOR XOR_{i < R - 1} run_next[i]` from `XOR_i run[i] = 1`.
            let mut next = Vec::new();
            if k < 63 {
                let nnz = not(b, nz);
                for (i, &v) in c.run_next.iter().enumerate() {
                    b.define_and(v, run[i], nnz);
                }
                let n_next = runs_at(k + 1);
                next.reserve(n_next);
                if plan.r_states < 16 {
                    next.push(nz);
                    next.extend(c.run_next.iter().map(|&v| LinearExpr::from(v)));
                    terms.clear();
                    terms.push(nnz);
                    terms.extend(c.run_next.iter().map(|&v| LinearExpr::from(v)));
                    next.push(xor_all(b, &terms));
                } else {
                    terms.clear();
                    terms.push(b.one().into());
                    terms.extend(c.run_next.iter().map(|&v| LinearExpr::from(v)));
                    next.push(xor_all(b, &terms));
                    next.extend(c.run_next.iter().map(|&v| LinearExpr::from(v)));
                }
            }
            (off, next)
        });
        send_token(s.b, &c.end, &wk, c.emit, bi, k);
        offset = new_offset;
        run = new_run;
    }
    (offset, dc_value)
}

/// Build the MCU relation.
pub fn eval_mcu(schema: &McuSchema, b: &mut CircuitBuilder, cols: &McuCols<Var>, tally: &mut Tally) {
    assert!(
        schema.components.len().saturating_mul(64 * 31) <= (1usize << (OFF_BITS - 1)),
        "MCU has too many blocks for single-MSB 28-bit wraparound detection"
    );
    let active = cols.ctl[0];
    let offset_in_msb: LinearExpr = cols.state_in[ST_OFFSET + OFF_BITS - 1].into();
    let mut offset: Vec<LinearExpr> = cols.state_in[ST_OFFSET..ST_OFFSET + OFF_BITS]
        .iter()
        .map(|&v| v.into())
        .collect();
    let mut pred: Vec<Vec<LinearExpr>> = (0..3)
        .map(|c| cols.state_in[st_pred(c)..st_pred(c) + DC_BITS].iter().map(|&v| v.into()).collect())
        .collect();
    let mut s = Scope { b, tally };
    for (bi, &comp) in schema.components.iter().enumerate() {
        let (off, dc) = eval_block(
            &mut s,
            bi,
            &cols.blocks[bi],
            &schema.tables.per_component[comp],
            active,
            offset,
            &pred[comp],
            &cols.dc_out[DC_BITS * bi..DC_BITS * (bi + 1)],
        );
        offset = off;
        pred[comp] = dc;
    }
    let offset_out_msb = offset[OFF_BITS - 1];
    s.track(0, 64, |b| {
        let not_out_msb = not(b, offset_out_msb);
        b.assert_zero_product(offset_in_msb, not_out_msb);
    });
    let b = s.b;
    let used = DC_BITS * schema.components.len();
    for i in used..128 {
        let z = b.zero();
        b.define_linear(cols.dc_out[i], z);
    }
    for i in 0..128 {
        let e = if i < OFF_BITS {
            offset[i]
        } else if i < st_pred(3) {
            let c = (i - OFF_BITS) / DC_BITS;
            pred[c][(i - OFF_BITS) % DC_BITS]
        } else {
            b.zero()
        };
        b.define_linear(cols.state_out[i], e);
    }
}

/// A compiled MCU circuit with its resolved column ids.
pub struct McuCircuit {
    pub schema: McuSchema,
    pub compiled: CompiledColumns<McuSchema>,
    pub ids: McuCols<ValueId>,
    pub tally: Tally,
}

impl McuCircuit {
    pub fn build(schema: McuSchema) -> Self {
        let mut tally = Tally::default();
        let sc = schema.clone();
        let compiled = CircuitBuilder::compile(schema.clone(), |b, cols| eval_mcu(&sc, b, cols, &mut tally));
        let ids = compiled.columns();
        Self { schema, compiled, ids, tally }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::{lowered_size, stats};

    #[test]
    fn subspace_compaction_reduces_mcu_below_k17() {
        let m420 = McuCircuit::build(McuSchema::yuv420(ScanTables::annex_k()));
        let s = stats(m420.compiled.circuit());
        let (_, useful_bits) = lowered_size(m420.compiled.circuit());
        let k_log = (useful_bits.next_power_of_two().trailing_zeros() as usize).max(7);
        // Baseline before subspace compaction + MCU-boundary MSB check:
        // 82,028 authored constraints, 135,813 lowered useful bits (k_log = 18).
        assert!(
            s.constraints() < 66_000,
            "expected < 66,000 authored constraints per 4:2:0 MCU, got {}",
            s.constraints()
        );
        assert!(
            useful_bits <= (1 << 17),
            "expected <= 131,072 useful bits (k_log <= 17), got {useful_bits}"
        );
        assert_eq!(k_log, 17);
    }

    #[test]
    fn in_mcu_offset_wraparound_rejected() {
        use crate::eval::{Program, set, set_uint};
        use crate::witness::{encode_block, window};

        let tables = ScanTables::annex_k();
        let m420 = McuCircuit::build(McuSchema::yuv420(tables.clone()));
        let prog = Program::new(m420.compiled.circuit());
        let ids = &m420.ids;

        // Build a concrete 6-block 4:2:0 MCU where every block emits tokens (4 Y blocks of
        // DC(0)+AC(0/1)+EOB = 2+3+4 = 9 bits each, 2 C blocks of DC(0)+EOB = 2+2 = 4 bits each;
        // total in-MCU bit increment Delta = 4 * 9 + 2 * 4 = 44 bits).
        let mut block_coefs = [[0i16; 64]; 6];
        for blk in &mut block_coefs[..4] {
            blk[1] = 1;
        }
        let mut bit_buf: Vec<u8> = Vec::new();
        let mut push_tok = |val: u32, len: u8| {
            // Right-aligned token: bit `len - 1 - t` is `t`-th stream bit.
            for t in (0..len).rev() {
                bit_buf.push(((val >> t) & 1) as u8);
            }
        };
        let mut block_toks = Vec::with_capacity(6);
        let mut delta = 0usize;
        for (bi, &comp) in m420.schema.components.iter().enumerate() {
            let toks = encode_block(&block_coefs[bi], &tables.per_component[comp]).unwrap();
            for tok in toks.iter().flatten() {
                push_tok(tok.value, tok.len);
                delta += tok.len as usize;
            }
            block_toks.push(toks);
        }
        assert_eq!(delta, 44);
        while !bit_buf.len().is_multiple_of(8) {
            bit_buf.push(1);
        }
        let stream: Vec<u8> = bit_buf
            .chunks(8)
            .map(|c| c.iter().enumerate().fold(0u8, |acc, (i, &b)| acc | (b << (7 - i))))
            .collect();

        let eval_at_offset_in = |offset_in: u32| -> bool {
            let mut v = prog.blank();
            set(&mut v, ids.ctl[0], 0, true);
            set_uint(&mut v, &ids.state_in[..OFF_BITS], 0, offset_in as u64);
            let mut cur_end = offset_in as usize;
            for (bi, blk) in block_coefs.iter().enumerate() {
                let bc = &ids.blocks[bi];
                let coef = bc.coef_bits();
                let win = bc.win_bits();
                for k in 0..64 {
                    let o = coef_bit(k);
                    let nm = if k == 0 { DC_MAG_BITS } else { AC_MAG_BITS };
                    set(&mut v, coef[o], 0, blk[k] < 0);
                    set_uint(&mut v, &coef[o + 1..o + 1 + nm], 0, blk[k].unsigned_abs() as u64);
                    let w_val = if let Some(tok) = block_toks[bi][k] {
                        cur_end = (cur_end + tok.len as usize) & ((1usize << OFF_BITS) - 1);
                        let mask = (1u32 << tok.len) - 1;
                        (window(&stream, delta.min(cur_end)) & !mask) | (tok.value & mask)
                    } else {
                        0
                    };
                    set_uint(&mut v, &win[WIN_BITS * k..WIN_BITS * (k + 1)], 0, w_val as u64);
                }
            }
            let failures = prog.run(&mut v);
            // `prog.run` derives every And/Materialize witness bit honestly mod 2^28, so
            // `prog.check` agrees with `failures`: only a Constraint row can reject.
            assert_eq!(prog.check(&v).any(1), failures.any(1));
            !failures.any(1)
        };

        let cap = 1u32 << OFF_BITS;
        let d = delta as u32;
        // 1. Exact non-wrapping ceiling (`offset_in + delta == 2^28 - 1`): must be accepted.
        assert!(
            eval_at_offset_in(cap - 1 - d),
            "honest offset reaching 2^28 - 1 without wrapping must pass"
        );
        // 2. Wraparound on the final emitting slot (`offset_in + delta == 2^28`): rejected.
        assert!(
            !eval_at_offset_in(cap - d),
            "wraparound on the final slot of the MCU must be rejected"
        );
        // 3. Wraparound strictly mid-MCU (`offset_in = 2^28 - 20`, wrapping inside block 2): rejected.
        assert!(
            !eval_at_offset_in(cap - 20),
            "mid-MCU offset wraparound inside block 2 must be rejected"
        );
        // 4. Wraparound on the very first slot (`offset_in = 2^28 - 1`, wrapping at block 0 DC): rejected.
        assert!(
            !eval_at_offset_in(cap - 1),
            "first-slot offset wraparound must be rejected"
        );
    }
}
