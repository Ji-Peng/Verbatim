//! Token-compacted entropy-coding circuits: [`McuScanCircuit`] and [`TokenRowCircuit`].
//!
//! Splits baseline-JPEG entropy checking into two uniform Boolean circuits connected across
//! [`SCAN_CHANNEL`] (`"ecs-scan"`):
//! 1. [`McuScanCircuit`] (one instance per spatial MCU): checks DC/AC sign-magnitude canonicality,
//!    DC prediction, upward suffix flags, and a 4-bit binary zero-run counter, emitting
//!    `(key, is_dc, comp, sym, amp)` on [`SCAN_CHANNEL`] **only** when a slot emits a token;
//! 2. [`TokenRowCircuit`] (`TOK_BATCH = 31` packed token slots per row across `ceil(T_max / 31)`
//!    rows): receives `(key, is_dc, comp, sym, amp)` on [`SCAN_CHANNEL`] when `tok_act = 1`,
//!    enforces monotone `tok_act`, `comp < 3`, table-derived symbol validity across all three
//!    `Y`/`Cb`/`Cr` [`ScanTables`] components, strict scan-order increase via 9-bit non-negative
//!    gaps `key_t = key_{t-1} + has_prev + delta_t` with a batch-hoisted 29-bit MSB wraparound
//!    check, full 27-bit (`WIN_BITS`) DC/AC Huffman window checking (including DC `p >= 22` and
//!    `win[26]`), and 28-bit bitstream offset chaining with a batch-hoisted MSB wraparound check.

use flock_core::circuit::boolean::{
    CircuitBuilder, ColumnRole, ColumnSchema, ColumnVisitor, CompiledColumns, LinearExpr, ValueId,
    Var,
};

use crate::tables::{ComponentTables, HuffTable, ScanTables};
use crate::token::{
    AC_MAG_BITS, COEF_WORDS, DC_BITS, DC_MAG_BITS, OFF_BITS, WIN_BITS, coef_bit, not, st_pred,
    xor_all,
};

/// Internal channel linking [`McuScanCircuit`] token emissions to [`TokenRowCircuit`] slots.
pub const SCAN_CHANNEL: &str = "ecs-scan";
/// Bit width of the MCU index inside a scan key (`2^20 = 1,048,576` MCUs).
pub const MCU_ORD_BITS: usize = 20;
/// Bit width of the intra-MCU slot index `64 * block + slot` (`< 384` for `1..=6` blocks/MCU,
/// keeping `slot_ord = 511` strictly reserved for restart-interval boundary keys).
pub const SLOT_ORD_BITS: usize = 9;
/// Maximum number of `8x8` blocks per MCU supported by [`McuScanCircuit`] (`1..=6`, covering
/// `4:4:4`, `4:2:2`, and `4:2:0` YCbCr scans while guaranteeing `slot_ord <= 383 < 511` so
/// MCU slots never collide with `key_rst(k) = (m << 9) | 511`).
pub const MAX_MCU_SCAN_BLOCKS: usize = 6;
/// Total bit width of `key = (mcu_ord << 9) | slot_ord`, whose unsigned integer order equals
/// strict lexicographic JPEG scan order `(mcu_ord, block, slot)`.
pub const SCAN_KEY_BITS: usize = SLOT_ORD_BITS + MCU_ORD_BITS;

/// Number of tokens packed into a single [`TokenRowCircuit`] row (`2` slots at `nu = 16` for
/// 12.5 MP camera photos, keeping total Send ports `<= 512` so `BitBus::c_bits == 9`, and `<= 93`
/// committed words/row = `<= 3.00` words/token).
pub const TOK_BATCH: usize = 31;
/// Bit width of the non-negative scan-key gap `delta_t = key_t - key_{t-1} - has_prev_t`
/// (`1 <= key_t - key_{t-1} <= 511` across every baseline JPEG with `1 <= B <= 6` blocks/MCU,
/// including `key_rst(k) = (m << 9) | 511` restart-boundary alignment keys).
pub const SCAN_DELTA_BITS: usize = 9;

/// Per-token bit offsets inside the packed `tok_in` stream (for `min_len >= 2` tables such as
/// Annex K; custom `min_len == 1` tables widen `pad_in` from `25` to `26` bits via
/// [`TokenRowSchema::tok_in_bits`]).
pub const TOK_IN_ACT: usize = 0;
pub const TOK_IN_IS_DC: usize = 1;
pub const TOK_IN_COMP: usize = 2; // 2..4 (2 bits: 0 = Y, 1 = Cb, 2 = Cr)
pub const TOK_IN_SYM: usize = 4; // 4..12 (8 bits)
pub const TOK_IN_AMP: usize = 12; // 12..23 (11 bits)
pub const TOK_IN_DELTA: usize = 23; // 23..32 (9 bits)
pub const TOK_IN_PAD: usize = 32; // 32..57 (25 bits for p = 2..27 when min_len >= 2; 26 bits when min_len == 1)
pub const TOK_IN_BITS: usize = 57;
/// Canonical `sym` byte (`hi = 0, lo = 12`) placed on inactive (`tok_act = 0`) slots so
/// `dc_lo`, `ac_lo`, `ac_eob`, and `ac_zrl` all vanish (`len = 0`) without per-bit `len_act` gates.
pub const TOK_INACTIVE_SYM: u8 = 0x0C;
/// Number of 128-bit `Input` words holding `TOK_BATCH` packed Annex-K token inputs (`14` words).
pub const TOK_BATCH_WORDS: usize = (TOK_BATCH * TOK_IN_BITS).div_ceil(128);
/// Maximum number of 128-bit `Input` words holding `TOK_BATCH` packed token inputs across all
/// baseline Huffman tables (`15` words when `min_len == 1` widens `tok_in_bits` to `58`).
pub const MAX_TOK_BATCH_WORDS: usize = (TOK_BATCH * (TOK_IN_BITS + 1)).div_ceil(128);

/// Logical `SCAN_CHANNEL` tuple coordinates (`0..29` = `key`, `29` = `is_dc`, `30` = `comp[0]`,
/// `31..39` = `sym[0..8]`, `39..50` = `amp[0..11]`, `50` = `comp[1]`).
pub const SCAN_LOGICAL_IS_DC: u32 = SCAN_KEY_BITS as u32; // 29
pub const SCAN_LOGICAL_COMP0: u32 = SCAN_LOGICAL_IS_DC + 1; // 30
pub const SCAN_LOGICAL_SYM: u32 = SCAN_LOGICAL_COMP0 + 1; // 31..39
pub const SCAN_LOGICAL_AMP: u32 = SCAN_LOGICAL_SYM + 8; // 39..50
pub const SCAN_LOGICAL_COMP1: u32 = SCAN_LOGICAL_AMP + DC_MAG_BITS as u32; // 50

/// `state_in` / `state_out` bit layout for [`TokenRowCircuit`].
pub const TOK_ST_OFF: usize = 0; // 0..28 (28 bits)
pub const TOK_ST_KEY: usize = OFF_BITS; // 28..57 (29 bits)
pub const TOK_ST_INACTIVE: usize = OFF_BITS + SCAN_KEY_BITS; // 57
pub const TOK_ST_HAS_PREV: usize = TOK_ST_INACTIVE + 1; // 58

/// Tight upper bound `T_max(N, M)` on emitted MCU tokens for an active baseline-JPEG grid of
/// `mcu_count` MCUs with block component indices `components` (`0` = luma, `1..=2` = chroma) and
/// `n_destuffed` destuffed ECS bytes under ITU-T T.81 Annex K tables (Lemma 2.1).
pub fn max_emitted_tokens(components: &[usize], mcu_count: usize, n_destuffed: usize) -> usize {
    let n_y = components.iter().filter(|&&c| c == 0).count();
    let n_c = components.len() - n_y;
    let max_slots = 64usize.saturating_mul(components.len()).saturating_mul(mcu_count);
    let slack = (n_y + 2 * n_c).saturating_mul(mcu_count);
    let bound = (8usize.saturating_mul(n_destuffed).saturating_add(slack)) / 3;
    max_slots.min(bound)
}

/// Number of [`TokenRowCircuit`] batch rows needed under Annex K tables.
pub fn token_batch_rows(components: &[usize], mcu_count: usize, n_destuffed: usize) -> usize {
    max_emitted_tokens(components, mcu_count, n_destuffed).div_ceil(TOK_BATCH)
}

/// Number of [`TokenRowCircuit`] batch rows needed under Annex K tables with `expected_restarts`
/// interior restart-boundary alignment slots (`Lemma 2.1 + K`).
pub fn token_dri_batch_rows(
    components: &[usize],
    mcu_count: usize,
    n_destuffed: usize,
    expected_restarts: usize,
) -> usize {
    max_emitted_tokens(components, mcu_count, n_destuffed)
        .saturating_add(expected_restarts)
        .div_ceil(TOK_BATCH)
        .max(1)
}

/// Exact maximum excess `max_{(t_b, l_b)} (w * t_b - l_b)` over all valid 64-coefficient baseline
/// block tokenizations `(t_b tokens, l_b bits)` of one component table for integer weight `w >= 1`.
fn max_block_token_excess(ct: &ComponentTables, w: i128) -> i128 {
    let l_dc_min = (0..=DC_MAG_BITS as u8)
        .filter_map(|s| ct.dc.code(s).map(|(_, cl)| (cl + s) as i128))
        .min()
        .expect("validated ScanTables component has at least one DC symbol");
    let l_eob = ct.ac.code(0x00).map(|(_, cl)| cl as i128);
    let l_zrl = ct.ac.code(0xF0).map(|(_, cl)| cl as i128);
    let l_nz_min = (0..16u8)
        .flat_map(|r| {
            (1..=AC_MAG_BITS as u8)
                .filter_map(move |s| ct.ac.code((r << 4) | s).map(|(_, cl)| (cl + s) as i128))
        })
        .min();

    let mut best: Option<i128> = None;
    let mut consider = |val: i128| {
        best = Some(best.map_or(val, |b| b.max(val)));
    };

    // 1. All-zero AC coefficients (`EOB` emitted at slot 1).
    if let Some(le) = l_eob {
        consider((w - l_dc_min) + (w - le));
    }

    // 2. Last nonzero AC at slot `1..=62`, terminated by `EOB` at `last_nz + 1` (`0..=3` `ZRL`s,
    //    `t_nz` in `1..=62 - 16 * z`).
    if let (Some(le), Some(lnz)) = (l_eob, l_nz_min) {
        let z_max = if l_zrl.is_some() { 3 } else { 0 };
        let lz = l_zrl.unwrap_or(0);
        for z in 0..=z_max {
            let t_nz = if w > lnz { 62 - 16 * z } else { 1 };
            consider((w - l_dc_min) + (w - le) + z * (w - lz) + t_nz * (w - lnz));
        }
    }

    // 3. Slot 63 nonzero (`no EOB`, `0..=3` `ZRL`s, `t_nz` in `max(1, 4 - z)..=63 - 16 * z`).
    if let Some(lnz) = l_nz_min {
        let z_max = if l_zrl.is_some() { 3 } else { 0 };
        let lz = l_zrl.unwrap_or(0);
        for z in 0..=z_max {
            let t_nz_min = (4 - z).max(1);
            let t_nz_max = 63 - 16 * z;
            let t_nz = if w > lnz { t_nz_max } else { t_nz_min };
            consider((w - l_dc_min) + z * (w - lz) + t_nz * (w - lnz));
        }
    }

    best.expect("validated ScanTables component has at least one terminating AC symbol")
}

/// Minimum number of coded bits emitted by any valid 64-coefficient baseline block under `ct`.
pub fn min_bits_per_block(ct: &ComponentTables) -> usize {
    let l_dc_min = (0..=DC_MAG_BITS as u8)
        .filter_map(|s| ct.dc.code(s).map(|(_, cl)| (cl + s) as usize))
        .min()
        .expect("validated ScanTables component has at least one DC symbol");
    let l_eob = ct.ac.code(0x00).map(|(_, cl)| cl as usize);
    let l_zrl = ct.ac.code(0xF0).map(|(_, cl)| cl as usize);
    let l_nz_min = (0..16u8)
        .flat_map(|r| {
            (1..=AC_MAG_BITS as u8)
                .filter_map(move |s| ct.ac.code((r << 4) | s).map(|(_, cl)| (cl + s) as usize))
        })
        .min();

    let mut min_ac: Option<usize> = l_eob;
    if let Some(lnz) = l_nz_min {
        let z_max = if l_zrl.is_some() { 3usize } else { 0 };
        let lz = l_zrl.unwrap_or(0);
        for z in 0..=z_max {
            let t_nz_min = 4usize.saturating_sub(z).max(1);
            let bits = z * lz + t_nz_min * lnz;
            min_ac = Some(min_ac.map_or(bits, |cur| cur.min(bits)));
        }
    }
    l_dc_min + min_ac.expect("validated ScanTables component has at least one terminating AC symbol")
}

/// Minimum number of coded bits emitted by one valid MCU with block component layout `components`
/// under validated `tables`.
pub fn min_bits_per_mcu(tables: &ScanTables, components: &[usize]) -> usize {
    validate_scan_tables(tables);
    components
        .iter()
        .map(|&c| min_bits_per_block(&tables.per_component[c]))
        .sum()
}

/// Tight public upper bound `T_max` on emitted MCU tokens for arbitrary baseline-JPEG
/// [`ScanTables`], derived solely from public `(tables, components, mcu_count, n_destuffed)`.
///
/// Preserves exact integer equality with [`max_emitted_tokens`] when `tables == ScanTables::annex_k()`,
/// and otherwise minimizes `floor((8 * n_destuffed + mcu_count * sum_b E_{comp(b)}(w)) / w)` across
/// integer weights `w in 1..=WIN_BITS`.
pub fn max_emitted_tokens_for_tables(
    tables: &ScanTables,
    components: &[usize],
    mcu_count: usize,
    n_destuffed: usize,
) -> usize {
    validate_scan_tables(tables);
    if *tables == ScanTables::annex_k() {
        return max_emitted_tokens(components, mcu_count, n_destuffed);
    }
    let max_slots = 64usize.saturating_mul(components.len()).saturating_mul(mcu_count);
    if mcu_count == 0 || components.is_empty() {
        return 0;
    }
    let mut best = max_slots as u128;
    let bits_avail = 8i128 * (n_destuffed as i128);
    let m = mcu_count as i128;
    for w in 1..=WIN_BITS as i128 {
        let per_comp: [i128; 3] =
            std::array::from_fn(|c| max_block_token_excess(&tables.per_component[c], w));
        let e_mcu: i128 = components.iter().map(|&c| per_comp[c]).sum();
        let numer = (bits_avail + m * e_mcu).max(0) as u128;
        let bound = numer / (w as u128);
        if bound < best {
            best = bound;
        }
    }
    best.min(max_slots as u128) as usize
}

/// Number of [`TokenRowCircuit`] batch rows needed under arbitrary baseline [`ScanTables`].
pub fn token_batch_rows_for_tables(
    tables: &ScanTables,
    components: &[usize],
    mcu_count: usize,
    n_destuffed: usize,
) -> usize {
    max_emitted_tokens_for_tables(tables, components, mcu_count, n_destuffed)
        .div_ceil(TOK_BATCH)
        .max(1)
}

/// Number of [`TokenRowCircuit`] batch rows needed under arbitrary baseline [`ScanTables`] with
/// `expected_restarts` interior restart-boundary alignment slots.
pub fn token_dri_batch_rows_for_tables(
    tables: &ScanTables,
    components: &[usize],
    mcu_count: usize,
    n_destuffed: usize,
    expected_restarts: usize,
) -> usize {
    max_emitted_tokens_for_tables(tables, components, mcu_count, n_destuffed)
        .saturating_add(expected_restarts)
        .div_ceil(TOK_BATCH)
        .max(1)
}

/// Expected `(len, code << size)` for a defined `(comp, is_dc, sym)` token in `tables` (`None` if
/// `comp >= 3` or `sym` is undefined in `tables.per_component[comp]`).
pub fn token_expected_code_win(
    tables: &ScanTables,
    comp: usize,
    is_dc: bool,
    sym: u8,
) -> Option<(u8, u32)> {
    let ct = tables.per_component.get(comp)?;
    if is_dc {
        if sym > DC_MAG_BITS as u8 {
            return None;
        }
        let (code, cl) = ct.dc.code(sym)?;
        Some((cl + sym, (code as u32) << sym))
    } else {
        let lo = sym & 0xF;
        if !((1..=AC_MAG_BITS as u8).contains(&lo) || sym == 0x00 || sym == 0xF0) {
            return None;
        }
        let (code, cl) = ct.ac.code(sym)?;
        Some((cl + lo, (code as u32) << lo))
    }
}

fn validate_dc_huff_table(dc: &HuffTable, ctx: &str) -> Result<(), String> {
    let mut any_dc = false;
    for sym in 0..=u8::MAX {
        if let Some((code, cl)) = dc.code(sym) {
            if sym > DC_MAG_BITS as u8 {
                return Err(format!("{ctx} DC defines symbol {sym} > {DC_MAG_BITS}"));
            }
            if !(1..=16).contains(&cl) {
                return Err(format!("{ctx} DC symbol {sym} has invalid code length {cl}"));
            }
            if (code as u32) >= (1u32 << cl) {
                return Err(format!("{ctx} DC symbol {sym} code 0x{code:x} >= 2^{cl}"));
            }
            let total = cl as usize + sym as usize;
            if total > WIN_BITS {
                return Err(format!(
                    "{ctx} DC symbol {sym} total length {total} > {WIN_BITS}"
                ));
            }
            any_dc = true;
        }
    }
    if !any_dc {
        return Err(format!("{ctx} DC table has no defined symbols"));
    }
    Ok(())
}

fn validate_ac_huff_table(ac: &HuffTable, ctx: &str) -> Result<(), String> {
    let mut any_ac = false;
    let mut any_ac_terminating = false;
    for sym in 0..=u8::MAX {
        if let Some((code, cl)) = ac.code(sym) {
            let lo = sym & 0xF;
            let is_nz = (1..=AC_MAG_BITS as u8).contains(&lo);
            let valid_cat = is_nz || sym == 0x00 || sym == 0xF0;
            if !valid_cat {
                return Err(format!("{ctx} AC defines non-baseline symbol 0x{sym:02x}"));
            }
            if !(1..=16).contains(&cl) {
                return Err(format!("{ctx} AC symbol 0x{sym:02x} has invalid code length {cl}"));
            }
            if (code as u32) >= (1u32 << cl) {
                return Err(format!(
                    "{ctx} AC symbol 0x{sym:02x} code 0x{code:x} >= 2^{cl}"
                ));
            }
            let total = cl as usize + lo as usize;
            if total > WIN_BITS {
                return Err(format!(
                    "{ctx} AC symbol 0x{sym:02x} total length {total} > {WIN_BITS}"
                ));
            }
            any_ac = true;
            if is_nz || sym == 0x00 {
                any_ac_terminating = true;
            }
        }
    }
    if !any_ac {
        return Err(format!("{ctx} AC table has no defined symbols"));
    }
    if !any_ac_terminating {
        return Err(format!(
            "{ctx} AC table defines only ZRL (0xF0) and cannot terminate a block"
        ));
    }
    Ok(())
}

/// Validate a single raw `DHT` `(BITS, HUFFVAL)` entry against both canonical T.81 Annex C rules
/// (`sum(BITS) == HUFFVAL.len()`, no oversubscription or all-ones codeword, unique symbols) and
/// baseline T.81 Table B.5 symbol-domain / non-emptiness invariants.
pub fn try_validate_dht_entry(
    is_dc: bool,
    bits: &[u8; 16],
    vals: &[u8],
) -> Result<HuffTable, String> {
    let tbl = HuffTable::try_from_bits_vals(bits, vals)?;
    if is_dc {
        validate_dc_huff_table(&tbl, "DHT")?;
    } else {
        validate_ac_huff_table(&tbl, "DHT")?;
    }
    Ok(tbl)
}

/// Non-panicking validation of all baseline [`ScanTables`] soundness invariants:
/// - Every component `0..3` defines at least one DC symbol and at least one terminating AC symbol
///   (`0x00` EOB or a nonzero `(run, size)` symbol with `size in 1..=10`);
/// - DC tables define no symbol outside `0..=11`, and every defined entry has `1 <= cl <= 16`,
///   `code < 2^cl`, and `cl + sym <= WIN_BITS` (`27`);
/// - AC tables define no symbol outside `{0x00, 0xF0} U {(r << 4) | s : 0 <= r < 16, 1 <= s <= 10}`,
///   and every defined entry has `1 <= cl <= 16`, `code < 2^cl`, and `cl + s <= WIN_BITS` (`27`).
pub fn try_validate_scan_tables(tables: &ScanTables) -> Result<(), String> {
    for (c_idx, ct) in tables.per_component.iter().enumerate() {
        let ctx = format!("ScanTables component {c_idx}");
        validate_dc_huff_table(&ct.dc, &ctx)?;
        validate_ac_huff_table(&ct.ac, &ctx)?;
    }
    Ok(())
}

/// Validate all build-time soundness invariants of [`ScanTables`], panicking on invalid tables.
pub fn validate_scan_tables(tables: &ScanTables) {
    if let Err(e) = try_validate_scan_tables(tables) {
        panic!("{e}");
    }
}

/// Fallible validation of all build-time soundness invariants of [`McuScanSchema`]:
/// `1 <= components.len() <= 6` (`slot_ord <= 383 < 511`, `12 * B <= 72 <= 128`, keeping
/// `slot_ord = 511` strictly disjoint from `key_rst(k) = (m << 9) | 511`), and every component
/// index lies in `0..3`.
pub fn try_validate_mcu_scan_schema(schema: &McuScanSchema) -> Result<(), String> {
    if !(1..=MAX_MCU_SCAN_BLOCKS).contains(&schema.components.len())
        || schema.components.len().saturating_mul(DC_BITS) > 128
    {
        return Err(format!(
            "McuScan block count {} must lie in 1..={MAX_MCU_SCAN_BLOCKS} (slot_ord < 384; slot_ord = 511 is reserved for restart boundaries)",
            schema.components.len()
        ));
    }
    if schema.components.iter().any(|&c| c >= 3) {
        return Err(format!(
            "McuScan component index out of range 0..3: {:?}",
            schema.components
        ));
    }
    Ok(())
}

/// Validate all build-time soundness invariants of [`McuScanSchema`], panicking on invalid schemas.
pub fn validate_mcu_scan_schema(schema: &McuScanSchema) {
    if let Err(e) = try_validate_mcu_scan_schema(schema) {
        panic!("{e}");
    }
}

// ---------------------------------------------------------------------------
// Canonical F_2 linear form for zero-column BitBus port descriptors
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LinForm {
    pub const_one: bool,
    pub vars: Vec<ValueId>,
}

impl LinForm {
    pub fn zero() -> Self {
        Self { const_one: false, vars: Vec::new() }
    }

    pub fn one() -> Self {
        Self { const_one: true, vars: Vec::new() }
    }

    pub fn from_const(bit: bool) -> Self {
        Self { const_one: bit, vars: Vec::new() }
    }

    pub fn var(v: ValueId) -> Self {
        Self { const_one: false, vars: vec![v] }
    }

    pub fn not(&self) -> Self {
        Self { const_one: !self.const_one, vars: self.vars.clone() }
    }

    pub fn xor_assign(&mut self, other: &Self) {
        self.const_one ^= other.const_one;
        if other.vars.is_empty() {
            return;
        }
        if self.vars.is_empty() {
            self.vars = other.vars.clone();
            return;
        }
        let mut merged = Vec::with_capacity(self.vars.len() + other.vars.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.vars.len() && j < other.vars.len() {
            let (a, b) = (self.vars[i], other.vars[j]);
            if a.index() < b.index() {
                merged.push(a);
                i += 1;
            } else if b.index() < a.index() {
                merged.push(b);
                j += 1;
            } else {
                i += 1;
                j += 1;
            }
        }
        merged.extend_from_slice(&self.vars[i..]);
        merged.extend_from_slice(&other.vars[j..]);
        self.vars = merged;
    }

    pub fn xor2(a: &Self, b: &Self) -> Self {
        let mut out = a.clone();
        out.xor_assign(b);
        out
    }
}

/// Port descriptor expressing each tuple coordinate directly as a [`LinForm`] of committed bits.
#[derive(Clone, Debug)]
pub struct LinearPortDesc {
    pub selector: ValueId,
    pub coords: Vec<(u32, LinForm)>,
}

fn word<V: ColumnVisitor>(v: &mut V, name: &str, role: ColumnRole) -> Vec<V::Value> {
    v.bits(name, role, 128, 128)
}

fn wit<V: ColumnVisitor>(v: &mut V, name: String, n: usize) -> Vec<V::Value> {
    if n == 0 { Vec::new() } else { v.bits(&name, ColumnRole::Witness, n, 1) }
}

const fn ac_run_carry_bits(k: usize) -> usize {
    if k >= 16 && k < 63 {
        3
    } else if k >= 5 && k < 16 {
        2
    } else if k >= 3 && k < 5 {
        1
    } else {
        0
    }
}

const fn ac_run_active_bits(k: usize) -> usize {
    let max_r = if k - 1 < 15 { k - 1 } else { 15 };
    if max_r == 0 {
        0
    } else {
        (usize::BITS - max_r.leading_zeros()) as usize
    }
}

const fn ac_run_next_bits(k: usize) -> usize {
    if k >= 63 { 0 } else { ac_run_active_bits(k + 1) }
}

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

fn prefix_or_forms(mag: &[ValueId], npre: &[ValueId]) -> Vec<LinForm> {
    let n = mag.len();
    let mut p = vec![LinForm::zero(); n + 1];
    p[n - 1] = LinForm::var(mag[n - 1]);
    for i in (0..n - 1).rev() {
        p[i] = LinForm::var(npre[i]).not();
    }
    p
}

// ---------------------------------------------------------------------------
// 1. McuScanCircuit: spatial zero-run scanner (one row per MCU)
// ---------------------------------------------------------------------------

pub struct ScanDcCols<T> {
    pub npre: Vec<T>,
    pub amp_and: Vec<T>,
    pub dc_carry: Vec<T>,
    pub clean: T,
}

pub struct ScanAcCols<T> {
    pub npre: Vec<T>,
    pub amp_and: Vec<T>,
    pub nsuf: Option<T>,
    pub r_carry: Vec<T>,
    pub zrl: Option<T>,
    pub emit: T,
    pub sym_hi: Vec<T>,
    pub r_next: Vec<T>,
}

pub struct ScanBlockCols<T> {
    pub coef: Vec<Vec<T>>,
    pub dc: ScanDcCols<T>,
    pub ac: Vec<ScanAcCols<T>>,
}

impl<T: Copy> ScanBlockCols<T> {
    pub fn coef_bits(&self) -> Vec<T> {
        self.coef.iter().flatten().copied().collect()
    }
}

pub struct McuScanCols<T> {
    /// Bit 0 = `active`; bits `1..1 + MCU_ORD_BITS` = `mcu_ord` (used in standalone `Program`
    /// evaluation; `JpegCircuit` supplies `mcu_ord` statically via `RowTag` on `BitBus`).
    pub ctl: Vec<T>,
    /// Three 12-bit DC predictors `pred[0..3]` at `st_pred(0..3)` (`bits 28..64`).
    pub state_in: Vec<T>,
    pub blocks: Vec<ScanBlockCols<T>>,
    pub inact_chain: Vec<T>,
    pub top_chain: Vec<T>,
    pub state_out: Vec<T>,
    pub dc_out: Vec<T>,
}

#[derive(Clone, Debug)]
pub struct McuScanSchema {
    pub components: Vec<usize>,
}

impl McuScanSchema {
    pub fn try_new(components: Vec<usize>) -> Result<Self, String> {
        let s = Self { components };
        try_validate_mcu_scan_schema(&s)?;
        Ok(s)
    }
    pub fn new(components: Vec<usize>) -> Self {
        Self::try_new(components).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn yuv420() -> Self {
        Self::new(vec![0, 0, 0, 0, 1, 2])
    }
    pub fn yuv422() -> Self {
        Self::new(vec![0, 0, 1, 2])
    }
}

impl ColumnSchema for McuScanSchema {
    type Cols<T> = McuScanCols<T>;

    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> McuScanCols<V::Value> {
        validate_mcu_scan_schema(self);
        let ctl = word(v, "ctl", ColumnRole::Input);
        let state_in = word(v, "state_in", ColumnRole::Input);
        let coef_inputs: Vec<Vec<_>> = (0..self.components.len())
            .map(|b| (0..COEF_WORDS).map(|w| word(v, &format!("b{b}.coef{w}"), ColumnRole::Input)).collect())
            .collect();
        let blocks = coef_inputs
            .into_iter()
            .enumerate()
            .map(|(b, coef)| {
                let p = format!("b{b}");
                let dc = ScanDcCols {
                    npre: wit(v, format!("{p}.s0.npre"), DC_MAG_BITS - 1),
                    amp_and: wit(v, format!("{p}.s0.amp_and"), DC_MAG_BITS - 1),
                    dc_carry: wit(v, format!("{p}.s0.dc_carry"), DC_BITS),
                    clean: v.bit(&format!("{p}.s0.clean"), ColumnRole::Witness),
                };
                let ac = (1..64)
                    .map(|k| {
                        let q = format!("{p}.s{k}");
                        ScanAcCols {
                            npre: wit(v, format!("{q}.npre"), AC_MAG_BITS - 1),
                            amp_and: wit(v, format!("{q}.amp_and"), AC_MAG_BITS - 1),
                            nsuf: (k < 63).then(|| v.bit(&format!("{q}.nsuf"), ColumnRole::Witness)),
                            r_carry: wit(v, format!("{q}.rc"), ac_run_carry_bits(k)),
                            zrl: (16..63).contains(&k).then(|| v.bit(&format!("{q}.zrl"), ColumnRole::Witness)),
                            emit: v.bit(&format!("{q}.emit"), ColumnRole::Witness),
                            sym_hi: wit(v, format!("{q}.sym_hi"), ac_run_active_bits(k)),
                            r_next: wit(v, format!("{q}.r_next"), ac_run_next_bits(k)),
                        }
                    })
                    .collect();
                ScanBlockCols { coef, dc, ac }
            })
            .collect();
        let inact_chain = wit(v, "inact_chain".into(), self.components.len().saturating_sub(1));
        let top_chain = wit(v, "top_chain".into(), self.components.len().saturating_sub(1));
        let state_out = word(v, "state_out", ColumnRole::Output);
        let dc_out = word(v, "dc_out", ColumnRole::Output);
        McuScanCols { ctl, state_in, blocks, inact_chain, top_chain, state_out, dc_out }
    }
}

pub fn eval_mcu_scan(schema: &McuScanSchema, b: &mut CircuitBuilder, cols: &McuScanCols<Var>) {
    validate_mcu_scan_schema(schema);
    let active = cols.ctl[0];
    let inactive = not(b, active);
    let mut pred: Vec<Vec<LinearExpr>> = (0..3)
        .map(|c| cols.state_in[st_pred(c)..st_pred(c) + DC_BITS].iter().map(|&v| v.into()).collect())
        .collect();

    let mut all_clean: LinearExpr = b.one().into();
    let mut all_top_ok: LinearExpr = b.one().into();

    for (bi, &comp) in schema.components.iter().enumerate() {
        let blk = &cols.blocks[bi];
        let coef = blk.coef_bits();
        let sign = |k: usize| coef[coef_bit(k)];
        let mag = |k: usize, n: usize| coef[coef_bit(k) + 1..coef_bit(k) + 1 + n].to_vec();

        // ---- DC slot (k = 0) ----
        let dc = &blk.dc;
        let m0 = mag(0, DC_MAG_BITS);
        let p0 = prefix_or(b, &m0, &dc.npre);
        let nz0 = p0[0];
        let nnz0 = not(b, nz0);
        b.assert_zero_product(sign(0), nnz0);

        for i in 1..DC_MAG_BITS {
            b.define_and(dc.amp_and[i - 1], sign(0), p0[i]);
        }

        // 13-bit two's-complement predictor update: `dc_val = pred + (-1)^sign * mag`.
        let mut c_pred: LinearExpr = sign(0).into();
        let mut sum = Vec::with_capacity(DC_BITS + 1);
        for i in 0..=DC_BITS {
            let a = pred[comp][i.min(DC_BITS - 1)];
            let d: LinearExpr = if i < DC_MAG_BITS { b.xor2(m0[i], sign(0)) } else { sign(0).into() };
            sum.push(b.xor3(a, d, c_pred));
            if i < DC_BITS {
                let x = b.xor2(a, c_pred);
                let y = b.xor2(d, c_pred);
                b.define_and(dc.dc_carry[i], x, y);
                c_pred = b.xor2(dc.dc_carry[i], c_pred);
            }
        }
        let top = b.xor2(sum[DC_BITS], sum[DC_BITS - 1]);
        let top_ok = not(b, top);
        if bi == 0 {
            all_top_ok = top_ok;
        } else {
            let tc = cols.top_chain[bi - 1];
            b.define_and(tc, all_top_ok, top_ok);
            all_top_ok = tc.into();
        }
        let dc_slice = &cols.dc_out[DC_BITS * bi..DC_BITS * (bi + 1)];
        for i in 0..DC_BITS {
            b.define_linear(dc_slice[i], sum[i]);
        }
        pred[comp] = dc_slice.iter().map(|&v| v.into()).collect();

        // ---- AC pass 1: prefix-OR, canonical zero, amplitude ANDs ----
        let mut p_all = vec![Vec::new(); 64];
        for k in 1..64 {
            let ac = &blk.ac[k - 1];
            let mk = mag(k, AC_MAG_BITS);
            let pk = prefix_or(b, &mk, &ac.npre);
            let nnzk = not(b, pk[0]);
            b.assert_zero_product(sign(k), nnzk);

            for i in 1..AC_MAG_BITS {
                b.define_and(ac.amp_and[i - 1], sign(k), pk[i]);
            }
            p_all[k] = pk;
        }

        // ---- AC pass 2: upward suffix flags `suf[k] = OR_{j >= k} nz_j` ----
        let mut suf = vec![b.zero(); 65];
        suf[63] = p_all[63][0];
        for k in (1..63).rev() {
            let nsuf = blk.ac[k - 1].nsuf.unwrap();
            let lhs = not(b, p_all[k][0]);
            let rhs = not(b, suf[k + 1]);
            b.define_and(nsuf, lhs, rhs);
            suf[k] = not(b, nsuf);
        }
        suf[0] = active.into();
        let nsuf1 = not(b, suf[1]);
        b.define_and(dc.clean, nnz0, nsuf1);
        if bi == 0 {
            all_clean = dc.clean.into();
        } else {
            let ic = cols.inact_chain[bi - 1];
            b.define_and(ic, all_clean, dc.clean);
            all_clean = ic.into();
        }

        // ---- AC pass 3: 4-bit binary run counter `r4` & `emit` selector ----
        let mut r4 = [b.zero(); 4];
        for k in 1..64 {
            let ac = &blk.ac[k - 1];
            let nz = p_all[k][0];
            let n_act = ac_run_active_bits(k);

            let c1 = if !ac.r_carry.is_empty() {
                b.define_and(ac.r_carry[0], r4[0], r4[1]);
                ac.r_carry[0].into()
            } else {
                b.zero()
            };
            let c2 = if ac.r_carry.len() >= 2 {
                b.define_and(ac.r_carry[1], c1, r4[2]);
                ac.r_carry[1].into()
            } else {
                b.zero()
            };
            let is_r15 = if ac.r_carry.len() >= 3 {
                b.define_and(ac.r_carry[2], c2, r4[3]);
                ac.r_carry[2].into()
            } else {
                b.zero()
            };

            let zrl_expr = if let Some(z) = ac.zrl {
                let later = b.xor2(suf[k], nz);
                b.define_and(z, is_r15, later);
                z.into()
            } else {
                b.zero()
            };
            let eob_expr = b.xor2(suf[k - 1], suf[k]);
            let emit_expr = b.xor3(nz, zrl_expr, eob_expr);
            b.define_linear(ac.emit, emit_expr);

            for bit_idx in 0..n_act {
                b.define_and(ac.sym_hi[bit_idx], r4[bit_idx], suf[k]);
            }

            if k < 63 {
                let nnz = not(b, nz);
                let inc: [LinearExpr; 4] = [
                    not(b, r4[0]),
                    b.xor2(r4[1], r4[0]),
                    b.xor2(r4[2], c1),
                    b.xor2(r4[3], c2),
                ];
                let mut next_r4 = [b.zero(); 4];
                for bit_idx in 0..ac.r_next.len() {
                    b.define_and(ac.r_next[bit_idx], nnz, inc[bit_idx]);
                    next_r4[bit_idx] = ac.r_next[bit_idx].into();
                }
                r4 = next_r4;
            }
        }
    }

    let not_clean = not(b, all_clean);
    b.assert_zero_product(inactive, not_clean);
    let any_top_bad = not(b, all_top_ok);
    b.assert_zero(any_top_bad);

    let used_dc = DC_BITS * schema.components.len();
    for i in used_dc..128 {
        let z = b.zero();
        b.define_linear(cols.dc_out[i], z);
    }
    for i in 0..128 {
        let e = if i >= OFF_BITS && i < st_pred(3) {
            pred[(i - OFF_BITS) / DC_BITS][(i - OFF_BITS) % DC_BITS]
        } else {
            b.zero()
        };
        b.define_linear(cols.state_out[i], e);
    }
}

/// Build the `64 * B` `SCAN_CHANNEL` Send port descriptors for [`McuScanCircuit`].
/// Logical coordinates: `0..29` = `key`, `29` = `is_dc`, `30` = `comp & 1`, `31..39` = `sym`,
/// `39..50` = `amp`, `50` = `(comp >> 1) & 1`.
pub fn mcu_scan_port_descs(
    schema: &McuScanSchema,
    cols: &McuScanCols<ValueId>,
    include_ctl_mcu_ord: bool,
) -> Vec<LinearPortDesc> {
    validate_mcu_scan_schema(schema);
    let active = cols.ctl[0];
    let mut ports = Vec::with_capacity(64 * schema.components.len());

    let size_nibble_forms = |p: &[LinForm], n_mag: usize| -> [LinForm; 4] {
        let sizes: Vec<LinForm> = (1..=n_mag).map(|j| LinForm::xor2(&p[j - 1], &p[j])).collect();
        std::array::from_fn(|bit_idx| {
            let mut acc = LinForm::zero();
            for j in 1..=n_mag {
                if (j >> bit_idx) & 1 == 1 {
                    acc.xor_assign(&sizes[j - 1]);
                }
            }
            acc
        })
    };

    for (bi, &comp) in schema.components.iter().enumerate() {
        let comp0 = (comp & 1) == 1;
        let comp1 = ((comp >> 1) & 1) == 1;
        let blk = &cols.blocks[bi];
        let coef = blk.coef_bits();
        let sign = |k: usize| coef[coef_bit(k)];
        let mag = |k: usize, n: usize| coef[coef_bit(k) + 1..coef_bit(k) + 1 + n].to_vec();

        // DC slot (`k = 0`).
        let slot0 = 64 * bi;
        let m0 = mag(0, DC_MAG_BITS);
        let p0 = prefix_or_forms(&m0, &blk.dc.npre);
        let sym0_lo = size_nibble_forms(&p0, DC_MAG_BITS);
        let mut coords0 = Vec::with_capacity(51);
        for t in 0..SLOT_ORD_BITS {
            coords0.push((t as u32, LinForm::from_const((slot0 >> t) & 1 == 1)));
        }
        if include_ctl_mcu_ord {
            for t in 0..MCU_ORD_BITS {
                coords0.push(((SLOT_ORD_BITS + t) as u32, LinForm::var(cols.ctl[1 + t])));
            }
        }
        coords0.push((SCAN_LOGICAL_IS_DC, LinForm::one()));
        coords0.push((SCAN_LOGICAL_COMP0, LinForm::from_const(comp0)));
        coords0.push((SCAN_LOGICAL_COMP1, LinForm::from_const(comp1)));
        for u in 0..4 {
            coords0.push((SCAN_LOGICAL_SYM + u as u32, sym0_lo[u].clone()));
        }
        coords0.push((
            SCAN_LOGICAL_AMP,
            LinForm::xor2(&LinForm::var(m0[0]), &LinForm::var(sign(0))),
        ));
        for i in 1..DC_MAG_BITS {
            coords0.push((
                SCAN_LOGICAL_AMP + i as u32,
                LinForm::xor2(&LinForm::var(m0[i]), &LinForm::var(blk.dc.amp_and[i - 1])),
            ));
        }
        ports.push(LinearPortDesc { selector: active, coords: coords0 });

        // AC slots (`k = 1..64`).
        for k in 1..64 {
            let slot_ord = 64 * bi + k;
            let ac = &blk.ac[k - 1];
            let mk = mag(k, AC_MAG_BITS);
            let pk = prefix_or_forms(&mk, &ac.npre);
            let sym_lo = size_nibble_forms(&pk, AC_MAG_BITS);
            let n_act = ac_run_active_bits(k);

            let mut coords = Vec::with_capacity(51);
            for t in 0..SLOT_ORD_BITS {
                coords.push((t as u32, LinForm::from_const((slot_ord >> t) & 1 == 1)));
            }
            if include_ctl_mcu_ord {
                for t in 0..MCU_ORD_BITS {
                    coords.push(((SLOT_ORD_BITS + t) as u32, LinForm::var(cols.ctl[1 + t])));
                }
            }
            coords.push((SCAN_LOGICAL_COMP0, LinForm::from_const(comp0)));
            coords.push((SCAN_LOGICAL_COMP1, LinForm::from_const(comp1)));
            for u in 0..4 {
                coords.push((SCAN_LOGICAL_SYM + u as u32, sym_lo[u].clone()));
            }
            for u in 0..n_act {
                coords.push((SCAN_LOGICAL_SYM + 4 + u as u32, LinForm::var(ac.sym_hi[u])));
            }
            coords.push((
                SCAN_LOGICAL_AMP,
                LinForm::xor2(&LinForm::var(mk[0]), &LinForm::var(sign(k))),
            ));
            for i in 1..AC_MAG_BITS {
                coords.push((
                    SCAN_LOGICAL_AMP + i as u32,
                    LinForm::xor2(&LinForm::var(mk[i]), &LinForm::var(ac.amp_and[i - 1])),
                ));
            }
            ports.push(LinearPortDesc { selector: ac.emit, coords });
        }
    }
    ports
}

pub struct McuScanCircuit {
    pub schema: McuScanSchema,
    pub compiled: CompiledColumns<McuScanSchema>,
    pub ids: McuScanCols<ValueId>,
}

impl McuScanCircuit {
    pub fn build(schema: McuScanSchema) -> Self {
        validate_mcu_scan_schema(&schema);
        let sc = schema.clone();
        let compiled = CircuitBuilder::compile(schema.clone(), |b, cols| eval_mcu_scan(&sc, b, cols));
        let ids = compiled.columns();
        Self { schema, compiled, ids }
    }
}

// ---------------------------------------------------------------------------
// 2. TokenRowCircuit: 31 packed tokens per row, supporting arbitrary ScanTables
// ---------------------------------------------------------------------------

/// Number of combined table functions evaluated per component:
/// - `0..5`: 5-bit total length `len[0..5]` (`1..=27`)
/// - `5..32`: 27-bit shifted codeword `code_win[0..27]` (covering full `WIN_BITS = 27`, DC `p >= 22` & `win[26]`)
/// - `32`: `ac_defined` (`1` iff `ac.code(sym).is_some()`)
const N_COMP_FUNCS: usize = 5 + WIN_BITS + 1; // 33

struct JointTablePlan {
    same_chroma: bool,
    basis: [Vec<(u16, u8)>; AC_MAG_BITS],
    top_bits: [[[bool; N_COMP_FUNCS]; AC_MAG_BITS]; 3],
    diff_masks: [[[u16; N_COMP_FUNCS]; AC_MAG_BITS]; 3],
    comp1_diff: [bool; N_COMP_FUNCS],
    comp2_diff: [bool; N_COMP_FUNCS],
    dc_def_diff1: bool,
    dc_def_diff2: bool,
    min_p_free: usize,
    max_p_masked: usize,
    mask_eq_code: [bool; WIN_BITS],
}

impl JointTablePlan {
    fn build(tables: &ScanTables) -> Self {
        validate_scan_tables(tables);
        let same_chroma = tables.per_component[1] == tables.per_component[2];
        let n_tabs = if same_chroma { 2 } else { 3 };

        let eval_ac_entry = |ac: &HuffTable, i: usize, j: usize, f: usize| -> bool {
            let Some((code, cl)) = ac.code((i as u8) << 4 | j as u8) else {
                return false;
            };
            if f == 32 {
                return true;
            }
            let total = cl as usize + j;
            if f < 5 {
                (total >> f) & 1 == 1
            } else {
                let p = f - 5;
                p >= j && p < total && ((code >> (p - j)) & 1) == 1
            }
        };

        let mut basis: [Vec<(u16, u8)>; AC_MAG_BITS] = std::array::from_fn(|_| Vec::new());
        let mut top_bits = [[[false; N_COMP_FUNCS]; AC_MAG_BITS]; 3];
        let mut diff_masks = [[[0u16; N_COMP_FUNCS]; AC_MAG_BITS]; 3];

        for j_idx in 0..AC_MAG_BITS {
            let j = j_idx + 1;
            let mut rref: Vec<(u16, u8)> = Vec::new();
            for c_idx in 0..n_tabs {
                let ac = &tables.per_component[c_idx].ac;
                for f in 0..N_COMP_FUNCS {
                    let top = eval_ac_entry(ac, 15, j, f);
                    let mut u = 0u16;
                    for i in 0..15 {
                        if eval_ac_entry(ac, i, j, f) != top {
                            u |= 1u16 << i;
                        }
                    }
                    top_bits[c_idx][j_idx][f] = top;
                    diff_masks[c_idx][j_idx][f] = u;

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
            }
            basis[j_idx] = rref;
        }

        let dc_hit = |c_idx: usize, s: usize, f: usize| -> bool {
            if f == 32 {
                return false;
            }
            let Some((code, cl)) = tables.per_component[c_idx].dc.code(s as u8) else {
                return false;
            };
            let total = cl as usize + s;
            if f < 5 {
                (total >> f) & 1 == 1
            } else {
                let p = f - 5;
                p >= s && p < total && ((code >> (p - s)) & 1) == 1
            }
        };

        let special_hit = |c_idx: usize, sym_byte: u8, f: usize| -> bool {
            let Some((code, cl)) = tables.per_component[c_idx].ac.code(sym_byte) else {
                return false;
            };
            if f == 32 {
                return true;
            }
            let total = cl as usize;
            if f < 5 {
                (total >> f) & 1 == 1
            } else {
                let p = f - 5;
                p < total && ((code >> p) & 1) == 1
            }
        };

        let comp_diff = |other: usize, f: usize| -> bool {
            let dc_d = (0..=DC_MAG_BITS).any(|s| dc_hit(0, s, f) != dc_hit(other, s, f));
            let sp_d = [0x00u8, 0xF0u8]
                .iter()
                .any(|&sb| special_hit(0, sb, f) != special_hit(other, sb, f));
            let ac_d = (0..AC_MAG_BITS).any(|j_idx| {
                top_bits[0][j_idx][f] != top_bits[other][j_idx][f]
                    || diff_masks[0][j_idx][f] != diff_masks[other][j_idx][f]
            });
            dc_d || sp_d || ac_d
        };

        let comp1_diff = std::array::from_fn(|f| comp_diff(1, f));
        let comp2_diff = std::array::from_fn(|f| !same_chroma && comp_diff(2, f));

        let dc_def_diff1 = (0..=DC_MAG_BITS).any(|s| {
            tables.per_component[0].dc.code(s as u8).is_some()
                != tables.per_component[1].dc.code(s as u8).is_some()
        });
        let dc_def_diff2 = !same_chroma
            && (0..=DC_MAG_BITS).any(|s| {
                tables.per_component[0].dc.code(s as u8).is_some()
                    != tables.per_component[2].dc.code(s as u8).is_some()
            });

        let mut min_len = WIN_BITS;
        let mut max_len = 1usize;
        let mut mask_eq_code = [true; WIN_BITS];
        for p in 0..DC_MAG_BITS {
            mask_eq_code[p] = false;
        }
        for c_idx in 0..3 {
            let ct = &tables.per_component[c_idx];
            for s in 0..=DC_MAG_BITS {
                if let Some((code, cl)) = ct.dc.code(s as u8) {
                    let total = cl as usize + s;
                    min_len = min_len.min(total);
                    max_len = max_len.max(total);
                    for p in DC_MAG_BITS..WIN_BITS {
                        let bit = p >= s && p < total && ((code >> (p - s)) & 1) == 1;
                        if bit != (total > p) {
                            mask_eq_code[p] = false;
                        }
                    }
                }
            }
            for sym in (0..16u8)
                .flat_map(|i| (1..=AC_MAG_BITS as u8).map(move |j| (i << 4) | j))
                .chain([0x00u8, 0xF0u8])
            {
                if let Some((code, cl)) = ct.ac.code(sym) {
                    let j = (sym & 0xF) as usize;
                    let total = cl as usize + j;
                    min_len = min_len.min(total);
                    max_len = max_len.max(total);
                    for p in DC_MAG_BITS..WIN_BITS {
                        let bit = p >= j && p < total && ((code >> (p - j)) & 1) == 1;
                        if bit != (total > p) {
                            mask_eq_code[p] = false;
                        }
                    }
                }
            }
        }
        let min_p_free = if min_len >= 2 { 2 } else { 1 };
        let max_p_masked = max_len;

        Self {
            same_chroma,
            basis,
            top_bits,
            diff_masks,
            comp1_diff,
            comp2_diff,
            dc_def_diff1,
            dc_def_diff2,
            min_p_free,
            max_p_masked,
            mask_eq_code,
        }
    }

    fn tok_pad_bits(&self) -> usize {
        WIN_BITS - self.min_p_free
    }

    fn tok_in_bits(&self) -> usize {
        TOK_IN_PAD + self.tok_pad_bits()
    }

    fn tok_batch_words(&self) -> usize {
        (TOK_BATCH * self.tok_in_bits()).div_ceil(128)
    }

    fn mask_cross_count(&self) -> usize {
        (self.min_p_free..self.max_p_masked)
            .filter(|&p| !self.mask_eq_code[p] && p % 8 != 7)
            .count()
    }
}

#[derive(Clone)]
pub struct TokenSlotCols<T> {
    pub hi_anf: Vec<T>,
    pub lo_anf: Vec<T>,
    pub comp_bad: T,
    pub dc_lo: Vec<T>,
    pub ac_eob: T,
    pub ac_zrl: T,
    pub dc_def_mux1: Option<T>,
    pub dc_def_mux2: Option<T>,
    pub dc_valid_gated: T,
    pub valid_comp_ok: Option<T>,
    pub normal_act: Option<T>,
    pub rst_act: Option<T>,
    pub inact_viol: Option<T>,
    pub rst_nlow: Option<T>,
    pub rst_pad: Option<Vec<T>>,
    pub active_ok: T,
    pub nop_valid: T,
    pub slot_ok_mux: T,
    pub all_ok_next: Option<T>,
    pub ac_lines: Vec<Vec<T>>,
    pub mux1: Vec<Option<T>>,
    pub mux2: Vec<Option<T>>,
    pub m34: T,
    pub mr: Vec<T>,
    pub mask_cross: Vec<T>,
    pub free_win: Vec<T>,
    pub off_carry: Vec<T>,
    pub inc0: Option<T>,
    pub key_carry: Vec<T>,
}

#[derive(Clone)]
pub struct TokenRowCols<T> {
    pub state_in: Vec<T>,
    pub tok_in: Vec<Vec<T>>,
    pub slots: Vec<TokenSlotCols<T>>,
    pub state_out: Vec<T>,
    pub tok_in_stride: usize,
    pub min_p_free: usize,
    pub max_p_masked: usize,
}

impl<T: Copy> TokenRowCols<T> {
    #[inline]
    pub fn tok_bit(&self, t: usize, offset: usize) -> T {
        let bit_idx = t * self.tok_in_stride + offset;
        self.tok_in[bit_idx / 128][bit_idx % 128]
    }
}

#[derive(Clone, Debug)]
pub struct TokenRowSchema {
    pub tables: ScanTables,
    pub allow_restarts: bool,
}

impl TokenRowSchema {
    pub fn new(tables: ScanTables) -> Self {
        validate_scan_tables(&tables);
        Self { tables, allow_restarts: false }
    }

    pub fn with_restarts(tables: ScanTables) -> Self {
        validate_scan_tables(&tables);
        Self { tables, allow_restarts: true }
    }

    pub fn annex_k() -> Self {
        Self::new(ScanTables::annex_k())
    }

    pub fn annex_k_dri() -> Self {
        Self::with_restarts(ScanTables::annex_k())
    }

    pub fn tok_in_bits(&self) -> usize {
        JointTablePlan::build(&self.tables).tok_in_bits()
    }

    pub fn tok_batch_words(&self) -> usize {
        JointTablePlan::build(&self.tables).tok_batch_words()
    }

    pub fn min_p_free(&self) -> usize {
        JointTablePlan::build(&self.tables).min_p_free
    }
}

impl ColumnSchema for TokenRowSchema {
    type Cols<T> = TokenRowCols<T>;

    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> TokenRowCols<V::Value> {
        let plan = JointTablePlan::build(&self.tables);
        let tok_in_stride = plan.tok_in_bits();
        let n_words = plan.tok_batch_words();
        let n_cross = plan.mask_cross_count();
        let n_free = plan.max_p_masked - plan.min_p_free;
        let dri = self.allow_restarts;

        let state_in = word(v, "state_in", ColumnRole::Input);
        let tok_in = (0..n_words)
            .map(|w| word(v, &format!("tok_in{w}"), ColumnRole::Input))
            .collect();
        let mut slots = Vec::with_capacity(TOK_BATCH);
        for t in 0..TOK_BATCH {
            let p = format!("t{t}");
            let hi_anf = wit(v, format!("{p}.hi"), 11);
            let lo_anf = wit(v, format!("{p}.lo"), 11);
            let comp_bad = v.bit(&format!("{p}.cbad"), ColumnRole::Witness);
            let dc_lo = wit(v, format!("{p}.dclo"), DC_MAG_BITS + 1);
            let ac_eob = v.bit(&format!("{p}.aceob"), ColumnRole::Witness);
            let ac_zrl = v.bit(&format!("{p}.aczrl"), ColumnRole::Witness);
            let dc_def_mux1 =
                plan.dc_def_diff1.then(|| v.bit(&format!("{p}.dcdm1"), ColumnRole::Witness));
            let dc_def_mux2 =
                plan.dc_def_diff2.then(|| v.bit(&format!("{p}.dcdm2"), ColumnRole::Witness));
            let dc_valid_gated = v.bit(&format!("{p}.dcvg"), ColumnRole::Witness);
            let valid_comp_ok = (!dri).then(|| v.bit(&format!("{p}.vcok"), ColumnRole::Witness));
            let normal_act = dri.then(|| v.bit(&format!("{p}.nact"), ColumnRole::Witness));
            let rst_act = dri.then(|| v.bit(&format!("{p}.ract"), ColumnRole::Witness));
            let inact_viol = dri.then(|| v.bit(&format!("{p}.iviol"), ColumnRole::Witness));
            let rst_nlow = dri.then(|| v.bit(&format!("{p}.rnlow"), ColumnRole::Witness));
            let rst_pad = dri.then(|| wit(v, format!("{p}.rpad"), 3));
            let active_ok = v.bit(&format!("{p}.aok"), ColumnRole::Witness);
            let nop_valid = v.bit(&format!("{p}.nop"), ColumnRole::Witness);
            let slot_ok_mux = v.bit(&format!("{p}.som"), ColumnRole::Witness);
            let all_ok_next = (t > 0).then(|| v.bit(&format!("{p}.allok"), ColumnRole::Witness));
            let ac_lines = (0..AC_MAG_BITS)
                .map(|j_idx| wit(v, format!("{p}.acl{j_idx}"), plan.basis[j_idx].len()))
                .collect();
            let mux1 = (0..N_COMP_FUNCS)
                .map(|f| plan.comp1_diff[f].then(|| v.bit(&format!("{p}.m1_{f}"), ColumnRole::Witness)))
                .collect();
            let mux2 = (0..N_COMP_FUNCS)
                .map(|f| plan.comp2_diff[f].then(|| v.bit(&format!("{p}.m2_{f}"), ColumnRole::Witness)))
                .collect();
            let m34 = v.bit(&format!("{p}.m34"), ColumnRole::Witness);
            let mr = wit(v, format!("{p}.mr"), 4);
            let mask_cross = wit(v, format!("{p}.mc"), n_cross);
            let free_win = wit(v, format!("{p}.fw"), n_free);
            let off_carry = wit(v, format!("{p}.oc"), OFF_BITS - 1);
            let inc0 = (t == 0).then(|| v.bit(&format!("{p}.inc0"), ColumnRole::Witness));
            let key_carry = wit(v, format!("{p}.kc"), SCAN_KEY_BITS - 1);
            slots.push(TokenSlotCols {
                hi_anf,
                lo_anf,
                comp_bad,
                dc_lo,
                ac_eob,
                ac_zrl,
                dc_def_mux1,
                dc_def_mux2,
                dc_valid_gated,
                valid_comp_ok,
                normal_act,
                rst_act,
                inact_viol,
                rst_nlow,
                rst_pad,
                active_ok,
                nop_valid,
                slot_ok_mux,
                all_ok_next,
                ac_lines,
                mux1,
                mux2,
                m34,
                mr,
                mask_cross,
                free_win,
                off_carry,
                inc0,
                key_carry,
            });
        }
        let state_out = word(v, "state_out", ColumnRole::Output);
        TokenRowCols {
            state_in,
            tok_in,
            slots,
            state_out,
            tok_in_stride,
            min_p_free: plan.min_p_free,
            max_p_masked: plan.max_p_masked,
        }
    }
}

const ANF_SUBSETS: [u8; 11] = [
    0b0011, 0b0101, 0b1001, 0b0110, 0b1010, 0b1100,
    0b0111, 0b1011, 0b1101, 0b1110,
    0b1111,
];

fn decode_4to16_anf(b: &mut CircuitBuilder, x: [Var; 4], anf: &[Var]) -> [LinearExpr; 16] {
    b.define_and(anf[0], x[0], x[1]);
    b.define_and(anf[1], x[0], x[2]);
    b.define_and(anf[2], x[0], x[3]);
    b.define_and(anf[3], x[1], x[2]);
    b.define_and(anf[4], x[1], x[3]);
    b.define_and(anf[5], x[2], x[3]);
    b.define_and(anf[6], anf[0], x[2]);
    b.define_and(anf[7], anf[0], x[3]);
    b.define_and(anf[8], anf[1], x[3]);
    b.define_and(anf[9], anf[3], x[3]);
    b.define_and(anf[10], anf[0], anf[5]);

    let mut mon = [b.zero(); 16];
    mon[0] = b.one().into();
    mon[1] = x[0].into();
    mon[2] = x[1].into();
    mon[4] = x[2].into();
    mon[8] = x[3].into();
    for (idx, &mask) in ANF_SUBSETS.iter().enumerate() {
        mon[mask as usize] = anf[idx].into();
    }

    std::array::from_fn(|c| {
        let mut terms = Vec::with_capacity(16);
        for s in 0..16usize {
            if (s & c) == c {
                terms.push(mon[s]);
            }
        }
        xor_all(b, &terms)
    })
}

fn decode_4to16_forms(x: [ValueId; 4], anf: &[ValueId]) -> [LinForm; 16] {
    let mut mon: [LinForm; 16] = std::array::from_fn(|_| LinForm::zero());
    mon[0] = LinForm::one();
    mon[1] = LinForm::var(x[0]);
    mon[2] = LinForm::var(x[1]);
    mon[4] = LinForm::var(x[2]);
    mon[8] = LinForm::var(x[3]);
    for (idx, &mask) in ANF_SUBSETS.iter().enumerate() {
        mon[mask as usize] = LinForm::var(anf[idx]);
    }
    std::array::from_fn(|c| {
        let mut out = LinForm::zero();
        for s in 0..16usize {
            if (s & c) == c {
                out.xor_assign(&mon[s]);
            }
        }
        out
    })
}

pub fn eval_token_row(
    schema: &TokenRowSchema,
    b: &mut CircuitBuilder,
    cols: &TokenRowCols<Var>,
) {
    let plan = JointTablePlan::build(&schema.tables);
    let n_pad = plan.tok_pad_bits();

    let off_in0 = cols.state_in[TOK_ST_OFF + OFF_BITS - 1];
    let key_in0 = cols.state_in[TOK_ST_KEY + SCAN_KEY_BITS - 1];
    let mut off_cur: Vec<LinearExpr> = cols.state_in[TOK_ST_OFF..TOK_ST_OFF + OFF_BITS]
        .iter()
        .map(|&v| v.into())
        .collect();
    let mut key_cur: Vec<LinearExpr> = cols.state_in[TOK_ST_KEY..TOK_ST_KEY + SCAN_KEY_BITS]
        .iter()
        .map(|&v| v.into())
        .collect();
    let mut inact: LinearExpr = cols.state_in[TOK_ST_INACTIVE].into();
    let has_prev_in = cols.state_in[TOK_ST_HAS_PREV];
    let mut all_ok: LinearExpr = b.one().into();

    for t in 0..TOK_BATCH {
        let sc = &cols.slots[t];
        let tok_act = cols.tok_bit(t, TOK_IN_ACT);
        let is_dc = cols.tok_bit(t, TOK_IN_IS_DC);
        let comp0 = cols.tok_bit(t, TOK_IN_COMP);
        let comp1 = cols.tok_bit(t, TOK_IN_COMP + 1);
        let sym_lo: [Var; 4] = std::array::from_fn(|u| cols.tok_bit(t, TOK_IN_SYM + u));
        let sym_hi: [Var; 4] = std::array::from_fn(|u| cols.tok_bit(t, TOK_IN_SYM + 4 + u));
        let delta: [Var; SCAN_DELTA_BITS] =
            std::array::from_fn(|u| cols.tok_bit(t, TOK_IN_DELTA + u));
        let pad_in: Vec<Var> = (0..n_pad).map(|u| cols.tok_bit(t, TOK_IN_PAD + u)).collect();

        // Component selector (`comp in {0, 1, 2}`; `comp == 3` forbidden via `comp_bad`).
        b.define_and(sc.comp_bad, comp0, comp1);
        let comp_ok = not(b, sc.comp_bad);
        let sel1: LinearExpr = if plan.same_chroma {
            b.xor2(comp0, comp1)
        } else {
            comp0.into()
        };
        let sel2: LinearExpr = comp1.into();

        // 1. Decode `(sym_hi, sym_lo)` via 11-AND ANF and gate DC/AC symbol lines by `is_dc`.
        let hi_oh = decode_4to16_anf(b, sym_hi, &sc.hi_anf);
        let lo_oh = decode_4to16_anf(b, sym_lo, &sc.lo_anf);

        for s in 0..=DC_MAG_BITS {
            b.define_and(sc.dc_lo[s], is_dc, lo_oh[s]);
        }
        let ac_lo0 = b.xor2(lo_oh[0], sc.dc_lo[0]);
        let ac_lo: [LinearExpr; AC_MAG_BITS] =
            std::array::from_fn(|j_idx| b.xor2(lo_oh[j_idx + 1], sc.dc_lo[j_idx + 1]));
        b.define_and(sc.ac_eob, ac_lo0, hi_oh[0]);
        b.define_and(sc.ac_zrl, ac_lo0, hi_oh[15]);

        // 2. Evaluate joint AC basis & combined 3-component `(len, code_win[0..27], ac_defined)`.
        for j_idx in 0..AC_MAG_BITS {
            for (r_idx, &(b_mask, _piv)) in plan.basis[j_idx].iter().enumerate() {
                let terms: Vec<LinearExpr> = (0..15)
                    .filter(|&i| (b_mask >> i) & 1 == 1)
                    .map(|i| hi_oh[i])
                    .collect();
                let lhs = xor_all(b, &terms);
                b.define_and(sc.ac_lines[j_idx][r_idx], lhs, ac_lo[j_idx]);
            }
        }

        let eval_comp = |b: &mut CircuitBuilder, c_idx: usize, f: usize| -> LinearExpr {
            let ct = &schema.tables.per_component[c_idx];
            let mut terms = Vec::with_capacity(28);
            if f < 32 {
                for s in 0..=DC_MAG_BITS {
                    if let Some((code, cl)) = ct.dc.code(s as u8) {
                        let total = cl as usize + s;
                        let hit = if f < 5 {
                            (total >> f) & 1 == 1
                        } else {
                            let p = f - 5;
                            p >= s && p < total && ((code >> (p - s)) & 1) == 1
                        };
                        if hit {
                            terms.push(sc.dc_lo[s].into());
                        }
                    }
                }
            }
            for j_idx in 0..AC_MAG_BITS {
                if plan.top_bits[c_idx][j_idx][f] {
                    terms.push(ac_lo[j_idx]);
                }
                let u = plan.diff_masks[c_idx][j_idx][f];
                if u != 0 {
                    for (r_idx, &(_b_mask, piv)) in plan.basis[j_idx].iter().enumerate() {
                        if (u >> piv) & 1 == 1 {
                            terms.push(sc.ac_lines[j_idx][r_idx].into());
                        }
                    }
                }
            }
            for (sym_byte, line_var) in [(0x00u8, sc.ac_eob), (0xF0u8, sc.ac_zrl)] {
                if let Some((code, cl)) = ct.ac.code(sym_byte) {
                    let hit = if f == 32 {
                        true
                    } else if f < 5 {
                        (cl as usize >> f) & 1 == 1
                    } else {
                        let p = f - 5;
                        p < cl as usize && ((code >> p) & 1) == 1
                    };
                    if hit {
                        terms.push(line_var.into());
                    }
                }
            }
            xor_all(b, &terms)
        };

        let mut chosen = [b.zero(); N_COMP_FUNCS];
        for f in 0..N_COMP_FUNCS {
            let v0 = eval_comp(b, 0, f);
            let mut acc = v0;
            if let Some(m1) = sc.mux1[f] {
                let v1 = eval_comp(b, 1, f);
                let d1 = b.xor2(v0, v1);
                b.define_and(m1, sel1, d1);
                acc = b.xor2(acc, m1);
            }
            if let Some(m2) = sc.mux2[f] {
                let v2 = eval_comp(b, 2, f);
                let d2 = b.xor2(v0, v2);
                b.define_and(m2, sel2, d2);
                acc = b.xor2(acc, m2);
            }
            chosen[f] = acc;
        }

        // Table-derived DC & AC symbol validity + `comp < 3` + `tok_act` monotonicity.
        let dc_def_comp = |b: &mut CircuitBuilder, c_idx: usize| -> LinearExpr {
            let ct = &schema.tables.per_component[c_idx];
            let terms: Vec<LinearExpr> = (0..=DC_MAG_BITS)
                .filter(|&s| ct.dc.code(s as u8).is_some())
                .map(|s| sc.dc_lo[s].into())
                .collect();
            xor_all(b, &terms)
        };
        let dcd0 = dc_def_comp(b, 0);
        let mut dc_def = dcd0;
        if let Some(dm1) = sc.dc_def_mux1 {
            let dcd1 = dc_def_comp(b, 1);
            let d = b.xor2(dcd0, dcd1);
            b.define_and(dm1, sel1, d);
            dc_def = b.xor2(dc_def, dm1);
        }
        if let Some(dm2) = sc.dc_def_mux2 {
            let dcd2 = dc_def_comp(b, 2);
            let d = b.xor2(dcd0, dcd2);
            b.define_and(dm2, sel2, d);
            dc_def = b.xor2(dc_def, dm2);
        }
        b.define_and(sc.dc_valid_gated, hi_oh[0], dc_def);
        let sym_valid = b.xor2(sc.dc_valid_gated, chosen[32]);

        let (slot_ok, len): (LinearExpr, [LinearExpr; 5]) = if !schema.allow_restarts {
            let vc_ok = sc.valid_comp_ok.unwrap();
            b.define_and(vc_ok, sym_valid, comp_ok);
            // When `tok_act == 1`: require `~inact && valid_comp_ok`.
            // When `tok_act == 0`: require `~is_dc && lo_oh[12]` (`sym_lo == 12`), which forces
            // `dc_lo = 0, ac_lo = 0, ac_eob = 0, ac_zrl = 0` so `chosen[0..5] == 0` (`len = 0`)
            // identically without needing 5 `len_act` AND gates per token!
            let not_inact = not(b, inact);
            b.define_and(sc.active_ok, not_inact, vc_ok);
            let not_dc = not(b, is_dc);
            b.define_and(sc.nop_valid, not_dc, lo_oh[12]);
            let diff_ok = b.xor2(sc.nop_valid, sc.active_ok);
            b.define_and(sc.slot_ok_mux, tok_act, diff_ok);
            let ok = b.xor2(sc.nop_valid, sc.slot_ok_mux);
            (ok, std::array::from_fn(|bit_idx| chosen[bit_idx]))
        } else {
            let not_dc = not(b, is_dc);
            b.define_and(sc.nop_valid, not_dc, lo_oh[12]);
            let nact = sc.normal_act.unwrap();
            let ract = sc.rst_act.unwrap();
            let iviol = sc.inact_viol.unwrap();
            let rnlow = sc.rst_nlow.unwrap();
            let rpad = sc.rst_pad.as_ref().unwrap();
            b.define_and(nact, tok_act, comp_ok);
            b.define_and(ract, tok_act, sc.comp_bad);
            b.define_and(iviol, inact, tok_act);
            let mono_ok = not(b, iviol);
            let diff_mode = b.xor2(sc.nop_valid, sym_valid);
            b.define_and(sc.slot_ok_mux, nact, diff_mode);
            let mode_ok = b.xor2(sc.nop_valid, sc.slot_ok_mux);
            b.define_and(sc.active_ok, mono_ok, mode_ok);

            let no0 = not(b, off_cur[0]);
            let no1 = not(b, off_cur[1]);
            b.define_and(rnlow, no0, no1);
            let olow = not(b, rnlow);
            let p0 = off_cur[0];
            let p1 = b.xor2(off_cur[1], off_cur[0]);
            let p2 = b.xor2(off_cur[2], olow);
            b.define_and(rpad[0], ract, p0);
            b.define_and(rpad[1], ract, p1);
            b.define_and(rpad[2], ract, p2);
            let l: [LinearExpr; 5] = [
                b.xor2(chosen[0], rpad[0]),
                b.xor2(chosen[1], rpad[1]),
                b.xor2(chosen[2], rpad[2]),
                chosen[3],
                chosen[4],
            ];
            (sc.active_ok.into(), l)
        };

        if let Some(aok) = sc.all_ok_next {
            b.define_and(aok, all_ok, slot_ok);
            all_ok = aok.into();
        } else {
            all_ok = slot_ok;
        }
        inact = not(b, tok_act);

        // 3. Expand `len > p` (`p = min_p_free..max_p_masked`).

        b.define_and(sc.m34, len[3], len[4]);
        let q_ge_1 = xor_all(b, &[len[3], len[4], sc.m34.into()]);
        let q_ge_2 = len[4];
        let q_ge_3: LinearExpr = sc.m34.into();
        let q_eq: [LinearExpr; 4] = [
            not(b, q_ge_1),
            b.xor2(len[3], sc.m34),
            b.xor2(len[4], sc.m34),
            sc.m34.into(),
        ];
        let q_gt: [LinearExpr; 4] = [q_ge_1, q_ge_2, q_ge_3, b.zero()];

        b.define_and(sc.mr[0], len[0], len[1]);
        b.define_and(sc.mr[1], len[0], len[2]);
        b.define_and(sc.mr[2], len[1], len[2]);
        b.define_and(sc.mr[3], sc.mr[0], len[2]);
        let r_gt: [LinearExpr; 7] = [
            xor_all(
                b,
                &[
                    len[0],
                    len[1],
                    len[2],
                    sc.mr[0].into(),
                    sc.mr[1].into(),
                    sc.mr[2].into(),
                    sc.mr[3].into(),
                ],
            ),
            xor_all(b, &[len[1], len[2], sc.mr[2].into()]),
            xor_all(b, &[len[2], sc.mr[0].into(), sc.mr[3].into()]),
            len[2],
            xor_all(b, &[sc.mr[1].into(), sc.mr[2].into(), sc.mr[3].into()]),
            sc.mr[2].into(),
            sc.mr[3].into(),
        ];

        // 4. Free-tail gating `free_win` across `min_p_free..max_p_masked` (covering `p = 26`
        //    whenever `max_len == 27`).
        let mut cross_idx = 0usize;
        for p in plan.min_p_free..plan.max_p_masked {
            let mask_p = if plan.mask_eq_code[p] {
                chosen[5 + p]
            } else {
                let (qa, rb) = (p / 8, p % 8);
                if rb == 7 {
                    q_gt[qa]
                } else {
                    let cv = sc.mask_cross[cross_idx];
                    cross_idx += 1;
                    b.define_and(cv, q_eq[qa], r_gt[rb]);
                    b.xor2(q_gt[qa], cv)
                }
            };
            let nmask = not(b, mask_p);
            b.define_and(sc.free_win[p - plan.min_p_free], nmask, pad_in[p - plan.min_p_free]);
        }
        debug_assert_eq!(cross_idx, sc.mask_cross.len());

        // 5. Advance 28-bit modular offset `off_cur = (off_cur + len) mod 2^28`.
        let mut c = b.zero();
        let mut off_next = vec![b.zero(); OFF_BITS];
        for i in 0..OFF_BITS {
            let l = if i < 5 { len[i] } else { b.zero() };
            off_next[i] = b.xor3(off_cur[i], l, c);
            if i + 1 < OFF_BITS {
                if i == 0 {
                    b.define_and(sc.off_carry[0], off_cur[0], l);
                    c = sc.off_carry[0].into();
                } else if i < 5 {
                    let x = b.xor2(off_cur[i], c);
                    let y = b.xor2(l, c);
                    b.define_and(sc.off_carry[i], x, y);
                    c = b.xor2(sc.off_carry[i], c);
                } else {
                    b.define_and(sc.off_carry[i], off_cur[i], c);
                    c = sc.off_carry[i].into();
                }
            }
        }

        // 6. Advance 29-bit modular scan key `key_cur = (key_cur + delta + inc0) mod 2^29`.
        let mut kc: LinearExpr = if let Some(inc0_var) = sc.inc0 {
            b.define_and(inc0_var, tok_act, has_prev_in);
            inc0_var.into()
        } else {
            tok_act.into()
        };
        let mut key_next = vec![b.zero(); SCAN_KEY_BITS];
        for i in 0..SCAN_KEY_BITS {
            let d: LinearExpr = if i < SCAN_DELTA_BITS { delta[i].into() } else { b.zero() };
            key_next[i] = b.xor3(key_cur[i], d, kc);
            if i + 1 < SCAN_KEY_BITS {
                if i < SCAN_DELTA_BITS {
                    let x = b.xor2(key_cur[i], kc);
                    let y = b.xor2(d, kc);
                    b.define_and(sc.key_carry[i], x, y);
                    kc = b.xor2(sc.key_carry[i], kc);
                } else {
                    b.define_and(sc.key_carry[i], key_cur[i], kc);
                    kc = sc.key_carry[i].into();
                }
            }
        }

        off_cur = off_next;
        key_cur = key_next;
    }

    // 7. Single hoisted batch-level validity + wraparound assertions.
    let any_slot_bad = not(b, all_ok);
    b.assert_zero(any_slot_bad);
    let not_off_out_msb = not(b, off_cur[OFF_BITS - 1]);
    b.assert_zero_product(off_in0, not_off_out_msb);
    let not_key_out_msb = not(b, key_cur[SCAN_KEY_BITS - 1]);
    b.assert_zero_product(key_in0, not_key_out_msb);

    // 8. Populate `state_out`: `(off_out, key_out, inact_out, 1)`.
    for i in 0..128 {
        let e = if i < OFF_BITS {
            off_cur[i]
        } else if i < TOK_ST_KEY + SCAN_KEY_BITS {
            key_cur[i - TOK_ST_KEY]
        } else if i == TOK_ST_INACTIVE {
            inact
        } else if i == TOK_ST_HAS_PREV {
            b.one().into()
        } else {
            b.zero()
        };
        b.define_linear(cols.state_out[i], e);
    }
}

/// Build the `(send_token_ports, recv_scan_ports)` descriptors (`TOK_BATCH` each) for
/// a non-DRI [`TokenRowCircuit`].
pub fn token_row_port_descs(
    schema: &TokenRowSchema,
    cols: &TokenRowCols<ValueId>,
) -> (Vec<LinearPortDesc>, Vec<LinearPortDesc>) {
    let (send, recv, align) = token_row_port_descs_all(schema, cols);
    debug_assert!(align.is_empty());
    (send, recv)
}

/// Build `(send_token_ports, recv_scan_ports, send_rst_align_ports)` for [`TokenRowCircuit`]
/// (`send_rst_align_ports` has `TOK_BATCH` entries iff `schema.allow_restarts == true`).
pub fn token_row_port_descs_all(
    schema: &TokenRowSchema,
    cols: &TokenRowCols<ValueId>,
) -> (Vec<LinearPortDesc>, Vec<LinearPortDesc>, Vec<LinearPortDesc>) {
    let plan = JointTablePlan::build(&schema.tables);
    let n_pad = plan.tok_pad_bits();

    let mut off_cur: Vec<LinForm> = cols.state_in[TOK_ST_OFF..TOK_ST_OFF + OFF_BITS]
        .iter()
        .map(|&v| LinForm::var(v))
        .collect();
    let mut key_cur: Vec<LinForm> = cols.state_in[TOK_ST_KEY..TOK_ST_KEY + SCAN_KEY_BITS]
        .iter()
        .map(|&v| LinForm::var(v))
        .collect();

    let mut send_ports = Vec::with_capacity(TOK_BATCH);
    let mut recv_ports = Vec::with_capacity(TOK_BATCH);
    let mut align_ports = Vec::with_capacity(if schema.allow_restarts { TOK_BATCH } else { 0 });

    for t in 0..TOK_BATCH {
        let sc = &cols.slots[t];
        let tok_act = cols.tok_bit(t, TOK_IN_ACT);
        let is_dc = cols.tok_bit(t, TOK_IN_IS_DC);
        let comp0 = cols.tok_bit(t, TOK_IN_COMP);
        let comp1 = cols.tok_bit(t, TOK_IN_COMP + 1);
        let sym_lo: [ValueId; 4] = std::array::from_fn(|u| cols.tok_bit(t, TOK_IN_SYM + u));
        let sym_hi: [ValueId; 4] = std::array::from_fn(|u| cols.tok_bit(t, TOK_IN_SYM + 4 + u));
        let amp: [ValueId; DC_MAG_BITS] = std::array::from_fn(|u| cols.tok_bit(t, TOK_IN_AMP + u));
        let delta: [ValueId; SCAN_DELTA_BITS] =
            std::array::from_fn(|u| cols.tok_bit(t, TOK_IN_DELTA + u));
        let pad_in: Vec<ValueId> = (0..n_pad).map(|u| cols.tok_bit(t, TOK_IN_PAD + u)).collect();

        let lo_oh = decode_4to16_forms(sym_lo, &sc.lo_anf);
        let ac_lo: [LinForm; AC_MAG_BITS] = std::array::from_fn(|j_idx| {
            LinForm::xor2(&lo_oh[j_idx + 1], &LinForm::var(sc.dc_lo[j_idx + 1]))
        });

        let eval_comp_form = |c_idx: usize, f: usize| -> LinForm {
            let ct = &schema.tables.per_component[c_idx];
            let mut out = LinForm::zero();
            if f < 32 {
                for s in 0..=DC_MAG_BITS {
                    if let Some((code, cl)) = ct.dc.code(s as u8) {
                        let total = cl as usize + s;
                        let hit = if f < 5 {
                            (total >> f) & 1 == 1
                        } else {
                            let p = f - 5;
                            p >= s && p < total && ((code >> (p - s)) & 1) == 1
                        };
                        if hit {
                            out.xor_assign(&LinForm::var(sc.dc_lo[s]));
                        }
                    }
                }
            }
            for j_idx in 0..AC_MAG_BITS {
                if plan.top_bits[c_idx][j_idx][f] {
                    out.xor_assign(&ac_lo[j_idx]);
                }
                let u = plan.diff_masks[c_idx][j_idx][f];
                if u != 0 {
                    for (r_idx, &(_b_mask, piv)) in plan.basis[j_idx].iter().enumerate() {
                        if (u >> piv) & 1 == 1 {
                            out.xor_assign(&LinForm::var(sc.ac_lines[j_idx][r_idx]));
                        }
                    }
                }
            }
            for (sym_byte, line_var) in [(0x00u8, sc.ac_eob), (0xF0u8, sc.ac_zrl)] {
                if let Some((code, cl)) = ct.ac.code(sym_byte) {
                    let hit = if f < 5 {
                        (cl as usize >> f) & 1 == 1
                    } else {
                        let p = f - 5;
                        p < cl as usize && ((code >> p) & 1) == 1
                    };
                    if hit {
                        out.xor_assign(&LinForm::var(line_var));
                    }
                }
            }
            out
        };

        let chosen_form = |f: usize| -> LinForm {
            let mut wf = eval_comp_form(0, f);
            if let Some(m1) = sc.mux1[f] {
                wf.xor_assign(&LinForm::var(m1));
            }
            if let Some(m2) = sc.mux2[f] {
                wf.xor_assign(&LinForm::var(m2));
            }
            wf
        };

        let mut len_forms: [LinForm; 5] = std::array::from_fn(&chosen_form);
        if let Some(rpad) = &sc.rst_pad {
            for u in 0..3 {
                len_forms[u].xor_assign(&LinForm::var(rpad[u]));
            }
        }

        let off_next: Vec<LinForm> = if t + 1 == TOK_BATCH {
            cols.state_out[TOK_ST_OFF..TOK_ST_OFF + OFF_BITS]
                .iter()
                .map(|&v| LinForm::var(v))
                .collect()
        } else {
            let mut c_form = LinForm::zero();
            let mut next = Vec::with_capacity(OFF_BITS);
            for i in 0..OFF_BITS {
                let mut acc = off_cur[i].clone();
                if i < 5 {
                    acc.xor_assign(&len_forms[i]);
                }
                acc.xor_assign(&c_form);
                next.push(acc);
                if i + 1 < OFF_BITS {
                    if i == 0 || i >= 5 {
                        c_form = LinForm::var(sc.off_carry[i]);
                    } else {
                        c_form.xor_assign(&LinForm::var(sc.off_carry[i]));
                    }
                }
            }
            next
        };

        let inc0_form = match sc.inc0 {
            Some(v) => LinForm::var(v),
            None => LinForm::var(tok_act),
        };
        let key_next: Vec<LinForm> = if t + 1 == TOK_BATCH {
            cols.state_out[TOK_ST_KEY..TOK_ST_KEY + SCAN_KEY_BITS]
                .iter()
                .map(|&v| LinForm::var(v))
                .collect()
        } else {
            let mut kc_form = inc0_form;
            let mut next = Vec::with_capacity(SCAN_KEY_BITS);
            for i in 0..SCAN_KEY_BITS {
                let mut acc = key_cur[i].clone();
                if i < SCAN_DELTA_BITS {
                    acc.xor_assign(&LinForm::var(delta[i]));
                }
                acc.xor_assign(&kc_form);
                next.push(acc);
                if i + 1 < SCAN_KEY_BITS {
                    if i < SCAN_DELTA_BITS {
                        kc_form.xor_assign(&LinForm::var(sc.key_carry[i]));
                    } else {
                        kc_form = LinForm::var(sc.key_carry[i]);
                    }
                }
            }
            next
        };

        let normal_sel = sc.normal_act.unwrap_or(tok_act);

        // `SCAN_CHANNEL` Receive port `t`.
        let mut r_coords = Vec::with_capacity(51);
        for (i, kf) in key_next.iter().enumerate() {
            r_coords.push((i as u32, kf.clone()));
        }
        r_coords.push((SCAN_LOGICAL_IS_DC, LinForm::var(is_dc)));
        r_coords.push((SCAN_LOGICAL_COMP0, LinForm::var(comp0)));
        r_coords.push((SCAN_LOGICAL_COMP1, LinForm::var(comp1)));
        for u in 0..4 {
            r_coords.push((SCAN_LOGICAL_SYM + u as u32, LinForm::var(sym_lo[u])));
            r_coords.push((SCAN_LOGICAL_SYM + 4 + u as u32, LinForm::var(sym_hi[u])));
        }
        for u in 0..DC_MAG_BITS {
            r_coords.push((SCAN_LOGICAL_AMP + u as u32, LinForm::var(amp[u])));
        }
        recv_ports.push(LinearPortDesc { selector: normal_sel, coords: r_coords });

        // `TOKEN_CHANNEL` Send port `t`: `0..28` = `off_next`, `28..55` = `win[0..27]`.
        let mut s_coords = Vec::with_capacity(OFF_BITS + WIN_BITS);
        for (i, of) in off_next.iter().enumerate() {
            s_coords.push((i as u32, of.clone()));
        }
        for p in 0..WIN_BITS {
            let wf = if p >= plan.max_p_masked {
                // `len <= max_p_masked <= p` on all defined symbols, so `win[p]` is purely free tail.
                LinForm::var(pad_in[p - plan.min_p_free])
            } else {
                let mut wf = chosen_form(5 + p);
                if p < DC_MAG_BITS {
                    wf.xor_assign(&LinForm::var(amp[p]));
                }
                if p >= plan.min_p_free {
                    wf.xor_assign(&LinForm::var(sc.free_win[p - plan.min_p_free]));
                }
                wf
            };
            s_coords.push(((OFF_BITS + p) as u32, wf));
        }
        send_ports.push(LinearPortDesc { selector: normal_sel, coords: s_coords });

        if let Some(ract) = sc.rst_act {
            let mut a_coords = Vec::with_capacity(SCAN_KEY_BITS + OFF_BITS);
            for (i, kf) in key_next.iter().enumerate() {
                a_coords.push((i as u32, kf.clone()));
            }
            for (i, ocf) in off_cur.iter().enumerate() {
                a_coords.push(((SCAN_KEY_BITS + i) as u32, ocf.clone()));
            }
            align_ports.push(LinearPortDesc { selector: ract, coords: a_coords });
        }

        off_cur = off_next;
        key_cur = key_next;
    }

    (send_ports, recv_ports, align_ports)
}

pub struct TokenRowCircuit {
    pub schema: TokenRowSchema,
    pub compiled: CompiledColumns<TokenRowSchema>,
    pub ids: TokenRowCols<ValueId>,
}

impl TokenRowCircuit {
    pub fn build(schema: TokenRowSchema) -> Self {
        validate_scan_tables(&schema.tables);
        let sc = schema.clone();
        let compiled =
            CircuitBuilder::compile(schema.clone(), |b, cols| eval_token_row(&sc, b, cols));
        let ids = compiled.columns();
        Self { schema, compiled, ids }
    }
}

pub type TokenBatchSchema = TokenRowSchema;
pub type TokenBatchCols<T> = TokenRowCols<T>;
pub type TokenBatchCircuit = TokenRowCircuit;
pub use eval_token_row as eval_token_batch;
pub use token_row_port_descs as token_batch_port_descs;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::{Program, get, get_uint, lowered_size, set, set_uint, stats};
    use crate::stream::{StreamCircuit, TailCircuit, VALID_BIT};
    use crate::tables::ComponentTables;
    use crate::token::TOKEN_CHANNEL;
    use crate::witness::{from_jpeg, window};
    use flock_core::circuit::boolean::BooleanGate;

    fn gate_accepts(
        name: &str,
        circuit: &flock_core::circuit::boolean::BooleanCircuit,
        outputs: &[&str],
    ) {
        let inputs: Vec<&str> = circuit
            .schema()
            .iter()
            .filter(|c| c.role == ColumnRole::Input)
            .map(|c| c.name.as_str())
            .collect();
        BooleanGate::new(name, circuit, &inputs, outputs, 4)
            .unwrap_or_else(|e| panic!("gate {name} rejected: {e:?}"));
    }

    fn eval_lin_port(v: &[u64], lane: usize, port: &LinearPortDesc) -> Option<u128> {
        if !get(v, port.selector, lane) {
            return None;
        }
        let mut tuple = 0u128;
        for (coord, lf) in &port.coords {
            let mut bit = lf.const_one;
            for &vid in &lf.vars {
                bit ^= get(v, vid, lane);
            }
            if bit {
                tuple |= 1u128 << *coord;
            }
        }
        Some(tuple)
    }

    #[test]
    #[should_panic(expected = "McuScan block count")]
    fn mcu_scan_rejects_nine_blocks() {
        let _ = McuScanSchema::new(vec![0; 9]);
    }

    #[test]
    #[should_panic(expected = "McuScan block count")]
    fn mcu_scan_rejects_eight_blocks() {
        let _ = McuScanSchema::new(vec![0, 0, 0, 0, 0, 0, 1, 2]);
    }

    #[test]
    fn mcu_scan_try_new_rejects_above_six_blocks_with_error() {
        assert!(McuScanSchema::try_new(vec![]).is_err());
        for b in 1..=6 {
            assert!(McuScanSchema::try_new(vec![0; b]).is_ok(), "B={b} must be accepted");
        }
        for b in [7usize, 8, 9] {
            let err = McuScanSchema::try_new(vec![0; b]).unwrap_err();
            assert!(err.contains("McuScan block count"), "unexpected error for B={b}: {err}");
        }
        assert!(McuScanSchema::try_new(vec![0, 1, 3]).is_err());
    }

    #[test]
    #[should_panic(expected = "McuScan component index out of range")]
    fn mcu_scan_rejects_invalid_component_index() {
        let _ = McuScanSchema::new(vec![0, 0, 1, 3]);
    }

    #[test]
    fn compacted_gates_lower_and_hit_size_targets() {
        let scan420 = McuScanCircuit::build(McuScanSchema::yuv420());
        let tok = TokenRowCircuit::build(TokenRowSchema::annex_k());

        gate_accepts("jpeg.mcu_scan", scan420.compiled.circuit(), &["state_out", "dc_out"]);
        gate_accepts("jpeg.token", tok.compiled.circuit(), &["state_out"]);

        let s_scan = stats(scan420.compiled.circuit());
        let (r_scan, u_scan) = lowered_size(scan420.compiled.circuit());
        let s_tok = stats(tok.compiled.circuit());
        let (r_tok, u_tok) = lowered_size(tok.compiled.circuit());
        eprintln!(
            "McuScan 4:2:0 -> authored {}, lowered rows {r_scan}, useful_bits {u_scan} ({} words)\n\
             TokenRow (K={TOK_BATCH}) -> authored {} ({:.1}/tok), lowered rows {r_tok} ({:.1}/tok), useful_bits {u_tok} ({} words, {:.2} bits/tok)",
            s_scan.constraints(),
            u_scan.div_ceil(128),
            s_tok.constraints(),
            s_tok.constraints() as f64 / TOK_BATCH as f64,
            r_tok as f64 / TOK_BATCH as f64,
            u_tok.div_ceil(128),
            u_tok as f64 / TOK_BATCH as f64,
        );

        assert!(s_scan.constraints() < 12_500, "McuScan constraints: {}", s_scan.constraints());
        assert!(u_scan <= 142 * 128, "McuScan useful_bits {u_scan} > 18,176 (142 words)");
        assert!(u_tok <= 93 * 128, "TokenRow useful_bits {u_tok} > 11,904 (93 words)");
        assert!(s_tok.constraints() < 320 * TOK_BATCH, "TokenRow nonlinear rows {} too large", s_tok.constraints());
    }

    #[test]
    fn custom_scan_tables_cr_and_27bit_dc_and_omitted_symbols() {
        // Test F-2 (a) omitted DC symbol `0` in Y (`dc.without(0)`), (b) 27-bit DC codeword
        // (`cl = 16, s = 11 -> len = 27`, masking `win[26]`), and (c) distinct Cr table (`comp = 2`).
        let mut tables = ScanTables::annex_k();
        tables.per_component[0].dc = tables.per_component[0].dc.without(0);
        // Build a valid canonical DC table for Cr (`per_component[2] != per_component[1]`) where
        // size 11 has a 16-bit codeword whose MSB is `0` or `1` (`len = 27`):
        // lengths: 1 code of len 1 (`s=0`: `0`), 1 of len 2 (`s=1`: `10`), ..., 1 of len 11 (`s=10`: `11111111110`),
        // and 1 of len 16 (`s=11`: `1111111111100000` — note bit 0..5 are `0`, MSB bit 15 is `1`!).
        let mut bits_cr = [0u8; 16];
        for l in 0..11 {
            bits_cr[l] = 1;
        }
        bits_cr[15] = 1;
        let vals_cr: [u8; 12] = std::array::from_fn(|i| i as u8);
        tables.per_component[2] = ComponentTables {
            dc: HuffTable::try_from_bits_vals(&bits_cr, &vals_cr).unwrap(),
            ac: tables.per_component[2].ac.without(0x21),
        };

        let schema = TokenRowSchema::new(tables.clone());
        let tok_c = TokenRowCircuit::build(schema);
        let tok_p = Program::new(tok_c.compiled.circuit());
        let (send_ports, _recv_ports) = token_row_port_descs(&tok_c.schema, &tok_c.ids);
        let min_p = tok_c.ids.min_p_free;

        let run_single = |comp: u8, is_dc: bool, sym: u8, amp: u16, win27: u32| -> (bool, Option<u128>) {
            let mut v = tok_p.blank();
            for t in 1..TOK_BATCH {
                for u in 0..8 {
                    set(
                        &mut v,
                        tok_c.ids.tok_bit(t, TOK_IN_SYM + u),
                        0,
                        (TOK_INACTIVE_SYM >> u) & 1 == 1,
                    );
                }
            }
            set(&mut v, tok_c.ids.tok_bit(0, TOK_IN_ACT), 0, true);
            set(&mut v, tok_c.ids.tok_bit(0, TOK_IN_IS_DC), 0, is_dc);
            set(&mut v, tok_c.ids.tok_bit(0, TOK_IN_COMP), 0, (comp & 1) == 1);
            set(&mut v, tok_c.ids.tok_bit(0, TOK_IN_COMP + 1), 0, ((comp >> 1) & 1) == 1);
            for u in 0..8 {
                set(&mut v, tok_c.ids.tok_bit(0, TOK_IN_SYM + u), 0, (sym >> u) & 1 == 1);
            }
            for u in 0..DC_MAG_BITS {
                set(&mut v, tok_c.ids.tok_bit(0, TOK_IN_AMP + u), 0, (amp >> u) & 1 == 1);
            }
            let code_sh = token_expected_code_win(&tables, comp as usize, is_dc, sym)
                .map_or(0, |(_, cs)| cs);
            let tok_val = code_sh ^ (amp as u32);
            for p in min_p..WIN_BITS {
                let bit = (((win27 >> p) ^ (tok_val >> p)) & 1) == 1;
                set(&mut v, tok_c.ids.tok_bit(0, TOK_IN_PAD + (p - min_p)), 0, bit);
            }
            let ok = !tok_p.run(&mut v).any(1);
            let sent = ok.then(|| eval_lin_port(&v, 0, &send_ports[0])).flatten();
            (ok, sent)
        };

        // 1. Attack A: Y (`comp = 0`) omitted DC `sym = 0` must be REJECTED, while Cb (`comp = 1`) accepts `sym = 0`!
        assert!(!run_single(0, true, 0, 0, 0).0, "omitted Y DC sym=0 must be rejected");
        assert!(run_single(1, true, 0, 0, 0).0, "defined Cb DC sym=0 must be accepted");

        // 2. Distinct Cr (`comp = 2`): omitted AC `0x21` rejected on Cr (`comp = 2`), accepted on Cb (`comp = 1`)!
        assert!(!run_single(2, false, 0x21, 1, 0).0, "omitted Cr AC 0x21 must be rejected");
        assert!(run_single(1, false, 0x21, 1, 0).0, "defined Cb AC 0x21 must be accepted");

        // 3. `comp = 3` (`0b11`) must be REJECTED!
        assert!(!run_single(3, true, 1, 1, 0).0, "invalid comp=3 must be rejected");

        // 4. Attack B: 27-bit Cr DC (`comp = 2, sym = 11`, `len = 27`): `win[26]` is pinned to
        //    the 16-bit codeword's MSB (`1`), even if the prover flips `pad_in` at `p = 26`!
        let (len27, cs27) = token_expected_code_win(&tables, 2, true, 11).unwrap();
        assert_eq!(len27, 27);
        let amp11 = 0x5A5u16;
        let expected_win = cs27 ^ (amp11 as u32);
        let (ok1, sent1) = run_single(2, true, 11, amp11, expected_win);
        let (ok2, sent2) = run_single(2, true, 11, amp11, expected_win ^ (1 << 26));
        assert!(ok1 && ok2);
        assert_eq!(sent1, sent2, "win[26] must be completely masked on a 27-bit DC token!");
        let emitted_win = (sent1.unwrap() >> OFF_BITS) as u32;
        assert_eq!(emitted_win, expected_win, "27-bit DC window mismatch (including p>=22 and p=26)");
    }

    #[test]
    fn compacted_completeness_and_soundness_on_jpeg() {
        let mut blocks = vec![[0i16; 64]; 12];
        blocks[0][0] = 24;
        blocks[0][1] = -7;
        blocks[0][18] = 5;
        blocks[1][0] = 18;
        blocks[4][0] = -12;
        blocks[4][63] = 3;
        blocks[6][0] = 30;
        blocks[7][2] = 12;

        let mut hdr = vec![0xFF, 0xD8];
        for (id, val) in [(0u8, 8u8), (1u8, 10u8)] {
            hdr.extend([0xFF, 0xDB, 0x00, 67, id]);
            hdr.extend([val; 64]);
        }
        hdr.extend([0xFF, 0xC0, 0x00, 17, 8, 0, 16, 0, 32, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        for (tc_th, bits, vals) in [
            (0x00u8, &jpeg_ref::parse::ANNEX_K_DC_LUMINANCE_BITS, &jpeg_ref::parse::ANNEX_K_DC_LUMINANCE_VALS[..]),
            (0x01u8, &jpeg_ref::parse::ANNEX_K_DC_CHROMINANCE_BITS, &jpeg_ref::parse::ANNEX_K_DC_CHROMINANCE_VALS[..]),
            (0x10u8, &jpeg_ref::parse::ANNEX_K_AC_LUMINANCE_BITS, &jpeg_ref::parse::ANNEX_K_AC_LUMINANCE_VALS[..]),
            (0x11u8, &jpeg_ref::parse::ANNEX_K_AC_CHROMINANCE_BITS, &jpeg_ref::parse::ANNEX_K_AC_CHROMINANCE_VALS[..]),
        ] {
            let len = (2 + 1 + 16 + vals.len()) as u16;
            hdr.extend([0xFF, 0xC4]);
            hdr.extend(len.to_be_bytes());
            hdr.push(tc_th);
            hdr.extend_from_slice(bits);
            hdr.extend_from_slice(vals);
        }
        hdr.extend([0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]);
        let mut skel = hdr.clone();
        skel.extend([0xFF, 0xD9]);
        let parsed = jpeg_ref::parse::parse_jpeg(&skel).unwrap();
        let enc = jpeg_ref::entropy::encode_tokens(
            &blocks,
            &jpeg_ref::entropy::EncodeTables::from_parsed(&parsed),
        )
        .unwrap();
        hdr.extend(jpeg_ref::entropy::restuff_ecs(&enc.bytes, &[]));
        hdr.extend([0xFF, 0xD9]);

        let mut fw = from_jpeg(&hdr).unwrap();
        fw.pad_mcus(1);
        let comps = fw.public.components.clone();
        let t_cap = max_emitted_tokens(&comps, fw.public.mcu_count, fw.public.n_bytes);
        let n_batches = token_batch_rows(&comps, fw.public.mcu_count, fw.public.n_bytes);
        assert!(fw.ref_tokens <= t_cap);

        let scan_c = McuScanCircuit::build(McuScanSchema::new(comps.clone()));
        let scan_p = Program::new(scan_c.compiled.circuit());
        let scan_ports = mcu_scan_port_descs(&scan_c.schema, &scan_c.ids, true);

        let tok_c = TokenRowCircuit::build(TokenRowSchema::annex_k());
        let tok_p = Program::new(tok_c.compiled.circuit());
        let (tok_send_ports, tok_recv_ports) = token_row_port_descs(&tok_c.schema, &tok_c.ids);

        let strm_c = StreamCircuit::build();
        let strm_p = Program::new(strm_c.compiled.circuit());
        let tail_c = TailCircuit::build();
        let tail_p = Program::new(tail_c.compiled.circuit());

        let mut v_scan = scan_p.blank();
        for (lane, m) in fw.mcus.iter().enumerate() {
            set(&mut v_scan, scan_c.ids.ctl[0], lane, lane < fw.public.mcu_count);
            set_uint(&mut v_scan, &scan_c.ids.ctl[1..1 + MCU_ORD_BITS], lane, lane as u64);
            for c in 0..3 {
                set_uint(
                    &mut v_scan,
                    &scan_c.ids.state_in[st_pred(c)..st_pred(c) + DC_BITS],
                    lane,
                    m.pred[c] as u16 as u64,
                );
            }
            for (bi, blk) in m.blocks.iter().enumerate() {
                let coef = scan_c.ids.blocks[bi].coef_bits();
                for k in 0..64 {
                    let o = coef_bit(k);
                    let nm = if k == 0 { DC_MAG_BITS } else { AC_MAG_BITS };
                    set(&mut v_scan, coef[o], lane, blk.sign[k]);
                    set_uint(&mut v_scan, &coef[o + 1..o + 1 + nm], lane, blk.mag[k] as u64);
                }
            }
        }
        let scan_lanes = (1u64 << fw.mcus.len()) - 1;
        assert!(!scan_p.run(&mut v_scan).any(scan_lanes), "honest McuScan failed");
        let mut scan_sent = Vec::new();
        for lane in 0..fw.mcus.len() {
            for p in &scan_ports {
                if let Some(tup) = eval_lin_port(&v_scan, lane, p) {
                    scan_sent.push(tup);
                }
            }
        }
        assert_eq!(scan_sent.len(), fw.ref_tokens);

        #[derive(Clone, Copy)]
        struct TokSlotWit {
            act: bool,
            is_dc: bool,
            comp: u8,
            sym: u8,
            amp: u16,
            delta: u16,
            pad_in: u32,
        }
        let tables = ScanTables::annex_k();
        let mut wits = Vec::with_capacity(n_batches * TOK_BATCH);
        let mut cur_off = 0usize;
        let mut prev_key = 0u32;
        for (idx, &packed) in scan_sent.iter().enumerate() {
            let key = (packed & ((1u128 << SCAN_KEY_BITS) - 1)) as u32;
            let is_dc = ((packed >> SCAN_LOGICAL_IS_DC) & 1) == 1;
            let comp = (((packed >> SCAN_LOGICAL_COMP0) & 1)
                | (((packed >> SCAN_LOGICAL_COMP1) & 1) << 1)) as u8;
            let sym = ((packed >> SCAN_LOGICAL_SYM) & 0xFF) as u8;
            let amp = ((packed >> SCAN_LOGICAL_AMP) & 0x7FF) as u16;
            let (len, code_sh) =
                token_expected_code_win(&tables, comp as usize, is_dc, sym).unwrap();
            let tok_val = code_sh ^ (amp as u32);
            cur_off += len as usize;
            let win = window(&fw.destuffed, cur_off);
            let delta = if idx == 0 {
                key
            } else {
                assert!(key > prev_key && key - prev_key - 1 < (1 << SCAN_DELTA_BITS));
                key - prev_key - 1
            } as u16;
            prev_key = key;
            let mut pad_in = 0u32;
            for p in 2..WIN_BITS as u8 {
                if p >= len && (((win >> p) ^ (tok_val >> p)) & 1) == 1 {
                    pad_in |= 1u32 << (p - 2);
                }
            }
            wits.push(TokSlotWit { act: true, is_dc, comp, sym, amp, delta, pad_in });
        }
        assert_eq!(cur_off, fw.o_final);
        while wits.len() < n_batches * TOK_BATCH {
            wits.push(TokSlotWit {
                act: false,
                is_dc: false,
                comp: 0,
                sym: TOK_INACTIVE_SYM,
                amp: 0,
                delta: 0,
                pad_in: 0,
            });
        }

        let eval_batches =
            |slots: &[TokSlotWit], init_off: u64, init_key: u64| -> (bool, Vec<u128>, Vec<u128>, u64) {
                let mut scan_recv = Vec::new();
                let mut tok_send = Vec::new();
                let mut st_off = init_off;
                let mut st_key = init_key;
                let mut st_inact = false;
                let mut st_has_prev = false;
                for batch in slots.chunks(TOK_BATCH) {
                    let mut v = tok_p.blank();
                    set_uint(&mut v, &tok_c.ids.state_in[TOK_ST_OFF..TOK_ST_OFF + OFF_BITS], 0, st_off);
                    set_uint(
                        &mut v,
                        &tok_c.ids.state_in[TOK_ST_KEY..TOK_ST_KEY + SCAN_KEY_BITS],
                        0,
                        st_key,
                    );
                    set(&mut v, tok_c.ids.state_in[TOK_ST_INACTIVE], 0, st_inact);
                    set(&mut v, tok_c.ids.state_in[TOK_ST_HAS_PREV], 0, st_has_prev);

                    for (t, r) in batch.iter().enumerate() {
                        set(&mut v, tok_c.ids.tok_bit(t, TOK_IN_ACT), 0, r.act);
                        set(&mut v, tok_c.ids.tok_bit(t, TOK_IN_IS_DC), 0, r.is_dc);
                        set(&mut v, tok_c.ids.tok_bit(t, TOK_IN_COMP), 0, (r.comp & 1) == 1);
                        set(&mut v, tok_c.ids.tok_bit(t, TOK_IN_COMP + 1), 0, ((r.comp >> 1) & 1) == 1);
                        for u in 0..8 {
                            set(&mut v, tok_c.ids.tok_bit(t, TOK_IN_SYM + u), 0, (r.sym >> u) & 1 == 1);
                        }
                        for u in 0..DC_MAG_BITS {
                            set(&mut v, tok_c.ids.tok_bit(t, TOK_IN_AMP + u), 0, (r.amp >> u) & 1 == 1);
                        }
                        for u in 0..SCAN_DELTA_BITS {
                            set(&mut v, tok_c.ids.tok_bit(t, TOK_IN_DELTA + u), 0, (r.delta >> u) & 1 == 1);
                        }
                        for u in 0..25 {
                            set(&mut v, tok_c.ids.tok_bit(t, TOK_IN_PAD + u), 0, (r.pad_in >> u) & 1 == 1);
                        }
                    }

                    if tok_p.run(&mut v).any(1) {
                        return (false, scan_recv, tok_send, st_off);
                    }
                    for t in 0..TOK_BATCH {
                        if let Some(rt) = eval_lin_port(&v, 0, &tok_recv_ports[t]) {
                            scan_recv.push(rt);
                        }
                        if let Some(st) = eval_lin_port(&v, 0, &tok_send_ports[t]) {
                            tok_send.push(st);
                        }
                    }

                    st_off = get_uint(&v, &tok_c.ids.state_out[TOK_ST_OFF..TOK_ST_OFF + OFF_BITS], 0);
                    st_key =
                        get_uint(&v, &tok_c.ids.state_out[TOK_ST_KEY..TOK_ST_KEY + SCAN_KEY_BITS], 0);
                    st_inact = get(&v, tok_c.ids.state_out[TOK_ST_INACTIVE], 0);
                    st_has_prev = get(&v, tok_c.ids.state_out[TOK_ST_HAS_PREV], 0);
                }
                (true, scan_recv, tok_send, st_off)
            };

        let (ok, mut scan_recv, mut tok_send, final_off) = eval_batches(&wits, 0, 0);
        assert!(ok, "honest TokenRow chain failed");
        assert_eq!(final_off as usize, fw.o_final);

        let mut v_tail = tail_p.blank();
        set_uint(&mut v_tail, &tail_c.ids.fin[..OFF_BITS], 0, final_off);
        set_uint(&mut v_tail, &tail_c.ids.win[..WIN_BITS], 0, fw.tail.win as u64);
        set_uint(&mut v_tail, &tail_c.ids.total[..crate::stream::INDEX_BITS], 0, fw.public.n_bytes as u64);
        assert!(!tail_p.run(&mut v_tail).any(1));
        tail_p.tuples(&v_tail, 1, TOKEN_CHANNEL, true, &mut tok_send);

        let mut tok_recv = Vec::new();
        for (i, si) in fw.stream.iter().enumerate() {
            let mut v = strm_p.blank();
            for t in 0..128 {
                set(&mut v, strm_c.ids.cur[t], 0, (si.cur >> t) & 1 == 1);
                set(&mut v, strm_c.ids.prev[t], 0, (si.prev >> t) & 1 == 1);
                set(&mut v, strm_c.ids.start[t], 0, (si.start >> t) & 1 == 1);
            }
            set_uint(&mut v, &strm_c.ids.pos[..crate::stream::POS_BITS], 0, i as u64);
            for byte in 0..16 {
                set(&mut v, strm_c.ids.pos[VALID_BIT + byte], 0, 16 * i + byte < fw.public.n_bytes);
            }
            assert!(!strm_p.run(&mut v).any(1));
            strm_p.tuples(&v, 1, TOKEN_CHANNEL, false, &mut tok_recv);
        }

        let mut scan_sent_sorted = scan_sent.clone();
        scan_sent_sorted.sort_unstable();
        scan_recv.sort_unstable();
        assert_eq!(scan_sent_sorted, scan_recv, "SCAN_CHANNEL multiset mismatch");

        tok_send.sort_unstable();
        tok_recv.sort_unstable();
        assert_eq!(tok_send, tok_recv, "TOKEN_CHANNEL multiset mismatch");

        // Soundness probes
        let mut non_mono = wits.clone();
        let last_act = fw.ref_tokens;
        non_mono.insert(1, non_mono[last_act]);
        non_mono.pop();
        assert!(!eval_batches(&non_mono, 0, 0).0, "non-monotone tok_act must be rejected");

        let mut bad_sym = wits.clone();
        bad_sym[1].is_dc = false;
        bad_sym[1].sym = 0x0B;
        assert!(!eval_batches(&bad_sym, 0, 0).0, "undefined AC symbol 0x0B must be rejected");

        let mut probe_pad = wits.clone();
        probe_pad[1].pad_in ^= 1;
        let (ok_pad, _, mut pad_sorted, _) = eval_batches(&probe_pad, 0, 0);
        assert!(ok_pad);
        pad_sorted.sort_unstable();
        let mut orig_only_tok = eval_batches(&wits, 0, 0).2;
        orig_only_tok.sort_unstable();
        assert_eq!(pad_sorted, orig_only_tok, "pad_in under mask_p=1 leaked into emitted window!");

        assert!(
            !eval_batches(&wits, (1u64 << OFF_BITS) - 5, 0).0,
            "in-batch 28-bit offset wraparound must be rejected"
        );
        assert!(
            !eval_batches(&wits, 0, (1u64 << SCAN_KEY_BITS) - 5).0,
            "in-batch 29-bit key wraparound must be rejected"
        );
    }

    #[test]
    fn dri_circuits_completeness_and_adversarial_probes() {
        use crate::harness::{Circuits, CompactedCircuits, CompactedWitness, verify, verify_compacted};
        use crate::stream::{RestartCircuit, TailDriCircuit};
        use crate::stuffing::StuffDriCircuit;
        use jpeg_ref::RgbImage;
        use jpeg_ref::encode::encode_rgb_blocks;
        use jpeg_ref::entropy::{EncodeTables, encode_tokens, restuff_ecs};
        use jpeg_ref::parse::{
            ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
            ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
            ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS, Sampling, parse_jpeg,
        };

        // Verify BooleanGate lowering (`C_0 = I`) of all four DRI gadgets.
        let tok_dri = TokenRowCircuit::build(TokenRowSchema::annex_k_dri());
        let rst_c = RestartCircuit::build();
        let stuff_dri = StuffDriCircuit::build();
        let tail_dri = TailDriCircuit::build();
        gate_accepts("jpeg.token_dri", tok_dri.compiled.circuit(), &["state_out"]);
        gate_accepts("jpeg.restart", rst_c.compiled.circuit(), &["state_out"]);
        gate_accepts("jpeg.stuffing_dri", stuff_dri.compiled.circuit(), &["state_out"]);
        gate_accepts("jpeg.tail_dri", tail_dri.compiled.circuit(), &[]);

        let make_dri_jpeg =
            |w: u16, h: u16, sampling: Sampling, ri: u16, trailing_rst: bool| -> Vec<u8> {
                let y_hv = match sampling {
                    Sampling::Yuv420 => 0x22u8,
                    Sampling::Yuv422 => 0x21u8,
                    Sampling::Yuv444 => 0x11u8,
                    Sampling::Grayscale => unreachable!(),
                };
                let mut hdr = vec![0xFF, 0xD8];
                hdr.extend([0xFF, 0xDD, 0x00, 0x04]);
                hdr.extend(ri.to_be_bytes());
                for (id, val) in [(0u8, 6u8), (1u8, 8u8)] {
                    hdr.extend([0xFF, 0xDB, 0x00, 67, id]);
                    hdr.extend([val; 64]);
                }
                hdr.extend([0xFF, 0xC0, 0x00, 17, 8]);
                hdr.extend(h.to_be_bytes());
                hdr.extend(w.to_be_bytes());
                hdr.extend([3, 1, y_hv, 0, 2, 0x11, 1, 3, 0x11, 1]);
                for (tc_th, bits, vals) in [
                    (0x00u8, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
                    (0x01u8, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS[..]),
                    (0x10u8, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
                    (0x11u8, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS[..]),
                ] {
                    let len = (2 + 1 + 16 + vals.len()) as u16;
                    hdr.extend([0xFF, 0xC4]);
                    hdr.extend(len.to_be_bytes());
                    hdr.push(tc_th);
                    hdr.extend_from_slice(bits);
                    hdr.extend_from_slice(vals);
                }
                hdr.extend([0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]);
                let mut skel = hdr.clone();
                skel.extend([0xFF, 0xD9]);
                let parsed = parse_jpeg(&skel).unwrap();
                let mut state = 0x1234_5678_9ABC_DEF0u64;
                let mut data = Vec::with_capacity(w as usize * h as usize * 3);
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        data.push(((x * 11 + y * 5 + (state as usize & 63)) % 256) as u8);
                        data.push(((x * 3 + y * 13 + ((state >> 8) as usize & 63)) % 256) as u8);
                        data.push(((x * 7 + y * 17 + ((state >> 16) as usize & 63)) % 256) as u8);
                    }
                }
                let img = RgbImage { width: w as u32, height: h as u32, data };
                let blocks = encode_rgb_blocks(&img, sampling, &[6u16; 64], &[8u16; 64]);
                let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
                let mut rst_offs = enc.restart_byte_offsets.clone();
                if trailing_rst {
                    rst_offs.push(enc.bytes.len());
                }
                hdr.extend(restuff_ecs(&enc.bytes, &rst_offs));
                hdr.extend([0xFF, 0xD9]);
                hdr
            };

        // 1. Completeness across 4:2:0, 4:2:2, and 4:4:4 (including >= 9 restarts cycling RST0..RST7 -> RST0,
        //    trailing RST when M % Ri == 0, and Ri >= M).
        for (w, h, samp, comps, ri, tr) in [
            (48u16, 48u16, Sampling::Yuv420, vec![0, 0, 0, 0, 1, 2], 1u16, false), // 9 MCUs, 8 RSTs (RST0..RST7)
            (64, 48, Sampling::Yuv420, vec![0, 0, 0, 0, 1, 2], 1, true),          // 12 MCUs, 11 + 1 trailing RST3
            (48, 24, Sampling::Yuv422, vec![0, 0, 1, 2], 2, false),               // 9 MCUs, 4 RSTs
            (32, 24, Sampling::Yuv444, vec![0, 1, 2], 3, true),                   // 12 MCUs, 3 + 1 trailing RST3
            (32, 16, Sampling::Yuv420, vec![0, 0, 0, 0, 1, 2], 10, false),        // 2 MCUs, Ri = 10 > M (0 RSTs)
        ] {
            let jpg = make_dri_jpeg(w, h, samp, ri, tr);
            let mut fw = from_jpeg(&jpg).expect("from_jpeg DRI");
            fw.pad_mcus(2);
            let c = Circuits::new(&comps, ScanTables::annex_k());
            let cc = CompactedCircuits::new(&comps, ScanTables::annex_k());
            let o = verify(&c, &fw);
            assert!(o.accepted(), "{samp:?} ri={ri} tr={tr} legacy failed: {o:?}");
            let cw = CompactedWitness::from_file_witness(&fw, &fw.tables);
            let oc = verify_compacted(&cc, &cw);
            assert!(oc.accepted(), "{samp:?} ri={ri} tr={tr} compacted failed: {oc:?}");
        }

        // 2. Adversarial probes on 48x48 4:2:0 Ri=1 (9 MCUs, 8 restarts RST0..RST7).
        let jpg = make_dri_jpeg(48, 48, Sampling::Yuv420, 1, false);
        let fw = from_jpeg(&jpg).unwrap();
        let cc = CompactedCircuits::new(&[0, 0, 0, 0, 1, 2], ScanTables::annex_k());
        let cw = CompactedWitness::from_file_witness(&fw, &fw.tables);
        assert!(verify_compacted(&cc, &cw).accepted());

        // (a) Omitted DC predictor reset at MCU 1 (`scan_pred[1] != [0, 0, 0]`).
        let mut cw_no_reset = cw.clone();
        cw_no_reset.scan_pred[1] = [10, 0, 0];
        assert!(!verify_compacted(&cc, &cw_no_reset).accepted(), "omitted DC reset must fail");

        // (b) Misplaced RST0 (`restarts[0].d` shifted by +1 byte while `o_end` stays unchanged, or both shifted).
        let mut cw_misplaced = cw.clone();
        cw_misplaced.base.restarts[0].d += 1;
        assert!(!verify_compacted(&cc, &cw_misplaced).accepted(), "misplaced RST d_k must fail");
        cw_misplaced.base.restarts[0].o_end += 8;
        assert!(!verify_compacted(&cc, &cw_misplaced).accepted(), "misplaced RST (o_end, d_k) must fail");

        // (c) Wrong `k mod 8` in `StuffDriCircuit` (`0xFFD0` changed to `0xFFD1`).
        let mut cw_wrong_k = cw.clone();
        let first_blk = cw_wrong_k.base.public.stuff_first_block;
        let mut mutated_rst = false;
        'outer: for (bi, st_in) in cw_wrong_k.base.stuffing.iter_mut().enumerate() {
            for j in 0..63 {
                let fp = 64 * (first_blk + bi) + j;
                if fp >= fw.public.ecs_start
                    && fp + 1 < fw.public.ecs_end
                    && st_in.bytes[j] == 0xFF
                    && st_in.bytes[j + 1] == 0xD0
                {
                    st_in.bytes[j + 1] = 0xD1;
                    mutated_rst = true;
                    break 'outer;
                }
            }
        }
        assert!(mutated_rst);
        let out_wk = verify_compacted(&cc, &cw_wrong_k);
        assert!(!out_wk.accepted() && !out_wk.row_failures.is_empty(), "wrong RST k mod 8 must fail");

        // (d) Missing RST (last RST7 `0xFF 0xD7` replaced by stuffed `0xFF 0x00` or dropped).
        let mut cw_missing = cw.clone();
        cw_missing.base.tail.has_trailing_rst = false;
        let last_k = cw_missing.base.restarts.len() - 1;
        cw_missing.base.restarts.truncate(last_k);
        cw_missing.restart_key_in.truncate(last_k);
        assert!(!verify_compacted(&cc, &cw_missing).accepted(), "missing RST count must fail");

        // (e) Bad padding bit (`0` instead of `1` before `RSTk` for a restart with `pad_k > 0`).
        let k_pad = cw
            .base
            .restarts
            .iter()
            .position(|r| r.o_end % 8 != 0)
            .expect("at least one restart interval has non-zero padding");
        let bit_pos = (8 * cw.base.restarts[k_pad].d - 1) as usize;
        let mut cw_bad_pad = cw.clone();
        cw_bad_pad.base.restarts[k_pad].win ^= 1; // LSB of window is bit `8 * d_k - 1`
        let out_bp1 = verify_compacted(&cc, &cw_bad_pad);
        assert!(!out_bp1.accepted() && !out_bp1.row_failures.is_empty(), "0 bit in Restart win must fail R1CS");
        // Even if Restart `win` claims all 1s while the actual stream bit is flipped to 0, TOKEN_CHANNEL rejects!
        let mut cw_bad_stream_pad = cw.clone();
        cw_bad_stream_pad.base.stream[bit_pos / 128].cur ^= 1u128 << (bit_pos % 128);
        if bit_pos / 128 + 1 < cw_bad_stream_pad.base.stream.len() {
            cw_bad_stream_pad.base.stream[bit_pos / 128 + 1].prev ^= 1u128 << (bit_pos % 128);
        }
        let out_bp2 = verify_compacted(&cc, &cw_bad_stream_pad);
        assert!(!out_bp2.accepted() && !out_bp2.token_multiset_equal, "0 padding bit in stream must fail TOKEN_CHANNEL");

        // (f) Trailing RST when `M % Ri != 0` (`9 % 2 != 0`): rejected!
        let bad_tr_jpg = make_dri_jpeg(48, 24, Sampling::Yuv422, 2, true);
        assert!(from_jpeg(&bad_tr_jpg).is_err(), "trailing RST when M % Ri != 0 must fail");
    }

    #[test]
    fn custom_scan_tables_validation_min_bits_and_tight_token_bound() {
        use crate::witness::encode_block;

        let annex_k = ScanTables::annex_k();
        try_validate_scan_tables(&annex_k).expect("Annex K tables valid");
        assert_eq!(min_bits_per_mcu(&annex_k, &[0, 0, 0, 0, 1, 2]), 32);
        assert_eq!(min_bits_per_mcu(&annex_k, &[0, 0, 1, 2]), 20);
        assert_eq!(min_bits_per_mcu(&annex_k, &[0, 1, 2]), 14);

        // At weight w = 3, the general block-excess formula reproduces `max_emitted_tokens` on
        // Annex K across every sampling layout and `(mcu_count, n_destuffed)` pair.
        for comps in [vec![0, 0, 0, 0, 1, 2], vec![0, 0, 1, 2], vec![0, 1, 2]] {
            for m in [1usize, 7, 64, 48_960] {
                for n in [10usize, 100, 4096, 1_369_108] {
                    let max_slots = 64 * comps.len() * m;
                    let e_mcu: i128 = comps
                        .iter()
                        .map(|&c| max_block_token_excess(&annex_k.per_component[c], 3))
                        .sum();
                    let w3 = (((8i128 * n as i128 + m as i128 * e_mcu).max(0) as usize) / 3)
                        .min(max_slots);
                    assert_eq!(w3, max_emitted_tokens(&comps, m, n));
                    assert_eq!(
                        max_emitted_tokens_for_tables(&annex_k, &comps, m, n),
                        max_emitted_tokens(&comps, m, n)
                    );
                }
            }
        }

        // Validation rejects empty DC, empty AC, ZRL-only AC, out-of-range DC category 12, and
        // non-baseline AC symbols (`0x10`, `0x0B`, `0xFB`).
        let mut empty_dc = annex_k.clone();
        empty_dc.per_component[0].dc = HuffTable { codes: [None; 256] };
        assert!(try_validate_scan_tables(&empty_dc).is_err());

        let mut empty_ac = annex_k.clone();
        empty_ac.per_component[1].ac = HuffTable { codes: [None; 256] };
        assert!(try_validate_scan_tables(&empty_ac).is_err());

        let mut zrl_only_ac = annex_k.clone();
        let mut bits1 = [0u8; 16];
        bits1[0] = 1;
        zrl_only_ac.per_component[2].ac = HuffTable::try_from_bits_vals(&bits1, &[0xF0]).unwrap();
        assert!(
            try_validate_scan_tables(&zrl_only_ac).is_err(),
            "AC table defining only ZRL cannot terminate a 64-coefficient block"
        );

        let mut bad_dc12 = annex_k.clone();
        bad_dc12.per_component[0].dc = HuffTable::try_from_bits_vals(&bits1, &[12]).unwrap();
        assert!(try_validate_scan_tables(&bad_dc12).is_err());

        for bad_ac in [0x10u8, 0x80, 0x0B, 0xFB, 0xFF] {
            let mut t = annex_k.clone();
            t.per_component[0].ac = HuffTable::try_from_bits_vals(&bits1, &[bad_ac]).unwrap();
            assert!(
                try_validate_scan_tables(&t).is_err(),
                "non-baseline AC symbol 0x{bad_ac:02X} must be rejected"
            );
        }

        // 1-bit single-symbol chroma tables (`DC = [0]`, `AC = [0x00]`): `min_p_free = 1`,
        // `tok_in_bits = 58`, `tok_batch_words = 15`.
        let mut c1_tables = annex_k.clone();
        let one_bit_dc = HuffTable::try_from_bits_vals(&bits1, &[0]).unwrap();
        let one_bit_eob = HuffTable::try_from_bits_vals(&bits1, &[0x00]).unwrap();
        c1_tables.per_component[1] = ComponentTables { dc: one_bit_dc.clone(), ac: one_bit_eob.clone() };
        c1_tables.per_component[2] = ComponentTables { dc: one_bit_dc, ac: one_bit_eob };
        try_validate_scan_tables(&c1_tables).expect("1-bit single-symbol chroma valid");
        let c1_schema = TokenRowSchema::new(c1_tables.clone());
        assert_eq!(c1_schema.min_p_free(), 1);
        assert_eq!(c1_schema.tok_in_bits(), 58);
        assert_eq!(c1_schema.tok_batch_words(), MAX_TOK_BATCH_WORDS);
        assert_eq!(min_bits_per_mcu(&c1_tables, &[0, 1, 2]), 6 + 2 + 2);
        let c1_tok = TokenRowCircuit::build(c1_schema);
        gate_accepts("jpeg.token", c1_tok.compiled.circuit(), &["state_out"]);
        let c1_tok_dri = TokenRowCircuit::build(TokenRowSchema::with_restarts(c1_tables.clone()));
        gate_accepts("jpeg.token_dri", c1_tok_dri.compiled.circuit(), &["state_out"]);

        // Table where 3 x ZRL + slot-63 nonzero is shorter than a 16-bit EOB (`1*3 + 3*1 = 6 < 16`).
        let mut bits_long_eob = [0u8; 16];
        bits_long_eob[0] = 1; // ZRL (0xF0) -> 1 bit ("0")
        bits_long_eob[1] = 1; // 0xE1 (run=14, size=1) -> 2 bits ("10"), + 1 amp bit = 3 bits
        bits_long_eob[15] = 1; // EOB (0x00) -> 16 bits
        let ac_long_eob =
            HuffTable::try_from_bits_vals(&bits_long_eob, &[0xF0, 0xE1, 0x00]).unwrap();
        let mut zrl_tables = annex_k.clone();
        zrl_tables.per_component[0].ac = ac_long_eob;
        assert_eq!(min_bits_per_block(&zrl_tables.per_component[0]), 2 + 3 + 3);

        // Property check: across diverse block patterns and custom tables, actual emitted tokens
        // never exceed `max_emitted_tokens_for_tables`, and actual bits >= `min_bits_per_mcu`.
        let mut reordered_dc_bits = [0u8; 16];
        reordered_dc_bits[2] = 6;
        reordered_dc_bits[3] = 2;
        reordered_dc_bits[4] = 3;
        reordered_dc_bits[5] = 1;
        let reordered_dc = HuffTable::try_from_bits_vals(
            &reordered_dc_bits,
            &[7, 8, 6, 5, 4, 9, 3, 10, 2, 1, 0, 11],
        )
        .unwrap();
        let mut sony_like = annex_k.clone();
        sony_like.per_component[0].dc = reordered_dc.clone();
        sony_like.per_component[1].dc = reordered_dc.clone();
        sony_like.per_component[2].dc = reordered_dc;
        // On high-DC-cost tables (`DC 0` is 5 bits), the tight bound is strictly smaller than Annex K!
        assert!(
            max_emitted_tokens_for_tables(&sony_like, &[0, 1, 2], 167_000, 5_601_767)
                < max_emitted_tokens(&[0, 1, 2], 167_000, 5_601_767)
        );
        assert_eq!(
            token_batch_rows_for_tables(&sony_like, &[0, 1, 2], 10, 5),
            1,
            "token_batch_rows_for_tables must enforce a >= 1 row floor"
        );

        let mut blk_all_zero = [0i16; 64];
        let mut blk_63_nz = [1i16; 64];
        blk_63_nz[0] = 0;
        let mut blk_3zrl_63 = [0i16; 64];
        blk_3zrl_63[63] = 1;
        let mut blk_sparse = [0i16; 64];
        blk_sparse[0] = -511;
        blk_sparse[16] = 3;
        blk_sparse[40] = -2;
        blk_all_zero[0] = 0;

        for tbl in [&c1_tables, &zrl_tables, &sony_like] {
            let comps = [0usize, 1, 2];
            let min_mcu = min_bits_per_mcu(tbl, &comps);
            for y_blk in [&blk_all_zero, &blk_63_nz, &blk_3zrl_63, &blk_sparse] {
                let Ok(y_toks) = encode_block(y_blk, &tbl.per_component[0]) else { continue };
                let c_blk = [0i16; 64];
                let c1_toks = encode_block(&c_blk, &tbl.per_component[1]).unwrap();
                let c2_toks = encode_block(&c_blk, &tbl.per_component[2]).unwrap();
                let mcu_toks: usize = [&y_toks, &c1_toks, &c2_toks]
                    .iter()
                    .map(|arr| arr.iter().flatten().count())
                    .sum();
                let mcu_bits: usize = [&y_toks, &c1_toks, &c2_toks]
                    .iter()
                    .map(|arr| arr.iter().flatten().map(|t| t.len as usize).sum::<usize>())
                    .sum();
                assert!(mcu_bits >= min_mcu, "mcu_bits {mcu_bits} < min_mcu {min_mcu}");
                for m in [1usize, 8, 35] {
                    let total_bits = m * mcu_bits;
                    let n_bytes = total_bits.div_ceil(8);
                    let cap = max_emitted_tokens_for_tables(tbl, &comps, m, n_bytes);
                    assert!(
                        m * mcu_toks <= cap,
                        "emitted {} tokens > bound {cap} (m={m}, n_bytes={n_bytes})",
                        m * mcu_toks
                    );
                }
            }
        }
    }
}
