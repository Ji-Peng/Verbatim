//! End-to-end check of a [`FileWitness`] (or [`CompactedWitness`]) against all entropy circuits.
//!
//! Covers both the single-table [`Circuits`] (`McuCircuit` + `Stream` + `Stuffing` + `Tail`) and
//! the token-compacted [`CompactedCircuits`] (`McuScanCircuit` + `TokenRowCircuit` + `Stream` +
//! `Stuffing` + `Tail`, checking `SCAN_CHANNEL`, `TOKEN_CHANNEL`, and `BYTE_CHANNEL` multisets,
//! all R1CS rows, copy chains, and boundary conditions).

use crate::compact::{
    LinearPortDesc, MCU_ORD_BITS, McuScanCircuit, McuScanSchema, SCAN_DELTA_BITS, SCAN_KEY_BITS,
    SCAN_LOGICAL_AMP, SCAN_LOGICAL_COMP0, SCAN_LOGICAL_COMP1, SCAN_LOGICAL_IS_DC, SCAN_LOGICAL_SYM,
    SLOT_ORD_BITS, TOK_BATCH, TOK_IN_ACT, TOK_IN_AMP, TOK_IN_COMP, TOK_IN_DELTA, TOK_IN_IS_DC,
    TOK_IN_PAD, TOK_IN_SYM, TOK_INACTIVE_SYM, TOK_ST_HAS_PREV, TOK_ST_INACTIVE, TOK_ST_KEY,
    TOK_ST_OFF, TokenRowCircuit, TokenRowSchema, max_emitted_tokens_for_tables,
    mcu_scan_port_descs, token_expected_code_win, token_row_port_descs, token_row_port_descs_all,
};
use crate::eval::{self, LANES, Program, get, get_uint, set, set_uint};
use crate::stream::{
    INDEX_BITS, RST_CTL_STEP, RST_FIN_D, RestartCircuit, StreamCircuit, TAIL_DRI_TOT_ALLOW_TR,
    TAIL_DRI_TOT_EXPECTED, TAIL_DRI_WIN_HAS_TR, TailCircuit, TailDriCircuit, VALID_BIT,
    restart_port_descs, tail_dri_rst_port_desc,
};
use crate::stuffing::{
    BYTE_CHANNEL, RST_ORD_BITS, ST_RST_CNT, ST_Y, ST_YM, StuffCircuit, StuffDriCircuit, byte_bit,
    stuff_dri_port_descs,
};
use crate::tables::ScanTables;
use crate::token::{
    AC_MAG_BITS, DC_BITS, DC_MAG_BITS, McuCircuit, McuSchema, OFF_BITS, TOKEN_CHANNEL, WIN_BITS,
    coef_bit, st_pred,
};
use crate::witness::FileWitness;
use flock_core::circuit::boolean::ValueId;

/// Which instance family a forced witness bit belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    Mcu,
    McuScan,
    Token,
    Restart,
    Stream,
    Stuffing,
    Tail,
}

/// A malicious internal witness bit: after its definition, the value is flipped and every
/// later value is derived from the flipped one.
#[derive(Clone, Copy, Debug)]
pub struct Force {
    pub domain: Domain,
    pub instance: usize,
    pub value: ValueId,
}

pub struct Circuits {
    pub mcu: McuCircuit,
    pub mcu_prog: Program,
    pub restart: RestartCircuit,
    pub restart_prog: Program,
    pub restart_ports: (LinearPortDesc, LinearPortDesc, LinearPortDesc),
    pub stream: StreamCircuit,
    pub stream_prog: Program,
    pub stuff: StuffCircuit,
    pub stuff_prog: Program,
    pub stuff_dri: StuffDriCircuit,
    pub stuff_dri_prog: Program,
    pub stuff_dri_ports: (Vec<LinearPortDesc>, Vec<LinearPortDesc>),
    pub tail: TailCircuit,
    pub tail_prog: Program,
    pub tail_dri: TailDriCircuit,
    pub tail_dri_prog: Program,
    pub tail_dri_rst_port: LinearPortDesc,
}

impl Circuits {
    pub fn new(components: &[usize], tables: ScanTables) -> Self {
        let mcu = McuCircuit::build(McuSchema::new(components.to_vec(), tables));
        let mcu_prog = Program::new(mcu.compiled.circuit());
        let restart = RestartCircuit::build();
        let restart_prog = Program::new(restart.compiled.circuit());
        let restart_ports = restart_port_descs(&restart.ids, true);
        let stream = StreamCircuit::build();
        let stream_prog = Program::new(stream.compiled.circuit());
        let stuff = StuffCircuit::build();
        let stuff_prog = Program::new(stuff.compiled.circuit());
        let stuff_dri = StuffDriCircuit::build();
        let stuff_dri_prog = Program::new(stuff_dri.compiled.circuit());
        let stuff_dri_ports = stuff_dri_port_descs(&stuff_dri.ids);
        let tail = TailCircuit::build();
        let tail_prog = Program::new(tail.compiled.circuit());
        let tail_dri = TailDriCircuit::build();
        let tail_dri_prog = Program::new(tail_dri.compiled.circuit());
        let tail_dri_rst_port = tail_dri_rst_port_desc(&tail_dri.ids);
        Self {
            mcu,
            mcu_prog,
            restart,
            restart_prog,
            restart_ports,
            stream,
            stream_prog,
            stuff,
            stuff_prog,
            stuff_dri,
            stuff_dri_prog,
            stuff_dri_ports,
            tail,
            tail_prog,
            tail_dri,
            tail_dri_prog,
            tail_dri_rst_port,
        }
    }
}

/// Token-compacted circuit bundle (`McuScanCircuit` + `TokenRowCircuit` + `Restart` + `Stream` + `Stuffing` + `Tail`).
pub struct CompactedCircuits {
    pub scan: McuScanCircuit,
    pub scan_prog: Program,
    pub scan_ports: Vec<LinearPortDesc>,
    pub tok: TokenRowCircuit,
    pub tok_prog: Program,
    pub tok_send_ports: Vec<LinearPortDesc>,
    pub tok_recv_ports: Vec<LinearPortDesc>,
    pub tok_dri: TokenRowCircuit,
    pub tok_dri_prog: Program,
    pub tok_dri_ports: (Vec<LinearPortDesc>, Vec<LinearPortDesc>, Vec<LinearPortDesc>),
    pub restart: RestartCircuit,
    pub restart_prog: Program,
    pub restart_ports: (LinearPortDesc, LinearPortDesc, LinearPortDesc),
    pub stream: StreamCircuit,
    pub stream_prog: Program,
    pub stuff: StuffCircuit,
    pub stuff_prog: Program,
    pub stuff_dri: StuffDriCircuit,
    pub stuff_dri_prog: Program,
    pub stuff_dri_ports: (Vec<LinearPortDesc>, Vec<LinearPortDesc>),
    pub tail: TailCircuit,
    pub tail_prog: Program,
    pub tail_dri: TailDriCircuit,
    pub tail_dri_prog: Program,
    pub tail_dri_rst_port: LinearPortDesc,
}

impl CompactedCircuits {
    pub fn new(components: &[usize], tables: ScanTables) -> Self {
        let scan = McuScanCircuit::build(McuScanSchema::new(components.to_vec()));
        let scan_prog = Program::new(scan.compiled.circuit());
        let scan_ports = mcu_scan_port_descs(&scan.schema, &scan.ids, true);
        let tok = TokenRowCircuit::build(TokenRowSchema::new(tables.clone()));
        let tok_prog = Program::new(tok.compiled.circuit());
        let (tok_send_ports, tok_recv_ports) = token_row_port_descs(&tok.schema, &tok.ids);
        let tok_dri = TokenRowCircuit::build(TokenRowSchema::with_restarts(tables));
        let tok_dri_prog = Program::new(tok_dri.compiled.circuit());
        let tok_dri_ports = token_row_port_descs_all(&tok_dri.schema, &tok_dri.ids);
        let restart = RestartCircuit::build();
        let restart_prog = Program::new(restart.compiled.circuit());
        let restart_ports = restart_port_descs(&restart.ids, true);
        let stream = StreamCircuit::build();
        let stream_prog = Program::new(stream.compiled.circuit());
        let stuff = StuffCircuit::build();
        let stuff_prog = Program::new(stuff.compiled.circuit());
        let stuff_dri = StuffDriCircuit::build();
        let stuff_dri_prog = Program::new(stuff_dri.compiled.circuit());
        let stuff_dri_ports = stuff_dri_port_descs(&stuff_dri.ids);
        let tail = TailCircuit::build();
        let tail_prog = Program::new(tail.compiled.circuit());
        let tail_dri = TailDriCircuit::build();
        let tail_dri_prog = Program::new(tail_dri.compiled.circuit());
        let tail_dri_rst_port = tail_dri_rst_port_desc(&tail_dri.ids);
        Self {
            scan,
            scan_prog,
            scan_ports,
            tok,
            tok_prog,
            tok_send_ports,
            tok_recv_ports,
            tok_dri,
            tok_dri_prog,
            tok_dri_ports,
            restart,
            restart_prog,
            restart_ports,
            stream,
            stream_prog,
            stuff,
            stuff_prog,
            stuff_dri,
            stuff_dri_prog,
            stuff_dri_ports,
            tail,
            tail_prog,
            tail_dri,
            tail_dri_prog,
            tail_dri_rst_port,
        }
    }
}

/// Incoming state of one [`TokenRowCircuit`] batch row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokStateInput {
    pub offset: u32,
    pub key_prev: u32,
    pub prev_inactive: bool,
    pub has_prev: bool,
}

/// Explicit witness inputs for one slot inside a [`TokenRowCircuit`] batch row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokSlotInput {
    pub act: bool,
    pub is_dc: bool,
    pub comp: u8,
    pub sym: u8,
    pub amp: u16,
    pub delta: u16,
    pub pad_in: u32,
}

/// Full witness for [`CompactedCircuits`], exposing `scan_pred`, `batch_state_in`, `tok_slots`,
/// and `restart_key_in` directly so adversarial tests can forge arbitrary `McuScan`, `TokenRow`,
/// and `Restart` witnesses without going through an honest encoder.
#[derive(Clone, Debug)]
pub struct CompactedWitness {
    pub base: FileWitness,
    pub scan_pred: Vec<[i16; 3]>,
    pub batch_state_in: Vec<TokStateInput>,
    pub tok_slots: Vec<TokSlotInput>,
    pub restart_key_in: Vec<u32>,
}

impl CompactedWitness {
    /// Translate a (possibly mutated) `FileWitness` into a `CompactedWitness` without panicking on
    /// invalid sign-zero, out-of-range DC, undefined Huffman symbols, or wrapped offsets, so every
    /// mutation reaches the circuit and multiset checks.
    pub fn from_file_witness(w: &FileWitness, tables: &ScanTables) -> Self {
        let min_p = TokenRowSchema::new(tables.clone()).min_p_free();
        let ri = w.public.restart_interval as usize;
        let expected_restarts =
            if ri > 0 && w.public.mcu_count > 0 { (w.public.mcu_count - 1) / ri } else { 0 };
        let t_cap = max_emitted_tokens_for_tables(
            tables,
            &w.public.components,
            w.public.mcu_count,
            w.public.n_bytes,
        )
        .saturating_add(expected_restarts);
        let n_batches = t_cap.div_ceil(TOK_BATCH).max(1);
        let scan_pred: Vec<[i16; 3]> = w.mcus.iter().map(|m| m.pred).collect();
        let restart_key_in: Vec<u32> = (0..expected_restarts)
            .map(|k| ((((k + 1) * ri - 1) as u32) << SLOT_ORD_BITS) | 511)
            .collect();

        // `(slot, key, Some(len) for normal token | None for restart alignment)`
        let mut emitted: Vec<(TokSlotInput, u32, Option<u8>)> = Vec::new();
        let mut prev_key = 0u32;
        let mut has_prev = false;

        for m in 0..w.public.mcu_count.min(w.mcus.len()) {
            if ri > 0 && m > 0 && m.is_multiple_of(ri) {
                let key_rst = (((m - 1) as u32) << SLOT_ORD_BITS) | 511;
                let delta = if !has_prev {
                    key_rst & ((1u32 << SCAN_DELTA_BITS) - 1)
                } else {
                    key_rst.wrapping_sub(prev_key).wrapping_sub(1)
                        & ((1u32 << SCAN_DELTA_BITS) - 1)
                } as u16;
                prev_key = key_rst;
                has_prev = true;
                emitted.push((
                    TokSlotInput {
                        act: true,
                        is_dc: false,
                        comp: 3,
                        sym: TOK_INACTIVE_SYM,
                        amp: 0,
                        delta,
                        pad_in: 0,
                    },
                    key_rst,
                    None,
                ));
            }
            let mcu = &w.mcus[m];
            for (b, blk) in mcu.blocks.iter().enumerate() {
                let comp = w.public.components[b] as u8;
                let push_slot = |emitted: &mut Vec<(TokSlotInput, u32, Option<u8>)>,
                                 prev_key: &mut u32,
                                 has_prev: &mut bool,
                                 k: usize,
                                 is_dc: bool,
                                 sym: u8,
                                 amp: u16| {
                    let key = ((m as u32) << SLOT_ORD_BITS) | (64 * b + k) as u32;
                    let (len, code_sh) =
                        token_expected_code_win(tables, comp as usize, is_dc, sym).unwrap_or((0, 0));
                    let tok_val = code_sh ^ (amp as u32);
                    let win = blk.win[k];
                    let mut pad_in = 0u32;
                    for p in min_p..WIN_BITS {
                        if (((win >> p) ^ (tok_val >> p)) & 1) == 1 {
                            pad_in |= 1u32 << (p - min_p);
                        }
                    }
                    let delta = if !*has_prev {
                        key & ((1u32 << SCAN_DELTA_BITS) - 1)
                    } else {
                        key.wrapping_sub(*prev_key).wrapping_sub(1) & ((1u32 << SCAN_DELTA_BITS) - 1)
                    } as u16;
                    *prev_key = key;
                    *has_prev = true;
                    emitted.push((
                        TokSlotInput { act: true, is_dc, comp, sym, amp, delta, pad_in },
                        key,
                        Some(len),
                    ));
                };

                // DC slot (k = 0).
                let sz0 = if blk.mag[0] == 0 {
                    0u8
                } else {
                    (16 - blk.mag[0].leading_zeros()) as u8
                };
                let amp0 = if blk.sign[0] && sz0 > 0 {
                    blk.mag[0] ^ ((1u16 << sz0.min(15)) - 1)
                } else {
                    blk.mag[0]
                };
                push_slot(&mut emitted, &mut prev_key, &mut has_prev, 0, true, sz0, amp0);

                // AC slots (k = 1..64).
                let last_nz = (1..64).rev().find(|&k| blk.mag[k] != 0);
                match last_nz {
                    None => {
                        push_slot(&mut emitted, &mut prev_key, &mut has_prev, 1, false, 0x00, 0);
                    }
                    Some(last) => {
                        let mut run = 0u8;
                        for k in 1..=last {
                            if blk.mag[k] == 0 {
                                run += 1;
                                if run == 16 {
                                    push_slot(
                                        &mut emitted,
                                        &mut prev_key,
                                        &mut has_prev,
                                        k,
                                        false,
                                        0xF0,
                                        0,
                                    );
                                    run = 0;
                                }
                            } else {
                                let sz = (16 - blk.mag[k].leading_zeros()) as u8;
                                let amp = if blk.sign[k] {
                                    blk.mag[k] ^ ((1u16 << sz.min(15)) - 1)
                                } else {
                                    blk.mag[k]
                                };
                                push_slot(
                                    &mut emitted,
                                    &mut prev_key,
                                    &mut has_prev,
                                    k,
                                    false,
                                    (run << 4) | sz,
                                    amp,
                                );
                                run = 0;
                            }
                        }
                        if last < 63 {
                            push_slot(
                                &mut emitted,
                                &mut prev_key,
                                &mut has_prev,
                                last + 1,
                                false,
                                0x00,
                                0,
                            );
                        }
                    }
                }
            }
        }

        let mask28 = (1u32 << OFF_BITS) - 1;
        let mut st_off = w.mcus.first().map_or(0, |m| m.offset & mask28);
        let mut st_key = 0u32;
        let mut st_inact = false;
        let mut st_has_prev = false;
        let mut batch_state_in = Vec::with_capacity(n_batches);
        let mut tok_slots = Vec::with_capacity(n_batches * TOK_BATCH);
        let mut iter = emitted.into_iter();

        for _ in 0..n_batches {
            batch_state_in.push(TokStateInput {
                offset: st_off,
                key_prev: st_key,
                prev_inactive: st_inact,
                has_prev: st_has_prev,
            });
            for _ in 0..TOK_BATCH {
                if let Some((slot, key, len_opt)) = iter.next() {
                    let inc = match len_opt {
                        Some(len) => len as u32,
                        None => (8 - (st_off % 8)) % 8,
                    };
                    st_off = (st_off + inc) & mask28;
                    st_key = key;
                    st_inact = false;
                    st_has_prev = true;
                    tok_slots.push(slot);
                } else {
                    st_inact = true;
                    st_has_prev = true;
                    tok_slots.push(TokSlotInput {
                        act: false,
                        is_dc: false,
                        comp: 0,
                        sym: TOK_INACTIVE_SYM,
                        amp: 0,
                        delta: 0,
                        pad_in: 0,
                    });
                }
            }
        }

        Self { base: w.clone(), scan_pred, batch_state_in, tok_slots, restart_key_in }
    }
}

#[derive(Debug)]
pub struct Outcome {
    pub row_failures: Vec<String>,
    pub copy_failures: Vec<String>,
    pub boundary_failures: Vec<String>,
    pub scan_sends: usize,
    pub scan_recvs: usize,
    pub token_sends: usize,
    pub token_recvs: usize,
    pub byte_sends: usize,
    pub byte_recvs: usize,
    pub rst_align_sends: usize,
    pub rst_align_recvs: usize,
    pub rst_marker_sends: usize,
    pub rst_marker_recvs: usize,
    pub scan_multiset_equal: bool,
    pub token_multiset_equal: bool,
    pub byte_multiset_equal: bool,
    pub rst_align_multiset_equal: bool,
    pub rst_marker_multiset_equal: bool,
}

impl Default for Outcome {
    fn default() -> Self {
        Self {
            row_failures: Vec::new(),
            copy_failures: Vec::new(),
            boundary_failures: Vec::new(),
            scan_sends: 0,
            scan_recvs: 0,
            token_sends: 0,
            token_recvs: 0,
            byte_sends: 0,
            byte_recvs: 0,
            rst_align_sends: 0,
            rst_align_recvs: 0,
            rst_marker_sends: 0,
            rst_marker_recvs: 0,
            scan_multiset_equal: true,
            token_multiset_equal: false,
            byte_multiset_equal: false,
            rst_align_multiset_equal: true,
            rst_marker_multiset_equal: true,
        }
    }
}

impl Outcome {
    pub fn accepted(&self) -> bool {
        self.row_failures.is_empty()
            && self.copy_failures.is_empty()
            && self.boundary_failures.is_empty()
            && self.scan_multiset_equal
            && self.token_multiset_equal
            && self.byte_multiset_equal
            && self.rst_align_multiset_equal
            && self.rst_marker_multiset_equal
    }

    /// Which checks reject.
    pub fn caught_by(&self) -> Vec<&'static str> {
        let mut v = Vec::new();
        if !self.row_failures.is_empty() {
            v.push("constraint");
        }
        if !self.copy_failures.is_empty() {
            v.push("copy");
        }
        if !self.boundary_failures.is_empty() {
            v.push("boundary");
        }
        if !self.scan_multiset_equal {
            v.push("scan-multiset");
        }
        if !self.token_multiset_equal {
            v.push("token-multiset");
        }
        if !self.byte_multiset_equal {
            v.push("byte-multiset");
        }
        if !self.rst_align_multiset_equal {
            v.push("rst-align-multiset");
        }
        if !self.rst_marker_multiset_equal {
            v.push("rst-marker-multiset");
        }
        v
    }
}

fn lane_mask(n: usize) -> u64 {
    if n == 64 { u64::MAX } else { (1u64 << n) - 1 }
}

fn run_batch(prog: &Program, values: &mut [u64], lanes: u64, force: Option<(ValueId, usize)>) -> eval::Failures {
    let f = match force {
        Some((v, lane)) => {
            prog.run_forcing(values, v.index() as u32, 1u64 << lane);
            prog.check(values)
        }
        None => prog.run(values),
    };
    f.tap_lanes(lanes)
}

trait TapLanes {
    fn tap_lanes(self, lanes: u64) -> Self;
}
impl TapLanes for eval::Failures {
    fn tap_lanes(mut self, lanes: u64) -> Self {
        self.lanes &= lanes;
        self.first_row.retain(|&(l, _)| lanes >> l & 1 == 1);
        self
    }
}

fn force_in(force: Option<Force>, domain: Domain, base: usize, n: usize) -> Option<(ValueId, usize)> {
    force.and_then(|f| {
        (f.domain == domain && f.instance >= base && f.instance < base + n)
            .then(|| (f.value, f.instance - base))
    })
}

fn row_name(prog_circuit: &flock_core::circuit::boolean::BooleanCircuit, row: usize) -> String {
    let r = &prog_circuit.rows()[row];
    match r.defined_value() {
        Some(v) => prog_circuit
            .schema()
            .iter()
            .find(|c| c.values.contains(&v))
            .map_or_else(|| format!("row {row}"), |c| format!("row {row} defining {}", c.name)),
        None => format!("constraint row {row}"),
    }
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

pub fn verify(c: &Circuits, w: &FileWitness) -> Outcome {
    verify_with(c, w, None)
}

pub fn verify_with(c: &Circuits, w: &FileWitness, force: Option<Force>) -> Outcome {
    let mut out = Outcome::default();
    let mut token_send: Vec<u128> = Vec::new();
    let mut token_recv: Vec<u128> = Vec::new();
    let mut byte_send: Vec<u128> = Vec::new();
    let mut byte_recv: Vec<u128> = Vec::new();
    let p = &w.public;

    for ch in [TOKEN_CHANNEL, BYTE_CHANNEL] {
        let mut shapes: Vec<Vec<usize>> = [&c.mcu_prog, &c.stream_prog, &c.stuff_prog, &c.tail_prog]
            .iter()
            .flat_map(|prog| prog.channel_widths(ch))
            .collect();
        shapes.sort();
        shapes.dedup();
        assert!(shapes.len() <= 1, "channel {ch} has differing field shapes: {shapes:?}");
    }

    // ---- MCUs ----
    let ids = &c.mcu.ids;
    let prog = &c.mcu_prog;
    let mut state_out: Vec<(u64, [u64; 3])> = Vec::with_capacity(w.mcus.len());
    for (chunk_idx, chunk) in w.mcus.chunks(LANES).enumerate() {
        let base = chunk_idx * LANES;
        let mut v = prog.blank();
        for (lane, m) in chunk.iter().enumerate() {
            set(&mut v, ids.ctl[0], lane, base + lane < p.mcu_count);
            set_uint(&mut v, &ids.state_in[..OFF_BITS], lane, m.offset as u64);
            for comp in 0..3 {
                let s = st_pred(comp);
                set_uint(&mut v, &ids.state_in[s..s + DC_BITS], lane, m.pred[comp] as u16 as u64);
            }
            for (bi, blk) in m.blocks.iter().enumerate() {
                let bc = &ids.blocks[bi];
                let coef = bc.coef_bits();
                let win = bc.win_bits();
                for k in 0..64 {
                    let o = coef_bit(k);
                    let nm = if k == 0 { DC_MAG_BITS } else { AC_MAG_BITS };
                    set(&mut v, coef[o], lane, blk.sign[k]);
                    set_uint(&mut v, &coef[o + 1..o + 1 + nm], lane, blk.mag[k] as u64);
                    set_uint(&mut v, &win[WIN_BITS * k..WIN_BITS * (k + 1)], lane, blk.win[k] as u64);
                }
            }
        }
        let lanes = lane_mask(chunk.len());
        let f = run_batch(prog, &mut v, lanes, force_in(force, Domain::Mcu, base, chunk.len()));
        for &(lane, row) in &f.first_row {
            out.row_failures.push(format!("mcu {}: {}", base + lane, row_name(c.mcu.compiled.circuit(), row)));
        }
        for lane in 0..chunk.len() {
            let off = get_uint(&v, &ids.state_out[..OFF_BITS], lane);
            let preds = std::array::from_fn(|comp| {
                let s = st_pred(comp);
                get_uint(&v, &ids.state_out[s..s + DC_BITS], lane)
            });
            state_out.push((off, preds));
        }
        prog.tuples(&v, lanes, TOKEN_CHANNEL, true, &mut token_send);
    }
    let pack_state = |m: &crate::witness::McuInput| -> (u64, [u64; 3]) {
        (m.offset as u64, std::array::from_fn(|c| m.pred[c] as u16 as u64 & 0xFFF))
    };
    if let Some(first) = w.mcus.first()
        && pack_state(first) != (0, [0; 3]) {
            out.boundary_failures.push("first MCU state is not zero".into());
        }
    let ri = p.restart_interval as usize;
    let mut rst_align_send: Vec<u128> = Vec::new();
    // Note: legacy `McuCircuit` does not participate in `DRI` proving (`verbatim-jpeg` uses
    // compacted `McuScanCircuit` + `TokenRowCircuit`, where `TokenRowDri` enforces scan-key
    // ordering and emits `RST_ALIGN_CHANNEL` tuples in-circuit). In standalone `harness::verify`
    // tests, the boundary/alignment loop below acts solely as a reference oracle check so
    // `StuffDriCircuit`, `RestartCircuit`, and `TailDriCircuit` can be exercised against both
    // `Circuits` and `CompactedCircuits`.
    for i in 1..w.mcus.len() {
        if ri > 0 && i < p.mcu_count && i.is_multiple_of(ri) {
            let k = i / ri - 1;
            let want_d = w.restarts.get(k).map_or(u64::MAX, |r| 8 * r.d as u64);
            let got = pack_state(&w.mcus[i]);
            if got.1 != [0; 3] {
                out.boundary_failures.push(format!("MCU {i} predictor state not reset at restart {k}"));
            }
            if got.0 != want_d {
                out.copy_failures.push(format!("MCU {i} offset {} != 8 * d_{k} ({want_d})", got.0));
            }
            let key_rst = (((i - 1) as u128) << SLOT_ORD_BITS) | 511;
            rst_align_send.push(key_rst | ((state_out[i - 1].0 as u128) << SCAN_KEY_BITS));
        } else if pack_state(&w.mcus[i]) != state_out[i - 1] {
            out.copy_failures.push(format!("MCU state chain broken at {i}"));
        }
    }
    let expected_restarts = if ri > 0 && p.mcu_count > 0 { (p.mcu_count - 1) / ri } else { 0 };
    let default_keys: Vec<u32> = (0..expected_restarts)
        .map(|k| ((((k + 1) * ri - 1) as u32) << SLOT_ORD_BITS) | 511)
        .collect();

    verify_tail_stream_stuffing(
        &c.restart,
        &c.restart_prog,
        &c.restart_ports,
        &default_keys,
        &c.tail,
        &c.tail_prog,
        &c.tail_dri,
        &c.tail_dri_prog,
        &c.tail_dri_rst_port,
        &c.stream,
        &c.stream_prog,
        &c.stuff,
        &c.stuff_prog,
        &c.stuff_dri,
        &c.stuff_dri_prog,
        &c.stuff_dri_ports,
        w,
        state_out.last().map(|s| s.0),
        force,
        &mut out,
        &mut token_send,
        &mut token_recv,
        &mut byte_send,
        &mut byte_recv,
        &mut rst_align_send,
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn verify_tail_stream_stuffing(
    restart_c: &RestartCircuit,
    restart_prog: &Program,
    restart_ports: &(LinearPortDesc, LinearPortDesc, LinearPortDesc),
    restart_key_in: &[u32],
    tail_c: &TailCircuit,
    tail_prog: &Program,
    tail_dri_c: &TailDriCircuit,
    tail_dri_prog: &Program,
    tail_dri_rst_port: &LinearPortDesc,
    stream_c: &StreamCircuit,
    stream_prog: &Program,
    stuff_c: &StuffCircuit,
    stuff_prog: &Program,
    stuff_dri_c: &StuffDriCircuit,
    stuff_dri_prog: &Program,
    stuff_dri_ports: &(Vec<LinearPortDesc>, Vec<LinearPortDesc>),
    w: &FileWitness,
    last_off_out: Option<u64>,
    force: Option<Force>,
    out: &mut Outcome,
    token_send: &mut Vec<u128>,
    token_recv: &mut Vec<u128>,
    byte_send: &mut Vec<u128>,
    byte_recv: &mut Vec<u128>,
    rst_align_send: &mut Vec<u128>,
) {
    let p = &w.public;
    let ri = p.restart_interval as usize;
    let expected_restarts = if ri > 0 && p.mcu_count > 0 { (p.mcu_count - 1) / ri } else { 0 };
    let mut rst_align_recv: Vec<u128> = Vec::new();
    let mut rst_marker_send: Vec<u128> = Vec::new();
    let mut rst_marker_recv: Vec<u128> = Vec::new();

    // ---- Restart rows (when `expected_restarts > 0`) ----
    if ri > 0 {
        if w.restarts.len() != expected_restarts || restart_key_in.len() != expected_restarts {
            out.boundary_failures.push(format!(
                "restart witness count ({}, keys {}) != expected {expected_restarts}",
                w.restarts.len(),
                restart_key_in.len()
            ));
        } else if expected_restarts > 0 {
            let r_ids = &restart_c.ids;
            let step = ((ri as u64) << SLOT_ORD_BITS) & ((1u64 << SCAN_KEY_BITS) - 1);
            let mut key_out: Vec<u32> = Vec::with_capacity(expected_restarts);
            for (chunk_idx, chunk) in w.restarts.chunks(LANES).enumerate() {
                let base = chunk_idx * LANES;
                let mut v = restart_prog.blank();
                for (lane, ri_in) in chunk.iter().enumerate() {
                    let k = base + lane;
                    set(&mut v, r_ids.ctl[0], lane, true);
                    set_uint(&mut v, &r_ids.ctl[1..1 + RST_ORD_BITS], lane, k as u64);
                    set_uint(
                        &mut v,
                        &r_ids.ctl[RST_CTL_STEP..RST_CTL_STEP + SCAN_KEY_BITS],
                        lane,
                        step,
                    );
                    set_uint(&mut v, &r_ids.state_in[..SCAN_KEY_BITS], lane, restart_key_in[k] as u64);
                    set_uint(&mut v, &r_ids.fin[..OFF_BITS], lane, ri_in.o_end as u64);
                    set_uint(&mut v, &r_ids.fin[RST_FIN_D..RST_FIN_D + INDEX_BITS], lane, ri_in.d as u64);
                    set_uint(&mut v, &r_ids.win[..WIN_BITS], lane, ri_in.win as u64);
                }
                let lanes = lane_mask(chunk.len());
                let f = run_batch(
                    restart_prog,
                    &mut v,
                    lanes,
                    force_in(force, Domain::Restart, base, chunk.len()),
                );
                for &(lane, row) in &f.first_row {
                    out.row_failures.push(format!(
                        "restart {}: {}",
                        base + lane,
                        row_name(restart_c.compiled.circuit(), row)
                    ));
                }
                for lane in 0..chunk.len() {
                    if let Some(ts) = eval_lin_port(&v, lane, &restart_ports.0) {
                        token_send.push(ts);
                    }
                    if let Some(ar) = eval_lin_port(&v, lane, &restart_ports.1) {
                        rst_align_recv.push(ar);
                    }
                    if let Some(mr) = eval_lin_port(&v, lane, &restart_ports.2) {
                        rst_marker_recv.push(mr);
                    }
                    key_out.push(get_uint(&v, &r_ids.state_out[..SCAN_KEY_BITS], lane) as u32);
                }
            }
            let first_want = ((((ri - 1) as u32) << SLOT_ORD_BITS) | 511) & ((1u32 << SCAN_KEY_BITS) - 1);
            if restart_key_in[0] != first_want {
                out.boundary_failures.push("first Restart key_rst does not match ((Ri - 1) << 9) | 511".into());
            }
            for k in 1..expected_restarts {
                if restart_key_in[k] != key_out[k - 1] {
                    out.copy_failures.push(format!("Restart key_rst chain broken at {k}"));
                }
            }
        }
    } else if !w.restarts.is_empty() {
        out.boundary_failures.push("restarts non-empty when restart_interval == 0".into());
    }

    // ---- Stream ----
    let s = &stream_c.ids;
    for (chunk_idx, chunk) in w.stream.chunks(LANES).enumerate() {
        let base = chunk_idx * LANES;
        let mut v = stream_prog.blank();
        for (lane, si) in chunk.iter().enumerate() {
            let i = base + lane;
            for t in 0..128 {
                set(&mut v, s.cur[t], lane, si.cur >> t & 1 == 1);
                set(&mut v, s.prev[t], lane, si.prev >> t & 1 == 1);
                set(&mut v, s.start[t], lane, si.start >> t & 1 == 1);
            }
            set_uint(&mut v, &s.pos[..crate::stream::POS_BITS], lane, i as u64);
            for byte in 0..16 {
                set(&mut v, s.pos[VALID_BIT + byte], lane, 16 * i + byte < p.n_bytes);
            }
        }
        let lanes = lane_mask(chunk.len());
        let f = run_batch(stream_prog, &mut v, lanes, force_in(force, Domain::Stream, base, chunk.len()));
        for &(lane, row) in &f.first_row {
            out.row_failures.push(format!("stream {}: {}", base + lane, row_name(stream_c.compiled.circuit(), row)));
        }
        stream_prog.tuples(&v, lanes, TOKEN_CHANNEL, false, token_recv);
        stream_prog.tuples(&v, lanes, BYTE_CHANNEL, false, byte_recv);
    }
    if w.stream.first().is_some_and(|s| s.prev != 0) {
        out.boundary_failures.push("first stream word's look-behind is not zero".into());
    }
    for i in 1..w.stream.len() {
        if w.stream[i].prev != w.stream[i - 1].cur {
            out.copy_failures.push(format!("stream look-behind broken at {i}"));
        }
    }

    // ---- Stuffing + Tail ----
    if ri == 0 {
        let t = &tail_c.ids;
        let mut v = tail_prog.blank();
        set_uint(&mut v, &t.fin[..OFF_BITS], 0, w.tail.fin_offset as u64);
        set_uint(&mut v, &t.win[..WIN_BITS], 0, w.tail.win as u64);
        set_uint(&mut v, &t.total[..INDEX_BITS], 0, p.n_bytes as u64);
        let f = run_batch(tail_prog, &mut v, 1, force_in(force, Domain::Tail, 0, 1));
        for &(_, row) in &f.first_row {
            out.row_failures.push(format!("tail: {}", row_name(tail_c.compiled.circuit(), row)));
        }
        if last_off_out != Some(w.tail.fin_offset as u64) {
            out.copy_failures.push("tail offset differs from the last token state".into());
        }
        tail_prog.tuples(&v, 1, TOKEN_CHANNEL, true, token_send);

        let st = &stuff_c.ids;
        let mut stuff_out: Vec<(u64, bool, bool)> = Vec::new();
        for (chunk_idx, chunk) in w.stuffing.chunks(LANES).enumerate() {
            let base = chunk_idx * LANES;
            let mut v = stuff_prog.blank();
            for (lane, si) in chunk.iter().enumerate() {
                let blk = p.stuff_first_block + base + lane;
                for j in 0..64 {
                    for u in 0..8 {
                        let (wd, pos) = byte_bit(j, u);
                        set(&mut v, st.msg[wd][pos], lane, si.bytes[j] >> u & 1 == 1);
                    }
                    let fp = 64 * blk + j;
                    set(&mut v, st.flags[j], lane, fp >= p.ecs_start && fp < p.ecs_end);
                    set(&mut v, st.flags[64 + j], lane, fp == p.ecs_end);
                }
                set_uint(&mut v, &st.state_in[..INDEX_BITS], lane, si.d as u64);
                set(&mut v, st.state_in[ST_Y], lane, si.y);
                set(&mut v, st.state_in[ST_YM], lane, si.ym);
            }
            let lanes = lane_mask(chunk.len());
            let f = run_batch(stuff_prog, &mut v, lanes, force_in(force, Domain::Stuffing, base, chunk.len()));
            for &(lane, row) in &f.first_row {
                out.row_failures.push(format!("stuffing {}: {}", base + lane, row_name(stuff_c.compiled.circuit(), row)));
            }
            for lane in 0..chunk.len() {
                stuff_out.push((
                    get_uint(&v, &st.state_out[..INDEX_BITS], lane),
                    eval::get(&v, st.state_out[ST_Y], lane),
                    eval::get(&v, st.state_out[ST_YM], lane),
                ));
            }
            stuff_prog.tuples(&v, lanes, BYTE_CHANNEL, true, byte_send);
        }
        if let Some(first) = w.stuffing.first()
            && (first.d, first.y, first.ym) != (0, false, false) {
                out.boundary_failures.push("first stuffing state is not zero".into());
            }
        for i in 1..w.stuffing.len() {
            let si = &w.stuffing[i];
            if (si.d as u64, si.y, si.ym) != stuff_out[i - 1] {
                out.copy_failures.push(format!("stuffing state chain broken at {i}"));
            }
        }
        if stuff_out.last().map(|s| s.0) != Some(p.n_bytes as u64) {
            out.boundary_failures.push("final destuffed count differs from N".into());
        }
    } else {
        let st = &stuff_dri_c.ids;
        let mut stuff_out: Vec<(u64, bool, bool, u64)> = Vec::new();
        for (chunk_idx, chunk) in w.stuffing.chunks(LANES).enumerate() {
            let base = chunk_idx * LANES;
            let mut v = stuff_dri_prog.blank();
            for (lane, si) in chunk.iter().enumerate() {
                let blk = p.stuff_first_block + base + lane;
                for j in 0..64 {
                    for u in 0..8 {
                        let (wd, pos) = byte_bit(j, u);
                        set(&mut v, st.msg[wd][pos], lane, si.bytes[j] >> u & 1 == 1);
                    }
                    let fp = 64 * blk + j;
                    set(&mut v, st.flags[j], lane, fp >= p.ecs_start && fp < p.ecs_end);
                    set(&mut v, st.flags[64 + j], lane, fp == p.ecs_end);
                }
                set_uint(&mut v, &st.state_in[..INDEX_BITS], lane, si.d as u64);
                set(&mut v, st.state_in[ST_Y], lane, si.y);
                set(&mut v, st.state_in[ST_YM], lane, si.ym);
                set_uint(
                    &mut v,
                    &st.state_in[ST_RST_CNT..ST_RST_CNT + RST_ORD_BITS],
                    lane,
                    si.rst_cnt as u64,
                );
            }
            let lanes = lane_mask(chunk.len());
            let f = run_batch(
                stuff_dri_prog,
                &mut v,
                lanes,
                force_in(force, Domain::Stuffing, base, chunk.len()),
            );
            for &(lane, row) in &f.first_row {
                out.row_failures.push(format!(
                    "stuffing_dri {}: {}",
                    base + lane,
                    row_name(stuff_dri_c.compiled.circuit(), row)
                ));
            }
            for lane in 0..chunk.len() {
                for bp in &stuff_dri_ports.0 {
                    if let Some(tup) = eval_lin_port(&v, lane, bp) {
                        byte_send.push(tup);
                    }
                }
                for rp in &stuff_dri_ports.1 {
                    if let Some(tup) = eval_lin_port(&v, lane, rp) {
                        rst_marker_send.push(tup);
                    }
                }
                stuff_out.push((
                    get_uint(&v, &st.state_out[..INDEX_BITS], lane),
                    eval::get(&v, st.state_out[ST_Y], lane),
                    eval::get(&v, st.state_out[ST_YM], lane),
                    get_uint(&v, &st.state_out[ST_RST_CNT..ST_RST_CNT + RST_ORD_BITS], lane),
                ));
            }
        }
        if let Some(first) = w.stuffing.first()
            && (first.d, first.y, first.ym, first.rst_cnt) != (0, false, false, 0) {
                out.boundary_failures.push("first stuffing_dri state is not zero".into());
            }
        for i in 1..w.stuffing.len() {
            let si = &w.stuffing[i];
            if (si.d as u64, si.y, si.ym, si.rst_cnt as u64) != stuff_out[i - 1] {
                out.copy_failures.push(format!("stuffing_dri state chain broken at {i}"));
            }
        }

        let t = &tail_dri_c.ids;
        let mut v = tail_dri_prog.blank();
        set_uint(&mut v, &t.fin[..OFF_BITS], 0, w.tail.fin_offset as u64);
        set_uint(&mut v, &t.win[..WIN_BITS], 0, w.tail.win as u64);
        set(&mut v, t.win[TAIL_DRI_WIN_HAS_TR], 0, w.tail.has_trailing_rst);
        set_uint(&mut v, &t.total[..INDEX_BITS], 0, p.n_bytes as u64);
        let allow_tr = p.mcu_count > 0 && p.mcu_count.is_multiple_of(ri);
        set(&mut v, t.total[TAIL_DRI_TOT_ALLOW_TR], 0, allow_tr);
        set_uint(
            &mut v,
            &t.total[TAIL_DRI_TOT_EXPECTED..TAIL_DRI_TOT_EXPECTED + RST_ORD_BITS],
            0,
            expected_restarts as u64,
        );
        if let Some(&(sd, sy, sym, srst)) = stuff_out.last() {
            set_uint(&mut v, &t.stuff_fin[..INDEX_BITS], 0, sd);
            set(&mut v, t.stuff_fin[ST_Y], 0, sy);
            set(&mut v, t.stuff_fin[ST_YM], 0, sym);
            set_uint(&mut v, &t.stuff_fin[ST_RST_CNT..ST_RST_CNT + RST_ORD_BITS], 0, srst);
        }
        let f = run_batch(tail_dri_prog, &mut v, 1, force_in(force, Domain::Tail, 0, 1));
        for &(_, row) in &f.first_row {
            out.row_failures
                .push(format!("tail_dri: {}", row_name(tail_dri_c.compiled.circuit(), row)));
        }
        if last_off_out != Some(w.tail.fin_offset as u64) {
            out.copy_failures.push("tail offset differs from the last token state".into());
        }
        tail_dri_prog.tuples(&v, 1, TOKEN_CHANNEL, true, token_send);
        if let Some(tr) = eval_lin_port(&v, 0, tail_dri_rst_port) {
            rst_marker_recv.push(tr);
        }
    }

    out.token_sends = token_send.len();
    out.token_recvs = token_recv.len();
    out.byte_sends = byte_send.len();
    out.byte_recvs = byte_recv.len();
    out.rst_align_sends = rst_align_send.len();
    out.rst_align_recvs = rst_align_recv.len();
    out.rst_marker_sends = rst_marker_send.len();
    out.rst_marker_recvs = rst_marker_recv.len();
    token_send.sort_unstable();
    token_recv.sort_unstable();
    byte_send.sort_unstable();
    byte_recv.sort_unstable();
    rst_align_send.sort_unstable();
    rst_align_recv.sort_unstable();
    rst_marker_send.sort_unstable();
    rst_marker_recv.sort_unstable();
    out.token_multiset_equal = token_send == token_recv;
    out.byte_multiset_equal = byte_send == byte_recv;
    out.rst_align_multiset_equal = *rst_align_send == rst_align_recv;
    out.rst_marker_multiset_equal = rst_marker_send == rst_marker_recv;
}

pub fn verify_compacted(c: &CompactedCircuits, cw: &CompactedWitness) -> Outcome {
    verify_compacted_with(c, cw, None)
}

/// Evaluate [`CompactedWitness`] directly against [`CompactedCircuits`] (`McuScan` + `TokenRow` +
/// `Tail` + `Stream` + `Stuffing`), checking all constraint rows, copy chains, boundary values,
/// and all three channel multisets (`SCAN_CHANNEL`, `TOKEN_CHANNEL`, `BYTE_CHANNEL`).
pub fn verify_compacted_with(
    c: &CompactedCircuits,
    cw: &CompactedWitness,
    force: Option<Force>,
) -> Outcome {
    let mut out = Outcome::default();
    let mut scan_send: Vec<u128> = Vec::new();
    let mut scan_recv: Vec<u128> = Vec::new();
    let mut token_send: Vec<u128> = Vec::new();
    let mut token_recv: Vec<u128> = Vec::new();
    let mut byte_send: Vec<u128> = Vec::new();
    let mut byte_recv: Vec<u128> = Vec::new();
    let w = &cw.base;
    let p = &w.public;

    // ---- 1. McuScan ----
    let s_ids = &c.scan.ids;
    let mut pred_out: Vec<[u64; 3]> = Vec::with_capacity(w.mcus.len());
    for (chunk_idx, chunk) in w.mcus.chunks(LANES).enumerate() {
        let base = chunk_idx * LANES;
        let mut v = c.scan_prog.blank();
        for (lane, m) in chunk.iter().enumerate() {
            let m_idx = base + lane;
            set(&mut v, s_ids.ctl[0], lane, m_idx < p.mcu_count);
            set_uint(&mut v, &s_ids.ctl[1..1 + MCU_ORD_BITS], lane, m_idx as u64);
            let pr = cw.scan_pred[m_idx];
            for comp in 0..3 {
                let s = st_pred(comp);
                set_uint(&mut v, &s_ids.state_in[s..s + DC_BITS], lane, pr[comp] as u16 as u64);
            }
            for (bi, blk) in m.blocks.iter().enumerate() {
                let coef = s_ids.blocks[bi].coef_bits();
                for k in 0..64 {
                    let o = coef_bit(k);
                    let nm = if k == 0 { DC_MAG_BITS } else { AC_MAG_BITS };
                    set(&mut v, coef[o], lane, blk.sign[k]);
                    set_uint(&mut v, &coef[o + 1..o + 1 + nm], lane, blk.mag[k] as u64);
                }
            }
        }
        let lanes = lane_mask(chunk.len());
        let f = run_batch(&c.scan_prog, &mut v, lanes, force_in(force, Domain::McuScan, base, chunk.len()));
        for &(lane, row) in &f.first_row {
            out.row_failures
                .push(format!("mcu_scan {}: {}", base + lane, row_name(c.scan.compiled.circuit(), row)));
        }
        for lane in 0..chunk.len() {
            let preds = std::array::from_fn(|comp| {
                let s = st_pred(comp);
                get_uint(&v, &s_ids.state_out[s..s + DC_BITS], lane)
            });
            pred_out.push(preds);
            for port in &c.scan_ports {
                if let Some(tup) = eval_lin_port(&v, lane, port) {
                    scan_send.push(tup);
                }
            }
        }
    }
    let pack_pred = |pr: &[i16; 3]| -> [u64; 3] {
        std::array::from_fn(|c| pr[c] as u16 as u64 & 0xFFF)
    };
    if let Some(first) = cw.scan_pred.first()
        && pack_pred(first) != [0; 3] {
            out.boundary_failures.push("first MCU predictor state is not zero".into());
        }
    let ri = p.restart_interval as usize;
    let expected_restarts = if ri > 0 && p.mcu_count > 0 { (p.mcu_count - 1) / ri } else { 0 };
    for i in 1..cw.scan_pred.len() {
        if ri > 0 && i < p.mcu_count && i.is_multiple_of(ri) {
            if pack_pred(&cw.scan_pred[i]) != [0; 3] {
                out.boundary_failures.push(format!("McuScan predictor not reset to zero at MCU {i}"));
            }
        } else if pack_pred(&cw.scan_pred[i]) != pred_out[i - 1] {
            out.copy_failures.push(format!("McuScan predictor chain broken at {i}"));
        }
    }

    // ---- 2. TokenRow batches ----
    let use_tok_dri = expected_restarts > 0;
    let (tok_c, tok_prog, tok_send_ports, tok_recv_ports, tok_align_ports): (
        &TokenRowCircuit,
        &Program,
        &[LinearPortDesc],
        &[LinearPortDesc],
        &[LinearPortDesc],
    ) = if use_tok_dri {
        (
            &c.tok_dri,
            &c.tok_dri_prog,
            &c.tok_dri_ports.0,
            &c.tok_dri_ports.1,
            &c.tok_dri_ports.2,
        )
    } else {
        (&c.tok, &c.tok_prog, &c.tok_send_ports, &c.tok_recv_ports, &[])
    };
    let t_ids = &tok_c.ids;
    let n_pad = WIN_BITS - t_ids.min_p_free;
    let n_batches = cw.batch_state_in.len();
    assert_eq!(cw.tok_slots.len(), n_batches * TOK_BATCH);
    let mut tok_state_out: Vec<TokStateInput> = Vec::with_capacity(n_batches);
    let mut rst_align_send: Vec<u128> = Vec::new();

    for chunk_idx in 0..n_batches.div_ceil(LANES) {
        let base = chunk_idx * LANES;
        let len = (n_batches - base).min(LANES);
        let mut v = tok_prog.blank();
        for lane in 0..len {
            let b_idx = base + lane;
            let st = cw.batch_state_in[b_idx];
            set_uint(&mut v, &t_ids.state_in[TOK_ST_OFF..TOK_ST_OFF + OFF_BITS], lane, st.offset as u64);
            set_uint(&mut v, &t_ids.state_in[TOK_ST_KEY..TOK_ST_KEY + SCAN_KEY_BITS], lane, st.key_prev as u64);
            set(&mut v, t_ids.state_in[TOK_ST_INACTIVE], lane, st.prev_inactive);
            set(&mut v, t_ids.state_in[TOK_ST_HAS_PREV], lane, st.has_prev);

            let slots = &cw.tok_slots[b_idx * TOK_BATCH..(b_idx + 1) * TOK_BATCH];
            for (t, r) in slots.iter().enumerate() {
                set(&mut v, t_ids.tok_bit(t, TOK_IN_ACT), lane, r.act);
                set(&mut v, t_ids.tok_bit(t, TOK_IN_IS_DC), lane, r.is_dc);
                set(&mut v, t_ids.tok_bit(t, TOK_IN_COMP), lane, (r.comp & 1) == 1);
                set(&mut v, t_ids.tok_bit(t, TOK_IN_COMP + 1), lane, ((r.comp >> 1) & 1) == 1);
                for u in 0..8 {
                    set(&mut v, t_ids.tok_bit(t, TOK_IN_SYM + u), lane, (r.sym >> u) & 1 == 1);
                }
                for u in 0..DC_MAG_BITS {
                    set(&mut v, t_ids.tok_bit(t, TOK_IN_AMP + u), lane, (r.amp >> u) & 1 == 1);
                }
                for u in 0..SCAN_DELTA_BITS {
                    set(&mut v, t_ids.tok_bit(t, TOK_IN_DELTA + u), lane, (r.delta >> u) & 1 == 1);
                }
                for u in 0..n_pad {
                    set(&mut v, t_ids.tok_bit(t, TOK_IN_PAD + u), lane, (r.pad_in >> u) & 1 == 1);
                }
            }
        }
        let lanes = lane_mask(len);
        let f = run_batch(tok_prog, &mut v, lanes, force_in(force, Domain::Token, base, len));
        for &(lane, row) in &f.first_row {
            out.row_failures
                .push(format!("token {}: {}", base + lane, row_name(tok_c.compiled.circuit(), row)));
        }
        for lane in 0..len {
            for t in 0..TOK_BATCH {
                if let Some(rt) = eval_lin_port(&v, lane, &tok_recv_ports[t]) {
                    scan_recv.push(rt);
                }
                if let Some(st) = eval_lin_port(&v, lane, &tok_send_ports[t]) {
                    token_send.push(st);
                }
                if use_tok_dri
                    && let Some(at) = eval_lin_port(&v, lane, &tok_align_ports[t])
                {
                    rst_align_send.push(at);
                }
            }
            tok_state_out.push(TokStateInput {
                offset: get_uint(&v, &t_ids.state_out[TOK_ST_OFF..TOK_ST_OFF + OFF_BITS], lane) as u32,
                key_prev: get_uint(&v, &t_ids.state_out[TOK_ST_KEY..TOK_ST_KEY + SCAN_KEY_BITS], lane) as u32,
                prev_inactive: get(&v, t_ids.state_out[TOK_ST_INACTIVE], lane),
                has_prev: get(&v, t_ids.state_out[TOK_ST_HAS_PREV], lane),
            });
        }
    }

    if let Some(first_st) = cw.batch_state_in.first()
        && *first_st != (TokStateInput { offset: 0, key_prev: 0, prev_inactive: false, has_prev: false }) {
            out.boundary_failures.push("first TokenRow state is not zero".into());
        }
    for i in 1..n_batches {
        if cw.batch_state_in[i] != tok_state_out[i - 1] {
            out.copy_failures.push(format!("TokenRow state chain broken at batch {i}"));
        }
    }

    out.scan_sends = scan_send.len();
    out.scan_recvs = scan_recv.len();
    scan_send.sort_unstable();
    scan_recv.sort_unstable();
    out.scan_multiset_equal = scan_send == scan_recv;
    let _ = (SCAN_LOGICAL_IS_DC, SCAN_LOGICAL_COMP0, SCAN_LOGICAL_COMP1, SCAN_LOGICAL_SYM, SCAN_LOGICAL_AMP);

    verify_tail_stream_stuffing(
        &c.restart,
        &c.restart_prog,
        &c.restart_ports,
        &cw.restart_key_in,
        &c.tail,
        &c.tail_prog,
        &c.tail_dri,
        &c.tail_dri_prog,
        &c.tail_dri_rst_port,
        &c.stream,
        &c.stream_prog,
        &c.stuff,
        &c.stuff_prog,
        &c.stuff_dri,
        &c.stuff_dri_prog,
        &c.stuff_dri_ports,
        w,
        tok_state_out.last().map(|s| s.offset as u64),
        force,
        &mut out,
        &mut token_send,
        &mut token_recv,
        &mut byte_send,
        &mut byte_recv,
        &mut rst_align_send,
    );
    out
}
