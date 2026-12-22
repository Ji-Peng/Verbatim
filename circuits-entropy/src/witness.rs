//! Witness generation from a JPEG file parsed by `jpeg-ref`.
//!
//! Everything the prover supplies is kept as plain data so that tests can mutate any single
//! input (including the copy-constrained state words) and re-run the checks. Public inputs
//! (MCU count, destuffed length, region bounds) are kept apart in [`Public`]; the harness
//! derives every public circuit input from them.

use jpeg_ref::entropy::{self, encode_amplitude, TokenKind};
use jpeg_ref::parse::{self, ParsedJpeg};

use crate::tables::{ComponentTables, HuffTable, ScanTables};
use crate::token::WIN_BITS;

/// Coefficients of one block as the circuit takes them: slot 0 holds the DC *difference*.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockInput {
    pub sign: [bool; 64],
    pub mag: [u16; 64],
    /// Window of each slot (bit p = stream bit `end - 1 - p`); zero for non-emitting slots.
    pub win: [u32; 64],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McuInput {
    /// Incoming state as supplied by the prover (copy-constrained to the previous MCU).
    pub offset: u32,
    pub pred: [i16; 3],
    pub blocks: Vec<BlockInput>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamInput {
    pub cur: u128,
    /// Supplied look-behind word (copy-constrained to the previous instance's `cur`).
    pub prev: u128,
    pub start: u128,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StuffInput {
    pub bytes: [u8; 64],
    /// Supplied incoming state (copy-constrained to the previous instance's output).
    pub d: u32,
    pub y: bool,
    pub ym: bool,
    pub rst_cnt: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestartInput {
    /// Bit offset at the end of MCU `(k + 1) * Ri - 1` before 1-bit byte alignment.
    pub o_end: u32,
    /// Destuffed byte offset `d_k` where `RST(k mod 8)` appeared (`o_end + pad_k == 8 * d_k`).
    pub d: u32,
    /// 27-bit stream window ending at `8 * d_k`.
    pub win: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TailInput {
    /// Supplied final bit offset (copy-constrained to the last MCU's / token batch's state).
    pub fin_offset: u32,
    pub win: u32,
    /// Whether an optional trailing `RST(K mod 8)` marker appeared at `d == N` right before `EOI`
    /// (valid only when `restart_interval > 0` and `mcu_count % restart_interval == 0`).
    pub has_trailing_rst: bool,
}

/// Public statement data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Public {
    /// Number of real MCUs; MCU instances beyond it are inactive padding.
    pub mcu_count: usize,
    /// Destuffed length `N` in bytes.
    pub n_bytes: usize,
    /// Public restart interval `Ri` from `DRI` (`0` when restart intervals are disabled).
    pub restart_interval: u16,
    /// Component of each block of an MCU.
    pub components: Vec<usize>,
    /// Entropy-coded region `[start, end)` in file bytes.
    pub ecs_start: usize,
    pub ecs_end: usize,
    /// First 64-byte block of the file covered by the stuffing instances.
    pub stuff_first_block: usize,
}

#[derive(Clone, Debug)]
pub struct FileWitness {
    pub public: Public,
    pub tables: ScanTables,
    pub mcus: Vec<McuInput>,
    pub restarts: Vec<RestartInput>,
    pub stream: Vec<StreamInput>,
    pub stuffing: Vec<StuffInput>,
    pub tail: TailInput,
    /// Reference token count (DC, AC including EOB/ZRL) from `jpeg-ref`.
    pub ref_tokens: usize,
    /// Destuffed stream bytes (kept for tests).
    pub destuffed: Vec<u8>,
    /// Final bit offset of the coded data.
    pub o_final: usize,
}

/// One emitted token of a slot: integer value (code above amplitude) and length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotToken {
    pub value: u32,
    pub len: u8,
}

/// The slot semantics of the circuit, in plain Rust: which slot emits which token.
/// `coef[0]` is the DC difference.
pub fn encode_block(coef: &[i16; 64], tab: &ComponentTables) -> Result<[Option<SlotToken>; 64], String> {
    let mut out = [None; 64];
    let (size, amp) = encode_amplitude(coef[0]);
    let (code, cl) = tab.dc.code(size).ok_or("DC size not in table")?;
    out[0] = Some(SlotToken { value: (code as u32) << size | amp as u32, len: cl + size });
    let last = (1..64).rev().find(|&k| coef[k] != 0).unwrap_or(0);
    let mut run = 0u8;
    for k in 1..64 {
        if coef[k] != 0 {
            let (size, amp) = encode_amplitude(coef[k]);
            if size > 10 {
                return Err(format!("AC size {size} at slot {k}"));
            }
            let (code, cl) = tab.ac.code(run << 4 | size).ok_or("AC symbol not in table")?;
            out[k] = Some(SlotToken { value: (code as u32) << size | amp as u32, len: cl + size });
            run = 0;
        } else if k > last {
            if k == last + 1 {
                let (code, cl) = tab.ac.code(0x00).ok_or("EOB not in table")?;
                out[k] = Some(SlotToken { value: code as u32, len: cl });
            }
        } else if run == 15 {
            let (code, cl) = tab.ac.code(0xF0).ok_or("ZRL not in table")?;
            out[k] = Some(SlotToken { value: code as u32, len: cl });
            run = 0;
        } else {
            run += 1;
        }
    }
    Ok(out)
}

/// Stream bit `t` (most significant bit of each byte first); zero outside the stream.
pub fn stream_bit(stream: &[u8], t: isize) -> u32 {
    if t < 0 || t as usize >= 8 * stream.len() {
        return 0;
    }
    let t = t as usize;
    (stream[t / 8] >> (7 - t % 8)) as u32 & 1
}

/// The 27 stream bits ending at `e`, bit p = stream bit `e - 1 - p`.
pub fn window(stream: &[u8], e: usize) -> u32 {
    (0..WIN_BITS).fold(0, |w, p| w | stream_bit(stream, e as isize - 1 - p as isize) << p)
}

/// Stream word `i` in stream order: bit t = stream bit `128 i + t`.
pub fn stream_word(stream: &[u8], i: usize) -> u128 {
    (0..128).fold(0u128, |w, t| w | (stream_bit(stream, (128 * i + t) as isize) as u128) << t)
}

fn component_tables(parsed: &ParsedJpeg, sos_idx: usize) -> Result<ComponentTables, String> {
    let sc = &parsed.sos.components[sos_idx];
    let dc = parsed.dht_dc[sc.dc_table_id as usize].as_ref().ok_or("missing DC table")?;
    let ac = parsed.dht_ac[sc.ac_table_id as usize].as_ref().ok_or("missing AC table")?;
    Ok(ComponentTables {
        dc: HuffTable::try_from_bits_vals(&dc.bits, &dc.huffval).map_err(|e| format!("DC DHT: {e}"))?,
        ac: HuffTable::try_from_bits_vals(&ac.bits, &ac.huffval).map_err(|e| format!("AC DHT: {e}"))?,
    })
}

/// Fill every circuit input from a baseline JPEG (Annex K or custom baseline `DHT` tables, with or
/// without `DRI`).
pub fn from_jpeg(file: &[u8]) -> Result<FileWitness, String> {
    let parsed = parse::parse_jpeg(file).map_err(|e| format!("parse: {e}"))?;
    if parsed.sos.components.len() != 3 {
        return Err("expected three components".into());
    }
    for tbl in &parsed.dht_tables {
        let is_dc = tbl.class == parse::TableClass::Dc;
        crate::compact::try_validate_dht_entry(is_dc, &tbl.bits, &tbl.huffval)
            .map_err(|e| format!("DHT {:?} table {}: {e}", tbl.class, tbl.id))?;
    }
    let tables = ScanTables {
        per_component: [
            component_tables(&parsed, 0)?,
            component_tables(&parsed, 1)?,
            component_tables(&parsed, 2)?,
        ],
    };
    crate::compact::try_validate_scan_tables(&tables)?;
    let decoded = entropy::decode_ecs(file, &parsed).map_err(|e| format!("decode: {e}"))?;
    let stream = decoded.destuffed.bytes.clone();
    let n = stream.len();

    // Component of each block, in interleaving order.
    let mut components = Vec::new();
    for (sos_idx, sc) in parsed.sos.components.iter().enumerate() {
        let fc = &parsed.sof.components[sc.sof_index];
        for _ in 0..(fc.h_sampling as usize * fc.v_sampling as usize) {
            components.push(sos_idx);
        }
    }
    let bpm = components.len();
    if !(1..=crate::compact::MAX_MCU_SCAN_BLOCKS).contains(&bpm) {
        return Err(format!(
            "MCU block count {bpm} must lie in 1..={}",
            crate::compact::MAX_MCU_SCAN_BLOCKS
        ));
    }
    let mcu_count = parsed.sof.mcu_count;
    let ri = parsed.restart_interval as usize;
    let expected_restarts = if ri > 0 && mcu_count > 0 { (mcu_count - 1) / ri } else { 0 };
    let allow_trailing_rst = ri > 0 && mcu_count > 0 && mcu_count.is_multiple_of(ri);
    let rm = &decoded.destuffed.restart_markers;
    let has_trailing_rst = if ri == 0 {
        if !rm.is_empty() {
            return Err("unexpected restart marker with restart_interval = 0".into());
        }
        false
    } else {
        if rm.len() < expected_restarts || rm.len() > expected_restarts + (allow_trailing_rst as usize) {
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
                return Err(format!("restart marker {idx}: found 0xFF{marker:02X}, expected 0xFF{want:02X}"));
            }
        }
        if rm.len() == expected_restarts + 1 {
            if rm[expected_restarts].0 != n {
                return Err("trailing restart marker does not occur at the end of the destuffed stream".into());
            }
            true
        } else {
            false
        }
    };

    // Token side.
    let mut ref_ends = decoded.tokens.iter().map(|t| (t.bit_offset + t.total_bits(), t));
    let mut mcus = Vec::with_capacity(mcu_count);
    let mut restarts = Vec::with_capacity(expected_restarts);
    let mut offset = 0usize;
    let mut pred = [0i16; 3];
    let mut ends = Vec::new();
    for m in 0..mcu_count {
        if ri > 0 && m > 0 && m.is_multiple_of(ri) {
            let k = m / ri - 1;
            let d_k = rm[k].0;
            let pad_k = (8 - offset % 8) % 8;
            if offset + pad_k != 8 * d_k {
                return Err(format!(
                    "restart {k} at MCU {m}: offset {offset} + pad {pad_k} != 8 * {d_k}"
                ));
            }
            for t in offset..8 * d_k {
                if stream_bit(&stream, t as isize) != 1 {
                    return Err(format!("restart {k} padding bit at {t} is not 1"));
                }
            }
            restarts.push(RestartInput {
                o_end: offset as u32,
                d: d_k as u32,
                win: window(&stream, 8 * d_k),
            });
            if pad_k > 0 {
                ends.push(8 * d_k);
            }
            offset = 8 * d_k;
            pred = [0; 3];
        }
        let mut blocks = Vec::with_capacity(bpm);
        let state = (offset as u32, pred);
        for (b, &comp) in components.iter().enumerate() {
            let mut coef = decoded.blocks[m * bpm + b];
            let dc = coef[0];
            coef[0] = dc.wrapping_sub(pred[comp]);
            pred[comp] = dc;
            let toks = encode_block(&coef, &tables.per_component[comp])?;
            let mut input = BlockInput { sign: [false; 64], mag: [0; 64], win: [0; 64] };
            for k in 0..64 {
                input.sign[k] = coef[k] < 0;
                input.mag[k] = coef[k].unsigned_abs();
                if let Some(t) = toks[k] {
                    offset += t.len as usize;
                    // Cross-check against the reference decoder's token list.
                    let (ref_end, rt) = ref_ends.next().ok_or("more tokens than the reference")?;
                    let ref_value = (rt.code_bits as u32) << rt.amplitude_len | rt.amplitude_bits as u32;
                    let kind_ok = (k == 0) == (rt.kind == TokenKind::Dc);
                    if ref_end != offset || ref_value != t.value || !kind_ok {
                        return Err(format!("token mismatch at MCU {m} block {b} slot {k}"));
                    }
                    input.win[k] = window(&stream, offset);
                    ends.push(offset);
                }
            }
            blocks.push(input);
        }
        mcus.push(McuInput { offset: state.0, pred: state.1, blocks });
    }
    if ref_ends.next().is_some() {
        return Err("fewer tokens than the reference".into());
    }
    let o_final = offset;
    let pad = (8 - o_final % 8) % 8;
    if o_final + pad != 8 * n {
        return Err(format!("final offset {o_final} does not end in the last byte of {n}"));
    }
    for t in o_final..8 * n {
        if stream_bit(&stream, t as isize) != 1 {
            return Err("final padding bit is not 1".into());
        }
    }
    if pad > 0 {
        ends.push(8 * n);
    }

    // Stream side: instances 0..=8N/128 so that end position 8N is covered.
    let words = 8 * n / 128 + 1;
    let mut stream_in: Vec<StreamInput> = (0..words)
        .map(|i| StreamInput {
            cur: stream_word(&stream, i),
            prev: if i == 0 { 0 } else { stream_word(&stream, i - 1) },
            start: 0,
        })
        .collect();
    for &e in &ends {
        stream_in[e / 128].start |= 1u128 << (e % 128);
    }

    // Stuffing layer over the 64-byte blocks covering the region and the marker after it.
    let (s, e) = (parsed.ecs_range.start, parsed.ecs_range.end);
    if file.get(e) != Some(&0xFF) {
        return Err("region is not followed by a marker".into());
    }
    let first = s / 64;
    let last = (e + 1) / 64;
    let mut stuffing = Vec::new();
    if ri == 0 {
        let (mut d, mut y, mut ym) = (0u32, false, false);
        for j in first..=last {
            let mut bytes = [0u8; 64];
            for t in 0..64 {
                bytes[t] = file.get(64 * j + t).copied().unwrap_or(0);
            }
            stuffing.push(StuffInput { bytes, d, y, ym, rst_cnt: 0 });
            for t in 0..64 {
                let p = 64 * j + t;
                let mask = p >= s && p < e;
                let endf = p == e;
                let x = y && bytes[t] == 0;
                if ym != x {
                    return Err(format!("byte-stuffing rule violated at file byte {p}"));
                }
                if endf && bytes[t] != 0xFF {
                    return Err("region not followed by FF".into());
                }
                d += (mask ^ x) as u32;
                ym = mask && bytes[t] == 0xFF;
                y = ym ^ endf;
            }
        }
        if d as usize != n {
            return Err(format!("destuffed count {d} differs from {n}"));
        }
    } else {
        let (mut d, mut y_end, mut ym, mut rst_cnt) = (0u32, false, false, 0u32);
        for j in first..=last {
            let mut bytes = [0u8; 64];
            for t in 0..64 {
                bytes[t] = file.get(64 * j + t).copied().unwrap_or(0);
            }
            stuffing.push(StuffInput { bytes, d, y: y_end, ym, rst_cnt });
            for t in 0..64 {
                let p = 64 * j + t;
                let mask = p >= s && p < e;
                let endf = p == e;
                let stuf = ym && mask && bytes[t] == 0x00;
                let rst = ym && mask && bytes[t] == 0xD0 + ((rst_cnt % 8) as u8);
                if ym != (stuf ^ rst) {
                    return Err(format!("byte-stuffing/restart rule violated at file byte {p}"));
                }
                if endf && bytes[t] != 0xFF {
                    return Err("region not followed by FF".into());
                }
                if y_end && bytes[t] == 0x00 {
                    return Err("closing FF followed by 00".into());
                }
                let norm = mask && bytes[t] != 0xFF && !ym;
                let keep = norm ^ stuf;
                d += keep as u32;
                rst_cnt += rst as u32;
                y_end = endf;
                ym = mask && bytes[t] == 0xFF;
            }
        }
        if y_end || ym {
            return Err("dangling FF at end of ECS".into());
        }
        if d as usize != n {
            return Err(format!("destuffed count {d} differs from {n}"));
        }
        if rst_cnt as usize != expected_restarts + (has_trailing_rst as usize) {
            return Err(format!("restart marker count {rst_cnt} mismatch"));
        }
    }

    let tail = TailInput {
        fin_offset: o_final as u32,
        win: window(&stream, 8 * n),
        has_trailing_rst,
    };
    Ok(FileWitness {
        public: Public {
            mcu_count,
            n_bytes: n,
            restart_interval: parsed.restart_interval,
            components,
            ecs_start: s,
            ecs_end: e,
            stuff_first_block: first,
        },
        tables,
        mcus,
        restarts,
        stream: stream_in,
        stuffing,
        tail,
        ref_tokens: decoded.tokens.len(),
        destuffed: stream,
        o_final,
    })
}

impl FileWitness {
    /// Append inactive MCU instances, as the batch padding of the backend would.
    pub fn pad_mcus(&mut self, extra: usize) {
        let mut pred = [0i16; 3];
        // Final predictors: last DC of each component in the final restart interval.
        let mut acc = [0i16; 3];
        let ri = self.public.restart_interval as usize;
        for (m_idx, m) in self.mcus[..self.public.mcu_count].iter().enumerate() {
            if ri > 0 && m_idx > 0 && m_idx.is_multiple_of(ri) {
                acc = [0i16; 3];
            }
            for (b, &c) in self.public.components.iter().enumerate() {
                let blk = &m.blocks[b];
                let d = if blk.sign[0] { -(blk.mag[0] as i16) } else { blk.mag[0] as i16 };
                acc[c] = acc[c].wrapping_add(d);
            }
        }
        pred.copy_from_slice(&acc);
        let zero = BlockInput { sign: [false; 64], mag: [0; 64], win: [0; 64] };
        for _ in 0..extra {
            self.mcus.push(McuInput {
                offset: self.o_final as u32,
                pred,
                blocks: vec![zero.clone(); self.public.components.len()],
            });
        }
    }
}
