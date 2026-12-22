//! JPEG parsing, covered-byte layout, public header pinning, and entropy witness extraction.

use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use jpeg_ref::{
    entropy::{HuffmanEncoder, Token, TokenKind, decode_ecs},
    parse::{DhtTable, ParsedJpeg, parse_jpeg},
};
use sha2::{Digest, Sha256};

/// Metadata for a single 8x8 block slot within an MCU in scan order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McuBlockInfo {
    /// Component index in `0..num_comps` (scan order).
    pub comp_idx: usize,
    /// Compact DC table index in `0..dc_tables.len()`.
    pub dc_table_slot: usize,
    /// Compact AC table index in `0..ac_tables.len()`.
    pub ac_table_slot: usize,
}

/// Precomputed canonical Huffman encoding table for a single DHT class/id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalTable {
    /// For each symbol byte `0..=255`: `Some((code_bits, code_len))` if defined.
    pub codes: [Option<(u16, u8)>; 256],
}

impl CanonicalTable {
    pub fn from_dht(dht: &DhtTable) -> Result<Self> {
        let enc =
            HuffmanEncoder::from_dht(dht).map_err(|e| anyhow::anyhow!("invalid DHT table: {e}"))?;
        let mut codes = [None; 256];
        for sym in 0..=255u8 {
            if let Ok(pair) = enc.encode(sym) {
                codes[sym as usize] = Some(pair);
            }
        }
        Ok(Self { codes })
    }
}

/// Public statement parameters that fully determine the Binius64 circuit structure.
#[derive(Debug, Clone)]
pub struct JpegStatement {
    /// Total length in bytes of the concatenated covered ranges (input to SHA-256).
    pub hashed_bytes: usize,
    /// Per-byte public header pinning over `0..hashed_bytes`: `Some(b)` if byte `i` is a
    /// pinned JPEG decoding-header byte (`SOI`, `SOF0`, `DQT`, `DHT`, `DRI`, `SOS`, `EOI`),
    /// `None` if private (metadata or ECS).
    pub pinned_bytes: Vec<Option<u8>>,
    /// Contiguous range `[start..end)` within the concatenated covered bytes holding the raw ECS.
    pub ecs_covered_range: Range<usize>,
    /// Number of MCUs in the scan.
    pub n_mcus: usize,
    /// Number of components (`1` for grayscale, `3` for YCbCr).
    pub num_comps: usize,
    /// Block layout within one MCU (length 1, 3, 4, or 6).
    pub mcu_blocks: Vec<McuBlockInfo>,
    /// Restart interval `R_i` (`0` if disabled).
    pub restart_interval: usize,
    /// Whether an optional trailing `RST` marker at end of ECS is allowed (`R_i > 0 && R_i | n_mcus`).
    pub allow_trailing_rst: bool,
    /// Distinct DC Huffman tables referenced by `SOS`.
    pub dc_tables: Vec<CanonicalTable>,
    /// Distinct AC Huffman tables referenced by `SOS`.
    pub ac_tables: Vec<CanonicalTable>,
    /// Number of token slots allocated in the circuit (multiple of 64, `>= emitted_tokens`).
    pub n_token_slots: usize,
    /// Exact number of emitted tokens in the decoded JPEG (for reporting).
    pub emitted_tokens: usize,
}

/// Private witness plus public digest for one concrete JPEG instance.
#[derive(Debug, Clone)]
pub struct JpegWitness {
    /// Concatenated covered bytes of length `stmt.hashed_bytes`.
    pub covered_bytes: Vec<u8>,
    /// SHA-256 digest of `covered_bytes` as 8 big-endian 32-bit words.
    pub digest_u32: [u32; 8],
    /// Decoded token stream `(symbol, amplitude_bits)` in scan order.
    pub tokens: Vec<TokenWitness>,
}

/// Minimal per-token witness values fed into the circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenWitness {
    pub symbol: u8,
    pub amplitude_bits: u16,
}

/// Parse `--covered start:len,...` into ascending, disjoint byte ranges within `0..file_len`.
pub fn parse_covered_ranges(spec: Option<&str>, file_len: usize) -> Result<Vec<Range<usize>>> {
    let Some(spec) = spec else {
        return Ok(std::iter::once(0..file_len).collect());
    };
    let trimmed = spec.trim();
    ensure!(
        !trimmed.is_empty(),
        "--covered specification must not be empty"
    );

    let mut ranges = Vec::new();
    let mut prev_end = 0usize;
    for part in trimmed.split(',') {
        let part = part.trim();
        let (s_str, l_str) = part
            .split_once(':')
            .with_context(|| format!("invalid covered range '{part}': expected start:len"))?;
        let start: usize = s_str
            .trim()
            .parse()
            .with_context(|| format!("invalid range start '{s_str}'"))?;
        let len: usize = l_str
            .trim()
            .parse()
            .with_context(|| format!("invalid range length '{l_str}'"))?;
        ensure!(len > 0, "covered range '{part}' must have positive length");
        let end = start
            .checked_add(len)
            .with_context(|| format!("covered range '{part}' overflows usize"))?;
        ensure!(
            end <= file_len,
            "covered range {start}:{len} exceeds file length {file_len}"
        );
        ensure!(
            start >= prev_end,
            "covered ranges must be strictly ascending and disjoint (got {start} after {prev_end})"
        );
        ranges.push(start..end);
        prev_end = end;
    }
    ensure!(!ranges.is_empty(), "at least one covered range is required");
    Ok(ranges)
}

/// Map a file byte range `[f_start..f_end)` to a contiguous covered-byte range if and only if
/// it is completely contained inside one covered segment.
fn map_contiguous_to_covered(
    covered: &[Range<usize>],
    file_range: Range<usize>,
) -> Option<Range<usize>> {
    let mut cov_off = 0usize;
    for r in covered {
        if file_range.start >= r.start && file_range.end <= r.end {
            let s = cov_off + (file_range.start - r.start);
            let e = cov_off + (file_range.end - r.start);
            return Some(s..e);
        }
        cov_off += r.len();
    }
    None
}

/// Map a single file byte offset to its offset in concatenated covered bytes, if covered.
fn map_offset_to_covered(covered: &[Range<usize>], file_off: usize) -> Option<usize> {
    let mut cov_off = 0usize;
    for r in covered {
        if file_off >= r.start && file_off < r.end {
            return Some(cov_off + (file_off - r.start));
        }
        cov_off += r.len();
    }
    None
}

/// Parse a baseline JPEG and build the public statement and honest witness.
pub fn prepare_jpeg(
    file_bytes: &[u8],
    covered_ranges: &[Range<usize>],
) -> Result<(JpegStatement, JpegWitness, ParsedJpeg)> {
    ensure!(
        !covered_ranges.is_empty(),
        "covered ranges must not be empty"
    );
    let parsed = parse_jpeg(file_bytes).map_err(|e| anyhow::anyhow!("JPEG parse failed: {e}"))?;
    let decoded =
        decode_ecs(file_bytes, &parsed).map_err(|e| anyhow::anyhow!("JPEG decode failed: {e}"))?;

    // Check canonical baseline rules matching Verbatim: no ZRL immediately before EOB, and all
    // byte-alignment padding bits are 1-bits.
    validate_canonical_tokens(&decoded.tokens)?;
    validate_one_bit_padding(
        &decoded.destuffed.bytes,
        &decoded.tokens,
        &parsed,
        &decoded.destuffed.restart_markers,
    )?;

    // Concatenate covered bytes.
    let hashed_bytes: usize = covered_ranges.iter().map(|r| r.len()).sum();
    let mut covered_bytes = Vec::with_capacity(hashed_bytes);
    for r in covered_ranges {
        covered_bytes.extend_from_slice(&file_bytes[r.clone()]);
    }

    // Verify ECS lies contiguously in covered bytes.
    let ecs_covered_range = map_contiguous_to_covered(covered_ranges, parsed.ecs_range.clone())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "ECS range {:?} is not contiguously covered by {:?}",
                parsed.ecs_range,
                covered_ranges
            )
        })?;

    // Pin decoding-critical header bytes (SOI, SOF0, DQT, DHT, DRI, SOS, EOI) as public constants
    // in the SHA-256 input words so the circuit's public DHT/SOF0/SOS parameters are bound to the
    // hashed bytes.
    let mut pinned_bytes = vec![None; hashed_bytes];
    for seg in &parsed.segments {
        let is_decoding_seg = matches!(seg.marker, 0xD8 | 0xC0 | 0xDB | 0xC4 | 0xDD | 0xDA | 0xD9);
        if !is_decoding_seg {
            continue;
        }
        let seg_end = if seg.length == 0 {
            seg.offset + 2
        } else {
            seg.offset + 2 + seg.length
        };
        for f_off in seg.offset..seg_end {
            let cov_off = map_offset_to_covered(covered_ranges, f_off).ok_or_else(|| {
                anyhow::anyhow!(
                    "decoding header segment 0xFF{:02X} byte at offset {f_off} is not covered",
                    seg.marker
                )
            })?;
            pinned_bytes[cov_off] = Some(file_bytes[f_off]);
        }
    }

    // Collect distinct referenced DC and AC DHT tables in compact order.
    let mut dc_id_to_slot = [None; 4];
    let mut ac_id_to_slot = [None; 4];
    let mut dc_tables = Vec::new();
    let mut ac_tables = Vec::new();

    for sc in &parsed.sos.components {
        let dc_id = sc.dc_table_id as usize;
        if dc_id_to_slot[dc_id].is_none() {
            let dht = parsed.dht_dc[dc_id]
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing DC DHT table {dc_id}"))?;
            dc_id_to_slot[dc_id] = Some(dc_tables.len());
            dc_tables.push(CanonicalTable::from_dht(dht)?);
        }
        let ac_id = sc.ac_table_id as usize;
        if ac_id_to_slot[ac_id].is_none() {
            let dht = parsed.dht_ac[ac_id]
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing AC DHT table {ac_id}"))?;
            ac_id_to_slot[ac_id] = Some(ac_tables.len());
            ac_tables.push(CanonicalTable::from_dht(dht)?);
        }
    }

    let mut mcu_blocks = Vec::with_capacity(parsed.sof.blocks_per_mcu);
    for (sos_idx, sc) in parsed.sos.components.iter().enumerate() {
        let fc = &parsed.sof.components[sc.sof_index];
        let count = (fc.h_sampling as usize) * (fc.v_sampling as usize);
        let dc_table_slot = dc_id_to_slot[sc.dc_table_id as usize].unwrap();
        let ac_table_slot = ac_id_to_slot[sc.ac_table_id as usize].unwrap();
        for _ in 0..count {
            mcu_blocks.push(McuBlockInfo {
                comp_idx: sos_idx,
                dc_table_slot,
                ac_table_slot,
            });
        }
    }
    ensure!(
        !mcu_blocks.is_empty() && mcu_blocks.len() <= 6,
        "unsupported blocks_per_mcu: {}",
        mcu_blocks.len()
    );
    ensure!(
        parsed.sos.components.len() <= 3,
        "unsupported component count: {}",
        parsed.sos.components.len()
    );

    let digest_bytes = Sha256::digest(&covered_bytes);
    let mut digest_u32 = [0u32; 8];
    for i in 0..8 {
        digest_u32[i] = u32::from_be_bytes(digest_bytes[4 * i..4 * i + 4].try_into().unwrap());
    }

    let tokens: Vec<TokenWitness> = decoded
        .tokens
        .iter()
        .map(|t| TokenWitness {
            symbol: t.symbol,
            amplitude_bits: t.amplitude_bits,
        })
        .collect();

    let emitted_tokens = tokens.len();
    let n_token_slots = emitted_tokens.div_ceil(64).max(1) * 64;
    let restart_interval = parsed.restart_interval as usize;
    let allow_trailing_rst = restart_interval > 0 && parsed.sof.mcu_count % restart_interval == 0;

    let stmt = JpegStatement {
        hashed_bytes,
        pinned_bytes,
        ecs_covered_range,
        n_mcus: parsed.sof.mcu_count,
        num_comps: parsed.sos.components.len(),
        mcu_blocks,
        restart_interval,
        allow_trailing_rst,
        dc_tables,
        ac_tables,
        n_token_slots,
        emitted_tokens,
    };

    let witness = JpegWitness {
        covered_bytes,
        digest_u32,
        tokens,
    };

    Ok((stmt, witness, parsed))
}

/// Verify no ZRL (`0xF0`) immediately precedes EOB (`0x00`) within any block.
fn validate_canonical_tokens(tokens: &[Token]) -> Result<()> {
    let mut prev_was_zrl = false;
    for tok in tokens {
        match tok.kind {
            TokenKind::Dc => {
                prev_was_zrl = false;
            }
            TokenKind::Ac => {
                if tok.symbol == 0x00 && prev_was_zrl {
                    bail!(
                        "non-canonical JPEG: ZRL immediately before EOB at mcu {} block {}",
                        tok.mcu_index,
                        tok.block_index
                    );
                }
                prev_was_zrl = tok.symbol == 0xF0;
            }
        }
    }
    Ok(())
}

/// Verify every byte-alignment pad slice (at each restart interval end and scan end) consists
/// strictly of `1`-bits and no unused trailing bytes exist.
fn validate_one_bit_padding(
    destuffed: &[u8],
    tokens: &[Token],
    parsed: &ParsedJpeg,
    restart_markers: &[(usize, u8)],
) -> Result<()> {
    let ri = parsed.restart_interval as usize;
    let check_pad = |end_bit: usize, boundary_byte: usize| -> Result<()> {
        let boundary_bit = boundary_byte * 8;
        ensure!(
            end_bit <= boundary_bit && boundary_bit - end_bit < 8,
            "bit offset {end_bit} does not align to byte boundary {boundary_byte}"
        );
        for bit_pos in end_bit..boundary_bit {
            let b = destuffed[bit_pos / 8];
            let bit = (b >> (7 - (bit_pos % 8))) & 1;
            ensure!(
                bit == 1,
                "non-canonical 0-bit padding at destuffed bit {bit_pos}"
            );
        }
        Ok(())
    };

    if ri > 0 {
        let expected_restarts = if parsed.sof.mcu_count > ri {
            (parsed.sof.mcu_count - 1) / ri
        } else {
            0
        };
        // Check end of each interior restart interval.
        let mut r_idx = 0usize;
        for w in tokens.windows(2) {
            if w[0].mcu_index != w[1].mcu_index && (w[0].mcu_index + 1) % ri == 0 {
                let end_bit = w[0].bit_offset + w[0].total_bits();
                let boundary_byte = restart_markers[r_idx].0;
                check_pad(end_bit, boundary_byte)?;
                r_idx += 1;
            }
        }
        ensure!(
            r_idx == expected_restarts,
            "restart count mismatch: saw {r_idx}, expected {expected_restarts}"
        );
    }

    if let Some(last) = tokens.last() {
        let end_bit = last.bit_offset + last.total_bits();
        check_pad(end_bit, destuffed.len())?;
    }
    Ok(())
}
