use crate::error::JpegError;
use crate::parse::{DhtTable, ParsedJpeg, SofParams, SosParams};

/// Whether an entropy-coded token belongs to the DC or AC part of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Dc,
    Ac,
}

/// Complete record of one Huffman-coded symbol and its optional amplitude bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token {
    /// 0-based MCU index in raster scan order.
    pub mcu_index: usize,
    /// 0-based block index within the MCU (`0..blocks_per_mcu`).
    pub block_index: usize,
    /// DC or AC symbol.
    pub kind: TokenKind,
    /// Right-aligned Huffman prefix code bits (lowest `code_len` bits are valid).
    pub code_bits: u16,
    /// Huffman prefix code length in bits (`1..=16`).
    pub code_len: u8,
    /// Decoded symbol byte: DC category `ssss` or AC `(run << 4) | size`.
    pub symbol: u8,
    /// Right-aligned raw amplitude bits read after the Huffman code.
    pub amplitude_bits: u16,
    /// Number of amplitude bits (`0..=11` for DC, `0..=10` for AC).
    pub amplitude_len: u8,
    /// 0-based absolute bit offset of the first bit of this token in the destuffed bitstream.
    pub bit_offset: usize,
}

impl Token {
    /// Total bit length of this token (`code_len + amplitude_len`).
    #[inline]
    pub fn total_bits(&self) -> usize {
        self.code_len as usize + self.amplitude_len as usize
    }
}

/// Output of ECS destuffing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DestuffedEcs {
    /// Destuffed entropy payload bytes (all restart intervals concatenated; each interval
    /// ends on a byte boundary).
    pub bytes: Vec<u8>,
    /// Number of `0xFF 0x00` stuffed zero bytes removed.
    pub stuffed_bytes: usize,
    /// Byte offsets in `bytes` where a restart marker (`RST0..RST7`) occurred, along with
    /// the marker code byte (`0xD0..=0xD7`).
    pub restart_markers: Vec<(usize, u8)>,
}

/// Decoded entropy-coded scan: destuffed stream metadata, quantized blocks, and tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedEntropy {
    pub destuffed: DestuffedEcs,
    /// Quantized coefficients in zig-zag order with DC prediction resolved,
    /// ordered sequentially by MCU then by block within each MCU.
    pub blocks: Vec<[i16; 64]>,
    /// Every coded DC and AC symbol in decode order.
    pub tokens: Vec<Token>,
}

/// Encoded destuffed bitstream produced by [`encode_tokens`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedBitstream {
    /// Destuffed bytes (with 1-bit padding at each restart boundary and at end of scan).
    pub bytes: Vec<u8>,
    /// Number of active coded bits (excluding byte-alignment padding bits).
    pub active_bits: usize,
    /// Byte offsets in `bytes` where restart markers should be inserted when restuffing.
    pub restart_byte_offsets: Vec<usize>,
}

/// Tables and scan layout needed to encode quantized blocks back into a destuffed bitstream.
#[derive(Debug, Clone)]
pub struct EncodeTables<'a> {
    pub sof: &'a SofParams,
    pub sos: &'a SosParams,
    pub dht_dc: &'a [Option<DhtTable>; 4],
    pub dht_ac: &'a [Option<DhtTable>; 4],
    pub restart_interval: u16,
}

impl<'a> EncodeTables<'a> {
    pub fn from_parsed(parsed: &'a ParsedJpeg) -> Self {
        Self {
            sof: &parsed.sof,
            sos: &parsed.sos,
            dht_dc: &parsed.dht_dc,
            dht_ac: &parsed.dht_ac,
            restart_interval: parsed.restart_interval,
        }
    }
}

/// Canonical Huffman decoding tables following ITU-T T.81 Annex C and Figure F.16.
#[derive(Debug, Clone)]
pub struct HuffmanDecoder {
    /// For each bit length `l` in `1..=16`, minimum code value (stored at index `l`).
    mincode: [i32; 17],
    /// For each bit length `l` in `1..=16`, maximum code value, or `-1` if no codes of length `l`.
    maxcode: [i32; 17],
    /// Starting index into `huffval` for codes of length `l`.
    valptr: [usize; 17],
    huffval: Vec<u8>,
}

impl HuffmanDecoder {
    pub fn from_dht(table: &DhtTable) -> Result<Self, JpegError> {
        let mut mincode = [0i32; 17];
        let mut maxcode = [-1i32; 17];
        let mut valptr = [0usize; 17];

        let mut code: u32 = 0;
        let mut idx: usize = 0;
        for len in 1..=16usize {
            let count = table.bits[len - 1] as usize;
            if count > 0 {
                valptr[len] = idx;
                mincode[len] = code as i32;
                code += count as u32;
                if code >= (1u32 << len) {
                    return Err(JpegError::InvalidDht(format!(
                        "oversubscribed or all-ones Huffman tree at length {len}"
                    )));
                }
                maxcode[len] = (code - 1) as i32;
                idx += count;
            } else {
                maxcode[len] = -1;
            }
            code <<= 1;
        }

        if idx != table.huffval.len() {
            return Err(JpegError::InvalidDht(format!(
                "BITS sum {idx} does not match HUFFVAL length {}",
                table.huffval.len()
            )));
        }

        Ok(Self {
            mincode,
            maxcode,
            valptr,
            huffval: table.huffval.clone(),
        })
    }

    /// Decode one symbol from `reader`, returning `(symbol, code_bits, code_len)`.
    #[inline]
    fn decode(&self, reader: &mut BitReader<'_>) -> Result<(u8, u16, u8), JpegError> {
        let start_bit = reader.bit_offset();
        let mut code: i32 = 0;
        for len in 1..=16usize {
            let bit = reader.read_bit()?;
            code = (code << 1) | (bit as i32);
            if code <= self.maxcode[len] {
                let offset = (code - self.mincode[len]) as usize;
                let sym = self.huffval[self.valptr[len] + offset];
                return Ok((sym, code as u16, len as u8));
            }
        }
        Err(JpegError::HuffmanDecode {
            bit_offset: start_bit,
            detail: "no valid Huffman code matched within 16 bits".into(),
        })
    }
}

/// Canonical Huffman encoding lookup table: `symbol -> Some((code_bits, code_len))`.
#[derive(Debug, Clone)]
pub struct HuffmanEncoder {
    codes: [Option<(u16, u8)>; 256],
}

impl HuffmanEncoder {
    pub fn from_dht(table: &DhtTable) -> Result<Self, JpegError> {
        let mut codes = [None; 256];
        let mut code: u32 = 0;
        let mut idx: usize = 0;
        for len in 1..=16usize {
            let count = table.bits[len - 1] as usize;
            for _ in 0..count {
                if idx >= table.huffval.len() {
                    return Err(JpegError::InvalidDht("HUFFVAL shorter than BITS sum".into()));
                }
                if code >= (1u32 << len) - 1 {
                    return Err(JpegError::InvalidDht(format!(
                        "oversubscribed or all-ones Huffman tree at length {len}"
                    )));
                }
                let sym = table.huffval[idx];
                codes[sym as usize] = Some((code as u16, len as u8));
                code += 1;
                idx += 1;
            }
            code <<= 1;
        }
        if idx != table.huffval.len() {
            return Err(JpegError::InvalidDht(format!(
                "BITS sum {idx} does not match HUFFVAL length {}",
                table.huffval.len()
            )));
        }
        Ok(Self { codes })
    }

    #[inline]
    pub fn encode(&self, symbol: u8) -> Result<(u16, u8), JpegError> {
        self.codes[symbol as usize].ok_or_else(|| {
            JpegError::EncodeError(format!(
                "symbol 0x{symbol:02X} is not present in Huffman table"
            ))
        })
    }
}

/// Remove `0xFF 0x00` byte stuffing and record any embedded `RST0..RST7` markers from an ECS slice.
pub fn destuff_ecs(ecs: &[u8]) -> Result<DestuffedEcs, JpegError> {
    let mut bytes = Vec::with_capacity(ecs.len());
    let mut stuffed_bytes = 0usize;
    let mut restart_markers = Vec::new();
    let mut i = 0usize;

    while i < ecs.len() {
        let b = ecs[i];
        if b != 0xFF {
            bytes.push(b);
            i += 1;
            continue;
        }

        // Handle 0xFF: either 0xFF 0x00 (stuffed literal 0xFF) or [0xFF]+ 0xD0..0xD7 (RSTn).
        let ff_start = i;
        let mut j = i + 1;
        while j < ecs.len() && ecs[j] == 0xFF {
            j += 1;
        }
        if j >= ecs.len() {
            return Err(JpegError::UnexpectedEof("ECS marker escape"));
        }
        let next = ecs[j];
        if next == 0x00 {
            if j != ff_start + 1 {
                return Err(JpegError::InvalidMarker {
                    offset: ff_start,
                    detail: "multiple 0xFF fill bytes before 0x00 in ECS".into(),
                });
            }
            bytes.push(0xFF);
            stuffed_bytes += 1;
            i = j + 1;
        } else if (0xD0..=0xD7).contains(&next) {
            restart_markers.push((bytes.len(), next));
            i = j + 1;
        } else {
            return Err(JpegError::InvalidMarker {
                offset: ff_start,
                detail: format!("unexpected marker 0xFF{next:02X} inside ECS"),
            });
        }
    }

    Ok(DestuffedEcs {
        bytes,
        stuffed_bytes,
        restart_markers,
    })
}

/// Restuff a destuffed bitstream back into raw ECS bytes, inserting `0x00` after every `0xFF`
/// and inserting `0xFF 0xD0..0xD7` at each byte offset listed in `restart_byte_offsets`.
pub fn restuff_ecs(destuffed: &[u8], restart_byte_offsets: &[usize]) -> Vec<u8> {
    let mut out = Vec::with_capacity(destuffed.len() + destuffed.len() / 64 + restart_byte_offsets.len() * 2);
    let mut rst_idx = 0usize;

    for (pos, &b) in destuffed.iter().enumerate() {
        while rst_idx < restart_byte_offsets.len() && restart_byte_offsets[rst_idx] == pos {
            out.push(0xFF);
            out.push(0xD0 + ((rst_idx % 8) as u8));
            rst_idx += 1;
        }
        out.push(b);
        if b == 0xFF {
            out.push(0x00);
        }
    }

    while rst_idx < restart_byte_offsets.len() && restart_byte_offsets[rst_idx] == destuffed.len() {
        out.push(0xFF);
        out.push(0xD0 + ((rst_idx % 8) as u8));
        rst_idx += 1;
    }

    out
}

/// MSB-first bit reader over a destuffed byte slice with bounded interval end.
struct BitReader<'a> {
    data: &'a [u8],
    /// Current byte index into `data`.
    byte_pos: usize,
    /// Exclusive end byte index for the current restart interval.
    byte_end: usize,
    /// Number of valid bits currently held in the top bits of `buf` (or right-aligned).
    /// We keep `bit_in_byte` in `0..8` for absolute clarity and exact bit offsets.
    bit_in_byte: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], byte_end: usize) -> Self {
        Self {
            data,
            byte_pos: 0,
            byte_end,
            bit_in_byte: 0,
        }
    }

    #[inline]
    fn bit_offset(&self) -> usize {
        self.byte_pos * 8 + self.bit_in_byte as usize
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u8, JpegError> {
        if self.byte_pos >= self.byte_end {
            return Err(JpegError::HuffmanDecode {
                bit_offset: self.bit_offset(),
                detail: "unexpected end of entropy-coded bitstream".into(),
            });
        }
        let b = self.data[self.byte_pos];
        let shift = 7 - self.bit_in_byte;
        let bit = (b >> shift) & 1;
        self.bit_in_byte += 1;
        if self.bit_in_byte == 8 {
            self.bit_in_byte = 0;
            self.byte_pos += 1;
        }
        Ok(bit)
    }

    #[inline]
    fn read_bits(&mut self, count: u8) -> Result<u16, JpegError> {
        if count == 0 {
            return Ok(0);
        }
        let mut val: u16 = 0;
        let mut remaining = count;
        while remaining > 0 {
            if self.byte_pos >= self.byte_end {
                return Err(JpegError::HuffmanDecode {
                    bit_offset: self.bit_offset(),
                    detail: "unexpected end of bitstream while reading amplitude bits".into(),
                });
            }
            let avail = 8 - self.bit_in_byte;
            let take = remaining.min(avail);
            let byte = self.data[self.byte_pos];
            let shift = avail - take;
            let mask = ((1u16 << take) - 1) as u8;
            let chunk = (byte >> shift) & mask;
            val = (val << take) | (chunk as u16);
            self.bit_in_byte += take;
            if self.bit_in_byte == 8 {
                self.bit_in_byte = 0;
                self.byte_pos += 1;
            }
            remaining -= take;
        }
        Ok(val)
    }

    /// Advance past any remaining padding bits in the current partial byte to reach the
    /// start of the next restart interval.
    fn align_to_interval_end(&mut self, next_byte_end: usize) {
        if self.bit_in_byte != 0 {
            self.bit_in_byte = 0;
            self.byte_pos += 1;
        }
        self.byte_pos = self.byte_end;
        self.byte_end = next_byte_end;
    }
}

/// MSB-first bit writer producing a destuffed byte vector with 1-bit byte-boundary padding.
struct BitWriter {
    bytes: Vec<u8>,
    cur_byte: u8,
    bits_in_cur: u8,
    active_bits: usize,
}

impl BitWriter {
    fn with_capacity(cap_bytes: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap_bytes),
            cur_byte: 0,
            bits_in_cur: 0,
            active_bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, value: u16, count: u8) {
        if count == 0 {
            return;
        }
        self.active_bits += count as usize;
        let mut remaining = count;
        while remaining > 0 {
            let space = 8 - self.bits_in_cur;
            let take = remaining.min(space);
            let shift = remaining - take;
            let mask = ((1u32 << take) - 1) as u16;
            let chunk = ((value >> shift) & mask) as u8;
            self.cur_byte = if take == 8 {
                chunk
            } else {
                (self.cur_byte << take) | chunk
            };
            self.bits_in_cur += take;
            if self.bits_in_cur == 8 {
                self.bytes.push(self.cur_byte);
                self.cur_byte = 0;
                self.bits_in_cur = 0;
            }
            remaining -= take;
        }
    }

    /// Pad any incomplete trailing byte with `1`-bits per ITU-T T.81 Section F.1.2.3.
    fn pad_ones_to_byte(&mut self) {
        if self.bits_in_cur > 0 {
            let pad = 8 - self.bits_in_cur;
            let ones = ((1u16 << pad) - 1) as u8;
            self.cur_byte = (self.cur_byte << pad) | ones;
            self.bytes.push(self.cur_byte);
            self.cur_byte = 0;
            self.bits_in_cur = 0;
        }
    }
}

/// ITU-T T.81 Figure F.12 `EXTEND`: convert `(amplitude_bits, nbits)` to signed coefficient/diff.
///
/// Exact integer semantics:
/// - `nbits == 0` -> `0`
/// - `bits < 2^(nbits - 1)` -> `bits - (2^nbits - 1)` (negative)
/// - `bits >= 2^(nbits - 1)` -> `bits` (positive)
#[inline]
pub fn extend_amplitude(bits: u16, nbits: u8) -> i16 {
    if nbits == 0 {
        return 0;
    }
    let threshold = 1u16 << (nbits - 1);
    if bits < threshold {
        let offset = (1i32 << nbits) - 1;
        (bits as i32 - offset) as i16
    } else {
        bits as i16
    }
}

/// Inverse of [`extend_amplitude`]: returns `(nbits, amplitude_bits)`.
#[inline]
pub fn encode_amplitude(value: i16) -> (u8, u16) {
    if value == 0 {
        return (0, 0);
    }
    let abs_val = value.unsigned_abs();
    let nbits = (16 - abs_val.leading_zeros()) as u8;
    let bits = if value > 0 {
        value as u16
    } else {
        let offset = (1i32 << nbits) - 1;
        (value as i32 + offset) as u16
    };
    (nbits, bits)
}

/// Destuff and Huffman-decode the entropy-coded segment of `parsed` from the raw JPEG bytes.
pub fn decode_ecs(file_bytes: &[u8], parsed: &ParsedJpeg) -> Result<DecodedEntropy, JpegError> {
    let ecs = &file_bytes[parsed.ecs_range.clone()];
    let destuffed = destuff_ecs(ecs)?;

    // Build canonical decoders for all referenced DC/AC Huffman tables.
    let mut dc_decoders: [Option<HuffmanDecoder>; 4] = [None, None, None, None];
    let mut ac_decoders: [Option<HuffmanDecoder>; 4] = [None, None, None, None];
    for i in 0..4 {
        if let Some(ref t) = parsed.dht_dc[i] {
            dc_decoders[i] = Some(HuffmanDecoder::from_dht(t)?);
        }
        if let Some(ref t) = parsed.dht_ac[i] {
            ac_decoders[i] = Some(HuffmanDecoder::from_dht(t)?);
        }
    }

    let sof = &parsed.sof;
    let sos = &parsed.sos;
    let ri = parsed.restart_interval as usize;

    // Validate expected restart marker count and sequence.
    let expected_restarts = if ri > 0 && sof.mcu_count > ri {
        (sof.mcu_count - 1) / ri
    } else {
        0
    };
    if ri > 0 && destuffed.restart_markers.len() < expected_restarts {
        let idx = destuffed.restart_markers.len();
        return Err(JpegError::RestartMarkerMismatch {
            expected: 0xD0 + ((idx % 8) as u8),
            found: None,
            byte_offset: destuffed.bytes.len(),
        });
    }
    for (idx, &(byte_off, marker)) in destuffed.restart_markers.iter().enumerate() {
        let expected = 0xD0 + ((idx % 8) as u8);
        if marker != expected {
            return Err(JpegError::RestartMarkerMismatch {
                expected,
                found: Some(marker),
                byte_offset: byte_off,
            });
        }
    }

    // Precompute per-block component metadata within one MCU.
    struct McuBlockPlan {
        sos_comp_idx: usize,
        dc_table_id: usize,
        ac_table_id: usize,
    }
    let mut mcu_plan = Vec::with_capacity(sof.blocks_per_mcu);
    for (sos_idx, sc) in sos.components.iter().enumerate() {
        let fc = &sof.components[sc.sof_index];
        let count = (fc.h_sampling as usize) * (fc.v_sampling as usize);
        for _ in 0..count {
            mcu_plan.push(McuBlockPlan {
                sos_comp_idx: sos_idx,
                dc_table_id: sc.dc_table_id as usize,
                ac_table_id: sc.ac_table_id as usize,
            });
        }
    }

    let total_blocks = sof
        .mcu_count
        .checked_mul(sof.blocks_per_mcu)
        .ok_or_else(|| JpegError::UnsupportedScan("block count overflow".into()))?;
    // Every baseline block requires at least 2 bits (DC code + AC EOB), so a valid stream
    // holds at most 4 blocks per destuffed byte; cap upfront capacity accordingly.
    let cap_blocks = total_blocks.min(destuffed.bytes.len().saturating_mul(4));
    let mut blocks = Vec::with_capacity(cap_blocks);
    // Rough heuristic: ~10 tokens per block on average, capped by stream bit count.
    let mut tokens = Vec::with_capacity(
        cap_blocks
            .saturating_mul(10)
            .min(destuffed.bytes.len().saturating_mul(8)),
    );

    let first_end = if expected_restarts > 0 {
        destuffed.restart_markers[0].0
    } else {
        destuffed.bytes.len()
    };
    let mut reader = BitReader::new(&destuffed.bytes, first_end);
    let mut dc_pred = vec![0i16; sos.components.len()];
    let mut restart_idx = 0usize;

    for mcu_index in 0..sof.mcu_count {
        if ri > 0 && mcu_index > 0 && mcu_index % ri == 0 {
            // Advance across the restart marker boundary and reset DC predictors.
            restart_idx += 1;
            let next_end = if restart_idx < destuffed.restart_markers.len() {
                destuffed.restart_markers[restart_idx].0
            } else {
                destuffed.bytes.len()
            };
            reader.align_to_interval_end(next_end);
            dc_pred.fill(0);
        }

        for (block_index, plan) in mcu_plan.iter().enumerate() {
            let mut coeffs = [0i16; 64];

            // --- DC coefficient (zig-zag index 0) ---
            let dc_dec = dc_decoders[plan.dc_table_id].as_ref().ok_or(JpegError::MissingTable {
                kind: "DC DHT",
                id: plan.dc_table_id as u8,
            })?;
            let dc_bit_offset = reader.bit_offset();
            let (ssss, dc_code, dc_len) = dc_dec.decode(&mut reader)?;
            if ssss > 11 {
                return Err(JpegError::HuffmanDecode {
                    bit_offset: dc_bit_offset,
                    detail: format!("DC category {ssss} exceeds 8-bit baseline maximum 11"),
                });
            }
            let dc_amp_bits = reader.read_bits(ssss)?;
            let diff = extend_amplitude(dc_amp_bits, ssss);
            let dc_val = dc_pred[plan.sos_comp_idx].wrapping_add(diff);
            dc_pred[plan.sos_comp_idx] = dc_val;
            coeffs[0] = dc_val;

            tokens.push(Token {
                mcu_index,
                block_index,
                kind: TokenKind::Dc,
                code_bits: dc_code,
                code_len: dc_len,
                symbol: ssss,
                amplitude_bits: dc_amp_bits,
                amplitude_len: ssss,
                bit_offset: dc_bit_offset,
            });

            // --- AC coefficients (zig-zag indices 1..64) ---
            let ac_dec = ac_decoders[plan.ac_table_id].as_ref().ok_or(JpegError::MissingTable {
                kind: "AC DHT",
                id: plan.ac_table_id as u8,
            })?;
            let mut k = 1usize;
            while k < 64 {
                let ac_bit_offset = reader.bit_offset();
                let (rs, ac_code, ac_len) = ac_dec.decode(&mut reader)?;
                let run = rs >> 4;
                let size = rs & 0x0F;

                if size == 0 {
                    tokens.push(Token {
                        mcu_index,
                        block_index,
                        kind: TokenKind::Ac,
                        code_bits: ac_code,
                        code_len: ac_len,
                        symbol: rs,
                        amplitude_bits: 0,
                        amplitude_len: 0,
                        bit_offset: ac_bit_offset,
                    });
                    if run == 0 {
                        // EOB: remaining AC coefficients in this block are zero.
                        break;
                    } else if run == 15 {
                        // ZRL: 16 consecutive zero coefficients.
                        k += 16;
                        if k > 64 {
                            return Err(JpegError::HuffmanDecode {
                                bit_offset: ac_bit_offset,
                                detail: format!("ZRL overflows 8x8 block (k={k})"),
                            });
                        }
                    } else {
                        return Err(JpegError::HuffmanDecode {
                            bit_offset: ac_bit_offset,
                            detail: format!(
                                "invalid baseline AC symbol 0x{rs:02X} (run={run}, size=0)"
                            ),
                        });
                    }
                } else {
                    if size > 10 {
                        return Err(JpegError::HuffmanDecode {
                            bit_offset: ac_bit_offset,
                            detail: format!("AC magnitude size {size} exceeds 8-bit baseline maximum 10"),
                        });
                    }
                    let ac_amp_bits = reader.read_bits(size)?;
                    tokens.push(Token {
                        mcu_index,
                        block_index,
                        kind: TokenKind::Ac,
                        code_bits: ac_code,
                        code_len: ac_len,
                        symbol: rs,
                        amplitude_bits: ac_amp_bits,
                        amplitude_len: size,
                        bit_offset: ac_bit_offset,
                    });
                    k += run as usize;
                    if k >= 64 {
                        return Err(JpegError::HuffmanDecode {
                            bit_offset: ac_bit_offset,
                            detail: format!("AC run overflows 8x8 block (k={k})"),
                        });
                    }
                    coeffs[k] = extend_amplitude(ac_amp_bits, size);
                    k += 1;
                }
            }

            blocks.push(coeffs);
        }
    }

    Ok(DecodedEntropy {
        destuffed,
        blocks,
        tokens,
    })
}

/// Inverse of entropy decoding: re-encode quantized zig-zag blocks (with resolved DC values)
/// into a destuffed bitstream with 1-bit byte-boundary padding at each restart interval and end.
pub fn encode_tokens(
    coefficients: &[[i16; 64]],
    tables: &EncodeTables<'_>,
) -> Result<EncodedBitstream, JpegError> {
    let expected_blocks = tables.sof.mcu_count * tables.sof.blocks_per_mcu;
    if coefficients.len() != expected_blocks {
        return Err(JpegError::EncodeError(format!(
            "expected {expected_blocks} blocks, got {}",
            coefficients.len()
        )));
    }

    let mut dc_encoders: [Option<HuffmanEncoder>; 4] = [None, None, None, None];
    let mut ac_encoders: [Option<HuffmanEncoder>; 4] = [None, None, None, None];
    for i in 0..4 {
        if let Some(ref t) = tables.dht_dc[i] {
            dc_encoders[i] = Some(HuffmanEncoder::from_dht(t)?);
        }
        if let Some(ref t) = tables.dht_ac[i] {
            ac_encoders[i] = Some(HuffmanEncoder::from_dht(t)?);
        }
    }

    struct McuBlockPlan {
        sos_comp_idx: usize,
        dc_table_id: usize,
        ac_table_id: usize,
    }
    let mut mcu_plan = Vec::with_capacity(tables.sof.blocks_per_mcu);
    for (sos_idx, sc) in tables.sos.components.iter().enumerate() {
        let fc = &tables.sof.components[sc.sof_index];
        let count = (fc.h_sampling as usize) * (fc.v_sampling as usize);
        for _ in 0..count {
            mcu_plan.push(McuBlockPlan {
                sos_comp_idx: sos_idx,
                dc_table_id: sc.dc_table_id as usize,
                ac_table_id: sc.ac_table_id as usize,
            });
        }
    }

    let ri = tables.restart_interval as usize;
    let mut writer = BitWriter::with_capacity(expected_blocks * 8);
    let mut dc_pred = vec![0i16; tables.sos.components.len()];
    let mut restart_byte_offsets = Vec::new();
    let mut block_cursor = 0usize;

    for mcu_index in 0..tables.sof.mcu_count {
        for plan in &mcu_plan {
            let coeffs = &coefficients[block_cursor];
            block_cursor += 1;

            // --- DC coefficient ---
            let dc_enc = dc_encoders[plan.dc_table_id]
                .as_ref()
                .ok_or(JpegError::MissingTable {
                    kind: "DC DHT",
                    id: plan.dc_table_id as u8,
                })?;
            let diff = coeffs[0].wrapping_sub(dc_pred[plan.sos_comp_idx]);
            dc_pred[plan.sos_comp_idx] = coeffs[0];
            let (ssss, dc_amp_bits) = encode_amplitude(diff);
            let (dc_code, dc_len) = dc_enc.encode(ssss)?;
            writer.write_bits(dc_code, dc_len);
            writer.write_bits(dc_amp_bits, ssss);

            // --- AC coefficients ---
            let ac_enc = ac_encoders[plan.ac_table_id]
                .as_ref()
                .ok_or(JpegError::MissingTable {
                    kind: "AC DHT",
                    id: plan.ac_table_id as u8,
                })?;
            let mut zero_run: u8 = 0;
            for &c in &coeffs[1..64] {
                if c == 0 {
                    zero_run += 1;
                } else {
                    while zero_run >= 16 {
                        let (zrl_code, zrl_len) = ac_enc.encode(0xF0)?;
                        writer.write_bits(zrl_code, zrl_len);
                        zero_run -= 16;
                    }
                    let (size, amp_bits) = encode_amplitude(c);
                    let rs = (zero_run << 4) | size;
                    let (ac_code, ac_len) = ac_enc.encode(rs)?;
                    writer.write_bits(ac_code, ac_len);
                    writer.write_bits(amp_bits, size);
                    zero_run = 0;
                }
            }
            if zero_run > 0 {
                let (eob_code, eob_len) = ac_enc.encode(0x00)?;
                writer.write_bits(eob_code, eob_len);
            }
        }

        // End of a restart interval (when more MCUs remain).
        if ri > 0 && (mcu_index + 1) % ri == 0 && (mcu_index + 1) < tables.sof.mcu_count {
            writer.pad_ones_to_byte();
            restart_byte_offsets.push(writer.bytes.len());
            dc_pred.fill(0);
        }
    }

    writer.pad_ones_to_byte();

    Ok(EncodedBitstream {
        bytes: writer.bytes,
        active_bits: writer.active_bits,
        restart_byte_offsets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::{DhtTable, TableClass};

    #[test]
    fn huffman_decoder_and_encoder_reject_all_ones_codeword() {
        // Maximum legal Kraft sum (`65,535`: one codeword at each length `1..=16`, highest code `0xFFFE`).
        let ok_tbl = DhtTable {
            class: TableClass::Ac,
            id: 0,
            bits: [1u8; 16],
            huffval: (0..16u8).collect(),
            is_annex_k_default: false,
        };
        assert!(HuffmanDecoder::from_dht(&ok_tbl).is_ok());
        let enc = HuffmanEncoder::from_dht(&ok_tbl).unwrap();
        assert_eq!(enc.encode(15).unwrap(), (0xFFFE, 16));

        // All-ones 16-bit codeword `0xFFFF` (`Kraft == 65,536`: 1 at lengths `1..=15`, 2 at length `16`).
        let mut bits_ffff = [1u8; 16];
        bits_ffff[15] = 2;
        let bad_16 = DhtTable {
            class: TableClass::Ac,
            id: 0,
            bits: bits_ffff,
            huffval: (0..17u8).collect(),
            is_annex_k_default: false,
        };
        assert!(HuffmanDecoder::from_dht(&bad_16).is_err());
        assert!(HuffmanEncoder::from_dht(&bad_16).is_err());

        // All-ones 1-bit codeword `0b1` (`BITS = [2, 0, ...]`).
        let mut bits_one = [0u8; 16];
        bits_one[0] = 2;
        let bad_1 = DhtTable {
            class: TableClass::Dc,
            id: 0,
            bits: bits_one,
            huffval: vec![0, 1],
            is_annex_k_default: false,
        };
        assert!(HuffmanDecoder::from_dht(&bad_1).is_err());
        assert!(HuffmanEncoder::from_dht(&bad_1).is_err());
    }
}
