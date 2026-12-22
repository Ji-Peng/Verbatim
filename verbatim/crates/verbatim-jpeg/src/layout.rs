//! The public layout of a JPEG file and the header check the verifier runs in the clear.
//!
//! The file is split statically into
//! - the header: SOI and a contiguous chain of marker segments ending with SOS;
//! - the entropy-coded segment (ECS), from the end of SOS to the EOI marker;
//! - the EOI marker and the trailing bytes after it (hashed, not decoded).
//!
//! Public: the file length, the exclusion ranges, every segment's marker, offset and length,
//! the EOI offset, the destuffed length of the ECS, the full contents of the segments that
//! determine decoding (SOF0, DQT, DHT, DRI, SOS), and the colour-space fields of `APP0`/`APP14`
//! (see [`ColourTag`]). Covered public bytes enter the hash chain as public bytes of the message
//! words. Every other covered byte (the rest of the APPn and COM payloads, the ECS, trailing
//! bytes) is private. Because `DHT` segments are signed header bytes in the public statement, custom
//! (image-optimized) `DHT` tables may reveal symbol statistics of the whole source image,
//! including hidden regions; standard Annex K files reveal nothing extra.
//!
//! An exclusion range before EOI may:
//! - start at byte `0` (`SOI`) and span `SOI` plus one or more complete contiguous `APPn`/`COM`
//!   segments ending on a marker-segment boundary fixed by the public layout;
//! - cover one or more complete contiguous `APP11` manifest segments (marker and length included,
//!   ending on a segment boundary); or
//! - lie within the payload `[seg.offset + 4, seg.end())` of a single `APPn`/`COM` segment whose
//!   4-byte marker and length header is covered by the hash.
//!
//! Exclusions after EOI cover trailing bytes within the covered prefix. Everything that
//! determines decoding (`SOF0`, `DQT`, `DHT`, `DRI`, `SOS`, ECS, `EOI`) is hashed.

use std::ops::Range;

use circuits_entropy::compact::{
    min_bits_per_mcu, try_validate_dht_entry, try_validate_scan_tables,
};
use circuits_entropy::stream::INDEX_BITS;
use circuits_entropy::tables::{ComponentTables, HuffTable, ScanTables};
use jpeg_ref::parse::{JpegColorSpace, ParsedJpeg, Sampling, infer_3comp_color_space, parse_jpeg};
use serde::{Deserialize, Serialize};

/// Maximum destuffed ECS byte length representable in the circuit's 25-bit byte index
/// (`2^INDEX_BITS - 1`, keeping 28-bit bit offsets strictly within `2^OFF_BITS`).
pub const MAX_DESTUFFED_LEN: usize = (1usize << INDEX_BITS) - 1;

/// Maximum covered byte length accepted by header validation (`128 MiB`), bounding SHA-256
/// padding arithmetic and `Layout::words` memory ahead of circuit setup.
pub const MAX_HASHED_LEN: usize = 128 * 1024 * 1024;

/// Maximum number of source MCUs accepted by header validation (`2^20`), bounding `Edit::plan`
/// allocations ahead of `nu` validation.
pub const MAX_MCU_COUNT: usize = 1usize << 20;

pub const SOF0: u8 = 0xC0;
pub const DHT: u8 = 0xC4;
pub const DQT: u8 = 0xDB;
pub const DRI: u8 = 0xDD;
pub const SOS: u8 = 0xDA;
pub const APP0: u8 = 0xE0;
pub const APP11: u8 = 0xEB;
pub const APP14: u8 = 0xEE;
pub const COM: u8 = 0xFE;

/// Markers whose segments decide how the ECS decodes and are always hashed and never excluded.
/// Adobe `APP14` belongs here because its colour-transform byte governs RGB vs. YCbCr
/// interpretation; only its colour-space fields are public ([`ColourTag`]).
pub fn is_decoding(marker: u8) -> bool {
    matches!(marker, SOF0 | DHT | DQT | DRI | SOS | APP14)
}

/// Markers whose full payload is public statement data: `SOF0`, `DHT`, `DQT`, `DRI`, `SOS`.
pub fn has_public_payload(marker: u8) -> bool {
    matches!(marker, SOF0 | DHT | DQT | DRI | SOS)
}

/// Markers whose payload may be skipped by a decoder: `APP0..=APP13`, `APP15`, and `COM`.
/// When an unexcluded `APP0` segment carries a `JFIF\0` header, its identifier is published as
/// [`ColourTag::Jfif`] so the verifier's `libjpeg` colour-space decision is bound to public bytes.
pub fn is_skipped(marker: u8) -> bool {
    ((0xE0..=0xEF).contains(&marker) && marker != APP14) || marker == COM
}

/// Length of the `JFIF\0` and `Adobe` identifiers at the start of an `APP0`/`APP14` payload.
pub const COLOUR_IDENT_LEN: usize = 5;
/// Minimum payload length of a `JFIF` `APP0` segment that `libjpeg` recognises (`APP0_DATA_LEN`).
pub const JFIF_MIN_PAYLOAD: usize = 14;
/// Minimum payload length of an `Adobe` `APP14` segment (`APP14_DATA_LEN`).
pub const ADOBE_MIN_PAYLOAD: usize = 12;
/// Payload offset of the `Adobe` `APP14` colour-transform byte.
pub const ADOBE_TRANSFORM_AT: usize = 11;

/// The public colour-space fields of an `APP0` or `APP14` segment: exactly the bytes the
/// `libjpeg` colour-space rule reads (`examine_app0` / `examine_app14` in `jdmarker.c`), together
/// with the public segment length. Every other payload byte (JFIF version, units, densities and
/// thumbnail; Adobe version and flags) stays private and is bound only through the hash.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColourTag {
    /// A fully covered `APP0` segment with at least [`JFIF_MIN_PAYLOAD`] payload bytes starting
    /// with `JFIF\0`. Public: payload bytes `0..5`.
    Jfif,
    /// An `APP14` segment with at least [`ADOBE_MIN_PAYLOAD`] payload bytes starting with
    /// `Adobe`. Public: payload bytes `0..5` and the transform byte at payload offset `11`.
    Adobe { transform: u8 },
    /// An `APP14` segment that is not an Adobe marker. Public: its first
    /// `min(5, payload length)` payload bytes, which differ from `Adobe`.
    Other { ident: Vec<u8> },
}

impl ColourTag {
    /// The public payload bytes `(payload offset, value)`.
    pub fn public_payload(&self) -> Vec<(usize, u8)> {
        let ident: &[u8] = match self {
            Self::Jfif => b"JFIF\0",
            Self::Adobe { .. } => b"Adobe",
            Self::Other { ident } => ident,
        };
        let mut out: Vec<(usize, u8)> = ident.iter().copied().enumerate().collect();
        if let Self::Adobe { transform } = self {
            out.push((ADOBE_TRANSFORM_AT, *transform));
        }
        out
    }

    /// A canonical payload that `parse_jpeg` reads to the same colour-space facts.
    fn canonical_payload(&self) -> Vec<u8> {
        match self {
            Self::Jfif => {
                let mut p = b"JFIF\0".to_vec();
                p.resize(JFIF_MIN_PAYLOAD, 0);
                p
            }
            Self::Adobe { transform } => {
                let mut p = b"Adobe".to_vec();
                p.resize(ADOBE_TRANSFORM_AT, 0);
                p.push(*transform);
                p
            }
            Self::Other { ident } => ident.clone(),
        }
    }

    /// The prover's side: the tag of an `APP0`/`APP14` payload (`None` for a non-JFIF `APP0`).
    pub fn from_payload(marker: u8, payload: &[u8]) -> Option<Self> {
        match marker {
            APP0 if payload.len() >= JFIF_MIN_PAYLOAD && payload.starts_with(b"JFIF\0") => Some(Self::Jfif),
            APP14 if payload.len() >= ADOBE_MIN_PAYLOAD && payload.starts_with(b"Adobe") => {
                Some(Self::Adobe { transform: payload[ADOBE_TRANSFORM_AT] })
            }
            APP14 => Some(Self::Other { ident: payload[..payload.len().min(COLOUR_IDENT_LEN)].to_vec() }),
            _ => None,
        }
    }

    /// The verifier's side: the tag is consistent with the marker and the payload length.
    fn check(&self, marker: u8, payload_len: usize) -> Result<(), String> {
        let ok = match self {
            Self::Jfif => marker == APP0 && payload_len >= JFIF_MIN_PAYLOAD,
            Self::Adobe { .. } => marker == APP14 && payload_len >= ADOBE_MIN_PAYLOAD,
            Self::Other { ident } => {
                marker == APP14
                    && ident.len() == payload_len.min(COLOUR_IDENT_LEN)
                    && ident.as_slice() != b"Adobe"
            }
        };
        if ok {
            Ok(())
        } else {
            Err(format!("colour tag {self:?} does not fit marker FF{marker:02X} with payload length {payload_len}"))
        }
    }
}

/// One marker segment of the header.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Segment {
    pub marker: u8,
    /// Offset of the `FF` byte of the marker.
    pub offset: usize,
    /// The 16-bit length field (it counts itself and the payload, not the marker).
    pub length: usize,
    /// The full payload, present exactly for `SOF0`, `DHT`, `DQT`, `DRI` and `SOS`.
    pub payload: Option<Vec<u8>>,
    /// The public colour-space fields: always present for `APP14`, present for a covered `JFIF`
    /// `APP0` segment, absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colour: Option<ColourTag>,
}

impl Segment {
    pub fn end(&self) -> usize {
        self.offset + 2 + self.length
    }

    /// Whether any payload byte of the segment is public.
    pub fn has_public_fields(&self) -> bool {
        self.payload.is_some() || self.colour.is_some()
    }
}

/// Everything public about the hidden file, as the verifier receives it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicHeader {
    pub file_len: usize,
    /// Exclusive end offset `primary_end` when SHA-256 coverage is restricted to the primary
    /// JPEG part `[0, primary_end)` (`primary_end == eoi + 2 <= file_len`) of a multi-asset or
    /// MPF container; `None` when coverage spans `[0, file_len)`. Any bytes in
    /// `[primary_end, file_len)` belong to subsequent container parts whose hashes are not
    /// proved (the edit statement concerns the primary JPEG image only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covered_len: Option<usize>,
    /// Non-excluded C2PA box byte ranges `(start, length)`, sorted and disjoint, tiling the
    /// primary JPEG `[0, eoi + 2)` alongside `exclusions` when bound via `c2pa.hash.boxes`.
    /// Empty for single-chain `c2pa.hash.data` and `c2pa.hash.multi-asset` bindings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boxes: Vec<(usize, usize)>,
    /// C2PA exclusion ranges `(start, length)`, sorted and disjoint.
    pub exclusions: Vec<(usize, usize)>,
    /// The marker segments after SOI, contiguous, the last one SOS. Decoding segments (`SOF0`,
    /// `DQT`, `DHT`, `DRI`, `SOS`) carry their signed header bytes as public statement data:
    /// custom (image-optimized) `DHT` tables may reveal Huffman symbol statistics of the whole
    /// source image, including hidden regions, whereas Annex K files reveal nothing extra.
    pub segments: Vec<Segment>,
    /// Offset of the EOI marker; the ECS is `[end of SOS, eoi)`.
    pub eoi: usize,
    /// Destuffed length of the ECS in bytes.
    pub n_destuffed: usize,
}

/// Covered byte runs of a file: `(file start, file end, hashed start)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coverage {
    pub runs: Vec<(usize, usize, usize)>,
    pub hashed_len: usize,
}

impl Coverage {
    pub fn new(file_len: usize, exclusions: &[(usize, usize)]) -> Self {
        let mut runs = Vec::new();
        let mut pos = 0;
        let mut h = 0;
        for &(s, l) in exclusions {
            if s > pos {
                runs.push((pos, s, h));
                h += s - pos;
            }
            pos = s + l;
        }
        if file_len > pos {
            runs.push((pos, file_len, h));
            h += file_len - pos;
        }
        Self { runs, hashed_len: h }
    }

    /// Position in the hashed byte stream of a covered file byte.
    pub fn to_hashed(&self, off: usize) -> Option<usize> {
        let i = self.runs.partition_point(|r| r.1 <= off);
        self.runs.get(i).filter(|r| r.0 <= off).map(|r| r.2 + off - r.0)
    }

    /// The covered bytes of `file`, in order.
    pub fn hashed_bytes(&self, file: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.hashed_len);
        for &(a, b, _) in &self.runs {
            out.extend_from_slice(&file[a..b]);
        }
        out
    }
}

/// The decoding parameters the verifier derives from the public header.
#[derive(Clone, Debug)]
pub struct DecodeParams {
    /// SOI, the decoding segments in file order, EOI: what a decoder needs besides the ECS.
    pub skeleton: Vec<u8>,
    pub parsed: ParsedJpeg,
    /// Validated per-component Huffman tables `(Y, Cb, Cr)` resolved from `DHT` and `SOS`.
    pub tables: ScanTables,
    /// Component of each block of an MCU, in interleaving order.
    pub components: Vec<usize>,
    pub width: usize,
    pub height: usize,
    pub mcu_cols: usize,
    pub mcu_rows: usize,
    /// MCU size in pixels.
    pub mcu_w: usize,
    pub mcu_h: usize,
}

impl DecodeParams {
    pub fn mcu_count(&self) -> usize {
        self.mcu_cols * self.mcu_rows
    }
}

fn component_tables(parsed: &ParsedJpeg, sos_idx: usize) -> Result<ComponentTables, String> {
    let sc = parsed.sos.components.get(sos_idx).ok_or("missing SOS component")?;
    let dc = parsed
        .dht_dc
        .get(sc.dc_table_id as usize)
        .and_then(Option::as_ref)
        .ok_or("missing DC table")?;
    let ac = parsed
        .dht_ac
        .get(sc.ac_table_id as usize)
        .and_then(Option::as_ref)
        .ok_or("missing AC table")?;
    Ok(ComponentTables {
        dc: HuffTable::try_from_bits_vals(&dc.bits, &dc.huffval).map_err(|e| format!("DC DHT: {e}"))?,
        ac: HuffTable::try_from_bits_vals(&ac.bits, &ac.huffval).map_err(|e| format!("AC DHT: {e}"))?,
    })
}

impl PublicHeader {
    /// The prover's side: read the public layout off a file covered over `[0, file.len())`.
    pub fn from_file(file: &[u8], exclusions: &[(usize, usize)]) -> Result<Self, String> {
        Self::from_file_covered(file, exclusions, None)
    }

    /// The prover's side with an optional multi-asset primary-part bound `covered_len`
    /// restricting SHA-256 coverage to `[0, primary_end)`.
    pub fn from_file_covered(
        file: &[u8],
        exclusions: &[(usize, usize)],
        covered_len: Option<usize>,
    ) -> Result<Self, String> {
        Self::from_file_boxes(file, exclusions, covered_len, &[])
    }

    /// The prover's side with optional `covered_len` and non-excluded per-box byte intervals
    /// `boxes` (for `c2pa.hash.boxes`).
    pub fn from_file_boxes(
        file: &[u8],
        exclusions: &[(usize, usize)],
        covered_len: Option<usize>,
        boxes: &[(usize, usize)],
    ) -> Result<Self, String> {
        if let Some(c) = covered_len
            && c > file.len()
        {
            return Err(format!("covered length {c} exceeds file length {}", file.len()));
        }
        let parsed = parse_jpeg(file).map_err(|e| format!("parse: {e}"))?;
        if parsed.ecs_range.end != parsed.eoi_offset {
            return Err("a marker other than EOI follows the entropy-coded segment".into());
        }
        let cov_end = covered_len.unwrap_or(file.len());
        let mut segments = Vec::new();
        for s in &parsed.segments[1..] {
            if s.marker == 0xD9 {
                break;
            }
            if s.length == 0 {
                return Err(format!("standalone marker FF{:02X} in the header", s.marker));
            }
            let seg_end = s.offset + 2 + s.length;
            let seg_payload = &file[s.offset + 4..seg_end];
            let is_covered = seg_end <= cov_end
                && exclusions
                    .iter()
                    .all(|&(ex_s, ex_l)| ex_s.saturating_add(ex_l) <= s.offset || seg_end <= ex_s);
            let payload = has_public_payload(s.marker).then(|| seg_payload.to_vec());
            let colour = match s.marker {
                APP0 if is_covered => ColourTag::from_payload(APP0, seg_payload),
                APP14 => ColourTag::from_payload(APP14, seg_payload),
                _ => None,
            };
            segments.push(Segment { marker: s.marker, offset: s.offset, length: s.length, payload, colour });
        }
        let ecs_slice = &file[parsed.ecs_range.clone()];
        let destuffed = jpeg_ref::entropy::destuff_ecs(ecs_slice)
            .map_err(|e| format!("destuff: {e}"))?;
        let canonical_ecs_len = destuffed
            .bytes
            .len()
            .saturating_add(destuffed.stuffed_bytes)
            .saturating_add(2usize.saturating_mul(destuffed.restart_markers.len()));
        if ecs_slice.len() != canonical_ecs_len {
            return Err("non-canonical 0xFF fill bytes before restart marker in ECS".into());
        }
        if parsed.restart_interval == 0 && !destuffed.restart_markers.is_empty() {
            return Err("restart marker inside ECS when restart_interval == 0".into());
        }
        if parsed.restart_interval > 0 && parsed.sof.mcu_count > 0 {
            let ri = parsed.restart_interval as usize;
            let expected = (parsed.sof.mcu_count - 1) / ri;
            let allow_tr = parsed.sof.mcu_count.is_multiple_of(ri);
            let actual = destuffed.restart_markers.len();
            let count_ok = actual == expected
                || (allow_tr
                    && actual == expected + 1
                    && destuffed
                        .restart_markers
                        .last()
                        .is_some_and(|&(d, _)| d == destuffed.bytes.len()));
            if !count_ok {
                return Err(format!(
                    "ECS contains {actual} restart markers, expected {expected}{}",
                    if allow_tr { " (or +1 trailing)" } else { "" }
                ));
            }
            for (k, &(_, m)) in destuffed.restart_markers.iter().enumerate() {
                let want = 0xD0 + (k % 8) as u8;
                if m != want {
                    return Err(format!(
                        "restart marker {k} is FF{m:02X}, expected FF{want:02X}"
                    ));
                }
            }
        }
        let header = Self {
            file_len: file.len(),
            covered_len,
            boxes: boxes.to_vec(),
            exclusions: exclusions.to_vec(),
            segments,
            eoi: parsed.eoi_offset,
            n_destuffed: destuffed.bytes.len(),
        };
        header.check()?;
        Ok(header)
    }

    /// Exclusive end offset of the hashed byte prefix (`covered_len.unwrap_or(file_len)`).
    pub fn covered_end(&self) -> usize {
        self.covered_len.unwrap_or(self.file_len)
    }

    pub fn sos_end(&self) -> usize {
        self.segments.last().map_or(2, Segment::end)
    }

    pub fn ecs(&self) -> Range<usize> {
        self.sos_end()..self.eoi
    }

    pub fn coverage(&self) -> Coverage {
        Coverage::new(self.covered_end(), &self.exclusions)
    }

    /// The covered public bytes `(file offset, value)` in increasing offset order.
    pub fn public_bytes(&self) -> Vec<(usize, u8)> {
        let cov = self.coverage();
        let mut out = vec![(0, 0xFF), (1, 0xD8)];
        for s in &self.segments {
            let len = s.length as u16;
            out.extend([(s.offset, 0xFF), (s.offset + 1, s.marker)]);
            out.extend([(s.offset + 2, (len >> 8) as u8), (s.offset + 3, len as u8)]);
            if let Some(p) = &s.payload {
                out.extend(p.iter().enumerate().map(|(i, &b)| (s.offset + 4 + i, b)));
            }
            if let Some(t) = &s.colour {
                out.extend(t.public_payload().into_iter().map(|(i, b)| (s.offset + 4 + i, b)));
            }
        }
        out.extend([(self.eoi, 0xFF), (self.eoi + 1, 0xD9)]);
        out.retain(|&(o, _)| cov.to_hashed(o).is_some());
        out
    }

    /// The verifier's header check, in the clear: the layout is a well-formed baseline JPEG
    /// with one interleaved three-component scan, valid baseline Huffman tables (Annex K or
    /// custom `DHT`), optional public `DRI` restart interval, and exclusions only over skipped
    /// segments or trailing bytes. Returns the decoding parameters the circuit is built for.
    pub fn check(&self) -> Result<DecodeParams, String> {
        // Contiguous marker chain from offset 2, ending with the only SOS.
        let mut pos = 2usize;
        let mut sof = 0;
        for (i, s) in self.segments.iter().enumerate() {
            if s.offset != pos {
                return Err(format!("segment {i} at {} does not follow the previous one at {pos}", s.offset));
            }
            if !(2..=u16::MAX as usize).contains(&s.length) {
                return Err(format!("segment {i} has invalid length {}", s.length));
            }
            let last = i + 1 == self.segments.len();
            if (s.marker == SOS) != last {
                return Err("SOS must be the last header segment and occur once".into());
            }
            if !is_decoding(s.marker) && !is_skipped(s.marker) {
                return Err(format!("marker FF{:02X} is not allowed (only SOF0, DQT, DHT, DRI, SOS, APPn, COM)", s.marker));
            }
            if s.marker == DRI && s.length != 4 {
                return Err(format!("DRI segment {i} has invalid length {} (expected 4)", s.length));
            }
            match &s.payload {
                Some(p) if has_public_payload(s.marker) && p.len() == s.length - 2 => {}
                None if !has_public_payload(s.marker) => {}
                _ => return Err(format!("segment {i}: payload presence or length is wrong")),
            }
            match &s.colour {
                Some(t) => t.check(s.marker, s.length - 2).map_err(|e| format!("segment {i}: {e}"))?,
                None if s.marker == APP14 => {
                    return Err(format!("segment {i}: APP14 without public colour-space fields"));
                }
                None => {}
            }
            sof += (s.marker == SOF0) as usize;
            pos = s
                .offset
                .checked_add(2)
                .and_then(|o| o.checked_add(s.length))
                .ok_or_else(|| format!("segment {i} end overflows"))?;
        }
        if sof != 1 {
            return Err(format!("{sof} SOF0 segments"));
        }
        if self.eoi <= pos {
            return Err("empty entropy-coded segment".into());
        }
        let eoi_end = self.eoi.checked_add(2).ok_or("EOI offset overflows")?;
        if eoi_end > self.file_len {
            return Err("EOI beyond the end of the file".into());
        }
        let covered_end = match self.covered_len {
            Some(c) => {
                if c > self.file_len {
                    return Err(format!(
                        "covered length {c} exceeds file length {}",
                        self.file_len
                    ));
                }
                if c != eoi_end {
                    return Err(format!(
                        "primary covered length {c} must end at primary JPEG EOI {eoi_end}"
                    ));
                }
                c
            }
            None => self.file_len,
        };
        if self.n_destuffed == 0 || self.n_destuffed > self.eoi - pos {
            return Err("destuffed length out of range".into());
        }
        if self.n_destuffed > MAX_DESTUFFED_LEN {
            return Err(format!(
                "destuffed length {} exceeds maximum {MAX_DESTUFFED_LEN}",
                self.n_destuffed
            ));
        }

        // Exclusions: sorted, disjoint, non-empty, inside `[0, covered_end)`, and restricted to:
        //   (1) post-EOI trailing bytes (`s >= eoi + 2`);
        //   (2) a prefix `[0, end)` starting at byte 0 that covers `SOI` followed only by one or
        //       more complete `APPn`/`COM` segments ending at a segment boundary in `segments`;
        //   (3) payload bytes `[seg.offset + 4, seg.end())` of a single `APPn`/`COM` segment
        //       whose 4-byte marker+length header is covered by the hash; or
        //   (4) one or more complete contiguous `APP11` manifest segments `[first.offset, last.end())`
        //       ending on a segment boundary.
        let mut prev_end = 0usize;
        for &(s, l) in &self.exclusions {
            let end = s
                .checked_add(l)
                .ok_or_else(|| format!("exclusion {s}:{l} overflows"))?;
            if l == 0 || s < prev_end || end > covered_end {
                return Err(format!("exclusion {s}:{l} is empty, overlapping, unsorted or out of the covered range"));
            }
            prev_end = end;
            if s >= eoi_end {
                continue;
            }
            if s == 0 {
                if end <= 2 {
                    return Err(format!(
                        "exclusion {s}:{l} covers SOI without ending at an APPn/COM segment boundary"
                    ));
                }
                let mut p = 2usize;
                let mut cur = 0usize;
                while p < end {
                    if p >= eoi_end {
                        return Err(format!("exclusion {s}:{l} does not end at a segment boundary"));
                    }
                    match self.segments.get(cur).filter(|g| g.offset == p) {
                        Some(g) if is_skipped(g.marker) => {
                            p = g.end();
                            cur += 1;
                        }
                        Some(g) => {
                            return Err(format!(
                                "excluded SOI prefix {s}:{l} contains non-APPn/COM marker FF{:02X} at {}",
                                g.marker, g.offset
                            ));
                        }
                        None => {
                            return Err(format!("exclusion {s}:{l} does not end at a segment boundary"));
                        }
                    }
                }
                if p != end {
                    return Err(format!("exclusion {s}:{l} does not end at a segment boundary"));
                }
                continue;
            }
            let idx = self.segments.partition_point(|g| g.end() <= s);
            let Some(first) = self.segments.get(idx).filter(|g| g.offset <= s && s < g.end()) else {
                return Err(format!(
                    "exclusion {s}:{l} covers byte {s}, which is not in an APPn/COM segment or after EOI"
                ));
            };
            if !is_skipped(first.marker) {
                return Err(format!(
                    "exclusion {s}:{l} covers byte {s}, which is not in an APPn/COM segment or after EOI"
                ));
            }
            if s >= first.offset + 4 {
                if end > first.end() {
                    return Err(format!(
                        "exclusion {s}:{l} inside FF{:02X} payload crosses segment boundary at {} into the next marker header",
                        first.marker,
                        first.end()
                    ));
                }
            } else {
                if first.marker != APP11 {
                    return Err(format!(
                        "exclusion {s}:{l} overlaps FF{:02X} segment header at {} (only APP11 manifest headers may be excluded)",
                        first.marker, first.offset
                    ));
                }
                if s != first.offset {
                    return Err(format!(
                        "exclusion {s}:{l} partially overlaps APP11 segment header at {}",
                        first.offset
                    ));
                }
                let mut p = s;
                let mut cur = idx;
                while p < end {
                    if p >= eoi_end {
                        return Err(format!("exclusion {s}:{l} does not end at a segment boundary"));
                    }
                    match self.segments.get(cur).filter(|g| g.offset == p) {
                        Some(g) if g.marker == APP11 => {
                            p = g.end();
                            cur += 1;
                        }
                        Some(g) if is_skipped(g.marker) => {
                            return Err(format!(
                                "exclusion {s}:{l} overlaps FF{:02X} segment header at {} (only APP11 manifest headers may be excluded)",
                                g.marker, g.offset
                            ));
                        }
                        _ => {
                            return Err(format!(
                                "exclusion {s}:{l} covers byte {p}, which is not in an APPn/COM segment or after EOI"
                            ));
                        }
                    }
                }
                if p != end {
                    return Err(format!("exclusion {s}:{l} does not end at a segment boundary"));
                }
            }
        }
        let coverage = self.coverage();
        if coverage.hashed_len == 0 || coverage.hashed_len > MAX_HASHED_LEN {
            return Err(format!(
                "covered byte length {} exceeds maximum {MAX_HASHED_LEN}",
                coverage.hashed_len
            ));
        }
        for (i, s) in self.segments.iter().enumerate() {
            if s.has_public_fields()
                && !(s.offset..s.end()).all(|off| coverage.to_hashed(off).is_some())
            {
                return Err(format!(
                    "public segment {i} (FF{:02X}) at {}..{} overlaps an exclusion",
                    s.marker,
                    s.offset,
                    s.end()
                ));
            }
        }

        // When bound via `c2pa.hash.boxes`, `self.boxes` lists the non-excluded primary-JPEG
        // boxes `(start, length)` in strict file order. Together with whole-segment excluded
        // `APP11` manifest boxes in `self.exclusions`, they must partition `[0, eoi + 2)` with
        // no gaps and no overlaps, and every box boundary must coincide with a public JPEG
        // unit boundary (`SOI`, each pre-`SOS` header segment, `SOS`+ECS, `EOI`).
        if !self.boxes.is_empty() {
            if covered_end != eoi_end {
                return Err(format!(
                    "box-hashed covered range 0..{covered_end} must equal primary JPEG 0..{eoi_end}"
                ));
            }
            // Atomic JPEG box units `(start, end, must_hash)` tiling `[0, eoi_end)`.
            let mut units: Vec<(usize, usize, bool)> = Vec::with_capacity(self.segments.len() + 2);
            units.push((0, 2, true));
            for s in &self.segments[..self.segments.len() - 1] {
                units.push((s.offset, s.end(), is_decoding(s.marker) || s.has_public_fields()));
            }
            let sos = self.segments.last().ok_or("missing SOS segment")?;
            units.push((sos.offset, self.eoi, true));
            units.push((self.eoi, eoi_end, true));

            let mut unit_in_box = vec![false; units.len()];
            let mut prev_box_end = 0usize;
            for (bi, &(b_start, b_len)) in self.boxes.iter().enumerate() {
                let b_end = b_start
                    .checked_add(b_len)
                    .ok_or_else(|| format!("box {bi} ({b_start}:{b_len}) overflows"))?;
                if b_len == 0 {
                    return Err(format!("box {bi} ({b_start}:{b_len}) is empty"));
                }
                if b_start < prev_box_end {
                    return Err(format!(
                        "box {bi} ({b_start}:{b_len}) is unsorted or overlaps previous box ending at {prev_box_end}"
                    ));
                }
                if b_end > eoi_end {
                    return Err(format!(
                        "box {bi} ({b_start}:{b_len}) extends past primary JPEG EOI {eoi_end}"
                    ));
                }
                let u_first = units
                    .binary_search_by_key(&b_start, |u| u.0)
                    .map_err(|_| format!("box {bi} ({b_start}:{b_len}) start {b_start} does not coincide with a JPEG segment boundary"))?;
                let u_last = units
                    .binary_search_by_key(&b_end, |u| u.1)
                    .map_err(|_| format!("box {bi} ({b_start}:{b_len}) end {b_end} does not coincide with a JPEG segment boundary"))?;
                if u_first > u_last {
                    return Err(format!("box {bi} ({b_start}:{b_len}) has invalid unit span"));
                }
                for ui in u_first..=u_last {
                    unit_in_box[ui] = true;
                    let (u_start, u_end, _) = units[ui];
                    let hdr_len = (u_end - u_start).min(4);
                    for off in u_start..u_start + hdr_len {
                        if coverage.to_hashed(off).is_none() {
                            return Err(format!(
                                "box {bi} ({b_start}:{b_len}) contains excluded marker/header byte at {off} (excluded manifest segments must form their own excluded box)"
                            ));
                        }
                    }
                }
                prev_box_end = b_end;
            }

            for (ui, &(u_start, u_end, must_hash)) in units.iter().enumerate() {
                if unit_in_box[ui] {
                    continue;
                }
                if must_hash {
                    return Err(format!(
                        "required JPEG unit {u_start}..{u_end} is missing from hashed boxes"
                    ));
                }
                let ex_idx = self.exclusions.partition_point(|&(s, l)| s + l <= u_start);
                let covered_by_excl = self
                    .exclusions
                    .get(ex_idx)
                    .is_some_and(|&(s, l)| s <= u_start && u_end <= s + l);
                if !covered_by_excl {
                    return Err(format!(
                        "unboxed JPEG segment {u_start}..{u_end} is not accounted for as an excluded manifest box (gap in box tiling)"
                    ));
                }
            }
        }

        // Decoding parameters from SOI + public segments + EOI. A colour-tagged `APP0`/`APP14`
        // segment enters as a canonical segment carrying only its public colour-space fields.
        let mut skeleton = vec![0xFF, 0xD8];
        for s in &self.segments {
            let payload = match (&s.payload, &s.colour) {
                (Some(p), _) => p.clone(),
                (None, Some(t)) => t.canonical_payload(),
                (None, None) => continue,
            };
            let len = payload.len() + 2;
            skeleton.extend([0xFF, s.marker, (len >> 8) as u8, len as u8]);
            skeleton.extend_from_slice(&payload);
        }
        skeleton.extend([0xFF, 0xD9]);
        let parsed = parse_jpeg(&skeleton).map_err(|e| format!("header: {e}"))?;
        for table in parsed.dqt.iter().flatten() {
            if table.values_zigzag.iter().any(|&v| v == 0 || v > 255) {
                return Err(format!(
                    "quantization table {} has an entry outside 1..=255",
                    table.id
                ));
            }
        }
        let sof = &parsed.sof;
        if sof.components.len() != 3 || !matches!(sof.sampling, Sampling::Yuv420 | Sampling::Yuv422 | Sampling::Yuv444) {
            return Err("expected three YCbCr components".into());
        }
        let comp_ids = [sof.components[0].id, sof.components[1].id, sof.components[2].id];
        let color_space = infer_3comp_color_space(parsed.saw_jfif, parsed.adobe_transform, comp_ids);
        if color_space != JpegColorSpace::YCbCr {
            return Err(format!(
                "3-component JPEG colour space decision is {color_space:?} (saw_jfif={}, adobe_transform={:?}, ids={comp_ids:?}); expected YCbCr",
                parsed.saw_jfif, parsed.adobe_transform
            ));
        }
        for comp in &sof.components {
            let tbl = parsed
                .dqt
                .get(comp.quant_table_id as usize)
                .and_then(Option::as_ref)
                .ok_or_else(|| format!("missing quantization table {}", comp.quant_table_id))?;
            if tbl.values_zigzag.iter().any(|&v| v == 0 || v > 255) {
                return Err(format!(
                    "quantization table {} has an entry outside 1..=255",
                    comp.quant_table_id
                ));
            }
        }
        let sos = &parsed.sos;
        if sos.components.len() != 3 || sos.components.iter().enumerate().any(|(i, c)| c.sof_index != i) {
            return Err("the scan must hold the three components in frame order".into());
        }
        if (sos.ss, sos.se, sos.ah, sos.al) != (0, 63, 0, 0) {
            return Err("spectral selection or successive approximation is not baseline".into());
        }
        for tbl in &parsed.dht_tables {
            let is_dc = tbl.class == jpeg_ref::parse::TableClass::Dc;
            try_validate_dht_entry(is_dc, &tbl.bits, &tbl.huffval)
                .map_err(|e| format!("DHT {:?} table {}: {e}", tbl.class, tbl.id))?;
        }
        let tables = ScanTables {
            per_component: [
                component_tables(&parsed, 0)?,
                component_tables(&parsed, 1)?,
                component_tables(&parsed, 2)?,
            ],
        };
        try_validate_scan_tables(&tables)?;
        let mcu_count = sof
            .mcu_cols
            .checked_mul(sof.mcu_rows)
            .ok_or("MCU count overflows")?;
        if mcu_count == 0 || mcu_count > MAX_MCU_COUNT {
            return Err(format!("MCU count {mcu_count} exceeds maximum {MAX_MCU_COUNT}"));
        }
        let ri = parsed.restart_interval as usize;
        let expected_restarts = (mcu_count - 1).checked_div(ri).unwrap_or(0);
        let max_restarts = if ri > 0 {
            expected_restarts + usize::from(mcu_count.is_multiple_of(ri))
        } else {
            0
        };
        let ecs_len = self.eoi - pos;
        let min_ecs_len = self.n_destuffed.saturating_add(2usize.saturating_mul(expected_restarts));
        let max_ecs_len = self
            .n_destuffed
            .saturating_mul(2)
            .saturating_add(2usize.saturating_mul(max_restarts));
        if ecs_len < min_ecs_len || ecs_len > max_ecs_len {
            return Err("destuffed length out of range for entropy-coded segment".into());
        }
        let mut components = Vec::new();
        for (sos_idx, sc) in sos.components.iter().enumerate() {
            let fc = &sof.components[sc.sof_index];
            components.extend(std::iter::repeat_n(sos_idx, fc.h_sampling as usize * fc.v_sampling as usize));
        }
        // Each MCU emits at least `min_mcu_bits` coded bits under `tables`. When restart intervals
        // are active (`ri > 0`), each of the `expected_restarts` intervals of `ri` MCUs and the
        // final `rem_mcus` interval byte-aligns independently.
        let min_mcu_bits = min_bits_per_mcu(&tables, &components);
        let min_destuffed_bytes = if ri > 0 {
            let per_interval_bytes = ri.saturating_mul(min_mcu_bits).div_ceil(8);
            let rem_mcus = mcu_count - expected_restarts * ri;
            let rem_bytes = rem_mcus.saturating_mul(min_mcu_bits).div_ceil(8);
            expected_restarts
                .saturating_mul(per_interval_bytes)
                .saturating_add(rem_bytes)
        } else {
            mcu_count.saturating_mul(min_mcu_bits).div_ceil(8)
        };
        if self.n_destuffed < min_destuffed_bytes {
            return Err(format!(
                "destuffed length {} bytes is too short for {mcu_count} MCUs",
                self.n_destuffed
            ));
        }
        Ok(DecodeParams {
            tables,
            components,
            width: sof.width as usize,
            height: sof.height as usize,
            mcu_cols: sof.mcu_cols,
            mcu_rows: sof.mcu_rows,
            mcu_w: 8 * sof.max_h_sampling as usize,
            mcu_h: 8 * sof.max_v_sampling as usize,
            skeleton,
            parsed,
        })
    }
}

/// Parse `start:len[,start:len...]` (sorted by start offset for exclusion lists).
pub fn parse_exclusions(s: &str) -> Result<Vec<(usize, usize)>, String> {
    let mut v = parse_boxes(s)?;
    v.sort_unstable();
    Ok(v)
}

/// Parse `start:len[,start:len...]` preserving caller order (so out-of-order box ranges are
/// rejected by [`PublicHeader::check`] rather than silently reordered).
pub fn parse_boxes(s: &str) -> Result<Vec<(usize, usize)>, String> {
    if s.trim().is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|p| {
            let (a, b) = p.split_once(':').ok_or_else(|| format!("bad range {p}"))?;
            Ok((
                a.trim().parse().map_err(|_| format!("bad start {a}"))?,
                b.trim().parse().map_err(|_| format!("bad length {b}"))?,
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use jpeg_ref::entropy::{EncodeTables, encode_tokens, restuff_ecs};
    use jpeg_ref::parse::{
        ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
        ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
        ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS, parse_jpeg,
    };

    use super::*;

    /// Build a synthetic valid `PublicHeader` with:
    /// - `[0, 2)`       SOI
    /// - `[2, 204)`     APP1 (`0xE1`, length 200: header `[2, 6)`, body `[6, 204)`)
    /// - `[204, 246)`   COM (`0xFE`, length 40: header `[204, 208)`, body `[208, 246)`)
    /// - `[246, 310)`   APP11 #1 (`0xEB`, length 62: `[246, 310)`)
    /// - `[310, 360)`   APP11 #2 (`0xEB`, length 48: `[310, 360)`)
    /// - `[360, ...)`   DQT, SOF0, DHT, SOS, ECS, EOI, plus 32 trailing bytes.
    fn synthetic_header(exclusions: Vec<(usize, usize)>) -> PublicHeader {
        let mut file = vec![0xFF, 0xD8];
        // APP1: [2, 204)
        file.extend([0xFF, 0xE1]);
        file.extend(200u16.to_be_bytes());
        file.extend([0xAA; 198]);
        assert_eq!(file.len(), 204);
        // COM: [204, 246)
        file.extend([0xFF, COM]);
        file.extend(40u16.to_be_bytes());
        file.extend([0xBB; 38]);
        assert_eq!(file.len(), 246);
        // APP11 #1: [246, 310)
        file.extend([0xFF, APP11]);
        file.extend(62u16.to_be_bytes());
        file.extend([0xCC; 60]);
        assert_eq!(file.len(), 310);
        // APP11 #2: [310, 360)
        file.extend([0xFF, APP11]);
        file.extend(48u16.to_be_bytes());
        file.extend([0xDD; 46]);
        assert_eq!(file.len(), 360);

        // Decoding segments: DQT (0, 1), SOF0 (16x16 4:2:0), Annex K DHTs, SOS.
        for (id, val) in [(0u8, 16u8), (1u8, 17u8)] {
            file.extend([0xFF, DQT, 0x00, 67, id]);
            file.extend([val; 64]);
        }
        file.extend([0xFF, SOF0, 0x00, 17, 8, 0, 16, 0, 16, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        for (tc_th, bits, vals) in [
            (0x00u8, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
            (0x01u8, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS[..]),
            (0x10u8, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
            (0x11u8, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS[..]),
        ] {
            let len = (2 + 1 + 16 + vals.len()) as u16;
            file.extend([0xFF, DHT]);
            file.extend(len.to_be_bytes());
            file.push(tc_th);
            file.extend_from_slice(bits);
            file.extend_from_slice(vals);
        }
        file.extend([0xFF, SOS, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]);
        let mut skel = file.clone();
        skel.extend([0xFF, 0xD9]);
        let skel_parsed = parse_jpeg(&skel).unwrap();
        let blocks = vec![[0i16; 64]; 6];
        let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&skel_parsed)).unwrap();
        file.extend(restuff_ecs(&enc.bytes, &[]));
        file.extend([0xFF, 0xD9]);
        file.extend([0xEE; 32]);

        let parsed = parse_jpeg(&file).unwrap();
        let mut segments = Vec::new();
        for s in &parsed.segments[1..] {
            if s.marker == 0xD9 {
                break;
            }
            let payload = has_public_payload(s.marker).then(|| file[s.offset + 4..s.offset + 2 + s.length].to_vec());
            segments.push(Segment { marker: s.marker, offset: s.offset, length: s.length, payload, colour: None });
        }
        let destuffed = jpeg_ref::entropy::destuff_ecs(&file[parsed.ecs_range.clone()]).unwrap();
        PublicHeader {
            file_len: file.len(),
            covered_len: None,
            boxes: Vec::new(),
            exclusions,
            segments,
            eoi: parsed.eoi_offset,
            n_destuffed: destuffed.bytes.len(),
        }
    }

    #[test]
    fn interior_and_manifest_exclusions_accept_and_reject() {
        let base = synthetic_header(vec![]);
        base.check().expect("unexcluded synthetic layout is valid");
        let dqt_off = base.segments.iter().find(|s| s.marker == DQT).unwrap().offset;
        let sof_off = base.segments.iter().find(|s| s.marker == SOF0).unwrap().offset;
        let dht_off = base.segments.iter().find(|s| s.marker == DHT).unwrap().offset;
        let sos_seg = base.segments.iter().find(|s| s.marker == SOS).unwrap().clone();
        let ecs = base.ecs();

        // --- Accepted layouts ---
        // 1. Single interior exclusion inside APP1 body [6, 204) (e.g., 131 B EXIF GPS slice).
        let h_gps = synthetic_header(vec![(40, 131)]);
        h_gps.check().expect("interior APP1 GPS exclusion must be accepted");
        // All 4 APP1 header bytes [2, 6) remain covered public bytes.
        let pub_offs: Vec<usize> = h_gps.public_bytes().into_iter().map(|(o, _)| o).collect();
        for hdr_byte in 2..6 {
            assert!(pub_offs.contains(&hdr_byte), "APP1 header byte {hdr_byte} must stay public");
        }

        // 2. Multiple disjoint interior exclusions in APP1 + interior exclusion in COM +
        //    contiguous multi-segment APP11 manifest exclusion + post-EOI trailing exclusion.
        synthetic_header(vec![
            (6, 12),        // starts right at APP1 body start (offset + 4)
            (25, 30),       // mid-APP1 interior exclusion
            (180, 24),      // ends right at APP1 end (204)
            (210, 20),      // strictly interior to COM body [208, 246)
            (246, 114),     // both APP11 manifest segments [246, 360)
            (base.eoi + 4, 15), // post-EOI trailing bytes
        ])
        .check()
        .expect("combined interior APP1/COM + APP11 manifest + trailing exclusions must pass");

        // 3. Single APP11 segment [246, 310) or interior payload of APP11 [250, 290).
        synthetic_header(vec![(246, 64)]).check().expect("single APP11 whole-segment exclusion must pass");
        synthetic_header(vec![(250, 40)]).check().expect("interior APP11 body exclusion must pass");

        // --- Rejected layouts ---
        // 1. Overlapping APP1 or COM marker/length header (whole-segment or partial header).
        for bad in [
            vec![(2, 202)],     // whole APP1 segment [2, 204) (header excluded on non-APP11)
            vec![(2, 4)],       // APP1 4-byte header only
            vec![(4, 50)],      // APP1 2-byte length field + partial body
            vec![(5, 20)],      // last byte of APP1 length field + partial body
            vec![(204, 42)],    // whole COM segment [204, 246) (header excluded on COM)
            vec![(206, 40)],    // COM 2-byte length field + body
        ] {
            let err = synthetic_header(bad.clone()).check().unwrap_err();
            assert!(err.contains("header"), "expected header rejection for {bad:?}, got: {err}");
        }

        // 2. Interior exclusion crossing from APP1 body into COM's marker+length header,
        //    or from COM body into APP11's marker+length header.
        for bad in [
            vec![(190, 16)], // [190, 206): crosses 204 into COM header
            vec![(190, 56)], // [190, 246): starts in APP1 body, swallows COM header+body
            vec![(220, 90)], // [220, 310): starts in COM body, swallows APP11 #1 header+body
        ] {
            let err = synthetic_header(bad.clone()).check().unwrap_err();
            assert!(err.contains("crosses segment boundary"), "unexpected error for {bad:?}: {err}");
        }

        // 3. APP11 header-overlapping exclusions that are partial-header, mid-segment ending,
        //    or span into a non-APP11 segment.
        for bad in [
            vec![(246, 30)],  // APP11 [246, 310) header excluded, ends mid-segment at 276
            vec![(246, 80)],  // spans APP11 #1 [246, 310) and stops mid-APP11 #2 at 326
            vec![(247, 63)],  // starts at second marker byte of APP11 #1
            vec![(248, 62)],  // starts at length field of APP11 #1 (marker covered, length excluded)
            vec![(249, 61)],  // starts at low byte of APP11 #1 length
        ] {
            assert!(
                synthetic_header(bad.clone()).check().is_err(),
                "malformed APP11 exclusion {bad:?} must be rejected"
            );
        }

        // 4. SOI-covering prefix exclusions: accepted iff starting at 0, covering only SOI +
        //    APPn/COM segments, and ending on an exact segment boundary.
        synthetic_header(vec![(0, 204)]).check().expect("SOI + APP1 prefix exclusion must pass");
        synthetic_header(vec![(0, 246), (246, 114)])
            .check()
            .expect("SOI + APP1 + COM prefix + APP11 manifest exclusions (Nikon pattern) must pass");
        synthetic_header(vec![(0, 360)])
            .check()
            .expect("SOI + APP1 + COM + APP11 prefix exclusion must pass");

        // 5. Multi-asset `covered_len`: accepted iff `covered_len == eoi + 2 <= file_len` and all
        //    exclusions stay within `0..covered_len`.
        let mut h_cov = synthetic_header(vec![(40, 131), (246, 114)]);
        h_cov.covered_len = Some(h_cov.eoi + 2);
        h_cov.check().expect("primary-part covered_len == eoi + 2 must pass");
        assert_eq!(h_cov.coverage().hashed_len, (h_cov.eoi + 2) - 131 - 114);

        let mut h_cov_bad_eoi = h_cov.clone();
        h_cov_bad_eoi.covered_len = Some(h_cov.eoi + 10);
        assert!(h_cov_bad_eoi.check().is_err(), "covered_len past EOI must be rejected");
        let mut h_cov_oob = h_cov.clone();
        h_cov_oob.covered_len = Some(h_cov.file_len + 1);
        assert!(h_cov_oob.check().is_err(), "covered_len > file_len must be rejected");
        let mut h_cov_trail_excl = synthetic_header(vec![(base.eoi + 4, 8)]);
        h_cov_trail_excl.covered_len = Some(base.eoi + 2);
        assert!(
            h_cov_trail_excl.check().is_err(),
            "exclusion beyond covered_len must be rejected"
        );

        // 6. Exclusions touching decoding/ECS/EOI (or malformed SOI prefixes) must be rejected.
        for bad in [
            vec![(0, 1)],                        // mid-SOI
            vec![(0, 2)],                        // bare SOI without APPn/COM boundary
            vec![(1, 203)],                      // starts at second byte of SOI
            vec![(0, 100)],                      // SOI prefix ending mid-APP1
            vec![(0, dqt_off + 69)],             // SOI prefix spanning into DQT
            vec![(0, sof_off + 19)],             // SOI prefix spanning through SOF0
            vec![(dqt_off, 69)],                 // whole DQT
            vec![(dqt_off + 6, 10)],             // interior of DQT body
            vec![(sof_off + 4, 5)],              // interior of SOF0 body
            vec![(dht_off + 4, 8)],              // interior of DHT body
            vec![(sos_seg.offset + 4, 4)],       // interior of SOS body
            vec![(ecs.start, 4)],                // start of ECS
            vec![(ecs.start + 1, 2)],            // interior of ECS
            vec![(base.eoi, 2)],                 // EOI marker
            vec![(base.eoi + 1, 4)],             // overlaps second byte of EOI
        ] {
            assert!(
                synthetic_header(bad.clone()).check().is_err(),
                "decoding/ECS/EOI or malformed SOI exclusion {bad:?} must be rejected"
            );
        }

        // 7. `c2pa.hash.boxes` tiling & boundary checks (`PublicHeader::boxes`).
        let eoi_end = base.eoi + 2;
        // 7a. Grouped Nikon Z 9 Ver.A5.0d pattern: `[SOI, APP1, COM]` + excluded `[APP11 #1..#2]` + `[DQT..EOI]`.
        let mut h_grouped = synthetic_header(vec![(246, 114)]);
        h_grouped.covered_len = Some(eoi_end);
        h_grouped.boxes = vec![(0, 246), (360, eoi_end - 360)];
        h_grouped.check().expect("grouped Nikon box-hash layout must be accepted");

        // 7b. Per-segment `c2patool` pattern with interior GPS exclusion inside APP1.
        let mut h_per_seg = synthetic_header(vec![(40, 60), (246, 114)]);
        h_per_seg.covered_len = Some(eoi_end);
        let mut per_boxes = vec![(0, 2), (2, 202), (204, 42)];
        for seg in &h_per_seg.segments {
            if seg.marker == APP11 {
                continue;
            }
            if seg.offset >= 360 {
                if seg.marker == SOS {
                    per_boxes.push((seg.offset, h_per_seg.eoi - seg.offset));
                } else {
                    per_boxes.push((seg.offset, seg.end() - seg.offset));
                }
            }
        }
        per_boxes.push((h_per_seg.eoi, 2));
        h_per_seg.boxes = per_boxes;
        h_per_seg.check().expect("per-segment box-hash layout must be accepted");

        // 7c. Negative box-hash layouts: reordered boxes, crossing segment boundary, splitting
        //     SOS from ECS, gap in tiling, overlapping boxes, or merging excluded APP11 into a box.
        for bad_boxes in [
            vec![(360, eoi_end - 360), (0, 246)],                  // reordered boxes
            vec![(0, 100), (100, 146), (360, eoi_end - 360)],      // crosses mid-APP1 at 100
            vec![(0, 246), (360, sos_seg.end() - 360), (sos_seg.end(), eoi_end - sos_seg.end())], // splits SOS from ECS
            vec![(0, 204), (360, eoi_end - 360)],                  // leaves COM [204, 246) as unexcluded gap
            vec![(0, 246), (204, 42), (360, eoi_end - 360)],       // overlapping [204, 246)
            vec![(0, eoi_end)],                                    // swallows excluded APP11 inside single box
            vec![(2, 244), (360, eoi_end - 360)],                  // omits required SOI [0, 2)
            vec![(0, 246), (360, base.eoi - 360)],                 // omits required EOI [eoi, eoi+2)
        ] {
            let mut h_bad = h_grouped.clone();
            h_bad.boxes = bad_boxes.clone();
            assert!(
                h_bad.check().is_err(),
                "malformed box-hash tiling {bad_boxes:?} must be rejected"
            );
        }
    }

    #[test]
    fn dri_header_acceptance_and_exclusion_rejections() {
        // Build a 32x16 4:2:0 JPEG (`2` MCUs) with `DRI` (`Ri = 1`, `1` RST0 marker in ECS).
        let mut file = vec![0xFF, 0xD8];
        file.extend([0xFF, 0xE1, 0x00, 16]);
        file.extend([0xAA; 14]);
        let dri_off = file.len();
        file.extend([0xFF, DRI, 0x00, 0x04, 0x00, 0x01]);
        for (id, val) in [(0u8, 16u8), (1u8, 17u8)] {
            file.extend([0xFF, DQT, 0x00, 67, id]);
            file.extend([val; 64]);
        }
        file.extend([0xFF, SOF0, 0x00, 17, 8, 0, 16, 0, 32, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        for (tc_th, bits, vals) in [
            (0x00u8, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
            (0x01u8, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS[..]),
            (0x10u8, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
            (0x11u8, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS[..]),
        ] {
            let len = (2 + 1 + 16 + vals.len()) as u16;
            file.extend([0xFF, DHT]);
            file.extend(len.to_be_bytes());
            file.push(tc_th);
            file.extend_from_slice(bits);
            file.extend_from_slice(vals);
        }
        file.extend([0xFF, SOS, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]);
        let mut skel = file.clone();
        skel.extend([0xFF, 0xD9]);
        let skel_parsed = parse_jpeg(&skel).unwrap();
        assert_eq!(skel_parsed.restart_interval, 1);
        let blocks = vec![[0i16; 64]; 2 * 6];
        let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&skel_parsed)).unwrap();
        assert_eq!(enc.restart_byte_offsets.len(), 1);
        file.extend(restuff_ecs(&enc.bytes, &enc.restart_byte_offsets));
        file.extend([0xFF, 0xD9]);

        let hdr = PublicHeader::from_file(&file, &[]).expect("DRI file accepted by PublicHeader::from_file");
        let params = hdr.check().expect("DRI header accepted by PublicHeader::check");
        assert_eq!(params.parsed.restart_interval, 1);

        // All 6 bytes of the DRI segment (`FF DD 00 04 00 01`) are covered public bytes.
        let pub_map: std::collections::HashMap<usize, u8> = hdr.public_bytes().into_iter().collect();
        assert_eq!(
            (0..6).map(|i| pub_map[&(dri_off + i)]).collect::<Vec<_>>(),
            vec![0xFF, DRI, 0x00, 0x04, 0x00, 0x01]
        );

        // Exclusions overlapping DRI (whole segment, payload only, or SOI prefix) must fail.
        for bad_excl in [vec![(dri_off, 6)], vec![(dri_off + 4, 2)], vec![(0, dri_off + 6)]] {
            let mut h = hdr.clone();
            h.exclusions = bad_excl.clone();
            assert!(h.check().is_err(), "exclusion {bad_excl:?} touching DRI must fail");
        }

        // Malformed DRI length (`length != 4`) or Missing payload must fail.
        let mut h_bad_len = hdr.clone();
        let dri_seg = h_bad_len.segments.iter_mut().find(|s| s.marker == DRI).unwrap();
        dri_seg.length = 6;
        dri_seg.payload = Some(vec![0, 1, 0, 0]);
        assert!(h_bad_len.check().is_err(), "DRI with length != 4 must fail");

        // ECS length too small for `n_destuffed + 2 * expected_restarts` must fail.
        let mut h_short_ecs = hdr.clone();
        h_short_ecs.n_destuffed = h_short_ecs.ecs().len() - 1;
        assert!(h_short_ecs.check().is_err(), "ECS without room for 2-byte RST0 must fail");

        // ECS length above `2 * n_destuffed + 2 * max_restarts` must fail (`2` MCUs, `Ri = 1`
        // => `expected_restarts = 1`, `max_restarts = 2`).
        let max_ecs = 2 * hdr.n_destuffed + 2 * 2;
        let mut h_max_ok = hdr.clone();
        h_max_ok.eoi = h_max_ok.sos_end() + max_ecs;
        h_max_ok.file_len = h_max_ok.eoi + 2;
        h_max_ok.check().expect("exact max_ecs_len must be accepted");

        let mut h_bloated = h_max_ok.clone();
        h_bloated.eoi += 1;
        h_bloated.file_len += 1;
        assert!(
            h_bloated.check().is_err(),
            "ECS exceeding 2 * n_destuffed + 2 * max_restarts must fail"
        );

        // Per-interval byte-aligned `n_destuffed` lower bound: `80x80` `4:4:4` (`100` MCUs,
        // `14` min bits/MCU -> `2` min bytes/MCU when `Ri = 1`) requires `n_destuffed >= 200`,
        // rejecting `175` (`8 * 175 == 1400 == 100 * 14` unaligned bits) and `199`.
        let mut h_444 = hdr.clone();
        let sof_seg = h_444.segments.iter_mut().find(|s| s.marker == SOF0).unwrap();
        let sof_p = sof_seg.payload.as_mut().unwrap();
        sof_p[1..3].copy_from_slice(&80u16.to_be_bytes());
        sof_p[3..5].copy_from_slice(&80u16.to_be_bytes());
        sof_p[7] = 0x11; // 4:4:4
        for bad_n in [175usize, 199] {
            let mut h_under = h_444.clone();
            h_under.n_destuffed = bad_n;
            h_under.eoi = h_under.sos_end() + bad_n + 2 * 99;
            h_under.file_len = h_under.eoi + 2;
            assert!(
                h_under.check().is_err(),
                "100-MCU 4:4:4 Ri=1 with n_destuffed={bad_n} < 200 must fail"
            );
        }
        h_444.n_destuffed = 200;
        h_444.eoi = h_444.sos_end() + 200 + 2 * 99;
        h_444.file_len = h_444.eoi + 2;
        h_444.check().expect("100-MCU 4:4:4 Ri=1 with n_destuffed=200 must pass");

        // Non-canonical `0xFF 0xFF 0xD0` fill bytes before `RST0` must be rejected by `from_file`.
        let ecs_range = hdr.ecs();
        let rst_pos = (ecs_range.start..ecs_range.end - 1)
            .find(|&i| file[i] == 0xFF && file[i + 1] == 0xD0)
            .expect("locate FF D0 in ECS");
        let mut fill_file = file[..rst_pos].to_vec();
        fill_file.push(0xFF);
        fill_file.extend_from_slice(&file[rst_pos..]);
        let fill_err = PublicHeader::from_file(&fill_file, &[])
            .expect_err("non-canonical FF FF D0 fill before RST0 must be rejected by from_file");
        assert!(fill_err.contains("fill"), "unexpected error: {fill_err}");
    }

    #[test]
    fn custom_dht_header_acceptance_rejections_and_canonical_output_headers() {
        use crate::crop::{CropRect, color_header};
        use crate::edit::Edit;

        let push_dht = |dst: &mut Vec<u8>, tc_th: u8, bits: &[u8; 16], vals: &[u8]| {
            let len = (2 + 1 + 16 + vals.len()) as u16;
            dst.extend([0xFF, DHT]);
            dst.extend(len.to_be_bytes());
            dst.push(tc_th);
            dst.extend_from_slice(bits);
            dst.extend_from_slice(vals);
        };

        // 1. Annex K header bytes remain byte-for-byte unchanged in `color_header` and
        //    `grayscale_header` whether packed in 4 split DHT segments or 1 bundled DHT segment.
        let base_4 = synthetic_header(vec![]);
        let params_4 = base_4.check().unwrap();
        assert_eq!(params_4.tables, ScanTables::annex_k());
        let region = CropRect { x: 0, y: 0, w: 16, h: 16 };
        let hdr_4 = color_header(&params_4, &region);
        assert_eq!(hdr_4, params_4.skeleton[..params_4.skeleton.len() - 2]);

        let mut bundled_file = vec![0xFF, 0xD8];
        for (id, val) in [(0u8, 16u8), (1u8, 17u8)] {
            bundled_file.extend([0xFF, DQT, 0x00, 67, id]);
            bundled_file.extend([val; 64]);
        }
        bundled_file.extend([0xFF, SOF0, 0x00, 17, 8, 0, 16, 0, 16, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        let mut bundled_dht_body = Vec::new();
        for (tc_th, bits, vals) in [
            (0x00u8, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
            (0x01u8, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS[..]),
            (0x10u8, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
            (0x11u8, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS[..]),
        ] {
            bundled_dht_body.push(tc_th);
            bundled_dht_body.extend_from_slice(bits);
            bundled_dht_body.extend_from_slice(vals);
        }
        bundled_file.extend([0xFF, DHT]);
        bundled_file.extend(((2 + bundled_dht_body.len()) as u16).to_be_bytes());
        bundled_file.extend_from_slice(&bundled_dht_body);
        bundled_file.extend([0xFF, SOS, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]);
        let mut b_skel = bundled_file.clone();
        b_skel.extend([0xFF, 0xD9]);
        let b_parsed = parse_jpeg(&b_skel).unwrap();
        let b_enc = encode_tokens(&vec![[0i16; 64]; 6], &EncodeTables::from_parsed(&b_parsed)).unwrap();
        bundled_file.extend(restuff_ecs(&b_enc.bytes, &[]));
        bundled_file.extend([0xFF, 0xD9]);
        let bundled_hdr = PublicHeader::from_file(&bundled_file, &[]).unwrap();
        let bundled_params = bundled_hdr.check().unwrap();
        assert_eq!(bundled_params.tables, ScanTables::annex_k());
        assert_eq!(
            color_header(&bundled_params, &region),
            bundled_params.skeleton[..bundled_params.skeleton.len() - 2]
        );

        // 2. Custom 4:4:4 header with 1-bit single-symbol chroma tables (`DC=[0], AC=[0x00]`) and
        //    sparse Y DC omitting category 11: accepted even at 10 bits/MCU (< Annex K's 14 bits/MCU),
        //    rejected when `n_destuffed` is below `ceil(10 * M / 8)`, and canonicalized to Annex K
        //    in `output_header` so edited blocks with category-11 DC diffs encode cleanly!
        let mut bits1 = [0u8; 16];
        bits1[0] = 1;
        let mut y_dc_bits = [0u8; 16];
        y_dc_bits[1] = 1; // sym 0 -> 2 bits (`min_bits_per_block(Y) = 2 + 4 = 6` bits)
        y_dc_bits[2] = 4;
        y_dc_bits[3] = 3;
        y_dc_bits[4] = 1;
        y_dc_bits[5] = 1;
        y_dc_bits[6] = 1;
        let y_dc_vals = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]; // omits category 11!

        let mut c1_file = vec![0xFF, 0xD8];
        for (id, val) in [(0u8, 8u8), (1u8, 8u8)] {
            c1_file.extend([0xFF, DQT, 0x00, 67, id]);
            c1_file.extend([val; 64]);
        }
        // 64x8 4:4:4 = 8 MCUs (`8 * 10 = 80` bits = 10 bytes < Annex K's `8 * 14 = 112` bits = 14 bytes!)
        c1_file.extend([0xFF, SOF0, 0x00, 17, 8, 0, 8, 0, 64, 3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
        push_dht(&mut c1_file, 0x00, &y_dc_bits, &y_dc_vals);
        push_dht(&mut c1_file, 0x10, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS);
        push_dht(&mut c1_file, 0x01, &bits1, &[0]);
        push_dht(&mut c1_file, 0x11, &bits1, &[0x00]);
        c1_file.extend([0xFF, SOS, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]);
        let mut c1_skel = c1_file.clone();
        c1_skel.extend([0xFF, 0xD9]);
        let c1_parsed = parse_jpeg(&c1_skel).unwrap();
        let c1_blocks = vec![[0i16; 64]; 8 * 3];
        let c1_enc = encode_tokens(&c1_blocks, &EncodeTables::from_parsed(&c1_parsed)).unwrap();
        assert_eq!(c1_enc.bytes.len(), 10);
        c1_file.extend(restuff_ecs(&c1_enc.bytes, &[]));
        c1_file.extend([0xFF, 0xD9]);

        let c1_hdr = PublicHeader::from_file(&c1_file, &[]).expect("1-bit custom DHT file accepted");
        let c1_params = c1_hdr.check().expect("1-bit custom DHT header accepted");
        assert_ne!(c1_params.tables, ScanTables::annex_k());

        let mut c1_too_short = c1_hdr.clone();
        c1_too_short.n_destuffed = 9; // 9 * 8 = 72 < 8 * 10 = 80
        assert!(
            c1_too_short.check().is_err(),
            "destuffed length below table-derived min_bits_per_mcu must be rejected"
        );

        // Edited color and grayscale outputs canonicalize custom DHT to Annex K so symbols omitted
        // in the source header (e.g., DC category 11 on Y and DC 1..=11 / AC nonzero on Cb, Cr)
        // encode and verify cleanly.
        let crop_plan = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 8 }).plan(&c1_params).unwrap();
        let mut pub_blocks = vec![[0i16; 64]; 2 * 3];
        pub_blocks[0][0] = 1500; // Y DC category 11 (omitted from source Y DC table!)
        pub_blocks[1][0] = -800; // Cb DC category 10 (omitted from source 1-bit Cb DC table!)
        pub_blocks[1][5] = 42;   // Cb nonzero AC (omitted from source 1-bit Cb AC table!)
        let edited_color = crop_plan.write_jpeg(&c1_params, &pub_blocks).expect("write canonical Annex K color JPEG");
        let edited_color_parsed = parse_jpeg(&edited_color).unwrap();
        assert!(edited_color_parsed.all_dht_annex_k_default());
        assert_eq!(crop_plan.published_from_file(&edited_color, &c1_params).unwrap(), pub_blocks);
        crop_plan.check_file(&edited_color, &c1_params, &pub_blocks).unwrap();

        let gray_plan = Edit::grayscale_crop(CropRect { x: 0, y: 0, w: 16, h: 8 }).plan(&c1_params).unwrap();
        let pub_gray = vec![pub_blocks[0], [0i16; 64]];
        let edited_gray = gray_plan.write_jpeg(&c1_params, &pub_gray).expect("write canonical Annex K grayscale JPEG");
        let edited_gray_parsed = parse_jpeg(&edited_gray).unwrap();
        assert!(edited_gray_parsed.all_dht_annex_k_default());
        assert_eq!(gray_plan.published_from_file(&edited_gray, &c1_params).unwrap(), pub_gray);
        gray_plan.check_file(&edited_gray, &c1_params, &pub_gray).unwrap();

        // 3. Adversarial DHT rejections in `PublicHeader::check()`:
        //    - duplicate symbol on an unreferenced `Th = 3` table;
        //    - non-baseline progressive AC symbol `0x10` (`EOB1`) or `0x0B` (`size = 11`);
        //    - DC symbol `12` (`> 11`);
        //    - ZRL-only AC table `[0xF0]`.
        let inject_extra_dht = |tc_th: u8, bits: &[u8; 16], vals: &[u8]| -> PublicHeader {
            let mut h = c1_hdr.clone();
            let sos_idx = h.segments.iter().position(|s| s.marker == SOS).unwrap();
            let off = h.segments[sos_idx].offset;
            let mut body = vec![tc_th];
            body.extend_from_slice(bits);
            body.extend_from_slice(vals);
            let seg_len = 2 + body.len();
            let delta = 2 + seg_len;
            h.segments.insert(
                sos_idx,
                Segment { marker: DHT, offset: off, length: seg_len, payload: Some(body), colour: None },
            );
            for s in &mut h.segments[sos_idx + 1..] {
                s.offset += delta;
            }
            h.eoi += delta;
            h.file_len += delta;
            h
        };

        let mut bits2 = [0u8; 16];
        bits2[1] = 2;
        assert!(
            inject_extra_dht(0x03, &bits2, &[5, 5]).check().is_err(),
            "duplicate HUFFVAL on unreferenced Th=3 must be rejected"
        );
        assert!(
            inject_extra_dht(0x03, &[0u8; 16], &[]).check().is_err(),
            "empty 0-symbol DHT on unreferenced Th=3 must be rejected"
        );
        assert!(
            inject_extra_dht(0x13, &bits1, &[0x10]).check().is_err(),
            "progressive EOB1 (0x10) AC symbol on unreferenced Th=3 must be rejected"
        );
        assert!(
            inject_extra_dht(0x13, &bits1, &[0x0B]).check().is_err(),
            "non-baseline AC size 11 (0x0B) on unreferenced Th=3 must be rejected"
        );
        assert!(
            inject_extra_dht(0x03, &bits1, &[12]).check().is_err(),
            "non-baseline DC category 12 on unreferenced Th=3 must be rejected"
        );
        assert!(
            inject_extra_dht(0x03, &bits1, &[0xFF]).check().is_err(),
            "out-of-range DC symbol 0xFF on unreferenced Th=3 must be rejected"
        );
        assert!(
            inject_extra_dht(0x13, &bits1, &[0xF0]).check().is_err(),
            "ZRL-only AC table on unreferenced Th=3 must be rejected"
        );
    }
}
