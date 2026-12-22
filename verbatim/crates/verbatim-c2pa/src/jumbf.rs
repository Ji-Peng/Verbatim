//! JPEG APP11 (JPEG XT) reassembly and JUMBF box parsing for C2PA manifest stores.
//!
//! Layout verified against real camera files (Google Pixel 10, Nikon Z 9, Truepic Lens):
//! - APP11 (`FF EB`) segments carrying `"JP"` (2 B), box instance number `En` (u16 BE),
//!   1-based packet sequence number `Z` (u32 BE), then box bytes. Packet 1 begins with the
//!   box header (`LBox` u32, `TBox` 4 B, plus optional `XLBox` u64 when `LBox == 1`);
//!   subsequent packets repeat that 8-byte (or 16-byte) header, which is stripped on
//!   reassembly.
//! - The C2PA manifest store is a `jumb` superbox with type UUID `63327061-0011-0010-8000-00aa00389b71`
//!   (label `"c2pa"`). Its child manifest superboxes (`c2ma` / `c2um`) appear in order; the
//!   active manifest is the last one.
//! - An assertion's hashed URI digest in the claim hashes the superbox's content bytes
//!   (`jumd` description box followed by its child content boxes, excluding the outer
//!   `jumb` superbox header).

use std::collections::BTreeMap;

use crate::claim::{
    ParsedBoxHash, ParsedClaim, PublicClaim, assertion_label_from_uri, is_actions_uri,
    is_decoding_box_name, is_top_boxes_hash_label, manifest_label_from_uri, marker_box_name,
    parse_actions_assertion, parse_boxes_assertion, parse_claim, parse_data_hash_part_assertion,
    parse_hard_binding, parse_multi_asset_assertion, unsupported_hash_label_reason,
};
use crate::cose::strip_cose_unprotected_extras;
use crate::error::C2paError;
use crate::verify::compute_asset_hash;

/// JUMBF type UUID for a C2PA Manifest Store (`c2pa`).
pub const UUID_MANIFEST_STORE: [u8; 16] = [
    0x63, 0x32, 0x70, 0x61, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// JUMBF type UUID for a C2PA Standard Manifest (`c2ma`).
pub const UUID_STANDARD_MANIFEST: [u8; 16] = [
    0x63, 0x32, 0x6D, 0x61, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// JUMBF type UUID for a C2PA Update Manifest (`c2um`).
pub const UUID_UPDATE_MANIFEST: [u8; 16] = [
    0x63, 0x32, 0x75, 0x6D, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// JUMBF type UUID for a C2PA Assertion Store (`c2as`).
pub const UUID_ASSERTION_STORE: [u8; 16] = [
    0x63, 0x32, 0x61, 0x73, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// JUMBF type UUID for a C2PA Claim (`c2cl`).
pub const UUID_CLAIM: [u8; 16] = [
    0x63, 0x32, 0x63, 0x6C, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// JUMBF type UUID for a C2PA Claim Signature (`c2cs`).
pub const UUID_SIGNATURE: [u8; 16] = [
    0x63, 0x32, 0x63, 0x73, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// JUMBF type UUID for a CBOR content superbox (`cbor`).
pub const UUID_CBOR: [u8; 16] = [
    0x63, 0x62, 0x6F, 0x72, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Parsed JUMBF description box (`jumd`).
#[derive(Clone, Debug)]
pub struct JumbfDescription {
    pub type_uuid: [u8; 16],
    pub toggles: u8,
    pub label: Option<String>,
}

/// A parsed ISO BMFF / JUMBF box slice.
#[derive(Clone, Copy, Debug)]
pub struct BoxSlice<'a> {
    pub box_type: [u8; 4],
    /// Content bytes after the 8-byte (or 16-byte) box header.
    pub body: &'a [u8],
}

/// Parse one box starting at `buf[0]`, returning `(box_slice, total_bytes_consumed)`.
pub fn parse_box(buf: &[u8]) -> Result<(BoxSlice<'_>, usize), C2paError> {
    if buf.len() < 8 {
        return Err(C2paError::InvalidJumbf(format!(
            "truncated box header ({} bytes)",
            buf.len()
        )));
    }
    let lbox = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    let box_type = [buf[4], buf[5], buf[6], buf[7]];
    let (total_len, hdr_len) = if lbox == 1 {
        if buf.len() < 16 {
            return Err(C2paError::InvalidJumbf("truncated XLBox header".into()));
        }
        let xl = u64::from_be_bytes(buf[8..16].try_into().unwrap());
        let xl = usize::try_from(xl)
            .map_err(|_| C2paError::InvalidJumbf("XLBox length overflows usize".into()))?;
        (xl, 16)
    } else if lbox == 0 {
        (buf.len(), 8)
    } else {
        (lbox, 8)
    };
    if total_len < hdr_len || total_len > buf.len() {
        return Err(C2paError::InvalidJumbf(format!(
            "box {:?} length {total_len} out of bounds (header {hdr_len}, available {})",
            String::from_utf8_lossy(&box_type),
            buf.len()
        )));
    }
    Ok((
        BoxSlice {
            box_type,
            body: &buf[hdr_len..total_len],
        },
        total_len,
    ))
}

/// Parse all sibling boxes in a contiguous byte slice.
pub fn parse_boxes(mut buf: &[u8]) -> Result<Vec<BoxSlice<'_>>, C2paError> {
    let mut out = Vec::new();
    while !buf.is_empty() {
        let (b, consumed) = parse_box(buf)?;
        out.push(b);
        buf = &buf[consumed..];
    }
    Ok(out)
}

/// Parse top-level boxes inside a reassembled JPEG XT `APP11` payload, ignoring trailing all-`0xFF`
/// or all-`0x00` reservation fill bytes after the declared `LBox` (used by fixed-reservation
/// camera writers such as Canon EOS R1).
fn parse_app11_top_boxes(mut buf: &[u8]) -> Result<Vec<BoxSlice<'_>>, C2paError> {
    let mut out = Vec::new();
    while !buf.is_empty() {
        if !out.is_empty() && (buf.iter().all(|&b| b == 0xFF) || buf.iter().all(|&b| b == 0x00)) {
            break;
        }
        let (b, consumed) = parse_box(buf)?;
        out.push(b);
        buf = &buf[consumed..];
    }
    Ok(out)
}

/// Verify that `primary` (`&jpeg[..primary_end]`) is a complete JPEG codestream starting at `SOI`
/// and ending cleanly at its `EOI` marker (`primary[primary_end - 2..primary_end] == [0xFF, 0xD9]`).
fn check_primary_jpeg_ends_at_eoi(primary: &[u8]) -> Result<(), C2paError> {
    if primary.len() < 4 || primary[0] != 0xFF || primary[1] != 0xD8 {
        return Err(C2paError::InvalidAssertion(
            "c2pa.hash.multi-asset primary part does not start with JPEG SOI".into(),
        ));
    }
    let mut pos = 2usize;
    let mut saw_sos = false;
    while pos < primary.len() {
        if primary[pos] != 0xFF {
            return Err(C2paError::InvalidAssertion(format!(
                "c2pa.hash.multi-asset primary part expected JPEG marker at offset {pos}, found 0x{:02X}",
                primary[pos]
            )));
        }
        while pos < primary.len() && primary[pos] == 0xFF {
            pos += 1;
        }
        if pos >= primary.len() {
            break;
        }
        let marker = primary[pos];
        pos += 1;
        if marker == 0x00 || marker == 0xD8 {
            return Err(C2paError::InvalidAssertion(format!(
                "c2pa.hash.multi-asset primary part has invalid marker 0xFF{marker:02X} at offset {}",
                pos - 2
            )));
        }
        if marker == 0xD9 {
            if !saw_sos {
                return Err(C2paError::InvalidAssertion(
                    "c2pa.hash.multi-asset primary part reached EOI before SOS".into(),
                ));
            }
            if pos != primary.len() {
                return Err(C2paError::InvalidAssertion(format!(
                    "c2pa.hash.multi-asset primary part EOI ends at {pos}, expected primary_end {}",
                    primary.len()
                )));
            }
            return Ok(());
        }
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if pos + 2 > primary.len() {
            return Err(C2paError::InvalidAssertion(
                "c2pa.hash.multi-asset primary part has truncated segment length".into(),
            ));
        }
        let seg_len = u16::from_be_bytes([primary[pos], primary[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > primary.len() {
            return Err(C2paError::InvalidAssertion(format!(
                "c2pa.hash.multi-asset primary part has invalid segment length {seg_len} at offset {pos}"
            )));
        }
        pos += seg_len;
        if marker == 0xDA {
            saw_sos = true;
            // Scan entropy-coded data up to the next non-stuffed, non-restart marker.
            let mut found_marker = None;
            let mut i = pos;
            while i < primary.len() {
                if primary[i] == 0xFF {
                    let ff_start = i;
                    let mut j = i + 1;
                    while j < primary.len() && primary[j] == 0xFF {
                        j += 1;
                    }
                    if j >= primary.len() {
                        break;
                    }
                    let next = primary[j];
                    if next == 0x00 || (0xD0..=0xD7).contains(&next) {
                        i = j + 1;
                        continue;
                    }
                    found_marker = Some(ff_start);
                    break;
                }
                i += 1;
            }
            pos = found_marker.ok_or_else(|| {
                C2paError::InvalidAssertion(
                    "c2pa.hash.multi-asset primary part is missing EOI after scan".into(),
                )
            })?;
        }
    }
    Err(C2paError::InvalidAssertion(
        "c2pa.hash.multi-asset primary part does not end at JPEG EOI".into(),
    ))
}

/// Parse a `jumb` superbox's content bytes (`jumd` description box followed by child boxes).
pub fn parse_superbox_body(body: &[u8]) -> Result<(JumbfDescription, Vec<BoxSlice<'_>>), C2paError> {
    let (desc_box, consumed) = parse_box(body)?;
    if desc_box.box_type != *b"jumd" {
        return Err(C2paError::InvalidJumbf(format!(
            "expected jumd box first in jumb superbox, found {:?}",
            String::from_utf8_lossy(&desc_box.box_type)
        )));
    }
    if desc_box.body.len() < 17 {
        return Err(C2paError::InvalidJumbf(format!(
            "jumd payload too short ({} bytes)",
            desc_box.body.len()
        )));
    }
    let type_uuid: [u8; 16] = desc_box.body[0..16].try_into().unwrap();
    let toggles = desc_box.body[16];
    let label = if (toggles & 0x02) != 0 {
        let rest = &desc_box.body[17..];
        let nul = rest
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| C2paError::InvalidJumbf("unterminated jumd label".into()))?;
        let s = std::str::from_utf8(&rest[..nul])
            .map_err(|_| C2paError::InvalidJumbf("non-UTF-8 jumd label".into()))?;
        Some(s.to_string())
    } else {
        None
    };
    let children = parse_boxes(&body[consumed..])?;
    Ok((
        JumbfDescription {
            type_uuid,
            toggles,
            label,
        },
        children,
    ))
}

/// Reassemble all JPEG XT (`APP11` / `"JP"`) boxes from a JPEG file's header segments.
pub fn extract_app11_boxes(jpeg: &[u8]) -> Result<Vec<Vec<u8>>, C2paError> {
    if jpeg.len() < 2 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return Err(C2paError::NotAJpeg);
    }

    // Group packets by (box_instance, box_type) in order of first appearance.
    let mut order: Vec<(u16, [u8; 4])> = Vec::new();
    let mut groups: BTreeMap<(u16, [u8; 4]), Vec<(u32, &[u8])>> = BTreeMap::new();

    let mut pos = 2usize;
    while pos < jpeg.len() {
        if jpeg[pos] != 0xFF {
            return Err(C2paError::InvalidJumbf(format!(
                "expected JPEG marker at offset {pos}, found 0x{:02X}",
                jpeg[pos]
            )));
        }
        while pos < jpeg.len() && jpeg[pos] == 0xFF {
            pos += 1;
        }
        if pos >= jpeg.len() {
            break;
        }
        let marker = jpeg[pos];
        pos += 1;

        // Stop at Start of Scan or End of Image.
        if marker == 0xDA || marker == 0xD9 {
            break;
        }
        // Standalone markers without a length field.
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }

        if pos + 2 > jpeg.len() {
            return Err(C2paError::InvalidJumbf(
                "truncated JPEG segment length".into(),
            ));
        }
        let seg_len = u16::from_be_bytes([jpeg[pos], jpeg[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > jpeg.len() {
            return Err(C2paError::InvalidJumbf(format!(
                "invalid JPEG segment length {seg_len} at offset {pos}"
            )));
        }
        let payload = &jpeg[pos + 2..pos + seg_len];
        pos += seg_len;

        if marker == 0xEB && payload.len() >= 16 && &payload[0..2] == b"JP" {
            let en = u16::from_be_bytes([payload[2], payload[3]]);
            let z = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let box_data = &payload[8..];
            let tbox: [u8; 4] = box_data[4..8].try_into().unwrap();
            let key = (en, tbox);
            if !groups.contains_key(&key) {
                order.push(key);
            }
            groups.entry(key).or_default().push((z, box_data));
        }
    }

    let mut out = Vec::with_capacity(order.len());
    for key in order {
        let mut pkts = groups.remove(&key).unwrap();
        pkts.sort_by_key(|(z, _)| *z);
        // Reject duplicate packet sequence numbers.
        for w in pkts.windows(2) {
            if w[0].0 == w[1].0 {
                return Err(C2paError::InvalidJumbf(format!(
                    "duplicate APP11 packet sequence number {}",
                    w[0].0
                )));
            }
        }
        let mut buf = Vec::new();
        for (idx, &(_, data)) in pkts.iter().enumerate() {
            if idx == 0 {
                buf.extend_from_slice(data);
            } else {
                // Subsequent packets repeat LBox/TBox (8 bytes), or LBox/TBox/XLBox (16 bytes) when LBox == 1.
                let lbox = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                let hdr = if lbox == 1 { 16 } else { 8 };
                if data.len() < hdr {
                    return Err(C2paError::InvalidJumbf(
                        "truncated APP11 continuation box header".into(),
                    ));
                }
                buf.extend_from_slice(&data[hdr..]);
            }
        }
        out.push(buf);
    }

    Ok(out)
}

/// Extract the single `cbor` box payload from a superbox's child list.
fn find_cbor_child(children: &[BoxSlice<'_>], context: &'static str) -> Result<Vec<u8>, C2paError> {
    children
        .iter()
        .find(|b| b.box_type == *b"cbor")
        .map(|b| b.body.to_vec())
        .ok_or(C2paError::MissingComponent(context))
}

/// Parse a hard-binding assertion superbox body (`jumd` + content boxes), returning
/// `(label, cbor_payload_bytes)`.
pub fn parse_assertion_superbox_content(
    superbox_body: &[u8],
) -> Result<(Option<String>, Vec<u8>), C2paError> {
    let (desc, children) = parse_superbox_body(superbox_body)?;
    let cbor = find_cbor_child(&children, "cbor box inside hard-binding assertion")?;
    Ok((desc.label, cbor))
}

/// One resolved `box-hash-map` entry mapped onto a physical JPEG buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedBoxEntry {
    pub names: Vec<String>,
    pub offset: usize,
    pub length: usize,
    pub excluded: bool,
    /// Sorted, disjoint absolute file byte exclusions `(start, length)` inside this box.
    pub exclusions: Vec<(usize, usize)>,
    pub expected_hash: Vec<u8>,
    pub computed_hash: Option<[u8; 32]>,
    pub is_primary: bool,
}

/// Complete segment-aligned resolution of a `c2pa.hash.boxes` assertion against a JPEG file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedJpegBoxes {
    /// Exclusive end offset `primary_eoi + 2` of the primary JPEG codestream.
    pub primary_end: usize,
    /// Non-excluded primary-JPEG box byte ranges `(start, length)` in strict file order.
    pub primary_boxes: Vec<(usize, usize)>,
    /// Expected 32-byte SHA-256 digests 1-to-1 with `primary_boxes`.
    pub primary_box_digests: Vec<[u8; 32]>,
    /// Sorted, disjoint primary-JPEG byte exclusions `(start, length)` (the `"C2PA"` manifest box
    /// plus any interior `APPn`/`COM` payload exclusions).
    pub primary_exclusions: Vec<(usize, usize)>,
    /// Every box entry in `c2pa.hash.boxes` (both primary and post-`EOI`), with resolved offsets
    /// and recomputed SHA-256 digests.
    pub entries: Vec<ResolvedBoxEntry>,
}

impl ResolvedJpegBoxes {
    /// Verify that every non-excluded box (both primary JPEG and any post-`EOI` MPF / trailing
    /// boxes) matches its SHA-256 digest in `c2pa.hash.boxes`. Returns the number of verified
    /// non-excluded boxes.
    pub fn verify_all_digests(&self) -> Result<usize, C2paError> {
        let mut verified = 0usize;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.excluded {
                continue;
            }
            let Some(actual) = e.computed_hash else {
                return Err(C2paError::InvalidAssertion(format!(
                    "c2pa.hash.boxes box[{idx}] missing computed digest"
                )));
            };
            if actual.as_slice() != e.expected_hash.as_slice() {
                let to_hex = |b: &[u8]| -> String { b.iter().map(|x| format!("{x:02x}")).collect() };
                return Err(C2paError::InvalidAssertion(format!(
                    "c2pa.hash.boxes box[{idx}] ({:?} at {}:{}) SHA-256 mismatch: computed {}, manifest has {}",
                    e.names,
                    e.offset,
                    e.length,
                    to_hex(&actual),
                    to_hex(&e.expected_hash)
                )));
            }
            verified += 1;
        }
        Ok(verified)
    }
}

/// Find the JPEG XT (`APP11` `"JP"`) box instance number `En` carrying the C2PA Manifest Store
/// in the primary JPEG header.
fn find_c2pa_app11_instance(jpeg: &[u8]) -> Option<u16> {
    if jpeg.len() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return None;
    }
    let mut order: Vec<(u16, [u8; 4])> = Vec::new();
    let mut groups: BTreeMap<(u16, [u8; 4]), Vec<(u32, &[u8])>> = BTreeMap::new();
    let mut pos = 2usize;
    while pos + 2 <= jpeg.len() && jpeg[pos] == 0xFF {
        while pos < jpeg.len() && jpeg[pos] == 0xFF {
            pos += 1;
        }
        if pos >= jpeg.len() {
            break;
        }
        let marker = jpeg[pos];
        pos += 1;
        if marker == 0xDA || marker == 0xD9 {
            break;
        }
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        if pos + 2 > jpeg.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([jpeg[pos], jpeg[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > jpeg.len() {
            break;
        }
        let payload = &jpeg[pos + 2..pos + seg_len];
        pos += seg_len;
        if marker == 0xEB && payload.len() >= 16 && &payload[0..2] == b"JP" {
            let en = u16::from_be_bytes([payload[2], payload[3]]);
            let z = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let box_data = &payload[8..];
            let tbox: [u8; 4] = box_data[4..8].try_into().unwrap();
            let key = (en, tbox);
            if !groups.contains_key(&key) {
                order.push(key);
            }
            groups.entry(key).or_default().push((z, box_data));
        }
    }
    for key in order {
        let mut pkts = groups.remove(&key)?;
        pkts.sort_by_key(|(z, _)| *z);
        let mut buf = Vec::new();
        for (idx, &(_, data)) in pkts.iter().enumerate() {
            if idx == 0 {
                buf.extend_from_slice(data);
            } else {
                let lbox = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                let hdr = if lbox == 1 { 16 } else { 8 };
                if data.len() < hdr {
                    break;
                }
                buf.extend_from_slice(&data[hdr..]);
            }
        }
        if let Ok(top) = parse_app11_top_boxes(&buf) {
            for b in top {
                if b.box_type == *b"jumb"
                    && let Ok((desc, _)) = parse_superbox_body(b.body)
                    && (desc.type_uuid == UUID_MANIFEST_STORE
                        || desc.label.as_deref() == Some("c2pa"))
                {
                    return Some(key.0);
                }
            }
        }
    }
    None
}

/// Scan one JPEG codestream starting at `jpeg[base_offset]`, returning its contiguous atomic
/// box units `(box_name, abs_start, abs_end)` and the exclusive end offset `eoi_end`.
fn scan_jpeg_codestream_units(
    jpeg: &[u8],
    base_offset: usize,
    c2pa_en: Option<u16>,
) -> Result<(Vec<(String, usize, usize)>, usize), C2paError> {
    let slice = jpeg.get(base_offset..).ok_or_else(|| {
        C2paError::InvalidAssertion(format!("JPEG offset {base_offset} out of bounds"))
    })?;
    if slice.len() < 4 || slice[0] != 0xFF || slice[1] != 0xD8 {
        return Err(C2paError::InvalidAssertion(format!(
            "expected JPEG SOI at offset {base_offset}"
        )));
    }
    let mut units: Vec<(String, usize, usize)> = Vec::new();
    units.push(("SOI".into(), base_offset, base_offset + 2));

    let mut pos = 2usize;
    while pos < slice.len() {
        let seg_start = pos;
        if slice[pos] != 0xFF {
            return Err(C2paError::InvalidAssertion(format!(
                "expected JPEG marker at offset {}, found 0x{:02X}",
                base_offset + pos,
                slice[pos]
            )));
        }
        while pos < slice.len() && slice[pos] == 0xFF {
            pos += 1;
        }
        if pos >= slice.len() {
            break;
        }
        let marker = slice[pos];
        pos += 1;
        if pos != seg_start + 2 {
            return Err(C2paError::InvalidAssertion(format!(
                "non-canonical 0xFF fill bytes before marker 0xFF{marker:02X} at offset {}",
                base_offset + seg_start
            )));
        }
        if marker == 0x00 || marker == 0xD8 || marker == 0xD9 {
            return Err(C2paError::InvalidAssertion(format!(
                "unexpected marker 0xFF{marker:02X} before SOS at offset {}",
                base_offset + seg_start
            )));
        }
        if pos + 2 > slice.len() {
            return Err(C2paError::InvalidAssertion(
                "truncated JPEG segment length".into(),
            ));
        }
        let seg_len = u16::from_be_bytes([slice[pos], slice[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > slice.len() {
            return Err(C2paError::InvalidAssertion(format!(
                "invalid JPEG segment length {seg_len} at offset {}",
                base_offset + seg_start
            )));
        }
        let payload = &slice[pos + 2..pos + seg_len];
        pos += seg_len;
        let abs_start = base_offset + seg_start;
        let abs_end = base_offset + pos;

        if marker == 0xDA {
            let mut found_marker = None;
            let mut i = pos;
            while i < slice.len() {
                if slice[i] == 0xFF {
                    let ff_start = i;
                    let mut j = i + 1;
                    while j < slice.len() && slice[j] == 0xFF {
                        j += 1;
                    }
                    if j >= slice.len() {
                        break;
                    }
                    let next = slice[j];
                    if next == 0x00 || (0xD0..=0xD7).contains(&next) {
                        i = j + 1;
                        continue;
                    }
                    found_marker = Some((ff_start, j, next));
                    break;
                }
                i += 1;
            }
            let (ff_start, m_pos, end_marker) = found_marker.ok_or_else(|| {
                C2paError::InvalidAssertion("missing EOI after SOS entropy data".into())
            })?;
            if end_marker != 0xD9 || m_pos != ff_start + 1 {
                return Err(C2paError::InvalidAssertion(format!(
                    "expected canonical EOI after SOS scan at offset {}, found 0xFF{end_marker:02X}",
                    base_offset + ff_start
                )));
            }
            let abs_eoi = base_offset + ff_start;
            units.push(("SOS".into(), abs_start, abs_eoi));
            units.push(("EOI".into(), abs_eoi, abs_eoi + 2));
            return Ok((units, abs_eoi + 2));
        }

        let is_c2pa_pkt = marker == 0xEB
            && payload.len() >= 16
            && &payload[0..2] == b"JP"
            && c2pa_en.is_some_and(|en| u16::from_be_bytes([payload[2], payload[3]]) == en);
        if is_c2pa_pkt {
            if let Some(last) = units.last_mut()
                && last.0 == "C2PA"
                && last.2 == abs_start
            {
                last.2 = abs_end;
            } else {
                units.push(("C2PA".into(), abs_start, abs_end));
            }
        } else {
            let name = marker_box_name(marker).ok_or_else(|| {
                C2paError::UnsupportedBinding(format!(
                    "unsupported JPEG marker 0xFF{marker:02X} at offset {abs_start}"
                ))
            })?;
            units.push((name, abs_start, abs_end));
        }
    }
    Err(C2paError::InvalidAssertion(
        "JPEG codestream ended before SOS/EOI".into(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn match_boxes_to_units(
    jpeg: &[u8],
    boxes: &[crate::claim::BoxHashEntry],
    start_box_idx: usize,
    units: &[(String, usize, usize)],
    is_primary: bool,
    out_entries: &mut Vec<ResolvedBoxEntry>,
    primary_boxes: &mut Vec<(usize, usize)>,
    primary_box_digests: &mut Vec<[u8; 32]>,
    primary_exclusions: &mut Vec<(usize, usize)>,
) -> Result<usize, C2paError> {
    let mut box_idx = start_box_idx;
    let mut unit_idx = 0usize;
    while unit_idx < units.len() {
        let entry = boxes.get(box_idx).ok_or_else(|| {
            C2paError::InvalidAssertion(format!(
                "c2pa.hash.boxes ends before covering JPEG segment {:?} at offset {}",
                units[unit_idx].0, units[unit_idx].1
            ))
        })?;
        let m = entry.names.len();
        if unit_idx + m > units.len() {
            return Err(C2paError::InvalidAssertion(format!(
                "c2pa.hash.boxes boxes[{box_idx}] ({:?}) extends beyond JPEG EOI",
                entry.names
            )));
        }
        for t in 0..m {
            if units[unit_idx + t].0 != entry.names[t] {
                return Err(C2paError::InvalidAssertion(format!(
                    "c2pa.hash.boxes boxes[{box_idx}] expected marker {:?} at offset {}, found {:?}",
                    entry.names[t],
                    units[unit_idx + t].1,
                    units[unit_idx + t].0
                )));
            }
        }
        let b_start = units[unit_idx].1;
        let b_end = units[unit_idx + m - 1].2;
        let b_len = b_end - b_start;

        if entry.excluded {
            if is_primary {
                primary_exclusions.push((b_start, b_len));
            }
            out_entries.push(ResolvedBoxEntry {
                names: entry.names.clone(),
                offset: b_start,
                length: b_len,
                excluded: true,
                exclusions: Vec::new(),
                expected_hash: entry.hash.clone(),
                computed_hash: None,
                is_primary,
            });
        } else {
            let mut abs_excls: Vec<(usize, usize)> = Vec::with_capacity(entry.exclusions.len());
            for ex in &entry.exclusions {
                let (base, pinned_u) = match ex.box_index {
                    Some(bi) => {
                        let u = &units[unit_idx + bi];
                        (u.1, Some(u))
                    }
                    None => (b_start, None),
                };
                let abs_s = base.checked_add(ex.start).ok_or_else(|| {
                    C2paError::InvalidAssertion("box exclusion offset overflows".into())
                })?;
                let abs_e = abs_s.checked_add(ex.length).ok_or_else(|| {
                    C2paError::InvalidAssertion("box exclusion end overflows".into())
                })?;
                if abs_e > b_end {
                    return Err(C2paError::InvalidAssertion(format!(
                        "c2pa.hash.boxes boxes[{box_idx}] exclusion {}+{} exceeds box end {b_end}",
                        ex.start, ex.length
                    )));
                }
                let target_u = match pinned_u {
                    Some(u) => u,
                    None => units[unit_idx..unit_idx + m]
                        .iter()
                        .find(|&&(_, us, ue)| us <= abs_s && abs_s < ue)
                        .ok_or_else(|| {
                            C2paError::InvalidAssertion("box exclusion outside box units".into())
                        })?,
                };
                if is_decoding_box_name(&target_u.0) || target_u.0 == "C2PA" {
                    return Err(C2paError::InvalidAssertion(format!(
                        "c2pa.hash.boxes boxes[{box_idx}] exclusion overlaps marker {:?}",
                        target_u.0
                    )));
                }
                if abs_s < target_u.1 + 4 || abs_e > target_u.2 {
                    return Err(C2paError::InvalidAssertion(format!(
                        "c2pa.hash.boxes boxes[{box_idx}] exclusion {abs_s}:{} overlaps segment header or crosses boundary of {:?} ({}..{})",
                        ex.length, target_u.0, target_u.1, target_u.2
                    )));
                }
                abs_excls.push((abs_s, ex.length));
            }
            abs_excls.sort_unstable();
            for w in abs_excls.windows(2) {
                if w[0].0 + w[0].1 > w[1].0 {
                    return Err(C2paError::InvalidAssertion(
                        "overlapping exclusions inside c2pa.hash.boxes entry".into(),
                    ));
                }
            }
            let rel_excls: Vec<(usize, usize)> = abs_excls
                .iter()
                .map(|&(s, l)| (s - b_start, l))
                .collect();
            let digest_vec = compute_asset_hash(&jpeg[b_start..b_end], &entry.alg, &rel_excls)?;
            let computed: [u8; 32] = digest_vec.as_slice().try_into().map_err(|_| {
                C2paError::InvalidAssertion("expected 32-byte sha256 box digest".into())
            })?;
            if is_primary {
                primary_boxes.push((b_start, b_len));
                let exp: [u8; 32] = entry.hash.as_slice().try_into().map_err(|_| {
                    C2paError::InvalidAssertion("expected 32-byte sha256 box digest".into())
                })?;
                primary_box_digests.push(exp);
                primary_exclusions.extend_from_slice(&abs_excls);
            }
            out_entries.push(ResolvedBoxEntry {
                names: entry.names.clone(),
                offset: b_start,
                length: b_len,
                excluded: false,
                exclusions: abs_excls,
                expected_hash: entry.hash.clone(),
                computed_hash: Some(computed),
                is_primary,
            });
        }

        unit_idx += m;
        box_idx += 1;
    }
    Ok(box_idx)
}

/// Resolve a `ParsedBoxHash` against a JPEG buffer, checking that `boxes` tiles the primary
/// JPEG `[0, primary_end)` in exact segment order with no gaps or overlaps (and matching any
/// post-`EOI` MPF preview JPEGs or `c2pa.after` tail), while recomputing every non-excluded
/// box's SHA-256 digest.
pub fn resolve_jpeg_boxes(
    jpeg: &[u8],
    parsed: &ParsedBoxHash,
) -> Result<ResolvedJpegBoxes, C2paError> {
    let c2pa_en = find_c2pa_app11_instance(jpeg).ok_or(C2paError::NoManifest)?;
    let (primary_units, primary_end) = scan_jpeg_codestream_units(jpeg, 0, Some(c2pa_en))?;

    let mut entries = Vec::with_capacity(parsed.boxes.len());
    let mut primary_boxes = Vec::new();
    let mut primary_box_digests = Vec::new();
    let mut primary_exclusions = Vec::new();

    let mut box_idx = match_boxes_to_units(
        jpeg,
        &parsed.boxes,
        0,
        &primary_units,
        true,
        &mut entries,
        &mut primary_boxes,
        &mut primary_box_digests,
        &mut primary_exclusions,
    )?;
    primary_exclusions.sort_unstable();

    let mut pos = primary_end;
    if box_idx == parsed.boxes.len() {
        if pos != jpeg.len() {
            return Err(C2paError::InvalidAssertion(format!(
                "JPEG has {} unaccounted trailing bytes after primary EOI {primary_end} not listed in c2pa.hash.boxes",
                jpeg.len() - pos
            )));
        }
    } else {
        while box_idx < parsed.boxes.len() {
            let entry = &parsed.boxes[box_idx];
            if entry.names.len() == 1 && entry.names[0] == "c2pa.after" {
                if box_idx + 1 != parsed.boxes.len() || pos >= jpeg.len() {
                    return Err(C2paError::InvalidAssertion(
                        "c2pa.hash.boxes \"c2pa.after\" has empty range or is not final".into(),
                    ));
                }
                let b_len = jpeg.len() - pos;
                let computed = if entry.excluded {
                    None
                } else {
                    let v = compute_asset_hash(&jpeg[pos..], &entry.alg, &[])?;
                    Some(v.as_slice().try_into().map_err(|_| {
                        C2paError::InvalidAssertion("expected 32-byte sha256 digest".into())
                    })?)
                };
                entries.push(ResolvedBoxEntry {
                    names: entry.names.clone(),
                    offset: pos,
                    length: b_len,
                    excluded: entry.excluded,
                    exclusions: Vec::new(),
                    expected_hash: entry.hash.clone(),
                    computed_hash: computed,
                    is_primary: false,
                });
                pos = jpeg.len();
                box_idx += 1;
            } else if entry.names.first().map(String::as_str) == Some("SOI") {
                while pos < jpeg.len() && jpeg[pos] == 0x00 {
                    pos += 1;
                }
                if pos >= jpeg.len() {
                    return Err(C2paError::InvalidAssertion(format!(
                        "c2pa.hash.boxes boxes[{box_idx}] expects secondary JPEG at EOF"
                    )));
                }
                let (sec_units, sec_end) = scan_jpeg_codestream_units(jpeg, pos, None)?;
                box_idx = match_boxes_to_units(
                    jpeg,
                    &parsed.boxes,
                    box_idx,
                    &sec_units,
                    false,
                    &mut entries,
                    &mut primary_boxes,
                    &mut primary_box_digests,
                    &mut primary_exclusions,
                )?;
                pos = sec_end;
            } else {
                return Err(C2paError::InvalidAssertion(format!(
                    "c2pa.hash.boxes post-EOI boxes[{box_idx}] ({:?}) must start a secondary JPEG (\"SOI\") or be \"c2pa.after\"",
                    entry.names
                )));
            }
        }
        if jpeg[pos..].iter().any(|&b| b != 0x00) {
            return Err(C2paError::InvalidAssertion(format!(
                "JPEG has {} unaccounted non-zero trailing bytes after c2pa.hash.boxes",
                jpeg.len() - pos
            )));
        }
    }

    Ok(ResolvedJpegBoxes {
        primary_end,
        primary_boxes,
        primary_box_digests,
        primary_exclusions,
        entries,
    })
}

/// Extract the active manifest's `PublicClaim` from a JPEG file's raw bytes.
///
/// Reassembles APP11/JUMBF segments, locates the C2PA manifest store (`c2pa`), selects the
/// active (last) manifest, and retains only the claim CBOR bytes, the COSE_Sign1 signature
/// bytes (with all unprotected header keys other than `x5chain` and `sigTst`/`sigTst2` stripped),
/// and the hard-binding assertion's superbox content bytes.
pub fn extract_public_claim(jpeg: &[u8]) -> Result<PublicClaim, C2paError> {
    let app11_boxes = extract_app11_boxes(jpeg)?;

    // Locate the C2PA manifest store superbox across all APP11 boxes.
    let mut store_children: Option<Vec<BoxSlice<'_>>> = None;
    // Keep the owning buffer alive while we borrow slices from it.
    let mut store_owner: Option<Vec<u8>> = None;

    for raw in app11_boxes {
        let Ok(top_boxes) = parse_app11_top_boxes(&raw) else {
            continue;
        };
        let mut found_idx = None;
        for (idx, b) in top_boxes.iter().enumerate() {
            if b.box_type != *b"jumb" {
                continue;
            }
            if let Ok((desc, _)) = parse_superbox_body(b.body)
                && (desc.type_uuid == UUID_MANIFEST_STORE || desc.label.as_deref() == Some("c2pa"))
            {
                found_idx = Some(idx);
                break;
            }
        }
        if found_idx.is_some() {
            store_owner = Some(raw);
            break;
        }
    }

    let Some(ref raw_store) = store_owner else {
        return Err(C2paError::NoManifest);
    };

    for b in parse_app11_top_boxes(raw_store)? {
        if b.box_type != *b"jumb" {
            continue;
        }
        let (desc, children) = parse_superbox_body(b.body)?;
        if desc.type_uuid == UUID_MANIFEST_STORE || desc.label.as_deref() == Some("c2pa") {
            store_children = Some(children);
            break;
        }
    }

    let store_children = store_children.ok_or(C2paError::NoManifest)?;

    // Find all manifest superboxes in the store; the active manifest is the last one.
    let mut manifests = Vec::new();
    for child in store_children {
        if child.box_type != *b"jumb" {
            continue;
        }
        let (desc, m_children) = parse_superbox_body(child.body)?;
        let is_manifest_uuid =
            desc.type_uuid == UUID_STANDARD_MANIFEST || desc.type_uuid == UUID_UPDATE_MANIFEST;
        let has_claim = m_children.iter().any(|c| {
            c.box_type == *b"jumb"
                && parse_superbox_body(c.body).is_ok_and(|(d, _)| {
                    d.type_uuid == UUID_CLAIM
                        || matches!(d.label.as_deref(), Some("c2pa.claim" | "c2pa.claim.v2"))
                })
        });
        if is_manifest_uuid || has_claim {
            manifests.push((desc, m_children));
        }
    }

    let (active_desc, active_children) = manifests
        .pop()
        .ok_or(C2paError::MissingComponent("active manifest in c2pa store"))?;

    let mut claim_cbor: Option<Vec<u8>> = None;
    let mut cose_sign1: Option<Vec<u8>> = None;
    let mut assertion_store_children: Option<Vec<BoxSlice<'_>>> = None;

    for child in active_children {
        if child.box_type != *b"jumb" {
            continue;
        }
        let (desc, sub) = parse_superbox_body(child.body)?;
        let lbl = desc.label.as_deref();
        if desc.type_uuid == UUID_CLAIM || matches!(lbl, Some("c2pa.claim" | "c2pa.claim.v2")) {
            claim_cbor = Some(find_cbor_child(&sub, "cbor box inside c2pa.claim")?);
        } else if desc.type_uuid == UUID_SIGNATURE || lbl == Some("c2pa.signature") {
            cose_sign1 = Some(find_cbor_child(&sub, "cbor box inside c2pa.signature")?);
        } else if desc.type_uuid == UUID_ASSERTION_STORE || lbl == Some("c2pa.assertions") {
            assertion_store_children = Some(sub);
        }
    }

    let claim_cbor = claim_cbor.ok_or(C2paError::MissingComponent("c2pa.claim / c2pa.claim.v2"))?;
    let raw_cose_sign1 = cose_sign1.ok_or(C2paError::MissingComponent("c2pa.signature"))?;
    let cose_sign1 = strip_cose_unprotected_extras(&raw_cose_sign1)?;
    let assertions =
        assertion_store_children.ok_or(C2paError::MissingComponent("c2pa.assertions"))?;

    // Scan assertion superboxes once, keeping only label -> body references so thumbnails and
    // non-binding assertions are never copied into `PublicClaim`.
    let mut named_assertions: Vec<(String, &[u8])> = Vec::new();
    let mut multi_asset_boxes: Vec<&[u8]> = Vec::new();
    let mut data_hash_boxes: Vec<&[u8]> = Vec::new();
    let mut box_hash_boxes: Vec<&[u8]> = Vec::new();
    let mut unsupported_reason: Option<String> = None;

    for a_box in assertions {
        if a_box.box_type != *b"jumb" {
            continue;
        }
        let (desc, _) = parse_superbox_body(a_box.body)?;
        let Some(lbl) = desc.label else {
            continue;
        };
        if lbl == "c2pa.hash.multi-asset" {
            multi_asset_boxes.push(a_box.body);
        } else if lbl == "c2pa.hash.data" {
            data_hash_boxes.push(a_box.body);
        } else if is_top_boxes_hash_label(&lbl) {
            box_hash_boxes.push(a_box.body);
        } else if unsupported_reason.is_none()
            && let Some(reason) = unsupported_hash_label_reason(&lbl)
        {
            unsupported_reason = Some(reason);
        }
        named_assertions.push((lbl, a_box.body));
    }

    let extract_referenced_actions = |parsed_claim: &ParsedClaim| -> Result<Vec<Vec<u8>>, C2paError> {
        if let Some(active_lbl) = active_desc.label.as_deref() {
            for a in &parsed_claim.created_assertions {
                if let Some(m) = manifest_label_from_uri(&a.url)
                    && m != active_lbl
                {
                    return Err(C2paError::InvalidClaim(format!(
                        "created_assertions URI {:?} references manifest {m:?}, active manifest is {active_lbl:?}",
                        a.url
                    )));
                }
            }
        }
        let mut out = Vec::new();
        for aref in parsed_claim.assertions.iter().filter(|a| is_actions_uri(&a.url)) {
            let lbl = assertion_label_from_uri(&aref.url).ok_or_else(|| {
                C2paError::InvalidClaim(format!("invalid actions URI {:?}", aref.url))
            })?;
            let matches: Vec<&[u8]> = named_assertions
                .iter()
                .filter(|(l, _)| l == lbl)
                .map(|(_, b)| *b)
                .collect();
            let body = match matches.as_slice() {
                [] => {
                    return Err(C2paError::MissingComponent(
                        "c2pa.actions assertion referenced by claim",
                    ));
                }
                [b] => *b,
                _ => {
                    return Err(C2paError::InvalidJumbf(format!(
                        "duplicate assertion label {lbl:?} in c2pa.assertions"
                    )));
                }
            };
            let _ = parse_actions_assertion(body)?;
            out.push(body.to_vec());
        }
        Ok(out)
    };

    if multi_asset_boxes.len() > 1 {
        return Err(C2paError::InvalidAssertion(
            "active manifest contains multiple c2pa.hash.multi-asset assertions".into(),
        ));
    }

    if let [ma_body] = multi_asset_boxes.as_slice() {
        let parsed_claim = parse_claim(&claim_cbor)?;
        let actions_bodies = extract_referenced_actions(&parsed_claim)?;
        let ma = parse_multi_asset_assertion(ma_body, &parsed_claim.default_alg)?;

        // Check part byte ranges against the physical JPEG buffer per C2PA 2.x multi-asset rules:
        // present parts must not be truncated, missing parts may only be trailing optional parts,
        // and no unaccounted trailing bytes may follow the last part.
        if jpeg.len() < ma.primary_end {
            return Err(C2paError::InvalidAssertion(format!(
                "JPEG length {} is shorter than c2pa.hash.multi-asset primary part length {}",
                jpeg.len(),
                ma.primary_end
            )));
        }
        let mut saw_absent_optional = false;
        for (idx, part) in ma.parts.iter().enumerate() {
            let end = part.byte_offset + part.length;
            if part.byte_offset < jpeg.len() {
                if saw_absent_optional {
                    return Err(C2paError::InvalidAssertion(format!(
                        "c2pa.hash.multi-asset parts[{idx}] is present after an omitted earlier optional part"
                    )));
                }
                if end > jpeg.len() {
                    return Err(C2paError::InvalidAssertion(format!(
                        "c2pa.hash.multi-asset parts[{idx}] ({}..{end}) is truncated at file end {}",
                        part.byte_offset,
                        jpeg.len()
                    )));
                }
            } else if part.optional {
                saw_absent_optional = true;
            } else {
                return Err(C2paError::InvalidAssertion(format!(
                    "c2pa.hash.multi-asset required parts[{idx}] ({}..{end}) is missing from file of length {}",
                    part.byte_offset,
                    jpeg.len()
                )));
            }
        }
        if !saw_absent_optional && jpeg.len() != ma.total_len {
            return Err(C2paError::InvalidAssertion(format!(
                "JPEG has {} trailing bytes beyond c2pa.hash.multi-asset total length {}",
                jpeg.len() - ma.total_len,
                ma.total_len
            )));
        }
        check_primary_jpeg_ends_at_eoi(&jpeg[..ma.primary_end])?;

        let primary = ma.primary();
        if let Some(uri_manifest) = manifest_label_from_uri(primary.hash_ref.url())
            && active_desc.label.as_deref() != Some(uri_manifest)
        {
            return Err(C2paError::InvalidAssertion(format!(
                "c2pa.hash.multi-asset primary hashAssertion URI references manifest {uri_manifest:?}, active manifest is {:?}",
                active_desc.label
            )));
        }

        let part_matches: Vec<&[u8]> = named_assertions
            .iter()
            .filter(|(l, _)| l == &primary.assertion_label)
            .map(|(_, b)| *b)
            .collect();
        let part_body = match part_matches.as_slice() {
            [] => {
                return Err(C2paError::MissingComponent(
                    "primary part c2pa.hash.data.part assertion",
                ));
            }
            [b] => *b,
            _ => {
                return Err(C2paError::InvalidJumbf(format!(
                    "duplicate assertion label {:?} in c2pa.assertions",
                    primary.assertion_label
                )));
            }
        };

        // Structurally validate the nested data-hash part assertion (algorithm, hash length,
        // sorted disjoint exclusions inside `0..primary_end`).
        let _ = parse_data_hash_part_assertion(
            part_body,
            &primary.assertion_label,
            ma.primary_end,
            &parsed_claim.default_alg,
        )?;

        return Ok(PublicClaim::new_multi_asset(
            claim_cbor,
            cose_sign1,
            ma_body.to_vec(),
            part_body.to_vec(),
        )
        .with_actions_assertions(actions_bodies));
    }

    if data_hash_boxes.len() > 1 {
        return Err(C2paError::InvalidAssertion(
            "active manifest contains multiple c2pa.hash.data assertions".into(),
        ));
    }
    if let [hd_body] = data_hash_boxes.as_slice() {
        let parsed_claim = parse_claim(&claim_cbor)?;
        let actions_bodies = extract_referenced_actions(&parsed_claim)?;
        let _ = parse_hard_binding(hd_body, &parsed_claim.default_alg)?;
        return Ok(
            PublicClaim::new(claim_cbor, cose_sign1, hd_body.to_vec())
                .with_actions_assertions(actions_bodies),
        );
    }

    if box_hash_boxes.len() > 1 {
        return Err(C2paError::InvalidAssertion(
            "active manifest contains multiple c2pa.hash.boxes assertions".into(),
        ));
    }
    if let [bh_body] = box_hash_boxes.as_slice() {
        let parsed_claim = parse_claim(&claim_cbor)?;
        let actions_bodies = extract_referenced_actions(&parsed_claim)?;
        let (_, parsed_boxes) = parse_boxes_assertion(bh_body, &parsed_claim.default_alg)?;
        let _ = resolve_jpeg_boxes(jpeg, &parsed_boxes)?;
        return Ok(
            PublicClaim::new(claim_cbor, cose_sign1, bh_body.to_vec())
                .with_actions_assertions(actions_bodies),
        );
    }

    if let Some(reason) = unsupported_reason {
        return Err(C2paError::UnsupportedBinding(reason));
    }

    Err(C2paError::MissingComponent("c2pa.hash.data assertion"))
}
