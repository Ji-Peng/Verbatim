//! The statement Verbatim's crop proof establishes, written as an ordinary program for a
//! general-purpose zkVM guest.
//!
//! Given a private baseline JPEG `file` and a public [`Statement`] (the C2PA-signed SHA-256
//! digest of the file's covered bytes, the excluded byte ranges, and an MCU-aligned crop
//! rectangle), [`crop`] checks
//!
//! 1. SHA-256 over every byte outside the exclusion ranges equals the signed digest;
//! 2. the decoding segments (DQT, SOF0, DHT, DRI, SOS) and the entropy-coded segment lie in
//!    covered bytes;
//! 3. the entropy-coded segment decodes (Huffman and amplitude decoding with restart markers)
//!    to quantized coefficient blocks, every block of the image;
//!
//! and returns the cropped file: the coefficient blocks of the crop written as a baseline JPEG
//! with the source's quantization tables, exactly as Verbatim's prover writes it
//! (`verbatim-jpeg`'s crop header and the canonical Huffman encoding, byte for byte).
//!
//! The SHA-256 implementation is a parameter ([`Hasher`]), so each zkVM guest plugs in its
//! precompile. Decoding uses a 9-bit lookahead table per Huffman table and a machine-word bit
//! buffer, so the guest's cycle count reflects an efficient decoder rather than a bit-serial
//! reference one. The crop blocks are re-encoded as they are decoded (the crop's raster order
//! is a subsequence of the source's), so no coefficient array of the whole image is kept.

#![no_std]

extern crate alloc;

mod annexk;

use alloc::vec::Vec;
use annexk::*;

/// Streaming SHA-256.
pub trait Hasher {
    fn new() -> Self;
    fn update(&mut self, data: &[u8]);
    fn finalize(self) -> [u8; 32];
}

/// Public inputs of the crop statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Statement {
    /// The signed SHA-256 digest of the original file's covered bytes.
    pub digest: [u8; 32],
    /// Excluded byte ranges `(start, length)`, ascending and disjoint.
    pub exclusions: Vec<(u32, u32)>,
    /// Crop rectangle `(x, y, w, h)` in pixels.
    pub crop: [u32; 4],
}

impl Statement {
    /// Fixed little-endian encoding: digest, crop, exclusion count, exclusions.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + 20 + 8 * self.exclusions.len());
        out.extend_from_slice(&self.digest);
        for v in self.crop {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&(self.exclusions.len() as u32).to_le_bytes());
        for &(s, l) in &self.exclusions {
            out.extend_from_slice(&s.to_le_bytes());
            out.extend_from_slice(&l.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, Error> {
        let word = |i: usize| -> Result<u32, Error> {
            b.get(i..i + 4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).ok_or(Error::Statement)
        };
        let digest: [u8; 32] = b.get(..32).ok_or(Error::Statement)?.try_into().map_err(|_| Error::Statement)?;
        let crop = [word(32)?, word(36)?, word(40)?, word(44)?];
        let n = word(48)? as usize;
        if b.len() != 52 + 8 * n {
            return Err(Error::Statement);
        }
        let exclusions = (0..n).map(|i| Ok((word(52 + 8 * i)?, word(56 + 8 * i)?))).collect::<Result<_, Error>>()?;
        Ok(Self { digest, exclusions, crop })
    }
}

/// Why a file does not satisfy the statement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Statement,
    Exclusions,
    DigestMismatch,
    Syntax,
    Unsupported,
    Table,
    Uncovered,
    Crop,
    Huffman,
    Restart,
    Truncated,
}

const SOF0: u8 = 0xC0;
const DHT: u8 = 0xC4;
const SOS: u8 = 0xDA;
const DQT: u8 = 0xDB;
const DRI: u8 = 0xDD;
const EOI: u8 = 0xD9;

/// SHA-256 over every byte of `file` outside the exclusion ranges.
pub fn covered_digest<H: Hasher>(file: &[u8], exclusions: &[(u32, u32)]) -> Result<[u8; 32], Error> {
    let mut h = H::new();
    let mut pos = 0usize;
    for &(s, l) in exclusions {
        let (s, e) = (s as usize, s as usize + l as usize);
        if s < pos || e > file.len() {
            return Err(Error::Exclusions);
        }
        h.update(&file[pos..s]);
        pos = e;
    }
    h.update(&file[pos..]);
    Ok(h.finalize())
}

/// Canonical Huffman table: a 9-bit lookahead table and the per-length code bounds of
/// ITU-T T.81 Figure F.16 for longer codes; also the encoder's symbol-to-code map.
struct Huff {
    /// `(length << 8) | symbol` for codes of at most `LOOKAHEAD` bits, indexed by the next
    /// `LOOKAHEAD` bits; 0 if the code is longer.
    fast: [u16; 1 << LOOKAHEAD],
    maxcode: [i32; 18],
    valoff: [i32; 17],
    vals: [u8; 256],
    /// `(code, length)` per symbol; length 0 for absent symbols.
    enc: [(u16, u8); 256],
}

const LOOKAHEAD: u32 = 9;

impl Huff {
    fn new(bits: &[u8; 16], vals_in: &[u8]) -> Result<Self, Error> {
        let mut t = Huff { fast: [0; 1 << LOOKAHEAD], maxcode: [-1; 18], valoff: [0; 17], vals: [0; 256], enc: [(0, 0); 256] };
        if vals_in.len() > 256 || bits.iter().map(|&b| b as usize).sum::<usize>() != vals_in.len() {
            return Err(Error::Table);
        }
        t.vals[..vals_in.len()].copy_from_slice(vals_in);
        let mut code = 0u32;
        let mut k = 0usize;
        for len in 1..=16usize {
            let n = bits[len - 1] as usize;
            if n > 0 {
                t.valoff[len] = k as i32 - code as i32;
                for _ in 0..n {
                    let sym = vals_in[k];
                    if t.enc[sym as usize].1 != 0 {
                        return Err(Error::Table);
                    }
                    t.enc[sym as usize] = (code as u16, len as u8);
                    if len as u32 <= LOOKAHEAD {
                        let shift = LOOKAHEAD - len as u32;
                        let base = (code << shift) as usize;
                        for j in 0..(1usize << shift) {
                            t.fast[base + j] = ((len as u16) << 8) | sym as u16;
                        }
                    }
                    code += 1;
                    k += 1;
                }
                // The all-ones code is reserved (T.81 Annex C).
                if code >= (1 << len) {
                    return Err(Error::Table);
                }
                t.maxcode[len] = code as i32 - 1;
            }
            code <<= 1;
        }
        t.maxcode[17] = i32::MAX;
        Ok(t)
    }
}

/// Bit reader over an entropy-coded segment with byte destuffing. When it reaches a marker it
/// feeds zero bits and counts them, so a decode that consumes them is detected afterwards.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: usize,
    nbits: u32,
    fake: u32,
}

const WORD: u32 = usize::BITS;

impl<'a> Reader<'a> {
    #[inline(always)]
    fn refill(&mut self) {
        while self.nbits <= WORD - 8 {
            let mut byte = 0usize;
            if self.fake == 0 {
                let b = self.data.get(self.pos).copied().unwrap_or(0xFF);
                if b != 0xFF {
                    self.pos += 1;
                    byte = b as usize;
                } else if self.data.get(self.pos + 1) == Some(&0x00) {
                    self.pos += 2;
                    byte = 0xFF;
                } else {
                    self.fake = 8;
                }
            } else {
                self.fake += 8;
            }
            self.acc |= byte << (WORD - 8 - self.nbits);
            self.nbits += 8;
        }
    }

    #[inline(always)]
    fn ensure(&mut self, n: u32) {
        if self.nbits < n {
            self.refill();
        }
    }

    #[inline(always)]
    fn peek(&self, n: u32) -> usize {
        self.acc >> (WORD - n)
    }

    #[inline(always)]
    fn consume(&mut self, n: u32) {
        self.acc <<= n;
        self.nbits -= n;
    }

    /// Read `n <= 16` bits; the caller has ensured them.
    #[inline(always)]
    fn bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek(n) as u32;
        self.consume(n);
        v
    }

    #[inline(always)]
    fn decode(&mut self, t: &Huff) -> Result<u8, Error> {
        self.ensure(16);
        let e = t.fast[self.peek(LOOKAHEAD)];
        if e != 0 {
            self.consume((e >> 8) as u32);
            return Ok(e as u8);
        }
        let mut len = LOOKAHEAD as usize + 1;
        let mut code = self.peek(len as u32) as i32;
        while code > t.maxcode[len] {
            len += 1;
            if len > 16 {
                return Err(Error::Huffman);
            }
            code = self.peek(len as u32) as i32;
        }
        self.consume(len as u32);
        Ok(t.vals[(code + t.valoff[len]) as usize])
    }

    /// True if the decoder consumed bits past the end of the segment.
    fn overran(&self) -> bool {
        self.nbits < self.fake
    }

    /// Skip the padding of the current interval and return the offset of the marker ending it.
    fn finish_interval(&mut self) -> Result<usize, Error> {
        self.refill();
        if self.fake == 0 || self.nbits - self.fake >= 8 {
            return Err(Error::Restart);
        }
        Ok(self.pos)
    }

    fn restart_at(&mut self, pos: usize) {
        self.pos = pos;
        self.acc = 0;
        self.nbits = 0;
        self.fake = 0;
    }
}

#[inline(always)]
fn extend(v: u32, s: u32) -> i32 {
    if s == 0 {
        0
    } else if v < (1 << (s - 1)) {
        v as i32 - (1 << s) + 1
    } else {
        v as i32
    }
}

/// Bit writer producing a stuffed entropy-coded segment.
struct Writer {
    out: Vec<u8>,
    acc: u32,
    nbits: u32,
}

impl Writer {
    /// Append `n <= 16` bits.
    #[inline(always)]
    fn put(&mut self, v: u32, n: u32) {
        self.acc = (self.acc << n) | (v & ((1u32 << n) - 1));
        self.nbits += n;
        while self.nbits >= 8 {
            self.nbits -= 8;
            let b = (self.acc >> self.nbits) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0);
            }
        }
    }

    fn pad(&mut self) {
        if self.nbits > 0 {
            let n = 8 - self.nbits;
            self.put((1 << n) - 1, n);
        }
    }
}

#[inline(always)]
fn amplitude(v: i32) -> (u32, u32) {
    let a = v.unsigned_abs();
    let size = 32 - a.leading_zeros();
    let bits = if v < 0 { (v - 1) as u32 } else { v as u32 };
    (size, bits & ((1u32 << size) - 1))
}

struct Component {
    id: u8,
    h: usize,
    v: usize,
}

/// Check the statement on `file` and return the cropped JPEG.
pub fn crop<H: Hasher>(file: &[u8], st: &Statement) -> Result<Vec<u8>, Error> {
    // 1. Hash the covered bytes.
    if covered_digest::<H>(file, &st.exclusions)? != st.digest {
        return Err(Error::DigestMismatch);
    }
    let covered = |s: usize, e: usize| st.exclusions.iter().all(|&(xs, xl)| e <= xs as usize || xs as usize + xl as usize <= s);

    // 2. Walk the marker segments up to the scan.
    let be16 = |p: usize| -> Result<usize, Error> {
        Ok(((*file.get(p).ok_or(Error::Syntax)? as usize) << 8) | *file.get(p + 1).ok_or(Error::Syntax)? as usize)
    };
    if file.len() < 4 || file[0] != 0xFF || file[1] != 0xD8 {
        return Err(Error::Syntax);
    }
    let mut kept: Vec<(u8, usize, usize)> = Vec::new();
    let mut dc_tabs: [Option<(usize, usize)>; 4] = [None; 4];
    let mut ac_tabs: [Option<(usize, usize)>; 4] = [None; 4];
    let mut n_tables = 0usize;
    let mut comps: Vec<Component> = Vec::new();
    let (mut width, mut height) = (0usize, 0usize);
    let mut restart = 0usize;
    let mut scan: Vec<(usize, usize, usize)> = Vec::new();
    let mut pos = 2usize;
    let ecs_start;
    loop {
        if file.get(pos) != Some(&0xFF) {
            return Err(Error::Syntax);
        }
        let marker = *file.get(pos + 1).ok_or(Error::Syntax)?;
        let len = be16(pos + 2)?;
        let end = pos + 2 + len;
        if len < 2 || end > file.len() {
            return Err(Error::Syntax);
        }
        let payload = &file[pos + 4..end];
        match marker {
            DQT | SOF0 | DHT | DRI | SOS => {
                if !covered(pos, end) {
                    return Err(Error::Uncovered);
                }
            }
            0xE0..=0xEF | 0xFE => {}
            0xC1..=0xCF => return Err(Error::Unsupported),
            _ => return Err(Error::Syntax),
        }
        match marker {
            DQT => {
                let mut p = 0;
                while p < payload.len() {
                    if payload[p] >> 4 != 0 || payload[p] & 0x0F > 3 || p + 65 > payload.len() {
                        return Err(Error::Table);
                    }
                    if payload[p + 1..p + 65].contains(&0) {
                        return Err(Error::Table);
                    }
                    p += 65;
                }
            }
            SOF0 => {
                if !comps.is_empty() || payload.len() != 15 || payload[0] != 8 || payload[5] != 3 {
                    return Err(Error::Unsupported);
                }
                height = (payload[1] as usize) << 8 | payload[2] as usize;
                width = (payload[3] as usize) << 8 | payload[4] as usize;
                for c in 0..3 {
                    let (id, hv) = (payload[6 + 3 * c], payload[7 + 3 * c]);
                    let (h, v) = ((hv >> 4) as usize, (hv & 15) as usize);
                    if !(1..=2).contains(&h) || !(1..=2).contains(&v) || payload[8 + 3 * c] > 3 {
                        return Err(Error::Unsupported);
                    }
                    if comps.iter().any(|x| x.id == id) {
                        return Err(Error::Syntax);
                    }
                    comps.push(Component { id, h, v });
                }
                if width == 0 || height == 0 {
                    return Err(Error::Unsupported);
                }
            }
            DHT => {
                let mut p = 0;
                while p < payload.len() {
                    let tc_th = payload[p];
                    if p + 17 > payload.len() || tc_th >> 4 > 1 || tc_th & 15 > 3 {
                        return Err(Error::Table);
                    }
                    let n: usize = payload[p + 1..p + 17].iter().map(|&b| b as usize).sum();
                    let start = pos + 4 + p;
                    if p + 17 + n > payload.len() {
                        return Err(Error::Table);
                    }
                    let slot = if tc_th >> 4 == 0 { &mut dc_tabs } else { &mut ac_tabs };
                    slot[(tc_th & 15) as usize] = Some((start, 17 + n));
                    n_tables += 1;
                    p += 17 + n;
                }
            }
            DRI => {
                if payload.len() != 2 {
                    return Err(Error::Syntax);
                }
                restart = (payload[0] as usize) << 8 | payload[1] as usize;
            }
            SOS => {
                let ns = *payload.first().ok_or(Error::Syntax)? as usize;
                if comps.is_empty() || ns != 3 || payload.len() != 1 + 2 * ns + 3 {
                    return Err(Error::Unsupported);
                }
                for j in 0..ns {
                    let id = payload[1 + 2 * j];
                    let sel = payload[2 + 2 * j];
                    let ci = comps.iter().position(|c| c.id == id).ok_or(Error::Syntax)?;
                    if scan.iter().any(|s| s.0 == ci) || sel >> 4 > 3 || sel & 15 > 3 {
                        return Err(Error::Syntax);
                    }
                    scan.push((ci, (sel >> 4) as usize, (sel & 15) as usize));
                }
                if payload[1 + 2 * ns..] != [0, 63, 0] {
                    return Err(Error::Unsupported);
                }
            }
            _ => {}
        }
        if matches!(marker, DQT | SOF0 | DHT | SOS) {
            kept.push((marker, pos, end));
        }
        pos = end;
        if marker == SOS {
            ecs_start = end;
            break;
        }
    }

    // Huffman tables of the scan, per scan component.
    let table = |t: Option<(usize, usize)>| -> Result<Huff, Error> {
        let (s, l) = t.ok_or(Error::Table)?;
        let bits: &[u8; 16] = file[s + 1..s + 17].try_into().map_err(|_| Error::Table)?;
        Huff::new(bits, &file[s + 17..s + l])
    };
    let mut dec_dc: Vec<Huff> = Vec::new();
    let mut dec_ac: Vec<Huff> = Vec::new();
    for &(_, td, ta) in &scan {
        dec_dc.push(table(dc_tabs[td])?);
        dec_ac.push(table(ac_tabs[ta])?);
    }
    let is_annex = |t: Option<(usize, usize)>, bits: &[u8; 16], vals: &[u8]| {
        t.is_some_and(|(s, l)| file[s + 1..s + 17] == bits[..] && file[s + 17..s + l] == *vals)
    };
    let pure_annex_k = n_tables == 4
        && is_annex(dc_tabs[0], &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS)
        && is_annex(dc_tabs[1], &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS)
        && is_annex(ac_tabs[0], &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS)
        && is_annex(ac_tabs[1], &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS)
        && scan.iter().enumerate().all(|(i, &(ci, td, ta))| ci == i && (td, ta) == if i == 0 { (0, 0) } else { (1, 1) });

    // 3. Geometry and the crop rectangle on the MCU grid.
    let hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
    let vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
    let (mcu_w, mcu_h) = (8 * hmax, 8 * vmax);
    let (mcu_cols, mcu_rows) = (width.div_ceil(mcu_w), height.div_ceil(mcu_h));
    let [cx, cy, cw, ch] = st.crop.map(|v| v as usize);
    let aligned = |o: usize, l: usize, unit: usize, full: usize| o % unit == 0 && (l % unit == 0 || o + l == full);
    if cw == 0 || ch == 0 || cx + cw > width || cy + ch > height || !aligned(cx, cw, mcu_w, width) || !aligned(cy, ch, mcu_h, height) {
        return Err(Error::Crop);
    }
    let (mx0, my0) = (cx / mcu_w, cy / mcu_h);
    let (mx1, my1) = (mx0 + cw.div_ceil(mcu_w), my0 + ch.div_ceil(mcu_h));

    // Blocks of one MCU in scan order: (scan component index).
    let mut plan: Vec<usize> = Vec::new();
    for (j, &(ci, _, _)) in scan.iter().enumerate() {
        for _ in 0..comps[ci].h * comps[ci].v {
            plan.push(j);
        }
    }

    // 4. Output header (verbatim-jpeg's colour crop header).
    let mut out = Vec::with_capacity(file.len() / 2);
    out.extend_from_slice(&[0xFF, 0xD8]);
    for &(marker, s, e) in &kept {
        if marker == DHT && !pure_annex_k {
            continue;
        }
        if marker == SOS && !pure_annex_k {
            for (tc_th, bits, vals) in [
                (0x00u8, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
                (0x01u8, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS[..]),
                (0x10u8, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
                (0x11u8, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS[..]),
            ] {
                let len = (2 + 1 + 16 + vals.len()) as u16;
                out.extend_from_slice(&[0xFF, DHT]);
                out.extend_from_slice(&len.to_be_bytes());
                out.push(tc_th);
                out.extend_from_slice(bits);
                out.extend_from_slice(vals);
            }
            out.extend_from_slice(&[0xFF, SOS, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]);
            continue;
        }
        let at = out.len();
        out.extend_from_slice(&file[s..e]);
        let seg = &mut out[at..];
        if marker == SOF0 {
            seg[5..7].copy_from_slice(&(ch as u16).to_be_bytes());
            seg[7..9].copy_from_slice(&(cw as u16).to_be_bytes());
            seg[10] = 1;
            seg[13] = 2;
            seg[16] = 3;
        } else if marker == SOS {
            seg[5] = 1;
            seg[7] = 2;
            seg[9] = 3;
        }
    }
    // The output scan's encoders: Annex K luminance for the first scan component, chrominance
    // for the others (the source's own tables when they are exactly these).
    let enc_dc = [Huff::new(&ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS)?, Huff::new(&ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS)?];
    let enc_ac = [Huff::new(&ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS)?, Huff::new(&ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS)?];

    // 5. Decode every block; re-encode the crop's blocks.
    let mut rd = Reader { data: file, pos: ecs_start, acc: 0, nbits: 0, fake: 0 };
    let mut wr = Writer { out, acc: 0, nbits: 0 };
    let mut pred = [0i32; 3];
    let mut opred = [0i32; 3];
    let mut coef = [0i32; 64];
    let mut rst = 0usize;
    for my in 0..mcu_rows {
        let row_in = my >= my0 && my < my1;
        for mx in 0..mcu_cols {
            let m = my * mcu_cols + mx;
            if restart > 0 && m > 0 && m % restart == 0 {
                let at = rd.finish_interval()?;
                if file.get(at) != Some(&0xFF) || file.get(at + 1) != Some(&(0xD0 + (rst % 8) as u8)) {
                    return Err(Error::Restart);
                }
                rst += 1;
                rd.restart_at(at + 2);
                pred = [0; 3];
            }
            let keep = row_in && mx >= mx0 && mx < mx1;
            for &j in &plan {
                // DC.
                let s = rd.decode(&dec_dc[j])? as u32;
                if s > 11 {
                    return Err(Error::Huffman);
                }
                rd.ensure(s);
                pred[j] += extend(rd.bits(s), s);
                // AC.
                let ac = &dec_ac[j];
                let mut k = 1usize;
                if keep {
                    coef = [0; 64];
                    coef[0] = pred[j];
                }
                while k < 64 {
                    let rs = rd.decode(ac)? as u32;
                    let (r, s) = ((rs >> 4) as usize, rs & 15);
                    if s == 0 {
                        if r == 15 {
                            k += 16;
                            if k > 64 {
                                return Err(Error::Huffman);
                            }
                            continue;
                        }
                        if r != 0 {
                            return Err(Error::Huffman);
                        }
                        break;
                    }
                    if s > 10 {
                        return Err(Error::Huffman);
                    }
                    k += r;
                    if k >= 64 {
                        return Err(Error::Huffman);
                    }
                    rd.ensure(s);
                    let v = extend(rd.bits(s), s);
                    if keep {
                        coef[k] = v;
                    }
                    k += 1;
                }
                if keep {
                    let t = (j != 0) as usize;
                    let (s, b) = amplitude(coef[0] - opred[j]);
                    opred[j] = coef[0];
                    let (c, l) = enc_dc[t].enc[s as usize];
                    wr.put(c as u32, l as u32);
                    wr.put(b, s);
                    let mut run = 0u32;
                    for &v in &coef[1..] {
                        if v == 0 {
                            run += 1;
                            continue;
                        }
                        while run >= 16 {
                            let (c, l) = enc_ac[t].enc[0xF0];
                            wr.put(c as u32, l as u32);
                            run -= 16;
                        }
                        let (s, b) = amplitude(v);
                        let (c, l) = enc_ac[t].enc[((run << 4) | s) as usize];
                        if l == 0 {
                            return Err(Error::Table);
                        }
                        wr.put(c as u32, l as u32);
                        wr.put(b, s);
                        run = 0;
                    }
                    if run > 0 {
                        let (c, l) = enc_ac[t].enc[0x00];
                        wr.put(c as u32, l as u32);
                    }
                }
            }
            if rd.overran() {
                return Err(Error::Truncated);
            }
        }
    }
    let at = rd.finish_interval()?;
    if file.get(at) != Some(&0xFF) || file.get(at + 1) != Some(&EOI) || !covered(ecs_start, at + 2) {
        return Err(Error::Syntax);
    }
    wr.pad();
    let mut out = wr.out;
    out.extend_from_slice(&[0xFF, EOI]);
    Ok(out)
}
