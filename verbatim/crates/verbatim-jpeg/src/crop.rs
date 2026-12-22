//! The crop edit: an MCU-aligned rectangle, the cropped baseline JPEG written from the public
//! coefficients (as `jpegtran -crop` would: same tables, same sampling, coefficients copied),
//! and the verifier's check that a published file decodes to those coefficients.

use jpeg_ref::parse::{
    ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
    ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
    ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS,
};
use serde::{Deserialize, Serialize};

use crate::circuit::McuRect;
use crate::edit::Edit;
use crate::layout::{APP0, APP14, DHT, DQT, DRI, DecodeParams, SOF0, SOS};

/// A crop rectangle in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CropRect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

impl CropRect {
    /// Parse `x,y,w,h`.
    pub fn parse(s: &str) -> Result<Self, String> {
        let v: Vec<usize> =
            s.split(',').map(|p| p.trim().parse().map_err(|_| format!("bad crop value {p}"))).collect::<Result<_, _>>()?;
        match v[..] {
            [x, y, w, h] => Ok(Self { x, y, w, h }),
            _ => Err("crop is x,y,w,h".into()),
        }
    }

    /// The MCUs of an MCU-aligned crop: the origin on the MCU grid, the size a whole number of
    /// MCUs or reaching the right (bottom) edge of the image.
    pub fn mcus(&self, p: &DecodeParams) -> Result<McuRect, String> {
        if self.w == 0
            || self.h == 0
            || self.x.checked_add(self.w).is_none_or(|e| e > p.width)
            || self.y.checked_add(self.h).is_none_or(|e| e > p.height)
        {
            return Err(format!("crop {self:?} is empty or leaves the {}x{} image", p.width, p.height));
        }
        let aligned = |o: usize, l: usize, unit: usize, full: usize| o.is_multiple_of(unit) && (l.is_multiple_of(unit) || o + l == full);
        if !aligned(self.x, self.w, p.mcu_w, p.width) || !aligned(self.y, self.h, p.mcu_h, p.height) {
            return Err(format!("crop {self:?} is not aligned to the {}x{} MCU grid", p.mcu_w, p.mcu_h));
        }
        Ok(McuRect { x0: self.x / p.mcu_w, y0: self.y / p.mcu_h, w: self.w.div_ceil(p.mcu_w), h: self.h.div_ceil(p.mcu_h) })
    }
}

/// The header of a color edited file: SOI, the source `DQT` segments and dimension-updated `SOF0`
/// in skeleton order (omitting any source `APP0`, `APP14`, or `DRI`, and canonicalizing 3-component
/// IDs to `[1, 2, 3]` so `libjpeg` unconditionally selects `YCbCr`), followed by the original `DHT`
/// and `SOS` table selectors when the source is pure Annex K ([`jpeg_ref::parse::ParsedJpeg::is_pure_annex_k`]),
/// or canonical ITU-T T.81 Annex K `DHT` tables and `(0, 0) / (1, 1)` `SOS` selectors otherwise.
pub(crate) fn color_header(p: &DecodeParams, region: &CropRect) -> Vec<u8> {
    color_header_with(p, region, None, false)
}

/// The header of a downscale's output: [`color_header`] (with `tables` replacing the source's
/// quantization tables, see [`color_header_tables`]) whose `SOF0` declares 4:2:0 sampling (the
/// downscale encodes 4:2:0 whatever the source's sampling; a no-op for a 4:2:0 source).
pub(crate) fn resize_header(p: &DecodeParams, region: &CropRect, tables: Option<&[[u16; 64]; 3]>) -> Vec<u8> {
    color_header_with(p, region, tables, true)
}

/// [`color_header`] with new quantization tables `[Y, Cb, Cr]` (zig-zag, 8-bit): the source
/// `DQT` segments are replaced by one `DQT` segment per table (just before `SOF0`, as libjpeg
/// writes them): table 0 (`Y`), table 1 (`Cb`, and `Cr` when equal) and table 2 (`Cr`, only when
/// it differs from `Cb`), and `SOF0` selects them.
pub(crate) fn color_header_tables(p: &DecodeParams, region: &CropRect, tables: &[[u16; 64]; 3]) -> Vec<u8> {
    color_header_with(p, region, Some(tables), false)
}

fn color_header_with(p: &DecodeParams, region: &CropRect, tables: Option<&[[u16; 64]; 3]>, yuv420: bool) -> Vec<u8> {
    let source_is_annex_k = p.parsed.is_pure_annex_k();
    let mut out = vec![0xFF, 0xD8];
    let mut pos = 2;
    let s = &p.skeleton;
    while pos + 4 <= s.len() && s[pos + 1] != 0xD9 {
        let marker = s[pos + 1];
        let len = u16::from_be_bytes([s[pos + 2], s[pos + 3]]) as usize;
        if matches!(marker, APP0 | APP14 | DRI)
            || (!source_is_annex_k && marker == DHT)
            || (tables.is_some() && marker == DQT)
        {
            pos += 2 + len;
            continue;
        }
        if !source_is_annex_k && marker == SOS {
            for (tc_th, bits, vals) in [
                (0x00u8, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
                (0x01u8, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS[..]),
                (0x10u8, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
                (0x11u8, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS[..]),
            ] {
                let dht_len = (2 + 1 + 16 + vals.len()) as u16;
                out.extend([0xFF, DHT]);
                out.extend(dht_len.to_be_bytes());
                out.push(tc_th);
                out.extend_from_slice(bits);
                out.extend_from_slice(vals);
            }
            out.extend([
                0xFF, SOS, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00,
            ]);
            pos += 2 + len;
            continue;
        }
        let mut seg = s[pos..pos + 2 + len].to_vec();
        debug_assert!(matches!(marker, SOF0 | DHT | DQT | SOS));
        if marker == SOF0
            && let Some(t) = tables
        {
            let n = if t[2] == t[1] { 2 } else { 3 };
            for (id, tbl) in t[..n].iter().enumerate() {
                out.extend([0xFF, DQT, 0, 67, id as u8]);
                out.extend(tbl.iter().map(|&v| u8::try_from(v).expect("an 8-bit quantization entry")));
            }
            seg[12] = 0;
            seg[15] = 1;
            seg[18] = (n - 1) as u8;
        }
        if marker == SOF0 {
            seg[5..7].copy_from_slice(&(region.h as u16).to_be_bytes());
            seg[7..9].copy_from_slice(&(region.w as u16).to_be_bytes());
            seg[10] = 1;
            seg[13] = 2;
            seg[16] = 3;
            if yuv420 {
                seg[11] = 0x22;
                seg[14] = 0x11;
                seg[17] = 0x11;
            }
        } else if marker == SOS {
            seg[5] = 1;
            seg[7] = 2;
            seg[9] = 3;
        }
        out.extend_from_slice(&seg);
        pos += 2 + len;
    }
    out
}

/// Write the cropped baseline JPEG from the public coefficient blocks (crop MCUs in raster
/// order, blocks in MCU order, absolute DC values).
pub fn write_cropped_jpeg(p: &DecodeParams, crop: &CropRect, blocks: &[[i16; 64]]) -> Result<Vec<u8>, String> {
    Edit::crop(*crop).plan(p)?.write_jpeg(p, blocks)
}

/// The verifier's check of a published cropped file: it parses as a baseline JPEG whose
/// header is the original one with the crop's dimensions, and its coefficients are exactly the
/// public blocks.
pub fn check_cropped_file(file: &[u8], p: &DecodeParams, crop: &CropRect, blocks: &[[i16; 64]]) -> Result<(), String> {
    Edit::crop(*crop).plan(p)?.check_file(file, p, blocks)
}
