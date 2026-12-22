//! Coefficient-domain edits (crop, lossless grayscale, rectangular block redaction, and their
//! compositions) and two pixel-domain edits: the 2x downscale (`resize`) of the whole image or
//! of an MCU-aligned crop window, re-encoded with the source's or with new public quantization
//! tables (`quant`), and the requantization (`quant` without `resize`) of the whole image or of
//! a crop window at new public tables. A public tone curve (`tone`, a 256-entry table applied to
//! every decoded luma sample) composes with the requantization (then `quant` is optional) and
//! with the half-scale downscale.
//!
//! An [`Edit`] compiles against a source image's [`DecodeParams`] into an [`EditPlan`], which
//! specifies both:
//! - the exact set of hidden source blocks `(mcu, blk)` whose coefficients the proof publishes;
//! - the public JPEG writer (`write_jpeg`) and verifier check (`check_file`) that assemble the
//!   published baseline JPEG from those published blocks and any constant redaction blocks.

use jpeg_ref::entropy::{EncodeTables, decode_ecs, encode_tokens, restuff_ecs};
use jpeg_ref::parse::{
    ANNEX_K_AC_LUMINANCE_BITS, ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_LUMINANCE_BITS,
    ANNEX_K_DC_LUMINANCE_VALS, parse_jpeg,
};
use serde::{Deserialize, Serialize};

use crate::circuit::McuRect;
use crate::crop::{CropRect, color_header, color_header_tables, resize_header};
use crate::layout::{DHT, DQT, DecodeParams, SOF0, SOS};

/// Fixed public constant coefficient block substituted in redacted positions: all quantized
/// coefficients zero (IDCT yields 128 in every channel: mid-grey RGB (128, 128, 128) or L = 128,
/// independent of quantization tables).
pub const REDACTED_BLOCK: [i16; 64] = [0; 64];

/// Maximum number of source MCUs a pixel-domain edit decodes: the layout's MCU cap
/// (`2^20` MCUs, about 268 MP at 4:2:0). The binding limit in practice is the committed size
/// ([`MAX_RESIZE_DENSE_M`]); a crop window of a larger photo can also be downscaled or
/// requantized, since the entropy decoding of the whole file is not subject to this cap.
pub const MAX_RESIZE_MCU_COUNT: usize = crate::layout::MAX_MCU_COUNT;

/// Maximum committed size exponent `m` of a pixel-domain edit of the whole image: the largest
/// `m` with a registered secure PCS configuration. Peak prover memory grows linearly with the
/// committed words, so the largest edits need a large-memory host (`FLOCK_LOW_MEMORY` lowers it).
pub const MAX_RESIZE_DENSE_M: usize = 37;

/// Maximum committed size exponent `m` of a pixel-domain edit of a crop window (the same as
/// [`MAX_RESIZE_DENSE_M`]).
pub const MAX_WINDOW_DENSE_M: usize = MAX_RESIZE_DENSE_M;

/// Downscale filter variant for pixel-domain 2x resize edits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResizeFilter {
    /// Default 2x2 box average in decoded RGB space (full 8x8 IDCT, fancy chroma upsampling,
    /// YCbCr -> RGB, 2x2 box average, RGB -> YCbCr, 4:2:0 re-encode).
    #[default]
    #[serde(rename = "box")]
    Box,
    /// Half-scale 4x4 IDCT (`libjpeg-turbo` `jpeg_idct_4x4`) per YCbCr component plane without
    /// colour conversion or chroma upsampling, re-encoded at the source's sampling.
    #[serde(rename = "halfscale", alias = "half_scale_idct")]
    HalfScaleIdct,
    /// Scaled IDCT downscale by 4 or 8 (`libjpeg-turbo` `jpeg_idct_2x2` / `jpeg_idct_1x1`, as
    /// `djpeg -scale 1/4` and `1/8` decode luma) per YCbCr component plane without colour
    /// conversion or chroma upsampling, re-encoded at the source's sampling. The output is
    /// `ceil(w / factor) x ceil(h / factor)`. (Factor 2 is [`Self::HalfScaleIdct`].)
    #[serde(rename = "scaled_idct")]
    ScaledIdct,
}

impl ResizeFilter {
    pub const fn is_box(&self) -> bool {
        matches!(self, Self::Box)
    }

    pub const fn is_halfscale(self) -> bool {
        matches!(self, Self::HalfScaleIdct)
    }

    /// Whether this is the scaled IDCT downscale by 4 or 8.
    pub const fn is_scaled(self) -> bool {
        matches!(self, Self::ScaledIdct)
    }

    /// Whether this is a reduced-size IDCT downscale (half-scale or scaled): per-plane, at the
    /// source's sampling, without chroma upsampling.
    pub const fn is_idct_scaled(self) -> bool {
        matches!(self, Self::HalfScaleIdct | Self::ScaledIdct)
    }

    /// The statement filter of a reduced-size IDCT downscale by `factor`: either reduced-size
    /// IDCT name selects [`Self::HalfScaleIdct`] for factor 2 and [`Self::ScaledIdct`] for other
    /// factors; the box filter stays.
    pub const fn for_factor(self, factor: usize) -> Self {
        match self {
            Self::Box => Self::Box,
            Self::HalfScaleIdct | Self::ScaledIdct => {
                if factor == 2 {
                    Self::HalfScaleIdct
                } else {
                    Self::ScaledIdct
                }
            }
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::HalfScaleIdct => "halfscale",
            Self::ScaledIdct => "scaled_idct",
        }
    }

    /// Parse a CLI filter name (`box`, `halfscale` or `scaled`; with a factor, normalize with
    /// [`Self::for_factor`]).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "box" => Ok(Self::Box),
            "halfscale" | "half-scale" | "half_scale" | "half_scale_idct" => Ok(Self::HalfScaleIdct),
            "scaled" | "scaled_idct" | "scaled-idct" | "idct" => Ok(Self::ScaledIdct),
            other => Err(format!("unknown resize filter {other:?} (expected box, halfscale or scaled)")),
        }
    }

    /// Convert to [`jpeg_ref::resize::ResizeFilter`].
    pub const fn to_jpeg_ref(self) -> jpeg_ref::resize::ResizeFilter {
        match self {
            Self::Box => jpeg_ref::resize::ResizeFilter::Box,
            Self::HalfScaleIdct => jpeg_ref::resize::ResizeFilter::HalfScaleIdct,
            Self::ScaledIdct => jpeg_ref::resize::ResizeFilter::ScaledIdct,
        }
    }
}

/// The output quantization tables of a pixel-domain edit, chosen by the editor and public.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputQuant {
    /// IJG quality `1..=100`: the Annex K example tables scaled as libjpeg's
    /// `jpeg_set_quality(q, TRUE)` (luma for `Y`, chroma for `Cb` and `Cr`).
    Quality(u8),
    /// Explicit tables in zig-zag order, 64 entries in `1..=255` each: `luma` for `Y`, `chroma`
    /// for `Cb` and `Cr`.
    Tables { luma: Vec<u16>, chroma: Vec<u16> },
}

impl OutputQuant {
    /// The output tables `[Y, Cb, Cr]` (zig-zag).
    pub fn tables(&self) -> Result<[[u16; 64]; 3], String> {
        let [l, c] = match self {
            Self::Quality(q) => jpeg_ref::resize::ijg_quality_tables(*q).map_err(|e| e.to_string())?,
            Self::Tables { luma, chroma } => {
                let t = |v: &[u16], what: &str| -> Result<[u16; 64], String> {
                    let t: [u16; 64] =
                        v.try_into().map_err(|_| format!("{what} table has {} entries, expected 64", v.len()))?;
                    if t.iter().any(|&e| e == 0 || e > 255) {
                        return Err(format!("{what} table entry outside 1..=255"));
                    }
                    Ok(t)
                };
                [t(luma, "luma")?, t(chroma, "chroma")?]
            }
        };
        Ok([l, c, c])
    }

    /// Parse `Q` (IJG quality) or `l0,...,l63;c0,...,c63` (explicit zig-zag tables).
    pub fn parse(s: &str) -> Result<Self, String> {
        if let Some((l, c)) = s.split_once(';') {
            let v = |t: &str| -> Result<Vec<u16>, String> {
                t.split(',').map(|e| e.trim().parse::<u16>().map_err(|_| format!("bad table entry {e}"))).collect()
            };
            let q = Self::Tables { luma: v(l)?, chroma: v(c)? };
            q.tables()?;
            Ok(q)
        } else {
            let q = Self::Quality(s.trim().parse::<u8>().map_err(|_| format!("bad quality {s}"))?);
            q.tables()?;
            Ok(q)
        }
    }

    pub fn describe(&self) -> String {
        match self {
            Self::Quality(q) => format!("quality {q}"),
            Self::Tables { .. } => "explicit tables".into(),
        }
    }
}

/// A public tone curve: the 256-entry 8-bit table `T` applied to every decoded luma (`Y`) sample
/// of a pixel-domain edit (`Cb` and `Cr` unchanged), as `jpeg_ref::tone` defines it. The table
/// is part of the statement (a JSON array of 256 integers), so the statement digest binds it, and
/// it is a constant of the luma gates, so the circuit digest binds it too.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ToneMap {
    lut: Vec<u8>,
}

impl ToneMap {
    /// The curve of table `t`.
    pub fn from_lut(t: &[u8; 256]) -> Self {
        Self { lut: t.to_vec() }
    }

    /// The table (`Err` unless it has exactly 256 entries, as a deserialized statement might).
    pub fn table(&self) -> Result<[u8; 256], String> {
        self.lut.as_slice().try_into().map_err(|_| format!("the tone table has {} entries, expected 256", self.lut.len()))
    }

    /// Parse a CLI spec: `brightness:B`, `contrast:N/D`, `levels:L/H`, `gamma:N/D` (exact integer
    /// formulas in `jpeg_ref::tone`), `lut:v0,...,v255` (inline) or `lut:<file>` (a file of 256
    /// integers in `0..=255` separated by commas or whitespace).
    pub fn parse(spec: &str) -> Result<Self, String> {
        let spec = spec.trim();
        if let Some(rest) = spec.strip_prefix("lut:")
            && !rest.contains(',')
        {
            let text = std::fs::read_to_string(rest).map_err(|e| format!("read tone table {rest}: {e}"))?;
            let t = jpeg_ref::tone::parse_lut_values(&text).map_err(|e| e.to_string())?;
            return Ok(Self::from_lut(&t));
        }
        let t = jpeg_ref::tone::ToneSpec::parse(spec).map_err(|e| e.to_string())?.lut();
        Ok(Self::from_lut(&t))
    }

    /// A short description: the SHA-256 prefix of the table and three sample points.
    pub fn describe(&self) -> String {
        use sha2::{Digest, Sha256};
        let d = Sha256::digest(&self.lut);
        let at = |x: usize| self.lut.get(x).map_or("?".to_string(), |v| v.to_string());
        format!("tone(T[0,64,128,192,255]={},{},{},{},{}; sha256 {:02x}{:02x}{:02x}{:02x})", at(0), at(64), at(128), at(192), at(255), d[0], d[1], d[2], d[3])
    }
}

/// Maximum number of redaction rectangles accepted in a single [`Edit`], bounding statement
/// parsing and grid planning work before circuit setup.
pub const MAX_REDACT_RECTS: usize = 1024;

/// A coefficient-domain edit supporting crop, lossless grayscale, block redaction, and
/// combinations thereof. All rectangles are in original-image pixel coordinates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Edit {
    /// Optional output crop rectangle in original-image pixels; `None` keeps the whole image.
    pub crop: Option<CropRect>,
    /// Clockwise rotation in degrees, applied after the crop.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotate: Option<u16>,
    /// If true, drop chroma and produce a single-component baseline grayscale JPEG.
    pub grayscale: bool,
    /// Zero or more redaction rectangles in original-image pixels. Blocks inside any rectangle
    /// remain hidden in the proof and are replaced by [`REDACTED_BLOCK`] in the published JPEG.
    pub redact: Vec<CropRect>,
    /// Pixel-domain downscale by this integer factor in each dimension (by default 2x2 box
    /// average of the decoded RGB pixels of the whole image or of the `crop` window, re-encoded
    /// with the source's quantization tables or with `quant`; or half-scale 4x4 IDCT per YCbCr
    /// plane when `resize_filter` is [`ResizeFilter::HalfScaleIdct`]). It is not combined with
    /// grayscale or redaction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resize: Option<usize>,
    /// Downscale filter for `resize` (`box` by default; omitted in JSON when `box` for
    /// backwards compatibility with existing statement files).
    #[serde(default, skip_serializing_if = "ResizeFilter::is_box")]
    pub resize_filter: ResizeFilter,
    /// Output quantization tables of a pixel-domain edit. With `resize`, the downscale's
    /// output tables; without, the requantization of the whole image or of the `crop` window
    /// (each block decoded to its component samples and re-encoded with these tables).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant: Option<OutputQuant>,
    /// Public tone curve applied to every decoded luma sample: with the requantization (no
    /// `resize`; `quant` optional, the source's tables by default) or with the half-scale
    /// downscale (on the half-scale luma plane before its FDCT). Omitted in JSON when absent,
    /// so statements without a curve keep their encoding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tone: Option<ToneMap>,
}

impl Edit {
    /// A color crop edit.
    pub fn crop(rect: CropRect) -> Self {
        Self {
            crop: Some(rect),
            rotate: None,
            grayscale: false,
            redact: Vec::new(),
            resize: None,
            resize_filter: ResizeFilter::Box,
            quant: None,
            tone: None,
        }
    }

    /// Whole-image lossless grayscale edit.
    pub fn grayscale() -> Self {
        Self {
            crop: None,
            rotate: None,
            grayscale: true,
            redact: Vec::new(),
            resize: None,
            resize_filter: ResizeFilter::Box,
            quant: None,
            tone: None,
        }
    }

    /// Cropped lossless grayscale edit.
    pub fn grayscale_crop(rect: CropRect) -> Self {
        Self {
            crop: Some(rect),
            rotate: None,
            grayscale: true,
            redact: Vec::new(),
            resize: None,
            resize_filter: ResizeFilter::Box,
            quant: None,
            tone: None,
        }
    }

    /// Whole-image color redaction over one or more MCU-aligned rectangles.
    pub fn redact(rects: Vec<CropRect>) -> Self {
        Self {
            crop: None,
            rotate: None,
            grayscale: false,
            redact: rects,
            resize: None,
            resize_filter: ResizeFilter::Box,
            quant: None,
            tone: None,
        }
    }

    /// Compose any combination of crop, grayscale, and redaction.
    pub fn compose(crop: Option<CropRect>, grayscale: bool, redact: Vec<CropRect>) -> Self {
        Self {
            crop,
            rotate: None,
            grayscale,
            redact,
            resize: None,
            resize_filter: ResizeFilter::Box,
            quant: None,
            tone: None,
        }
    }

    /// Whole-image downscale by `factor` (2x2 box filter for `factor = 2`).
    pub fn resize(factor: usize) -> Self {
        Self::resize_with_filter(factor, ResizeFilter::Box)
    }

    /// Whole-image downscale by `factor` using the selected [`ResizeFilter`].
    pub fn resize_with_filter(factor: usize, filter: ResizeFilter) -> Self {
        Self {
            crop: None,
            rotate: None,
            grayscale: false,
            redact: Vec::new(),
            resize: Some(factor),
            resize_filter: filter,
            quant: None,
            tone: None,
        }
    }

    /// Downscale of a crop window (`crop = None`: the whole image) by `factor`, re-encoded with
    /// `quant` (`None`: the source's tables).
    pub fn resize_window(crop: Option<CropRect>, factor: usize, quant: Option<OutputQuant>) -> Self {
        Self::resize_window_with_filter(crop, factor, ResizeFilter::Box, quant)
    }

    /// Downscale of a crop window (`crop = None`: the whole image) by `factor` with an explicit
    /// [`ResizeFilter`], re-encoded with `quant` (`None`: the source's tables).
    pub fn resize_window_with_filter(
        crop: Option<CropRect>,
        factor: usize,
        filter: ResizeFilter,
        quant: Option<OutputQuant>,
    ) -> Self {
        Self {
            crop,
            rotate: None,
            grayscale: false,
            redact: Vec::new(),
            resize: Some(factor),
            resize_filter: filter,
            quant,
            tone: None,
        }
    }

    /// Requantization of a crop window (`crop = None`: the whole image) with `quant`.
    pub fn requantize(crop: Option<CropRect>, quant: OutputQuant) -> Self {
        Self {
            crop,
            rotate: None,
            grayscale: false,
            redact: Vec::new(),
            resize: None,
            resize_filter: ResizeFilter::Box,
            quant: Some(quant),
            tone: None,
        }
    }

    /// The tone curve `tone` on a crop window (`crop = None`: the whole image), re-encoded with
    /// `quant` (`None`: the source's tables) at the source's sampling.
    pub fn tone(crop: Option<CropRect>, tone: ToneMap, quant: Option<OutputQuant>) -> Self {
        Self {
            crop,
            rotate: None,
            grayscale: false,
            redact: Vec::new(),
            resize: None,
            resize_filter: ResizeFilter::Box,
            quant,
            tone: Some(tone),
        }
    }

    /// Whether this is a pixel-domain edit (downscale, requantization or tone curve).
    pub fn is_pixel(&self) -> bool {
        self.resize.is_some() || self.quant.is_some() || self.tone.is_some()
    }

    /// Human-readable one-line summary for CLI output.
    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if let Some(c) = self.crop {
            parts.push(format!("crop({},{},{}x{})", c.x, c.y, c.w, c.h));
        }
        if let Some(angle) = self.rotate {
            parts.push(format!("rotate({angle})"));
        }
        if self.grayscale {
            parts.push("grayscale".into());
        }
        if !self.redact.is_empty() {
            let rs: Vec<String> = self.redact.iter().map(|r| format!("{},{},{}x{}", r.x, r.y, r.w, r.h)).collect();
            parts.push(format!("redact([{}])", rs.join("; ")));
        }
        if let Some(f) = self.resize {
            parts.push(format!("resize(1/{f}, {})", self.resize_filter.as_str()));
        }
        if let Some(t) = &self.tone {
            parts.push(t.describe());
        }
        if let Some(q) = &self.quant {
            let plain = self.resize.is_some() || self.tone.is_some();
            parts.push(if plain { q.describe() } else { format!("requantize({})", q.describe()) });
        }
        if parts.is_empty() { "identity".into() } else { parts.join(" + ") }
    }

    /// Validate all rectangles against `params` and build the resolved [`EditPlan`].
    pub fn plan(&self, p: &DecodeParams) -> Result<EditPlan, String> {
        if let Some(angle) = self.rotate {
            if !matches!(angle, 90 | 180 | 270) {
                return Err("rotation angle must be 90, 180, or 270 degrees".into());
            }
            if self.grayscale || !self.redact.is_empty() || self.is_pixel() {
                return Err("rotation can only be combined with a crop".into());
            }
            if !p.width.is_multiple_of(p.mcu_w) || !p.height.is_multiple_of(p.mcu_h) {
                return Err("rotation requires MCU-aligned source dimensions (perfect mode)".into());
            }
            if angle != 180 && p.parsed.sof.sampling == jpeg_ref::parse::Sampling::Yuv422 {
                return Err("90/270-degree rotation does not support 4:2:2 sampling".into());
            }
        }
        if self.resize.is_none() && !self.resize_filter.is_box() {
            return Err("resize_filter requires a resize edit".into());
        }
        if self.is_pixel() {
            return self.plan_pixel(p);
        }
        if self.redact.len() > MAX_REDACT_RECTS {
            return Err(format!(
                "redaction rectangle count {} exceeds maximum {MAX_REDACT_RECTS}",
                self.redact.len()
            ));
        }
        let (unit_w, unit_h) = if self.grayscale { (8, 8) } else { (p.mcu_w, p.mcu_h) };
        let region = self.crop.unwrap_or(CropRect { x: 0, y: 0, w: p.width, h: p.height });
        let out_rect = validate_rect(region, p, unit_w, unit_h, "crop")?;
        if self.rotate.is_some() && (!region.w.is_multiple_of(p.mcu_w) || !region.h.is_multiple_of(p.mcu_h)) {
            return Err("rotation requires MCU-aligned crop dimensions (perfect mode)".into());
        }
        let redact_rects: Vec<McuRect> = self
            .redact
            .iter()
            .map(|&r| validate_rect(r, p, unit_w, unit_h, "redaction"))
            .collect::<Result<_, _>>()?;

        let mut redacted_grid = vec![false; out_rect.count()];
        let (ox0, oy0) = (out_rect.x0, out_rect.y0);
        let (ox1, oy1) = (ox0 + out_rect.w, oy0 + out_rect.h);
        for r in &redact_rects {
            let rx0 = r.x0.max(ox0);
            let ry0 = r.y0.max(oy0);
            let rx1 = (r.x0 + r.w).min(ox1);
            let ry1 = (r.y0 + r.h).min(oy1);
            if rx0 < rx1 && ry0 < ry1 {
                for gy in ry0..ry1 {
                    let row_base = (gy - oy0) * out_rect.w;
                    for gx in rx0..rx1 {
                        redacted_grid[row_base + (gx - ox0)] = true;
                    }
                }
            }
        }
        let is_redacted = |gx: usize, gy: usize| -> bool {
            redacted_grid[(gy - oy0) * out_rect.w + (gx - ox0)]
        };

        let nb = p.components.len();
        let mcu_count = p.mcu_count();
        let hs = p.mcu_w / 8;
        let vs = p.mcu_h / 8;
        debug_assert_eq!(p.parsed.sof.components[0].h_sampling as usize, hs);
        debug_assert_eq!(p.parsed.sof.components[0].v_sampling as usize, vs);

        let mut selected = vec![false; mcu_count * nb];
        if !self.grayscale {
            for my in out_rect.y0..out_rect.y0 + out_rect.h {
                for mx in out_rect.x0..out_rect.x0 + out_rect.w {
                    if !is_redacted(mx, my) {
                        let m = my * p.mcu_cols + mx;
                        for blk in 0..nb {
                            selected[m * nb + blk] = true;
                        }
                    }
                }
            }
        } else {
            for by in out_rect.y0..out_rect.y0 + out_rect.h {
                for bx in out_rect.x0..out_rect.x0 + out_rect.w {
                    if !is_redacted(bx, by) {
                        let m = (by / vs) * p.mcu_cols + (bx / hs);
                        let blk = (by % vs) * hs + (bx % hs);
                        selected[m * nb + blk] = true;
                    }
                }
            }
        }

        // Canonical publication order: ascending source MCU, then ascending local block index.
        let mut published = Vec::new();
        let mut block_pub_idx = vec![None; mcu_count * nb];
        let mut by_mcu = Vec::with_capacity(mcu_count);
        let mut published_mcus = 0usize;
        for m in 0..mcu_count {
            let mut dc_mask = 0u8;
            for blk in 0..nb {
                if selected[m * nb + blk] {
                    let idx = published.len();
                    published.push(PublishedBlock { mcu: m, blk });
                    block_pub_idx[m * nb + blk] = Some(idx);
                    dc_mask |= 1u8 << blk;
                }
            }
            let dc_ord = (dc_mask != 0).then(|| {
                let ord = published_mcus;
                published_mcus += 1;
                ord
            });
            by_mcu.push(McuPub { dc_mask, dc_ord });
        }

        // Output JPEG block slots in output scan order.
        let mut output_slots = Vec::new();
        if !self.grayscale {
            output_slots.reserve(out_rect.count() * nb);
            for my in out_rect.y0..out_rect.y0 + out_rect.h {
                for mx in out_rect.x0..out_rect.x0 + out_rect.w {
                    let m = my * p.mcu_cols + mx;
                    for blk in 0..nb {
                        let slot = match block_pub_idx[m * nb + blk] {
                            Some(idx) => OutputSlot::Published(idx),
                            None => OutputSlot::Constant,
                        };
                        output_slots.push(slot);
                    }
                }
            }
        } else {
            output_slots.reserve(out_rect.count());
            for by in out_rect.y0..out_rect.y0 + out_rect.h {
                for bx in out_rect.x0..out_rect.x0 + out_rect.w {
                    let m = (by / vs) * p.mcu_cols + (bx / hs);
                    let blk = (by % vs) * hs + (bx % hs);
                    let slot = match block_pub_idx[m * nb + blk] {
                        Some(idx) => OutputSlot::Published(idx),
                        None => OutputSlot::Constant,
                    };
                    output_slots.push(slot);
                }
            }
        }

        if let Some(angle) = self.rotate {
            let src_slots = output_slots;
            output_slots = Vec::with_capacity(src_slots.len());
            let (ow, oh) = if angle == 180 { (out_rect.w, out_rect.h) } else { (out_rect.h, out_rect.w) };
            for y in 0..oh {
                for x in 0..ow {
                    let (sx, sy) = match angle {
                        90 => (y, out_rect.h - 1 - x),
                        180 => (out_rect.w - 1 - x, out_rect.h - 1 - y),
                        270 => (out_rect.w - 1 - y, x),
                        _ => unreachable!(),
                    };
                    let base = (sy * out_rect.w + sx) * nb;
                    let mut offset = 0;
                    for component in &p.parsed.sof.components {
                        let h = component.h_sampling as usize;
                        let v = component.v_sampling as usize;
                        let (out_h, out_v) = if angle == 180 { (h, v) } else { (v, h) };
                        for by in 0..out_v {
                            for bx in 0..out_h {
                                let (ix, iy) = match angle {
                                    90 => (by, v - 1 - bx),
                                    180 => (h - 1 - bx, v - 1 - by),
                                    270 => (h - 1 - by, bx),
                                    _ => unreachable!(),
                                };
                                output_slots.push(src_slots[base + offset + iy * h + ix]);
                            }
                        }
                        offset += h * v;
                    }
                }
            }
        }

        Ok(EditPlan {
            edit: self.clone(),
            region,
            out_rect,
            grayscale: self.grayscale,
            published,
            by_mcu,
            block_pub_idx,
            published_mcus,
            output_slots,
            resize: None,
        })
    }

    /// The plan of a pixel-domain edit: no source block is published; every output block is
    /// public. The window is the crop rectangle (MCU-aligned) or the whole image.
    fn plan_pixel(&self, p: &DecodeParams) -> Result<EditPlan, String> {
        if self.grayscale || !self.redact.is_empty() {
            return Err("a pixel-domain edit is not combined with grayscale or redaction".into());
        }
        let region = self.crop.unwrap_or(CropRect { x: 0, y: 0, w: p.width, h: p.height });
        let win = validate_rect(region, p, p.mcu_w, p.mcu_h, "crop")?;
        let nb = p.components.len();
        let src = jpeg_ref::resize::component_tables(&p.parsed).map_err(|e| e.to_string())?;
        let tone = match &self.tone {
            Some(t) => {
                if self.resize.is_some() && !self.resize_filter.is_idct_scaled() {
                    return Err("a tone curve composes with the requantization or a reduced-size IDCT downscale, not the box filter".into());
                }
                Some(t.table()?)
            }
            None => None,
        };
        let factor = match self.resize {
            Some(f) => {
                let ref_filter = self.resize_filter.to_jpeg_ref();
                jpeg_ref::resize::check_resize_rules_with_filter(&p.parsed, f, ref_filter)
                    .map_err(|e| e.to_string())?;
                jpeg_ref::resize::check_window_rules_with_filter(
                    &p.parsed,
                    region.w,
                    region.h,
                    ref_filter,
                )
                .map_err(|e| e.to_string())?;
                f
            }
            None => {
                if p.parsed.sof.components.len() != 3
                    || nb > 6
                    || p.parsed.sos.components.len() != 3
                    || p.parsed.sos.components.iter().enumerate().any(|(i, c)| c.sof_index != i)
                {
                    return Err("the requantization needs three scan components in frame order and at most six blocks per MCU".into());
                }
                1
            }
        };
        if win.count() > MAX_RESIZE_MCU_COUNT {
            return Err(format!(
                "a pixel-domain edit (downscale or requantization) decodes at most {MAX_RESIZE_MCU_COUNT} source MCUs; the {}x{} window has {} MCUs (crop a smaller window, or use a coefficient-domain edit)",
                region.w, region.h, win.count()
            ));
        }
        let src_tables = [src[0], src[1], src[2]];
        let out_tables = match &self.quant {
            Some(q) => q.tables()?,
            None => src_tables,
        };
        // The scaled IDCT rounds up (libjpeg's scaled output size); the other filters need sizes
        // divisible by the factor.
        let (out_w, out_h) = (region.w.div_ceil(factor), region.h.div_ceil(factor));
        let (out_mcu_cols, out_mcu_rows) = if factor == 1 {
            (win.w, win.h)
        } else if self.resize_filter.is_idct_scaled() {
            (out_w.div_ceil(p.mcu_w), out_h.div_ceil(p.mcu_h))
        } else {
            (out_w.div_ceil(16), out_h.div_ceil(16))
        };
        let rp = ResizePlan {
            factor,
            filter: self.resize_filter,
            src_w: p.width,
            src_h: p.height,
            src_cols: p.mcu_cols,
            src_rows: p.mcu_rows,
            win,
            win_w: region.w,
            win_h: region.h,
            out_w,
            out_h,
            out_mcu_cols,
            out_mcu_rows,
            nb,
            v2: p.mcu_h == 16,
            components: p.components.clone(),
            src_tables,
            tables: out_tables,
            tone,
        };
        let mcu_count = p.mcu_count();
        Ok(EditPlan {
            edit: self.clone(),
            region,
            out_rect: McuRect { x0: 0, y0: 0, w: rp.out_mcu_cols, h: rp.out_mcu_rows },
            grayscale: false,
            published: Vec::new(),
            by_mcu: vec![McuPub { dc_mask: 0, dc_ord: None }; mcu_count],
            block_pub_idx: vec![None; mcu_count * nb],
            published_mcus: 0,
            output_slots: (0..rp.out_blocks()).map(OutputSlot::Published).collect(),
            resize: Some(rp),
        })
    }
}

/// The resolved pixel-domain edit: the source window, the output geometry and the
/// quantization tables. `factor = 2` is the downscale (box filter: a 4:2:0, 4:2:2 or 4:4:4
/// source, output 4:2:0 MCUs of four 8x8 RGB tiles; half-scale filter: the source's sampling);
/// `factor = 1` is the requantization (any sampling with at most six blocks per MCU; the output
/// keeps the window's MCU grid and sampling).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResizePlan {
    pub factor: usize,
    /// Selected resize filter (`Box` for default RGB 2x2 box downscale or requantization,
    /// `HalfScaleIdct` for per-plane 4x4 IDCT half-scale downscale).
    pub filter: ResizeFilter,
    /// Source image size in pixels and in MCUs.
    pub src_w: usize,
    pub src_h: usize,
    pub src_cols: usize,
    pub src_rows: usize,
    /// The window of source MCUs the edit decodes (the whole grid without a crop).
    pub win: McuRect,
    /// The window's size in pixels.
    pub win_w: usize,
    pub win_h: usize,
    pub out_w: usize,
    pub out_h: usize,
    pub out_mcu_cols: usize,
    pub out_mcu_rows: usize,
    /// Blocks per source MCU and the component of each.
    pub nb: usize,
    /// Whether chroma is subsampled vertically (4:2:0, 16x16 MCUs); else the downscale's source
    /// is 4:2:2 (16x8 MCUs, two luma blocks) or 4:4:4 (8x8 MCUs, `nb == 3`).
    pub v2: bool,
    pub components: Vec<usize>,
    /// The source components' quantization tables `Y, Cb, Cr` (zig-zag): the dequantization
    /// stage's constants.
    pub src_tables: [[u16; 64]; 3],
    /// The output tables `Y, Cb, Cr` (zig-zag): the encode stage's constants and the output
    /// file's DQT (equal to `src_tables` unless the edit sets `quant`).
    pub tables: [[u16; 64]; 3],
    /// The public tone curve applied to the luma samples (a constant of the luma gates), if any.
    pub tone: Option<[u8; 256]>,
}

impl ResizePlan {
    /// Whether this is the requantization (no downscale).
    pub fn is_requant(&self) -> bool {
        self.factor == 1
    }

    /// Whether the window is the whole image.
    pub fn whole_image(&self) -> bool {
        self.win.w == self.src_cols && self.win.h == self.src_rows
    }

    /// Whether the output tables differ from the source's.
    pub fn new_tables(&self) -> bool {
        self.tables != self.src_tables
    }

    /// Whether this is the box downscale of a 4:4:4 source. Its pixel stage works on groups of
    /// 2x2 window MCUs (16x16 source pixels, anchored at the window's top-left MCU), each the
    /// counterpart of one 4:2:0 source MCU: one pixel row per group, the 4:2:0 output stage.
    pub fn is_box_444(&self) -> bool {
        !self.is_requant() && !self.filter.is_idct_scaled() && self.nb == 3
    }

    /// Columns of 2x2 MCU groups of a 4:4:4 box downscale (`ceil(win_w / 16)`).
    pub fn group_cols(&self) -> usize {
        self.win_w.div_ceil(16)
    }

    /// Rows of 2x2 MCU groups of a 4:4:4 box downscale (`ceil(win_h / 16)`).
    pub fn group_rows(&self) -> usize {
        self.win_h.div_ceil(16)
    }

    /// Valid source pixel dimensions `(w_src, h_src)` (`2..=16`, even) of group `(gx, gy)`
    /// (window coordinates) of a 4:4:4 box downscale.
    pub fn group_pixels(&self, gx: usize, gy: usize) -> (usize, usize) {
        ((self.win_w - 16 * gx).min(16), (self.win_h - 16 * gy).min(16))
    }

    /// Whether the window has at least one partial source MCU (it reaches a right or bottom
    /// image edge that is not on the 16-pixel grid).
    pub fn has_partial_source_mcu(&self) -> bool {
        !self.win_w.is_multiple_of(16) || !self.win_h.is_multiple_of(16)
    }

    /// Whether source MCU `m` (raster index) is in the window.
    pub fn in_window(&self, m: usize) -> bool {
        let (mx, my) = (m % self.src_cols, m / self.src_cols);
        (self.win.x0..self.win.x0 + self.win.w).contains(&mx) && (self.win.y0..self.win.y0 + self.win.h).contains(&my)
    }

    /// Whether source MCU `m` is outside the window but next to it (4:2:0: in its
    /// 8-neighbourhood; 4:2:2: directly left or right of a window row): the downscale decodes
    /// its chroma blocks, whose edge samples the window's fancy upsampling reads.
    pub fn in_ring(&self, m: usize) -> bool {
        if self.nb == 3 {
            return false;
        }
        let (mx, my) = (m % self.src_cols, m / self.src_cols);
        let w = &self.win;
        let rows = if self.v2 { my + 1 >= w.y0 && my <= w.y0 + w.h } else { (w.y0..w.y0 + w.h).contains(&my) };
        !self.in_window(m) && mx + 1 >= w.x0 && mx <= w.x0 + w.w && rows
    }

    /// Source MCUs next to the window (zero for the whole image, requantization, half-scale
    /// IDCT, and a 4:4:4 source, none of which upsamples chroma).
    pub fn ring_mcus(&self) -> usize {
        if self.is_requant() || self.filter.is_idct_scaled() || self.nb == 3 {
            return 0;
        }
        let w = &self.win;
        let (x0, x1) = (w.x0.saturating_sub(1), (w.x0 + w.w + 1).min(self.src_cols));
        let (y0, y1) = if self.v2 { (w.y0.saturating_sub(1), (w.y0 + w.h + 1).min(self.src_rows)) } else { (w.y0, w.y0 + w.h) };
        (x1 - x0) * (y1 - y0) - w.count()
    }

    /// Complete window MCUs handled by `pixel_gate` (`src_w >= 6` so fancy upsampling applies,
    /// 16x16 in bounds, and not the rightmost column of an odd-`win.w` 4:2:0 window where
    /// right-edge chroma replication is needed; every 4:2:2 window MCU; for a 4:4:4 source the
    /// complete 2x2 MCU groups by the same rule; zero for requantization and half-scale IDCT).
    pub fn full_src_mcus(&self) -> usize {
        if self.is_requant() || self.filter.is_idct_scaled() {
            0
        } else if self.is_box_444() {
            let gw = self.group_cols();
            let full_cols = if gw % 2 == 1 { gw - 1 } else { self.win_w / 16 };
            full_cols * (self.win_h / 16)
        } else if self.src_w <= 4 {
            0
        } else if !self.v2 {
            self.win.count()
        } else {
            let full_cols = if self.win.w % 2 == 1 {
                self.win.w - 1
            } else {
                self.win_w / 16
            };
            full_cols * (self.win_h / 16)
        }
    }

    /// Partial window MCUs along the right and/or bottom image border (plus the rightmost column
    /// of an odd-`win.w` 4:2:0 window, or all MCUs if `src_w <= 4`; for a 4:4:4 source the 2x2
    /// MCU groups other than the complete ones; zero for requantization and half-scale IDCT).
    pub fn edge_src_mcus(&self) -> usize {
        if self.is_requant() || self.filter.is_idct_scaled() {
            0
        } else if self.is_box_444() {
            self.group_cols() * self.group_rows() - self.full_src_mcus()
        } else {
            self.win.count() - self.full_src_mcus()
        }
    }

    /// Valid source pixel dimensions `(w_src, h_src)` (`2..=16`, even) of source MCU `(mx, my)`
    /// (image coordinates).
    pub fn src_mcu_pixels(&self, mx: usize, my: usize) -> (usize, usize) {
        ((self.src_w - 16 * mx).min(16), (self.src_h - 16 * my).min(16))
    }

    pub fn out_mcus(&self) -> usize {
        self.out_mcu_cols * self.out_mcu_rows
    }

    /// Whether the output Cb and Cr quantization tables are identical (allowing both chroma
    /// channels to share a single `Kind::FdctCb` table).
    pub fn same_chroma_table(&self) -> bool {
        self.tables[1] == self.tables[2]
    }

    /// Whether any output MCU contains a dummy luma block (`out_w` or `out_h` has an odd number
    /// of 8-pixel luma blocks).
    pub fn has_dummy_luma(&self) -> bool {
        !self.is_requant() && (self.out_w.div_ceil(8) % 2 == 1 || self.out_h.div_ceil(8) % 2 == 1)
    }

    /// Whether the bottom output MCU row lacks a bottom 8-pixel half (`out_h` has an odd number
    /// of 8-pixel luma block rows, so chroma rows `4..8` replicate row `3` of the top half).
    pub fn has_bottom_edge(&self) -> bool {
        !self.is_requant() && self.out_h.div_ceil(8) % 2 == 1
    }

    /// Output chroma plane dimensions `(out_cw, out_ch)` for half-scale downscale (preserving
    /// the source's chroma subsampling).
    pub fn halfscale_chroma_dims(&self) -> (usize, usize) {
        match self.nb {
            6 => (self.out_w.div_ceil(2), self.out_h.div_ceil(2)),
            4 => (self.out_w.div_ceil(2), self.out_h),
            3 => (self.out_w, self.out_h),
            _ => unreachable!("unsupported half-scale block count {}", self.nb),
        }
    }

    /// 4-tile FDCT+quantize gate mode for half-scale luma blocks.
    pub fn halfscale_y_mode(&self) -> circuits_pixel::resize::FourTileMode {
        use circuits_pixel::resize::FourTileMode;
        match self.nb {
            6 => {
                let has_edge = !self.out_w.is_multiple_of(8) || !self.out_h.is_multiple_of(8);
                let has_dummy = self.has_dummy_luma();
                if has_edge {
                    FourTileMode::Edge { allow_dummy: has_dummy }
                } else if has_dummy {
                    FourTileMode::DummyOnly
                } else {
                    FourTileMode::Plain
                }
            }
            4 => {
                let has_dummy = self.out_w.div_ceil(8) % 2 == 1;
                let has_right_edge = !self.out_w.is_multiple_of(8);
                let has_bottom_edge = !self.out_h.is_multiple_of(8);
                if !has_right_edge && !has_bottom_edge {
                    if has_dummy { FourTileMode::DummyOnly } else { FourTileMode::Plain }
                } else if !has_right_edge && !has_dummy && self.out_h % 8 == 4 {
                    FourTileMode::BottomHalfOnly
                } else {
                    FourTileMode::Edge { allow_dummy: has_dummy }
                }
            }
            3 => {
                let has_right_edge = !self.out_w.is_multiple_of(8);
                let has_bottom_edge = !self.out_h.is_multiple_of(8);
                if !has_right_edge && !has_bottom_edge {
                    FourTileMode::Plain
                } else if !has_right_edge && self.out_h % 8 == 4 {
                    FourTileMode::BottomHalfOnly
                } else {
                    FourTileMode::Edge { allow_dummy: false }
                }
            }
            _ => unreachable!("unsupported half-scale block count {}", self.nb),
        }
    }

    /// 4-tile FDCT+quantize gate mode for half-scale chroma blocks.
    pub fn halfscale_c_mode(&self) -> circuits_pixel::resize::FourTileMode {
        use circuits_pixel::resize::FourTileMode;
        let (out_cw, out_ch) = self.halfscale_chroma_dims();
        let has_right_edge = !out_cw.is_multiple_of(8);
        let has_bottom_edge = !out_ch.is_multiple_of(8);
        if !has_right_edge && !has_bottom_edge {
            FourTileMode::Plain
        } else if !has_right_edge && out_ch % 8 == 4 {
            FourTileMode::BottomHalfOnly
        } else {
            FourTileMode::Edge { allow_dummy: false }
        }
    }

    /// Output luma FDCT+quantize rows (`4 * out_mcus` for 4:2:0 outputs, including dummy luma
    /// blocks; `(nb - 2) * out_mcus` for half-scale outputs, i.e., `4 / 2 / 1` per output MCU
    /// for 4:2:0 / 4:2:2 / 4:4:4).
    pub fn fdct_y_rows(&self) -> usize {
        if self.is_requant() {
            0
        } else if self.filter.is_idct_scaled() {
            debug_assert!(matches!(self.nb, 3 | 4 | 6), "unsupported half-scale block count {}", self.nb);
            (self.nb - 2) * self.out_mcus()
        } else {
            4 * self.out_mcus()
        }
    }

    /// Output Cb (or shared Cb+Cr when `same_chroma_table`) FDCT+quantize rows.
    pub fn fdct_cb_rows(&self) -> usize {
        if self.is_requant() {
            0
        } else if self.same_chroma_table() {
            2 * self.out_mcus()
        } else {
            self.out_mcus()
        }
    }

    /// Output Cr FDCT+quantize rows (`0` when `same_chroma_table`, else `out_mcus`).
    pub fn fdct_cr_rows(&self) -> usize {
        if self.is_requant() || self.same_chroma_table() { 0 } else { self.out_mcus() }
    }

    /// Complete 16x16 output MCUs (four complete 8x8 source-MCU output tiles).
    pub fn full_out_mcus(&self) -> usize {
        if self.is_requant() { 0 } else { (self.out_w / 16) * (self.out_h / 16) }
    }

    /// Partial output MCUs along the right and/or bottom border.
    pub fn edge_out_mcus(&self) -> usize {
        if self.is_requant() { 0 } else { self.out_mcus() - self.full_out_mcus() }
    }

    /// `(has_right, has_bottom)` for output MCU `(ox, oy)`: whether its right 8 columns and
    /// bottom 8 rows are complete (`16 * ox + 16 <= out_w`, `16 * oy + 16 <= out_h`).
    pub fn out_mcu_shape(&self, ox: usize, oy: usize) -> (bool, bool) {
        (16 * ox + 16 <= self.out_w, 16 * oy + 16 <= self.out_h)
    }

    /// Valid output pixel dimensions `(vw, vh)` (`1..=16`) of output MCU `(ox, oy)`.
    pub fn out_mcu_pixels(&self, ox: usize, oy: usize) -> (usize, usize) {
        ((self.out_w - 16 * ox).min(16), (self.out_h - 16 * oy).min(16))
    }

    /// Output blocks (six per 4:2:0 output MCU of the box downscale; `nb` per output MCU of
    /// half-scale downscale and requantization).
    pub fn out_blocks(&self) -> usize {
        if self.is_requant() || self.filter.is_idct_scaled() {
            self.nb * self.out_mcus()
        } else {
            6 * self.out_mcus()
        }
    }

    /// Dequantization rows of block position `b`: for the box downscale, every window MCU and,
    /// for the chroma positions, the MCUs adjacent to the window; for half-scale downscale and
    /// requantization, every window MCU; for the scaled IDCT downscale the rows of
    /// [`Self::scaled_dq_rows`].
    pub fn dq_rows(&self, b: usize) -> usize {
        if self.filter.is_scaled() {
            self.scaled_dq_rows(b)
        } else if b >= self.nb {
            0
        } else if !self.is_requant() && !self.filter.is_idct_scaled() && b >= self.nb - 2 {
            self.win.count() + self.ring_mcus()
        } else {
            self.win.count()
        }
    }
}

/// The scaled IDCT downscale (factor 4 or 8) in terms of 4x4 sample tiles: every component's
/// scaled plane over the window's MCUs (`8 / factor` samples per source block side) is cut into
/// 4x4 tiles, one 128-bit word each; tile `(tx, ty)` of component `c` is "T `(c, tx, ty)`". An
/// output 8x8 block of component `c` at block position `(obx, oby)` of its output plane is the
/// four tiles `(2 obx + i, 2 oby + j)`, encoded by the half-scale 4-tile FDCT+quantize gate.
///
/// The tiles come from the dequantization rows (block-position kinds `0..3`):
/// - factor 4, kind `c` (`Y`, `Cb`, `Cr`): one `dequant_idct_2x2_quad` row per tile of
///   component `c`, decoding the 2x2 source blocks of the tile;
/// - factor 8, kind 0: one range-check row per window MCU (every coefficient of its blocks);
///   kind 1: one DC-group row per 4x4 group of window MCUs (anchored at the window's top-left
///   MCU), emitting the tiles of every component the group covers.
impl ResizePlan {
    /// Blocks per MCU `(h, v)` of component `c` (0 luma).
    pub fn comp_hv(&self, c: usize) -> (usize, usize) {
        if c == 0 { circuits_pixel::resize::luma_blocks_hv(self.nb) } else { (1, 1) }
    }

    /// Block position in the MCU of component `c`'s block `(bh, bv)` of that MCU.
    pub fn comp_block(&self, c: usize, bh: usize, bv: usize) -> usize {
        if c == 0 { bv * self.comp_hv(0).0 + bh } else { self.nb - 3 + c }
    }

    /// The tile grid `(columns, rows)` of component `c` over the window (partial tiles at the
    /// window's right and bottom count).
    pub fn scaled_t_grid(&self, c: usize) -> (usize, usize) {
        let (h, v) = self.comp_hv(c);
        let s = 8 / self.factor;
        ((self.win.w * h * s).div_ceil(4), (self.win.h * v * s).div_ceil(4))
    }

    /// The source block `(window MCU column, window MCU row, block position)` of component `c`'s
    /// block `(bx, by)` (block coordinates of the component relative to the window), or `None`
    /// outside the window.
    pub fn scaled_block(&self, c: usize, bx: usize, by: usize) -> Option<(usize, usize, usize)> {
        let (h, v) = self.comp_hv(c);
        let (mx, my) = (bx / h, by / v);
        (mx < self.win.w && my < self.win.h).then(|| (mx, my, self.comp_block(c, bx % h, by % v)))
    }

    /// The quad gate layout of component `c` at factor 4.
    pub fn scaled_quad_layout(&self, c: usize) -> circuits_pixel::resize::QuadLayout {
        use circuits_pixel::resize::QuadLayout;
        match (c, self.nb) {
            (0, 6) => QuadLayout::Mcu420,
            (0, 4) => QuadLayout::Pair422,
            _ => QuadLayout::Group { blk: self.comp_block(c, 0, 0) },
        }
    }

    /// The window MCUs `(column, row)` whose `dc_out` words feed the quad row of tile `(tx, ty)`
    /// of component `c` at factor 4, in the gate's `dc_out` order (`None` outside the window).
    pub fn scaled_quad_mcus(&self, c: usize, tx: usize, ty: usize) -> Vec<Option<(usize, usize)>> {
        use circuits_pixel::resize::QuadLayout;
        let at = |mx: usize, my: usize| (mx < self.win.w && my < self.win.h).then_some((mx, my));
        match self.scaled_quad_layout(c) {
            QuadLayout::Mcu420 => vec![at(tx, ty)],
            QuadLayout::Pair422 => vec![at(tx, 2 * ty), at(tx, 2 * ty + 1)],
            QuadLayout::Group { .. } => {
                vec![at(2 * tx, 2 * ty), at(2 * tx + 1, 2 * ty), at(2 * tx, 2 * ty + 1), at(2 * tx + 1, 2 * ty + 1)]
            }
        }
    }

    /// The 4x4 MCU groups `(columns, rows)` of the factor-8 DC rows.
    pub fn scaled_dc8_groups(&self) -> (usize, usize) {
        (self.win.w.div_ceil(4), self.win.h.div_ceil(4))
    }

    /// Rows of dequantization kind `b` of the scaled IDCT downscale.
    pub fn scaled_dq_rows(&self, b: usize) -> usize {
        match (self.factor, b) {
            (4, 0..=2) => {
                let (w, h) = self.scaled_t_grid(b);
                w * h
            }
            (8, 0) => self.win.count(),
            (8, 1) => {
                let (w, h) = self.scaled_dc8_groups();
                w * h
            }
            _ => 0,
        }
    }

    /// Input plus output words of a row of dequantization kind `b` of the scaled IDCT downscale.
    pub fn scaled_dq_io_words(&self, b: usize) -> usize {
        use circuits_pixel::resize::{DC8_IN_WORDS, TILE_4X4_WORDS, dc8_out_words, range_check_in_words};
        match (self.factor, b) {
            (4, 0..=2) => self.scaled_quad_layout(b).in_words() + TILE_4X4_WORDS,
            (8, 0) => range_check_in_words(self.nb),
            (8, 1) => DC8_IN_WORDS + dc8_out_words(self.nb),
            _ => 0,
        }
    }

    /// Output plane `(width, height)` of component `c` of a reduced-size IDCT downscale.
    pub fn idct_plane(&self, c: usize) -> (usize, usize) {
        if c == 0 { (self.out_w, self.out_h) } else { self.halfscale_chroma_dims() }
    }

    /// Output block `blk` of output MCU `(ox, oy)` of a reduced-size IDCT downscale: its
    /// component, its block position `(obx, oby)` in the component's output plane, and its
    /// valid size `(vw, vh)` (`None` for a dummy luma block wholly outside the plane).
    pub fn idct_out_block(&self, ox: usize, oy: usize, blk: usize) -> (usize, usize, usize, Option<(usize, usize)>) {
        let (h, v) = self.comp_hv(0);
        let (c, obx, oby) = if blk < h * v { (0, ox * h + blk % h, oy * v + blk / h) } else { (blk + 1 - h * v, ox, oy) };
        let (pw, ph) = self.idct_plane(c);
        let valid = (8 * obx < pw && 8 * oby < ph).then(|| ((pw - 8 * obx).min(8), (ph - 8 * oby).min(8)));
        (c, obx, oby, valid)
    }
}

/// One hidden source block whose quantized coefficients are published.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublishedBlock {
    /// Source MCU index in raster scan order.
    pub mcu: usize,
    /// Local block index within the source MCU.
    pub blk: usize,
}

/// Per-MCU publication metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct McuPub {
    /// Bitmask of published local blocks in this MCU (bit `b` set iff `(m, b)` is published).
    pub dc_mask: u8,
    /// Publication ordinal among MCUs with `dc_mask != 0`.
    pub dc_ord: Option<usize>,
}

/// Source of one 8x8 block in the published output JPEG scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputSlot {
    /// Copied verbatim from `EditPublic::blocks[idx]`.
    Published(usize),
    /// Replaced with [`REDACTED_BLOCK`].
    Constant,
}

/// Resolved edit plan mapping the hidden coefficient grid to published blocks and output JPEG
/// blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditPlan {
    pub edit: Edit,
    /// Output pixel region in original-image coordinates.
    pub region: CropRect,
    /// Output region in output-MCU coordinates (8x8 blocks if grayscale, source MCUs if color).
    pub out_rect: McuRect,
    pub grayscale: bool,
    /// Published blocks in canonical ascending `(mcu, blk)` order.
    pub published: Vec<PublishedBlock>,
    /// Per source MCU publication metadata (length `mcu_count`).
    pub by_mcu: Vec<McuPub>,
    /// Index in `published` for `(m, blk)` at `m * nb + blk`, or `None` if hidden.
    pub block_pub_idx: Vec<Option<usize>>,
    /// Number of source MCUs with at least one published block.
    pub published_mcus: usize,
    /// Output JPEG blocks in output scan order.
    pub output_slots: Vec<OutputSlot>,
    /// The downscale, for the pixel-domain edit (then `published` is empty and every output
    /// block is public, in output scan order).
    pub resize: Option<ResizePlan>,
}

impl EditPlan {
    fn rotation(&self) -> Option<jpeg_ref::rotate::Rotation> {
        use jpeg_ref::rotate::Rotation;
        match self.edit.rotate {
            Some(90) => Some(Rotation::R90),
            Some(180) => Some(Rotation::R180),
            Some(270) => Some(Rotation::R270),
            _ => None,
        }
    }

    /// Sorted list of distinct partial `dc_mask` values (`0 < mask < (1 << nb) - 1`) and how
    /// many source MCUs use each mask. Empty for color edits (every published MCU publishes all
    /// its blocks directly via `dc_out`).
    pub fn partial_dc_masks(&self, nb: usize) -> Vec<(u8, usize)> {
        let all_mask = ((1u16 << nb) - 1) as u8;
        let mut counts = [0usize; 256];
        for m in &self.by_mcu {
            if m.dc_mask != 0 && m.dc_mask != all_mask {
                counts[m.dc_mask as usize] += 1;
            }
        }
        counts.iter().enumerate().filter(|&(_, &c)| c > 0).map(|(m, &c)| (m as u8, c)).collect()
    }

    /// Number of redacted (constant-filled) 8x8 blocks in the output JPEG.
    pub fn redacted_block_count(&self) -> usize {
        self.output_slots.iter().filter(|&&s| s == OutputSlot::Constant).count()
    }

    /// Number of public coefficient blocks: the published source blocks, or for the resize
    /// every output block.
    pub fn public_blocks(&self) -> usize {
        match &self.resize {
            Some(r) => r.out_blocks(),
            None => self.published.len(),
        }
    }

    /// Deterministic header (SOI through end of SOS) of the published output JPEG. For the
    /// box resize, forces 4:2:0 sampling; for half-scale resize and requantization, preserves the
    /// source's sampling.
    pub fn output_header(&self, p: &DecodeParams) -> Vec<u8> {
        if let Some(r) = &self.resize {
            let dims = CropRect { x: 0, y: 0, w: r.out_w, h: r.out_h };
            let tables = r.new_tables().then_some(&r.tables);
            let keep_sampling = r.is_requant() || r.filter.is_idct_scaled();
            return match (keep_sampling, tables) {
                (false, t) => resize_header(p, &dims, t),
                (true, Some(t)) => color_header_tables(p, &dims, t),
                (true, None) => color_header(p, &dims),
            };
        }
        if let Some(angle) = self.edit.rotate {
            let mut region = self.region;
            if angle != 180 { std::mem::swap(&mut region.w, &mut region.h); }
            let mut header = color_header(p, &region);
            if angle != 180 {
                let mut pos = 2;
                while pos + 4 <= header.len() {
                    let marker = header[pos + 1];
                    let len = u16::from_be_bytes([header[pos + 2], header[pos + 3]]) as usize;
                    if marker == DQT {
                        let mut i = pos + 4;
                        while i < pos + 2 + len {
                            let mut table = [0u16; 64];
                            for z in 0..64 { table[z] = header[i + 1 + z] as u16; }
                            let table = jpeg_ref::rotate::transpose_table(&table);
                            for z in 0..64 { header[i + 1 + z] = table[z] as u8; }
                            i += 65;
                        }
                    } else if marker == SOF0 {
                        let n = header[pos + 9] as usize;
                        for i in 0..n {
                            let hv = &mut header[pos + 11 + 3 * i];
                            *hv = hv.rotate_left(4);
                        }
                    }
                    pos += 2 + len;
                }
            }
            return header;
        }
        if self.grayscale { grayscale_header(p, &self.region) } else { color_header(p, &self.region) }
    }

    /// Assemble the output JPEG's quantized blocks in output scan order from the published blocks.
    pub fn assemble_blocks(&self, published_blocks: &[[i16; 64]]) -> Result<Vec<[i16; 64]>, String> {
        if published_blocks.len() != self.public_blocks() {
            return Err(format!("{} published blocks, expected {}", published_blocks.len(), self.public_blocks()));
        }
        if self.resize.is_some() {
            return Ok(published_blocks.to_vec());
        }
        self.output_slots.iter().map(|&slot| {
            let block = match slot {
                OutputSlot::Published(idx) => published_blocks[idx],
                OutputSlot::Constant => REDACTED_BLOCK,
            };
            match self.rotation() {
                Some(r) => r.block(&block).map_err(str::to_owned),
                None => Ok(block),
            }
        }).collect()
    }

    /// Write the edited baseline JPEG from the published coefficient blocks (reordering blocks and
    /// re-deriving DC differences from predictor 0 as required).
    pub fn write_jpeg(&self, p: &DecodeParams, published_blocks: &[[i16; 64]]) -> Result<Vec<u8>, String> {
        let blocks = self.assemble_blocks(published_blocks)?;
        let mut file = self.output_header(p);
        let mut skeleton = file.clone();
        skeleton.extend([0xFF, 0xD9]);
        let parsed = parse_jpeg(&skeleton).map_err(|e| format!("edited header: {e}"))?;
        let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&parsed)).map_err(|e| format!("encode: {e}"))?;
        file.extend(restuff_ecs(&enc.bytes, &[]));
        file.extend([0xFF, 0xD9]);
        Ok(file)
    }

    /// The published blocks (in `self.published` order) read off a published edited JPEG, so a
    /// verifier needs only the published file: every output slot of a published block gives
    /// that block; then [`Self::check_file`] checks the whole file against them (header,
    /// constant redacted blocks, nothing else in the file).
    pub fn published_from_file(&self, file: &[u8], p: &DecodeParams) -> Result<Vec<[i16; 64]>, String> {
        let want_header = self.output_header(p);
        if file.len() < want_header.len() || file[..want_header.len()] != want_header[..] {
            return Err("the published header differs from the expected edit header".into());
        }
        let parsed = parse_jpeg(file).map_err(|e| format!("published file: {e}"))?;
        if parsed.ecs_range.start != want_header.len() {
            return Err("the published file has segments besides the expected edit header".into());
        }
        if parsed.trailing_bytes != 0 {
            return Err("bytes after EOI in the published file".into());
        }
        let decoded = decode_ecs(file, &parsed).map_err(|e| format!("published file: {e}"))?;
        if decoded.blocks.len() != self.output_slots.len() {
            return Err(format!(
                "the published file has {} blocks, the edit outputs {}",
                decoded.blocks.len(),
                self.output_slots.len()
            ));
        }
        let mut blocks: Vec<Option<[i16; 64]>> = vec![None; self.public_blocks()];
        for (slot, blk) in self.output_slots.iter().zip(&decoded.blocks) {
            if let OutputSlot::Published(idx) = *slot {
                let source = match self.rotation() {
                    Some(r) => r.inverse().block(blk).map_err(str::to_owned)?,
                    None => *blk,
                };
                if blocks[idx].replace(source).is_some() {
                    return Err("a published block occurs twice in the output".into());
                }
            }
        }
        let blocks: Vec<[i16; 64]> =
            blocks.into_iter().collect::<Option<_>>().ok_or("a published block is missing from the output")?;
        let want_blocks = self.assemble_blocks(&blocks)?;
        if decoded.blocks != want_blocks {
            return Err("the published file does not decode to the expected edited coefficients".into());
        }
        let canonical = self.write_jpeg(p, &blocks)?;
        if file != canonical.as_slice() {
            return Err(
                "the published file is not the canonical baseline JPEG encoding of its coefficients"
                    .into(),
            );
        }
        Ok(blocks)
    }

    /// Verifier's check of a published edited JPEG: exact deterministic header, no extra segments
    /// or trailing bytes, `jpeg_ref` decodes its blocks to `assemble_blocks(published_blocks)`,
    /// and `file` is byte-for-byte equal to the canonical reference encoding [`Self::write_jpeg`].
    pub fn check_file(&self, file: &[u8], p: &DecodeParams, published_blocks: &[[i16; 64]]) -> Result<(), String> {
        let want_blocks = self.assemble_blocks(published_blocks)?;
        let parsed = parse_jpeg(file).map_err(|e| format!("published file: {e}"))?;
        let want_header = self.output_header(p);
        if file.len() < want_header.len() || file[..want_header.len()] != want_header[..] {
            return Err("the published header differs from the expected edit header".into());
        }
        if parsed.ecs_range.start != want_header.len() {
            return Err("the published file has segments besides the expected edit header".into());
        }
        if parsed.trailing_bytes != 0 {
            return Err("bytes after EOI in the published file".into());
        }
        let decoded = decode_ecs(file, &parsed).map_err(|e| format!("published file: {e}"))?;
        if decoded.blocks != want_blocks {
            return Err("the published file does not decode to the expected edited coefficients".into());
        }
        let canonical = self.write_jpeg(p, published_blocks)?;
        if file != canonical.as_slice() {
            return Err(
                "the published file is not the canonical baseline JPEG encoding of its coefficients"
                    .into(),
            );
        }
        Ok(())
    }
}

/// Validate a pixel rectangle against the image bounds and grid unit `(unit_w, unit_h)`.
fn validate_rect(r: CropRect, p: &DecodeParams, unit_w: usize, unit_h: usize, what: &str) -> Result<McuRect, String> {
    if r.w == 0
        || r.h == 0
        || r.x.checked_add(r.w).is_none_or(|e| e > p.width)
        || r.y.checked_add(r.h).is_none_or(|e| e > p.height)
    {
        return Err(format!("{what} {r:?} is empty or leaves the {}x{} image", p.width, p.height));
    }
    let aligned = |o: usize, l: usize, unit: usize, full: usize| o.is_multiple_of(unit) && (l.is_multiple_of(unit) || o + l == full);
    if !aligned(r.x, r.w, unit_w, p.width) || !aligned(r.y, r.h, unit_h, p.height) {
        return Err(format!("{what} {r:?} is not aligned to the {unit_w}x{unit_h} grid"));
    }
    Ok(McuRect { x0: r.x / unit_w, y0: r.y / unit_h, w: r.w.div_ceil(unit_w), h: r.h.div_ceil(unit_h) })
}

/// Single-component baseline grayscale JPEG header carrying only component 0's quantization and
/// luminance Annex K Huffman tables (preserving exact source table IDs when the source is pure
/// Annex K, and canonicalizing to `(0, 0)` Annex K otherwise), `1x1` sampling, and the output
/// dimensions.
fn grayscale_header(p: &DecodeParams, region: &CropRect) -> Vec<u8> {
    let source_is_annex_k = p.parsed.is_pure_annex_k();
    let sof = &p.parsed.sof;
    let sos = &p.parsed.sos;
    let y_sof = &sof.components[0];
    let y_sos = &sos.components[0];
    let dqt = p.parsed.dqt[y_sof.quant_table_id as usize].as_ref().expect("Y DQT present");

    let mut out = vec![0xFF, 0xD8];
    // DQT: 8-bit luminance table.
    let dqt_len: u16 = 2 + 1 + 64;
    out.extend([0xFF, DQT]);
    out.extend(dqt_len.to_be_bytes());
    out.push(y_sof.quant_table_id);
    out.extend(dqt.values_zigzag.iter().map(|&v| v as u8));
    // SOF0: 1 component, canonical component ID 1, 1x1 sampling, output pixel dimensions.
    let sof_len: u16 = 2 + 6 + 3;
    out.extend([0xFF, SOF0]);
    out.extend(sof_len.to_be_bytes());
    out.push(8);
    out.extend((region.h as u16).to_be_bytes());
    out.extend((region.w as u16).to_be_bytes());
    out.push(1);
    out.extend([1, 0x11, y_sof.quant_table_id]);
    // DHT + SOS: preserve original luminance DHT segments verbatim for Annex K sources; emit
    // canonical Annex K luminance tables `(0x00, 0x10)` when source tables are custom.
    let sos_td_ta = if source_is_annex_k {
        let dht_dc = p.parsed.dht_dc[y_sos.dc_table_id as usize].as_ref().expect("Y DC DHT present");
        let dht_ac = p.parsed.dht_ac[y_sos.ac_table_id as usize].as_ref().expect("Y AC DHT present");
        for (tc, tbl) in [(0u8, dht_dc), (1u8, dht_ac)] {
            let len = (2 + 1 + 16 + tbl.huffval.len()) as u16;
            out.extend([0xFF, DHT]);
            out.extend(len.to_be_bytes());
            out.push((tc << 4) | tbl.id);
            out.extend_from_slice(&tbl.bits);
            out.extend_from_slice(&tbl.huffval);
        }
        (y_sos.dc_table_id << 4) | y_sos.ac_table_id
    } else {
        for (tc_th, bits, vals) in [
            (0x00u8, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
            (0x10u8, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
        ] {
            let len = (2 + 1 + 16 + vals.len()) as u16;
            out.extend([0xFF, DHT]);
            out.extend(len.to_be_bytes());
            out.push(tc_th);
            out.extend_from_slice(bits);
            out.extend_from_slice(vals);
        }
        0x00
    };
    // SOS: 1 component (canonical ID 1), baseline spectral/approximation parameters.
    let sos_len: u16 = 2 + 1 + 2 + 3;
    out.extend([0xFF, SOS]);
    out.extend(sos_len.to_be_bytes());
    out.push(1);
    out.push(1);
    out.push(sos_td_ta);
    out.extend([0x00, 0x3F, 0x00]);
    out
}

/// Parse `x,y,w,h[;x,y,w,h...]` into a non-empty list of at most [`MAX_REDACT_RECTS`] rectangles.
pub fn parse_rect_list(s: &str) -> Result<Vec<CropRect>, String> {
    if s.trim().is_empty() {
        return Err("empty rectangle list".into());
    }
    let parts: Vec<&str> = s.split(';').collect();
    if parts.len() > MAX_REDACT_RECTS {
        return Err(format!(
            "redaction rectangle count {} exceeds maximum {MAX_REDACT_RECTS}",
            parts.len()
        ));
    }
    parts.into_iter().map(|part| CropRect::parse(part.trim())).collect()
}
