//! Public tone curves: a 256-entry 8-bit lookup table `T` applied to every decoded luma sample
//! (the `Y` component plane; `Cb` and `Cr` are unchanged).
//!
//! A tone curve is given either as an explicit table or by one of the parametric forms below.
//! Each form converts to `T` by an exact integer formula: values are rounded half up (towards
//! `+inf` at exact ties) and clamped to `[0, 255]` (`clamp(v) = min(255, max(0, v))`). For an
//! input sample `x in 0..=255`:
//!
//! - `brightness:B` (`B` an integer in `-255..=255`): `T[x] = clamp(x + B)`.
//! - `contrast:N/D` (`N` and `D` in `1..=255`), a linear stretch about 128 with slope `N / D`:
//!   `T[x] = clamp(floor((2 N (x - 128) + D) / (2 D)) + 128)` (floor division).
//! - `levels:L/H` (`0 <= L < H <= 255`), mapping `L` to 0 and `H` to 255:
//!   `T[x] = clamp(floor((2 * 255 (x - L) + (H - L)) / (2 (H - L))))`.
//! - `gamma:N/D` (`N` and `D` in `1..=7`), the power law `255 (x / 255)^(N / D)` rounded half
//!   up: `T[x] = #{ t in 1..=255 : (2 t - 1)^D * 255^N <= x^N * 510^D }`, an exact integer count
//!   in `u128` (both sides stay below `2^120`), so no floating point enters the table;
//!   `T[0] = 0` and `T[255] = 255`. An exponent below 1 brightens, above 1 darkens.
//! - `lut:` an explicit table of 256 integers in `0..=255` (`T[0], ..., T[255]`).
//!
//! The edit applies `T` in the decoder's sample domain: the requantization's raw-data path
//! (dequantize, `islow` IDCT with level shift and clamping, `T` on luma samples, `islow` FDCT,
//! quantize; see [`crate::resize::tone_requantize_window_blocks`]) and the half-scale
//! downscale (`T` on the half-scale luma plane before its FDCT; see
//! [`crate::resize::resize_halfscale_window_blocks_tone`]).

use crate::error::JpegError;

/// A 256-entry 8-bit lookup table.
pub type ToneLut = [u8; 256];

/// A parsed tone-curve specification (see the module documentation for the formulas).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToneSpec {
    Brightness(i32),
    Contrast { num: u32, den: u32 },
    Levels { lo: u8, hi: u8 },
    Gamma { num: u32, den: u32 },
    Lut(Box<ToneLut>),
}

fn clamp8(v: i64) -> u8 {
    v.clamp(0, 255) as u8
}

fn bad(msg: String) -> JpegError {
    JpegError::EditRule(msg)
}

fn parse_ratio(s: &str, what: &str, num_range: (u32, u32), den_range: (u32, u32)) -> Result<(u32, u32), JpegError> {
    let (n, d) = s.split_once('/').unwrap_or((s, "1"));
    let n: u32 = n.trim().parse().map_err(|_| bad(format!("bad {what} numerator {n:?}")))?;
    let d: u32 = d.trim().parse().map_err(|_| bad(format!("bad {what} denominator {d:?}")))?;
    if !(num_range.0..=num_range.1).contains(&n) || !(den_range.0..=den_range.1).contains(&d) {
        return Err(bad(format!(
            "{what} {n}/{d} outside numerator {}..={} or denominator {}..={}",
            num_range.0, num_range.1, den_range.0, den_range.1
        )));
    }
    Ok((n, d))
}

/// Parse the 256 entries of an explicit table: integers in `0..=255` separated by commas or
/// whitespace.
pub fn parse_lut_values(text: &str) -> Result<ToneLut, JpegError> {
    let vals: Vec<u8> = text
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<u8>().map_err(|_| bad(format!("tone table entry {t:?} is not an integer in 0..=255"))))
        .collect::<Result<_, _>>()?;
    let n = vals.len();
    vals.try_into().map_err(|_| bad(format!("tone table has {n} entries, expected 256")))
}

impl ToneSpec {
    /// Parse `brightness:B`, `contrast:N/D`, `levels:L/H`, `gamma:N/D` or `lut:v0,...,v255`
    /// (inline values; reading a table from a file is the caller's).
    pub fn parse(spec: &str) -> Result<Self, JpegError> {
        let (kind, arg) = spec
            .split_once(':')
            .ok_or_else(|| bad(format!("tone spec {spec:?} is not kind:value")))?;
        match kind.trim().to_ascii_lowercase().as_str() {
            "brightness" => {
                let b: i32 = arg.trim().parse().map_err(|_| bad(format!("bad brightness {arg:?}")))?;
                if !(-255..=255).contains(&b) {
                    return Err(bad(format!("brightness {b} outside -255..=255")));
                }
                Ok(Self::Brightness(b))
            }
            "contrast" => {
                let (num, den) = parse_ratio(arg, "contrast", (1, 255), (1, 255))?;
                Ok(Self::Contrast { num, den })
            }
            "levels" => {
                let (l, h) = arg.split_once('/').ok_or_else(|| bad(format!("levels {arg:?} is not L/H")))?;
                let lo: u8 = l.trim().parse().map_err(|_| bad(format!("bad levels low {l:?}")))?;
                let hi: u8 = h.trim().parse().map_err(|_| bad(format!("bad levels high {h:?}")))?;
                if lo >= hi {
                    return Err(bad(format!("levels {lo}/{hi} need low < high")));
                }
                Ok(Self::Levels { lo, hi })
            }
            "gamma" => {
                let (num, den) = parse_ratio(arg, "gamma", (1, 7), (1, 7))?;
                Ok(Self::Gamma { num, den })
            }
            "lut" => Ok(Self::Lut(Box::new(parse_lut_values(arg)?))),
            other => Err(bad(format!(
                "unknown tone kind {other:?} (expected brightness, contrast, levels, gamma or lut)"
            ))),
        }
    }

    /// The lookup table `T` of this specification.
    pub fn lut(&self) -> ToneLut {
        match self {
            Self::Brightness(b) => std::array::from_fn(|x| clamp8(x as i64 + *b as i64)),
            Self::Contrast { num, den } => {
                let (n, d) = (*num as i64, *den as i64);
                std::array::from_fn(|x| clamp8((2 * n * (x as i64 - 128) + d).div_euclid(2 * d) + 128))
            }
            Self::Levels { lo, hi } => {
                let (l, r) = (*lo as i64, (*hi - *lo) as i64);
                std::array::from_fn(|x| clamp8((2 * 255 * (x as i64 - l) + r).div_euclid(2 * r)))
            }
            Self::Gamma { num, den } => gamma_lut(*num, *den),
            Self::Lut(t) => **t,
        }
    }
}

/// `T[x] = #{ t in 1..=255 : (2t - 1)^den 255^num <= x^num 510^den }` (`num, den <= 7`).
fn gamma_lut(num: u32, den: u32) -> ToneLut {
    debug_assert!((1..=7).contains(&num) && (1..=7).contains(&den));
    let lhs: Vec<u128> = (1..=255u128).map(|t| (2 * t - 1).pow(den) * 255u128.pow(num)).collect();
    std::array::from_fn(|x| {
        let rhs = (x as u128).pow(num) * 510u128.pow(den);
        lhs.iter().filter(|&&l| l <= rhs).count() as u8
    })
}

/// Whether `t` is the identity table.
pub fn is_identity(t: &ToneLut) -> bool {
    t.iter().enumerate().all(|(x, &y)| x == y as usize)
}

/// Apply `t` to every sample of `plane` in place.
pub fn apply_lut(plane: &mut [u8], t: &ToneLut) {
    for v in plane {
        *v = t[*v as usize];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formulas() {
        let b = ToneSpec::parse("brightness:20").unwrap().lut();
        assert_eq!((b[0], b[100], b[240], b[255]), (20, 120, 255, 255));
        let c = ToneSpec::parse("contrast:3/2").unwrap().lut();
        // 128 + (x - 128) * 1.5 rounded half up: x = 129 -> 129.5 -> 130; x = 127 -> 126.5 -> 127.
        assert_eq!((c[128], c[129], c[127], c[0], c[255]), (128, 130, 127, 0, 255));
        let b = ToneSpec::parse("brightness:+32").unwrap().lut();
        assert_eq!((b[0], b[223], b[224], b[255]), (32, 255, 255, 255));
        let l = ToneSpec::parse("levels:16/235").unwrap().lut();
        assert_eq!((l[16], l[235], l[0], l[255]), (0, 255, 0, 255));
        let g = ToneSpec::parse("gamma:1/1").unwrap().lut();
        assert!(is_identity(&g));
        let g = ToneSpec::parse("gamma:1/2").unwrap().lut();
        // 255 sqrt(v / 255) rounded half up: v = 1 -> 15.97 -> 16; 64 -> 127.75 -> 128;
        // 128 -> 180.67 -> 181.
        assert_eq!((g[0], g[1], g[64], g[128], g[255]), (0, 16, 128, 181, 255));
        let g7 = ToneSpec::parse("gamma:7/1").unwrap().lut();
        assert_eq!((g7[0], g7[255]), (0, 255));
        let g2 = ToneSpec::parse("gamma:2").unwrap().lut();
        // 255 * (128 / 255)^2 = 64.25 -> 64.
        assert_eq!(g2[128], 64);
        assert!(ToneSpec::parse("brightness:300").is_err());
        assert!(ToneSpec::parse("levels:20/10").is_err());
        assert!(ToneSpec::parse("levels:10,20").is_err());
        assert!(ToneSpec::parse("gamma:0/1").is_err());
        assert!(ToneSpec::parse("gamma:8/1").is_err());
        assert!(ToneSpec::parse("contrast:0/1").is_err());
        assert!(ToneSpec::parse("contrast:256/1").is_err());
        assert!(ToneSpec::parse("lut:1,2,3").is_err());
        let ident: String = (0..256).map(|v| v.to_string()).collect::<Vec<_>>().join(",");
        assert!(is_identity(&ToneSpec::parse(&format!("lut:{ident}")).unwrap().lut()));
    }
}
