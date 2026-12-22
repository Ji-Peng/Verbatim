//! Byte-range exclusion parsing and slicing (C2PA data-hash binding).

use std::fmt;

/// Half-open byte range `[start, start + len)` excluded before hashing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ByteRange {
    pub start: usize,
    pub len: usize,
}

impl ByteRange {
    pub fn end(self) -> Option<usize> {
        self.start.checked_add(self.len)
    }
}

/// Error parsing or applying byte-range exclusions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExclusionError {
    InvalidFormat(String),
    OutOfBounds {
        range: ByteRange,
        file_len: usize,
    },
    Overlapping {
        first: ByteRange,
        second: ByteRange,
    },
}

impl fmt::Display for ExclusionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFormat(s) => write!(f, "invalid exclusion spec {s:?} (expected start:len)"),
            Self::OutOfBounds { range, file_len } => write!(
                f,
                "exclusion {}:{} exceeds file length {file_len}",
                range.start, range.len
            ),
            Self::Overlapping { first, second } => write!(
                f,
                "overlapping exclusions {}:{} and {}:{}",
                first.start, first.len, second.start, second.len
            ),
        }
    }
}

impl std::error::Error for ExclusionError {}

/// Parse a comma-separated list of `start:len` byte ranges.
pub fn parse_exclusions(spec: &str) -> Result<Vec<ByteRange>, ExclusionError> {
    let mut out = Vec::new();
    for item in spec.split(',') {
        let item = item.trim();
        if item.is_empty() {
            continue;
        }
        let (s_str, l_str) = item
            .split_once(':')
            .ok_or_else(|| ExclusionError::InvalidFormat(item.to_string()))?;
        let start = s_str
            .trim()
            .parse::<usize>()
            .map_err(|_| ExclusionError::InvalidFormat(item.to_string()))?;
        let len = l_str
            .trim()
            .parse::<usize>()
            .map_err(|_| ExclusionError::InvalidFormat(item.to_string()))?;
        out.push(ByteRange { start, len });
    }
    Ok(out)
}

/// Return a copy of `data` with all specified byte ranges removed.
///
/// Ranges may be passed in any order; they are validated to lie within
/// `data.len()` and not overlap.
pub fn apply_exclusions(
    data: &[u8],
    exclusions: &[ByteRange],
) -> Result<Vec<u8>, ExclusionError> {
    if exclusions.is_empty() {
        return Ok(data.to_vec());
    }
    let mut sorted = exclusions.to_vec();
    sorted.sort_unstable();

    let mut excluded_total = 0usize;
    let mut prev: Option<ByteRange> = None;
    for &r in &sorted {
        let end = r.end().ok_or(ExclusionError::OutOfBounds {
            range: r,
            file_len: data.len(),
        })?;
        if end > data.len() {
            return Err(ExclusionError::OutOfBounds {
                range: r,
                file_len: data.len(),
            });
        }
        if let Some(p) = prev
            && r.start < p.end().unwrap()
        {
            return Err(ExclusionError::Overlapping {
                first: p,
                second: r,
            });
        }
        excluded_total += r.len;
        prev = Some(r);
    }

    let mut out = Vec::with_capacity(data.len() - excluded_total);
    let mut cursor = 0usize;
    for r in sorted {
        out.extend_from_slice(&data[cursor..r.start]);
        cursor = r.start + r.len;
    }
    out.extend_from_slice(&data[cursor..]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_apply_exclusions_works() {
        let data = b"0123456789abcdef";
        let excl = parse_exclusions("10:2,2:3").unwrap();
        let sliced = apply_exclusions(data, &excl).unwrap();
        assert_eq!(sliced, b"0156789cdef");
    }

    #[test]
    fn rejects_overlap_and_oob() {
        let data = b"0123456789";
        assert!(matches!(
            apply_exclusions(data, &[ByteRange { start: 2, len: 4 }, ByteRange { start: 5, len: 2 }]),
            Err(ExclusionError::Overlapping { .. })
        ));
        assert!(matches!(
            apply_exclusions(data, &[ByteRange { start: 8, len: 3 }]),
            Err(ExclusionError::OutOfBounds { .. })
        ));
    }
}
