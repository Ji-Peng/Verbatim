//! Lossless transforms of quantized JPEG coefficient blocks.

use crate::idct::ZIGZAG_TO_NATURAL;

/// Clockwise rotation by a multiple of 90 degrees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rotation {
    R90,
    R180,
    R270,
}

impl Rotation {
    /// The inverse rotation.
    pub const fn inverse(self) -> Self {
        match self {
            Self::R90 => Self::R270,
            Self::R180 => Self::R180,
            Self::R270 => Self::R90,
        }
    }

    /// Transform a zig-zag ordered block, including its absolute DC coefficient.
    pub fn block(self, input: &[i16; 64]) -> Result<[i16; 64], &'static str> {
        let mut natural = [0i16; 64];
        for (z, &n) in ZIGZAG_TO_NATURAL.iter().enumerate() {
            natural[n] = input[z];
        }
        let mut out = [0i16; 64];
        for (z, &n) in ZIGZAG_TO_NATURAL.iter().enumerate() {
            let (row, col) = (n / 8, n % 8);
            let (source, negate) = match self {
                Self::R90 => (col * 8 + row, col % 2 != 0),
                Self::R180 => (n, (row + col) % 2 != 0),
                Self::R270 => (col * 8 + row, row % 2 != 0),
            };
            out[z] = if negate {
                natural[source]
                    .checked_neg()
                    .ok_or("coefficient cannot be negated")?
            } else {
                natural[source]
            };
        }
        Ok(out)
    }
}

/// Transpose a zig-zag ordered quantization table.
pub fn transpose_table(input: &[u16; 64]) -> [u16; 64] {
    let mut natural = [0u16; 64];
    for (z, &n) in ZIGZAG_TO_NATURAL.iter().enumerate() {
        natural[n] = input[z];
    }
    let mut out = [0u16; 64];
    for (z, &n) in ZIGZAG_TO_NATURAL.iter().enumerate() {
        out[z] = natural[(n % 8) * 8 + n / 8];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::idct::dequantize_and_idct;

    #[test]
    fn rotations_compose() {
        let block = std::array::from_fn(|i| i as i16 - 32);
        let once = Rotation::R90.block(&block).unwrap();
        let twice = Rotation::R90.block(&once).unwrap();
        assert_eq!(twice, Rotation::R180.block(&block).unwrap());
        let third = Rotation::R90.block(&twice).unwrap();
        assert_eq!(third, Rotation::R270.block(&block).unwrap());
        assert_eq!(Rotation::R90.block(&third).unwrap(), block);
    }

    #[test]
    fn rotated_pixels_for_dc_blocks() {
        let mut block = [0; 64];
        block[0] = 80;
        block[1] = 3;
        let table = std::array::from_fn(|i| (i + 1) as u16);
        let src = dequantize_and_idct(&block, &table);
        let dst = dequantize_and_idct(
            &Rotation::R90.block(&block).unwrap(),
            &transpose_table(&table),
        );
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(dst[y * 8 + x], src[(7 - x) * 8 + y]);
            }
        }
    }

    #[test]
    fn rotated_444_image_pixels() {
        use crate::entropy::{encode_tokens, restuff_ecs, EncodeTables};
        use crate::parse::{parse_jpeg, ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS,
            ANNEX_K_AC_LUMINANCE_BITS, ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS,
            ANNEX_K_DC_CHROMINANCE_VALS, ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS};
        fn image(width: u16, height: u16, table: &[u16; 64], blocks: &[[i16; 64]]) -> Vec<u8> {
            let mut hdr = vec![0xff, 0xd8, 0xff, 0xdb, 0, 67, 0];
            hdr.extend(table.iter().map(|&x| x as u8));
            hdr.extend([0xff, 0xc0, 0, 17, 8]);
            hdr.extend(height.to_be_bytes());
            hdr.extend(width.to_be_bytes());
            hdr.extend([3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);
            for (id, bits, vals) in [
                (0x00, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
                (0x01, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS[..]),
                (0x10, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
                (0x11, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS[..]),
            ] {
                hdr.extend([0xff, 0xc4]);
                hdr.extend(((19 + vals.len()) as u16).to_be_bytes());
                hdr.push(id);
                hdr.extend(bits);
                hdr.extend(vals);
            }
            hdr.extend([0xff, 0xda, 0, 12, 3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0]);
            let mut skeleton = hdr.clone();
            skeleton.extend([0xff, 0xd9]);
            let parsed = parse_jpeg(&skeleton).unwrap();
            let encoded = encode_tokens(blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
            hdr.extend(restuff_ecs(&encoded.bytes, &[]));
            hdr.extend([0xff, 0xd9]);
            hdr
        }
        let table = std::array::from_fn(|i| (i % 32 + 1) as u16);
        let mut blocks = vec![[0i16; 64]; 6];
        blocks[0][0] = -160;
        blocks[3][0] = 160;
        let source = crate::decode(&image(16, 8, &table, &blocks)).unwrap();
        let rotated: Vec<_> = blocks.iter().map(|b| Rotation::R90.block(b).unwrap()).collect();
        let result = crate::decode(&image(8, 16, &transpose_table(&table), &rotated)).unwrap();
        for y in 0..16usize {
            for x in 0..8usize {
                let src = ((7 - x) * 16 + y) * 3;
                let dst = (y * 8 + x) * 3;
                assert_eq!(&result.data[dst..dst + 3], &source.data[src..src + 3]);
            }
        }
    }

}
