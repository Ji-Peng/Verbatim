//! Huffman tables as circuit parameters.
//!
//! A table maps a symbol byte to its canonical code (right-aligned bits, length). The circuits
//! read the table at build time: each defined symbol becomes the constant coefficients of the
//! linear forms that produce code bits, token length and mask; an undefined symbol that the
//! circuit can still form is asserted to never occur.

use jpeg_ref::parse::{
    ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
    ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
    ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS,
};

/// One canonical Huffman table: `codes[symbol] = Some((code, length))`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HuffTable {
    pub codes: [Option<(u16, u8)>; 256],
}

impl HuffTable {
    /// Canonical code assignment of T.81 Annex C from the BITS and HUFFVAL lists, returning
    /// `Err` if the table is oversubscribed, assigns the reserved all-ones codeword (`2^len - 1`),
    /// repeats a symbol, or has mismatched lengths.
    pub fn try_from_bits_vals(bits: &[u8; 16], vals: &[u8]) -> Result<Self, String> {
        let mut codes = [None; 256];
        let mut code: u32 = 0;
        let mut idx = 0usize;
        for len in 1..=16u8 {
            for _ in 0..bits[len as usize - 1] {
                if code >= (1u32 << len) - 1 {
                    return Err(format!(
                        "oversubscribed or all-ones Huffman table at length {len}"
                    ));
                }
                let &sym = vals.get(idx).ok_or_else(|| "BITS and HUFFVAL disagree".to_string())?;
                if codes[sym as usize].is_some() {
                    return Err(format!("Huffman symbol 0x{sym:02X} listed twice"));
                }
                codes[sym as usize] = Some((code as u16, len));
                code += 1;
                idx += 1;
            }
            code <<= 1;
        }
        if idx != vals.len() {
            return Err("BITS and HUFFVAL disagree".into());
        }
        Ok(Self { codes })
    }

    /// Canonical code assignment of T.81 Annex C from the BITS and HUFFVAL lists.
    pub fn from_bits_vals(bits: &[u8; 16], vals: &[u8]) -> Self {
        Self::try_from_bits_vals(bits, vals).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn code(&self, symbol: u8) -> Option<(u16, u8)> {
        self.codes[symbol as usize]
    }

    /// The same table with one symbol removed (used to test the undefined-symbol rule).
    pub fn without(&self, symbol: u8) -> Self {
        let mut t = self.clone();
        t.codes[symbol as usize] = None;
        t
    }
}

/// The DC and AC table used by the blocks of one component.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ComponentTables {
    pub dc: HuffTable,
    pub ac: HuffTable,
}

impl ComponentTables {
    /// Annex K tables K.3 and K.5 (luminance).
    pub fn annex_k_luminance() -> Self {
        Self {
            dc: HuffTable::from_bits_vals(&ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS),
            ac: HuffTable::from_bits_vals(&ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS),
        }
    }

    /// Annex K tables K.4 and K.6 (chrominance).
    pub fn annex_k_chrominance() -> Self {
        Self {
            dc: HuffTable::from_bits_vals(
                &ANNEX_K_DC_CHROMINANCE_BITS,
                &ANNEX_K_DC_CHROMINANCE_VALS,
            ),
            ac: HuffTable::from_bits_vals(
                &ANNEX_K_AC_CHROMINANCE_BITS,
                &ANNEX_K_AC_CHROMINANCE_VALS,
            ),
        }
    }

    /// Longest DC token (code plus amplitude) over the defined size categories.
    pub fn max_dc_len(&self) -> usize {
        (0..=11u8)
            .filter_map(|s| self.dc.code(s).map(|(_, l)| l as usize + s as usize))
            .max()
            .unwrap_or(0)
    }
}

/// Tables of the luminance component (index 0) and of the two chrominance components.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScanTables {
    pub per_component: [ComponentTables; 3],
}

impl ScanTables {
    pub fn annex_k() -> Self {
        let lum = ComponentTables::annex_k_luminance();
        let chrom = ComponentTables::annex_k_chrominance();
        Self {
            per_component: [lum, chrom.clone(), chrom],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annex_k_shapes() {
        let lum = ComponentTables::annex_k_luminance();
        let chrom = ComponentTables::annex_k_chrominance();
        // EOB and ZRL codes from Tables K.5 and K.6.
        assert_eq!(lum.ac.code(0x00), Some((0b1010, 4)));
        assert_eq!(lum.ac.code(0xF0), Some((0b11111111001, 11)));
        assert_eq!(chrom.ac.code(0x00), Some((0b00, 2)));
        assert_eq!(chrom.ac.code(0xF0), Some((0b1111111010, 10)));
        // Every run/size pair with size 1..10 is defined; sizes 0 (except EOB, ZRL) and
        // 11..15 are not.
        for t in [&lum.ac, &chrom.ac] {
            for run in 0..16u8 {
                for size in 0..16u8 {
                    let defined = t.code(run << 4 | size).is_some();
                    let expect = (1..=10).contains(&size) || (size == 0 && (run == 0 || run == 15));
                    assert_eq!(defined, expect, "run {run} size {size}");
                }
            }
        }
        assert_eq!(lum.max_dc_len(), 20);
        assert_eq!(chrom.max_dc_len(), 22);
    }

    #[test]
    fn canonical_validation_and_hashing() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let hash_of = |t: &ScanTables| {
            let mut h = DefaultHasher::new();
            t.hash(&mut h);
            h.finish()
        };

        let k = ScanTables::annex_k();
        assert_eq!(hash_of(&k), hash_of(&ScanTables::annex_k()));
        let mut pert = k.clone();
        pert.per_component[2].dc = pert.per_component[2].dc.without(11);
        assert_ne!(hash_of(&k), hash_of(&pert));

        // Single-symbol 1-bit table (`BITS[0] = 1`, `VALS = [0]`) is valid.
        let mut bits1 = [0u8; 16];
        bits1[0] = 1;
        let t1 = HuffTable::try_from_bits_vals(&bits1, &[0]).unwrap();
        assert_eq!(t1.code(0), Some((0, 1)));

        // Maximum legal Kraft sum (`65,535`: one codeword at each length `1..=16`, highest code
        // `0xFFFE`) is accepted, whereas the reserved all-ones codeword (`Kraft == 65,536`, e.g.,
        // two 1-bit codes or `0xFFFF` at length 16) is rejected per T.81 Annex C.
        let bits_max_ok = [1u8; 16];
        let vals_16: [u8; 16] = std::array::from_fn(|i| i as u8);
        let t_max_ok = HuffTable::try_from_bits_vals(&bits_max_ok, &vals_16).unwrap();
        assert_eq!(t_max_ok.code(15), Some((0xFFFE, 16)));

        let mut bits_all_ones_16 = [1u8; 16];
        bits_all_ones_16[15] = 2;
        let vals_17: [u8; 17] = std::array::from_fn(|i| i as u8);
        assert!(
            HuffTable::try_from_bits_vals(&bits_all_ones_16, &vals_17).is_err(),
            "all-ones 16-bit codeword 0xFFFF must be rejected"
        );

        let mut bits_all_ones_1 = [0u8; 16];
        bits_all_ones_1[0] = 2;
        assert!(
            HuffTable::try_from_bits_vals(&bits_all_ones_1, &[0, 1]).is_err(),
            "all-ones 1-bit codeword must be rejected"
        );

        // Duplicate symbol in HUFFVAL must be rejected so Huffman decoding is strictly bijective.
        let mut bits_two_len2 = [0u8; 16];
        bits_two_len2[1] = 2;
        let err_dup = HuffTable::try_from_bits_vals(&bits_two_len2, &[3, 3]).unwrap_err();
        assert!(err_dup.contains("listed twice"), "unexpected error: {err_dup}");

        // Oversubscribed BITS (`Kraft > 65,536`) must be rejected.
        let mut bits_over = [0u8; 16];
        bits_over[0] = 2;
        bits_over[1] = 1;
        let err_over = HuffTable::try_from_bits_vals(&bits_over, &[0, 1, 2]).unwrap_err();
        assert!(err_over.contains("oversubscribed"), "unexpected error: {err_over}");
    }
}
