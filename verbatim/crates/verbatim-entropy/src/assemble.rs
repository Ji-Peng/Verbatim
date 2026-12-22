//! Witness assembly: from a parsed JPEG (`circuits_entropy::witness`) to an [`Assignment`].
//!
//! Two phases, so tests can tamper in between:
//! 1. [`token_side`] encodes every slot (emit flag, end offset, window) from the coefficients,
//!    and [`start_flags`] marks the stream positions where emitted tokens end;
//! 2. [`assign`] fills the input words. A slot that does not emit sends nothing, so its
//!    window stays zero.

use circuits_entropy::token::{AC_MAG_BITS, COEF_WORDS, DC_MAG_BITS, WIN_BITS, WIN_WORDS, coef_bit};
use circuits_entropy::witness::{FileWitness, encode_block};

use crate::circuit::{Assignment, EntropyCircuit, Statement};

/// One token-side slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenSlot {
    pub emit: bool,
    /// End offset (`offset + len`); for a non-emitting slot the unchanged offset.
    pub end: u32,
    /// Window bit `p` = stream bit `end - 1 - p` for an emitting slot; ignored otherwise.
    pub window: u32,
}

/// The token side of a file: coefficient words and slot tuples per MCU row, and the tail rows.
#[derive(Clone, Debug)]
pub struct TokenSide {
    pub coef: Vec<Vec<u128>>,
    /// Per MCU row, `64 * blocks` slots, block-major.
    pub slots: Vec<Vec<TokenSlot>>,
    pub tail: TokenSlot,
}

/// The statement of a parsed file.
pub fn statement(fw: &FileWitness) -> Statement {
    Statement { components: fw.public.components.clone(), mcu_count: fw.public.mcu_count, n_bytes: fw.public.n_bytes }
}

fn set_bits(words: &mut [u128], at: usize, n: usize, value: u64) {
    for t in 0..n {
        if value >> t & 1 == 1 {
            words[(at + t) / 128] |= 1u128 << ((at + t) % 128);
        }
    }
}

/// Stream words of the destuffed bytes: bit `t` of word `i` is stream bit `128 i + t`, the
/// most significant bit of each byte first.
pub fn stream_words(destuffed: &[u8], words: usize) -> Vec<u128> {
    let mut out = vec![0u128; words];
    for (j, &byte) in destuffed.iter().enumerate() {
        for u in 0..8 {
            if byte >> (7 - u) & 1 == 1 {
                let t = 8 * j + u;
                out[t / 128] |= 1u128 << (t % 128);
            }
        }
    }
    out
}

/// Phase 1: encode every slot from the witness's coefficients, with the windows the witness
/// holds for emitting slots.
pub fn token_side(fw: &FileWitness) -> Result<TokenSide, String> {
    if fw.public.restart_interval != 0 {
        return Err(format!(
            "verbatim-entropy does not support DRI restart intervals (Ri = {}); use verbatim-jpeg",
            fw.public.restart_interval
        ));
    }
    if fw.tables != circuits_entropy::tables::ScanTables::annex_k() {
        return Err(
            "verbatim-entropy does not support custom (non-Annex-K) DHT tables; use verbatim-jpeg"
                .into(),
        );
    }
    let comps = &fw.public.components;
    let mut offset = 0u32;
    let mut coef_words = Vec::with_capacity(fw.mcus.len());
    let mut slots = Vec::with_capacity(fw.mcus.len());
    for m in &fw.mcus[..fw.public.mcu_count] {
        let mut cw = vec![0u128; comps.len() * COEF_WORDS];
        let mut ms = Vec::with_capacity(64 * comps.len());
        for (b, (blk, &comp)) in m.blocks.iter().zip(comps).enumerate() {
            let words = &mut cw[b * COEF_WORDS..(b + 1) * COEF_WORDS];
            let mut coef = [0i16; 64];
            for k in 0..64 {
                let at = coef_bit(k);
                words[at / 128] |= (blk.sign[k] as u128) << (at % 128);
                let nm = if k == 0 { DC_MAG_BITS } else { AC_MAG_BITS };
                set_bits(words, at + 1, nm, blk.mag[k] as u64);
                coef[k] = if blk.sign[k] { (blk.mag[k] as i16).wrapping_neg() } else { blk.mag[k] as i16 };
            }
            let toks = encode_block(&coef, &fw.tables.per_component[comp])?;
            for k in 0..64 {
                match toks[k] {
                    Some(t) => {
                        offset += t.len as u32;
                        ms.push(TokenSlot { emit: true, end: offset, window: blk.win[k] });
                    }
                    None => ms.push(TokenSlot { emit: false, end: offset, window: 0 }),
                }
            }
        }
        coef_words.push(cw);
        slots.push(ms);
    }
    let pad = (8 - offset % 8) % 8;
    let end = 8 * fw.public.n_bytes as u32;
    let tail = TokenSlot { emit: pad > 0, end, window: fw.tail.win };
    Ok(TokenSide { coef: coef_words, slots, tail })
}

/// The start flags of `rows` stream words: 1 exactly where an emitting tuple ends.
pub fn start_flags(ts: &TokenSide, rows: usize) -> Vec<u128> {
    let mut start = vec![0u128; rows];
    let mut mark = |e: u32| {
        let e = e as usize;
        if e < 128 * rows {
            start[e / 128] |= 1u128 << (e % 128);
        }
    };
    for s in ts.slots.iter().flatten().filter(|s| s.emit) {
        mark(s.end);
    }
    if ts.tail.emit {
        mark(ts.tail.end);
    }
    start
}

/// Phase 2: fill the input words.
pub fn assign(c: &EntropyCircuit, stream: &[u128], ts: &TokenSide, start: &[u128]) -> Assignment {
    assert_eq!(start.len(), c.counts.words);
    let nb = c.statement.components.len();
    let win = ts
        .slots
        .iter()
        .map(|ms| {
            let mut ww = vec![0u128; nb * WIN_WORDS];
            for (i, s) in ms.iter().enumerate().filter(|(_, s)| s.emit) {
                let (b, k) = (i / 64, i % 64);
                set_bits(&mut ww, 128 * WIN_WORDS * b + WIN_BITS * k, WIN_BITS, s.window as u64);
            }
            ww
        })
        .collect();
    Assignment {
        stream: stream.to_vec(),
        coef: ts.coef.clone(),
        win,
        tail_win: if ts.tail.emit { ts.tail.window as u128 } else { 0 },
        start: start.to_vec(),
        init_state: 0,
    }
}

/// Both phases for an honest file witness.
pub fn assignment(c: &EntropyCircuit, fw: &FileWitness) -> Result<Assignment, String> {
    let ts = token_side(fw)?;
    let stream = stream_words(&fw.destuffed, c.counts.words);
    let start = start_flags(&ts, c.counts.words);
    Ok(assign(c, &stream, &ts, &start))
}

#[cfg(test)]
mod tests {
    use circuits_entropy::witness::from_jpeg;
    use jpeg_ref::entropy::{EncodeTables, encode_tokens, restuff_ecs};
    use jpeg_ref::parse::{
        ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
        ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
        ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS, parse_jpeg,
    };

    use super::*;

    #[test]
    fn dri_file_witness_returns_clean_error() {
        let mut file = vec![0xFF, 0xD8, 0xFF, 0xDD, 0x00, 0x04, 0x00, 0x01];
        for (id, val) in [(0u8, 16u8), (1u8, 17u8)] {
            file.extend([0xFF, 0xDB, 0x00, 67, id]);
            file.extend([val; 64]);
        }
        file.extend([0xFF, 0xC0, 0x00, 17, 8, 0, 16, 0, 32, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        for (tc_th, bits, vals) in [
            (0x00u8, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
            (0x01u8, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS[..]),
            (0x10u8, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
            (0x11u8, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS[..]),
        ] {
            let len = (2 + 1 + 16 + vals.len()) as u16;
            file.extend([0xFF, 0xC4]);
            file.extend(len.to_be_bytes());
            file.push(tc_th);
            file.extend_from_slice(bits);
            file.extend_from_slice(vals);
        }
        file.extend([0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]);
        let mut skel = file.clone();
        skel.extend([0xFF, 0xD9]);
        let parsed = parse_jpeg(&skel).unwrap();
        let blocks = vec![[0i16; 64]; 2 * 6];
        let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
        file.extend(restuff_ecs(&enc.bytes, &enc.restart_byte_offsets));
        file.extend([0xFF, 0xD9]);

        let fw = from_jpeg(&file).expect("from_jpeg accepts DRI JPEG");
        assert_eq!(fw.public.restart_interval, 1);

        let err_ts = token_side(&fw).expect_err("token_side must reject DRI FileWitness");
        assert!(err_ts.contains("restart"), "unexpected error: {err_ts}");

        let circuit = EntropyCircuit::new(statement(&fw));
        let err_assign = assignment(&circuit, &fw).expect_err("assignment must reject DRI FileWitness");
        assert!(err_assign.contains("restart"), "unexpected error: {err_assign}");
    }
}
