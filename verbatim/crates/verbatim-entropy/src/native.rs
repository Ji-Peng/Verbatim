//! Native evaluations of the gates' wired outputs, used by the online phase instead of walking
//! the circuits one row at a time. Each panics on inputs its circuit rejects. The prover's
//! packer still derives every committed bit from the circuit, so a native that disagreed with
//! its circuit could only break proofs (debug builds compare the two on every row).

use std::sync::Arc;

use circuits_entropy::tables::ScanTables;
use circuits_entropy::token::{
    AC_MAG_BITS, COEF_WORDS, DC_BITS, DC_MAG_BITS, OFF_BITS, WIN_BITS, WIN_WORDS, coef_bit, st_pred,
};
use circuits_entropy::witness::encode_block;
use flock_field::F128;

use crate::circuit::{f128, u128_of};

pub type Native = Arc<dyn Fn(&[F128], &mut Vec<F128>) + Send + Sync>;

/// Bits `at..at + n` of consecutive words.
fn bits(words: &[F128], at: usize, n: usize) -> u64 {
    (0..n).fold(0, |v, t| {
        let i = at + t;
        v | ((u128_of(words[i / 128]) >> (i % 128)) as u64 & 1) << t
    })
}

/// The MCU gate: inputs `ctl, state_in`, then per block `COEF_WORDS` coefficient and
/// `WIN_WORDS` window words; output `state_out`.
pub fn mcu(components: Vec<usize>, tables: ScanTables) -> Native {
    Arc::new(move |inp: &[F128], out: &mut Vec<F128>| {
        let per_block = COEF_WORDS + WIN_WORDS;
        assert_eq!(inp.len(), 2 + per_block * components.len(), "mcu: input count");
        let active = u128_of(inp[0]) & 1 == 1;
        let st = &inp[1..2];
        let mut offset = bits(st, 0, OFF_BITS) as u32;
        let mut pred: [i32; 3] = std::array::from_fn(|c| {
            let p = bits(st, st_pred(c), DC_BITS) as i32;
            if p >= 1 << (DC_BITS - 1) { p - (1 << DC_BITS) } else { p }
        });
        for (b, &comp) in components.iter().enumerate() {
            let base = 2 + b * per_block;
            let coef_w = &inp[base..base + COEF_WORDS];
            let win_w = &inp[base + COEF_WORDS..base + per_block];
            let mut coef = [0i16; 64];
            for k in 0..64 {
                let at = coef_bit(k);
                let sign = bits(coef_w, at, 1) == 1;
                let mag = bits(coef_w, at + 1, if k == 0 { DC_MAG_BITS } else { AC_MAG_BITS }) as i16;
                assert!(!sign || mag != 0, "mcu: negative zero");
                coef[k] = if sign { -mag } else { mag };
            }
            if !active {
                assert!(coef.iter().all(|&c| c == 0), "mcu: inactive MCU with a nonzero coefficient");
                continue;
            }
            let dc = pred[comp] + coef[0] as i32;
            assert!((-(1 << (DC_BITS - 1))..1 << (DC_BITS - 1)).contains(&dc), "mcu: DC out of range");
            pred[comp] = dc;
            let t = encode_block(&coef, &tables.per_component[comp]).unwrap_or_else(|e| panic!("mcu: {e}"));
            for k in 0..64 {
                if let Some(tok) = t[k] {
                    let w = bits(win_w, WIN_BITS * k, WIN_BITS) as u32;
                    let mask = (1u32 << tok.len) - 1;
                    assert_eq!(w & mask, tok.value, "mcu: window differs from the token");
                    offset += tok.len as u32;
                    assert!(offset < 1 << OFF_BITS, "mcu: bit offset overflows");
                }
            }
        }
        let mut state = offset as u128;
        for (c, &p) in pred.iter().enumerate() {
            state |= ((p as u32 & ((1 << DC_BITS) - 1)) as u128) << st_pred(c);
        }
        out.push(f128(state));
    })
}

/// A gate without wired outputs and without constraints.
pub fn none() -> Native {
    Arc::new(|_: &[F128], _: &mut Vec<F128>| {})
}
