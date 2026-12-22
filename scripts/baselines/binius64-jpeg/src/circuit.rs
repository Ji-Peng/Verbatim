//! Single-circuit Binius64 construction for Verbatim's SHA-256 + baseline JPEG entropy statement.
//!
//! All four stages live in one `binius_frontend::Circuit`:
//! 1. Covered bytes (with public JPEG header bytes pinned) -> `sha256_fixed` == public digest.
//! 2. 64-token batched token witness packing -> 2-lane `blake3_compress_2x` commitment ->
//!    `blake3_compress(H_file || H_tokens)` deriving two independent 128-bit GHASH-field
//!    challenges `(r1, r2)` in `GF(2^128)`.
//! 3. SWAR ECS byte destuffing (`0xFF 0x00` and optional `RSTn`) directly from the SHA-256
//!    message words -> MSB-first 64-bit flushed words folded into `(acc_A1, acc_A2)`.
//! 4. 64-token bit-sliced canonical DHT lookup + per-token block/MCU FSM & DC difference chaining
//!    plus a 3-`imul` bit-packer with `BitFlushHint` -> MSB-first 64-bit flushed words folded into
//!    `(acc_B1, acc_B2)` + final 1-bit byte-alignment padding + exact equality assertions.

use std::array;

use anyhow::{Result, ensure};
use binius_circuits::{
    blake3::{CHUNK_END, CHUNK_START, IV as BLAKE3_IV, ROOT, blake3_compress, blake3_compress_2x},
    sha256::sha256_fixed,
    util::clear_high_bits,
};
use binius_core::{constraint_system::ValueVec, word::Word};
use binius_frontend::{Circuit, CircuitBuilder, Hint, Wire};

use crate::jpeg::{CanonicalTable, JpegStatement, JpegWitness};

/// Number of tokens processed per bit-sliced SIMD batch.
pub const BATCH_SIZE: usize = 64;
/// Number of 64-bit amplitude packing wires per 64-token batch (5 amplitudes of 11 bits per wire).
pub const AMP_PACK_WIRES: usize = 13;

/// Hint computing the flushed 64-bit word during variable-length bit-packing.
///
/// Inputs: `[cat_hi, cat_lo, flush_pow2]` where `flush_pow2` is either `0` (no flush) or
/// `1u64 << r` (`0 <= r < 64`).
/// Output: `[flushed]` = `(cat_hi << (64 - r)) | (cat_lo >> r)` when `flush_pow2 != 0`, else `0`.
#[derive(Debug, Clone, Copy)]
struct BitFlushHint;

impl Hint for BitFlushHint {
    const NAME: &'static str = "binius64_jpeg.bit_flush";

    fn shape(&self, _dimensions: &[usize]) -> (usize, usize) {
        (3, 1)
    }

    fn execute(&self, _dimensions: &[usize], inputs: &[Word], outputs: &mut [Word]) {
        let cat_hi = inputs[0].as_u64();
        let cat_lo = inputs[1].as_u64();
        let flush_pow2 = inputs[2].as_u64();
        outputs[0] = if flush_pow2 == 0 {
            Word::ZERO
        } else {
            let r = flush_pow2.trailing_zeros();
            if r == 0 {
                Word(cat_lo)
            } else {
                Word((cat_hi << (64 - r)) | (cat_lo >> r))
            }
        };
    }
}

/// Wire handle for one 64-bit big-endian message chunk in Stage 1.
#[derive(Debug, Clone, Copy)]
pub enum MsgWordKind {
    /// All 8 bytes are pinned constants; no witness assignment needed.
    Constant,
    /// Fully private 64-bit word.
    FullWitness(Wire),
    /// Mixed chunk: witness holds private bytes masked with `!pub_mask`.
    MaskedWitness { wire: Wire, priv_mask: u64 },
}

/// Witness wire handles for one 64-token batch.
#[derive(Debug, Clone)]
pub struct TokenBatchWires {
    /// Bit-sliced 8-bit symbols: bit `k` of `sym_bits[b]` is bit `b` of token `k`'s symbol.
    pub sym_bits: [Wire; 8],
    /// Packed 11-bit amplitude bits: 5 tokens per 64-bit word (`13 * 5 = 65 >= 64`).
    pub amp_packed: [Wire; AMP_PACK_WIRES],
}

/// All input/witness wire handles needed to populate a built [`Circuit`].
#[derive(Debug, Clone)]
pub struct JpegWires {
    /// Public SHA-256 digest words (`8 x 32-bit` big-endian in low 32 bits).
    pub digest: [Wire; 8],
    /// Covered-byte 64-bit big-endian chunk handles.
    pub msg64: Vec<MsgWordKind>,
    /// Per-batch token witness wires.
    pub token_batches: Vec<TokenBatchWires>,
    /// Total covered bytes length.
    pub hashed_bytes: usize,
    /// Total token slots (`token_batches.len() * 64`).
    pub n_token_slots: usize,
}

/// Build the unified Binius64 circuit for `stmt`.
pub fn build_jpeg_circuit(stmt: &JpegStatement) -> (Circuit, JpegWires) {
    let b = CircuitBuilder::new();
    let zero = b.add_constant(Word::ZERO);
    let one = b.add_constant_64(1);
    let mask_32 = b.add_constant_64(0xFFFF_FFFF);

    // -------------------------------------------------------------------------
    // Stage 1: Covered bytes (with public header pinning) + SHA-256
    // -------------------------------------------------------------------------
    let n_u32 = stmt.hashed_bytes.div_ceil(4);
    let n_u64 = stmt.hashed_bytes.div_ceil(8);

    let mut msg64_wires = Vec::with_capacity(n_u64);
    let mut msg64_kinds = Vec::with_capacity(n_u64);

    for k in 0..n_u64 {
        let mut pub_mask: u64 = 0;
        let mut pub_val: u64 = 0;
        for byte_in_word in 0..8 {
            let idx = k * 8 + byte_in_word;
            let shift = (7 - byte_in_word) * 8;
            if idx >= stmt.hashed_bytes {
                // Pad past hashed_bytes with pinned 0x00 bytes.
                pub_mask |= 0xFFu64 << shift;
            } else if let Some(val) = stmt.pinned_bytes[idx] {
                pub_mask |= 0xFFu64 << shift;
                pub_val |= (val as u64) << shift;
            }
        }
        if pub_mask == u64::MAX {
            msg64_wires.push(b.add_constant_64(pub_val));
            msg64_kinds.push(MsgWordKind::Constant);
        } else if pub_mask == 0 {
            let w = b.add_witness();
            msg64_wires.push(w);
            msg64_kinds.push(MsgWordKind::FullWitness(w));
        } else {
            let raw = b.add_witness();
            let mask_w = b.add_constant_64(pub_mask);
            b.assert_zero(format!("hdr_splice[{k}]"), b.band(raw, mask_w));
            let combined = b.bxor(raw, b.add_constant_64(pub_val));
            msg64_wires.push(combined);
            msg64_kinds.push(MsgWordKind::MaskedWitness {
                wire: raw,
                priv_mask: !pub_mask,
            });
        }
    }

    let mut sha_u32_words = Vec::with_capacity(n_u32);
    for k in 0..n_u64 {
        let w = msg64_wires[k];
        sha_u32_words.push(b.shr(w, 32));
        if 2 * k + 1 < n_u32 {
            sha_u32_words.push(b.band(w, mask_32));
        }
    }

    let computed_digest = sha256_fixed(&b.subcircuit("sha256"), &sha_u32_words, stmt.hashed_bytes);
    let digest: [Wire; 8] = array::from_fn(|_| b.add_inout());
    for i in 0..8 {
        b.assert_eq(format!("sha256_digest[{i}]"), computed_digest[i], digest[i]);
    }

    // -------------------------------------------------------------------------
    // Stage 2: Allocate token witness batches & derive (r1, r2) via BLAKE3
    // -------------------------------------------------------------------------
    assert_eq!(stmt.n_token_slots % BATCH_SIZE, 0);
    let n_batches = stmt.n_token_slots / BATCH_SIZE;
    let mut token_batches = Vec::with_capacity(n_batches);
    let mut all_tok_witness_wires = Vec::with_capacity(n_batches * (8 + AMP_PACK_WIRES));

    for _ in 0..n_batches {
        let sym_bits: [Wire; 8] = array::from_fn(|_| b.add_witness());
        let amp_packed: [Wire; AMP_PACK_WIRES] = array::from_fn(|_| b.add_witness());
        all_tok_witness_wires.extend_from_slice(&sym_bits);
        all_tok_witness_wires.extend_from_slice(&amp_packed);
        token_batches.push(TokenBatchWires {
            sym_bits,
            amp_packed,
        });
    }

    let ((r1_lo, r1_hi), (r2_lo, r2_hi)) =
        derive_challenges(&b.subcircuit("challenges"), &digest, &all_tok_witness_wires);

    // -------------------------------------------------------------------------
    // Stage 3: SWAR ECS destuffing from msg64 -> Horner (acc_A1, acc_A2)
    // -------------------------------------------------------------------------
    let destuff_out = build_destuff_stage(
        &b.subcircuit("destuff"),
        &msg64_wires,
        stmt.ecs_covered_range.start,
        stmt.ecs_covered_range.end,
        stmt.restart_interval,
        stmt.n_mcus,
        stmt.allow_trailing_rst,
        (r1_lo, r1_hi),
        (r2_lo, r2_hi),
    );

    // -------------------------------------------------------------------------
    // Stage 4: 64-token bit-sliced DHT + Block/MCU FSM + Bit-Packer -> Horner B
    // -------------------------------------------------------------------------
    let token_out = build_token_stage(
        &b.subcircuit("tokens"),
        stmt,
        &token_batches,
        (r1_lo, r1_hi),
        (r2_lo, r2_hi),
    );

    // -------------------------------------------------------------------------
    // Final equivalence assertions linking Stage 3 (destuffed ECS) & Stage 4 (tokens)
    // -------------------------------------------------------------------------
    b.assert_eq("stream.n_words", destuff_out.n_words, token_out.n_words);
    b.assert_eq(
        "stream.tail_pow2",
        destuff_out.tail_pow2,
        token_out.tail_pow2,
    );
    b.assert_eq("stream.tail_buf", destuff_out.tail_buf, token_out.tail_buf);
    b.assert_eq("stream.horner1_lo", destuff_out.acc1.0, token_out.acc1.0);
    b.assert_eq("stream.horner1_hi", destuff_out.acc1.1, token_out.acc1.1);
    b.assert_eq("stream.horner2_lo", destuff_out.acc2.0, token_out.acc2.0);
    b.assert_eq("stream.horner2_hi", destuff_out.acc2.1, token_out.acc2.1);

    if stmt.restart_interval > 0 {
        b.assert_eq("rst.count", destuff_out.rst_cnt, token_out.rst_cnt);
        b.assert_eq(
            "rst.horner1_lo",
            destuff_out.rst_acc1.0,
            token_out.rst_acc1.0,
        );
        b.assert_eq(
            "rst.horner1_hi",
            destuff_out.rst_acc1.1,
            token_out.rst_acc1.1,
        );
        b.assert_eq(
            "rst.horner2_lo",
            destuff_out.rst_acc2.0,
            token_out.rst_acc2.0,
        );
        b.assert_eq(
            "rst.horner2_hi",
            destuff_out.rst_acc2.1,
            token_out.rst_acc2.1,
        );
    }

    let _ = (zero, one);
    let circuit = b.build();
    let wires = JpegWires {
        digest,
        msg64: msg64_kinds,
        token_batches,
        hashed_bytes: stmt.hashed_bytes,
        n_token_slots: stmt.n_token_slots,
    };
    (circuit, wires)
}

/// Populate the witness for a built JPEG circuit and evaluate all internal/assertion gates.
pub fn populate_jpeg_witness(
    circuit: &Circuit,
    wires: &JpegWires,
    wit: &JpegWitness,
) -> Result<ValueVec> {
    ensure!(
        wit.covered_bytes.len() == wires.hashed_bytes,
        "covered_bytes length {} != expected {}",
        wit.covered_bytes.len(),
        wires.hashed_bytes
    );
    ensure!(
        wit.tokens.len() <= wires.n_token_slots,
        "token count {} exceeds circuit capacity {}",
        wit.tokens.len(),
        wires.n_token_slots
    );

    let mut filler = circuit.new_witness_filler();

    for i in 0..8 {
        filler[wires.digest[i]] = Word(wit.digest_u32[i] as u64);
    }

    for (k, kind) in wires.msg64.iter().enumerate() {
        let mut val: u64 = 0;
        for byte_in_word in 0..8 {
            let idx = k * 8 + byte_in_word;
            if idx < wit.covered_bytes.len() {
                val |= (wit.covered_bytes[idx] as u64) << ((7 - byte_in_word) * 8);
            }
        }
        match *kind {
            MsgWordKind::Constant => {}
            MsgWordKind::FullWitness(w) => {
                filler[w] = Word(val);
            }
            MsgWordKind::MaskedWitness { wire, priv_mask } => {
                filler[wire] = Word(val & priv_mask);
            }
        }
    }

    for (batch_idx, batch_wires) in wires.token_batches.iter().enumerate() {
        let base = batch_idx * BATCH_SIZE;
        let mut sym_planes = [0u64; 8];
        let mut amp_words = [0u64; AMP_PACK_WIRES];

        for k in 0..BATCH_SIZE {
            let tok_idx = base + k;
            let (sym, amp) = if tok_idx < wit.tokens.len() {
                let t = wit.tokens[tok_idx];
                (t.symbol, t.amplitude_bits)
            } else {
                (0u8, 0u16)
            };
            for bit in 0..8 {
                if ((sym >> bit) & 1) != 0 {
                    sym_planes[bit] |= 1u64 << k;
                }
            }
            let word_idx = k / 5;
            let slot_in_word = k % 5;
            amp_words[word_idx] |= ((amp as u64) & 0x7FF) << (slot_in_word * 11);
        }

        for bit in 0..8 {
            filler[batch_wires.sym_bits[bit]] = Word(sym_planes[bit]);
        }
        for j in 0..AMP_PACK_WIRES {
            filler[batch_wires.amp_packed[j]] = Word(amp_words[j]);
        }
    }

    circuit
        .populate_wire_witness(&mut filler)
        .map_err(|e| anyhow::anyhow!("witness population / constraint check failed: {e}"))?;
    Ok(filler.into_value_vec())
}

// =============================================================================
// Stage 2 helper: In-circuit BLAKE3 token commitment -> (r1, r2) in GF(2^128)
// =============================================================================

fn derive_challenges(
    b: &CircuitBuilder,
    file_digest: &[Wire; 8],
    tok_wires: &[Wire],
) -> ((Wire, Wire), (Wire, Wire)) {
    let zero = b.add_constant(Word::ZERO);
    let mask_32 = b.add_constant_64(0xFFFF_FFFF);

    // Hash all 64-bit token witness wires in two parallel 32-bit BLAKE3 lanes (low/high halves).
    let mut cv_2x: [Wire; 8] = array::from_fn(|i| {
        let iv = BLAKE3_IV[i] as u64;
        b.add_constant_64(iv | (iv << 32))
    });

    let n_blocks = tok_wires.len().div_ceil(16).max(1);
    let block_len_2x = b.add_constant_64(64u64 | (64u64 << 32));

    for blk_idx in 0..n_blocks {
        let block: [Wire; 16] = array::from_fn(|j| {
            let idx = blk_idx * 16 + j;
            if idx < tok_wires.len() {
                tok_wires[idx]
            } else {
                zero
            }
        });
        let ctr = blk_idx as u64;
        let ctr_lo = b.add_constant_64((ctr & 0xFFFF_FFFF) | ((ctr & 0xFFFF_FFFF) << 32));
        let ctr_hi = b.add_constant_64((ctr >> 32) | ((ctr >> 32) << 32));
        let mut fl: u32 = 0;
        if blk_idx == 0 {
            fl |= CHUNK_START;
        }
        if blk_idx + 1 == n_blocks {
            fl |= CHUNK_END;
        }
        let fl_w = b.add_constant_64((fl as u64) | ((fl as u64) << 32));
        cv_2x = blake3_compress_2x(b, cv_2x, block, ctr_lo, ctr_hi, block_len_2x, fl_w);
    }

    // Fold both 32-bit lanes into a single 256-bit token commitment `h_tokens`.
    let iv_single: [Wire; 8] = array::from_fn(|i| b.add_constant_64(BLAKE3_IV[i] as u64));
    let fold_block: [Wire; 16] = array::from_fn(|i| {
        if i < 8 {
            b.band(cv_2x[i], mask_32)
        } else {
            b.shr(cv_2x[i - 8], 32)
        }
    });
    let len64 = b.add_constant_64(64);
    let flags_root = b.add_constant_64((CHUNK_START | CHUNK_END | ROOT) as u64);
    let h_tok_dirty = blake3_compress(
        &b.subcircuit("tok_b3_fold"),
        iv_single,
        fold_block,
        zero,
        len64,
        flags_root,
    );
    let h_tok: [Wire; 8] = array::from_fn(|i| clear_high_bits(b, h_tok_dirty[i], 32));

    // Combine `file_digest || h_tok` into 256-bit challenge output.
    let chall_block: [Wire; 16] =
        array::from_fn(|i| if i < 8 { file_digest[i] } else { h_tok[i - 8] });
    let chall_dirty = blake3_compress(
        &b.subcircuit("chall_b3"),
        iv_single,
        chall_block,
        zero,
        len64,
        flags_root,
    );
    let c: [Wire; 8] = array::from_fn(|i| clear_high_bits(b, chall_dirty[i], 32));

    let r1_lo = b.bxor(c[0], b.shl(c[1], 32));
    let r1_hi = b.bxor(c[2], b.shl(c[3], 32));
    let r2_lo = b.bxor(c[4], b.shl(c[5], 32));
    let r2_hi = b.bxor(c[6], b.shl(c[7], 32));

    ((r1_lo, r1_hi), (r2_lo, r2_hi))
}

/// Conditional Horner update in `GF(2^128)`: `acc = cond ? (acc * r + word) : acc`.
#[inline]
fn horner_step(
    b: &CircuitBuilder,
    acc: (Wire, Wire),
    r: (Wire, Wire),
    word: Wire,
    cond: Wire,
) -> (Wire, Wire) {
    let (prod_lo, prod_hi) = b.bmul(acc.0, acc.1, r.0, r.1);
    let upd_lo = b.bxor(prod_lo, word);
    (
        b.select(cond, upd_lo, acc.0),
        b.select(cond, prod_hi, acc.1),
    )
}

// =============================================================================
// Stage 3: SWAR ECS destuffing + MSB-first 64-bit word packing + Horner A
// =============================================================================

struct StreamSummary {
    n_words: Wire,
    tail_buf: Wire,
    tail_pow2: Wire,
    acc1: (Wire, Wire),
    acc2: (Wire, Wire),
    rst_cnt: Wire,
    rst_acc1: (Wire, Wire),
    rst_acc2: (Wire, Wire),
}

/// SWAR detection of `0xFF` bytes in a 64-bit word: bit `8*j` of the output is 1 iff byte `j` == `0xFF`.
fn swar_eq_ff(b: &CircuitBuilder, w: Wire) -> Wire {
    let t1 = b.band(w, b.shr(w, 4));
    let t2 = b.band(t1, b.shr(t1, 2));
    b.band(t2, b.shr(t2, 1))
}

/// SWAR detection of `0x00` bytes in a 64-bit word: bit `8*j` of the output is 1 iff byte `j` == `0x00`.
fn swar_eq_00(b: &CircuitBuilder, w: Wire) -> Wire {
    swar_eq_ff(b, b.bnot(w))
}

fn build_destuff_stage(
    b: &CircuitBuilder,
    msg64: &[Wire],
    ecs_start: usize,
    ecs_end: usize,
    restart_interval: usize,
    n_mcus: usize,
    allow_trailing_rst: bool,
    r1: (Wire, Wire),
    r2: (Wire, Wire),
) -> StreamSummary {
    let zero = b.add_constant(Word::ZERO);
    let one = b.add_constant_64(1);
    let mask_7f = b.add_constant_64(0x7F);
    let mask_ff = b.add_constant_64(0xFF);
    let c_ff = b.add_constant_64(0xFF);
    let c_d0 = b.add_constant_64(0xD0);
    let c_7 = b.add_constant_64(7);

    let ecs_len = ecs_end - ecs_start;
    let n_ecs_words = ecs_len.div_ceil(8);
    let align = ecs_start % 8;
    let base_word = ecs_start / 8;

    let expected_int_restarts = if restart_interval > 0 && n_mcus > restart_interval {
        (n_mcus - 1) / restart_interval
    } else {
        0
    };
    let expected_int_restarts_w = b.add_constant_64(expected_int_restarts as u64);

    let mut prev_ff = zero; // MSB-bool
    let mut pack_buf = zero;
    let mut cnt_oh = one; // 8-bit one-hot `1 << pack_cnt`, pack_cnt in 0..7
    let mut n_words = zero;
    let mut acc1 = (zero, zero);
    let mut acc2 = (zero, zero);

    // Only used when restart_interval > 0.
    let mut dst_bytes = zero;
    let mut rst_cnt = zero;
    let mut rst_int_cnt = zero;
    let mut trailing_rst_seen = zero; // MSB-bool
    let mut rst_acc1 = (zero, zero);
    let mut rst_acc2 = (zero, zero);

    for w_idx in 0..n_ecs_words {
        // Align 8 raw ECS bytes into big-endian 64-bit word `raw_w` (byte 0 at bits 56..63).
        let raw_w = if align == 0 {
            msg64[base_word + w_idx]
        } else {
            let hi = b.shl(msg64[base_word + w_idx], (align * 8) as u32);
            if base_word + w_idx + 1 < msg64.len() {
                let lo = b.shr(msg64[base_word + w_idx + 1], ((8 - align) * 8) as u32);
                b.bxor(hi, lo)
            } else {
                hi
            }
        };

        let ff_swar = swar_eq_ff(b, raw_w);
        let zz_swar = swar_eq_00(b, raw_w);

        let bytes_in_word = (ecs_len - w_idx * 8).min(8);
        let mut flush_flags = Vec::with_capacity(bytes_in_word);
        let mut flushed_cands = Vec::with_capacity(bytes_in_word);

        for byte_pos in 0..bytes_in_word {
            let shift_down = (7 - byte_pos) * 8;
            let byte_val = if shift_down == 56 {
                b.shr(raw_w, 56)
            } else {
                b.band(b.shr(raw_w, shift_down as u32), mask_ff)
            };
            // Move SWAR bit at `shift_down` to MSB (bit 63).
            let swar_to_msb = (63 - shift_down) as u32;
            let is_ff = b.shl(ff_swar, swar_to_msb);
            let is_00 = b.shl(zz_swar, swar_to_msb);

            let (keep, emit_byte) = if restart_interval == 0 {
                // Every 0xFF must be immediately followed by 0x00.
                b.assert_eq_cond("ecs_ff00", byte_val, zero, prev_ff);
                let keep = b.bnot(prev_ff);
                prev_ff = b.band(keep, is_ff);
                (keep, byte_val)
            } else {
                // Delayed-0xFF FSM: hold 0xFF until next byte distinguishes 0x00 (stuffed literal
                // 0xFF) vs 0xD0..0xD7 (restart marker, dropping both 0xFF and 0xDn).
                let expected_rst = b.bxor(c_d0, b.band(rst_cnt, c_7));
                let is_rst_byte = b.icmp_eq(byte_val, expected_rst);
                let is_stf = b.band(prev_ff, is_00);
                let is_rst = b.band(prev_ff, is_rst_byte);
                let valid_esc = b.bor(is_stf, is_rst);
                // If prev_ff is true, must be either 0x00 or expected RSTn.
                b.assert_false("ecs_bad_esc", b.band(prev_ff, b.bnot(valid_esc)));
                // No data or markers permitted after an optional trailing RST marker.
                b.assert_false("ecs_after_trailing_rst", trailing_rst_seen);

                // Emit literal 0xFF on 0xFF 0x00, or ordinary non-0xFF byte when !prev_ff.
                let ordinary_keep = b.band(b.bnot(prev_ff), b.bnot(is_ff));
                let keep = b.bxor(ordinary_keep, is_stf);
                let emit_byte = b.select(is_stf, c_ff, byte_val);

                // Next prev_ff is 1 iff !prev_ff && is_ff.
                prev_ff = b.band(b.bnot(prev_ff), is_ff);

                // Handle restart marker emission.
                let is_interior_rst = b.band(is_rst, b.icmp_ult(rst_cnt, expected_int_restarts_w));
                if allow_trailing_rst {
                    let is_at_k = b.icmp_eq(rst_cnt, expected_int_restarts_w);
                    let is_trail = b.band(is_rst, is_at_k);
                    let rst_ok = b.bor(is_interior_rst, is_trail);
                    b.assert_false("ecs_extra_rst", b.band(is_rst, b.bnot(rst_ok)));
                    trailing_rst_seen = b.bor(trailing_rst_seen, is_trail);
                } else {
                    b.assert_false("ecs_extra_rst", b.band(is_rst, b.bnot(is_interior_rst)));
                }

                let rst_entry = b.bxor(b.shl(rst_cnt, 32), dst_bytes);
                rst_acc1 = horner_step(b, rst_acc1, r1, rst_entry, is_interior_rst);
                rst_acc2 = horner_step(b, rst_acc2, r2, rst_entry, is_interior_rst);

                let (rst_cnt_next, _) = b.iadd(rst_cnt, b.shr(is_rst, 63));
                rst_cnt = rst_cnt_next;
                let (rst_int_next, _) = b.iadd(rst_int_cnt, b.shr(is_interior_rst, 63));
                rst_int_cnt = rst_int_next;

                let (dst_bytes_next, _) = b.iadd(dst_bytes, b.shr(keep, 63));
                dst_bytes = dst_bytes_next;

                (keep, emit_byte)
            };

            // Pack `emit_byte` into MSB-first right-aligned `pack_buf`.
            let cand = b.bxor(b.shl(pack_buf, 8), emit_byte);
            let is_7 = b.shl(cnt_oh, 56); // MSB-bool: bit 7 of cnt_oh moved to bit 63
            let flush_here = b.band(keep, is_7);

            // cnt_oh rotated within bits 0..7.
            let cnt_oh_if_keep = b.bxor(b.shl(b.band(cnt_oh, mask_7f), 1), b.shr(is_7, 63));
            let not_is_7_mask = b.bnot(b.sar(is_7, 63));
            let pack_buf_if_keep = b.band(cand, not_is_7_mask);

            pack_buf = b.select(keep, pack_buf_if_keep, pack_buf);
            cnt_oh = b.select(keep, cnt_oh_if_keep, cnt_oh);

            let flush_mask = b.sar(flush_here, 63);
            flushed_cands.push(b.band(cand, flush_mask));
            flush_flags.push(flush_here);
        }

        // At most one 64-bit word can flush per 8 raw bytes, so flags are mutually exclusive.
        let word_did_flush = b.bxor_multi(&flush_flags);
        let word_flushed = b.bxor_multi(&flushed_cands);

        acc1 = horner_step(b, acc1, r1, word_flushed, word_did_flush);
        acc2 = horner_step(b, acc2, r2, word_flushed, word_did_flush);
        let (n_words_next, _) = b.iadd(n_words, b.shr(word_did_flush, 63));
        n_words = n_words_next;
    }

    // No dangling 0xFF at end of ECS.
    b.assert_false("ecs_trailing_ff", prev_ff);

    // Convert 8-bit one-hot `cnt_oh` (`1 << pack_cnt`) into `tail_pow2 = 1 << (8 * pack_cnt)`.
    let tail_pow2_terms: [Wire; 8] = array::from_fn(|k| {
        let bit_k = b.band(cnt_oh, b.add_constant_64(1u64 << k));
        b.shl(bit_k, (7 * k) as u32)
    });
    let tail_pow2 = b.bxor_multi(&tail_pow2_terms);

    StreamSummary {
        n_words,
        tail_buf: pack_buf,
        tail_pow2,
        acc1,
        acc2,
        rst_cnt: rst_int_cnt,
        rst_acc1,
        rst_acc2,
    }
}

// =============================================================================
// Stage 4: 64-token bit-sliced DHT + Block/MCU FSM + 3-IMUL bit-packer
// =============================================================================

/// Decode 4 bit-sliced nibble wires into all 16 one-hot minterms (11 ANDs for 64 lanes).
fn decode_nibble_16(b: &CircuitBuilder, bits: [Wire; 4]) -> [Wire; 16] {
    let a11 = b.band(bits[0], bits[1]);
    let a01 = b.bxor(bits[0], a11);
    let a10 = b.bxor(bits[1], a11);
    let a00 = b.bxor(b.bnot(bits[0]), a10);
    let lo = [a00, a01, a10, a11];

    let c11 = b.band(bits[2], bits[3]);
    let c01 = b.bxor(bits[2], c11);
    let c10 = b.bxor(bits[3], c11);
    let c00 = b.bxor(b.bnot(bits[2]), c10);
    let hi = [c00, c01, c10, c11];

    let mut out = [bits[0]; 16];
    // Compute 3x3 = 9 products directly, derive last column and last row via XOR (free).
    for h in 0..3 {
        for l in 0..3 {
            out[h * 4 + l] = b.band(hi[h], lo[l]);
        }
        out[h * 4 + 3] = b.bxor_multi(&[hi[h], out[h * 4], out[h * 4 + 1], out[h * 4 + 2]]);
    }
    for l in 0..4 {
        out[12 + l] = b.bxor_multi(&[lo[l], out[l], out[4 + l], out[8 + l]]);
    }
    out
}

/// 3-stage in-place butterfly transpose of 8x64 bit-planes -> 8 words of 8 bytes each.
/// Byte `g` (`0..8`) of `out[j]` (`0..8`) holds `sym[8*g + j]`. Cost: 12 ANDs.
pub(crate) fn transpose_8x64(b: &CircuitBuilder, mut a: [Wire; 8]) -> [Wire; 8] {
    let stages: [(u32, u64); 3] = [
        (1, 0x5555_5555_5555_5555),
        (2, 0x3333_3333_3333_3333),
        (4, 0x0F0F_0F0F_0F0F_0F0F),
    ];
    for (d, mask_val) in stages {
        let mask = b.add_constant_64(mask_val);
        let step = d as usize;
        for i in 0..8 {
            if (i & step) == 0 {
                let j = i | step;
                let t = b.band(b.bxor(b.shr(a[i], d), a[j]), mask);
                a[i] = b.bxor(a[i], b.shl(t, d));
                a[j] = b.bxor(a[j], t);
            }
        }
    }
    a
}

/// 5-stage in-place butterfly transpose of 32x64 bit-planes -> 32 words of two 32-bit values.
/// Low 32 bits of `out[j]` hold `val[j]`; high 32 bits hold `val[j + 32]`. Cost: 80 ANDs.
pub(crate) fn transpose_32x64(b: &CircuitBuilder, mut a: [Wire; 32]) -> [Wire; 32] {
    let stages: [(u32, u64); 5] = [
        (1, 0x5555_5555_5555_5555),
        (2, 0x3333_3333_3333_3333),
        (4, 0x0F0F_0F0F_0F0F_0F0F),
        (8, 0x00FF_00FF_00FF_00FF),
        (16, 0x0000_FFFF_0000_FFFF),
    ];
    for (d, mask_val) in stages {
        let mask = b.add_constant_64(mask_val);
        let step = d as usize;
        for i in 0..32 {
            if (i & step) == 0 {
                let j = i | step;
                let t = b.band(b.bxor(b.srl32(a[i], d), a[j]), mask);
                a[i] = b.bxor(a[i], b.sll32(t, d));
                a[j] = b.bxor(a[j], t);
            }
        }
    }
    a
}

/// Bit-sliced output planes for one canonical Huffman table:
/// - `code_shifted[0..27]`: `(code_bits << amp_len)`
/// - `total_len[0..5]`: 5-bit `code_len + amp_len` (`1..=27`)
/// - `valid`: 1-bit validity flag
struct DhtPlanes {
    code_shifted: [Wire; 27],
    total_len: [Wire; 5],
    valid: Wire,
}

/// Evaluate one DC Huffman table across 64 lanes via pure XORs of `d_minterms[0..12]`.
fn eval_dc_table(b: &CircuitBuilder, table: &CanonicalTable, d_minterms: &[Wire; 12]) -> DhtPlanes {
    let zero = b.add_constant(Word::ZERO);
    let mut code_lists: [Vec<Wire>; 27] = array::from_fn(|_| Vec::new());
    let mut len_lists: [Vec<Wire>; 5] = array::from_fn(|_| Vec::new());
    let mut valid_list: Vec<Wire> = Vec::new();

    for size in 0..=11usize {
        if let Some((code_bits, code_len)) = table.codes[size] {
            let m = d_minterms[size];
            valid_list.push(m);
            let shifted = (code_bits as u32) << size;
            let total_len = (code_len as u32) + (size as u32);
            for bit in 0..27 {
                if ((shifted >> bit) & 1) != 0 {
                    code_lists[bit].push(m);
                }
            }
            for bit in 0..5 {
                if ((total_len >> bit) & 1) != 0 {
                    len_lists[bit].push(m);
                }
            }
        }
    }

    let xor_or_zero = |list: &[Wire]| {
        if list.is_empty() {
            zero
        } else {
            b.bxor_multi(list)
        }
    };

    DhtPlanes {
        code_shifted: array::from_fn(|i| xor_or_zero(&code_lists[i])),
        total_len: array::from_fn(|i| xor_or_zero(&len_lists[i])),
        valid: xor_or_zero(&valid_list),
    }
}

/// Evaluate one AC Huffman table across 64 lanes via pure XORs of valid AC minterms.
fn eval_ac_table(
    b: &CircuitBuilder,
    table: &CanonicalTable,
    m_eob: Wire,
    m_zrl: Wire,
    m_nz: &[[Wire; 10]; 16],
) -> DhtPlanes {
    let zero = b.add_constant(Word::ZERO);
    let mut code_lists: [Vec<Wire>; 27] = array::from_fn(|_| Vec::new());
    let mut len_lists: [Vec<Wire>; 5] = array::from_fn(|_| Vec::new());
    let mut valid_list: Vec<Wire> = Vec::new();

    let mut add_sym = |sym: u8, amp_len: u32, m: Wire| {
        if let Some((code_bits, code_len)) = table.codes[sym as usize] {
            valid_list.push(m);
            let shifted = (code_bits as u32) << amp_len;
            let total_len = (code_len as u32) + amp_len;
            for bit in 0..27 {
                if ((shifted >> bit) & 1) != 0 {
                    code_lists[bit].push(m);
                }
            }
            for bit in 0..5 {
                if ((total_len >> bit) & 1) != 0 {
                    len_lists[bit].push(m);
                }
            }
        }
    };

    add_sym(0x00, 0, m_eob);
    add_sym(0xF0, 0, m_zrl);
    for run in 0..16usize {
        for size in 1..=10usize {
            let sym = ((run as u8) << 4) | (size as u8);
            add_sym(sym, size as u32, m_nz[run][size - 1]);
        }
    }

    let xor_or_zero = |list: &[Wire]| {
        if list.is_empty() {
            zero
        } else {
            b.bxor_multi(list)
        }
    };

    DhtPlanes {
        code_shifted: array::from_fn(|i| xor_or_zero(&code_lists[i])),
        total_len: array::from_fn(|i| xor_or_zero(&len_lists[i])),
        valid: xor_or_zero(&valid_list),
    }
}

/// Bitwise mux `sel ? t : f` across 64 independent bit lanes in 1 AND (`fax`).
#[inline]
fn mux_lanes(b: &CircuitBuilder, sel: Wire, t: Wire, f: Wire) -> Wire {
    b.fax(sel, b.bxor(t, f), f)
}

/// Select among 1..=4 bit-sliced `DhtPlanes` using per-lane `(sel_lo, sel_hi)` masks.
fn mux_dht_group(b: &CircuitBuilder, group: &[DhtPlanes], sel_lo: Wire, sel_hi: Wire) -> DhtPlanes {
    let pick_plane = |get: &dyn Fn(&DhtPlanes) -> Wire| -> Wire {
        match group.len() {
            1 => get(&group[0]),
            2 => mux_lanes(b, sel_lo, get(&group[1]), get(&group[0])),
            3 => {
                let lo = mux_lanes(b, sel_lo, get(&group[1]), get(&group[0]));
                mux_lanes(b, sel_hi, get(&group[2]), lo)
            }
            4 => {
                let lo = mux_lanes(b, sel_lo, get(&group[1]), get(&group[0]));
                let hi = mux_lanes(b, sel_lo, get(&group[3]), get(&group[2]));
                mux_lanes(b, sel_hi, hi, lo)
            }
            n => panic!("unsupported DHT table count: {n}"),
        }
    };

    DhtPlanes {
        code_shifted: array::from_fn(|i| pick_plane(&|p| p.code_shifted[i])),
        total_len: array::from_fn(|i| pick_plane(&|p| p.total_len[i])),
        valid: pick_plane(&|p| p.valid),
    }
}

/// Decode 5-bit `total_len` (`1..=27`) in bit-sliced form into one-hot `pow2[1..=27]` across 64 lanes.
fn decode_len_to_pow2(b: &CircuitBuilder, len: [Wire; 5]) -> [Wire; 28] {
    let zero = b.add_constant(Word::ZERO);

    // Low 3 bits -> 8 minterms (4 ANDs).
    let a11 = b.band(len[0], len[1]);
    let a01 = b.bxor(len[0], a11);
    let a10 = b.bxor(len[1], a11);
    let a00 = b.bxor(b.bnot(len[0]), a10);
    let p0 = [a00, a01, a10, a11];

    let mut lo8 = [zero; 8];
    for i in 0..3 {
        lo8[4 + i] = b.band(len[2], p0[i]);
        lo8[i] = b.bxor(p0[i], lo8[4 + i]);
    }
    // Derive lo8[7] = len[2] ^ lo8[4] ^ lo8[5] ^ lo8[6] (free), lo8[3] = p0[3] ^ lo8[7] (free).
    lo8[7] = b.bxor_multi(&[len[2], lo8[4], lo8[5], lo8[6]]);
    lo8[3] = b.bxor(p0[3], lo8[7]);

    // High 2 bits -> 4 minterms (1 AND).
    let h11 = b.band(len[3], len[4]);
    let h01 = b.bxor(len[3], h11);
    let h10 = b.bxor(len[4], h11);
    let h00 = b.bxor(b.bnot(len[3]), h10);
    let hi4 = [h00, h01, h10, h11];

    // Pairwise products for values 1..=27 (only 21 ANDs by deriving h=3 row via XOR for l<4).
    let mut out = [zero; 28];
    for l in 0..8 {
        if l > 0 {
            out[l] = b.band(hi4[0], lo8[l]);
        }
        out[8 + l] = b.band(hi4[1], lo8[l]);
        out[16 + l] = b.band(hi4[2], lo8[l]);
    }
    // Values 24..=27 have h=3, l in 0..4.
    out[24] = b.band(hi4[3], lo8[0]);
    for l in 1..4 {
        out[24 + l] = b.bxor_multi(&[lo8[l], out[l], out[8 + l], out[16 + l]]);
    }
    out
}

/// One 3-IMUL bit-packer step appending `(token_val, pow2_len)` to `(buf, pow2)`.
/// Returns `(next_buf, next_pow2, did_flush_msb_bool, flushed_word)`.
#[inline]
fn bitpack_step(
    b: &CircuitBuilder,
    buf: Wire,
    pow2: Wire,
    token_val: Wire,
    pow2_len: Wire,
    tag_hi: &str,
    tag_lo: &str,
) -> (Wire, Wire, Wire, Wire) {
    let zero = b.add_constant(Word::ZERO);
    let one = b.add_constant_64(1);

    let (cat_hi, cat_lo_hi) = b.imul(buf, pow2_len);
    let cat_lo = b.bxor(cat_lo_hi, token_val);

    let (flush_pow2, new_pow2) = b.imul(pow2, pow2_len);
    let next_pow2 = b.bxor(new_pow2, flush_pow2);

    let (mask_rem, _) = b.isub_bin_bout(flush_pow2, one, zero);
    let next_buf = b.band(cat_lo, mask_rem);

    let flushed = b.call_hint(BitFlushHint, &[], &[cat_hi, cat_lo, flush_pow2])[0];
    let (chk_hi, chk_lo) = b.imul(flushed, flush_pow2);
    b.assert_eq(tag_hi, chk_hi, cat_hi);
    b.assert_eq(tag_lo, b.bxor(chk_lo, next_buf), cat_lo);

    let did_flush = b.icmp_eq(new_pow2, zero);
    (next_buf, next_pow2, did_flush, flushed)
}

/// Conditional 1-bit byte-alignment padding on `(buf, pow2)` (emits `0..=7` `1`-bits when `cond`
/// is true). Also folds any flushed 64-bit word into `(acc1, acc2)` and increments `n_words`.
fn pad_to_byte_cond(
    b: &CircuitBuilder,
    buf: Wire,
    pow2: Wire,
    n_words: Wire,
    acc1: (Wire, Wire),
    acc2: (Wire, Wire),
    r1: (Wire, Wire),
    r2: (Wire, Wire),
    cond: Wire,
    tag_hi: &str,
    tag_lo: &str,
) -> (Wire, Wire, Wire, (Wire, Wire), (Wire, Wire)) {
    let zero = b.add_constant(Word::ZERO);
    let one = b.add_constant_64(1);

    // Compute `pad_pow2 = 1 << ((8 - (nbits % 8)) % 8)` from one-hot `pow2`.
    let terms: [Wire; 8] = array::from_fn(|r| {
        let mask_r = b.add_constant_64(0x0101_0101_0101_0101u64 << r);
        let has_r = b.icmp_ne(b.band(pow2, mask_r), zero);
        let pad_len = (8 - r) % 8;
        let val = b.add_constant_64(1u64 << pad_len);
        b.band(b.sar(has_r, 63), val)
    });
    let pad_pow2 = b.bxor_multi(&terms);
    let eff_pad_pow2 = b.select(cond, pad_pow2, one);
    let (eff_pad_bits, _) = b.isub_bin_bout(eff_pad_pow2, one, zero);

    let (next_buf, next_pow2, did_flush, flushed) =
        bitpack_step(b, buf, pow2, eff_pad_bits, eff_pad_pow2, tag_hi, tag_lo);
    let acc1 = horner_step(b, acc1, r1, flushed, did_flush);
    let acc2 = horner_step(b, acc2, r2, flushed, did_flush);
    let (n_words, _) = b.iadd(n_words, b.shr(did_flush, 63));
    (next_buf, next_pow2, n_words, acc1, acc2)
}

/// Convert byte-aligned one-hot `pow2` (`1 << (8*k)` for `k in 0..8`) into `k` (`0..7`).
fn tail_bytes_from_aligned_pow2(b: &CircuitBuilder, pow2: Wire) -> Wire {
    let bit0_terms = [
        b.shr(b.band(pow2, b.add_constant_64(1u64 << 8)), 8),
        b.shr(b.band(pow2, b.add_constant_64(1u64 << 24)), 24),
        b.shr(b.band(pow2, b.add_constant_64(1u64 << 40)), 40),
        b.shr(b.band(pow2, b.add_constant_64(1u64 << 56)), 56),
    ];
    let bit1_terms = [
        b.shr(b.band(pow2, b.add_constant_64(1u64 << 16)), 15),
        b.shr(b.band(pow2, b.add_constant_64(1u64 << 24)), 23),
        b.shr(b.band(pow2, b.add_constant_64(1u64 << 48)), 47),
        b.shr(b.band(pow2, b.add_constant_64(1u64 << 56)), 55),
    ];
    let bit2_terms = [
        b.shr(b.band(pow2, b.add_constant_64(1u64 << 32)), 30),
        b.shr(b.band(pow2, b.add_constant_64(1u64 << 40)), 38),
        b.shr(b.band(pow2, b.add_constant_64(1u64 << 48)), 46),
        b.shr(b.band(pow2, b.add_constant_64(1u64 << 56)), 54),
    ];
    let b0 = b.bxor_multi(&bit0_terms);
    let b1 = b.bxor_multi(&bit1_terms);
    let b2 = b.bxor_multi(&bit2_terms);
    b.bxor_multi(&[b0, b1, b2])
}

fn build_token_stage(
    b: &CircuitBuilder,
    stmt: &JpegStatement,
    batches: &[TokenBatchWires],
    r1: (Wire, Wire),
    r2: (Wire, Wire),
) -> StreamSummary {
    let zero = b.add_constant(Word::ZERO);
    let one = b.add_constant_64(1);
    let all_one = b.add_constant(Word::ALL_ONE);
    let mask_32 = b.add_constant_64(0xFFFF_FFFF);
    let mask_11 = b.add_constant_64(0x7FF);
    let c_64 = b.add_constant_64(64);
    let c_2048 = b.add_constant_64(2048);

    let blocks_per_mcu = stmt.mcu_blocks.len();
    let total_blocks = stmt.n_mcus * blocks_per_mcu;
    let total_blocks_w = b.add_constant_64(total_blocks as u64);
    let blocks_per_mcu_w = b.add_constant_64(blocks_per_mcu as u64);
    let last_blk_in_mcu_w = b.add_constant_64((blocks_per_mcu - 1) as u64);
    let ri_w = b.add_constant_64(stmt.restart_interval as u64);

    // Block/MCU FSM state carried across all tokens.
    let mut done = zero; // MSB-bool
    let mut slot = zero; // 0..63
    let mut blk_in_mcu = zero; // 0..blocks_per_mcu-1
    let mut blk_cnt = zero; // 0..total_blocks
    let mut prev_was_zrl = zero; // MSB-bool
    let mut dc_pred: Vec<Wire> = vec![zero; stmt.num_comps];

    // Bit-packer & Horner state.
    let mut buf = zero;
    let mut pow2 = one;
    let mut n_words = zero;
    let mut acc1 = (zero, zero);
    let mut acc2 = (zero, zero);

    // Restart tracking (only active when restart_interval > 0).
    let mut mcu_in_ri = zero;
    let mut rst_cnt = zero;
    let mut rst_acc1 = (zero, zero);
    let mut rst_acc2 = (zero, zero);

    // Detect standard 4:2:0 / 4:2:2 / 4:4:4 fast layout where blocks `0..n_y` are component 0
    // (luma) and the last two blocks are components 1 and 2 (chroma) sharing table slots.
    let is_standard_ycbcr = stmt.num_comps == 3
        && blocks_per_mcu >= 3
        && stmt.mcu_blocks[..blocks_per_mcu - 2].iter().all(|m| {
            m.comp_idx == 0
                && m.dc_table_slot == stmt.mcu_blocks[0].dc_table_slot
                && m.ac_table_slot == stmt.mcu_blocks[0].ac_table_slot
        })
        && stmt.mcu_blocks[blocks_per_mcu - 2].comp_idx == 1
        && stmt.mcu_blocks[blocks_per_mcu - 1].comp_idx == 2;
    let c1_idx_w = b.add_constant_64(blocks_per_mcu.saturating_sub(2) as u64);
    let c2_idx_w = b.add_constant_64(blocks_per_mcu.saturating_sub(1) as u64);

    for batch in batches.iter() {
        let bb = b;

        // Step A: Decode 4-bit nibbles -> 175 minterms + transpose symbols & (half, amp_mask).
        let lo_nib = decode_nibble_16(
            bb,
            [
                batch.sym_bits[0],
                batch.sym_bits[1],
                batch.sym_bits[2],
                batch.sym_bits[3],
            ],
        );
        let hi_nib = decode_nibble_16(
            bb,
            [
                batch.sym_bits[4],
                batch.sym_bits[5],
                batch.sym_bits[6],
                batch.sym_bits[7],
            ],
        );

        let m_eob = bb.band(hi_nib[0], lo_nib[0]);
        let m_zrl = bb.band(hi_nib[15], lo_nib[0]);
        let mut m_nz = [[zero; 10]; 16];
        for s in 0..10 {
            let mut row_xor = Vec::with_capacity(16);
            row_xor.push(lo_nib[s + 1]);
            for r in 0..15 {
                let prod = bb.band(hi_nib[r], lo_nib[s + 1]);
                m_nz[r][s] = prod;
                row_xor.push(prod);
            }
            m_nz[15][s] = bb.bxor_multi(&row_xor);
        }
        let mut d_minterms = [zero; 12];
        d_minterms[0] = m_eob;
        d_minterms[1..=10].copy_from_slice(&m_nz[0][..10]);
        d_minterms[11] = bb.band(hi_nib[0], lo_nib[11]);

        // Transpose 8x64 symbols -> 8 words of 8 bytes each (12 ANDs).
        let sym_transposed = transpose_8x64(bb, batch.sym_bits);

        // Compute `half` (bits 0..11) and `amp_mask` (bits 16..27) in bit-sliced form from `lo_nib`,
        // then transpose both together in one 32x64 butterfly (80 ANDs).
        let mut ha_planes = [zero; 32];
        for bit in 0..11 {
            ha_planes[bit] = lo_nib[bit + 1];
            let mask_terms: Vec<Wire> = ((bit + 1)..=11).map(|s| lo_nib[s]).collect();
            ha_planes[16 + bit] = bb.bxor_multi(&mask_terms);
        }
        let ha_transposed = transpose_32x64(bb, ha_planes);

        // Step B: Per-token Block/MCU FSM & DC predictor chaining for k = 0..64.
        let mut active_terms = Vec::with_capacity(BATCH_SIZE);
        let mut is_dc_terms = Vec::with_capacity(BATCH_SIZE);
        let mut dc_sel_lo_terms = Vec::with_capacity(BATCH_SIZE);
        let mut dc_sel_hi_terms = Vec::with_capacity(BATCH_SIZE);
        let mut ac_sel_lo_terms = Vec::with_capacity(BATCH_SIZE);
        let mut ac_sel_hi_terms = Vec::with_capacity(BATCH_SIZE);
        let mut amp_per_tok = [zero; BATCH_SIZE];
        let mut restart_flags = [zero; BATCH_SIZE];

        for k in 0..BATCH_SIZE {
            let g = (k / 8) as u32;
            let j = k % 8;
            let sym_k = bb.extract_byte(sym_transposed[j], g);
            let run_k = bb.shr(sym_k, 4);

            // Extract 11-bit amplitude witness.
            let amp_word = batch.amp_packed[k / 5];
            let amp_shift = ((k % 5) * 11) as u32;
            let amp_k = bb.band(bb.shr(amp_word, amp_shift), mask_11);
            amp_per_tok[k] = amp_k;

            // Extract `(half_k, amp_mask_k)` from transposed word.
            let ha_word = if k < 32 {
                bb.band(ha_transposed[k], mask_32)
            } else {
                bb.shr(ha_transposed[k - 32], 32)
            };
            let half_k = bb.band(ha_word, mask_11);
            let amp_mask_k = bb.band(bb.shr(ha_word, 16), mask_11);

            let active = bb.bnot(done);
            let active_full = bb.sar(active, 63);

            // Enforce `amp_k < (1 << size)` when active and `amp_k == 0` when inactive.
            let eff_amp_mask = bb.band(amp_mask_k, active_full);
            bb.assert_zero("amp_range", bb.band(amp_k, bb.bnot(eff_amp_mask)));

            let is_dc = bb.icmp_eq(slot, zero);
            let is_dc_active = bb.band(active, is_dc);
            let is_ac_active = bb.band(active, bb.bnot(is_dc));

            // EOB and ZRL flags read directly from bit `k` of `m_eob` / `m_zrl` (0 ANDs!).
            let is_eob = bb.shl(m_eob, (63 - k) as u32);
            let is_zrl = bb.shl(m_zrl, (63 - k) as u32);

            // Identify current block's component & DHT table slots from `blk_in_mcu`.
            let (comp_flags, dc_sel_lo, dc_sel_hi, ac_sel_lo, ac_sel_hi) = if is_standard_ycbcr {
                let is_c1 = bb.icmp_eq(blk_in_mcu, c1_idx_w);
                let is_c2 = bb.icmp_eq(blk_in_mcu, c2_idx_w);
                let is_chroma = bb.bxor(is_c1, is_c2);
                let is_c0 = bb.bnot(is_chroma);
                let pick_bit = |slot_fn: fn(&crate::jpeg::McuBlockInfo) -> usize, bit: usize| {
                    let b0 = (slot_fn(&stmt.mcu_blocks[0]) >> bit) & 1;
                    let b1 = (slot_fn(&stmt.mcu_blocks[blocks_per_mcu - 2]) >> bit) & 1;
                    let b2 = (slot_fn(&stmt.mcu_blocks[blocks_per_mcu - 1]) >> bit) & 1;
                    match (b0, b1, b2) {
                        (0, 0, 0) => zero,
                        (1, 1, 1) => all_one,
                        (0, 1, 1) => is_chroma,
                        (1, 0, 0) => is_c0,
                        _ => {
                            let mut parts = Vec::new();
                            if b0 == 1 {
                                parts.push(is_c0);
                            }
                            if b1 == 1 {
                                parts.push(is_c1);
                            }
                            if b2 == 1 {
                                parts.push(is_c2);
                            }
                            bb.bxor_multi(&parts)
                        }
                    }
                };
                (
                    vec![is_c0, is_c1, is_c2],
                    pick_bit(|m| m.dc_table_slot, 0),
                    pick_bit(|m| m.dc_table_slot, 1),
                    pick_bit(|m| m.ac_table_slot, 0),
                    pick_bit(|m| m.ac_table_slot, 1),
                )
            } else {
                let blk_eq: Vec<Wire> = (0..blocks_per_mcu)
                    .map(|bi| {
                        if blocks_per_mcu == 1 {
                            all_one
                        } else {
                            bb.icmp_eq(blk_in_mcu, bb.add_constant_64(bi as u64))
                        }
                    })
                    .collect();

                let mut comp_flags = vec![zero; stmt.num_comps];
                let mut dc_lo_list = Vec::new();
                let mut dc_hi_list = Vec::new();
                let mut ac_lo_list = Vec::new();
                let mut ac_hi_list = Vec::new();
                for (bi, info) in stmt.mcu_blocks.iter().enumerate() {
                    comp_flags[info.comp_idx] = if comp_flags[info.comp_idx] == zero {
                        blk_eq[bi]
                    } else {
                        bb.bxor(comp_flags[info.comp_idx], blk_eq[bi])
                    };
                    if (info.dc_table_slot & 1) != 0 {
                        dc_lo_list.push(blk_eq[bi]);
                    }
                    if (info.dc_table_slot & 2) != 0 {
                        dc_hi_list.push(blk_eq[bi]);
                    }
                    if (info.ac_table_slot & 1) != 0 {
                        ac_lo_list.push(blk_eq[bi]);
                    }
                    if (info.ac_table_slot & 2) != 0 {
                        ac_hi_list.push(blk_eq[bi]);
                    }
                }
                let dc_sel_lo = if dc_lo_list.is_empty() {
                    zero
                } else {
                    bb.bxor_multi(&dc_lo_list)
                };
                let dc_sel_hi = if dc_hi_list.is_empty() {
                    zero
                } else {
                    bb.bxor_multi(&dc_hi_list)
                };
                let ac_sel_lo = if ac_lo_list.is_empty() {
                    zero
                } else {
                    bb.bxor_multi(&ac_lo_list)
                };
                let ac_sel_hi = if ac_hi_list.is_empty() {
                    zero
                } else {
                    bb.bxor_multi(&ac_hi_list)
                };
                (comp_flags, dc_sel_lo, dc_sel_hi, ac_sel_lo, ac_sel_hi)
            };

            // Pack per-token flags into 64-bit bitmasks for Step C.
            let shift_k = k as u32;
            active_terms.push(bb.shl(bb.shr(active, 63), shift_k));
            is_dc_terms.push(bb.shl(bb.shr(is_dc, 63), shift_k));
            if stmt.dc_tables.len() > 1 {
                dc_sel_lo_terms.push(bb.shl(bb.shr(dc_sel_lo, 63), shift_k));
            }
            if stmt.dc_tables.len() > 2 {
                dc_sel_hi_terms.push(bb.shl(bb.shr(dc_sel_hi, 63), shift_k));
            }
            if stmt.ac_tables.len() > 1 {
                ac_sel_lo_terms.push(bb.shl(bb.shr(ac_sel_lo, 63), shift_k));
            }
            if stmt.ac_tables.len() > 2 {
                ac_sel_hi_terms.push(bb.shl(bb.shr(ac_sel_hi, 63), shift_k));
            }

            // DC difference chaining and `[-2048, 2047]` range check.
            let is_neg = bb.icmp_ult(amp_k, half_k);
            let (diff_neg, _) = bb.isub_bin_bout(amp_k, amp_mask_k, zero);
            let diff = bb.select(is_neg, diff_neg, amp_k);

            let cur_pred = match stmt.num_comps {
                1 => dc_pred[0],
                2 => bb.select(comp_flags[1], dc_pred[1], dc_pred[0]),
                3 => {
                    let p01 = bb.select(comp_flags[1], dc_pred[1], dc_pred[0]);
                    bb.select(comp_flags[2], dc_pred[2], p01)
                }
                n => panic!("unsupported component count: {n}"),
            };
            let (new_dc, _) = bb.iadd(cur_pred, diff);
            let (shifted_dc, _) = bb.iadd(new_dc, c_2048);
            bb.assert_eq_cond("dc_range", bb.shr(shifted_dc, 12), zero, is_dc_active);
            for c in 0..stmt.num_comps {
                let upd_c = bb.band(is_dc_active, comp_flags[c]);
                dc_pred[c] = bb.select(upd_c, new_dc, dc_pred[c]);
            }

            // AC slot progression and canonical ZRL-before-EOB check.
            bb.assert_false(
                "zrl_before_eob",
                bb.band(is_ac_active, bb.band(is_eob, prev_was_zrl)),
            );
            prev_was_zrl = bb.band(is_ac_active, is_zrl);

            let (slot_plus_run, _) = bb.iadd(slot, run_k);
            let (new_slot, _) = bb.iadd(slot_plus_run, one);
            let is_ac_non_eob = bb.band(is_ac_active, bb.bnot(is_eob));
            bb.assert_false(
                "ac_slot_ovf",
                bb.band(is_ac_non_eob, bb.icmp_ugt(new_slot, c_64)),
            );
            let hit_64 = bb.icmp_eq(new_slot, c_64);
            bb.assert_false(
                "zrl_hits_64",
                bb.band(is_ac_non_eob, bb.band(is_zrl, hit_64)),
            );

            let block_done = bb.band(is_ac_active, bb.bor(is_eob, hit_64));
            let slot_if_ac = bb.band(new_slot, bb.bnot(bb.sar(block_done, 63)));
            let slot_if_active = bb.select(is_dc, one, slot_if_ac);
            slot = bb.band(slot_if_active, active_full);

            // Advance block counters and done flag.
            let blk_done_bit = bb.shr(block_done, 63);
            let (blk_cnt_next, _) = bb.iadd(blk_cnt, blk_done_bit);
            blk_cnt = blk_cnt_next;
            let done_next = bb.icmp_eq(blk_cnt, total_blocks_w);

            let mcu_done = if blocks_per_mcu == 1 {
                block_done
            } else {
                let is_last_bim = bb.icmp_eq(blk_in_mcu, last_blk_in_mcu_w);
                let (bim_inc, _) = bb.iadd(blk_in_mcu, blk_done_bit);
                let wrap = bb.icmp_eq(bim_inc, blocks_per_mcu_w);
                blk_in_mcu = bb.band(bim_inc, bb.bnot(bb.sar(wrap, 63)));
                bb.band(block_done, is_last_bim)
            };

            if stmt.restart_interval > 0 {
                let (mcu_ri_inc, _) = bb.iadd(mcu_in_ri, bb.shr(mcu_done, 63));
                let hit_ri = bb.icmp_eq(mcu_ri_inc, ri_w);
                let is_restart = bb.band(hit_ri, bb.bnot(done_next));
                mcu_in_ri = bb.band(mcu_ri_inc, bb.bnot(bb.sar(hit_ri, 63)));
                let keep_pred_mask = bb.bnot(bb.sar(is_restart, 63));
                for c in 0..stmt.num_comps {
                    dc_pred[c] = bb.band(dc_pred[c], keep_pred_mask);
                }
                restart_flags[k] = is_restart;
            }

            done = done_next;
        }

        // Step C: 64-token bit-sliced DHT table evaluation & transpose out.
        let active_mask = bb.bxor_multi(&active_terms);
        let is_dc_mask = bb.bxor_multi(&is_dc_terms);
        let dc_sel_lo_mask = if dc_sel_lo_terms.is_empty() {
            zero
        } else {
            bb.bxor_multi(&dc_sel_lo_terms)
        };
        let dc_sel_hi_mask = if dc_sel_hi_terms.is_empty() {
            zero
        } else {
            bb.bxor_multi(&dc_sel_hi_terms)
        };
        let ac_sel_lo_mask = if ac_sel_lo_terms.is_empty() {
            zero
        } else {
            bb.bxor_multi(&ac_sel_lo_terms)
        };
        let ac_sel_hi_mask = if ac_sel_hi_terms.is_empty() {
            zero
        } else {
            bb.bxor_multi(&ac_sel_hi_terms)
        };

        let dc_group: Vec<DhtPlanes> = stmt
            .dc_tables
            .iter()
            .map(|t| eval_dc_table(bb, t, &d_minterms))
            .collect();
        let ac_group: Vec<DhtPlanes> = stmt
            .ac_tables
            .iter()
            .map(|t| eval_ac_table(bb, t, m_eob, m_zrl, &m_nz))
            .collect();

        let dc_sel = mux_dht_group(bb, &dc_group, dc_sel_lo_mask, dc_sel_hi_mask);
        let ac_sel = mux_dht_group(bb, &ac_group, ac_sel_lo_mask, ac_sel_hi_mask);

        let valid_mask = mux_lanes(bb, is_dc_mask, dc_sel.valid, ac_sel.valid);
        bb.assert_zero(
            "invalid_huff_sym",
            bb.band(active_mask, bb.bnot(valid_mask)),
        );

        let code_sel: [Wire; 27] = array::from_fn(|i| {
            let raw = mux_lanes(
                bb,
                is_dc_mask,
                dc_sel.code_shifted[i],
                ac_sel.code_shifted[i],
            );
            bb.band(raw, active_mask)
        });
        let len_sel: [Wire; 5] =
            array::from_fn(|i| mux_lanes(bb, is_dc_mask, dc_sel.total_len[i], ac_sel.total_len[i]));

        let pow2_raw = decode_len_to_pow2(bb, len_sel);
        let mut pow2_planes = [zero; 32];
        pow2_planes[0] = bb.bnot(active_mask);
        for i in 1..=27 {
            pow2_planes[i] = bb.band(pow2_raw[i], active_mask);
        }

        let mut code_planes = [zero; 32];
        code_planes[..27].copy_from_slice(&code_sel[..27]);

        let code_transposed = transpose_32x64(bb, code_planes);
        let pow2_transposed = transpose_32x64(bb, pow2_planes);

        // Step D: Per-token 3-IMUL bit-packer + 2-token grouped Horner updates.
        let mut pair_flush_0 = zero;
        let mut pair_word_0 = zero;

        for k in 0..BATCH_SIZE {
            let code_sh_k = if k < 32 {
                bb.band(code_transposed[k], mask_32)
            } else {
                bb.shr(code_transposed[k - 32], 32)
            };
            let pow2_len_k = if k < 32 {
                bb.band(pow2_transposed[k], mask_32)
            } else {
                bb.shr(pow2_transposed[k - 32], 32)
            };

            let token_val = bb.bxor(code_sh_k, amp_per_tok[k]);
            let (next_buf, next_pow2, did_flush, flushed) =
                bitpack_step(bb, buf, pow2, token_val, pow2_len_k, "bp.hi", "bp.lo");
            buf = next_buf;
            pow2 = next_pow2;

            if stmt.restart_interval == 0 {
                // Group 2 consecutive tokens per Horner update (at most one flush per pair since 2*27 < 64).
                if (k & 1) == 0 {
                    pair_flush_0 = did_flush;
                    pair_word_0 = flushed;
                } else {
                    let pair_flush = bb.bxor(pair_flush_0, did_flush);
                    let pair_word = bb.select(pair_flush_0, pair_word_0, flushed);
                    acc1 = horner_step(bb, acc1, r1, pair_word, pair_flush);
                    acc2 = horner_step(bb, acc2, r2, pair_word, pair_flush);
                    let (nw, _) = bb.iadd(n_words, bb.shr(pair_flush, 63));
                    n_words = nw;
                }
            } else {
                // With restart intervals enabled, update Horner immediately before any restart
                // byte-alignment padding so `n_words` and `pow2` reflect the exact byte offset.
                acc1 = horner_step(bb, acc1, r1, flushed, did_flush);
                acc2 = horner_step(bb, acc2, r2, flushed, did_flush);
                let (nw, _) = bb.iadd(n_words, bb.shr(did_flush, 63));
                n_words = nw;

                let is_rst = restart_flags[k];
                let (nb, np, nw2, a1, a2) = pad_to_byte_cond(
                    bb,
                    buf,
                    pow2,
                    n_words,
                    acc1,
                    acc2,
                    r1,
                    r2,
                    is_rst,
                    "rst_pad.hi",
                    "rst_pad.lo",
                );
                buf = nb;
                pow2 = np;
                n_words = nw2;
                acc1 = a1;
                acc2 = a2;

                let tail_bytes = tail_bytes_from_aligned_pow2(bb, pow2);
                let dst_bytes_here = bb.bxor(bb.shl(n_words, 3), tail_bytes);
                let rst_entry = bb.bxor(bb.shl(rst_cnt, 32), dst_bytes_here);
                rst_acc1 = horner_step(bb, rst_acc1, r1, rst_entry, is_rst);
                rst_acc2 = horner_step(bb, rst_acc2, r2, rst_entry, is_rst);
                let (rc_next, _) = bb.iadd(rst_cnt, bb.shr(is_rst, 63));
                rst_cnt = rc_next;
            }
        }
    }

    // All blocks of all MCUs must have completed.
    b.assert_true("all_blocks_done", done);

    // Final 1-bit byte-alignment padding at end of scan.
    let (buf, pow2, n_words, acc1, acc2) = pad_to_byte_cond(
        b,
        buf,
        pow2,
        n_words,
        acc1,
        acc2,
        r1,
        r2,
        all_one,
        "final_pad.hi",
        "final_pad.lo",
    );

    StreamSummary {
        n_words,
        tail_buf: buf,
        tail_pow2: pow2,
        acc1,
        acc2,
        rst_cnt,
        rst_acc1,
        rst_acc2,
    }
}
