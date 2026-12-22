//! Conversions between SHA-256 bytes, big-endian `u32` words, and Flock's
//! 128-bit committed `F128` words, plus FIPS 180-4 SHA-256 padding plans.
//!
//! In Flock's SHA-256 R1CS (`flock_prover::r1cs_hashes::sha2`), each 32-bit
//! SHA-256 word `w` occupies 32 consecutive bits LSB-first (`bit b` of `u32`
//! sits at offset `32 * w + b`). Four consecutive `u32` words pack into one
//! `F128`:
//! - `lo` holds `w[0]` (bits `0..32`) and `w[1]` (bits `32..64`),
//! - `hi` holds `w[2]` (bits `0..32`) and `w[3]` (bits `32..64`).
//!
//! Because SHA-256 parses input bytes into big-endian `u32` words, byte `b`
//! (`0..16`) of a 16-byte chunk belongs to `u32` word `b / 4` at byte offset
//! `b % 4` from the MSB — i.e., bit offset `32 * (b / 4) + 8 * (3 - b % 4)`.

use flock_field::F128;

/// Pack four SHA-256 `u32` words into one committed `F128` word.
#[inline]
pub fn pack_u32x4(words: [u32; 4]) -> F128 {
    F128::new(
        words[0] as u64 | ((words[1] as u64) << 32),
        words[2] as u64 | ((words[3] as u64) << 32),
    )
}

/// Unpack one committed `F128` word into four SHA-256 `u32` words.
#[inline]
pub fn unpack_u32x4(word: F128) -> [u32; 4] {
    [
        word.lo as u32,
        (word.lo >> 32) as u32,
        word.hi as u32,
        (word.hi >> 32) as u32,
    ]
}

/// Pack an 8-word SHA-256 chaining value into two committed `F128` words.
#[inline]
pub fn pack_state(state: &[u32; 8]) -> [F128; 2] {
    [
        pack_u32x4([state[0], state[1], state[2], state[3]]),
        pack_u32x4([state[4], state[5], state[6], state[7]]),
    ]
}

/// Unpack two committed `F128` words into an 8-word SHA-256 chaining value.
#[inline]
pub fn unpack_state(words: [F128; 2]) -> [u32; 8] {
    let a = unpack_u32x4(words[0]);
    let b = unpack_u32x4(words[1]);
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

/// Pack a 16-byte message chunk into one `F128` word (four big-endian `u32`s).
#[inline]
pub fn pack_chunk16_bytes(bytes: &[u8; 16]) -> F128 {
    let words = std::array::from_fn(|i| {
        u32::from_be_bytes([
            bytes[4 * i],
            bytes[4 * i + 1],
            bytes[4 * i + 2],
            bytes[4 * i + 3],
        ])
    });
    pack_u32x4(words)
}

/// Pack a 64-byte SHA-256 message block into four `F128` words.
#[inline]
pub fn pack_block_bytes(block: &[u8; 64]) -> [F128; 4] {
    std::array::from_fn(|w| {
        let chunk: &[u8; 16] = block[16 * w..16 * w + 16].try_into().unwrap();
        pack_chunk16_bytes(chunk)
    })
}

/// Convert an 8-word SHA-256 digest state into 32 big-endian digest bytes.
#[inline]
pub fn state_to_digest_bytes(state: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, &w) in state.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
    }
    out
}

/// Convert two committed digest `F128` words into 32 big-endian digest bytes.
#[inline]
pub fn digest_words_to_bytes(words: [F128; 2]) -> [u8; 32] {
    state_to_digest_bytes(&unpack_state(words))
}

/// Convert 32 big-endian digest bytes into two committed `F128` words.
#[inline]
pub fn digest_bytes_to_words(digest: &[u8; 32]) -> [F128; 2] {
    let state: [u32; 8] = std::array::from_fn(|i| {
        u32::from_be_bytes([
            digest[4 * i],
            digest[4 * i + 1],
            digest[4 * i + 2],
            digest[4 * i + 3],
        ])
    });
    pack_state(&state)
}

/// Bit position (`0..128`) within a committed `F128` message word of bit
/// `bit_in_byte` (`0..8`, LSB = 0) of byte `byte_in_word` (`0..16`).
#[inline]
pub const fn byte_bit_position(byte_in_word: usize, bit_in_byte: usize) -> usize {
    let u32_idx = byte_in_word / 4;
    let byte_in_u32 = byte_in_word % 4;
    32 * u32_idx + 8 * (3 - byte_in_u32) + bit_in_byte
}

/// Bitmask with `1` on every bit belonging to message bytes `0..rem` and `0` on
/// bytes `rem..16`, in the committed `F128` bit order.
pub fn prefix_bit_mask(rem: usize) -> F128 {
    assert!(rem <= 16, "rem {rem} out of range 0..=16");
    let (mut lo, mut hi) = (0u64, 0u64);
    for byte in 0..rem {
        for bit in 0..8 {
            let pos = byte_bit_position(byte, bit);
            if pos < 64 {
                lo |= 1u64 << pos;
            } else {
                hi |= 1u64 << (pos - 64);
            }
        }
    }
    F128::new(lo, hi)
}

/// Number of 64-byte SHA-256 compression blocks after standard FIPS 180-4
/// padding for a message of `message_len` bytes.
#[inline]
pub const fn padded_block_count(message_len: usize) -> usize {
    (message_len + 8) / 64 + 1
}

/// Classification of one 128-bit message word (`16` bytes) in a padded SHA-256
/// message of known public byte length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MessageWordKind {
    /// All 16 bytes are private message bytes.
    Private,
    /// Bytes `0..rem` are private message bytes; bytes `rem..16` are fixed
    /// SHA-256 padding bytes encoded in `pad_const` (with bytes `0..rem` zero).
    Partial { rem: usize, pad_const: F128 },
    /// All 16 bytes are fixed SHA-256 padding bytes.
    Fixed(F128),
}

/// Padding layout for a message of `message_len` bytes.
///
/// Only the tail words from `full_msg_words = message_len / 16` up to
/// `4 * n_blocks` carry padding; every earlier word is pure private witness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PaddingPlan {
    pub message_len: usize,
    pub n_blocks: usize,
    pub full_msg_words: usize,
    pub rem: usize,
    /// Classification of every word from `full_msg_words` to `4 * n_blocks`.
    pub tail_words: Vec<MessageWordKind>,
}

impl PaddingPlan {
    /// Compute the exact FIPS 180-4 padding layout for `message_len` bytes.
    pub fn for_length(message_len: usize) -> Self {
        let bit_len = (message_len as u64)
            .checked_mul(8)
            .expect("message bit length overflows u64");
        let n_blocks = padded_block_count(message_len);
        let total_bytes = 64 * n_blocks;
        let full_msg_words = message_len / 16;
        let rem = message_len % 16;

        let tail_byte_start = 16 * full_msg_words;
        let tail_len = total_bytes - tail_byte_start;
        debug_assert!(tail_len.is_multiple_of(16) && tail_len <= 128);

        // Materialize only the padding bytes within `[tail_byte_start, total_bytes)`.
        // Message byte positions `[0, rem)` remain 0 so the boundary word's
        // constant holds pure padding bits.
        let mut tail = vec![0u8; tail_len];
        tail[rem] = 0x80;
        let len_offset = tail_len - 8;
        tail[len_offset..tail_len].copy_from_slice(&bit_len.to_be_bytes());

        let n_tail_words = tail_len / 16;
        let mut tail_words = Vec::with_capacity(n_tail_words);
        for w in 0..n_tail_words {
            let chunk: &[u8; 16] = tail[16 * w..16 * w + 16].try_into().unwrap();
            let packed = pack_chunk16_bytes(chunk);
            if w == 0 && rem != 0 {
                tail_words.push(MessageWordKind::Partial {
                    rem,
                    pad_const: packed,
                });
            } else {
                tail_words.push(MessageWordKind::Fixed(packed));
            }
        }

        Self {
            message_len,
            n_blocks,
            full_msg_words,
            rem,
            tail_words,
        }
    }

    /// Classification of global 128-bit message word `word_idx` (`0..4*n_blocks`).
    #[inline]
    pub fn word_kind(&self, word_idx: usize) -> MessageWordKind {
        if word_idx < self.full_msg_words {
            MessageWordKind::Private
        } else {
            self.tail_words[word_idx - self.full_msg_words]
        }
    }

    /// Whether the message boundary splits a 128-bit word (`message_len % 16 != 0`).
    #[inline]
    pub fn has_partial_word(&self) -> bool {
        self.rem != 0
    }
}

/// Format a 32-byte digest as lowercase hexadecimal.
pub fn digest_to_hex(digest: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for &b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}
