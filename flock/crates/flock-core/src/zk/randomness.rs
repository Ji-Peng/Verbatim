//! The prover's randomness in zero-knowledge mode: one fresh seed per proof
//! attempt, and one documented derivation of every random object from it.
//!
//! # Source
//!
//! [`ZkRandomness::fresh`] reads a 32-byte seed from the operating system's
//! generator (the `getrandom` crate: `getrandom(2)` on Linux, `getentropy`
//! on macOS, `BCryptGenRandom` on Windows). [`ZkRandomness::from_seed`] takes
//! the seed from the caller; it exists for tests and reproducible
//! measurements and must not be used to make real proofs.
//!
//! # Derivation
//!
//! Every random object is read from one output stream of keyed BLAKE3 in
//! extendable-output mode,
//!
//! ```text
//! stream(S, i) = BLAKE3-XOF( key = seed, input = label(S) ‖ i as u64 LE )
//! ```
//!
//! with a stream label `label(S)` per kind of object ([`ZkStream`]) and an
//! index `i`. No label is a prefix of another, so distinct `(S, i)` give
//! distinct inputs. A field word is 16 consecutive output bytes read as the
//! little-endian pair `(lo, hi)`; word `w` of a stream is bytes
//! `[16w, 16w + 16)`.
//!
//! | object | stream | index | words |
//! |---|---|---|---|
//! | free-region words (one-time pads, the random words `u, v` of the product triples; the derived triple words overwrite their own slots) | `flock-zk-free-region-v1` | 0 | word `j` = free word `j` |
//! | mask-table rows (15 random words per row after the fixed pin word) | `flock-zk-mask-table-rows-v1` | 0 | row `r` = words `15r .. 15r + 15` |
//! | level-0 extension `E_l` of committed lane `l` | `flock-zk-level0-extension-v1` | `l` | `R` words |
//! | level-0 mask lane `i ∈ {0, 1}` | `flock-zk-level0-mask-lane-v1` | `i` | `2^D` data words, then `R` extension words |
//! | level-0 leaf salts | `flock-zk-level0-leaf-salt-v1` | 0 | salt of leaf `x` = bytes of word `x` |
//!
//! # One instance per attempt
//!
//! A proof attempt uses exactly one [`ZkRandomness`] and derives all of the
//! above from it. Every restart — the bit-mask rank test failing, a zero
//! grand product, or a zero level-0 challenge `ζ'` or `ζ` — discards the
//! attempt and starts over with a new instance from the source domain-separated
//! by the 0-based attempt index ([`ZkRandomness::with_attempt`],
//! [`restart_with_fresh_randomness`]): the extensions and the mask lanes are
//! bound by the level-0 commitment, so a restart re-commits under an
//! attempt-separated seed without any cross-attempt collision abort. The type
//! is neither `Clone` nor `Copy`, and its seed never enters a transcript.
//!
//! # Zeroizing
//!
//! Overwritten with zeros when released ([`super::wipe`]):
//! - the seed of every [`ZkRandomness`] (also the copy that
//!   [`crate::pcs::commit::LevelZeroMasks`] keeps to regenerate the mask
//!   lanes);
//! - the free-region words and the extension coefficients returned by this
//!   type ([`WipeOnDrop`]);
//! - the leaf tails of [`crate::pcs::commit::LevelZeroMasks`] (mask-lane
//!   symbols and the salts of all leaves, opened or not), and the temporary
//!   mask-lane coefficients, mask codeword and salts of the masked commit;
//! - the mask row regenerated for the masked fold;
//! - the lane fold state ([`crate::pcs::ligerito::LaneFoldState`]: the
//!   unmasked folded data `f¹`, `S¹` and the per-lane statistics) and the
//!   per-lane evaluations of the stack computed for the claim masks;
//! - the data codeword of the masked commit (the unopened codeword symbols),
//!   before its buffer returns to the scratch pool;
//! - the copy of the committed stack that the merged opening moves into the
//!   level-0 opening ([`crate::pcs::ligerito::prove_level_zero_zk`]);
//! - every buffer given back to the scratch pool while a
//!   [`crate::scratch::ZkScratchGuard`] is alive (the zero-knowledge entry
//!   points and the restart loop hold one): its whole allocation, or, where
//!   the giver names the words it wrote since it took the buffer (the
//!   grouped vectors of the grand-product arguments, the wiring's cell
//!   vector, the bit bus's tables), exactly those words. The words such a
//!   giver did not write hold what the pool handed out, which by the same
//!   rule is no value of a zero-knowledge proof (or, for a buffer the pool
//!   had to allocate, memory fresh from the allocator, which the whole-
//!   allocation wipe overwrites and this one does not). Not wiped at all:
//!   buffers
//!   that held only public values, functions of the statement and the
//!   challenges that the verifier computes too (the merged opening's weight
//!   vector and its folds, the ring switch's equality indicators, the weight
//!   assist's working vectors).
//!
//! A wipe of a large buffer skips the pages that were never written: they
//! hold no data and read as zeros already ([`super::wipe`]).
//!
//! Not covered, and the caller's responsibility: the witness and the
//! committed stack `q` the caller keeps (including the free region and mask
//! rows written into it), anything the caller copies out of the wrapped buffers, buffers the
//! prover frees to the allocator without going through the pool outside the
//! objects listed above, copies in registers, on the stack or in swap, and
//! everything derived after masking (`f*`, `S*`, the proof itself), which is
//! uniform or public.

use core::fmt;

use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};

use super::wipe::{WipeOnDrop, wipe_slice};
use crate::{field::F128, scratch::ZkScratchGuard};

/// Bytes of a [`ZkRandomness`] seed.
pub const ZK_SEED_BYTES: usize = 32;

/// Bytes of one field word of a stream.
const WORD_BYTES: usize = 16;

/// The kinds of random object of a zero-knowledge proof, one output stream
/// each (see the module documentation for the layout of every stream).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ZkStream {
    /// Words of the free region: one-time pads and the triples' random words.
    FreeRegion,
    /// The random words of the mask-table rows.
    MaskTableRows,
    /// The level-0 extension coefficients `E_l` (index: lane `l`).
    LevelZeroExtension,
    /// The level-0 mask-lane coefficients (index: mask lane 0 or 1).
    LevelZeroMaskLane,
    /// The level-0 leaf salts.
    LevelZeroLeafSalt,
}

impl ZkStream {
    /// Every stream, in the order of the module documentation's table.
    pub const ALL: [Self; 5] = [
        Self::FreeRegion,
        Self::MaskTableRows,
        Self::LevelZeroExtension,
        Self::LevelZeroMaskLane,
        Self::LevelZeroLeafSalt,
    ];

    /// The domain-separation label of the stream.
    pub const fn label(self) -> &'static [u8] {
        match self {
            Self::FreeRegion => b"flock-zk-free-region-v1",
            Self::MaskTableRows => b"flock-zk-mask-table-rows-v1",
            Self::LevelZeroExtension => b"flock-zk-level0-extension-v1",
            Self::LevelZeroMaskLane => b"flock-zk-level0-mask-lane-v1",
            Self::LevelZeroLeafSalt => b"flock-zk-level0-leaf-salt-v1",
        }
    }
}

/// The source of every random object of one zero-knowledge proof attempt.
///
/// Holds a secret 32-byte seed, wiped on drop. See the module documentation
/// for the derivation and for what is zeroized.
pub struct ZkRandomness {
    seed: [u8; ZK_SEED_BYTES],
    /// Streams whose words are given explicitly instead of derived from the
    /// seed (see [`Self::with_explicit_words`]); empty in production.
    explicit: Vec<(ZkStream, u64, WipeOnDrop<Vec<F128>>)>,
}

impl ZkRandomness {
    /// A new instance seeded from the operating system's generator. Panics
    /// if the generator is unavailable; a zero-knowledge proof cannot be
    /// made without it.
    pub fn fresh() -> Self {
        Self::try_fresh()
            .expect("zero-knowledge mode needs the operating system's random generator")
    }

    /// [`Self::fresh`], returning the generator's error instead of
    /// panicking.
    pub fn try_fresh() -> Result<Self, getrandom::Error> {
        #[cfg(feature = "zk-test-seed-env")]
        if let Some(seed) = test_seed_from_env() {
            return Ok(Self {
                seed,
                explicit: Vec::new(),
            });
        }
        let mut seed = [0u8; ZK_SEED_BYTES];
        if let Err(e) = getrandom::fill(&mut seed) {
            wipe_slice(&mut seed);
            return Err(e);
        }
        Ok(Self {
            seed,
            explicit: Vec::new(),
        })
    }

    /// An instance with a caller-chosen seed: deterministic, for tests and
    /// reproducible measurements only. Compiled only into tests and builds
    /// with the `zk-test-aids` feature, so that a production build cannot
    /// make a proof from chosen randomness.
    #[cfg(any(test, feature = "zk-test-aids"))]
    pub fn from_seed(seed: [u8; ZK_SEED_BYTES]) -> Self {
        Self {
            seed,
            explicit: Vec::new(),
        }
    }

    /// This instance with the words of `stream` at `index` replaced by
    /// `words` (word `w` of the stream is `words[w]`; reading past the end
    /// panics). For tests that choose the prover's randomness, such as the
    /// coupling of two witnesses' proofs; never for real proofs. Compiled
    /// only with [`Self::from_seed`].
    #[cfg(any(test, feature = "zk-test-aids"))]
    pub fn with_explicit_words(mut self, stream: ZkStream, index: u64, words: Vec<F128>) -> Self {
        self.explicit
            .retain(|(s, i, _)| (*s, *i) != (stream, index));
        self.explicit.push((stream, index, WipeOnDrop::new(words)));
        self
    }

    /// Domain-separate this instance's seed for 0-based retry index `attempt`.
    ///
    /// Attempt `0` keeps `self.seed` unchanged so single-attempt proofs use the
    /// raw seed directly. Retries (`attempt >= 1`) replace `self.seed` with
    /// `BLAKE3_keyed(seed, "flock-zk-attempt-seed-v1" ‖ attempt_le64)` and wipe
    /// the input seed, ensuring distinct per-attempt streams even if `source`
    /// ever yields the same seed twice while preserving `duplicate()` replay
    /// within the attempt.
    pub fn with_attempt(mut self, attempt: u64) -> Self {
        if attempt == 0 {
            return self;
        }
        let mut h = blake3::Hasher::new_keyed(&self.seed);
        h.update(b"flock-zk-attempt-seed-v1");
        h.update(&attempt.to_le_bytes());
        let derived = *h.finalize().as_bytes();
        wipe_slice(&mut self.seed);
        self.seed = derived;
        self
    }

    /// A second handle on the same seed, for an object that must regenerate
    /// its stream later (the level-0 mask lanes). Both copies are wiped on
    /// drop.
    pub(crate) fn duplicate(&self) -> Self {
        Self {
            seed: self.seed,
            explicit: self
                .explicit
                .iter()
                .map(|(s, i, w)| (*s, *i, WipeOnDrop::new(w.to_vec())))
                .collect(),
        }
    }

    /// The output stream of `stream` at `index`, positioned at byte 0.
    pub fn stream(&self, stream: ZkStream, index: u64) -> blake3::OutputReader {
        let mut h = blake3::Hasher::new_keyed(&self.seed);
        h.update(stream.label());
        h.update(&index.to_le_bytes());
        h.finalize_xof()
    }

    /// Fill `out` with words `first .. first + out.len()` of `stream` at
    /// `index`. Parallel over seek-addressed blocks; the result does not
    /// depend on the split.
    pub fn fill_words(&self, stream: ZkStream, index: u64, first: usize, out: &mut [F128]) {
        if let Some((_, _, words)) = self
            .explicit
            .iter()
            .find(|(s, i, _)| (*s, *i) == (stream, index))
        {
            out.copy_from_slice(&words[first..first + out.len()]);
            return;
        }
        fill_stream_words(&self.stream(stream, index), first, out);
    }

    /// Serial counterpart of [`Self::fill_words`] for callers already executing
    /// inside a parallel chunk loop: uses a 4 KiB stack buffer (wiped before
    /// return) with zero heap allocations and zero nested Rayon dispatches.
    pub(crate) fn fill_words_serial(
        &self,
        stream: ZkStream,
        index: u64,
        first: usize,
        out: &mut [F128],
    ) {
        if out.is_empty() {
            return;
        }
        if let Some((_, _, words)) = self
            .explicit
            .iter()
            .find(|(s, i, _)| (*s, *i) == (stream, index))
        {
            out.copy_from_slice(&words[first..first + out.len()]);
            return;
        }
        let mut reader = self.stream(stream, index);
        reader.set_position((first * WORD_BYTES) as u64);
        const CHUNK_WORDS: usize = 256;
        let mut buf = [0u8; CHUNK_WORDS * WORD_BYTES];
        for chunk in out.chunks_mut(CHUNK_WORDS) {
            let n_bytes = chunk.len() * WORD_BYTES;
            reader.fill(&mut buf[..n_bytes]);
            for (w, bytes) in chunk.iter_mut().zip(buf[..n_bytes].as_chunks::<WORD_BYTES>().0) {
                *w = le_word(bytes);
            }
        }
        wipe_slice(&mut buf);
    }

    /// The first `n` words of `stream` at `index`.
    pub fn words(&self, stream: ZkStream, index: u64, n: usize) -> WipeOnDrop<Vec<F128>> {
        let mut out = WipeOnDrop::new(vec![F128::ZERO; n]);
        self.fill_words(stream, index, 0, &mut out);
        out
    }

    /// `n` uniform free-region words: the pads and the triples' random
    /// words. The caller derives the triple words into their slots
    /// afterwards.
    pub fn free_region_words(&self, n: usize) -> WipeOnDrop<Vec<F128>> {
        self.words(ZkStream::FreeRegion, 0, n)
    }

    /// The level-0 extensions of `lanes` committed lanes, `ext_len` uniform
    /// words each, lane-major (lane `l` is words `l·R .. (l + 1)·R`), the
    /// layout [`crate::pcs::LevelZeroExtension`] reads.
    pub fn level_zero_extension(&self, lanes: usize, ext_len: usize) -> WipeOnDrop<Vec<F128>> {
        let mut out = WipeOnDrop::new(vec![F128::ZERO; lanes * ext_len]);
        if ext_len > 0 {
            for (l, lane) in out.chunks_exact_mut(ext_len).enumerate() {
                self.fill_words(ZkStream::LevelZeroExtension, l as u64, 0, lane);
            }
        }
        out
    }
}

impl Drop for ZkRandomness {
    fn drop(&mut self) {
        wipe_slice(&mut self.seed);
    }
}

impl fmt::Debug for ZkRandomness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ZkRandomness(<secret>)")
    }
}

/// The word encoded by 16 stream bytes: the little-endian pair `(lo, hi)`.
fn le_word(bytes: &[u8; WORD_BYTES]) -> F128 {
    F128::new(
        u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")),
        u64::from_le_bytes(bytes[8..].try_into().expect("8 bytes")),
    )
}

/// Words `first ..` of `stream` into `out`, in parallel seek-addressed
/// blocks.
fn fill_stream_words(stream: &blake3::OutputReader, first: usize, out: &mut [F128]) {
    const BLOCK: usize = 1 << 12;
    out.par_chunks_mut(BLOCK)
        .enumerate()
        .for_each(|(b, words)| {
            let mut reader = stream.clone();
            reader.set_position(((first + b * BLOCK) * WORD_BYTES) as u64);
            let mut buf = WipeOnDrop::new(vec![0u8; words.len() * WORD_BYTES]);
            reader.fill(&mut buf);
            for (w, bytes) in words.iter_mut().zip(buf.as_chunks::<WORD_BYTES>().0) {
                *w = le_word(bytes);
            }
        });
}

/// An attempt that was accepted, and how many attempts it took.
#[derive(Debug)]
pub struct Restarted<T> {
    /// The output of the accepted attempt.
    pub output: T,
    /// Number of attempts made, the accepted one included (at least 1).
    pub attempts: usize,
}

/// Every attempt asked for a restart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exhausted<E> {
    /// Number of attempts made.
    pub attempts: usize,
    /// Why the last attempt was discarded.
    pub last: E,
}

impl<E: fmt::Display> fmt::Display for Exhausted<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "zero-knowledge proof restarted on all {} attempts (last: {})",
            self.attempts, self.last
        )
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for Exhausted<E> {}

/// Run `attempt` until it returns `Ok`, at most `max_attempts` times, each
/// time on a new instance from `source` (production: [`ZkRandomness::fresh`])
/// domain-separated by the 0-based attempt index ([`ZkRandomness::with_attempt`]).
///
/// `attempt` must derive *all* of its randomness from the instance it is
/// given and start from a fresh copy of the initial transcript; it returns
/// `Err` to ask for a restart (a zero challenge, a zero grand product, or a
/// failed rank test). The instance is wiped as soon as its attempt returns,
/// and discarded attempts are dropped. While the loop runs, buffers given back
/// to the scratch pool are wiped ([`ZkScratchGuard`]).
pub fn restart_with_fresh_randomness<T, E>(
    max_attempts: usize,
    mut source: impl FnMut() -> ZkRandomness,
    mut attempt: impl FnMut(&ZkRandomness) -> Result<T, E>,
) -> Result<Restarted<T>, Exhausted<E>> {
    assert!(max_attempts >= 1, "at least one attempt");
    let _wipe = ZkScratchGuard::enter();
    let mut last = None;
    for attempts in 1..=max_attempts {
        let rand = source().with_attempt((attempts - 1) as u64);
        match attempt(&rand) {
            Ok(output) => return Ok(Restarted { output, attempts }),
            Err(e) => last = Some(e),
        }
    }
    Err(Exhausted {
        attempts: max_attempts,
        last: last.expect("at least one attempt ran"),
    })
}


/// The next seed of the `FLOCK_ZK_TEST_SEED` sequence: BLAKE3 of the variable's
/// value and a process-wide call counter. `None` when the variable is unset.
#[cfg(feature = "zk-test-seed-env")]
fn test_seed_from_env() -> Option<[u8; ZK_SEED_BYTES]> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let base = std::env::var("FLOCK_ZK_TEST_SEED").ok()?;
    let n = CALLS.fetch_add(1, Ordering::Relaxed);
    let mut h = blake3::Hasher::new();
    h.update(b"flock zk test seed\0");
    h.update(base.as_bytes());
    h.update(&n.to_le_bytes());
    let mut seed = [0u8; ZK_SEED_BYTES];
    seed.copy_from_slice(&h.finalize().as_bytes()[..ZK_SEED_BYTES]);
    Some(seed)
}

#[cfg(test)]
mod tests {
    use super::{ZK_SEED_BYTES, ZkRandomness, ZkStream, restart_with_fresh_randomness};
    use crate::field::F128;

    fn seed(byte: u8) -> [u8; ZK_SEED_BYTES] {
        core::array::from_fn(|i| byte ^ (i as u8).wrapping_mul(37))
    }

    /// The stream is literally keyed BLAKE3 over `label ‖ index_le64`, and a
    /// word is the little-endian pair of 16 output bytes.
    #[test]
    fn streams_are_keyed_blake3_of_label_and_index() {
        let rand = ZkRandomness::from_seed(seed(3));
        for stream in ZkStream::ALL {
            for index in [0u64, 1, 0x0102_0304_0506_0708] {
                let mut input = stream.label().to_vec();
                input.extend_from_slice(&index.to_le_bytes());
                let mut want = [0u8; 64];
                blake3::Hasher::new_keyed(&seed(3))
                    .update(&input)
                    .finalize_xof()
                    .fill(&mut want);
                let mut got = [0u8; 64];
                rand.stream(stream, index).fill(&mut got);
                assert_eq!(got, want, "{stream:?} {index}");
                let words = rand.words(stream, index, 4);
                for (w, bytes) in words.iter().zip(want.as_chunks::<16>().0) {
                    let lo = u64::from_le_bytes(bytes[..8].try_into().unwrap());
                    let hi = u64::from_le_bytes(bytes[8..].try_into().unwrap());
                    assert_eq!(*w, F128::new(lo, hi));
                }
            }
        }
    }

    /// Labels are distinct and prefix-free; streams of different labels, of
    /// different indices and of different seeds are distinct.
    #[test]
    fn derived_streams_are_distinct() {
        for a in ZkStream::ALL {
            for b in ZkStream::ALL {
                if a != b {
                    assert!(!b.label().starts_with(a.label()), "{a:?} prefixes {b:?}");
                }
            }
        }
        let rand = ZkRandomness::from_seed(seed(1));
        let other = ZkRandomness::from_seed(seed(2));
        let mut seen = Vec::new();
        for stream in ZkStream::ALL {
            for index in 0..4u64 {
                seen.push(rand.words(stream, index, 8).to_vec());
                seen.push(other.words(stream, index, 8).to_vec());
            }
        }
        let n = seen.len();
        seen.sort_by_key(|w| w.iter().map(|x| (x.lo, x.hi)).collect::<Vec<_>>());
        seen.dedup();
        assert_eq!(seen.len(), n, "two streams coincide");
    }

    /// From a fixed seed every object is deterministic; the parallel fill
    /// equals a sequential read at any offset; the extension of lane `l` is
    /// stream index `l`.
    #[test]
    fn derivation_is_deterministic_from_a_fixed_seed() {
        let a = ZkRandomness::from_seed(seed(9));
        let b = ZkRandomness::from_seed(seed(9));
        assert_eq!(*a.free_region_words(10_000), *b.free_region_words(10_000));
        assert_eq!(*a.level_zero_extension(3, 7), *b.level_zero_extension(3, 7));
        let ext = a.level_zero_extension(3, 7);
        for l in 0..3 {
            assert_eq!(
                ext[7 * l..7 * (l + 1)],
                *a.words(ZkStream::LevelZeroExtension, l as u64, 7)
            );
        }
        let long = a.words(ZkStream::LevelZeroLeafSalt, 0, 9_000);
        let mut part = vec![F128::ZERO; 5_000];
        a.fill_words(ZkStream::LevelZeroLeafSalt, 0, 4_000, &mut part);
        assert_eq!(&long[4_000..], &part[..]);
        assert!(a.level_zero_extension(5, 0).is_empty());
    }

    /// Two fresh instances differ (with overwhelming probability), so two
    /// proofs of one statement use different randomness.
    #[test]
    fn fresh_instances_differ() {
        let a = ZkRandomness::fresh();
        let b = ZkRandomness::fresh();
        assert_ne!(*a.free_region_words(4), *b.free_region_words(4));
        assert_eq!(format!("{a:?}"), "ZkRandomness(<secret>)");
    }

    /// The loop hands every attempt a new instance and stops at the first
    /// success or after the cap.
    #[test]
    fn every_attempt_gets_a_new_instance() {
        let mut next = 0u8;
        let mut seen = Vec::new();
        let out = restart_with_fresh_randomness(
            5,
            || {
                next += 1;
                ZkRandomness::from_seed(seed(next))
            },
            |rand| {
                seen.push(rand.free_region_words(2).to_vec());
                if seen.len() < 3 {
                    Err(seen.len())
                } else {
                    Ok("done")
                }
            },
        )
        .expect("the third attempt succeeds");
        assert_eq!((out.output, out.attempts), ("done", 3));
        assert_ne!(seen[0], seen[1]);
        assert_ne!(seen[1], seen[2]);
        let err = restart_with_fresh_randomness(2, ZkRandomness::fresh, |_| Err::<(), _>(7))
            .expect_err("never succeeds");
        assert_eq!((err.attempts, err.last), (2, 7));
    }

    /// Retries derive distinct domain-separated per-attempt seeds without
    /// panicking even when `source` yields the same seed across attempts,
    /// attempt 0 preserves the raw seed, and `duplicate()` retains the derived
    /// attempt seed for regenerated streams.
    #[test]
    fn retries_derive_distinct_domain_separated_attempt_seeds() {
        let raw = ZkRandomness::from_seed(seed(5));
        let mut attempt_streams = Vec::new();
        let mut dup_streams = Vec::new();
        let out = restart_with_fresh_randomness(
            4,
            || ZkRandomness::from_seed(seed(5)),
            |r| {
                let words = r.free_region_words(4).to_vec();
                let dup_words = r.duplicate().free_region_words(4).to_vec();
                assert_eq!(words, dup_words, "duplicate() must match the attempt seed");
                attempt_streams.push(words);
                dup_streams.push(r.words(ZkStream::MaskTableRows, 0, 4).to_vec());
                if attempt_streams.len() < 4 {
                    Err(())
                } else {
                    Ok("ok")
                }
            },
        )
        .expect("retries succeed without panicking on repeated base seed");
        assert_eq!((out.output, out.attempts), ("ok", 4));
        assert_eq!(
            attempt_streams[0],
            *raw.free_region_words(4),
            "attempt 0 keeps the raw seed unchanged"
        );
        for i in 0..attempt_streams.len() {
            for j in (i + 1)..attempt_streams.len() {
                assert_ne!(attempt_streams[i], attempt_streams[j], "attempts {i} and {j}");
                assert_ne!(dup_streams[i], dup_streams[j], "mask streams {i} and {j}");
            }
        }

        let mut k = 0u64;
        let out = restart_with_fresh_randomness(
            3,
            || {
                k += 1;
                ZkRandomness::from_seed(seed(5)).with_explicit_words(
                    ZkStream::FreeRegion,
                    0,
                    vec![F128::new(k, 0)],
                )
            },
            |r| {
                if r.free_region_words(1)[0] == F128::new(3, 0) {
                    Ok(())
                } else {
                    Err(())
                }
            },
        )
        .expect("the third instance passes");
        assert_eq!(out.attempts, 3);
    }
}
