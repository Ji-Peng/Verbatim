//! The pad tape: a deterministic map from `(chain, counter)` to a word of the
//! free region of the committed vector.
//!
//! # Rules both sides follow
//!
//! 1. **Layout.** A [`PadTape`] is built from a base offset and an ordered
//!    list of `(chain, capacity)` pairs. Chain `i` occupies the contiguous
//!    span `[base + Σ_{j<i} cap_j, base + Σ_{j≤i} cap_j)` of free-region word
//!    offsets. The list, its order and every capacity must be a pure function
//!    of public data (the registry, the counts, the circuit shape and the
//!    parameters), so prover and verifier build the same tape without
//!    communicating.
//! 2. **Consumption.** Each padded `F128` message takes the next unused pad of
//!    its chain, in the order in which the message is absorbed into the
//!    transcript of that chain. A pair or a vector of field elements takes one
//!    pad per element, in element order. A chain never hands out a pad twice
//!    and never wraps around; running past the capacity is an error.
//! 3. **Separation.** Chains never share a word. A transcript that is forked
//!    and runs concurrently with its parent uses its own chain, so the counter
//!    of one never depends on the scheduling of the other.
//! 4. **Exclusivity.** A pad word is used for exactly one message and appears
//!    in no other constraint, table or claim of the proof. Pads that are
//!    reserved but not consumed simply receive weight zero.
//!
//! The tape yields [`PadIndex`] values: offsets inside the free region. The
//! translation to positions in the committed dense vector belongs to the
//! layout of that region and is applied once, to the final sparse claim
//! (see [`crate::zk::collector::SparseClaim::to_dense`]).

use core::{fmt, ops::Range};

use crate::{field::F128, zk::ZkError};

/// Offset of one word inside the free region of the committed vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PadIndex(pub usize);

impl fmt::Display for PadIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pad#{}", self.0)
    }
}

/// Identifier of one pad chain.
///
/// The named constants cover the chains the protocol uses; other values are
/// allowed so that a caller can split a chain further. Only the order of the
/// chains in the layout determines the indices, never the numeric value of
/// the identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PadChain(pub u16);

impl PadChain {
    /// The main transcript: Boolean zerocheck, union lincheck, element PIOP.
    pub const MAIN: Self = Self(0);
    /// The forked transcript of the wiring argument and the tuple bus.
    pub const WIRING: Self = Self(1);
    /// Words of the multiplication triples (five per product, see
    /// [`crate::zk::collector::TRIPLE_WORDS`]).
    pub const TRIPLES: Self = Self(2);
    /// Triple words of the products the wiring transcript's verifier forms;
    /// kept apart from [`Self::TRIPLES`] because the wiring argument runs on
    /// its own transcript.
    pub const WIRING_TRIPLES: Self = Self(3);
}

impl fmt::Display for PadChain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::MAIN => f.write_str("main"),
            Self::WIRING => f.write_str("wiring"),
            Self::TRIPLES => f.write_str("triples"),
            Self::WIRING_TRIPLES => f.write_str("wiring triples"),
            Self(id) => write!(f, "chain{id}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    chain: PadChain,
    start: usize,
    len: usize,
}

/// The deterministic map `(chain, counter) → free-region word offset`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PadTape {
    base: usize,
    spans: Vec<Span>,
}

impl PadTape {
    /// Lay out `layout` (in the given order) starting at free-region offset
    /// `base`. A chain may appear only once; a zero capacity is allowed.
    pub fn new(base: usize, layout: &[(PadChain, usize)]) -> Result<Self, ZkError> {
        let mut spans = Vec::with_capacity(layout.len());
        let mut next = base;
        for &(chain, len) in layout {
            if spans.iter().any(|s: &Span| s.chain == chain) {
                return Err(ZkError::DuplicateChain(chain));
            }
            let start = next;
            next = next.checked_add(len).ok_or(ZkError::LayoutOverflow)?;
            spans.push(Span { chain, start, len });
        }
        Ok(Self { base, spans })
    }

    /// First free-region offset covered by the tape.
    pub fn base(&self) -> usize {
        self.base
    }

    /// One past the last free-region offset covered by the tape.
    pub fn end(&self) -> usize {
        self.spans.last().map_or(self.base, |s| s.start + s.len)
    }

    /// Number of words reserved by all chains together.
    pub fn total_len(&self) -> usize {
        self.end() - self.base
    }

    /// The chains in layout order with their capacities.
    pub fn layout(&self) -> impl Iterator<Item = (PadChain, usize)> + '_ {
        self.spans.iter().map(|s| (s.chain, s.len))
    }

    fn span(&self, chain: PadChain) -> Result<Span, ZkError> {
        self.spans
            .iter()
            .copied()
            .find(|s| s.chain == chain)
            .ok_or(ZkError::UnknownChain(chain))
    }

    /// Capacity of `chain`.
    pub fn capacity(&self, chain: PadChain) -> Result<usize, ZkError> {
        Ok(self.span(chain)?.len)
    }

    /// Free-region offsets reserved for `chain`.
    pub fn chain_range(&self, chain: PadChain) -> Result<Range<usize>, ZkError> {
        let s = self.span(chain)?;
        Ok(s.start..s.start + s.len)
    }

    /// The pad of `chain` with number `counter` (0-based).
    pub fn index(&self, chain: PadChain, counter: usize) -> Result<PadIndex, ZkError> {
        let s = self.span(chain)?;
        if counter >= s.len {
            return Err(ZkError::TapeExhausted {
                chain,
                capacity: s.len,
            });
        }
        Ok(PadIndex(s.start + counter))
    }

    /// Inverse of [`Self::index`]: the chain and counter that own `index`, or
    /// `None` if the offset is outside every chain.
    pub fn owner(&self, index: PadIndex) -> Option<(PadChain, usize)> {
        self.spans
            .iter()
            .find(|s| (s.start..s.start + s.len).contains(&index.0))
            .map(|s| (s.chain, index.0 - s.start))
    }

    /// A fresh cursor at counter 0 of `chain`.
    pub fn cursor(&self, chain: PadChain) -> Result<PadCursor, ZkError> {
        let s = self.span(chain)?;
        Ok(PadCursor { span: s, next: 0 })
    }

    /// A prover-side stream over `chain` that reads pad values from `words`,
    /// the contents of the free region indexed by free-region offset.
    pub fn stream<'a>(&self, chain: PadChain, words: &'a [F128]) -> Result<PadStream<'a>, ZkError> {
        let cursor = self.cursor(chain)?;
        let end = cursor.span.start + cursor.span.len;
        if end > words.len() {
            return Err(ZkError::PadOutOfRange {
                index: PadIndex(end - 1),
                len: words.len(),
            });
        }
        Ok(PadStream { cursor, words })
    }
}

/// Sequential reader of one chain: hands out the pads of the chain in
/// counter order. Owns its position, so cursors of different chains advance
/// independently.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PadCursor {
    span: Span,
    next: usize,
}

impl PadCursor {
    /// The chain this cursor reads.
    pub fn chain(&self) -> PadChain {
        self.span.chain
    }

    /// Number of pads handed out so far (the next counter).
    pub fn consumed(&self) -> usize {
        self.next
    }

    /// Number of pads still available.
    pub fn remaining(&self) -> usize {
        self.span.len - self.next
    }

    /// The next pad of the chain.
    pub fn next_index(&mut self) -> Result<PadIndex, ZkError> {
        if self.next >= self.span.len {
            return Err(ZkError::TapeExhausted {
                chain: self.span.chain,
                capacity: self.span.len,
            });
        }
        let i = PadIndex(self.span.start + self.next);
        self.next += 1;
        Ok(i)
    }

    /// Error unless exactly `expected` pads were consumed. Lets a verifier
    /// check that it replayed the same number of padded messages as the
    /// public shape prescribes.
    pub fn expect_consumed(&self, expected: usize) -> Result<(), ZkError> {
        if self.next == expected {
            Ok(())
        } else {
            Err(ZkError::PadCountMismatch {
                chain: self.span.chain,
                expected,
                consumed: self.next,
            })
        }
    }
}

/// Prover side of one chain: pads outgoing messages with the pad values read
/// from the free-region contents.
#[derive(Clone, Debug)]
pub struct PadStream<'a> {
    cursor: PadCursor,
    words: &'a [F128],
}

impl PadStream<'_> {
    /// The underlying cursor (position and chain).
    pub fn cursor(&self) -> &PadCursor {
        &self.cursor
    }

    /// The next pad as `(index, value)`.
    pub fn next_pad(&mut self) -> Result<(PadIndex, F128), ZkError> {
        let i = self.cursor.next_index()?;
        // In range: `PadTape::stream` checked the end of the chain's span.
        Ok((i, self.words[i.0]))
    }

    /// The padded form `m + h` of message `m`, consuming one pad.
    pub fn pad(&mut self, m: F128) -> Result<F128, ZkError> {
        Ok(m + self.next_pad()?.1)
    }

    /// Pad every element of `ms` in place, in slice order.
    pub fn pad_slice(&mut self, ms: &mut [F128]) -> Result<(), ZkError> {
        for m in ms {
            *m = self.pad(*m)?;
        }
        Ok(())
    }
}
