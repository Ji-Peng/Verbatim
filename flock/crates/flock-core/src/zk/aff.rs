//! Affine forms in the pads and the message-value abstraction the verifier
//! is written against.
//!
//! A padded message arrives as `m' = m + h`, with `h` a pad word the verifier
//! does not know. The verifier therefore computes with [`Aff`] values
//! `c + Σ_j a_j·h_j` (public `c`, `a_j`) instead of field elements. Every step
//! of the existing verifiers that is affine in the messages with public
//! coefficients carries over unchanged; an equality test becomes a linear
//! constraint on the pads ([`crate::zk::collector`]), and a product of two
//! messages goes through a [`crate::zk::collector::ProductSink`].
//!
//! The field has characteristic two, so subtraction is addition and
//! `m = m' − h = m' + h`.

use core::ops::{Add, AddAssign, Mul, MulAssign, Sub, SubAssign};
use std::fmt::Debug;

use crate::{
    field::F128,
    zk::{
        ZkError,
        tape::{PadCursor, PadIndex},
    },
};

/// An affine form `constant + Σ coeff·h[index]` over the pads.
///
/// Invariant: `terms` is sorted by strictly increasing index and holds no
/// zero coefficient, so two equal forms have equal representations and the
/// derived `PartialEq` is equality of forms.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Aff {
    constant: F128,
    terms: Vec<(PadIndex, F128)>,
}

impl Aff {
    /// The constant form `c`.
    pub fn constant(c: F128) -> Self {
        Self {
            constant: c,
            terms: Vec::new(),
        }
    }

    /// The zero form.
    pub fn zero() -> Self {
        Self::default()
    }

    /// The form `h[index]`.
    pub fn pad(index: PadIndex) -> Self {
        Self::term(index, F128::ONE)
    }

    /// The form `coeff·h[index]`.
    pub fn term(index: PadIndex, coeff: F128) -> Self {
        let terms = if coeff.is_zero() {
            Vec::new()
        } else {
            vec![(index, coeff)]
        };
        Self {
            constant: F128::ZERO,
            terms,
        }
    }

    /// The hidden message `m = m' + h` behind the received value `m'`
    /// padded with `h[pad]`.
    pub fn received(sent: F128, pad: PadIndex) -> Self {
        Self {
            constant: sent,
            terms: vec![(pad, F128::ONE)],
        }
    }

    /// Build from a constant and arbitrary terms (unsorted, repeated indices
    /// and zero coefficients allowed; they are normalized).
    pub fn from_terms(constant: F128, terms: impl IntoIterator<Item = (PadIndex, F128)>) -> Self {
        let mut t: Vec<(PadIndex, F128)> = terms.into_iter().collect();
        t.sort_by_key(|&(i, _)| i);
        let mut out: Vec<(PadIndex, F128)> = Vec::with_capacity(t.len());
        for (i, a) in t {
            match out.last_mut() {
                Some((j, b)) if *j == i => *b += a,
                _ => out.push((i, a)),
            }
        }
        out.retain(|&(_, a)| !a.is_zero());
        Self {
            constant,
            terms: out,
        }
    }

    /// The constant part `c`.
    pub fn constant_part(&self) -> F128 {
        self.constant
    }

    /// The non-zero terms, sorted by index.
    pub fn terms(&self) -> &[(PadIndex, F128)] {
        &self.terms
    }

    /// `Some(c)` if the form has no pad term.
    pub fn as_constant(&self) -> Option<F128> {
        self.terms.is_empty().then_some(self.constant)
    }

    /// Whether the form has no pad term.
    pub fn is_constant(&self) -> bool {
        self.terms.is_empty()
    }

    /// `Some((c, index, a))` if the form is `c + a·h[index]` with `a ≠ 0`.
    pub fn as_single_pad(&self) -> Option<(F128, PadIndex, F128)> {
        match self.terms.as_slice() {
            [(i, a)] => Some((self.constant, *i, *a)),
            _ => None,
        }
    }

    /// The coefficient of `h[index]` (zero if absent).
    pub fn coeff(&self, index: PadIndex) -> F128 {
        self.terms
            .binary_search_by_key(&index, |&(i, _)| i)
            .map_or(F128::ZERO, |k| self.terms[k].1)
    }

    /// Value of the form for the pad assignment `pad`.
    pub fn eval(&self, pad: impl Fn(PadIndex) -> F128) -> F128 {
        self.terms
            .iter()
            .fold(self.constant, |acc, &(i, a)| acc + a * pad(i))
    }

    /// Value of the form when `words[i]` is the pad at free-region offset `i`.
    /// Panics if a term's index is outside `words`.
    pub fn eval_words(&self, words: &[F128]) -> F128 {
        self.eval(|i| words[i.0])
    }

    /// `s·self`.
    pub fn scale(&self, s: F128) -> Self {
        if s.is_zero() {
            return Self::zero();
        }
        Self {
            constant: self.constant * s,
            // Non-zero times non-zero is non-zero in a field: the invariant holds.
            terms: self.terms.iter().map(|&(i, a)| (i, a * s)).collect(),
        }
    }

    fn add_terms(&mut self, rhs: &[(PadIndex, F128)]) {
        if rhs.is_empty() {
            return;
        }
        if self.terms.is_empty() {
            self.terms = rhs.to_vec();
            return;
        }
        let lhs = std::mem::take(&mut self.terms);
        let mut out = Vec::with_capacity(lhs.len() + rhs.len());
        let (mut x, mut y) = (0, 0);
        while x < lhs.len() && y < rhs.len() {
            let (i, a) = lhs[x];
            let (j, b) = rhs[y];
            if i < j {
                out.push((i, a));
                x += 1;
            } else if j < i {
                out.push((j, b));
                y += 1;
            } else {
                let s = a + b;
                if !s.is_zero() {
                    out.push((i, s));
                }
                x += 1;
                y += 1;
            }
        }
        out.extend_from_slice(&lhs[x..]);
        out.extend_from_slice(&rhs[y..]);
        self.terms = out;
    }
}

impl From<F128> for Aff {
    fn from(c: F128) -> Self {
        Self::constant(c)
    }
}

impl AddAssign<&Aff> for Aff {
    fn add_assign(&mut self, rhs: &Aff) {
        self.constant += rhs.constant;
        self.add_terms(&rhs.terms);
    }
}

impl AddAssign for Aff {
    fn add_assign(&mut self, rhs: Aff) {
        *self += &rhs;
    }
}

impl AddAssign<F128> for Aff {
    fn add_assign(&mut self, rhs: F128) {
        self.constant += rhs;
    }
}

impl Add for Aff {
    type Output = Aff;
    fn add(mut self, rhs: Aff) -> Aff {
        self += &rhs;
        self
    }
}

impl Add<&Aff> for Aff {
    type Output = Aff;
    fn add(mut self, rhs: &Aff) -> Aff {
        self += rhs;
        self
    }
}

impl Add for &Aff {
    type Output = Aff;
    fn add(self, rhs: &Aff) -> Aff {
        let mut out = self.clone();
        out += rhs;
        out
    }
}

impl Add<F128> for Aff {
    type Output = Aff;
    fn add(mut self, rhs: F128) -> Aff {
        self += rhs;
        self
    }
}

// Characteristic two: subtraction is addition, so `-` is implemented with `+`.
#[allow(clippy::suspicious_op_assign_impl)]
impl SubAssign<&Aff> for Aff {
    fn sub_assign(&mut self, rhs: &Aff) {
        *self += rhs;
    }
}

#[allow(clippy::suspicious_op_assign_impl)]
impl SubAssign for Aff {
    fn sub_assign(&mut self, rhs: Aff) {
        *self += &rhs;
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl Sub for Aff {
    type Output = Aff;
    fn sub(self, rhs: Aff) -> Aff {
        self + rhs
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl Sub for &Aff {
    type Output = Aff;
    fn sub(self, rhs: &Aff) -> Aff {
        self + rhs
    }
}

impl Mul<F128> for Aff {
    type Output = Aff;
    fn mul(self, s: F128) -> Aff {
        self.scale(s)
    }
}

impl Mul<F128> for &Aff {
    type Output = Aff;
    fn mul(self, s: F128) -> Aff {
        self.scale(s)
    }
}

impl MulAssign<F128> for Aff {
    fn mul_assign(&mut self, s: F128) {
        *self = self.scale(s);
    }
}

/// A value a verifier computes with: a field element when the messages are
/// in the clear, an [`Aff`] when they are padded.
///
/// The operations are exactly those that keep a value affine in the pads:
/// addition, addition of a public constant and multiplication by a public
/// scalar. There is deliberately no product of two values; a verifier
/// written against this trait has to route such a product through a
/// [`crate::zk::collector::ProductSink`].
pub trait MsgValue:
    Clone
    + Debug
    + PartialEq
    + Add<Output = Self>
    + AddAssign
    + Add<F128, Output = Self>
    + AddAssign<F128>
    + Mul<F128, Output = Self>
{
    /// The public value `c`.
    fn from_public(c: F128) -> Self;

    /// The value zero.
    fn zero() -> Self {
        Self::from_public(F128::ZERO)
    }

    /// `Some(c)` if the value is a known public constant.
    fn public_value(&self) -> Option<F128>;
}

impl MsgValue for F128 {
    fn from_public(c: F128) -> Self {
        c
    }

    fn public_value(&self) -> Option<F128> {
        Some(*self)
    }
}

impl MsgValue for Aff {
    fn from_public(c: F128) -> Self {
        Aff::constant(c)
    }

    fn public_value(&self) -> Option<F128> {
        self.as_constant()
    }
}

/// Turns a value received from the prover into the verifier's view of the
/// hidden message. The transcript must still absorb the received value
/// itself; this only decides what the verifier computes with.
pub trait MsgInbox {
    /// The verifier's value type.
    type Value: MsgValue;

    /// Whether messages arrive padded (zero-knowledge mode). A verifier may
    /// apply stricter format checks in that mode, where every field of the
    /// proof must be bound.
    const PADDED: bool = false;

    /// The message behind one received field element.
    fn receive(&mut self, sent: F128) -> Result<Self::Value, ZkError>;

    /// The messages behind a slice of received elements, in slice order.
    fn receive_slice(&mut self, sent: &[F128]) -> Result<Vec<Self::Value>, ZkError> {
        sent.iter().map(|&m| self.receive(m)).collect()
    }
}

/// Messages in the clear: the received value is the message.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClearInbox;

impl MsgInbox for ClearInbox {
    type Value = F128;

    fn receive(&mut self, sent: F128) -> Result<F128, ZkError> {
        Ok(sent)
    }
}

/// Padded messages: each received value consumes the next pad of the
/// cursor's chain and becomes `sent + h`.
#[derive(Clone, Debug)]
pub struct PaddedInbox {
    cursor: PadCursor,
}

impl PaddedInbox {
    /// Read pads from `cursor`.
    pub fn new(cursor: PadCursor) -> Self {
        Self { cursor }
    }

    /// The cursor (for its position, or for [`PadCursor::expect_consumed`]).
    pub fn cursor(&self) -> &PadCursor {
        &self.cursor
    }

    /// Give back the cursor.
    pub fn into_cursor(self) -> PadCursor {
        self.cursor
    }
}

impl MsgInbox for PaddedInbox {
    const PADDED: bool = true;

    type Value = Aff;

    fn receive(&mut self, sent: F128) -> Result<Aff, ZkError> {
        Ok(Aff::received(sent, self.cursor.next_index()?))
    }
}
