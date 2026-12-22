//! The bit-mask rank test on a proof's Boolean claims, and the restart loop
//! around a zero-knowledge proof.
//!
//! The ring-switching vectors `s_hat_v` of the AB and C claims are sent in
//! the clear. They are uniform when the bit-mask words of the mask table
//! give a matrix of rank 256 at the two claim points
//! ([`flock_core::zk::rank`]). The points are verifier challenges, so the
//! test can only run once they are drawn; if it fails, the prover discards
//! the attempt and proves again from fresh randomness: new mask rows, hence
//! a new commitment and new challenges under Fiat–Shamir. The level-0
//! opening restarts the same way when one of its challenges `ζ'`, `ζ` is
//! zero ([`LevelZeroZkRestart`]).
//!
//! **Randomness of an attempt.** Every attempt gets a new
//! [`ZkRandomness`] and must derive *all* of its randomness from it: mask
//! rows, pads and triple words, extensions, mask lanes and leaf salts.
//! Nothing of a discarded attempt is published or reused. Reusing the mask
//! rows across attempts would give the same commitment and, under
//! Fiat–Shamir, the same failing points again.
//!
//! **Why a restart reveals nothing.** The event depends only on the
//! challenges. In zero-knowledge mode every transcript input before them
//! (the salted commitment, padded messages) is distributed independently of
//! the witness, so the challenges, the event and the number of attempts are
//! too. The output is the honest transcript conditioned on a public event of
//! the challenges, which the simulator reproduces by sampling its
//! challenges under the same condition.

use core::fmt;

use flock_core::{
    circuit::builder::CircuitShape,
    lincheck::QuirkyPoint,
    pcs::ligerito::LevelZeroZkRestart,
    proof::R1csClaim,
    union::UnionInstance,
    zk::{
        Exhausted, ZkRandomness,
        rank::{RankDeficient, check_bit_mask_rank},
        restart_with_fresh_randomness,
    },
};

use crate::zk::MaskTable;

/// Attempts after which [`prove_with_mask_restart`] gives up. For the
/// placement of the mask table one attempt fails with probability at most
/// about `2^-61` (see [`flock_core::zk::rank`]), so reaching this cap means
/// the placement is broken (for example the bit-mask words do not span
/// enough classes), not bad luck.
pub const DEFAULT_MAX_ATTEMPTS: usize = 8;

/// The padded word addresses of the mask table's bit-mask words, the rows of
/// the rank test (every class of [`MaskTable::bit_mask_classes`]).
pub fn bit_mask_words(
    table: &MaskTable,
    shape: &CircuitShape,
    union: &UnionInstance<'_>,
) -> Vec<usize> {
    table.bit_mask_classes(shape, union).concat()
}

/// The rank test on the Boolean claims of a union proof. Prover and
/// verifier run the same function on the same public data.
pub fn check_boolean_claims(words: &[usize], claim: &R1csClaim) -> Result<(), RankDeficient> {
    check_bit_mask_rank(&claim.ab.point, &claim.c.point, words)
}

pub use flock_core::zk::Restarted;

/// Why an attempt was discarded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestartCause {
    /// The bit-mask rank test failed at the attempt's claim points.
    RankDeficient(RankDeficient),
    /// A level-0 challenge (`ζ'` or `ζ`) was zero.
    ZeroChallenge(LevelZeroZkRestart),
    /// A grand product (the wiring's or the bus's) was zero: some leaf,
    /// possibly a blinding leaf, vanished at the fingerprint challenges. The
    /// verifier would reject the proof, and its root would not be blinded.
    ZeroProduct,
}

impl fmt::Display for RestartCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RankDeficient(e) => write!(f, "bit-mask rank test: {e}"),
            Self::ZeroChallenge(c) => write!(f, "zero level-0 challenge ({c:?})"),
            Self::ZeroProduct => write!(f, "zero grand product"),
        }
    }
}

/// Every attempt was discarded; `last` says why the last one was.
pub type RestartsExhausted = Exhausted<RestartCause>;

/// Run `attempt` on a new [`ZkRandomness`] from `source` until it returns a
/// proof whose Boolean claim points pass the rank test on `words`, at most
/// `max_attempts` times.
///
/// - `source` returns a new instance on every call:
///   [`ZkRandomness::fresh`] in production, a seeded instance in tests.
/// - `attempt` proves the whole statement from that instance: it derives the
///   mask rows from it ([`MaskTable::rows_from`]) and every other piece of
///   prover randomness from it, starts from a fresh copy of the initial
///   transcript, and returns `Err` on a zero level-0 challenge.
/// - `points` returns the AB and C claim points of an attempt's output.
///
/// Only the accepted attempt's output is returned; failed ones are dropped,
/// and each instance is wiped as soon as its attempt ends. Scratch buffers
/// given back during the loop are wiped
/// ([`flock_core::scratch::ZkScratchGuard`]).
pub fn prove_with_mask_restart<T>(
    words: &[usize],
    max_attempts: usize,
    source: impl FnMut() -> ZkRandomness,
    mut attempt: impl FnMut(&ZkRandomness) -> Result<T, LevelZeroZkRestart>,
    points: impl Fn(&T) -> (&QuirkyPoint, &QuirkyPoint),
) -> Result<Restarted<T>, RestartsExhausted> {
    restart_with_fresh_randomness(max_attempts, source, |rand| {
        let output = attempt(rand).map_err(RestartCause::ZeroChallenge)?;
        let (ab, c) = points(&output);
        check_bit_mask_rank(ab, c, words).map_err(RestartCause::RankDeficient)?;
        Ok(output)
    })
}
