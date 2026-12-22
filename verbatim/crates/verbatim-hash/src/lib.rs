//! Wired SHA-256 hash-chain circuit built on the Flock union prover.
//!
//! This crate wraps Flock's existing SHA-256 compression R1CS encoder as a
//! wireable [`GateType`](flock_core::circuit::builder::GateType), enforces
//! FIPS 180-4 SHA-256 padding (including byte-level boundaries that fall
//! inside a 128-bit committed word via a pure-linear [`BooleanGate`]), and
//! proves/verifies full SHA-256 chains over private message bytes with a
//! public digest and public message length.

pub mod chain;
pub mod encoding;
pub mod exclude;
pub mod gate;

pub use chain::{Sha256ChainCircuit, Sha256ChainProof};
pub use exclude::{ByteRange, ExclusionError, apply_exclusions, parse_exclusions};
pub use gate::{Sha256Gate, pad_word_gate, sha256_io_schema};
