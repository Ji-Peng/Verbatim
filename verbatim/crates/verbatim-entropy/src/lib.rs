//! End-to-end proof, on Flock's union prover, that private quantized coefficients encode
//! (baseline JPEG, Annex K tables) to a public destuffed bit stream.
//!
//! The Boolean circuits come from `circuits_entropy`; this crate wires them into one circuit
//! ([`circuit`]), turns their token tuples into selector-gated bit-bus ports ([`gates`]),
//! assembles the witness from a JPEG file ([`assemble`]) and proves and verifies with the
//! default 128-bit profile. See `NOTES-entropy-proof.md` in the workspace root.

pub mod assemble;
pub mod circuit;
pub mod gates;
pub mod native;

pub use assemble::{assignment, statement};
pub use circuit::{Assignment, EntropyCircuit, EntropyProof, Kind, Statement};

/// Peak resident set size of this process in KiB (`VmHWM` on Linux, `getrusage` on macOS),
/// if available.
pub fn peak_rss_kib() -> Option<u64> {
    flock_core::memstat::peak_rss_kib()
}
