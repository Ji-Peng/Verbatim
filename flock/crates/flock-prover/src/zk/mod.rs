//! Prover-side pieces of the zero-knowledge layer.
//!
//! The shared protocol types (pad tape, affine verifier values, constraint
//! collector) live in [`flock_core::zk`]. This module holds what needs the
//! circuit builder and the witness drivers of this crate: the mask table
//! ([`mask_gate`]), whose random rows blind the grand-product roots and mask
//! the ring-switching bits, and the rank test with the restart loop that
//! makes those bits sufficient ([`restart`]).

pub mod entry;
pub mod mask_gate;
pub mod restart;
/// Test aids (coupling of two witnesses' proofs, audit of the proof
/// bundle): compiled only into tests and with the `zk-test-aids` feature.
#[cfg(any(test, feature = "zk-test-aids"))]
pub mod testing;

pub use entry::{
    ZkCircuitError, ZkProveError, ZkProveOptions, ZkProved, ZkVerifyError, check_zk_circuit,
    claim_points, prove_zk, verify_zk, zk_free_region, zk_pcs_params,
};
#[cfg(any(test, feature = "zk-test-aids"))]
pub use entry::forget_accepted_zk_circuits;
pub use mask_gate::{MaskGate, MaskRow, MaskTable};
pub use restart::{
    DEFAULT_MAX_ATTEMPTS, RestartCause, Restarted, RestartsExhausted, bit_mask_words,
    check_boolean_claims, prove_with_mask_restart,
};
