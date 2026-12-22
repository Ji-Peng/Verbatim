//! The integration tests of `flock-prover`, linked into one binary: one module
//! per test file. Run one module with `cargo test --release -p flock-prover
//! --test it <module>::`.
//!
//! All modules share one process, so a test that stores one of the
//! process-global A/B switches (`FOLD_LOOKAHEAD_OVERRIDE`,
//! `STATS_LADDER_OVERRIDE`, `VIRTUAL_B_OVERRIDE`) holds [`override_lock`] for
//! the whole comparison; otherwise a concurrent store could make both arms take
//! the same path and the byte-equality check would pass vacuously. The
//! `flock_core::with_*` overrides serialize themselves on a process-wide lock.
//! A test that needs the process-wide scratch pool to itself re-runs in a
//! child process of its own through [`in_own_process`].

use std::{
    env,
    process::Command,
    sync::{Mutex, MutexGuard},
};

/// Serializes the tests that store a process-global A/B switch.
fn override_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Set in the child process that runs one test alone.
const ISOLATED_TEST: &str = "FLOCK_PROVER_IT_ISOLATED_TEST";

/// Whether the calling test `name` (its full path, e.g. `module::test`) should
/// run its body here. In the harness process this runs the test alone in a
/// child process, asserts that it ran and passed, and returns `false`; in that
/// child it returns `true`.
fn in_own_process(name: &str) -> bool {
    if env::var(ISOLATED_TEST).as_deref() == Ok(name) {
        return true;
    }
    let out = Command::new(env::current_exe().expect("current_exe"))
        .args([name, "--exact", "--test-threads=1", "--nocapture"])
        .env(ISOLATED_TEST, name)
        .output()
        .expect("spawn the test binary");
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert!(
        out.status.success() && stdout.contains("test result: ok. 1 passed"),
        "{name} failed in its own process:\n{stdout}\n{stderr}"
    );
    false
}

mod bit_bus;
mod circuit_assist;
mod circuit_builder;
mod circuit_wiring;
mod factored_basis;
mod fold_lookahead;
mod kappa7_probe;
mod merkle_glue;
mod proof_bytes_arch_independent;
mod stats_ladder;
mod transcript_shape;
mod union_element;
mod union_m6_fixtures;
mod union_mixed;
mod verifier_roundtrip;
mod virtual_b;
mod zk_e2e;
mod zk_free_region;
mod zk_m1;
mod zk_mask_gate;
mod zk_pad_claim;
mod zk_s2_1;
