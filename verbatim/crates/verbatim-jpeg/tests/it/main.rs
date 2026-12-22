//! The integration tests of `verbatim-jpeg`, linked into one binary: one module
//! per test file, with the shared helpers in `common`. Run one module with
//! `cargo test --profile ci -p verbatim-jpeg --test it <module>::`.
//!
//! All modules share one process. Every test first takes a slot from
//! `common::test_slot`, which bounds how many tests prove at once (4 by default,
//! `VERBATIM_TEST_SLOTS` overrides). The lazy gate caches build outside their
//! cells, so concurrent tests do not deadlock in them. Temporary files come from `common::fresh_tmp`
//! (process id plus one process-wide counter) or carry a name prefix that no
//! other module uses. `resize` installs a panic hook that records the expected
//! prover panics.

mod common;

mod box444;
mod compose;
mod crop;
mod dht;
mod dri;
mod edits;
mod halfscale;
mod layout_security;
mod nu_and_cli;
mod resize;
mod rotate;
mod scaled;
mod tone;
mod zk;
