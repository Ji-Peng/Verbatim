//! The integration tests of `flock-core`, linked into one binary: one module per
//! test file. Run one module with `cargo test --release -p flock-core --test it
//! <module>::`.

mod assist_blocked;
mod jagged_fold;
mod sigma_route_b;
mod union_lincheck;
