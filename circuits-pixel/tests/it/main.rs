//! The integration tests of `circuits-pixel`, linked into one binary: one module
//! per test file. Run one module with `cargo test --profile ci --test it <module>::`.
//!
//! All modules share one process; `resize` installs a panic hook that silences
//! the expected "constraints reject" panics of the gates it walks.

mod arith_dequant_colour;
mod encode_colour_downsample;
mod fdct_quant;
mod halfscale;
mod idct;
mod mcu;
mod mcu_encode;
mod resize;
mod scaled;
mod tone;
mod upsample;
