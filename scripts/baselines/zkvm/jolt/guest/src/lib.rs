//! Jolt guest: the crop statement with SHA-256 on Jolt's SHA-2 inlines. The statement is a
//! public input, the original file untrusted advice (a private input in the `zk` build); the
//! output is SHA-256(statement || SHA-256(cropped file)).

#![cfg_attr(feature = "guest", no_std)]

extern crate alloc;

use alloc::vec::Vec;
use core::ops::Deref;
use crop_core::{Hasher, Statement};

struct Sha(jolt_inlines_sha2::Sha256);

impl Hasher for Sha {
    fn new() -> Self {
        Sha(jolt_inlines_sha2::Sha256::new())
    }
    fn update(&mut self, d: &[u8]) {
        self.0.update(d)
    }
    fn finalize(self) -> [u8; 32] {
        self.0.finalize()
    }
}

#[jolt::provable(
    max_input_size = 4096,
    max_output_size = 64,
    max_untrusted_advice_size = 4194304,
    heap_size = 67108864,
    stack_size = 1048576,
    max_trace_length = 536870912
)]
fn crop(stmt: Vec<u8>, file: jolt::UntrustedAdvice<Vec<u8>>) -> [u8; 32] {
    let st = Statement::from_bytes(&stmt).expect("statement");
    let edited = crop_core::crop::<Sha>(file.deref(), &st).expect("the crop statement does not hold");
    let mut h = Sha::new();
    h.update(&edited);
    let ed = h.finalize();
    let mut c = Sha::new();
    c.update(&stmt);
    c.update(&ed);
    c.finalize()
}
