//! OpenVM guest: reads the public statement and the private original file, checks the crop
//! statement with SHA-256 on OpenVM's SHA-2 extension, and reveals
//! SHA-256(statement || SHA-256(cropped file)).

#![no_std]
#![no_main]

extern crate alloc;

use crop_core::{Hasher, Statement};

openvm::entry!(main);

struct Sha(openvm_sha2::Sha256);

impl Hasher for Sha {
    fn new() -> Self {
        Sha(openvm_sha2::Sha256::new())
    }
    fn update(&mut self, d: &[u8]) {
        self.0.update(d)
    }
    fn finalize(self) -> [u8; 32] {
        self.0.finalize()
    }
}

pub fn main() {
    let stmt = openvm::io::read_vec();
    let file = openvm::io::read_vec();
    let st = Statement::from_bytes(&stmt).expect("statement");
    let edited = crop_core::crop::<Sha>(&file, &st).expect("the crop statement does not hold");
    let mut h = Sha::new();
    h.update(&edited);
    let ed = h.finalize();
    let mut c = Sha::new();
    c.update(&stmt);
    c.update(&ed);
    openvm::io::reveal_bytes32(c.finalize());
}
