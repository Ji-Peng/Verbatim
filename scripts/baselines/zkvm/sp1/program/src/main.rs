//! SP1 guest: reads the private original file and the public statement, checks the crop
//! statement with SHA-256 on SP1's extend/compress precompiles, and commits the statement and
//! the SHA-256 digest of the cropped file.

#![no_main]
sp1_zkvm::entrypoint!(main);

use crop_core::{Hasher, Statement};
use sp1_zkvm::syscalls::{syscall_sha256_compress, syscall_sha256_extend};

struct Sha {
    state: [u64; 8],
    buf: [u8; 64],
    fill: usize,
    len: u64,
}

impl Sha {
    #[inline(always)]
    fn block(&mut self, b: &[u8]) {
        let mut w = [0u64; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]) as u64;
        }
        syscall_sha256_extend(&mut w);
        syscall_sha256_compress(&mut w, &mut self.state);
    }
}

impl Hasher for Sha {
    fn new() -> Self {
        Sha {
            state: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
            buf: [0; 64],
            fill: 0,
            len: 0,
        }
    }

    fn update(&mut self, mut d: &[u8]) {
        self.len += d.len() as u64;
        if self.fill > 0 {
            let take = (64 - self.fill).min(d.len());
            self.buf[self.fill..self.fill + take].copy_from_slice(&d[..take]);
            self.fill += take;
            d = &d[take..];
            if self.fill < 64 {
                return;
            }
            let b = self.buf;
            self.block(&b);
            self.fill = 0;
        }
        let mut chunks = d.chunks_exact(64);
        for c in &mut chunks {
            self.block(c);
        }
        let r = chunks.remainder();
        self.buf[..r.len()].copy_from_slice(r);
        self.fill = r.len();
    }

    fn finalize(mut self) -> [u8; 32] {
        let bits = self.len * 8;
        let mut pad = [0u8; 72];
        pad[0] = 0x80;
        let n = if self.fill < 56 { 56 - self.fill } else { 120 - self.fill };
        pad[n..n + 8].copy_from_slice(&bits.to_be_bytes());
        let len = self.len;
        self.update(&pad[..n + 8]);
        self.len = len;
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[4 * i..4 * i + 4].copy_from_slice(&(self.state[i] as u32).to_be_bytes());
        }
        out
    }
}

pub fn main() {
    let stmt_bytes = sp1_zkvm::io::read_vec();
    let file = sp1_zkvm::io::read_vec();
    let st = Statement::from_bytes(&stmt_bytes).expect("statement");
    let edited = crop_core::crop::<Sha>(&file, &st).expect("the crop statement does not hold");
    let mut h = Sha::new();
    h.update(&edited);
    sp1_zkvm::io::commit_slice(&stmt_bytes);
    sp1_zkvm::io::commit_slice(&h.finalize());
}
