//! Proof bytes must not depend on which SIMD kernels were compiled in.
//!
//! Kernel selection is a compile-time decision (`target_feature` gates), so a
//! single test binary contains exactly one code path and cannot compare two
//! of them. Instead this test proves fixed SHA-256 batches with a fixed
//! Fiat-Shamir seed, prints a SHA-256 digest of the serialized proofs, and,
//! when the environment variable `FLOCK_PROOF_BYTES_DIGEST` is set, requires
//! the digest to equal it. `scripts/check_proof_bytes.sh` runs the test once
//! in a build without AVX2 (portable kernels) to obtain the reference digest
//! and then again under every SIMD flag set with the reference exported, so
//! any kernel that changes a single proof byte fails the run.
//!
//! The batches cover a full power-of-two count and a partial count (dummy
//! rows, partially filled kernel windows).

use std::{array::from_fn, env::var};

use flock_core::test_rng::Rng;
use flock_prover::{
    challenger::FsChallenger, proof_io::R1csProofBundleLigerito,
    r1cs_hashes::sha2::Sha256HybridSetup,
};
use sha2::{Digest, Sha256};

fn prove_bytes(n_compressions: usize, seed: u64) -> Vec<u8> {
    let setup = Sha256HybridSetup::new(n_compressions);
    let mut rng = Rng::new(seed);
    let inputs: Vec<([u32; 8], [u32; 16])> = (0..n_compressions)
        .map(|_| (from_fn(|_| rng.next_u32()), from_fn(|_| rng.next_u32())))
        .collect();
    let mut ch = FsChallenger::new(b"flock-proof-bytes-v0");
    let (proof, commitment, _claim) = setup.prove_fast(&inputs, &mut ch);
    let mut ch_v = FsChallenger::new(b"flock-proof-bytes-v0");
    setup
        .verify(&commitment, &proof, &mut ch_v)
        .expect("proof must verify");
    R1csProofBundleLigerito { commitment, proof }.to_bytes()
}

#[test]
fn proof_bytes_match_reference_digest() {
    let mut hasher = Sha256::new();
    for (n, seed) in [(256usize, 0x5EED_0001u64), (300, 0x5EED_0002)] {
        let bytes = prove_bytes(n, seed);
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    let digest: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!("FLOCK_PROOF_BYTES_DIGEST={digest}");
    if let Ok(want) = var("FLOCK_PROOF_BYTES_DIGEST") {
        assert_eq!(
            digest,
            want.trim(),
            "proof bytes differ from the reference build"
        );
    }
}
