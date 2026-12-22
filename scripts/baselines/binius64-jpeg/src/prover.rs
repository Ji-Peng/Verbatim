//! Binius64 setup, proving, and verification harness.

use std::time::Instant;

use anyhow::Result;
use binius_core::constraint_system::{ConstraintSystem, ValueVec};
use binius_hash::{Blake3HashSuite, StdHashSuite};
use binius_hash_prover::ParallelHashSuite;
use binius_prover::{OptimalPackedB128, Prover, zk_config::ZKProver};
use binius_utils::{DeserializeBytes, SerializeBytes};
use binius_verifier::{
    Verifier,
    config::StdChallenger,
    transcript::{ProverTranscript, VerifierTranscript},
    zk_config::ZKVerifier,
};
use clap::ValueEnum;
use digest::Output;

/// Merkle hash suite used by the Binius64 IOP prover and verifier.
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum HashSuiteArg {
    Sha256,
    Blake3,
}

/// Measured timing and proof size from a single prove + verify run.
#[derive(Debug, Clone, Copy)]
pub struct ProveResult {
    pub setup_s: f64,
    pub prove_s: f64,
    pub verify_s: f64,
    pub proof_bytes: usize,
}

/// Run setup, prove, and verify on a populated Binius64 constraint system and witness.
pub fn prove_and_verify(
    cs: ConstraintSystem,
    witness: &ValueVec,
    hash_suite: HashSuiteArg,
    log_inv_rate: usize,
    zk: bool,
) -> Result<ProveResult> {
    match hash_suite {
        HashSuiteArg::Sha256 => {
            prove_and_verify_with::<StdHashSuite>(cs, witness, log_inv_rate, zk)
        }
        HashSuiteArg::Blake3 => {
            prove_and_verify_with::<Blake3HashSuite>(cs, witness, log_inv_rate, zk)
        }
    }
}

fn prove_and_verify_with<H>(
    cs: ConstraintSystem,
    witness: &ValueVec,
    log_inv_rate: usize,
    zk: bool,
) -> Result<ProveResult>
where
    H: ParallelHashSuite + Clone,
    Output<H::LeafHash>: SerializeBytes + DeserializeBytes,
{
    if zk {
        let t_setup = Instant::now();
        let verifier = ZKVerifier::<H>::setup(cs, log_inv_rate)?;
        let prover = ZKProver::<OptimalPackedB128, H>::setup(&verifier)?;
        let setup_s = t_setup.elapsed().as_secs_f64();

        let t_prove = Instant::now();
        let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
        let mut rng = rand::rng();
        prover.prove(witness, &mut rng, &mut prover_transcript)?;
        let proof_bytes_vec = prover_transcript.finalize();
        let prove_s = t_prove.elapsed().as_secs_f64();
        let proof_bytes = proof_bytes_vec.len();

        let t_verify = Instant::now();
        let mut verifier_transcript =
            VerifierTranscript::new(StdChallenger::default(), proof_bytes_vec);
        verifier.verify(witness.inout(), &mut verifier_transcript)?;
        verifier_transcript.finalize()?;
        let verify_s = t_verify.elapsed().as_secs_f64();

        Ok(ProveResult {
            setup_s,
            prove_s,
            verify_s,
            proof_bytes,
        })
    } else {
        let t_setup = Instant::now();
        let verifier = Verifier::<H>::setup(cs, log_inv_rate)?;
        let prover = Prover::<OptimalPackedB128, H>::setup(verifier.clone())?;
        let setup_s = t_setup.elapsed().as_secs_f64();

        let t_prove = Instant::now();
        let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
        prover.prove(witness, &mut prover_transcript)?;
        let proof_bytes_vec = prover_transcript.finalize();
        let prove_s = t_prove.elapsed().as_secs_f64();
        let proof_bytes = proof_bytes_vec.len();

        let t_verify = Instant::now();
        let mut verifier_transcript =
            VerifierTranscript::new(StdChallenger::default(), proof_bytes_vec);
        verifier.verify(witness.inout(), &mut verifier_transcript)?;
        verifier_transcript.finalize()?;
        let verify_s = t_verify.elapsed().as_secs_f64();

        Ok(ProveResult {
            setup_s,
            prove_s,
            verify_s,
            proof_bytes,
        })
    }
}
