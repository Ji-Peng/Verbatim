//! CLI example: hash a file with optional byte-range exclusions, prove the
//! SHA-256 chain with Flock's default 128-bit profile, verify the proof, and
//! report compression count, timings, proof size, peak RSS, and hex digest.
//!
//! `--zk` proves in zero-knowledge mode (the circuit gains the mask table and
//! the `SecureZk` profile; the proof reveals nothing about the message beyond
//! its length and digest). `--profile secure_zk` proves the clear circuit
//! under the `SecureZk` profile (the profile's cost without zero knowledge).
//!
//! Usage:
//!   cargo run --release --example hash-file -- [--zk] [--profile fast|secure_zk]
//!       [--exclude start:len[,start:len...]] <file>

use std::{env, fs, path::PathBuf, process, time::Instant};

use flock_core::pcs::ligerito::LigeritoProfile;
use verbatim_hash::{
    ByteRange, Sha256ChainCircuit, apply_exclusions, encoding::digest_to_hex, parse_exclusions,
};

fn usage() -> ! {
    eprintln!(
        "Usage: hash-file [--zk] [--profile fast|secure_zk] [--exclude start:len[,start:len...]] <file>"
    );
    process::exit(2);
}

fn read_peak_rss_kib() -> Option<u64> {
    flock_core::memstat::peak_rss_kib()
}

fn main() {
    let mut args = env::args().skip(1);
    let mut exclusions: Vec<ByteRange> = Vec::new();
    let mut file_path: Option<PathBuf> = None;
    let mut zk = false;
    let mut profile = LigeritoProfile::default();

    while let Some(arg) = args.next() {
        if arg == "--zk" {
            zk = true;
        } else if arg == "--profile" {
            profile = match args.next().as_deref() {
                Some("fast") => LigeritoProfile::Fast,
                Some("secure_zk") => LigeritoProfile::SecureZk,
                _ => usage(),
            };
        } else if arg == "--exclude" {
            let spec = args.next().unwrap_or_else(|| usage());
            match parse_exclusions(&spec) {
                Ok(mut ranges) => exclusions.append(&mut ranges),
                Err(e) => {
                    eprintln!("error: {e}");
                    process::exit(2);
                }
            }
        } else if let Some(spec) = arg.strip_prefix("--exclude=") {
            match parse_exclusions(spec) {
                Ok(mut ranges) => exclusions.append(&mut ranges),
                Err(e) => {
                    eprintln!("error: {e}");
                    process::exit(2);
                }
            }
        } else if arg == "-h" || arg == "--help" {
            usage();
        } else if arg.starts_with('-') {
            eprintln!("error: unknown option {arg}");
            usage();
        } else if file_path.is_none() {
            file_path = Some(PathBuf::from(arg));
        } else {
            eprintln!("error: unexpected positional argument {arg}");
            usage();
        }
    }

    let path = file_path.unwrap_or_else(|| usage());
    let raw = fs::read(&path).unwrap_or_else(|e| {
        eprintln!("error reading {}: {e}", path.display());
        process::exit(1);
    });
    let hashed_bytes = apply_exclusions(&raw, &exclusions).unwrap_or_else(|e| {
        eprintln!("error applying exclusions: {e}");
        process::exit(1);
    });

    let (prove_elapsed, verify_elapsed, proof_bytes, digest, mode, m) = if zk {
        let circuit = Sha256ChainCircuit::new_zk(hashed_bytes.len());
        let m = circuit.pcs_params(&circuit.union_instance()).m;
        let t_prove = Instant::now();
        let (bundle, digest) = circuit.prove_zk(&hashed_bytes).unwrap_or_else(|e| {
            eprintln!("zero-knowledge proof failed: {e}");
            process::exit(1);
        });
        let prove_elapsed = t_prove.elapsed();
        let bytes = bundle.to_bytes();
        let t_verify = Instant::now();
        let decoded = flock_prover::proof_io::ZkCircuitProofBundle::from_bytes(&bytes)
            .unwrap_or_else(|e| {
                eprintln!("bundle decoding failed: {e}");
                process::exit(1);
            });
        if let Err(e) = circuit.verify_zk(&digest, &decoded) {
            eprintln!("verification failed: {e:?}");
            process::exit(1);
        }
        (
            prove_elapsed,
            t_verify.elapsed(),
            bytes.len(),
            digest,
            "zk (secure_zk)",
            m,
        )
    } else {
        let circuit = Sha256ChainCircuit::with_profile(hashed_bytes.len(), profile);
        let m = circuit.pcs_params(&circuit.union_instance()).m;
        let t_prove = Instant::now();
        let (proof, digest) = circuit.prove(&hashed_bytes);
        let prove_elapsed = t_prove.elapsed();
        let t_verify = Instant::now();
        if let Err(e) = circuit.verify(&digest, &proof) {
            eprintln!("verification failed: {e:?}");
            process::exit(1);
        }
        (
            prove_elapsed,
            t_verify.elapsed(),
            proof.serialized_size(),
            digest,
            profile.as_str(),
            m,
        )
    };
    let compressions = Sha256ChainCircuit::compressions_for(hashed_bytes.len());

    let peak_rss = read_peak_rss_kib();

    println!("file: {}", path.display());
    println!("hashed_bytes: {}", hashed_bytes.len());
    println!("mode: {mode}");
    println!("compressions: {compressions}");
    println!("committed_bits_log2: {m}");
    println!("prove_ms: {:.3}", prove_elapsed.as_secs_f64() * 1e3);
    println!("verify_ms: {:.3}", verify_elapsed.as_secs_f64() * 1e3);
    println!("proof_bytes: {proof_bytes}");
    match peak_rss {
        Some(kib) => println!("peak_rss_kib: {kib} ({:.2} MiB)", kib as f64 / 1024.0),
        None => println!("peak_rss_kib: unavailable"),
    }
    println!("digest: {}", digest_to_hex(&digest));
}
