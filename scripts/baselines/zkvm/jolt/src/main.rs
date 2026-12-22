//! Jolt host for the crop statement.
//!
//! `crop-jolt FILE --exclude s:l,... --crop x,y,w,h [--analyze] [--proof-out PATH]`
//!
//! Preprocesses once, then proves and verifies one execution. With `--features zk` the proof
//! is zero-knowledge (BlindFold) and the file is a private input. Every result line starts
//! with `RESULT`.

use std::time::Instant;

use crop_core::{Hasher, Statement};
use jolt_sdk::UntrustedAdvice;
use sha2::Digest;

struct Sha(sha2::Sha256);
impl Hasher for Sha {
    fn new() -> Self {
        Sha(sha2::Sha256::new())
    }
    fn update(&mut self, d: &[u8]) {
        self.0.update(d)
    }
    fn finalize(self) -> [u8; 32] {
        self.0.finalize().into()
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub fn main() {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).init();
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let file = std::fs::read(&args[1]).expect("read input");
    let exclusions: Vec<(u32, u32)> = get("--exclude")
        .map(|s| {
            s.split(',')
                .filter(|p| !p.is_empty())
                .map(|p| {
                    let (a, b) = p.split_once(':').expect("start:len");
                    (a.parse().unwrap(), b.parse().unwrap())
                })
                .collect()
        })
        .unwrap_or_default();
    let c: Vec<u32> = get("--crop").expect("--crop x,y,w,h").split(',').map(|v| v.parse().unwrap()).collect();
    let digest = crop_core::covered_digest::<Sha>(&file, &exclusions).expect("exclusions");
    let st = Statement { digest, exclusions, crop: [c[0], c[1], c[2], c[3]] };
    let stmt = st.to_bytes();
    let edited = crop_core::crop::<Sha>(&file, &st).expect("statement holds natively");
    let ed: [u8; 32] = sha2::Sha256::digest(&edited).into();
    let mut want = sha2::Sha256::new();
    want.update(&stmt);
    want.update(ed);
    let want: [u8; 32] = want.finalize().into();
    println!("RESULT statement edited_sha256={} expected_output={} zk={}", hex(&ed), hex(&want), cfg!(feature = "zk"));

    if args.iter().any(|a| a == "--analyze") {
        let t = Instant::now();
        let summary = guest::analyze_crop(stmt.clone(), UntrustedAdvice::new(file.clone()));
        println!("RESULT execute cycles={} trace_s={:.3}", summary.trace_len(), t.elapsed().as_secs_f64());
        return;
    }

    let target_dir = std::env::temp_dir().join("jolt-guest-targets");
    let t = Instant::now();
    let mut program = guest::compile_crop(&target_dir.to_string_lossy());
    let shared = guest::preprocess_shared_crop(&mut program).unwrap();
    let prover_pp = guest::preprocess_prover_crop(shared);
    let verifier_pp = guest::verifier_preprocessing_from_prover_crop(&prover_pp);
    let prove = guest::build_prover_crop(program, prover_pp);
    let verify = guest::build_verifier_crop(verifier_pp);
    println!("RESULT setup setup_s={:.3}", t.elapsed().as_secs_f64());

    let t = Instant::now();
    let (output, proof, io) = prove(stmt.clone(), UntrustedAdvice::new(file.clone()));
    let prove_s = t.elapsed().as_secs_f64();
    assert_eq!(output, want, "guest output differs from the native statement");
    let path = get("--proof-out").unwrap_or_else(|| format!("/tmp/crop-jolt-{}.proof", std::process::id()));
    jolt_sdk::serialize_and_print_size("Proof", &path, &proof).expect("serialize proof");
    let bytes = std::fs::metadata(&path).unwrap().len();
    let t = Instant::now();
    verify(stmt.clone(), output, io.panic, proof).expect("proof verification failed");
    let verify_s = t.elapsed().as_secs_f64();
    println!("RESULT prove mode=jolt{} prove_s={prove_s:.3} verify_s={verify_s:.3} proof_bytes={bytes}", if cfg!(feature = "zk") { "-zk" } else { "" });
}
