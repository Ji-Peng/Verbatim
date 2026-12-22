//! SP1 host for the crop statement.
//!
//! `crop-sp1 FILE --exclude s:l,... --crop x,y,w,h [--mode execute|core|compressed]
//!  [--reps N] [--proof-out PATH] [--edited-out PATH]`
//!
//! Builds the public statement (the covered-bytes digest a C2PA manifest signs, the exclusions,
//! the crop), executes the guest (cycle count), and in the proving modes runs setup once, then
//! `N` proofs, each followed by a verification. Every result line starts with `RESULT`.

use std::time::Instant;

use crop_core::{Hasher, Statement};
use sha2::Digest;
use sp1_sdk::prelude::*;
use sp1_sdk::ProverClient;

const ELF: Elf = include_elf!("crop-sp1-program");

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

#[tokio::main]
async fn main() {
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
    let mode = get("--mode").unwrap_or_else(|| "execute".into());
    let reps: usize = get("--reps").map(|v| v.parse().unwrap()).unwrap_or(1);

    let digest = crop_core::covered_digest::<Sha>(&file, &exclusions).expect("exclusions");
    let st = Statement { digest, exclusions, crop: [c[0], c[1], c[2], c[3]] };
    let stmt = st.to_bytes();
    let edited = crop_core::crop::<Sha>(&file, &st).expect("statement holds natively");
    let edited_digest: [u8; 32] = sha2::Sha256::digest(&edited).into();
    if let Some(p) = get("--edited-out") {
        std::fs::write(p, &edited).unwrap();
    }
    let mut want_pv = stmt.clone();
    want_pv.extend_from_slice(&edited_digest);
    println!(
        "RESULT statement covered_digest={} edited_sha256={} edited_len={} file_len={}",
        hex(&digest),
        hex(&edited_digest),
        edited.len(),
        file.len()
    );

    let mut stdin = SP1Stdin::new();
    stdin.write_vec(stmt.clone());
    stdin.write_vec(file.clone());

    let client = ProverClient::builder().cpu().build().await;
    let t = Instant::now();
    let (pv, report) = client.execute(ELF, stdin.clone()).await.expect("execute");
    let exec_s = t.elapsed().as_secs_f64();
    assert_eq!(pv.as_slice(), &want_pv[..], "guest public values differ from the native statement");
    println!(
        "RESULT execute cycles={} syscalls={} exec_s={exec_s:.3} pv_ok=1",
        report.total_instruction_count(),
        report.total_syscall_count()
    );
    println!("{report}");
    if mode == "execute" {
        return;
    }

    let t = Instant::now();
    let pk = client.setup(ELF).await.expect("setup");
    println!("RESULT setup setup_s={:.3}", t.elapsed().as_secs_f64());
    for r in 0..reps {
        let t = Instant::now();
        let req = client.prove(&pk, stdin.clone());
        let proof = match mode.as_str() {
            "core" => req.core().await,
            "compressed" => req.compressed().await,
            m => panic!("unknown mode {m}"),
        }
        .expect("prove");
        let prove_s = t.elapsed().as_secs_f64();
        assert_eq!(proof.public_values.as_slice(), &want_pv[..]);
        let t = Instant::now();
        client.verify(&proof, pk.verifying_key(), None).expect("verify");
        let verify_s = t.elapsed().as_secs_f64();
        let path = get("--proof-out").unwrap_or_else(|| format!("/tmp/crop-sp1-{}.proof", std::process::id()));
        proof.save(&path).expect("save proof");
        let bytes = std::fs::metadata(&path).unwrap().len();
        println!("RESULT prove mode={mode} rep={r} prove_s={prove_s:.3} verify_s={verify_s:.3} proof_bytes={bytes}");
    }
}
