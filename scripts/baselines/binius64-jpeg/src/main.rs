//! CLI driver for the Binius64 JPEG baseline (SHA-256 over covered bytes + baseline entropy coding).

use std::{fs, path::PathBuf, time::Instant};

use anyhow::{Context, Result};
use binius_frontend::CircuitStat;
use binius64_jpeg::{
    circuit::{build_jpeg_circuit, populate_jpeg_witness},
    jpeg::{parse_covered_ranges, prepare_jpeg},
    prover::{HashSuiteArg, prove_and_verify},
};
use clap::Parser;

#[derive(Debug, Parser)]
#[command(
    name = "binius64-jpeg",
    about = "Binius64 single-circuit baseline for SHA-256 + JPEG baseline entropy coding"
)]
struct Cli {
    /// Input baseline JPEG file.
    file: PathBuf,

    /// Optional comma-separated covered byte ranges `start:len,...` (default: entire file).
    #[arg(long)]
    covered: Option<String>,

    /// Merkle hash suite for Binius64 IOP (`sha256` or `blake3`).
    #[arg(long, value_enum, default_value_t = HashSuiteArg::Sha256)]
    hash_suite: HashSuiteArg,

    /// FRI log inverse rate.
    #[arg(long, default_value_t = 1)]
    log_inv_rate: usize,

    /// Enable zero-knowledge mode (default: transparent / clear mode).
    #[arg(long, default_value_t = false)]
    zk: bool,

    /// Only build circuit and check witness constraints without running prover/verifier.
    #[arg(long, default_value_t = false)]
    check_only: bool,

    /// Print CSV header line before the data row.
    #[arg(long, default_value_t = false)]
    header: bool,

    /// Print full CircuitStat breakdown to stderr.
    #[arg(long, default_value_t = false)]
    stats: bool,
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let file_bytes = fs::read(&cli.file)
        .with_context(|| format!("failed to read JPEG file '{}'", cli.file.display()))?;
    let covered_ranges = parse_covered_ranges(cli.covered.as_deref(), file_bytes.len())?;
    let (stmt, wit, _parsed) = prepare_jpeg(&file_bytes, &covered_ranges)?;

    let t_build = Instant::now();
    let (circuit, wires) = build_jpeg_circuit(&stmt);
    let build_s = t_build.elapsed().as_secs_f64();

    let stat = CircuitStat::collect(&circuit);
    if cli.stats {
        eprintln!("{stat}");
    }

    let t_wit = Instant::now();
    let value_vec = populate_jpeg_witness(&circuit, &wires, &wit)?;
    let witness_s = t_wit.elapsed().as_secs_f64();

    // Always verify the constraint system in-memory before proving.
    circuit
        .constraint_system()
        .verify(&value_vec)
        .map_err(|e| anyhow::anyhow!("constraint system verification failed: {e}"))?;

    let (prove_s, verify_s, proof_bytes) = if cli.check_only {
        (0.0, 0.0, 0usize)
    } else {
        let cs = circuit.constraint_system().clone();
        drop(circuit);
        let res = prove_and_verify(cs, &value_vec, cli.hash_suite, cli.log_inv_rate, cli.zk)?;
        eprintln!(
            "setup={:.6}s prove={:.6}s verify={:.6}s proof={}B",
            res.setup_s, res.prove_s, res.verify_s, res.proof_bytes
        );
        (res.prove_s, res.verify_s, res.proof_bytes)
    };

    let system = if cli.zk {
        "binius64-jpeg-zk"
    } else {
        "binius64-jpeg"
    };
    let file_label = csv_escape(
        cli.file
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("input.jpg"),
    );
    let constraints = format!(
        "and={}/imul={}/bmul={}/zero={}",
        stat.n_and_constraints,
        stat.n_imul_constraints,
        stat.n_bmul_constraints,
        stat.n_zero_constraints
    );

    if cli.header {
        println!(
            "system,file,hashed_bytes,tokens,constraints,build_s,witness_s,prove_s,verify_s,proof_bytes"
        );
    }
    println!(
        "{system},{file_label},{},{},{constraints},{build_s:.6},{witness_s:.6},{prove_s:.6},{verify_s:.6},{proof_bytes}",
        stmt.hashed_bytes, stmt.emitted_tokens
    );

    Ok(())
}
