//! `verify-edit <proof> <statement.json> <edited.jpg> --mode <zk|fast|secure_zk> [--filter <box|halfscale>]`
//!
//! Standalone verifier of a `verbatim-jpeg` edit proof without the original file. It checks ONLY
//! the JPEG edit proof against the digest(s) declared in `statement.json` — it does NOT verify
//! any C2PA manifest signature or certificate chain (use `verify-provenance` for end-to-end
//! provenance verification).
//!
//! Callers must supply `--mode <zk|fast|secure_zk>` explicitly from local verifier policy;
//! `statement.json` cannot select or downgrade the proof mode. When `--filter <box|halfscale>`
//! is supplied, verifier policy also requires the statement to be a resize edit with that exact
//! filter. Exit status 0 means the edit proof was accepted.

use std::time::Instant;

use verbatim_jpeg::{EditProof, JpegCircuit, ProofMode, ResizeFilter, StatementFile};

#[path = "support/prof.rs"]
mod prof;

#[global_allocator]
static ALLOC: prof::Tracking = prof::Tracking;

const USAGE: &str = "usage: verify-edit <proof> <statement.json> <edited.jpg> --mode <zk|fast|secure_zk> [--filter <box|halfscale>]";
const MAX_CLI_FILE_BYTES: u64 = 256 * 1024 * 1024;

fn fail(msg: String) -> ! {
    eprintln!("verify-edit: {msg}");
    std::process::exit(1);
}

fn read_bounded(p: &str) -> Vec<u8> {
    let meta = std::fs::metadata(p).unwrap_or_else(|e| fail(format!("stat {p}: {e}")));
    if meta.len() > MAX_CLI_FILE_BYTES {
        fail(format!(
            "file {p} ({} bytes) exceeds maximum {MAX_CLI_FILE_BYTES} bytes",
            meta.len()
        ));
    }
    std::fs::read(p).unwrap_or_else(|e| fail(format!("read {p}: {e}")))
}

fn main() {
    prof::enable_default_traces();
    let pool_threads = flock_core::init_prover_thread_pool();
    let profile = prof::start();
    if (prof::enabled() || std::env::var_os("VERBATIM_TRACE").is_some())
        && let Some(n) = pool_threads
    {
        eprintln!(
            "rayon pool: {n} workers, {} MiB stacks",
            flock_core::PROVER_STACK_BYTES >> 20
        );
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut positional: Vec<String> = Vec::new();
    let mut required_mode: Option<ProofMode> = None;
    let mut required_filter: Option<ResizeFilter> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" | "--profile" => {
                let flag = args[i].clone();
                i += 1;
                let m = args
                    .get(i)
                    .unwrap_or_else(|| fail(format!("{flag} needs a value\n{USAGE}")));
                required_mode = Some(
                    ProofMode::parse(m).unwrap_or_else(|e| fail(format!("{e}\n{USAGE}"))),
                );
            }
            "--filter" => {
                i += 1;
                let f = args
                    .get(i)
                    .unwrap_or_else(|| fail(format!("--filter needs a value\n{USAGE}")));
                required_filter = Some(
                    ResizeFilter::parse(f).unwrap_or_else(|e| fail(format!("{e}\n{USAGE}"))),
                );
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                return;
            }
            s if s.starts_with("--") => fail(format!("unknown flag {s}\n{USAGE}")),
            s => positional.push(s.to_string()),
        }
        i += 1;
    }

    let [proof_path, stmt_path, edited_path] = &positional[..] else {
        fail(USAGE.into());
    };
    let required_mode = required_mode
        .unwrap_or_else(|| fail(format!("missing required --mode <zk|fast|secure_zk> flag\n{USAGE}")));
    let read = read_bounded;
    let t_total = Instant::now();
    let stmt_json = String::from_utf8(read(stmt_path)).unwrap_or_else(|_| fail("the statement is not UTF-8".into()));
    let sf = StatementFile::from_json(&stmt_json).unwrap_or_else(|e| fail(e));
    if sf.mode != required_mode {
        fail(format!(
            "REJECTED: proof mode mismatch: verifier policy requires {} ({required_mode:?}) but statement declares {} ({:?})",
            required_mode.name(),
            sf.mode.name(),
            sf.mode
        ));
    }
    if let Some(want_filter) = required_filter {
        if sf.edit.resize.is_none() {
            fail(format!(
                "REJECTED: resize filter mismatch: verifier policy requires resize filter {} but statement edit is {}",
                want_filter.as_str(),
                sf.edit.describe()
            ));
        }
        let want_filter = want_filter.for_factor(sf.edit.resize.unwrap_or(2));
        if sf.edit.resize_filter != want_filter {
            fail(format!(
                "REJECTED: resize filter mismatch: verifier policy requires {} but statement declares {}",
                want_filter.as_str(),
                sf.edit.resize_filter.as_str()
            ));
        }
    }
    let (single_digest, box_digests) = if sf.header.boxes.is_empty() {
        (Some(sf.digest_bytes().unwrap_or_else(|e| fail(e))), Vec::new())
    } else {
        (None, sf.box_digest_bytes().unwrap_or_else(|e| fail(e)))
    };
    let proof_bytes = read(proof_path);
    let edited = read(edited_path);
    let stmt = sf.statement();

    // Validate header, edit, and `nu` under `required_mode` before compiling gates or allocating circuit structures.
    if let Some(p) = &profile {
        p.mark("prepare");
    }
    let t_prepare = Instant::now();
    let (params, layout) = stmt.prepare(required_mode).unwrap_or_else(|e| fail(format!("REJECTED: {e}")));
    let prepare_s = t_prepare.elapsed().as_secs_f64();

    // Decode proof bytes under `required_mode` before paying circuit setup so malformed bundles
    // fail fast; count decoding time toward verification time (matching the prover CLI).
    if let Some(p) = &profile {
        p.mark("decode");
    }
    let t_decode = Instant::now();
    let proof = EditProof::from_bytes(required_mode, &proof_bytes).unwrap_or_else(|e| fail(e));
    let decode_s = t_decode.elapsed().as_secs_f64();

    if let Some(p) = &profile {
        p.mark("setup");
    }
    let t_circuit = Instant::now();
    let circuit = JpegCircuit::try_for_verifier(layout, stmt.nu, required_mode).unwrap_or_else(|e| fail(format!("REJECTED: {e}")));
    let setup_s = prepare_s + t_circuit.elapsed().as_secs_f64();

    if let Some(p) = &profile {
        p.mark("verify");
    }
    let t_verify = Instant::now();
    let blocks = circuit
        .layout
        .plan
        .published_from_file(&edited, &params)
        .unwrap_or_else(|e| fail(format!("REJECTED: {e}")));
    let segment = if let Some(ref d) = single_digest {
        circuit
            .public_segment(d, &blocks)
            .unwrap_or_else(|e| fail(format!("REJECTED: {e}")))
    } else {
        circuit
            .public_segment_boxes(&box_digests, &blocks)
            .unwrap_or_else(|e| fail(format!("REJECTED: {e}")))
    };
    let verify_res = match (&proof, circuit.is_zk()) {
        (EditProof::Clear(p), false) => circuit.verify_segment(&segment, p).map_err(|e| format!("proof rejected: {e:?}")),
        (EditProof::Zk(b), true) => circuit.verify_segment_zk(&segment, b).map_err(|e| format!("proof rejected: {e:?}")),
        _ => Err("the proof's mode is not the circuit's".into()),
    };
    if let Err(e) = verify_res {
        fail(format!("REJECTED: {e}"));
    }
    let verify_s = decode_s + t_verify.elapsed().as_secs_f64();
    let total_s = t_total.elapsed().as_secs_f64();
    if let Some(p) = profile {
        p.mark("done");
        p.finish();
    }

    println!("mode: {}", required_mode.name());
    println!("edit: {}", stmt.edit.describe());
    println!("nu: {}", circuit.nu);
    if sf.box_digests.is_empty() {
        println!("digest: {}", sf.digest);
    } else {
        for (bi, bd) in sf.box_digests.iter().enumerate() {
            println!("box_digest[{bi}]: {bd}");
        }
    }
    println!("published blocks: {}", blocks.len());
    println!("setup: {setup_s:.3} s");
    println!("verify: {verify_s:.3} s");
    println!("verify (setup included): {total_s:.3} s");
    println!("provenance: NOT CHECKED (checks edit proof only, not provenance; run verify-provenance for C2PA verification)");
    println!("accepted");
}
