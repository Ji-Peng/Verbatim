//! `prove-crop <file.jpg> [--exclude start:len,...] --crop x,y,w,h [--out cropped.jpg] [--nu N] [--zk | --profile fast|secure_zk] [--proof-out P]`
//!
//! Proves that the private file hashes (over the covered ranges) to the printed digest, has the
//! public header, and that its entropy-coded data encodes hidden coefficients whose crop is the
//! public blocks; verifies; writes the cropped JPEG from the public blocks and checks it.
//!
//! `--repeat N` proves N times in the same process: the first proof is the cold one every other
//! line reports; the later ones reuse the prover's scratch pool and are reported as warm.
//! `--zk` proves in zero-knowledge mode; `--profile` selects the clear proof's Ligerito profile;
//! `--proof-out P` writes the proof to `P` and the statement JSON to `P.json`, which
//! `verify-edit P P.json cropped.jpg --mode zk` verifies (as for `prove-edit`).
//!
//! `--no-prove` stops after setup and witness generation (for sizes that do not fit in
//! memory). `--serial` runs setup and witness generation on one thread (the proof keeps all
//! threads), for comparison with the parallel default; `--no-overlap` keeps all threads but
//! runs setup and the file witness one after the other.

//!
//! `CROP_PROF=1` stamps the prover's phase traces with CPU time, resident set and fault counts
//! and prints the large allocations that are live at the highest resident set (`support/prof.rs`).

use std::time::Instant;

use sha2::{Digest, Sha256};

use verbatim_jpeg::circuit::JpegCircuit;
use verbatim_jpeg::crop::{check_cropped_file, write_cropped_jpeg};
use verbatim_jpeg::layout::parse_exclusions;
use verbatim_jpeg::util::timed;
use verbatim_jpeg::{
    CropPublic, CropRect, CropStatement, Edit, EditProof, EditStatement, ProofMode, PublicHeader, StatementFile, Witness,
    peak_rss_kib,
};

#[path = "support/prof.rs"]
mod prof;

#[global_allocator]
static ALLOC: prof::Tracking = prof::Tracking;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).map(|i| args.get(i + 1).cloned().unwrap_or_else(|| panic!("{name} needs a value")))
}

fn fail(msg: String) -> ! {
    eprintln!("prove-crop: {msg}");
    std::process::exit(1);
}

fn main() {
    let pool_threads = flock_core::init_prover_thread_pool();
    prof::enable_default_traces();
    if (prof::enabled() || std::env::var_os("VERBATIM_TRACE").is_some())
        && let Some(n) = pool_threads {
            eprintln!("rayon pool: {n} workers, {} MiB stacks", flock_core::PROVER_STACK_BYTES >> 20);
        }
    let trace_or_prof = prof::enabled() || std::env::var_os("VERBATIM_TRACE").is_some();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flags = ["--exclude", "--crop", "--out", "--nu", "--repeat", "--profile", "--proof-out"];
    let path = args
        .iter()
        .enumerate()
        .find(|&(i, a)| !a.starts_with("--") && (i == 0 || !flags.contains(&args[i - 1].as_str())))
        .map(|(_, a)| a.clone())
        .unwrap_or_else(|| fail("usage: prove-crop <file.jpg> [--exclude start:len,...] --crop x,y,w,h [--out f] [--nu N]".into()));
    let exclusions = parse_exclusions(&arg(&args, "--exclude").unwrap_or_default()).unwrap_or_else(|e| fail(e));
    let crop = CropRect::parse(&arg(&args, "--crop").unwrap_or_else(|| fail("--crop x,y,w,h is required".into())))
        .unwrap_or_else(|e| fail(e));
    let out = arg(&args, "--out").unwrap_or_else(|| format!("{path}.crop.jpg"));
    let nu = arg(&args, "--nu").map(|s| s.parse::<usize>().unwrap_or_else(|_| fail(format!("bad --nu {s}"))));
    let repeat = match arg(&args, "--repeat") {
        Some(s) => match s.parse::<usize>() {
            Ok(n) if n >= 1 => n,
            _ => fail(format!("bad --repeat {s} (expected integer >= 1)")),
        },
        None => 1,
    };
    flock_core::set_keep_witness_pool(repeat > 1);
    let file = std::fs::read(&path).unwrap_or_else(|e| fail(format!("read {path}: {e}")));
    let no_prove = args.iter().any(|a| a == "--no-prove");
    let zk = args.iter().any(|a| a == "--zk");
    let mode = match (zk, arg(&args, "--profile")) {
        (true, Some(_)) => fail("--zk fixes the profile (SecureZk); drop --profile".into()),
        (true, None) => ProofMode::ZeroKnowledge,
        (false, None) => ProofMode::default(),
        (false, Some(p)) => match ProofMode::parse(&p).unwrap_or_else(|e| fail(e)) {
            ProofMode::ZeroKnowledge => fail("use --zk for the zero-knowledge mode".into()),
            m => m,
        },
    };
    let proof_out = arg(&args, "--proof-out");
    let serial = args.iter().any(|a| a == "--serial");
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(flock_core::PROVER_STACK_BYTES)
        .build()
        .unwrap();
    let pre = |f: &mut (dyn FnMut() + Send)| if serial { one.install(f) } else { f() };

    // Setup: the public header (read off the file by the prover, checked in the clear) and the
    // circuit.
    // Setup (header check, circuit) and the file's witness are independent: they run side by
    // side unless `--serial`.
    let t = Instant::now();
    let header = PublicHeader::from_file(&file, &exclusions).unwrap_or_else(|e| fail(e));
    let stmt = CropStatement { header, crop };
    let edit_stmt = EditStatement { header: stmt.header.clone(), edit: Edit::crop(crop), nu };
    let (params, layout) = edit_stmt.prepare(mode).unwrap_or_else(|e| fail(e));
    let rect = crop.mcus(&params).unwrap_or_else(|e| fail(e));
    let header_s = t.elapsed().as_secs_f64();
    let setup = || timed(|| JpegCircuit::try_with_mode(layout.clone(), nu, mode).unwrap_or_else(|e| fail(e)));
    let witness = || timed(|| Witness::new(&file, &layout).unwrap_or_else(|e| fail(e)));
    let ((mut circuit, setup_s), (wit, witness_s)) = if serial {
        one.install(|| (setup(), witness()))
    } else if args.iter().any(|a| a == "--no-overlap") {
        (setup(), witness())
    } else {
        rayon::join(setup, witness)
    };
    drop((file, layout));
    let setup_s = setup_s + header_s;
    let overlap_s = t.elapsed().as_secs_f64();
    let rss_setup = prof::resident_mib();
    let r = circuit.report();

    // The online phase.
    let t = Instant::now();
    let mut w = None;
    pre(&mut || w = Some(circuit.run(&wit)));
    let w = w.unwrap();
    let online_s = t.elapsed().as_secs_f64();
    let t_pub = Instant::now();
    let public = CropPublic { digest: wit.digest, blocks: wit.crop_blocks(&circuit.layout) };
    let pub_blocks_s = t_pub.elapsed().as_secs_f64();
    let tokens = wit.tokens;
    drop(wit);
    let t_rel = Instant::now();
    if !no_prove {
        circuit.release_setup_buffers();
    }
    let release_s = t_rel.elapsed().as_secs_f64();
    let rss_online = prof::resident_mib();
    let thp_before_prove = if trace_or_prof && !no_prove {
        prof::anon_huge_mib()
    } else {
        0
    };
    if no_prove {
        println!("image: {}x{}, {} MCUs, {} hashed bytes, {} destuffed bytes", params.width, params.height, circuit.layout.mcu_count(), circuit.layout.hashed_len(), circuit.layout.n_destuffed);
        println!("nu: {}, m_bool: {}, bus ports: {}, public words: {}, public header bytes: {}", r.nu, r.m_bool, r.bus_ports, r.public_words, stmt.header.public_bytes().len());
        for row in &r.rows {
            println!("  {:<9} rows {:>7}  slots {:>3}  useful bits/row {:>7}  k_log {:>2}  constraints/row {:>6}", row.kind.name(), row.rows, row.slots, row.useful_bits, row.k_log, row.constraints);
        }
        println!("committed bits: {} useful ({:.3e}), dense stack {} words -> 2^{} committed", r.useful_bits(), r.useful_bits() as f64, r.dense_words, r.dense_m);
        println!("constraints: {} ({:.3e})", r.constraints(), r.constraints() as f64);
        println!("setup: {setup_s:.3} s");
        println!("witness generation: {:.3} s (file witness {witness_s:.3} s, online phase {online_s:.3} s)", witness_s + online_s);
        println!("setup with the file witness beside it: {overlap_s:.3} s wall; with the online phase {:.3} s", overlap_s + online_s);
        println!("peak RSS: {} KiB", peak_rss_kib().unwrap_or(0));
        println!("digest: {}", public.digest.iter().map(|b| format!("{b:02x}")).collect::<String>());
        return;
    }
    let t_seg = Instant::now();
    let segment = circuit.public_segment(&public.digest, &public.blocks).unwrap_or_else(|e| fail(e));
    let pub_seg_s = t_seg.elapsed().as_secs_f64();
    if trace_or_prof {
        eprintln!(
            "  [prove_crop] pre-prove phases: header {header_s:.3} s, setup+witness wall {overlap_s:.3} s (setup {setup_s:.3} s, file witness {witness_s:.3} s), online {online_s:.3} s, published_blocks {pub_blocks_s:.3} s, release_setup {release_s:.3} s, public_segment {pub_seg_s:.3} s"
        );
        eprintln!(
            "  [prove_crop] resident set before the proof: {rss_setup} MiB after setup and the file witness, {rss_online} MiB after the online phase + release_setup_buffers (AnonHugePages {thp_before_prove} MiB)"
        );
    }

    let mut w_opt = Some(w);
    // `CROP_PROF_WARM=1` / `EDIT_PROF_WARM=1` profiles the last repeated proof instead of the first.
    let prof_warm = prof::warm_only() && repeat > 1;
    let profile = if prof_warm { None } else { prof::start() };
    if let Some(p) = &profile {
        p.mark("prove starts");
    }
    let t = Instant::now();
    let proof = if repeat == 1 {
        let w_owned = w_opt.take().unwrap();
        if circuit.is_zk() {
            EditProof::Zk(circuit.prove_witness_zk_owned(w_owned, &segment).unwrap_or_else(|e| fail(format!("zero-knowledge prover: {e}"))))
        } else {
            EditProof::Clear(circuit.prove_witness_owned(w_owned, &segment))
        }
    } else {
        let w_ref = w_opt.as_ref().unwrap();
        if circuit.is_zk() {
            EditProof::Zk(circuit.prove_witness_zk(w_ref, &segment).unwrap_or_else(|e| fail(format!("zero-knowledge prover: {e}"))))
        } else {
            EditProof::Clear(circuit.prove_witness(w_ref, &segment))
        }
    };
    let prove_s = t.elapsed().as_secs_f64();
    let t_ser = Instant::now();
    let proof_bytes = proof.to_bytes();
    if trace_or_prof {
        eprintln!(
            "  [prove_crop] serialize proof ({} B): {:7.2} ms",
            proof_bytes.len(),
            t_ser.elapsed().as_secs_f64() * 1e3
        );
    }
    if let Some(p) = profile {
        p.mark("prove ends");
        p.finish();
    }
    // Further proofs of the same statement with the scratch pool warm.
    let mut warm_s = Vec::new();
    for i in 1..repeat {
        let w_ref = w_opt.as_ref().unwrap();
        let profile = if prof_warm && i + 1 == repeat { prof::start() } else { None };
        if let Some(p) = &profile {
            p.mark("prove starts (warm)");
        }
        let t = Instant::now();
        let again = if circuit.is_zk() {
            EditProof::Zk(circuit.prove_witness_zk(w_ref, &segment).unwrap_or_else(|e| fail(format!("zero-knowledge prover: {e}"))))
        } else {
            EditProof::Clear(circuit.prove_witness(w_ref, &segment))
        };
        warm_s.push(t.elapsed().as_secs_f64());
        let t_ser = Instant::now();
        let again_bytes = again.to_bytes();
        if trace_or_prof {
            eprintln!(
                "  [prove_crop] serialize proof ({} B): {:7.2} ms",
                again_bytes.len(),
                t_ser.elapsed().as_secs_f64() * 1e3
            );
        }
        if let Some(p) = profile {
            p.mark("prove ends");
            p.finish();
        }
        // A clear proof is deterministic; a zero-knowledge proof is randomized, so two proofs
        // of one statement must differ.
        if circuit.is_zk() {
            assert!(again_bytes != proof_bytes, "two zero-knowledge proofs are identical");
        } else {
            assert!(again_bytes == proof_bytes, "a repeated proof differs from the first");
        }
    }
    drop(w_opt);

    // The verifier: proof bytes against the freshly built circuit, then the published file.
    let edit_stmt = EditStatement { header: stmt.header.clone(), edit: Edit::crop(crop), nu: Some(circuit.nu) };
    let edit_public = verbatim_jpeg::EditPublic { digest: public.digest, blocks: public.blocks.clone() };
    let t = Instant::now();
    let ok = EditProof::from_bytes(mode, &proof_bytes).and_then(|p| {
        let seg = circuit.public_segment(&edit_public.digest, &edit_public.blocks)?;
        match (&p, circuit.is_zk()) {
            (EditProof::Clear(cp), false) => circuit.verify_segment(&seg, cp).map_err(|e| format!("proof rejected: {e:?}")),
            (EditProof::Zk(b), true) => circuit.verify_segment_zk(&seg, b).map_err(|e| format!("proof rejected: {e:?}")),
            _ => Err("the proof's mode is not the circuit's".into()),
        }
    });
    let verify_s = t.elapsed().as_secs_f64();
    if let Some(p) = &proof_out {
        std::fs::write(p, &proof_bytes).unwrap_or_else(|e| fail(format!("write {p}: {e}")));
        std::fs::write(format!("{p}.json"), StatementFile::new(mode, &edit_stmt, &public.digest).to_json())
            .unwrap_or_else(|e| fail(format!("write {p}.json: {e}")));
    }
    let cropped = write_cropped_jpeg(&params, &crop, &public.blocks).unwrap_or_else(|e| fail(e));
    std::fs::write(&out, &cropped).unwrap_or_else(|e| fail(format!("write {out}: {e}")));
    let file_ok = check_cropped_file(&cropped, &params, &crop, &public.blocks);

    let lay = &circuit.layout;
    let sampling = match lay.components.len() {
        6 => "4:2:0",
        4 => "4:2:2",
        _ => "4:4:4",
    };
    println!("file: {path}");
    println!("mode: {}", mode.name());
    println!("image: {}x{} {sampling}, {} MCUs ({}x{})", params.width, params.height, lay.mcu_count(), lay.mcu_cols, lay.mcu_rows);
    println!(
        "sizes: file {} B, covered {} B ({} exclusions), ECS {} B, destuffed {} B, trailing {} B",
        stmt.header.file_len,
        lay.hashed_len(),
        stmt.header.exclusions.len(),
        lay.ecs_h.len(),
        lay.n_destuffed,
        stmt.header.file_len - stmt.header.eoi - 2
    );
    println!("public header bytes: {}", stmt.header.public_bytes().len());
    println!("crop: {crop:?} = MCUs x {}..{}, y {}..{} ({} MCUs, {} blocks)", rect.x0, rect.x0 + rect.w, rect.y0, rect.y0 + rect.h, rect.count(), public.blocks.len());
    if !circuit.is_zk() {
        println!("tokens: {tokens} (with the padding token)");
    }
    println!("nu: {} (row capacity {}), m_bool: {}, bus ports: {}, public words: {}", r.nu, 1usize << r.nu, r.m_bool, r.bus_ports, r.public_words);
    println!("rows per table:");
    for row in &r.rows {
        println!(
            "  {:<9} rows {:>7}  slots {:>3}  useful bits/row {:>7}  k_log {:>2}  constraints/row {:>6}",
            row.kind.name(),
            row.rows,
            row.slots,
            row.useful_bits,
            row.k_log,
            row.constraints
        );
    }
    println!(
        "committed bits: {} useful ({:.3e}), dense stack {} words ({:.3e} bits) -> 2^{} committed",
        r.useful_bits(),
        r.useful_bits() as f64,
        r.dense_words,
        (128 * r.dense_words) as f64,
        r.dense_m
    );
    println!("constraints: {} ({:.3e})", r.constraints(), r.constraints() as f64);
    let (rs, pd) = match &proof {
        EditProof::Clear(p) => circuit.opening_claims(p),
        EditProof::Zk(b) => circuit.opening_claims_zk(b),
    };
    println!("opening claims: {rs} ring-switched, {pd} packed-direct");
    println!("setup: {setup_s:.3} s");
    println!("witness generation: {:.3} s (file witness {witness_s:.3} s, online phase {online_s:.3} s)", witness_s + online_s);
    println!("setup with the file witness beside it: {overlap_s:.3} s wall; with the online phase {:.3} s", overlap_s + online_s);
    println!("prove: {prove_s:.3} s");
    if !warm_s.is_empty() {
        let list: Vec<String> = warm_s.iter().map(|s| format!("{s:.3}")).collect();
        println!("prove warm: {:.3} s (best of {}: {})", warm_s.iter().cloned().fold(f64::MAX, f64::min), warm_s.len(), list.join(" "));
    }
    println!("verify: {verify_s:.3} s ({})", if ok.is_ok() { "accepted" } else { "REJECTED" });
    println!("resident set before the proof: {rss_setup} MiB after setup and the file witness, {rss_online} MiB after the online phase");
    println!("proof bytes: {}", proof_bytes.len());
    // SHA-256 of the serialized proof: equal inputs must give equal digests on every build and
    // thread count in clear mode (a zero-knowledge proof is randomized).
    let proof_digest = Sha256::digest(&proof_bytes);
    println!("proof sha256: {}", proof_digest.iter().map(|b| format!("{b:02x}")).collect::<String>());
    println!("peak RSS: {} KiB", peak_rss_kib().unwrap_or(0));
    println!("digest: {}", public.digest.iter().map(|b| format!("{b:02x}")).collect::<String>());
    println!("cropped file: {out} ({} B, {})", cropped.len(), if file_ok.is_ok() { "decodes to the public blocks" } else { "CHECK FAILED" });
    if let Err(e) = ok {
        fail(format!("verification failed: {e}"));
    }
    if let Err(e) = file_ok {
        fail(format!("cropped file check failed: {e}"));
    }
}
