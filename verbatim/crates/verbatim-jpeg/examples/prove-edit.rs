//! `prove-edit <file.jpg> [--exclude start:len,...] (--crop x,y,w,h | --grayscale | --redact x,y,w,h[;...] | [--crop x,y,w,h] --resize 2|4|8 [--filter box|halfscale] [--quality Q] | [--crop x,y,w,h] --requantize Q | [--crop x,y,w,h] --tone SPEC [--resize 2 --filter halfscale] [--quality Q]) [--out edited.jpg] [--nu N] [--repeat N] [--zk | --profile fast|secure_zk] [--proof-out P [--statement-out S]] [--csv]`
//!
//! Proves that the private file hashes (over the covered ranges) to the printed digest, has the
//! public header, and that its entropy-coded data encodes hidden coefficients matching the
//! published blocks of the requested edit (crop, lossless grayscale, rectangular block
//! redaction, or a composition); verifies; writes the edited baseline JPEG from the published
//! blocks and checks it. `--resize 2` is the pixel-domain edit: the published blocks are the
//! re-encoding (same quantization tables) of the 2x2 box-filtered decoded pixels of the hidden
//! file (4:2:0 and 4:4:4 sources with positive even width and height, 4:2:2 sources with width
//! and height multiples of 16; `--filter halfscale` selects the half-scale filter instead,
//! re-encoded at the source's sampling). `--resize 4` and `--resize 8` with `--filter halfscale`
//! (or `--filter scaled`) are the scaled IDCT downscale (`jpeg_idct_2x2` / `jpeg_idct_1x1`, as
//! libjpeg-turbo's `djpeg -scale 1/4` and `1/8` decode luma) per YCbCr plane at the source's
//! sampling, for any width and height (output `ceil(w / f) x ceil(h / f)`); with `--crop` it decodes and
//! downscales only the MCU-aligned crop window (decode of the whole image, then crop, then
//! downscale), and `--quality Q` re-encodes with the IJG quality-`Q` tables instead of the
//! source's (`Q` may also be `l0,...,l63;c0,...,c63`, explicit zig-zag luma and chroma tables).
//! `--requantize Q` re-encodes the whole image (or the `--crop` window) at quality `Q` without
//! downscaling: each block is decoded to its component samples and re-encoded with the new
//! tables (three-component sources, any sampling).
//! `--tone SPEC` applies a public tone curve to every decoded luma sample (`Cb` and `Cr`
//! unchanged) and re-encodes the whole image (or the `--crop` window) at the source's sampling,
//! with the source's tables or the `--quality Q` (or `--requantize Q`) tables; with
//! `--resize 2 --filter halfscale` the curve maps the half-scale luma plane. `SPEC` is
//! `brightness:B`, `contrast:N/D`, `levels:L/H`, `gamma:N/D`, `lut:v0,...,v255` or `lut:<file>`
//! (256 integers); each form converts to the 256-entry table by the exact integer formula of
//! `jpeg_ref::tone`, and the statement carries the table.
//!
//! `--repeat N` proves N times in the same process: the first proof is the cold one every other
//! line reports; the later ones reuse the prover's scratch pool and are reported as warm.
//! `--zk` proves in zero-knowledge mode (mask table, bit-bus blinding, free region, `SecureZk`):
//! the proof reveals nothing about the file beyond the public statement. Note that custom `DHT`
//! tables are public statement data (signed header bytes) and may reveal symbol statistics of the
//! whole source image, including hidden regions; Annex K files reveal nothing extra. `--profile`
//! selects the Ligerito profile of the clear proof (default `fast`). `--proof-out P` writes the
//! proof bytes to `P` and the statement (mode, public header, edit, `nu`, digest) as JSON to
//! `P.json` (or `--statement-out S`); `verify-edit P P.json edited.jpg --mode zk` verifies the
//! edit proof without the original (use `verify-provenance` to also verify C2PA provenance).
//! `--csv` prints one machine-readable line `csv,<fields>` after the report (see the header
//! line `csv-header,...`).
//!
//! `--no-prove` stops after setup and witness generation (for sizes that do not fit in
//! memory). `--serial` runs setup and witness generation on one thread (the proof keeps all
//! threads); `--no-overlap` keeps all threads but runs setup and the file witness sequentially.
//! `--setup-only` builds the prover's circuit and exits; `--verifier-setup` builds the circuit
//! the way `verify-edit` does (verifier-only) and exits. Both print the setup time.
//!
//! `EDIT_PROF=1` (or `CROP_PROF=1`; `=2` adds per-thread CPU deltas) enables per-phase
//! timers and stamps the prover's trace lines with wall/CPU time, busy threads, kernel time,
//! resident set and minor-fault counts, samples RSS every 2 ms, and prints the >= 16 MiB
//! allocations live at the peak resident set (`support/prof.rs`). Default stdout and stderr
//! are unchanged when unset.

use std::collections::HashSet;
use std::time::Instant;

use sha2::{Digest, Sha256};

use verbatim_jpeg::circuit::JpegCircuit;
use verbatim_jpeg::layout::{parse_boxes, parse_exclusions};
use verbatim_jpeg::util::timed;
use verbatim_jpeg::{
    CropRect, Edit, EditProof, EditPublic, EditStatement, OutputQuant, ProofMode, PublicHeader, ResizeFilter,
    StatementFile, ToneMap, Witness, parse_rect_list, peak_rss_kib,
};

#[path = "support/prof.rs"]
mod prof;

#[global_allocator]
static ALLOC: prof::Tracking = prof::Tracking;

const USAGE: &str = "usage: prove-edit <file.jpg> [--exclude start:len,...] [--covered-len N] [--boxes start:len,...] [--crop x,y,w,h] [--rotate 90|180|270] [--grayscale] [--redact x,y,w,h[;...]] [--resize 2|4|8] [--filter box|halfscale|scaled] [--quality Q] [--requantize Q] [--tone SPEC] [--out f] [--nu N] [--repeat N] [--zk | --profile fast|secure_zk] [--proof-out P] [--statement-out S] [--csv] [--check-only] [--no-prove] [--serial] [--no-overlap] [--setup-only] [--verifier-setup]";

const CSV_HEADER: &str = "mode,file,width,height,mcus,threads,nu,dense_m,useful_bits,dense_words,free_words,mask_bits,ext_words,lanes,public_words,setup_s,witgen_s,prove_s,verify_s,proof_bytes,peak_rss_kib";

fn fail(msg: String) -> ! {
    eprintln!("prove-edit: {msg}");
    std::process::exit(1);
}

fn main() {
    let pool_threads = flock_core::init_prover_thread_pool();
    prof::enable_default_traces();
    if (prof::enabled() || std::env::var_os("VERBATIM_TRACE").is_some())
        && let Some(n) = pool_threads {
            eprintln!("rayon pool: {n} workers, {} MiB stacks", flock_core::PROVER_STACK_BYTES >> 20);
        }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut path: Option<String> = None;
    let mut exclude_arg = String::new();
    let mut boxes_arg = String::new();
    let mut covered_len_arg: Option<String> = None;
    let mut crop_arg: Option<String> = None;
    let mut rotate_arg: Option<String> = None;
    let mut redact_arg: Option<String> = None;
    let mut resize_arg: Option<String> = None;
    let mut filter_arg: Option<String> = None;
    let mut quality_arg: Option<String> = None;
    let mut requant_arg: Option<String> = None;
    let mut tone_arg: Option<String> = None;
    let mut out_arg: Option<String> = None;
    let mut nu_arg: Option<String> = None;
    let mut repeat_arg: Option<String> = None;
    let mut proof_out: Option<String> = None;
    let mut statement_out: Option<String> = None;
    let mut profile_arg: Option<String> = None;
    let mut grayscale = false;
    let mut zk = false;
    let mut csv = false;
    let mut check_only = false;
    let mut no_prove = false;
    let mut serial = false;
    let mut no_overlap = false;
    let mut setup_only = false;
    let mut verifier_setup = false;

    let mut i = 0;
    let value = |i: &mut usize, name: &str| -> String {
        *i += 1;
        args.get(*i).cloned().unwrap_or_else(|| fail(format!("{name} needs a value")))
    };
    while i < args.len() {
        match args[i].as_str() {
            "--exclude" => exclude_arg = value(&mut i, "--exclude"),
            "--boxes" => boxes_arg = value(&mut i, "--boxes"),
            "--covered-len" => covered_len_arg = Some(value(&mut i, "--covered-len")),
            "--crop" => crop_arg = Some(value(&mut i, "--crop")),
            "--rotate" => rotate_arg = Some(value(&mut i, "--rotate")),
            "--redact" => redact_arg = Some(value(&mut i, "--redact")),
            "--resize" => resize_arg = Some(value(&mut i, "--resize")),
            "--filter" => filter_arg = Some(value(&mut i, "--filter")),
            "--quality" => quality_arg = Some(value(&mut i, "--quality")),
            "--requantize" => requant_arg = Some(value(&mut i, "--requantize")),
            "--tone" => tone_arg = Some(value(&mut i, "--tone")),
            "--out" => out_arg = Some(value(&mut i, "--out")),
            "--nu" => nu_arg = Some(value(&mut i, "--nu")),
            "--repeat" => repeat_arg = Some(value(&mut i, "--repeat")),
            "--proof-out" => proof_out = Some(value(&mut i, "--proof-out")),
            "--statement-out" => statement_out = Some(value(&mut i, "--statement-out")),
            "--profile" => profile_arg = Some(value(&mut i, "--profile")),
            "--grayscale" => grayscale = true,
            "--zk" => zk = true,
            "--csv" => csv = true,
            "--check-only" => check_only = true,
            "--no-prove" => no_prove = true,
            "--serial" => serial = true,
            "--no-overlap" => no_overlap = true,
            "--setup-only" => setup_only = true,
            "--verifier-setup" => verifier_setup = true,
            "--help" | "-h" => {
                println!("{USAGE}");
                return;
            }
            s if s.starts_with("--") => fail(format!("unknown flag {s}\n{USAGE}")),
            s => {
                if path.is_some() {
                    fail(format!("unexpected positional argument {s}\n{USAGE}"));
                }
                path = Some(s.to_string());
            }
        }
        i += 1;
    }

    let path = path.unwrap_or_else(|| fail(USAGE.into()));
    let exclusions = parse_exclusions(&exclude_arg).unwrap_or_else(|e| fail(e));
    let boxes = parse_boxes(&boxes_arg).unwrap_or_else(|e| fail(e));
    let crop = crop_arg.map(|s| CropRect::parse(&s).unwrap_or_else(|e| fail(e)));
    let rotate = rotate_arg.map(|s| s.parse::<u16>().unwrap_or_else(|_| fail(format!("bad --rotate {s}"))));
    let redact = match redact_arg {
        Some(s) => parse_rect_list(&s).unwrap_or_else(|e| fail(e)),
        None => Vec::new(),
    };
    let resize = resize_arg.map(|s| s.parse::<usize>().unwrap_or_else(|_| fail(format!("bad --resize {s}"))));
    let resize_filter = match (&filter_arg, resize) {
        (Some(_), None) => fail("--filter requires --resize".into()),
        (Some(f), Some(n)) => ResizeFilter::parse(f).unwrap_or_else(|e| fail(e)).for_factor(n),
        (None, _) => ResizeFilter::Box,
    };
    let tone = tone_arg.map(|s| ToneMap::parse(&s).unwrap_or_else(|e| fail(e)));
    let quant = match (&quality_arg, &requant_arg, resize) {
        (Some(_), Some(_), _) => fail("--quality (with --resize) and --requantize exclude each other".into()),
        (Some(_), None, None) if tone.is_none() => {
            fail("--quality needs --resize; use --requantize Q to re-encode without downscaling".into())
        }
        (Some(q), None, _) => Some(OutputQuant::parse(q).unwrap_or_else(|e| fail(e))),
        (None, Some(_), Some(_)) => fail("--requantize is the edit without downscaling; use --resize 2 --quality Q".into()),
        (None, Some(q), None) => Some(OutputQuant::parse(q).unwrap_or_else(|e| fail(e))),
        (None, None, _) => None,
    };
    if crop.is_none() && rotate.is_none() && !grayscale && redact.is_empty() && resize.is_none() && quant.is_none() && tone.is_none() {
        if check_only {
            grayscale = true;
        } else {
            fail(format!("specify at least one of --crop, --rotate, --grayscale, --redact, or --resize\n{USAGE}"));
        }
    }
    let mode = match (zk, profile_arg.as_deref()) {
        (true, Some(_)) => fail("--zk fixes the profile (SecureZk); drop --profile".into()),
        (true, None) => ProofMode::ZeroKnowledge,
        (false, None) => ProofMode::default(),
        (false, Some(p)) => match ProofMode::parse(p).unwrap_or_else(|e| fail(e)) {
            ProofMode::ZeroKnowledge => fail("use --zk for the zero-knowledge mode".into()),
            m => m,
        },
    };
    let edit = Edit { rotate, resize, resize_filter, quant, tone, ..Edit::compose(crop, grayscale, redact) };
    let out = out_arg.unwrap_or_else(|| {
        let suffix = match (edit.crop.is_some(), edit.grayscale, !edit.redact.is_empty(), edit.resize.is_some()) {
            _ if edit.rotate.is_some() => "rotate",
            (c, _, _, r) if edit.tone.is_some() => match (c, r) {
                (false, false) => "tone",
                (true, false) => "crop-tone",
                (false, true) => "resize-halfscale-tone",
                (true, true) => "crop-resize-halfscale-tone",
            },
            _ if edit.resize.is_none() && edit.quant.is_some() => "requant",
            (true, false, false, false) => "crop",
            (false, true, false, false) => "gray",
            (false, false, true, false) => "redact",
            (false, false, false, true) if edit.resize_filter.is_idct_scaled() => "resize-halfscale",
            (false, false, false, true) => "resize",
            (true, false, false, true) if edit.resize_filter.is_idct_scaled() => "crop-resize-halfscale",
            (true, false, false, true) => "crop-resize",
            _ => "edit",
        };
        match (edit.resize_filter.is_scaled(), edit.resize) {
            (true, Some(f)) => format!("{path}.{}.jpg", suffix.replace("halfscale", &format!("scaled{f}"))),
            _ => format!("{path}.{suffix}.jpg"),
        }
    });
    let nu = nu_arg.map(|s| s.parse::<usize>().unwrap_or_else(|_| fail(format!("bad --nu {s}"))));
    let repeat = match repeat_arg {
        Some(s) => match s.parse::<usize>() {
            Ok(n) if n >= 1 => n,
            _ => fail(format!("bad --repeat {s} (expected integer >= 1)")),
        },
        None => 1,
    };
    flock_core::set_keep_witness_pool(repeat > 1);
    let file = std::fs::read(&path).unwrap_or_else(|e| fail(format!("read {path}: {e}")));
    let covered_len = covered_len_arg.map(|s| {
        s.parse::<usize>()
            .unwrap_or_else(|_| fail(format!("bad --covered-len {s}")))
    });

    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(flock_core::PROVER_STACK_BYTES)
        .build()
        .unwrap();
    let pre = |f: &mut (dyn FnMut() + Send)| if serial { one.install(f) } else { f() };

    let t = Instant::now();
    let header = PublicHeader::from_file_boxes(&file, &exclusions, covered_len, &boxes)
        .unwrap_or_else(|e| fail(e));
    let mut stmt = EditStatement { header, edit, nu };
    let (params, layout) = stmt.prepare(mode).unwrap_or_else(|e| fail(e));
    let header_s = t.elapsed().as_secs_f64();
    if setup_only || verifier_setup {
        let t_c = Instant::now();
        let circuit = if verifier_setup {
            JpegCircuit::try_for_verifier(layout, nu, mode)
        } else {
            JpegCircuit::try_with_mode(layout, nu, mode)
        }
        .unwrap_or_else(|e| fail(e));
        println!(
            "setup ({}): {:.3} s (header {header_s:.3} s), nu {}, circuit digest {}",
            if verifier_setup { "verifier" } else { "prover" },
            t_c.elapsed().as_secs_f64(),
            circuit.nu,
            circuit.circuit_digest().iter().map(|b| format!("{b:02x}")).collect::<String>()
        );
        return;
    }
    if check_only {
        let (min_nu, max_nu) = verbatim_jpeg::nu_bounds(&layout, mode).unwrap_or_else(|e| fail(e));
        let planned = verbatim_jpeg::plan_circuit(&layout, nu, mode).unwrap_or_else(|e| fail(e));
        let check_s = t.elapsed().as_secs_f64();
        let hashed_bytes = layout.coverage.hashed_bytes(&file);
        let sampling = match layout.components.len() {
            6 => "4:2:0",
            4 => "4:2:2",
            _ => "4:4:4",
        };
        println!("verdict: accepted");
        println!("file: {path}");
        println!("mode: {}", mode.name());
        println!("edit: {}", stmt.edit.describe());
        println!(
            "image: {}x{} {sampling}, {} MCUs ({}x{})",
            params.width,
            params.height,
            layout.mcu_count(),
            layout.mcu_cols,
            layout.mcu_rows
        );
        println!(
            "sizes: file {} B, covered_prefix {} B, hashed {} B ({} exclusions), ECS {} B, destuffed {} B, unproved_after_prefix {} B",
            stmt.header.file_len,
            stmt.header.covered_end(),
            layout.hashed_len(),
            stmt.header.exclusions.len(),
            layout.ecs_h.len(),
            layout.n_destuffed,
            stmt.header.file_len - stmt.header.covered_end()
        );
        println!("nu_bounds: {min_nu}..={max_nu} (header {header_s:.3} s, plan {check_s:.3} s)");
        match planned.zk_sites_upper {
            Some(sites) => println!(
                "planned: nu {}, m_bool {}, dense_words {}, dense_m {} (profile {}: registered, zk_sites <= {sites}/{})",
                planned.nu,
                planned.m_bool,
                planned.dense_words,
                planned.dense_m,
                planned.profile.as_str(),
                flock_core::zk::ZK_MAX_CHALLENGE_SITES,
            ),
            None => println!(
                "planned: nu {}, m_bool {}, dense_words {}, dense_m {} (profile {}: registered)",
                planned.nu,
                planned.m_bool,
                planned.dense_words,
                planned.dense_m,
                planned.profile.as_str(),
            ),
        }
        println!("constraints: {} ({:.3e})", planned.constraints, planned.constraints as f64);
        if layout.chains.is_empty() {
            let digest: [u8; 32] = Sha256::digest(&hashed_bytes).into();
            println!(
                "digest: {}",
                digest.iter().map(|b| format!("{b:02x}")).collect::<String>()
            );
        } else {
            println!("boxes: {}", layout.chains.len());
            for (bi, c) in layout.chains.iter().enumerate() {
                let bd: [u8; 32] =
                    Sha256::digest(&hashed_bytes[c.cov_byte_offset..c.cov_byte_offset + c.hashed_len]).into();
                println!(
                    "box_digest[{bi}] ({}:{}): {}",
                    c.file_range.start,
                    c.file_range.len(),
                    bd.iter().map(|b| format!("{b:02x}")).collect::<String>()
                );
            }
        }
        return;
    }
    let setup = || timed(|| JpegCircuit::try_with_mode(layout.clone(), nu, mode).unwrap_or_else(|e| fail(e)));
    let witness = || timed(|| Witness::new(&file, &layout).unwrap_or_else(|e| fail(e)));
    let ((mut circuit, setup_s), (wit, witness_s)) = if serial {
        one.install(|| (setup(), witness()))
    } else if no_overlap {
        (setup(), witness())
    } else {
        rayon::join(setup, witness)
    };
    drop((file, layout));
    stmt.nu = Some(circuit.nu);
    let setup_s = setup_s + header_s;
    let overlap_s = t.elapsed().as_secs_f64();
    let trace_or_prof = prof::enabled() || std::env::var_os("VERBATIM_TRACE").is_some();
    let rss_setup = if trace_or_prof { prof::resident_mib() } else { 0 };
    let r = circuit.report();

    let t = Instant::now();
    let mut w = None;
    pre(&mut || w = Some(circuit.run(&wit)));
    let w = w.unwrap();
    let online_s = t.elapsed().as_secs_f64();
    let t_pub = Instant::now();
    let public = EditPublic { digest: wit.digest, blocks: wit.published_blocks(&circuit.layout) };
    let pub_blocks_s = t_pub.elapsed().as_secs_f64();
    let box_digests = wit.box_digests.clone();
    let tokens = wit.tokens;
    drop(wit);
    let rss_online = if trace_or_prof { prof::resident_mib() } else { 0 };

    if no_prove {
        let plan = &circuit.layout.plan;
        println!("edit: {}", stmt.edit.describe());
        println!("mode: {}", mode.name());
        println!(
            "image: {}x{}, {} MCUs, {} hashed bytes, {} destuffed bytes",
            params.width,
            params.height,
            circuit.layout.mcu_count(),
            circuit.layout.hashed_len(),
            circuit.layout.n_destuffed
        );
        println!(
            "published: {} MCUs, {} blocks (output: {} blocks, {} redacted)",
            plan.published_mcus,
            plan.published.len(),
            plan.output_slots.len(),
            plan.redacted_block_count()
        );
        println!(
            "nu: {}, m_bool: {}, bus ports: {}, public words: {}, public header bytes: {}",
            r.nu,
            r.m_bool,
            r.bus_ports,
            r.public_words,
            stmt.header.public_bytes().len()
        );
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
            "committed bits: {} useful ({:.3e}), dense stack {} words -> 2^{} committed",
            r.useful_bits(),
            r.useful_bits() as f64,
            r.dense_words,
            r.dense_m
        );
        if circuit.is_zk() {
            println!(
                "zero-knowledge additions: mask table {} bits, free region {} words ({} bits), level-0 extension {} words over {} lanes",
                r.mask_bits,
                r.free_words,
                128 * r.free_words,
                r.ext_words,
                r.lanes
            );
        }
        println!("constraints: {} ({:.3e})", r.constraints(), r.constraints() as f64);
        println!("setup: {setup_s:.3} s");
        println!(
            "witness generation: {:.3} s (file witness {witness_s:.3} s, online phase {online_s:.3} s)",
            witness_s + online_s
        );
        println!(
            "setup with the file witness beside it: {overlap_s:.3} s wall; with the online phase {:.3} s",
            overlap_s + online_s
        );
        println!("peak RSS: {} KiB", peak_rss_kib().unwrap_or(0));
        if box_digests.is_empty() {
            println!(
                "digest: {}",
                public.digest.iter().map(|b| format!("{b:02x}")).collect::<String>()
            );
        } else {
            for (bi, bd) in box_digests.iter().enumerate() {
                println!(
                    "box_digest[{bi}]: {}",
                    bd.iter().map(|b| format!("{b:02x}")).collect::<String>()
                );
            }
        }
        return;
    }

    let t_rel = Instant::now();
    circuit.release_setup_buffers();
    let release_s = t_rel.elapsed().as_secs_f64();
    let (rss_before_prove, thp_before_prove) = if trace_or_prof {
        (prof::resident_mib(), prof::anon_huge_mib())
    } else {
        (0, 0)
    };
    let t_seg = Instant::now();
    let segment = if circuit.layout.chains.is_empty() {
        circuit
            .public_segment(&public.digest, &public.blocks)
            .unwrap_or_else(|e| fail(e))
    } else {
        circuit
            .public_segment_boxes(&box_digests, &public.blocks)
            .unwrap_or_else(|e| fail(e))
    };
    let pub_seg_s = t_seg.elapsed().as_secs_f64();
    if trace_or_prof {
        eprintln!(
            "  [prove_edit] pre-prove phases: header {header_s:.3} s, setup+witness wall {overlap_s:.3} s (setup {setup_s:.3} s, file witness {witness_s:.3} s), online {online_s:.3} s, published_blocks {pub_blocks_s:.3} s, release_setup {release_s:.3} s, public_segment {pub_seg_s:.3} s"
        );
        eprintln!(
            "  [prove_edit] resident set before the proof: {rss_setup} MiB after setup and the file witness, {rss_online} MiB after the online phase, {rss_before_prove} MiB after release_setup_buffers (AnonHugePages {thp_before_prove} MiB)"
        );
    }

    let mut w_opt = Some(w);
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
            "  [prove_edit] serialize proof ({} B): {:7.2} ms",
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
    let mut zk_hashes: HashSet<[u8; 32]> = if circuit.is_zk() && repeat > 1 {
        let mut s = HashSet::with_capacity(repeat);
        s.insert(Sha256::digest(&proof_bytes).into());
        s
    } else {
        HashSet::new()
    };
    for rep_idx in 1..repeat {
        let w_ref = w_opt.as_ref().unwrap();
        let profile = if prof_warm && rep_idx + 1 == repeat { prof::start() } else { None };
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
                "  [prove_edit] serialize proof ({} B): {:7.2} ms",
                again_bytes.len(),
                t_ser.elapsed().as_secs_f64() * 1e3
            );
        }
        if let Some(p) = profile {
            p.mark("prove ends");
            p.finish();
        }
        // Clear proofs are deterministic; zero-knowledge proofs draw fresh randomness and must
        // differ across repeats.
        if circuit.is_zk() {
            assert!(again_bytes != proof_bytes, "two zero-knowledge proofs are identical");
            let h: [u8; 32] = Sha256::digest(&again_bytes).into();
            assert!(zk_hashes.insert(h), "two zero-knowledge proofs are identical");
        } else {
            assert!(again_bytes == proof_bytes, "a repeated proof differs from the first");
        }
    }
    drop(w_opt);

    // The verifier: decode the proof bytes, check them against the freshly built circuit, then
    // check the published file.
    let t = Instant::now();
    let ok = EditProof::from_bytes(mode, &proof_bytes).and_then(|p| {
        let seg = if circuit.layout.chains.is_empty() {
            circuit.public_segment(&public.digest, &public.blocks)?
        } else {
            circuit.public_segment_boxes(&box_digests, &public.blocks)?
        };
        match (&p, circuit.is_zk()) {
            (EditProof::Clear(cp), false) => circuit.verify_segment(&seg, cp).map_err(|e| format!("proof rejected: {e:?}")),
            (EditProof::Zk(b), true) => circuit.verify_segment_zk(&seg, b).map_err(|e| format!("proof rejected: {e:?}")),
            _ => Err("the proof's mode is not the circuit's".into()),
        }
    });
    let verify_s = t.elapsed().as_secs_f64();
    let plan = &circuit.layout.plan;
    let edited = plan.write_jpeg(&params, &public.blocks).unwrap_or_else(|e| fail(e));
    std::fs::write(&out, &edited).unwrap_or_else(|e| fail(format!("write {out}: {e}")));
    let file_ok = plan.check_file(&edited, &params, &public.blocks);
    if let Some(p) = &proof_out {
        std::fs::write(p, &proof_bytes).unwrap_or_else(|e| fail(format!("write {p}: {e}")));
        let s = statement_out.clone().unwrap_or_else(|| format!("{p}.json"));
        let sf = if circuit.layout.chains.is_empty() {
            StatementFile::new(mode, &stmt, &public.digest)
        } else {
            StatementFile::new_boxes(mode, &stmt, &box_digests)
        };
        std::fs::write(&s, sf.to_json()).unwrap_or_else(|e| fail(format!("write {s}: {e}")));
    }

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
        stmt.header.covered_end() - stmt.header.eoi - 2
    );
    println!("public header bytes: {}", stmt.header.public_bytes().len());
    let (out_w, out_h) = plan.resize.as_ref().map_or_else(
        || if matches!(plan.edit.rotate, Some(90 | 270)) { (plan.region.h, plan.region.w) } else { (plan.region.w, plan.region.h) },
        |r| (r.out_w, r.out_h),
    );
    println!(
        "edit: {} (published: {} MCUs, {} blocks; output: {}x{}, {} blocks, {} redacted)",
        stmt.edit.describe(),
        plan.published_mcus,
        plan.public_blocks(),
        out_w,
        out_h,
        plan.output_slots.len(),
        plan.redacted_block_count()
    );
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
    if circuit.is_zk() {
        println!(
            "zero-knowledge additions: mask table {} bits, free region {} words ({} bits), level-0 extension {} words over {} lanes",
            r.mask_bits,
            r.free_words,
            128 * r.free_words,
            r.ext_words,
            r.lanes
        );
    }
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
        println!(
            "prove warm: {:.3} s (best of {}: {})",
            warm_s.iter().cloned().fold(f64::MAX, f64::min),
            warm_s.len(),
            list.join(" ")
        );
    }
    println!("verify: {verify_s:.3} s ({})", if ok.is_ok() { "accepted" } else { "REJECTED" });
    println!("proof bytes: {}", proof_bytes.len());
    let rss = peak_rss_kib().unwrap_or(0);
    println!("peak RSS: {rss} KiB");
    if box_digests.is_empty() {
        println!(
            "digest: {}",
            public.digest.iter().map(|b| format!("{b:02x}")).collect::<String>()
        );
    } else {
        for (bi, bd) in box_digests.iter().enumerate() {
            println!(
                "box_digest[{bi}]: {}",
                bd.iter().map(|b| format!("{b:02x}")).collect::<String>()
            );
        }
    }
    println!(
        "edited file: {out} ({} B, {})",
        edited.len(),
        if file_ok.is_ok() { "decodes to the expected edited blocks" } else { "CHECK FAILED" }
    );
    if let Some(p) = &proof_out {
        println!("proof: {p} ({} B), statement: {}", proof_bytes.len(), statement_out.clone().unwrap_or_else(|| format!("{p}.json")));
    }
    if csv {
        println!("csv-header,{CSV_HEADER}");
        println!(
            "csv,{},{path},{},{},{},{},{},{},{},{},{},{},{},{},{},{setup_s:.4},{:.4},{prove_s:.4},{verify_s:.4},{},{rss}",
            mode.name(),
            params.width,
            params.height,
            lay.mcu_count(),
            rayon::current_num_threads(),
            r.nu,
            r.dense_m,
            r.useful_bits(),
            r.dense_words,
            r.free_words,
            r.mask_bits,
            r.ext_words,
            r.lanes,
            r.public_words,
            witness_s + online_s,
            proof_bytes.len(),
        );
    }
    if let Err(e) = ok {
        fail(format!("verification failed: {e}"));
    }
    if let Err(e) = file_ok {
        fail(format!("edited file check failed: {e}"));
    }
}
