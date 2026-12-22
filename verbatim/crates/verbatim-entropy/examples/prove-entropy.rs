//! `prove-entropy [--nu N] <file.jpg>`: prove that private coefficients entropy-encode to the
//! file's public destuffed stream, verify, and print sizes and timings. `--nu` overrides the
//! planned row capacity `2^nu` of every slot.

use std::time::Instant;

use circuits_entropy::witness::from_jpeg;
use verbatim_entropy::{EntropyCircuit, assemble, peak_rss_kib};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let nu = args.iter().position(|a| a == "--nu").map(|i| args[i + 1].parse::<usize>().expect("--nu N"));
    let path = args
        .iter()
        .enumerate()
        .find(|&(i, a)| !a.starts_with("--") && (i == 0 || args[i - 1] != "--nu"))
        .map(|(_, a)| a.clone())
        .expect("usage: prove-entropy [--nu N] <file.jpg>");
    let bytes = std::fs::read(&path).expect("read file");
    let parsed = jpeg_ref::parse::parse_jpeg(&bytes).expect("parse");

    let t = Instant::now();
    let fw = from_jpeg(&bytes).expect("witness");
    let parse_s = t.elapsed().as_secs_f64();

    let t = Instant::now();
    let st = assemble::statement(&fw);
    let gates = verbatim_entropy::gates::Gates::new(&st.components);
    let circuit = EntropyCircuit::with_layout(st, gates, nu);
    let setup_s = t.elapsed().as_secs_f64();
    let r = circuit.report();

    let t = Instant::now();
    let a = match assemble::assignment(&circuit, &fw) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("assignment failed: {e}");
            std::process::exit(1);
        }
    };
    let witness = circuit.run(&a);
    let witgen_s = t.elapsed().as_secs_f64() + parse_s;

    let public = circuit.public_segment(&a.stream);
    let t = Instant::now();
    let proof = circuit.prove_witness(&witness, &public);
    let prove_s = t.elapsed().as_secs_f64();
    drop(witness);

    let t = Instant::now();
    let ok = circuit.verify(&a.stream, &proof);
    let verify_s = t.elapsed().as_secs_f64();

    println!("file: {path}");
    println!("image: {}x{} ({}, {} blocks/MCU)", parsed.sof.width, parsed.sof.height,
        if fw.public.components.len() == 6 { "4:2:0" } else { "4:2:2" }, fw.public.components.len());
    println!("MCUs: {}", fw.public.mcu_count);
    println!("tokens: {} (+{} padding token)", fw.ref_tokens, !fw.o_final.is_multiple_of(8) as usize);
    println!("stream bits: {} ({} bytes, {} words)", 8 * fw.public.n_bytes, fw.public.n_bytes, circuit.counts.words);
    println!("nu: {} (row capacity {}), m_bool: {}, bus ports: {}", r.nu, 1usize << r.nu, r.m_bool, r.bus_ports);
    println!("rows per table:");
    for row in &r.rows {
        println!(
            "  {:<13} rows {:>7}  slots {:>3}  useful bits/row {:>7}  k_log {:>2}  constraints/row {:>6}",
            row.kind.name(), row.rows, row.slots, row.useful_bits, row.k_log, row.constraints
        );
    }
    println!("token ports: {}, stream ports: {}", circuit.counts.token_slots, 128 * circuit.counts.words);
    println!("committed bits: {} useful ({:.3e}), dense stack {} words -> 2^{} committed",
        r.useful_bits(), r.useful_bits() as f64, r.dense_words, r.dense_m);
    println!("constraints (ANDs + assertions): {}", r.constraints());
    let b = circuit.breakdown();
    let per = |x: usize| x as f64 / fw.public.mcu_count as f64;
    println!("committed bits per MCU by cause (total {:.0}):", per(b.total()));
    for (name, x) in [("mcu rows", b.mcu), ("stream rows", b.stream), ("tail row", b.tail)] {
        println!("  {name:<28} {:>10.0}", per(x));
    }
    println!("  {:<28} {:>10.0}", "power-of-two rounding", per((1usize << r.dense_m) - 128 * r.dense_words));
    let (rs, pd) = circuit.opening_claims(&proof);
    println!("opening claims: {rs} ring-switched, {pd} packed-direct");
    println!("setup: {setup_s:.3} s");
    println!("witness generation: {witgen_s:.3} s");
    println!("prove: {prove_s:.3} s");
    println!("verify: {verify_s:.3} s ({})", if ok.is_ok() { "accepted" } else { "REJECTED" });
    println!("proof bytes: {}", proof.serialized_size());
    println!("peak RSS: {} KiB", peak_rss_kib().unwrap_or(0));
    if let Err(e) = ok {
        eprintln!("verification failed: {e:?}");
        std::process::exit(1);
    }
}
