//! `entropy-witgen <file.jpg>`: setup and witness generation of the entropy-only proof of
//! `verbatim-entropy` (public stream, serial pipeline), without proving. The reference point
//! for the parallel witness generation of `prove-crop`.

use std::time::Instant;

use circuits_entropy::witness::from_jpeg;
use verbatim_entropy::{EntropyCircuit, assemble};

fn main() {
    let path = std::env::args().nth(1).expect("usage: entropy-witgen <file.jpg>");
    let bytes = std::fs::read(&path).expect("read file");
    let t = Instant::now();
    let fw = from_jpeg(&bytes).expect("witness");
    let parse_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let circuit = EntropyCircuit::new(assemble::statement(&fw));
    let setup_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let a = match assemble::assignment(&circuit, &fw) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("assignment failed: {e}");
            std::process::exit(1);
        }
    };
    let assign_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let w = circuit.run(&a);
    let run_s = t.elapsed().as_secs_f64();
    drop(w);
    println!("setup: {setup_s:.3} s");
    println!(
        "witness generation: {:.3} s (file witness {parse_s:.3} s, assignment {assign_s:.3} s, online phase {run_s:.3} s)",
        parse_s + assign_s + run_s
    );
    println!("peak RSS: {} KiB", verbatim_jpeg::peak_rss_kib().unwrap_or(0));
}
