//! `gate-bench <file.jpg> [--threads 1,16] [--repeat R]`
//!
//! Compiles and lowers the 2x downscale gates of `file.jpg` (pixel, encode, encode-edge,
//! with the file's quantization tables) outside the process-wide gate cache, `R` times per
//! thread count, and prints the wall time of each gate with its stages (author, supports,
//! validate, stats, layout, lower, r1cs, csc). Repeats after the first run on warm allocator
//! memory, so they isolate the compile work from first-touch page faults.

use std::time::Instant;

use circuits_pixel::resize as rz;
use flock_core::setup_prof;
use verbatim_entropy::gates::GateSpec;
use verbatim_jpeg::{Edit, EditStatement, ProofMode, PublicHeader};

fn fail(msg: String) -> ! {
    eprintln!("gate-bench: {msg}");
    std::process::exit(1);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut path = None;
    let mut threads = vec![1usize, 16];
    let mut repeat = 3usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                i += 1;
                threads = args[i].split(',').map(|s| s.parse().unwrap_or_else(|_| fail(format!("bad --threads {s}")))).collect();
            }
            "--repeat" => {
                i += 1;
                repeat = args[i].parse().unwrap_or_else(|_| fail("bad --repeat".into()));
            }
            s => path = Some(s.to_string()),
        }
        i += 1;
    }
    let path = path.unwrap_or_else(|| fail("usage: gate-bench <file.jpg> [--threads 1,16] [--repeat R]".into()));
    let file = std::fs::read(&path).unwrap_or_else(|e| fail(format!("read {path}: {e}")));
    let header = PublicHeader::from_file_boxes(&file, &[], None, &[]).unwrap_or_else(|e| fail(e));
    let edit = Edit { resize: Some(2), ..Edit::compose(None, false, Vec::new()) };
    let stmt = EditStatement { header, edit, nu: None };
    let (_, layout) = stmt.prepare(ProofMode::ZeroKnowledge).unwrap_or_else(|e| fail(e));
    let tables = layout.plan.resize.as_ref().unwrap_or_else(|| fail("no downscale plan".into())).tables;

    type Build = Box<dyn Fn() -> rz::WordCircuit + Sync>;
    let gates: Vec<(&str, Build)> = vec![
        ("jpeg.pixel", Box::new(rz::pixel_gate)),
        ("jpeg.fdct_y", Box::new(move || rz::fdct_quant_y_gate(&tables[0], false))),
        ("jpeg.fdct_y_edge", Box::new(move || rz::fdct_quant_y_gate(&tables[0], true))),
        ("jpeg.fdct_c", Box::new(move || rz::fdct_quant_c_gate(&tables[1], false))),
        ("jpeg.fdct_c_edge", Box::new(move || rz::fdct_quant_c_gate(&tables[1], true))),
    ];
    for &t in &threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .stack_size(flock_core::PROVER_STACK_BYTES)
            .build()
            .unwrap();
        pool.install(|| {
            for rep in 0..repeat {
                for (name, build) in &gates {
                    let _ = setup_prof::take();
                    let t0 = Instant::now();
                    let wc = setup_prof::stage("build", build);
                    let outs: Vec<&str> = wc.outputs.iter().map(String::as_str).collect();
                    let spec = GateSpec::from_circuit(name, wc.circuit, &outs);
                    let gate = setup_prof::stage("gate", || spec.gate_unwarmed(0));
                    setup_prof::stage("csc", || {
                        let _ = gate.r1cs().csc_lincheck_circuit();
                    });
                    let total = t0.elapsed().as_secs_f64();
                    drop((gate, spec));
                    println!(
                        "T={t} rep {rep} {name}: {:.1} ms ({})",
                        total * 1e3,
                        setup_prof::take_formatted()
                    );
                }
            }
        });
    }
}
