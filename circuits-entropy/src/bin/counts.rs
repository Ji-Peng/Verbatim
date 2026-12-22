//! Print exact constraint and witness-bit counts of every circuit.
//!
//! `cargo run --release --bin counts [--gate] [file.jpg ...]`
//! With `--gate`, also lower each circuit into a Flock `BooleanGate` (identity C, all inputs on
//! wired 128-bit words) to show that it is accepted by the backend. Files given on the command
//! line get whole-file totals.

use circuits_entropy::compact::{
    McuScanCircuit, McuScanSchema, TOK_BATCH, TokenBatchCircuit, TokenBatchSchema,
    max_emitted_tokens, token_batch_rows,
};
use circuits_entropy::eval::{Stats, lowered_size, stats, stats_rows};
use circuits_entropy::stream::{StreamCircuit, TailCircuit};
use circuits_entropy::stuffing::StuffCircuit;
use circuits_entropy::tables::ScanTables;
use circuits_entropy::token::{McuCircuit, McuSchema, WIN_BITS};
use flock_core::circuit::boolean::{BooleanCircuit, BooleanGate};

fn per_slot(c: &McuCircuit) -> (Vec<Stats>, Stats) {
    let circuit = c.compiled.circuit();
    let mut slots = vec![Stats::default(); 64];
    let mut glue = Stats::default();
    for (range, block, slot) in &c.tally.segments {
        if *block != 0 {
            continue;
        }
        let s = stats_rows(circuit, range.clone());
        if *slot == 64 { glue.add(&s) } else { slots[*slot].add(&s) }
    }
    // Inputs of the slot: sign, magnitude and window.
    slots[0].inputs += 1 + 11 + WIN_BITS;
    slots[0].values += 1 + 11 + WIN_BITS;
    for s in &mut slots[1..] {
        s.inputs += 1 + 10 + WIN_BITS;
        s.values += 1 + 10 + WIN_BITS;
    }
    (slots, glue)
}

fn line(name: &str, s: &Stats, lowered: Option<(usize, usize)>) {
    print!(
        "| {name} | {} | {} | {} | {} | {} | {} |",
        s.constraints(),
        s.ands,
        s.assertions,
        s.inputs,
        s.materialized,
        s.witness_bits()
    );
    match lowered {
        Some((rows, useful)) => println!(" {rows} | {useful} |"),
        None => println!(" | |"),
    }
}

fn gate(name: &str, circuit: &BooleanCircuit, outputs: &[&str]) {
    let inputs: Vec<&str> = circuit
        .schema()
        .iter()
        .filter(|c| c.role == flock_core::circuit::boolean::ColumnRole::Input)
        .map(|c| c.name.as_str())
        .collect();
    match BooleanGate::new(name, circuit, &inputs, outputs, 3) {
        Ok(_) => println!("gate {name}: accepted ({} input words, {} output words)", inputs.len(), outputs.len()),
        Err(e) => println!("gate {name}: REJECTED {e:?}"),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let want_gate = args.iter().any(|a| a == "--gate");
    let files: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();

    let one = McuCircuit::build(McuSchema::single_block(ScanTables::annex_k()));
    let (slots, glue) = per_slot(&one);
    println!("## Per slot (luminance block)\n");
    println!("| slot | constraints | ANDs | assertions | inputs | materialised | witness bits |");
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for k in [0usize, 1, 2, 8, 15, 16, 17, 32, 62, 63] {
        let s = &slots[k];
        println!(
            "| {k} | {} | {} | {} | {} | {} | {} |",
            s.constraints(),
            s.ands,
            s.assertions,
            s.inputs,
            s.materialized,
            s.witness_bits()
        );
    }
    let mut ac = Stats::default();
    for s in &slots[1..] {
        ac.add(s);
    }
    println!(
        "\nAC slots 1..63: {} constraints total, average {:.2} per AC slot, {:.2} witness bits per AC slot",
        ac.constraints(),
        ac.constraints() as f64 / 63.0,
        ac.witness_bits() as f64 / 63.0
    );
    println!("block glue (active gating of the AC part): {} constraints", glue.constraints());

    println!("\n## Circuits\n");
    println!("| circuit | constraints | ANDs | assertions | inputs | materialised | witness bits | lowered rows | committed bits (with alignment) |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    let blk = stats(one.compiled.circuit());
    line("block (1 Y block, MCU wrapper)", &blk, Some(lowered_size(one.compiled.circuit())));
    let chroma = McuCircuit::build(McuSchema::new(vec![1], ScanTables::annex_k()));
    line("block (1 Cb block, MCU wrapper)", &stats(chroma.compiled.circuit()), None);
    let m420 = McuCircuit::build(McuSchema::yuv420(ScanTables::annex_k()));
    let s420 = stats(m420.compiled.circuit());
    line("MCU 4:2:0", &s420, Some(lowered_size(m420.compiled.circuit())));
    let m422 = McuCircuit::build(McuSchema::yuv422(ScanTables::annex_k()));
    let s422 = stats(m422.compiled.circuit());
    line("MCU 4:2:2", &s422, Some(lowered_size(m422.compiled.circuit())));
    let scan420 = McuScanCircuit::build(McuScanSchema::yuv420());
    let s_scan420 = stats(scan420.compiled.circuit());
    line("McuScan 4:2:0 (compacted)", &s_scan420, Some(lowered_size(scan420.compiled.circuit())));
    let scan422 = McuScanCircuit::build(McuScanSchema::yuv422());
    let s_scan422 = stats(scan422.compiled.circuit());
    line("McuScan 4:2:2 (compacted)", &s_scan422, Some(lowered_size(scan422.compiled.circuit())));
    let tok_batch = TokenBatchCircuit::build(TokenBatchSchema::annex_k());
    let s_tok = stats(tok_batch.compiled.circuit());
    line(&format!("TokenBatch (compacted, {TOK_BATCH} tokens/row)"), &s_tok, Some(lowered_size(tok_batch.compiled.circuit())));
    let stream = StreamCircuit::build();
    let ss = stats(stream.compiled.circuit());
    line("stream instance (128 bits)", &ss, Some(lowered_size(stream.compiled.circuit())));
    let tail = TailCircuit::build();
    line("tail (once per file)", &stats(tail.compiled.circuit()), Some(lowered_size(tail.compiled.circuit())));
    let stuff = StuffCircuit::build();
    let st = stats(stuff.compiled.circuit());
    line("stuffing instance (64 bytes)", &st, Some(lowered_size(stuff.compiled.circuit())));
    println!(
        "\nstuffing per file byte: {:.2} constraints, {:.2} witness bits",
        st.constraints() as f64 / 64.0,
        st.witness_bits() as f64 / 64.0
    );
    println!(
        "stream per destuffed byte: {:.2} constraints, {:.2} witness bits",
        ss.constraints() as f64 / 16.0,
        ss.witness_bits() as f64 / 16.0
    );
    println!(
        "interactions: MCU 4:2:0 {}, stream {}, stuffing {}, tail {}",
        m420.compiled.circuit().interactions().len(),
        stream.compiled.circuit().interactions().len(),
        stuff.compiled.circuit().interactions().len(),
        tail.compiled.circuit().interactions().len()
    );

    if want_gate {
        gate("stream", stream.compiled.circuit(), &[]);
        gate("stuffing", stuff.compiled.circuit(), &["state_out"]);
        gate("tail", tail.compiled.circuit(), &[]);
        gate("mcu420", m420.compiled.circuit(), &["state_out", "dc_out"]);
        gate("mcu_scan420", scan420.compiled.circuit(), &["state_out", "dc_out"]);
        gate("token_batch", tok_batch.compiled.circuit(), &["state_out"]);
    }

    for f in files {
        let bytes = match std::fs::read(f) {
            Ok(b) => b,
            Err(e) => {
                println!("{f}: {e}");
                continue;
            }
        };
        let parsed = jpeg_ref::parse::parse_jpeg(&bytes).expect("parse");
        let decoded = jpeg_ref::entropy::decode_ecs(&bytes, &parsed).expect("decode");
        let mcus = parsed.sof.mcu_count;
        let n = decoded.destuffed.bytes.len();
        let raw = parsed.ecs_range.len();
        let is_420 = parsed.sof.blocks_per_mcu == 6;
        let s = if is_420 { &s420 } else { &s422 };
        let s_scan = if is_420 { &s_scan420 } else { &s_scan422 };
        let comps: Vec<usize> = if is_420 { vec![0, 0, 0, 0, 1, 2] } else { vec![0, 0, 1, 2] };
        let t_max = max_emitted_tokens(&comps, mcus, n);
        let t_batches = token_batch_rows(&comps, mcus, n);
        let words = 8 * n / 128 + 1;
        let stuff_inst = (parsed.ecs_range.end + 1) / 64 - parsed.ecs_range.start / 64 + 1;
        let tok = mcus * s.constraints();
        let strm = words * ss.constraints();
        let stf = stuff_inst * st.constraints();
        let total = tok + strm + stf;
        let compact_tok = mcus * s_scan.constraints() + t_batches * s_tok.constraints();
        let compact_total = compact_tok + strm + stf;
        println!(
            "\n{f}: {mcus} MCUs ({} blocks/MCU), N = {n} destuffed bytes, {raw} ECS bytes",
            parsed.sof.blocks_per_mcu
        );
        println!("  token side: {tok} constraints, {} witness bits", mcus * s.witness_bits());
        println!(
            "  compacted (T_max = {t_max}): {compact_tok} token-side constraints ({:.2}x cut), {compact_total} total entropy constraints",
            tok as f64 / compact_tok as f64
        );
        println!("  stream side: {words} instances, {strm} constraints, {} witness bits", words * ss.witness_bits());
        println!("  stuffing: {stuff_inst} instances, {stf} constraints, {} witness bits", stuff_inst * st.witness_bits());
        println!(
            "  total: {total} constraints ({:.0} per MCU), {} witness bits",
            total as f64 / mcus as f64,
            mcus * s.witness_bits() + words * ss.witness_bits() + stuff_inst * st.witness_bits()
        );
    }
}
