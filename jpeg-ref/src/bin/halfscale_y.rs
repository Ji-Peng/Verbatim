//! Dump `jpeg-ref`'s half-scale (`jpeg_idct_4x4`, `djpeg -scale 1/2`) luma plane of a baseline
//! sequential JPEG as raw row-major `u8` bytes (`ceil(width / 2) * ceil(height / 2)` bytes),
//! matching the binary format of `tools/halfscale_oracle.py` and enforcing the `[-2047, 2047]`
//! dequantized coefficient range check via [`jpeg_ref::resize::decode_halfscale_planes`].
//!
//! Usage: `halfscale-y <in.jpg> <out.y.bin>`

use std::env;
use std::fs;
use std::process;

use jpeg_ref::parse::parse_jpeg;
use jpeg_ref::resize::decode_halfscale_planes;

const USAGE: &str = "Usage: halfscale-y <in.jpg> <out.y.bin>";

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return;
    }
    let [in_path, out_path] = args.as_slice() else {
        eprintln!("{USAGE}");
        process::exit(2);
    };

    let data = fs::read(in_path).unwrap_or_else(|e| {
        eprintln!("halfscale-y: failed to read {in_path}: {e}");
        process::exit(1);
    });
    let parsed = parse_jpeg(&data).unwrap_or_else(|e| {
        eprintln!("halfscale-y: parse error in {in_path}: {e}");
        process::exit(1);
    });
    let planes = decode_halfscale_planes(&data).unwrap_or_else(|e| {
        eprintln!("halfscale-y: decode error in {in_path}: {e}");
        process::exit(1);
    });
    fs::write(out_path, &planes.y).unwrap_or_else(|e| {
        eprintln!("halfscale-y: failed to write {out_path}: {e}");
        process::exit(1);
    });

    println!(
        "{in_path}: {}x{} ({}) -> half-scale Y {}x{} ({} bytes) -> {out_path}",
        parsed.sof.width,
        parsed.sof.height,
        planes.sampling,
        planes.width,
        planes.height,
        planes.y.len(),
    );
}
