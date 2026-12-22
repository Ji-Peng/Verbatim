//! Native run of the crop statement: `crop-native FILE --exclude s:l,... --crop x,y,w,h
//! [--stmt-out PATH] [--out PATH] [--openvm-input PATH]`. Computes the covered-bytes digest (the value a C2PA
//! manifest signs), runs the guest logic natively, checks with jpeg-ref that the cropped file
//! decodes to exactly the source's crop blocks, and prints the digests.

use crop_core::{Hasher, Statement};
use sha2::Digest;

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

fn main() {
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
    let digest = crop_core::covered_digest::<Sha>(&file, &exclusions).expect("exclusions");
    let st = Statement { digest, exclusions, crop: [c[0], c[1], c[2], c[3]] };
    let t = std::time::Instant::now();
    let out = crop_core::crop::<Sha>(&file, &st).expect("statement holds");
    let el = t.elapsed();

    // Cross-check: the output decodes to the source's crop blocks.
    let src = jpeg_ref::parse::parse_jpeg(&file).unwrap();
    let dsrc = jpeg_ref::entropy::decode_ecs(&file, &src).unwrap();
    let pout = jpeg_ref::parse::parse_jpeg(&out).unwrap();
    let dout = jpeg_ref::entropy::decode_ecs(&out, &pout).unwrap();
    let nb = src.sof.blocks_per_mcu;
    let (mw, mh) = (8 * src.sof.components.iter().map(|c| c.h_sampling as usize).max().unwrap(), 8 * src.sof.components.iter().map(|c| c.v_sampling as usize).max().unwrap());
    let cols = (src.sof.width as usize).div_ceil(mw);
    let (x0, y0) = (c[0] as usize / mw, c[1] as usize / mh);
    let (w, h) = ((c[2] as usize).div_ceil(mw), (c[3] as usize).div_ceil(mh));
    let mut want = Vec::new();
    for my in y0..y0 + h {
        for mx in x0..x0 + w {
            want.extend_from_slice(&dsrc.blocks[(my * cols + mx) * nb..(my * cols + mx + 1) * nb]);
        }
    }
    assert_eq!(dout.blocks, want, "cropped coefficients differ from the source's crop blocks");
    println!("covered_digest {}", hex(&digest));
    println!("edited_sha256 {}", hex(&sha2::Sha256::digest(&out)));
    println!("edited_len {} blocks {} native_secs {:.3}", out.len(), want.len(), el.as_secs_f64());
    if let Some(p) = get("--out") {
        std::fs::write(p, &out).unwrap();
    }
    let stmt = st.to_bytes();
    let ed: [u8; 32] = sha2::Sha256::digest(&out).into();
    let mut reveal = sha2::Sha256::new();
    reveal.update(&stmt);
    reveal.update(ed);
    println!("openvm_reveal {}", hex(&reveal.finalize()));
    if let Some(p) = get("--stmt-out") {
        std::fs::write(p, &stmt).unwrap();
    }
    // OpenVM CLI input: two byte vectors (prefix 0x01), the statement then the file.
    if let Some(p) = get("--openvm-input") {
        std::fs::write(p, format!("{{\"input\":[\"0x01{}\",\"0x01{}\"]}}", hex(&stmt), hex(&file))).unwrap();
    }
}
