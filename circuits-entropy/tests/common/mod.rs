#![allow(dead_code)]

use std::path::PathBuf;
use std::process::Command;

/// Generate a baseline JPEG with Pillow (`optimize=False`, so the Annex K tables are used).
/// `subsampling`: 1 = 4:2:2, 2 = 4:2:0. The picture mixes gradients, noise and flat areas so
/// that long zero runs (ZRL), full blocks and all-zero blocks all occur.
pub fn pillow_jpeg(w: u32, h: u32, quality: u32, subsampling: u32, seed: u32) -> Vec<u8> {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let out = dir.join(format!("syn_{w}x{h}_q{quality}_s{subsampling}_{seed}.jpg"));
    let script = r#"
import sys, random
from PIL import Image
w, h, q, ss, seed, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
random.seed(seed)
img = Image.new('RGB', (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        if (x // 24 + y // 24) % 3 == 0:
            px[x, y] = (90, 140, 200)
            continue
        base = ((x * 7 + y * 3) % 256, (x * x + y) % 256, (y * 5 + x) % 256)
        n = random.randint(-60, 60) if random.random() < 0.25 else 0
        if x % 13 == 0:
            n += 70
        px[x, y] = tuple(max(0, min(255, c + n)) for c in base)
img.save(out, 'JPEG', quality=q, subsampling=ss, optimize=False)
"#;
    let status = Command::new("python3")
        .args(["-I", "-c", script])
        .args([w.to_string(), h.to_string(), quality.to_string(), subsampling.to_string(), seed.to_string()])
        .arg(&out)
        .status()
        .expect("run python3 with Pillow");
    assert!(status.success(), "Pillow failed");
    std::fs::read(&out).expect("read generated JPEG")
}

/// High-contrast picture: 8x8 blocks alternating black and white (DC differences of size 11)
/// and blocks holding a one-pixel checkerboard (AC coefficients of size 10).
pub fn pillow_contrast_jpeg(w: u32, h: u32, quality: u32, subsampling: u32) -> Vec<u8> {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let out = dir.join(format!("contrast_{w}x{h}_q{quality}_s{subsampling}.jpg"));
    let script = r#"
import sys
from PIL import Image
w, h, q, ss, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
img = Image.new('RGB', (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        bx, by = x // 8, y // 8
        if (bx + by) % 3 == 2:
            v = 255 * ((x + y) % 2)
        else:
            v = 255 * ((bx + by) % 2)
        px[x, y] = (v, 255 - v, v)
img.save(out, 'JPEG', quality=q, subsampling=ss, optimize=False)
"#;
    let status = Command::new("python3")
        .args(["-I", "-c", script])
        .args([w.to_string(), h.to_string(), quality.to_string(), subsampling.to_string()])
        .arg(&out)
        .status()
        .expect("run python3 with Pillow");
    assert!(status.success(), "Pillow failed");
    std::fs::read(&out).expect("read generated JPEG")
}

pub fn corpus_file(name: &str) -> Option<Vec<u8>> {
    let dir = std::env::var("CORPUS_DIR")
        .or_else(|_| std::env::var("VERBATIM_CORPUS_DIR"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../corpus/real"));
    std::fs::read(dir.join(name)).ok()
}
