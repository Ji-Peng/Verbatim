//! Helpers shared by the test modules.

use std::path::PathBuf;
use std::process::Command;

use jpeg_ref::entropy::{EncodeTables, encode_tokens, restuff_ecs};
use jpeg_ref::parse::parse_jpeg;
use sha2::{Digest, Sha256};
use verbatim_jpeg::PublicHeader;
use verbatim_jpeg::layout::Coverage;

pub fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

/// A path no other call in this process uses, so tests that run in parallel
/// never read a file another test is still writing.
pub fn fresh_tmp(name: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    tmp(&format!("{}_{seq}_{name}", std::process::id()))
}

/// Run a Python script (isolated mode) and return its standard output.
pub fn python(script: &str, args: &[String]) -> String {
    let out = Command::new("python3").args(["-I", "-c", script]).args(args).output().expect("run python3 with Pillow");
    assert!(out.status.success(), "python failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

/// SHA-256 over the bytes the coverage hashes (the file minus the exclusions).
pub fn reference_digest(file: &[u8], exclusions: &[(usize, usize)]) -> [u8; 32] {
    Sha256::digest(Coverage::new(file.len(), exclusions).hashed_bytes(file)).into()
}

pub fn stuffed_zeros(file: &[u8], header: &PublicHeader) -> usize {
    file[header.ecs()].windows(2).filter(|w| w == &[0xFF, 0x00]).count()
}

/// The file with its coefficients replaced (same header, restuffed ECS, same trailing bytes).
pub fn reencode_with_blocks(orig: &[u8], blocks: &[[i16; 64]]) -> Vec<u8> {
    let parsed = parse_jpeg(orig).unwrap();
    let enc = encode_tokens(blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
    let mut out = orig[..parsed.ecs_range.start].to_vec();
    out.extend(restuff_ecs(&enc.bytes, &[]));
    out.extend([0xFF, 0xD9]);
    out.extend_from_slice(&orig[parsed.eoi_offset + 2..]);
    out
}

/// Path of one of this crate's example binaries, built by `cargo test` next to the test binary.
pub fn example_bin(name: &str) -> PathBuf {
    let exe = std::env::current_exe().expect("current_exe");
    let mut fallback = None;
    for dir in exe.ancestors().skip(1) {
        let candidate = dir.join("examples").join(name);
        if candidate.exists() {
            return candidate;
        }
        fallback.get_or_insert(candidate);
    }
    fallback.expect("test executable has a parent directory")
}

/// Run an example binary: (success, stdout, stderr).
pub fn run(bin: &str, args: &[&str]) -> (bool, String, String) {
    let out = Command::new(example_bin(bin)).args(args).output().unwrap_or_else(|e| panic!("run {bin}: {e}"));
    (out.status.success(), String::from_utf8_lossy(&out.stdout).into(), String::from_utf8_lossy(&out.stderr).into())
}

/// The exclusion range of the APP1 segment's payload.
pub fn app1_excl(file: &[u8]) -> (usize, usize) {
    let h = PublicHeader::from_file(file, &[]).unwrap();
    let app1 = h.segments.iter().find(|s| s.marker == 0xE1).unwrap();
    (app1.offset + 10, app1.end() - (app1.offset + 10))
}

/// Bounds how many tests of this binary prove at once; every test takes a slot first. Each
/// test proves with every core and holds several GiB, so the default of 4 concurrent tests
/// keeps a 24 GiB machine out of swap while the cores stay busy. `VERBATIM_TEST_SLOTS`
/// overrides it (1 runs the tests one at a time).
pub fn test_slot() -> SlotGuard {
    let (lock, cv) = &SLOTS;
    let max = *MAX_SLOTS.get_or_init(|| {
        std::env::var("VERBATIM_TEST_SLOTS").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(4)
    });
    let mut used = lock.lock().unwrap_or_else(|e| e.into_inner());
    while *used >= max {
        used = cv.wait(used).unwrap_or_else(|e| e.into_inner());
    }
    *used += 1;
    SlotGuard
}

static SLOTS: (std::sync::Mutex<usize>, std::sync::Condvar) = (std::sync::Mutex::new(0), std::sync::Condvar::new());
static MAX_SLOTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// A held test slot; dropping it frees the slot.
pub struct SlotGuard;

impl Drop for SlotGuard {
    fn drop(&mut self) {
        let (lock, cv) = &SLOTS;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
        cv.notify_one();
    }
}

/// Expected prover-side panic messages (gate and constraint rejections, including those
/// raised on worker threads), recorded by [`quiet_panics`] for tests that inspect them.
pub static CAPTURED_PANICS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Installs one process-wide panic hook that records and silences the expected rejection
/// panics of negative tests and forwards every other panic to the default hook. All test
/// modules share this hook: separate per-module hooks chain in test-start order, and an
/// outer hook that swallows a message would hide it from an inner hook that records it.
pub fn quiet_panics() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let msg = info.to_string();
            let expected = [
                "constraints reject",
                "a scoped thread panicked",
                "fdct-y:",
                "fdct-c:",
                "fdct-c-422:",
                "fdct-4tile:",
                "dequant:",
                "dequant4x4:",
                "dequant2x2:",
                "range check:",
                "pixel",
                "mcu:",
            ]
            .iter()
            .any(|p| msg.contains(p));
            if expected {
                if let Ok(mut log) = CAPTURED_PANICS.lock() {
                    log.push(msg);
                }
            } else {
                prev(info);
            }
        }));
    });
}
