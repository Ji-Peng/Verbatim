//! Completeness and soundness of the entropy proof on synthetic Pillow JPEGs (Annex K tables,
//! `optimize=False`). Run with `--test-threads=1`: every test proves.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::process::Command;

use circuits_entropy::token::{OFF_BITS, ST_OFFSET, st_pred};
use circuits_entropy::witness::{FileWitness, from_jpeg};
use verbatim_entropy::assemble::{self, TokenSide};
use verbatim_entropy::circuit::{Assignment, EntropyCircuit, Kind, f128, u128_of};

/// A baseline JPEG from Pillow: gradients, sparse noise, flat squares and vertical stripes, so
/// that zero runs, EOBs and dense blocks all occur. `subsampling`: 1 = 4:2:2, 2 = 4:2:0.
fn pillow_jpeg(w: u32, h: u32, quality: u32, subsampling: u32) -> Vec<u8> {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let out = dir.join(format!("entropy_{w}x{h}_q{quality}_s{subsampling}.jpg"));
    let script = r#"
import sys, random
from PIL import Image
w, h, q, ss, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
random.seed(7)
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
        .args([w.to_string(), h.to_string(), quality.to_string(), subsampling.to_string()])
        .arg(&out)
        .status()
        .expect("run python3 with Pillow");
    assert!(status.success(), "Pillow failed");
    std::fs::read(&out).expect("read generated JPEG")
}

struct Case {
    fw: FileWitness,
    c: EntropyCircuit,
    a: Assignment,
}

fn case(w: u32, h: u32, quality: u32, ss: u32) -> Case {
    let fw = from_jpeg(&pillow_jpeg(w, h, quality, ss)).expect("witness");
    let c = EntropyCircuit::new(assemble::statement(&fw));
    let a = assemble::assignment(&c, &fw).expect("assignment");
    Case { fw, c, a }
}

fn token_side(k: &Case) -> TokenSide {
    assemble::token_side(&k.fw).unwrap()
}

/// The proof of `a` against the stream `public`, or `None` if the prover rejects.
fn prove_against(c: &EntropyCircuit, a: &Assignment, public: &[u128]) -> Option<bool> {
    let w = catch_unwind(AssertUnwindSafe(|| c.run(a))).ok()?;
    let proof = c.prove_witness(&w, &c.public_segment(public));
    Some(c.verify(public, &proof).is_ok())
}

fn rejected(c: &EntropyCircuit, a: &Assignment, public: &[u128]) -> &'static str {
    match prove_against(c, a, public) {
        None => "prover",
        Some(false) => "verifier",
        Some(true) => panic!("a false statement was accepted"),
    }
}

fn honest(w: u32, h: u32, quality: u32, ss: u32) {
    let k = case(w, h, quality, ss);
    let n = &k.c.counts;
    eprintln!(
        "{w}x{h} q{quality} {}: {} MCUs, N = {}, token ports {}, stream rows {}",
        if ss == 2 { "4:2:0" } else { "4:2:2" },
        n.mcu,
        k.fw.public.n_bytes,
        n.token_slots,
        n.words
    );
    let proof = k.c.prove(&k.a);
    k.c.verify(&k.a.stream, &proof).expect("honest proof verifies");
    flock_core::scratch::clear();
}

#[test]
fn honest_proofs_verify_420() {
    honest(16, 16, 75, 2);
    honest(64, 48, 75, 2);
    honest(64, 48, 95, 2);
    honest(256, 256, 75, 2);
}

#[test]
fn honest_proofs_verify_422() {
    honest(16, 16, 75, 1);
    honest(64, 48, 75, 1);
    honest(256, 256, 75, 1);
}

/// Position of the first emitting AC slot with a nonzero coefficient, as (MCU, block, slot).
fn nonzero_ac(fw: &FileWitness) -> (usize, usize, usize) {
    for (m, mcu) in fw.mcus.iter().enumerate() {
        for (b, blk) in mcu.blocks.iter().enumerate() {
            if let Some(k) = (1..64).find(|&k| blk.mag[k] != 0) {
                return (m, b, k);
            }
        }
    }
    panic!("no nonzero AC coefficient")
}

#[test]
fn negatives() {
    let k = case(64, 48, 75, 2);
    let c = &k.c;
    let stream = k.a.stream.clone();
    assert_eq!(prove_against(c, &k.a, &stream), Some(true), "honest baseline");

    // 1. One coefficient changed, the public stream unchanged.
    let (m, b, s) = nonzero_ac(&k.fw);
    {
        // (a) The sign flipped and the window adapted to the new token, so every circuit holds:
        // only the bus can reject.
        let mut fw = k.fw.clone();
        let blk = &mut fw.mcus[m].blocks[b];
        let size = 16 - blk.mag[s].leading_zeros();
        blk.sign[s] = !blk.sign[s];
        blk.win[s] ^= (1 << size) - 1;
        let a = assemble::assignment(c, &fw).unwrap();
        assert_eq!(rejected(c, &a, &stream), "verifier", "sign flip with adapted window");
        // (b) The magnitude changed, the windows left as they are: the MCU circuit rejects.
        let mut fw = k.fw.clone();
        fw.mcus[m].blocks[b].mag[s] += 1;
        let a = assemble::assignment(c, &fw).unwrap();
        eprintln!("coefficient +1, windows unchanged: rejected by {}", rejected(c, &a, &stream));
    }

    // 2. One public stream bit flipped: the honest proof does not verify for the other stream.
    {
        let proof = c.prove(&k.a);
        let mut flipped = stream.clone();
        flipped[1] ^= 1 << 5;
        assert!(c.verify(&flipped, &proof).is_err(), "flipped stream bit");
        assert!(c.verify(&stream, &proof).is_ok());
        // The prover itself taking the flipped stream is rejected too.
        let mut a = k.a.clone();
        a.stream = flipped.clone();
        assert_eq!(rejected(c, &a, &flipped), "verifier", "prover with flipped stream");
    }

    // 3. The offset chain shifted: MCU 1's incoming offset is one more than MCU 0's outgoing
    // one. Every circuit holds; the copy constraint and the bus reject.
    {
        let w = c.run(&k.a);
        let mut rows = c.slot_rows(&w);
        let (slot, row) = c.locate(Kind::Mcu, 1);
        let at = c.input_index(Kind::Mcu, "state_in");
        let st = u128_of(rows[slot][row][at]);
        let off = st >> ST_OFFSET & ((1 << OFF_BITS) - 1);
        rows[slot][row][at] = f128(st & !((1 << OFF_BITS) - 1) | (off + 1));
        let proof = c.prove_rows(&rows, &c.public_segment(&stream));
        assert!(c.verify(&stream, &proof).is_err(), "shifted offset chain");
    }

    // 4. A nonzero initial luminance DC predictor: every DC value shifts by 5, every token and
    // every link of the chain stays valid. Only the public zero state rejects.
    {
        let mut a = k.a.clone();
        a.init_state = 5u128 << st_pred(0);
        assert_eq!(rejected(c, &a, &stream), "verifier", "nonzero initial predictor");
    }

    // 5. The bus alone. (a) A window bit above an emitted token's length is changed: no
    // circuit sees it, and the tuple no longer equals the stream's at its end position.
    {
        let mut ts = token_side(&k);
        let mut prev = 0u32;
        let mut target = None;
        'find: for (mi, slots) in ts.slots.iter().enumerate() {
            for (i, sl) in slots.iter().enumerate() {
                if sl.emit {
                    if sl.end - prev <= 20 {
                        target = Some((mi, i));
                        break 'find;
                    }
                    prev = sl.end;
                }
            }
        }
        let (mi, i) = target.expect("a short emitted token");
        let end = ts.slots[mi][i].end as usize;
        ts.slots[mi][i].window ^= 1 << 26;
        let start = assemble::start_flags(&ts, c.counts.words);
        let a = assemble::assign(c, &stream, &ts, &start);
        assert_eq!(rejected(c, &a, &stream), "verifier", "corrupted unmasked window bit");
        // The same with its start flag moved to a position where no token ends.
        let free = (1..128 * c.counts.words).find(|e| start[e / 128] >> (e % 128) & 1 == 0).unwrap();
        let mut moved = start.clone();
        moved[end / 128] &= !(1u128 << (end % 128));
        moved[free / 128] |= 1u128 << (free % 128);
        let a = assemble::assign(c, &stream, &ts, &moved);
        assert_eq!(rejected(c, &a, &stream), "verifier", "corrupted tuple with a moved start flag");
        // (b) Honest tokens, one start flag too many: a tuple received and never sent.
        let ts = token_side(&k);
        let mut extra = assemble::start_flags(&ts, c.counts.words);
        extra[free / 128] |= 1u128 << (free % 128);
        let a = assemble::assign(c, &stream, &ts, &extra);
        assert_eq!(rejected(c, &a, &stream), "verifier", "start flag without a token");
        // (c) One start flag missing: a tuple sent with its selector set and never received.
        let mut missing = assemble::start_flags(&ts, c.counts.words);
        missing[end / 128] &= !(1u128 << (end % 128));
        let a = assemble::assign(c, &stream, &ts, &missing);
        assert_eq!(rejected(c, &a, &stream), "verifier", "token without a start flag");
        // (d) An emit bit cannot be cleared in the committed row: the token circuit derives
        // it. A slot's selector flipped after the online phase breaks the row's relation.
    }

    flock_core::scratch::clear();
}

/// Every native evaluation agrees with its circuit on every row of real witnesses.
#[test]
fn natives_agree_with_circuits() {
    for (w, h, q, ss) in [(64, 48, 75, 2), (64, 48, 95, 1), (16, 16, 75, 2)] {
        let k = case(w, h, q, ss);
        let wit = k.c.run(&k.a);
        let rows = k.c.slot_rows(&wit);
        for kind in Kind::ALL {
            let spec = kind.spec(&k.c.gates);
            let Some(native) = &spec.native else { continue };
            let gate = spec.gate(k.c.nu);
            let n = kind.rows(&k.c.counts);
            for r in 0..n {
                let (slot, row) = k.c.locate(kind, r);
                let inputs = &rows[slot][row];
                let (mut a, mut b) = (Vec::new(), Vec::new());
                native(inputs, &mut a);
                gate.eval_walk(inputs, &mut b);
                assert_eq!(a, b, "{w}x{h}: {} row {r}", spec.name);
            }
        }
    }
}
