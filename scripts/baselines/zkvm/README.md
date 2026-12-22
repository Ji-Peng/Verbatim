# General-Purpose zkVM Baselines for the Crop Statement

The statement Verbatim's crop proof establishes, proved instead by general-purpose zkVMs on the
same CPU: given the public C2PA-signed SHA-256 digest `h` of the original JPEG's covered bytes
(the file minus the excluded byte ranges), the exclusion ranges and an MCU-aligned crop
rectangle, the prover knows the original file `F` such that

1. SHA-256 over the covered bytes of `F` equals `h`;
2. the decoding segments (DQT, SOF0, DHT, DRI, SOS) and the entropy-coded segment of `F` lie in
   covered bytes;
3. the entropy-coded segment decodes (Huffman and amplitude decoding, restart markers) to
   quantized coefficient blocks, every block of the image;
4. the edited file `F'` is the crop's coefficient blocks written as a baseline JPEG with the
   source's quantization tables, byte for byte as Verbatim's prover writes it.

The guest outputs SHA-256 of `F'` (bound to the statement), so the verifier checks the public
`F'` against it.

## Layout

| path | content |
|---|---|
| `crop-core/` | the statement as a `no_std` program, generic in the SHA-256 implementation; 9-bit lookahead Huffman decoder, machine-word bit buffer, crop blocks re-encoded as they are decoded |
| `crop-native/` | native run: computes `h`, runs `crop-core` with the `sha2` crate, cross-checks the crop's coefficients with `jpeg-ref`, writes `F'` and the OpenVM input file |
| `sp1/` | SP1 guest (`program/`, SHA-256 extend/compress precompiles) and host (`script/`, CPU prover) |
| `openvm/guest/` | OpenVM guest (SHA-2 extension); proved with the `cargo openvm` CLI |
| `jolt/` | Jolt guest (SHA-2 inlines) and host; `--features zk` builds the zero-knowledge prover |
| `build.sh` | installs the pinned toolchains and builds everything on the measuring node |
| `run.sh` | one measurement series on 8 cores / 16 threads of one CCD (`scripts/ccd_pin.sh`) |
| `job-slurm.sh` | Slurm job: Verbatim byte-identity check, then a list of `system:mode` series |

## Pinned versions

| system | version | license | proof measured | SHA-256 | host build |
|---|---|---|---|---|---|
| SP1 | `sp1-sdk`/`sp1-zkvm` 6.10.0 (Hypercube), `sp1up --version v6.10.0` | MIT OR Apache-2.0 | compressed STARK (`.compressed()`), no Groth16/PLONK wrap | `syscall_sha256_extend`/`_compress` precompiles | Rust 1.91.1, `-C target-cpu=native` |
| OpenVM | `cargo-openvm` v2.1.0 (SWIRL), guest toolchain `nightly-2026-02-28` | MIT OR Apache-2.0 | aggregated STARK (`cargo openvm prove stark`), no Halo2/EVM wrap | SHA-2 extension (`openvm-sha2`) | Rust 1.91.1, `-C target-cpu=native` |
| Jolt | `jolt-sdk` git `fe1cc67` (alpha), Dory PCS | MIT | Jolt proof; plain and ZK (BlindFold) | `jolt-inlines-sha2` | Rust 1.99.1 (`jolt/rust-toolchain.toml`), `-C target-cpu=native` |

## Usage

```bash
# Build on the node class you measure (installs sp1up v6.10.0, cargo-openvm v2.1.0, jolt CLI):
ZKVM_TARGET=$HOME/.cache/zkvm-crop/target bash scripts/baselines/zkvm/build.sh

# Native check and statement (seconds):
$ZKVM_TARGET/native/release/crop-native pixel10-1.jpg \
  --exclude 6:11572,11596:4924,17126:1158,18288:65458,83750:7742 --crop 768,1024,1536,2032

# One series: SYSTEM sp1|openvm|jolt, MODE execute|compressed|core / execute|stark|app / execute|prove|zk
SYSTEM=sp1 MODE=compressed FILE=pixel10-1.jpg EXCL=6:11572,11596:4924,17126:1158,18288:65458,83750:7742 \
  CROP=768,1024,1536,2032 WARM=0 REPS=3 OUT=results bash scripts/baselines/zkvm/run.sh
```

`run.sh` writes `runs.txt` (one line per run: wall clock and peak RSS from `/usr/bin/time -v`,
the host's `RESULT` lines with cycles, prove/verify seconds and proof bytes), the per-run
`/usr/bin/time -v` files and logs, and `edited.jpg` (`F'` from the native run).

## Expected cost

For pixel10-1 (12.5 MP, 1.49 MB) SP1 and OpenVM execute about 2.2e8 RISC-V instructions and
Jolt traces 4.1e8 cycles (its inlines and multi-cycle sequences expand into virtual
instructions). On 8 EPYC 9755 cores / 16 threads a proof takes 14-20 minutes and 47-107 GiB of
RAM (see paper `tab:zkvm`); request at least 128 GB. Build
time is about 10 minutes on 32 cores; Jolt's first run also compiles the guest and generates its
Dory setup (about 3 minutes).

## Zero knowledge

SP1 and OpenVM STARK proofs are not zero-knowledge (their traces are committed without
masking); only Jolt's `zk` build (BlindFold) hides the witness. Verbatim's headline crop proof is
zero-knowledge.
