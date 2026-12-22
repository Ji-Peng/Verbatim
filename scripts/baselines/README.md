# Same-Hardware SHA-256 Proving Baselines

Self-contained scripts for measuring same-hardware SHA-256 proving baselines for **upstream Flock** and **Binius64** alongside **Verbatim** (`verbatim-hash` / `verbatim-jpeg`).

The general-purpose zkVM baselines for the whole crop statement (SHA-256 over the covered bytes, JPEG entropy decoding, crop, re-encoding) on **SP1**, **OpenVM** and **Jolt** are in [`zkvm/`](zkvm/README.md).

## Pinned Upstream Repositories

| `system` | Repository URL | Pinned Commit | License | Upstream Provenance |
|---|---|---|---|---|
| `flock` | `https://github.com/succinctlabs/flock.git` | `dcd17533128a595e475b3dbba56c3dc2ad65161f` | Apache-2.0 OR MIT | Exact upstream commit from which `flock/` in this repository forked. |
| `binius64` | `https://github.com/binius-zk/binius64.git` | `487127b4af96f5d0c0bf2c960fcd0c706ef13b11` | Apache-2.0 OR MIT | Upstream Binius64 `main` with native `binius-examples sha256 prove --message-len` CLI. |

## What Each Baseline Measures

### 1. Upstream Flock (`flock-sha256.sh`)

- **Statement:** `N_comp` **independent** SHA-256 compression evaluations `compress(H_i, M_i)` using upstream Flock's hybrid R1CS-over-$\mathbb{F}_2$ encoder (`Sha256HybridSetup::new`, `K_LOG = 15`, 1 compression per block, Ligerito PCS over $\mathbb{F}_{2^{128}}$, default `LigeritoProfile::Fast` with `log_inv_rate = 1`, BLAKE3 Merkle commitments, transparent/non-ZK).
- **Minimal driver (`sha256_baseline.rs`):** Upstream's `crates/flock-prover/benches/sha2_proof.rs` only accepts power-of-two log counts via `SHA2_LOG2S`, hardcodes `n_runs = 3` inside a single process, and cannot take a byte length or isolate one timed run per `/usr/bin/time -v` invocation. Therefore `flock-sha256.sh` installs a self-contained Cargo example (`crates/flock-prover/examples/sha256_baseline.rs`, zero added dependencies) into the cloned upstream checkout. It invokes the exact same upstream API path as `benches/sha2_proof.rs`:
  - `init_perf_thread_pool()` (defers to `RAYON_NUM_THREADS` when set);
  - `Sha256HybridSetup::new(n_compressions)` (builds the R1CS and pre-warms the CSC lincheck circuit, prover scratch pools, and registry digest before timing, matching `sha2_proof.rs`);
  - `setup.prove_fast` + `setup.verify` + `R1csProofBundleLigerito::to_bytes().len()` on x86-64 (and `prove_fast_union_ag` + `verify_union_ag` + `R1csProofBundleLigeritoAg::to_bytes().len()` on `aarch64` unless `SHA2_ZC=rs`, matching `sha2_proof.rs`).
- **Timing & memory accounting:** `prove_s` measures `prove_fast` (witness generation + PCS commit + zerocheck/lincheck + PCS opening; setup excluded). `verify_s` measures in-process `setup.verify` (setup excluded). `proof_bytes` is the exact serialized `R1csProofBundleLigerito` (or `R1csProofBundleLigeritoAg`) length. `peak_rss_kib` is OS-level `Maximum resident set size` from `/usr/bin/time -v`.
- **Comparison note:** Because upstream Flock proves independent compressions without inter-block chaining wires, FIPS 180-4 padding, C2PA exclusion ranges, or zero-knowledge masking, it represents a raw SHA-256 compression lower bound on the same base proof system as `verbatim-hash`.

### 2. Upstream Binius64 (`binius64-sha256.sh`)

- **Statement:** Fixed-length **chained** SHA-256 over an $N$-byte message with full FIPS 180-4 padding (`sha256_fixed`), executed directly via the unmodified upstream `binius-examples` binary (`binius-examples sha256 prove --message-len <N> --hash-suite sha256 --log-inv-rate 1`). No patches or custom drivers are required.
- **Timing & memory accounting:** Parsed directly from `tracing-forest` top-level `INFO` spans emitted by `binius-examples`:
  - `prove_s` = `Generating witness` + `Prove` (witness generation + proving, matching Flock's witness-inclusive `prove_fast` and Verbatim's `prove`, while excluding one-time `Building circuit` and `Setup`).
  - `verify_s` = top-level `Verify` span (in-process proof verification, excluding circuit construction and setup).
  - `proof_bytes` = exact `proof_size_bytes` from Binius64's `category: "metrics"` log line (with `Proof size: <K> KiB` fallback).
  - `peak_rss_kib` = OS-level `Maximum resident set size` from `/usr/bin/time -v` (process peak across build/setup/witness/prove/verify).
- **Comparison notes:**
  - In upstream Binius64's `sha256` example (`crates/examples/src/circuits/sha256.rs`), fixed-length message words are declared as `builder.add_inout()` (public input wires) and the default mode is transparent (non-ZK, matching upstream Flock). Set `BINIUS_ZK=1` to pass `--zk`, and `BINIUS_HASH_SUITE=blake3` to match Flock's BLAKE3 Merkle hash suite instead of Binius64's upstream `sha256` default.
  - Binius64's `rust-toolchain.toml` pins `1.98.1`. If that exact patch release is not installed locally and `RUSTUP_TOOLCHAIN` is unset, `binius64-sha256.sh` automatically sets `RUSTUP_TOOLCHAIN=stable` so builds succeed on hosts with a newer stable Rust (e.g., `1.99.1`) or without toolchain downloads.

## Input Size Mapping to Verbatim

Verbatim proves SHA-256 over a ~3–6 MiB 12.5 MP C2PA JPEG (after removing C2PA exclusion ranges). Standard FIPS 180-4 SHA-256 pads an $N$-byte input (`message || 0x80 || 0…0 || len_be64`) into $\lceil (N + 9) / 64 \rceil = \lfloor N / 64 \rfloor + 1$ 64-byte compression blocks.

The default target sizes are **`SIZES="1048576 4194304"`** ($N \in \{1\text{ MiB}, 4\text{ MiB}\}$), bracketed below by smaller power-of-two sizes useful for smoke testing and scaling sweeps:

| `input_bytes` ($N$) | Human Size | Flock blocks (`ceil(N/64)`) | Flock `m` (`K_LOG + log2`) | Binius64 blocks (`ceil((N+9)/64)`) | Approx. Peak RSS (Flock / Binius64) |
|---:|---|---:|---:|---:|---|
| `65536` | 64 KiB | `1,024` ($2^{10}$) | `25` | `1,025` | ~0.7 GiB / ~0.6 GiB |
| `262144` | 256 KiB | `4,096` ($2^{12}$) | `27` | `4,097` | ~0.9 GiB / ~2.3 GiB |
| `1048576` | **1 MiB** | `16,384` ($2^{14}$) | `29` | `16,385` | ~1.5 GiB / ~9 GiB |
| `4194304` | **4 MiB** | `65,536` ($2^{16}$) | `31` | `65,537` | ~4.5 GiB / ~36 GiB |

- **Power-of-two boundary note:** Upstream Flock pads block capacity to the next power of two (`min_n_blocks_log`). Mapping $N$ bytes to $\lceil N / 64 \rceil$ compressions keeps `1 MiB` at $2^{14}$ (`m = 29`, 100% block fill) and `4 MiB` at $2^{16}$ (`m = 31`, 100% block fill). If you want exact FIPS 180-4 padded block counts for Flock, pass `FLOCK_PADDED=1` (note that `1048576` then becomes `16,385` blocks $\to m = 30$, whereas `1048567` = `1 MiB - 9` and `4194295` = `4 MiB - 9` are the largest byte lengths fitting in $2^{14}$ and $2^{16}$ padded blocks).
- **Binius64 power-of-two headroom:** Because Binius64's `sha256_fixed` uses ~462 hidden words and ~364 AND constraints per block, `16,385` blocks (~7.57M words $< 2^{23}$) and `65,537` blocks (~30.29M words $< 2^{25}$) stay below the next power of two without hitting a capacity cliff.
- **Memory budget:** Running `4194304` (4 MiB) in Binius64 requires a $\ge 64\text{ GiB}$ host; on a 16–32 GiB workstation, override `BINIUS64_SIZES="65536 262144 1048576"` (or `SIZES="65536"` for a quick smoke check).

## Thread Settings and Environment Variables

Both scripts export `RAYON_NUM_THREADS=$THREADS` (`THREADS` defaults to `16`) and build with `RUSTFLAGS="-C target-cpu=native"` by default. For each size in `SIZES`, each script runs **1 warm-up** invocation (discarded from CSV) followed by **`REPS` timed runs** (default `5`), each in a fresh process wrapped by `/usr/bin/time -v`.

| Variable | Default | Description |
|---|---|---|
| `WORK` | `$PWD/baseline-work` | Scratch directory for clones (`$WORK/src/`), per-run logs (`$WORK/logs/`), and `$WORK/results.csv`. |
| `THREADS` | `16` | Worker thread count (`RAYON_NUM_THREADS`). |
| `REPS` | `5` | Timed repetitions per size after 1 untimed warm-up. |
| `SIZES` | `1048576 4194304` | Space- or comma-separated input byte lengths. |
| `SRC_DIR` | `$WORK/src/<system>` | Optional path to reuse an existing checkout of the pinned commit. |
| `RUSTFLAGS` | `-C target-cpu=native` | Rust compiler flags for release builds. |
| `CARGO_BUILD_JOBS` | `nproc` | Parallel Cargo build jobs. |
| `FLOCK_PADDED` | `0` | (`flock-sha256.sh`) `0`: `ceil(N/64)` blocks; `1`: FIPS 180-4 `ceil((N+9)/64)` blocks. |
| `BINIUS_HASH_SUITE` | `sha256` | (`binius64-sha256.sh`) Merkle hash suite (`sha256` or `blake3`). |
| `BINIUS_LOG_INV_RATE` | `1` | (`binius64-sha256.sh`) FRI log inverse rate. |
| `BINIUS_ZK` | `0` | (`binius64-sha256.sh`) `0`: transparent/clear; `1`: enable `--zk`. |
| `FLOCK_SIZES` / `BINIUS64_SIZES` | `$SIZES` | (`run-all.sh`) Per-system overrides for `SIZES`. |

## Usage

```bash
# Run both baselines with defaults (WORK=$PWD/baseline-work, THREADS=16, REPS=5, SIZES="1048576 4194304")
bash scripts/baselines/run-all.sh

# Smoke test on a laptop (64 KiB, 1 rep)
WORK="$PWD/baseline-work" THREADS=16 REPS=1 SIZES="65536" \
  bash scripts/baselines/run-all.sh

# Run a single baseline with custom sizes
WORK="$PWD/baseline-work" THREADS=16 REPS=5 SIZES="65536 262144 1048576 4194304" \
  bash scripts/baselines/flock-sha256.sh

WORK="$PWD/baseline-work" THREADS=16 REPS=5 SIZES="65536 262144 1048576" \
  bash scripts/baselines/binius64-sha256.sh
```

## Output CSV Schema

Both scripts append rows to `$WORK/results.csv` (creating the header once if the file is absent or empty):

```text
system,commit,host,cpu_model,threads,input_bytes,rep,prove_s,verify_s,proof_bytes,peak_rss_kib
```

| Column | Type / Units | Description |
|---|---|---|
| `system` | string | `flock` or `binius64` |
| `commit` | 40-hex string | Exact pinned upstream Git commit hash |
| `host` | string | Short hostname (`hostname -s`) |
| `cpu_model` | string | CPU model name (RFC 4180 CSV-escaped if needed) |
| `threads` | integer | `RAYON_NUM_THREADS` value |
| `input_bytes` | integer (bytes) | Requested SHA-256 input length $N$ |
| `rep` | integer (`1..REPS`) | Timed repetition index (warm-up run `0` is omitted) |
| `prove_s` | float (seconds) | Witness generation + proof generation time (setup excluded) |
| `verify_s` | float (seconds) | In-process proof verification time (setup excluded) |
| `proof_bytes` | integer (bytes) | Serialized proof length in bytes |
| `peak_rss_kib` | integer (KiB) | Process peak RSS from `/usr/bin/time -v` |

Example verified output (smoke run at `65536` bytes, 16 threads, 1 rep):

```csv
system,commit,host,cpu_model,threads,input_bytes,rep,prove_s,verify_s,proof_bytes,peak_rss_kib
flock,dcd17533128a595e475b3dbba56c3dc2ad65161f,eval-host,11th Gen Intel(R) Core(TM) i7-11700K @ 3.60GHz,16,65536,1,0.138568,0.021682,374152,706724
binius64,487127b4af96f5d0c0bf2c960fcd0c706ef13b11,eval-host,11th Gen Intel(R) Core(TM) i7-11700K @ 3.60GHz,16,65536,1,0.080000,0.054000,249712,568764
```

## Prior-system reproduction (`prior/`)

`prior/` reproduces the prior image-provenance systems quoted in the paper (VerITAS Mode 1 and Mode 2, HyperVerITAS, VIMz, Trust Nobody) on the same hardware and pins them like the headline runs (8 cores / 16 threads in one CCD, `PIN=ccd`). Each system has `reproduce.sh`, `run.sh`, and a `README.md`; `prior/README.md` documents pinning, edit geometry, output schema, run times, and hardware. Reference rows are in `reference-results/prior-baselines.csv`. It takes hours, so it is opt-in: `PRIOR=1 bash scripts/baselines/run-all.sh` (see `run-all.sh`).

## Same-Statement SHA-256 + Entropy Baseline on Binius64 (`binius64-jpeg/`)

`binius64-jpeg/` is a standalone Cargo project (its own `Cargo.lock`, pinned to upstream `binius-zk/binius64` commit `487127b4af96f5d0c0bf2c960fcd0c706ef13b11`) that builds **one** `binius-frontend` circuit for the same statement as Verbatim's clear-mode crop up to the quantized DCT coefficients:

- **SHA-256 over covered bytes:** Recomputes `binius_circuits::sha256::sha256_fixed` over the concatenated covered byte ranges (`--covered start:len,...`, defaulting to the whole file), asserting equality with the public SHA-256 digest while pinning the public decoding-header bytes (`SOI`, `SOF0`, `DQT`, `DHT`, `DRI`, `SOS`, `EOI`) into the message words.
- **Baseline JPEG entropy check:** Proves that the private entropy-coded scan (ECS) bytes in the covered message, after removing `0xFF 0x00` byte stuffing (and `RST0..RST7` markers when `DRI > 0`), equal the canonical baseline-JPEG Huffman encoding of a private token stream `(symbol, amplitude_bits)` under the public `DHT` tables, with full block/MCU structure (DC + AC run/size/ZRL/EOB, canonical no-ZRL-before-EOB, 64 slots per block, 1-bit byte-alignment padding) and per-component DC difference chaining (`dc_pred` in `[-2048, 2047]`).
- **Circuit structure:** Uses 64-bit SWAR `0xFF`/`0x00` detection for ECS destuffing, 64-token bit-sliced canonical DHT evaluation (4-bit nibble minterms + 5-stage butterfly transposes), a 3-`imul` variable-length bit-packer with `BitFlushHint`, and two independent 128-bit GHASH-field (`bmul`) Horner polynomial checks keyed by in-circuit `BLAKE3(H_file || BLAKE3(token_witnesses))`.

### What `binius64-jpeg` Omits Relative to Verbatim's Headline Crop
- **Zero-knowledge masking:** Runs in transparent (clear) mode by default (`--zk` / `BINIUS_ZK=1` opts in to Binius64's ZK prover).
- **Crop selection and re-encoding of `F'`:** Stops at the decoded quantized DCT coefficients (does not select cropped blocks or re-encode `F'`).
- **C2PA manifest signature verification:** Assumes the covered byte ranges and public SHA-256 digest are extracted externally.
- **Token-count hiding:** Allocates `ceil(emitted_tokens / 64) * 64` token slots in clear mode rather than padding up to a public `T_max` bound (strictly favorable to Binius64).

### Usage

```bash
# Direct CLI invocation (prints CSV: system,file,hashed_bytes,tokens,constraints,build_s,witness_s,prove_s,verify_s,proof_bytes)
binius64-jpeg <file.jpg> [--covered start:len,...] [--hash-suite sha256|blake3] [--log-inv-rate 1] [--zk]

# Timed benchmark wrapper (builds with --release --locked, respects RAYON_NUM_THREADS, measures peak RSS via /usr/bin/time -v)
WORK="$PWD/baseline-work" THREADS=16 WARMUP=1 REPS=3 \
  bash scripts/baselines/binius64-jpeg.sh jpeg-ref/tests/fixtures/halfscale_64x64_q75.jpg
```

The wrapper appends rows to `$WORK/binius64-jpeg-results.csv` with schema:
```text
system,commit,host,cpu_model,threads,rep,file,hashed_bytes,tokens,constraints,build_s,witness_s,prove_s,verify_s,proof_bytes,peak_rss_kib
```
