# Artifact Evaluation Guide

This artifact accompanies our paper on zero-knowledge provenance proofs for edited JPEG images backed by unmodified C2PA camera manifests. It targets the **Artifacts Available**, **Artifacts Evaluated (Functional)**, and **Results Reproduced** badges. All commands below run from the repository root unless noted otherwise.

## 1. Repository Layout

- `flock/`: Fork of the open-source Flock proof system (R1CS-over-$\mathbb{F}_2$ PIOP with Ligerito multilinear PCS over $\mathbb{F}_{2^{128}}$, clear and 128-bit end-to-end zero-knowledge modes with PoW-free dual $\mathbb{F}_{2^{128}}$ grand-product fingerprints and verifier-enforced site cap $\le 2{,}046$, single-pass setup and verifier-only circuit builder, plus AVX-512, AVX2, and ARM64 NEON kernels). Dual-licensed under Apache-2.0 OR MIT (`flock/LICENSE-APACHE`, `flock/LICENSE-MIT`).
- `jpeg-ref/`: Bit-exact reference baseline sequential JPEG decoder/encoder matching `libjpeg-turbo` (`islow` DCT/IDCT, fancy chroma upsampling, Annex K tables).
- `circuits-entropy/`: Boolean R1CS gadgets for byte-destuffing and compacted Huffman entropy coding (`McuScan` spatial zero-run scanner, 31-token `TokenRow` batches with RREF Annex-K codebook, hoisted batch-boundary wraparound check, and three-channel bit-bus alignment), plus the `counts` reporter binary.
- `circuits-pixel/`: Boolean R1CS gadgets for dequantization, `islow` IDCT, scaled IDCT (`4x4`, `2x2`, `1x1`), fancy chroma upsampling, YCbCr-RGB conversion, $2\times 2$ box downscaling, public luma tone curves, downsampling, `islow` FDCT, and quantization verification, plus `report_counts`, `report_encode_counts`, and `report_resize_counts`.
- `verbatim/`: Application Cargo workspace:
  - `crates/verbatim-hash`: Wired SHA-256 hash-chain circuit with C2PA exclusion ranges (`hash-file` example).
  - `crates/verbatim-entropy`: Standalone entropy-coding proof (`prove-entropy` example).
  - `crates/verbatim-jpeg`: End-to-end hash-bound JPEG edit prover and verifier (`prove-edit`, `prove-crop`, `verify-edit` examples) supporting crop, lossless grayscale, rectangular block redaction, lossless $90^\circ$/$180^\circ$/$270^\circ$ rotation (`--rotate`), compositions thereof, and pixel-domain edits: $2\times$ box or half-scale downscaling (`[--crop x,y,w,h] --resize 2 [--filter box|halfscale]`), $4\times$/$8\times$ scaled-IDCT downscaling (`--resize 4|8 --filter halfscale`), public luma tone curves (`--tone SPEC`), and requantization (`[--crop x,y,w,h] --requantize Q` or `--quality Q`), across `c2pa.hash.data`, primary-part `c2pa.hash.multi-asset` (`--covered-len`), and `c2pa.hash.boxes` (`--boxes`), in clear (`--profile fast|secure_zk`) and zero-knowledge (`--zk`) modes, plus fast layout checking (`--check-only`). `verify-edit` requires an explicit `--mode <zk|fast|secure_zk>` policy flag.
  - `crates/verbatim-c2pa`: Public-claim C2PA manifest extractor (`extract-claim`, supporting `c2pa.hash.data`, primary-part `c2pa.hash.multi-asset`, and `c2pa.hash.boxes`), hardened end-to-end provenance verifier (`verify-provenance`, enforcing `--mode zk` by default, RFC 5280 CA/leaf checks, `--trust`, and `--tsa-trust` for RFC 3161 `sigTst`/`sigTst2` timestamp validation), claim-only strict policy checker (`verify-claim <in.jpg> --trust <ca.pem> --tsa-trust <tsa.pem>`), and synthetic signed-JPEG generator (`gen-synthetic` example).
- `corpus/real.sha256` & `corpus/SOURCES.md`: SHA-256 digests, public URLs, licences, and expected verdicts for the **23 real-world C2PA camera photos** evaluated in the paper. The photos themselves are **not** redistributed in this repository (`corpus/real/` is git-ignored).
- `docker/Dockerfile`: Clean-room Ubuntu 24.04 container installing the pinned Rust `1.99.1` toolchain, GNU `time`, and `python3`, copying the artifact tree including `reference-results/`, and pre-building all release CLIs with `--locked` so runtime evaluation requires no network access.
- `scripts/artifact/`: Self-contained evaluation scripts:
  - `gen-synthetic.sh`: Generates synthetic signed baseline JPEGs (4:2:0 and 4:2:2 at `512x512`, `1024x1024`, and `3072x4080` by default; `--cross-paper` or `SIZES`/`SAMPLINGS` also supports 4:2:0 at `1152x864`, `2048x1536`, `4000x3000`, and `6000x5000`) with C2PA v2 `c2pa.hash.data` manifests and a throw-away ES256 test CA.
  - `quick.sh`: Kick-the-tires script (builds binaries, generates `512x512` synthetic inputs, proves and verifies 6 edits in clear and ZK modes, runs 6 negative security checks, prints a PASS/FAIL table).
  - `full.sh`: Full-size benchmark harness with configurable edits, thread count, warm-up and repetition count (`--threads`, `--warmup`, `--reps`, `--edits`), optional `--taskset <cpulist>` pinning, and a CSV with setup, witness, prove, verify, proof bytes, and peak RSS via `/usr/bin/time -v`. Run it under `scripts/ccd_pin.sh` for the headline placement (Section 2).
  - `check-rotate.sh`: Verifies lossless $90^\circ$/$180^\circ$/$270^\circ$ rotations pixel-for-pixel against `libjpeg-turbo` `jpegtran -perfect`.
  - `ci-macos.sh`: Builds the release CLIs and runs the crate test suites one crate at a time (`--no-fail-fast`) with a per-crate pass/fail summary on macOS (bash 3.2) or Linux.
  - `mac-matrix.sh`, `mac-footprint.sh`, `rusage-run.py`: One-command Apple silicon benchmark matrix, macOS memory footprint script, and `getrusage` wrapper; see Section 3.6 and [`README-macOS.md`](README-macOS.md).
  - `phone/build.sh` & `phone/run_phone.sh`: Cross-compiles a static `aarch64` `verify-edit` binary and synthetic ZK proof cases for Android phone verification over `adb shell`.
  - `check-real.sh`: Verifies user-supplied real camera files against `corpus/real.sha256`, runs `extract-claim` and `prove-edit --check-only` on every listed file present in `corpus/real/`, prints a per-file verdict table, and optionally runs full edit proofs + provenance verification (`--prove`).
  - `parse-results.py`: Parses per-run logs written by `full.sh` / `check-real.sh` into a tidy per-run CSV and a medians CSV per `(platform, image, geometry, edit, mode, low_memory)` (Python 3 standard library only).
  - `make-tables.py`: Regenerates LaTeX `talltblr` table fragments (`tab-edits.tex`, `tab-platforms.tex`, `tab-memory.tex`, `tab-synthetic.tex`, `tab-compat.tex`) into `results/tables/` (Python 3 standard library only).
  - `check-expected.py`: Compares measured medians against `reference-results/expected.csv` by `(platform, image, geometry, edit, mode, low_memory)` (time $\pm 25\%$, RSS $\pm 15\%$, exact `proof_bytes`) and prints a per-row `PASS`/`FAIL`/`NO_REF` report (Python 3 standard library only).
  - `fixtures/`: Small fabricated log and compatibility-verdict sample for offline smoke-testing of the Python results pipeline.
- `scripts/ccd_pin.sh`: Pins a command to `N` physical cores (plus their SMT siblings) inside as few L3 domains (CCDs) as possible: `scripts/ccd_pin.sh [--smt on|off] [--print] N -- command [args...]` (Section 2).
- `reference-results/`: Anonymized reference measurements and hardware specs ([`reference-results/README.md`](reference-results/README.md)), including `expected.csv` (8-core / 16-thread one-CCD medians matching `tab:edits` and `tab:positioning`), `prior-baselines.csv`, `phone-verify.csv`, and `mac-m4pro/`.
- `scripts/baselines/`: Pinned same-hardware baseline harnesses:
  - `run-all.sh`, `flock-sha256.sh`, `binius64-sha256.sh`, `binius64-jpeg.sh`, `binius64-jpeg/` ([`scripts/baselines/README.md`](scripts/baselines/README.md)): upstream Flock SHA-256, Binius64 SHA-256, and Binius64-JPEG (`192x192` crop) baselines.
  - `zkvm/` ([`scripts/baselines/zkvm/README.md`](scripts/baselines/zkvm/README.md)): SP1 6.10.0, OpenVM 2.1.0, and Jolt (`fe1cc67`, plain and ZK) crop baselines.
  - `prior/` ([`scripts/baselines/prior/README.md`](scripts/baselines/prior/README.md)): VerITAS Mode 1/2, HyperVerITAS, VIMz, and Trust Nobody (TilesProof) reproduction scripts, opt-in via `PRIOR=1` or `PRIOR_ONLY=1` in `run-all.sh`.

## 2. Hardware and Software Requirements

### Hardware

Verbatim is a **CPU-only** proof system (x86-64 AVX-512/AVX2 and ARM64 NEON/Apple silicon); no GPU or CUDA environment is required or shipped.

**Evaluation configuration.** The headline numbers use **8 physical cores / 16 threads pinned inside one 8-core CCD (one 32 MB L3 domain)** of an AMD EPYC 9755 (AVX-512 or AVX2 build) or EPYC 7763 (AVX2), which matches a consumer 8-core desktop processor (the EPYC cores run at lower clocks, so the numbers are conservative). Runs with 16 cores (2 CCDs or all CCDs) are secondary, and the core-scaling series uses 1 / 8 / 16 cores. Pin a command with `scripts/ccd_pin.sh`: `N` is the number of physical cores, `--smt on` (default) also uses the SMT siblings (`2N` CPUs, so set the thread count to `2N`), `--smt off` uses one thread per core, and `--print` only prints the chosen CPU list. The script reads the cache topology from sysfs and runs the command under `taskset`, so the allocation must contain whole CCDs (Linux only). On a machine with fewer cores, any thread count and placement work; only wall times change.

| Configuration | Recommended CPU | Peak Memory (RAM) | Disk Space | Notes |
|---|---|---|---:|---|
| **Reduced / Kick-the-tires** (`512x512` synthetic, `quick.sh`) | 4+ cores (x86-64 or aarch64) | **8 GB** (peak RSS ~1.2-1.5 GiB coeff edits, ~3.1 GiB resize) | ~4 GB | Runs on a standard laptop in under 10 minutes including build. |
| **Full-size 12.5 MP coefficient-domain edits** (`crop`, `grayscale`, `redact`, `rotate90`) | 8 physical cores / 16 threads in one CCD (x86-64 AVX-512/AVX2 or ARM64 NEON) | **4.8-5.7 GiB** default ZK (`FLOCK_LOW_MEMORY=0`, 16 GB RAM recommended); **3.5 GiB** with `FLOCK_LOW_MEMORY=3` (measured at 16 cores) | ~6 GB | Synthetic 12 MP / 30 MP coefficient edits peak at 3.4-3.6 / 6.8-7.2 GiB. `FLOCK_LOW_MEMORY=3` fits on an 8 GB host. |
| **Full-size 12.5 MP pixel-domain edits** (`halfscale`, `scale4`, `scale8`, `resize` RGB box, `tone`, `requant`) | 8 physical cores / 16 threads in one CCD | **11.5 GiB** half-scale, **5.4-6.9 GiB** `4x`/`8x`, **22.6-23.8 GiB** RGB box, tone, and requantization (default ZK); **7.9 / 16.2 GiB** half-scale / RGB box with `FLOCK_LOW_MEMORY=3` (16 cores) | ~6 GB | A 16 GB host runs half-scale and `4x`/`8x`; use a 32 GB host for RGB box, tone, and requantization (or 24 GB with `FLOCK_LOW_MEMORY=3`). |
| **Heavy 30 MP pixel-domain / 45.4 MP real camera** | 8+ physical cores (x86-64) | **22.1 GiB** (30 MP half-scale), **48.6-50.6 GiB** (30 MP RGB box / tone), **67.0-72.6 GiB** (45.4 MP Nikon Z 9 half-scale) | ~8 GB | Use a 64-96 GB server for 30 MP RGB box/tone and 45.4 MP half-scale. |
| **Standalone verification** (`verify-edit`, `verify-provenance`) | 1+ cores (x86-64, ARM64, or Android phone) | **0.62-0.81 GiB** (12.5 MP coeff edits, 1 thread); **0.84 / 1.24 GiB** (`2x` half-scale / RGB box) | ~2 GB | Runs on a laptop or phone without the original photo (`0.22-0.78 s` on 8c EPYC 9755; `1.11-3.11 s` on one phone core, see `reference-results/phone-verify.csv`). |
| **Apple silicon (macOS)** | M-series, 8 performance cores for the headline | 24 GB for the full matrix | ~6 GB | `scripts/artifact/ci-macos.sh` (tests) and `scripts/artifact/mac-matrix.sh` (benchmark matrix); see Section 3.6 and [`README-macOS.md`](README-macOS.md). |

### Software

- **OS:** Linux (x86-64 or aarch64; tested on Ubuntu Linux kernels 6.8-7.0 and WSL2) or macOS (aarch64).
- **Rust toolchain:** Pinned to **Rust 1.99.1** (edition 2024; `profile = "minimal"`) via `rust-toolchain.toml` at the repository root and workspace roots (`verbatim/`, `flock/`), paired with committed `Cargo.lock` files for deterministic `--locked` builds. If `rustup` is installed, it selects `1.99.1` automatically; on offline hosts with another stable Rust $\ge 1.85$ preinstalled, override with `RUSTUP_TOOLCHAIN=stable`.
- **Standard CLI tools:** `bash`, `/usr/bin/time` (GNU time, required by `full.sh` for OS-level peak RSS), `sha256sum`, `tar`, `gzip`; `taskset` (util-linux) and `python3` for `scripts/ccd_pin.sh` and the results scripts.
- **Optional (unit/conformance tests only):** `python3` with `Pillow` and `numpy` (only needed if running `cargo test` in `jpeg-ref` or `verbatim-jpeg`; **not** required by `gen-synthetic.sh`, `quick.sh`, `full.sh`, or `check-real.sh`).

## 3. Build Instructions

All release builds use `lto = "thin"` (set in `verbatim/Cargo.toml`). The workspace configuration `verbatim/.cargo/config.toml` sets `rustflags = ["-C", "target-cpu=native"]` so builds automatically target the host CPU's SIMD extensions (AVX-512 + VPCLMULQDQ + GFNI on modern Intel/AMD x86-64, AVX2 on older x86-64, or NEON + PMULL + SHA2 on ARM64).

> **Important:** Always run `cargo build` from inside `verbatim/` (as shown below) so Cargo picks up `verbatim/.cargo/config.toml`. Running `cargo --manifest-path verbatim/Cargo.toml` from the repository root skips `verbatim/.cargo/config.toml` and falls back to scalar portable kernels unless `RUSTFLAGS` is set explicitly. Setting `RUSTFLAGS` in the environment overrides `.cargo/config.toml`.

### 3.1 Native build (default, recommended)

```bash
cd verbatim
cargo build --release --locked \
  -p verbatim-jpeg --example prove-edit --example prove-crop --example verify-edit \
  -p verbatim-c2pa --bin extract-claim --bin verify-claim --bin verify-provenance --example gen-synthetic
```

On constrained or shared machines, limit build parallelism with `-j 4`.

### 3.2 AVX2-only builds (x86-64 without AVX-512)

Flock selects architecture kernels at compile time via `#[cfg(target_feature = ...)]`. Run from `verbatim/` with explicit `RUSTFLAGS` to build strictly for AVX2 (for example, AMD Zen 3 or Intel CPUs without AVX-512, or to benchmark the AVX2 path on an AVX-512 host):

- **AVX2 + VPCLMULQDQ (without GFNI, e.g., AMD Zen 3 / EPYC 7763 or EPYC 9755 AVX2 tier):**
  ```bash
  cd verbatim
  RUSTFLAGS="-C target-cpu=x86-64-v3 -C target-feature=+pclmulqdq,+vpclmulqdq,+vaes,+aes,+sha" \
    cargo build --release --locked \
    -p verbatim-jpeg --example prove-edit --example prove-crop --example verify-edit \
    -p verbatim-c2pa --bin extract-claim --bin verify-claim --bin verify-provenance --example gen-synthetic
  ```
- **AVX2 + VPCLMULQDQ + GFNI (e.g., Alder Lake / Zen 4-5 running AVX2 path):**
  ```bash
  cd verbatim
  RUSTFLAGS="-C target-cpu=x86-64-v3 -C target-feature=+pclmulqdq,+vpclmulqdq,+gfni,+vaes,+aes,+sha" \
    cargo build --release --locked \
    -p verbatim-jpeg --example prove-edit --example prove-crop --example verify-edit \
    -p verbatim-c2pa --bin extract-claim --bin verify-claim --bin verify-provenance --example gen-synthetic
  ```
- **Baseline AVX2 + PCLMULQDQ (older x86-64 CPUs without VPCLMULQDQ or GFNI):**
  ```bash
  cd verbatim
  RUSTFLAGS="-C target-cpu=x86-64-v3 -C target-feature=+pclmulqdq,+aes,+sha" \
    cargo build --release --locked \
    -p verbatim-jpeg --example prove-edit --example prove-crop --example verify-edit \
    -p verbatim-c2pa --bin extract-claim --bin verify-claim --bin verify-provenance --example gen-synthetic
  ```

Note on BLAKE3 runtime dispatch: the `blake3` crate dispatches to AVX-512 at runtime when running on an AVX-512 CPU even if `RUSTFLAGS` targets `x86-64-v3`. On an AVX2-only CPU, BLAKE3 automatically uses its AVX2 assembly backend. When benchmarking inside the `flock/` workspace directly on an AVX-512 host, `--features blake3/no_avx512` restricts BLAKE3 to AVX2.

### 3.3 ARM64 (`aarch64`) build

On an `aarch64` host (e.g., AWS Graviton / Neoverse-N1/N2/V1 or Apple silicon), the default native build enables NEON, PMULL (`aes`), and hardware SHA-256 (`sha2`):

```bash
cd verbatim
cargo build --release --locked \
  -p verbatim-jpeg --example prove-edit --example prove-crop --example verify-edit \
  -p verbatim-c2pa --bin extract-claim --bin verify-claim --bin verify-provenance --example gen-synthetic
```

To target a specific ARM64 server CPU explicitly (for example, Neoverse-N1):

```bash
cd verbatim
RUSTFLAGS="-C target-cpu=neoverse-n1" \
  cargo build --release --locked \
  -p verbatim-jpeg --example prove-edit --example prove-crop --example verify-edit \
  -p verbatim-c2pa --bin extract-claim --bin verify-claim --bin verify-provenance --example gen-synthetic
```

Or portable ARMv8-A + crypto:

```bash
cd verbatim
RUSTFLAGS="-C target-cpu=generic -C target-feature=+neon,+aes,+sha2" \
  cargo build --release --locked \
  -p verbatim-jpeg --example prove-edit --example prove-crop --example verify-edit \
  -p verbatim-c2pa --bin extract-claim --bin verify-claim --bin verify-provenance --example gen-synthetic
```

On Apple silicon (macOS, `aarch64-apple-darwin`) the same commands work unchanged. The target enables NEON, PMULL (`aes`), `sha2`, and `sha3` for every `target-cpu`, so the prover takes the same compile-time NEON/PMULL kernels as on aarch64 Linux; the SME2 BLAKE3 kernel (M4 and later) and performance/efficiency core counts are detected at run time via `sysctl`. For reproducible builds pin the CPU explicitly: `RUSTFLAGS="-C target-cpu=apple-m1"` for CI (runs on every M-series chip) and `RUSTFLAGS="-C target-cpu=apple-m4"` for an M4 / M4 Pro.

### 3.4 Feature Flags and Runtime Controls

- **Cargo features (in `flock-core` / `flock-prover`):**
  - Default features are used for all artifact builds (`FsChallenger` Fiat-Shamir transcript, OS randomness via `getrandom`, BLAKE3 Merkle commitments).
  - `hash-count`, `mul-count`: optional atomic operation counters for verifier micro-benchmarks.
  - `unsound-challenger`, `zk-test-aids`: dev-dependency test features only (used exclusively by unit/coupling tests; the CLIs always use Fiat-Shamir `FsChallenger` and fresh OS randomness).
- **Runtime environment variables:**
  - `RAYON_NUM_THREADS=<N>`: thread count for proving and verifying (`full.sh --threads` sets it; the headline uses 16 threads on 8 pinned cores).
  - `FLOCK_LOW_MEMORY={0,1,2,3}`: memory/speed trade-off level (default `0`). `FLOCK_LOW_MEMORY=3` lowers 12.5 MP ZK peak RSS from `4.87 GiB` to `3.46 GiB` (quarter crop, `0.70 s` -> `2.24 s` prove), from `11.47 GiB` to `7.92 GiB` (`2x` half-scale, `1.34 s` -> `3.12 s`), and from `22.80 GiB` to `16.21 GiB` (`2x` RGB box, `2.81 s` -> `5.99 s`, measured on 16 cores across all CCDs in `tab:memory`) while emitting identical proof sizes. Levels `>= 1` enable streaming commit (`FLOCK_STREAM_COMMIT=1` enables it alone).
  - `FLOCK_HUGEPAGES=0`: disables `MADV_HUGEPAGE` advice (recommended on Linux aarch64 at $\ge 32$ threads to avoid kernel THP fault contention).
  - `FLOCK_SCRATCH_RETAIN=0`: releases prover scratch pools between repeated proofs.
  - `CORPUS_DIR=<path>`: directory containing real camera photos for `check-real.sh` and tests (default: `corpus/real`).

### 3.5 Docker (Functional Checks Only)

The container is for functional checks only (build, tests, tamper rejection, proof sizes and digests). Reproduce every timing and memory number natively on the host with `scripts/ccd_pin.sh`, since a container can change the CPU target, the core placement and huge-page behaviour.

A self-contained container definition is provided in [`docker/Dockerfile`](docker/Dockerfile) (Ubuntu 24.04, pinned Rust `1.99.1` via `rustup`, GNU `/usr/bin/time`, `python3`, non-root user `evaluator`, including `reference-results/`). The image compiles all release binaries with `--locked` during `docker build`, so no network access is needed at run time:

```bash
# Build from the repository root (adjust CARGO_BUILD_JOBS as needed):
docker build -f docker/Dockerfile --build-arg CARGO_BUILD_JOBS=4 -t verbatim-artifact .

# Run the kick-the-tires suite completely offline:
docker run --rm --network=none verbatim-artifact

# Regenerate LaTeX tables offline from reference-results/expected.csv:
docker run --rm --network=none -v "$PWD/results:/workspace/results" verbatim-artifact \
  python3 scripts/artifact/make-tables.py --medians reference-results/expected.csv --out-dir results/tables

# Run full.sh interactively with a mounted output directory:
docker run --rm --network=none -v "$PWD/results:/workspace/results" verbatim-artifact \
  bash scripts/artifact/full.sh --skip-build --threads 16 --reps 3 --skip-resize
```

To build a portable AVX2 image rather than targeting the build host's native ISA, pass `--build-arg RUSTFLAGS="-C target-cpu=x86-64-v3 -C target-feature=+pclmulqdq,+vpclmulqdq,+vaes,+aes,+sha"`.

### 3.6 Apple silicon (macOS)

Requirements: the Xcode Command Line Tools (linker and `python3`) and `rustup`; `ci-macos.sh` installs `rustup` and the pinned toolchain when they are missing. GNU `time` is not needed. See [`README-macOS.md`](README-macOS.md) for the step-by-step walkthrough.

```bash
# Build and run the crate test suites (GitHub-hosted M1 runner: 3 cores, 7 GB):
RUSTFLAGS="-C target-cpu=apple-m1" bash scripts/artifact/ci-macos.sh --test-threads 2

# Full benchmark matrix on an M4 Pro (default RUSTFLAGS="-C target-cpu=apple-m4"):
bash scripts/artifact/mac-matrix.sh --estimate-only   # print the plan and time estimate
bash scripts/artifact/mac-matrix.sh --quick           # smoke test, a few minutes after the build
bash scripts/artifact/mac-matrix.sh                   # full matrix, a few hours
```

`mac-matrix.sh` proves and verifies quarter crop, grayscale, redaction, and (12 MP-class inputs only) $2\times$ downscale on synthetic `4000x3000` and `6000x5000` 4:2:0 inputs (and `corpus/real/pixel10-1.jpg` when present), in ZK and clear mode, at performance-core and all-core thread counts plus a 1/2/4/8-thread scaling series. Each cell takes 1 warm-up and 5 timed runs, with every proof checked by a separate `verify-edit` process. Reference M4 Pro outputs are archived in `reference-results/mac-m4pro/`.

## 4. Kick-the-Tires Run (< 10 Minutes on a 4-Core / 8 GB Laptop)

Run the self-contained smoke test from the repository root:

```bash
bash scripts/artifact/quick.sh --threads 4 --jobs 4
```

This script performs 18 checks (12 positive + 6 negative):
1. Builds all required release binaries and examples (`prove-edit`, `prove-crop`, `verify-edit`, `extract-claim`, `verify-claim`, `verify-provenance`, `gen-synthetic`) with `--locked`.
2. Generates synthetic baseline JPEGs at `512x512` (both 4:2:0 and 4:2:2) signed with a fresh throw-away ES256 key and embedded C2PA v2 `c2pa.hash.data` manifests, plus `test-ca.pem`.
3. Extracts each file's public C2PA claim via `extract-claim`.
4. Proves and verifies **6 edit configurations** in both **clear (`--profile fast`)** and **zero-knowledge (`--zk`)** modes (12 positive checks):
   - `crop-420` (`128,128,256,256`) on 4:2:0
   - `grayscale-420` (whole image) on 4:2:0
   - `redact-420` (`192,192,128,128`) on 4:2:0
   - `halfscale-420` (`--resize 2 --filter halfscale`) on 4:2:0
   - `resize2-420` (`--resize 2 --filter box`) on 4:2:0
   - `crop-422` (`128,128,256,256`) on 4:2:2
5. Confirms for every positive case that:
   - `prove-edit` succeeds and its public SHA-256 digest equals the C2PA manifest's hard-binding asset hash;
   - standalone `verify-edit` accepts the proof, statement JSON, and edited JPEG without the original file;
   - standalone `verify-provenance --trust test-ca.pem` accepts the full provenance chain (`accepted (trusted)`).
6. Runs **6 negative security checks** verifying rejection of:
   - a 1-bit flip inside the ZK proof bundle (`verify-edit --mode zk` rejects);
   - a 1-bit flip inside the edited JPEG payload (`verify-edit --mode zk` rejects);
   - a cross-file C2PA claim mismatch (`verify-provenance` rejects);
   - an unanchored claim without `--trust` or `--allow-untrusted` (`verify-provenance` rejects by default);
   - a cross-filter policy mismatch (`verify-edit`/`verify-provenance` reject a half-scale proof when `--filter box` is required, and vice versa);
   - a proof-mode downgrade (`verify-edit --mode zk` and default `verify-provenance` reject a clear `fast` proof).
7. Prints a PASS/FAIL summary table and exits `0` iff all 18/18 checks pass.

**Reference measured timings (`--size 512x512 --threads 4 --jobs 4`, x86-64 native SIMD):**
- Total wall time: **~3.5-4 min** including a clean release build (~106 s build + ~100 s for all 18 checks).
- Per-edit ranges:
  - Coefficient-domain edits (`crop-420`, `grayscale-420`, `redact-420`, `crop-422`): **0.40-0.52 s** prove (clear), **0.45-0.54 s** prove (ZK), **50-78 ms** in-process verify, **344-355 KB** clear / **620-674 KB** ZK proof, **1.20-1.43 GiB** peak RSS.
  - Pixel-domain downscales (`halfscale-420`, `resize2-420`): **~0.8-2.4 s** prove, **~70-104 ms** in-process verify, **~420 KB** clear / **~750 KB** ZK proof, **~2.0-3.1 GiB** peak RSS.
  - All 18/18 checks (12 positive + 6 negative) **PASS** with `digest = match`.

## 5. Paper Claims to Artifact Reproduction Mapping

### 5.1 Claims-to-Results Table (Every Paper Table and Figure)

Every table and figure in the paper is accounted for below. Headline commands run under `scripts/ccd_pin.sh N -- <command>`. Anonymized reference CSVs are provided in [`reference-results/`](reference-results/README.md).

| Paper Element | Claim / Result Covered | Script / Command | Expected Runtime | Target Hardware |
|---|---|---|---|---|
| **Table 1** (`tab:positioning`, Sec. 1): Verbatim 30 MP rows | ZK quarter crop (`1.89 s`, `6.8 GiB`, `931 KB`) and full-frame $2\times$ half-scale (`5.64 s`, `22.1 GiB`, `1,056 KB`) on synthetic 30 MP (`6000x5000` 4:2:0); reference in `reference-results/expected.csv` | `bash scripts/artifact/gen-synthetic.sh --sizes 6000x5000 --samplings 420 && bash scripts/ccd_pin.sh 8 -- bash scripts/artifact/full.sh --skip-build --threads 16 --warmup 1 --reps 5 --configs zk --file corpus/synthetic/synth-6000x5000-420.jpg --exclude 2:1634 --crop 1488,1248,3008,2512 --edits crop,halfscale --out-csv results/table1-30mp.csv` | ~5 min | 8 cores / 16 threads in 1 CCD, $\ge 32\text{ GB}$ RAM |
| **Table 1** (`tab:positioning`, Sec. 1): prior-work rows | Same-hardware reproduction of VerITAS Mode 1/2, HyperVerITAS, VIMz, and Trust Nobody (TilesProof-MT); reference in `reference-results/prior-baselines.csv`. Rows marked `*` (ZK-IMG, TilesProof-C2PA, ZK-JPEG) are reported from their papers (no public runnable artifact for those rows) | `PRIOR_ONLY=1 bash scripts/baselines/run-all.sh` (all systems, 8c/16T in 1 CCD), or `bash scripts/baselines/prior/<system>/run.sh`; smallest smoke run: `SIZES=1MP` with one edit per system (see [`scripts/baselines/prior/README.md`](scripts/baselines/prior/README.md)) | 1 MP smoke ~10 min/system + first build; 12-30 MP: ~15 min to 2.3 h per edit | x86-64, 8 cores in 1 L3 domain, 256 GB RAM (~530 GB for VerITAS Mode 2 grayscale/blur at 30 MP), network access |
| **Table 2** (`tab:decode-cost`, Sec. 5) | Standalone Boolean R1CS constraint and witness-bit counts per JPEG decode stage (MCU scan, token batch, 14/16-bit IDCT, colour conversion, pixel stage) | `(cd circuits-entropy && cargo run --release --locked --bin counts)` and `(cd circuits-pixel && cargo run --release --locked --bin report_counts)` | < 1 min (after build) | 4+ cores, 4 GB RAM (any laptop) |
| **Table 3** (`tab:protocol`, Sec. 7) & **Table 8** (`tab:decode-domains`, App. C.1) & **Figures 1-5** (`fig:system`, `fig:binding-layout`, `fig:circuit`, `fig:edit-paths`, `fig:zk-flow`) | Protocol specification summary, circuit table domains, and conceptual TikZ system/circuit/ZK diagrams | Non-empirical specification tables and conceptual diagrams (no data-generation script) | n/a | n/a |
| **Table 4** (`tab:edits`, Sec. 7) | 12.5 MP ZK & clear proving, verify, proof size, RSS, and setup across 12 edits (`crop`, `grayscale`, `redact`, `rotate90`, `halfscale`, `resize`, `scale4`, `scale8`, `tone`, `crophalfscale`, `cropresize`, `requant`) on 3 x86-64 tiers (EPYC 9755 AVX-512, EPYC 9755 AVX2 build, EPYC 7763 AVX2), synthetic 12 MP / 30 MP, and C2PA cameras; reference in `reference-results/expected.csv` | `bash scripts/ccd_pin.sh 8 -- bash scripts/artifact/full.sh --threads 16 --warmup 1 --reps 5 --configs fast,zk --edits crop,grayscale,redact,rotate90,halfscale,resize,scale4,scale8,tone,crophalfscale,cropresize,requant` (defaults to synthetic `3072x4080`; pass `--file <photo.jpg> --exclude <excl>` for a real capture; use `check-real.sh --prove` for the camera rows; see Section 3.2 for AVX2 build) | ~20-40 min (~5-8 min with `--skip-resize`) | 8 cores / 16 threads in 1 CCD, $\ge 16\text{ GB}$ RAM coeff / $\ge 32\text{ GB}$ 12.5 MP pixel / $\ge 96\text{ GB}$ 45.4 MP Nikon half-scale |
| **Table 5** (`tab:compat`, Sec. 8) | Compatibility across the **23-file C2PA camera corpus** (`20/23` accepted end-to-end, `20/20` half-scale, `19/20` RGB box, `1` pre-upload modified, `1` invalid COSE signature, `1` progressive `SOF2`) | `bash scripts/artifact/check-real.sh` (runs `extract-claim` + `prove-edit --check-only` over all files present in `corpus/real/`; pass `--prove --threads 16` for full proofs) | < 1 min (`--check-only`); ~15-30 min (`--prove`) | 4+ cores, 4 GB RAM (`--check-only`); 8-16 cores, $\ge 16\text{ GB}$ RAM (`--prove`; 96 GB for 45.4 MP half-scale) |
| **Tables 6 & 7** (`tab:app-proximity`, `tab:app-soundness`, App. A) | Unique-decoding RS parameter check for $m \in [22, 37]$ and per-site soundness / PoW grinding schedule ($m = 33$) | `(cd flock && cargo run --release --locked -p flock-prover --example gen_ligerito_configs)` | < 1 min (after build) | 4+ cores, 4 GB RAM (any laptop) |
| **Table 9** (`tab:downscale-cost`, App. C.3) | Downscale and re-encoding Boolean R1CS constraint and witness-bit counts (`C_0 = I` R1CS) | `(cd circuits-pixel && cargo run --release --locked --bin report_encode_counts && cargo run --release --locked --bin report_resize_counts)` | < 1 min (after build) | 4+ cores, 4 GB RAM (any laptop) |
| **Table 10** (`tab:platforms` / `tab:scaling` / `tab:memory`, App. C.2) | Hardware tiers, 12.5 MP core scaling (1, 8, 16 cores on 2 CCDs, 16 cores across all CCDs), and `FLOCK_LOW_MEMORY=3` RSS reduction (`3.46 / 7.92 / 16.21 GiB`) | Scaling: `for n in 1 8 16; do bash scripts/ccd_pin.sh $n -- bash scripts/artifact/full.sh --skip-build --threads $((2*n)) --reps 5 --configs fast,zk --edits crop,halfscale,resize --out-csv results/scaling-$n.csv; done`. Low-memory: `for L in 0 2 3; do bash scripts/ccd_pin.sh 8 -- env FLOCK_LOW_MEMORY=$L bash scripts/artifact/full.sh --skip-build --edits crop,halfscale,resize --configs zk --threads 16 --reps 3 --out-csv results/lowmem-$L.csv; done` | ~30-60 min | EPYC 9755 or multi-core x86-64 host, $\ge 32\text{ GB}$ RAM |
| **Table 11** (`tab:verify-cost` / `tab:zkvm`, App. C.2) & Binius64-JPEG (`192x192`, App. C.2) | Standalone verifier cost at 1T/4T on EPYC 9755 and Neoverse-N1 (`0.62-1.24 GiB`), general-purpose zkVM crop baselines (Jolt, ZK Jolt, SP1 6.10.0, OpenVM 2.1.0), Binius64-JPEG `192x192` comparison, and upstream Flock/Binius64 SHA-256 micro-baselines | Verifier 1T/4T: run `RAYON_NUM_THREADS=1` and `4` on `verify-edit` (or `full.sh --threads 1`). zkVMs: `bash scripts/baselines/zkvm/build.sh` then `SYSTEM=sp1\|openvm\|jolt ... bash scripts/baselines/zkvm/run.sh` ([`scripts/baselines/zkvm/README.md`](scripts/baselines/zkvm/README.md)). Binius64-JPEG: `bash scripts/baselines/binius64-jpeg.sh <crop192.jpg>`. SHA-256: `bash scripts/baselines/run-all.sh` | Verifier: ~2 min; Binius64-JPEG: ~2 min; zkVMs: ~14-20 min per proof (~10 min build) | Verifier: any x86-64/ARM64 host ($\ge 4\text{ GB}$); zkVMs: 8c/16T EPYC 9755, $\ge 128\text{ GB}$ RAM, network access |
| **Table 12** (`tab:extra-eval`, App. C.2) | 30 MP full-frame pixel edits (`halfscale`, `resize`, `tone`, `scale4`, `scale8`) and Android phone 1-thread `verify-edit` timings (Pixel 8a, Pixel 10; reference in `reference-results/phone-verify.csv`) | 30 MP: `bash scripts/ccd_pin.sh 8 -- bash scripts/artifact/full.sh --skip-build --threads 16 --warmup 1 --reps 5 --configs zk --file corpus/synthetic/synth-6000x5000-420.jpg --exclude 2:1634 --edits halfscale,resize,tone,scale4,scale8 --out-csv results/extra-30mp.csv`. Phone: `scripts/artifact/phone/build.sh` + `adb shell` `run_phone.sh` | 30 MP: ~15 min; Phone: ~5 min | 30 MP RGB box/tone: 8c/16T, $\ge 64\text{ GB}$ RAM; Phone: Android `aarch64` device + `adb` |
| **Functional & security negative checks** | End-to-end positive prove/verify, C2PA digest binding, lossless rotation parity with `jpegtran -perfect`, tamper/claim-swap/trust-anchor/TSA/filter/mode-downgrade rejection, and full crate test suites | `bash scripts/artifact/quick.sh --threads 4 --jobs 4`; rotation check: `bash scripts/artifact/check-rotate.sh <in.jpg>`; crate tests: `bash scripts/artifact/ci-macos.sh` (Linux or macOS) or `(cd verbatim && cargo test --profile ci --locked)` | < 5 min (`quick.sh` incl. build); ~2 min (`check-rotate.sh`); ~10-20 min (all crate tests) | 4+ cores, 8 GB RAM (any laptop or Docker container) |

### 5.2 Command and Expected-Output Reference

| Paper Claim | Command(s) | Expected Output Pattern |
|---|---|---|
| **Functional: Coefficient-domain edits (crop, grayscale, redaction, rotate) prove & verify in clear and ZK modes** | `bash scripts/artifact/quick.sh` (reduced `512x512`) or `prove-edit <in.jpg> --exclude <excl> [--covered-len N] [--boxes B] (--crop ... \| --grayscale \| --redact ... \| --rotate 90\|180\|270) [--zk] --out edited.jpg --proof-out p.proof` followed by `verify-edit p.proof p.proof.json edited.jpg --mode <zk\|fast\|secure_zk>` | `prove-edit` prints `verify: ... (accepted)` and `edited file: ... (decodes to the expected edited blocks)`; `verify-edit` requires explicit `--mode`, prints `accepted`, and exits `0`. Clear proofs are deterministic across runs/architectures; ZK proofs differ per run. |
| **Functional: Pixel-domain edits (downscale `2x`/`4x`/`8x`, tone curve, requantize) prove & verify in clear and ZK modes** | `prove-edit <in.jpg> --exclude <excl> [--covered-len N] [--crop ...] (--resize 2 --filter halfscale\|box \| --resize 4\|8 --filter halfscale \| --tone SPEC \| --requantize Q) [--zk] --out edited.jpg --proof-out p.proof` followed by `verify-edit p.proof p.proof.json edited.jpg --mode zk [--filter halfscale\|box]` | `prove-edit` prints `edit: ...`, `verify: ... (accepted)`; `verify-edit` prints `accepted` and exits `0`. Whole-image half-scale supports 4:2:0, 4:2:2, and 4:4:4 up to committed size $m \le 37$; RGB box supports 4:2:0 and 4:4:4 with positive even dimensions and 4:2:2 with dimensions divisible by 16. |
| **Functional: Public digest equals C2PA manifest hard-binding hash & hardened end-to-end provenance verification** | `extract-claim <in.jpg> claim.c2pa-claim` followed by `verify-provenance p.proof p.proof.json edited.jpg claim.c2pa-claim --trust <ca.pem> [--tsa-trust <tsa.pem>]` | `extract-claim` prints `asset hash (sha256): <H>` (or `binding: c2pa.hash.boxes` + `primary_box[i]`) and `exclusions: <E>` (plus `covered range: 0..<N>` for `multi-asset`); `prove-edit` prints matching `digest` / `box_digest[i]`; `verify-provenance` enforces `--mode zk` by default, RFC 5280 CA/leaf checks, and optional RFC 3161 `sigTst`/`sigTst2` timestamp validation (`--tsa-trust`), printing `trust anchor: anchored` and `accepted (trusted)`. |
| **Functional: Tampered proofs, tampered edited outputs, mismatched claims, mode/filter downgrades, expired leaves without verified TSA, and unanchored chains are rejected** | Covered automatically by `scripts/artifact/quick.sh` (6 negative CLI checks) and by `(cd verbatim && cargo test --profile ci -j 4 --locked -p verbatim-jpeg --test it layout_security:: -- --test-threads=1)` and `(cd verbatim && cargo test --profile ci -j 4 --locked -p verbatim-c2pa -- --test-threads=1)` | Every tampered proof, tampered edited JPEG, cross-file claim swap, clear-proof downgrade under `--mode zk`, wrong `--filter`, exclusion-overshoot header, expired leaf without `--tsa-trust`, and default unanchored `verify-provenance` invocation exits non-zero with `REJECTED` on stderr. All crate test suites pass with zero failures (over 1,000 tests across all packages). |
| **Performance: Full-size 12.5 MP (`3072x4080`) prove time, verify time, proof size, and peak memory** | `bash scripts/artifact/gen-synthetic.sh` then `bash scripts/ccd_pin.sh 8 -- bash scripts/artifact/full.sh --threads 16 --reps 5` (use `--skip-resize` on 16 GB machines, or `FLOCK_LOW_MEMORY=3` for lower RSS) | Writes `results/full-results.csv` with `setup_s`, `witgen_s`, `prove_s`, `verify_inproc_s`, `verify_cli_s`, `proof_bytes`, `prover_peak_rss_kib`, `verifier_peak_rss_kib`, `digest_match=yes`, `status=PASS`. Reference 8c/16T one-CCD medians on `pixel10-1.jpg` (EPYC 9755 AVX-512, ZK, `reference-results/expected.csv` & paper `tab:edits`): quarter crop `1.39 s` prove (`0.31 s` verify, `858 KB`, `4.8 GiB`); grayscale `1.44 s`; redaction `1.47 s`; rotate $90^\circ$ `1.47 s`; $2\times$ half-scale `2.85 s` (`0.45 s` verify, `965 KB`, `11.5 GiB`); $2\times$ RGB box `6.58 s` (`0.78 s` verify, `950 KB`, `22.7 GiB`); $4\times$/$8\times$ scaled IDCT `1.94`/`1.54 s`; contrast $3/2$ `7.17 s`; requantize Q75 `6.82 s`. EPYC 9755 AVX2 build: `1.68 / 3.39 / 7.73 s`; EPYC 7763 AVX2: `3.01 / 6.09 / 13.50 s`; Neoverse-N1 (8c): `2.63 / 5.60 / 12.36 s`. |
| **Compatibility: 23-file real-camera C2PA corpus** | Download public files per [`corpus/SOURCES.md`](corpus/SOURCES.md) into `corpus/real/` (verify with `(cd corpus/real && sha256sum -c --ignore-missing ../real.sha256)`) and run `bash scripts/artifact/check-real.sh` | Prints per-file verdict table (`results/real/real-verdicts.tsv`): **20 / 23 accepted** with exact `extract-claim` vs. `prove-edit --check-only` SHA-256 match (`20/20` pass `--resize 2 --filter halfscale`, `19/20` pass `--resize 2 --filter box`, declining only the `4:2:2` Nikon Z 9 box-hash capture whose height is not a multiple of 16), **1 rejected by digest mismatch** (`leica-m11p-fw2.6.1-cc0.jpg`, modified pre-upload), **1 rejected by invalid C2PA COSE signature** (`apple-iphone12-iptc.jpg`), and **1 rejected** for progressive `SOF2` (`dw-vita-progressive.jpg`). |

### 5.3 Results Pipeline: Parsing Logs, Checking Tolerances, and Regenerating Paper Tables

Three zero-dependency Python 3 standard-library scripts automate post-processing from raw `full.sh` / `check-real.sh` logs to tolerance verification and LaTeX paper tables. Each step completes in **< 1 second**.

1. **Parse raw logs into tidy per-run and median CSVs** (expected runtime: `< 1 s`):
   ```bash
   python3 scripts/artifact/parse-results.py results/full-logs results/real \
     --platform "EPYC 9755 8c (AVX-512)" \
     --runs-out results/runs.csv \
     --medians-out results/medians.csv \
     --compat-out results/compat.csv
   ```
   Parses `setup:`, `witness generation:`, `prove:`, `verify:` (and standalone `verify (setup included):`), `proof bytes:`, and `/usr/bin/time -v` `Maximum resident set size` across all `*.prove.log` files (excluding `warmup*` runs from medians by default) and aggregates medians per `(platform, image, geometry, edit, mode, low_memory)`.

2. **Check measured medians against reference expectations** (expected runtime: `< 1 s`):
   ```bash
   python3 scripts/artifact/check-expected.py \
     --measured results/medians.csv \
     --expected reference-results/expected.csv
   ```
   Compares every matched `(platform, image, geometry, edit, mode, low_memory)` row against [`reference-results/expected.csv`](reference-results/expected.csv) using default tolerances of **$\pm 25\%$ on wall-clock times**, **$\pm 15\%$ on peak RSS**, and **exact equality on `proof_bytes`**, printing a per-row `PASS`/`FAIL`/`NO_REF` table and exiting `0` iff no checked row fails. `reference-results/expected.csv` holds the **8-core / 16-thread one-CCD** headline medians (`EPYC 9755 8c (AVX-512)`, `EPYC 9755 8c (AVX2+VPCLMUL)`, `EPYC 7763 8c (AVX2)`) for `pixel10-1.jpg` and the synthetic `4000x3000` / `6000x5000` 4:2:0 inputs. Because `proof_bytes` and proving cost depend on the exact JPEG byte stream, runs on other `3072x4080` inputs (`synth-3072x4080-{420,422}.jpg` or `pixel10-2025jul-single.jpg`) report `NO_REF` rather than colliding with `pixel10-1.jpg`. Pass `--ignore-platform` on different CPU models or thread counts, `--strict-missing` to fail on unmatched rows, or adjust `--time-tol` / `--rss-tol` as needed.

3. **Regenerate LaTeX evaluation tables into `results/tables/`** (expected runtime: `< 1 s`):
   ```bash
   python3 scripts/artifact/make-tables.py \
     --medians results/medians.csv \
     --compat results/compat.csv \
     --out-dir results/tables
   ```
   Writes LaTeX `talltblr` fragments matching the paper's evaluation tables (`tab-edits.tex`, `tab-platforms.tex`, `tab-memory.tex`, `tab-synthetic.tex`, `tab-compat.tex`). Evaluators without multi-tier server hardware can pass `--medians reference-results/expected.csv` directly to regenerate the reference LaTeX tables offline.

4. **Quick offline smoke test of the pipeline on fabricated fixtures** (expected runtime: `< 1 s`):
   ```bash
   python3 scripts/artifact/parse-results.py scripts/artifact/fixtures/full-logs scripts/artifact/fixtures/real \
     --runs-out results/fixture-runs.csv --medians-out results/fixture-medians.csv --compat-out results/fixture-compat.csv
   python3 scripts/artifact/check-expected.py --measured results/fixture-medians.csv --expected reference-results/expected.csv
   python3 scripts/artifact/make-tables.py --medians results/fixture-medians.csv --compat results/fixture-compat.csv --out-dir results/tables
   ```
   (Because the fabricated fixture logs carry a `16c` platform label and an earlier synthetic crop geometry, `check-expected.py` reports `NO_REF` and exits `0`; pass `--medians reference-results/expected.csv` to `make-tables.py` to generate tables from the frozen 8-core reference data.)

## 6. Synthetic Corpus Generation

To generate the default synthetic corpus (`512x512`, `1024x1024`, and `3072x4080`, both 4:2:0 and 4:2:2, each carrying a baseline camera JPEG profile with standard ITU-T T.81 Annex K Huffman tables, no restart markers, EXIF APP1, trailing bytes, and an ES256-signed C2PA v2 `c2pa.hash.data` manifest in APP11):

```bash
bash scripts/artifact/gen-synthetic.sh --out-dir corpus/synthetic
```

This creates:
- `corpus/synthetic/synth-512x512-{420,422}.jpg`
- `corpus/synthetic/synth-1024x1024-{420,422}.jpg`
- `corpus/synthetic/synth-3072x4080-{420,422}.jpg`
- `corpus/synthetic/test-ca.pem` (the throw-away self-signed ES256 test CA generated on the spot)
- `corpus/synthetic/manifest.tsv` (dimensions, subsampling, sizes, exclusion ranges, and SHA-256 asset hashes)

Pass `--sizes 512x512` to generate only the reduced laptop size, or `--cross-paper` (equivalently `SIZES="1152x864 2048x1536 4000x3000 6000x5000" SAMPLINGS=420`) for the shared cross-paper 4:2:0 geometries.

## 7. Obtaining and Checking the Real Camera Corpus (23 Files)

The evaluation corpus comprises **23 real-world C2PA-signed JPEG files** across Google Pixel 10/10 Pro/10a, Canon EOS R1, Nikon Z6 III/Z 9, Truepic Lens, Leica M11-P, Apple iPhone 12 mini, Sony Alpha 7S III, Fujifilm X-H2S, and DW VITA. Because the photographs are third-party works, they are **not** included in this repository (`corpus/real/` is git-ignored). Instead:

- [`corpus/real.sha256`](corpus/real.sha256) pins the exact SHA-256 digest of all 23 files.
- [`corpus/SOURCES.md`](corpus/SOURCES.md) lists each file's vendor/firmware, public download URL, licence/terms, geometry, hard-binding type (`c2pa.hash.data`, primary-part `c2pa.hash.multi-asset`, or `c2pa.hash.boxes`), and expected verdict.

### Expected Verdicts Across the 23-File Corpus

- **20 / 23 accepted end-to-end** (`extract-claim` + `prove-edit --check-only` with exact SHA-256 digest match, covering `4:2:0`, `4:2:2`, and `4:4:4`, Annex K and custom `DHT` tables, and `DRI`/`RST` restart intervals):
  - **9 / 9 Google Pixel 10 / 10 Pro / 10a** (`9.0-37.5 MP`, 4:2:0, `c2pa.hash.data` and primary-part `c2pa.hash.multi-asset`, including 2025-2026 firmwares with interior GPS EXIF exclusions).
  - **1 / 1 Canon EOS R1** (`24.0 MP`, 4:2:2, `c2pa.hash.data` with interior EXIF/XMP exclusions).
  - **5 / 5 Nikon Z6 III / Z 9** (`11.4-45.4 MP`, 4:2:2, covering `c2pa.hash.data`, `SOI`-prefix exclusions on `Ver.C2.01`/`Ver.C5.30`, and `c2pa.hash.boxes` on `Ver.A5.0d`).
  - **2 / 2 Truepic Lens** (`12.2 MP`, 4:2:0, `c2pa.hash.data` with `SOI`-prefix exclusions).
  - **1 / 1 Sony Alpha 7S III / Lightroom + CBC `libc2pa`** (`10.7 MP`, 4:4:4, `DRI=500`, custom `DHT`, `c2pa.hash.data`).
  - **1 / 1 Fujifilm X-H2S / Lightroom Classic** (`14.9 MP`, 4:4:4, `DRI=483`, custom `DHT`, `c2pa.hash.data`).
  - **1 / 2 Leica M11-P** (`leica-m11p-captureone.jpg`, `3.1 MP`, 4:4:4, Capture One custom `DHT`, `c2pa.hash.data`).
  - All 20 accepted files also pass whole-image `--resize 2 --filter halfscale` (`4:2:0`, `4:2:2`, and `4:4:4`; committed size `m <= 37`, up to the `45.4 MP` Nikon Z 9 at `67.0-72.6 GiB` peak RSS). The RGB box filter (`--resize 2 --filter box`) passes 19 of them, including all three `4:4:4` files, refusing only the `4:2:2` Nikon Z 9 box-hash capture whose height (`3592`) is not a multiple of 16.
- **3 / 23 not accepted (with exact reasons; 22 / 23 pass `prove-edit --check-only` JPEG layout checking)**:
  - **1 pre-upload modified file** (`leica-m11p-fw2.6.1-cc0.jpg`, `60.1 MP` 4:2:2): passes structural layout checking (`extract-claim` and `prove-edit --check-only`), then fails provenance digest matching because the public upload's bytes do not match its signed `c2pa.hash.data` digest (matching `c2pa-rs`).
  - **1 file with an invalid upstream COSE signature** (`apple-iphone12-iptc.jpg`, `12.2 MP` 4:2:0, `DRI=252`, Annex K): passes `prove-edit --check-only` and exact SHA-256 digest matching, then fails `extract-claim` signature verification because the upstream IPTC prototype carries an invalid PS256 COSE signature.
  - **1 file with progressive multi-scan encoding (`SOF2`)**: `dw-vita-progressive.jpg` (`4.5 MP` 4:4:4, 7 scans), the sole JPEG-codestream rejection.

### How to download, verify digests, and check compatibility

1. Download any or all of the public files listed in [`corpus/SOURCES.md`](corpus/SOURCES.md) into `corpus/real/` (or any directory pointed to by `CORPUS_DIR`) using the exact filenames in `corpus/real.sha256` (e.g., `curl -L -o corpus/real/<file> "<URL>"`). Three private Pixel 10 originals (`pixel10-1..3.jpg`) are not publicly redistributed; the six public Pixel 10/10 Pro/10a files in `corpus/SOURCES.md` provide drop-in public equivalents (including `pixel10-2025jul-single.jpg` at the same `3072x4080` 4:2:0 geometry).
2. Verify exact SHA-256 digests against the reference manifest:
   ```bash
   (cd corpus/real && sha256sum -c --ignore-missing ../real.sha256)
   ```
3. Run the automated compatibility and verdict script over every listed file present in `corpus/real/`:
   ```bash
   # Compatibility verdict table (SHA-256 + extract-claim + prove-edit --check-only; fast on any laptop):
   bash scripts/artifact/check-real.sh

   # Digest and C2PA claim extraction only:
   bash scripts/artifact/check-real.sh --only-verify-digests

   # Optional: also run full proofs + verify-edit + verify-provenance on accepted files:
   bash scripts/artifact/check-real.sh --prove --threads 16 \
     --trust C2PA-TRUST-LIST.pem --tsa-trust C2PA-TSA-TRUST-LIST.pem
   ```

You can also run `extract-claim`, `prove-edit`, `verify-edit`, and `verify-provenance` directly on **any** baseline sequential (`SOF0`) JPEG (4:2:0, 4:2:2, or 4:4:4; Annex K or custom `DHT`; with or without `DRI`/`RST` restart intervals) captured on a C2PA-enabled camera whose exclusions follow the layout rules (`APPn`/`COM` interior payload, whole-segment `APP11`, `SOI`-prefix `APPn`/`COM`, or `c2pa.hash.boxes`). For short-lived per-capture leaves (such as Pixel 10), pass `--tsa-trust <tsa-anchors.pem>` alongside `--trust <ca-anchors.pem>` to `verify-provenance` so RFC 3161 `sigTst`/`sigTst2` timestamps are verified at signing time.

## 8. Expected Deviations

Evaluators running on different hardware should expect the following systematic variations (see [`reference-results/README.md`](reference-results/README.md) and `reference-results/expected.csv` for per-tier baselines):

- **One-CCD memory bandwidth:** Full-size 12.5 MP proving is memory-bound on one CCD. On an EPYC 9755 CCD, reads reach `52 GB/s`, ordinary stores `31 GB/s` (`46 GB/s` with non-temporal stores), and copies `19.5 GB/s`; one core already reaches the read and copy limits. A processor with less bandwidth per CCD or fewer memory channels is slower.
- **Thread placement and core count:** At 8 cores / 16 threads in one CCD, ZK quarter crop takes `1.39 s` and RGB box downscale `6.58 s`. Spreading 16 cores over all CCDs takes `0.70 s` and `2.81 s` (`2.0x` and `2.3x` faster because it doubles both cores and memory links). Core scaling on one CCD from 1 core (2 threads) to 8 cores (16 threads) is `5.70 s -> 1.39 s` (crop, `4.1x`) and `27.37 s -> 6.58 s` (RGB box, `4.2x`); 16 cores over two CCDs reach `0.90 s` and `3.84 s`. Unpinned runs on a multi-CCD processor land between these cases. `full.sh` accepts `--taskset <cpulist>` for explicit pinning.
- **CPU ISA:** On the same EPYC 9755 Zen 5 cores (8 cores / 16 threads), the AVX-512 build is `1.17-1.21x` faster than the AVX2 + VPCLMULQDQ build for ZK proving (quarter crop `1.39 s` vs `1.68 s`, half-scale `2.85 s` vs `3.39 s`, RGB box `6.58 s` vs `7.73 s`). The AVX2-only Zen 3 EPYC 7763 (one CCD) takes `3.01 s` ZK quarter crop, `6.09 s` half-scale, and `13.50 s` RGB box. On a Neoverse-N1 (aarch64, 8 cores pinned), the NEON kernels give `2.63 s` ZK quarter crop, `5.60 s` half-scale, and `12.36 s` RGB box, with clear proofs byte-identical to x86-64. On Linux ARM64 with $\ge 32$ threads, pass `--no-hugepages` (`FLOCK_HUGEPAGES=0`) to avoid kernel THP fault contention.
- **Cold vs. warm proofs:** Fresh-process (cold) proofs incur OS page faults on large witness buffers and are ~10-15% slower than subsequent warm proofs in the same process (`prove-crop --repeat N`). `full.sh` measures cold single-process runs so peak RSS is isolated per run.
- **Setup vs. verify time:** Single-pass setup and the verifier-only circuit builder keep standalone `verify-edit` wall time (including setup) at `0.22-0.66 s` for 12.5 MP coefficient edits (`0.31 s` quarter crop), `0.45 s` for `2x` half-scale, and `0.78 s` for `2x` RGB box on 8 cores / 16 threads of an EPYC 9755 (`0.57-1.56 s`, `1.11 s`, and `1.82 s` on the EPYC 7763). On one thread, verifier peak RSS is `0.62-0.81 GiB` for coefficient edits and `1.24 GiB` for RGB box; one-thread phone verification takes `1.11-3.11 s` (`reference-results/phone-verify.csv`).
- **Synthetic vs. real compressibility:** Prover time and memory depend on both MCU count and entropy-coded stream length (`N`). The synthetic 12 MP and 30 MP inputs (Q75, Annex K tables) peak at `3.4-3.6` and `6.8-7.2 GiB` for coefficient edits, whereas the real 12.5 MP `pixel10-1.jpg` peaks at `4.8-5.7 GiB`; exact bit counts and timings vary slightly across photographs.
- **Deterministic vs. randomized proofs:** Clear proofs (`--profile fast` or `--profile secure_zk`) are deterministic and byte-identical across runs, thread counts, and architectures (x86-64 and aarch64). Zero-knowledge proofs (`--zk`) are randomized: proof length is fixed per statement (`853-864 KB` for 12.5 MP coeff edits, `965 KB` for `2x` half-scale, `950 KB` for `2x` RGB box), while bytes differ on every run.

## 9. Licence Notes

- All newly written components (`jpeg-ref/`, `circuits-entropy/`, `circuits-pixel/`, `verbatim/`, `scripts/artifact/`, `scripts/baselines/`, and `docker/`) are dual-licensed under **Apache-2.0 OR MIT** ([`LICENSE`](LICENSE)).
- `flock/` is a fork of the open-source Flock proof system and remains dual-licensed under the **Apache License, Version 2.0** ([`flock/LICENSE-APACHE`](flock/LICENSE-APACHE)) and the **MIT License** ([`flock/LICENSE-MIT`](flock/LICENSE-MIT)), retaining its upstream author metadata (`flock/Cargo.toml`) and third-party acknowledgments (`flock/README.md`, including attributions to `binius64` and `bolt-rs`).
- Third-party camera photographs referenced in `corpus/real.sha256` are owned by their respective creators/vendors and are not redistributed in this archive.
