# Prior-System Reproduction Harness

Same-hardware reproduction of the prior image-provenance proof systems quoted next to Verbatim: VerITAS Mode 1 and Mode 2, HyperVerITAS, VIMz, and Trust Nobody (TilesProof). Each system has its own directory with `reproduce.sh` (clone the pinned upstream commit, patch it, build, run, print `RESULT`/`SKIP` lines), `run.sh` (same, with pinning and CSV collection), and a `README.md` with the pinned repository, commit, caveats, and supported sizes. ZK-IMG has no public code, and Eva and zk-Cinema handle video only; they are quoted from their papers.

## Quick start

```bash
# Smallest cell per system (1 MP, one edit), 8 cores / 16 threads in one CCD
SIZES=1MP HV_EDITS=crop M2_EDITS=crop VIMZ_EDITS="hash crop" TILES_EDITS=crop \
  OUT=$PWD/prior-out bash scripts/baselines/prior/run.sh all
# One system, all its sizes and edits
bash scripts/baselines/prior/hyperveritas/run.sh
# Syntax check without running anything
bash scripts/baselines/prior/run.sh --dry-run all
```

On Slurm, `job-slurm.sh` is a template (`sbatch --account=<acct> --constraint=<node class> --export=ALL,SYSTEM=<system>,SIZES=12MP scripts/baselines/prior/job-slurm.sh`). Builds and runs need network access (git, crates.io, npm, and for Trust Nobody the PSE `ppot_0080_21.ptau`, ~2.4 GB) and write under `BASE_WORK` (default `$HOME/prior_baselines`). `run.sh` writes `$OUT/<system>.log`, `$OUT/results.csv`, and `$OUT/skips.csv`.

## Pinning

| `PIN` | CPUs | Use |
|---|---|---|
| `ccd` (default) | `PIN_CORES` (default 8) physical cores plus SMT siblings inside one L3 domain, chosen by `scripts/ccd_pin.sh` | Headline configuration: 8 cores / 16 threads, like a consumer 8-core part. Needs an allocation containing whole CCDs (`-c 64 --threads-per-core=2`). |
| `wide` | every CPU the job may use | Configuration of `reference-results/prior-baselines.csv`: 32 CPUs = 16 cores x 2 threads, spread over several L3 domains. |
| `CPUS=<list>` | explicit `taskset` list | Overrides `PIN`. |

`RAYON_NUM_THREADS` defaults to the number of pinned CPUs. Every timed invocation runs under `taskset -c "$CPUS"` and `/usr/bin/time -v`. Use the Performance governor (`--cpu-freq=Performance` under Slurm). These scripts take one timed run per cell, not a median of five: the Trust Nobody and VIMz cells take minutes to hours each.

## Edit geometry

The shared cross-paper geometry is a 12 MP image of 4000x3000 pixels, 3 channels, with the crop window (992,752,2000,1504). The upstream circuits fix the output size at compile time and read the window as witness data, so the offset does not change their cost. At 12 MP the scripts use the output size 2000x1500 (crop and resize) and 1000x750 (VerITAS blur), which is within 0.3% of the shared crop area. Sizes are labels `1MP` (1000x1000), `4MP` (2000x2000), `12MP` (4000x3000), and `30MP` (4976x6632 for VerITAS Mode 2). At `30MP` no system exceeds 30 MP of image content: HyperVerITAS proves a 4000x7500 image zero-padded into its 2^25 frame (`33.6MP` keeps 2^25 pixels of content), and TilesProof proves 886 tiles of 33x1025 (29.97 MP, the 12 MP tile shape). HyperVerITAS pads to powers of two, so `8.4MP` and `16.8MP` bracket 12 MP. VIMz ships circuits only for 720p and 4K. Each system skips what it cannot do (`SKIP` lines with the reason).

## Output schema

```text
RESULT,<system>,<edit>,<size>,<phase>,<seconds>,<proof_bytes>,<peak_rss_kb>
SKIP,<system>,<edit>,<size>,<reason>
```

`phase` is `camera`, `prove`, or `verify`. `proof_bytes` is the commitment size for `camera`, the serialized proof size for `prove`, and `0` for `verify`. `peak_rss_kb` is the process-wide `Maximum resident set size` from `/usr/bin/time -v` on `prove` and `camera`, and `NA` on `verify` for the combined prove/verify binaries. `results.csv` appends `node,cpu_model,cpus,threads`.

## Claims map and cost

| System | Paper row | Smallest run (1 MP, one edit) | 12 MP, all edits | Memory (12 MP) |
|---|---|---|---|---|
| `veritas-mode1` | VerITAS Mode 1 | minutes (plus ~10 min first build) | ~3 min per phase | ~42 GB |
| `veritas-mode2` | VerITAS Mode 2 | minutes | ~15 min (crop, resize, blur) plus grayscale ~9 min | 16-260 GB |
| `hyperveritas` | HyperVerITAS | minutes | 8.4 / 16.8 MP: ~3-6 min per edit | 24-61 GB |
| `vimz` | VIMz | ~10 min (first circuit compile) | not available (4K only: ~34 min) | ~2 GB |
| `tilesproof` | Trust Nobody | ~10 min (`ptau` download) | ~1-2.3 h per edit (`TILES_FULL=1`, long partition) | ~16 GB |

Times are those of the reference run (`reference-results/prior-baselines.csv`, 16 cores / 32 threads); the one-CCD configuration is slower. Hardware: an x86-64 host with 8+ cores in one L3 domain, 256 GB RAM for everything except VerITAS Mode 2 grayscale and blur (up to ~530 GB at 30 MP), several GB of disk, Rust (pinned nightly via `rustup`), Node.js, Python 3, a C++ toolchain, and network access.

## Reference data

`reference-results/prior-baselines.csv` holds the measured cells (columns: system, edit, size, phase, seconds, proof_bytes, peak_rss_kb, node_class, cores, threads, pinning, upstream_commit). They come from a single run per cell on the cluster nodes listed in the file, 16 cores / 32 threads (`PIN=wide` equivalent), Performance governor. Cells of the other nodes: VerITAS Mode 2 grayscale at 12 and 30 MP and blur at 30 MP ran on a 976 GB EPYC 7763 node because they exceed 200 GB. Trust Nobody 12 MP ran on the long partition with `TILES_FULL=1`.

## Known caveats of the upstream code

- VerITAS Mode 2: the upstream edit circuits do not bind the edit to the camera commitment, and crop, blur, and resize are single-channel; the harness measures them as published.
- Trust Nobody: the harness patches absolute paths and an indexing bug in `grayscale.circom`, builds `rapidsnark` (with user-local `nasm`) for proving, and falls back to WebAssembly plus `snarkjs` only when that build fails; the prover used is logged as a `PROVER` line.
- Soundness audits of the pinned code are out of scope; the timings are not affected.
