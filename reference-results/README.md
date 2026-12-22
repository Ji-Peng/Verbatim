# Anonymized Reference Measurements

This directory ships sanitized reference CSVs and summaries from the hardware used in the paper so evaluators without multi-tier server hardware, high-RAM hosts, or Android test devices can inspect the frozen measurements, run tolerance checks, and regenerate LaTeX tables offline.

## Files

| Path | Description | Paper Reference |
|---|---|---|
| `expected.csv` | Medians of 5 timed runs (after 1 warm-up) on 8 physical cores / 16 threads pinned to one 32 MB L3 CCD across three x86-64 tiers: EPYC 9755 (AVX-512), EPYC 9755 (AVX2+VPCLMUL build), and EPYC 7763 (AVX2), covering 12.5 MP `pixel10-1.jpg` edits plus 12 MP (`4000x3000`) and 30 MP (`6000x5000`) synthetic 4:2:0 inputs. `total_s = setup_s + witness_s + prove_s`. | `tab:edits`, `tab:positioning` (Verbatim rows), `tab:platforms` |
| `prior-baselines.csv` | Single-run measurements for prior image-provenance systems (VerITAS Mode 1/2, HyperVerITAS, VIMz, Trust Nobody / TilesProof) with pinned 40-character upstream commit hashes. Measured on EPYC 9355 (AVX-512, 16 cores / 32 threads, wide placement) and EPYC 7763 (AVX2, 976 GB RAM for >200 GB VerITAS Mode 2 grayscale/blur cells). | `tab:positioning` (prior-work reference; paper Table 1 uses 8-core EPYC 9755 runs via `scripts/baselines/prior/run.sh`) |
| `phone-verify.csv` | Per-run standalone `verify-edit` timings (1 warm-up + 5 timed runs per configuration, pinned 1-thread fast core and all-cores unpinned, all 100 timed runs accepted) on Android 17 Pixel 8a (Tensor G3, Cortex-X3 2.91 GHz, 7.4 GiB) and Pixel 10 (Tensor G5, Cortex-X4 3.78 GHz, 11.3 GiB) using static `aarch64` binaries built by `scripts/artifact/phone/build.sh` over public synthetic proofs. | `tab:extra-eval` (bottom half: phone verification) |
| `mac-m4pro/` | Returned Apple M4 Pro (macOS 15.6.1, 8 performance + 4 efficiency cores, 24 GB unified memory, Rust 1.99.1, `-C target-cpu=apple-m4`) benchmark matrix produced by `scripts/artifact/mac-matrix.sh` and `scripts/artifact/mac-footprint.sh` (`summary.txt`, `medians.csv`, `cells.csv`, `footprint.csv`, `plan.txt`, and `env/`). | Secondary Apple silicon reference (not matched against x86-64 rows in `expected.csv`) |

## Reference Hardware Configurations

| Tier Label | CPU Architecture | Build ISA / Compiler Flags | Memory Configuration | Placement |
|---|---|---|---|---|
| `EPYC 9755 8c (AVX-512)` | AMD EPYC 9755 (Zen 5) | Native AVX-512, `VPCLMULQDQ`, `GFNI` (`target-cpu=native`) | 8/12 populated DDR5 channels | 8 cores / 16 threads, 1 CCD (32 MB L3) |
| `EPYC 9755 8c (AVX2+VPCLMUL)` | AMD EPYC 9755 (Zen 5) | `x86-64-v3 +pclmulqdq,+vpclmulqdq,+vaes,+aes,+sha` | 8/12 populated DDR5 channels | 8 cores / 16 threads, 1 CCD (32 MB L3) |
| `EPYC 7763 8c (AVX2)` | AMD EPYC 7763 (Zen 3) | Native AVX2 + `VPCLMULQDQ` (`target-cpu=native`) | 8/8 DDR4 channels | 8 cores / 16 threads, 1 CCD (32 MB L3) |
| Neoverse-N1 (ARM64) | Arm Neoverse-N1 (aarch64 Linux) | Native NEON, PMULL (`aes`), `sha2` (`target-cpu=neoverse-n1`) | 8-channel DDR4 | 8 cores pinned (verifier: 1T and 4T) |
| Pixel 8a / Pixel 10 (Android 17) | Tensor G3 (Cortex-X3) / Tensor G5 (Cortex-X4) | Static `aarch64-unknown-linux-gnu`, `cortex-a76` | 7.4 GiB / 11.3 GiB | 1 thread pinned to fastest core |

All Linux runs use Rust `1.99.1` (`rust-toolchain.toml`), `--locked` release builds with thin LTO, and the `Performance` CPU frequency governor.

## Regenerating Tables Directly from Reference CSVs

From the repository root (Python 3 standard library only, < 1 s):

```bash
python3 scripts/artifact/make-tables.py \
  --medians reference-results/expected.csv \
  --out-dir results/tables
```

To compare freshly collected medians against `expected.csv`:

```bash
python3 scripts/artifact/check-expected.py \
  --measured results/medians.csv \
  --expected reference-results/expected.csv
```

Pass `--ignore-platform` when running on a CPU model whose platform label differs from `expected.csv`.
