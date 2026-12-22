# VerITAS Mode 1 (`veritas-mode1`)

Part of the prior-system harness (see `../README.md` for pinning, CSV schema and run times).

Run: `bash scripts/baselines/prior/veritas-mode1/run.sh` (or `reproduce.sh` directly with `CPUS` set).

- **Repository.** `https://github.com/zk-VerITAS/VerITAS`
- **Pinned commit.** `9947301146297c883e3c515c367e264eaee24178`
- **License.** None specified
- **Edits supported.** `hash` (Ajtai + Plonky2 FRI preimage); edits shared with Mode 2 (`crop`, `grayscale`, `blur`, `resize`)
- **Max image size.** 30 MP (`DEGREE=2^24` at 12 MP / ~40 GB RSS; `DEGREE=2^25` at 30 MP / ~80 GB RSS ZK)
- **Toolchain.** Rust nightly (`nightly-2026-05-22`, `plonky2 0.2.2`), Python 3
- **What is measured.** Camera Ajtai+Poseidon hash time & RSS; Mode 1 `R_VH` prove time, verify time, proof bytes, peak RSS
- **Known caveats.** Upstream hardcodes `PIXELS`/`EXPONENT`/`DEGREE` as compile-time constants in `examples/veritas.rs` (single channel; paper assumes 3 RGB channels proved in parallel) and omits a standalone camera binary and proof-byte printout. `reproduce.sh` patches constants per size (`12MP` uses exact `PIXELS=12000000` = `4000x3000` padded to `DEGREE=2^24=16777216`), adds exact FRI proof-byte accounting, and adds `examples/camera_ajtai.rs` using upstream's exact LCG parameters. Default `VERITAS_ZK=true` (set `false` for non-ZK). At 12 MP (~40 GB RSS) and 30 MP (~80 GB RSS), allocate at least 200 GB of RAM on cluster runs.
