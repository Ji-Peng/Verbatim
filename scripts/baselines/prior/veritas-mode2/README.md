# VerITAS Mode 2 (`veritas-mode2`)

Part of the prior-system harness (see `../README.md` for pinning, CSV schema and run times).

Run: `bash scripts/baselines/prior/veritas-mode2/run.sh` (or `reproduce.sh` directly with `CPUS` set).

- **Repository.** `https://github.com/zk-VerITAS/VerITAS`
- **Pinned commit.** `9947301146297c883e3c515c367e264eaee24178`
- **License.** None specified
- **Edits supported.** `crop`, `grayscale`, `blur`, `resize` (+ `commit` camera FRI PCS)
- **Max image size.** 30 MP (`6632x4976 -> 2048x1365`); 12 MP (`4000x3000 -> 2000x1500`, `blur=1000x750`)
- **Toolchain.** Rust nightly (`nightly-2026-05-22`, `plonky2 0.2.2`)
- **What is measured.** Camera 3-channel FRI `PolynomialBatch::from_coeffs` time, cap bytes & RSS; per-edit Plonky2 prove time, verify time, proof bytes (excl. public inputs), peak RSS
- **Known caveats.** **Does not bind the edit to the camera commitment in upstream code:** upstream only releases standalone Plonky2 edit circuits (`examples/{crop,gray,blur,resize}.rs`) with no cross-polynomial copy-constraint binding to the Mode 2 FRI camera commitment and no standalone camera binary. `crop`, `blur`, and `resize` are single-channel circuits (only `gray` is 3-channel RGB), and `examples/resize.rs` contains commented-out 30 MP constants requiring `count=1` regex patching. `reproduce.sh` adds `examples/camera_fri_commit.rs` and runs lighter `crop`/`resize` before `grayscale`/`blur`. At 12 MP (with 200 GB RAM), `commit` (13.9 GB), `crop` (15.4 GB), `resize` (65.1 GB), and `blur` (124.1 GB) complete, while monolithic 12 MP `grayscale` OOMs above 200 GB; at 30 MP, `commit`/`crop`/`resize` complete and `grayscale`/`blur` OOM above 200 GB.
