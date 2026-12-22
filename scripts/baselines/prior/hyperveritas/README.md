# HyperVerITAS (`hyperveritas`)

Part of the prior-system harness (see `../README.md` for pinning, CSV schema and run times).

Run: `bash scripts/baselines/prior/hyperveritas/run.sh` (or `reproduce.sh` directly with `CPUS` set).

- **Repository.** `https://github.com/glgreiner/HyperVerITAS`
- **Pinned commit.** `915c48a29252067121832ea9c51fdaff5ec9a961`
- **License.** MIT
- **Edits supported.** `crop` (50%), `grayscale` (`blur`, `resize` skipped)
- **Max image size.** 33.5 MP (`2^25` pixels; supports `2^19`..`2^25`)
- **Toolchain.** Rust nightly (`nightly-2026-05-22`), Python 3 (`numpy`, `Pillow`), git submodules (`hyperplonk`, `plonkish_basefold`)
- **What is measured.** Camera PCS commit (`com_hash_*`) time & RSS; full-system prove time, verify time, proof bytes, peak RSS (`hv_crop_*`, `hv_gray_*`)
- **Known caveats.** Requires power-of-two pixel counts (`1MP -> 2^20`, `4MP -> 2^22`, `8.4MP -> 2^23`, `16.8MP -> 2^24`, `30MP` -> a `4000x7500` image (exactly 30 MP) zero-padded into the `2^25` frame, which is how HyperVerITAS proves a 30 MP photo; `33.6MP` -> `2^25` px of content). Because 12 MP is not a power of two, `reference-results/prior-baselines.csv` records `8.4MP` ($2^{23} = 8{,}388{,}608$ px) and `16.8MP` ($2^{24} = 16{,}777{,}216$ px) to bracket/interpolate 12 MP (time and RSS scale ~2x per step, Brakedown proof size scales ~$\sqrt{2}$x). Default `HV_PCS=brakedown` (Mersenne-127 Brakedown, headline PQ config); set `HV_PCS="brakedown pst"` to also benchmark PST/Multilinear KZG. Upstream `images/helper.py` generates all sizes `19..25` in pure Python loops (~6.6 GB); `reproduce.sh` uses a vectorized NumPy generator for requested `$SIZES` only. At `2^25`, `crop` peaks near 92 GB RSS and `grayscale` near 115 GB RSS.
