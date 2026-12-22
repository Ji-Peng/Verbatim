# VIMz (`vimz`)

Part of the prior-system harness (see `../README.md` for pinning, CSV schema and run times).

Run: `bash scripts/baselines/prior/vimz/run.sh` (or `reproduce.sh` directly with `CPUS` set).

- **Repository.** `https://github.com/zero-savvy/vimz` (branch `pets-2025-artifact`)
- **Pinned commit.** `9505c178cd7767bdbd74857617a6968df699d8de`
- **License.** MIT
- **Edits supported.** `hash` (camera/IVC commitment), `crop` (`fixedcrop`), `grayscale`, `blur`, `resize` (+ contrast, brightness, sharpness)
- **Max image size.** 4K (`3840x2160`, 8.29 MP); 12 MP and 8K/30 MP circuits omitted from repo
- **Toolchain.** Rust stable (`nova-snark 0.23`, `nova-scotia 0.5`), `circom v2.2.1`, Node.js v16+, `g++`/`make`/`libgmp`/`nasm`/`nlohmann-json` (auto-falls back to `.wasm` witness gen), Python 3
- **What is measured.** IVC hash (`hash_step`) + per-edit Nova prove time (`RecursiveSNARK + CompressedSNARK::prove`), verify time (`CompressedSNARK::verify`), serialized JSON proof bytes, peak RSS
- **Known caveats.** Must pin `pets-2025-artifact` (upstream `master` is WIP Sonobe refactor). Only `HD` (`1280x720`, 0.92 MP -> run for `1MP`) and `4K` (`3840x2160`, 8.29 MP -> pass `SIZES="1MP 4K"`) circom circuits exist; `4MP`, `12MP`, and `30MP` are skipped with reason (keep `4K` = 8.29 MP as the closest high-res reference point). Circuit compilation takes minutes-to-hours on first run (cached across reruns). `4K/transformation_grayscale.json` is omitted upstream (synthesized by `reproduce.sh`, where `grayscale_step_4K.wasm` fails upstream witness lookup; `crop` at 4K and both `crop`/`grayscale` at HD succeed). Serialized JSON proof (~30 KB) is larger than raw binary (`<11 KB` in paper).
