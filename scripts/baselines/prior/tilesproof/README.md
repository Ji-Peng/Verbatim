# Trust Nobody / TilesProof (`tilesproof`)

Part of the prior-system harness (see `../README.md` for pinning, CSV schema and run times).

Run: `bash scripts/baselines/prior/tilesproof/run.sh` (or `reproduce.sh` directly with `CPUS` set).

- **Repository.** `https://github.com/pierpaolodm/Privacy-PreservingProofs4EditedPhotos`
- **Pinned commit.** `da4d23d70475b48ad134b0cfa40b70d643f65e81`
- **License.** None specified
- **Edits supported.** `crop`, `grayscale`, `resize` (`TilesProof-MT` Poseidon; `TilesProof-C2PA` SHA-256 circuits also present); `blur` skipped
- **Max image size.** 30 MP via `N` independent Groth16 tiles (32 tiles at 1 MP, 64 at 4 MP, 356 at 12 MP, 886 at 30 MP; 12 MP and 30 MP share the `33x1025` tile, and 886 tiles stay just under 30 MP)
- **Toolchain.** Rust stable (`circom v2.2.1`/`v2.2.3`), Node.js v16+ (`NODE_OPTIONS=--max-old-space-size=65536`), `snarkjs@0.7.6`, `circomlib@2.0.5`, `circomlibjs@0.1.7`, Python 3 (`numpy`, `Pillow`), optional `rapidsnark` (C++), PSE `ppot_0080_21.ptau` (~2.4 GB)
- **What is measured.** Camera tile Poseidon Merkle root time & RSS; per-size tile Groth16 setup (once/shape), total prove time, total verify time, total `proof.json` bytes across `N` tiles, max peak RSS
- **Known caveats.** Upstream only wires `resize_and_hash.circom` in `generate_proof.py`, hardcodes an absolute `node_modules` path in `crop.circom`/`grayscale.circom`, has an indexing bug `i*height+j` in `grayscale.circom`, hardcodes `CIRCOMLIB_PATH` and `/bin/prover`, and uses TensorFlow for resize. `reproduce.sh` patches all paths/bugs in the workdir, composes `crop_and_hash`/`grayscale_and_hash`, uses exact integer subsampling matching `resize.circom`, fetches PSE's `ppot_0080_21.ptau` (`grayscale_33x1025` has 1.30M constraints and requires `pot21`), and builds user-local `rapidsnark` (pinned `81eddf1`; cmake from PyPI, nasm and m4 from source if the node lacks them; `-include cstdint` for GCC 13) and proves with it plus the C++ witness generator (falling back to WASM + `snarkjs`, which auto-skips `4MP`/`12MP`/`30MP` unless `TILES_FULL=1`). The prover used is printed as a `PROVER,tilesproof,<edit>,<size>,<rapidsnark|snarkjs>` log line and collected in `provers.csv`; verification always uses `snarkjs`. At 12 MP (356 tiles of `33x1025`, ~11.1x-12x of the 1 MP `snarkjs` run), estimated runtime is ~4.4-4.7 h across `crop` (~57-65 min) + `grayscale` (~137-152 min) + `resize` (~57-66 min), exceeding a 3 h job walltime; the 12 MP rows in `reference-results/prior-baselines.csv` ran with `TILES_FULL=1` on a longer walltime allocation: crop 58 min, grayscale 2.3 h, resize 57 min of proving, 3.6-3.9 min of verification per edit.
