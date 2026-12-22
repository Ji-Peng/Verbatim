# Verbatim Artifact

Zero-knowledge provenance proofs for edited baseline JPEG images backed by unmodified C2PA camera manifests. The artifact contains the binary-field proof system (`flock/`), a bit-exact reference baseline JPEG codec (`jpeg-ref/`), Boolean R1CS circuits for JPEG entropy decoding and pixel edits (`circuits-entropy/`, `circuits-pixel/`), the proving and verification CLIs (`verbatim/`), automated evaluation scripts (`scripts/artifact/`), baseline harnesses (`scripts/baselines/`), and anonymized reference measurements (`reference-results/`).

## Quickstart (Kick-the-Tires, < 10 Minutes)

Requirements: Linux (x86-64 or ARM64) or macOS (Apple silicon), 4+ CPU cores, 8 GB RAM, Rust `1.99.1` (selected automatically by `rust-toolchain.toml` via `rustup`), `bash`, `/usr/bin/time` (Linux full benchmarks), and `python3`.

From the repository root:

```bash
# Build all release CLIs and run the self-contained kick-the-tires suite (512x512, clear + ZK + negative checks):
bash scripts/artifact/quick.sh --threads 4 --jobs 4
```

To build the release CLIs manually (run from `verbatim/` so Cargo reads `verbatim/.cargo/config.toml` for native SIMD):

```bash
cd verbatim
cargo build --release --locked \
  -p verbatim-jpeg --example prove-edit --example prove-crop --example verify-edit \
  -p verbatim-c2pa --bin extract-claim --bin verify-claim --bin verify-provenance --example gen-synthetic
```

## Docker (Functional Checks Only)

The container is for functional checks only (build, tests, tamper rejection, proof sizes and digests). Reproduce every timing and memory number natively on the host with `scripts/ccd_pin.sh`, since a container can change the CPU target, the core placement and huge-page behaviour.

```bash
docker build -f docker/Dockerfile --build-arg CARGO_BUILD_JOBS=4 -t verbatim-artifact .
docker run --rm --network=none verbatim-artifact
```

## Full Documentation

- [`ARTIFACT.md`](ARTIFACT.md): complete artifact evaluation guide (hardware/RAM requirements, build targets, kick-the-tires walkthrough, claims-to-experiments map for every paper table and figure, results parsing and LaTeX table regeneration, real-corpus instructions, and expected hardware deviations).
- [`README-macOS.md`](README-macOS.md): Apple silicon (macOS) test and benchmark matrix instructions.
- [`reference-results/README.md`](reference-results/README.md): anonymized reference measurements and table regeneration without server hardware.
- [`corpus/SOURCES.md`](corpus/SOURCES.md) and [`corpus/real.sha256`](corpus/real.sha256): download URLs, licenses, and SHA-256 digests for the 23 third-party C2PA camera JPEGs (not redistributed).
- [`scripts/baselines/README.md`](scripts/baselines/README.md): pinned SHA-256, Binius64-JPEG, zkVM (`zkvm/`), and prior-system (`prior/`) baseline harnesses.

## License

Dual-licensed under Apache-2.0 OR MIT ([`LICENSE`](LICENSE)). `flock/` retains its upstream dual Apache-2.0 OR MIT licenses (`flock/LICENSE-APACHE`, `flock/LICENSE-MIT`) and attributions (`flock/README.md`).
