#!/bin/bash
# build.sh: build the zkVM crop baselines on the node that will run them.
#   crop-native   native run of the guest logic (statement, OpenVM input, cross-check)
#   crop-sp1      SP1 host (CPU prover) with the SP1 guest ELF embedded
#   OpenVM guest  via `cargo openvm build`, then app keygen and aggregation setup
#   crop-jolt     Jolt host (guest compiled at run time), plain and zero-knowledge builds
# Host code is built with RUSTFLAGS="-C target-cpu=native" (AVX-512 on Zen 5); the guests are
# built by each zkVM's own toolchain, which sets its own flags.
# Env: ZKVM_TARGET (target directories, default $HOME/.cache/zkvm-crop/target),
#      SKIP_OPENVM_INSTALL=1 to reuse an installed cargo-openvm, WITH_JOLT=0 to skip Jolt.
set -euo pipefail
Z=$(cd "$(dirname "$0")" && pwd)
T=${ZKVM_TARGET:-$HOME/.cache/zkvm-crop/target}
SP1_VERSION=v6.10.0
OPENVM_TAG=v2.1.0
OPENVM_GUEST_TOOLCHAIN=nightly-2026-02-28
HOST_TOOLCHAIN=1.91.1
source "$HOME/.cargo/env"
export PATH=$HOME/.sp1/bin:$PATH
mkdir -p "$T"
echo "== build host $(hostname) $(uname -m) cpus $(nproc) $(date -Is)"

rustup toolchain install $HOST_TOOLCHAIN --profile minimal >/dev/null
rustup toolchain install $OPENVM_GUEST_TOOLCHAIN --profile minimal --component rust-src >/dev/null
if ! command -v cargo-prove >/dev/null || ! cargo prove --version | grep -q .; then
  curl -sSL https://sp1up.succinct.xyz | bash
  sp1up --version $SP1_VERSION
fi
if [ "${SKIP_OPENVM_INSTALL:-0}" != 1 ]; then
  RUSTFLAGS="-C target-cpu=native" cargo +$HOST_TOOLCHAIN install --locked --force \
    --git https://github.com/openvm-org/openvm.git --tag $OPENVM_TAG cargo-openvm
fi
echo "cargo-prove: $(cargo prove --version)"
echo "cargo-openvm: $(cargo openvm --version)"

export RUSTFLAGS="-C target-cpu=native"
(cd "$Z/crop-native" && CARGO_TARGET_DIR=$T/native cargo +$HOST_TOOLCHAIN build --release --locked)
(cd "$Z/sp1/script" && CARGO_TARGET_DIR=$T/sp1 cargo +$HOST_TOOLCHAIN build --release --locked)
unset RUSTFLAGS
(cd "$Z/openvm/guest" && cargo openvm build --target-dir "$T/openvm" \
  && cargo openvm keygen --target-dir "$T/openvm")
cargo openvm setup
if [ "${WITH_JOLT:-1}" = 1 ]; then
  # Jolt pins its own toolchain (jolt/rust-toolchain.toml); one build without and one with ZK.
  (cd "$Z/jolt" && cargo install --locked --git https://github.com/a16z/jolt --rev fe1cc67 --bins jolt)
  (cd "$Z/jolt" && RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=$T/jolt cargo build --release --locked \
    && RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=$T/jolt-zk cargo build --release --locked --features zk)
fi
echo "built: $T/native/release/crop-native $T/sp1/release/crop-sp1 $(ls "$T"/openvm/openvm/release/*.vmexe 2>/dev/null)"
