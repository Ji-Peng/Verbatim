#!/usr/bin/env bash
# Build the phone verifier package: a static aarch64 verify-edit plus ZK cases on the public
# synthetic images. Usage:
#   scripts/artifact/phone/build.sh OUT_DIR PROVE_EDIT SYNTH_DIR
# PROVE_EDIT is an x86 prove-edit binary; SYNTH_DIR holds synth-4000x3000-420.jpg,
# synth-6000x5000-420.jpg and synth-3072x4080-420.jpg from gen-synthetic.sh (exclusion ranges
# are read from its manifest.tsv). Needs the aarch64-unknown-linux-gnu Rust target and
# aarch64-linux-gnu-gcc. The result is copied to /data/local/tmp/verbatim-phone and run with
# run_phone.sh under adb shell.
set -euo pipefail
OUT=$1 PROVE=$2 SYN=$3
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
mkdir -p "$OUT/cases"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
export CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc AR_aarch64_unknown_linux_gnu=aarch64-linux-gnu-ar
export RUSTFLAGS="-C target-cpu=cortex-a76 -C target-feature=+crt-static --remap-path-prefix=$HOME/.cargo=/cargo --remap-path-prefix=$ROOT=/src"
(cd "$ROOT/verbatim" && cargo build --release --locked --target aarch64-unknown-linux-gnu -p verbatim-jpeg --example verify-edit)
T=${CARGO_TARGET_DIR:-$ROOT/verbatim/target}
aarch64-linux-gnu-strip -o "$OUT/verify-edit" "$T/aarch64-unknown-linux-gnu/release/examples/verify-edit"
cp "$ROOT/scripts/artifact/phone/run_phone.sh" "$OUT/"
excl() { awk -F'\t' -v f="$1" '$1 == f {print $8}' "$SYN/manifest.tsv"; }
while read -r name img args; do
  mkdir -p "$OUT/cases/$name"
  # shellcheck disable=SC2086
  "$PROVE" "$SYN/$img" --exclude "$(excl "$img")" $args --zk \
    --proof-out "$OUT/cases/$name/proof.bin" --out "$OUT/cases/$name/edited.jpg" > /dev/null
  mv "$OUT/cases/$name/proof.bin.json" "$OUT/cases/$name/statement.json"
done <<C
x12crop synth-4000x3000-420.jpg --crop 992,752,2000,1504
x12half synth-4000x3000-420.jpg --resize 2 --filter halfscale
x12rot90 synth-3072x4080-420.jpg --crop 0,0,3072,4080 --rotate 90
x30crop synth-6000x5000-420.jpg --crop 1488,1248,3008,2512
x30half synth-6000x5000-420.jpg --resize 2 --filter halfscale
C
(cd "$OUT" && find . -type f | sort | xargs sha256sum > SHA256SUMS)
echo "package in $OUT"
