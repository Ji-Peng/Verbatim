#!/bin/bash
# Check that proofs are byte-identical across SIMD code paths.
#
# Kernels are selected at compile time, so the comparison needs one build per
# flag set. The first build has no AVX2 (portable kernels plus 128-bit
# PCLMULQDQ field arithmetic) and defines the reference digest; every other
# build must reproduce it. Also runs the kernel unit tests of each build.
#
# Usage: scripts/check_proof_bytes.sh [target-root]
# Run on a CPU that supports every listed flag set, or name the others in SKIP_SETS.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=${1:-target/proof-bytes}
REF_FLAGS="-C target-cpu=x86-64-v2 -C target-feature=+pclmulqdq"
SETS=(
  "avx2-pclmul|-C target-cpu=x86-64-v3 -C target-feature=+pclmulqdq,+aes,+sha"
  "avx2-vpclmul|-C target-cpu=x86-64-v3 -C target-feature=+pclmulqdq,+vpclmulqdq,+vaes,+aes,+sha"
  "avx2-vpclmul-gfni|-C target-cpu=x86-64-v3 -C target-feature=+pclmulqdq,+vpclmulqdq,+gfni,+vaes,+aes,+sha"
  "native|-C target-cpu=native"
)
run() { # name flags -> prints the digest line
  CARGO_TARGET_DIR="$ROOT/$1" RUSTFLAGS="$2" cargo test --release --locked -p flock-prover \
    --test it proof_bytes_arch_independent:: -- --nocapture 2>&1 | tee "$ROOT/$1.log" |
    grep -E '^FLOCK_PROOF_BYTES_DIGEST=|test result' || { tail -30 "$ROOT/$1.log"; return 1; }
}
mkdir -p "$ROOT"
echo "== reference (no AVX2): $REF_FLAGS"
run reference "$REF_FLAGS"
REF=$(grep -m1 -oE '^FLOCK_PROOF_BYTES_DIGEST=[0-9a-f]+' "$ROOT/reference.log" | cut -d= -f2)
[ -n "$REF" ] || { echo "no reference digest"; exit 1; }
for entry in "${SETS[@]}"; do
  name=${entry%%|*}; flags=${entry#*|}
  # SKIP_SETS="name ..." leaves out sets this CPU cannot run (GFNI on Zen 3, for example).
  case " ${SKIP_SETS:-} " in *" $name "*) echo "== $name: skipped"; continue;; esac
  echo "== $name: $flags"
  FLOCK_PROOF_BYTES_DIGEST=$REF run "$name" "$flags"
  grep -q 'test result: ok' "$ROOT/$name.log" || { echo "MISMATCH or failure in $name"; exit 1; }
  CARGO_TARGET_DIR="$ROOT/$name" RUSTFLAGS="$flags" cargo test --release --locked \
    -p flock-field -p flock-core -p flock-merkle --lib -- avx2 fold_matches_portable blake3 2>&1 | grep -E 'test result|FAILED|panicked' || true
done
echo "all builds reproduce $REF"
