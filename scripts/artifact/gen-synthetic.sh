#!/usr/bin/env bash
# Generate synthetic baseline JPEGs (8-bit, single scan, no restart markers, Annex K Huffman
# tables, 4:2:0 and 4:2:2) at 512x512, 1024x1024, and 3072x4080 by default, each carrying a
# C2PA v2 c2pa.hash.data manifest signed by a throw-away ES256 test key generated on the spot.
#
# Usage:
#   scripts/artifact/gen-synthetic.sh [--out-dir DIR] [--sizes WxH,...] [--samplings 420,422]
#                                     [--cross-paper] [--quality Q] [--seed N] [--jobs N]
#                                     [--skip-build]
#
# Options / environment variables:
#   --cross-paper   Select the shared cross-paper 4:2:0 geometries (1152x864, 2048x1536,
#                   4000x3000, 6000x5000) at default quality (75).
#   SIZES / SAMPLINGS / OUT_DIR / QUALITY / SEED
#                   May also be set via environment variables (SIZES/SAMPLINGS accept commas
#                   or spaces, e.g. SIZES="4000x3000 6000x5000" SAMPLINGS=420).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/corpus/synthetic}"
SIZES="${SIZES:-512x512,1024x1024,3072x4080}"
SAMPLINGS="${SAMPLINGS:-420,422}"
QUALITY="${QUALITY:-75}"
SEED="${SEED:-}"
JOBS="${CARGO_BUILD_JOBS:-4}"
SKIP_BUILD=0

usage() {
  sed -n '2,/^set / { /^#/s/^# \{0,1\}//p }' "$0"
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --sizes) SIZES="$2"; shift 2 ;;
    --samplings) SAMPLINGS="$2"; shift 2 ;;
    --cross-paper) SIZES="1152x864,2048x1536,4000x3000,6000x5000"; SAMPLINGS="420"; shift ;;
    --quality) QUALITY="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "gen-synthetic.sh: unknown argument $1" >&2; usage 2 ;;
  esac
done

SIZES="$(printf '%s' "$SIZES" | tr '[:space:]' ',' | tr -s ',' | sed 's/^,//; s/,$//')"
SAMPLINGS="$(printf '%s' "$SAMPLINGS" | tr '[:space:]' ',' | tr -s ',' | sed 's/^,//; s/,$//')"

TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/verbatim/target}"
BIN="$TARGET_DIR/release/examples/gen-synthetic"

if [ "$SKIP_BUILD" -eq 0 ] || [ ! -x "$BIN" ]; then
  (cd "$REPO_ROOT/verbatim" && cargo build --release --locked -j "$JOBS" \
    -p verbatim-c2pa --example gen-synthetic)
fi

ARGS=(--out-dir "$OUT_DIR" --sizes "$SIZES" --samplings "$SAMPLINGS" --quality "$QUALITY")
[ -n "$SEED" ] && ARGS+=(--seed "$SEED")

"$BIN" "${ARGS[@]}"
