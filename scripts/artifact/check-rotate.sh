#!/usr/bin/env bash
# Check that Verbatim's proven lossless rotations match libjpeg-turbo's `jpegtran -perfect`:
# for each crop window and angle, prove the edit (clear profile), verify the proof, build the
# same output with `jpegtran -crop` then `jpegtran -perfect -rotate`, and compare the decoded
# pixels of both files (`djpeg -ppm`). Fetches and builds libjpeg-turbo 2.1.2 (no SIMD) when
# --jpegtran-dir is not given. The default windows suit a 3072x4080 4:2:0 input.
#
# Usage:
#   scripts/artifact/check-rotate.sh INPUT.jpg [--exclude RANGES] [--jpegtran-dir DIR]
#                                    [--cases "0,0,3072,4080:90 0,0,3072,4080:180 ..."]
#                                    [--out-dir results/rotate] [--threads 16] [--skip-build]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[ $# -ge 1 ] || { sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
INPUT="$(realpath "$1")"; shift
EXCLUDE=""
JT_DIR=""
CASES="0,0,3072,4080:90 0,0,3072,4080:180 0,0,3072,4080:270 768,1024,1536,2032:90 768,1024,1536,2032:270"
OUT_DIR="$REPO_ROOT/results/rotate"
THREADS=16
SKIP_BUILD=0
while [ $# -gt 0 ]; do
  case "$1" in
    --exclude) EXCLUDE="$2"; shift 2 ;;
    --jpegtran-dir) JT_DIR="$2"; shift 2 ;;
    --cases) CASES="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$OUT_DIR"; OUT_DIR="$(realpath "$OUT_DIR")"

if [ -z "$JT_DIR" ]; then
  JT_DIR="$OUT_DIR/libjpeg-turbo/inst/bin"
  if [ ! -x "$JT_DIR/jpegtran" ]; then
    src="$OUT_DIR/libjpeg-turbo"; mkdir -p "$src"
    curl -sSL -o "$src/ljt.tar.gz" https://github.com/libjpeg-turbo/libjpeg-turbo/archive/refs/tags/2.1.2.tar.gz
    tar -xzf "$src/ljt.tar.gz" -C "$src"
    cmake -S "$src/libjpeg-turbo-2.1.2" -B "$src/build" -DWITH_SIMD=0 -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$src/inst" >/dev/null
    cmake --build "$src/build" -j "$THREADS" >/dev/null
    cmake --install "$src/build" >/dev/null
  fi
fi
[ -x "$JT_DIR/jpegtran" ] && [ -x "$JT_DIR/djpeg" ] || { echo "jpegtran/djpeg not found in $JT_DIR" >&2; exit 1; }

EX_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/verbatim/target}/release/examples"
if [ "$SKIP_BUILD" = 0 ]; then
  (cd "$REPO_ROOT/verbatim" && cargo build --release --locked -p verbatim-jpeg --example prove-edit --example verify-edit)
fi

fail=0
for c in $CASES; do
  win="${c%%:*}"; angle="${c##*:}"; n="rot${angle}_${win//,/_}"
  IFS=, read -r x y w h <<< "$win"
  RAYON_NUM_THREADS=$THREADS "$EX_DIR/prove-edit" "$INPUT" ${EXCLUDE:+--exclude "$EXCLUDE"} --crop "$win" --rotate "$angle" \
    --proof-out "$OUT_DIR/$n.proof" --out "$OUT_DIR/$n.vb.jpg" > "$OUT_DIR/$n.log" 2>&1 || { echo "$n prove FAILED"; fail=1; continue; }
  RAYON_NUM_THREADS=$THREADS "$EX_DIR/verify-edit" "$OUT_DIR/$n.proof" "$OUT_DIR/$n.proof.json" "$OUT_DIR/$n.vb.jpg" --mode fast \
    > "$OUT_DIR/$n.vlog" 2>&1 || { echo "$n verify FAILED"; fail=1; continue; }
  "$JT_DIR/jpegtran" -copy none -crop "${w}x${h}+${x}+${y}" "$INPUT" > "$OUT_DIR/$n.crop.jpg"
  "$JT_DIR/jpegtran" -copy none -perfect -rotate "$angle" "$OUT_DIR/$n.crop.jpg" > "$OUT_DIR/$n.jt.jpg"
  "$JT_DIR/djpeg" -ppm "$OUT_DIR/$n.vb.jpg" > "$OUT_DIR/$n.vb.ppm"
  "$JT_DIR/djpeg" -ppm "$OUT_DIR/$n.jt.jpg" > "$OUT_DIR/$n.jt.ppm"
  if [ -s "$OUT_DIR/$n.vb.ppm" ] && cmp -s "$OUT_DIR/$n.vb.ppm" "$OUT_DIR/$n.jt.ppm"; then
    echo "$n: proof verified, pixels identical to jpegtran -perfect"
  else
    echo "$n: pixels DIFFER from jpegtran -perfect"; fail=1
  fi
  rm -f "$OUT_DIR/$n.vb.ppm" "$OUT_DIR/$n.jt.ppm"
done
exit $fail
