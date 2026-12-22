#!/bin/bash
# Peak memory of the headline cells of a finished mac-matrix run, measured as on Linux.
#
# On macOS, the maximum resident set size that getrusage reports (and that mac-matrix.sh records)
# also counts freed pages the allocator keeps mapped for reuse, so it reads 1.5-3x the memory in
# use. The "peak memory footprint" of /usr/bin/time -l (what Activity Monitor shows) is the
# analogue of Linux peak RSS. This script re-runs the prover of every cell at the given thread
# count once, under /usr/bin/time, from the commands recorded in RESULTS_DIR/raw/*.cmd (first timed
# run of each cell), and writes RESULTS_DIR/footprint.csv:
#   tag,peak_footprint_bytes,max_rss_bytes,wall_s
# On Linux (for testing) it uses GNU time -v and reports peak RSS in both memory columns.
# Written for bash 3.2.
#
# Usage: scripts/artifact/mac-footprint.sh RESULTS_DIR [THREADS]
#   THREADS: default the performance-core count (hw.perflevel0.physicalcpu), else 8.
# Environment: PROVE_EDIT (default: the release prove-edit under CARGO_TARGET_DIR or verbatim/target).

set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
show_path() {
  case "$1" in "$HOME"/*) printf '~/%s\n' "${1#"$HOME"/}" ;; *) printf '%s\n' "$1" ;; esac
}
DIR="${1:?usage: mac-footprint.sh RESULTS_DIR [THREADS]}"
[ -d "$DIR/raw" ] || { echo "mac-footprint.sh: $(show_path "$DIR")/raw not found" >&2; exit 2; }
OS="$(uname -s)"
T="${2:-}"
if [ -z "$T" ]; then
  [ "$OS" = Darwin ] && T="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null)"
  [ -n "$T" ] || T=8
fi
PROVE_EDIT="${PROVE_EDIT:-${CARGO_TARGET_DIR:-$REPO_ROOT/verbatim/target}/release/examples/prove-edit}"
[ -x "$PROVE_EDIT" ] || { echo "mac-footprint.sh: prover not found at $(show_path "$PROVE_EDIT") (build it or set PROVE_EDIT)" >&2; exit 2; }
if [ "$OS" = Darwin ]; then TIMEFLAG=-l; else TIMEFLAG=-v; fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/verbatim-fp.XXXXXX")" || exit 2
trap 'rm -rf "$TMP"' EXIT
OUT="$DIR/footprint.csv"
echo "tag,peak_footprint_bytes,max_rss_bytes,wall_s" > "$OUT"

n=0; fail=0
for cmd in "$DIR"/raw/*_t"${T}"_lm*_1.cmd; do
  [ -f "$cmd" ] || continue
  tag="$(basename "$cmd" .cmd)"
  line="$(head -n 1 "$cmd")"
  # Line format: ENV=VAL ... prove-edit ARGS (paths may be written with ~ for $HOME).
  envs=""; args=""; seen=0
  for w in $line; do
    case "$w" in "~/"*) w="$HOME/${w#"~/"}" ;; esac
    if [ $seen = 0 ]; then
      if [ "$w" = prove-edit ]; then seen=1; else envs="$envs $w"; fi
    else
      args="$args $w"
    fi
  done
  [ $seen = 1 ] || { echo "skip $tag: no prove-edit line" >&2; continue; }
  # Write outputs to a scratch directory so the recorded proofs stay untouched.
  set -- $args; new=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --out) new="$new --out $TMP/edited.jpg"; shift 2 ;;
      --proof-out) new="$new --proof-out $TMP/proof"; shift 2 ;;
      *) new="$new $1"; shift ;;
    esac
  done
  err="$TMP/$tag.time"
  t0="$(python3 -c 'import time; print(time.time())')"
  # shellcheck disable=SC2086
  env $envs /usr/bin/time $TIMEFLAG "$PROVE_EDIT" $new > "$TMP/$tag.log" 2> "$err"
  rc=$?
  t1="$(python3 -c 'import time; print(time.time())')"
  if [ $rc != 0 ]; then echo "FAIL $tag (rc $rc)" >&2; fail=$((fail + 1)); continue; fi
  if [ "$OS" = Darwin ]; then
    fp="$(sed -n 's/^ *\([0-9][0-9]*\)  *peak memory footprint$/\1/p' "$err" | tail -n 1)"
    rss="$(sed -n 's/^ *\([0-9][0-9]*\)  *maximum resident set size$/\1/p' "$err" | tail -n 1)"
  else
    kib="$(sed -n 's/^.*Maximum resident set size (kbytes): *\([0-9][0-9]*\)$/\1/p' "$err" | tail -n 1)"
    fp=$((kib * 1024)); rss=$fp
  fi
  wall="$(python3 -c "print('%.3f' % ($t1 - $t0))")"
  echo "$tag,$fp,$rss,$wall" >> "$OUT"
  printf '%-40s footprint %6.2f GiB  max RSS %6.2f GiB  %s s\n' "$tag" \
    "$(python3 -c "print($fp / 2**30)")" "$(python3 -c "print($rss / 2**30)")" "$wall"
  n=$((n + 1))
done
echo "wrote $(show_path "$OUT") ($n cells, $fail failed)"
[ $n -gt 0 ] && [ $fail = 0 ]
