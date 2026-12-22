#!/usr/bin/env bash
# Same-hardware SHA-256 + JPEG baseline entropy proving baseline on Binius64.
#
# Builds the standalone `binius64-jpeg` crate (pinned to upstream binius64 commit
# 487127b4af96f5d0c0bf2c960fcd0c706ef13b11) with `cargo build --release --locked`
# and RUSTFLAGS="-C target-cpu=native", runs WARMUP untimed + REPS timed runs per
# JPEG file in separate processes under `/usr/bin/time -v` with
# `RAYON_NUM_THREADS=$THREADS`, and appends rows to `$WORK/binius64-jpeg-results.csv`.
#
# Usage:
#   bash scripts/baselines/binius64-jpeg.sh [file1.jpg ...]
#
# Environment variables:
#   WORK                 Scratch directory for logs and CSV (default: $PWD/baseline-work)
#   THREADS              Rayon thread count via RAYON_NUM_THREADS (default: 16)
#   WARMUP               Untimed warm-up runs per file (default: 1)
#   REPS                 Timed repetitions per file after warm-up (default: 5)
#   FILES                Space-separated JPEG files if none passed on command line
#   COVERED              Optional `--covered start:len,...` byte range spec
#   RUSTFLAGS            Compiler flags (default: "-C target-cpu=native")
#   CARGO_BUILD_JOBS     Parallel Cargo build jobs (default: nproc)
#   BINIUS_HASH_SUITE    Merkle hash suite: sha256 (default) or blake3
#   BINIUS_LOG_INV_RATE  FRI log inverse rate (default: 1)
#   BINIUS_ZK            0 = transparent/clear (default), 1 = pass --zk
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRATE_DIR="$SCRIPT_DIR/binius64-jpeg"
COMMIT="487127b4af96f5d0c0bf2c960fcd0c706ef13b11"
SYSTEM="binius64-jpeg"

WORK="${WORK:-$PWD/baseline-work}"
THREADS="${THREADS:-16}"
WARMUP="${WARMUP:-1}"
REPS="${REPS:-5}"
COVERED="${COVERED:-}"
RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"
JOBS="${CARGO_BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}"
BINIUS_HASH_SUITE="${BINIUS_HASH_SUITE:-sha256}"
BINIUS_LOG_INV_RATE="${BINIUS_LOG_INV_RATE:-1}"
BINIUS_ZK="${BINIUS_ZK:-0}"

TIME_BIN="/usr/bin/time"
if [ ! -x "$TIME_BIN" ]; then
  echo "binius64-jpeg.sh: GNU time ($TIME_BIN) is required for peak RSS measurement" >&2
  exit 2
fi

case "$THREADS" in
  ''|*[!0-9]*|0) echo "binius64-jpeg.sh: THREADS must be a positive integer (got '$THREADS')" >&2; exit 2 ;;
esac
case "$WARMUP" in
  ''|*[!0-9]*) echo "binius64-jpeg.sh: WARMUP must be a non-negative integer (got '$WARMUP')" >&2; exit 2 ;;
esac
case "$REPS" in
  ''|*[!0-9]*|0) echo "binius64-jpeg.sh: REPS must be a positive integer (got '$REPS')" >&2; exit 2 ;;
esac

INPUT_FILES=()
if [ "$#" -gt 0 ]; then
  INPUT_FILES=("$@")
elif [ -n "${FILES:-}" ]; then
  # shellcheck disable=SC2206
  INPUT_FILES=($FILES)
else
  INPUT_FILES=("$SCRIPT_DIR/../../jpeg-ref/tests/fixtures/halfscale_64x64_q75.jpg")
fi

mkdir -p "$WORK" "$WORK/logs/$SYSTEM"
RESULTS_CSV="$WORK/binius64-jpeg-results.csv"

csv_escape() {
  local val="$1"
  if [[ "$val" == *,* || "$val" == *\"* || "$val" == *$'\n'* ]]; then
    val="${val//\"/\"\"}"
    printf '"%s"' "$val"
  else
    printf '%s' "$val"
  fi
}

detect_cpu_model() {
  local model=""
  if command -v lscpu >/dev/null 2>&1; then
    model="$(lscpu 2>/dev/null | awk -F':' '/^Model name:/{sub(/^[ \t]+/, "", $2); sub(/[ \t]+$/, "", $2); print $2; exit}' || true)"
  fi
  if [ -z "$model" ] && [ -r /proc/cpuinfo ]; then
    model="$(awk -F':' '/^model name[ \t]*:/{sub(/^[ \t]+/, "", $2); sub(/[ \t]+$/, "", $2); print $2; exit}' /proc/cpuinfo || true)"
  fi
  if [ -z "$model" ] && command -v sysctl >/dev/null 2>&1; then
    model="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
  fi
  if [ -z "$model" ]; then
    model="$(uname -m)"
  fi
  printf '%s' "$model"
}

echo "== [$SYSTEM] Building binius64-jpeg (release --locked, RUSTFLAGS='$RUSTFLAGS', jobs=$JOBS) =="
(cd "$CRATE_DIR" && RUSTFLAGS="$RUSTFLAGS" cargo build --release --locked -j "$JOBS")

TARGET_DIR="${CARGO_TARGET_DIR:-$CRATE_DIR/target}"
BIN="$TARGET_DIR/release/binius64-jpeg"
if [ ! -x "$BIN" ]; then
  echo "binius64-jpeg.sh: expected binary not found at $BIN" >&2
  exit 1
fi

HOST="$(hostname -s 2>/dev/null || hostname)"
CPU_MODEL="$(detect_cpu_model)"
HOST_CSV="$(csv_escape "$HOST")"
CPU_CSV="$(csv_escape "$CPU_MODEL")"

if [ ! -s "$RESULTS_CSV" ]; then
  echo "system,commit,host,cpu_model,threads,rep,file,hashed_bytes,tokens,constraints,build_s,witness_s,prove_s,verify_s,proof_bytes,peak_rss_kib" > "$RESULTS_CSV"
fi

EXTRA_FLAGS=(
  --hash-suite "$BINIUS_HASH_SUITE"
  --log-inv-rate "$BINIUS_LOG_INV_RATE"
  --stats
)
if [ -n "$COVERED" ]; then
  EXTRA_FLAGS+=(--covered "$COVERED")
fi
if [ "$BINIUS_ZK" = "1" ]; then
  EXTRA_FLAGS+=(--zk)
fi

for jpg in "${INPUT_FILES[@]}"; do
  if [ ! -r "$jpg" ]; then
    echo "binius64-jpeg.sh: input file not readable: $jpg" >&2
    exit 2
  fi
  base="$(basename "$jpg")"
  safe_base="${base//[^A-Za-z0-9._-]/_}"

  total_runs=$((WARMUP + REPS))
  for run_idx in $(seq 1 "$total_runs"); do
    if [ "$run_idx" -le "$WARMUP" ]; then
      label="warmup${run_idx}"
      rep_num=0
    else
      rep_num=$((run_idx - WARMUP))
      label="rep${rep_num}"
    fi
    out_csv="$WORK/logs/$SYSTEM/${safe_base}_t${THREADS}_${label}.out"
    err_log="$WORK/logs/$SYSTEM/${safe_base}_t${THREADS}_${label}.err"
    tlog="$WORK/logs/$SYSTEM/${safe_base}_t${THREADS}_${label}.time"

    echo "== [$SYSTEM] file=$base threads=$THREADS run=$label ($run_idx/$total_runs) =="
    "$TIME_BIN" -v -o "$tlog" env RAYON_NUM_THREADS="$THREADS" \
      "$BIN" "$jpg" "${EXTRA_FLAGS[@]}" \
      > "$out_csv" 2> "$err_log"

    csv_line="$(tail -n 1 "$out_csv")"
    peak_rss_kib="$(awk '/Maximum resident set size/{print $NF}' "$tlog" | tail -n 1)"
    if [ -z "$csv_line" ] || [ -z "$peak_rss_kib" ]; then
      echo "binius64-jpeg.sh: failed to parse output (out=$out_csv, err=$err_log, time=$tlog)" >&2
      exit 1
    fi

    # csv_line: system,file,hashed_bytes,tokens,constraints,build_s,witness_s,prove_s,verify_s,proof_bytes
    sys_col="${csv_line%%,*}"
    rest_cols="${csv_line#*,}"
    echo "   ${csv_line} peak_rss=${peak_rss_kib}KiB"
    if [ "$rep_num" -gt 0 ]; then
      echo "${sys_col},${COMMIT},${HOST_CSV},${CPU_CSV},${THREADS},${rep_num},${rest_cols},${peak_rss_kib}" >> "$RESULTS_CSV"
    fi
  done
done

echo "== [$SYSTEM] Done. Results appended to $RESULTS_CSV =="
