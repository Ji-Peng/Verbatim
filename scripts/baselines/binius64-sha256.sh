#!/usr/bin/env bash
# Same-hardware SHA-256 proving baseline for upstream Binius64 (binius-zk/binius64).
#
# Clones the pinned upstream Binius64 commit, builds the unmodified upstream
# `binius-examples` binary in release mode with target-cpu=native, runs
# `binius-examples sha256 prove --message-len <N>` for 1 warm-up + REPS timed runs
# per byte length under /usr/bin/time -v with RAYON_NUM_THREADS=$THREADS, parses
# witness-generation + prove time, verify time, exact proof size, and peak RSS,
# and appends rows to $WORK/results.csv.
#
# Environment variables:
#   WORK                 Scratch directory for source, logs, and results.csv (default: $PWD/baseline-work)
#   THREADS              Rayon thread count via RAYON_NUM_THREADS (default: 16)
#   REPS                 Timed repetitions per size after 1 warm-up (default: 5)
#   SIZES                Space- or comma-separated input byte lengths (default: "1048576 4194304")
#   SRC_DIR              Optional pre-existing clone directory (default: $WORK/src/binius64)
#   RUSTFLAGS            Compiler flags (default: "-C target-cpu=native")
#   BINIUS_HASH_SUITE    Merkle hash suite: sha256 (default, upstream) or blake3
#   BINIUS_LOG_INV_RATE  FRI log inverse rate (default: 1, upstream)
#   BINIUS_ZK            0 = transparent/clear (default, upstream), 1 = pass --zk
set -euo pipefail

REPO_URL="https://github.com/binius-zk/binius64.git"
COMMIT="487127b4af96f5d0c0bf2c960fcd0c706ef13b11"
SYSTEM="binius64"

WORK="${WORK:-$PWD/baseline-work}"
THREADS="${THREADS:-16}"
REPS="${REPS:-5}"
SIZES="${SIZES:-1048576 4194304}"
SRC_DIR="${SRC_DIR:-$WORK/src/binius64}"
RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"
JOBS="${CARGO_BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}"
BINIUS_HASH_SUITE="${BINIUS_HASH_SUITE:-sha256}"
BINIUS_LOG_INV_RATE="${BINIUS_LOG_INV_RATE:-1}"
BINIUS_ZK="${BINIUS_ZK:-0}"

TIME_BIN="/usr/bin/time"
if [ ! -x "$TIME_BIN" ]; then
  echo "binius64-sha256.sh: GNU time ($TIME_BIN) is required for peak RSS measurement" >&2
  exit 2
fi

case "$THREADS" in
  ''|*[!0-9]*|0) echo "binius64-sha256.sh: THREADS must be a positive integer (got '$THREADS')" >&2; exit 2 ;;
esac
case "$REPS" in
  ''|*[!0-9]*|0) echo "binius64-sha256.sh: REPS must be a positive integer (got '$REPS')" >&2; exit 2 ;;
esac

mkdir -p "$WORK" "$WORK/logs/$SYSTEM" "$(dirname "$SRC_DIR")"
RESULTS_CSV="$WORK/results.csv"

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

clone_pinned() {
  if [ -d "$SRC_DIR/.git" ]; then
    local cur
    cur="$(git -C "$SRC_DIR" rev-parse HEAD 2>/dev/null || true)"
    if [ "$cur" = "$COMMIT" ]; then
      echo "== [$SYSTEM] Using existing checkout at $SRC_DIR ($COMMIT) =="
      return 0
    fi
    echo "== [$SYSTEM] Checking out pinned commit $COMMIT in $SRC_DIR =="
    if ! git -C "$SRC_DIR" cat-file -e "${COMMIT}^{commit}" 2>/dev/null; then
      git -C "$SRC_DIR" fetch --depth 1 origin "$COMMIT" 2>/dev/null \
        || git -C "$SRC_DIR" fetch origin
    fi
    git -C "$SRC_DIR" checkout --quiet "$COMMIT"
    return 0
  fi

  echo "== [$SYSTEM] Cloning $REPO_URL at $COMMIT into $SRC_DIR =="
  rm -rf "$SRC_DIR"
  mkdir -p "$SRC_DIR"
  git init -q "$SRC_DIR"
  git -C "$SRC_DIR" remote add origin "$REPO_URL"
  if git -C "$SRC_DIR" fetch --depth 1 -q origin "$COMMIT" 2>/dev/null; then
    git -C "$SRC_DIR" checkout --quiet FETCH_HEAD
  else
    rm -rf "$SRC_DIR"
    git clone "$REPO_URL" "$SRC_DIR"
    git -C "$SRC_DIR" checkout --quiet "$COMMIT"
  fi
}

# Avoid triggering an unexpected rustup download when rust-toolchain.toml pins a
# specific patch release not installed locally (e.g., on offline compute nodes).
select_toolchain() {
  if [ -n "${RUSTUP_TOOLCHAIN:-}" ]; then
    return 0
  fi
  if [ -f "$SRC_DIR/rust-toolchain.toml" ] && command -v rustup >/dev/null 2>&1; then
    local pinned
    pinned="$(awk -F'"' '/^channel[[:space:]]*=/{print $2; exit}' "$SRC_DIR/rust-toolchain.toml" || true)"
    if [ -n "$pinned" ] && ! rustup toolchain list 2>/dev/null | grep -q "^${pinned}"; then
      echo "== [$SYSTEM] Pinned toolchain '$pinned' not installed; using host 'stable' toolchain =="
      export RUSTUP_TOOLCHAIN="stable"
    fi
  fi
}

# Parse a tracing-forest duration token ("123ns", "45.6µs", "45.6us", "72.3ms", "1.04s")
# from a top-level INFO span line matching regex $1 in log file $2, returning seconds.
parse_top_span_secs() {
  local span_name="$1"
  local logfile="$2"
  awk -v span="$span_name" '
    function dur_to_s(tok,    val, unit) {
      if (tok ~ /ns$/) { val = tok; sub(/ns$/, "", val); return val * 1e-9 }
      if (tok ~ /µs$/) { val = tok; sub(/µs$/, "", val); return val * 1e-6 }
      if (tok ~ /us$/) { val = tok; sub(/us$/, "", val); return val * 1e-6 }
      if (tok ~ /ms$/) { val = tok; sub(/ms$/, "", val); return val * 1e-3 }
      if (tok ~ /s$/)  { val = tok; sub(/s$/,  "", val); return val * 1.0  }
      return -1
    }
    {
      gsub(/\033\[[0-9;]*m/, "")
      if ($0 ~ ("^INFO[[:space:]]+" span "[[:space:]]+\\[")) {
        tok = $0
        sub(/^[^\[]*\[[[:space:]]*/, "", tok)
        sub(/[[:space:]|].*$/, "", tok)
        s = dur_to_s(tok)
        if (s >= 0) {
          last = s
          found = 1
        }
      }
    }
    END {
      if (found) printf "%.6f\n", last
    }
  ' "$logfile"
}

clone_pinned
select_toolchain

echo "== [$SYSTEM] Building binius-examples (release, RUSTFLAGS='$RUSTFLAGS', jobs=$JOBS) =="
(cd "$SRC_DIR" && RUSTFLAGS="$RUSTFLAGS" cargo build --release -j "$JOBS" -p binius-examples --bin binius-examples)

TARGET_DIR="${CARGO_TARGET_DIR:-$SRC_DIR/target}"
BIN="$TARGET_DIR/release/binius-examples"
if [ ! -x "$BIN" ]; then
  echo "binius64-sha256.sh: expected binary not found at $BIN" >&2
  exit 1
fi

HOST="$(hostname -s 2>/dev/null || hostname)"
CPU_MODEL="$(detect_cpu_model)"
HOST_CSV="$(csv_escape "$HOST")"
CPU_CSV="$(csv_escape "$CPU_MODEL")"

if [ ! -s "$RESULTS_CSV" ]; then
  echo "system,commit,host,cpu_model,threads,input_bytes,rep,prove_s,verify_s,proof_bytes,peak_rss_kib" > "$RESULTS_CSV"
fi

EXTRA_FLAGS=()
if [ "$BINIUS_ZK" = "1" ]; then
  EXTRA_FLAGS+=(--zk)
fi

SIZES_NORM="${SIZES//,/ }"
for input_bytes in $SIZES_NORM; do
  case "$input_bytes" in
    ''|*[!0-9]*|0)
      echo "binius64-sha256.sh: invalid byte size '$input_bytes'" >&2
      exit 2
      ;;
  esac

  total_runs=$((1 + REPS))
  for run_idx in $(seq 0 "$REPS"); do
    if [ "$run_idx" -eq 0 ]; then
      label="warmup"
    else
      label="rep${run_idx}"
    fi
    log="$WORK/logs/$SYSTEM/n${input_bytes}_t${THREADS}_${label}.log"
    tlog="$WORK/logs/$SYSTEM/n${input_bytes}_t${THREADS}_${label}.time"

    echo "== [$SYSTEM] input_bytes=$input_bytes threads=$THREADS run=$label ($((run_idx + 1))/$total_runs) =="
    "$TIME_BIN" -v -o "$tlog" env RAYON_NUM_THREADS="$THREADS" RUST_LOG=info \
      "$BIN" sha256 prove \
      --message-len "$input_bytes" \
      --hash-suite "$BINIUS_HASH_SUITE" \
      --log-inv-rate "$BINIUS_LOG_INV_RATE" \
      "${EXTRA_FLAGS[@]}" \
      > "$log" 2>&1

    wit_s="$(parse_top_span_secs "Generating witness" "$log")"
    prover_only_s="$(parse_top_span_secs "Prove" "$log")"
    verify_s="$(parse_top_span_secs "Verify" "$log")"
    proof_bytes="$(awk '
      { gsub(/\033\[[0-9;]*m/, "") }
      /proof_size_bytes:/ {
        for (i = 1; i <= NF; i++) {
          if ($i == "proof_size_bytes:") { exact = $(i+1); break }
        }
      }
      /Proof size:[[:space:]]+[0-9]+[[:space:]]+KiB/ {
        for (i = 1; i <= NF; i++) {
          if ($i == "size:") { kib = $(i+1); break }
        }
      }
      END {
        if (exact != "") print exact
        else if (kib != "") print kib * 1024
      }
    ' "$log")"
    peak_rss_kib="$(awk '/Maximum resident set size/{print $NF}' "$tlog" | tail -n 1)"

    if [ -z "$wit_s" ] || [ -z "$prover_only_s" ] || [ -z "$verify_s" ] || [ -z "$peak_rss_kib" ]; then
      echo "binius64-sha256.sh: failed to parse metrics (wit='$wit_s' prove='$prover_only_s' verify='$verify_s' rss='$peak_rss_kib'; log=$log, time=$tlog)" >&2
      exit 1
    fi

    prove_s="$(awk -v w="$wit_s" -v p="$prover_only_s" 'BEGIN { printf "%.6f", w + p }')"
    echo "   prove=${prove_s}s (wit=${wit_s}s + prover=${prover_only_s}s) verify=${verify_s}s proof=${proof_bytes}B peak_rss=${peak_rss_kib}KiB"
    if [ "$run_idx" -gt 0 ]; then
      echo "${SYSTEM},${COMMIT},${HOST_CSV},${CPU_CSV},${THREADS},${input_bytes},${run_idx},${prove_s},${verify_s},${proof_bytes},${peak_rss_kib}" >> "$RESULTS_CSV"
    fi
  done
done

echo "== [$SYSTEM] Done. Results appended to $RESULTS_CSV =="
