#!/bin/bash
# One-command Apple silicon benchmark matrix for Verbatim (tuned for the M4 family, e.g. an M4 Pro
# with 8 performance + 4 efficiency cores and 24 GB). Also runs on Linux for a smoke test.
#
# Steps: check the pinned toolchain; build the release CLIs with RUSTFLAGS (default
# "-C target-cpu=apple-m4" on an M4-family Mac, "-C target-cpu=native" on other Apple silicon,
# unset on Linux); run the crate test suites (ci-macos.sh); log the
# machine; generate the synthetic signed 4000x3000 and 6000x5000 4:2:0 inputs (gen-synthetic.sh,
# fixed seed) and add corpus/real/pixel10-1.jpg when present; then prove and verify every cell:
#   inputs   synth12 (4000x3000), synth30 (6000x5000, coefficient edits only), pixel (pixel10-1,
#            3072x4080, if present)
#   edits    quarter crop, grayscale, redaction, 2x downscale (half-scale and RGB box;
#            12 MP-class inputs only)
#   modes    zk (--zk) and clear (--profile fast), interleaved run by run
#   threads  RAYON_NUM_THREADS = the performance-core count (headline; hw.perflevel0.physicalcpu,
#            8 where unknown) and all cores for every cell; scaling series 1, 2, 4, 8 for crop,
#            grayscale, halfscale and downscale on synth12
#   runs     1 warm-up + 5 timed runs per cell; every proof is checked by a separate
#            `verify-edit --mode zk|fast` process and its digest against the C2PA manifest hash
# Wall time and peak RSS of every prover and verifier process come from rusage-run.py
# (getrusage of the child; no GNU time, taskset or perf). Raw logs go to OUT/raw, per-run rows to
# OUT/runs.csv, medians of the timed runs to OUT/medians.csv, machine and build info to OUT/env.
#
# The 12 MP downscale peaks near 25-29 GiB at FLOCK_LOW_MEMORY=0 (about 18 GiB at level 3). With
# --downscale-low-memory auto (default): at least 40 GiB of RAM runs the downscale cells at level 0
# plus one FLOCK_LOW_MEMORY=3 cell at the headline thread count; 32-39 GiB runs them at level 3
# plus one level-0 probe cell; below 32 GiB at level 3 only. vm.swapusage is logged per cell.
#
# The run time is estimated before anything heavy starts (default matrix: a few hours, well
# inside 24 h). Cells run in priority order (headline threads, 30 MP, all cores, scaling);
# a cell whose estimate would cross --deadline-hours (default 20) is skipped and reported.
# Paths written to OUT and printed show $HOME as ~.
# Written for bash 3.2 (macOS /bin/bash); needs python3 (Xcode Command Line Tools).
#
# Usage:
#   scripts/artifact/mac-matrix.sh [--quick] [--estimate-only] [--out-dir DIR] [--resume DIR]
#       [--skip-tests] [--skip-build] [--test-threads N] [--jobs N]
#       [--inputs "synth12 synth30 pixel"] [--pixel PATH] [--modes "zk clear"]
#       [--threads "P ALL"] [--scaling-threads "1 2 4 8"] [--scaling-edits "crop grayscale halfscale downscale"]
#       [--scaling-inputs "synth12"] [--warmup N] [--reps N] [--timeout SEC]
#       [--downscale-low-memory auto|0|1|2|3] [--deadline-hours H] [--cooldown SEC] [--keep-proofs]
#
#   --quick          Smoke test: one 1024x768 synthetic input, threads 8 and scaling 1, no
#                    warm-up, 1 timed run, tests skipped (add --with-tests to keep them);
#                    a few minutes after the build.
#   --estimate-only  Print the plan and the time estimate, then exit.
#   --resume DIR     Continue a stopped run in its results directory DIR with the options of that
#                    run (options given here override them): keeps runs.csv and cells.csv, skips
#                    the crate tests if they finished and every run already PASS, reruns the
#                    warm-up of a cell that still has runs to do, appends new rows, and recomputes
#                    medians.csv and summary.txt from all rows (the last row of a run counts).
#
# Environment: RUSTFLAGS (overrides the default above), CARGO_TARGET_DIR (default verbatim/target).

set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OS="$(uname -s)"
ARCH="$(uname -m)"

# Keep the Mac awake for the whole run (idle sleep would stall or skew timings).
if [ "$OS" = Darwin ] && [ -z "$MAC_MATRIX_AWAKE" ] && command -v caffeinate >/dev/null 2>&1; then
  export MAC_MATRIX_AWAKE=1
  exec caffeinate -ims /bin/bash "$0" "$@"
fi

QUICK=0; ESTIMATE_ONLY=0; WITH_TESTS=""
OUT_DIR=""; SKIP_TESTS=""; SKIP_BUILD=0; TEST_THREADS=""; JOBS=""
INPUTS=""; PIXEL_PATH="$REPO_ROOT/corpus/real/pixel10-1.jpg"; MODES="zk clear"
THREADS_MAIN=""; THREADS_SCALING=""; SCALING_EDITS="crop grayscale halfscale downscale"; SCALING_INPUTS=""
WARMUP=""; REPS=""; TIMEOUT=""; DOWNSCALE_LM="auto"; DEADLINE_HOURS=20; COOLDOWN=0; KEEP_PROOFS=0

usage() {
  sed -n '2,/^set -o/ { /^#/s/^# \{0,1\}//p; }' "$0"
  exit "${1:-0}"
}
# Path for display and for files in OUT: $HOME shown as ~.
show_path() {
  case "$1" in "$HOME"/*) printf '~/%s\n' "${1#"$HOME"/}" ;; *) printf '%s\n' "$1" ;; esac
}

# --resume DIR: the options of the stopped run (OUT/env/args.txt, one per line, a leading ~/
# standing for $HOME) go before the options given now, so the new ones win.
RESUME_DIR=""
prev_arg=""
for a in "$@"; do
  [ "$prev_arg" = --resume ] && RESUME_DIR="$a"
  prev_arg="$a"
done
if [ -n "$RESUME_DIR" ] && [ -f "$RESUME_DIR/env/args.txt" ]; then
  SAVED_ARGS=()
  while IFS= read -r a; do
    case "$a" in "~/"*) a="$HOME/${a#"~/"}" ;; esac
    SAVED_ARGS[${#SAVED_ARGS[@]}]="$a"
  done < "$RESUME_DIR/env/args.txt"
  set -- "${SAVED_ARGS[@]}" "$@"
fi

RUN_ARGS=()  # options to save for --resume
while [ $# -gt 0 ]; do
  case "$1" in
    --resume|--out-dir|--estimate-only|-h|--help) ;;
    --quick|--with-tests|--skip-tests|--skip-build|--keep-proofs) RUN_ARGS[${#RUN_ARGS[@]}]="$1" ;;
    *) RUN_ARGS[${#RUN_ARGS[@]}]="$1"; [ $# -ge 2 ] && RUN_ARGS[${#RUN_ARGS[@]}]="$2" ;;
  esac
  case "$1" in
    --quick) QUICK=1; shift ;;
    --estimate-only) ESTIMATE_ONLY=1; shift ;;
    --with-tests) WITH_TESTS=1; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --resume) RESUME_DIR="$2"; shift 2 ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --test-threads) TEST_THREADS="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --inputs) INPUTS="$2"; shift 2 ;;
    --pixel) PIXEL_PATH="$2"; shift 2 ;;
    --modes) MODES="$2"; shift 2 ;;
    --threads) THREADS_MAIN="$2"; shift 2 ;;
    --scaling-threads) THREADS_SCALING="$2"; shift 2 ;;
    --scaling-edits) SCALING_EDITS="$2"; shift 2 ;;
    --scaling-inputs) SCALING_INPUTS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --downscale-low-memory) DOWNSCALE_LM="$2"; shift 2 ;;
    --deadline-hours) DEADLINE_HOURS="$2"; shift 2 ;;
    --cooldown) COOLDOWN="$2"; shift 2 ;;
    --keep-proofs) KEEP_PROOFS=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "mac-matrix.sh: unknown argument $1" >&2; usage 2 ;;
  esac
done

if [ "$OS" = Darwin ]; then
  NCPU="$(sysctl -n hw.ncpu)"; MEM_BYTES="$(sysctl -n hw.memsize)"
  P_CORES="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null)"
  SHA256="shasum -a 256"
else
  NCPU="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)"
  MEM_BYTES="$(awk '/^MemTotal:/{printf "%d", $2 * 1024}' /proc/meminfo 2>/dev/null)"
  P_CORES=""
  SHA256="sha256sum"
fi
case "$P_CORES" in ''|0|*[!0-9]*) P_CORES=8 ;; esac
[ "$P_CORES" -le "$NCPU" ] || P_CORES="$NCPU"
MEM_GIB=$(( ${MEM_BYTES:-0} / 1073741824 ))

if [ "$QUICK" -eq 1 ]; then
  : "${INPUTS:=small}" "${THREADS_MAIN:=$P_CORES}" "${THREADS_SCALING:=1}" "${SCALING_INPUTS:=small}"
  : "${WARMUP:=0}" "${REPS:=1}" "${TIMEOUT:=600}"
  [ -n "$SKIP_TESTS" ] || { [ -n "$WITH_TESTS" ] && SKIP_TESTS=0 || SKIP_TESTS=1; }
else
  : "${INPUTS:=synth12 synth30 pixel}" "${THREADS_MAIN:=$P_CORES $NCPU}" "${THREADS_SCALING:=1 2 4 8}"
  : "${SCALING_INPUTS:=synth12}" "${WARMUP:=1}" "${REPS:=5}" "${TIMEOUT:=1800}"
  : "${SKIP_TESTS:=0}"
fi

[ -n "$JOBS" ] || JOBS="$NCPU"
if [ -z "${RUSTFLAGS+set}" ] && [ "$OS" = Darwin ] && [ "$ARCH" = arm64 ]; then
  # apple-m4 code can stop with an illegal instruction on an M1-M3; those build for the host.
  case "$(sysctl -n machdep.cpu.brand_string 2>/dev/null)" in
    "Apple M4"*) RUSTFLAGS="-C target-cpu=apple-m4" ;;
    *) RUSTFLAGS="-C target-cpu=native" ;;
  esac
fi
[ -n "${RUSTFLAGS+set}" ] && export RUSTFLAGS

if [ "$DOWNSCALE_LM" = auto ]; then
  # The level-0 probe (25-29 GiB) is left out below 32 GiB of RAM.
  if [ "$MEM_GIB" -ge 40 ]; then DS_LM_LIST="0"; DS_PROBE_LM="3"
  elif [ "$MEM_GIB" -ge 32 ]; then DS_LM_LIST="3"; DS_PROBE_LM="0"
  else DS_LM_LIST="3"; DS_PROBE_LM=""; fi
else
  DS_LM_LIST="$DOWNSCALE_LM"; DS_PROBE_LM=""
fi
HEADLINE_T="${THREADS_MAIN%% *}"

command -v python3 >/dev/null 2>&1 || { echo "mac-matrix.sh: python3 is required" >&2; exit 2; }
RUSAGE="$SCRIPT_DIR/rusage-run.py"

# ---- Inputs ------------------------------------------------------------------------------------
# input_info NAME sets FILE (basename), MP, CROP, REDACT, DS (1 if the downscale runs on it).
input_info() {
  case "$1" in
    synth12) FILE=synth-4000x3000-420.jpg; MP=12.0; CROP=992,752,2000,1504; REDACT=1360,1024,1264,944; DS=1 ;;
    synth30) FILE=synth-6000x5000-420.jpg; MP=30.0; CROP=1488,1248,3008,2512; REDACT=2048,1712,1904,1584; DS=0 ;;
    pixel)   FILE=pixel10-1.jpg;           MP=12.5; CROP=768,1024,1536,2032; REDACT=1024,1424,1024,1232; DS=1 ;;
    small)   FILE=synth-1024x768-420.jpg;  MP=0.79; CROP=256,192,512,384; REDACT=384,288,256,192; DS=1 ;;
    *) return 1 ;;
  esac
}

ACTIVE_INPUTS=""
for in_name in $INPUTS; do
  input_info "$in_name" || { echo "mac-matrix.sh: unknown input $in_name" >&2; exit 2; }
  if [ "$in_name" = pixel ] && [ ! -r "$PIXEL_PATH" ]; then
    echo "note: $(show_path "$PIXEL_PATH") not present; the pixel10-1 cells are left out"
    continue
  fi
  ACTIVE_INPUTS="$ACTIVE_INPUTS $in_name"
done

# ---- Plan: one cell = (input, edit, threads, low-memory level); modes alternate inside -------
PLAN=""
add_cell() {  # input edit threads lm group
  case " $PLAN " in *" $1:$2:$3:$4:"*) return ;; esac
  PLAN="$PLAN $1:$2:$3:$4:$5"
}
edits_of() {  # input -> edit list
  input_info "$1"
  if [ "$DS" -eq 1 ]; then echo "crop grayscale redact halfscale downscale"; else echo "crop grayscale redact"; fi
}
lm_of() {  # edit -> low-memory levels of the regular cells
  if [ "$1" = downscale ] || [ "$1" = halfscale ]; then echo "$DS_LM_LIST"; else echo 0; fi
}
# Group 1: headline threads, 12 MP-class inputs. Group 2: 30 MP and the downscale probes.
for in_name in $ACTIVE_INPUTS; do
  [ "$in_name" = synth30 ] && continue
  for e in $(edits_of "$in_name"); do for lm in $(lm_of "$e"); do add_cell "$in_name" "$e" "$HEADLINE_T" "$lm" 1; done; done
done
for in_name in $ACTIVE_INPUTS; do
  if [ "$in_name" = synth30 ]; then
    for e in $(edits_of "$in_name"); do add_cell "$in_name" "$e" "$HEADLINE_T" 0 2; done
  elif [ -n "$DS_PROBE_LM" ]; then
    input_info "$in_name"
    if [ "$DS" -eq 1 ]; then
      add_cell "$in_name" halfscale "$HEADLINE_T" "$DS_PROBE_LM" 2
      add_cell "$in_name" downscale "$HEADLINE_T" "$DS_PROBE_LM" 2
    fi
  fi
done
# Group 3: the other main thread counts. Group 4: the scaling series.
for t in $THREADS_MAIN; do
  [ "$t" = "$HEADLINE_T" ] && continue
  for in_name in $ACTIVE_INPUTS; do
    for e in $(edits_of "$in_name"); do for lm in $(lm_of "$e"); do add_cell "$in_name" "$e" "$t" "$lm" 3; done; done
  done
done
for t in $THREADS_SCALING; do
  for in_name in $SCALING_INPUTS; do
    case " $ACTIVE_INPUTS " in *" $in_name "*) ;; *) continue ;; esac
    for e in $SCALING_EDITS; do
      case " $(edits_of "$in_name") " in *" $e "*) ;; *) continue ;; esac
      for lm in $(lm_of "$e"); do add_cell "$in_name" "$e" "$t" "$lm" 4; done
    done
  done
done

# Seconds per run of one mode (prover process + verifier process). Rough Apple-silicon model:
# 12 MP coefficient edit 8 s clear / 10 s zk at 8 threads, downscale 25 / 32 s; linear in MP;
# thread factors 1:5.0 2:2.8 4:1.6 8:1.0 14:0.85; FLOCK_LOW_MEMORY >= 1 costs 1.4x.
run_cost() {  # mp edit mode threads lm
  awk -v mp="$1" -v e="$2" -v m="$3" -v t="$4" -v lm="$5" 'BEGIN {
    b = (e == "downscale") ? (m == "zk" ? 32 : 25) : (e == "halfscale") ? (m == "zk" ? 20 : 16) : (m == "zk" ? 10 : 8)
    f = (t <= 1) ? 5.0 : (t <= 2) ? 2.8 : (t <= 4) ? 1.6 : (t <= 8) ? 8.0 / t : 0.85
    c = b * (mp / 12.0) * f * (lm > 0 ? 1.4 : 1.0)
    printf "%.1f", (c < 2 ? 2 : c) }'
}
cell_cost() {  # input edit threads lm -> seconds for the whole cell
  input_info "$1"
  local tot=0 m c
  for m in $MODES; do
    c="$(run_cost "$MP" "$2" "$m" "$3" "$4")"
    tot="$(awk -v a="$tot" -v b="$c" -v n=$((WARMUP + REPS)) 'BEGIN{printf "%.1f", a + b * n}')"
  done
  echo "$tot"
}

N_CELLS=0; CELLS_S=0
PLAN_TXT=""
for cell in $PLAN; do
  IFS=: read -r c_in c_e c_t c_lm c_g <<< "$cell"
  cs="$(cell_cost "$c_in" "$c_e" "$c_t" "$c_lm")"
  CELLS_S="$(awk -v a="$CELLS_S" -v b="$cs" 'BEGIN{printf "%.1f", a + b}')"
  N_CELLS=$((N_CELLS + 1))
  PLAN_TXT="$PLAN_TXT$(printf '  g%s %-8s %-10s threads=%-3s low_memory=%s  ~%6.0f s' "$c_g" "$c_in" "$c_e" "$c_t" "$c_lm" "$cs")
"
done
N_MODES=$(echo "$MODES" | wc -w | tr -d ' ')
EST_BUILD=$([ "$SKIP_BUILD" -eq 1 ] && echo 0 || echo 900)
EST_TESTS=$([ "$SKIP_TESTS" -eq 1 ] && echo 0 || echo 3600)
EST_TOTAL="$(awk -v a="$CELLS_S" -v b="$EST_BUILD" -v c="$EST_TESTS" 'BEGIN{printf "%d", a + b + c + 180}')"
DEADLINE_S="$(awk -v h="$DEADLINE_HOURS" 'BEGIN{printf "%d", h * 3600}')"

print_plan() {
  local probe=""
  [ -n "$DS_PROBE_LM" ] && probe=" + one probe cell at $DS_PROBE_LM"
  echo "=== mac-matrix plan: $OS $ARCH, $NCPU CPUs ($P_CORES performance cores), $MEM_GIB GiB RAM ==="
  echo "inputs:$ACTIVE_INPUTS | modes: $MODES | threads: $THREADS_MAIN | scaling: $THREADS_SCALING for $SCALING_EDITS on $SCALING_INPUTS"
  echo "runs per cell and mode: $WARMUP warm-up + $REPS timed | downscale FLOCK_LOW_MEMORY: $DS_LM_LIST$probe"
  echo "RUSTFLAGS: ${RUSTFLAGS:-<unset: workspace target-cpu=native>}"
  echo "cells: $N_CELLS, with $((N_CELLS * N_MODES * (WARMUP + REPS))) prover + verifier process pairs"
  printf '%s' "$PLAN_TXT"
  echo "estimate: build ~$((EST_BUILD / 60)) min, tests ~$((EST_TESTS / 60)) min, matrix ~$(awk -v s="$CELLS_S" 'BEGIN{printf "%.0f", s / 60}') min"
  echo "          total ~$(awk -v s="$EST_TOTAL" 'BEGIN{printf "%.1f", s / 3600}') h; the model is rough, and twice that is ~$(awk -v s="$EST_TOTAL" 'BEGIN{printf "%.1f", 2 * s / 3600}') h"
  echo "deadline: cells that would end after $DEADLINE_HOURS h are skipped"
}
print_plan
[ "$ESTIMATE_ONLY" -eq 1 ] && exit 0
if [ "$N_CELLS" -eq 0 ]; then echo "mac-matrix.sh: empty matrix" >&2; exit 2; fi

T_START="$(date +%s)"
if [ -n "$RESUME_DIR" ]; then
  [ -f "$RESUME_DIR/runs.csv" ] || { echo "mac-matrix.sh: --resume: no runs.csv in $(show_path "$RESUME_DIR")" >&2; exit 2; }
  OUT_DIR="$RESUME_DIR"
fi
[ -n "$OUT_DIR" ] || OUT_DIR="$REPO_ROOT/results/mac-matrix-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT_DIR/raw" "$OUT_DIR/env" "$OUT_DIR/inputs" || exit 2
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
print_plan > "$OUT_DIR/plan.txt"
if [ ${#RUN_ARGS[@]} -gt 0 ]; then
  for a in "${RUN_ARGS[@]}"; do show_path "$a"; done > "$OUT_DIR/env/args.txt"
else
  : > "$OUT_DIR/env/args.txt"
fi
if [ -n "$RESUME_DIR" ]; then
  echo "resumed: $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT_DIR/env/resume.txt"
  echo "output: $(show_path "$OUT_DIR") (resumed)"
else
  echo "output: $(show_path "$OUT_DIR")"
fi

# scrub_paths PATH...: replace $HOME with ~ in the text files under each PATH (inputs/ and binary
# files are left alone), so the results directory carries no user name.
scrub_paths() {
  [ $# -gt 0 ] || return 0
  python3 -I - "$HOME" "$@" <<'PY'
import os, re, sys

home = sys.argv[1].rstrip("/")
if len(home) < 2:
    sys.exit(0)
pat = re.compile(re.escape(home.encode()) + rb"(?![\w.-])")

def scrub(p):
    if p.endswith((".proof", ".jpg", ".c2pa-claim")):
        return
    try:
        with open(p, "rb") as f:
            data = f.read()
    except OSError:
        return
    if b"\0" in data[:65536]:
        return
    new = pat.sub(b"~", data)
    if new != data:
        with open(p, "wb") as f:
            f.write(new)

for root in sys.argv[2:]:
    if os.path.isdir(root):
        for d, subdirs, files in os.walk(root):
            subdirs[:] = [s for s in subdirs if s != "inputs"]
            for name in files:
                scrub(os.path.join(d, name))
    else:
        scrub(root)
PY
}

# ---- Toolchain, build and tests ---------------------------------------------------------------
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/verbatim/target}"
PROVE_EDIT="$TARGET_DIR/release/examples/prove-edit"
VERIFY_EDIT="$TARGET_DIR/release/examples/verify-edit"
EXTRACT_CLAIM="$TARGET_DIR/release/extract-claim"

# A fresh shell after the rustup install may not have cargo on PATH yet; ci-macos.sh does the same.
if [ "$OS" = Darwin ] && ! xcrun --find cc >/dev/null 2>&1; then
  echo "mac-matrix.sh: the Xcode Command Line Tools are required (run: xcode-select --install)" >&2
  exit 2
fi
if ! command -v cargo >/dev/null 2>&1 && [ -x "$HOME/.cargo/bin/cargo" ]; then
  PATH="$HOME/.cargo/bin:$PATH"; export PATH
fi

TESTS_STATUS="skipped"
TESTS_FILE="$OUT_DIR/env/tests-status.txt"
if [ -n "$RESUME_DIR" ] && [ "$SKIP_TESTS" -eq 0 ] && [ -s "$TESTS_FILE" ]; then
  TESTS_STATUS="$(cat "$TESTS_FILE")"
  SKIP_TESTS=1
  echo "== Crate tests: finished in the earlier run ($TESTS_STATUS) =="
fi
if [ "$SKIP_TESTS" -eq 0 ]; then
  echo "== Toolchain, release build and crate tests (ci-macos.sh) =="
  CI_ARGS=(--log-dir "$OUT_DIR/tests" --jobs "$JOBS")
  [ -n "$TEST_THREADS" ] && CI_ARGS=("${CI_ARGS[@]}" --test-threads "$TEST_THREADS")
  [ "$SKIP_BUILD" -eq 1 ] && CI_ARGS=("${CI_ARGS[@]}" --skip-build)
  if /bin/bash "$SCRIPT_DIR/ci-macos.sh" "${CI_ARGS[@]}"; then
    TESTS_STATUS="pass"
  else
    TESTS_STATUS="FAIL (see tests/summary.txt)"
    echo "warning: crate tests failed; the benchmark goes on (every proof is still verified)" >&2
  fi
  echo "$TESTS_STATUS" > "$TESTS_FILE"
  scrub_paths "$OUT_DIR/tests"
fi
if ! command -v cargo >/dev/null 2>&1; then
  echo "mac-matrix.sh: cargo not found; install Rust with rustup (README-macOS.md) and open a new terminal" >&2
  exit 2
fi
if [ "$SKIP_BUILD" -eq 0 ] || [ ! -x "$PROVE_EDIT" ] || [ ! -x "$VERIFY_EDIT" ] || [ ! -x "$EXTRACT_CLAIM" ]; then
  echo "== Building release CLIs (RUSTFLAGS=${RUSTFLAGS:-<unset>}) =="
  (cd "$REPO_ROOT/verbatim" && cargo build --release --locked -j "$JOBS" \
    -p verbatim-jpeg --example prove-edit --example prove-crop --example verify-edit \
    -p verbatim-c2pa --bin extract-claim --bin verify-claim --bin verify-provenance --example gen-synthetic) \
    > "$OUT_DIR/env/build.log" 2>&1
  rc=$?
  scrub_paths "$OUT_DIR/env/build.log"
  if [ "$rc" -ne 0 ]; then
    tail -n 30 "$OUT_DIR/env/build.log" >&2; echo "mac-matrix.sh: build failed" >&2; exit 1
  fi
fi

# ---- Machine and build record (no host names or user paths) ----------------------------------
PREV_BINS=""
[ -n "$RESUME_DIR" ] && [ -f "$OUT_DIR/env/build.txt" ] && PREV_BINS="$(sed -n '/^--- binaries/,$p' "$OUT_DIR/env/build.txt")"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "os: $(uname -srm)"
  echo "rustflags: ${RUSTFLAGS:-<unset: workspace target-cpu=native>}"
  echo "env: $(env | grep -E '^(RAYON_|FLOCK_|PCS_|VERBATIM_)' | tr '\n' ' ')"
  echo "tests: $TESTS_STATUS"
  echo "--- rustc -Vv"; (cd "$REPO_ROOT/verbatim" && rustc -Vv && cargo -V)
  if command -v git >/dev/null 2>&1 && git -C "$REPO_ROOT" rev-parse HEAD >/dev/null 2>&1; then
    echo "--- git"; echo "commit: $(git -C "$REPO_ROOT" rev-parse HEAD)"
    echo "dirty files: $(git -C "$REPO_ROOT" status --porcelain -- . | wc -l | tr -d ' ')"
  fi
  echo "--- binaries (sha256)"
  for b in "$PROVE_EDIT" "$VERIFY_EDIT" "$EXTRACT_CLAIM"; do
    echo "$($SHA256 "$b" | awk '{print $1}')  $(basename "$b")"
  done
} > "$OUT_DIR/env/build.txt"
if [ "$OS" = Darwin ]; then
  { sw_vers; echo "--- sysctl hw"; sysctl hw; echo "--- sysctl machdep.cpu"; sysctl machdep.cpu
    echo "--- vm.swapusage"; sysctl vm.swapusage; echo "--- pmset -g"; pmset -g 2>/dev/null
    echo "--- pmset -g therm"; pmset -g therm 2>/dev/null; } > "$OUT_DIR/env/machine.txt" 2>&1
else
  { uname -srm; echo "--- lscpu"; lscpu 2>/dev/null; echo "--- meminfo"; head -n 3 /proc/meminfo; } \
    > "$OUT_DIR/env/machine.txt" 2>&1
fi
scrub_paths "$OUT_DIR/env/build.txt"
cat "$OUT_DIR/env/build.txt"
if [ -n "$PREV_BINS" ] && [ "$PREV_BINS" != "$(sed -n '/^--- binaries/,$p' "$OUT_DIR/env/build.txt")" ]; then
  echo "warning: the binaries differ from the earlier run; the resumed results mix two builds" \
    | tee -a "$OUT_DIR/env/resume.txt" >&2
fi

# ---- Inputs -------------------------------------------------------------------------------------
SIZES=""
for in_name in $ACTIVE_INPUTS; do
  input_info "$in_name"
  [ -n "$RESUME_DIR" ] && [ -s "$OUT_DIR/inputs/$FILE" ] && continue
  case "$in_name" in
    synth12) SIZES="$SIZES,4000x3000" ;;
    synth30) SIZES="$SIZES,6000x5000" ;;
    small) SIZES="$SIZES,1024x768" ;;
  esac
done
SIZES="${SIZES#,}"
if [ -n "$SIZES" ]; then
  echo "== Generating synthetic inputs ($SIZES, 4:2:0, seed 1) =="
  CARGO_TARGET_DIR="$TARGET_DIR" /bin/bash "$SCRIPT_DIR/gen-synthetic.sh" --out-dir "$OUT_DIR/inputs" \
    --sizes "$SIZES" --samplings 420 --seed 1 --skip-build > "$OUT_DIR/env/gen-synthetic.log" 2>&1 \
    || { scrub_paths "$OUT_DIR/env/gen-synthetic.log"; cat "$OUT_DIR/env/gen-synthetic.log" >&2; echo "mac-matrix.sh: input generation failed" >&2; exit 1; }
fi
: > "$OUT_DIR/env/inputs.txt"
for in_name in $ACTIVE_INPUTS; do
  input_info "$in_name"
  if [ "$in_name" = pixel ]; then
    eval "IMG_$in_name=\"\$PIXEL_PATH\""
  else
    eval "IMG_$in_name=\"\$OUT_DIR/inputs/\$FILE\""
  fi
  eval "img=\"\$IMG_$in_name\""
  claim="$("$EXTRACT_CLAIM" "$img" "$OUT_DIR/inputs/$in_name.c2pa-claim" 2>&1)"
  excl="$(printf '%s\n' "$claim" | awk -F': ' '/^exclusions:/{print $2}')"
  hash="$(printf '%s\n' "$claim" | awk -F': ' '/^asset hash/{print $2}')"
  eval "EXCL_$in_name=\"\$excl\"; HASH_$in_name=\"\$hash\""
  sha="$($SHA256 "$img" | awk '{print $1}')"
  echo "$in_name $FILE sha256=$sha exclusions=${excl:-none} manifest_hash=${hash:-none}" >> "$OUT_DIR/env/inputs.txt"
  if [ "$in_name" = pixel ] && [ -r "$REPO_ROOT/corpus/real.sha256" ]; then
    grep -q "^$sha  pixel10-1.jpg" "$REPO_ROOT/corpus/real.sha256" \
      || echo "warning: $(show_path "$PIXEL_PATH") does not match corpus/real.sha256" | tee -a "$OUT_DIR/env/inputs.txt" >&2
  fi
  [ -n "$hash" ] || echo "warning: no manifest hash for $in_name; digest check disabled" >&2
done
scrub_paths "$OUT_DIR/env"
cat "$OUT_DIR/env/inputs.txt"

# ---- Runs -------------------------------------------------------------------------------------
RUNS_CSV="$OUT_DIR/runs.csv"
CELLS_CSV="$OUT_DIR/cells.csv"
if [ -z "$RESUME_DIR" ] || [ ! -s "$RUNS_CSV" ]; then
  echo "input,megapixels,edit,mode,threads,low_memory,rep,status,setup_s,witgen_s,prove_s,verify_inproc_s,proof_bytes,prove_wall_s,prove_user_s,prove_sys_s,prove_peak_rss_kib,prove_self_peak_rss_kib,verify_cli_s,verify_wall_s,verify_peak_rss_kib,digest_match" > "$RUNS_CSV"
fi
if [ -z "$RESUME_DIR" ] || [ ! -s "$CELLS_CSV" ]; then
  echo "group,input,edit,threads,low_memory,status,estimate_s,elapsed_s,swap_before,swap_after" > "$CELLS_CSV"
fi
FAILURES=0; N_SKIPPED=0; N_RESUMED=0

run_passed() {  # input edit mode threads lm rep -> status 0 if the last row of that run is PASS
  awk -F, -v a="$1" -v b="$2" -v c="$3" -v d="$4" -v e="$5" -v r="$6" '
    $1 == a && $3 == b && $4 == c && $5 == d && $6 == e && $7 == r { s = $8 }
    END { exit s != "PASS" }' "$RUNS_CSV"
}
cell_done() {  # input edit threads lm -> status 0 if every timed run of every mode passed
  local m r
  for m in $MODES; do
    for r in $(seq 1 "$REPS"); do run_passed "$1" "$2" "$m" "$3" "$4" "$r" || return 1; done
  done
  return 0
}

kv() {  # key file -> value of key=value in a rusage-run.py line
  tr ' ' '\n' < "$2" 2>/dev/null | awk -F= -v k="$1" '$1 == k {print $2}'
}
swap_used() {
  if [ "$OS" = Darwin ]; then sysctl -n vm.swapusage | awk '{for (i = 1; i <= NF; i++) if ($i == "used") print $(i + 2)}'
  else awk '/^SwapTotal:/{t=$2} /^SwapFree:/{f=$2} END{printf "%dM", (t - f) / 1024}' /proc/meminfo; fi
}

run_one() {  # input edit mode threads lm rep
  local in_name="$1" edit="$2" mode="$3" t="$4" lm="$5" rep="$6"
  local img excl hash tag plog vlog prus vrus proof stmt edited
  input_info "$in_name"
  case "$rep" in
    warmup*) ;;
    *) [ -n "$RESUME_DIR" ] && run_passed "$in_name" "$edit" "$mode" "$t" "$lm" "$rep" && return 0 ;;
  esac
  eval "img=\"\$IMG_$in_name\"; excl=\"\$EXCL_$in_name\"; hash=\"\$HASH_$in_name\""
  tag="${in_name}_${edit}_${mode}_t${t}_lm${lm}_${rep}"
  plog="$OUT_DIR/raw/$tag.prove.log"; vlog="$OUT_DIR/raw/$tag.verify.log"
  prus="$OUT_DIR/raw/$tag.prove.rusage"; vrus="$OUT_DIR/raw/$tag.verify.rusage"
  proof="$OUT_DIR/raw/$tag.proof"; stmt="$proof.json"; edited="$OUT_DIR/raw/$tag.edited.jpg"
  set -- "$img"
  [ -n "$excl" ] && set -- "$@" --exclude "$excl"
  local vfilter=""
  case "$edit" in
    crop) set -- "$@" --crop "$CROP" ;;
    grayscale) set -- "$@" --grayscale ;;
    redact) set -- "$@" --redact "$REDACT" ;;
    halfscale) set -- "$@" --resize 2 --filter halfscale; vfilter="halfscale" ;;
    downscale) set -- "$@" --resize 2 --filter box; vfilter="box" ;;
  esac
  local vmode
  if [ "$mode" = zk ]; then set -- "$@" --zk; vmode=zk; else set -- "$@" --profile fast; vmode=fast; fi
  set -- "$@" --out "$edited" --proof-out "$proof" --csv
  local envs="RAYON_NUM_THREADS=$t"
  [ "$lm" != 0 ] && envs="$envs FLOCK_LOW_MEMORY=$lm"
  echo "$envs prove-edit $*" > "$OUT_DIR/raw/$tag.cmd"
  if [ -n "$vfilter" ]; then
    echo "RAYON_NUM_THREADS=$t verify-edit $proof $stmt $edited --mode $vmode --filter $vfilter" >> "$OUT_DIR/raw/$tag.cmd"
  else
    echo "RAYON_NUM_THREADS=$t verify-edit $proof $stmt $edited --mode $vmode" >> "$OUT_DIR/raw/$tag.cmd"
  fi

  local status=PASS
  # shellcheck disable=SC2086
  env $envs python3 -I "$RUSAGE" --out "$prus" --timeout "$TIMEOUT" -- "$PROVE_EDIT" "$@" > "$plog" 2>&1
  case $? in 0) ;; 124) status=TIMEOUT_PROVE ;; *) status=FAIL_PROVE ;; esac
  if [ "$status" = PASS ]; then
    if [ -n "$vfilter" ]; then
      if ! env RAYON_NUM_THREADS="$t" python3 -I "$RUSAGE" --out "$vrus" --timeout "$TIMEOUT" -- \
          "$VERIFY_EDIT" "$proof" "$stmt" "$edited" --mode "$vmode" --filter "$vfilter" > "$vlog" 2>&1 \
          || ! grep -q '^accepted$' "$vlog"; then
        status=FAIL_VERIFY
      fi
    else
      if ! env RAYON_NUM_THREADS="$t" python3 -I "$RUSAGE" --out "$vrus" --timeout "$TIMEOUT" -- \
          "$VERIFY_EDIT" "$proof" "$stmt" "$edited" --mode "$vmode" > "$vlog" 2>&1 \
          || ! grep -q '^accepted$' "$vlog"; then
        status=FAIL_VERIFY
      fi
    fi
  fi
  local csv_line got dmatch=n/a
  csv_line="$(grep -E '^csv,' "$plog" | tail -n 1)"
  got="$(awk -F': ' '/^digest:/{print $2}' "$plog" | tail -n 1)"
  if [ -n "$hash" ]; then
    if [ "$got" = "$hash" ]; then dmatch=yes; else dmatch=no; [ "$status" = PASS ] && status=FAIL_DIGEST; fi
  fi
  [ "$KEEP_PROOFS" -eq 1 ] || rm -f "$proof" "$stmt" "$edited"
  local f
  f="$(printf '%s\n' "$csv_line" | awk -F, '{print $17","$18","$19","$20","$21}')"
  [ -n "$csv_line" ] || f=",,,,"
  local vcli
  vcli="$(awk -F': ' '/^verify \(setup included\):/{sub(/ s$/, "", $2); print $2}' "$vlog" 2>/dev/null | tail -n 1)"
  echo "$in_name,$MP,$edit,$mode,$t,$lm,$rep,$status,$f,$(kv wall_s "$prus"),$(kv user_s "$prus"),$(kv sys_s "$prus"),$(kv max_rss_kib "$prus"),$(printf '%s\n' "$csv_line" | awk -F, '{print $22}'),$vcli,$(kv wall_s "$vrus"),$(kv max_rss_kib "$vrus"),$dmatch" >> "$RUNS_CSV"
  if [ "$status" != PASS ]; then
    FAILURES=$((FAILURES + 1))
    echo "     $tag: $status (logs raw/$tag.prove.log, raw/$tag.verify.log)" >&2
  else
    printf '     %-6s rep %-7s prove %7ss  wall %7ss  rss %6s MiB  verify %6ss\n' "$mode" "$rep" \
      "$(printf '%s\n' "$csv_line" | awk -F, '{print $19}')" "$(kv wall_s "$prus")" \
      "$(kv max_rss_kib "$prus" | awk '{printf "%d", $1 / 1024}')" "$vcli"
  fi
  scrub_paths "$OUT_DIR/raw/$tag.cmd" "$plog" "$vlog"
}

i_cell=0
for cell in $PLAN; do
  IFS=: read -r c_in c_e c_t c_lm c_g <<< "$cell"
  i_cell=$((i_cell + 1))
  if [ -n "$RESUME_DIR" ] && cell_done "$c_in" "$c_e" "$c_t" "$c_lm"; then
    echo "== [$i_cell/$N_CELLS] $c_in $c_e threads=$c_t low_memory=$c_lm: done in the earlier run"
    N_RESUMED=$((N_RESUMED + 1))
    continue
  fi
  cs="$(cell_cost "$c_in" "$c_e" "$c_t" "$c_lm")"
  now="$(date +%s)"
  if awk -v e=$((now - T_START)) -v c="$cs" -v d="$DEADLINE_S" 'BEGIN{exit !(e + 1.5 * c > d)}'; then
    echo "== [$i_cell/$N_CELLS] $c_in $c_e threads=$c_t lm=$c_lm: SKIPPED (deadline)"
    echo "$c_g,$c_in,$c_e,$c_t,$c_lm,SKIPPED_DEADLINE,$cs,0,," >> "$CELLS_CSV"
    N_SKIPPED=$((N_SKIPPED + 1))
    continue
  fi
  echo "== [$i_cell/$N_CELLS] $c_in $c_e threads=$c_t low_memory=$c_lm (est ${cs} s, elapsed $(( (now - T_START) / 60 )) min) =="
  sw0="$(swap_used)"
  for r in $(seq 1 $((WARMUP + REPS))); do
    if [ "$r" -le "$WARMUP" ]; then rep="warmup$r"; else rep=$((r - WARMUP)); fi
    for m in $MODES; do
      run_one "$c_in" "$c_e" "$m" "$c_t" "$c_lm" "$rep"
    done
  done
  sw1="$(swap_used)"
  echo "$c_g,$c_in,$c_e,$c_t,$c_lm,DONE,$cs,$(( $(date +%s) - now )),$sw0,$sw1" >> "$CELLS_CSV"
  scrub_paths "$OUT_DIR"/raw/"${c_in}_${c_e}"_*_"t${c_t}_lm${c_lm}"_*
  [ "$COOLDOWN" -gt 0 ] && sleep "$COOLDOWN"
done

# ---- Medians -----------------------------------------------------------------------------------
MED_CSV="$OUT_DIR/medians.csv"
TOTAL_FAILS="$(python3 -I - "$RUNS_CSV" "$MED_CSV" <<'PY'
import csv, statistics, sys

runs, out = sys.argv[1], sys.argv[2]
key_cols = ["input", "megapixels", "edit", "mode", "threads", "low_memory"]
med_cols = ["setup_s", "witgen_s", "prove_s", "verify_inproc_s", "verify_cli_s",
            "prove_wall_s", "prove_user_s", "prove_sys_s", "verify_wall_s"]
# A resumed matrix appends rows; the last row of each (cell, mode, rep) counts.
last, fails = {}, 0
with open(runs) as f:
    for row in csv.DictReader(f):
        last[tuple(row[c] for c in key_cols) + (row["rep"],)] = row
cells, order = {}, []
for row in last.values():
    if row["status"] != "PASS":
        fails += 1
    if row["rep"].startswith("warmup"):
        continue
    k = tuple(row[c] for c in key_cols)
    if k not in cells:
        cells[k] = []
        order.append(k)
    cells[k].append(row)

def num(rows, col):
    vals = []
    for r in rows:
        try:
            vals.append(float(r[col]))
        except (TypeError, ValueError):
            pass
    return vals

def med(rows, col, fmt="%.3f"):
    v = num(rows, col)
    return fmt % statistics.median(v) if v else ""

header = key_cols + ["n_ok", "n_fail", "proof_bytes"] + med_cols + [
    "prove_min_s", "prove_max_s", "prove_peak_rss_gib", "verify_peak_rss_gib"]
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    for k in order:
        rows = cells[k]
        ok = [r for r in rows if r["status"] == "PASS"]
        prove = num(ok, "prove_s")
        rss_p, rss_v = num(ok, "prove_peak_rss_kib"), num(ok, "verify_peak_rss_kib")
        w.writerow(list(k) + [len(ok), len(rows) - len(ok), med(ok, "proof_bytes", "%.0f")]
                   + [med(ok, c) for c in med_cols]
                   + ["%.3f" % min(prove) if prove else "", "%.3f" % max(prove) if prove else "",
                      "%.2f" % (statistics.median(rss_p) / 2**20) if rss_p else "",
                      "%.2f" % (statistics.median(rss_v) / 2**20) if rss_v else ""])
print(fails)
PY
)"

T_END="$(date +%s)"
echo ""
echo "=== mac-matrix results (medians of $REPS timed runs; elapsed $(( (T_END - T_START) / 60 )) min) ==="
awk -F, 'NR == 1 { for (i = 1; i <= NF; i++) c[$i] = i
                   printf "%-8s %-10s %-6s %4s %3s %5s %9s %9s %9s %9s\n", "input", "edit", "mode", "thr", "lm", "ok", "prove_s", "wall_s", "rss_GiB", "verify_s"; next }
         { printf "%-8s %-10s %-6s %4s %3s %2s/%-2s %9s %9s %9s %9s\n", $c["input"], $c["edit"], $c["mode"], $c["threads"],
           $c["low_memory"], $c["n_ok"], $c["n_ok"] + $c["n_fail"], $c["prove_s"], $c["prove_wall_s"],
           $c["prove_peak_rss_gib"], $c["verify_cli_s"] }' "$MED_CSV" | tee "$OUT_DIR/summary.txt"
{
  echo "tests: $TESTS_STATUS"
  echo "failed runs: ${TOTAL_FAILS:-$FAILURES} (this session: $FAILURES)"
  echo "skipped cells: $N_SKIPPED"
  [ -n "$RESUME_DIR" ] && echo "cells done in earlier runs: $N_RESUMED"
  echo "elapsed: $(( (T_END - T_START) / 60 )) min"
} | tee -a "$OUT_DIR/summary.txt"
scrub_paths "$OUT_DIR"
D_SHOW="$(show_path "$OUT_DIR")"
echo "raw logs: $D_SHOW/raw | runs: $D_SHOW/runs.csv | medians: $D_SHOW/medians.csv | machine: $D_SHOW/env"
[ "${TOTAL_FAILS:-$FAILURES}" -eq 0 ] || exit 1
