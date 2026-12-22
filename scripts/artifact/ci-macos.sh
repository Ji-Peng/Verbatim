#!/bin/bash
# Build and test Verbatim crate by crate on macOS (Apple silicon) or Linux.
#
# Installs the pinned Rust toolchain if needed (rustup), builds the release CLIs, then runs
# `cargo test --profile ci --locked --no-fail-fast` for each crate and prints a per-crate summary
# (test binaries, passed, failed, ignored, wall time). Exit status 0 only if every crate passes.
# Written for bash 3.2 (macOS /bin/bash); also runs on Linux and on GitHub-hosted M1 runners.
#
# Usage:
#   scripts/artifact/ci-macos.sh [--crates a,b,...] [--test-threads N] [--jobs N]
#                                [--log-dir DIR] [--skip-build] [--no-install]
#                                [--no-python-setup]
#
# Options:
#   --crates LIST        Crates to test, in order (default: verbatim-hash,verbatim-entropy,
#                        verbatim-jpeg,verbatim-c2pa,flock-core,flock-prover,jpeg-ref,
#                        circuits-entropy,circuits-pixel).
#   --test-threads N     Passed to the test harness (default: harness default, one per CPU).
#                        Use 2 on small CI runners (3 cores, 7 GB) to bound memory.
#   --jobs N             cargo build parallelism (default: CPU count).
#   --log-dir DIR        Per-crate logs and summary.txt (default: results/ci-<UTC time>).
#   --skip-build         Do not build the release CLIs first (tests still build themselves).
#   --no-install         Fail instead of installing rustup / the pinned toolchain.
#   --no-python-setup    Do not create a venv with Pillow and numpy when python3 lacks them
#                        (needed by the jpeg-ref, verbatim-jpeg and verbatim-c2pa tests). The
#                        venv lives outside the log directory, in VERBATIM_PYENV (default
#                        ${XDG_CACHE_HOME:-~/.cache}/verbatim-pyenv), and is reused across runs.
#
# Environment:
#   RUSTFLAGS            Forwarded to cargo. Unset: the workspaces' `target-cpu=native` applies.
#                        CI on M1 runners: "-C target-cpu=apple-m1"; M4 Pro: "-C target-cpu=apple-m4".
#   CARGO_TARGET_DIR     Forwarded to cargo (default: each workspace's own target/).
#   CORPUS_DIR           Real camera files for the corpus tests (default: corpus/real; those
#                        tests skip files that are absent).
#   VERBATIM_PYENV       Location of the Pillow/numpy venv (see --no-python-setup).

set -o pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CRATES="verbatim-hash,verbatim-entropy,verbatim-jpeg,verbatim-c2pa,flock-core,flock-prover,jpeg-ref,circuits-entropy,circuits-pixel"
TEST_THREADS=""
JOBS=""
LOG_DIR=""
SKIP_BUILD=0
NO_INSTALL=0
NO_PY=0

usage() {
  sed -n '2,/^set -o/ { /^#/s/^# \{0,1\}//p; }' "$0"
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --crates) CRATES="$2"; shift 2 ;;
    --test-threads) TEST_THREADS="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --no-install) NO_INSTALL=1; shift ;;
    --no-python-setup) NO_PY=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "ci-macos.sh: unknown argument $1" >&2; usage 2 ;;
  esac
done

OS="$(uname -s)"
# Path for display: $HOME shown as ~, so terminal logs carry no user name.
show_path() {
  case "$1" in "$HOME"/*) printf '~/%s\n' "${1#"$HOME"/}" ;; *) printf '%s\n' "$1" ;; esac
}
redact() {
  if [ -n "${HOME:-}" ] && [ "$HOME" != "/" ]; then
    sed "s#${HOME%/}#~#g"
  else
    cat
  fi
}
redact_file() {
  local f="$1"
  [ -f "$f" ] || return 0
  redact < "$f" > "$f.tmp" && mv "$f.tmp" "$f"
}
ncpu() {
  if [ "$OS" = Darwin ]; then sysctl -n hw.ncpu; else nproc 2>/dev/null || getconf _NPROCESSORS_ONLN; fi
}
[ -n "$JOBS" ] || JOBS="$(ncpu)"
[ -n "$LOG_DIR" ] || LOG_DIR="$REPO_ROOT/results/ci-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$LOG_DIR" || exit 2
LOG_DIR="$(cd "$LOG_DIR" && pwd)"

TOOLCHAIN="$(awk -F'"' '/^channel/{print $2}' "$REPO_ROOT/rust-toolchain.toml")"
[ -n "$TOOLCHAIN" ] || { echo "ci-macos.sh: no channel in rust-toolchain.toml" >&2; exit 2; }

# ---- Toolchain -------------------------------------------------------------------------------
if [ "$OS" = Darwin ] && ! xcrun --find cc >/dev/null 2>&1; then
  echo "ci-macos.sh: the Xcode Command Line Tools are required (run: xcode-select --install)" >&2
  exit 2
fi
if ! command -v rustup >/dev/null 2>&1 && [ -x "$HOME/.cargo/bin/rustup" ]; then
  PATH="$HOME/.cargo/bin:$PATH"; export PATH
fi
if ! command -v rustup >/dev/null 2>&1; then
  if [ "$NO_INSTALL" -eq 1 ]; then
    echo "ci-macos.sh: rustup not found (install from https://rustup.rs or drop --no-install)" >&2
    exit 2
  fi
  echo "== Installing rustup (minimal profile, no default toolchain) =="
  (curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain none --no-modify-path) 2>&1 | redact || exit 2
  PATH="$HOME/.cargo/bin:$PATH"; export PATH
fi
if ! rustup run "$TOOLCHAIN" rustc -V >/dev/null 2>&1; then
  if [ "$NO_INSTALL" -eq 1 ]; then
    echo "ci-macos.sh: toolchain $TOOLCHAIN missing (rustup toolchain install $TOOLCHAIN)" >&2
    exit 2
  fi
  echo "== Installing Rust $TOOLCHAIN =="
  rustup toolchain install "$TOOLCHAIN" --profile minimal 2>&1 | redact || exit 2
fi
RUSTC_VV="$(cd "$REPO_ROOT/verbatim" && rustc -Vv)"
echo "$RUSTC_VV"

# ---- Python for the conformance tests ---------------------------------------------------------
if ! python3 -I -c 'import PIL, numpy' >/dev/null 2>&1; then
  if [ "$NO_PY" -eq 1 ]; then
    echo "ci-macos.sh: warning: python3 lacks Pillow/numpy; the jpeg-ref, verbatim-jpeg and" \
      "verbatim-c2pa conformance tests will fail" >&2
  else
    # Outside the log directory: the venv is large and holds absolute paths, and the log
    # directory is packed into the results archive.
    PYENV="${VERBATIM_PYENV:-${XDG_CACHE_HOME:-$HOME/.cache}/verbatim-pyenv}"
    PYENV_PY="$PYENV/bin/python3"
    if [ -x "$PYENV_PY" ] && "$PYENV_PY" -I -c 'import PIL, numpy' >/dev/null 2>&1; then
      echo "== Reusing the Python venv with Pillow and numpy in $(show_path "$PYENV") =="
      PATH="$PYENV/bin:$PATH"; export PATH
    else
      echo "== Creating a Python venv with Pillow and numpy in $(show_path "$PYENV") =="
      PIP="--quiet --disable-pip-version-check"
      # Binary wheels only: the Command Line Tools python3 (3.9, old pip) must not try to build
      # Pillow or numpy from source. A plain install is the fallback when no wheel matches.
      # shellcheck disable=SC2086
      if mkdir -p "$(dirname "$PYENV")" && python3 -m venv "$PYENV" \
          && { "$PYENV_PY" -m pip install $PIP --only-binary=:all: pillow numpy \
               || "$PYENV_PY" -m pip install $PIP pillow numpy; } \
          && "$PYENV_PY" -I -c 'import PIL, numpy' >/dev/null 2>&1; then
        PATH="$PYENV/bin:$PATH"; export PATH
      else
        echo "ci-macos.sh: warning: could not install Pillow/numpy; conformance tests may fail" >&2
      fi
    fi
  fi
fi
python3 -I -c 'import sys, PIL, numpy; print("python", sys.version.split()[0], "Pillow", PIL.__version__, "numpy", numpy.__version__)' 2>/dev/null \
  || echo "python3 without Pillow/numpy"

{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "os: $(uname -srm)"
  echo "rustflags: ${RUSTFLAGS:-<unset: workspace target-cpu=native>}"
  echo "test_threads: ${TEST_THREADS:-default}"
  echo "$RUSTC_VV"
} > "$LOG_DIR/env.txt"

# ---- Release CLIs (also used by the verbatim-c2pa end-to-end test) ----------------------------
if [ "$SKIP_BUILD" -eq 0 ]; then
  echo "== Building release CLIs (jobs=$JOBS, RUSTFLAGS=${RUSTFLAGS:-<unset>}) =="
  (cd "$REPO_ROOT/verbatim" && cargo build --release --locked -j "$JOBS" \
      -p verbatim-jpeg --example prove-edit --example prove-crop --example verify-edit \
      -p verbatim-c2pa --bin extract-claim --bin verify-claim --bin verify-provenance --example gen-synthetic) \
      > "$LOG_DIR/build.log" 2>&1
  rc=$?
  redact_file "$LOG_DIR/build.log"
  if [ "$rc" -ne 0 ]; then
    tail -n 40 "$LOG_DIR/build.log" >&2
    echo "ci-macos.sh: release build failed (see $(show_path "$LOG_DIR/build.log"))" >&2
    exit 1
  fi
fi

# ---- Tests, crate by crate --------------------------------------------------------------------
crate_dir() {
  case "$1" in
    verbatim-*) echo "$REPO_ROOT/verbatim" ;;
    flock-*) echo "$REPO_ROOT/flock" ;;
    jpeg-ref|circuits-entropy|circuits-pixel) echo "$REPO_ROOT/$1" ;;
    *) echo "" ;;
  esac
}

HARNESS_ARGS=""
[ -n "$TEST_THREADS" ] && HARNESS_ARGS="--test-threads=$TEST_THREADS"

SUMMARY="$LOG_DIR/summary.txt"
printf '%-18s %-10s %6s %7s %7s %8s %8s\n' crate status bins passed failed ignored wall_s > "$SUMMARY"
ANY_FAIL=0
CRATE_LIST="$(printf '%s' "$CRATES" | tr ',' ' ')"
for crate in $CRATE_LIST; do
  dir="$(crate_dir "$crate")"
  log="$LOG_DIR/test-$crate.log"
  if [ -z "$dir" ] || [ ! -f "$dir/Cargo.toml" ]; then
    echo "ci-macos.sh: unknown crate $crate" >&2
    printf '%-18s %-10s %6s %7s %7s %8s %8s\n' "$crate" UNKNOWN - - - - - >> "$SUMMARY"
    ANY_FAIL=1
    continue
  fi
  pkg_args="-p $crate"
  # Standalone workspaces hold exactly one package.
  case "$crate" in jpeg-ref|circuits-entropy|circuits-pixel) pkg_args="" ;; esac
  echo "== cargo test $crate (in ${dir#"$REPO_ROOT"/}) =="
  t0="$(date +%s)"
  # shellcheck disable=SC2086
  (cd "$dir" && cargo test --profile ci --locked -j "$JOBS" $pkg_args --no-fail-fast -- $HARNESS_ARGS) \
    > "$log" 2>&1
  rc=$?
  t1="$(date +%s)"
  redact_file "$log"
  counts="$(awk '
    /^test result:/ {
      bins++
      for (i = 1; i <= NF; i++) {
        if ($(i) ~ /^passed;?$/) p += $(i-1)
        if ($(i) ~ /^failed;?$/) f += $(i-1)
        if ($(i) ~ /^ignored;?$/) g += $(i-1)
      }
    }
    END { printf "%d %d %d %d", bins, p, f, g }' "$log")"
  read -r bins passed failed ignored <<< "$counts"
  if [ "$rc" -eq 0 ]; then
    status=PASS
  elif [ "$bins" -eq 0 ]; then
    status=BUILD-FAIL
  else
    status=FAIL
  fi
  [ "$status" = PASS ] || ANY_FAIL=1
  printf '%-18s %-10s %6s %7s %7s %8s %8s\n' "$crate" "$status" "$bins" "$passed" "$failed" "$ignored" "$((t1 - t0))" >> "$SUMMARY"
  if [ "$status" != PASS ]; then
    grep -E '^test .* \.\.\. FAILED$|^error(\[|:)' "$log" | head -n 20 | sed 's/^/    /'
  fi
  echo "   $status: $passed passed, $failed failed, $ignored ignored ($((t1 - t0)) s; log $(show_path "$log"))"
done

echo ""
echo "=== Test summary ($(uname -sm), RUSTFLAGS=${RUSTFLAGS:-<unset>}) ==="
cat "$SUMMARY"
echo "Logs: $(show_path "$LOG_DIR")"
if [ "$ANY_FAIL" -ne 0 ]; then
  echo "RESULT: FAIL" >&2
  exit 1
fi
echo "RESULT: ALL CRATES PASSED"
