#!/usr/bin/env bash
# Run both same-hardware SHA-256 proving baselines (upstream Flock and Binius64)
# and collect all rows into $WORK/results.csv.
#
# Environment variables (forwarded to both scripts):
#   WORK      Scratch directory for clones, logs, and results.csv (default: $PWD/baseline-work)
#   THREADS   Rayon thread count (default: 16)
#   REPS      Timed repetitions per size after 1 warm-up (default: 5)
#   SIZES     Space- or comma-separated input byte lengths (default: "1048576 4194304")
#
# Per-system size overrides (optional):
#   FLOCK_SIZES     Overrides SIZES for flock-sha256.sh
#   BINIUS64_SIZES  Overrides SIZES for binius64-sha256.sh
#
# Opt-in prior-system reproduction (takes hours; see prior/README.md):
#   PRIOR=1         After the SHA-256 baselines, run prior/run.sh for $PRIOR_SYSTEMS
#   PRIOR_SYSTEMS   Systems to run (default: all)
#   PRIOR_SIZES     Size labels for the prior systems (default: system defaults)
#   PRIOR_ONLY=1    Skip the SHA-256 baselines and run only the prior systems
#   OUT / PIN / PIN_CORES / CPUS: forwarded to prior/run.sh (default: 8 cores / 16 threads, one CCD)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export WORK="${WORK:-$PWD/baseline-work}"
export THREADS="${THREADS:-16}"
export REPS="${REPS:-5}"
DEFAULT_SIZES="${SIZES:-1048576 4194304}"

echo "================================================================"
echo "Running SHA-256 proving baselines"
echo "  WORK=$WORK"
echo "  THREADS=$THREADS  REPS=$REPS"
echo "  FLOCK_SIZES=${FLOCK_SIZES:-$DEFAULT_SIZES}"
echo "  BINIUS64_SIZES=${BINIUS64_SIZES:-$DEFAULT_SIZES}"
echo "================================================================"

if [ "${PRIOR_ONLY:-0}" != 1 ]; then
  SIZES="${FLOCK_SIZES:-$DEFAULT_SIZES}" bash "$SCRIPT_DIR/flock-sha256.sh"
  SIZES="${BINIUS64_SIZES:-$DEFAULT_SIZES}" bash "$SCRIPT_DIR/binius64-sha256.sh"
fi

if [ "${PRIOR:-0}" = 1 ] || [ "${PRIOR_ONLY:-0}" = 1 ]; then
  if [ -n "${PRIOR_SIZES:-}" ]; then export SIZES="$PRIOR_SIZES"; else unset SIZES; fi
  # shellcheck disable=SC2086
  OUT="${OUT:-$WORK/prior-out}" bash "$SCRIPT_DIR/prior/run.sh" ${PRIOR_SYSTEMS:-all}
fi

echo "================================================================"
echo "All baselines completed. Combined CSV: $WORK/results.csv"
echo "================================================================"
