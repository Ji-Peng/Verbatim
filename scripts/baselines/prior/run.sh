#!/usr/bin/env bash
# Run one or more prior-system reproduction scripts and collect their RESULT/SKIP lines.
#
# Usage: run.sh [--dry-run] <system>... | all
#   systems: veritas-mode1 veritas-mode2 hyperveritas vimz tilesproof
#
# Environment (all optional; forwarded to the reproduce scripts):
#   OUT         output directory for logs and CSVs (default: $PWD/prior-out)
#   PIN         ccd (default: PIN_CORES cores + SMT inside one L3 domain) or wide (all allowed CPUs)
#   PIN_CORES   physical cores for PIN=ccd (default 8, i.e. 8 cores / 16 threads)
#   CPUS        explicit taskset CPU list (overrides PIN)
#   SIZES       size labels, e.g. "1MP 12MP" (system defaults otherwise)
#   BASE_WORK   workspace for clones and builds (default: $HOME/prior_baselines)
# Outputs: $OUT/<system>.log (full log), $OUT/results.csv, $OUT/skips.csv, $OUT/provers.csv.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ALL="veritas-mode1 veritas-mode2 hyperveritas vimz tilesproof"
dry=0
systems=()
for a in "$@"; do
  case "$a" in
    --dry-run) dry=1 ;;
    all) systems+=($ALL) ;;
    *) systems+=("$a") ;;
  esac
done
[ "${#systems[@]}" -gt 0 ] || { sed -n '2,15p' "${BASH_SOURCE[0]}" >&2; exit 2; }
for s in "${systems[@]}"; do
  [ -f "$HERE/$s/reproduce.sh" ] || { echo "unknown system: $s (known: $ALL)" >&2; exit 2; }
done

OUT="${OUT:-$PWD/prior-out}"
mkdir -p "$OUT"
export PIN="${PIN:-ccd}"
. "$HERE/lib.sh"
prior_resolve_cpus
NODE="$(hostname -s)"
CPU_MODEL="$(grep -m1 '^model name' /proc/cpuinfo | sed 's/^[^:]*:[[:space:]]*//' | tr ',' ' ')"
NTHREADS="$RAYON_NUM_THREADS"
CPUSTR="$(printf '%s' "$CPUS" | tr ',' ';')"

if [ "$dry" = 1 ]; then
  for s in "${systems[@]}"; do
    bash -n "$HERE/$s/reproduce.sh"
    echo "dry-run ok: $s  CPUS=$CPUS threads=$NTHREADS node=$NODE"
  done
  exit 0
fi

[ -s "$OUT/results.csv" ] || echo "system,edit,size,phase,seconds,proof_bytes,peak_rss_kb,node,cpu_model,cpus,threads" > "$OUT/results.csv"
[ -s "$OUT/skips.csv" ] || echo "system,edit,size,reason" > "$OUT/skips.csv"
export CPUS RAYON_NUM_THREADS

rc=0
for s in "${systems[@]}"; do
  log="$OUT/$s.log"
  echo "== $s -> $log"
  bash "$HERE/$s/reproduce.sh" 2>&1 | tee "$log" || rc=$?
  grep -E '^RESULT,' "$log" | sed 's/^RESULT,//' \
    | awk -v n="$NODE" -v m="$CPU_MODEL" -v c="$CPUSTR" -v t="$NTHREADS" '{print $0 "," n "," m "," c "," t}' >> "$OUT/results.csv" || true
  grep -E '^SKIP,' "$log" | sed 's/^SKIP,//' >> "$OUT/skips.csv" || true
  # Systems with several proving back ends report the one used as PROVER,<system>,<edit>,<size>,<name>.
  grep -E '^PROVER,' "$log" | sed 's/^PROVER,//' >> "$OUT/provers.csv" || true
done
echo "results: $OUT/results.csv  skips: $OUT/skips.csv"
exit "$rc"
