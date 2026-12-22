# Shared helpers for the prior-system reproduction scripts (sourced, not executed).
#
# prior_resolve_cpus sets CPUS (a taskset CPU list) and RAYON_NUM_THREADS:
#   CPUS=<list>      explicit CPU list, used as is.
#   PIN=ccd          (default) PIN_CORES physical cores (default 8) with both SMT siblings,
#                    inside one L3 domain, chosen by scripts/ccd_pin.sh from the CPUs this
#                    job may use. Headline configuration: 8 cores / 16 threads.
#   PIN=wide         every CPU this job may use, unpinned within the allocation. Matches the
#                    configuration of reference-results/prior-baselines.csv
#                    (32 CPUs = 16 cores x 2 threads, spread over several L3 domains).
# RAYON_NUM_THREADS defaults to the number of CPUs in the list.

PRIOR_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

prior_cpu_count() {
  python3 -I - "$1" <<'PY'
import sys
n = 0
for part in sys.argv[1].split(","):
    if "-" in part:
        a, b = part.split("-")
        n += int(b) - int(a) + 1
    elif part:
        n += 1
print(n)
PY
}

prior_resolve_cpus() {
  if [ -z "${CPUS:-}" ]; then
    case "${PIN:-ccd}" in
      ccd)
        CPUS="$(bash "$PRIOR_LIB_DIR/../../ccd_pin.sh" --print "${PIN_CORES:-8}")"
        ;;
      wide)
        CPUS="$(sed -n 's/^Cpus_allowed_list:[[:space:]]*//p' /proc/self/status)"
        ;;
      *)
        echo "PIN must be ccd or wide (got: ${PIN})" >&2
        return 2
        ;;
    esac
  fi
  export CPUS
  export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-$(prior_cpu_count "$CPUS")}"
  echo "[prior] CPUS=$CPUS RAYON_NUM_THREADS=$RAYON_NUM_THREADS" >&2
}
