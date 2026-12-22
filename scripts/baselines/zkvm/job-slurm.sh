#!/bin/bash
# Slurm job for the zkVM crop baselines on one EPYC 9755 node (8 cores / 16 threads in one CCD).
# Submit from the repository root (supply your own account, partition, and node constraint):
#   sbatch --account=<acct> -p <partition> -c 64 --mem=480G -t 03:00:00 --constraint=<node class> \
#     --export=ALL,SRC=<repo-root>,OUTROOT=<dir>,SERIES="sp1:execute openvm:execute sp1:compressed" \
#     scripts/baselines/zkvm/job-slurm.sh
# Env: SRC (repository root), OUTROOT, SERIES (system:mode list), FILE, EXCL, CROP,
#      WARM, REPS, VERBATIM_BIN (optional prove-crop binary: writes Verbatim's cropped file for
#      the byte-identity check), ZKVM_TARGET.
#SBATCH -N1 -n1 --threads-per-core=2
set -uo pipefail
Z=$SRC/scripts/baselines/zkvm
OUT=$OUTROOT/${SLURM_JOB_ID:-nojob}; mkdir -p "$OUT"
echo "job ${SLURM_JOB_ID:-none} on $(hostname) cpus $(nproc) affinity $(taskset -pc $$ | awk -F': ' '{print $2}')"
bash "$SRC/scripts/ccd_pin.sh" --print 8 2>&1 | tee "$OUT/ccd.txt"
grep -q 'l3_domains=1 ' "$OUT/ccd.txt" || { echo "8 cores do not fit one L3 domain"; exit 4; }
if [ -n "${VERBATIM_BIN:-}" ]; then
  srun --cpu-freq=Performance --cpu-bind=none bash "$SRC/scripts/ccd_pin.sh" 8 -- env RAYON_NUM_THREADS=16 \
    "$VERBATIM_BIN" "$FILE" --exclude "$EXCL" --crop "$CROP" --zk --proof-out "$OUT/verbatim.proof" \
    --out "$OUT/verbatim-edited.jpg" > "$OUT/verbatim.log" 2>&1 </dev/null
  echo "verbatim edited sha256 $(sha256sum "$OUT/verbatim-edited.jpg" | cut -d' ' -f1)" | tee -a "$OUT/identity.txt"
  rm -f "$OUT/verbatim.proof"*
fi
for s in $SERIES; do
  srun --cpu-freq=Performance --cpu-bind=none env SYSTEM="${s%%:*}" MODE="${s##*:}" OUT="$OUT" \
    bash "$Z/run.sh" </dev/null
done
if [ -f "$OUT/verbatim-edited.jpg" ]; then
  cmp "$OUT/verbatim-edited.jpg" "$OUT/edited.jpg" && echo "IDENTICAL zkvm guest output == Verbatim edited file" | tee -a "$OUT/identity.txt"
fi
echo "JOB DONE $(date -Is)"
