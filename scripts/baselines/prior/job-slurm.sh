#!/usr/bin/env bash
# Slurm template for one prior-system run. Submit with your own account, partition and node
# constraint on the command line, for example:
#   sbatch --account=<acct> --constraint=<8-core-CCD x86 node class> \
#     --export=ALL,SYSTEM=veritas-mode2,SIZES=12MP scripts/baselines/prior/job-slurm.sh
# PIN=ccd (default) needs whole CCDs inside the allocation, hence -c 64 with SMT. For the wide
# configuration use `-c 32 --export=ALL,PIN=wide,...`. Large sizes need more memory
# (12 MP: --mem=200G; 30 MP VerITAS Mode 2 grayscale/blur: ~530 GB) and, for TilesProof 12 MP,
# a long partition (TILES_FULL=1).
#SBATCH -J prior-baseline
#SBATCH -c 64
#SBATCH --threads-per-core=2
#SBATCH --mem=240G
#SBATCH -t 03:00:00
#SBATCH --cpu-freq=Performance
#SBATCH -o prior-%j.out
set -euo pipefail
# Submit from the repository root (or set PRIOR_DIR).
HERE="${PRIOR_DIR:-${SLURM_SUBMIT_DIR:-$PWD}/scripts/baselines/prior}"
: "${SYSTEM:?set SYSTEM to a system name or all}"
echo "node=$(hostname -s) job=${SLURM_JOB_ID:-none}"
lscpu | sed -n 's/^Model name:[[:space:]]*/cpu: /p'
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true
bash "$HERE/run.sh" $SYSTEM
