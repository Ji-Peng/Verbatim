#!/bin/bash
# run.sh: one measurement series of a zkVM crop baseline on 8 cores / 16 threads of one CCD.
#
# Env: SYSTEM  sp1 | openvm
#      MODE    sp1: execute | core | compressed;  openvm: execute | app | stark;
#              jolt: execute | prove | zk
#      FILE    original JPEG;  EXCL  exclusions "start:len,...";  CROP  "x,y,w,h"
#      CORES   physical cores (default 8, both SMT threads: 2*CORES threads)
#      WARM    warm-up runs (default 1);  REPS  timed runs (default 3)
#      OUT     result directory;  ZKVM_TARGET  as in build.sh
# Every run is a fresh process under /usr/bin/time -v, pinned with scripts/ccd_pin.sh.
# SP1 runs execute, setup, prove and verify in one process and prints RESULT lines;
# OpenVM runs `cargo openvm prove` and `cargo openvm verify` as separate processes.
set -uo pipefail
Z=$(cd "$(dirname "$0")" && pwd)
PIN=$Z/../../ccd_pin.sh
T=${ZKVM_TARGET:-$HOME/.cache/zkvm-crop/target}
CORES=${CORES:-8}; WARM=${WARM:-1}; REPS=${REPS:-3}
THREADS=$((2 * CORES))
OUT=${OUT:-$PWD/zkvm-results}
mkdir -p "$OUT"
source "$HOME/.cargo/env"; export PATH=$HOME/.sp1/bin:$PATH
export RAYON_NUM_THREADS=$THREADS
tag=${SYSTEM}_${MODE}
{
  echo "== $(date -Is) host $(hostname -s) job ${SLURM_JOB_ID:-none} system $SYSTEM mode $MODE cores $CORES threads $THREADS"
  echo "file $FILE sha256 $(sha256sum "$FILE" | cut -c1-16) excl $EXCL crop $CROP"
  echo "pin: $(bash "$PIN" --print "$CORES" 2>&1 | tr '\n' ' ')"
  echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
  echo "cargo-prove: $(cargo prove --version 2>/dev/null)"; echo "cargo-openvm: $(cargo openvm --version 2>/dev/null)"
  lscpu | grep -E 'Model name|^L3|Flags' | cut -c1-400
} >> "$OUT/env-$tag.txt" 2>&1

"$T/native/release/crop-native" "$FILE" --exclude "$EXCL" --crop "$CROP" \
  --out "$OUT/edited.jpg" --openvm-input "$OUT/openvm-input.json" > "$OUT/native.txt"
cat "$OUT/native.txt"

runs=""; for r in $(seq 1 "$WARM"); do runs="$runs w$r"; done
for r in $(seq 1 "$REPS"); do runs="$runs r$r"; done
[ "$MODE" = execute ] && runs=r1
for r in $runs; do
  o=$OUT/${tag}_$r
  case $SYSTEM in
    sp1)
      /usr/bin/time -v -o "$o.time" bash "$PIN" "$CORES" -- \
        "$T/sp1/release/crop-sp1" "$FILE" --exclude "$EXCL" --crop "$CROP" --mode "$MODE" \
        --proof-out "$o.proof" > "$o.log" 2> "$o.err"
      rc=$?
      ;;
    jolt)
      case $MODE in execute) b=$T/jolt/release/crop-jolt; x=--analyze;; prove) b=$T/jolt/release/crop-jolt; x="";; zk) b=$T/jolt-zk/release/crop-jolt; x="";; esac
      # The host compiles the guest with `jolt build`, which needs the Jolt workspace as cwd.
      ( cd "$Z/jolt" && /usr/bin/time -v -o "$o.time" bash "$PIN" "$CORES" -- \
        "$b" "$FILE" --exclude "$EXCL" --crop "$CROP" $x --proof-out "$o.proof" ) > "$o.log" 2> "$o.err"
      rc=$?
      ;;
    openvm)
      G=$Z/openvm/guest
      exe=$(ls "$T"/openvm/openvm/release/*.vmexe 2>/dev/null | head -1)
      [ -n "$exe" ] || exe=$(find "$T/openvm" -name '*.vmexe' | head -1)
      case $MODE in
        execute) cmd=(cargo openvm run --mode segment --exe "$exe" --input "$OUT/openvm-input.json");;
        app) cmd=(cargo openvm prove app --exe "$exe" --input "$OUT/openvm-input.json" --proof "$o.app.proof");;
        stark) cmd=(cargo openvm prove stark --exe "$exe" --input "$OUT/openvm-input.json" --proof "$o.stark.proof");;
      esac
      ( cd "$G" && /usr/bin/time -v -o "$o.time" bash "$PIN" "$CORES" -- "${cmd[@]}" --target-dir "$T/openvm" ) > "$o.log" 2> "$o.err"
      rc=$?
      if [ $rc = 0 ] && [ "$MODE" != execute ]; then
        ( cd "$G" && /usr/bin/time -v -o "$o.vtime" bash "$PIN" "$CORES" -- \
            cargo openvm verify "$MODE" --proof "$o.$MODE.proof" --target-dir "$T/openvm" ) > "$o.vlog" 2>&1
        echo "verify_rc=$? proof_bytes=$(stat -c %s "$o.$MODE.proof")" >> "$o.log"
      fi
      ;;
  esac
  wall=$(grep 'Elapsed (wall' "$o.time" | awk '{print $NF}')
  rss=$(grep 'Maximum resident' "$o.time" | awk '{print $NF}')
  echo "$tag $r rc=$rc wall=$wall maxrss_kib=$rss $(grep -h '^RESULT prove\|^RESULT execute\|^RESULT setup\|verify_rc\|Number of instructions\|Total segments' "$o.log" | tr '\n' ' ')" | tee -a "$OUT/runs.txt"
  rm -f "$o.proof" "$o.app.proof"
done
