#!/system/bin/sh
# Verbatim verifier timing on a phone: runs verify-edit on each case under cases/ at one
# thread (pinned to the core with the highest maximum frequency) and at all cores.
# Each configuration: 1 warm-up + 5 timed runs. Logs go to out/.
H=${H:-/data/local/tmp/verbatim-phone}
O=$H/out
mkdir -p $O
chmod 755 $H/verify-edit
{
  echo "model: $(getprop ro.product.model)"
  echo "soc: $(getprop ro.soc.manufacturer) $(getprop ro.soc.model)"
  echo "android: $(getprop ro.build.version.release) kernel $(uname -r)"
  echo "ncpu: $(ls -d /sys/devices/system/cpu/cpu[0-9]* | wc -l)"
  for c in /sys/devices/system/cpu/cpu[0-9]*; do
    echo "$(basename $c) max_khz $(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null)"
  done
  grep -E "^(processor|CPU part|CPU implementer)" /proc/cpuinfo
  grep -E "^(MemTotal|MemAvailable)" /proc/meminfo
} > $O/device.txt 2>&1

# fastest core: highest cpuinfo_max_freq (ties: highest index)
best=0; bestf=0
for c in /sys/devices/system/cpu/cpu[0-9]*; do
  n=${c##*cpu}; f=$(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null || echo 0)
  if [ "$f" -ge "$bestf" ]; then best=$n; bestf=$f; fi
done
mask=$(printf '%x' $((1 << best)))
echo "pin_1t: cpu$best (max $bestf kHz, mask $mask)" >> $O/device.txt

run_cfg() {
  # $1 case, $2 label, rest: command prefix
  cs=$1; lab=$2; shift 2
  d=$H/cases/$cs
  for r in w1 r1 r2 r3 r4 r5; do
    t0=$(date +%s%N)
    "$@" $H/verify-edit $d/proof.bin $d/statement.json $d/edited.jpg --mode zk > $O/${cs}_${lab}_$r.log 2>&1
    rc=$?
    t1=$(date +%s%N)
    # the shell may have 32-bit arithmetic, so take the nanosecond difference in awk
    ms=$(echo "$t0 $t1" | awk '{printf "%d", ($2 - $1) / 1000000}')
    echo "$cs $lab $r rc=$rc wall_ms=$ms $(grep -E '^(setup|verify):' $O/${cs}_${lab}_$r.log | tr '\n' ' ') $(grep -c '^accepted' $O/${cs}_${lab}_$r.log)" >> $O/runs.txt
  done
  sleep 20
}

for cs in x12crop x12half x12rot90 x30crop x30half; do
  run_cfg $cs t1 env RAYON_NUM_THREADS=1 taskset $mask
  run_cfg $cs tall env
done
echo DONE >> $O/runs.txt
