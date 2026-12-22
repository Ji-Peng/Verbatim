#!/usr/bin/env bash
# Same-hardware SHA-256 proving baseline for upstream Flock (succinctlabs/flock).
#
# Clones the pinned upstream Flock commit (the exact ancestor of flock/ in this repository),
# installs a minimal single-run Cargo example driver (sha256_baseline.rs) that invokes
# upstream Sha256HybridSetup::prove_fast / verify identically to benches/sha2_proof.rs,
# builds in release mode with target-cpu=native, runs 1 warm-up + REPS timed runs per
# byte length under /usr/bin/time -v, and appends rows to $WORK/results.csv.
#
# Environment variables:
#   WORK          Scratch directory for source, logs, and results.csv (default: $PWD/baseline-work)
#   THREADS       Rayon thread count via RAYON_NUM_THREADS (default: 16)
#   REPS          Timed repetitions per size after 1 warm-up (default: 5)
#   SIZES         Space- or comma-separated input byte lengths (default: "1048576 4194304")
#   SRC_DIR       Optional pre-existing clone directory (default: $WORK/src/flock)
#   RUSTFLAGS     Compiler flags (default: "-C target-cpu=native")
#   FLOCK_PADDED  0 = ceil(N/64) blocks (default), 1 = FIPS 180-4 padded ceil((N+9)/64) blocks
set -euo pipefail

REPO_URL="https://github.com/succinctlabs/flock.git"
COMMIT="dcd17533128a595e475b3dbba56c3dc2ad65161f"
SYSTEM="flock"

WORK="${WORK:-$PWD/baseline-work}"
THREADS="${THREADS:-16}"
REPS="${REPS:-5}"
SIZES="${SIZES:-1048576 4194304}"
SRC_DIR="${SRC_DIR:-$WORK/src/flock}"
RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"
JOBS="${CARGO_BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}"
FLOCK_PADDED="${FLOCK_PADDED:-0}"

TIME_BIN="/usr/bin/time"
if [ ! -x "$TIME_BIN" ]; then
  echo "flock-sha256.sh: GNU time ($TIME_BIN) is required for peak RSS measurement" >&2
  exit 2
fi

case "$THREADS" in
  ''|*[!0-9]*|0) echo "flock-sha256.sh: THREADS must be a positive integer (got '$THREADS')" >&2; exit 2 ;;
esac
case "$REPS" in
  ''|*[!0-9]*|0) echo "flock-sha256.sh: REPS must be a positive integer (got '$REPS')" >&2; exit 2 ;;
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

install_driver() {
  local dest="$SRC_DIR/crates/flock-prover/examples/sha256_baseline.rs"
  local tmp
  tmp="$(mktemp)"
  cat > "$tmp" <<'EOF'
//! Minimal single-run SHA-256 baseline driver for upstream Flock.
//! Invokes the same `Sha256HybridSetup::prove_fast` / `verify` path as
//! `crates/flock-prover/benches/sha2_proof.rs`, parameterized by input byte length.

use std::{array::from_fn, env, hint::black_box, process, time::Instant};

use flock_core::test_rng::Rng;
#[cfg(target_arch = "aarch64")]
use flock_prover::proof_io::R1csProofBundleLigeritoAg;
use flock_prover::{
    challenger::FsChallenger,
    init_perf_thread_pool,
    proof_io::R1csProofBundleLigerito,
    r1cs_hashes::sha2::{K_LOG, Sha256HybridSetup, min_n_blocks_log},
};

fn random_input(rng: &mut Rng) -> ([u32; 8], [u32; 16]) {
    let h: [u32; 8] = from_fn(|_| rng.next_u32());
    let m: [u32; 16] = from_fn(|_| rng.next_u32());
    (h, m)
}

fn usage() -> ! {
    eprintln!("Usage: sha256_baseline --input-bytes <N> [--padded] [--seed <u64>]");
    process::exit(2);
}

fn main() {
    let _ = init_perf_thread_pool();

    let mut input_bytes: Option<usize> = None;
    let mut padded = false;
    let mut seed: u64 = 0xC0FFEE_5A55;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--input-bytes" => {
                let v = args.next().unwrap_or_else(|| usage());
                input_bytes = Some(v.parse::<usize>().unwrap_or_else(|_| usage()));
            }
            "--padded" => padded = true,
            "--seed" => {
                let v = args.next().unwrap_or_else(|| usage());
                seed = v.parse::<u64>().unwrap_or_else(|_| usage());
            }
            "-h" | "--help" => usage(),
            _ => usage(),
        }
    }

    let input_bytes = input_bytes.unwrap_or_else(|| usage());
    if input_bytes == 0 {
        eprintln!("sha256_baseline: --input-bytes must be positive");
        process::exit(2);
    }

    let n_compressions = if padded {
        (input_bytes + 9).div_ceil(64)
    } else {
        input_bytes.div_ceil(64)
    };
    let n_log = min_n_blocks_log(n_compressions);
    let m = K_LOG + n_log;

    let zc_ag = match env::var("SHA2_ZC").as_deref() {
        Ok("ag") => {
            assert!(
                cfg!(target_arch = "aarch64"),
                "SHA2_ZC=ag requires aarch64"
            );
            true
        }
        Ok("rs") => false,
        Err(_) => cfg!(target_arch = "aarch64"),
        Ok(v) => panic!("SHA2_ZC must be rs or ag (got {v})"),
    };

    let setup = Sha256HybridSetup::new(n_compressions);
    let mut rng = Rng::new(seed ^ (n_compressions as u64));
    let inputs: Vec<([u32; 8], [u32; 16])> = (0..n_compressions)
        .map(|_| random_input(&mut rng))
        .collect();

    let (prove_s, verify_s, proof_bytes) = if zc_ag {
        #[cfg(target_arch = "aarch64")]
        {
            let mut ch_p = FsChallenger::new(b"flock-bench-v0");
            let t_p = Instant::now();
            let (proof, commitment, _) = setup.prove_fast_union_ag(&inputs, &mut ch_p);
            let prove_s = t_p.elapsed().as_secs_f64();

            let mut ch_v = FsChallenger::new(b"flock-bench-v0");
            let t_v = Instant::now();
            let _ = setup
                .verify_union_ag(&commitment, &proof, &mut ch_v)
                .expect("verify failed");
            let verify_s = t_v.elapsed().as_secs_f64();

            let bundle = R1csProofBundleLigeritoAg { commitment, proof };
            let proof_bytes = bundle.to_bytes().len();
            black_box(&bundle);
            (prove_s, verify_s, proof_bytes)
        }
        #[cfg(not(target_arch = "aarch64"))]
        unreachable!("zc_ag is false off aarch64")
    } else {
        let mut ch_p = FsChallenger::new(b"flock-bench-v0");
        let t_p = Instant::now();
        let (proof, commitment, _) = setup.prove_fast(&inputs, &mut ch_p);
        let prove_s = t_p.elapsed().as_secs_f64();

        let mut ch_v = FsChallenger::new(b"flock-bench-v0");
        let t_v = Instant::now();
        let _ = setup
            .verify(&commitment, &proof, &mut ch_v)
            .expect("verify failed");
        let verify_s = t_v.elapsed().as_secs_f64();

        let bundle = R1csProofBundleLigerito { commitment, proof };
        let proof_bytes = bundle.to_bytes().len();
        black_box(&bundle);
        (prove_s, verify_s, proof_bytes)
    };

    println!("input_bytes: {input_bytes}");
    println!("compressions: {n_compressions}");
    println!("m: {m}");
    println!("zerocheck: {}", if zc_ag { "ag" } else { "rs" });
    println!("prove_s: {prove_s:.6}");
    println!("verify_s: {verify_s:.6}");
    println!("proof_bytes: {proof_bytes}");
}
EOF
  mkdir -p "$(dirname "$dest")"
  if [ ! -f "$dest" ] || ! cmp -s "$tmp" "$dest"; then
    mv "$tmp" "$dest"
    echo "== [$SYSTEM] Installed baseline driver at $dest =="
  else
    rm -f "$tmp"
  fi
}

clone_pinned
install_driver

echo "== [$SYSTEM] Building sha256_baseline (release, RUSTFLAGS='$RUSTFLAGS', jobs=$JOBS) =="
(cd "$SRC_DIR" && RUSTFLAGS="$RUSTFLAGS" cargo build --release -j "$JOBS" -p flock-prover --example sha256_baseline)

TARGET_DIR="${CARGO_TARGET_DIR:-$SRC_DIR/target}"
BIN="$TARGET_DIR/release/examples/sha256_baseline"
if [ ! -x "$BIN" ]; then
  echo "flock-sha256.sh: expected binary not found at $BIN" >&2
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
if [ "$FLOCK_PADDED" = "1" ]; then
  EXTRA_FLAGS+=(--padded)
fi

SIZES_NORM="${SIZES//,/ }"
for input_bytes in $SIZES_NORM; do
  case "$input_bytes" in
    ''|*[!0-9]*|0)
      echo "flock-sha256.sh: invalid byte size '$input_bytes'" >&2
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
    seed=$((3237961301 + run_idx))

    echo "== [$SYSTEM] input_bytes=$input_bytes threads=$THREADS run=$label ($((run_idx + 1))/$total_runs) =="
    "$TIME_BIN" -v -o "$tlog" env RAYON_NUM_THREADS="$THREADS" \
      "$BIN" --input-bytes "$input_bytes" --seed "$seed" "${EXTRA_FLAGS[@]}" \
      > "$log" 2>&1

    prove_s="$(awk -F': ' '/^prove_s:/{print $2}' "$log" | tail -n 1)"
    verify_s="$(awk -F': ' '/^verify_s:/{print $2}' "$log" | tail -n 1)"
    proof_bytes="$(awk -F': ' '/^proof_bytes:/{print $2}' "$log" | tail -n 1)"
    peak_rss_kib="$(awk '/Maximum resident set size/{print $NF}' "$tlog" | tail -n 1)"

    if [ -z "$prove_s" ] || [ -z "$verify_s" ] || [ -z "$peak_rss_kib" ]; then
      echo "flock-sha256.sh: failed to parse metrics (log=$log, time=$tlog)" >&2
      exit 1
    fi

    echo "   prove=${prove_s}s verify=${verify_s}s proof=${proof_bytes}B peak_rss=${peak_rss_kib}KiB"
    if [ "$run_idx" -gt 0 ]; then
      echo "${SYSTEM},${COMMIT},${HOST_CSV},${CPU_CSV},${THREADS},${input_bytes},${run_idx},${prove_s},${verify_s},${proof_bytes},${peak_rss_kib}" >> "$RESULTS_CSV"
    fi
  done
done

echo "== [$SYSTEM] Done. Results appended to $RESULTS_CSV =="
