#!/usr/bin/env bash
# Full-size (12.5 MP) evaluation harness with configurable thread count and repeat count.
# Runs each proving configuration in a fresh process under /usr/bin/time -v, verifies each proof
# with standalone verify-edit under /usr/bin/time -v, checks digest equality against the C2PA
# manifest hard-binding hash when present, and writes a CSV report.
#
# Peak RSS at 12.5 MP (3072x4080, default ZK FLOCK_LOW_MEMORY=0):
#   - crop / grayscale / redact / rotate90: ~4.8-5.7 GiB (4:2:0)
#   - halfscale (--filter halfscale): ~11.5 GiB (4:2:0, headline 2x downscale)
#   - scale4 (--resize 4 --filter halfscale, scaled IDCT): ~6.9 GiB
#   - scale8 (--resize 8 --filter halfscale, scaled IDCT): ~5.4 GiB
#   - tone (--tone contrast:3/2, requantization with source tables): ~23.8 GiB
#   - halfscaletone (--resize 2 --filter halfscale --tone contrast:3/2): ~11.7 GiB
#   - requant (--requantize 75, requantize to Q75): ~23.0 GiB
#   - resize (--filter box): ~22.7 GiB (use FLOCK_LOW_MEMORY=3 for ~16.2 GiB, or --skip-resize)
#   - crophalfscale / cropresize (crop window, then 2x half-scale / RGB box): ~6.5 / 10.2 GiB
#
# Usage:
#   scripts/artifact/full.sh [--threads 16] [--reps 3] [--warmup 1]
#                            [--configs fast,secure_zk,zk]
#                            [--edits crop,grayscale,redact,rotate90,halfscale,resize,
#                                       crophalfscale,cropresize,scale4,scale8,tone,
#                                       halfscaletone,requant] [--skip-resize]
#                            [--corpus-dir DIR] [--file PATH --exclude EXCL --crop RECT]
#                            [--out-csv results/full-results.csv] [--work-dir DIR]
#                            [--nu N] [--low-memory] [--no-hugepages] [--taskset CPUS]
#                            [--jobs N] [--skip-build]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
THREADS="16"
REPS="3"
WARMUP="1"
CONFIGS="fast,secure_zk,zk"
EDITS="crop,grayscale,redact,halfscale,resize"
SKIP_RESIZE=0
CORPUS_DIR="$REPO_ROOT/corpus/synthetic"
SINGLE_FILE=""
SINGLE_EXCL=""
SINGLE_CROP=""
OUT_CSV="$REPO_ROOT/results/full-results.csv"
WORK_DIR=""
NU_ARG=""
LOW_MEMORY=0
NO_HUGEPAGES=0
TASKSET_CPUS=""
JOBS="${CARGO_BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}"
SKIP_BUILD=0

usage() {
  sed -n '2,/^set / { /^#/s/^# \{0,1\}//p }' "$0"
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --threads) THREADS="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --configs) CONFIGS="$2"; shift 2 ;;
    --edits) EDITS="$2"; shift 2 ;;
    --skip-resize) SKIP_RESIZE=1; shift ;;
    --corpus-dir) CORPUS_DIR="$2"; shift 2 ;;
    --file) SINGLE_FILE="$2"; shift 2 ;;
    --exclude) SINGLE_EXCL="$2"; shift 2 ;;
    --crop) SINGLE_CROP="$2"; shift 2 ;;
    --out-csv) OUT_CSV="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --nu) NU_ARG="$2"; shift 2 ;;
    --low-memory) LOW_MEMORY=1; shift ;;
    --no-hugepages) NO_HUGEPAGES=1; shift ;;
    --taskset) TASKSET_CPUS="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "full.sh: unknown argument $1" >&2; usage 2 ;;
  esac
done

TIME_BIN="/usr/bin/time"
if [ ! -x "$TIME_BIN" ]; then
  echo "full.sh: GNU time ($TIME_BIN) is required for peak RSS measurement" >&2
  exit 2
fi

mkdir -p "$(dirname "$OUT_CSV")"
if [ -z "$WORK_DIR" ]; then
  WORK_DIR="$(dirname "$OUT_CSV")/full-logs"
fi
mkdir -p "$WORK_DIR"

TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/verbatim/target}"
PROVE_EDIT="$TARGET_DIR/release/examples/prove-edit"
VERIFY_EDIT="$TARGET_DIR/release/examples/verify-edit"
EXTRACT_CLAIM="$TARGET_DIR/release/extract-claim"
GEN_SYNTH="$TARGET_DIR/release/examples/gen-synthetic"

if [ "$SKIP_BUILD" -eq 0 ] || [ ! -x "$PROVE_EDIT" ] || [ ! -x "$VERIFY_EDIT" ] || [ ! -x "$EXTRACT_CLAIM" ] || [ ! -x "$GEN_SYNTH" ]; then
  echo "== Building release binaries (jobs=$JOBS, native SIMD via verbatim/.cargo/config.toml) =="
  (cd "$REPO_ROOT/verbatim" && cargo build --release --locked -j "$JOBS" \
    -p verbatim-jpeg --example prove-edit --example prove-crop --example verify-edit \
    -p verbatim-c2pa --bin extract-claim --bin verify-claim --bin verify-provenance --example gen-synthetic)
fi

# Build list of target images: "path|label|sampling|crop_rect|redact_rect|allow_resize"
CASES=()
if [ -n "$SINGLE_FILE" ]; then
  [ -r "$SINGLE_FILE" ] || { echo "full.sh: cannot read $SINGLE_FILE" >&2; exit 2; }
  CROP_RECT="${SINGLE_CROP:-768,1024,1536,2032}"
  CASES+=("${SINGLE_FILE}|$(basename "$SINGLE_FILE")|auto|${CROP_RECT}|1024,1424,1024,1232|1")
else
  F420="$CORPUS_DIR/synth-3072x4080-420.jpg"
  F422="$CORPUS_DIR/synth-3072x4080-422.jpg"
  if [ ! -r "$F420" ] || [ ! -r "$F422" ]; then
    echo "== Generating 3072x4080 synthetic corpus in $CORPUS_DIR =="
    "$REPO_ROOT/scripts/artifact/gen-synthetic.sh" \
      --out-dir "$CORPUS_DIR" --sizes "3072x4080" --samplings "420,422" --skip-build
  fi
  CASES+=("${F420}|synth-3072x4080-420|4:2:0|768,1024,1536,2032|1024,1424,1024,1232|1")
  CASES+=("${F422}|synth-3072x4080-422|4:2:2|768,1024,1536,2032|1024,1424,1024,1232|0")
fi

IFS=',' read -r -a CONFIG_LIST <<< "$CONFIGS"
IFS=',' read -r -a EDIT_LIST <<< "$EDITS"

echo "image,sampling,edit,config,rep,threads,setup_s,witgen_s,prove_s,verify_inproc_s,verify_cli_s,proof_bytes,prover_peak_rss_kib,verifier_peak_rss_kib,digest_match,status" > "$OUT_CSV"

PIN_PREFIX=()
if [ -n "$TASKSET_CPUS" ]; then
  PIN_PREFIX=(taskset -c "$TASKSET_CPUS")
fi

EXTRA_ENV=(RAYON_NUM_THREADS="$THREADS")
[ "$LOW_MEMORY" -eq 1 ] && EXTRA_ENV+=(FLOCK_LOW_MEMORY=1)
[ "$NO_HUGEPAGES" -eq 1 ] && EXTRA_ENV+=(FLOCK_HUGEPAGES=0)

FAILURES=0

for spec in "${CASES[@]}"; do
  IFS='|' read -r img label sampling crop_rect redact_rect allow_resize <<< "$spec"

  excl="$SINGLE_EXCL"
  manifest_hash=""
  claim_file="$WORK_DIR/${label}.c2pa-claim"
  if [ -z "$excl" ]; then
    if claim_out="$("$EXTRACT_CLAIM" "$img" "$claim_file" 2>/dev/null)"; then
      excl="$(printf '%s\n' "$claim_out" | awk -F': ' '/^exclusions:/{print $2}')"
      manifest_hash="$(printf '%s\n' "$claim_out" | awk -F': ' '/^asset hash/{print $2}')"
    fi
  fi

  for edit in "${EDIT_LIST[@]}"; do
    case "$edit" in
      resize|halfscale|crophalfscale|cropresize|scale4|scale8|tone|halfscaletone|requant) pixel_domain=1 ;;
      *) pixel_domain=0 ;;
    esac
    if [ "$pixel_domain" -eq 1 ]; then
      if [ "$SKIP_RESIZE" -eq 1 ] || [ "$allow_resize" -eq 0 ]; then
        continue
      fi
    fi
    if [ "$edit" = "rotate90" ] && [ "$sampling" = "4:2:2" ]; then
      continue
    fi

    edit_flags=()
    verify_filter_flags=()
    case "$edit" in
      crop) edit_flags=(--crop "$crop_rect") ;;
      grayscale) edit_flags=(--grayscale) ;;
      redact) edit_flags=(--redact "$redact_rect") ;;
      rotate90) edit_flags=(--rotate 90) ;;
      halfscale) edit_flags=(--resize 2 --filter halfscale); verify_filter_flags=(--filter halfscale) ;;
      resize) edit_flags=(--resize 2 --filter box); verify_filter_flags=(--filter box) ;;
      crophalfscale) edit_flags=(--crop "$crop_rect" --resize 2 --filter halfscale); verify_filter_flags=(--filter halfscale) ;;
      cropresize) edit_flags=(--crop "$crop_rect" --resize 2 --filter box); verify_filter_flags=(--filter box) ;;
      scale4) edit_flags=(--resize 4 --filter halfscale); verify_filter_flags=(--filter halfscale) ;;
      scale8) edit_flags=(--resize 8 --filter halfscale); verify_filter_flags=(--filter halfscale) ;;
      tone) edit_flags=(--tone contrast:3/2) ;;
      halfscaletone) edit_flags=(--resize 2 --filter halfscale --tone contrast:3/2); verify_filter_flags=(--filter halfscale) ;;
      requant) edit_flags=(--requantize 75) ;;
      *) echo "full.sh: unknown edit '$edit'" >&2; exit 2 ;;
    esac

    total_runs=$((WARMUP + REPS))
    for run_idx in $(seq 1 "$total_runs"); do
      is_warmup=0
      rep_label="$((run_idx - WARMUP))"
      if [ "$run_idx" -le "$WARMUP" ]; then
        is_warmup=1
        rep_label="warmup${run_idx}"
      fi

      for cfg in "${CONFIG_LIST[@]}"; do
        mode_flags=()
        verify_mode_flags=()
        case "$cfg" in
          fast) mode_flags=(--profile fast); verify_mode_flags=(--mode fast) ;;
          secure_zk) mode_flags=(--profile secure_zk); verify_mode_flags=(--mode secure_zk) ;;
          zk) mode_flags=(--zk); verify_mode_flags=(--mode zk) ;;
          *) echo "full.sh: unknown config '$cfg'" >&2; exit 2 ;;
        esac

        tag="${label}_${edit}_${cfg}_${rep_label}"
        plog="$WORK_DIR/${tag}.prove.log"
        ptime="$WORK_DIR/${tag}.prove.time"
        vlog="$WORK_DIR/${tag}.verify.log"
        vtime="$WORK_DIR/${tag}.verify.time"
        proof="$WORK_DIR/${tag}.proof"
        stmt="$WORK_DIR/${tag}.proof.json"
        edited="$WORK_DIR/${tag}.edited.jpg"

        cmd_args=("$img")
        [ -n "$excl" ] && cmd_args+=(--exclude "$excl")
        cmd_args+=("${edit_flags[@]}" "${mode_flags[@]}")
        [ -n "$NU_ARG" ] && cmd_args+=(--nu "$NU_ARG")
        cmd_args+=(--out "$edited" --proof-out "$proof" --csv)

        echo "== Running $label | edit=$edit | config=$cfg | rep=$rep_label | threads=$THREADS =="
        status="PASS"
        if ! "$TIME_BIN" -v -o "$ptime" "${PIN_PREFIX[@]}" env "${EXTRA_ENV[@]}" \
            "$PROVE_EDIT" "${cmd_args[@]}" > "$plog" 2>&1; then
          status="FAIL_PROVE"
        fi

        if [ "$status" = "PASS" ]; then
          if ! "$TIME_BIN" -v -o "$vtime" "${PIN_PREFIX[@]}" env RAYON_NUM_THREADS="$THREADS" \
              "$VERIFY_EDIT" "$proof" "$stmt" "$edited" "${verify_mode_flags[@]}" "${verify_filter_flags[@]}" > "$vlog" 2>&1 \
              || ! grep -q '^accepted$' "$vlog"; then
            status="FAIL_VERIFY"
          fi
        fi

        csv_line="$(grep -E '^csv,' "$plog" | tail -n 1 || true)"
        setup_s="$(printf '%s\n' "$csv_line" | awk -F',' '{print $17}')"
        witgen_s="$(printf '%s\n' "$csv_line" | awk -F',' '{print $18}')"
        prove_s="$(printf '%s\n' "$csv_line" | awk -F',' '{print $19}')"
        verify_inproc_s="$(printf '%s\n' "$csv_line" | awk -F',' '{print $20}')"
        proof_bytes="$(printf '%s\n' "$csv_line" | awk -F',' '{print $21}')"
        verify_cli_s="$(awk -F': ' '/^verify \(setup included\):/{gsub(/ s$/,"",$2); print $2}' "$vlog" 2>/dev/null | tail -n 1 || true)"
        prover_rss="$(awk '/Maximum resident set size/{print $NF}' "$ptime" 2>/dev/null | tail -n 1 || true)"
        verifier_rss="$(awk '/Maximum resident set size/{print $NF}' "$vtime" 2>/dev/null | tail -n 1 || true)"

        got_digest="$(awk -F': ' '/^digest:/{print $2}' "$plog" 2>/dev/null | tail -n 1 || true)"
        dmatch="n/a"
        if [ -n "$manifest_hash" ]; then
          if [ "$got_digest" = "$manifest_hash" ]; then
            dmatch="yes"
          else
            dmatch="no"
            [ "$status" = "PASS" ] && status="FAIL_DIGEST"
          fi
        fi

        # Clean up large temporary proof/JPEG outputs after verification
        rm -f "$proof" "$stmt" "$edited"

        if [ "$status" != "PASS" ]; then
          FAILURES=$((FAILURES + 1))
          echo "   FAILED ($status); see $plog and $vlog" >&2
        else
          echo "   setup=${setup_s}s prove=${prove_s}s verify=${verify_inproc_s}s (cli ${verify_cli_s}s) proof=${proof_bytes}B rss=${prover_rss}KiB digest=${dmatch}"
        fi

        if [ "$is_warmup" -eq 0 ]; then
          echo "${label},${sampling},${edit},${cfg},${rep_label},${THREADS},${setup_s},${witgen_s},${prove_s},${verify_inproc_s},${verify_cli_s},${proof_bytes},${prover_rss},${verifier_rss},${dmatch},${status}" >> "$OUT_CSV"
        fi
      done
    done
  done
done

echo ""
echo "CSV written to: $OUT_CSV"
if [ "$FAILURES" -gt 0 ]; then
  echo "full.sh completed with $FAILURES failure(s)." >&2
  exit 1
fi
echo "full.sh: ALL RUNS PASSED."
