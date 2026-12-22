#!/usr/bin/env bash
# Kick-the-tires evaluation script (< 10 minutes on a 4-core / 8 GB laptop).
# Builds the CLIs, generates synthetic signed 512x512 (4:2:0 and 4:2:2) JPEGs, proves and
# verifies 6 edit configurations (crop, grayscale, redaction, halfscale, resize, 4:2:2 crop)
# in both clear and zero-knowledge mode, checks C2PA hard-binding digest equality and trust
# anchoring, runs 6 negative checks (tampered proof, tampered edited JPEG, wrong manifest,
# unanchored default, cross-filter policy, clear-mode downgrade), and prints a PASS/FAIL table.
#
# Usage:
#   scripts/artifact/quick.sh [--size 512x512] [--threads 4] [--jobs 4]
#                             [--work-dir DIR] [--skip-build]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SIZE="512x512"
THREADS="4"
JOBS="${CARGO_BUILD_JOBS:-4}"
WORK_DIR=""
KEEP_WORK=0
SKIP_BUILD=0

usage() {
  sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --size) SIZE="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; KEEP_WORK=1; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "quick.sh: unknown argument $1" >&2; usage 2 ;;
  esac
done

T_START=$(date +%s)

if [ -z "$WORK_DIR" ]; then
  WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/verbatim-quick.XXXXXX")"
fi
mkdir -p "$WORK_DIR/corpus" "$WORK_DIR/out" "$WORK_DIR/logs"

cleanup() {
  if [ "$KEEP_WORK" -eq 0 ] && [ -d "$WORK_DIR" ]; then
    rm -rf "$WORK_DIR"
  fi
}
trap cleanup EXIT

TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/verbatim/target}"
PROVE_EDIT="$TARGET_DIR/release/examples/prove-edit"
VERIFY_EDIT="$TARGET_DIR/release/examples/verify-edit"
EXTRACT_CLAIM="$TARGET_DIR/release/extract-claim"
VERIFY_CLAIM="$TARGET_DIR/release/verify-claim"
VERIFY_PROV="$TARGET_DIR/release/verify-provenance"
GEN_SYNTH="$TARGET_DIR/release/examples/gen-synthetic"

echo "== [1/5] Building release CLIs (jobs=$JOBS, native SIMD via verbatim/.cargo/config.toml) =="
if [ "$SKIP_BUILD" -eq 0 ] || [ ! -x "$PROVE_EDIT" ] || [ ! -x "$VERIFY_EDIT" ] || [ ! -x "$EXTRACT_CLAIM" ] || [ ! -x "$VERIFY_CLAIM" ] || [ ! -x "$VERIFY_PROV" ] || [ ! -x "$GEN_SYNTH" ]; then
  (cd "$REPO_ROOT/verbatim" && cargo build --release --locked -j "$JOBS" \
    -p verbatim-jpeg --example prove-edit --example prove-crop --example verify-edit \
    -p verbatim-c2pa --bin extract-claim --bin verify-claim --bin verify-provenance --example gen-synthetic)
fi

echo "== [2/5] Generating synthetic signed JPEGs ($SIZE, 4:2:0 and 4:2:2) =="
"$REPO_ROOT/scripts/artifact/gen-synthetic.sh" \
  --out-dir "$WORK_DIR/corpus" \
  --sizes "$SIZE" \
  --samplings "420,422" \
  --skip-build

IMG420="$WORK_DIR/corpus/synth-${SIZE}-420.jpg"
IMG422="$WORK_DIR/corpus/synth-${SIZE}-422.jpg"
CA_PEM="$WORK_DIR/corpus/test-ca.pem"

echo "== [3/5] Extracting C2PA public claims =="
CLAIM420="$WORK_DIR/out/img420.c2pa-claim"
CLAIM422="$WORK_DIR/out/img422.c2pa-claim"

OUT420="$("$EXTRACT_CLAIM" "$IMG420" "$CLAIM420")"
echo "$OUT420"
EXCL420="$(printf '%s\n' "$OUT420" | awk -F': ' '/^exclusions:/{print $2}')"
HASH420="$(printf '%s\n' "$OUT420" | awk -F': ' '/^asset hash/{print $2}')"

OUT422="$("$EXTRACT_CLAIM" "$IMG422" "$CLAIM422")"
echo "$OUT422"
EXCL422="$(printf '%s\n' "$OUT422" | awk -F': ' '/^exclusions:/{print $2}')"
HASH422="$(printf '%s\n' "$OUT422" | awk -F': ' '/^asset hash/{print $2}')"

W="${SIZE%x*}"
H="${SIZE#*x}"
CROP_X=$(( (W / 4 / 16) * 16 ))
CROP_Y=$(( (H / 4 / 16) * 16 ))
CROP_W=$(( (W / 2 / 16) * 16 ))
CROP_H=$(( (H / 2 / 16) * 16 ))
REDACT_X=$(( (W * 3 / 8 / 16) * 16 ))
REDACT_Y=$(( (H * 3 / 8 / 16) * 16 ))
REDACT_W=$(( (W / 4 / 16) * 16 ))
REDACT_H=$(( (H / 4 / 16) * 16 ))

RESULTS=()
FAILURES=0

record_row() {
  local name="$1" mode="$2" prove_s="$3" verify_s="$4" proof_b="$5" rss_mib="$6" dmatch="$7" status="$8"
  RESULTS+=("$(printf '%-28s %-8s %8s %8s %10s %9s %-7s %s' "$name" "$mode" "$prove_s" "$verify_s" "$proof_b" "$rss_mib" "$dmatch" "$status")")
  if [ "$status" != "PASS" ]; then
    FAILURES=$((FAILURES + 1))
  fi
}

run_positive() {
  local label="$1" img="$2" excl="$3" expected_hash="$4" claim="$5" mode="$6"
  shift 6
  local edit_flags=("$@")
  local tag="${label}_${mode}"
  local proof="$WORK_DIR/out/${tag}.proof"
  local stmt="$WORK_DIR/out/${tag}.proof.json"
  local edited="$WORK_DIR/out/${tag}.edited.jpg"
  local plog="$WORK_DIR/logs/${tag}.prove.log"
  local vlog="$WORK_DIR/logs/${tag}.verify.log"
  local prlog="$WORK_DIR/logs/${tag}.prov.log"

  local mode_flags=()
  local verify_mode_flags=()
  local prov_mode_flags=()
  local verify_filter_flags=()
  if [ "$mode" = "zk" ]; then
    mode_flags=(--zk)
    verify_mode_flags=(--mode zk)
  else
    mode_flags=(--profile fast)
    verify_mode_flags=(--mode fast)
    prov_mode_flags=(--mode fast)
  fi
  local has_resize=0 filter_val="" prev_flag=""
  for f in "${edit_flags[@]}"; do
    if [ "$prev_flag" = "--filter" ]; then
      filter_val="$f"
    elif [ "$f" = "--resize" ]; then
      has_resize=1
    fi
    prev_flag="$f"
  done
  if [ "$has_resize" -eq 1 ]; then
    verify_filter_flags=(--filter "${filter_val:-box}")
  fi

  echo "  -> $label ($mode)..."
  if ! RAYON_NUM_THREADS="$THREADS" "$PROVE_EDIT" "$img" \
      --exclude "$excl" "${edit_flags[@]}" "${mode_flags[@]}" \
      --out "$edited" --proof-out "$proof" --csv > "$plog" 2>&1; then
    echo "     prove-edit FAILED (see $plog)" >&2
    tail -n 20 "$plog" >&2 || true
    record_row "$label" "$mode" "-" "-" "-" "-" "no" "FAIL"
    return
  fi

  local csv_line
  csv_line="$(grep -E '^csv,' "$plog" | tail -n 1)"
  local prove_s verify_s proof_b rss_kib rss_mib
  prove_s="$(printf '%s\n' "$csv_line" | awk -F',' '{printf "%.3f", $19}')"
  verify_s="$(printf '%s\n' "$csv_line" | awk -F',' '{printf "%.3f", $20}')"
  proof_b="$(printf '%s\n' "$csv_line" | awk -F',' '{print $21}')"
  rss_kib="$(printf '%s\n' "$csv_line" | awk -F',' '{print $22}')"
  rss_mib="$(awk -v k="${rss_kib:-0}" 'BEGIN{printf "%.0f", k/1024}')"

  local got_digest dmatch="no"
  got_digest="$(awk -F': ' '/^digest:/{print $2}' "$plog" | tail -n 1)"
  if [ "$got_digest" = "$expected_hash" ]; then
    dmatch="yes"
  fi

  local ok_v=0 ok_p=0
  if RAYON_NUM_THREADS="$THREADS" "$VERIFY_EDIT" "$proof" "$stmt" "$edited" "${verify_mode_flags[@]}" "${verify_filter_flags[@]}" > "$vlog" 2>&1 \
      && grep -q '^accepted$' "$vlog"; then
    ok_v=1
  fi
  if RAYON_NUM_THREADS="$THREADS" "$VERIFY_PROV" "$proof" "$stmt" "$edited" "$claim" --trust "$CA_PEM" "${prov_mode_flags[@]}" "${verify_filter_flags[@]}" > "$prlog" 2>&1 \
      && grep -q '^accepted (trusted)$' "$prlog"; then
    ok_p=1
  fi

  if [ "$dmatch" = "yes" ] && [ "$ok_v" -eq 1 ] && [ "$ok_p" -eq 1 ]; then
    record_row "$label" "$mode" "${prove_s}s" "${verify_s}s" "$proof_b" "${rss_mib}MiB" "yes" "PASS"
  else
    echo "     check failed: digest_match=$dmatch verify_edit=$ok_v verify_prov=$ok_p" >&2
    record_row "$label" "$mode" "${prove_s}s" "${verify_s}s" "$proof_b" "${rss_mib}MiB" "$dmatch" "FAIL"
  fi
}

flip_byte() {
  local src="$1" dst="$2" offset="$3"
  cp "$src" "$dst"
  local hex_orig oct_new
  hex_orig="$(od -An -tx1 -N1 -j "$offset" "$dst" | tr -d ' \n')"
  oct_new="$(printf '%03o' $(( 0x${hex_orig} ^ 0x01 )))"
  # shellcheck disable=SC2059
  printf "\\${oct_new}" | dd of="$dst" bs=1 seek="$offset" count=1 conv=notrunc status=none
}

echo "== [4/5] Proving and verifying all edits in clear and ZK modes (threads=$THREADS) =="
for mode in clear zk; do
  run_positive "crop-420"      "$IMG420" "$EXCL420" "$HASH420" "$CLAIM420" "$mode" --crop "${CROP_X},${CROP_Y},${CROP_W},${CROP_H}"
  run_positive "grayscale-420" "$IMG420" "$EXCL420" "$HASH420" "$CLAIM420" "$mode" --grayscale
  run_positive "redact-420"    "$IMG420" "$EXCL420" "$HASH420" "$CLAIM420" "$mode" --redact "${REDACT_X},${REDACT_Y},${REDACT_W},${REDACT_H}"
  run_positive "halfscale-420" "$IMG420" "$EXCL420" "$HASH420" "$CLAIM420" "$mode" --resize 2 --filter halfscale
  run_positive "resize2-420"   "$IMG420" "$EXCL420" "$HASH420" "$CLAIM420" "$mode" --resize 2 --filter box
  run_positive "crop-422"      "$IMG422" "$EXCL422" "$HASH422" "$CLAIM422" "$mode" --crop "${CROP_X},${CROP_Y},${CROP_W},${CROP_H}"
done

echo "== [5/5] Running negative security checks =="
BASE_PROOF="$WORK_DIR/out/crop-420_zk.proof"
BASE_STMT="$WORK_DIR/out/crop-420_zk.proof.json"
BASE_EDITED="$WORK_DIR/out/crop-420_zk.edited.jpg"

# Negative 1: 1-bit flip inside the ZK proof bundle must be rejected by verify-edit.
BAD_PROOF="$WORK_DIR/out/neg_tampered.proof"
PROOF_SIZE="$(wc -c < "$BASE_PROOF")"
flip_byte "$BASE_PROOF" "$BAD_PROOF" $(( PROOF_SIZE / 2 ))
if RAYON_NUM_THREADS="$THREADS" "$VERIFY_EDIT" "$BAD_PROOF" "$BASE_STMT" "$BASE_EDITED" --mode zk > "$WORK_DIR/logs/neg1.log" 2>&1; then
  record_row "neg:tampered-proof" "zk" "-" "-" "-" "-" "n/a" "FAIL"
else
  record_row "neg:tampered-proof" "zk" "-" "-" "-" "-" "n/a" "PASS"
fi

# Negative 2: 1-bit flip inside the edited JPEG payload must be rejected by verify-edit.
BAD_EDITED="$WORK_DIR/out/neg_tampered.edited.jpg"
EDITED_SIZE="$(wc -c < "$BASE_EDITED")"
flip_byte "$BASE_EDITED" "$BAD_EDITED" $(( EDITED_SIZE - 16 ))
if RAYON_NUM_THREADS="$THREADS" "$VERIFY_EDIT" "$BASE_PROOF" "$BASE_STMT" "$BAD_EDITED" --mode zk > "$WORK_DIR/logs/neg2.log" 2>&1; then
  record_row "neg:tampered-edited-jpg" "zk" "-" "-" "-" "-" "n/a" "FAIL"
else
  record_row "neg:tampered-edited-jpg" "zk" "-" "-" "-" "-" "n/a" "PASS"
fi

# Negative 3: Cross-file C2PA claim swap (4:2:0 proof paired with 4:2:2 manifest) must be rejected.
if RAYON_NUM_THREADS="$THREADS" "$VERIFY_PROV" "$BASE_PROOF" "$BASE_STMT" "$BASE_EDITED" "$CLAIM422" --trust "$CA_PEM" > "$WORK_DIR/logs/neg3.log" 2>&1; then
  record_row "neg:wrong-manifest-claim" "zk" "-" "-" "-" "-" "n/a" "FAIL"
else
  record_row "neg:wrong-manifest-claim" "zk" "-" "-" "-" "-" "n/a" "PASS"
fi

# Negative 4: Unanchored claim without --trust or --allow-untrusted must be rejected by default.
if RAYON_NUM_THREADS="$THREADS" "$VERIFY_PROV" "$BASE_PROOF" "$BASE_STMT" "$BASE_EDITED" "$CLAIM420" > "$WORK_DIR/logs/neg4.log" 2>&1; then
  record_row "neg:unanchored-default" "zk" "-" "-" "-" "-" "n/a" "FAIL"
else
  record_row "neg:unanchored-default" "zk" "-" "-" "-" "-" "n/a" "PASS"
fi

# Negative 5: Cross-filter policy check (halfscale bundle rejected when box is required and vice versa).
HS_PROOF="$WORK_DIR/out/halfscale-420_zk.proof"
HS_STMT="$WORK_DIR/out/halfscale-420_zk.proof.json"
HS_EDITED="$WORK_DIR/out/halfscale-420_zk.edited.jpg"
BOX_PROOF="$WORK_DIR/out/resize2-420_zk.proof"
BOX_STMT="$WORK_DIR/out/resize2-420_zk.proof.json"
BOX_EDITED="$WORK_DIR/out/resize2-420_zk.edited.jpg"
if RAYON_NUM_THREADS="$THREADS" "$VERIFY_EDIT" "$HS_PROOF" "$HS_STMT" "$HS_EDITED" --mode zk --filter box > "$WORK_DIR/logs/neg5a.log" 2>&1 \
    || RAYON_NUM_THREADS="$THREADS" "$VERIFY_PROV" "$HS_PROOF" "$HS_STMT" "$HS_EDITED" "$CLAIM420" --trust "$CA_PEM" --filter box > "$WORK_DIR/logs/neg5b.log" 2>&1 \
    || RAYON_NUM_THREADS="$THREADS" "$VERIFY_PROV" "$BOX_PROOF" "$BOX_STMT" "$BOX_EDITED" "$CLAIM420" --trust "$CA_PEM" --filter halfscale > "$WORK_DIR/logs/neg5c.log" 2>&1; then
  record_row "neg:wrong-resize-filter" "zk" "-" "-" "-" "-" "n/a" "FAIL"
else
  record_row "neg:wrong-resize-filter" "zk" "-" "-" "-" "-" "n/a" "PASS"
fi

# Negative 6: Clear-proof downgrade must be rejected by verify-edit --mode zk and default verify-provenance.
CLR_PROOF="$WORK_DIR/out/crop-420_clear.proof"
CLR_STMT="$WORK_DIR/out/crop-420_clear.proof.json"
CLR_EDITED="$WORK_DIR/out/crop-420_clear.edited.jpg"
if RAYON_NUM_THREADS="$THREADS" "$VERIFY_EDIT" "$CLR_PROOF" "$CLR_STMT" "$CLR_EDITED" --mode zk > "$WORK_DIR/logs/neg6a.log" 2>&1 \
    || RAYON_NUM_THREADS="$THREADS" "$VERIFY_PROV" "$CLR_PROOF" "$CLR_STMT" "$CLR_EDITED" "$CLAIM420" --trust "$CA_PEM" > "$WORK_DIR/logs/neg6b.log" 2>&1; then
  record_row "neg:clear-mode-downgrade" "zk" "-" "-" "-" "-" "n/a" "FAIL"
else
  record_row "neg:clear-mode-downgrade" "zk" "-" "-" "-" "-" "n/a" "PASS"
fi

T_END=$(date +%s)
ELAPSED=$((T_END - T_START))

echo ""
echo "=== Verbatim Quick Evaluation Summary ($SIZE, threads=$THREADS, elapsed=${ELAPSED}s) ==="
printf '%-28s %-8s %8s %8s %10s %9s %-7s %s\n' \
  "case" "mode" "prove" "verify" "proof_B" "peak_RSS" "digest" "status"
printf '%s\n' "---------------------------------------------------------------------------------------------"
for row in "${RESULTS[@]}"; do
  printf '%s\n' "$row"
done
printf '%s\n' "---------------------------------------------------------------------------------------------"

if [ "$FAILURES" -gt 0 ]; then
  echo "RESULT: FAIL ($FAILURES failing check(s); elapsed ${ELAPSED}s)" >&2
  exit 1
fi
echo "RESULT: ALL PASSED (${#RESULTS[@]} checks; elapsed ${ELAPSED}s)"
