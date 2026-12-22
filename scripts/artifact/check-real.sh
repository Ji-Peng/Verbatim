#!/usr/bin/env bash
# Verify user-supplied real camera JPEGs against corpus/real.sha256, run extract-claim and
# prove-edit --check-only on every listed file present in corpus/real/, print a per-file
# verdict table, and optionally run full edit proofs + provenance verification (--prove).
#
# Usage:
#   scripts/artifact/check-real.sh [--corpus-dir DIR] [--only-verify-digests]
#                                  [--prove] [--threads 16] [--configs fast,zk]
#                                  [--edits crop,grayscale,redact,halfscale,resize]
#                                  [--trust anchors.pem] [--tsa-trust tsa-anchors.pem]
#                                  [--out-dir results/real] [--jobs N] [--skip-build]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CORPUS_DIR="${CORPUS_DIR:-$REPO_ROOT/corpus/real}"
SHA_FILE="$REPO_ROOT/corpus/real.sha256"
THREADS="16"
CONFIGS="fast,zk"
EDITS="crop"
TRUST_PEM=""
TSA_TRUST_PEM=""
ONLY_DIGESTS=0
RUN_PROVE=0
OUT_DIR="$REPO_ROOT/results/real"
JOBS="${CARGO_BUILD_JOBS:-4}"
SKIP_BUILD=0

usage() {
  sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --corpus-dir) CORPUS_DIR="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --configs) CONFIGS="$2"; shift 2 ;;
    --edits) EDITS="$2"; shift 2 ;;
    --trust) TRUST_PEM="$2"; shift 2 ;;
    --tsa-trust) TSA_TRUST_PEM="$2"; shift 2 ;;
    --only-verify-digests) ONLY_DIGESTS=1; shift ;;
    --prove) RUN_PROVE=1; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "check-real.sh: unknown argument $1" >&2; usage 2 ;;
  esac
done

if [ ! -f "$SHA_FILE" ]; then
  echo "check-real.sh: missing digest manifest $SHA_FILE" >&2
  exit 2
fi

if [ ! -d "$CORPUS_DIR" ]; then
  echo "check-real.sh: corpus directory '$CORPUS_DIR' does not exist." >&2
  echo "Place the third-party camera photos listed in corpus/real.sha256 into $CORPUS_DIR (or pass --corpus-dir DIR)." >&2
  echo "See corpus/SOURCES.md and ARTIFACT.md section 7 for download instructions, or use scripts/artifact/quick.sh for the synthetic path." >&2
  exit 1
fi

echo "== [1/3] Checking SHA-256 digests against corpus/real.sha256 =="
PRESENT_FILES=()
MISSING_FILES=()
MISMATCHES=0

while read -r expected_sha fname; do
  [ -z "$expected_sha" ] && continue
  fpath="$CORPUS_DIR/$fname"
  if [ ! -f "$fpath" ]; then
    echo "  MISSING : $fname"
    MISSING_FILES+=("$fname")
    continue
  fi
  actual_sha="$(sha256sum "$fpath" | awk '{print $1}')"
  if [ "$actual_sha" = "$expected_sha" ]; then
    echo "  OK      : $fname ($actual_sha)"
    PRESENT_FILES+=("$fname")
  else
    echo "  MISMATCH: $fname" >&2
    echo "    expected: $expected_sha" >&2
    echo "    actual  : $actual_sha" >&2
    MISMATCHES=$((MISMATCHES + 1))
  fi
done < "$SHA_FILE"

if [ "$MISMATCHES" -gt 0 ]; then
  echo "check-real.sh: $MISMATCHES file(s) failed SHA-256 verification against corpus/real.sha256." >&2
  exit 1
fi

if [ "${#PRESENT_FILES[@]}" -eq 0 ]; then
  echo "check-real.sh: none of the files listed in corpus/real.sha256 were found in $CORPUS_DIR." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/verbatim/target}"
PROVE_EDIT="$TARGET_DIR/release/examples/prove-edit"
VERIFY_EDIT="$TARGET_DIR/release/examples/verify-edit"
EXTRACT_CLAIM="$TARGET_DIR/release/extract-claim"
VERIFY_PROV="$TARGET_DIR/release/verify-provenance"

need_build=0
if [ "$SKIP_BUILD" -eq 0 ] || [ ! -x "$EXTRACT_CLAIM" ]; then
  need_build=1
elif [ "$ONLY_DIGESTS" -eq 0 ] && [ ! -x "$PROVE_EDIT" ]; then
  need_build=1
elif [ "$RUN_PROVE" -eq 1 ] && { [ ! -x "$VERIFY_EDIT" ] || [ ! -x "$VERIFY_PROV" ]; }; then
  need_build=1
fi

if [ "$need_build" -eq 1 ]; then
  echo "== Building release CLIs (jobs=$JOBS, native SIMD via verbatim/.cargo/config.toml) =="
  if [ "$RUN_PROVE" -eq 1 ]; then
    (cd "$REPO_ROOT/verbatim" && cargo build --release --locked -j "$JOBS" \
      -p verbatim-jpeg --example prove-edit --example verify-edit \
      -p verbatim-c2pa --bin extract-claim --bin verify-provenance)
  else
    (cd "$REPO_ROOT/verbatim" && cargo build --release --locked -j "$JOBS" \
      -p verbatim-jpeg --example prove-edit \
      -p verbatim-c2pa --bin extract-claim)
  fi
fi

# Inspect a rejected JPEG's header segments in physical file order so unsupported frame/coding
# markers (e.g., progressive SOF2, non-baseline SOFn, or arithmetic coding DAC) are reported
# directly. Falls back to prove-edit's log output when rejection came from layout/exclusion/
# planner rules rather than unsupported markers.
classify_error() {
  local jpg="$1" log="$2"
  local scanned=""
  if [ -r "$jpg" ] && command -v python3 >/dev/null 2>&1; then
    scanned="$(python3 - "$jpg" <<'PY' 2>/dev/null || true
import struct, sys
d = open(sys.argv[1], "rb").read()
if d[:2] != b"\xff\xd8":
    sys.exit(0)
causes = []
def add(c):
    if c not in causes:
        causes.append(c)
i, n = 2, len(d)
while i < n and d[i] == 0xFF:
    while i < n and d[i] == 0xFF:
        i += 1
    if i >= n:
        break
    m = d[i]; i += 1
    if m == 0xD9:
        break
    if m == 0x01 or 0xD0 <= m <= 0xD7:
        continue
    if i + 2 > n:
        break
    L = struct.unpack(">H", d[i:i+2])[0]
    if L < 2 or i + L > n:
        break
    i += L
    if m == 0xC2:
        add("progressive JPEG (SOF2)")
    elif m in (0xC1,0xC3,0xC5,0xC6,0xC7,0xC9,0xCA,0xCB,0xCD,0xCE,0xCF):
        add(f"non-baseline JPEG (SOF{m - 0xC0})")
    elif m == 0xCC:
        add("arithmetic coding (DAC)")
    elif m == 0xDA:
        break
print("; ".join(causes))
PY
)"
  fi
  if [ -n "$scanned" ]; then
    printf '%s' "$scanned"
  elif grep -q 'SOF2\|0xFFC2' "$log"; then
    echo "progressive JPEG (SOF2)"
  else
    local line
    line="$(grep -m1 '^prove-edit:' "$log" 2>/dev/null || head -n 1 "$log" 2>/dev/null || true)"
    line="${line#prove-edit: }"
    printf '%s' "${line:-check-only failed}"
  fi
}

echo "== [2/3] Running extract-claim and prove-edit --check-only on ${#PRESENT_FILES[@]} present file(s) =="
declare -A FILE_BINDING FILE_EXCL FILE_BOXES FILE_COV FILE_HASH FILE_BOX_HASHES FILE_CLAIM
declare -A FILE_WIDTH FILE_HEIGHT FILE_SAMPLING FILE_HALFSCALE_OK FILE_BOX_OK
ACCEPTED_FILES=()
VERDICT_ROWS=()
ACCEPTED_COUNT=0
REJECTED_COUNT=0

TSV="$OUT_DIR/real-verdicts.tsv"
printf 'file\tgeometry\tbinding\textract_claim\tcheck_only\tdigest\tresize2\tverdict\treason\n' > "$TSV"

for fname in "${PRESENT_FILES[@]}"; do
  fpath="$CORPUS_DIR/$fname"
  cpath="$OUT_DIR/${fname}.c2pa-claim"
  elog="$OUT_DIR/${fname}.extract.log"
  clog="$OUT_DIR/${fname}.check.log"
  rlog_hs="$OUT_DIR/${fname}.halfscale-check.log"
  rlog_box="$OUT_DIR/${fname}.box-check.log"

  binding="-"
  excl=""
  boxes=""
  cov_len=""
  asset_hash=""
  box_hashes=""
  extract_status="ok"
  sig_ok=1

  if "$EXTRACT_CLAIM" "$fpath" "$cpath" > "$elog" 2>&1; then
    if grep -q '^binding: c2pa\.hash\.boxes' "$elog"; then
      binding="hash.boxes"
      boxes="$(awk -F': ' '/^boxes:/{print $2}' "$elog" | tail -n 1)"
      box_hashes="$(awk '/^primary_box\[/{print $NF}' "$elog" | paste -sd ',' -)"
    elif grep -q '^covered range:' "$elog"; then
      binding="multi-asset"
      asset_hash="$(awk -F': ' '/^asset hash/{print $2}' "$elog" | tail -n 1)"
    else
      binding="hash.data"
      asset_hash="$(awk -F': ' '/^asset hash/{print $2}' "$elog" | tail -n 1)"
    fi
    excl="$(awk -F': ' '/^exclusions:/{print $2}' "$elog" | tail -n 1)"
    cov_len="$(awk -F'0\\.\\.' '/^covered range: 0\.\./{print $2}' "$elog" | tail -n 1)"

    if grep -q '^claim warning:' "$elog"; then
      warn_line="$(grep '^claim warning:' "$elog" | tail -n 1)"
      if printf '%s\n' "$warn_line" | grep -Eq 'signature=Invalid|signature=UnsupportedAlgorithm|assertion_hash=Mismatch|assertion_hash=MissingReference|chain=Invalid|chain=MalformedCertificate'; then
        extract_status="bad-sig"
        sig_ok=0
      fi
    fi

    if [ "$binding" = "hash.boxes" ] && [ -z "$boxes" ]; then
      extract_status="fail"
      sig_ok=0
    elif [ "$binding" != "hash.boxes" ] && [ -z "$asset_hash" ]; then
      extract_status="fail"
      sig_ok=0
    fi
  else
    extract_status="fail"
    sig_ok=0
  fi

  FILE_BINDING["$fname"]="$binding"
  FILE_EXCL["$fname"]="$excl"
  FILE_BOXES["$fname"]="$boxes"
  FILE_COV["$fname"]="$cov_len"
  FILE_HASH["$fname"]="$asset_hash"
  FILE_BOX_HASHES["$fname"]="$box_hashes"
  FILE_CLAIM["$fname"]="$cpath"

  geom="-"
  check_status="skip"
  digest_status="-"
  resize_status="-"
  verdict="OK"
  reason="-"

  if [ "$ONLY_DIGESTS" -eq 1 ]; then
    if [ "$extract_status" != "ok" ]; then
      verdict="WARN"
      reason="extract-claim: $extract_status"
    fi
  elif [ "$extract_status" = "fail" ]; then
    check_status="skip"
    verdict="REJECTED"
    reason="extract-claim failed"
    REJECTED_COUNT=$((REJECTED_COUNT + 1))
  else
    check_args=("$fpath" --check-only --zk --crop 0,0,16,16)
    [ -n "$excl" ] && check_args+=(--exclude "$excl")
    [ -n "$cov_len" ] && check_args+=(--covered-len "$cov_len")
    [ -n "$boxes" ] && check_args+=(--boxes "$boxes")

    if "$PROVE_EDIT" "${check_args[@]}" > "$clog" 2>&1; then
      check_status="pass"
      img_line="$(awk '/^image:/{print $2 " " $3}' "$clog" | tail -n 1)"
      img_line="${img_line%,}"
      [ -n "$img_line" ] && geom="$img_line"
      dims="${geom%% *}"
      FILE_WIDTH["$fname"]="${dims%x*}"
      FILE_HEIGHT["$fname"]="${dims#*x}"
      FILE_SAMPLING["$fname"]="${geom#* }"

      if [ "$binding" = "hash.boxes" ]; then
        got_box_hashes="$(awk '/^box_digest\[/{print $NF}' "$clog" | paste -sd ',' -)"
        if [ -n "$got_box_hashes" ] && [ "$got_box_hashes" = "$box_hashes" ]; then
          digest_status="match"
        else
          digest_status="mismatch"
        fi
      else
        got_hash="$(awk -F': ' '/^digest:/{print $2}' "$clog" | tail -n 1)"
        if [ -n "$got_hash" ] && [ "$got_hash" = "$asset_hash" ]; then
          digest_status="match"
        else
          digest_status="mismatch"
        fi
      fi

      if [ "$digest_status" != "match" ]; then
        verdict="REJECTED"
        reason="digest mismatch (modified pre-upload)"
        REJECTED_COUNT=$((REJECTED_COUNT + 1))
      elif [ "$sig_ok" -eq 0 ]; then
        verdict="REJECTED"
        reason="invalid C2PA claim/signature"
        REJECTED_COUNT=$((REJECTED_COUNT + 1))
      else
        verdict="ACCEPTED"
        ACCEPTED_COUNT=$((ACCEPTED_COUNT + 1))
        ACCEPTED_FILES+=("$fname")

        # Fast check for 2x pixel-domain resize eligibility (committed size m <= 37) under
        # half-scale (4:2:0/4:2:2/4:4:4 even dims) and RGB box (4:2:0/4:4:4 even, 4:2:2 mult-16)
        # independently.
        r_args=("$fpath" --check-only --zk --resize 2)
        [ -n "$excl" ] && r_args+=(--exclude "$excl")
        [ -n "$cov_len" ] && r_args+=(--covered-len "$cov_len")
        [ -n "$boxes" ] && r_args+=(--boxes "$boxes")
        hs_ok=0
        box_ok=0
        if "$PROVE_EDIT" "${r_args[@]}" --filter halfscale > "$rlog_hs" 2>&1; then
          hs_ok=1
        fi
        if "$PROVE_EDIT" "${r_args[@]}" --filter box > "$rlog_box" 2>&1; then
          box_ok=1
        fi
        FILE_HALFSCALE_OK["$fname"]=$hs_ok
        FILE_BOX_OK["$fname"]=$box_ok
        if [ "$hs_ok" -eq 1 ] && [ "$box_ok" -eq 1 ]; then
          resize_status="pass"
        elif [ "$hs_ok" -eq 1 ]; then
          resize_status="halfscale"
        elif [ "$box_ok" -eq 1 ]; then
          resize_status="box"
        else
          resize_status="no"
        fi
      fi
    else
      check_status="reject"
      verdict="REJECTED"
      reason="$(classify_error "$fpath" "$clog")"
      [ "$sig_ok" -eq 0 ] && reason="${reason}; invalid COSE sig"
      REJECTED_COUNT=$((REJECTED_COUNT + 1))
    fi
  fi

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$fname" "$geom" "$binding" "$extract_status" "$check_status" "$digest_status" "$resize_status" "$verdict" "$reason" >> "$TSV"
  VERDICT_ROWS+=("$(printf '%-32s %-16s %-11s %-7s %-6s %-8s %-9s %-8s %s' \
    "$fname" "$geom" "$binding" "$extract_status" "$check_status" "$digest_status" "$resize_status" "$verdict" "$reason")")
done

echo ""
echo "=== Real C2PA Corpus Compatibility Verdicts (${#PRESENT_FILES[@]} present, ${#MISSING_FILES[@]} missing) ==="
printf '%-32s %-16s %-11s %-7s %-6s %-8s %-9s %-8s %s\n' \
  "file" "geometry" "binding" "claim" "check" "digest" "resize2" "verdict" "reason"
printf '%s\n' "------------------------------------------------------------------------------------------------------------------------"
for row in "${VERDICT_ROWS[@]}"; do
  printf '%s\n' "$row"
done
printf '%s\n' "------------------------------------------------------------------------------------------------------------------------"
echo "Verdicts TSV: $TSV"

if [ "$ONLY_DIGESTS" -eq 1 ]; then
  echo "check-real.sh: digest and C2PA claim checks finished for ${#PRESENT_FILES[@]} file(s) (${#MISSING_FILES[@]} absent)."
  exit 0
fi

echo "Summary: ${ACCEPTED_COUNT}/${#PRESENT_FILES[@]} accepted, ${REJECTED_COUNT}/${#PRESENT_FILES[@]} rejected (${#MISSING_FILES[@]} absent from corpus/real.sha256)."

if [ "$RUN_PROVE" -eq 0 ]; then
  echo "Pass --prove to also execute full edit proofs and verify-provenance on accepted files."
  exit 0
fi

echo "== [3/3] Running full edit proofs and provenance verification on ${#ACCEPTED_FILES[@]} accepted file(s) (threads=$THREADS) =="
CSV="$OUT_DIR/real-results.csv"
echo "file,edit,config,threads,setup_s,prove_s,verify_s,proof_bytes,peak_rss_kib,digest_match,status" > "$CSV"

IFS=',' read -r -a CONFIG_LIST <<< "$CONFIGS"
IFS=',' read -r -a EDIT_LIST <<< "$EDITS"
FAILURES=0

# Per-file MCU-aligned central-quarter crop and ~10% redaction rectangles.
crop_for() {
  local fname="$1" w="$2" h="$3"
  case "$fname" in
    pixel10-1.jpg) echo "768,1024,1536,2032" ;;
    pixel10-2.jpg|pixel10-3.jpg) echo "992,752,2000,1504" ;;
    nikon-20221019-building.jpeg) echo "1024,688,2064,1376" ;;
    *)
      local cx=$(( (w / 4 / 16) * 16 ))
      local cy=$(( (h / 4 / 16) * 16 ))
      local cw=$(( (w / 2 / 16) * 16 ))
      local ch=$(( (h / 2 / 16) * 16 ))
      [ "$cw" -lt 16 ] && cw=16
      [ "$ch" -lt 16 ] && ch=16
      echo "${cx},${cy},${cw},${ch}"
      ;;
  esac
}

redact_for() {
  local fname="$1" w="$2" h="$3"
  case "$fname" in
    pixel10-1.jpg) echo "1024,1424,1024,1232" ;;
    pixel10-2.jpg|pixel10-3.jpg) echo "1488,1120,1024,768" ;;
    nikon-20221019-building.jpeg) echo "1536,1024,1024,688" ;;
    *)
      local rx=$(( (w * 3 / 8 / 16) * 16 ))
      local ry=$(( (h * 3 / 8 / 16) * 16 ))
      local rw=$(( (w / 4 / 16) * 16 ))
      local rh=$(( (h / 4 / 16) * 16 ))
      [ "$rw" -lt 16 ] && rw=16
      [ "$rh" -lt 16 ] && rh=16
      echo "${rx},${ry},${rw},${rh}"
      ;;
  esac
}

for fname in "${ACCEPTED_FILES[@]}"; do
  binding="${FILE_BINDING[$fname]}"
  excl="${FILE_EXCL[$fname]}"
  boxes="${FILE_BOXES[$fname]}"
  cov_len="${FILE_COV[$fname]}"
  expected_hash="${FILE_HASH[$fname]}"
  expected_box_hashes="${FILE_BOX_HASHES[$fname]}"
  claim="${FILE_CLAIM[$fname]}"
  fpath="$CORPUS_DIR/$fname"
  w="${FILE_WIDTH[$fname]}"
  h="${FILE_HEIGHT[$fname]}"
  crop_rect="$(crop_for "$fname" "$w" "$h")"
  redact_rect="$(redact_for "$fname" "$w" "$h")"

  for edit in "${EDIT_LIST[@]}"; do
    if [ "$edit" = "halfscale" ] && [ "${FILE_HALFSCALE_OK[$fname]:-0}" -eq 0 ]; then
      echo "  SKIP: $fname $edit (requires 4:2:0, 4:2:2, or 4:4:4 with positive even dimensions and committed size m <= 37)"
      continue
    fi
    if [ "$edit" = "resize" ] && [ "${FILE_BOX_OK[$fname]:-0}" -eq 0 ]; then
      echo "  SKIP: $fname $edit (requires 4:2:0 with positive even dimensions or 4:2:2 with multiple-of-16 dimensions and committed size m <= 37)"
      continue
    fi
    edit_flags=()
    verify_filter_flags=()
    case "$edit" in
      crop) edit_flags=(--crop "$crop_rect") ;;
      grayscale) edit_flags=(--grayscale) ;;
      redact) edit_flags=(--redact "$redact_rect") ;;
      halfscale) edit_flags=(--resize 2 --filter halfscale); verify_filter_flags=(--filter halfscale) ;;
      resize) edit_flags=(--resize 2 --filter box); verify_filter_flags=(--filter box) ;;
      *) echo "check-real.sh: unknown edit '$edit'" >&2; exit 2 ;;
    esac

    for cfg in "${CONFIG_LIST[@]}"; do
      mode_flags=()
      verify_mode_flags=()
      case "$cfg" in
        fast) mode_flags=(--profile fast); verify_mode_flags=(--mode fast) ;;
        secure_zk) mode_flags=(--profile secure_zk); verify_mode_flags=(--mode secure_zk) ;;
        zk) mode_flags=(--zk); verify_mode_flags=(--mode zk) ;;
        *) echo "check-real.sh: unknown config '$cfg'" >&2; exit 2 ;;
      esac

      tag="${fname%.*}_${edit}_${cfg}"
      proof="$OUT_DIR/${tag}.proof"
      stmt="$OUT_DIR/${tag}.proof.json"
      edited="$OUT_DIR/${tag}.edited.jpg"
      plog="$OUT_DIR/${tag}.prove.log"
      vlog="$OUT_DIR/${tag}.verify.log"
      prlog="$OUT_DIR/${tag}.prov.log"

      prove_args=("$fpath")
      [ -n "$excl" ] && prove_args+=(--exclude "$excl")
      [ -n "$cov_len" ] && prove_args+=(--covered-len "$cov_len")
      [ -n "$boxes" ] && prove_args+=(--boxes "$boxes")
      prove_args+=("${edit_flags[@]}" "${mode_flags[@]}" --out "$edited" --proof-out "$proof" --csv)

      echo "  -> $fname | edit=$edit | config=$cfg..."
      status="PASS"
      if ! RAYON_NUM_THREADS="$THREADS" "$PROVE_EDIT" "${prove_args[@]}" > "$plog" 2>&1; then
        status="FAIL_PROVE"
      fi

      if [ "$status" = "PASS" ]; then
        if ! RAYON_NUM_THREADS="$THREADS" "$VERIFY_EDIT" "$proof" "$stmt" "$edited" "${verify_mode_flags[@]}" "${verify_filter_flags[@]}" > "$vlog" 2>&1 \
            || ! grep -q '^accepted$' "$vlog"; then
          status="FAIL_VERIFY"
        fi
      fi

      trust_flags=(--allow-untrusted)
      if [ -n "$TRUST_PEM" ]; then
        trust_flags=(--trust "$TRUST_PEM")
      elif [[ "$fname" == nikon-* ]] && [ -r /etc/ssl/certs/GlobalSign_Root_CA_-_R3.pem ]; then
        trust_flags=(--trust /etc/ssl/certs/GlobalSign_Root_CA_-_R3.pem)
      fi
      [ -n "$TSA_TRUST_PEM" ] && trust_flags+=(--tsa-trust "$TSA_TRUST_PEM")

      if [ "$status" = "PASS" ]; then
        if ! RAYON_NUM_THREADS="$THREADS" "$VERIFY_PROV" "$proof" "$stmt" "$edited" "$claim" "${trust_flags[@]}" "${verify_mode_flags[@]}" "${verify_filter_flags[@]}" > "$prlog" 2>&1 \
            || ! grep -q '^accepted' "$prlog"; then
          status="FAIL_PROVENANCE"
        fi
      fi

      csv_line="$(grep -E '^csv,' "$plog" | tail -n 1 || true)"
      setup_s="$(printf '%s\n' "$csv_line" | awk -F',' '{print $17}')"
      prove_s="$(printf '%s\n' "$csv_line" | awk -F',' '{print $19}')"
      verify_s="$(printf '%s\n' "$csv_line" | awk -F',' '{print $20}')"
      proof_b="$(printf '%s\n' "$csv_line" | awk -F',' '{print $21}')"
      rss_kib="$(printf '%s\n' "$csv_line" | awk -F',' '{print $22}')"
      dmatch="no"
      if [ "$binding" = "hash.boxes" ]; then
        got_box_hashes="$(awk '/^box_digest\[/{print $NF}' "$plog" 2>/dev/null | paste -sd ',' - || true)"
        if [ -n "$got_box_hashes" ] && [ "$got_box_hashes" = "$expected_box_hashes" ]; then
          dmatch="yes"
        else
          [ "$status" = "PASS" ] && status="FAIL_DIGEST"
        fi
      else
        got_digest="$(awk -F': ' '/^digest:/{print $2}' "$plog" 2>/dev/null | tail -n 1 || true)"
        if [ -n "$got_digest" ] && [ "$got_digest" = "$expected_hash" ]; then
          dmatch="yes"
        else
          [ "$status" = "PASS" ] && status="FAIL_DIGEST"
        fi
      fi

      rm -f "$proof" "$stmt" "$edited"

      if [ "$status" != "PASS" ]; then
        FAILURES=$((FAILURES + 1))
        echo "     FAILED ($status); see $plog / $vlog / $prlog" >&2
      else
        echo "     PASS: setup=${setup_s}s prove=${prove_s}s verify=${verify_s}s proof=${proof_b}B rss=${rss_kib}KiB digest=match"
      fi
      echo "${fname},${edit},${cfg},${THREADS},${setup_s},${prove_s},${verify_s},${proof_b},${rss_kib},${dmatch},${status}" >> "$CSV"
    done
  done
done

echo ""
echo "Results CSV: $CSV"
if [ "$FAILURES" -gt 0 ]; then
  echo "check-real.sh: $FAILURES failure(s)." >&2
  exit 1
fi
echo "check-real.sh: ALL CHECKS PASSED."
