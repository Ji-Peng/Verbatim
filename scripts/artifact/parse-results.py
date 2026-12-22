#!/usr/bin/env python3
"""Parse per-run Verbatim evaluation logs (full.sh / check-real.sh) into tidy CSVs.

Reads `*.prove.log` (plus optional sibling `*.prove.time`, `*.verify.log`, `*.verify.time`)
and optional `check-real.sh` compatibility logs (`real-verdicts.tsv` or `*.extract.log` /
`*.check.log`), writes:
  1. a per-run tidy CSV (`--runs-out`, one row per prover invocation),
  2. a medians CSV (`--medians-out`, median per `(platform, image, geometry, edit, mode,
     low_memory)` excluding warm-up runs unless `--include-warmup` is passed), and
  3. an optional compatibility verdicts CSV (`--compat-out`).

Uses Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import re
import statistics
import sys
from typing import Dict, List, Optional, Tuple

RUN_FIELDS = [
    "benchmark",
    "platform",
    "image",
    "geometry",
    "edit",
    "mode",
    "low_memory",
    "rep",
    "is_warmup",
    "setup_s",
    "witness_s",
    "prove_s",
    "total_s",
    "verify_inproc_s",
    "verify_s",
    "proof_bytes",
    "peak_rss_gib",
    "verifier_rss_gib",
    "verified",
    "source_log",
]

MEDIAN_FIELDS = [
    "benchmark",
    "platform",
    "image",
    "geometry",
    "edit",
    "mode",
    "low_memory",
    "n_runs",
    "setup_s",
    "witness_s",
    "prove_s",
    "total_s",
    "verify_inproc_s",
    "verify_s",
    "proof_bytes",
    "peak_rss_gib",
    "verifier_rss_gib",
]

COMPAT_FIELDS = [
    "file",
    "geometry",
    "binding",
    "extract_claim",
    "check_only",
    "digest",
    "resize2",
    "verdict",
    "reason",
]

RE_META = re.compile(r"^#\s*([a-zA-Z0-9_-]+)\s*:\s*(.+?)\s*$")
RE_FILE = re.compile(r"^file:\s*(.+?)\s*$")
RE_MODE = re.compile(r"^mode:\s*(\S+)\s*$")
RE_IMAGE = re.compile(r"^image:\s*(\d+x\d+)\s+(\S+)")
RE_EDIT = re.compile(r"^edit:\s*(.+?)(?:\s+\(published:|\s*$)")
RE_SETUP = re.compile(r"^setup:\s*([0-9.]+)\s*s\b")
RE_WITNESS = re.compile(r"^witness generation:\s*([0-9.]+)\s*s\b")
RE_PROVE = re.compile(r"^prove:\s*([0-9.]+)\s*s\b")
RE_VERIFY_INPROC = re.compile(r"^verify:\s*([0-9.]+)\s*s\s*\(([^)]+)\)")
RE_VERIFY_CLI = re.compile(r"^verify \(setup included\):\s*([0-9.]+)\s*s\b")
RE_PROOF_BYTES = re.compile(r"^proof bytes:\s*(\d+)\b")
RE_PEAK_RSS_LOG = re.compile(r"^peak RSS:\s*(\d+)\s*KiB\b")
RE_TIME_RSS = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")
RE_LM_TOKEN = re.compile(r"(?:^|[/_-])lm([0-3])(?:$|[/_.-])", re.IGNORECASE)
RE_TAG_REP = re.compile(r"^(?P<stem>.+?)_(?P<edit>crop|grayscale|redact|rotate90|crophalfscale|cropresize|halfscaletone|halfscale|scale4|scale8|tone|requant|resize|downscale)_(?P<cfg>fast|secure_zk|zk)(?:_(?P<rep>warmup\d+|\d+))?$")


def normalize_edit(edit_desc: str, tag_edit: Optional[str] = None) -> str:
    s = edit_desc.strip().lower()
    # Tags written by full.sh are exact; they take precedence over the free-text description.
    tag_map = {
        "rotate90": "rotate_90",
        "crophalfscale": "crop_halfscale_2",
        "cropresize": "crop_downscale_2",
        "scale4": "scale_4",
        "scale8": "scale_8",
        "tone": "tone_contrast",
        "halfscaletone": "halfscale_tone",
        "requant": "requant_q75",
    }
    if tag_edit in tag_map:
        return tag_map[tag_edit]
    if "rotate(90)" in s or "rotate 90" in s:
        return "rotate_90"
    if "crop" in s and ("halfscale" in s or "half-scale" in s or "half_scale" in s):
        return "crop_halfscale_2"
    if "crop" in s and "resize(1/2" in s:
        return "crop_downscale_2"
    if "tone(" in s and ("halfscale" in s or "half-scale" in s):
        return "halfscale_tone"
    if "tone(" in s:
        return "tone_contrast"
    if "requantize" in s:
        return "requant_q75"
    if "resize(1/4" in s or "resize /4" in s:
        return "scale_4"
    if "resize(1/8" in s or "resize /8" in s:
        return "scale_8"
    if "halfscale" in s or "half-scale" in s or "half_scale" in s or tag_edit == "halfscale":
        return "halfscale_2"
    if s.startswith("resize") or tag_edit in ("resize", "downscale"):
        return "downscale_2"
    if s.startswith("grayscale") or tag_edit == "grayscale":
        return "grayscale"
    if s.startswith("redact") or tag_edit == "redact":
        return "redact_10pct"
    if s.startswith("crop") or tag_edit == "crop":
        m = re.search(r"(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*[,x]\s*(\d+)", s)
        if m:
            w, h = int(m.group(3)), int(m.group(4))
            if w == 64 and h == 64:
                return "crop_64x64"
            if w == 1024 and h == 1024:
                return "crop_1024x1024"
        return "quarter_crop"
    return s.replace(" ", "_") or (tag_edit or "unknown")


def norm_image_stem(image: str) -> str:
    name = pathlib.Path((image or "").strip()).name.lower()
    for ext in (".jpeg", ".jpg"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def infer_benchmark(image: str, geometry: str, edit: str, meta_bench: Optional[str]) -> str:
    if meta_bench:
        return meta_bench.strip().lower()
    stem = norm_image_stem(image)
    if edit == "crop_1024x1024" or (stem.startswith("synth-") and geometry in ("4000x3000", "6000x5000")):
        return "synthetic"
    if stem == "pixel10-1":
        return "headline"
    if stem.startswith("synth-"):
        return "synthetic_12_5mp" if geometry == "3072x4080" else "synthetic"
    return "real"


def parse_time_rss_kib(time_path: pathlib.Path) -> Optional[int]:
    if not time_path.is_file():
        return None
    text = time_path.read_text(encoding="utf-8", errors="replace")
    m = RE_TIME_RSS.search(text)
    return int(m.group(1)) if m else None


def parse_verify_log(verify_path: pathlib.Path) -> Tuple[Optional[float], Optional[bool]]:
    if not verify_path.is_file():
        return None, None
    verify_s: Optional[float] = None
    accepted = False
    for line in verify_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        m = RE_VERIFY_CLI.match(s)
        if m:
            verify_s = float(m.group(1))
        if s == "accepted":
            accepted = True
    return verify_s, accepted


def parse_prove_log(
    log_path: pathlib.Path,
    default_platform: str,
    default_low_memory: Optional[int],
) -> Optional[Dict[str, object]]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    meta: Dict[str, str] = {}
    image_path = ""
    mode = ""
    geometry = ""
    edit_desc = ""
    setup_s: Optional[float] = None
    witness_s: Optional[float] = None
    prove_s: Optional[float] = None
    verify_inproc_s: Optional[float] = None
    inproc_accepted = False
    proof_bytes: Optional[int] = None
    rss_kib_log: Optional[int] = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = RE_META.match(line)
        if m:
            meta[m.group(1).lower().replace("-", "_")] = m.group(2)
            continue
        if (m := RE_FILE.match(line)):
            image_path = m.group(1)
        elif (m := RE_MODE.match(line)):
            mode = m.group(1).lower()
        elif (m := RE_IMAGE.match(line)):
            geometry = m.group(1)
        elif (m := RE_EDIT.match(line)):
            edit_desc = m.group(1)
        elif (m := RE_SETUP.match(line)):
            setup_s = float(m.group(1))
        elif (m := RE_WITNESS.match(line)):
            witness_s = float(m.group(1))
        elif (m := RE_PROVE.match(line)):
            prove_s = float(m.group(1))
        elif (m := RE_VERIFY_INPROC.match(line)):
            verify_inproc_s = float(m.group(1))
            inproc_accepted = m.group(2).strip().lower() == "accepted"
        elif (m := RE_PROOF_BYTES.match(line)):
            proof_bytes = int(m.group(1))
        elif (m := RE_PEAK_RSS_LOG.match(line)):
            rss_kib_log = int(m.group(1))
        elif line.startswith("csv,"):
            parts = line.split(",")
            if len(parts) >= 22:
                if not mode:
                    mode = parts[1].strip().lower()
                if not image_path:
                    image_path = parts[2].strip()
                if not geometry and parts[3].isdigit() and parts[4].isdigit():
                    geometry = f"{parts[3]}x{parts[4]}"
                if setup_s is None and parts[16]:
                    setup_s = float(parts[16])
                if witness_s is None and parts[17]:
                    witness_s = float(parts[17])
                if prove_s is None and parts[18]:
                    prove_s = float(parts[18])
                if verify_inproc_s is None and parts[19]:
                    verify_inproc_s = float(parts[19])
                if proof_bytes is None and parts[20].isdigit():
                    proof_bytes = int(parts[20])
                if rss_kib_log is None and parts[21].isdigit():
                    rss_kib_log = int(parts[21])

    if prove_s is None and setup_s is None:
        return None

    name = log_path.name
    tag = name[:-len(".prove.log")] if name.endswith(".prove.log") else log_path.stem
    tag_edit: Optional[str] = None
    rep = "1"
    is_warmup = False
    m_tag = RE_TAG_REP.match(tag)
    if m_tag:
        tag_edit = m_tag.group("edit")
        if not mode:
            mode = m_tag.group("cfg")
        if not image_path:
            image_path = m_tag.group("stem")
        if m_tag.group("rep"):
            rep = m_tag.group("rep")
            is_warmup = rep.startswith("warmup")

    if "rep" in meta:
        rep = meta["rep"]
        is_warmup = rep.startswith("warmup")

    # Sibling `.prove.time`, `.verify.log`, `.verify.time`.
    prefix = str(log_path)[:-len(".prove.log")] if name.endswith(".prove.log") else str(log_path.with_suffix(""))
    prove_time_rss = parse_time_rss_kib(pathlib.Path(prefix + ".prove.time"))
    verify_cli_s, verify_cli_ok = parse_verify_log(pathlib.Path(prefix + ".verify.log"))
    verifier_rss_kib = parse_time_rss_kib(pathlib.Path(prefix + ".verify.time"))

    rss_kib = prove_time_rss if prove_time_rss is not None else rss_kib_log
    peak_rss_gib = (rss_kib / 1048576.0) if rss_kib is not None else None
    verifier_rss_gib = (verifier_rss_kib / 1048576.0) if verifier_rss_kib is not None else None

    if "platform" in meta:
        platform = meta["platform"]
    else:
        platform = default_platform

    low_memory = 0
    if default_low_memory is not None:
        low_memory = default_low_memory
    elif "low_memory" in meta and meta["low_memory"].isdigit():
        low_memory = int(meta["low_memory"])
    else:
        m_lm = RE_LM_TOKEN.search(str(log_path))
        if m_lm:
            low_memory = int(m_lm.group(1))

    edit = meta.get("edit") or normalize_edit(edit_desc, tag_edit)
    image_name = pathlib.Path(image_path).name if image_path else tag
    benchmark = infer_benchmark(image_name, geometry, edit, meta.get("benchmark"))

    total_s: Optional[float] = None
    if setup_s is not None and witness_s is not None and prove_s is not None:
        total_s = setup_s + witness_s + prove_s

    verify_s = verify_cli_s
    verified = verify_cli_ok if verify_cli_ok is not None else inproc_accepted

    return {
        "benchmark": benchmark,
        "platform": platform,
        "image": image_name,
        "geometry": geometry,
        "edit": edit,
        "mode": mode,
        "low_memory": low_memory,
        "rep": rep,
        "is_warmup": "yes" if is_warmup else "no",
        "setup_s": setup_s,
        "witness_s": witness_s,
        "prove_s": prove_s,
        "total_s": total_s,
        "verify_inproc_s": verify_inproc_s,
        "verify_s": verify_s,
        "proof_bytes": proof_bytes,
        "peak_rss_gib": peak_rss_gib,
        "verifier_rss_gib": verifier_rss_gib,
        "verified": "yes" if verified else "no",
        "source_log": str(log_path),
    }


def fmt_float(val: Optional[float], digits: int = 3) -> str:
    if val is None:
        return ""
    return f"{val:.{digits}f}"


def fmt_int(val: Optional[int]) -> str:
    if val is None:
        return ""
    return str(val)


def compute_medians(rows: List[Dict[str, object]], include_warmup: bool) -> List[Dict[str, str]]:
    groups: Dict[Tuple[str, str, str, str, str, str, int], List[Dict[str, object]]] = {}
    for row in rows:
        if not include_warmup and row["is_warmup"] == "yes":
            continue
        key = (
            str(row["benchmark"]),
            str(row["platform"]),
            norm_image_stem(str(row["image"])),
            str(row["geometry"]),
            str(row["edit"]),
            str(row["mode"]),
            int(row["low_memory"]),
        )
        groups.setdefault(key, []).append(row)

    def med_float(items: List[Dict[str, object]], field: str) -> Optional[float]:
        vals = [float(x[field]) for x in items if x[field] is not None]
        return statistics.median(vals) if vals else None

    def med_int(items: List[Dict[str, object]], field: str) -> Optional[int]:
        vals = [int(x[field]) for x in items if x[field] is not None]
        return int(round(statistics.median(vals))) if vals else None

    out: List[Dict[str, str]] = []
    for key in sorted(groups.keys()):
        benchmark, platform, _img_stem, geometry, edit, mode, lm = key
        items = groups[key]
        image_display = next(
            (str(x["image"]) for x in items if "." in str(x["image"])),
            str(items[0]["image"]),
        )
        setup_m = med_float(items, "setup_s")
        wit_m = med_float(items, "witness_s")
        prove_m = med_float(items, "prove_s")
        total_m = (
            setup_m + wit_m + prove_m
            if (setup_m is not None and wit_m is not None and prove_m is not None)
            else med_float(items, "total_s")
        )
        verify_inproc_m = med_float(items, "verify_inproc_s")
        verify_m = med_float(items, "verify_s")
        proof_b = med_int(items, "proof_bytes")
        rss_m = med_float(items, "peak_rss_gib")
        vrss_m = med_float(items, "verifier_rss_gib")

        out.append(
            {
                "benchmark": benchmark,
                "platform": platform,
                "image": image_display,
                "geometry": geometry,
                "edit": edit,
                "mode": mode,
                "low_memory": str(lm),
                "n_runs": str(len(items)),
                "setup_s": fmt_float(setup_m, 3),
                "witness_s": fmt_float(wit_m, 3),
                "prove_s": fmt_float(prove_m, 3),
                "total_s": fmt_float(total_m, 3),
                "verify_inproc_s": fmt_float(verify_inproc_m, 3),
                "verify_s": fmt_float(verify_m, 2),
                "proof_bytes": fmt_int(proof_b),
                "peak_rss_gib": fmt_float(rss_m, 2),
                "verifier_rss_gib": fmt_float(vrss_m, 2),
            }
        )
    return out


def collect_compat_rows(inputs: List[pathlib.Path]) -> List[Dict[str, str]]:
    compat_rows: List[Dict[str, str]] = []
    seen: set[str] = set()
    for p in inputs:
        if p.is_file() and p.name.endswith(".tsv"):
            candidates = [p]
        elif p.is_dir():
            candidates = sorted(p.rglob("real-verdicts.tsv"))
        else:
            candidates = []
        for tsv in candidates:
            with tsv.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh, delimiter="\t")
                for r in reader:
                    fname = (r.get("file") or "").strip()
                    if not fname or fname in seen:
                        continue
                    seen.add(fname)
                    compat_rows.append({k: (r.get(k) or "").strip() for k in COMPAT_FIELDS})
    return compat_rows


def collect_prove_logs(inputs: List[pathlib.Path]) -> List[pathlib.Path]:
    logs: List[pathlib.Path] = []
    for p in inputs:
        if p.is_file() and p.name.endswith(".prove.log"):
            logs.append(p)
        elif p.is_dir():
            logs.extend(sorted(p.rglob("*.prove.log")))
    return sorted(set(logs))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "inputs",
        nargs="+",
        type=pathlib.Path,
        help="Directories or log files produced by full.sh / check-real.sh",
    )
    ap.add_argument(
        "--runs-out",
        type=pathlib.Path,
        default=pathlib.Path("results/runs.csv"),
        help="Output path for tidy per-run CSV (default: results/runs.csv)",
    )
    ap.add_argument(
        "--medians-out",
        type=pathlib.Path,
        default=pathlib.Path("results/medians.csv"),
        help="Output path for aggregated medians CSV (default: results/medians.csv)",
    )
    ap.add_argument(
        "--compat-out",
        type=pathlib.Path,
        default=None,
        help="Optional output path for normalized compatibility verdicts CSV",
    )
    ap.add_argument(
        "--platform",
        default="local",
        help="Generic platform label when not embedded in logs (e.g. 'EPYC 9755 8c (AVX-512)')",
    )
    ap.add_argument(
        "--low-memory",
        type=int,
        default=None,
        help="Override low-memory level (0-3) for all parsed logs",
    )
    ap.add_argument(
        "--include-warmup",
        action="store_true",
        help="Include warmup runs when computing medians",
    )
    args = ap.parse_args(argv)

    prove_logs = collect_prove_logs(args.inputs)
    runs: List[Dict[str, object]] = []
    for log_path in prove_logs:
        parsed = parse_prove_log(log_path, args.platform, args.low_memory)
        if parsed is not None:
            runs.append(parsed)

    compat_rows = collect_compat_rows(args.inputs)

    if not runs and not compat_rows:
        print("parse-results.py: no *.prove.log or real-verdicts.tsv files found.", file=sys.stderr)
        return 1

    if runs:
        args.runs_out.parent.mkdir(parents=True, exist_ok=True)
        with args.runs_out.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=RUN_FIELDS)
            w.writeheader()
            for r in runs:
                w.writerow(
                    {
                        "benchmark": r["benchmark"],
                        "platform": r["platform"],
                        "image": r["image"],
                        "geometry": r["geometry"],
                        "edit": r["edit"],
                        "mode": r["mode"],
                        "low_memory": r["low_memory"],
                        "rep": r["rep"],
                        "is_warmup": r["is_warmup"],
                        "setup_s": fmt_float(r["setup_s"], 3),
                        "witness_s": fmt_float(r["witness_s"], 3),
                        "prove_s": fmt_float(r["prove_s"], 3),
                        "total_s": fmt_float(r["total_s"], 3),
                        "verify_inproc_s": fmt_float(r["verify_inproc_s"], 3),
                        "verify_s": fmt_float(r["verify_s"], 3),
                        "proof_bytes": fmt_int(r["proof_bytes"]),
                        "peak_rss_gib": fmt_float(r["peak_rss_gib"], 3),
                        "verifier_rss_gib": fmt_float(r["verifier_rss_gib"], 3),
                        "verified": r["verified"],
                        "source_log": r["source_log"],
                    }
                )

        medians = compute_medians(runs, include_warmup=args.include_warmup)
        args.medians_out.parent.mkdir(parents=True, exist_ok=True)
        with args.medians_out.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=MEDIAN_FIELDS)
            w.writeheader()
            w.writerows(medians)

        print(
            f"parse-results.py: parsed {len(runs)} run(s) -> {args.runs_out}, "
            f"{len(medians)} median group(s) -> {args.medians_out}"
        )

    if compat_rows and args.compat_out is not None:
        args.compat_out.parent.mkdir(parents=True, exist_ok=True)
        with args.compat_out.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COMPAT_FIELDS)
            w.writeheader()
            w.writerows(compat_rows)
        print(f"parse-results.py: wrote {len(compat_rows)} compatibility row(s) -> {args.compat_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
