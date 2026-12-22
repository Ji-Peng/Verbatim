#!/usr/bin/env python3
"""Compare measured Verbatim medians against reference-results/expected.csv.

Checks every matched `(platform, image, geometry, edit, mode, low_memory)` row using:
  - timing tolerance: +/-25% by default (`--time-tol`) on setup_s, witness_s, prove_s,
    total_s, verify_s;
  - memory tolerance: +/-15% by default (`--rss-tol`) on peak_rss_gib;
  - deterministic invariant: exact match on proof_bytes.

Because `proof_bytes` and proving cost depend on the exact input JPEG's covered byte
length and entropy stream (not just `WxH`), rows are keyed by normalized `image` stem as
well as `geometry`, preventing public inputs (`synth-3072x4080-{420,422}.jpg`,
`pixel10-2025jul-single.jpg`) from colliding with `pixel10-1.jpg` reference rows.

Prints a PASS/FAIL/NO_REF table per row and exits 0 iff no checked row fails.
Uses Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
from typing import Dict, List, Optional, Tuple

TIME_COLS = ("setup_s", "witness_s", "prove_s", "total_s", "verify_s")
RSS_COLS = ("peak_rss_gib",)

EDIT_ALIASES = {
    "crop": "quarter_crop",
    "quarter-crop": "quarter_crop",
    "64x64": "crop_64x64",
    "redact": "redact_10pct",
    "rotate90": "rotate_90",
    "rotate-90": "rotate_90",
    "halfscale": "halfscale_2",
    "half-scale": "halfscale_2",
    "half_scale": "halfscale_2",
    "halfscale2": "halfscale_2",
    "downscale_halfscale": "halfscale_2",
    "crophalfscale": "crop_halfscale_2",
    "crop-halfscale": "crop_halfscale_2",
    "cropresize": "crop_downscale_2",
    "crop-resize": "crop_downscale_2",
    "resize": "downscale_2",
    "resize2": "downscale_2",
    "downscale": "downscale_2",
    "scale4": "scale_4",
    "scale8": "scale_8",
    "tone": "tone_contrast",
    "halfscaletone": "halfscale_tone",
    "requant": "requant_q75",
    "requantize": "requant_q75",
}


def is_todo_row(row: Dict[str, str]) -> bool:
    if (row.get("n_runs") or "").strip().upper().startswith("TODO"):
        return True
    return not any((row.get(c) or "").strip() for c in (*TIME_COLS, *RSS_COLS, "proof_bytes"))


def norm_edit(e: str) -> str:
    s = (e or "").strip().lower()
    return EDIT_ALIASES.get(s, s)


def norm_image(img: str) -> str:
    name = pathlib.Path((img or "").strip()).name.lower()
    for ext in (".jpeg", ".jpg"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def row_key(row: Dict[str, str], ignore_platform: bool) -> Tuple[str, str, str, str, str, int]:
    plat = "*" if ignore_platform else (row.get("platform") or "").strip()
    img = norm_image(row.get("image") or "")
    geom = (row.get("geometry") or "").strip()
    edit = norm_edit(row.get("edit") or "")
    mode = (row.get("mode") or "").strip().lower()
    lm = int((row.get("low_memory") or "0").strip() or "0")
    return (plat, img, geom, edit, mode, lm)


def geom_key(row: Dict[str, str], ignore_platform: bool) -> Tuple[str, str, str, str, int]:
    plat = "*" if ignore_platform else (row.get("platform") or "").strip()
    geom = (row.get("geometry") or "").strip()
    edit = norm_edit(row.get("edit") or "")
    mode = (row.get("mode") or "").strip().lower()
    lm = int((row.get("low_memory") or "0").strip() or "0")
    return (plat, geom, edit, mode, lm)


def load_csv(path: pathlib.Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(fh)]


def rel_err(meas: float, exp: float) -> float:
    if exp == 0.0:
        return 0.0 if meas == 0.0 else float("inf")
    return (meas - exp) / exp


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--measured",
        type=pathlib.Path,
        default=pathlib.Path("results/medians.csv"),
        help="Measured medians CSV from parse-results.py (default: results/medians.csv)",
    )
    ap.add_argument(
        "--expected",
        type=pathlib.Path,
        default=pathlib.Path("reference-results/expected.csv"),
        help="Reference expected CSV (default: reference-results/expected.csv)",
    )
    ap.add_argument(
        "--time-tol",
        type=float,
        default=0.25,
        help="Relative tolerance for timing metrics (default: 0.25 = +/-25%%)",
    )
    ap.add_argument(
        "--rss-tol",
        type=float,
        default=0.15,
        help="Relative tolerance for peak RSS (default: 0.15 = +/-15%%)",
    )
    ap.add_argument(
        "--ignore-platform",
        action="store_true",
        help="Match rows by (image, geometry, edit, mode, low_memory) ignoring platform name (first matching reference row)",
    )
    ap.add_argument(
        "--strict-missing",
        action="store_true",
        help="Fail if any measured row has no matching reference row",
    )
    args = ap.parse_args(argv)

    if not args.measured.is_file():
        print(f"check-expected.py: missing measured CSV: {args.measured}", file=sys.stderr)
        return 2
    if not args.expected.is_file():
        print(f"check-expected.py: missing expected CSV: {args.expected}", file=sys.stderr)
        return 2

    expected_rows = load_csv(args.expected)
    measured_rows = load_csv(args.measured)

    expected_map: Dict[Tuple[str, str, str, str, str, int], Dict[str, str]] = {}
    geom_images: Dict[Tuple[str, str, str, str, int], List[str]] = {}
    for r in expected_rows:
        k = row_key(r, args.ignore_platform)
        expected_map.setdefault(k, r)
        gk = geom_key(r, args.ignore_platform)
        img_label = (r.get("image") or "").strip()
        if img_label and img_label not in geom_images.setdefault(gk, []):
            geom_images[gk].append(img_label)

    header = (
        f"{'platform':<27} {'image':<26} {'geom':<10} {'edit':<14} {'mode':<5} {'lm':>2} "
        f"{'prove_s (diff)':<18} {'rss_gib (diff)':<16} {'proof_B':<10} {'status':<8} detail"
    )
    print(header)
    print("-" * len(header))

    passed = 0
    failed = 0
    unmatched = 0

    for mrow in measured_rows:
        k = row_key(mrow, args.ignore_platform)
        erow = expected_map.get(k)
        if erow is None and not args.ignore_platform:
            erow = expected_map.get(("*", k[1], k[2], k[3], k[4], k[5]))
        plat = mrow.get("platform", "")
        img_disp = pathlib.Path(mrow.get("image") or "-").name or "-"
        geom = mrow.get("geometry", "")
        edit = norm_edit(mrow.get("edit", ""))
        mode = mrow.get("mode", "")
        lm = int(mrow.get("low_memory", "0") or "0")

        if erow is None or is_todo_row(erow):
            unmatched += 1
            status = "FAIL" if args.strict_missing else "NO_REF"
            if args.strict_missing:
                failed += 1
            if erow is not None and is_todo_row(erow):
                reason = "TODO: awaiting reference measurement"
            else:
                other_imgs = geom_images.get(geom_key(mrow, args.ignore_platform), [])
                if not other_imgs and not args.ignore_platform:
                    other_imgs = geom_images.get(("*", geom, edit, mode.lower(), lm), [])
                if other_imgs:
                    reason = f"no reference for {img_disp} ({geom} ref is {', '.join(other_imgs)})"
                else:
                    reason = "no matching reference row"
            mp = mrow.get("proof_bytes", "") or "-"
            prove_disp = f"{float(mrow['prove_s']):.3f}" if mrow.get("prove_s") else "-"
            rss_disp = f"{float(mrow['peak_rss_gib']):.2f}" if mrow.get("peak_rss_gib") else "-"
            print(
                f"{plat:<27} {img_disp:<26} {geom:<10} {edit:<14} {mode:<5} {lm:>2} "
                f"{prove_disp:<18} {rss_disp:<16} {mp:<10} {status:<8} {reason}"
            )
            continue

        issues: List[str] = []

        for col in TIME_COLS:
            mv, ev = mrow.get(col, ""), erow.get(col, "")
            if mv and ev:
                m_f, e_f = float(mv), float(ev)
                err = rel_err(m_f, e_f)
                if abs(err) > args.time_tol:
                    issues.append(f"{col} {m_f:.3f} vs {e_f:.3f} ({err:+.1%})")

        for col in RSS_COLS:
            mv, ev = mrow.get(col, ""), erow.get(col, "")
            if mv and ev:
                m_f, e_f = float(mv), float(ev)
                err = rel_err(m_f, e_f)
                if abs(err) > args.rss_tol:
                    issues.append(f"{col} {m_f:.2f} vs {e_f:.2f} ({err:+.1%})")

        mp, ep = mrow.get("proof_bytes", ""), erow.get("proof_bytes", "")
        proof_disp = "-"
        if mp and ep:
            mi, ei = int(mp), int(ep)
            if mi == ei:
                proof_disp = f"{mi} (ok)"
            else:
                proof_disp = f"{mi}!=ref"
                issues.append(f"proof_bytes {mi} != expected {ei}")
        elif mp:
            proof_disp = mp

        prove_disp = "-"
        if mrow.get("prove_s") and erow.get("prove_s"):
            err = rel_err(float(mrow["prove_s"]), float(erow["prove_s"]))
            prove_disp = f"{float(mrow['prove_s']):.3f} ({err:+.1%})"
        elif mrow.get("prove_s"):
            prove_disp = f"{float(mrow['prove_s']):.3f}"

        rss_disp = "-"
        if mrow.get("peak_rss_gib") and erow.get("peak_rss_gib"):
            err = rel_err(float(mrow["peak_rss_gib"]), float(erow["peak_rss_gib"]))
            rss_disp = f"{float(mrow['peak_rss_gib']):.2f} ({err:+.1%})"
        elif mrow.get("peak_rss_gib"):
            rss_disp = f"{float(mrow['peak_rss_gib']):.2f}"

        if issues:
            failed += 1
            status = "FAIL"
            detail = "; ".join(issues)
        else:
            passed += 1
            status = "PASS"
            detail = "within tolerance"

        print(
            f"{plat:<27} {img_disp:<26} {geom:<10} {edit:<14} {mode:<5} {lm:>2} "
            f"{prove_disp:<18} {rss_disp:<16} {proof_disp:<10} {status:<8} {detail}"
        )

    print("-" * len(header))
    print(
        f"Summary: {passed} PASS, {failed} FAIL, {unmatched} NO_REF "
        f"(tolerances: time +/-{args.time_tol:.0%}, RSS +/-{args.rss_tol:.0%}, proof_bytes exact)"
    )
    if failed > 0 or (passed == 0 and unmatched == 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
