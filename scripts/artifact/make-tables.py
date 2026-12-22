#!/usr/bin/env python3
"""Regenerate Verbatim's paper evaluation tables as LaTeX fragments from tidy CSVs.

Reads a medians CSV (from `parse-results.py` or `reference-results/expected.csv`) and an
optional compatibility verdicts CSV/TSV (from `check-real.sh` / `parse-results.py`), and
writes LaTeX `talltblr` table fragments into `--out-dir` (default: `results/tables/`),
matching the column layouts of `sections/08-evaluation.tex` and `sections/C2-evaluation.tex`:
  - `tab-edits.tex`      (Table: End-to-end 12.5 MP performance across tiers & edits)
  - `tab-platforms.tex`  (Table: Evaluated x86-64 hardware and ISA tiers)
  - `tab-memory.tex`     (Table: Zero-knowledge low-memory levels)
  - `tab-synthetic.tex`  (Table: Cross-paper synthetic 4:2:0 crop scaling)
  - `tab-compat.tex`     (Table: Compatibility across public C2PA camera JPEGs)

Uses Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
from typing import Dict, List, Optional, Tuple

PLATFORM_ORDER = {
    "EPYC 9755 8c (AVX-512)": 0,
    "EPYC 9755 8c (AVX2+VPCLMUL)": 1,
    "EPYC 7763 8c (AVX2)": 2,
    "EPYC 7763 16c (AVX2)": 10,
    "EPYC 9355 16c (AVX2+VPCLMUL)": 11,
    "EPYC 9355 16c (AVX-512)": 12,
    "EPYC 9755 16c (AVX-512)": 13,
}

EDIT_ORDER = {
    "quarter_crop": 0,
    "crop_64x64": 1,
    "grayscale": 2,
    "redact_10pct": 3,
    "rotate_90": 4,
    "halfscale_2": 5,
    "downscale_2": 6,
    "scale_4": 7,
    "scale_8": 8,
    "tone_contrast": 9,
    "crop_halfscale_2": 10,
    "crop_downscale_2": 11,
    "halfscale_tone": 12,
    "requant_q75": 13,
}

PLATFORM_LATEX = {
    "EPYC 9755 8c (AVX-512)": "EPYC 9755 (AVX-512)",
    "EPYC 9755 8c (AVX2+VPCLMUL)": r"EPYC 9755 (AVX2+\texttt{VPCLMULQDQ})",
    "EPYC 7763 8c (AVX2)": "EPYC 7763 (AVX2)",
    "EPYC 7763 16c (AVX2)": "EPYC 7763 (AVX2)",
    "EPYC 9355 16c (AVX2+VPCLMUL)": r"EPYC 9355 (AVX2+\texttt{VPCLMUL})",
    "EPYC 9355 16c (AVX-512)": "EPYC 9355 (AVX-512)",
    "EPYC 9755 16c (AVX-512)": "EPYC 9755 (AVX-512)",
}

PLATFORM_SPECS = {
    "EPYC 9755 8c (AVX-512)": ("EPYC 9755", "Zen~5", r"AVX-512, \texttt{VPCLMUL}, \texttt{GFNI}", r"$8/12$ DDR5"),
    "EPYC 9755 8c (AVX2+VPCLMUL)": ("EPYC 9755", "Zen~5", r"AVX2 + \texttt{VPCLMULQDQ}", r"$8/12$ DDR5"),
    "EPYC 7763 8c (AVX2)": ("EPYC 7763", "Zen~3", "AVX2 (native)", r"$8/8$ DDR4"),
    "EPYC 7763 16c (AVX2)": ("EPYC 7763", "Zen~3", "AVX2 (native)", r"$8/8$ DDR4"),
    "EPYC 9355 16c (AVX2+VPCLMUL)": ("EPYC 9355", "Zen~5", r"AVX2 + \texttt{VPCLMULQDQ}", r"$2/12$ DDR5"),
    "EPYC 9355 16c (AVX-512)": ("EPYC 9355", "Zen~5", r"AVX-512, \texttt{VPCLMUL}, \texttt{GFNI}", r"$2/12$ DDR5"),
    "EPYC 9755 16c (AVX-512)": ("EPYC 9755", "Zen~5", r"AVX-512, \texttt{VPCLMUL}, \texttt{GFNI}", r"$8/12$ DDR5"),
}

EDIT_LATEX = {
    "quarter_crop": "Quarter crop",
    "crop_64x64": r"$64{\times}64$ crop",
    "grayscale": "Grayscale",
    "redact_10pct": r"$10\%$ redaction",
    "rotate_90": r"Rotate $90^\circ$",
    "halfscale_2": r"$2\times$ downscale (half-scale)",
    "downscale_2": r"$2\times$ downscale (RGB box)",
    "scale_4": r"$4\times$ downscale (scaled IDCT)",
    "scale_8": r"$8\times$ downscale (scaled IDCT)",
    "tone_contrast": r"Tone curve (contrast $3/2$)",
    "crop_halfscale_2": r"Crop + $2\times$ (half-scale)",
    "crop_downscale_2": r"Crop + $2\times$ (RGB box)",
    "halfscale_tone": r"$2\times$ (half-scale) + tone",
    "requant_q75": "Requantize Q75",
    "crop_1024x1024": r"$1024{\times}1024$ crop",
}

MEMORY_EDIT_LATEX = {
    "quarter_crop": "Quarter crop",
    "halfscale_2": r"$2\times$ downscale (half-scale)",
    "downscale_2": r"$2\times$ downscale (RGB box)",
}

GEOM_LATEX = {
    "4000x3000": r"$12\,\text{MP}$ ($4\text{k}{\times}3\text{k}$)",
    "6000x5000": r"$30\,\text{MP}$ ($6\text{k}{\times}5\text{k}$)",
}


def latex_escape(s: str) -> str:
    return s.replace("\\", r"\textbackslash ").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def fmt_num(val: str, digits: int) -> str:
    val = (val or "").strip()
    if not val:
        return r"\text{--}"
    return f"${float(val):.{digits}f}$"


def fmt_kb(proof_bytes: str) -> str:
    proof_bytes = (proof_bytes or "").strip()
    if not proof_bytes:
        return r"\text{--}"
    kb = int(round(int(proof_bytes) / 1000.0))
    return f"${kb}$"


def platform_label_tex(platform: str, lm: int) -> str:
    base = PLATFORM_LATEX.get(platform, latex_escape(platform))
    if lm > 0:
        if base.endswith(")"):
            return f"{base[:-1]}, LM={lm})"
        return f"{base} (LM={lm})"
    return base


def read_csv_rows(path: pathlib.Path) -> List[Dict[str, str]]:
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8", newline="") as fh:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(fh, delimiter=delim)]


def select_headline_rows(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    exact = [r for r in rows if r.get("benchmark") == "headline"]
    if exact:
        return exact
    return [r for r in rows if r.get("benchmark", "headline") != "synthetic"]


def render_tab_edits(rows: List[Dict[str, str]]) -> Optional[str]:
    headline = select_headline_rows(rows)
    if not headline:
        return None

    # Pair zk and clear (fast) rows per (platform, image, geometry, edit, low_memory).
    paired: Dict[Tuple[str, str, str, str, int], Dict[str, Dict[str, str]]] = {}
    for r in headline:
        key = (
            r["platform"],
            r.get("image", ""),
            r.get("geometry", ""),
            r["edit"],
            int(r.get("low_memory", "0") or "0"),
        )
        paired.setdefault(key, {})[r["mode"]] = r

    distinct_images = {k[1] for k in paired.keys() if k[1]}

    def sort_key(
        item: Tuple[Tuple[str, str, str, str, int], Dict[str, Dict[str, str]]]
    ) -> Tuple[int, str, str, int, int, str]:
        (plat, img, _geom, edit, lm), _ = item
        return (
            PLATFORM_ORDER.get(plat, 99),
            plat,
            img,
            lm,
            EDIT_ORDER.get(edit, 99),
            edit,
        )

    body_lines: List[str] = []
    for (plat, img, _geom, edit, lm), modes in sorted(paired.items(), key=sort_key):
        zk = modes.get("zk")
        clear = modes.get("fast") or modes.get("secure_zk")
        primary = zk or clear
        assert primary is not None
        p_tex = platform_label_tex(plat, lm)
        e_tex = EDIT_LATEX.get(edit, latex_escape(edit))
        if len(distinct_images) > 1 and img:
            if img.endswith("-422.jpg") or img.endswith("-422"):
                e_tex = f"{e_tex} ($4{{:}}2{{:}}2$)"
            elif img.endswith("-420.jpg") or img.endswith("-420"):
                e_tex = f"{e_tex} ($4{{:}}2{{:}}0$)"
            else:
                e_tex = f"{e_tex} (\\texttt{{{latex_escape(img)}}})"
        setup_s = fmt_num(primary.get("setup_s", ""), 3)
        wit_s = fmt_num(primary.get("witness_s", ""), 3)
        prove_zk = fmt_num(zk.get("prove_s", ""), 3) if zk else r"\text{--}"
        prove_clear = fmt_num(clear.get("prove_s", ""), 3) if clear else r"\text{--}"
        total_zk = fmt_num(zk.get("total_s", ""), 3) if zk else r"\text{--}"
        verify_s = fmt_num(primary.get("verify_s", ""), 2)
        rss_zk = fmt_num(zk.get("peak_rss_gib", ""), 2) if zk else fmt_num(primary.get("peak_rss_gib", ""), 2)
        body_lines.append(
            f"    {p_tex} & {e_tex} & {setup_s} & {wit_s} & {prove_zk} & {prove_clear} & {total_zk} & {verify_s} & {rss_zk} \\\\"
        )

    lines = [
        "% Auto-generated by scripts/artifact/make-tables.py",
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \begin{talltblr}[",
        r"    caption = {End-to-end $12.5\,\text{MP}$ performance across x86-64 tiers and edits ($8$ cores, $16$ threads, medians of $5$ runs; s, GiB).},",
        r"    label = {tab:edits},",
        r"    remark{Note} = {Total ZK = Setup + Wit.\ + Prove ZK; Verify = standalone \texttt{verify-edit} wall time (setup included); LM=3 sets \texttt{FLOCK\_LOW\_MEMORY=3}.},",
        r"  ]{",
        r"    width = \linewidth,",
        r"    colsep = 3.2pt,",
        r"    colspec = {X[1.82,l] X[1.56,l] X[0.64,r] X[0.60,r] X[0.82,r] X[0.74,r] X[0.80,r] X[0.72,r] X[0.78,r]},",
        r"    row{1} = {font=\bfseries},",
        r"    rows = {valign=m},",
        r"    hline{1,2,Z} = {1pt},",
        r"  }",
        r"    Platform (Build) & Edit & Setup & Wit. & Prove ZK & Clear & Total ZK & Verify & RSS ZK \\",
        *body_lines,
        r"  \end{talltblr}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def render_tab_platforms(rows: List[Dict[str, str]]) -> Optional[str]:
    seen = sorted(
        {r["platform"] for r in rows if r.get("platform")},
        key=lambda p: (PLATFORM_ORDER.get(p, 99), p),
    )
    if not seen:
        return None
    body_lines: List[str] = []
    for plat in seen:
        if plat in PLATFORM_SPECS:
            cpu, arch, isa, mem = PLATFORM_SPECS[plat]
        else:
            cpu, arch, isa, mem = latex_escape(plat), "--", "native", "--"
        body_lines.append(f"    {cpu} & {arch} & {isa} & {mem} \\\\")

    lines = [
        "% Auto-generated by scripts/artifact/make-tables.py",
        r"\begin{table}[t]",
        r"  \centering",
        r"  \begin{talltblr}[",
        r"    caption = {Evaluated x86-64 hardware and ISA tiers ($8$ cores, $16$ threads).},",
        r"    label = {tab:platforms},",
        r"  ]{",
        r"    width = \linewidth,",
        r"    colsep = 2.6pt,",
        r"    colspec = {X[1.06,l] X[0.56,l] X[2.12,l] X[0.96,r]},",
        r"    row{1} = {font=\bfseries},",
        r"    rows = {valign=m},",
        r"    hline{1,2,Z} = {1pt},",
        r"  }",
        r"    CPU & Arch. & Build ISA & Memory \\",
        *body_lines,
        r"  \end{talltblr}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def render_tab_memory(rows: List[Dict[str, str]]) -> Optional[str]:
    zk_rows = [r for r in select_headline_rows(rows) if r.get("mode") == "zk"]
    # Find (platform, image, geometry, edit) tuples that have at least one low_memory > 0 row.
    lm_tuples = {
        (r["platform"], r.get("image", ""), r.get("geometry", ""), r["edit"])
        for r in zk_rows
        if int(r.get("low_memory", "0") or "0") > 0
    }
    if not lm_tuples:
        return None
    selected = [
        r
        for r in zk_rows
        if (r["platform"], r.get("image", ""), r.get("geometry", ""), r["edit"]) in lm_tuples
    ]
    selected.sort(
        key=lambda r: (
            PLATFORM_ORDER.get(r["platform"], 99),
            r["platform"],
            r.get("image", ""),
            EDIT_ORDER.get(r["edit"], 99),
            r["edit"],
            int(r.get("low_memory", "0") or "0"),
        )
    )
    body_lines: List[str] = []
    for r in selected:
        edit_tex = MEMORY_EDIT_LATEX.get(r["edit"], EDIT_LATEX.get(r["edit"], latex_escape(r["edit"])))
        lvl = int(r.get("low_memory", "0") or "0")
        body_lines.append(
            f"    {edit_tex} & ${lvl}$ & {fmt_num(r.get('setup_s', ''), 3)} & "
            f"{fmt_num(r.get('prove_s', ''), 3)} & {fmt_num(r.get('peak_rss_gib', ''), 2)} \\\\"
        )

    lines = [
        "% Auto-generated by scripts/artifact/make-tables.py",
        r"\begin{table}[t]",
        r"  \centering",
        r"  \begin{talltblr}[",
        r"    caption = {Zero-knowledge low-memory levels at $12.5\,\text{MP}$ (s, GiB).},",
        r"    label = {tab:memory},",
        r"  ]{",
        r"    width = \linewidth,",
        r"    colsep = 3.0pt,",
        r"    colspec = {X[1.84,l] X[0.44,r] X[0.72,r] X[0.76,r] X[0.78,r]},",
        r"    row{1} = {font=\bfseries},",
        r"    rows = {valign=m},",
        r"    hline{1,2,Z} = {1pt},",
        r"  }",
        r"    Circuit / Edit & Lvl & Setup & Prove & RSS \\",
        *body_lines,
        r"  \end{talltblr}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def render_tab_synthetic(rows: List[Dict[str, str]]) -> Optional[str]:
    synth = [r for r in rows if r.get("benchmark") == "synthetic"]
    if not synth:
        return None
    mode_order = {"zk": 0, "fast": 1, "secure_zk": 2}
    geom_order = {"4000x3000": 0, "6000x5000": 1}
    synth.sort(
        key=lambda r: (
            geom_order.get(r.get("geometry", ""), 99),
            r.get("geometry", ""),
            mode_order.get(r.get("mode", ""), 99),
        )
    )
    body_lines: List[str] = []
    for r in synth:
        geom = r.get("geometry", "")
        g_tex = GEOM_LATEX.get(geom, latex_escape(geom))
        m_tex = "ZK" if r.get("mode") == "zk" else "Clear"
        body_lines.append(
            f"    {g_tex} & {m_tex} & {fmt_num(r.get('setup_s', ''), 3)} & "
            f"{fmt_num(r.get('witness_s', ''), 3)} & {fmt_num(r.get('prove_s', ''), 3)} & "
            f"{fmt_kb(r.get('proof_bytes', ''))} & {fmt_num(r.get('peak_rss_gib', ''), 2)} \\\\"
        )

    lines = [
        "% Auto-generated by scripts/artifact/make-tables.py",
        r"\begin{table}[t]",
        r"  \centering",
        r"  \begin{talltblr}[",
        r"    caption = {Cross-paper synthetic $4{:}2{:}0$ crop scaling (s, KB, GiB).},",
        r"    label = {tab:synthetic},",
        r"    remark{Note} = {$8$ EPYC~9755 cores in one CCD, shared cross-paper crop, Q75 medians ($n = 5$).},",
        r"  ]{",
        r"    width = \linewidth,",
        r"    colsep = 2.2pt,",
        r"    colspec = {X[1.36,l] X[0.54,l] X[0.64,r] X[0.58,r] X[0.64,r] X[0.58,r] X[0.62,r]},",
        r"    row{1} = {font=\bfseries},",
        r"    rows = {valign=m},",
        r"    hline{1,2,Z} = {1pt},",
        r"  }",
        r"    Geometry & Mode & Setup & Wit. & Prove & Proof & RSS \\",
        *body_lines,
        r"  \end{talltblr}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def compat_group(fname: str) -> Tuple[int, str]:
    f = fname.lower()
    if f.startswith("pixel10"):
        return (0, "Pixel 10 series")
    if f.startswith("canon-"):
        return (1, "Canon EOS R1")
    if f.startswith("nikon-"):
        return (2, "Nikon Z6 III, Z 9")
    if f.startswith("truepic-"):
        return (3, "Truepic Lens")
    if f.startswith(("sony-", "fujifilm-", "leica-m11p-captureone")):
        return (4, "Sony, Fuji, Leica C1")
    if f.startswith("leica-m11p-fw"):
        return (5, "Leica M11-P (CC0)")
    if f.startswith("apple-"):
        return (6, "iPhone 12 mini (IPTC)")
    if f.startswith("dw-vita"):
        return (7, "DW VITA")
    return (99, latex_escape(fname))


def render_tab_compat(compat_rows: List[Dict[str, str]]) -> Optional[str]:
    if not compat_rows:
        return None
    grouped: Dict[Tuple[int, str], List[Dict[str, str]]] = {}
    for r in compat_rows:
        grouped.setdefault(compat_group(r["file"]), []).append(r)

    total_files = len(compat_rows)
    accepted_rows = [r for r in compat_rows if r.get("verdict") == "ACCEPTED"]
    total_pass = len(accepted_rows)
    halfscale_pass = sum(1 for r in accepted_rows if r.get("resize2") in ("pass", "halfscale"))
    box_pass = sum(1 for r in accepted_rows if r.get("resize2") in ("pass", "box"))

    body_lines: List[str] = []
    for (_ord, label), items in sorted(grouped.items()):
        n = len(items)
        n_pass = sum(1 for x in items if x.get("verdict") == "ACCEPTED")
        bindings = {x.get("binding", "") for x in items}
        binding_parts: List[str] = []
        if "hash.data" in bindings:
            binding_parts.append(r"\texttt{data}")
        if "multi-asset" in bindings:
            binding_parts.append(r"\texttt{multi}")
        if "hash.boxes" in bindings:
            binding_parts.append(r"\texttt{boxes}")
        binding_tex = ", ".join(binding_parts) or "--"
        if label == "Canon EOS R1" or label == "Leica M11-P (CC0)":
            binding_tex = r"\texttt{data} (int.)"
        elif label == "Truepic Lens":
            binding_tex = r"\texttt{data} (\texttt{SOI})"

        if n_pass == n:
            verdict_tex = f"Pass (${n_pass}/{n}$)"
        else:
            reasons = " ".join(x.get("reason", "") for x in items).lower()
            if "digest mismatch" in reasons:
                verdict_tex = "Modified file"
            elif "invalid c2pa" in reasons or "invalid cose" in reasons or "signature" in reasons:
                verdict_tex = "Invalid COSE sig"
            elif "dri" in reasons and "dht" in reasons:
                verdict_tex = r"Reject (\texttt{DRI}/\texttt{DHT})"
            elif "dri" in reasons:
                verdict_tex = r"Reject (\texttt{DRI})"
            elif "dht" in reasons and "sof2" in reasons:
                verdict_tex = r"Reject (\texttt{DHT}/\texttt{SOF2})"
            elif "dht" in reasons:
                verdict_tex = r"Reject (\texttt{DHT})"
            elif "sof2" in reasons:
                verdict_tex = r"Reject (\texttt{SOF2})"
            else:
                verdict_tex = f"Reject (${n - n_pass}/{n}$)"

        body_lines.append(f"    {label} & ${n}$ & {binding_tex} & {verdict_tex} \\\\")

    note_resize = (
        f"half-scale ${halfscale_pass}/{total_pass}$, RGB box ${box_pass}/{total_pass}$."
        if total_pass
        else "See \\texttt{real-verdicts.tsv} for per-file details."
    )
    lines = [
        "% Auto-generated by scripts/artifact/make-tables.py",
        r"\begin{table}[t]",
        r"  \centering",
        r"  \begin{talltblr}[",
        f"    caption = {{Compatibility across ${total_files}$ public C2PA camera JPEGs.}},",
        r"    label = {tab:compat},",
        f"    remark{{Note}} = {{${total_pass}/{total_files}$ pass coeff.; {note_resize}}},",
        r"  ]{",
        r"    width = \linewidth,",
        r"    colsep = 2.6pt,",
        r"    colspec = {X[1.42,l] X[0.38,r] X[1.18,l] X[1.42,l]},",
        r"    row{1} = {font=\bfseries},",
        r"    rows = {valign=m},",
        r"    hline{1,2,Z} = {1pt},",
        r"  }",
        r"    Camera / Source & Files & Binding & Verdict \\",
        *body_lines,
        r"  \end{talltblr}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--medians",
        type=pathlib.Path,
        default=pathlib.Path("results/medians.csv"),
        help="Medians CSV (from parse-results.py or reference-results/expected.csv)",
    )
    ap.add_argument(
        "--compat",
        type=pathlib.Path,
        default=None,
        help="Optional compatibility verdicts TSV/CSV (real-verdicts.tsv or compat.csv)",
    )
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("results/tables"),
        help="Output directory for generated .tex fragments (default: results/tables)",
    )
    args = ap.parse_args(argv)

    if not args.medians.is_file():
        print(f"make-tables.py: missing medians CSV: {args.medians}", file=sys.stderr)
        return 1

    rows = read_csv_rows(args.medians)
    compat_rows = read_csv_rows(args.compat) if (args.compat and args.compat.is_file()) else []

    args.out_dir.mkdir(parents=True, exist_ok=True)
    written: List[str] = []

    outputs = [
        ("tab-edits.tex", render_tab_edits(rows)),
        ("tab-platforms.tex", render_tab_platforms(rows)),
        ("tab-memory.tex", render_tab_memory(rows)),
        ("tab-synthetic.tex", render_tab_synthetic(rows)),
        ("tab-compat.tex", render_tab_compat(compat_rows)),
    ]
    for fname, content in outputs:
        if content is None:
            continue
        out_path = args.out_dir / fname
        out_path.write_text(content, encoding="utf-8")
        written.append(str(out_path))

    if not written:
        print("make-tables.py: no tables could be generated from inputs.", file=sys.stderr)
        return 1

    print(f"make-tables.py: wrote {len(written)} table fragment(s):")
    for p in written:
        print(f"  - {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
