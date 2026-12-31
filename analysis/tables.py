"""LaTeX tables for the report, generated from the results CSVs (never typed by hand).

Conventions for results/*.csv:
    p1_reproduction.csv  one row per class (setting = "default" or the official run name)
    p1/ablation.csv      setting in {"views", "gs_iters", "pose_steps"}, value = the tested value
For Table 2 each method has its own CSV (setting = "default" or one setting per class).

Several seeds of the same (class, setting, value) are averaged; if the same
experiment appears twice, the last row wins.

Example:
    python -m analysis.tables table1 --repro results/p1_reproduction.csv \
        --ablation results/p1/ablation.csv --out report/tables/table1.tex
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import eval as ev
from common import paths

NAMES = {"02Unicorn": "Unicorn", "03Mallard": "Mallard", "07Owl": "Owl", "16Cat": "Cat"}

# SplatPose paper [3], as reported in Table 1 of the assignment (image AUROC, pixel AUROC) in %.
PAPER = {"02Unicorn": (97.9, 99.6), "03Mallard": (97.4, 99.7), "07Owl": (86.8, 99.2), "16Cat": (82.4, 99.3)}
PAPER_MEAN = (91.1, 99.5)

# Default settings of SplatPose, shown in brackets in the ablation rows.
DEFAULTS = {"views": "210", "gs_iters": "30000", "pose_steps": "175"}
ABLATION_LABELS = {"views": "Training views", "gs_iters": "GS iterations", "pose_steps": "Pose refinement steps"}

DASH = "--"


# --------------------------------------------------------------- loading ----

def load(csv_path):
    """{(class, setting, value): {metric: mean over seeds}} from a results CSV."""
    latest = {}
    for r in ev.read_results(csv_path):
        latest[(r["class"], r["setting"], r["value"], r["seed"])] = r     # last row of an experiment wins
    groups = defaultdict(list)
    for (cls, setting, value, _), r in latest.items():
        groups[(cls, setting, value)].append(r)
    out = {}
    for key, rs in groups.items():
        out[key] = {m: _mean([r.get(m) for r in rs]) for m in ("image_auroc", "pixel_auroc", "aupro")}
        out[key]["n_seeds"] = len(rs)
    return out


def _mean(values):
    vals = [float(v) for v in values if v not in (None, "")]
    return float(np.mean(vals)) if vals else None


def fmt(x, bold=False):
    """AUROC in [0, 1] → percent with one decimal; None → dash."""
    if x is None:
        return DASH
    s = f"{100 * x:.1f}" if x <= 1.0 else f"{x:.1f}"
    return f"\\textbf{{{s}}}" if bold else s


def _single_entry(results, cls):
    """Metrics of `cls` in a single-method CSV (`setting='default'` or one setting per class)."""
    if (cls, "default", "") in results:
        return results[(cls, "default", "")]
    matches = [v for (c, _, _), v in results.items() if c == cls]
    if len(matches) > 1:
        raise ValueError(f"Multiple settings for {cls} in single-method CSV; expected 'default' or one per class")
    return matches[0] if matches else {}


def _single_mean(results, classes, metric):
    vals = [_single_entry(results, c).get(metric) for c in classes]
    return float(np.mean(vals)) if vals and all(v is not None for v in vals) else None


def _class_mean(results, classes, setting, value, metric):
    vals = [results.get((c, setting, value), {}).get(metric) for c in classes]
    return float(np.mean(vals)) if vals and all(v is not None for v in vals) else None


def _value_key(v):
    try:
        return (0, float(v))
    except ValueError:
        return (1, v)


def _pretty_value(v):
    try:
        f = float(v)
    except ValueError:
        return v
    if f >= 1000 and f % 1000 == 0:
        return f"{int(f // 1000)}k"
    return f"{f:g}"


# ---------------------------------------------------------------- tables ----

def table1(repro_csv, ablation_csv=None, classes=paths.CLASSES):
    """Table 1 of the assignment: reproduction per class vs the paper, then the
    ablation averaged over the classes (one row per tested value)."""
    rep = load(repro_csv) if repro_csv and Path(repro_csv).is_file() else {}
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Image AUROC} & \multicolumn{2}{c}{Pixel AUROC} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r"Object / Setting & [3] & Ours & [3] & Ours \\",
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{Reproduction (default settings)}} \\",
    ]
    for c in classes:
        r = _single_entry(rep, c)
        pi, pp = PAPER.get(c, (None, None))
        lines.append(f"{NAMES.get(c, c)} & {fmt(pi)} & {fmt(r.get('image_auroc'))} & "
                     f"{fmt(pp)} & {fmt(r.get('pixel_auroc'))} \\\\")
    lines.append(r"\midrule")
    lines.append(f"Mean & {fmt(PAPER_MEAN[0])} & {fmt(_single_mean(rep, classes, 'image_auroc'))} & "
                 f"{fmt(PAPER_MEAN[1])} & {fmt(_single_mean(rep, classes, 'pixel_auroc'))} \\\\")

    if ablation_csv and Path(ablation_csv).is_file():
        abl = load(ablation_csv)
        lines += [r"\midrule", r"\multicolumn{5}{l}{\textit{Ablation (mean over the four objects)}} \\"]
        for setting, label in ABLATION_LABELS.items():
            values = sorted({v for (_, s, v) in abl if s == setting}, key=_value_key)
            for v in values:
                mark = " (default)" if v == DEFAULTS[setting] else ""
                lines.append(f"{label}: {_pretty_value(v)}{mark} & {DASH} & "
                             f"{fmt(_class_mean(abl, classes, setting, v, 'image_auroc'))} & {DASH} & "
                             f"{fmt(_class_mean(abl, classes, setting, v, 'pixel_auroc'))} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def table2(methods, classes=paths.CLASSES, with_paper=True):
    """Table 2 of the assignment. `methods` = [(column name, results CSV), ...],
    e.g. [("SplatPose (ours)", ...), ("Image only", ...), ("Image + ref.", ...)].
    The best of our methods in each row is in bold."""
    res = [(name, load(p) if p and Path(p).is_file() else {}) for name, p in methods]
    names = (["SplatPose [3]"] if with_paper else []) + [n for n, _ in res]
    k = len(names)
    lines = [
        r"\begin{tabular}{l" + "c" * (2 * k) + "}",
        r"\toprule",
        f" & \\multicolumn{{{k}}}{{c}}{{Image AUROC}} & \\multicolumn{{{k}}}{{c}}{{Pixel AUROC}} \\\\",
        f"\\cmidrule(lr){{2-{k + 1}}} \\cmidrule(lr){{{k + 2}-{2 * k + 1}}}",
        "Object & " + " & ".join(names * 2) + r" \\",
        r"\midrule",
    ]

    def row(label, get, paper):
        cells = []
        for j, metric in enumerate(("image_auroc", "pixel_auroc")):
            ours = [get(r, metric) for _, r in res]
            best = max((v for v in ours if v is not None), default=None)
            if with_paper:
                cells.append(fmt(paper[j] if paper else None))
            cells += [fmt(v, bold=v is not None and v == best and len(res) > 1) for v in ours]
        return f"{label} & " + " & ".join(cells) + r" \\"

    for c in classes:
        lines.append(row(NAMES.get(c, c), lambda r, m, c=c: _single_entry(r, c).get(m), PAPER.get(c)))
    lines.append(r"\midrule")
    lines.append(row("Mean", lambda r, m: _single_mean(r, classes, m), PAPER_MEAN))
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write(text, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(text, encoding="utf-8")
    print("written", out)


def main(argv=None):
    p = argparse.ArgumentParser(description="LaTeX tables from the results CSVs (needs \\usepackage{booktabs})")
    sub = p.add_subparsers(dest="table", required=True)
    t1 = sub.add_parser("table1")
    t1.add_argument("--repro", default="results/p1_reproduction.csv")
    t1.add_argument("--ablation", default="results/p1/ablation.csv")
    t1.add_argument("--out", default="report/tables/table1.tex")
    t2 = sub.add_parser("table2")
    t2.add_argument("--method", nargs=2, action="append", metavar=("NAME", "CSV"), required=True,
                    help='repeat for each column, e.g. --method "Image only" results/p3/single.csv')
    t2.add_argument("--out", default="report/tables/table2.tex")
    args = p.parse_args(argv)
    if args.table == "table1":
        write(table1(args.repro, args.ablation), args.out)
    else:
        write(table2(args.method), args.out)


if __name__ == "__main__":
    main()
