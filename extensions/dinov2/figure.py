"""B5 report figure: image AUROC (mean of the classes) of EfficientNet and DINOv2
as the error grows, controlled errors on top, real errors of B3/B4 below.

    python -m extensions.dinov2.figure                 # -> report/figures/b5_robustness.{pdf,png}
    python -m extensions.dinov2.figure --metric aupro  # -> report/figures/b5_robustness_aupro.{pdf,png}
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from extensions.dinov2.run import CSV, REPO, ROBUST_DINO

OUT = REPO / "report" / "figures" / "b5_robustness"

METHODS = {"effnet": "EfficientNet-B4", ROBUST_DINO: "DINOv2 ViT-S/14"}
COLORS = {"effnet": "#257de0", ROBUST_DINO: "#f47230"}   # categorical slots 1 and 2
INK, INK2, GRID = "#1f1f1f", "#666666", "#e7e7e7"

# (experiment, group or None, title, [(value, x, tick label)]), error growing to the right.
# Controlled errors sit at their size (pixels at 224 px, degrees); real runs are evenly spaced.
PANELS = [
    ("perturb", None, "Shift", [("none", 0, "0"), ("shift2", 2, "2"), ("shift4", 4, "4"), ("shift8", 8, "8 px")]),
    ("perturb", None, "Rotation", [("none", 0, "0"), ("rot2", 2, "2"), ("rot5", 5, "5°")]),
    ("perturb", None, "Gaussian blur", [("none", 0, "0"), ("blur1", 1, "1"), ("blur2", 2, "2 px")]),
    ("runs", "pose_steps", "Pose refinement steps", [("175", 0, "175"), ("100", 1, "100"), ("25", 2, "25")]),
    ("runs", "gs_iters", "3DGS iterations", [("30000", 0, "30k"), ("7000", 1, "7k"), ("3000", 2, "3k")]),
    ("runs", "views", "Training views", [("210", 0, "210"), ("105", 1, "105"), ("42", 2, "42")]),
]


def class_means(path, metric="image_auroc"):
    """{(setting, value): mean over classes} in %, from one results CSV."""
    acc = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            acc[(row["setting"], row["value"])].append(100 * float(row[metric]))
    return {k: sum(v) / len(v) for k, v in acc.items()}, {k: len(v) for k, v in acc.items()}


def series(means, group, method, values):
    setting = method if group is None else f"{method}/{group}"
    return [means[(setting, v)] for v in values]


def plot(out=OUT, csvs=None, metric="image_auroc"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    csvs = csvs or CSV
    data = {e: class_means(csvs[e], metric) for e in ("perturb", "runs")}
    counts = {n for e in data.values() for n in e[1].values()}
    n_classes = counts.pop() if len(counts) == 1 else None

    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.4), sharey=True)
    end_labels = []
    for ax, (experiment, group, title, ticks) in zip(axes.flat, PANELS):
        values, x, labels = zip(*ticks)
        ends = {}
        for method, name in METHODS.items():
            y = series(data[experiment][0], group, method, values)
            ax.plot(x, y, color=COLORS[method], lw=2, marker="o", ms=5,
                    markeredgecolor="white", markeredgewidth=1.5, label=name, zorder=3)
            ends[method] = y[-1]
        end_labels.append((ax, x[-1], ends))
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.set_xticks(x, labels)
        pad = 0.08 * (x[-1] - x[0])
        ax.set_xlim(x[0] - pad, x[-1] + 2.2 * pad)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(length=0)
    # value at the end of each line; two close values are pushed apart so they stay readable
    low, high = axes[0, 0].get_ylim()
    for ax, x_end, ends in end_labels:
        (m1, y1), (m2, y2) = sorted(ends.items(), key=lambda kv: kv[1])
        close = abs(y2 - y1) < 0.05 * (high - low)
        for y, dy in ((y1, -5 if close else 0), (y2, 5 if close else 0)):
            ax.annotate(f"{y:.1f}", (x_end, y), xytext=(6, dy), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
    label = {"image_auroc": "Image AUROC (%)", "pixel_auroc": "Pixel AUROC (%)", "aupro": "AUPRO (%)"}[metric]
    for ax in axes[:, 0]:
        ax.set_ylabel(label)
    axes[0, 0].legend(frameon=False, loc="lower left", fontsize=8)
    fig.text(0.01, 0.985, "Controlled errors applied to the reference renders", fontsize=10, weight="bold", va="top")
    fig.text(0.01, 0.50, "Real errors: degraded SplatPose runs (ablation)", fontsize=10, weight="bold", va="top")
    if n_classes:
        fig.text(0.99, 0.01, f"mean of {n_classes} classes", fontsize=8, color=INK2, ha="right")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96), h_pad=3)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metric", default="image_auroc", choices=("image_auroc", "pixel_auroc", "aupro"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    out = a.out or (OUT if a.metric == "image_auroc" else OUT.with_name(f"{OUT.name}_{a.metric}"))
    print(plot(out, metric=a.metric).with_suffix(".pdf"))


if __name__ == "__main__":
    main()
