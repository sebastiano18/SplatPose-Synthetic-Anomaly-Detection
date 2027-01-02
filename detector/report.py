"""Tables and figures of Part 3, generated from results/p3/*.csv and the saved maps."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import eval as ceval
from common import io, paths
from detector.infer import RESULTS

# SplatPose & Detect [3], as reported in the project assignment (Table 1 / Table 2).
PAPER = {"02Unicorn": (97.9, 99.6), "03Mallard": (97.4, 99.7), "07Owl": (86.8, 99.2), "16Cat": (82.4, 99.3)}
SHORT = {"02Unicorn": "Unicorn", "03Mallard": "Mallard", "07Owl": "Owl", "16Cat": "Cat"}


def read(csv_name, seed=None):
    path = RESULTS / csv_name
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if seed is None or r["seed"] == str(seed)]


def _cell(values):
    values = [v for v in values if v is not None]
    return f"{100 * np.mean(values):.1f}" if values else "–"


def table2(seed=0, settings=("splatpose", "single", "two"), fmt="markdown", classes=paths.CLASSES,
           datasets=None):
    """Table 2 of the assignment: Image / Pixel AUROC per class, plus the paper numbers.

    datasets: synthetic dataset names whose single / two rows enter the table (e.g. the frozen
    version of every class); None keeps all of them, averaging versions of the same class.
    """
    rows = _chosen(read("tab2.csv", seed), datasets)
    val = defaultdict(list)                       # (class, setting) -> [(img, pix)]
    for r in rows:
        val[(r["class"], r["setting"])].append((float(r["image_auroc"]), float(r["pixel_auroc"])))
    names = {"splatpose": "SplatPose (ours)", "single": "Image only", "two": "Image + ref.",
             "single_2d": "Image only (2D)", "two_2d": "Image + ref. (2D)"}
    head = ["Object", "[3]"] + [names.get(s, s) for s in settings]
    lines = []
    means = defaultdict(list)
    for metric, k in (("Image AUROC", 0), ("Pixel AUROC", 1)):
        lines.append([f"*{metric}*"] + [""] * (len(head) - 1))
        for cls in classes:
            line = [SHORT.get(cls, cls), f"{PAPER[cls][k]:.1f}" if cls in PAPER else "–"]
            for s in settings:
                v = [x[k] for x in val.get((cls, s), [])]
                line.append(_cell(v))
                means[(metric, s)].append(np.mean(v) if v else None)
            lines.append(line)
        paper_mean = np.mean([PAPER[c][k] for c in classes if c in PAPER])
        lines.append(["Mean", f"{paper_mean:.1f}"] + [_cell(means[(metric, s)]) for s in settings])
    return _format(head, lines, fmt)


def _chosen(rows, datasets):
    """Drop the single / two rows of tab2.csv trained on a synthetic version not in datasets."""
    if datasets is None:
        return rows
    if isinstance(datasets, str):
        datasets = [datasets]
    return [r for r in rows if r["setting"].partition("@")[0] not in ("single", "two") or r["value"] in datasets]


def per_type_table(csv_name, seed=0, metric="image_auroc", fmt="markdown", datasets=None):
    """Rows: training setting, columns: real defect types, averaged over classes (Q1, Q2, Tab. 2).

    Rows are (setting, value). In tab2.csv the value is the run or the dataset of each class,
    so there rows are the setting alone, and datasets keeps the chosen synthetic versions as
    in table2.
    """
    tab2 = csv_name == "tab2.csv"
    rows = _chosen(read(csv_name, seed), datasets if tab2 else None)
    cells = defaultdict(list)
    keys = []
    for r in rows:
        base, _, dtype = r["setting"].partition("@")
        key = (base, "") if tab2 else (base, r["value"])
        if key not in keys:
            keys.append(key)
        cells[(key, dtype or "all")].append(float(r[metric]))
    cols = ["all", "Burrs", "Missing", "Stains"]
    lines = [[" · ".join(x for x in k if x)] + [_cell(cells.get((k, c), [])) for c in cols] for k in keys]
    return _format(["Training"] + cols, lines, fmt)


def _section(line):
    """A row like ["*Image AUROC*", "", ...] that names the metric of the rows below it."""
    return line[0].startswith("*") and line[0].endswith("*") and not any(line[1:])


def _format(head, lines, fmt):
    if fmt == "latex":
        out = [r"\begin{tabular}{l" + "c" * (len(head) - 1) + "}", r"\toprule",
               " & ".join(head) + r" \\", r"\midrule"]
        for l in lines:
            if _section(l):
                if out[-1] != r"\midrule":
                    out.append(r"\midrule")
                out.append(rf"\multicolumn{{{len(head)}}}{{l}}{{\textit{{{l[0][1:-1]}}}}} \\")
            else:
                out.append(" & ".join(l) + r" \\")
        return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(l) + " |" for l in lines])


def plot_q3(seed=0, ax=None):
    """Learning curve: test AUROC vs number of synthetic training views (Q3)."""
    import matplotlib.pyplot as plt
    rows = [r for r in read("q3_size.csv", seed) if "@" not in r["setting"]]
    ax = ax or plt.subplots(1, 2, figsize=(10, 3.5))[1]
    for k, metric in enumerate(("image_auroc", "pixel_auroc")):
        for mode in sorted({r["setting"] for r in rows}):
            by_n = defaultdict(list)
            for r in rows:
                if r["setting"] == mode:
                    by_n[int(r["value"])].append(float(r[metric]) * 100)
            ns = sorted(by_n)
            ax[k].plot(ns, [np.mean(by_n[n]) for n in ns], marker="o", label=mode)
        ax[k].set_xscale("log")
        ax[k].set_xlabel("synthetic training views")
        ax[k].set_ylabel(metric.replace("_", " "))
        ax[k].legend()
    return ax


def cross_object_matrix(mode="two", seed=0, metric="image_auroc", classes=paths.CLASSES):
    """Q4: rows = training object (or 'others'), columns = test object."""
    rows = [r for r in read("q4_cross_object.csv", seed) if r["setting"] == mode]
    trains = [f"train={c}" for c in classes] + ["train=others"]
    m = np.full((len(trains), len(classes)), np.nan)
    for r in rows:
        if r["value"] in trains and r["class"] in classes:
            m[trains.index(r["value"]), classes.index(r["class"])] = float(r[metric]) * 100
    return trains, m


def plot_compare(picks, runs, experiments, mad_root=None, fontsize=15, margin=10):
    """Report figure: one row per (class, test id) in picks, cropped around the object.

    Columns: Blender test image, splat reference, ground truth, SplatPose map and one map per
    entry of experiments ({"label": {class: experiment name}}). As in plot_examples, each method
    has one colour scale per class (1st-99.9th percentile of its smoothed maps over the test set)
    and the corner number is the share of good test images whose image score is lower
    (100% = above every good image, so the image is found without false alarms).
    """
    import matplotlib.pyplot as plt
    from detector.alignment import crop_box
    from detector.data import ref_path, silhouette, test_index_path
    cols = ["Blender test image", "Splat reference", "Ground truth", "SplatPose"] + list(experiments)
    fig, axs = plt.subplots(len(picks), len(cols), figsize=(2.6 * len(cols), 2.75 * len(picks)),
                            squeeze=False, constrained_layout=True)
    for i, (cls, sid) in enumerate(picks):
        rows = io.read_index(test_index_path(cls))
        n = next(k for k, r in enumerate(rows) if r["id"] == sid)
        r = rows[n]
        good = np.array([x["defect_type"] == "good" for x in rows])
        image = io.load_image(Path(mad_root or paths.mad_dir()) / cls / r["image_path"])
        ref = io.load_image(ref_path(paths.run_dir(runs[cls], cls) / "refs", n))
        gt = (io.load_mask(Path(mad_root or paths.mad_dir()) / cls / r["mask_path"]) if r["mask_path"]
              else np.zeros(image.shape[:2], bool))
        ys, xs = crop_box(silhouette(image) | silhouette(ref) | gt, margin)
        maps = {"SplatPose": io.load_maps(paths.run_dir(runs[cls], cls) / "anomaly_maps.npy")}
        maps.update({k: io.load_maps(paths.detector_dir(e[cls]) / cls / "anomaly_maps.npy")
                     for k, e in experiments.items()})
        for j, im in enumerate((image, ref, gt)):
            axs[i, j].imshow(im[ys, xs], cmap="gray" if im.ndim == 2 else None)
        for j, (name, m) in enumerate(maps.items(), start=3):
            m = ceval.postprocess(m)
            lo, hi = np.percentile(m[:, ::4, ::4], [1, 99.9])
            scores = m.reshape(len(m), -1).max(1)
            axs[i, j].imshow(m[n][ys, xs], cmap="jet", vmin=lo, vmax=hi)
            rank = 100 * np.mean(scores[good] < scores[n])
            axs[i, j].text(0.03, 0.97, f"{rank:.0f}%", transform=axs[i, j].transAxes, fontsize=fontsize - 2,
                           va="top", color="white", bbox={"facecolor": "black", "alpha": 0.6, "pad": 2})
        axs[i, 0].set_ylabel(f"{SHORT.get(cls, cls)} · {r['defect_type']}", fontsize=fontsize)
    for j, c in enumerate(cols):
        axs[0, j].set_title(c, fontsize=fontsize)
    for a in axs.ravel():
        a.set_xticks([])
        a.set_yticks([])
    return fig


def plot_examples(cls, ids, run, experiments, mad_root=None, smooth=True):
    """Qualitative grid: test image · reference · GT · SplatPose map · one map per experiment.

    experiments: {"label": experiment name}. Maps are smoothed like in the evaluation. Each
    method has ONE colour scale for the whole test set (1st-99.9th percentile of its maps),
    so colours compare across rows; the corner number is the image score (max of the map)
    and its rank among the good test images (100% = higher than every good image).
    """
    import matplotlib.pyplot as plt
    from detector.data import ref_path, test_index_path
    rows = io.read_index(test_index_path(cls))
    where = {r["id"]: n for n, r in enumerate(rows)}
    class_dir = Path(mad_root or paths.mad_dir()) / cls
    maps = {"SplatPose": io.load_maps(paths.run_dir(run, cls) / "anomaly_maps.npy")}
    maps.update({k: io.load_maps(paths.detector_dir(e) / cls / "anomaly_maps.npy") for k, e in experiments.items()})
    if smooth:
        maps = {k: ceval.postprocess(m) for k, m in maps.items()}
    good = np.array([r["defect_type"] == "good" for r in rows])
    scales, scores = {}, {}
    for k, m in maps.items():
        sub = m[:, ::4, ::4]
        scales[k] = np.percentile(sub, [1, 99.9])
        scores[k] = m.reshape(len(m), -1).max(1)
    cols = ["image", "reference", "ground truth"] + list(maps)
    fig, axs = plt.subplots(len(ids), len(cols), figsize=(2.6 * len(cols), 2.6 * len(ids)), squeeze=False)
    for i, sid in enumerate(ids):
        n, r = where[sid], rows[where[sid]]
        axs[i, 0].imshow(io.load_image(class_dir / r["image_path"]))
        axs[i, 1].imshow(io.load_image(ref_path(paths.run_dir(run, cls) / "refs", n)))
        gt = io.load_mask(class_dir / r["mask_path"]) if r["mask_path"] else np.zeros((224, 224), bool)
        axs[i, 2].imshow(gt, cmap="gray")
        for j, (name, m) in enumerate(maps.items(), start=3):
            lo, hi = scales[name]
            axs[i, j].imshow(m[n], cmap="jet", vmin=lo, vmax=hi)
            rank = 100 * np.mean(scores[name][good] < scores[name][n])
            axs[i, j].text(3, 3, f"{scores[name][n]:.3g} ({rank:.0f}%)", fontsize=7, va="top",
                           color="white", bbox={"facecolor": "black", "alpha": 0.5, "pad": 1})
        axs[i, 0].set_ylabel(sid, fontsize=8)
    for j, c in enumerate(cols):
        axs[0, j].set_title(c, fontsize=9)
    for a in axs.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    return fig
