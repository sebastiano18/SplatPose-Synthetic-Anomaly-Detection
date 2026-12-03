"""Qualitative figures: test image · rendered reference · anomaly map · ground truth.

The assignment asks to "visualize often": these figures show why the method
works or fails on a given image. They read only saved artifacts
(docs/DATA_CONTRACT.md §4), so they work for SplatPose runs and for the learned
heads alike (the render column is shown only when refs/ exists).

Example (Colab):
    from analysis import visualize
    fig = visualize.plot_run("02Unicorn", maps_path=..., refs_dir=..., mode="worst")
"""
import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from analysis import metrics
from common import eval as ev
from common import io, paths

CMAP = "jet"


# ------------------------------------------------------------------ helpers ----

def display_range(maps, low=1.0, high=99.5):
    """One colour scale for every map of a figure (percentiles of all its pixels),
    so that maps of different images can be compared by eye. Display only:
    metrics never use it."""
    vmin, vmax = np.percentile(np.asarray(maps, dtype=np.float32), [low, high])
    return float(vmin), float(max(vmax, vmin + 1e-8))


def overlay(image, amap, vmin, vmax, alpha=0.5):
    """Anomaly map in colour over the image, both (224, 224)."""
    norm = np.clip((np.asarray(amap, dtype=np.float32) - vmin) / (vmax - vmin), 0, 1)
    heat = matplotlib.colormaps[CMAP](norm)[..., :3]
    return (1 - alpha) * image + alpha * heat


def ref_path(refs_dir, n):
    """refs/<n>.png with n the test-index row; zero-padded names are accepted too."""
    for name in (f"{n}.png", f"{n:03d}.png", f"{n:04d}.png"):
        p = Path(refs_dir) / name
        if p.exists():
            return p
    return None


def pick_examples(rows, scores, per_type=1, mode="worst", seed=0):
    """Row indices to show, `per_type` for each defect type.

    mode="worst":  failure cases: lowest-scored defective images, highest-scored good ones
    mode="best":   the opposite, the easiest cases
    mode="random": random images of each type
    """
    rng = np.random.default_rng(seed)
    types = np.array([r["defect_type"] for r in rows])
    picked = []
    for t in io.DEFECT_TYPES:
        idx = np.flatnonzero(types == t)
        if len(idx) == 0:
            continue
        if mode == "random":
            chosen = rng.choice(idx, size=min(per_type, len(idx)), replace=False)
        elif mode in ("worst", "best"):
            order = idx[np.argsort(scores[idx])]               # ascending score
            hardest_first = order[::-1] if t == "good" else order
            chosen = hardest_first[:per_type] if mode == "worst" else hardest_first[::-1][:per_type]
        else:
            raise ValueError(f"unknown mode {mode!r}")
        picked.extend(int(i) for i in chosen)
    return picked


# ------------------------------------------------------------------ figures ----

def plot_examples(cls, rows, maps, mad_root, indices, masks=None, refs_dir=None, scores=None,
                  title=None, out=None):
    """Grid with one row per selected test image.

    Columns: test image (GT outline in green) · reference render (if refs_dir) ·
    anomaly map over the image · GT mask.
    `maps` are already post-processed (common.eval.postprocess), all of the class.
    """
    vmin, vmax = display_range(maps)
    with_ref = refs_dir is not None and Path(refs_dir).is_dir()
    cols = ["Test image", "Render"] if with_ref else ["Test image"]
    cols += ["Anomaly map", "Ground truth"]

    fig, axs = plt.subplots(len(indices), len(cols), figsize=(3 * len(cols) + 1, 3 * len(indices)),
                            squeeze=False, layout="constrained")
    class_dir = Path(mad_root) / cls
    for r, i in enumerate(indices):
        row = rows[i]
        img = io.load_image(class_dir / row["image_path"])
        mask = masks[i] if masks is not None else (
            io.load_mask(class_dir / row["mask_path"]) if row["mask_path"] else np.zeros(img.shape[:2], bool))
        panels = [img]
        if with_ref:
            p = ref_path(refs_dir, i)
            panels.append(io.load_image(p) if p else np.ones_like(img))
        panels += [overlay(img, maps[i], vmin, vmax), mask]
        for c, panel in enumerate(panels):
            ax = axs[r, c]
            ax.imshow(panel, cmap="gray" if panel.ndim == 2 else None, vmin=0, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c])
        if mask.any():
            axs[r, 0].contour(mask, levels=[0.5], colors="lime", linewidths=0.8)
        label = f"{row['id']}"
        if scores is not None:
            label += f"\nscore {scores[i]:.3g}"
        axs[r, 0].set_ylabel(label, fontsize=9)

    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(vmin, vmax), cmap=CMAP)
    fig.colorbar(sm, ax=axs[:, -1], shrink=0.8, label="anomaly score (map column)")
    fig.suptitle(title or cls)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def plot_score_hist(scores, rows, ax=None, title=None):
    """Distribution of image scores per defect type: shows which types overlap
    with good images (questions Q1/Q2 of the assignment)."""
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    types = np.array([r["defect_type"] for r in rows])
    bins = np.histogram_bin_edges(scores, bins=30)
    for t in io.DEFECT_TYPES:
        if (types == t).any():
            ax.hist(scores[types == t], bins=bins, alpha=0.5, label=f"{t} ({(types == t).sum()})")
    ax.set_xlabel("image score (max of the map)")
    ax.set_ylabel("images")
    ax.legend(fontsize=8)
    if title:
        ax.set_title(title)
    return ax


def plot_run(cls, maps_path, mad_root=None, refs_dir=None, per_type=2, mode="worst", seed=0,
             index_dir=metrics.INDEX_DIR, out=None):
    """Load a saved run and plot `per_type` examples per defect type."""
    mad_root = Path(mad_root) if mad_root else paths.mad_dir()
    rows, masks, _ = metrics.load_ground_truth(mad_root, cls, index_dir)
    raw = io.load_maps(maps_path)
    metrics.check_maps(raw, rows, str(maps_path))
    maps = ev.postprocess(raw)
    scores = ev.image_scores(maps)
    idx = pick_examples(rows, scores, per_type, mode, seed)
    return plot_examples(cls, rows, maps, mad_root, idx, masks=masks, refs_dir=refs_dir, scores=scores,
                         title=f"{cls} · {Path(maps_path).parent.parent.name} · {mode}", out=out)


def main(argv=None):
    p = argparse.ArgumentParser(description="Qualitative figure of a saved run")
    p.add_argument("--run_dir", required=True,
                   help='folder with anomaly_maps.npy (and refs/), {cls} for the class; relative to SPLATPOSE_ROOT')
    p.add_argument("--classes", nargs="+", default=list(paths.CLASSES))
    p.add_argument("--mode", choices=["worst", "best", "random"], default="worst")
    p.add_argument("--per_type", type=int, default=2)
    p.add_argument("--out_dir", default="report/figures")
    p.add_argument("--mad_path", default=None)
    args = p.parse_args(argv)
    matplotlib.use("Agg")
    for cls in args.classes:
        run = metrics.resolve_maps(args.run_dir, cls)
        out = Path(args.out_dir) / f"{run.parent.name}_{cls}_{args.mode}.png"
        plot_run(cls, run / "anomaly_maps.npy", args.mad_path, run / "refs", args.per_type, args.mode, out=out)
        plt.close("all")
        print("written", out)


if __name__ == "__main__":
    main()
