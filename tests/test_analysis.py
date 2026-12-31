"""analysis/: metrics from saved maps, figures and LaTeX tables, on a tiny fake MAD-Sim."""
import csv

import numpy as np
import pytest
from PIL import Image

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from analysis import metrics, tables, visualize  # noqa: E402
from common import eval as ev  # noqa: E402
from common import io  # noqa: E402

CLS = "02Unicorn"


@pytest.fixture
def fake(tmp_path):
    """MAD-Sim class with 4 good and 3 defective test images per type, square defects."""
    mad = tmp_path / "MAD-Sim"
    c = mad / CLS
    rng = np.random.default_rng(0)
    boxes = {}
    for t in io.DEFECT_TYPES:
        (c / "test" / t).mkdir(parents=True)
        for i in range(4 if t == "good" else 3):
            img = np.full((100, 100, 3), 255, np.uint8)
            img[30:70, 30:70] = 120
            name = f"{i:03d}.png"
            if t != "good":
                y, x = rng.integers(10, 80, 2)
                img[y:y + 12, x:x + 12] = (255, 0, 0)
                mask = np.zeros((100, 100), np.uint8)
                mask[y:y + 12, x:x + 12] = 255
                (c / "ground_truth" / t).mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask).save(c / "ground_truth" / t / f"{i:03d}_mask.png")
                boxes[f"{t}/{name}"] = mask
            Image.fromarray(img).save(c / "test" / t / name)
    index_dir = tmp_path / "test_index"
    rows = io.build_test_index(mad, CLS)
    io.write_index(index_dir / f"{CLS}.csv", rows)
    metrics._masks.cache_clear()
    return mad, index_dir, rows


def oracle_maps(mad, rows, noise=0.05, seed=0):
    """Maps equal to the GT mask plus noise: every metric should be close to 1."""
    rng = np.random.default_rng(seed)
    masks = np.stack([io.load_mask(mad / CLS / r["mask_path"]) if r["mask_path"]
                      else np.zeros((224, 224), bool) for r in rows])
    return masks.astype(np.float32) + noise * rng.random(masks.shape, dtype=np.float32)


def test_evaluate_maps_oracle_and_random(fake, tmp_path):
    mad, index_dir, rows = fake
    io.save_maps(tmp_path / "oracle.npy", oracle_maps(mad, rows))
    m = metrics.evaluate_maps(tmp_path / "oracle.npy", mad, CLS, index_dir)
    assert m["image_auroc"] == 1.0 and m["pixel_auroc"] > 0.99 and m["aupro"] > 0.9
    assert set(m["per_type"]) == {"Burrs", "Missing", "Stains"}

    rng = np.random.default_rng(1)
    io.save_maps(tmp_path / "random.npy", rng.random((len(rows), 224, 224)))
    m = metrics.evaluate_maps(tmp_path / "random.npy", mad, CLS, index_dir, with_aupro=False)
    assert abs(m["pixel_auroc"] - 0.5) < 0.05


def test_misaligned_maps_fail(fake, tmp_path):
    mad, index_dir, rows = fake
    io.save_maps(tmp_path / "short.npy", np.zeros((len(rows) - 1, 224, 224)))
    with pytest.raises(ValueError, match="shape"):
        metrics.evaluate_maps(tmp_path / "short.npy", mad, CLS, index_dir)
    bad = np.zeros((len(rows), 224, 224))
    bad[0, 0, 0] = np.nan
    io.save_maps(tmp_path / "nan.npy", bad)
    with pytest.raises(ValueError, match="NaN"):
        metrics.evaluate_maps(tmp_path / "nan.npy", mad, CLS, index_dir)


def test_cli_writes_results_without_duplicates(fake, tmp_path):
    mad, index_dir, rows = fake
    run = tmp_path / "runs" / "default" / CLS
    io.save_maps(run / "anomaly_maps.npy", oracle_maps(mad, rows))
    out = tmp_path / "results" / "p1" / "reproduction.csv"
    args = ["--maps", str(tmp_path / "runs" / "default" / "{cls}" / "anomaly_maps.npy"), "--out", str(out),
            "--classes", CLS, "--mad_path", str(mad), "--index_dir", str(index_dir), "--no_aupro"]
    metrics.main(args)
    metrics.main(args)                        # re-running replaces, does not duplicate
    metrics.main(args + ["--seed", "1"])      # another seed is a new row
    rows_out = ev.read_results(out)
    assert [(r["class"], r["seed"]) for r in rows_out] == [(CLS, "0"), (CLS, "1")]
    with open(metrics.per_type_path(out), newline="") as f:
        assert len(list(csv.DictReader(f))) == 6      # 3 defect types × 2 seeds


def test_pick_examples():
    rows = [{"defect_type": t} for t in ["good"] * 3 + ["Burrs"] * 3]
    scores = np.array([0.1, 0.9, 0.5, 0.2, 0.8, 0.6])
    assert visualize.pick_examples(rows, scores, 1, "worst") == [1, 3]   # highest good, lowest Burrs
    assert visualize.pick_examples(rows, scores, 1, "best") == [0, 4]
    assert len(visualize.pick_examples(rows, scores, 2, "random")) == 4


def test_defect_boxes():
    m = np.zeros((224, 224), bool)
    assert visualize.defect_boxes(m) == []
    m[100, 100] = True                                  # 1-pixel stain: still a visible box
    (x, y, w, h), = visualize.defect_boxes(m)
    assert w == h == visualize.BOX_MIN_SIDE and x <= 100 < x + w and y <= 100 < y + h
    m[:] = False
    m[0:3, 220:224] = True                              # in the corner: box stays inside
    (x, y, w, h), = visualize.defect_boxes(m)
    assert x >= 0 and y >= 0 and x + w <= 224 and y + h <= 224 and w >= visualize.BOX_MIN_SIDE
    m[:] = False
    m[100:110, 100:104] = True
    m[100, 112] = True                                  # fragment 8 px away: boxes overlap -> one box
    assert len(visualize.defect_boxes(m)) == 1
    m[:] = False
    m[50:60, 50:60] = m[50:60, 62:70] = True            # two close fragments -> one box
    m[150:190, 150:200] = True                          # far region -> its own box
    boxes = sorted(visualize.defect_boxes(m))
    margin = visualize.BOX_PAD + visualize.BOX_MERGE      # merge dilation + padding
    assert len(boxes) == 2 and boxes[1][2:] == (50 + 2 * margin, 40 + 2 * margin)


def test_score_hist_types_normalised():
    rows = [{"defect_type": t} for t in ["good"] * 4 + ["Missing"] * 40]
    scores = np.linspace(0, 1, 44)
    ax = visualize.plot_score_hist(scores, rows)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["Missing (40)", "good (4)"]       # good drawn last, on top
    assert ax.get_ylim()[1] <= 1.05                      # shares, not counts (40 > 1)
    visualize.plt.close("all")


def test_plot_run_with_and_without_refs(fake, tmp_path):
    mad, index_dir, rows = fake
    run = tmp_path / "runs" / "default" / CLS
    io.save_maps(run / "anomaly_maps.npy", oracle_maps(mad, rows))
    for n in range(len(rows)):
        io.save_image(run / "refs" / f"{n}.png", np.ones((400, 400, 3)))
    out = tmp_path / "fig.png"
    fig = visualize.plot_run(CLS, run / "anomaly_maps.npy", mad, run / "refs", per_type=1, index_dir=index_dir,
                             out=out)
    assert out.exists() and fig.axes[0].get_title() == "Test image" and fig.axes[1].get_title() == "Render"
    fig = visualize.plot_run(CLS, run / "anomaly_maps.npy", mad, None, per_type=1, index_dir=index_dir)
    assert fig.axes[1].get_title() == "Anomaly map"
    visualize.plot_score_hist(ev.image_scores(oracle_maps(mad, rows)), rows)


def _results(path, entries):
    for cls, setting, value, seed, img, pix in entries:
        ev.append_results(path, cls, setting, value, seed, {"image_auroc": img, "pixel_auroc": pix})


def test_table1(tmp_path):
    repro, abl = tmp_path / "reproduction.csv", tmp_path / "ablation.csv"
    _results(repro, [("02Unicorn", "default", "", 0, 0.90, 0.99), ("02Unicorn", "default", "", 1, 0.92, 0.99),
                     ("03Mallard", "default", "", 0, 0.80, 0.98)])
    _results(abl, [(c, "gs_iters", v, 0, a, 0.99) for c in ("02Unicorn", "03Mallard")
                   for v, a in (("30000", 0.9), ("3000", 0.7))])
    tex = tables.table1(repro, abl, classes=("02Unicorn", "03Mallard"))
    assert "Unicorn & 97.9 & 91.0 & 99.6 & 99.0" in tex            # mean of 2 seeds
    assert "Mean & 91.1 & 85.5" in tex
    assert tex.index("GS iterations: 3k") < tex.index("GS iterations: 30k (default)")
    assert "Training views" not in tex                              # not run yet: no row


def test_table2_bold_best(tmp_path):
    a, b = tmp_path / "single.csv", tmp_path / "two.csv"
    _results(a, [("02Unicorn", "default", "", 0, 0.80, 0.95)])
    _results(b, [("02Unicorn", "default", "", 0, 0.85, 0.90)])
    tex = tables.table2([("Image only", a), ("Image + ref.", b)], classes=("02Unicorn",))
    assert r"Unicorn & 97.9 & 80.0 & \textbf{85.0} & 99.6 & \textbf{95.0} & 90.0 \\" in tex


def test_tables_support_run_named_reproduction_csv(tmp_path):
    repro = metrics.REPO / "results" / "p1_reproduction.csv"
    abl = metrics.REPO / "results" / "p1" / "ablation.csv"
    tex1 = tables.table1(repro, abl)
    assert "Unicorn & 97.9 & 99.1 & 99.6 & 99.6" in tex1
    assert "Mean & 91.1 & 91.4 & 99.5 & 99.4" in tex1
    assert "--" not in tex1.split(r"\textit{Ablation")[0]

    tex2 = tables.table2([("SplatPose (ours)", repro)])
    assert "Unicorn & 97.9 & 99.1 & 99.6 & 99.6" in tex2
    assert "Mean & 91.1 & 91.4 & 99.5 & 99.4" in tex2

    ambiguous = tmp_path / "ambiguous.csv"
    _results(ambiguous, [("02Unicorn", "pose_steps", "25", 0, 0.5, 0.9),
                         ("02Unicorn", "pose_steps", "175", 0, 0.9, 0.99)])
    with pytest.raises(ValueError, match="Multiple settings"):
        tables.table1(ambiguous, classes=("02Unicorn",))
