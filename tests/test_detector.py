"""Tests for detector/ (Part 3). CPU only: a tiny random backbone replaces EfficientNet-B4."""
import csv
import json

import numpy as np
import pytest
import torch

from common import io
from detector import data as ddata
from detector import experiments, infer, placeholder
from detector.model import Detector, build_backbone, count_parameters

CLS = "02Unicorn"
RNG = np.random.default_rng(0)


def object_image(size=120, spot=None, shift=0):
    """White background, grey square object, optional dark spot (y, x, r)."""
    img = np.ones((size, size, 3), np.float32)
    a, b = 30 + shift, 90 + shift
    img[a:b, a:b] = (0.55, 0.5, 0.45)
    if spot is not None:
        y, x, r = spot
        img[y - r:y + r, x - r:x + r] = (0.1, 0.1, 0.6)
    return img


def spot_mask(size, spot):
    m = np.zeros((size, size), np.float32)
    y, x, r = spot
    m[y - r:y + r, x - r:x + r] = 1
    return m


# ---------------------------------------------------------------- fake data ----

def make_synthetic(root, n_edits=6, n_views=3, cls=CLS, dataset="synth_t"):
    """synthetic/<dataset>/<cls> in the format of contract §6."""
    out = root / "synthetic" / dataset / cls
    rows = []
    edit_ids = [f"{t}_{i:05d}" for t in ("Stains", "Missing") for i in range(n_edits // 2)]
    val = io.split_by_edit(edit_ids, 0.2, 0)
    for edit_id in edit_ids:
        kind = edit_id.split("_")[0]
        (out / edit_id).mkdir(parents=True)
        (out / edit_id / "edit.json").write_text(json.dumps({"defect_type": kind}))
        for v in range(n_views):
            d = out / edit_id / f"view_{v:04d}"
            occluded = v == n_views - 1                                       # last view: defect hidden
            spot = (40 + 10 * v, 50, 6)
            io.save_image(d / "image.png", object_image(spot=None if occluded else spot))
            io.save_image(d / "ref.png", object_image())
            io.save_image(d / "ref_jitter.png", object_image(shift=1))
            io.save_soft_mask(d / "mask.png", spot_mask(120, spot) * (0 if occluded else 1))
            m = io.load_mask(d / "mask.png", soft=True)
            vis = io.is_visible_defect(m)
            rows.append({"sample_id": f"{edit_id}/view_{v:04d}", "edit_id": edit_id, "view_id": f"view_{v:04d}",
                         "defect_type": kind if vis else "good", "label": int(vis),
                         "visible_pixels": int(m.sum()), "split": "validation" if edit_id in val else "train",
                         "seed": 0})
    io.write_index(out / "index.csv", rows, fields=tuple(rows[0]))
    return out


def make_mad_and_run(root, run="r", cls=CLS):
    """MAD-Sim test/train folders, test_index.csv and SplatPose refs + maps."""
    cdir = root / "data" / "MAD-Sim" / cls
    for i in range(6):
        io.save_image(cdir / "train" / "good" / f"{i:03d}.png", object_image(shift=i % 3))
    for i in range(4):
        io.save_image(cdir / "test" / "good" / f"{i:03d}.png", object_image())
        spot = (45 + 5 * i, 60, 5)
        io.save_image(cdir / "test" / "Stains" / f"{i:03d}.png", object_image(spot=spot))
        io.save_soft_mask(cdir / "ground_truth" / "Stains" / f"{i:03d}_mask.png", spot_mask(120, spot))
    rows = io.build_test_index(root / "data" / "MAD-Sim", cls)
    index = root / "test_index" / f"{cls}.csv"
    io.write_index(index, rows)
    rdir = root / "runs" / run / cls
    for n in range(len(rows)):
        io.save_image(rdir / "refs" / f"{n:06d}.png", object_image())
    io.save_maps(rdir / "anomaly_maps.npy", RNG.random((len(rows), 224, 224)))
    return index


@pytest.fixture
def shared(tmp_path, monkeypatch):
    monkeypatch.setenv("SPLATPOSE_ROOT", str(tmp_path))
    make_synthetic(tmp_path)
    make_mad_and_run(tmp_path)
    monkeypatch.setattr(ddata, "test_index_path", lambda cls: tmp_path / "test_index" / f"{cls}.csv")
    monkeypatch.setattr(infer, "RESULTS", tmp_path / "results" / "p3")
    return tmp_path


# ------------------------------------------------------------------- model ----

@pytest.mark.parametrize("mode", ["single", "two"])
def test_detector_output_shape(mode):
    model = Detector(mode, build_backbone("tiny"))
    x = torch.rand(2, 3, 224, 224)
    out = model(x, torch.rand(2, 3, 224, 224) if mode == "two" else None)
    assert out.shape == (2, 1, 224, 224)


def test_two_stream_needs_reference():
    with pytest.raises(ValueError):
        Detector("two", build_backbone("tiny"))(torch.rand(1, 3, 224, 224))


def test_backbone_frozen_and_heads_comparable():
    single = Detector("single", build_backbone("tiny"))
    two = Detector("two", build_backbone("tiny"))
    assert count_parameters(single.backbone) == 0
    single.train()
    assert not single.backbone.net.training
    # same head except the input width of the 1x1 reductions
    assert count_parameters(single.head) < count_parameters(two.head) < 3 * count_parameters(single.head)


def test_two_stream_identical_inputs_give_zero_difference():
    model = Detector("two", build_backbone("tiny"))
    x = torch.rand(1, 3, 224, 224)
    feats = model.features(x, x.clone())
    c = model.backbone.out_channels[0]
    assert torch.allclose(feats[0][:, 2 * c:], torch.zeros_like(feats[0][:, 2 * c:]))


# ------------------------------------------------------------- placeholder ----

@pytest.mark.parametrize("kind", placeholder.PLACEHOLDER_TYPES)
def test_placeholder_defects_respect_the_silhouette(kind):
    img = io.load_image(_tmp_png(object_image()), 224)
    fg = placeholder.object_mask(img)
    out = placeholder.make_defect(img, kind, np.random.default_rng(3))
    assert out is not None
    image, soft = out
    mask = soft >= 0.5
    assert mask.sum() > 0 and image.shape == img.shape
    if kind == "Burrs":
        assert not (mask & fg).any()                         # sticks out of the object
    else:
        assert (mask & ~fg).sum() == 0                       # stays on the object
    assert np.abs(image - img)[mask].mean() > 0.05           # visible change


def _tmp_png(img, _cache={}):
    import tempfile
    from pathlib import Path
    p = Path(tempfile.mkdtemp()) / "x.png"
    io.save_image(p, img)
    return p


def test_fake_reference_is_close_but_not_identical():
    img = io.load_image(_tmp_png(object_image()), 224)
    ref = placeholder.fake_reference(img, np.random.default_rng(0))
    diff = np.abs(ref - img).mean()
    assert 0 < diff < 0.05


# ---------------------------------------------------------------- datasets ----

def test_synthetic_dataset_split_types_and_clean_pairs(shared):
    root = shared / "synthetic" / "synth_t" / CLS
    rows = io.read_index(root / "index.csv")
    tr = ddata.SyntheticDataset([root], "train", clean_pairs="none")
    va = ddata.SyntheticDataset([root], "validation", clean_pairs="extra")
    assert {r["edit_id"] for r in tr.rows}.isdisjoint({r["edit_id"] for r in va.rows})
    assert len(tr.rows) + len(va.rows) == len(rows)
    assert len(va) == 2 * len(va.rows)
    clean = va[len(va.rows)]
    assert clean["label"] == 0 and clean["mask"].sum() == 0 and clean["id"].endswith("#clean")
    s = tr[0]
    assert s["image"].shape == (3, 224, 224) and s["ref"].shape == (3, 224, 224) and s["mask"].shape == (1, 224, 224)
    only = ddata.SyntheticDataset([root], None, edit_types=("Missing",), clean_pairs="none")
    assert {r["edit_type"] for r in only.rows} == {"Missing"}
    assert any(r["defect_type"] == "good" for r in only.rows)          # invisible views kept as negatives


def test_limit_views_keeps_whole_edits(shared):
    root = shared / "synthetic" / "synth_t" / CLS
    ds = ddata.SyntheticDataset([root], None, max_views=6, clean_pairs="none")
    assert len(ds.rows) == 6
    per_edit = {}
    for r in ds.rows:
        per_edit[r["edit_id"]] = per_edit.get(r["edit_id"], 0) + 1
    assert set(per_edit.values()) == {3}


def test_limit_views_exact_count_when_not_a_multiple_of_the_views_per_edit(shared):
    root = shared / "synthetic" / "synth_t" / CLS
    ds = ddata.SyntheticDataset([root], None, max_views=7, clean_pairs="none")
    assert len(ds.rows) == 7
    per_edit = {}
    for r in ds.rows:
        per_edit[r["edit_id"]] = per_edit.get(r["edit_id"], 0) + 1
    assert sorted(per_edit.values()) == [1, 3, 3]                       # only the last edit is cut


def test_mad_test_dataset_alignment_and_refs(shared):
    ds = ddata.MADTestDataset(CLS, "r")
    assert [s["id"] for s in (ds[i] for i in range(len(ds)))] == [r["id"] for r in ds.rows]
    assert ds.masks.shape == (8, 224, 224) and ds.masks[:4].sum() == 0 and ds.masks[4:].sum() > 0
    with pytest.raises(FileNotFoundError):
        ddata.MADTestDataset(CLS, "missing_run")
    assert len(ddata.MADTestDataset(CLS, need_ref=False)) == 8          # single-stream needs no refs


def test_placeholder_dataset_deterministic_per_epoch(shared):
    files = ddata.train_image_paths(CLS)
    ds = ddata.Placeholder2DDataset(files, 12, seed=0)
    a, b = ds[5], ds[5]
    assert torch.equal(a["image"], b["image"]) and torch.equal(a["mask"], b["mask"])
    ds.epoch = 1
    assert not torch.equal(ds[5]["image"], a["image"]) or a["label"] == 0
    assert {ds[i]["defect_type"] for i in range(12)} - {"good"}


# -------------------------------------------------------------- end to end ----

def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_tab2_end_to_end_and_resumable(shared):
    args = ["tab2", "--dataset", "synth_t", "--classes", CLS, "--epochs", "2",
            "--backbone", "tiny", "--num-workers", "0", "--batch-size", "4"]
    experiments.main(args)
    for mode in ("single", "two"):
        exp = shared / "detector" / f"synth_t_{mode}_{CLS}_s0"
        assert (exp / "checkpoint.pt").is_file() and (exp / "done.json").is_file()
        assert not (exp / "last.pt").exists()
        meta = json.loads((exp / "meta.json").read_text())
        assert meta["config"]["mode"] == mode and meta["config"]["data"]["dataset"] == "synth_t"
        maps = io.load_maps(exp / CLS / "anomaly_maps.npy")
        assert maps.shape == (8, 224, 224) and np.isfinite(maps).all()
        assert 0 <= maps.min() and maps.max() <= 1
    rows = _rows(shared / "results" / "p3" / "tab2.csv")
    settings = {r["setting"] for r in rows}
    assert {"splatpose", "single", "two", "two@Stains"} <= settings
    experiments.main(args)                                              # second run: nothing new
    assert len(_rows(shared / "results" / "p3" / "tab2.csv")) == len(rows)


def test_question_experiments_run(shared):
    base = ["--dataset", "synth_t", "--run", "r", "--classes", CLS, "--epochs", "1",
            "--backbone", "tiny", "--num-workers", "0", "--batch-size", "4", "--modes", "two"]
    experiments.main(["q3", *base, "--sizes", "6", "1000"])             # 1000 > available: skipped
    rows = _rows(shared / "results" / "p3" / "q3_size.csv")
    assert {r["value"] for r in rows} == {"6"}
    experiments.main(["twod", *base, "--n-2d", "16"])
    assert any(r["setting"] == "two_2d" for r in _rows(shared / "results" / "p3" / "tab2.csv"))
    experiments.main(["splatpose", "--classes", CLS])
    assert [r["value"] for r in _rows(shared / "results" / "p3" / "tab2.csv") if r["setting"] == "splatpose"] == ["r"]


def test_report_tables(shared):
    from detector import report
    experiments.main(["tab2", "--dataset", "synth_t", "--run", "r", "--classes", CLS, "--epochs", "1",
                      "--backbone", "tiny", "--num-workers", "0", "--batch-size", "4"])
    md = report.table2(classes=(CLS,))
    assert "Unicorn" in md and "97.9" in md
    latex = report.table2(classes=(CLS,), fmt="latex")
    assert "\\toprule" in latex and "*" not in latex
    assert "\\multicolumn{5}{l}{\\textit{Pixel AUROC}} \\\\" in latex
    assert md == report.table2(classes=(CLS,), datasets="synth_t")
    only_other = report.table2(classes=(CLS,), datasets=["other"])         # single / two filtered out
    assert only_other != md and "–" in only_other
    assert "Stains" in report.per_type_table("tab2.csv")
    per_type = report.per_type_table("tab2.csv", datasets="synth_t")
    assert "| two |" in per_type and "| splatpose |" in per_type             # one row per setting
    assert "| two |" not in report.per_type_table("tab2.csv", datasets=["other"])


def test_resolve_runs(shared):
    assert experiments.resolve_runs("auto", [CLS]) == {CLS: "r"}            # the only runs/*/<CLS>/refs
    assert experiments.resolve_runs("x", [CLS]) == {CLS: "x"}
    assert experiments.resolve_runs(f"{CLS}=y,03Mallard=z", [CLS]) == {CLS: "y"}
    with pytest.raises(SystemExit):
        experiments.resolve_runs("03Mallard=z", [CLS])
    (shared / "runs" / "r2" / CLS / "refs").mkdir(parents=True)                 # two candidates
    with pytest.raises(SystemExit):
        experiments.resolve_runs("auto", [CLS])
    (shared / "runs" / "r3" / "03Mallard").mkdir(parents=True)                  # no refs: not a candidate
    with pytest.raises(SystemExit):
        experiments.resolve_runs("auto", ["03Mallard"])


def test_plot_examples(shared):
    import matplotlib
    matplotlib.use("Agg")
    from detector import report
    experiments.main(["tab2", "--dataset", "synth_t", "--classes", CLS, "--epochs", "1", "--modes", "two",
                      "--backbone", "tiny", "--num-workers", "0", "--batch-size", "4"])
    rows = io.read_index(ddata.test_index_path(CLS))
    fig = report.plot_examples(CLS, [rows[0]["id"], rows[-1]["id"]], "r", {"two": f"synth_t_two_{CLS}_s0"})
    assert len(fig.axes) == 2 * 5 and "%" in fig.axes[3].texts[0].get_text()


def test_plot_compare(shared):
    import matplotlib
    matplotlib.use("Agg")
    from detector import report
    experiments.main(["tab2", "--dataset", "synth_t", "--classes", CLS, "--epochs", "1", "--modes", "two",
                      "--backbone", "tiny", "--num-workers", "0", "--batch-size", "4"])
    rows = io.read_index(ddata.test_index_path(CLS))
    fig = report.plot_compare([(CLS, rows[0]["id"]), (CLS, rows[-1]["id"])], {CLS: "r"},
                              {"Image + ref.": {CLS: f"synth_t_two_{CLS}_s0"}})
    assert len(fig.axes) == 2 * 5 and fig.axes[3].texts[0].get_text().endswith("%")
    assert fig.axes[0].get_title() == "Blender test image"


def test_resolve_datasets_and_label():
    assert experiments.resolve_datasets("synth_v3", [CLS]) == {CLS: "synth_v3"}
    assert experiments.resolve_datasets(f"{CLS}=a,03Mallard=b", [CLS, "03Mallard"]) == {CLS: "a", "03Mallard": "b"}
    with pytest.raises(SystemExit):
        experiments.resolve_datasets("03Mallard=b", [CLS])
    assert experiments.dataset_label(["synth_owl_v3", "synth_mallard_v3", "synth_cat_v3"]) == "synth_mix_v3"
    assert experiments.dataset_label(["synth_v1", "synth_v1"]) == "synth_v1"


def test_per_class_datasets_tab2_and_q4(shared):
    other = "03Mallard"
    make_synthetic(shared, cls=other, dataset="synth_m")
    make_mad_and_run(shared, cls=other)
    base = ["--dataset", f"{CLS}=synth_t,{other}=synth_m", "--run", "r", "--classes", CLS, other,
            "--epochs", "1", "--backbone", "tiny", "--num-workers", "0", "--batch-size", "4", "--modes", "two"]
    experiments.main(["tab2", *base])
    tab2 = {(r["class"], r["value"]) for r in _rows(shared / "results" / "p3" / "tab2.csv") if r["setting"] == "two"}
    assert tab2 == {(CLS, "synth_t"), (other, "synth_m")}
    experiments.main(["q4", *base])                                     # reuses the two heads above
    rows = [r for r in _rows(shared / "results" / "p3" / "q4_cross_object.csv") if "@" not in r["setting"]]
    assert len(rows) == 2 * 3
    meta = json.loads((shared / "detector" / f"synth_m_two_without{CLS}_s0" / "meta.json").read_text())
    assert meta["config"]["data"]["dataset"] == {other: "synth_m"}


def test_pixel_metrics_equal_sklearn():
    """The low-memory pixel metrics (needed for the 3-object validation of Q4) give exactly
    sklearn's values, ties included, and validation_metrics matches the direct computation.
    sklearn gets float64 scores: on float32 its average precision is off by ~1e-8."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    from common.eval import image_scores, postprocess
    from detector import train
    rng = np.random.default_rng(1)
    for _ in range(5):
        y = rng.random(5000) < 0.05
        s = np.round(rng.random(5000) * 0.7 + y * 0.3, 2).astype(np.float32)   # many ties
        auroc, ap = train.pixel_metrics(s[y].copy(), s[~y].copy())
        assert abs(auroc - roc_auc_score(y, s.astype(np.float64))) < 1e-12
        assert abs(ap - average_precision_score(y, s.astype(np.float64))) < 1e-12
    masks = np.zeros((150, 32, 32), bool)
    masks[::2, 10:16, 10:18] = True
    maps = np.clip(rng.random((150, 32, 32)) * 0.6 + masks * 0.3, 0, 1).astype(np.float32)
    types = ["Stains" if i % 2 == 0 else "good" for i in range(150)]
    out = train.validation_metrics(maps, masks, types)
    smoothed = postprocess(maps).astype(np.float64)
    assert abs(out["image_auroc"] - roc_auc_score([t != "good" for t in types], image_scores(smoothed))) < 1e-12
    assert abs(out["pixel_auroc"] - roc_auc_score(masks.ravel(), smoothed.ravel())) < 1e-12
    assert abs(out["pixel_ap"] - average_precision_score(masks.ravel(), smoothed.ravel())) < 1e-12
    batches = ((maps[i:i + 16], masks[i:i + 16], types[i:i + 16]) for i in range(0, 150, 16))
    assert train._validation_from_batches(batches, n_pixels=10) == out   # streamed, buffer grows


def test_alignment_silhouette_iou_and_shift():
    from detector import alignment
    img = (object_image() * 255).astype(np.uint8)
    sil = alignment.silhouette(img)
    assert sil[60, 60] and not sil[5, 5] and abs(sil.sum() - 60 * 60) < 120
    moved = alignment.shift_refs([img], 4)[0]
    assert alignment.shift_refs([img], 0)[0].tobytes() == img.tobytes()
    assert 0.8 < alignment.iou(sil, alignment.silhouette(moved)) < 1.0
    band = alignment.mismatch_band(sil, alignment.silhouette(moved))
    assert band.any() and not band[60, 60]


def test_alignment_checks_run(shared):
    """A-E on the fake data: the recomputed head reproduces its saved maps, and moving
    the reference changes the SplatPose rule."""
    from detector import alignment
    experiments.main(["tab2", "--dataset", "synth_t", "--classes", CLS, "--epochs", "1", "--modes", "two",
                      "--backbone", "tiny", "--num-workers", "0", "--batch-size", "4"])
    exp = f"synth_t_two_{CLS}_s0"
    ds = ddata.MADTestDataset(CLS, "r")
    sil_photo, sil_ref = alignment.silhouettes_of(ds)
    head = infer.load_detector_maps(exp, CLS)
    a = alignment.false_alarms(head, ds.defect_types)
    assert 0 <= a["good_above_median_defect"] <= 1
    c = alignment.alignment_link(head, ds.defect_types, sil_photo, sil_ref)
    assert c["misalignment"] < 0.01 and 0 <= c["max_on_mismatch"] <= 1      # refs are exact here
    rows = alignment.shift_experiment(CLS, "r", exp, shifts=(0, 8), test_ds=ds)
    got = {(r["method"], r["shift"]): r for r in rows}
    assert abs(got["head", 0]["image_auroc"] - got["head_saved", 0]["image_auroc"]) < 1e-6
    assert got["splatpose", 0]["image_auroc"] != got["splatpose", 8]["image_auroc"] or \
        got["splatpose", 0]["pixel_auroc"] != got["splatpose", 8]["pixel_auroc"]
    e = alignment.training_misalignment("synth_t", CLS, n=4)
    assert len(e) == 4 and (e > 0).all()                                      # ref_jitter is shifted by 1 px
    gaps = alignment.good_appearance(ds, sil_photo, sil_ref)
    assert len(gaps) == ds.defect_types.count("good") and np.nanmax(gaps) < 0.01  # refs are exact here
    f = alignment.appearance_link(head, ds.defect_types, gaps, sil_photo, sil_ref)
    assert 0 <= f["max_inside"] <= 1 and 0 < f["inside_area"] < 1
    plain, aug = alignment.training_appearance("synth_t", CLS, n=4)
    assert len(plain) == len(aug) == 4
    m = alignment.missed_defects(head, ds.defect_types)
    assert 0 <= m["defect_below_median_good"] <= 1
    rows = alignment.appearance_experiment(CLS, "r", exp, amplitudes=(0.0, 0.03), test_ds=ds)
    got = {(r["kind"], r["amplitude"], r["method"]): r for r in rows}
    assert len(rows) == 8 and got["local", 0.0, "head"]["measured_gap"] == 0
    assert abs(got["local", 0.0, "head"]["image_auroc"] - a["image_auroc"]) < 1e-6
    parts = alignment.difference_parts(ds, sil_photo, sil_ref)
    assert len(parts["fine_gap"]) == ds.defect_types.count("good")
    assert np.nanmax(parts["smooth_gap"]) < 0.01 and np.nanmax(parts["fine_gap"]) < 0.01  # refs are exact here
    h = alignment.difference_link(head, ds.defect_types, parts, ds, sil_photo, sil_ref)
    assert {"spearman_fine", "pixel_rho_fine", "max_near_edges", "near_edges_area"} <= set(h)
    modes = {r["score"]: r for r in alignment.score_modes(head, ds.masks, ds.defect_types)}
    assert set(modes) == {"max", "topk"} and abs(modes["max"]["image_auroc"] - a["image_auroc"]) < 1e-9


def test_alignment_perturb_refs():
    from detector import alignment
    img = (object_image() * 255).astype(np.uint8)
    sil = alignment.silhouette(img)
    assert alignment.perturb_refs([img], "local", 0.0)[0].tobytes() == img.tobytes()
    for kind in ("local", "global"):
        out = alignment.perturb_refs([img], kind, 0.03)[0]
        assert abs(alignment.appearance_gap(out, img, sil) - 0.03) < 0.004
        assert (out[~sil] == img[~sil]).all()
    diff = alignment.perturb_refs([img], "global", 0.03)[0].astype(int) - img
    assert len(np.unique(diff[sil])) == 1


def test_alignment_appearance_gap():
    from detector import alignment
    img = (object_image() * 255).astype(np.uint8)
    sil = alignment.silhouette(img)
    inside = alignment.interior(sil, sil)
    assert inside.sum() < sil.sum() and inside[60, 60]
    darker = (img.astype(int) - 20 * sil[..., None]).clip(0, 255).astype(np.uint8)
    assert alignment.appearance_gap(img, img, inside) == 0
    assert abs(alignment.appearance_gap(darker, img, inside) - 20 / 255) < 1e-6


def test_alignment_difference_parts():
    """A smooth change goes to the smooth part; a thin bright line on an inner edge goes to
    the fine part, to the edges and to the bright spots."""
    from detector import alignment
    ref = object_image()
    ref[30:90, 60:90] = (0.35, 0.33, 0.3)                      # two faces: an inner edge at x = 60
    ref = (ref * 255).astype(np.uint8)
    inside = alignment.interior(alignment.silhouette(ref), alignment.silhouette(ref))
    yy, _ = np.mgrid[:120, :120]
    shade = (ref / 255.0 + (0.03 * np.sin(yy / 12.0) * inside)[..., None]).clip(0, 1)
    smooth, fine = alignment.split_difference((shade * 255).astype(np.uint8), ref, inside)
    assert np.abs(smooth[inside]).mean() > 3 * np.abs(fine[inside]).mean()
    line = ref.copy()
    line[34:86, 59:61] = 250                                   # highlight on the inner edge
    smooth, fine = alignment.split_difference(line, ref, inside)
    assert np.abs(fine[inside]).mean() > np.abs(smooth[inside]).mean()
    edges, bright = alignment.edges_and_bright(line, ref, inside)
    assert edges[50, 60] and bright[50, 60] and not edges[50, 40]
    a = np.abs(alignment._gray(line) - alignment._gray(ref))
    assert a[edges].sum() / a[inside].sum() > 0.9


def test_alignment_pose_check():
    """Extremes first (#0-#19), then the middle; every good image exactly once; false
    alarms and ranks computed on the good images only."""
    from detector import alignment
    rng = np.random.default_rng(0)
    types = ["good"] * 36 + ["Stains"] * 10
    head, sp = rng.random(46), rng.random(46) * 1000
    order = alignment.pose_check_order(head[:36])
    assert sorted(j for _, j in order) == list(range(36))
    top = set(np.argsort(-head[:36])[:10])
    assert {j for g, j in order[:20] if g == "alto"} == top and all(g == "medio" for g, _ in order[20:])
    rows = alignment.pose_check_table(types, head, sp, wrong=[0, 21], doubtful=[21])
    assert [r["n"] for r in rows if r["wrong_pose"]] == [0, 21] and sum(r["doubtful"] for r in rows) == 1
    assert sorted(r["head_rank"] for r in rows) == list(range(1, 37))
    med = np.median(head[36:])
    assert sum(r["head_above_defect_median"] for r in rows) == int((head[:36] > med).sum())


def test_alignment_crop_box():
    from detector import alignment
    m = np.zeros((224, 224), bool)
    m[100:140, 50:70] = True
    ys, xs = alignment.crop_box(m, margin=10)
    assert ys.stop - ys.start == xs.stop - xs.start == 60                 # square, longest side + 2 margins
    assert m[ys, xs].sum() == m.sum()                                     # the whole object is inside
    m[:] = False
    m[0:5, 200:224] = True                                                # near the border: stays inside the image
    ys, xs = alignment.crop_box(m, margin=10)
    assert ys.start >= 0 and xs.stop <= 224 and m[ys, xs].sum() == m.sum()
    assert alignment.crop_box(np.zeros((8, 8), bool)) == (slice(0, 8), slice(0, 8))


def test_local_appearance_on_the_object_only():
    img = (object_image(spot=(60, 60, 6)) * 255).astype(np.uint8)
    sil = ddata.silhouette(img)
    out = ddata.local_appearance(img, np.random.default_rng(0), max_amplitude=0.03)
    assert out.dtype == np.uint8 and out.shape == img.shape
    assert (out[~sil] == img[~sil]).all()
    d = np.abs(out.astype(int) - img).mean(axis=2)[sil] / 255
    assert 0 < d.mean() <= 0.03 + 0.003 and len(np.unique(d)) > 2        # varies across the object
    assert (out[57:63, 57:63] != img[57:63, 57:63]).any()                  # the defect area too: no hole


def test_localaug_experiment(shared):
    import json
    experiments.main(["localaug", "--dataset", "synth_t", "--classes", CLS, "--epochs", "1", "--modes", "two",
                      "--backbone", "tiny", "--num-workers", "0", "--batch-size", "4"])
    rows = _rows(shared / "results" / "p3" / "ablation_local_aug.csv")
    assert {r["value"] for r in rows if r["setting"] == "two"} == {"base", "local_aug"}
    meta = json.loads((shared / "detector" / f"synth_t_two_{CLS}_localaug_s0" / "meta.json").read_text())
    assert meta["config"]["data"]["aug"] == {"appearance_prob": 0.5}
    base = json.loads((shared / "detector" / f"synth_t_two_{CLS}_s0" / "meta.json").read_text())
    assert base["config"]["data"]["aug"] == {}


def test_synthetic_dataset_applies_local_appearance(shared):
    root = shared / "synthetic" / "synth_t" / CLS

    def refs(prob):
        torch.manual_seed(0)
        ds = ddata.SyntheticDataset([root], "train", train_aug=True, jitter_prob=0.0, clean_prob=0.0,
                                    photometric_aug=False, appearance_prob=prob)
        changed = []
        for i in range(len(ds)):
            ref = (ds[i]["ref"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            cached = ds.cache[i][1]
            changed.append(not (np.array_equal(ref, cached) or np.array_equal(ref, cached[:, ::-1])))
        return changed

    assert not any(refs(0.0)) and all(refs(1.0))
