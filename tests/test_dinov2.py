"""Task B5 on CPU: real files on a fake Drive, tiny fakes in place of EfficientNet-B4 and DINOv2."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("cv2")
pytest.importorskip("sklearn")

from analysis import metrics  # noqa: E402
from common import io, paths  # noqa: E402
from extensions.dinov2 import perturb as pt  # noqa: E402
from extensions.dinov2 import run, scorers  # noqa: E402

CLS = "03Mallard"
SIZE = 56                      # test images; refs are saved at 28, like 800 and 400


class FakeDino(nn.Module):
    """get_intermediate_layers of the DINOv2 hub models, on a fixed random patch embedding."""

    patch_size = 14

    def __init__(self, dim=8, n_blocks=12):
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Conv2d(3, dim, 14, stride=14)
        self.n_blocks = n_blocks
        self.calls = []

    def get_intermediate_layers(self, x, n=1, reshape=False, norm=True):
        assert reshape and norm and x.shape[-1] % 14 == 0
        blocks = list(range(self.n_blocks - n, self.n_blocks)) if isinstance(n, int) else list(n)
        self.calls.append((x.shape[-1], blocks))
        f = self.embed(x)
        return tuple(f * (b + 1) for b in blocks)


def fake_effnet(x):
    """Two 'feature levels' like the pyramid of EfficientNet."""
    return [x.mean(1, keepdim=True), nn.functional.avg_pool2d(x, 4)]


def image(defect=None, shift=0, size=SIZE):
    img = np.full((size, size, 3), 255, np.uint8)
    a, b = size // 4 + shift, 3 * size // 4 + shift
    img[a:b, a:b] = (120, 90, 60)
    if defect is not None:
        y, x = defect
        img[y:y + 6, x:x + 6] = (10, 10, 200)
    return img


def as_ref(u8):
    """What SplatPose saves: the defect-free render at half the size of the test image."""
    from PIL import Image
    return np.asarray(Image.fromarray(u8).resize((u8.shape[0] // 2,) * 2, Image.BILINEAR))


@pytest.fixture
def drive(tmp_path, monkeypatch):
    """Fake shared folder: one class with 6 test images, and every run B5 reads, with refs and maps."""
    monkeypatch.setenv("SPLATPOSE_ROOT", str(tmp_path / "drive"))
    monkeypatch.setattr(run, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(run, "CSV", {e: tmp_path / "results" / f"dinov2_{e}.csv" for e in run.EXPERIMENTS})
    monkeypatch.setattr(run, "INDEX_DIR", tmp_path / "index")
    small = {"dinov2_392_b12": dict(size=28, blocks=(11,)), "dinov2_392_b3-6-9-12": dict(size=28, blocks=(2, 5, 8, 11)),
             "dinov2_224_b3-6-9-12": dict(size=14, blocks=(2, 5, 8, 11))}
    monkeypatch.setattr(scorers, "DINO_CONFIGS", small)
    monkeypatch.setattr(run, "DINO_CONFIGS", small)

    mad = paths.mad_dir()
    rows = []
    for k, (dtype, defect) in enumerate([("good", None), ("good", None), ("Burrs", (10, 10)), ("Burrs", (20, 30)),
                                         ("Stains", (30, 15)), ("Stains", (16, 34))]):
        name = f"{k:03d}.png"
        io.save_image(mad / CLS / "test" / dtype / name, image(defect).astype(np.float32) / 255)
        mask = ""
        if defect:
            m = np.zeros((SIZE, SIZE), np.float32)
            m[defect[0]:defect[0] + 6, defect[1]:defect[1] + 6] = 1
            mask = f"ground_truth/{dtype}/{k:03d}_mask.png"
            io.save_soft_mask(mad / CLS / mask, m)
        rows.append({"id": f"{dtype}/{name}", "image_path": f"test/{dtype}/{name}", "label": int(bool(defect)),
                     "defect_type": dtype, "mask_path": mask})
    io.write_index(tmp_path / "index" / f"{CLS}.csv", rows)

    effnet = scorers.EffNetScorer("cpu", backbone=fake_effnet)
    tests = [run._u8(mad / CLS / r["image_path"]) for r in rows]
    for r in run.needed_runs(CLS):
        shift = 0 if r in ("default_s0", run.MAIN_RUNS[CLS]) else 2       # the ablation runs are a bit off
        refs = [as_ref(image(shift=shift)) for _ in rows]
        for i, ref in enumerate(refs):
            io.save_image(run.refs_dir(r, CLS) / f"{i:06d}.png", ref.astype(np.float32) / 255)
        maps = np.stack([effnet(t, run._u8(run.refs_dir(r, CLS) / f"{i:06d}.png")) for i, t in enumerate(tests)])
        io.save_maps(paths.run_dir(r, CLS) / "anomaly_maps.npy", maps)

    dino = FakeDino()
    monkeypatch.setattr(scorers, "load_dinov2", lambda device="cpu": dino)
    monkeypatch.setattr(run, "Scorers", lambda: scorers.Scorers("cpu", effnet_backbone=fake_effnet))
    return SimpleNamespace(tmp=tmp_path, rows=rows, dino=dino, effnet=effnet)


# ----------------------------------------------------------------- scorers ----

def test_dino_scorer_maps():
    s = scorers.DinoScorer(FakeDino(), size=56, blocks=(2, 11), device="cpu")
    clean, broken = image(), image(defect=(0, 0))
    same = s(clean, clean)
    assert same.shape == (224, 224) and same.dtype == np.float32 and np.allclose(same, 0, atol=1e-5)
    diff = s(broken, clean)
    assert diff[:56, :56].mean() > 10 * diff[112:, 112:].mean()          # high where the defect is
    assert s.name == "dinov2_56_b3-12"
    with pytest.raises(ValueError):
        scorers.DinoScorer(FakeDino(), size=400, device="cpu")


def test_effnet_scorer_is_splatpose_scoring():
    """Same numbers as pipeline.scoring on images loaded with io.load_image at 224."""
    from pipeline.scoring import FeatureScorer
    test, ref = image(defect=(10, 10), size=800), as_ref(image(size=800))
    ours = scorers.EffNetScorer("cpu", backbone=fake_effnet)(test, ref)
    theirs = FeatureScorer(fake_effnet, "cpu")(scorers.resize(test, 224), scorers.resize(ref, 224))
    assert np.array_equal(ours, theirs)


# ------------------------------------------------------------- perturbations ----

def test_perturbations():
    ref = as_ref(image(size=448))                                         # 224 px
    assert pt.perturb(ref, "none", 0) is ref
    for name in pt.PERTURBATIONS[1:]:
        a, b = pt.perturb(ref, name, 3), pt.perturb(ref, name, 3)
        assert a.shape == ref.shape and a.dtype == np.uint8 and np.array_equal(a, b)    # same error for every method
        assert not np.array_equal(a, ref)
    # a shift of 8 px at 224 moves the object by 8 px whatever the size of the ref
    for size in (224, 448):
        r = as_ref(image(size=2 * size))
        s = pt.perturb(r, "shift8", 5)
        moved = np.hypot(*(np.array(np.nonzero(s[..., 0] < 200)).mean(1) - np.array(np.nonzero(r[..., 0] < 200)).mean(1)))
        assert abs(moved * 224 / size - 8) < 1
    assert not np.array_equal(pt.perturb(ref, "shift4", 1), pt.perturb(ref, "shift4", 2))   # direction per row
    with pytest.raises(ValueError):
        pt.perturb(ref, "zoom2", 0)


# ---------------------------------------------------------------- experiments ----

def _csv(path):
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_check_passes_on_saved_maps_and_fails_on_others(drive):
    assert run.main(["check", "--classes", CLS, "--mad_path", str(paths.mad_dir())]) == 0
    wrong = paths.run_dir(run.PERTURB_RUN, CLS) / "anomaly_maps.npy"
    io.save_maps(wrong, np.random.default_rng(0).random((len(drive.rows), 224, 224)))
    assert run.main(["check", "--classes", CLS, "--mad_path", str(paths.mad_dir())]) == 1


def test_all_experiments_resumable(drive, capsys):
    args = ["all", "--classes", CLS, "--mad_path", str(paths.mad_dir())]
    assert run.main(args) == 0

    main = _csv(run.CSV["main"])
    assert {r["setting"] for r in main} == {"effnet", *scorers.DINO_CONFIGS}
    assert {r["value"] for r in main} == {run.MAIN_RUNS[CLS]}
    # EfficientNet of the main table is the saved map of the run: nothing recomputed for it
    assert not (run.out_dir("effnet", run.MAIN_RUNS[CLS], CLS) / "anomaly_maps.npy").exists()
    saved = metrics.evaluate_maps(paths.run_dir(run.MAIN_RUNS[CLS], CLS) / "anomaly_maps.npy", paths.mad_dir(), CLS,
                                  run.INDEX_DIR)
    assert float(next(r for r in main if r["setting"] == "effnet")["image_auroc"]) == pytest.approx(saved["image_auroc"])

    runs = _csv(run.CSV["runs"])
    assert len(runs) == 2 * len(run.robust_runs(CLS))
    assert {r["setting"] for r in runs} == {f"{m}/{g}" for m in run.ROBUST_METHODS for g in ("pose_steps", "gs_iters", "views")}

    pert = _csv(run.CSV["perturb"])
    assert {(r["setting"], r["value"]) for r in pert} == {(m, p) for m in run.ROBUST_METHODS for p in pt.PERTURBATIONS}
    # EfficientNet recomputed without errors == the saved maps of default_s0
    none = next(r for r in pert if r["setting"] == "effnet" and r["value"] == "none")
    base = next(r for r in runs if r["setting"] == "effnet/pose_steps" and r["value"] == "175")
    assert float(none["image_auroc"]) == pytest.approx(float(base["image_auroc"]))
    assert _csv(run.CSV["perturb"].with_name("dinov2_perturb_per_type.csv"))

    out = run.out_dir(run.ROBUST_DINO, run.PERTURB_RUN, CLS, "shift4")
    meta = json.loads((out / "meta.json").read_text())
    assert meta["perturbation"] == "shift4" and meta["input_size"] == 28 and meta["blocks"] == [2, 5, 8, 11]
    assert io.load_maps(out / "anomaly_maps.npy").shape == (len(drive.rows), 224, 224)

    # second time: no map computed again, same rows
    n_calls = len(drive.dino.calls)
    before = {e: _csv(p) for e, p in run.CSV.items()}
    assert run.main(args) == 0
    assert len(drive.dino.calls) == n_calls
    assert {e: _csv(p) for e, p in run.CSV.items()} == before

    run.report([CLS])
    printed = capsys.readouterr().out
    assert "pose_steps" in printed and "shift8" in printed


def test_interrupted_map_is_computed_again(drive):
    """A crash while computing leaves no maps file: the next launch redoes that map only."""
    calls = {"n": 0}
    real = run.compute_maps

    def crash(scorer, images, r, perturbation="none"):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real(scorer, images, r, perturbation)

    run.compute_maps = crash
    try:
        with pytest.raises(KeyboardInterrupt):
            run.main(["main", "--classes", CLS, "--mad_path", str(paths.mad_dir())])
    finally:
        run.compute_maps = real
    done = [m for m in scorers.DINO_CONFIGS if (run.out_dir(m, run.MAIN_RUNS[CLS], CLS) / "anomaly_maps.npy").is_file()]
    assert len(done) == 1
    assert not list(run.ext_root().rglob("tmp_*"))
    assert run.main(["main", "--classes", CLS, "--mad_path", str(paths.mad_dir())]) == 0
    assert len(_csv(run.CSV["main"])) == 1 + len(scorers.DINO_CONFIGS)


def test_missing_refs_skip_only_that_experiment(drive, capsys):
    ref = run.refs_dir("views42_s0", CLS) / "000003.png"
    ref.unlink()
    assert run.main(["all", "--classes", CLS, "--mad_path", str(paths.mad_dir())]) == 1
    out = capsys.readouterr().out
    assert "runs: SKIPPED" in out and "000003" not in out and "rows [3]" in out
    assert _csv(run.CSV["main"]) and _csv(run.CSV["perturb"])          # the others are done
    run.print_status([CLS])
    assert "views42_s0" in capsys.readouterr().out


def test_robust_runs_of_unicorn_use_the_b3_retraining():
    gs = [r for g, _, r in run.robust_runs("02Unicorn") if g == "gs_iters"]
    assert gs == ["b3unicorn_iters3k_s0", "b3unicorn_iters7k_s0", "b3unicorn_s0"]
    assert [r for g, _, r in run.robust_runs("16Cat") if g == "gs_iters"] == ["iters3k_s0", "iters7k_s0", "default_s0"]


def test_figure_from_the_results(tmp_path):
    pytest.importorskip("matplotlib")
    from extensions.dinov2 import figure

    for metric in ("image_auroc", "aupro"):
        out = figure.plot(tmp_path / metric, metric=metric)
        assert out.with_suffix(".pdf").stat().st_size > 0 and out.with_suffix(".png").stat().st_size > 0
    means, counts = figure.class_means(run.CSV["perturb"])
    assert set(counts.values()) == {len(paths.CLASSES)}
    for experiment, group, _, ticks in figure.PANELS:   # every point of the figure is in the CSVs
        data = figure.class_means(run.CSV[experiment])[0]
        for method in figure.METHODS:
            assert len(figure.series(data, group, method, [v for v, _, _ in ticks])) == len(ticks)
