"""Pipeline of task B3, on CPU: the GPU parts are replaced by fakes (Engine) or by toy models."""
import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from analysis import metrics, tables
from common import io, paths, poses
from pipeline import ablation, run_splatpose as rs
from pipeline.coarse import load_train_views

CLS = "02Unicorn"


# --------------------------------------------------------------- fake data ----

def _png(path, value, size=40):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size, size, 3), value, np.uint8)).save(path)


@pytest.fixture
def shared(tmp_path, monkeypatch):
    """A shared folder with 5 training views, 6 test images and the splats of one class."""
    monkeypatch.setenv("SPLATPOSE_ROOT", str(tmp_path))
    mad = paths.mad_dir() / CLS
    frames = []
    for i in (3, 0, 4, 1, 2):       # the order of the json is not the order of the files
        c2w = np.eye(4)
        c2w[:3, 3] = [i, 0, 4]
        frames.append({"file_path": f"./train/good/{i}.png", "transform_matrix": c2w.tolist()})
    for i in range(5):
        _png(mad / "train" / "good" / f"{i:03d}.png", 10 * i)
    (mad / "transforms.json").write_text(json.dumps({"camera_angle_x": 0.7, "frames": frames}))
    for t in io.DEFECT_TYPES:
        for i in range(3 if t == "good" else 1):
            _png(mad / "test" / t / f"{i}.png", 200)
            if t != "good":
                m = np.zeros((40, 40), np.uint8)
                m[10:20, 10:20] = 255
                (mad / "ground_truth" / t).mkdir(parents=True)
                Image.fromarray(m).save(mad / "ground_truth" / t / f"{i}_mask.png")
    io.write_index(tmp_path / "index" / f"{CLS}.csv", io.build_test_index(paths.mad_dir(), CLS))
    for it in ablation.GS_ITERS:
        ply = paths.splat_ply("default_s0", CLS, it)
        ply.parent.mkdir(parents=True)
        ply.write_bytes(b"x" * it)
    return tmp_path


class FakeEngine:
    """Same interface as rs.Engine. Can crash after some images, like a Colab disconnection."""

    def __init__(self, crash_after=None):
        self.crash_after, self.coarse, self.refined, self.splats = crash_after, 0, [], []

    def matcher(self, views):
        def best(image):
            self.coarse += 1
            return self.coarse % len(views.paths), 100
        return best

    def refiner(self, ply, fov_x):
        assert fov_x == 0.7
        self.splats.append(ply)

        def refine(image, c2w, k_values, seed):
            assert image.shape == (800, 800, 3)
            if self.crash_after is not None and len(self.refined) >= self.crash_after:
                raise KeyboardInterrupt
            self.refined.append(seed)
            return [SimpleNamespace(k=k, R=np.eye(3), T=np.array([0.001 * k, 0, seed]),
                                    render=np.full((800, 800, 3), 0.5), ms=float(k)) for k in k_values]
        return refine

    def score(self, test_image, reference):
        assert test_image.shape == reference.shape == (224, 224, 3)
        return np.full((224, 224), len(self.refined), np.float32)


def _run(shared, engine, **kw):
    return rs.run_class(CLS, engine=engine, index_dir=shared / "index", **kw)


# ------------------------------------------------------------------- tests ----

def test_run_names():
    assert rs.run_name("default_s0") == "default_s0"
    assert rs.run_name("default_s1", k=100) == "k100_s1"
    assert rs.run_name("default_s0", iteration=7000) == "iters7k_s0"
    assert rs.run_name("views42_s0") == "views42_s0"
    assert rs.run_name("views42_s0", 3000, 25) == "views42_iters3k_k25_s0"
    with pytest.raises(ValueError):
        rs.run_name("to_delete")


def test_train_views_matched_by_number(shared):
    views = load_train_views(paths.mad_dir(), CLS)
    assert [p.name for p in views.paths] == [f"{i:03d}.png" for i in range(5)]
    assert views.c2w[:, 0, 3].tolist() == [0, 1, 2, 3, 4]
    views.paths[0].unlink()
    with pytest.raises(ValueError):
        load_train_views(paths.mad_dir(), CLS)


def test_artifacts_follow_the_contract(shared):
    names = _run(shared, FakeEngine(), k_values=(25, 175))
    assert names == {25: "k25_s0", 175: "default_s0"}
    for k, name in names.items():
        out = paths.run_dir(name, CLS)
        assert rs.is_complete(out, 6)
        coarse, est = np.load(out / "coarse_poses.npy"), np.load(out / "est_poses.npy")
        assert coarse.shape == est.shape == (6, 4, 4) and est.dtype == np.float64
        # row i comes from test image i and from the snapshot k
        expected = np.stack([poses.splatpose_to_c2w(coarse[i], np.eye(3), [0.001 * k, 0, i]) for i in range(6)])
        np.testing.assert_allclose(est, expected)
        np.testing.assert_allclose(np.load(out / "est_poses_k.npz")[f"k{k}"], est)
        assert io.load_maps(out / "anomaly_maps.npy")[:, 0, 0].tolist() == [1, 2, 3, 4, 5, 6]
        assert Image.open(out / "refs" / "000000.png").size == (400, 400)
        meta = json.loads((out / "meta.json").read_text())
        assert (meta["run"], meta["k"], meta["iteration"], meta["n_views"], meta["seed"]) == (name, k, 30000, 5, 0)
        times = json.loads((out / "times.json").read_text())
        assert times["refinement_ms"] == [k] * 6 and len(times["coarse_ms"]) == len(times["scoring_ms"]) == 6


def test_resume_after_disconnection(shared):
    first = FakeEngine(crash_after=4)
    with pytest.raises(KeyboardInterrupt):
        _run(shared, first)
    assert not (paths.run_dir("default_s0", CLS) / "anomaly_maps.npy").exists()
    second = FakeEngine()
    _run(shared, second)
    assert first.refined + second.refined == [0, 1, 2, 3, 4, 5]     # nothing lost, nothing repeated
    assert second.coarse == 0
    third = FakeEngine()
    _run(shared, third)
    assert third.refined == []      # already complete


def test_limit_is_continued_by_the_full_run(shared):
    trial = FakeEngine()
    _run(shared, trial, limit=2)
    assert trial.refined == [0, 1] and trial.coarse == 2
    assert not (paths.run_dir("default_s0", CLS) / "meta.json").exists()
    full = FakeEngine()
    _run(shared, full)
    assert full.refined == [2, 3, 4, 5] and full.coarse == 4


def test_interrupted_overwrite_is_not_taken_as_complete(shared):
    _run(shared, FakeEngine())
    with pytest.raises(KeyboardInterrupt):
        _run(shared, FakeEngine(crash_after=2), overwrite=True)
    engine = FakeEngine()
    _run(shared, engine)
    assert engine.refined == [2, 3, 4, 5]


def test_partial_results_of_another_splat_are_refused(shared):
    with pytest.raises(KeyboardInterrupt):
        _run(shared, FakeEngine(crash_after=2))
    paths.splat_ply("default_s0", CLS).write_bytes(b"retrained")
    with pytest.raises(RuntimeError, match="splat_bytes"):
        _run(shared, FakeEngine())


def test_ablation_end_to_end(shared):
    engine = FakeEngine()
    for iteration, k_values in ablation.jobs():
        _run(shared, engine, iteration=iteration, k_values=k_values)
    assert engine.coarse == 6                   # LoFTR poses computed once for all the splats
    assert len(engine.refined) == 4 * 6         # and one refinement for all the values of k
    assert [int(p.parent.name.split("_")[1]) for p in engine.splats] == [30000, 15000, 7000, 3000]

    out = shared / "ablation.csv"
    for _ in range(2):      # evaluating twice does not duplicate the rows
        ablation.evaluate(CLS, "default_s0", out, index_dir=shared / "index", with_aupro=False)
    results = tables.load(out)
    assert set(results) == {(CLS, "pose_steps", str(k)) for k in ablation.POSE_STEPS} | \
                           {(CLS, "gs_iters", str(i)) for i in ablation.GS_ITERS}
    text = tables.table1("", out, classes=(CLS,))
    assert "GS iterations: 30k (default)" in text and "Pose refinement steps: 175 (default)" in text


def test_splats_and_coarse_poses_of_another_run(shared):
    """Federico's runs: other names, and coarse poses to reuse instead of running LoFTR."""
    ply = paths.splat_ply("a1_02unicorn_30k_uint8_s0", CLS)
    ply.parent.mkdir(parents=True)
    ply.write_bytes(b"x")
    views = load_train_views(paths.mad_dir(), CLS)
    theirs = paths.run_dir("a1_pose", CLS)
    theirs.mkdir(parents=True)
    np.save(theirs / "coarse_poses.npy", views.c2w[[4, 0, 1, 1, 2, 3]])
    (theirs / "times.json").write_text(json.dumps({"coarse_ms": [10.0] * 6}))
    engine = FakeEngine()
    names = _run(shared, engine, splat_run="a1_02unicorn_30k_uint8_s0", run="default_s0", coarse_from="a1_pose",
                 k_values=(100, 175))
    assert names == {100: "k100_s0", 175: "default_s0"} and engine.coarse == 0 and engine.splats == [ply]
    out = paths.run_dir("default_s0", CLS)
    assert np.load(out / "coarse_poses.npy")[:, 0, 3].tolist() == [4, 0, 1, 1, 2, 3]
    assert json.loads((out / "times.json").read_text())["coarse_ms"] == [10.0] * 6
    assert "a1_02unicorn" in json.loads((out / "meta.json").read_text())["splat"]

    np.save(theirs / "coarse_poses.npy", views.c2w[[4, 0, 1, 1, 2, 3]] + 0.1)      # not training poses
    with pytest.raises(ValueError, match="other training views"):
        _run(shared, FakeEngine(), run="other_s0", coarse_from="a1_pose")


@pytest.mark.parametrize("saved, expected", [("npy", [7.0] * 6), ("nothing", [None] * 6)])
def test_coarse_times_outside_times_json(shared, saved, expected):
    """The 02Unicorn run of A keeps them in coarse_ms.npy: the poses must be reusable anyway."""
    views = load_train_views(paths.mad_dir(), CLS)
    theirs = paths.run_dir("a1_pose", CLS)
    theirs.mkdir(parents=True)
    np.save(theirs / "coarse_poses.npy", views.c2w[[4, 0, 1, 1, 2, 3]])
    (theirs / "times.json").write_text(json.dumps({"scoring_ms": [1.0] * 6}))
    if saved == "npy":
        np.save(theirs / "coarse_ms.npy", np.full(6, 7.0))
    engine = FakeEngine()
    _run(shared, engine, run="default_s0", coarse_from="a1_pose")
    assert engine.coarse == 0
    assert json.loads((paths.run_dir("default_s0", CLS) / "times.json").read_text())["coarse_ms"] == expected


def test_missing_splats_are_found_before_starting(shared, capsys):
    assert ablation.missing_splats([CLS], "default_s0") == []
    paths.splat_ply("default_s0", CLS, 7000).unlink()
    assert ablation.missing_splats([CLS], "default_s0", "pose_steps") == []
    with pytest.raises(SystemExit):
        ablation.main(["--classes", CLS])
    assert "iteration_7000" in capsys.readouterr().err


def test_ablation_only_one_part():
    assert ablation.jobs("gs_iters")[0] == (30000, (175,)) and len(ablation.jobs("gs_iters")) == 4
    assert ablation.jobs("pose_steps") == [(30000, ablation.POSE_STEPS)]
    assert {s for s, _, _ in ablation.settings("default_s0", "gs_iters")} == {"gs_iters"}


# ------------------------------------------------- torch parts, toy models ----

def test_snapshots_equal_separate_runs():
    """k = 5 and 12 read from one run of 20 steps = the loop of main_pose_estimation() with k = 5 and 12."""
    torch = pytest.importorskip("torch")
    from pipeline.refine import photometric_loss, refine_pose

    class Motion(torch.nn.Module):      # stands for camera_transf(), which needs CUDA
        def __init__(self):
            super().__init__()
            self.t = torch.nn.Parameter(torch.tensor([1e-6, -1e-6, 0.0]))

        def forward(self):
            return torch.eye(3), self.t, None

    ys, xs = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 32), indexing="ij")

    def render(motion):     # a blob that moves with T
        _, t, _ = motion()
        blob = torch.exp(-((xs - t[0]) ** 2 + (ys - t[1]) ** 2) / 0.1)
        return torch.stack([1 - blob, 1 - 0.5 * blob, 1 - blob * (1 + t[2])])

    goal = Motion()
    goal.t.data = torch.tensor([0.15, -0.1, 0.0])
    target = render(goal).detach()

    def original(k):        # k updates, then one more render
        motion = Motion()
        optimizer = torch.optim.Adam(motion.parameters(), lr=0.001, betas=(0.9, 0.999))
        for iters in range(k):
            optimizer.zero_grad()
            photometric_loss(render(motion), target).backward()
            optimizer.step()
            for group in optimizer.param_groups:
                group["lr"] = 0.01 * (0.8 ** ((iters + 1) / 100))
        return motion.t.detach().clone().numpy(), render(motion).detach()

    snaps = refine_pose(render, target, Motion(), [12, 5, 20])
    assert [s.k for s in snaps] == [5, 12, 20]
    for s in snaps:
        t, image = original(s.k)
        np.testing.assert_allclose(s.T, t, atol=1e-7)
        np.testing.assert_allclose(s.render, image.clamp(0, 1).permute(1, 2, 0).numpy(), atol=1e-6)
    errors = [np.abs(s.T[:2] - [0.15, -0.1]).max() for s in snaps]
    assert errors[0] > errors[1] > errors[2]
    with pytest.raises(ValueError):
        refine_pose(render, target, Motion(), [0, 5])


def test_fast_matching_counts_like_the_original():
    """Cached features, batches and no fine level give the same counts as one full LoFTR call per pair."""
    torch = pytest.importorskip("torch")
    for module in ("kornia", "cv2", "yacs", "einops"):
        pytest.importorskip(module)
    from PAD_utils.loftr import LoFTR, default_cfg
    from pipeline.coarse import CoarseMatcher
    torch.manual_seed(0)
    cfg = deepcopy(default_cfg)
    cfg["coarse"]["temp_bug_fix"] = True
    cfg["match_coarse"]["thr"] = 0.0        # random weights: keep every mutual nearest neighbour
    net = LoFTR(config=cfg).eval()
    query = torch.rand(1, 96, 96)
    train = [(query * w + torch.rand(1, 96, 96) * (1 - w)) for w in (0.0, 0.5, 1.0, 0.2, 0.8)]
    expected = []
    for img in train:
        batch = {"image0": query[None], "image1": img[None]}
        with torch.no_grad():
            net(batch)
        expected.append(len(batch["mconf"]))
    matcher = CoarseMatcher(net, train, device="cpu", batch_size=2)
    assert len(set(expected)) > 1
    assert matcher.count(query).tolist() == expected
    assert matcher.best(query) == (int(np.argmax(expected)), max(expected))


def test_score_equals_the_original_formula():
    torch = pytest.importorskip("torch")
    from pipeline.scoring import MEAN, STD, FeatureScorer

    def backbone(x):
        return [torch.nn.functional.avg_pool2d(x, s) * s for s in (2, 4, 8, 16)]

    rng = np.random.default_rng(0)
    test, ref = rng.random((2, 224, 224, 3), dtype=np.float32)
    got = FeatureScorer(backbone, device="cpu")(test, ref)

    def prepare(x):
        x = (x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
        return torch.from_numpy(x).permute(2, 0, 1)[None]
    criterion = torch.nn.MSELoss(reduction="none")
    a, b = prepare(ref), prepare(test)
    score = criterion(a, b).sum(1, keepdim=True)
    for fa, fb in zip(backbone(a), backbone(b)):
        score += torch.nn.functional.interpolate(criterion(fa, fb).sum(1, keepdim=True), size=224, mode="bilinear",
                                                 align_corners=False)
    np.testing.assert_allclose(got, score[0, 0].numpy(), rtol=1e-4)
    assert np.abs(FeatureScorer(backbone, device="cpu")(test, test)).max() == 0
