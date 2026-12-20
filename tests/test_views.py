"""Task B4 on CPU: real subsets and real files, the GPU parts (training, LoFTR, refinement) are fakes."""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("sklearn")

from analysis import metrics, tables  # noqa: E402
from common import io, paths  # noqa: E402
from pipeline import run_splatpose as rs, views  # noqa: E402
from prepare_lego_ad import fix_mad_filenames  # noqa: E402
from tests.test_pipeline import FakeEngine  # noqa: E402
from tests.test_prepare import N_TRAIN, make_fake_mad, run  # noqa: E402

CLS = "02Unicorn"


class ViewsEngine(FakeEngine):
    """Remembers the training views LoFTR receives."""

    def __init__(self, crash_after=None):
        super().__init__(crash_after)
        self.views = []

    def matcher(self, train_views):
        self.views.append(train_views)
        return super().matcher(train_views)


@pytest.fixture
def drive(tmp_path, monkeypatch):
    """The shared folder with MAD-Sim (10 training views, 8 test images), its subsets and the default run."""
    monkeypatch.setenv("SPLATPOSE_ROOT", str(tmp_path / "drive"))
    monkeypatch.setattr(views, "SUBSETS", {2: "0.2_0", 5: "0.5_0"})
    monkeypatch.setattr(views, "ALL_VIEWS", N_TRAIN)
    mad_file = make_fake_mad(paths.mad_dir()) / "transforms.json"
    fix_mad_filenames(str(paths.mad_dir()), [CLS])
    meta = json.loads(mad_file.read_text())
    meta["camera_angle_x"] = 0.7        # the one FakeEngine expects
    mad_file.write_text(json.dumps(meta))
    import cv2
    for mask in (paths.mad_dir() / CLS / "ground_truth").rglob("*.png"):
        image = np.zeros((800, 800), np.uint8)
        image[200:400, 200:400] = 255
        cv2.imwrite(str(mask), image)
    run("prepare_subset_lego_ad.py", "--mad_path", str(paths.mad_dir()), "--out_path", str(paths.mad_subsets_dir()),
        "--classes", CLS, "--splits", "0.2", "0.5", "--link_mode", "copy")
    index = tmp_path / "index"
    io.write_index(index / f"{CLS}.csv", io.build_test_index(paths.mad_dir(), CLS))
    paths.splat_ply("default_s0", CLS).parent.mkdir(parents=True)
    paths.splat_ply("default_s0", CLS).write_bytes(b"x")
    rs.run_class(CLS, engine=FakeEngine(), index_dir=index)

    trainings = []

    def fake_training(command, cwd, check, env):
        """Same files as train_and_render.py -only_train."""
        args = {name: command[command.index(name) + 1] for name in ("-run_name", "-data_path")}
        assert command[1] == "train_and_render.py" and "-only_train" in command and check and cwd == metrics.REPO
        frames = json.loads((Path(args["-data_path"]) / CLS / "transforms_train.json").read_text())["frames"]
        assert (Path(env["SPLATPOSE_ROOT"]) / "data" / "MAD-Sim" / CLS / "transforms.json").is_file()
        splat = Path(env["SPLATPOSE_ROOT"]) / "splats" / args["-run_name"] / CLS
        assert not splat.exists()       # the real one refuses a folder that is not empty
        trainings.append(len(frames))
        for it in (3000, 30000):
            ply = splat / "point_cloud" / f"iteration_{it}" / "point_cloud.ply"
            ply.parent.mkdir(parents=True)
            ply.write_bytes(b"ply%d" % len(frames))
        for f in ("cfg_args", "cameras.json", "meta.json", "chkpnt3000.pth"):
            (splat / f).write_text("{}")

    monkeypatch.setattr(views, "subprocess", SimpleNamespace(run=fake_training))
    return SimpleNamespace(local=tmp_path / "runtime", index=index, trainings=trainings, tmp=tmp_path)


def _all(drive, engine, **kw):
    for n in (2, 5):
        views.run_views(CLS, n, drive.local, engine, index_dir=drive.index, **kw)


def test_ablation_end_to_end(drive):
    engine = ViewsEngine()
    _all(drive, engine)
    assert drive.trainings == [2, 5]
    for n, seen in zip((2, 5), engine.views):
        out = paths.run_dir(f"views{n}_s0", CLS)
        assert rs.is_complete(out, 8) and json.loads((out / "meta.json").read_text())["n_views"] == n
        # LoFTR sees only the views of the subset: the original files, with the poses of those files
        chosen = json.loads((paths.mad_subsets_dir() / views.SUBSETS[n] / "pose" / CLS / "transforms_train.json").read_text())
        pose = {int(f["file_path"][-3:]): np.array(f["transform_matrix"]) for f in chosen["frames"]}
        assert [int(p.stem) for p in seen.paths] == sorted(pose) and len(pose) == n
        for path, c2w in zip(seen.paths, seen.c2w):
            assert path.read_bytes() == (paths.mad_dir() / CLS / "train" / "good" / path.name).read_bytes()
            np.testing.assert_array_equal(c2w, pose[int(path.stem)])
        # on the Drive only the final splat, without checkpoints
        files = {p.relative_to(paths.splat_dir(f"views{n}_s0", CLS)).as_posix()
                 for p in paths.splat_dir(f"views{n}_s0", CLS).rglob("*") if p.is_file()}
        assert files == {"cfg_args", "cameras.json", "meta.json", "point_cloud/iteration_30000/point_cloud.ply"}

    out = drive.tmp / "ablation.csv"
    views.evaluate(CLS, (10, 2, 5), out, drive.local, drive.index)
    first = out.read_text()
    shutil.rmtree(drive.local)      # another session: the metrics are read, nothing is copied again
    views.evaluate(CLS, (2, 5, 10), out, drive.local, drive.index)
    assert out.read_text() == first and not drive.local.exists()
    assert set(tables.load(out)) == {(CLS, "views", str(n)) for n in (2, 5, 10)}
    expected = metrics.evaluate_maps(paths.run_dir("default_s0", CLS) / "anomaly_maps.npy", paths.mad_dir(), CLS, drive.index)
    assert tables.load(out)[(CLS, "views", "10")]["aupro"] == pytest.approx(expected["aupro"])


def test_new_runtime_after_a_disconnection(drive, capsys):
    with pytest.raises(KeyboardInterrupt):
        _all(drive, ViewsEngine(crash_after=3))
    shutil.rmtree(drive.local)
    views.print_status([CLS], (2, 5, 10), drive.index)
    lines = capsys.readouterr().out.splitlines()[-3:]
    assert "splat ready, 3/8 images" in lines[0] and "to train, 0/8 images" in lines[1] and lines[2].endswith("done")
    engine = ViewsEngine()
    _all(drive, engine)
    assert drive.trainings == [2, 5]                                # the first training is not repeated
    assert engine.refined == [3, 4, 5, 6, 7] + list(range(8))       # nor are the images already done
    again = ViewsEngine()
    _all(drive, again)
    assert again.refined == [] and drive.trainings == [2, 5]


def test_interrupted_training_starts_again(drive):
    leftover = drive.local / "splats" / "views2_s0" / CLS / "point_cloud" / "iteration_3000"
    leftover.mkdir(parents=True)
    views.run_views(CLS, 2, drive.local, ViewsEngine(), index_dir=drive.index)
    assert drive.trainings == [2] and paths.splat_ply("views2_s0", CLS).is_file()


def test_incomplete_data_on_the_drive_are_found(drive):
    (paths.mad_dir() / CLS / "ground_truth" / "Burrs" / "001_mask.png").unlink()
    with pytest.raises(FileNotFoundError, match="1 files missing.*Burrs/001_mask.png"):
        _all(drive, ViewsEngine())
    assert not (drive.local / "data" / "MAD-Sim" / CLS).exists()    # so that the next attempt copies it again
    assert views.missing_inputs([CLS], (2, 5, 10)) == [str(paths.loftr_checkpoint())]
    shutil.rmtree(paths.mad_subsets_dir() / "0.5_0")
    (paths.run_dir("default_s0", CLS) / "anomaly_maps.npy").unlink()
    assert len(views.missing_inputs([CLS], (2, 5, 10))) == 3


def test_matcher_is_compared_with_the_default_run(drive, capsys):
    engine = ViewsEngine()
    # FakeEngine answers view 1, 2, 3... in both cases: same choices
    assert views.check_matcher(CLS, drive.local, engine, n_images=8, index_dir=drive.index) == 1.0
    assert len(engine.views[0].paths) == N_TRAIN
    assert views.check_matcher(CLS, drive.local, engine, n_images=8, index_dir=drive.index) == 0.0      # goes on from 9
    assert "another view" in capsys.readouterr().out


def test_pose_summary(drive):
    _all(drive, ViewsEngine())
    est = paths.run_dir("views2_s0", CLS) / "est_poses.npy"
    poses = np.load(paths.run_dir("default_s0", CLS) / "est_poses.npy")
    a = np.radians(20)
    poses[:3, :3, :3] = poses[:3, :3, :3] @ np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    np.save(est, poses)
    assert views.pose_summary(CLS, 2)[1] == 3
    assert views.pose_summary(CLS, 10)[1] == 0
