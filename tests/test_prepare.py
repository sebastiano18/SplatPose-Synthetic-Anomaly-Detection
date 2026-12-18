"""End-to-end check of the MAD-Sim preparation scripts on a tiny fake data set."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("sklearn")

from common import io  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
N_TRAIN = 10


def make_fake_mad(root: Path, cls="02Unicorn"):
    """MAD-Sim layout with the original, non zero-padded file names."""
    c = root / cls
    rng = np.random.default_rng(0)
    frames = []
    for i in range(N_TRAIN):
        (c / "train" / "good").mkdir(parents=True, exist_ok=True)
        img = np.full((800, 800, 3), 255, np.uint8)
        img[300:500, 300:500] = rng.integers(0, 200, 3)
        cv2.imwrite(str(c / "train" / "good" / f"{i}.png"), img)
        pose = np.eye(4)
        pose[:3, 3] = rng.normal(size=3) * 4
        frames.append({"file_path": f"./train/good/{i}", "transform_matrix": pose.tolist()})
    (c / "transforms.json").write_text(json.dumps({"camera_angle_x": 0.69, "frames": frames}))
    for t in ("good", "Burrs", "Missing", "Stains"):
        (c / "test" / t).mkdir(parents=True)
        for i in (1, 10):
            cv2.imwrite(str(c / "test" / t / f"{i}.png"), np.full((800, 800, 3), 255, np.uint8))
            if t != "good":
                (c / "ground_truth" / t).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(c / "ground_truth" / t / f"{i}_mask.png"), np.zeros((800, 800), np.uint8))
    return c


def run(script, *args):
    subprocess.run([sys.executable, str(REPO / script), *args], check=True, cwd=REPO,
                   capture_output=True, text=True)


def test_prepare_lego_ad(tmp_path):
    mad = tmp_path / "MAD-Sim"
    make_fake_mad(mad)
    out = tmp_path / "MAD-Sim_3dgs"
    args = ["--mad_path", str(mad), "--out_path", str(out), "--classes", "02Unicorn"]
    run("prepare_lego_ad.py", *args)
    first = (out / "02Unicorn" / "transforms_test.json").read_text()
    run("prepare_lego_ad.py", *args)          # second run: renaming is idempotent, output reproducible

    assert (mad / "02Unicorn" / "train" / "good" / "007.png").exists()
    assert (mad / "02Unicorn" / "ground_truth" / "Burrs" / "010_mask.png").exists()
    train = sorted((out / "02Unicorn" / "train").iterdir())
    assert len(train) == N_TRAIN and train[0].name == "train_000.png"
    assert cv2.imread(str(train[0]), cv2.IMREAD_UNCHANGED).shape == (800, 800, 4)
    test_tf = json.loads(first)
    assert len(test_tf["frames"]) == 10   # 2 × k_augments
    assert (out / "02Unicorn" / "transforms_test.json").read_text() == first

    rows = io.build_test_index(mad, "02Unicorn")
    assert [r["id"] for r in rows[:2]] == ["good/001.png", "good/010.png"]
    assert all((mad / "02Unicorn" / r["mask_path"]).exists() for r in rows if r["mask_path"])


@pytest.mark.parametrize("mode", ["auto", "copy"])
def test_prepare_subsets(tmp_path, mode):
    mad = tmp_path / "MAD-Sim"
    make_fake_mad(mad)
    out = tmp_path / "MAD-Sim_Subsets"
    args = ["--mad_path", str(mad), "--out_path", str(out), "--classes", "02Unicorn",
            "--splits", "0.2", "0.5", "--link_mode", mode]
    run("prepare_subset_lego_ad.py", *args)
    run("prepare_subset_lego_ad.py", *args)   # re-running does not fail on existing links

    for split, n_keep in (("0.2", 2), ("0.5", 5)):
        pose = out / f"{split}_0" / "pose" / "02Unicorn"
        ano = out / f"{split}_0" / "ano" / "02Unicorn"
        tf = json.loads((pose / "transforms_train.json").read_text())
        assert len(tf["frames"]) == n_keep
        assert len(list((ano / "train" / "good").iterdir())) == n_keep
        assert len(list((ano / "test" / "Burrs").iterdir())) == 2
        assert (ano / "ground_truth" / "Stains").is_dir()
        assert json.loads((ano / "transforms.json").read_text()) == tf
