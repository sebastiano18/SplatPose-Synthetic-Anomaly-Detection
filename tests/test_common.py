"""Tests for the data contract (run: python -m pytest)."""
import numpy as np
import pytest
from PIL import Image

from common import io, poses
from common.eval import evaluate, image_scores, postprocess, append_results, read_results


def random_c2w(rng):
    c2w = np.eye(4)
    c2w[:3, :3] = poses.axis_angle_to_matrix(rng.normal(size=3), rng.uniform(0, np.pi))
    c2w[:3, 3] = rng.normal(size=3) * 3
    return c2w


# ----------------------------------------------------------------- poses ----

def test_blender_opencv_roundtrip():
    rng = np.random.default_rng(0)
    c2w = random_c2w(rng)
    assert np.allclose(poses.opencv_to_blender(poses.blender_to_opencv(c2w)), c2w)


def test_splatpose_pose_matches_renderer_pipeline():
    """Replays pose_estimation.py: the camera fixed at the coarse pose looking at the
    moved cloud must see the same thing as the equivalent camera looking at the
    original cloud."""
    rng = np.random.default_rng(1)
    c2w_coarse = random_c2w(rng)
    R_obj = poses.axis_angle_to_matrix(rng.normal(size=3), 0.3)
    T_obj = rng.normal(size=3) * 0.2
    xyz = rng.normal(size=(50, 3))

    # --- what pose_estimation.py + the renderer do
    c2w = c2w_coarse.copy()
    c2w[:3, 1:3] *= -1
    w2c = np.linalg.inv(c2w)
    R_cam = np.transpose(w2c[:3, :3])       # stored transposed for glm
    T_cam = w2c[:3, 3]
    view = np.eye(4)                         # getWorld2View2(R, T)
    view[:3, :3] = R_cam.transpose()
    view[:3, 3] = T_cam
    moved = xyz @ R_obj + T_obj              # DiffGaussianModel.get_xyz
    cam_pts_renderer = (view @ np.c_[moved, np.ones(len(moved))].T).T[:, :3]

    # --- equivalent camera from the contract
    c2w_eq = poses.splatpose_to_c2w(c2w_coarse, R_obj, T_obj)
    w2c_eq = np.linalg.inv(poses.blender_to_opencv(c2w_eq))
    cam_pts_contract = (w2c_eq @ np.c_[xyz, np.ones(len(xyz))].T).T[:, :3]

    assert np.allclose(cam_pts_renderer, cam_pts_contract)


def test_identity_refinement_keeps_coarse_pose():
    c2w = random_c2w(np.random.default_rng(2))
    assert np.allclose(poses.splatpose_to_c2w(c2w, np.eye(3), np.zeros(3)), c2w)


def test_pose_errors():
    a = np.eye(4)
    b = np.eye(4)
    b[:3, :3] = poses.axis_angle_to_matrix([0, 0, 1], np.pi / 2)
    b[:3, 3] = [3, 4, 0]
    assert poses.rotation_error(a, b) == pytest.approx(np.pi / 2)
    assert poses.translation_error(a, b) == pytest.approx(5.0)


def test_perturbation_is_bounded():
    rng = np.random.default_rng(3)
    c2w = random_c2w(rng)
    new, rot_deg, trans = poses.perturb_c2w(c2w, max_rot_deg=2.0, max_trans=0.05, rng=rng)
    assert poses.rotation_error(c2w, new) == pytest.approx(np.deg2rad(rot_deg), abs=1e-9)
    assert poses.translation_error(c2w, new) == pytest.approx(trans)
    assert rot_deg <= 2.0 and trans <= 0.05


# ------------------------------------------------------------------- paths ----

def test_shared_data_paths(monkeypatch, tmp_path):
    from common import paths

    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    assert paths.data_dir() == tmp_path / "data"
    assert paths.mad_dir() == tmp_path / "data" / "MAD-Sim"
    assert paths.mad_3dgs_dir() == tmp_path / "data" / "MAD-Sim_3dgs"
    assert paths.mad_subsets_dir() == tmp_path / "data" / "MAD-Sim_Subsets"
    assert paths.loftr_checkpoint() == tmp_path / "data" / "loftr" / "indoor_ds_new.ckpt"


# -------------------------------------------------------------------- io ----

def test_load_image_composites_alpha_on_white(tmp_path):
    rgba = np.zeros((800, 800, 4), dtype=np.uint8)   # fully transparent black
    Image.fromarray(rgba, "RGBA").save(tmp_path / "a.png")
    img = io.load_image(tmp_path / "a.png", size=io.EVAL_SIZE)
    assert img.shape == (224, 224, 3) and img.dtype == np.float32
    assert np.allclose(img, 1.0)


def test_image_roundtrip(tmp_path):
    img = np.random.default_rng(4).random((400, 400, 3)).astype(np.float32)
    io.save_image(tmp_path / "x.png", img)
    back = io.load_image(tmp_path / "x.png", size=400)
    assert np.abs(back - img).max() <= 1 / 255 + 1e-6


def test_soft_and_binary_masks(tmp_path):
    soft = np.zeros((400, 400), dtype=np.float32)
    soft[:, :200] = 0.6
    soft[:, 200:] = 0.4
    io.save_soft_mask(tmp_path / "s.png", soft)
    m = io.load_mask(tmp_path / "s.png", soft=True)
    assert m[:, :100].all() and not m[:, 124:].any()

    gt = np.zeros((800, 800), dtype=np.uint8)
    gt[10:20, 10:20] = 255
    Image.fromarray(gt).save(tmp_path / "gt.png")
    assert io.load_mask(tmp_path / "gt.png").any()
    assert not io.load_mask(None).any()


def test_visible_defect_threshold():
    # Contract regression guard: small real MAD-Sim defects must remain positive.
    assert io.MIN_DEFECT_PIXELS == 10
    m = np.zeros((224, 224), dtype=bool)
    m.flat[: io.MIN_DEFECT_PIXELS - 1] = True
    assert not io.is_visible_defect(m)
    m.flat[: io.MIN_DEFECT_PIXELS] = True
    assert io.is_visible_defect(m)


def test_test_index_is_stable_and_complete(tmp_path):
    cls = tmp_path / "02Unicorn"
    for t in ("good", "Stains", "Burrs"):
        (cls / "test" / t).mkdir(parents=True)
        for n in (10, 2, 1):
            Image.new("RGB", (8, 8)).save(cls / "test" / t / f"{n}.png")
    rows = io.build_test_index(tmp_path, "02Unicorn")
    assert [r["id"] for r in rows[:3]] == ["good/1.png", "good/2.png", "good/10.png"]
    assert [r["defect_type"] for r in rows][3] == "Burrs"           # DEFECT_TYPES order
    burr = rows[3]
    assert burr["label"] == 1 and burr["mask_path"] == "ground_truth/Burrs/1_mask.png"
    assert rows[0]["label"] == 0 and rows[0]["mask_path"] == ""

    io.write_index(tmp_path / "idx.csv", rows)
    assert io.read_index(tmp_path / "idx.csv") == rows


def test_split_by_edit_has_no_leakage_and_is_deterministic():
    edit_ids = [f"e{i:03d}" for i in range(50) for _ in range(6)]   # 6 views per edit
    val = io.split_by_edit(edit_ids, 0.2, seed=0)
    assert len(val) == 10
    assert val == io.split_by_edit(edit_ids, 0.2, seed=0)
    train = set(edit_ids) - val
    assert not (train & val)


def test_maps_shape_is_enforced(tmp_path):
    io.save_maps(tmp_path / "m.npy", np.zeros((3, 224, 224)))
    assert io.load_maps(tmp_path / "m.npy").shape == (3, 224, 224)
    with pytest.raises(ValueError):
        io.save_maps(tmp_path / "bad.npy", np.zeros((3, 400, 400)))


def test_write_meta_records_provenance(tmp_path):
    meta = io.write_meta(tmp_path, seed=0, splat="default_s0/02Unicorn")
    assert {"git_commit", "created_utc", "seed", "splat"} <= set(meta)
    assert (tmp_path / "meta.json").exists()


# ------------------------------------------------------------------ eval ----

def _toy_class(rng, n_good=6, n_bad=6):
    masks = np.zeros((n_good + n_bad, 224, 224), dtype=bool)
    types = ["good"] * n_good + ["Stains", "Burrs"] * (n_bad // 2)
    for i in range(n_good, n_good + n_bad):
        y, x = rng.integers(20, 180, size=2)
        masks[i, y:y + 30, x:x + 30] = True
    return masks, types


def test_perfect_map_scores_one():
    rng = np.random.default_rng(5)
    masks, types = _toy_class(rng)
    res = evaluate(masks.astype(np.float32), masks, types)
    assert res["image_auroc"] == pytest.approx(1.0)
    assert res["pixel_auroc"] > 0.99
    assert res["aupro"] > 0.9
    assert set(res["per_type"]) == {"Stains", "Burrs"}
    assert res["per_type"]["Stains"]["n"] == 9


def test_random_map_is_near_chance():
    rng = np.random.default_rng(6)
    masks, types = _toy_class(rng, 50, 50)
    res = evaluate(rng.random(masks.shape).astype(np.float32), masks, types, with_aupro=False)
    assert 0.3 < res["image_auroc"] < 0.7
    assert 0.45 < res["pixel_auroc"] < 0.55


def test_scores_and_postprocess():
    maps = np.zeros((2, 224, 224), dtype=np.float32)
    maps[1, 100, 100] = 1.0
    assert postprocess(maps).shape == (2, 224, 224)
    assert image_scores(maps)[1] == 1.0
    assert image_scores(maps, "topk", top_k=2)[1] == pytest.approx(0.5)


def test_results_csv(tmp_path):
    path = tmp_path / "results" / "p1" / "default.csv"
    append_results(path, "02Unicorn", "default", "", 0, {"image_auroc": 0.9, "pixel_auroc": 0.99})
    append_results(path, "03Mallard", "default", "", 0, {"image_auroc": 0.8, "pixel_auroc": 0.98})
    assert len(read_results(path)) == 2


# ---------------------------------------------------------- metadata validation ----

def test_validate_meta_accepts_matching_config(tmp_path):
    io.write_meta(tmp_path, run="default_s0", seed=0)
    meta = io.validate_meta(tmp_path, {"run": "default_s0", "seed": 0})
    assert meta["run"] == "default_s0"
    assert meta["seed"] == 0


def test_validate_meta_rejects_mismatched_config(tmp_path):
    io.write_meta(tmp_path, run="default_s0", seed=0)
    with pytest.raises(RuntimeError, match="Configurazione diversa"):
        io.validate_meta(tmp_path, {"run": "default_s0", "seed": 1})


def test_validate_meta_rejects_corrupt_json(tmp_path):
    (tmp_path / "meta.json").write_text("{invalid", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Metadati non leggibili"):
        io.validate_meta(tmp_path, {"seed": 0})


def test_validate_meta_returns_none_when_missing(tmp_path):
    assert io.validate_meta(tmp_path, {"seed": 0}) is None


def test_validate_meta_rejects_non_object_json(tmp_path):
    (tmp_path / "meta.json").write_text("[]", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Metadati non validi"):
        io.validate_meta(tmp_path, {"seed": 0})

# ---------------------------------------------------------- pose cache validation ----

def _write_pose_cache(cache_path, **overrides):
    values = {
        "coarse_pose": np.eye(4, dtype=np.float64),
        "est_pose": np.eye(4, dtype=np.float64),
        "coarse_ms": np.asarray(12.5),
        "refinement_ms": np.asarray(34.5),
    }
    values.update(overrides)
    np.savez(cache_path, **values)


def _write_pose_reference(ref_path, size=(io.STORE_SIZE, io.STORE_SIZE)):
    Image.new("RGB", size, (255, 255, 255)).save(ref_path, format="PNG")


def test_validate_pose_cache_accepts_valid_pair(tmp_path):
    cache = tmp_path / "pose.npz"
    ref = tmp_path / "ref.png"
    _write_pose_cache(cache)
    _write_pose_reference(ref)
    assert io.validate_pose_cache(cache, ref)


def test_validate_pose_cache_rejects_missing_key(tmp_path):
    cache = tmp_path / "pose.npz"
    ref = tmp_path / "ref.png"
    _write_pose_cache(cache, est_pose=None)
    _write_pose_reference(ref)
    assert not io.validate_pose_cache(cache, ref)


def test_validate_pose_cache_rejects_invalid_pose(tmp_path):
    cache = tmp_path / "pose.npz"
    ref = tmp_path / "ref.png"
    _write_pose_cache(cache, est_pose=np.eye(3))
    _write_pose_reference(ref)
    assert not io.validate_pose_cache(cache, ref)


def test_validate_pose_cache_rejects_negative_time(tmp_path):
    cache = tmp_path / "pose.npz"
    ref = tmp_path / "ref.png"
    _write_pose_cache(cache, coarse_ms=np.asarray(-1.0))
    _write_pose_reference(ref)
    assert not io.validate_pose_cache(cache, ref)


def test_validate_pose_cache_rejects_corrupt_npz(tmp_path):
    cache = tmp_path / "pose.npz"
    ref = tmp_path / "ref.png"
    cache.write_bytes(b"not a valid npz archive")
    _write_pose_reference(ref)
    assert not io.validate_pose_cache(cache, ref)


def test_validate_pose_cache_rejects_wrong_reference_size(tmp_path):
    cache = tmp_path / "pose.npz"
    ref = tmp_path / "ref.png"
    _write_pose_cache(cache)
    _write_pose_reference(ref, size=(200, 200))
    assert not io.validate_pose_cache(cache, ref)
