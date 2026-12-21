"""Generate multi-view synthetic defect datasets from shared 3DGS PLY splats.

Run from the repository root, e.g.:
  python -m editing.generate_dataset --run default_s0 --classes 02Unicorn --views 8 --edits 4
The rasterizer requires the CUDA environment used by gaussian_splatting.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import cKDTree

from common import io, paths, poses
from editing.ops import apply_edit, mask_colors, save_edit

INDEX_FIELDS = ("sample_id", "edit_id", "view_id", "defect_type", "label",
                "visible_pixels", "split", "seed")
DEFECTS = ("Stains", "Missing", "Burrs")


def load_model(ply_path: Path):
    try:
        from gaussian_splatting.scene.gaussian_model import GaussianModel
    except ImportError as exc:
        raise RuntimeError("Gaussian splat extensions are unavailable; install the project's simple-knn and CUDA rasterizer dependencies") from exc
    model = GaussianModel(0)
    model.load_ply(str(ply_path))
    with torch.no_grad():
        model._rotation.copy_(torch.nn.functional.normalize(model._rotation, dim=-1))
    return model


def _stable_rotation_between(source, target):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source /= max(np.linalg.norm(source), 1e-12)
    target /= max(np.linalg.norm(target), 1e-12)
    cross = np.cross(source, target)
    sine = np.linalg.norm(cross)
    cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if sine < 1e-10:
        if cosine > 0:
            return np.eye(3)
        axis = np.cross(source, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-8:
            axis = np.cross(source, np.array([0.0, 1.0, 0.0]))
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    x, y, z = cross / sine
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + skew * sine + (skew @ skew) * (1.0 - cosine)


def sample_poses(model, n_views: int, seed: int, poses_file: str | None,
                 train_transforms: str | None = None):
    if poses_file:
        arr = np.asarray(np.load(poses_file), dtype=np.float64)
        if arr.ndim != 3 or arr.shape[1:] != (4, 4) or not len(arr):
            raise ValueError(f"Pose file must contain a non-empty (N,4,4) array: {poses_file}")
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(arr), size=n_views, replace=n_views > len(arr))
        return arr[indices].copy(), str(Path(poses_file))
    if not train_transforms:
        raise ValueError("Training poses are required. Pass --train-transforms with transforms_train.json or --poses with a training-only (N,4,4) array.")
    with open(train_transforms, encoding="utf-8") as f:
        transforms = json.load(f)
    frames = transforms.get("frames", [])
    train_poses = [np.asarray(frame["transform_matrix"], dtype=np.float64)
                   for frame in frames if "transform_matrix" in frame]
    if not train_poses:
        raise ValueError(f"No training camera poses found in {train_transforms}")
    if any(p.shape != (4, 4) for p in train_poses):
        raise ValueError(f"Every training transform must be 4x4 in {train_transforms}")
    train_poses = np.stack(train_poses)
    translations, rotations = train_poses[:, :3, 3], train_poses[:, :3, :3]

    # Match prepare_lego_ad's sampling recipe (0.8 and 1.2 distance factors),
    # using training camera centers only. Preserve NumPy's global RNG state
    # because the shared helper uses np.random internally.
    from prepare_lego_ad import generate_samples, rotation_matrix_from_vectors
    old_state = np.random.get_state()
    np.random.seed(seed)
    try:
        n_near = (n_views + 1) // 2
        n_far = n_views - n_near
        generated = [generate_samples(n_near, translations)]
        if n_far:
            generated.append(generate_samples(n_far, translations, distance_factor=1.2))
        new_centers = np.concatenate(generated, axis=0)
    finally:
        np.random.set_state(old_state)

    nearest = cKDTree(translations).query(new_centers, k=1)[1]
    mean_center = translations.mean(axis=0)
    result = np.zeros((n_views, 4, 4), dtype=np.float64)
    for i, (center, near_idx) in enumerate(zip(new_centers, nearest)):
        base_vec = translations[near_idx] - mean_center
        # ``generate_samples`` places cameras around the training-camera
        # centroid, which need not be the world origin. Align the training
        # viewing direction with the new radial direction from that same
        # centroid; using the absolute camera position points away from the
        # scene whenever the coordinate origin is offset.
        target_vec = center - mean_center
        try:
            align = rotation_matrix_from_vectors(base_vec, target_vec)
            if not np.isfinite(align).all():
                align = _stable_rotation_between(base_vec, target_vec)
        except (ValueError, FloatingPointError, ZeroDivisionError):
            align = _stable_rotation_between(base_vec, target_vec)
        rotation = align @ rotations[near_idx]
        result[i, :3, :3] = rotation
        result[i, :3, 3] = center
        result[i, 3, 3] = 1.0
    return result, str(Path(train_transforms))


def camera_fov(train_transforms: str | None, override: float | None = None) -> float:
    """Use the training dataset's horizontal camera angle unless overridden."""
    if override is not None:
        value = float(override)
    elif train_transforms:
        with open(train_transforms, encoding="utf-8") as f:
            value = float(json.load(f)["camera_angle_x"])
    else:
        raise ValueError("Cannot infer camera FOV: provide --train-transforms or explicitly pass --fov")
    if not 0.0 < value < np.pi:
        raise ValueError(f"Camera FOV must be in radians between 0 and pi, got {value}")
    return value


def render_rgb(model, c2w_blender, pipeline, background, width=io.STORE_SIZE, fov=0.72):
    from gaussian_splatting.gaussian_renderer import render
    from gaussian_splatting.scene.cameras import Camera
    c2w = poses.blender_to_opencv(c2w_blender)
    rotation = c2w[:3, :3]
    # Camera expects the c2w rotation and the world-to-camera translation.
    # The pose stores a camera center, so convert C to t = -R.T @ C.
    translation = -rotation.T @ c2w[:3, 3]
    image = torch.ones((3, width, width), device="cuda", dtype=torch.float32)
    camera = Camera(colmap_id=0, R=rotation, T=translation, FoVx=fov, FoVy=fov,
                    image=image, gt_alpha_mask=None, image_name="synthetic", uid=0)
    with torch.no_grad():
        result = render(camera, model, pipeline, background)
    return result["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def render_mask(model, c2w, record, pipeline, background, width=io.STORE_SIZE, fov=0.72):
    from gaussian_splatting.gaussian_renderer import render
    from gaussian_splatting.scene.cameras import Camera
    c2w_cv = poses.blender_to_opencv(c2w)
    rotation = c2w_cv[:3, :3]
    translation = -rotation.T @ c2w_cv[:3, 3]
    image = torch.zeros((3, width, width), device="cuda", dtype=torch.float32)
    camera = Camera(colmap_id=0, R=rotation, T=translation, FoVx=fov, FoVy=fov,
                    image=image, gt_alpha_mask=None, image_name="mask", uid=0)
    with torch.no_grad():
        result = render(camera, model, pipeline, background, override_color=mask_colors(model, record))
    return result["render"].mean(dim=0).clamp(0, 1).cpu().numpy()


def _variants(base, variants, edits):
    plans = []
    if "all" in variants:
        plans.append((base, list(DEFECTS), edits))
    if "by-type" in variants:
        plans.extend((f"{base}_{kind.lower()}", [kind], edits) for kind in DEFECTS)
    if "leave-one-type-out" in variants:
        for held in DEFECTS:
            plans.append((f"{base}_without_{held.lower()}", [d for d in DEFECTS if d != held], edits))
    if "sizes" in variants:
        for n in (100, 300, 1000, 3000):
            plans.append((f"{base}_n{n}", list(DEFECTS), n))
    return plans


def generate_class(args, cls, dataset, defect_types, edits_per_type):
    ply = paths.splat_ply(args.run, cls, args.iteration)
    if not ply.is_file():
        raise FileNotFoundError(f"Missing splat for {cls}: {ply}. Upload/train the shared splat first.")
    base_model = load_model(ply)
    train_pose_path = args.train_transforms
    if not args.poses and train_pose_path is None:
        candidate = paths.root() / "data" / "MAD-Sim_3dgs" / cls / "transforms_train.json"
        train_pose_path = str(candidate) if candidate.is_file() else None
    elif train_pose_path is None:
        candidate = paths.root() / "data" / "MAD-Sim_3dgs" / cls / "transforms_train.json"
        train_pose_path = str(candidate) if candidate.is_file() else None
    fov = camera_fov(train_pose_path, args.fov)
    camera_poses, pose_source = sample_poses(base_model, args.views, args.seed,
                                              args.poses, train_pose_path)
    out = paths.synth_dir(dataset, cls)
    config = {"dataset": dataset, "run": args.run, "iteration": args.iteration,
              "seed": args.seed, "views_per_edit": args.views, "edits_per_type": edits_per_type,
              "defect_types": defect_types, "poses": pose_source, "renderer": "gaussian_splatting.gaussian_renderer.render",
              "resolution": io.STORE_SIZE, "fov_rad": fov,
              "missing_count": args.missing_count,
              "missing_fraction": args.missing_fraction,
              "jitter_rotation_deg": args.jitter_rotation_deg,
              "jitter_translation_fraction": args.jitter_translation_fraction}
    io.write_meta(out, provenance="synthetic 3D Gaussian edits", config=config, splat=str(ply))
    val_ids = io.split_by_edit([f"{d}_{i:05d}" for d in defect_types for i in range(edits_per_type)], 0.2, args.seed)
    rows = []
    pipeline = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    white_bg = torch.ones(3, dtype=torch.float32, device="cuda")
    black_bg = torch.zeros(3, dtype=torch.float32, device="cuda")
    for kind in defect_types:
        for edit_num in range(edits_per_type):
            edit_seed = args.seed + edit_num + 100_003 * (DEFECTS.index(kind) + 1)
            edit_id = f"{kind}_{edit_num:05d}"
            model = load_model(ply)
            selected_count = None
            if kind == "Stains": selected_count = args.stain_count
            if kind == "Missing": selected_count = args.missing_count
            if kind == "Burrs": selected_count = args.burr_count
            record = apply_edit(model, kind, edit_seed, count=selected_count,
                                burr_height=args.burr_height, scale_factor=args.burr_scale,
                                missing_fraction=args.missing_fraction)
            record.update({"splat": str(ply), "class": cls, "edit_id": edit_id})
            edit_dir = out / edit_id
            save_edit(edit_dir / "edit.json", record)
            # Missing opacity is zero after edit; use a pristine model for its GT removed-area mask.
            mask_model = load_model(ply) if kind == "Missing" else model
            for view_num, c2w in enumerate(camera_poses):
                view_id = f"view_{view_num:04d}"
                view_dir = edit_dir / view_id
                image = render_rgb(model, c2w, pipeline, white_bg, fov=fov)
                ref = render_rgb(base_model, c2w, pipeline, white_bg, fov=fov)
                object_distance = np.linalg.norm(c2w[:3, 3] - np.median(base_model.get_xyz.detach().cpu().numpy(), axis=0))
                jittered, rot_deg, trans = poses.perturb_c2w(
                    c2w, args.jitter_rotation_deg,
                    args.jitter_translation_fraction * object_distance,
                    np.random.default_rng(edit_seed + view_num))
                ref_jitter = render_rgb(base_model, jittered, pipeline, white_bg, fov=fov)
                soft = render_mask(mask_model, c2w, record, pipeline, black_bg, fov=fov)
                mask_path = view_dir / "mask.png"
                io.save_image(view_dir / "image.png", image)
                io.save_image(view_dir / "ref.png", ref)
                io.save_image(view_dir / "ref_jitter.png", ref_jitter)
                io.save_soft_mask(mask_path, soft)
                mask_eval = io.load_mask(mask_path, size=io.EVAL_SIZE, soft=True)
                visible_pixels = int(mask_eval.sum())
                visible = io.is_visible_defect(mask_eval)
                view_meta = {"c2w_blender": np.asarray(c2w).tolist(),
                             "jitter_c2w_blender": np.asarray(jittered).tolist(),
                             "rot_deg": rot_deg, "trans": trans,
                             "visible_pixels": visible_pixels, "seed": edit_seed + view_num}
                (view_dir / "view.json").write_text(json.dumps(view_meta, indent=2), encoding="utf-8")
                rows.append({"sample_id": f"{edit_id}/{view_id}", "edit_id": edit_id,
                             "view_id": view_id, "defect_type": kind if visible else "good",
                             "label": int(visible), "visible_pixels": visible_pixels,
                             "split": "validation" if edit_id in val_ids else "train", "seed": edit_seed})
    io.write_index(out / "index.csv", rows, fields=INDEX_FIELDS)
    print(f"Wrote {len(rows)} views to {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Shared splat run name, e.g. default_s0")
    parser.add_argument("--dataset", default="synth_v1")
    parser.add_argument("--classes", nargs="+", default=list(paths.CLASSES), choices=paths.CLASSES)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--views", type=int, default=24)
    parser.add_argument("--edits", type=int, default=12)
    parser.add_argument("--poses", help="Training-only c2w Blender array (.npy); alternatively use --train-transforms")
    parser.add_argument("--train-transforms", help="Training-only transforms_train.json; defaults to data/MAD-Sim_3dgs/<class>/transforms_train.json")
    parser.add_argument("--variants", nargs="+", choices=("all", "by-type", "leave-one-type-out", "sizes"), default=["all"])
    parser.add_argument("--stain-count", type=int)
    parser.add_argument("--missing-count", type=int)
    parser.add_argument("--missing-fraction", type=float, default=0.008,
                        help="Fraction of splats removed for Missing when --missing-count is omitted")
    parser.add_argument("--jitter-rotation-deg", type=float, default=2.0,
                        help="Maximum reference pose rotation jitter in degrees")
    parser.add_argument("--jitter-translation-fraction", type=float, default=0.02,
                        help="Maximum reference translation jitter as a fraction of camera-object distance")
    parser.add_argument("--burr-count", type=int)
    parser.add_argument("--burr-height", type=float, default=0.03)
    parser.add_argument("--burr-scale", type=float, default=0.65)
    parser.add_argument("--fov", type=float, default=None,
                        help="Camera horizontal FOV in radians; defaults to camera_angle_x in training transforms")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("The project's Gaussian rasterizer requires a working CUDA GPU and compiled diff-gaussian-rasterization extension")
    try:
        from gaussian_splatting.gaussian_renderer import render as _render  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Could not load diff-gaussian-rasterization; compile the Gaussian Splatting CUDA extensions in the project environment") from exc
    if args.views < 1 or args.edits < 1:
        parser.error("--views and --edits must be positive")
    for dataset, kinds, n_edits in _variants(args.dataset, args.variants, args.edits):
        for cls in args.classes:
            generate_class(args, cls, dataset, kinds, n_edits)


if __name__ == "__main__":
    main()
