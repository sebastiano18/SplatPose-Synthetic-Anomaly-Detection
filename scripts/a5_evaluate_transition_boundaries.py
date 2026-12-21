import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.paths import mad_3dgs_dir, root


ROOT = root()
RESULT_ROOT = ROOT / "vggt_a5"

INPUT_ROOT = RESULT_ROOT / "transition_boundary_test"
OUTPUT_ROOT = RESULT_ROOT / "transition_boundary_evaluation"
DATA_ROOT = mad_3dgs_dir() / "02Unicorn"

FIT_FRAMES = 5

SEGMENTS = [
    ("boundary_179_180", 175, 184),
    ("boundary_194_195", 190, 199),
]


def estimate_sim3(source, target):
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)

    A = source - source_mean
    B = target - target_mean

    U, singular_values, Vt = np.linalg.svd(B.T @ A)

    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(U @ Vt)

    Q = U @ correction @ Vt
    variance = np.sum(A ** 2) / len(A)

    if variance < 1e-12:
        raise ValueError("Varianza insufficiente.")

    scale = (
        np.sum(singular_values * np.diag(correction))
        / (len(A) * variance)
    )

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Scala non valida: {scale}")

    t = target_mean - scale * Q @ source_mean
    return scale, Q, t


def transform_poses(poses, scale, Q, t):
    result = poses.copy()

    result[:, :3, 3] = (
        scale * (Q @ poses[:, :3, 3].T).T + t
    )
    result[:, :3, :3] = Q @ poses[:, :3, :3]

    return result


def extrinsic_to_blender_poses(w2c):
    count = len(w2c)

    bottom = np.tile(
        np.array([[[0.0, 0.0, 0.0, 1.0]]]),
        (count, 1, 1)
    )

    w2c_h = np.concatenate([w2c, bottom], axis=1)
    c2w_opencv = np.linalg.inv(w2c_h)

    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    return c2w_opencv @ flip


def evaluate(gt_poses, estimated):
    translation = np.linalg.norm(
        gt_poses[:, :3, 3] - estimated[:, :3, 3],
        axis=1
    )

    rotation = []

    for gt_pose, est_pose in zip(gt_poses, estimated):
        relative = gt_pose[:3, :3].T @ est_pose[:3, :3]

        rotation.append(
            np.degrees(
                Rotation.from_matrix(relative).magnitude()
            )
        )

    rotation = np.asarray(rotation)

    return {
        "translation_mean": float(translation.mean()),
        "translation_median": float(np.median(translation)),
        "translation_max": float(translation.max()),
        "rotation_mean_deg": float(rotation.mean()),
        "rotation_median_deg": float(np.median(rotation)),
        "rotation_max_deg": float(rotation.max()),
    }


# Controlli
if OUTPUT_ROOT.exists():
    raise FileExistsError(OUTPUT_ROOT)

with open(DATA_ROOT / "transforms_train.json") as f:
    transforms = json.load(f)

gt = np.asarray([
    frame["transform_matrix"]
    for frame in transforms["frames"]
], dtype=np.float64)

if gt.shape != (210, 4, 4):
    raise ValueError(f"Ground truth inattesa: {gt.shape}")

OUTPUT_ROOT.mkdir(parents=True)

summary = {
    "method": "Sim3 fit on first 5 frames, validation on last 5",
    "fit_frames": FIT_FRAMES,
    "segments": {},
}

for name, start, end in SEGMENTS:
    print("\n" + "=" * 65)
    print(f"{name}: frame {start}-{end}")
    print("=" * 65)

    input_dir = INPUT_ROOT / name
    output_dir = OUTPUT_ROOT / name
    output_dir.mkdir()

    w2c = np.load(input_dir / "extrinsic_w2c_opencv.npy")
    indices = np.load(input_dir / "original_coords.npy")

    expected = end - start + 1

    if w2c.shape != (expected, 3, 4):
        raise ValueError(f"Shape inattesa: {w2c.shape}")

    if not np.array_equal(indices, np.arange(start, end + 1)):
        raise ValueError(f"Indici non coerenti: {indices}")

    predicted = extrinsic_to_blender_poses(w2c)
    segment_gt = gt[indices]

    scale, Q, t = estimate_sim3(
        predicted[:FIT_FRAMES, :3, 3],
        segment_gt[:FIT_FRAMES, :3, 3]
    )

    aligned = transform_poses(predicted, scale, Q, t)

    fit_metrics = evaluate(
        segment_gt[:FIT_FRAMES],
        aligned[:FIT_FRAMES]
    )

    validation_metrics = evaluate(
        segment_gt[FIT_FRAMES:],
        aligned[FIT_FRAMES:]
    )

    per_frame = []

    for frame, gt_pose, est_pose in zip(
        indices[FIT_FRAMES:],
        segment_gt[FIT_FRAMES:],
        aligned[FIT_FRAMES:]
    ):
        trans_error = float(
            np.linalg.norm(gt_pose[:3, 3] - est_pose[:3, 3])
        )

        relative = gt_pose[:3, :3].T @ est_pose[:3, :3]

        rot_error = float(
            np.degrees(
                Rotation.from_matrix(relative).magnitude()
            )
        )

        per_frame.append({
            "frame": int(frame),
            "translation_error": trans_error,
            "rotation_error_deg": rot_error,
        })

    np.save(output_dir / "poses_predicted_blender.npy", predicted)
    np.save(output_dir / "poses_aligned.npy", aligned)
    np.save(output_dir / "poses_ground_truth.npy", segment_gt)

    result = {
        "segment": name,
        "start": start,
        "end": end,
        "fit_indices": indices[:FIT_FRAMES].tolist(),
        "validation_indices": indices[FIT_FRAMES:].tolist(),
        "sim3_scale": float(scale),
        "fit_metrics": fit_metrics,
        "validation_metrics": validation_metrics,
        "per_frame_validation": per_frame,
    }

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    summary["segments"][name] = result

    print("Scala Sim(3):", f"{scale:.6f}")
    print("Fit:", json.dumps(fit_metrics, indent=2))
    print("Validation:", json.dumps(validation_metrics, indent=2))

    for row in per_frame:
        print(
            f"Frame {row['frame']} | "
            f"Traslazione: {row['translation_error']:.6f} | "
            f"Rotazione: {row['rotation_error_deg']:.4f}°"
        )

with open(OUTPUT_ROOT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nValutazione completata.")
print("Output:", OUTPUT_ROOT)
