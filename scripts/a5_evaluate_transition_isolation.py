import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.paths import mad_3dgs_dir, root


# ============================================================
# CONFIGURAZIONE
# ============================================================

ROOT = root()

RESULT_ROOT = ROOT / "vggt_a5"
INPUT_ROOT = RESULT_ROOT / "transition_isolation"
OUTPUT_ROOT = RESULT_ROOT / "transition_isolation_evaluation"

DATA_ROOT = mad_3dgs_dir() / "02Unicorn"

FIT_FRAMES = 5

SEGMENTS = [
    ("segment_A_170_179", 170, 179),
    ("segment_B_180_189", 180, 189),
    ("segment_C_195_209", 195, 209),
]


# ============================================================
# ALLINEAMENTO SIM(3)
# Stessa convenzione dello script originale.
# ============================================================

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
        raise ValueError("Varianza delle traslazioni insufficiente.")

    scale = (
        np.sum(singular_values * np.diag(correction))
        / (len(A) * variance)
    )

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Scala Sim(3) non valida: {scale}")

    t = target_mean - scale * Q @ source_mean

    return scale, Q, t


def transform_poses(poses, scale, Q, t):

    result = poses.copy()

    result[:, :3, 3] = (
        scale * (Q @ poses[:, :3, 3].T).T + t
    )

    result[:, :3, :3] = Q @ poses[:, :3, :3]

    return result


# ============================================================
# CONVERSIONE VGGT -> BLENDER C2W
# Stessa convenzione dello script originale.
# ============================================================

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


# ============================================================
# METRICHE
# ============================================================

def evaluate(gt_poses, estimated):

    translation = np.linalg.norm(
        gt_poses[:, :3, 3] -
        estimated[:, :3, 3],
        axis=1
    )

    rotation = []

    for gt_pose, est_pose in zip(gt_poses, estimated):

        relative = (
            gt_pose[:3, :3].T @
            est_pose[:3, :3]
        )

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


# ============================================================
# CONTROLLI
# ============================================================

if OUTPUT_ROOT.exists():
    raise FileExistsError(
        f"La cartella esiste già: {OUTPUT_ROOT}"
    )

if not (DATA_ROOT / "transforms_train.json").is_file():
    raise FileNotFoundError(DATA_ROOT / "transforms_train.json")

for name, start, end in SEGMENTS:

    folder = INPUT_ROOT / name

    for filename in (
        "extrinsic_w2c_opencv.npy",
        "original_coords.npy",
    ):
        path = folder / filename

        if not path.is_file():
            raise FileNotFoundError(path)

print("Controlli iniziali superati.")


# ============================================================
# GROUND TRUTH
# ============================================================

print("\nCaricamento ground truth MAD-Sim...")

with open(DATA_ROOT / "transforms_train.json") as f:
    transforms = json.load(f)

gt = np.asarray([
    frame["transform_matrix"]
    for frame in transforms["frames"]
], dtype=np.float64)

if gt.shape != (210, 4, 4):
    raise ValueError(f"Ground truth inattesa: {gt.shape}")

if not np.isfinite(gt).all():
    raise ValueError("Ground truth contiene valori non finiti.")

print("Ground truth:", gt.shape)


# ============================================================
# VALUTAZIONE
# ============================================================

OUTPUT_ROOT.mkdir(parents=True)

summary = {
    "method": "Independent Sim3 alignment on first 5 frames",
    "fit_frames": FIT_FRAMES,
    "segments": {},
}

for name, start, end in SEGMENTS:

    print("\n" + "=" * 70)
    print(f"VALUTAZIONE {name}: frame {start}-{end}")
    print("=" * 70)

    input_dir = INPUT_ROOT / name
    output_dir = OUTPUT_ROOT / name
    output_dir.mkdir()

    w2c = np.load(input_dir / "extrinsic_w2c_opencv.npy")
    indices = np.load(input_dir / "original_coords.npy")

    expected_count = end - start + 1

    if w2c.shape != (expected_count, 3, 4):
        raise ValueError(f"{name}: shape inattesa {w2c.shape}")

    if not np.array_equal(indices, np.arange(start, end + 1)):
        raise ValueError(f"{name}: indici non coerenti.")

    if expected_count <= FIT_FRAMES:
        raise ValueError(f"{name}: frame insufficienti.")

    predicted = extrinsic_to_blender_poses(w2c)

    if not np.isfinite(predicted).all():
        raise ValueError(f"{name}: pose VGGT non finite.")

    segment_gt = gt[indices]

    # Allineamento esclusivamente sui primi 5 frame.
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

    for frame_index, gt_pose, est_pose in zip(
        indices[FIT_FRAMES:],
        segment_gt[FIT_FRAMES:],
        aligned[FIT_FRAMES:]
    ):

        trans_error = float(
            np.linalg.norm(
                gt_pose[:3, 3] - est_pose[:3, 3]
            )
        )

        relative = gt_pose[:3, :3].T @ est_pose[:3, :3]

        rot_error = float(
            np.degrees(
                Rotation.from_matrix(relative).magnitude()
            )
        )

        per_frame.append({
            "frame": int(frame_index),
            "translation_error": trans_error,
            "rotation_error_deg": rot_error,
        })

    # Salvataggio risultati del segmento.
    np.save(
        output_dir / "poses_predicted_blender.npy",
        predicted
    )

    np.save(
        output_dir / "poses_aligned.npy",
        aligned
    )

    np.save(
        output_dir / "poses_ground_truth.npy",
        segment_gt
    )

    result = {
        "segment": name,
        "start": start,
        "end": end,
        "total_frames": expected_count,
        "fit_frames": FIT_FRAMES,
        "validation_frames": expected_count - FIT_FRAMES,
        "fit_indices": indices[:FIT_FRAMES].tolist(),
        "validation_indices": indices[FIT_FRAMES:].tolist(),
        "sim3": {
            "scale": float(scale),
            "rotation": Q.tolist(),
            "translation": t.tolist(),
        },
        "fit_metrics": fit_metrics,
        "validation_metrics": validation_metrics,
        "per_frame_validation": per_frame,
    }

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    summary["segments"][name] = result

    print(f"Scala Sim(3): {scale:.6f}")
    print("\nMetriche fit:")
    print(json.dumps(fit_metrics, indent=2))

    print("\nMetriche validation:")
    print(json.dumps(validation_metrics, indent=2))

    print("\nErrori per frame di validation:")

    for row in per_frame:
        print(
            f"Frame {row['frame']:03d} | "
            f"Traslazione: {row['translation_error']:.6f} | "
            f"Rotazione: {row['rotation_error_deg']:.4f}°"
        )


# ============================================================
# RIEPILOGO
# ============================================================

with open(OUTPUT_ROOT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 70)
print("RIEPILOGO VALIDATION")
print("=" * 70)

for name, result in summary["segments"].items():

    metrics = result["validation_metrics"]

    print(
        f"{name}: "
        f"traslazione media {metrics['translation_mean']:.6f} | "
        f"rotazione media {metrics['rotation_mean_deg']:.4f}°"
    )

print("\nValutazione completata.")
print("Output:", OUTPUT_ROOT)
