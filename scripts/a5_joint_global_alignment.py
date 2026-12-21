import json
import numpy as np

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from common.paths import mad_3dgs_dir, root
from common.poses import opencv_to_blender


# ============================================================
# PERCORSI
# ============================================================

ROOT = root()

data_root = mad_3dgs_dir() / "02Unicorn"
result_root = ROOT / "vggt_a5"
window_root = result_root / "window_overlap_test"

output_root = result_root / "joint_global_alignment"

if output_root.exists():
    raise FileExistsError(
        f"La cartella esiste già: {output_root}\n"
        "Non sovrascrivo risultati precedenti."
    )


# ============================================================
# CARICAMENTO FINESTRE VGGT
# ============================================================

print("Caricamento finestre VGGT...")

windows = []

for name in ["window_001", "window_002", "window_003"]:

    folder = window_root / name

    w2c = np.load(
        folder / "extrinsic_w2c_opencv.npy"
    )

    bottom = np.tile(
        np.array([[[0.0, 0.0, 0.0, 1.0]]]),
        (len(w2c), 1, 1)
    )

    w2c_h = np.concatenate(
        [w2c, bottom],
        axis=1
    )

    c2w_opencv = np.linalg.inv(w2c_h)

    poses = np.array([
        opencv_to_blender(pose)
        for pose in c2w_opencv
    ])

    if poses.shape != (40, 4, 4):
        raise ValueError(
            f"Forma inattesa per {name}: {poses.shape}"
        )

    windows.append(poses)

    print(f"{name}: {poses.shape}")


# ============================================================
# STIMA SIM(3) DA CENTRI CAMERA
# ============================================================

def estimate_sim3(source, target):

    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)

    A = source - source_mean
    B = target - target_mean

    U, singular_values, Vt = np.linalg.svd(
        B.T @ A
    )

    correction = np.eye(3)

    correction[2, 2] = np.linalg.det(U @ Vt)

    Q = U @ correction @ Vt

    variance = np.sum(A ** 2) / len(A)

    scale = (
        np.sum(singular_values * np.diag(correction))
        / (len(A) * variance)
    )

    t = target_mean - scale * Q @ source_mean

    return scale, Q, t


def encode_transform(scale, Q, t):

    return np.concatenate([
        [np.log(scale)],
        Rotation.from_matrix(Q).as_rotvec(),
        t
    ])


def decode_transform(x):

    scale = np.exp(x[0])

    Q = Rotation.from_rotvec(
        x[1:4]
    ).as_matrix()

    t = x[4:7]

    return scale, Q, t


def transform_poses(poses, x):

    scale, Q, t = decode_transform(x)

    result = poses.copy()

    result[:, :3, 3] = (
        scale * (Q @ poses[:, :3, 3].T).T + t
    )

    result[:, :3, :3] = (
        Q @ poses[:, :3, :3]
    )

    return result


# ============================================================
# INIZIALIZZAZIONE DELLE TRASFORMAZIONI
# ============================================================

print("\nStima trasformazioni iniziali...")

# Finestra 2 -> finestra 1
scale21, Q21, t21 = estimate_sim3(
    windows[1][0:10, :3, 3],
    windows[0][30:40, :3, 3]
)

# Finestra 3 -> finestra 2
scale32, Q32, t32 = estimate_sim3(
    windows[2][0:10, :3, 3],
    windows[1][30:40, :3, 3]
)

# Composizione:
# Finestra 3 -> finestra 2 -> finestra 1

scale31 = scale21 * scale32

Q31 = Q21 @ Q32

t31 = scale21 * Q21 @ t32 + t21

x2_initial = encode_transform(
    scale21, Q21, t21
)

x3_initial = encode_transform(
    scale31, Q31, t31
)

x0 = np.concatenate([
    x2_initial,
    x3_initial
])

print(f"Scala iniziale finestra 2: {scale21:.6f}")
print(f"Scala iniziale finestra 3: {scale31:.6f}")


# ============================================================
# NORMALIZZAZIONE
# ============================================================

baseline = np.median(
    np.linalg.norm(
        np.diff(windows[0][:, :3, 3], axis=0),
        axis=1
    )
)

if not np.isfinite(baseline) or baseline < 1e-8:
    raise ValueError("Baseline non valida.")

print(f"Baseline: {baseline:.6f}")


# ============================================================
# RESIDUI
# ============================================================

def rotation_residual(R1, R2):

    relative = R1.T @ R2

    return Rotation.from_matrix(
        relative
    ).as_rotvec()


def residuals(x):

    x2 = x[:7]
    x3 = x[7:14]

    p1 = windows[0]

    p2 = transform_poses(
        windows[1], x2
    )

    p3 = transform_poses(
        windows[2], x3
    )

    result = []

    # Sovrapposizione 1-2
    for a, b in zip(range(30, 40), range(0, 10)):

        delta_t = (
            p1[a, :3, 3] - p2[b, :3, 3]
        ) / baseline

        delta_R = rotation_residual(
            p1[a, :3, :3],
            p2[b, :3, :3]
        )

        result.extend(delta_t)
        result.extend(delta_R)

    # Sovrapposizione 2-3
    for a, b in zip(range(30, 40), range(0, 10)):

        delta_t = (
            p2[a, :3, 3] - p3[b, :3, 3]
        ) / baseline

        delta_R = rotation_residual(
            p2[a, :3, :3],
            p3[b, :3, :3]
        )

        result.extend(delta_t)
        result.extend(delta_R)

    return np.asarray(result)


# ============================================================
# OTTIMIZZAZIONE GLOBALE
# ============================================================

print("\nAvvio ottimizzazione globale congiunta...")

initial_cost = np.sum(residuals(x0) ** 2)

optimization = least_squares(
    residuals,
    x0,
    loss="soft_l1",
    f_scale=0.05,
    max_nfev=3000,
    verbose=1
)

print("\nOttimizzazione terminata.")
print("Successo:", optimization.success)
print("Messaggio:", optimization.message)
print("Costo iniziale:", initial_cost)
print("Costo finale:", optimization.cost)

if not optimization.success:
    raise RuntimeError(
        "Ottimizzazione non completata correttamente."
    )


# ============================================================
# COSTRUZIONE TRAIETTORIA GLOBALE
# ============================================================

p1 = windows[0]

p2 = transform_poses(
    windows[1],
    optimization.x[:7]
)

p3 = transform_poses(
    windows[2],
    optimization.x[7:14]
)

global_poses = np.concatenate([
    p1,
    p2[10:40],
    p3[10:40]
])

if global_poses.shape != (100, 4, 4):
    raise ValueError(
        f"Forma globale inattesa: {global_poses.shape}"
    )


# ============================================================
# CONTROLLO SOVRAPPOSIZIONI
# ============================================================

def overlap_metrics(first, second, indices_first, indices_second):

    translations = []
    rotations = []

    for a, b in zip(indices_first, indices_second):

        translations.append(
            np.linalg.norm(
                first[a, :3, 3] -
                second[b, :3, 3]
            )
        )

        relative = (
            first[a, :3, :3].T @
            second[b, :3, :3]
        )

        rotations.append(
            np.degrees(
                Rotation.from_matrix(
                    relative
                ).magnitude()
            )
        )

    return {
        "translation_mean": float(np.mean(translations)),
        "translation_max": float(np.max(translations)),
        "rotation_mean_deg": float(np.mean(rotations)),
        "rotation_max_deg": float(np.max(rotations))
    }


metrics12 = overlap_metrics(
    p1, p2,
    range(30, 40),
    range(0, 10)
)

metrics23 = overlap_metrics(
    p2, p3,
    range(30, 40),
    range(0, 10)
)

print("\n============================================")
print("COERENZA SOVRAPPOSIZIONI")
print("============================================")

print("\nFinestra 1-2:")
print(json.dumps(metrics12, indent=2))

print("\nFinestra 2-3:")
print(json.dumps(metrics23, indent=2))


# ============================================================
# CARICAMENTO GROUND TRUTH
# ============================================================

print("\nCaricamento ground truth MAD-Sim...")

with open(data_root / "transforms_train.json") as f:
    transforms = json.load(f)

gt = np.array([
    np.asarray(
        frame["transform_matrix"],
        dtype=np.float64
    )
    for frame in transforms["frames"][:100]
])

if gt.shape != (100, 4, 4):
    raise ValueError(
        f"Ground truth inattesa: {gt.shape}"
    )


# ============================================================
# ALLINEAMENTO DI VALUTAZIONE
#
# Ground truth utilizzata esclusivamente qui.
# ============================================================

scale, Q, t = estimate_sim3(
    global_poses[:20, :3, 3],
    gt[:20, :3, 3]
)

x_eval = encode_transform(
    scale, Q, t
)

aligned_global = transform_poses(
    global_poses,
    x_eval
)


# ============================================================
# METRICHE DI VALUTAZIONE
# ============================================================

def evaluate(gt_poses, estimated):

    translation = np.linalg.norm(
        gt_poses[:, :3, 3] -
        estimated[:, :3, 3],
        axis=1
    )

    rotation = []

    for gt_pose, est_pose in zip(
        gt_poses,
        estimated
    ):

        relative = (
            gt_pose[:3, :3].T @
            est_pose[:3, :3]
        )

        rotation.append(
            np.degrees(
                Rotation.from_matrix(
                    relative
                ).magnitude()
            )
        )

    rotation = np.asarray(rotation)

    return {
        "translation_mean": float(translation.mean()),
        "translation_median": float(np.median(translation)),
        "translation_max": float(translation.max()),
        "rotation_mean_deg": float(rotation.mean()),
        "rotation_median_deg": float(np.median(rotation)),
        "rotation_max_deg": float(rotation.max())
    }


fit_metrics = evaluate(
    gt[:20],
    aligned_global[:20]
)

validation_metrics = evaluate(
    gt[20:],
    aligned_global[20:]
)

print("\n============================================")
print("CONFRONTO CON MAD-SIM")
print("============================================")

print("\nPrime 20 pose - allineamento:")
print(json.dumps(fit_metrics, indent=2))

print("\nSuccessive 80 pose - validazione:")
print(json.dumps(validation_metrics, indent=2))


# ============================================================
# SALVATAGGIO
# ============================================================

output_root.mkdir(parents=True)

np.save(
    output_root / "global_poses.npy",
    global_poses
)

np.save(
    output_root / "global_poses_aligned_gt.npy",
    aligned_global
)

np.save(
    output_root / "poses_ground_truth.npy",
    gt
)

summary = {
    "optimization_success": bool(optimization.success),
    "optimization_message": optimization.message,
    "initial_cost": float(initial_cost),
    "final_cost": float(optimization.cost),
    "window_1_2": metrics12,
    "window_2_3": metrics23,
    "ground_truth_alignment_scale": float(scale),
    "ground_truth_fit_first_20": fit_metrics,
    "ground_truth_validation_next_80": validation_metrics
}

with open(
    output_root / "summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=2)


print("\n============================================")
print("ESPERIMENTO COMPLETATO")
print("============================================")
print(f"Risultati salvati in:\n{output_root}")
