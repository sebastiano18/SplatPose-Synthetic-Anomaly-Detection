import sys
import json
import numpy as np

from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.paths import mad_3dgs_dir, root

# ============================================================
# PERCORSI E CONFIGURAZIONE
# ============================================================

ROOT = root()

DATA_ROOT = mad_3dgs_dir() / "02Unicorn"
RESULT_ROOT = ROOT / "vggt_a5"
WINDOW_ROOT = RESULT_ROOT / "window_overlap_test"

OUTPUT_ROOT = RESULT_ROOT / "joint_global_alignment_210"

WINDOWS = [
    ("window_001", 0, 39),
    ("window_002", 30, 69),
    ("window_003", 60, 99),
    ("window_004", 90, 129),
    ("window_005", 120, 159),
    ("window_006", 150, 189),
    ("window_007", 180, 209),
]

OVERLAP = 10

if OUTPUT_ROOT.exists():
    raise FileExistsError(
        f"La cartella esiste già: {OUTPUT_ROOT}"
    )

# ============================================================
# FUNZIONI SIM(3)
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

    Q = Rotation.from_rotvec(x[1:4]).as_matrix()

    t = x[4:7]

    return scale, Q, t


def transform_poses(poses, x):

    scale, Q, t = decode_transform(x)

    result = poses.copy()

    result[:, :3, 3] = (
        scale * (Q @ poses[:, :3, 3].T).T + t
    )

    result[:, :3, :3] = Q @ poses[:, :3, :3]

    return result


# ============================================================
# CARICAMENTO FINESTRE
# ============================================================

print("Caricamento delle sette finestre VGGT...")

windows = []

for name, start, end in WINDOWS:

    folder = WINDOW_ROOT / name

    extrinsic_path = folder / "extrinsic_w2c_opencv.npy"

    if not extrinsic_path.exists():
        raise FileNotFoundError(extrinsic_path)

    w2c = np.load(extrinsic_path)

    expected = end - start + 1

    if w2c.shape != (expected, 3, 4):
        raise ValueError(
            f"{name}: shape inattesa {w2c.shape}"
        )

    bottom = np.tile(
        np.array([[[0.0, 0.0, 0.0, 1.0]]]),
        (expected, 1, 1)
    )

    w2c_h = np.concatenate([w2c, bottom], axis=1)

    c2w_opencv = np.linalg.inv(w2c_h)

    # OpenCV C2W -> Blender C2W
    flip = np.diag([1.0, -1.0, -1.0, 1.0])

    poses = c2w_opencv @ flip

    if not np.isfinite(poses).all():
        raise ValueError(f"{name}: valori non finiti")

    windows.append(poses)

    print(
        f"{name}: {len(poses)} pose "
        f"(frame {start}-{end})"
    )

# ============================================================
# CONTROLLO ORDINAMENTO E INDICI
# ============================================================

for i in range(len(WINDOWS) - 1):

    _, start_a, end_a = WINDOWS[i]
    _, start_b, end_b = WINDOWS[i + 1]

    overlap_start = max(start_a, start_b)
    overlap_end = min(end_a, end_b)

    overlap_count = overlap_end - overlap_start + 1

    if overlap_count != OVERLAP:
        raise ValueError(
            f"Sovrapposizione inattesa tra finestre {i+1} "
            f"e {i+2}: {overlap_count}"
        )

print("\nControllo sovrapposizioni superato.")

# ============================================================
# INIZIALIZZAZIONE SEQUENZIALE
# ============================================================

print("\nStima iniziale delle trasformazioni...")

initial_transforms = []

for i in range(1, len(windows)):

    previous = windows[i - 1]
    current = windows[i]

    scale, Q, t = estimate_sim3(
        current[:OVERLAP, :3, 3],
        previous[-OVERLAP:, :3, 3]
    )

    initial_transforms.append(
        encode_transform(scale, Q, t)
    )

    print(
        f"Finestra {i+1:03d}: "
        f"scala relativa iniziale = {scale:.6f}"
    )

# ============================================================
# BASELINE
# ============================================================

baseline = np.median(
    np.linalg.norm(
        np.diff(windows[0][:, :3, 3], axis=0),
        axis=1
    )
)

if not np.isfinite(baseline) or baseline < 1e-8:
    raise ValueError("Baseline non valida")

print(f"\nBaseline: {baseline:.6f}")

# ============================================================
# INDICI DELLE SOVRAPPOSIZIONI
# ============================================================

overlaps = []

for i in range(len(windows) - 1):

    previous_count = len(windows[i])
    current_count = len(windows[i + 1])

    overlaps.append((
        np.arange(previous_count - OVERLAP, previous_count),
        np.arange(OVERLAP)
    ))

# ============================================================
# OTTIMIZZAZIONE CONGIUNTA
# ============================================================

def rotation_residual(R1, R2):

    return Rotation.from_matrix(
        R1.T @ R2
    ).as_rotvec()


def residuals(x):

    transforms = [None]

    for i in range(len(windows) - 1):

        transforms.append(
            x[i * 7:(i + 1) * 7]
        )

    aligned = [
        windows[0]
    ]

    for i in range(1, len(windows)):

        aligned.append(
            transform_poses(
                windows[i],
                transforms[i]
            )
        )

    result = []

    for i, (indices_a, indices_b) in enumerate(overlaps):

        first = aligned[i]
        second = aligned[i + 1]

        for a, b in zip(indices_a, indices_b):

            delta_t = (
                first[a, :3, 3] -
                second[b, :3, 3]
            ) / baseline

            delta_R = rotation_residual(
                first[a, :3, :3],
                second[b, :3, :3]
            )

            result.extend(delta_t)
            result.extend(delta_R)

    return np.asarray(result)


x0 = np.concatenate(initial_transforms)

print("\nAvvio ottimizzazione globale congiunta...")

initial_cost = float(np.sum(residuals(x0) ** 2))

optimization = least_squares(
    residuals,
    x0,
    loss="soft_l1",
    f_scale=0.05,
    max_nfev=5000,
    verbose=1
)

print("\nOttimizzazione terminata.")
print("Successo:", optimization.success)
print("Messaggio:", optimization.message)
print("Costo iniziale:", initial_cost)
print("Costo finale:", optimization.cost)

if not optimization.success:
    raise RuntimeError(
        "Ottimizzazione non completata correttamente"
    )

# ============================================================
# APPLICAZIONE TRASFORMAZIONI
# ============================================================

aligned_windows = [windows[0]]

transform_summary = []

for i in range(1, len(windows)):

    x = optimization.x[(i - 1) * 7:i * 7]

    scale, Q, t = decode_transform(x)

    aligned = transform_poses(windows[i], x)

    aligned_windows.append(aligned)

    transform_summary.append({
        "window": WINDOWS[i][0],
        "scale": float(scale),
        "rotation_matrix": Q.tolist(),
        "translation": t.tolist()
    })

# ============================================================
# COSTRUZIONE SEQUENZA UNICA
# ============================================================

global_parts = [aligned_windows[0]]

for i in range(1, len(aligned_windows)):

    global_parts.append(
        aligned_windows[i][OVERLAP:]
    )

global_poses = np.concatenate(global_parts)

if global_poses.shape != (210, 4, 4):
    raise ValueError(
        f"Shape finale inattesa: {global_poses.shape}"
    )

print("\nTraiettoria globale:", global_poses.shape)

# ============================================================
# METRICHE SOVRAPPOSIZIONI
# ============================================================

def overlap_metrics(first, second, indices_a, indices_b):

    translations = []
    rotations = []

    for a, b in zip(indices_a, indices_b):

        translations.append(
            np.linalg.norm(
                first[a, :3, 3] -
                second[b, :3, 3]
            )
        )

        rotations.append(
            np.degrees(
                Rotation.from_matrix(
                    first[a, :3, :3].T @
                    second[b, :3, :3]
                ).magnitude()
            )
        )

    return {
        "translation_mean": float(np.mean(translations)),
        "translation_max": float(np.max(translations)),
        "rotation_mean_deg": float(np.mean(rotations)),
        "rotation_max_deg": float(np.max(rotations))
    }


overlap_results = {}

for i, (indices_a, indices_b) in enumerate(overlaps):

    metrics = overlap_metrics(
        aligned_windows[i],
        aligned_windows[i + 1],
        indices_a,
        indices_b
    )

    overlap_results[
        f"{WINDOWS[i][0]}_{WINDOWS[i+1][0]}"
    ] = metrics

# ============================================================
# GROUND TRUTH
# ============================================================

print("\nCaricamento ground truth MAD-Sim...")

with open(DATA_ROOT / "transforms_train.json") as f:
    transforms = json.load(f)

gt = np.array([
    np.asarray(frame["transform_matrix"], dtype=np.float64)
    for frame in transforms["frames"][:210]
])

if gt.shape != (210, 4, 4):
    raise ValueError(
        f"Ground truth inattesa: {gt.shape}"
    )

# ============================================================
# ALLINEAMENTO DI VALUTAZIONE
# ============================================================

# Le prime 20 pose sono utilizzate soltanto per
# allineare il sistema VGGT alla scala e coordinate MAD-Sim.

scale, Q, t = estimate_sim3(
    global_poses[:20, :3, 3],
    gt[:20, :3, 3]
)

x_eval = encode_transform(scale, Q, t)

aligned_global = transform_poses(
    global_poses,
    x_eval
)

# ============================================================
# VALUTAZIONE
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
        "rotation_max_deg": float(rotation.max())
    }


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_ROOT.mkdir(parents=True)

np.save(
    OUTPUT_ROOT / "global_poses.npy",
    global_poses
)

np.save(
    OUTPUT_ROOT / "global_poses_aligned_gt.npy",
    aligned_global
)

np.save(
    OUTPUT_ROOT / "poses_ground_truth.npy",
    gt
)

for i, poses in enumerate(aligned_windows):

    np.save(
        OUTPUT_ROOT / f"window_{i+1:03d}_aligned.npy",
        poses
    )

fit_metrics = evaluate(
    gt[:20],
    aligned_global[:20]
)

validation_metrics = evaluate(
    gt[20:],
    aligned_global[20:]
)

interval_results = {}

for start in range(0, 210, 20):

    end = min(start + 20, 210)

    interval_results[f"{start:03d}-{end-1:03d}"] = evaluate(
        gt[start:end],
        aligned_global[start:end]
    )

summary = {
    "optimization_success": bool(optimization.success),
    "optimization_message": optimization.message,
    "initial_cost": initial_cost,
    "final_cost": float(optimization.cost),
    "ground_truth_alignment_scale": float(scale),
    "transforms": transform_summary,
    "overlaps": overlap_results,
    "fit_first_20": fit_metrics,
    "validation_next_190": validation_metrics,
    "intervals": interval_results
}

with open(
    OUTPUT_ROOT / "summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=2)

# ============================================================
# STAMPA RISULTATI
# ============================================================

print("\n" + "=" * 70)
print("COERENZA SOVRAPPOSIZIONI")
print("=" * 70)

for name, metrics in overlap_results.items():

    print(f"\n{name}")

    print(
        "Traslazione media:",
        f"{metrics['translation_mean']:.6f}"
    )

    print(
        "Traslazione massima:",
        f"{metrics['translation_max']:.6f}"
    )

    print(
        "Rotazione media:",
        f"{metrics['rotation_mean_deg']:.4f}°"
    )

    print(
        "Rotazione massima:",
        f"{metrics['rotation_max_deg']:.4f}°"
    )

print("\n" + "=" * 70)
print("CONFRONTO MAD-SIM")
print("=" * 70)

print("\nPrime 20 pose:")
print(json.dumps(fit_metrics, indent=2))

print("\nSuccessive 190 pose:")
print(json.dumps(validation_metrics, indent=2))

print("\n" + "=" * 70)
print("RISULTATI PER INTERVALLO")
print("=" * 70)

for interval, metrics in interval_results.items():

    print(
        f"\n{interval} | "
        f"Traslazione: {metrics['translation_mean']:.6f} | "
        f"Rotazione: {metrics['rotation_mean_deg']:.4f}°"
    )

print("\n" + "=" * 70)
print("ESPERIMENTO COMPLETATO")
print("=" * 70)

print("Output:", OUTPUT_ROOT)
