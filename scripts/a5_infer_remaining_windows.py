import sys
import json
import time
import gc

from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.paths import mad_3dgs_dir, root

ROOT = root()
VGGT_ROOT = ROOT / "tools" / "vggt"
if not (VGGT_ROOT / "vggt" / "models" / "vggt.py").is_file():
    raise FileNotFoundError(
        f"Repository VGGT non trovato in {VGGT_ROOT}. "
        "Verificare SPLATPOSE_ROOT/tools/vggt."
    )
sys.path.insert(0, str(VGGT_ROOT))

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images


# ============================================================
# CONFIGURAZIONE
# ============================================================

DATA_ROOT = mad_3dgs_dir() / "02Unicorn"
OUTPUT_ROOT = ROOT / "vggt_a5" / "window_overlap_test"

WINDOWS = [
    ("window_004", 90, 129),
    ("window_005", 120, 159),
    ("window_006", 150, 189),
    ("window_007", 180, 209),
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# CONTROLLI
# ============================================================

if DEVICE != "cuda":
    raise RuntimeError("CUDA non disponibile.")

for name, start, end in WINDOWS:

    output_dir = OUTPUT_ROOT / name

    if output_dir.exists():
        raise FileExistsError(
            f"La cartella esiste già: {output_dir}"
        )

    for i in range(start, end + 1):

        image_path = (
            DATA_ROOT
            / "train"
            / f"train_{i:03d}.png"
        )

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

print("Controlli completati.")
print("GPU:", torch.cuda.get_device_name(0))

# ============================================================
# CARICAMENTO MODELLO
# ============================================================

print("\nCaricamento VGGT...")

model = VGGT.from_pretrained("facebook/VGGT-1B")
model.eval()
model = model.to(DEVICE)

print("Modello caricato.")

# ============================================================
# INFERENZA FINESTRE
# ============================================================

summary = []

for name, start, end in WINDOWS:

    print("\n" + "=" * 65)
    print(f"INFERENZA {name}: {start}-{end}")
    print("=" * 65)

    image_paths = [
        DATA_ROOT
        / "train"
        / f"train_{i:03d}.png"
        for i in range(start, end + 1)
    ]

    output_dir = OUTPUT_ROOT / name
    output_dir.mkdir(parents=True)

    print(f"Numero immagini: {len(image_paths)}")

    start_time = time.time()

    # Preprocessing
    images = load_and_preprocess_images(
        [str(p) for p in image_paths]
    )

    images = images.to(DEVICE)

    print("Shape immagini:", tuple(images.shape))

    # Inferenza
    torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16
        ):

            predictions = model(images)

    extrinsic = predictions["pose_enc"]

    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        extrinsic,
        images.shape[-2:]
    )

    extrinsic = extrinsic.detach().cpu().numpy()
    intrinsic = intrinsic.detach().cpu().numpy()

    # Rimuove batch dimension
    if extrinsic.ndim == 4:
        extrinsic = extrinsic[0]

    if intrinsic.ndim == 4:
        intrinsic = intrinsic[0]

    expected_count = end - start + 1

    if extrinsic.shape != (expected_count, 3, 4):
        raise ValueError(
            f"Extrinsic inattese: {extrinsic.shape}"
        )

    if intrinsic.shape != (expected_count, 3, 3):
        raise ValueError(
            f"Intrinsic inattese: {intrinsic.shape}"
        )

    if not np.isfinite(extrinsic).all():
        raise ValueError("Extrinsic contengono valori non finiti.")

    if not np.isfinite(intrinsic).all():
        raise ValueError("Intrinsic contengono valori non finiti.")

    # Salvataggio
    np.save(
        output_dir / "extrinsic_w2c_opencv.npy",
        extrinsic
    )

    np.save(
        output_dir / "intrinsic_opencv.npy",
        intrinsic
    )

    np.save(
        output_dir / "original_coords.npy",
        np.arange(start, end + 1)
    )

    with open(
        output_dir / "image_order.json",
        "w"
    ) as f:

        json.dump(
            [str(p) for p in image_paths],
            f,
            indent=2
        )

    elapsed = time.time() - start_time

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    record = {
        "window": name,
        "start": start,
        "end": end,
        "images": expected_count,
        "elapsed_seconds": elapsed,
        "peak_vram_gb": peak_memory,
        "extrinsic_shape": list(extrinsic.shape),
        "intrinsic_shape": list(intrinsic.shape),
        "status": "complete",
    }

    summary.append(record)

    print("\nFinestra completata.")
    print(f"Tempo: {elapsed:.2f} secondi")
    print(f"Peak VRAM: {peak_memory:.2f} GiB")

    with open(
        OUTPUT_ROOT / "remaining_windows_summary.json",
        "w"
    ) as f:

        json.dump(summary, f, indent=2)

    del images
    del predictions
    del extrinsic
    del intrinsic

    gc.collect()
    torch.cuda.empty_cache()

# ============================================================
# RIEPILOGO
# ============================================================

print("\n" + "=" * 65)
print("TUTTE LE FINESTRE COMPLETATE")
print("=" * 65)

for item in summary:

    print(
        f"{item['window']}: "
        f"{item['images']} immagini, "
        f"{item['elapsed_seconds']:.2f}s, "
        f"{item['peak_vram_gb']:.2f} GiB"
    )

print("\nRiepilogo salvato.")
