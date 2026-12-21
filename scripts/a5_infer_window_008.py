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
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


# ============================================================
# CONFIGURAZIONE
# ============================================================

DATA_ROOT = mad_3dgs_dir() / "02Unicorn"
OUTPUT_ROOT = ROOT / "vggt_a5" / "window_overlap_test"

WINDOW_NAME = "window_008"
START = 170
END = 209

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# CONTROLLI
# ============================================================

if DEVICE != "cuda":
    raise RuntimeError("CUDA non disponibile.")

output_dir = OUTPUT_ROOT / WINDOW_NAME

if output_dir.exists():
    raise FileExistsError(
        f"La cartella esiste già: {output_dir}"
    )

image_paths = [
    DATA_ROOT / "train" / f"train_{i:03d}.png"
    for i in range(START, END + 1)
]

for image_path in image_paths:
    if not image_path.is_file():
        raise FileNotFoundError(image_path)

print("Controlli completati.")
print("GPU:", torch.cuda.get_device_name(0))
print("Finestra:", WINDOW_NAME)
print("Frame:", START, "-", END)
print("Numero immagini:", len(image_paths))


# ============================================================
# CARICAMENTO MODELLO
# ============================================================

print("\nCaricamento VGGT...")

model = VGGT.from_pretrained("facebook/VGGT-1B")
model.eval()
model = model.to(DEVICE)

print("Modello caricato.")


# ============================================================
# INFERENZA
# ============================================================

output_dir.mkdir(parents=True)

start_time = time.time()

images = load_and_preprocess_images(
    [str(p) for p in image_paths]
)

images = images.to(DEVICE)

print("Shape immagini:", tuple(images.shape))

torch.cuda.reset_peak_memory_stats()

with torch.no_grad():
    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16
    ):
        predictions = model(images)

extrinsic, intrinsic = pose_encoding_to_extri_intri(
    predictions["pose_enc"],
    images.shape[-2:]
)

extrinsic = extrinsic.detach().cpu().numpy()
intrinsic = intrinsic.detach().cpu().numpy()

if extrinsic.ndim == 4:
    extrinsic = extrinsic[0]

if intrinsic.ndim == 4:
    intrinsic = intrinsic[0]

expected_count = END - START + 1

if extrinsic.shape != (expected_count, 3, 4):
    raise ValueError(f"Extrinsic inattese: {extrinsic.shape}")

if intrinsic.shape != (expected_count, 3, 3):
    raise ValueError(f"Intrinsic inattese: {intrinsic.shape}")

if not np.isfinite(extrinsic).all():
    raise ValueError("Extrinsic contengono valori non finiti.")

if not np.isfinite(intrinsic).all():
    raise ValueError("Intrinsic contengono valori non finiti.")


# ============================================================
# SALVATAGGIO
# ============================================================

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
    np.arange(START, END + 1)
)

with open(output_dir / "image_order.json", "w") as f:
    json.dump(
        [str(p) for p in image_paths],
        f,
        indent=2
    )

elapsed = time.time() - start_time

peak_memory = (
    torch.cuda.max_memory_allocated() / 1024**3
)

record = {
    "window": WINDOW_NAME,
    "start": START,
    "end": END,
    "images": expected_count,
    "elapsed_seconds": elapsed,
    "peak_vram_gb": peak_memory,
    "extrinsic_shape": list(extrinsic.shape),
    "intrinsic_shape": list(intrinsic.shape),
    "status": "complete",
}

with open(
    OUTPUT_ROOT / "window_008_summary.json",
    "w"
) as f:
    json.dump(record, f, indent=2)

print("\n" + "=" * 65)
print("INFERENZA COMPLETATA")
print("=" * 65)
print("Finestra:", WINDOW_NAME)
print("Frame:", START, "-", END)
print("Tempo:", f"{elapsed:.2f} secondi")
print("Peak VRAM:", f"{peak_memory:.2f} GiB")
print("Output:", output_dir)

del images
del predictions
del extrinsic
del intrinsic

gc.collect()
torch.cuda.empty_cache()

print("\nMemoria GPU liberata.")
