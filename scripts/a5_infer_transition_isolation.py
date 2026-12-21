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
OUTPUT_ROOT = ROOT / "vggt_a5" / "transition_isolation"

MODEL_NAME = "facebook/VGGT-1B"

WINDOWS = [
    ("segment_A_170_179", 170, 179),
    ("segment_B_180_189", 180, 189),
    ("segment_C_195_209", 195, 209),
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# CONTROLLI
# ============================================================

if DEVICE != "cuda":
    raise RuntimeError("CUDA non disponibile.")

if OUTPUT_ROOT.exists():
    raise FileExistsError(
        f"La cartella esiste già: {OUTPUT_ROOT}"
    )

if not (VGGT_ROOT / "vggt/models/vggt.py").is_file():
    raise FileNotFoundError(
        f"Repository VGGT non trovato: {VGGT_ROOT}"
    )

for name, start, end in WINDOWS:
    for i in range(start, end + 1):
        image_path = (
            DATA_ROOT
            / "train"
            / f"train_{i:03d}.png"
        )

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

print("Controlli completati.")
print("VGGT:", VGGT_ROOT)
print("GPU:", torch.cuda.get_device_name(0))
print(
    "VRAM:",
    round(
        torch.cuda.get_device_properties(0).total_memory
        / 1024**3,
        2
    ),
    "GiB"
)


# ============================================================
# CARICAMENTO MODELLO
# ============================================================

print("\nCaricamento VGGT dalla cache locale...")

model = VGGT.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

model.eval()
model = model.to(DEVICE)

print("Modello caricato correttamente.")


# ============================================================
# INFERENZA
# ============================================================

OUTPUT_ROOT.mkdir(parents=True)

summary = []

for name, start, end in WINDOWS:

    print("\n" + "=" * 65)
    print(f"INFERENZA {name}: frame {start}-{end}")
    print("=" * 65)

    image_paths = [
        DATA_ROOT
        / "train"
        / f"train_{i:03d}.png"
        for i in range(start, end + 1)
    ]

    output_dir = OUTPUT_ROOT / name
    output_dir.mkdir()

    expected_count = end - start + 1

    print("Numero immagini:", expected_count)

    start_time = time.time()

    images = load_and_preprocess_images(
        [str(p) for p in image_paths]
    )

    images = images.to(DEVICE)

    print("Shape immagini:", tuple(images.shape))

    torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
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

    if extrinsic.shape != (expected_count, 3, 4):
        raise ValueError(
            f"Extrinsic inattese: {extrinsic.shape}"
        )

    if intrinsic.shape != (expected_count, 3, 3):
        raise ValueError(
            f"Intrinsic inattese: {intrinsic.shape}"
        )

    if not np.isfinite(extrinsic).all():
        raise ValueError("Extrinsic non finite.")

    if not np.isfinite(intrinsic).all():
        raise ValueError("Intrinsic non finite.")

    # --------------------------------------------------------
    # SALVATAGGIO
    # --------------------------------------------------------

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

    with open(output_dir / "image_order.json", "w") as f:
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
        "segment": name,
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

    with open(OUTPUT_ROOT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSegmento completato.")
    print(f"Tempo: {elapsed:.2f} secondi")
    print(f"Peak VRAM: {peak_memory:.2f} GiB")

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
print("ESPERIMENTO COMPLETATO")
print("=" * 65)

for record in summary:
    print(
        f"{record['segment']}: "
        f"{record['images']} immagini, "
        f"{record['elapsed_seconds']:.2f}s, "
        f"{record['peak_vram_gb']:.2f} GiB"
    )

print("\nOutput:", OUTPUT_ROOT)
