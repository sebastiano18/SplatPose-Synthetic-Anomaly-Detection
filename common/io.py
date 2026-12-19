"""Reading and writing shared artifacts (docs/DATA_CONTRACT.md).

Images are handled as float32 arrays in [0, 1] with shape (H, W, 3); masks as
bool arrays (H, W). Everything is numpy-only so it runs on CPU, Colab and WSL2.
"""
import csv
import json
import re
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

STORE_SIZE = 400          # resolution of every image/mask we save (refs, synthetic)
EVAL_SIZE = 224           # resolution of anomaly maps and metrics
MASK_THRESHOLD = 0.5      # soft synthetic masks are binarized at this value
MIN_DEFECT_PIXELS = 10    # at EVAL_SIZE: below this a synthetic view counts as "good"
                          # (many real Burrs/Stains are < 50 px at 224, see ROADMAP decision log)
DEFECT_TYPES = ("good", "Burrs", "Missing", "Stains")   # MAD folder names, used verbatim
BACKGROUND = 1.0          # MAD-Sim and all renders use a white background

TEST_INDEX_FIELDS = ("id", "image_path", "label", "defect_type", "mask_path")


# ---------------------------------------------------------------- images ----

def load_image(path, size=EVAL_SIZE) -> np.ndarray:
    """Load an RGB(A) image as float32 (size, size, 3) in [0, 1].

    Transparent pixels are composited on white. Resizing always uses PIL
    bilinear (antialiased), the same as torchvision.Resize on PIL images in the
    original SplatPose evaluation, so real and synthetic images match.
    """
    img = Image.open(path)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        white = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, img)
    img = img.convert("RGB")
    if size is not None and img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def save_image(path, image: np.ndarray) -> None:
    """Save a float image in [0, 1] (H, W, 3) as 8-bit PNG."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(np.asarray(image) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def validate_pose_cache(cache_path, ref_path) -> bool:
    """Return True only when a pose cache and its reference PNG are valid."""
    try:
        with np.load(cache_path, allow_pickle=False) as saved:
            required = {"coarse_pose", "est_pose", "coarse_ms", "refinement_ms"}
            if not required.issubset(saved.files):
                return False

            for key in ("coarse_pose", "est_pose"):
                pose = np.asarray(saved[key])
                if pose.shape != (4, 4) or not np.issubdtype(pose.dtype, np.number):
                    return False
                if not np.isfinite(pose).all():
                    return False

            for key in ("coarse_ms", "refinement_ms"):
                value = np.asarray(saved[key])
                if value.shape != () or not np.issubdtype(value.dtype, np.number):
                    return False
                if not np.isfinite(value).item() or float(value) < 0:
                    return False

        with Image.open(ref_path) as img:
            if img.format != "PNG" or img.mode != "RGB" or img.size != (STORE_SIZE, STORE_SIZE):
                return False
            img.verify()

        return True
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


# ----------------------------------------------------------------- masks ----

def load_mask(path, size=EVAL_SIZE, soft=False) -> np.ndarray:
    """Load a mask as bool (size, size).

    soft=False: MAD ground truth, any value > 0 is defect, nearest resize
                (as in the original evaluation).
    soft=True:  synthetic soft mask (8-bit), bilinear resize, then >= MASK_THRESHOLD.
    """
    if path is None or str(path) == "":
        return np.zeros((size, size), dtype=bool)
    img = Image.open(path).convert("L")
    if soft:
        if size is not None and img.size != (size, size):
            img = img.resize((size, size), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0 >= MASK_THRESHOLD
    if size is not None and img.size != (size, size):
        img = img.resize((size, size), Image.NEAREST)
    return np.asarray(img) > 0


def save_soft_mask(path, mask: np.ndarray) -> None:
    """Save a soft mask in [0, 1] (H, W) as 8-bit PNG (0 background, 255 defect)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(np.asarray(mask, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)


def is_visible_defect(mask_eval: np.ndarray) -> bool:
    """True if a binarized mask at EVAL_SIZE has enough pixels to count as defective."""
    return int(np.count_nonzero(mask_eval)) >= MIN_DEFECT_PIXELS


# ------------------------------------------------------------------ maps ----

def save_maps(path, maps: np.ndarray) -> None:
    """Save raw (unfiltered, unnormalized) anomaly maps (N, EVAL_SIZE, EVAL_SIZE) as float16."""
    maps = np.asarray(maps)
    if maps.ndim != 3 or maps.shape[1:] != (EVAL_SIZE, EVAL_SIZE):
        raise ValueError(f"maps must have shape (N, {EVAL_SIZE}, {EVAL_SIZE}), got {maps.shape}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, maps.astype(np.float16))


def load_maps(path) -> np.ndarray:
    return np.load(path).astype(np.float32)


# ------------------------------------------------------------ test index ----

def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def build_test_index(mad_root, cls):
    """List the MAD test set of one class in a stable order.

    The id is "<defect_type>/<file name>"; rows are sorted by defect type and
    then by the number in the file name, independently of the OS.
    """
    class_dir = Path(mad_root) / cls
    rows = []
    for defect_type in DEFECT_TYPES:
        folder = class_dir / "test" / defect_type
        if not folder.is_dir():
            continue
        for img in sorted((p for p in folder.iterdir() if p.suffix.lower() == ".png"),
                          key=lambda p: _natural_key(p.name)):
            if defect_type == "good":
                mask_path = ""
            else:
                mask = class_dir / "ground_truth" / defect_type / f"{img.stem}_mask{img.suffix}"
                mask_path = mask.relative_to(class_dir).as_posix()
            rows.append({
                "id": f"{defect_type}/{img.name}",
                "image_path": img.relative_to(class_dir).as_posix(),
                "label": 0 if defect_type == "good" else 1,
                "defect_type": defect_type,
                "mask_path": mask_path,
            })
    return rows


def write_index(path, rows, fields=TEST_INDEX_FIELDS) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def read_index(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if "label" in r:
            r["label"] = int(r["label"])
    return rows


# -------------------------------------------------------------- metadata ----

def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, cwd=Path(__file__).resolve().parent, timeout=10)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def write_meta(directory, **fields) -> dict:
    """Write meta.json with provenance: git commit, UTC time and the given fields
    (config, splat used, seed, ...)."""
    meta = {"git_commit": git_commit(),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **fields}
    Path(directory).mkdir(parents=True, exist_ok=True)
    with open(Path(directory) / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    return meta


def validate_meta(directory, config):
    """Validate existing run metadata against the expected configuration.

    Returns None when metadata does not exist (valid for a new run).
    Raises RuntimeError when metadata is unreadable, invalid or incompatible.
    """
    meta_path = Path(directory) / "meta.json"
    if not meta_path.is_file():
        return None

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(f"Metadati non leggibili in {meta_path}: {exc}") from exc

    if not isinstance(meta, dict):
        raise RuntimeError(f"Metadati non validi in {meta_path}")

    mismatched = {
        key: (meta.get(key), value)
        for key, value in config.items()
        if meta.get(key) != value
    }
    if mismatched:
        raise RuntimeError(
            f"Configurazione diversa dalla run esistente in {meta_path}: {mismatched}"
        )
    return meta


# ------------------------------------------------------- synthetic split ----

def split_by_edit(edit_ids, val_fraction=0.2, seed=0):
    """Return the set of edit_ids used for validation.

    The split is by edit, never by view: the same defect seen from another
    angle must not appear in both train and validation.
    """
    unique = sorted(set(edit_ids))
    rng = np.random.RandomState(seed)
    n_val = max(1, int(round(len(unique) * val_fraction))) if unique else 0
    chosen = rng.choice(len(unique), size=n_val, replace=False) if n_val else []
    return {unique[i] for i in chosen}
