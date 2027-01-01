"""Datasets for the detector. Every sample is a dict:

    image (3, 224, 224) float in [0, 1]   inspected image
    ref   (3, 224, 224) float in [0, 1]   defect-free rendering at the same pose (zeros if not needed)
    mask  (1, 224, 224) float {0, 1}      defect mask
    label int, defect_type str, id str

Images are read with ``common.io`` at EVAL_SIZE, like every other method of the project,
and preloaded once in RAM as uint8 (Drive is slow, and DataLoader workers share the
preloaded arrays). The MAD test set is only ever read here for evaluation.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset

from common import io, paths
from detector.placeholder import PLACEHOLDER_TYPES, fake_reference, make_defect

REPO = Path(__file__).resolve().parents[1]
SIZE = io.EVAL_SIZE
EDIT_TYPES = ("Stains", "Missing", "Burrs")


# ---------------------------------------------------------------- helpers ----

def _to_u8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


def _preload(loader, items, threads=16, what="views"):
    """Load every item in parallel; print progress, since reading from Drive can take long."""
    out, n = [], len(items)
    step = max(1, n // 10)
    t0 = time.time()
    with ThreadPoolExecutor(threads) as pool:
        for i, x in enumerate(pool.map(loader, items), 1):
            out.append(x)
            if n >= 100 and (i % step == 0 or i == n):
                print(f"  loaded {i}/{n} {what} ({time.time() - t0:.0f} s)", flush=True)
    return out


def _load_rgb(path):
    return _to_u8(io.load_image(path, SIZE))


def _tensor_image(u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(u8)).permute(2, 0, 1).float() / 255.0


def _tensor_mask(mask: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))[None]


def _sample(image, ref, mask, label, defect_type, sample_id):
    return {"image": _tensor_image(image),
            "ref": _tensor_image(ref) if ref is not None else torch.zeros(3, SIZE, SIZE),
            "mask": _tensor_mask(mask), "label": int(label),
            "defect_type": defect_type, "id": sample_id}


def _worker_rng():
    # Seeded from torch, so runs are reproducible given torch.manual_seed and the
    # per-worker seeds that DataLoader derives from it.
    return np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))


def photometric(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small blur/sharpen and brightness/contrast change on the inspected image only.

    Synthetic images are splat renders (slightly soft), MAD test images are Blender
    renders (sharp): this keeps the head from relying on the sharpness of the image.
    """
    img = image.astype(np.float32) / 255.0
    if rng.random() < 0.5:
        sigma = rng.uniform(0.2, 0.8)
        blurred = ndimage.gaussian_filter(img, (sigma, sigma, 0))
        img = blurred if rng.random() < 0.5 else img + rng.uniform(0.2, 0.6) * (img - blurred)
    img = (img - 0.5) * rng.uniform(0.96, 1.04) + 0.5 + rng.uniform(-0.03, 0.03)
    return _to_u8(np.clip(img, 0, 1))


def silhouette(img, thr=0.08, border=4):
    """Object mask of an (H, W, 3) image, uint8 or float in [0, 1], on a uniform background:
    pixels whose colour differs from the median colour of the image border."""
    img = np.asarray(img, np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    edge = np.concatenate([img[:border].reshape(-1, 3), img[-border:].reshape(-1, 3),
                           img[:, :border].reshape(-1, 3), img[:, -border:].reshape(-1, 3)])
    fg = np.abs(img - np.median(edge, axis=0)).max(axis=2) > thr
    return ndimage.binary_fill_holes(ndimage.binary_opening(fg))


APPEARANCE_MAX = 0.03   # the same cap as the brightness change of photometric()
APPEARANCE_SCALE = 12   # pixels: a smooth change, much wider than a stain


def local_appearance(ref, rng, max_amplitude=APPEARANCE_MAX, scale=APPEARANCE_SCALE):
    """Brightness change that varies across the object, on the reference only.

    A smooth random field (zero mean on the object, mean absolute size drawn in
    [0, max_amplitude]) is added inside the silhouette of the reference, defect included:
    the labels do not change, so the head sees good pixels where reference and image differ
    in shading, as the MAD-Sim test image (a Blender render) and the splat render do, and
    defects with shading on top of them.
    Leaving the defect out would cut a hole in the field exactly at the defect, a cue that
    does not exist at test time. Ablation of the notebook section 10; off by default.
    """
    inside = silhouette(ref)
    if not inside.any():
        return ref
    h, w = inside.shape
    k = 4                                                # noise drawn at 1/4 resolution, then upsampled
    noise = ndimage.gaussian_filter(rng.standard_normal((h // k + 1, w // k + 1)), scale / k)
    field = ndimage.zoom(noise, k, order=1)[:h, :w]
    field = field - field[inside].mean()
    field = field / (np.abs(field[inside]).mean() + 1e-8) * rng.uniform(0, max_amplitude)
    out = ref.astype(np.float32) / 255.0 + (field * inside)[..., None]
    return _to_u8(np.clip(out, 0, 1))


# ------------------------------------------------------- synthetic (C) ----

def read_edit_type(edit_dir: Path, edit_id: str) -> str:
    """Defect type of an edit, from edit.json (falls back to the edit_id prefix)."""
    path = Path(edit_dir) / "edit.json"
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        for key in ("defect_type", "type"):
            if record.get(key) in EDIT_TYPES:
                return record[key]
    prefix = edit_id.split("_")[0]
    if prefix in EDIT_TYPES:
        return prefix
    raise ValueError(f"cannot tell the defect type of edit {edit_id} in {edit_dir}")


def limit_views(rows, max_views, seed):
    """Keep exactly max_views views for the learning curve of Q3.

    Edits are taken whole in a random order; only the last one taken is cut to reach the
    exact count (e.g. 100 views of 24-view edits: 4 whole edits plus 4 views of a fifth).
    The rows all come from one split, so the train/validation split by edit is unaffected.
    """
    if max_views is None or len(rows) <= max_views:
        return rows
    by_edit = {}
    for r in rows:
        by_edit.setdefault((r["_root"], r["edit_id"]), []).append(r)
    keys = sorted(by_edit)
    order = np.random.RandomState(seed).permutation(len(keys))
    kept = []
    for i in order:
        if len(kept) >= max_views:
            break
        kept.extend(by_edit[keys[i]])
    return kept[:max_views]


class SyntheticDataset(Dataset):
    """Synthetic splat edits in the format of docs/DATA_CONTRACT.md §6.

    roots:       one or more ``synthetic/<dataset>/<class>`` folders
    split:       "train" or "validation" (column ``split`` of index.csv, by edit_id)
    edit_types:  keep only edits of these types (Q1, Q2); invisible views of those
                 edits stay in as negatives
    max_views:   cap on the number of views (Q3)
    clean_pairs: "random" -> with prob. clean_prob a sample becomes (clean render,
                 jittered clean render, empty mask), teaching the head to ignore pose
                 errors; "extra" -> one clean pair per view appended (deterministic,
                 for validation); "none"
    jitter_prob: probability of using ref_jitter.png instead of ref.png as reference
    appearance_prob: probability of local_appearance() on the reference (training only;
                 0 = off, as in Tab. 2 and Q1-Q4)
    """

    def __init__(self, roots, split, edit_types=EDIT_TYPES, max_views=None, need_ref=True,
                 train_aug=False, jitter_prob=0.5, clean_pairs="random", clean_prob=0.25,
                 photometric_aug=True, appearance_prob=0.0, seed=0):
        if clean_pairs not in ("random", "extra", "none"):
            raise ValueError(clean_pairs)
        self.need_ref, self.train_aug = need_ref, train_aug
        self.jitter_prob, self.clean_pairs, self.clean_prob = jitter_prob, clean_pairs, clean_prob
        self.photometric_aug, self.appearance_prob = photometric_aug, appearance_prob

        rows = []
        for root in map(Path, [roots] if isinstance(roots, (str, Path)) else roots):
            index = root / "index.csv"
            if not index.is_file():
                raise FileNotFoundError(f"missing {index}: generate the synthetic dataset first (editing/)")
            types = {}
            for r in io.read_index(index):
                if split is not None and r["split"] != split:
                    continue
                if r["edit_id"] not in types:
                    types[r["edit_id"]] = read_edit_type(root / r["edit_id"], r["edit_id"])
                if types[r["edit_id"]] not in edit_types:
                    continue
                r["_root"] = str(root)
                r["edit_type"] = types[r["edit_id"]]
                rows.append(r)
        self.rows = limit_views(rows, max_views, seed)
        if not self.rows:
            raise ValueError(f"no synthetic views for split={split}, types={edit_types} in {roots}")

        def load(r):
            d = Path(r["_root"]) / r["edit_id"] / r["view_id"]
            mask = io.load_mask(d / "mask.png", SIZE, soft=True)
            ref = _load_rgb(d / "ref.png") if (need_ref or clean_pairs != "none") else None
            jit = _load_rgb(d / "ref_jitter.png") if (need_ref or clean_pairs != "none") else None
            return _load_rgb(d / "image.png"), ref, jit, mask

        self.cache = _preload(load, self.rows, what=f"synthetic views ({split})")

    def __len__(self):
        return len(self.rows) * (2 if self.clean_pairs == "extra" else 1)

    def __getitem__(self, idx):
        n = len(self.rows)
        clean = idx >= n
        r = self.rows[idx % n]
        image, ref, jit, mask = self.cache[idx % n]
        sid = f"{Path(r['_root']).name}/{r['sample_id']}"
        rng = _worker_rng() if self.train_aug else np.random.default_rng(idx)

        if self.clean_pairs == "random" and self.train_aug and rng.random() < self.clean_prob:
            clean = True
        if clean:
            image, ref = ref, jit
            mask, label, dtype, sid = np.zeros_like(mask), 0, "good", sid + "#clean"
        else:
            use_jitter = rng.random() < self.jitter_prob if self.train_aug else idx % 2 == 0
            ref = jit if use_jitter else ref
            label, dtype = int(r["label"]), r["defect_type"]

        if self.train_aug:
            if self.appearance_prob and ref is not None and rng.random() < self.appearance_prob:
                ref = local_appearance(ref, rng)
            if self.photometric_aug:
                image = photometric(image, rng)
            if rng.random() < 0.5:
                image, mask = image[:, ::-1], mask[:, ::-1]
                ref = ref[:, ::-1] if ref is not None else None
        return _sample(image, ref if self.need_ref else None, mask, label, dtype, sid)


# ------------------------------------------------ 2D placeholder (D1) ----

def train_image_paths(cls, mad_root=None):
    folder = Path(mad_root or paths.mad_dir()) / cls / "train" / "good"
    files = sorted(p for p in folder.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no training images in {folder}")
    return files


def split_train_images(files, val_fraction=0.2, seed=0):
    """Hold out whole training images for the validation of the 2D placeholder defects."""
    order = np.random.RandomState(seed).permutation(len(files))
    n_val = max(1, int(round(len(files) * val_fraction)))
    val = {files[i] for i in order[:n_val]}
    return [f for f in files if f not in val], [f for f in files if f in val]


class Placeholder2DDataset(Dataset):
    """2D pasted defects on the defect-free MAD training images (detector.placeholder).

    Each index is a deterministic sample for a given ``epoch`` (set it before every
    training epoch to get fresh defects; validation keeps epoch 0).
    """

    def __init__(self, image_paths, n_samples, defect_types=PLACEHOLDER_TYPES, good_fraction=0.2,
                 need_ref=True, train_aug=False, photometric_aug=True, seed=0):
        self.paths = [Path(p) for p in image_paths]
        self.n, self.types, self.good_fraction = n_samples, tuple(defect_types), good_fraction
        self.need_ref, self.train_aug, self.photometric_aug = need_ref, train_aug, photometric_aug
        self.seed, self.epoch = seed, 0
        self.cache = _preload(_load_rgb, self.paths)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        k = int(rng.integers(len(self.paths)))
        clean = self.cache[k].astype(np.float32) / 255.0
        sid = f"2d/{self.paths[k].parent.parent.parent.name}/{self.paths[k].stem}/{idx}"
        out = None
        if rng.random() >= self.good_fraction:
            dtype = self.types[idx % len(self.types)]
            out = make_defect(clean, dtype, rng)
        if out is None:
            image, mask, label, dtype = clean, np.zeros(clean.shape[:2], bool), 0, "good"
        else:
            image, soft = out
            mask = soft >= io.MASK_THRESHOLD
            label = int(io.is_visible_defect(mask))
            dtype = dtype if label else "good"
        ref = fake_reference(clean, rng) if self.need_ref else None
        image = _to_u8(image)
        if self.train_aug:
            if self.photometric_aug:
                image = photometric(image, rng)
            if rng.random() < 0.5:
                image, mask = image[:, ::-1], mask[:, ::-1]
                ref = ref[:, ::-1] if ref is not None else None
        return _sample(image, _to_u8(ref) if ref is not None else None, mask, label, dtype, sid)


# --------------------------------------------------------- MAD test set ----

def test_index_path(cls) -> Path:
    return REPO / "results" / "test_index" / f"{cls}.csv"


def ref_path(refs_dir: Path, n: int) -> Path:
    """refs/<n>.png of contract §4; the pipeline of A zero-pads to 6 digits."""
    for name in (f"{n:06d}.png", f"{n}.png"):
        if (refs_dir / name).is_file():
            return refs_dir / name
    return refs_dir / f"{n:06d}.png"


class MADTestDataset(Dataset):
    """Real MAD-Sim test images of one class, aligned row by row with test_index.csv.

    The two-stream head reads the SplatPose reference ``runs/<run>/<class>/refs``.
    Used for evaluation only.
    """

    def __init__(self, cls, run=None, need_ref=True, mad_root=None, refs_dir=None, index_path=None):
        self.cls, self.need_ref = cls, need_ref
        self.rows = io.read_index(index_path or test_index_path(cls))
        class_dir = Path(mad_root or paths.mad_dir()) / cls
        refs = None
        if need_ref:
            refs = Path(refs_dir) if refs_dir is not None else paths.run_dir(run, cls) / "refs"
            missing = [n for n in range(len(self.rows)) if not ref_path(refs, n).is_file()]
            if missing:
                raise FileNotFoundError(f"{len(missing)}/{len(self.rows)} reference renders missing in {refs} "
                                        f"(first: {missing[:3]}); run SplatPose on {cls} first")

        def load(item):
            n, r = item
            mask = (io.load_mask(class_dir / r["mask_path"], SIZE) if r["mask_path"]
                    else np.zeros((SIZE, SIZE), bool))
            ref = _load_rgb(ref_path(refs, n)) if need_ref else None
            return _load_rgb(class_dir / r["image_path"]), ref, mask

        self.cache = _preload(load, list(enumerate(self.rows)))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        image, ref, mask = self.cache[idx]
        return _sample(image, ref, mask, r["label"], r["defect_type"], r["id"])

    @property
    def masks(self):
        return np.stack([c[2] for c in self.cache]).astype(bool)

    @property
    def defect_types(self):
        return [r["defect_type"] for r in self.rows]
