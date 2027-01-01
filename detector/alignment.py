"""Why the two-stream head loses more than SplatPose on Owl and Cat (notebook section 9).

Analysis only: nothing here trains or selects a model. Every check reads files that
already exist: the MAD-Sim test images, the references and raw maps of the SplatPose
runs of Tab. 2, the raw maps of the Tab. 2 heads and the synthetic training views.

A  false alarms  share of good test images that score above the median defective one
B  alignment     IoU between the object silhouette in the test photo and in its
                 reference (MAD-Sim gives no test poses, so it is measured on the images)
C  link          on good images: Spearman correlation between misalignment and score,
                 and share of images whose maximum falls where the silhouettes disagree
D  shift         every reference moved by s pixels: image AUROC of the head and of the
                 SplatPose rule, recomputed on the same moved references
E  training      the same misalignment on the training pairs (ref vs ref_jitter of the
                 synthetic views) against the one met at test time
F  appearance    colour difference between image and reference inside the object, away
                 from the contour: on good test images against the score, and in the
                 training pairs (image vs ref, defect excluded) against the test
A' missed        mirror of A: share of defective images below the median good one,
                 overall and per defect type
G  perturbed     an appearance difference of known size added to the reference inside
                 the object, local (smooth, varies across the object) or global (the same
                 everywhere): image AUROC of the head and of the SplatPose rule
H  parts         the difference between test image and reference inside the object split
                 into a smooth part and a fine one, and how much of it falls on edges and on
                 bright spots; which part goes with the score and where the maxima fall
pose check       (Cat) order and table of the visual check of the reference pose, §11.3
score modes      image AUROC with the maximum of the map and with the mean of its top-k
                 pixels (ROADMAP §5), §11.4

"photo" in names and comments means the MAD-Sim test image: a Blender render of the
object, not a real photograph. The reference is a render of the splat (SH degree 0, as in
SplatPose), so colour does not change with the viewing direction.

The silhouette is the set of pixels whose colour differs from the median colour of the
image border (uniform backgrounds). The figure of section 9 shows it, to check it by eye.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage, stats
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from common import eval as ceval
from common import io, paths
from common.eval import image_scores, postprocess
from detector.data import MADTestDataset, _load_rgb, _preload, _sample, _to_u8, photometric, silhouette
from detector.model import IMAGENET_MEAN, IMAGENET_STD
from detector.train import load_model, predict

SHIFTS = (0, 2, 4, 8)   # pixels at 224 x 224
BAND = 4                # the evaluation smooths with sigma 4: a boundary error spreads this far
AMPLITUDES = (0.0, 0.01, 0.02, 0.03)   # mean colour change in [0, 1]; Owl/Cat measure ~0.023 (F1)
SCALE = 12              # pixels, smoothing of the local field
FAITHFUL = ("02Unicorn", "03Mallard")   # classes whose render matches the photo (F1): G runs on these


# ------------------------------------------------------------ silhouettes ----

def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def mismatch_band(a, b, width=BAND):
    """Where the two silhouettes disagree, widened by the smoothing of the evaluation."""
    return ndimage.binary_dilation(a ^ b, iterations=width)


def silhouettes_of(test_ds: MADTestDataset):
    """Silhouettes of every test photo and of its reference, (N, H, W) bool each."""
    photo = np.stack([silhouette(c[0]) for c in test_ds.cache])
    ref = np.stack([silhouette(c[1]) for c in test_ds.cache])
    return photo, ref


# ------------------------------------------------------------ A, B and C ----

def false_alarms(raw_maps, types):
    """A: image AUROC and share of good images above the median defective image."""
    scores = image_scores(postprocess(raw_maps))
    good = np.asarray(types) == "good"
    return {"image_auroc": float(roc_auc_score(~good, scores)),
            "good_above_median_defect": float((scores[good] > np.median(scores[~good])).mean())}


def alignment_link(raw_maps, types, sil_photo, sil_ref):
    """B and C on the good test images.

    misalignment: 1 - IoU of the silhouettes (median over the good images);
    spearman:     correlation between misalignment and image score;
    max_on_mismatch: share of good images whose maximum lies in the mismatch band;
    mismatch_area:   mean share of the image covered by the band (the chance level).
    """
    good = np.flatnonzero(np.asarray(types) == "good")
    smoothed = postprocess(np.asarray(raw_maps)[good])
    scores = image_scores(smoothed)
    mis = np.array([1 - iou(sil_photo[k], sil_ref[k]) for k in good])
    rho, p = stats.spearmanr(mis, scores)
    on, area = [], []
    for j, k in enumerate(good):
        band = mismatch_band(sil_photo[k], sil_ref[k])
        y, x = np.unravel_index(smoothed[j].argmax(), smoothed[j].shape)
        on.append(band[y, x])
        area.append(band.mean())
    return {"misalignment": float(np.median(mis)), "spearman": float(rho), "p_value": float(p),
            "max_on_mismatch": float(np.mean(on)), "mismatch_area": float(np.mean(area))}


# ------------------------------------------------------------------- D ----

def shift_refs(refs, s, seed=0):
    """Every reference moved by s pixels in a random direction (the same direction per
    image for every s, so the curves differ only by the size of the shift)."""
    rng = np.random.default_rng(seed)
    out = []
    for ref in refs:
        a = rng.uniform(0, 2 * np.pi)
        dy, dx = int(round(s * np.sin(a))), int(round(s * np.cos(a)))
        out.append(ndimage.shift(ref, (dy, dx, 0), order=0, mode="nearest"))
    return out


class _Pairs(Dataset):
    def __init__(self, images, refs, masks, rows):
        self.images, self.refs, self.masks, self.rows = images, refs, masks, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return _sample(self.images[i], self.refs[i], self.masks[i], r["label"], r["defect_type"], r["id"])


def head_maps(model, images, refs, masks, rows, batch_size=16):
    loader = DataLoader(_Pairs(images, refs, masks, rows), batch_size=batch_size, shuffle=False)
    return predict(model, loader, next(model.parameters()).device)[0]


@torch.no_grad()
def splatpose_maps(backbone, images, refs, batch_size=16):
    """Raw maps of the SplatPose rule, as in train_and_render.py: squared error of the
    normalized pixels plus, for each backbone level, the squared feature error upsampled
    to the image size (both summed over channels)."""
    device = next(backbone.parameters()).device
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def tensor(u8):
        x = torch.from_numpy(np.stack(u8)).permute(0, 3, 1, 2).float().to(device) / 255.0
        return (x - mean) / std

    out = []
    for i in range(0, len(images), batch_size):
        x, r = tensor(images[i:i + batch_size]), tensor(refs[i:i + batch_size])
        score = ((r - x) ** 2).sum(1, keepdim=True)
        for fr, fx in zip(backbone(r), backbone(x)):
            score += F.interpolate(((fr - fx) ** 2).sum(1, keepdim=True), size=x.shape[-2:],
                                   mode="bilinear", align_corners=False)
        out.append(score[:, 0].cpu().numpy())
    return np.concatenate(out)


def shift_experiment(cls, run, head_experiment, shifts=SHIFTS, seed=0, test_ds=None):
    """D: rows (class, method, shift, image_auroc, pixel_auroc).

    method "head" and "splatpose" are recomputed on the moved references; at shift 0 the
    rows "head_saved" and "splatpose_saved" evaluate the saved maps of Tab. 2, to check
    that the recomputation reproduces them.
    """
    test_ds = test_ds or MADTestDataset(cls, run)
    images, refs, masks = (list(x) for x in zip(*test_ds.cache))
    gt, types = test_ds.masks, test_ds.defect_types
    model, _ = load_model(paths.detector_dir(head_experiment))
    rows = []

    def add(method, s, raw):
        m = ceval.evaluate(raw, gt, types, with_aupro=False)
        rows.append({"class": cls, "method": method, "shift": s,
                     "image_auroc": m["image_auroc"], "pixel_auroc": m["pixel_auroc"]})

    add("head_saved", 0, io.load_maps(paths.detector_dir(head_experiment) / cls / "anomaly_maps.npy"))
    add("splatpose_saved", 0, io.load_maps(paths.run_dir(run, cls) / "anomaly_maps.npy"))
    for s in shifts:
        moved = shift_refs(refs, s, seed)
        add("head", s, head_maps(model, images, moved, masks, test_ds.rows))
        add("splatpose", s, splatpose_maps(model.backbone, images, moved))
    return rows


# ------------------------------------------------------------------- E ----

def training_misalignment(dataset, cls, n=300, seed=0):
    """1 - IoU between ref.png and ref_jitter.png of n random synthetic training views:
    the misalignment the head saw in training (clean pairs and jittered references)."""
    root = paths.synth_dir(dataset, cls)
    rows = [r for r in io.read_index(root / "index.csv") if r["split"] == "train"]
    pick = np.random.default_rng(seed).choice(len(rows), min(n, len(rows)), replace=False)

    def load(r):
        d = root / r["edit_id"] / r["view_id"]
        return 1 - iou(silhouette(io.load_image(d / "ref.png")), silhouette(io.load_image(d / "ref_jitter.png")))

    return np.array(_preload(load, [rows[k] for k in pick], what="training pairs"))


# ------------------------------------------------------------------- F ----

def interior(sil_a, sil_b, width=BAND):
    """Inside both silhouettes and at least `width` pixels from their contours, so that
    the misalignment of B-E does not enter the measure."""
    return ndimage.binary_erosion(sil_a & sil_b, iterations=width)


def appearance_gap(image, ref, region):
    """Mean absolute colour difference in [0, 1] (mean over RGB) inside region."""
    if not region.any():
        return float("nan")
    d = np.abs(np.asarray(image, np.float32) - np.asarray(ref, np.float32)).mean(axis=2) / 255.0
    return float(d[region].mean())


def good_appearance(test_ds, sil_photo, sil_ref):
    """Appearance gap (photo vs reference) of every good test image, in test order."""
    good = np.flatnonzero(np.asarray(test_ds.defect_types) == "good")
    return np.array([appearance_gap(test_ds.cache[k][0], test_ds.cache[k][1],
                                    interior(sil_photo[k], sil_ref[k])) for k in good])


def appearance_link(raw_maps, types, gaps, sil_photo, sil_ref):
    """F on the good test images (gaps from good_appearance).

    appearance_gap: median colour difference inside the object;
    spearman:       correlation between that difference and the image score;
    max_inside:     share of good images whose maximum lies inside the object interior;
    inside_area:    mean share of the image covered by the interior (the chance level).
    """
    good = np.flatnonzero(np.asarray(types) == "good")
    smoothed = postprocess(np.asarray(raw_maps)[good])
    scores = image_scores(smoothed)
    ok = ~np.isnan(gaps)
    rho, p = stats.spearmanr(gaps[ok], scores[ok])
    on, area = [], []
    for j, k in enumerate(good):
        inside = interior(sil_photo[k], sil_ref[k])
        y, x = np.unravel_index(smoothed[j].argmax(), smoothed[j].shape)
        on.append(inside[y, x])
        area.append(inside.mean())
    return {"appearance_gap": float(np.nanmedian(gaps)), "spearman": float(rho), "p_value": float(p),
            "max_inside": float(np.mean(on)), "inside_area": float(np.mean(area))}


def training_appearance(dataset, cls, n=300, seed=0):
    """Appearance gap of n random synthetic training views, image.png vs ref.png (the
    same pose), on the object interior minus the defect mask widened by BAND.

    Returns (plain, augmented): augmented applies the photometric change of training to
    the image, so it is the difference the head actually saw on non-defective pixels.
    """
    root = paths.synth_dir(dataset, cls)
    rows = [r for r in io.read_index(root / "index.csv") if r["split"] == "train"]
    pick = np.random.default_rng(seed).choice(len(rows), min(n, len(rows)), replace=False)

    def load(item):
        k, r = item
        d = root / r["edit_id"] / r["view_id"]
        image, ref = _load_rgb(d / "image.png"), _load_rgb(d / "ref.png")
        defect = ndimage.binary_dilation(io.load_mask(d / "mask.png", image.shape[0], soft=True),
                                         iterations=BAND)
        inside = interior(silhouette(image), silhouette(ref)) & ~defect
        aug = photometric(image, np.random.default_rng([seed, int(k)]))
        return appearance_gap(image, ref, inside), appearance_gap(aug, ref, inside)

    out = np.array(_preload(load, [(k, rows[k]) for k in pick], what="training pairs"))
    return out[:, 0], out[:, 1]


# ------------------------------------------------------------------- A' ----

def missed_defects(raw_maps, types):
    """A': share of defective images below the median good image, overall and per type."""
    scores = image_scores(postprocess(raw_maps))
    types = np.asarray(types)
    good = np.median(scores[types == "good"])
    out = {"defect_below_median_good": float((scores[types != "good"] < good).mean())}
    for t in sorted(set(types) - {"good"}):
        out[f"below_{t}"] = float((scores[types == t] < good).mean())
    return out


# ------------------------------------------------------------------- G ----

def perturb_refs(refs, kind, amplitude, seed=0, scale=SCALE):
    """Add a brightness change of mean absolute size `amplitude` to every reference,
    inside its silhouette only. kind "local": a smooth random field (Gaussian noise
    smoothed by `scale` px, zero mean, so it varies across the object); kind "global":
    the same offset everywhere on the object, sign at random. Each image keeps the same
    field for every amplitude, so the curves differ only by the size of the change."""
    rng = np.random.default_rng(seed)
    out = []
    for ref in refs:
        inside = silhouette(ref)
        noise = ndimage.gaussian_filter(rng.standard_normal(inside.shape), scale)
        sign = rng.choice((-1.0, 1.0))
        if kind not in ("local", "global"):
            raise ValueError(kind)
        if kind == "global":
            field = np.full(inside.shape, sign)
        elif inside.any():
            field = noise - noise[inside].mean()
            field /= np.abs(field[inside]).mean()
        else:
            field = np.zeros(inside.shape)
        change = amplitude * field * inside
        out.append(_to_u8(np.clip(ref.astype(np.float32) / 255.0 + change[..., None], 0, 1)))
    return out


def appearance_experiment(cls, run, head_experiment, amplitudes=AMPLITUDES, seed=0, test_ds=None):
    """G: rows (class, kind, amplitude, method, image_auroc, pixel_auroc, measured_gap).

    measured_gap is the colour change actually applied (after clipping and rounding),
    mean over the images, measured inside the reference silhouette as in F.
    """
    test_ds = test_ds or MADTestDataset(cls, run)
    images, refs, masks = (list(x) for x in zip(*test_ds.cache))
    gt, types = test_ds.masks, test_ds.defect_types
    model, _ = load_model(paths.detector_dir(head_experiment))
    rows = []
    for kind in ("local", "global"):
        for a in amplitudes:
            changed = perturb_refs(refs, kind, a, seed)
            gap = float(np.mean([appearance_gap(c, r, silhouette(r)) for c, r in zip(changed, refs)]))
            for method, raw in (("head", head_maps(model, images, changed, masks, test_ds.rows)),
                                ("splatpose", splatpose_maps(model.backbone, images, changed))):
                m = ceval.evaluate(raw, gt, types, with_aupro=False)
                rows.append({"class": cls, "kind": kind, "amplitude": a, "method": method,
                             "image_auroc": m["image_auroc"], "pixel_auroc": m["pixel_auroc"],
                             "measured_gap": gap})
    return rows


# ------------------------------------------------------------------- H ----

EDGE_TOP = 0.20     # share of the interior taken as edges: highest gradient of the reference
BRIGHT_TOP = 0.05   # share of the interior taken as bright spots: brightest pixels of the test image
MIN_GRADIENT = 0.01 # edges need at least this gradient (about a 2-3 grey level step): flat faces are not edges
NEAR = 2            # pixels: a maximum of the smoothed map counts as "on" a region this close to it
MIN_PIXELS = 50     # interiors smaller than this are skipped (no reliable quantiles)


def _gray(u8):
    return np.asarray(u8, np.float32).mean(axis=2) / 255.0


def split_difference(image, ref, region, scale=BAND):
    """Signed brightness difference image - ref inside region, split in two parts.

    smooth: the difference smoothed with sigma `scale` (normalized inside region, so the
            background does not leak in). Sigma 4 is the smoothing of the evaluation and
            keeps about 95% of a field like the one of G and local_appearance (noise
            smoothed by 12 px), which therefore ends up here;
    fine:   the rest, detail narrower than a few pixels (edges, highlights, thin lines).
    """
    d = (_gray(image) - _gray(ref)) * region
    weight = ndimage.gaussian_filter(region.astype(np.float32), scale)
    smooth = np.where(region, ndimage.gaussian_filter(d, scale) / np.maximum(weight, 1e-6), 0.0)
    return smooth, np.where(region, d - smooth, 0.0)


def edges_and_bright(image, ref, region, edge_top=EDGE_TOP, bright_top=BRIGHT_TOP):
    """Edges: pixels of region with the highest gradient of the reference (the splat has no
    highlights, so its gradient is geometry and texture), at least MIN_GRADIENT. Bright
    spots: brightest pixels of the test image inside region (on a dark object, the
    highlights). Ties and the floor can change the areas: difference_parts reports them."""
    grad = ndimage.gaussian_gradient_magnitude(_gray(ref), 1.0)
    lum = _gray(image)
    edges = region & (grad >= max(np.quantile(grad[region], 1 - edge_top), MIN_GRADIENT))
    bright = region & (lum >= np.quantile(lum[region], 1 - bright_top))
    return edges, bright


def _parts_of(image, ref, region):
    smooth, fine = split_difference(image, ref, region)
    edges, bright = edges_and_bright(image, ref, region)
    return smooth, fine, edges, bright


def difference_parts(test_ds, sil_photo, sil_ref):
    """H1 on the good test images, in test order: dict of arrays

    smooth_gap, fine_gap: mean absolute size of the two parts of split_difference;
    edge_share:   share of the absolute difference that falls on the edges;
    edge_area:    share of the interior covered by the edges (the chance level of edge_share,
                  about EDGE_TOP);
    bright_share, bright_area: the same for the bright spots (about BRIGHT_TOP).
    """
    good = np.flatnonzero(np.asarray(test_ds.defect_types) == "good")
    out = {k: np.full(len(good), np.nan) for k in ("smooth_gap", "fine_gap", "edge_share", "edge_area",
                                                   "bright_share", "bright_area")}
    for j, k in enumerate(good):
        image, ref = test_ds.cache[k][0], test_ds.cache[k][1]
        inside = interior(sil_photo[k], sil_ref[k])
        if inside.sum() < MIN_PIXELS:
            continue
        smooth, fine, edges, bright = _parts_of(image, ref, inside)
        a = np.abs(_gray(image) - _gray(ref))
        total = a[inside].sum() + 1e-8
        out["smooth_gap"][j], out["fine_gap"][j] = np.abs(smooth[inside]).mean(), np.abs(fine[inside]).mean()
        out["edge_share"][j], out["bright_share"][j] = a[edges].sum() / total, a[bright].sum() / total
        out["edge_area"][j], out["bright_area"][j] = edges.sum() / inside.sum(), bright.sum() / inside.sum()
    return out


def _spearman(x, y):
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float("nan"), float("nan")
    rho, p = stats.spearmanr(x[ok], y[ok])
    return float(rho), float(p)


def difference_link(raw_maps, types, parts, test_ds, sil_photo, sil_ref):
    """H2 on the good test images (parts from difference_parts).

    spearman_smooth/fine: correlation between the image score and smooth_gap / fine_gap;
    pixel_rho_smooth/fine: inside the object, correlation between the smoothed map and the
        size of each part (smoothed like the map), mean over the images;
    max_near_edges / max_near_bright: among the images whose maximum lies inside the object,
        share whose maximum is within NEAR px of an edge / a bright spot;
    near_edges_area / near_bright_area: mean share of the interior within NEAR px of them
        (the chance level for the line above).
    """
    good = np.flatnonzero(np.asarray(types) == "good")
    smoothed = postprocess(np.asarray(raw_maps)[good])
    scores = image_scores(smoothed)
    out = {}
    for name in ("smooth", "fine"):
        out[f"spearman_{name}"], out[f"p_{name}"] = _spearman(parts[f"{name}_gap"], scores)
    rho_s, rho_f, on_e, area_e, on_b, area_b = [], [], [], [], [], []
    for j, k in enumerate(good):
        image, ref = test_ds.cache[k][0], test_ds.cache[k][1]
        inside = interior(sil_photo[k], sil_ref[k])
        if inside.sum() < MIN_PIXELS:
            continue
        smooth, fine, edges, bright = _parts_of(image, ref, inside)
        m = smoothed[j]
        for size, acc in ((np.abs(smooth), rho_s), (np.abs(fine), rho_f)):
            acc.append(_spearman(m[inside], ndimage.gaussian_filter(size, BAND)[inside])[0])
        y, x = np.unravel_index(m.argmax(), m.shape)
        if not inside[y, x]:
            continue
        for region, on, area in ((edges, on_e, area_e), (bright, on_b, area_b)):
            near = ndimage.binary_dilation(region, iterations=NEAR) & inside
            on.append(near[y, x])
            area.append(near.sum() / inside.sum())
    mean = lambda v: float(np.nanmean(v)) if len(v) else float("nan")
    out.update({"pixel_rho_smooth": mean(rho_s), "pixel_rho_fine": mean(rho_f), "max_inside_n": len(on_e),
                "max_near_edges": mean(on_e), "near_edges_area": mean(area_e),
                "max_near_bright": mean(on_b), "near_bright_area": mean(area_b)})
    return out


# ------------------------------------------------------- pose check (Cat) ----

def pose_check_order(head_scores, n_extreme=10, seeds=(0, 1)):
    """Order in which the good images were shown for the visual pose check of §11.3.

    First the n_extreme highest and n_extreme lowest head scores, shuffled with seeds[0]
    (shown as #0 .. #2n-1), then the others, shuffled with seeds[1]. Scores were hidden
    while judging. Returns a list of (group, j), j indexing head_scores.
    """
    order = np.argsort(-np.asarray(head_scores))
    n_extreme = min(n_extreme, len(order) // 2)
    first = [("alto", j) for j in order[:n_extreme]] + [("basso", j) for j in order[-n_extreme:]]
    first = [first[i] for i in np.random.default_rng(seeds[0]).permutation(len(first))]
    rest = order[n_extreme:len(order) - n_extreme]
    return first + [("medio", rest[i]) for i in np.random.default_rng(seeds[1]).permutation(len(rest))]


def pose_check_table(types, head_all, sp_all, wrong, doubtful=(), **order_args):
    """Rows of the pose check: one per good image, in the order shown.

    types, head_all, sp_all: defect types and image scores of all test images;
    wrong:    the numbers (#) judged to have a wrong reference pose;
    doubtful: the subset of `wrong` judged with doubt.
    above_defect_median is the false alarm of A (§9): above the median defective image.
    """
    types = np.asarray(types)
    good = np.flatnonzero(types == "good")
    head_s, sp_s = np.asarray(head_all)[good], np.asarray(sp_all)[good]
    med_head = np.median(np.asarray(head_all)[types != "good"])
    med_sp = np.median(np.asarray(sp_all)[types != "good"])
    head_rank = stats.rankdata(-head_s, method="min")
    sp_rank = stats.rankdata(-sp_s, method="min")
    rows = []
    for n, (group, j) in enumerate(pose_check_order(head_s, **order_args)):
        rows.append({"n": n, "group": group, "test_index": int(good[j]),
                     "head_score": float(head_s[j]), "splatpose_score": float(sp_s[j]),
                     "wrong_pose": n in wrong, "doubtful": n in doubtful,
                     "head_rank": int(head_rank[j]), "splatpose_rank": int(sp_rank[j]),
                     "head_above_defect_median": bool(head_s[j] > med_head),
                     "splatpose_above_defect_median": bool(sp_s[j] > med_sp)})
    return rows


# ------------------------------------------------------ image score top-k ----

def score_modes(raw_maps, masks, types, modes=("max", "topk")):
    """Image AUROC (overall and per defect type) with each image score of common.eval:
    the maximum of the map (Tab. 2) or the mean of its top-k pixels (k as in
    common.eval.image_scores, fixed there before any result)."""
    rows = []
    for mode in modes:
        m = ceval.evaluate(raw_maps, masks, types, score_mode=mode, with_aupro=False)
        rows.append({"score": mode, "image_auroc": m["image_auroc"],
                     **{f"image_auroc_{t}": v["image_auroc"] for t, v in m["per_type"].items()}})
    return rows


# ---------------------------------------------------------------- figures ----

def crop_box(mask, margin=10):
    """Square crop (row slice, column slice) around the True pixels of mask plus a margin,
    kept inside the image: the objects fill a small part of the 224 x 224 frame."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return slice(0, h), slice(0, w)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(min(max(y1 - y0, x1 - x0) + 2 * margin, h, w))
    top = int(np.clip((y0 + y1) // 2 - side // 2, 0, h - side))
    left = int(np.clip((x0 + x1) // 2 - side // 2, 0, w - side))
    return slice(top, top + side), slice(left, left + side)
