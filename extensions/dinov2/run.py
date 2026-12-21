"""Task B5: DINOv2 ViT-S/14 instead of EfficientNet-B4 in the fixed comparison of SplatPose.

Works only on saved artifacts (test images, reference renders refs/ of the runs): no
rendering, no pose estimation. Three experiments, each one resumable:

    main     the official runs a1_* (Table 1): EfficientNet (the saved maps) vs the DINOv2
             configurations of scorers.DINO_CONFIGS          -> results/ext/dinov2_main.csv
    runs     real render and pose errors, from the B3/B4 ablation runs (k25, k100, 3k and
             7k 3DGS iterations, 42 and 105 views): EfficientNet vs DINOv2
                                                              -> results/ext/dinov2_runs.csv
    perturb  controlled errors on the refs of default_s0 (shift, rotation, blur, see
             perturb.py): both maps computed here             -> results/ext/dinov2_perturb.csv

Every map goes to $SPLATPOSE_ROOT/ext_dinov2/<method>/<source>/<class>/ (anomaly_maps.npy,
metrics.json, meta.json); a map already there is not computed again.

    python -m extensions.dinov2.run status
    python -m extensions.dinov2.run check --classes 02Unicorn      # before the rest
    python -m extensions.dinov2.run all --classes 02Unicorn        # main + runs + perturb
    python -m extensions.dinov2.run report
"""
import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from analysis import metrics
from common import io, paths
from extensions.dinov2.perturb import PERTURBATIONS, perturb
from extensions.dinov2.scorers import DINO_CONFIGS, ROBUST_DINO, Scorers
from pipeline.run_splatpose import _atomic, run_name

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "ext"
CSV = {"main": RESULTS / "dinov2_main.csv", "runs": RESULTS / "dinov2_runs.csv",
       "perturb": RESULTS / "dinov2_perturb.csv"}
SEED = 0
INDEX_DIR = metrics.INDEX_DIR       # the tests point it elsewhere

# Official runs of A, the same as results/p1_reproduction.csv and Table 2.
MAIN_RUNS = {"02Unicorn": "a1_02unicorn_30k_uint8_wsl_pose", "03Mallard": "a1_03mallard_30k_uint8_s0",
             "07Owl": "a1_07owl_30k_uint8_s0", "16Cat": "a1_16cat_30k_uint8_s0"}
PERTURB_RUN = "default_s0"
ROBUST_METHODS = ("effnet", ROBUST_DINO)


def ext_root():
    return paths.root() / "ext_dinov2"


def robust_runs(cls):
    """[(group, value, run)] of the runs experiment; the last of each group is its error-free baseline.

    02Unicorn has no 3k / 7k checkpoints of A's splat: its 3DGS rows come from the B3 retraining."""
    gs = "b3unicorn_s0" if cls == "02Unicorn" else "default_s0"
    return [("pose_steps", 25, "k25_s0"), ("pose_steps", 100, "k100_s0"), ("pose_steps", 175, "default_s0"),
            ("gs_iters", 3000, run_name(gs, iteration=3000)), ("gs_iters", 7000, run_name(gs, iteration=7000)),
            ("gs_iters", 30000, gs),
            ("views", 42, "views42_s0"), ("views", 105, "views105_s0"), ("views", 210, "default_s0")]


# ----------------------------------------------------------------- images ----

def _u8(path):
    """An image as uint8 at its own size, composited on white like io.load_image."""
    return np.round(io.load_image(path, None) * 255).astype(np.uint8)


def _load_all(paths_, threads=16):
    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(_u8, paths_))


def refs_dir(run, cls):
    return paths.run_dir(run, cls) / "refs"


def ref_paths(run, cls, n):
    """refs/<i:06d>.png of the contract (refs/<i>.png accepted); fails if any is missing."""
    d = refs_dir(run, cls)
    found = []
    for i in range(n):
        p = next((d / name for name in (f"{i:06d}.png", f"{i}.png") if (d / name).is_file()), None)
        found.append(p)
    missing = [i for i, p in enumerate(found) if p is None]
    if missing:
        raise FileNotFoundError(f"{d}: {len(missing)}/{n} reference renders missing, e.g. rows {missing[:3]}")
    return found


class Images:
    """Test images and refs of one class in RAM, read once from the Drive."""

    def __init__(self, cls, mad_root):
        self.cls, self.mad_root = cls, Path(mad_root)
        self.rows = metrics.load_test_index(cls, INDEX_DIR)
        self._tests, self._refs = None, {}

    @property
    def tests(self):
        if self._tests is None:
            print(f"{self.cls}: reading {len(self.rows)} test images", flush=True)
            self._tests = _load_all([self.mad_root / self.cls / r["image_path"] for r in self.rows])
        return self._tests

    def refs(self, run):
        if run not in self._refs:
            files = ref_paths(run, self.cls, len(self.rows))
            print(f"{self.cls}: reading {len(files)} refs of {run}", flush=True)
            self._refs = {run: _load_all(files)}         # one run at a time: they are big
        return self._refs[run]


# ------------------------------------------------------------------- maps ----

def source_name(run, perturbation="none"):
    return run if perturbation == "none" else f"{run}+{perturbation}"


def out_dir(method, run, cls, perturbation="none"):
    return ext_root() / method / source_name(run, perturbation) / cls


def compute_maps(scorer, images, run, perturbation="none"):
    tests, refs = images.tests, images.refs(run)
    n, t0, maps = len(tests), time.time(), []
    for i in range(n):
        maps.append(scorer(tests[i], perturb(refs[i], perturbation, i)))
        if (i + 1) % 100 == 0 or i + 1 == n:
            print(f"  {scorer.name} {source_name(run, perturbation)}: {i + 1}/{n} "
                  f"({1000 * (time.time() - t0) / (i + 1):.0f} ms/image)", flush=True)
    return np.stack(maps)


def method_maps(method, run, cls, images, scorers, perturbation="none", saved_effnet=True):
    """Path of the maps of `method` on the refs of `run` (with `perturbation`); computed if missing.

    EfficientNet without perturbation reads the maps saved by SplatPose itself, unless
    saved_effnet is False."""
    if method == "effnet" and perturbation == "none" and saved_effnet:
        return paths.run_dir(run, cls) / "anomaly_maps.npy"
    out = out_dir(method, run, cls, perturbation)
    path = out / "anomaly_maps.npy"
    if not path.is_file():
        scorer = scorers.get(method)
        maps = compute_maps(scorer, images, run, perturbation)
        metrics.check_maps(maps, images.rows, f"{method} {source_name(run, perturbation)}")
        io.write_meta(out, method=method, run=run, cls=cls, perturbation=perturbation,
                      input_size=scorer.size, blocks=getattr(scorer, "blocks", None), n=len(maps))
        _atomic(path, lambda p: io.save_maps(p, maps))
    return path


def method_metrics(method, run, cls, images, scorers, perturbation="none", with_aupro=True):
    """Metrics of one map set, cached in metrics.json next to it."""
    maps = method_maps(method, run, cls, images, scorers, perturbation)
    cache = out_dir(method, run, cls, perturbation) / "metrics.json"
    if cache.is_file():
        stored = json.loads(cache.read_text(encoding="utf-8"))
        if stored.get("maps") == str(maps):
            return stored["metrics"]
    m = metrics.evaluate_maps(maps, images.mad_root, cls, INDEX_DIR, with_aupro=with_aupro)
    m = json.loads(json.dumps(m, default=float))
    _atomic(cache, lambda p: p.write_text(json.dumps({"maps": str(maps), "metrics": m}, indent=2), encoding="utf-8"))
    return m


# ------------------------------------------------------------ experiments ----

def _record(experiment, cls, setting, value, m):
    metrics.save_results(CSV[experiment], cls, setting, value, SEED, m)
    print(f"{setting:<34} {str(value):>18}  {metrics.format_metrics(cls, m)}", flush=True)


def run_main(cls, images, scorers, methods=None):
    run = MAIN_RUNS[cls]
    for method in methods or ("effnet", *DINO_CONFIGS):
        _record("main", cls, method, run, method_metrics(method, run, cls, images, scorers))


def run_runs(cls, images, scorers):
    for group, value, run in robust_runs(cls):
        for method in ROBUST_METHODS:
            _record("runs", cls, f"{method}/{group}", value, method_metrics(method, run, cls, images, scorers))


def run_perturb(cls, images, scorers, perturbations=PERTURBATIONS):
    for p in perturbations:
        for method in ROBUST_METHODS:
            m = method_metrics(method, PERTURB_RUN, cls, images, scorers, perturbation=p)
            _record("perturb", cls, method, p, m)


def check(cls, images, scorers, n=20, tolerance=1e-2):
    """EfficientNet maps recomputed here from the saved refs must equal the saved ones:
    then refs, resizing and scoring are the ones of SplatPose. Also tries DINOv2 once."""
    saved = io.load_maps(paths.run_dir(PERTURB_RUN, cls) / "anomaly_maps.npy")
    scorer = scorers.get("effnet")
    tests, refs = images.tests, images.refs(PERTURB_RUN)
    n = min(n, len(tests))
    saved = saved[:n]
    again = np.stack([scorer(tests[i], refs[i]) for i in range(n)]).astype(np.float16).astype(np.float32)
    err = float(np.max(np.abs(again - saved) / (np.abs(saved).max(axis=(1, 2), keepdims=True) + 1e-6)))
    print(f"{cls}: EfficientNet recomputed on {n} images of {PERTURB_RUN}, max relative difference {err:.2e}")
    dino = scorers.get(ROBUST_DINO)(tests[0], refs[0])
    print(f"{cls}: {ROBUST_DINO} map {dino.shape}, range {dino.min():.3f}-{dino.max():.3f}")
    return err <= tolerance and dino.shape == (io.EVAL_SIZE, io.EVAL_SIZE) and np.isfinite(dino).all()


def needed_runs(cls):
    return sorted({MAIN_RUNS[cls], PERTURB_RUN} | {r for _, _, r in robust_runs(cls)})


def print_status(classes):
    for cls in classes:
        n = len(metrics.load_test_index(cls, INDEX_DIR))
        for run in needed_runs(cls):
            try:
                ref_paths(run, cls, n)
                refs = "refs ok"
            except FileNotFoundError as e:
                refs = f"MISSING: {e}"
            maps = paths.run_dir(run, cls) / "anomaly_maps.npy"
            print(f"{cls:<10} {run:<32} {refs}{'' if maps.is_file() else '  (no SplatPose maps)'}")
        done = {e: sum(1 for r in _rows(CSV[e]) if r["class"] == cls) for e in CSV}
        print(f"{cls:<10} rows in results/ext: {done}")


# ----------------------------------------------------------------- report ----

def _rows(path):
    if not Path(path).is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _mean(values):
    return f"{100 * np.mean(values):5.1f}" if values else "    –"


def report(classes):
    """Image AUROC / Pixel AUROC, mean over the classes, of the three experiments."""
    main = _rows(CSV["main"])
    print("main (official runs a1_*): image / pixel AUROC")
    for method in ("effnet", *DINO_CONFIGS):
        cells = []
        for cls in classes:
            r = [x for x in main if x["class"] == cls and x["setting"] == method]
            cells.append(f"{cls[2:]:>8} {_mean([float(x['image_auroc']) for x in r])}")
        allr = [x for x in main if x["setting"] == method and x["class"] in classes]
        print(f"  {method:<22}" + "".join(cells) + f"   mean {_mean([float(x['image_auroc']) for x in allr])}"
              f" / {_mean([float(x['pixel_auroc']) for x in allr])}")

    runs = _rows(CSV["runs"])
    print("\nruns (real errors): mean image AUROC, and its drop from the error-free run of the group")
    for group in ("pose_steps", "gs_iters", "views"):
        values = sorted({int(x["value"]) for x in runs if x["setting"].endswith("/" + group)})
        for method in ROBUST_METHODS:
            got = {v: [float(x["image_auroc"]) for x in runs if x["setting"] == f"{method}/{group}"
                       and int(x["value"]) == v and x["class"] in classes] for v in values}
            base = np.mean(got[values[-1]]) if values and got[values[-1]] else None
            cells = "  ".join(f"{v}: {_mean(got[v])}" + (f" ({100 * (np.mean(got[v]) - base):+5.1f})"
                                                       if base is not None and got[v] else "") for v in values)
            print(f"  {group:<10} {method:<22} {cells}")

    pert = _rows(CSV["perturb"])
    print(f"\nperturb (refs of {PERTURB_RUN}): mean image / pixel AUROC")
    for method in ROBUST_METHODS:
        cells = []
        for p in PERTURBATIONS:
            r = [x for x in pert if x["setting"] == method and x["value"] == p and x["class"] in classes]
            cells.append(f"{p}: {_mean([float(x['image_auroc']) for x in r])}/{_mean([float(x['pixel_auroc']) for x in r]).strip()}")
        print(f"  {method:<22} " + "  ".join(cells))


# -------------------------------------------------------------------- CLI ----

EXPERIMENTS = ("main", "runs", "perturb")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("status", "check", "all", "report", *EXPERIMENTS))
    p.add_argument("--classes", nargs="+", default=list(paths.CLASSES), choices=paths.CLASSES)
    p.add_argument("--local", default="/content/b5", help="local copy of MAD-Sim (copied from the Drive)")
    p.add_argument("--mad_path", default=None, help="MAD-Sim already local: no copy")
    args = p.parse_args(argv)

    if args.command == "status":
        print_status(args.classes)
        return 0
    if args.command == "report":
        report(args.classes)
        return 0

    from pipeline.views import local_mad
    scorers, failed = Scorers(), []
    for cls in args.classes:
        mad = Path(args.mad_path) if args.mad_path else local_mad(cls, args.local, INDEX_DIR)
        images = Images(cls, mad)
        if args.command == "check":
            if not check(cls, images, scorers):
                failed.append((cls, "check"))
            continue
        for experiment in (EXPERIMENTS if args.command == "all" else (args.command,)):
            try:
                {"main": run_main, "runs": run_runs, "perturb": run_perturb}[experiment](cls, images, scorers)
            except FileNotFoundError as e:          # a run without refs must not stop the others
                print(f"{cls} {experiment}: SKIPPED, {e}", flush=True)
                failed.append((cls, experiment))
    if failed:
        print(f"=== not done: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
