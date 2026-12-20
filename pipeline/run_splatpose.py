"""SplatPose on the test set of one class, saving every artifact of docs/DATA_CONTRACT.md §4.

    coarse pose (LoFTR)  ->  refinement through the splat  ->  raw anomaly map

Steps and formats are those of train_and_render.py (A3), so the results are
comparable; here the pose is read at several step counts and LoFTR is faster.
One refinement gives the results of several step counts: --k 25 100 175 300
writes four runs. Every finished image is saved at once, so after a Colab
disconnection the same command resumes from where it stopped.

Example (Colab, SPLATPOSE_ROOT set, splat in splats/default_s0/02Unicorn/):
    python -m pipeline.run_splatpose --classes 02Unicorn --splat_run default_s0 \
        --iteration 30000 --k 25 100 175 300 --mad_path /content/MAD-Sim
With a splat whose name is not the one of the contract, --run gives the name of the outputs:
    ... --classes 03Mallard --splat_run a1_03mallard_30k_uint8_s0 --run default_s0
"""
import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from analysis.metrics import INDEX_DIR, check_maps, load_test_index
from common import io, paths, poses
from pipeline.coarse import RENDER_SIZE, build_matcher, load_train_views, to_gray

DEFAULT_ITERATION = 30000
DEFAULT_K = 175
SAVE_COARSE_EVERY = 10
OUTPUTS = ("meta.json", "coarse_poses.npy", "est_poses.npy", "est_poses_k.npz", "anomaly_maps.npy", "times.json")


# ---------------------------------------------------------------- names ----

def split_run(run):
    """'default_s0' -> ('default', 0)"""
    m = re.fullmatch(r"(.+)_s(\d+)", run)
    if not m:
        raise ValueError(f"run name {run!r} must end with the seed, e.g. default_s0")
    return m.group(1), int(m.group(2))


def run_name(run, iteration=DEFAULT_ITERATION, k=DEFAULT_K):
    """Name of the run, with only what differs from the defaults (contract §1):
    default_s0, iters7k_s0, k100_s0, views42_s0, views42_k100_s0."""
    base, seed = split_run(run)
    parts = [] if base == "default" else [base]
    if iteration != DEFAULT_ITERATION:
        parts.append(f"iters{iteration // 1000}k" if iteration % 1000 == 0 else f"iters{iteration}")
    if k != DEFAULT_K:
        parts.append(f"k{k}")
    return f"{'_'.join(parts) or 'default'}_s{seed}"


# ---------------------------------------------------------------- files ----

def _atomic(path, write):
    """Write to a temporary file and rename it: an interrupted write never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("tmp_" + path.name)
    write(tmp)
    os.replace(tmp, path)


def is_complete(run_dir, n):
    """True if all the artifacts of a run are there (meta.json is written last)."""
    run_dir = Path(run_dir)
    return all((run_dir / f).is_file() for f in OUTPUTS) and all((run_dir / "refs" / f"{i:06d}.png").is_file()
                                                                for i in range(n))


def _resize(image, size):
    """Render (H, W, 3) -> size x size, through 8 bits and PIL bilinear like io.load_image."""
    img = Image.fromarray(np.clip(np.round(image * 255), 0, 255).astype(np.uint8))
    return np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0


def check_same_setup(work, setup):
    """The partial results in `work` must come from the same splat and settings."""
    path = Path(work) / "setup.json"
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != setup:
            diff = {key: (old.get(key), setup.get(key)) for key in {**old, **setup} if old.get(key) != setup.get(key)}
            raise RuntimeError(f"{work} holds partial results made with other settings {diff} (old, new): "
                               "use --overwrite to discard them")
    else:
        _atomic(path, lambda p: p.write_text(json.dumps(setup, indent=2), encoding="utf-8"))


# --------------------------------------------------------------- models ----

class Engine:
    """The GPU parts. The models are loaded only when needed, and once per process."""

    def __init__(self, batch_size=8):
        self.batch_size = batch_size
        self._scorer = None

    def matcher(self, views):
        """f(test image at 800 px) -> (index of the training view, number of matches)"""
        matcher = build_matcher(views, paths.loftr_checkpoint(), batch_size=self.batch_size)
        return lambda image: matcher.best(to_gray(image))

    def refiner(self, ply, fov_x):
        """f(test image at 800 px, coarse c2w, k_values, seed) -> snapshots"""
        from pipeline.refine import SplatRefiner
        return SplatRefiner(ply, fov_x)

    def score(self, test_image, reference):
        if self._scorer is None:
            from pipeline.scoring import FeatureScorer, load_backbone
            self._scorer = FeatureScorer(load_backbone())
        return self._scorer(test_image, reference)


# ---------------------------------------------------------------- steps ----

def _coarse_ms(source, n):
    """ms per image of the coarse step: in times.json, or in coarse_ms.npy (the 02Unicorn run of A). NaN if unknown:
    a missing time must not stop the ablation."""
    file = source / "times.json"
    times = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
    if "coarse_ms" in times:
        ms = np.array(times["coarse_ms"], dtype=np.float64)
    elif (source / "coarse_ms.npy").is_file():
        ms = np.load(source / "coarse_ms.npy").astype(np.float64)
    else:
        ms = np.full(n, np.nan)
    if ms.shape != (n,):
        raise ValueError(f"{source}: {ms.shape} coarse times, expected {(n,)}")
    return ms


def _import_coarse(source_run, cls, views, n):
    """Coarse poses already computed by another run (e.g. Federico's default one)."""
    source = paths.run_dir(source_run, cls)
    c2w = np.load(source / "coarse_poses.npy")
    if c2w.shape != (n, 4, 4):
        raise ValueError(f"{source}/coarse_poses.npy: shape {c2w.shape}, expected {(n, 4, 4)}")
    distance = np.abs(c2w[:, None] - views.c2w[None]).max(axis=(2, 3))      # each one must be a training pose
    view = distance.argmin(axis=1)
    if distance.min(axis=1).max() > 1e-6:
        raise ValueError(f"{source}/coarse_poses.npy was made with other training views")
    return views.c2w[view], _coarse_ms(source, n), view, np.full(n, -1)


def coarse_poses(cls, run, rows, views, class_dir, engine, limit=None, coarse_from=None):
    """(N, 4, 4) coarse poses and ms per image; NaN where not computed yet.

    They depend on the training views, not on the splat iteration or on k, so
    they are computed once per run name and reused by all its ablations."""
    n, todo = len(rows), len(rows) if limit is None else min(limit, len(rows))
    file = paths.run_dir("_work", run) / cls / "coarse.npz"
    c2w, ms = np.full((n, 4, 4), np.nan), np.full(n, np.nan)
    view, matches = np.full(n, -1), np.full(n, -1)
    if file.is_file():
        with np.load(file) as old:
            if old["c2w"].shape != c2w.shape or not np.array_equal(old["train_c2w"], views.c2w):
                raise RuntimeError(f"{file} was made with other training views or another test set: delete it to start again")
            c2w, ms, view, matches = old["c2w"], old["ms"], old["view"], old["matches"]
    elif coarse_from:
        c2w, ms, view, matches = _import_coarse(coarse_from, cls, views, n)
        _atomic(file, lambda p: np.savez(p, c2w=c2w, ms=ms, view=view, matches=matches, train_c2w=views.c2w))
        print(f"{cls}: coarse poses taken from runs/{coarse_from}")
    missing = [i for i in range(todo) if view[i] < 0]
    if not missing:
        return c2w, ms

    print(f"{cls}: LoFTR on {len(missing)} test images against {len(views.paths)} training views")
    best = engine.matcher(views)
    for count, i in enumerate(missing, 1):
        image = io.load_image(class_dir / rows[i]["image_path"], RENDER_SIZE)
        start = time.perf_counter()
        view[i], matches[i] = best(image)
        ms[i] = 1000 * (time.perf_counter() - start)
        c2w[i] = views.c2w[view[i]]
        if count % SAVE_COARSE_EVERY == 0 or count == len(missing):
            _atomic(file, lambda p: np.savez(p, c2w=c2w, ms=ms, view=view, matches=matches, train_c2w=views.c2w))
    if (matches[missing] == 0).any():
        print(f"{cls}: warning, no LoFTR match for test images {[i for i in missing if matches[i] == 0]}")
    return c2w, ms


def run_class(cls, splat_run="default_s0", iteration=DEFAULT_ITERATION, k_values=(DEFAULT_K,), mad_path=None,
              train_path=None, index_dir=INDEX_DIR, engine=None, limit=None, overwrite=False, run=None,
              coarse_from=None):
    """Run one class and write one run folder per value of k. Returns {k: run name}.

    splat_run: folder of the splat in splats/; run: base name of the outputs (default: the same).
    coarse_from: run whose coarse_poses.npy is reused instead of running LoFTR.
    limit: only the first images, to measure the time; nothing final is written,
    but the images done are kept and the full run starts after them."""
    mad = Path(mad_path) if mad_path else paths.mad_dir()
    k_values = sorted(set(int(k) for k in k_values))
    run = run or splat_run
    seed = split_run(run)[1]
    rows = load_test_index(cls, index_dir)
    n = len(rows)
    names = {k: run_name(run, iteration, k) for k in k_values}
    if not overwrite and all(is_complete(paths.run_dir(r, cls), n) for r in names.values()):
        print(f"{cls}: {', '.join(names.values())} already done")
        return names

    ply = paths.splat_ply(splat_run, cls, iteration)
    if not ply.is_file():
        raise FileNotFoundError(f"splat not found: {ply}")
    engine = engine or Engine()
    views = load_train_views(train_path or mad, cls)
    coarse, coarse_ms = coarse_poses(cls, run, rows, views, mad / cls, engine, limit, coarse_from)

    work = paths.run_dir("_work", run) / cls / f"iter{iteration}_k{'-'.join(map(str, k_values))}"
    if overwrite:
        shutil.rmtree(work, ignore_errors=True)
        for name in names.values():     # no longer complete: after an interruption, resume without --overwrite
            (paths.run_dir(name, cls) / "meta.json").unlink(missing_ok=True)
    check_same_setup(work, {"splat_run": splat_run, "iteration": iteration, "splat_bytes": ply.stat().st_size,
                            "k": k_values, "seed": seed, "n_views": len(views.paths), "n_test": n})

    missing = [i for i in range(n if limit is None else min(limit, n)) if not (work / f"{i}.npz").is_file()]
    if missing:
        print(f"{cls}: {len(missing)} images to do at iteration {iteration}, k = {k_values}")
        refine = engine.refiner(ply, views.fov_x)
        start = time.perf_counter()
        for count, i in enumerate(missing, 1):
            _run_image(i, mad / cls / rows[i]["image_path"], coarse[i], refine, engine, k_values, seed, work, names, cls)
            if count in (5, len(missing)) or count % 25 == 0:
                per_image = (time.perf_counter() - start) / count
                print(f"  {count}/{len(missing)}  {per_image:.1f} s/image, "
                      f"{per_image * (len(missing) - count) / 60:.0f} min left", flush=True)
    if limit is not None and limit < n:
        print(f"{cls}: stopped after {limit} images (--limit); the full run will start from there")
        return names

    _assemble(work, n, rows, names, cls, splat_run, iteration, seed, coarse, coarse_ms, len(views.paths))
    shutil.rmtree(work)     # everything in it is now in the run folders
    return names


def _run_image(i, image_path, c2w_coarse, refine, engine, k_values, seed, work, names, cls):
    snapshots = refine(io.load_image(image_path, RENDER_SIZE), c2w_coarse, k_values, seed * 100_000 + i)
    test = io.load_image(image_path, io.EVAL_SIZE)
    c2w, maps, score_ms = [], [], []
    for snap in snapshots:
        start = time.perf_counter()
        # the map comes from the reference as it is saved, the one every other method will use
        ref = _resize(snap.render, io.STORE_SIZE)
        maps.append(engine.score(test, _resize(ref, io.EVAL_SIZE)))
        score_ms.append(1000 * (time.perf_counter() - start))
        c2w.append(poses.splatpose_to_c2w(c2w_coarse, snap.R, snap.T))
        io.save_image(paths.run_dir(names[snap.k], cls) / "refs" / f"{i:06d}.png", ref)
    # written last: this file marks the image as done
    _atomic(work / f"{i}.npz", lambda p: np.savez_compressed(
        p, c2w=np.stack(c2w), maps=np.stack(maps).astype(np.float32), refine_ms=[s.ms for s in snapshots],
        score_ms=score_ms))


def _assemble(work, n, rows, names, cls, splat_run, iteration, seed, coarse, coarse_ms, n_views):
    parts = [np.load(work / f"{i}.npz") for i in range(n)]
    try:
        c2w, maps, refine_ms, score_ms = (np.stack([p[key] for p in parts])
                                          for key in ("c2w", "maps", "refine_ms", "score_ms"))
    finally:
        for p in parts:
            p.close()
    by_k = {f"k{k}": c2w[:, j] for j, k in enumerate(names)}
    for j, (k, name) in enumerate(names.items()):
        out = paths.run_dir(name, cls)
        raw = maps[:, j].astype(np.float16)     # the format of io.save_maps: fail here if it overflows
        check_maps(raw, rows, f"{name}/{cls}")
        io.save_maps(out / "anomaly_maps.npy", raw)
        np.save(out / "coarse_poses.npy", coarse)
        np.save(out / "est_poses.npy", c2w[:, j])
        np.savez(out / "est_poses_k.npz", **by_k)
        (out / "times.json").write_text(json.dumps({
            "coarse_ms": [None if np.isnan(x) else x for x in coarse_ms.tolist()],
            "refinement_ms": refine_ms[:, j].tolist(),
            "scoring_ms": score_ms[:, j].tolist()}), encoding="utf-8")
        io.write_meta(out, run=name, cls=cls, splat_run=splat_run, iteration=iteration, k=k, n_views=n_views,
                      seed=seed, n_test=n, splat=paths.splat_ply(splat_run, cls, iteration).relative_to(
                          paths.root()).as_posix())
        print(f"{cls}: written runs/{name}/{cls}")


# ------------------------------------------------------------------ CLI ----

def add_common_args(p):
    p.add_argument("--classes", nargs="+", default=list(paths.CLASSES), choices=paths.CLASSES)
    p.add_argument("--splat_run", default="default_s0", help="folder in splats/, e.g. default_s0 or views42_s0")
    p.add_argument("--run", default=None, help="base name of the outputs in runs/ (default: same as --splat_run)")
    p.add_argument("--coarse_from", default=None, help="run whose coarse_poses.npy is reused, instead of LoFTR")
    p.add_argument("--mad_path", default=None, help="MAD-Sim folder (default: SPLATPOSE_ROOT/data/MAD-Sim); "
                                                    "a local copy is much faster than the Drive")
    p.add_argument("--limit", type=int, default=None, help="only the first images, to measure the time")
    p.add_argument("--overwrite", action="store_true", help="discard earlier results and start again (not the LoFTR poses); "
                                                             "if interrupted, resume WITHOUT this option")
    p.add_argument("--batch_size", type=int, default=8, help="training views per LoFTR batch")


def main(argv=None):
    p = argparse.ArgumentParser(description="SplatPose on the MAD-Sim test set, saving the shared artifacts")
    add_common_args(p)
    p.add_argument("--iteration", type=int, default=DEFAULT_ITERATION, help="iteration of the saved splat")
    p.add_argument("--k", type=int, nargs="+", default=[DEFAULT_K], help="pose refinement steps, one run each")
    p.add_argument("--train_path", default=None, help="training views if not those of MAD-Sim, "
                                                      "e.g. .../MAD-Sim_Subsets/0.2_0/ano")
    args = p.parse_args(argv)
    engine = Engine(args.batch_size)
    for cls in args.classes:
        run_class(cls, args.splat_run, args.iteration, args.k, args.mad_path, args.train_path, engine=engine,
                  limit=args.limit, overwrite=args.overwrite, run=args.run, coarse_from=args.coarse_from)


if __name__ == "__main__":
    main()
