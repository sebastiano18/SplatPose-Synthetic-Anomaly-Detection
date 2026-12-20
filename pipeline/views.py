"""Task B4: ablation on the number of training views: 42, 105, 210 (20, 50, 100 %).

For each class and each subset of data/MAD-Sim_Subsets:
    3DGS training on those views only   ->  splats/views42_s0/<class>
    coarse pose against those views     ->  refinement and maps in runs/views42_s0/<class>
The 210 views are the default run of B3 (runs/default_s0): it is only evaluated.

Everything is resumable: launch the same command again after a disconnection.
Finished runs are skipped, the images already done are kept; only a training
interrupted halfway (about 11 minutes on a T4) starts again.
The metrics go to results/p1/ablation.csv, read by `analysis.tables table1`.

Example (Colab, SPLATPOSE_ROOT set):
    python -m pipeline.views --status
    python -m pipeline.views --classes 02Unicorn
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from analysis import metrics
from common import io, paths, poses
from pipeline.coarse import RENDER_SIZE, _number, load_train_views
from pipeline.run_splatpose import DEFAULT_ITERATION, DEFAULT_K, OUTPUTS, Engine, _atomic, is_complete, run_class

SUBSETS = {42: "0.2_0", 105: "0.5_0"}       # number of views -> folder in MAD-Sim_Subsets
ALL_VIEWS = 210
SEED = 0
WRONG_POSE_DEG = 5.0


def name_of(n_views):
    """Run name of the contract: views42_s0, views105_s0; all the views are default_s0."""
    return f"default_s{SEED}" if n_views == ALL_VIEWS else f"views{n_views}_s{SEED}"


# ---------------------------------------------------- local copy of the data ----

def copy_folder(src, dst, threads=8):
    """Copy a folder of small files from the Drive. dst appears only when it is complete."""
    src, dst = Path(src), Path(dst)
    if dst.is_dir():
        return dst
    tmp = dst.with_name("tmp_" + dst.name)
    shutil.rmtree(tmp, ignore_errors=True)
    files = [f for f in src.rglob("*") if f.is_file()]
    if not files:
        raise FileNotFoundError(f"{src} is missing or empty")
    for folder in {f.parent for f in files}:
        (tmp / folder.relative_to(src)).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(lambda f: shutil.copyfile(f, tmp / f.relative_to(src)), files))
    os.replace(tmp, dst)
    return dst


def local_mad(cls, local, index_dir=metrics.INDEX_DIR):
    """MAD-Sim of one class in the runtime; returns the MAD-Sim folder. Files missing on the Drive stop it here."""
    dst = Path(local) / "data" / "MAD-Sim" / cls
    if not dst.is_dir():
        print(f"{cls}: copying MAD-Sim from the Drive", flush=True)
        copy_folder(paths.mad_dir() / cls, dst)
        wanted = {r[key] for r in metrics.load_test_index(cls, index_dir) for key in ("image_path", "mask_path") if r[key]}
        wanted |= {f"train/good/{i:03d}.png" for i in range(ALL_VIEWS)} | {"transforms.json"}
        missing = sorted(f for f in wanted if not (dst / f).is_file())
        if missing:
            shutil.rmtree(dst)
            raise FileNotFoundError(f"{paths.mad_dir() / cls}: {len(missing)} files missing, e.g. {missing[:3]}")
    return dst.parent


def local_subset(cls, n_views, local, mad):
    """(data for the 3DGS training, training views for LoFTR) of one subset, in the runtime.

    LoFTR gets the original MAD-Sim images of the chosen views, the same files as with all the views."""
    base = Path(local) / "subsets" / str(n_views)
    pose = copy_folder(paths.mad_subsets_dir() / SUBSETS[n_views] / "pose" / cls, base / "pose" / cls)
    chosen = json.loads((pose / "transforms_train.json").read_text(encoding="utf-8"))
    others = json.loads((pose / "transforms_test.json").read_text(encoding="utf-8"))
    numbers = sorted(_number(frame["file_path"]) for frame in chosen["frames"])
    missing = [f["file_path"] for f in chosen["frames"] + others["frames"] if not (pose / f"{f['file_path']}.png").is_file()]
    if len(set(numbers)) != n_views or missing:
        shutil.rmtree(pose)
        raise ValueError(f"subset {SUBSETS[n_views]} of {cls}: {len(set(numbers))} training views instead of {n_views}, "
                         f"{len(missing)} images missing {missing[:3]}")
    views = base / "views" / cls
    if not (views / "transforms.json").is_file():
        (views / "train" / "good").mkdir(parents=True, exist_ok=True)
        for i in numbers:
            shutil.copyfile(Path(mad) / cls / "train" / "good" / f"{i:03d}.png", views / "train" / "good" / f"{i:03d}.png")
        _atomic(views / "transforms.json", lambda p: p.write_text(json.dumps(chosen), encoding="utf-8"))
    return pose.parent, views.parent


# ---------------------------------------------------------------- training ----

def train_splat(cls, n_views, local, data):
    """Train in the runtime and copy the final splat to splats/<run>/<class>. Skipped if it is already there."""
    run = name_of(n_views)
    target = paths.splat_ply(run, cls)
    if target.is_file():
        print(f"{cls}: splat with {n_views} views already there")
        return
    local = Path(local).resolve()        # same layout as the shared folder, so it can stand for it in the training
    splat = local / "splats" / run / cls
    ply = target.relative_to(paths.splat_dir(run, cls))
    if not (splat / ply).is_file():
        for leftover in (splat, local / "runs" / run / cls):      # of an interrupted training
            shutil.rmtree(leftover, ignore_errors=True)
        print(f"{cls}: 3DGS training with {n_views} views", flush=True)
        if "torch" in sys.modules:      # leave the GPU memory to the training, which is another process
            sys.modules["torch"].cuda.empty_cache()
        subprocess.run([sys.executable, "train_and_render.py", "-c", cls, "-run_name", run, "-only_train",
                        "-seed", str(SEED), "-data_path", str(Path(data).resolve())],
                       cwd=metrics.REPO, check=True, env={**os.environ, "SPLATPOSE_ROOT": str(local)})
    # the .ply goes last: if it is on the Drive, the training is done
    for f in ("cfg_args", "cameras.json", "meta.json", ply):
        if (splat / f).is_file():
            _atomic(paths.splat_dir(run, cls) / f, lambda p, f=f: shutil.copyfile(splat / f, p))
    if not target.is_file():
        raise RuntimeError(f"{cls}: the training with {n_views} views did not produce {splat / ply}")


# ------------------------------------------------------------ one class ----

def run_views(cls, n_views, local, engine, limit=None, index_dir=metrics.INDEX_DIR):
    """Training, poses and maps of one class with one subset."""
    run = name_of(n_views)
    if is_complete(paths.run_dir(run, cls), len(metrics.load_test_index(cls, index_dir))):
        print(f"{cls}: {run} already done")
        return
    mad = local_mad(cls, local, index_dir)
    data, views = local_subset(cls, n_views, local, mad)
    train_splat(cls, n_views, local, data)
    run_class(cls, splat_run=run, mad_path=mad, train_path=views, engine=engine, limit=limit, index_dir=index_dir)


def run_metrics(cls, n_views, local, index_dir=metrics.INDEX_DIR):
    """Metrics of a finished run. They are kept next to its maps: a later session only reads them."""
    out = paths.run_dir(name_of(n_views), cls)
    if not (out / "metrics.json").is_file():
        m = metrics.evaluate_maps(out / "anomaly_maps.npy", local_mad(cls, local, index_dir), cls, index_dir)
        payload = {"run": name_of(n_views), "class": cls, "gauss_iters": DEFAULT_ITERATION, "k": DEFAULT_K, "seed": SEED,
                   "n_views": n_views, "metrics": m}
        _atomic(out / "metrics.json", lambda p: p.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8"))
    return json.loads((out / "metrics.json").read_text(encoding="utf-8"))["metrics"]


def pose_summary(cls, n_views):
    """(median angle between coarse and refined pose, images whose refined pose is not the one found with all the
    views), to tell apart a bad reconstruction and a bad pose."""
    out = paths.run_dir(name_of(n_views), cls)
    coarse, est = np.load(out / "coarse_poses.npy"), np.load(out / "est_poses.npy")
    best = np.load(paths.run_dir(name_of(ALL_VIEWS), cls) / "est_poses.npy")
    start = np.degrees([poses.rotation_error(a, b) for a, b in zip(coarse, est)])
    moved = np.degrees([poses.rotation_error(a, b) for a, b in zip(est, best)])
    return float(np.median(start)), int((moved > WRONG_POSE_DEG).sum())


def evaluate(cls, views, out_csv, local, index_dir=metrics.INDEX_DIR):
    for n_views in sorted(views):
        m = run_metrics(cls, n_views, local, index_dir)
        metrics.save_results(out_csv, cls, "views", n_views, SEED, m)
        angle, wrong = pose_summary(cls, n_views)
        print(f"views {n_views:>4}  {metrics.format_metrics(cls, m)}\n"
              f"            coarse pose {angle:.1f} deg from the refined one (median); refined pose more than "
              f"{WRONG_POSE_DEG:.0f} deg from the one with {ALL_VIEWS} views: {wrong} images", flush=True)


# ------------------------------------------------------ checks and status ----

def missing_inputs(classes, views):
    """What the ablation reads from the Drive and is not there: better to know before hours of GPU."""
    files = [paths.loftr_checkpoint()]
    for cls in classes:
        files.append(paths.mad_dir() / cls / "transforms.json")
        files += [paths.run_dir(name_of(ALL_VIEWS), cls) / f for f in OUTPUTS]
        files += [paths.mad_subsets_dir() / SUBSETS[n] / "pose" / cls / "transforms_train.json" for n in views if n in SUBSETS]
    return [str(f) for f in files if not f.is_file()]


def print_status(classes, views, index_dir=metrics.INDEX_DIR):
    for cls in classes:
        n = len(metrics.load_test_index(cls, index_dir))
        for n_views in sorted(views):
            run = name_of(n_views)
            if (paths.run_dir(run, cls) / "meta.json").is_file():
                state = "done"
            else:
                done = len(list((paths.run_dir("_work", run) / cls).glob("iter*/[0-9]*.npz")))
                splat = "splat ready" if paths.splat_ply(run, cls).is_file() else "to train"
                state = f"{splat}, {done}/{n} images"
            print(f"{cls:<10} {n_views:>4} views: {state}")


def check_matcher(cls, local, engine, n_images=20, index_dir=metrics.INDEX_DIR):
    """LoFTR of this repository against the coarse poses of the default run, which come from the original code:
    with the same 210 views it must choose the same one. Returns the fraction of equal choices."""
    mad = local_mad(cls, local, index_dir)
    rows = metrics.load_test_index(cls, index_dir)
    views = load_train_views(mad, cls)
    expected = np.load(paths.run_dir(name_of(ALL_VIEWS), cls) / "coarse_poses.npy")
    best = engine.matcher(views)
    chosen = np.unique(np.linspace(0, len(rows) - 1, n_images).astype(int))
    equal = 0
    for i in chosen:
        view, matches = best(io.load_image(mad / cls / rows[i]["image_path"], RENDER_SIZE))
        if np.allclose(views.c2w[view], expected[i], atol=1e-6):
            equal += 1
        else:
            angle = np.degrees(poses.rotation_error(views.c2w[view], expected[i]))
            print(f"  {rows[i]['id']}: another view, {angle:.1f} deg away, {matches} matches")
    print(f"{cls}: LoFTR chooses the same view as the default run for {equal} images out of {len(chosen)}")
    return equal / len(chosen)


# -------------------------------------------------------------------- CLI ----

def main(argv=None):
    p = argparse.ArgumentParser(description="B4: ablation on the number of training views")
    p.add_argument("--classes", nargs="+", default=list(paths.CLASSES), choices=paths.CLASSES)
    p.add_argument("--views", nargs="+", type=int, default=[*SUBSETS, ALL_VIEWS], choices=[*SUBSETS, ALL_VIEWS])
    p.add_argument("--local", default="/content/b4", help="folder of the runtime for the data and the training")
    p.add_argument("--out", default="results/p1/ablation.csv")
    p.add_argument("--limit", type=int, default=None, help="stop after the first images of the first run still to do")
    p.add_argument("--batch_size", type=int, default=8, help="training views per LoFTR batch")
    p.add_argument("--status", action="store_true", help="only say what is done")
    p.add_argument("--check_matcher", action="store_true", help="only compare LoFTR with the default run, on 20 images")
    args = p.parse_args(argv)
    if args.status:
        return print_status(args.classes, args.views)
    missing = missing_inputs(args.classes, args.views)
    if missing:
        p.error("not found on the Drive:\n  " + "\n  ".join(missing))

    engine = Engine(args.batch_size)
    if args.check_matcher:
        if check_matcher(args.classes[0], args.local, engine) < 0.8:
            sys.exit("LoFTR does not choose the same views: the runs with fewer views would not be comparable")
        return
    for cls in args.classes:
        for n_views in sorted(set(args.views) - {ALL_VIEWS}):
            done = (paths.run_dir(name_of(n_views), cls) / "meta.json").is_file()
            run_views(cls, n_views, args.local, engine, args.limit)
            if args.limit is not None and not done:
                return
        evaluate(cls, args.views, args.out, args.local)


if __name__ == "__main__":
    main()
