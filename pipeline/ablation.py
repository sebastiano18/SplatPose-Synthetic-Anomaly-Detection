"""Task B3: ablation on the 3DGS iterations and on the pose refinement steps.

    pose_steps: k = 25, 100, 175, 300 with the 30k splat  (one refinement of 300 steps)
    gs_iters:   splats at 3k, 7k, 15k, 30k with k = 175   (checkpoints of one training)

Everything is resumable: launch the same command again after a disconnection.
The metrics go to results/p1/ablation.csv, read by `analysis.tables table1`.

Example (Colab, SPLATPOSE_ROOT set):
    python -m pipeline.ablation --classes 02Unicorn --mad_path /content/MAD-Sim
"""
import argparse
from pathlib import Path

from analysis import metrics
from common import paths
from pipeline.run_splatpose import DEFAULT_ITERATION, DEFAULT_K, Engine, add_common_args, run_class, run_name, split_run

GS_ITERS = (3000, 7000, 15000, 30000)
POSE_STEPS = (25, 100, 175, 300)


def jobs(only=None):
    """[(iteration, k_values)]; the default (30k, 175) is always computed, both ablations need it."""
    out = [(DEFAULT_ITERATION, (DEFAULT_K,) if only == "gs_iters" else POSE_STEPS)]
    if only != "pose_steps":
        out += [(it, (DEFAULT_K,)) for it in reversed(GS_ITERS) if it != DEFAULT_ITERATION]
    return out


def missing_splats(classes, splat_run, only=None):
    """Splats needed by the ablation and not there, so that it fails before hours of GPU."""
    return [str(paths.splat_ply(splat_run, cls, it)) for cls in classes for it, _ in jobs(only)
            if not paths.splat_ply(splat_run, cls, it).is_file()]


def settings(run, only=None):
    """[(setting, value, run name)] of the rows of the ablation table."""
    out = []
    if only != "gs_iters":
        out += [("pose_steps", k, run_name(run, k=k)) for k in POSE_STEPS]
    if only != "pose_steps":
        out += [("gs_iters", it, run_name(run, iteration=it)) for it in GS_ITERS]
    return out


def evaluate(cls, run, out_csv, mad_path=None, only=None, index_dir=metrics.INDEX_DIR, with_aupro=True):
    mad = Path(mad_path) if mad_path else paths.mad_dir()
    seed = split_run(run)[1]
    done = {}       # the default run is in both ablations: evaluate it once
    for setting, value, name in settings(run, only):
        if name not in done:
            done[name] = metrics.evaluate_maps(paths.run_dir(name, cls) / "anomaly_maps.npy", mad, cls, index_dir,
                                               with_aupro=with_aupro)
        metrics.save_results(out_csv, cls, setting, value, seed, done[name])
        print(f"{setting:<10} {value:>6}  {metrics.format_metrics(cls, done[name])}")


def main(argv=None):
    p = argparse.ArgumentParser(description="B3: ablation on 3DGS iterations and pose refinement steps")
    add_common_args(p)
    p.add_argument("--only", choices=["gs_iters", "pose_steps"], default=None)
    p.add_argument("--out", default="results/p1/ablation.csv")
    p.add_argument("--no_aupro", action="store_true", help="skip AUPRO (the slowest metric)")
    args = p.parse_args(argv)
    run = args.run or args.splat_run
    missing = missing_splats(args.classes, args.splat_run, args.only)
    if missing:
        p.error("splats not found (without the 3k/7k/15k ones use --only pose_steps):\n  " + "\n  ".join(missing))
    engine = Engine(args.batch_size)
    for cls in args.classes:
        for iteration, k_values in jobs(args.only):
            run_class(cls, args.splat_run, iteration, k_values, args.mad_path, engine=engine, limit=args.limit,
                      overwrite=args.overwrite, run=run, coarse_from=args.coarse_from)
        if args.limit is None:
            evaluate(cls, run, args.out, args.mad_path, args.only, with_aupro=not args.no_aupro)


if __name__ == "__main__":
    main()
