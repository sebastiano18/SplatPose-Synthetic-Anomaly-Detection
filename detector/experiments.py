"""Experiments of Part 3 (ROADMAP §5). Each one is resumable and skips what is done.

    python -m detector.experiments splatpose                      # SplatPose row of Table 2 only
    python -m detector.experiments tab2 --dataset synth_v1
    python -m detector.experiments twod                           # 2D placeholder defects (D1)
    python -m detector.experiments q1   --dataset synth_v1
    python -m detector.experiments q2   --dataset synth_v1
    python -m detector.experiments q3   --dataset synth_v1
    python -m detector.experiments q4   --dataset synth_v1
    python -m detector.experiments localaug --dataset synth_v1 --modes two

``--run`` picks the SplatPose run giving the test references of each class: ``auto``
(default: the only ``runs/*/<class>`` holding ``refs/``), one run name for every class,
or a per-class map ``02Unicorn=a1_02unicorn_...,03Mallard=a1_03mallard_...``.
``--dataset`` likewise takes one synthetic dataset for every class or a per-class map
``02Unicorn=synth_unicorn_v3,03Mallard=synth_mallard_v3,...``.

Every trained head lives in ``$SPLATPOSE_ROOT/detector/<experiment>/`` (checkpoint,
history, meta.json, and one ``<class>/anomaly_maps.npy`` per evaluated class); every
metric goes to ``results/p3/<table>.csv`` with one row per real defect type as well.

| CSV                  | setting                 | value                      |
|----------------------|-------------------------|----------------------------|
| tab2.csv             | splatpose, single, two, single_2d, two_2d | dataset / run |
| q1_types.csv         | single / two            | only_Stains, ..., all      |
| q2_leave_one_out.csv | single / two            | without_Stains, ..., all   |
| q3_size.csv          | single / two            | number of training views   |
| q4_cross_object.csv  | single / two            | train=<class> or train=others (class = test class) |
| ablation_local_aug.csv | two                   | base (the Tab. 2 head) / local_aug |
"""
import argparse
import csv
import sys
from dataclasses import replace

from common import paths
from detector import infer
from detector.data import (EDIT_TYPES, MADTestDataset, Placeholder2DDataset, SyntheticDataset,
                           split_train_images, train_image_paths)
from detector.train import TrainConfig, fit

MODES = ("single", "two")


def _done(exp_dir):
    return (exp_dir / "done.json").is_file()


def _already_recorded(csv_name, cls, setting, value, seed):
    path = infer.RESULTS / csv_name
    if not path.is_file():
        return False
    with open(path, newline="", encoding="utf-8") as f:
        return any(r["class"] == cls and r["setting"] == setting and r["value"] == str(value)
                   and r["seed"] == str(seed) for r in csv.DictReader(f))


def record_once(csv_name, cls, setting, value, seed, metrics):
    if not _already_recorded(csv_name, cls, setting, value, seed):
        infer.record(csv_name, cls, setting, value, seed, metrics)
    infer.print_metrics(f"{cls} {setting} {value}", metrics)


# ---------------------------------------------------------------- training ----

def train_synthetic(name, cfg: TrainConfig, dataset, train_classes, edit_types=EDIT_TYPES,
                    max_views=None, aug=None):
    """Train a head on synthetic/<dataset>/<train_classes>, select it on their validation split.

    dataset: one name for every class, or {class: name}.
    """
    exp_dir = paths.detector_dir(name)
    if _done(exp_dir):
        return exp_dir
    aug = aug or {}
    if isinstance(dataset, dict):
        dataset = {c: dataset[c] for c in train_classes}
    roots = [paths.synth_dir(dataset[c] if isinstance(dataset, dict) else dataset, c) for c in train_classes]
    two = cfg.mode == "two"
    train_ds = SyntheticDataset(roots, "train", edit_types, max_views, need_ref=two, train_aug=True,
                                seed=cfg.seed, **aug)
    # Validation: the same defect types as training (held-out types are never looked at).
    val_ds = SyntheticDataset(roots, "validation", edit_types, None, need_ref=two, train_aug=False,
                              clean_pairs="extra", seed=cfg.seed)
    data = {"source": "synthetic", "dataset": dataset, "classes": list(train_classes),
            "edit_types": list(edit_types), "max_views": max_views, "n_train_views": len(train_ds.rows),
            "aug": aug}
    fit(replace(cfg, data=data), train_ds, val_ds, exp_dir)
    return exp_dir


def train_placeholder(name, cfg: TrainConfig, train_classes, n_train=3000, n_val=600):
    """Train on 2D pasted defects on the MAD training images (task D1)."""
    exp_dir = paths.detector_dir(name)
    if _done(exp_dir):
        return exp_dir
    tr, va = [], []
    for c in train_classes:
        a, b = split_train_images(train_image_paths(c), 0.2, cfg.seed)
        tr += a
        va += b
    two = cfg.mode == "two"
    train_ds = Placeholder2DDataset(tr, n_train, need_ref=two, train_aug=True, seed=cfg.seed)
    val_ds = Placeholder2DDataset(va, n_val, need_ref=two, train_aug=False, seed=cfg.seed + 1)
    data = {"source": "placeholder2d", "classes": list(train_classes), "n_train": n_train, "n_val": n_val}
    fit(replace(cfg, data=data), train_ds, val_ds, exp_dir)
    return exp_dir


def resolve_runs(spec, classes):
    """{class: run} from --run: "auto", one run name, or "cls=run,cls=run"."""
    if "=" in spec:
        runs = dict(item.split("=", 1) for item in spec.split(",") if item)
        missing = [c for c in classes if c not in runs]
        if missing:
            raise SystemExit(f"--run has no run for {missing}")
        return {c: runs[c] for c in classes}
    if spec != "auto":
        return {c: spec for c in classes}
    runs = {}
    for c in classes:
        found = sorted(d.parent.name for d in (paths.root() / "runs").glob(f"*/{c}") if (d / "refs").is_dir())
        if len(found) != 1:
            raise SystemExit(f"--run auto: {len(found)} runs with {c}/refs ({found}); "
                             f"give them explicitly, e.g. --run {c}=<run>,...")
        runs[c] = found[0]
    return runs


def resolve_datasets(spec, classes):
    """{class: synthetic dataset} from --dataset: one name, or "cls=name,cls=name"."""
    if "=" not in spec:
        return {c: spec for c in classes}
    names = dict(item.split("=", 1) for item in spec.split(",") if item)
    missing = [c for c in classes if c not in names]
    if missing:
        raise SystemExit(f"--dataset has no dataset for {missing}")
    return {c: names[c] for c in classes}


def dataset_label(names):
    """One name for a head trained on several classes (Q4, 3 -> 1), e.g. synth_v3 for
    synth_mallard_v3 + synth_owl_v3 + synth_cat_v3: the words shared at both ends."""
    names = sorted(set(names))
    if len(names) == 1:
        return names[0]
    words = [n.split("_") for n in names]
    head = []
    for parts in zip(*words):
        if len(set(parts)) > 1:
            break
        head.append(parts[0])
    tail = []
    for parts in zip(*(w[len(head):][::-1] for w in words)):
        if len(set(parts)) > 1:
            break
        tail.insert(0, parts[0])
    return "_".join(head + ["mix"] + tail)


def _test(exp_dir, cls, runs, mode, cache):
    key = (cls, mode == "two")
    if key not in cache:
        cache[key] = MADTestDataset(cls, runs[cls], need_ref=mode == "two")
    return infer.run_test(exp_dir, cls, runs[cls], test_ds=cache[key])


def _name(*parts):
    return "_".join(str(p) for p in parts if p not in (None, ""))


# ------------------------------------------------------------- experiments ----

def splatpose(args, cfg):
    """SplatPose row of Table 2 from the maps of A (needs no synthetic data)."""
    for cls in args.classes:
        sp = infer.evaluate_splatpose(args.runs[cls], cls)
        record_once("tab2.csv", cls, "splatpose", args.runs[cls], args.seed, sp)


def tab2(args, cfg):
    splatpose(args, cfg)
    cache = {}
    for cls in args.classes:
        ds = args.datasets[cls]
        for mode in args.modes:
            c = replace(cfg, mode=mode)
            exp = train_synthetic(_name(ds, mode, cls, f"s{args.seed}"), c, ds, [cls])
            record_once("tab2.csv", cls, mode, ds, args.seed, _test(exp, cls, args.runs, mode, cache))


def twod(args, cfg):
    cache = {}
    for cls in args.classes:
        for mode in args.modes:
            exp = train_placeholder(_name("2d", mode, cls, f"s{args.seed}"), replace(cfg, mode=mode), [cls],
                                    args.n_2d, max(200, args.n_2d // 5))
            record_once("tab2.csv", cls, f"{mode}_2d", "placeholder2d", args.seed,
                        _test(exp, cls, args.runs, mode, cache))


def q1(args, cfg):
    """Which synthetic defect types help? Train on one type only."""
    _by_types(args, cfg, "q1_types.csv", [(f"only_{t}", (t,)) for t in EDIT_TYPES])


def q2(args, cfg):
    """Defect types never seen in training: leave one type out."""
    _by_types(args, cfg, "q2_leave_one_out.csv",
              [(f"without_{t}", tuple(x for x in EDIT_TYPES if x != t)) for t in EDIT_TYPES])


def _by_types(args, cfg, csv_name, plans):
    cache = {}
    for cls in args.classes:
        ds = args.datasets[cls]
        for mode in args.modes:
            c = replace(cfg, mode=mode)
            for value, types in plans + [("all", EDIT_TYPES)]:
                suffix = "" if value == "all" else value
                exp = train_synthetic(_name(ds, mode, cls, suffix, f"s{args.seed}"), c,
                                      ds, [cls], edit_types=types)
                record_once(csv_name, cls, mode, value, args.seed, _test(exp, cls, args.runs, mode, cache))


def q3(args, cfg):
    """How many synthetic images are needed? Learning curve on the number of training views."""
    cache = {}
    for cls in args.classes:
        ds = args.datasets[cls]
        available = len(SyntheticDataset([paths.synth_dir(ds, cls)], "train", need_ref=False,
                                         clean_pairs="none").rows)
        for mode in args.modes:
            c = replace(cfg, mode=mode)
            for n in args.sizes:
                if n > available:
                    print(f"{cls}: only {available} training views, skipping N={n} "
                          f"(generate a bigger dataset with editing/generate_dataset.py)")
                    continue
                exp = train_synthetic(_name(ds, mode, cls, f"n{n}", f"s{args.seed}"), c,
                                      ds, [cls], max_views=n)
                record_once("q3_size.csv", cls, mode, n, args.seed, _test(exp, cls, args.runs, mode, cache))


def q4(args, cfg):
    """Does a head trained on one object work on another? 1 -> 1 matrix and 3 -> 1."""
    cache = {}
    for mode in args.modes:
        c = replace(cfg, mode=mode)
        for train_cls in args.classes:           # reuses the heads of Table 2
            ds = args.datasets[train_cls]
            exp = train_synthetic(_name(ds, mode, train_cls, f"s{args.seed}"), c, ds, [train_cls])
            for test_cls in args.classes:
                record_once("q4_cross_object.csv", test_cls, mode, f"train={train_cls}", args.seed,
                            _test(exp, test_cls, args.runs, mode, cache))
        for test_cls in args.classes:            # leave one object out
            others = [x for x in args.classes if x != test_cls]
            label = dataset_label(args.datasets[x] for x in others)
            exp = train_synthetic(_name(label, mode, f"without{test_cls}", f"s{args.seed}"), c,
                                  args.datasets, others)
            record_once("q4_cross_object.csv", test_cls, mode, "train=others", args.seed,
                        _test(exp, test_cls, args.runs, mode, cache))


def localaug(args, cfg):
    """Ablation of notebook section 10: the Tab. 2 head retrained with local_appearance() on
    the reference (probability 0.5, fixed before training). Tab. 2 itself does not change:
    the base rows reuse its heads (already trained, so they are only read)."""
    cache = {}
    for cls in args.classes:
        ds = args.datasets[cls]
        for mode in args.modes:
            c = replace(cfg, mode=mode)
            base = train_synthetic(_name(ds, mode, cls, f"s{args.seed}"), c, ds, [cls])
            record_once("ablation_local_aug.csv", cls, mode, "base", args.seed,
                        _test(base, cls, args.runs, mode, cache))
            exp = train_synthetic(_name(ds, mode, cls, "localaug", f"s{args.seed}"), c, ds, [cls],
                                  aug={"appearance_prob": LOCAL_AUG_PROB})
            record_once("ablation_local_aug.csv", cls, mode, "local_aug", args.seed,
                        _test(exp, cls, args.runs, mode, cache))


LOCAL_AUG_PROB = 0.5    # like ref_jitter and the blur of photometric()

EXPERIMENTS = {"splatpose": splatpose, "tab2": tab2, "twod": twod, "q1": q1, "q2": q2, "q3": q3, "q4": q4,
               "localaug": localaug}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", choices=sorted(EXPERIMENTS))
    p.add_argument("--dataset", default="synth_v1",
                   help='synthetic/<dataset> (with version): one name, or "cls=dataset,..."')
    p.add_argument("--run", default="auto",
                   help='SplatPose run(s) giving the test references: "auto", a name, or "cls=run,..."')
    p.add_argument("--classes", nargs="+", default=list(paths.CLASSES), choices=paths.CLASSES)
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    p.add_argument("--lr", type=float, default=TrainConfig.lr)
    p.add_argument("--backbone", default="effnet_b4")
    p.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    p.add_argument("--sizes", nargs="+", type=int, default=[100, 300, 1000, 3000], help="q3")
    p.add_argument("--n-2d", type=int, default=3000, help="twod: 2D training samples per epoch")
    args = p.parse_args(argv)
    args.runs = resolve_runs(args.run, args.classes)
    args.datasets = resolve_datasets(args.dataset, args.classes)
    print("SplatPose runs:", args.runs)
    print("Synthetic datasets:", args.datasets)
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, backbone=args.backbone,
                      num_workers=args.num_workers, seed=args.seed)
    EXPERIMENTS[args.experiment](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
