"""Task B6: DINOv2 ViT-S/14 instead of EfficientNet-B4 under the learned head of Part 3.

Question of the assignment (extension 2): do the features of a ViT help the head transfer from
synthetic to real defects, and do they make it more robust to render and pose errors?

The heads are those of detector/ (single-stream and two-stream), with the same synthetic data,
loss, schedule and seed: only the frozen backbone changes. The EfficientNet-B4 heads are the
ones of task D3, read from the Drive and never modified; with --train-effnet a missing one is
trained here, in a folder of its own.

    train    the DINOv2 heads on the synthetic defects of each class
    eval     every head on the real MAD-Sim test set, refs of the official runs a1_*
                                                 -> results/ext/dinov2_head.csv
                                                    results/ext/dinov2_head_training.csv
    perturb  the two-stream heads with the controlled errors of B5 on the refs of default_s0
                                                 -> results/ext/dinov2_head_perturb.csv

Heads:  $SPLATPOSE_ROOT/detector/<dataset>_<mode>_<class>_<backbone>_s<seed>/
Maps:   $SPLATPOSE_ROOT/ext_dinov2/heads/<head>/<refs>/<class>/
Everything is resumable: a training restarts from its last epoch, a map set already there is
not computed again (unless the head has changed).

    python -m extensions.dinov2.head status
    python -m extensions.dinov2.head check --classes 02Unicorn     # a few steps: works? how long?
    python -m extensions.dinov2.head all --classes 02Unicorn       # train + eval + perturb
    python -m extensions.dinov2.head report
"""
import argparse
import copy
import csv
import hashlib
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from analysis import metrics
from common import io, paths
from detector import data as ddata
from detector import infer
from detector import train as dtrain
from extensions.dinov2 import run as b5
from extensions.dinov2.perturb import PERTURBATIONS, perturb
from extensions.dinov2.scorers import resize
from pipeline.run_splatpose import _atomic

CSV = {"head": b5.RESULTS / "dinov2_head.csv", "training": b5.RESULTS / "dinov2_head_training.csv",
       "perturb": b5.RESULTS / "dinov2_head_perturb.csv"}
MODES = ("single", "two")
EFFNET, DINO = "effnet_b4", "dinov2_392"        # DINO: same size and blocks as b5.ROBUST_DINO
BACKBONES = (EFFNET, DINO)

# Synthetic dataset of each class: the ones the D3 heads on the Drive were trained on (26 Dec 2026).
DATASETS = {"02Unicorn": "synth_unicorn_v3", "03Mallard": "synth_mallard_v3",
            "07Owl": "synth_owl_v3", "16Cat": "synth_cat_v3"}

# What must be equal for two heads to differ only in the backbone.
SAME_CONFIG = ("width", "hidden", "epochs", "batch_size", "lr", "weight_decay", "focal_gamma", "dice_weight",
               "patience", "seed")
SAME_DATA = ("source", "dataset", "classes", "edit_types", "max_views", "n_train_views", "aug")
TRAINING_FIELDS = ("class", "mode", "backbone", "dataset", "seed", "experiment", "trainable_parameters", "best_epoch",
                   "epochs_run", "val_image_auroc", "val_pixel_auroc", "val_pixel_ap")


def say(text):
    print(text, flush=True)


def resolve_datasets(spec, classes):
    """{class: dataset} from --dataset: "auto" (DATASETS), one name, or "cls=name,cls=name"."""
    if spec == "auto":
        return {c: DATASETS[c] for c in classes}
    if "=" not in spec:
        return {c: spec for c in classes}
    given = dict(item.split("=", 1) for item in spec.split(",") if item)
    missing = [c for c in classes if c not in given]
    if missing:
        raise SystemExit(f"--dataset has no dataset for {missing}")
    return {c: given[c] for c in classes}


# -------------------------------------------------------------- the heads ----

def head_names(dataset, mode, cls, backbone, seed):
    """Folders of detector/ where this head may be; the last one is where it is trained here."""
    own = f"{dataset}_{mode}_{cls}_{backbone}_s{seed}"
    return [f"{dataset}_{mode}_{cls}_s{seed}", own] if backbone == EFFNET else [own]


def count_views(dataset, cls):
    """{"train": n, "validation": n} of a synthetic dataset, from its index.csv."""
    index = paths.synth_dir(dataset, cls) / "index.csv"
    if not index.is_file():
        others = sorted(p.parent.parent.name for p in (paths.root() / "synthetic").glob(f"*/{cls}/index.csv"))
        raise FileNotFoundError(f"{index} not there; synthetic datasets of {cls} on the Drive: {others or 'none'}")
    rows = io.read_index(index)
    return {s: sum(r["split"] == s for r in rows) for s in ("train", "validation")}


def config(base, dataset, mode, cls, backbone, seed):
    """The training configuration of D3 (detector.experiments.train_synthetic), with another backbone."""
    data = {"source": "synthetic", "dataset": dataset, "classes": [cls], "edit_types": list(ddata.EDIT_TYPES),
            "max_views": None, "n_train_views": count_views(dataset, cls)["train"], "aug": {}}
    return replace(base, mode=mode, backbone=backbone, seed=seed, data=data)


def differences(saved, cfg):
    """What a saved configuration has different from cfg, apart from the backbone."""
    want = asdict(cfg)
    out = [f"{k} {saved.get(k)} instead of {want[k]}" for k in SAME_CONFIG if saved.get(k) != want[k]]
    data = saved.get("data", {})
    return out + [f"{k} {data.get(k)} instead of {want['data'][k]}" for k in SAME_DATA
                  if json.dumps(data.get(k)) != json.dumps(want["data"][k])]


def problem(exp_dir, cfg):
    """None if exp_dir holds a finished head trained like cfg, otherwise the reason it cannot be used."""
    if not (exp_dir / "done.json").is_file():
        return "training not finished" if (exp_dir / "last.pt").is_file() else "not trained"
    try:
        json.loads((exp_dir / "done.json").read_text())
        saved = torch.load(exp_dir / "checkpoint.pt", map_location="cpu", weights_only=False)["config"]
    except Exception as e:               # a file cut short by a disconnection: any error is possible
        return f"checkpoint not readable ({type(e).__name__})"
    diff = differences(saved, cfg)
    return f"trained differently: {'; '.join(diff)}" if diff else None


def find_head(cfg, cls):
    """(folder, None) of the usable head of this configuration, or (None, reason)."""
    reasons = []
    for name in head_names(cfg.data["dataset"], cfg.mode, cls, cfg.backbone, cfg.seed):
        why = problem(paths.detector_dir(name), cfg)
        if why is None:
            return paths.detector_dir(name), None
        reasons.append(f"{name}: {why}")
    return None, "; ".join(reasons)


# --------------------------------------------------------------- training ----

def set_aside(folder):
    """Rename a folder that cannot be used, so that nothing on the Drive is lost."""
    k = 1
    while folder.with_name(f"{folder.name}_old{k}").exists():
        k += 1
    folder.rename(folder.with_name(f"{folder.name}_old{k}"))
    say(f"{folder.name}: moved to {folder.name}_old{k}")


def prepare_folder(exp_dir, cfg):
    """Leave exp_dir so that detector.train.fit starts from zero or resumes a training of this very cfg."""
    if not exp_dir.is_dir() or not any(exp_dir.iterdir()):
        return
    if (exp_dir / "done.json").is_file():       # find_head has already refused it
        return set_aside(exp_dir)
    try:
        saved = json.loads((exp_dir / "meta.json").read_text(encoding="utf-8"))["config"]
        same = not differences(saved, cfg)
    except (OSError, ValueError, KeyError):
        same = False
    if not same:
        return set_aside(exp_dir)
    last = exp_dir / "last.pt"
    if last.is_file():
        try:
            torch.load(last, map_location="cpu", weights_only=False)["epoch"]
        except Exception as e:
            say(f"{exp_dir.name}: last.pt not readable ({type(e).__name__}), this head starts again")
            last.unlink()


def load_training_data(cfg):
    """Training and validation sets, built like detector.experiments.train_synthetic."""
    roots = [paths.synth_dir(cfg.data["dataset"], c) for c in cfg.data["classes"]]
    train_ds = ddata.SyntheticDataset(roots, "train", ddata.EDIT_TYPES, None, need_ref=True, train_aug=True,
                                      seed=cfg.seed)
    val_ds = ddata.SyntheticDataset(roots, "validation", ddata.EDIT_TYPES, None, need_ref=True, train_aug=False,
                                    clean_pairs="extra", seed=cfg.seed)
    return train_ds, val_ds


def for_mode(ds, mode):
    """The same images in RAM, with the reference only for the two-stream head."""
    ds = copy.copy(ds)
    ds.need_ref = mode == "two"
    return ds


def train(cls, dataset, base, args):
    """Train the missing heads of one class; the images are read once for all of them."""
    loaded = None
    for seed in args.seeds:
        for backbone in args.backbones:
            for mode in args.modes:
                cfg = config(base, dataset, mode, cls, backbone, seed)
                found, why = find_head(cfg, cls)
                if found:
                    say(f"{found.name}: already trained")
                    continue
                if backbone == EFFNET and not args.train_effnet:
                    say(f"EfficientNet head missing ({why}): task D3, or --train-effnet")
                    continue
                exp_dir = paths.detector_dir(head_names(dataset, mode, cls, backbone, seed)[-1])
                prepare_folder(exp_dir, cfg)
                loaded = loaded or load_training_data(cfg)
                dtrain.fit(cfg, for_mode(loaded[0], mode), for_mode(loaded[1], mode), exp_dir, log=say)


# ------------------------------------------------------------- evaluation ----

class TestData:
    """Real test set of one class in RAM, with the refs of one run and one error at a time."""

    def __init__(self, cls):
        self.cls, self._sets, self._refs, self._perturbed = cls, {}, {}, (None, None)

    def get(self, run, perturbation="none"):
        if run not in self._sets:
            self._sets[run] = ddata.MADTestDataset(self.cls, run, need_ref=True)
        ds = self._sets[run]
        if perturbation == "none":
            return ds
        key = (run, perturbation)
        if self._perturbed[0] != key:
            if run not in self._refs:              # the error goes on the refs at their own size, as in B5
                self._refs[run] = b5._load_all(b5.ref_paths(run, self.cls, len(ds)))
            changed = copy.copy(ds)
            changed.cache = [(image, ddata._to_u8(resize(perturb(ref, perturbation, i), io.EVAL_SIZE)), mask)
                             for i, ((image, _, mask), ref) in enumerate(zip(ds.cache, self._refs[run]))]
            self._perturbed = (key, changed)
        return self._perturbed[1]


def source_name(mode, run, perturbation="none"):
    """Folder of the maps: the single-stream head never sees the refs."""
    return "no_ref" if mode == "single" else b5.source_name(run, perturbation)


def head_metrics(exp_dir, mode, cls, run, test, perturbation="none", args=None):
    """Metrics of a head on the real test set, cached with the fingerprint of its checkpoint."""
    out = b5.ext_root() / "heads" / exp_dir.name / source_name(mode, run, perturbation) / cls
    fingerprint = hashlib.sha1((exp_dir / "checkpoint.pt").read_bytes()).hexdigest()
    cache = out / "metrics.json"
    if cache.is_file():
        stored = json.loads(cache.read_text(encoding="utf-8"))
        if stored.get("checkpoint") == fingerprint:
            return stored["metrics"]
    ds = for_mode(test.get(run, perturbation), mode)
    model, cfg = dtrain.load_model(exp_dir)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=args.num_workers if args else 0)
    maps, _, _, ids = dtrain.predict(model, loader, next(model.parameters()).device, cfg.amp)
    if ids != [r["id"] for r in ds.rows]:
        raise ValueError(f"{exp_dir.name}: maps not aligned with the test index of {cls}")
    metrics.check_maps(maps, ds.rows, exp_dir.name)
    m = json.loads(json.dumps(infer.evaluate_maps(maps, ds), default=float))
    io.write_meta(out, head=exp_dir.name, checkpoint=fingerprint, run=run if mode == "two" else None, cls=cls,
                  perturbation=perturbation, n=len(maps))
    _atomic(out / "anomaly_maps.npy", lambda p: io.save_maps(p, maps))
    _atomic(cache, lambda p: p.write_text(json.dumps({"checkpoint": fingerprint, "metrics": m}, indent=2),
                                          encoding="utf-8"))
    return m


def compare_with_d3(exp_dir, cls, run, m):
    """The metrics D3 saved for the same head must be the ones found here."""
    path = exp_dir / cls / "metrics.json"
    if not path.is_file():
        return
    theirs = json.loads(path.read_text())
    if theirs.get("run") not in (None, run):
        return
    gap = max(abs(theirs[k] - m[k]) for k in ("image_auroc", "pixel_auroc"))
    say(f"{exp_dir.name}: " + (f"same metrics as D3 (difference {100 * gap:.2f} points)" if gap < 2e-3 else
                               f"WARNING, {100 * gap:.1f} points from the metrics saved by D3 in {path}"))


def save_row(path, fields, row, keys):
    """Append a row to a CSV, replacing the one with the same keys."""
    row = {k: str(v) for k, v in row.items()}
    rows = [r for r in b5._rows(path) if any(r[k] != row[k] for k in keys)] + [row]

    def write(p):
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(fields))
            w.writeheader()
            w.writerows(rows)
    _atomic(path, write)


def heads(cls, dataset, base, args, modes):
    """(mode, backbone, seed, folder) of the usable heads; says which are missing."""
    out, missing = [], []
    for seed in args.seeds:
        for mode in modes:
            for backbone in args.backbones:
                found, why = find_head(config(base, dataset, mode, cls, backbone, seed), cls)
                if found:
                    out.append((mode, backbone, seed, found))
                else:
                    missing.append(f"{mode}/{backbone} s{seed}")
                    say(f"{cls} {mode}/{backbone}: SKIPPED, {why}")
    return out, missing


def evaluate(cls, dataset, base, args, test):
    found, missing = heads(cls, dataset, base, args, args.modes)
    for mode, backbone, seed, exp_dir in found:
        run = b5.MAIN_RUNS[cls]
        m = head_metrics(exp_dir, mode, cls, run, test, args=args)
        if exp_dir.name == head_names(dataset, mode, cls, EFFNET, seed)[0]:
            compare_with_d3(exp_dir, cls, run, m)
        setting = f"{mode}/{backbone}"
        metrics.save_results(CSV["head"], cls, setting, dataset, seed, m)
        done = json.loads((exp_dir / "done.json").read_text())
        meta = json.loads((exp_dir / "meta.json").read_text(encoding="utf-8"))
        best = done["best"]
        save_row(CSV["training"], TRAINING_FIELDS,
                 {"class": cls, "mode": mode, "backbone": backbone, "dataset": dataset, "seed": seed,
                  "experiment": exp_dir.name, "trainable_parameters": meta.get("trainable_parameters", ""),
                  "best_epoch": best["epoch"], "epochs_run": done["epochs_run"],
                  **{f"val_{k}": best.get(k, "") for k in ("image_auroc", "pixel_auroc", "pixel_ap")}},
                 ("class", "mode", "backbone", "dataset", "seed"))
        say(f"{setting:<20} s{seed}  {metrics.format_metrics(cls, m)}")
    return missing


def evaluate_perturbed(cls, dataset, base, args, test):
    if "two" not in args.modes:
        return []
    found, missing = heads(cls, dataset, base, args, ("two",))
    for p in PERTURBATIONS:
        for mode, backbone, seed, exp_dir in found:
            m = head_metrics(exp_dir, mode, cls, b5.PERTURB_RUN, test, p, args)
            metrics.save_results(CSV["perturb"], cls, f"{mode}/{backbone}", p, seed, m)
            say(f"{mode}/{backbone:<14} s{seed} {p:<7} {metrics.format_metrics(cls, m)}")
    return missing


# --------------------------------------------------------- status and check ----

def print_status(datasets, base, args):
    for cls, dataset in datasets.items():
        n_test = len(io.read_index(ddata.test_index_path(cls)))
        try:
            views = count_views(dataset, cls)
            say(f"{cls:<10} {dataset}: {views['train']} training views, {views['validation']} validation views")
        except FileNotFoundError as e:
            say(f"{cls:<10} MISSING: {e}")
            continue
        for run in (b5.MAIN_RUNS[cls], b5.PERTURB_RUN):
            try:
                b5.ref_paths(run, cls, n_test)
                say(f"{cls:<10} refs of {run}: ok")
            except FileNotFoundError as e:
                say(f"{cls:<10} MISSING: {e}")
        for seed in args.seeds:
            for backbone in args.backbones:
                for mode in args.modes:
                    found, why = find_head(config(base, dataset, mode, cls, backbone, seed), cls)
                    say(f"{cls:<10} head {mode}/{backbone} s{seed}: {'ready, ' + found.name if found else why}")


def check(cls, dataset, base, args, n_views=48, steps=24, warmup=4):
    """A few real training steps of every backbone: does it work, does it fit, how long will it take?"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    views = count_views(dataset, cls)
    small = ddata.SyntheticDataset([paths.synth_dir(dataset, cls)], "train", ddata.EDIT_TYPES, n_views, need_ref=True,
                                   train_aug=True, seed=0)
    ok = True
    for backbone in args.backbones:
        cfg = config(base, dataset, "two", cls, backbone, 0)
        torch.manual_seed(0)
        model = dtrain.build_model(cfg, device).train()
        opt = torch.optim.AdamW(model.head.parameters(), lr=cfg.lr)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
        before = [p.clone() for p in model.head.parameters()]
        samples = Subset(small, [i % len(small) for i in range(steps * cfg.batch_size)])
        losses, t0 = [], None
        for i, batch in enumerate(DataLoader(samples, batch_size=cfg.batch_size, num_workers=cfg.num_workers)):
            if i == min(warmup, steps - 1):
                t0 = time.time()
            with torch.autocast(device_type=device.type, enabled=cfg.amp and device.type == "cuda"):
                logits = model(batch["image"].to(device), batch["ref"].to(device))
            loss = dtrain.segmentation_loss(logits.float(), batch["mask"].to(device), cfg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        step = (time.time() - t0) / max(1, steps - min(warmup, steps - 1))
        frozen = all(p.grad is None and not p.requires_grad for p in model.backbone.parameters())
        moved = any(not torch.equal(a, b) for a, b in zip(before, model.head.parameters()))
        good = bool(np.isfinite(losses).all()) and frozen and moved
        ok &= good
        # an epoch: the training views, then the validation views with one clean pair each
        epoch = step * (views["train"] + 2 * views["validation"]) / cfg.batch_size / 60
        memory = f", {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device.type == "cuda" else ""
        say(f"{cls} two/{backbone}: loss {losses[0]:.3f} -> {losses[-1]:.3f} in {steps} steps, {step:.2f} s/step{memory}: "
            f"at most {epoch:.1f} min per epoch, {epoch * cfg.epochs:.0f} min per head {'ok' if good else 'FAILED'}")
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    return ok


# ----------------------------------------------------------------- report ----

def _num(rows, key):
    return [float(r[key]) for r in rows if r.get(key) not in (None, "")]


def report(datasets, args):
    """Means over the classes (and seeds); a method enters a mean only with all its classes."""
    classes = list(datasets)

    def rows_of(experiment):
        return [r for r in b5._rows(CSV[experiment]) if r["class"] in classes]

    def mean(rows, key):
        by_class = {c: _num([r for r in rows if r["class"] == c], key) for c in classes}
        return b5._mean([np.mean(v) for v in by_class.values()]) if all(by_class.values()) else "    –"

    head = [r for r in rows_of("head") if r["value"] == datasets[r["class"]]]
    fixed = [r for r in b5._rows(b5.CSV["main"]) if r["class"] in classes]
    methods = [("fixed rule / effnet", [r for r in fixed if r["setting"] == "effnet"]),
               ("fixed rule / dinov2", [r for r in fixed if r["setting"] == b5.ROBUST_DINO])]
    settings = [f"{m}/{b}" for m in MODES for b in args.backbones]
    methods += [(s, [r for r in head if r["setting"] == s]) for s in settings]
    print("real test set: image AUROC per class, then the means image / pixel AUROC / AUPRO")
    for name, rows in methods:
        cells = "".join(f"{c[2:]:>8} {b5._mean(_num([r for r in rows if r['class'] == c], 'image_auroc'))}" for c in classes)
        print(f"  {name:<20}{cells}   mean {mean(rows, 'image_auroc')} / {mean(rows, 'pixel_auroc')} / {mean(rows, 'aupro')}")

    training = [r for r in rows_of("training") if r["dataset"] == datasets[r["class"]]]
    print("\nsynthetic -> real: synthetic validation, real test, difference (mean of the classes)")
    for s in settings:
        val, test = [r for r in training if f"{r['mode']}/{r['backbone']}" == s], [r for r in head if r["setting"] == s]
        cells = []
        for key, label in (("image_auroc", "image"), ("pixel_auroc", "pixel")):
            a, b = mean(val, f"val_{key}"), mean(test, key)
            gap = "" if "–" in a + b else f" ({float(b) - float(a):+5.1f})"
            cells.append(f"{label} {a} -> {b}{gap}")
        print(f"  {s:<20} " + "   ".join(cells))

    per_type = [r for r in b5._rows(metrics.per_type_path(CSV["head"]))
                if r["class"] in classes and r["value"] == datasets[r["class"]]]
    print("\nreal test set, image AUROC per defect type (mean of the classes)")
    for s in settings:
        print(f"  {s:<20} " + "  ".join(
            f"{t} {mean([r for r in per_type if r['setting'] == s and r['defect_type'] == t], 'image_auroc')}"
            for t in io.DEFECT_TYPES[1:]))

    pert, fixed = rows_of("perturb"), [r for r in b5._rows(b5.CSV["perturb"]) if r["class"] in classes]
    print(f"\nerrors on the refs of {b5.PERTURB_RUN}: mean image AUROC")
    lines = [("fixed rule / effnet", fixed, "effnet"), ("fixed rule / dinov2", fixed, b5.ROBUST_DINO)]
    lines += [(f"two/{b}", pert, f"two/{b}") for b in args.backbones]
    for name, rows, s in lines:
        print(f"  {name:<20} " + "  ".join(
            f"{p}: {mean([r for r in rows if r['setting'] == s and r['value'] == p], 'image_auroc').strip()}"
            for p in PERTURBATIONS))


# -------------------------------------------------------------------- CLI ----

COMMANDS = ("status", "check", "train", "eval", "perturb", "all", "report")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=COMMANDS)
    p.add_argument("--classes", nargs="+", default=list(paths.CLASSES), choices=paths.CLASSES)
    p.add_argument("--dataset", default="auto", help='synthetic/<dataset>: "auto" (DATASETS), a name, or "cls=name,..."')
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--train-effnet", action="store_true", help="train here the EfficientNet heads missing from D3")
    p.add_argument("--epochs", type=int, default=dtrain.TrainConfig.epochs)
    p.add_argument("--batch-size", type=int, default=dtrain.TrainConfig.batch_size)
    p.add_argument("--num-workers", type=int, default=dtrain.TrainConfig.num_workers)
    args = p.parse_args(argv)
    datasets = resolve_datasets(args.dataset, args.classes)
    base = dtrain.TrainConfig(epochs=args.epochs, batch_size=args.batch_size, num_workers=args.num_workers)

    if args.command == "status":
        print_status(datasets, base, args)
        return 0
    if args.command == "report":
        report(datasets, args)
        return 0

    failed = []
    for cls, dataset in datasets.items():
        try:                                    # a class without data must not stop the others
            if args.command == "check":
                if not check(cls, dataset, base, args):
                    failed.append((cls, "check"))
                continue
            if args.command in ("train", "all"):
                train(cls, dataset, base, args)
            test, missing = TestData(cls), []
            if args.command in ("eval", "all"):
                missing += evaluate(cls, dataset, base, args, test)
            if args.command in ("perturb", "all"):
                missing += evaluate_perturbed(cls, dataset, base, args, test)
            failed += [(cls, m) for m in dict.fromkeys(missing)]
        except FileNotFoundError as e:
            say(f"{cls}: SKIPPED, {e}")
            failed.append((cls, args.command))
    if failed:
        say(f"=== not done: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
