"""Anomaly maps of a trained head on the real MAD-Sim test set, and their evaluation.

Maps are saved raw (sigmoid probabilities, no filter, no normalization) in
``detector/<experiment>/<class>/anomaly_maps.npy`` and evaluated with
``common.eval.evaluate``, exactly like the SplatPose maps (contract §5 and §7).
"""
import json
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from common import eval as ceval
from common import io, paths
from detector.data import MADTestDataset
from detector.train import load_model, predict

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "p3"


def _jsonable(metrics):
    return json.loads(json.dumps(metrics, default=float))


def evaluate_maps(raw_maps, test_ds: MADTestDataset, with_aupro=True):
    return ceval.evaluate(raw_maps, test_ds.masks, test_ds.defect_types, with_aupro=with_aupro)


def record(csv_name, cls, setting, value, seed, metrics):
    """One row for the overall metrics, one per real defect type (setting@type)."""
    path = RESULTS / csv_name
    ceval.append_results(path, cls, setting, value, seed, metrics)
    for t, m in metrics.get("per_type", {}).items():
        ceval.append_results(path, cls, f"{setting}@{t}", value, seed, m)


def run_test(exp_dir, cls, run, device=None, test_ds=None, batch_size=16, num_workers=2,
             with_aupro=True, overwrite=False):
    """Maps + metrics of the head in exp_dir on the test set of cls (refs from runs/<run>)."""
    exp_dir = Path(exp_dir)
    out = exp_dir / cls
    metrics_path = out / "metrics.json"
    if metrics_path.is_file() and not overwrite:
        return json.loads(metrics_path.read_text())
    model, cfg = load_model(exp_dir, device)
    if test_ds is None:
        test_ds = MADTestDataset(cls, run, need_ref=cfg.mode == "two")
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    maps, _, _, ids = predict(model, loader, next(model.parameters()).device, cfg.amp)
    assert ids == [r["id"] for r in test_ds.rows], "maps must stay aligned with test_index.csv"
    io.save_maps(out / "anomaly_maps.npy", maps)
    metrics = _jsonable(evaluate_maps(maps, test_ds, with_aupro))
    metrics["run"] = run
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return metrics


def evaluate_splatpose(run, cls, test_ds=None, with_aupro=True):
    """The fixed rule of SplatPose on the same test set, with the same evaluation."""
    raw = io.load_maps(paths.run_dir(run, cls) / "anomaly_maps.npy")
    test_ds = test_ds or MADTestDataset(cls, need_ref=False)
    if len(raw) != len(test_ds):
        raise ValueError(f"{run}/{cls}: {len(raw)} maps but {len(test_ds)} test images")
    return _jsonable(evaluate_maps(raw, test_ds, with_aupro))


def print_metrics(name, m):
    per = "  ".join(f"{t}: {v['image_auroc']*100:.1f}/{v['pixel_auroc']*100:.1f}"
                    for t, v in m.get("per_type", {}).items())
    aupro = f" AUPRO {m['aupro']*100:.1f}" if m.get("aupro") is not None else ""
    print(f"{name:<40} img {m['image_auroc']*100:5.1f}  pix {m['pixel_auroc']*100:5.1f}{aupro}   [{per}]")


def load_detector_maps(experiment, cls) -> np.ndarray:
    return io.load_maps(paths.detector_dir(experiment) / cls / "anomaly_maps.npy")
