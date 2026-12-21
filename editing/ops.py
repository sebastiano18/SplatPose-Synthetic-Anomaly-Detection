"""Reproducible, local 3D Gaussian edits for synthetic MAD defects.

The functions operate directly on the project's GaussianModel and keep all
random choices and changed values in a JSON-serializable edit record.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

SH0 = 0.28209479


def _surface_normals(points: np.ndarray, neighbors: int = 16) -> np.ndarray:
    """Estimate local PCA normals and orient them away from the point-cloud center."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        raise ValueError("At least three Gaussian centers are needed to estimate normals")
    k = min(max(3, int(neighbors)), len(points))
    _, near = cKDTree(points).query(points, k=k)
    center = points.mean(axis=0)
    normals = np.empty_like(points)
    for i, ids in enumerate(near):
        local = points[np.atleast_1d(ids)]
        cov = np.cov((local - local.mean(axis=0)).T)
        normal = np.linalg.eigh(cov)[1][:, 0]
        if np.dot(normal, points[i] - center) < 0:
            normal = -normal
        normals[i] = normal / max(np.linalg.norm(normal), 1e-12)
    return normals


def select_local_group(model, rng: np.random.Generator, count: int, neighbors: int = 16,
                       eligible_mask: np.ndarray | None = None):
    """Choose a reproducible surface seed and its nearest Gaussian centers."""
    xyz = model.get_xyz.detach().cpu().numpy()
    if not len(xyz):
        raise ValueError("Cannot edit an empty GaussianModel")
    count = min(max(1, int(count)), len(xyz))
    # Prefer visible, non-transparent splats for a defect on the rendered surface.
    opacity = model.get_opacity.detach().reshape(-1).cpu().numpy()
    candidates = np.flatnonzero(opacity > 1e-4)
    if eligible_mask is not None:
        eligible_mask = np.asarray(eligible_mask, dtype=bool)
        if eligible_mask.shape != (len(xyz),):
            raise ValueError("eligible_mask must have one entry per Gaussian")
        candidates = candidates[eligible_mask[candidates]]
    if not len(candidates):
        candidates = np.arange(len(xyz))
    seed_idx = int(rng.choice(candidates))
    count = min(count, len(candidates))
    dists, indices = cKDTree(xyz[candidates]).query(xyz[seed_idx], k=count)
    indices = candidates[np.atleast_1d(indices)]
    selected = np.atleast_1d(indices).astype(np.int64)
    return selected, seed_idx, float(np.max(np.atleast_1d(dists)))


def _edit_record(kind, seed, indices, seed_idx, params):
    return {"schema_version": 1, "defect_type": kind, "seed": int(seed),
            "gaussian_indices": [int(i) for i in indices], "seed_index": int(seed_idx),
            "parameters": params}


def apply_edit(model, defect_type: str, seed: int, *, count: int | None = None,
               neighbors: int = 16, color: tuple[float, float, float] | None = None,
               color_jitter: float = 0.25, burr_height: float = 0.03,
               scale_factor: float = 0.65, missing_fraction: float = 0.008) -> dict:
    """Apply Stains, Missing or Burrs in-place and return the reconstruction record.

    Colors are RGB in [0,1]. For Burrs, cloned splats are added in surface-normal
    direction; the record includes the new Gaussian parameters for exact replay.
    """
    if defect_type not in {"Stains", "Missing", "Burrs"}:
        raise ValueError(f"Unsupported defect_type {defect_type!r}")
    rng = np.random.default_rng(seed)
    total = int(model.get_xyz.shape[0])
    # Keep the original Missing default for reproducibility; v2 generation
    # opts into a larger object-scale patch with ``missing_fraction``.
    fractions = {"Stains": 0.002, "Missing": missing_fraction, "Burrs": 0.008}
    default_count = max(4, round(total * fractions[defect_type]))
    group_count = count if count is not None else default_count
    eligible = None
    if defect_type == "Burrs":
        source_opacity = model.get_opacity.detach().reshape(-1).cpu().numpy()
        eligible = source_opacity > 0.5
        if not np.any(eligible):
            raise ValueError("Burrs needs at least one source Gaussian with opacity > 0.5")
    selected, seed_idx, radius = select_local_group(
        model, rng, group_count, neighbors, eligible_mask=eligible)
    ids = torch.as_tensor(selected, dtype=torch.long, device=model.get_xyz.device)
    record = _edit_record(defect_type, seed, selected, seed_idx, {"radius": radius, "neighbors": neighbors})
    with torch.no_grad():
        if defect_type == "Stains":
            before = model._features_dc[ids, 0, :].detach().cpu().tolist()
            if color is None:
                color = tuple(float(x) for x in rng.uniform(0.05, 0.95, size=3))
            target = np.clip(np.asarray(color, np.float32), 0, 1)
            jitter = rng.normal(0, color_jitter, (len(selected), 3)).astype(np.float32)
            sh = np.clip((target[None, :] + jitter - 0.5) / SH0, -1.75, 1.75)
            model._features_dc[ids, 0, :] = torch.as_tensor(sh, device=ids.device)
            record["parameters"].update(color=target.tolist(), color_jitter=float(color_jitter),
                                        original_f_dc=before,
                                        edited_f_dc=model._features_dc[ids, 0, :].cpu().tolist())
        elif defect_type == "Missing":
            original = model._opacity[ids].detach().cpu().tolist()
            model._opacity[ids] = -20.0
            record["parameters"].update(original_opacity_logits=original, opacity_logit=-20.0)
        else:
            xyz = model.get_xyz.detach().cpu().numpy()
            normals = _surface_normals(xyz, neighbors)[selected]
            scales = model.get_scaling[ids]
            local_size = torch.exp(model._scaling[ids]).median().item()
            height = float(burr_height if burr_height > 0 else local_size * 1.5)
            offsets = torch.as_tensor(normals * height, dtype=model._xyz.dtype, device=ids.device)
            new_xyz = model._xyz.detach()[ids] + offsets
            # A spiky, opaque copy of nearby surface splats reads as a raised burr.
            new_scaling = model._scaling.detach()[ids] + float(np.log(max(scale_factor, 1e-3)))
            new_rotation = torch.nn.functional.normalize(model._rotation.detach()[ids], dim=-1)
            new_opacity = model._opacity.detach()[ids].clone()
            new_dc = model._features_dc.detach()[ids].clone()
            new_rest = model._features_rest.detach()[ids].clone()
            model._xyz = torch.nn.Parameter(torch.cat((model._xyz.detach(), new_xyz)))
            model._features_dc = torch.nn.Parameter(torch.cat((model._features_dc.detach(), new_dc)))
            model._features_rest = torch.nn.Parameter(torch.cat((model._features_rest.detach(), new_rest)))
            model._scaling = torch.nn.Parameter(torch.cat((model._scaling.detach(), new_scaling)))
            model._rotation = torch.nn.Parameter(torch.cat((model._rotation.detach(), new_rotation)))
            model._opacity = torch.nn.Parameter(torch.cat((model._opacity.detach(), new_opacity)))
            added = list(range(total, total + len(selected)))
            record["gaussian_indices"] = [int(i) for i in added]
            record["source_indices"] = [int(i) for i in selected]
            record["parameters"].update(height=height, scale_factor=float(scale_factor),
                                        new_xyz=new_xyz.cpu().tolist(),
                                        new_scaling=new_scaling.cpu().tolist(),
                                        new_rotation=new_rotation.cpu().tolist(),
                                        new_opacity_logits=new_opacity.cpu().tolist(),
                                        source_opacity=model.get_opacity.detach()[ids].cpu().reshape(-1).tolist(),
                                        new_f_dc=new_dc[:, 0, :].cpu().tolist())
    return record


def mask_colors(model, edit_record: dict) -> torch.Tensor:
    """Return override colors (edited Gaussian=white, other=black)."""
    colors = torch.zeros((model.get_xyz.shape[0], 3), dtype=model.get_xyz.dtype, device=model.get_xyz.device)
    ids = torch.as_tensor(edit_record["gaussian_indices"], dtype=torch.long, device=colors.device)
    colors[ids] = 1.0
    return colors


def save_edit(path, edit_record: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(edit_record, indent=2), encoding="utf-8")
