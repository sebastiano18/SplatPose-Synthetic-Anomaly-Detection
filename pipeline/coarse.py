"""Coarse pose with LoFTR: the training view with the most matches gives the pose.

Same rule as pose_retrieval_loftr() in utils_pose_est.py, but faster:
- the network is loaded once, not once per test image;
- the features of the training views are computed once per class;
- only the coarse matching runs: the fine level moves the matched points but
  never changes how many there are, and the number is all we use.
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common import io

RENDER_SIZE = 800   # MAD-Sim resolution, used by the pose refinement
COARSE_SIZE = 400   # resolution LoFTR works at


@dataclass
class TrainViews:
    paths: list         # image files
    c2w: np.ndarray     # (V, 4, 4) Blender camera-to-world, same order
    fov_x: float        # camera_angle_x, in radians


def _number(name):
    """'000.png', 'train_000.png' and './train/good/0.png' all give 0."""
    return int(re.findall(r"\d+", Path(name).stem)[-1])


def load_train_views(data_root, cls) -> TrainViews:
    """Training images and poses of a class, matched by the number in the file name.

    data_root is MAD-Sim, or MAD-Sim_Subsets/<subset>/ano for the views ablation."""
    class_dir = Path(data_root) / cls
    with open(class_dir / "transforms.json", encoding="utf-8") as f:
        meta = json.load(f)
    poses = {_number(fr["file_path"]): np.array(fr["transform_matrix"], dtype=np.float64) for fr in meta["frames"]}
    images = {_number(p.name): p for p in (class_dir / "train" / "good").iterdir() if p.suffix.lower() == ".png"}
    if not images or set(images) != set(poses):
        raise ValueError(f"{class_dir}: {len(images)} training images and {len(poses)} poses do not match")
    order = sorted(images)
    return TrainViews([images[i] for i in order], np.stack([poses[i] for i in order]), float(meta["camera_angle_x"]))


def to_gray(image, size=COARSE_SIZE):
    """(H, W, 3) float RGB -> (1, size, size) gray tensor, resized as in the original code."""
    import cv2
    import torch
    x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)).permute(2, 0, 1)[None]
    x = torch.nn.functional.interpolate(x, (size, size))[0].permute(1, 2, 0).numpy()
    return torch.from_numpy(cv2.cvtColor(x * 255, cv2.COLOR_RGB2GRAY))[None] / 255.0


def load_loftr(checkpoint, device="cuda"):
    from copy import deepcopy

    import torch
    from PAD_utils.loftr import LoFTR, default_cfg
    cfg = deepcopy(default_cfg)
    cfg["coarse"]["temp_bug_fix"] = True    # as in the original code, for indoor_ds_new.ckpt
    net = LoFTR(config=cfg)
    net.load_state_dict(torch.load(str(checkpoint), map_location="cpu")["state_dict"])
    return net.eval().to(device)


class CoarseMatcher:
    """Counts the LoFTR matches between a test image and every training view."""

    def __init__(self, loftr, train_grays, device="cuda", batch_size=8):
        import torch
        self.net, self.device, self.batch_size = loftr, device, batch_size
        with torch.no_grad():
            self.train = torch.cat([self._features(torch.stack(list(train_grays[i:i + batch_size])))
                                    for i in range(0, len(train_grays), batch_size)])
        self.image_hw = tuple(train_grays[0].shape[-2:])

    def _features(self, grays):
        """Backbone + positional encoding: (B, 1, H, W) -> (B, C, h, w)."""
        coarse, _ = self.net.backbone(grays.to(self.device))
        return self.net.pos_encoding(coarse)

    def count(self, gray):
        """Number of matches with each training view, (V,) int."""
        import torch
        with torch.no_grad():
            query = self._features(gray[None])
            hw = tuple(query.shape[-2:])
            query = query.flatten(2).transpose(1, 2)
            counts = []
            for i in range(0, len(self.train), self.batch_size):
                train = self.train[i:i + self.batch_size].flatten(2).transpose(1, 2)
                n = len(train)
                f0, f1 = self.net.loftr_coarse(query.expand(n, -1, -1), train)
                data = {"hw0_i": self.image_hw, "hw1_i": self.image_hw, "hw0_c": hw, "hw1_c": hw}
                self.net.coarse_matching(f0, f1, data)
                counts.append(torch.bincount(data["m_bids"], minlength=n).cpu())
        return torch.cat(counts).numpy()

    def best(self, gray):
        """(index of the best training view, number of matches); the first one wins a tie."""
        counts = self.count(gray)
        i = int(counts.argmax())
        return i, int(counts[i])


def build_matcher(views: TrainViews, checkpoint, device="cuda", batch_size=8) -> CoarseMatcher:
    grays = [to_gray(io.load_image(p, RENDER_SIZE)) for p in views.paths]
    return CoarseMatcher(load_loftr(checkpoint, device), grays, device, batch_size)
