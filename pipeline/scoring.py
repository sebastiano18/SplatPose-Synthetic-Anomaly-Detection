"""SplatPose anomaly map: distance between the EfficientNet-B4 features of test image and render.

Same computation as train_and_render.py, without the Gaussian filter and the
min-max normalization: maps are saved raw (docs/DATA_CONTRACT.md §5).
"""
from pathlib import Path

import numpy as np
import torch

from common import io

REPO = Path(__file__).resolve().parents[1]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_backbone(device="cuda"):
    import yaml
    from easydict import EasyDict
    from utils_pose_est import ModelHelper, update_config
    with open(REPO / "PAD_utils" / "config_effnet.yaml", encoding="utf-8") as f:
        config = update_config(EasyDict(yaml.safe_load(f)))
    net = ModelHelper(config.net).eval()
    return net.cuda() if str(device).startswith("cuda") else net.cpu()


class FeatureScorer:
    def __init__(self, backbone, device="cuda"):
        self.backbone, self.device = backbone, device
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def _prepare(self, image):
        x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)).permute(2, 0, 1)[None]
        return (x.to(self.device) - self.mean) / self.std

    @torch.no_grad()
    def __call__(self, test_image, reference):
        """Test image and reference, (224, 224, 3) in [0, 1] -> raw anomaly map (224, 224) float32."""
        test, ref = self._prepare(test_image), self._prepare(reference)
        score = ((ref - test) ** 2).sum(1, keepdim=True)
        for f_ref, f_test in zip(self.backbone(ref), self.backbone(test)):
            distance = ((f_ref - f_test) ** 2).sum(1, keepdim=True)
            score = score + torch.nn.functional.interpolate(distance, size=io.EVAL_SIZE, mode="bilinear",
                                                            align_corners=False)
        return score[0, 0].float().cpu().numpy()
