"""The fixed comparison of SplatPose with two feature extractors (task B5).

    effnet   EfficientNet-B4 of SplatPose: pixel distance + 4 feature levels, at 224
             (pipeline.scoring.FeatureScorer, the code that made the saved maps)
    dinov2   DINOv2 ViT-S/14 from torch.hub: cosine distance of the patch tokens of
             some blocks, at `size` px (a multiple of 14), upsampled to 224

Both take the test image and the reference render as uint8 (H, W, 3) at any size and
return a raw anomaly map (224, 224) float32: no filter, no normalization (contract §5).
Every image goes to the input size of the scorer with PIL bilinear, like io.load_image.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import io

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DINO_HUB = "facebookresearch/dinov2"


def resize(u8, size):
    """uint8 (H, W, 3) -> float32 (size, size, 3) in [0, 1], PIL bilinear as io.load_image."""
    img = Image.fromarray(u8)
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


class EffNetScorer:
    """SplatPose's own comparison: same function and weights as the saved maps."""

    name = "effnet"
    size = io.EVAL_SIZE

    def __init__(self, device="cuda", backbone=None):
        from pipeline.scoring import FeatureScorer, load_backbone
        self.scorer = FeatureScorer(backbone if backbone is not None else load_backbone(device), device)

    def __call__(self, test_u8, ref_u8):
        return self.scorer(resize(test_u8, self.size), resize(ref_u8, self.size))


def load_dinov2(model="dinov2_vits14", device="cuda"):
    net = torch.hub.load(DINO_HUB, model)
    return net.eval().to(device)


class DinoScorer:
    """1 - cosine similarity between the patch tokens of test image and reference.

    blocks: 0-based indices of the transformer blocks to compare; the map is their mean.
    """

    def __init__(self, net, size=392, blocks=(11,), device="cuda", name=None):
        patch = getattr(net, "patch_size", 14)
        if size % patch:
            raise ValueError(f"input size {size} is not a multiple of the patch size {patch}")
        self.net, self.size, self.blocks, self.device = net, size, list(blocks), device
        self.name = name or f"dinov2_{size}_b{'-'.join(str(b + 1) for b in self.blocks)}"
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, test_u8, ref_u8):
        x = torch.from_numpy(np.stack([resize(test_u8, self.size), resize(ref_u8, self.size)]))
        x = (x.permute(0, 3, 1, 2).to(self.device) - self.mean) / self.std
        feats = self.net.get_intermediate_layers(x, n=self.blocks, reshape=True, norm=True)
        dist = 0
        for f in feats:                                     # (2, C, size/14, size/14)
            f = F.normalize(f.float(), dim=1)
            dist = dist + (1 - (f[0] * f[1]).sum(0))
        dist = dist / len(feats)
        out = F.interpolate(dist[None, None], size=io.EVAL_SIZE, mode="bilinear", align_corners=False)
        return out[0, 0].cpu().numpy().astype(np.float32)


# The configurations of the experiments, fixed before looking at the results.
# "b3-6-9-12": four depths of the ViT, like the four levels of EfficientNet.
DINO_CONFIGS = {
    "dinov2_392_b12": dict(size=392, blocks=(11,)),
    "dinov2_392_b3-6-9-12": dict(size=392, blocks=(2, 5, 8, 11)),
    "dinov2_224_b3-6-9-12": dict(size=224, blocks=(2, 5, 8, 11)),
}
ROBUST_DINO = "dinov2_392_b3-6-9-12"      # the one compared with EfficientNet under render/pose errors


class Scorers:
    """Builds the scorers on first use and keeps one model of each kind in memory."""

    def __init__(self, device=None, effnet_backbone=None, dino_net=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._effnet_backbone, self._dino_net, self._cache = effnet_backbone, dino_net, {}

    def get(self, name):
        if name not in self._cache:
            if name == "effnet":
                self._cache[name] = EffNetScorer(self.device, self._effnet_backbone)
            elif name in DINO_CONFIGS:
                if self._dino_net is None:
                    self._dino_net = load_dinov2(device=self.device)
                self._cache[name] = DinoScorer(self._dino_net, device=self.device, name=name, **DINO_CONFIGS[name])
            else:
                raise ValueError(f"unknown method {name!r}: effnet or one of {sorted(DINO_CONFIGS)}")
        return self._cache[name]
