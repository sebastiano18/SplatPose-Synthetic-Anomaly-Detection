"""DINOv2 ViT-S/14 as a frozen backbone of the learned head of Part 3 (task B6).

``detector.model.build_backbone`` calls it for the names in BACKBONES, so a head on DINOv2 is
trained, saved and reloaded by the code of detector/ like the one on EfficientNet-B4.

The four "levels" are the patch tokens of blocks 3, 6, 9 and 12, as in the fixed comparison of
B5. The input is the same 224 px image EfficientNet-B4 sees: ``dinov2_392`` enlarges it to
392 px inside the network, which gives a finer patch grid (28x28 instead of 16x16) but no new
detail, so the two backbones always look at the same data.
"""
import torch.nn.functional as F
from torch import nn

from extensions.dinov2 import scorers

BLOCKS = (2, 5, 8, 11)              # 0-based: blocks 3, 6, 9, 12
CHANNELS = 384                      # width of ViT-S
BACKBONES = {"dinov2_392": 392, "dinov2_224": 224}


class DinoPyramid(nn.Module):
    """x: (B, 3, H, W) normalized with the ImageNet statistics -> 4 maps (B, 384, size/14, size/14)."""

    def __init__(self, net, size, blocks=BLOCKS):
        super().__init__()
        patch = getattr(net, "patch_size", 14)
        if size % patch:
            raise ValueError(f"input size {size} is not a multiple of the patch size {patch}")
        self.net, self.size, self.blocks = net, size, list(blocks)

    def forward(self, x):
        if x.shape[-2:] != (self.size, self.size):
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return list(self.net.get_intermediate_layers(x, n=self.blocks, reshape=True, norm=True))


def build_dinov2_backbone(name):
    from detector.model import FrozenBackbone
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}, expected one of {sorted(BACKBONES)}")
    net = scorers.load_dinov2(device="cpu")        # Detector.to(device) moves it
    channels = getattr(net, "embed_dim", CHANNELS)
    return FrozenBackbone(DinoPyramid(net, BACKBONES[name]), [channels] * len(BLOCKS), name)
