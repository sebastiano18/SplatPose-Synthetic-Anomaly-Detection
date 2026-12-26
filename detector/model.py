"""Frozen backbone + light segmentation head.

The two variants of Part 3 differ only in what the head receives:

- single-stream: the features of the inspected image, f(I);
- two-stream:    f(I), the features of the defect-free rendering at the same pose f(R),
                 and their difference |f(I) - f(R)|.

Everything else (backbone, head width, loss, training schedule) is identical, so the
comparison isolates the effect of the reference.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

MODES = ("single", "two")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# EfficientNet-B4 exactly as SplatPose builds it: PAD_utils/config_effnet.yaml asks for
# outlayers [1, 2, 3, 4], which utils_pose_est.update_config maps to these blocks.
EFFNET_OUTBLOCKS = [1, 5, 9, 21]
EFFNET_OUTSTRIDES = [2, 4, 8, 16]
EFFNET_PLANES = [24, 32, 56, 160]


class FrozenBackbone(nn.Module):
    """Wraps a feature pyramid network, keeps it in eval mode and without gradients."""

    def __init__(self, net: nn.Module, out_channels, name: str):
        super().__init__()
        self.net = net
        self.out_channels = list(out_channels)
        self.name = name
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.net.eval()          # BatchNorm statistics and drop-connect stay frozen
        return self

    @torch.no_grad()
    def forward(self, x):
        out = self.net(x)
        feats = out["features"] if isinstance(out, dict) else out
        return [f.float() for f in feats]


class TinyBackbone(nn.Module):
    """Random 4-level pyramid with the same strides as EfficientNet-B4.

    Only for CPU tests and smoke runs: it needs no download.
    """

    def __init__(self, channels=(8, 8, 16, 16)):
        super().__init__()
        layers, c_in = [], 3
        for c in channels:
            layers.append(nn.Sequential(nn.Conv2d(c_in, c, 3, stride=2, padding=1), nn.ReLU()))
            c_in = c
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        feats = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        return feats


def build_backbone(name: str = "effnet_b4") -> FrozenBackbone:
    if name == "effnet_b4":
        # Same module and weights as SplatPose's ModelHelper, built directly so the
        # detector does not import LoFTR and OpenCV.
        from models.backbones.efficientnet import efficientnet_b4
        net = efficientnet_b4(pretrained=True, outblocks=EFFNET_OUTBLOCKS,
                              outstrides=EFFNET_OUTSTRIDES)
        return FrozenBackbone(net, EFFNET_PLANES, name)
    if name == "tiny":
        torch.manual_seed(0)
        net = TinyBackbone()
        return FrozenBackbone(net, [8, 8, 16, 16], name)
    if name.startswith("dinov2"):                      # task B6
        from extensions.dinov2.backbone import build_dinov2_backbone
        return build_dinov2_backbone(name)
    raise ValueError(f"unknown backbone {name!r} (expected 'effnet_b4', 'dinov2_392', 'dinov2_224' or 'tiny')")


def _conv_bn_relu(c_in, c_out, k):
    return nn.Sequential(nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class Head(nn.Module):
    """Per-level 1x1 reduction, upsampling to the finest level, two 3x3 convs, 1x1 logit."""

    def __init__(self, in_channels, width: int = 32, hidden: int = 64, prior: float = 0.01):
        super().__init__()
        self.reduce = nn.ModuleList(_conv_bn_relu(c, width, 1) for c in in_channels)
        self.fuse = nn.Sequential(_conv_bn_relu(width * len(in_channels), hidden, 3),
                                  _conv_bn_relu(hidden, hidden, 3))
        self.logit = nn.Conv2d(hidden, 1, 1)
        # Defects cover a tiny fraction of the pixels: start from a low prior (RetinaNet).
        nn.init.constant_(self.logit.bias, -math.log((1 - prior) / prior))

    def forward(self, feats, out_size):
        # Never coarser than half the output, the finest level of EfficientNet-B4 (stride 2): the
        # patch grid of a ViT is much coarser, and every backbone must get the same head.
        size = [max(f, o // 2) for f, o in zip(feats[0].shape[-2:], out_size)]
        x = torch.cat([F.interpolate(r(f), size=size, mode="bilinear", align_corners=False)
                       for r, f in zip(self.reduce, feats)], dim=1)
        x = self.logit(self.fuse(x))
        return F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)


class Detector(nn.Module):
    """Frozen backbone + trainable head. ``forward`` returns logits (B, 1, H, W)."""

    def __init__(self, mode: str, backbone: FrozenBackbone, width: int = 32, hidden: int = 64):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.backbone = backbone
        streams = 1 if mode == "single" else 3
        self.head = Head([c * streams for c in backbone.out_channels], width, hidden)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def normalize(self, x):
        return (x - self.mean) / self.std

    def features(self, image, ref=None):
        if self.mode == "single":
            return self.backbone(self.normalize(image))
        if ref is None:
            raise ValueError("the two-stream head needs the reference rendering")
        both = self.backbone(self.normalize(torch.cat([image, ref], dim=0)))
        n = image.shape[0]
        return [torch.cat([f[:n], f[n:], (f[:n] - f[n:]).abs()], dim=1) for f in both]

    def forward(self, image, ref=None):
        """image, ref: (B, 3, H, W) in [0, 1] (not normalized)."""
        return self.head(self.features(image, ref), image.shape[-2:])

    def head_state(self):
        """Only the trained part: the backbone is rebuilt from its pretrained weights."""
        return self.head.state_dict()


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
