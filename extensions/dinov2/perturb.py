"""Controlled errors on the reference render, to measure how each comparison reacts to them.

Sizes are in pixels at EVAL_SIZE (224), whatever the size of the reference, so a shift of
4 px is the same fraction of the image for the 400 px refs. The direction of each shift and
the sign of each rotation come from the row index: every method sees the same errors.

    shift<d>   translation by d px in a random direction    (pose error parallel to the image)
    rot<deg>   rotation by deg degrees about the centre       (pose error around the view axis)
    blur<s>    Gaussian blur with sigma s px                  (a softer render)
"""
import numpy as np
from PIL import Image, ImageFilter

from common import io

WHITE = (255, 255, 255)
PERTURBATIONS = ("none", "shift2", "shift4", "shift8", "rot2", "rot5", "blur1", "blur2")


def parse(name):
    """'shift4' -> ('shift', 4.0); 'none' -> ('none', 0.0)"""
    if name == "none":
        return "none", 0.0
    for kind in ("shift", "rot", "blur"):
        if name.startswith(kind):
            return kind, float(name[len(kind):])
    raise ValueError(f"unknown perturbation {name!r}, expected one of {PERTURBATIONS}")


def perturb(ref_u8, name, index):
    """Reference uint8 (H, W, 3) with the error `name`; `index` (the test row) fixes its direction."""
    kind, amount = parse(name)
    if kind == "none":
        return ref_u8
    scale = ref_u8.shape[0] / io.EVAL_SIZE
    rng = np.random.default_rng(index)
    img = Image.fromarray(ref_u8)
    if kind == "shift":
        angle = rng.uniform(0, 2 * np.pi)
        dx, dy = amount * scale * np.cos(angle), amount * scale * np.sin(angle)
        # output (x, y) takes the input at (x - dx, y - dy): the content moves by (dx, dy)
        img = img.transform(img.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.BILINEAR,
                            fillcolor=WHITE)
    elif kind == "rot":
        img = img.rotate(amount * rng.choice([-1, 1]), resample=Image.BILINEAR, fillcolor=WHITE)
    else:
        img = img.filter(ImageFilter.GaussianBlur(radius=amount * scale))
    return np.asarray(img, dtype=np.uint8)
