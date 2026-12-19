"""2D placeholder defects on the defect-free training images (task D1).

CutPaste/DRAEM-style defects pasted in image space, one per MAD defect type:

- Stains:  a smooth blob on the object recoloured, keeping the shading;
- Missing: a blob on the object border replaced by the white background;
- Burrs:   a small patch of the object copied just outside its silhouette.

The reference is the same clean image with a small random shift/rotation and a light
blur, a stand-in for the rendering and pose errors of SplatPose. These defects are not
consistent across views: they are the 2D baseline that the 3D splat edits of Part 2
are compared against. Everything works on float images (H, W, 3) in [0, 1].
"""
import numpy as np
from scipy import ndimage

PLACEHOLDER_TYPES = ("Stains", "Missing", "Burrs")
FOREGROUND_THRESHOLD = 0.94     # a pixel is object if any channel is darker than this (white background)


def object_mask(image: np.ndarray) -> np.ndarray:
    fg = (image < FOREGROUND_THRESHOLD).any(axis=-1)
    fg = ndimage.binary_opening(fg, iterations=1)
    return ndimage.binary_fill_holes(fg)


def _blob(shape, center, radius, rng, n_ellipses=3, smooth=1.0):
    """Soft irregular blob: union of a few random ellipses, slightly blurred."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    blob = np.zeros(shape, dtype=np.float32)
    for _ in range(n_ellipses):
        cy = center[0] + rng.normal(0, radius * 0.35)
        cx = center[1] + rng.normal(0, radius * 0.35)
        ry = radius * rng.uniform(0.5, 1.0)
        rx = radius * rng.uniform(0.5, 1.0)
        theta = rng.uniform(0, np.pi)
        c, s = np.cos(theta), np.sin(theta)
        u = ((xx - cx) * c + (yy - cy) * s) / rx
        v = (-(xx - cx) * s + (yy - cy) * c) / ry
        blob = np.maximum(blob, (u ** 2 + v ** 2 <= 1.0).astype(np.float32))
    if smooth > 0:
        blob = ndimage.gaussian_filter(blob, smooth)
    return np.clip(blob, 0, 1)


def _pick(coords, rng):
    return coords[rng.integers(len(coords))]


def _border(fg, inside=True, width=3):
    """Pixels of the object (inside=True) or of the background (False) near the silhouette."""
    if inside:
        return fg & ~ndimage.binary_erosion(fg, iterations=width)
    return ndimage.binary_dilation(fg, iterations=width) & ~fg


def stain(image, fg, rng, size):
    coords = np.argwhere(ndimage.binary_erosion(fg, iterations=2))
    if len(coords) == 0:
        return None
    radius = size * rng.uniform(3, 9)
    alpha = _blob(fg.shape, _pick(coords, rng), radius, rng) * fg
    color = rng.uniform(0, 1, size=3).astype(np.float32)
    if rng.random() < 0.5:                       # many real stains are dark
        color *= rng.uniform(0.1, 0.4)
    shading = image.mean(axis=-1, keepdims=True) / max(float(image[fg].mean()), 1e-3)
    painted = np.clip(color * np.clip(shading, 0.3, 1.5), 0, 1)
    a = alpha[..., None] * rng.uniform(0.7, 1.0)
    return image * (1 - a) + painted * a, alpha


def missing(image, fg, rng, size):
    coords = np.argwhere(_border(fg, inside=True, width=4))
    if len(coords) == 0:
        return None
    radius = size * rng.uniform(7, 16)
    alpha = _blob(fg.shape, _pick(coords, rng), radius, rng, smooth=0.6) * fg
    a = alpha[..., None]
    return image * (1 - a) + 1.0 * a, alpha


def burr(image, fg, rng, size):
    out_coords = np.argwhere(_border(fg, inside=False, width=4))
    in_coords = np.argwhere(ndimage.binary_erosion(fg, iterations=6))
    if len(out_coords) == 0 or len(in_coords) == 0:
        return None
    radius = size * rng.uniform(3, 7)
    dst = _pick(out_coords, rng)
    src = _pick(in_coords, rng)
    shift = (dst - src).astype(float)
    patch = ndimage.shift(image, (shift[0], shift[1], 0), order=1, mode="nearest")
    alpha = _blob(fg.shape, dst, radius, rng, smooth=0.6) * (~fg)
    a = alpha[..., None]
    return image * (1 - a) + patch * a, alpha


_OPS = {"Stains": stain, "Missing": missing, "Burrs": burr}


def make_defect(image: np.ndarray, defect_type: str, rng: np.random.Generator):
    """Return (defective image, soft mask in [0, 1]) or None if the image has no room for it."""
    fg = object_mask(image)
    size = image.shape[0] / 224.0                # sizes are given in pixels at 224
    for _ in range(5):
        out = _OPS[defect_type](image, fg, rng, size)
        if out is not None and out[1].max() > 0:
            return out[0].astype(np.float32), out[1].astype(np.float32)
    return None


def fake_reference(image: np.ndarray, rng: np.random.Generator, max_shift=1.5, max_rot_deg=1.0,
                   blur=(0.3, 0.9)):
    """Clean image with a small misalignment and blur: a proxy for render + pose error."""
    angle = rng.uniform(-max_rot_deg, max_rot_deg)
    out = ndimage.rotate(image, angle, axes=(1, 0), reshape=False, order=1, mode="constant", cval=1.0)
    dy, dx = rng.uniform(-max_shift, max_shift, size=2)
    out = ndimage.shift(out, (dy, dx, 0), order=1, mode="constant", cval=1.0)
    sigma = rng.uniform(*blur)
    out = ndimage.gaussian_filter(out, (sigma, sigma, 0))
    return np.clip(out, 0, 1).astype(np.float32)
