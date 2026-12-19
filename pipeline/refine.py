"""Pose refinement through the splat, with snapshots at several step counts.

The learning rate depends only on the step, never on the total number of steps,
so one run of 300 steps passes through exactly the states that separate runs of
25, 100 and 175 steps would end in. The ablation on the steps needs one run.
"""
import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from common import poses


@dataclass
class Snapshot:
    k: int
    R: np.ndarray           # (3, 3) and (3,): motion of the cloud, xyz @ R + T
    T: np.ndarray
    render: np.ndarray      # (H, W, 3) float in [0, 1]
    ms: float               # time since the start of the refinement


def photometric_loss(image, target):
    from gaussian_splatting.utils.loss_utils import l1_loss, ssim
    return 0.8 * l1_loss(image, target) + 0.2 * (1 - ssim(image, target))


def learning_rate(step):
    """Learning rate used by the update number `step` (0-based), as in main_pose_estimation()."""
    return 0.001 if step == 0 else 0.01 * 0.8 ** (step / 100)


def _now(sync):
    if sync:
        torch.cuda.synchronize()
    return time.perf_counter()


def refine_pose(render_fn, target, transform, k_values, loss_fn=photometric_loss):
    """Optimize `transform` so that render_fn(transform) looks like target (both (3, H, W)).

    Returns one Snapshot per value of k_values, in increasing order. As in
    main_pose_estimation(), pose and render "after k steps" come after the k-th update.
    """
    wanted = sorted(set(int(k) for k in k_values))
    if not wanted or wanted[0] < 1:
        raise ValueError(f"k_values must be positive, got {k_values}")
    sync = target.is_cuda
    optimizer = torch.optim.Adam(transform.parameters(), lr=learning_rate(0), betas=(0.9, 0.999))
    taken = []
    start = _now(sync)
    for step in range(wanted[-1] + 1):      # here `step` updates have been done
        last = step == wanted[-1]
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step)
        optimizer.zero_grad()
        with torch.set_grad_enabled(not last):
            image = render_fn(transform)
        if step in wanted:
            with torch.no_grad():
                R, T = transform()[:2]
            taken.append((step, R.detach().clone(), T.detach().clone(), image.detach().clone(), _now(sync) - start))
        if last:
            break
        loss_fn(image, target).backward()
        optimizer.step()
    return [Snapshot(k, R.cpu().numpy().astype(np.float64), T.cpu().numpy().astype(np.float64),
                     img.clamp(0, 1).permute(1, 2, 0).cpu().numpy(), 1000 * s) for k, R, T, img, s in taken]


class SplatRefiner:
    """Refines the pose of test images against one splat. Needs CUDA and the compiled rasterizer."""

    def __init__(self, ply, fov_x):
        from gaussian_splatting.scene import DiffGaussianModel
        self.fov_x = fov_x
        self.gaussians = DiffGaussianModel(0, None, None)     # splats are trained with --sh_degree 0
        self.gaussians.load_ply(str(ply))
        for name in ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation"):
            getattr(self.gaussians, name).requires_grad_(False)     # only the pose is optimized
        self.pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
        self.background = torch.ones(3, device="cuda")

    def __call__(self, image, c2w_coarse, k_values, seed):
        """image: (H, W, 3) float; c2w_coarse: Blender. Returns the snapshots."""
        from gaussian_splatting.gaussian_renderer import render
        from gaussian_splatting.scene.cameras import Camera
        from utils_pose_est import camera_transf
        torch.manual_seed(seed)      # camera_transf() starts from small random values
        target = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float().cuda()
        w2c = np.linalg.inv(poses.blender_to_opencv(c2w_coarse)).astype(np.float32)
        camera = Camera(colmap_id=0, R=w2c[:3, :3].T, T=w2c[:3, 3], FoVx=self.fov_x, FoVy=self.fov_x,
                        image=target, gt_alpha_mask=None, image_name="", uid=0)

        def render_fn(transform):
            self.gaussians.cam_transf = transform
            return render(camera, self.gaussians, self.pipe, self.background)["render"]

        return refine_pose(render_fn, target, camera_transf().cuda(), k_values)
