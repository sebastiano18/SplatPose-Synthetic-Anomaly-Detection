import os
import time
from pathlib import Path

from PIL import Image

from common import paths
from common import io as common_io
from common.poses import splatpose_to_c2w

from gaussian_splatting.utils.loss_utils import l1_loss, ssim
from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.scene import DiffGaussianModel
from argparse import ArgumentParser
from gaussian_splatting.arguments import ModelParams, PipelineParams
from gaussian_splatting.render import *
from gaussian_splatting.scene.cameras import Camera

import torch
import numpy as np
import matplotlib.pyplot as plt
from utils_pose_est import DefectDataset, pose_retrieval_loftr, camera_transf, load_loftr_matcher

classnames = ["01Gorilla", "02Unicorn", "03Mallard", "04Turtle", "05Whale", "06Bird", "07Owl", "08Sabertooth",
              "09Swan", "10Sheep", "11Pig", "12Zalika", "13Pheonix", "14Elephant", "15Parrot", "16Cat", "17Scorpion",
              "18Obesobeso", "19Bear", "20Puppy"]

def main_pose_estimation(cur_class, model_dir_location, k=150, verbose=False,
                         data_dir=None, iteration=30000, return_details=False,
                         artifact_dir=None, resume=False):
    """Estimate test poses and optionally persist resumable contract artifacts.

    In artifact mode the test index order is authoritative. Each completed image
    stores its coarse/final pose, timing and 400x400 reference render, so a later
    run with ``resume=True`` can skip finished pose refinements.
    """
    if k <= 0:
        raise ValueError(f"k deve essere positivo, ricevuto {k}")
    model_dir = str(model_dir_location)
    data_dir = paths.mad_dir() if data_dir is None else Path(data_dir).expanduser()
    if not (data_dir / cur_class).is_dir():
        raise FileNotFoundError(f"Dataset MAD-Sim per {cur_class} non trovato: {data_dir / cur_class}")
    splat_file = Path(model_dir) / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    if not splat_file.is_file():
        raise FileNotFoundError(f"Splat non trovato: {splat_file}")

    test_index = common_io.build_test_index(data_dir, cur_class)
    index_by_path = {row["image_path"]: idx for idx, row in enumerate(test_index)}
    if len(index_by_path) != len(test_index):
        raise RuntimeError("L'indice test contiene percorsi immagine duplicati")

    trainset = DefectDataset(str(data_dir), cur_class, "train", True, True)
    train_imgs = torch.cat([a[0][None, ...] for a in trainset], dim=0)
    train_poses = np.concatenate([
        np.array(frame["transform_matrix"])[None, ...]
        for frame in trainset.camera_transforms["frames"]
    ])
    train_imgs = torch.movedim(torch.nn.functional.interpolate(train_imgs, (400, 400)), 1, 3).numpy()

    testset = DefectDataset(str(data_dir), cur_class, "test", True, True)
    camera_angle_x = trainset.camera_angle
    class_root = data_dir / cur_class
    loader_by_path = {
        Path(path).relative_to(class_root).as_posix(): idx
        for idx, path in enumerate(testset.images)
    }
    if set(loader_by_path) != set(index_by_path):
        missing = sorted(set(index_by_path) - set(loader_by_path))[:5]
        extra = sorted(set(loader_by_path) - set(index_by_path))[:5]
        raise RuntimeError(f"Dataset e test index non coincidono; mancanti={missing}, extra={extra}")
    loader_order = [loader_by_path[row["image_path"]] for row in test_index]

    artifact_root = Path(artifact_dir) if artifact_dir is not None else None
    if resume and artifact_root is None:
        raise ValueError("resume=True richiede artifact_dir")
    refs_dir = artifact_root / "refs" if artifact_root is not None else None
    cache_dir = artifact_root / "pose_cache" if artifact_root is not None else None
    if artifact_root is not None:
        refs_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)

    # Load LoFTR once per class/run, only if some pose still needs computing.
    missing_cache = True
    if artifact_root is not None and resume:
        missing_cache = any(
            not common_io.validate_pose_cache(
                cache_dir / f"{idx:06d}.npz",
                refs_dir / f"{idx:06d}.png",
            )
            for idx in range(len(test_index))
        )
    matcher = load_loftr_matcher() if missing_cache else None

    eval_args = ["-w", "--eval", "-m", model_dir]
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser, my_cmdline=eval_args)
    dataset = model.extract(args)
    pipeline = pipeline.extract(args)
    background = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")

    if verbose:
        save_to = os.path.join(model_dir_location, "3dgs_imgs")
        os.makedirs(save_to, exist_ok=True)

    normal_images, reference_images = [], []
    all_labels, gt_masks, times = [], [], []
    coarse_poses, est_poses = [], []
    coarse_times, refinement_times, image_paths, reference_paths = [], [], [], []
    print("STARTING POSE ESTIMATION")

    for row_index, loader_index in enumerate(tqdm(loader_order)):
        row = test_index[row_index]
        set_entry = testset[loader_index]
        all_labels.append(set_entry[1])
        gt_masks.append(set_entry[2].cpu().numpy())
        image_paths.append(row["image_path"])
        ref_path = refs_dir / f"{row_index:06d}.png" if refs_dir is not None else None
        cache_path = cache_dir / f"{row_index:06d}.npz" if cache_dir is not None else None
        reference_paths.append(ref_path.as_posix() if ref_path is not None else None)

        if resume and common_io.validate_pose_cache(cache_path, ref_path):
            with np.load(cache_path) as saved:
                coarse_pose = saved["coarse_pose"].astype(np.float64)
                est_pose = saved["est_pose"].astype(np.float64)
                coarse_ms = float(saved["coarse_ms"])
                refinement_ms = float(saved["refinement_ms"])
            stored_ref = common_io.load_image(ref_path, size=common_io.STORE_SIZE)
            stored_ref = torch.from_numpy(np.moveaxis(stored_ref, 2, 0).copy())
            normal_images.append(set_entry[0].cpu().detach())
            reference_images.append(stored_ref)
            coarse_poses.append(coarse_pose)
            est_poses.append(est_pose)
            coarse_times.append(coarse_ms)
            refinement_times.append(refinement_ms)
            times.append(refinement_ms)
            continue

        obs_img = torch.movedim(
            torch.nn.functional.interpolate(set_entry[0][None, ...], (400, 400)).squeeze(), 0, 2
        )
        coarse_start = time.perf_counter()
        coarse_pose = pose_retrieval_loftr(
            train_imgs * 255, obs_img.numpy() * 255, train_poses, matcher=matcher
        )
        torch.cuda.synchronize()
        coarse_ms = (time.perf_counter() - coarse_start) * 1000.0
        coarse_pose = np.asarray(coarse_pose, dtype=np.float64).copy()
        c2w_init = coarse_pose.copy()

        # Convert the coarse Blender/NeRF pose to the renderer convention.
        c2w_init[:3, 1:3] *= -1
        w2c = np.linalg.inv(c2w_init)
        R = np.transpose(w2c[:3, :3])
        T = w2c[:3, 3]
        c2w_init[:3, :3] = R
        c2w_init[:3, 3] = T
        c2w_init = torch.from_numpy(c2w_init).type(torch.float).to("cuda")

        cam_transf = camera_transf().to("cuda")
        cam_transf.train()
        optimizer = torch.optim.Adam(cam_transf.parameters(), lr=0.001, betas=(0.9, 0.999))
        gaussians = DiffGaussianModel(dataset.sh_degree, c2w_init, cam_transf)
        gaussians.load_ply(str(splat_file))
        init_image = None
        refinement_start = time.perf_counter()

        for iters in range(k):
            optimizer.zero_grad()
            cur_view = Camera(
                colmap_id=123, R=c2w_init[:3, :3].cpu().numpy(), T=c2w_init[:3, 3].cpu().numpy(),
                FoVx=camera_angle_x, FoVy=camera_angle_x, image=set_entry[0],
                gt_alpha_mask=None, image_name="aha", uid=123,
            )
            rendering = render(cur_view, gaussians, pipeline, background)["render"]
            if init_image is None:
                init_image = torch.clone(rendering).cpu().detach()
            gt_image = set_entry[0].to("cuda")
            loss = 0.8 * l1_loss(rendering, gt_image) + 0.2 * (1 - ssim(rendering, gt_image))
            loss.backward()
            optimizer.step()
            new_lrate = 0.01 * (0.8 ** ((iters + 1) / 100))
            for param_group in optimizer.param_groups:
                param_group['lr'] = new_lrate

        # Render once after the final optimizer step so the saved reference
        # matches the estimated pose and the final transform parameters.
        with torch.no_grad():
            rendering = render(cur_view, gaussians, pipeline, background)["render"]
        torch.cuda.synchronize()
        refinement_ms = (time.perf_counter() - refinement_start) * 1000.0
        R_obj = gaussians.R.detach().cpu().numpy()
        T_obj = gaussians.T.detach().cpu().numpy()
        est_pose = splatpose_to_c2w(coarse_pose, R_obj, T_obj)

        if verbose:
            cur_path = Path(testset.images[loader_index])
            filename = f"{cur_path.parent.name}_{cur_path.name}"
            cur_save = os.path.join(save_to, filename.rsplit('.', 1)[0])
            os.makedirs(cur_save, exist_ok=True)
            torchvision.utils.save_image(set_entry[0].cpu().detach(), os.path.join(cur_save, "gt.png"))
            torchvision.utils.save_image(init_image, os.path.join(cur_save, "first_pose.png"))
            torchvision.utils.save_image(rendering.cpu().detach(), os.path.join(cur_save, "result.png"))
            fig, axs = plt.subplots(2, 2, figsize=(10, 6.4))
            axs[0, 0].set_title("original image")
            axs[0, 1].set_title("first pose")
            axs[1, 0].set_title(f"iteration {k - 1}")
            axs[1, 1].set_title("diff")
            axs[0, 0].imshow(torch.movedim(set_entry[0], 0, 2).cpu().detach())
            axs[0, 1].imshow(torch.movedim(init_image, 0, 2))
            axs[1, 0].imshow(torch.movedim(rendering, 0, 2).cpu().detach())
            axs[1, 1].imshow(torch.movedim(torch.abs(rendering - set_entry[0].to("cuda")), 0, 2).cpu().detach().sum(dim=2))
            fig.savefig(os.path.join(save_to, filename))
            plt.close(fig)

        if refs_dir is not None:
            rgb = torch.movedim(rendering.detach().cpu(), 0, 2).numpy()
            rgb8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
            ref_img = Image.fromarray(rgb8, mode="RGB").resize(
                (common_io.STORE_SIZE, common_io.STORE_SIZE), Image.Resampling.BILINEAR
            )
            stored_ref = np.asarray(ref_img, dtype=np.float32) / 255.0
            common_io.save_image(ref_path, stored_ref)
            # Keep each completed pose recoverable if WSL or the process stops.
            tmp_cache = cache_path.with_suffix(".tmp")
            with tmp_cache.open("wb") as stream:
                np.savez(stream, coarse_pose=coarse_pose, est_pose=est_pose,
                         coarse_ms=coarse_ms, refinement_ms=refinement_ms)
            os.replace(tmp_cache, cache_path)
            reference_images.append(torch.from_numpy(np.moveaxis(stored_ref, 2, 0).copy()))
        else:
            reference_images.append(rendering.cpu().detach())

        normal_images.append(set_entry[0].cpu().detach())
        coarse_poses.append(coarse_pose)
        est_poses.append(est_pose)
        coarse_times.append(coarse_ms)
        refinement_times.append(refinement_ms)
        times.append(refinement_ms)

    print("all labels:", all_labels, len(all_labels))
    for i in range(min(5, len(normal_images))):
        print(f"norm: {normal_images[i].shape}. ref: {reference_images[i].shape}. gt: {gt_masks[i].shape}")

    assert len(normal_images) == len(reference_images) == len(testset), "Dataset, render e indice test hanno dimensioni diverse"
    assert len(normal_images) == len(gt_masks) == len(coarse_poses) == len(est_poses) == len(test_index), "Artefatti pose disallineati"
    details = {
        "image_paths": image_paths,
        "coarse_poses": np.stack(coarse_poses).astype(np.float64),
        "est_poses": np.stack(est_poses).astype(np.float64),
        "coarse_ms": np.asarray(coarse_times, dtype=np.float64),
        "refinement_ms": np.asarray(refinement_times, dtype=np.float64),
        "reference_paths": reference_paths,
    }
    result = (normal_images, reference_images, all_labels, gt_masks, times)
    return (*result, details) if return_details else result

def evaluate_pose_estimation(cur_class, model_dir_location, k=150, verbose=False, data_dir=None, iteration=30000):
    
    model_dir = str(model_dir_location)
    
    from utils_pose_est import DatasetPose, pose_retrieval_loftr, camera_transf, matrix_to_quaternion
    import numpy as np
    import wandb

    
    if data_dir is None:
        data_dir = paths.mad_subsets_dir() / "0.5_0" / "pose" if cur_class in paths.CLASSES else Path("nerf_synthetic")
    else:
        data_dir = Path(data_dir).expanduser()

    if not (data_dir / cur_class).is_dir():
        raise FileNotFoundError(f"Dataset pose per {cur_class} non trovato: {data_dir / cur_class}")

    splat_file = Path(model_dir) / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    if not splat_file.is_file():
        raise FileNotFoundError(f"Splat non trovato: {splat_file}")

    trainset = DatasetPose(str(data_dir), cur_class, "train", True)
    train_imgs = torch.cat([a[0][None,...] for a in trainset], dim=0)
    train_poses = np.concatenate([np.array(a["transform_matrix"])[None,...] for a in trainset.camera_transforms["frames"]])
    train_imgs = torch.movedim(torch.nn.functional.interpolate(train_imgs, (400,400)), 1, 3).numpy()
    
    testset = DatasetPose(str(data_dir), cur_class, "test", True)    
    
    camera_angle_x = trainset.camera_angle

    all_labels = list()

    # Set up command line argument parser
    eval_args = ["-w", "--eval", "-m", model_dir]
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser, my_cmdline=eval_args)

    dataset = model.extract(args)
    pipeline = pipeline.extract(args)
    bg_color = [1,1,1]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    if verbose:
        save_to = os.path.join(model_dir, "img_results")
        os.makedirs(save_to, exist_ok=True)

    translation_errors = list()
    quat_differences = list()
    quat_other1 = list()
    quat_other2 = list()
    coarse_t_error = list()
    coarse_rot_error = list()
    
    print("STARTING POSE ESTIMATION")
    
    for i in tqdm(range(len(testset))):
        
        cur_path = testset.images[i].split("/")
        filename = f"{cur_path[-2]}_{cur_path[-1]}"
        set_entry = testset[i]
                        
        gt_pose = set_entry[2]
        gt_trans = gt_pose[4:]
        gt_quat = torch.nn.functional.normalize(gt_pose[:4], dim=0)          
        all_labels.append(set_entry[1])
        
        # grab initial pose
        obs_img = torch.movedim(torch.nn.functional.interpolate(set_entry[0][None,...], (400, 400)).squeeze(), 0, 2)
        c2w_init = pose_retrieval_loftr(train_imgs * 255, obs_img.numpy() * 255, train_poses) # my_init_poses[i] # 
        orig_init = torch.from_numpy(np.copy(c2w_init))
        
        # prepare pose for input into gaussian splatting
        c2w_init[:3, 1:3] *= -1
        w2c = np.linalg.inv(c2w_init)
        R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
        T = w2c[:3, 3]
        c2w_init[:3,:3] = R
        c2w_init[:3,3] = T
        c2w_init = torch.from_numpy(c2w_init).type(torch.float).to("cuda")
        
        # set up learnable SE(3) transform and splatting model
        cam_transf = camera_transf().to("cuda")
        cam_transf.train()
        gaussians = DiffGaussianModel(dataset.sh_degree, c2w_init, cam_transf)
        gaussians.load_ply(str(splat_file))
        optimizer = torch.optim.Adam(cam_transf.parameters(), lr=0.001, betas=(0.9, 0.999))
        init_image = None
        
        # calculate errors of coarse pose estimation
        coarse_t_error.append(torch.sqrt(torch.sum((gt_trans - orig_init[:3,3]) ** 2)).item())
        init_quat = torch.nn.functional.normalize(matrix_to_quaternion(orig_init[:3,:3]), dim=0).type(torch.float)
        coarse_rot_error.append(torch.arccos(torch.abs(torch.dot(gt_quat, init_quat))).item())        
           
        for iters in range(k):
            optimizer.zero_grad()
            cur_view = Camera(colmap_id=123, R=c2w_init[:3,:3].cpu().numpy(), T=c2w_init[:3,3].cpu().numpy(),
                            FoVx=camera_angle_x, FoVy=camera_angle_x,
                            image=set_entry[0], gt_alpha_mask=None, image_name="aha", uid=123)
            rendering = render(cur_view, gaussians, pipeline, background)["render"]


            if init_image is None:
                init_image = torch.clone(rendering).cpu().detach()

            gt_image = set_entry[0].to("cuda")
            
            loss = 0.8 * l1_loss(rendering, gt_image) + 0.2 * (1 - ssim(rendering, gt_image))
            loss.backward()
            optimizer.step()
            
            new_lrate = 0.01 * (0.8 ** ((iters + 1) / 100))
            for param_group in optimizer.param_groups:
                param_group['lr'] = new_lrate
                
                
            if iters == k - 1:
                # construct estimated SE(3) transform
                estimation = torch.zeros((4,4), dtype=torch.float32)
                estimation[:3,:3] = gaussians.R
                estimation[:3,3] = gaussians.T
                estimation[3,3] = 1.0
                                
                # apply my estimated SE(3) transform to the original initial pose 
                est_t = estimation.detach() @ orig_init.type(torch.float32)
                trans_error = torch.sqrt(torch.sum((gt_trans - est_t[:3,3]) ** 2))
                
                est_quat = torch.nn.functional.normalize(matrix_to_quaternion(est_t[:3,:3]), dim=0)
                
                # measured as ph_1 from "Metrics for 3D Rotations: Comparison and Analysis"
                # which ranges from [0,sqrt(2)]
                norm_of_diff = min(torch.linalg.vector_norm(gt_quat - est_quat, ord=2),
                                   torch.linalg.vector_norm(gt_quat + est_quat, ord=2))
                # phi_2, this one is used for the SplatPose paper                
                quat_diff = torch.arccos(min(torch.abs(torch.dot(gt_quat, est_quat)), torch.tensor(1.0)))
                # phi_3
                quat_diff_2 = 1 - torch.abs(torch.dot(gt_quat, est_quat))
                
                translation_errors.append(trans_error.item())
                quat_differences.append(norm_of_diff)
                quat_other1.append(quat_diff)
                quat_other2.append(quat_diff_2)
                                
                
                if verbose:
                    cur_save = os.path.join(save_to, filename.split(".")[0])
                    os.makedirs(cur_save, exist_ok=True)
                    torchvision.utils.save_image(set_entry[0].cpu().detach(), os.path.join(cur_save, "gt.png"))
                    torchvision.utils.save_image(init_image, os.path.join(cur_save, "first_pose.png"))
                    torchvision.utils.save_image(rendering.cpu().detach(), os.path.join(cur_save, "result.png"))
                    continue
                    
    ret_dict = {
        "translation_error" : translation_errors,
        "rotation_error" : quat_differences,
        "rotation_error_other1" : quat_other1,
        "rotation_error_other2" : quat_other2,
        "coarse_t_error" : coarse_t_error,
        "coarse_rot_error" : coarse_rot_error
    }
    
    my_data = [[testset.images[i], coarse_t_error[i], coarse_rot_error[i], translation_errors[i], quat_differences[i], quat_other1[i], quat_other2[i]] for i in range(len(testset))]
    columns = ["path", "coarse_t", "coarse_rot", "trans", "rot_1", "rot_2", "rot_3"]
    cur_table = wandb.Table(data=my_data, columns=columns)
    # wandb.log({"pose_est": cur_table})
    
    assert all([len(a) == len(testset) for a in ret_dict.values()]), "Wrongly sized lists of errors!"
    return ret_dict
    