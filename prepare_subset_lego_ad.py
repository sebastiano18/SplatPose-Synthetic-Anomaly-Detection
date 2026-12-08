import argparse
import json
import os
import shutil

import numpy as np
import cv2

CLASSNAMES = ["01Gorilla", "02Unicorn", "03Mallard", "04Turtle", "05Whale", "06Bird", "07Owl", "08Sabertooth",
              "09Swan", "10Sheep", "11Pig", "12Zalika", "13Pheonix", "14Elephant", "15Parrot", "16Cat", "17Scorpion",
              "18Obesobeso", "19Bear", "20Puppy"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build MAD-Sim subsets with fewer training views (pose experiments and views ablation)")
    parser.add_argument("--mad_path", default="MAD-Sim/", help="path to the MAD-Sim data set")
    parser.add_argument("--out_path", default="MAD-Sim_Subsets", help="directory to fill with the subsets")
    parser.add_argument("--classes", nargs="+", default=CLASSNAMES, help="classes to process (default: all 20)")
    parser.add_argument("--splits", nargs="+", type=float, default=[0.8],
                        help="fractions of training views to keep, e.g. 0.2 0.5")
    parser.add_argument("--n_runs", type=int, default=1, help="random subsets per split")
    parser.add_argument("--seed", type=int, default=0, help="seed for choosing the subsets")
    parser.add_argument("--link_mode", choices=["auto", "symlink", "copy"], default="auto",
                        help="how the 'ano' folders reuse files: symlink, copy, or symlink with copy as "
                             "fallback (Google Drive mounted in Colab does not support symlinks)")
    return parser.parse_args()


def link_or_copy(src, dst, mode):
    """Make dst point to src. Symlinks use absolute targets, so they work from any folder."""
    if os.path.lexists(dst):
        return "exists"
    src = os.path.abspath(src)
    if mode in ("auto", "symlink"):
        try:
            os.symlink(src, dst, target_is_directory=os.path.isdir(src))
            return "symlink"
        except (OSError, NotImplementedError):
            if mode == "symlink":
                raise
    if os.path.isdir(src):
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
    return "copy"


def main():
    args = parse_args()
    result_base_path = args.out_path
    mad_base_path = args.mad_path
    os.makedirs(result_base_path, exist_ok=True)

    for cl in args.classes:
        print(f"Processing MAD class {cl}")
        for split_to_train in args.splits:
            print(f"Cur subset: {split_to_train}")

            for run_idx in range(args.n_runs):
                print("run idx: ", run_idx)
                pose_class_dir = os.path.join(result_base_path, f"{split_to_train}_{run_idx}", "pose", cl)
                ano_class_dir = os.path.join(result_base_path, f"{split_to_train}_{run_idx}", "ano", cl)
                os.makedirs(pose_class_dir, exist_ok=True)
                os.makedirs(ano_class_dir, exist_ok=True)

                # copy over training_data
                orig_train_dir = os.path.join(mad_base_path, cl, "train", "good")
                new_train_dir = os.path.join(pose_class_dir, "train")
                os.makedirs(new_train_dir, exist_ok=True)

                # create test dir
                new_test_dir = os.path.join(pose_class_dir, "test")
                os.makedirs(new_test_dir, exist_ok=True)

                n_train_samples = len(os.listdir(orig_train_dir))

                # sample indices of the training views we keep; the subset of a class does not
                # depend on which other classes are processed in the same call
                rng = np.random.RandomState([args.seed, int(cl[:2]), int(round(split_to_train * 1000)), run_idx])
                chosen_train_idx = set(rng.choice(n_train_samples, int(n_train_samples * split_to_train),
                                                  replace=False).tolist())

                train_samples = sorted(os.listdir(orig_train_dir), key=lambda x : int(x.split("_")[-1].split(".")[0]))

                for sample_idx, train_sample in enumerate(train_samples):

                    # TODO: determine whether I really need to work with transparent Images
                    #       white background and the "-w" flag should probably work just as well
                    img = cv2.imread(os.path.join(orig_train_dir, train_sample))
                    mask = np.abs((cv2.threshold(img[:,:,1], 254, 1, cv2.THRESH_BINARY)[1]) - 1).astype(np.uint8)
                    result = np.dstack((img, mask))

                    # views not kept for training become the test set of the pose experiments
                    path_to_write = os.path.join(new_train_dir, f"train_{train_sample}") if sample_idx in chosen_train_idx else os.path.join(new_test_dir, f"test_{train_sample}")

                    res = cv2.imwrite(path_to_write, result)
                    if not res:
                        raise RuntimeError(f"Could not save transparent image to {path_to_write}")

                # load training poses
                with open(os.path.join(mad_base_path, cl, "transforms.json"), "r") as f:
                    train_transforms = json.load(f)
                camera_angle_x = train_transforms["camera_angle_x"]

                test_transforms = {
                "camera_angle_x" : camera_angle_x,
                "frames" : []
                }
                new_train_transforms = {
                    "camera_angle_x" : camera_angle_x,
                    "frames" : []
                }

                for sample_idx in range(n_train_samples):
                    cur_num = int(train_transforms["frames"][sample_idx]["file_path"].split("/")[-1].split(".")[0])
                    is_train = sample_idx in chosen_train_idx
                    frame_entry = {
                        "file_path" : f"./train/train_{cur_num:03d}" if is_train else f"./test/test_{cur_num:03d}",
                        "transform_matrix" : train_transforms["frames"][sample_idx]["transform_matrix"]
                    }
                    (new_train_transforms if is_train else test_transforms)["frames"].append(frame_entry)
                # dump training poses back to the data set
                with open(os.path.join(pose_class_dir, "transforms_train.json"), "w") as f:
                    json.dump(new_train_transforms, f, indent=2)
                # dump the json
                with open(os.path.join(pose_class_dir, "transforms_test.json"), "w") as f:
                    json.dump(test_transforms, f, indent=2)
                print(f"Done with preparing pose data set at split {split_to_train} and {len(new_train_transforms['frames'])} & {len(test_transforms['frames'])}")

                ######
                # Anomaly-detection layout: train split from the pose subset, test set and masks from MAD-Sim
                os.makedirs(os.path.join(ano_class_dir, "train"), exist_ok=True)
                done = [
                    link_or_copy(new_train_dir, os.path.join(ano_class_dir, "train", "good"), args.link_mode),
                    link_or_copy(os.path.join(mad_base_path, cl, "test"), os.path.join(ano_class_dir, "test"), args.link_mode),
                    link_or_copy(os.path.join(mad_base_path, cl, "ground_truth"), os.path.join(ano_class_dir, "ground_truth"), args.link_mode),
                    link_or_copy(os.path.join(pose_class_dir, "transforms_train.json"), os.path.join(ano_class_dir, "transforms.json"), args.link_mode),
                ]
                print("ano folders:", done)


if __name__ == "__main__":
    main()
