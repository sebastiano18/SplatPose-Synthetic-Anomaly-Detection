"""Compute anomaly maps from an existing SplatPose pose-estimation run.

This script does not train 3DGS or recompute poses.
Existing anomaly maps are protected from accidental overwrites.
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml
from easydict import EasyDict
from torchvision import transforms

from common import io as common_io
from utils_pose_est import ModelHelper, update_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--class-name", default="02Unicorn")
    parser.add_argument(
        "--run-name",
        default="a1_02unicorn_30k_uint8_wsl_pose",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing anomaly_maps.npy",
    )
    args = parser.parse_args()

    root = Path(os.environ["SPLATPOSE_ROOT"])
    run_dir = root / "runs" / args.run_name / args.class_name
    mad_root = root / "data" / "MAD-Sim"
    class_root = mad_root / args.class_name
    output_path = run_dir / "anomaly_maps.npy"

    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Anomaly maps already exist: {output_path}. "
            "Use --overwrite only if replacement is intentional."
        )

    rows = common_io.build_test_index(mad_root, args.class_name)
    if not rows:
        raise RuntimeError("Test index is empty")

    expected_shape = (
        len(rows),
        common_io.EVAL_SIZE,
        common_io.EVAL_SIZE,
    )

    reference_paths = [
        run_dir / "refs" / f"{i:06d}.png"
        for i in range(len(rows))
    ]
    missing_refs = [p for p in reference_paths if not p.is_file()]
    if missing_refs:
        raise FileNotFoundError(
            f"Missing reference renders ({len(missing_refs)}): "
            f"{missing_refs[:5]}"
        )

    image_paths = [class_root / row["image_path"] for row in rows]
    missing_images = [p for p in image_paths if not p.is_file()]
    if missing_images:
        raise FileNotFoundError(
            f"Missing test images ({len(missing_images)}): "
            f"{missing_images[:5]}"
        )

    config_path = Path("PAD_utils") / "config_effnet.yaml"
    with config_path.open(encoding="utf-8") as f:
        config = EasyDict(yaml.load(f, Loader=yaml.FullLoader))

    config = update_config(config)
    model = ModelHelper(config.net).eval().cuda()

    normalize = transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    )
    criterion = torch.nn.MSELoss(reduction="none")

    def load_model_image(path):
        rgb = common_io.load_image(path, size=common_io.EVAL_SIZE)
        chw = torch.from_numpy(np.moveaxis(rgb, 2, 0).copy()).float()
        return normalize(chw).unsqueeze(0).cuda()

    raw_maps = []
    scoring_ms = []

    print("=== ANOMALY SCORING ===", flush=True)
    print("Classe:", args.class_name, flush=True)
    print("Immagini:", len(rows), flush=True)
    print("Output:", output_path, flush=True)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    for index, (image_path, ref_path) in enumerate(
        zip(image_paths, reference_paths)
    ):
        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.inference_mode():
            ref = load_model_image(ref_path)
            rgb = load_model_image(image_path)

            ref_feature = model(ref)
            rgb_feature = model(rgb)

            score = criterion(ref, rgb).sum(1, keepdim=True)

            for layer in range(len(ref_feature)):
                mse = criterion(
                    ref_feature[layer],
                    rgb_feature[layer],
                ).sum(1, keepdim=True)

                score += torch.nn.functional.interpolate(
                    mse,
                    size=common_io.EVAL_SIZE,
                    mode="bilinear",
                    align_corners=False,
                )

        torch.cuda.synchronize()
        scoring_ms.append((time.perf_counter() - start) * 1000.0)
        raw_maps.append(score[0, 0].cpu().numpy().astype(np.float32))

        if (index + 1) % 10 == 0 or index + 1 == len(rows):
            print(
                f"Completate {index + 1}/{len(rows)} immagini",
                flush=True,
            )

    raw_maps = np.stack(raw_maps)

    if raw_maps.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected anomaly map shape: {raw_maps.shape}; "
            f"expected {expected_shape}"
        )

    if not np.isfinite(raw_maps).all():
        raise RuntimeError("Anomaly maps contain NaN or infinite values")

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output appeared during scoring: {output_path}"
        )

    temp_path = output_path.with_name("anomaly_maps.tmp.npy")
    with temp_path.open("wb") as f:
        np.save(f, raw_maps.astype(np.float16))

    os.replace(temp_path, output_path)

    print("=== SCORING COMPLETATO ===", flush=True)
    print("Shape:", raw_maps.shape, flush=True)
    print("Tipo salvato: float16", flush=True)
    print("Tempo medio per immagine (ms):", np.mean(scoring_ms), flush=True)
    print("Anomaly maps:", output_path, flush=True)


if __name__ == "__main__":
    main()
