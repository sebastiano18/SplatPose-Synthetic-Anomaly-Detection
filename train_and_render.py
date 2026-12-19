"""Reproducible SplatPose run with resumable checkpoints and contract outputs."""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from easydict import EasyDict
from torchvision import transforms

from common import io as common_io
from common import paths
from common import eval as common_eval
from gaussian_splatting.arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_splatting.train import training
from gaussian_splatting.utils.general_utils import safe_state
from pose_estimation import main_pose_estimation
from utils_pose_est import ModelHelper, update_config


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, default=str)
        f.write("\n")
    os.replace(tmp, path)


def _atomic_npy(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, value)
    os.replace(tmp, path)


def _has_files(path):
    return path.is_dir() and any(path.iterdir())


def _metadata(directory, config, status, extra=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    meta_path = directory / "meta.json"
    meta = common_io.validate_meta(directory, config)
    if meta is None:
        meta = common_io.write_meta(directory, **config)
    meta["status"] = status
    meta["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if extra:
        meta.update(extra)
    _atomic_json(meta_path, meta)
    return meta


def _ensure_test_index(mad_root, cls):
    rows = common_io.build_test_index(mad_root, cls)
    if not rows:
        raise RuntimeError(f"Indice test vuoto per {cls}: {mad_root}")
    class_root = Path(mad_root) / cls
    missing_masks = [row["mask_path"] for row in rows
                     if row["mask_path"] and not (class_root / row["mask_path"]).is_file()]
    if missing_masks:
        raise FileNotFoundError(f"Maschere ground truth mancanti per {cls}: {missing_masks[:5]}")
    index_path = Path("results") / "test_index" / f"{cls}.csv"
    if index_path.exists():
        existing = common_io.read_index(index_path)
        if existing != rows:
            raise RuntimeError(f"L'indice presente in {index_path} non corrisponde al MAD-Sim locale")
    else:
        common_io.write_index(index_path, rows)
    return rows


def _get_checkpoint(splat_dir, explicit_path, resume):
    if explicit_path:
        candidate = Path(explicit_path).expanduser().resolve()
        base = Path(splat_dir).resolve()
        if base not in candidate.parents:
            raise ValueError("Il checkpoint di ripresa deve appartenere alla cartella di questa run")
        if not candidate.is_file():
            raise FileNotFoundError(f"Checkpoint non trovato: {candidate}")
        return candidate
    if not resume:
        return None
    candidates = []
    for path in Path(splat_dir).glob("chkpnt*.pth"):
        try:
            iteration = int(path.stem.removeprefix("chkpnt"))
        except ValueError:
            continue
        candidates.append((iteration, path.resolve()))
    return max(candidates)[1] if candidates else None


def _train_splat(args, data_path, splat_dir, start_checkpoint):
    iterations = args.gauss_iters
    save_iterations = sorted(set(i for i in (3000, 7000, 15000, iterations)
                                  if 0 < i <= iterations))
    checkpoint_iterations = sorted(set(i for i in (*args.checkpoint_iterations,)
                                       if 0 < i < iterations))
    if start_checkpoint is None and not checkpoint_iterations:
        checkpoint_iterations = [min(15000, iterations)] if iterations > 1 else []

    training_args = [
        "-w", "--eval", "-s", str(data_path), "-m", str(splat_dir),
        "--iterations", str(iterations), "--sh_degree", "0",
        "--test_iterations", str(min(7000, iterations)), str(iterations),
        "--save_iterations", *[str(x) for x in save_iterations],
        "--checkpoint_iterations", *[str(x) for x in checkpoint_iterations],
    ]
    if start_checkpoint is not None:
        training_args.extend(["--start_checkpoint", str(start_checkpoint)])

    parser = argparse.ArgumentParser(description="3DGS training parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[min(7000, iterations), iterations])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=save_iterations)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=checkpoint_iterations)
    parser.add_argument("--start_checkpoint", type=str, default=None)
    train_args = parser.parse_args(training_args)
    train_args.save_iterations = sorted(set(train_args.save_iterations + [train_args.iterations]))

    print("training args:", training_args)
    print("Optimizing", train_args.model_path)
    safe_state(train_args.quiet, args.seed)
    torch.autograd.set_detect_anomaly(train_args.detect_anomaly)
    t0 = time.perf_counter()
    training(lp.extract(train_args), op.extract(train_args), pp.extract(train_args),
             train_args.test_iterations, train_args.save_iterations,
             train_args.checkpoint_iterations, train_args.start_checkpoint,
             train_args.debug_from)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def _parse_args():
    parser = argparse.ArgumentParser(description="SplatPose 3DGS training and test evaluation")
    parser.add_argument("-k", metavar="K", type=int, default=175, help="pose refinement steps")
    parser.add_argument("-c", "-classname", metavar="CLASS", type=str, default="02Unicorn",
                        choices=paths.CLASSES)
    parser.add_argument("-wandb_config", metavar="WC", type=str, default="None")
    parser.add_argument("-p", "-prefix", metavar="PREFIX", type=str, default="default")
    parser.add_argument("-seed", type=int, default=0)
    parser.add_argument("-gauss_iters", type=int, default=30000)
    parser.add_argument("-wandb", type=int, choices=(0, 1), default=0)
    parser.add_argument("-train", type=int, choices=(0, 1), default=1,
                        help="1 traina 3DGS; 0 riusa lo splat gia salvato")
    parser.add_argument("-v", type=int, default=0, help="salva anche le visualizzazioni diagnostiche")
    parser.add_argument("-data_path", type=str, default=None,
                        help="root MAD-Sim_3dgs; default: $SPLATPOSE_ROOT/data/MAD-Sim_3dgs")
    parser.add_argument("-run_name", type=str, default=None,
                        help="nome univoco run; default: <prefix>_s<seed>")
    parser.add_argument("-checkpoint_iterations", type=int, nargs="+", default=[3000, 7000, 15000],
                        help="checkpoint riprendibili; i PLY ablation si salvano a 3k/7k/15k/finale")
    parser.add_argument("-start_checkpoint", type=str, default=None,
                        help="checkpoint locale della stessa run da cui riprendere")
    parser.add_argument("-resume", action="store_true",
                        help="consente di riprendere una run esistente e saltare gli artefatti pose gia salvati")
    parser.add_argument("-only_train", action="store_true",
                        help="si ferma dopo il training; pose e mappe si fanno poi con pipeline/")
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.gauss_iters <= 0 or args.k <= 0:
        raise ValueError("gauss_iters e k devono essere positivi")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA non disponibile: run fermata prima di creare output")

    data_base_dir = paths.mad_3dgs_dir() if args.data_path is None else Path(args.data_path).expanduser()
    data_path = data_base_dir / args.c
    mad_root = paths.mad_dir()
    if not data_path.is_dir():
        raise FileNotFoundError(f"Dataset 3DGS per {args.c} non trovato: {data_path}")
    if not (mad_root / args.c).is_dir():
        raise FileNotFoundError(f"Dataset MAD-Sim per {args.c} non trovato: {mad_root / args.c}")
    train_transforms = data_path / "transforms_train.json"
    if not train_transforms.is_file():
        raise FileNotFoundError(f"Manca {train_transforms}")
    n_views = len(json.loads(train_transforms.read_text(encoding="utf-8"))["frames"])
    run_name = args.run_name or f"{args.p}_s{args.seed}"
    if not run_name or any(ch in run_name for ch in "/\\\\"):
        raise ValueError("run_name deve essere un nome semplice, senza separatori di directory")

    splat_dir = paths.splat_dir(run_name, args.c)
    run_dir = paths.run_dir(run_name, args.c)
    resume = args.resume or args.start_checkpoint is not None
    if not resume and (_has_files(splat_dir) or _has_files(run_dir)):
        raise FileExistsError(
            f"Output gia esistente per {run_name}/{args.c}. Scegli un run_name nuovo o passa -resume."
        )
    if resume and not (splat_dir.exists() or run_dir.exists()):
        raise FileNotFoundError("-resume richiesto ma non esistono artefatti della run")
    if resume:
        for directory in (splat_dir, run_dir):
            meta_path = directory / "meta.json"
            if not directory.is_dir():
                raise FileNotFoundError(
                    f"Directory necessaria al resume mancante: {directory}"
                )
            if not meta_path.is_file():
                raise RuntimeError(
                    f"Resume non sicuro: metadati mancanti in {meta_path}"
                )
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                raise RuntimeError(
                    f"Metadati non leggibili in {meta_path}: {exc}"
                ) from exc
            if not isinstance(meta, dict) or not meta.get("status"):
                raise RuntimeError(
                    f"Metadati incompleti o non validi in {meta_path}"
                )
            if meta["status"] == "complete":
                raise RuntimeError(
                    f"Run gia completa in {directory}; usare un run_name nuovo per un nuovo esperimento"
                )

    rows = _ensure_test_index(mad_root, args.c)
    run_dir.mkdir(parents=True, exist_ok=True)
    run_index = run_dir / "test_index.csv"
    if run_index.exists():
        if common_io.read_index(run_index) != rows:
            raise RuntimeError(f"L'indice presente in {run_index} non corrisponde al MAD-Sim locale")
    else:
        common_io.write_index(run_index, rows)
    base_config = {
        "run": run_name,
        "class": args.c,
        "gauss_iters": args.gauss_iters,
        "k": args.k,
        "n_views": n_views,
        "seed": args.seed,
        "wandb": bool(args.wandb),
        "data_path": str(data_path.resolve()),
        "mad_root": str(mad_root.resolve()),
    }
    # Validate both sides before changing either metadata file.
    common_io.validate_meta(splat_dir, base_config)
    common_io.validate_meta(run_dir, base_config)
    _metadata(splat_dir, base_config, "started")
    _metadata(run_dir, base_config, "started")

    final_ply = paths.splat_ply(run_name, args.c, args.gauss_iters)
    train_seconds = 0.0
    should_train = args.train == 1 and not final_ply.is_file()
    if args.train == 0 and not final_ply.is_file():
        raise FileNotFoundError(f"-train 0 ma manca lo splat finale: {final_ply}")
    if should_train:
        checkpoint = _get_checkpoint(splat_dir, args.start_checkpoint, resume)
        if resume and checkpoint is None:
            raise FileNotFoundError(
                f"Ripresa richiesta ma nessun chkpnt*.pth trovato in {splat_dir}; "
                "se lo splat finale esiste, usa -train 0 -resume."
            )
        _metadata(splat_dir, base_config, "training")
        _metadata(run_dir, base_config, "training")
        print("Dataset 3DGS:", data_path)
        print("Run:", run_name)
        print("Splat output:", splat_dir)
        train_seconds = _train_splat(args, data_path, splat_dir, checkpoint)
        if not final_ply.is_file():
            raise RuntimeError(f"Training terminato ma lo splat finale non esiste: {final_ply}")
    else:
        print("Training 3DGS saltato; splat finale presente:", final_ply)
    _metadata(splat_dir, base_config, "training_complete", {"train_seconds": train_seconds})
    if args.only_train:
        _metadata(run_dir, base_config, "training_complete", {"train_seconds": train_seconds})
        print("Splat:", splat_dir)
        return
    _metadata(run_dir, base_config, "pose_running", {"train_seconds": train_seconds})

    result = main_pose_estimation(
        cur_class=args.c, model_dir_location=splat_dir, k=args.k, verbose=args.v != 0,
        data_dir=mad_root, iteration=args.gauss_iters, return_details=True,
        artifact_dir=run_dir, resume=resume,
    )
    test_images, reference_images, all_labels, gt_masks, _, pose_details = result
    _atomic_npy(run_dir / "coarse_poses.npy", pose_details["coarse_poses"])
    _atomic_npy(run_dir / "est_poses.npy", pose_details["est_poses"])
    _metadata(splat_dir, base_config, "poses_complete")
    _metadata(run_dir, base_config, "poses_complete")

    with (Path("PAD_utils") / "config_effnet.yaml").open(encoding="utf-8") as f:
        mad_config = EasyDict(yaml.load(f, Loader=yaml.FullLoader))
    mad_config = update_config(mad_config)
    model = ModelHelper(mad_config.net).eval().cuda()
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    criterion = torch.nn.MSELoss(reduction="none")

    def load_model_image(path):
        rgb = common_io.load_image(path, size=common_io.EVAL_SIZE)
        chw = torch.from_numpy(np.moveaxis(rgb, 2, 0).copy()).float()
        return normalize(chw).unsqueeze(0).cuda()

    raw_maps, scoring_ms = [], []
    for row_index, row in enumerate(rows):
        image_path = mad_root / args.c / row["image_path"]
        ref_path = run_dir / "refs" / f"{row_index:06d}.png"
        if not image_path.is_file() or not ref_path.is_file():
            raise FileNotFoundError(f"Input o render mancante: {image_path} / {ref_path}")
        torch.cuda.synchronize()
        score_start = time.perf_counter()
        with torch.no_grad():
            ref = load_model_image(ref_path)
            rgb = load_model_image(image_path)
            ref_feature = model(ref)
            rgb_feature = model(rgb)
            score = criterion(ref, rgb).sum(1, keepdim=True)
            for layer in range(len(ref_feature)):
                mse = criterion(ref_feature[layer], rgb_feature[layer]).sum(1, keepdim=True)
                score += torch.nn.functional.interpolate(mse, size=common_io.EVAL_SIZE,
                                                         mode="bilinear", align_corners=False)
        torch.cuda.synchronize()
        scoring_ms.append((time.perf_counter() - score_start) * 1000.0)
        raw_maps.append(score[0, 0].cpu().numpy().astype(np.float32))

    raw_maps = np.stack(raw_maps)
    if raw_maps.shape != (len(rows), common_io.EVAL_SIZE, common_io.EVAL_SIZE):
        raise RuntimeError(f"Shape mappe inattesa: {raw_maps.shape}")
    common_io.save_maps(run_dir / "anomaly_maps.npy", raw_maps)
    masks = np.stack([
        common_io.load_mask((mad_root / args.c / row["mask_path"]) if row["mask_path"] else None,
                            size=common_io.EVAL_SIZE)
        for row in rows
    ])
    defect_types = [row["defect_type"] for row in rows]
    metrics = common_eval.evaluate(raw_maps, masks, defect_types)
    metrics_payload = {
        "run": run_name,
        "class": args.c,
        "gauss_iters": args.gauss_iters,
        "k": args.k,
        "seed": args.seed,
        "n_views": n_views,
        "metrics": metrics,
    }
    _atomic_json(run_dir / "metrics.json", metrics_payload)
    _atomic_json(run_dir / "times.json", {
        "train_seconds": train_seconds,
        "coarse_ms": pose_details["coarse_ms"].tolist(),
        "refinement_ms": pose_details["refinement_ms"].tolist(),
        "scoring_ms": scoring_ms,
    })

    results_csv = Path("results") / "p1_reproduction.csv"
    existing = common_eval.read_results(results_csv) if results_csv.is_file() else []
    duplicate = any(
        row.get("class") == args.c and row.get("setting") == run_name
        and row.get("value") == str(args.gauss_iters) and row.get("seed") == str(args.seed)
        for row in existing
    )
    if not duplicate:
        common_eval.append_results(results_csv, args.c, run_name, args.gauss_iters, args.seed, metrics)

    if args.wandb:
        import wandb
        run = wandb.init(project=args.p, config=base_config, name=f"{run_name}_{args.c}")
        wandb.log({"image_auroc": metrics["image_auroc"],
                   "pixel_auroc": metrics["pixel_auroc"],
                   "aupro": metrics.get("aupro"),
                   "train_seconds": train_seconds})
        run.finish()

    summary = {key: metrics[key] for key in ("image_auroc", "pixel_auroc", "aupro", "n") if key in metrics}
    _metadata(splat_dir, base_config, "complete", {"metrics": summary})
    _metadata(run_dir, base_config, "complete", {"metrics": summary})
    print("Artifacts:", run_dir)
    print("Image AUROC:", metrics["image_auroc"])
    print("Pixel AUROC:", metrics["pixel_auroc"])
    print("AUPRO:", metrics.get("aupro"))
    print("RUN COMPLETE")


if __name__ == "__main__":
    main()
