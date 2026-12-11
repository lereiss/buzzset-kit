"""Train RF-DETR Large or YOLO26x on tiled keyframe-only BuzzSet from the configs in configs/training/.

One config per model and seed. buzzset-train only sets the machine-specific paths
(dataset, output) and the GPUs. Both models are trained on the same 640 px tiles, from their
COCO checkpoints, with lr 1e-5 and batch 24 per GPU without accumulation. Each run trains with
DDP on all GPUs in CUDA_VISIBLE_DEVICES, so the effective batch is 24 x number of GPUs.

Data preparation (one-time, not part of the training run):
    buzzset-tile <BuzzSet> work/tiled_640
    buzzset-convert_to work/tiled_640 work/tiled_640_rfdetr --format rfdetr
    buzzset-convert_to work/tiled_640 work/tiled_640_yolo   --format yolo

Then:
    CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 buzzset-train --config configs/training/rfdetr/seed0.yaml \
        --data work/tiled_640_rfdetr --output work/runs/rfdetr_large_seed0

    CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 buzzset-train --config configs/training/yolo/seed0.yaml \
        --data work/tiled_640_yolo --output work/runs/yolo26x_seed0
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import yaml

from ._run_info import collect_run_info, portable_path


def train_rfdetr(cfg: dict, data: Path, output: Path, model: str, n_gpus: int) -> dict:
    """PyTorch Lightning DDP: batch_size is per GPU, one process per visible GPU."""
    import rfdetr

    if not (data / "train" / "_annotations.coco.json").exists():
        raise FileNotFoundError(f"{data} is not an rfdetr dataset; create it with buzzset-convert_to --format rfdetr")
    cfg = {**cfg, "dataset_dir": str(data), "output_dir": str(output), "devices": n_gpus,
           "strategy": "ddp_find_unused_parameters_true" if n_gpus > 1 else "auto"}
    getattr(rfdetr, model)().train(**cfg)
    return {"gpus": n_gpus, "batch_per_gpu": cfg["batch_size"],
            "effective_batch": cfg["batch_size"] * n_gpus * cfg.get("grad_accum_steps", 1)}


def train_yolo(cfg: dict, data: Path, output: Path, n_gpus: int) -> dict:
    """Standard Ultralytics training on the YOLO-format tiles (images/ + labels/ + data.yaml).

    The config's batch is per GPU. Ultralytics takes the total batch and splits it over the GPUs,
    and accumulates round(nbs / batch) batches; nbs = batch gives no accumulation.
    """
    from ultralytics import YOLO

    if not (data / "data.yaml").exists():
        raise FileNotFoundError(f"{data / 'data.yaml'} missing; create it with buzzset-convert_to --format yolo")
    per_gpu = cfg["batch"]
    cfg = {**cfg, "data": str((data / "data.yaml").resolve()),
           "project": str(output.parent.resolve()), "name": output.name, "exist_ok": True,
           "batch": per_gpu * n_gpus, "nbs": per_gpu * n_gpus,
           "device": ",".join(str(i) for i in range(n_gpus))}  # torch indices of the visible GPUs
    model = YOLO(cfg.pop("model"))
    model.train(**cfg)

    # Ultralytics halves the batch on CUDA out-of-memory and keeps training; a smaller batch is a
    # different training run than the config describes.
    used = getattr(model.trainer, "batch_size", cfg["batch"])
    if used != cfg["batch"]:
        print(f"WARNING: Ultralytics reduced the batch from {cfg['batch']} to {used} (GPU memory). "
              f"This run does not use the configured setting; use a GPU with more memory.")
    return {"gpus": n_gpus, "batch_per_gpu": per_gpu, "effective_batch": cfg["batch"],
            "batch_configured": cfg["batch"], "batch_used": used, "device": cfg["device"]}


def run():
    p = argparse.ArgumentParser(description="Train RF-DETR / YOLO26 on tiled BuzzSet.")
    p.add_argument("--config", required=True, type=Path,
                   help="configs/training/rfdetr/seed*.yaml or configs/training/yolo/seed*.yaml")
    p.add_argument("--data", required=True, type=Path, help="tiled dataset in rfdetr or yolo layout")
    p.add_argument("--output", required=True, type=Path, help="run directory")
    p.add_argument("--model", default="RFDETRLarge", help="rfdetr class (RF-DETR only)")
    args = p.parse_args()

    import torch
    n_gpus = torch.cuda.device_count()  # all GPUs in CUDA_VISIBLE_DEVICES
    if n_gpus < 1:
        p.error("no CUDA GPU visible; select the GPUs with CUDA_VISIBLE_DEVICES")

    # FullLoader: the rfdetr config stores augmentation ranges as !!python/tuple
    cfg = yaml.load(args.config.read_text(), Loader=yaml.FullLoader)
    framework = "yolo" if "imgsz" in cfg else "rfdetr"
    args.output.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if framework == "rfdetr":
        extra = train_rfdetr(cfg, args.data, args.output, args.model, n_gpus)
    else:
        extra = train_yolo(cfg, args.data, args.output, n_gpus)
    elapsed = time.perf_counter() - t0
    if int(os.environ.get("LOCAL_RANK", 0)) != 0:  # RF-DETR DDP re-runs this script once per extra GPU
        return

    info = collect_run_info(task="train", framework=framework, config_file=portable_path(args.config), config=cfg,
                            dataset_dir=portable_path(args.data), hours_total=round(elapsed / 3600, 2), **extra)
    (args.output / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(f"Training finished in {elapsed / 3600:.2f} h -> {args.output}")


if __name__ == "__main__":
    run()
