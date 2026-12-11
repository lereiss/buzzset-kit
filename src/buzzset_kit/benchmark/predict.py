"""SAHI inference over BuzzSet splits, for every seed listed in an eval config.

Writes  <out-dir>/<config name>/seed<k>/<split>.json  (COCO results)
plus a  <split>.run_info.json  with config, versions, hardware and runtime.

Example:
    buzzset-predict --data /path/to/BuzzSet --config configs/eval/rfdetr_large.yaml \
        --splits test --out-dir results/predictions
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import yaml
from tqdm.auto import tqdm

from ..dataset import BuzzSetSF
from ._run_info import collect_run_info, portable_path


def predict_split(dataset: BuzzSetSF, infer, out: Path, data_root: Path, **info) -> None:
    t0 = time.perf_counter()
    preds = []
    for sample in tqdm(dataset, desc=f"{out.parent.parent.name}/{out.parent.name}/{out.stem}"):
        preds.extend(infer.predict_buzzsample(sample))
    elapsed = time.perf_counter() - t0

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(preds))
    out.with_suffix(".run_info.json").write_text(json.dumps(collect_run_info(
        task="predict", annotation_file=portable_path(dataset.annotation_file, data_root), n_images=len(dataset),
        n_predictions=len(preds), seconds_total=round(elapsed, 2),
        seconds_per_image=round(elapsed / max(len(dataset), 1), 4), **info,
    ), indent=2))
    print(f"{len(preds)} predictions -> {out}")


def run():
    p = argparse.ArgumentParser(description="BuzzSet SAHI inference for all seeds of a config.")
    p.add_argument("--data", required=True, type=Path, help="BuzzSet root")
    p.add_argument("--config", required=True, type=Path, help="configs/eval/<model>.yaml")
    p.add_argument("--splits", nargs="+", default=["test"], help="default: test (the paper reports test only)")
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="subset of the config's seeds")
    p.add_argument("--weights", type=Path, default=None, help="override checkpoint (requires one --seeds value)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", type=Path, default=Path("results/predictions"))
    args = p.parse_args()

    from ..inference import SAHIInferencer  # heavy imports, keep --help fast
    from ..weights import get_model_weights

    warnings.filterwarnings("ignore")
    config = yaml.safe_load(args.config.read_text())
    seeds = args.seeds or list(config["weights"])
    if args.weights and len(seeds) != 1:
        p.error("--weights needs exactly one --seeds value")
    datasets = {s: BuzzSetSF(args.data, split=s) for s in args.splits}

    for seed in seeds:
        weights = args.weights or get_model_weights(config["weights"][seed])
        infer = SAHIInferencer.from_config(weights, config, device=args.device)
        for split, ds in datasets.items():
            predict_split(ds, infer, args.out_dir / config["name"] / f"seed{seed}" / f"{split}.json",
                          data_root=args.data, split=split, seed=seed,
                          weights=portable_path(weights), device=args.device,
                          config=config, config_file=portable_path(args.config))


if __name__ == "__main__":
    run()
