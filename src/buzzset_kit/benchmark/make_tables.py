"""Evaluate all predictions and report mean ± std over seeds.

Reads  <results>/predictions/<model>/seed<k>/<split>.json  (from buzzset-predict),
evaluates each against <BuzzSet>/annotations/<split>.json and writes
    <results>/tables/scores_per_seed.csv   one row per model/split/seed/group
    <results>/tables/benchmark.md          mean ± std (sample std, ddof=1) per model/split

Example:
    buzzset-tables --data /path/to/BuzzSet results
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..evaluation.coco_map import METRICS, evaluate

METRIC_LABEL = {"mAP50": "mAP@.5", "mAP50_95": "mAP@[.5:.95]"}


def _fmt(vals: list[float], scale: float) -> str:
    v = np.array([x for x in vals if x is not None], dtype=float) * scale
    if not v.size:
        return "--"
    return f"{v.mean():.1f} ± {v.std(ddof=1):.1f}" if v.size > 1 else f"{v[0]:.1f}"


def run():
    p = argparse.ArgumentParser(description="BuzzSet benchmark table: mean ± std over seeds.")
    p.add_argument("results_dir", type=Path, help="e.g. results")
    p.add_argument("--data", required=True, type=Path, help="BuzzSet root (for annotations/<split>.json)")
    args = p.parse_args()

    pred_files = sorted((args.results_dir / "predictions").glob("*/seed*/*.json"))
    pred_files = [f for f in pred_files if not f.name.endswith(".run_info.json")]
    if not pred_files:
        raise SystemExit(f"No predictions under {args.results_dir / 'predictions'}")

    # (model, split) -> group -> metric -> [value per seed]
    agg: dict[tuple, dict] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    rows = []
    for f in pred_files:
        model, seed, split = f.parent.parent.name, f.parent.name.removeprefix("seed"), f.stem
        scores = evaluate(args.data / "annotations" / f"{split}.json", f)
        print(f"{model:<16} seed {seed:<4} {split:<16} mAP@.5 {scores['all']['mAP50']:.4f}  "
              f"mAP@[.5:.95] {scores['all']['mAP50_95']:.4f}")
        for group, s in scores.items():
            rows.append({"model": model, "split": split, "seed": seed, "group": group, **s})
            for m in METRICS:
                agg[(model, split)][group][m].append(s[m])

    out = args.results_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scores_per_seed.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "split", "seed", "group", *METRICS])
        w.writeheader()
        w.writerows(rows)

    md = ["# BuzzSet benchmark (SAHI, keyframes)", "",
          "Values in %, mean ± sample std over training seeds.", ""]
    for split in sorted({s for _, s in agg}):
        for m in METRICS:
            models = [k for k in agg if k[1] == split]
            groups = list(agg[models[0]])
            md += [f"## {split} — {METRIC_LABEL[m]}", "",
                   "| model | n | " + " | ".join(groups) + " |",
                   "|---|---|" + "---|" * len(groups)]
            for key in sorted(models):
                n = len(agg[key]["all"][m])
                md.append(f"| {key[0]} | {n} | " + " | ".join(_fmt(agg[key][g][m], 100) for g in groups) + " |")
            md.append("")
    (out / "benchmark.md").write_text("\n".join(md))
    print("\n" + "\n".join(md))
    print(f"-> {out / 'benchmark.md'}, {out / 'scores_per_seed.csv'}")


if __name__ == "__main__":
    run()
