"""COCO mAP@.5 and mAP@[.5:.95] overall, per class and per COCO size (small/medium/large).

Only keyframes are evaluated (the only annotated frames). Standard pycocotools
settings: maxDets=100, areas small < 32^2 <= medium < 96^2 <= large.

    buzzset-eval --gt BuzzSet/annotations/valid.json --pred preds.json [-o scores.json]

    from buzzset_kit.evaluation import evaluate
    scores = evaluate("annotations/valid.json", "preds.json")
    scores["bee"]["mAP50"], scores["small"]["mAP50_95"], scores["all"]["mAP50"]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

METRICS = ("mAP50", "mAP50_95")
SIZES = ("small", "medium", "large")


def _mean(p: np.ndarray) -> float | None:
    p = p[p > -1]  # -1 = no ground truth in this bucket
    return float(p.mean()) if p.size else None


def evaluate(gt_file: str | Path, pred: str | Path | list[dict]) -> dict[str, dict[str, float | None]]:
    """Return {group: {"mAP50": x, "mAP50_95": y}} for group in all, <class names>, small, medium, large."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    preds = json.loads(Path(pred).read_text()) if not isinstance(pred, list) else pred
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_file))
        img_ids = [i for i, im in gt.imgs.items() if im.get("is_keyframe", True)]
        keep = set(img_ids)
        preds = [p for p in preds if p["image_id"] in keep]
        cats = gt.loadCats(gt.getCatIds())
        if not preds:
            return {g: {m: 0.0 for m in METRICS} for g in ["all", *(c["name"] for c in cats), *SIZES]}
        ev = COCOeval(gt, gt.loadRes(preds), "bbox")
        ev.params.imgIds = img_ids
        ev.evaluate()
        ev.accumulate()

    # precision: [IoU thr (10), recall (101), class, area (all/S/M/L), maxDets]; maxDets=100 is last
    prec = ev.eval["precision"][..., -1]
    area = {lbl: i for i, lbl in enumerate(ev.params.areaRngLbl)}

    def row(p: np.ndarray) -> dict[str, float | None]:  # p: [IoU, recall, class]
        return {"mAP50": _mean(p[0]), "mAP50_95": _mean(p)}

    scores = {"all": row(prec[:, :, :, area["all"]])}
    for k, c in enumerate(cats):
        scores[c["name"]] = row(prec[:, :, k : k + 1, area["all"]])
    for s in SIZES:
        scores[s] = row(prec[:, :, :, area[s]])
    return scores


def format_scores(scores: dict) -> str:
    lines = [f"{'':<12}{'mAP@.5':>10}{'mAP@.5:.95':>12}"]
    for g, s in scores.items():
        lines.append(f"{g:<12}" + "".join(f"{'--' if s[m] is None else f'{s[m]:.4f}':>{w}}"
                                          for m, w in zip(METRICS, (10, 12))))
    return "\n".join(lines)


def run():
    p = argparse.ArgumentParser(description="BuzzSet COCO mAP (overall / per class / per size).")
    p.add_argument("--gt", required=True, type=Path, help="BuzzSet annotations/<split>.json")
    p.add_argument("--pred", required=True, type=Path, help="COCO results json")
    p.add_argument("-o", "--output", type=Path, default=None, help="optional scores .json")
    args = p.parse_args()

    scores = evaluate(args.gt, args.pred)
    print(format_scores(scores))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    run()
