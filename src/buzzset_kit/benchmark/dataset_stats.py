"""Dataset statistics for the Data Records section.

Per split: videos, frames, keyframes, empty keyframes, boxes per class,
boxes per keyframe, and box sizes in COCO size buckets (small < 32^2 <=
medium < 96^2 <= large).

Example:
    buzzset-stats /path/to/BuzzSet --splits train valid test -o results/dataset_stats
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SMALL, MEDIUM = 32 ** 2, 96 ** 2


def _is_keyframe(img: dict) -> bool:
    if "is_keyframe" in img:
        return bool(img["is_keyframe"])
    return bool(img.get("attributes", {}).get("is_keyframe", False))


def split_stats(coco: dict) -> tuple[dict, dict]:
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    keyframes = [i for i in coco["images"] if _is_keyframe(i)]
    kf_ids = {i["id"] for i in keyframes}
    anns = [a for a in coco.get("annotations", []) if a["image_id"] in kf_ids]

    per_kf = Counter(a["image_id"] for a in anns)
    n_per_kf = np.array([per_kf.get(i, 0) for i in kf_ids]) if kf_ids else np.zeros(0)

    per_class = defaultdict(lambda: {"boxes": 0, "small": 0, "medium": 0, "large": 0, "areas": []})
    for a in anns:
        name = cats.get(a["category_id"], str(a["category_id"]))
        w, h = a["bbox"][2], a["bbox"][3]
        area = w * h
        d = per_class[name]
        d["boxes"] += 1
        d["small" if area < SMALL else "medium" if area < MEDIUM else "large"] += 1
        d["areas"].append(area)

    summary = {
        "videos": len({i.get("video_id") for i in coco["images"]}),
        "frames": len(coco["images"]),
        "keyframes": len(keyframes),
        "empty_keyframes": int((n_per_kf == 0).sum()),
        "boxes": len(anns),
        "boxes_per_keyframe_mean": float(n_per_kf.mean()) if n_per_kf.size else 0.0,
        "boxes_per_keyframe_max": int(n_per_kf.max()) if n_per_kf.size else 0,
        "per_class": {},
    }
    ordered = [cats[k] for k in sorted(cats) if cats[k] in per_class]
    ordered += [n for n in per_class if n not in ordered]  # ids missing from categories
    for name in ordered:
        d = per_class[name]
        areas = np.array(d["areas"])
        summary["per_class"][name] = {
            "boxes": d["boxes"],
            "small": d["small"], "medium": d["medium"], "large": d["large"],
            "median_side_px": float(np.median(np.sqrt(areas))),
        }
    raw = {"n_per_kf": n_per_kf, "areas": {n: np.array(d["areas"]) for n, d in per_class.items()}}
    return summary, raw



def run():
    p = argparse.ArgumentParser(description="BuzzSet dataset statistics.")
    p.add_argument("buzzset_path", type=Path, help="root containing annotations/<split>.json")
    p.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    p.add_argument("-o", "--output", type=Path, required=True)
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    summaries, raws = {}, {}
    for split in args.splits:
        f = args.buzzset_path / "annotations" / f"{split}.json"
        if not f.exists():
            print(f"[stats] skipping {split}: {f} not found")
            continue
        summaries[split], raws[split] = split_stats(json.loads(f.read_text()))

    (args.output / "dataset_stats.json").write_text(json.dumps(summaries, indent=2))

    with (args.output / "per_class.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "class", "boxes", "small", "medium", "large", "median_side_px"])
        for split, s in summaries.items():
            for name, d in s["per_class"].items():
                w.writerow([split, name, d["boxes"], d["small"], d["medium"], d["large"],
                            f"{d['median_side_px']:.1f}"])

    for split, s in summaries.items():
        print(f"{split:>14}: {s['videos']} videos, {s['keyframes']} keyframes, {s['boxes']} boxes "
              f"({s['empty_keyframes']} empty keyframes)")
    print(f"-> {args.output}")


if __name__ == "__main__":
    run()
