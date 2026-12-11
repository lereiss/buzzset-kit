"""Tile BuzzSet keyframes into square crops for training (640 px for both RF-DETR Large and
YOLO26x, 50 px overlap, boxes kept if >= 20 % of their area lies inside the tile, tiles
without boxes dropped).

Reads BuzzSet (annotations/{split}.json + videos/). The output keeps the flat
per-split layout used for training, which buzzset-convert_to reads as well:
    <out>/annotations/{split}.json      (every tile is an is_keyframe image)
    <out>/{split}/*.jpg

    buzzset-tile /path/to/BuzzSet work/tiled_640
    buzzset-convert_to work/tiled_640 work/tiled_640_rfdetr --format rfdetr
    buzzset-convert_to work/tiled_640 work/tiled_640_yolo   --format yolo
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image
from tqdm.auto import tqdm

from ..dataset import image_root
from .convert_to import SPLITS, _is_keyframe


def tile_positions(size: int, tile: int, overlap: int) -> list[int]:
    """Start offsets along one axis; the last tile is shifted back to end at the border."""
    if size <= tile:
        return [0]
    stride = tile - overlap
    pos = list(range(0, size - tile, stride)) + [size - tile]
    return sorted(set(pos))


def clip_box(box: list[float], tx: int, ty: int, tile: int, min_area_ratio: float) -> list[float] | None:
    x, y, w, h = box
    x1, y1 = max(x, tx), max(y, ty)
    x2, y2 = min(x + w, tx + tile), min(y + h, ty + tile)
    if x2 <= x1 or y2 <= y1:
        return None
    if w * h > 0 and (x2 - x1) * (y2 - y1) / (w * h) < min_area_ratio:
        return None
    return [x1 - tx, y1 - ty, x2 - x1, y2 - y1]


def tile_split(src: Path, dst: Path, split: str, tile: int, overlap: int, min_area_ratio: float,
               keep_empty: bool) -> None:
    coco = json.loads((src / "annotations" / f"{split}.json").read_text())
    anns_by_img = defaultdict(list)
    for a in coco.get("annotations", []):
        anns_by_img[a["image_id"]].append(a)

    src_images = image_root(src, split)
    (dst / split).mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    for img in tqdm([i for i in coco["images"] if _is_keyframe(i)], desc=f"tile {split}"):
        im = Image.open(src_images / img["file_name"]).convert("RGB")
        if im.width < tile or im.height < tile:  # pad small images (top-left aligned)
            padded = Image.new("RGB", (max(im.width, tile), max(im.height, tile)))
            padded.paste(im)
            im = padded
        stem = Path(img["file_name"]).with_suffix("").as_posix().replace("/", "__")
        k = 0
        for ty in tile_positions(im.height, tile, overlap):
            for tx in tile_positions(im.width, tile, overlap):
                boxes = [(a, b) for a in anns_by_img[img["id"]]
                         if (b := clip_box(a["bbox"], tx, ty, tile, min_area_ratio)) is not None]
                if boxes or keep_empty:
                    image_id = len(images) + 1
                    name = f"{stem}_tile{k:04d}.jpg"
                    im.crop((tx, ty, tx + tile, ty + tile)).save(dst / split / name, quality=100)
                    images.append({"id": image_id, "file_name": name, "width": tile, "height": tile,
                                   "is_keyframe": True, "source_image_id": img["id"], "offset": [tx, ty]})
                    for a, b in boxes:
                        annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                            "category_id": a["category_id"], "bbox": b,
                                            "area": b[2] * b[3], "iscrowd": a.get("iscrowd", 0)})
                k += 1

    (dst / "annotations").mkdir(parents=True, exist_ok=True)
    (dst / "annotations" / f"{split}.json").write_text(json.dumps(
        {"images": images, "annotations": annotations, "categories": coco["categories"]}))
    print(f"[tile/{split}] {len(images)} tiles, {len(annotations)} boxes")


def run():
    p = argparse.ArgumentParser(description="Tile BuzzSet keyframes for training.")
    p.add_argument("buzzset_path", type=Path)
    p.add_argument("output_dir", type=Path)
    p.add_argument("--tile", type=int, default=640, help="tile size in px")
    p.add_argument("--overlap", type=int, default=50, help="overlap between tiles in px")
    p.add_argument("--min-area-ratio", type=float, default=0.2, help="min visible fraction of a box to keep it")
    p.add_argument("--keep-empty", action="store_true", help="also keep tiles without boxes")
    p.add_argument("--splits", nargs="+", default=SPLITS)
    args = p.parse_args()

    for split in args.splits:
        if not (args.buzzset_path / "annotations" / f"{split}.json").exists():
            print(f"[tile/{split}] skipping (no annotations/{split}.json)")
            continue
        tile_split(args.buzzset_path, args.output_dir, split, args.tile, args.overlap,
                   args.min_area_ratio, args.keep_empty)


if __name__ == "__main__":
    run()
