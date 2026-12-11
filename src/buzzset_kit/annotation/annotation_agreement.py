"""Double-annotation agreement between a Dataset-COCO file (A) and the second annotation pass (B).

B is fixed to the second annotation of the validation set released with the paper
(data/second_annotation_validation_set.json). Objects are matched
class-agnostically per image (Hungarian assignment, IoU >= threshold), then

  * the inter-annotator confusion matrix over matched pairs + Cohen's kappa
  * the IoU agreement histogram of the matched pairs

are written to results/annotation_agreement/.

    buzzset-agreement /path/to/BuzzSet/annotations/valid.json
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

REL_COCO_B = Path("data") / "second_annotation_validation_set.json"


def _repo_root():
    """Repository root: the current folder first, then the source checkout."""
    for root in (Path.cwd(), Path(__file__).resolve().parents[3]):
        if (root / REL_COCO_B).is_file():
            return root
    return Path.cwd()


ROOT = _repo_root()
COCO_B = ROOT / REL_COCO_B
OUT_DIR = ROOT / "results" / "annotation_agreement"

NAME_A, NAME_B = "A", "B"

# COCO size convention, applied to the geometric mean sqrt(area_A * area_B)
SIZE_BINS = [
    ("Small", 0.0, 32 ** 2),
    ("Medium", 32 ** 2, 96 ** 2),
    ("Large", 96 ** 2, float("inf")),
]
BIN_NAMES = [b[0] for b in SIZE_BINS]
HIST_COLORS = ["#a6cee3", "#4878a8", "#1f3b57"]  # Small, Medium, Large


# --------------------------------------------------------------- loading --
def load_coco(path, skip_crowd=True):
    with open(path, "r") as fh:
        data = json.load(fh)

    cats = {c["id"]: c["name"] for c in data.get("categories", [])}
    cat_order = [c["name"] for c in data.get("categories", [])]
    images = {im["id"]: im for im in data.get("images", [])}

    anns, n_skipped = defaultdict(list), 0
    for a in data.get("annotations", []):
        if not a.get("bbox") or (skip_crowd and a.get("iscrowd", 0) == 1):
            n_skipped += 1
            continue
        anns[a["image_id"]].append(a)

    return dict(cats=cats, cat_order=cat_order, images=images, anns=anns, n_skipped=n_skipped)


def image_key(im, how):
    # images are aligned across the two files by file name (or by id)
    if how == "file_name" and im.get("file_name"):
        return os.path.basename(im["file_name"])
    return im["id"]


# -------------------------------------------------------------- geometry --
def xywh_to_xyxy(boxes):
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    out = b.copy()
    out[:, 2] = b[:, 0] + b[:, 2]
    out[:, 3] = b[:, 1] + b[:, 3]
    return out


def pairwise_iou(boxes_a, boxes_b):
    na, nb = len(boxes_a), len(boxes_b)
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=float)
    A_, B_ = xywh_to_xyxy(boxes_a), xywh_to_xyxy(boxes_b)
    x1 = np.maximum(A_[:, None, 0], B_[None, :, 0])
    y1 = np.maximum(A_[:, None, 1], B_[None, :, 1])
    x2 = np.minimum(A_[:, None, 2], B_[None, :, 2])
    y2 = np.minimum(A_[:, None, 3], B_[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(A_[:, 2] - A_[:, 0], 0, None) * np.clip(A_[:, 3] - A_[:, 1], 0, None)
    area_b = np.clip(B_[:, 2] - B_[:, 0], 0, None) * np.clip(B_[:, 3] - B_[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def bbox_area(bbox):
    return float(bbox[2]) * float(bbox[3])


def size_bin(area):
    for name, lo, hi in SIZE_BINS:
        if lo <= area < hi:
            return name
    return SIZE_BINS[-1][0]


# -------------------------------------------------------------- matching --
def match_image(anns_a, anns_b, cats_a, cats_b, thr):
    """Class-agnostic Hungarian matching; pairs below `thr` are dissolved."""
    iou = pairwise_iou([a["bbox"] for a in anns_a], [b["bbox"] for b in anns_b])
    pairs, used_a, used_b = [], set(), set()
    if iou.size:
        rows, cols = linear_sum_assignment(-iou)
        for i, j in zip(rows, cols):
            if iou[i, j] < thr:
                continue
            used_a.add(int(i))
            used_b.add(int(j))
            a, b = anns_a[i], anns_b[j]
            geo = float(np.sqrt(max(bbox_area(a["bbox"]), 0.0) * max(bbox_area(b["bbox"]), 0.0)))
            pairs.append(dict(
                iou=float(iou[i, j]),
                cls_a=cats_a.get(a["category_id"], str(a["category_id"])),
                cls_b=cats_b.get(b["category_id"], str(b["category_id"])),
                bin=size_bin(geo),
            ))
    n_only_a = len(anns_a) - len(used_a)
    n_only_b = len(anns_b) - len(used_b)
    return pairs, n_only_a, n_only_b


def match_all(A, B, thr, match_by="file_name", include_unpaired=True):
    keys_a = {image_key(im, match_by): iid for iid, im in A["images"].items()}
    keys_b = {image_key(im, match_by): iid for iid, im in B["images"].items()}
    common = set(keys_a) & set(keys_b)
    only_a, only_b = set(keys_a) - common, set(keys_b) - common
    print(f"images in both: {len(common)} | only in {NAME_A}: {len(only_a)} | only in {NAME_B}: {len(only_b)}")

    keys = sorted(common, key=str)
    if include_unpaired:
        keys += sorted(only_a | only_b, key=str)

    pairs, miss_a, miss_b = [], 0, 0
    for key in keys:
        aa = A["anns"].get(keys_a[key], []) if key in keys_a else []
        bb = B["anns"].get(keys_b[key], []) if key in keys_b else []
        p, ma, mb = match_image(aa, bb, A["cats"], B["cats"], thr)
        pairs += p
        miss_a += ma
        miss_b += mb
    return pairs, miss_a, miss_b


# ------------------------------------------------------- class agreement --
def confusion(pairs, classes):
    idx = {c: i for i, c in enumerate(classes)}
    M = np.zeros((len(classes), len(classes)), dtype=int)
    for p in pairs:
        if p["cls_a"] in idx and p["cls_b"] in idx:
            M[idx[p["cls_a"]], idx[p["cls_b"]]] += 1
    return M


def cohen_kappa(M):
    n = M.sum()
    if n == 0:
        return float("nan")
    po = np.trace(M) / n
    pe = float((M.sum(1) / n) @ (M.sum(0) / n))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def format_confusion(M, classes):
    """Plain-text confusion matrix with row/column totals."""
    row_names = [f"{NAME_A}:{c}" for c in classes] + ["Total"]
    col_names = [f"{NAME_B}:{c}" for c in classes] + ["Total"]
    body = np.zeros((len(classes) + 1, len(classes) + 1), dtype=int)
    body[:-1, :-1] = M
    body[:-1, -1] = M.sum(1)
    body[-1, :-1] = M.sum(0)
    body[-1, -1] = M.sum()

    w0 = max(len(r) for r in row_names)
    widths = [max(len(c), len(str(body[:, j].max()))) for j, c in enumerate(col_names)]
    lines = [" " * w0 + "  " + "  ".join(c.rjust(w) for c, w in zip(col_names, widths))]
    for r, row in zip(row_names, body):
        lines.append(r.ljust(w0) + "  " + "  ".join(str(v).rjust(w) for v, w in zip(row, widths)))
    return "\n".join(lines)


def write_confusion_csv(path, M, classes):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([f"{NAME_A} \\ {NAME_B}"] + list(classes) + ["Total"])
        for c, row in zip(classes, M):
            w.writerow([c] + row.tolist() + [int(row.sum())])
        w.writerow(["Total"] + M.sum(0).tolist() + [int(M.sum())])


# ------------------------------------------------------------- histogram --
def plot_iou_histogram(pairs, miss_a, miss_b, thr, out_png, n_bins=40, show_unmatched=True):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.labelsize": 14,
        "legend.fontsize": 11,
    })
    iou_all = np.array([p["iou"] for p in pairs], dtype=float)
    xmin = max(0.0, min(thr - 0.05, float(iou_all.min())))
    edges = np.linspace(xmin, 1.0, n_bins + 1)
    w = edges[1] - edges[0]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    groups = [np.array([p["iou"] for p in pairs if p["bin"] == b]) for b in BIN_NAMES]
    labels = [f"{b} (n={len(g)})" for b, g in zip(BIN_NAMES, groups)]
    ax.hist(groups, bins=edges, stacked=True, label=labels,
            color=HIST_COLORS[:len(BIN_NAMES)], edgecolor="white", linewidth=0.4)

    if show_unmatched and (miss_a or miss_b):
        # detached bars left of the axis break: objects that never got a partner
        gap = 1.6 * w
        x0 = edges[0] - gap - 2 * w
        ax.bar([x0, x0 + w], [miss_a, miss_b], width=w * 0.9, align="edge",
               color=["#bdbdbd", "#7f7f7f"], edgecolor="white", linewidth=0.4)
        ax.axvline(edges[0] - gap / 2, color="0.6", lw=0.8, ls=":")
        ax.text(x0 + w + 0.03, max(miss_a, miss_b) * 1.03,
                f"no match\n{NAME_A}: {miss_a}   {NAME_B}: {miss_b}",
                ha="center", va="bottom", fontsize=12.5, color="0.35")
        ax.set_xlim(x0 - 0.5 * w, 1.0)
        ax.set_ylim(top=ax.get_ylim()[1] * 1.18)
        # no ticks left of the break: those bars are counts, not IoU values
        ax.set_xticks(np.round(np.arange(np.ceil(edges[0] * 10) / 10, 1.001, 0.1), 2))
    else:
        ax.set_xlim(edges[0], 1.0)

    ax.axvline(thr - 0.5 * w, color="crimson", ls="--", lw=1.1, label=f"Threshold {thr:.2f}")
    ax.set_xlabel("IoU between $A$ and $B$")
    ax.set_ylabel("matched annotations")
    ax.legend(frameon=False, loc="upper right", borderaxespad=0.0, borderpad=0.3,
              labelspacing=0.3, handlelength=1.2, handletextpad=0.4)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ main --
def _display_path(path: Path) -> str:
    """Path for the committed report, without machine-specific prefixes: relative to the
    repository root, or for a file outside it (e.g. the dataset) its last two components."""
    path = path.resolve()
    try:
        return path.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return ".../" + Path(*path.parts[-2:]).as_posix()


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("coco_a", type=Path, help="COCO annotation file A (e.g. BuzzSet annotations/valid.json)")
    ap.add_argument("-o", "--out-dir", type=Path, default=OUT_DIR,
                    help=f"output folder (default: {OUT_DIR})")
    ap.add_argument("--iou-thr", type=float, default=0.5, help="IoU match threshold (default: 0.5)")
    ap.add_argument("--match-images-by", choices=["file_name", "id"], default="file_name")
    ap.add_argument("--keep-crowd", action="store_true", help="keep iscrowd=1 annotations")
    ap.add_argument("--hist-bins", type=int, default=40)
    ap.add_argument("--no-unmatched-bars", action="store_true",
                    help="do not draw the bars for objects without a partner")
    return ap.parse_args()


def run():
    args = parse_args()
    if not COCO_B.is_file():
        raise SystemExit(f"second annotation not found: {COCO_B} (run from the repository root)")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    A = load_coco(args.coco_a, skip_crowd=not args.keep_crowd)
    B = load_coco(COCO_B, skip_crowd=not args.keep_crowd)
    for name, path, d in [(NAME_A, args.coco_a, A), (NAME_B, COCO_B, B)]:
        n = sum(len(v) for v in d["anns"].values())
        print(f"{name}: {path}\n   {len(d['images'])} images | {n} annotations | "
              f"{len(d['cats'])} classes | {d['n_skipped']} skipped")

    pairs, miss_a, miss_b = match_all(A, B, args.iou_thr, args.match_images_by)
    if not pairs:
        raise SystemExit("no matched pairs - check that A and B cover the same images")

    ious = np.array([p["iou"] for p in pairs])
    print(f"matched pairs: {len(pairs)} | {NAME_A}-only: {miss_a} | {NAME_B}-only: {miss_b}")
    print(f"IoU mean {ious.mean():.3f} | median {np.median(ious):.3f}")

    # confusion matrix over the classes that occur among matched pairs
    classes = list(A["cat_order"]) + [c for c in B["cat_order"] if c not in A["cat_order"]]
    seen = {p["cls_a"] for p in pairs} | {p["cls_b"] for p in pairs}
    classes = [c for c in classes if c in seen] or classes
    M = confusion(pairs, classes)
    po = np.trace(M) / M.sum()
    kappa = cohen_kappa(M)

    report = "\n".join([
        f"Confusion matrix of double annotation (matched pairs, IoU >= {args.iou_thr:.2f})",
        f"A: {_display_path(args.coco_a)}",
        f"B: {_display_path(COCO_B)}",
        "",
        f"matched pairs      : {M.sum()}",
        f"{NAME_A}-only / {NAME_B}-only    : {miss_a} / {miss_b}",
        f"observed agreement : {100 * po:.1f}%",
        f"Cohen's kappa      : {kappa:.3f}",
        "",
        format_confusion(M, classes),
    ])
    print("\n" + report + "\n")

    txt = args.out_dir / "confusion_matrix.txt"
    csv_path = args.out_dir / "confusion_matrix.csv"
    png = args.out_dir / "iou_histogram.png"
    txt.write_text(report + "\n")
    write_confusion_csv(csv_path, M, classes)
    plot_iou_histogram(pairs, miss_a, miss_b, args.iou_thr, png,
                       n_bins=args.hist_bins, show_unmatched=not args.no_unmatched_bars)

    for p in (txt, csv_path, png):
        print(f"saved {p}")


if __name__ == "__main__":
    run()
