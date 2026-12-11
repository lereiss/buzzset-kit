# BuzzSet Kit

![Demo](docs/img/buzzset_header.gif)

Together with the [BuzzSet](https://doi.org/10.60507/FK2/DPWMV5) dataset, we provide a kit that provides:

- the annotation tool `buzzset-annotate` and the [annotation guide](docs/annotation_guide.md)
- scripts to reproduce the Technical Validation of the paper: annotation comparison, SAHI inference, evaluation and tables, plus optional tiling and retraining ([details](#reproducing-the-technical-validation))
- a conversion script, `buzzset-convert_to`, which converts the multiframe dataset into a standard single-frame dataset (COCO, YOLO or RF-DETR)

## Getting started

1. [Download](https://doi.org/10.60507/FK2/DPWMV5) the dataset. There are two versions with the same annotations:

   | Version | Contents | Size |
   | --- | --- | --- |
   | `BuzzSet` | keyframes and their 5 previous frames | ~44 GB |
   | `BuzzSet_SingleFrame` | keyframes only | ~7.4 GB |

   `BuzzSet_SingleFrame` is enough for single-frame detection and for reproducing the Technical Validation.
2. Install the kit with [**uv**](https://docs.astral.sh/uv/) (or pip, using the `pyproject.toml`):

```bash
git clone https://github.com/lereiss/buzzset-kit.git
cd buzzset-kit
uv sync

source .venv/bin/activate
```

3. Reproduce the Technical Validation ([details](#reproducing-the-technical-validation)) or convert the data to a standard detection format ([details](#conversion-to-single-frame-dataset-buzzset-convert_to)).

### Dataset layout

```
BuzzSet/
├── annotations/
│   ├── train.json          # video_1–77
│   ├── valid.json          # video_78–98
│   ├── test.json           # video_99–151
│   └── annotations.json    # all splits in one file (same IDs and paths)
└── videos/
    └── video_X/video_X_{frame:06d}.jpg
```

Each split JSON is in COCO format with an extra `videos` list. Every image has `video_id`, `frame_index` and `is_keyframe`, and its `file_name` is relative to `videos/`. Only keyframes carry boxes. Video, image and annotation IDs are unique across all splits.

`BuzzSet_SingleFrame` has the same layout, paths and IDs, but contains only the keyframes.

## Annotation

The annotations were created with the annotation tool following the [annotation guide](docs/annotation_guide.md). Use the full `BuzzSet` for annotating: the guide relies on the previous frames to spot insects by their motion, and `BuzzSet_SingleFrame` does not contain them.

```bash
buzzset-annotate --ann /path/to/BuzzSet/annotations/valid.json --images /path/to/BuzzSet/videos
```

## Reproducing the Technical Validation

All numbers in the paper's Technical Validation are produced by the script; the configs in [`configs/`](configs/) hold the chosen hyperparameters, and the outputs can be found in [`results/`](results/). The Technical Validation has three parts:

```bash
# Install packages for SAHI inference + training (PyTorch, RF-DETR, YOLO)
uv sync --extra train
# Everything (except retraining) chained together (Statistics / Double Annotation / SAHI-Inference / Evaluation / Table)
bash scripts/reproduce_technical_validation.sh /path/to/BuzzSet
```
The sequential steps of reproduce_technical_validation.sh:
1. **Dataset statistics**
```bash
buzzset-stats /path/to/BuzzSet -o results/dataset_stats
```

2. **Double-annotation analysis** — the validation set was annotated a second time, independently ([`data/second_annotation_validation_set.json`](data/second_annotation_validation_set.json)). `buzzset-agreement` matches the boxes of both passes per image, ignoring class (Hungarian, IoU ≥ 0.5), and writes the inter-annotator confusion matrix with Cohen's kappa and the IoU agreement histogram to `results/annotation_agreement/`.
```bash
buzzset-agreement /path/to/BuzzSet/annotations/valid.json
```
3. **Detection benchmark** — RF-DETR Large and YOLO26x, each trained with 3 seeds (0, 42, 66) on 640 px tiles from its COCO checkpoint (DDP, batch 24 per GPU without accumulation, lr 1e-5), evaluated with SAHI (640 px slices, 20 % overlap) on full keyframes. Reported: mAP@.5 and mAP@[.5:.95] overall, per class and per COCO size, as mean ± std over the 3 seeds (`results/tables/benchmark.md`).

```bash
# Only Inference and evaluation with the released weights (6 checkpoints: 3-RF-DETR 3-YOLO26)
buzzset-predict --data /path/to/BuzzSet --config configs/eval/rfdetr_large.yaml --splits test
buzzset-predict --data /path/to/BuzzSet --config configs/eval/yolo26x.yaml --splits test
buzzset-eval --gt /path/to/BuzzSet/annotations/test.json --pred results/predictions/rfdetr_large/seed0/test.json
buzzset-tables results --data /path/to/BuzzSet

# Retrain the models (optional):  build the tiled data, then train all seeds
buzzset-tile /path/to/BuzzSet work/tiled_640
buzzset-convert_to work/tiled_640 work/tiled_640_rfdetr --format rfdetr   # or --format yolo
buzzset-train --config configs/training/rfdetr/seed0.yaml --data work/tiled_640_rfdetr --output work/runs/rfdetr_large_seed0
```
Overview:

|  | Step | Command |
| - | - | - |
| 1 | Dataset statistics | `buzzset-stats /path/to/BuzzSet -o results/dataset_stats` |
|  |  |  |
| 2 | Double-annotation agreement | `buzzset-agreement /path/to/BuzzSet/annotations/valid.json` |
|  |  |  |
| 3 | SAHI inference (all seeds) | `buzzset-predict --data /path/to/BuzzSet --config configs/eval/rfdetr_large.yaml --splits test` (and `configs/eval/yolo26x.yaml`) |
|  | Evaluation (one file) | `buzzset-eval --gt /path/to/BuzzSet/annotations/test.json --pred results/predictions/rfdetr_large/seed0/test.json` |
|  | Table, mean ± std | `buzzset-tables results --data /path/to/BuzzSet` |
|  |  |  |
| (retrain) | create Training tiles | `buzzset-tile /path/to/BuzzSet work/tiled_640` then `buzzset-convert_to work/tiled_640 work/tiled_640_rfdetr --format rfdetr` (or `--format yolo`) |
|  | Training | `buzzset-train --config configs/training/rfdetr/seed0.yaml --data work/tiled_640_rfdetr --output work/runs/rfdetr_large_seed0` |

`configs/training/` holds one training config per model and seed; `buzzset-train` only adds the dataset and output paths. `configs/eval/` holds the inference settings and the seed → checkpoint mapping.

## Conversion to Single-Frame-Dataset (`buzzset-convert_to`)

The dataset consists of annotated **keyframes**. Each keyframe comes with the *5 previous frames* to allow incorporating the temporal context. If you only want single-frame detection, use `buzzset-convert_to` to convert BuzzSet (or `BuzzSet_SingleFrame`) into the standard COCO, YOLO or RF-DETR (Roboflow) format. It only copies the keyframes, so it has a smaller footprint of ~8GB.

The output is not the same as the published `BuzzSet_SingleFrame`, which keeps the BuzzSet layout (`videos/video_X/`).

```bash
$ buzzset-convert_to /path/to/BuzzSet ./output_dir --format coco
$ buzzset-convert_to /path/to/BuzzSet ./output_dir --format yolo
$ buzzset-convert_to /path/to/BuzzSet ./output_dir --format rfdetr
```
- `buzzset_path` path to your BuzzSet or BuzzSet_SingleFrame
- `output_dir` path where the single-frame dataset should be saved
- `--format` coco, yolo, or rfdetr (Roboflow layout `<split>/_annotations.coco.json`, used by `buzzset-train`)

## Layout

```text
buzzset-kit/
├── configs/                        training and inference configs used for the paper
├── data/
│   ├── second_annotation_validation_set.json   second annotation pass of the validation set
│   └── model_weights/              released checkpoints (downloaded from Sciebo on first use)
├── docs/
│   └── annotation_guide.md         labeling guidelines
├── results/                        reported predictions, metrics and tables
├── scripts/
│   └── reproduce_technical_validation.sh   end-to-end reproduction of the paper numbers
└── src/buzzset_kit/
    ├── dataset.py                  single- and multi-frame datasets
    ├── inference.py                SAHI sliced (or full-frame) inference, RF-DETR or YOLO
    ├── weights.py                  released checkpoints, downloaded on first use
    ├── benchmark/
    │   ├── train.py                [buzzset-train]       RF-DETR / YOLO training
    │   ├── predict.py              [buzzset-predict]     split inference for all seeds
    │   ├── make_tables.py          [buzzset-tables]      evaluation + mean ± std table
    │   └── dataset_stats.py        [buzzset-stats]       dataset statistics
    ├── evaluation/
    │   └── coco_map.py             [buzzset-eval]        mAP@.5, mAP@[.5:.95] overall / per class / per size
    ├── annotation/
    │   ├── annotate_frames.py      [buzzset-annotate]    annotation tool
    │   └── annotation_agreement.py [buzzset-agreement]   double-annotation agreement on the validation set
    │                                                     (confusion matrix, Cohen's kappa, IoU histogram)
    └── tools/
        ├── convert_to.py           [buzzset-convert_to]  conversion to single-frame COCO / YOLO / RF-DETR
        └── tile.py                 [buzzset-tile]        640 px training tiles
```

`[buzzset-*]` is the command-line entry point installed for that script.

## Tested environment

All stages, including training of the released checkpoints, were run on the dataset in the environment from `uv.lock` (`uv sync --extra train`), on 8 A100 40 GB GPUs.

| Package | Version |
| --- | --- |
| Python | 3.14 |
| torch / torchvision | 2.9.1 / 0.24.1, CUDA 12.6 build (NVIDIA driver ≥ 525) |
| rfdetr | 1.6.5 |
| sahi | 0.11.36 |
| ultralytics | 8.4.226 |

## Citation

If you use the BuzzSet dataset or this kit, please cite the BuzzSet paper and the dataset (see [CITATION.cff](CITATION.cff); GitHub's "Cite this repository" button uses it).

## License
The dataset is distributed under the CC-BY 4.0 license: you may share and adapt it for any purpose, as long as you give appropriate attribution. The code in this repository is MIT-licensed (see [LICENSE](LICENSE)).
