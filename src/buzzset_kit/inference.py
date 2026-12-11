"""SAHI sliced inference for BuzzSet with RF-DETR or YOLO checkpoints.

Outputs predictions in COCO results format (category ids 1..4), ready for `buzzset-eval`.

Usage:
    from buzzset_kit.inference import SAHIInferencer
    from buzzset_kit.weights import get_model_weights
    infer = SAHIInferencer(get_model_weights("rfdetr/rfdetr_large_640_seed42.pth"))
    preds = infer.predict_bbox("docs/img/inference_testimage.jpg")

    # exact paper settings:
    infer = SAHIInferencer.from_config(weights, "configs/eval/rfdetr_large.yaml")

For whole splits use the CLI:  buzzset-predict --help
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import numpy as np
from PIL import Image
from sahi.models.base import DetectionModel
from sahi.predict import get_prediction, get_sliced_prediction
from sahi.prediction import ObjectPrediction
from sahi.utils.compatibility import fix_full_shape_list, fix_shift_amount_list

from .dataset import BuzzSetSFSample

# Defaults = settings used for the paper (see configs/eval/*.yaml).
# Postprocessing uses SAHI's defaults (GREEDYNMM, IOS, 0.5), as in the paper runs.
DEVICE           = "cuda"
FRAMEWORK        = "rfdetr"         # "rfdetr" | "yolo"
MODEL            = "RFDETRLarge"    # rfdetr class the checkpoint was trained with (ignored for yolo)
CONF_THRESHOLD   = 0.2
RESOLUTION       = 640            # RF-DETR input size the checkpoints were trained at (ignored for yolo)
SLICE_SIZE       = 640            # = training tile size
OVERLAP          = 0.2
NUM_CLASSES      = 4                # model outputs 0..3
CLASS_ID_OFFSET  = 1                # BuzzSet category ids are 1..4


class RFDETRDetectionModel(DetectionModel):
    """SAHI wrapper for locally trained RF-DETR checkpoints."""

    def __init__(self, *args, rfdetr_model: str = MODEL, resolution: Optional[int] = None, **kwargs):
        # set before super().__init__, which calls load_model
        self.rfdetr_model = rfdetr_model
        self.resolution = resolution
        super().__init__(*args, **kwargs)

    def load_model(self) -> None:
        import rfdetr

        # rfdetr does not restore the training resolution from a checkpoint; without it the
        # model runs at the class default (RFDETRLarge: 704), whatever it was trained at.
        kwargs = {"resolution": self.resolution} if self.resolution else {}
        model = getattr(rfdetr, self.rfdetr_model)(pretrain_weights=str(self.model_path), **kwargs)
        model.optimize_for_inference()
        self.model = model

    def perform_inference(self, image: np.ndarray) -> None:
        self._original_predictions = self.model.predict(Image.fromarray(image), threshold=self.confidence_threshold)

    def convert_original_predictions(self, shift_amount: Optional[List] = None, full_shape: Optional[List] = None) -> None:
        shift_amount = fix_shift_amount_list(shift_amount)[0]
        full_shape = fix_full_shape_list(full_shape)[0]
        det = self._original_predictions
        preds: List[ObjectPrediction] = []
        if det is not None and len(det):
            for box, score, cid in zip(det.xyxy, det.confidence, det.class_id):
                preds.append(ObjectPrediction(
                    bbox=box.tolist(), score=float(score), category_id=int(cid), category_name=str(int(cid)),
                    shift_amount=shift_amount, full_shape=full_shape,
                ))
        self._object_prediction_list_per_image = [preds]


def _load_detection_model(framework: str, model_path: str, model: str, conf: float, device: str,
                          resolution: Optional[int] = None) -> DetectionModel:
    # SAHI's select_device() overwrites CUDA_VISIBLE_DEVICES with the requested index ("cuda" -> "0"),
    # which would put every process on physical GPU 0. Initialise CUDA first so the inherited
    # CUDA_VISIBLE_DEVICES is the one that counts, and restore the variable afterwards.
    import os
    import torch
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.init()
    try:
        return _build_detection_model(framework, model_path, model, conf, device, resolution)
    finally:
        if visible is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible


def _build_detection_model(framework: str, model_path: str, model: str, conf: float, device: str,
                           resolution: Optional[int] = None) -> DetectionModel:
    if framework == "rfdetr":
        return RFDETRDetectionModel(model_path=model_path, confidence_threshold=conf, device=device,
                                    rfdetr_model=model, resolution=resolution)
    if framework == "yolo":
        from sahi import AutoDetectionModel
        return AutoDetectionModel.from_pretrained(
            model_type="ultralytics", model_path=model_path, confidence_threshold=conf, device=device,
        )
    raise ValueError(f"framework must be 'rfdetr' or 'yolo', got {framework!r}")


class SAHIInferencer:
    """Single-frame inferencer: SAHI sliced prediction, or full-frame with sahi=False."""

    _CONFIG_KEYS = ("framework", "model", "resolution", "conf_threshold", "slice_size", "overlap",
                    "num_classes", "class_id_offset", "sahi")

    def __init__(
        self,
        model_path: str | Path,
        framework: str = FRAMEWORK,
        model: str = MODEL,
        resolution: Optional[int] = RESOLUTION,
        device: str = DEVICE,
        conf_threshold: float = CONF_THRESHOLD,
        slice_size: int = SLICE_SIZE,
        overlap: float = OVERLAP,
        num_classes: int = NUM_CLASSES,
        class_id_offset: int = CLASS_ID_OFFSET,
        sahi: bool = True,
    ):
        self.model = _load_detection_model(framework, str(model_path), model, conf_threshold, device, resolution)
        self.sahi = sahi
        self.slice_size = slice_size
        self.overlap = overlap
        self.num_classes = num_classes
        self.class_id_offset = class_id_offset

    @classmethod
    def from_config(cls, model_path: str | Path, config: str | Path | dict, device: str = DEVICE):
        """Build an inferencer from a configs/eval/*.yaml file (or an already-loaded dict)."""
        if not isinstance(config, dict):
            import yaml
            config = yaml.safe_load(Path(config).read_text())
        return cls(model_path, device=device, **{k: config[k] for k in cls._CONFIG_KEYS if k in config})

    def predict_bbox(self, image: str | Path | np.ndarray, image_id: Optional[int] = None) -> list[dict[str, Any]]:
        """Run inference on an image path or uint8 RGB array; return COCO results dicts."""
        if isinstance(image, (str, Path)):
            image = np.array(Image.open(image).convert("RGB"))

        if self.sahi:
            result = get_sliced_prediction(
                image, self.model,
                slice_height=self.slice_size, slice_width=self.slice_size,
                overlap_height_ratio=self.overlap, overlap_width_ratio=self.overlap,
                verbose=0,
            )
        else:
            result = get_prediction(image, self.model, verbose=0)

        out = []
        for r in result.to_coco_predictions():
            if not 0 <= r["category_id"] < self.num_classes:  # drop out-of-range class ids
                continue
            out.append({
                "image_id": image_id if image_id is not None else r["image_id"],
                "category_id": int(r["category_id"]) + self.class_id_offset,
                "bbox": [float(v) for v in r["bbox"]],
                "score": float(r["score"]),
            })
        return out

    def predict_buzzsample(self, sample: BuzzSetSFSample) -> list[dict[str, Any]]:
        """Run inference on a BuzzSet single-frame sample."""
        return self.predict_bbox(sample.image, image_id=sample.image_id)
