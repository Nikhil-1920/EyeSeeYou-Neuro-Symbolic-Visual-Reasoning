# neural_module/models/detector.py
#
# YOLOv8-based object detector for the CLEVR neuro-symbolic pipeline.
# Attribute classification (color, shape, material, size) is performed
# post-hoc in neural_module/inference.py via HSV analysis.

import os
import torch
import torch.nn as nn
from ultralytics import YOLO


class CLEVRObjectDetector(nn.Module):
    """
    Thin wrapper around a YOLOv8 model for CLEVR object detection.

    At inference time, returns a detections dict:
        {
            'boxes':  Tensor[N, 4]  (x1, y1, x2, y2),
            'scores': Tensor[N],
            'labels': Tensor[N, dtype=int64],
        }
    Attribute tensors (colors, shapes, materials, sizes) are added by
    neural_module/inference.py::detect_objects().
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        if (
            hasattr(config, "MODEL_PATH")
            and config.MODEL_PATH
            and os.path.exists(config.MODEL_PATH)
        ):
            print(f"Loading existing model from {config.MODEL_PATH}")
            self.model = YOLO(config.MODEL_PATH)
        else:
            print(f"Creating new model from pretrained weights: {config.MODEL}")
            self.model = YOLO(config.MODEL)

        self.conf_threshold = config.CONF_THRESHOLD
        self.device = config.DEVICE

    # ------------------------------------------------------------------
    # nn.Module forward — only used for inference (training goes via
    # train_model() which calls Ultralytics' own training loop).
    # ------------------------------------------------------------------
    def forward(self, images):
        results = self.model.predict(
            source=images,
            conf=self.conf_threshold,
            iou=self.config.NMS_THRESHOLD,
            device=self.device,
            verbose=False,
        )
        return self._format_results(results)

    # ------------------------------------------------------------------
    def _format_results(self, results):
        """Convert Ultralytics Results → standard detections dict."""
        if not results or len(results) == 0:
            return {
                "boxes":  torch.zeros((0, 4), device=self.device),
                "scores": torch.zeros(0, device=self.device),
                "labels": torch.zeros(0, dtype=torch.int64, device=self.device),
            }

        r = results[0]
        return {
            "boxes":  r.boxes.xyxy,
            "scores": r.boxes.conf,
            "labels": r.boxes.cls.to(torch.int64),
        }

    # ------------------------------------------------------------------
    def train_model(self, data_yaml, epochs=100, batch_size=8, imgsz=640):
        """Train the YOLO model using Ultralytics' built-in training loop."""
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            patience=20,
            device=0 if torch.cuda.is_available() else "cpu",
            project=self.config.MODEL_SAVE_DIR,
            name="yolo_clevr",
            save=True,
            lr0=0.001,
            lrf=0.01,
            warmup_epochs=5.0,
            cos_lr=True,
            augment=True,
            mosaic=1.0,
            mixup=0.1,
            degrees=10.0,
            scale=0.25,
            shear=5.0,
            fliplr=0.5,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            cache=True,
            single_cls=True,
        )
        return results


def create_model(config):
    return CLEVRObjectDetector(config)
