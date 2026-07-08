"""
yolo_detector.py
-----------------
Deep-learning detector using Ultralytics YOLO -- the same family of model
used in the published paper (AIP Conference Proceedings 3279, 020110, 2025).

Requires: `pip install ultralytics torch` and either a pretrained YOLO
checkpoint (e.g. yolov8n.pt, auto-downloaded on first use) or your own
fine-tuned pothole-detection weights.

NOT run in this sandbox: no `torch`/`ultralytics` installed here, and no
network to install them or download model weights. The interface matches
ClassicalCVDetector exactly (same `detect(image) -> List[Detection]`
signature) so app.py can use either one interchangeably -- swap by changing
one line in app.py or the --detector CLI flag.

Verify this yourself in three commands:
    pip install ultralytics torch
    python -c "from detectors.yolo_detector import YoloDetector; YoloDetector()"
    python app.py --detector yolo
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from detectors.base import BaseDetector, Detection


class YoloDetector(BaseDetector):
    def __init__(self, weights_path: str = "yolov8n.pt", confidence_threshold: float = 0.35):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise RuntimeError(
                "ultralytics is not installed. Run: pip install ultralytics torch"
            ) from e

        self.model = YOLO(weights_path)
        self.confidence_threshold = confidence_threshold

    def detect(self, image: np.ndarray) -> List[Detection]:
        results = self.model.predict(image, conf=self.confidence_threshold, verbose=False)
        detections: List[Detection] = []

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = result.names.get(cls_id, "object")
                detections.append(
                    Detection(
                        x=int(x1), y=int(y1),
                        w=int(x2 - x1), h=int(y2 - y1),
                        label=label, confidence=round(conf, 2),
                    )
                )
        return detections
