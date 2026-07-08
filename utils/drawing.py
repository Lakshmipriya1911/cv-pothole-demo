"""
drawing.py
----------
Draws detection bounding boxes + labels onto a frame. Used by both the web
app (annotating an uploaded image) and the video processing utility
(annotating each frame of a video).
"""

from __future__ import annotations

from typing import List

import cv2
import numpy as np

from detectors.base import Detection

BOX_COLOR = (0, 0, 255)     # red, BGR
TEXT_COLOR = (255, 255, 255)


def draw_detections(image: np.ndarray, detections: List[Detection]) -> np.ndarray:
    """Returns a copy of `image` with bounding boxes and confidence labels drawn."""
    annotated = image.copy()

    for det in detections:
        top_left = (det.x, det.y)
        bottom_right = (det.x + det.w, det.y + det.h)
        cv2.rectangle(annotated, top_left, bottom_right, BOX_COLOR, 2)

        label = f"{det.label} {det.confidence:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_bg_bottom_right = (det.x + text_w + 6, det.y)
        label_bg_top_left = (det.x, max(0, det.y - text_h - 8))
        cv2.rectangle(annotated, label_bg_top_left, label_bg_bottom_right, BOX_COLOR, -1)
        cv2.putText(
            annotated, label, (det.x + 3, det.y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1, cv2.LINE_AA,
        )

    return annotated
