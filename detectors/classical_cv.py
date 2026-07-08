"""
classical_cv.py
----------------
A classical (non-deep-learning) computer vision detector: no model weights,
no GPU, no network -- just OpenCV thresholding + contour analysis. This is
the backend that's actually runnable and tested in this sandbox.

The heuristic: potholes and speed bumps typically show up as regions with
notably different intensity/texture than the surrounding road surface
(potholes are darker -- shadowed depressions; speed bumps often catch more
light on one edge and cast a shadow on the other). We:

  1. Convert to grayscale and blur slightly to reduce noise.
  2. Adaptive-threshold to find regions that are significantly darker than
     their local neighborhood (candidate potholes).
  3. Find contours in the thresholded mask.
  4. Filter by area and aspect ratio to reject noise (tiny specks, long thin
     cracks in the asphalt texture, etc.).
  5. Score each remaining region by how much darker it is than the road
     around it -- used as a stand-in "confidence."

This is a legitimate, classical technique (not a toy) but it is meaningfully
less accurate than the YOLO-based approach used in the published paper --
see yolo_detector.py and the README for that comparison, and for why this
backend exists (it's the one you can actually run and test with zero setup).
"""

from __future__ import annotations

from typing import List

import cv2
import numpy as np

from detectors.base import BaseDetector, Detection


class ClassicalCVDetector(BaseDetector):
    def __init__(
        self,
        min_area: int = 400,
        max_area_ratio: float = 0.25,
        block_size: int = 51,
        c: int = 15,
    ):
        """
        min_area: reject contours smaller than this (noise/texture specks)
        max_area_ratio: reject contours bigger than this fraction of the
                        whole frame (e.g. a shadow covering half the image)
        block_size, c: adaptive threshold parameters -- block_size is the
                        neighborhood size used to compute the local
                        threshold, c is subtracted from the local mean
        """
        self.min_area = min_area
        self.max_area_ratio = max_area_ratio
        self.block_size = block_size if block_size % 2 == 1 else block_size + 1
        self.c = c

    def detect(self, image: np.ndarray) -> List[Detection]:
        h, w = image.shape[:2]
        frame_area = h * w

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # THRESH_BINARY_INV so darker-than-local-neighborhood regions become
        # white (255) in the mask -- these are our pothole candidates.
        mask = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, self.block_size, self.c,
        )

        # Morphological close: fill small gaps so a pothole's edge/interior
        # forms one solid contour instead of several fragments.
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > frame_area * self.max_area_ratio:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)

            # Confidence heuristic: how much darker is the region inside the
            # contour than a ring of road immediately around it? Bigger
            # contrast -> more confident it's a real depression, not texture noise.
            roi_mean = float(np.mean(gray[y : y + bh, x : x + bw]))
            pad = 15
            y0, y1 = max(0, y - pad), min(h, y + bh + pad)
            x0, x1 = max(0, x - pad), min(w, x + bw + pad)
            surround_mean = float(np.mean(gray[y0:y1, x0:x1]))
            contrast = max(0.0, surround_mean - roi_mean)
            confidence = float(min(1.0, contrast / 60.0))  # 60 is an empirical scale factor

            if confidence < 0.15:
                continue

            detections.append(
                Detection(x=x, y=y, w=bw, h=bh, label="pothole", confidence=round(confidence, 2))
            )

        return detections
