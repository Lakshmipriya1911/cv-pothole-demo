"""
base.py
-------
Common interface both detector backends implement, so app.py doesn't care
which one is running underneath -- same pattern as the RAG chatbot's
retriever.py and the ETL pipeline's transform/load layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class Detection:
    x: int          # bounding box top-left x
    y: int          # bounding box top-left y
    w: int          # bounding box width
    h: int          # bounding box height
    label: str      # e.g. "pothole"
    confidence: float  # 0.0-1.0


class BaseDetector:
    def detect(self, image: np.ndarray) -> List[Detection]:
        """Takes a BGR image (as loaded by cv2.imread) and returns detections."""
        raise NotImplementedError
