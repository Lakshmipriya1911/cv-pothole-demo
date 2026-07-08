import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from detectors.classical_cv import ClassicalCVDetector
from detectors.base import Detection
from utils.drawing import draw_detections

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_images"


def _load(name):
    img = cv2.imread(str(SAMPLE_DIR / name))
    assert img is not None, f"missing test fixture: {name} -- run generate_sample_data.py first"
    return img


def test_detects_single_pothole():
    img = _load("road_one_pothole.jpg")
    detector = ClassicalCVDetector()
    dets = detector.detect(img)
    assert len(dets) == 1
    assert dets[0].label == "pothole"
    assert 0.0 < dets[0].confidence <= 1.0


def test_detects_two_potholes():
    img = _load("road_two_potholes.jpg")
    detector = ClassicalCVDetector()
    dets = detector.detect(img)
    assert len(dets) == 2


def test_no_false_positives_on_clean_road():
    img = _load("road_clean.jpg")
    detector = ClassicalCVDetector()
    dets = detector.detect(img)
    assert len(dets) == 0


def test_detected_bbox_roughly_matches_known_pothole_center():
    """The single pothole was drawn at center=(320, 260) with axes=(60, 40)
    -- i.e. spanning roughly x:[260,380], y:[220,300]. Check the detected
    bounding box overlaps that region rather than landing somewhere random."""
    img = _load("road_one_pothole.jpg")
    detector = ClassicalCVDetector()
    dets = detector.detect(img)
    d = dets[0]
    bbox_center_x = d.x + d.w / 2
    bbox_center_y = d.y + d.h / 2
    assert 280 < bbox_center_x < 360
    assert 220 < bbox_center_y < 300


def test_min_area_filters_tiny_noise():
    """A detector with a very high min_area should reject everything,
    proving the area filter actually does something rather than being a no-op."""
    img = _load("road_two_potholes.jpg")
    detector = ClassicalCVDetector(min_area=1_000_000)
    dets = detector.detect(img)
    assert len(dets) == 0


def test_draw_detections_returns_modified_copy_not_original():
    img = _load("road_one_pothole.jpg")
    fake_dets = [Detection(x=10, y=10, w=50, h=50, label="pothole", confidence=0.9)]
    annotated = draw_detections(img, fake_dets)

    assert annotated.shape == img.shape
    assert not np.array_equal(annotated, img)  # something was actually drawn
    assert np.array_equal(img, _load("road_one_pothole.jpg"))  # original untouched


def test_draw_detections_with_no_detections_is_unchanged():
    img = _load("road_clean.jpg")
    annotated = draw_detections(img, [])
    assert np.array_equal(annotated, img)
