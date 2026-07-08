import sys
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

import app as app_module
from detectors.classical_cv import ClassicalCVDetector
from utils.video import process_video

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_images"


def test_index_get_loads_form():
    client = app_module.app.test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Pothole" in resp.data


def test_index_post_with_image_returns_detection_count():
    client = app_module.app.test_client()
    with open(SAMPLE_DIR / "road_two_potholes.jpg", "rb") as f:
        resp = client.post(
            "/", data={"image": (f, "road_two_potholes.jpg")}, content_type="multipart/form-data"
        )
    assert resp.status_code == 200
    match = re.search(rb"(\d+) detection\(s\) found", resp.data)
    assert match is not None
    assert int(match.group(1)) == 2


def test_index_post_without_image_shows_error():
    client = app_module.app.test_client()
    resp = client.post("/", data={}, content_type="multipart/form-data")
    assert resp.status_code == 200
    assert b"choose an image" in resp.data


def test_process_video_end_to_end(tmp_path):
    # Build a tiny synthetic video from the 3 sample images so we don't
    # need a real dashcam video file to test the video pipeline.
    images = [
        cv2.imread(str(SAMPLE_DIR / "road_one_pothole.jpg")),
        cv2.imread(str(SAMPLE_DIR / "road_clean.jpg")),
        cv2.imread(str(SAMPLE_DIR / "road_two_potholes.jpg")),
    ]
    h, w = images[0].shape[:2]
    input_path = str(tmp_path / "synthetic_input.mp4")
    writer = cv2.VideoWriter(input_path, cv2.VideoWriter_fourcc(*"mp4v"), 5, (w, h))
    for img in images:
        for _ in range(5):  # repeat each frame so the video isn't instantaneous
            writer.write(img)
    writer.release()

    output_path = str(tmp_path / "synthetic_output.mp4")
    summary = process_video(input_path, output_path, ClassicalCVDetector())

    assert summary["frame_count"] == 15
    assert summary["frames_with_detection"] > 0
    assert Path(output_path).exists()
    assert Path(output_path).stat().st_size > 0
