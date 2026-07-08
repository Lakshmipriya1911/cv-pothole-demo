"""
app.py
------
Flask web app: upload an image, see it back with pothole detections drawn
on it. Run with:

    python app.py                      # classical CV detector (default, tested)
    python app.py --detector yolo      # YOLO detector (requires ultralytics+torch)

Then open http://localhost:5000 in a browser.
"""

from __future__ import annotations

import argparse
import base64
import io

import cv2
import numpy as np
from flask import Flask, render_template, request
from PIL import Image

from detectors.classical_cv import ClassicalCVDetector
from utils.drawing import draw_detections

app = Flask(__name__)
detector = ClassicalCVDetector()  # overridden in main() based on --detector flag


def _pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _cv2_to_base64_jpeg(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("Failed to encode image")
    return base64.b64encode(buf).decode("utf-8")


@app.route("/", methods=["GET", "POST"])
def index():
    result_image_b64 = None
    detection_count = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")
        if not file or file.filename == "":
            error = "Please choose an image file."
        else:
            try:
                pil_image = Image.open(io.BytesIO(file.read()))
                cv_image = _pil_to_cv2(pil_image)
                detections = detector.detect(cv_image)
                annotated = draw_detections(cv_image, detections)
                result_image_b64 = _cv2_to_base64_jpeg(annotated)
                detection_count = len(detections)
            except Exception as e:
                error = f"Could not process that image: {e}"

    return render_template(
        "index.html",
        result_image_b64=result_image_b64,
        detection_count=detection_count,
        error=error,
        detector_name=type(detector).__name__,
    )


def main():
    global detector

    parser = argparse.ArgumentParser(description="Pothole detection demo web app")
    parser.add_argument("--detector", default="classical", choices=["classical", "yolo"])
    parser.add_argument("--weights", default="yolov8n.pt", help="YOLO weights path (only used with --detector yolo)")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 when running inside Docker so the port is reachable from outside the container")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug/reload mode (off by default -- debug mode should never run in a container)")
    args = parser.parse_args()

    if args.detector == "yolo":
        from detectors.yolo_detector import YoloDetector
        detector = YoloDetector(weights_path=args.weights)
    else:
        detector = ClassicalCVDetector()

    print(f"Running with detector: {type(detector).__name__}")
    app.run(debug=args.debug, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
