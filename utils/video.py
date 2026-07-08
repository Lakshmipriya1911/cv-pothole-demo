"""
video.py
--------
Runs a detector over every frame of a video file and writes an annotated
output video. This is what makes the demo "live" rather than single-image
only -- point it at dashcam footage and it draws boxes on every frame.
"""

from __future__ import annotations

from pathlib import Path

import cv2

from detectors.base import BaseDetector
from utils.drawing import draw_detections


def process_video(input_path: str, output_path: str, detector: BaseDetector, sample_every_n: int = 1) -> dict:
    """
    Reads `input_path`, runs `detector` on frames, writes annotated frames to
    `output_path`. `sample_every_n=2` would run detection on every other
    frame (cheaper, still smooth enough for most footage) while still
    writing every frame to the output.

    Returns a small summary dict (frame count, frames with a detection,
    total detections) -- useful for a CLI progress readout or a demo stat.
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    frames_with_detection = 0
    total_detections = 0
    last_detections = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_count % sample_every_n == 0:
            last_detections = detector.detect(frame)

        if last_detections:
            frames_with_detection += 1
            total_detections += len(last_detections)

        annotated = draw_detections(frame, last_detections)
        writer.write(annotated)
        frame_count += 1

    cap.release()
    writer.release()

    return {
        "frame_count": frame_count,
        "frames_with_detection": frames_with_detection,
        "total_detections": total_detections,
    }
