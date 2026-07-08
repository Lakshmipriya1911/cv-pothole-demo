"""
process_video_cli.py
----------------------
Command-line entry point for running detection over an entire video file
(e.g. dashcam footage) instead of a single image via the web app.

Usage:
    python process_video_cli.py --input road_trip.mp4 --output annotated.mp4
"""

import argparse

from detectors.classical_cv import ClassicalCVDetector
from utils.video import process_video


def main():
    parser = argparse.ArgumentParser(description="Run pothole detection over a video file")
    parser.add_argument("--input", required=True, help="Path to input video")
    parser.add_argument("--output", required=True, help="Path to write annotated output video")
    parser.add_argument("--detector", default="classical", choices=["classical", "yolo"])
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--sample-every-n", type=int, default=1, help="Run detection every N frames (higher = faster, choppier)")
    args = parser.parse_args()

    if args.detector == "yolo":
        from detectors.yolo_detector import YoloDetector
        detector = YoloDetector(weights_path=args.weights)
    else:
        detector = ClassicalCVDetector()

    print(f"Processing {args.input} with {type(detector).__name__} ...")
    summary = process_video(args.input, args.output, detector, sample_every_n=args.sample_every_n)
    print(f"Done. {summary['frame_count']} frames processed, "
          f"{summary['frames_with_detection']} had a detection, "
          f"{summary['total_detections']} total detections.")
    print(f"Output written to {args.output}")


if __name__ == "__main__":
    main()
