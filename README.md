# Live Pothole & Speed Bump Detection Demo

A web app and video-processing CLI that detects potholes in road images —
built as a live, runnable companion to the published research:
[*Deep Learning Based Real-Time Pothole and Speed Bump/Hump Detection*](https://doi.org/10.1063/5.0261983),
AIP Conference Proceedings 3279, 020110 (2025).

```
Upload image/video --> Detector (pluggable) --> Draw bounding boxes --> Show/save result
```

## Two detector backends, same interface

| Backend | How it works | Requires |
|---|---|---|
| `classical` (default) | OpenCV adaptive thresholding + contour analysis — finds regions notably darker than the surrounding road surface | nothing — pure OpenCV, no model weights, no GPU |
| `yolo` | Ultralytics YOLO object detection — the same model family used in the published paper | `pip install ultralytics torch` + model weights |

Both implement the same `BaseDetector.detect(image) -> List[Detection]`
interface, so `app.py` and `process_video_cli.py` can use either one by
changing a single `--detector` flag.

## What's tested vs. what's reference code

Being upfront about this, same as the other two projects:

| Component | Status |
|---|---|
| `detectors/classical_cv.py` | **Tested** — 7 unit tests: correct detection count on synthetic images, bounding box location accuracy, zero false positives on a clean road, area-filter correctness |
| `utils/drawing.py` | **Tested** — verifies boxes are actually drawn and originals aren't mutated |
| `utils/video.py` (frame-by-frame processing) | **Tested** — built a synthetic video from the sample images, ran it through, verified frame counts and output file |
| `app.py` (Flask web app) | **Tested** — used Flask's test client to hit both GET and POST routes, upload a real image, and verify the correct detection count appears in the rendered HTML |
| `process_video_cli.py` | **Tested** — ran it for real, output above |
| `detectors/yolo_detector.py` | **Not run here** — this sandbox has no `torch`/`ultralytics` installed and no network to install them or download YOLO weights. The interface is real and matches `ClassicalCVDetector` exactly. Verify yourself: `pip install ultralytics torch` then `python app.py --detector yolo` |
| `Dockerfile` / containerized app | **Not run here** — no Docker installed in this sandbox. Written carefully (see "Run it in Docker" below for the reasoning), but `docker build`/`docker run` need to be verified on your own machine before claiming "containerized" anywhere |

**Important honesty note on accuracy**: the classical CV detector is a real,
working technique — but it's meaningfully less accurate than the YOLO model
used in the actual published paper. It works well on clear, high-contrast
depressions (like the synthetic test images) and will miss/false-positive
more on messy real-world footage (varied lighting, shadows, road markings).
It exists so this repo has something you can run and verify with zero setup
— for accuracy matching the paper, use `--detector yolo` with real trained
weights.

## Quickstart (fully offline, no setup beyond pip install)

```bash
pip install -r requirements.txt

# generate synthetic test images (or skip this and use your own road photos)
python generate_sample_data.py

# run the web app
python app.py
# open http://localhost:5000, upload data/sample_images/road_two_potholes.jpg
```

## Process a video file

```bash
python process_video_cli.py --input your_dashcam_video.mp4 --output annotated.mp4
```

## Using the real YOLO model (matches the published paper's approach)

```bash
pip install ultralytics torch
python app.py --detector yolo --weights path/to/your/pothole_weights.pt
```
Without your own fine-tuned weights, `yolov8n.pt` (general-purpose, auto-downloaded)
will run but won't be pothole-specific — you'd want to fine-tune YOLO on a
pothole dataset first (as the published paper did) for real accuracy.

## Run it in Docker

```bash
docker build -t pothole-demo .
docker run -p 5000:5000 pothole-demo
```
Then open http://localhost:5000 — same app, running in a container instead of your local Python environment.

**Honesty note, same standard as the rest of this repo**: this Docker setup was written and reasoned through carefully, but this sandbox doesn't have Docker installed, so `docker build`/`docker run` have not actually been executed here. Before this goes on a resume as "containerized with Docker," build and run it yourself and confirm it works — that's a five-minute check with Docker Desktop installed:
```bash
docker build -t pothole-demo .     # should complete with no errors
docker run -p 5000:5000 pothole-demo
# then visit localhost:5000 and upload data/sample_images/road_two_potholes.jpg
```

A few deliberate choices in the `Dockerfile`, worth understanding rather than just running:
- **`python:3.11-slim` base + explicit `libgl1`/`libglib2.0-0`**: OpenCV needs these system libraries even in headless mode; without them `import cv2` fails inside the container with a fairly cryptic `ImportError`.
- **`requirements-docker.txt` instead of `requirements.txt`**: the image only installs what the tested classical-CV + Flask path needs. `torch`+`ultralytics` (YOLO) are ~2GB and aren't part of the tested path, so they're left out of the container image.
- **`--host 0.0.0.0` in the `CMD`**: Flask's default (`127.0.0.1`) only accepts connections from inside the container itself. Without this flag the port would be exposed but the app unreachable from your browser — a genuinely common first-timer Docker mistake.
- **Non-root `appuser`**: running application processes as root inside a container is avoidable and a real (if minor) security smell in a production context.
- **Dependency layer copied before app code**: Docker caches layers — as long as `requirements-docker.txt` doesn't change, rebuilding after an app code edit reuses the cached dependency layer instead of reinstalling everything.


```
cv-pothole-demo/
├── app.py                     # Flask web app
├── process_video_cli.py       # CLI for processing video files
├── generate_sample_data.py    # synthetic test image generator
├── Dockerfile                 # container build -- see "Run it in Docker" above
├── .dockerignore
├── requirements-docker.txt    # lean deps for the container image
├── requirements.txt           # full deps, incl. optional YOLO
├── detectors/
│   ├── base.py                # shared Detection / BaseDetector interface
│   ├── classical_cv.py        # tested, offline OpenCV detector
│   └── yolo_detector.py       # real YOLO wrapper, untested here (see above)
├── utils/
│   ├── drawing.py             # bounding box rendering
│   └── video.py                # frame-by-frame video processing
├── templates/index.html       # upload form + result page
├── data/sample_images/        # synthetic road images (generated, not real photos)
└── tests/                     # 11 tests, all passing
```

## Design notes

- **Why classical CV first**: it's the piece that's honestly runnable and
  testable with zero external dependencies, no model weights, no network.
  It also demonstrates understanding of image processing fundamentals
  (thresholding, morphology, contour analysis) rather than only knowing how
  to call a pretrained model.
- **Why synthetic test images instead of a real dataset**: no network access
  to download a real pothole image dataset in this environment. The
  synthetic images have known ground-truth pothole locations, which lets
  the tests assert exact things (detection count, bounding box position)
  that would be harder to verify against unlabeled real photos anyway.
- **Confidence heuristic**: contrast between a region and its immediate
  surroundings, scaled to 0–1. This is a reasonable stand-in for "confidence"
  in a non-ML detector, but isn't a calibrated probability the way a real
  model's confidence score is.

## Next steps (roadmap)

- Fine-tune YOLO on a labeled pothole dataset (as the published paper did)
  and ship the resulting `.pt` weights with the repo
- Add real-time webcam support (`cv2.VideoCapture(0)`) for a live demo
  instead of upload-only
- Add a confusion-matrix style evaluation script comparing classical vs.
  YOLO detections against a labeled test set
- Deploy the Flask app (e.g. Render/Railway free tier) for a live demo link

## Testing

```bash
python generate_sample_data.py   # only needed once, if data/sample_images/ is empty
python -m pytest tests/ -v
```
