"""
generate_sample_data.py
------------------------
Generates synthetic "road" images with known pothole locations, so the
detector can be tested without needing a real photo dataset (which we don't
have network access to download in this environment). Run this once to
populate data/sample_images/.

The synthetic images are simplistic (flat gray road + dark elliptical
blobs), but they're good enough to verify the detection *logic* is
correct -- i.e. "does thresholding + contour filtering actually find the
dark regions and reject noise" -- which is exactly what the unit tests check.
"""

from pathlib import Path

import cv2
import numpy as np


def make_road_image(width=640, height=480, road_gray=140, noise_std=6, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), road_gray, dtype=np.uint8)
    noise = rng.normal(0, noise_std, (height, width, 3))
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


def add_pothole(img, center, axes, darkness=60):
    """Draws a dark filled ellipse to simulate a pothole at `center` with given `axes` (half-width, half-height)."""
    out = img.copy()
    overlay = out.copy()
    cv2.ellipse(overlay, center, axes, 0, 0, 360, (darkness, darkness, darkness), -1)
    cv2.addWeighted(overlay, 0.85, out, 0.15, 0, out)
    return out


def main():
    out_dir = Path(__file__).parent / "data" / "sample_images"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Image 1: one clear, large pothole
    img1 = make_road_image(seed=1)
    img1 = add_pothole(img1, center=(320, 260), axes=(60, 40))
    cv2.imwrite(str(out_dir / "road_one_pothole.jpg"), img1)

    # Image 2: two potholes of different sizes
    img2 = make_road_image(seed=2)
    img2 = add_pothole(img2, center=(150, 200), axes=(45, 30))
    img2 = add_pothole(img2, center=(480, 350), axes=(70, 50))
    cv2.imwrite(str(out_dir / "road_two_potholes.jpg"), img2)

    # Image 3: clean road, no potholes (tests for false positives)
    img3 = make_road_image(seed=3)
    cv2.imwrite(str(out_dir / "road_clean.jpg"), img3)

    print(f"Wrote 3 sample images to {out_dir}")


if __name__ == "__main__":
    main()
