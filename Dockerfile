# syntax=docker/dockerfile:1

# --- Base image -------------------------------------------------------
# Slim variant: full Python image is ~1GB, slim is ~150MB. We install only
# the system libraries OpenCV actually needs on top of it.
FROM python:3.11-slim

# opencv-python-headless still needs a couple of system shared libraries
# for image codecs even without GUI support -- without these, `import cv2`
# fails inside the container with an ImportError about libGL/libgthread.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first, separately from copying the app code. Docker
# caches each layer -- as long as requirements-docker.txt doesn't change,
# this layer is reused on every rebuild instead of reinstalling everything,
# which is what makes iterating on app code fast.
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Now copy the actual application code.
COPY app.py generate_sample_data.py ./
COPY detectors/ ./detectors/
COPY utils/ ./utils/
COPY templates/ ./templates/

# Pre-generate the synthetic sample images at build time, so the container
# has something to test against immediately without an extra manual step.
RUN python generate_sample_data.py

# Run as a non-root user -- a real (if small) production-hygiene practice,
# not just container theater. Root-in-container is a common, avoidable
# security smell.
RUN useradd --create-home appuser
USER appuser

EXPOSE 5000

# --host 0.0.0.0 is required here: Flask's default (127.0.0.1) only
# accepts connections from inside the container itself, so the port
# would be exposed but unreachable from the host machine without this.
CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "5000"]
