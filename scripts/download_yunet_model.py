#!/usr/bin/env python3
"""Download the OpenCV Zoo YuNet ONNX model and verify its SHA-256."""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "face_detection_yunet_2023mar.onnx"
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    f"models/face_detection_yunet/{MODEL_NAME}")
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    destination = Path(os.environ.get(
        "PERSON_TRACK_CROP_FACE_MODEL", ROOT / "models" / MODEL_NAME))
    expected = MODEL_SHA256
    if destination.is_file() and sha256(destination) == expected:
        print(f"YuNet model already verified: {destination}")
        return 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        urllib.request.urlretrieve(MODEL_URL, partial)
        actual = sha256(partial)
        if actual != expected:
            raise RuntimeError(
                f"YuNet SHA-256 mismatch: expected {expected}, got {actual}")
        os.replace(partial, destination)
    finally:
        if partial.exists():
            partial.unlink()
    print(f"Downloaded YuNet model with verified SHA-256: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
