#!/usr/bin/env python3
"""Re-run deterministic synthetic brightness/sharpness calibration."""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from person_track_crop.effects import (
    DEFAULT_SHARPEN,
    cold_white_filter,
    quality_filter_chain,
)

WIDTH, HEIGHT = 640, 360
TARGET_MEAN = 131.0
TARGET_FACE = 161.0


def _synthetic_frame():
    frame = np.full((HEIGHT, WIDTH, 3), 105, dtype=np.uint8)
    frame[:, :77] = 195
    frame[252:360, 160:480] = 75
    frame[130:216, 280:360] = 143
    return frame


def _render(frame, brightness, sharpen):
    filters = [cold_white_filter("standard")]
    filters.extend(quality_filter_chain(brightness, sharpen))
    filters.append("format=rgb24")
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format",
         "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-i", "-",
         "-vf", ",".join(filters), "-frames:v", "1", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"],
        input=frame.tobytes(), capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace")[-500:])
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape(frame.shape)


def _metrics(frame):
    rgb = frame.astype(np.float32)
    luma = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1]
            + 0.0722 * rgb[:, :, 2])
    face = luma[130:216, 280:360]
    return {
        "meanLuma": round(float(luma.mean()), 2),
        "faceMeanLuma": round(float(face.mean()), 2),
        "clippedPixelRatio": round(float(np.any(frame >= 255, axis=2).mean()), 6),
    }


def calibrate():
    source = _synthetic_frame()
    low, high = 0.0, 0.2
    for _ in range(18):
        middle = (low + high) / 2
        if _metrics(_render(source, middle, DEFAULT_SHARPEN))["meanLuma"] < TARGET_MEAN:
            low = middle
        else:
            high = middle
    brightness = (low + high) / 2
    measured = _metrics(_render(source, brightness, DEFAULT_SHARPEN))
    return {
        "status": "synthetic-calibration",
        "realFootageStatus": "待真片",
        "source": "deterministic 640x360 synthetic stage-patch fixture",
        "targets": {"meanLuma": TARGET_MEAN, "faceMeanLuma": TARGET_FACE,
                    "clippedPixelRatioMax": 0.01},
        "proposedParameters": {
            "brightnessEq": round(brightness, 6),
            "sharpenAmount": DEFAULT_SHARPEN,
            "qualityFilters": list(quality_filter_chain(
                brightness, DEFAULT_SHARPEN)),
        },
        "measuredSynthetic": measured,
        "withinTargets": (
            abs(measured["meanLuma"] - TARGET_MEAN) <= 2.0
            and abs(measured["faceMeanLuma"] - TARGET_FACE) <= 2.0
            and measured["clippedPixelRatio"] < 0.01),
        "notes": [
            "This is a repeatable synthetic calibration only; no real stage "
            "video has been measured.",
            "Production applies one global brightness eq after the cold-white "
            "grade, then one unsharp filter.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=None,
                        help="write JSON report; default prints to stdout")
    args = parser.parse_args(argv)
    report = calibrate()
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        parent = os.path.dirname(os.path.abspath(args.output))
        os.makedirs(parent, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as file:
            file.write(payload + "\n")
    print(payload)
    return 0 if report["withinTargets"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
