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
    brightness_curve_filter,
    cold_white_filter,
    quality_filter_chain,
)

WIDTH, HEIGHT = 640, 360
TARGET_MEAN = 131.0
TARGET_FACE = 161.0


def _synthetic_frame():
    frame = np.full((HEIGHT, WIDTH, 3), 130, dtype=np.uint8)
    frame[:, :77] = 195
    frame[252:360, 160:480] = 75
    frame[130:216, 280:360] = 153
    frame[345:355, 620:630] = 0
    return frame


def _render(frame, brightness, sharpen, brightness_curve=None):
    filters = [cold_white_filter("standard")]
    filters.extend(quality_filter_chain(
        brightness, sharpen, brightness_curve=brightness_curve))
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
    luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1]
            + 0.114 * rgb[:, :, 2])
    face = luma[130:216, 280:360]
    gray = (0.299 * frame[:, :, 0] + 0.587 * frame[:, :, 1]
            + 0.114 * frame[:, :, 2])
    laplacian = (np.roll(gray, 1, axis=0) + np.roll(gray, -1, axis=0)
                 + np.roll(gray, 1, axis=1) + np.roll(gray, -1, axis=1)
                 - 4 * gray)
    return {
        "meanLuma": round(float(luma.mean()), 2),
        "p5Luma": round(float(np.percentile(luma, 5)), 2),
        "minLuma": round(float(luma.min()), 2),
        "faceMeanLuma": round(float(face.mean()), 2),
        "clippedPixelRatio": round(float(np.any(frame >= 255, axis=2).mean()), 6),
        "laplacianVariance": round(float(laplacian.var()), 2),
    }


def calibrate():
    source = _synthetic_frame()
    before_frame = _render(source, 0, 0)
    before = _metrics(before_frame)
    before_luma = (0.299 * before_frame[:, :, 0]
                   + 0.587 * before_frame[:, :, 1]
                   + 0.114 * before_frame[:, :, 2])
    curve = brightness_curve_filter(
        before["meanLuma"], float(np.percentile(before_luma, 5)),
        target_mean=TARGET_MEAN, max_lift=24.0,
        face_luma=before["faceMeanLuma"], target_face=TARGET_FACE)
    after_frame = _render(source, 0, DEFAULT_SHARPEN, curve)
    measured = _metrics(after_frame)
    return {
        "status": "synthetic-calibration",
        "realFootageStatus": "待真片",
        "source": "deterministic 640x360 synthetic stage-patch fixture",
        "targets": {"meanLuma": TARGET_MEAN, "faceMeanLuma": TARGET_FACE,
                    "clippedPixelRatioMax": 0.01},
        "proposedParameters": {
            "brightnessMethod": "one bounded luma curve; black/p5 fixed",
            "brightnessCurve": curve,
            "brightnessMaxLiftLuma": 24.0,
            "sharpenAmount": DEFAULT_SHARPEN,
            "sharpenKernel": "13:13",
            "sharpenChromaAmount": 0.7,
            "qualityFilters": list(quality_filter_chain(
                0, DEFAULT_SHARPEN, brightness_curve=curve)),
        },
        "measuredBefore": before,
        "measuredSynthetic": measured,
        "withinTargets": (
            abs(measured["meanLuma"] - TARGET_MEAN) <= 2.0
            and abs(measured["faceMeanLuma"] - TARGET_FACE) <= 2.0
            and measured["clippedPixelRatio"] < 0.01),
        "notes": [
            "This is a repeatable synthetic calibration only; no real stage "
            "video has been measured.",
            "No face detector is used for this synthetic fixture; its "
            "annotated face patch is a known region, not a model measurement.",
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
