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
    DEFAULT_SHARPEN_CHROMA,
    DEFAULT_SHARPEN_SIZE,
    DEFAULT_SHARPEN,
    brightness_curve_filter,
    cold_white_filter,
    quality_filter_chain,
    estimate_global_luma_at,
    face_local_brightness_filter,
)

WIDTH, HEIGHT = 640, 360
TARGET_MEAN = 131.0
TARGET_FACE = 161.0
NEUTRAL_WHITE_SPREAD_MAX = 30.0


def _synthetic_frame():
    frame = np.full((HEIGHT, WIDTH, 3), 118, dtype=np.uint8)
    frame[:, :77] = 195
    frame[252:360, 160:480] = 75
    frame[130:216, 280:360] = (106, 102, 98)
    frame[20:70, 100:190] = (240, 220, 200)
    frame[220:250, 400:460] = (200, 164, 136)
    frame[345:355, 620:630] = 0
    return frame


def _render(frame, brightness, sharpen, brightness_curve=None,
            cold_white="standard", face_gain=0.0):
    filters = [cold_white_filter(cold_white)]
    filters.extend(quality_filter_chain(
        brightness, sharpen, brightness_curve=brightness_curve))
    if face_gain > 0:
        filters.append(face_local_brightness_filter(
            face_gain, "320", "173", "52", "60"))
    filters = [item for item in filters if item is not None]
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
        "clippedPixelRatio": round(float((luma >= 250).mean()), 6),
        "clippingDefinition": (
            "BT.601 8-bit luma Y >= 250 on a 0-255 scale; ratio of "
            "near-white pixels"),
        "laplacianVariance": round(float(laplacian.var()), 2),
    }


def _edge_halo_overshoot():
    edge = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    edge[:, WIDTH // 2:] = 128
    sharpened = _render(edge, 0, DEFAULT_SHARPEN, cold_white="off")
    right_plateau = float(sharpened[HEIGHT // 2, 3 * WIDTH // 4].mean())
    return round(max(0.0, float(sharpened.max()) - right_plateau), 2)


def calibrate():
    source = _synthetic_frame()
    before_frame = _render(source, 0, 0)
    before = _metrics(before_frame)
    edge_halo = _edge_halo_overshoot()
    before_luma = (0.299 * before_frame[:, :, 0]
                   + 0.587 * before_frame[:, :, 1]
                   + 0.114 * before_frame[:, :, 2])
    curve = brightness_curve_filter(
        before["meanLuma"], float(np.percentile(before_luma, 5)),
        target_mean=TARGET_MEAN, max_lift=24.0,
        face_luma=before["faceMeanLuma"], target_face=TARGET_FACE)
    global_face_luma = estimate_global_luma_at(
        before["faceMeanLuma"], before["meanLuma"],
        before["p5Luma"], TARGET_MEAN, 24.0)
    face_gain = max(0.0, TARGET_FACE - global_face_luma)
    face_gain = min(face_gain, 43.0)
    after_frame = _render(source, 0, DEFAULT_SHARPEN, curve,
                          face_gain=face_gain)
    measured = _metrics(after_frame)
    neutral_before = source[20:70, 100:190].mean(axis=(0, 1))
    neutral_after = after_frame[20:70, 100:190].mean(axis=(0, 1))
    skin_checks = {}
    for preset in ("light", "standard", "strong"):
        graded = _render(source, 0, 0, cold_white=preset)
        red, green, blue = (
            float(v) for v in graded[230, 430])
        skin_checks[preset] = {
            "rgb": [round(red, 2), round(green, 2), round(blue, 2)],
            "blueOverRed": round(blue - red, 2),
            "withinBlueProtectionCap": blue <= red,
        }
    lighting_samples = []
    for label, tint in (("warm-white", (1.08, 1.0, 0.9)),
                        ("cool-white", (0.9, 1.0, 1.08))):
        lighting_source = source.copy()
        lighting_source[20:70, 100:190] = 240
        tinted = np.clip(lighting_source.astype(np.float32)
                         * np.asarray(tint, dtype=np.float32), 0, 255
                         ).astype(np.uint8)
        graded = _render(tinted, 0, 0)
        white = graded[20:70, 100:190].mean(axis=(0, 1))
        spread = float(white.max() - white.min())
        lighting_samples.append({
            "illumination": label,
            "inputTintRgb": list(tint),
            "neutralWhiteRgbAfterGrade": [
                round(float(value), 2) for value in white],
            "neutralWhiteChannelSpread": round(spread, 2),
            "channelSpreadMax": NEUTRAL_WHITE_SPREAD_MAX,
            "status": "pass" if spread <= NEUTRAL_WHITE_SPREAD_MAX else "check",
        })
    return {
        "status": "synthetic-calibration",
        "realFootageStatus": "待真片",
        "source": "deterministic 640x360 synthetic stage-patch fixture",
        "targets": {"meanLuma": TARGET_MEAN, "faceMeanLuma": TARGET_FACE,
                    "clippedPixelRatioMax": 0.01},
        "proposedParameters": {
            "brightnessMethod": "global bounded curve + feathered face-local lift",
            "brightnessCurve": curve,
            "brightnessMaxLiftLuma": 24.0,
            "faceBrightenGainLuma": round(face_gain, 2),
            "faceBrightenMaxLuma": 60.0,
            "sharpenAmount": DEFAULT_SHARPEN,
            "sharpenKernel": f"{DEFAULT_SHARPEN_SIZE}:{DEFAULT_SHARPEN_SIZE}",
            "sharpenChromaAmount": DEFAULT_SHARPEN_CHROMA,
            "qualityFilters": list(quality_filter_chain(
                0, DEFAULT_SHARPEN, brightness_curve=curve)),
        },
        "measuredBefore": before,
        "measuredSynthetic": measured,
        "blurCheck": {
            "metric": "Laplacian variance",
            "threshold": 35.0,
            "before": before["laplacianVariance"],
            "after": measured["laplacianVariance"],
            "status": ("pass" if measured["laplacianVariance"] >= 35.0
                       else "check"),
        },
        "edgeHaloCheck": {
            "stepEdgeOvershootLuma": edge_halo,
            "maximumAllowedLuma": 20.0,
            "status": (
                "pass" if edge_halo <= 20.0 else "check"),
        },
        "coldWhiteCalibration": {
            "status": "synthetic-only; real lighting transitions pending",
            "preset": "standard",
            "neutralWhiteReference": {
                "roi": [100, 20, 190, 70],
                "sourceRgb": [round(float(v), 2) for v in neutral_before],
                "gradedRgb": [round(float(v), 2) for v in neutral_after],
                "channelSpread": round(float(neutral_after.max()
                                             - neutral_after.min()), 2),
                "channelSpreadMaxAllowed": 20.0,
                "status": (
                    "pass" if neutral_after.max() - neutral_after.min() <= 20
                    else "check"),
            },
            "lightingTransitionSamples": lighting_samples,
            "skinBlueProtection": {
                "metric": "blue <= red on synthetic skin patch",
                "maximumBlueOverRed": 0.0,
                "presetChecks": skin_checks,
                "realFootageValidated": False,
            },
        },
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
