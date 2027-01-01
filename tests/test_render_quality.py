"""Synthetic stabilization and lighting tests; no stage footage or models."""
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from person_track_crop.effects import (
    DEFAULT_BRIGHTNESS,
    DEFAULT_SHARPEN,
    brightness_curve_filter,
    face_local_brightness_filter,
    build_filtergraph,
    quality_filter_chain,
)
from person_track_crop.core import _brightness_stats
from person_track_crop.stabilization import detect_transform
from scripts.calibrate_render import calibrate


def test_filtergraph_applies_single_lift_sharpen_and_transform_pass():
    graph = build_filtergraph(
        crop_w_expr=404, crop_h_expr=720, crop_x_expr=100, crop_y_expr=0,
        duration=4, cold_white="standard", brightness=0.1,
        stabilization_input="motion.trf")
    assert graph.index("vidstabtransform=") < graph.index("crop=")
    assert graph.count("brightness=") == 1
    assert graph.count("unsharp=") == 1
    assert DEFAULT_BRIGHTNESS == 0.0
    assert DEFAULT_SHARPEN == 0.5
    assert "unsharp=5:5:0.5:5:5:0.25" in graph


def test_bounded_brightness_curve_preserves_black_and_p5_and_is_single_pass():
    curve = brightness_curve_filter(
        110, 30, target_mean=131, max_lift=24,
        face_luma=140, target_face=161)
    assert curve == (
        "curves=master='0/0 0.117647/0.117647 "
        "0.431373/0.513725 0.54902/0.631373 1/1':interp=pchip")
    filters = quality_filter_chain(
        0, DEFAULT_SHARPEN, brightness_curve=curve)
    assert sum(item.startswith(("eq=", "curves=")) for item in filters) == 1
    assert filters[0] == curve


def test_global_curve_does_not_claim_dark_face_can_exceed_frame_mean():
    curve = brightness_curve_filter(
        110, 30, target_mean=131, max_lift=24,
        face_luma=102, target_face=161)
    assert "0.4/0.494118" in curve
    assert "0.431373/0.513725" in curve
    assert "0.4/0.631373" not in curve


def test_brightness_calibration_reports_missing_face_model_without_inventing(
        monkeypatch):
    frame = np.arange(60 * 80 * 3, dtype=np.uint8).reshape((60, 80, 3))

    class Capture:
        def isOpened(self):
            return True

        def set(self, *_):
            return True

        def read(self):
            return True, frame

        def release(self):
            pass

    fake_cv2 = SimpleNamespace(
        VideoCapture=lambda _: Capture(),
        CAP_PROP_POS_MSEC=0,
        COLOR_BGR2GRAY=0,
        cvtColor=lambda image, _: image[:, :, 0],
    )
    import person_track_crop.core as core
    monkeypatch.setattr(core, "cv2", fake_cv2)

    stats = _brightness_stats("unused.mp4", 0, 1)

    assert stats["samples"] == 1
    assert stats["faceSamples"] == 0
    assert stats["faceLuma"] is None
    assert stats["faceMetricReason"] == "OpenCV FaceDetectorYN API is unavailable"


def test_synthetic_calibration_hits_luma_and_clipping_targets():
    report = calibrate()
    before = report["measuredBefore"]
    measured = report["measuredSynthetic"]
    assert abs(measured["meanLuma"] - 131) <= 2, measured
    assert abs(measured["faceMeanLuma"] - 161) <= 2, measured
    assert measured["clippedPixelRatio"] < 0.01, measured
    assert abs(measured["p5Luma"] - before["p5Luma"]) < 2.0, measured
    assert before["minLuma"] < 1 and measured["minLuma"] < 1
    assert measured["laplacianVariance"] > before["laplacianVariance"]
    assert report["withinTargets"]
    assert report["edgeHaloCheck"]["stepEdgeOvershootLuma"] <= 20
    assert report["edgeHaloCheck"]["status"] == "pass"
    calibration = report["coldWhiteCalibration"]
    assert calibration["status"].startswith("synthetic-only")
    assert calibration["neutralWhiteReference"]["status"] == "pass"
    assert calibration["neutralWhiteReference"]["channelSpread"] < 20
    assert calibration["lightingTransitionSamples"][0]["status"] == "pass"
    assert calibration["lightingTransitionSamples"][1]["status"] == "check"
    for preset in calibration["skinBlueProtection"]["presetChecks"].values():
        assert preset["withinBlueProtectionCap"], preset
    assert calibration["skinBlueProtection"]["realFootageValidated"] is False
    assert "Y >= 250" in measured["clippingDefinition"]
    assert abs(measured["meanLuma"] - 131) <= 3, measured
    assert abs(measured["faceMeanLuma"] - 161) <= 5, measured
    assert report["blurCheck"]["status"] == "pass"
    assert report["blurCheck"]["after"] >= 35
    assert "face-local" in report["proposedParameters"]["brightnessMethod"]


def test_face_local_filter_is_feathered_and_preserves_chroma():
    face_filter = face_local_brightness_filter(
        40, "320", "180", "80", "100")
    assert "clip((1-" in face_filter
    assert "cb='128+(cb(X,Y)-128)'" in face_filter
    assert "cr='128+(cr(X,Y)-128)'" in face_filter


@pytest.mark.skipif(not shutil.which("ffmpeg"),
                    reason="ffmpeg not on PATH")
def test_default_unsharp_limits_step_edge_halo():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[:, 32:] = 128
    graph = ",".join(quality_filter_chain(0, DEFAULT_SHARPEN))
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "64x64", "-i", "-", "-vf", graph, "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        input=frame.tobytes(), capture_output=True, check=True)
    output = np.frombuffer(result.stdout, dtype=np.uint8)
    assert int(output.max()) - 128 <= 20


def _decode_gray(path, graph=None):
    command = ["ffmpeg", "-v", "error", "-i", path]
    if graph:
        command += ["-filter_complex", graph, "-map", "[vout]"]
    command += ["-f", "rawvideo", "-pix_fmt", "gray", "-"]
    result = subprocess.run(command, capture_output=True, check=True).stdout
    frames = np.frombuffer(result, dtype=np.uint8)
    return frames.reshape((-1, 360, 480))


@pytest.mark.skipif(not shutil.which("ffmpeg"),
                    reason="ffmpeg not on PATH")
def test_vidstab_two_pass_reduces_synthetic_camera_shake(tmp_path):
    source = tmp_path / "shaky.mkv"
    transforms = tmp_path / "shake.trf"
    command = [
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
        "color=c=black:s=640x480:r=24:d=4,drawgrid=width=40:height=40:"
        "thickness=3:color=white,drawbox=x=180:y=130:w=100:h=120:"
        "color=red:t=fill",
        "-vf", "crop=480:360:x='80+18*sin(2*PI*t*3)':"
        "y='60+8*sin(2*PI*t*2)'",
        "-c:v", "ffv1", "-pix_fmt", "yuv420p", str(source),
    ]
    subprocess.run(command, capture_output=True, check=True)
    detect_transform(str(source), str(transforms))
    graph = build_filtergraph(
        crop_w_expr=480, crop_h_expr=360, crop_x_expr=0, crop_y_expr=0,
        out_w=480, out_h=360, duration=4, fade_out=0, cold_white="off",
        brightness=0, sharpen=0, stabilization_input=str(transforms))
    raw = _decode_gray(str(source))
    stabilized = _decode_gray(str(source), graph=graph)
    assert len(raw) == len(stabilized) > 40
    # Ignore border pixels affected by the stabilizer's edge fill/zoom.
    before = np.abs(raw[1:, 24:-24, 24:-24].astype(np.int16)
                    - raw[:-1, 24:-24, 24:-24].astype(np.int16)).mean()
    after = np.abs(stabilized[1:, 24:-24, 24:-24].astype(np.int16)
                   - stabilized[:-1, 24:-24, 24:-24].astype(np.int16)).mean()
    reduction = 100 * (1 - after / before)
    assert reduction >= 85, {"before": float(before), "after": float(after),
                             "reductionPct": float(reduction)}
