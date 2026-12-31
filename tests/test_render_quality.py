"""Synthetic stabilization and lighting tests; no stage footage or models."""
import shutil
import subprocess

import numpy as np
import pytest

from person_track_crop.effects import (
    DEFAULT_BRIGHTNESS,
    DEFAULT_SHARPEN,
    build_filtergraph,
)
from person_track_crop.stabilization import detect_transform
from scripts.calibrate_render import _metrics, _render, _synthetic_frame


def test_filtergraph_applies_single_lift_sharpen_and_transform_pass():
    graph = build_filtergraph(
        crop_w_expr=404, crop_h_expr=720, crop_x_expr=100, crop_y_expr=0,
        duration=4, cold_white="standard",
        stabilization_input="motion.trf")
    assert graph.index("vidstabtransform=") < graph.index("crop=")
    assert graph.count("brightness=") == 1
    assert graph.count("unsharp=") == 1
    assert DEFAULT_BRIGHTNESS == 0.1
    assert DEFAULT_SHARPEN == 0.65


def test_synthetic_calibration_hits_luma_and_clipping_targets():
    measured = _metrics(_render(_synthetic_frame(), DEFAULT_BRIGHTNESS,
                                DEFAULT_SHARPEN))
    assert abs(measured["meanLuma"] - 131) <= 2, measured
    assert abs(measured["faceMeanLuma"] - 161) <= 2, measured
    assert measured["clippedPixelRatio"] < 0.01, measured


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
