"""Fancam core tests: synthetic trajectories only, no model / no footage.

Run: python -m pytest tests/test_fancam.py   (or: python tests/test_fancam.py)
The ffmpeg end-to-end test is skipped when ffmpeg is not installed.
"""
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from person_track_crop.fancam import (  # noqa: E402
    FancamConfig,
    base_crop_size,
    build_expressions,
    build_fancam_path,
    fallback_filtergraph,
    highlight_zoom_at,
    load_keyframes,
    parse_highlight,
    parse_keyframes,
    parse_out_size,
    piecewise_linear_expression,
    zero_phase_ema,
)

W, H = 1920, 1080


def series_from_centers(centers, fps=12.0, box_w=200, box_h=700):
    """centers: [(cx, cy) px or None] -> series with subject boxes."""
    out = []
    for i, c in enumerate(centers):
        if c is None:
            out.append({"t": i / fps, "box": None})
        else:
            cx, cy = c
            out.append({"t": i / fps, "box": (
                cx - box_w / 2, cy - box_h / 2,
                cx + box_w / 2, cy + box_h / 2)})
    return out


def expect_value_error(fn, needle):
    try:
        fn()
    except ValueError as e:
        assert needle in str(e), f"{needle!r} not in {e}"
    else:
        raise AssertionError(f"expected ValueError containing {needle!r}")


# ---------------------------------------------------------------------------
# Smoothing / gimbal
# ---------------------------------------------------------------------------

def test_zero_phase_ema_no_lag():
    times = [i / 12.0 for i in range(121)]
    values = [100.0 if t < 5 else 200.0 for t in times]
    smoothed = zero_phase_ema(values, times, tau=0.5)
    # Zero phase: midpoint of the step response is at the step, not after.
    assert abs(smoothed[60] - 150.0) < 15.0
    assert smoothed[0] < 110.0 and smoothed[-1] > 190.0


def test_jitter_reduction():
    rng = random.Random(42)
    centers = []
    for i in range(361):  # 30 s @ 12 fps
        t = i / 12.0
        cx = 960 + 120 * math.sin(2 * math.pi * t / 10) + rng.gauss(0, 9)
        cy = 540 + 25 * math.sin(2 * math.pi * t / 3.7) + rng.gauss(0, 6)
        centers.append((cx, cy))
    result = build_fancam_path(series_from_centers(centers), W, H)
    report = result["report"]
    assert report["jitterRmsAfterPx"] < report["jitterRmsBeforePx"]
    assert report["jitterReductionPct"] >= 60.0, report
    assert report["subjectVisibleRatio"] == 1.0
    assert report["centerOffsetMedian"] <= 0.08, report
    assert report["maxCropSpeedCropWidthsPerSec"] <= 0.5 + 1e-6


def test_dead_zone_crop_stays_put():
    # Subject oscillates +-15 px around centre; dead zone is
    # 0.06 * crop_w (~32 px), so the crop must not move at all.
    centers = [(960 + 15 * math.sin(i / 3.0), 540) for i in range(73)]
    result = build_fancam_path(
        series_from_centers(centers), W, H,
        FancamConfig(dead_zone_ratio=0.06))
    xs = {p["x"] for p in result["points"]}
    assert len(xs) == 1, xs


def test_dead_zone_pixel_units_and_resolution_scaling():
    centers = [(960 + 1.5 * math.sin(i / 3.0), 540) for i in range(73)]
    result = build_fancam_path(
        series_from_centers(centers), W, H,
        FancamConfig(dead_zone_px=3.0))
    assert len({point["x"] for point in result["points"]}) == 1
    assert result["report"]["deadZoneOutputPx"] == 3.0
    assert result["report"]["deadZoneRatio"] == round(3 / 720, 4)
    large_output = build_fancam_path(
        series_from_centers(centers), W, H,
        FancamConfig(out_w=1080, out_h=1920, dead_zone_px=3.0))
    assert large_output["report"]["deadZoneOutputPx"] == 4.5
    assert large_output["report"]["deadZoneRatio"] == round(3 / 720, 4)


def test_dead_zone_releases_when_subject_leaves():
    centers = [(960, 540)] * 24 + [(1300, 540)] * 72
    result = build_fancam_path(
        series_from_centers(centers), W, H,
        FancamConfig(dead_zone_ratio=0.06))
    xs = [p["x"] for p in result["points"]]
    assert xs[-1] > xs[0] + 150  # crop followed, stopping at dead-zone edge
    assert result["report"]["deadZoneRatio"] == 0.06
    assert result["report"]["deadZoneReleaseDelaySec"] >= 0
    assert result["report"]["deadZoneReleaseStatus"] == "pass"


def test_speed_limit():
    # Instant 600 px subject jump: crop steps must respect the cap.
    centers = [(700, 540)] * 12 + [(1300, 540)] * 120
    config = FancamConfig(smooth_strength=0.0, dead_zone_ratio=0.0,
                          max_speed_ratio=0.5)
    result = build_fancam_path(series_from_centers(centers), W, H, config)
    crop_w = result["crop_w"]
    pts = result["points"]
    for a, b in zip(pts, pts[1:]):
        step = abs(b["x"] - a["x"])
        assert step <= 0.5 * crop_w * (b["t"] - a["t"]) + 0.51, (a, b)
    assert result["report"]["maxCropSpeedCropWidthsPerSec"] <= 0.5 + 1e-6


def test_crop_stays_in_frame_and_margin():
    config = FancamConfig(margin_ratio=0.12)
    crop_w, crop_h = base_crop_size(W, H, config)
    assert crop_w % 2 == 0 and crop_h % 2 == 0
    # Largest 9:16 window in 1920x1080 is 608x1080; margin shrinks it.
    assert crop_w < 608 and crop_h < 1080
    assert abs(crop_w / crop_h - 9 / 16) < 0.01
    centers = [(60, 540)] * 36 + [(1860, 540)] * 72
    result = build_fancam_path(series_from_centers(centers), W, H, config)
    for p in result["points"]:
        assert 0 <= p["x"] and p["x"] + result["crop_w"] <= W
        assert 0 <= p["y"] and p["y"] + result["crop_h"] <= H


def test_landscape_output_keeps_dynamic_aspect_and_source_bounds():
    config = FancamConfig(out_w=1920, out_h=840)
    crop_w, crop_h = base_crop_size(W, H, config)
    assert abs(crop_w / crop_h - 1920 / 840) < 0.01
    assert parse_out_size("1920x840") == (1920, 840)
    result = build_fancam_path(
        series_from_centers([(960, 540)] * 49), W, H, config)
    assert abs(result["report"]["cropWidth"] / result["report"]["cropHeight"]
               - 1920 / 840) < 0.01
    assert result["report"]["cropWidth"] <= crop_w
    assert result["report"]["cropHeight"] <= crop_h
    assert result["report"]["aspectRatioPreserved"]
    assert all(0 <= p["x"] <= W - result["crop_w"]
               for p in result["points"])


@pytest.mark.parametrize(
    "method,window,order",
    [("current", 7, 2), ("moving-average", 7, 2),
     ("savitzky-golay", 11, 2), ("one-euro", 7, 2)])
def test_smoothing_methods_are_selectable_and_report_parameters(
        method, window, order):
    centers = [(960 + 20 * math.sin(i / 8) + (i % 3), 540)
               for i in range(73)]
    config = FancamConfig(
        smooth_method=method, smooth_window=window, smooth_polyorder=order)
    report = build_fancam_path(
        series_from_centers(centers), W, H, config)["report"]
    assert report["smoothMethod"] == method
    assert report["subjectCenterDisplacementMedianPx"] is not None
    assert report["subjectCenterDisplacementP95Px"] >= (
        report["subjectCenterDisplacementMedianPx"])
    assert report["subjectOccupancyMin"] <= report["subjectOccupancyMax"]
    assert report["effectiveUpscaleFactorMin"] <= (
        report["effectiveUpscaleFactorMax"])
    if method in ("moving-average", "savitzky-golay"):
        assert report["smoothParameters"]["windowDurationSec"] > 0


def test_portrait_margin():
    crop_w, crop_h = base_crop_size(1080, 1920, FancamConfig(margin_ratio=0.15))
    assert (crop_w, crop_h) == (918, 1632)  # 85% of frame, design default


def test_head_anchor_keeps_first_face_in_frame_with_target_headroom():
    series = []
    for i in range(12):
        x = 600 + i * 2
        series.append({
            "t": i / 12,
            "box": (x - 100, 300, x + 100, 800),
            "face": (x - 40, 330, x + 40, 420),
        })
    result = build_fancam_path(
        series, W, H,
        FancamConfig(smooth_strength=0, anchor_lock=True,
                     headroom_target=0.06))
    report = result["report"]
    first = result["points"][0]
    crop_top = first["y"]
    assert 0.05 <= (330 - crop_top) / result["crop_h"] <= 0.07
    assert report["faceInFrameRatio"] == 1.0
    assert report["headroomMedian"] == pytest.approx(0.06, abs=0.01)
    assert report["anchorOutputCoordinate"] == [0.5, 0.06]


def test_opening_lookahead_keeps_fast_moving_face_in_frame():
    series = []
    for i in range(25):
        t = i / 12
        x = 420 + 120 * t
        top = 70
        series.append({
            "t": t,
            "box": (x - 120, top, x + 120, top + 440),
            "face": (x - 38, top, x + 38, top + 90),
        })
    result = build_fancam_path(
        series, W, H,
        FancamConfig(
            smooth_strength=0.9, smooth_sigma=2, subject_occupancy=0.76,
            anchor_lock=True, headroom_target=0.06,
            max_speed_px=12, max_accel_px=3))
    report = result["report"]
    assert report["openingFaceDetectionSamples"] == 22
    assert report["openingFaceInFrameRatio"] >= 0.95
    assert report["faceInFrameRatio"] >= 0.95
    assert report["subjectOccupancyMedian"] == pytest.approx(0.76, abs=0.01)
    assert report["cropAccelerationP95PxPerFrame2"] <= 3.01
    assert report["measuredCropAccelerationPxPerFrame2"] <= 3.01
    assert report["cropAccelerationLimitStatus"] == "pass"
    assert result["points"][0]["y"] == pytest.approx(
        70 - result["crop_h"] * 0.06, abs=1)


def test_stability_first_preset_enforces_motion_limits_and_occupancy():
    preset_path = os.path.join(
        os.path.dirname(__file__), "..", "presets", "stability-first.json")
    with open(preset_path, encoding="utf-8") as file:
        preset = json.load(file)
    parameters = preset["parameters"]
    config = FancamConfig(
        margin_ratio=parameters["margin"],
        smooth_strength=parameters["smooth"],
        smooth_sigma=parameters["smooth_sigma"],
        subject_occupancy=parameters["subject_occupancy"],
        max_speed_px=parameters["max_speed_px"],
        max_accel_px=parameters["max_accel_px"],
        anchor_lock=parameters["anchor_lock"],
        headroom_target=parameters["headroom"])
    series = []
    for i in range(49):
        cx = 480 + i * 6 + 12 * math.sin(i / 3)
        top = 120 + 8 * math.sin(i / 4)
        series.append({
            "t": i / 12,
            "box": (cx - 100, top, cx + 100, top + 400),
            "face": (cx - 40, top + 24, cx + 40, top + 112),
        })
    result = build_fancam_path(series, 1280, 720, config)
    pts = result["points"]
    steps = [
        (b["x"] - a["x"], b["y"] - a["y"])
        for a, b in zip(pts, pts[1:])
    ]
    assert all(max(abs(dx), abs(dy)) <= 12.01 for dx, dy in steps)
    velocities = [max(abs(dx), abs(dy)) for dx, dy in steps]
    assert all(abs(b - a) <= 3.01 for a, b in zip(velocities, velocities[1:]))
    assert 0.73 <= result["report"]["subjectOccupancyMedian"] <= 0.80
    assert result["report"]["smoothParameters"]["gaussianSigmaFrames"] == 2
    assert result["report"]["anchorLock"] is True
    assert result["report"]["faceInFrameRatio"] == 1.0
    assert result["report"]["cropAccelerationP95PxPerFrame2"] <= 3.01
    assert result["report"]["measuredCropAccelerationPxPerFrame2"] <= 3.01
    assert result["report"]["cropAccelerationLimitStatus"] == "pass"


def test_preset_runner_forwards_stability_values(monkeypatch, tmp_path):
    from scripts import run_preset

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps([{"video": "synthetic.mp4", "duration": 2}]),
        encoding="utf-8")
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return type("Result", (), {"returncode": 0, "stdout": "",
                                   "stderr": ""})()

    monkeypatch.setattr(run_preset.subprocess, "run", run)
    assert run_preset.main([
        "--preset", os.path.join(
            os.path.dirname(__file__), "..", "presets", "stability-first.json"),
        "--manifest", str(manifest), "--out-dir", str(tmp_path / "out"),
    ]) == 0
    command = commands[0]
    for flag, value in (("--subject-occupancy", "0.76"),
                        ("--max-speed-px", "12.0"),
                        ("--max-accel-px", "3.0"),
                        ("--smooth-sigma", "2.0"),
                        ("--headroom", "0.06")):
        assert command[command.index(flag) + 1] == value
    assert "--anchor-lock" in command


def test_target_occupancy_and_wrist_containment_use_fixed_crop_size():
    centers = [(600 + 2 * i, 360) for i in range(49)]
    series = series_from_centers(centers, fps=12, box_w=160, box_h=400)
    for i, sample in enumerate(series):
        center_x = centers[i][0]
        sample["hands"] = [(center_x - 120, 520, 0.95),
                           (center_x + 120, 520, 0.96)]
        sample["poseEnabled"] = True
    config = FancamConfig(subject_occupancy=0.90)
    result = build_fancam_path(series, 1280, 720, config)
    report = result["report"]
    assert 0.88 <= report["subjectOccupancyMedian"] <= 0.92, report
    assert report["handsOutOfFrameRatio"] == 0.0, report
    assert report["handsVisibleSamples"] == len(series)
    assert report["cropSizeFixed"] is True
    assert report["cropFrameCount"] == len(series)
    assert len({(p["x"], p["y"]) for p in result["points"]}) > 1
    assert report["subjectTopHeadroomMedian"] is not None
    assert report["subjectTopHeadroomP90"] is not None
    assert report["subjectMinHeadroomMedian"] is not None
    assert report["subjectHeadroomTarget"] == 0.06
    assert report["subjectSmallHeadroomStatus"] in ("pass", "fail")
    assert report["stabilizationPasses"] == 2
    assert report["stabilizationMethod"] == "vidstabdetect+vidstabtransform"


def test_fixed_crop_never_leaves_source_bounds():
    centers = [(40 + i * 37, 540) for i in range(73)]
    result = build_fancam_path(
        series_from_centers(centers, fps=12, box_w=180, box_h=500),
        W, H)
    for p in result["points"]:
        assert p["x"] >= -1e-6
        assert p["y"] >= -1e-6
        assert p["x"] + result["crop_w"] <= W + 1e-6
        assert p["y"] + result["crop_h"] <= H + 1e-6


def test_keyframe_corrected_crop_center_tracks_keyframe():
    series = series_from_centers([(700, 540)] * 97, fps=12)
    keyframes = parse_keyframes({"keyframes": [
        {"time": 3.0, "cx": 1100 / W, "cy": 540 / H},
    ]})
    result = build_fancam_path(series, W, H, keyframes=keyframes)
    mid = min(result["points"], key=lambda p: abs(p["t"] - 3.0))
    assert abs(mid["cx"] * W - 1100) < 40
    assert abs(mid["cy"] * H - 540) < 40


def test_subject_and_hands_keep_fully_in_fixed_crop():
    series = []
    for i in range(49):
        cx = 150 + i * 12
        cy = 540
        series.append({
            "t": i / 12,
            "box": (cx - 80, cy - 200, cx + 80, cy + 200),
            "hands": [(cx - 150, cy - 50, 0.95),
                      (cx + 150, cy - 50, 0.96)],
            "poseEnabled": True,
        })
    result = build_fancam_path(series, W, H)
    assert result["report"]["subjectFullyInCropRatio"] >= 0.95
    assert result["report"]["handsOutOfFrameRatio"] == 0.0


# ---------------------------------------------------------------------------
# Keyframes
# ---------------------------------------------------------------------------

def test_keyframe_override_and_interpolation():
    # Automatic track sits at x=700 (wrong person); keyframes say the
    # subject is at 1100 between t=2 and t=4.
    centers = [(700, 540)] * 97  # 8 s @ 12 fps
    keyframes = parse_keyframes({"keyframes": [
        {"time": 2.0, "cx": 1100 / W, "cy": 0.5},
        {"time": 4.0, "cx": 1100 / W, "cy": 0.5},
    ]})
    result = build_fancam_path(series_from_centers(centers), W, H,
                               keyframes=keyframes)
    corrected = {round(c["t"], 3): c for c in result["correctedSubject"]}
    assert abs(corrected[2.0]["x"] - 1100) < 1.0
    assert abs(corrected[3.0]["x"] - 1100) < 1.0   # interpolated offset
    assert abs(corrected[4.0]["x"] - 1100) < 1.0
    # Offset fades back to the automatic track outside the range.
    assert abs(corrected[0.0]["x"] - 700) < 1.0
    assert abs(corrected[8.0]["x"] - 700) < 1.0
    assert 700 < corrected[1.0]["x"] < 1100        # mid-fade
    assert result["report"]["keyframesUsed"] is True
    assert result["report"]["keyframeCount"] == 2
    # Crop centre ends up near the corrected subject during the segment.
    mid = result["points"][36]  # t=3
    assert abs(mid["cx"] * W - 1100) < result["crop_w"] * 0.15


def test_keyframe_scale_warns_not_rendered():
    centers = [(960, 540)] * 37
    keyframes = parse_keyframes(
        {"keyframes": [{"time": 1.0, "cx": 0.5, "cy": 0.5, "scale": 1.3}]})
    result = build_fancam_path(series_from_centers(centers), W, H,
                               keyframes=keyframes)
    assert any("keyframe scale is not rendered" in w
               for w in result["report"]["warnings"])


def test_keyframe_format_errors():
    expect_value_error(lambda: parse_keyframes({"nope": []}), "unknown")
    expect_value_error(lambda: parse_keyframes({}), "keyframes")
    expect_value_error(
        lambda: parse_keyframes({"keyframes": [{"time": 1, "cx": 0.5}]}),
        "missing required field 'cy'")
    expect_value_error(
        lambda: parse_keyframes(
            {"keyframes": [{"time": 1, "cx": 960, "cy": 0.5}]}),
        "normalised 0-1")
    expect_value_error(
        lambda: parse_keyframes(
            {"keyframes": [{"time": -1, "cx": 0.5, "cy": 0.5}]}),
        ">= 0")
    expect_value_error(
        lambda: parse_keyframes({"keyframes": [
            {"time": 1, "cx": 0.5, "cy": 0.5},
            {"time": 1, "cx": 0.6, "cy": 0.5}]}),
        "duplicate")
    expect_value_error(
        lambda: parse_keyframes(
            {"keyframes": [{"time": 1, "cx": 0.5, "cy": 0.5, "zoom": 2}]}),
        "unknown field")
    expect_value_error(
        lambda: parse_keyframes(
            {"keyframes": [{"time": 1, "cx": 0.5, "cy": 0.5, "scale": 0.5}]}),
        "scale")
    with tempfile.TemporaryDirectory() as d:
        bad = os.path.join(d, "bad.json")
        with open(bad, "w") as f:
            f.write("{not json")
        expect_value_error(lambda: load_keyframes(bad), "not valid JSON")
        expect_value_error(lambda: load_keyframes(os.path.join(d, "x.json")),
                           "not found")
    # The shipped example must parse.
    example = os.path.join(os.path.dirname(__file__), "..",
                           "examples", "keyframes.example.json")
    kfs = load_keyframes(example)
    assert len(kfs) == 2 and kfs[0].time == 12.7


# ---------------------------------------------------------------------------
# Report metrics
# ---------------------------------------------------------------------------

def test_report_metrics_and_lost_segments():
    # Visible 0-2 s, lost 2-3 s (12 samples), visible again to 5 s.
    centers = [(960, 540)] * 25 + [None] * 12 + [(960, 540)] * 24
    result = build_fancam_path(series_from_centers(centers), W, H)
    report = result["report"]
    assert report["totalSamples"] == 61
    assert report["subjectVisibleSamples"] == 49
    assert abs(report["subjectVisibleRatio"] - 49 / 61) < 1e-3
    assert len(report["lostSegments"]) == 1
    seg = report["lostSegments"][0]
    assert abs(seg["start"] - 25 / 12) < 0.01
    assert abs(seg["duration"] - 1.0) < 0.01
    # Subject dead centre, box fits the crop: perfect metrics.
    assert report["centerOffsetMedian"] == 0.0
    assert report["centerOffsetP90"] == 0.0
    assert report["subjectFullyInCropRatio"] == 1.0
    assert report["keyframesUsed"] is False


def test_report_offset_percentiles():
    # Subject parked 100 px right of where the (dead-zoned) crop sits:
    # offset = 100 / crop_w for every visible sample.
    centers = [(960, 540)] * 12 + [(1060, 540)] * 60
    config = FancamConfig(smooth_strength=0.0, dead_zone_ratio=0.4)
    result = build_fancam_path(series_from_centers(centers), W, H, config)
    expected = 100 / result["crop_w"]
    assert abs(result["report"]["centerOffsetP90"] - expected) < 0.01


def test_never_tracked_without_keyframes_errors():
    expect_value_error(
        lambda: build_fancam_path(series_from_centers([None] * 24), W, H),
        "never tracked")


# ---------------------------------------------------------------------------
# Highlights / expressions / parsing
# ---------------------------------------------------------------------------

def test_highlight_zoom_mirrors_effects():
    highlights = [(8.0, 11.0, 1.15), (20.0, 22.0, 1.3)]
    assert highlight_zoom_at(highlights, 0.0, ramp=0.8) == 1.0
    assert abs(highlight_zoom_at(highlights, 9.5, ramp=0.8) - 1.15) < 1e-9
    assert 1.0 < highlight_zoom_at(highlights, 8.4, ramp=0.8) < 1.15
    try:
        from person_track_crop import effects
    except ImportError:
        return  # mirror still tested above; alignment needs effects.py
    for t in [0, 8, 8.2, 8.4, 8.8, 9.5, 10.6, 11, 15, 20.5, 21, 22]:
        mine = highlight_zoom_at(highlights, t, ramp=0.8)
        theirs = effects.highlight_zoom_at(highlights, t, ramp=0.8)
        assert abs(mine - theirs) < 1e-9, (t, mine, theirs)


def test_highlight_default_is_off_and_safety_is_reported_when_enabled():
    series = series_from_centers([(960, 540)] * 73)
    plain = build_fancam_path(series, W, H)
    assert plain["report"]["highlights"] == []
    assert plain["report"]["highlightSafety"] == []
    assert plain["report"]["effectiveUpscaleFactorMin"] == (
        plain["report"]["effectiveUpscaleFactorMax"])

    pushed = build_fancam_path(
        series, W, H, highlights=[(1.0, 3.0, 1.1)])
    safety = pushed["report"]["highlightSafety"][0]
    assert safety["visibleSamples"] > 0
    assert safety["maxSubjectOccupancy"] is not None
    assert safety["boundaryViolations"] == 0
    assert pushed["report"]["effectiveUpscaleFactorMax"] > (
        pushed["report"]["effectiveUpscaleFactorMin"])


def test_expressions_constant_wh():
    centers = [(960 + 200 * math.sin(i / 10.0), 540) for i in range(121)]
    result = build_fancam_path(series_from_centers(centers), W, H)
    exprs = build_expressions(result["points"], result["crop_w"],
                              result["crop_h"])
    # w/h must be constant even ints: ffmpeg crop fixes them at config
    # time (t is NaN there) -- a t-expression would break the render.
    assert isinstance(exprs["crop_w_expr"], int)
    assert isinstance(exprs["crop_h_expr"], int)
    assert exprs["crop_w_expr"] % 2 == 0 and exprs["crop_h_expr"] % 2 == 0
    assert "clip((t-" in exprs["crop_x_expr"]
    assert exprs["expressionPoints"] < len(result["points"])
    graph = fallback_filtergraph(exprs, 720, 1280)
    assert graph.startswith("[0:v]crop=w=") and graph.endswith("[vout]")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not on PATH")
def test_ffmpeg_accepts_group_landscape_output():
    from person_track_crop.effects import build_filtergraph

    config = FancamConfig(out_w=1920, out_h=840)
    path = build_fancam_path(
        series_from_centers([(320, 180)] * 3, fps=2),
        640, 360, config)
    expressions = build_expressions(
        path["points"], path["crop_w"], path["crop_h"])
    graph = build_filtergraph(
        crop_w_expr=expressions["crop_w_expr"],
        crop_h_expr=expressions["crop_h_expr"],
        crop_x_expr=expressions["crop_x_expr"],
        crop_y_expr=expressions["crop_y_expr"],
        out_w=1920, out_h=840, duration=1.0, fade_out=0,
        cold_white="off", apply_highlights=False,
        brightness=0, sharpen=0)
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
         "testsrc=size=640x360:rate=2:duration=1",
         "-filter_complex", graph, "-map", "[vout]", "-frames:v", "1",
         "-f", "null", "-"],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-500:]


def test_piecewise_linear_expression():
    assert piecewise_linear_expression([(0.0, 42.0)]) == "42.00"
    expr = piecewise_linear_expression([(0.0, 100.0), (1.0, 200.0),
                                        (2.0, 200.0)])
    assert expr == "(100.00+100.00*clip((t-0.000)/1.000,0,1))"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not on PATH")
def test_balanced_crop_expression_ffmpeg_91_regression():
    pairs = [(0.0, 10.0)]
    for i in range(1, 101):
        pairs.append((float(i), pairs[-1][1] + (0.1 if i % 2 else -0.1)))
    expression = piecewise_linear_expression(pairs)
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
         "color=s=64x64:r=1:d=1", "-vf",
         f"crop=32:32:x='{expression}':y=0", "-frames:v", "1",
         "-f", "null", "-"],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[:500]


def test_parse_helpers():
    assert parse_out_size("720x1280") == (720, 1280)
    expect_value_error(lambda: parse_out_size("721x1280"), "even")
    expect_value_error(lambda: parse_out_size("big"), "720x1280")
    assert parse_highlight("8:11") == (8.0, 11.0, 1.15)
    assert parse_highlight("8:11:1.3") == (8.0, 11.0, 1.3)
    expect_value_error(lambda: parse_highlight("8"), "START:END")
    expect_value_error(lambda: parse_highlight("a:b"), "numbers")


def test_config_validation():
    expect_value_error(lambda: FancamConfig(out_w=721), "even")
    expect_value_error(lambda: FancamConfig(margin_ratio=0.9), "margin")
    expect_value_error(lambda: FancamConfig(smooth_strength=2), "smooth")


# ---------------------------------------------------------------------------
# End-to-end render on a synthetic clip (no model: trajectory is fed
# directly, effects graph + ffmpeg do the rest)
# ---------------------------------------------------------------------------

def test_ffmpeg_render_with_effects():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("skip: ffmpeg not installed")
        return
    try:
        from person_track_crop import effects
    except ImportError:
        print("skip: effects.py not present yet")
        return
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src.mp4")
        wm = os.path.join(d, "wm.png")
        out = os.path.join(d, "out.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=15:duration=4",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
             "-shortest", src], check=True)
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
             "-i", "color=c=white@0.8:size=80x40", "-frames:v", "1", wm],
            check=True)
        centers = [(320 + 60 * math.sin(i / 8.0), 180) for i in range(49)]
        config = FancamConfig(out_w=360, out_h=640)
        result = build_fancam_path(
            series_from_centers(centers, box_w=80, box_h=240),
            640, 360, config, highlights=[(1.0, 2.5, 1.15)])
        exprs = build_expressions(result["points"], result["crop_w"],
                                  result["crop_h"])
        graph = effects.build_filtergraph(
            crop_w_expr=exprs["crop_w_expr"],
            crop_h_expr=exprs["crop_h_expr"],
            crop_x_expr=exprs["crop_x_expr"],
            crop_y_expr=exprs["crop_y_expr"],
            out_w=360, out_h=640, duration=4.0,
            watermark=wm, watermark_pos="top-left",
            fade_out=1.0, cold_white="standard",
            highlights=[(1.0, 2.5, 1.15)], apply_highlights=True,
            highlight_ramp=config.highlight_ramp, has_audio=True)
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", src, "-i", wm,
             "-filter_complex", graph, "-map", "[vout]", "-map", "[aout]",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", out],
            check=True)
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "stream=codec_type,width,height", "-of", "csv=p=0", out],
            capture_output=True, text=True, check=True).stdout
        assert "video,360,640" in probe, probe
        assert "audio" in probe, probe


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok {name}")
    print(f"{len(tests)} fancam tests passed")
