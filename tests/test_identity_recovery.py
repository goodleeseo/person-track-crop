"""Synthetic identity recovery and cut/fade tests; no detector/model weights."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

cv2 = pytest.importorskip("cv2")

from person_track_crop import fancam  # noqa: E402
from person_track_crop.core import (  # noqa: E402
    _visible_intervals, normalize_sample_times, reidentify_target, render_fancam,
)
from person_track_crop.identity import appearance_descriptor  # noqa: E402


FPS = 12
DURATION = 4.0
TARGET = (100.0, 60.0, 220.0, 300.0)
OTHER = (420.0, 60.0, 540.0, 300.0)


def _synthetic_samples():
    samples = []
    for i in range(int(FPS * DURATION) + 1):
        t = i / FPS
        target_visible = t < 1.0 or t >= 2.0
        frame = np.full((360, 640, 3), 32, dtype=np.uint8)
        raw, appearances, tracked = [], [], []

        if target_visible:
            cv2.rectangle(frame, (100, 60), (219, 299), (0, 0, 255), -1)
            raw.append((np.asarray(TARGET), 0.99))
            appearances.append(appearance_descriptor(frame, TARGET))
            target_id = 7 if t < 1.0 else 42
            tracked.append((target_id, np.asarray(TARGET)))

        cv2.rectangle(frame, (420, 60), (539, 299), (0, 255, 0), -1)
        raw.append((np.asarray(OTHER), 0.99))
        appearances.append(appearance_descriptor(frame, OTHER))
        # During the occlusion ByteTrack assigns the target's old ID to the
        # other person. The appearance search must reject that false link.
        other_id = 9 if t < 1.0 else 7
        tracked.append((other_id, np.asarray(OTHER)))
        samples.append({"t": t, "raw": raw, "appearances": appearances,
                        "tracked": tracked})
    return samples


def test_reidentify_recovers_target_and_reports_switch_metrics():
    result = reidentify_target(
        _synthetic_samples(), track_id=7, ref_idx=0, width=640, height=360)
    series = result["series"]
    report = result["report"]

    assert all(sample["box"] is None for sample in series[12:24])
    assert all(sample["box"] == tuple(TARGET) for sample in series[24:])
    assert report["identityRecoveryAttempts"] == 1
    assert report["identityRecoverySuccesses"] == 1
    assert report["identityRecoverySuccessRate"] == 1.0
    assert report["idSwitchCount"] == 1
    assert report["identityRelinks"][0]["toTrackId"] == 42
    assert len(report["suspectedIdentitySwitches"]) == 1
    assert report["suspectedIdentitySwitches"][0]["timeSec"] == 1.0


def test_start_offset_is_normalized_before_identity_crop_and_gap_handling():
    start = 22.032
    samples = [
        {**sample, "t": sample["t"] + start}
        for sample in _synthetic_samples()
    ]
    normalized = normalize_sample_times(samples, start)
    assert normalized[0]["t"] == 0.0
    assert normalized[-1]["t"] == DURATION

    identity = reidentify_target(
        normalized, track_id=7, ref_idx=0, width=640, height=360)
    config = fancam.FancamConfig(
        out_w=180, out_h=320, margin_ratio=0.1, smooth_strength=0.0)
    path = fancam.build_fancam_path(
        identity["series"], 640, 360, config, highlights=[(2.0, 3.0, 1.15)])
    assert path["points"][0]["t"] == 0.0
    assert path["points"][-1]["t"] == DURATION
    assert path["report"]["lostSegments"][0]["start"] == 1.0
    assert path["report"]["lostSegments"][0]["end"] == 2.0
    assert _visible_intervals(path, DURATION) == [(0.0, 1.0), (2.0, DURATION)]
    assert identity["report"]["suspectedIdentitySwitches"][0]["timeSec"] == 1.0


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                    reason="ffmpeg/ffprobe not on PATH")
def test_occlusion_is_cut_and_both_audio_video_fade_at_join(tmp_path):
    source = str(tmp_path / "occlusion.mp4")
    output = str(tmp_path / "cut.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error",
         "-f", "lavfi", "-i",
         f"color=c=0x202020:s=640x360:r=24:d={DURATION}",
         "-f", "lavfi", "-i", f"sine=frequency=440:d={DURATION}",
         "-vf", ("drawbox=x=100:y=60:w=120:h=240:color=red:t=fill:"
                 "enable='lt(t,1)+gte(t,2)',"
                 "drawbox=x=420:y=60:w=120:h=240:color=green:t=fill"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", source], check=True)

    identity = reidentify_target(
        _synthetic_samples(), track_id=7, ref_idx=0, width=640, height=360)
    config = fancam.FancamConfig(
        out_w=180, out_h=320, margin_ratio=0.1, smooth_strength=0.0)
    path = fancam.build_fancam_path(
        identity["series"], 640, 360, config)
    path["report"].update(identity["report"])
    report = path["report"]
    assert report["idSwitchCount"] == 1
    assert len(report["lostSegments"]) == 1
    assert 0.24 <= report["removedRatio"] <= 0.27
    assert report["cutFadeSec"] == 0.15
    assert report["identityRecoverySuccessRate"] == 1.0

    options = {
        "watermark": None, "watermark_text": None,
        "watermark_pos": "top-left", "watermark_opacity": 0.85,
        "watermark_scale": None, "fade_out": 0.25, "cold_white": None,
    }
    frames, fps, applied, warnings, has_audio = render_fancam(
        source, 0.0, DURATION, path, config, [], options, output)
    assert frames == 72 and fps == 24
    assert applied and not warnings and has_audio

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type", "-show_entries", "format=duration",
         "-of", "json", output],
        capture_output=True, text=True, check=True)
    result = json.loads(probe.stdout)
    rendered_duration = float(result["format"]["duration"])
    assert abs(rendered_duration - 3.0) < 0.15, rendered_duration
    assert any(stream["codec_type"] == "audio"
               for stream in result["streams"])

    def frame_mean(seconds):
        cap = cv2.VideoCapture(output)
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
            ok, frame = cap.read()
            assert ok
            return float(frame.mean())
        finally:
            cap.release()

    # The outgoing and incoming edges at the one-second join both fade to
    # black; the following section returns to full brightness.
    assert frame_mean(0.99) < 8
    assert frame_mean(1.0) < 8
    assert frame_mean(1.2) > 20

    audio = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", output, "-vn", "-ac", "1",
         "-ar", "8000", "-f", "f32le", "pipe:1"],
        capture_output=True, check=True).stdout
    samples = np.frombuffer(audio, dtype=np.float32)

    def audio_rms(begin, end):
        segment = samples[int(begin * 8000):int(end * 8000)]
        return float(np.sqrt(np.mean(segment * segment)))

    steady = audio_rms(0.5, 0.7)
    assert audio_rms(0.98, 1.0) < steady * 0.2
    assert audio_rms(1.0, 1.02) < steady * 0.2
    assert audio_rms(1.2, 1.4) > steady * 0.5
