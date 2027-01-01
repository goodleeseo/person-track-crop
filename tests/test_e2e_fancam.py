"""End-to-end fancam render test on a fully synthetic clip.

No model weights and no real footage: the subject trajectory is known
exactly (slow traverse + high-frequency hand shake), so the report
metrics can be checked against the design targets (centre offset
median <= 0.08, p90 <= 0.15, jitter reduction >= 60%).  The clip is
rendered through the real path -- build_fancam_path ->
core.render_fancam -> effects.build_filtergraph -> ffmpeg -- twice
(cold-white standard vs off) so the grade direction is measured, not
assumed.  Skipped when ffmpeg/ffprobe or cv2 are unavailable.
"""
import json
import math
import os
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from person_track_crop import __version__, fancam as fc  # noqa: E402
from person_track_crop.core import render_fancam  # noqa: E402

W, H, DUR, FPS = 1280, 720, 6.0, 24


def _centre(t):
    """Subject centre: slow traverse (period 12 s) + hand shake."""
    return (640 + 150 * math.sin(2 * math.pi * t / 12)
            + 14 * math.sin(2 * math.pi * 3 * t)
            + 8 * math.sin(2 * math.pi * 5.3 * t + 1),
            360 + 40 * math.sin(2 * math.pi * t / 3)
            + 10 * math.sin(2 * math.pi * 4.1 * t))


def _probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height", "-show_entries",
         "format=duration", "-of", "json", path],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def _frame_at(path, sec):
    cap = cv2.VideoCapture(path)
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
        ok, frame = cap.read()
        assert ok, f"could not read frame at {sec}s from {path}"
        return frame
    finally:
        cap.release()


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                    reason="ffmpeg/ffprobe not on PATH")
def test_fancam_render_end_to_end(tmp_path):
    # Synthetic source: warm-white background, subject rectangle that
    # follows _centre(t), plus a sine audio track.
    xexpr = ("640+150*sin(2*PI*t/12)+14*sin(2*PI*3*t)"
             "+8*sin(2*PI*5.3*t+1)-100")
    yexpr = "360+40*sin(2*PI*t/3)+10*sin(2*PI*4.1*t)-240"
    src = str(tmp_path / "synth.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error",
         "-f", "lavfi", "-i", f"color=c=0xF0E6D8:s={W}x{H}:r={FPS}:d={DUR}",
         "-f", "lavfi", "-i", f"sine=frequency=440:d={DUR}",
         "-vf", f"drawbox=x='{xexpr}':y='{yexpr}':w=200:h=480"
                ":color=0x804020:t=fill",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
         "-shortest", src], check=True)

    watermark = str(tmp_path / "wm.png")
    img = np.zeros((72, 144, 4), dtype=np.uint8)
    img[:] = [255, 0, 255, 255]  # BGRA magenta, fully opaque
    assert cv2.imwrite(watermark, img)

    series = []
    for i in range(int(DUR * 12) + 1):
        t = i / 12
        cx, cy = _centre(t)
        series.append({"t": t, "box": (cx - 100, cy - 240, cx + 100, cy + 240)})
    config = fc.FancamConfig()  # defaults: 720x1280, smooth 0.45, ...
    highlights = [(2.0, 4.0, 1.15)]
    path = fc.build_fancam_path(series, W, H, config, highlights=highlights)
    report = path["report"]

    # Design targets (synthetic trajectory, known ground truth).
    assert report["subjectVisibleRatio"] == 1.0
    assert report["centerOffsetMedian"] <= 0.08, report
    assert report["centerOffsetP90"] <= 0.15, report
    assert report["subjectFullyInCropRatio"] >= 0.95, report
    assert report["jitterReductionPct"] >= 60.0, report
    assert report["maxCropSpeedCropWidthsPerSec"] <= 0.5, report

    bg_r_minus_b = {}
    for name, cold_white in (("cold", "standard"), ("off", "off")):
        out = str(tmp_path / f"out-{name}.mp4")
        opts = dict(watermark=watermark, watermark_text=None,
                    watermark_pos="top-left", watermark_opacity=0.85,
                    watermark_scale=0.2, fade_out=1.0,
                    cold_white=cold_white)
        frames, fps, applied, warnings, has_audio = render_fancam(
            src, 0, DUR, path, config, highlights, opts, out)
        assert applied and has_audio and not warnings
        assert frames == int(DUR * FPS) and fps == FPS

        probe = _probe(out)
        video = [s for s in probe["streams"] if s["codec_type"] == "video"]
        audio = [s for s in probe["streams"] if s["codec_type"] == "audio"]
        assert (video[0]["width"], video[0]["height"]) == (720, 1280)
        assert audio, "audio track missing"
        assert abs(float(probe["format"]["duration"]) - DUR) < 0.2

        mid = _frame_at(out, 1.0)  # before highlight and fade
        # Watermark: magenta in the top-left safe zone (BGR: B,R high).
        wm = mid[30:80, 30:150].reshape(-1, 3).mean(axis=0)
        assert wm[0] > 200 and wm[2] > 200 and wm[1] < 80, wm
        # Background patch away from subject and watermark.
        bg = mid[1100:1250, 550:700].reshape(-1, 3).mean(axis=0)
        bg_r_minus_b[name] = float(bg[2] - bg[0])
        # Last second fades to (near) black.
        last = _frame_at(out, DUR - 0.05)
        assert float(last.mean()) < 20, last.mean()

    # Cold-white direction, quantified: R-B must drop vs the ungraded
    # render of the same warm-white background.
    assert bg_r_minus_b["off"] > 0, bg_r_minus_b
    assert bg_r_minus_b["cold"] < bg_r_minus_b["off"] - 15, bg_r_minus_b


def test_version_and_cli_help():
    assert __version__ == "0.4.2"
    proc = subprocess.run(
        [sys.executable, "-m", "person_track_crop", "--help"],
        capture_output=True, text=True,
        cwd=os.path.join(os.path.dirname(__file__), ".."))
    assert proc.returncode == 0
    for flag in ("--fancam", "--keyframes", "--highlight", "--watermark",
                 "--cold-white", "--fade-out", "--out-size",
                 "--smooth-method", "--dead-zone-px", "--layout",
                 "--highlight-push", "--neutral-white-time",
                 "--lighting-transition-time"):
        assert flag in proc.stdout, flag


def test_cli_accepts_one_euro_and_group_layout_options(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "person_track_crop",
         "--video", str(tmp_path / "not-found.mp4"),
         "--model", str(tmp_path / "not-found.onnx"),
         "--out-dir", str(tmp_path / "out"), "--fancam",
         "--layout", "group-landscape",
         "--smooth-method", "one-euro",
         "--one-euro-min-cutoff", "1.2", "--one-euro-beta", "0.05",
         "--dead-zone-px", "3",
         "--highlight-push", "1.1", "--highlight-at", "1",
         "--highlight-duration", "0.8"],
        capture_output=True, text=True,
        cwd=os.path.join(os.path.dirname(__file__), ".."))
    assert proc.returncode == 1
    assert "video not found" in proc.stdout
    assert "One Euro parameters require" not in proc.stdout
