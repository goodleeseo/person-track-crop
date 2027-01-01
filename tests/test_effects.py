"""Tests for the fancam effects pipeline (person_track_crop.effects).

Pure-function tests plus a real ffmpeg run on synthetic sources
(testsrc2 + sine + generated PNG; no real footage).  The ffmpeg
integration tests skip themselves when ffmpeg/ffprobe are missing.

Run: python tests/test_effects.py   (or: python -m pytest tests/)
"""
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from person_track_crop.effects import (  # noqa: E402
    COLD_WHITE_PRESETS,
    build_filtergraph,
    cold_white_filter,
    highlight_zoom_at,
    highlight_zoom_expression,
    validate_highlights,
)

BASE = dict(
    crop_w_expr=404,
    crop_h_expr=720,
    crop_x_expr="if(lt(t,1),100,100+50*(t-1))",
    crop_y_expr=0,
    duration=30.0,
)


def assert_raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


def test_pipeline_order_and_labels():
    graph = build_filtergraph(
        **BASE, watermark=True, watermark_scale=0.25, has_audio=True
    )
    order = [graph.index(s) for s in
             ("crop=", "scale=720:1280", "colortemperature", "overlay=", "fade=")]
    assert order == sorted(order), graph  # watermark before fade
    assert graph.startswith("[0:v]crop=")
    assert "[1:v]" in graph and "[vout]" in graph and "[aout]" in graph
    # Commas inside the crop expression stay quoted.
    assert "x='if(lt(t,1),100,100+50*(t-1))'" in graph


def test_option_switches():
    plain = build_filtergraph(**BASE, cold_white=None, fade_out=0)
    assert "colortemperature" not in plain and "fade=" not in plain
    assert "[1:v]" not in plain and "[aout]" not in plain
    assert plain.endswith("[vout]") and ";" not in plain
    # Audio without fade still exposes [aout] via anull passthrough.
    audio = build_filtergraph(**BASE, fade_out=None, has_audio=True)
    assert "[0:a]anull[aout]" in audio and "afade" not in audio
    # Custom output size.
    big = build_filtergraph(**BASE, out_w=1080, out_h=1920)
    assert "scale=1080:1920" in big


def test_cold_white_presets():
    chains = {name: cold_white_filter(name)
              for name in ("light", "standard", "strong")}
    assert len(set(chains.values())) == 3  # all three differ
    temps = [COLD_WHITE_PRESETS[n]["temperature"]
             for n in ("light", "standard", "strong")]
    sats = [COLD_WHITE_PRESETS[n]["saturation"]
            for n in ("light", "standard", "strong")]
    assert temps == sorted(temps) and temps[0] > 6500  # cooler = higher K
    assert sats == sorted(sats, reverse=True) and sats[-1] >= 0.85
    for chain in chains.values():
        assert "colorbalance=" in chain and "eq=saturation=" in chain
    assert cold_white_filter(None) is None
    assert cold_white_filter("off") is None
    assert_raises(ValueError, cold_white_filter, "icy")


def test_fade_start_calculation():
    graph = build_filtergraph(**BASE, fade_out=1.0, has_audio=True)
    assert "fade=t=out:st=29:d=1" in graph
    assert "afade=t=out:st=29:d=1" in graph
    graph = build_filtergraph(**{**BASE, "duration": 2.5}, fade_out=0.5)
    assert "fade=t=out:st=2:d=0.5" in graph


def test_watermark_positions_and_alpha():
    expect = {
        "top-left": "overlay=x=24:y=24",
        "top-right": "overlay=x=W-w-24:y=24",
        "bottom-left": "overlay=x=24:y=H-h-160",
        "bottom-right": "overlay=x=W-w-24:y=H-h-160",
    }
    for pos, needle in expect.items():
        graph = build_filtergraph(**BASE, watermark="wm.png",
                                  watermark_pos=pos)
        assert needle in graph, (pos, graph)
    # Scale is a fraction of output width, even-truncated; opacity -> aa.
    graph = build_filtergraph(**BASE, watermark=True, watermark_scale=0.25,
                              watermark_opacity=0.5)
    assert "scale=180:-2" in graph and "colorchannelmixer=aa=0.5" in graph
    # Full opacity needs no alpha filter; native size needs no scale.
    graph = build_filtergraph(**BASE, watermark=True, watermark_opacity=1.0)
    assert "colorchannelmixer" not in graph


def test_text_watermark():
    graph = build_filtergraph(**BASE, watermark_text="@example: fan'cam",
                              watermark_pos="bottom-right")
    assert "drawtext=fontfile='" in graph
    assert "text='@example\\: fan\\'cam'" in graph  # escaped colon/quote
    assert "x=w-text_w-24:y=h-text_h-160" in graph
    assert "alpha=0.85" in graph
    assert_raises(FileNotFoundError, build_filtergraph, **BASE,
                  watermark_text="hi", watermark_fontfile="/no/such/font.ttf")
    assert_raises(ValueError, build_filtergraph, **BASE,
                  watermark=True, watermark_text="hi")


def test_parameter_validation():
    bad = [
        dict(duration=0), dict(duration=-1), dict(fade_out=-0.5),
        dict(fade_out=31), dict(cold_white="warm"),
        dict(watermark_pos="center"), dict(watermark_opacity=1.5),
        dict(watermark_opacity=-0.1), dict(watermark_scale=0),
        dict(watermark_scale=1.5), dict(out_w=721), dict(out_h=0),
        dict(crop_x_expr=""), dict(crop_x_expr="1;[0:v]null"),
        dict(watermark_margin=-1),
    ]
    for override in bad:
        assert_raises(ValueError, build_filtergraph, **{**BASE, **override})


def test_highlight_validation_and_division_of_labour():
    assert validate_highlights([(1, 2, 1.15)], 30) == ((1.0, 2.0, 1.15),)
    for bad in ([(1, 2, 1.1)] * 3, [(2, 1, 1.1)], [(1, 2, 1.0)],
                [(1, 2, 2.5)], [(-1, 2, 1.1)], [(1, 31, 1.1)],
                [(1, 3, 1.1), (2, 4, 1.1)], [(1, 2)]):
        assert_raises(ValueError, validate_highlights, bad, 30)
    # Non-empty highlights without an explicit owner must refuse to
    # guess (double push-in protection).
    assert_raises(ValueError, build_filtergraph, **BASE,
                  highlights=[(5, 7, 1.15)])
    # Owner = caller: plain scale, no zoom machinery.
    graph = build_filtergraph(**BASE, highlights=[(5, 7, 1.15)],
                              apply_highlights=False)
    assert "scale=720:1280" in graph and "eval=frame" not in graph
    # Owner = effects: per-frame scale-up + centre crop back.
    graph = build_filtergraph(**BASE, highlights=[(5, 7, 1.15)],
                              apply_highlights=True)
    assert "eval=frame" in graph
    assert "crop=720:1280:x='(in_w-out_w)/2'" in graph
    # Time-varying crop w/h is rejected clearly (ffmpeg fixes w/h).
    assert_raises(ValueError, build_filtergraph,
                  **{**BASE, "crop_w_expr": "404-10*t"})
    assert_raises(ValueError, build_filtergraph,
                  **{**BASE, "crop_h_expr": "720-n"})


def test_highlight_expression_values():
    highlights = [(2.0, 4.0, 1.2), (6.0, 6.6, 1.1)]  # 2nd: short segment
    expr = highlight_zoom_expression(highlights, ramp=0.5)
    import math
    env = {"clip": lambda x, lo, hi: min(hi, max(lo, x)),
           "min": min, "max": max, "isnan": math.isnan,
           "exp": math.exp, "log": math.log, "cos": math.cos,
           "PI": math.pi,
           "if": lambda c, a, b: a if c else b}
    for t in (0.0, 1.9, 2.0, 2.25, 2.5, 3.0, 3.75, 4.0, 5.0,
              6.0, 6.3, 6.6, 7.0):
        py_expr = expr.replace("if(", "iff(")
        got = eval(py_expr, {"__builtins__": {}},  # noqa: S307
                   {**env, "iff": env["if"], "t": t})
        want = highlight_zoom_at(highlights, t, ramp=0.5)
        assert abs(got - want) < 1e-9, (t, got, want)
    assert highlight_zoom_at(highlights, 0.0) == 1.0      # outside
    assert highlight_zoom_at(highlights, 3.0) == 1.2      # plateau
    assert abs(highlight_zoom_at(highlights, 6.3) - 1.1) < 1e-9  # peak
    assert highlight_zoom_expression([]) == "1"


def test_log_zoom_supports_smoothstep_and_cosine_easing():
    segment = [(0.0, 1.0, 1.15)]
    assert 1.0 < highlight_zoom_at(
        segment, 0.25, ramp=0.5, easing="cosine") < 1.15
    expression = highlight_zoom_expression(
        segment, ramp=0.5, easing="cosine")
    assert "exp(log(1.15)" in expression and "cos(PI*" in expression


# ---------------------------------------------------------------------------
# Real ffmpeg runs on synthetic sources
# ---------------------------------------------------------------------------

def _run(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"{cmd[0]} failed: {proc.stderr[-800:]}"
    return proc


def _frame_rgb(path, t, w, h):
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(t), "-i", path,
         "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True)
    assert proc.returncode == 0, proc.stderr[-400:]
    data = proc.stdout
    assert len(data) == w * h * 3, (len(data), w, h)
    return data


def test_ffmpeg_end_to_end():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("  (skipped: ffmpeg/ffprobe not found)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        wm = os.path.join(tmp, "wm.png")
        _run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
              "-i", "color=c=red@0.9:s=120x40,format=rgba",
              "-frames:v", "1", wm])
        graph = build_filtergraph(
            crop_w_expr=202, crop_h_expr=360,
            crop_x_expr="100+30*t", crop_y_expr=0,
            out_w=360, out_h=640, duration=3.0,
            watermark=wm, watermark_scale=0.25, watermark_opacity=0.85,
            fade_out=1.0, cold_white="standard",
            highlights=[(1.0, 2.0, 1.2)], apply_highlights=True,
            has_audio=True,
        )
        # Synthetic source with audio in input 0, watermark PNG as
        # input 1 -- exactly the documented caller contract.
        src = os.path.join(tmp, "src.mp4")
        _run(["ffmpeg", "-y", "-v", "error",
              "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=3",
              "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
              "-c:v", "mpeg4", "-c:a", "aac", "-shortest", src])
        out = os.path.join(tmp, "out.mp4")
        _run(["ffmpeg", "-y", "-v", "error", "-i", src, "-i", wm,
              "-filter_complex", graph,
              "-map", "[vout]", "-map", "[aout]",
              "-c:v", "mpeg4", "-c:a", "aac", "-t", "3", out])
        probe = _run(["ffprobe", "-v", "error", "-show_entries",
                      "stream=codec_type,width,height",
                      "-show_entries", "format=duration",
                      "-of", "csv", out]).stdout
        assert "video,360,640" in probe and "audio" in probe, probe
        duration = float([ln for ln in probe.splitlines()
                          if ln.startswith("format,")][0].split(",")[1])
        assert abs(duration - 3.0) < 0.2, duration
        # Watermark: red patch inside the top-left safe zone at t=0.5.
        frame = _frame_rgb(out, 0.5, 360, 640)
        i = (30 * 360 + 30) * 3
        r, g, b = frame[i], frame[i + 1], frame[i + 2]
        assert r > 150 and r > g + 60 and r > b + 60, (r, g, b)
        # Fade: last 0.1 s is near black.
        frame = _frame_rgb(out, 2.9, 360, 640)
        assert sum(frame) / len(frame) < 25, sum(frame) / len(frame)


def test_ffmpeg_text_watermark():
    if not shutil.which("ffmpeg"):
        print("  (skipped: ffmpeg not found)")
        return
    try:
        graph = build_filtergraph(
            crop_w_expr=202, crop_h_expr=360, crop_x_expr=100, crop_y_expr=0,
            out_w=360, out_h=640, duration=1.0,
            watermark_text="@example", fade_out=0.5, cold_white="strong",
        )
    except FileNotFoundError:
        print("  (skipped: no system font for drawtext)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.mp4")
        _run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
              "-i", "testsrc2=size=640x360:rate=30:duration=1",
              "-filter_complex", graph, "-map", "[vout]",
              "-c:v", "mpeg4", "-t", "1", out])
        assert os.path.getsize(out) > 0


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok {name}")
    print(f"effects tests passed ({len(tests)} tests)")
