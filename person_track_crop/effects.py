"""Fancam-mode effects pipeline: one ffmpeg filtergraph, pure functions.

This module only *builds* an ffmpeg ``-filter_complex`` string; running
ffmpeg is the caller's job.  Pipeline order (single encode, per design):

    crop (per-frame expressions) -> scale to output size -> cold-white
    grade -> watermark (PNG overlay or drawtext) -> fade to black
    (+ synchronised audio afade when the source has audio)

The watermark is composited *before* the fade so it fades out together
with the picture.

Input/output label contract
---------------------------
- ``[0:v]`` is the source video; the result is labelled ``[vout]``.
- If ``has_audio=True`` the source audio ``[0:a]`` is labelled
  ``[aout]`` (afade applied, or ``anull`` passthrough when fading is
  disabled, so callers can always ``-map "[aout]"``).
- If a PNG watermark is enabled it must be the *second* input, i.e.
  the caller adds ``-i watermark.png`` after the source input so the
  image is ``[1:v]``.  A single still image is enough; overlay reuses
  the last frame (``eof_action=repeat`` is the overlay default).

Highlight zoom division of labour
---------------------------------
Highlight push-ins change the effective crop size, which is
trajectory territory.  To make double-zoom impossible,
``build_filtergraph`` refuses to guess: when ``highlights`` is
non-empty the caller must pass ``apply_highlights=True`` (this module
applies the zoom after the crop: ``scale`` with ``eval=frame`` to
``out * zoom`` then a centre crop back to the output size -- ffmpeg's
crop filter fixes w/h at configuration time, verified on ffmpeg 9.1,
so per-frame crop w/h expressions do not work) or
``apply_highlights=False`` (the caller's trajectory already contains
the zoom; highlights are only validated).
:func:`highlight_zoom_expression` / :func:`highlight_zoom_at` expose
the same easing and logarithmic zoom multiplier for callers that bake it in.
"""
from __future__ import annotations

import math
import os
import re
from typing import Iterable, Optional, Sequence, Tuple, Union

__all__ = [
    "COLD_WHITE_PRESETS",
    "DEFAULT_BRIGHTNESS",
    "DEFAULT_SHARPEN_CHROMA",
    "DEFAULT_SHARPEN",
    "DEFAULT_SHARPEN_SIZE",
    "WATERMARK_POSITIONS",
    "build_filtergraph",
    "brightness_curve_filter",
    "estimate_global_luma_at",
    "face_local_brightness_filter",
    "face_track_brightness_filter",
    "cold_white_filter",
    "highlight_zoom_at",
    "highlight_zoom_expression",
    "validate_highlights",
]

_TIME_VAR = re.compile(r"\b(t|n|pos)\b")

Number = Union[int, float]
Expression = Union[str, Number]
Highlight = Tuple[float, float, float]  # (start_s, end_s, zoom)

DEFAULT_BRIGHTNESS = 0.0
DEFAULT_SHARPEN = 0.5
DEFAULT_SHARPEN_CHROMA = 0.25
DEFAULT_SHARPEN_SIZE = 5
WATERMARK_POSITIONS = ("top-left", "top-right", "bottom-left", "bottom-right")

# ---------------------------------------------------------------------------
# Cold-white grade presets.
#
# Recipe rationale (fixed presets, deliberately NOT auto white balance --
# auto WB fights stage lighting and pushes skin yellow against a blue
# backdrop):
#   * colortemperature > 6500K cools the image (verified empirically:
#     higher temperature value = less red).  ``mix`` < 1 keeps it gentle
#     and limits the filter's overall darkening.
#   * colorbalance trims red / lifts blue, stronger in the highlights
#     than the midtones so whites go clean-cold while skin (midtones)
#     keeps some warmth; a small green trim removes the yellow cast.
#   * eq saturation slightly down (cold-white fancams are desaturated);
#     the separate calibrated global brightness lift runs exactly once
#     after this grade.
# Measured on synthetic patches (skin 0xC8A488 / warm white 0xF0E6D8):
#   light    skin -> (185,158,140)  white -> (224,224,220)
#   standard skin -> (170,151,142)  white -> (208,214,221)  B>R: cool
#   strong   skin -> (157,147,152)  white -> (195,207,230)
# Skin stays R>=B up to "standard"; "strong" is intentionally icy.
# These numbers still need calibration against real footage.
# ---------------------------------------------------------------------------
COLD_WHITE_PRESETS = {
    "light": {
        "temperature": 7000,
        "mix": 0.5,
        "colorbalance": {"rm": -0.03, "bm": 0.03, "rh": -0.04, "bh": 0.04},
        "saturation": 0.96,
        "contrast": 1.0,
    },
    "standard": {
        "temperature": 7600,
        "mix": 0.6,
        "colorbalance": {
            "rm": -0.05, "gm": -0.01, "bm": 0.05,
            "rh": -0.06, "gh": -0.02, "bh": 0.06,
        },
        "saturation": 0.93,
        "contrast": 1.0,
    },
    "strong": {
        "temperature": 8400,
        "mix": 0.75,
        "colorbalance": {
            "rs": -0.03, "bs": 0.04,
            "rm": -0.08, "gm": -0.03, "bm": 0.08,
            "rh": -0.10, "gh": -0.04, "bh": 0.10,
        },
        "saturation": 0.88,
        "contrast": 1.02,
    },
}

_COLD_WHITE_OFF = (None, "", "off", "none")

# Font candidates for text watermarks when no fontfile is given.
# Noto Sans TC first (design choice for Traditional Chinese text).
_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/noto/NotoSansTC-Regular.otf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)


def _fmt(value: float) -> str:
    """Compact float formatting for filter arguments (no sci notation)."""
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def _check_finite(name: str, value: Number) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


# ---------------------------------------------------------------------------
# Cold-white grade
# ---------------------------------------------------------------------------

def cold_white_filter(cold_white: Optional[str] = "standard") -> Optional[str]:
    """Return the ffmpeg filter chain for a cold-white preset, or None.

    ``cold_white`` is one of "light" / "standard" / "strong", or
    None / "off" / "none" to disable the grade.
    """
    if cold_white in _COLD_WHITE_OFF:
        return None
    if not isinstance(cold_white, str) or cold_white.lower() not in COLD_WHITE_PRESETS:
        raise ValueError(
            "cold_white must be one of 'light', 'standard', 'strong' "
            f"(or None/'off'), got {cold_white!r}"
        )
    preset = COLD_WHITE_PRESETS[cold_white.lower()]
    balance = ":".join(
        f"{key}={_fmt(val)}" for key, val in preset["colorbalance"].items()
    )
    return (
        f"colortemperature=temperature={preset['temperature']}"
        f":mix={_fmt(preset['mix'])}"
        f",colorbalance={balance}"
        f",eq=saturation={_fmt(preset['saturation'])}"
        f":contrast={_fmt(preset['contrast'])}"
    )


def brightness_curve_filter(mean_luma, p5_luma, target_mean=131.0,
                            max_lift=24.0, face_luma=None,
                            target_face=161.0):
    """Build one bounded luma curve that leaves black and p5 unchanged."""
    mean_luma = _check_finite("mean_luma", mean_luma)
    p5_luma = _check_finite("p5_luma", p5_luma)
    target_mean = _check_finite("target_mean", target_mean)
    if face_luma is not None:
        face_luma = _check_finite("face_luma", face_luma)
    target_face = _check_finite("target_face", target_face)
    max_lift = _check_finite("max_lift", max_lift)
    if not 0 <= p5_luma <= 255 or not 0 <= mean_luma <= 255:
        raise ValueError("measured luma values must be in [0, 255]")
    if (not 0 <= target_mean <= 255 or not 0 <= target_face <= 255
            or not 0 <= max_lift <= 255):
        raise ValueError("brightness targets and max_lift must be in [0, 255]")
    if mean_luma <= p5_luma or mean_luma >= target_mean or max_lift == 0:
        return None
    output_mean = min(target_mean, mean_luma + max_lift, 255.0)
    points = {0.0: 0.0, p5_luma: p5_luma,
              mean_luma: output_mean, 255.0: 255.0}
    if (face_luma is not None and p5_luma < face_luma <= 255
            and abs(face_luma - mean_luma) > 1e-3):
        face_output = min(target_face, face_luma + max_lift, 255.0)
        if ((face_luma > mean_luma and face_output >= output_mean)
                or (face_luma < mean_luma and face_output <= output_mean)):
            points[face_luma] = face_output
    encoded = " ".join(
        f"{_fmt(x / 255.0)}/{_fmt(y / 255.0)}"
        for x, y in sorted(points.items()))
    return f"curves=master='{encoded}':interp=pchip"


def estimate_global_luma_at(face_luma, mean_luma, p5_luma, target_mean,
                            max_lift=24.0):
    """Estimate face luma after the bounded global curve (linear fallback)."""
    face_luma = _check_finite("face_luma", face_luma)
    mean_luma = _check_finite("mean_luma", mean_luma)
    p5_luma = _check_finite("p5_luma", p5_luma)
    target_mean = _check_finite("target_mean", target_mean)
    max_lift = _check_finite("max_lift", max_lift)
    output_mean = min(target_mean, mean_luma + max_lift, 255.0)
    points = [(0.0, 0.0), (p5_luma, p5_luma),
              (mean_luma, output_mean), (255.0, 255.0)]
    if face_luma <= points[0][0]:
        return 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if face_luma <= x1:
            if x1 == x0:
                return y0
            ratio = (face_luma - x0) / (x1 - x0)
            return y0 + ratio * (y1 - y0)
    return 255.0


def face_local_brightness_filter(gain, cx_expr, cy_expr, rx_expr, ry_expr):
    """Build one spatial luma lift with an elliptical feathered mask."""
    gain = _check_finite("gain", gain)
    if gain < 0:
        raise ValueError("face local gain must be non-negative")
    cx_expr, cy_expr = str(cx_expr), str(cy_expr)
    rx_expr, ry_expr = str(rx_expr), str(ry_expr)
    ellipse = (
        f"sqrt(((X-({cx_expr}))/{rx_expr})*((X-({cx_expr}))/{rx_expr})"
        f"+((Y-({cy_expr}))/{ry_expr})*((Y-({cy_expr}))/{ry_expr}))"
    )
    mask = f"if(lt(d,1),clip((1-d)/0.25,0,1),0)"
    return (
        "geq="
        f"lum='clip(p(X,Y)+{_fmt(gain)}*"
        f"if(lt(({ellipse}),1),clip((1-({ellipse}))/0.25,0,1),0),0,255)':"
        "cb='128+(cb(X,Y)-128)':cr='128+(cr(X,Y)-128)'"
    )


def face_track_brightness_filter(gain, track, crop_w, crop_h,
                                 crop_x_expr, crop_y_expr,
                                 out_w, out_h):
    """Map a smoothed source-space face trajectory into the rendered frame."""
    if gain <= 0 or not track:
        return None

    def _value_expr(values, key):
        if len(values) == 1:
            return _fmt(values[0][key])
        expr = _fmt(values[-1][key])
        for left, right in reversed(list(zip(values, values[1:]))):
            t0, t1 = left["t"], right["t"]
            v0, v1 = left[key], right[key]
            if t1 <= t0:
                continue
            segment = (
                f"{_fmt(v0)}+(t-{_fmt(t0)})*"
                f"({_fmt(v1)}-{_fmt(v0)})/{_fmt(t1-t0)}"
            )
            expr = f"if(between(t,{_fmt(t0)},{_fmt(t1)}),{segment},{expr})"
        return f"if(lt(t,{_fmt(values[0]['t'])}),{_fmt(values[0][key])},{expr})"

    cx_source = _value_expr(track, "cx")
    cy_source = _value_expr(track, "cy")
    rx_source = _value_expr(track, "rx")
    ry_source = _value_expr(track, "ry")
    sx = f"{out_w}/{crop_w}"
    sy = f"{out_h}/{crop_h}"
    cx = f"(({cx_source})-({crop_x_expr}))*({sx})"
    cy = f"(({cy_source})-({crop_y_expr})*({sy})"
    # Keep the y expression parenthesized correctly for crop-to-output mapping.
    cy = f"(({cy_source})-({crop_y_expr}))*(1.0*{out_h}/{crop_h})"
    rx = f"({rx_source})*({sx})"
    ry = f"({ry_source})*({sy})"
    return face_local_brightness_filter(gain, cx, cy, rx, ry)


def quality_filter_chain(brightness=DEFAULT_BRIGHTNESS,
                         sharpen=DEFAULT_SHARPEN, *,
                         brightness_curve=None,
                         sharpen_size=DEFAULT_SHARPEN_SIZE,
                         sharpen_chroma=DEFAULT_SHARPEN_CHROMA) -> Tuple[str, ...]:
    """Return at most one brightness operation and one parameterized unsharp."""
    brightness = _check_finite("brightness", brightness)
    sharpen = _check_finite("sharpen", sharpen)
    sharpen_chroma = _check_finite("sharpen_chroma", sharpen_chroma)
    if not -1.0 <= brightness <= 1.0:
        raise ValueError(f"brightness must be in [-1, 1], got {brightness}")
    if not 0.0 <= sharpen <= 5.0:
        raise ValueError(f"sharpen must be in [0, 5], got {sharpen}")
    if not -1.0 <= sharpen_chroma <= 1.0:
        raise ValueError(
            f"sharpen_chroma must be in [-1, 1], got {sharpen_chroma}")
    if (isinstance(sharpen_size, bool) or not isinstance(sharpen_size, int)
            or not 3 <= sharpen_size <= 23 or sharpen_size % 2 == 0):
        raise ValueError("sharpen_size must be an odd integer in [3, 23]")
    filters = []
    if brightness_curve is not None:
        if not isinstance(brightness_curve, str) or not brightness_curve.startswith(
                "curves=master="):
            raise ValueError("brightness_curve must be a generated master curves filter")
        filters.append(brightness_curve)
    elif brightness:
        filters.append(f"eq=brightness={_fmt(brightness)}")
    if sharpen:
        filters.append(
            f"unsharp={sharpen_size}:{sharpen_size}:{_fmt(sharpen)}:"
            f"{sharpen_size}:{sharpen_size}:{_fmt(sharpen_chroma)}")
    return tuple(filters)


# ---------------------------------------------------------------------------
# Highlights (smooth push-in)
# ---------------------------------------------------------------------------

def validate_highlights(
    highlights: Iterable[Sequence[Number]], duration: Optional[float] = None
) -> Tuple[Highlight, ...]:
    """Validate/normalise highlight segments: 1-2 of (start, end, zoom).

    ``zoom`` is the push-in factor at the plateau (1.15 = 15% closer).
    Segments must be sorted, non-overlapping and inside ``duration``
    when given.  Returns a tuple of float triples.
    """
    if highlights is None:
        return ()
    items = list(highlights)
    if len(items) > 2:
        raise ValueError(
            f"at most 2 highlight segments are supported, got {len(items)}"
        )
    normalised = []
    for item in items:
        try:
            start, end, zoom = item
        except (TypeError, ValueError):
            raise ValueError(
                f"each highlight must be a (start, end, zoom) triple, got {item!r}"
            ) from None
        start = _check_finite("highlight start", start)
        end = _check_finite("highlight end", end)
        zoom = _check_finite("highlight zoom", zoom)
        if start < 0:
            raise ValueError(f"highlight start must be >= 0, got {start}")
        if end <= start:
            raise ValueError(
                f"highlight end ({end}) must be after start ({start})"
            )
        if duration is not None and end > duration:
            raise ValueError(
                f"highlight end ({end}) exceeds duration ({duration})"
            )
        if not 1.0 < zoom <= 2.0:
            raise ValueError(
                f"highlight zoom must be in (1.0, 2.0], got {zoom} "
                "(1.15 means push in 15%)"
            )
        normalised.append((start, end, zoom))
    for prev, cur in zip(normalised, normalised[1:]):
        if cur[0] < prev[1]:
            raise ValueError(
                "highlight segments must be sorted and non-overlapping, "
                f"got {prev} then {cur}"
            )
    return tuple(normalised)


def _ramp_seconds(start: float, end: float, ramp: float) -> float:
    # Cap the ramp at half the segment so short segments still peak at
    # the midpoint instead of never reaching full zoom.
    return min(ramp, (end - start) / 2.0)


def _ease(u: float, easing: str = "smoothstep") -> float:
    u = min(1.0, max(0.0, u))
    if easing == "cosine":
        return 0.5 - 0.5 * math.cos(math.pi * u)
    return u * u * (3.0 - 2.0 * u)


def highlight_zoom_at(
    highlights: Iterable[Sequence[Number]], t: float, ramp: float = 0.5,
    easing: str = "smoothstep",
) -> float:
    """Zoom multiplier at time ``t`` (Python mirror of the expression)."""
    ramp = _check_finite("ramp", ramp)
    if ramp <= 0:
        raise ValueError(f"ramp must be > 0, got {ramp}")
    if easing not in ("smoothstep", "cosine"):
        raise ValueError("easing must be 'smoothstep' or 'cosine'")
    zoom = 1.0
    for start, end, target in validate_highlights(highlights):
        r = _ramp_seconds(start, end, ramp)
        s = min(_ease((t - start) / r, easing),
                _ease((end - t) / r, easing))
        zoom = max(zoom, math.exp(math.log(target) * s))
    return zoom


def highlight_zoom_expression(
    highlights: Iterable[Sequence[Number]], ramp: float = 0.5,
    easing: str = "smoothstep",
) -> str:
    """ffmpeg expression (in ``t``) for the highlight zoom multiplier.

    Smoothstep in/out over ``ramp`` seconds at each segment edge
    (capped at half the segment).  Returns "1" when there are no
    highlights.  To apply it yourself, divide crop w/h by the
    multiplier and shift x/y by half the size change so the crop
    centre stays put -- or let :func:`build_filtergraph` do it with
    ``apply_highlights=True``.  Never do both (double push-in).
    """
    ramp = _check_finite("ramp", ramp)
    if ramp <= 0:
        raise ValueError(f"ramp must be > 0, got {ramp}")
    if easing not in ("smoothstep", "cosine"):
        raise ValueError("easing must be 'smoothstep' or 'cosine'")
    parts = []
    for start, end, target in validate_highlights(highlights):
        r = _ramp_seconds(start, end, ramp)

        def ease(u_expr: str) -> str:
            u = f"clip({u_expr},0,1)"
            if easing == "cosine":
                return f"(0.5-0.5*cos(PI*{u}))"
            return f"({u}*{u}*(3-2*{u}))"

        up = ease(f"(t-{_fmt(start)})/{_fmt(r)}")
        down = ease(f"({_fmt(end)}-t)/{_fmt(r)}")
        parts.append(f"exp(log({_fmt(target)})*min({up},{down}))")
    if not parts:
        return "1"
    expr = parts[0]
    for part in parts[1:]:
        expr = f"max({expr},{part})"
    # Filters may evaluate the expression once at configuration time
    # with t=NaN; guard so that evaluation yields "no zoom".
    return f"if(isnan(t),1,{expr})"


# ---------------------------------------------------------------------------
# Watermark helpers
# ---------------------------------------------------------------------------

def _overlay_xy(position: str, margin: int, bottom_margin: int) -> Tuple[str, str]:
    """overlay x/y expressions; W/H = main size, w/h = watermark size."""
    x = str(margin) if position.endswith("left") else f"W-w-{margin}"
    y = str(margin) if position.startswith("top") else f"H-h-{bottom_margin}"
    return x, y


def _drawtext_xy(position: str, margin: int, bottom_margin: int) -> Tuple[str, str]:
    """drawtext x/y expressions; w/h = frame size, text_w/text_h = text."""
    x = str(margin) if position.endswith("left") else f"w-text_w-{margin}"
    y = str(margin) if position.startswith("top") else f"h-text_h-{bottom_margin}"
    return x, y


def _escape_drawtext(text: str) -> str:
    # Inside drawtext's quoted text= value: backslash, quote, colon and
    # percent (expansion) are special.
    return (
        text.replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace(":", "\\:")
        .replace("%", "\\%")
    )


def _resolve_fontfile(fontfile: Optional[str]) -> str:
    if fontfile:
        if not os.path.isfile(fontfile):
            raise FileNotFoundError(
                f"watermark font file not found: {fontfile!r}. "
                "Pass watermark_fontfile with an existing .ttf/.otf path "
                "(Noto Sans TC recommended for Traditional Chinese)."
            )
        return fontfile
    for candidate in _FONT_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        "no default font found for the text watermark; pass "
        "watermark_fontfile with an existing .ttf/.otf path "
        "(Noto Sans TC recommended for Traditional Chinese), "
        "or use a PNG watermark instead."
    )


def _escape_expression(expr: Expression, name: str) -> str:
    """Validate a caller crop expression and quote it for the graph.

    Expressions are wrapped in single quotes so commas/colons inside
    (e.g. ``if(lt(t,1),...)``) survive filtergraph parsing.
    """
    if isinstance(expr, (int, float)) and not isinstance(expr, bool):
        return f"'{_fmt(_check_finite(name, expr))}'"
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError(f"{name} must be a non-empty expression string or number")
    if any(ch in expr for ch in ";\n\r[]"):
        raise ValueError(
            f"{name} must be a single ffmpeg expression "
            f"(no ';', '[' or ']' filtergraph syntax), got {expr!r}"
        )
    return "'" + expr.replace("\\", "\\\\").replace("'", "\\'") + "'"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_filtergraph(
    *,
    crop_w_expr: Expression,
    crop_h_expr: Expression,
    crop_x_expr: Expression,
    crop_y_expr: Expression,
    out_w: int = 720,
    out_h: int = 1280,
    duration: float,
    watermark: Union[bool, str, None] = None,
    watermark_text: Optional[str] = None,
    watermark_pos: str = "top-left",
    watermark_opacity: float = 0.85,
    watermark_scale: Optional[float] = None,
    watermark_margin: int = 24,
    watermark_bottom_margin: int = 160,
    watermark_fontfile: Optional[str] = None,
    watermark_fontsize: Optional[int] = None,
    fade_out: Optional[float] = 1.0,
    cold_white: Optional[str] = "standard",
    highlights: Iterable[Sequence[Number]] = (),
    apply_highlights: Optional[bool] = None,
    highlight_ramp: float = 0.5,
    highlight_easing: str = "smoothstep",
    has_audio: bool = False,
    brightness: float = DEFAULT_BRIGHTNESS,
    sharpen: float = DEFAULT_SHARPEN,
    brightness_curve: Optional[str] = None,
    sharpen_size: int = DEFAULT_SHARPEN_SIZE,
    sharpen_chroma: float = DEFAULT_SHARPEN_CHROMA,
    stabilization_input: Optional[str] = None,
    stabilization_smoothing: int = 90,
    face_local: Optional[Tuple[float, Sequence[dict]]] = None,
) -> str:
    """Build the fancam ``-filter_complex`` string.  See module docstring.

    Parameters
    ----------
    crop_*_expr:
        Crop window in source pixels.  ``crop_x_expr``/``crop_y_expr``
        are ffmpeg expressions in ``t`` evaluated every frame (the
        tracking trajectory); ``crop_w_expr``/``crop_h_expr`` must be
        constants -- ffmpeg's crop filter fixes w/h at configuration
        time (t is NaN there; verified on ffmpeg 9.1), so a ``t`` in
        w/h raises ValueError here instead of failing cryptically in
        ffmpeg.  Size changes over time belong in ``highlights``.  Keep w/h even integers to avoid chroma
        shift; pass even integers.
    out_w, out_h:
        Output size (positive even integers), default 720x1280.
    duration:
        Clip length in seconds (> 0); the fade-out start is computed
        from it, so it must match the trimmed clip exactly.
    watermark:
        Truthy (True or the PNG path, for readability) enables the PNG
        overlay; the caller must pass the PNG as the second input
        ``[1:v]``.  Mutually exclusive with ``watermark_text``.
    watermark_text:
        Text watermark via drawtext (needs an ffmpeg built with
        libfreetype; verified present on the dev machine).  Font from
        ``watermark_fontfile`` or a system Noto/DejaVu fallback.
    watermark_pos:
        "top-left" (default safe zone), "top-right", "bottom-left" or
        "bottom-right".  Bottom positions keep
        ``watermark_bottom_margin`` px clear of the bottom edge for
        platform caption UI; other edges use ``watermark_margin``.
    watermark_opacity:
        0.0-1.0, applied to the PNG alpha channel / drawtext alpha.
    watermark_scale:
        PNG: watermark width as a fraction of ``out_w`` (height keeps
        aspect); None keeps the PNG's native size.  Text: font size as
        a fraction of ``out_w`` unless ``watermark_fontsize`` is set.
    fade_out:
        Seconds of fade-to-black (and audio afade) at the end;
        0 or None disables.  Must not exceed ``duration``.
    cold_white:
        "light" / "standard" / "strong", or None/"off" to disable.
    brightness, brightness_curve, sharpen:
        At most one brightness operation and one unsharp filter run after
        the optional cold-white grade. A supplied brightness curve replaces
        the legacy brightness offset.
    stabilization_input:
        Optional vidstab transform file from the detection pass. When set,
        the transform pass runs before crop/scale.
    highlights, apply_highlights:
        1-2 (start, end, zoom) push-in segments.  If non-empty,
        ``apply_highlights`` must be set explicitly: True = this
        module applies the zoom; False = caller's crop
        expressions already contain the zoom (validation only).
    has_audio:
        Emit the ``[0:a] -> [aout]`` chain (afade or anull).
    """
    duration = _check_finite("duration", duration)
    if duration <= 0:
        raise ValueError(f"duration must be > 0 seconds, got {duration}")
    if fade_out is None:
        fade_out = 0.0
    fade_out = _check_finite("fade_out", fade_out)
    if fade_out < 0:
        raise ValueError(f"fade_out must be >= 0, got {fade_out}")
    if fade_out > duration:
        raise ValueError(
            f"fade_out ({fade_out}s) must not exceed duration ({duration}s)"
        )
    if highlight_easing not in ("smoothstep", "cosine"):
        raise ValueError(
            "highlight_easing must be 'smoothstep' or 'cosine'")
    for name, value in (("out_w", out_w), ("out_h", out_h)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if value % 2:
            raise ValueError(f"{name} must be even for yuv420 output, got {value}")
    if watermark_pos not in WATERMARK_POSITIONS:
        raise ValueError(
            f"watermark_pos must be one of {WATERMARK_POSITIONS}, "
            f"got {watermark_pos!r}"
        )
    opacity = _check_finite("watermark_opacity", watermark_opacity)
    if not 0.0 <= opacity <= 1.0:
        raise ValueError(f"watermark_opacity must be in [0, 1], got {opacity}")
    if watermark_scale is not None:
        watermark_scale = _check_finite("watermark_scale", watermark_scale)
        if not 0.0 < watermark_scale <= 1.0:
            raise ValueError(
                "watermark_scale must be in (0, 1] (fraction of output "
                f"width), got {watermark_scale}"
            )
    for name, value in (
        ("watermark_margin", watermark_margin),
        ("watermark_bottom_margin", watermark_bottom_margin),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    if watermark and watermark_text:
        raise ValueError(
            "watermark (PNG) and watermark_text are mutually exclusive; "
            "pick one"
        )
    grade = cold_white_filter(cold_white)  # validates cold_white
    quality_filters = quality_filter_chain(
        brightness, sharpen, brightness_curve=brightness_curve,
        sharpen_size=sharpen_size, sharpen_chroma=sharpen_chroma)
    if stabilization_input is not None:
        if not isinstance(stabilization_input, str) or not stabilization_input:
            raise ValueError("stabilization_input must be a non-empty path")
        if (isinstance(stabilization_smoothing, bool)
                or not isinstance(stabilization_smoothing, int)
                or stabilization_smoothing < 1):
            raise ValueError("stabilization_smoothing must be a positive integer")
    segments = validate_highlights(highlights, duration)
    if segments and apply_highlights is None:
        raise ValueError(
            "highlights given but apply_highlights is not set: pass "
            "apply_highlights=True to let effects apply the zoom, "
            "or apply_highlights=False if the crop expressions already "
            "contain the push-in (doing both would double-zoom)"
        )

    # crop w/h are fixed at configuration time in ffmpeg; reject
    # time-varying size expressions with a clear message.
    for name, expr in (("crop_w_expr", crop_w_expr),
                       ("crop_h_expr", crop_h_expr)):
        if isinstance(expr, str) and _TIME_VAR.search(expr):
            raise ValueError(
                f"{name} must be constant: ffmpeg crop fixes w/h at "
                "configuration time (t/n/pos are unavailable there). "
                "Put size changes in highlights instead."
            )

    chain = []
    if stabilization_input is not None:
        transform_path = (stabilization_input.replace("\\", "\\\\")
                          .replace(":", "\\:").replace("'", "\\'"))
        chain.append(
            f"vidstabtransform=input='{transform_path}'"
            f":smoothing={stabilization_smoothing}:optzoom=2:zoom=0"
            ":crop=black:interpol=bicubic")
    chain.append(
        "crop=w={}:h={}:x={}:y={}".format(
            _escape_expression(crop_w_expr, "crop_w_expr"),
            _escape_expression(crop_h_expr, "crop_h_expr"),
            _escape_expression(crop_x_expr, "crop_x_expr"),
            _escape_expression(crop_y_expr, "crop_y_expr"),
        ))
    if segments and apply_highlights:
        # Push-in: scale up by the zoom multiplier (per frame), then
        # centre-crop back to the output size.  Centre-preserving, so
        # the tracked subject stays where the trajectory put it.
        zoom = highlight_zoom_expression(
            segments, ramp=highlight_ramp, easing=highlight_easing)
        chain.append(
            "scale=w='trunc({w}*({z})/2)*2':h='trunc({h}*({z})/2)*2'"
            ":eval=frame:flags=lanczos".format(w=out_w, h=out_h, z=zoom)
        )
        chain.append(
            f"crop={out_w}:{out_h}:x='(in_w-out_w)/2':y='(in_h-out_h)/2'"
        )
    else:
        chain.append(f"scale={out_w}:{out_h}:flags=lanczos")
    chain.append("setsar=1")
    if grade:
        chain.append(grade)
    chain.extend(quality_filters)
    if face_local is not None:
        if not isinstance(face_local, tuple) or len(face_local) != 2:
            raise ValueError("face_local must be (gain, smoothed_face_track)")
        face_gain, face_track = face_local
        face_filter = face_track_brightness_filter(
            face_gain, face_track, crop_w_expr, crop_h_expr,
            crop_x_expr, crop_y_expr, out_w, out_h)
        if face_filter:
            chain.append(face_filter)

    fade = (
        f"fade=t=out:st={_fmt(duration - fade_out)}:d={_fmt(fade_out)}"
        if fade_out > 0
        else None
    )

    graphs = []
    if watermark:
        # PNG overlay: [1:v] -> scale/alpha -> overlay onto [base].
        wm_chain = ["format=rgba"]
        if watermark_scale is not None:
            wm_w = max(2, int(round(out_w * watermark_scale)) // 2 * 2)
            wm_chain.append(f"scale={wm_w}:-2")
        if opacity < 1.0:
            wm_chain.append(f"colorchannelmixer=aa={_fmt(opacity)}")
        ox, oy = _overlay_xy(watermark_pos, watermark_margin,
                             watermark_bottom_margin)
        graphs.append(f"[0:v]{','.join(chain)}[base]")
        graphs.append(f"[1:v]{','.join(wm_chain)}[wm]")
        tail = f"overlay=x={ox}:y={oy}"
        if fade:
            tail += f",{fade}"
        graphs.append(f"[base][wm]{tail}[vout]")
    else:
        if watermark_text:
            fontfile = _resolve_fontfile(watermark_fontfile)
            if watermark_fontsize is not None:
                fontsize = watermark_fontsize
            elif watermark_scale is not None:
                fontsize = max(8, int(round(out_w * watermark_scale)))
            else:
                fontsize = max(8, int(round(36 * out_w / 720)))
            if isinstance(fontsize, bool) or not isinstance(fontsize, int) \
                    or fontsize <= 0:
                raise ValueError(
                    f"watermark_fontsize must be a positive integer, "
                    f"got {fontsize!r}"
                )
            tx, ty = _drawtext_xy(watermark_pos, watermark_margin,
                                  watermark_bottom_margin)
            chain.append(
                "drawtext=fontfile='{font}':text='{text}'"
                ":fontsize={size}:fontcolor=white:alpha={alpha}"
                ":borderw=2:bordercolor=black@0.35:x={x}:y={y}".format(
                    font=fontfile.replace("\\", "\\\\").replace("'", "\\'")
                                 .replace(":", "\\:"),
                    text=_escape_drawtext(watermark_text),
                    size=fontsize,
                    alpha=_fmt(opacity),
                    x=tx,
                    y=ty,
                )
            )
        if fade:
            chain.append(fade)
        graphs.append(f"[0:v]{','.join(chain)}[vout]")

    if has_audio:
        if fade_out > 0:
            graphs.append(
                f"[0:a]afade=t=out:st={_fmt(duration - fade_out)}"
                f":d={_fmt(fade_out)}[aout]"
            )
        else:
            graphs.append("[0:a]anull[aout]")

    return ";".join(graphs)
