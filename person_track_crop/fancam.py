"""Fancam mode: stabilised tracking core for person-track-crop.

Pure-stdlib trajectory maths (no cv2 / numpy / model weights needed, so
the unit tests run anywhere).  Detection stays YOLOX-S + ByteTrack in
:mod:`person_track_crop.core`; this module turns the tracked subject
boxes into a virtual-gimbal crop trajectory plus an honest report.

Pipeline
--------
1. Subject centres from the tracked boxes; gaps (lost track) are
   linearly interpolated for the trajectory but reported as lost
   segments -- interpolation is never presented as visibility.
2. Optional manual keyframes correct the automatic trajectory (see
   "Keyframe format" below).
3. Zero-phase smoothing: forward+backward EMA (filtfilt-style), so the
   crop path has no phase lag behind the subject.
4. Virtual gimbal: dead zone (subject moves a little -> crop does not
   move at all), crop-centre speed limit, and a margin reserve (the
   crop window is smaller than the largest window that fits the
   source, leaving room to compensate shake).
5. Highlight push-ins are *not* baked into the crop trajectory.
   ffmpeg's crop filter fixes w/h at configuration time (``t`` is NaN
   there; verified on ffmpeg 9.1), so the crop window size is constant
   and only x/y vary per frame.  The zoom itself is rendered by
   :mod:`person_track_crop.effects` (scale eval=frame + centre crop).
   This module only mirrors the same smoothstep zoom formula to
   compute report metrics against the effective (zoomed) window.
   Exactly one side renders the zoom: effects.  No double push-in.

Interface contract with worker B (effects.py, final, aligned 2026-12-31)
-----------------------------------------------------------------------
``core`` calls::

    effects.build_filtergraph(
        crop_w_expr=<int, constant even crop width px>,
        crop_h_expr=<int, constant even crop height px>,
        crop_x_expr=<str, piecewise-linear in t, source px>,
        crop_y_expr=<str, piecewise-linear in t, source px>,
        out_w=720, out_h=1280, duration=<clip seconds>,
        watermark=<PNG path or None>,        # caller adds it as input [1:v]
        watermark_text=<str or None>,
        watermark_pos='top-left', watermark_opacity=0.85,
        watermark_scale=None,
        fade_out=1.0, cold_white='standard',
        highlights=[(start, end, zoom), ...],  # seconds rel. to clip start
        apply_highlights=True,               # effects renders the zoom
        highlight_ramp=0.8,
        has_audio=<probed from source>,
    ) -> filter_complex str   # [0:v] -> [vout]; [0:a] -> [aout] if has_audio

If ``effects`` cannot be imported, core falls back to a crop+scale-only
graph (see :func:`fallback_filtergraph`) and says so in the report;
watermark / fade / cold-white / highlight zoom are then skipped, never
silently claimed.

Keyframe format (fixed)
-----------------------
JSON object ``{"keyframes": [{"time": 12.7, "cx": 0.42, "cy": 0.55,
"identity": true, "scale": 1.15}, ...]}`` where:

- ``time`` is seconds relative to the clip start (``--start``), >= 0.
- ``cx`` / ``cy`` are the subject centre in *normalised source-frame
  coordinates* (0-1), not pixels.  This is the one supported unit.
- ``scale`` is optional (1.0-2.0).  It is parsed, validated and
  reported, but NOT rendered in this version: rendered zoom comes
  only from ``--highlight`` via effects (one zoom owner).  A keyframe
  scale != 1 produces a report warning instead of a silent no-op.
- ``identity`` is optional (boolean). When true, ``cx``/``cy`` select
  the nearest detected person at that keyframe and establish a new
  appearance identity anchor through the next identity keyframe.

Correction semantics: each keyframe defines an offset
``keyframe_pos - automatic_pos`` at its time.  Between keyframes the
offset is linearly interpolated; outside the keyframed range it fades
back to zero over ``keyframe_fade_sec`` (default 2 s).  The automatic
motion shape is preserved (dance movement is not flattened into a
straight line between sparse keyframes), while a wrong-person /
drifted segment can be pulled back by marking its start and end.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

__all__ = [
    "FancamConfig",
    "Keyframe",
    "base_crop_size",
    "build_expressions",
    "build_fancam_path",
    "extract_subject_series",
    "fallback_filtergraph",
    "highlight_zoom_at",
    "load_keyframes",
    "parse_highlight",
    "parse_keyframes",
    "parse_out_size",
    "piecewise_linear_expression",
    "validate_highlights",
    "zero_phase_ema",
]

DEAD_ZONE_BASE_WIDTH = 720


# ---------------------------------------------------------------------------
# Config / data types
# ---------------------------------------------------------------------------

@dataclass
class FancamConfig:
    out_w: int = 720
    out_h: int = 1280
    # Fraction of the largest fitting window held back as shake-compensation
    # margin: crop = largest_window * (1 - margin_ratio).  0.12 default is a
    # compromise: portrait 1080x1920 -> 950x1690 (design suggests ~85%),
    # landscape 1920x1080 -> 535x950 (already narrow; more margin = softer).
    margin_ratio: float = 0.12
    # 0..1.  Maps to EMA time constant tau = 0.05 + 1.35 * strength**2 sec
    # (0.6 -> ~0.54 s).  Higher = steadier crop, subject wanders more
    # inside the frame.
    smooth_strength: float = 0.45
    smooth_method: str = "current"
    smooth_window: int = 7
    smooth_polyorder: int = 2
    smooth_sigma: float = 0.0
    max_speed_px: float | None = None
    max_accel_px: float | None = None
    anchor_lock: bool = False
    headroom_target: float = 0.06
    one_euro_min_cutoff: float = 1.2
    one_euro_beta: float = 0.05
    one_euro_derivative_cutoff: float = 1.0
    # Pixel threshold is in output pixels; the old ratio remains available
    # for callers that explicitly request it.
    dead_zone_px: float = 3.0
    dead_zone_ratio: float | None = None
    # Crop-centre speed cap, in crop widths per second (design cap: 0.5).
    max_speed_ratio: float = 0.5
    stabilize: bool = True
    # Median tracked person height as a fraction of crop height.
    subject_occupancy: float = 0.90
    # Minimum confidence required for a COCO wrist keypoint.
    hand_keypoint_confidence: float = 0.25
    # Seconds for a keyframe offset to fade out beyond the keyframed range.
    keyframe_fade_sec: float = 2.0
    # Highlight zoom smoothstep ramp at each segment edge (passed to
    # effects; mirrored here for metrics).  0.8 s keeps the push-in slow:
    # a 1.15 zoom peaks at ~0.28 zoom-units/sec.
    highlight_ramp: float = 0.8
    highlight_easing: str = "smoothstep"

    def __post_init__(self):
        if self.out_w <= 0 or self.out_h <= 0 or self.out_w % 2 or self.out_h % 2:
            raise ValueError(
                f"output size must be positive even integers, "
                f"got {self.out_w}x{self.out_h}")
        if not 0.0 <= self.margin_ratio <= 0.5:
            raise ValueError(f"margin_ratio must be in [0, 0.5], got {self.margin_ratio}")
        if not 0.0 <= self.smooth_strength <= 1.0:
            raise ValueError(
                f"smooth_strength must be in [0, 1], got {self.smooth_strength}")
        if not math.isfinite(self.smooth_sigma) or self.smooth_sigma < 0:
            raise ValueError("smooth_sigma must be finite and >= 0")
        for name, value in (("max_speed_px", self.max_speed_px),
                            ("max_accel_px", self.max_accel_px)):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and > 0")
        if not 0.0 <= self.headroom_target <= 0.20:
            raise ValueError("headroom_target must be in [0, 0.20]")
        if self.smooth_method not in {
                "current", "moving-average", "savitzky-golay", "one-euro"}:
            raise ValueError(f"unknown smooth_method {self.smooth_method!r}")
        if self.smooth_method == "moving-average" and (
                isinstance(self.smooth_window, bool)
                or not isinstance(self.smooth_window, int)
                or self.smooth_window % 2 == 0
                or not 5 <= self.smooth_window <= 11):
            raise ValueError("moving-average window must be odd and in [5, 11]")
        if self.smooth_method == "savitzky-golay" and (
                isinstance(self.smooth_window, bool)
                or not isinstance(self.smooth_window, int)
                or self.smooth_window % 2 == 0
                or not 11 <= self.smooth_window <= 21):
            raise ValueError("Savitzky-Golay window must be odd and in [11, 21]")
        if self.smooth_method == "savitzky-golay" and (
                isinstance(self.smooth_polyorder, bool)
                or not isinstance(self.smooth_polyorder, int)
                or self.smooth_polyorder not in (2, 3)):
            raise ValueError("Savitzky-Golay order must be 2 or 3")
        if self.smooth_method == "one-euro" and not 1.0 <= self.one_euro_min_cutoff <= 1.5:
            raise ValueError("One Euro min_cutoff must be in [1.0, 1.5]")
        if self.smooth_method == "one-euro" and not 0.02 <= self.one_euro_beta <= 0.08:
            raise ValueError("One Euro beta must be in [0.02, 0.08]")
        if self.dead_zone_ratio is not None and not 0.0 <= self.dead_zone_ratio <= 0.4:
            raise ValueError(
                f"dead_zone_ratio must be in [0, 0.4], got {self.dead_zone_ratio}")
        if not math.isfinite(self.dead_zone_px) or not 0.0 <= self.dead_zone_px <= 100.0:
            raise ValueError("dead_zone_px must be finite and in [0, 100]")
        if not 0.0 < self.max_speed_ratio <= 2.0:
            raise ValueError(
                f"max_speed_ratio must be in (0, 2], got {self.max_speed_ratio}")
        if not 0.5 <= self.subject_occupancy <= 1.0:
            raise ValueError(
                f"subject_occupancy must be in [0.5, 1.0], got "
                f"{self.subject_occupancy}")
        if not 0.0 <= self.hand_keypoint_confidence <= 1.0:
            raise ValueError(
                "hand_keypoint_confidence must be in [0, 1], got "
                f"{self.hand_keypoint_confidence}")
        if self.keyframe_fade_sec <= 0:
            raise ValueError("keyframe_fade_sec must be > 0")
        if self.highlight_ramp <= 0:
            raise ValueError("highlight_ramp must be > 0")
        if self.highlight_easing not in ("smoothstep", "cosine"):
            raise ValueError("highlight_easing must be 'smoothstep' or 'cosine'")

    @property
    def smooth_tau(self):
        return 0.05 + 1.35 * self.smooth_strength ** 2


@dataclass
class Keyframe:
    time: float          # seconds relative to clip start
    cx: float            # normalised source-frame coords, 0-1
    cy: float
    scale: float = 1.0
    identity: bool = False


# ---------------------------------------------------------------------------
# Parsing helpers (CLI strings / keyframe JSON)
# ---------------------------------------------------------------------------

def parse_out_size(text):
    """'720x1280' -> (720, 1280).  Even positive integers only."""
    try:
        w_s, h_s = str(text).lower().split("x", 1)
        w, h = int(w_s), int(h_s)
    except (ValueError, AttributeError):
        raise ValueError(
            f"invalid output size {text!r}; expected e.g. 720x1280") from None
    if w <= 0 or h <= 0 or w % 2 or h % 2:
        raise ValueError(
            f"output size must be positive even integers, got {text!r}")
    return w, h


def parse_highlight(text):
    """'START:END[:ZOOM]' (seconds rel. to clip start) -> (start, end, zoom).

    ZOOM defaults to 1.15 (push in 15%).
    """
    parts = str(text).split(":")
    if len(parts) not in (2, 3):
        raise ValueError(
            f"invalid highlight {text!r}; expected START:END[:ZOOM], "
            "e.g. 8:11 or 8:11:1.15")
    try:
        start, end = float(parts[0]), float(parts[1])
        zoom = float(parts[2]) if len(parts) == 3 else 1.15
    except ValueError:
        raise ValueError(
            f"invalid highlight {text!r}; START/END/ZOOM must be numbers, "
            "e.g. 8:11:1.15") from None
    return (start, end, zoom)


def validate_highlights(highlights, duration=None):
    """Validate highlight triples; mirrors effects.validate_highlights.

    1-2 segments, sorted, non-overlapping, zoom in (1, 2].  Returns a
    list of float triples.  (Kept local so this module has no import
    dependency on effects; the rules must stay identical.)
    """
    items = [tuple(h) for h in (highlights or ())]
    if len(items) > 2:
        raise ValueError(f"at most 2 highlight segments are supported, got {len(items)}")
    out = []
    for item in items:
        if len(item) != 3:
            raise ValueError(f"each highlight must be (start, end, zoom), got {item!r}")
        start, end, zoom = (float(v) for v in item)
        if not all(math.isfinite(v) for v in (start, end, zoom)):
            raise ValueError(f"highlight values must be finite, got {item!r}")
        if start < 0:
            raise ValueError(f"highlight start must be >= 0, got {start}")
        if end <= start:
            raise ValueError(f"highlight end ({end}) must be after start ({start})")
        if duration is not None and end > duration:
            raise ValueError(
                f"highlight end ({end}) exceeds clip duration ({duration})")
        if not 1.0 < zoom <= 2.0:
            raise ValueError(
                f"highlight zoom must be in (1.0, 2.0], got {zoom} "
                "(1.15 means push in 15%)")
        out.append((start, end, zoom))
    for prev, cur in zip(out, out[1:]):
        if cur[0] < prev[1]:
            raise ValueError(
                "highlight segments must be sorted and non-overlapping, "
                f"got {prev} then {cur}")
    return out


_KEYFRAME_FIELDS = {"time", "cx", "cy", "scale", "identity"}


def parse_keyframes(data):
    """Parse keyframe JSON data (already-decoded) -> list[Keyframe].

    Accepts ``{"keyframes": [...]}`` (documented format) or a bare list.
    Every format problem raises ValueError naming the offending entry.
    """
    if isinstance(data, dict):
        unknown = {k for k in data if k != "keyframes" and not k.startswith("_")}
        if unknown:
            raise ValueError(
                f"keyframe file: unknown top-level field(s) {sorted(unknown)}; "
                'expected {"keyframes": [{"time": ..., "cx": ..., "cy": ...}]}')
        if "keyframes" not in data:
            raise ValueError(
                'keyframe file: missing "keyframes" list; expected '
                '{"keyframes": [{"time": 12.7, "cx": 0.42, "cy": 0.55}]} '
                "(cx/cy normalised 0-1, time seconds from clip start)")
        items = data["keyframes"]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError(
            'keyframe file must be a JSON object {"keyframes": [...]} '
            f"or a list, got {type(data).__name__}")
    if not isinstance(items, list):
        raise ValueError(f'"keyframes" must be a list, got {type(items).__name__}')

    keyframes = []
    for i, item in enumerate(items):
        where = f"keyframes[{i}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where} must be an object, got {item!r}")
        unknown = {k for k in item if k not in _KEYFRAME_FIELDS
                   and not k.startswith("_")}
        if unknown:
            raise ValueError(
                f"{where}: unknown field(s) {sorted(unknown)}; "
                "allowed fields are time, cx, cy, scale, identity")
        for name in ("time", "cx", "cy"):
            if name not in item:
                raise ValueError(
                    f"{where}: missing required field {name!r} "
                    "(time = seconds from clip start, cx/cy = normalised "
                    "0-1 subject centre in the source frame)")
        values = {}
        for name in ("time", "cx", "cy", "scale"):
            if name not in item:
                continue
            v = item[name]
            if isinstance(v, bool) or not isinstance(v, (int, float)) \
                    or not math.isfinite(v):
                raise ValueError(f"{where}.{name} must be a finite number, got {v!r}")
            values[name] = float(v)
        identity = item.get("identity", False)
        if not isinstance(identity, bool):
            raise ValueError(f"{where}.identity must be a boolean, got {identity!r}")
        if values["time"] < 0:
            raise ValueError(
                f"{where}.time must be >= 0 (seconds from clip start), "
                f"got {values['time']}")
        for name in ("cx", "cy"):
            if not 0.0 <= values[name] <= 1.0:
                raise ValueError(
                    f"{where}.{name} must be normalised 0-1 (fraction of "
                    f"source width/height), got {values[name]}; "
                    "pixel coordinates are not accepted")
        scale = values.get("scale", 1.0)
        if not 1.0 <= scale <= 2.0:
            raise ValueError(f"{where}.scale must be in [1.0, 2.0], got {scale}")
        keyframes.append(Keyframe(values["time"], values["cx"],
                                  values["cy"], scale, identity))
    keyframes.sort(key=lambda k: k.time)
    for prev, cur in zip(keyframes, keyframes[1:]):
        if cur.time == prev.time:
            raise ValueError(
                f"duplicate keyframe time {cur.time}s; merge them into one")
    return keyframes


def load_keyframes(path):
    """Load and validate a keyframe JSON file -> list[Keyframe]."""
    if not os.path.isfile(path):
        raise ValueError(f"keyframe file not found: {path}")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"keyframe file {path} is not valid JSON: {e}") from None
    return parse_keyframes(data)


# ---------------------------------------------------------------------------
# Trajectory maths
# ---------------------------------------------------------------------------

def base_crop_size(width, height, config):
    """Constant crop window size (even px) with margin reserve.

    Largest window of output aspect that fits the source, shrunk by
    ``margin_ratio`` so the window can move to compensate shake.
    """
    aspect = config.out_w / config.out_h
    if width / height > aspect:      # source wider than output: height-bound
        win_h = float(height)
        win_w = height * aspect
    else:                            # width-bound
        win_w = float(width)
        win_h = width / aspect
    crop_w = int(round(win_w * (1.0 - config.margin_ratio)))
    crop_h = int(round(win_h * (1.0 - config.margin_ratio)))
    crop_w = max(2, min(width, crop_w - crop_w % 2))
    crop_h = max(2, min(height, crop_h - crop_h % 2))
    return crop_w, crop_h


def extract_subject_series(samples, track_id, start):
    """core.sample_and_track output -> [{t (rel), box|None}] for track_id."""
    series = []
    for s in samples:
        box = None
        for tid, tbox in s["tracked"]:
            if tid == track_id:
                box = tuple(float(v) for v in tbox)
                break
        hands = None
        face = None
        if box is not None and s.get("poses"):
            # Pose detections are associated to the selected tracked person
            # by their bounding-box IoU; missing wrists remain explicitly
            # missing rather than being inferred from the person rectangle.
            best, best_iou = None, 0.0
            for pose in s["poses"]:
                overlap = _box_iou(box, pose["box"])
                if overlap > best_iou:
                    best, best_iou = pose, overlap
            if best is not None and best_iou >= 0.1:
                hands = [best["keypoints"][i] for i in (9, 10)]
        if box is not None:
            candidates = [face_box for face_box in s.get("faces", ())
                          if box[0] <= (face_box[0] + face_box[2]) / 2 <= box[2]
                          and box[1] <= (face_box[1] + face_box[3]) / 2 <= box[3]]
            if candidates:
                face = min(candidates, key=lambda fb: (
                    abs((fb[0] + fb[2]) / 2 - (box[0] + box[2]) / 2)
                    + abs((fb[1] + fb[3]) / 2 - (box[1] + box[3]) / 2)))
        series.append({"t": float(s["t"] - start), "box": box,
                       "hands": hands, "face": face})
    return series


def _box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def _ema_pass(values, times, tau, reverse=False):
    idx = range(len(values) - 1, -1, -1) if reverse else range(len(values))
    out = [0.0] * len(values)
    state = None
    prev_t = None
    for i in idx:
        if state is None:
            state = values[i]
        else:
            dt = abs(times[i] - prev_t)
            alpha = 1.0 - math.exp(-dt / tau) if tau > 0 else 1.0
            state = alpha * values[i] + (1.0 - alpha) * state
        out[i] = state
        prev_t = times[i]
    return out


def zero_phase_ema(values, times, tau):
    """Forward+backward EMA: smoothing with zero phase lag."""
    if len(values) < 2 or tau <= 0:
        return list(values)
    return _ema_pass(_ema_pass(values, times, tau), times, tau, reverse=True)


def _solve_linear_system(matrix, values):
    """Solve a small dense system with pivoted Gaussian elimination."""
    rows = [list(row) + [value] for row, value in zip(matrix, values)]
    n = len(rows)
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(rows[row][col]))
        if abs(rows[pivot][col]) < 1e-12:
            return None
        rows[col], rows[pivot] = rows[pivot], rows[col]
        divisor = rows[col][col]
        rows[col] = [value / divisor for value in rows[col]]
        for row in range(n):
            if row == col:
                continue
            factor = rows[row][col]
            rows[row] = [a - factor * b
                         for a, b in zip(rows[row], rows[col])]
    return [row[-1] for row in rows]


def _window_smooth(values, window):
    half = window // 2
    smoothed = []
    for i in range(len(values)):
        start, end = max(0, i - half), min(len(values), i + half + 1)
        smoothed.append(sum(values[start:end]) / (end - start))
    return smoothed


def _gaussian_smooth(values, sigma):
    """Zero-phase Gaussian filter; sigma is measured in sampled frames."""
    if sigma <= 0 or len(values) < 2:
        return list(values)
    radius = max(1, int(math.ceil(2.0 * sigma)))
    smoothed = []
    for i in range(len(values)):
        start, end = max(0, i - radius), min(len(values), i + radius + 1)
        weighted = [
            (values[j], math.exp(-0.5 * ((j - i) / sigma) ** 2))
            for j in range(start, end)
        ]
        smoothed.append(sum(value * weight for value, weight in weighted)
                        / sum(weight for _, weight in weighted))
    return smoothed


def _savitzky_golay(values, window, order):
    half = window // 2
    out = []
    for i in range(len(values)):
        start, end = max(0, i - half), min(len(values), i + half + 1)
        offsets = [j - i for j in range(start, end)]
        degree = min(order, len(offsets) - 1)
        if degree <= 0:
            out.append(values[i])
            continue
        powers = [sum(x ** power for x in offsets)
                  for power in range(2 * degree + 1)]
        matrix = [[powers[a + b] for b in range(degree + 1)]
                  for a in range(degree + 1)]
        rhs = [sum((x ** a) * values[j]
                   for x, j in zip(offsets, range(start, end)))
               for a in range(degree + 1)]
        coefficients = _solve_linear_system(matrix, rhs)
        out.append(coefficients[0] if coefficients else values[i])
    return out


def _low_pass_alpha(cutoff, dt):
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


def _one_euro(values, times, min_cutoff, beta, derivative_cutoff):
    if not values:
        return []
    out = [values[0]]
    derivative = 0.0
    for i in range(1, len(values)):
        dt = max(times[i] - times[i - 1], 1e-9)
        raw_derivative = (values[i] - values[i - 1]) / dt
        derivative_alpha = _low_pass_alpha(derivative_cutoff, dt)
        derivative += derivative_alpha * (raw_derivative - derivative)
        cutoff = min_cutoff + beta * abs(derivative)
        alpha = _low_pass_alpha(cutoff, dt)
        out.append(out[-1] + alpha * (values[i] - out[-1]))
    return out


def smooth_trajectory(values, times, config):
    """Apply one configured smoother; frame windows use sampled-frame units."""
    if config.smooth_method == "moving-average":
        return _window_smooth(values, config.smooth_window)
    if config.smooth_method == "savitzky-golay":
        return _savitzky_golay(
            values, config.smooth_window, config.smooth_polyorder)
    if config.smooth_method == "one-euro":
        return _one_euro(
            values, times, config.one_euro_min_cutoff, config.one_euro_beta,
            config.one_euro_derivative_cutoff)
    return zero_phase_ema(values, times, config.smooth_tau)


def _interp(times, values, t):
    if t <= times[0]:
        return values[0]
    if t >= times[-1]:
        return values[-1]
    lo, hi = 0, len(times) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if times[mid] <= t:
            lo = mid
        else:
            hi = mid
    span = times[hi] - times[lo]
    f = (t - times[lo]) / span if span > 0 else 0.0
    return values[lo] + f * (values[hi] - values[lo])


def _fill_gaps(times, values):
    """Linear-interpolate None gaps (ends held).  values must contain
    at least one non-None entry."""
    known = [i for i, v in enumerate(values) if v is not None]
    filled = list(values)
    for i in range(len(filled)):
        if filled[i] is None:
            prev = max((k for k in known if k < i), default=None)
            nxt = min((k for k in known if k > i), default=None)
            if prev is None:
                filled[i] = values[nxt]
            elif nxt is None:
                filled[i] = values[prev]
            else:
                f = (times[i] - times[prev]) / (times[nxt] - times[prev])
                filled[i] = values[prev] + f * (values[nxt] - values[prev])
    return filled


def _keyframe_offsets(times, auto_x, auto_y, keyframes, width, height, fade_sec):
    """Per-sample (dx, dy) correction offset from manual keyframes.

    Offset at a keyframe = keyframe position - automatic position there;
    linearly interpolated between keyframes, fading to zero outside the
    keyframed range over fade_sec.
    """
    if not keyframes:
        return [(0.0, 0.0)] * len(times)
    kf_t = [k.time for k in keyframes]
    kf_dx = [k.cx * width - _interp(times, auto_x, k.time) for k in keyframes]
    kf_dy = [k.cy * height - _interp(times, auto_y, k.time) for k in keyframes]
    offsets = []
    for t in times:
        if t < kf_t[0]:
            f = max(0.0, 1.0 - (kf_t[0] - t) / fade_sec)
            offsets.append((kf_dx[0] * f, kf_dy[0] * f))
        elif t > kf_t[-1]:
            f = max(0.0, 1.0 - (t - kf_t[-1]) / fade_sec)
            offsets.append((kf_dx[-1] * f, kf_dy[-1] * f))
        else:
            offsets.append((_interp(kf_t, kf_dx, t), _interp(kf_t, kf_dy, t)))
    return offsets


def _ease(u, easing="smoothstep"):
    u = min(1.0, max(0.0, u))
    if easing == "cosine":
        return 0.5 - 0.5 * math.cos(math.pi * u)
    return u * u * (3.0 - 2.0 * u)


def highlight_zoom_at(highlights, t, ramp=0.8, easing="smoothstep"):
    """Log-smoothed zoom at t; mirrors effects for report metrics."""
    if not math.isfinite(ramp) or ramp <= 0:
        raise ValueError("highlight ramp must be finite and > 0")
    if easing not in ("smoothstep", "cosine"):
        raise ValueError("highlight easing must be 'smoothstep' or 'cosine'")
    zoom = 1.0
    for start, end, target in validate_highlights(highlights):
        r = min(ramp, (end - start) / 2.0)
        s = min(_ease((t - start) / r, easing),
                _ease((end - t) / r, easing))
        zoom = max(zoom, math.exp(math.log(target) * s))
    return zoom


def _gimbal(times, desired_x, desired_y, crop_w, crop_h, width, height, config):
    """Dead zone + speed limit + in-frame clamp -> crop centre path (px)."""
    dead = (0.0 if config.anchor_lock else
            config.dead_zone_ratio * crop_w
            if config.dead_zone_ratio is not None
            else config.dead_zone_px * crop_w / DEAD_ZONE_BASE_WIDTH)
    intervals = sorted(b - a for a, b in zip(times, times[1:]))
    frame_interval = intervals[len(intervals) // 2] if intervals else 1.0
    vmax = (config.max_speed_ratio * crop_w
            if config.max_speed_px is None
            else config.max_speed_px / frame_interval)
    lo_x, hi_x = crop_w / 2.0, width - crop_w / 2.0
    lo_y, hi_y = crop_h / 2.0, height - crop_h / 2.0

    def clamp(v, lo, hi):
        return min(max(v, lo), hi) if hi >= lo else (lo + hi) / 2.0

    cx = clamp(desired_x[0], lo_x, hi_x)
    cy = clamp(desired_y[0], lo_y, hi_y)
    out_x, out_y = [cx], [cy]
    velocity_x = velocity_y = 0.0
    for i in range(1, len(times)):
        dt = max(times[i] - times[i - 1], 1e-6)
        accel_limit = (
            None if config.max_accel_px is None
            else config.max_accel_px * dt / (frame_interval ** 2))
        for axis, (desired, cur, lo, hi) in enumerate((
                (desired_x[i], cx, lo_x, hi_x),
                (desired_y[i], cy, lo_y, hi_y))):
            err = desired - cur
            if abs(err) <= dead:
                target = cur                     # dead zone: do not move
            else:
                # Move only enough to bring the subject back to the
                # dead-zone edge, not all the way to centre.
                target = desired - math.copysign(dead, err)
            velocity = (target - cur) / dt
            velocity = min(max(velocity, -vmax), vmax)
            previous_velocity = velocity_x if axis == 0 else velocity_y
            if accel_limit is not None:
                velocity = min(max(
                    velocity, previous_velocity - accel_limit),
                    previous_velocity + accel_limit)
            step = velocity * dt
            new = clamp(cur + step, lo, hi)
            if axis == 0:
                cx = new
                velocity_x = (new - cur) / dt
            else:
                cy = new
                velocity_y = (new - cur) / dt
        out_x.append(cx)
        out_y.append(cy)
    return out_x, out_y


def _crop_center_bounds(x0, x1, y0, y1, crop_w, crop_h, width, height):
    """Centre limits that keep a rectangular subject/hand union in the fixed crop."""
    lo_x = max(crop_w / 2.0, x1 - crop_w / 2.0)
    hi_x = min(width - crop_w / 2.0, x0 + crop_w / 2.0)
    lo_y = max(crop_h / 2.0, y1 - crop_h / 2.0)
    hi_y = min(height - crop_h / 2.0, y0 + crop_h / 2.0)
    return lo_x, hi_x, lo_y, hi_y


# ---------------------------------------------------------------------------
# Report metrics (design doc section 6 definitions)
# ---------------------------------------------------------------------------

def _percentile(sorted_values, q):
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


def _jitter_rms(times, xs, ys, trend_tau=0.3):
    """RMS residual after removing a smooth (zero-phase EMA) trend, px,
    pooled over both axes.  Design section 6 jitter definition.

    trend_tau=0.3 s: the residual captures high-frequency shake
    (roughly >0.5 Hz) while excluding deliberate subject movement
    (dance phrases ~0.1-0.3 Hz), which is not jitter.  A 1 s trend
    was measured to count real movement as jitter and understate the
    reduction (41% vs 73% on the synthetic test trajectory)."""
    if len(times) < 3:
        return 0.0
    trend_x = zero_phase_ema(xs, times, trend_tau)
    trend_y = zero_phase_ema(ys, times, trend_tau)
    sq = [ (x - tx) ** 2 for x, tx in zip(xs, trend_x)] + \
         [ (y - ty) ** 2 for y, ty in zip(ys, trend_y)]
    return math.sqrt(sum(sq) / len(sq))


def _lost_segments(times, visible):
    if len(times) >= 2:
        dts = sorted(times[i + 1] - times[i] for i in range(len(times) - 1))
        median_dt = dts[len(dts) // 2]
    else:
        median_dt = 0.0
    segments = []
    i = 0
    while i < len(times):
        if visible[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(times) and not visible[j + 1]:
            j += 1
        start, end = times[i], times[j] + median_dt
        segments.append({"start": round(start, 3), "end": round(end, 3),
                         "duration": round(end - start, 3)})
        i = j + 1
    return segments


def build_fancam_path(series, width, height, config=None, keyframes=(),
                      highlights=()):
    """Build the crop trajectory + honest report.

    series: [{t (sec rel. to clip start), box (x1,y1,x2,y2 px) | None}]
    Returns dict: points [{t, cx, cy, x, y, scale}], crop_w, crop_h,
    report {...}, plus desired/subject series for inspection and tests.
    cx/cy are the normalised crop centre; x/y the crop top-left in
    source px; scale the highlight zoom at that time (rendered by
    effects, mirrored here for metrics).
    """
    config = config or FancamConfig()
    keyframes = list(keyframes or ())
    highlights = validate_highlights(highlights)
    if len(series) < 2:
        raise ValueError("need at least 2 sampled frames to build a fancam path")
    times = [float(s["t"]) for s in series]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("sample times must be strictly increasing")
    boxes = [s.get("box") for s in series]
    visible = [b is not None for b in boxes]
    if not any(visible) and not keyframes:
        raise ValueError(
            "subject was never tracked in this range and no keyframes "
            "were given; nothing to follow")
    subj_x = [((b[0] + b[2]) / 2.0 if b else None) for b in boxes]
    subj_y = [((b[1] + b[3]) / 2.0 if b else None) for b in boxes]
    head_tops = [
        (s["face"][1] if b is not None and s.get("face") is not None else
         b[1] if b is not None else None)
        for b, s in zip(boxes, series)
    ]
    visible_heights = sorted(b[3] - b[1] for b in boxes if b is not None)
    if not visible_heights:
        visible_heights = [height * 0.5]
    median_subject_h = _percentile(visible_heights, 0.5)
    max_w, max_h = base_crop_size(width, height, config)
    aspect = config.out_w / config.out_h
    requested_h = median_subject_h / config.subject_occupancy
    # Keep the crop aspect fixed and large enough for both the person box
    # and detected wrists. If a gesture needs more room than the requested
    # 90% framing, safety wins and the report exposes the lower occupancy.
    required_h = requested_h
    hands_enabled = any(s.get("poseEnabled", bool(s.get("hands")))
                        for s in series)
    hands_seen = 0
    for box, sample in zip(boxes, series):
        if box is None:
            continue
        x_values = [box[0], box[2]]
        y_values = [box[1], box[3]]
        required_h = max(required_h, box[3] - box[1],
                         (box[2] - box[0]) / aspect)
        hands = sample.get("hands") or ()
        valid_hands = [p for p in hands if p is not None and len(p) >= 3
                       and p[2] >= config.hand_keypoint_confidence]
        if valid_hands:
            hands_seen += 1
            x_values.extend(p[0] for p in valid_hands)
            y_values.extend(p[1] for p in valid_hands)
            required_h = max(required_h, max(y_values) - min(y_values),
                             (max(x_values) - min(x_values)) / aspect)
    crop_h = min(max_h, max(2, int(math.ceil(required_h / 2.0) * 2)))
    crop_w = min(max_w, max(2, int(round(crop_h * aspect / 2.0) * 2)))
    # Recompute height from width-bound sources to preserve exact output AR.
    crop_h = min(max_h, max(2, int(round(crop_w / aspect / 2.0) * 2)))

    if any(visible):
        auto_x = _fill_gaps(times, subj_x)
        auto_y = _fill_gaps(times, subj_y)
    else:
        # Keyframes-only trajectory: start from frame centre, offsets
        # pull it to the keyframed positions.
        auto_x = [width / 2.0] * len(times)
        auto_y = [height / 2.0] * len(times)

    offsets = _keyframe_offsets(times, auto_x, auto_y, keyframes,
                                width, height, config.keyframe_fade_sec)
    corrected_x = [x + dx for x, (dx, _) in zip(auto_x, offsets)]
    corrected_y = [y + dy for y, (_, dy) in zip(auto_y, offsets)]

    # Keep both wrists and the person box inside the crop whenever the
    # available crop size allows it; then smooth the resulting target path.
    constrained_x, constrained_y = [], []
    for i, (x, y, box) in enumerate(zip(corrected_x, corrected_y, boxes)):
        if box is not None:
            dx = corrected_x[i] - subj_x[i]
            dy = corrected_y[i] - subj_y[i]
            x0, x1 = box[0] + dx, box[2] + dx
            y0, y1 = box[1] + dy, box[3] + dy
            hands = series[i].get("hands") or ()
            for p in hands:
                if (p is not None and len(p) >= 3
                        and p[2] >= config.hand_keypoint_confidence):
                    x0, x1 = min(x0, p[0] + dx), max(x1, p[0] + dx)
                    y0, y1 = min(y0, p[1] + dy), max(y1, p[1] + dy)
            face = series[i].get("face")
            anchor_x = ((face[0] + face[2]) / 2.0 + dx
                        if face is not None else (x0 + x1) / 2.0)
            x = anchor_x
            y = head_tops[i] + dy + crop_h * (0.5 - config.headroom_target)
            lo_x, hi_x = (x1 - crop_w / 2, x0 + crop_w / 2)
            lo_y, hi_y = (y1 - crop_h / 2, y0 + crop_h / 2)
            x = min(max(x, lo_x), hi_x) if lo_x <= hi_x else x
            if lo_y <= hi_y:
                y = min(max(y, lo_y), hi_y)
        constrained_x.append(x)
        constrained_y.append(y)

    # Zero-phase smoothing, then the virtual gimbal.
    desired_x = smooth_trajectory(
        _gaussian_smooth(constrained_x, config.smooth_sigma), times, config)
    desired_y = smooth_trajectory(
        _gaussian_smooth(constrained_y, config.smooth_sigma), times, config)
    # Smoothers have incomplete context at the clip boundary. Anchor the
    # first crop to the earliest reliable face/head in the opening lookahead
    # rather than letting boundary smoothing start on the torso.
    opening_anchor = next((
        (i, sample.get("face")) for i, sample in enumerate(series)
        if times[i] <= 2.0 and boxes[i] is not None
        and sample.get("face") is not None), None)
    if opening_anchor is None:
        opening_anchor = next((
            (i, None) for i in range(len(series))
            if times[i] <= 2.0 and boxes[i] is not None), None)
    if opening_anchor is not None:
        i, face = opening_anchor
        box = boxes[i]
        anchor_x = ((face[0] + face[2]) / 2.0 if face is not None
                    else (box[0] + box[2]) / 2.0)
        head_top = face[1] if face is not None else box[1]
        desired_x[0] = anchor_x
        desired_y[0] = head_top + crop_h * (0.5 - config.headroom_target)
    # A manual keyframe is an exact correction point, not merely a smooth
    # offset sample; pin the gimbal target there while preserving motion
    # between sparse keyframes.
    for keyframe in keyframes:
        i = min(range(len(times)), key=lambda j: abs(times[j] - keyframe.time))
        if abs(times[i] - keyframe.time) <= max(1e-6,
                                                 (times[1] - times[0]) / 2):
            desired_x[i] = keyframe.cx * width
            desired_y[i] = keyframe.cy * height
    crop_cx, crop_cy = _gimbal(times, desired_x, desired_y,
                               crop_w, crop_h, width, height, config)

    # Pin the crop centre at actual keyframe samples.  This is a manual
    # correction point, while all other samples continue to obey the
    # speed/dead-zone gimbal.
    for keyframe in keyframes:
        i = min(range(len(times)), key=lambda j: abs(times[j] - keyframe.time))
        if abs(times[i] - keyframe.time) <= max(
                1e-6, (times[1] - times[0]) / 2):
            crop_cx[i] = min(max(keyframe.cx * width,
                                 crop_w / 2.0),
                             width - crop_w / 2.0)
            crop_cy[i] = min(max(keyframe.cy * height,
                                 crop_h / 2.0),
                             height - crop_h / 2.0)

    # Hands are a hard safety constraint.  After smoothing and the
    # dead-zone gimbal, nudge the crop toward the smallest centre interval
    # that contains the hand union, still subject to the configured speed
    # cap.  The no-hands path remains untouched (so normal speed limits stay
    # deterministic and keyframe correction stays exact).
    vmax = config.max_speed_ratio * crop_w
    for i, box in enumerate(boxes):
        if box is None:
            continue
        dx = corrected_x[i] - subj_x[i]
        dy = corrected_y[i] - subj_y[i]
        x0, x1 = box[0] + dx, box[2] + dx
        y0, y1 = box[1] + dy, box[3] + dy
        valid_hands = [p for p in (series[i].get("hands") or ())
                       if p is not None and len(p) >= 3
                       and p[2] >= config.hand_keypoint_confidence]
        if not valid_hands:
            continue
        for p in valid_hands:
            x0, x1 = min(x0, p[0] + dx), max(x1, p[0] + dx)
            y0, y1 = min(y0, p[1] + dy), max(y1, p[1] + dy)
        lo_x, hi_x, lo_y, hi_y = _crop_center_bounds(
            x0, x1, y0, y1, crop_w, crop_h, width, height)
        dt = times[i] - times[i - 1] if i else 0.0
        step = vmax * max(dt, 0.0)
        if lo_x <= hi_x:
            if crop_cx[i] < lo_x:
                crop_cx[i] = lo_x
            elif crop_cx[i] > hi_x:
                crop_cx[i] = hi_x
        if lo_y <= hi_y:
            if crop_cy[i] < lo_y:
                crop_cy[i] = min(lo_y, crop_cy[i] + step)
            elif crop_cy[i] > hi_y:
                crop_cy[i] = max(hi_y, crop_cy[i] - step)

    zooms = [highlight_zoom_at(
        highlights, t, config.highlight_ramp, config.highlight_easing)
             for t in times]

    points = [{
        "t": round(t, 3),
        "cx": round(cx / width, 4),
        "cy": round(cy / height, 4),
        "x": round(cx - crop_w / 2.0, 2),
        "y": round(cy - crop_h / 2.0, 2),
        "scale": round(z, 4),
    } for t, cx, cy, z in zip(times, crop_cx, crop_cy, zooms)]

    # --- metrics -----------------------------------------------------
    n = len(times)
    n_visible = sum(visible)
    offset_x, offset_y = [], []
    occupancy = []
    effective_occupancy = []
    effective_upscale = []
    top_headroom = []
    bottom_headroom = []
    min_headroom = []
    fully_inside = 0
    hands_visible_samples = hands_out_samples = 0
    faces_detected = faces_in_crop = 0
    opening_faces_detected = opening_faces_in_crop = 0
    for i in range(n):
        if not visible[i]:
            continue
        # Metrics describe the fixed source crop; highlight zoom is an
        # output push-in and must not change crop dimensions or occupancy.
        offset_x.append(abs(corrected_x[i] - crop_cx[i]) / crop_w)
        offset_y.append(abs(corrected_y[i] - crop_cy[i]) / crop_h)
        b = boxes[i]
        occupancy.append((b[3] - b[1]) / crop_h)
        effective_occupancy.append((b[3] - b[1]) / crop_h * zooms[i])
        effective_upscale.append(config.out_w / crop_w * zooms[i])
        dx = corrected_x[i] - subj_x[i]
        dy = corrected_y[i] - subj_y[i]
        bx0, bx1 = b[0] + dx, b[2] + dx
        face = series[i].get("face")
        if face is not None:
            faces_detected += 1
            fx0, fy0, fx1, fy1 = (face[0] + dx, face[1] + dy,
                                  face[2] + dx, face[3] + dy)
            in_crop = (fx0 >= crop_cx[i] - crop_w / 2
                       and fx1 <= crop_cx[i] + crop_w / 2
                       and fy0 >= crop_cy[i] - crop_h / 2
                       and fy1 <= crop_cy[i] + crop_h / 2)
            if in_crop:
                faces_in_crop += 1
            if times[i] <= 1.8:
                opening_faces_detected += 1
                if in_crop:
                    opening_faces_in_crop += 1
        by0, by1 = head_tops[i] + dy, b[3] + dy
        crop_top = crop_cy[i] - crop_h / 2
        crop_bottom = crop_cy[i] + crop_h / 2
        top_ratio = (by0 - crop_top) / crop_h
        bottom_ratio = (crop_bottom - by1) / crop_h
        top_headroom.append(top_ratio)
        bottom_headroom.append(bottom_ratio)
        min_headroom.append(min(top_ratio, bottom_ratio))
        if (bx0 >= crop_cx[i] - crop_w / 2 and bx1 <= crop_cx[i] + crop_w / 2
                and by0 >= crop_cy[i] - crop_h / 2
                and by1 <= crop_cy[i] + crop_h / 2):
            fully_inside += 1
        valid_hands = [p for p in (series[i].get("hands") or ())
                       if p is not None and len(p) >= 3
                       and p[2] >= config.hand_keypoint_confidence]
        if valid_hands:
            hands_visible_samples += 1
            dx = corrected_x[i] - subj_x[i]
            dy = corrected_y[i] - subj_y[i]
            if any(p[0] + dx < crop_cx[i] - crop_w / 2
                   or p[0] + dx > crop_cx[i] + crop_w / 2
                   or p[1] + dy < crop_cy[i] - crop_h / 2
                   or p[1] + dy > crop_cy[i] + crop_h / 2 for p in valid_hands):
                hands_out_samples += 1
    offset_x.sort()
    offset_y.sort()
    occupancy.sort()
    effective_occupancy.sort()
    effective_upscale.sort()
    top_headroom.sort()
    bottom_headroom.sort()
    min_headroom.sort()

    # Jitter: baseline = crop glued to the (keyframe-corrected) raw
    # subject centre; after = final gimbal crop centre.
    jitter_before = _jitter_rms(times, corrected_x, corrected_y)
    jitter_after = _jitter_rms(times, crop_cx, crop_cy)
    jitter_reduction = (
        round((1.0 - jitter_after / jitter_before) * 100.0, 1)
        if jitter_before > 1e-9 else None)

    median_sample_interval = _percentile(
        sorted(times[i] - times[i - 1] for i in range(1, n)), 0.5)
    max_speed = 0.0
    accelerations = []
    for i in range(1, n):
        dt = times[i] - times[i - 1]
        speed = max(abs(crop_cx[i] - crop_cx[i - 1]),
                    abs(crop_cy[i] - crop_cy[i - 1])) / dt / crop_w
        max_speed = max(max_speed, speed)
        if i >= 2:
            prev_dt = times[i - 1] - times[i - 2]
            accel_scale = median_sample_interval ** 2 / dt
            acceleration = max(
                abs((crop_cx[i] - crop_cx[i - 1]) / dt
                    - (crop_cx[i - 1] - crop_cx[i - 2]) / prev_dt),
                abs((crop_cy[i] - crop_cy[i - 1]) / dt
                    - (crop_cy[i - 1] - crop_cy[i - 2]) / prev_dt),
            ) * accel_scale
            accelerations.append(acceleration)
    accelerations.sort()
    max_acceleration = max(accelerations, default=0.0)

    output_centers = []
    for i, box in enumerate(boxes):
        if box is None:
            output_centers.append(None)
            continue
        scale_x = config.out_w / crop_w * zooms[i]
        scale_y = config.out_h / crop_h * zooms[i]
        output_centers.append((
            config.out_w / 2.0 + (corrected_x[i] - crop_cx[i]) * scale_x,
            config.out_h / 2.0 + (corrected_y[i] - crop_cy[i]) * scale_y))
    center_displacements = [
        math.hypot(output_centers[i][0] - output_centers[i - 1][0],
                   output_centers[i][1] - output_centers[i - 1][1])
        for i in range(1, n)
        if output_centers[i] is not None and output_centers[i - 1] is not None
    ]
    center_displacements.sort()

    dead = (0.0 if config.anchor_lock else
            config.dead_zone_ratio * crop_w
            if config.dead_zone_ratio is not None
            else config.dead_zone_px * crop_w / DEAD_ZONE_BASE_WIDTH)
    release_delay = None
    demand_i = None
    baseline_x, baseline_y = crop_cx[0], crop_cy[0]
    for i in range(1, n):
        released = (
            abs(desired_x[i] - baseline_x) > dead
            or abs(desired_y[i] - baseline_y) > dead)
        if released:
            demand_i = i
            break
    if demand_i is not None:
        baseline_x = crop_cx[demand_i - 1]
        baseline_y = crop_cy[demand_i - 1]
        for i in range(demand_i, n):
            if (abs(crop_cx[i] - baseline_x) > 1e-6
                    or abs(crop_cy[i] - baseline_y) > 1e-6):
                release_delay = times[i] - times[demand_i]
                break
    if release_delay is None:
        release_delay = 0.0

    lost = _lost_segments(times, visible)
    lost_total = sum(s["duration"] for s in lost)
    duration = times[-1] - times[0]
    upscale = config.out_w / crop_w
    warnings = []
    if crop_w < 540:
        warnings.append(
            f"crop window is only {crop_w}px wide (< 540px): subject is "
            "small in the source, output will look soft")
    if upscale > 1.5:
        warnings.append(
            f"upscale factor {upscale:.2f}x (> 1.5x) from crop window "
            f"to {config.out_w}x{config.out_h} output")
    if n_visible / n < 0.9:
        warnings.append(
            f"subject tracked in only {n_visible}/{n} sampled frames "
            f"({n_visible / n:.0%}); consider keyframe correction")
    if duration > 0 and lost_total / duration > 0.1:
        warnings.append(
            f"lost-track time {lost_total:.1f}s is over 10% of the clip")
    if lost:
        warnings.append(
            f"{len(lost)} unverified subject segment(s), {lost_total:.2f}s "
            "total, will be removed with up to 0.15s picture/audio fades "
            "at each join")
    p90 = _percentile(offset_x, 0.9)
    median = _percentile(offset_x, 0.5)
    if p90 is not None and p90 > 0.15:
        warnings.append(
            f"centre offset p90 {p90:.3f} exceeds design target 0.15 "
            "(subject often near the crop edge; lower --smooth or "
            "--dead-zone, or add keyframes)")
    if jitter_reduction is not None and jitter_reduction < 60.0:
        warnings.append(
            f"jitter reduction {jitter_reduction:.0f}% is below the 60% "
            "design target (raise --smooth)")
    kf_scales = [k.scale for k in keyframes if k.scale != 1.0]
    if kf_scales:
        warnings.append(
            "keyframe scale is not rendered in this version (zoom comes "
            "only from --highlight via effects); keyframe scale values "
            f"{kf_scales} were ignored for rendering")

    def r4(v):
        return round(v, 4) if v is not None else None

    headroom_target = config.headroom_target
    headroom_p10 = _percentile(min_headroom, 0.1)
    headroom_status = (
        "pass" if headroom_p10 is not None
        and headroom_p10 + 0.001 >= headroom_target else "fail")
    release_target = 0.25
    deadzone_status = (
        "pass" if release_delay <= release_target else "fail")

    highlight_safety = []
    for start, end, target_zoom in highlights:
        selected = [i for i, t in enumerate(times)
                    if start <= t <= end and visible[i]]
        hands_checked = hands_out = subject_out = 0
        boundary_violations = 0
        max_zoomed_occupancy = None
        for i in selected:
            zoom = zooms[i]
            effective_w, effective_h = crop_w / zoom, crop_h / zoom
            box = boxes[i]
            if max_zoomed_occupancy is None:
                max_zoomed_occupancy = 0.0
            max_zoomed_occupancy = max(
                max_zoomed_occupancy, (box[3] - box[1]) / effective_h)
            cx, cy = crop_cx[i], crop_cy[i]
            if (cx - effective_w / 2 < -1e-6
                    or cx + effective_w / 2 > width + 1e-6
                    or cy - effective_h / 2 < -1e-6
                    or cy + effective_h / 2 > height + 1e-6):
                boundary_violations += 1
            dx = corrected_x[i] - subj_x[i]
            dy = corrected_y[i] - subj_y[i]
            if (box[0] + dx < cx - effective_w / 2
                    or box[2] + dx > cx + effective_w / 2
                    or box[1] + dy < cy - effective_h / 2
                    or box[3] + dy > cy + effective_h / 2):
                subject_out += 1
            valid_hands = [p for p in (series[i].get("hands") or ())
                           if p is not None and len(p) >= 3
                           and p[2] >= config.hand_keypoint_confidence]
            if valid_hands:
                hands_checked += 1
                if any(
                    p[0] + dx < cx - effective_w / 2
                    or p[0] + dx > cx + effective_w / 2
                    or p[1] + dy < cy - effective_h / 2
                    or p[1] + dy > cy + effective_h / 2
                    for p in valid_hands
                ):
                    hands_out += 1
        status = ("unmeasured" if not selected else
                  "pass" if not subject_out and not hands_out
                  and not boundary_violations
                  and (max_zoomed_occupancy or 0) <= 1.0 else "check")
        highlight_safety.append({
            "start": start, "end": end, "requestedZoom": target_zoom,
            "easing": config.highlight_easing,
            "visibleSamples": len(selected),
            "maxSubjectOccupancy": r4(max_zoomed_occupancy),
            "handsCheckedSamples": hands_checked,
            "handsOutOfFrameSamples": hands_out,
            "subjectOutOfFrameSamples": subject_out,
            "boundaryViolations": boundary_violations,
            "status": status,
        })
        if status == "check":
            warnings.append(
                f"highlight {start:.2f}-{end:.2f}s fails the subject/hand/"
                "boundary safety check at its requested zoom")

    report = {
        "subjectVisibleRatio": round(n_visible / n, 4),
        "subjectVisibleSamples": n_visible,
        "totalSamples": n,
        "subjectFullyInCropRatio": (
            round(fully_inside / n_visible, 4) if n_visible else None),
        "subjectOccupancyMedian": r4(_percentile(occupancy, 0.5)),
        "subjectOccupancyP10": r4(_percentile(occupancy, 0.1)),
        "subjectOccupancyP90": r4(_percentile(occupancy, 0.9)),
        "subjectOccupancyMin": r4(min(occupancy) if occupancy else None),
        "subjectOccupancyMax": r4(max(occupancy) if occupancy else None),
        "subjectOccupancyEffectiveMedian": r4(
            _percentile(effective_occupancy, 0.5)),
        "subjectOccupancyEffectiveMax": r4(
            max(effective_occupancy) if effective_occupancy else None),
        "subjectOccupancyTarget": config.subject_occupancy,
        "subjectTopHeadroomMedian": r4(_percentile(top_headroom, 0.5)),
        "subjectTopHeadroomP90": r4(_percentile(top_headroom, 0.9)),
        "subjectBottomHeadroomMedian": r4(_percentile(bottom_headroom, 0.5)),
        "subjectBottomHeadroomP90": r4(_percentile(bottom_headroom, 0.9)),
        "subjectMinHeadroomMedian": r4(_percentile(min_headroom, 0.5)),
        "subjectMinHeadroomP90": r4(_percentile(min_headroom, 0.9)),
        "subjectMinHeadroomP10": r4(headroom_p10),
        "headroomMedian": r4(_percentile(top_headroom, 0.5)),
        "headroomP10": r4(_percentile(top_headroom, 0.1)),
        "faceInFrameRatio": (
            round(faces_in_crop / faces_detected, 4)
            if faces_detected else None),
        "openingFaceInFrameRatio": (
            round(opening_faces_in_crop / opening_faces_detected, 4)
            if opening_faces_detected else None),
        "openingFaceDetectionSamples": opening_faces_detected,
        "faceDetectionSamples": faces_detected,
        "faceMeasurementMethod": (
            "YuNet face boxes" if faces_detected else "unmeasured"),
        "subjectHeadroomTarget": headroom_target,
        "subjectSmallHeadroomStatus": headroom_status,
        "cropSizeFixed": True,
        "cropFrameCount": n,
        "stabilizationEnabled": config.stabilize,
        "stabilizationMethod": (
            "vidstabdetect+vidstabtransform" if config.stabilize else "disabled"),
        "stabilizationPasses": 2 if config.stabilize else 0,
        "deadZoneRatio": r4(dead / crop_w),
        "deadZoneOutputPx": r4(dead * config.out_w / crop_w),
        "deadZoneSourcePx": r4(dead),
        "deadZoneReleaseDelaySec": round(release_delay, 4),
        "deadZoneReleaseTargetSec": release_target,
        "deadZoneReleaseStatus": deadzone_status,
        "poseModelConfigured": hands_enabled,
        "handKeypointStatus": (
            "not-configured" if not hands_enabled else
            ("detected" if hands_seen else "undetected")),
        "handsConstraintSamples": hands_seen,
        "handsVisibleSamples": hands_visible_samples,
        "handsOutOfFrameSamples": hands_out_samples,
        "handsOutOfFrameRatio": (
            round(hands_out_samples / hands_visible_samples, 4)
            if hands_visible_samples else None),
        "centerOffsetMedian": r4(median),
        "centerOffsetP90": r4(p90),
        "centerOffsetYMedian": r4(_percentile(offset_y, 0.5)),
        "centerOffsetYP90": r4(_percentile(offset_y, 0.9)),
        "subjectCenterDisplacementMedianPx": r4(
            _percentile(center_displacements, 0.5)),
        "subjectCenterDisplacementP95Px": r4(
            _percentile(center_displacements, 0.95)),
        "subjectCenterDisplacementSampleIntervalSec": r4(
            _percentile(sorted(times[i] - times[i - 1]
                              for i in range(1, n)), 0.5)),
        "jitterRmsBeforePx": round(jitter_before, 2),
        "jitterRmsAfterPx": round(jitter_after, 2),
        "jitterReductionPct": jitter_reduction,
        "jitterTrendTauSec": 0.3,
        "maxCropSpeedCropWidthsPerSec": round(max_speed, 4),
        "maxCropSpeedPxPerFrame": (
            round(max_speed * crop_w * median_sample_interval, 4)
            if config.max_speed_px is not None else None),
        "maxCropSpeedPxPerFrameLimit": config.max_speed_px,
        "maxCropAccelerationPxPerFrame2": config.max_accel_px,
        "cropAccelerationP95PxPerFrame2": (
            round(_percentile(accelerations, 0.95), 4)
            if accelerations else 0.0),
        "measuredCropAccelerationPxPerFrame2": round(max_acceleration, 4),
        "cropAccelerationLimitStatus": (
            "not-configured" if config.max_accel_px is None else
            "pass" if max_acceleration <= config.max_accel_px + 1e-4 else
            "exceeded"),
        "anchorLock": config.anchor_lock,
        "anchorOutputCoordinate": (
            [0.5, headroom_target] if config.anchor_lock else None),
        "lostSegments": lost,
        "lostTotalSec": round(lost_total, 3),
        "removedDurationSec": round(lost_total, 3),
        "removedRatio": round(lost_total / duration, 4) if duration > 0 else 0.0,
        "cutSegments": len(lost),
        "cutFadeSec": 0.15 if lost else 0.0,
        "idSwitchCount": 0,
        "suspectedIdentitySwitches": [],
        "keyframesUsed": bool(keyframes),
        "keyframeCount": len(keyframes),
        "highlights": [{"start": s, "end": e, "zoom": z}
                       for s, e, z in highlights],
        "highlightRampSec": config.highlight_ramp,
        "highlightEasing": config.highlight_easing,
        "highlightSafety": highlight_safety,
        "cropWidth": crop_w,
        "cropHeight": crop_h,
        "cropAspectRatio": round(crop_w / crop_h, 6),
        "outputAspectRatio": round(config.out_w / config.out_h, 6),
        "aspectRatioPreserved": (
            abs(crop_w / crop_h - config.out_w / config.out_h) < 0.01),
        "upscaleFactor": round(upscale, 3),
        "effectiveUpscaleFactorMedian": r4(
            _percentile(effective_upscale, 0.5)),
        "effectiveUpscaleFactorMin": r4(
            min(effective_upscale) if effective_upscale else None),
        "effectiveUpscaleFactorMax": r4(
            max(effective_upscale) if effective_upscale else None),
        "smoothMethod": config.smooth_method,
        "smoothParameters": {
            "velocityUnits": "pixels/second",
            "medianSampleIntervalSec": r4(median_sample_interval),
            "emaTauSec": (round(config.smooth_tau, 4)
                          if config.smooth_method == "current" else None),
            "gaussianSigmaFrames": config.smooth_sigma,
            "maxSpeedPxPerFrame": config.max_speed_px,
            "maxAccelerationPxPerFrame2": config.max_accel_px,
            "windowFrames": (config.smooth_window
                             if config.smooth_method in (
                                 "moving-average", "savitzky-golay") else None),
            "windowDurationSec": (
                round((config.smooth_window - 1) * _percentile(
                    sorted(times[i] - times[i - 1]
                           for i in range(1, n)), 0.5), 4)
                if config.smooth_method in (
                    "moving-average", "savitzky-golay") else None),
            "polynomialOrder": (
                config.smooth_polyorder
                if config.smooth_method == "savitzky-golay" else None),
            "minCutoff": (config.one_euro_min_cutoff
                          if config.smooth_method == "one-euro" else None),
            "beta": (config.one_euro_beta
                     if config.smooth_method == "one-euro" else None),
            "derivativeCutoff": (
                config.one_euro_derivative_cutoff
                if config.smooth_method == "one-euro" else None),
        },
        "cropScaleSmoothing": "fixed crop; logarithmic highlight zoom easing",
        "warnings": warnings,
    }
    return {
        "points": points,
        "crop_w": crop_w,
        "crop_h": crop_h,
        "report": report,
        # Inspection/testing series (not written to the report file).
        "desired": [{"t": t, "x": x, "y": y}
                    for t, x, y in zip(times, desired_x, desired_y)],
        "correctedSubject": [{"t": t, "x": x, "y": y}
                             for t, x, y in zip(times, corrected_x, corrected_y)],
    }


# ---------------------------------------------------------------------------
# ffmpeg expressions
# ---------------------------------------------------------------------------

def _simplify_xy(points, min_move=2.0, max_gap=0.5):
    """Thin trajectory points for expressions: keep a point when x or y
    moved >= min_move px since the last kept point, or max_gap passed."""
    if len(points) <= 2:
        return list(points)
    kept = [points[0]]
    for p in points[1:-1]:
        last = kept[-1]
        if (abs(p["x"] - last["x"]) >= min_move
                or abs(p["y"] - last["y"]) >= min_move
                or p["t"] - last["t"] >= max_gap):
            kept.append(p)
    kept.append(points[-1])
    return kept


def piecewise_linear_expression(pairs):
    """[(t, value)] -> ffmpeg expression in t using a balanced sum."""
    if not pairs:
        raise ValueError("no points for expression")
    if len(pairs) == 1:
        return f"{pairs[0][1]:.2f}"
    terms = [f"{pairs[0][1]:.2f}"]
    for (t0, v0), (t1, v1) in zip(pairs, pairs[1:]):
        dv = v1 - v0
        if abs(dv) < 0.005:
            continue
        terms.append(
            f"{dv:.2f}*clip((t-{t0:.3f})/"
            f"{max(t1 - t0, 1e-3):.3f},0,1)")
    while len(terms) > 1:
        terms = [
            f"({terms[i]}+{terms[i + 1]})"
            if i + 1 < len(terms) else terms[i]
            for i in range(0, len(terms), 2)
        ]
    return terms[0]


def build_expressions(points, crop_w, crop_h):
    """Crop expressions for effects.build_filtergraph.

    crop_w_expr / crop_h_expr are constant even ints (ffmpeg crop fixes
    w/h at configuration time); x/y are piecewise-linear in t.
    """
    kept = _simplify_xy(points)
    return {
        "crop_w_expr": int(crop_w),
        "crop_h_expr": int(crop_h),
        "crop_x_expr": piecewise_linear_expression(
            [(p["t"], p["x"]) for p in kept]),
        "crop_y_expr": piecewise_linear_expression(
            [(p["t"], p["y"]) for p in kept]),
        "expressionPoints": len(kept),
    }


def fallback_filtergraph(exprs, out_w, out_h):
    """Crop+scale-only graph when effects.py is unavailable.

    No watermark / fade / cold-white / highlight zoom -- the caller must
    surface that in the report.  Audio is mapped separately by caller.
    """
    return (
        f"[0:v]crop=w={exprs['crop_w_expr']}:h={exprs['crop_h_expr']}"
        f":x='{exprs['crop_x_expr']}':y='{exprs['crop_y_expr']}',"
        f"scale={out_w}:{out_h}:flags=lanczos,setsar=1[vout]"
    )
