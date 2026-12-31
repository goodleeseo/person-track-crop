"""Core engine: YOLOX-S person detection + ByteTrack -> 9:16 crop video.

Samples the video at 6 fps, tracks the selected person (tap point or the
person closest to frame center), builds a smoothed 9:16 crop path, and
renders a vertical mp4 with ffmpeg.

stdout is a single JSON object (also written to <out-dir>/result.json):
  success: {trackId, detections:[{trackId,x,y,w,h,score}],
            cropPath:[{t,cx}], outputVideo, engineNote, ...}
           detections are the reference frame's person boxes, coordinates
           normalized 0-1 (x,y = top-left). cropPath t is seconds relative
           to --start; cx is the normalized crop-center x in the source.
  failure: {error: "..."} and exit code != 0. Failures are never hidden.

Fancam mode (--fancam): stabilised 9:16 preset (default 30 s clip,
720x1280, denser 12 fps sampling, zero-phase smoothing + virtual
gimbal with dead zone / speed limit / margin reserve, optional manual
keyframe correction, highlight push-ins, watermark, cold-white grade,
fade-out).  Trajectory maths live in fancam.py, effects in effects.py;
the result gains mode/report fields and <out-dir>/report.json is
written (visibility, centre offset, jitter before/after, lost
segments, warnings).  See --help.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from . import fancam as fancam_mod
from .detector import YoloxDetector

DEFAULT_MODEL = os.environ.get(
    "PERSON_TRACK_CROP_MODEL", os.path.join("models", "yolox_s.onnx"))
SAMPLE_FPS = 6.0
EMA_ALPHA = 0.25


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def sample_and_track(video, start, end, model_path, sample_fps=SAMPLE_FPS):
    """Detect + track at sample_fps. Returns (samples, width, height).

    samples: [{t (abs sec), raw: [(box, score)], tracked: [(track_id, box)]}]
    Denser sampling (fancam default 12 fps vs 6) costs roughly
    proportionally more detection time; it does not change the model.
    """
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    det = YoloxDetector(model_path)
    # lost_track_buffer is in sampled frames; keep the same ~5 s window
    # regardless of sampling density.
    tracker = ByteTrackTracker(
        frame_rate=sample_fps,
        lost_track_buffer=max(1, int(round(30 * sample_fps / SAMPLE_FPS))))
    samples = []
    width = height = None
    # Sequential decode with grab()/retrieve(): seek-per-sample forces the
    # decoder to re-seek (and often re-decode from a keyframe) for every
    # sampled frame, which measured ~3x slower than walking the stream
    # once and only decoding the frames we actually sample.
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    interval = 1.0 / sample_fps
    fps = cap.get(cv2.CAP_PROP_FPS)
    next_t = start
    i = 0
    while next_t < end:
        if not cap.grab():
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t <= 0 and samples and fps and 0 < fps <= 240:
            # Some containers never update POS_MSEC; fall back to the
            # frame index so sampling still advances through the video.
            t = max(0.0, (cap.get(cv2.CAP_PROP_POS_FRAMES) - 1) / fps)
        if t < next_t - 1e-3:
            continue  # frame before the next sample time; skip decoding it
        if t >= end:
            break
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            log(f"sample {i} t={t:.2f}: read failed, stopping sampling")
            break
        height, width = frame.shape[:2]
        boxes, scores = det.detect(frame)
        raw = [(boxes[k].astype(float), float(scores[k])) for k in range(len(boxes))]
        if len(boxes):
            d = sv.Detections(xyxy=boxes, confidence=scores,
                              class_id=np.zeros(len(boxes), int))
        else:
            d = sv.Detections.empty()
        tracked = tracker.update(d)
        trk = []
        if tracked.tracker_id is not None:
            for box, tid in zip(tracked.xyxy, tracked.tracker_id):
                if tid is not None and int(tid) >= 0:
                    trk.append((int(tid), box.astype(float)))
        samples.append({"t": t, "raw": raw, "tracked": trk})
        log(f"sample {i} t={t:.2f} raw={len(raw)} tracked={len(trk)}")
        i += 1
        # Advance the sample grid; if the source frame rate is below the
        # sample rate, skip grid points already in the past instead of
        # sampling late frames against stale timestamps.
        next_t = max(next_t + interval, t + interval * 0.5)
    cap.release()
    if not samples or width is None:
        raise RuntimeError("no frames could be read in the requested range")
    return samples, width, height


def match_track_id(box, samples, ref_idx, window=6):
    """ByteTrack confirms ids from the 2nd frame on, so the reference frame's
    raw boxes carry no id yet. Match a raw box to a confirmed track by best
    IoU over the next few sampled frames."""
    best_id, best_iou = None, 0.15
    for s in samples[ref_idx:ref_idx + window]:
        for tid, tbox in s["tracked"]:
            v = iou(box, tbox)
            if v > best_iou:
                best_iou, best_id = v, tid
    return best_id


def choose_target(samples, width, height, tap_x, tap_y, sample_fps=SAMPLE_FPS):
    """Pick reference frame + target box. Returns (ref_idx, detections, track_id).

    Reference frame = first sampled frame with detections (within ~2 s).
    Tap frame boxes are matched to confirmed track ids for the output.
    """
    ref_idx = None
    for i, s in enumerate(samples[:max(1, int(round(2 * sample_fps)))]):
        if s["raw"]:
            ref_idx = i
            break
    if ref_idx is None:
        raise RuntimeError("no person detected in the first 2 seconds of the range")
    raw = samples[ref_idx]["raw"]
    detections = []
    for box, score in raw:
        detections.append({
            "trackId": match_track_id(
                box, samples, ref_idx,
                window=max(1, int(round(sample_fps)))),
            "x": round(float(box[0] / width), 4),
            "y": round(float(box[1] / height), 4),
            "w": round(float((box[2] - box[0]) / width), 4),
            "h": round(float((box[3] - box[1]) / height), 4),
            "score": round(score, 3),
        })
    if tap_x is not None and tap_y is not None:
        px, py = tap_x * width, tap_y * height
        containing = [k for k, (b, _) in enumerate(raw)
                      if b[0] <= px <= b[2] and b[1] <= py <= b[3]]
        if containing:
            k = min(containing,
                    key=lambda k: (raw[k][0][2] - raw[k][0][0]) * (raw[k][0][3] - raw[k][0][1]))
        else:
            k = min(range(len(raw)),
                    key=lambda k: ((raw[k][0][0] + raw[k][0][2]) / 2 - px) ** 2
                    + ((raw[k][0][1] + raw[k][0][3]) / 2 - py) ** 2)
    else:
        k = min(range(len(raw)),
                key=lambda k: ((raw[k][0][0] + raw[k][0][2]) / 2 / width - 0.5) ** 2
                + ((raw[k][0][1] + raw[k][0][3]) / 2 / height - 0.5) ** 2)
    track_id = detections[k]["trackId"]
    if track_id is None:
        raise RuntimeError("selected person was not confirmed as a track "
                           "(too brief / occluded at range start)")
    return ref_idx, detections, track_id


def build_crop_path(samples, width, height, track_id, start):
    """Smoothed normalized crop-center path for track_id.

    Missing samples are linearly interpolated (ends held), then EMA-smoothed
    and clamped so the 9:16 crop stays inside the frame.
    Returns (crop_path, crop_w, crop_h) with crop sizes in source pixels.
    """
    if width * 16 >= height * 9:  # landscape-ish: full height, crop width
        crop_h = height
        crop_w = int(round(height * 9 / 16))
    else:  # portrait narrower than 9:16: full width, crop height
        crop_w = width
        crop_h = int(round(width * 16 / 9))
    crop_w = max(2, crop_w - crop_w % 2)
    crop_h = max(2, crop_h - crop_h % 2)

    ts, cxs = [], []
    for s in samples:
        cx = None
        for tid, box in s["tracked"]:
            if tid == track_id:
                cx = (box[0] + box[2]) / 2 / width
                break
        ts.append(s["t"] - start)
        cxs.append(cx)
    known = [i for i, c in enumerate(cxs) if c is not None]
    if not known:
        raise RuntimeError(f"track {track_id} never appears in tracked output")
    filled = list(cxs)
    for i in range(len(filled)):
        if filled[i] is None:
            prev = max([k for k in known if k < i], default=None)
            nxt = min([k for k in known if k > i], default=None)
            if prev is None:
                filled[i] = cxs[nxt]
            elif nxt is None:
                filled[i] = cxs[prev]
            else:
                f = (ts[i] - ts[prev]) / (ts[nxt] - ts[prev])
                filled[i] = cxs[prev] + f * (cxs[nxt] - cxs[prev])
    lo = (crop_w / 2) / width
    hi = 1.0 - lo
    path, ema = [], None
    for t, cx in zip(ts, filled):
        ema = cx if ema is None else EMA_ALPHA * cx + (1 - EMA_ALPHA) * ema
        path.append({"t": round(float(t), 3),
                     "cx": round(float(min(max(ema, lo), hi)), 4)})
    return path, crop_w, crop_h, len(known)


def _simplify_path(points, min_dx=2.0, max_gap=1.0):
    """Thin (t, x_px) points for an ffmpeg crop expression: keep a point
    when x moved at least min_dx px or max_gap seconds passed. The EMA
    path is smooth, so this keeps the rendered motion visually identical
    with far fewer expression segments."""
    if len(points) <= 2:
        return points
    kept = [points[0]]
    for t, x in points[1:-1]:
        lt, lx = kept[-1]
        if abs(x - lx) >= min_dx or t - lt >= max_gap:
            kept.append((t, x))
    kept.append(points[-1])
    return kept


def _crop_x_expression(points):
    """Piecewise-linear ffmpeg expression for crop x over time t."""
    if len(points) == 1:
        return f"{points[0][1]:.2f}"
    expr = f"{points[-1][1]:.2f}"
    for (t0, x0), (t1, x1) in reversed(list(zip(points, points[1:]))):
        seg = f"{x0:.2f}+{x1 - x0:.2f}*(t-{t0:.3f})/{max(t1 - t0, 1e-3):.3f}"
        expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"
    return expr


def render_vertical(video, start, end, crop_path, crop_w, crop_h, width, height, out_path):
    """Render with a single ffmpeg process: crop x is a piecewise-linear
    expression of time, so ffmpeg does decode + crop + encode itself
    instead of Python decoding every frame and piping raw BGR (the old
    path, kept as _render_vertical_python fallback)."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    cap.release()
    if not fps or fps <= 0 or fps > 240:
        fps = 30.0
    dur = end - start
    y0 = max(0, (height - crop_h) // 2)
    points = []
    for p in crop_path:
        x0 = int(round(p["cx"] * width - crop_w / 2))
        x0 = min(max(x0, 0), width - crop_w)
        points.append((float(p["t"]), float(x0)))
    points = _simplify_path(points)
    expr = _crop_x_expression(points)
    graph = f"[0:v]crop={crop_w}:{crop_h}:x='{expr}':y={y0}[vout]"
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", video,
           "-filter_complex", graph,
           "-map", "[vout]", "-map", "0:a?",
           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-shortest", out_path]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not os.path.isfile(out_path):
        log(f"ffmpeg crop-expression render failed "
            f"(rc={proc.returncode}): {proc.stderr.strip()[-300:]}; "
            "falling back to Python frame pipe")
        return _render_vertical_python(
            video, start, end, crop_path, crop_w, crop_h, width, height, out_path)
    frames = _probe_frame_count(out_path)
    if frames is None:
        frames = int(round(dur * fps))
    return frames, fps


def _probe_frame_count(path):
    """Frame count from container metadata (no decode pass), or None."""
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames", "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=30)
        n = int(proc.stdout.strip())
        return n if n > 0 else None
    except Exception:  # noqa: BLE001 - metadata is best-effort
        return None


def _render_vertical_python(video, start, end, crop_path, crop_w, crop_h, width, height, out_path):
    """Fallback: decode frames in [start, end), crop per interpolated cx,
    pipe to ffmpeg for H.264 encode; audio taken from the source range."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 240:
        fps = 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    dur = end - start
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{crop_w}x{crop_h}", "-r", f"{fps:.3f}", "-i", "-",
           "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", video,
           "-map", "0:v", "-map", "1:a?",
           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-shortest", out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    path_t = np.array([p["t"] for p in crop_path])
    path_cx = np.array([p["cx"] for p in crop_path])
    y0 = max(0, (height - crop_h) // 2)
    frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t_rel = frames / fps
            if t_rel >= dur:
                break
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            cx = float(np.interp(t_rel, path_t, path_cx))
            x0 = int(round(cx * width - crop_w / 2))
            x0 = min(max(x0, 0), width - crop_w)
            crop = frame[y0:y0 + crop_h, x0:x0 + crop_w]
            proc.stdin.write(np.ascontiguousarray(crop).tobytes())
            frames += 1
    finally:
        cap.release()
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
    err = proc.stderr.read().decode("utf-8", "replace")
    proc.wait()
    if frames == 0:
        raise RuntimeError("no frames decoded for rendering")
    if proc.returncode != 0 or not os.path.isfile(out_path):
        raise RuntimeError(f"ffmpeg failed (rc={proc.returncode}): {err.strip()[-500:]}")
    return frames, fps



def _probe_has_audio(path):
    """True if the source has an audio stream (ffprobe metadata)."""
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=30)
        return "audio" in proc.stdout
    except Exception:  # noqa: BLE001 - probe failure = assume no audio
        return False


def render_fancam(video, start, end, path_result, config, highlights,
                  effect_opts, out_path):
    """Render fancam mode in one ffmpeg encode.

    Crop w/h are constant even ints; x/y are per-frame expressions
    (ffmpeg crop fixes w/h at configuration time).  Highlight zoom,
    watermark, cold-white and fade are rendered by effects.py via
    build_filtergraph(..., highlights=..., apply_highlights=True) --
    the zoom is NOT baked into the crop trajectory (no double push-in).
    If effects.py is unavailable, falls back to crop+scale only and
    reports that honestly.  Watermark PNG is passed as second input
    [1:v]; has_audio is probed from the source.

    Returns (frames, fps, effects_applied, extra_warnings, has_audio).
    """
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    cap.release()
    if not fps or fps <= 0 or fps > 240:
        fps = 30.0
    dur = end - start
    exprs = fancam_mod.build_expressions(
        path_result["points"], path_result["crop_w"], path_result["crop_h"])
    has_audio = _probe_has_audio(video)
    warnings = []
    effects_applied = True
    try:
        from . import effects
    except ImportError:
        effects = None
        effects_applied = False
        warnings.append(
            "effects.py unavailable: watermark / cold-white / fade-out / "
            "highlight zoom were NOT applied (crop+scale only)")
    if effects is not None:
        graph = effects.build_filtergraph(
            crop_w_expr=exprs["crop_w_expr"],
            crop_h_expr=exprs["crop_h_expr"],
            crop_x_expr=exprs["crop_x_expr"],
            crop_y_expr=exprs["crop_y_expr"],
            out_w=config.out_w,
            out_h=config.out_h,
            duration=dur,
            watermark=effect_opts["watermark"],
            watermark_text=effect_opts["watermark_text"],
            watermark_pos=effect_opts["watermark_pos"],
            watermark_opacity=effect_opts["watermark_opacity"],
            watermark_scale=effect_opts["watermark_scale"],
            fade_out=effect_opts["fade_out"],
            cold_white=effect_opts["cold_white"],
            highlights=highlights,
            apply_highlights=True,
            highlight_ramp=config.highlight_ramp,
            has_audio=has_audio,
        )
    else:
        graph = fancam_mod.fallback_filtergraph(
            exprs, config.out_w, config.out_h)

    cmd = ["ffmpeg", "-y", "-v", "error",
           "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", video]
    if effects_applied and effect_opts["watermark"]:
        cmd += ["-i", effect_opts["watermark"]]  # second input [1:v]
    cmd += ["-filter_complex", graph, "-map", "[vout]"]
    if has_audio:
        cmd += ["-map", "[aout]" if effects_applied else "0:a"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
    if has_audio:
        cmd += ["-c:a", "aac"]
    cmd += [out_path]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not os.path.isfile(out_path):
        raise RuntimeError(
            f"ffmpeg fancam render failed (rc={proc.returncode}): "
            f"{proc.stderr.strip()[-500:]}")
    frames = _probe_frame_count(out_path)
    if frames is None:
        frames = int(round(dur * fps))
    return frames, fps, effects_applied, warnings, has_audio


_FANCAM_ONLY = ("out_size", "keyframes", "smooth", "margin", "dead_zone",
                "max_speed", "highlight", "highlight_ramp", "watermark",
                "watermark_text", "watermark_pos", "watermark_opacity",
                "watermark_scale", "fade_out", "cold_white")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "fancam example:\n"
            "  python -m person_track_crop --video in.mp4 --out-dir out \\\n"
            "      --fancam --start 42 --duration 30 --tap-x 0.5 --tap-y 0.5 \\\n"
            "      --highlight 8:11:1.15 --watermark logo.png \\\n"
            "      --keyframes examples/keyframes.example.json\n"
            "Highlight/watermark/cold-white/fade options are passed "
            "through to effects.build_filtergraph (apply_highlights=True; "
            "the push-in zoom is rendered there, not in the crop path). "
            "has_audio is probed from the source automatically."))
    ap.add_argument("--video", required=True)
    ap.add_argument("--tap-x", type=float, default=None, help="0-1, with --tap-y")
    ap.add_argument("--tap-y", type=float, default=None, help="0-1, with --tap-x")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None,
                    help="default: end of video (fancam: start+30s)")
    ap.add_argument("--duration", type=float, default=None,
                    help="clip length in seconds (fancam default: 30); "
                         "mutually exclusive with --end")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--sample-fps", type=float, default=None,
                    help="detection sampling rate (default 6; fancam 12). "
                         "Denser sampling costs roughly proportionally "
                         "more detection time")
    fancam_group = ap.add_argument_group("fancam mode (--fancam)")
    fancam_group.add_argument(
        "--fancam", action="store_true",
        help="stabilised fancam preset: 9:16, strong smoothing, "
             "virtual gimbal, honest report (report.json)")
    fancam_group.add_argument("--out-size", default=None,
                              help="output size WxH (default 720x1280)")
    fancam_group.add_argument(
        "--keyframes", default=None, metavar="JSON",
        help="manual keyframe correction file "
             '{"keyframes":[{"time":12.7,"cx":0.42,"cy":0.55}]}; '
             "time = seconds from clip start, cx/cy = normalised 0-1 "
             "subject centre in the source frame")
    fancam_group.add_argument("--smooth", type=float, default=None,
                              help="smoothing strength 0-1 (default 0.6)")
    fancam_group.add_argument(
        "--margin", type=float, default=None,
        help="margin reserve ratio 0-0.5 (default 0.12): crop window "
             "is this much smaller than the largest fitting window, "
             "leaving shake-compensation room")
    fancam_group.add_argument("--dead-zone", type=float, default=None,
                              help="gimbal dead zone, fraction of crop "
                                   "width (default 0.06)")
    fancam_group.add_argument("--max-speed", type=float, default=None,
                              help="crop-centre speed cap, crop widths "
                                   "per second (default 0.5)")
    fancam_group.add_argument(
        "--highlight", action="append", default=None, metavar="START:END[:ZOOM]",
        help="highlight push-in segment, seconds from clip start, "
             "zoom default 1.15; repeat for a 2nd segment (max 2). "
             "Rendered by effects (apply_highlights=True)")
    fancam_group.add_argument("--highlight-ramp", type=float, default=None,
                              help="highlight zoom ramp seconds (default 0.8)")
    fancam_group.add_argument("--watermark", default=None, metavar="PNG",
                              help="watermark PNG (transparent), passed "
                                   "to effects as second input [1:v]")
    fancam_group.add_argument("--watermark-text", default=None,
                              help="text watermark instead of PNG")
    fancam_group.add_argument(
        "--watermark-pos", default=None,
        choices=["top-left", "top-right", "bottom-left", "bottom-right"],
        help="watermark position (default top-left, platform safe zone)")
    fancam_group.add_argument("--watermark-opacity", type=float, default=None,
                              help="0-1 (default 0.85)")
    fancam_group.add_argument("--watermark-scale", type=float, default=None,
                              help="watermark width as fraction of "
                                   "output width (default: native size)")
    fancam_group.add_argument("--fade-out", type=float, default=None,
                              help="fade to black/silence at the end, "
                                   "seconds (default 1.0; 0 disables)")
    fancam_group.add_argument(
        "--cold-white", default=None,
        choices=["light", "standard", "strong", "off"],
        help="cold-white grade preset (default standard)")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    result_path = os.path.join(args.out_dir, "result.json")
    try:
        if (args.tap_x is None) != (args.tap_y is None):
            raise ValueError("--tap-x and --tap-y must be given together")
        if args.tap_x is not None and not (0 <= args.tap_x <= 1 and 0 <= args.tap_y <= 1):
            raise ValueError("tap coordinates must be within 0-1")
        if args.end is not None and args.duration is not None:
            raise ValueError("--end and --duration are mutually exclusive")
        if args.duration is not None and args.duration <= 0:
            raise ValueError("--duration must be > 0")
        if not args.fancam:
            used = [name.replace("_", "-") for name in _FANCAM_ONLY
                    if getattr(args, name) is not None]
            if used:
                raise ValueError(
                    f"--{', --'.join(used)} require(s) --fancam")
        sample_fps = args.sample_fps if args.sample_fps is not None else (
            12.0 if args.fancam else SAMPLE_FPS)
        if not 1.0 <= sample_fps <= 30.0:
            raise ValueError(f"--sample-fps must be in [1, 30], got {sample_fps}")

        # Validate fancam inputs before any expensive detection.
        keyframes, highlights, config, effect_opts = [], [], None, None
        if args.fancam:
            if args.keyframes:
                keyframes = fancam_mod.load_keyframes(args.keyframes)
            highlights = fancam_mod.validate_highlights(
                [fancam_mod.parse_highlight(h)
                 for h in (args.highlight or [])])
            out_w, out_h = (fancam_mod.parse_out_size(args.out_size)
                            if args.out_size else (720, 1280))
            config = fancam_mod.FancamConfig(
                out_w=out_w, out_h=out_h,
                margin_ratio=0.12 if args.margin is None else args.margin,
                smooth_strength=0.6 if args.smooth is None else args.smooth,
                dead_zone_ratio=(0.06 if args.dead_zone is None
                                 else args.dead_zone),
                max_speed_ratio=(0.5 if args.max_speed is None
                                 else args.max_speed),
                highlight_ramp=(0.8 if args.highlight_ramp is None
                                else args.highlight_ramp))
            if args.watermark and args.watermark_text:
                raise ValueError(
                    "--watermark and --watermark-text are mutually exclusive")
            if args.watermark and not os.path.isfile(args.watermark):
                raise ValueError(f"watermark PNG not found: {args.watermark}")
            opacity = (0.85 if args.watermark_opacity is None
                       else args.watermark_opacity)
            if not 0.0 <= opacity <= 1.0:
                raise ValueError(
                    f"--watermark-opacity must be in [0, 1], got {opacity}")
            fade_out = 1.0 if args.fade_out is None else args.fade_out
            if fade_out < 0:
                raise ValueError(f"--fade-out must be >= 0, got {fade_out}")
            effect_opts = {
                "watermark": args.watermark,
                "watermark_text": args.watermark_text,
                "watermark_pos": args.watermark_pos or "top-left",
                "watermark_opacity": opacity,
                "watermark_scale": args.watermark_scale,
                "fade_out": fade_out,
                "cold_white": (None if args.cold_white == "off"
                               else args.cold_white or "standard"),
            }

        if not os.path.isfile(args.video):
            raise ValueError(f"video not found: {args.video}")
        if not os.path.isfile(args.model):
            raise ValueError(f"model not found: {args.model}")
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise ValueError(f"cannot open video: {args.video}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        nframes = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = nframes / fps if nframes and nframes > 0 else None
        cap.release()
        start = max(0.0, args.start)
        if args.end is not None:
            end = args.end
        elif args.duration is not None:
            end = start + args.duration
        elif args.fancam:
            end = start + 30.0
        else:
            end = duration
        if end is None:
            raise ValueError("could not determine video duration; pass --end")
        requested_dur = end - start
        if duration is not None:
            end = min(end, duration)
        if end <= start:
            raise ValueError(f"invalid range: start={start} end={end}")
        clip_dur = end - start
        if args.fancam:
            highlights = fancam_mod.validate_highlights(highlights, clip_dur)
            if effect_opts["fade_out"] > clip_dur:
                raise ValueError(
                    f"--fade-out ({effect_opts['fade_out']}s) exceeds clip "
                    f"duration ({clip_dur:.2f}s)")
            for k in keyframes:
                if k.time > clip_dur:
                    log(f"warning: keyframe at {k.time}s is beyond clip "
                        f"duration {clip_dur:.2f}s")

        samples, width, height = sample_and_track(
            args.video, start, end, args.model, sample_fps=sample_fps)
        ref_idx, detections, track_id = choose_target(
            samples, width, height, args.tap_x, args.tap_y,
            sample_fps=sample_fps)
        out_video = os.path.join(args.out_dir, "output.mp4")

        if args.fancam:
            series = fancam_mod.extract_subject_series(samples, track_id, start)
            path_result = fancam_mod.build_fancam_path(
                series, width, height, config,
                keyframes=keyframes, highlights=highlights)
            report = path_result["report"]
            if clip_dur < requested_dur - 0.05:
                report["warnings"].append(
                    f"source ended early: clip is {clip_dur:.2f}s, "
                    f"requested {requested_dur:.2f}s (not padded)")
            frames, out_fps, effects_applied, extra_warnings, has_audio = \
                render_fancam(args.video, start, end, path_result, config,
                              highlights, effect_opts, out_video)
            report["warnings"].extend(extra_warnings)
            if not has_audio and effect_opts["fade_out"] > 0:
                report["warnings"].append(
                    "source has no audio track; audio fade skipped")
            report.update({
                "mode": "fancam",
                "clipStartSec": start,
                "clipDurationSec": round(clip_dur, 3),
                "sampleFps": sample_fps,
                "sourceWidth": width,
                "sourceHeight": height,
                "outputWidth": config.out_w,
                "outputHeight": config.out_h,
                "hasAudio": has_audio,
                "effectsApplied": effects_applied,
                "processingSec": round(time.time() - t0, 2),
            })
            report_path = os.path.join(args.out_dir, "report.json")
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            result = {
                "mode": "fancam",
                "trackId": track_id,
                "detections": detections,
                "cropPath": path_result["points"],
                "outputVideo": out_video,
                "reportFile": report_path,
                "report": report,
                "engineNote": (
                    f"fancam: YOLOX-S + ByteTrack @ {sample_fps:g}fps "
                    f"sampling; zero-phase smoothing + virtual gimbal "
                    f"(dead zone {config.dead_zone_ratio:g} crop widths, "
                    f"max speed {config.max_speed_ratio:g} crop widths/s, "
                    f"margin {config.margin_ratio:g}); crop "
                    f"{path_result['crop_w']}x{path_result['crop_h']} from "
                    f"{width}x{height}; highlight zoom rendered by "
                    "effects (apply_highlights=True), not baked into the "
                    "crop path; real multi-person/dance accuracy not yet "
                    "validated -- see report warnings"),
                "startSec": start,
                "endSec": end,
                "sourceWidth": width,
                "sourceHeight": height,
                "outputWidth": config.out_w,
                "outputHeight": config.out_h,
                "outputFps": round(float(out_fps), 3),
                "framesRendered": frames,
                "processingSec": round(time.time() - t0, 2),
            }
        else:
            crop_path, crop_w, crop_h, known = build_crop_path(
                samples, width, height, track_id, start)
            frames, out_fps = render_vertical(
                args.video, start, end, crop_path, crop_w, crop_h,
                width, height, out_video)
            result = {
                "trackId": track_id,
                "detections": detections,
                "cropPath": crop_path,
                "outputVideo": out_video,
                "engineNote": (
                    f"YOLOX-S + ByteTrack @ {sample_fps:g}fps sampling; "
                    f"reference frame t={samples[ref_idx]['t'] - start:.2f}s "
                    f"into range; target visible in {known}/{len(samples)} "
                    f"sampled frames (gaps interpolated); crop "
                    f"{crop_w}x{crop_h} from {width}x{height}; "
                    "real multi-person/dance accuracy not yet validated"),
                "startSec": start,
                "endSec": end,
                "sourceWidth": width,
                "sourceHeight": height,
                "outputWidth": crop_w,
                "outputHeight": crop_h,
                "outputFps": round(float(out_fps), 3),
                "framesRendered": frames,
                "processingSec": round(time.time() - t0, 2),
            }
    except Exception as e:  # noqa: BLE001 - report as JSON, never fake success
        result = {"error": f"{type(e).__name__}: {e}",
                  "processingSec": round(time.time() - t0, 2)}
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(json.dumps(result, ensure_ascii=False))
        return 1
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
