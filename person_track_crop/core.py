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


def sample_and_track(video, start, end, model_path):
    """Detect + track at SAMPLE_FPS. Returns (samples, width, height).

    samples: [{t (abs sec), raw: [(box, score)], tracked: [(track_id, box)]}]
    """
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    det = YoloxDetector(model_path)
    tracker = ByteTrackTracker(frame_rate=SAMPLE_FPS, lost_track_buffer=30)
    samples = []
    width = height = None
    # Sequential decode with grab()/retrieve(): seek-per-sample forces the
    # decoder to re-seek (and often re-decode from a keyframe) for every
    # sampled frame, which measured ~3x slower than walking the stream
    # once and only decoding the frames we actually sample.
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    interval = 1.0 / SAMPLE_FPS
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


def match_track_id(box, samples, ref_idx):
    """ByteTrack confirms ids from the 2nd frame on, so the reference frame's
    raw boxes carry no id yet. Match a raw box to a confirmed track by best
    IoU over the next few sampled frames."""
    best_id, best_iou = None, 0.15
    for s in samples[ref_idx:ref_idx + 6]:
        for tid, tbox in s["tracked"]:
            v = iou(box, tbox)
            if v > best_iou:
                best_iou, best_id = v, tid
    return best_id


def choose_target(samples, width, height, tap_x, tap_y):
    """Pick reference frame + target box. Returns (ref_idx, detections, track_id).

    Reference frame = first sampled frame with detections (within ~2 s).
    Tap frame boxes are matched to confirmed track ids for the output.
    """
    ref_idx = None
    for i, s in enumerate(samples[:12]):
        if s["raw"]:
            ref_idx = i
            break
    if ref_idx is None:
        raise RuntimeError("no person detected in the first 2 seconds of the range")
    raw = samples[ref_idx]["raw"]
    detections = []
    for box, score in raw:
        detections.append({
            "trackId": match_track_id(box, samples, ref_idx),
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True)
    ap.add_argument("--tap-x", type=float, default=None, help="0-1, with --tap-y")
    ap.add_argument("--tap-y", type=float, default=None, help="0-1, with --tap-x")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None, help="default: end of video")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    t0 = time.time()
    try:
        os.makedirs(args.out_dir, exist_ok=True)
    except OSError as e:
        print(json.dumps({"error": f"Cannot create --out-dir: {e}",
                          "processingSec": round(time.time() - t0, 2)}))
        return 1
    result_path = os.path.join(args.out_dir, "result.json")
    try:
        if (args.tap_x is None) != (args.tap_y is None):
            raise ValueError("--tap-x and --tap-y must be given together")
        if args.tap_x is not None and not (0 <= args.tap_x <= 1 and 0 <= args.tap_y <= 1):
            raise ValueError("tap coordinates must be within 0-1")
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
        end = args.end if args.end is not None else duration
        if end is None:
            raise ValueError("could not determine video duration; pass --end")
        if duration is not None:
            end = min(end, duration)
        if end <= start:
            raise ValueError(f"invalid range: start={start} end={end}")

        samples, width, height = sample_and_track(args.video, start, end, args.model)
        ref_idx, detections, track_id = choose_target(
            samples, width, height, args.tap_x, args.tap_y)
        crop_path, crop_w, crop_h, known = build_crop_path(
            samples, width, height, track_id, start)
        out_video = os.path.join(args.out_dir, "output.mp4")
        frames, out_fps = render_vertical(
            args.video, start, end, crop_path, crop_w, crop_h, width, height, out_video)

        result = {
            "trackId": track_id,
            "detections": detections,
            "cropPath": crop_path,
            "outputVideo": out_video,
            "engineNote": (
                f"YOLOX-S + ByteTrack @ {SAMPLE_FPS:g}fps sampling; "
                f"reference frame t={samples[ref_idx]['t'] - start:.2f}s into range; "
                f"target visible in {known}/{len(samples)} sampled frames "
                f"(gaps interpolated); crop {crop_w}x{crop_h} from {width}x{height}; "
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
