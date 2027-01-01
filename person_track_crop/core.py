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
from .identity import (appearance_descriptor, appearance_similarity,
                       update_appearance)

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


def sample_and_track(video, start, end, model_path, sample_fps=SAMPLE_FPS,
                     appearance=False, pose_estimator=None,
                     detect_faces=False):
    """Detect + track at sample_fps. Returns (samples, width, height).

    samples: [{t (abs sec), raw: [(box, score)], tracked: [(track_id, box)]}]
    Denser sampling (fancam default 12 fps vs 6) costs roughly
    proportionally more detection time; it does not change the model.
    """
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    det = YoloxDetector(model_path)
    face_detector = None
    face_detection_reason = None
    if detect_faces:
        face_model = os.environ.get(
            "PERSON_TRACK_CROP_FACE_MODEL",
            os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))),
                "models", "face_detection_yunet_2023mar.onnx"))
        if not hasattr(cv2, "FaceDetectorYN"):
            face_detection_reason = "OpenCV FaceDetectorYN API is unavailable"
        elif not os.path.isfile(face_model):
            face_detection_reason = f"YuNet model unavailable at {face_model}"
        else:
            try:
                face_detector = cv2.FaceDetectorYN.create(
                    face_model, "", (320, 320), 0.6, 0.3, 5000)
            except Exception as exc:
                face_detection_reason = (
                    f"YuNet detector could not initialize: {exc}")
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
        appearances = ([appearance_descriptor(frame, boxes[k])
                        for k in range(len(boxes))]
                       if appearance else [None] * len(boxes))
        poses = pose_estimator.detect(frame) if pose_estimator else []
        faces = []
        if face_detector is not None:
            face_detector.setInputSize((width, height))
            _, detected_faces = face_detector.detect(frame)
            faces = [
                (float(face[0]), float(face[1]),
                 float(face[0] + face[2]), float(face[1] + face[3]))
                for face in (detected_faces if detected_faces is not None else ())
            ]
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
        samples.append({"t": t, "raw": raw, "tracked": trk,
                        "appearances": appearances, "poses": poses,
                        "poseEnabled": pose_estimator is not None,
                        "faces": faces,
                        "faceDetectionReason": face_detection_reason})
        log(f"sample {i} t={t:.2f} raw={len(raw)} tracked={len(trk)}")
        i += 1
        # Advance the sample grid; if the source frame rate is below the
        # sample rate, skip grid points already in the past instead of
        # sampling late frames against stale timestamps.
        next_t = max(next_t + interval, t + interval * 0.5)
    cap.release()
    if not samples or width is None:
        raise RuntimeError("no frames could be read in the requested range")
    if detect_faces and face_detector is not None and not any(
            sample["faces"] for sample in samples):
        face_detection_reason = "YuNet detected no faces in sampled frames"
    if detect_faces:
        for sample in samples:
            sample["faceDetectionReason"] = face_detection_reason
    return samples, width, height


def normalize_sample_times(samples, start):
    """Return samples on the clip-local timeline used by fancam operations."""
    return [{**sample, "t": float(sample["t"]) - start} for sample in samples]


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


class IdentityConflict(RuntimeError):
    """Raised when the selected person's identity cannot be verified."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def _raw_index_for_box(sample, box):
    best_idx, best_iou = None, 0.0
    for i, (candidate, _) in enumerate(sample["raw"]):
        overlap = iou(box, candidate)
        if overlap > best_iou:
            best_idx, best_iou = i, overlap
    return best_idx if best_iou >= 0.05 else None


def _tracked_box(sample, track_id):
    return next((box for tid, box in sample["tracked"] if tid == track_id), None)


def reidentify_target(samples, track_id, ref_idx, width, height, keyframes=(),
                      threshold=0.78, ambiguity_margin=0.06):
    """Resolve the selected identity across ByteTrack ID breaks.

    Matching uses HSV clothing appearance; ByteTrack remains the motion
    tracker. Raw detections are searched across the full frame whenever the
    active track is missing or its appearance disagrees. Unverified samples
    become gaps for the renderer to cut; they are never assigned to another
    person by proximity alone.
    """
    times = [float(s["t"]) for s in samples]
    dts = sorted(b - a for a, b in zip(times, times[1:]))
    tolerance = (dts[len(dts) // 2] * 0.55) if dts else 0.05

    initial_box = None
    initial_sample = None
    for sample in samples[ref_idx:ref_idx + max(2, int(round(1 / max(tolerance, 0.01))))]:
        initial_box = _tracked_box(sample, track_id)
        if initial_box is not None:
            initial_sample = sample
            break
    if initial_box is None:
        raise IdentityConflict(
            "selected person has no confirmed detection to establish identity",
            {"status": "identity_conflict", "reason": "identity_anchor_missing",
             "trackId": track_id, "sampleIndex": ref_idx})
    anchor_idx = _raw_index_for_box(initial_sample, initial_box)
    if anchor_idx is None:
        raise IdentityConflict(
            "could not associate the selected track with an appearance sample",
            {"status": "identity_conflict", "reason": "appearance_anchor_missing",
             "trackId": track_id, "sampleIndex": ref_idx})
    prototype = initial_sample.get("appearances", [])[anchor_idx]
    if prototype is None:
        raise IdentityConflict(
            "appearance descriptor unavailable for the selected person",
            {"status": "identity_conflict", "reason": "appearance_unavailable",
             "trackId": track_id, "sampleIndex": ref_idx})

    forced = {}
    for keyframe in keyframes:
        if not getattr(keyframe, "identity", False):
            continue
        idx = min(range(len(times)), key=lambda i: abs(times[i] - keyframe.time))
        if abs(times[idx] - keyframe.time) > tolerance:
            raise IdentityConflict(
                f"identity keyframe at {keyframe.time:.3f}s has no nearby sample",
                {"status": "identity_conflict",
                 "reason": "identity_keyframe_sample_missing",
                 "keyframeTimeSec": keyframe.time})
        forced[idx] = keyframe

    entries = [None] * len(samples)
    current_id = track_id
    relinks = []
    forced_anchors = []
    suspected_switches = []
    suspicion_open = False
    gap_open = False
    recovery_attempts = 0
    recovery_successes = 0

    def mark_gap():
        nonlocal gap_open, recovery_attempts
        if not gap_open:
            gap_open = True
            recovery_attempts += 1

    def close_gap():
        nonlocal gap_open, recovery_successes
        if gap_open:
            gap_open = False
            recovery_successes += 1

    def suspect(index, reason, similarity=None):
        nonlocal suspicion_open
        if suspicion_open:
            return
        event = {"timeSec": round(times[index], 3),
                 "trackId": current_id, "reason": reason}
        if similarity is not None:
            event["appearanceSimilarity"] = round(float(similarity), 4)
        suspected_switches.append(event)
        suspicion_open = True

    for i in range(ref_idx, len(samples)):
        sample = samples[i]
        raw = sample["raw"]
        appearances = sample.get("appearances", [])
        if i in forced:
            keyframe = forced[i]
            px, py = keyframe.cx * width, keyframe.cy * height
            if not raw:
                raise IdentityConflict(
                    f"identity keyframe at {keyframe.time:.3f}s has no detected person",
                    {"status": "identity_conflict",
                     "reason": "identity_keyframe_no_detection",
                     "keyframeTimeSec": keyframe.time})
            selected = min(range(len(raw)), key=lambda j: (
                ((raw[j][0][0] + raw[j][0][2]) / 2 - px) ** 2
                + ((raw[j][0][1] + raw[j][0][3]) / 2 - py) ** 2))
            if selected >= len(appearances) or appearances[selected] is None:
                raise IdentityConflict(
                    f"appearance descriptor unavailable at identity keyframe "
                    f"{keyframe.time:.3f}s",
                    {"status": "identity_conflict",
                     "reason": "identity_keyframe_appearance_unavailable",
                     "keyframeTimeSec": keyframe.time})
            prototype = np.asarray(appearances[selected], dtype=np.float32).copy()
            linked_box = raw[selected][0]
            linked_id = next((tid for tid, box in sample["tracked"]
                              if iou(box, linked_box) >= 0.05), None)
            if linked_id is not None and linked_id != current_id:
                relinks.append({"timeSec": round(times[i], 3),
                                "fromTrackId": current_id,
                                "toTrackId": linked_id,
                                "similarity": 1.0,
                                "source": "manual_keyframe"})
            if linked_id is not None:
                current_id = linked_id
            entries[i] = {"box": tuple(float(v) for v in linked_box),
                          "trackId": linked_id, "similarity": 1.0,
                          "source": "manual_keyframe"}
            forced_anchors.append({"time": round(times[i], 3),
                                   "trackId": linked_id})
            suspicion_open = False
            close_gap()
            continue

        current_box = _tracked_box(sample, current_id)
        current_raw_idx = (_raw_index_for_box(sample, current_box)
                           if current_box is not None else None)
        current_score = (appearance_similarity(
            prototype, appearances[current_raw_idx])
            if current_raw_idx is not None and current_raw_idx < len(appearances)
            else None)

        if current_box is not None and current_score is not None and current_score >= threshold:
            entries[i] = {"box": tuple(float(v) for v in current_box),
                          "trackId": current_id, "similarity": current_score,
                          "source": "tracker"}
            prototype = update_appearance(prototype, appearances[current_raw_idx])
            suspicion_open = False
            close_gap()
            continue

        if not raw:
            mark_gap()
            entries[i] = None
            continue

        ranked = []
        for j, (box, _) in enumerate(raw):
            desc = appearances[j] if j < len(appearances) else None
            score = appearance_similarity(prototype, desc)
            if score is not None:
                ranked.append((score, j))
        ranked.sort(reverse=True)
        best_score, best_idx = ranked[0] if ranked else (None, None)
        runner_up = ranked[1][0] if len(ranked) > 1 else None
        ambiguous = (best_score is not None and best_score >= threshold
                     and runner_up is not None
                     and best_score - runner_up < ambiguity_margin
                     and runner_up >= threshold)
        if ambiguous:
            suspect(i, "ambiguous_reidentification", best_score)
            mark_gap()
            entries[i] = None
            continue
        if best_score is not None and best_score >= threshold:
            box = raw[best_idx][0]
            linked_id = next((tid for tid, tbox in sample["tracked"]
                              if iou(box, tbox) >= 0.05), None)
            if linked_id is not None and linked_id != current_id:
                relinks.append({"timeSec": round(times[i], 3),
                                "fromTrackId": current_id,
                                "toTrackId": linked_id,
                                "similarity": round(best_score, 4)})
            current_mismatch = (current_score is not None
                                and current_score < threshold)
            if current_mismatch:
                suspect(i, "tracked_id_appearance_mismatch", current_score)
            if linked_id is not None:
                current_id = linked_id
            entries[i] = {"box": tuple(float(v) for v in box),
                          "trackId": linked_id, "similarity": best_score,
                          "source": "appearance_reid"}
            prototype = update_appearance(prototype, appearances[best_idx])
            suspicion_open = False
            close_gap()
            continue

        suspect(i, "reidentification_below_threshold",
                best_score if best_score is not None else current_score)
        mark_gap()
        entries[i] = None

    series = []
    for i, entry in enumerate(entries):
        box = entry["box"] if entry else None
        hands = None
        face = None
        if box is not None and samples[i].get("poses"):
            pose = max(samples[i]["poses"],
                       key=lambda item: iou(box, item["box"]), default=None)
            if pose is not None and iou(box, pose["box"]) >= 0.1:
                hands = [pose["keypoints"][k] for k in (9, 10)]
        if box is not None:
            face_candidates = [
                candidate for candidate in samples[i].get("faces", ())
                if box[0] <= (candidate[0] + candidate[2]) / 2 <= box[2]
                and box[1] <= (candidate[1] + candidate[3]) / 2 <= box[3]
            ]
            if face_candidates:
                target_y = box[1] + (box[3] - box[1]) * 0.14
                face = min(face_candidates, key=lambda candidate: (
                    abs((candidate[0] + candidate[2]) / 2
                        - (box[0] + box[2]) / 2)
                    + abs((candidate[1] + candidate[3]) / 2 - target_y)))
        series.append({
            "t": times[i],
            "box": box,
            "hands": hands,
            "face": face,
            "poseEnabled": bool(samples[i].get("poseEnabled", False)),
        })

    return {
        "series": series,
        "report": {
            "identityMethod": "vertical HSV clothing histograms + ByteTrack",
            "identityThreshold": threshold,
            "identityRecoveredSamples": sum(
                1 for entry in entries if entry and entry["source"] == "appearance_reid"),
            "identityRecoveryAttempts": recovery_attempts,
            "identityRecoverySuccesses": recovery_successes,
            "identityRecoverySuccessRate": (
                round(recovery_successes / recovery_attempts, 4)
                if recovery_attempts else None),
            "identityRelinks": relinks,
            "idSwitchCount": len(relinks),
            "suspectedIdentitySwitches": suspected_switches,
            "identityKeyframeAnchors": forced_anchors,
            "identityConflict": False,
        },
    }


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
           "-c:a", "aac", "-movflags", "+faststart", "-shortest", out_path]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not os.path.isfile(out_path):
        log(f"ffmpeg crop-expression render failed "
            f"(rc={proc.returncode}): {proc.stderr.strip()[:500]}; "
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
           "-c:a", "aac", "-movflags", "+faststart", "-shortest", out_path]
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
        raise RuntimeError(f"ffmpeg failed (rc={proc.returncode}): {err.strip()[:500]}")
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


def _probe_duration(path):
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, check=True, timeout=30)
    return float(proc.stdout.strip())


def _visible_intervals(path_result, duration):
    """Return kept time intervals by subtracting unverified subject gaps."""
    cursor = 0.0
    intervals = []
    for gap in path_result.get("report", {}).get("lostSegments", ()):
        start = min(duration, max(cursor, float(gap["start"])))
        end = min(duration, max(start, float(gap["end"])))
        if start - cursor > 1e-3:
            intervals.append((cursor, start))
        cursor = max(cursor, end)
    if duration - cursor > 1e-3:
        intervals.append((cursor, duration))
    return intervals


def _brightness_stats(video, start, end):
    """Sample source luma once for the bounded brightness calibration."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"cannot open video for brightness calibration: {video}")
    means, p5_values, face_values = [], [], []
    model_path = os.environ.get(
        "PERSON_TRACK_CROP_FACE_MODEL",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "models", "face_detection_yunet_2023mar.onnx"))
    detector = None
    face_reason = "YuNet model unavailable"
    if hasattr(cv2, "FaceDetectorYN") and os.path.isfile(model_path):
        try:
            detector = cv2.FaceDetectorYN.create(
                model_path, "", (320, 320), 0.6, 0.3, 5000)
            face_reason = None
        except Exception as exc:
            face_reason = f"YuNet detector could not initialize: {exc}"
    elif not hasattr(cv2, "FaceDetectorYN"):
        face_reason = "OpenCV FaceDetectorYN API is unavailable"
    try:
        for sec in np.arange(start, end, 1.0):
            cap.set(cv2.CAP_PROP_POS_MSEC, float(sec) * 1000.0)
            ok, frame = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            means.append(float(gray.mean()))
            p5_values.append(float(np.percentile(gray, 5)))
            if detector is not None:
                detector.setInputSize((frame.shape[1], frame.shape[0]))
                _, faces = detector.detect(frame)
                for face in faces if faces is not None else ():
                    x, y, w, h = (int(round(v)) for v in face[:4])
                    x, y = max(0, x), max(0, y)
                    w, h = min(w, gray.shape[1] - x), min(h, gray.shape[0] - y)
                    if w > 0 and h > 0:
                        face_values.append(float(gray[y:y + h, x:x + w].mean()))
    finally:
        cap.release()
    if not means:
        raise RuntimeError("no frames available for brightness calibration")
    return {"meanLuma": float(np.mean(means)),
            "p5Luma": float(np.mean(p5_values)),
            "faceLuma": (float(np.mean(face_values)) if face_values else None),
            "faceSamples": len(face_values),
            "faceMetricReason": (None if face_values else
                                 face_reason or "YuNet detected no faces"),
            "samples": len(means)}


def _smoothed_face_track(series, radius=2):
    """Create a small moving-average YuNet face trajectory."""
    entries = []
    for i, sample in enumerate(series):
        face = sample.get("face")
        if face is None:
            continue
        x0, y0, x1, y1 = (float(v) for v in face)
        entries.append({
            "t": float(sample["t"]),
            "cx": (x0 + x1) / 2.0,
            "cy": (y0 + y1) / 2.0,
            "rx": max(1.0, (x1 - x0) * 0.65),
            "ry": max(1.0, (y1 - y0) * 0.75),
        })
    if not entries:
        return []
    smoothed = []
    for i, entry in enumerate(entries):
        nearby = entries[max(0, i - radius):min(len(entries), i + radius + 1)]
        smoothed.append({
            "t": entry["t"],
            "cx": float(np.mean([item["cx"] for item in nearby])),
            "cy": float(np.mean([item["cy"] for item in nearby])),
            "rx": float(np.mean([item["rx"] for item in nearby])),
            "ry": float(np.mean([item["ry"] for item in nearby])),
        })
    return smoothed


def _concat_cut_graph(graph, intervals, has_audio, final_fade_out, duration,
                      cut_fade=0.15):
    """Trim unverified intervals and fade each kept segment at its joins."""
    count = len(intervals)
    if not count:
        raise RuntimeError("no verified subject segment remains to render")

    graph_parts = [graph]
    vsrc = [f"vsrc{i}" for i in range(count)]
    if count == 1:
        graph_parts.append("[vout]null[vsrc0]")
    else:
        graph_parts.append("[vout]split={}".format(count)
                           + "".join(f"[{label}]" for label in vsrc))
    if has_audio:
        asrc = [f"asrc{i}" for i in range(count)]
        if count == 1:
            graph_parts.append("[aout]anull[asrc0]")
        else:
            graph_parts.append("[aout]asplit={}".format(count)
                               + "".join(f"[{label}]" for label in asrc))

    vlabels, alabels, concat_inputs = [], [], []
    for i, (start, end) in enumerate(intervals):
        length = end - start
        vf = [f"trim=start={start:.6f}:end={end:.6f}",
              "setpts=PTS-STARTPTS"]
        if start > 1e-3:
            d = min(cut_fade, length / 2.0)
            vf.append(f"fade=t=in:st=0:d={d:.6f}")
        cut_out = end < duration - 1e-3
        fade = (min(cut_fade, length / 2.0) if cut_out
                else min(final_fade_out, length))
        if fade > 0:
            vf.append(f"fade=t=out:st={length - fade:.6f}:d={fade:.6f}")
        vlabel = f"vseg{i}"
        graph_parts.append(f"[{vsrc[i]}]{','.join(vf)}[{vlabel}]")
        vlabels.append(f"[{vlabel}]")
        concat_inputs.append(f"[{vlabel}]")

        if has_audio:
            af = [f"atrim=start={start:.6f}:end={end:.6f}",
                  "asetpts=PTS-STARTPTS"]
            if start > 1e-3:
                d = min(cut_fade, length / 2.0)
                af.append(f"afade=t=in:st=0:d={d:.6f}")
            if fade > 0:
                af.append(f"afade=t=out:st={length - fade:.6f}:d={fade:.6f}")
            alabel = f"aseg{i}"
            graph_parts.append(f"[{asrc[i]}]{','.join(af)}[{alabel}]")
            alabels.append(f"[{alabel}]")
            concat_inputs.append(f"[{alabel}]")

    if has_audio:
        graph_parts.append("".join(concat_inputs)
                           + f"concat=n={count}:v=1:a=1[vcut][acut]")
        return ";".join(graph_parts), "vcut", "acut"
    graph_parts.append("".join(vlabels)
                       + f"concat=n={count}:v=1:a=0[vcut]")
    return ";".join(graph_parts), "vcut", None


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
    intervals = _visible_intervals(path_result, dur)
    cut_segments = (len(intervals) != 1
                    or intervals[0][0] > 1e-3
                    or intervals[0][1] < dur - 1e-3)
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
    stabilize = getattr(config, "stabilize", True)
    stage_path = out_path + ".stabilization-stage.mp4"
    transforms_path = out_path + ".transforms.trf"
    render_source = video
    render_start = start
    final_exprs = exprs
    transform_input = None
    try:
        if stabilize:
            if effects is None:
                raise RuntimeError(
                    "two-pass stabilization requires the effects module")
            stage_graph = fancam_mod.fallback_filtergraph(
                exprs, config.out_w, config.out_h)
            stage_cmd = [
                "ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}",
                "-t", f"{dur:.3f}", "-i", video, "-filter_complex",
                stage_graph, "-map", "[vout]", "-map", "0:a?",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "15",
                "-pix_fmt", "yuv420p",
            ]
            if has_audio:
                stage_cmd += ["-c:a", "copy"]
            stage_cmd += ["-shortest", stage_path]
            stage = subprocess.run(stage_cmd, capture_output=True, text=True)
            if stage.returncode != 0 or not os.path.isfile(stage_path):
                raise RuntimeError(
                    "stabilization input render failed: "
                    f"{stage.stderr.strip()[:500]}")
            from .stabilization import detect_transform
            transform_input = detect_transform(stage_path, transforms_path)
            render_source = stage_path
            render_start = 0.0
            final_exprs = {
                "crop_w_expr": config.out_w,
                "crop_h_expr": config.out_h,
                "crop_x_expr": 0,
                "crop_y_expr": 0,
            }

        if effects is not None:
            graph = effects.build_filtergraph(
                crop_w_expr=final_exprs["crop_w_expr"],
                crop_h_expr=final_exprs["crop_h_expr"],
                crop_x_expr=final_exprs["crop_x_expr"],
                crop_y_expr=final_exprs["crop_y_expr"],
                out_w=config.out_w,
                out_h=config.out_h,
                duration=dur,
                watermark=effect_opts["watermark"],
                watermark_text=effect_opts["watermark_text"],
                watermark_pos=effect_opts["watermark_pos"],
                watermark_opacity=effect_opts["watermark_opacity"],
                watermark_scale=effect_opts["watermark_scale"],
                fade_out=0.0 if cut_segments else effect_opts["fade_out"],
                cold_white=effect_opts["cold_white"],
                highlights=highlights,
                apply_highlights=True,
                highlight_ramp=config.highlight_ramp,
                highlight_easing=config.highlight_easing,
                has_audio=has_audio,
                stabilization_input=transform_input,
                brightness=0.0,
                brightness_curve=effect_opts.get("brightness_curve"),
                sharpen=effect_opts.get("sharpen_amount", 0.5),
                sharpen_size=effect_opts.get("sharpen_size", 5),
                sharpen_chroma=effect_opts.get("sharpen_chroma", 0.25),
                face_local=effect_opts.get("face_local"),
            )
        else:
            graph = fancam_mod.fallback_filtergraph(
                final_exprs, config.out_w, config.out_h)
            if has_audio:
                graph += ";[0:a]anull[aout]"

        video_label, audio_label = "vout", ("aout" if has_audio else None)
        if cut_segments:
            graph, video_label, audio_label = _concat_cut_graph(
                graph, intervals, has_audio, effect_opts["fade_out"], dur)

        cmd = ["ffmpeg", "-y", "-v", "error",
               "-ss", f"{render_start:.3f}", "-t", f"{dur:.3f}",
               "-i", render_source]
        if effects_applied and effect_opts["watermark"]:
            cmd += ["-i", effect_opts["watermark"]]  # second input [1:v]
        cmd += ["-filter_complex", graph, "-map", f"[{video_label}]"]
        if has_audio:
            cmd += ["-map", f"[{audio_label}]"]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
        if has_audio:
            cmd += ["-c:a", "aac"]
        cmd += ["-movflags", "+faststart"]
        cmd += [out_path]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.isfile(out_path):
            raise RuntimeError(
                f"ffmpeg fancam render failed (rc={proc.returncode}): "
                f"{proc.stderr.strip()[:500]}")
    finally:
        for path in (stage_path, transforms_path):
            if os.path.isfile(path):
                os.remove(path)
    frames = _probe_frame_count(out_path)
    if frames is None:
        frames = int(round(dur * fps))
    return frames, fps, effects_applied, warnings, has_audio


_FANCAM_ONLY = ("out_size", "layout", "keyframes", "smooth", "smooth_method",
                "smooth_window", "smooth_order", "smooth_sigma", "max_speed_px",
                "max_accel_px", "anchor_lock", "headroom", "one_euro_min_cutoff",
                "one_euro_beta", "dead_zone", "dead_zone_px",
                "max_speed", "highlight", "highlight_ramp", "watermark",
                "highlight_push", "highlight_at", "highlight_duration",
                "highlight_easing",
                "neutral_white_time", "lighting_transition_time",
                "watermark_text", "watermark_pos", "watermark_opacity",
                "watermark_scale", "fade_out", "cold_white",
                "subject_occupancy", "pose_model", "hand_confidence",
                "brightness_target_mean", "brightness_target_face",
                "brightness_max_lift",
                "no_face_brighten", "face_brighten_max",
                "sharpen_size", "sharpen_amount", "sharpen_chroma")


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
        "--layout", choices=["vertical", "group-landscape"], default=None,
        help="preset layout (group-landscape = 1920x840); --out-size overrides")
    fancam_group.add_argument(
        "--keyframes", default=None, metavar="JSON",
        help="manual keyframe correction file "
             '{"keyframes":[{"time":12.7,"cx":0.42,"cy":0.55}]}; '
             "time = seconds from clip start, cx/cy = normalised 0-1 "
             "subject centre in the source frame")
    fancam_group.add_argument("--smooth", type=float, default=None,
                              help="smoothing strength 0-1 (default 0.45)")
    fancam_group.add_argument(
        "--smooth-sigma", type=float, default=None,
        help="Gaussian smoothing sigma in sampled frames (default disabled)")
    fancam_group.add_argument(
        "--smooth-method",
        choices=["current", "moving-average", "savitzky-golay", "one-euro"],
        default=None, help="trajectory smoother (default current zero-phase EMA)")
    fancam_group.add_argument(
        "--smooth-window", type=int, default=None,
        help="odd sampled-frame window: moving-average 5-11, Savitzky-Golay 11-21")
    fancam_group.add_argument(
        "--smooth-order", type=int, default=None,
        help="Savitzky-Golay polynomial order 2 or 3 (default 2)")
    fancam_group.add_argument(
        "--one-euro-min-cutoff", type=float, default=None,
        help="One Euro min_cutoff in [1.0, 1.5], default 1.2 Hz")
    fancam_group.add_argument(
        "--one-euro-beta", type=float, default=None,
        help="One Euro beta in [0.02, 0.08], default 0.05")
    fancam_group.add_argument(
        "--margin", type=float, default=None,
        help="margin reserve ratio 0-0.5 (default 0.12): crop window "
             "is this much smaller than the largest fitting window, "
             "leaving shake-compensation room")
    fancam_group.add_argument("--dead-zone", type=float, default=None,
                              help="legacy gimbal dead zone, fraction of crop "
                                   "width (overrides --dead-zone-px)")
    fancam_group.add_argument(
        "--dead-zone-px", type=float, default=None,
        help="gimbal dead zone in output pixels at 720x1280 baseline "
             "(default 3px, resolution-scaled)")
    fancam_group.add_argument("--max-speed", type=float, default=None,
                              help="crop-centre speed cap, crop widths "
                                   "per second (default 0.5)")
    fancam_group.add_argument(
        "--max-speed-px", type=float, default=None,
        help="source crop speed cap in pixels per sampled frame")
    fancam_group.add_argument(
        "--max-accel-px", type=float, default=None,
        help="source crop acceleration cap in pixels per sampled frame squared")
    fancam_group.add_argument(
        "--anchor-lock", action="store_true",
        help="keep the face/head anchor at a fixed output coordinate, subject "
             "to the speed and acceleration limits")
    fancam_group.add_argument(
        "--headroom", type=float, default=None,
        help="target head-top margin as a crop-height fraction (default 0.06)")
    fancam_group.add_argument("--subject-occupancy", type=float, default=None,
                              help="median subject height / crop height "
                                   "(default 0.90)")
    fancam_group.add_argument("--pose-model", default=None, metavar="ONNX",
                              help="optional local YOLO pose ONNX model for "
                                   "wrist-aware framing; never downloaded")
    fancam_group.add_argument("--hand-confidence", type=float, default=None,
                              help="minimum wrist keypoint confidence "
                                   "(default 0.25)")
    fancam_group.add_argument("--no-stabilize", action="store_true",
                              help="disable the default vidstab two-pass "
                                   "frame stabilization")
    fancam_group.add_argument("--no-enhance", action="store_true",
                              help="skip the one-pass bounded brightness curve")
    fancam_group.add_argument("--brightness-target-mean", type=float,
                              default=None, metavar="LUMA",
                              help="target frame mean luma (default 131)")
    fancam_group.add_argument("--brightness-target-face", type=float,
                              default=None, metavar="LUMA",
                              help="face brightness quality target (default 161)")
    fancam_group.add_argument("--brightness-max-lift", type=float,
                              default=None, metavar="LUMA",
                              help="maximum luma lift, safety cap 24 (default 24)")
    fancam_group.add_argument("--face-brighten-max", type=float,
                              default=60.0, metavar="LUMA",
                              help="maximum additional luma lift inside face mask (default 60)")
    fancam_group.add_argument("--no-face-brighten", action="store_true",
                              help="disable the feathered YuNet face-local lift")
    fancam_group.add_argument("--no-sharpen", action="store_true",
                              help="disable the unsharp filter independently")
    fancam_group.add_argument("--sharpen-size", type=int, default=None,
                              help="odd unsharp kernel size (default 5)")
    fancam_group.add_argument("--sharpen-amount", type=float, default=None,
                              help="luma unsharp amount (default 0.5)")
    fancam_group.add_argument("--sharpen-chroma", type=float, default=None,
                              help="chroma unsharp amount (default 0.25)")
    fancam_group.add_argument(
        "--highlight", action="append", default=None, metavar="START:END[:ZOOM]",
        help="highlight push-in segment, seconds from clip start, "
             "zoom default 1.15; repeat for a 2nd segment (max 2). "
             "Rendered by effects (apply_highlights=True)")
    fancam_group.add_argument("--highlight-ramp", type=float, default=None,
                              help="highlight zoom ramp seconds (default 0.8)")
    fancam_group.add_argument(
        "--highlight-push", type=float, default=None,
        help="optional single push-in multiplier [1.05, 1.15]; off by default")
    fancam_group.add_argument(
        "--highlight-at", type=float, default=None,
        help="start time for --highlight-push, seconds from clip start")
    fancam_group.add_argument(
        "--highlight-duration", type=float, default=None,
        help="duration for --highlight-push, [0.6, 1.2] seconds (default 0.8)")
    fancam_group.add_argument(
        "--highlight-easing", choices=["smoothstep", "cosine"], default=None,
        help="highlight ease curve (default smoothstep)")
    fancam_group.add_argument(
        "--neutral-white-time", type=float, default=None,
        help="clip-local time of the representative neutral-white reference frame")
    fancam_group.add_argument(
        "--lighting-transition-time", type=float, action="append", default=None,
        help="clip-local lighting-change time to inspect; repeat per transition")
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
            if args.no_stabilize:
                raise ValueError("--no-stabilize requires --fancam")
            if args.no_enhance or args.no_sharpen:
                raise ValueError("--no-enhance and --no-sharpen require --fancam")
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
            layout_size = ((1920, 840) if args.layout == "group-landscape"
                           else (720, 1280))
            out_w, out_h = (fancam_mod.parse_out_size(args.out_size)
                            if args.out_size else layout_size)
            smooth_method = args.smooth_method or "current"
            smooth_window = args.smooth_window
            smooth_order = 2 if args.smooth_order is None else args.smooth_order
            if smooth_method == "moving-average":
                smooth_window = 7 if smooth_window is None else smooth_window
            elif smooth_method == "savitzky-golay":
                smooth_window = 15 if smooth_window is None else smooth_window
            elif smooth_window is not None or args.smooth_order is not None:
                raise ValueError(
                    "--smooth-window/--smooth-order require "
                    "--smooth-method moving-average or savitzky-golay")
            if smooth_method != "savitzky-golay" and args.smooth_order is not None:
                raise ValueError("--smooth-order requires savitzky-golay")
            if args.smooth is not None and smooth_method != "current":
                raise ValueError("--smooth only applies to --smooth-method current")
            if smooth_method != "one-euro" and (
                    args.one_euro_min_cutoff is not None
                    or args.one_euro_beta is not None):
                raise ValueError(
                    "One Euro parameters require --smooth-method one-euro")
            if args.highlight_push is not None:
                if args.highlight_at is None:
                    raise ValueError("--highlight-push requires --highlight-at")
                push_duration = (0.8 if args.highlight_duration is None
                                 else args.highlight_duration)
                if not 1.05 <= args.highlight_push <= 1.15:
                    raise ValueError("--highlight-push must be in [1.05, 1.15]")
                if not 0.6 <= push_duration <= 1.2:
                    raise ValueError(
                        "--highlight-duration must be in [0.6, 1.2]")
                highlights.append((
                    args.highlight_at, args.highlight_at + push_duration,
                    args.highlight_push))
            elif args.highlight_at is not None or args.highlight_duration is not None:
                raise ValueError(
                    "--highlight-at/--highlight-duration require --highlight-push")
            highlights = fancam_mod.validate_highlights(highlights)
            config = fancam_mod.FancamConfig(
                out_w=out_w, out_h=out_h,
                margin_ratio=0.12 if args.margin is None else args.margin,
                smooth_strength=0.45 if args.smooth is None else args.smooth,
                smooth_method=smooth_method,
                smooth_window=smooth_window or 7,
                smooth_polyorder=smooth_order,
                smooth_sigma=(0.0 if args.smooth_sigma is None
                              else args.smooth_sigma),
                max_speed_px=args.max_speed_px,
                max_accel_px=args.max_accel_px,
                anchor_lock=args.anchor_lock,
                headroom_target=(0.06 if args.headroom is None
                                 else args.headroom),
                one_euro_min_cutoff=(
                    1.2 if args.one_euro_min_cutoff is None
                    else args.one_euro_min_cutoff),
                one_euro_beta=(0.05 if args.one_euro_beta is None
                               else args.one_euro_beta),
                dead_zone_px=(3.0 if args.dead_zone_px is None
                              else args.dead_zone_px),
                dead_zone_ratio=args.dead_zone,
                max_speed_ratio=(0.5 if args.max_speed is None
                                 else args.max_speed),
                subject_occupancy=(0.90 if args.subject_occupancy is None
                                   else args.subject_occupancy),
                hand_keypoint_confidence=(
                    0.25 if args.hand_confidence is None
                    else args.hand_confidence),
                stabilize=not args.no_stabilize,
                highlight_ramp=(0.8 if args.highlight_ramp is None
                                else args.highlight_ramp),
                highlight_easing=args.highlight_easing or "smoothstep")
            target_mean = (131.0 if args.brightness_target_mean is None
                           else args.brightness_target_mean)
            target_face = (161.0 if args.brightness_target_face is None
                           else args.brightness_target_face)
            max_lift = (24.0 if args.brightness_max_lift is None
                        else args.brightness_max_lift)
            if not 0 <= target_mean <= 255 or not 0 <= target_face <= 220:
                raise ValueError(
                    "brightness target mean must be in [0, 255] and face in [0, 220]")
            if not 0 <= max_lift <= 24:
                raise ValueError("--brightness-max-lift must be in [0, 24]")
            face_brighten_max = args.face_brighten_max
            if not 0 <= face_brighten_max <= 120:
                raise ValueError("--face-brighten-max must be in [0, 120]")
            sharpen_size = 5 if args.sharpen_size is None else args.sharpen_size
            sharpen_amount = (0.5 if args.sharpen_amount is None
                              else args.sharpen_amount)
            sharpen_chroma = (0.25 if args.sharpen_chroma is None
                              else args.sharpen_chroma)
            if (sharpen_size < 3 or sharpen_size > 23 or sharpen_size % 2 == 0):
                raise ValueError("--sharpen-size must be odd and in [3, 23]")
            if not 0 <= sharpen_amount <= 5:
                raise ValueError("--sharpen-amount must be in [0, 5]")
            if not -1 <= sharpen_chroma <= 1:
                raise ValueError("--sharpen-chroma must be in [-1, 1]")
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
                "cold_white_preset": args.cold_white or "standard",
                "brightness_target_mean": target_mean,
                "brightness_target_face": target_face,
                "brightness_max_lift": max_lift,
                "no_face_brighten": args.no_face_brighten,
                "face_brighten_max": face_brighten_max,
                "sharpen_amount": 0.0 if args.no_sharpen else sharpen_amount,
                "sharpen_size": sharpen_size,
                "sharpen_chroma": sharpen_chroma,
            }

        if not os.path.isfile(args.video):
            raise ValueError(f"video not found: {args.video}")
        if not os.path.isfile(args.model):
            raise ValueError(f"model not found: {args.model}")
        pose_estimator = None
        if args.pose_model:
            if not os.path.isfile(args.pose_model):
                raise ValueError(f"pose model not found: {args.pose_model}")
            from .pose import YoloPoseEstimator
            pose_estimator = YoloPoseEstimator(
                args.pose_model,
                keypoint_confidence=config.hand_keypoint_confidence)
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
            for label, value in (
                    ("--neutral-white-time", args.neutral_white_time),):
                if value is not None and not 0 <= value < clip_dur:
                    raise ValueError(
                        f"{label} must be in [0, {clip_dur:.3f}) seconds")
            for value in args.lighting_transition_time or ():
                if not 0 <= value < clip_dur:
                    raise ValueError(
                        "--lighting-transition-time values must be within "
                        f"[0, {clip_dur:.3f}) seconds")

        samples, width, height = sample_and_track(
            args.video, start, end, args.model, sample_fps=sample_fps,
            appearance=args.fancam, pose_estimator=pose_estimator,
            detect_faces=args.fancam)
        if args.fancam:
            samples = normalize_sample_times(samples, start)
        ref_idx, detections, track_id = choose_target(
            samples, width, height, args.tap_x, args.tap_y,
            sample_fps=sample_fps)
        out_video = os.path.join(args.out_dir, "output.mp4")

        if args.fancam:
            identity_result = reidentify_target(
                samples, track_id, ref_idx, width, height, keyframes=keyframes)
            series = identity_result["series"]
            path_result = fancam_mod.build_fancam_path(
                series, width, height, config,
                keyframes=keyframes, highlights=highlights)
            report = path_result["report"]
            report.update(identity_result["report"])
            report["faceDetectionReason"] = next(
                (sample.get("faceDetectionReason") for sample in samples
                 if sample.get("faceDetectionReason")), None)
            kept_intervals = _visible_intervals(path_result, clip_dur)
            kept_duration = sum(end - begin for begin, end in kept_intervals)
            removed_duration = max(0.0, clip_dur - kept_duration)
            report.update({
                "removedDurationSec": round(removed_duration, 3),
                "removedRatio": round(removed_duration / clip_dur, 4),
                "cutSegments": len(report.get("lostSegments", ())),
                "cutFadeSec": 0.15 if removed_duration > 0 else 0.0,
            })
            if clip_dur < requested_dur - 0.05:
                report["warnings"].append(
                    f"source ended early: clip is {clip_dur:.2f}s, "
                    f"requested {requested_dur:.2f}s (not padded)")
            calibration = None
            if not args.no_enhance:
                from .effects import (
                    brightness_curve_filter,
                    estimate_global_luma_at,
                )
                source_stats = _brightness_stats(args.video, start, end)
                curve = brightness_curve_filter(
                    source_stats["meanLuma"], source_stats["p5Luma"],
                    target_mean=effect_opts["brightness_target_mean"],
                    max_lift=effect_opts["brightness_max_lift"],
                    face_luma=source_stats["faceLuma"],
                    target_face=effect_opts["brightness_target_face"])
                effect_opts["brightness_curve"] = curve
                face_track = _smoothed_face_track(series)
                face_local_gain = 0.0
                if (not effect_opts["no_face_brighten"]
                        and source_stats["faceLuma"] is not None
                        and face_track):
                    global_face_luma = estimate_global_luma_at(
                        source_stats["faceLuma"], source_stats["meanLuma"],
                        source_stats["p5Luma"],
                        effect_opts["brightness_target_mean"],
                        effect_opts["brightness_max_lift"])
                    face_local_gain = min(
                        effect_opts["face_brighten_max"],
                        max(0.0, effect_opts["brightness_target_face"]
                            - global_face_luma))
                if face_local_gain > 0:
                    effect_opts["face_local"] = (face_local_gain, face_track)
                else:
                    effect_opts["face_local"] = None
                global_face_luma_estimate = (
                    global_face_luma if source_stats["faceLuma"] is not None
                    and face_track else None)
                face_method = (
                    "global+face-local"
                    if face_local_gain > 0 else "global")
                calibration = {
                    "enabled": curve is not None, "requested": True,
                    "method": face_method,
                    "actualGainLuma": (
                        0.0 if curve is None
                        else round(min(effect_opts["brightness_max_lift"],
                                       effect_opts["brightness_target_mean"]
                                       - source_stats["meanLuma"]), 3)),
                    "faceLocalGainLuma": round(face_local_gain, 3),
                    "globalFaceLumaEstimate": (
                        round(global_face_luma_estimate, 3)
                        if global_face_luma_estimate is not None else None),
                    "faceBrightenMaxLuma": effect_opts["face_brighten_max"],
                    "sourceMeanLuma": round(source_stats["meanLuma"], 3),
                    "sourceP5Luma": round(source_stats["p5Luma"], 3),
                    "sourceFaceLuma": (
                        round(source_stats["faceLuma"], 3)
                        if source_stats["faceLuma"] is not None else None),
                    "sampleCount": source_stats["samples"],
                    "faceSampleCount": source_stats["faceSamples"],
                    "faceMetricReason": source_stats["faceMetricReason"],
                    "targetMeanLuma": effect_opts["brightness_target_mean"],
                    "targetFaceBrightness": effect_opts["brightness_target_face"],
                    "maxLiftLuma": effect_opts["brightness_max_lift"],
                    "curve": curve,
                    "blackPointPreserved": True,
                    "p5Preserved": True,
                    "faceTargetCalibration": (
                        "unmeasured" if source_stats["faceLuma"] is None else
                        "not applied; mean target already met"
                        if curve is None else
                        "included in global curve"
                        if source_stats["faceLuma"] > source_stats["meanLuma"]
                        else "not independently reachable by a monotonic global curve"),
                }
            else:
                effect_opts["brightness_curve"] = None
                effect_opts["face_local"] = None
                calibration = {
                    "enabled": False, "method": "disabled by --no-enhance",
                    "targetMeanLuma": effect_opts["brightness_target_mean"],
                    "targetFaceBrightness": effect_opts["brightness_target_face"],
                    "maxLiftLuma": effect_opts["brightness_max_lift"],
                    "sampleCount": 0,
                }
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
                "durationSec": round(clip_dur, 3),
                "timelineBasis": "clip-local-seconds",
                "sourceTimelineRangeSec": [round(start, 3), round(end, 3)],
                "timelineMapping": {
                    "source": "clip-local-seconds",
                    "rendered": "rendered-output-local-seconds",
                    "keptIntervals": [],
                },
                "sampleFps": sample_fps,
                "layout": (
                    "group-landscape" if (config.out_w, config.out_h)
                    == (1920, 840) else
                    "vertical" if (config.out_w, config.out_h)
                    == (720, 1280) else "custom"),
                "sourceWidth": width,
                "sourceHeight": height,
                "outputWidth": config.out_w,
                "outputHeight": config.out_h,
                "hasAudio": has_audio,
                "effectsApplied": effects_applied,
                "processingSec": round(time.time() - t0, 2),
            })
            output_duration = _probe_duration(out_video)
            render_cursor = 0.0
            for interval_start, interval_end in kept_intervals:
                segment_duration = interval_end - interval_start
                report["timelineMapping"]["keptIntervals"].append({
                    "sourceLocalRangeSec": [round(interval_start, 3),
                                             round(interval_end, 3)],
                    "renderedLocalRangeSec": [round(render_cursor, 3),
                                              round(render_cursor + segment_duration, 3)],
                })
                render_cursor += segment_duration
            report["renderedDurationSec"] = round(output_duration, 3)
            from .stabilization import stabilization_report
            report.update(stabilization_report(config.stabilize))
            report.update({
                "brightnessCalibration": calibration,
                "renderBrightnessPasses": int(
                    calibration.get("curve") is not None),
                "renderSharpenEnabled": sharpen_amount > 0 and not args.no_sharpen,
                "renderSharpenKernel": sharpen_size,
                "renderSharpenLumaAmount": sharpen_amount,
                "renderSharpenChromaAmount": sharpen_chroma,
                "poseModelConfigured": pose_estimator is not None,
                "poseModelPath": args.pose_model,
            })
            from .deliverable import _source_metrics, quality_gate
            quality_metrics = _source_metrics(
                out_video, output_duration, report)
            report["qualityMetrics"] = quality_metrics
            report["clippingDefinition"] = (
                "BT.601 8-bit luma Y >= 250 on a 0-255 scale; ratio of "
                "near-white output pixels to all sampled output pixels")
            report["coldWhiteCalibration"] = {
                "preset": effect_opts["cold_white_preset"],
                "status": "synthetic calibration only; real stage footage pending",
                "syntheticFixture": "scripts/calibrate_render.py",
                "neutralWhiteReferenceTimeSec": args.neutral_white_time,
                "neutralWhiteReferenceMethod": (
                    "user-selected clip-local frame; inspect neutral whites"
                    if args.neutral_white_time is not None else "not specified"),
                "lightingTransitionCheckTimesSec": (
                    args.lighting_transition_time or []),
                "lightingTransitionCheckMethod": (
                    "manual frame review at supplied clip-local times"),
                "segmentSpecificWhiteBalance": False,
                "skinBlueProtection": {
                    "syntheticGuard": "R-B >= 0 on calibrated skin patch",
                    "maximumBlueOverRed": 0,
                    "enforcement": (
                        "synthetic preset acceptance check only; no spatial "
                        "skin mask or automatic correction"),
                    "realFootageValidated": False,
                },
            }
            report["qualityGate"] = quality_gate(quality_metrics, {
                "meanBrightnessMin": effect_opts["brightness_target_mean"],
                "faceBrightnessMin": effect_opts["brightness_target_face"],
            })
            report["status"] = report["qualityGate"]["status"]
            report_path = os.path.join(args.out_dir, "report.json")
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            speed_description = (
                f"{config.max_speed_px:g} source px/frame"
                if config.max_speed_px is not None
                else f"{config.max_speed_ratio:g} crop widths/s")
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
                    f"(dead zone {report['deadZoneRatio']:g} crop widths, "
                    f"max speed {speed_description}, "
                    f"margin {config.margin_ratio:g}); crop "
                    f"{path_result['crop_w']}x{path_result['crop_h']} from "
                    f"{width}x{height}; highlight zoom rendered by "
                    "effects (apply_highlights=True), not baked into the "
                    "crop path; real multi-person/dance accuracy not yet "
                    "validated -- see report warnings"),
                "startSec": start,
                "endSec": end,
                "timelineBasis": "clip-local-seconds",
                "clipDurationSec": round(clip_dur, 3),
                "durationSec": round(clip_dur, 3),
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
        if args.fancam and isinstance(e, IdentityConflict):
            report = dict(e.report)
            report.setdefault("idSwitchCount", 0)
            report.setdefault("suspectedIdentitySwitches", [])
            report.update({"mode": "fancam",
                           "processingSec": round(time.time() - t0, 2)})
            report_path = os.path.join(args.out_dir, "report.json")
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            result["reportFile"] = report_path
            result["report"] = report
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
