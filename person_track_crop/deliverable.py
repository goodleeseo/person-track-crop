"""Build a short-form delivery package from one or more rendered clips."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np

FACE_MODEL = os.environ.get(
    "PERSON_TRACK_CROP_FACE_MODEL",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "models", "face_detection_yunet_2023mar.onnx"))


def _probe(path):
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "format=duration:stream=codec_type", "-of", "json", path],
        capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    return (float(data["format"]["duration"]),
            any(s.get("codec_type") == "audio" for s in data.get("streams", [])))


def _escape_drawtext(text):
    return str(text).replace("\\", "\\\\").replace(":", "\\:").replace(
        "'", "\\'").replace("%", "\\%").replace(",", "\\,").replace("[", "\\[")


def quality_gate(metrics, thresholds=None):
    """Return a measured, explicit pass/fail/incomplete gate result."""
    limits = {"subjectOccupancyMedian": [0.85, 0.95],
              "meanBrightnessMin": 131.0, "faceBrightnessMin": 161.0,
              "faceBrightnessMax": 220.0, "clippingRatioMax": 0.01,
              "blurScoreMin": 35.0, "lostRatioMax": 0.10,
              "faceInFrameRatioMin": 0.95, "headroomMedianMin": 0.05,
              "headroomP10Min": 0.03}
    limits.update(thresholds or {})
    if (metrics.get("subjectOccupancyTarget") is not None
            and not (thresholds and "subjectOccupancyMedian" in thresholds)):
        target = float(metrics["subjectOccupancyTarget"])
        limits["subjectOccupancyMedian"] = [
            max(0.5, target - 0.05), min(1.0, target + 0.05)]
    checks = {}
    occupancy = metrics.get("subjectOccupancyMedian")
    occupancy_min, occupancy_max = limits["subjectOccupancyMedian"]
    checks["subjectOccupancyMedian"] = {
        "value": occupancy, "threshold": [occupancy_min, occupancy_max],
        "status": ("unmeasured" if occupancy is None else
                   "pass" if occupancy_min <= occupancy <= occupancy_max
                   else "fail"),
        "gap": (None if occupancy is None or
                occupancy_min <= occupancy <= occupancy_max else
                round(max(occupancy_min - occupancy,
                          occupancy - occupancy_max), 4))}
    mean = metrics.get("frameBrightnessMean")
    checks["meanBrightness"] = {
        "value": mean, "threshold": limits["meanBrightnessMin"],
        "status": ("unmeasured" if mean is None else
                   "pass" if mean >= limits["meanBrightnessMin"] else "fail"),
        "gap": (None if mean is None or mean >= limits["meanBrightnessMin"]
                else round(limits["meanBrightnessMin"] - mean, 4))}
    for metric, minimum in (("blurScore", limits["blurScoreMin"]),):
        value = metrics.get(metric)
        checks[metric] = {
            "value": value, "threshold": minimum,
            "status": ("unmeasured" if value is None else
                       "pass" if value >= minimum else "fail"),
            "gap": (None if value is None or value >= minimum else
                    round(minimum - value, 4))}
    brightness = metrics.get("faceBrightness")
    checks["faceBrightness"] = {
        "value": brightness,
        "threshold": [limits["faceBrightnessMin"], limits["faceBrightnessMax"]],
        "status": ("unmeasured" if brightness is None else
                   "pass" if limits["faceBrightnessMin"] <= brightness
                   <= limits["faceBrightnessMax"] else "fail"),
        "gap": (None if brightness is None else round(max(
            limits["faceBrightnessMin"] - brightness,
            brightness - limits["faceBrightnessMax"], 0), 4))}
    clipping = metrics.get("clippingRatio")
    checks["clippingRatio"] = {
        "value": clipping, "threshold": limits["clippingRatioMax"],
        "status": ("unmeasured" if clipping is None else
                   "pass" if clipping < limits["clippingRatioMax"] else "fail"),
        "gap": (None if clipping is None or
                clipping < limits["clippingRatioMax"] else
                round(clipping - limits["clippingRatioMax"], 6))}
    lost = metrics.get("lostRatio")
    checks["lostRatio"] = {
        "value": lost, "threshold": limits["lostRatioMax"],
        "status": ("unmeasured" if lost is None else
                   "pass" if lost <= limits["lostRatioMax"] else "fail"),
        "gap": (None if lost is None or lost <= limits["lostRatioMax"] else
                round(lost - limits["lostRatioMax"], 4))}
    for metric, threshold_name in (
            ("faceInFrameRatio", "faceInFrameRatioMin"),
            ("headroomMedian", "headroomMedianMin"),
            ("headroomP10", "headroomP10Min")):
        value = metrics.get(metric)
        minimum = limits[threshold_name]
        checks[metric] = {
            "value": value, "threshold": minimum,
            "status": ("unmeasured" if value is None else
                       "pass" if value >= minimum else "fail"),
            "gap": (None if value is None or value >= minimum else
                    round(minimum - value, 4))}
    statuses = [item["status"] for item in checks.values()]
    measured_status = ("failed" if "fail" in statuses else
                       "incomplete" if "unmeasured" in statuses else "passed")
    status = ("incomplete" if "unmeasured" in statuses else measured_status)
    gaps = {name: item["gap"] for name, item in checks.items()
            if item["status"] == "fail"}
    reasons = {name: f"measured value {checks[name]['value']} outside "
                     f"threshold {checks[name]['threshold']}"
               for name in gaps}
    reasons.update({
        name: (metrics.get("faceInFrameMetricReason")
               or metrics.get("faceMetricReason")
               or "measurement unavailable")
        if name in ("faceBrightness", "blurScore", "faceInFrameRatio")
        else "required metric was not measured"
        for name, item in checks.items() if item["status"] == "unmeasured"})
    return {"version": "quality-gate-v2", "status": status,
            "measuredStatus": measured_status,
            "complete": status == "passed",
            "checks": checks, "gaps": gaps, "thresholds": limits,
            "failedChecks": sorted(gaps), "failureReasons": reasons}


def _source_metrics(video, duration, tracking_report=None, model_path=None,
                    sample_start=0.0):
    """Measure YuNet face regions and frame-level metrics without guessing."""
    try:
        import cv2
    except ImportError:
        cv2 = None
    values = []
    frame_values = []
    frame_p5_values = []
    frame_min_values = []
    model_path = model_path or FACE_MODEL
    face_metric_method = "unavailable; frame-level grayscale only"
    face_metric_reason = None
    detector = None
    if cv2 is None:
        face_metric_reason = "OpenCV is unavailable"
    elif not hasattr(cv2, "FaceDetectorYN"):
        face_metric_reason = "OpenCV FaceDetectorYN API is unavailable"
    elif not os.path.isfile(model_path):
        face_metric_reason = (
            f"YuNet model unavailable at {model_path}; run "
            "scripts/download_yunet_model.py")
    else:
        try:
            detector = cv2.FaceDetectorYN.create(
                model_path, "", (320, 320), 0.6, 0.3, 5000)
            face_metric_method = "OpenCV FaceDetectorYN YuNet"
        except Exception as exc:
            face_metric_reason = f"YuNet detector could not initialize: {exc}"

    clipping_values = []
    if cv2 is not None and hasattr(cv2, "VideoCapture"):
        cap = cv2.VideoCapture(video)
        try:
            if cap.isOpened():
                sec = max(0.0, float(sample_start))
                while sec < duration:
                    cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
                    ok, frame = cap.read()
                    if not ok:
                        sec += 1.0
                        continue
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    frame_values.append((
                        float(gray.mean()),
                        float(cv2.Laplacian(gray, cv2.CV_64F).var())))
                    frame_p5_values.append(float(np.percentile(gray, 5)))
                    frame_min_values.append(float(gray.min()))
                    clipping_values.append(float((gray >= 250).mean()))
                    if detector is not None:
                        detector.setInputSize((frame.shape[1], frame.shape[0]))
                        _, faces = detector.detect(frame)
                        for face in faces if faces is not None else ():
                            x, y, w, h = (int(round(v)) for v in face[:4])
                            x, y = max(0, x), max(0, y)
                            w = min(w, gray.shape[1] - x)
                            h = min(h, gray.shape[0] - y)
                            if w <= 0 or h <= 0:
                                continue
                            roi = gray[y:y + h, x:x + w]
                            values.append((float(roi.mean()),
                                           float(cv2.Laplacian(
                                               roi, cv2.CV_64F).var())))
                    sec += 1.0
            else:
                face_metric_reason = "VideoCapture could not open the video"
        finally:
            cap.release()
        if detector is not None and not values and face_metric_reason is None:
            face_metric_reason = "YuNet detected no faces in sampled frames"
    elif cv2 is not None and face_metric_reason is None:
        face_metric_reason = "OpenCV VideoCapture API is unavailable"
    face_brightness = (sum(x[0] for x in values) / len(values)
                       if values else None)
    blur_score = (sum(x[1] for x in values) / len(values)
                  if values else None)
    frame_brightness = (sum(x[0] for x in frame_values) / len(frame_values)
                        if frame_values else None)
    frame_blur_score = (sum(x[1] for x in frame_values) / len(frame_values)
                        if frame_values else None)
    frame_p5_mean = (sum(frame_p5_values) / len(frame_p5_values)
                     if frame_p5_values else None)
    frame_min_mean = (sum(frame_min_values) / len(frame_min_values)
                      if frame_min_values else None)
    clipping_ratio = (sum(clipping_values) / len(clipping_values)
                      if clipping_values else None)
    occupancy = lost_ratio = None
    face_in_frame = headroom_median = headroom_p10 = occupancy_target = None
    if tracking_report:
        occupancy = tracking_report.get("subjectOccupancyMedian")
        visible = tracking_report.get("subjectVisibleRatio")
        face_in_frame = tracking_report.get("faceInFrameRatio")
        headroom_median = tracking_report.get(
            "headroomMedian", tracking_report.get("subjectTopHeadroomMedian"))
        headroom_p10 = tracking_report.get(
            "headroomP10", tracking_report.get("subjectTopHeadroomP10"))
        occupancy_target = tracking_report.get("subjectOccupancyTarget")
        if visible is not None:
            lost_ratio = max(0.0, min(1.0, 1.0 - float(visible)))
        elif tracking_report.get("clipDurationSec", 0):
            lost_ratio = min(1.0, float(tracking_report.get("lostTotalSec", 0))
                             / float(tracking_report["clipDurationSec"]))
    return {"faceBrightness": face_brightness, "blurScore": blur_score,
            "frameBrightnessMean": frame_brightness,
            "frameBlurScoreMean": frame_blur_score,
            "frameP5LumaMean": frame_p5_mean,
            "frameMinLumaMean": frame_min_mean,
            "clippingRatio": clipping_ratio,
            "clippingDefinition": (
                "BT.601 8-bit luma Y >= 250 on a 0-255 scale; ratio of "
                "near-white output pixels to all sampled output pixels"),
            "frameSamples": len(frame_values),
            "subjectOccupancyMedian": occupancy, "lostRatio": lost_ratio,
            "subjectOccupancyTarget": occupancy_target,
            "faceInFrameRatio": (
                face_in_frame if tracking_report else None),
            "headroomMedian": (
                headroom_median if tracking_report else None),
            "headroomP10": headroom_p10 if tracking_report else None,
            "faceSamples": len(values),
            "faceMetricMethod": face_metric_method,
            "faceMetricReason": face_metric_reason,
            "faceInFrameMetricReason": (
                tracking_report.get("faceDetectionReason")
                if tracking_report else "tracking report was not supplied"),
            "faceModelPath": model_path}


def build_filtergraph(segments, title, watermark_input=None, width=720,
                      height=1280, fps=30, title_seconds=1.5, fade_seconds=0.35):
    """Create an A/V graph with matched video/audio crossfades."""
    if not segments:
        raise ValueError("at least one segment is required")
    if title_seconds <= 0 or fade_seconds <= 0:
        raise ValueError("title and transition durations must be positive")
    if any(s["duration"] <= fade_seconds for s in segments):
        raise ValueError("each segment must be longer than the transition")
    total = title_seconds + sum(s["duration"] for s in segments) - (
        len(segments) * fade_seconds)
    graph = [
        f"color=c=black:s={width}x{height}:r={fps}:d={title_seconds},"
        f"drawtext=text='{_escape_drawtext(title)}':fontcolor=white:"
        f"fontsize=42:x=(w-text_w)/2:y=(h-text_h)/2,"
        "format=yuv420p,settb=AVTB,setpts=PTS-STARTPTS[t0]",
        f"anullsrc=r=48000:cl=stereo:d={title_seconds},"
        "asetpts=PTS-STARTPTS[a0]",
    ]
    for i, segment in enumerate(segments):
        graph.append(
            f"[{i}:v]trim=duration={segment['duration']:.6f},"
            f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
            f"format=yuv420p,settb=AVTB,setpts=PTS-STARTPTS[v{i + 1}]")
        if segment["has_audio"]:
            graph.append(
                f"[{i}:a]atrim=duration={segment['duration']:.6f},"
                "asetpts=PTS-STARTPTS,aresample=48000,"
                "aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"apad=whole_dur={segment['duration']:.6f}[a{i + 1}]")
        else:
            graph.append(
                f"anullsrc=r=48000:cl=stereo:d={segment['duration']:.6f},"
                f"asetpts=PTS-STARTPTS[a{i + 1}]")
    current_v, current_a, duration = "t0", "a0", title_seconds
    for i, segment in enumerate(segments, start=1):
        out_v, out_a = f"xv{i}", f"xa{i}"
        offset = duration - fade_seconds
        graph.append(
            f"[{current_v}][v{i}]xfade=transition=fade:duration={fade_seconds}:"
            f"offset={offset:.6f}[{out_v}]")
        graph.append(
            f"[{current_a}][a{i}]acrossfade=d={fade_seconds}:c1=tri:c2=tri"
            f"[{out_a}]")
        current_v, current_a = out_v, out_a
        duration += segment["duration"] - fade_seconds
    if watermark_input is not None:
        graph.append(
            f"[{watermark_input}:v]format=rgba,colorchannelmixer=aa=0.10[wm]")
        graph.append(
            f"[{current_v}][wm]overlay=(W-w)/2:(H-h)/2:shortest=1,"
            "format=yuv420p[vout]")
    else:
        graph.append(f"[{current_v}]format=yuv420p[vout]")
    graph.append(f"[{current_a}]atrim=duration={total:.6f}[aout]")
    return ";".join(graph), total


def _write_cover(video, path, title_seconds=1.5):
    import cv2
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot read rendered video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    first_frame = math.ceil(title_seconds * fps)
    best_score, best_frame, best_time = -1.0, None, 0.0
    for frame_index in range(first_frame, int(frame_count), max(1, round(fps))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if score > best_score:
            best_score, best_frame = score, frame
            best_time = frame_index / fps
    cap.release()
    if best_frame is None or not cv2.imwrite(path, best_frame,
                                               [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError("could not extract a cover frame")
    return {"timeSec": best_time, "laplacianVariance": round(best_score, 2)}


def package(args):
    os.makedirs(args.out_dir, exist_ok=True)
    segments = []
    timeline_segments = []
    timeline_cursor = args.title_seconds - args.fade_seconds
    content_cursor = 0.0
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for path, start, end in args.segment:
        duration, has_audio = _probe(path)
        start, end = float(start), float(end)
        end = min(end, duration)
        if start < 0 or end <= start:
            raise ValueError(f"invalid segment range for {path}")
        segment_duration = end - start
        segment = {"duration": segment_duration, "has_audio": has_audio}
        segments.append(segment)
        timeline_segments.append({
            "input": path,
            "sourceRangeSec": [round(start, 3), round(end, 3)],
            "segmentLocalRangeSec": [0.0, round(segment_duration, 3)],
            "contentTimelineRangeSec": [
                round(content_cursor, 3),
                round(content_cursor + segment_duration, 3)],
            "packageTimelineRangeSec": [
                round(timeline_cursor, 3),
                round(timeline_cursor + segment_duration, 3)],
            "overlapsPreviousOrTitleSec": round(args.fade_seconds, 3),
        })
        timeline_cursor += segment_duration - args.fade_seconds
        content_cursor += segment_duration
        cmd += ["-ss", f"{start:.6f}", "-t", f"{end - start:.6f}", "-i", path]
    watermark_input = None
    if args.watermark:
        if not os.path.isfile(args.watermark):
            raise ValueError(f"watermark not found: {args.watermark}")
        watermark_input = len(segments)
        cmd += ["-loop", "1", "-i", args.watermark]
    graph, total = build_filtergraph(
        segments, args.title, watermark_input=watermark_input,
        title_seconds=args.title_seconds, fade_seconds=args.fade_seconds)
    output = os.path.join(args.out_dir, "output.mp4")
    if not (0 <= args.face_brightness_min <= args.face_brightness_max <= 255):
        raise ValueError("face-brightness thresholds must satisfy "
                         "0 <= min <= max <= 255")
    cmd += ["-filter_complex", graph, "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "+faststart",
            "-t", f"{total:.6f}", output]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    cover = _write_cover(output, os.path.join(args.out_dir, "cover.jpg"),
                         title_seconds=args.title_seconds)
    caption = (f"Title: {args.caption_title}\n"
               f"Description: {args.caption_description}\n")
    with open(os.path.join(args.out_dir, "caption.txt"), "w",
              encoding="utf-8") as file:
        file.write(caption)
    tracking = None
    if args.tracking_report:
        with open(args.tracking_report, encoding="utf-8") as file:
            tracking = json.load(file)
    metrics = _source_metrics(
        output, total, tracking, sample_start=args.title_seconds)
    if tracking:
        tracking_basis = tracking.get("timelineBasis", "unknown")
        tracking_duration = tracking.get("clipDurationSec")
    else:
        tracking_basis = None
        tracking_duration = None
    report = {
        "status": "incomplete", "realFootageStatus": "not-evaluated",
        "outputVideo": output, "durationSec": round(content_cursor, 3),
        "finalPackageDurationSec": round(total, 3),
        "qualitySampleRangeSec": [round(args.title_seconds, 3),
                                  round(total, 3)],
        "timelineBasis": "concatenated-segment-local-seconds",
        "trackedTimelineBasis": tracking_basis,
        "trackedDurationSec": tracking_duration,
        "timelineMapping": {
            "sourceAndSegmentTimes": "segment-local-seconds",
            "contentTimeline": "concatenated-segment-local-seconds",
            "packageTimeline": "package-local-seconds",
            "titleRangeSec": [0.0, round(args.title_seconds, 3)],
            "segments": timeline_segments,
        },
        "segmentCount": len(segments), "titleCardSec": args.title_seconds,
        "transition": "synchronized video xfade + audio acrossfade",
        "watermarkOpacity": 0.10 if args.watermark else None,
        "cover": cover, "qualityMetrics": metrics,
        "qualityGate": quality_gate(metrics, {
            "faceBrightnessMin": args.face_brightness_min,
            "faceBrightnessMax": args.face_brightness_max,
        }),
        "notes": ["No member identity is inferred for caption text.",
                  "Face brightness and sharpness use YuNet-detected face "
                  "regions; missing model/API or no detections is unmeasured.",
                  "Frame brightness/sharpness are separate fallback metrics "
                  "and do not substitute for face measurements."],
    }
    report["status"] = report["qualityGate"]["status"]
    with open(os.path.join(args.out_dir, "report.json"), "w",
              encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment", nargs=3, action="append", required=True,
                        metavar=("VIDEO", "START", "END"),
                        help="source clip and in/out seconds; repeat to join")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--title", default="A Moment on Stage",
                        help="small English title-card text")
    parser.add_argument("--title-seconds", type=float, default=1.5)
    parser.add_argument("--fade-seconds", type=float, default=0.35)
    parser.add_argument("--watermark", help="transparent PNG; centered at 10%%")
    parser.add_argument("--caption-title", default="A Moment on Stage")
    parser.add_argument("--caption-description",
                        default="A short stage performance highlight.")
    parser.add_argument("--tracking-report",
                        help="person-track-crop report.json for occupancy/lost gates")
    parser.add_argument("--face-brightness-min", type=float, default=161.0,
                        help="face brightness minimum (default: 161)")
    parser.add_argument("--face-brightness-max", type=float, default=220.0,
                        help="package face-brightness gate maximum (0-255)")
    args = parser.parse_args(argv)
    try:
        report = package(args)
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as exc:
        print(f"delivery package failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
