#!/usr/bin/env python3
"""Measure annotated crop candidates without pretending unprovided footage exists."""
import argparse
import json
import math
import os
import statistics
import sys


def _rms_jitter(points):
    if len(points) < 3:
        return None
    velocities = [(b[0] - a[0], b[1] - a[1])
                  for a, b in zip(points, points[1:])]
    mean = (sum(v[0] for v in velocities) / len(velocities),
            sum(v[1] for v in velocities) / len(velocities))
    residuals = [(v[0] - mean[0], v[1] - mean[1]) for v in velocities]
    return math.sqrt(sum(x * x + y * y for x, y in residuals)
                     / len(residuals))


def measure(frames):
    observed = [f for f in frames if f.get("targetId") is not None
                and f.get("targetBox") and f.get("crop")]
    if not frames:
        return {"status": "unmeasured", "frameCount": 0}
    visible, offsets, occupancies = 0, [], []
    centers, raw_centers, ids = [], [], []
    for frame in frames:
        target, crop = frame.get("targetBox"), frame.get("crop")
        if not target or not crop:
            continue
        tx, ty, tw, th = map(float, target)
        cx, cy, cw, ch = map(float, crop)
        if tw <= 0 or th <= 0 or cw <= 0 or ch <= 0:
            continue
        visible += (tx >= cx and ty >= cy and tx + tw <= cx + cw
                    and ty + th <= cy + ch)
        offsets.append(math.hypot(tx + tw / 2 - (cx + cw / 2),
                                  ty + th / 2 - (cy + ch / 2)) / cw)
        occupancies.append(th / ch)
        centers.append((cx + cw / 2, cy + ch / 2))
        raw = frame.get("rawCropCenter")
        if raw and len(raw) == 2:
            raw_centers.append(tuple(map(float, raw)))
        if frame.get("targetId") is not None:
            ids.append(frame["targetId"])
    jitter, raw_jitter = _rms_jitter(centers), _rms_jitter(raw_centers)
    return {
        "status": "measured" if observed else "incomplete",
        "frameCount": len(frames), "annotatedFrameCount": len(observed),
        "visibleRatio": round(visible / len(frames), 4),
        "switchCount": sum(a != b for a, b in zip(ids, ids[1:])),
        "centerOffsetMedian": round(statistics.median(offsets), 4) if offsets else None,
        "occupancyMedian": round(statistics.median(occupancies), 4) if occupancies else None,
        "cropJitterRmsPx": round(jitter, 3) if jitter is not None else None,
        "rawJitterRmsPx": round(raw_jitter, 3) if raw_jitter is not None else None,
        "jitterReductionPct": (
            round(100 * (1 - jitter / raw_jitter), 2)
            if jitter is not None and raw_jitter and raw_jitter > 0 else None),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="annotated JSON for actual A/B footage")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    result = {
        "reportVersion": 1,
        "realFootageStatus": "待真片",
        "footageSource": None,
        "candidates": {"person-track-crop": None, "jianying": None},
        "comparison": None,
        "metrics": ["visibleRatio", "switchCount", "centerOffsetMedian",
                    "occupancyMedian", "jitterReductionPct"],
    }
    if args.input:
        with open(args.input, encoding="utf-8") as file:
            data = json.load(file)
        result["footageSource"] = data.get("footageSource")
        candidates = data.get("candidates", {})
        result["candidates"] = {
            name: measure(candidates.get(name, []))
            for name in ("person-track-crop", "jianying")}
        complete = all(v["status"] == "measured"
                       for v in result["candidates"].values())
        result["realFootageStatus"] = (
            "measured" if complete and result["footageSource"] else "待真片")
        if complete:
            a, b = result["candidates"]["person-track-crop"], result["candidates"]["jianying"]
            result["comparison"] = {
                key: (round(a[key] - b[key], 4)
                      if a[key] is not None and b[key] is not None else None)
                for key in ("visibleRatio", "switchCount", "centerOffsetMedian",
                            "occupancyMedian", "jitterReductionPct")}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
