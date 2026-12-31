"""Two-pass vidstab helpers used by fancam rendering."""
from __future__ import annotations

import os
import subprocess


DEFAULT_SMOOTHING_FRAMES = 90


def _filter_path(path):
    return str(path).replace("\\", "\\\\").replace(":", "\\:").replace(
        "'", "\\'")


def detect_transform(input_video, transform_path, shakiness=10, accuracy=15):
    """Run vidstabdetect (pass 1) and return the generated transform file."""
    transform_path = os.path.abspath(transform_path)
    graph = (f"vidstabdetect=shakiness={int(shakiness)}:"
             f"accuracy={int(accuracy)}:stepsize=2:"
             f"result='{_filter_path(transform_path)}'")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", input_video,
         "-vf", graph, "-an", "-f", "null", "-"],
        capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(
            "vidstabdetect pass failed; ensure ffmpeg was built with "
            f"libvidstab: {proc.stderr.strip()[-500:]}")
    if not os.path.isfile(transform_path) or os.path.getsize(transform_path) == 0:
        raise RuntimeError("vidstabdetect pass completed without transforms")
    return transform_path


def stabilization_report(enabled=True, smoothing=DEFAULT_SMOOTHING_FRAMES):
    """Describe the real analysis + transform passes without claiming a score."""
    return {
        "stabilizationEnabled": bool(enabled),
        "stabilizationMethod": "vidstabdetect+vidstabtransform" if enabled
        else "disabled",
        "stabilizationPasses": 2 if enabled else 0,
        "stabilizationSmoothingFrames": int(smoothing) if enabled else None,
    }
