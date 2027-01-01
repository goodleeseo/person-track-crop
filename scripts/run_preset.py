#!/usr/bin/env python3
"""Batch-run person-track-crop with a JSON style preset."""
import argparse
import json
import os
import subprocess
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", required=True)
    parser.add_argument("--manifest", required=True,
                        help="JSON array of {video,start,duration,tap_x,tap_y}")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model")
    args = parser.parse_args(argv)
    with open(args.preset, encoding="utf-8") as file:
        preset = json.load(file)
    with open(args.manifest, encoding="utf-8") as file:
        items = json.load(file)
    if not isinstance(items, list) or not items:
        parser.error("manifest must be a non-empty JSON array")
    config = preset["parameters"]
    os.makedirs(args.out_dir, exist_ok=True)
    for index, item in enumerate(items):
        run_dir = os.path.join(args.out_dir, f"{index + 1:03d}")
        command = [sys.executable, "-m", "person_track_crop",
                   "--video", item["video"], "--out-dir", run_dir,
                   "--fancam", "--out-size", str(config.get("out_size", "720x1280"))]
        for flag, key in (("--start", "start"), ("--duration", "duration"),
                          ("--tap-x", "tap_x"), ("--tap-y", "tap_y")):
            if key in item:
                command += [flag, str(item[key])]
        for flag, key in (("--sample-fps", "sample_fps"),
                          ("--smooth", "smooth"), ("--margin", "margin"),
                          ("--dead-zone", "dead_zone"),
                          ("--max-speed", "max_speed"),
                          ("--smooth-sigma", "smooth_sigma"),
                          ("--max-speed-px", "max_speed_px"),
                          ("--max-accel-px", "max_accel_px"),
                          ("--subject-occupancy", "subject_occupancy"),
                          ("--headroom", "headroom"),
                          ("--highlight-ramp", "highlight_ramp"),
                          ("--watermark", "watermark"),
                          ("--watermark-opacity", "watermark_opacity"),
                          ("--watermark-scale", "watermark_scale"),
                          ("--fade-out", "fade_out"),
                          ("--cold-white", "cold_white"),
                          ("--face-brighten-max", "face_brighten_max")):
            value = config.get(key, item.get(key))
            if value is not None:
                command += [flag, str(value)]
        if config.get("anchor_lock", False):
            command.append("--anchor-lock")
        if config.get("no_face_brighten", False):
            command.append("--no-face-brighten")
        if config.get("keyframes") or item.get("keyframes"):
            command += ["--keyframes", str(item.get(
                "keyframes", config.get("keyframes")))]
        # Zoom stays disabled unless the preset explicitly opts in.
        if config.get("zoom", False):
            for value in item.get("highlights", config.get("highlights", [])):
                command += ["--highlight", str(value)]
        if args.model:
            command += ["--model", args.model]
        proc = subprocess.run(command, capture_output=True, text=True)
        if proc.stdout:
            print(proc.stdout.rstrip())
        if proc.returncode:
            if proc.stderr:
                print(proc.stderr.rstrip(), file=sys.stderr)
            return proc.returncode
        report_path = os.path.join(run_dir, "report.json")
        if os.path.isfile(report_path):
            with open(report_path, encoding="utf-8") as file:
                report = json.load(file)
            report["stylePreset"] = preset.get("name", os.path.basename(args.preset))
            report["presetParameters"] = config
            with open(report_path, "w", encoding="utf-8") as file:
                json.dump(report, file, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
