"""Smoke tests that need no model weights and no video file.

Run: python -m pytest tests/   (or: python tests/test_smoke.py)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from person_track_crop.core import build_crop_path, iou  # noqa: E402


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert 0.0 < iou([0, 0, 10, 10], [5, 0, 15, 10]) < 1.0


def test_crop_path_stays_in_frame():
    # Track id 1 moves left-to-right, disappears for one sample in between.
    samples = [
        {"t": i / 6.0, "raw": [],
         "tracked": [] if i == 3 else [(1, [100 + i * 50, 50, 200 + i * 50, 300])]}
        for i in range(8)
    ]
    path, crop_w, crop_h, known = build_crop_path(samples, 1280, 720, 1, 0.0)
    assert known == 7
    assert crop_h == 720 and crop_w == 404  # 720 * 9/16, even
    assert all(0.0 <= p["cx"] <= 1.0 for p in path)
    assert path[-1]["cx"] > path[0]["cx"]


if __name__ == "__main__":
    test_iou()
    test_crop_path_stays_in_frame()
    print("smoke tests passed")
