"""Smoke tests that need no model weights and no video file.

Run: python -m pytest tests/   (or: python tests/test_smoke.py)
"""
import json
import os
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from person_track_crop.core import (  # noqa: E402
    _crop_x_expression,
    _simplify_path,
    build_crop_path,
    iou,
    main,
)
from person_track_crop.detector import default_threads  # noqa: E402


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


def test_simplify_and_expression():
    # Slow drift: points closer than 2 px and 1 s apart are thinned,
    # endpoints always kept.
    pts = [(i / 6.0, 100.0 + i * 0.5) for i in range(13)]
    kept = _simplify_path(pts)
    assert kept[0] == pts[0] and kept[-1] == pts[-1]
    assert len(kept) < len(pts)
    expr = _crop_x_expression([(0.0, 100.0), (1.0, 200.0)])
    assert expr.startswith("if(lt(t,1.000),100.00+100.00*(t-0.000)/1.000,")
    assert _crop_x_expression([(0.0, 42.0)]) == "42.00"


def test_default_threads():
    assert 1 <= default_threads() <= 4
    os.environ["PERSON_TRACK_CROP_THREADS"] = "3"
    try:
        assert default_threads() == 3
    finally:
        del os.environ["PERSON_TRACK_CROP_THREADS"]


def test_output_directory_errors():
    with TemporaryDirectory() as tmp:
        video = Path(tmp) / "absent.mp4"
        output = Path(tmp) / "output"
        argv = ["person_track_crop", "--video", str(video), "--out-dir", str(output)]
        output.write_bytes(b"original")
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as stdout:
            status = main()
        assert status != 0
        assert "--out-dir" in json.loads(stdout.getvalue())["error"]
        assert output.read_bytes() == b"original"

        # Once the directory can be created, validation errors still go to disk.
        output.unlink()
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as stdout:
            status = main()
        assert status != 0
        result = json.loads(stdout.getvalue())
        assert "video not found" in result["error"]
        assert json.loads((output / "result.json").read_text(encoding="utf-8")) == result


if __name__ == "__main__":
    test_iou()
    test_crop_path_stays_in_frame()
    test_simplify_and_expression()
    test_default_threads()
    test_output_directory_errors()
    print("smoke tests passed")
