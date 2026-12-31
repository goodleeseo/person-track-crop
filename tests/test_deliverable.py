import os
import json
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from person_track_crop.deliverable import (
    _source_metrics, build_filtergraph, quality_gate,
)
from scripts.measure_ab import main as measure_ab_main, measure


def test_quality_gate_reports_gaps_and_missing_measurements():
    incomplete = quality_gate({
        "subjectOccupancyMedian": 0.6, "faceBrightness": None,
        "blurScore": 20, "lostRatio": 0.2,
    })
    assert incomplete["status"] == "incomplete"
    assert incomplete["complete"] is False
    assert incomplete["checks"]["faceBrightness"]["status"] == "unmeasured"
    assert incomplete["gaps"]["subjectOccupancyMedian"] == 0.25
    assert incomplete["checks"]["subjectOccupancyMedian"]["threshold"] == [0.85, 0.95]
    assert incomplete["gaps"]["lostRatio"] == 0.1

    passed = quality_gate({
        "subjectOccupancyMedian": 0.90, "faceBrightness": 120,
        "blurScore": 60, "lostRatio": 0.05,
    })
    assert passed["status"] == "passed"
    assert passed["complete"] is True


def test_quality_gate_occupancy_inclusive_boundaries_and_out_of_range_gaps():
    metrics = {"faceBrightness": 120, "blurScore": 60, "lostRatio": 0.05}
    for occupancy in (0.85, 0.95):
        result = quality_gate({**metrics, "subjectOccupancyMedian": occupancy})
        assert result["status"] == "passed"
        assert result["checks"]["subjectOccupancyMedian"]["gap"] is None

    for occupancy, expected_gap in ((0.84, 0.01), (0.96, 0.01)):
        result = quality_gate({**metrics, "subjectOccupancyMedian": occupancy})
        assert result["status"] == "incomplete"
        assert result["complete"] is False
        assert result["gaps"]["subjectOccupancyMedian"] == expected_gap


def test_source_metrics_reports_unmeasured_when_cascade_api_is_missing(
        monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace())
    metrics = _source_metrics("unused.mp4", 1)

    assert metrics["faceBrightness"] is None
    assert metrics["blurScore"] is None
    assert metrics["faceSamples"] == 0
    assert metrics["faceMetricMethod"] == "OpenCV Haar face regions"
    assert metrics["faceMetricReason"] == (
        "OpenCV CascadeClassifier API is unavailable")


def test_package_graph_has_matched_crossfades_and_ten_percent_watermark():
    graph, duration = build_filtergraph(
        [{"duration": 3.0, "has_audio": True},
         {"duration": 2.0, "has_audio": False}],
        "Live Moment", watermark_input=2, title_seconds=1.5,
        fade_seconds=0.35)
    assert duration == 5.8
    assert graph.count("xfade=transition=fade") == 2
    assert graph.count("acrossfade=") == 2
    assert "colorchannelmixer=aa=0.10" in graph
    assert "fontsize=42" in graph


def test_ab_measurement_requires_annotations_and_reports_metrics():
    assert measure([])["status"] == "unmeasured"
    samples = [
        {"targetId": "A", "targetBox": [20, 10, 20, 60],
         "crop": [0, 0, 100, 100], "rawCropCenter": [50, 50]},
        {"targetId": "B", "targetBox": [21, 10, 20, 60],
         "crop": [0, 0, 100, 100], "rawCropCenter": [53, 50]},
        {"targetId": "B", "targetBox": [22, 10, 20, 60],
         "crop": [0, 0, 100, 100], "rawCropCenter": [57, 50]},
    ]
    measured = measure(samples)
    assert measured["status"] == "measured"
    assert measured["visibleRatio"] == 1
    assert measured["switchCount"] == 1
    assert measured["occupancyMedian"] == 0.6
    assert measured["jitterReductionPct"] is not None


def test_ab_report_stays_pending_without_real_footage(tmp_path):
    output = tmp_path / "ab-report.json"
    assert measure_ab_main(["--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["realFootageStatus"] == "待真片"
    assert report["candidates"] == {
        "person-track-crop": None, "jianying": None}
    assert report["comparison"] is None
