import argparse
import os
import json
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from person_track_crop.deliverable import (
    _source_metrics, _write_cover, build_filtergraph, package, quality_gate,
)
from scripts.measure_ab import main as measure_ab_main, measure


def test_quality_gate_reports_gaps_and_missing_measurements():
    incomplete = quality_gate({
        "subjectOccupancyMedian": 0.6, "faceBrightness": None,
        "blurScore": 20, "lostRatio": 0.2, "frameBrightnessMean": 120,
        "clippingRatio": 0.0, "faceInFrameRatio": 0.90,
        "headroomMedian": 0.06, "headroomP10": 0.04,
    })
    assert incomplete["status"] == "incomplete"
    assert incomplete["measuredStatus"] == "failed"
    assert incomplete["complete"] is False
    assert incomplete["checks"]["faceBrightness"]["status"] == "unmeasured"
    assert incomplete["checks"]["meanBrightness"]["status"] == "fail"
    assert incomplete["checks"]["faceBrightness"]["threshold"] == [161.0, 220.0]
    assert incomplete["gaps"]["subjectOccupancyMedian"] == 0.25
    assert incomplete["checks"]["subjectOccupancyMedian"]["threshold"] == [0.85, 0.95]
    assert incomplete["gaps"]["lostRatio"] == 0.1

    failed = quality_gate({
        "subjectOccupancyMedian": 0.90, "faceBrightness": 120,
        "blurScore": 60, "lostRatio": 0.05, "frameBrightnessMean": 131,
        "clippingRatio": 0.0, "faceInFrameRatio": 0.99,
        "headroomMedian": 0.06, "headroomP10": 0.04,
    })
    assert failed["status"] == "failed"
    assert failed["checks"]["faceBrightness"]["status"] == "fail"
    passed = quality_gate({
        "subjectOccupancyMedian": 0.90, "faceBrightness": 161,
        "blurScore": 60, "lostRatio": 0.05, "frameBrightnessMean": 131,
        "clippingRatio": 0.0, "faceInFrameRatio": 0.99,
        "headroomMedian": 0.06, "headroomP10": 0.04,
    })
    assert passed["status"] == "passed"
    assert passed["complete"] is True


def test_quality_gate_occupancy_inclusive_boundaries_and_out_of_range_gaps():
    metrics = {"faceBrightness": 161, "blurScore": 60, "lostRatio": 0.05,
               "frameBrightnessMean": 131, "clippingRatio": 0.0,
               "faceInFrameRatio": 0.98, "headroomMedian": 0.06,
               "headroomP10": 0.04}
    for occupancy in (0.85, 0.95):
        result = quality_gate({**metrics, "subjectOccupancyMedian": occupancy})
        assert result["status"] == "passed"
        assert result["checks"]["subjectOccupancyMedian"]["gap"] is None

    for occupancy, expected_gap in ((0.84, 0.01), (0.96, 0.01)):
        result = quality_gate({**metrics, "subjectOccupancyMedian": occupancy})
        assert result["status"] == "failed"
        assert result["complete"] is False
        assert result["gaps"]["subjectOccupancyMedian"] == expected_gap


def test_quality_gate_fails_low_face_and_headroom_metrics():
    result = quality_gate({
        "subjectOccupancyMedian": 0.90, "faceBrightness": 161,
        "blurScore": 60, "lostRatio": 0.05, "frameBrightnessMean": 131,
        "clippingRatio": 0.0, "faceInFrameRatio": 0.90,
        "headroomMedian": 0.04, "headroomP10": 0.02,
    })
    assert result["status"] == "failed"
    assert result["failedChecks"] == [
        "faceInFrameRatio", "headroomMedian", "headroomP10"]
    assert all("outside threshold" in reason
               for reason in result["failureReasons"].values())


def test_quality_gate_marks_unmeasured_face_metrics_incomplete():
    result = quality_gate({
        "subjectOccupancyMedian": 0.90, "faceBrightness": 161,
        "blurScore": 60, "lostRatio": 0.05, "frameBrightnessMean": 131,
        "clippingRatio": 0.0,
    })
    assert result["checks"]["faceInFrameRatio"]["status"] == "unmeasured"
    assert result["checks"]["headroomMedian"]["status"] == "unmeasured"
    assert result["checks"]["headroomP10"]["status"] == "unmeasured"
    assert result["status"] == "incomplete"


def test_quality_gate_uses_requested_stability_occupancy_band():
    metrics = {
        "subjectOccupancyMedian": 0.76, "subjectOccupancyTarget": 0.76,
        "faceBrightness": 161, "blurScore": 60, "lostRatio": 0.0,
        "frameBrightnessMean": 131, "clippingRatio": 0.0,
        "faceInFrameRatio": 0.98, "headroomMedian": 0.06,
        "headroomP10": 0.04,
    }
    result = quality_gate(metrics)
    assert result["checks"]["subjectOccupancyMedian"]["threshold"] == [0.71, 0.81]
    assert result["checks"]["subjectOccupancyMedian"]["status"] == "pass"
    assert result["status"] == "passed"


def test_source_metrics_reports_unmeasured_when_cascade_api_is_missing(
        monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace())
    metrics = _source_metrics("unused.mp4", 1)

    assert metrics["faceBrightness"] is None
    assert metrics["blurScore"] is None
    assert metrics["faceSamples"] == 0
    assert metrics["faceMetricMethod"] == (
        "unavailable; frame-level grayscale only")
    assert metrics["faceMetricReason"] == (
        "OpenCV FaceDetectorYN API is unavailable")
    assert metrics["frameSamples"] == 0


def test_source_metrics_uses_frame_fallback_without_face_detector(monkeypatch):
    np = pytest.importorskip("numpy")
    from types import SimpleNamespace

    frame = np.arange(60 * 80 * 3, dtype=np.uint8).reshape((60, 80, 3))

    class Capture:
        def isOpened(self):
            return True

        def set(self, *_):
            return True

        def read(self):
            return True, frame

        def release(self):
            pass

    fake_cv2 = SimpleNamespace(
        VideoCapture=lambda _: Capture(),
        CAP_PROP_POS_MSEC=0,
        COLOR_BGR2GRAY=0,
        CV_64F=0,
        cvtColor=lambda image, _: image[:, :, 0],
        Laplacian=lambda image, _: image,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    metrics = _source_metrics("unused.mp4", 1)

    assert metrics["faceBrightness"] is None
    assert metrics["blurScore"] is None
    assert metrics["frameSamples"] == 1
    assert metrics["frameBrightnessMean"] == float(frame[:, :, 0].mean())
    assert metrics["frameBlurScoreMean"] == float(frame[:, :, 0].var())
    assert metrics["clippingRatio"] == float(
        (frame[:, :, 0] >= 250).mean())
    assert metrics["clippingDefinition"].startswith(
        "BT.601 8-bit luma Y >= 250")
    assert metrics["faceMetricMethod"] == (
        "unavailable; frame-level grayscale only")


def test_source_metrics_uses_yunet_and_reports_face_sample_count(
        monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    from types import SimpleNamespace

    frame = np.full((60, 80, 3), 100, dtype=np.uint8)
    model = tmp_path / "yunet.onnx"
    model.touch()

    class Capture:
        def isOpened(self):
            return True

        def set(self, *_):
            return True

        def read(self):
            return True, frame

        def release(self):
            pass

    class Detector:
        @classmethod
        def create(cls, *_):
            return cls()

        def setInputSize(self, _):
            pass

        def detect(self, _):
            return 1, np.array([[10, 10, 20, 20, 0.9]], dtype=np.float32)

    fake_cv2 = SimpleNamespace(
        VideoCapture=lambda _: Capture(),
        FaceDetectorYN=Detector,
        CAP_PROP_POS_MSEC=0,
        COLOR_BGR2GRAY=0,
        CV_64F=0,
        cvtColor=lambda image, _: image[:, :, 0],
        Laplacian=lambda image, _: image,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    metrics = _source_metrics("unused.mp4", 1, model_path=str(model))

    assert metrics["faceMetricMethod"] == "OpenCV FaceDetectorYN YuNet"
    assert metrics["faceMetricReason"] is None
    assert metrics["faceSamples"] == 1
    assert metrics["faceBrightness"] == 100
    assert metrics["blurScore"] == 0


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


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                    reason="ffmpeg/ffprobe not on PATH")
def test_cover_excludes_title_interval_and_package_is_faststart(tmp_path):
    source = str(tmp_path / "source.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
         "color=c=black:s=160x90:r=10:d=3",
         "-vf", "drawbox=x=20:y=20:w=120:h=50:color=white:t=fill:"
                "enable='lt(t,1.5)'",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", source],
        check=True)
    cover = str(tmp_path / "cover.jpg")
    cover_result = _write_cover(source, cover, title_seconds=1.5)
    assert cover_result["timeSec"] >= 1.5

    out_dir = tmp_path / "package"
    args = argparse.Namespace(
        segment=[(source, 0, 3)], out_dir=str(out_dir),
        title="Synthetic", title_seconds=0.3, fade_seconds=0.1,
        watermark=None, caption_title="Synthetic",
        caption_description="Synthetic test", tracking_report=None,
        face_brightness_min=140.0, face_brightness_max=180.0)
    result = package(args)
    assert result["qualityGate"]["thresholds"]["faceBrightnessMin"] == 140.0
    assert result["timelineBasis"] == "concatenated-segment-local-seconds"
    assert result["durationSec"] == 3.0
    assert result["finalPackageDurationSec"] == 3.2
    assert result["timelineMapping"]["segments"][0]["sourceRangeSec"] == [0, 3.0]
    assert result["timelineMapping"]["segments"][0]["contentTimelineRangeSec"] == [
        0.0, 3.0]
    assert result["timelineMapping"]["segments"][0]["packageTimelineRangeSec"] == [
        0.2, 3.2]
    assert result["qualitySampleRangeSec"] == [0.3, 3.2]
    assert result["qualityMetrics"]["frameSamples"] == 3
    assert result["qualityMetrics"]["faceSamples"] == 0
    assert result["qualityMetrics"]["frameP5LumaMean"] is not None
    data = (out_dir / "output.mp4").read_bytes()
    assert 0 <= data.find(b"moov") < data.find(b"mdat")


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
