"""YOLOX-S person detector (ONNX Runtime, CPU).

Expects the OpenCV Zoo export of YOLOX-S: input ``images`` [1,3,640,640]
(BGR, 0-255, letterboxed with 114 padding), raw output [1,8400,85]
before decoding. See README for the model download link.
"""
import os

import cv2
import numpy as np
import onnxruntime as ort

INPUT_SIZE = 640


def default_threads():
    """ONNX intra-op threads.

    More threads is not always faster: on a CPU-quota-limited machine
    (shared vCPU), letting ONNX Runtime spawn a thread per visible core
    oversubscribes and slows inference down (measured: 4 threads
    310 ms/frame vs 2 threads 195 ms/frame on a 1.5-CPU quota with
    4 visible cores). Default to half the visible cores, capped at 4,
    leaving headroom for decode/encode. Override with the
    PERSON_TRACK_CROP_THREADS environment variable.
    """
    env = os.environ.get("PERSON_TRACK_CROP_THREADS")
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return max(1, min(4, (os.cpu_count() or 2) // 2))
STRIDES = (8, 16, 32)
PERSON_CLASS = 0  # COCO class id for "person"


def _nms(boxes, scores, iou=0.45):
    if len(boxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.0, iou)
    if len(idx) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    idx = np.array(idx).flatten()
    return boxes[idx], scores[idx]


class YoloxDetector:
    """Detect people in a BGR frame. Returns (boxes xyxy, scores)."""

    def __init__(self, model_path, threads=None):
        self.threads = threads if threads else default_threads()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        grids, strides = [], []
        for stride in STRIDES:
            n = INPUT_SIZE // stride
            yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), stride))
        self.grid = np.concatenate(grids).astype(np.float32)
        self.stride = np.concatenate(strides).astype(np.float32)

    def detect(self, frame, thresh=0.35):
        h, w = frame.shape[:2]
        r = min(INPUT_SIZE / h, INPUT_SIZE / w)
        nh, nw = int(h * r), int(w * r)
        img = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, np.uint8)
        img[:nh, :nw] = cv2.resize(frame, (nw, nh))
        blob = img.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.session.run(None, {"images": blob})[0][0]  # 8400x85
        xy = (out[:, :2] + self.grid) * self.stride
        wh = np.exp(out[:, 2:4]) * self.stride
        boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1) / r
        scores = out[:, 4] * out[:, 5 + PERSON_CLASS]
        mask = scores > thresh
        boxes = np.clip(boxes[mask], [0, 0, 0, 0], [w, h, w, h])
        return _nms(boxes.astype(np.float32), scores[mask].astype(np.float32))
