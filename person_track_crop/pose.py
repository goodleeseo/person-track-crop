"""Optional local COCO-pose inference for a YOLOv8-pose ONNX model.

The model is never downloaded automatically. Inference uses the already
required ONNX Runtime CPU provider and all frames stay on the local machine.
"""
import cv2
import numpy as np
import onnxruntime as ort


class YoloPoseEstimator:
    """Return pose detections as ``{box, keypoints}`` in source pixels."""

    def __init__(self, model_path, threads=1, confidence=0.25, keypoint_confidence=0.25):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(threads))
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_h = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
        self.input_w = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 640
        self.output_name = self.session.get_outputs()[0].name
        self.confidence = confidence
        self.keypoint_confidence = keypoint_confidence

    def detect(self, frame):
        h, w = frame.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        rw, rh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(frame, (rw, rh))
        px, py = (self.input_w - rw) // 2, (self.input_h - rh) // 2
        canvas = np.full((self.input_h, self.input_w, 3), 114, np.uint8)
        canvas[py:py + rh, px:px + rw] = resized
        tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        raw = np.asarray(self.session.run([self.output_name],
                                          {self.input_name: tensor})[0])
        pred = raw[0] if raw.ndim == 3 else raw
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        if pred.shape[1] < 56:
            raise ValueError(
                "pose model output must contain box, confidence, and "
                "17 COCO keypoints (expected 56 values per candidate)")
        candidates = pred[pred[:, 4] >= self.confidence]
        if not len(candidates):
            return []
        rects = [[float(r[0] - r[2] / 2), float(r[1] - r[3] / 2),
                  float(r[2]), float(r[3])] for r in candidates]
        keep = cv2.dnn.NMSBoxes(rects, candidates[:, 4].tolist(),
                                self.confidence, 0.45)
        if len(keep) == 0:
            return []
        out = []
        for idx in np.asarray(keep).reshape(-1):
            row = candidates[int(idx)]
            x1 = max(0.0, (row[0] - row[2] / 2 - px) / scale)
            y1 = max(0.0, (row[1] - row[3] / 2 - py) / scale)
            x2 = min(float(w), (row[0] + row[2] / 2 - px) / scale)
            y2 = min(float(h), (row[1] + row[3] / 2 - py) / scale)
            keypoints = []
            for k in range(17):
                x, y, score = row[5 + 3 * k:8 + 3 * k]
                keypoints.append((
                    float((x - px) / scale),
                    float((y - py) / scale),
                    float(score) if np.isfinite(score) else 0.0))
            out.append({"box": (x1, y1, x2, y2),
                        "keypoints": keypoints})
        return out
