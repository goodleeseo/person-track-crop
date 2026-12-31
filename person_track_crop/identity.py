"""Appearance-based identity recovery for fancam tracking.

The descriptor is a deterministic HSV colour histogram split into vertical
body regions. It needs no additional weights or runtime dependency and is
intended as an appearance cue, not a biometric-grade person recognizer.
"""
import cv2
import numpy as np


def appearance_descriptor(frame, box):
    """Return a normalized, three-region HSV histogram for a detected box."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    x1 = max(0, min(w - 1, int(round(x1))))
    x2 = max(x1 + 1, min(w, int(round(x2))))
    y1 = max(0, min(h - 1, int(round(y1))))
    y2 = max(y1 + 1, min(h, int(round(y2))))
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    # Avoid much of the box-edge background while retaining the clothing.
    rh, rw = roi.shape[:2]
    roi = roi[max(0, int(rh * 0.04)):max(1, int(rh * 0.96)),
              int(rw * 0.12):max(int(rw * 0.12) + 1, int(rw * 0.88))]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    regions = np.array_split(hsv, 3, axis=0)
    parts = []
    for region in regions:
        if region.size == 0:
            return None
        hue = cv2.calcHist([region], [0], None, [24], [0, 180]).reshape(-1)
        sat = cv2.calcHist([region], [1], None, [16], [0, 256]).reshape(-1)
        hue_total, sat_total = float(hue.sum()), float(sat.sum())
        if hue_total <= 0 or sat_total <= 0:
            return None
        parts.append(np.concatenate((hue / hue_total,
                                     sat / sat_total)) * 0.5)
    return np.stack(parts).astype(np.float32)


def appearance_similarity(left, right):
    """Bhattacharyya histogram similarity in [0, 1], or None if invalid."""
    if left is None or right is None:
        return None
    a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    if np.any(a < 0) or np.any(b < 0):
        return None
    coefficients = np.sqrt(a * b).sum(axis=-1)
    return float(np.clip(np.mean(coefficients), 0.0, 1.0))


def update_appearance(prototype, sample, weight=0.08):
    """Slowly adapt a trusted identity prototype to lighting variation."""
    if prototype is None:
        return np.array(sample, dtype=np.float32, copy=True)
    value = np.asarray(sample, dtype=np.float32)
    mixed = (1.0 - weight) * np.asarray(prototype, dtype=np.float32) + weight * value
    totals = mixed.sum(axis=1, keepdims=True)
    return mixed / np.maximum(totals, 1e-12)
