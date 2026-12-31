#!/usr/bin/env sh
# Download the YOLOX-S ONNX model (OpenCV Zoo export, Apache-2.0, ~36 MB)
# into ./models/yolox_s.onnx and verify its SHA-256.
set -eu
cd "$(dirname "$0")/.."
mkdir -p models
partial=models/yolox_s.onnx.part
trap 'rm -f "$partial"' EXIT HUP INT TERM
curl -fL --retry 3 -o "$partial" \
  https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx
expected=$(cut -d ' ' -f1 models/yolox_s.onnx.sha256)
actual=$(sha256sum "$partial" | cut -d ' ' -f1)
if [ "$actual" != "$expected" ]; then
  echo "SHA-256 mismatch: expected $expected, got $actual" >&2
  exit 1
fi
mv "$partial" models/yolox_s.onnx
trap - EXIT HUP INT TERM
echo "SHA-256 verified against models/yolox_s.onnx.sha256"
