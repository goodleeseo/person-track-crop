#!/usr/bin/env sh
# Download the YOLOX-S ONNX model (OpenCV Zoo export, Apache-2.0, ~36 MB)
# into ./models/yolox_s.onnx and verify its SHA-256.
set -eu
cd "$(dirname "$0")/.."
mkdir -p models
model=models/yolox_s.onnx
tmp=$(mktemp "$model.XXXXXX")
trap 'rm -f "$tmp"' EXIT
trap 'exit 1' HUP INT TERM

curl -fL -o "$tmp" \
  https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx
echo "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063  $tmp" \
  | sha256sum -c -
mv -f "$tmp" "$model"
