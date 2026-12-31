# YOLOX-S model

The ONNX model is **not included**. `../scripts/download_model.sh` is
opt-in and fetches OpenCV Zoo's `object_detection_yolox_2022nov.onnx`
export of YOLOX-S. Its pinned SHA-256 is in
[`yolox_s.onnx.sha256`](yolox_s.onnx.sha256).

The OpenCV Zoo export is licensed Apache-2.0; see
<https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox>
and the repository's [NOTICE](../NOTICE). This repository does not
repackage or redistribute the model weights.
