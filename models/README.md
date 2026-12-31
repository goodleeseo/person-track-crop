# YOLOX-S model

The ONNX model is **not included**. `../scripts/download_model.sh` is
opt-in and fetches OpenCV Zoo's `object_detection_yolox_2022nov.onnx`
export of YOLOX-S. Its pinned SHA-256 is in
[`yolox_s.onnx.sha256`](yolox_s.onnx.sha256).

The OpenCV Zoo export is licensed Apache-2.0; see
<https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox>
and the repository's [NOTICE](../NOTICE). This repository does not
repackage or redistribute the model weights.

## YuNet face-measurement model

The optional OpenCV Zoo YuNet ONNX model is not included. Download and
SHA-256 verify `face_detection_yunet_2023mar.onnx` with
`python scripts/download_yunet_model.py`; the pinned digest is in
[`face_detection_yunet_2023mar.onnx.sha256`](face_detection_yunet_2023mar.onnx.sha256).
Set `PERSON_TRACK_CROP_FACE_MODEL` to use a verified model at another local
path. Without the model or the OpenCV `FaceDetectorYN` API, face metrics
remain null and the quality gate is incomplete.
The OpenCV Zoo YuNet model is MIT-licensed; see its
<https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet>
model directory. The weights remain local and are not redistributed here.
