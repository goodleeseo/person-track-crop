# Delivery package and A/B evaluation

## Assemble an output package

`person_track_crop.deliverable` builds a vertical package with a 1.5 s
English title card, 0.35 s matched video/audio crossfades between source
ranges, optional centered PNG watermark at 10% opacity, `cover.jpg`,
`caption.txt`, and `report.json`. The cover is the sharpest sampled frame
by Laplacian variance, sampled only after the title-card interval. MP4
outputs use FFmpeg `+faststart`, so the index is placed before media data
without a separate remux. Caption text is generic and never infers member
names.

```sh
python -m person_track_crop.deliverable \
  --segment stage.mp4 8 20 --segment stage.mp4 35 48 \
  --watermark logo.png --tracking-report tracked/report.json \
  --out-dir delivery/
```

The package gate checks median subject occupancy (0.85–0.95), detected-face
brightness (default 50–220, grayscale mean), detected-face Laplacian
sharpness (>= 35), and lost-target ratio (<= 0.10). Override the package
face-brightness range with `--face-brightness-min` and
`--face-brightness-max` (values from 0 to 255). These are not the external
formal checks: those separately require mean brightness >= 150 and face
brightness >= 165. The package gate measures face-region grayscale and
also has an upper bound; the formal mean and face checks are separate
calibration criteria and should not be treated as interchangeable.

A failed check keeps its individual `fail` status and numeric gap; an
unmeasured check is labeled `unmeasured`. If OpenCV face detection is
unavailable (including builds without `CascadeClassifier`), the report
keeps `faceBrightness` and `blurScore` null with a reason; it also reports
whole-frame `frameBrightnessMean` and `frameBlurScoreMean` as explicitly
non-face fallback measurements. Use an external face detector or manually
sample authorized face regions to assess the formal face threshold; do not
substitute whole-frame values for it. Pass a tracking report to supply
occupancy and visibility/loss evidence.

## Batch style preset

The `presets/stage-vertical.json` preset retains its parameter values in
each output report and defaults `zoom` to false. Run a batch manifest:

```sh
python scripts/run_preset.py --preset presets/stage-vertical.json \
  --manifest batch.json --out-dir batch-out/
```

The manifest is a JSON array with one object per video, e.g.
`[{"video":"stage.mp4","start":8,"duration":30,"tap_x":0.5,"tap_y":0.5}]`.
Zoom/highlights are only sent when a preset explicitly sets `"zoom": true`.

## A/B tool and report status

`python scripts/measure_ab.py --output ab-report.json` writes the report
template with `realFootageStatus: "待真片"` and null candidate results.
This is the current state: real stage footage and Jianying exports are
awaited from Li; no A/B result is claimed. With actual, manually annotated
frames, pass an input JSON matching `examples/ab-annotations.example.json`.
Each sample needs target ID, target box and crop rectangle in source-frame
pixels; `rawCropCenter` is optional and supplies the baseline for the
jitter-reduction estimate. The tool reports visibility, ID switches,
normalized center offset, subject occupancy, and jitter reduction for
both `person-track-crop` and `jianying`.

Do not include private footage in the repository. Record a non-sensitive
footage identifier and share only authorized annotations/report data.

## Model provenance

The model download remains opt-in: run `scripts/download_model.sh` only
when intentionally setting up inference. Expected SHA-256 and the
OpenCV Zoo Apache-2.0 provenance are recorded in `models/README.md` and
`models/yolox_s.onnx.sha256`. No model weights are stored here.
