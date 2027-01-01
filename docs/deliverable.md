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

The current quality-gate version is `quality-gate-v2`; retired 150/165
brightness thresholds are not used. It checks mean frame luma >=131,
YuNet face luma >=161 and <=220, clipped-pixel ratio <1%, face Laplacian
variance >=35, median subject occupancy (0.85–0.95), and lost-target ratio
<=0.10. Override the face range with `--face-brightness-min` and
`--face-brightness-max` (0–255). Reports include values, thresholds, sample
counts, method, and per-check failure reasons. A measured failure stays
`failed` in its individual check and `measuredStatus`; unavailable
measurements stay null and make the overall gate `incomplete`, never a pass.
Clipping is defined consistently as the ratio of sampled output pixels
whose BT.601 8-bit luma Y is at least 250 on a 0–255 scale (near-white); do not compare
ratios computed with a different threshold or RGB-channel rule.

Face metrics use OpenCV `FaceDetectorYN` YuNet. Install the optional,
SHA-256-pinned model with `python scripts/download_yunet_model.py`; weights
are not committed. Without the model or API, `faceBrightness` and
`blurScore` stay null with a reason. Whole-frame luma and Laplacian values
remain separate, non-face metrics. Pass a tracking report to supply
occupancy and visibility/loss evidence.

Fancam render quality is controlled independently:

```sh
python -m person_track_crop --video stage.mp4 --out-dir tracked/ --fancam \
  --no-stabilize --no-sharpen --no-enhance
```

By default, the renderer samples the source for one bounded luma curve
(black and p5 fixed, maximum lift 24), then applies unsharp once with
`13:13:1.4:13:13:0.7`. `--brightness-target-mean` (131) and
`--brightness-target-face` (161) set targets; `--brightness-max-lift` tunes
the lift up to its safety cap of 24. `--no-enhance` skips the
brightness operation when an input has already been processed.
`--sharpen-size`, `--sharpen-amount`, and `--sharpen-chroma` tune unsharp;
`--no-sharpen` and `--no-stabilize` are independent switches. The report
records actual settings and gate measurements. The face target is not
fabricated when YuNet is unavailable, and a global tone curve cannot
independently lift a face darker than the frame mean; that condition is
reported for retesting rather than hidden by relaxing the gate.

Native/tracking reports use clip-local `durationSec`; package reports use
the sum of segment-local content durations for the same `durationSec` field.
`finalPackageDurationSec` separately includes the title card and crossfade
overlaps. Package reports map source, concatenated-content, and final package
times in `timelineMapping`.

## Smoothing and lighting A/B protocol

For smoothing comparisons, hold the synthetic trajectory, sample timestamps,
output dimensions, tracking boxes and encoding settings fixed. Run
`current`, `moving-average`, `savitzky-golay` and `one-euro`, changing no
other parameter. Compare output-space centre displacement median/p95,
occupancy median/range, effective crop magnification range, jitter reduction,
lost samples/segments and ID-switch counts. Record the frame-window size and
the equivalent seconds; One Euro velocity is evaluated in pixels per second
using sample timestamps. Rendered edge/hand containment remains a manual
check as well as a reported metric.

Keep highlight push-in off for the baseline. If testing it, use a separate
A/B pair with 1.05–1.15× zoom for 0.6–1.2 s, and compare the reported
`highlightSafety` subject/hand/boundary checks and effective occupancy.
The current log-scale zoom easing can be `smoothstep` or cosine.

For cold-white calibration, record the clip-local representative neutral-white
frame with `--neutral-white-time` and each lamp-color transition to review
with repeatable `--lighting-transition-time` options. `report.json` stores
these annotations, selected preset and the synthetic skin blue-bias guard.
The bundled neutral/skin/warm/cool patch fixture is only a deterministic
recipe check; real stage footage remains explicitly pending and must be
retested before claiming calibrated color. The timestamps currently guide
manual review; segment-specific white-balance automation is not implemented.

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
