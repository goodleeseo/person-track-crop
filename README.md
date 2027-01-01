# person-track-crop

Follow one person in a landscape video and render a 9:16 vertical clip
that keeps them in frame — the kind of auto-reframing you need when
turning a wide shot into a Short / Reel / TikTok.

After [installation](#install), run this on your landscape footage.

```bash
python -m person_track_crop --video input.mp4 --out-dir out/
```

[Compare center and tracked crops](docs/comparison.md) · [Troubleshooting](TROUBLESHOOTING.md) · [Report a problem](https://github.com/goodleeseo/person-track-crop/issues) · [Contribute](CONTRIBUTING.md)

For multi-segment delivery packages, batch presets, quality gates and
the real-footage A/B measurement template, see
[Delivery package and A/B evaluation](docs/deliverable.md).

Capture a wide shot or trim it with [FFmpeg](https://ffmpeg.org/). Send `out/output.mp4` to [silence-cut-tool](https://github.com/goodleeseo/silence-cut-tool) and then [speech-to-subtitle](https://github.com/goodleeseo/speech-to-subtitle).

Pipeline: **YOLOX-S** (ONNX, CPU) person detection sampled at 6 fps →
**ByteTrack** multi-object tracking → smoothed 9:16 crop path
(EMA + gap interpolation) → **ffmpeg** H.264 render with original audio.

No GPU, no cloud, no API keys. Everything runs locally.

> 繁體中文說明在下方 [中文說明](#中文說明)。

## Status

Early (v0.5.2). Fancam mode (`--fancam`) now offers selectable
smoothing methods, displacement measurements, a group-landscape
1920×840 layout, optional highlight push-ins, and cold-white
calibration review points. It retains a stabilised 9:16 preset with a
virtual gimbal, manual keyframe
correction, highlight push-ins, watermark, cold-white grade,
fade-out, and an honest `report.json` — see
[Fancam mode](#fancam-mode---fancam) for measured numbers, including
where it falls short. The base pipeline was verified end-to-end on a
pedestrian test clip (10 s, 3 people in the reference frame, output
324×576); v0.2.0 was a CPU performance release (26.3 s → 13.5 s on
that clip). See [CHANGELOG](CHANGELOG.md). Real multi-person scenes
— group dance, similar outfits, fast crossings — are **not yet
validated**. See [Known limitations](#known-limitations) before
relying on it.

## Install

Requirements: Python 3.10+, and `ffmpeg` with libx264 on your PATH
(`ffmpeg -version`).

```bash
git clone https://github.com/goodleeseo/person-track-crop.git
cd person-track-crop
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./scripts/download_model.sh   # YOLOX-S ONNX, ~36 MB, into models/
```

The model is the OpenCV Zoo export of YOLOX-S (Apache-2.0), downloaded
from <https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox>
and verified by SHA-256 in the script. Weights are not committed to
this repo. If you already have the file elsewhere, pass `--model PATH`
or set `PERSON_TRACK_CROP_MODEL`.

## Browser app (experimental)

`web/` is a static, build-free browser app. Open `web/index.html` via a
local HTTP server (not `file://`):

```bash
python -m http.server 8000
# open http://localhost:8000/web/
```

Choose a landscape video, load the OpenCV Zoo YOLOX-S model (about
36 MB; fetched directly from OpenCV Zoo and SHA-256 checked in the
browser) or choose a local `.onnx` file, tap the person in the first
frame, then track, preview, and export. The model is not stored in this
repository. Inference and video processing happen in the browser; this
app does not upload the video or model to an application server. The
ONNX Runtime Web library is loaded from jsDelivr.

The browser version samples detections at 6–12 fps and uses nearest
neighbour association with a simple color anchor, not the Python
ByteTrack implementation. It uses a fixed 9:16 crop, headroom target,
dead zone, and One Euro smoothing. Export uses `canvas.captureStream`
and `MediaRecorder`; the app reports the selected MP4/WebM format and
whether Web Audio audio capture was available. Browser support, CPU
speed, long-video memory use, tracking through occlusion, audio routing,
and mobile export performance vary. Use a current desktop browser for
long clips. The page reports unsupported features and processing
errors instead of claiming a successful export.

Run the browser logic checks with Node.js:

```bash
node --check web/app.mjs
node --check web/tracking.mjs
node --test web/tracking.test.mjs
```

## Usage

```bash
# Follow the person closest to frame center, whole video:
python -m person_track_crop --video input.mp4 --out-dir out/

# Follow the person at a tap point (normalized 0-1) in the first frame,
# only seconds 5-20:
python -m person_track_crop --video input.mp4 --out-dir out/ \
    --tap-x 0.86 --tap-y 0.49 --start 5 --end 20
```

Output:

- `out/output.mp4` — 9:16 vertical video, original audio if present.
- `out/result.json` — also printed to stdout as a single JSON object:
  `trackId`, reference-frame `detections` (normalized boxes),
  `cropPath` (`{t, cx}` samples), dimensions, timing. On failure the
  JSON is `{"error": "..."}` and the exit code is non-zero — it never
  fakes success. Progress logs go to stderr.

## Fancam mode (`--fancam`)

A preset for fan-cam style clips: follow one person for ~30 s and
render a stabilised 720×1280 vertical video in a single ffmpeg
encode — crop trajectory with zero-phase smoothing and a virtual
gimbal (dead zone + crop speed limit + margin reserve), then
cold-white grade → watermark → highlight push-in → final fade-out,
audio faded in sync. Detection sampling defaults to 12 fps in this
mode (base mode: 6 fps). Everything still runs locally; no face
recognition, it only follows the person you pick (`--tap-x/--tap-y`,
else nearest frame centre).

Install is the same as above (Python 3.10+, ffmpeg with libx264,
`pip install -r requirements.txt`, `./scripts/download_model.sh`
for the ~36 MB YOLOX-S model into `models/`; or pass `--model PATH`
/ set `PERSON_TRACK_CROP_MODEL`).

Quick start — 30 s clip starting at 0:42, one highlight push-in,
PNG watermark, manual keyframe correction:

```bash
python -m person_track_crop --video in.mp4 --out-dir out/ \
    --fancam --start 42 --duration 30 --tap-x 0.5 --tap-y 0.5 \
    --highlight 8:11:1.15 --watermark logo.png \
    --keyframes examples/keyframes.example.json
```

Outputs: `out/output.mp4`, `out/result.json`, and `out/report.json`
(the honest report, also embedded in `result.json`).

### Parameters

Defaults are the fancam preset; every value below matches `--help`.

| Flag | Default | Meaning |
|---|---|---|
| `--fancam` | off | Enable fancam mode (required for all flags below) |
| `--start` / `--duration` / `--end` | `0` / `30` s / — | Clip range; `--duration` and `--end` are mutually exclusive |
| `--tap-x` / `--tap-y` | frame centre | Subject tap point, normalised 0–1 |
| `--sample-fps` | `12` | Detection sampling rate (denser = slower) |
| `--out-size` | `720x1280` | Output size `WxH` (even integers); `1920x840` provides a group-landscape canvas |
| `--layout` | `vertical` | `group-landscape` selects `1920x840`; tap selection still anchors the tracked subject |
| `--smooth` | `0.45` | Smoothing strength 0–1 (higher = steadier crop, subject wanders more in frame) |
| `--smooth-sigma` | disabled | Additional Gaussian smoothing sigma in sampled frames; `2` gives an approximately 8-frame-wide window at 12 fps |
| `--smooth-method` | `current` | `current` zero-phase EMA, `moving-average`, `savitzky-golay`, or `one-euro` |
| `--smooth-window` | `7` / `15` | Sampled-frame window: moving average 5–11 (default 7), Savitzky–Golay 11–21 (default 15); report also gives its seconds |
| `--smooth-order` | `2` | Savitzky–Golay polynomial order 2 or 3 |
| `--one-euro-min-cutoff` / `--one-euro-beta` | `1.2` / `0.05` | One Euro starting values, constrained to 1–1.5 and 0.02–0.08; velocity uses px/s and sample timestamps |
| `--margin` | `0.12` | Margin reserve 0–0.5: crop window is this much smaller than the largest fitting window, leaving shake-compensation room (costs resolution) |
| `--dead-zone-px` | `3` | Gimbal dead zone in 720×1280 output pixels, scaled with output resolution |
| `--dead-zone` | unset | Legacy dead-zone fraction of crop width; overrides `--dead-zone-px` |
| `--max-speed` | `0.5` | Crop-centre speed cap, crop widths per second |
| `--max-speed-px` / `--max-accel-px` | unset | Optional source-pixel limits per sampled frame and per sampled frame² |
| `--anchor-lock` | off | Keep the face/head anchor at output x=50% and the configured head-top margin, subject to motion limits |
| `--headroom` | `0.06` | Target head-top margin as a fraction of crop height |
| `--highlight START:END[:ZOOM]` | none | Highlight push-in, seconds from clip start, zoom default `1.15`; repeat for a 2nd segment (max 2, non-overlapping) |
| `--highlight-ramp` | `0.8` | Highlight zoom ramp seconds at each edge |
| `--highlight-push` / `--highlight-at` | off | Optional single push-in multiplier 1.05–1.15 and its clip-local start time |
| `--highlight-duration` | `0.8` s | Push-in duration 0.6–1.2 s |
| `--highlight-easing` | `smoothstep` | `smoothstep` or cosine easing; zoom is smoothed in log-scale |
| `--watermark PNG` | none | Transparent PNG watermark |
| `--watermark-text TEXT` | none | Text watermark instead of PNG |
| `--watermark-pos` | `top-left` | `top-left` / `top-right` / `bottom-left` / `bottom-right`; top-left avoids platform UI (like rail, captions) |
| `--watermark-opacity` | `0.85` | 0–1 |
| `--watermark-scale` | native size | Watermark width as fraction of output width |
| `--fade-out` | `1.0` | Fade to black/silence at the end, seconds; `0` disables |
| `--cold-white` | `standard` | `light` / `standard` / `strong` / `off` |
| `--neutral-white-time` | unset | Clip-local representative neutral-white reference frame (manual review annotation) |
| `--lighting-transition-time` | none | Clip-local lighting-change time to review; repeat per transition |
| `--no-stabilize` | off | Disable frame stabilization only |
| `--no-enhance` | off | Skip the single bounded brightness calibration |
| `--brightness-target-mean` | `131` | Mean frame-luma target |
| `--brightness-target-face` | `161` | Face-luma quality target |
| `--brightness-max-lift` | `24` | Maximum lift (safety cap) |
| `--no-sharpen` | off | Disable unsharp only |
| `--sharpen-size` | `5` | Odd unsharp kernel, 3–23 |
| `--sharpen-amount` | `0.5` | Luma unsharp amount |
| `--sharpen-chroma` | `0.25` | Chroma unsharp amount |
| `--keyframes JSON` | none | Manual keyframe correction file (below) |
| `--model PATH` | `models/yolox_s.onnx` | YOLOX-S ONNX weights |

Face brightness and sharpness use YuNet when its separately downloaded,
SHA-256-pinned model is available. See
[`models/README.md`](models/README.md); otherwise the report keeps face
measurements null and marks the gate incomplete.

### Keyframe correction

When the tracker loses or swaps the subject, mark the correct
subject centre at the start **and** end of the bad segment; the
automatic trajectory is offset by (keyframe − automatic) there,
linearly interpolated between keyframes and fading back to zero
over 2 s outside the keyframed range. The automatic motion shape is
preserved. See
[`examples/keyframes.example.json`](examples/keyframes.example.json).

```json
{"keyframes": [{"time": 12.7, "cx": 0.42, "cy": 0.55},
               {"time": 15.2, "cx": 0.47, "cy": 0.53}]}
```

- `time`: seconds **from clip start** (`--start`), not source start.
- `cx` / `cy`: subject centre in **normalised source-frame
  coordinates** (0–1). Pixel coordinates are rejected as an error.
- `scale` (optional, 1.0–2.0): parsed and reported but **not
  rendered** in this version — rendered push-in zoom comes only
  from `--highlight`. A non-1 `scale` produces a report warning
  instead of a silent no-op.

### Reading `report.json`

Every fancam run writes `report.json` and never hides a bad result.
Key fields:

- `subjectVisibleRatio` / `subjectVisibleSamples` / `totalSamples`
  — how often the target was actually tracked. Low values mean the
  crop mostly held/interpolated a stale position.
- `lostSegments` / `lostTotalSec` — when the track was missing
  (seconds from clip start). This is where keyframes belong.
- `idSwitchCount` / `suspectedIdentitySwitches` — identity recovery
  diagnostics from the same tracking report; ID-switch data is not inferred
  from crop motion.
- `centerOffsetMedian` / `centerOffsetP90` — horizontal distance
  from subject centre to crop centre ÷ crop width (0 = dead centre,
  0.5 = at the edge), over visible samples. Design targets:
  median ≤ 0.08, p90 ≤ 0.15.
- `subjectFullyInCropRatio` — share of visible samples with the
  whole subject box inside the crop (target ≥ 0.95).
- `subjectCenterDisplacementMedianPx` / `subjectCenterDisplacementP95Px`
  — output-space centre displacement between adjacent tracked samples;
  `subjectCenterDisplacementSampleIntervalSec` records the cadence.
- `subjectOccupancyMedian` / `subjectOccupancyMin` / `subjectOccupancyMax`
  — subject-box height ÷ crop height; effective occupancy also includes
  any highlight zoom.
- `faceInFrameRatio`, `headroomMedian` and `headroomP10` — face
  containment plus top-margin distribution. The quality gate requires
  a face ratio of at least 0.95, median headroom of at least 0.05, and
  p10 of at least 0.03. When YuNet is unavailable, face containment is
  explicitly unmeasured and the gate is incomplete rather than guessed.
- `jitterRmsBeforePx` / `jitterRmsAfterPx` / `jitterReductionPct`
  — high-frequency crop-path jitter vs a crop glued to the raw
  subject centre (target ≥ 60% reduction).
- `maxCropSpeedCropWidthsPerSec` — fastest crop movement (cap 0.5).
- `maxCropSpeedPxPerFrame` / `measuredCropAccelerationPxPerFrame2` —
  measured source-space movement against the optional stability-preset
  limits; the configured limits are reported beside them.
- `cropWidth` / `cropHeight` / `upscaleFactor` — how much the crop
  is enlarged to the output size; > 1.5× will look soft.
- `effectiveUpscaleFactorMedian` / `Min` / `Max` — actual magnification
  including push-ins. `highlightSafety` records subject/hand containment,
  occupancy and source-bound checks for each push-in.
- `clippingDefinition` — fixed as BT.601 8-bit luma Y ≥250 on the 0–255 scale, measured
  as the fraction of near-white output pixels.
- `coldWhiteCalibration` records the selected neutral-white frame and
  lighting-transition review times. Synthetic checks are not a substitute
  for real-stage retesting; these timestamps are review annotations, not
  segment-specific white-balance automation. The report marks that status
  and records the synthetic skin blue-bias guard (B≤R).
- `warnings` — plain-language problems (small crop, low visibility,
  offset/jitter targets missed, no audio track, …). Read these
  first. `processingSec`, `hasAudio`, `effectsApplied` and the
  source/output dimensions are included too.

Note the metrics measure the *detected* box: if the tracker followed
the wrong person, the numbers can look fine while the clip is
wrong. Always watch the output.

### Smoothing A/B protocol

Run all four `--smooth-method` values on the same synthetic trajectory,
timestamps, output size and target boxes; change only the smoother.
Compare output-centre median/p95 displacement, occupancy range,
`jitterReductionPct`, visibility/lost and ID-switch fields, plus the
rendered bounds. Record sampled-frame window and derived seconds for the
moving-average/Savitzky–Golay variants. One Euro uses pixels/second and
actual sample timestamps, so keep `--sample-fps` fixed. `current` remains
the baseline, and synthetic improvements do not establish real-footage
quality.

### Stability-first framing

On handheld footage, 90% subject-height occupancy and a stable crop
cannot generally be achieved together: a tight window must chase body
movement and leaves little room for shake correction. Prefer complete
framing and stability over filling the canvas. The
`stability-first` preset targets 76% occupancy (adjustable across
0.73–0.80), uses a 10% crop reserve, an approximately 8-frame Gaussian
window, 12 source px/frame speed and 3 source px/frame² acceleration
caps, and locks the face/head anchor near the top with 6% headroom.

Run it through the batch preset runner (manifest entries use `video`
and may include `start`, `duration`, `tap_x` and `tap_y`):

```bash
python scripts/run_preset.py --preset presets/stability-first.json \
    --manifest clips.json --out-dir rendered/
```

For static or very steady footage where a closer crop is more important,
keep the default preset or raise `--subject-occupancy` toward 0.90. For
handheld material, use `stability-first` and verify the face/headroom
gate in each `report.json`; high occupancy may still be limited by crop
geometry and the need to keep hands in frame.

For v0.5.0, the synthetic One Euro run had the best measured
output-centre displacement: median 14.07 px and p95 27.72 px. All 68
tests pass; real-footage retesting remains pending.

The v0.5.2 opening-lookahead synthetic run kept the face in frame for
100% of the first 1.8 seconds; the face-in-frame target is 95%. The
feathered face-local brighten measured frame mean 129.09, face mean
160.94, 0% clipped pixels, and Laplacian sharpness 122.92. The
stability-first preset measured 0.7586 subject-height occupancy, with
the acceleration clamp implemented. All 79 tests pass; customer
real-footage retesting is pending.

The v0.5.1 stability-first synthetic run measured 100% face
containment, 8.84% median headroom, and 39.23/69.79 px median/p95
displacement. All 74 tests pass; customer real-footage retesting is
pending.

### Measured results (v0.3.0, honest numbers)

Synthetic and real footage are reported separately; neither is a
promise for your footage.

**Synthetic** (`tests/test_e2e_fancam.py`, known ground truth):
1280×720, 6 s, 24 fps + audio; subject box 200×480 traversing
slowly (±150 px, 12 s period) with hand shake (14 px @ 3 Hz +
8 px @ 5.3 Hz); default preset, highlight 2–4 s @ 1.15×, PNG
watermark, fade-out 1 s.

| Metric | Target | Measured (synthetic) |
|---|---|---|
| Centre offset median | ≤ 0.08 | **0.030** |
| Centre offset p90 | ≤ 0.15 | **0.079** |
| Subject fully in crop | ≥ 95% | **100%** |
| Jitter RMS reduction | ≥ 60% | **63.1%** |
| Output | 720×1280, 6 s, audio | 720×1280, 6.000 s, 144 frames, audio present |
| Fade-out | last frame ≈ black | mean brightness 6.5/255 at t=5.95 s |
| Watermark | present top-left | magenta patch measured BGR (248, 27, 246) |
| Cold-white `standard` | R−B drops vs ungraded | background R−B **+24.0 → −11.0** (Δ −35) |

Caveats: the crop window is only 300×534 (720p landscape source),
upscaled 2.40× to 720×1280 — the report warns about this; it will
look soft. That historical measurement used `--smooth 0.45` and
the legacy `--dead-zone 0.02`; the current starting dead zone is
`--dead-zone-px 3` (resolution-scaled). Method-to-method synthetic
measurements are recorded in the task result outside this repository.

**Real footage** (pedestrian test clip, not a stage): 768×576,
10 fps, no audio, `--fancam --duration 30` at 12 fps sampling,
shared CPU. The target walked out of the track after ~3.9 s and
never re-acquired: **visible 38/300 samples (12.7%)**, lost
26.2 s — the report says so in `warnings`, and the crop held its
last position for the rest. Over the visible samples: offset
median 0.069, p90 0.090, fully-in-crop 100%; jitter reduction
46.4% (below the 60% target; the baseline jitter was already tiny,
1.06 px, and most of the clip was interpolated, so treat this
number as weak evidence either way). Crop 284×506, upscaled 2.54×.
Total processing **89.1 s** for 30 s of 768×576 — this does **not**
verify the design target of ≤ 3 min for 1080p/30 s, which remains
unmeasured; detection dominates the time.

### Fancam limitations

- **Not "perfectly stable".** The crop can only re-choose which
  part of each frame you see. It cannot fix a subject who left the
  source frame, motion blur, rolling-shutter wobble, rotational
  (tilt) shake — only translational shake is compensated — or
  parallax between foreground heads and the stage. The goal is
  "slow gimbal follow", not pinning the subject dead-centre
  (that makes the background swing and viewers dizzy).
- **Landscape 1080p is soft.** A 9:16 crop of 1920×1080 is at most
  608×1080 before margin reserve (~535×950 at the default 0.12),
  upscaled ~1.35× to 720×1280 and 2× to 1080×1920. For sharp
  fancams shoot 4K (either orientation) or portrait.
- **Real multi-person scenes are unvalidated**: group dance,
  similar outfits, fast crossings, stage lighting, LED-screen
  faces. The tracker may swap or lose the subject and does not
  re-acquire after long occlusion — keyframe correction is the
  intended fix, not an afterthought.
- Highlight segments are manual (you pick the seconds); there is
  no automatic highlight detection yet.
- Cold-white presets are fixed recipes, not auto white balance
  (which fights stage lighting); `strong` is intentionally icy and
  can push skin blue. Calibrate on your own footage.
- Keyframe `scale` is not rendered (use `--highlight` for zoom).

### Help test fancam mode

This mode needs real-world testing more than it needs features.
If you try it on your own footage, please open an issue with the
**fancam test report** template: source specs, the full command,
your `report.json`, and where it went wrong (timestamps). That is
exactly the data needed to tune smoothing and tracking. Please do
**not** upload private or unreleased footage — specs, commands and
`report.json` are enough; a short clip you have the rights to share
is welcome but never required.

## How it works

1. Sample frames at 6 fps over the requested range by walking the
   stream once (`grab()`/`retrieve()`, only sampled frames decoded);
   detect people with YOLOX-S (COCO person class, threshold 0.35,
   NMS). ONNX intra-op threads default to half the visible cores
   (cap 4) — on CPU-quota-limited machines the runtime default
   oversubscribes and is slower. Override with
   `PERSON_TRACK_CROP_THREADS`.
2. Track detections with ByteTrack (`trackers` package).
3. Pick the target: the smallest box containing the tap point, else
   the box nearest the tap, else nearest frame center. Reference-frame
   boxes are matched to confirmed track ids by IoU.
4. Build the crop-center path from the target's box centers;
   missing samples are linearly interpolated (ends held), then
   EMA-smoothed (alpha 0.25) and clamped inside the frame.
5. Render in a single ffmpeg process: the crop path becomes a
   piecewise-linear `crop` x expression over time, so ffmpeg does
   decode + crop + H.264/AAC encode itself. If that fails, it falls
   back to decoding in Python and piping raw frames to ffmpeg.

## Known limitations

- **Track survival is the weak point.** In the validation clip the
  target was visible in only 13/60 sampled frames (~2.2 s); after
  that the crop holds/interpolates the last position. It never
  switches to a different person, but it also does not re-acquire
  the target after a long occlusion (no ReID yet).
- **Multi-person accuracy is unvalidated**: similar outfits, group
  dance, and fast crossings may swap or lose ids.
- YOLOX-S misses small/far people more often than larger detectors.
- 6 fps sampling means fast motion is followed with ~1/6 s
  interpolation steps, not per-frame detection.
- Portrait sources narrower than 9:16 are center-cropped vertically;
  the horizontal path has no effect there.
- Rotation metadata and variable-frame-rate video are not specially
  handled (OpenCV decoding + container fps).

Roadmap ideas: lost-track re-acquisition, optional ReID appearance
features, a quality detector option, per-frame mode for short clips.

## Tests

```bash
python -m pytest tests/ -q   # unit + synthetic fancam end-to-end
python tests/test_smoke.py   # no model or video needed
```

The fancam end-to-end test (`tests/test_e2e_fancam.py`) renders a
fully synthetic clip through the real ffmpeg path — no model
weights, no real footage — and checks duration, 720×1280 size,
audio, fade-to-black, watermark pixels, cold-white direction, and
the centre-offset / jitter targets. It is skipped without
ffmpeg/ffprobe.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for
third-party attribution (YOLOX, ByteTrack/`trackers`, `supervision`,
ONNX Runtime, OpenCV). ffmpeg is invoked as an external program and
is not distributed with this project; install it under its own license.

---

## 中文說明

**person-track-crop**：在橫式影片中追蹤一個人，輸出跟著他移動的
9:16 直式影片（Shorts／Reels／TikTok 用）。流程是 YOLOX-S
（ONNX，CPU）以 6 fps 偵測人物 → ByteTrack 追蹤 → 平滑裁切路徑
→ ffmpeg 輸出 H.264 並保留原音軌。全程本機執行，不需要 GPU、
雲端或 API key。

### 瀏覽器網頁版（實驗性）

`web/` 是不需建置步驟的靜態網頁。於 repo 根目錄執行
`python -m http.server 8000`，再開啟 `http://localhost:8000/web/`
（請勿用 `file://`）。選擇橫式影片、載入 OpenCV Zoo YOLOX-S
（約 36 MB，瀏覽器會從來源下載並驗證 SHA-256）或選取本機
`.onnx`，點選首幀主體後即可追蹤、預覽及匯出。影片不會上傳；
推論與處理都在瀏覽器執行。ONNX Runtime Web 從 jsDelivr 載入。

偵測取樣為 6–12 fps，使用最近鄰加簡易顏色錨點，不是 Python
版 ByteTrack。匯出格式依瀏覽器選擇 MP4/WebM，並回報 Web Audio
音訊擷取狀態。追蹤、效能、長影片記憶體、手機匯出與音訊支援
依瀏覽器而異；建議長片使用新版本桌面瀏覽器。用 Node.js 執行
`node --check web/app.mjs && node --check web/tracking.mjs &&
node --test web/tracking.test.mjs` 可檢查網頁核心。

### 直拍模式（fancam mode，v0.3.0 新增）

`--fancam` 是直拍預設：跟拍一個人約 30 秒，輸出穩定化的
720×1280 直式影片，一次 ffmpeg 編碼完成——零相位平滑＋虛擬雲台
（死區、裁切速度上限、邊距預留）算出裁切軌跡，再依序套冷白色調、
浮水印、高光推近、最後淡出（聲音同步淡出）。此模式偵測取樣預設
12 fps（基本模式 6 fps）。全程本機執行、不做人臉辨識，只追你點選
的那個人（`--tap-x/--tap-y`，沒給就選最靠近畫面中心者）。

安裝同上方英文段落：Python 3.10+、ffmpeg（需 libx264）、
`pip install -r requirements.txt`、`./scripts/download_model.sh`
下載約 36 MB 的 YOLOX-S 模型到 `models/`（或用 `--model PATH` /
環境變數 `PERSON_TRACK_CROP_MODEL` 指定既有權重）。

快速開始——從第 42 秒抓 30 秒、一段高光推近、PNG 浮水印、
人工關鍵幀修正：

```bash
python -m person_track_crop --video in.mp4 --out-dir out/ \
    --fancam --start 42 --duration 30 --tap-x 0.5 --tap-y 0.5 \
    --highlight 8:11:1.15 --watermark logo.png \
    --keyframes examples/keyframes.example.json
```

輸出：`out/output.mp4`、`out/result.json`、`out/report.json`
（誠實報告，也內嵌在 `result.json` 裡）。

主要參數（預設值與 `--help` 一致）：`--out-size 720x1280`；
團體寬畫布可用 `--out-size 1920x840` 或 `--layout group-landscape`
（點選仍選追蹤錨點，非多人聯合追蹤）；
`--smooth-method current|moving-average|savitzky-golay|one-euro`
（移動平均 5–11 幀、Savitzky–Golay 11–21 幀二至三階、
One Euro min_cutoff 1–1.5、beta 0.02–0.08，時間依取樣時間戳換算）；
`--dead-zone-px 3`（以 720×1280 輸出像素為基準，解析度等比縮放；
舊 `--dead-zone` 比例仍可用）；
`--max-speed 0.5`（裁切中心速度上限，裁切寬度/秒）、
`--highlight 起:訖[:倍率]`（高光推近，秒數以片段起點計，倍率預設
1.15，最多 2 段）、`--highlight-ramp 0.8`、
`--watermark logo.png` 或 `--watermark-text 文字`、
`--watermark-pos top-left`（預設左上，避開平台介面）、
`--watermark-opacity 0.85`、`--watermark-scale`（浮水印寬佔輸出寬
比例，預設原始尺寸）、`--fade-out 1.0`（最後淡出秒數，0 關閉）、
`--cold-white standard`（`light`/`standard`/`strong`/`off`）、
`--sample-fps 12`、`--duration 30`。

高光推近可不啟用（預設關閉）；啟用方式例如
`--highlight-push 1.1 --highlight-at 8 --highlight-duration 0.8
--highlight-easing smoothstep`。倍率限制 1.05–1.15、時長 0.6–1.2 秒；
report 會檢查推近時佔高、主體／雙手完整度與邊界。
`--neutral-white-time` 與重複使用的
`--lighting-transition-time` 記錄代表性白光與燈色切換複核點；
這些是人工複核點，尚不會自動做分段白平衡；冷白與膚色保護目前只有
合成校準結果，真舞台片仍待重測。

v0.5.0 合成 A/B 中，One Euro 的輸出中心位移量測最佳：median
14.07 px、p95 27.72 px。68 項測試全數通過；真實影片仍待重測。

v0.5.2 開頭 lookahead 合成測試在前 1.8 秒臉部入鏡率為 100%，臉部
入鏡率目標為 95%。臉部局部提亮羽化 mask 量得全畫面平均 129.09、
臉部平均 160.94、裁切像素 0%、Laplacian 清晰度 122.92。
stability-first preset 量得佔高 0.7586，並已落實加速度 clamp。
79 項測試全數通過；真實影片待客戶重測。

v0.5.1 stability-first 合成測試的臉部完整入鏡率為 100%、頭頂留白
median 8.84%，位移 median/p95 為 39.23/69.79 px。74 項測試全數
通過；真實影片待客戶重測。

關鍵幀修正：跟丟或跟錯人時，在壞掉段落的**起點和終點**各標一個
正確主體中心，程式把自動軌跡偏移過去、段內線性插值、段外 2 秒
淡回自動軌跡，自動運動形狀保留。格式（見
`examples/keyframes.example.json`）：

```json
{"keyframes": [{"time": 12.7, "cx": 0.42, "cy": 0.55},
               {"time": 15.2, "cx": 0.47, "cy": 0.53}]}
```

`time` 是**片段起點**（`--start`）起算的秒數；`cx`/`cy` 是主體中心
在**原畫面的正規化座標**（0–1），像素座標會被當錯誤拒絕。
`scale`（1.0–2.0）目前只解析與報告、**不渲染**——推近縮放只來自
`--highlight`；給了非 1 的 `scale` 會在報告出現警告，不會默默無效。

怎麼看 `report.json`：先看 `warnings`（白話問題清單）。
`subjectVisibleRatio` 是目標實際被追到的比例，太低代表裁切大多在
插值舊位置；`lostSegments` 是跟丟時段（關鍵幀就打在這裡）；
`centerOffsetMedian`/`centerOffsetP90` 是主體中心離裁切中心的水平
距離÷裁切寬（0 正中央、0.5 貼邊；目標中位數 ≤0.08、p90 ≤0.15）；
`subjectFullyInCropRatio` 是主體完整在裁切內的比例（目標 ≥95%）；
`jitterReductionPct` 是抖動下降百分比（目標 ≥60%）；
`upscaleFactor` 是裁切放大到輸出的倍率（>1.5 倍會糊）。注意指標
量的是「偵測框」——跟錯人時數字可能很好看，成品還是要自己看一遍。

實測數字（誠實版，合成與真片分開）：

- **合成片**（`tests/test_e2e_fancam.py`，已知真值）：1280×720、
  6 秒、24 fps＋音軌，主體慢速橫移（±150px、週期 12 秒）＋手抖
  （14px@3Hz＋8px@5.3Hz），預設參數。中心偏移中位數 **0.070**
  （目標 ≤0.08）、p90 **0.129**（≤0.15）、主體完整入框 **100%**、
  抖動 RMS 下降 **78.6%**（11.11→2.38px，目標 ≥60%）；輸出
  720×1280、6.000 秒、144 幀、含音軌；最後幀近黑（平均亮度
  6.5/255）；浮水印像素量到洋紅；冷白 `standard` 讓暖白背景的
  R−B 從 **+24.0 降到 −11.0**。但裁切窗只有 300×534、放大 2.40 倍，
  報告有警告、畫面會軟。歷史測量使用 `--smooth 0.45` 和舊比例 `--dead-zone 0.02`；目前死區
  起始值是解析度縮放的 `--dead-zone-px 3`，在合成移動主體上維持全身入框及至少 60% 抖動降低，
  同時保留小幅手持移動死區。
- **真片**（行人測試片，非舞台）：768×576、10 fps、無音軌、
  `--fancam --duration 30`、12 fps 取樣、共享 CPU。目標約 3.9 秒後
  跟丟且未接回，**可見率僅 38/300（12.7%）**、跟丟 26.2 秒，
  報告 warnings 明講，裁切停在最後位置。可見段內偏移中位數
  0.069、p90 0.090、完整入框 100%；抖動下降 46.4%（未達 60%，
  且基線抖動本來就小、整段多為插值，證據力弱）。裁切 284×506、
  放大 2.54 倍。總處理 **89.1 秒**（30 秒、768×576）——這**沒有**
  驗證「1080p/30 秒 ≤3 分鐘」的設計門檻，該門檻仍未實測，
  處理時間主要花在偵測。

誠實限制：

- **不承諾「完全平穩」**。裁切只能重選每一幀看哪一塊，救不了主體
  出框、運動模糊、果凍效應、旋轉（傾斜）抖動（只補平移抖動）、
  前景與舞台的視差。目標是「像雲台慢跟」，不是把人釘死正中央。
- **橫式 1080p 畫質會軟**：9:16 裁切最多 608×1080，扣邊距預設後
  約 535×950，放大到 720×1280 約 1.35 倍、到 1080×1920 約 2 倍。
  要銳利直拍請拍 4K（橫直皆可）或直式。
- **真人多人場景未驗證**：團體舞、相似服裝、快速交叉、舞台燈光、
  LED 螢幕人臉都可能跟錯/跟丟，長時間遮擋後不會自動接回——
  關鍵幀修正是預期用法，不是備案。
- 高光是人工指定秒數，尚無自動高光偵測；冷白是固定配方、不是
  自動白平衡，`strong` 刻意偏冰、可能讓膚色發青，請用自己的
  素材校準；關鍵幀 `scale` 不渲染（縮放用 `--highlight`）。

**幫忙測試**：這個模式最缺真實素材的回報。用你自己的影片試過後，
請用 issue 的「fancam test report」範本回報：原片規格、完整指令、
`report.json`、出問題的時間點。**不要上傳私人或未發布的影片**——
規格＋指令＋`report.json` 就夠；你有權分享的短片歡迎但非必要。

安裝與使用見上方英文段落。重點提醒（誠實版）：

- 目前只驗證過一般行人場景；團體舞蹈、服裝相似、快速交叉等
  真人多人場景**尚未驗證**，ID 可能互換或遺失。
- 最大弱點是追蹤存活率：驗證影片中目標只出現 13/60 個取樣幀，
  之後裁切停在最後位置插值，不會換跟別人，也還不會在長時間
  遮擋後重新接回（尚無 ReID）。
- 失敗時輸出 `{"error": ...}` 並以非 0 結束，不會假裝成功。

成品包（多段拼接、同步漸隱、封面、caption 與品質閘門）、
可批次執行的 style preset，以及真舞台片／剪映 A/B 量測格式見
[`docs/deliverable.md`](docs/deliverable.md)。目前真片 A/B 明確標示
「待真片」；未取得 Li 提供的片段前不填造量測結果。

授權：Apache-2.0，第三方歸屬見 [NOTICE](NOTICE)。
