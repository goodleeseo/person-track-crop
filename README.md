# person-track-crop

Follow one person in a landscape video and render a 9:16 vertical clip
that keeps them in frame — the kind of auto-reframing you need when
turning a wide shot into a Short / Reel / TikTok.

After [installation](#install), run this on your landscape footage.

```bash
python -m person_track_crop --video input.mp4 --out-dir out/
```

[Compare center and tracked crops](docs/comparison.md) · [Troubleshooting](TROUBLESHOOTING.md) · [Report a problem](https://github.com/goodleeseo/person-track-crop/issues) · [Contribute](CONTRIBUTING.md)

Capture a wide shot or trim it with [FFmpeg](https://ffmpeg.org/). Send `out/output.mp4` to [silence-cut-tool](https://github.com/goodleeseo/silence-cut-tool) and then [speech-to-subtitle](https://github.com/goodleeseo/speech-to-subtitle).

Pipeline: **YOLOX-S** (ONNX, CPU) person detection sampled at 6 fps →
**ByteTrack** multi-object tracking → smoothed 9:16 crop path
(EMA + gap interpolation) → **ffmpeg** H.264 render with original audio.

No GPU, no cloud, no API keys. Everything runs locally.

> 繁體中文說明在下方 [中文說明](#中文說明)。

## Status

Early (v0.2.0). Verified end-to-end on a pedestrian test clip
(10 s, 3 people in the reference frame, output 324×576). v0.2.0 is a
CPU performance release: ONNX thread tuning, sequential frame
sampling, and a single-process ffmpeg crop render took the same clip
from 26.3 s to 13.5 s end-to-end on a shared CPU, with the same
target track and identical reference-frame detections. See
[CHANGELOG](CHANGELOG.md). Real multi-person scenes — group dance,
similar outfits, fast crossings — are **not yet validated**. See
[Known limitations](#known-limitations) before relying on it.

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
python tests/test_smoke.py   # no model or video needed
```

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

安裝與使用見上方英文段落。重點提醒（誠實版）：

- 目前只驗證過一般行人場景；團體舞蹈、服裝相似、快速交叉等
  真人多人場景**尚未驗證**，ID 可能互換或遺失。
- 最大弱點是追蹤存活率：驗證影片中目標只出現 13/60 個取樣幀，
  之後裁切停在最後位置插值，不會換跟別人，也還不會在長時間
  遮擋後重新接回（尚無 ReID）。
- 失敗時輸出 `{"error": ...}` 並以非 0 結束，不會假裝成功。

授權：Apache-2.0，第三方歸屬見 [NOTICE](NOTICE)。
