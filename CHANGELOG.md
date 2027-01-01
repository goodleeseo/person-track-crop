# Changelog

## v0.5.2 — 2027-01-01

Anchored the opening crop with lookahead and improved face-local
brightness while keeping stability limits explicit.

- Opening lookahead kept the face in frame for 100% of the synthetic
  0–1.8 s window; the face-in-frame target is 95%.
- Added a feathered face-local brighten mask. Synthetic measurements:
  frame mean 129.09, face mean 160.94, 0% clipped pixels, and Laplacian
  sharpness 122.92.
- The `stability-first` preset measured 0.7586 subject-height occupancy;
  the acceleration clamp is implemented.
- All 79 tests pass. Real-footage retesting remains pending with the
  customer.

### 開頭錨定、臉部提亮與穩定性

- 開頭 lookahead 錨定裁切；合成片前 0–1.8 秒臉部入鏡率為 100%，
  臉部入鏡率目標為 95%。
- 新增臉部局部提亮羽化 mask。合成量測：全畫面平均 129.09、臉部
  平均 160.94、裁切像素 0%、Laplacian 清晰度 122.92。
- `stability-first` preset 量得佔高 0.7586；加速度 clamp 已落實。
- 79 項測試全數通過；真實影片仍待客戶重測。

## v0.5.1 — 2027-01-01

Improved head-anchored framing and stability-first quality checks.

- Anchored the crop's upper edge to the head-top margin, keeping the
  subject's headroom consistent.
- Added face-in-frame ratio and headroom to the quality gate.
- Added the `stability-first` preset: 10% crop-margin reserve, 8-frame Gaussian
  smoothing, 12 px/frame speed and 3 px/frame² acceleration limits,
  with 0.73–0.80 subject-height occupancy.
- Added `--anchor-lock` for face/head anchoring.
- Fixed a `NoneType.__format__` failure that could exit with code 1.
- Synthetic run: 100% face containment, 8.84% median headroom, and
  39.23/69.79 px median/p95 displacement.
- All 74 tests pass. Real-footage retesting remains pending with the
  customer.

### 頭部錨定與穩定優先裁切

- 裁切上緣錨定頭頂留白，讓頭部上方空間保持穩定。
- 將臉部完整入鏡率與頭頂留白納入品質閘門。
- 新增 `stability-first` preset：10% 裁切邊距預留、Gaussian 8 幀平滑、
  速度上限 12 px/幀、加速度上限 3 px/幀²，主體佔高 0.73–0.80。
- 新增 `--anchor-lock`，鎖定臉部／頭部錨點。
- 修正 `NoneType.__format__` 錯誤，避免以 exit 1 結束。
- 合成測試：臉部完整入鏡率 100%、頭頂留白 median 8.84%、
  位移 median/p95 為 39.23/69.79 px。
- 74 項測試全數通過；真實影片待客戶重測。

## v0.5.0 — 2027-01-01

Completed the Issue #5 developer tutorial with configurable tracking
smoothing, displacement measurements, a group-landscape layout, and
calibration review options.

- Added moving-average, Savitzky–Golay, and One Euro smoothing choices
  with dead-zone controls, plus output-centre displacement median/p95
  measurements.
- Added the 1920×840 group-landscape layout; highlight push-in is
  optional and off by default.
- Added cold-white calibration review points for neutral-white frames
  and lighting transitions.
- Synthetic One Euro centre displacement measured best: median
  14.07 px and p95 27.72 px.
- All 68 tests pass. Real-footage retesting remains pending.

### 開發者教學與測試

- 依 Issue #5 補齊開發者教學：平滑方法可選 moving-average、
  Savitzky–Golay 與 One Euro，並提供死區設定及輸出中心位移
  median/p95 量測。
- 新增 1920×840 團體橫式版型；高光推近可選，預設關閉。
- 新增冷白校準複核點，可記錄中性白參考畫格與燈色切換時間。
- 合成量測以 One Euro 中心位移最佳：median 14.07 px、
  p95 27.72 px。
- 68 項測試全數通過；真實影片仍待重測。

## v0.4.2 — 2027-01-01

Measured face-aware brightness calibration and render quality reporting.

- Added YuNet face measurements to brightness and sharpness quality checks.
- Calibrated brightness in one pass to frame mean 131 and face mean 161,
  with less than 1% clipped pixels while preserving shadow detail.
- Added adjustable unsharp-mask clarity and independent effect switches.
- Quality gates now report measurements, thresholds, and explicit failure
  reasons. Duration semantics are consistent, with render and source
  timelines compared in the report.
- Synthetic calibration: frame mean 119.37 → 130.67, face mean
  140.94 → 160.69, and Laplacian sharpness 49.23 → 249.33.
- All 58 tests pass. Real-footage retest is still pending.

### 測試與修正重點

- 使用 YuNet 量測臉部亮度與清晰度，納入品質檢查。
- 單次亮度校準目標為全畫面平均 131、臉部平均 161；裁切像素低於
  1%，並保留黑位細節。
- 新增可調 unsharp 清晰度及彼此獨立的效果開關。
- 品質閘門回報實測值、門檻與明確失敗原因；統一 duration 定義，
  並在報告中對照輸出與來源時間軸。
- 合成校準結果：全畫面平均亮度 119.37 → 130.67、臉部平均亮度
  140.94 → 160.69、Laplacian 清晰度 49.23 → 249.33。
- 58 項測試全數通過；真實影片仍待重測。

## v0.4.1 — 2027-01-01

Fixes for Issue #5 and release hardening.

- Fixed FFmpeg 9.1 crop expressions and normalized `--start` timestamps.
- Excluded the title frame from cover selection and enabled `faststart`.
- Documented brightness calibration parameters and quality thresholds.
- All 55 tests pass.

### 測試與修正重點

- 修正 Issue #5：相容 FFmpeg 9.1 crop 表達式，並正規化 `--start` 時間。
- 封面選幀排除標題幀，輸出啟用 `faststart`。
- 文件補充亮度校準參數與品質門檻。
- 55 項測試全數通過。

## v0.4.0 — 2027-01-01

Production delivery release for fancam stage workflows.

- **Four-piece delivery package**: vertical package assembly with
  segment crossfades, cover/caption/report output, batch style
  presets, and a real-footage A/B measurement template.
- **Lost-track cut recovery**: appearance-based identity recovery
  links reacquired subjects across lost segments and reports
  recovery attempts/successes.
- **Two-pass stabilization with clear calibration**: vidstab
  stabilization is enabled as a fancam quality step with a synthetic
  calibration record and per-run status; quality filters are applied
  consistently to the delivery render path.
- **Composition and quality contract**: stage-vertical preset,
  report quality gates for occupancy, face brightness/sharpness,
  lost-target ratio, and explicit pass/fail/incomplete status.
- **Honest limitations**: real stage cold-white calibration and
  Jianying A/B exports remain unvalidated; composite verification
  metrics are not claimed until real footage and annotations exist.

### 測試與交付重點

- 成品包四件：多段交叉淡出直式成品、封面、字幕、報告；批次
  stage-vertical preset 與真片 A/B 模板。
- 跟丟段落可用外觀特徵嘗試身份接回，並在報告中記錄嘗試／成功。
- 兩遍防抖採用 vidstab，合成仍保留可重現的合成校準；畫面品質濾鏡
  與交付路徑一致。
- 構圖規格涵蓋主體佔比、目標亮度／清晰度、跟丟比例及品質閘門，
  缺測資料不猜測、不偽裝為通過。
- 誠實限制：真舞台冷白校準與剪映 A/B 尚待真片與實際匯出；
  合成驗證數字僅來自合成/合成素材，不代表真片效果。

## v0.3.0 — 2026-12-31

Fancam mode release. New `--fancam` preset on the same pipeline
(YOLOX-S ONNX + ByteTrack + ffmpeg); base mode behaviour unchanged.

- **Stabilised crop trajectory** (`fancam.py`): zero-phase
  (forward+backward EMA) smoothing plus a virtual gimbal — dead
  zone, crop-centre speed limit (default 0.5 crop widths/s), and a
  margin reserve (default 0.12) that shrinks the crop window to
  leave shake-compensation room. Defaults: 30 s clip, 720x1280,
  12 fps detection sampling.
- **Manual keyframe correction** (`--keyframes`): mark the correct
  subject centre (normalised 0-1 source coordinates, seconds from
  clip start) at the start/end of a lost or wrong-person segment;
  the automatic trajectory is offset there and fades back over 2 s.
  Keyframe `scale` is parsed/reported but not rendered — zoom comes
  only from `--highlight` (a warning is emitted, never a silent
  no-op). Example: `examples/keyframes.example.json`.
- **Effects in one encode** (`effects.py`): cold-white grade
  (`light`/`standard`/`strong`/`off`, fixed recipes, no auto white
  balance), PNG or text watermark (default top-left safe zone),
  1-2 highlight push-in segments (`--highlight START:END[:ZOOM]`,
  smoothstep ramp), and synchronised video/audio fade-out
  (default 1 s). If effects are unavailable the render falls back
  to crop+scale and the report says so.
- **Honest report** (`<out-dir>/report.json`, also embedded in
  `result.json`): subject visibility ratio, lost segments, centre
  offset median/p90, fully-in-crop ratio, jitter RMS before/after
  and reduction %, max crop speed, crop size/upscale factor, and
  plain-language warnings when design targets are missed
  (offset median <= 0.08, p90 <= 0.15, jitter reduction >= 60%).

Measured (see README for full context; synthetic and real footage
kept separate):

- Synthetic end-to-end (`tests/test_e2e_fancam.py`, 1280x720 6 s
  traverse + hand shake, known ground truth): offset median 0.070,
  p90 0.129, fully-in-crop 100%, jitter RMS 11.11 -> 2.38 px
  (-78.6%); output 720x1280, 6.000 s, audio present, last frame
  near-black (mean 6.5/255), watermark pixels verified, cold-white
  `standard` moved warm-white background R-B from +24.0 to -11.0.
  Faster traverse (2x) misses the offset targets at default
  smoothing (0.112 / 0.172) — documented trade-off, not hidden.
- Real pedestrian clip (768x576, 10 fps, no audio, 30 s fancam):
  target lost after ~3.9 s and never re-acquired, visible
  38/300 samples (12.7%), jitter reduction 46.4% (below target,
  weak baseline), processing 89.1 s on a shared CPU. The
  1080p/30 s <= 3 min design target remains unmeasured. Real
  multi-person/dance accuracy is still not validated.

Also: fancam test-report issue template
(`.github/ISSUE_TEMPLATE/fancam-test-report.md`) — source specs,
full command and `report.json`, no private footage needed.

## v0.2.0 — 2026-12-21

CPU performance release. Same pipeline (YOLOX-S ONNX + ByteTrack +
ffmpeg), no model or threshold changes.

- **ONNX thread tuning**: intra-op threads now default to half the
  visible cores (capped at 4) instead of ONNX Runtime's default.
  On a CPU-quota-limited machine (1.5 CPU quota, 4 visible cores)
  the default oversubscribes: measured 299 ms/frame at default,
  310 ms at 4 threads, **195 ms at 2 threads**. Override with
  `PERSON_TRACK_CROP_THREADS`.
- **Sequential sampling**: frames are sampled by walking the stream
  once with `grab()`/`retrieve()` (only sampled frames are decoded)
  instead of seeking per sample, which forced repeated keyframe
  re-decodes (~3x slower sampling decode, and seek landing error
  hurt track continuity). Sample timestamps are now the actual
  frame times.
- **Single-process ffmpeg render**: the crop path becomes a
  piecewise-linear `crop` x expression, so ffmpeg does
  decode + crop + encode in one process instead of Python decoding
  every frame and piping raw BGR. The Python pipe remains as an
  automatic fallback if the expression render fails.

Measured on the same pedestrian test clip (10 s, 768x576, 6 fps
sampling, shared CPU): end-to-end **26.3 s -> 13.5 s** (~1.9x),
same target track id, reference-frame detections identical, target
visible in 34/60 sampled frames (was 23/60 with seek sampling).
Output verified: 324x576, 100 frames, 10.0 s, crop position matches
the computed path.

## v0.1.0 — 2026-12-20

Initial release: YOLOX-S person detection at 6 fps sampling,
ByteTrack tracking, EMA-smoothed 9:16 crop path with gap
interpolation, ffmpeg H.264 render with original audio, JSON result
contract with honest error reporting.
