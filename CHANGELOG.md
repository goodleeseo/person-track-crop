# Changelog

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
