---
name: Fancam test report
about: Report how fancam mode (--fancam) did on your footage — good or bad
title: "[fancam] "
labels: fancam
---

<!--
Thank you for testing fancam mode. Specs + command + report.json are
enough to act on.

Please do NOT upload private or unreleased footage. A short clip you
have the rights to share is welcome but never required — timestamps
and report.json usually tell the story.
-->

## Source footage

- Resolution / orientation (e.g. 1920x1080 landscape, 1080x1920 portrait):
- Frame rate (fps):
- Clip length you processed (and `--start` if not 0):
- Audio track: yes / no
- Scene: how many people, subject size in frame (rough % of height),
  camera movement (handheld shake / panning / tripod), lighting
  (stage lights, LED screen, daylight...):

## Command

The full command you ran, exactly as run:

```bash
python -m person_track_crop --video ... --out-dir out/ --fancam ...
```

- Version (`python -c "import person_track_crop; print(person_track_crop.__version__)"`):
- OS / Python version / ffmpeg version:

## report.json

Paste the full contents of `<out-dir>/report.json`:

```json
{
}
```

## What happened

- Problem timestamps (seconds from clip start, e.g. "12.7s tracker
  swaps to the person on the left", "throughout: crop lags behind"):
- Expected vs actual:
  - Expected:
  - Actual:
- Did keyframe correction (`--keyframes`) fix it? If you tried,
  paste the keyframe file:
- Anything else (watermark position, cold-white too strong/weak,
  highlight timing, processing time and your CPU):
