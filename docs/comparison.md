# Center vs. tracked crop over 10 seconds

At 1, 5 and 9 seconds (left to right), the fixed center crop keeps the
photographer's face in view only in the middle column. The tracked crop
keeps it in view in all three. **Top row** fixed center, **bottom row**
tracked. Both use a 324 × 576 window.

![Fixed crop loses the photographer at both ends of the pan. Tracking follows the photographer across all three frames.](comparison.png)

| Crop | Head reference inside window | Mean horizontal distance from crop center |
|---|---:|---:|
| Fixed | 32/60 samples | 158.4 px |
| Tracked | 60/60 samples | 38.2 px |

This is a controlled translation of a still photo. It tests horizontal
framing only. It cannot predict performance with walking, occlusion or
crossing people. The input is [Lav Varshney's CC0 photograph](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera)
scaled to 400 × 400 and moved right at 60 px/s on a 1024 × 576 canvas.
The silent output had 240 frames at 24 fps. ByteTrack reported the
target in 59/60 samples. The crop path fills missing positions.

The head reference is a manually chosen point 130 px from the left
of the scaled photo. We compare its planned x coordinate against the
6 Hz crop path in source pixels, before render rounding and path
simplification. This measures framing of one point, not full-body
visibility or detector accuracy.

## Reproduce

After [installation](../README.md#install), run from the repository root
in a fresh checkout. The tap selects the photographer. Omitting it in
our run selected an unconfirmed detection and the command failed.

```sh
curl -fLsS https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/camera.png -o camera.png
echo 'b0793d2adda0fa6ae899c03989482bff9a42d3d5690fc7e3648f2795d730c23a  camera.png' | sha256sum -c -
ffmpeg -v error -f lavfi -i color=c=0x243447:s=1024x576:r=24:d=10 -i camera.png \
  -filter_complex "[1]scale=400:400[p];[0][p]overlay=x='16+60*t':y=88" -c:v libx264 -pix_fmt yuv420p camera.mp4
python -m person_track_crop --video camera.mp4 --tap-x 0.16 --tap-y 0.50 --out-dir cam-out
ffprobe -v error -show_entries stream=width,height,duration,nb_frames cam-out/output.mp4
ffmpeg -v error -i camera.mp4 -i cam-out/output.mp4 \
  -filter_complex "[0:v]crop=324:576:350:0[a];[a][1:v]vstack,select='eq(n,24)+eq(n,120)+eq(n,216)',scale=243:864,tile=3x1:padding=5:color=white" \
  -frames:v 1 comparison.png
python - <<'PY'
import json
p = json.load(open('cam-out/result.json'))['cropPath']
assert len(p) == 60
for mode in ('center', 'tracked'):
    errors = [abs((512 if mode == 'center' else 1024*s['cx']) - (146+10*i))
              for i, s in enumerate(p)]
    print(mode, sum(e < 162 for e in errors), round(sum(errors)/len(errors), 1))
PY
```
