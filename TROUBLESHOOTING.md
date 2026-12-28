# Troubleshooting person-track-crop

Run these commands at the repository root in the virtual environment
from [Install](README.md#install). Examples use a POSIX shell.

## Missing cv2 or a shared library

`cv2` comes from an OpenCV wheel. Check which Python runs the command.

```sh
python -c 'import sys; print(sys.executable)'
python -m pip install -r requirements.txt
python -m pip check
python -m pip list | grep -i opencv
python -c 'import cv2; print(cv2.__version__, cv2.__file__)'
python tests/test_smoke.py
```

If the interpreter is outside the environment, activate it again.
If multiple OpenCV distributions are listed, they share the same
namespace. A clean install can also pull in both opencv-python and
opencv-python-headless through dependencies. Record the resolved
versions. For a missing shared library such as libGL.so.1, check the
named system dependency in your OS package manager. The smoke test
does not require a model or video.

## Missing or corrupt YOLOX-S model

The default path is relative to the working directory. Check a local
copy before downloading again. The script requires curl and sha256sum
and can overwrite an existing file even when verification fails.
Back up any working copy first.

```sh
sh scripts/download_model.sh
echo 'c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063  models/yolox_s.onnx' | sha256sum -c -
```

On a checksum failure, stop. Check for an HTML response, proxy error
or incomplete transfer. Restore a verified copy or retry the download.
On macOS, compare `shasum -a 256 models/yolox_s.onnx` with the digest
above if sha256sum is unavailable. Pass an absolute path with
`--model /path/to/yolox_s.onnx` to override `PERSON_TRACK_CROP_MODEL`.

## Rendering fails or the crop stops moving

```sh
ffmpeg -hide_banner -encoders | grep libx264
ffprobe -v error -show_streams input.mp4
out=$(mktemp -d)
python -m person_track_crop --video input.mp4 --out-dir "$out" >"$out/stdout.json" 2>"$out/stderr.log"
echo "$?"
cat "$out/stdout.json"
```

- Check that ffmpeg with libx264 and ffprobe are both on PATH. If
  ffprobe fails, check the input path and whether the file decodes.
- If stdout is empty, inspect stderr for import errors, argument errors
  or an unwritable output directory. Use a fresh directory for each run.
- If no person is detected or confirmed, move `--start` to a point
  where the subject is clear for the first two seconds. Set both
  `--tap-x` and `--tap-y` in [0, 1] to select among visible people.
- A zero exit code means processing completed. Check `engineNote` in
  result.json for target visibility. A low sample count can produce a
  stationary crop during occlusion. Try a shorter range and report
  the first failure time using [these steps](CONTRIBUTING.md).
