# Contributing

Issues and pull requests are welcome — especially:

- Test clips / failure reports from real multi-person scenes
  (group dance, sports, crowds), with the `result.json` attached.
- Lost-track re-acquisition or ReID improvements.
- Documentation fixes and translations.

Please run `python tests/test_smoke.py` before submitting, and keep
the honest-failure contract: errors must surface as
`{"error": ...}` with a non-zero exit code, never as fake success.

## Reproduce a problem

From a fresh checkout, follow [Install](README.md#install) and check
[troubleshooting](TROUBLESHOOTING.md). Search open and closed issues
before filing. Include the commit, OS, Python and ffmpeg versions, the
shortest command that triggers the failure, exit code, expected output
and what you observed. Separate stdout from stderr.

For tracking reports, include the time range, tap coordinates if used,
and the timestamp where tracking first breaks. Redact private paths
from JSON and logs. Only share footage you have permission to publish.
A synthetic example or a text description is welcome.

## Submit a focused fix

Work on a branch in your fork. Add a regression test that fails before
your fix and passes after it. Run the smoke test above and include the
exact commands and results in your pull request. For rendering changes,
check dimensions, audio when present and target visibility on a short
licensed clip. Keep generated videos, weights and virtual environments
out of the commit. Credit contributors and disclose automated assistance.
