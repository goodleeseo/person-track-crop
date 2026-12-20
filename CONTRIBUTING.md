# Contributing

Issues and pull requests are welcome — especially:

- Test clips / failure reports from real multi-person scenes
  (group dance, sports, crowds), with the `result.json` attached.
- Lost-track re-acquisition or ReID improvements.
- Documentation fixes and translations.

Please run `python tests/test_smoke.py` before submitting, and keep
the honest-failure contract: errors must surface as
`{"error": ...}` with a non-zero exit code, never as fake success.
