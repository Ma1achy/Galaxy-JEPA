# EXP-0140 · Conditional deep-field line evaluation

The deep-field fragment shader computes a three-band spectral coefficient for H II emission even where the local emission coefficient is zero. The isolated candidate uses an explicit branch to skip this calculation on those samples. Its pinned stock renderer is `8142fd0`. No other code changed. Candidate and stock were compared against the [EXP-0137 paired harness](../EXP-0137/README.md) at 1440 × 900 using the same Chrome WebGPU adapter and frozen stock controls.

Both stock pages agreed at all eight fixtures in the native raster, full linear scene and BGRA8 display. The candidate orbit matched the native raster and display exactly. The linear scene changed from `8071ccce91d5734d8356528e0cc1d9223c3bee07dc7f574ad8f99dafe83c4bf6` to `3a12af43681688168b35ed046f4ed19e2efd807cc10176c0a3a29e768fe528bb`. The runner stopped before candidate timing. The candidate build passed. The cause and size of the numerical changes are unresolved. The related [D2 experiment](../EXP-0139/README.md) also changed linear output while retaining the display digest. No shader variant was promoted, no candidate speedup was measured and no HOLDOUT was accessed.

## Replay

Use the stock, reference inputs and paired scripts from EXP-0137. In place of its stellar-shell patch, copy `stage.py` into the scratch root and run it once. Build both apps. Run `bash run-paired.sh 5336 5337`. The saved `paired.json` records the stock controls and first candidate orbit; the exact gate ends the replay there on the tested environment.
