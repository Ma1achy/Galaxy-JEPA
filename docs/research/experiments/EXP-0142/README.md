# EXP-0142 · Deep-field numerical differences in linear output

A quiet fixed-camera diagnostic measured raw output after the first failures in [EXP-0139](../EXP-0139/README.md) and [EXP-0140](../EXP-0140/README.md). At the archived full-feature HST orbit pose, a clean `8142fd0` stock page and an independently loaded stock page matched the archived raster, full linear scene and display arrays. Run the same capture with deep field disabled and with all sky disabled. Both stock pages matched their archived digests in both controls. The readback records 1440 × 900, three-band planar float32 after composition and the hashes from the normal display pass.

| Isolated candidate | Changed image pixels | Changed channel samples | Max. absolute linear difference | L1 difference relative to removed deep-field signal |
| --- | ---: | ---: | ---: | ---: |
| Conditional line evaluation | 4,313 | 4,856 | 1.86 × 10⁻⁹ | 1.32 × 10⁻⁸ |
| D2 hit reuse atop exact stellar guard | 531 | 1,097 | 3.73 × 10⁻⁹ | 1.94 × 10⁻⁸ |

The candidates reproduced their earlier linear hashes and matched raster and display for each fixture. Both candidates fully matched stock with deep field disabled, including the all-sky-off control. All changed pixels in the full-feature case had a nonzero stock deep-field contribution in at least one band, measured by subtracting the deep-field-off scene. The maximum absolute changes are small on this workload, while near-zero positive values may be separated by many float32 steps. Full quantitative details and signs are in `summary.json`. These single-pose results isolate the composited deep-field contribution. They do not identify the precise source of drift or measure temporal, cross-instrument or cross-adapter behavior. The exact gate and both earlier dispositions stand. No timing, shader promotion or HOLDOUT use occurred.

## Replay

Prepare the three scratch web trees using the linked experiments. Use clean EXP-0140 stock as `stock`, its candidate as `skip-line`, and the EXP-0139 candidate as `reuse-hit`. Place `capture.mjs`, `run.sh` and `analyse.py` next to those trees. Copy the pinned EXP-0130 orbit audit and EXP-0135 sky components as named in [EXP-0137](../EXP-0137/README.md). Build the previews and run `bash run.sh`, then `python3 analyse.py` with NumPy. The raw captures remain in the ignored `iteration16_takeover/deep_field_linear_drift` dataset directory. Their source and array digests are preserved in `captures.json`. Keep absolute and bit-level differences separate when comparing different dynamic ranges.
