# EXP-0159 · Width calibration transferred between two SDSS fields

Use the [EXP-0158](../EXP-0158/README.md) centred area integration candidate at the native 0.396″ sampling. For each g/r/i band, fit one ratio in the other field only. Divide its measured centre geometric axis FWHM by its pipeline QA width, then multiply the held field's independent QA width by that ratio. Compare the resulting signed core distance to a constant registry width and to the held field QA value used directly. The held field reference uses the six separate detector locations already reconstructed in [EXP-0151](../EXP-0151/README.md). Neither fit uses the shape or sampled width at a test location. Compare with the per-location measured-width oracle as a sensitivity control.

| Held field run | Registry-width median core L1 | Direct QA-width median | Other-field calibrated width median | Per-location width oracle median |
|---|---:|---:|---:|---:|
| 3818 | 0.223 | 0.170 | 0.105 | 0.106 |
| 5080 | 0.305 | 0.218 | 0.126 | 0.094 |

Each held comparison has 18 correlated position and passband cases. The other-field scale improves the core distance against both fixed-width controls in every measured case. The worst errors remain 0.119 and 0.239 in the two held fields. A measured local FWHM alone does not determine response shape, so the oracle can also have higher signed core distance at some positions. The signed estimated outer wings are retained in the full-stamp normalization.

The two fields share one survey pipeline. Their six locations and three filters per field are not independent calibration fields. This is evidence to continue checking how QA widths map to actual sampled optics. It does not justify a universal scale factor, a frozen metric change or production promotion. No new observation pixels or HOLDOUT data were accessed.

## Replay

Copy `held_profiles.py` alongside [EXP-0158 compare.py](../EXP-0158/compare.py). Use that experiment's pinned Rosse source, [centred integration patch](../EXP-0047/centred-rebin.patch) and exact EXP-0151 signed-kernel archive. Run `python held_profiles.py EXP0151_DIR PATCHED_FORWARD_PY > held-profiles.json` with the Rosse worktree on `PYTHONPATH`.
