# EXP-0158 · Compare native SDSS PSFs with Rosse’s optical forward model

Use the two admitted DEV SDSS DR17 field calibrations from [EXP-0151](../EXP-0151/README.md). Compare their signed, unit-sum, native 51 × 51 g/r/i kernels at each target location with the corresponding Rosse forward-model response. Keep the negative empirical wings. Use the preserved detector-axis alignment and no fitted translation. Apply the production area integration onto the native pixel scale after building the optical kernel on one-, two- or four-times finer grids. The published metric is the absolute sampled difference summed inside a circular 2.38″ aperture, with both full 51 × 51 kernels normalized to unit sum. Record how much simulated flux falls inside the footprint before normalization.

The isolated comparison reruns the previously archived [EXP-0047 centred rebinning patch](../EXP-0047/centred-rebin.patch). It separates rebinning from alternatives in the input width. Three input widths are the stock registry value, the released field QA width and the geometric mean of the two sampled model-axis widths at the exact target. The last width is estimated from the comparison kernel itself. Its result is a diagnostic sensitivity check rather than independent calibration.

With stock registry widths at the native input scale, the added centred integration reduces core L1 from 0.488–0.651 to 0.215–0.348 across bands and fields. The [r-band comparison](native-r-kernels.jpg) shows the stock optical centre shifted down and left, and aligned after centred integration. At the two-times finer grid, lower core error persists in five of six band-field comparisons. At four-times finer sampling, four of six improve and two worsen. The held change reduces the spread across sampling scales. Supplying measured local width to the centred native kernel yields 0.084–0.170 core L1. The remaining shape discrepancy includes the signed empirical wings and a simulation with one scalar seeing width. This archive has only two fields and no held-apart calibration-star population.

This experiment provides the independent ground-survey field diagnostic needed to interpret the EXP-0047 candidate. It leaves the frozen 0.35″ cardinal witness unresolved, since the 0.396″ native samples do not resolve it and the historical assertion mixes a different band and pupil. Keep the optical candidate isolated under the existing evaluation gates. The same targeted optical and forward-model suite gives 15 passes and the one pre-existing cardinal failure on both builds. The failing sample values agree exactly. No survey-forward or production change was promoted.

## Replay

Use the unchanged project Python environment and the checksum-verified EXP-0151 package, with `local-raw/reconstructed_psfs.npz` staged. Verify `source-sha256.txt` from the Rosse worktree. Copy `forward_model.py` into a scratch tree and apply the archived EXP-0047 patch. Run the scripts below from the scratch experiment directory with the Rosse worktree on `PYTHONPATH`.

```sh
python compare.py EXP0151_DIR - stock-kernels.npz > report.json
python compare.py EXP0151_DIR PATCHED_FORWARD_PY centered-kernels.npz > centred-report.json
MPLBACKEND=Agg python figure.py
```

The input and derived arrays remain local under the documented dataset archives. Their source and observation hashes appear in the corresponding reports.
