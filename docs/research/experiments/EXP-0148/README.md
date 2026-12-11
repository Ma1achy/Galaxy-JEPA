# EXP-0148 · Signed H II contributions across F814W and F657N

Use the same three DEV spiral seeds, orthographic pose, 0.305″ per pixel and signed H II direct-versus-other raster selector from [EXP-0147](../EXP-0147/README.md). Carry the H II-local scattered term in the complement. The only change from F814W is the registered triplet of WFC3 F657N band IDs with 0.6567 μm effective wavelength. This is a synthetic bandpass diagnostic. Its line and continuum contributions remain mixed.

Every F657N candidate full channel is byte-identical to the matched same-band stock raster. All signed partitions close with relative L1 error below 10⁻⁷. Direct H II accounts for 2.01–2.12% of the full-frame absolute F814W equivalent in these scenes and 25.98–27.64% in F657N. Negative H II contributions amount to 1.02–1.42% of the corresponding positive direct H II sum in F814W and 1.03–1.40% in F657N. The negative direct-term masks have 97.0–98.1% intersection over union between bands. Full signed F814W has 0–6 negative pixels per frame. Full signed F657N has 1,372–3,043.

The [crop comparison](signed-pair.jpg) shows matching negative pockets interspersed with positive emission at the same sky coordinates. Each crop is selected around the most negative F657N pixel of that seed and scaled independently. Use `summary.json` for full-image magnitudes and overlap. Prior selected-ray work traces negative emissivity to microdetail extrapolation. The current experiment confirms its broad overlap at one fixed view across two different spectral responses, while stellar continuum can mask its sign in total F814W. [Earlier H II source attribution](../EXP-0120.md)

Treat radiative positivity and H II spectral budgets separately from the continuum ridge-placement question. No alteration to material response, transport, optics or production paths was tested. The observed Paα structures motivate independent near-IR calibration before using this synthetic comparison to assert physical line budgets. [Matched optical trough comparison](../EXP-0141/README.md)

## Replay

Use separate scratch output directories with the verified EXP-0147 control and H II-selector web trees. Copy `runner.mjs` and `run.sh` and run `bash run.sh`. Run `python analyse.py /path/to/exp0147-captures` and `MPLBACKEND=Agg python figure.py /path/to/exp0147-captures` with NumPy and Matplotlib. Raw F657N arrays remain in the ignored `iteration16_takeover/signed_f657n_hii_contribution` archive. The capture manifest identifies their hashes.
