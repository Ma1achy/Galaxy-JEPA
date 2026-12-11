# EXP-0120 · Selected-ray attribution of negative H II emission

Private diagnostic against the clean d631bc2 source used by EXP-0118. It uses fixed seed 628, donor 3418, 5× and 48× literal orthographic views, and two unique bands, F657N and F814W. The 24 traced pixels were selected in EXP-0118 for their unusually large split residuals. They cannot estimate the scene-wide fraction of negative H II samples.

The tracked textured H II function extrapolates `mix(1, struct_env * wisp_mult, detail)` for detail above one. At the witnessed packed detail 1.3203125, products below 0.242603550295858 produce negative emissivity. Exactly at that threshold the analytical blend is zero. Archived source fluxes are positive in both bands. The selected-ray trace accumulates negative F657N direct terms after transmittance and self-attenuation where applicable. It records the strongest negative source ID, then reads that source's packed and projected records. It writes diagnostic quantities into two metadata lanes during the selected-ray capture. Published scene-linear RGB bytes and raw transmission XYZ remain identical to the uninstrumented capture.

The convex intervention changes the upper limit of the final emission blend weight from 1.35 to 1.0. The negative-only intervention applies `max(emit_mult, 0)` after the unchanged blend. Both are diagnostic and leave the H II opacity term, stratification, culling, sorting and in-scatter calculation untouched. Optical depth, transmission and overdraw were verified bit-exact at traced rays in all five modes for both interventions. Far, disabled, attribution and restored RGB comparisons remain exact. The floor-probe GPU run also reproduced all ten prior convex hashes.

Nine of twelve family-off F657N totals were negative at 5× and all twelve at 48×. All 24 rays contained negative direct H II terms. Six strongest source IDs showed H II archetype 2, packed detail 1.3203125 and positive projected flux at the readback slots. Both interventions yielded positive totals on all traced rays. The attribution counts 89/129 and 365/792 negative H II ray interactions at 5× and 48×. The negative-only diagnostic floors such interactions to exact zero. The spatial coherence and consequences of those zero-emissivity regions were not evaluated on independent optical or narrowband observations.

| Nominal native F657N | 5× convex | 5× floor | 48× convex | 48× floor |
| --- | ---: | ---: | ---: | ---: |
| Pixels changed | 382,864 | 285,435 | 1,638,400 | 1,638,398 |
| Changed outside the measured donor margin | 368,405 | 271,363 | 377,389 | 377,388 |
| Pixel flux decreased | 41,604 | 0 | 214,226 | 0 |
| Zero pixels changed to positive | 8,340 | 8,340 | 25,938 | 25,938 |
| Relative integrated flux change | +11.360% | +4.895% | +25.216% | +11.671% |

“Outside the measured donor margin” uses exact equality of the stock and family-off published values at that pixel in that band. It does not imply that the donor's intrinsic volume is absent there. The floor preserves each pre-positive source term, while the changed summed observations still require independent photometric calibration. The non-textured H II emission path also has an extrapolating blend and was outside these camera-mode tests. There are no saved candidate images in this archive. The runner reduced the full rasters to pixel counts and integrated differences. It retained the selected native samples and the full rendered RGB hashes. [Measured readbacks and pixel changes](hii-readback-and-change.jpg)

Treat the floor as a bounded repair hypothesis. A production decision requires cross-mode CPU and GPU sign and flux checks, isolated H II photometry and morphology against native narrowband and resolved observation references, continuous LOD behavior, throughput and memory measurements, preserved baseline fixtures and frozen acceptance gates.

## Reproduction

Copy the complete EXP-0118 trace probe into `probe/`, with its original site and installed Node dependencies. Put the EXP-0118 reference, trace manifest and pixel lists alongside these scripts. Keep the separate clean source tree pinned to the source identifiers in that experiment. Run the source witness before adding the floor extension so the second run can compare convex hashes directly.

```sh
python3 stage-attribution.py
cp runner-convex.mjs runner.mjs
bash run-attribution.sh 5321
cp attribution.json convex-attribution.json
python3 extend-floor.py
cp runner-floor.mjs runner.mjs
bash run-attribution.sh 5321
```

Both runs use Chrome WebGPU with ANGLE Metal. The follow-up harness elapsed 27.72 seconds from Vite's ready log timestamp to the saved report, including browser startup, capture, readback and comparison. The first-run start timestamp was not retained. Neither run measures production rendering cost. `convex-attribution.json` stores the first capture. `floor-attribution.json` includes the independent repeated convex results, floor results and per-ray component counts. The exact archived controls abort if the new raster shader changes native RGB in disabled or provenance-only mode. The replay regenerates the full rasters from checked source and recorded inputs. Run `MPLBACKEND=Agg python3 plot.py` to regenerate the numerical figure.
