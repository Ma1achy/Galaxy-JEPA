# EXP-0223 Native historical isolated dust chord

## Decision

The exact historical raster reproduces EXP-0221's predicted midpoint result at the predeclared cloud slot and pixel. The separately calculated longitudinal interpretation differs materially for this one chord. The longitudinal calculation was not executed as a raster candidate.

## Native custody and controls

Use the committed 3f2a2d7 historical tile raster and splat types. Replay the exact EXP-0195 slot 66001 projected bytes and EXP-0216 native texture on the original 480×270 pinhole camera. The selected pixel is (394,103) and its tile is (24,6). Verification matched the projected record, base/residual records, post-LOD weight, source projection support and historical depth in EXP-0195. The observed historical tile offer ranges from (18,2) to (29,9). The isolated replay retains a single owner entry in the selected tile with no attenuation from any other owner or in-scattering. The texture, selected projected record, observer and volumetric uniforms round-trip byte exactly on the native device. Observed texture was the pinned RGBA8 bake, not a reimplemented texture.

The instrumented shader only writes the selected pre-update chord diagnostics to seven appended elements beyond the raster image. Full image-plane emission and transmission hashes are bit-identical among untouched, instrumented and restored historical runs. Two independent Apple Metal 3 browser contexts/devices reproduced all diagnostics and crop bytes. The zero-opacity control clears only the packed opacity half-word, leaving other record bytes identical. It retains unit RGB transmission and zero optical depth at the selected pixel. The wrapper does not add a storage binding or change the historical material, recurrence or authored opacity.

## Exact native target

| Measurement | Value |
|---|---:|
| Normalised transverse squared impact | 0.0002745513 |
| Geometric taper and transverse Gaussian factor | 0.99986267 |
| Closest depth | 0.11868187 |
| Near clipping plane | 0.012 |
| Native effective chord | 0.01525822375 |
| Packed opacity coefficient | 34.625 |
| Pre-material peak τ_V | 0.52824342 |
| Historical midpoint material coefficient | 0.01999999955 |
| Final isolated τ_V | 0.01056486834 |
| Final RGB transmission | 0.99328160, 0.98869932, 0.98541951 |

The foreground is exactly transparent. The native peak is above the historical 3.5e-4 unshadowed threshold and the nominal size 6.1875 survives the visibility branch without capping. Phase seed 841922879, packed microdetail 1.3798828125, projected fp16 aspects and retained-weight multiplier exactly match the fixture. RGB cloud emission before self-attenuation is exactly zero in these optical bands. The optical-depth contribution is nonzero and independently matches direct Beer–Lambert RGB transmission. Optical depth is the alpha lane of the intermediate emission buffer in this historical ABI.

The mathematical CPU midpoint prediction was 0.01056487090. Its full endpoint difference from native is 2.56e-9. The separate neutral-normalised longitudinal material integral through +6σ predicts 0.04519538076, about 4.278 times the native midpoint result. That numerical difference is useful for targeting transport research only. This isolated screen pixel cannot establish a general ratio, observed extinction, population trends, corrected rendering, or a scientific material normalisation. Figures display an isolated raw native tile and mathematical depth curves at common axes. The native point marks the effectively complete historical column, plotted at +6σ for comparison. The early finite endpoints are CPU predictions only.

## Reproduction

Verify portable contents with shasum -a 256 -c manifest.sha256. The fixture can be rechecked against the original EXP-0195 scratch data with python3 prepare.py . /tmp/rosse-exp0195.Eo8sCW. Run node run.mjs with the Rosse web package.json as its argument only when the native adapter is available. The script opens headless Chrome through local Playwright route interception and uses no external assets or local server. Recreate the figure with MPLBACKEND=Agg python3 plot.py . . Full-image hashes, all isolated tile planes, shader hashes, GPU-input custody and raw diagnostics are included.

No tracked edits, new observational evidence or changed rendering candidate.

Local replay packet `datasets/splat_realism_bench/iteration16_takeover/exp0223-native-dust-chord/replay.tgz` has SHA-256 `57f03ee6e38d9913f59756410067d75a143efa77b31de1cbca22c60d2497e800`.
