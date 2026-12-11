# EXP-0299 · Macro-emitter and camera-base placement at the outer arc

## Question and fixed fixture

EXP-0296 sampled the seed-4038 Antennae analogue at timeline 0. The shared emitter placement switch deepened the synthetic trough at 179.7233252584 equivalent pixels in every eligible sector and band under both dust placements. The transported signal at the trough brightened or dimmed with different source positions while the fixed sampled tau and transmission did not change. The two repositioned populations were coupled in that switch. Determine which group produces the outer trough on the legacy dust geometry.

Keep its literal 448 × 448 camera, solver, timeline, seed, F814W/F657N/F555W bands, instrument and inherited admission. The four source states are:

| Arm | H II and cluster positions | Camera-base point positions | Dust positions |
| --- | --- | --- | --- |
| Legacy | Legacy | Legacy | Legacy |
| Macro-only | EXP-0296 relocated | Legacy | Legacy |
| Camera-only | Legacy | EXP-0296 relocated | Legacy |
| Together | EXP-0296 relocated | EXP-0296 relocated | Legacy |

Test an emitter position mechanism. Keep dust centre positions, words and material budgets identical in each arm. At timeline 0, macro-only must use the exact EXP-0296 together arm's 223 relocated H II and 317 cluster macro rows, with legacy base rows. Camera-only must use the exact together arm's 9,258 relocated base rows, with pristine legacy macro rows. All non-position packed words, residual data, population and base counts, and existing luminosity/absorbed/emitted ledgers must remain exact. Both new arms must reproduce the known CPU-only t10 inert control. Source anchors may follow their macro emitter. Camera-only must preserve legacy anchors and macro-only must match the together arm's anchors. The fixed camera must have zero active dynamic octree primitives in all arms. Record active slots and retain legitimate LOD changes from the moved macro sources.

## Conditional native plan

This packet is a CPU and source preflight. Launch only with explicit sole-GPU authorization. Use eight timeline-zero requests, two per state, in the sequence recorded by `plan.json`. The isolated runner requires exactly the independent CPU macros, base, residual and active-slot counts plus exact fixed camera, observation uniform, LUT, energy budget and no renderer errors or live RAF. Require `runnerComplete` and no fatal error. Preserve the first failed run.

Use the existing raster stage and copy its foreground emission RGB plus accumulated tau V and its transmittance RGB plus overdraw, from the same completed frame. The RGB foreground has already undergone transport, and the primary raster clamps it at zero and applies the pixel-area scale. Optical depth and transmittance reflect renderer traversal and termination. Neither is an independent physical measurement or intrinsic emission. Preserve F657N as a mixed band. Tie transport attribution to identical sampled rays rather than global equality alone.

Build each repeat pair's pressure exclusion from that pair's verified native census bytes. Recompute cursor-versus-cap pressure in the offline analyser and compare to each stated tile list, for both historical and current frames. Use exact little-endian unsigned 32-bit words for every repeat and archived raster, foreground and transmittance comparison. Require exact census and active LOD weight replay within each arm. The primary raster and both sidebands must be bitwise equal outside each pair's excluded tiles. Verify off and together against the archived EXP-0296 states on a common mask incorporating all four current pressure unions and the historical union of tiles 41, 69, 71, 713. Any old-arm input, fixed parameter, repeat, or support failure makes the diagnostic nonpassing.

## Fixed analysis

Use the exact EXP-0291/0296 lower component geometry, projected core and orientation, y≥164, fixed common azimuths, deprojected radii 16–224 px, and eight inherited ring radii. Require all four bilinear interpolation corners to be in bounds and unmasked for every radius, without using an interpolation-weight tolerance. Preserve a subset of the 404 archival rays and require at least 230 retaining at least five sectors with at least 12 samples each. Neither shift nor fit window centres. The separate innermost collar remains outside EXP-0299 scope.

The primary window is 179.7233252584 px. Compare the three central samples with the fixed ±5–9 px shoulders in pooled and per-sector median profiles. Report centre and shoulder levels separately, as well as their contrast. Inspect every original ring and 37.5773836492 px midpoint for mechanism specificity. Use stock-derived fixed log clamps on raster/foreground/transmittance RGB and raw accumulated tau V and overdraw. Report candidate colour/channel flux ratios, spatial and sampled tau/T variation, signed group marginal differences and the interaction `together − macro-only − camera-only + legacy`. Separate a centre dimming from a contrast driven by shoulder brightening. If both groups matter or the interaction is significant relative to the main effects, preserve this ambiguity. Differences in nonlinear image metrics can include statistical interactions and do not establish a unique physical decomposition.

Visual evaluation uses matched exposure and a common signed residual scale, pressure exclusions marked or masked, the same real native images from this fixture, and a crop of the outer window. It does not validate real-world quality. The fixed synthetic fixture cannot support scientific promotion. Any successful isolation identifies a next mechanism-specific experiment only. No new sky data or protected observations.
