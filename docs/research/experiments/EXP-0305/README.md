# EXP-0305 · Held seed-2207 annular placement at 448²

**Decision.** Inconclusive for the registered inner collar. The fully supported third-ring control provides a separate synthetic dust-placement result.

The four-frame native comparison used the first independently selected geometry from EXP-0301. The intervention moved 4,237 dust positions with other packed words unchanged. Observer settings reconstruct the fresh-session defaults. Historical native observation settings for 2207 remain unavailable. See the [sealed design](PREREGISTRATION.md) and [native receipt](native-receipt.json).

The initial shell attempt stopped at server bind before Chromium. A sanctioned local execution then captured the four preregistered frames exactly once. Both repeat pairs passed canonical packed inputs and census checks and exact replay across 599,040 raster words and 37,588 words per cropped sideband per pair. Shared pressure tiles 246, 509, 510 and 538 left zero eligible directions at the collar and first ring, 212 at the first midpoint and 321 at the second ring. The preregistered completeness rule leaves all four windows unmeasured.

The third ring retained all 360 directions. Relocating dust reduced its centre-minus-shoulder V optical depth contrast by 0.754 and raised log raster contrast by 0.154, 0.182 and 0.213 in the three diagnostic channels. This witness applies to the synthetic non-instrument raster. The inner mechanism remains unverified in this seed. A finer-grid reprise is a separate experiment and requires preregistering the same physical apertures and accounting for the integrated-flux discrepancy documented in EXP-0303 and EXP-0304. [Numerical results](analysis.json)

Raw frames and the full sealed preflight package are kept locally under `datasets/splat_realism_bench/iteration16_takeover/EXP-0305`. From this record directory, replay with `sh verify-analysis.sh /absolute/rosse/worktree /absolute/path/to/capture`. The expected exit status is 1 because the registered collar is unavailable. No renderer promotion.

## Pressure-aware visual inspection

The [matched native crop](matched-native-crop.png) displays all three diagnostic channels and accumulated V optical depth. The two arms share a within-row asinh stretch based on the pooled unmasked 99.5th percentile. Bright pixels are clipped for display. Differences use separate symmetric linear limits for each row. Beige marks pixels excluded by the common pressure mask. The gold curve is the centre of the independently supported third-ring window.

Outside the mask, the legacy optical-depth field has several narrow, coherent arcs. Relocation breaks these arcs into broader, less continuous structure while still leaving a coherent extinction maximum inward of the outer control. The native light differences follow parts of this redistribution, with darkening along a strong inner arc and smaller bright arcs on either side. These are descriptions of the visible segments. The incomplete inner windows cannot support a pooled inner-ring or collar measurement. The third-ring response uses all registered directions and comes from the arrays, with no interpretation of the F657N channel as continuum-subtracted line emission.

Re-reading the native census identifies three pressure tiles intersecting the inner crop. The exact over-capacity counts are equal between arms even though the capacity and scatter cursors change with dust placement.

| Tile | Upper-left detector pixel | Legacy cursor / capacity | Relocation cursor / capacity |
| --- | --- | ---: | ---: |
| 246 | (352, 128) | 3696 / 3653 | 3603 / 3560 |
| 509 | (80, 288) | 3142 / 3140 | 3052 / 3050 |
| 510 | (96, 288) | 3678 / 3662 | 3600 / 3584 |
| 538 | (96, 304) | 3003 / 2995 | 2925 / 2917 |

Regenerate the figure from the worktree root using `PYTHONPATH="$PWD" python docs/research/experiments/EXP-0305/figure.py /path/to/capture /path/to/output.png`. The plotter checks the exact archived receipt and verifies both repeat pairs before reading the crops. An independent reviewer opened the sheet and reproduced the pressure mask, matched display limits and third-ring array results.
