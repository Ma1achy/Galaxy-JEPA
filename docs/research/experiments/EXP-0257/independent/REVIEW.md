# Independent EXP-0257 native playback review

Decision: do not promote. Exact raster A/A and endpoint gates remain failed. The inspected image pairs quantify timing-response differences separately from the observed exact-control failure.

I verified the archived input digests, regenerated F657N panels from the actual 448×448 planar captures, and inspected both views and signed residuals. Image intensity scaling is shared within each pair. Each residual panel has its own labeled symmetric linear scale. Numbers use untransformed pixels and band order F814W, F657N, F555W.

| Antennae pair | Relative image L1 by band | F657N total flux change | Observation |
| --- | --- | ---: | --- |
| Stock adjacent t=24 A/A | 1.64e−7, 1.19e−7, 1.10e−7 | +1.19e−7 | F657N differs on 155 pixels, all positive, within the same 16×16 tile (15,15). Peak (251,240). |
| Stock first boundary, t=9.998999/9.999001 | .05357, .15359, .08767 | −1.938% | Paired positive/negative residuals across both bright nuclear ridges and some nearby compact structures. |
| Candidate first boundary, same times | .0001151, .0005555, .0002402 | +.00291% | Much smaller mottled residuals around those structures. F657N L1 is 276.5× smaller than the stock step and remains above the A/A scale. |
| Shortened pre-anchor interval, stock/candidate at t=9.95951417 | .22896, .51142, .33926 | +1.028% | Strong signed rearrangement along both bright strips. Mean photometry conceals it. Largest compared core shifts about 1.16 px. |
| Shortened future interval, stock/candidate at t=23.82437276 | .14729, .28532, .20447 | −.598% | Strong paired residuals around nuclear ridges, radial streaks, and an outer lower-right compact source. Core shifts below .00212 px. |

The equivalent minor-merger future F657N result is .30392 image L1 and −2.665% net flux. Positive-flux-normalized L1 remains .28536 and .30594 for the two future samples. In the Antennae future sample, the top 1% brightest mean-image pixels contain 59.4% of residual absolute mass, with a mix of both signs. Those patterns support spatial light redistribution rather than uniform exposure or simple rigid core translation. At the nominal first boundary, the old code snaps across the dead-zone edge, while the candidate interpolates against actual solver-step brackets. The changed time mapping also changes output tracer positions and local shock/density inputs used by stellar, H II and dust generation, a plausible downstream route to nonuniform terminal differences. Component-level attribution is unresolved. Packed macros change at these time contrasts, while residual bytes and counts remain the same.

The 155-pixel A/A example preserves CPU core coordinates, macro and residual hashes, and the raw combined tile diagnostic hash. Tile-local selection or GPU compositing is plausible. The runner's claimed zero over-demand count is invalid because it compares unthinned raw demand against a packed post-sort cap word. The inherited shader writes allocation in the low 13 bits and retained count above it. An observed raw max above 4096 establishes raw allocation pressure somewhere, but neither raw demand nor packed retained count establishes whether post-thinning cursors overflowed. The recorded tile hashes remain valid equality witnesses. The rendered data report 26,000 base-star slots despite the requested zero foreground parameter, so the light components cannot be presumed absent without measurement. No protected observations or GPU launches entered this independent review.

Next discriminator: on exact same-time A/A, preserve decoded allocation, eligible cursor, retained depth/slot list, and raster/transmittance digests at tile (15,15) and an unaffected tile. Check stock replay and restoration at identical selection before interpreting terminal component attribution.

Reproduce with `python3 review.py /tmp/rosse-exp0257.fLfeZI/capture > metrics.json`.
