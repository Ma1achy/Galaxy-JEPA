# EXP-0199 · Local normal-ridge eligibility on admitted backgrounds

**Disposition: reject this local eligibility rule as a replacement for the global threshold.** The fixed bilateral normal-prominence operator removes the false attachments produced by the global rule on one development patch but decreases supported true attachments and retained-parent mask abstentions on reserved patches. Neither method is reliable enough for actual arm attribution.

## Protocol and exact inputs

Freeze the source-independent selection and analysis in protocol.md, then freeze patch identity and all source and operator parameters in implementation-freeze.md before executing inject-and-trace. The archived, hash-verified EXP-0191 derivatives supply M51 R and M61 r at 200/220 pc. These are admitted scientific DEV preparations, and the reserved patch subset is an internal test split within DEV. It is unrelated to the frozen observational HOLDOUT. No real data are copied to the portable bundle. No Rosse render or protected observation was used. The admitted raw FITS paths and hashes appear in patch-manifest.json through the EXP-0191 source provenance.

Select low median brightness patches relative to the fixed same-radius annulus with ≥94% common valid area before injections, in ordered nonoverlapping locations. Selected patch masks all have 100% nominal validity before controlled masking. M51 contributes four patches at azimuths 0°, 45°, 202.5°, and 247.5°. M61 contributes two at 0° and 180°; no additional candidate satisfies the fixed criteria and spacing. Ranking the median brightness favors off-arm candidates, but does not establish absence of intrinsic astronomical structure. The fields include both mottled diffuse light and high-contrast compact features. Hold entire patches across all conditions, reserving the second and fourth selections per object where available. Six patches, two beams, five geometries, and three contrast levels give 180 matched comparisons. Repeat conditions within a patch are dependent.

The injected branch ribbon is only an image-domain method control and does not approximate a rendered physical galaxy. Normalize branch and parent integrals in each source column before flux allocation. In this diagnostic, maximum error from the branch debit is 5.98 × 10⁻¹⁶ before the explicit compact addition and convolution. The local score keeps the lowest bilateral normal contrast over three along-tangent positions under a shared angle. It requires valid support across every interpolation sample. Both scores provide eligibility to the same 16-neighbor geodesic, common edge cost, labelled anchors, geometry and truth-quality gates. The nominal global threshold uses the patch maximum. In EXP-0191 it used the maximum over a disk annulus, so the global control here already limits the influence of bright sources outside the patch. A first code attempt had no cost-scale quantile for cases with no positive residual; the fixed fallback uses four times the shared pre-injection noise proxy for both graphs in that case. Patch IDs, eligibility thresholds and evaluation definitions were unchanged.

## Held-out patch outcomes

| Count | Global eligibility | Local normal prominence |
| --- | ---: | ---: |
| True attached, including compact challenge, out of 36 | 4 | 0 |
| False attachment on detached or detached-with-compact, out of 36 | 0 | 0 |
| Correct nonattachment with supported parent, out of 36 detached | 8 | 4 |
| Correct child occlusion abstention with retained parent, out of 18 | 4 | 2 |
| Remaining outcomes, unknown | 74 | 84 |

On all six patches, global and local yield 8 and 2 true positives, 4 and 0 false attachments, and 6 and 3 correct occlusion abstentions. All four global false attachments come from development patch m51r-09 at the strongest injection contrast, in paired detached cases with and without the added compact source. Both local successes are at the strongest contrast on development patch m61r-00 at 200 pc, with and without the added compact source. No success is independent across variants inside one patch. Three retained spatial patches in total constrain generalization. All classifications keep unavailable primaries and missing positive support as unknown rather than counting refusals as correct negatives.

## Inspected visual evidence

Opened held-in-example.png and checked-cases.png. The chart uses matched linear-residual stretches within each pair. Green outlines are eligible support, orange is the parent trace, and blue is the proposed child trace. White in the occlusion panels excludes information. In the development M51 example, a very bright compact feature dominates the global threshold. The local method recovers more short support corridors but they fail to connect into either labelled path. In the held-out M61 attached example at 220 pc and three background-range units, the local method traces the blue child yet loses the parent endpoint corridor before the far-right anchor. Local support is roughly 12% of valid patch area, versus 49% under global eligibility. In its occluded example, the global method refuses the masked child and retains the parent; the local method also loses the parent. In the M51 detached-compact development example the global method links a bright corridor through an intermediate compact source, despite known planted detachment. Local prominence preserves the parent and rejects the child connection. These images support a sensitivity-specificity trade-off at fixed thresholds. They do not establish that actual observed emission corridors are connected physical branches.

## Next proposed experiment

Preserve this result and its reserved patch labels. Explore a scale-local estimator that retains broad low-curvature ridges while explicitly discounting compact isotropic peaks, with separate path thresholds near proposed attachment points and along continuation. Define geometry and support eligibility using nuisance injections on development patches alone, and put an entirely new set of spatial patches aside before screening if the old reserved failures informed the method. Without stronger held-out recovery, keep the existing observational outcomes unresolved.

## Replay

From this experiment directory run patches.py, compare.py, and visual-audit.py in order, each with the EXP-0191 scratch directory as its sole argument. Then run check.py without arguments. Use the Galaxy-JEPA Python environment and writable MPLCONFIGDIR. The raw patch cutouts are regenerated. Verify replay.sha256. Both threshold methods use the identical candidate axes and background bytes. No GPU run or production changes.
