# EXP-0146 · Signed F814W partition before the readback clamp

The additive emission partition in EXP-0145 passes exact full-output checks but fails the diagnostic closure limit after the public raster clamps each separate pane. In the same fixed three-seed F814W comparison, this isolated follow-up changes only the Mode 2 raster readback return in both pages. It copies the signed `fg_emission` values before the positive clamp, with the same pixel-area factor.

The signed stock and candidate full channels are byte-identical for all three seeds. Clamping the new signed output at zero exactly recovers every ordinary and separated channel from EXP-0145. The complement contains 13,600–15,982 negative samples per image. The sum of the two signed contributions closes with relative L1 residual 1.42–1.48 × 10⁻⁷, below the preregistered diagnostic limit of 2 × 10⁻⁶. This confirms the role of the clamp without assigning the negative contribution to any individual source group. No radiative-transfer equation, visibility rule or production configuration changed.

The signed result supports morphology analysis of partitioned contributions at this specific rendering stage. It does not establish causal spiral-arm physics or a general luminosity partition across wavelengths and viewing angles. The candidate is a diagnostic and does not promote the scientific baseline.

## Fixed radial intervals

Using the [EXP-0143 evaluator](../EXP-0143/README.md), both common masks retain all 35 radii in all scenes after a matched 2.5″ Gaussian beam. In the outer interval, the spread from the 10th to 90th percentile of the local two-arm winding slope is 0.622–1.160 rad per log radius for the diffuse archetype and 2.790–7.270 for the complementary contribution. The 54° wedge stress expands those ranges to 2.103–6.700 and 10.232–16.922 respectively. The signed result differs from the exploratory clamped method by at most 0.0417 rad per log radius across the tested strata. Higher local variation in the complementary signal can coexist with excessive global fitted spiral coherence. Compare physical source families and radial support before proposing changes to the arm centreline.

## Replay

Reuse both complete EXP-0145 scratch variants and the same runner, with separate output paths. Apply `stage.py` once to their signed counterparts and verify `shader-source.sha256`. Run `bash run.sh 5352 5353` and `python check.py /path/to/exp0145-captures`. The four observable relations in the checker are stock equal bands, exact signed full output, exact recovery of the previous clamped arrays and signed partition closure. The local signed arrays are under `iteration16_takeover/signed_f814w_component_attribution` and are addressed by the recorded digests.

Run `native_intervals.py` from EXP-0143 with the signed control directory, current seed, its signed probe and the exact probe hash from `capture-manifest.json`. Use `--scope diffuse_archetype`.
