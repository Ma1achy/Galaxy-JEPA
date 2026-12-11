# EXP-0283 | Support sensitivity of reciprocal local gas forces

Status: force-model sensitivity on disjoint synthetic states. No chosen physical radius or integration decision.

Four wet seeds (2207, 2936, 41038, 45194) and the empty dry control 6166 supply exact first, chosen and last states. The first two wet presets preserve all parameters. The last two reuse known host/orbit archetypes and change only the procedural seed. All held seeds are disjoint from EXP-0273/0280. Their position blocks were measured to differ from the corresponding earlier archetype snapshots. The frozen inherited source verifies all fifteen hashes after excluding its established diagnostic export additions. Two capture passes produce exact state bytes. Each row preserves stable gas IDs, progenitor masses, original solver step and hosts. These are instantaneous fields evaluated at archived states, including states at which the original solver did not call its even-step gas kick.

The three force laws retain G=.0042, softening squared .025, identical tracer inputs and cubic radial taper. Flat and zero support radii are (.6375,.975), (.85,1.30) and (1.0625,1.625). The initially outer and present-time host-outer selections are separately symmetric when used as source/target masks. Gas outside a mask receives zero force from that selected self-field. No comparison uses inherited COM imbalance for amplitude or radius calibration. Under each selection, the default support is the fixed denominator and there is no equalization of aggregate force.

In each nonempty state, the paired directional difference measures acceleration along the separation of nearby saved gas tracer pairs. The primary sites lie in the intersection of immutable outer IDs and present-time host outer IDs, with separation [.02,.18] solver units. There are 89–9,848 primary sites per wet state. Pair lists and primary membership stay fixed across arm comparisons. The transverse differential is also recorded. This discrete model-space witness does not estimate an observed gas gradient or measure each tracer's actual continuous tidal field.

## Paired support response

Ranges are across twelve wet states. Pair-count changes count every in-support interaction of the selected source, while RMS ratios below use only the primary tail pairs.

| Source mask | Radius scale | Exact interaction count change | Primary longitudinal RMS/reference | Max primary relative RMS error | Max sign reversal |
| --- | --- | ---: | ---: | ---: | ---: |
| All gas | .75 | −36.06% to −2.02% | .775–1.001 | 24.50% | 3.194% |
| All gas | 1.25 | +.85% to +36.41% | 1.000–1.090 | 11.22% | .278% |
| Fixed initial outer | .75 | −40.33% to −2.64% | .943–1.001 | 14.34% | 2.439% |
| Fixed initial outer | 1.25 | +1.50% to +50.72% | .946–1.047 | 10.66% | .751% |
| Present host outer | .75 | −40.33% to −6.88% | .943–1.001 | 14.34% | 2.439% |
| Present host outer | 1.25 | +8.08% to +50.72% | .946–1.047 | 10.66% | .751% |

Sign, half and double checks use baseline magnitudes ≥10% of that site's baseline RMS. All-source narrowed/widened arms have up to 7.87%/2.64% below half on that significant set and up to 1.11%/1.53% above twice. The expanded support is monotone in individual attractive pair strength under the fixed kernel, but adding transverse and opposing contributions can lower the local longitudinal response. The largest global response cases include pre-encounter snapshots. There is no population-frequency interpretation, since neighboring sample gradients share particles and the states reuse fixed encounter templates.

Source selection is a separate effect at full reference support. In the 2936 chosen state, fixed initial sources give .725 times all-source primary longitudinal RMS, while current sources give .996. In the 41038 last state those ratios are .726 and 1.002. Initial/current ID Jaccard can be as small as .407. This illustrates that a changing host eligibility rule can alter both material selection and field response. The data retain both masks and all raw gradient signs and quantiles. They do not say that either selection is a physical model of the tail.

## Exact checks and limits

The dense evaluator agrees with independent unordered-pair reciprocal accumulation to 4.62e−14 maximum absolute acceleration. Unique active-pair counts agree in both orientations, and rotated acceleration agrees to 3.91e−14. Maximum instantaneous normalized net force and torque are 2.39e−16 and 2.73e−16. Dry states remain empty explicitly. Each reciprocal arm passes numerical conservation at a fixed state. No host contribution, orbital trajectory, observed force scale, cloud binding, emission or runtime follows from these measurements.

Replay with the checksummed source fixture and esbuild capture.ts. Use `OPENBLAS_NUM_THREADS=1 python3 evaluate.py` and `python3 summarize.py`. The archive includes fixed support definitions, disjoint stored states, complete output and machine-readable signed gradient summaries.

## Artifact custody

The original evidence packet is in the ignored `datasets/splat_realism_bench/iteration16_takeover/EXP-0283/` directory. Verify `EXP-0283-reproduction.tar.gz` SHA-256 `d36a4c618408b6666c3a10bce75e66a322d5fd5c68abc6f0055a08a60933a240`.
