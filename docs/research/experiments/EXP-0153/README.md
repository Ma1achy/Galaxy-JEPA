# EXP-0153 · Analytic-arm placement clock intervention

**Decision:** diagnostic evidence only. The clock replacement materially changes model geometry. The three archived DEV cohorts provide no clear basis for treating it as a realism improvement.

The protocol applies a known-phase rotation after all population assignment. It replaces each selected point's temporary placement clock with its final packed SSP age. Selection uses the EXP-0149 sidecar's analytic-arm branch and a packed age under 10 Myr. The differential rotation uses the original generator's kinematics, the original exact pre-pack centre and the original planar radius. It keeps arm, shock phase, jitter and line-of-sight coordinate fixed. Fixture constraints ensure full angular phase weighting and exclude lopsided and ram-pressure geometry. The old analytical placement and clock-zero birth phase agree with their independently computed angular checks within 4.1e-15 rad. Zero drift gives exact zero extra rotation.

The untouched generator matches all 51 source hashes and archival macro and base array hashes for seeds 7, 628 and 941. The disabled intervention is byte-identical. There are 1,966, 2,004 and 2,041 affected base points respectively out of 26,000 slots per seed. Every untouched record stays byte-identical. Only planar X and Y words change in the affected records. Line-of-sight coordinates, ages, metallicities, spectral weights, sizes and individual luminosity budgets are untouched. The F814W proxy verifies exact per-source intrinsic amplitudes, including sources beyond the reporting windows. Maximum packed planar radius drift is 2.29e-7 h_R. No GPU, new image inspection, protected data, observational validation or tracked change was involved. The native contributor selector linkage is included for pedigree; this CPU intervention does not reproduce native transfer or detector sampling.

## Fixed radial cohorts

The 65–95″, 95–125″ and combined 65–125″ cohorts use stock intrinsic radii and positive F814W proxy weights. The same members, per-source weights, projection, synthetic tracks and macro cluster catalogue are used in each case. The arm tracks are projected and deprojected with the archived camera convention, so deprojected XY computed from centre projections includes a line-of-sight height contribution. The projected pair and macro-cluster nearest-neighbour distances are measured on sky. The combined cohort has 789, 798 and 813 points. Sky displacement medians are 24.92″, 22.28″ and 24.45″, with p90 42.88″, 41.24″ and 42.27″. The proxy-deprojected projected radial displacement p10–90 is inside ±0.40″. Typical age coupling displaces some sources considerably along their original radius despite preserving it.

| Combined cohort statistic | Seed 7 stock → candidate | Seed 628 stock → candidate | Seed 941 stock → candidate |
| --- | ---: | ---: | ---: |
| ±2″ core point count fraction | 21.29% → 33.21% | 28.20% → 26.57% | 19.56% → 25.09% |
| ±2″ core intrinsic F814W proxy fraction | 19.54% → 33.24% | 34.79% → 27.88% | 21.12% → 26.81% |
| Within 2.5″ of a macro young cluster count fraction | 21.29% → 34.35% | 36.47% → 45.61% | 40.96% → 44.90% |
| Fraction of point pairs within 2.5″ | 0.30% → 0.54% | 0.30% → 0.57% | 0.34% → 0.55% |

The control applies the same mechanism after permuting physical clock values within analytic arm × 5″ intrinsic-radius bins. Each of its 32 deterministic draws preserves exact clock histograms within bins and holds all source ages and F814W weights fixed. The candidate's core point count, macro cluster count proximity and point-pair fraction all lie inside p10–90 envelopes for this control. Candidate core F814W proxy fractions exceed the control p90 by around 2.10 and 0.60 percentage points for seeds 7 and 941. A few other weighted or corridor summaries depart slightly from the envelope. These quantiles describe conditional sensitivity across related samples and support no population significance claim. The large stock-to-candidate associations mainly separate clock distributions under these tests. An age-specific benefit remains unresolved. The archive preserves all summaries and individual selected draws.

## Reproduction

Extract in a fresh directory. Link `control` to the checksum-verified EXP-0067 source tree with the matching Web dependencies and `ancestry` to the extracted EXP-0149 reproduction archive. EXP-0149 archive SHA-256 is `1bc653323954c804a18c961e79c6e398e777c5ac2fbf7534b2771b6f304bc93b`. Copy `control-source.sha256` and `native-selector.json` from [EXP-0149](../EXP-0149/). Reuse the archived EXP-0094 packed inputs and decoder and EXP-0067 reference tracks. Commands are run from the archive root with NumPy, SciPy and Astropy available to Python.

```sh
node intervene.mjs
/path/to/rosse/.venv/bin/python metrics.py --packed /tmp/rosse-exp0094 --tracks /tmp/rosse-exp0067
```

Keep this archived diagnostic apart from acceptance. Any renewed candidate needs age-sensitive resolved DEV evidence with independent projection, instrument response and a physically motivated age–drift prescription. These stock simulations and the two fixed synthetic tracks provide no evidence that enforcement of a stellar clock would improve actual galaxies.
