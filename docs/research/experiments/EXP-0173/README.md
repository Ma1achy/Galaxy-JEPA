# EXP-0173 · H II assigned-budget interpolation under fresh packed phases

This DEV CPU diagnostic tests whether shape-preserving cubic interpolation or deterministic midpoint subdivision can improve the assigned intrinsic positive budget while retaining signed legacy compatibility. It changes neither the optical-depth model nor production code and uses no HOLDOUT data.

## Provenance and held design

EXP-0125 had complete packed macro SHA-256 custody for the spiral seeds 628 and 7 and the barred seed 941. The CPU exporter reran them from d631bc2940c8a1af40611be3ca93ebc0e11505b6 and matched all three whole buffers and each archived witness row. The shell emulation retains EXP-0150 ancestry recorded in source-head.txt and shell-source-files.sha256. Hash ranks selected these two fresh packed phase IDs per scene at detail half code 15688 (1.3203125).

| Scene seed | Slot | Phase seed |
| ---: | ---: | ---: |
| 628 | 2810 | 1068841154 |
| 628 | 2662 | 2064123378 |
| 7 | 3284 | 3337050149 |
| 7 | 3218 | 1227097293 |
| 941 | 4009 | 28598420 |
| 941 | 3660 | 1040693000 |

The profile sample takes one hash-ranked available size code from each of twelve equal q8 strata in the open 60–144 range. Relevant prior held profiles and calibration knots and all current calibration knots were excluded before selection. The held q8 codes are 64, 69, 81, 87, 94, 102, 106, 116, 119, 126, 134 and 143, representing log₂ profile = code / 16. A separate constant-extension screen uses q8 codes 57 and 155. The preregistration SHA-256 is recorded in report.json. No profiles, policies, seeds or tolerances were changed after seeing a numerical result.

For each root the table uses the same 2¹⁷-point fit scramble. The direct control uses a separate 2¹⁸-point scramble at the requested profile. Two independent 2¹⁸-point validation scrambles evaluate both cutoffs and all policies against the EXP-0150 Gaussian measure truncated at q = 11.2. The main result pools their moments before evaluating nonlinear ratios. Both individual reference scores and their empirical half-range are retained. Within each split, every method, profile and phase reuses the same coordinate set to support paired comparisons. The resulting cells are correlated. Two scrambles measure numerical sensitivity in this design. They furnish neither a probabilistic confidence interval nor an estimate of population uncertainty.

The fitted coefficients are three moments for the positive floored intrinsic shell and three for its signed legacy counterpart, with final moment vectors rounded to float32 as before. For held moments projected into band integrals P and S, and corresponding estimates P̂ and Ŝ, assigned error is P/P̂ − 1 and signed-compatibility error is (P/P̂)(Ŝ/S) − 1. All four policies use the same band-basis equations, shell samples, opacity model and reference texture. The six wavelengths are 0.19, 0.498, 0.6567, 0.8057, 2.10 and 7.70 µm. The primary 0.6567 and 0.8057 µm samples are monochromatic F657N/F814W proxies.

## Cost model

Numbers below count unpadded scalar fp32 storage per root for both targets. Assigned-only uses half as many values. Knot coordinates are shared constants. At runtime each interpolant locates one interval. The estimates model precomputed tables and exclude stage-specific alignment, interval search, addressing, texture/traversal workload, spectral projection and cache effects.

| Policy | Float32 values / bytes per root | Build samples/root | Evaluation after finding the interval |
| --- | ---: | ---: | --- |
| Eight linear | 48 / 192 | 1,048,576 | Load 12 scalar moments, then six scalar lerps |
| Eight shape-preserving cubic | 96 / 384 with knot values and derivatives | 1,048,576 | Load 24 scalars and evaluate six cubics with a shared Hermite basis |
| Eight cubic in per-interval polynomial form | 168 / 672 | 1,048,576 | Load 24 coefficients and evaluate six polynomials, three FMA per scalar |
| Fifteen linear | 90 / 360 | 1,966,080 | Same interpolation work as eight linear, with a larger interval table |
| Direct fixed profile | 6 / 24 for one known size | 262,144 per requested size | Load six calibrants for that exact size |

The cubic counts describe equivalent mathematical storage choices. This test evaluated SciPy interpolation before float32 quantization of the final moments. It did not test quantized precomputed derivatives or Horner coefficients, nor measure native GPU speed or resource use. A direct calibrant does not interpolate across view-dependent profile sizes.

## Results

An interior cell is one packed root at one held profile. Pass counts require all wavelengths of the stated group to be within 1% absolute relative error. "All references" requires a pass on pooled moments and both individual validation scrambles.

| Policy | Target | Primary / six bands, pooled | Primary / six bands, all references | Worst pooled primary / six bands |
| --- | --- | ---: | ---: | ---: |
| Eight linear | Assigned | 59 / 59 of 72 | 57 / 55 | 1.5951% / 1.5951% |
| Eight linear | Signed compatibility | 72 / 72 of 72 | 72 / 72 | 0.6673% / 0.7015% |
| Eight cubic | Assigned | 71 / 71 of 72 | 70 / 70 | 1.0208% / 1.0208% |
| Eight cubic | Signed compatibility | 72 / 72 of 72 | 72 / 72 | 0.2412% / 0.2431% |
| Fifteen linear | Assigned | 72 / 72 of 72 | 72 / 72 | 0.5980% / 0.6263% |
| Fifteen linear | Signed compatibility | 72 / 72 of 72 | 72 / 72 | 0.2804% / 0.3001% |
| Direct control | Assigned | 72 / 72 of 72 | 72 / 72 | 0.3813% / 0.3813% |
| Direct control | Signed compatibility | 72 / 72 of 72 | 72 / 72 | 0.1331% / 0.1471% |

All 12 tail cells pass on every reference and in all six wavelengths for all methods and both targets. Each interpolant reuses the same endpoints at those tail profiles.

The eight-linear assigned budget has 60 failed pooled band values. Eight cubic has two, both in seed 628, slot 2810, q8 69, which fails on each separate scramble as well. The additional single-scramble issue is seed 628, slot 2662, q8 69. The six-band pooled worst assigned error for fifteen linear is at seed 7, slot 3218, q8 94, 0.498 µm. Its worst on either individual scramble is 0.8700% at seed 941, slot 4009, q8 102, 0.498 µm. Its individual signed-compatibility worst is 0.3286%. Complete errors and calibration moments remain in report.json.

The empirical between-scramble half-range under fifteen linear reaches 0.5950 percentage points for assigned and 0.1338 for signed compatibility. For the direct control the pooled assigned worst is 0.3813%, while its largest individual-scramble assigned error is 0.9700%. These values show the effect of remaining QMC variability near the gate. The experiment supports fifteen-linear as a bounded assigned-budget candidate. It does not establish a physical recombination budget, cross-view image photometry, shader equivalence, a global approximation error bound or production performance. Three sources and a single packed detail also leave substantial population and material coverage untested.

## Replay

Extract the [replay archive](replay.tar.gz) and run these commands from its `EXP-0173` directory. Its SHA-256 is `79382ccff39c0ba4b3b97b49650ab63fe09d485187976571d6614c330b34d045`. The [preregistration](preregister.json) and [compact numerical summary](summary.txt) are also available directly.

NumPy 2.4.6, SciPy 1.16.3 and Python 3.11.8. The first CPU run took 82.94 seconds. A full replay regenerated the texture and produced a byte-identical report in 95.22 seconds. To replay the full test without prior scratch files, the included reference reports supply the historical exclusions and frozen knots and the included texture baker regenerates the verified input. The saved exact banks are sufficient to evaluate the experiment. To regenerate the banks, point the exporter at the pinned, dependency-installed web tree. It checks each underlying packed buffer against earlier custody.

```sh
shasum -a 256 -c manifest.sha256
node pack-banks.mjs /path/to/pinned/web | cmp packed-banks.json -
bash replay.sh > review.json
cmp report.json review.json
python compact.py review.json
```

To skip the texture bake, pass an existing matching turbulence.npy to replay.sh. Both file and sampled texture byte hashes are recorded. The generated texture is kept outside the compact archive.
