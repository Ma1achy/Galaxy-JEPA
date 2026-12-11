# EXP-0239 Positive Gaussian coarse extinction representation

## Decision

The one-component moment fit represents this specified low-pass target more accurately than the tested two-component split. Neither is a replacement for the turbulent native-material profile. Smoothing itself dominates the column difference, and no physically validated scale transition or observational acceptance was established.

The initial preregistered joint result is a fail, because the unfiltered numerical reference did not converge at its first pair of interval counts. A separate refinement retained the failed result and confirmed that the large smoothing differences persist. The filtered-target fit and its independent oracle already passed their respective numerical screens. No selection, density definition, filter or material hypothesis was revised after seeing the held data.

## Density and invariant

Build a manufactured continuous extinction density using the raw archived Gaussian shape, quaternion, weighted optical depth and canonical texture coefficient at its recorded phase, q8 nominal size, detail and projected half-quantized aspect. The world covariance is the raw physical covariance and is not the cull-convolved view covariance. The Gaussian amplitude gives the encoded tau along an unmodulated central minor-axis column. Integrated opacity has units of optical depth times area. It is proportional to a mass under fixed extinction per mass. This experiment measures the opacity integral and makes no mass calibration.

The independent coarse target convolves this explicitly unfiltered material density with a normalized isotropic Gaussian of sigma 0.025 model radial units. Convolution preserves integrated opacity and centroid, with sigma² added to the covariance diagonal. The one Gaussian uses those direct moments. The positive two-component model uses a fixed partition at the raw weighted mean along the dominant world covariance axis, followed by exact side moments and the same additive filter. Both preserve total sampled opacity, centre and all six covariance entries to floating-point precision. The independent fit-vs-reference total-opacity difference reaches 0.58% on one owner, reflecting finite sampling rather than a correction to the authored budget. Both components stay positive and well conditioned.

The two independent filter references each sample 32,768 positive spatial kernels with separate scrambles. Each of their finite line integrals is analytically calculated. Replacing the material coefficient with unity gives the closed-form Gaussian convolution control, with maximum difference 8.52e-7 optical depth. Independent phase estimates differ by at most 9.53e-4 model radial units for centroids and 6.32e-5 squared units for covariance, logged per owner. These checks separate filtered reference noise from the fitted representation.

## Finite signed validation

The raw and filtered fields use the same view-independent world rays. Three directional families and both signs, thirteen impacts and three finite endpoints produce 3,744 rows. The five independently hash-reserved owners are 5290, 5626, 5862, 5910 and 8794. All fitting uses separately sampled intrinsic density. Development rays rank the two frozen recipes and the held ray outputs are evaluated only once. Full signed traversals agree through integration tolerance. The support terminates at ±6 raw owner sigmas along each ray, so finite columns do not assert anything about opacity redistributed beyond those stops.

| Held p95 quantity | All endpoints | Complete endpoint | Embedded/foreground |
|---|---:|---:|---:|
| One Gaussian fit error against coarse target | 0.003728 | 0.004662 | 0.003252 |
| Two Gaussian fit error against coarse target | 0.004166 | 0.006411 | 0.003568 |
| Two independent coarse oracles disagree by | 0.000419 | 0.000607 | 0.000350 |
| Coarse smooth target differs from original field by, refined | 0.342693 | 0.724268 | 0.180775 |

Under the fixed chosen smoothing, the one-component model passes the .005 p95 filtered fit screen. 96.9% of held intervals fall within .005 and the worst one is .010498. Its p95 third-band transmission error is .004796. In contrast, the filtering itself changes that band by .318490 p95 over all held endpoints. The two-component fit receives no selection credit for an extra component. No conclusion about the optimal physical smoothing scale follows.

## Numerical refinement and memory

The initial maximum unfiltered 2,048→8,192 discrepancy was 0.000638, failing the .00005 lock on 114 endpoints. The separately declared follow-up reran every flagged ray and fixed central guards, 483 endpoint estimates, at 16,384 and 65,536 intervals. Maximum refinement discrepancy is 7.38e-6 and every rerun passes. The combined refined held smoothing-loss p95 changes by only 9.72e-7. Original failed gate and raw initial outputs are preserved. The stronger reference cannot turn the filter into a scientific replacement for native detail.

A compact Gaussian record can hold centre and normalization, with a precomputed inverse covariance factor in three vec4s, in 64 bytes. A candidate-indexed record with two axis-aligned bounds and 16 bytes of identity/material metadata would use about 112 bytes. Across forty-one candidate geometric owners the storage model is 4,592 bytes for one component or 9,184 bytes for two, excluding tile/BVH indices, old detail field, offsets and supporting transport buffers. No GPU time is measured. Smoothing widens spatial support; index sizes and intersection counts from the prior fine-only geometry cannot be reused. Camera and shadow consumers must still preserve exact opacity authority and relevant source terms.

## Replay

    OPENBLAS_NUM_THREADS=1 python3 evaluate.py /tmp/rosse-exp0216.n1VB9a /tmp/rosse-exp0195.Eo8sCW . > report.json
    OPENBLAS_NUM_THREADS=1 python3 refine.py /tmp/rosse-exp0216.n1VB9a /tmp/rosse-exp0195.Eo8sCW . > refinement.json
    shasum -a 256 -c manifest.sha256

No GPU, observations, protected data, renderer edits or production acceptance.

Full outputs are stored under the ignored experiment archive as `exp0239-filtered-opacity-mixture/replay.tgz`. The expected archive checksum is in `summary.json`. Replay requires the earlier fixed EXP-0216 and EXP-0195 inputs supplied to the scripts above.
