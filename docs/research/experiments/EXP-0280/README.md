# EXP-0280 | Held inherited synthetic gas states

Status: negative transfer on the work gate. No force-model decision or implementation promotion.

Four untouched inherited public synthetic preset seeds, 7252 (spiral meets elliptical), 2685 (polar collision), 5426 (three-armed pair), and 3921 (coalescing), are disjoint from EXP-0273. The first, chosen and last snapshots supply 12 exact stored Float32 gas states. Capture verifies source hashes, gas roles, contiguous offsets, per-progenitor masses, source snapshot steps, and deterministic replay. The 7252 preset has 400 primary gas tracers. The other presets have 800. The output records the native step and stored gas positions, rather than generating or interpolating new samples from a slider.

The solver is unchanged, and the evaluated direct, monopole and quadratic models are the unchanged EXP-0277 compact reciprocal force family. The first two stages use the exact reciprocal vector reference and culling-only symmetric fallback. Their largest particle acceleration discrepancy is 3.375e−14. Independent support enumeration verifies exact unique in-support pairs, all grouped pairs and their individual flat support, all represented endpoint pairs, and physical/rotated site invariance. The four presets, three stages, two poses, two fixed grid shifts, two opening thresholds and two approximations yield exactly 192 comparisons. Grid shifts have the sign convention of adding an offset before floor, rather than subtracting the grid origin.

| Variant | Opening | Worst mass-force L2 | Worst particle p95 | Best force kernels saved | Joint gates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Monopole | .18 | .27004% | 1.82721% | 1.71196% | 0 / 48 |
| Monopole | .30 | .90645% | 8.69338% | 2.78582% | 0 / 48 |
| Quadratic | .18 | .02779% | .05926% | 1.71196% | 0 / 48 |
| Quadratic | .30 | .09350% | .64703% | 2.78582% | 0 / 48 |

All global internal force and torque residuals pass the 1e−12 applied gate. Quadratic meets the error gates but universally fails the work gate. The best .30 row is the rotated chosen spiral/elliptical state at base shift. Of 25,199 unique in-support pairs, it replaces 853 evaluations with 151 aggregate kernels and performs 902 particle Hessian matrix-vector products. These counts make no runtime claim.

Near-host, diffuse-tail, and compact-tail case definitions were fixed before data. At .30, their maximum force errors are .06911%, .18080%, and .24890%, and their maximum fractions of represented exact pair endpoints are 2.102%, 11.375%, and 3.054%. Compact-tail particles have at least four other far particles within .18 solver units. This geometric classification covers 40 of 48 conditions and has any grouped work in 36. It does not identify bound material or a physical cloud. The recorded .30 case totals across repeated poses and shifts retain only 0.727% of all exact support kernels as individually represented pairs before the aggregate-call deduction. Using fixed precedence, 43.097% fail certified flat support, 39.103% the opening bound, 16.596% are same-cell, and .477% are singleton. These are overlapping physical restrictions summarized with disjoint reporting order, not causal isolated optimizations. No wider support is selected from this test.

No CPU timing replay was run under the declared stop for universal work-gate failure. The position captures and results are synthetic. They contain no GPU or protected observations, no production changes, and no dynamics, local density evolution, or render outcome.

## Reproduction

The archive includes the exact held states, fixed input hashes, raw results and independent eligibility diagnostics. With Node and the earlier EXP-0252 isolated source copy, bundle capture.ts with esbuild to recapture the states. Run `OPENBLAS_NUM_THREADS=1 python3 evaluate-held.py`, `python3 summarize.py`, and `python3 explain-eligibility.py`. The unchanged EXP-0277 evaluator and compact reference are packaged.
