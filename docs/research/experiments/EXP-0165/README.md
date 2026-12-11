# EXP-0165 · Held H II profile interpolation

Reuse EXP-0150’s eight packed root phases, its independent truncated-Gaussian calibration and validation and the pinned turbulence texture. Compare the original six knots and a fixed eight-knot sequence at or near the shader’s profile transitions. The new sequence is 3.75, 4.5, 5.4, 6, 6.6, 7.4, 8 and 9 in log₂ diameter. Evaluate linear interpolation and shape-preserving cubic interpolation. Hold out the five earlier midpoints and five additional profiles, including the verified 6.125 and 9.4375 native-profile anchors. The new table clamps above 9 because the modeled profile switches have saturated.

| Policy | Assigned primary cases within 1% | Worst assigned primary | Signed-compatibility cases within 1% across primary bands | Worst signed compatibility, six bands |
| --- | ---: | ---: | ---: | ---: |
| Six knots, linear | 53/80 | 3.330% | 64/80 | 1.728% |
| Six knots, shape-preserving cubic | 64/80 | 2.568% | 80/80 | 0.844% |
| Eight knots, linear | 63/80 | 2.031% | 80/80 | 0.667% |
| Eight knots, shape-preserving cubic | 74/80 | 1.463% | 80/80 | 0.237% |
| Direct fixed-profile comparison | 78/80 | 1.084% | 80/80 | 0.149% |

The two original fixed-profile assigned misses remain in this analysis as measured at the original budgets. See EXP-0150’s targeted refinement. The eight linear knots are compact enough to test independently without adding tangent coefficients. The signed-compatibility target is the legacy signed volume integral. It does not establish the correct physical source amplitude, the projected ray integral, or runtime performance. [Measured interpolation error](held-profile-errors.png) · [Independent phase replication](../EXP-0166/README.md)

## Replay

Copy `moments.py` from [EXP-0150](../EXP-0150/) and `textured_cpu.py` from [EXP-0125](../EXP-0125/) beside `interpolation.py`. Run `OPENBLAS_NUM_THREADS=1 python interpolation.py EXP0150_REPORT TEXTURE_NPY > report.json` and `python plot.py`. Use the hashed generated texture from the EXP-0150 local archive.
