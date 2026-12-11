# EXP-0271 · Reciprocal local gas gravity and the monopole cost tradeoff

Neither candidate met the joint preregistered force and work gates. The reciprocal approximation preserves net linear and angular momentum at rounding precision in all 72 manufactured variants. In the compact knots, it can replace about half the force evaluations, with an error that exceeds the aggregate force limit. Across the other geometries the maximum savings stay below 1.5%. Keep this as a negative implementation result and a validated numerical force reference.

The reference computes the fixed pair force with softened denominator and compact, C1 radial force taper. The exact cell route computes the same nonzero pairs with opposite impulses, including pairs within the same cell. The test validates this route against the independent dense vector evaluation. The approximation sums gas mass in each cell, computes one mutual force only for well separated cells fully inside the untapered support, and assigns mass-proportional particle forces. Since the force is along the line between the two centres of mass, total torque about any origin vanishes in the approximation at a fixed state. Cell membership and approximation switches can still change the force during motion. This experiment does not test an energy integral across those switches. Symmetric cell interactions are an established route to linear-momentum conservation. The simple monopole here is neither a higher-order tree calculation nor a validation of the inherited host potential. [Dehnen 2000, mutual cell forces](https://arxiv.org/abs/astro-ph/0003209)

| Geometry | Opening bound | Worst relative force L2 | Worst particle p95 | Minimum–maximum force evaluations saved |
| --- | ---: | ---: | ---: | ---: |
| Tight knots | 0.18 | 2.501% | 5.695% | 0–50.230% |
| Tight knots | 0.30 | 2.869% | 6.674% | 50.081–50.267% |
| Wide tail | 0.18 | 0.115% | 0.430% | 0.083–0.365% |
| Wide tail | 0.30 | 0.655% | 2.888% | 0.423–1.453% |
| Tilted bridge | 0.18 | 0.034% | 0.104% | 0–0.093% |
| Tilted bridge | 0.30 | 0.134% | 0.400% | 0.031–0.648% |
| Seam chain | 0.18 | 0.080% | 0.169% | 0–0.410% |
| Seam chain | 0.30 | 0.263% | 0.790% | 0–1.105% |

For all 72 comparisons, the maxima of normalized net force and torque are below 2.4e−16. Translation and rotation preserve the direct result to the 1e−13 force invariant. Against the no-grouping symmetric route, kernel counts close exactly after expanding each aggregate to its omitted individual pairs. The primary whole-geometry error weights accelerations by mass to measure physical force. We retain the unweighted acceleration L2 as a secondary metric. The particle percentile uses acceleration relative to the same particle reference with a fixed denominator floor. No stage timing, orbital trajectories, gas shocks, real or protected observations, or native renderer comparison was performed. The force law is a manufactured comparator and its activation in realistic mergers remains untested. A reciprocal exact local route on representative gas states should be the next accuracy reference before comparing a genuinely lower-cost approximation.

Run `python3 evaluate.py > replay.json` with NumPy and compare to `report.json`. The candidate source and four manufactured seed definitions are in `evaluate.py`. No shared production source was changed.
