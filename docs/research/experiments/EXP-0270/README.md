# EXP-0270 — swept moving-contact diagnostic

Decision: reject the composite preregistered gate. Stable swept discovery resolves the four single-midpoint misses and greatly improves phase accuracy. The remaining failure is a work-classification discrepancy for one very weak near-tangent contact at every tested tier. This report preserves that result without changing the cutoff. Nothing in the production renderer or simulator was edited or executed.

## Method

For relative displacement r and velocity v, straight-flight intersection solves the quadratic |r+v t|²=R² using stable root selection and a cross-product impact parameter. The inward branch ends at the first of the sound-threshold root, the inner singular-exclusion crossing, or interval end. An independently coded longitudinal projection verifies the analytic interval. Fixed-flight work integrates mu s k(s-c) on this overlap, where s is closing speed, c its sound threshold, and k the softened calibrated coefficient from EXP-0268. The fixed-flight integration constrains the geometric and work quadrature implementations. It supplies neither the coupled trajectory nor a physical total energy bound for externally imposed flight.

The moving candidate advances inactive segments by analytic flight, clips the next active step to the predicted interval and fixed travel/time caps, applies a reciprocal central exact impulse at the current midpoint and recalculates the next interval from the resulting state. It keeps the same softened, thresholded pair force as EXP-0268. The continuous reference is the independent relative-coordinate RK4 path from that experiment, run on twelve newly defined held encounters at 8192 and 32768 steps. It includes no pressure, gravity, thermodynamics, imaging, or gas ensemble model.

## Results

| Method | Missed work contacts | False work classifications | Max position error | Max velocity error | Max total increments |
|---|---:|---:|---:|---:|---:|
| Single midpoint | 4 | 0 | 0.186571 | 0.623106 | 1 |
| Swept tier 1 | 0 | 1 | 0.003314 | 0.012247 | 12 |
| Swept tier 2 | 0 | 1 | 0.000816 | 0.002947 | 21 |
| Swept tier 3 | 0 | 1 | 0.000206 | 0.000737 | 40 |
| Swept tier 4 | 0 | 1 | 0.000052 | 0.000185 | 81 |

The reference's maximum 8192/32768-step disagreement was 3.11e-8 in position and 9.05e-8 in velocity. All tiers stayed below the 2000-increment cap. The maximum energy ledger, momentum and angular momentum residuals were 2.00e-15, 4.47e-16 and 1.95e-16. Combined rotation and Galilean boost yielded maximum position/velocity residuals of 4.13e-15 and 5.55e-15. The fixed-flight integral disagreed by at most 7.61e-12 between composite 8-point Gauss and independent midpoint integration. Fixed-path work can differ materially from the physical dynamic result. For example, the minor close fixture gives constrained-work 0.04569 and integrated dynamic work 0.01354.

The false classification occurs at the preregistered 1e-10 work cutoff. Reference work for the weak near-tangent encounter is 6.88635e-11 and the moving method records 1.03226e-10. Both motions have a real positive-work contact. A single tiny swept interval in every capped tier overshoots the cutoff by finite quadrature error. Exact tangent, near-tangent geometric miss, in-radius subthreshold and exact sound threshold cases all remained inactive. Refining maximum active-step size alone leaves the weak interval as one step. A materially different follow-up would refine or integrate the shape of the short clipped contact itself, while applying any dynamic impulses at their actual positions and retaining momentum/energy checks.

## Reproduce

Run `node run.mjs > replay.json` after extracting. The archive includes the exact verified EXP-0268 numerical helper source used for the reference and common diagnostic constants. The re-run produced byte-identical raw reports. Model and code-unit accuracy here provide numerical evidence for a swept pair operator only. No wider engine performance, realism or SFR claims are implied.
