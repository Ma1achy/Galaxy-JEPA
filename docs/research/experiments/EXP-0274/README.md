# EXP-0274 — shape quadrature in swept contacts

Decision: the locked adaptive moving-contact screen passes for all nine fresh cases and for the separately reported retrospective boundary diagnostic. It evaluates the softened reciprocal pair law only. No simulation production path, GPU, pressure, gravity, detector, or astronomical measurement was used.

## Method

During each EXP-0270 swept contact block, use the parametric coordinate u in [0,1] and t(u) = h (3u² - 2u³). This makes the mapped elapsed-time Jacobian vanish at both endpoints and keeps it nonnegative everywhere. The two-node and four-node Gaussian rules estimate the work integral, including the Jacobian. Adaptive subdivision is controlled by absolute-plus-relative criterion 2e-13 per unit interval plus 0.002 times the local estimate. The tested maximum recursion depth is five. We also evaluated fixed direct-time midpoint and Gaussian rules against a separate fixed-flight quadrature. The shape mapping changes the numerical coordinate, not the softened kernel or threshold.

The dynamic rule applies each scheduled impulse at the actual moving pair positions and uses the corresponding positive quadrature duration. Its positions evolve under all earlier node impulses. Each kick has equal and opposite central impulses and records the exact reduced-mass loss for its before-and-after closing speed. Drift preserves linear and angular momentum. The accrued node durations sum to their time blocks to rounding. A separately integrated moving relative ODE gives the nonlinear reference. The difference between the evolving trajectory and the prescribed straight-flight trajectory measures the effect of velocity changes during contact as well as quadrature error.

## Results

| Control | Nonlinear RK4 work | Prior swept midpoint work | Adaptive work |
|---|---:|---:|---:|
| Retrospective weak grazing | 6.8863514e-11 | 1.0322631e-10 | 6.8863652e-11 |
| Fresh grazing west | 6.4601802e-10 | 9.5758735e-10 | 6.4601572e-10 |
| Fresh weak grazing east | 2.2905171e-13 | 3.4335428e-13 | 2.2817386e-13 |
| Fresh near-sonic positive | 1.6591528e-9 | 1.6591528e-9 | 1.6591528e-9 |
| Fresh fast crossing | 0.21383231 | 0.21387519 | 0.21383239 |
| Fresh unequal-mass oblique | 0.025418103 | 0.025420136 | 0.025418189 |

Four fresh geometric or subthreshold negatives produced zero work in both arms. All fresh controls screened above/below the unchanged 1e-10 cutoff identically to the reference. The old midpoint baseline also classified the nine fresh controls correctly. Resolution of the previously demonstrated misclassification is retrospective only. Continuous errors and conservation provide independent quantitative evidence.

For the retrospective case, the fixed-flight midpoint predicts 1.0322642e-10, direct four-node Gaussian 6.8863751e-11, mapped adaptive 6.8863750e-11 and converged fixed-flight oracle 6.8863751e-11. The difference between the fixed-flight and true coupled results is much smaller than the midpoint error in this weak encounter. In the fresh fast crossing the fixed-path work is approximately 0.23383503, while the coupled work is 0.21383231. This larger difference remains even with converged straight-flight integration. Direct fixed four-node Gaussian already solves the retrospective fixed-path shape accurately. The mapped adaptive moving method is certified here as a working candidate; its mapping and added evaluations do not yet have a demonstrated efficiency advantage.

Across all fresh cases, worst final position and velocity errors are 1.662e-6 and 3.288e-6. Maximum RK4 reference disagreement between 8192 and 32768 intervals is 6.442e-8 in position and 2.059e-7 in velocity. Maximum measured adaptive ledger residuals are 4.053e-15 kinetic, 1.111e-15 linear momentum and 3.360e-16 angular momentum. Rotation and boost yielded maximum position/velocity residuals 1.021e-15 and 2.816e-15. We saw no integration-operation cap or quadrature-depth hits. Maximum actual quadrature force-node measurements were 368 per encounter, and maximum candidate power probes were 552. The retrospective controlled motion used 24 force-node measurements and 66 candidate power evaluations. No runtime or production throughput is inferred.

## Reproduce

Run `node run.mjs > reproduction.json` in the unpacked directory. The archive retains the pinned reference and swept-control scripts, preregistration and all raw evidence. A clean replay produced byte-identical reports. Independent future comparison of direct and mapped quadrature on the moving mechanism is appropriate before incurring the mapping's cost. Interactions between many moving contacts, the larger inherited merger physics constraints, and observational validation remain untested.
