# EXP-0268 — moving contact screen

Decision: reject both preregistered phase gates. Local conservation and threshold implementation pass. Missing active intervals makes a single midpoint unreliable. Fixed subdivision through 128 intervals removes misses on these fixtures but leaves one velocity error outside the locked threshold.

The diagnostic used softened relative drag with near-center taper 0.006 h_R, outer radius 0.22 h_R, and the old inner degeneracy exclusion. Frozen-midpoint drift-kick-drift evolves both particles. An independently derived relative-coordinate ODE integrates acceleration, physical kinetic work, and the time integral of the thresholded speed-squared proxy. Rotation and common velocity boost are checked by recomputing every split run. No gas pressure, gravity, orbit, radiance, GPU or production modifications participate.

| Substeps | Missed active contacts | False active contacts | Worst position error | Worst velocity error |
|---:|---:|---:|---:|---:|
| 1 | 4 | 0 | 0.306035 | 0.572983 |
| 2 | 2 | 0 | 0.170584 | 0.331082 |
| 4 | 2 | 0 | 0.445893 | 0.843834 |
| 8 | 2 | 0 | 0.170584 | 0.331082 |
| 16 | 0 | 0 | 0.064031 | 0.129098 |
| 32 | 0 | 0 | 0.024776 | 0.048679 |
| 64 | 0 | 0 | 0.003973 | 0.007798 |
| 128 | 0 | 0 | 0.000864 | 0.001705 |

The one-step miss in the fast short crossing sampled wholly outside the interaction radius. Three further misses sampled inside but after the thresholded approach interval. RK4 4096/16384 differed at most 1.92e-7 in position and 3.88e-7 in velocity. The continuous work closes with kinetic loss within 2.61e-15. The maximum exact split kick-energy difference was 6.32e-16 and integrated split-work mismatch 4.45e-16. Momentum drift was at most 2.23e-16 and angular drift 2.10e-15. Rotation and boost position residual was at most 2.05e-14.

For the short crossing, reference mechanical loss is 0.227033 and the 128-step loss 0.227611. The independently integrated time-weighted speed-squared proxy is 0.103767 and the split value 0.105990 in its own units. The raw accumulated speed-squared quantity at 128 steps is 22.6113. Time weighting defines an integral with a convergence target. It does not calibrate that proxy as kinetic energy or an astronomical observable.

A derived ballistic eligibility witness finds an active interval for all five positive fixtures and none of the three negative fixtures. It correctly distinguishes geometric occupancy from thresholded encounter. It preserves the original report and has no impact on the tested dynamic paths. Ballistic interval exit differs from true nonlinear exit, most visibly in the roughly 0.05 time-unit difference in the minor-ratio fixture. The exact fixture and tolerances were set before evaluation; a scoped swept-contact test remains appropriate.

Run `node run.mjs > replay.json` from the unpacked directory. The replay with the independent interval diagnostic yielded byte-identical evidence. `primary.json` contains the first locked run, and all reference and split path fields match `report.json`. All coordinates, velocities, work measurements and bounds use code units. This material validates numerical behavior only.
