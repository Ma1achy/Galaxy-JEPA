# EXP-0276 — direct fixed and mapped adaptive quadrature

Decision: both candidates pass the preregistered moving-pair screen. The direct fixed four-node rule is the lower-count candidate for subsequent moving-contact studies. No wall time, production performance, large-N force coupling or astrophysical realism was measured.

## Controlled comparison

The two arms share the same swept entry/exit equations, softened pair kernel, strict activation threshold, source and target cap, physical impulse order, actual evolving positions at each impulse, and exact work and conservation accounting. Both integrate only the supported active window within the same 0.0035 time and 0.005 code-length caps per contact block. The two four-node quadrature coordinate schedules are compared directly. The fixed rule schedules nodes and positive weights directly in time. The mapped rule chooses four or more scheduled nodes via a two/four-node shape estimator in its endpoint-smoothed coordinate. The direct arm omits unused frozen-flight estimator evaluations, and both arms separately count actual local-contact evaluations and applied impulses.

Ten fresh held controls cover positive and weak grazing, geometric-only grazing, exact tangent, subsonic and near-sonic cases, fast crossing, low mass ratio, and intragalaxy cases. Five fresh cases exceeded the prescribed work threshold. Every classification matched the independent 32768-step ODE reference. Reference agreement with 8192 steps was at most 1.06e-7 in final position and 4.24e-7 in velocity. The old clipping-edge case is reported separately and did not influence acceptance.

## Fresh held measurements

| Quantity | Mapped adaptive | Direct fixed four-node |
|---|---:|---:|
| Actual local-force node evaluations | 1,096 | 960 |
| Accepted impulses | 1,091 | 960 |
| Frozen shape power probes | 1,848 | 0 |
| Root/contact loop operations | 253 | 253 |
| Free advances | 13 | 13 |
| Shape refinement decisions | 34 | 0 |
| Max final relative position error | 1.957e-6 | 1.154e-6 |
| Max final relative velocity error | 4.192e-6 | 2.473e-6 |
| Max absolute work error | 8.215e-7 | 7.092e-7 |

The fixed rule reduces actual force-node evaluations by 12.4% and accepted impulses by 12.0%. Combining counts as unweighted events, force-node evaluations plus frozen power probes fall 67.4%. These distinct operations can have different cost. The counts exclude quadrature arithmetic, extra allocations, root arithmetic, and differences in generated code. They cannot imply elapsed time or production speed.

Both arms were below all operation caps. Across held and retrospective cases, the max angular residual in either arm is below 3.75e-16, max linear-momentum residual below 1.34e-15 and max kinetic-ledger residual below 8.50e-15. Max combined rotation/boost position or velocity residual stays below 5.30e-15. For the retrospective prior edge, reference work is 6.8863514e-11, direct is 6.8863655e-11 and mapped is 6.8863652e-11. The direct rule uses 4 actual force evaluations and no power probes there. The mapped rule uses 24 actual evaluations and 66 probes.

## Reproduce

Run `node run.mjs > replay.json` after unpacking. The package includes the exact archived prior source scripts used for the common swept and reference kernels. The scratch wrapper initially failed when the extracted function could not resolve its assertion import. The wrapper now passes that capability explicitly. The corrected raw run and the verification replay match byte for byte. There were no production edits or GPU execution. Next work can test whether multi-particle event scheduling preserves conservation and uses a practical budget, without conflating numerical accuracy with adding new physical pairs.
