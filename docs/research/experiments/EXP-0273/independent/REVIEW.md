# Independent EXP-0273 inherited gas-force review

All fifteen frozen EXP-0252 source hashes matched after stripping the one private capture export. In a separate source copy, the EXP-0252 diagnostic snapshot-step field confirms all nine archived rows exactly. The independent recapture traverses each gas metadata block, confirms role 3 and matching progenitor ID, checks that the blocks are a contiguous suffix after 3,744 stellar tracers, and exports each archived state at the full native block stride. All three presets have 400 gas tracers per progenitor. Their primary mass is 1, and secondary mass is exactly .96, .92 and .18, respectively, matching the live q used for per-tracer force conversion.

| Preset | Stored indices | Actual solver steps |
| --- | --- | --- |
| Antennae | 0, 50, 85 | 0, 247, 526 |
| Mice | 0, 52, 87 | 0, 208, 487 |
| Minor | 0, 60, 95 | 0, 119, 398 |

A separate JavaScript force implementation uses each stored Float32 position, left-to-right Float32 moment accumulation, the native flattened 28³ grid and core midpoint, dz/dy/dx visit order, the strict tail and cell-mass inequalities, and the native force arithmetic order. It agrees with NumPy per-particle acceleration to 3.24e−14 maximum absolute across original and analytically rotated states. All outer and nonzero-acceleration counts agree. Force and torque fractions agree to 3.89e−16 and 1.50e−15, respectively. Casting rotated positions/cores back to Float32 changes force and torque ratios by at most 1.65e−6 and 5.21e−7. The archived rotation intentionally uses analytical Float64 rotation of captured Float32 states. Native storage precision is a separate sensitivity control.

The inherited force term has a nonzero aggregate at every measured snapshot. Original orientations span 1.18–28.21% normalized net force, 2.71–38.46% normalized net torque and 0.00299–0.63174 COM acceleration in solver units. The ratios use sum of local magnitudes as their denominators, so they describe cancellation of the isolated term, rather than fractional departures of the live galaxy trajectory or relative host force. Torque is taken about instantaneous gas COM and would depend on the reference origin when net force is nonzero. Outer counts include boundary-excluded targets. At the final Antennae, Mice and minor samples those counts include 84, 104 and 23 out-of-interior tracers, respectively.

The first snapshots are pre-kick and odd selected steps 247 and 119 and odd last step 487 do not execute the gas kick under its every-second-step schedule. All rows reevaluate the instantaneous force at a stored state. None reproduces a realized velocity delta, drift, gas-plus-host conservation outcome, or torque along the trajectory. The separate exact reciprocal force is a comparator with different scope and no tail-only eligibility. Its conservation closure is valid within that model.

Replay the force witness with node inherited-review.mjs PATH_TO_STATES_JSON, then python3 verify.py PATH_TO_EXP0273. The recapture uses capture-review.ts under an isolated source export containing EXP-0252's diagnostic-only snapshot field. No GPU, protected data or shared source edits.
