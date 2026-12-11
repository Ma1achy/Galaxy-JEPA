# EXP-0278 — moving three- and four-body contact coupling

Decision: the preregistered tight-tier gate fails. All 24 orderings of two four-body groups hit the fixed 4,000 loop-plus-live-check cap. The next-coarser locked tier completes all 84 fixture/order combinations with correct work classification and final reference errors below 1e-3. The remaining finite-order differences and operation requirements limit this to a diagnostic. No production, pressure, gravity, GPU, or observations were used.

## Shared physical operator and independent reference

All physical IDs are fixed across permutations. The schedule builds ballistic windows from common current positions and velocities. If none is active, it advances to the earliest predicted entry. If contacts are active, it clips the next block to the earliest relevant entry or exit and the locked time and travel caps. At actual four-node stage positions, the serial loop recomputes geometry, approach speed and threshold for every pair with the current velocities. Earlier impulses can change the eligibility of later pairs. The next block rebuilds all windows. Old root predictions affect step lengths only. No previous geometry or eligibility authorizes a new impulse.

The independent reference evolves joint positions and velocities with simultaneous accelerations in RK4 stages and integrates physical work by unordered pair ID. The maximum 8192/32768 reference discrepancy is 2.02e-7 in position and 5.83e-7 in velocity. Maximum reference energy-ledger residual is 4.69e-14. The physical law is the softened, thresholded pair approximation from EXP-0268. The source is extracted from the archived diagnostic drivers and is not an installed merger feature.

## Outcomes

| Tier | Time / path cap | Passing fixture/orders of 84 | Max position error | Max velocity error | Max within-fixture velocity spread |
|---|---:|---:|---:|---:|---:|
| 1 | .028 / .04 | 78 | .002895 | .003384 | .006761 |
| 2 | .014 / .02 | 78 | .001465 | .001712 | .003412 |
| 3 | .007 / .01 | 84 | .000736 | .000861 | .001721 |
| 4 | .0035 / .005 | 36 | 1.532202 | .276136 | .000863 |

Tier 4 maxima include incomplete trajectories scored against the final reference state and should be read as budget failure evidence. Fast oblique and coupled grazing four-body cases stop near t=.23633 of .54 and t=.42678 of .62, respectively. For fully completed trio and quiet four-body cases, tier 4 gives worst velocity error .000432 and worst cross-order spread .000863. The mediated near-threshold trio remains the most order-sensitive completed case. Its group spread broadly halves with halved steps, consistent with a finite serial splitting effect. Different slot permutations are not physically interchangeable at finite steps.

At tier 3, stale root-plan disagreements total 42 planned assertions that were no longer valid and 21 interactions appearing despite their absence from the old plan. Three actual node-level eligibilities are activated by earlier same-node impulses when compared with the pre-node snapshot. Tier 4 tallies 13 reversals from initially valid to invalid and three same-node activations. No stale predicate drives the accepted impulses. In quieter fixtures the recomputation confirms the planned status even when velocities change.

At tier 3, the 84 permutations total 27,816 four-node stages, 153,720 live pair checks and 40,659 accepted impulses. There are 39,060 root queries and 7,069 scheduling loops. Each raw record separately counts duplicate pre-node checks used solely for attribution. These instrumentation checks and root queries are not charged against the 4,000 loop-plus-live-check cap. Operations do not estimate runtime or native throughput.

Maximum kinetic, linear momentum and angular momentum ledger discrepancies across all tested runs are 3.85e-14, 8.89e-15 and 3.34e-15. Applying a common boost and rotation changes computed motion by at most 2.90e-14 in position and 1.91e-14 in velocity after undoing the transformation. The initial diagnostic applied the full requested time to its boost undo even for capped trajectories. The archived final diagnostic uses each run's elapsed time and verifies matching clocks. It preserves all candidate state, outcomes and stages, and still reports truncated trajectories as failures.

## Reproducibility

Run `node run.mjs > replay.json` in the extracted directory. The archive contains both exact dependency scripts, preregistration and full raw evidence, including the earlier diagnostic's matching trajectory records. The final raw verification replay was byte-identical. A lower-cost candidate would need to retain refreshed shared-node contact decisions and conservation while reducing all-pair checks. It would need its own locked controls and separate scientific evidence for applying any change to the existing merger.
