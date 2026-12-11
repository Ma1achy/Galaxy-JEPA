# EXP-0126 · Bounded H II parent transport

This CPU witness tests whether different same-arm tier-3 hubs can materially relieve the two-GMA concentration of EXP-0124 while preserving per-emitter physical attributes. The three DEV seeds replay the archived spiral source with exact packed hashes. The witness only changes azimuth and effective parent in a scratch cylindrical representation. Each candidate retains the original parent with the original emitter ID as provenance. No scene, renderer, image, observation score or production file is generated or changed.

## Selection and control

The intervention applies to macro H II emitters associated with a main-arm hub and in the intrinsic face-on radius range 3.8–5.0 kpc at the EXP-0124 scale of 3.7 kpc per disc scale length. An alternative hub must be on the same arm. Move azimuth by the difference in the original and alternative hubs' phases evaluated at that emitter's age. This preserves the emitter-to-hub relative azimuth, with the emitter's original cylindrical radius and height unchanged.

The alternative hub's radial offset is capped at the smaller of 120 pc and the larger of 60 pc or the original offset plus 35 pc. The allowed hub–emitter plane distance is the larger of 75 pc or the original distance plus 35 pc. The emitter displacement is capped at 120 pc, the local warp displacement at 5 pc and the absolute shock-gate change at 0.10. The permitted azimuthal arc distance from the age-matched arm phase is the larger of the original distance and the smaller of 110 pc or the original distance plus 30 pc. These are conservative synthetic smoke bounds. The distance to the arm here is an azimuthal arc at fixed radius. EXP-0124 reports a different statistic, the linearized normal distance to the arm. The original hub always remains eligible.

Where more than one GMA is reachable, compare local eligible hub weights to a square-root weighting of aggregate eligible mass per GMA, preserving within-GMA weight ratios. Both draws share one deterministic uniform value per emitter and the same candidate ordering. Where only the original GMA is reachable, leave the original hub and azimuth untouched. The matched mass redraw controls for moving to a new conditional selection and is separate from the unmodified baseline.

## Results

| DEV seed | Main-arm emitters with a second eligible GMA | Baseline top-two / hub draws | Mass redraw | Square-root redraw | Support floor for original leading pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7 | 0 / 20 | 20 / 21 | 20 / 21 | 20 / 21 | 20 / 21 |
| 628 | 0 / 53 | 48 / 88 | 48 / 88 | 48 / 88 | 48 / 88 |
| 941 | 62 / 139 | 115 / 139 | 114 / 139 | 114 / 139 | 111 / 139 |

Of seed 941's 115 baseline emitters associated with GMAs 17 and 21, only four can move to another GMA outside that pair. Consequently 111 is also a lower bound on the count in the candidate's two most populated GMAs. Mass and square-root redraws changed GMA assignment for 26 and 29 emitters, respectively. The square-root redraw moved centre positions by a median 65 pc among changed hubs, with a maximum 118 pc. The exact same top-two count under both redraws and the reachable-support floor give no basis to promote the tested local mass perturbation. Transport between the two dominant parents has support, but these choices do little to redistribute occupancy beyond that pair.

Each arm keeps its original curve. The three variants have identical per-seed SHA-256 hashes over emitter IDs, cylindrical radius, height, age, metallicity, intrinsic writer luminosity and packed words from z onward. Maximum error reconstructing radius from Float64 projected positions is below 2e-12 pc. A new Float32 raster input would require separate verification. The report contains changed emitter IDs with source hub/GMA and both candidate assignments. Fixed-parent angular displacement is a separate geometric proxy and cannot test ownership occupancy. It was outside this smoke test.

The luminosities and packed shapes are the baseline emitter payload. The source computes intrinsic weights partly from shock and phase, and some emitters seed bright anchors used downstream. A production intervention would require physically consistent orientation and linked anchors, tests of budget and attenuation, and an approved broader transfer mechanism if changing the leading-pair concentration is the aim. This experiment establishes the support limit for the stated bounds and does not model observed H II density.

## Replay

Run `sh replay.sh GALAXY_JEPA_ROOT ARCHIVED_CONTROL_WEB [EXP0124_REPORT]` with the original EXP-0067 control tree and its installed Node dependencies. The replay emits deterministic JSON to stdout. The default prior report is the tracked EXP-0124 report in the configured photometric worktree.
