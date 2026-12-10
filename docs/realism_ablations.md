# Realism Ablation Studies (`docs/realism_ablations.md`)

Per `docs/realism_goal.md` (`## Scientific workflow extensions §1`), every 3 milestones we switch off each toggleable physical/morphological module or mechanism individually on the identical `DEV` sample, re-run the quantitative metric suite, automated physics validator, Mode A detail suite, and `DEV` feedback judge, and record the deltas below.

> **Epistemic caveat:** An ablation measures a mechanism's importance **within our procedural splat radiative model**; it does **not** prove that the mechanism uniquely explains real galaxies (observational degeneracies between geometry, SFH, and dust RT remain). All conclusions must be worded accordingly.

## Toggleable Modules & Mechanisms Registered for Milestone 3 Ablation Sweep
| Module / Mechanism ID | Toggle / Config Flag | Flux Redistribution Invariant (`≤ 1.5%` drift) | Scheduled First Full Sweep |
| --- | --- | --- | --- |
| `hii_nebulae` | `params.enableHiiNebulae = false` | Verified `0.0000%` stellar $r$-band drift (`physics_validator.py`) | Milestone 3 |
| `star_clusters` | `params.enableStarClusters = false` | Verified `0.0000%` stellar $r$-band drift (`physics_validator.py`) | Milestone 3 |
| `camera_starfield_octree` | `params.enableCameraStars = false` | Verified `0.0000%` stellar $r$-band drift (`physics_validator.py`) | Milestone 3 |
| `fractal_dust_network` | `params.enableFractalDust = false` | Verified `0.0000%` stellar $r$-band drift; removes dust absorption & DL07 IR re-emission | Milestone 3 |
| `volumetric_inscattering` | `obs.volumetricScattering = 0.0` | Pure extinction without Draine (2003) / Hillaire (2015) scattered light | Milestone 3 |
| `crepuscular_godrays` | `obs.godRayStrength = 0.0` | Disables Tier-B 3D halo shaft march while keeping splat RT intact | Milestone 3 |
| `cloudy_nebular_lines` | `dustOrNeb = 0` (`f_neb = 0` on `<10 Myr` SSPs) | Tests Balmer Hα/[O III] emission-line contribution to spiral arm colour & UV-Hα scaling | Milestone 3 |
| `density_wave_arm_offsets` | `kin.dustPhaseRad = 0, hii_downstream = 0` | Co-locates dust, H II, and OB stars on arm spine to test Roberts (1969) phase ordering | Milestone 3 |

## Recorded Ablation Runs
_First full ablation matrix scheduled at Milestone 3 (`docs/realism_reports/milestone_3.md`)._
