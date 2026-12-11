# EXP-0124 · Why the synthetic H II centre arcs are short and narrow

This CPU-only witness replays the exact archived EXP-0067 source with an in-memory parent and child trace. All 51 source hashes verify. Recording group choice and phase leaves each baseline packed buffer byte-identical to the independently exported EXP-0122 baseline. No production source file, renderer, raster or science product changes. Only the three known synthetic DEV seeds are measured. The M61 optical selection from EXP-0122 is reused to confirm the result under its single displayed mask phase.

## Source mechanism

The spiral and shock functions determine the underlying arm phase. Main-arm tier-2 and tier-3 group descendants change radius using along-arm offsets, then recalculate the shock phase at their new radius. Their transverse offsets are small. A macro H II emitter adds an age-dependent phase and small local offsets around its assigned tier-3 hub. The original tangent and normal factors are 1.48 and 0.64, with additional Gaussian terms.

The mass-weighted tier-3 CDF determines how often an emitter draws from a parent hierarchy. Nine hubs inherit each giant molecular association (GMA) assignment. Repeated parent draws can populate adjacent positions on an arm and leave longer stretches empty. The direct spiral and spur placement branches have different importance by seed.

| Seed, 3.8–5.0 kpc face-on | Macro H II centres | From tier-3 hubs | Two most populated GMA parents | Median main-arm normal offset |
| --- | ---: | ---: | ---: | ---: |
| 7 | 48 | 21 | 20 of 21 hub draws | 36 pc |
| 628 | 104 | 88 | 48 of 88 hub draws | 23 pc |
| 941 | 156 | 139 | 115 of 139 hub draws | 38 pc |

The offsets use each main-arm child's actual radius and the local inherited phase derivative. The 90th percentiles are 65–95 pc. Branch and spur parents do not enter this normal-offset statistic. Seed 7 also has 18 direct-arm and nine direct-spur centres. Seed 628 includes 35 hub draws whose parent is a spur. Seed 941 has 74 and 41 emitters from GMA parents at 4.532 and 4.470 kpc and shock phases of 80.01° and 77.61° on the same arm. Those groups account for most of the dense short ridge in the plotted mask, even though the analytic arm continues beyond it.

## CPU controls

All controls retain the exact global arm curves, parent sites, route threshold for each emitted ID, emitter count and non-hub positions. Regenerating the geometry can alter intrinsic light weights through existing position-dependent terms. These are geometry tests only.

1. Isotropize the H II emitter's final tangent and normal draws using the geometric mean of inherited axis factors for each term. Hub identity is exact. Median absolute local tangent and normal amplitudes change from 46/26 to 33/35 pc in seed 941. Its two dominant parents still contribute 115 draws, while the narrow arc persists.
2. Temper GMA mass weights with a square root only where multiple parents exist in the same inherited mode, arm and 0.30-disc-scale hub-radius bin. Keep the per-emitter original stratum and within-parent relative weights, using the same uniform draw within that stratum. The top-two share in seed 941 falls from 83% to 74% (115/139 to 99/133), with median normal offset 38 to 37 pc. Seed 628 falls from 55% to 47%. Seed 7 remains about 95%. The constrained change partially reduces concentration.
3. Uniform tier-3 sampling is a broad stress. Seed 941's top-two share falls to 36/81 while its intrinsic annular count drops from 156 to 98. Seed 628's hub spur membership also changes substantially. This shifts where arm and spur activity falls.

The figure uses the fixed EXP-0122 mask orientation. Black markers are direct or non-hub emitters and colours track GMA membership within each seed. The fixed-mask baseline counts (37, 97, 154) reproduce EXP-0122. The short high-density arcs survive when only the final local offsets change. Their occupancy can shift when parent draw weights change, while local phase alignment persists.

## Minimal hypothesis and limit

Narrow shock-aligned support and skewed draws among nearby parent groups together explain the dense short arcs in these controls. A minimal follow-up could vary parent occupancy within the same arm and narrowly fixed radial support while preserving emitter IDs, age and metallicity, radial and vertical coordinates, and the total line budget. Verify phase geometry, local kernel covariance and unrelated source classes before interpreting any effect. The constrained temper gives a modest and seed-dependent result and does not justify a generator change. The study establishes neither performance nor MUSE-segmented Hα region density.

The M51 LEGUS–PAWS crossmatch finds only a weak, statistically insignificant trend toward higher star-cluster multiplicity in more massive clouds. It also reports association properties by environment. Treat the mass dependence as a calibration question and account for optical selection before relating detected star clusters to synthetic H II emitters. [Grasha et al., §4.1.3 and Table 1](https://doi.org/10.1093/mnras/sty3424)

## Replay

Run replay.sh with the Galaxy-JEPA root and archived EXP-0067 control web directory, followed by the EXP-0122 and EXP-0119 replay directories and the optional worktree. The archived web directory must match the EXP-0067 SHA manifest and have its existing Node dependencies. The workspace Python environment provides NumPy, SciPy, Matplotlib and AstroPy. The traced source IDs and raw positions stay in scratch and are excluded from the lightweight artifact manifest. The report records their digest.
