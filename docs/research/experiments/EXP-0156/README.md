# EXP-0156 · Preserve the placement clock distribution and change its age ranking

**Decision:** isolated CPU diagnostic. The rank assignment changes where young sources lie within the synthetic arms. The results give mixed support for a clustering change from that assignment. The observational comparison does not resolve it.

## Method and invariants

The EXP-0153 archived source and known-phase sidecar provide the inputs. The SHA-256 of its reproduction archive is `f6864a49759dcbc98bd35243a81613592f560ca1cdf9a0a0356d7ed8b76ee898`. Each seed's source is the independently verified 26,000-record EXP-0094 base array. The 51 source checks and exact stock/off replay are in EXP-0153. EXP-0156 verifies inherited input and off hashes before measurement and verifies the output word comparisons independently in both scripts.

Among the young analytic-arm EXP-0153 selection, partition by original analytic arm and floor of original radius in 5″ units. Rank the original temporary placement times against increasing packed SSP age in each bin. Equal packed ages keep their old clock ordering with source ID as tie breaker. Single-member bins retain their clocks. All bins preserve their exact original temporary-clock multisets. This operation changes rank association while controlling for the clock distribution in each bin. It fixes the original radius and physical birth phase, using the same post-assignment planar rotation as EXP-0153. It preserves sampled angular jitter and the original kinematic function. It neither replaces the clocks with absolute SSP ages nor asserts that either clock scale represents physical drift.

The script validates 118, 117 and 118 bins across the three seeds. It changes 1,847, 1,875 and 1,912 records out of 1,966, 2,004 and 2,041 selected respectively. Every changed record differs only in X and Y and every non-selected record remains byte-identical. The maximum post-pack phase closure error is 5.09e-8 rad and maximum planar radial drift is 2.31e-7 disk scale lengths. Per-point intrinsic F814W amplitude is exactly preserved for all 26,000 records independently of selection.

The same fixed intrinsic 65–95″, 95–125″ and 65–125″ cohorts and archived camera projection from EXP-0153 are used here. The tracks and macro clusters remain fixed. The positional distance to the nearest continuum track is estimated in the archived deprojected XY coordinate convention. Point pairs and proximity to clusters are measured in sky coordinates. The 2″ continuum core and 2.5″ neighbour distances match the preceding CPU diagnostic. Controls are 64 deterministic shuffles of the original temporary clock values within the same arm × 5″ bins, keeping the exact same clocks, source records and F814W weights. Each held cohort independently verifies that its relevant bins retain the clock multiset.

## Results

| Combined intrinsic 65–125″ cohort | Seed 7 | Seed 628 | Seed 941 |
| --- | ---: | ---: | ---: |
| Count | 789 | 798 | 813 |
| Median sky displacement | 12.73″ | 11.84″ | 12.73″ |
| 2″ core count stock → rank | 21.29% → 28.39% | 28.20% → 30.70% | 19.56% → 26.69% |
| 2″ core count shuffle p10–p90 | 25.10–28.35% | 27.23–30.45% | 25.46–28.01% |
| 2″ core F814W stock → rank | 19.54% → 26.46% | 34.79% → 35.05% | 21.12% → 23.53% |
| Macro cluster proximity by count stock → rank | 21.29% → 20.91% | 36.47% → 35.34% | 40.96% → 41.94% |
| Point pairs within 2.5″ stock → rank | 0.300% → 0.290% | 0.302% → 0.304% | 0.342% → 0.316% |
| Point pairs within 2.5″ shuffle p10–p90 | 0.267–0.289% | 0.270–0.293% | 0.280–0.304% |

Core count rises across the fixed cohorts relative to stock. The combined cohorts place two candidate core fractions above their fixed-clock shuffle p90 by 0.038 and 0.251 percentage points and one inside. Fractions of close pairs exceed shuffle p90 by about 0.001 to 0.012 percentage points, while they fall relative to stock in two of the three cohorts. Relative to the direct age-clock substitution in EXP-0153, the rank-preserving intervention produces a much smaller shift in pair count. Cluster proximity varies by seed and radial window. Its weighted statistics contribute no stable cross-seed increase. The archived shuffle draws describe sensitivity under one conditional randomization and do not represent population confidence intervals. Multiple inspection endpoints, only one archived camera family, and three related seeds limit inference.

## Independent observational evidence and acceptance

The existing approved EXP-0090 SINGS M51 I/R comparison measures archived image residual peak densities under a common 2.5″ PSF. In the 65–95″ and 95–125″ windows it gives I-band counts of 0.67 and 0.38 per usable primary kpc and R-band counts of 1.35 and 0.50, versus 3.68–5.15 and 4.40–5.26 for archived Rosse F814W images. This is a measurement of image peaks. The projected, intrinsic CPU catalogue results cannot be substituted for that measurement. The archived images provide no labels for individual stellar ages in these cohorts. No new GPU rendering, optical transport, real observations, protected data, or tracked files were accessed or changed for this diagnostic. A new placement law would need an observationally anchored physical age–phase relation, and a rendering experiment with both resolved image peak and broader observational gates. The reproductions here justify preserving the stock baseline.

## Replay

Extract this archive and its EXP-0153 dependency into separate directories. Keep the archived EXP-0094 inputs, decoder and EXP-0067 continuum track files available. With NumPy, SciPy and Astropy installed, run these commands from the extracted EXP-0156 location.

```sh
python rank.py --prior /path/to/extracted/EXP-0153 --packed /tmp/rosse-exp0094 > intervention.json
python metrics.py --packed /tmp/rosse-exp0094 --tracks /tmp/rosse-exp0067 > metrics.json
```

The sidecar stores each selected record's original quantities along with its rank-assigned clock and differential rotation. The report JSON preserves every shuffled metric draw and all endpoint orderings.

The portable input manifest is already recorded in [EXP-0153](../EXP-0153/exp0094-inputs.json). Copy it to the scratch replay directory as `exp0094-inputs.json`. The raw arrays remain in the ignored `young_rank_clock_coupling` archive.
