# EXP-0149 · Held CPU diagnostics of native arm point placement

This diagnostic uses the exact EXP-0067 source archive, EXP-0080 camera and optical projection, and EXP-0094 packed source arrays. It verifies all 51 archived source hashes before adding a private sidecar to three generator branches. Replaying the real generator and scheduler reproduces all independent EXP-0072 and EXP-0094 macro, base and LUT hashes. The camera holds 26,000 base point records and zero dynamic source records for each of seeds 7, 628 and 941. The sidecar verifies the exact packed seed ordinal, planar centre and age through the generator's f64 to f32 to f16 packing. An initial JSON camera matrix check distinguished signed zero. The replay compares numerical camera entries after normalizing those serialized zero values and preserves exact binary catalogue checks.

The new signed native EXP-0147 point selector is the full POINT_STAR archetype. For these archived settings its F814W Y plane exactly matches EXP-0098's explicit base-camera-only F814W plane for each seed. The active base source slots at those poses are 41,719–67,718 in the full scene and 0–25,999 in the base buffer. The native signed campaign assigns 15.07–15.87% of full F814W to this family. This scope applies to the documented 1× camera and does not extend to arbitrary near camera cases with dynamic stars.

## Held comparisons

The exact source positions are deprojected using the archived rotation and 22° inclination. Distances use the two archived nearest continuum tracks. The eligible cohort is restricted to projected-and-track deprojected 65–125″ and within 20″ of a track. The age labels are packed model ages. The 2″ core is an added local discriminator and the 6″ corridor and 12–20″ sides retain the earlier geometric conventions. The pair distance of 2.5″ is measured back in sky coordinates, or about 104 pc at the adopted distance. It is a weighted spatial coincidence measure and has no catalogue detector completeness.

Each permutation uses bins of packed log age 0.25 dex, radial distance 5″, nearest arm and generator branch. The fixed-position control permutes full F814W weights within each bin and a separate equal-weight control keeps its total. The position control permutes only radial assignments within the bins, preserving their exact radial multisets, individual angular residuals relative to the same nearest arm, and the full weights. This destroys only a narrow form of along-arm radial arrangement. It does not test the deepest geometric assumptions, all possible phase models or extinction. Each permutation uses 32 deterministic draws, with p10/50/90 as sensitivity summaries and no statistical population confidence claim.

| Young <10 Myr quantity | Seed 7 | Seed 628 | Seed 941 |
| --- | ---: | ---: | ---: |
| Within 2″ core by number | 24.4% | 27.2% | 21.7% |
| Within core by F814W weight | 22.2% | 32.4% | 19.2% |
| Within core by shuffled weight median | 24.0% | 28.6% | 21.7% |
| Original/position-shuffle median close-pair count ratio | 1.034 | 1.042 | 1.041 |
| Within 2.5″ of macro cluster by number | 25.6% | 46.6% | 52.7% |
| Corresponding position-shuffle median | 24.6% | 46.0% | 52.1% |

Luminosity weighting changes local leverage. It does not increase the young core fraction consistently across these seeds. Analytic-arm placement supplies 44–79% of young core points and shared-hub placement supplies the balance. The absolute analytic-arm angular jitter median is around 0.054–0.057 radians about its own arm phase. The median shared-hub angular jitter is 0.028–0.030 radians about its center, with larger cross-arm differences because hub centers can lie off the main fitted track. The held spatial permutations reduce close-pair counts only modestly. Flux-weighted close-pair and cluster associations vary with seed. Near-cluster number fractions lie at or within the p10–p90 position-shuffle interval. A shared generator mechanism is established from source because each population samples the same hub catalogue, but a one-to-one parent connection or physical H II association is unresolved.

The sidecar found |Pearson r|≤0.020 for temporary placement-time versus packed age in both recorded branches. Base-source placement drift uses 3–39 Myr for hubs or 4–42 Myr for analytic arms drawn from the first hash lane. The SSP age is sampled later using a different derived draw. Macro young cluster hub placement, by contrast, derives its clock from that branch's assigned age. This is a measurable distinction in the model. Correlation alone neither measures drift causality in nature nor establishes that coupling ages improves the renderer.

## Observational anchor and next action

The already approved EXP-0090 M51 SINGS I/R comparison uses a 2.5″ common PSF and the same two 65–95″ and 95–125″ windows. Its nominal compact arm counts per usable primary kpc are 0.67 and 0.38 for I, 1.35 and 0.50 for R, versus 3.68–5.15 and 4.40–5.26 for the three F814W synthetic images. These are image residual peak counts and should not be compared directly against the model's projected packet or pair number. The held data provide regional comparison and support an unresolved difference. No observed age-selected source labels, real packet luminosity function or within-complex covariance were inferred. The earlier EXP-0100 kernel variants and EXP-0103 residual family masks do not identify a specific phase, luminosity or geometry repair. No observational pixels or HOLDOUT were opened.

A separate mechanical CPU experiment should keep all packed ages, spectra, budgets, slots, source draws and older records unchanged, then reroute only a young analytic-arm source's drift phase from the temporary clock to its final packed age. Use the identical sampled radius, birth/shock phase, arm assignment and jitter, hold the packed line-of-sight coordinate, and apply the candidate after population selection. Compare stock/off identity and known zero-age/zero-drift phase controls before interpreting matched radial and projection statistics. Shared-hub, old, diffuse and other families should first remain exact. This intervention tests sensitivity and does not assume better realism. Real age-sensitive resolved reference validation remains a separate requirement.

## Replay

Prepare a pristine copy of the archived EXP-0067 `web` tree in `probe/web` with the matching Node dependencies. `stage.py` compares both trees to the source hash list before changing only private sidecar instrumentation.

```sh
python3 stage.py /tmp/rosse-exp0067/control
node replay.mjs > cpu-replay.json
.venv/bin/python witness.py > report.json
python3 verify-native.py > native-selector.json
```

The last command needs both local raw render archives and the pointers documented in the script. The witness uses the archived EXP-0094 packed catalogue and its existing decoder, and the exact EXP-0067 continuum tracks. The raw .f64 sidecars are addressable by the checksums in `cpu-replay.json`. Keep them in the local `native_arm_point_placement` archive. No GPU was used and no tracked files were modified.

The input names prefixed with `exp` refer to archived experiment outputs. Copy them into the scratch replay directory using the recorded input mapping.

- `exp0072-reference.json` [source](../EXP-0072/results.json)
- `exp0080-reference.json` [source](../EXP-0080/manifest.json)
- `exp0090-dev-report.json` [source](../EXP-0090/report.json)
- `exp0094-inputs.json` [source](exp0094-inputs.json)
- `exp0098-reference.json` [source](../EXP-0098/output-manifest.json)
- `exp0147-reference.json` [source](../EXP-0147/report.json)
