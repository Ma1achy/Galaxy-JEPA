# EXP-0128 · Widening birth-cloud support along fixed spiral arms

A source-matched CPU experiment tested whether the existing main-arm giant molecular association (GMA) hierarchy could occupy more arm length while preserving cross-arm width and intrinsic source budgets. A 25% stretch in the tier-2 along-arm draw widened the hierarchy and kept the H II and OB luminosity budgets. It enlarged the largest empty intervals of two dominant associations. The tested hypothesis does not qualify as an arm-continuity fix.

## Physical and observational scope

CO clouds in M51 vary with their arm, interarm and nuclear environments. The extinction-based catalogue also finds distinct populations and a radial decline in surface density along the arms. A wide span and gaps between subgroups are plausible. Neither observation motivates imposing a regular spacing or a universal scale factor on existing subgroups. [Colombo et al., PAWS](https://arxiv.org/abs/1401.1505) · [M51 extinction cloud survey](https://doi.org/10.1093/mnras/stad3327)

The M51 LEGUS analysis finds hierarchical young-cluster structure and age-dependent molecular-cloud association. Its test of cloud mass against cluster multiplicity finds a statistically insignificant positive trend. CO and Hα ridge offsets also depend on the tracer and show substantial scatter. The geometry experiment therefore retains the existing synthetic arm backbone, environment classes and population weights. The papers give physical context for the perturbation, with no numerical calibration of its size. [Grasha et al., §§4.1–4.2](https://academic.oup.com/mnras/article/483/4/4707/5253616) · [Louie, Koda and Egusa](https://doi.org/10.1088/0004-637X/763/2/94)

The existing M51 SINGS DEV measurement uses continuum-fixed arm tracks and a 2.05″ common beam in its smallest PSF case. At the adopted 8.58 Mpc, its three radial strata give 315–598 pc projected fitted I-band widths and 433–538 pc continuum-subtracted narrowband widths. These are stacked brightness profiles. The narrowband contains a line blend. The existing M61 control retains 420 quality-cut centroids in the common 3.8–5.0 kpc window, of which 292 carry an arm label. Its nominal MUSE PSF is 64.3 pc and the median arm-labelled sky-plane separation is 149 pc. Segmentation completeness and a matched forward detection operator remain unverified. Both controls concern apparent tracer structure and give no per-GMA occupancy or gap calibration. Only already admitted DEV aggregates were consulted. [M51 EXP-0065](../EXP-0065/measurements.json) · [M61 EXP-0119](../EXP-0119/README.md) · [Common-geometry EXP-0122](../EXP-0122/README.md)

## Source and intervention

The generator draws 34 tier-1 sites across the main, spur, branch and flocculent modes, with three tier-2 groups and nine tier-3 hubs per site. Main-arm tier-2 and tier-3 geometry recomputes the phase of the canonical dust shock at each radius and adds its drawn transverse offset. H II, OB associations and camera young stars share the tier-3 hub CDF. The 42 mass-ranked active superbubbles also inherit tier-2 geometry, alongside 22 separate relics.

The in-memory variant scales only the raw tier-2 along-arm offset `sPar2` about its existing descendant-hub-mass-weighted mean within each main-arm GMA whose parent radius is 0.55–2.35 disc scales. Stretch factors 1.25 and 1.50 are smoke and stress cases. This retains the parent positions, transverse draws, tier-3 offsets and population masses. The canonical radial-to-azimuth mapping then gives new hub phases. The fixed family centroid is the mass-weighted hub radius. Individual radii can change because winding arms vary in radius along their length. The implementation reruns all normal source consumers in the archived procedural generator, with no renderer run. The camera starfield consumer was inspected in source and remains untested here.

Measure a signed along-arm distance by integrating the unchanged shock track from the GMA parent radius to the source radius. Measure first-order transverse displacement with the local phase derivative and age-shifted track for H II. Fix emitter membership to the baseline 3.8–5.0 kpc annulus for comparisons of span and local gaps. Compute the 10th-to-90th-percentile span, its maximum consecutive gap and the fraction covered by the union of 150 pc centred intervals. The interval width is a synthetic geometric sensitivity scale near the previously measured convolved kernel width. It is not an observational completeness threshold. Separately report current-radius annulus counts to expose boundary migration.

## Reproduction and result

All 51 archived source manifest entries and all three exact baseline packed hashes verify. The assembled tier-3 CDF is byte-exact, every macro H II emitter keeps its ID, hub and age, and emitters outside the participating families keep all baseline coordinates and metallicity. For moved emitters, source metallicity and luminosity can vary through the existing position-dependent expressions. The aggregate intrinsic H II and OB R-band luminosity budgets agree to better than 2×10⁻⁹ relative in these replays. The maximum corresponding hub-radius centroid shift is below 3×10⁻¹² pc, consistent with numerical precision.

| DEV seed | Median tier-3 span, base → 1.25× | Dominant affected GMA | H II max internal gap, base → 1.25× | 150 pc covered fraction |
| --- | ---: | ---: | ---: | ---: |
| 7 | 636 → 762 pc | 13 | 80 → 142 pc | 100% → 100% |
| 628 | 755 → 924 pc | 17 | 262 → 417 pc | 85.2% → 72.1% |
| 941 | 794 → 928 pc | 17 | 1,159 → 1,613 pc | 49.9% → 40.3% |

The widest paired hub cross-arm offset change in the 1.25× run is 2.28 pc. Seed 941's affected H II cohort has a 38.30 → 38.40 pc median transverse offset. Its GMA 17 along-arm span increases from 2.01 to 2.45 kpc, with a loss in the occupied fraction. The stress case widens the gap further. The baseline H II centre counts 48/104/156 become 48/96/153 in the same radial window for the 1.25× case. For seed 628 the top-two count falls through this window migration while memberships are exact. It cannot indicate GMA deconcentration.

The 1.25× H II/OB-normalized case still moves some cavity centres by up to 338 pc. The decoded packed class `DUST_EMISSION/FRACTAL_DUST` amplitude sum changes by up to 0.0154%. This is a packed-source diagnostic. It does not measure opacity, surface brightness or processed flux. The cavity radii and the 22 relic geometries are exact. The broad dust response needs its own evaluation if another candidate advances.

The geometric control distinguishes increasing span from populating it. Any subsequent candidate intended to improve continuity needs support from independent birth sites or a coherent reassignment across the existing internal gaps. That would change the tested occupancy model and require a separate source-budget and multi-tracer validation. The present result does not justify a production edit or a claim about rendered images.

Run `sh replay.sh GALAXY_JEPA_ROOT ARCHIVED_CONTROL_WEB [EXP0124_REPORT]` with the archived source's installed Node dependencies. The default prior report is `the tracked EXP-0124 report in the photometric worktree`. The program emits deterministic JSON to stdout. Check the archived package with `shasum -a 256 -c manifest.sha256`.
