# EXP-0288 · Broadband merger peak ambiguity

**Decision** · Retain as an optical morphology diagnostic. Reject ranking the two brightest separated peaks as a proxy for identifying both nuclei.

On manufactured arrays the frozen search distinguishes a smooth single source from a separated double, but also detects two peaks in every setting for a nucleus plus a clump. A repeatable peak count cannot resolve this ambiguity. The two admitted DEV DR10 cutouts use the same in-array g/r/z sampling within each target. Changes across 1, 2 and 4 pixel Gaussian smoothing are sensitivity probes, with no physical beam matching claimed.

- In Antennae, the first two ranked peaks separate by 55.44–59.41 stored pixels at sigma 2. At sigma 1 the r-band ranking instead selects two southern peaks 14.32 pixels apart, while g selects a distinct bright knot at (161, 148).
- In Arp 256, the sigma-2 separation is 60.21–61.20 stored pixels. The brightest selected compact feature at (89, 117) is apparently isolated, while the other lies on a broad curved structure. At sigma 4 the g-band ranks two peaks on that curve at 18.79 pixels separation. A bright feature near the upper-right corner is outside the frozen search.

The lead and independent visual critic inspected the panels. The critic confirmed the point-like versus curved features, the Antennae knot substitutions and the Arp 256 search exclusion. Source class and astrophysical association remain unknown from this analysis. Per-panel stretches are display aids. The correlated annulus deviation is a selection scale with no false-alarm probability attached. Pixel coordinates have no astrometric interpretation here. The underlying cached arrays lack the demonstrated native WCS and per-band effective PSF needed for absolute calibration. There are two case studies and no population estimate.

For a future nuclear constraint, freeze geometry using independent admitted source identities and actual WCS, compare an effective PSF-aware size statistic, and test line/continuum separately on a cross-registered supported aperture. This result does not change the merger generator or accept a gas mechanism.

Run `python measure.py --cutouts datasets/splat_realism_bench/cutouts_f32 report.json` from the Rosse worktree with the script path as appropriate. `report.json` records the exact cache hashes. Omitting `--cutouts` recreates the controls independently. The local paired six-panel reference diagnostic is in the ignored Iteration 16 `EXP-0288/report.png`, SHA-256 `533d8f3757c202f9b6acc96f3f8f2442eff59851afc4154e5707408d2566f6c5`. No protected input or dataset modification.
