# EXP-0232 · Bounded PAWS contour-level registration diagnostic

**Disposition: exact contour-level and branch-anchor admission remains blocked.** The nominal Figure 3 coordinate transform yields very close agreement with three intensity levels in the delivered PAWS map and a distinct positional optimum. The frozen test could not establish radiometric uniqueness. It rejected all six otherwise correctly located manufactured positives and narrowly missed the uniqueness threshold in the observational diagnostic. No branch score was computed.

## Evidence and scope

The author Figure 3 EPS was read as vector background contour strokes before opening the PAWS row crop. Used the EXP-0225 independently verified declination scale and held Figure 5 calibration, and recorded that Figure 3's R.A. labels are rounded to whole seconds. The accepted manuscript specifies physical contour levels in Figure 2d. Its Figure 3 text and caption identify the arm and spur contours without an exact black line intensity list. Thus compatible numerical levels in the delivered product cannot be attributed as independently confirmed published Figure 3 parameters. The 15.625 K km/s ladder base is consistent with a 50 M☉ pc⁻² level and a 3.2 conversion, but the fitted sample does not include the lowest ladder level. [Primary paper, §III.1.1 and Figure 2/3 captions](https://arxiv.org/html/1701.02184)

The code verified the previous EXP-0215 geometry record, exact source gzip and header digest, then decoded exactly 98,787 float32 cells (395,148 source bytes) in x=[262,709), y=[378,599). The tested positions remain well inside the selected array (local x approximately 73.9–382.2, y 53.9–161.7). Gzip can internally inflate bytes skipped by seeking while it stages a row. Other science values are not interpreted as pixels. The cube and wider footprint stay outside scope. Native finite zeros remain the delivered dilated moment product values. No optical array, new data or protected observations entered this experiment. [Official PAWS release and moment mask](https://www.iram.fr/ILPA/LP003/readme.txt)

## Predeclared manufactured controls

The benchmark passed the geometric localization check in 6/6 clean, offset, edge and noisy positives (worst displacement 0.0421″). Moving the valid geometry at least 0.45″ away worsens the objective by 0.220–0.259″ in those six cases. Nevertheless, an inequivalent ladder at the same position can match the majority of contours and tie the median. The radiometric margin is 0–0.00020″. Hence every positive fails the combined uniqueness gate. This insufficiency was measured before opening the PAWS data and makes the astronomical calculation diagnostic only. The solver had zero false unique results in the three designed negative cases, which is too small to estimate generalizable false-uniqueness rates.

The duplicated geometry correctly has a zero position-only rival gap between −3.3 and +3.3″. The additive-zero-point experiment retains the right coordinate but shifts the selected ladder and fails uniqueness. The geometry-null fails on held residuals. One cause of radiometric degeneracy is concrete: the ladder with 25 K km/s base can match five of seven fit shapes in a known exact synthetic case and score the same median while mismatching the two 12.5 K km/s shapes. Ladders with identical assigned levels on at least 75% of the fixed train curves were already treated as operationally equivalent. The rival exceeds that disagreement fraction and must be kept.

## Observational diagnostic

All 63 preselected disconnected curves remain within finite support. The chosen translation is (0, 0) on the frozen 0.10″ east and 0.075″ north grid. The compatible ladder base is 15.625 K km/s. Only 31.25, 62.5 and 125 K km/s are assigned to the selected shapes.

| Spatial partition | Curves | Assigned counts at 31.25 / 62.5 / 125 K km/s | Median gradient-scaled residual | p90 gradient-scaled residual |
| --- | ---: | ---: | ---: | ---: |
| Central fits | 37 | 17 / 15 / 5 | 0.00585″ | 0.01004″ |
| Held east | 17 | 10 / 6 / 1 | 0.00607″ | 0.00820″ |
| Held west | 9 | 7 / 2 / 0 | 0.00436″ | 0.00918″ |

The fitted 0.00585″ score is a gradient-scaled intensity residual, not a measured absolute astrometric error or an angular confidence interval. The 0.229″ spatial rival gap at (−0.5,0) favors the nominal origin within the tested sample. The inequivalent 16.852 K km/s base at the same position is the decisive rival, with a 0.07902″ gap just below the preregistered 0.08″. None of these results establishes an actual original Fig. 3 level specification. Fit and held curves are nonoverlapping by guard, but some trace nested structures on the same release. There is no independent sky-exposure repeat here.

Opened the diagnostic heatmap and held-curve residual panel. The sampled translation minimum lies close to the nominal column across north rows, and the two held blocks have similar small intensity-residual scores. Origin and level findings are separated in the report and do not imply branch attachment. S8/S5 labels and the actual red/blue region geometry were not evaluated.

## Exact next method test

Retain this experiment and its failed controls. Preregister a new method that separately validates location uniqueness and every assigned radiometric family member, with independent synthetic fixtures holding out the minority low-level contours and the potential alternative family. For physically adequate contours, a balanced per-level held loss or within-level depth distribution ought to register the omitted low-intensity failure that the current pooled median hides. Keep a true shared-data duplicate as a geometry null, stratify by beam, and require gap-confused controls to abstain. A separately sourced author GIPSY plotting configuration or raw region table would resolve numeric provenance more directly. Do not relax this run's gate to admit the present anchor estimates.

## Replay

Run solve.py and sky_diagnostic.py with the Galaxy-JEPA scientific Python environment. The latter takes the Rosse worktree and the EXP-0225 scratch path as its two arguments. Use a writable MPLCONFIGDIR and PYTHONDONTWRITEBYTECODE=1. All large per-candidate scores and raw map dependencies are regenerated in scratch. Full replay artifacts are identified by replay.sha256. No production changes or GPU execution.
