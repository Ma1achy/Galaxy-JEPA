# EXP-0236 · Stratified registration fails manufactured radiometric controls

**Disposition: blocked before reserved controls or the observation.** The new score gives every contour influence through the maximum term and correctly abstains on all four manufactured negative cases. None of the three scores qualifies on development, so the reserved cases were not evaluated. The PAWS map, source EPS and all astronomical candidate comparisons remained closed. EXP-0232 retains its prior failed disposition.

## Method and decision

`preregistration.md` was frozen before computing scores. `stratified.py` compares three prespecified within-curve quantiles with a worst-contour term, equally weighted occupied-family medians, a per-curve intensity guard and separate geometric and radiometric alternative checks. Fresh manufactured surfaces combine rotated elliptical Gaussian and Moffat profiles, with conditions embedded at electronic data sampling and independent held spatial partitions. Each development quantile ran on the same four positives and four negatives. The quantile-selection gate requires every development criterion to pass before running reserved controls once. `development.json` contains all cases and the null quantile selection.

| Within-shape quantile | Positive coordinates within 0.15″ | Positive complete criteria | Same-position rival gap, positive range | False unique negatives |
| --- | ---: | ---: | ---: | ---: |
| Q90 | 4/4 | 0/4 | 0.00105–0.02517″-equivalent | 0/4 |
| Q75 | 4/4 | 0/4 | 0.00201–0.02207″-equivalent | 0/4 |
| Q50 | 4/4 | 0/4 | 0.00352–0.01281″-equivalent | 0/4 |

The worst coordinate localization error was 0.03311″. Remote translations at least 0.45″ away in the fixed grid scored substantially worse on positives, with margins of 0.249–0.609″-equivalent. Every positive missed the planned 0.035″-equivalent radiometric rival margin. Three positive scenes per quantile also failed the rule requiring each curve's fractional Q75 intensity residual to remain within 8%. Validity under known analytic image construction is independent of passing the test. Gradient-scaled residuals express intensity mismatch in angular units and cannot supply an absolute astrometric confidence interval.

The duplicate translations had spatial gaps of 0.00015–0.00020″-equivalent. The independently wrong minority-level control had maximum fractional errors of 45–47%, and the held minority geometry error gave 73–75%. All four controls are designed negatives. Repeating them across quantiles does not increase the independent sample size. The shared-level positive retained four equivalent base candidates by the 1% occupied assignment tolerance, including two exact alternate bases with missing rungs. This demonstrates why the observed ladder need not identify its base or unoccupied levels. A 15.625 manufactured positive chose a 16.0-equivalent assignment at every tested quantile. In contrast to the earlier majority-median failure, separate radiometric rivals remain weak even when a few contoured levels contribute heavily.

## Post-hoc sampling attribution on the original four DEV positives

`sampling_diagnostic.py` uses the known per-curve intensities, bypassing ladder decisions, to quantify the influence of raster interpolation and translation grid quantization. At the exact known translation, all four bilinear-interpolated DEV cases pass the intensity guard, with worst-curve fractional Q75 ranging from 6.32% to 7.42%. Using the selected Q90 grid translation and the known true level makes three fail at 9.64%, 12.63% and 12.75%. Cubic interpolation at the exact transforms gives 0.94–2.46% worst errors, but cubic alone at the grid winners still leaves two positives above 12.5%. This diagnostic changes neither the preregistered method nor its disposition. It does not establish that a subpixel estimate resolves the ambiguity between closely spaced model ladders.

All DEV search coordinates stayed within the 447 × 221 finite raster, with local extrema x=40.687–380.880 and y=13.392–204.207. The scorer checks full curve support for the winner and uses fit-only coordinates for other score evaluations. For potential future reuse on missing-data images, check whole-curve support at all translations without reading held intensities into score selection. This deviation from the prescribed whole-grid support check did not affect these tests because all manufactured arrays and search coordinates have finite full support.

## Next assay

If pursuing exact radiometry without author metadata, preregister a new subpixel fit using fit curves only and accuracy bounds derived from the delivered raster, EPS rounding, beam and sample covariance. Independently manufactured continuous reference maps should separate meaningful ladder differences from adjacent levels whose confidence intervals overlap. Keep duplicate and wrong minority-level controls and hold all previously unopened controls for an appropriate method. Validate absolute level assignments separately from geometric recovery. Retrieve author plotting configuration or source contour values if available to establish exact provenance. No atmospheric or branch-scoring interpretation follows from the present result.

## Replay

Use the Galaxy-JEPA scientific Python environment. Run `python stratified.py development` then `python sampling_diagnostic.py`. `python stratified.py reserved` exits before evaluating any reserved source parameters under the frozen selection. See `replay.sha256` for exact reports and fixture/source dependencies. `exp0232_solver.py` supplies the prior candidate grid and constants only. Sources, manifest and replay files contain no astronomical pixel arrays, generated fits, cube or protected samples.
