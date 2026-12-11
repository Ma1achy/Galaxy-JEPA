# EXP-0227 · Manufactured discrimination of one and two projected ridges

The observed EXP-0224 DF2 comparison remains unsupported. Its second fixed cut raised the same competing-peak flag across all 162 variants. EXP-0227 used that archived outcome solely as context. It requested no data, fitted no Orion measurement, changed no cut or width gate, and assigned no measured peak to a physical layer.

## Frozen manufactured experiment

design.json and its hash were written before running the control grid. On the same 27-point transverse grid and sidebands, manufacture one or two positive profiles with area-preserving Gaussian convolution to the locked nominal 0.30″ and 0.34″ FWHM. In the main series the intrinsic component FWHM is 0.36″, with 0.18″ and 0.55″ controls and two-component amplitude ratios 0.35–1.00. The noise cases use sample S/N 8 or 16 for the isolated stronger matched peak and independent or specified correlated Gaussian errors. Tie F212N and F210M to the same manufactured line geometry, with 10% medium-band leakage and a differential continuum gradient. The selected curvature stress injects a localized smooth colour residual with peak 35% of the stronger line peak.

Under this separate manufactured model comparison, apply the frozen linear sideband operator to the profiles, all model templates, and noise. A generalized least-squares grid compares one positive component with two positive components of equal intrinsic width. Their amplitudes and separation may vary. Covariance is propagated through the sideband fit and whitened in its supported subspace. Calibrate the improvement threshold on a separate set of clean one-ridge draws pooled across widths. Use held-out draws for reporting. An accurate double requires selection plus separation within 0.12″ and weaker/stronger ratio within 0.20. Binomial Wilson intervals quantify Monte Carlo variability for each generated case. They are not Orion confidence intervals.

## Resolution and nuisance failures

| Manufactured condition | Outcome |
| --- | --- |
| 0.15″ gap, all main settings | Joint selection and recovery never exceeds 4.4%. No noise-free profile triggers the original competing-peak rule. |
| 0.15″ gap, equal peaks, 0.30″ PSF, S/N 16, independent errors | The double wins for 81.3% of draws and recovers the requested parameters in 0%. Model preference does not establish resolved paired structure. |
| 0.30″ gap, main grid | Best joint recovery across cases is 43.8%. Width controls separate the cases further. |
| 0.60″ gap, peak ratio ≥0.60, S/N 16, intrinsic FWHM 0.36″ | Joint recovery is 97.5–100% over both nominal PSFs and all three error covariance cases. |
| 0.60″ gap, ratio 0.85, S/N 16, intrinsic FWHM 0.55″ | Broadening the injected ridges lowers joint recovery to 75.0–86.3%. |
| Clean single-ridge holdouts | Two is selected in 5.6% averaged over widths and conditions, with 0–19.4% per cell. The pooled threshold has uneven width-specific error even when covariance is known. |
| Single ridge with unmodelled curved colour residual | False selection rises to 37.0% on average and reaches 96.9% in a control cell. |
| Correlated single-ridge errors fit as independent | False selection reaches 9.4–19.4% across the fixed mis-modelled covariance cases. |

These results demonstrate both unresolved blending and nuisance-induced splitting. They also demonstrate dependence on the restricted Gaussian model grid and fixed background window. The finite parameter lattice, equal widths in the two-ridge fitter, injected continuum shape, Gaussian PSFs and known simulation noise limit transport to broader or asymmetric real profiles. The clean pooled threshold is a manufacturing checkpoint and is insufficient for assigning layers to the observed profile. Nearby cuts can share residuals, so the paired-control results are not independent observations.

## Implication for a Rosse structural study

The independently observed, unassigned DF2 contrast has a dominant peak and shoulder in one cut and two comparable peaks in its neighbor. Preserve that lateral change as a testable class of projected morphology. A renderer study should cover single resolved transverse peaks, unresolved overlapping components and resolved unequal ridge pairs whose relative strengths change between nearby cuts. Compare shape after the matched instrument transfer and fixed common support using observable peak multiplicity, contrast ratio and persistence along nearby spatial samples. Carry bandpass, curved continuum, beam and correlated uncertainty controls through the same transfer. A candidate that simply forces a second smooth sheet everywhere, or uses a global width to absorb distinct projected ridges, would fail this diagnostic design. Neither the synthetic recoverability values nor the one DF2 example establish Orion-wide targets, intrinsic separation, line identity, physical depth, or a renderer pass.

## Replay

Run sh replay.sh EXP0224_PACKAGE_DIR. It checks all compact files and recreates the manufactured results and the existing observed stop context offline. manufactured.png plots only generated cases. The package needs no native observational body.
