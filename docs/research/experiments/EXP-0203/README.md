# EXP-0203 · Fixed-window Orion spectral profile test

Adding a component at the published [Fe II] wavelength improves the Brγ profile fit in both apertures. The fit still leaves structured residuals well above the conditional noise scale. The fixed-window quotients remain the directly measured archive quantities, with unresolved blend and instrument effects. None of the profile fits establishes an extinction estimate.

## Controlled inputs and fits

The deterministic replay rehashes all sixteen original EXP-0198 ranges and regenerates the spectra from the same exact published sky apertures and DQ/WMAP intersection. It uses only the four frozen wavelength windows. The frozen [design](DESIGN.md) describes the vacuum line identities, allowed [Fe II] term, nominal resolving-power family, channel-convolved Gaussian, continuum orders and diagonal/AR(1) statistical alternatives. No new spectrum or calibration arrays were acquired. The Paδ vacuum centre is 1.00521 μm. Changing the profile centre from an air-like label leaves the transmitted windows and original integrals fixed. [Gemini vacuum line list](https://www2.gemini.edu/observing/resources/near-ir-resources/spectroscopy/hydrogen-recombination-lines) · [NIRSpec resolving powers](https://jwst-docs.stsci.edu/jwst-near-infrared-spectrograph/nirspec-instrumentation/nirspec-dispersers-and-filters)

## Fit evidence

Adding [Fe II] reduces BIC by 594/435 for H II and 138/101 for DF3 in the diagonal/AR(1) alternatives. The modelled blue component carries about 2.8–3.0% of the fitted Brγ main-line area. It changes the fitted Brγ main-line result by less than 0.21% relative to the corresponding single-Gaussian fit. These statements use the specified profile bases. They do not measure a model-independent [Fe II] contribution. [Orion [Fe II] line identification](https://doi.org/10.1051/0004-6361/202348244)

The [actual fitted profiles and residuals](fit-diagnostics.png) show that the two-component template partially follows the Brγ blue shoulder. It leaves residuals around the line core and a separate farther-blue feature. H II Brγ peak residuals reach 19.0 and 23.2 times their respective noise scales after adding [Fe II]. DF3 reaches 6.6 and 7.1. Both Paδ fits prefer the broadest allowed R=2200 and leave a separate blue feature and a sign-changing core residual. DF3 O(5) still has continuum and core residual patterns. This model failure prevents the small conditional fit errors from representing the true deblending uncertainty.

| Aperture and quotient | Original fixed-window quotient | Fitted single-line or [Fe II] model, diagonal / AR(1) | Best-model envelope within the stated family |
| --- | ---: | ---: | ---: |
| H II Paδ / Brγ, one line | 1.154 | 1.171 / 1.145 | 1.143–1.169 |
| H II Paδ / Brγ, with [Fe II] | 1.154 | 1.168 / 1.144 | 1.137–1.162 |
| DF3 Paδ / Brγ, one line | 1.201 | 1.233 / 1.209 | 1.209–1.235 |
| DF3 Paδ / Brγ, with [Fe II] | 1.201 | 1.230 / 1.207 | 1.202–1.228 |
| DF3 H₂ S(1) / O(5) | 1.897 | 1.965 / 2.010 | 1.980–2.018 |

The last column combines native areas eligible within Δχ²≤9 of their respective component and covariance family minima. It is a model-sensitivity envelope, not a credible or confidence interval. A displayed primary linear-baseline solution can be outside it if a quadratic model is strongly preferred. [Report](report.json) retains native intensity, every tested grid family, conditional fit errors, all-model envelopes and residual diagnostics.

The public cube data share aperture area but do not supply measured PSFs or joint line-to-line calibration for these apertures. The paper applied relative NIRCam cross-calibration to G235H/G395H and could not equivalently check G140H. Those adjustments belong to its earlier reduction. The fixed-window and fitted comparisons cannot establish an absolute or differential A_V or calibrate a renderer. [Original calibration and aperture procedures](https://doi.org/10.1051/0004-6361/202348244)

## Replay

Run sh replay.sh ROSSE_WORKTREE EXP0180_PACKAGE EXP0186_PACKAGE EXP0192_PACKAGE EXP0196_PACKAGE EXP0198_PACKAGE. With the verified EXP-0198 custody data available, this regenerates the spectra, fits and plot offline. A checksum-only review can use the manifest without loading local raw inputs. This experiment does not transfer or track any raw spectra.
