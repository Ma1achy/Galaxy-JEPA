# EXP-0203 · Frozen-profile sensitivity for Orion Bar windows

The inputs are the exact sixteen EXP-0198 payloads, reverified against the archived transfer hashes. Regenerate the original spectra using the published apertures and common DQ/WMAP support. Use the unchanged four admitted wavelength windows and all their existing channels. No internet science requests, aperture re-selection or additional spectral intervals.

## Physical profile models

| Window | Vacuum target, μm | Allowed extra component |
| --- | ---: | --- |
| Paδ | 1.00521 | None |
| Brγ | 2.16612 | [Fe II] 2.16440 μm, optional |
| H₂ 1–0 S(1) | 2.12183 | None |
| H₂ 1–0 O(5) | 3.23499 | None |

Paδ 1.00521 μm is independently tabulated in vacuum. The original EXP-0186 selection centre 1.00494 μm was air-like and remains a property of the historical request. Modelling a vacuum centre does not change the already retrieved bins. The Orion Bar paper explicitly identifies [Fe II] at 2.1644 μm and the two molecular lines. No data-driven nuisance line centres. A structured residual without a predeclared line remains unexplained. [Gemini atomic recombination wavelengths](https://www2.gemini.edu/observing/resources/near-ir-resources/spectroscopy/hydrogen-recombination-lines) · [Orion Bar published line identifications](https://doi.org/10.1051/0004-6361/202348244)

Use a Gaussian convolved with the native channel top hat, implemented by integrating the Gaussian over every exact wavelength bin and converting its integrated intensity to MJy/sr using that bin's frequency width. The instrument's nominal high-grating R≈2700 is an anchor. Effective R=2200, 2700, 3300, 4000, 4500 is a broad model family, not a measured IFU line-spread function. It tests under-sampling, template width, and unmodelled source kinematics. Intrinsic velocities and instrumental wavelength offsets are jointly approximated by a common nuisance shift on a −100 to +100 km/s grid in 5 km/s steps. In the optional two-line model the relative [Fe II] offset is fixed to 0 in the primary fit and tested with ±30 km/s alternatives. None of these nuisance shifts is a kinematic result. [STScI nominal and wavelength-dependent resolving power](https://jwst-docs.stsci.edu/jwst-near-infrared-spectrograph/nirspec-instrumentation/nirspec-dispersers-and-filters)

Fit the full in-window spectrum with a first-order baseline and nonnegative component areas. Repeat with quadratic baseline. Pipeline ERR and a robust residual scale from the original outside-core continuum provide the noise scale. Compare diagonal-channel errors with an illustrative AR(1) correlation of 0.6 in native channel order. These fit statistics are conditional diagnostics. The resampling covariance is unavailable. The baseline, areas, velocity and width are fit jointly in each allowed family, with fixed grid parameters counted conservatively in BIC. Preserve one- and two-line alternatives for both Brγ apertures even if a numerical model fits better.

For each family retain the minimum weighted χ² solution over shifts and widths; separately report a bounded model envelope using the best fit within each width, continuum and covariance family. For any nominal fitted ratio, combine statistical errors conditionally across gratings and separately report the width/baseline/noise-model envelope. Compare fitted integrated values to EXP-0198 original fixed-window intensities. Inspect native residual profiles and report peak standardized residual and RMS outside the main line. Use nominal ΔBIC≥6 and a ≥3σ [Fe II] area only as conditional support for the modelled component, not as an established physical identification. Require consistent support across both covariance families for any quantitative blend claim. Boundary solutions, structured residuals and width sensitivity may invalidate even a nominal significance.

## Scope of any result

The common sky aperture and positive spatial quality are verified. Native wavelength PSFs are not homogenized and the CAL_VER 3.0.0 data lack a measured cross-grating covariance calibration for these apertures. The paper applied product-specific G235H/G395H NIRCam cross-calibration and lacked an equivalent correction for G140H. Its factors do not transfer to the newer archive products. The fits are an instrumental sensitivity check for native profile integrals. No extinction, source depth or renderer calibration may be inferred. [Peeters et al. §3 and Appendix A](https://doi.org/10.1051/0004-6361/202348244)
