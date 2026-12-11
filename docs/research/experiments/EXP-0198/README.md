# EXP-0198 · Independent Orion Bar aperture remeasurement

All 16 EXP-0196 conditional requests returned HTTP 206 with the required ETag, Content-Range, object length, and payload length. The accepted response total was exactly 97,553,904 bytes. Each payload has an independent SHA-256. Both published apertures had 100% common support in their requested windows. The resulting values are observed fixed-window intensity quotients. Additional identification and calibration work is needed for new extinction estimates.

## Acquisition and aperture support

The exact EXP-0196 plan and all upstream frozen gates were replayed before retrieval. Only the four selected wavelength windows in each of SCI, ERR, DQ and WMAP were requested. All sixteen input ranges have a verified second copy in the ignored worktree path recorded in custody.json. Derived spectrum arrays remain local under the ignored local-raw directory. [Exact response metadata and payload hashes](acquisition.json)

Fractional overlap used tangent-plane integration at 0.005″ maximum spacing within the published aperture rectangles, with an independent 0.010″ sensitivity. Each aperture used the same admissible sky area across all its respective channels. All sampled spaxels had DQ=0, positive WMAP and finite SCI with positive ERR. The H II apertures intersected 362 G140H and 361 G235H spaxels. DF3 intersected 314 spaxels in each window. SCI is MJy/sr; the measurements integrate the continuum-subtracted spectra over native channel frequency widths to mW m⁻² sr⁻¹. [Published Table A.2 apertures](https://doi.org/10.1051/0004-6361/202348244) · [JWST array quality definitions](https://jwst-pipeline.readthedocs.io/en/3.0.0/jwst/data_products/science_products.html)

## Measured fixed-window quotients

| Aperture and windows | Quotient | Conditional statistical uncertainty, independent across gratings | Unknown cross-grating statistical covariance bound | Quadratic baseline |
| --- | ---: | ---: | ---: | ---: |
| H II Paδ / Brγ | 1.154 | 0.071 | 0.099 | 1.147 |
| DF3 Paδ / Brγ | 1.201 | 0.204 | 0.283 | 1.211 |
| DF3 H₂ S(1) / O(5) | 1.897 | 0.494 | 0.698 | 1.950 |

Each core exceeds 5 times its conservative empirical and pipeline-ERR noise bound. The weakest case is DF3 O(5) at 5.19. Doubling quadrature spacing changes the three quotients by at most 0.00025. The reported errors include the linear baseline estimator and conservative within-grating correlation, but exclude relative grating calibration and PSF differences. The latest archive cubes have JWST 3.0.0 and jwst_1584.pmap, different from the paper’s reduction. [Line, quality and sensitivity summaries](report.json)

The [actual aperture profiles](profiles.png) show narrow molecular peaks and strong hydrogen features. The frozen Paδ centre was mislabeled as vacuum at 1.00494 μm. The independent vacuum reference is 1.00521 μm. The H II and DF3 peaks are 1.005368 and 1.005133 μm, within 0.43 nominal resolution elements of that reference. This post-measurement identity check did not recenter the integration or alter the retrieval bounds. The Brγ core includes nominal [Fe II] at 2.1644 μm and shows a small feature on its blue side. No deblending or measured PSF matching was applied. Keep the quotients distinct from pure transition flux ratios, stellar opacity or calibrated foreground A_V. [Gemini vacuum recombination wavelengths](https://www2.gemini.edu/observing/resources/near-ir-resources/spectroscopy/hydrogen-recombination-lines) · [Orion line inventory and [Fe II] wavelength](https://doi.org/10.1051/0004-6361/202348244)

## Replay

Run `PYTHON=/path/to/python sh replay.sh ROSSE_WORKTREE EXP0180_PACKAGE_DIR EXP0186_PACKAGE_DIR EXTRACTED_EXP0192_DIR EXP0196_PACKAGE_DIR` with the tracked earlier packages and the extracted EXP-0192 replay archive. It verifies all metadata hashes and upstream gates. If the sixteen raw payloads are present in the ignored custody path or local-raw, it also rechecks their hashes and regenerates the report and plot. The raw payloads are excluded from this package. The acquisition script rejects unexpected status, ranges, encodings, object identity or length before reading a response body. All science used in this experiment is restricted to the verified DEV sky footprint. No protected data were requested.

Independent inspection of the displayed native profiles verified the Paδ peak location near the vacuum reference and the smaller blue-side H II feature inside the Brγ window. The worktree retains one ignored raw copy at `datasets/splat_realism_bench/iteration16_takeover/exp0198-orion-ranges/`. For offline replay, link those sixteen verified payloads from this experiment's ignored `local-raw/` directory.
