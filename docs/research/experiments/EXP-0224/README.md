# EXP-0224 · Observed DF2 multi-ridge stop

The verified DF2 comparison is **unsupported** under the two-cut preregistration. The x=+0.5″ cut shows competing ridges in the signed F212N−αF210M profile under every frozen processing condition. EXP-0224 applied no change to the cut positions, support, PSF targets, registration perturbations, sidebands, clipping, continuum scale choices or peak estimator.

## Archive and independent native validity

All 422 exact MAST responses returned status 206 with the fixed ETags, exact Content-Range and length, and identity encoding before body access. The official endpoint completed in 12.264 s, with 422 request attempts and 143,904 received bytes and zero collateral. Each range's SHA-256 is preserved. Only the preauthorized SCI and ERR bytes for the two given DF2 neighborhoods entered. [Official MAST JWST access](https://jwst-docs.stsci.edu/accessing-jwst-data/mast-api-access)

An independent receipt-to-pixel readback confirmed matching science and error flat indices, exact per-band pixel-set digests, finite SCI and finite strictly positive ERR, before reporting any signed profile fit.

| Product | Valid SCI / planned | Valid positive ERR / planned | Native ERR median (MJy sr⁻¹) |
| --- | ---: | ---: | ---: |
| F212N | 8,464 / 8,464 | 8,464 / 8,464 | 12.390 |
| F210M | 8,916 / 8,916 | 8,916 / 8,916 | 1.767 |
| F770W | 608 / 608 | 608 / 608 | 1.714 |

The data retain EXP-0219 WHT/CON eligibility. These native validity checks do not substitute for an independently qualified local astrometric or PSF reference, or a full artifact mask. The narrow scope cannot establish all three. [JWST native resampled data product definitions](https://jwst-pipeline.readthedocs.io/en/3.0.0/jwst/data_products/science_products.html)

## Direct profile inspection and decision

The actual nominal 0.30″ matched registered profiles are in profiles.png. The x=0 cut shows a dominant signed residual maximum at y=0.0″ and a much weaker shoulder around +0.7″. The F770W residual peaks near +0.3″. For diagnostic context the local estimator returned 0.691″ and 0.852″ observed widths and a +0.292″ candidate peak displacement for this one cut. These are conditional shape diagnostics without a qualified physical displacement or interval.

The x=+0.5″ cut visibly shows two comparable maxima before and after the fixed sideband correction. The nominal signed residual maxima at y=−0.2″ and +0.5″ are separated by 0.7″, and the second is 84.8% of the stronger, above the frozen 80% competing-peak threshold. F770W also shows two comparable nominal residual maxima near −0.1″ and +0.6″, with the weaker at 83.2%. They are profile features of the frozen transect and do not resolve the physical origin of the ridges. The companion signed contrast and both NIRCam controls remain ambiguous in all 162 frozen subtractions, nominal PSF and registration settings for this cut. F770W is ambiguous in 63 of those combinations. [Published Orion continuum/morphology context](https://doi.org/10.1051/0004-6361/202346747)

Because the second eligible cut deterministically fails the scientific peak identification gate, stop before a two-cut width or directional offset, formal matched profile uncertainty draws, or any broader structural claim. The independent-native ERR propagation on the one diagnostic cut is preliminary. It includes stencil overlap and the fixed sideband fit and does not model all drizzled covariance. DF1 and DF3 remain coverage losses from EXP-0219. No interpretation of opacity, calibrated H₂ flux or layer thickness follows.

## Replay and local custody

The ignored worktree directory datasets/splat_realism_bench/iteration16_takeover/exp0224-orion-df2-sci-err contains all 422 verified bodies, with raw.sha256 in its parent and a scratch copy. The support, plan and receipt chain replay without external requests. The manifest archives the image, machine decisions, response receipts and local processing. With the ignored raw path, replay reproduces the native readback and all frozen variant profile evaluations. No live repository source or protected observation was accessed.
