# EXP-0220 · Exact DF2 SCI/ERR preregistration

The only template that passed the EXP-0219 minimum common-coverage gate is DF2. Its two eligible cuts remain at fixed template-relative x offsets 0 and +0.5″, with all inherited sky coordinates, 81 sites per cut, PSF and registration variants unchanged. EXP-0219 coverage is retained verbatim as DF1 [false,false,true], DF2 [false,true,true], DF3 [false,false,false] at x [−0.5,0,+0.5]″. DF1's solitary complete cut does not enter this plan. As a result even a successful comparison at DF2 will say nothing about relative morphology or brightness at DF1 and DF3.

## Exact selective scope

For each EXP-0214 native sparse sampling operator, retain positive coefficients from the two qualifying cuts only. Union the contributor indices within each product and enumerate only contiguous present indices. Every request remains within a single native row and immutable FITS extension. All selected native pixels occur in the previously checksum-verified WHT/CON range footprint. The selected sites already passed the full WHT/CON cut test across every variant, so there is no interpolated support assumed outside the retained arrays.

| Product | Native pixels | Native rows | SCI + ERR requests | SCI + ERR bytes |
| --- | ---: | ---: | ---: | ---: |
| F212N | 8,464 | 90 | 180 | 67,712 |
| F210M | 8,916 | 92 | 184 | 71,328 |
| F770W | 608 | 29 | 58 | 4,864 |
| Total | 17,988 | 211 | 422 | 143,904 |

The exact plan includes no inter-run byte collateral. Its conservative minimum margin inside the unchanged positive DEV envelope is 132.242″. Every request's complete pixel-cell rectangle passes the TAN parent and protected envelope proof against the frozen split metadata with the original >120″ protection guard. This plan's minimum ASCII Range, If-Match and Accept-Encoding header floor totals 38,360 bytes. TLS and other overhead are unmeasured. The official MAST URLs and stable ETags are unchanged from the verified Stage A receipt; both arrays are native big-endian float32 with MJy/sr units. [Official MAST access](https://jwst-docs.stsci.edu/accessing-jwst-data/mast-api-access) · [JWST calibrated mosaic and ERR format](https://jwst-pipeline.readthedocs.io/en/3.0.0/jwst/data_products/science_products.html)

A separately approved Stage B must enforce the exact ETag, object length, status 206, Content-Range, exact Content-Length, no redirects and identity encoding before reading bytes. Record each accepted payload hash and keep its body out of Git. Any missing or invalid required pixel makes its cut unavailable under the common-support rule. A mismatch or failed local PSF/registration quality check must not widen, substitute, re-center, or move the footprint. Exact Stage A validity authenticates exposure coverage, and does not certify SCI values, uncertainties or the artifact mask.

## Interpretation frozen before SCI/ERR

Retain F212N and F210M controls, matched signed F212N−αF210M on α=1.0, 0.9, 1.1, and matched F770W on all the frozen nominal PSF and registration conditions. Measure the preregistered observed half-height transect widths and F770W minus contrast peak displacement in arcseconds with positive y toward DF3. The common estimator, peak window, baseline sidebands, minimum screen, unresolved threshold, competing-peak and failed-draw rules come from EXP-0208. PSF and geometry come from EXP-0214. Local finite SCI, finite positive ERR and validated artifact mask are required on the complete shared stencil. Treat unrecoverable independent compact-source PSF/registration evidence as unresolved calibration; any offset under the frozen grid stays conditional on unknown registration and nominal matching PSF.

A template summary requires both original accepted cuts to pass the scientific profile checks. If one fails, retain the other only as a qualified single-transect diagnostic. Retain both individual values and joint conditional uncertainty; two close parallel cuts sample the same environment and do not constitute independent replication. Mark continuum-colour–dependent ridge or width changes explicitly. Report an offset direction only if both cuts agree and it survives the frozen registration, PSF, continuum and correlated-noise sensitivity conditions. F212N−αF210M is an H₂-sensitive contrast with medium-band leakage and other contamination. F770W is broad aromatic emission plus continuum and possible lines. Compare projected morphology in DF2 only, with no extinction, dust-column, purity, physical thickness or extrapolation claims. [Published Orion Bar morphology and bands](https://doi.org/10.1051/0004-6361/202346747)

This experiment uses only retained metadata and prior WHT/CON support. No new science or uncertainty arrays were requested or opened.

## Replay

Run sh replay.sh ROSSE_WORKTREE EXP0180 EXP0186 EXP0205 EXP0208 EXP0214 EXP0219, optionally appending the ignored EXP-0219 ranges directory to rerun observed support validation before reproducing every output request.
