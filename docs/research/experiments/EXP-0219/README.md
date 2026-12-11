# EXP-0219 · Verified Orion Bar coverage gate

The authorized lower-collateral EXP-0214 WHT/CON plan is complete. 768 exact partial-content responses returned 656,064 bytes total, of which 504,280 bytes represent exact nonzero contributors and 151,784 bytes are preapproved inter-run bytes. The granted exposure-support scope is the three named JWST DEV products, with no SCI or ERR requests. The frozen experiment metric and protected partition were unchanged.

The official endpoint was the MAST Download API, using the exact public product URIs, archived observation IDs and product lengths from EXP-0205. The same immutable MAST ETags held throughout, and every response returned HTTP 206, exact Content-Range and Content-Length, identity encoding and no redirect. The alternate S3 path had returned 404 during the earlier metadata phase and was outside this acquisition plan. The default sandbox preflight failed DNS before any response body. The authorized network run completed with 768 initial attempts, no additional retries and 20.847 s elapsed on that run. The local reader retains the receipt and SHA-256 for each exact body. [Official MAST JWST access](https://jwst-docs.stsci.edu/accessing-jwst-data/mast-api-access)

## Observed support

Both NIRCam products have WHT and CON support at all 729 site/footprint combinations for every own PSF and registration variant. F770W supports 540–608 of the 729 sites per variant. Intersecting every nonzero stencil contributor across all 26 band, nominal PSF and registration variants yields three complete cuts out of nine, with two in a single template.

| Published template | x −0.5″ | x 0″ | x +0.5″ |
| --- | --- | --- | --- |
| DF1 | Incomplete | Incomplete | Complete |
| DF2 | Incomplete | Complete | Complete |
| DF3 | Incomplete | Incomplete | Incomplete |

DF2 alone meets the preregistered criterion of at least two complete cuts per template. Geometric S_REGION membership did not establish usable exposure support for DF3. Do not move those cuts or renormalize across unsupported pixels. Future brightness/uncertainty acquisition would require a separate guarded exact scope, with only the two supported DF2 cuts eligible for an aggregated comparison. The DF1 single cut may be retained as a coverage witness without measuring brightness. This gate does not verify valid science/error pixels, artifact rejection, independent local registration, nominal PSF assumptions or astrophysical filament widths. [JWST resampled image auxiliary planes](https://jwst-pipeline.readthedocs.io/en/3.0.0/jwst/data_products/science_products.html)

## Replay and custody

The private bodies remain under datasets/splat_realism_bench/iteration16_takeover/exp0219-orion-wht-con/ranges/ in the ignored Splat worktree and a scratch copy. Each copied body was verified again, with raw.sha256 in the parent directory. The aggregate receipt is Git-safe metadata. A manifest replay verifies the frozen plan and exact dry run without network access. Adding the ignored ranges path as the final argument also reproduces support-report.json directly from independently hash-verified local bodies.

Replay arguments are in replay.sh. The public archived program IDs, products, bounds, ETags and individual bodies evaluated are in the locked upstream inputs and receipts. No protected observation was fetched.
