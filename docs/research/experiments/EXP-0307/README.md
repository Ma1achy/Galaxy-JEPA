# EXP-0307 · Alternate archive metadata routes for NGC 1097

**Decision.** Blocked for common-coverage source qualification. The accepted renderer and DEV/HOLDOUT assignments are unchanged.

[EXP-0302](../EXP-0302/README.md) cleared the proposed aperture and guard at metadata level. [EXP-0306](../EXP-0306/README.md) identified relevant observation programmes from public proposal records. This check asked whether a separate archive service could resolve calibrated optical product identifiers and footprint metadata for that same comparison.

One bounded GET attempted the MAST SIAv2 endpoint for HST calibration-level 3, with a 34″ query radius covering the registered 24″ aperture and 10″ guard. The service returned a 475-byte administrative error. The documented legacy HST proposal form endpoint returned HTTP 404 on a separate bounded GET. Neither request followed redirects, returned product identifiers or touched astronomical image data. See the [request receipts](receipt.json).

The programme exposure lists cannot establish pixel coverage or usable common calibration. The next viable metadata route must identify exact products and confirm that their valid footprints overlap the guarded aperture before any request for pixels. Keep the comparison provisional while that information is absent. [MAST Virtual Observatory services](https://archive.stsci.edu/virtual-observatory) · [Legacy proposal search help](https://archive.stsci.edu/hst/hst_proposal_search_help.html)
