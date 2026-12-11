# EXP-0192 · Independent MAST path for bounded Orion Bar spectra

The official STScI Open Data copy serves all three exact Orion Bar ERS 1288 Stage 3 NIRSpec cubes through verified byte ranges. Their native headers support a deterministic subregion plan for the EXP-0186 line windows. No science or quality arrays were opened. The currently verified route requires many small requests, and a publisher-matched line table remains unavailable independently of CDS.

## Verified product and aperture metadata

The gate replays EXP-0180 and EXP-0186 before contacting any FITS endpoint. The selected public observations are o003_t014 G140H/F100LP, G235H/F170LP and G395H/F290LP. Every request checked HTTP 206, the exact Content-Range and unchanged object length and ETag before reading a 2,880-byte FITS header block. The reader skipped all data regions via FITS dimensions and padding, recovering 89,280 header bytes per cube without reading SCI, ERR, DQ, WMAP or any table values. Each cube is an uncompressed FITS file of about 2.0–2.16 GB. [MAST API](https://jwst-docs.stsci.edu/accessing-jwst-data/mast-api-access) · [STScI Open Data mirror](https://outerspace.stsci.edu/spaces/MASTDOCS/pages/183797545/Public%2BAWS%2BData)

The current archive cubes are CAL_VER 3.0.0, CRDS context jwst_1584.pmap and SDP_VER 2026_2a. Their spectral WCS is linear WAVE in μm, separable from the two TAN axes sampled at 0.10″. Arrays are 133×259 sky spaxels with 3,915, 3,814 and 3,610 planes respectively. All four arrays share dimensions. SCI and ERR are float32 in MJy/sr. DQ is stored as signed FITS int32 with BZERO=2³¹ and represents unsigned flag values. WMAP is stored as float32 here and supplies contribution coverage, rather than independent exposures or a noise covariance model. The cube headers also describe a separate wavelength-reference table. The nominal spectral-axis plan uses only the linear WCS keywords. The listed coordinate grid and metadata footprint do not certify valid exposure, line coverage or wavelength agreement in the emitting spaxels. [JWST 3.0.0 cube products](https://jwst-pipeline.readthedocs.io/en/3.0.0/jwst/data_products/science_products.html) · [Cube-build quality planes](https://jwst-pipeline.readthedocs.io/en/stable/jwst/cube_build/main.html)

The proposed plan applies the published H II and DF3 rectangle positions, angles and dimensions and a 0.20″ guard plus pixel-footprint allowance. It checks each retained row run against the narrow cube raster, exact byte boundaries and the already screened 120″ DEV cap. The guard is a proposed finite support for a future extraction, with sensitivity to the actual PSF still untested. No different wavelength interval, template or line is introduced. [Published apertures and line identification](https://doi.org/10.1051/0004-6361/202348244)

| Line | Cube | Zero-based plane indices | Apertures |
| --- | --- | --- | --- |
| Paδ | G140H | 130–167 | H II, DF3 |
| Brγ | G235H | 1254–1301 | H II, DF3 |
| H₂ S(1) | G235H | 1142–1189 | DF3 |
| H₂ O(5) | G395H | 527–569 | DF3 |

The [byte plan](range-plan.json) describes 2,148,240 payload bytes across SCI, ERR, DQ and WMAP. Exact one-range-per-spatial-row reads require 36,516 requests because the narrow regions are discontiguous in cube storage. Amazon S3 rejects multiple independent ranges in one GET. No documented MAST service for server-side spatio-spectral subsetting of these NIRSpec products was verified. The plan therefore establishes exact narrow byte addressability, with significant request cost for a later authorized acquisition. [S3 GetObject byte-range contract](https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetObject.html)

## Published table route

The publisher’s data-availability section identifies the precise Peeters five-template line inventory and its uncertainties under CDS J/A+A/685/A74. The independent PDRs4All HLSP DOI is 10.17909/wqwy-p406. DataCite resolves its metadata and describes additional processing, mosaics, templates and feature maps. The DOI landing page did not return metadata in this environment, the guessed project index returned HTTP 404, and MAST CAOM yielded zero matching HLSP rows for the tested public programme and provenance identifiers in the Bar footprint. The consortium’s index could not be reached. No independent public machine-readable line table with exact Peeters aperture labels was verified. The current MAST cubes use a substantially newer reduction than the paper’s JWST pipeline 1.10.2 development build and CRDS jwst_1084.pmap. A later fit to the archive should be treated as a documented remeasurement with relative aperture, resampling, wavelength, background and cross-grating uncertainty. [Published data availability and original reduction](https://doi.org/10.1051/0004-6361/202348244) · [Independent HLSP metadata](https://doi.org/10.17909/wqwy-p406)

## Replay

Run `PYTHON=/path/to/python sh replay.sh ROSSE_WORKTREE` after extraction. The offline replay verifies the upstream apertures and all stored header bytes, then recomputes the proposed finite byte plan. The scripts headers.py, release.py and hlsp.py can repeat the verified header-only and metadata-only probes. No values from observational data arrays or published line tables are included.

The [metadata-only replay archive](replay.tar.gz) has SHA-256 `dd19f4d02e34aa2691e6de32188c7ca92beb3275ffb9737b8c54f3562acc61e4`. It includes the header cards, exact byte-range plan and offline checks. [Range plan](range-plan.json) · [Header summary](headers.json)
