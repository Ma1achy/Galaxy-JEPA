# EXP-0290 · One-response staging and strict footprint rejection

The one authorized exact ESO SODA GET returned HTTP 200 with the expected parent ZIP filename and a Content-Length of **34,934,495 bytes**. Complete HTTP response headers arrived after 7.15846 s, and the single immutable ZIP was promoted to opaque quarantine after 26.10657 s. Both elapsed times satisfied the reviewed 75 s and 120 s ceilings. No other request or retry was sent. The response supplied no ETag or Last-Modified. The independently replayed SHA-256 of the archive is `6d97ad7a05b14904989610dcf54b599a0f69dc49c14578f07dd139beae48e5b5`. [Staging receipt](quarantine/staging-receipt.json) · [Supervisor receipt](supervisor-receipt.json)

**The archive failed structural admission.** The approved `verify_completed.py` entry point exited 1. The exact failure was `ValueError: member does not cover all intended circle pixel centres` in `validate_grid`, at the predeclared coverage check. The verifier did not reach completed member or aggregate channel reporting. The strict verifier stopped before establishing actual member extents. A separately authorized local diagnostic read only ZIP metadata and each member’s PRIMARY and DATA FITS headers. Its signed native-WCS check localized the spatial discrepancies below. The older nominal diagnostic 18-centre loss stays a separate archived result. The initial success flags in the supervisor receipt certify local quarantine only. Zero science samples were interpreted, and the archive remains read-only in the local quarantine.

The [original manifest](manifest.sha256) pins all reviewed code. The execution metadata manifest pins the original manifest and the lightweight records. The local archive hash manifest pins the opaque large file solely for internal replay. Keep the archive out of version control. The stricter structural rejection leaves downstream sample ingestion, masks, local chromatic PSF and scientific evaluation blocked. The prior EXP-0272 cross-response linkage failure remains unchanged.

## Separately authorized spatial-header diagnostic

| Member | WCS-declared native xy footprint, half-open | Missing of 31,431 locked centres |
| --- | --- | ---: |
| cut0 | `[93,133,293,333)` | 18 |
| cut1 | `[186,266,386,466)` | 26,248 |
| cut2 | `[279,399,479,599)` | 31,431 |

For cut0 all missing centres lie at native y=333, x=184–201 inclusive, matching the risk predicted before transfer. The latter two declared footprints exceed the parent axis bounds and approved rectangle. Each relative displacement adds (93,133) pixels. A repeated WCS translation during archive generation is a plausible explanation, but the headers alone cannot establish that mechanism or identify the physical contents. Keep the original headers without correction. The diagnostic inflated exactly each PRIMARY and DATA header through END, and no science payload bytes. Spectral membership, variance axes, full calibration checks and scientific eligibility remain unevaluated. [Spatial-only replay](quarantine/spatial-headers-only.json)
