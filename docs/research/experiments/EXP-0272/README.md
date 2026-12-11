# EXP-0272 · Arp 256 South SODA FITS header admission

**Blocked before science.** The exact first blue band query in the frozen plan returned proper 2880-byte identity ranges. The repeated byte-zero range had the same HTTP metadata and a different body digest. Neither response supplied an ETag or Last-Modified. Acquisition stopped before any line, red, or vacuum-blue request. See [the preregistration](DESIGN.md), [the range receipts](soda_blue_HEAD-ranges.json), and [the replayed identity audit](identity-evidence.json).

- The 38 PRIMARY, two DATA, two STAT, and one repeat block total 123,840 metadata bytes. Declared FITS section geometry skipped the entire DATA and STAT intervals `[115200,4435200)` and `[4440960,8760960)`. The receipt audit checks that every consumed interval was disjoint from both sections. Science bytes read were zero.
- The before digest is `7e02ddbda4887b0d71120923c027f46ef354577cf39d499c99474df358c3b55f`. The after digest is `fab6ef5ff34dbb7072cdaf636c29ecba780b59171684f059bef67a751821563b`. The first raw block is in the saved PRIMARY header. The frozen reader recorded the after digest and HTTP response but discarded its raw block when it aborted. A FITS-card diff is therefore unavailable.
- In the first block, `DATE` and timestamps in the `CHECKSUM` and `DATASUM` comments all give `2026-12-11T11:43:20`. The observing date is `2016-08-24T06:32:34.531`, and the archive file card identifies the exact parent release. Dynamic cutout creation time/checksum cards could explain a digest change. The changed cards and equivalence of the payload remain unknown.
- The saved header geometry is diagnostic only. DATA and STAT agree and align to the exact parent native rectangle `[93,133,293,333)` at a maximum residual of about `5.49e-10` pixel, inside the predeclared rectangle and parent guard. The rectangle's corners still require the planned angular mask. The native spectral grid is `AWAV`; the blue air-number request selected `[1516,1543)`, which contains `[1517,1542)` and one extra channel on each side. That fails the exact channel gate and leaves the service BAND convention unresolved. [Geometry replay](metadata-comparison.json)
- The source DataLink advertises one `#this` direct path for the 4,479,137,280-byte whole cube and a single `#cutout` row pointing to a dynamic `SODA#sync-1.0` descriptor. There is no static access URL or derivative identifier in that row. The direct whole-cube range gave HTTP 416 in EXP-0267. The small associated white-light product `.968` supplies a broadband image without the required matched spectral sections. [Exact public DataLink snapshot](arp256-south-datalink.xml)
- The official documentation reviewed advertises positional and spectral SODA requests, direct archived dataset downloads, and asynchronous TAP query management. It supplies no staged derivative URL or documented byte validator for this exact SODA result. This conclusion is scoped to the advertised public route. [ESO programmatic access](https://archive.eso.org/cms/eso-data/programmatic-access.html) · [ESO Archive FAQ](https://support.eso.org/en-GB/kb/articles/archive-faq-getting-data-programmatic)

The frozen linkage gate still applies. A separately documented immutable bounded derivative or a strong byte validator for the exact request would be new evidence. Local effective PSF, science masks, and data access remain unresolved. No branch, visual, or photometric science evaluation was performed.

## Offline replay

With the project’s Python virtual environment active. Verified with Python 3.11.8, Astropy 7.2.0 and NumPy 2.4.6.

```sh
shasum -a 256 -c manifest.sha256
python3 audit_receipts.py | diff - identity-evidence.json
python3 verify_geometry.py
shasum -a 256 -c manifest.sha256
```

`range_headers.py` is the exact archived acquisition implementation. Offline replay requires neither the archive network nor a fresh GET.
