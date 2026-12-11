# EXP-0151 · DR17 field-matched SDSS response

Two admitted Galaxy Zoo 2 DEV stamps have exact SDSS parent-frame and `psField` identities. Their sampled r-band responses provide a field-matched calibration for native SDSS imaging. They leave EXP-0086’s 0.35″ frozen hybrid witness unresolved. The r-band response is sampled near 0.396″ per detector pixel, and the witness combines a separate ground pupil and F814W profile. No frozen assertion, renderer or production input changed.

## Admission and exact metadata

The source cohort records calibrated linear g/r/i stamps drawn from DR17 frames and explicitly assigns both Galaxy-JEPA probe train and Splat DEV. Replayed those assignments from the stored SSD metadata, verified the source cohort and frozen manifest hashes, and matched run/rerun/camcol/field and unrounded positions against official DR17 `PhotoObjAll`. The scratch scripts export only admitted public targets and aggregate protected footprint distances. No protected image was opened.

A conservative target-centred full-field diagonal was insufficient to admit any of 12 candidates. Three candidates with the strongest preliminary sky separations were followed to exact corrected-frame header metadata. Strict HTTP 206 probes decoded only the primary FITS headers from a compressed prefix and stopped before image array output. Rerun, camera column, run, field number and 2,048 × 1,489 ICRS TAN geometry match the catalogue. The 0.48–0.56 native-pixel difference between catalogue and TAN target positions is consistent with the half-pixel PHOTO coordinate convention. The remainder can include full astrometric distortion terms absent from the primary WCS. No complete frame or corrected-frame science array was opened. [SDSS DR17 imaging geometry](https://www.sdss4.org/dr17/imaging/imaging_basics/) · [Corrected-frame astrometry and calibration](https://www.sdss4.org/dr17/imaging/images/)

| Admitted target | Run/rerun/camcol/field | Minimum protected-corpus footprint clearance | Released PSF calibration |
| --- | --- | ---: | --- |
| `1237661871875752068` | 3818/301/2/307 | 339.68″ | `psField-003818-2-0307.fit` |
| `1237667293192782023` | 5080/301/4/224 | 190.60″ | `psField-005080-4-0224.fit` |

Both rows clear the 120″ margin in both frozen benchmark manifests and against the protected probe/GZ2 metadata footprints. The exact TAN footprint of the other tested candidate clears overlap but has an 84.63″ margin against the corpus, below the chosen guard. Its PSF coefficients were never downloaded. The archived eligible calibration files match the exact ranged native headers, sizes and public SAS paths. Raw coefficient FITS stay in `local-raw/`, outside Git. [SDSS calibrated frame and psField endpoints](https://www.sdss4.org/dr17/imaging/pipeline/)

## Native reconstruction

Use the FITS g/r/i KL eigenimages in HDUs 2–4 and the documented polynomial in PHOTO row and column, with 0.001 scaling. Reconstruct all four delivered eigenimages in each band. Verify polynomial evaluation independently by a direct sum and retain the full signed 51×51 surface. Report native sampled half-maximum cuts along detector rows and columns, signed wing integral, and pixel-centre encircled fractions. The field summary table’s fitted catalogue width is preserved as a different measurement. Vary position over the target, centre and four interior detector points. [SDSS reconstruction method](https://www.sdss4.org/dr17/imaging/images/) · [PyDL position convention and template layout](https://pydl.readthedocs.io/en/latest/_modules/pydl/photoop/image.html#sdss_psf_recon) · [SDSS PSF field quality](https://www.sdss4.org/dr17/algorithms/image_quality/)

| Field | Target r PSF row/column FWHM | Field catalogue r `psfWidth` | r fit stars |
| --- | ---: | ---: | ---: |
| 3818/2/307 | 1.075″ / 1.019″ | 1.241″ | 41 |
| 5080/4/224 | 0.988″ / 1.014″ | 1.196″ | 48 |

The reconstructed response is field and wavelength dependent. The released calibration itself is star-informed. It does not establish an independent set of held-apart calibration stars. The primary field g kernel has −9.20% signed negative integral over 51×51 samples and a 21.51% L1 change if the fourth template is dropped. The r signed negative integral is −0.87% to −0.96%. Negative KL samples and outer-wing tails require explicit handling and separate validation before treating these kernels as nonnegative physical PSFs in the forward model. The plot uses positive samples at the common log display scale. White inner pixels represent nonpositive values. The ratio of integer-pixel cardinal to diagonal values in the report uses different radii and is deliberately labelled geometry-only.

The selected 3818 local DEV stamp produced no point profiles meeting the geometric screen. In the second stamp, a compact profile at cutout pixel (69, 241) is a clean primary PHOTO type-6 match within 0.216″ after reproducing `Cutout2D`; a catalogue parent is flagged as deblended. Its observed geometric Moffat FWHM is 0.960″, compared with the model’s sampled r-axis widths of 0.993″ and 1.021″ at the star. The estimators differ and the source may have participated in the pipeline fit. The other screened profile is type 3 and excluded. These are sanity checks, with no star-independence or field-wing precision claim. They do not resolve the subpixel witness, align the HST and SDSS pupil orientations, or reproduce a diffraction spike angle.

All signed kernels are saved locally in `local-raw/reconstructed_psfs.npz`. Each array is a native 51×51 unit-sum response with its negative samples preserved, keyed by `objectID_band_position`. The target keys end in `_galaxy`. The archive digest is recorded in `reconstruction.json`. The stable callable is `native_psf(table, row, col)` in `reconstruct.py`, with PHOTO row and column coordinates.

## Replay

Run `sh replay.sh GALAXY_JEPA_ROOT GZ2_PROBE_ROOT` with the existing Galaxy-JEPA Python environment and immutable raw calibration FITS staged in the package’s `local-raw/` directory. The SSD is opened read-only for metadata, and the three probed frame headers are already recorded. A replay uses only the two permitted staged DEV stamps and reuses the bounded CAS point-match record. Optional public metadata reacquisition is available in `cas.py`, `native_headers.py`, and `point_match.py`; the strict range probes leave unexpected response bodies unread. Validate the lightweight artifact manifest with `shasum -a 256 -c manifest.sha256`.

The local verified kernel pack is under `iteration16_takeover/sdss_native_psfield_calibration`.
