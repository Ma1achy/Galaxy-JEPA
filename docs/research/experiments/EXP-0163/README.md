# EXP-0163 · Metadata gate for an independent cluster-age reference

NGC 1566 is excluded from development. Shabani et al. measured stronger cross-arm cluster-age gradients there than in M51a, which made it a scientific contrast for EXP-0160. The frozen manifests assign an alias of the physical object to HOLDOUT and its centre lies 10.87″ inside a protected footprint. An alternate field of the same galaxy would share the excluded identity. [Shabani et al.](https://doi.org/10.1093/mnras/sty1277)

## Frozen partition evidence

The replay screens the two frozen observation manifests by published aliases and computes a conservative angular clearance by subtracting the square-footprint half diagonal from the centre separation. It emits aggregate counts and clearance. The 10′ candidate cap is a coarse preflight envelope for an archive header, independent of any proposed science cutout.

| Candidate | DEV / HOLDOUT alias rows across both manifests | Minimum clearance at centre | Count intersecting 10′ cap | Result |
| --- | ---: | ---: | ---: | --- |
| NGC 1566 | 5 / 7 | −10.87″ | 7 | Excluded |
| NGC 3627 | 3 / 5 | −355.44″ | 5 | Excluded |
| NGC 1672 | 3 / 0 | +19,874.82″ | 0 | Positive object screen and separated sky footprint |

NGC 1672 has existing extended DEV WISE, 2MASS and HST-wide registrations. Its compact-cluster observations provide a candidate for a barred-environment control. A positive object screen and the archive WCS do not establish local age completeness or eligibility for an unbounded collection of galaxies. [SIMBAD NGC 1672](https://simbad.harvard.edu/simbad/sim-id?Ident=NGC%201672) · [PHANGS survey overview](https://archive.stsci.edu/hlsp/phangs)

## NGC 1672 archive footprint and catalogue access

Raw requests read exact 2,880-byte FITS header blocks only, with strict HTTP 206 and Content-Range checks. F275W, F336W, F435W, F555W and F814W all have 10,000 × 10,000 pixels at ≈0.03962″ sampling. The largest enclosing four-corner cap is 290.21″ about ICRS (71.427083°, −59.247194°), leaving ≥19,584.61″ clearance to protected footprints. Exact WCS coordinates, FITS header hashes and response status are in [alternate_hst_headers.json](alternate_hst_headers.json). The corresponding science links were extracted from the official HLA display URL without opening the viewer. No science pixel arrays or catalogue rows were opened for any candidate. [MAST PHANGS archive release](https://archive.stsci.edu/hlsp/phangs)

Use D = 19.40 ± 2.93 Mpc, PA = 134.3 ± 0.4° and inclination 42.6 ± 12.9° from the PHANGS–ALMA geometry. The sampling is 3.73 pc per pixel at the adopted distance. This does not measure the PSF or imply individual stars can be resolved. The projected angular major-axis radii for the common 2.7–5.2 kpc EXP-0160 scale are 28.7–55.3″ and the nominal projected minor-axis radii 21.1–40.7″. The WCS bounds contain these regions. Actual common exposure, local PSF and completeness require weight masks and empirical checks. The substantial inclination uncertainty and bar environment motivate masking the centre, bar and bar ends and measuring clean outer-arm sectors separately from M51. Do not assume the entire common radial span is usable. [PHANGS–ALMA survey geometry](https://doi.org/10.3847/1538-4365/ac17f3) · [PHANGS environmental-mask example](https://www.aanda.org/articles/aa/pdf/2024/10/aa50730-24.pdf#page=25)

PHANGS-CAT DR5 releases physical properties in survey-wide FITS tables including excluded galaxies. The public MAST table does not offer per-galaxy DR5 files, and no bounded server-side NGC 1672 age query was verified. Published DR5 SED-Treefit uses Hα and location relative to spiral arms when choosing a model grid for some populations. This would introduce arm-location information into the response under test. PHANGS-CAT DR4 documents per-galaxy class-1/2 photometry, but the tested official DR4 URL patterns returned 404 and the latest overview links the consolidated DR5 instead. The DR3 age catalogue does not cover NGC 1672. [MAST PHANGS-CAT release notes](https://archive.stsci.edu/hlsp/phangs/phangs-cat) · [PHANGS analysis describing SED branch selection](https://doi.org/10.3847/1538-4357/ae9753)

The usable next acquisition is a confirmed target-only DR4 class-1/2 table or an archive-side target-only subset limited to calibrated DR4 magnitudes and errors, together with applicable quality and exposure metadata. Freeze the eligible footprint and local completeness test first. Fit age, reddening and mass without using arm position, arm-side sign, or Hα to select a model branch, and propagate age uncertainties and alternative extinction priors. Derive tracks from independent red continuum before opening ages. Check whether bins contain enough well-supported visible compact clusters per environment before making any cross-arm comparison. The verified result here is limited to the metadata admission and acquisition blockers.

## Replay

Run `sh replay.sh GALAXY_JEPA_ROOT` to verify the aggregate frozen partition results and saved metadata checksums. The three optional online metadata probes are `archive_links.py`, `header_gate.py` and `catalogue_metadata.py`. Run them in that order with the scratch package directory as the sole argument using the Galaxy-JEPA virtual environment. The HST range gate stops after the FITS header and refuses a nonexact response. The catalogue probe issues HEAD only. No package file contains object rows, image arrays or protected manifest entry identifiers.
