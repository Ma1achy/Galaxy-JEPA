# EXP-0313 · Published H II landmarks in AM 0644-741

**Result.** The exact ESO catalogue polygon contains every Table A1 H II position. The prior 70″ circular aperture excludes 73 of those positions, including the documented southwestern Wolf–Rayet region. The earlier full-circle rejection remains correct for that aperture; it does not imply that the nominal polygon misses the measured ring landmarks. No science files, images, previews or FITS headers were requested.

## Inputs and result

The publisher's machine-readable HTML contains 179 Table A1 rows. Four duplicated HTML table renderings agree in all extracted identifiers, sexagesimal positions and H97 cross-identifications. The extraction uses published positions only; it does not read or use line fluxes. No separate machine-readable catalogue was needed. The 2024 study made continuum-subtracted MUSE Hα detections and registered the image through HST F814W and 2MASS to ~0.1″. Its extraction radius is 1.162″, about 556 pc at 98.62 Mpc. H II landmarks are selected peaks from the same optical survey, so the geometry witness is not an independent completeness measurement. [Gómez-González et al. §§2.2–2.3, §3.2 and Table A1](https://academic.oup.com/mnras/article/529/4/4369/7612979#tbl7), [standalone Table A1](https://academic.oup.com/view-large/446102227)

| Published positions | In ESO catalogue polygon | In ESO polygon with 1.262″ clearance | In EXP-0311 object circle |
| --- | ---: | ---: | ---: |
| H II Table A1 | 179 / 179 | 179 / 179 | 106 / 179 |
| Table A1 cross-IDs with Higdon & Wallin 1997 | 101 / 101 | 101 / 101 | 56 / 101 |
| Independent SEST positions on the ring | 14 / 14 | 14 / 14 | 8 / 14 |

The MUSE polygon is the exact ESO record ADP.2020-12-21T13:41:59.340 from EXP-0311, keyed by its original VOTable hash. Each signed clearance is the smallest spherical distance to a bounding great-circle line, with inward orientation established by the catalogue pointing. An independent gnomonic calculation verifies all signs and agrees within 0.000003″. Treating the polygon label J2000 as literal FK5 rather than numerically the same as ICRS changes edge distances by at most 0.0213″ and leaves the clearance counts unchanged. The 1.262″ diagnostic allowance is the 1.162″ published extraction radius plus 0.10″ registration allowance. The smallest H II clearance is 1.6348″ and the median is 12.9562″; a 2.324″ sensitivity margin leaves 177 positions. These are distances to the nominal archive polygon, not empirical error bars or sensitivity/mask checks.

At documented H II ring landmark ID 39, the nominal edge clearance is 8.886″ and the circular-origin distance is 76.262″. The second independently published ring sampling consists of Higdon et al. Table 3 P1–P14 positions; P9–P14 fall outside the 70″ circle. Those SEST beam centres identify where the authors sampled the ring. Their 22″/43″ beam footprints and CO detectability are outside this exercise. The 70″ limit uses the published NED object coordinate selected by EXP-0311. The independent 2011 published nucleus is 35.7015″ away. [Higdon et al. §§2.5 and 3.4.3, Tables 1 and 3](https://doi.org/10.1088/0004-637X/739/2/97)

## Interpretation

The 2024 abundance analysis moves successive ellipse centres between the optical nucleus and the outer ring centre. The Table A1 coordinates and the independent SEST sampling centres demonstrate coverage at locations along the observed ring. The paper does not supply a tabulation of the exact eleven ellipse parameters in Table A1. This experiment measures only published discrete locations, with no reconstruction of the paper's moving ellipses or inference about azimuthal gaps, contiguous valid support, diffuse emission, or continuum coverage. Any future ring-following region must be independently registered, use actual valid footprint and uncertainty masks, and preserve line/continuum common support. The EXP-0311 acquisition limits and frozen split remain unchanged. The sky geometry figure was rendered from positions and polygon only.

## Reproducibility

Original publication bytes and the transcribed 179-coordinate working CSV remain scratch-local. The publisher HTML was served by the text endpoint identified in source-metadata.json with no embedded resources fetched. Replay using Astropy, NumPy and Beautiful Soup:

```sh
python positions.py /tmp/rosse-exp0313/publisher-article.local.html docs/research/experiments/EXP-0311 /tmp/rosse-exp0313/replay
python figure.py /tmp/rosse-exp0313/replay docs/research/experiments/EXP-0311
shasum -a 256 -c manifest.sha256
```
