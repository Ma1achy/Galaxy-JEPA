# EXP-0180 · Orion Bar distance and attenuation reference

M42 is an existing DEV object. The Orion Bar provides a resolved comparison between an ionized region and a molecular dissociation front, with independent radio-parallax distances and published estimates of foreground and internal attenuation. Gaia support in the two local cones is insufficient for a separate stellar distance bracket.

## Admission and distance

Both frozen manifests matched their previous checksums. Six Orion/M42 aliases are DEV and none are protected. The published H II and DF3 template centres are 22.302″ apart. Both 6″ count cones and the wider 120″ Orion Bar support cone fit within the conservatively inscribed radius of the existing 8.4′ DEV 2MASS parent. The 120″ cone clears the parent boundary by 19.10″ and all protected footprint bounds by at least 108,260.96″. [M42 identities](https://simbad.harvard.edu/simbad/sim-id?Ident=Orion+nebula) · [Published template coordinates](https://doi.org/10.1051/0004-6361/202348244)

The recent VLBA reduction gives 388.5 ± 1.7 pc for the ONC. An earlier survey gave 388 ± 5 pc, and the 2007 result was 414 ± 7 pc. A coarser dust reconstruction places the Orion A head near 400 pc. These measure regional geometry and distance, with unresolved depths for the individual emitting surfaces. At 388.5 pc, the two template centres are separated by about 0.042 pc in projection. [Dzib et al.](https://arxiv.org/abs/2602.22048) · [Kounkel et al.](https://doi.org/10.3847/1538-4357/834/2/142) · [Menten et al.](https://arxiv.org/abs/0709.0485) · [Orion A dust geometry](https://doi.org/10.1051/0004-6361/202038708)

## Product and source coverage

MAST CAOM confirms the public ERS 1288 products and nominal coverage. The published H II extraction is 1.26″×2.5″ and DF3 is 1.0″×2.654″. Both circumscribed aperture circles are within the selected archive polygons. Minimum NIRSpec border margins are 0.40″ for H II and 1.55″ for DF3. DF3 has 3.58″ margin in F770W. Polygon coverage does not establish active detector support, registration or the valid PSF kernel. Neither full 6″ stellar-count cone is eligible as a NIRSpec raster request. [Exact selected metadata](selected-products.json) · [MAST access](https://jwst-docs.stsci.edu/accessing-jwst-data/mast-api-access)

| Product | Native sampling | Published resolution | Role |
| --- | ---: | ---: | --- |
| NIRCam F212N, o001_t011 | 0.031″ | 0.072″, ≈28 au | H₂ morphology with continuum treatment |
| NIRCam F335M, o001_t011 | 0.063″ | 0.111″, ≈43 au | Aromatic-band and continuum emission |
| MIRI F770W, o015_t012 | 0.11″ | 0.269″, ≈105 au | Mid-IR emission |
| NIRSpec G140H/G235H/G395H, o003_t014 | 0.10″ | 0.075–0.173″ | Aperture-matched near-IR line ratios |

The CDS Orion Bar release provides five template spectra in MJy/sr and observed line intensities in mW m⁻² sr⁻¹. The line inventory is J/A+A/685/A74/tableb1, and table3 carries selected H₂ intensities and model-corrected values. G140H, G235H and G395H spectra are published separately. None were retrieved. [Imaging table](https://doi.org/10.1051/0004-6361/202346747) · [NIRSpec angular resolution and apertures](https://doi.org/10.1051/0004-6361/202348244) · [CDS release metadata](https://vizier.cfa.harvard.edu/viz-bin/VizieR-3?-source=J%2FA%2BA%2F685%2FA74)

| Aggregate query | All Gaia DR3 | Astrometric quality | Foreground | Background | Gaia XP |
| --- | ---: | ---: | ---: | ---: | ---: |
| H II 6″ | 1 | 0 | 0 | 0 | 0 |
| DF3 6″ | 0 | 0 | 0 | 0 | 0 |
| Bar support 120″ | 249 | 94 | 2 | 0 | 100 |

The anonymous Gaia count uses parallax S/N >10 and RUWE <1.4. The distance brackets require 2σ parallax intervals wholly nearer than 340 pc or farther than 445 pc. The XP column counts all XP extinction records without applying a depth quality criterion. Strong selection by brightness, extinction and crowding limits interpretation. The anonymous counts establish available catalogue support and give no evidence that background stars are physically absent. [Gaia DR3 schema](https://dc.g-vo.org/tableinfo/gaia.dr3lite) · [Gaia XP extinction schema](https://dc.g-vo.org/tableinfo/xpparams2.main)

## Separate resolved emission-path control

Peeters et al. use Paδ/Brγ Case B ratios and a specified extinction curve with R_V=5.5 to estimate foreground A_V of 1.5 mag for H II and 1.4 mag for DF3. The H₂ 1–0 S(1) 2.122 μm and O(5) 3.235 μm transitions share an upper state. Their observed ratio after foreground correction constrains internal differential attenuation to the molecular emitting layer. The DF3 internal A_V estimates are 1.28 mag with a screen or 2.30 mag with intermingled dust and gas. These are different geometry assumptions and do not measure a stellar host opacity. The projected H II control is an ionized template with measurable foreground extinction. It is not certified cloud-free. [Peeters et al., Table 1 and §§6.1, 6.4](https://doi.org/10.1051/0004-6361/202348244)

The bounded follow-up should recover the published observed line ratios in the fixed templates, retain continuum and cross-grating uncertainty, and forward the foreground screen and internal transport alternatives separately. F212N/F335M/F770W can support an emission morphology comparison after PSF matching. A renderer mechanism comparison should respect the line-emitting geometry and the measured uncertainty.

## Replay

Run `PYTHON=/path/to/python sh replay.sh ROSSE_WORKTREE` with NumPy and Astropy. It verifies the compact records and recomputes the frozen split gate. The online archive script replays aggregate Gaia/XP counts or MAST metadata. The footprint script derives the compact aperture margins from the online metadata. No images, individual stellar data, spectral table rows or protected identifiers were retrieved. Publication PDFs and the full API response remain outside the shareable package.
