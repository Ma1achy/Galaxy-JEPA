# EXP-0293 Antennae gas archive preflight

Metadata study only. Science bytes read **0**. The objective is to determine whether an independent resolved gas tracer can discriminate a compact, hierarchical or connected-arc signal. The archival views are of the interacting Antennae and have no stage-matched interpretation for a manufactured time-zero scene.

## Results

| Metadata item | Band 7 North | Band 7 South |
| --- | ---: | ---: |
| ALMA project | 2011.0.00003.SV | 2011.0.00003.SV |
| NAOJ JVO ID | ALMA00000004 | ALMA00000009 |
| Nominal image and pitch | 500 × 500 × 1 × 1 at 0.13″ | 750 × 750 × 1 × 1 at 0.13″ |
| HEAD-advertised bytes | 1,111,680 | 2,350,080 |
| Catalogue ICRS RA bounds, deg | 180.4611 to 180.4802 | 180.4608 to 180.4894 |
| Catalogue ICRS Dec bounds, deg | −18.8765 to −18.8585 | −18.8991 to −18.8720 |
| Positive DEV margin with 10″ guard | 54.57″ | 30.74″ |
| Smallest protected sky margin across both screens | 36,460.88″ | 36,378.22″ |

Both are released as public, self-calibrated line moment names ending in `.Clean.pcal1.image.mom0.fits`. The target-list polygons are nominal image footprints. These products have separate footprints and moment windows. No compact product was found with both nuclei, a common moment window and verified primary-beam support. The two projected tiles cannot be treated as a single matched annular tracer. The archive also exposes smaller legacy Band 6 North/South moments (432,000 B and 720,000 B). They belong to a distinct early Band 6 reduction and have no established identity with the combined 55 pc map. The named products, independent HEAD receipts and catalogue coordinates are in the attached JSON. [ALMA SV release](https://almascience.hq.eso.org/alma-data/science-verification/antennae-galaxies), [NAOJ target listing](https://jvo.nao.ac.jp/portal/alma/sv.do?action=target.info&target=Antennae_Galaxies&orderBy=dataset_id&order=desc&limit=20&offset=0&showAll=false), [NRAO CASA 6.6.6 reduction](https://casaguides.nrao.edu/index.php?title=AntennaeBand7_Imaging)

The ALMA SV CO(3–2) reference rest frequency is 345.79599 GHz. The modern CASA recipe documents 0.13″ imaging samples, LSRK, continuum subtraction, mosaicked imaging, phase self-calibration and separate North/South moment-0 selections (channels 35–60 and 13–62). Those recipes export moments from the `.image` convention. CASA names primary-beam-corrected images separately as `.image.pbcor`; the JVO name suggests an uncorrected image but neither naming nor the modern recipe establishes equivalent processing for the 2012 JVO bytes. The exact native WCS, BUNIT, beam ellipse, moment window, correction state, sensitivity and mask remain unverified. The original SV study used 25–200 m baselines and reports lost sensitivity above about 4″ and only about half the single-dish flux in the tested overlap. At 22 Mpc, 1″ is 107 pc and 4″ is 427 pc. At 18.1 Mpc those are 88 and 351 pc. Sample pitch is not resolving power. [NRAO CASA 6.6.6 reduction](https://casaguides.nrao.edu/index.php?title=AntennaeBand7_Imaging), [Herrera et al. 2012, §2](https://www.aanda.org/articles/aa/pdf/2012/02/aa18317-11.pdf)

Brunetti et al. report a materially different CO(2–1) combination for project 2018.1.00272.S. It combines extended and compact 12 m, ACA and total power at a 0.51″ circular beam, 55 pc at 22 Mpc, with 0.255″ pixels and ~2.54 km/s channel spacing. Their feathered flat-noise cubes have ~0.24–0.25 K RMS and the paper cites a ~5% calibration assumption. Live ESO DataLink for the four relevant members exposes configuration-specific products and documentation, with no reference to the combined paper cube or a bounded SODA resource in those responses. Data Availability offers final author products by reasonable request; no external request was made. Machine-readable Table 2 is described as binned beam-scale property data and cannot provide the continuous image transfer function or masks. [Brunetti et al. 2024, §§2.1–2.2 and Data Availability](https://arxiv.org/html/2404.04555v1), [ESO ALMA archive](https://almascience.eso.org/aq/)

## Frozen aperture and replay

`split_gate.py` validates the pinned primary and extended manifest hashes used by the existing resolved DEV route, screens the normalized Antennae, Arp 244, NGC 4038 and NGC 4039 aliases on each, and computes a guarded enclosing sky cap for each actual JVO polygon. The positive parent is the immutable Antennae DEV optical envelope; the 144″ inscribed cap is a conservative subset of its 288″ square. Object counts are DEV 1/4 and HOLDOUT 0/0, and all minimum exclusion margins are emitted solely in aggregate. No protected reference images were opened. `geometry.json` has the reproducible gate. The 10″ budget includes the guard for native footprint confirmation and any later scope check; it does not establish sensitivity or authorize a newer product.

```sh
.venv/bin/python /tmp/rosse-exp0293/split_gate.py .worktrees/s0-splats
.venv/bin/python /tmp/rosse-exp0293/test_mock_north_header.py
```

`archive-metadata.json` records live metadata queries. The raw portal and service responses stay in scratch. The North verification program requires exact primary coordinates, a documented restoring beam, recognized line-integrated units and rest frequency, and complete classification as one FITS HDU for a possible single-entity transfer. It never opens image arrays and was tested with synthetic headers. No range or full GET has been attempted. The exact catalogue coverage and named format leave **archive layout, footprint, and PB support unresolved**. See `north-next-preflight.json` for the next conditional steps. A server returning 200 to a future authorized exact range must be rejected at response headers before reading its body.

## Proposed comparison if the remaining gates pass

Use one North product and inside one PSF- and PB-qualified support region first. Predeclare one physical distance, a matched beam and pixel support, the velocity extent, a positive PB threshold and an independent noise/blank-area definition. Compare masked 1–4″ projected ridge continuity and angular occupancy against instrument-forward hierarchical and ring controls, with short-spacing suppression, negative sidelobes, and covariance reported. A missing diffuse component, a missing annulus, and whole-system molecular morphology remain outside this product's evidential scope. The feathered map with independent masking is the stronger route for those questions.

The tracked `split_gate.py` is whitespace-normalized. The original manifest verifies the exact copy in the ignored Iteration 16 evidence directory.
