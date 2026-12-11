# EXP-0218 · Bounded optical/CO point controls in the published M51 northern set

**Disposition:** the fixed local PAWS/SINGS crop supports a tracer- and resolution-dependent positive control at independently specified H II positions. It does not supply a connected branch label. The published detached S8 region has dual-bright points at 104 pc, providing a concrete counterexample to substituting local brightness for attachment.

## Scope and acquisition audit

This experiment is separate from EXP-0215, which decoded header metadata only, and from EXP-0191/0199 optical-tracer assessments. The EXP-0215 admitted geometry record is preserved and hash checked. Before decoding, verify the exact 721,615-byte opaque local PAWS gzip digest, archived FITS header, float32 encoding and unity scaling. Read each selected row from x=[262,709), y=[378,599) exclusively, translating exactly 98,787 source words (395,148 bytes) to numerical values. Gzip may inflate bytes internally while seeking but does not materialize out-of-crop science values as samples. No CO cube or external source was opened. The corresponding already admitted SINGS continuum-subtracted optical section is x=[583,1024), y=[853,1072), with both source arrays retaining independent WCS and masking. No raw science crops are published in the portable bundle.

The PAWS moment file already contains a dilated integration mask. All selected values are finite, zero negatives and 54,502 delivered zeros. Zeros may mark signal outside the release mask or sensitivity and cannot establish physical gas absence. The exact map beam is elliptical 1.16″ × 0.97″, PA 73°, while the optical PSF adopted from prior literature is approximately 1.6″ circular. No velocity-channel evidence, local CO noise calibration, or empirical cross-instrument registration measurement was performed. [PAWS release](https://www.iram.fr/ILPA/LP003/readme.txt) · [Instrument and reduction study](https://doi.org/10.1088/0004-637X/779/1/43)

Before looking at CO data, fixed the three literature cohorts: 21 spur H II, five parent-arm H II (Schinnerer et al. Table 7), and 27 parent-arm GMC positions (Table 6). The H II catalogue uses HST observations independently of the SINGS narrowband acquisition, but the authors selected and assigned those sites using their CO regions. The GMCs are a known-tracer calibration cohort from the same PAWS CO dataset, not independent astrophysical validation. Positive means higher local aperture contrast than the mean of the two same-radius displaced comparisons. The displaced locations are not proven blank and nearby points share image support. Same-centred cross-band ranks do not identify two source catalog entries as the same astrophysical object. [Published Table 6 and Table 7](https://arxiv.org/html/1701.02184)

## Nominal signed aperture outcomes

Reported columns are counts of positive local-relative contrast in each tracer or both among the complete pairs. The coarse rows lose several parent-arm points at the fixed aperture coverage limit. Positive and negative contrast values are retained without detection claims.

| Matched projected beam | Literature cohort | Paired coverage | CO-positive | Hα+[N II]-positive | Both positive |
| --- | --- | ---: | ---: | ---: | ---: |
| 104 pc | Spur H II | 21/21 | 17 | 16 | 14 |
| 104 pc | Arm H II | 5/5 | 4 | 2 | 2 |
| 104 pc | Arm GMC | 27/27 | 20 | 12 | 9 |
| 200 pc | Spur H II | 21/21 | 12 | 10 | 8 |
| 200 pc | Arm H II | 3/5 | 2 | 1 | 0 |
| 200 pc | Arm GMC | 20/27 | 12 | 7 | 5 |
| 220 pc | Spur H II | 21/21 | 12 | 11 | 9 |
| 220 pc | Arm H II | 3/5 | 2 | 1 | 0 |
| 220 pc | Arm GMC | 18/27 | 10 | 7 | 4 |

The 104 pc spur-H II median CO label-minus-shift contrast is +23.69 K km/s, ranging +18.47 to +25.29 over fixed ±0.5″ CO WCS shifts. The paired positive count varies 13–16/21. The corresponding CO medians over shifts span −0.025 to +4.20 at 200 pc and −0.506 to +1.93 at 220 pc without loss of the spur cohort. The coarse beam, measuring aperture, and displaced-control distance all vary together by protocol. This does not isolate beam convolution effects alone.

S8 is described as detached at the authors’ detection sensitivity. Its three H II markers all give positive CO local-relative contrast at 104 pc through every registration stress, with 2/3 optical and dual positives. At 200/220 pc all three relative contrasts are nonpositive in both bands. This is evidence that even an apparently detached feature can be bright in both tracers while resolving its local structure requires appropriate spatial sampling. It cannot independently establish whether gas is physically disconnected, or whether an unobserved bridge exists. A future physical association requires independent exact contour anchors, known registration and mask provenance, and preferably velocity information under separate archive approval.

## Inspected visual evidence

Opened paired-tracers.png on its 2.5″ common beam. The GMC centers largely follow a bright CO ridge. On the SINGS panel that row often lies along a low-brightness corridor below patches of compact emission. Several orange H II markers fall on bright patches in both bands, while the bright CO arm core and several bright line knots occupy different portions of the image. The two panels use different native pixel coordinates and independent display stretches. White holes are excluded pixels. These differences are measured with matched sky coordinates in the table rather than derived from the display overlay.

## Reproduction

Run witness.py from this experiment directory with the Rosse worktree path, using the workspace NumPy/SciPy/AstroPy/Matplotlib environment and writable MPLCONFIGDIR. Verify replay.sha256. An initial prototype lacked proper angular units for the small WCS shifts and stopped before scores; the replay uses explicit arcseconds. No changes to fixed labels, data scope or aperture geometry followed. No production changes, GPU execution or protected data access.
