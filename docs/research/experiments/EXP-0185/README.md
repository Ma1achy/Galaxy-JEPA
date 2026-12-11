# EXP-0185 · CPU labelled spiral-ridge witness

**Disposition: inconclusive for astrophysical attribution.** The matched-resolution optical archives do not give persistent, independently validated primary labels under this automatic tracker. The manufactured branch fails the attachment gate at one of the two matched beams. These failures preclude using the result to calibrate pitch, relative tracer weighting or branching.

## Method

Replay the hash-verified EXP-0084 M51 R/I, M61 r and EXP-0067 F814W arrays for seeds 7, 628 and 941. Keep the 2.70–6.24 kpc radial grid and focus on the beyond-M61-bar interval above 3.8 kpc. Smooth on the sky to 200 or 220 pc projected FWHM with the same Gaussian approximation and WCS projection as EXP-0084. Use the nominal intersection across the three observational and three synthetic maps, a stricter intersection over ±5° PA and ±3° inclination for both galaxies, and a 54° wedge removal. Count lengths in the largest nominal deprojected beam (~218 or 240 pc). Its effective width varies with position and direction. All optical inputs were admitted DEV products. No downloads, protected inputs, rendering changes or GPU work.

The witness links interpolated local azimuthal peaks through consecutive radii using one-step angle prediction. Peak prominence uses 4.5% of the image's robust range with a 6.5% sensitivity. Anchors must cover a fixed pivot and be over 105° apart at that radius. Attachment requires ≥3 deprojected FWHM of separated arclength at ≥1-FWHM normal offset, start within 1.6 FWHM, backward extrapolation within 1 FWHM, and relative junction saddle ≥0.50 on unmasked pixels. The gate uses a one-step tangent and does not establish connected two-dimensional emission. The monotonic-radius tracker does not recover multiple azimuths at one radius on a true winding reversal.

The manufactured variants use two narrow angular profiles. Pitch shifts both fixed-flux centrelines with a smooth bump. Weight moves light between fixed nonantipodal centrelines. An antipodal pair supplies the exact even-harmonic phase null. A connected branch diverts a tapered fraction of annular arm flux to a continuous offshoot. Negative controls plant a detached arc, a shoulder and a periodic knot chain. Rasterize, convolve and sample before applying masks. These clean manufactured positives do not establish sensitivity on real backgrounds. The phase calculation uses simultaneous modes 1–6 and angle coverage/condition cuts without EXP-0076's signal-amplitude and RMS gates. Interpret large masked differences as estimator sensitivity, especially near cancellation.

## Manufactured results

| Check | Outcome |
| --- | --- |
| Largest relative pre-PSF annular flux change | 3.92 × 10⁻¹⁶ |
| Antipodal reweighting, pre-PSF peak m=2 phase shift | 1.27 × 10⁻¹⁴° |
| Nonantipodal reweighting, pre-PSF peak m=2 shift | 8.38° with fixed centrelines |
| Pitch bump | 5.73° maximum planted shift. At 200 pc and full support both labelled ridges reach 6.34° and 6.29° excursions from the corresponding unperturbed true centres. Weighted centres move 0.84° and 0.49°. |
| Attached bridge after flux debit | At 220 pc in full and shared nominal masks, attachment .980 FWHM, saddle .714, separated run 13.25 FWHM. At 200 pc attachment 1.103 FWHM and saddle .578 fail the unchanged 1-FWHM gate. Both wedge trials unresolved. |
| Detached branch / shoulder / knot chain | No attached detections at any beam/mask cell. Exact detached-vs-attached phase excursions 12.28° / 12.67°. |
| Mask sensitivity | Antipodal null rises to 1.64–1.66° on the common mask and 3.44–3.59° with a wedge. The apparent branch and detached phase excursions on the common fit both exceed 33°. |

## Actual DEV inspection

Opened controls.png and observations.png. The panels show polar images at a per-panel percentile stretch, with detected fragments in cyan and selected anchors in orange. **White gaps are invalid shared-mask pixels, not recorded bright structures.** At 200 pc the control mask removes one primary anchor even in simple positive injections. M51 R follows one winding trajectory through much of the aperture but deviates from the centre of the broad bright ridge in the outer rows. Its other anchor is short and beside an arm-like track. M51 I selects two short bright features rather than consistently labeling the longer corresponding arms. M61's selected segments sit beside stronger ridges in parts of the image and terminate near 4.6–4.8 kpc. In synthetic maps many cyan tracks trace compact fragments, and the orange marks sometimes select those features. These are apparent tracker identity errors from the inspected images.

At 200 pc the nominal R/I pair does not yield comparable anchors. At 220 pc two pairs match over 10 and 14 contiguous radial samples (median same-radius arc offsets .028 and .062 beam). This agreement varies by beam and does not establish correct labels. Across all tested pose, mask, beam and prominence entries, no M51/M61 evaluation records an eligible attachment. The control failure and identity errors prevent an inference of branch absence. The GZ2 and NGC 300 arrays were not opened. No population inference, renderer change or physical interpretation follows.

## Next independent test

Use geometrically anchored, trace-blind labels with a two-dimensional ribbon graph and explicit ambiguity at gaps. Validate manually supplied endpoint labels on manufactured positives and negatives before interpreting astronomical measurements. Include mirrored branches, a reversal that crosses an annulus twice, narrow peak chains overlaying broad arms, and truncated support. Test paired positive and null controls over admitted, off-arm backgrounds at fixed beam, noise and masks. Require held-out contiguous beam blocks for labels and independently inspected junctions. Keep EXP-0185 unchanged as a negative record.

## Replay

Use the workspace Python environment with NumPy, SciPy, AstroPy and Matplotlib. Run witness.py with the Rosse worktree path as its sole argument and PYTHONDONTWRITEBYTECODE=1. Set MPLCONFIGDIR to writable scratch. Verify outputs with shasum -a 256 -c replay.sha256. Raw arrays remain in the ignored archive under the worktree. The script verifies their bytes against the admitted provenance before reading their pixels.
