# EXP-0189 · Manufactured labelled geodesic ribbon witness

**Disposition: passes the frozen manufactured method screen at 200 and 220 pc projected FWHM.** This experiment measures agreement with known planted paths when supplied with labelled endpoints and tangents. It uses no astronomical observations or generated Rosse scenes. EXP-0185 remains the separate negative result for automatic astronomical ridge attribution.

## Method

The source and thresholds are recorded in preregistration.md, hashed before the run. Render ten manufactured ribbon topologies on a 35 pc square disk grid. Convolve using projected Gaussian beams at 22° inclination. Pair each beam with the same deterministic seed conditions: one clean case and 12 each at 2.5% and 5% post-PSF additive noise, with independently perturbed endpoints and tangents. The analysis knows and removes the exact affine background. A directed 16-neighbour graph excludes low-signal or invalid pixels and enforces tangent agreement near the supplied endpoints. Each candidate branch also needs a parent trace, a start within one effective FWHM of it, and separation by one effective FWHM over at least three effective FWHM of contiguous traced arclength. Effective FWHM refers to the worst disk-plane width, 216 or 237 pc. Tests check abstention as well as location.

## Results

| Outcome across both beams | Count or error |
| --- | --- |
| Supplied-path positive cases | 250/250 required parent traces, including a radial reversal and a broad ribbon with small bright knots |
| Resolved attached opposite-side branches | 100/100 connected detections |
| Detached arc and knot-chain candidates | 0/100 accepted child traces or attachments |
| Unresolved parallel shoulder | 50/50 short-separation children trace their shared ribbon, with 0 classified attachments |
| Child junction masked while parent remains visible | 50/50 child abstentions and 50/50 retained parent traces |
| Primary corridor severed by mask | 50/50 primary abstentions |
| Worst accepted positive p90 centreline error | 0.516 FWHM in the scripted metric, with branch children at most 0.283 FWHM. An independent shared-junction exclusion check gives 0.518 FWHM worst case. |

Opened manufactured.png. At 200 pc the mirrored lines separate as intended; the orange primary continues through the child-mask experiment, while the blue child has endpoint markers and no drawn connection. The detached and knot branches also have markers and no traced edge. In the shoulder image the blue and orange traces share the luminous ribbon without reaching the separation criterion. The reversal follows the arc through a radial turning point. White interior strips are withheld pixels.

## Interpretation

Finite graph distance measures whether a resolved brightness corridor is available under the supplied anchors and support rule. Endpoints, approximate directions, background and contrast are favorable compared with the archived DEV experiment. A distant positive corridor can also be connected through diffuse structure in a real galaxy, where projected appearance alone does not establish a physical association. No evidence about automatic discovery, false-link rates in crowded backgrounds, grade of observational co-spatiality, continuity through an occlusion, branch fraction, or production rendering follows from this pass.

The branch controls transfer part of the parent amplitude to a second 2D ridge. Equal normal widths and amplitude debit do not conserve cross-sectional integrated flux exactly when the ribbon orientation changes and the cutouts taper. The branched image differs by ~2.5% in total projected flux from its unbranched comparison. The simulator here is a topology control, not a controlled photometric or conservation experiment. EXP-0185 retains the separate, exact annular budget and antipodal harmonic checks. The scripted truth score excludes near the first point of each analytic curve. Recomputing with the common branch root for both parent and child still passes the preregistered error threshold.

## Exact next reliability test

With independently fixed broad-ribbon anchors, add the same positive and absence controls to admitted DEV off-arm patches with real foreground structure. Pair the same patch, beam, and endpoint perturbation across attached and detached cases. Use endpoints nominated before seeing fit results and keep annotations blind to the recovered path. Keep deliberately ambiguous endpoints and masked junctions in the denominator. Evaluate false connections against existing unrelated nearby tracks and hold out sky patches and anchor sets. Only then attempt morphology attribution on M51/M61. Preserve the manufactured result as a distinct stage.

## Replay

Use Python with NumPy, SciPy and Matplotlib, setting MPLCONFIGDIR to writable scratch. Run geodesic.py then check.py. The witness generates the figure and per-run report. The checker applies the frozen thresholds and writes gates.json. Validate replay.sha256 to reproduce the recorded bytes.
