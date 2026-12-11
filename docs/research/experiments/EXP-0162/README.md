# EXP-0162 | Separating fine-cloud representation, ray sampling and depth sorting

## Question and decision

Can a point source be assigned a stable finite dust column in the internal along-arm geometry before altering the stellar generation? This isolated CPU experiment separates three mechanisms. It compares a positive continuous Gaussian reference with converged integration over the current atlas formulas, then measures what changes when only five atlas samples are used. It also evaluates a centre-depth idealisation using the same Gaussian columns as the reference. This is an attribution diagnostic. There is no shader candidate, GPU run, frozen metric or accepted science change.

## Provenance and reproducibility

- `exp0026-atlas-control.json` and `exp0026-hybrid.json` are the unchanged native archived test outputs. Their SHA-256 values match the EXP-0026 artifact manifest. The selected rows supply the exact packed centres, axes, quaternion, half optical depth and old [FUV, g, F770W] coefficient triplet. The 28 selected archive spots include the two scenarios, the two original orientations and seven original depths. Store the previously measured aperture transmission next to a central analytic reconstruction. These estimators differ.
- `exp0030-camera-spec.json` provides the fixed along-arm world camera, FOV and scale. All five archived display PNG checksums were verified and all 24 linear archive statistics were recomputed with the original tool before this experiment. The CPU transport experiment uses the central ray, with fixed camera orientation and 960×540 pixel geometry. It transplants the same isolated EXP-0026 cloud arrangement by translation so that the anchor lies at the nominal fine-atlas centre. It does not place a detected EXP-0030 star on a measured cloud.
- The `source/` snapshots are exact preimages from the Git revision in `source-head.txt`. They cover the volume splat and resolve, trilinear look-up, shell ray path, fast point raster, volume uniform generation, camera implementation and independent Gaussian column reference. The archive, raw data, figure and commands are covered by `manifest.sha256`. No unrelated local overlay was copied.

From the Galaxy-JEPA workspace:

```sh
private="$(cat /tmp/rosse-exp0162-latest)"
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python "$private/compare.py" > "$private/replay.json"
cmp "$private/replay.json" "$private/report.json"
.venv/bin/python "$private/summarize.py" "$private/report.json" | cmp - "$private/summary.json"
MPLCONFIGDIR="$private/mpl-cache" .venv/bin/python "$private/plot.py"
(cd "$private" && shasum -a 256 -c manifest.sha256)
```

## Fixed cases and operators

The literal archive cases are one local fine cloud with axes 0.032, 0.026 and 0.012 h_R, and a broad tilted cloud with a vertically thin sheet whose long axes keep it in the coarse cascade. The second is the original `broad-with-thin` fixture. It does not exercise true fine/coarse overlap. A third, explicitly manufactured case combines the unchanged archived broad cloud with the small archived cloud recentered at the same ray anchor. Each cloud retains its archived packed half `tauV0` of 0.39990234375, covariance and rotation. The exercise has no source colours, detector response or source intensity fitting. Report transmission relative to the same unit unattenuated flux in each band so source projection gain cancels.

The central direction of the 65° along-arm world camera is approximately (−0.416824, 0.908978, −0.004018). The nominal fine half-extents are 1.028022, 1.028022 and 0.596253 h_R. Coarse half-extents are 4.6, 4.6 and 1.65 h_R. The fine spacing is 0.0397502 h_R in depth. At fixed position and covariance, put the point −1, 0 and +1 line-of-sight cloud σ from the anchor, with positive depth farther from the observer. Translate only the fine grid along world z by 0, 1/4, 1/2, and 3/4 voxel. Independently translate the eye along the same ray by 0 or 1/2 depth voxel at each fixed grid setting with the world point and cloud unchanged. These are isolated perturbations. The production renderer ordinarily recentres its fine volume with camera motion. Use the extant EXP-0026 inclined central ray as a geometry cross-check with the same cloud inputs and the 1.85 h_R fine-radius cap. Each of the three scenes has 24 fly-axis cases and three secondary direction cases, for 81 cases plus three zero-opacity checks.

The analytic reference integrates nonnegative extinction from observer to source through the coarse box support and cross-checks every per-cloud error-function evaluation against independent SciPy adaptive quadrature within 2e−11 absolute optical depth. The fixture's on-minor-axis infinite optical depth normalizes the 3D density. The spectrum uses the same archive attenuation coefficients in each operator. The raw report retains uncapped optical depths. Converted transmissions share a 28 optical-depth saturation ceiling for comparison with the current shell marcher.

The dual atlas includes the shader's axis floor, size and position routing, voxel prefilter, integer support cap, ellipsoidal cutoff, splat normalization, fixed-point accumulation, half-float texture storage, sampled position taper and trilinear interpolation. The same CPU atlas is integrated at 8,192 and 16,384 ray midpoints and at the current five equally spaced midpoints. The volume formula uses float64 geometry with exact encoded cloud inputs and explicit storage quantisation. This approximates WGSL rather than replaying f32 arithmetic, hardware interpolation or actual GPU atlas bytes. It excludes scattering, diffuse emission, production visibility and all later composition. It tests the in-box star endpoint branch, not the outer endpoint's foreground texture shortcut.

Centre sorting here assigns the full finite observer-to-back-boundary column if the cloud centre precedes the source and zero otherwise. At a centre tie both orderings are reported. It is a diagnostic analogue of the production tiled point shortcut, and does not reproduce pixel sorting keys, material texture, clipping or stopping logic. The coarse and fine components route each input optical-depth weight once; a cloud promoted to the fine cascade contributes zero coarse weight in these central tests. The analytic multicomponent field also sums each cloud once.

## Measured result

The dense atlas converges within 7.73e−8 absolute τV across cases. All zero-opacity methods returned exactly one in every band. The report and summary replay byte-identically.

Mean absolute transmission errors across the 24 main internal cases per scene are below. The three numbers in each cell correspond to FUV, g and F770W.

| Source arrangement | Converged atlas vs analytic | Five samples vs converged atlas | Five samples vs analytic |
|---|---|---|---|
| Fine only | 0.2835, 0.2203, 0.00883 | 0.3928, 0.1407, 0.00410 | 0.6763, 0.3611, 0.01293 |
| Broad + thin coarse sheet | 0.0994, 0.3465, 0.11595 | 0.0010, 0.0023, 0.00024 | 0.1004, 0.3471, 0.11588 |
| Broad + true fine, manufactured | 0.0650, 0.1579, 0.00936 | 0.0860, 0.0970, 0.00412 | 0.1510, 0.2549, 0.01349 |

At nominal fine-only centre depth, FUV transmission was 0.1111 for the independent column, 0.5036 through the converged atlas and 1.0000 at the five sample sites. Centre sorting gives 1.0000 or 0.01235 at the same tie. At this depth the five samples missed the fine cloud at every tested grid and translated-eye setting. Across the fixed-eye phase sweep, the converged fine-only FUV transmission also changed substantially, despite fixed continuous density and source position. Adding more taps alone cannot correct that representation dependence. The broad-plus-thin coarse case instead shows little sampling error and larger representation error, particularly in g. In the true broad-plus-fine case both approximations matter. Small absolute F770W changes in this comparison reflect its much weaker archived extinction coefficient.

[Representative finite-source transmissions at nominal phase](transmission.png). [Raw optical depths, cascade contributions and controls](report.json). [Compact quantitative summary](summary.json).

## Observational limits and next action

The checked EXP-0030 and EXP-0036 views show a narrow point-rich arm band, knots and extended dust striations. The archive provides aggregate linear component images without source-by-source distance or native admission. Its 6–48 pixel midplane statistic spans about 0.74–6.86° at the image centre. At an assumed 1 kpc this corresponds to roughly 13–120 pc; source depth changes that physical scale. The admitted GLIMPSE l030 I1/I4 field is about 4′ across at 0.60″ sampled pixels. It provides projected crowding and diffuse structure context, without matching the synthetic optical beam, sightline or distances. M51 at 104 pc matched beam supplies a resolved external arm constraint, and the SDSS studies constrain instrument response and coarse morphology. Neither establishes a local Galactic three-dimensional dust geometry.

The next native test should isolate a stable set of compact host contributors from shell stars and other emitters at the along-arm pose and a translated return. Preserve intrinsic spectra, source and cloud IDs, near clipping, projection geometry and admitted point sets, and measure depth-conditioned residuals of the finite column. Distinguish exact native A/A and adaptive near-plane effects using EXP-0031 and EXP-0063. Compare a bounded fine-support integration against the CPU oracle while keeping the shared opacity ownership and diffuse emission fixed. Record native counters and timing separately. If the accurate transport leaves the clear depth-conditioned point organisation unchanged, test the source-placement hypothesis in a separate candidate. The present results establish numerical leverage without deciding whether specific archived stripes or knots come from either mechanism.

## Portable replay setup

Run the commands in a scratch copy. Restore the exact pinned source with `sh restore-reference-source.sh ROSSE_WORKTREE`. Copy the [EXP-0030 camera spec](../EXP-0030/spec.json) to `exp0030-camera-spec.json`. The two exact EXP-0026 witness matrices are included. Reproduce the numerical report with `python compare.py > replay.json`.
