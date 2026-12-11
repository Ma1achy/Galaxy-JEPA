# EXP-0304 · CPU adjudication of the 448→1344 raster flux gap

**Decision** · Output area scaling, ordinary pool thinning and point-peak admission cannot account for this held fixture's persistent positive fine-grid difference. Smooth support and radiative sampling are scale-dependent in bounded controls. Native per-source accounting remains necessary to attribute the gap.

## Native byte and aperture checks

Verified the authored state, macro and base buffers by their manifests, and replayed all eight captures at each dimension against their paired repeats outside actual overflow. For every RGB pixel covered by archived transport buffers the reconstructed output exactly equals the native RGB export after multiplying nonnegative pass-5 emission by the float32 pixel-area factor. The 3×3 integrated fine image therefore changes upstream of export. Initial +6.21–8.24% RGB flux gains reproduce over 199,680 common pixels. Excluding every tile budget-thinned in either native pool at either resolution still leaves +6.00–8.09% over 198,912 pixels. These masks are computed from actual counts and original class budgets. A change in geometry-dependent contribution within those surviving tiles remains possible.

The recorded fine transport data cover a fixed crop, not the entire frame. The 31×31 fully aligned coarse representation has 705 common valid pixels. Pre-export emission there rises +3.97–6.52% across bands/arms. Mean accumulated V-depth falls from 6.582 to 6.403 for off/emitters, and from 10.536 to 10.447 for dust-only/combined. After averaging intensive channels over each physical footprint, mean terminal transmission increases in every arm and band. Those are end-of-ray values, without a decomposition of individual stellar foreground attenuation. Their spatial correlation with the RGB difference ranges from 0.068 to 0.543 in this crop. The preregistered EXP-0303 result still supplies the 404-window agreement and no recentered sampling.

## Matched deterministic cohorts

The native orthographic plate scale is 55.44 coarse pixels per model unit. The .008 minimum intrinsic axis is therefore 0.44352 coarse pixels and has about 0.535 coarse-pixel sigma after the Mode 2 .09 pixel variance is applied. No survey PSF or real detector calibration enters these controls.

| Model term | Fixed-source 448→1344 result |
| --- | --- |
| Point footprint alone | Native point box integral closes to 2.22e−16. Circular support leaves mean mass 0.99987453 at both scales and at most 0.0296 percentage points of drift in any of 1,024 matched phases. |
| Point brightness admission | A fixed point's preflight peak rises 9×. Manufactured coarse peaks above 1/9 but below 1× cutoff gain nearly their entire contribution at the finer grid. |
| Smooth extended footprint | Untapered, mass-normalized samples have equal phase averages, with up to 1.40 percentage points of individual phase drift at the width floor. |
| Fixed diffuse q taper | Mean residual stays within 1.4e−6 across the cohort while phase-specific differences can reach 3.53 percentage points. Constant taper compensation itself does not enforce unit mass. |
| Adaptive q and extended brightness gate | Among admitted cases, q adaption raises mean isolated flux up to +2.50%. A floor-width source at 0.14 of eps is rejected at coarse and enters at fine with about 89% of its nominal mass. |
| Broad emitter and Gaussian foreground opacity | Fixed angular opacity produces negligible mean sampling drift. Changing only mass-preserving opacity AA across scale gives −0.20% to +1.05% fine response over the tested depths/offsets. |
| Point × per-pixel foreground column | Fine responses range from −79.4% (deep centered opacity) to +3.17% (offset case). The opposite signs show that footprint sampling and physical point attenuation do not commute. Applying the true column to the source before the detector box gives zero scale drift to roundoff. |

The screen is a single smooth foreground column. These are normalized synthetic responses, not shares of Galaxy Splat's flux change. Turbulence octaves, cutoff phases in mixed gas, native H II emissivity, cluster fade, source grouping and opacity saturation can couple with this behavior. The broad-screen result cannot bound a heterogeneous full scene.

## Direct point cohort in the actual fixture

This supplementary audit regenerated native producer bytes from the pinned EXP-0296 CPU source and required exact macro/residual/camera-base/LUT hashes in both native resolutions and all four arms. The archived weight hash is exactly the little-endian float32 array of ones for 13,563 macros, zero for the 32,768 child slots and ones for 26,000 camera-base points. The remaining dynamic count is zero. No macro has a point or foreground flag, so all active point inputs are covered. The pinned renderer's procedural buffer path initializes residuals to zero and does not overwrite these point entries.

All 26,000 camera-base points pass the coarse peak gate. The faintest of all arms is **38.584×** above it. The reference-scale fine gate removes zero additional eligible sources and zero RGB flux. Nominally narrower angular support removes about 87–92 viewport-intersection candidates at fine, with fixed source centres, and is a separate edge effect. The magnitude and sign of actual interior point attenuation can still vary. No normalized-point threshold intervention is warranted for this fixture. The [native witness plan](NATIVE_PLAN.md) specifies how to diagnose both admission and transport without changing default rendering.

Implementation anchors in the pinned EXP-0298 source are `web/src/shaders/photometric/tile-cull-count.wgsl` lines 386–409 and 530–592, `web/src/shaders/photometric/tile-radiative-raster.wgsl` lines 300–319 and 380–507, and `web/src/shaders/photometric/sky-and-lensing.wgsl` lines 1290–1312. Shader custody is recorded by each native experiment's source manifest. The archived RGB is the linear raster output before survey presentation.

## Replay

Use `PYTHON_BIN=/absolute/path/to/python sh run.sh /path/to/EXP-0296/capture /path/to/EXP-0298/capture /path/to/EXP-0303/results.json > reproduced.json` with NumPy and SciPy. The wrapper accepts explicit input paths and writes no archive data. It checks the frozen design and runs four tests. For the supplementary actual point census, use `sh regenerate-point.sh /path/to/exact-EXP-0296-source /path/to/EXP-0296/capture /path/to/EXP-0298/capture /existing/scratch/output > point-results.json`. That step needs recent Node, pinned source manifests and the exact source's local esbuild. The source generator writes only to the explicit scratch output. If exact regenerated bytes already exist, `python point-census.py /path/to/point-data` verifies their hashes and bypasses the build. Keep those large untracked buffers under local data custody.

Both numerical layers used synthetic archived Galaxy Splat data. No GPU, protected inputs or shared-source changes.
