# EXP-0177 · Coordinate frame of the extinction atlas prefilter

Iteration 16 synthetic DEV diagnostic. An anisotropic voxel filter has a preferred direction in the atlas frame. The production splat shader adds the voxel variances to the cloud's principal-axis variances and then rotates the result. This rotates the filter with each cloud. The coordinate-consistent Gaussian convolution adds the filter covariance after transforming the cloud covariance into world axes.

For cloud rotation (R), intrinsic axis standard deviations (s_i), and world voxel widths (h_i), use (C_mathrm{eff} = R,mathrm{diag}(s_i^2)R^mathsf{T} + mathrm{diag}((0.55h_i)^2)). The continuous density peak retains the determinant-based integrated extinction normalization. The existing 0.55 width factor, opacity ownership, ellipsoidal cutoff, support limits, fixed-point accumulation and interpolation are held constant. The Gaussian is the selected prefilter approximation to voxel sampling. The actual voxel integral would use a different kernel. [Gaussian convolution and determinant normalization, equations 8–9](https://arxiv.org/html/2311.16493#S4)

## Controlled results

A right-handed cyclic relabelling of principal axes represents an identical tilted cloud and identical physical optical-depth distribution. The production formula changes its filtered covariance by up to 0.000333 (h_R^2) in the manufactured matrix test. The world-coordinate formula agrees to 2.17 × 10⁻¹⁹ (h_R^2). Axis-aligned and cubic voxel controls agree with the stock formula to numerical precision.

Across eight manufactured rays spanning two views and four voxel phases, the original formula changes up to 69 resolved texels between equivalent encodings. Its largest finite optical-depth difference is 0.03172 and its maximum transmission difference is 0.03880 at the fixed example coefficient 1.56. In the world-coordinate CPU model the two encodings have identical coarse and fine textures and columns in all eight cases. The independent unsmoothed analytic columns also agree under relabelling. The independent reviewer tested all 24 proper signed axis encodings at each of the four phases and two ray directions. All 192 world-coordinate comparisons were exact at the resolved texels and the finite column. The stock texture differs in 64 of the 96 phase and encoding pairs. [Independent expanded relabelling controls](independent-relabel.json)

The 81 fixed CPU finite-column cases constructed in EXP-0162 from archived primitives and camera geometry keep identical analytic references, taper, opacity routing and ray geometry. The maximum fixed-case transmission change is 0.00190. At the original fine-only cloud orientation, the formulas agree identically. In the broad-plus-fine test the analytic agreement slightly worsens in all three bands. The separate broad-plus-thin test is mixed. All three transparent controls remain exact. The known large fine-only column bias survives. Investigate support, discretisation and subvoxel source ownership separately. [Archived rays and invariants](summary.json) · [Manufactured encoding pair](axis-relabel.json)

This result establishes an invariance defect in the stock filter formula and its isolated CPU equivalent. It provides no native shader parity, accumulation-cost, image realism or measured performance claim. Embedding an exact shared-frame quadratic form in WGSL needs its own validation. This geometry result does not require or propose a frozen acceptance update.

## Replay

Use the [EXP-0162 replay setup](../EXP-0162/README.md#portable-replay-setup) to obtain its exact synthetic inputs and pinned reference source. In a new scratch folder containing those inputs and its `compare.py`, copy the four Python scripts and patch from this experiment. Run:

```sh
cp compare.py stock.py
cp stock.py world.py
patch world.py < world-prefilter.patch
OPENBLAS_NUM_THREADS=1 python stock.py > stock.json
OPENBLAS_NUM_THREADS=1 python world.py > world.json
OPENBLAS_NUM_THREADS=1 python summarise.py "$PWD" > summary-replay.json
OPENBLAS_NUM_THREADS=1 python axis_relabel_probe.py > axis-relabel-replay.json
OPENBLAS_NUM_THREADS=1 python independent-relabel.py "$PWD" > independent-relabel-replay.json
```

Compare these outputs against this folder's archived reports. The stock report replays the exact EXP-0162 CPU report byte for byte. Independent review reproduced the complete stock, candidate, relabelling and summary JSONs exactly. The point-path split interval sampling is outside the converged-atlas comparison. A native follow-up can use the world covariance diagonal for support and a precomputed symmetric positive-definite inverse and determinant for each cloud, without an eigensolver in the shader. [Preregistered comparison](plan.md)
