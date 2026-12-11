# EXP-0132 · Finite-volume H II emittance

Iteration 16 DEV synthetic diagnostic pinned by source-head.txt. Tests whether a local baked positive H II field can retain more spatial detail than the simplified representations screened by EXP-0127 and EXP-0129. This is an emission-only CPU projection experiment. It uses no astronomical or protected dataset, GPU measurements or production edits.

## Representations and controls

The reference is the same compact positive ordinary H II field as EXP-0125. Each band's density is the local nonnegative emission gain times its spectral-zone tint and the 3D Gaussian factor, with support (|u|^2le 11.2). The normalized field integrates to the source-assigned unit spectral shape amplitude. The witness uses two pinned macro roots from the export recorded by EXP-0125. Spiral 628 uses slot 3027 and synthetic profile-scale label 9.25; barred 941 uses slot 3987 and label 7.0. The labels select detailed texture formulas but are independent of camera zoom and physical size. Four predetermined non-axis-aligned views differ from earlier experiments.

Each variant stores one piecewise constant two-band volume on a regular local grid. It samples the cell center or takes an eight-point deterministic (2^3) subcell midpoint mean. The first sweep covers grids of (32^3), (64^3), (96^3) and (128^3). The refinement adds the eight-point (128^3) variant and repeats the eight-point (64^3) and (96^3) cases at improved detector precision. Normalize the volume once using the sum of its fixed cell integrals before converting the field to two float16 channels. A small fixed spectral metadata gain compensates rounding in the stored volume. No per-view or viewport luminance is used for fitting. Store and report the raw cell-integral error before normalization separately.

Project cells by intersecting the ray with the Cartesian grid planes, accumulating density times exact crossing length within each cell. Identity allows 3D volume integration to serve as a separate spatial reference for integration over detector pixels. The CPU ray tracer sorts plane intersections. It does not implement the incremental GPU stepping or empty-brick skipping that its cell-access proxy discusses. Validation covers cube axis and diagonal chords, along with an asymmetric nonuniform two-band grid projected in both signs along each axis. [Siddon’s plane-intersection method](https://doi.org/10.1118/1.595715) [Amanatides and Woo’s incremental traversal](https://www.eecs.yorku.ca/~amana/research/grid.pdf)

## References and diagnostics

- For the (32 	imes 32) detector images, project two independent scrambled Sobol volume integrations of the positive reference field into the corresponding pixels. Compare the two scrambles before comparing each finite-volume image against their average. The first  (2^{20})-point-per-scramble reference had 6.172% worst split (L_1), above the 5% raw reference screening target. Refining to (2^{21}) per scramble lowered the worst split to 4.201%. Detector sample subdivision also moved from 4×4 to 8×8 exact finite-volume rays per pixel. The refined candidate map moved by at most 1.158% (L_1) between the two subpixel grids.
- The independent point-ray diagnostic uses 64 fixed Sobol positions across each support disk and composite Gauss–Legendre integration of the reference field along each corresponding ray. The 4096- versus 8192-node references differed by at most 0.326% ray (L_1) and 0.112% absolute summed bias. These are pencil-ray comparisons at fixed projected points, separate from detector integration. Since each ray samples a smaller area, they are sensitive to omitted structure that can cancel in a detector pixel.
- Measure integrated flux bias, raw and one-pixel-smoothed relative (L_1), and relative absolute finite-difference gradient error on the maps. Compare against a 10% diagnostic raw-map or pencil-ray screen. The map sampling uncertainty limits ranking small differences between the highest resolutions. The referenced shape, volume supports and profiles remain synthetic.

## Refined cell averages

| Grid | Worst raw mass error before normalization | Worst detector-map (L_1) | Worst detector gradient (L_1) | Worst pencil-ray (L_1) | Worst measured sparse storage per root | Mean cell crossings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (64^3) | 2.053% | 4.607% | 24.339% | 18.562% | 0.799 MiB | 95–102 |
| (96^3) | 0.840% | 2.796% | 15.465% | 15.121% | 2.440 MiB | 143–154 |
| (128^3) | 0.259% | 2.459% | 12.880% | 11.645% | 5.315 MiB | 190–205 |

Worst absolute integrated detector flux bias was 0.063% across these variants. The (p_{95}) traversal counts were 144, 216 and 288 cells respectively. The highest mean counts of nonempty crossed cells were 65, 90 and 114. Storage is an encoding estimate with only the two float16 channels, nonempty (8^3) bricks and a dense 32-bit page index. It omits padding, upload traffic, texture halos, global resource management, lighting state and per-root metadata. One two-channel texel per crossed cell is a naive field lookup proxy, not a measured shader or GPU timing. Applying the highest storage estimate to 704 distinct roots would reach about 3.65 GiB before those excluded costs.

The common-stretch held-view panels preserve the bright core, broad asymmetry, and diffuse halo at all three refined resolutions. Residual maps show that the largest remaining differences are local to the bright central texture. The high-order reference supports a marked difference between area-integrated and pencil-ray accuracy. The two-band field can retain low-resolution projected structure at the tested detector scale without fitting per-view flux, but even (128^3) misses the fine-scale ray screen and is expensive per independent root.

**Decision**. Retain the finite-volume reference and its useful detector-scale results. Keep this dense per-root representation out of production at this stage. A narrower use for selected resolved regions, shared or adaptively sparse positive support, controlled LOD, or alternative compact emissivity fields requires new evidence and an end-to-end transfer/performance validation.

## Replay

In a scratch copy, take `quadrature.py`, `textured_cpu.py` and `root-inputs.json` from [EXP-0125](../EXP-0125/). Copy the [EXP-0127 reference integrator](../EXP-0127/compare.py) as `ray_reference.py`. Verify these shared sources with `shasum -a 256 -c reference-files.sha256`.

Use the locked source, the included render emulation and CPU texture from EXP-0125, or let finite_volume.py reproduce the texture. This run used Python 3.11.8, NumPy 2.4.6 and SciPy 1.16.3. Figure generation uses Matplotlib 3.11.0.

```sh
shasum -c manifest.sha256
OPENBLAS_NUM_THREADS=1 python validate.py
OPENBLAS_NUM_THREADS=1 python finite_volume.py --quick > quick.json
OPENBLAS_NUM_THREADS=1 python finite_volume.py > first-sweep.json
mv maps.npz first-maps.npz
OPENBLAS_NUM_THREADS=1 python refine.py > report.json
python profile-summary.py > summary.json
MPLBACKEND=Agg python refined-figure.py
```

The broad sweep, refined per-view tables, compact summary, inputs and scripts are checked in the experiment manifest. The derived 8 MB texture cache and raw contact-sheet arrays stay local. Their outputs can be regenerated and the raw artifact hashes are listed in summary.json. The exact nonuniform verification was run independently. The refined bake was not entirely rerun for byte equality.

[Held-view comparison and cost figure](refined-projection.png)
