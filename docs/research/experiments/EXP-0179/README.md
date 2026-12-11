# EXP-0179 | Extinction-atlas representation at fixed resolution

## Result

Restoring integrated extinction does not by itself restore the finite point-source column. The GPU-authored EXP-0171 fine atlas retains **88.10%** of the Gaussian’s integrated extinction in its sampled field. Removing the production q² cutoff from the CPU replay raises this to **98.90%**, with a maximum change of only **0.000670** in point-ray τV. Direct cell integration conserves the stored budget but retains a phase- and depth-dependent column error under the current trilinear reconstruction.

| EXP-0171 signed fine-cloud case, six rays | Sampled field integral / analytic | Mean absolute τV error | Mean absolute FUV transmission error |
|---|---:|---:|---:|
| GPU-authored stock | 0.88097 | 0.06672 | 0.13669 |
| CPU stock | 0.88128 | 0.06676 | 0.13680 |
| CPU atlas without q² cutoff | 0.98896 | 0.06698 | 0.13735 |
| CPU atlas without footprint convolution | 1.21980 | 0.16010 | 0.25332 |
| Unblurred cell average | 1.03445 | 0.07453 | 0.15935 |
| Convolved cell average | 1.03360 | 0.06532 | 0.13183 |
| Exact exclusive fine owner | 1.00000 | 0.00000 | 0.00000 |

In the nominal signed native ray, the original Gaussian target at depths −1/0/+1σ is 0.06345/0.19995/0.33646 in τV. The same GPU-authored atlas reconstructs 0.16413/0.21192/0.24894. It moves excess column forward and loses column at the farther endpoint. CPU and GPU-authored point columns agree within 0.000194 maximum τV although 20 fine texels differ by at most 0.00390625 in inverse h_R. This numerical residual is small relative to the representation bias.

The archived EXP-0162 cases reinforce the distinction. For the local fine-only family, the unfiltered production centre sampler drops the entire deposit at one grid phase. Taking all unfiltered centres without truncation spans 0.056–1.332 of the stored budget. Raw cell averaging restores the stored budget across phases and lowers FUV error from 0.29404 to 0.21376 in this family, while worsening the EXP-0171 native-eye family. Convolved cell averaging worsens the EXP-0162 fine-only FUV error to 0.31149. The broad-plus-thin family shows only a modest improvement from raw cell averaging in g, from 0.31980 to 0.26974 mean absolute transmission error. Its geometrically thin sheet remains coarse-owned because promotion depends on the longest axis.

Changing the stock integer loop cap alone changes integrated mass in the broad cases without resolving the short finite columns. Fixed-point quantization removal moves finite τV by at most 4.0e−5 and half-precision removal by at most 8.3e−5 across all families. Across the tested layouts, neither the per-source atomic cap nor the resolved density cap saturated. These are negative controls at the archived opacity levels, not a general bound for brighter or more overlapping clouds.

The exact hybrid routes each wholly fine-interior source exclusively to the finite Gaussian integral. It closes isolated fine cases by construction and lowers mean FUV transmission error in the mixed broad-plus-fine fixture from 0.07694 to 0.00396. The remaining error tracks the broad atlas contribution. The all-coarse broad-plus-thin result is unchanged. This is a bound on the attainable correction for this Gaussian fixture, without an inferred threshold, performance claim or observational promotion.

[Fixed-scale comparison](mass-and-columns.png) · [Summary](summary.json) · [Raw measurements and inputs by layout](replay.tar.gz)

## Controlled method

- Hold cloud covariance, amplitude, position, receiver and point endpoints, cascade dimensions, extents, origin, promotion rules and reader semantics fixed. The six actual native ray definitions and original cloud packed bytes come from EXP-0171. Replay 81 EXP-0162 finite rays, including its frozen offsets, translations and three cloud arrangements. For retained comparisons, the stock CPU reader and all analytic results match the earlier EXP-0162 numbers at numerical replay tolerance. The combined data comprise 87 rays and 17 unique atlas layouts.
- The independent finite column uses the analytic Gaussian line integral, cross-checked per cloud and ray with SciPy adaptive quadrature. Density is normalized by the nominal central column along the smallest intrinsic axis. For optical depth τV and axes s, the continuum volume integral of κV is 2π τV times the product of the three scales divided by the smallest scale. Its units are h_R² for inverse-h_R extinction. This quantity is an extinction budget, with conversion to physical material mass requiring a material opacity. The rendered transmission applies the three archived extinction coefficients and the fixed optical-depth ceiling. The raw report retains unclipped τV.
- The stock CPU emitter implements footprint convolution, current integer bounds, q² < 5.5, atomic quantization, resolved density and fp16 storage. The CPU stock textures agree bit-for-bit with EXP-0162's corresponding CPU bake. Six finite native rays additionally sample the actual RGBA16 R channel verified against the EXP-0171 bytes. Independent comparisons disable one stock treatment at a time. Removing the integer loop cap keeps the 2.25σ candidate box and q² cutoff. Removing q² cutoff keeps the integer support. Untruncated 7σ convolved and unblurred centre-sampled variants distinguish the designed footprint from pure centre aliasing.
- Cell-average controls retain the same grid. They integrate the continuous Gaussian over the original write voxel, with no fitting or renormalization. Axis-aligned fields use separable Gaussian CDFs. The archived y-axis rotation uses exact independent y integration and tensor Gauss integration in x and z. A 16-node repeat checks the 12-node quadrature. The 7σ support encloses the supplied fixtures and retains their full stored mass to the reported precision. Filtering the cell average again via stock trilinear reconstruction broadens the effective field. Reader coordinates also span 29 intervals in z, while stored samples were written for 30 equal-depth cells. This accounts for approximately 3.45% inflation in the untapered effective integral of a mass-conserving deposited field. Effective integration includes taper instead of assuming the field is contained in its central interval.
- For the effective field budget, integrate trilinear basis functions over nested normalized boxes. Weight the boxes by the negative derivative of the smooth cascade taper and include the fine-channel jump where the shader suppresses taper below 0.001. This integrates the actual reader coordinates, edge sampling clamps and masking. A constant-atlas check reproduces independent radial shell integration in both cascades to within 2.5e−11 absolute. Dense finite-ray integrals use 16,384 midpoint steps and each reports a cross-check against 8,192 within 2e−6 in every cascade.
- The hybrid removes the selected cloud from the comparison atlas before evaluating its independent finite integral and adds its opacity budget once. Qualification uses the existing stock fine-owner and full-interior position weights. The coarse atlas remains exactly as in stock. In production a shared physical opacity owner must still serve diffuse, shadow and point queries. Switching only one query to an analytic duplicate of a cloud already included in the same atlas would double-count it.

## Computational implications

The stock cap evaluates 245 candidate voxels for the native manufactured fine cloud. The untruncated raw cell test enumerates 3,059, and the convolved cell test 5,775. The archived broad-plus-thin layout rises from 1,452 stock voxels to 69,875 unfiltered or 87,975 convolved cell candidates. These counts describe the 7σ diagnostic. A fast diagonal cell implementation could reuse one-dimensional integral weights instead of evaluating identical CDF terms per voxel. A general rotated implementation would require additional cost. The 12×12 x-z quadrature in this diagnostic is a reference, without a real-time suitability claim.

The exact hybrid avoids voxel writes for qualified owners and uses one Gaussian finite-ray column per intersecting source. A production candidate would need conservative spatial bounds and measured overlap/upload costs, with the CPU/GPU tests using actual native admitted rays, shared opacity routing and no global scan. Extending it to the all-coarse thin sheet would require separate eligibility and validation. None of the tested numerical interventions support a density change or visual tuning. No GPU run, protected data access or tracked change occurred.

## Replay

Extract the [replay archive](replay.tar.gz), SHA-256 `dc9225f815450326d2cece9d33480fb94014905de5dbc16e15c37f63716cb9a0`. It includes the original generated native atlas witnesses and raw numerical report.

Run from the Galaxy-JEPA workspace:

```sh
private="$(cat /tmp/rosse-exp0179-latest)"
native="$(cat /tmp/rosse-exp0171-latest)"
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python "$private/compare.py" "$native" | cmp - "$private/report.json"
.venv/bin/python "$private/summarize.py" | cmp - "$private/summary.json"
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python "$private/check-mass.py" | cmp - "$private/mass-validation.json"
MPLCONFIGDIR="$private/mpl-cache" .venv/bin/python "$private/plot.py"
(cd "$private" && shasum -a 256 -c manifest.sha256)
```

The replay archive includes the two native authored textures used here and the original archived JSON inputs, CPU transport helpers, report, scripts and figure. After extracting it, pass the directory containing the two RGBA16 files as the native argument. Native byte identities are verified for every read.
