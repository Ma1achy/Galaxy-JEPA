# EXP-0230 Bounded directional cumulative opacity cache

## Decision

Reject the current directional prefix cache. The selected under-budget grid missed the locked accuracy screen even at nominal camera position. The deliberately more expensive grid also failed. At 2° of owner-space camera-centre motion the exact fixed-direction oracle independently exceeded the screen even with interpolation and quantization removed. Increasing spatial grid density alone cannot repair that direction dependence.

## Geometry and cache semantics

Use archived exact projected phase, fp16 aspects, q8 nominal size and coefficients for the unchanged historical material and native texture. Coordinates are dimensionless in the owner whitening frame. The table is conditioned on the source-material phase, packed aspect, detail, nominal size/visibility branch, relative view/owner whitening, and a fixed cache direction. It stores cumulative Gaussian-weighted material over endpoints within [-6,6] and an impact square [-3,3]². The absorbed optical depth uses the actual queried physical chord scale and taper. The cache approximates off-centre and moved direction only in the material column and projects its closest impact onto the cached transverse plane. Two trilinear prefix reads are sufficient for one finite query with known lower and upper bounds. Positive interpolant weights and preserved per-texel prefix ordering keep increments nonnegative within the domain.

The five validation owners are 5910, 7066, 7354, 8358 and 8746, preselected by distinct slot hashes. Eleven other owners ranked cache tiers. The 5,568 finite rows include fixed near clipping, two embedded endpoints and a complete endpoint, plus 0°, 0.5°, 2° or 5° camera-centre rotation at fixed owner-space radius. At zero nominal move, the rays still differ in perspective within the owner. At 2°, validation camera shifts in physical view coordinates range from 0.0852 to 0.1639 model radial scale units and actual query angles have p95 3.65°. At zero camera move the corresponding p95 is 2.18°. No geometric or branch fallback was reached in this fixed set. Rotated poses are controlled projections holding the archived q8/material payload fixed and do not measure a new native raster.

Any cross-camera cache would have to enforce a semantics-preserving position/aspect/size/visibility key. A change in packed size or phase requires a new coefficient profile. An arbitrary new viewing direction needs a validated interpolation over directions or a different geometry representation. Embedding the same table across changed views does not preserve this definition. This fixture excludes tile retention, in-scatter, detector, emitted RGB and observational inference.

## Results

The 16,384/4,096 reference grid maximum difference is 1.0841e-5 τ_V, below the locked 5e-5.

| FP16 prefix table | Bytes per owner | Held p95 error, 0° | Held p95 error, 0.5° | Held p95 error, 2° | Held p95 error, 5° |
|---|---:|---:|---:|---:|---:|
| 9×9×17 | 2,754 | 0.05017 | 0.04876 | 0.05030 | 0.05218 |
| 17×17×33 | 19,074 | 0.03773 | 0.03783 | 0.03934 | 0.03687 |
| 33×33×65 | 141,570 | 0.02067 | 0.02133 | 0.02312 | 0.03048 |

The allowable 17×17×33 tier was chosen using development owners under the 65,536 B/owner limit. All tiers miss the .005 absolute optical-depth screen. The same geometry sampled at exact transverse impact with converged integration along the fixed cache direction removes both grid interpolation and FP16 error. This directional-only oracle still incurs p95 errors of 0.00377, 0.00423, 0.01527 and 0.02854 at 0°, 0.5°, 2° and 5°. At 0° the selected tier's interpolation/packing error relative to that oracle is p95 0.03870 and at 2° it is 0.04087. FP16 error alone is about 1.5e-5 p95 and cannot explain the discrepancy. The terms can cancel on individual rays and are not additive p95 figures.

Storage across the earlier 41-owner geometric candidate set would be 112,914 B, 782,034 B or 5,804,370 B for one table orientation and size per source, before metadata, atlas padding, additional camera directions or staging. Building directly at each tier requires 165,969, 592,161 or 2,231,361 material evaluations per owner with the tested 2,048 intervals. The nested reference builds only the high grid once and had median 1.267 s per owner on this CPU. That cost is not device timing. A new table triggered by a pose or size change would not be a viable CPU per-frame path at the measured cost. Reuse does not restore the required numerical accuracy.

## A different hypothesis

Test a view-independent positive opacity mixture in normalized owner coordinates. Fit at most two additional anisotropic Gaussian subfields to a fixed physically scale-filtered material target, preserving its integrated optical budget and centre of opacity. Evaluate those constituents with analytic finite segments and the same need for exact physical owner authority. Hold phase and owner groups independently and compare finite columns at the chosen physical scales and on another signed camera path. This tests whether the low-frequency extinction field itself admits a bounded representation. It does not assume the high-frequency native material is reproducible from two primitives. Fail if the fit needs extra constituents or alters the declared mass/opacity budgets, and separately validate resolved material detail with observations before calling it a renderer improvement.

## Replay

    OPENBLAS_NUM_THREADS=1 python3 evaluate.py /tmp/rosse-exp0216.n1VB9a /tmp/rosse-exp0195.Eo8sCW . > report.json
    OPENBLAS_NUM_THREADS=1 python3 axis-residual.py /tmp/rosse-exp0216.n1VB9a /tmp/rosse-exp0195.Eo8sCW . > direction-only.json
    shasum -a 256 -c manifest.sha256

No GPU launch, source change, new observations or protected data.

The full local replay archive `datasets/splat_realism_bench/iteration16_takeover/exp0230-directional-opacity-cache/replay.tgz` has SHA-256 `a0ce218f68b39bd79af42a5ee84f2a42e4fbdb0ec4c25bdcaecbf80ca8bf1936`.
