# EXP-0194 · Independent checks of the offline dust reference

Iteration 16 synthetic DEV diagnostic for GS-10. Two private source variants isolate the offline validator's extinction deposit and eligibility for coincident dust emission. The trial uses pinned source and separate diagnostic entry points. This is a direct-light test with fixed opacity and a fixed emission spectrum. The co-spatial emitter is manufactured rather than solved from radiative equilibrium. [SKIRT 9 dust transport and secondary emission](https://arxiv.org/abs/2003.00721)

## Anisotropic extinction

A single packed Gaussian is evaluated in three rotations with two cyclic principal-axis encodings. Each pair describes the same world covariance and the same peak depth along the smallest axis. The analytic reference integrates three offset rays along the Cartesian world axes. The isolated deposit uses the packed quaternion, a five-standard-deviation bounding box and continuous normalization by the smallest axis. It does not renormalize away support lost to clipping or undersampling. Stock deposition circularizes the transverse axes, fixes the shortest chord to the stored z axis and normalizes its sampled support. This candidate jointly changes those mechanisms and the support rule.

Stock integrated extinction differs from the same analytic total by up to 41.67% under cyclic encoding. The rotated deposit agrees to within 0.0015% for the tested layouts. In the original nearest-voxel reader, the largest case mean relative column error for the rotated deposit is 0.858% at a 64³ grid and 2.499% at 128³. A separate trilinear reader on the same fields yields 0.598% and 0.519% respectively. Stock trilinear errors reach 68.65% and 68.87%. The rotated trilinear result is independently checked against exact integration of the piecewise-linear field. These are two grid levels and fixed offsets. They do not establish a general convergence rate. [Grid and ray results](readers-and-depth.json) · [Independent review](independent-review.md)

## Coincident dust emission and absorption

With extinction set to zero, adding the extinction flag to the same emission record takes the legacy estimator's F770W direct flux from 0.73633 to zero nMgy. The private eligibility condition restores the 0.73633 nMgy result and the entire clear output matches the same emitter carrying only the emission flag.

The separate nonzero test uses a spherical Gaussian emitting and absorbing in the same volume. The projected optical-depth factor (u=exp[-R^2/(2sigma^2)]) is uniform under its projected luminosity law. Integrate ((1-exp(-	au u))/(	au u)) over (u in [0,1]) to obtain the direction-specific direct-light fraction. At central F770W depth 0.06238, the analytic fraction is 0.984619 and the largest absolute error over four 32,768-packet runs is 0.0000893. The independent series gives the same analytic value. At central F770W depth 0.99808 the analytic fraction is 0.796916 and the largest absolute error is 0.001137, about 1.30 theoretical packet standard errors relative to the continuum case. The direct component uses the same opacity grid as the transfer calculation. Neither test validates multiple scattering, interpolated dust spectra, grain temperature, self-consistent energy balance or observational realism.

## Replay

The fixture exports both reports without changing the historical source. Run from the renderer worktree with NumPy and SciPy. The readout-depth patch extends the fixed initial test.

```sh
record="$PWD/docs/research/experiments/EXP-0194"
scratch=$(mktemp -d)
head=$(cat "$record/source-head.txt")
git show "${head}:tools/realism_loop/mcrt_reference.py" > "$scratch/stock.py"
cp "$scratch/stock.py" "$scratch/emitter.py"
patch "$scratch/emitter.py" < "$record/emitter.patch"
cp "$record/compare.py" "$record/rotation.py" "$record/source-head.txt" "$scratch/"
cp "$scratch/compare.py" "$scratch/readers_and_depth.py"
patch "$scratch/readers_and_depth.py" < "$record/reader-and-depth.patch"
OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD" python "$scratch/compare.py" "$PWD/configs/spectra/default_sed_v2.json" | cmp - "$record/report.json"
OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD" python "$scratch/readers_and_depth.py" "$PWD/configs/spectra/default_sed_v2.json" | cmp - "$record/readers-and-depth.json"
cp "$scratch/compare.py" "$scratch/trilinear.py"
patch "$scratch/trilinear.py" < "$record/reader.patch"
OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD" python "$scratch/trilinear.py" "$PWD/configs/spectra/default_sed_v2.json" > "$scratch/trilinear.json"
OPENBLAS_NUM_THREADS=1 python "$record/independent.py" "$scratch" | cmp - "$record/independent.json"
```

Use the [original plan](plan.md) and [separate reader contrast](reader-contrast.md) to distinguish the predeclared initial experiment from the additional sensitivity test. No HOLDOUT accessed.
