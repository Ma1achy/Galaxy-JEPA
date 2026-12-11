# EXP-0200 · Finite directional opacity across an LOD split

GPU-read-back parent and child records from [EXP-0193](../EXP-0193/README.md) are integrated in a separate float64 Gaussian transport oracle. The source frame is the isolated manufactured LOD dispatch. Test all three nonzero-opacity parents, ten signed principal and oblique directions, 81 transverse offsets per direction, five finite endpoints and one effectively full column. Test half and full refinement separately. These optical weights model a linear blend of the same parent and children. The production path's per-pixel selection and timing are outside the comparison.

| Fully refined parent | Worst finite FUV absolute transmission error, stock | Scoped overlay | Worst full-column FUV error, stock | Scoped overlay |
| --- | ---: | ---: | ---: | ---: |
| Compact H II | 0.0845 | 0.0770 | 0.0804 | 0.0689 |
| Rotated dust | 0.1143 | 0.1806 | 0.1045 | 0.1312 |
| Thick, axis-permuted dust | 0.2910 | 0.2366 | 0.2018 | 0.1929 |

Stock and overlay carry identical parent and child opacity-area weights from the packed depth fields. Their Gaussian shapes and orientations redistribute the column differently. The overlay's better covariance agreement in EXP-0193 is compatible with either direction of finite-ray change here. The maximum FUV discrepancies are off-centre and remain after Gaussian moment conservation. Optically thick central rays can hide such changes by saturating. [Summary across all three bands and refinement weights](summary.json)

Independent covariance-precision integration reproduced all 720 setup rows of 81 rays within 1.39 × 10⁻¹² in the measured quantities. Finite forward and reciprocal segments agree with the full column to within 2.32 × 10⁻¹² in optical depth. The eight-largest-axis support differs from longer-tail integration by at most 1.89 × 10⁻¹¹ in the held cases. [Independent review](independent-review.md) · [Argmax ray coordinates and columns](independent.json)

The arrangement measures an opacity-only Gaussian basis. It leaves out microstructure, colour-dependent material changes, tile admission, optical PSF, scattering, emission source profiles and observer-driven refinement scheduling. A change in the geometric finite column is not itself a physical or visual acceptance result. Use these controls when adding explicit finite opacity ownership to a multiscale candidate.

## Replay

From the renderer worktree, extract the EXP-0193 replay archive into a scratch directory named by `raw`. Use Python with NumPy and SciPy.

```sh
record="$PWD/docs/research/experiments/EXP-0200"
raw=$(mktemp -d)
tar -xzf docs/research/experiments/EXP-0193/replay.tar.gz -C "$raw"
OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD" python "$record/columns.py" "$raw" configs/spectra/default_sed_v2.json > "$raw/replay.json"
gzip -dc "$record/report.json.gz" | cmp - "$raw/replay.json"
```

[Initial plan](plan.md). No sensitive observations or new GPU data were accessed.
