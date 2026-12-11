# EXP-0184 | Aligning extinction-atlas reads with voxel centres

## Result

The current extinction sampler stretches 30 stored z planes across 29 intervals. Aligning it with the writer removes this inconsistency and most of the corresponding integrated-extinction inflation. It does not remove native point-depth bias. In the fixed five-midpoint test, the alignment also removes a cancellation between sparse sampling and atlas representation.

The native authored fine cloud's effective integrated extinction is 88.10% of the independent continuum total with the stock mapping. It becomes 85.17% after the coordinate correction, matching the 85.17% stored budget to within 3.2e−7 relative to the continuum total. The remaining loss attributable to the deposit survives unchanged.

| Authored fine cloud point depth | Independent τV | Stock sampled atlas τV | Corrected sampled atlas τV |
| --- | ---: | ---: | ---: |
| −1σ | 0.06345 | 0.16413 | 0.10108 |
| 0σ | 0.19995 | 0.21192 | 0.15487 |
| +1σ | 0.33646 | 0.24894 | 0.20328 |

The corrected foreground column is closer to the reference, but the corrected centre and background columns are too small. Mean absolute τV error increases from 0.06672 to 0.07196. Worst absolute FUV transmission error falls from 0.28588 to 0.17681, while mean FUV error decreases only from 0.13669 to 0.13111 and mean g and F770W errors increase. The FUV change for a single ray reaches 0.16220. These results concern converged integrals of the sampled field.

With the **same five equal midpoint positions and weights** under both mappings, the authored cloud's FUV mean absolute transmission error instead increases from **0.06963 to 0.19314** (g 0.03419 to 0.09666; F770W 0.00112 to 0.00313). The three archived families remain close to the existing results. Their maximum absolute dense FUV change is below 0.00808 across all offsets and directions. The rotated linear structured field recovers its true z-gradient, and both authored observers still give mirror-identical columns. The correction changes the queried coordinate, with no axis or handedness reversal.

[Fixed-grid figure](fixed-grid-response.png) · [Summary](summary.json) · [Full replay packet](replay.tar.gz)

## Mapping and controlled experiment

The writer puts z slice j at z = (2(j+0.5)/30 − 1) E_z. Let u = clamp(z/(2E_z)+0.5, 0, 1). The existing sampler uses normalized texture coordinate (29u + 1.5)/64 for coarse and (29u + 33.5)/64 for fine. The matching coordinates are (30u + 1.0)/64 and (30u + 33.0)/64. On each stored voxel centre they select that voxel exactly. At a physical box boundary they interpolate equally with the appropriate zero guard. All x/y clamp rules, cascade taper, point locations, optical coefficients, ray intervals, voxel contents and filtering are identical between arms.

This CPU experiment replays the 87 EXP-0179 archived rays and 17 distinct layouts. It reuses both bit-exact GPU-authored EXP-0171 mirror view textures. The other 81 rays use the exact CPU stock deposits carried through EXP-0162 and EXP-0179, checked by R16 hash. These include the archived fine, broad-plus-thin, and broad-plus-fine families with the original orientations and grid shifts. It evaluates the stock and corrected reader on the exact same authored or reconstructed texels at each existing grid phase. The dense control compares 8,192 and 16,384 midpoint intervals, and the fixed sparse test applies the same five equal midpoints. Neither arm alters or fits the underlying Gaussian density. The three archived band recipes and independent Gaussian τV values retain their existing scope.

Effective volume integrals are separate from the finite rays. They integrate the trilinear coordinate basis against the identical taper, including interpolation beside guard slices. A constant-field control independently computes this volume via nested boxes. The stock coordinate stretches an interior z basis by a factor of 30/29. Corrected sampled integrals equal the stored budget when no nonzero interpolation basis crosses the position taper, with a small taper residual in the authored case.

## Structured checks

- A positive constant field is exact in the interior under both mappings. A known rotated positive linear field has x and y gain 1 in both rays. Its z gain is 29/30 in stock and 1 at corrected voxel centres. The corrected rotated linear density matches to 4.45e−16 maximum interior error.
- The same linear field was baked at 0, 1/4, 1/2 and 3/4 z-cell phases. True centres reproduce the fixed world affine field. Reflected ray directions and a signed rotated anisotropic Gaussian control agree within 1.2e−15. Neither mapping spuriously swaps the two authored signed observers.
- The direct guard fixture uses distinct positive constants in the two cascades and verifies no cross-cascade leak. The corrected raw endpoint value is half the respective interior constant, and the first and last stored centres recover that constant exactly. The fine taper suppresses the actual guard-influence interval before the density can reach it. The coarse taper extends through the raw guard onset at normalized radius 29/30. Its unit-constant test differs by at most 0.0078125 at the sampled seam positions and both arms reach zero at the box boundary. Independently computed taper-weighted constant volumes agree within 3.0e−11.
- A limited main-ray control also samples the captured G channel. Across the same six authored finite rays, maximum absolute optical-depth changes are 0.06305 with pure R, 0.05983 with a 25% G cone blend, and 0.05015 with pure G. These are channel diagnostics on existing point rays rather than a measurement of native scattered radiance.

## Collateral call sites and disposition

The source snapshots pin all shared sampler consumers at the revision in source-head.txt. The shared function is used by the precomputed per-splat light/shadow cache, the finite in-box shell-star branch in sky composition, the cull/count midplane-stratified point and cheap-far routes, and both light-shadow and view-depth sampling in the volumetric pass. The two texture density channels also share the coordinate mapping. The in-box shell calculation uses the tested five-midpoint pattern. The cull/count stratification and other tap rules should be controlled separately because their sampling error can cancel or amplify the shift differently. Centre-ordered tile attenuation and the shell branch’s outside-box fallback do not directly sample this function.

The write/read coordinate inconsistency is real under the structured controls. An isolated coordinate correction is a diagnostic finding, not a validated transport candidate. A native test needs the stock sampler, true-centre sampler and an independently converged same-atlas reference, with captured source IDs and coefficients. The sparse authored-ray regression and illumination collateral need independent checks before any production decision. Quantitative morphology, runtime and all frozen gates remain separate. No GPU, protected data access, or tracked edits occurred.

## Replay

Extract the [replay archive](replay.tar.gz), SHA-256 `18ed4ce1579ad747462ddc34dec89be33a52d6eea461ce5b899f867a60f890c2`. The archive contains exact sampled inputs and machine-readable raw measurements.

```sh
private="$(cat /tmp/rosse-exp0184-latest)"
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python "$private/compare.py" | cmp - "$private/report.json"
.venv/bin/python "$private/summarize.py" | cmp - "$private/summary.json"
MPLCONFIGDIR="$private/mpl-cache" .venv/bin/python "$private/plot.py"
(cd "$private" && shasum -a 256 -c manifest.sha256)
```

All replay inputs, both exact GPU-authored atlases, code, source snapshots, reports and figure are included in the scratch archive.
