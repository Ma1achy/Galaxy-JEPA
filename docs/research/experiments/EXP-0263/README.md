# EXP-0263 · Exact causal replay of native tile membership

**Decision** · Positive causal witness for the selected same-time mismatch. No admission change or production promotion.

The seven-frame run on Chrome 158 used the synthetic Antennae analogue (seed 4038), held candidate mTime 0, literal 448² camera and optical bands F814W, F657N and F555W. The two archived resident states from EXP-0260 are A (endpoint-0) and B (endpoint-0-repeat-2). Their topology and producer bytes match, while residents differ in tiles 41 and 713. The pair was selected for the largest same-arm L1 difference, so an observed magnitude is specific to this deliberately sensitive fixture.

The native renderer performed the standard clear, cull, scatter and sort in every frame. When requested, a staging buffer copied only retained entry prefixes into the native buffer after sort and before raster. The renderer then recomputed the image. The archive pixel images were never rendered or uploaded. Post-raster survivor hashes matched the corresponding archived payload. Every frame had identical packed macro, residuals, observation uniforms, spectral LUT, LOD weights, active counts, and native tile metadata (both raw demand counts, capacity/accepted count, cursors and offsets). No browser or shader error occurred.

| Stage | Expected resident | Exact archive raster |
| --- | --- | --- |
| ordinary-before | Native atomic result | Unconstrained |
| held-A | A | Pass |
| repeat-A | A | Pass |
| held-B | B | Pass |
| repeat-B | B | Pass |
| restore-A | A | Pass |
| ordinary-after | Native atomic result | Unconstrained |

Independent output verification reproduced the five exact held frame comparisons from the raw raster files. A versus B differs only in tiles 41 and 713 in each band. Relative L1 is 4.8223e−6 F814W, 3.0975e−6 F657N and 2.5266e−6 F555W, affecting 339, 340 and 335 pixels respectively. The two ordinary frames also differ in winner sets and rasters, though at smaller relative L1 and in different tiles (41 and 71). The exact A/B/A result demonstrates that the resident list was sufficient to cause the selected same-time image mismatch. It does not generalize to arbitrary playback deltas or establish how to choose a scientifically preferred list.

See PREREGISTRATION.md, replay.patch, native.log, capture/result.json and independent.json. The compact replay package uses EXP-0260's observer copy patch and only two archived exact payloads from its 64-frame run. Source, pinned records and hashes are listed in packet.sha256. Both held payload and all raster binaries are in local scratch outside Git. The conventional renderer only uses this hook in the private replay build. No HOLDOUT.
