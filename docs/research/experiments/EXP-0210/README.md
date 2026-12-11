# EXP-0210 Owner eligibility and frame cost

## Decision

The native along-arm frame contains 41 geometric candidates and zero validated material-compatible promotions. Preserve the default renderer. EXP-0207 supports CSR as the first candidate lookup. Material equivalence and reconciled opacity ownership must be validated separately before measuring an integrated candidate. The frozen no per-splat CPU LOD work rule excludes a synchronous scan of all active splats every frame.

## Material witness

Use the final source slot, model revision, hierarchy path when present, stable source seed, post-LOD weight and actual packed geometry and residuals. Resolved atlas occupancy is a summed field and cannot recover ownership. The 41 records include 16 macro and 25 camera-local owners. This historical witness selected no GPU-generated hierarchy child and has zero residual bytes. Future edited or GPU-generated owners need explicit producer provenance.

| Captured archetype | Geometry candidates | Dust LUT flag | Cull offered | Microdetail | Existing raster opacity |
|---|---:|---:|---:|---:|---|
| FRACTAL_DUST | 17 | 17 | 17 | 1.3799–1.5 | Turbulent filament factor |
| HII_NEBULA | 20 | 0 | 17 | 1.2803 | PDR shell factor |
| AGN_OUTFLOW | 4 | 0 | 4 | 1.3203 | Rescaled filament factor |

All four type-5 owners are camera-local. Current generation uses that archetype for some reflection nebulae. Archetype labels do not establish material provenance. The dust LUT bit selects a spectral table without establishing zero emission or spatially uniform extinction. All 41 have positive weighted opacity. No owner falls in a stock neutral microdetail range. H II would have non-unit extinction even at neutral detail because the shader returns the extinction factor 0.32. Texture modulation, raster-convolved covariance, support taper, near clipping, saturation and self-shielding all require independent comparison. EXP-0197 already demonstrates why an opacity-labeled primitive and a genuinely zero-emission primitive cannot be treated as interchangeable.

Begin a private control with a genuinely zero-emission smooth Gaussian owner, scattering disabled, independent exact finite reference, foreground/embedded/background points and mixed diffuse sources. A subsequent material experiment should hold actual phase, optical budget, post-LOD weights and projected support fixed for the texture-modulated dust family. Evaluate exact independent finite material integration, optical-depth distributions, opacity/luminosity budgets and several wavelength and viewing settings. Assess PDR and type-5 separately. A matching unmodulated atlas is insufficient for a material match.

## Ownership across production passes

- **Atlas author and resolve.** Compute one promotion partition after spawn and final LOD, before the extinction splat. The direct residual atlas omits a promoted owner's opacity from both cascades. When an owner map is incomplete or the capacity fails, select the all-atlas frame before any consumer reads it. Recompute the complete partition as a unit. Never drop only the overflow suffix or add an analytic value to an owner already retained in that same optical column.
- **Point core and diffuse pixel emission.** The full-scene source aperture multiplies point flux by the existing sorted transmittance. Diffuse emitters likewise read the running transmittance. Reconcile one promoted owner by removing its old centre-ordered opacity step and applying the promoted finite interval once, clipped at each relevant source or material boundary. Apply the new opacity within the recurrence so diffuse emission, in-scatter and self-shielding see the correct interval. Multiplying a finished image or its cumulative transmission by a complete second column is incorrect. The tile pair retention budget is a rendering constraint, not an authority for physical owner existence.
- **Cull diffraction and compact emitters.** The separate atlas query in cull only affects gate-selected bright-star and compact diffraction candidates. Use residual plus finite promoted opacity at the actual source midpoint before applying the diffraction rank, independently from pixel-core integration. The same source optical budget is shared across the two physically distinct appearance paths. Off-view candidate centres use a world query.
- **Sky shells and background.** Embedded shell queries need residual plus promoted finite attenuation at their actual endpoints. Existing full-column foreground reuse requires the same completed interval, and only applies where the camera ray/domain match. Telescope operators still receive the attenuated signal.
- **Scattering and lighting.** The local light cache and half-resolution volumetric pass currently query source-to-light rays and camera steps with cone-dependent mixing of red and cone-softened green atlas channels. A camera tile list cannot answer arbitrary light rays. Keep shadow-enabled production all-atlas until a world-space representation is validated, or give that path a separately authored complete shadow-only approximation with no repeated analytic owner sum on that same shadow query. A second atlas changes memory and frame cost. The packed texture has nonlinear cap/resolve and mixed ownership, so subtraction after resolve does not recover one owner. Preserve physical scattering and emitting source terms separately from the chosen transport approximation.

Current cull and tile raster each have eight storage bindings. The isolated standalone fixture binding count leaves room the production passes may lack. Before integrating, use a dedicated prepass with an ABI-compatible output or demonstrate safe co-location of existing buffer fields. Preserve the default capabilities and use no readback as an interactive workaround.

## Index construction and transfer

The archived positive weighted dust inputs numbered 4,657 among 67,306 active slots. A warmed full-slot CPU classify/decode took ~0.67 ms on Apple M3 Pro, including actual geometry admission. The 10,538-slot macro/append scan still checks the same 4,657 dust inputs. Rechecking the known 41 candidates takes ~0.015 ms and cannot discover a newly eligible source. The renderer has CPU access to macro and appended packed data, but general child/residual authority may be GPU-only. A CPU path would need an independently verified event-fed compact stream, keyed to the owner revisions. Start with GPU-resident authoritative selection for general pose/edit support.

The owner-centric CSR builder projects a wholly front-facing covariance AABB to a conservative, padded screen rectangle and runs the original cone tests only there. A camera-plane-straddling box conservatively tests all tiles. 13 of 41 real owners and 141 of the 185-centre stress set take that branch. Both construction routes produce byte-identical CSR for all measured grids. At both native tile sizes they reproduce the EXP-0201 CSR bytes and preserve all in-view point and diffuse owner masks. The 76 off-view point-centre rays retain the independently verified BVH path.

| Same angular pose | Tile | Projected / all pair tests | Projected CSR median / p95 (ms) | CSR / logical payload (bytes) |
|---|---:|---:|---:|---:|
| 480×270 | 16 | 10,639 / 20,910 | 0.236 / 0.291 | 23,148 / 36,320 |
| 480×270 | 32 | 2,877 / 5,535 | 0.092 / 0.096 | 6,516 / 19,688 |
| 960×540 | 16 | 41,967 / 83,640 | 0.988 / 1.017 | 87,644 / 100,816 |
| 960×540 | 32 | 10,625 / 20,910 | 0.258 / 0.273 | 23,148 / 36,320 |
| 1920×1080 | 16 | 166,403 / 334,560 | 3.619 / 3.776 | 343,156 / 356,328 |
| 1920×1080 | 32 | 41,939 / 83,640 | 0.958 / 0.973 | 87,644 / 100,816 |

Higher resolutions retain the same physical owners and angular camera. They are size scenarios without new captures. Estimate adds 112 bytes in seven aligned geometry vec4s per owner, four slot-mapping bytes per owner and an 8,416-byte slot promotion bitmap. The 16 px native projected builder uses a 4,080-byte temporary tile bitmap. A 3D index, packed outputs, LUTs, padding and fallback capacity are additional. The 185-centre stress case deliberately includes owners excluded by the final support gate. At 1920×1080 its 16 px rebuild costs 31.18 ms. This is an adverse scaling witness, not a frame estimate.

Host typed-array copy for the native logical payload took under 1 µs. This excludes the device upload call, actual DMA/residency, or fence. Re-reading complete primitive, residual and weight buffers would move 8,884,392 bytes plus fences before rebuilding and cannot be an interactive prerequisite. Cache only for unchanged owner/weight/material revisions, eye/fine geometry and viewport/projection. Time GPU selection, bounds, count/scan/scatter and residual volume independently. Keep compatibility for idle, moving and camera-plane-crossing frames. Explicitly budget complete fallback or capacity allocation.

## Occupancy-to-frame validation

1. Under fixed camera and source identities, log authoritative extinction counts, geometric eligibility, proposed material eligibility, source weights and owner overlap. Repeat for the along-arm capture, camera-plane crossings, higher resolutions and S1–S6. Separate missing source admission, atlas guards and tile pressure.
2. Record actual query counts in the current production passes. Split cull-gated diffraction calls, camera pixel and emitter interval events, shell/background, light-cache and half-resolution shadow/god-ray queries. Log interval and candidate-count distributions, rays with no work, frame overflow and index rebuild versus reuse. Distinguish cull-offered, retained and actual illuminated/visible samples.
3. Use all-atlas A/A, exact material reference, and a single indexed replacement as separate controlled arms. Compare 16 and 32 px grids and cached/dirty builds with identical rays. Include embedded sources, diffuse/emitting overlap, signed internal sight lines, extinction, source energy and multiple bands. After a scattering-off witness, validate an explicit shadow/lighting representation. Any unsupported material or invalid ownership falls back coherently.
4. Measure CPU construction and submission, GPU pass times, and real frame p50/p95/p99 at native project resolution. Include selection, count/scan/scatter, upload if used, atlas author/resolve, cull/tile/compose and changed lighting passes. The critical path is measured end to end. EXP-0207's prebuilt CSR query took ~0.050 ms for 8,405 point rays and ~0.139 ms for 129,600 full diffuse opportunities. Those numbers cannot be added to or subtracted from production timing until the actual call counts and overlapping interval work are captured. Apply existing frozen S1–S6 constraints, including the internal fly path, without reducing output quality.

## Replay

    OPENBLAS_NUM_THREADS=1 python3 export.py /tmp/rosse-exp0195.Eo8sCW > owners.json
    node build-cost.mjs . /tmp/rosse-exp0195.Eo8sCW > cpu-cost.json
    python3 material-and-support.py /tmp/rosse-exp0195.Eo8sCW /tmp/rosse-exp0201.YPvgB3 . > material-and-support.json
    shasum -a 256 -c manifest.sha256

CPU measurements use warmed Node, reused arrays and 24 timed batches. No browser or GPU was used. The source evidence hashes actual inspected content because the shared worktree had ongoing unrelated changes. This experiment edited no tracked files and accessed no observations or HOLDOUT data.

Local replay packet `datasets/splat_realism_bench/iteration16_takeover/exp0210-opacity-index-build/replay.tgz` is verified at SHA-256 `21bd252231d69faedc2cdaba80012c14aed57ac550af7c9da4e299c88ae05024`.
