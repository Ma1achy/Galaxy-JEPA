# EXP-0310 · Fine detector run rejected at the fixed source-state gate

**Decision.** Inconclusive for the collar. The authorized four-frame invocation wrote only its first 1344² legacy frame. The cross-scale weight gate stopped execution immediately. There were no subsequent treatment or same-arm repeats and no rerun.

The accepted 448² EXP-0305 control from bf6ec94 has 72,410 uploaded slots. The saved 1344² partial control has 72,423. Camera, parameters, observing state, browser, macro and camera-base packed bytes, residual, LUT and luminosity ledgers independently match the preregistered values, after accounting for detector dimensions in the camera. The detector uniforms were [672, 672, 170.10000610351562, 1344, 1344]. The observation uniform hash changes with these dimensions. The native runner passed the browser, live device, observation, CPU producer, shape and detector uniform checks before the first failing cross-scale comparison, the weight hash. The active-slot mismatch also fails under an independent check, although the runner never reached that assertion. No page error was reported. The canonical comparison correctly rejects the incomplete receipt.

The four saved native buffer hashes and finite raster/sideband values replay. The partial off census has no overflow tiles across 7,056 tiles. Its raw pool total is 1,016,934 with maximum raw count and cursor both 2,969. These measurements account only for the single recorded legacy state. They cannot establish shared support across treatments, an exact repeat, or a collar result. The saved first-frame arrays remain in the local archive, referenced by their hashes.

## Exact CPU decomposition

The sealed source was unchanged. Rebuilding the archived state with its canonical macro and starfield producers reproduces the native full LOD weight prefix SHA-256 exactly at each detector size. The first 72,331 entries are identical. The prefix contains 13,563 unit macro weights, 32,768 zero reserved child slots and 26,000 unit camera-base weights. The four-ary macro hierarchy starts at level 0 for all 13,563 sources, with zero child-spawn tasks or active children at either size. All observed weight-vector differences are in the appended camera-starfield entries.

| CPU type | 448² | 1344² |
| --- | ---: | ---: |
| Camera-starfield records appended | 79 | 92 |
| Records with positive weight | 18 | 20 |
| Active camera clipmap levels | 2 | 3 |
| Level 1 disc points | 46 (12 positive) | 46 (12 positive) |
| Level 2 disc points | 33 (6 positive) | 33 (6 positive) |
| Level 3 disc points | 0 | 13 (2 positive) |

All 79 unique coarse seed IDs persist in the finer packed CPU payload. Ten shared weights change exactly, four in level 1 and six in level 2. Thirteen level 3 IDs are fine-only. All entries are packed PROCEDURAL_SUB_PSF_LOD / DISC / POINT_STAR. The existing young-anchor sidecar reports no tracked young owner for these records and preserves exact weights and dynamic payloads when enabled. This optional provenance does not assert stellar ages or absence of every environmental correlation. The saved frame does not contain a native dynamic buffer digest. The payload checksums and ID summaries are CPU provenance with exact native weight validation.

The canonical branch is CameraStarfieldRefiner.updateDynamicOctree, called after FourArySplatHierarchy.update by PhotometricGalaxyRenderer.renderSceneLinearReadback. Its pose key includes detector dimensions. The primary clipmap stops when projected focus-cell size falls below 20 pixels. Per-primitive contribution also uses a continuous screen-size fade, smoothstep(24, 50, projectedCellSize) times an upper cutoff taper. The schedule is camera-dependent in the regular renderer. The exact replay verifies its effect for this fixture.

## Minimal follow-up design

For an isolated geometry witness, add an explicit readback-only diagnostic option that passes a 448×448 clone of the literal camera to the existing CPU dynamic starfield scheduler at both detector sizes. Preserve its pose and physical parameters. Leave the actual camera and detector size unmodified for hierarchy, culling, transfer and output sampling. Reuse canonical generation and the default renderer outside the diagnostic. Lock dynamic records and weights together, then assert same active slot count, all low/high dynamic records and weight bytes at the upload boundary, unchanged exact macro/base/residual/LUT bytes, and the archived exact off state at 448². Compare separately registered same-arm repeats with raw pressure at each scale and require the same physical windows. This locked-source test would scope the cross-grid question to detector-dependent raster, transport and admission for an explicitly matched source cohort. A later stock comparison can separately measure the contribution of resolution-dependent source scheduling. A production LOD policy change would require separate evidence.

## Replay

The lod-replay.ts script uses the pinned scratch source and saved receipts. The partial-audit.py script verifies the partial raw arrays using the SHA-pinned canonical verifier and confirms rejection of the incomplete capture. The postrun.sha256 manifest preserves the native output and replay record. Run `replay-lod.sh` from an extracted local replay packet with the canonical repository path and pinned runtime assets. The result packet is at `datasets/splat_realism_bench/iteration16_takeover/EXP-0310/portable-exp0310-result.tgz` with SHA-256 `84d73743f8b65e096d0c6f10689654dc8efdbbada33e477931124c9aeab159d3`. The matching capture directory and native log are retained beside it. No GPU, protected data or shared source edits were used for this diagnosis.
