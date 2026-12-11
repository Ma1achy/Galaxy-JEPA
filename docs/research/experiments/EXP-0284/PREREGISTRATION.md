# EXP-0284 · Native sensitivity under a forced common-cap winner set

**Scope** · Diagnostic only, using the one fixed manufactured Antennae pose from EXP-0263/0269/0275. The pressure policy changed the class and q16 distributions in EXP-0275. This run investigates the actual downstream sensitivity of that fixed choice.

## Inputs and guards

Use the EXP-0275 candidate build, whose archived patch bytes, actual full eligible exchange, packed bounds and census are verified under existing external SHA-256 values. Regenerate the complete common-cap plan using the live eligibility-preserving Node dry run and require exact equality with the independent reviewer’s pinned 136,716-byte patch. Require independent prior overlap closure and exactly the three disjoint pressure spans. In native u32 entries these are [21799,25895), [48552,52096), [200189,203942) for tiles 41/71/713. No extra quota, tiles, primitives, geometry settings, or physical transport effects change.

Use the exact archived Antennae seed, time 0, 448px literal orbit pose and optical bands F814W, F657N and F555W. Disable live RAF execution. Every captured frame must retain the archived params, camera, observation controls, producer macro and residual hashes, full 256-byte native observation state, spectral LUT and active-host LOD weights. The opt-in GPU gate verifies full observation uniform, native macro and residual slices, LUT, active LOD weights, all active packed bounds, every census word and the complete pressure-span cardinality. If any additionally checked value mismatches, no native writes or restore writes may occur. The negative control deliberately changes one expected observation bit only. It must set mismatch bit 64, leaving candidate selection and restoration equal to the ordinary starting arena.

## Native command sequence

The five requests are ordinary-before, selected, selected-repeat, observation-mismatch and ordinary-after. On each selected/negative request the canonical sort runs first. The same native command buffer copies all 33,554,432 arena words to before readback, executes explicit validation and optional selection, copies all words to selected readback, runs real raster, restores original words, copies all words to restored readback, then finishes the customary frame. The full arena includes holes and inactive tail. Use three separately aligned 128 MiB readbacks, about 384 MiB requested only for this signed witness. Default/ordinary frames allocate none of these. If the adapter cannot handle full-readback allocation, report blocked and retain results without reducing the comparison range or leaking partial mutations.

Require exact every selected word against the external plan in those spans and byte equality outside all spans over the full native arena. Require exact before/restored equality everywhere and the absolute initial selected/negative gating state. Selected and repeated output must be bitwise equal even if the ordinary arenas pick different winners. Capture complete raster arrays for all five requests, before/selected/restored SHA-256 and element-wise checks for every word, and gate values. Preserve all failed exact gates. Raster sensitivity is measured against ordinary captures separately from the same-command native word intervention. A standalone ordinary capture need not realize the same atomic stock winners as the pre-intervention stock list.

## Scientific interpretation

Report fixed held rendering sensitivity in each band using relative L1, integrated relative flux, positive-flux normalized L1, peak response and changed tiles. Compute the comparison scale from all 55 stock A/A raster pairs sharing the fixed producer and census from eleven EXP-0260/0269 ordinary observations. Include actual new ordinary frames as separate references. Maxima from this convenience set are descriptive finite-sample bounds and do not determine acceptance. Separate wrapper footprint, image changes and previous distribution mismatch. Do not infer scientific quality improvement, distributional equivalence, policy suitability or timing. No protected inputs, production or shared workspace edits.

## Reproduction

Verify evidence/pins.sha256 and packet.sha256. Run node --test guards.test.mjs, node verify-wgsl.mjs and npm run build in web. node runner.mjs --plan runs no browser. Once explicitly authorised for the exclusive lane use sh launch.sh. With native raster data, reproduce metrics with python3 sensitivity.py capture and the EXP-0260/0269 capture directories. Keep all large raster outputs outside Git.
