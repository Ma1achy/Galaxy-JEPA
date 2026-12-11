# EXP-0260 · Native survivor sets at held merger endpoints

**Decision** · Diagnostic evidence supports the membership explanation for small same-time image drift. No renderer change is promoted.

The single preregistered sweep captured all 64 frames from the Antennae 4038 and minor 5194 synthetic fixtures. We held each pose and recorded 0, 10 and 24 in both inherited and clock-corrected arms, with three adjacent repeats each, an excursion to 8.3 and a return to each endpoint. The only source changes grant COPY_SRC to the existing entry, offset and cursor buffers. Both scratch variants build. No browser or shader errors were recorded. No second sweep, protected data or tracked source edits.

## Exact results

- Independent Python standard-library and NumPy implementations verified every one of the 64 raster and 64 retained-list SHA-256 digests, the original clip and sample labels and all 54 pairwise raster-difference and membership tile maps.
- All 54 pairs have identical packed CPU macro and residual bytes and identical native metadata. Metadata includes both raw demand classes, packed capacity and accepted-count words, actual cursors and native offsets.
- Every frame has 6–15 tiles with raw demand above allocated capacity. Every frame has 1–5 tiles where actual eligible atomics reached the cursor beyond capacity. Equal cursor and kept counts can coexist with replacement of admitted slots.
- Among 54 held pairs, 46 changed resident tile-slot membership and 36 changed raster bytes. Every changed raster tile belongs to the set of changed membership tiles. For 35 of the 36 raster-changing pairs these two tile sets coincide. No changed raster has completely unchanged slot membership. Ten further pairs changed membership while producing byte-identical raster images.
- Five of the six stock-to-candidate endpoint comparisons differ in exact raster bytes, although every one has matching producer and tile-census metadata. All exact failures and the quiet minor endpoint at 10 remain in the archive. The largest relative per-band raster L1 among all 54 pairs is 4.82e−6.

These results localize the observed mismatch to tiles where the same-count survivor sets change. They support, but do not establish experimentally, causality. A held-membership intervention can replay both native winner sets at the same frame state. Slot IDs are native list identities for a held state and make no claims about physical object identity across a changing scene. The observer does not establish deterministic admission or validity of the scientific scene.

## Replay and custody

Use PREREGISTRATION.md, the EXP-0257 controlled source and copy-src.patch. After npm run build, run launch.sh only in the approved exclusive GPU lane. Run python3 membership.py capture and python3 independent.py capture to replay analysis. The first NumPy JSON output hit an int64 serialization error after parsing; coercion of tile indices to plain integers fixed serialization without changing arrays. All three parser unit tests pass.

capture/capture.json records both exact digests and raw files for each clip/time/variant. The compressed history is kept outside Git, with 223 MiB of original uncompressed arrays in scratch. native.log and the checksummed reports preserve exact capture outcomes.
