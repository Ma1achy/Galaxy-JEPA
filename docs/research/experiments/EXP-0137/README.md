# EXP-0137 · Conservative stellar-shell rejection before geometry

This isolated implementation and timing study starts from the clean `8142fd0` Rosse stock rendering used in EXP-0130, EXP-0131 and EXP-0135. It changes only the stellar-shell fragment shader. The same seeded voxel hash is evaluated in the same order. A spawn draw above `spawn_prob * 1.000001` rejects the voxel before construction, square root and normalization of its position. The original later comparison with the latitude-adjusted probability remains unchanged. Accepted sources still use the same bounds, projection, extinction, PSF, diffraction, detector appearance and visitation order. No feature toggles change the production candidate.

For the shader's finite positive shell probabilities, the analytic latitude multiplier is at most one. The multiplicative margin makes the new early bound conservative for shader f32 error as well. For nonnegative `a` the `(3 + 2 a)`-ULP allowance at `exp(-a)` yields an absolute bound no larger than `3 * 2^-23` for normal values. The latitude blend uses coefficient 0.58, and the margin also allows rounding of the multiplication and addition in the blend and threshold. Near-underflow exponential values are far below the threshold. The original late threshold still decides all accepted draws.

## Exact output

Both independent stock pages and the candidate agreed byte for byte for all 24 comparisons across eight fixed raster, full linear scene and genuine display render snapshots. The snapshots cover full-feature orbit, deep orbit, interior fly, orbit without deep field, stellar shells, IFN or all sky, and fly without stellar shells. Stock also matched the archived EXP-0135 controls for the five repeated orbit fixtures. The readback uses the normal display shader into an offscreen target with byte-exact RGBA hashing. These fixed-camera checks cover the tested HST view and one GPU backend. They do not establish full trajectories, other instruments, lensed views, cross-backend exactness or acceptance.

The candidate Vite production build and all 15 WGSL validators passed. The stock patch applies cleanly.

## Paired performance

Use Chrome WebGPU Hardware Metal timestamps at 1440 × 900 desktop_96k. Each of four pairs per camera path reverses stock and candidate order from the previous pair. The frames within a pair have identical active population counts. The paired effect is the difference between each variant's median timings, and ranges below are over four pairs. The deep path uses the first 16 timed poses of the benchmark-style zoom sequence. The fly path changes the position of the same interior camera. The all-sky-off path is a negative timing control. These narrow samples are not independent machine-level replications.

| Camera path | GPU span saving across pairs | Median GPU span saving | Median composition saving |
| --- | ---: | ---: | ---: |
| Full-feature orbit | 1.358 to 1.662 ms | 1.509 ms | 1.489 ms |
| Deep orbit | 0.394 to 1.568 ms | 0.510 ms | 1.066 ms |
| Interior fly | −0.201 to 1.322 ms | 0.376 ms | 1.044 ms |
| Orbit, sky off | −0.159 to 0.060 ms | −0.050 ms | −0.022 ms |

The held-RAF direct-canvas orbit queue-fence means were 23.658–23.871 ms in stock and 22.188–22.375 ms in candidate. Every measured orbit still exceeds the unchanged frozen 16.67 ms gate. Composition time falls in all full-feature pairs, but concurrent GPU passes make the total effect smaller and less stable for deep and fly. The sky-disabled placebo shows no comparable benefit.

This is a scoped, appearance-preserving candidate for further review. No shared renderer code or frozen configuration was changed. The full performance, visual, instrument and dataset gates have not been performed. No HOLDOUT was accessed.

## Reproduction

Export the tracked `web` tree from the commit in `source-head.txt` into private `stock/` and `candidate/` trees. Install the same web dependencies for both. Apply `early-stellar-reject.patch` only in the candidate tree, build both applications and run the paired harness with local Chrome and approved GPU access.

```sh
(cd stock/web && npm run build)
(cd candidate/web && npm run build && npm run validate:wgsl)
bash run-paired.sh 5328 5329
python3 analyse.py > summary.json
```

The launcher uses the prebuilt Vite preview on separate local ports. Browser sessions capture exact hashes before timing. `paired.json` preserves fixed camera and observation input, all stage hashes and frame-level CPU and GPU measurements. No large images are required for the exact comparisons.

The compact patch uses `git apply --unidiff-zero`. Copy `../EXP-0130/orbit-audit.json` to `exp0130-reference.json` and `../EXP-0135/sky-components.json` to `exp0135-reference.json` in the scratch directory before invoking the runner.

Decompress `paired.json.gz` to `paired.json` before replaying the analyser. Its uncompressed SHA-256 is `79de5d36c97095f2aa9a0ed276eca248a2d622a2d603a500e881a691d03af97d`. The [WGSL accuracy specification](https://www.w3.org/TR/WGSL/#floating-point-accuracy) gives the exponential error bound. Independent review checked the seven physical ranges in this implementation.
