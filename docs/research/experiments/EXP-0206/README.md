# EXP-0206 · Tile overflow makes the stock native frame nondeterministic

**Decision:** reproduced and causally localized an exact stock control failure. Existing scientific and exact repeat requirements still apply. No production fix or performance result.

This replays the fixed low-root-count production camera and four-frame sequence from EXP-0202. The sightline and observation state remain unchanged. Untouched fresh stock browser contexts reproduce scene-stage divergence while the earlier raster stage is byte-exact. The earlier stock failure differed over six whole 16×16 tiles and remains archived unchanged. It occurred after two additional hierarchy-warming reads relative to the earlier raster, so the stage label alone could not locate the fault.

A separately staged observation copy uses the same tracked dc77c652 shader code and adds only COPY_SRC buffer or texture allocation access to the existing outputs. Same-frame framebuffer, raster foreground/transmittance, both half-resolution god-ray textures, tile counts, caps, offsets and cursors are hashed. Complete selected sorted membership and all tile membership hashes are recorded. Both branches use the same controlled chronological render sequence. Readback uses the already-rendered buffers before any new frame.

| Pair of fresh native repeats | Observed stage | Oversubscribed tiles in each run | Tile lists that differ |
| --- | --- | ---: | ---: |
| Three normal instrumented baseline pairs | Earlier raster | 0 | 0 |
| Three normal instrumented baseline pairs | Scene-frame raster and composed scene | 31 | 5 / 11 / 6 |
| God rays disabled only | Scene-frame raster and composed scene | 31 | 6 |
| Eight extra upstream raster warmups | Earlier raster | 210 | 206 |
| Eight extra upstream raster warmups | Scene-frame raster and composed scene | 210 | 133 |

For every instrumented pair and stage, the set of differing sorted-list tile IDs exactly equals the changed-tile set in foreground emission and the output image. Counts, caps, offsets and cursors are byte-identical within every pair. Raw and filtered god-ray textures are also byte-identical within every pair. Both rays enabled and rays disabled reproduce the problem. Additional rewarming settles the hierarchy to zero new tasks in the final three updates but expands the overflow spatially. This fixes the origin directly at stock retained membership rather than the observation composition stage or readiness of shader resources.

The pinned scatter pass uses stable per-primitive quantile thinning and then atomically reserves a position, writing only when that position is below cap. Thinning leaves a deterministic number of eligible candidates that can still exceed the cap, so GPU submission order decides which members occupy the bounded prefix. Sorting is downstream of that choice. For example, native tile 806 has 4,552 multi-tile candidates both times, cap 4,096 and a cursor of 4,116 after thinning. Fixed A retains (depth 4031, primitive 17606) and fixed B retains (depth 4086, primitive 205) in its place. Normal fixed A/B differs by one retained primitive replacement in each of five complete raster tiles. The additional normal replay gives other replacements. Fixed A/B transmittance remains exactly equal in this particular pairing. Several other differing pairs show corresponding transmittance changes even though their god-ray textures stay exact.

The comparison figure shows actual stock A and B with one common grayscale stretch, and the signed native F814W difference. Orange tile boundaries mark changed retained lists. Figure values describe this manufactured low-root configuration and do not quantify affected frame rates, ordinary camera prevalence or calibration. Exact controls fail scientifically as recorded.

## Replay and retention

Pin two full Git snapshots at dc77c652 with Rosse Web dependencies. Place them at stock/web and witness/web. Apply readback.diff to the witness copy only. Keep identical browser and WebGPU configuration from the manifest when testing reproducibility. Run from the archive root with Chrome, Node/Playwright and NumPy.

```sh
bash run.sh
python analyse.py > report.json
python figure.py
```

Live atomic membership may differ between separate campaigns. After replay use the captured manifest and fresh SHA-256 list rather than requiring a particular arbitrary member. The 1,160 original raw readback files are retained outside Git at datasets/splat_realism_bench/iteration16_takeover/exp0206-native-scene-aa/output, with the archived checksum list rechecked after storage. The compact archive includes the frame/source digest lists, full captured metadata, numeric evidence, raw sorted membership pairs for the five direct baseline witness tiles, and the supplied prior failing metadata. No tracked shared files or protected observations were changed.

The local replay archive is `datasets/splat_realism_bench/iteration16_takeover/exp0206-native-scene-aa/replay.tgz`, SHA-256 `391d7fd83dac9fa02eb6a9822e8f619332e106fdb30a4aaa25c4e76db0bbf9df`.
