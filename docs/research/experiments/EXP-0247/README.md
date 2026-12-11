# EXP-0247 | Native tile sort with 64-lane and 256-lane cohorts

Status: DEV sorter timing and exactness on a pinned clean tree. No renderer integration or acceptance claim.

## Setup

The input pins clean 6ddecd8a793d2eb1da7c72cb304876c4b05152b6 with the committed vec2<u32> native depth/index array and in-place retained caps. This matches EXP-0244’s committed tile-sort and uniform source digests. The two shaders are generated directly from the stock entry point by EXP-0244's specializer. Both use the existing integer bitonic comparator and native caps. The 64-lane route permits only allocation caps at most 128 and has 128 scratch words. The 256-lane route retains 4,096 scratch words. A 32-byte indirect header and one tile-ID list hold both disjoint cohorts. Extra tail guard words in the fixture check bounds. The portable but different working-tree packed ABI is outside this experiment.

Four archived 1920 × 1080 frame shapes preserve all 8,160 per-tile allocation and retained counts from EXP-0052. The keys are manufactured legal depth/index values with a fixed seed. Input keys and layout are identical across both arms. Each real-derived shape has no observed underfill and original cursors were not retained by EXP-0052. An additional 159-tile mixed boundary fixture contains 47 underfilled and 94 overflow tiles. It includes a deterministic reordering of 33 checksummed native EXP-0209 tile payloads plus 126 manufactured witnesses for cap, cursor, repeated depth/index, sentinel maximum, and threshold boundaries. An independent NumPy sort builds expected depth, slot and cap bytes, including all native guards and unused ranges.

## Exact native results

All five fixtures passed stock A/A, actual classifier + both indirect native sort pipelines and stock restoration against the independent oracle over complete buffers. The classifier preserved all seven trailing guard words and unused header words, emitted each tile exactly once and assigned the exact conservative cohort. The candidate uses the allocated cap, so actual short lists inside a larger allocation correctly use stock width. Oversubscribed cursors retain the same bounded native prefix, including the historical controlled payloads. Exact sorting is established on one Apple Metal-3 device and this WGSL ABI. No scene raster or image evaluation ran.

## Paired renderer-stage timing

Each measured fixture ran 2 unmeasured A/B pairs and 5 measured ABBA cycles (10 observations per arm), after all exact checks. Both arms reset input entries and caps on GPU. Paired branch metrics exclude the shared restore copies and the candidate indirect header reset copy. Candidate total starts on the router pass and ends at the large cohort pass. Timed phases restore and verify the same complete output again. Input binding and compiler setup, CPU latency, raster, frame-loop scheduling and app integration are outside the measurements.

| Archived shape | Short / 8,160 | Stock median, ms | Routed median, ms | AB/BA paired delta median, ms | Router median, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| S4 H II complex | 7,851 | 1.381 | 0.502 | −0.887 | 0.00346 |
| S4 concave dust | 1,443 | 1.499 | 1.387 | −0.113 | 0.00381 |
| S5 toward pole | 7,264 | 1.196 | 0.508 | −0.687 | 0.00325 |
| S5 pillars | 0 | 2.664 | 2.682 | +0.019 | 0.00325 |

H II stock observations ranged 1.119–1.768 ms, and all paired deltas were negative (−1.179 to −0.716 ms). The dense-case paired interval spans negative and positive (−0.037 to +0.044 ms). Median component and direct overall timing may differ because of order, interpass cost and aggregation. A zero-work short dispatch has no short cohort timing in the dense case. These are native shader times on fixed input, not S4/S5 whole-view timings.

## Next engineering question

The controlled positive result warrants testing an isolated opt-in scheduling path in the live engine, early enough to preserve stock caps and no stale indirect headers. First prove live whole-frame parity under deterministic stock pressure controls, exact inactive and resize behavior, and unchanged performance on the dense and empty cohorts. The dense no-short case supplies evidence for testing a stock fallback or fused classification inside existing prefix allocation. Evaluate that as a separate comparison. The sorter cannot remove the observed dense raster bottleneck. Frozen gates remain unchanged.

## Replay

Run `python3 fixtures.py PATH_TO_EXP0052 PATH_TO_EXP0209 > fixtures.json` with archived raw data, `shasum -a 256 -c source.sha256`, then `bash run.sh PATH_TO_PLAYWRIGHT_WEB_PROJECT` with Chrome, local WebGPU, Python loopback and compatible Node. `python3 summarize.py` rechecks fixture membership-result evidence and emits exact ABBA summaries. The package contains the exact source, capacity arrays, experimental recipe, retained boundary entries, all checksummed manifests and timing samples. The four larger manufactured payloads are regenerated from frozen archived source rather than repeated in the package.

The verified reproduction packet is retained in the ignored archive `exp0247-native-short-tile-sort/replay.tgz` with SHA-256 `05648600d2227fbce77d6509d4e3455ab063f40ec900756069af2a51a5b21d40`.
