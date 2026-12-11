# EXP-0244 Short-list sort workgroup census

## Decision

A 64-lane workgroup with 128 scratch words is an exact candidate for tiles whose allocated cap is at most 128. The unchanged 256-lane sorter handles everything else. The scheduling opportunity is concentrated in sparse/modest list views. It has no opportunity in the dense archived S5 pillars view, where raster remains the measured bottleneck. The candidate has no measured GPU speedup.

## Actual archived workload

The six detailed native view snapshots use 1,920×1,080, HST true Hα, seed 628 and Mode A. Three repeated 8,160-tile native allocation/retention readbacks for each view were checksum-verified and compared against twelve independent timed frames per view. Count the lane slots in each comparator pass. Preserve the exact number of scalar compare pairs and comparator-wide barriers. The opportunity excludes CPU allocation, bandwidth, hardware scheduling, shader compilation, occupancy and timing behaviour.

| Frozen view | Whole sort p50 (ms) | Raster p50 (ms) | Eligible workgroups / 8,160 | Active scalar compare pairs | Logical compare lane slots removed |
|---|---:|---:|---:|---:|---:|
| S4 H II complex | 1.119 | 28.563 | 7,851 | 13,811,744 | 71.22% |
| S4 concave dust | 1.499 | 56.765 | 1,443 | 36,717,312 | 10.58% |
| S5 toward centre | 1.850 | 67.579 | 1,593 | 62,675,456 | 9.19% |
| S5 along arm | 1.694 | 62.161 | 1,719 | 51,092,736 | 10.93% |
| S5 toward pole | 1.197 | 35.206 | 7,264 | 17,145,856 | 64.73% |
| S5 arm pillars | 2.663 | 108.505 | 0 | 123,032,832 | 0.00% |

Small-list loads/stores can require two 64-lane iterations where the stock 256 path performs one. S4 H II load/store round counts rise from 8,160 to 14,510 per stage, and S5 pole from 8,160 to 15,424. Actual entry bytes read/written, sort depths and retained list membership remain unchanged. Per-group scratch falls from 16,384 to 512 bytes only on short groups. No saved word count implies corresponding elapsed improvement. Old independent whole-suite checkpoints measured S1–S6 median sort times .723, 2.806, 3.331, 3.047, 3.469 and 1.186 ms, respectively. Their raster medians were 4.538, 35.857, 59.994, 62.282, 71.136 and 6.885 ms. Those are separate earlier timings, not new per-tile coverage or matched timings for the recent working-tree renderer. Current workload assumptions still require native confirmation.

## Candidate and exact output evidence

The checked-out committed sorter uses wide vec2 depth/index storage and overwrites its cap with retained count. The inspected working-tree path uses packed 32-bit depth/index and preserves the allocated cap in low 13 bits with retained in high bits. Both source snapshots are included. In each path the classifier must operate on the final unmodified allocation cap before the sort. A tile can be safely classified short before actual cursor demand is known because retained is min(cursor,cap). All archived detailed frames had no cap underfill, but the exact tests include short actual counts on large cap, retaining the conservative large path.

The supplied scratch specialisations derive from the relevant canonical sorter, changing only workgroup-size accounting, scratch extent and workgroup-to-tile lookup. All barriers, active compare pairs, sorted keys and final metadata rules remain those of the selected source ABI. Keys include depth ties, physical slot ties, the reserved maximum legal packed key and padding; no admission or repair scheme changes. The CPU compare-index emulator reproduced both canonical sort output and independent uint32 sorting on 66 archived live EXP-0209 pressure/control lists, plus 953 constructed count, tie, cursor, threshold, zero/fill and boundary witnesses. Exact mixed-list partition and byte-guard checks also passed 24 permutations over 162 fixture tiles.

The standalone router appends short tile IDs at the front and remaining IDs from the back of one resident list. Arrival order can differ safely because tile ownership and the within-tile sort are disjoint. For 8,160 tiles the list and header require 32,672 bytes. Those counts are also the two indirect sort dispatch arguments. Reset both triples each frame. Running the router separately after prefix permits direct timing and easy A/A. If selection fits and shows benefit, evaluate writing the same list in the existing prefix pass to eliminate an extra full routing dispatch. A reset/classification or dispatch-limit failure should use the unsplit stock sorter before any speculative sort modifies the tile entry/cap buffers. A dense view may use the stock dispatch, and no candidate may alter final rank or quota as a fallback. The scratch shaders have passed offline reflection only.

## Native follow-up

Run identical already-retained old/current ABI inputs through untouched, short-plus-large, and restored stock sort. Compare full entries and metadata, including unused guard words, and confirm exact native raster transmission and emission outputs under a legal deterministic frame. Include real small supports, short/large mixed frames, large-only pillars, underfill and historic overflow. Once equality is established, measure total router plus both sorts and full frame with actual indirect dispatch, same warmups and alternating run order. Record GPU stage and memory overhead separately. S1–S6 and native quality constraints remain as frozen. This proposal cannot resolve S5 dense raster time by itself.

## Replay

    OPENBLAS_NUM_THREADS=1 python3 census.py /tmp/rosse-exp0052.wc0kiD /tmp/rosse-exp0209.iG2FeK /tmp/galaxy-splat-takeover-perf-stable-seeds.json . > report.json
    python3 specialize-sort.py working/tile-sort.wgsl working-sort
    python3 specialize-sort.py committed/tile-sort.wgsl committed-sort
    shasum -a 256 -c manifest.sha256

No GPU launch, new observations, tracked changes or experimental absorption changes.

The original workflow, source snapshots, specializations and replay hashes are preserved in the ignored archive `exp0244-short-tile-sort/replay.tgz` with SHA-256 `9ca8916617f2e3dbbd1742e2befc2ac0c6d5908d9bc9ca508ac16616d19ab9ff`.
