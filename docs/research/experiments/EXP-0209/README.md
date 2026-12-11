# EXP-0209 · Native ranked overflow replay with exact restoration

**Decision:** the existing standalone deterministic selector resolves every measured overflow tile in the fixed native stock frame. This is an observed exact-control repair under a one-frame, multi-only fixture. Production cost, mixed workloads and scientific acceptance remain unverified.

The actual low-root-count camera, instrument bands and render history are from EXP-0206 at stock dc77c652. Two fresh browser contexts reproduce its earlier stock raster hash and exact scene-frame tile count, quota, offset and cursor controls. Their original scene hashes differ. A pristine pinned renderer with isolated COPY_SRC/COPY_DST access exposes exact source buffers and permits bounded replacement. No production shader code is changed. Recompute actual eligible records using both the readonly stock-derived scatter traversal and a reverse per-tile inverse. Each reports the observed cursor counts, full canonical eligibility sets match, every rank matches the stock slot PCG rank, and every actual retained pair belongs to its full eligible set. Both frame contexts produce the same canonical eligible hash. The collector leaves all native buffer lists, tile metadata and rendered foreground bytes unchanged before any replacement.

## Scope and selection

Native stock uses separate uint32 depth/index fields, a 640-source and quarter-cap reserve for single-tile primitives, and retains its post-sort count where the allocated cap was originally stored. EXP-0088 uses packed words and a different single-tile quota. This replay recovers actual cap using adjacent stock prefix offsets and covers only the frozen all-multi input. No single-tile rule is changed or extrapolated. The standalone selector and commit are byte-identical to EXP-0088. The bridge passes stock Q16 slot rank and the actual slot for the tie break. The bridge reconstructs the native dual-word ABI before a write.

- Exactly 31 admissible overflow cohorts contain 127,236 actual post-quantile candidates. Their total retained budget is 126,976, or 4,096 each.
- Adjacent no-overflow controls contribute 8,141 records and retain bytes exactly. Tile 927 retains 4,089 of 4,096 allocated. Tile 968 retains its 4,052-entry allocation without overflow.
- All existing selector outputs agree with an independent CPU rank-and-sort oracle in two arrival orders. Three overflow tiles require one radix scan and 28 require two. Each independent native stock outcome replaces 259 physical memberships relative to its original list, up to 22 in one tile.
- Full native foreground emission, transmittance and freshly recomposed scene are identical across the two repairs. The original composed frames differed in 12 complete tile regions with small nonzero signed content variation. The repairs change zero words outside the owned regions across all three sampled output buffers. Every non-owned native list byte is also exact.
- A finally block restores the saved original lists, reruns the unchanged raster and compositor, and verifies native original lists and all three image addresses byte-for-byte in each independent frame. The original stock scene failure remains in the experiment report.

## Computational evidence and limits

The existing selector uses two 256-bin shared histograms. At this frame's measured cutoff depth, 127,236 eligible overflow records require one or two rank scans. The five-u32 selection records represent about 2.55 MB before padding. The 31 ownership ranges hold 507,904 staged-and-selected u32 bytes, apart from descriptors and counters; native expanded output is twice that size. The validation/commit witness keeps its two local bitonic sorts and 16 KiB workgroup array. The replay actually transfers selected bytes to the CPU and back to WebGPU, so these are workload and memory sizes only. No frame-time, steady-state or integration cost is claimed. A production experiment would need a GPU-resident sparse overflow worklist, actual allocated cap for the selection, full current class-budget semantics, robust underfill behavior and PERF control. Validate it under fixed frozen camera paths before accepting any reliability or physical-quality improvement.

## Replay and artifacts

Prepare a full dc77c652 Web tree in control/web with compatible Node and Playwright dependencies. Apply readback-and-copy.diff in that tree only. The independently captured source excerpts and selected shaders are checked by SHA-256 before the live run. The plan is generated from the EXP-0206 pinned inputs with freeze.py. Sources from the Rosse tree are archived separately from the generated collector.

```sh
shasum -a 256 -c shaders.sha256
bash run.sh
python oracle.py > report.json
```

The matching native scene/raster hashes, all retained and eligible sets, and exact restoration are audited during browser execution. Repaired output pixel buffers were hashed and compared in-process; the archive preserves their hashes, not duplicate repaired pixel buffers. All ten retained raw inputs and stock images were hashed and verified at the ignored worktree dataset path datasets/splat_realism_bench/iteration16_takeover/exp0209-ranked-overflow-replay/output. The compact replay archive additionally includes the raw membership sets from both live frames. No GPU timing, tracked source changes or protected observations were involved.

Local replay packet `datasets/splat_realism_bench/iteration16_takeover/exp0209-ranked-overflow-replay/replay.tgz` is verified at SHA-256 `87457c2e9bf3f1f5f65a21a1a16ca8dde5f9891c91bc166aaaf04f52863a4fae`. Supply the separately retained raw output directory for offline oracle replay.
