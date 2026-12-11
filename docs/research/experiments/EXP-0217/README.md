# EXP-0217 · Sparse native overflow staging design

**Decision:** bounded GPU-resident shader preparation and a measured CPU design audit. No host integration or native execution in this experiment. Dense allocation and repeated per-tile inverse checks are concrete resource concerns.

The shader sources in this archive use the pinned worktree Git object recorded in source-head.txt. The tested stock order is cull, exact prefix allocation, probabilistic scatter, depth sort and raster. The existing GPU scatter can oversubscribe its deterministic prefiltered cap because it keeps only the first atomic reservations. The design inserts sparse worklist, eligible collection, staged exact selection and validation before the unchanged canonical sort. A full frame with no residual overflow writes no native membership and schedules zero inverse, selection and commit workgroups. It only pays the worklist planning and proposed buffer clears. No frozen runtime threshold is changed.

## Proposal and compatibility

1. Read the live post-scatter cursor and original allocated cap before stock tile sort overwrites the cap with retained count. A deterministic exclusive scan over tile ID emits only overflow descriptors, globally unique entry offsets, compact tile IDs and two indirect dispatch arguments. Capacity, allocation bounds and adjacent native ranges are checked before enabling any repair dispatch. Neither cull nor prefix budget is changed.
2. Collect the complete already-eligible native stream for each pressure tile in scratch. The collector uses the same canonical conic-span helper, exact clean stock rank function and Q16 gate. It uses original allocated cap, not post-sort retention. Route becomes invalid if actual collected cursor differs from stock. Slots and fields are read-only. This preserves both native compare stage and no-overflow bytes.
3. Adopt the tested EXP-0088 staged ranked selector with the clean target's canonical compute_tile_budgets. The previous diagnostic's half-cap/1,024 single reserve is replaced by actual clean quarter-cap/640 authority. Use observed eligible counts to redistribute only genuinely unused quota to the other pool while maintaining the feasible total. Rank by Q16 then slot and retain existing duplicate, count and range checks. Competing mixed-pool quotas are checked with manufactured CPU cases and still need exact native testing under the actual stock combo.
4. Adopt the existing duplicate-validation portion of the commit shader. Only validated rows are unpacked into the native vec2 depth/index range. Preserve the original tile cursor and let the canonical stock sort provide final ordering. Do not take the second standalone reference depth sort. Tiles with unsupported capacity, scratch exhaustion or invalid output keep all original stock bytes. Diagnostics must mark these frames as unresolved for strict reproducibility, since fallback preserves stock behavior.

The planner, inverse collect, rank and commit kernels reflect 7, 5, 5 and 5 storage bindings respectively. That stays within the normal eight-storage shader-stage budget. Structs reflect 32-byte Tile, 20-byte record and the existing 256-byte ObsUniform. The commit leaves the renderer's native 8-byte entry and all original raster resources in place. The host has to allocate indirect arguments with STORAGE and INDIRECT usage and clear per-descriptor observed cursors and duplicate flags before selection, using COPY_DST scratch. Engine integration should verify actual negotiated buffer/device limits, adjacent prefix-range consistency, and zero-work indirect dispatch before any candidate acceptance.

## Measured work and bounds

| Native captured workload | Residual pressure tiles | Eligible records | Sparse scratch bytes | Inverse slot–tile tests | Existing traversal candidate visits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early fixed raster | 0 | 0 | 48 | 0 | 1,780,300 |
| Fixed scene | 31 | 127,236 | 3,054,532 | 1,036,268 | 2,937,085 |
| Settled fixed scene | 210 | 865,158 | 20,756,448 | 7,019,880 | 5,159,130 |

Scratch includes the 20-byte record stream, 4-byte staging words, descriptors, IDs, counters, telemetry and indirect dispatch header, plus one common 16-byte limits uniform excluded from the table. Capture uses 33,428 active slots throughout. Settled max post-quantile excess is 72 records per tile. There is no universally safe fixed 4,096 or 4,160-record collector limit. Use exact cursor-sized ranges from an all-or-nothing plan. A one-record, one-word or one-tile shortage in the CPU replay disables all native writes. The replay also refuses a physical-slot-mask overflow and an invalid native bound. It keeps existing allocated underfill and exact-cap no-overflow memberships outside the worklist.

Allocating 4,096 20-byte records for each of 8,160 tiles at 1920×1080 would require 668,467,200 bytes before overflow allowance. The current main renderer's target maximum single native list allocation is 268,435,456 bytes and its actual usable limit is negotiated. Thus a dense record staging design cannot be assumed viable. Measured sparse allocations fit a much smaller envelope but their worst-case memory/performance are not validated. A capped CPU estimate cannot justify a safety cap in the published renderer. At 210 tiles the direct inverse method already performs more slot–tile tests than stock visits before its rank histogram and duplicate validation. A forward reuse of the existing exact conic scan restricted to an overflow mask is a practical competing hypothesis, with the same scratch bounds and custody requirements.

## Replay

```sh
python derive.py
python budget-audit.py /path/to/EXP-0206-raw > budget.json
node reflect.mjs /path/to/rosse/web > reflection.json
```

The raw EXP-0206 proof and matched archive inputs are required for quantitative budget reproduction. Static parser/reflection does not establish native compilation, GPU synchronization, performance or scientific equivalence. Source variants remain scratch-only. No HOLDOUT, GPU work or tracked source changes.

Local reproduction packet `datasets/splat_realism_bench/iteration16_takeover/exp0217-inverse-overflow/replay.tgz` has SHA-256 `c571b001a3d5e0c43c4cbd664c831f90f44446715fc6bf238e4bf498c2e86495`.
