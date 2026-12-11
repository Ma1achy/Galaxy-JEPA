# EXP-0222 · Forward sparse overflow collection and global commit gate

**Decision:** CPU and static WGSL preparation only. Exact stock admission traversal can be reused with a sparse lookup and complete-frame commit barrier. Runtime cost and native integration remain open.

The forward kernel is derived directly from the pinned stock scatter entry. It reuses actual clamped overlap, conic rows, current slot-ID PCG quantile rank, clean per-pool allowance and the stock quantile threshold. It replaces destination access with lookup of the overflow tile ordinal and writes an eligible record only for that pressure range. All records go through the same complete cursor, range, clean quota and duplicate criteria as the inverse design. Nothing writes the native list during collection or rank selection.

## Cost on the actual archived workloads

| Native frame | Overflow tiles | Inverse slot–tile predicates | Forward stock overlap visits | Forward subset reaching the per-pool rank gate | Forward staging scratch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early fixed raster | 0 | 0 | 0 | 0 | 6,464 B |
| Fixed scene | 31 | 1,036,268 | 2,937,085 | 137,638 | 3,060,948 B |
| Settled fixed scene | 210 | 7,019,880 | 5,159,130 | 1,180,308 | 20,762,864 B |

Earlier inverse numbers count tests of submitted source slots against an individual requested tile, including early rejects. Forward numbers count actual stock overlap visits after bounding rejects, estimated from the complete exact pre-thinning tile demand. They are different work units and do not measure timing. The forward method visits fewer source–tile associations in the measured settled case and incurs added traversal in the smaller sparse case. Only pressures proceed to the rank budget checks and collect the exact 127,236 or 865,158 eligible records. No frozen performance threshold changes.

The forward map has one 32-bit zero-sentinel ordinal per existing screen tile. Zero denotes inactive and tile ordinal + 1 denotes work. For 1,600 tiles it adds 6,400 bytes of lookup and one further 16-byte indirect command. The planner uses eight storage bindings, collector five, selector five, validator five, global gate two, native writer three. The reflect check verifies the existing record and descriptor ABI. Resource sizes exclude the 16-byte immutable limits uniform. Ranking and validation retain current exact clean stock quotas with feasible reconciliation only after a pool's observed eligibility runs short.

## Whole-frame fallback

Planning allocates a complete worklist, or emits zero indirect work when any exact range cannot be allocated. It writes no native tile entries. The validate_overflow entry reuses EXP-0088 duplicate verification while replacing its earlier writeback with per-tile readiness. The gate_overflow entry inspects every expected tile after all validators finish. A single failure disables every coordinated native commit. Input no-overflow frames keep original sorted membership and dispatch no collector, rank, validation or native commit groups. Planning and gate runs and the proposed lookup/counter clears have unmeasured overhead. Fallback preserves the original stock behavior and leaves the frame unresolved for deterministic repair.

In the native integration, clear the lookup ordinals, observed collector cursors and duplicate flags each frame before submissions. Planner checks original disjoint caps and initializes its three indirect descriptors, including disabled final commit. Shader writes and subsequent indirect-command reads occur in separate ordered compute passes. Allocate the argument buffer for STORAGE and INDIRECT. Words 0, 4 and 8 launch forward collect, rank/validation and final commit, respectively. The final global stage rewrites only the command at byte 32 and diagnostics. Keep no extra native list after sorted output. Commit uses the stock dual-word depth/index ABI and existing depth sort.

## Replay

Run from the archive directory with the exact EXP-0206 readbacks, Python/NumPy and Node with Rosse's reflection dependency.

```sh
python derive.py
python audit.py /path/to/EXP-0206-raw > work.json
node reflect.mjs /path/to/rosse/web > reflection.json
```

CPU audit verifies both actual pressure sets, original allocated underfill exclusions, one-short planning resource failures, and all rejected/missing per-tile completion statuses without any native destination changes in the model. Forward complete native eligible mirrors were independently established on 31 tiles in EXP-0209's diagnostic. These new shader entry points and indirect GPU coordination remain untested in native execution. Static ABI reflection is not native shader compilation. No tracked changes, GPU tests, performance claims or protected observations.

Local replay packet `datasets/splat_realism_bench/iteration16_takeover/exp0222-forward-overflow/replay.tgz` has SHA-256 `d86c5e38f9af099796211c445993e487686c5ceba84729adb80559f679ba9c38`.
