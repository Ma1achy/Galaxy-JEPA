# EXP-0243 · Independent static review of packed tile overflow

This is a CPU and source review of the 14-file EXP-0238 candidate at d5f6334b65f1777ec64f62c3d0b4d8de61731d33. An independent clean Git export accepts candidate.patch, and every resulting modified or added file matches the frozen candidate bytes. No GPU was run.

## State ownership and ordering

The normal display, benchmark and linear readback paths currently submit each encoded frame before another frame can enqueue observation writes. The private pool runs after stock scatter and before unchanged stock sort/raster, on the same command encoder and queue. This is safe for queue-ordered use: the next frame clears private pressure/cursor/duplicate arrays, its planner rewrites all indirect commands including commit disabled, and active selection rewrites its telemetry. The pipeline relies on that per-frame queue order. It is not evidence for separately batched, concurrently reused frame states.

The optional helper caches bind groups by all seven referenced native GPUBuffer identities. Client debug toggles or viewport contraction without replacement preserve identity. Resizing or replacing actual native counts, bounds, offsets or other bound buffers triggers all six private groups to rebind. An independent mocked execution recorded the intended three clears and six passes, then reproduce-and-resize group counts 6, 6 and 12. It directly tested a 65,536-screen-tile host bound and rejection at 65,537 before binding or encoding.

The opted-out code does not create private pipelines or scratch allocations. The stock timestamp capacity was already 40 slots in the clean source, so that allocation does not grow here. Off mode still bundles the new modules and uses the extracted shared scatter source, which is intended to preserve the same eligibility rules. Its tested zero-pressure hash equivalence does not establish default-off determinism for arbitrary pressured atomic arrivals. The linked 640×640 builds record a roughly 7.04 kB Vite gzip increase. Opt-in allocates the complete fixed scratch pool at initialization even for views without pressure, totaling 12,860,496 bytes of declared buffer storage before allocator overhead.

## Bounds, sentinel and commit

The saturating reductions use limit+1 and accept equality to the configured cap. Independent arithmetic covers exact and one-over 256 worklist entries, 1,048,576 records, a separately constrained staged-word limit, per-tile capacity 4,096, active slot count 524,288 and native destination end. Slots 0 through 524,287 fit the 19-bit index. A valid maximum packed depth/slot key and its slot-first permutation remain below all-ones. The stock Q16 thinning operands are explicitly capped at 65,535 or 65,536, and their products fit unsigned 32-bit arithmetic. Among physically valid pressure tasks each cursor exceeds its cap. This means total retained staged words cannot reach the nominal 1,048,576-word ceiling with the equal record cap and 256-tile constraint; a maximum of 1,048,320 staged words is realizable with 256 tiles at cap 4095. The reserve remains an independent capacity contract.

Collection and rank validation operate on private records. Only exact expected cursor count and retained quota count proceed. Per-tile validation checks selected-slot uniqueness and destination range, then marks status 5. Gate iterates over all worklist owners and emits a nonzero commit indirect command only when every owner is ready. An independent gate model confirms that one pending or failed owner suppresses the entire commit. There is no compensating write rollback after native commit starts. The fail-closed behavior comes from withholding publication until validation, conditional on the input invariants and successful command execution.

One such invariant deserves explicit wording. The planner compares a pressure slice with the *immediately next* stock prefix offset. That suffices for disjointness because stock prefix offsets are monotone throughout the frame. It does not prove disjointness in the event of arbitrary corrupt metadata. A synthetic nonmonotone sequence with a nonpressure tile between two pressure tiles can pass the local bounds while making both destinations overlap. Existing route boundaries make that sequence unreachable from the normal prefix. Retain the canonical prefix dependency, or add a monotonicity preflight if the planner is exposed to untrusted metadata. Likewise, uniqueness checking covers the selected list. The shared walker is what provides distinct eligible slot visits under valid production inputs.

## Initialization and status

Independent host mocks of a pipeline rejection, synchronous buffer creation and write failures, and validation/OOM scope results all return null and destroy every partial allocation. Insufficient storage-binding capability returns before any private pipeline or buffer. The ordinary create path exposes no app-visible reason beyond a developer console warning on scoped failures. In separate synthetic tests a bind-group construction throw and rejection of popErrorScope itself propagate rather than falling back. These are not observed native defects. They delimit the initialization/fallback claim, which does not cover arbitrary binding, device-loss or queue faults.

Host encode success indicates capacity to *attempt* the stages. Planner header status privately differentiates allocation rejection from validation rejection, and indirect commit count would show publication, but neither is read by the renderer. Consequently the optional timer records the encoded attempt, including no-pressure and all-fallback frames. Absence of a timer can mean disabled, unavailable, or skipped for oversized viewport. The integrated normal-pressure capture matches both archived repaired stage hashes and differs from the archived stock result. This is numerical evidence of the repaired output on that fixture, while the integrated runtime provides no public per-frame applied-count metric.

## Existing eligibility census

The independent input scan verified the EXP-0209 clean eligible digest and all 135,377 decoded A records (including no-pressure controls). Their maximum fields are depth 4448, slot 19091, rank 65530 and pool 0. They represent one normal camera/workload fixture and are not mixed observational data. The separate archived EXP-0228 native headers record zero, 31 and 210 pressure tiles. At normal pressure 127,236 candidate records and 126,976 staged words fit the fixed integrated budget. At the archived settled load, 865,158 records and 860,160 staged words fit with headroom of 46 tiles, 183,418 records and 188,416 staged words. These are counters from existing frozen captures, not integrated candidate replays at the settled load. Archived malformed and short-capacity experiments suppressed all commits in that prototype. The integrated candidate's direct native coverage remains the scope stated in EXP-0238, with no real S gate or settled/mixed-frame performance extrapolation.

## Replay

```sh
python bounds.py /path/to/EXP-0228 /path/to/EXP-0209 > bounds-replay.json
cmp bounds.json bounds-replay.json
node host-check.mjs /path/to/EXP-0238/candidate/web > host-replay.json
cmp host-check.json host-replay.json
```

The boundary model and host mocks verify arithmetic, construction and command sequencing, and do not extend the recorded native device coverage.
