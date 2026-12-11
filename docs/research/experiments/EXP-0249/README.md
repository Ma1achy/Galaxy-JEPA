# EXP-0249 · Explicit tile-overflow status readback

**Decision** · Isolated CPU-validated production candidate. Native validation and project acceptance remain pending.

## Inputs and replay

Start with Git d5f6334b65f1777ec64f62c3d0b4d8de61731d33. Apply the untouched EXP-0238 candidate patch, then this packet's incremental.patch from the archive root. The first byte-exact patch is retained in the EXP-0238 reproduction archive. The byte-exact incremental patch and replay logs are in the ignored archive `exp0249-overflow-status`. EXP-0243 independently checked the original overflow candidate. This packet changes three TypeScript production files and one test file only. It leaves WGSL, tile data, overflow decisions, sort and fallback untouched.

From web with lockfile dependencies installed, run:

    npm run typecheck
    npm exec vitest run tests/unit/tile-overflow.test.ts
    npm run test:unit

Test logs are in this packet. No GPU, browser, Rosse observations or HOLDOUT were used.

## Interface

The existing renderer mode opt-in remains ?tileOverflow=deterministic. A caller may invoke await window.__galaxyViewer.readTileOverflowStatus() after a render. No polling or diagnostic staging is added to the render loop. Default-off generates no overflow pool, no extra GPU work and an immediate unavailable response. The existing optional 64-byte dispatch buffer gets COPY_SRC capability. Only a read requested after an eligible GPU attempt allocates/copies/maps/destroys a 32-byte staging buffer.

The snapshot contains offset 32's four-word indirect commit command and offset 48's four-word status header from the existing planner and gate. A positive commit group count identifies the global all-or-nothing gate and dispatched tile count. It does not count entry updates or verify image changes independently. A no-pressure response comes from zero status, zero commit groups and zero demand. Planner/viewport rejection and gate failure are distinct. Planner rejection includes invalid native bounds or active slot conditions as well as storage caps. countsClipped indicates a saturated cap-plus-one sentinel, not necessarily the specific reason that caused rejection. Non-clipped demand means demand recorded by the planner, not collected or committed entries. A viewport exceeding 65,536 tile slots is tracked in host state, so a stale GPU header cannot mask that rejection.

## Lifecycle limits

This is a renderer-wide snapshot of the latest encoded overflow attempt, including interactive, linear/detector reads and benchmark frames. All five instrumented command-buffer call sites submit synchronously before their first suspension, so an explicit copy queued immediately afterwards snapshots prior submitted work without a queue-wide wait. The payload has no serial tying it to a specific displayed frame. A synchronous render encode or submit failure is outside that contract. Future asynchronous staging or frame dropping after encoding would require publishing attempt ownership at submit. As with existing readbacks, mapping a request can wait for preceding GPU work and introduce one extra queue submission, so benchmark timings should run without diagnostics. Device loss after a mode was initialized is reported separately by the renderer; an asynchronous copy/map failure produces unavailable.

## Native follow-up

Validate default-off and no-request controls against frozen stock and EXP-0238 bytes. Record exact no-pressure, applied and planner-ineligible results using fixture pressure counters and same-frame queue traces. If forged gate telemetry is required to exercise gate-invalid, do that in separate isolated instrumentation and retain exact controls. Verify browser device/map validation, viewport rejection after a successful native attempt, and that user-script capture and ongoing render cannot accidentally associate the result with another frame. No promotion or performance claim follows from the CPU mock.

Original incremental patch SHA-256 is `31f9c860878fb8acc7b23d3811fff69ffb25ca781d609dae232c1fc023aa0146`. The tracked patch text trims trailing whitespace.
