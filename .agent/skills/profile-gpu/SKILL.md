---
name: profile-gpu
description: Measure Rosse WebGPU latency, pass timing, and memory under comparable workloads and verify rendered output.
metadata:
  version: 1
  revision: 3
---

# Profile WebGPU

Start with [the performance requirements](../../../docs/realism_goal.md#performance-requirements) and [the current evidence](../../../docs/realism_state.md#performance). Inspect the arguments and output schema of [the current benchmark](../../../tools/realism_loop/perf_benchmark.mjs) before running it.

1. Identify the workload and suspected cost center, then pin device, OS, browser, backend, build, viewport, render settings, paths, and warmup. Use the unchanged checkpoint configuration for frozen results and label any exploratory workload with its actual resolution, bands, camera, stage, and scene.
2. Record cold costs where relevant and measure warmed passes and frame times separately. Alternate paired baseline and candidate runs where feasible. Distinguish measured GPU timestamp intervals, browser frame or rAF times, and CPU preparation. Record missing GPU timing as unavailable and report the observed workload conditions.
3. Inspect the dominant passes, memory and buffer capacity, and distributions including tail latency, long tasks and S6 continuity. Attribute the measured change to a specific pass or resource only when the evidence distinguishes the cause.
4. Verify valid frames in the normal render path and apply the matching pixel, flux, native-detail and temporal checks. Record the test path, output equivalence or numerical delta, run-to-run spread, and any workload on which the candidate regresses. Keep single-device results scoped to that device and workload.

For new or modified WGSL, run `npm run validate:wgsl` in `web/` to inspect structure sizes and bindings. Before allocating experiment buffers or capturing frames, run `npm run validate:wgsl -- --native` in the same Chrome environment. Append shader paths to restrict the check to a candidate, including resolved scratch shaders. This check uses Chrome's default WebGPU adapter and checks source modules without dispatching a pipeline. Pass the actual resolved source when the experiment expands imports differently, then continue with the relevant native pipeline and render checks. [WebGPU compilation diagnostics](https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo)

When a native replay requires identical words, compare bytes or unsigned 32-bit views of Float32 captures. Derive tile-pressure exclusions from the checksummed native census and verify them against the recorded pressure lists. Apply the preregistered union before computing statistics. [Native word and census replay](../../../docs/research/experiments/EXP-0296/verify-native-words.py)
