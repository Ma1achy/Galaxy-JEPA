---
name: profile-gpu
description: Measure Rosse WebGPU latency, pass timing, and memory under comparable workloads and verify rendered output.
metadata:
  version: 1
  revision: 5
---

# Profile WebGPU

Start with [the performance requirements](../../../docs/realism_goal.md#performance-requirements) and [the current evidence](../../../docs/realism_state.md#performance). Inspect the arguments and output schema of [the current benchmark](../../../tools/realism_loop/perf_benchmark.mjs) before running it.

Run automated cameras and fly-throughs without a URL to build and exercise the current renderer worktree, including local web edits. Check the report's `rendererSource` commit, dirty flag and web input digest before using the results. A supplied URL is a separate, caller-supplied renderer and requires independently verified build provenance. Use that override only for deliberate reference or candidate isolation. Never present that path as the current viewer. The interactive preview and a scripted benchmark can use different camera/settings even when they load the same source.

1. Identify the workload and suspected cost center, then pin device, OS, browser, backend, build, viewport, render settings, paths, and warmup. Use the unchanged checkpoint configuration for frozen results and label any exploratory workload with its actual resolution, bands, camera, stage, and scene.
2. Record cold costs where relevant and measure warmed passes and frame times separately. Alternate paired baseline and candidate runs where feasible. Distinguish measured GPU timestamp intervals, browser frame or rAF times, and CPU preparation. Record missing GPU timing as unavailable and report the observed workload conditions.
3. Inspect the dominant passes, memory and buffer capacity, and distributions including tail latency, long tasks and S6 continuity. Attribute the measured change to a specific pass or resource only when the evidence distinguishes the cause.
4. Verify valid frames in the normal render path and apply the matching pixel, flux, native-detail and temporal checks. Record the test path, output equivalence or numerical delta, run-to-run spread, and any workload on which the candidate regresses. Keep single-device results scoped to that device and workload.

For new or modified WGSL, run `npm run validate:wgsl` in `web/` to inspect structure sizes and bindings. Before allocating experiment buffers or capturing frames, run `npm run validate:wgsl -- --native` in the same Chrome environment. Append shader paths to restrict the check to a candidate, including resolved scratch shaders. This check uses Chrome's default WebGPU adapter and checks source modules without dispatching a pipeline. Pass the actual resolved source when the experiment expands imports differently, then continue with the relevant native pipeline and render checks. [WebGPU compilation diagnostics](https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo)

When a square native replay requires identical words, run `python -m tools.realism_loop.verify_native_capture CAPTURE TAG CAPTURE REPEAT_TAG`. For transport experiments, pass `--require-buffer foreground --require-buffer transmission`. The verifier checks hashes, finite Float32 values and exact unsigned words, regenerates pressure from saved native census data and checks declared crop geometry. Pass any additional preregistered tile exclusions with repeated `--exclude-tile` flags. Use the experiment's separate physical window and coverage checks before computing scientific statistics. [Native replay verifier](../../../tools/realism_loop/verify_native_capture.py)
