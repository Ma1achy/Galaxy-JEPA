---
name: profile-gpu
description: Measure WebGPU frame and pass timings of the current tree with perf_benchmark.mjs and compare a change against its baseline.
metadata:
  version: 6
---

# Profile the GPU

1. Take the GPU lock first: `mkdir datasets/splat_realism_bench/.gpu.lock`. If it already exists, another agent holds the GPU, so wait and retry. Remove it with `rmdir` when you are done. A lock untouched for more than 30 minutes is stale and may be removed. `loop.py` uses the same lock.
2. Run `node tools/realism_loop/perf_benchmark.mjs --out <report.json> [--frames-per-view 32] [--enforce-budgets]`. Pass no URL, so it builds and measures the current worktree. Check `rendererSource` (commit, `webDirty`, `webInputSha256`) in the report before trusting it.
3. Baseline and candidate run on the same machine, back to back, and alternate if the difference is small. Report warm frame times and per-pass GPU timestamps separately from CPU submit time. Chrome quantises timestamps to 100 µs unless a developer flag is set.
4. Name the dominant pass and the change in ms. Attribute a speed-up to a pass only if that pass's own timing moved.
5. A faster frame must still be the same picture. Render the loop batch before and after (`loop.py render` + `score`) and check `compare` shows no regression.
6. New or changed WGSL: `npm --prefix web run validate:wgsl`, and add `-- --native` to compile in Chrome's adapter.

Budgets and the S1-S6 cameras live in `configs/realism_checkpoints_s1_s6.json`. Today 0/6 budgets are met at 1080p. Put the numbers in the commit message; no separate report.
