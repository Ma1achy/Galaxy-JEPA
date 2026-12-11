# Clean Iteration 15 S1–S6 baseline audit

**Science acceptance and performance are separate.** The accepted science commit is `37d8abbf4a1469e869b31002a9cc1ce6476d3344`. Its preserved S1–S6 report completed but passed **0/6 enforced checkpoints**, failed the aggregate 30 FPS floor, and failed S6 continuity. The archived 634-sample report uses the exact frozen 1920×1080 reference cameras. The camera payload hash recomputes to `3df7b051fb5649b1b356936fc6136b1da1ec37cd87ebad756ac02f2e18bd6aa2`. The report uses the grand-design preset in Mode A, the harness's HST true H-alpha survey preset and presentMode 1.

| Checkpoint | Iteration 15 rAF p50 / p99 / max, ms | Raster / sky pass median, ms |
| --- | ---: | ---: |
| S1 | 9.700 / 33.370 / 34.700 | 3.513 / 8.137 |
| S2 | 51.050 / 116.946 / 117.000 | 30.195 / 15.608 |
| S3 | 73.350 / 162.695 / 166.400 | 54.196 / 13.046 |
| S4 | 74.900 / 233.245 / 234.100 | 62.040 / 7.356 |
| S5 | 91.700 / 276.049 / 276.900 | 73.926 / 12.929 |
| S6 | 16.800 / 192.613 / 200.000 | 5.107 / 13.238 |

Read the exact pass breakdown from `audited-reports.json`. S6 max and p95 relative perceptual jump ratios are 1.2063 and 1.0327 and pass their individual bounds. S6 p95 second-difference flux is **0.23315** vs the **0.12** limit. The frozen harness measures that continuity using a separate offscreen pass and 256×144 linear readbacks of the 90-camera path. The delivered S6 rAF sequence is 1920×1080. Neither this flux calculation nor async latest-completed GPU timestamps are complete per-frame optical and timing attribution.

The final historical headed invocation preserves the exact canonical command shape and the archived JSON. Two earlier headed invocations of the same command yield S1 p50 15.5/17.3 ms and S6 p50 18.25/24.9 ms before the final file's 9.7/16.8 ms. The report carries no Git source hash and precedes the accepted commit timestamp by about five minutes. These results are historical validation and variation evidence, rather than a hash-authenticated clean-build execution. The archived DevTools check reports p50 agreement within 1.9747% at its 36-frame workload. A fresh independent validation can use the accepted harness's DevTools runner on the same browser and camera config without mixing that trace overhead into the benchmark itself.

The Iteration 16 before/packed diagnostics each measure 226 samples and stable seeds measures 362. All fail the complete gates, with different source, shorter stationary sampling and unpaired host conditions. They are not substitutes for this clean accepted baseline. The phase-cache archive is a separate 24-entry diagnostic, not a complete S1–S6 gate. The current shared renderer has changes relative to Iteration 15 even though the camera config, timing-harness source and dependency lockfile are byte-identical.

## Frozen gates and recorded caveats

Use the frozen headline cadence limits p50 ≤16.67 ms, p99 ≤25 ms, max ≤50 ms, zero long frames over 50 ms and zero main-thread long tasks over 50 ms. Hard-floor calculation requires p95 and p99 ≤33.33 ms. Stated per-pass limits remain CPU ≤2.50, cull/sort ≤3.50, raster ≤5.50, volumes ≤2.70 and compose ≤2.47 ms. The stock gate exposes a 22.0 ms p95 target and the five per-pass budgets but does not include them in its primary Boolean expression. The report's `ok:true` means the collector completed. It is not a performance pass, and the test that reads the archive is a report-shape smoke test.

On the display path `renderer.render` returns the most recently asynchronously decoded GPU sample. Near view transitions a sample may be repeated or associated with an earlier completed frame. Retain real window rAF for presented cadence. For a separate per-phase timing diagnosis use the existing offscreen path that writes indexed timestamps and maps after completion. The accepted snapshot reported the Apple Metal-3 timestamp-query and float32-blendable features and one generic HTTP 404 without a resource URL. A fresh run should retain page/resource logs and distinguish a benign absent asset from a renderer failure.

## CPU staging status

`stage.sh` exported exact accepted Git objects into standalone scratch without touching the shared branch or working tree. The staged 87 MiB checkout uses a private copy of the installed dependency tree, verified against the unchanged accepted lockfile with `npm ls --all`. The camera verifier, Node syntax test, 15/15 WGSL checks and TypeScript/Vite build all completed. The Vite build emitted a bundle-size warning only. No browser, GPU or server was started. The current local Chrome app bundle reports 158.0.8127.108. This is independent installation metadata. The stock JSON records adapter vendor, architecture, optional device/description, renderer timestamp-query and float32-blendable flags. It does not record the launched browser version, renderer-device requested limits, or hardware model when the adapter fields are blank. Port 5173 already has a user listener and is deliberately excluded; port 5198 had no listening process at inspection time.

At native size the accepted allocation target is 33,554,432 logical tile pairs ×8 bytes, **256 MiB** capped by actual device buffer/storage-binding limits. The two foreground buffers jointly occupy **63.28 MiB** at 1920×1080. The arena plus foreground figures do not include source buffers, textures, pipeline allocations or Chromium overhead. Hardware limit queries belong to the later authorized page. Never reduce size, dust, optics, detail, camera list or measured sample count for an acceptance run. Use one renderer/browser lane, a fresh Chrome session, warmups and a frontmost unobscured window. Keep other GPU work out of the held measurement and record hardware/browser/version and power context.

## Exact commands for a later headed run

Recreate CPU staging when needed with:

```sh
PYTHON_BIN=/path/to/project/python sh stage.sh /path/to/galaxy-worktree /new/scratch/baseline
```

The present usable checkout is `staged/checkout` inside this packet. In separate terminals, set `BASELINE` to that checkout's absolute path and `RUN_OUT` to a new scratch output directory. Launch only when the native lane is available.

```sh
cd "$BASELINE/web"
node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5198 --strictPort
```

```sh
mkdir "$RUN_OUT"
cd "$BASELINE"
node tools/realism_loop/perf_benchmark.mjs \
  --url http://127.0.0.1:5198/ \
  --frames-per-view 32 --warmup 8 \
  --out "$RUN_OUT/iter15-clean-s1-s6.json" > "$RUN_OUT/benchmark.log" 2>&1
python /path/to/this/packet/audit.py configs/realism_checkpoints_s1_s6.json \
  "$RUN_OUT/iter15-clean-s1-s6.json" > "$RUN_OUT/audit.json"
```

Use a unique output and one invocation. A 300-second job wall guard can preserve a partial or failed acquisition if the window, browser or runtime becomes unavailable. A stopped acquisition is incomplete rather than a valid faster result. Stop only this run's own Vite and Playwright processes; do not terminate the existing port-5173 process or other Chrome sessions. The 634 headline rAF samples are preceded by eight warmups and one anchor per sequence. S6 also exercises separate offscreen pass timing and linear continuity captures. No screenshots, DevTools tracing, or unrelated observers run on the timed baseline. A separate contemporaneous validation can invoke `node tools/realism_loop/validate_perf_monitor_devtools.mjs --url http://127.0.0.1:5198/ --frames 36 --out "$RUN_OUT/devtools-validation.json"` after the baseline browser closes.

Use the offline report for pass/fail. The historical command omitted `--enforce-budgets`: when budgets fail, the stock implementation calls `process.exit(1)` inside the browser `try` before `finally` can run `browser.close()`. With the default path the complete report is written and the private browser closes. Preserve all new results and mark any hard gate miss without automatic retuning or retries.

No new native measurement, shared-source edits or protected inputs.
