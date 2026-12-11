# EXP-0318 · Fresh accepted-source S1–S6 performance baseline

**Decision.** The benchmark completed and passed zero of six full performance budgets. S1 passed the 30 FPS hard-floor checks. S2–S6 failed them. The S6 continuity gate also failed. The accepted scientific baseline is unchanged.

The single headed run used a clean Git export of accepted Iteration 15 `37d8abbf4a1469e869b31002a9cc1ce6476d3344`. It held 1920×1080, the hashed frozen camera configuration, canonical grand-design preset, default HST Hα preset and stock Mode A benchmark workflow. The output accounts for 634 measured rAF samples across all six checkpoints with the original warmup. This run deliberately used the accepted renderer for reproducibility. It did not switch the current development viewer.

| Scale | rAF p50 / p95 / p99 / max (ms) | Frames >50 ms | Active splats p50 | GPU span p50 (ms) | Raster / volume / compose p50 (ms) |
| --- | --- | ---: | ---: | ---: | --- |
| S1 | 8.40 / 25.10 / 26.18 / 33.30 | 0 | 33,107 | 13.40 | 3.57 / 0.86 / 8.38 |
| S2 | 58.40 / 127.18 / 143.57 / 150.10 | 96 | 34,241 | 63.33 | 37.28 / 3.22 / 17.04 |
| S3 | 74.90 / 150.20 / 158.31 / 158.40 | 80 | 35,046 | 76.72 | 55.57 / 2.86 / 13.13 |
| S4 | 83.45 / 243.93 / 291.19 / 304.20 | 59 | 35,337 | 96.45 | 65.51 / 2.44 / 7.59 |
| S5 | 99.70 / 249.35 / 323.14 / 435.10 | 105 | 34,440 | 133.35 | 74.05 / 3.04 / 13.76 |
| S6 | 16.70 / 117.52 / 179.02 / 208.30 | 26 | 33,430 | 23.21 | 7.25 / 0.99 / 8.28 |

Raster dominates S2–S5 measured GPU work. Compose exceeds its pass budget in every scale. S6 movement has near-target median cadence and a 179.02 ms p99. Its separate offscreen 256×144 linear continuity replay measures p95 second-difference flux ratio 0.23417 against the frozen 0.12 limit. Perceptual jump-ratio checks pass in the same report. The raster stage includes transport and does not separate it from rasterisation at this instrumentation level. Compose includes sky and optics rather than independently measuring instrument processing.

The collector reported Apple Metal-3 through a secondary high-performance adapter query and native GPU timestamps. The installed Chrome bundle reports 158.0.8127.108. The benchmark does not independently identify its Chromium process version or the actual renderer device name. It did not directly measure total memory, input-to-displayed-frame latency or dynamic-refinement completion latency. A single console resource 404 lacks a URL. CPU and GPU timing subfields are available, with async timestamp and viewport-transition limitations documented in [the historical comparison and replay](HISTORICAL_AND_REPLAY.md).

Replay against the same [camera definition](../../../../configs/realism_checkpoints_s1_s6.json) and clean source using the recorded command and offline scorer. See the [complete collector report](iter15-clean-s1-s6.json), [offline budget audit](audit.json) and [local host context](environment.txt). Output `ok` denotes collection success. Prioritise raster admitted work and compose cost as independent optimisation tracks while retaining the frozen S5 detail and S6 continuity checks.
