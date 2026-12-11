# EXP-0130 · Orbit timing attribution

DEV stock-only diagnostic at clean Rosse commit `8142fd0`. The targeted harness reproduces the orbit portion of the browser timing assertion with the same preset, seed 628, desktop_96k, 1440×900, HST Heritage plus H-alpha display settings, 24 moving-camera samples and three warmups. It does not repeat the surrounding viewer screenshot suite. Both independent browser contexts pinned identical complete parameters, observation flags and camera state and ended every direct sequence at the archived 33,531 active primitives.

The existing test directly issues the 24 canvas renders in one browser turn and then waits on the GPU queue. It does not pace these renders through requestAnimationFrame and bypasses the normal UI two-frame backpressure guard. In this experiment an additional direct run holds ambient RAF callbacks, an existing offscreen renderer API uses hardware timestamps with up to two frames in flight, and the existing scripted RAF path measures compositor callback cadence.

| Measurement | Replay A | Replay B |
| --- | ---: | ---: |
| Direct canvas mean including queue fence | 25.13 ms | 25.23 ms |
| Direct canvas mean with ambient RAF held | 24.29 ms | 23.97 ms |
| Direct CPU submit mean with ambient RAF held | 0.46 ms | 0.43 ms |
| Offscreen queue-paced p50 | 24.30 ms | 24.10 ms |
| Offscreen hardware GPU span p50 | 24.01 ms | 23.82 ms |
| Scripted RAF p50 / p95 | 16.70 / 33.39 ms | 16.70 / 33.40 ms |
| Scripted RAF mean | 21.53 ms | 20.83 ms |

Regular direct windows each recorded one ambient app render. The held windows recorded zero. The first regular direct span in replay B initially scheduled slightly fewer active primitives, consistent with asynchronous preparation, while every held and offscreen run sampled the same active count range. Neither direct schedule satisfies the original <16.67 ms gate. Removing ambient cadence still leaves a GPU span near 24 ms and little CPU issue time, isolating GPU execution as the binding cost for this workload. The scripted RAF median alone conceals dropped display intervals.

Offscreen median subpass durations were approximately 10.1–10.3 ms raster tiles, 10.12–10.15 ms sky composition, and 2.51 ms scatter. Measured command intervals overlap. Bilateral timing was particularly schedule-sensitive, around 7.4 ms offscreen versus approximately 0.3 ms in the final collected RAF samples. Subpass durations alone cannot establish which stage controls global GPU span or predict additive saving. Isolated timed ablations are the next discriminator.

Run `bash run-orbit-audit.sh 5325` against a stock Vite build at the pinned source, with installed dependencies and local Chrome WebGPU. The `web` link in the scratch tree points at that stock build. `orbit-audit.json` contains all recorded frame-level CPU, hardware and RAF timing, along with the exact observer configuration. No stock files or acceptance thresholds were changed and no HOLDOUT data were read.
