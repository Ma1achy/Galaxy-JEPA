# EXP-0250 | Live opt-in 64-/256-lane native tile sort

Status: isolated engineering candidate. No frozen acceptance or source integration.

## Implementation

The candidate is based on clean `730fe7a5385a2e0d111b2be86c6c818622493628`, using the committed wide native tile ABI. The six-file patch enables routing when `?tileSort=cohort` is selected. The comparator, pair loading, depth/slot key and retained cap rules are shared by both entry points. The default entry point receives the stock 256-lane, 4096-word capacity. The optional short cohort specialises the same body to 64 lanes and 128 words, and chooses only allocated cap ≤128. The long cohort retains stock width. The router partitions one 32-byte indirect header plus a tile ID per capacity entry. It clears only the two count words each frame and leaves the fixed y/z groups initialised to one. If initialization or dispatch limits block routing, the renderer uses its independent stock dispatch. Normal bound allocations use a 262,172-byte job buffer at device limit 65,535. Switching cameras or resolution retains the scratch buffer and rebinds only if the native buffer identities change.

The stock default and routed timings retain the existing sort timestamp slot. In the routed path it spans classifier start through large sort end. The count clears occur before that scope and are still part of the enclosing GPU frame span. Candidate init and shaders are absent from the default runtime execution; both builds still bundle the source. Main Vite bundle gzip is 539.19 kB stock and 540.68 kB candidate. Both builds, TypeScript, 16 shader static validations and 63 unit tests pass.

## Exact native checks

Untouched stock, candidate default-off, and two fresh candidate opt-in pages deliver identical first and second 640×640 seed-628 raster hashes. The second read matches the archived EXP-0228 no-pressure hash `acb7464990af1a8b69d5f5bc4a55d5475471c605876bc58b0176167d69ca8401`. The viewport grows 640→896, replaces affected native buffers and rebinds exactly once. It then reuses that state on repeat and contraction. The resize hashes are diagnostic and have distinct histories.

Two actual 1920×1080 live cases complete a same-frame stock A/A, routed sort and restored stock comparison after eight fixed warmups. All four captured passes match in full depth/index bytes over the allocated native prefix, every retained cap, foreground emission and foreground transmittance. Hashes and allocation records are retained for both cases. The H II case has 753,988 allocated entries and 7,717 short tiles out of 8,160. Pillars has 3,515,946 entries and zero short tiles. Neither has underfill or capped overflow in these live frames. EXP-0247 established exact capped overflow and underfill for the earlier isolated native fixture; the current live production candidate does not add a same-frame pressure replay. Diagnostics add copy usage in the test browser, use the original renderer pipelines for raster, and leave no hooks in candidate source. The first diagnostic launch failed because its direct encoder was called before scene setup. The complete successful rerun used the normal model/viewport preparation and kept all exact gates.

## Full-frame diagnostic timing

Each camera has four fresh offscreen pages in stock/cohort/cohort/stock order. Eight warmups precede eight measured frames in each page. The exact active splat counts, scheduled spawns and dynamic primitives agree across the four pages per case. A, B, B, A are the page order and all values below are page medians in ms.

| Camera | Measurement | A stock | B cohort | B cohort | A stock |
| --- | --- | ---: | ---: | ---: | ---: |
| H II | sort | 1.124 | 0.415 | 0.414 | 1.130 |
| H II | whole GPU span | 44.956 | 44.367 | 43.891 | 44.251 |
| H II | paced duration | 45.55 | 45.40 | 45.05 | 44.65 |
| Pillars | sort | 2.753 | 2.764 | 2.763 | 2.757 |
| Pillars | whole GPU span | 139.921 | 139.812 | 139.906 | 144.702 |
| Pillars | raster | 119.026 | 118.076 | 118.561 | 122.461 |

The paired H II sort reductions are 0.710 and 0.715 ms, with 0.589 and 0.360 ms lower whole GPU spans. The corresponding paced changes are −0.15 and +0.40 ms. Dense sort incurs +0.011 and +0.005 ms, and larger whole-span variation is dominated by raster. Neither pose passes the frozen pace budget. Report this as a viable exact optional sorter with scoped GPU stage gain. Keep independent review and broader frozen checks as separate decisions.

## Replay

Apply `candidate.patch` in a clean export at `pin.txt`. The launcher expects private `control/web` and `candidate/web` directories with installed Node dependencies and desktop Chrome. Run `bash run-native.sh` then `bash run-benchmark.sh`; native equality is required before bench start. Use `python3 summarize.py` for independent digest, workload and paired timing checks. Full sample manifests and failed harness logs are included. No large images or protected data.

The exact apply-checked patch and full timing/custody packet are retained in the ignored archive `exp0250-live-cohort-sort/replay.tgz` with SHA-256 `9c6c31eb58dda5b5adec64ee0731c3f0692514e9f429582b4fe3233e1ec7f5e2`. The tracked patch text trims trailing whitespace.
