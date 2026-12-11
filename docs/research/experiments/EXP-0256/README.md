# EXP-0256 — ordered gas-neighbour AABB skip

Decision: reject this candidate on the measured CPU workloads. This branch passed the exactness checks.

The complete reference admits every pair admitted by the existing geometric and boundary rules, in the existing coarse cell and descending particle order. Both branches use the same physical calculations and observable timeline. The production 18-record guard is bypassed in both private arms. Adding interactions relative to stock changes gas physics and needs its own scientific acceptance, independently of this schedule comparison.

The candidate partitions eligible linked chains into consecutive blocks of eight. It records the exact coordinate bounds of each block. A rigorous lower bound to a query's nearest possible record permits a whole-block jump when it exceeds the original squared radius plus a numerical margin. Construction never reorders the old chain. The region and within-cell order are unchanged for all survivors. The four-point spread preflight abstains on short or low-spread chains. It admitted 3.99–4.97% of the observed occupied cell-step events. The two private per-step variants differ by coarse occupancy collection, bounded box construction and pruning. The step timer includes all three. The candidate uses 57 bytes per gas record, or 45,600 bytes at 800 records, plus 48 bytes of numeric preflight scratch and runtime object overhead. Dense abstention avoids constructing boxes for those chains.

## Correctness

| Fixture | Steps | Accepted ordered pairs | Exact independent controls | Complete distance candidates | AABB distance candidates | Reduction |
|---|---:|---:|---:|---:|---:|---:|
| Antennae 628 | 263 | 8,841,886 | 4 | 31,016,568 | 25,889,047 | 16.53% |
| Antennae 101 | 263 | 8,941,456 | 4 | 27,873,231 | 23,703,139 | 14.96% |
| Mice 628 | 243 | 6,703,257 | 4 | 25,536,930 | 20,881,036 | 18.23% |
| Minor 628 | 199 | 8,443,334 | 4 | 28,811,341 | 24,827,385 | 13.83% |

All SHA-256 per-step payloads reproduced in fresh module contexts and across branches. Each digest hashes the ordered pair ID stream and raw current position, velocity, gas density and gas shock arrays. Each exact independent control reconstructs the order from global all-pair distance screening and a separate cell rank sort. The first evaluation constructs the trajectory. The subsequent mTime 10 and 24 observations reuse its existing production cache and still require complete output state SHA agreement with EXP-0255. All six timed pairs also verify matching payloads. Jumped-record counts can include indices that already fail the source ordering predicate. The direct candidate inspection reduction is the appropriate measure.

## CPU measurement

Node 22.14.0 on arm64 macOS 27.0.1 (26A434). Six alternating branch order pairs used warm modules, cold simulation seeds and mTime 24. Candidate median paired measured step segment was 3.75% slower. Candidate median paired end-to-end wall time was 2.19% slower. The stage was slower in five pairs, including one 40.5% slowdown, and faster in one pair. A timed segment begins after the shared cell-head clearing operation and includes the ensuing shared bin population, candidate-only occupancy and AABB work, and traversal. The end-to-end wall time includes simulation and the final observation payload. This is one CPU workload screen with small sample size. It does not estimate production frame timing or general hardware behavior.

## Reproduce

From an unpacked copy, run:

    node /path/to/run.mjs /path/to/rosse-worktree /path/to/prior-exp0255-report.json > rerun.json

The script requires the checked merger source SHA and uses the checkout's esbuild. The source was inherited at the time of experimentation. Baseline Git HEAD was 7bed9e743df6f4c6e7f61dae931a2b72ba5f019f. Generated bundles and entry files are rebuilt locally. Use the locked versions in the checkout and avoid comparing absolute CPU timings across environments. `report.json` contains the full stage and timing evidence. The embedded EXP-0255 record pins final payloads. The private comparator has no new observation inputs, GPU, or production changes. One initial run stopped because the witness incorrectly required collision phases on cached mTime observations. The replay explicitly verifies that the first run integrates the trajectory and cache hits supply later payloads.
