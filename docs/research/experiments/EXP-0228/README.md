# EXP-0228 | Native sparse overflow selection with wide and packed records

Status: DEV diagnostic. The prototype remains isolated.

## Question and scope

Can the EXP-0222 forward collector use EXP-0226’s 8-byte eligible record in place of its 20-byte reference while preserving clean allocation quotas, deterministic depth/slot order, and whole-frame restoration? Can a bad target suppress every native write?

The tracked web tree at dc77c652 and e35b73db is identical. EXP-0209’s private renderer readback/copy patch was reused on that tree. The added scratch probe is after actual stock scatter and before stock depth sort. Chromium WebGPU used native Apple Metal-3. The fixed DEV case is seed 628, spiral, 640 × 640, orbit zoom 6, custom bands and Mode A. Each arm uses a fresh renderer page. No HOLDOUT access or production edits.

## Method and exact results

The planner reads live caps, counts, offsets and cursors and marks post-thinning overflow with cursor greater than cap. The collector reuses stock overlaps and integer thinning logic. It records only flagged overlaps. Native writes start disabled. The selector ranks staged records using stock per-pool quotas and the clean PCG16/slot key. Qualification requires valid generated identities, exact expected cursors, uniqueness of selected slots, and valid native destination ranges. One failed validator zeroes the commit command for every tile. The actual native renderer depth sort restores canonical ordering after commit.

The 16 isolated fixture rows pass. They cover 31 archived real pressure tiles, reversed captured order, two manufactured mixed-pool pressure tiles, reversed mixed order, malformed rank, duplicate selected slot, missing count and separate wide identity/packed reserved-bit failures. The two mixed-pool quota pairs were 3469/627 and 1350/450. Positive fixtures use host depth/slot sorting on exactly the target ranges because the standalone selector runner does not call native sort. Stage parity and independent oracle checks are exact. Failed rows preserve complete stock bytes and show 0 destination commits. The initial Node OOM was assertion rendering of large differing staged versus depth-sorted arrays. The bounded byte diagnostic revealed that ordering distinction. The initial integrated launch caught a host descriptor-field offset bug. Both failed logs are retained.

All nine native cases pass. Normal and settled accepted target memberships match exactly across layouts and the native foreground, transmittance and composed RGBA agree byte for byte. The 31 normal target digests and all three accepted stage digests also match EXP-0209's archived GPU witness. Target pressure is 0, 31 or 210 as preregistered. Occupied native values outside owned lists and every output word outside owned screen tiles match each case's own stock preimage. Malformed rank alongside ready peers and one-record-short allocation change zero output words in all three stages and commit zero lists. Native restoration reproduces full original used-buffer bytes and all three stock outputs on every row. The two settled raw used-buffer prefix hashes differ across fresh pages. This prefix includes unoccupied capacity and does not isolate all retained cross-page values. The position and cause of those raw differences were unclassified. No-overflow execution still runs the planner scan, gate and zero-work indirect passes. It does not collect, select or commit any records.

| Overflow tiles | Eligible records | Retained target entries | Wide scratch, bytes | Packed scratch, bytes |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 6,464 | 6,464 |
| 31 | 127,236 | 126,976 | 3,060,948 | 1,534,116 |
| 210 | 865,158 | 860,160 | 20,762,864 | 10,380,968 |

Logical scratch includes pressure map, descriptors, cursors, telemetry, validation flags and indirect commands. It excludes readback/preimages, minimum nonzero resource allocation, uniforms and headroom. Packed saved 1,526,832 and 10,381,896 record bytes respectively.

## GPU timestamps

After exact per-arm native parity and restoration, replayed the verified live snapshot. Each arm has 3 warmup pairs and 12 measured pairs, alternating stock sort+raster first or isolated overflow stages first. Original native ranges were reinstalled before each trial outside the timed scope. The first marker starts at the planner and the last is after commit. Clearing scratch, original cull/scatter, stock raster/composite, JavaScript work and steady-frame scheduling are excluded from this stage number. The stock marker spans actual stock tile sort through raster. Each timed run verifies exact native and full image restoration again. Fresh pages separate the wide and packed layouts, so the record does not isolate layout effects from page-level GPU scheduling.

| Overflow tiles | Wide stage median, ms | Packed stage median, ms | Stock sort+raster median in wide page, ms | In packed page, ms |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.02773 | 0.02621 | 85.36 | 82.39 |
| 31 | 0.54530 | 0.52478 | 127.15 | 133.15 |
| 210 | 1.61581 | 1.37602 | 176.24 | 172.02 |

These are fixed-snapshot GPU command durations and do not establish end-to-end performance, frozen gate results, cross-device validity or promotion. The prototype uses exact fixture capacities. Device and changing-workload capacity policy, broader ABI testing, reviewer isolation and production test suites remain open.

## Replay

Use the clean web tree at the pinned source, apply the archived EXP-0209 readback/copy diff, then the local hook diff, and place it under control/web with playable Node dependencies. Use bash run-frame.sh for the whole native matrix, and TIMING=1 RUN_MATCH=-valid bash run-frame.sh for scoped timing. Chrome, Playwright, localhost, and real WebGPU are required. The original cases, run statuses and immutable SHA-256 are persisted in the manifests. The native manifest stores full stage and list digests and all pressure tile digests. Isolated selected binary outputs are included. Per-frame raw native arrays were not retained.

Generate fixtures with python3 fixtures.py PATH_TO_EXP0209 and feed the resulting JSON to fixtures.json. The input generator first checks the raw archived data hashes. Run bash run-isolated.sh PATH_TO_CLEAN_WEB to replay compiled WebGPU selection. Generate the native plan with python3 freeze-frame.py PATH_TO_EXP0206 and feed results to native-plan.json. Run python3 audit.py PATH_TO_EXP0209 for archived pressure comparison and logical scratch totals. Use python3 summarize-timing.py for paired replay evaluation.

Local reproduction packet `datasets/splat_realism_bench/iteration16_takeover/exp0228-packed-overflow-native/replay.tgz` has SHA-256 `8ea5a3aee61b3e72de981f2d03fb16b98e7c7252bdc9c52dd11c29f1ba03d0d5`.
