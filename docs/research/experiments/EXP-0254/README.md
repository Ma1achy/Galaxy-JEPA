# EXP-0254 | Native tile-overflow status replay

Status: native validation of the EXP-0249 snapshot interface on the scoped DEV pathway. The renderer is unchanged outside a private experimental tree.

## Independent replay

Clean `d5f6334b65f1777ec64f62c3d0b4d8de61731d33` was exported twice. The candidate export independently checked and applied EXP-0238 (SHA-256 beginning 00a3980a) and EXP-0249 (31f9c860), in that order. Both patch inputs and their full hashes are included. The untouched stock tree used no candidate source. The five browser rows run in fresh paused-animation pages on native Chrome WebGPU. TypeScript and all 81 unit tests passed. A separate verifier rechecks the preserved status evidence and digests.

## Native observations

Untouched stock, default-off and all opted-in pages match the archived 640×640 no-pressure raster `acb7464990af1a8b69d5f5bc4a55d5475471c605876bc58b0176167d69ca8401`. Opt-in no-request and opt-in requested also match the archived 31-pressure linear scene `4c3e41a1d96027df70e4cb3e99b4ce1a45a4b4cab9c8beaa2d7afd8304ad768b`. Untouched stock, candidate disabled and candidate no-request submit zero diagnostic status copies. The disabled page's explicit requests return disabled. The enabled cold request returns not-rendered without a GPU status copy.

Three consecutive frames and status-copy submissions are traced in alternating frame/copy order, without waiting for earlier maps. Status requests were awaited from newest to oldest. Each copy is a 32-byte snapshot at byte 32 of the actual private GPU dispatch store. The three results were no-pressure, applied to one tile with 4,098 eligible records and 4,096 staged words, and applied to 31 tiles with 127,236 and 126,976. Independent same-frame cap/cursor readback reproduces every demand value. The app API reports the latest submitted attempt at request time and has no packaged per-display-frame identifier. This deliberately paused scripted workload exercises submitted frames, not frame dropping or interactive scheduling.

## Scoped fallback controls

- Planner ineligible used a deliberately constrained native destination range in the existing planner limits uniform. The allocated candidate record/staged capacities stayed identical. The native planner returned ineligible without count clipping, and actual same-frame metadata agrees with 107 pressure tiles, 440,545 eligible records and 438,272 staged words. This is a controlled legal bounds case, not an observed spontaneous rejection.
- The initial harness instead changed the private logical record cap from the allocated capacity to one and expected countsClipped to follow that alteration. The decoder compares against fixed actual resource capacities, so that deliberate mismatched test did not establish the intended contract. The failure log is retained. Only the final planned-destination bounds case is reported as successful native planner-ineligible coverage. A native production cap-plus-one saturation fixture was not run.
- Immediately following an actual GPU attempt, the host oversized tile-count probe called the same class encoder at 65,537 screen tiles. It returned viewport ineligible and emitted no status-copy command. This does not claim to render a viewport that large.
- After a normal three-frame warmup, the fault fixture flipped one collected rank before the actual native selector by inserting a single compute pass only in the harness. It did not modify status words. The genuine native selector and global gate produced gate-invalid with 31 pressure tiles, 127,236 eligible records and 126,976 staged words. This is explicitly injected validity fault evidence. No natural gate fault was observed. The fault-frame hash is archived for custody; separate overflow frames may differ in stock retained ordering, so there is no independently matched full-render fallback equivalence claim here.

No metric timing, visual finding or protected data enters the test. Surgical native acceptance evidence is distinct from renderer integration, device-loss testing and larger protected/frozen evaluation.

## Commands

Apply both patches in a new copy of the pin under `candidate/web` while keeping an untouched copy under `control/web`. Supply the same lockfile dependencies and native desktop Chrome. Run `bash run.sh` and then `python3 summarize.py`. The package contains the original command trace, per-frame cap/cursor and image hashes, unit logs, fixture plan, and a first failure capture.

The exact candidate patches, failure witness and all native replay inputs are retained in the ignored archive `exp0254-native-overflow-status/replay.tgz` with SHA-256 `a4caa80027539331ae3a9fe22159c473d454699117f9174c65751873bad0aa62`.
