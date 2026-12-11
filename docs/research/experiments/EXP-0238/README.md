# EXP-0238 | Opt-in packed deterministic tile overflow

Status: isolated validated engineering candidate. The patch is not merged or presented as an accepted realism iteration.

## Implementation

The immutable source is d5f6334b65f1777ec64f62c3d0b4d8de61731d33. The candidate adds an explicit URL opt-in, `?tileOverflow=deterministic`, private resource ownership, and an optional timestamp subpass. Untouched stock and candidate were independently exported from the same commit. The production candidate carries none of the EXP-0209/0228 diagnostic GPU copies or renderer hooks.

The stock and packed paths now share the same oriented conic walk, PCG rank and integer thinning rule. Separate route functions still bind only their entry point’s buffers. After stock scatter, a bounded planner and forward collector stage 8-byte records. The selected members are independently checked before a global all-or-none destination write. Native depth sort and raster then run normally. Absence of pressure leaves zero private collection, selection and writes. Opt-out never allocates candidate buffers or compiles candidate pipelines. Opt-in device capability failure stops before this allocation. The persistent scratch ceiling is 12,860,496 bytes including uniforms, with capacities for 256 overflow tiles, 1,048,576 eligible records and staged words each, and a 65,536-tile screen map. When admitted work exceeds those caps, stock native lists remain authoritative for the whole frame. Shader binding resources rebind only when referenced native buffer identities change. Explicit max binding and local shared memory limits bound optional compilation. The planner also verifies that each native slice stays within its existing allocation and that active slots fit the 19-bit packed identity. Matching the allocated frame's actual eligible count is required for staged writeback.

## Exact checks

- TypeScript, 24-file WGSL structural validation, and 63 unit tests passed, including two precise host dispatch/capability and rebinding tests. Both Vite production builds passed. The browser still downloads the bundled candidate modules when the option is disabled. The main chunk grows from 539.19 to 546.23 kB gzip by the Vite build report. Chrome compiled and dispatched the actual WGSL.
- The five fresh 640 × 640 pages produced the archived zero-pressure planar RGB SHA-256 `acb7464990af1a8b69d5f5bc4a55d5475471c605876bc58b0176167d69ca8401`. Pages were untouched stock, candidate default-off, candidate with a synthetic storage-binding capability cap, and two independently started opted-in pages. The capacity fallback exercised a reported-adapter-limit guard on the same physical adapter, not a second device. All first raster hashes agreed as well. Both pressure captures matched all three EXP-0228 normal-pressure byte hashes, including composed RGBA `e9fc00f9284b23b32af84aa0c6a5d5c945f803487f07520b5cbeb9dba25dfc2f`.
- Opt-in live growth from 640 × 640 to 896 × 896 replaced affected tile bindings once. The expanded repeat and contraction reused those new bindings. Each rendered without native validation errors. The grow/shrink images have changed warm histories; their identities are recorded and are not a visual equivalence claim. Refresh used a separate newly opened page with the same starting configuration.
- Eight actual compiled candidate shader fixtures used archived and reversed eligible records and two mixed-pool controls. Both mixed quota pairs were 3469/627 and 1350/450. Failure rows for malformed rank, duplicate selected slot, missing cursor and reserved packed bits committed zero lists and left all native fixture bytes intact. The standalone runner supplies frozen eligible rows instead of dispatching stock cull. Production overlap collection is exercised separately by the exact pressure frame.

## Bounded performance witness

Four fresh candidate pages ran equivalent opt-off, opt-in, opt-in and opt-off 640 × 640 scripted offscreen sequences. Each page ran 8 warmups and 10 measured frames. The four measured sequences matched active splat counts from 11,868 to 22,783, 384 scheduled spawns per frame, and zero dynamic primitives. This camera is fixed. It does not cover the settled EXP-0228 workload, a full interactive S gate or broader browser/device behavior.

| Page | Mode | Median GPU span, ms | Median tile overflow stage, ms | Renderer ready mark, ms |
| --- | --- | ---: | ---: | ---: |
| A | Off | 100.46 | absent | 95.7 |
| B | On | 95.01 | 0.272 | 201.8 |
| B | On | 98.66 | 0.277 | 185.1 |
| A | Off | 97.63 | absent | 68.6 |

The renderer ready mark is page-clock time from navigation to renderer assignment and includes loads/boot stages. It does not isolate pipeline startup. The measured optional GPU span is planner through commit; buffer clears precede its start. An encoded pass and timestamp slot mean a repair attempt, including no-pressure and whole-frame device-capacity fallback; neither demonstrates that any tile was committed. The GPU decision is private and creates no app-readable success, budget-fallback or initialization-fallback status. The unsupported-capability experiment observed the private helper state under its harness. Scoped initialization errors produce a developer-console warning. An unscoped normal renderer stays on its stock lists if the candidate is unavailable. Isolated stages are small relative to raster on this fixture. The observed cross-page GPU spans are insufficient to establish an end-to-end performance improvement. An initial benchmark attempt timed out because paused animation also paused default Playwright readiness polling. Interval polling fixed the harness and the bootstrap failure is archived.

## Remaining validation

Independent review of the actual patch, initialization failures, fixed budget coverage under variations in scene, overlap and viewport, dedicated compiled short-capacity production renderer tests, and eventual frozen scientific/engineering acceptance are pending. The upstream EXP-0228 scratch short-capacity and settled controls remain evidence for design, with the production execution scope listed here. No protected data or shared working changes.

## Reproduction

Apply candidate.patch under the pinned tree in a private clone. The relative paths assume duplicate clean control/web and candidate/web trees with Node dependencies linked. Native commands are bash run-native.sh and bash run-benchmark.sh. The optional mixed fixture runner is generated by python3 stage-mixed.py PATH_TO_EXP0228 and executed from mixed with bash run-isolated.sh PATH_TO_CANDIDATE_WEB. Linked fixture assets stay in the earlier measured experiment. python3 summarize.py asserts archived input shapes, recorded output parity, exact browser status and comparable benchmark workloads.

The tracked patch trims trailing whitespace from the archived patch text and passes `git apply --check` against the pinned control. The byte-exact patch and complete reproducibility packet are in the ignored archive `exp0238-production-overflow/replay.tgz` with SHA-256 `5d9dba10196fa7a09a331192749ef20d28b6aa2dd214c2194273902bb7ba88d3`.
