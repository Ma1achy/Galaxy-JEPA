# EXP-0286 — source-aligned gas snapshot neighborhoods

Decision: reject the prior scheduler as a performance promotion in these source-aligned fixtures. Exact replay carries over from EXP-0282. The predeclared 5% mixed/medium performance threshold does not. The scalar fallback avoids a penalty in the crowded fixture without removing its budget failure.

## Capture and custody

The private esbuild wrapper reads the exact inherited merger source with SHA-256 682b9a8314d2520431de5b79a3c3d77ae507f556773c8dd3c5d690fe6c5d5267. Observed Git HEAD was fac39383fb7dcb5afdacfbcb357fc657c9c5cfeb. The instrumentation reads original Float32 positions and velocities immediately after the inherited gas pass at the first even step at or after first pericentre. It preserves the inherited production force and neighbor cap while capturing. The independently built uninstrumented production export agrees with all published evaluation-state hashes. The raw captures also repeat byte-for-byte.

| Fixture | Seed | Capture step | Full gas population | Selected | Initial geometric overlaps | Initial certified axis separations |
|---|---:|---:|---:|---:|---:|---:|
| Antennae medium | 1066 | 156 | 800 | 32 | 292 / 496 | 109 / 496 |
| Antennae crowded | 1709 | 156 | 800 | 48 | 1,128 / 1,128 | 0 / 1,128 |
| Mice medium | 1097 | 158 | 800 | 32 | 384 / 496 | 73 / 496 |

Three seed-qualified gas populations have disjoint stable namespaces. The fixed nearest-neighborhood rules select an original ordinal set and preserve each position, velocity, host, model gas mass weight and reported inherited density/shock. No mass scaling or dynamics tuning follows selection. The Antennae q is .96 and Mice q .92. The crowded selection radius is .03804, and max pair separation .06675 relative to cutoff .22. The medium selection radii are .21849 and .19741. No external observations or protected data enter the captures.

## Scheduling comparison

The controlled contact-only replay starts from these inputs. Gravity, pressure, original surrounding gas neighbors and orbital forces are absent. It is neither a replay of the subsequent production trajectory nor an evaluation of adding physical interactions. Both arms use the same isolated EXP-0282 dynamics with .007 time, .01 path, .112 horizon and equal scalar-slot cap.

All 36 combinations of fixture, original/reverse/interleaved ordinal order, frame and cap matched exact dynamic state and ordered impulses. The main 450,000 cap completes all 12 medium cases. Both arms stop identically in all six crowded cases at t=.012630–.013334, well short of .112. All 18 deliberate 5,000-cap witnesses truncate identically. No capped trace is claimed successful. Max absolute energy, linear momentum and angular momentum ledger residues in the replay are 2.42e-13, 1.01e-13 and 8.59e-14, respectively.

At the upper cap in the untransformed medium suites, separation certificates skip 82,300 of 398,784 root solves (20.6%) and 371,051 of 1,595,136 live checks (23.3%). The crowded case skips none. Across its three untransformed paths it performs 1,678,464 unsuccessful certificate computations with no cache reuse. Output work and physically ordered impulses stay identical to scalar for each corresponding order.

## CPU timing

Node 22.14.0 on arm64 macOS 27.0.1 (26A434). Each recorded warm timing pair reruns every fixture/order four times. Seven pairs alternate order. These are elapsed times for the isolated private contact scheduler. The dense timings cover matched partial execution.

| Suite | Median paired improvement | Paired range |
|---|---:|---:|
| Medium complete, certificates always on | +2.83% | +0.98% to +5.65% |
| Crowded partial, certificates always on | -7.78% | -9.78% to +4.76% |
| Crowded partial, explicit scalar fallback | -0.22% | -2.00% to +3.77% |

The crowded fallback uses the original scalar path by the predeclared fixture classification. It demonstrates dispatch overhead at the same partial trajectory. It is not an automated density classifier or proof that the crowded group can meet the work cap. The meaningful root/force check reduction on medium snapshots does not translate to the preregistered wall gain. No new acceptance or runtime generalization is inferred.

## Reproduce

From the unpacked directory, `node run.mjs > replay.json` runs the exactness and paired timing comparisons using the supplied capture. `node run.mjs --evidence-only > replay-evidence.json` repeats only deterministic evidence. This evidence replay preserves the scientific and operation-count reports from the timed run. Regenerate the raw capture with `node capture.mjs /path/to/rosse-worktree > capture-replay.json`. The pinned source SHA and independently checked unaffected production publisher are verified. The packaging does not require access to any external observational data or original session. Bootstrap initially needed the same explicitly scoped scratch-wrapper import context as EXP-0282. No shared edits or GPU occurred.

The original source and data packet is stored under the ignored Iteration 16 evidence directory at `EXP-0286/rosse-exp0286-portable.tgz`. SHA-256 `74b96c0c71ef40c790cb461fe72a06213ebe7ffac571042888837f3d026cf9b5`. Check its unpacked contents against `SHA256SUMS`.
