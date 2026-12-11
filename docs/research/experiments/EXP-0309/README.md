# EXP-0309 · Temporal loss of gas-linked dust placement in wet seed 2207

**Decision: Bounded synthetic source result.** The early wet phases retain strong locking to the original dust donor annuli. The treatment still moves many centres at the first two nonzero saved solver steps. Motion fluctuates at intervening samples, becomes persistently small by saved step 56, and becomes identically inert at all observed saved steps from 112 onward. The interval between saved samples and other wet systems remain untested.

## Custody and replay

Use the exact archived source pins and synthetic states from EXP-0283 and EXP-0301. Independent Node trajectory witnesses built from the two source trees produce identical full stored position, tangent, shock, density, core and metadata digests for seed 2207 and dry seed 6166. The t0/t10/t24 raw gas IDs and progenitor IDs, positions and cores match EXP-0283. The untouched EXP-0301 dust observer, camera, compact vectors, endpoint placement and original host-plane analysis reproduce exactly at each archived endpoint using Node 22.14.0 and NumPy 1.26.4. All treatment pairs preserve non-position words, residuals, non-gas-fed positions, physical state, and existing luminosity and infrared proxy ledgers. Per-sample gas-dust source/donor assignments match between treatment arms. They can change across times.

The study uses all 88 saved wet steps from 0 through 487 and eight dry steps through 446. Wet samples are 4 integration steps apart through chosen step 208, then 8 apart before the last gap. Solver steps are the reporting axis. The selected UI time is its inverse clock coordinate, for example step 4 is around 0.1923 and step 8 around 0.3846. These numbers have no claimed physical time calibration. Every dry control is empty and exact off/on throughout.

Nine wet stored steps lack a Float64 UI time that maps to the exact integer step. Candidate UI doubles on both sides are admissible only if they reproduce the stored packed-format gas positions, shock and density exactly, and cores within the preregistered roundoff bound. The largest accepted solver-step residual is 5.6844e−14, with max core residual 1.1103e−15. The first strict attempt used the nominal inverse clock at step 92 and exposed a zero-to-1.34e−16 shock ghost, aborting after 23 rows. That log and partial trace hash are retained. The successful strict replay selects an adjacent representable time on the side that preserves the stored Float32 values. All packed source pairs use the same selected time. No solver changes or threshold relaxation were used. The NumPy 2.4.6 environment differs from the pinned NumPy 1.26.4 in the final bits of two SVD-derived geometry values; exact archived analysis uses the pinned version.

## Temporal placement and annular structure

| Solver step | Moved of 4,600 | Primary legacy → treated near-parent | Companion legacy → treated near-parent |
| ---: | ---: | ---: | ---: |
| 0 | 4,237 | 78.2% → 27.2% | 78.4% → 26.2% |
| 4 | 4,139 | 75.2% → 40.0% | 75.5% → 39.3% |
| 8 | 2,482 | 74.8% → 45.3% | 74.0% → 44.0% |
| 16 | 2,135 | 61.6% → 47.1% | 57.4% → 44.5% |
| 20 | 3,217 | 52.9% → 38.9% | 49.7% → 37.8% |
| 32 | 1,025 | 29.2% → 27.5% | 28.7% → 27.0% |
| 52 | 572 | 13.8% → 11.8% | 11.9% → 9.9% |
| 56 | 212 | 16.7% → 15.9% | 8.4% → 7.5% |
| 112 | 0 | 6.3% → 6.3% | 1.4% → 1.4% |

The metric is absolute radius difference to the initial parent ring within 0.10 local initial ring gaps, in the progenitor plane. Both legacy hosts still have squared phase coherence about 0.73 at step 8, against roughly 0.15 under treatment. Legacy donor-radius proximity and radial phase coherence fall substantially while inner gas link ordering is still 100%, including step 52. Current gas ordering and legacy dust locking to immutable initial radii measure different quantities. Placement treatment shrinking through the same interval does not itself explain the untreated annular loss.

The preregistered whole-cohort threshold is fewer than 5% of gas-fed centres moved. It first holds persistently at step 56 (212/4,600 = 4.61%), with 572 moved (12.43%) at immediately preceding step 52. The first whole-cohort zero is step 100. One source moves at each of steps 104 and 108, then every saved pair from 112 to 487 is byte-identical. Thus the sampled persistent exact no-op is bracketed by 108 and 112. Persistent exact no-op for the primary and companion host starts at 108 and 112 respectively. Both innermost rings reach an isolated zero at step 8 and later reactivate. Their persistent no-op begins at 56 and 96 respectively. Host-specific inner-two statistics and all phases are in the JSON ledger.

At step 56, 3,737 selected parents have shock at or above the operative 0.16 limit, and 3,779 parents hit at least one measured sufficient gate. At step 112 these counts are 4,596 and 4,599. Any measured parent-side saturated gate must imply no movement, which the paired builds verified. They are sufficient conditions with overlapping counts, not an exhaustive gate decomposition. Radial-neighbour geometry and taper can suppress additional movement. A placed dust source's emitted or attenuated contribution was not measured.

## Scope and next check

The conclusions concern static snapshots of dust source-centre placement on one wet trajectory. The off-state ring proximity, treatment strength, and dry null are source diagnostics. They do not establish radiative transfer, image artefacts, temporal continuity between saved steps, or a real wet-merger population response. A native study can compare steps 0, 4 and 8 at the registered 2207 primary view while keeping the same source and sampling controls, then include the sampled partial and exact no-op brackets if an instrumental temporal claim becomes necessary. No GPU or observational work was undertaken.

## Reproduction

Use the archived inputs and Node bundles in the portable packet. The packet lives at `datasets/splat_realism_bench/iteration16_takeover/EXP-0309/EXP-0309-temporal-source-ledger.tar.gz` with SHA-256 `f6c2d60dc8b3c9b5fb9ae734532901d06f18de820a2009647fcfa3a9e3926322`. The two baseline bundles can be rebuilt from `trajectory.ts` against the pinned EXP-0283 and observed EXP-0301 source roots at `src`. `capture.ts` expects the exact observed EXP-0301 source at `web/src`, with its already-applied dust donor observer. No new source patch is used. Node uses the fixture design and archived raw endpoint and source checks. NumPy 1.26.4 runs the original geometry estimator and the temporal summary.

```sh
sh replay.sh /new/output/directory
```

Raw paired JSONL from both deterministic replay outputs remains in private scratch, verified by `output.sha256`. The portable packet retains fixture and source pins, exact endpoint inputs, compact measurements, historical and failure receipts, and scripts. It excludes the large expanded per-snapshot trace.
