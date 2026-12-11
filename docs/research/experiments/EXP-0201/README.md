# EXP-0201 Exact candidate selection for finite native owner rays

## Scope

CPU feasibility and timing fixtures for the 41 geometrically eligible EXP-0195 owners in the exact along-arm native capture. Fixed six-sigma ellipsoid support and reconstructed inputs, source centres and physical budgets remain unchanged. The benchmark has 8,405 native point-centre rays and 129,600 complete diffuse pixel-centre ray opportunities. No new GPU dispatch, production edit or protected data access.

## Geometry and accuracy

The baseline median BVH traverses world covariance AABBs, tests owner boxes in each leaf and clips each ellipsoid to the finite segment. Compare leaf sizes 2, 4 and 8. The alternate builds a one-owner candidate list per conservative camera tile cone. Flattened CSR lists and fixed-width tensors keep identical ascending owner IDs.

For the tile cone, an ellipsoid can survive a necessary half-space test when the dot product of its centre-to-eye vector and the inward plane normal plus the support radius is nonnegative. A covariance support radius is six times the square root of the corresponding directional quadratic variance. The AABB variant instead uses the sum of axis half-extents weighted by the absolute normal components. Both tests reject only owners that cannot touch the cone. Any surviving false overlaps are removed by exact finite ray evaluation. All on-screen and off-screen results were compared to independent all-owner brute scans with exact packed identity masks and clipped optical depth. Rays at off-viewport source centres use the independently verified BVH arm. Fixed tensors route entire overflow tiles to their complete CSR/BVH list. The support bin is an optimisation. It never becomes a replacement owner.

The diffuse case forms a union along each full ray. All independently evaluated six-sigma owner masks at the 0.25, 0.5, 1 and 2 scale-length prefixes are contained in their full prefix mask. This establishes reusable camera candidates for those endpoints. Each render interval must still integrate only its own nonoverlapping range. Actual diffuse event and source quadrature streams were unavailable in EXP-0195. The experiment measures full camera ray work, not a total diffuse renderer call count.

## Results

| Candidate route | Index bytes | Point structural tests | Point ellipse tests | Full diffuse structural tests | Full diffuse ellipse tests |
|---|---:|---:|---:|---:|---:|
| Median BVH, four-owner leaves | 1,652 | 221,823 nodes + 208,603 boxes | 141,460 | 2,953,958 nodes + 2,718,519 boxes | 1,826,883 |
| 16 px AABB support cones, CSR | 34,788 | 163,159 boxes | 141,460 | 2,081,504 boxes | 1,826,883 |
| 16 px covariance support cones, CSR | 23,148 | 111,369 boxes | 101,590 | 1,346,784 boxes | 1,300,787 |
| 32 px covariance support cones, CSR | 6,516 | 121,660 boxes | 104,662 | 1,492,544 boxes | 1,397,847 |

Tile box counts include the BVH owner-box tests for the 76 off-view point centres. Those 76 fallback rays also add 1,314 BVH node tests. They add no diffuse node tests. Every row preserves exactly 81,831 true point intersections and 992,785 true full diffuse intersections and matches the EXP-0195 optical depth. Tests exclude CPU list build cost and no test count implies elapsed GPU time. Candidate table byte counts exclude owner records and reusable ray or instrument data.

The 16 px covariance index has 510 tiles with p95 list size 18 and maximum 22. A uniform 24-wide tensor fits every list and occupies 51,000 bytes including the tile counts. It issues 199,896 in-view point lanes and 3,110,400 diffuse lanes before padding skips, independently of off-view fallback. A 16-wide tensor overflows 114 tiles, affecting 2,702 in-view point rays and 29,184 diffuse rays. Those overflows retain the full list. Padding and overflows can erase loop-coherence gains, so direct device timing should compare CSR and padded layouts. The report also preserves 8 px and 64 px tiles, five tensor widths, and three BVH leaves. A 32 px covariance index provides a compact alternate if the 16 px build or storage dominates.

The linked native IDs map the candidate index to the verified opacity records. Pose-local append seeds have only frame-local custody. Mirror post-LOD ownership across considered consumers. Unverified material, incomplete owner tuples, capacity violations without a complete fallback, or mismatched physical provenance force a coherent all-atlas partition. The timing fixture cannot establish replacement of the raster's material modulation, shadow cone semantics or volume source ordering.

## Reproduce and time

    OPENBLAS_NUM_THREADS=1 python3 compare.py /tmp/rosse-exp0195.Eo8sCW . > report.json
    OPENBLAS_NUM_THREADS=1 python3 pack-timing.py .
    shasum -a 256 -c manifest.sha256

The browser-ready fixture timing-inputs.bin has a 256-byte-aligned little-endian directory with offsets, shapes and checksums in timing-layout.json. It contains both complete ray sets, expected uint64 identity masks to read as low/high uint32 pairs, expected float64 columns, packed owner geometry and transformed eye, conservative outward-rounded BVH/owner bounds, native owner slots, CSR lists, and 16/24/32-wide fixed covariance tile tensors. A CPU check using float32 device input geometry preserved the exact owner mask across all rays. The closest diffuse predicate is one float32 ULP from the ellipsoid boundary. Native A/A and raw candidate and mask checks are mandatory. Investigate any boundary drift before accepting timing parity.

The initial native comparison should run BVH4, covariance tile16 CSR, fixed24 and fixed16 plus complete overflow against the same data and identical shared finite integral kernel. Compare an AABB-prefilter variant to direct ellipsoid tests only as separate candidate arm. Use repeated alternating dispatches with warmup, separate native timing for point and full diffuse fixtures, recorded shader/adapter/clock information, and separately reported index construction or upload. Keep fixed GPU inputs and isolate precision, workgroup and source-order differences as paired ablations. Verify bitmask identities, finite columns and cause of all overflow/off-view fallbacks before interpreting time or considering production changes.

The full packet is stored in the local artifact archive at `datasets/splat_realism_bench/iteration16_takeover/exp0201-analytic-query/replay.tgz` (SHA-256 `b20a648f9a69aace2b3b591f53ac380575a3f269e95443db12006be19a8bc30e`). Unpack it into its own directory and verify its manifest before replay. Supply the extracted EXP-0195 fixture as the first argument to `compare.py`.
