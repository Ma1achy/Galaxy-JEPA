# Independent EXP-0226 review

The patched CPU report replays byte-for-byte (sha256 72afcf2b040add3dbb3ba9363242c25dbce0a0c9ee634e5b7016a5ee7ec50644). An independent Python integer and little-endian serializer reproduces the proposed compact words. In the pinned clean collector, rank is the low 16 bits of PCG on the physical index and the reconstruction uses that same index as sample identity. I independently recomputed the PCG on every archived record and matched all stored ranks. The earlier stable-key overlay is outside this contract, and the raw capture has no independent sample-ID lane to validate for that overlay.

## Integer and ordering checks

The ABI fits two unsigned lanes. The maximum physical key is (8190 shifted left 19 bits) OR 524287, below hexadecimal ffffffff. The high 15 bits of the second word are zero, with rank 65535 and pool 1 combining to hexadecimal 1ffff. All-ones is an invalid sentinel under both depth and reserved-bit checks. Word sorting reproduces nonnegative lexicographic depth/slot sorting. Admission selection must order rank/slot within each explicit pool first, rather than select on the depth key. The records are 8 bytes in a WGSL storage array by reflection. Reflection is a syntax/layout check, not native compilation or execution.

Across 270,754 record occurrences, the two exact streams cover 31 distinct pressure tiles from repeated fixture contexts. All rows have pool 0 and no pressure tile ties at the cutoff rank. Actual maxima are depth 4448, slot 19091 and rank 65530. Both repeats include one true underfill (tile 927, 4,089 of 4,096) and one exactly allocated untouched control (tile 968, 4,052 of 4,052). These captured records establish exact membership and sort equivalence. They do not exercise actual mixed pressure or a retained-list cutoff tie. All 720 permutations of the manufactured six-row mixed fixture agree under the same quotas, and an all-selected test includes the maximum representable legal key. Twelve generated arrival orders for each of the four valid clean mixed-quota scenarios also reproduce independently ranked targets.

## Quotas and fail-closed limits

The compact record encodes pool but does not derive how many records each pool should retain. The archived EXP-0209 inherited selector uses half-cap and a 1,024 single limit, whereas clean stock derives a quarter-cap reserve and a 640 single limit before feasibility clamping. Three of the four manufactured quota cases differ under those two rules. For example, the both-oversubscribed example requires clean (3456, 640) but the inherited rule yields (3296, 800) after clamping to available records. Use the pinned clean quota derivation and separate validation when integrating.

Updated Python guards reject signed record matrices, negative or contradictory quotas, invalid record fields and duplicate slots in the selector. A valid-but-underfilled demand also fails. The CPU selection helper still accepts a target of 4,097 when supplied enough data. The native clean path separately restricts capacity to 4,096 and addressable slots to the 19-bit domain. A production consumer would need to enforce these planner bounds, validate sentinels and complete metadata/ownership before committing a replacement. Rejecting an invalid record should invalidate the pending tile rather than silently select a changed membership. This experiment contains no native packed consumer or complete fail-closed publication path.

The independent estimate of 8 bytes per eligible record, 4 bytes per reserved word and unchanged metadata agrees with all four data rows. Compact scratch is 1,527,700 bytes for fixed scene and 10,374,552 for each listed rewarm stage. These are ideal buffer-footprint estimates based on recorded workload, without adapter allocation/padding or measured resident/time effects. Fixed raster uses the unchanged 48-byte metadata floor. Rewarm counts supply estimates, not compact selection proof on the rewarm workloads.

## Replay

```sh
OPENBLAS_NUM_THREADS=1 python independent.py /path/to/EXP-0226 /path/to/EXP-0209 /path/to/EXP-0217/budget.json > check.json
cmp independent.json check.json
```
