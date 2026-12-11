# EXP-0269 · Exact native no-write eligibility witness

**Decision** · Accepted as a bounded diagnostic. No choice rule, production promotion or performance claim.

One authorised native frame and one detached collector dispatch completed on Chrome 158 at the exact held Antennae time-0 scene from EXP-0263. No failed native gates, driver errors or recovery runs. Frozen CPU macro, residual and packed census digests matched the archive.

| Tile | Raw multi | Raw single | Eligible CPU and GPU | Stock retained |
| --- | ---: | ---: | ---: | ---: |
| 41 | 3138 | 1731 | 4098 | 4096 |
| 71 | 2520 | 1068 | 3546 | 3544 |
| 713 | 2729 | 2514 | 3761 | 3753 |

Across all 11,405 eligible records, the exact independent CPU set equals the observed collector set. Every pre-scatter identity, packed depth word, q16 and pool agrees. There are zero missing or extra entries, no duplicates, and every retained stock word is in its corresponding exact set. The independently reproduced sorted list digests are in digests.json. There were no geometry-boundary discrepancies on this fixture. The copy of the native arena prefix and metadata had identical pre/post SHA-256 e8830cc2e4197b26e529f9073030f793b35fc16660615543f364ffb1b3121eb6. That prefix covers all tile allocations for this viewport. The full native entry allocation beyond the reachable prefix was not read.

As planned, the deliberately tiny record cap returned cap-ineligible on tile 41 and excessive active-slot input returned unsupported before dispatch. These are artificial negative controls, not failures of the successful native run. Duplicate and corrupt metadata are exercised in the offline unit tests. No observations or protected data were used. One GPU anchor does not validate every geometric boundary, camera, allocation or proposed oversubscription policy.

PREREGISTRATION.md, observer.patch, observer.resolved.wgsl and packet.sha256 reproduce the exact build. native.log, capture/manifest.json, oracle-output.json and digests.json preserve the verified results. capture/ holds the complete active bounds for all 72,331 active slots, native metadata, native retained sets, an ordinary raster render and all raw exchange words. The full raw arrays remain outside Git.
