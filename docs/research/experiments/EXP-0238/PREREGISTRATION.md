# EXP-0238 | Default-off packed overflow integration

Pin d5f6334b65f1777ec64f62c3d0b4d8de61731d33. Clean baseline and clean candidate use independent Chromium pages. No inherited renderer patches, acceptance or HOLDOUT. The option is explicit via tileOverflow=deterministic. Resize and rebinding tests run the actual render entry point.

1. Untouched renderer, candidate default-off and candidate opted-in must match the archived 640×640 zero-pressure planar readback exactly. With simulated insufficient storage-binding capability the option must fall back without allocating a private pipeline and must match the untouched readback.
2. Candidate opted-in matches all three EXP-0228 GPU stage hashes on the same two-stage warmup and first pressure frame. Repeat on fresh startup. Pressure eligibility and mixed quotas also get a retained synthetic fixture test on the candidate's actual shared WGSL.
3. Grow then contract the viewport, verifying correct bind-group ownership, successful native rendering and no stale bindings. Compare rebound exposures only at matching history and dimensions. Handle normal zero-pressure return and cold refresh independently.
4. Measure cold and steady behavior only after exact controls. Use staged GPU duration and configured workload in documentation. A stock/packed production decision remains subject to independent review, frozen coverage, broad modes and device testing.
