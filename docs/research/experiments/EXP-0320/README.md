# EXP-0320 · Native execution of the signed transport observer

**Decision.** The detached trace failed the exact stock-terminal gate at 448². The runner stopped before 1344². Preserve this as a rejected diagnostic run. No source-level transport attribution or renderer promotion follows from it.

The registered comparison used the [EXP-0308 ray plan](../EXP-0308/DESIGN.md) and [EXP-0312 observer](../EXP-0312/README.md). The isolated stock application and the detached observer used the same held projected state, ordered tile membership and observation uniforms. Two detached serialisations matched byte for byte. The stock custody, canary, and 60 optical-depth, transmission and overdraw words passed. Twelve of 36 emission words differed across eight of 12 rays, by one ULP in eleven words and two ULP in one. The largest absolute error was 4.76837e-7.

An independent offline diagnosis reconstructed all 36 detached words by summing stored rounded delivered terms in Float32. It reconstructed all 36 stock words by substituting a fused multiply-add for accumulation in the fast diffuse stellar branch alone. The scalar was uniquely recoverable in 5,217 of 5,237 nonzero events. Both endpoints of the remaining two-way ambiguities produced the same stock words. This supports a contraction and association difference. The diagnostic did not inspect Metal machine code, test 1344², or prove native equivalence after a fix.

The original sealed build and stopped capture are in the ignored `datasets/splat_realism_bench/iteration17/EXP-0320/{sealed,capture}` directories. The seal manifest hash is `dc5844ba1fc14131f7051f50a327ee3e891e6a0fd22258de9b2ae3e51fd77b2b`. Recompute [the diagnosis](diagnosis.json) with `python3 diagnose.py /path/to/sealed /path/to/capture`. Independent replay matched the result byte for byte.

The next comparison changes only the detached branch to `accum_rgb = fma(trans_rgb * flux_k, vec3<f32>(chord_emit * g_s), accum_rgb);`. Preserve the accepted production shader, exact gates, and registered rays at both resolutions.

## One-line native follow-up

The [change audit](fma-change-audit.json) pins the explicit FMA change and confirms the observer gates and stock assets remained byte-identical. Chrome completed the held dispatches at both resolutions. The 448² context passed every original check, including exact stock terminal closure. At 1344² stock custody and the canary passed, then the exact terminal comparison failed on five of 864 words. The [subset receipt](fma-receipt.json) records both sizes. Each differing word is one ULP apart. No combined source-term analysis was issued. The follow-up remains rejected under the original two-resolution criterion.

The unmodified stopped receipt remains in the ignored `datasets/splat_realism_bench/iteration17/EXP-0320/fma-native/` archive. Seal SHA-256 `4e1e58b3c5216d01325b621993bf98498119b666059d54c80b2ac5b5fd40ff38`. Independent analysis of those five words is the next action.
