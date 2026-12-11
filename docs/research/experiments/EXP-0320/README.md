# EXP-0320 · Native execution of the signed transport observer

**Decision.** The detached trace failed the exact stock-terminal gate at 448². The runner stopped before 1344². Preserve this as a rejected diagnostic run. No source-level transport attribution or renderer promotion follows from it.

The registered comparison used the [EXP-0308 ray plan](../EXP-0308/DESIGN.md) and [EXP-0312 observer](../EXP-0312/README.md). The isolated stock application and the detached observer used the same held projected state, ordered tile membership and observation uniforms. Two detached serialisations matched byte for byte. The stock custody, canary, and 60 optical-depth, transmission and overdraw words passed. Twelve of 36 emission words differed across eight of 12 rays, by one ULP in eleven words and two ULP in one. The largest absolute error was 4.76837e-7.

An independent offline diagnosis reconstructed all 36 detached words by summing stored rounded delivered terms in Float32. It reconstructed all 36 stock words by substituting a fused multiply-add for accumulation in the fast diffuse stellar branch alone. The scalar was uniquely recoverable in 5,217 of 5,237 nonzero events. Both endpoints of the remaining two-way ambiguities produced the same stock words. This supports a contraction and association difference. The diagnostic did not inspect Metal machine code, test 1344², or prove native equivalence after a fix.

The original sealed build and stopped capture are in the ignored `datasets/splat_realism_bench/iteration17/EXP-0320/{sealed,capture}` directories. The seal manifest hash is `dc5844ba1fc14131f7051f50a327ee3e891e6a0fd22258de9b2ae3e51fd77b2b`. Recompute [the diagnosis](diagnosis.json) with `python3 diagnose.py /path/to/sealed /path/to/capture`. Independent replay matched the result byte for byte.

The next comparison changes only the detached branch to `accum_rgb = fma(trans_rgb * flux_k, vec3<f32>(chord_emit * g_s), accum_rgb);`. Preserve the accepted production shader, exact gates, and registered rays at both resolutions.

## One-line native follow-up

The [change audit](fma-change-audit.json) pins the explicit FMA change and confirms the observer gates and stock assets remained byte-identical. Chrome completed the held dispatches at both resolutions. The 448² context passed every original check, including exact stock terminal closure. At 1344² stock custody and the canary passed, then the exact terminal comparison failed on five of 864 words. The [subset receipt](fma-receipt.json) records both sizes. Each differing word is one ULP apart. No combined source-term analysis was issued. The follow-up remains rejected under the original two-resolution criterion.

The unmodified stopped receipt remains in the ignored `datasets/splat_realism_bench/iteration17/EXP-0320/fma-native/` archive. Seal SHA-256 `4e1e58b3c5216d01325b621993bf98498119b666059d54c80b2ac5b5fd40ff38`. Independent analysis of those five words is the next action.

## Refined native result

**Decision.** Accept the detached observer as a diagnostic for the registered held fixture. The new point-star and zero-tau cloud contractions leave the original stock shader, pipeline, held rays and gates byte-identical. The explicit diffuse contraction remains in place. The [seal and hypothesis](REFINED.md) and [source audit](refined-change-audit.json) describe the limited change.

The unchanged runner and independent parser passed on Apple Metal-3 with Chrome 158. Both private repeats, malformed-plan canaries, original stock custody and all 960 selected terminal words passed. The 12 coarse and 108 fine rays preserve the signed decomposition. The largest aggregate closure residual is 1.313e-6 in the parser's area-weighted units. [Numeric receipt](refined-summary.json)

In the sampled first-ring F657N footprints the fine-minus-coarse locally evaluated, unattenuated term is +0.17154, while foreground attenuation changes by −0.22472. The net is −0.05318. At the collar side, the corresponding terms are −0.42338 and +0.52634, for a net +0.10297. At the first midpoint, the unattenuated term explains most of the −0.01097 net, including a −0.00862 contribution from reached point-source terms before foreground attenuation. These values concern three registered footprints per region. The local term includes native geometric gates and can depend on foreground transmission. The ledger establishes which terms change in the captured rays. It leaves causal interventions, full-aperture flux, scattering, and other scene families to separate tests.

The ignored `datasets/splat_realism_bench/iteration17/EXP-0320/` archive now contains `refined-seal/` and `refined-native/`. The seal manifest hash is `1699dc0500abe05a241c44540be19005676673d00e495b47ea36f744672bbea0`. Replay the sealed `analyse.py` against `refined-native/capture`, then run `python3 summarize.py /absolute/path/to/refined-native`. Compare the full analysis hash and summary. The previous failed attempts and [independent ULP diagnosis](fma-diagnosis.json) remain part of the record.

The independent replay checked all 95,736 fine rank memberships against the corresponding coarse lists. Retained shared depth keys and ordering match, so order changes are not the explanation in these rays. All observed positive optical-depth events come from fractal dust, and none simultaneously emits locally. In the seventh ring, the three footprint mean optical depths drop from 1.101 to 0.546 at fine resolution. Signed terminal flux rises by 9.03%, 11.43% and 14.51% in F814W, F657N and F555W respectively, dominated by transmission changes for matched emitters. Run `python3 verify-refined.py /absolute/path/to/refined-seal /absolute/path/to/refined-native/capture` to reproduce the [independent audit](independent-refined.json).

Two different physical tests are warranted. At the first midpoint, measure whether point-source detector integration preserves the locally evaluated budget across registered subpixels. At the first ring, test how intra-pixel foreground transmission and emission covary before considering a transport change. Retain full-aperture and phase controls before using either to motivate promotion.
