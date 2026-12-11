# EXP-0324 · Accepted-source S6 transport provenance

**Decision.** The stock capture qualifies for a search for stable point and absorber pairs. It does not measure the flux contribution of any candidate pair.

The [registered experiment](PREREGISTRATION.md) fixed the accepted Iteration 15 source, native stock linear scene readback, and independent resident raster sidebands. Chrome completed all 36 requests across 12 camera indices. The private observer added ten buffer readback usage flags and left shader bytes identical. Frozen camera indices 33–38 and 51–56 provide six mirrored poses.

In all 12 stock/observer comparisons, exact uniforms, LUTs, tile counts, retained caps and protected pixels matched. The conservative pressure mask left 34,304–34,560 of 36,864 pixels per frame. Two observer lanes agreed on 35,328–36,352 pressure-clean pixels per frame, with exact cursors, offsets, ordered membership and all required resident source records. They retained 11,691–16,753 stable slots per view. All six mirrored comparisons agree exactly under their recorded pressure masks. This controls traversal history at identical camera poses, and leaves the effect of moving between distinct poses open.

The [verified summary](verification.json) records stock, repeat and mirrored checks. The run is distinct from the full 90-camera S6 continuity benchmark. Candidate selection requires an independently traced contribution at a shared ray and evidence of appropriate opacity support. The original summary’s candidate counts are provisional. A separate source check found that its classifier treated a packed pair of half-floats as a single opacity value. This does not affect the exact image or custody checks. Decode the native opacity lane before selecting a pair.

The ignored `datasets/splat_realism_bench/iteration17/EXP-0324/` archive contains the immutable preflight packet and the 36-frame raw capture. The packet SHA-256 is `67964d66b47c873dd118f6ff6bca853393434cc95b74954c245540654429543d`. Run its unchanged `python3 -B verify.py /absolute/path/to/capture` against the retained native capture.

## Independent decode and ray nomination

The [corrected classifier and nomination](nomination.json) decode opacity from the low half of projected word 7 and texture detail from the high half. The exact custody evidence stands. The corrected geometry found no smooth, nonemitting carrier and no qualifying adjacent order reversal in the six registered, unthinned windows.

The deterministic textured candidate is point slot 41817, seed 200098, behind fractal dust slot 5079, seed 100728. At frames 34/55 pixel (192,70), tile 76 has demand, cursor and retained count all equal to 986. The absorber and point occupy zero-based sorted ranks 859 and 868. The frame 33/56 control is pixel (189,70), tile 75, with 960 entries and ranks 717 and 743. The texture clamp and terminal transmittance supply lower bounds on optical depth and admission. These bounds leave the actual texture value, ray-term influence and any contribution to S6 flux jumps open.

Run `python nominate.py /absolute/path/to/capture /tmp/nomination-replay.json` with NumPy and SciPy to regenerate the identical checked result. The next stage traces the actual texture and transport prefix for the two slots. A smooth-opacity or depth-order intervention requires a separately qualified pair.

## Native optical-prefix trace

The private inline trace reproduced all 36 archival comparisons outside pressure and both nominated mirrors exactly. The entire frames can differ in the pressure union. At frames 34/55 the textured absorber deposits V-band optical depth 0.05722 and reduces its incoming RGB transmission by 3.59%, 5.97%, and 7.65%. By point arrival, cumulative V depth is 3.08936. At frames 33/56 the same absorber deposits 0.09793 and the point sees cumulative V depth 5.47453. The point itself changes no transmission. Both outcomes establish that this textured foreground branch actively affects the held sightline with the same rank order. They leave the global S6 continuity gap and any effect of crossing cloud centres unmeasured. [Rank verification](rank-verified.json)

The ignored archive contains `rank-seal/` and `rank-capture/`, paired with the original capture. The preflight manifest hash is `88d9a77717cbd23fa5dac047d9cdcc65d4d44cf725d18d7695cff06bb76befd4`. Run the sealed `python3 -B verify_trace.py /path/to/capture /path/to/rank-capture` to reproduce the native verification.

The EXP-0334 screen localises the largest repeated unthinned pixels in the existing windows to two fixed-identity point sources near the camera. Their depth and projected positions change sharply between the sampled poses. The [point witnesses](close-point-witness.json) leave temporal sampling and near-plane handling as separate hypotheses. They do not identify the cause of the full S6 benchmark failure.

EXP-0336 replays the two close points with immutable intrinsic flux and stock projection. It predicts held peak amplitudes within 2×10⁻⁷ relative and centres within 5×10⁻⁶ pixels. Finer path sampling restores unattenuated maxima above both frozen samples. One source stays on screen through the near-fade maximum. The other crosses the field boundary first. [Close-point result](close-point-screen.json)

EXP-0340 compares axial depth, radial flux and an ideal planar pupil in those same synthetic witnesses. Off-axis peak angles are 16.93° and 45.24°. At the latter, the stock 9.37× contrast becomes 5.02× with radial inverse-square flux and 3.67× with a fixed small planar pupil. Neither is a substitute for measuring the full S6 sequence. Point flux, pixel solid angle and detector throughput require separate treatment. [Pupil comparison](pupil-comparison.json)

EXP-0343 renders a fixed-support, radial inverse-square Mode 2 point candidate. Its original native verifier stops on the intended diffuse control being below the stock cull threshold. Seven analytic fixtures and six exact nulls pass individually. The original mixed-fixture failure is retained. The next replay matches the original gates with one sufficiently luminous diffuse control. No renderer promotion.

EXP-0345 reran only the failed mixed control, using the original fixed implementation and verifier. The synthetic diffuse emitter's amplitude was raised 32-fold to clear stock culling. Stock, candidate and restored paths retained all five expected emitters and passed exact controls. The original mixed-fixture failure remains recorded. Together these are targeted synthetic checks. Held-scene continuity and the frozen performance checks remain open. [Exact control](radial-mixed-verification.json)
