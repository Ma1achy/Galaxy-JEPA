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

### EXP-0349 two-point curvature bound

The two nominated stars' own radial flux correction worsens the signed raster curvature in both tested strict common-support windows. At centre 35, curvature moves from −4162.04 to [−4596.77, −4178.50]. At centre 36 it moves from +1258.00 to [+1547.02, +2349.91]. The two bounds use each star's retained projected footprint and terminal-to-unity incident transmission in all three poses. Mode 2 area scaling, frozen pinhole provenance and unthinned support are checked. The archived rank-capture replay returned identical values. The numbers are sums over the common detector support in native linear raster units, before dividing by the frozen metric denominator. They isolate only the two named sources. The full radial candidate changes every eligible star, and its native run is a separate test. [Replay script](radial-two-point-bound.py) · [Bound result](radial-two-point-bound.json)

Set `PYTHONPATH` to the archived EXP-0336 `cpu-replay` packet and run `python -B radial-two-point-bound.py CAPTURE` against the EXP-0324 original or rank archive. This reuses the same archive checks and reproduction dependencies as EXP-0336.

### EXP-0351 full radial ray correction on held scenes

The original radial point candidate ran in stock, candidate and stock-restoration lanes across eight captured poses after their canonical archive prefixes. Both nominated pixels dimmed in all bands. Eligible point amplitudes followed the radial ratio, and each pose had at least 30,547 exact pixels outside every eligible footprint on strict common support. Stock/restoration, ordering, transmission, overdraw and noneligible projected radiometry passed the verifier. On the two forward held windows the full signed normalized metric changed from −0.4612 to −0.4652 and from +0.3143 to +0.4107. The candidate also worsened all four windows against both contemporary stock lanes. On the strict common support with a fixed archived-stock denominator the signed shifts were +0.0176 and +0.0832. In the first window, the lower normalization denominator outweighed the improvement in the strict signed numerator. This rejects radial flux alone as a repair for the observed S6 discontinuity. Physical angular calibration and the full 90-frame benchmark remain separate questions. [Native verification](radial-held-verification.json) · [Contemporary stock controls](radial-held-paired-curvature.json) · [Stock, candidate and difference panels](radial-held.png)

A separate reviewer inspected the actual A/B and signed difference display. The band, dark streaks and bright centre stay visually aligned at this scale. Changes appear mainly as small blue specks in frame 35, with a faint blue trace to the left and a few localized positive residuals to the right in frame 36. No observational reference was part of this diagnostic.

The executable packet and readbacks are in the ignored EXP-0351 archive. A preflight seal used for launch was `29e54b21318f15ce597e9b70c04e109960925151ac28dcf80e4e5a54f50a4b29`. The final seal `5925a7fb3e42d857f7c1654ef6f712eaac35e4cf5a5e656960f24eab64dcadad` adds the independent two-point calculation and documentation. The capture script and builds were common to both. Run `python -B held_audit.py EXP0324_CAPTURE EXP0351_CAPTURE` and `python -B radial-held-sheet.py EXP0351_CAPTURE /tmp/held.png` to regenerate the summary and display.

### EXP-0353 point footprint integration before native attenuation

Integrating the same truncated point kernel over square detector pixels reduces the unattenuated held peak sums by 13.24% and 11.28%. The five centre samples at each peak become nine intersected pixels, all in stock-retained tiles. Unknown transmission before each point leaves the strict signed curvature changes in [−64.28, +396.91] and [−332.23, +412.41]. Both intervals span zero. The hard near plane clips at exactly zero point power under the stock fade. The separate small positive amplitude cutoff changes at most 0.00776 summed native RGB units for either isolated full-weight point, versus peak aperture sums around 10³. These results narrow the next native test to actual prefix transmission and leave total S6 continuity open. [Replay provenance and bounds](detector-area-screen.json)

The ignored EXP-0353 packet includes all 36 registered rays and the detector quadrature. The default Python replay matched byte for byte. The project environment agreed within 10⁻¹², with minor floating-point export differences. Run `python3 -B test_detector.py` and `python3 -B detector_screen.py EXP0324_CAPTURE radial-held-verification.json` from that packet.

### EXP-0355 first detector-prefix capture

The sealed native capture completed all 12 frames. The prefix observer failed the exact composed-scene and foreground controls. Contemporary stock and restoration perfectly matched the reference on strict support, and all three lanes preserved terminal transmission there. The instrumented foreground differed in 381 words at centre 35 and 266 at centre 36, with exact reverse-history counts and maximum absolute channel differences of 7.63×10⁻⁶ and 3.81×10⁻⁶ respectively. Stop the analysis at that gate and preserve the raw traces. The discrepancy's source remains under investigation. The capture yields no detector-only signed-curvature result. [First attempt receipt](detector-prefix-first-failure.json)

### EXP-0357 prefix-only observer revision

The revised inline observer no longer reads the point-footprint intermediate. It completed 12 frames and failed the same strict image gate. Its composed scene, foreground and terminal values match the first trace word for word on joint pressure-free support. The foreground still changes by 381 words at centre 35 and 266 at centre 36 while stock and restoration match the archive. The identical discrepancy falsifies the proposed repair. Both trace measurements remain unscored. The next approach should obtain the same prefix using a bounded retained-list cap and the unchanged stock raster shader, with stock restoration and an independent transfer control. [Revision receipt](detector-prefix-r2-failure.json)

### EXP-0360–0361 stock-raster prefix replay

A separate pass changes only the selected tile’s retained count so the accepted stock raster stops immediately before the target point. The first launch failed because the texture readback offset was four bytes past a 16-byte boundary. The retry padded the staging buffer and read from the same aligned offset. It used the unchanged stock shader, original per-pixel footprint and original ordered inputs. Direct stock and final restoration matched. The validation checked the refused stale transaction, zero-length prefix, unchanged unaffected tiles, and exact transmission and V-band depth after adding just the pure point. The earlier independent prefix at frame 34 matched bit for bit. The 36 new registered rays agreed across forward and mirrored views. [Alignment failure](detector-cap-first-failure.json) · [Verified replay](detector-cap-verified.json)

Applying the exact square-pixel integral offline at the measured transmissions changes the two-point signed raster curvature by +168.83 at centre 35 and +52.57 at centre 36, with equal reverse-history results. That is a 4.06% reduction of the magnitude of the negative strict raster excursion at centre 35 and a 4.18% increase of the positive excursion at 36. The detector contribution matters on those rays, but the signs still disagree as a continuity intervention across the two windows. This result does not supply a full-scene detector rendering, 90-frame continuity metric or performance timing. The packets and raw capture are archived under EXP-0360/0361. The aligned verifier reproduced independently byte for byte.

### EXP-0367 canonical S6 coverage and fresh performance baseline

The accepted renderer at `37d8abb` ran the unchanged headed S1–S6 methodology at 1920×1080 on macOS 27.0.1, Chrome 158.0.8127.108 and the native Apple Metal-3 adapter. The collector retained the 90 already-computed stock means and 89 frame differences with no additional GPU readbacks. An independent CPU replay reproduced all 88 normalized curvatures and the browser score exactly. S6 p95 is **0.232894** against 0.12. Twenty entries exceed 0.12 and all have an exceeding mirrored counterpart. The four registered centres are the four largest. Even setting all eight entries touched by those windows to zero leaves 16 failures and p95 **0.190693**. This score-only bound applies if the remaining entries stay unchanged. At 2.468 disc scale lengths the next near pair is 33/56, and a distinct outer pair at 14.992 scale lengths is 15/74. A broadly effective fix needs evidence outside the two held windows. [Native collection](canonical-s1-s6.json) · [Ranked analysis](canonical-s6-ranks.json) · [Sequence plot](canonical-s6-curve.png)

| Scale | rAF p50 (ms) | rAF p99 (ms) | Max interval (ms) | GPU raster p50 (ms) | GPU compose p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| S1 | 8.55 | 33.21 | 33.4 | 3.386 | 8.077 |
| S2 | 51.10 | 123.06 | 125.5 | 31.025 | 15.611 |
| S3 | 74.45 | 158.33 | 158.9 | 54.804 | 12.868 |
| S4 | 75.00 | 234.53 | 235.0 | 63.827 | 7.363 |
| S5 | 92.05 | 275.89 | 282.1 | 72.601 | 12.919 |
| S6 | 16.85 | 179.84 | 217.4 | 5.507 | 10.705 |

Zero of six scales cleared every 60 FPS gate. S1 alone cleared the hard floor. Raster dominated the separately reported stage medians at S2–S5. These are stock native checkpoint aggregates, with per-pose and additional timing evidence in the receipt. They do not include a new measurement of GPU allocation, interaction latency or refinement latency. The collector logged one missing-resource warning and all six validated checkpoint records completed. The original launch and verifier are in the local EXP-0367 archive. Regenerate the plot using `python plot_s6_canonical.py canonical-s6-ranks.json canonical-s6-curve.png`.

### EXP-0370 non-focal observer startup control

The first 12-pose launch retained a comparison against an in-run stock lane although the adapted collector runs a single observer. It stopped before native measurement. The emitted observation and scene parameter fields match the accepted archived controls. The repaired collector uses the sealed archived reference and permits only the eight known undefined observer optionals that are absent in the archive, without changing frame selection, renderer or the exact geometry verifier. [Startup receipt](nonfocal-startup-failure.json)

### EXP-0372 native near and outer S6 mechanisms separate

The repaired single observer completed the full canonical history and captured the 12 registered poses. Same-pose inward and outward geometry, native stage words and retained ranks agree exactly on 34,304 strict pixels for centres 33/56 and 36,096 for centres 15/74. All four overlapping poses retain exact archived images and observer words on common support. With this run's current pressure history, whole-frame p95 is 0.233132. The two selected inbound ratios are 0.233280 and 0.175981.

| Pair | Strict composed scene curvature | Strict area-converted foreground curvature | Strict composed scene minus foreground |
| --- | ---: | ---: | ---: |
| Near 33/56 | +1800.17 | +1539.50 | +260.67 |
| Outer 15/74 | +110.55 | +1.82 | +108.73 |

Entries sum the three native linear bands. The near foreground accounts for 85.5% of strict composed curvature. The combined fast-point bound spans the observed near foreground, so absolute attribution within the foreground is unresolved. At the outer pair the foreground accounts for 1.65% of strict composed curvature. The remaining term is localized to composition relative to the raster deposit and may contain multiple optical or sky terms. It does not isolate a source or shader branch. The strict mask excludes actual overflow and any retained deficit. Outside support contributes +9.06 to the inward outer scene, so pressure alone cannot explain the outer event. Next separate actual stock compose inputs at the outer pair. [Verified native geometry and stage sums](nonfocal-witness.json)

Run `python3 -B verify_geometry.py CAPTURE EXP0324_ARCHIVE` in the archived EXP-0372 packet. The launcher seal is `74b0cd369eaf51fa8dcd6126b9bfcca0deb1a6e5467a33e241c865693c36e473`.

### EXP-0373 spatial concentration of the composition residual

The top 100 absolute residual pixels carry 85.38% of the absolute composition curvature at outer centre 15, versus 44.60% near centre 33. At centre 15 the residual sums to +108.73 after cancellation between positive and negative features, with one pixel reaching −83.12. The figure shows a sparse, compact pattern outside the central pressure exclusion. Near centre 33, the foreground raster visibly reproduces the broad structure of the composed curvature. These are pressure-free numeric diagnostics at native 256×144 continuity sampling. Gray blocks indicate excluded support. The compact spatial structure motivates isolating the external foreground-star term while keeping the stock raster and every other compose input fixed. It does not identify stellar sources. [Stage figure](rosse-s6-stage-curvature.png) · [Spatial statistics](rosse-s6-stage-curvature.json)

Regenerate with `python plot_s6_stage_curvature.py PACKET CAPTURE /tmp/stage-curvature.png` using the EXP-0372 packet and accepted capture.

### EXP-0376 · Exterior foreground composition

The accepted shader consumed the same resident raster inputs across three direct
compose passes at each of six outer poses. The observer held a float32
foreground-star amplitude at stock, set it to zero, then restored the exact bit
pattern. Native stock and restore images, UBO, foreground and transmission
controls were exact. The exterior weight was 1, internal stars were zero and
the unchanged deep-field flag retained the dust predicate.

At both mirrored centres the same 36,096 pressure-free ranked pixels gave a
signed linear RGB curvature of +110.54793 at stock and +8.05412 with external
stars disabled. The isolated term, +102.49381, explains 94.27% of the signed
composition residual. Absolute curvature was 1649.03532 at stock and 99.55301 in
the diagnostic arm. See [verification](mw-compose-verification.json). The
native packet and raw evidence are archived locally under
`datasets/splat_realism_bench/iteration17/EXP-0376`. This local attribution
motivates investigation of shell sampling and leaves the accepted renderer and
full-path S6 score unchanged.

### EXP-0377 · Detector aperture and field of view

A separate native Codex context reproduced the EXP-0376 verifier byte for byte.
For the three unique held views, the stock CPU shell replay reproduced the
strict curvature within 0.000019 RGB sum. Exhaustive fixed-world membership
yielded identical stock CPU pixels. The [spatial summary](mw-spatial.json) places
90.35% of the isolated absolute curvature in 100 pixels and 23.42% within a
16-pixel detector rim.

[Integrating the existing core over detector pixels](mw-aperture-screen.json)
reduces strict curvature from +102.494 to +76.764. The 32 stars staying in
frame move from +33.561 to +0.555. Three physical field-of-view exits contribute
+76.119 after integration. Retain those exits when testing a candidate. The
local shell packet under `datasets/splat_realism_bench/iteration17/EXP-0377`
contains the source replay and raw-reference bindings.

The [compact phase trial](aperture-phase-screen.py) evaluated 144 subpixel phases
at each of three supports. See [phase errors](aperture-phase-screen.json).
Two samples per axis left up to 5.37% integrated flux error versus the
48-node reference. Four left up to 0.074%. The trial supports screening an
offset- and support-aware aperture approximation. Exact full-resolution optics,
native performance and path-wide continuity require their own validation.

### EXP-0380 · Compact aperture lookup screen

A native specialist context tested a CPU implementation of a 56,592-byte R16F
table at the frozen 256 × 144 compact PSF footprint. It used mirrored bilinear
offset lookup and linear support interpolation. The maximum held frame
relative L1 error was 0.064% against converged direct integration. Across
144 subpixel phases and six support radii, maximum full-source flux error
was 0.099% and maximum clipping error was 0.077% of full-source flux.
[Held results](mw-aperture-lut-held.json) · [Phase results](mw-aperture-lut-phase.json)

The proposed native trial needs frame-wide opt-in for the validated compact
Mode A exterior foreground path and proven square-overlap source discovery.
Require bit-exact stock controls for full-resolution optics and all opt-outs.
Native error, compute cost and path continuity remain open. The complete CPU
packet is archived under `datasets/splat_realism_bench/iteration17/EXP-0380`
with seal `5d532c40ebdea577e66d648d57ab78946aa893a8bdecc8353238f65cbc670436`.

### EXP-0383 · Native aperture observer stopped before physical validation

The first sealed aperture replay completed six held sideband captures. A
separate verifier confirmed stock, compiled-disabled and restoration image
hashes, and the stock and candidate MW-off image hashes, for all six.
The mandatory full-resolution opt-out stopped the run before numerical
acceptance with `No real full-resolution linear residency`.

The full-resolution observer had awaited the renderer outside the viewer's
render lock, leaving the display loop able to replace the resident uniforms.
The failed receipt does not identify the changed word. The observer-only
repair uses the accepted public API lock and preserves the original
comparison and shader bytes. Native validation of the repair is pending.
The original receipts and repair diagnosis are archived under
`datasets/splat_realism_bench/iteration17/EXP-0383`.
