# EXP-0181 · Isolating phase identity from tile admission and transport

Read-only follow-up to EXP-0176. Plan pin is clean Rosse 38dcdd0400834ca3c8f740bd60c82872de5ed564. The existing dirty working-tree variant changes both the phase argument and tile rank and is outside this single-mechanism test. This record proposes a native diagnostic. No native candidate or GPU test has run.

## What source and packed data establish

The clean cull shader computes the u32 phase word as

\[
h(s,i,g)=s\mathbin{\oplus}(747796405i+g)\bmod 2^{32},
\]

where the packed source seed is \(s\), the absolute splat-buffer index is \(i\), and the scene seed is \(g\). The uint is bitcast into the projected row and recovered by uint bitcast in raster shared storage. The three phase coordinates come from the successive integer scrambles in phase_from_seed_u32. Because the multiplier is odd, distinct indices produce distinct phase words at fixed seed and scene. The resulting sample phase controls H II texture coordinates, wall and cavity directions, emission structure, spectral zone and PDR optical depth. The same cull phase feeds several material branches. A broad change would rephase more than ordinary H II.

Camera ordinary H II packed seed_id comes from cellHash + 900 + source ordinal. It persists for byte-identical rows independently of their later upload index. It is a 32-bit stochastic writer seed, and none of these source paths guarantees a globally unique physical object identity. The macro H II seed assignment and hierarchy-generated seed assignment follow different source-local rules. The test should start with the ordinary camera H II archetype and exact detail, not all provenance codes.

The included CPU audit evaluates all 8,592 ordinary H II occurrences in 21 exact EXP-0176 camera payloads. Every occurrence changes phase under the existing experimental replacement \(i=s\). Of 2,252 distinct packed-row SHA identities, 1,685 have more than one stock effective phase across archived frames. No tested frame exhibits differing ordinary packed identities with the same seed or differing seed IDs with colliding candidate phases. This observation is bounded to sampled ordinary rows. For scene seed 628 the experimental substitution does constrain every resulting phase word to low bits 00, since 747796405 ≡ 1 mod 4 and the scene seed is 0 mod 4. The stock phase words exercise all four low-bit values in every frame. This establishes bit-domain restriction, not visible bias or a collision in the sample.

The clean tile-prefix stage uses primitive index in its admission rank. Tile Sort uses index as equal-depth tie break. Physically moving a live root can therefore change admission or compositing order independently of phase. The dirty worktree also changes tile rank as part of the same patch. A phase test must hold logical root order and admission stable before interpreting raster differences.

## Fixed diagnostic arms

Pin toolchain, GPU adapter, dimensions, camera, band LUT, sensor settings, warp texture, LOD weights and packed inputs. Lock render scheduling. Use one selected ordinary H II row and then several independent selected rows as separate fixtures. Include a positive background source at a distinct quantized ray depth behind the root to make attenuation changes measurable. Keep representative cameras and component masks independent of the candidate images.

1. **Unmodified A/A**. Capture twice from clean sources with identical inputs. Verify projection bytes, phase word, tile admission, sorted logical order, signed RGB, tau and overdraw.
2. **Instrumented disabled A/A**. Add a late cull-only phase override with disabled pass-through. Compare to the unmodified baseline byte-for-byte, including projected record and render-restoration hashes. A codegen-induced disabled mismatch blocks attribution. Use bitcast u32 at every phase readback and verify phase sentinels, since some u32 patterns represent nonfinite floats.
3. **Virtual index swap with fixed physical layout**. At one selected H II record only, feed an alternate phase index into the stock hash. Every actual registration, bound, rank, tile list and sorted slot remains fixed. Include a no-op override of the original index. Prove equal raw projection records outside the phase lane, equal admission/order, exact default and restoration. A signed RGB or tau difference in this arm isolates a real appearance consequence of rephasing. It is not a quality improvement by itself.
4. **Physical swap with reference-slot phase retained**. In a controlled fixture move the entire root record, LOD weight and residual settings between two predeclared legal buffer indices, with the other slot inactive. Keep all live sources at distinct supported quantized depths and the tile below capacity. Re-map readback indices to logical fixture names. Require identical admitted logical sets, weights and sorted order, bit-identical non-phase projected attributes and exact reference phase when overriding the phase index back to the original slot. Demand byte-identical signed RGB/tau/overdraw to the baseline under this reference-phase override. If any geometry, ordering or admission gate changes, the physical swap cannot attest phase isolation. A fixed logical-list diagnostic can be used as a separate test if stock permutation cannot satisfy these conditions.
5. **Stable seeded phase**. Compare physical layouts A and B with the same predeclared stable key, using an ordinary-H-II-only override. Demand identical phase and byte-identical A/B output for the exact same underlying scene. Separately compare with unmodified stock A to quantify intentional reseeding. Include an exact CPU/GPU integer oracle for the substitution and a separately named hash-mixer variant, if tested. Do not conflate the A/B invariance result with stock image preservation. Retain signed and optical-depth changes in F657N/F814W, projected size/fallback choice, representative pixel traces and a common-stretch crop. Profile and optical-depth changes caused by phase itself are measurements. Before interpreting them, separately verify that the opacity equation and all non-phase inputs were identical.

Native full-scene follow-through should repeat the virtual override at archived phase-turbulence hotspots with selected rows explicitly admitted. Normalized calibration is an additional intervention and must remain disabled for these identity arms. Keep any tile-rank change, new ID scheme or actual cache work outside this comparison.

## Performance and interpretation

A stable effective phase could improve reuse of intrinsic normalization profiles across slot movement. It cannot reduce the one-time cost shown by EXP-0176 or widen the scientific accuracy regime on its own. Before proposing cache integration, count distinct effective phase/calibration keys, repeated bytes and invalidations at archived poses, record root arrivals/departures, and compare measured build and lookup work at identical rendering budgets. A defensible key must account for effective phase, detail, shell/texture/calibration version and mathematical support. Quantify collisions in a broader representative corpus and distinguish duplicate packed content from genuinely duplicate physical identity. Any schema intended to define persistent identity should be explicit about scene, hierarchical and material namespaces.

One reference-slot override can preserve a chosen legacy view and simultaneously make that specific witness stable. The stock formula gives different phases to that same packed row at other slots, so no single stabilized phase can preserve all previous views. The research decision depends on actual cross-view consistency, visual changes and performance, with frozen acceptance and scientific requirements applied independently.

## Reproduce the CPU evidence

```sh
python audit.py /path/to/EXP-0176/camera-packed.json > replay.json
cmp audit.json replay.json
```

[EXP-0176 source and camera custody](../EXP-0176/README.md)
