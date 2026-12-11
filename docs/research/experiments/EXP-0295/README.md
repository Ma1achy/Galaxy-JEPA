# EXP-0295 · Where the relocated dust changes the optical image

**Result** · In the archived native hold, moving dust brightens the old ring crests and darkens their shoulders by more. A matched smooth macro-only reference recovers that sign pattern through a redistribution of projected dust column. It does not reproduce the magnitude of the native response or quantify the effect on native point stars.

## Native result

Verified all eight raw RGB and census files by digest, rederived actual overflow from cursor and cap, and reproduced the published signed flux outside union tiles 41, 69, 71 and 713. Repeat pairs, including the active t10 no-op, agree bitwise outside their paired pressure masks. All fixed regions partition the remaining 199,680 pixels. Percentages below are signed additive contributions relative to the mean absolute flux of both full masked images, in F814W/F657N/F555W order.

| Frozen region | Pixels | Dust-only minus legacy |
| --- | ---: | --- |
| Ring crests | 10,361 | +2.05% / +2.50% / +3.09% |
| Ring shoulders | 34,588 | −5.33% / −6.17% / −7.50% |
| Core below 16px | 523 | −0.16% / +0.13% / −0.16% |
| Other lower host | 48,896 | −0.72% / −0.79% / −0.89% |
| Remainder | 105,312 | −1.81% / −2.16% / −2.70% |
| Whole non-pressure frame | 199,680 | −5.98% / −6.48% / −8.16% |

Total positive pixel gains are +8.72%/+10.22%/+11.15%, while negatives total −14.69%/−16.70%/−19.30%. The figure's old dark comb and the treatment's less coherent arcs match these opposite-signed regional responses. Additional emitting-population movement in combined minus dust-only produces small net offsets (+0.06%/+0.37%/+0.11%) while crest losses, shoulder gains and L1 of 5.45%/9.03%/7.78% show substantial redistribution. These are image differences at fixed apertures. They do not determine which stellar class provided the change.

As an exploratory stricter mask, exclude every tile where either native pool was budget-thinned in a t0 arm, plus the originally excluded pressure tiles. The seven-tile union (41, 69, 70, 71, 685, 713, 714) leaves 198,912 pixels with net −5.12%/−5.80%/−7.22%. The direction persists without quantile thinning under this fixed observer. Geometry-dependent actual support and shade cutoffs may still differ between arms.

## Bounded matched transport

All 72 fixed pixels are unique and use the archived 404-angle common support. The comparison decodes the actual two 13,563-record macro arrays. Only position bytes of 4,193 dusty macros differ. Their equal residual digest also matches 64 zero bytes per macro. Their projected displacement is 5.84px RMS and their view-depth displacement is 0.068 model units RMS. The archived optical LUT is rebuilt by the pinned source and equals the native float32 digest after converting one Node negative zero to positive zero. This leaves the coefficient numerically equal. Its V-extinction factors are 0.62016, 0.80096 and 1.04552.

Every dust-emission macro evaluates to zero direct emission in these particular optical bands under the archived LUT. All moved records have positive opacity. Because native raster inscattering is off in this observation, directly moving dust self-emission cannot supply the optical crest brightening. Dust in any wider band or with scattering enabled needs a separate check. The optically thin macro ray sums are exactly equal across arms on these prescribed pixels.

| Macro-ray closure | Full flux difference vs its own off arm | Projected component, averaged over both depths | Depth component, averaged over both projections |
| --- | --- | --- | --- |
| Thin sum | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Centre-ordered whole-column slab | −18.39% / −19.20% / −22.61% | −18.14% / −19.10% / −22.54% | −0.25% / −0.10% / −0.07% |
| Continuous emission-absorption | −20.67% / −22.49% / −27.36% | −20.44% / −22.34% / −27.14% | −0.23% / −0.16% / −0.22% |

The continuous arm integrates extended emissivity against the observer-side Gaussian optical column using the analytic foreground CDF and a 4,096/8,192-interval Simpson check. Largest relative grid change in any ray-band is 3.32e−10. The depth-only arm preserves every full column and moves opacity relative to emission. The projected-only arm moves the ray's intersections while preserving centre depths. Its crest mean V column falls from 2.72 to 0.91 while its inner shoulder mean rises from 0.19 to 2.03. This mechanism reproduces widening and partial redistribution of the opacity patterns without requiring native centre reordering. The two closures return different magnitudes, so the smooth reference does not isolate numerical error in native transport.

The sampled macro population has zero point archetypes. The actual camera-base and dynamic point orders, LOD weights, shading thresholds, turbulence, photometric support and optical overlap are absent from the CPU proxy. Even fixed native stellar positions can receive changed foreground attenuation as dust moves. The proxy deliberately uses unit macro weights, the renderer's smooth Gaussian normalization, a bounded transverse tail and no native support taper or transmittance-dependent shade gates. Its 72-pixel percentages should not be compared to the full native frame's percentages as estimates of the same quantity.

## Next native isolation

For the same fixed regions and rays, first read existing pass-5 RGBA and foreground transmittance buffers rather than the current planar RGB export. The A channel is accumulated V depth and the second target contains RGB transmittance and overdraw. Then record source-group emission, self attenuation and ordered foreground product for the admitted ray terms in an opt-in observer. Keep unchanged native culling, membership, material and shader gates for the A/A check. Include a bounded shadow evaluation of terms normally culled by opacity so changes in transmission can be distinguished from changes in which terms ever reach accumulation. Read diffuse, H II/cluster and point-group ledgers separately. Add projection-only and view-depth-only dust positions as separate pinned fixture arms, with native RGB A/A and explicit A/B support measurements before assigning a signed physical share. A global dust toggle would alter cull and admission and cannot supply that isolation. This experiment did not launch that pass.

Relevant source anchors in the exact EXP-0294 candidate are `web/src/shaders/photometric/tile-cull-count.wgsl` at lines 159–207 for spectra and 535–564 for Gaussian normalization, `web/src/shaders/photometric/tile-radiative-raster.wgsl` at lines 304–319 for the point foreground product and 402–507 for volume transfer, and `web/src/shaders/photometric/splat-types.wgsl` at lines 563–573 and 629–636 for depth keys and budgets. The input archive supplies the native hash manifests, comparison figure, packed macro arrays and fixed annular geometry.

## Replay

From this packet, run `PYTHON_BIN=/absolute/path/to/python sh run.sh /path/to/EXP-0294 > reproduced.json`. Python needs NumPy and SciPy. The explicit input root can be the intact synthetic archive at `datasets/splat_realism_bench/iteration16_takeover/EXP-0294` in the active worktree. The wrapper verifies the archived evidence manifests, runs the three tests and uses this packet's preserved `spectral-lut.json`. It has no browser, build or scratch-path dependency. `python attribution.py /path/to/EXP-0294` runs only the input/hash checks and analysis, with an optional `--lut` override. None of these commands writes into the input directory. Byte replay was checked on the local NumPy/SciPy and BLAS setup. Very small floating-point differences can vary across platforms.

To regenerate the preserved LUT separately, use an exact EXP-0294 source tree whose shader and candidate source manifests pass. Set `SOURCE_ROOT` to that tree and `ARCHIVE_ROOT` to the data archive. From this packet:

```sh
"$SOURCE_ROOT/web/node_modules/.bin/esbuild" spectral-lut.ts \
  --alias:pinned-native-spectra="$SOURCE_ROOT/web/src/photometric/spectra.ts" \
  --bundle --platform=node --outfile=/tmp/exp0295-spectral-lut.cjs
node /tmp/exp0295-spectral-lut.cjs "$ARCHIVE_ROOT/fixture.json" > regenerated-lut.json
cmp spectral-lut.json regenerated-lut.json
```

The original computation read the isolated EXP-0294 candidate in scratch. It used no live source changes, GPU, or protected inputs.
