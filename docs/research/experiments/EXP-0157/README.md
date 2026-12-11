# EXP-0157 · Root-only signed H II transfer at the calibrated 5× pose

Iteration 16 DEV diagnostic. Uses the pinned EXP-0120 native control on seed 628 at the original 5× literal orthographic camera. The exact observed macro slot is 3106 with packed seed 50460, native phase 3373310306 and half detail 15688 (1.3203125). Native projected code 98 means main log₂ profile 6.125; the outer profile falls back to the exact f32 value 5.400000095367432. The original donor 3418 family-off camera state is the fixed background for the root test. Slot 3106 is a separate emitter. No production source or HOLDOUT changed.

## Experiments and controls

1. Re-read the exact EXP-0120 stock, family-off, trace and restored states. The unmodified profile trace preserved stock and attenuation and found slot 3106 as the strongest negative H II source in five of the twelve previously selected rays. Use EXP-0150's truncated-Gaussian held CPU calibration only for the two verified native profile values. The source's assigned intrinsic target and signed-compatibility target remain separate and both pass the 1% fixed-profile check in calibration-3106.json.
2. The initial rich variant added explicit per-root output trace registers. It changed the disabled far RGB hash from 43dc4c40… to b5611ddb… and was rejected before candidate rendering. The failed source and error log are retained. This attempt stopped before copying a raw disabled frame, so no output difference is asserted beyond the unequal hash.
3. The lean variant reuses the existing accumulator and native floor operation, and adds no per-pixel trace register. It captures signed stock, target emission removed, root floor, root compatibility correction and restore, under identical packed positions, source visibility and optical transport. It gates the disabled far and archived 5× stock/family-off/restored RGB hashes before interpreting candidate outcomes. All whole-frame raw tau bytes and transmission/overdraw hashes remain exact. The lean disabled far raw readback and all signed intervention buffers are retained locally by hash.
4. The target's direct contribution is obtained by signed frame difference against its independently captured emission-removed complement. The floor gate compares full signed output against pixelwise max of the *separately captured* stock and removal RGBA RGB, and is exact. The compatibility superposition test checks the positive root from the floor against either of the two prescribed per-profile factors, selecting one profile jointly across both bands. It has no raw per-pixel profile-ID readback or separate direct-root framebuffer, so it does not prove per-pixel profile provenance. The signed "root plus complement" identity alone would be algebraically trivial with root-by-subtraction.

## Measurements

| Measure | F657N | F814W |
| --- | ---: | ---: |
| Whole signed floor superposition relative $L_1$ | 0 | 0 |
| Compatibility scale-union superposition $L_1$ / full signed raster | $5.869 \times 10^{-10}$ | $2.343 \times 10^{-10}$ |
| Compatibility scale-union superposition $L_1$ / isolated positive root | $3.899 \times 10^{-7}$ | $2.188 \times 10^{-6}$ |
| Root-only floor flux change / full signed stock | +0.01886% | +0.001442% |
| Root-only compatibility flux change / full signed stock | −0.003162% | −0.0002377% |
| Root-only floor flux change / isolated signed stock root | +14.328% | +15.558% |
| Root-only compatibility flux change / isolated signed stock root | −2.402% | −2.566% |

The full-raster scale-union gate passes the proposed $2 \times 10^{-6}$ comparison. The isolated positive F814W residual is slightly above that number. The 98 diagnostic pixels consist of the archived witness points and predetermined near neighbors. Per band, 80 root differences are below −10⁻⁵ and 18 are above +10⁻⁵. Floored differences exactly zero the former and preserve the latter. Compatibility stays nonnegative and applies the two predeclared factors. For small positive differences, division after cancellation makes individual trace ratios noisy. The main/faint-fallback pairs are F657N 0.853565/0.900875 and F814W 0.843049/0.895546. The per-pixel scale-fit statement applies to their union.

The 81-pixel matched signed crop centers the strongest negative F657N root pixel. Floor and compatibility remove the blue negative patches while retaining the brighter filament positions. The compatibility difference dims some already positive rims while correcting the negative pockets. This is a synthetic, selected root and an isolated diagnostic; it provides no measured physical recombination luminosity, native kinetic law, transfer accuracy against observations, or production performance evidence.

**Decision.** The lean root-only repair disproves the need for a whole-frame brightness clamp and isolates its consequences. Even with independently validated intrinsic compatibility, the native midpoint emergent root is about 2.4–2.6% lower at this pose. Do not promote from this single-view diagnostic. A held larger-scale anchor should verify whether the effect survives the role, effective profile and background controls.

## Replay and archive

The exact prior EXP-0120 probe web tree must be copied into `probe/web`, with its original locked dependencies. Use the archived `trace-manifest.json`, `reference-manifest.json`, `trace-pixels.json`, `floor-attribution.json` and `runner-floor.mjs` from EXP-0120. The 5× readout used stage-readout.py (then saved as profile-runner.mjs). Restore the original two source files before running stage-lean.py; the supplied runner.mjs is the lean capture driver. Use local native Chrome ANGLE Metal with filesystem output confined to scratch. The CPU calibration and figure need the established NumPy/SciPy/Matplotlib environment.

```sh
shasum -a 256 -c manifest.sha256
python stage-lean.py
bash run-attribution.sh 5347
OPENBLAS_NUM_THREADS=1 python analyse-lean.py > lean-analysis-replay.json
cmp lean-analysis.json lean-analysis-replay.json
MPLBACKEND=Agg python figure.py
```

The full-size signed buffers are compressed in the ignored `positive_hii_root_5x` archive. Decompress them in scratch before the numerical replay. The failed-rich patch uses `git apply --unidiff-zero`. The prior EXP-0120 raw manifests stay local. raw-sha256.txt records every signed buffer. The archived hash and reference gates, exact current scripts, calibration, part-wise raw trace results, rejected branch source diff and matched image are tracked in the manifest. This native witness ran once after the rich failure. Its numerical reduction replayed byte-for-byte.

[Matched native signed crop](signed-root.png)
