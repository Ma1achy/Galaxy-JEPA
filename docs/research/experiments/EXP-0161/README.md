# EXP-0161 · Root-only H II positivity at the held 48× anchor

This DEV diagnostic extends EXP-0157 at 5× to the independently recorded EXP-0120 literal 48× pose. The pinned native probe uses d631bc2940c8a1af40611be3ca93ebc0e11505b6, spiral seed 628, the same 22° camera centre, a 1280-pixel raster, and no explicit camera foreground stars. It uses WFC3 F657N in two slots and ACS F814W in the third. The fixed background keeps donor 3418 family-off as specified by the prior probe. The tested H II emitter occupies slot 3106. No production source or HOLDOUT data changed.

## Native identity and fixed-profile calibration

The unmodified probe recovered slot 3106 with packed seed 50460, projected phase 3373310306 and half detail 15688 (1.3203125). Its projected size code 151 gives main log₂ profile 9.4375. The second, effective faint profile is the f32 fallback 5.400000095367432. At 5× the main profile was 6.125 with the same fallback. An independent coverage check found the signed root footprint entirely within the 5× viewport (x 577–665 and y 537–757, with zero nonzero perimeter pixels). At 48× it touches both vertical image limits (x 35–885 and y 0–1279, with 1,275 nonzero perimeter pixels). The changed effective profile and viewport clipping prevent attributing the measured change to zoom alone or comparing entire-root emergent totals across poses.

The same EXP-0150 truncated-Gaussian intrinsic support (q ≤ 11.2) and held CPU procedure calibrate those two verified profiles. Maximum held relative errors across both profiles and bands are 0.0922% for the assigned positive intrinsic target and 0.0150% for signed-legacy compatibility. These are distinct targets. The shader applies the signed compatibility factors 0.844668/0.900875 for F657N and 0.833947/0.895546 for F814W at the main/fallback profiles respectively. No viewport totals enter the calibration.

## Intervention and controls

The lean shader diagnostic changes only slot 3106's emission with a slot, phase and detail guard. Separate signed native frames capture disabled-far, stock, root-removed, positive root floor, intrinsic-compatibility scaling and restored stock. The capture passed all expected archived stock/background, disabled, restoration and total tau byte checks. SHA-256 checks of transmission and overdraw also matched throughout. There were no failed controlled-capture gates at this anchor.

Root signals are signed differences against the independently captured root-removed frame. For both bands the floor image is exactly the pixelwise maximum of the independently captured stock and root-removed frames. The compatibility output is checked against a union of the two prescribed profile scales by assigning a scale jointly across the two bands based on the closest match. This check cannot establish the original per-pixel branch identity. On 66 archived and nearby trace pixels, each band contains 48 differences below −10⁻⁵ and 18 above +10⁻⁵. Floor zeros the negative differences and preserves the positives exactly.

| Outcome | 5× F657N | 5× F814W | 48× F657N | 48× F814W |
| --- | ---: | ---: | ---: | ---: |
| Floor additivity relative L1 | 0 | 0 | 0 | 0 |
| Compatibility scale-union L1 / isolated positive root | 3.899×10⁻⁷ | 2.188×10⁻⁶ | 3.744×10⁻⁷ | 1.447×10⁻⁶ |
| Compatibility scale-union L1 / whole signed raster | 5.869×10⁻¹⁰ | 2.343×10⁻¹⁰ | 1.598×10⁻⁸ | 9.225×10⁻⁹ |
| Stock root / whole signed stock flux | 0.131646% | 0.009267% | 3.592760% | 0.533124% |
| Floor flux change / isolated signed stock root | +14.328% | +15.558% | +18.823% | +19.593% |
| Compatibility flux change / isolated signed stock root | −2.402% | −2.566% | +0.373% | −0.258% |

The inspected native crop shows that both corrections remove the negative patches and retain the positions of positive rims. Compatibility also reduces intensities on those rims. The three root panels share a signed asinh stretch within each row. The right column has a separate symmetric difference stretch as recorded in figure-metadata.json.

## Decision

Hold as a verified root-only diagnostic. The fixed intrinsic compatibility correction yields a smaller absolute in-viewport projected total change at 48× than at 5×, and the F657N change reverses sign. Thus the intrinsic numerical target can pass while projected photometry remains pose dependent. A selected root and two poses cannot establish the population behaviour, a physical recombination budget, Hα line closure within blended F657N, attenuation accuracy, or performance of a production implementation.

## Replay and evidence

Copy the unmodified EXP-0120 probe into `probe/web` with its original locked dependencies. Recover `trace-manifest.json`, `reference-manifest.json`, `trace-pixels.json`, `floor-attribution.json` and `packed-seeds.json` from the exact archived prior witness. The profile runner records identity before the source patch. The native run uses Chrome WebGPU with ANGLE Metal and fixed frame scheduling. The CPU code uses the existing NumPy, SciPy and Matplotlib environment. Set `EXP0150` to the prior calibration archive.

```sh
shasum -a 256 -c manifest.sha256
cp profile-runner.mjs runner.mjs
bash run-attribution.sh 5351
EXP0161="$PWD"
(cd "$EXP0150" && python refine.py --slot 3106 --phase-seed 3373310306 \
  --profile 9.4375 --profile 5.400000095367432) > "$EXP0161/calibration-3106.json"
python stage-lean.py
cp lean-runner.mjs runner.mjs
bash run-attribution.sh 5351
OPENBLAS_NUM_THREADS=1 python analyse-lean.py > lean-analysis-replay.json
cmp lean-analysis.json lean-analysis-replay.json
MPLBACKEND=Agg python figure.py
```

Use clean copies of the original sources on repeated staging. The lean native capture ran once. Its analysis replay was byte-identical. The six full-size buffers are retained in the private scratch archive `/tmp/rosse-exp0161.B2rgn9/raw-compressed/` (112 MiB). Each gzip stream was decompressed and compared byte-for-byte against the source readback. The raw and compressed SHA-256 inventories are separate and the large arrays stay outside Git.

[Matched native signed crop](signed-root.png)

The archived compressed inputs are in the ignored `positive_hii_root_48x` dataset directory. [EXP-0164](../EXP-0164/README.md) adds a shared-angular-footprint control.
