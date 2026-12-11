# EXP-0183 · Virtual phase-index witness for an ordinary camera H II source

Iteration DEV diagnostic, pinned to clean c6e18a66c993bb196832692fb475d18a85502afe. The scratch change affects one projected phase word. Primitive packing, spatial bounds, rank, sorting, and transport equations use the pinned implementations.

## Scene and phase identity

The canonical fixture renderer received an exact ordinary H II packed row recovered from the EXP-0115 camera CPU replay adopted by EXP-0176. The original seed-628 row occupied absolute slot 66639 at the recorded 64× pose over macro target 3364. It has packed source seed 1908519650, ordinary detail half code 15647 (1.2802734375), packed row SHA 2ea1befd… and archived effective phase 4077352365. The exporter verifies original packed frame, active weights and owner hashes using d631bc2940c8a1af40611be3ca93ebc0e11505b6 for the data. Source bytes and the synthetic diffuse probe are preserved in fixture.json.

This experiment places the exact 64-byte root row at fixture slot 0 and the diffuse probe 0.045 galaxy scale units behind it. The literal orthographic camera is newly centred on the root, with a 384² raster and main projected profile q8 104 (log₂ 6.5). It is an isolated material witness with canonical WGSL and interpolated band parameters, not a replay of the magnitude/position of the original full-scene image. F657N is duplicated as an internal spectral channel. Both published bands are signed pre-sky raster readbacks. Scattering is disabled to close the analytic two-source composition.

The stock phase at fixture slot 0 is 1908519062. A scratch-only opt-in cull marker substitutes index 66639 only in the selected root's phase expression, producing phase 4077352365. The root stays at local slot 0 in every treatment. The virtual index sentinel is restricted by pass mode, archetype, procedural provenance and exact source seed. Source LUT, root scale, both tile indices, pixel geometry, fine profile selection conditions and all other projected record words stay fixed.

## Exact controls

The pristine pinned rendering and repeated pristine capture match raw signed RGB, tau, RGB transmittance and overdraw bytes with the COPY_SRC-only renderer and its repeat. The phase instrumented renderer is byte exact in disabled, explicit original-index and restored arms. Phase substitution changes only the uint bit pattern of projected word 15. All tile bounds, per-tile admitted counts and actual admitted/sorted tuples are byte exact. The root is before the distinct-depth probe in all 372 tiles containing it. Pixel overdraw remains exact within each fixture type when switching phase. The probe-only and zero references are phase invariant. Cull-out retains stale projected words in some buffers, so the conclusion about the root-free probe comes from empty root admission and its exact raw output.

An initial clean fixture used provenance filter 0, which intentionally selects the procedural scaffold class and culled the procedural camera root. That capture is retained as initial-provenance-gate.json and made no scientific claim. The validated controls set provenance filter −1 so that both exact ordinary camera and synthetic diffuse inputs can participate.

## Native results

| Metric | F657N | F814W |
| --- | ---: | ---: |
| Integrated signed root change | −11.716% | −11.750% |
| Signed root raster relative L1 versus original | 1.44522 | 1.44520 |
| Integrated share of probe lost to the root, relative change | −10.926% | −10.982% |
| Integrated full two-source image change | −0.05301% | +0.00342% |
| Full two-source raster relative L1 versus original | 0.008332 | 0.001177 |

Integrated V-band optical depth changes by −10.5377% and its raster relative L1 is 1.71426. The union of the nonzero tau footprints fits the native viewport (x 67–332, y 51–332 inclusive). The inspected native figure shows substantial movement of the one-sided attenuating structure and of signed high-frequency emission, with shared stretches across old/alternate panels within each row. An independent inspection confirmed that the optical-depth concentration moves from a lower-right oblique footprint to an upper band and that signed emission changes distribution in both filters. The separate signed-difference column uses its own annotated scale. The table's full two-source changes are measured on the entire 384² field, independently of the displayed root and tau crop. Negative directly emitted root pixels rise from 25,693 to 28,132 in both bands. These are equations and behaviours of the current signed shader, with no positivity fix or calibration applied.

The emissive full and root-only fixtures have byte-identical tau and RGB transmittance at each phase. Full observed RGB closes to root-only RGB plus probe-only RGB times recorded transmittance with relative L1 at most 1.87×10⁻⁸. The independently zero-luminosity opacity fixture closes against its own recorded transmission times the probe with relative L1 at most 9.37×10⁻⁹. The strict cross-fixture equal-tau assumption fails because the zero-luminosity variant has lower tau in exactly those faint locations where its root overdraw was omitted. Relative tau difference is 0.1823% and 0.1976% for the two phases. Subtracting the entire opacity-only fixture from the emissive full one therefore cannot replace the independently captured emissive root. The failed equality gate is retained.

## Decision and limits

This is an exact controlled native witness that replacing phase changes visible H II emission and attenuating structure even with fixed root geometry, ordering and admission. A spatially steady cloud phase could affect cross-view consistency and caching, while adopting any new phase policy would also change existing appearances. One isolated source and two phases supply no population-level realism, GPU performance, position-permutation, scientific line-budget or production acceptance result. Actual index relocation and tile-rank changes were excluded to isolate the phase term.

## Replay

Extract the [replay archive](replay.tar.gz), SHA-256 `8ba6c50c6b72e3f0f659e00412473fdc4fd1110b1805ac6a71e438ab31cd0e34`. The full figure and manifest are in the archive. The 46 compressed native raw buffers remain in the ignored worktree directory `datasets/splat_realism_bench/iteration16_takeover/exp0183-hii-native-phase/raw-compressed`.

Export the clean `web` tree from the pinned source into `pristine/web`, `clean/web` and `candidate/web`, then link or install the pinned dependencies. Produce the fixture with the separately pinned EXP-0115 CPU archive and optional exact camera-side replay. `stage.py` adds COPY_SRC readback flags to the two instrumented trees and phase override only to candidate. Execute the three native processes sequentially with Chrome ANGLE Metal.

```sh
shasum -a 256 -c manifest.sha256
node export-fixture.mjs /path/to/EXP-0115/clean/web > fixture-replay.json
cmp fixture.json fixture-replay.json
python stage.py
bash serve.sh pristine 5375 0
bash serve.sh clean 5373
bash serve.sh candidate 5374
OPENBLAS_NUM_THREADS=1 python analyse.py > analysis-replay.json
cmp analysis.json analysis-replay.json
MPLBACKEND=Agg python3 figure.py
```

The numerical analysis replay is byte-identical. The figure used NumPy 1.26.4 and Matplotlib 3.8.3. The separate gzip directory preserves full-size raw readbacks outside Git, with SHA-256 references and decompressed byte checks.

[Native signed root and tau comparison](native-phase-preview.png) · [Native analysis](analysis.json)
