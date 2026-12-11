# EXP-0197 · Native downstream sentinel leakage

**Decision:** a false-emission pathway is confirmed for the manufactured LOD amplitude with positive band-LUT coefficients. This leaves production occurrence and prevalence open.

The clean 3e098556 cull and raster compute entry points ran without shader modifications. A pinned archived EXP-0193 rotated dust child supplied shape, position, angle, depth, identity, and optical payload. Its legacy and conserving amplitude words came from the actual prior WebGPU child readbacks for the manufactured faint source. The analytic comparison holds child geometry, opacity, LOD weight 0.625, camera, transfer settings and band coefficients fixed while changing exactly one 32-bit word. The emitting/absorbing dust branch retains that archived population payload. A separate opacity-only material flag and valid SSP coordinates are manufactured to exercise the otherwise applicable stellar LUT. Optical/NIR/UV/MIR coefficients come from the pinned canonical compileBandLut using the project's registered filters at 8.58 Mpc. No real matched image is involved.

Each cull run dispatches one primitive to a 64×64 native linear Mode A camera with a neutral dummy texture and zero illumination. The native raster receives the exact cull output and a deterministic single eligible index per tile using the production sorted-entry ABI. No reordering or contested capacity is possible. The control has one opacity-carrying source, no other foreground/background matter, detector or display stages, and no in-scattering or external illumination.

All 42 native case rows repeat byte-exact in independent browser contexts and devices. At fixed child geometry, cull outputs outside three flux lanes are bit-identical across the legacy, conserving, same-geometry sentinel, immediately-below-threshold and exactly-at-threshold inputs. Tile counts, bounds including the depth word, full raster transmittance including overdraw, and per-pixel V optical depth agree byte-for-byte. The inactive LOD weight yields no tiles, unit transmittance and no emission. With positive LOD weight the unchanged optical depth retains 16 tiles per case. The archived parent geometry with the canonical writer value remains an exact zero-emission absorber. There is no promotion or GPU performance result.

## Numerical results

| Material and registered filter | Amplified legacy raster sum | Conserving raster sum |
| --- | ---: | ---: |
| Absorption-only flag, ACS F814W | 1.760e-5 | 0 |
| Absorption-only flag, WFC3 F657N | 1.520e-5 | 0 |
| Absorption-only flag, SDSS g | 1.560e-5 | 0 |
| Dust emission and extinction, ACS F814W/F657N/SDSS g and GALEX FUV | 0 | 0 |
| Dust emission and extinction, NIRCam F200W | 2.333e-7 | 0 |
| Dust emission and extinction, MIRI F770W | 5.466e-5 | 0 |
| Dust emission and extinction, MIRI F1130W | 8.685e-5 | 0 |
| Dust emission and extinction, MIRI F2100W | 6.302e-5 | 0 |

These values are raw image-plane sums in native linear raster units. The report separately reverses the standard Gaussian projection normalization to estimate the culled primitive's observed nMgy band flux before raster. For the absorption-only fixture the three optical channels are 1.21e-5 to 1.38e-5 nMgy. The native image has 1,406 positive pixels per positive LUT channel. Self-attenuation, native quadrature and fixed camera sampling occur in the raster and affect its sums.

For the opacity-only flag there are positive compiled spectral coefficients in every tested band, so the legacy amplitude produces positive projected and raster output. With dust-emission routing the compiled optical and FUV coefficients vanish at the pinned population coordinates and the raster remains zero in those bands for all amplitudes. Positive F200W and MIRI coefficients give a direct nonzero dust witness. At log amplitude exactly −16 the positive LUT channels emit faintly. The adjacent smaller float32 input −16.000001907348633 yields zero. The canonical −22 sentinel and conserving −23.974376678466797 values are also zero. The legacy value −13.745160102844238 produces nonzero flux wherever the used LUT coefficient is positive.

The CPU oracle independently interpolates the pinned compiled LUTs and uses float64 mathematical softplus as a spectral check. The tolerance is 6.5% near the legacy single-precision cutoff where log(1 + exp(x)) has significant quantization. It asserts exact zero for the defined sentinel controls rather than a tolerance. Fixed colour phase and support are checked by raw integer lane comparisons.

## Replay

Extract the [verified replay archive](replay.tar.gz), SHA-256 `8e544816c14ae8390d5ca3893f2220af7cb146c9e4e7b5d75a73afe7accc8b0b`. [Quantitative result](report.json) · [Fixed native fixture](plan.json)

Use the included pristine shader and spectral sources. The optional first command recovers the same fixtures with the EXP-0193 reproduction archive, and requires Node/esbuild. The frozen fixtures and compiled LUT buffers are also included. Chrome with a native WebGPU backend and the Rosse Web Playwright dependency is required.

```sh
node fixtures.mjs /path/to/EXP-0193 /path/to/rosse/web > plan.json
bash run.sh /path/to/rosse/web
python oracle.py > report.json
```

Raw buffers and their SHA-256 hashes are included. Both fixture generation and analysis reproduced the reported bytes independently of the native repeats. No tracked files or protected observations were read or changed outside the source audit. The result does not establish which production representations encounter this amplitude boundary, what their production admission rates are, or the magnitude of any whole-scene effect.
