# EXP-0327 native F657N redshift replay

Pinned tracked baseline `ffbedbe08fc6c791b4fd5591fb05ea4c82af148c`. Treatment is the isolated consumer patch `f657n-sidecar.patch`, including the exact sidecar with SHA-256 `b1efb29ba73d5b5d23ec932021763db5945a4ecbca76cac0da19d25dcafe99c2`. The only native production-module difference is the nebular interpolation branch and JSON import in `web/src/photometric/spectra.ts`. Both pinned builds use clean tracked renderer source. No inherited uncommitted renderer overlay is sampled.

## Fixed geometry and requests

`fixtures.json` fixes two synthetic DEV cameras and physical recipes independently of the output. The off-knot fixture is spiral seed 19895 at redshift 0.023. The exact-knot fixture is barred seed 83179 at redshift 0.025. Each uses a 256×256 literal orthographic viewport, authored per-scene pose and dust, 100 Mpc observation distance, and the same camera, material, and source settings in both builds. No real observations or HOLDOUT are accessed. Acquire the following six rasters for the control, pass the offline control gate, and then acquire the same six for the candidate:

1. Interior F657N in all three channels.
2. Interior F814W, F555W and F438W.
3. Interior mixed F814W, F657N and F555W.
4. Interior F657N in all three channels, repeated after both prior band switches.
5. Exact knot F657N in all three channels.
6. Exact knot F814W, F555W and F438W.

Contexts are independent between the two physical scenes. Chrome gets early RAF stubs, frozen live state, explicit camera/material/observation controls and the canonical linear readback at `raster` stage. The fixture disables camera/sky foreground, lensing, volumetric scattering and detector effects. Result measures are linear response of this renderer and filter table. The test omits PSF convolution, display transform, measured instrument exposures and empirical galaxy validation. F657N raster values include available continuum and transfer alongside nebular emission.

## Recorded data and decisions

- Record detector uniforms, source and observation state, active/procedural counts, macro/residual/base source hashes and host LOD weight digest. Require exact physical/camera/observation equality between arms and exact source/camera equality during band switches. Dynamic camera stars are disabled. The source custody does not include independent GPU reads of all hierarchy records.
- Read all 1,324 uploaded LUT words through a separate compute pass reading the existing storage buffer. Preserve full native LUT and exact host cache digest. Node's canonical `compileBandLut` predicts exact digests. Expect 120 changed LUT words for interior mono and 40 for interior mixed, confined to the F657N nebular classes, with exact continuum, dust, and other LUT words. Broadband and exact-knot controls must match stock entirely.
- Read every 16×16 tile's count bins and retained cap. Require each total eligible count to equal its cap and fit the tile/atlas limits. This specifically detects pressure or discarded counts at the prefix cap. It does not identify packed tile memberships or scan cursor equality. Report exact between-arm native count equality separately. A lost equality leaves only a coupled response with culling/transport as plausible contributors. Even if counts agree, equal counts alone cannot prove membership identity.
- Read the complete standard `raster` output and the same central 128×128 native foreground emission and transmission crop. Require bitwise broadband and knot control equality in these buffers and full same-arm interior mono repeat. Require monochromatic output channel agreement and a measurable interior F657N response. Report RGB flux changes and exact differing pixel counts, radiance relative L1, and native emission/transmission response. If mixed broadband image channels differ while their LUT lanes are exact, report the coupling and preserve the broadband-only results separately.
- An incomplete result, mismatch in expected native LUT signature, failed continuum-control comparison, or pressure violation rejects the matched run. Preserve partial data and logs. A nonzero response only establishes the end-to-end isolated synthetic behavior. Promotion would separately require appropriately scoped photometric, physical, performance and independent controls.

## Execution

Both isolated builds, source and asset SHA manifests, and CPU verifier checks are staged. The launcher uses two fixed loopback servers, strict browser error capture, a 160-second hard browser/verification timeout, and a 12-shot limit. Run only after independent seal review and sole GPU lane authorization:

```sh
./run-native.sh /absolute/new-output-root
```

Offline replay of saved data is `python3 verify-native.py OUTPUT/control OUTPUT/candidate`. To regenerate prospective uploaded LUT digests and replay CPU packet checks, from a scratch reconstruction with both trees, locked dependencies and unpacked test LUTs run:

```sh
control/web/node_modules/.bin/esbuild fixture-lut.ts --bundle --platform=node --format=cjs --outfile=fixture-lut.cjs
mkdir -p mock-luts
node fixture-lut.cjs mock-luts > regenerated-lut.json
cmp expected-lut.json regenerated-lut.json
python3 test-verifier.py
node check-probe.mjs
```

Hardware execution was kept unopened during this preflight.
