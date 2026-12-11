# EXP-0187 | Native sampler validation for true extinction voxel centres

## Result

A native WebGPU replay confirms the intended z-coordinate correction and confirms its accuracy regression with the existing sparse ray rule on the manufactured fine cloud. The correction samples the stored voxel centres correctly. It does not remove the source-depth bias of the atlas representation.

| Six signed authored rays, same textures | Stock mean abs. FUV transmission error | True-centre mean abs. FUV transmission error |
|---|---:|---:|
| Same exact-cell nodes and weights | 0.136718 | 0.131144 |
| Same five equal midpoint nodes and weights | 0.069809 | 0.192986 |

With exact-cell integration, mean absolute τV error increases from 0.066736 to 0.071984. The FUV mean changes slightly in the opposite direction, while g and F770W means worsen. With five midpoints, g mean absolute error rises from 0.034249 to 0.096608. The corrected atlas transmits 0.750714, 0.646781 and 0.478335 in FUV at depths −1, 0 and +1 cloud σ on the existing equal midpoint schedule. The independent finite columns give about 0.731886, 0.373934 and 0.191050. The two mirrored authored atlases give identical matched optical depths and transmissions for both arms.

The paired run used HeadlessChrome 158 on Apple Metal-3. Four atlas layouts contained 62 jobs. Every layout input matched the uploaded byte hash on device before and after A/B/A, and every stock output restored bit-for-bit. The second independent WebGPU device reproduced the full readout. All twelve zero-opacity rows returned exact zero τV and unit transmission. The compiler, validation scope and browser reported no errors. In 24 known interior linear and constant jobs, the maximum stock density discrepancy was 0.00039063 and corrected results were exact. The 14 direct guard jobs matched independent guard interpolation to rounding precision and verified no leakage between cascades. [Fixed-scale comparison](paired-native.png) · [Summary](summary.json)

Raw native-report.json SHA-256 is 4b71cd66b5fc387bbcb95ce05d6a8e73340e420f0607a0093c07a3c46d0df7d6. The report retains each texture's input, first-read and last-read hashes, restored stock output hashes, all three native outputs and both device runs.

## Fixed method

The fixture prepares the exact stock sampler verbatim from the pinned production shader. A second function differs only in its name and two z constants. For normalized depth u, coarse mapping changes from (29u+1.5)/64 to (30u+1)/64. Fine changes from (29u+33.5)/64 to (30u+33)/64. Coordinate, x/y clamp, cascade taper, physical opacity, coefficient order and the guard texels remain fixed. The origin, direction and band coefficients come from the retained EXP-0171 camera and ray records, with the two captured signed atlas volumes and a verified empty atlas. The structured fourth atlas encodes two distinct cascade constants in R and known positive linear fields in G using exactly representable half-storage values.

The reference for the common exact-cell arm is the union of both readers' texel transitions, absolute-coordinate taper transitions and cap thresholds. Both shaders see identical nodes and weights. Four Gauss nodes per interval integrate the degree-six basis-and-taper field analytically up to numerical error. We retain zero intervals in this diagnostic so neither arm depends on a runtime occupancy index. The fixed five-tap arm uses the existing unstratified shell-style equal midpoint rule. Independently specified affine and guard jobs take one unit-weight sample. Direct guard jobs intentionally bypass taper to examine the raw interpolation. The analytic column is held from EXP-0184.

For the same rule and mapping, maximum absolute CPU-to-device transmission differences were 0.000049 for stock exact cells, 0.000129 for corrected exact cells, 0.001428 for stock five nodes, and 0.000630 for corrected five nodes. The fixture isolates texture sampling and integration on already authored bytes. It does not test production bake, cull/count's other stratified path, shell outside-box fallback, full-scene scattering or performance. No progress toward frozen acceptance is inferred from coordinate correctness alone. No production files were changed and Chrome closed after the second device run.

## Replay

Extract the [replay archive](replay.tar.gz), SHA-256 `d61942d90c388b5b3d7aa8f828a2896b66e18e9a11181eb89ce8a4654d4793b3`. The archive includes the exact authored inputs and full native result.

From the Galaxy-JEPA workspace:

```sh
private="$(cat /tmp/rosse-exp0187-latest)"
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python "$private/prepare.py"
node "$private/run.mjs" "$PWD/.worktrees/s0-splats/web/package.json" http://127.0.0.1:5563/ "$private/native-report.json"
.venv/bin/python "$private/summarize.py" | cmp - "$private/summary.json"
MPLCONFIGDIR="$private/mpl-cache" .venv/bin/python "$private/plot.py"
(cd "$private" && shasum -a 256 -c manifest.sha256)
```

The runner uses a virtual localhost origin and fulfills all requests from scratch. It starts no TCP server or external data request. Native capture needs local Chrome/GPU execution permission. The archive retains all three raw authoring inputs, structured atlas bytes, fixed node list, validation sources and native trace. Running prepare.py is optional when replaying the already pinned node lists and shader.
