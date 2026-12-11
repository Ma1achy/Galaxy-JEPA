# EXP-0171 | GPU-authored extinction atlas and finite point rays

## Outcome

The private renderer copied the actual GPU-authored 96×96×64 RGBA16 extinction atlas after volume resolve and before cull/count. The along-arm linear raster for seed 628 was byte-identical with capture disabled, enabled twice, and disabled again. A second Chrome process with the dependency cache isolated in scratch reproduced the entire native report byte-for-byte. The two captures in each run had identical atlas and uniform bytes. The atlas had 17,159 nonzero R texels and 31,277 nonzero G texels. The six manufactured signed-eye cases also repeated exactly. All dust-disabled runs built a genuinely empty atlas.

The browser reported HeadlessChrome 158 and Apple Metal-3. Raw authored texture hashes, complete observation and volume uniform bytes, packed source input hashes, raster hashes and viewport flags are recorded. This is a diagnostic on unchanged transport algorithms. The capture-disabled arms used the same private texture allocation with COPY_SRC enabled and omitted the copy instruction.

- Along-arm raster SHA-256: 81bf5f325fc6d17af20e56c3a78f4af74ba32bc75d48d5537dd0225bb7a0b8bb
- Along-arm authored RGBA16 atlas SHA-256: 2ad7d52546116c4f61a6ea2c57331bf817fde3c22519a962fd5301123bf5fa6b
- Complete renderer report SHA-256: 144ad295123b1eee63ebfa682df29c54d5b6aa19f59cf9fef6e3f71723efdc4b
- Complete detached point sampler report SHA-256: 9f9508fe86fd8c5f073705cb6e03d26e4fe0314314d0e9eeeec6cc5446391a40

## Matched finite rays

The manufactured Gaussian cloud has packed axes approximately 0.032/0.026/0.012 h_R and V-axis optical depth 0.399902. The source moves from one depth scale in front to one behind along a fixed axis. Two mirror observers exercise opposite signs of the ray direction. The point source has one intervening absorber. All three point depths share the same authored atlas on each observer side. An isolated, stock clear raster at the same source position supplies the flux denominator. A separate compute-only Chrome fixture uploads the original RGBA16 bytes unchanged and runs the canonical sampler from EXP-0169 on the exact rays from the captured observation uniforms. There is no injection into scene or raster output.

The device reproduced all 36 detached results bit-for-bit on a second WebGPU device in the same Chrome session. All 18 clear rows were exact. For the three dusty point depths, both observer directions gave the following FUV results:

| Source depth | Stock raster flux ratio | Independent finite Gaussian | Device five equal midpoints | Device four-node cells | Device focused five |
|---|---:|---:|---:|---:|---:|
| −1σ | 1.000000 | 0.731886 | 0.624519 | 0.445965 | 0.444851 |
| 0σ | 0.142767 | 0.373934 | 0.418526 | 0.352528 | 0.351381 |
| +1σ | 0.142767 | 0.191050 | 0.248518 | 0.293665 | 0.289096 |

The stock raster exhibits a discontinuous foreground switch in this fixture. The denser atlas result preserves the monotonic finite sequence but retains bias relative to the continuous Gaussian. The focused rule agrees with the four-node reference to within 0.004568 absolute native transmission. Same-rule CPU-to-device maximum absolute transmission deltas were 0.001428 for five equal midpoints, 0.000184 for four-node cells, and 0.000189 for focused five. The detached five equal midpoint rule probes the shell-style sampling formula, while the checked raster follows its normal source-ordering path. This evidence does not equate their outputs or identify a specific cause of an along-arm striation.

[Native F555W raster crop](native-along-arm.png) shows the real synthetic renderer’s linear along-arm signal. [Manufactured FUV comparison](manufactured-attenuation.png) shows actual stock raster readbacks across the held detector crop, with the same absolute flux scale and ratio range in every column. The raw planes have the raster SHA as their filename. [Plot axes and limits](figure-axes.json) are explicit. The images do not claim observational agreement.

## Replay and custody

The complete [replay archive](replay.tar.gz) has SHA-256 `6d31c4333f9f2c274dd72654dfb1b314d579469095cc1a4ebd812a48ef469165`.

Use a clean temporary copy of the revision in source-head.txt. Run patch.py on its private web/src/photometric/renderer.ts or apply atlas-witness.patch. The patch adds texture COPY_SRC, optional uniform snapshots, a conditional copy after resolve, and an opt-in atlas build for the debug-only parity method. It changes no shader. The included private Vite config points its cache into scratch. The first browser run refreshed the worktree's ignored Vite dependency cache through the symlink to installed dependencies. The final private-cache replay repeated that renderer report exactly. No tracked or production files were changed. Chrome and the local Vite server are closed.

The private stage/type check passed. File layout is the case scripts and diagnostic products next to the extracted private web/ checkout. From the Galaxy-JEPA workspace:

```sh
private="$(cat /tmp/rosse-exp0171-latest)"
bash "$private/run.sh" 5549
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python "$private/make-point-inputs.py" "$(cat /tmp/rosse-exp0162-latest)"
node "$private/point-run.mjs" "$PWD/.worktrees/s0-splats/web/package.json" http://127.0.0.1:5548/ "$private/point-native-report.json"
.venv/bin/python "$private/summarize.py" > "$private/summary.json"
MPLCONFIGDIR="$private/mpl-cache" .venv/bin/python "$private/plot.py"
(cd "$private" && shasum -a 256 -c manifest.sha256)
```

A fresh extraction of the replay archive includes captured RGBAs and detached inputs, so the finite GPU sampler also runs without the private web tree. Use scratch/local browser permission for native steps. The point node generator depends on the retained EXP-0162 analytic/CPU helpers. The original renderer source and content hash are included to check patch anchoring before reconstruction.

The experiment exercises the current blending and layout with actual GPU atlas coefficients and a bounded point case. It does not validate a runtime approximation of occupancy, an end-to-end renderer candidate, a performance gate, narrow-band or observational morphology, or a general internal scene correction. Keep the finite-ray sampler and shared volume ownership separate from future representation changes.
