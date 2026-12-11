# EXP-0121 · Signed gain in the non-textured H II shell

Pinned source is d631bc2940c8a1af40611be3ca93ebc0e11505b6. This private diagnostic uses the generated spiral preset with seed 628, zero foreground stars and no residuals. It uses no astronomical dataset or HOLDOUT and changes no production source.

## Source and hypothesis

The GPU H II shell evaluator at splat-types.wgsl:282 and its Python counterpart at renderer.py:199 mix between one and the product of shell and froth. For the packed generator detail of 169/128 (1.3203125), the mix extrapolates. Its gain is negative whenever the product is below 41/169, about 0.24260355. The allowed independent lower bounds on shell and froth are 0.48 and 0.22. Their product permits a gain as low as −0.1808875, with no claim that both bounds are simultaneously reached.

The ordinary full-scene volumetric H II path uses textured evaluation and continues before the scalar shell path in raster.wgsl. This witness isolates the non-textured parity-mode helper. EXP-0118's production mode 2 pre-clamp negative samples require a separate diagnosis. The proposed arithmetic intervention floors the final emitted shell gain at zero, leaving the detail, phase, shell weighting, admission, and opacity calculation alone.

## Results

- The canonical CPU parity function found 241 negative gains among 203,456 local planar samples derived from 704 real packed root phases. Nine of 704 local center rays had negative gain. Each detail at or below one produced no negative CPU gains. Tested nonnegative gains remain exactly equal after flooring.
- The actual packed root at slot 3027 has seed ID 50381 and derived phase seed 131970926. Its local point (−0.1, −0.1, 0) has q approximately 0.02. The CPU and native Metal fixture both measured a gain of −0.17587091. The native Gaussian-weighted gain was −0.17412096.
- Of 41 native input rows, nine signed gain and emission pairs became exact +0 and the other 32 pairs remained bit-identical. Both independently compiled shader variants repeated bit-exactly. Detail and q output bits remained identical between variants. The maximum absolute CPU/GPU gain difference was 1.207e−5. Counts combine multiple tested detail levels and describe this fixture only.
- An initial browser launch exited with SIGABRT and a reported permission error during attempted cleanup. It produced no GPU evidence. A permitted native Chrome launch then completed both pairs of repeated dispatches. No numerical endpoint failed.
- Validation covers local gains and a positive Gaussian weight. It does not establish photographed morphology, effect prevalence in full parity frames, cross-backend bit reproducibility, radiative energy balance, or total-frame parity.

## Replay

Use a clean checkout at the pinned source commit with the web lockfile dependencies installed, Node 22.14.0, Python 3.11.8 with NumPy 2.4.6 and PyTorch 2.9.1, and a native WebGPU-capable Chrome. The successful capture used Chrome 158.0.8127.108 on macOS 27.0.1 arm64, Apple Metal-3. Recover the four production source files from Git in a scratch copy of this experiment. Track their exact hashes separately from the measured report.

Run the following from this experiment directory. Set ROSSE_PINNED_WEB to the absolute path to the clean web directory, and give the native browser process the supported execution permission it needs. Set up the local dependency link once on another machine.

```sh
shasum -a 256 -c manifest.sha256
source_sha=$(cat source-head.txt)
git -C "$ROSSE_PINNED_WEB" show "$source_sha:src/galaxy_jepa/splats/renderer.py" > renderer.py
git -C "$ROSSE_PINNED_WEB" show "$source_sha:web/src/shaders/photometric/tile-cull-count.wgsl" > cull.wgsl
git -C "$ROSSE_PINNED_WEB" show "$source_sha:web/src/shaders/photometric/tile-radiative-raster.wgsl" > raster.wgsl
git -C "$ROSSE_PINNED_WEB" show "$source_sha:web/src/shaders/photometric/splat-types.wgsl" > splat-types.wgsl
shasum -a 256 -c source-files.sha256
node packed-seeds.mjs "$ROSSE_PINNED_WEB" > /tmp/exp0121-replay-packed.json
cmp /tmp/exp0121-replay-packed.json packed-seeds.json
python witness.py "$PWD" > /tmp/exp0121-replay-cpu.json
cmp /tmp/exp0121-replay-cpu.json report.json
python build-micro.py
ln -s "$ROSSE_PINNED_WEB/node_modules" probe/web/node_modules
bash run.sh 5327 > /tmp/exp0121-replay-gpu.json
```

The packed-root and CPU JSON reports repeated byte-for-byte. The GPU runner enforces per-backend repeated bit equality and intervention invariants. Compare new response hashes against gpu-results.json on matching software and hardware. Use numerical tolerances for cross-backend comparison. The included manifest covers scripts, local fixture shaders and measured reports.

## Recommended regression

Use the existing WebGPU parity and Python parity tests to exercise a single non-textured H II scene at packed detail 1.3203125 with an explicit negative witness and controls at detail 1 and a nonnegative high-detail phase. Compare floating outputs before display, assert the valid gain is unchanged, and verify opacity invariance separately. A mode 2 A/A control provides additional coverage of the textured path. Keep this witness separate from any eventual mode 2 diagnosis or scientific promotion.
