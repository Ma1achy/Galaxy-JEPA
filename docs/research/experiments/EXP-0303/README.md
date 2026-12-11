# EXP-0303 · Flux integration across two detector grids

**Disposition.** Controlled single-scene raster diagnostic. Fixed-window treatment directions persist across detector sampling. A significant matched-aperture photometric discrepancy remains open. No production promotion.

The archived 448² and 1344² sequences have identical packed source, residual, base, LUT and LOD weights for each paired treatment. The observer configuration and camera pose agree after substituting the detector dimensions. The shared verifier checks each arm's exact repeat and saved native census at both resolutions. The inherited raster readback multiplies clamped foreground RGB by `(256/min(width,height))²` in `sky-and-lensing.wgsl`. The test therefore sums aligned 3×3 fine pixel flux blocks. No flux normalization or additional PSF is applied. These are raster outputs before the virtual telescope and display processing.

The full fine-image area sum closes in Float64. Fine-grid pressure tile 545 maps into already excluded coarse tile 69, leaving 199,680 matched aperture pixels and all 404 original radial directions. Only 81 original collar directions survive the joint mask. The cross-resolution collar has no score.

Across every arm and band, the fine-integrated output retains **6.2–8.2% more flux** than the native coarse output over the same aperture. Relative L1 differences range from 8.8% to 12.8%. The discrepancy persists with the common aperture, exact pixel alignment and verified flux sum. Its cause remains open.

At 37.58 px, the dust-only contrast change is −0.355 to −0.269 log units at 448² and −0.300 to −0.228 after fine-grid integration. This treatment flips the legacy crest into a trough in the three bands at both detector samplings. At 179.72 px, the emitter-only contrast shift remains negative at both samplings, with ranges −0.366 to −0.254 and −0.323 to −0.217. Dust relocation opposes that effect. The legacy F814W and F555W outer contrast values themselves cross zero after integration. The treatment directions persist under the fixed camera. Absolute flux and the ordering of brightness vary across detector grids. [Comparison figure](cross-scale-comparison.png) · [Numeric results](results.json)

An independent analysis review checked the block sum, archived mask projection and treatment signs. The review reproduced the scientific values, with absolute full-sum closure varying by 7.28e−12 across interpreters and negligible last-place contrast differences. Investigate screen-space footprint, optical transfer and admission in separate frozen counterfactuals. F657N is a mixed band; none of the contrast changes isolates line emission.

## Replay

From the worktree root, verify both archived capture receipts and the fixed layout, then run the diagnostic with NumPy and SciPy. The hash-verified raw arrays remain local in the ignored evidence directory.

```sh
shasum -a 256 -c docs/research/experiments/EXP-0303/inputs.sha256
evidence=datasets/splat_realism_bench/iteration16_takeover
PYTHONPATH=. python docs/research/experiments/EXP-0303/integrate.py \
  "$evidence/EXP-0296/capture" "$evidence/EXP-0298/capture" \
  docs/research/experiments/EXP-0298/layout-448.json
```
