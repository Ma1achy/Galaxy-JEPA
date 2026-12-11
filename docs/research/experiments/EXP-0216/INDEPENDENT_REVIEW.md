# Independent EXP-0216 bake and phase audit

The pinned 3f2a2d7e0af91bf6e1849d4056e26efb28f2aeac bake and actual native 128³ four-channel readback match their declared SHA-256 hashes. No GPU work was needed for the review.

## Blue billow source correction

The pinned B output forms `clamp((0.54*b0 + 0.30*b1 + 0.16*b2 - 0.38)*1.75, 0, 1)`. Its three ridge samples use periods 4, 8 and 16, pinned salts and respectively `c_macro*0.65`, `c_micro*0.85`, and `c_micro*1.35`. The earlier EXP-0212 CPU model and my scalar review both mistranscribed the third displacement using the macro curl. The prior agreement between those two CPU implementations therefore did not independently verify that coefficient.

The corrected scalar implementation matches all 256 deterministically sampled native blue bytes exactly. Applying the old macro warp at the same addresses misses 241 of 256 blue bytes, with a mean absolute error of 11.73 byte codes and peak 54. The full corrected float64 CPU bake compared to the native field differs in 57, 123, 68 and 11 R/G/B/A bytes out of 2,097,152 per channel, all within one code. Native mean blue is 0.5633500959. The scalar point check and full data comparison measure CPU-to-native agreement on this exact held field and do not claim a universal bitwise GPU implementation.

## Phase and size custody

The original frame contains 17 ordinary fractal-dust candidates with valid cull bounds. The archived phase seed, half-float detail, q8 main projected size and packed aspect coefficients were independently reconstructed for all 17. The computation splits the original u32 seed lane with the canonical slot/index hash and preserves the scene seed from the active observation uniform. The period-one repeat concerns the texture sampler, whereas the nonlinear material remaps remain input-chart dependent.

The native probe's tensor-product Hermite nodes and weights match a normalized standard Gaussian's exact first four moments. This does not guarantee convergence for a highly structured texture evaluation. With actual native bytes and canonical phase inputs, the largest nominal mean change from order 28 to 36 is 0.14938 and from order 12 to 36 is 0.22516. In a post-hoc spot check, three fresh 2¹⁸-point scrambled Sobol Gaussian sets at those roots put owner 8746 at 0.64254–0.64270 (Hermite order 28 gave 0.52198) and owner 7066 at 0.55016–0.55077 (order 12 gave 0.74967). These are numerical sensitivity probes for the prescribed untruncated 3D Gaussian only, with no claim that they represent phase- or ray-weighted physical optical depth.

The common 4.8 clamp used by the native microfixture matches the inherited worktree raster in the faint/occluded regime. Pinned historical raster uses 5.4 on the low-g_perp branch. Therefore the historical material evaluated at 4.8 measures a common hypothetical size-cap sensitivity. It cannot stand for the historical pipeline's actual fallback. The distinction is material: at owner 66001, the QMC nominal expectation is 0.34562–0.34691, with 0.52169–0.52302 at cap 4.8 and 0.42840–0.42965 at cap 5.4. Geometry, g_perp and attenuation-conditional selection remain unmeasured. Both material versions necessarily coincide on all archived owner-size probes, since their maximum nominal size is 6.1875 and the separate extra close-Mach term only activates above 7.2.

The native CPU comparison supplies evidence about the exact discretized material operation. Estimating an expectation for an untruncated Gaussian cloud requires independent numerical convergence. Estimating the actual transport effect additionally requires the raster sampling and opacity measure.

## Replay

```sh
OPENBLAS_NUM_THREADS=1 python audit.py /path/to/EXP-0216 /path/to/EXP-0195 > check.json
cmp independent.json check.json
OPENBLAS_NUM_THREADS=1 python qmc-spotcheck.py /path/to/EXP-0216 independent.json > check-qmc.json
cmp qmc-spotcheck.json check-qmc.json
```
