# EXP-0235 · Aligned historical raster transfer gate

The exact EXP-0231 face-on nominal experiment was locked to z=−4, a 0.30″ nominal target beam and zero phase. The CPU-generated historical fixture preserves the ridge-rank swap and fixed-order null's rank. It fails the independent finite-column parity gate on the fixed-order null. No device shaders were dispatched in EXP-0235.

EXP-0223's immutable 3f2a2d7 raster and ABI were checked for one physical isolated pinhole dust chord. This transfer uses orthographic linear parity, present_mode=0, with texture-neutral archetype 0 for a manufactured Gaussian. This is a different path from EXP-0223's texture test. EXP-0171 and EXP-0162 motivate the separate continuous finite-column target. [Historical isolated raster](../EXP-0223/README.md) · [Finite source controls](../EXP-0171/README.md)

The 401×401 projected frame gives 0.025″ native sampling. A right-handed diagonal camera reverses native y relative to the sky chart. The only absorber is projected row 0, with zero RGB and one half-opacity giving central τ=1.1496875. The other 4,010 owners are pure emission nodes with zero opacity. Node IDs, weights, projected positions, widths and the shared veil are held. Only the view-space depth word of some emitter rows changes between the curved and fixed-order branches. Clear changes the low opacity halfword of row 0 only. No extinction atlas is bound and illumination/scattering are zero.

Each tile receives an explicit sorted, unthinned list and zero single-tile count. It contains the single screen once, with maximum 331/4,096 entries. Both branches retain all five depth nodes at the exact x along each core ridge and all fixed detector cut samples are positive without an injected floor. The AABB words and packed opacity match the historical raster read sites. The tie rule is frozen by stable slot in the provided explicit lists. Native adapter must reuse the original two WGSL sources, 12 bindings and route-isolated historical wrapper, and independently verify buffer upload and restoration. These buffers cannot validate production cull, LOD, tile binning or source generation.

| CPU detector comparison, central ROI | Crossing | Fixed order |
| --- | ---: | ---: |
| Exact continuous EXP-0231 vs same-source packed finite L1 | 0.188% | 0.060% |
| Historical centre order vs same-source packed finite L1 | 0.674% | 2.027% |
| Historical centre order vs finite with screen tie reversed | 1.922% | 2.111% |

Relative L1 uses the reference's absolute sum in fixed x=[−0.25,+0.75]″, y=[−1.3,+1.3]″, including the transition. Original cut log ratios agree coarsely, while historical fixed-order transport fails the 1% preregistered threshold. The finite reference integrates the same quantized veil to each Gaussian emission depth, while the replay convention applies the full veil once by centre order. The alternate tie reassignment is a secondary diagnostic. The two zero-opacity CPU images are byte-identical. EXP-0224 is still unsupported. EXP-0234's off-axis and material perturbations are outside scope.

Run sh replay.sh ROSSE_WORKTREE EXP0223_EXTRACTED_PACKAGE EXP0231_PACKAGE. Give transfer.py a fourth directory argument only to recreate packed fixture and numerical readback buffers for separately authorized native use. Replay uses no GPU or observational input.
