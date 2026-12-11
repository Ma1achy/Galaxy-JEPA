# EXP-0138 · Adaptive coarsening of positive H II cells

Iteration 16 DEV synthetic diagnostic. Screens whether spatially quiet portions of the finest EXP-0132 H II bake can become larger leaves while retaining physical integrals and held-view structure. Uses the converged controlled $128^3$, eight-subcell RG16F field, the same two pinned roots, four held views, and both F657N and F814W spectral shape proxies. This is emittance-only and CPU-only. No production patch, GPU measurement, directly observed reference, or HOLDOUT was used.

## Candidates and physical error budget

Starting from the common fine grid, consider disjoint aligned $8^3$, $4^3$ and $2^3$ cubes in that order. A merge replaces its descendants by a constant band-wise average. Require each band to pass a fixed local limit on the relative integrated absolute difference from its mean. Within each size level, prioritize lower-error blocks deterministically. Where no positive variation is permitted, merge exact zero or constant regions without changing their densities. For lossy arms the allocated integrated error and local limits were screened jointly, without fitting them to any view.

Charge the replacement's exact bandwise $L_1$ difference after RG16F storage using the old gain. Add the absolute local mass difference as an upper bound on the eventual global normalization correction. To see the bound, let the original field integrate to one and let the intermediate nonnegative stored field (g) have integral (M). The gain correction has $L_1$ size $\lvert 1-M\rvert$. The sum of the disjoint replacements’ absolute mass differences bounds this correction. The full coarsened field is normalized once per band in the same local physical volume, with no reference to a detector or to a view. The actual numerical error after the correction was required to remain within both the charged bound and each configured budget.

## Projection and cost measurements

Pencil rays traverse actual leaf-box boundaries rather than every fine grid plane. A separate dense exact interval trace of the same expanded candidate validates these ray outputs. Manufactured mixed-depth cells test known positive spectral values, both ray directions, expected leaf visits and four actual nonzero payload accesses. The largest exact adaptive/expanded difference in the held rays was $8.33 \times 10^{-17}$. For detector maps, use the expanded candidate with exact segment lengths and 8×8 subpixel integration. This produces the same projected emission for the represented field without introducing a second spatial approximation. Changing from 4×4 to 8×8 moved the candidate maps by at most 0.964% $L_1$.

Detector maps use the two independent $2^{21}$-point volume reference integrations from EXP-0132. Pencil rays use its 8192-node reference and unchanged sample positions. All finest-control metrics reproduced the archived results within absolute $10^{-12}$. Each candidate must separately clear the prior 10% detector-map and pencil-ray error screen. Detector-gradient $L_1$ provides another estimate of fine-scale projection fidelity.

Estimate packed bytes with a 32-bit pointer per $8^3$ top block, 12 bytes per nonempty internal node, and one two-channel 4-byte RG16F payload per nonzero leaf. The 12-byte record models two child masks and two offsets with alignment. This is a concrete layout estimate, not a packed GPU implementation. It excludes allocator padding outside the modeled record, upload, optical depth, lighting, and GPU timing. Compare it with the EXP-0132 sparse $8^3$-brick storage estimate. Count total and positive leaves actually visited and compare with the dense traversal; bytes and visits are independent cost proxies. Two child masks are an established octree encoding idea. This comparison uses the masks for different data and a different physical rendering task from the published surface renderer. [Laine and Karras, §3.1](https://research.nvidia.com/sites/default/files/pubs/2010-02_Efficient-Sparse-Voxel/laine2010i3d_paper.pdf)

## Results

| Allocated / local $L_1$ budgets | Actual full-volume $L_1$ | Worst detector map | Worst detector gradient | Worst pencil ray | Estimated bytes saved versus sparse bricks |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0% / 0% | 0% | 2.459% | 12.880% | 11.645% | 1.38–2.15% |
| 0.1% / 8% | 0% | 2.459% | 12.880% | 11.645% | 1.38–2.15% |
| 0.5% / 15% | 0.010–0.014% | 2.459% | 12.881% | 11.645% | 1.40–2.16% |
| 2% / 25% | 0.317–0.366% | 2.459% | 12.896% | 11.597% | 1.81–2.59% |
| 5% / 30% | 0.980–1.130% | 2.474% | 12.951% | 11.969% | 2.53–3.35% |

The lossless arm visits 22.70–24.05% fewer leaves than the original dense traversal, with a worst-case per-view $p_{95}$ of 220 instead of 288. The most permissive arm saves a further 0.38–0.71% of mean visits compared with lossless. It replaces 1,592 and 1,677 positive $2^3$ blocks in the two roots and finds no eligible positive $4^3$ or $8^3$ blocks. The local shape condition binds first, so it uses only part of the nominal error budget. In the shared-stretch F657N witness, the fine and adapted maps preserve the same broad and bright structure and their residual maps show nearly the same central errors.

**Decision**. Keep the lossless empty-region result as evidence for skipping work. No tested positive-field coarsening arm meets the original fine-scale gate, and useful compression beyond lossless skipping is small for this fixed high-variation field. The result evaluates this specified block-average hierarchy for these profiles rather than adaptive volumes in general.

## Replay

Prepare a scratch copy of this directory. Copy `quadrature.py`, `textured_cpu.py` and `root-inputs.json` from [EXP-0125](../EXP-0125/). Copy [EXP-0127's compare.py](../EXP-0127/compare.py) as `ray_reference.py`. From [EXP-0132](../EXP-0132/), copy `finite_volume.py`, `source-head.txt` and `source-sha256.txt`, and copy its `report.json` as `exp0132-reference.json`. These files are shared with the original experiments. The run used Python 3.11.8, NumPy 2.4.6 and SciPy 1.16.3, with Matplotlib 3.11.0 for the figure. The derived 8 MB turbulence cache is shared with EXP-0132 and is excluded from this package. A fresh cache must reproduce the raw texel hash in report.json.

```sh
shasum -a 256 -c manifest.sha256
shasum -a 256 -c reference-files.sha256
OPENBLAS_NUM_THREADS=1 python -c 'import numpy as n; from textured_cpu import bake; n.save("turbulence.npy",bake())'
OPENBLAS_NUM_THREADS=1 python validate.py
OPENBLAS_NUM_THREADS=1 python adaptive.py > report.json
python summarize.py > summary.json
MPLBACKEND=Agg python figure.py
```

The archived EXP-0132 reference verifies the replay gate. The raw map array stays local and is listed by hash in summary.json. The full refined run was executed once; the manufactured trace and budget regression was executed independently.

[Common-stretch held-view comparison and cost proxies](adaptive-tradeoff.png)
