# 01 — Gaussian Splatting Level-of-Detail (LOD) & Multi-Scale Hierarchy

Phase 1 research notes covering **Hierarchical 3DGS**, **Octree-GS**, **LODGE**, and **Mip-Splatting** for continuous multi-scale rendering across `S1` (distant deep-field) $\to$ `S5` (interior disc) and `S6` (continuous fly-throughs).

---

## 1. Sources Evaluated

### 1.1 Hierarchical 3D Gaussians (*A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets*, Kerbl et al., SIGGRAPH 2024)
- **What it does:** Organises millions of 3D Gaussians into a bounding-volume hierarchy of interior (merged parent) nodes and leaf nodes. For any target screen-space projected footprint threshold $\tau_{\text{px}}$, a continuous cut through the tree is selected and parent/child opacity & covariance are smoothly interpolated across the cut boundary so 0th, 1st, and 2nd spatial moments remain invariant during zoom.
- **Licence & reusability:** Reference C++/CUDA implementation uses the custom **Inria non-commercial 3DGS research licence**. Code must **not** be copied; the mathematical moment-conservation equations and continuous tree-cut cross-fade formulation are clean-room reusable.
- **What we adopt & why:**
  1. **Exact 0th, 1st & 2nd spatial moment conservation** in our 4-ary tetrahedral child splitter (`web/src/photometric/lod-cache.ts`, `web/src/shaders/photometric/splat-lod.wgsl`, `src/galaxy_jepa/splats/hierarchy.py`): given parent luminosity $L_p$ and covariance $\Sigma_p$, four children placed at vertices $\Delta \boldsymbol{\mu}_j$ with child scale factor $\xi = \sqrt{1 - \eta^2}$ satisfy $\sum_j L_j = L_p$, $\sum_j (L_j / L_p)\boldsymbol{\mu}_j = \boldsymbol{\mu}_p$, and $\sum_j (L_j / L_p)(\Sigma_j + \Delta\boldsymbol{\mu}_j \Delta\boldsymbol{\mu}_j^T) = \Sigma_p$.
  2. **Continuous screen-diameter cross-fade** (`[rSplitPx, rSplitPx + rFadePx]`): parent weight $1 - \alpha$ and child weights $\alpha$ sum identically to $1.0$, preventing popping on `S6` fly-throughs.

### 1.2 Octree-GS (*Octree-GS: Towards Consistent Real-time Rendering with LOD-Structured 3D Gaussians*, Ren et al., 2024, `arXiv:2403.17898`)
- **What it does:** Partitions 3D space into a sparse octree of levels $l \in \{0, \dots, K-1\}$ with voxel size $v_l = v_0 / 2^l$, assigning anchor Gaussians to the level matching their Nyquist sampling frequency and activating levels up to $l_{\max}(d) = \lfloor \log_2(d_{\text{ref}} / d) \rfloor$ with fractional level blending.
- **Licence & reusability:** Academic reference (clean-room equations only).
- **What we adopt & why:**
  - **15-level deterministic camera-centred clipmap octree** (`web/src/photometric/subsystems/camera-starfield.ts`, `L1..L15` spanning `2.4 h_R` down to `0.00015 h_R` $\approx 0.5\,\text{pc}$): instead of Materialising billions of sub-parsec stars and Bok globules across the whole galaxy, only the $5\times 5\times 5$ active clipmap window around the camera focus is evaluated and cached in an O(1) `Map<number, CellEntry>` LRU cache.
  - **Zero-boundary-pop radial + pixel-footprint window:** every octree primitive's `lodWeight` tapers smoothly to `0.0000` at $r = 1.96\,\text{cellSize}$ (strictly inside the $2.5\,\text{cellSize}$ active window) and across `[22 px, 3100 px]` projected cell size, guaranteeing zero cell-wall popping during `S6` fly-throughs.

### 1.3 LODGE (*Level-of-Detail Large-Scale Gaussian Splatting with Efficient Rendering*, Kulhanek et al., 2025) & Mip-Splatting (Yu et al., CVPR 2024)
- **What they do:** Apply 3D smoothing / EWA screen-space anti-aliasing dilation ($\Sigma_{\text{conv}} = \Sigma_{\text{raw}} + \sigma_{\text{AA}}^2 I_3$ with exact peak-amplitude renormalization $\sqrt{|\Sigma_{\text{raw}}| / |\Sigma_{\text{conv}}|}$) when primitives shrink below a pixel at `S1` distant scale, paired with importance-based subset pruning per LOD chunk.
- **Licence & reusability:** Mip-Splatting builds on Inria 3DGS (clean-room mathematical filter equations only); EWA splatting (Zwicker et al. 2001) is foundational graphics theory.
- **What we adopt & why:**
  - **3D isotropic anti-aliasing convolution** (`tile-cull-count.wgsl`): `var_3d_aa = (disp_psf^2 + 0.09) / s_eff^2` is added directly to `scale_raw^2` in 3D view space and compensated in `norm_vol = 1 / (2 * pi * base256^2 * vol_conv)` and `kappa_v_vol = tau_v0 * (vol_raw / (s_min_raw * vol_conv))`. This preserves integrated flux and optical cross-section from `S1` (galaxy 20 px wide) to `S5` (inside the disc) with zero sub-pixel shimmering.

---

## 2. Gap Identified for Phase 4 / Perf Setup
- Currently `FourArySplatHierarchy.update` and `CameraStarfieldRefiner.updateDynamicOctree` compute `lodWeightsCpu` on the CPU main thread (`~0.8–1.8 ms`). Moving cell generation / tree traversal to a WebWorker or moving `lodWeight` evaluation onto the GPU (`splat-lod.wgsl`) is a prime candidate if 1080p `S4–S6` CPU frame time exceeds `2.0 ms` in our measured baseline.
