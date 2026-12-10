# 03 — Faster Splat Rasterisation, Tight Culling & Pop-Free Sorting

Phase 1 research notes covering **Speedy-Splat**, **StopThePop**, **3DGRT**, and **tile-based WebGPU rasterisation**.

---

## 1. Sources Evaluated

### 1.1 Speedy-Splat (*Speedy-Splat: Fast 3D Gaussian Splatting with Sparse Pixels and Sparse Primitives*, Hanson et al., CVPR 2025, `arXiv:2412.00578`)
- **What it does:** Replaces standard 3DGS's axis-aligned bounding square around a projected 2D Gaussian's major radius ($r = 3\sqrt{\lambda_{\max}}$) with:
  1. **SnugBox:** exact analytical axis-aligned bounding box of the oriented 2D ellipse; and
  2. **AccuTile:** exact per-tile-row horizontal interval intersection `[tx_min(ty), tx_max(ty)]` with the 2D conic, eliminating 60–85% of empty tile-splat pairs on elongated diagonal primitives (such as spiral dust filaments, stellar bars, tidal tails, and edge-on discs).
- **Licence & reusability:** **MIT License** (`github.com/j-alex-hanson/speedy-splat`, clean-room analytical conic algebra).
- **What we adopt & why:**
  - **Exact projective ray-quadric dual ellipse (`tile-cull-count.wgsl`) + per-row conic tile scanline span (`conic_row_tile_span_i32` in `splat-types.wgsl`):**
    - For orthographic views, we compute the exact 2D Schur complement variances $(\sigma_x^2, \sigma_y^2, \rho_{xy})$.
    - For perspective (`S5` fly & weak-perspective orbit), we compute the exact tangency cone of the 3D ellipsoid from the camera eye using the **cancellation-free Binet–Cauchy cross-product & Schur determinant identity** ($\mathbf{w}_i = \mathbf{p}_0 \times \mathbf{col}_i$, $\text{rhs} = q_{\max} k_{\text{cone}}^2 (\det A)^2 / \det M$), eliminating $10^8 - 10^8$ `f32` precision loss on razor-thin discs at high zoom.
    - `conic_row_tile_span_i32` then emits only tiles actually intersected by the oriented ellipse on each tile row `ty`, with a mathematically conservative sub-tile quantization margin `pad_t = 1.15 + 0.62 * |rho| * (ex_t / ey_t)`.

### 1.2 StopThePop (*StopThePop: Sorted Gaussian Splatting for View-Consistent Real-time Rendering*, Radl et al., SIGGRAPH 2024, `arXiv:2402.00525`)
- **What it does:** Demonstrates that sorting 3D Gaussians by their centre depth $\mu_{v,z}$ causes sudden blending-order flips ("popping") during camera orbit/flight whenever two anisotropic 3D Gaussians cross in view space, because the true ray-maximum depth $t^*(\mathbf{r}) = -\langle \tilde{\mathbf{o}}, \tilde{\mathbf{d}} \rangle / \|\tilde{\mathbf{d}}\|^2$ varies across pixels. StopThePop evaluates per-ray 3D depth $t^*$ and resorts locally inside hierarchical tile queues.
- **Licence & reusability:** Academic / MIT-compatible clean-room concepts (do **not** copy any Inria-derived CUDA rasteriser code).
- **What we adopt & why:**
  1. **True 3D Gaussian Ray-Tracing (3DGRT, Moenne-Loccoz et al. 2024) analytical ray-ellipsoid intersection** in `tile-radiative-raster.wgsl`: every pixel ray $\mathbf{o}_{\text{ray}} + t\mathbf{d}_v$ transforms into the splat's whitened 3D frame $\tilde{\mathbf{o}} + t\tilde{\mathbf{d}}$, computing exact impact parameter $q_\perp^2 = \|\tilde{\mathbf{o}} + t^* \tilde{\mathbf{d}}\|^2$ and analytical 3D ray-chord length $\ell_{\text{chord}} = \|\mathbf{d}_v\| / \|\tilde{\mathbf{d}}\|$. This completely eliminates grazing-angle 2D EWA affine projection blow-up at $i = 85^\circ\text{--}90^\circ$ (`edge-on`) and `S5` interior views!
  2. **Per-tile depth key refinement opportunity:** in `scatter_tiles` (`tile-prefix-scatter.wgsl`), evaluating the tile-centre ray's $t^*_{\text{tile}}$ (instead of global $\mu_{v,z}$) when writing `depth_bits` into `tile_entries` gives StopThePop's per-tile view-consistent depth ordering at ~6 FLOPs per tile-splat pair, eliminating residual sort-order popping between crossing dust lanes and stellar arms during `S6` fly-throughs!

### 1.3 Tile-Based Shared-Memory Front-to-Back Radiative Integration
- **What we adopt & why:**
  - `16×16` pixel tiles (`256` threads/workgroup) cooperatively stage batches of `TileProjectedPrim` into `workgroup` SRAM (`sh_prims`), marching front-to-back with `f32` transmittance $\mathbf{T}_{\text{rgb}} \in [0, 1]^3$, exact self-attenuated slab factor $\phi(\boldsymbol{\tau}) = (1 - e^{-\boldsymbol{\tau}})/\boldsymbol{\tau}$, and early ray termination once $\max(\mathbf{T}_{\text{rgb}}) < 1.5 \times 10^{-3}$.
  - Point stars (`ARCHETYPE_POINT_STAR`) take a dedicated `~14 FLOP` 2D screen-space Moffat fast path inside the same depth-sorted loop so foreground/background dust naturally occludes stars behind dust lanes while stars in front shine unattenuated.
