# 02 — Gaussian Splat Compression, Quantisation & Importance Pruning

Phase 1 research notes covering **LightGaussian**, **Compact3D**, and **Mini-Splatting** for memory-bandwidth reduction and high-throughput WebGPU rendering at 1080p (`1920×1080`).

---

## 1. Sources Evaluated

### 1.1 LightGaussian (*LightGaussian: Unbounded 3D Gaussian Compression with 15x Reduction and 200+ FPS*, Fan et al., NeurIPS 2024)
- **What it does:** Defines a global significance score $G_i = \sum_{v} \mathbf{1}(\text{hit}_{i,v}) \cdot \alpha_i \cdot V_i^{\gamma}$ combining projected hit count, opacity/amplitude, and normalised 3D volume, prunes insignificant primitives while redistributing/refitting residual energy, and quantises attributes into compact packed representations.
- **Licence & reusability:** **MIT License** (`github.com/VITA-Group/LightGaussian` core compression scripts; clean-room importance pruning criteria).
- **What we adopt & why:**
  - **Radiative contribution culling (`eps_cut`) with flux-preserving quantile thinning:** in `tile-cull-count.wgsl`, primitives whose peak unweighted surface brightness `peak_flux_unw < 0.15 * eps_cut` and optical depth `peak_tau_unw < 1e-3` are pruned on the GPU before tile counting. When an extreme grazing/interior tile exceeds `MAX_PRIMS_PER_TILE`, size-prioritised quantile thinning (`tile-prefix-scatter.wgsl`) thins only sub-tile micro-primitives and applies an unbiased Horvitz–Thompson weight multiplier `tile_mult` so tile surface brightness and optical depth remain conserved without `16×16` tile seams.

### 1.2 Compact3D (*Compressing 3D Gaussian Splatting by Vector Quantization*, Navaneet et al., ECCV 2024)
- **What it does:** Compresses scale, rotation quaternion, and appearance coefficients into compact codebooks / low-bitwidth packed integers, cutting per-splat GPU memory traffic from `~236 B` (uncompressed SH3 3DGS) down to `16–64 B`.
- **Licence & reusability:** **MIT License** (`github.com/UCDvision/compact3d`, concept adoption).
- **What we adopt & why:**
  - **64-byte (`16 × f32`, single GPU L1/SLC cache line) canonical `RadiativeSplat3D` layout** (`src/galaxy_jepa/splats/structs.py`, `web/src/photometric/types.ts`, `splat-types.wgsl`):
    - Rather than storing 48 spherical-harmonic floats per splat, each splat stores **4 physical SED / extinction parameters** (`(log10_age, log10_Z, tau_V0, micro_detail)` or `(q_PAH, log10_Umin, tau_V0, micro_detail)`) packed as 16-bit signed fixed-point (`pack_u16_pair`) inside `spec_parent.yz`, evaluated against the shared `5.3 KiB` (`331 × vec4<f32>`) `BandLutBuffer` residing permanently in L1 constant/storage cache.
  - **Further bandwidth opportunity for `1080p` 60 FPS:** `TileProjectedPrim` (`proj_prims`, read inside the inner `16×16` tile raster loop) currently occupies `80 bytes` (`5 × vec4<f32>`). Packing `a_row0/1/2` or `flux_vol` into `pack2x16float` if raster bandwidth becomes the #1 measured bottleneck at `1920×1080` would halve shared-memory & DRAM traffic to `48 bytes`.

### 1.3 Mini-Splatting (*Mini-Splatting: Representing Scenes with a Constrained Number of Gaussians*, Fang & Wang, ECCV 2024)
- **What it does:** Eliminates "floater" and overlapping redundant Gaussians via blur-splitting of oversized flat Gaussians and depth-reinitialisation/de-duplication so a scene achieves higher crispness with $4\text{--}8\times$ fewer primitives.
- **Licence & reusability:** Academic research reference (clean-room geometric principles).
- **What we adopt & why:**
  - **Strict architectural separation of structural roles (zero redundant overlap):**
    1. Smooth stellar mass backbone uses a **15-shell Cappellari (2002) Multi-Gaussian Expansion (MGE)** + density-wave disc (`ARCHETYPE_DIFFUSE_STELLAR`) with zero central pinpoint spike;
    2. Resolved sub-parsec clumps, H II shells, dark Bok globules, and individual OB/RGB stars come from **toggleable, flux-redistributing procedural subsystems** that transfer luminosity share `(1 - f_sub)` from smooth disc/arm splats rather than piling duplicate additive primitives on top.
