# 06 — Real-Time Volumetric Dust, Scattering & God-Ray Rendering

Phase 1 research notes covering **Hillaire (Frostbite 2015)**, **physically based sky/atmosphere rendering**, **sparse volumes (NanoVDB-style)**, **blue-noise / IGN jitter + temporal/spatial denoising**, and **half-resolution optical-depth-aware upsampling**.

---

## 1. Sources Evaluated

### 1.1 Froxel Volumetric Fog & Exact Step Integration (*Physically-Based & Unified Volumetric Rendering in Frostbite*, Sébastien Hillaire, SIGGRAPH 2015; Hillaire 2020 *EGSR* Sky/Atmosphere)
- **What it does:** Accumulates volumetric scattering $\mathbf{S}(\mathbf{x}, \boldsymbol{\omega}) = \sigma_s(\lambda) \sum_\ell P(\cos\theta_\ell; g_\lambda) E_\ell(\mathbf{x}) e^{-\tau_{\text{shadow},\ell}}$ and extinction $\sigma_t(\lambda)$ along camera rays using the **exact analytical solution for piecewise-constant intervals**:
  $$\Delta \mathbf{L}_{\text{step}} = \mathbf{T}_{\text{view}} \cdot \frac{\mathbf{S}}{\boldsymbol{\sigma}_t} \cdot \left(\mathbf{1} - e^{-\boldsymbol{\sigma}_t \Delta s}\right) \equiv \mathbf{T}_{\text{view}} \cdot \boldsymbol{\omega}_0(\lambda) \cdot \left(\sum_\ell P(\cos\theta_\ell) \mathbf{E}_\ell e^{-\boldsymbol{\tau}_{\text{sh},\ell}}\right) \cdot \left(\mathbf{1} - e^{-\Delta\boldsymbol{\tau}_\lambda}\right),$$
  $$\mathbf{T}_{\text{view}} \leftarrow \mathbf{T}_{\text{view}} \odot e^{-\Delta\boldsymbol{\tau}_\lambda}.$$
- **Critical physics insight discovered for Galaxy-JEPA:** Naive linear Euler integration $\Delta \mathbf{L} \propto \Delta\boldsymbol{\tau}_\lambda \cdot \boldsymbol{\omega}_0 \mathbf{E}$ violates energy conservation whenever $\Delta\tau_\lambda > 0.3$ (especially in the ultraviolet near the $2175\,\text{\AA}$ carbonaceous bump where $k_{\text{ext}} = A_\lambda / A_V \in [3.1, 5.2]$!), causing dense UV dust lanes to glow artificially bright instead of appearing as dark silhouettes. Replacing $\Delta\boldsymbol{\tau}_\lambda$ with $(\mathbf{1} - e^{-\Delta\boldsymbol{\tau}_\lambda})$ guarantees strict boundedness $\le 1$ at arbitrary optical depths!
- **Licence & reusability:** Published SIGGRAPH / EGSR analytical radiative transfer equations (clean-room WGSL).
- **What we adopt & why:**
  - Exact Hillaire $(\mathbf{1} - e^{-\Delta\boldsymbol{\tau}_\lambda})$ step integration across **both** Tier-A per-splat 3-point Gauss–Hermite chord quadrature (`tile-radiative-raster.wgsl`) and Tier-B half-resolution 3D crepuscular ray-marching (`volumetric-godrays.wgsl`).

### 1.2 Multi-Scattering & Anisotropic Rim Approximations (Wrenninge, SIGGRAPH 2013; Schneider & Vos, *Nubis*, SIGGRAPH 2015/2017)
- **What they do:** Approximate $N$-order multiple scattering in optically thick clouds via a 3-octave geometric sum $\sum_{n=0}^{2} \boldsymbol{\omega}_0^{n+1} b^n P_{\text{HG}}(\cos\theta; g c^n) e^{-a^n \tau_{\text{sh}}}$ plus a dual-lobe forward/backward Henyey–Greenstein phase function and forward Beer–Powder rim factor.
- **Licence & reusability:** Published SIGGRAPH course equations.
- **What we adopt & why:**
  - Dual-lobe Draine (2003) / HG phase function ($0.86 P_{\text{HG}}(+g_\lambda) + 0.14 P_{\text{HG}}(-0.25 g_\lambda)$) + 3-octave multi-scattering weighted strictly by **band-specific Draine (2003) albedo powers $\boldsymbol{\omega}_0(\lambda)^{n+1}$** so multi-scattering naturally vanishes in the low-albedo UV ($\omega_{\text{UV}}^3 \approx 0.04$) and MIR ($\omega_{\text{MIR}} < 0.03$) while producing silver-lined rims in optical/NIR.

### 1.3 Sparse Volumes, Empty-Space Skipping & Reduced-Resolution Ray-Marching (Museth *NanoVDB* 2021; Jimenez 2014)
- **What they do:** Skip empty vacuum outside occupied blocks, ray-march volumetrics at $0.5\times$ screen resolution (`960×540` for `1920×1080`) with blue-noise / Interleaved Gradient Noise (IGN) step-offset jitter and early transmittance termination ($T < 4 \times 10^{-3}$), then upsample to full resolution using optical-depth/depth-guided bilateral weights.
- **Licence & reusability:** MPL-2.0 / Apache-2.0 / published equations (clean-room WGSL).
- **What we adopt & why:**
  1. **Dual-Cascade `96×96×64` 3D Extinction Volume (`splat-ext-volume.wgsl` + `resolve-ext-volume.wgsl`):** `Cascade 0` covers the full macro galaxy (`±4.6 h_R`) while `Cascade 1` tracks the camera focus down to parsec scale (`±0.016 h_R`) via an additive multi-scale partition of unity (`k_c0 + k_c1 * w_c1`, zero cascade-box boundary seams!).
  2. **Analytical 3D bounding-ellipsoid empty-space clipping + coarse occupancy mip/skipping:** rays analytically clip `[t_enter, t_exit]` to the active disc/cone volume and terminate early when `max(T_view) < 4e-3`.
  3. **Half-res spatial-IGN ray-march + `3×3` $\tau_V$-guided bilateral denoiser + full-res silhouette-preserving upsample** (`volumetric-godrays.wgsl`, `bilateral-godrays.wgsl`, `sky-and-lensing.wgsl`).
