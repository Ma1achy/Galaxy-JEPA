# Rosse × Learned Super-Resolution × Radiative 3D Gaussian Splatting: Research & Engineering Specification

**Status:** Planned architectural & research specification (PR #11b–c / Phase 10, strictly sequenced *after* PR #8 matched SSL → PR #9 full ladders & circuits → PR #10 native `256²` SDSS flow generator).  
**Companion specs:** [`docs/spec/generator_brief.md`](generator_brief.md) (Layer 1 — native `256 × 256` SDSS/GZ2 flow-matching generator), [`docs/spec/language_steering_and_view_editing_brief.md`](language_steering_and_view_editing_brief.md) (tiny `L2` semantic parser, `384`-d adjustable-prior $(\lambda,\beta)$ controller, hybrid state $\mathcal G=(z,p,c,h)$, counterfactual editing & novel-view synthesis).  
**External sibling repository:** [`Ma1achy/Rosse`](https://github.com/Ma1achy/Rosse) (WebGPU/WGSL + CPU-twin 3D galaxy geometry & hand-drawn ink engine).

---

## 1. Executive Summary & Three-Layer Stack

Galaxy-JEPA aims to be both a **scientifically faithful SDSS/Galaxy Zoo morphology explorer** and an **interactive 3D browser-native galaxy sandbox** supporting both realistic and deliberately extreme morphologies (12 spiral arms, 3 concentric rings, extended bars, torn mergers, gravitational lenses).

To preserve strict scientific fidelity to native `256 × 256` SDSS DR17 observations while enabling sharp high-resolution (`512² / 1024²`), zoomable, real-time 3D orbiting in WebGPU, the generation stack is split into **three strictly layered, independently shippable stages**:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 1 — PR #10 (FIRST & CORE ANCHOR): Native 256×256 SDSS/GZ2 Flow Gen     │
│   FM → 1/2/4-NFE SoFlow / Pixel MeanFlow (pMF) / Shortcut in stamps.f16      │
│   Trained on 809,620 real native 256×256 SDSS DR17 stamps + c4_lejepa_d4 z   │
│   (Optional Rosse conditioning map m only for extreme/unrestricted modes)    │
│   Output: native 256×256 galaxy I_256 (exact 0.396″/px, linear nanomaggies)  │
└──────────────────────────────────┬───────────────────────────────────────────┘
                                   │  Exact linear-flux PSF+downscale lock D_PSF
                                   ▼  (DDNM range–null-space / FluxFlow Wiener)
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 2 — PR #11b: Learned Null-Space Super-Resolution (256² → 512²/1024²)   │
│   Conservative pixel-space conditional flow-matching SR (FluxFlow / pMF)     │
│   Trained on: nearby-SDSS scale-transfer + SDSS↔HSC/DESI–HST + TNG50-SKIRT   │
│               + Rosse photometric (LR_256, HR_1024) pairs for extremes       │
│   Output: learned high-res x_HR guaranteed to downscale back to exact I_256  │
└──────────────────────────────────┬───────────────────────────────────────────┘
                                   │  Jointly anchored to I_256 AND x_HR
                                   ▼  + Rosse 3D particle scaffold
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 3 — PR #11c / Phase 10: Learned Radiative 3D Gaussian Splats           │
│   GalaxyGS radiative fields (stellar emission + dust attenuation τ)          │
│   Mode A: Feed-forward Flash3D/Splatter-Image residual predictor (~20–50 ms) │
│   Mode B: Optional "Refine 3D" SRGS + GalaxyGS optimisation (100–300 steps)  │
│   Rendered in WebGPU via Rosse's zero-sort additive splat pass (60–120 FPS)  │
│   + Optional >1024px moment-conserving Rosse micro-clusters (zero drift)     │
│   + One-click toggle between Photometric 3DGS & Rosse Paper/Chalkboard Ink   │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Non-Negotiable Division of Labour & Persistent State $\mathcal{G} = (z, p, h, s, c, b)$

Represent every galaxy as a persistent, serialisable 6-tuple separating intrinsic structure from camera and instrument state:
$$\mathcal{G} = (z,\, p,\, h,\, s,\, c,\, b), \qquad S = Q_\psi(z, p, h, s), \qquad x = R(S, c, b),$$
where $z \in \mathbb R^{384}$ is the frozen `c4_lejepa_d4` morphology embedding, $p$ is explicit intrinsic structural parameters, $h$ is a compact stochastic scene latent, $s$ is a persistent deterministic root seed, $c$ is camera geometry (orbit, inclination, PA, zoom), and $b$ is observation/instrument parameters (wavelength band, PSF, diffraction spikes, glare, detector noise). **Changing $c$ or $b$ never regenerates $S$**; changing zoom reveals persistent LOD detail rather than re-rolling stars.

- **Two complementary interactive renderers (Retain the Flow Map as First-Class!):**
  - **Layer 1 Flow Map (`128²–256²` batched thumbnails):** Rapid visual exploration engine — type a prompt, generate a batch of diverse `256²` thumbnails in milliseconds, pick a favourite $x_F$, then **commit $x_F$** to a persistent 3D radiative Gaussian scene $S = Q_\psi(z, p, h, s, x_F)$!
  - **Layer 2 SR + Layer 3 Radiative 3DGS (`512²/1024²` + continuous 3D orbit/zoom):** Persistent editable 3D scene construction, learned high-res detail, multi-wavelength rendering, and moment-conserving deep zoom.
- **Neural networks still learn all realistic pixel detail, super-resolution, and 3D structure:**
  - **Layer 1** learns the real `256 × 256` SDSS / Galaxy Zoo distribution from `pretrain_v2`.
  - **Layer 2** learns real sub-arcsecond H II knots, dust filaments, and spiral spurs from high-resolution surveys/simulations (never faked with ad-hoc Perlin noise).
  - **Layer 3** learns physically realistic 3D radiative Gaussian parameters from multi-view `TNG50-SKIRT Atlas DR2` (`arXiv:2608.01908`) and `SKIRT-Auriga` (Kapoor et al. 2021) so orbiting to edge-on / oblique views exhibits real 3D dust lanes and bulge/disc projection.
- **`Ma1achy/Rosse` serves strictly as the 3D structural engine & WebGPU runtime around those learned models:**
  1. Instant **`5–16 ms` interactive drag preview** while sliders move;
  2. **3D particle/dust scaffold** initialising Layer 3 splats (preventing single-view 2D billboard collapse) and emitting **2D spatial conditioning maps `m`** for extreme/absurd modes;
  3. **Unlimited exact `(LR_256, HR_1024, 3D)` photometric pairs** for extreme morphologies absent from SDSS/HSC/HST;
  4. **Zero-sort WebGPU splat rasteriser** (extending Rosse's existing WGSL shaders) plus optional **moment-conserving micro-clusters** when zooming past `1024px`.

*(Verification note on **GalaxyGS**, [`arXiv:2611.24723`](https://arxiv.org/abs/2611.24723): as of December 2026 no public code repository or fitted-scene release is indexed yet. Plan clean-room reproduction from the paper's equations while optionally contacting the authors regarding implementation/fitted-scene availability.)*

---

## 2. Exact Flux-Conserving Physics & Mathematical Contract

### 2.1 Native Linear-Flux Bijection (`stamps.f16 ↔ F_c`)

All downscaling, PSF convolution, null-space projection, and radiative Gaussian splat blending **must operate in linear calibrated nanomaggies $F_c$ (`g, r, i`), never in post-`asinh` or display RGB space**, so photon flux is strictly conserved.

From `src/galaxy_jepa/data/transforms.py` (`normalisation_hash = 246d8de6ba9a`):

$$
x_c = \frac{\operatorname{arcsinh}(4 F_c)/\operatorname{arcsinh}(4) - \mu_c}{\sigma_c},\qquad
F_c = \frac{1}{4}\sinh\!\big(\operatorname{arcsinh}(4)\cdot(\sigma_c x_c + \mu_c)\big),
$$

with $\mu = (0.00945965,\,0.01631342,\,0.02315848)$, $\sigma = (0.08040294,\,0.11002027,\,0.14313120)$, $\operatorname{arcsinh}(4) \approx 2.09471255$, native pixel scale **`0.396″/px`**, and $r$-band `gain = 900 e-/nMgy`.

### 2.2 Exact Downscale + PSF Degradation Operator $\mathcal{D}_{\rm PSF}$

For a high-resolution linear-flux image $x_{\rm HR} \in \mathbb R^{3 \times H_{\rm HR} \times W_{\rm HR}}$ (e.g. `512²` or `1024²`, intrinsic seeing $\sigma_{\rm HR}$) and target native `256 × 256` SDSS image $I_{256}$ (seeing $\sigma_{\rm SDSS} \approx 1.4″$ FWHM, or per-anchor `psfWidth_r`):

$$
\mathcal{D}_{\rm PSF}(x_{\rm HR}) = \mathrm{AreaAvg}_{256}\!\left(K_{\rm match} * x_{\rm HR}\right),\qquad
\sigma_{\rm match}^2 = \max\!\left(\sigma_{\rm SDSS}^2 - \sigma_{\rm HR}^2,\, 0\right).
$$

Because $K_{\rm match}$ is unit-integral and $\mathrm{AreaAvg}_{256}$ averages sub-pixel bins (multiplying by the pixel-area ratio if expressed in flux/pixel vs surface brightness/arcsec²), $\mathcal{D}_{\rm PSF}$ is a **linear, differentiable, flux-conserving operator**.

### 2.3 Range–Null-Space Consistency (DDNM + FluxFlow)

Following **DDNM / DDNM+** (Wang et al., ICLR 2023, [`arXiv:2212.00490`](https://arxiv.org/abs/2212.00490)), any high-resolution image $x_{\rm HR}$ decomposes orthogonally into a range-space component fixed by $I_{256}$ and a null-space component carrying sub-PSF / sub-`256px` detail:

$$
x_{\rm HR} = \underbrace{\mathcal{D}_{\rm PSF}^\dagger I_{256}}_{\text{range space (locked to } I_{256}\text{)}} + \underbrace{\left(I - \mathcal{D}_{\rm PSF}^\dagger \mathcal{D}_{\rm PSF}\right) x_{\rm HR}}_{\text{null space (learned high-frequency detail)}}.
$$

- For clean noiseless targets, applying DDNM projection on the predicted clean estimate $\hat{x}_0$ at each of the `2–4` SR flow steps forces $\mathcal{D}_{\rm PSF}(x_{\rm HR}) = I_{256}$ identically by construction.
- For noisy real SDSS stamps (with known per-band sky noise $\sigma_{\rm sky} \approx (0.395, 0.466, 0.598)$ in `stamps.f16` / inverse-variance maps in nanomaggies), replace the exact pseudo-inverse $\mathcal{D}_{\rm PSF}^\dagger$ with **DDNM+ / FluxFlow's training-free Wiener-regularised test-time filter** ([`arXiv:2605.03749`](https://arxiv.org/abs/2605.03749)):

$$
\mathcal{W}_{\rm PSF} = \mathcal{D}_{\rm PSF}^\top \left(\mathcal{D}_{\rm PSF}\mathcal{D}_{\rm PSF}^\top + \gamma\,\Sigma_{\rm noise}\right)^{-1},
$$

suppressing amplification of SDSS sky noise into fake background sources while preserving genuine galaxy photometry and structure.

### 2.4 Analytic PSF-Convolved Radiative Gaussian Splats (Mip-Splatting + GalaxyGS)

Combining **Mip-Splatting** (Yu et al., [`arXiv:2311.16493`](https://arxiv.org/abs/2311.16493)) with **GalaxyGS** (Wu et al., Nov 2026, [`arXiv:2611.24723`](https://arxiv.org/abs/2611.24723)), each 3D anisotropic stellar Gaussian $k$ has world centre $\mathbf p_k \in \mathbb R^3$, 3D covariance $\Sigma_{3D,k} = R_k S_k S_k^\top R_k^\top$ (with a Mip-Splatting 3D frequency floor $s_{\min}$ preventing zoom-in needle floaters), intrinsic band flux $F_{k} \in \mathbb R_+^3$ (`g, r, i` nanomaggies), and line-of-sight dust optical depth $\tau_k \ge 0$.

Under camera view rotation $W$ and local perspective/orthographic Jacobian $J_k$:

$$
\Sigma_{{\rm proj}, k} = J_k W \Sigma_{3D, k} W^\top J_k^\top,\qquad
\Sigma_{{\rm obs}, k} = \Sigma_{{\rm proj}, k} + \sigma_{\rm PSF}^2 I_2.
$$

The analytical surface brightness contributed to pixel $\mathbf x \in \mathbb R^2$ in band $c \in \{g, r, i\}$ is:

$$
I_c(\mathbf x) = \sum_{k=1}^{K}
\frac{F_{k,c}\,\exp\!\left(-k_c\,\tau_k(\mathbf p_k, \mathbf v_{\rm cam})\right)}{2\pi\sqrt{\det\Sigma_{{\rm obs}, k}}}
\exp\!\left(-\tfrac{1}{2}(\mathbf x - \boldsymbol\mu_k)^\top \Sigma_{{\rm obs}, k}^{-1} (\mathbf x - \boldsymbol\mu_k)\right).
$$

**Three exact physical properties follow immediately:**
1. **Exact flux conservation across resolution & PSF:** $\iint_{\mathbb R^2} G(\mathbf x;\,\boldsymbol\mu_k, \Sigma_{{\rm obs},k})\,d\mathbf x = 1$ for every $\sigma_{\rm PSF}$ and zoom scale — changing $\sigma_{\rm PSF}$ from `0.05″` (HST) to `1.4″` (SDSS) or downscaling `1024² → 256²` automatically conserves photon flux in every band.
2. **Exact wavelength-dependent dust reddening:** Using Cardelli/Calzetti relative extinction weights $k_g > k_r > k_i$ (e.g. $k_g \approx 1.22,\, k_r \approx 0.88,\, k_i \approx 0.66$ normalised to $A_V$) naturally reddens stars behind the galactic disc and produces crisp edge-on dust lanes.
3. **Zero per-frame depth sorting in WebGPU:** Because $\tau_k(\mathbf p_k, \mathbf v_{\rm cam})$ is evaluated analytically per splat in the projection compute shader (from the 3D dust slab + 3D dust volume), the final splat sum over $k$ is **commutative and order-independent** (`ONE, ONE` additive blend into `rgba16float`), completely bypassing the hierarchical WGSL radix-sort bottleneck of opaque 3DGS viewers like **WebSplatter** ([`arXiv:2602.03207`](https://arxiv.org/abs/2602.03207)).

**Pre-registered radiative physics ablations & $R^2$-Gaussian integration-bias fix (benchmarked against SKIRT ground truth):**
- **Eliminating radiative integration bias ($R^2$-Gaussian, NeurIPS 2024, [`arXiv:2405.20693`](https://arxiv.org/abs/2405.20693)):** Standard 3DGS drops the view-dependent ray-thickness Jacobian when splatting 3D volumetric densities, introducing an orientation-dependent **integration bias** when rotating elongated ellipsoids from face-on to edge-on. Parameterising each splat by its **total integrated luminosity $L_k$ (and integrated dust mass $M_{{\rm dust},k}$)** with exact 2D-normalised $\frac{1}{2\pi\sqrt{\det\Sigma_{{\rm obs},k}}}$ makes the line integral **analytically exact and view-invariant** under weak-perspective galaxy projection. Conversely, any peak-density ($j_0, \kappa_0$) or opacity-alpha parameterisation *must* include the exact ray-thickness factor $\sqrt{2\pi / (\hat{\mathbf v}^\top \Sigma_{3D,k}^{-1}\hat{\mathbf v})}$ (tested explicitly via unit flux-conservation sweeps from `i = 0° → 90°`!).
- **Attenuation law:** Compare our additive + `1 MB` 3D-dust-volume formulation against GalaxyGS front-to-back compositing $\alpha(p) = (1 - e^{-\tau_0})G(p)$ and Beer–Lambert $\alpha(p) = 1 - e^{-\tau_0 G(p)}$ (which agree in the optically-thin limit but diverge in dense edge-on dust lanes!), noting that scattering and dust heating remain outside simplified non-scattering radiative transfer.
- **Physically constrained stellar spectra (Bruzual & Charlot 2003, [`astro-ph/0309134`](https://arxiv.org/abs/astro-ph/0309134)):** Following GalaxyGS, parameterise each stellar Gaussian's multi-band SED via a compact bounded PCA spectral basis instead of unconstrained RGB:
  $$e_k = \operatorname{softplus}(a_k)\,\operatorname{softmax}\!\left(X_{\rm mean} + B\,\big(\beta\tanh(u_k)\big)\right),$$
  preventing unphysical colours in `Realistic` mode, unlocking **multi-wavelength exploration** (`UV → Optical → NIR → MIR → FIR → Submm`) when supervised on multi-band SKIRT-Auriga / TNG50-SKIRT DR2 (always badging inferred non-optical bands on imported SDSS RGB galaxies as posterior estimates!), and optionally relaxing the spectral constraint in `Unrestricted` creative mode.
- **Separate intrinsic physics from telescope artefacts:** Keep diffraction spikes, PSF halos, glare, detector saturation, and sky noise strictly inside the observation model $b$ so the same 3D scene $S$ renders identically across simulated telescopes.

---

## 3. Audit of `Ma1achy/Rosse` & Five Non-Breaking Upgrades

Direct code inspection of [`Ma1achy/Rosse`](https://github.com/Ma1achy/Rosse) confirms that its existing WebGPU/WGSL architecture already implements ~90% of the structural & GPU infrastructure needed for our hybrid 3DGS + SR pipeline:

| Existing `Ma1achy/Rosse` Module | Verified Capabilities Already Built | Role in Galaxy-JEPA |
|---|---|---|
| `src/core/rng.ts` & `common/rng.wgsl` | Counter-based deterministic RNG `(seed, stream, index)` | Persistent stochastic identity `h` (orbiting never re-rolls particles) |
| `src/shaders/common/stipple-types.wgsl` | 3D `Sample` struct (`pos: vec3`, `cls ∈ {OLD, DISC, YOUNG, KNOT, STAR, RSTAR}`, `size`, `rot`, `u_tau`) | Ready-made astrophysical population decomposition for radiative splats |
| `src/shaders/compute/project.wgsl` | 3D camera rotation/perspective + analytic 3D disc ray-slab optical depth **`dust_tau(p, cos_i, dust)`** + dust-lane carving (`near_carve`, `in_lane`) | Analytic foreground dust optical depth $\tau_k$ (enables zero-sort radiative splats!) |
| `src/shaders/common/instance.wgsl` & `render/sprite.wgsl` | Instanced quads reading `array<Instance>` (`pos`, `layer`, `alpha`, 2×2 affine `m: vec4`) into **`rgba16float`** via exact analytical 2×2 `inverse2(m)` in `vs` | Directly extensible into an analytic PSF-convolved Gaussian splat pass |
| `src/model/{bulge,dust,merger,shells}.ts` & `compute/{merger,tide,shells,lens-*}.wgsl` | Deprojected 3D Sérsic + boxy-peanut bulges (`ADR 0076`), 3D dust (`ADR 0075/0086/0087`), live N-body mergers & shells (`ADR 0093–0100`), GPU gravitational lensing (`ADR 0008/0097`) | Extreme & complex morphologies (mergers, shells, lenses, 12-arm spirals) out of the box |
| `src/fallback/kernels/*.ts` & `src/extras/from-votes.ts` | Bit-matched TypeScript CPU worker twin + GZ2 `fromVotes` mapping | Universal browser fallback (zero WebGPU required for preview) + GZ2 initialisation |

### Five Clean, Additive Upgrades Needed on Rosse

All five upgrades live in a **parallel photometric mode** so Rosse's existing hand-drawn Paper/Chalkboard engine (`sprite.wgsl`) and all 582 v21 golden tests remain **100% untouched** (giving the sandbox UI a free one-click **Photometric 3DGS ↔ Rosse Ink** toggle over the exact same 3D galaxy!):

#### Upgrade 1 — Analytic Photometric Splat Pass (`src/shaders/render/splat.wgsl`)
Define compact, 16-byte-aligned WGSL structs extending `Sample` / `Instance`:

```wgsl
// 64 bytes — 3D radiative Gaussian primitive (GalaxyGS stellar field + analytic dust)
struct RadiativeSplat3D {
  pos: vec3<f32>,       // 3D position in galaxy frame
  population: u32,      // CLS_OLD | CLS_DISC | CLS_YOUNG | CLS_KNOT | CLS_STAR | CLS_DUST
  scale: vec3<f32>,     // 3D semi-axes (with Mip-Splatting floor s_min)
  dust_weight: f32,     // local dust coupling / extra lane optical depth
  quat: vec4<f32>,      // unit quaternion (x, y, z, w) for 3D ellipsoid orientation
  flux_gri: vec3<f32>,  // intrinsic linear nanomaggies (g, r, i)
  parent_id: u32,       // parent clump ID for >1024px moment-conserving LOD splitting
}

// 48 bytes — Projected screen-space PSF-convolved 2D Gaussian (zero-sort additive)
struct ProjectedSplat2D {
  centre_px: vec2<f32>, // projected centre in target pixels
  extent_px: vec2<f32>, // 3-sigma axis-aligned bounding box half-extents (px)
  inv_cov: vec3<f32>,   // symmetric inverse of Sigma_obs = (inv_xx, inv_xy, inv_yy)
  norm_coeff: f32,      // 1.0 / (2 * pi * sqrt(det(Sigma_obs)))
  flux_att: vec3<f32>,  // dust-attenuated linear flux F_c * exp(-k_c * tau)
  flags: u32,           // visibility / LOD / population bitmask
}
```

- **Vertex shader (`vs`):** Expands a 4-vertex quad covering `centre_px ± extent_px` ($3\sigma$ footprint), passing `d = pixel - centre_px` and flat `inv_cov`, `norm_coeff`, `flux_att`.
- **Fragment shader (`fs`):** Computes $q = \mathrm{inv\_xx}\,d_x^2 + 2\,\mathrm{inv\_xy}\,d_x d_y + \mathrm{inv\_yy}\,d_y^2$; discards if $q > 9.0$ ($3\sigma$ cutoff); outputs `vec4<f32>(flux_att * norm_coeff * exp(-0.5 * q), 0.0)` with **`ONE, ONE` additive blending** into an `rgba16float` (or `rgba32float` for exact flux parity tests) linear-nanomaggy target.
- **Post-pass (`sdss_tonemap.wgsl`):** Optionally injects calibrated SDSS sky noise + applies exact `AsinhStretch(q=4.0)` + frozen-scale Lupton RGB tone-mapping (never per-frame percentile clipping!).

#### Upgrade 2 — Continuous Multi-Band Dust Reddening in `project.wgsl` (Photometric Mode)
- Replace Rosse's stochastic dot-drop (`if (s.u_tau > max(exp(-tau), culls.tau_floor)) return;`) and binary `near_carve`/`in_lane` culls with a smooth, differentiable total optical depth:
  $$\tau_{\rm total}(\mathbf p) = \tau_{\rm slab}(\mathbf p, \cos i, \mathrm{dust}) + \tau_{\rm lanes}(\mathbf p, \mathbf v_{\rm cam}),$$
  where $\tau_{\rm lanes}$ sums smooth Gaussian profiles around Rosse's 3D dust-lane curves lying in front of $\mathbf p$ along the camera ray.
- Multiply `flux_gri` by `exp(-vec3<f32>(1.22, 0.88, 0.66) * tau_total)` — zero flickering or dot popping during camera orbits, and realistic dust reddening matching SDSS/SKIRT edge-on galaxies.

#### Upgrade 3 — Anisotropic 3D Ellipsoids + Always-3D Sérsic Bulges
- Upgrade `stipple.wgsl` / `project.wgsl` from screen-circular `vec4(c*msz, sn*msz, -sn*msz, c*msz)` to full 3D anisotropic ellipsoids `(scale: vec3<f32>, quat: vec4<f32>)`:
  - **Spiral arms & bars:** elongated along local logarithmic spiral tangent / bar major axis, thin vertically ($s_z \ll s_\parallel$).
  - **Disc & dust filaments:** oblate pancakes ($s_z \approx 0.05\text{–}0.15\,s_R$).
  - **H II knots (`CLS_KNOT`) & stars (`CLS_STAR`):** near-isotropic compact Gaussians.
  - **Bulge (`CLS_OLD`):** always use Rosse's deprojected 3D Sérsic + boxy-peanut bulge (`ADR 0076`) in photometric mode (disable v21's 2D `FLAG_SERSIC2D` roll-only shortcut).

#### Upgrade 4 — Unbounded Extreme Parameter Schema (`src/core/params.ts`)
- Add an `unrestricted: boolean` flag in Rosse's parameter schema that replaces hard UI clamps with soft telemetry warnings, unlocking:
  - Arbitrary spiral arm count `m ∈ [0, 50+]` and arbitrary winding/pitch;
  - Multiple concentric rings (`rings: Array<{radius, width, contrast, colour}>`);
  - Central bars extending beyond $R_{\rm disc}$ (`barLength / discRadius > 1.0`);
  - Extreme bulge scales (`10×`), extreme disc thinness/thickness, extreme asymmetries, and compound presets (e.g. lensed 12-arm barred merger).

#### Upgrade 5 — Headless Paired Export & Differentiable PyTorch Twin
- **Headless export (Node/Playwright WebGPU or CPU twin):** Emit versioned paired training records containing:
  - `lr_256.f16` (SDSS `0.396″/px`, $\sigma_{\rm PSF} \sim \text{SDSS } \mathrm{psfWidth\_r}$, calibrated sky noise, `stamps.f16` norm);
  - `hr_1024.f16` (`0.099″/px`, $\sigma_{\rm PSF} \in [0.05″, 0.3″]$, clean linear nanomaggies);
  - `cond_maps.f16` (multi-channel spatial conditioning maps `m`: bulge flux, disc/arm ridge, bar mask, ring mask, dust optical depth $\tau$, merger/lens warp field);
  - `splats_3d.bin` (`RadiativeSplat3D[]` + camera intrinsics/extrinsics + parameter JSON `p`).
- **Differentiable PyTorch twin (`src/galaxy_jepa/splats/renderer.py`):** Exact PyTorch/Triton/MPS implementation of §2.4's `ProjectedSplat2D` analytic PSF-convolved Gaussian renderer, unit-tested against `splat.wgsl` to `max|Δ| < 1e-4` in FP32 so training gradients in Layer 3 match browser WebGPU rendering bit-for-bit up to FP32 accumulation tolerance!

### 3.1 Learned Procedural Parameter Decoder (`fromVotes` + Residual MLP)

Bridge `c4_lejepa_d4` (`384`-d `mean_b11`) directly into Rosse's physical/structural parameter schema (`bulge`, `bulgeSize`, `bulgeFlat`, `sersicN`, `thick`, `halo`, `arms`, `pitch`, `armStrength`, `armWidth`, `flocc`, `bar`, `barLen`, `ring`, `ringR`, `dust`, `knots`, `patchy`, `starMix`, `incl`, `pa`, `az` — separating artistic ink knobs from measurable physical quantities!). Benchmark six progressively richer decoders:
1. Hand-engineered `fromVotes(v)` baseline (`Ma1achy/Rosse/src/extras/from-votes.ts`);
2. Linear ridge/logistic decoder from `384`-d `c4_lejepa_d4`;
3. Compact nonlinear MLP (`384 → 256 → 256 → 64`, **`~181K` params / `< 400 KB` FP16**);
4. **Learned residual over `fromVotes`:** $p = p_{\rm base} + \Delta p_\theta(z)$ (retains Rosse's strong structural prior while fixing heuristic bias);
5. Probabilistic conditional decoder (predicting distributions for underdetermined params);
6. Spatially conditioned parameter fields.

Discrete/unbounded parameters (e.g. user-requested `arm_count = 50` or `10` concentric rings) always support direct override without ever clamping back to GZ2 vote categories.

**How to train $f_\theta(z) \to p$ without ground-truth Rosse parameters on real SDSS stamps (two-stage amortised inference):**
1. **Stage 1 — Simulation-Based Amortised Neural Posterior Estimation (ANPE):** Render `200k` synthetic galaxies from Rosse's photometric splat pass across realistic + extreme parameter priors, encode them through frozen `c4_lejepa_d4` (`z = E(x)`), and train `f_θ(z)` (or a conditional normalising-flow posterior $q_\theta(p \mid z)$) directly against exact ground-truth $p$.
2. **Stage 2 — Self-Supervised Differentiable Analysis-by-Synthesis (`AstroPhot` / `Scarlet2`-style):** Fine-tune the residual head $\Delta p_\theta(z)$ directly on real `pretrain_v2` SDSS galaxies by backpropagating photometric + `c4_lejepa_d4` perceptual losses straight through our differentiable PyTorch splat renderer (`L_photo(R_diff(p_base + Δp_θ(z)), x_SDSS) + λ_reg ||Δp_θ||²`), closing the sim-to-real parameter gap without manual labels!

### 3.2 Deterministic Identity Root Seed & Canonical-Coordinate Deformation

- **Immutable `z_original` root seed (no avalanche scrambling on edits!):** Derive a reproducible root seed once at galaxy creation via a platform-stable hash (never a process-dependent runtime hash) over canonically quantised `z_original`:
  ```text
  root_seed = StableHash(CanonicalQuantise(z_original), variation_key, gen_version)
  ```
  Persist `root_seed` on the state; **never recompute it from `z_current` after morphological edits** (a `1e-5` embedding nudge would avalanche-scramble every star!). Derive domain-separated streams (`stellar`, `dust`, `bulge`, `arms`, `clumps`, `halo`) using Rosse's existing `pcg4d` counter-based RNG (Salmon et al. 2011; Jarzynski & Olano 2020) so adding dust clouds never shifts star positions. Keep training seeds independently sampled; embedding-derived seeding is an inference reproducibility policy.
- **Persistent primitive identity under edits (canonical-coordinate deformation):** Parameterise primitive world positions as
  $$\mathbf p_k = \mathcal{T}_{\rm proc}(p,\, \mathbf u_{{\rm canon}, k}) + \Delta\mathbf p_{{\rm learned}, k},$$
  so changing continuous parameters $p$ (bulge size, disc thickness, pitch angle, bar length) smoothly transports existing stars/clumps instead of resampling them (explicitly documenting which topology changes, such as adding new spiral arms, require partial component spawning).

---

## 4. Layer 2 Engineering Spec: Learned Null-Space Super-Resolution (`256² → 512² / 1024²`)

### 4.1 Four-Stream Training Data Pyramid (Zero Cross-Split Leakage)

Never train a super-resolution network *solely* on SDSS `256²` without scale or cross-survey supervision — its native PSF (`~1.4″`) contains no sub-arcsecond ground truth. Combine four cleanly tagged streams (`source_stream ∈ {sdss_scale, cross_survey, tng50_skirt, rosse_extreme}`), strictly isolated by 64-bit `objID` / simulation ID / Rosse seed:

| Stream | Resolution & Seeing | Physical Role | Provenance & Split Rule |
|---|---|---|---|
| **1. Nearby low-$z$ SDSS scale-transfer** *(zero extra download)* | `64/128 → 256` on nearby ($z < 0.03$) large `pretrain_v2` galaxies | Immediate real SDSS sub-kpc clumps/arms/dust supervision in exact `(g,r,i)` bands | `pretrain_v2` train IDs only (`probe_v2` strictly excluded) |
| **2. Paired & self-degraded high-res optical surveys** | **HSC-SSP** (`0.168″/px`, `~0.6″` seeing, exact `g,r,i`), **DECaLS** (`0.262″/px`), **Euclid VIS** (`0.10″/px`), **HST ACS/WFC** (`0.05″/px`, GZ: Hubble & `FluxFlow` 19.5k DESI–HST [`arXiv:2605.03749`](https://arxiv.org/abs/2605.03749)), optional **JWST NIRCam** (`0.031″/px`, *see IR caveat below*) | Primary real sub-arcsecond H II knots, dust lanes, and spiral spurs (`256² → 512²/1024²`) — works **without matched SDSS pairs** by applying exact $\mathcal D_{\rm SDSS}$ forward degradation (`1.0″–1.8″` PSF + `0.396″/px` bin + SDSS sky noise) to any HR optical image! | Cross-match on `(RA, Dec)` (`< 3″`) and exclude any object within `10″` of `probe_test` / audit holdouts. **Never mix non-SDSS surveys into Layer 1 (`256²`)** so Layer 1 stays pure SDSS/GZ2. |
| **3. Multi-view radiative-transfer simulations** | **TNG50-SKIRT Atlas DR2** ([`arXiv:2608.01908`](https://arxiv.org/abs/2608.01908), `1,154` $z=0$ galaxies) + **SKIRT-Auriga** (Kapoor et al. 2021, `30` Milky Way-type galaxies × `18` views × `50` UV–submm bands at `2048²–3072²`, `50 pc/px`) + candidate **ARTEMIS / EAGLE-SKIRT** | Paired 3D-consistent HR multi-band stellar emission, dust attenuation & dust emission (note: `50 pc/px` sampling does not resolve literal single stars) | Split strictly by intrinsic galaxy / Subhalo ID (`80/10/10`); never leak viewpoints across splits |
| **4. Rosse Photometric Extreme Pairs** | `LR_256 @ 1.4″` ↔ `HR_1024 @ 0.05″–0.3″` across 45 presets + unbounded extremes | Prevents SR collapse on 12-arm spirals, 3 rings, extended bars, mergers, lenses | Disjoint seed ranges for train/val/test; always audited separately from real observational benchmarks |

**Reproducible matched-catalogue deliverable & Dec 2026 Phased Data Roadmap (M0/S2 prerequisite):** Do not assume object-level GZ2–HST/HSC/Euclid/Roman overlaps before performing an actual coordinate + exposure-footprint cross-match. **Filter every high-resolution catalogue by angular size in pixels (`2·R_e / pixel_scale`)**, not raw telescope pixel scale alone — a nearby large galaxy spanning `400 px` carries far more learnable morphology than a distant `15 px` space cutout!

*Available now (December 2026 — build & validate on these first):*
- **SDSS DR17 / GZ2 (`pretrain_v2`, Layer 1 core):** Native `0.396″/px`, calibrated `(g, r, i)` nanomaggies.
- **Galaxy Zoo DECaLS:** `33,124` published GZ2 cross-classified overlap galaxies (Walmsley et al. 2022, `0.262″/px`).
- **Euclid DR1-Foundation (ESA, Nov 2026):** `~1,900 deg²` of calibrated images, catalogues & spectra; optical **VIS `~0.101″/px`** (with **Galaxy Zoo: Euclid** Q1 labels) + **NISP `Y/J/H`** (`~3×` coarser than VIS; full Euclid DR1 expected ~mid-2027).
- **PHANGS (HST + JWST NIR/MIR + MUSE IFU + ALMA):** `38` primary nearby spirals (`~0.04″/px` HST `NUV/U/B/V/I + Hα`, `~100k` catalogued star clusters) — best multi-wavelength per-galaxy fine detail for Level-2/3 arm/cluster/dust patch supervision (§5.4).
- **COSMOS / COSMOS-Web (+ CEERS/CANDELS) & HST/JWST nearby archives:** `0.03–0.05″/px` space imaging (filter nearby large angular-size galaxies for detail; COSMOS adds 30+ ground bands + GZ labels for smaller/distant systems).
- **DustPedia (`~875` nearby galaxies, UV → submm):** Low spatial resolution, but an ideal **real observational SED benchmark** for validating our Bruzual & Charlot PCA stellar basis + coupled MBB dust energy-balance model (§2.4 & §7.1).
- **OpenUniverse 2024 (Simulated Roman + Rubin — usable now!):** `~70 deg²`, `>1M` simulated images with truth catalogues, noiseless truth images, realistic noisy calibrated images, and IMCOM co-adds using Roman's real PSFs (`galsim.roman`) & bands on AWS S3 (`nasa-irsa-simulations`, prefix `openuniverse2024/roman/`). Ideal for building and end-to-end testing the Roman pipeline before real tiles accumulate (note: no human GZ labels).
- **Multi-view 3D simulations:** **TNG50-SKIRT DR2** ([`arXiv:2608.01908`](https://arxiv.org/abs/2608.01908), `1,154` galaxies) and **SKIRT-Auriga** (`30` galaxies × `18` views × `50` UV–submm bands, `50 pc/px`, Kapoor et al. 2021) — noting single-view real observations at *any* resolution cannot constrain 3D thickness alone, so multi-view sims remain essential (with sim-to-real domain gap audited explicitly).

*Incremental 2027 cloud-native add-on — **Nancy Grace Roman Space Telescope** (launched 30 Aug 2026; first science images released 7 Dec 2026; public on MAST / AWS `us-east-1` with zero proprietary period):*
- **Role in our stack:** Roman WFI (`~0.11″/px`, 8 near-IR/red-optical filters `0.6–2.1 µm` on one detector) has roughly Euclid-VIS resolution and smoother NIR morphology (less dust-lane/knot contrast than optical HST/PHANGS). Use Roman for **massive scale, depth, and matched `0.11″/px` 8-band consistency** as prompt L2 (~48 h) and weekly co-adds grow through 2027 (and L3/L4 formal DRs arrive ~late 2027+). Because Roman produces `~1.4 TB/day` (`~20 PB` over 5 years), run angular-size filtering and cutout extraction **cloud-side on the Roman Research Nexus (AWS `us-east-1`)**, downloading only compact target cutouts — reusing the exact pipeline pre-tested on `OpenUniverse 2024`!

Emit a versioned manifest recording `galaxy_id, sdss_objid, ra, dec, redshift, survey, observation_id, filter, pixel_scale, psf_metadata, image_footprint, resolution, registration_transform, valid_region_mask, calibration_metadata, provenance, licence` and report exact counts of full-galaxy, partial, nuclear, and spiral-arm patch matches.

### 4.1A Forward-Model Band Registry (Never Harmonise / Degrade Multi-Band Observations!)

Rather than resampling and PSF-matching heterogeneous surveys (e.g. degrading `0.10″` Euclid VIS down to `~0.30″` Euclid NISP or `0.396″` SDSS), **forward-model the high-resolution noiseless scene into each observation's own native space**:

```text
model sky (high-res, noiseless, unified linear nJy / nanomaggies; 1 nMgy = 3631 nJy)
  → integrate through band filter transmission curve (SVO FPS) if rendering from SEDs
  → convolve with position-dependent oversampled PSF_b(ra, dec)
  → resample onto band b's native pixel grid via exact WCS transform
  → apply band zero-point & Galactic extinction convention
  → compare against observed cutout weighted by noise/variance map + bad/star/neighbour masks
```

- **Why this wins:** Sharp optical/space bands (`HST`, `Euclid VIS`, `Roman WFI`) retain 100% of their native spatial resolution to constrain spiral arms, knots, and dust lanes; coarser bands (`SDSS`, `Euclid NISP`, ground `u–z`, `DustPedia` IR) remain uncorrupted on their native grids to constrain colours and multi-wavelength SEDs — and **adding Roman prompt products in 2027 requires only adding new band-registry entries, zero changes to comparison code!**
- **Band Registry schema (one YAML/JSON entry per `survey + instrument + filter`):**
  `survey`, `instrument`, `filter`, `filter_curve` (from [SVO Filter Profile Service](http://svo2.cab.inta-csic.es/theory/fps/)), `effective_wavelength`, `pixel_scale`, `product_type` (`native_frame | drizzled | imcom | coadd`), `psf_source` (`STPSF` for Roman/JWST, `galsim.roman` for OpenUniverse, `TinyTim`/empirical for HST, DR1-Foundation PSF products for Euclid, `PSFEx`/HSC PSF picker for ground surveys, empirical unsaturated-star fallback), `psf_oversampling`, `flux_units` + `zero_point` (canonical conversion to `nMgy` / `nJy`), `noise_model` (variance/weight map + correlated-noise flag), `mask_policy` (bad pixels, foreground stars, artefacts, neighbours), `background_policy` (`subtracted | jointly_modelled`), and `galactic_extinction` (`E(B-V)` handling).
- **Fast Splats × Realistic PSFs (two exact options):**
  1. **Analytic GMM-PSF (fast interactive/training):** Approximate each position-sampled oversampled PSF as a `2–4` component Gaussian Mixture (`Σ_obs,k,m = Σ_proj,k + Σ_PSF,b,m`) — preserving exact sub-pixel analytic splatting with zero FFT!
  2. **Oversampled Sub-Pixel Render + Exact FFT PSF (high-precision Roman/JWST diffraction spikes):** Render linear-flux splats at `2×–4×` oversampling matching `psf_oversampling`, FFT-convolve with the exact STPSF/empirical kernel, then WCS-downsample to the band's native grid.
- **Mandatory multi-band comparison guards:** (1) always sample PSFs at the **galaxy's exact field position** (never one global PSF per band); (2) account for **correlated pixel noise** in drizzled/IMCOM/coadd stacks (scale effective variance or add multi-scale residual weights so diagonal variance doesn't over-weight coadds); (3) enforce exact **WCS alignment** (sub-pixel offsets create fake colour gradients!); (4) jointly model or audit **survey background over-subtraction** on large nearby discs; and (5) mask or jointly model bright foreground stars and neighbours.

**Bandpass hygiene & "Telescope Detail" conditioning (`survey_id`, $\sigma_{\rm PSF, tgt}$):**
- **Exact optical anchors first:** HSC-SSP (`g, r, i`) and DECaLS (`g, r, z`) drop straight into SDSS photometry; HST/Euclid optical filters are mapped via linear colour-term regression calibrated on overlap galaxies.
- **JWST near-IR dust caveat:** JWST NIRCam probes near-IR wavelengths that see *through* optical dust lanes rather than being absorbed by them. If incorporating JWST fine stellar structure, always isolate it behind an explicit `survey_id` token and enforce optical SDSS `(g, r, i)` range-space locking via $\mathcal D_{\rm PSF}$ so optical dust absorption and `(g - r)` colours are never overridden.
- **User-facing "Telescope Seeing / Detail" slider:** Conditioning Layer 2 on `(survey_id, σ_PSF_tgt)` lets users smoothly dial sharpness across **`SDSS (1.4″ native 256px) → HSC (0.6″) → Euclid (0.1″) → HST (0.05″)`**, with every setting locked via $\mathcal D_{\rm PSF}$ to downscale back to the exact same `256 × 256` SDSS/GZ2 galaxy.

### 4.2 Conservative Pixel-Space SR Model & Training Objective

- **Architecture:** Compact pixel-space U-Net (`~4–8M` params; optional `2×2` pixel-unshuffle stem for `1024²` browser throughput), taking concatenated `[y_t (3), upsample(I_256) (3), inv_var_mask (1), optional m_rosse (C_m)]` plus FiLM conditioning on `(z_JEPA, σ_PSF_src, σ_PSF_tgt, t, s)`.
- **Objective (`pMF` + `FluxFlow`):** Predict the clean high-resolution linear-flux/asinh target $\hat{x}_{\rm HR}$ on the manifold (**Pixel MeanFlow `pMF`**, [`arXiv:2601.22158`](https://arxiv.org/abs/2601.22158), or **Shortcut Models**, [`arXiv:2410.12557`](https://arxiv.org/abs/2410.12557) if avoiding JVP on MPS), trained with **FluxFlow's observation inverse-variance & source-region weighting** ([`arXiv:2605.03749`](https://arxiv.org/abs/2605.03749)) so bright knots and spiral arms get sharp supervision without hallucinating stars in empty sky.
- **Guaranteed `256²` Consistency Loss & Test-Time Projection:**
  - During training, include an explicit linear-flux downscale-consistency term $\|\mathcal{D}_{\rm PSF}(\hat{x}_{\rm HR}) - I_{256}\|_1$ (masked by `validity_mask(I_256)`).
  - At inference (`2–4` NFE), apply **DDNM / FluxFlow Wiener range–null-space projection** (§2.3) in linear nanomaggies — guaranteeing that downscaling $x_{\rm HR}$ back to `256 × 256` recovers Layer 1's $I_{256}$ within calibrated PSF/noise tolerance.

---

## 5. Layer 3 Engineering Spec: Learned Radiative 3D Gaussian Splats

### 5.1 Physical Representation (`GalaxyGS` Radiative Fields)

Following **GalaxyGS** ([`arXiv:2611.24723`](https://arxiv.org/abs/2611.24723)), avoid opaque RGB spherical harmonics. Represent each galaxy as `K = 2,000–12,000` radiative 3D Gaussians split across:
1. **Stellar emission field (`RadiativeSplat3D`, `CLS_OLD / DISC / YOUNG / KNOT`):** Positive linear nanomaggy flux $F_{k} \in \mathbb R_+^3$ (`g, r, i`), constrained to physically valid optical colours via soft colour-prior regularisation.
2. **Dust attenuation field (`dust_slab` + `CLS_DUST` ellipsoids):** Non-negative optical depth $\tau$ coupled to stellar splats via Cardelli/Calzetti band ratios $(k_g, k_r, k_i)$, producing view-dependent dimming & reddening as inclination sweeps face-on → edge-on.
3. *(Future IR extension)* **Dust thermal emission field:** Optional third field when extending beyond SDSS `(g, r, i)` into WISE/JWST/TNG50-SKIRT infrared bands.

### 5.2 Mode A (Interactive Real-Time): Feed-Forward Residual Splat Predictor (`~20–50 ms`)

Inspired by **Splatter Image** ([`arXiv:2312.13150`](https://arxiv.org/abs/2312.13150)) and **Flash3D** ([`arXiv:2406.04343`](https://arxiv.org/abs/2406.04343)), rather than running slow per-galaxy optimisation on every edit:
1. **Initialise the 3D scaffold from Rosse:** Given hybrid state $\mathcal G = (z, p, c, h)$ (where $p$ is inferred from `c4_lejepa_d4` probes + GZ2/Simard/Rosse `fromVotes` when starting from a real SDSS image, or explicitly set in sandbox mode), Rosse places $K$ initial 3D splats in the galaxy's 3D frame (bulge + thin disc + arms + dust slab).
2. **Predict multi-layer 3D Gaussian residuals in one forward pass:** A lightweight 2D-to-3D encoder–decoder (conditioning on `I_256`, `x_HR`, `z_JEPA`, and Rosse's projected depth/population/dust maps) predicts:
   - **Per-splat refinements** $(\Delta\mathbf p_k, \Delta\mathbf s_k, \Delta\mathbf q_k, \Delta F_{k,gri}, \Delta\tau_k)$ on Rosse's scaffold splats, plus
   - **Residual pixel-aligned multi-layer Gaussians** (`L = 3–4` depth layers: near disc, midplane, far disc, bulge halo) anchored to the Rosse 3D disc plane to capture fine asymmetric features / clumps present in $I_{256}$ / $x_{\rm HR}$ but absent from the parametric scaffold!
3. **Training supervision:** Train end-to-end through the differentiable PyTorch splat renderer (§3 Upgrade 5) on held-out multi-view **TNG50-SKIRT Atlas DR2** galaxies (supervising both the input view $c_0$ and unseen oblique/edge-on views $c_{\rm novel}$!) mixed with Rosse 3D multi-view scenes for extreme morphologies.

### 5.3 Mode B (High-Fidelity *"Refine 3D"*): Multi-Scale `SRGS` + `GalaxyGS` Optimisation

When the user clicks **"Refine 3D"** (or offline for showcase/benchmark galaxies), run `100–300` fast Adam steps directly on the Mode-A initialised `RadiativeSplat3D` buffer minimising:

$$
\mathcal L(G) =
\underbrace{\left\|\mathcal{D}_{\rm PSF}\!\left(R_{\rm HR}(G, c_0)\right) - I_{256}\right\|_1}_{\text{exact } 256^2 \text{ native flux anchor}}
+ \lambda_{\rm HR}\underbrace{\left\|R_{\rm HR}(G, c_0) - x_{\rm HR}\right\|_1}_{\text{learned } 512^2/1024^2 \text{ SR anchor (SRGS)}}
+ \lambda_{\rm mv}\underbrace{\mathcal L_{\rm mv}(G, \{c_m\})}_{\text{TNG50-SKIRT / Flow novel-view prior}}
+ \lambda_{\rm mip}\underbrace{\mathcal L_{\rm 3D\text{-}freq}(G)}_{\text{Mip-Splatting } s_{\min}\text{ & colour/dust priors}},
$$

incorporating **SRGS** ([`arXiv:2404.10318`](https://arxiv.org/abs/2404.10318)) sub-pixel constraints and **GaussianSR** ([`arXiv:2406.10111`](https://arxiv.org/abs/2406.10111)) redundant-primitive pruning so no floaters appear off the galactic plane.

### 5.4 Deep-Zoom Into Spiral Arms, Stars & Dust Lanes (`> 1024px`, `4×–20×` Dives): Neural Anchor-LOD Splats (`Scaffold-GS` / `Octree-GS`) + Moment Conservation

Rather than storing millions of individual stars in VRAM (which would crush browser memory and fill rate) or relying purely on hand-crafted procedural noise when zooming deep into a spiral arm, implement **frustum-culled Neural Hierarchical Level-of-Detail (LOD) Gaussian Splats**, directly combining **Scaffold-GS** ([`arXiv:2312.00109`](https://arxiv.org/abs/2312.00109)), **Octree-GS** ([`arXiv:2403.17898`](https://arxiv.org/abs/2403.17898)), and Rosse's deterministic counter-RNG:

1. **Compact Neural Anchor Features (`f_k ∈ ℝ¹⁶`):** Alongside its geometric/flux fields, each coarse parent `RadiativeSplat3D` carries a small learned `16`-d local astrophysical feature vector `f_k` predicted by Layer 3's encoder (encoding local context: *dusty spiral arm ridge, H II star-forming complex, young OB cluster, old bulge core, tidal stream, or inter-arm disc*).
2. **Continuous Per-Node Camera-Distance / Zoom LOD (Implicit Morton Octree + Smooth Cross-Fade):**
   - At the base macro level (`~4k–16k` neural parent splats = `~640 KB`), a single flat coalesced WGSL compute pass frustum-culls off-screen splats and feeds `drawIndirect` in **`< 0.05 ms`** (faster than building a tree at 10k primitives).
   - Beyond 1 split level (`4× → 100×` continuous fly-throughs), an **implicit Morton-code (Z-order) octree** drives automatic per-region refinement directly from each node's **projected screen radius $r_{\rm px}$** (from camera zoom **and** perspective distance `persp_k(view, rv.z)`):
     - **Near spiral arm right in front of the camera** ($r_{\rm px} > 12\text{ px}$): automatically refines to **LOD 2–4** (resolved OB star clusters, H II nebulae, fine dust filaments).
     - **Far side of the galaxy** ($r_{\rm px} < 4\text{ px}$): stays cheaply at **LOD 0** (coarse neural parent splats).
     - **Off-screen regions:** culled at coarse octree ancestors (`0` splats emitted, zero VRAM stored for unvisited leaves).
   - **Crack-free volumetric cross-fading:** Unlike mesh LOD (which suffers T-junctions/cracks), additive radiative Gaussians smoothly cross-fade $(1-\alpha_{\rm lod})\,G_{\rm parent} + \alpha_{\rm lod}\sum_j G_{{\rm child},j}$ across $r_{\rm px} \in [4, 12]\text{ px}$; combined with moment conservation (§5.4 step 4), transitions have **zero brightness jump and zero popping**.
   - Even for a virtual **`1,000,000+`-star galaxy**, active GPU memory and draw count stay flat at **`~10k–30k` splats (`60–120 FPS` zero-sort additive rendering in WebGPU!)**.
   - **Fast 3D heterogeneous dust attenuation (`1 MB` 3D Dust Volume):** Instead of $O(N_{\rm stars}\times N_{\rm dust})$ loops or pointer-heavy BVH traversal, splat Layer 3's learned `GalaxyGS` dust-attenuation Gaussians **once per galaxy edit** (`< 0.3 ms`) into a thin **`128 × 128 × 32` `r16float` 3D dust-density texture (`1 MB` VRAM)**. On every 60–120 FPS frame, each visible stellar splat integrates exact foreground optical depth $\tau_k$ via `8–12` hardware-trilinear `textureSampleLevel` steps along the camera ray (`< 0.2 ms` total), supporting arbitrary 3D clumpy/filamentary dust lanes with **zero depth sorting**.
3. **Factorised On-Demand Neural Procedural Field (`~50K–200K` params, `< 0.5 MB` FP16, `< 1 ms` compute):**
   - Factorise detail evaluation (inspired by on-demand 3D solid texture synthesis, Gutierrez et al. [`arXiv:2001.04528`](https://arxiv.org/abs/2001.04528); hierarchical `GSGAN` [`arXiv:2406.02968`](https://arxiv.org/abs/2406.02968); and `3DGS-MCMC` [`arXiv:2404.09591`](https://arxiv.org/abs/2404.09591)) so global state is computed **once per edit** and local detail evaluates lazily on GPU without storing huge per-Gaussian feature vectors:
     $$g_{\rm global} = \mathrm{MLP}_{\rm global}(z, p, h), \qquad g_{\rm child} = \mathrm{MLP}_{\rm local}\!\left(g_{\rm global}, f_k, \mathbf r_{\rm local}, \mathrm{pop}_k, \tau_k, \mathrm{lod}, \mathrm{rng}(s, \mathrm{parent\_id}, j)\right).$$
   - **Training data:** Parsec-scale resolved nearby galaxy imaging (e.g. **PHANGS–HST** / nearby HST spirals where individual OB associations, H II regions, and dark dust lanes inside spiral arms are genuinely resolved!) paired with Rosse's deterministic procedural sub-splats as an instant fallback and extreme-mode prior.
   - **Deterministic revisitability:** Because child draws use Rosse's counter-based RNG keyed by `(s, parent_id, j)`, zooming out and diving back into the exact same spiral arm always reveals the exact same stars and dust filaments with zero popping.
4. **Hard Moment-Conserving Projection Layer (Zero Downscale Drift):**
   Whether child sub-splats come from the **Neural Sub-Splat Decoder** or **Rosse's procedural fallback**, the final layer analytically enforces exact conservation of the parent Gaussian's zeroth, first, and second spatial moments $(F, \boldsymbol\mu, \Sigma)$:

$$
\sum_{j=1}^{m} F_j = F,\qquad
\sum_{j=1}^{m} \frac{F_j}{F}\,\boldsymbol\mu_j = \boldsymbol\mu,\qquad
\sum_{j=1}^{m} \frac{F_j}{F}\!\left(\Sigma_j + (\boldsymbol\mu_j - \boldsymbol\mu)(\boldsymbol\mu_j - \boldsymbol\mu)^\top\right) = \Sigma.
$$

*Exact $O(m)$ projection in WGSL compute:*
1. Normalise predicted/sampled positive weights $w_j > 0$ so $F_j = F \cdot w_j / \sum_l w_l$.
2. Centre the weighted child offsets $\boldsymbol\delta_j$ so $\sum (F_j/F)\boldsymbol\delta_j = 0$, compute their empirical covariance $C_\delta = \sum (F_j/F)\boldsymbol\delta_j\boldsymbol\delta_j^\top$, and pick split variance share $\eta \in (0.3, 0.7)$.
3. Set child positions $\boldsymbol\mu_j = \boldsymbol\mu + \sqrt{\eta}\,L_\Sigma C_\delta^{-1/2}\boldsymbol\delta_j$ (where $\Sigma = L_\Sigma L_\Sigma^\top$) and child covariances $\Sigma_j = (1 - \eta)\,\Sigma$. *(Note on nonlinear dust: because $e^{-\tau}$ is nonlinear, preserving integrated dust optical depth $\sum \tau_j = \tau$ does not alone guarantee identical transmittance — validate coarse-vs-fine dust transmittance separately across inclination!)*

**Mathematical consequence:** Zooming into a spiral arm reveals **neurally learned stars, H II regions, and dust lanes at `60–120 FPS`**, and zooming back out or applying $\mathcal D_{\rm PSF}$ mathematically collapses the entire neural micro-cluster hierarchy back to $x_{\rm HR}$ (`1024²`) and $I_{256}$ (`256²` GZ2) with **zero photometric drift**.

### 5.5 Preview-to-Scene Consistency & Independently Anchored Bidirectional Distillation

When a user selects a favourite `256²` Flow-Map thumbnail $x_F$ and commits it to 3D, **never silently substitute an unrelated galaxy**:
- **Thumbnail-conditioned 3D decoding:** Condition Layer 3 explicitly on the selected thumbnail's spatial features, $S = Q_\psi(z, p, h, s, x_F)$, penalising preview-to-scene mismatch $\mathcal L_{\rm match} = \|\mathcal D_{\rm PSF}(R(S, c, b)) - x_F\|$ (with optional 50-step post-commit refinement).
- **Bidirectional distillation without mutual error reinforcement (Stage A–H curriculum):**
  - *Flow Map → Gaussian Decoder (`L_F_to_S`):* Frozen Layer-1 flow-map snapshots provide supplementary observational texture/appearance supervision for the Gaussian decoder (filtered by independent `supervised_vit_s16` / `statmorph` checks so bad samples never poison 3D geometry).
  - *Gaussian/Rosse → Flow Map (`L_S_to_F`):* Controlled Rosse/3DGS renders supply exact structural supervision for extreme morphologies (`12–50` arms, `10` rings, extended bars) and multi-view preview consistency while retaining dominant real-SDSS supervision.
  - *Strict anti-collapse curriculum:* **(A)** Freeze LeJEPA → **(B)** Train Flow Map on real SDSS → **(C)** Train Radiative Gaussian Decoder on real SDSS + Rosse + multi-view SKIRT-Auriga/TNG50-SKIRT (plus offline per-galaxy **GalaxyGS** teacher scenes amortised into $Q_\psi$) → **(D)** Frozen Flow appearance distillation into 3DGS → **(E–F)** Controlled 3DGS/Rosse counterfactual & extreme augmentation into Flow Map (keeping heavy real-SDSS weight) → **(G)** Preview-to-scene alignment → **(H)** Iterate *only* if independent held-out evaluators improve!

**Solving Gaussian permutation invariance for `GalaxyGS offline teacher → Learned scene decoder`:**
Because two valid Gaussian sets for the same galaxy have no 1-to-1 primitive correspondence, supervise $Q_\psi$ from offline GalaxyGS teachers via **three permutation-free channels**:
1. **Canonical 3D Field Voxelisation (`R²-Gaussian` differentiable voxeliser [`arXiv:2405.20693`](https://arxiv.org/abs/2405.20693) + `GaussianCube` optimal transport [`arXiv:2403.19655`](https://arxiv.org/abs/2403.19655) / `TRELLIS` structured 3D latents [`arXiv:2412.01506`](https://arxiv.org/abs/2412.01506)):** Analytically evaluate both the teacher's and student's radiative Gaussian fields onto a canonical thin-disc **`32 × 32 × 8` (or `64 × 64 × 16`) galaxy-frame 3D grid** storing `(j_star(r), κ_dust(r), j_dust(r))` — giving dense, exact 3D volumetric supervision with **zero primitive-matching ambiguity**!
2. **Canonical Pose-Free Frame (`NoPoSplat` [`arXiv:2410.24207`](https://arxiv.org/abs/2410.24207) + Rosse anchor frame):** Predict all splats in the galaxy's canonical frame (disc in $z = 0$, major axis/bar along $+x$) so $Q_\psi$ never wastes capacity learning arbitrary camera rotations; camera $c$ acts strictly at render time.
3. **Held-Out Multi-View & Multi-Wavelength Rendered Radiative Loss:** Always anchor end-to-end training through the differentiable radiative renderer on unseen viewing angles and bands.

### 5.6 Core Scientific Experiment (Extending GalaxyGS to Single-View) & Publication Roadmap

To test cleanly whether LeJEPA + Rosse structural priors solve GalaxyGS's explicitly stated future-work bottleneck (single-view radiative galaxy reconstruction), pre-register the **8-arm held-out multi-view benchmark** on TNG50-SKIRT DR2 & SKIRT-Auriga:

| Arm | Method | Role |
|---|---|---|
| **A** | Multi-view GalaxyGS per-scene optimisation | Reference upper bound (not attainable from 1 view) |
| **B** | Single-view GalaxyGS optimisation, no structural prior | Unconstrained 1-view lower baseline |
| **C** | Single-view optimisation + Rosse procedural prior | Isolates explicit geometric prior |
| **D** | Single-view optimisation + frozen LeJEPA (`c4_lejepa_d4`) prior | Isolates learned SSL morphological prior |
| **E** | Single-view optimisation + **both Rosse & LeJEPA priors** | Tests synergy of explicit + learned priors |
| **F** | Amortised feed-forward conditional Gaussian decoder $Q_\psi$ (Mode A) | Real-time browser inference test |
| **G** | Amortised decoder + short per-scene refinement (Mode B) | Speed–accuracy Pareto frontier |
| **H** | Amortised decoder + anchored bidirectional flow-map distillation | Tests cross-renderer distillation gain |

**Three-paper research roadmap** (subject to experimental outcomes & novelty audits):
1. **Paper 1 — *Galaxy-JEPA*:** Self-supervised physical morphology representations (`c4_lejepa_d4` vs I-JEPA/MoCo/MAE/Supervised, full `E0–E23` ladder, `Axes A–H`, `S.Cleaner` causal circuits).
2. **Paper 2 — *Galaxy Gaussian Splatter*:** Extending GalaxyGS to single-view amortised radiative Gaussian fields via LeJEPA + Rosse structural priors (Arms `A–H`, multi-view/multi-wavelength evaluation, optional bidirectional flow-map distillation).
3. **Paper 3 — *Neural Procedural Galaxy Generation*:** Embedding-derived deterministic seeds, moment-conserving hierarchical LOD splats, matched-survey SR, unrestricted extreme editing, and zero-sort WebGPU browser execution.

---

## 6. Staged Implementation Plan & Quantitative Acceptance Gates

Sequenced strictly **after PR #8 (`exp/phase5-d4-and-moco`) → PR #9 (`exp/phase6-full-ladders-and-circuits`) → PR #10 (`exp/phase7-flow-generator`, Layer 1)**:

| Stage | Deliverable | Concrete Quantitative Gate |
|---|---|---|
| **S0 · Rosse Photometric Splat Pass & PyTorch Twin** | Add `splat.wgsl`, continuous `dust_tau` reddening, anisotropic ellipsoids, unbounded extreme params in Rosse + matching PyTorch differentiable renderer (`src/galaxy_jepa/splats/renderer.py`). | `splat.wgsl` vs PyTorch parity `max\|Δ\| < 1e-4` FP32; flux conservation across `256² → 1024²` & PSF `0.05″ → 1.4″` `< 0.5%`; all 582 existing Rosse v21 ink goldens stay 100% green; zero-sort WebGPU `1024²` render `≥ 60 FPS` on desktop GPU for `10k` splats. |
| **S1 · Layer 1 Anchor (`generator_brief.md`, PR #10)** | Native `256 × 256` SDSS/GZ2 flow generator (`FM → SoFlow / pMF / Shortcut`) conditioned on frozen `c4_lejepa_d4` `mean_b11` (+ optional conditional-dropout Rosse map `m` for extreme mode). | Clears PR #10 gates (`supervised_vit_s16` Galaxy-FD/KID, `statmorph` morphology/sky stats, `≤ 33 ms` WebGPU p95); extreme mode reproduces 12-arm / 3-ring / extended-bar structure without collapsing to 2-arm spirals. |
| **S2 · Layer 2 Learned Null-Space SR (`256² → 512²/1024²`)** | Conservative pixel-space `FluxFlow`/`pMF` SR trained on SDSS scale-transfer + paired `SDSS↔HSC/DESI–HST` + TNG50-SKIRT + Rosse extreme pairs, with DDNM/Wiener $\mathcal D_{\rm PSF}$ projection. | Downscaled `D_PSF(x_HR)` matches $I_{256}$ (`PSNR ≥ 45 dB` noiseless / within calibrated sky $\sigma$ on noisy SDSS, flux error `< 1%`); beats bicubic & unconstrained SR on held-out HSC/HST `statmorph` Gini/$M_{20}$/asymmetry & radial power spectrum; zero hallucinated background sources in outer sky ring. |
| **S3 · Differentiable `GalaxyGS` Validation (Mode B)** | Validate 3D radiative Gaussian fields + `SRGS` multi-scale loss on held-out multi-view `TNG50-SKIRT DR2` galaxies (and Rosse extreme 3D scenes). | Beats 2D affine bulge+disc warp & Zero-1-to-3 2D baseline on held-out novel-view SSIM/PSNR & `(g-r)` dust-reddening slope vs inclination; exact `256²` flux lock maintained at anchor view $c_0$. |
| **S4 · Interactive Feed-Forward 3D Splat Predictor (Mode A)** | `Flash3D` / `Splatter Image`-style residual splat predictor initialised from Rosse 3D scaffold, exported to ONNX/WebGPU. | Warm WebGPU inference `≤ 50–100 ms` per galaxy update; recovers `≥ 90%` of Mode-B novel-view quality without per-galaxy optimisation; zero flat-billboard collapse at `i = 75°–88°` edge-on. |
| **S5 · Unified Browser Sandbox Integration** | End-to-end WebGPU app: `L2` parser + `384`-d $(\lambda,\beta)$ controller + Layer 1 (`256²`) + Layer 2 (`512²/1024²` SR) + Layer 3 (`GalaxyGS` splats) + `> 1024px` moment-conserving splits + one-click **Photometric 3DGS ↔ Rosse Ink** toggle. | Zero non-finite outputs; smooth `5–16 ms` Rosse drag → debounced neural refinement → `60 FPS` 3D orbit; moment-conserving `9×` dive downscales back to $I_{256}$ with `< 0.5%` flux drift; tested on M-series & RTX desktop + CPU worker fallback. |

---

## 7. Deep Technical Traps, Research-Backed Fixes & Minimal Winning MVP Spine

### 7.1 Eight Concrete Failure Modes & Their Exact Fixes

1. **Single-view 3D posterior collapse (blurry edge-on discs):** A deterministic L1/L2 decoder $S = Q_\psi(z, p, x_F)$ averages over ambiguous vertical disc thicknesses $h_z$, bar buckling, and dust heights — producing fuzzy pancakes when tilted edge-on. *Fix:* Parameterise ambiguous vertical/3D depth degrees of freedom (`z_pos, s_z, dust_z_profile`) via a **tiny 2–4 step conditional flow-matching head (or CVAE stochastic latent `h`)** on the canonical `32×32×8` grid (`DiffGS`/`TRELLIS`/`GaussianCube` pattern), sampling a sharp posterior draw from root seed `s` — and exposing *"Reroll 3D depth"* while keeping the face-on `256²` view identical!
2. **Global pooling throws away spatial layout during Thumbnail → 3D commit (`GS-LRM` / `AnySplat` pattern):** Globally pooled `mean_b11` (`384`-d) is $D_4$-invariant in `c4_lejepa_d4` and discards spiral phase, PA, and companion locations. *Fix:* When committing $x_F$ (or an uploaded real SDSS image) to 3D, pass **`c4_lejepa_d4`'s frozen dense `16×16 × 384` block-11 patch tokens $T(x_F)$** directly into $Q_\psi$ (mirroring `GS-LRM` / `AnySplat` ViT-token → 3DGS unpatchification, zero extra vision encoder required!).
3. **Uncoupled Optical ↔ Infrared dust fields (`GalaxyGS` limitation → coupled local MBB energy balance):** Because `GalaxyGS` treats `S_att` and `S_dust` independently, increasing dust in Optical does not warm up IR emission. *Fix:* On our `64×64×16` 3D volume grid, compute a fast local UV/optical radiation field $U(\mathbf r) = (K_{\rm rad} * j_{\rm UV/opt})(\mathbf r)$ (`< 0.2 ms` separable 3D blur) and couple dust emission via a **soft local modified-blackbody (MBB) energy-balance prior** $L_{{\rm IR},k} \approx \eta_{\rm local}\,M_{{\rm dust},k}\,U(\mathbf p_k)$, $T_{{\rm dust},k} \propto U(\mathbf p_k)^{1/(4+\beta_{\rm dust})}$ — allowing learned local geometry/grain-size residuals (respecting SKIRT/JWST findings that strict global energy balance breaks down under clumpy star–dust geometry!).
4. **Cross-survey astrometric jitter, SDSS sky over-subtraction & epoch transients (`SDSS ↔ HSC / HST`):** A `0.3″` astrometric shift is `< 1` SDSS pixel but **`6` HST pixels**; SDSS over-subtracts faint outskirts; and 15–20 year gaps cause proper-motion stars and cosmic rays to appear in only one survey. *Fix:* Combine WCS + sub-pixel phase-correlation pre-registration with a **±3 HR-px differentiable shift tolerance**, a **per-stamp affine sky-pedestal + linear colour-term nuisance layer**, and **FluxFlow inverse-variance / sigma-clipped Huber losses** (plus `asinh`-stretched loss terms alongside linear flux conservation, matching `GalaxyGS` and `generator_brief.md` so bright cores don't drown out faint spiral arms by `1000×`).
5. **Sim-to-real & procedural domain shift:** Over-weighting Rosse pairs makes real SDSS galaxies look smooth/synthetic. *Fix:* Provenance-tag every stream, keep real observations (`SDSS scale-transfer + FluxFlow DESI–HST + GZ2–DECaLS/HSC`) dominant for `Realistic` mode, and audit held-out real `statmorph` & `supervised_vit_s16` Galaxy-FD at every ablation.
6. **Noise amplification in DDNM null-space projection:** Naïve noiseless $\mathcal D_{\rm PSF}^\dagger$ amplifies SDSS sky noise into fake stars at `1024²`. *Fix:* Use FluxFlow's Wiener-regularised $\mathcal W_{\rm PSF}$ with calibrated SDSS sky variance $\Sigma_{\rm noise}$ and audit outer-ring sky MAD/false-source rate on every checkpoint.
7. **Zoom-in Gaussian needle floaters:** Unregularised 3DGS spawns hyper-bright needles that explode on orbit/zoom. *Fix:* Enforce Mip-Splatting's 3D scale floor $s_{\min}$, aspect-ratio caps, positive linear fluxes, and `GaussianSR` pruning.
8. **Avoiding the "13-Phase Sprawl Trap" — Minimal Winning MVP Execution Spine:** Do not build all 13 phases simultaneously. Ship **four independently valuable milestones** after PR #8–#9 (**Paper 1: Galaxy-JEPA**):
   - **MVP-1 (PR #10 — Layer 1):** Native `256²` SDSS/GZ2 conditional flow generator (`FM → SoFlow / pMF`) + `384`-d steering + WebGPU viewer.
   - **MVP-2 (PR #11a — Rosse Photometric Splat Pass + `L2` Language Parser):** `splat.wgsl` + continuous `dust_tau` reddening + `fromVotes + Δp_θ(z)` MLP + tiny `L2` (~2.2M) parser + continuous $(\lambda, \beta)$ Realistic→Unrestricted controls (`60 FPS` 3D sandbox).
   - **MVP-3 (PR #11b — Paper 2 Core Proof):** Clean-room `GalaxyGS` reproduction on **TNG50-SKIRT DR2** + **SKIRT-Auriga** → execute the **8-arm Single-View Benchmark (`A–H`)** using `c4_lejepa_d4` dense `16×16` patch tokens + Rosse 3D scaffold + `32×32×8` canonical voxel supervision + stochastic vertical latent `h`!
   - **MVP-4 (PR #11c — Layer 2 Multi-Survey SR & Deep Zoom):** Stack `FluxFlow`-style `256² → 1024²` SR (starting with ready-made nearby-SDSS scale-transfer + `FluxFlow` 19.5k DESI–HST + `GZ2–DECaLS` 33k before custom HST scraping) + moment-conserving LOD zoom + coupled local-MBB multi-wavelength dust energy balance.

---

## 8. Verified Primary References

1. **Wu, Y., Zhu, J., Yılmaz, D., Kawata, D. & Wang, H. (2026)** ‘Multi-Band Galaxy Novel-View Synthesis with Radiative Gaussian Fields’ (**GalaxyGS**). https://arxiv.org/abs/2611.24723
2. **Baes, M. et al. (2026)** ‘The TNG50-SKIRT Atlas: Spatially resolved synthetic galaxies from the ultraviolet to the submillimetre (DR2)’. https://arxiv.org/abs/2608.01908
3. **Liu, S. et al. (2026)** ‘FluxFlow: Conservative Flow-Matching for Astronomical Image Super-Resolution’ (19.5k DESI–HST pairs + Wiener test-time consistency). https://arxiv.org/abs/2605.03749
4. **Wang, Y., Yu, J. & Zhang, J. (2023)** ‘Zero-Shot Image Restoration Using Denoising Diffusion Null-Space Model’ (**DDNM / DDNM+**, ICLR 2023). https://arxiv.org/abs/2212.00490
5. **Lu, Y., Lu, S., Sun, Q., Zhao, H., Jiang, Z., Wang, X., Li, T., Geng, Z. & He, K. (2026)** ‘One-step Latent-free Image Generation with Pixel Mean Flows’ (**pMF**, ICML). https://arxiv.org/abs/2601.22158
6. **Frans, K., Hafner, D., Levine, S. & Abbeel, P. (2024)** ‘One Step Diffusion via Shortcut Models’. https://arxiv.org/abs/2410.12557
7. **Yu, Z., Chen, A., Huang, B., Sattler, T. & Geiger, A. (2024)** ‘Mip-Splatting: Alias-free 3D Gaussian Splatting’ (CVPR 2024). https://arxiv.org/abs/2311.16493
8. **Feng, X., He, Y., Wang, Y. et al. (2024)** ‘SRGS: Super-Resolution 3D Gaussian Splatting’. https://arxiv.org/abs/2404.10318
9. **Hu, J., Xia, B., Chen, B., Yang, W. & Zhang, L. (2024/2025)** ‘GaussianSR: High Fidelity 2D Gaussian Splatting for Arbitrary-Scale Image Super-Resolution’ (AAAI 2025). https://arxiv.org/abs/2407.18046
10. **Yu, X., Zhu, H., He, T. & Chen, Z. (2024)** ‘GaussianSR: 3D Gaussian Super-Resolution with 2D Diffusion Priors’. https://arxiv.org/abs/2406.10111
11. **Szymanowicz, S., Rupprecht, C. & Vedaldi, A. (2023/2024)** ‘Splatter Image: Ultra-Fast Single-View 3D Reconstruction’ (CVPR 2024). https://arxiv.org/abs/2312.13150
12. **Szymanowicz, S., Insafutdinov, E., Zheng, C., Campbell, D., Henriques, J.F., Rupprecht, C. & Vedaldi, A. (2024/2025)** ‘Flash3D: Feed-Forward Generalisable 3D Scene Reconstruction from a Single Image’ (3DV 2025). https://arxiv.org/abs/2406.04343
13. **Han, Y., Xu, C., Ye, X., Bi, W., Dong, Z. & Ma, Y. (2026)** ‘WebSplatter: Enabling Cross-Device Efficient Gaussian Splatting in Web Browsers via WebGPU’. https://arxiv.org/abs/2602.03207
14. **Kerbl, B., Kopanas, G., Leimkühler, T. & Drettakis, G. (2023)** ‘3D Gaussian Splatting for Real-Time Radiance Field Rendering’. https://arxiv.org/abs/2308.04079
15. **Lu, T., Yu, M., Xu, L., Xiangli, Y., Wang, L., Lin, D. & Dai, B. (2024)** ‘Scaffold-GS: Structured 3D Gaussians for View-Adaptive Rendering’ (CVPR 2024). https://arxiv.org/abs/2312.00109
16. **Ren, K., Jiang, L., Lu, T., Yu, M., Xu, L., Ni, Z. & Dai, B. (2024)** ‘Octree-GS: Towards Consistent Real-time Rendering with LOD-Structured 3D Gaussians’. https://arxiv.org/abs/2403.17898
17. **Bruzual, G. & Charlot, S. (2003)** ‘Stellar population synthesis at the resolution of 2003’, *MNRAS*. https://arxiv.org/abs/astro-ph/0309134
18. **Kapoor, A.U. et al. (2021)** ‘High-resolution synthetic UV–submm images for simulated Milky Way-type galaxies from the Auriga project’ (**SKIRT-Auriga**), *MNRAS*. https://doi.org/10.1093/mnras/stab2043
19. **Walmsley, M. et al. (2022)** ‘Galaxy Zoo DECaLS: Detailed visual morphology measurements from volunteers and deep learning for 314 000 galaxies’ (33,124 GZ2 cross-classified overlap), *MNRAS*, 509(3), 3966. https://academic.oup.com/mnras/article/509/3/3966/6378289
20. **Hyun, S. & Heo, J.-P. (2024)** ‘GSGAN: Adversarial Learning for Hierarchical Generation of 3D Gaussian Splats’ (NeurIPS 2024). https://arxiv.org/abs/2406.02968
21. **Kheradmand, S. et al. (2024)** ‘3D Gaussian Splatting as Markov Chain Monte Carlo’. https://arxiv.org/abs/2404.09591
22. **Gutierrez, J., Rabin, J., Galerne, B. & Hurtut, T. (2020)** ‘On Demand Solid Texture Synthesis Using Deep 3D Networks’. https://arxiv.org/abs/2001.04528
23. **Salmon, J.K., Moraes, M.A., Dror, R.O. & Shaw, D.E. (2011)** ‘Parallel Random Numbers: As Easy as 1, 2, 3’. https://doi.org/10.1145/2063384.2063405
24. **Jarzynski, M. & Olano, M. (2020)** ‘Hash Functions for GPU Rendering’, *JCGT*. https://jcgt.org/published/0009/03/02/
25. **Zha, R., Lin, T.J., Cai, Y., Cao, J., Zhang, Y. & Li, H. (2024)** ‘R²-Gaussian: Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction’ (NeurIPS 2024). https://arxiv.org/abs/2405.20693
26. **Zhang, B., Cheng, Y., Yang, J., Wang, C., Zhao, F., Tang, Y., Chen, D. & Guo, B. (2024)** ‘GaussianCube: A Structured and Explicit Radiance Representation for 3D Generative Modeling’ (NeurIPS 2024). https://arxiv.org/abs/2403.19655
27. **Xiang, J., Lv, Z., Xu, S., Deng, Y., Wang, R., Zhang, B., Chen, D., Tong, X. & Yang, J. (2024/2025)** ‘Structured 3D Latents for Scalable and Versatile 3D Generation’ (**TRELLIS**). https://arxiv.org/abs/2412.01506
28. **Ye, B., Liu, S., Xu, H., Li, X., Pollefeys, M., Yang, M.-H. & Peng, S. (2024/2025)** ‘No Pose, No Problem: Surprisingly Simple 3D Gaussian Splats from Sparse Unposed Images’ (**NoPoSplat**). https://arxiv.org/abs/2410.24207
29. **Rosse** — Browser-native WebGPU/WGSL 3D galaxy geometry & hand-drawn ink engine (CPU worker twin, counter-based RNG, 3D Sérsic/boxy-peanut bulges, `dust_tau` ray-slab optical depth, N-body mergers/shells, GPU lensing, GZ2 `fromVotes`): https://github.com/Ma1achy/Rosse
30. **Roman Space Telescope & Multi-Survey Observation Resources (as of Dec 2026):** Roman at MAST (https://archive.stsci.edu/missions-and-data/roman), Roman Data Releases (https://roman-docs.stsci.edu/data-handbook/wfi-data-levels-and-products/data-releases), OpenUniverse 2024 Roman+Rubin simulations on AWS S3 `nasa-irsa-simulations` (https://irsa.ipac.caltech.edu/data/theory/openuniverse2024 ; https://registry.opendata.aws/openuniverse2024/), Euclid DR1-Foundation (https://www.cosmos.esa.int/web/euclid/euclid-dr1), and SVO Filter Profile Service (http://svo2.cab.inta-csic.es/theory/fps/).
