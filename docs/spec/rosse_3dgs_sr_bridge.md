# Rosse × Learned Super-Resolution × Radiative 3D Gaussian Splatting: Research & Engineering Specification

**Status:** Vetted architectural & research specification (PR #11b–c / Phase 10, strictly sequenced *after* PR #8 matched SSL → PR #9 full ladders & circuits → PR #10 native `256²` SDSS flow generator).  
**Companion specs:** [`docs/spec/generator_brief.md`](generator_brief.md) (Layer 1 — native `256 × 256` SDSS/GZ2 flow-matching generator), [`docs/spec/language_steering_and_view_editing_brief.md`](language_steering_and_view_editing_brief.md) (tiny `L2` semantic parser, `384`-d adjustable-prior $(\lambda,\beta)$ controller, counterfactual editing & novel-view synthesis).  
**External sibling repository:** [`Ma1achy/Rosse`](https://github.com/Ma1achy/Rosse) (WebGPU/WGSL + CPU-twin 3D galaxy geometry & hand-drawn ink engine).

---

## 1. Executive Summary, Three-Layer Stack & Collision-Free State Contract

Galaxy-JEPA aims to be both a **scientifically faithful SDSS/Galaxy Zoo morphology explorer** and an **interactive 3D browser-native galaxy sandbox** supporting both realistic and deliberately extreme morphologies (12 spiral arms, 3 concentric rings, extended bars, torn mergers, gravitational lenses).

### 1.1 Canonical 6-Tuple Persistent State (Collision-Free Notation)

To prevent symbol collisions across companion specs (reserving $(t, s)$ strictly for two-time flow maps and $b$ for photometric band), represent every active galaxy as a persistent, serialisable 6-tuple separating intrinsic structure from camera and instrument state:

$$
\mathcal{G} = (z,\, p,\, \eta_{\rm 3D},\, \mathrm{seed},\, \mathrm{cam},\, \mathrm{obs}), \qquad
S = Q_\psi(z, p, \eta_{\rm 3D}, \mathrm{seed}, x_F), \qquad
x_b = R_b(S, \mathrm{cam}, \mathrm{obs}),
$$

where:
- **$z \in \mathbb R^{384}$:** frozen `c4_lejepa_d4` `mean_b11` morphology embedding (`z_original` immutable at creation; `z_current` editable);
- **$p$:** explicit intrinsic structural parameters (bulge, disc, arms, bar, rings, dust, clumps — unbounded in `Unrestricted` mode);
- **$\eta_{\rm 3D}$:** compact stochastic 3D scene latent (sampling ambiguous vertical thickness / dust height / fine phase rather than regressing to a blurry mean);
- **$\mathrm{seed}$:** persistent deterministic root seed (derived once from canonically quantised `z_original`, never re-hashed on edits);
- **$\mathrm{cam}$:** camera geometry (inclination, PA, azimuth, zoom / perspective distance);
- **$\mathrm{obs}$:** astronomical observation & instrument state (bandpass, PSF FWHM, sky noise, diffraction spikes, tone-map).

**Changing $\mathrm{cam}$ or $\mathrm{obs}$ never regenerates $S$**; changing zoom reveals persistent LOD detail rather than re-rolling stars. *(Note: this refines the 4-tuple $(z, p, c, h)$ in `language_steering_and_view_editing_brief.md` §9A.3 by splitting $c \mapsto (\mathrm{cam}, \mathrm{obs})$ and $h \mapsto (\eta_{\rm 3D}, \mathrm{seed}, x_0)$.)*

### 1.2 Three-Layer Stack & MVP Delivery Order

Each layer is independently shippable and scientifically gated:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 1 — MVP-1 / PR #10 (FIRST & CORE ANCHOR): Native 256² SDSS Flow Gen    │
│   FM → 1/2/4-NFE SoFlow / Pixel MeanFlow (pMF) / Shortcut in stamps.f16      │
│   Trained ONLY on 809,620 real native 256×256 SDSS DR17 stamps + c4_lejepa z │
│   (Optional Rosse conditioning map m via dropout only for extreme modes)     │
│   Output: rapid 128²/256² thumbnails & native 256² anchor I_256              │
└──────────────────────────────────┬───────────────────────────────────────────┘
                                   │  Select favourite thumbnail x_F = I_256
                                   ▼  & commit to persistent 3D / HR pipeline
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 3 CORE — MVP-2 & MVP-3 / PR #11a–b: Rosse Photometric + Radiative 3DGS │
│   MVP-2 (PR #11a): Rosse splat.wgsl + continuous dust reddening + L2 parser  │
│   MVP-3 (PR #11b): GalaxyGS 3-field radiative 3DGS on TNG50-SKIRT DR2        │
│   Mode A: Frozen LeJEPA ViT-S/16 + ~2–3M DPT/conv skip (~35–80 ms on commit) │
│   Mode B: Optional "Refine 3D" multi-scale SRGS + GalaxyGS optimisation      │
│   + One-click toggle: Photometric 3DGS ↔ Rosse Paper/Chalkboard Ink          │
└──────────────────────────────────┬───────────────────────────────────────────┘
                                   │  Exact linear surface-brightness lock D_PSF
                                   ▼  (Polyphase-FFT / CG Wiener consistency)
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 2 — MVP-4 / PR #11c: Learned Null-Space Super-Resolution               │
│   Browser default: 256² → 512² (2×2 pixel-unshuffle, <128 MiB WebGPU safe);  │
│   Offline/desktop tier: 256² → 1024²; 3DGS renders natively at 1024²+ 60 FPS │
│   Trained via Forward-Model Band Registry on SDSS petroRad scale-transfer +  │
│   FluxFlow DESI–HST + GZ2–DECaLS + HSC + Euclid DR1-F + PHANGS + Rosse       │
└──────────────────────────────────────────────────────────────────────────────┘
```

*(Runtime cadence summary — see [§5.3](#53-three-tier-neural-execution-cadence--deep-zoom-procedural-detail): heavy semantic networks (**LeJEPA ViT-S/16**, flow maps, DPT 3D lifter) run **once on commit**, live 3D fine-scale detail runs **on-demand per zoom crossing** inside a `< 1 ms` cached WGSL compute shader, and orbiting/zooming runs at **60–120 FPS** with optional `1–3 ms` screen-space optics.)*

*(Verification note on **GalaxyGS**, [`arXiv:2611.24723`](https://arxiv.org/abs/2611.24723): as of December 2026 no public code repository or fitted-scene release is indexed yet. Plan clean-room reproduction from the paper's equations while optionally contacting the authors regarding implementation availability.)*

---

## 2. Exact Flux-Conserving Physics & Mathematical Contract

### 2.1 Canonical Unit Standard & Native `stamps.f16 ↔ F_c` Bijection

All downscaling, PSF convolution, Wiener projection, and radiative Gaussian splat blending **must operate in linear calibrated flux/surface-brightness space, never in post-`asinh` or display RGB space**.

- **Canonical multi-resolution pixel unit (fixes 16× flux-vs-surface-brightness ambiguity):** Express every multi-resolution optical image (`I_256`, `x_HR`, `R_HR`) in **surface brightness per native SDSS pixel area**: $\mathrm{nMgy} / (0.396″)^2$ (with exact SI conversion **$1\text{ nMgy} = 3631\text{ nJy}$** for cross-survey Band Registry compatibility). Under this unit:
  1. `I_256` (`0.396″/px`) is numerically identical to SDSS calibrated frame nanomaggies $F_c$;
  2. $\mathrm{AreaAvg}_{256}$ from `512²` ($r=2$) or `1024²` ($r=4$) to `256²` **strictly conserves total integrated flux** ($\sum_{\rm SDSS} = r^{-2}\sum_{\rm HR}$);
  3. `AsinhStretch(q=4.0)` + `Normalise(μ, σ)` keeps the **exact same dynamic range** across `256²`, `512²`, and `1024²`;
  4. In `splat.wgsl`, each Gaussian's analytic 2D density in target pixels (`px_HR⁻²`) is multiplied by $r^2 = (0.396″ / \mathrm{scale}_{\rm HR})^2$ so the rendered pixel values are directly in $\mathrm{nMgy}/(0.396″)^2$.

From `src/galaxy_jepa/data/transforms.py` (`normalisation_hash = 246d8de6ba9a`; load exact FP64 constants at runtime from `configs/pretrain_v2.yaml` `NormalisationFreeze`, never rounded display literals):

$$
x_c = \frac{\operatorname{arcsinh}(4 F_c)/\operatorname{arcsinh}(4) - \mu_c}{\sigma_c},\qquad
F_c = \frac{1}{4}\sinh\!\big(\operatorname{arcsinh}(4)\cdot(\sigma_c x_c + \mu_c)\big),
$$

with $r$-band `gain = 900 e-/nMgy`. **Linear sky noise conversion:** the `stamps.f16` sky noise $\sigma_{\rm sky, f16} \approx (0.395, 0.466, 0.598)$ (`lejepa.py:70`) maps near sky ($F_c \approx 0$) to linear nanomaggies via $\sigma_{\rm sky, nMgy} \approx \frac{\operatorname{arcsinh}(4)}{4}\,\sigma_c\,\sigma_{\rm sky, f16} \approx \mathbf{(0.0166,\, 0.0268,\, 0.0448)\text{ nMgy}}$ (never inject `0.395–0.598` directly into linear nanomaggies!).

### 2.2 Exact Downscale + PSF Operator $\mathcal{D}_{\rm PSF}$ (FWHM vs $\sigma$ Strictly Separated)

**Strict convention:** Quote all telescope seeing values in **FWHM (arcsec)** in tables/UI, and always convert explicitly via $\sigma = \mathrm{FWHM} / 2.35482$ inside every formula (e.g., SDSS median seeing `FWHM ≈ 1.4″` $\Rightarrow \sigma_{\rm SDSS} \approx 0.595″$; HSC `FWHM ≈ 0.60″` $\Rightarrow \sigma \approx 0.255″$; Euclid VIS `0.101″/px` has PSF **`FWHM ≈ 0.17″`** $\Rightarrow \sigma \approx 0.072″$; HST ACS `0.05″/px` has PSF **`FWHM ≈ 0.09″`** $\Rightarrow \sigma \approx 0.038″$). Never conflate pixel scale with PSF $\sigma$ or `psfWidth_r` (which is FWHM) with $\sigma$.

In canonical surface-brightness units $\mathrm{nMgy}/(0.396″)^2$:

$$
\mathcal{D}_{\rm PSF}(x_{\rm HR}) = \mathrm{AreaAvg}_{256}\!\left(K_{\rm match} * x_{\rm HR}\right),\qquad
\sigma_{\rm match}^2 = \max\!\left(\sigma_{\rm SDSS}^2 - \sigma_{\rm HR}^2,\, 0\right).
$$

### 2.3 Regularised Wiener Range–Null-Space Consistency (Banning Unregularised $\mathcal{D}_{\rm PSF}^\dagger$)

Following **DDNM+** ([`arXiv:2212.00490`](https://arxiv.org/abs/2212.00490)) and **FluxFlow** ([`arXiv:2605.03749`](https://arxiv.org/abs/2605.03749)), **never compute an unregularised pseudo-inverse $\mathcal{D}_{\rm PSF}^\dagger$**: at `1024²`, $\sigma_{\rm match} \approx 6.0$ HR px gives Fourier damping $\sim 1.5\times 10^{-5}$ ($\kappa \sim 10^{10}$), exploding on FP32/FP16 rounding noise even for noiseless inputs!

Instead, enforce consistency strictly in **FP32 linear nanomaggies** via:
1. **Training-time consistency loss:** $\mathcal{L}_{\rm cons} = \big\|M_{\rm valid}^{\rm eroded} \odot (\mathcal{D}_{\rm PSF}(F(\hat{x}_{\rm HR})) - F(I_{256}))\big\|_1$, where $M_{\rm valid}^{\rm eroded}$ erodes `validity_mask(I_256)` (`src/galaxy_jepa/data/validity.py`) by $\lceil 3\sigma_{\rm match}\rceil$ SDSS pixels so `0.0`-padded frame boundaries never contaminate PSF convolution.
2. **Test-time Wiener correction (two tractable solvers):**
   - **Browser fast path (`O(N log N)` polyphase FFT):** Stationary sky-variance Wiener filter using $\sigma_{\rm sky, nMgy}^2 I$,
     $$\hat{x}_{\rm HR}^{\rm corr} = \hat{x}_{\rm HR} + \mathcal{W}_{\rm stat}\!\left(I_{256} - \mathcal{D}_{\rm PSF}(\hat{x}_{\rm HR})\right),\qquad \mathcal{W}_{\rm stat} = \mathcal{D}_{\rm PSF}^\top\left(\mathcal{D}_{\rm PSF}\mathcal{D}_{\rm PSF}^\top + \gamma(t)\,\sigma_{\rm sky, nMgy}^2 I\right)^{-1}.$$
   - **Offline high-precision path (spatially-varying shot + sky variance $\Sigma_{\rm noise} = \sigma_{\rm sky, nMgy}^2 + \max(F, 0)/\mathrm{gain}$):** Solve $(\mathcal{D}_{\rm PSF}\mathcal{D}_{\rm PSF}^\top + \gamma\Sigma_{\rm noise})\,v = I_{256} - \mathcal{D}_{\rm PSF}(\hat{x}_{\rm HR})$ in `5–10` matrix-free Conjugate Gradient iterations, then apply $\mathcal{D}_{\rm PSF}^\top v$.
   - Explicitly ablate **single post-step Wiener correction** vs **mid-trajectory DDNM+ projection** at `2–4` NFE (since hard mid-trajectory projection on a 2-NFE `pMF`/Shortcut model leaves only 1 step to clear deconvolution ringing around `+5,000` nMgy cores!).

### 2.4 Analytic Radiative Gaussian Splats, $R^2$-Gaussian Bias Fix & Dust-Depth Regimes

Combining **Mip-Splatting** ([`arXiv:2311.16493`](https://arxiv.org/abs/2311.16493)), **$R^2$-Gaussian** ([`arXiv:2405.20693`](https://arxiv.org/abs/2405.20693)), and **GalaxyGS** ([`arXiv:2611.24723`](https://arxiv.org/abs/2611.24723)), each 3D anisotropic stellar Gaussian $k$ stores **total integrated band luminosity $L_k \in \mathbb R_+^3$** (not peak central density $j_0$), 3D centre $\mathbf p_k$, and covariance $\Sigma_{3D,k} = R_k S_k S_k^\top R_k^\top$ (with Mip-Splatting 3D frequency floor $s_{\min}$).

- **Eliminating $R^2$-Gaussian radiative integration bias (`2405.20693`):** Under **Telescope Zoom Mode** (orthographic / weak-perspective projection at fixed cosmic distance), integrating a 3D Gaussian parameterised by total integrated luminosity $L_k$ (and integrated dust mass $M_{{\rm dust},k}$) along any viewing direction $\hat{\mathbf v}$ yields the exact 2D normalised Gaussian $\frac{L_k}{2\pi\sqrt{\det\Sigma_{{\rm proj},k}}}\exp(-\tfrac12 q)$ with **zero view-dependent integration bias**! (Any peak-density $j_0/\kappa_0$ variant *must* carry the exact ray-thickness factor $\sqrt{2\pi / (\hat{\mathbf v}^\top \Sigma_{3D,k}^{-1}\hat{\mathbf v})}$, verified via `i = 0° → 90°` flux-conservation unit tests.)
- **Two distinct camera projection modes (never conflated!):**
  - **Telescope Zoom Mode (scientific default):** Orthographic/weak-perspective, fixed cosmic distance, angular PSF $\sigma_{\rm PSF}$, exact flux conservation across `256² / 512² / 1024²`.
  - **3D Fly-Through Mode (creative exploration):** Perspective projection (`persp_k(view, rv.z)`), near-plane frustum fade ($z > z_{\rm near}$), optional inverse-square distance attenuation, distant-telescope SDSS PSF disabled.
- **Dust attenuation & PSF ordering (critical physics regime separation):**
  - **Centre-only $\tau_k(\mathbf p_k)$ validity bound:** Evaluating optical depth once at $\mathbf p_k$ (`I_c = Σ L_k exp(-k_c τ_k) G_2D`) is accurate **only when splat scale $s_k \lesssim h_{\rm dust}$ inside the dusty region** (`|z| < 3 h_dust`). A giant single bulge Gaussian ($s_z \sim 20$ px) behind a $2$-px edge-on dust lane cannot use a single scalar $\tau_k$ without either erasing the entire bulge or leaking unattenuated straight through the dust lane!
  - **Clean solution (two regimes):**
    1. *Interactive WebGPU (`60–120 FPS`):* Decompose bulge/disc splats near the midplane (`|z| < 3 h_dust`) into sub-dust-height splats ($s_k \lesssim h_{\rm dust}$), **OR** render into **3–4 coarse front-to-back depth slabs** (far-disc → midplane-dust → near-disc → foreground) with additive splatting inside each slab and exact slab-to-slab dust transmittance between slabs (still zero per-splat radix sort!).
    2. *Exact optical-depth & PSF ordering:* Analytic per-splat $\Sigma_{\rm obs} = \Sigma_{\rm proj} + \sigma_{\rm PSF}^2 I_2$ is exact in the optically-thin regime; for optically-thick edge-on dust lanes or diffraction-spiked space PSFs (`STPSF`), render unconvolved HR emergent intensity first and apply PSF convolution **post-radiative-transfer** ($K_{\rm PSF} * (I_{\rm fg} + e^{-\tau} I_{\rm bg})$).
  - **Extinction & spectral basis ablations:** Default to **Cardelli $R_V = 3.1$** at $z = 0$ ($(k_g, k_r, k_i) \approx (1.21, 0.87, 0.66)$, shifting via SVO filter curves at $(1+z)$ when `specz` is known); ablate additive+dust-volume vs GalaxyGS $\alpha = (1-e^{-\tau_0})G$ vs Beer–Lambert $\alpha = 1 - e^{-\tau_0 G}$ against SKIRT ground truth; and adopt **Bruzual & Charlot (2003)** ([`astro-ph/0309134`](https://arxiv.org/abs/astro-ph/0309134)) bounded PCA spectra $e_k = \operatorname{softplus}(a_k)\operatorname{softmax}(X_{\rm mean} + B\,\beta\tanh(u_k))$ for multi-band mode (relaxable in `Unrestricted` mode). Separate intrinsic emission strictly from telescope artefacts (`obs`: diffraction spikes, glare, saturation, sky noise).

---

## 3. `Ma1achy/Rosse` Audit, Photometric 3DGS Pass & Bidirectional Port-Back Contract

Direct full-source audit of [`Ma1achy/Rosse`](https://github.com/Ma1achy/Rosse) `main` (ADRs `0001–0132`: `stipple-types.wgsl`, `stipple.wgsl`, `project.wgsl`, `sprite.wgsl`, `composite.wgsl`, `model/{galaxy,bulge,dust,clumps,lanes,scene}.ts`, `core/{params,schema,rng,streams}.ts`, `extras/from-votes.ts`, `render/{tiers,frame,merger,lens,shells}.ts`) confirms ~85–90% of the deterministic 3D macro-astrophysics, `pcg4d` RNG, and `model/view/present` caching already exists.

### 3.0 Repo Boundary, Untouched Ink Modes & Bidirectional Port-Back Contract
- **Leave `Ma1achy/Rosse` 100% untouched for now** (never alter or delete its Paper/Chalkboard hand-drawn modes or 582 goldens). Build the photometric 3DGS engine in **`Galaxy-JEPA/web/`** (extracting only ~850 LOC of pure, atlas-free math/RNG/camera code into `web/src/rosse-core/` pinned to upstream Rosse SHA) alongside the differentiable PyTorch twin in **`src/galaxy_jepa/splats/`** so `PyTorch ↔ WGSL` parity runs in one CI.
- **Bidirectional port-back contract (drives *both* Photorealistic 3DGS and Rosse Paper/Chalkboard 1:1 later):**
  1. Preserve Rosse's exact 3D galaxy frame & camera transform (`rot_fwd`, `(incl, az, pa, winding, zoom)`).
  2. Keep Rosse `pcg4d` streams `0..63` **frozen/reserved**; allocate all new photometric, dust-volume, and Tier-2 LOD streams at **`Stream >= 64`**.
  3. Keep Rosse's `Params` schema as the core subset (strictly additive `scaffoldOnly`, `photometricLit`, `unrestricted`, multi-ring, and SED extensions).
  4. Pack Rosse's `(cls, comp)` semantic tags in `RadiativeSplat3D.pos_pop.w` so a **`~40-line splats-to-samples.wgsl` adapter** maps any upgraded procedural or ML-lifted galaxy straight into Rosse's unmodified 32-byte `Sample` buffer for Paper/Chalkboard rendering.
- **5 verified `Rosse` `main` traps fixed in photometric mode (without touching ink mode):**
  1. Replace the 4 inconsistent ink dust culls (`stipple.wgsl:858-921` permanent dust holes, `project.wgsl:145-150` binary culling floored at `NATURAL_TAU_FLOOR=0.5`, Driver `incl_keep` double-counting, and 2D `near_carve`/`in_lane` screen hacks) with **one unified 3D volumetric dust grid**.
  2. Emit variable linear flux + anisotropic 3D ellipsoids + always-on 3D Sérsic (disabling `FLAG_SERSIC2D` and fixing `wd = max(0, 1 - ...)` disc starvation at `galaxy.ts:328-333`).
  3. Bypass `palette.ts` 15-ink sRGB ramps and `tintOf`/`laneRed` fake dust tinting in favour of **compact physical spectral coordinates** (below).
  4. Add `fromVotesPhotometric` (enabling literature flags `*Lit`/`*Auto` that default to `0` in `DEF`, fixing the double `p.stars` multiply at `from-votes.ts:185-186` and hardcoded `barLen=0.45`, and gating by `GZ2_CONDITIONS` reach counts) plus `unrestricted` mode lifting `MAX_ARMS = 6` and `sersicN <= 6`.
  5. Replace cartoon embedded `rstar`/sparkle icons and flat `z = 0` clumps (`clumps.ts:125`) with a physical H II power-law luminosity function ($dN/dL \propto L^{-2}$) + thin-disc vertical scatter ($h_{z,\mathrm{HII}} \approx 0.4 h_{z,\mathrm{thin}}$), and split orthographic **Telescope Zoom** (`persp = 0`) cleanly from true pinhole **3D Fly-Through**.

### 3.1 Core-WebGPU-Safe WGSL Structs, Multi-Wavelength Basis & Dust Volume

1. **SoA-friendly `vec4`-packed WGSL structs + zero-init ML residual hook (`SplatResidual`):**
   ```wgsl
   // 64 bytes — Core 3D radiative Gaussian primitive (day-1 procedural OR ML-lifted)
   struct RadiativeSplat3D {
     pos_pop: vec4<f32>,     // xyz = 3D galaxy-frame pos; w = bitcast<f32>(cls_8 | comp_4 | prov_2 | flags)
     scale_dust: vec4<f32>,  // xyz = 3D semi-axes (with Mip-Splatting floor s_min); w = dust_tau_v_or_w_neb
     quat: vec4<f32>,        // unit quaternion (x, y, z, w) for anisotropic 3D ellipsoid
     spec_parent: vec4<f32>, // x = log_amp a_k; yz = packed f16x4 PCA spectral scores u_k (GalaxyGS Eq. 4); w = bitcast<f32>(parent_id)
   }

   // 64 bytes — Optional learned residual buffer (bound to zeros in S0; populated by Mode A/B later with zero shader rewrite!)
   struct SplatResidual {
     dpos_da: vec4<f32>,     // xyz = Δpos; w = Δlog_amp
     dscale_dtau: vec4<f32>, // xyz = Δlog_scale; w = Δtau_or_neb
     dquat: vec4<f32>,       // Δquat (re-normalised in shader)
     du_flags: vec4<f32>,    // xyz/xy = Δu_k spectral residual; w = provenance/confidence
   }

   // 48 bytes — Projected screen-space 2D Gaussian (zero-sort additive within each depth slab)
   struct ProjectedSplat2D {
     centre_extent: vec4<f32>, // xy = centre (px); zw = adaptive sqrt(q_max) bounding half-extents (px)
     inv_cov_norm: vec4<f32>,  // xyz = (inv_xx, inv_xy, inv_yy); w = r^2 / (2*pi*sqrt(det(Sigma_obs)))
     flux_qmax: vec4<f32>,     // xyz = pre-scaled dust-attenuated 3-channel band flux (S_exp * L_att); w = q_max
   }
   ```
   - **Real-time 60–120 FPS multi-wavelength scrubbing (`0.15 µm → 500 µm`):** Storing compact wavelength-independent spectral coordinates `(a_k, u_k, w_neb)` (GalaxyGS Eq. 4 BC03 PCA for `G_star`; Draine & Li / THEMIS PAH+VSG+MBB or GalaxyGS MIR+FIR PCA for `G_dust`) means switching telescope presets (`GALEX UV`, `SDSS`, `HST`, `Euclid`, `Roman`, `JWST NIRCam/MIRI`, `Herschel FIR`) or dragging a continuous wavelength slider only uploads a **`~128`-byte SVO filter-projection uniform matrix** + 3 extinction factors $(k_1, k_2, k_3)$ on CPU (`< 0.1 ms`) and re-renders the exact same 3D splats & dust volume at 60–120 FPS! On single-band/optical photo lifts, the UI explicitly badges **Observed bands** vs **Predicted/extrapolated bands**.
   - **Memory budget (exact):** `4k–16k` core splats = **`256 KB–1.0 MB`** (+ `256 KB–1.0 MB` optional `SplatResidual`).
2. **Preventing `rgba16float` bright-core overflow & `3σ` core ringing:**
   - Real bright SDSS cores (`x_i ≈ 45` in `stamps.f16` $\Rightarrow F_i \approx 94,767\text{ nMgy} > 65,504$ FP16 max) and `Unrestricted` `10×` bulges **will overflow `rgba16float` to `+Inf`/`NaN` without pre-scaling**! Multiply `flux_att` by a per-scene exposure pre-scale $S_{\rm exp}$ (keeping peak pixel around `~1,000` inside `rgba16float`'s optimal range, and keeping faint arms above FP16 subnormal `6.1e-5`) and divide out $S_{\rm exp}$ in `f32` inside `sdss_tonemap.wgsl`.
   - Gate `rgba32float` parity testing behind `adapter.features.has("float32-blendable")` (with a compute-shader FP32 accumulation buffer fallback when absent).
   - **Flux-adaptive cutoff (fixing `3σ` elliptical core rings):** Never hard-cut at `q > 9.0` (which chops a `5,000` nMgy core at `55.5` nMgy!). Compute per splat:
     $$q_{\max, k} = \max\!\left(9.0,\; 2\ln\!\left(\frac{\max_c(L_{{\rm att}, k, c}\cdot \mathrm{norm\_coeff})}{\epsilon_{\rm cut}}\right)\right), \qquad \epsilon_{\rm cut} \approx 10^{-3}\text{ nMgy},$$
     and scale `extent_px` by $\sqrt{q_{\max, k}}$.
3. **Core-WebGPU-valid `1 MB` 3D Dust Volume + AABB-Clipped Raymarch:**
   - Because `r16float` is natively filterable via `textureSampleLevel` in core WebGPU **but is NOT a core `STORAGE_BINDING` format** (requiring optional `texture-formats-tier1`), build the `128 × 128 × 32` (`1 MB`) dust density field via either:
     - **Option A (100% Core WebGPU):** Pack 4 Z-slices per texel into a `128 × 128 × 8` **`rgba16float`** `texture_storage_3d` (valid core storage format, still `1 MB`), OR
     - **Option B (100% Core WebGPU):** Splat dust into a linear `storage` buffer (`pack2x16float`) and `copyBufferToTexture` into a `128 × 128 × 32` `r16float` 3D texture (`< 0.3 ms` once per galaxy edit).
   - Clip each stellar splat's view ray against the thin dust slab AABB (`|z| ≤ z_dust_max`) and integrate with **adaptive step size $\Delta l \le 1.0$ voxel (`24–48` steps along grazing edge-on rays)** rather than `8–12` fixed steps (preventing 1–3 voxel dust-lane aliasing/strobing!).
4. **Dual PyTorch Backends & Specials Adapters:**
   - `src/galaxy_jepa/splats/renderer.py` implements **both** our bit-matched WebGPU twin (zero-sort additive + 3D dust volume / 3–4 depth slabs, FP32 parity `max|Δ| < 1e-4`) **and** an exact **GalaxyGS Eq. 2 front-to-back sorted compositing backend** for apples-to-apples Paper-2 comparison against GalaxyGS Table 1!
   - **Specials adapters (S0.6):** Shells (~30-line `shell_splats` off `shells.wgsl` 3D `xs`), Gravitational Lenses (~100-line `lens-splats.wgsl` mapping exact `lens-query` Jacobian $\Sigma_{\rm lensed} = J^{-1}\Sigma_{\rm src}J^{-\top}$ with zero dot duplication), Mergers (~80-line `merger-splats.wgsl` off `GpuMergerStars.current` bypassing 2D `tide-apply.wgsl`).

### 3.2 Learned Intrinsic Parameter Decoder (`fromVotes` + Residual MLP, Pose-Decoupled!)

- **Mandatory `metadata.py` raw-only GZ2 contract:** Any `fromVotes(v)` baseline adapter **must** read only raw `_fraction` columns gated by `GZ2_CONDITIONS` and `spec.reach_count_cols() >= min_reach_j` (never `_debiased` or `_flag` columns banned by `_DISQUALIFIED_VOTE_VARIANTS`), substituting neutral priors on unreached branches where `probe_v2` stores `0.0`.
- **Pose-decoupled `f_θ(z)` (fixes $D_4$-invariance bug!):** Because `c4_lejepa_d4` `mean_b11` is $D_4$-invariant (`lejepa.py:65`), **do NOT decode `pa`, `az`, or spiral chirality from `z`!** Restrict $f_\theta(z)$ (e.g. `384 → 256 → 256 → 64`, outputting mean + log-var + discrete arm-count logits for the ~19 intrinsic structural parameters, with explicit unbounded overrides) to **intrinsic pose-invariant parameters** (`bulge`, `bulgeSize`, `bulgeFlat`, `sersicN`, `thick`, `halo`, `arms`, `pitch`, `armStrength`, `armWidth`, `flocc`, `bar`, `barLen`, `ring`, `ringR`, `dust`, `knots`, `patchy`, `starMix`). Extract `(centroid, pa, b/a, chirality)` directly from the image via `second_moment_orientation` + `x1_handedness.py` (or a tiny spatial pose head).
- **Two-stage training without real Rosse labels:**
  1. **Stage 1 (ANPE):** Pretrain on `200k` synthetic `(Rosse_render(p) → c4_lejepa_d4 z) → p` pairs — **gated by a mandatory `E(x_rosse)` vs `E(x_SDSS)` $k$-NN / Galaxy-FD domain-overlap audit**!
  2. **Stage 2 (Self-supervised differentiable analysis-by-synthesis, `AstroPhot`/`Scarlet2`-style):** Fine-tune the residual $\Delta p_\theta(z)$ on real `pretrain_v2` SDSS stamps by aligning `pa`/chirality first and minimising **rotation/phase-robust radial/azimuthal profile + frozen `c4_lejepa_d4` perceptual losses** (never unaligned pixel L1, which collapses arms/bars to axisymmetric blobs!).

### 3.3 Immutable `z_original` Root Seed & Canonical-Coordinate Deformation

- Derive `root_seed = StableHash(CanonicalQuantise(z_original), variation_key, gen_version)` **once** at galaxy creation (platform-stable hash, never re-hashed from `z_current` after edits so tiny nudges never avalanche-scramble stars!). Feed domain-separated `pcg4d` streams (`stellar`, `dust`, `bulge`, `arms`, `clumps`, `halo`) from Rosse (`Salmon et al. 2011`; `Jarzynski & Olano 2020`).
- Parameterise primitive positions via canonical-coordinate deformation $\mathbf p_k = \mathcal{T}_{\rm proc}(p, \mathbf u_{{\rm canon}, k}) + \Delta\mathbf p_{{\rm learned}, k}$ so continuous edits smoothly deform existing stars/clumps.

---

## 4. Layer 2: Multi-Survey Data Roadmap, Forward-Model Band Registry & Null-Space SR

### 4.1 Four-Stream Zero-Leakage Training Data Pyramid (Codebase-Verified)

*Critical codebase constraints verified in `src/galaxy_jepa/data/metadata.py`:* `pretrain_v2` (`PRETRAIN_SQL`) queries `PhotoPrimary` only — it has **NO `specz`**, **NO `psfWidth_r`** (lives in `Field`), **NO per-pixel `inv_var_mask`**, and caps `petroRad_r <= 25.0″`. All splits isolate strictly by 64-bit `objID` / `(RA, Dec) < 10″` exclusion around `probe_test` & audit holdouts / Subhalo ID / Rosse seed:

| Stream | Exact Verified Scope & Bandpass | Physical Role | Split & Provenance Rule |
|---|---|---|---|
| **1. Nearby large SDSS scale-transfer** *(zero extra download)* | `64/128 → 256` on `pretrain_v2` stamps filtered by **`petroRad_r ∈ [12″, 25″]`** (optional catalogue-only `(run, camcol, field)` join to `Field.psfWidth_r`) | Immediate exact `(g, r, i)` sub-kpc clump/arm/dust supervision | `pretrain_v2` train IDs only (`probe_v2` excluded); analytic noise model $\sigma_{\rm sky, nMgy}^2 + \max(F,0)/900$ |
| **2. Paired & self-degraded high-res surveys** *(filter strictly by angular size `2·R_e / scale ≥ 128 px`!)* | **HSC-SSP** (`0.168″/px`, `FWHM ~0.60″`, exact `g,r,i`), **GZ2–DECaLS** (`33,124` overlap, `0.262″/px`, **`g,r,z`** — *missing `i`!*), **Euclid DR1-Foundation** (Nov 2026, `~1,900 deg²`, single broad optical **VIS `0.101″/px`, `FWHM ~0.17″`** + NISP `~0.30″/px`), **HST ACS/WFC** (`0.05″/px`, `FWHM ~0.09″`, `FluxFlow` 19.5k DESI–HST [`2605.03749`](https://arxiv.org/abs/2605.03749)), **PHANGS** (`38` HST + `19` Cycle-1 / `+55` Cycle-2 JWST nearby spirals), **COSMOS-Web**; **OpenUniverse 2024** (Roman+Rubin simulated on S3 `nasa-irsa-simulations`) → **Roman WFI** prompt L2/coadds (`~0.11″/px`, `0.6–2.1 μm`, no `g`-band) in 2027 via Roman Research Nexus | Real sub-arcsecond H II knots, dust lanes, spiral spurs, and multi-band SED anchors | Never mix non-SDSS surveys into Layer 1 (`256²` stays pure SDSS/GZ2). Per-band masking so missing bands (DECaLS `i`, Euclid VIS colour, Roman `g`) only supervise matching SVO-integrated bands. **Euclid DR1-F VIS caveat:** prefer empirical field-star PSFs (or per-tile PSF scale factor $\alpha_{\rm PSF}$) due to Nov 2026 VIS PSF underestimation. |
| **3. Multi-view radiative-transfer simulations** | **TNG50-SKIRT DR2** ([`arXiv:2608.01908`](https://arxiv.org/abs/2608.01908), `1,154` galaxies, `80/10/10` Subhalo-ID split) + **SKIRT-Auriga** (`30` MW-mass spirals × `18` views × `50` UV–submm bands, Kapoor et al. 2021) + **DustPedia** (`875` nearby real UV–submm SEDs) | 3D multi-view stellar+dust supervision (**hold out all 30 SKIRT-Auriga galaxies as a zero-shot OOD multi-wavelength test set** — never split 30 galaxies 80/10/10!) | Strict Subhalo-ID grouping; `DustPedia` used as real observational SED calibration reference |
| **4. Rosse Photometric Extreme Pairs** | `LR_256 @ FWHM 1.4″` ↔ `HR_512/1024 @ FWHM 0.09″–0.30″` across 45 presets + unbounded extremes | Prevents SR collapse on 12-arm spirals, 3 rings, extended bars, mergers, lenses | Disjoint seed ranges; always audited separately from real observational metrics |

### 4.1A Forward-Model Band Registry & Multi-Wavelength Continuum Physics (UV → Submm)

Following **The Tractor**, **ForcePho**, **Scarlet2**, and **AstroPhot**, compare every multi-band observation in its **own native pixel grid, WCS, and PSF** rather than degrading sharp space images to ground seeing:

```text
high-res noiseless model sky (unified linear nMgy / nJy; 1 nMgy = 3631 nJy)
  → rest-frame internal dust attenuation k(λ_rest) on n_quad_nodes passband quadrature
  → (1+z) redshift shift + observed-frame Milky Way extinction (Fitzpatrick99, R_V=3.1)
  → SVO Filter Profile integral (photon dλ/λ for CCD/HgCdTe/MIRI vs energy dλ for Herschel bolometers!)
  → render on integer-s× oversampled detector-aligned WCS grid (zero post-PSF WCS interpolation!)
  → convolve with position-sampled s× oversampled PSF_b(sca, det_x, det_y)
  → exact s×s integer AreaSum/AreaAvg onto band b's native pixel grid
  → apply structured uint16 MaskBit strictly AFTER PSF convolution + correlated-noise loss
```

#### 1. Hard Physics Boundary: Core Continuum Band Registry vs Fenced-Off Modalities
- **Inside Core Continuum `BandSpec` ($\lambda_{\rm rest} \in [0.12,\, 1000]\,\mu\text{m}$ — UV → Optical → NIR → MIR → FIR/submm):**
  - **`S_star` (Stellar + 1-param Nebular):** Bounded BC03/FSPS PCA on a fixed $L = 256$ log-wavelength grid **plus a 1-parameter nebular line+continuum template** tied to young OB weight (essential because `Hα`, `[O III]`, `Hβ`, `[O II]`, `Paα` contribute `10–60%` of broadband flux in `CLS_KNOT` H II regions and high-$z$ JWST galaxies!).
  - **`S_att` (Continuous Rest-Frame Attenuation):** Replace fixed optical $(k_g, k_r, k_i)$ in multi-band mode with a continuous **modified Calzetti/Noll–Salim curve** plus **`2175 Å` Drude UV bump** and **`9.7 / 18 µm` MIR silicate absorption**, evaluated on `n_quad_nodes = 3–5` quadrature nodes for ultra-wide bands (`Euclid VIS`, `GALEX NUV`) to avoid `0.1–0.3 mag` broadband extinction bias.
  - **`S_dust` (3–4 Component Draine & Li / THEMIS Basis — NOT a Single Cold MBB!):** A single cold modified blackbody ($T \sim 20\text{–}35\text{ K}$) gives $\sim 10^{-25}$ at `7.7 µm` (literally zero flux in **JWST MIRI `F770W / F1130W`**, **NIRCam `F335M`**, **Spitzer IRAC `8 µm`**, and **WISE `W3`**!). Parameterise `S_dust` across `2.5–1000 µm` via a 3–4 component non-negative basis (**PAH `3.3/6.2/7.7/11.3 µm`** + **warm VSG continuum `15–40 µm`** + **cold equilibrium MBB `70–500 µm`**). Flag/mask bright AGN (`WISE W1-W2 > 0.8`) or add an optional nuclear `CLS_AGN` point source so hot `1000 K` torus light never corrupts `S_star` / `S_dust`.
- **Explicitly Fenced Off from Continuum `BandSpec` v1:**
  - **Spectral line cubes & non-thermal radio (`PHANGS-ALMA CO`, `VLA THINGS` / `MeerKAT MHONGOOSE` / `ASKAP WALLABY` HI, `LOFAR LoTSS`):** Deferred to `v2+` (`GasField` / `S_synch`); not continuum bandpasses.
  - **Optical 3D IFU cubes (`MaNGA DR17` ~`10k` SDSS/GZ2 overlap, `PHANGS-MUSE` `19` spirals, `SAMI`):** **Do NOT simulate 4,500-channel spectral cubes in 3DGS v1!** Consume their published Value-Added Catalogues & reduced 2D maps (`Pipe3D/DAP` stellar age, `[Z/H]`, Balmer `$A_V(x,y)$`, `Hα`, kinematic `$i_{\rm kin}$`, spin `$\lambda_R$`) as **`AuxPhysicalTarget` supervision** — breaking the age–metallicity–dust degeneracy and directly supervising 3D disc thickness $h_z/R_d$!

#### 2. Resolution-Tiered Loss Dispatch, Correlated Noise & Post-PSF Masking
- **Preventing `6″` WISE / `36″` Herschel from dragging `0.03″` NIRCam splats (`loss_mode` & `grad_geometry`):**
  - **`pixel_resolved`** ($\mathrm{FWHM}_b \le \min(0.5 R_e, 2″)$ — HST, JWST, Roman, Euclid, HSC, Rubin, DECaLS, SDSS): Full native-grid loss updating `(geometry + SED + τ)`, weighted by **Effective Independent Beams** $N_{\rm eff, b} = \sum (\Delta\theta_b / \mathrm{FWHM}_b)^2$ instead of raw pixel count.
  - **`coarse_spatial`** ($2″ < \mathrm{FWHM}_b \le 12″$ — GALEX, WISE, MIPS 24, PACS on nearby galaxies): Native coarse-grid loss with **`grad_geometry = False`** (`.detach()` on `pos_kpc, scale_kpc, quat` — updates **only** SED/dust mass/temperature, never splat positions!).
  - **`integrated_aperture`** ($\mathrm{FWHM}_b \ge 2 R_e$ — Herschel SPIRE `18″–36″`, WISE on compact systems): Matched-aperture integrated flux loss with `grad_geometry = False`.
- **Two exact PSF modes & Gaia DR4 empirical star picker:** *(1)* **Detector-aligned integer-$s\times$ oversampled render + exact FFT PSF (`STPSF`/`galsim.roman`/empirical) + exact $s\times s$ bin** (zero post-PSF WCS interpolation blur, exact diffraction spikes), and *(2)* **Analytic GMM-PSF (`ForcePho` pattern, `2–4` components)** for smooth ground PSFs (with `psf_chromatic_bins = 2` option for ultra-wide `Euclid VIS`). For empirical PSFs (especially early `Euclid DR1-Foundation VIS` and archival cutouts), query **Gaia DR4** (`Dec 2026`, `2.8B` sources) to select isolated, unsaturated, single (`RUWE < 1.2`) field stars **colour-matched via Gaia BP/RP spectra** to avoid chromatic PSF mismatch.
- **Mask-safe correlated-noise handling (`IMCOM` / `Drizzle` / `SWarp`):** Ignoring correlated pixel noise underestimates flux errors by **`~4×`** (`Hirata et al. 2303.08749, 2410.05442, 2509.18286`; `Laliotis et al. 2410.11088, 2512.05949 imDestripe`), while naive masked Fourier whitening `|FFT(M*r)|^2 / P_N` causes mask-edge spectral ringing! Default to **`multiscale_corr`** (scaling variance by empirical sky autocorrelation $\eta_{\rm corr}(s)$ at $s \in \{1, 2, 4\}$ plus masked $2\times 2$/$4\times 4$ binned residual terms), reserving `fourier_psd` for clean apodised regions.
- **Structured `uint16` `MaskBit` (strictly post-PSF) + Gaia DR4 Astrometric Tie-Down & Nuisances:** Combine `EDGE_PAD | BAD_PIX | SATURATED | DIFFRACTION_SPIKE | FOREGROUND_STAR | NEIGHBOUR_GALAXY | TRANSIENT_CR` (`DQ` + **epoch-propagated Gaia DR4 proper motions** + `PA_V3` spike rays + `SEP` + `validity.py` fallback — essential when mixing 2000s SDSS with 2022–2026 JWST/Euclid/Roman cutouts where nearby stars shift `0.1″–5″`), always applied **after** PSF convolution, plus cross-survey WCS verification against Gaia DR4, a bounded differentiable astrometric shift (`≤ 0.05″–0.15″`), and optional jointly fitted low-order sky plane (`background_policy = "jointly_modelled_plane"`).
- **Offline 3D Dust Sanity Check (Non-Training Reference):** Do **not** use Gaia DR4 as external-galaxy imaging (its new *"diffuse light imaging"* product covers PSF-subtracted circumstellar emission within `~1″` of ~7M bright Milky Way stars, and 3D stellar coverage is limited to a ~`1–5 kpc` solar bubble). Instead, use **Gaia-based Milky Way 3D dust maps** (*Edenhofer et al. 2024* parsec-scale out to `1.25 kpc`; *Lallement et al.* out to `3 kpc`) solely as an **offline real-universe volumetric sanity check** for the 3D clumpiness, filament aspect ratios, and vertical scale height $h_z$ of Rosse's dust volume and Tier-2 close-up dust spurs.

#### 3. Tiered Multi-Wavelength Ingestion Priority & Concrete Code Interface (`src/galaxy_jepa/observation/`)
- **Tier 0 (Immediate Core):** `SDSS DR17/GZ2`, `TNG50-SKIRT DR2`, `SKIRT-Auriga` (zero-shot OOD test), Rosse synthetic extremes.
- **Tier 1 (90% Real-Universe ROI):** `FluxFlow DESI–HST` (`19.5k`), `GZ2–DECaLS` (`33.1k`), `HSC-SSP`, `PHANGS` (`38` HST + `19+55` JWST + `19` MUSE 2D maps), `Euclid DR1-Foundation` (`~1,900 deg²`, empirical VIS PSF!), `OpenUniverse 2024` (Roman+Rubin on S3 `nasa-irsa-simulations`), `DustPedia` (`875` gal UV–submm SEDs).
- **Tier 2 (2027 Scale-Up):** `MaNGA DR17` VACs (`~10k` SDSS/GZ2 physical labels only), `Roman WFI` prompt L2/coadds (cloud-side cutouts via Roman Research Nexus), `Rubin/LSST` (`DP1/DP2` subject to data-rights access until public DR), `HST LEGUS` UV.
- **Tier 3 (Deferred Post-v1):** High-$z$ `COSMOS-Web/CEERS/JADES/PRIMER` (`10–30 px` distant stamps), custom all-sky `GALEX/WISE/Spitzer/Herschel` raw cutouts, `ALMA CO / HI / LOFAR / raw IFU cubes`.
- **Zero-code-change Python interface (`src/galaxy_jepa/observation/`):** Inherit directly from `galaxy_jepa.core.config.RunConfig` (`extra="forbid"`) & `Configurable`:
  - `BandSpec(RunConfig)` — declarative YAML entries in `configs/bands/{sdss,hst,jwst,euclid,roman,rubin,herschel,wise,galex}.yaml` pinning `physics_regime`, `detector_type` (`photon | energy`), SHA-256-verified SVO curve, `n_quad_nodes`, `psf_backend`, `psf_source`, `to_nmgy_scale`, `noise_model`, `default_loss_mode`, and `grad_geometry`;
  - `ObservationContext` — per-cutout `(redshift_z, galactic_ebv, wcs_jacobian, local_psf, noise_ivar, uint16 bitmask, noise_corr_factors, aperture_mask)`;
  - `ForwardObservationOperator(Configurable)` — compiles `(1+z)` + MW extinction + SVO integral into a single `(n_quad, L)` matrix multiply, renders native-grid `nMgy` (auto-detaching geometry when `not grad_geometry`), and evaluates post-PSF masked `N_eff`-normalised linear + `asinh` loss;
  - `AuxPhysicalTarget` — fenced-off MaNGA / PHANGS-MUSE physical label & 2D map supervision.
  - **4 mandatory unit tests before merge:** *(1)* flux & $(1+z)$ AB-colour conservation `< 1e-4`; *(2)* `Euclid VIS` wide-band `n_quad_nodes=5` extinction parity `< 0.005 mag`; *(3)* `pos_kpc.grad == 0` identically for `grad_geometry=False` bands (`herschel.spire`, `wise.w3`); *(4)* post-PSF masking & `2×`-oversampled `multiscale_corr` invariance.

### 4.2 Conservative Pixel-Space SR Model & Browser-Safe `512²` Default

- **Pinned target space:** Run Layer 2 conditional flow matching (**`pMF`** [`2601.22158`](https://arxiv.org/abs/2601.22158) or JVP-free **Shortcut** [`2410.12557`](https://arxiv.org/abs/2410.12557) + **FluxFlow** inverse-variance/source-region weighting) directly in **`stamps.f16` (`asinh`) space** (preventing `10⁶×` linear core-vs-arm MSE dominance), inverting via `sinh → D_PSF / Wiener → asinh` strictly in FP32.
- **Browser WebGPU `128 MiB` guardrail (fixes `1024²` VRAM blow-up!):** A single `(1, 32, 1024, 1024)` FP32 activation tensor is `134.2 MB` (> WebGPU baseline `maxStorageBufferBindingSize = 128 MiB`), and a `1024²` U-Net costs `16×` `256²` FLOPs! Therefore:
  - **Browser default (`Layer 2`):** **`256² → 512²`** using a **`2×2` pixel-unshuffle stem** (`256² × 12` internal → `512² × 3` output, `~4–6M` params / `~8–12 MB` FP16, peak activations `~40–60 MB`, comfortably under `128 MiB` and `~40–90 ms` warm WebGPU for `2` NFE!).
  - **High-resolution rendering (`1024² / 2048²`):** Handled natively at `60–120 FPS` by Layer 3's **continuous analytic 3DGS rasteriser** (with an optional offline/desktop `1024²` SR tier where adapter limits allow).

---

## 5. Layer 3: Learned Radiative 3D Gaussian Splats & Paper-2 Benchmark

### 5.1 Mode A (LeJEPA ViT-S/16 + DPT Skip Lifter) & Mode B (*"Refine 3D"*)

- **Mode A — Interactive Feed-Forward 3D Lifter (`Frozen LeJEPA ViT-S/16` + `~2–3M` DPT/Conv Skip Head, `~35–80 ms` once on commit, `0` neural passes during `60–120 FPS` orbit):**
  - *Why keep frozen LeJEPA ViT-S/16 (`44 MB` FP16 / `~22 MB` INT8, OPFS-cached) as the primary backbone:*
    1. **Cadence, not per-frame cost:** Orbiting and zooming run purely in Rosse's WebGPU splat rasteriser (`< 2–4 ms`, `60–120 FPS`); dragging sliders uses Rosse procedural previews (`5–16 ms`). Mode A fires **once on commit**, where `~15–40 ms` for a `256²` ViT-S/16 pass is imperceptible.
    2. **Zero wasted bytes:** `44 MB` FP16 (or `~22 MB` INT8) is cached once in browser storage and is **already required for real-photo import (`image → z`) and optional morphology verification** — sharing the exact same weights across import, verification, and 3D lifting.
    3. **Sim-to-real transfer on `923` TNG50-SKIRT galaxies:** Training a `3–4M` CNN from scratch on `923` simulated galaxies risks overfitting to TNG50 quirks. Freezing our `200k+`-galaxy **LeJEPA ViT-S/16** (`c4_lejepa_d4`, `0.8765` AUC) and extracting **multi-layer tokens (blocks `3, 6, 9, 11`)** supplies a rich real-galaxy 3D/morphological prior — and scales automatically to `4×` sharper `32×32` spatial grids when our future **`8×8` patch** LeJEPA arrives!
  - *DPT-style pixel alignment:* Because `16×16` ViT patches alone are too coarse to snap thin dust lanes and H II knots (`CLS_KNOT`) to exact pixels, fuse multi-layer LeJEPA tokens with a compact **`~2–3M` multi-scale conv/DPT pixel-skip head** (`Flash3D` [`2406.04343`](https://arxiv.org/abs/2406.04343) / `Splatter Image` [`2312.13150`](https://arxiv.org/abs/2312.13150) / `NoPoSplat` [`2410.24207`](https://arxiv.org/abs/2410.24207) pattern) ingesting `(I_256, optional x_HR_512, Rosse 3D scaffold projections)` to predict per-splat residuals $(\Delta\mathbf p_k, \Delta\mathbf s_k, \Delta\mathbf q_k, \Delta L_k, \Delta\tau_k)$ + `3–4` depth-layered pixel-aligned Gaussians in the canonical pose-free frame. *(Retain a standalone `~3–4M` scratch CNN as both the **mobile/low-VRAM tier** and a direct ablation control on TNG50-SKIRT DR2 + zero-shot SKIRT-Auriga!)*
  - **Preventing blurry edge-on pancakes (stochastic vertical latent $\eta_{\rm 3D}$):** Parameterise ambiguous vertical degrees of freedom (`z_pos, s_z, dust_z_profile`) via a tiny conditional CVAE/2-step flow latent $\eta_{\rm 3D}$ drawn deterministically from `seed` (preventing L1/L2 regression-to-the-mean when tilting a face-on galaxy edge-on, and enabling *"Reroll 3D depth"* while locking the `256²` face-on view!).
  - **Overfitting guard on `923` TNG50-SKIRT train galaxies:** Keep the trainable DPT/conv head aggressively regularised (`≤ 2–3M` trainable params over frozen LeJEPA + Rosse's 3D scaffold, full `SO(2)` azimuth + flip augmentation across views) and report train-vs-test novel-view gaps explicitly.
  - **Direct supervision (no noisy offline GalaxyGS teachers needed!):** Supervise $Q_\psi$ directly through our differentiable PyTorch radiative splat renderer on held-out multi-view **TNG50-SKIRT DR2** renders (plus optional direct voxelised 3D stellar/dust density fields from the TNG50 particle snapshots themselves — zero permutation ambiguity and zero offline teacher bias!).
- **Mode B — Optional *"Refine 3D"* (`100–300` Adam steps, `SRGS` [`2404.10318`](https://arxiv.org/abs/2404.10318) + `GalaxyGS` [`2611.24723`](https://arxiv.org/abs/2611.24723)):**
  $$\mathcal L(G) = \left\|M_{\rm valid}^{\rm eroded}\odot\big(\mathcal{D}_{\rm PSF}(R_{\rm HR}(G, \mathrm{cam}_0)) - I_{256}\big)\right\|_1 + \lambda_{\rm HR}\left\|R_{\rm HR}(G, \mathrm{cam}_0) - x_{\rm HR}\right\|_{\rm asinh} + \lambda_{\rm mv}\mathcal L_{\rm mv}(G) + \lambda_{\rm mip}\mathcal L_{\rm 3D\text{-}freq}(G).$$

### 5.2 Reconciled End-to-End Browser Memory & Latency Budget

| Component (Interactive Desktop/Apple Silicon Sandbox) | Params | Storage (OPFS-cached) | Peak Live Activations | Target Warm Latency |
|---|---:|---:|---:|---:|
| Tiny `L2` parser + `384`-d controller + `10k` bank | `2.2M` | `~12.7 MB` | `< 5 MB` | `≤ 20–50 ms` (on submit) |
| **Shared Frozen LeJEPA ViT-S/16** *(photo import + 3D lift + verify)* | `22.0M` | `44 MB` FP16 (`~22 MB` INT8) | `~18 MB` | `~15–40 ms` (once on commit) |
| **Layer 1:** `256²` Flow-Map U-Net (`generator_brief`) | `2.4–3.4M` | `4.8–6.9 MB` FP16 | `~20 MB` | `≤ 33 ms` (`1` NFE) |
| **Layer 2 (eager/lazy):** `512²` unshuffled SR | `~4–6M` | `~8–12 MB` FP16 | `~50 MB` (`< 128 MiB`!) | `~40–90 ms` (`2` NFE) |
| **Layer 3 (lazy on 3D commit):** DPT/Conv Skip Head *(+ `3M` mobile CNN fallback)* | `~2–3M` | `~4–6 MB` FP16 | `~25 MB` | `~20–40 ms` (once on commit) |
| **Rosse WebGPU 3DGS + `1 MB` Dust Volume** | N/A | `< 1 MB` WGSL | `~2–4 MB` (`10k` splats) | **`< 2–4 ms` (`60–120 FPS` orbit!)** |
| **Total Core Browser Bundle** *(shared ViT-S/16 included!)* | **`~33–37M`** | **`~74–83 MB` FP16 (`~52–61 MB` INT8 ViT)** | **`< 110 MB` peak** | **`5–16 ms` drag → `~130–220 ms` commit → `60+ FPS` 3D** |

### 5.3 Three-Tier Neural Execution Cadence & Deep-Zoom Procedural Detail

Separate neural compute strictly by **timescale and 3D invariance** so heavy models never bottleneck frame rate, learnable procedural detail stays **100% view-consistent (zero shimmer)**, and MVP-1–4 ships cleanly with a zero-rewrite drop-in path for learned WGSL detail:

| Tier & Cadence | What Executes | Size | GPU Cost | Strict Architectural Role |
|---|---|---:|---:|---|
| **Tier 1 · Semantic Commit** *(1× on edit / slider release / photo import)* | Frozen **LeJEPA ViT-S/16** + DPT 3D lifter + Layer 1 (`256²`) / Layer 2 (`512²`) flow maps + `g_ctx = MLP_global(z, p, η_3D) ∈ ℝ³²` | `~33–37M` (`~74–83 MB` FP16) | `~40–150 ms` once | Builds the persistent base splat set $S_{\rm base}$ (`~5k–10k` parents) and uploads a `128`-byte `g_ctx` uniform buffer. **Never runs during orbiting or zooming.** |
| **Tier 2 · Live 3D World-Space Procedural** *(on-demand per frame on zoom/LOD crossings)* | **Rosse WGSL LOD compute pass** (`pcg4d(seed, parent_id, lod, j)`): analytical Rosse rules in MVP-2–4 → drop-in **`~8K–32K`-param fused WGSL MLP** post-S4 | `< 64 KB` FP16 weights (fits in WGSL shared mem!) | **`0 ms` on orbit; `< 0.5–1.5 ms` on zoom crossing** | Generates persistent 3D child splats (sub-arm dust spurs, H II knots, star clusters) **only for newly-crossed visible parents**, cached in a persistent GPU ring buffer. **Zero ONNX dispatch overhead; zero "shower-door" shimmer.** |
| **Tier 3 · Optional Every-Frame Screen-Space** *(60–120 FPS)* | Analytic WGSL or tiny **`~0.1–0.3M` depthwise-separable CNN** | `< 1 MB` | **`1–3 ms/frame`** | Strictly **screen-space optics & display**: telescope PSF diffraction spikes/halos, optical glare, `BandSpec`-matched detector noise, anti-aliasing/fast upscaling, calibrated `asinh`/multi-band tone-map. **Hard rule:** never invents 3D stars/dust in 2D screen space (prevents swimming/shimmer on transparent additive galaxies). |

#### Tier 2 Sparse Morton Octree / BVH Traversal, GPU Ring-Buffer Cache & Fused WGSL MLP
1. **Camera-Driven Implicit Sparse Morton Octree / BVH (`Octree-GS` [`2403.17898`](https://arxiv.org/abs/2403.17898)):**
   - Rather than a pointer-chasing dense 3D octree (which wastes empty cells above/below thin galactic discs and causes GPU warp divergence), organise active anchors as a **sparse Morton-indexed octree / 2-level BVH** where depth is driven automatically by camera position and zoom:
     - **Hierarchical frustum culling:** A lightweight coarse BVH/octree pass (`~64–256` occupied spatial cells covering $S_{\rm base}$) culls ~95% of off-screen regions before individual splats are touched during deep spiral-arm dives.
     - **Automatic zoom-driven depth:** Visible occupied nodes whose projected radius exceeds `r_px > 4 px` descend recursively (`lod_level → lod_level + 1`, branching into $m \in \{4, 8\}$ children) and seamlessly collapse back up to their moment-conserving parent when zooming out.
     - **Local high-res dust clipmap (optional for close-in dives):** Pair the global `128×128×32` dust grid with a camera-centred fine octree/clipmap level around the viewer so dust lanes remain sharp inside spiral arms without expanding global VRAM.
2. **Persistent GPU Child Pool (`~2.5 MB` SoA, `0 ms` on constant-zoom orbit):** Maintain a `32,768`-slot child splat ring buffer indexed by a compact open-addressed GPU hash table keyed by `(parent_id, lod_level)` (or Morton node key). During octree traversal each frame:
   - **Cache hit** (orbiting or revisiting a spiral arm): read cached child splats directly (**`0` MLP / procedural evaluations**).
   - **Cache miss** (zooming deeper into a spiral arm): push to a bounded `spawn_queue` (**capped at `64–128` parents/frame** → max `~512–1,024` child evaluations/frame = **`< 0.5–1.5 ms`**), write generated children into LRU slots, and cross-fade smoothly over `r_px ∈ [4, 12]` px (or 3–4 frames) for zero hitching and zero popping.
3. **Fused WGSL MLP Drop-In Contract (`Scaffold-GS` [`2312.00109`](https://arxiv.org/abs/2312.00109) / `Gutierrez et al.` [`2001.04528`](https://arxiv.org/abs/2001.04528)):**
   - **MVP-2–4 (Day 1):** The sparse octree, GPU ring buffer, and `(parent_id, lod_level, j)` compute shader ship with **zero-training analytical Rosse splitting**.
   - **Post-S4 upgrade (zero renderer rewrite):** Swap *only* the inner WGSL child-synthesis function to a **`2`-hidden-layer `32–48`-wide SiLU MLP** (`~8K–20K` FP16 weights exported directly from PyTorch as a raw `Float16Array`, loaded into `var<workgroup>` shared memory). Input (`~24` floats): broadcast `g_ctx` (or `8`-d per-component FiLM), parent local coordinates `(r/R_d, |z|/h_z, spiral_phase, component_id, log_scale, lod_level)`, `pcg4d(seed, parent_id, lod, j)`, and 3D periodic Fourier/hash noise; outputs child displacement, scale ratio, orientation delta, spectral-basis perturbation $\Delta u_j$, and dust optical-depth delta $\Delta\tau_j$.
   - **Training & parity gates:** Train offline in PyTorch against real nearby high-res **PHANGS HST+JWST** spiral-arm crops via `ForwardObservationOperator` (§4.1A, teaching real knot clustering, dust spurs, and MIRI PAH filaments) + **Rosse synthetic extremes** (keeping 12-arm/3-ring extrapolations well-behaved). Require **PyTorch↔WGSL FP16 parity `max|Δ| < 1e-3`**, **`0` cache misses on `360°` constant-zoom orbit**, and **`< 0.5%` PSF-convolved flux drift**.
4. **Four Mandatory Moment-Conservation & Geometry Guards (Applying to Both Analytical & Learned Tier-2 Splits):**
   - **Orthonormal $m \ge 4$ template (zero `NaN` / zero matrix inversion):** Project child offsets through an explicit orthonormal whitened template in the parent's eigenframe (or regularised Cholesky $L_\delta L_\delta^\top = C_\delta + \epsilon I$, $\sim 15$ FLOPs — never raw $C_\delta^{-1/2}$!).
   - **Sub-PSF validity bound:** Split only when $\sqrt{\eta\lambda_{\max}(\Sigma_{\rm proj})} \ll \sigma_{\rm PSF, ref}$ (cross-fading across $r_{\rm px} \in [4, 12]\text{ px}$). Under locally uniform dust, this preserves exact 0th/1st/2nd moments and keeps PSF-convolved `256²` flux drift **`< 0.5%`** (noting explicitly that higher cumulants and Jensen's inequality under steep dust gradients prevent mathematical zero drift on large non-sub-PSF splits!).
   - **Multi-band colour consistency:** Either share parent spectral ratios across children or solve an explicit $m \ge 4$ per-band linear weight balance so centroids remain aligned across all active bands.
   - **Frustum culling:** Hierarchical BVH/octree culling ensures only visible parents (`~50–300`) split on demand, keeping active GPU splats capped at `~10k–30k`.

### 5.4 Core Scientific Experiment (Paper 2: Extending GalaxyGS to Single-View & Procedural-vs-Learned Attribution)

All single-view Arms **B–G** receive the **exact same single-view input observation** (evaluated under two pinned input regimes: *(i)* native TNG50-SKIRT optical `(g, r, i)` and *(ii)* SDSS-degraded `256²` `(g, r, i)`), tested on held-out TNG50-SKIRT DR2 Subhalos AND zero-shot on all **30 SKIRT-Auriga** galaxies using **GalaxyGS's exact evaluation metrics (`NMSE`, `SAM_w`, `E_flux`, `E_SED`, `E_{R_e}`, `SW_1`, `E_{M_d}`)** + **staged 3-phase optimisation & top-10% bright-weighted `asinh`/cosine/SED losses (`arXiv:2611.24723` Eqs. 8–14)**:

| Arm | Method | Exact Mathematical Definition & Control Role |
|---|---|---|
| **A** | Multi-view GalaxyGS per-scene optimisation (`11–14` views) | Reference upper bound (multi-view access; apples-to-apples with GalaxyGS Table 1) |
| **M0** | **Rosse-only (`scaffoldOnly`, zero ML)** | **Pure procedural ceiling** (optimising only Rosse's ~19 structural params, $\Delta S_{\rm ML}\equiv 0$) |
| **B / M1** | Single-view GalaxyGS optimisation, **no Rosse prior** | Unconstrained 1-view pure-ML baseline (featureless sphere/disc init) |
| **C** | Single-view optimisation + Rosse smooth 3D prior | Isolates explicit geometric/disc-thickness prior |
| **D** | Single-view optimisation + **inclination-projected-out `c4_lejepa_d4` prior** | Penalises `S.Cleaner` intrinsic-morphology drift across views (explicitly projecting out `c4_lejepa_d4`'s `0.9156` inclination subspace so novel edge-on views are NOT forced face-on!) |
| **E / M2** | Single-view optimisation + **Rosse smooth scaffold + intrinsic LeJEPA priors** | Full hybrid — must beat `M0` on pixel/non-axisymmetric fidelity AND beat `B/M1` on unobserved edge-on 3D geometry & zero-shot Auriga |
| **M3** | **Corrupted-prior adversarial control** | Deliberately wrong arm count / $2\times$ wrong $h_z/h_R$ — proves ML overrides bad scaffolds from image evidence |
| **F** | Amortised feed-forward Mode A $Q_\psi$ (ablating **Frozen LeJEPA ViT-S/16 + DPT skip** vs `z_supervised` ViT vs scratch `3–4M` CNN control on identical TNG50-SKIRT split!) | Real-time browser commit test |
| **G** | Mode A + short Mode B staged refinement (`100–300` steps) | Speed–accuracy Pareto frontier |

- **Procedural-vs-Learned Attribution Metrics (Mandatory in Paper 2 & Sandbox UI):** Separate every galaxy strictly into $S = S_{\rm proc}(\texttt{scaffoldOnly}) \oplus \Delta S_{\rm ML} \oplus S_{\rm LOD}$ and report: *(1)* linear & high-pass residual flux fractions $\rho_{\rm flux}, \rho_{\rm HF}$, *(2)* pixel-aligned non-axisymmetric correlation $r_{\rm asym} = \mathrm{Corr}(I_{\rm GT} - I_{\rm axi},\, R_{\rm model} - I_{\rm axi})$ (where unconditioned procedural clumps score `~0` and genuine learned knots/lanes score strongly positive), *(3)* `Galaxy-FD` / `statmorph` drop from `M0 → M2`, and *(4)* a live **4-panel provenance viewer** in the UI (`Input | Rosse Macro-Scaffold | Learned Residual | Final + Sub-PSF LOD Mask`).

**Three-paper publication roadmap** (contingent on experimental gates):
1. **Paper 1 — *Galaxy-JEPA*:** Self-supervised physical morphology representations (`c4_lejepa_d4` vs I-JEPA/MoCo/MAE/Supervised, `E0–E23` ladder, `Axes A–H`, `S.Cleaner` circuits).
2. **Paper 2 — *Galaxy Gaussian Splatter*:** Extending GalaxyGS to single-view amortised radiative Gaussian fields via LeJEPA + Rosse structural priors (Arms `A–G` on TNG50-SKIRT DR2 + zero-shot SKIRT-Auriga).
3. **Paper 3 — *Neural Procedural Galaxy Sandbox*:** Forward-model multi-survey Band Registry SR (`SDSS/DECaLS/HSC/Euclid/HST/JWST/Roman`), deterministic embedding-derived seeds, moment-conserving LOD splats, unrestricted extreme editing, and zero-sort WebGPU execution.

---

## 6. Staged Implementation Plan & Quantitative Acceptance Gates

Stage **S0** (deterministic procedural + photometric WebGPU/PyTorch splat engine) has zero dependency on LeJEPA/flow-matching training and can be developed cleanly in parallel (isolated git worktree, light CPU/WebGPU tests), while **S1–S4** sequence strictly after PR #8 → PR #9:

| Stage | Deliverable | Concrete Quantitative Gate |
|---|---|---|
| **S0 · Photometric 3DGS Engine & PyTorch Twin (`Galaxy-JEPA/web/` + `src/galaxy_jepa/splats/`)** | **S0.1–S0.6:** Frozen `RadiativeSplat3D` + zero-init `SplatResidual` contract; differentiable PyTorch twin (fast zero-sort + exact GalaxyGS Eq. 2 compositing); Core-WebGPU `splat-{sample,project,draw,tonemap}.wgsl` + `1 MB` 4-Z-packed 3D dust volume; SVO multi-wavelength scrubbing (`0.15–500 µm`); Tier-2 sparse Morton octree + GPU ring buffer; `shells`/`lenses`/`mergers` adapters; `fromVotesPhotometric` + `scaffoldOnly` + `unrestricted`; `~40`-line `splats-to-samples` port-back contract (`Ma1achy/Rosse` untouched!). | `splat.wgsl` vs PyTorch parity `max\|Δ\| < 1e-4` FP32; zero `rgba16float` overflow up to `x_i = 50` (`~10⁵` nMgy); `i = 0°→90°` flux conservation `< 0.5%`; `0` cache misses on `360°` orbit; `≥ 60 FPS` at `1024²` for `10k` splats; `Ma1achy/Rosse` ink goldens 100% untouched. |
| **S1 · Layer 1 Native `256²` Anchor (MVP-1 / PR #10)** | Native `256²` SDSS/GZ2 flow generator (`FM → SoFlow / pMF / Shortcut`) conditioned on `c4_lejepa_d4` `mean_b11` (+ conditional-dropout Rosse `m` for extreme mode). | Clears PR #10 gates (`supervised_vit_s16` Galaxy-FD/KID, `statmorph`, `≤ 33 ms` WebGPU p95). |
| **S2 · Differentiable `GalaxyGS` & Feed-Forward 3DGS (MVP-3 / PR #11b — Paper 2)** | Clean-room `GalaxyGS` + Mode-A **Frozen LeJEPA ViT-S/16 + `~2–3M` DPT/conv skip** (`η_3D` stochastic vertical latent; plus `3–4M` scratch CNN mobile/ablation arm) + Arms `A–G` on TNG50-SKIRT DR2 & zero-shot SKIRT-Auriga. | Beats 2D bulge+disc warp & Arm B on held-out novel-view SSIM/asinh-PSNR & `(g-r)` reddening slope; Mode A `≤ 80 ms` once-on-commit WebGPU recovering `≥ 90%` of Mode B; zero edge-on billboard collapse. |
| **S3 · Forward-Model Band Registry & Layer 2 Null-Space SR (MVP-4 / PR #11c)** | `BandSpec` / `ForwardObservationOperator` (SVO FPS, integer-oversampled FFT PSF, $P_N(u,v)$ correlated-noise weighting) + `256² → 512²` browser-safe unshuffled `pMF`/`FluxFlow` SR + Wiener consistency. | `D_PSF(x_HR)` matches $I_{256}$ (`< 1%` flux error, eroded `validity_mask`); beats bicubic & unconstrained SR on held-out HSC/DESI–HST `statmorph`; `< 100 MB` peak WebGPU VRAM (`< 128 MiB` per binding). |
| **S4 · Unified Browser Sandbox** | End-to-end WebGPU app: `L2` parser + `384`-d $(\lambda,\beta)$ controller + Layer 1 (`256²`) + Layer 3 (`GalaxyGS` splats) + Layer 2 (`512²` SR) + sub-PSF moment-conserving Rosse dives + **3DGS ↔ Rosse Ink** toggle. | Zero non-finite outputs; `5–16 ms` drag → `~120–200 ms` commit → `60+ FPS` 3D orbit; sub-PSF `9×` dive `< 0.5%` flux drift; tested on desktop GPU + CPU worker fallback. |

---

## 7. Future Research Extensions (Explicitly Deferred Post-Phase 10)

To prevent scope sprawl during MVP-1 through MVP-4, the following promising extensions are explicitly deferred until S0–S4 pass all acceptance gates:
1. **Tier-2 Learned WGSL Anchor-LOD MLP & Optional Tier-3 Optics CNN ([§5.3](#53-three-tier-neural-execution-cadence--deep-zoom-procedural-detail)):** The GPU child ring buffer, `(parent_id, lod_level)` hash cache, and analytical Rosse splitting ship in S4; dropping in the trained `~8K–20K`-param WGSL MLP (trained on PHANGS HST+JWST + Rosse extremes) and optional `~0.1–0.3M` screen-space optics CNN requires zero renderer rewrite and executes cleanly post-S4.
2. **Coupled Multi-Wavelength Optical ↔ FIR/Submm Dust Energy Balance:** Soft local FIR (`λ ≥ 60 μm`) modified-blackbody coupling $L_{{\rm IR},k} \approx \eta_{\rm local} M_{{\rm dust},k} U(\mathbf p_k)$ with UV self-shielding $\exp(-\kappa_{\rm UV}\rho_{\rm dust})$ + separate PAH (`3.3/7.7/11.3 μm`) warm-dust template for JWST MIRI, validated against **DustPedia** & **SKIRT-Auriga** (never conflating equilibrium FIR MBB with stochastic MIR PAH emission!).
3. **Anchored Bidirectional Flow ↔ 3DGS Distillation:** Only explored if S1–S2 reveal a clear appearance gap that real SDSS + TNG50-SKIRT supervision alone cannot close.

---

## 8. Verified Primary References

1. **Wu, Y., Zhu, J., Yılmaz, D., Kawata, D. & Wang, H. (2026)** ‘Multi-Band Galaxy Novel-View Synthesis with Radiative Gaussian Fields’ (**GalaxyGS**). https://arxiv.org/abs/2611.24723
2. **Baes, M. et al. (2026)** ‘The TNG50-SKIRT Atlas: Spatially resolved synthetic galaxies from the ultraviolet to the submillimetre (DR2)’. https://arxiv.org/abs/2608.01908
3. **Liu, S. et al. (2026)** ‘FluxFlow: Conservative Flow-Matching for Astronomical Image Super-Resolution’ (19.5k DESI–HST pairs + Wiener test-time consistency). https://arxiv.org/abs/2605.03749
4. **Wang, Y., Yu, J. & Zhang, J. (2023)** ‘Zero-Shot Image Restoration Using Denoising Diffusion Null-Space Model’ (**DDNM / DDNM+**, ICLR 2023). https://arxiv.org/abs/2212.00490
5. **Lu, Y., Lu, S., Sun, Q., Zhao, H., Jiang, Z., Wang, X., Li, T., Geng, Z. & He, K. (2026)** ‘One-step Latent-free Image Generation with Pixel Mean Flows’ (**pMF**, ICML). https://arxiv.org/abs/2601.22158
6. **Frans, K., Hafner, D., Levine, S. & Abbeel, P. (2024)** ‘One Step Diffusion via Shortcut Models’. https://arxiv.org/abs/2410.12557
7. **Yu, Z., Chen, A., Huang, B., Sattler, T. & Geiger, A. (2024)** ‘Mip-Splatting: Alias-free 3D Gaussian Splatting’ (CVPR 2024). https://arxiv.org/abs/2311.16493
8. **Zha, R., Lin, T.J., Cai, Y., Cao, J., Zhang, Y. & Li, H. (2024)** ‘R²-Gaussian: Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction’ (NeurIPS 2024). https://arxiv.org/abs/2405.20693
9. **Feng, X., He, Y., Wang, Y. et al. (2024)** ‘SRGS: Super-Resolution 3D Gaussian Splatting’. https://arxiv.org/abs/2404.10318
10. **Hu, J. et al. (2024/2025)** ‘GaussianSR: High Fidelity 2D Gaussian Splatting for Arbitrary-Scale Image Super-Resolution’ (AAAI 2025). https://arxiv.org/abs/2407.18046 ; **Yu, X. et al. (2024)** ‘GaussianSR: 3D Gaussian Super-Resolution with 2D Diffusion Priors’. https://arxiv.org/abs/2406.10111
11. **Szymanowicz, S. et al. (2023–2025)** ‘Splatter Image’ (CVPR 2024, https://arxiv.org/abs/2312.13150) & ‘Flash3D’ (3DV 2025, https://arxiv.org/abs/2406.04343).
12. **Ye, B. et al. (2024/2025)** ‘NoPoSplat: No Pose, No Problem’. https://arxiv.org/abs/2410.24207
13. **Han, Y. et al. (2026)** ‘WebSplatter: Enabling Cross-Device Efficient Gaussian Splatting in Web Browsers via WebGPU’. https://arxiv.org/abs/2602.03207
14. **Kerbl, B. et al. (2023)** ‘3D Gaussian Splatting for Real-Time Radiance Field Rendering’. https://arxiv.org/abs/2308.04079
15. **Lu, T. et al. (2024)** ‘Scaffold-GS’ (https://arxiv.org/abs/2312.00109) & **Ren, K. et al. (2024)** ‘Octree-GS’ (https://arxiv.org/abs/2403.17898).
16. **Bruzual, G. & Charlot, S. (2003)** ‘Stellar population synthesis at the resolution of 2003’, *MNRAS*. https://arxiv.org/abs/astro-ph/0309134
17. **Kapoor, A.U. et al. (2021)** ‘SKIRT-Auriga’, *MNRAS*. https://doi.org/10.1093/mnras/stab2043
18. **Walmsley, M. et al. (2022)** ‘Galaxy Zoo DECaLS’ (33,124 GZ2 overlap), *MNRAS*, 509(3), 3966. https://academic.oup.com/mnras/article/509/3/3966/6378289
19. **Hirata, C. et al. (2023–2025)** ‘Roman IMCOM Coaddition’ (https://arxiv.org/abs/2303.08749 ; https://arxiv.org/abs/2410.05442 ; https://arxiv.org/abs/2509.18286) & **Laliotis, K. et al. (2024–2025)** Roman noise bias & `imDestripe` (https://arxiv.org/abs/2410.11088 ; https://arxiv.org/abs/2512.05949).
20. **Rodrigo, C. et al. (2024)** ‘SVO Filter Profile Service’. https://arxiv.org/abs/2406.03310 ; http://svo2.cab.inta-csic.es/theory/fps/
21. **Gutierrez, J. et al. (2020)** ‘On Demand Solid Texture Synthesis Using Deep 3D Networks’. https://arxiv.org/abs/2001.04528
22. **Salmon, J.K. et al. (2011)** ‘Parallel Random Numbers’ (https://doi.org/10.1145/2063384.2063405) & **Jarzynski, M. & Olano, M. (2020)** ‘Hash Functions for GPU Rendering’ (https://jcgt.org/published/0009/03/02/).
23. **Multi-Survey Resources (Dec 2026):** **Rosse** (https://github.com/Ma1achy/Rosse), **Roman at MAST** (https://archive.stsci.edu/missions-and-data/roman), **Roman Data Releases** (https://roman-docs.stsci.edu/data-handbook/wfi-data-levels-and-products/data-releases), **OpenUniverse 2024** (https://irsa.ipac.caltech.edu/data/theory/openuniverse2024 ; https://registry.opendata.aws/openuniverse2024/), **Euclid DR1-Foundation** (https://www.cosmos.esa.int/web/euclid/euclid-dr1), **DustPedia** (875 galaxies, UV–submm), **PHANGS** (`https://archive.stsci.edu/hlsp/phangs`), **Rubin/LSST DP1/DP2** (data-rights access caveat), **Gaia DR4** (`Dec 2026`, ESA Gaia Archive) & **Edenhofer et al. (2024)** parsec-scale Milky Way 3D dust map (https://arxiv.org/abs/2308.01295).
