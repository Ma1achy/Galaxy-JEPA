# 05 — Astrophysical Radiative Transfer Codes & Edge-On Disc Models

Phase 1 research notes covering **SKIRT**, **RADMC-3D**, **Hyperion/Powderday**, **DIRTY**, and **TRADING**, plus observational edge-on dust models and our offline validation architecture.

---

## 1. Astrophysical Radiative Transfer Codes Studied

| Code | Citation | Licence | Core Physics & Numerical Method |
| --- | --- | --- | --- |
| **SKIRT 9** | Camps & Baes (2015, 2020, *Astron. Comput.* 31, 100381) | **GPLv3** | 3D Monte Carlo dust radiative transfer with **Yusef-Zadeh et al. (1984) photon peel-off** toward virtual cameras at every emission and forced scattering event, continuous optical-depth absorption along paths, octree/Voronoi dust grids, Draine & Li (2007) / THEMIS stochastic PAH + thermal dust re-emission enforcing global/local energy balance $L_{\text{IR}} = L_{\text{abs}}$. |
| **RADMC-3D** | Dullemond et al. (2012, `ascl:1202.015`) | **GPLv3** | Bjorkman & Wood (2001) Monte Carlo dust temperature equilibration + anisotropic Henyey–Greenstein scattering source function + exact characteristic ray-tracing for multi-wavelength synthetic imaging. |
| **Hyperion** & **Powderday** | Robitaille (2011, *A&A* 536, A79); Narayanan et al. (2021, *ApJS* 252, 12) | **BSD-3-Clause** (Hyperion) / **GPLv3** (Powderday) | Couples hydrodynamical galaxy simulations (IllustrisTNG, SIMBA) with **FSPS** stellar populations and 3D dust MCRT; models unresolved young H II / PDR birth-cloud attenuation (`Charlot & Fall 2000`) separately from the diffuse ISM dust screen. |
| **DIRTY** | Gordon et al. (2001, *ApJ* 551, 269); Misselt et al. (2001) | Academic open source | Monte Carlo RT in **clumpy, two-phase fractal ISM** ($f_{\text{clump}}$, density contrast $C$); proves clumpy dust yields greyer effective attenuation curves and higher UV escape fractions than a uniform dust slab of identical dust mass. |
| **TRADING** | Bianchi (2007, 2008, *A&A* 490, 461) | Academic research code | 3D Monte Carlo RT tailored to clumpy spiral galaxies and edge-on discs (NGC 891, NGC 4565, NGC 5907), quantifying how molecular cloud clumping and spiral-arm dust compression alter edge-on midplane troughs and MIR/FIR emission profiles. |

> **Licensing rule:** Because SKIRT, RADMC-3D, and Powderday are GPLv3, we **never** copy or link their source code. For our mandatory offline radiative-transfer reference benchmark (`docs/realism_goal.md` Light Transport checklist), we implement a clean-room, self-contained **CPU 3D Peel-Off Monte Carlo Radiative Transfer Solver** (`tools/` / `tests/`) directly from the published Yusef-Zadeh et al. (1984) & Gordon et al. (2001) equations on the *exact* same 3D stellar emissivity $j_\lambda(\mathbf{x})$ and dust extinction $\kappa_\lambda(\mathbf{x})$ fields as our WebGPU splatter!

---

## 2. Edge-On Disc & Dust Geometry Findings Adopted

1. **Thin Dust Layer Embedded Inside Thicker Stellar Disc (Xilouris et al. 1999, *A&A* 344, 868; De Geyter et al. 2014, *MNRAS* 441, 869; Mosenkov et al. 2018):**
   - Fitting real edge-on spirals (NGC 891, NGC 4565, NGC 5907, IC 2531) with FitSKIRT consistently yields:
     $$\frac{h_{z,\text{dust}}}{h_{z,\text{thin stars}}} \approx 0.35\text{--}0.50, \qquad \frac{h_{R,\text{dust}}}{h_{R,\text{stars}}} \approx 1.35\text{--}1.55, \qquad \tau_V^{\text{face-on}}(0) \approx 0.4\text{--}1.5.$$
   - Because stars and dust are **3D-intermixed** (`tile-radiative-raster.wgsl` sorts emitting stellar splats and absorbing/emitting dust splats in true 3D depth along every ray), our engine naturally reproduces:
     - **Near-side vs far-side asymmetry** at intermediate inclinations ($45^\circ\text{--}85^\circ$, e.g. M104 Sombrero, NGC 2841, M64): the near-side dust lane silhouettes darkly against the background bulge, while the far-side dust lane lies *behind* the foreground bulge spheroid!
     - **Edge-on reddening & attenuation curve flattening:** at $i \to 90^\circ$, optical light from the midplane is heavily extinguished ($\tau_{V,\text{edge}} \sim 8\text{--}25$) so observed edge-on light is dominated by less-reddened outer-rim and higher-$|z|$ stars plus forward-scattered bulge light (`g_HG ~ 0.65`) peeking above and below the dark midplane trough.

2. **Global UV/Optical-to-IR Energy Balance ($L_{\text{IR}} = L_{\text{abs}}$):**
   - In `procedural.ts`, we integrate the absorbed UV–NIR bolometric luminosity across the stellar populations given mean dust optical depth $\tau_V$ and inclination-independent 3D escape fraction $f_{\text{abs}}(\tau_V)$, assigning `absorbedBolLum1e6Lsun` directly to the Draine & Li (2007) dust emission splats (`fractal-dust.ts`). We will validate this analytical 3D escape-fraction closure directly against our offline 3D Peel-Off MCRT solver across $\tau_V \in [0.1, 2.0]$ and record the exact discrepancy in `docs/realism_approximations.md`!
