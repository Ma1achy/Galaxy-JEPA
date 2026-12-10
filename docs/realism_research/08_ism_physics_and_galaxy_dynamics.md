# 08 — Interstellar Medium (ISM) Physics, Spiral/Bar Dynamics & Tidal Mergers

Phase 1 astrophysics reference covering every item in the **Structure, Placement & ISM Physics Checklist** (`docs/realism_goal.md`).

---

## 1. Spiral Density Waves, Spurs & Turbulent Clumping

1. **Concave Upstream Dust Shock $\to$ H II $\to$ Aging Cluster Drift (Roberts 1969, *ApJ* 158, 123; Egusa et al. 2009, *ApJ* 697, 1870; Pour-Imani et al. 2016, *ApJL* 827, L2):**
   - Inside corotation ($R < R_{\text{CR}}$, $\Omega(R) > \Omega_p$), rotating gas overtakes the trailing spiral potential minimum and shocks on the **inner concave (upstream)** edge (`dustPhaseRad = +chi * sgn(Omega - Omega_p) * delta_0 * M_perp^2 / (1 + M_perp^2)`).
   - Newly collapsed GMCs ignite $\text{H}\,\textsc{ii}$ regions (`t ~ 2–6 Myr`) immediately **downstream** of the dust lane, followed by UV-bright B-star associations (`15–80 Myr`) further downstream (`drift = -chi * (Omega(R) - Omega_p) * t`), atop a broad symmetric $>1\text{ Gyr}$ old-stellar NIR potential wave.
2. **Magneto-Jeans Spurs/Feathers & Multi-Scale Jeans Clumping (Kim & Ostriker 2002, 2006, *ApJ* 646, 213; Elmegreen et al. 2006):**
   - Real arms are **not** smooth continuous tubes: sheared Kelvin–Helmholtz / magneto-Jeans instabilities launch trailing dark dust **feathers/spurs** into the inter-arm zone at quasi-periodic spacing $\sim 2\text{--}4\,\text{Jeans lengths}$, while multi-scale turbulent density fluctuations break star-forming arms and rings into irregular **giant complexes separated by dark gaps and outer bifurcations**.

---

## 2. Bars, Ansae & Resonance Rings

- **Fast Bar Corotation Ratio (Athanassoula 1992, *MNRAS* 259, 345; Aguerri et al. 2015):** $\mathcal{R} = R_{\text{CR}} / R_{\text{bar}} = 1.2\text{--}1.4$.
- **Leading-Edge Bar Dust Shocks & Nuclear $x_2$ Ring:** Off-axis $x_1$-orbit shocks form curved dark dust lanes along the **leading** edges of the bar shaft, sweeping gas inward onto an orthogonal $x_2$-orbit ILR nuclear starburst ring ($a_{x_2} \approx 0.15\text{--}0.20\,R_{\text{bar}}$) while evacuating dark "bar-swept" cavities (Buta 2017, NGC 1300 / NGC 1365) on either side of the bar and piling old stars into bar-tip **ansae** (Martinez-Valpuesta et al. 2006) and boxy/peanut X-buckled pseudobulges (Combes et al. 1990).
- **Resonance Rings (Buta & Combes 1996):** Inner ring at $R_r \approx 1.0\,R_{\text{bar}}$ (4:1 ultra-harmonic resonance); outer ring at $R_{\text{OLR}} \approx 1.7\text{--}2.1\,R_{\text{bar}}$.

---

## 3. Multi-Phase Gas: H II Regions, Diffuse Ionised Gas (DIG) & Extended H I

1. **H II Regions, Ionisation Fronts, Pillars & Strömgren Scaling (Osterbrock & Ferland 2006; Kennicutt et al. 1989):**
   - Luminosity function follows $dN/dL \propto L^{-\alpha}$ ($\alpha \approx 1.8\text{--}2.0$); Strömgren radius scales with ionising luminosity as $R_S = [3 Q(\text{H}^0) / (4\pi n_H^2 \alpha_B)]^{1/3} \propto L(\text{H}\alpha)^{1/3}$.
   - At `S4–S5` close range, EUV radiation + stellar winds carve an inner `[O III] 5007 Å` cavity bounded by a limb-brightened `Hα + [N II] + [S II]` ionisation front, warm `3.3 / 7.7 / 11.3 µm` PAH photodissociation shell, and shadowed **elephant-trunk molecular pillars** pointing back toward the central OB cluster (e.g. M16 Eagle, Carina, 30 Doradus).
2. **Diffuse Ionised Gas / Reynolds Layer (Zurita et al. 2000; Poetrodjojo et al. 2019; Belfiore et al. 2022 PHANGS-MUSE):**
   - Leaky H II regions ionise a smooth, thicker **DIG envelope** ($h_{z,\text{DIG}} \approx 0.3\text{--}0.8\,\text{kpc} \approx 3\text{--}5\times h_{z,\text{H II}}$) carrying **25–45%** of total spiral $\text{H}\alpha$ flux — preventing star-forming arms from looking like isolated "beads on black vacuum" in optical/H$\alpha$ images!
3. **Extended Atomic H I Disc Beyond $R_{25}$ (Bigiel et al. 2008, *AJ* 136, 2846; Wang et al. 2016, *MNRAS* 460, 2143):**
   - Inner $\Sigma_{\text{H I}}$ saturates near $\sim 9\,M_\odot\,\text{pc}^{-2}$ where gas converts to $\text{H}_2$ (`Kennicutt–Schmidt` $\Sigma_{\text{SFR}} \propto \Sigma_{\text{gas}}^{1.4}$), while an outer flared/warped atomic $\text{H I}$ + faint XUV/dust envelope extends smoothly to $R_{\text{H I}} \approx 1.6\text{--}2.5\,R_{25}$ following the tight Wang et al. (2016) $D_{\text{H I}}\text{--}M_{\text{H I}}$ relation ($\sigma \approx 0.06\,\text{dex}$).

---

## 4. Extinction Curves, Reflection Nebulae & 3D Parsec Dust

- **Milky Way, LMC & SMC Extinction Curves (Cardelli, Clayton & Mathis 1989; Fitzpatrick 1999; Gordon et al. 2003):**
  - Milky Way ($R_V = 3.1$): strong $2175\,\text{\AA}$ carbonaceous bump + steep FUV rise ($A_{\text{FUV}}/A_V \approx 4.8$, $A_{\text{NUV}}/A_V \approx 3.1$).
  - LMC ($R_V = 3.41$, weaker $2175\,\text{\AA}$ bump $\sim 0.5\times$) and low-metallicity **SMC bar** ($R_V = 2.74$, nearly absent $2175\,\text{\AA}$ bump $\sim 0.05\times$, steeper FUV power law) — supported directly by `attenuation_curve_k_lambda(delta_slope, uv_bump_strength, r_v)` in `spectra.py` / `spectra.ts` as metallicity $\log_{10}(Z/Z_\odot)$ decreases!
- **Blue Reflection Nebulae (Draine 2003, *ApJ* 598, 1017):** Optical scattering cross-section $\sigma_{\text{scat}}(\lambda) = \omega(\lambda)\sigma_{\text{ext}}(\lambda)$ peaks in $B/V$ around B-type stars ($T_{\text{eff}} \sim 10,000\text{--}20,000\,\text{K}$ that are cool enough not to photoionise an H II Strömgren sphere, producing pure sapphire-blue Pleiades/NGC 1977 reflection dust).
- **3D Galactic Dust Power Spectrum (Edenhofer et al. 2024, *A&A* 685, A82):** Log-normal filamentary density field with power-law slope $\sim k^{-2.7}$ down to parsec scales.

---

## 5. Tidal Mergers & Interactions (Toomre & Toomre 1972; Barnes & Hernquist 1996; Darg et al. 2010)

- **Physics requirement:** Tails, bridges, and remnants must emerge from **time-integrated restricted 3-body / KDK orbital + test-particle dynamics** (`web/src/photometric/sim/merger-sim.ts`), never static hand-drawn Bézier curves.
- **Critical improvement identified for Phase 4:** Along high-strain tidal tails ($\text{stretch} > 1.4$), stellar tracer splats must **anisotropically elongate their covariance along the local tidal strain eigenvector** so tails form continuous, smooth, ribbon-like stellar streams (like NGC 4676 *The Mice* and NGC 4038/39 *The Antennae*) rather than disconnected blotchy beads, while collisional gas tracers dissipate into the central cores and overlap shock zone!
