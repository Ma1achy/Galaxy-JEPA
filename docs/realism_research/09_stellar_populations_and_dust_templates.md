# 09 — Stellar Population Synthesis (SPS), Dust Templates & Scaling Relations

Phase 1 verification of our spectral population libraries, nebular line coupling, dust emission templates, and whole-galaxy empirical scaling relations (`docs/realism_goal.md`).

---

## 1. Stellar Population & Dust Emission Libraries

| Component | Library & Citation | Licence | Integration in `s0-splats` |
| --- | --- | --- | --- |
| **Simple Stellar Populations (SSPs)** | **FSPS v3.2** via `python-fsps` (Conroy, Gunn & White 2009, *ApJ* 699, 486; Conroy & Gunn 2010, *ApJ* 712, 833; MIST isochrones + MILES/BaSeL stellar libraries, Kroupa IMF) | **MIT License** | Pre-integrated at native spectral resolution against **27 exact SVO Filter Profile Service transmission curves** (`GALEX`, `SDSS`, `DESI/DECaLS`, `HST ACS/WFC3`, `JWST NIRCam/MIRI`, `Euclid VIS/NISP`, `Roman WFI`) across $5\text{ metallicities } \log_{10}(Z/Z_\odot) \in [-1.5, +0.25] \times 22\text{ ages } \log_{10}(t/\text{yr}) \in [6.0, 10.15] \times 5\text{ redshifts}$, baked into `configs/spectra/default_sed_v2.json` and `web/src/photometric/default_sed_v2.json`. *(Alternatives BC03 and BPASS v2.2 reviewed; FSPS v3.2 + Cloudy is already integrated, MIT-licensed, and covers $0.09\text{--}1000\,\mu\text{m}$ seamlessly.)* |
| **Nebular Continuum & Emission Lines** | **Cloudy** photoionisation grid for FSPS (Byler et al. 2017, *ApJ* 840, 44) | **MIT / BSD-3 open tables** | Stored as continuum-subtracted `star_neb_delta_by_z` (`sn`) scaled by `f_neb` (`dust_or_neb in [0, 1]`). Because `sn` vanishes automatically in FSPS for $\log_{10}(t/\text{yr}) \gtrsim 7.0$ ($>10\,\text{Myr}$, once O-stars die), **nebular $\text{H}\alpha, \text{H}\beta, [\text{O}\,\textsc{iii}], [\text{N}\,\textsc{ii}], [\text{S}\,\textsc{ii}]$ emission is physically locked to the local young population's Lyman-continuum ionising photon rate $Q(\text{H}^0)$**, never an uncoupled artistic dial! |
| **IR Dust & PAH Emission** | **Draine & Li (2007, *ApJ* 657, 810)** Milky Way `MW3.1` carbonaceous PAH + amorphous silicate grain size distribution models | Published public astronomical templates | Pre-integrated across $5\text{ PAH mass fractions } q_{\text{PAH}} \in [0.47\%, 4.58\%] \times 10\text{ radiation intensities } \log_{10} U_{\min} \in [-1.0, +1.5]$ for both diffuse ISM (`U = U_min`, `dust_diff`) and power-law star-forming PDRs (`U_min..10^6`, `dust_pdr`), normalised per unit bolometric IR luminosity $10^6\,L_{\odot,\text{bol}}$. |

---

## 2. Multi-Tracer Star-Formation Consistency & Whole-Galaxy Scaling Relations

1. **Kennicutt (1998, *ARA&A* 36, 189) & Kennicutt & Evans (2012) Multi-Tracer SFR Agreement:**
   - Unattenuated young population $\text{FUV}$ ($0.154\,\mu\text{m}$), nebular $\text{H}\alpha$ (`hst.wfc3.f657n` excess), and absorbed-and-reemitted total infrared luminosity $L_{\text{TIR}}$ ($8\text{--}1000\,\mu\text{m}$) all derive from the **exact same FSPS + Cloudy young stellar mass/age distribution** and energy-balanced absorbed bolometric luminosity $L_{\text{IR}} = L_{\text{abs}}$, guaranteeing self-consistent $\text{SFR}(\text{FUV}+\text{IR}) \approx \text{SFR}(\text{H}\alpha + 0.02\,\text{IR})$ within standard SSP age calibration tolerances ($\pm 0.25\,\text{dex}$).

2. **Observed Whole-Galaxy Scaling Relations (Targets for Automated Physics Tests):**
   - **Size–Luminosity (Shen et al. 2003, *MNRAS* 343, 978):** Physical half-light radius $R_{50,r} \in [1.5, 12]\,\text{kpc}$ scaling positively with $L_r$ within $\pm 2\sigma_{\ln R}$ ($\sigma_{\ln R} \approx 0.35\text{--}0.45$).
   - **Colour–Luminosity / Bimodality (Baldry et al. 2004, *ApJ* 600, 681):** Rest-frame face-on SDSS $(g - r) \in [0.68, 0.86]$ for quiescent early-type ellipticals vs $(g - r) \in [0.28, 0.62]$ for star-forming spirals, with positive radial colour bluing outward ($\nabla_R (g - r) < 0$) in inside-out star-forming discs.
   - **Mass–Metallicity & Radial Metallicity Gradient (Tremonti et al. 2004, *ApJ* 613, 898; Sánchez et al. 2014):** Central $\log_{10}(Z/Z_\odot)$ increases with galaxy luminosity/mass while radial gradient $\partial \log_{10} Z / \partial (R/h_R) \in [-0.18, -0.05]\,\text{dex}/h_R$.

---

## 3. Specific Wavelength Physics Issues Identified for Phase 4

1. **GALEX UV Presentation Channel Mapping (`spectra.ts`):** `presentMode == 0` canonical linear mode outputs pure `[NUV, NUV, FUV]` in nMgy/px, whereas `presentMode == 1` previously mapped `R = 1.0 * NUV` with high `luptonQ = 8.8`. Because a $10\,\text{Gyr}$ bulge has `NUV/FUV` $\approx 11:1$ (`2.28e-3` vs `2.10e-4` per $L_r$) and central MGE surface brightness scales as $\sigma_{\min}^{-2}$, mapping NUV directly to Red with high logarithmic stretch produced a warm golden-tan core in UV display renders. Mode B / GALEX display must use an authentic cool UV transfer curve and lower `luptonQ` so old bulges and halos fade to a tiny faint core while young FUV/NUV OB complexes dominate.
2. **Foreground Star Spectral Filtering (`sky-and-lensing.wgsl`):** Foreground Milky Way field stars must evaluate band-specific Planck/stellar SEDs across `(lam_R, lam_G, lam_B)` so cool K/M dwarfs ($T_{\text{eff}} \sim 3200\text{--}4600\,\text{K}$, $>70\%$ of field stars) vanish by $10^{-4}\text{--}10^{-7}$ in GALEX UV via Wien's law instead of rendering as warm stars in UV views.
