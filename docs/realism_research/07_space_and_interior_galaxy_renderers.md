# 07 — Space & Interior Galaxy Renderers (`S5` Milky Way Views)

Phase 1 architectural review of **Gaia Sky** (open source), **Elite Dangerous** (*Stellar Forge* GDC talks), and **SpaceEngine**, diagnosing what makes `S5` interior disc views convincing and what fails.

---

## 1. Systems Studied

### 1.1 Gaia Sky (`gitlab.com/gaiasky/gaiasky`, ZAH / ARI Heidelberg for ESA Gaia)
- **Licence:** **Mozilla Public License 2.0 (MPL-2.0)** — open source; architectural concepts studied (zero code copied).
- **How it works:**
  - Organises stars into a multi-level LOD octree: distant stars render as 1-vertex **point sprites**, transitioning smoothly to camera-facing **quad billboards** with separated core + atmospheric/telescope **star-glow** PSF textures and polar diffraction masks at close proximity.
  - Renders Milky Way dust and nebulae into a reduced-resolution volumetric dust buffer while blitting depth/occlusion so bright emission clouds and stars behind midplane dust clouds are properly attenuated.
- **What succeeds vs what fails:**
  - *Succeeds:* Crisp point-like nearby stars with realistic high-dynamic-range PSF glare halos + dark obscuring rifts cutting across the bright Milky Way stellar band.
  - *Fails when naive:* Discrete 2D dust billboard quads visibly rotate or pop when the camera flies directly through a cloud (`S5–S6`), and large nearby Gaussian splats turn into giant screen-filling flat smudges if not clamped/split near the camera plane.

### 1.2 Elite Dangerous (*Stellar Forge* / Milky Way Skybox Architecture, Frontier Developments GDC Talks)
- **Licence:** Proprietary (published GDC talk principles only).
- **How it works:**
  - Separates **local parsec-scale stars & nebulae** (rendered directly as live 3D primitives around the ship) from **far-side galactic structure** ($d > 0.5\text{--}1\,\text{kpc}$), which is rendered by ray-integrating the galaxy's 3D stellar density + dust extinction field into a **cached low-frequency directional cube-map / octahedral skyband impostor** refreshed lazily only when the camera translates by a meaningful fraction of a scale height ($\Delta x > 0.05\,h_z$).
- **What succeeds:** From anywhere inside the disc (`S5`), looking along the midplane reveals a continuous, richly structured **Milky Way band** split lengthwise by the **Great Rift** dark dust lane and crowned by the warm golden **boxy/peanut central bulge**, with zero missing-splat gaps and zero per-frame distant-splat overdraw!

### 1.3 SpaceEngine (Vladimir Romanyuk — Published Technical Devblogs)
- **Licence:** Proprietary (published algorithmic descriptions studied).
- **How it works:**
  - Deterministic procedural octree seeded per cell generates OB associations, H II pillars/shells, reflection nebulae, and individual main-sequence/giant stars + binaries on demand, conserving the macro density field of the host galaxy so revisiting any coordinate reproduces the exact same stars and filaments.

---

## 2. Concrete Architecture Adopted for `S5` Interior & `S6` Fly-Throughs

1. **Nearby Stars Always Render as Crisp Point-PSF Sources, Never Giant Fuzzy Blobs:**
   - All octree & base resolved stars (`ARCHETYPE_POINT_STAR`) use the dedicated 2D Moffat/Airy screen-space PSF evaluator (`tile-cull-count.wgsl` + `tile-radiative-raster.wgsl`) with true $1/d^2$ inverse-square flux scaling and telescope diffraction spikes + glare rings (`sky-and-lensing.wgsl`) when flying close in `S5`.
2. **Near-Plane Splat Handling (Zero Overdraw Explosion & Zero Pop):**
   - For 3D volumetric splats near or straddling the camera near plane (`depth <= 2 * s_max`), `tile-radiative-raster.wgsl` analytically integrates the **half-infinite forward ray chord** `[near_clip, +infinity)` via `front_frac = 0.5 * (1.0 - erf_approx_f32((near_clip - t_star) * sqrt(0.5 * ||d_tilde||^2)))` instead of abruptly culling at `depth == near_clip`, AND we cap maximum projected diffuse-splat overdraw contribution when the camera sits inside a coarse parent splat whose finer octree children have taken over.
3. **All-Direction Camera-Inside-Dust Extinction + Distant Milky Way Band Continuity (`S5`):**
   - When the camera is inside the disc (`S5`), `volumetric-godrays.wgsl` starts ray integration directly at `t_enter = near_clip` (`0.015 h_R` in front of the lens!), accumulating foreground extinction `tau_view_grid` through both `Cascade 1` (local parsec clouds/filaments surrounding the camera) and `Cascade 0` (full-disc midplane dust rifts) in *every* viewing direction — Looking along the plane produces the classic bright Milky Way band cleaved by dark molecular rifts; looking toward `(0,0,0)` shows the warm reddened bulge glow; looking toward $b = \pm 90^\circ$ opens a clear window out of the disc into the extragalactic deep field!
