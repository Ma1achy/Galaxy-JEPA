# 17 — Rendering at astronomical scale range: precision, depth, hierarchical LOD, procedural universe

Research note for Track U of `docs/RENDERER_ARCHITECTURE.md` §(a). Goal: SpaceEngine-style continuity — orbit one star, pull back to the whole galaxy, then to groups and clusters, with detail generated on demand. This note extends 01 (splat LOD), 03 (tile rasteriser), 04 (web viewers) and 07 (space renderers); it does not repeat them.

Step tags: **U1** frame table · **U2** scale shells · **U3** clipmap · **U4** star system · **U5** groups/clusters · **LOD** splat hierarchy/streaming.
Verification: arXiv IDs checked against `arxiv.org/abs` (title and author tags); DOIs checked against Crossref on 2026-12-11. Blogs, talks and interviews are labelled. **UNVERIFIED** marks a claim whose primary source I could not read. BibTeX: `docs/research/BIBLIOGRAPHY.bib`.

Correction to 07: its claims that SpaceEngine uses a "deterministic procedural octree seeded per cell" and that Elite publishes "Stellar Forge GDC talks" have no primary source I could find. The verified Elite source is the Doc Ross interview (§4.2). SpaceEngine has not published its internals (§1.9).

---

## 0. Arithmetic the design has to satisfy

All numbers below come from IEEE-754 ulp = 2^(⌊log2 x⌋ − p), with p = 52 for f64 and p = 23 for f32.

| Quantity | Value | Consequence |
|---|---|---|
| f32 ulp at 15 kpc (node-local galaxy coordinate) | 3.5e13 m ≈ **235 AU** | Matches the architecture's "≈340 AU at 4.5 h_R". Fine for pc-scale diffuse splats. Useless for planets, so U4 must be its own frame. |
| f32 ulp at 1 pc (star-system frame extent) | 2.1e9 m ≈ 0.014 AU | Fine for orbits. Planet surfaces need another nested frame. |
| f64 ulp at 50 kpc (galaxy frame origin, in group frame) | 2.6e5 m | Negligible. |
| f64 ulp at 10 Mpc (cluster-scale origin) | 6.7e7 m ≈ 4.5e-4 AU | Fine as a *relative* offset. |
| f64 ulp at 100 Mpc / 1 Gpc (root-absolute) | 5.4e8 m / 4.3e9 m ≈ 0.004 / 0.03 AU | Not fine for a camera 1e7 m from a planet. **Never form camera-relative offsets through root-absolute f64.** Walk to the lowest common ancestor (LCA) and sum offsets from there (§1.1). |
| f32 rounding of a per-frame translation `t` with ‖t‖ ≈ 15 kpc | 235 AU step | With the camera 1 pc from a disc splat, the whole node jumps by 235 AU / 1 pc ≈ 1.1e-3 rad, about **1.2 px at 1080p and 60° FOV**, every time `t` crosses a rounding step. This is the RTE problem (§1.3). A bare `mat3x4` frame table does not solve it. |
| 13-bit log depth key over AU → Gpc (ratio 1e14) | relative step ln(1e14)/8192 ≈ 0.39 % | For a galaxy at 10 Mpc, that is a 40 kpc bucket: the whole galaxy lands in one key, so intra-galaxy dust ordering is lost. |
| 13-bit log key over one shell (ratio 1e5) | 0.14 % relative step | Adequate inside a shell. Shells or node-range partitions are required (§2). |
| 24-bit log key over 1e14 | 1.9e-6 relative step | 19 pc at 10 Mpc. A single wide key could replace shells for *ordering*. Shells are still needed for binning budgets and compositing (§2.4). |

---

## 1. Precision: floating origin, RTE, hierarchical frames

### 1.1 Axelsson et al. 2017 — Dynamic Scene Graph (OpenSpace) — **key reference**
Axelsson, Costa, Silva, Emmart, Bock, Ynnerman. *Dynamic Scene Graph: Enabling Scaling, Positioning, and Navigation in the Universe.* CGF 36(3):459–468. DOI 10.1111/cgf.13202. The author PDF URL now returns 404, and the EG diglib refused automated fetches. My account comes from the abstract and from the descriptions in Bock 2020 §4.1.2 and Sagristà 2019 §3.2.
- **What it does:** the camera attaches to a scene-graph node, either the focus node or a dynamically chosen one. Traversal for rendering starts *from that node*, so a node's camera-relative transform is accumulated along the graph path from the camera's node to the target node, not from the global origin. The paper uses interval arithmetic to track how precision errors propagate through the pipeline. It drops near/far planes in favour of a floating-point depth buffer.
- **WHAT WE TAKE (U1):** store the camera as `(nodeKey, f64 localPos)`. Re-parent it when it leaves a node's bounds or enters a child's influence radius, with hysteresis. Each frame, build every active frame's camera-relative transform by an LCA walk: sum `originInParent` down from the LCA to the target and up from the camera's node, in f64. Root-absolute f64 is never formed. Interval-arithmetic error budgets suit a unit test: assert the worst-case ulp at every node kind against its closest legal viewing distance.

### 1.2 Bock et al. 2020 — OpenSpace: A System for Astrographics
Bock, Axelsson, Costa, Payne, Acinapura, Trakinski, Emmart, Silva, Hansen, Ynnerman. IEEE TVCG 26(1):633–642. DOI 10.1109/TVCG.2019.2934259. Open copy (NSF PAR) saved as `papers/bock2020-openspace-nsfpar.pdf`.
- §4.1.2: OpenSpace applies Axelsson's dynamic traversal "that treats the currently selected focus node as the origin… high numerical precision for objects close to the focus node regardless of their location relative to the global scene graph origin." Nodes carry optional Translation, Rotation and Scaling, plus a Renderable. Time is f64 seconds from J2000.
- **WHAT WE TAKE (U1, U5):** `SceneNode.frame` should have separate translation and rotation providers. Group and cluster nodes are *internal nodes* with no renderable; galaxies and star systems are render nodes. When a node is disabled, its subtree is skipped. This matches our `expand()` laziness.

### 1.3 Relative-to-eye (RTE) and hi/lo double encoding — Cozzi & Ring; Ohlarik
- Cozzi & Ring, *3D Engine Design for Virtual Globes*, A K Peters/CRC, 2011 (ISBN 9781568817118). Its Part "Precision" covers vertex-transform precision and depth-buffer precision. The year and DOI were not confirmed through Crossref. I could not locate the requested "GPU Pro" chapter by these authors (**UNVERIFIED**, possibly a misremembering).
- Ohlarik, *Precisions, Precisions* (AGI Insight3D blog, archived at help.agi.com; **blog**, year UNVERIFIED). It distinguishes RTC (relative-to-centre: an f64 model-view matrix downcast to f32 per object) from RTE (vertices made relative to the viewer, with a rotation-only model-view). The hi/lo encoding is the well-known Cesium/deck.gl form: `hi = f32(x)`, `lo = f32(x − hi)`. On the GPU, `(p_hi − eye_hi) + (p_lo − eye_lo)`.
- **WHAT WE TAKE (U1):** our splats are already f32 node-local, so `p_lo = 0` and RTE reduces to splitting only the *camera's node-local position*. Each frame-table entry becomes `{R: mat3 (f32), camLocal_hi: vec3<f32>, camLocal_lo: vec3<f32>}`, and the shader computes `R * ((p − camLocal_hi) − camLocal_lo)`. When the camera is near the splat, `p − camLocal_hi` is exact (Sterbenz lemma), so the result is accurate to about ulp(distance), not ulp(node extent). This removes the 1.2 px stepping from §0. Use RTC (`mat3x4`) only for frames whose nearest point is more than about 1e4 × ulp(extent) away. Cost: 6 extra FLOPs per splat and 24 B per frame entry.

### 1.4 Gaia Sky — floating camera and magnitude-space LOD
Sagristà, Jordan, Müller, Sadlo. *Gaia Sky: Navigating the Gaia Catalog.* IEEE TVCG 25(1):1070–1079, 2019. DOI 10.1109/TVCG.2018.2864508. Author copy saved as `papers/sagrista2019-gaiasky.pdf` (author-hosted; no arXiv version found).
- §3.2 "floating camera": a top node translates by −camera every frame. All scene-graph transforms are computed on the CPU with `java.math` arbitrary precision, and the GPU receives only the model-view and f32 shaders. The paper contrasts this with the Dynamic Scene Graph, which "requires the camera to be moved around in the scene graph." In Fig. 6, naive f32 broke down entirely at 1.5e9 m.
- §3.1 MS-LOD: an octree whose levels hold stars sorted by *absolute magnitude*, brightest at the root and at most Nσ per octant. Traversal opens an octant when its solid angle exceeds a threshold Θ. Pop-in is hidden by a linear fade over [Θ, Θ + r].
- §4.4.4: star "pseudo-size" comes from absolute magnitude, and the paper calls this not physically accurate.
- **WHAT WE TAKE (U1, U4, LOD):** (i) a floating camera with full-precision CPU transforms is the simple baseline. Choose LCA-walk f64 (§1.1) over arbitrary precision, because f64 suffices once offsets are relative (§0). (ii) MS-LOD is the right idea for procedural stars: a level is opened by *apparent flux*, not distance. We generate brightest-first per cell (§4.4). (iii) Do **not** copy pseudo-size. Use flux-conserving PSF splats (§5.5).

### 1.5 Fu & Hanson 2007 — power-scaled coordinates
Fu, Hanson. *A Transparently Scalable Visualization Architecture for Exploring the Universe.* IEEE TVCG 13(1):108–121. DOI 10.1109/TVCG.2007.2.
- PSC stores a position as `(x, y, z, s)` meaning `(x, y, z) · k^s`, so every scale is handled scale-neutrally.
- **WHAT WE TAKE (U2):** a check, not a mechanism. PSC is in effect what a log depth key plus per-shell scaling does. Adopt its *scale-neutral navigation* idea: camera speed proportional to the distance to the nearest node surface. This is standard in SpaceEngine and OpenSpace, but I have no primary source for SpaceEngine.

### 1.6 Thorne 2005 — floating origin
Thorne. *Using a Floating Origin to Improve Fidelity and Performance of Large, Distributed Virtual Worlds.* CW 2005, 263–270. DOI 10.1109/CW.2005.94 (Crossref misspells the author "Thome").
- **WHAT WE TAKE (U1):** the original argument for moving the world rather than the camera. Our frame table *is* a floating origin applied per frame and per node, so no re-basing event is needed.

### 1.7 Double-float emulation on GPUs (Dekker; Da Graça & Defour; Thall; Godot; luma.gl)
- Dekker 1971, *Numer. Math.* 18:224–242, DOI 10.1007/BF01397083: error-free TwoSum and TwoProduct (Veltkamp split).
- Da Graça & Defour 2006, arXiv:cs/0603115: float-float operators on graphics hardware, about 44 significant bits in practice. Saved.
- Thall 2006, SIGGRAPH research poster p. 52: df64/qf128 in Cg (DOI not confirmed).
- Godot, *Emulating double precision on the GPU to render large worlds* (**blog**). Godot builds the model-view in emulated double from hi/lo pairs. The post warns that true f64 in shaders is slow and crashes on some drivers.
- luma.gl docs, *GPU Floating Point Precision Techniques* (**docs**; deck.gl `fp64`).
- **WGSL constraint:** WGSL has f32, f16 (with the `shader-f16` feature), i32 and u32, and **no f64**. Float-float survives in WGSL only if the compiler does not fuse or reassociate. WGSL permits FMA contraction, which can break TwoSum, so error-free transforms are not guaranteed.
- **WHAT WE TAKE (U1):** do not emulate f64 per splat. The hi/lo *camera* split (§1.3) is the only place extended precision is needed, and it is plain subtraction with no TwoSum. If a camera-relative quantity ever needs >24 bits on the GPU (e.g. orbit integration), do it on the CPU in f64.

### 1.8 Celestia — 128-bit fixed point
Celestia `src/celutil/bigfix.{h,cpp}` (C. Laurel, 2007–08). BigFix is a 64.64 two's-complement fixed-point type for universal coordinates (**source code**, read via mirrors, e.g. DragonFly BSD xref of 1.6.1; check upstream `github.com/CelestiaProject/Celestia`).
- **WHAT WE TAKE (U1):** fixed point gives *uniform* absolute precision. 64 fractional bits of a light-year (the unit is UNVERIFIED) are far below the needed resolution. It is an alternative to the LCA walk if we ever need root-absolute keys, e.g. bookmarks or network sync. For bookmarks, `(nodeKey path, f64 local)` is enough and survives `genVersion` changes better.

### 1.9 Industry: SpaceEngine, Elite Dangerous, Star Citizen, Outerra
- **SpaceEngine** (Romanyuk / Cosmographic). It has published no technical description of its precision or octree scheme that I could find; the official blog (`spaceengine.org/news/`) covers features. Example: *Current work*, 17 Feb 2019, `spaceengine.org/news/blog190217/` (**blog**): ray-marched nebulae, star clusters generated inside nebulae, remnant systems inside remnant nebulae. Treat all SpaceEngine internals as **UNVERIFIED**. Gaia Sky 2019 §2.3 calls it closed-source and Hipparcos-seeded.
- **Elite Dangerous** — see §4.2. 64-bit packed hierarchical IDs, and an octree of sectors with 8 layers.
- **Star Citizen** — GamersNexus interview with Sean Tracy (**interview**): 64-bit *positioning* only. It was not a whole-engine conversion: AI stayed 32-bit, and physics was refactored. **WHAT WE TAKE:** confine f64 to positions and frames, exactly our CPU/GPU split.
- **Outerra** (Brano Kemen, **blog**): *Logarithmic Z-buffer* (2009) and *Maximizing depth buffer range and precision* (2012); see §2.

---

## 2. Depth: log keys, reversed-Z, multi-frustum, shell compositing

Our rasteriser is a compute tile rasteriser with per-tile sort keys (03, 04), not a hardware z-buffer. Hardware tricks transfer as **key quantisation** and **range partitioning** only.

### 2.1 Reed 2015; Upchurch & Desbrun 2012; Kemen 2012 — reversed-Z
- Reed, *Depth Precision Visualized* (**blog**, reedbeta.com / NVIDIA). Upchurch & Desbrun, *Tightening the Precision of Perspective Rendering*, JGT 16(1):40–56, DOI 10.1080/2151237X.2012.649987. Kemen 2012 (**blog**).
- Reversed-Z with a float depth buffer gives nearly uniform *relative* precision. Upchurch and Desbrun recommend an infinite far plane to minimise round-off.
- **WHAT WE TAKE (U2):** for any hardware-raster pass (star impostor spheres in U4, debug geometry), use `depth32float`, reversed-Z and an infinite far plane. In WebGPU, set `depthCompare: 'greater'` and clear to 0. For the compute splat path, the equivalent is the **log key** `k = ⌊2^b · ln(d/d_near)/ln(d_far/d_near)⌋`. Its relative step is ln(d_far/d_near)/2^b (§0).

### 2.2 Cesium 2018 — hybrid multi-frustum and log depth
*Hybrid Multi-Frustum Logarithmic Depth Buffer*, cesium.com/blog/2018/05/24/logarithmic-depth (**blog**). CesiumJS 1.45 put log depth inside each frustum. In their example scene, the frustum count fell from several to one, with 26 fewer duplicated draws. Multi-frustum remains the fallback when `EXT_frag_depth` is missing.
- **WHAT WE TAKE (U2):** multi-frustum is the precedent for our scale shells. Cesium's lesson is that log depth collapses most frusta, and what remains is a *budget and compositing* partition, not a precision one. Size shells by **binning and overdraw budget**, not by key bits.

### 2.3 Porter & Duff 1984 — associativity of *over*
Porter, Duff. *Compositing Digital Images.* SIGGRAPH '84, 253–259. DOI 10.1145/800031.808606.
- Premultiplied *over* is associative. So shells rendered independently into `(L_i, T_i)` (emission, transmittance) and composited far to near as `L = L_near + T_near · L_far`, `T = T_near · T_far`, equal one global front-to-back march, **provided no primitive's support spans two shells.**
- **WHAT WE TAKE (U2):** the shell compositor is exactly the existing `(emission, transmittance)` pair (`W/tile-radiative-raster.wgsl:613`). Two corrections are needed:
  1. **Straddling splats.** Camera-centred shells are spheres, and along a view ray `t` *is* the radial distance, so a shell boundary is a constant `t = r_b` for every pixel. The near-plane `front_frac` erf already in 07 §2.2 generalises to a pair of erf factors that split each straddling splat's chord integral into `[r_in, r_b)` and `[r_b, r_out)`. Emit the splat into both shells with complementary chord weights. This is exact for emission. For absorption it is exact under the slab approximation already in use.
  2. **Extinction double count (the architecture's open item).** Within shell *i*, an emitter's eye-to-splat extinction must integrate the volume only over `[r_in,i, t_splat]`, not from the eye. Nearer dust enters through `T_near` at composite time. Equivalently, the extinction clipmap ray march (`W/tile-cull-count.wgsl:55`) takes `t_start = r_in,i` per shell. Unit test: a uniform slab of dust spanning a shell boundary must give the same image with shells on and off.

### 2.4 Order-independent alternatives (WBOIT, MBOIT) — rejected for the main path
McGuire & Bavoil 2013, *Weighted Blended OIT*, JCGT 2(2):122–141 (saved `papers/mcguire2013-wboit.pdf`). Münstermann et al. 2018, *Moment-Based OIT*, PACMCGIT 1(1):7, DOI 10.1145/3203206.
- **WHAT WE TAKE (U2):** usable only for the *far field* (beyond the outermost node, deep-field shell), where content is emission-dominated and ordering is visually irrelevant. MBOIT's moments of absorbance are a credible cheap path for the far-field galaxy population if sorting there becomes a bottleneck. For dust-bearing shells, keep the sorted march: OIT weights are not physically consistent with Beer–Lambert ordering.

**Recommendation for U2:** sort-key layout `[shell id | node depth rank | local log depth]`. Rank non-overlapping node bounds per tile, then use a local log key normalised to each node's own `[d_min, d_max]`. This gives 0.14 % *of the node's depth extent*, not of the camera distance, and fixes the "whole galaxy in one bucket" failure in §0. It is the per-node analogue of Cesium's frusta.

---

## 3. Hierarchical LOD for Gaussian splats and large scenes

01 already covers Hierarchical 3DGS moment merges, Octree-GS level selection, and LODGE/Mip-Splatting anti-aliasing. Only the additions are below.

### 3.1 Kerbl et al. 2024 — Hierarchical 3DGS
ACM TOG 43(4), DOI 10.1145/3658160, arXiv:2406.12080. Saved.
- Beyond 01: it is chunk-based (independent chunks with a shared skybox, then a consolidated hierarchy) and selects a **cut by projected size** against a granularity τ. Interpolating parent and child at the cut avoids popping.
- **WHAT WE TAKE (LOD, U1):** chunk = SceneNode. Each node builds its own hierarchy in node-local f32, and the cut is computed per node with the node's frame-table transform. τ is the single global quality knob, in pixels.

### 3.2 Octree-GS (Ren et al. 2024), arXiv:2403.17898 — saved
- **WHAT WE TAKE (U3, LOD):** distance-driven level activation with fractional blending. The 01 note maps it onto the camera clipmap. Add here: anchors are activated by `l_max(d)`, which is our clipmap level-selection rule.

### 3.3 LODGE (Kulhanek et al. 2025), arXiv:2505.23158 — saved
- Per the abstract: an LOD representation for large scenes, with a depth-aware 3D smoothing filter, importance-based pruning per level, and *spatial chunks with opacity blending at chunk boundaries*. Intended for memory-constrained (mobile) devices.
- **WHAT WE TAKE (LOD, U5):** cross-fading by opacity blending at node and chunk seams is the model for switching galaxy LOD0 (tens of MGE splats) to the full galaxy hierarchy. The chunk set is chosen from the camera position, which is what our `expand()` does.

### 3.4 CityGaussian (Liu et al. 2024, arXiv:2404.01133) · VastGaussian (Lin et al. 2024, arXiv:2402.17427) · LetsGo (Cui et al. 2024, arXiv:2404.09748)
- CityGaussian (saved): divide-and-conquer training, then block-wise LOD by compressing each block to several detail levels, selected per block by distance. VastGaussian (saved): progressive spatial partitioning with seamless merging, for training. LetsGo: LiDAR-assisted garage-scale modelling with an LOD renderer (abstract-level only).
- **WHAT WE TAKE (LOD):** block-wise discrete LOD selection from CityGaussian is the *budget* layer above the continuous cut. Allot each node a splat budget proportional to its screen footprint, then take the τ-cut inside the budget. VastGaussian and LetsGo are about reconstruction (training) and add nothing for procedural content beyond partitioning precedent. They are listed so that later notes need not revisit them.

### 3.5 FLoD (Seo et al. 2024, arXiv:2408.12894) — saved
- Per the abstract: per-level scale constraints, plus *selective rendering* of image regions at different levels, to fit GPU memory budgets.
- **WHAT WE TAKE (LOD, WebGPU):** device-tiered presets keyed to `maxStorageBufferBindingSize` and the measured frame time (§6). Expose these as the renderer's quality tier, not as ad-hoc caps.

### 3.6 Virtualized 3D Gaussians (Yang et al. 2025, arXiv:2505.06523; SIGGRAPH Conf. '25, DOI 10.1145/3721238.3730602) — saved
- Per the abstract: Nanite-inspired *hierarchical Gaussian clusters* with dynamic selection of only the necessary clusters, for composed scenes.
- **WHAT WE TAKE (LOD, U5):** composed scenes are our case: many galaxies, each an instance of `GalaxySpec`. Cluster-level selection with per-cluster bounds and error makes GPU culling coarse enough for WebGPU (§6). Use one indirect dispatch over clusters, not over splats.

### 3.7 Karis, Stubbe, Wihlidal 2021 — Nanite (**SIGGRAPH Advances talk**)
advances.realtimerendering.com/s2021.
- The key idea for us: a *DAG of clusters with monotone error*, so that a parallel, independent per-cluster test `parentError > τ ∧ selfError ≤ τ` yields a crack-free cut without a tree walk. Clusters stream on demand.
- **WHAT WE TAKE (LOD):** store `(selfError, parentError)` in screen-independent units (world-space radius in node frame) per splat cluster. The cut becomes a single compute pass using the frame-table distance, which removes the CPU `lodWeightsCpu` traversal flagged in 01 §2 and 04 §2. Add the cross-fade band `[τ, τ(1+ε)]` from 01.

### 3.8 Streaming formats — Cesium 3D Tiles + KHR_gaussian_splatting (**blog/spec**)
Cesium blog, 27 Apr 2026, *3D Gaussian Splats with Hierarchical LOD Using 3D Tiles*. The glTF `KHR_gaussian_splatting` (+ `_compression_spz`) extension is a Khronos release candidate. 3D Tiles 2.0 is planned to carry splats.
- **WHAT WE TAKE (LOD):** for *authored* content such as the real Milky Way or catalogue galaxies, tileset-style HLOD with geometric error per tile is the interoperable format. Procedural nodes do not need it. Keep our export (04 §3) compatible.

---

## 4. Procedural universe generation

### 4.1 Counter-based RNG and GPU hashes — Salmon et al. 2011; Jarzynski & Olano 2020
- Salmon, Moraes, Dror, Shaw. *Parallel Random Numbers: As Easy as 1, 2, 3.* SC '11, DOI 10.1145/2063384.2063405. Philox and Threefry are keyed, counter-based and order-independent.
- Jarzynski & Olano. *Hash Functions for GPU Rendering.* JCGT 9(3):21–38, 2020. Saved. Quality and speed are on a Pareto frontier, and `pcg3d`/`pcg4d` are the multi-dimensional recommendations.
- **WHAT WE TAKE (U1, U4, U5):** `seed = hash(parentSeed, childKey, genVersion)` from the architecture should be **Philox-4x32 keyed by (parentSeed, genVersion)** with counter = (childKey, stream id, draw index). Then (i) any child can be generated without generating siblings; (ii) separate streams (positions, masses, metallicity) cannot alias; (iii) the CPU (TS, f64) and GPU (WGSL u32) give bit-identical draws, since Philox needs only 32×32→64 multiplies. In WGSL, synthesise these from 16-bit halves because there is no u64. Use `pcg3d` only for cosmetic GPU noise.

### 4.2 Elite Dangerous — Stellar Forge (Doc Ross, 80.lv, 5 Apr 2018; **interview**)
- Sectors form an **8-layer octree**. Every object carries a **packed 64-bit ID** (sector x, y, z, layer, system ID, body ID) shared by client and server. Generation is **top-down**: galaxy-scale *material and age distribution functions* (one of the few authored resources, which gives the arms and bulge) set each sector's material budget, a system's star comes from its material, and leftovers feed a protoplanetary-disc simulation. About 160 k real stars (Hipparcos/Gliese) are seeded in (per a separate Space.com interview with Braben).
- **WHAT WE TAKE (U4, U5):** (i) `SceneNode.key` should be a packed hierarchical integer (level + Morton/xyz), not a string. 64 bits does not cover group → cluster → galaxy → 15-level octree → system → body, so use `u32x4`. (ii) The parent's density field sets the child's **budget**, and the child spends it. This is the consistency rule in §4.4.

### 4.3 Groups and clusters — NFW, HOD, mass function, satellite radial profile (U5)
- NFW: Navarro, Frenk, White 1997, ApJ 490:493, arXiv:astro-ph/9611107 (saved). ρ ∝ 1/[(r/r_s)(1 + r/r_s)²]. The enclosed mass `M(<r) ∝ ln(1+x) − x/(1+x)` can be inverted numerically once into a table for radius sampling.
- HOD: Berlind & Weinberg 2002, ApJ 575:587, arXiv:astro-ph/0109001. Zheng et al. 2005, ApJ 633:791, arXiv:astro-ph/0408564 (saved). Centrals use `⟨N_cen⟩ = ½[1 + erf((log M − log M_min)/σ_logM)]`. Satellites are Poisson with mean `⟨N_cen⟩·((M − M_0)/M_1')^α`.
- Halo mass function: Tinker et al. 2008, ApJ 688:709, arXiv:0803.2706. Use it to draw halo masses per cosmological cell.
- Satellite radial distribution: Budzynski et al. 2012, MNRAS 423:104, arXiv:1201.5491 (saved). Satellites follow an NFW-like profile that is *less concentrated* than the dark matter. Take the concentration value from the paper; it is not reproduced here.
- **WHAT WE TAKE (U5):** a cluster or group node expands as: draw M from the HMF (for far-field cells) or read it from the spec, then the central galaxy (the brightest, at the potential minimum), then N_sat ~ Poisson(HOD), radii from a low-concentration NFW and isotropic directions, then `GalaxySpec` per satellite from an M*–M_h relation. Every draw uses a Philox counter indexed by satellite ordinal, so the k-th satellite is stable when parameters change slightly. `genVersion` bumps when they change materially.

### 4.4 Stellar populations in octree cells, consistent with the parent (U3, U4)
- IMF: Kroupa 2001, MNRAS 322:231, arXiv:astro-ph/0009005. Chabrier 2003, PASP 115:763, arXiv:astro-ph/0304382. Use 09 for SSP details.
- **Method (derived; no single citation):** cell *c* at level *l* has expected stellar mass `M_c = ∫_c ρ_*(x) dV` from the galaxy's analytic density (the same field the MGE/diffuse splats integrate).
  1. Draw resolved stars brightest-first, in the MS-LOD sense of §1.4. Draw `N_bright ~ Poisson(M_c · f(m > m_l))` with masses from the IMF tail above a level threshold `m_l`, which falls with depth. A star resolved at level *l* is never redrawn at deeper levels; children sample only `m < m_l`.
  2. Positions follow ρ_* restricted to the cell, by rejection sampling against the cell's max density.
  3. **Flux conservation:** the diffuse/unresolved splat for cell *c* carries `L_c − Σ L_resolved`, using the expectation (`E[L | m < m_l]`), not the realised remainder. This avoids negative remainders, keeps the parent's mean surface brightness, and gives the correct shot-noise statistics.
  4. Children's `M_c` sum exactly to the parent's, because the integral is additive. Positions are seeded per child, so opening a child never moves a star already drawn in its parent: those parent stars persist through all deeper levels.
- The result is the Elite "budget" rule (§4.2) plus the Gaia Sky brightness ordering (§1.4), with no popping beyond the fades in 01.

### 4.5 Cosmic web for the far field (beyond groups)
- Tassev, Zaldarriaga, Eisenstein 2013, *COLA*, JCAP 06:036, arXiv:1301.0322. A cheap N-body built on 2LPT.
- **WHAT WE TAKE (U5, far field):** offline, precompute one periodic COLA or 2LPT box (e.g. 256³ particles, about 500 Mpc/h), identify haloes, and store halo catalogues as a tiled lookup. At runtime, far-field cells sample haloes from the tile, *mirrored and rotated* by a Philox draw per tile to hide periodicity, then populate them via the HOD (§4.3). Zel'dovich-only or Voronoi web models are lighter fallbacks; I did not verify their citations, so they are not in the bib.

---

## 5. Volumes at scale, impostors, star photometry

### 5.1 Clipmaps — Tanner et al. 1998; Losasso & Hoppe 2004
- Tanner, Migdal, Jones, *The Clipmap: A Virtual Mipmap*, SIGGRAPH '98, 151–158, DOI 10.1145/280814.280855. Losasso & Hoppe, *Geometry Clipmaps*, ACM TOG 23(3):769–776, DOI 10.1145/1015706.1015799.
- Nested, camera-centred grids at a fixed texel count per level, with **toroidal (wrap-around) addressing**: only newly exposed slabs are refreshed as the camera moves. Losasso and Hoppe blend linearly across level transitions to hide seams.
- **WHAT WE TAKE (U3):** the N-level extinction clipmap should be `N` 3D textures (or one 3D array) of n³ texels at level spacing ×2, addressed toroidally. Each level is snapped to its own texel grid, and the transition region is about the outer 10 % of each level. Grid centres are computed **in the camera's node frame** and re-anchored when the camera re-parents (§1.1). Re-anchoring invalidates the clipmap, so it should be rare and hysteretic. Budget check: 6 levels × 128³ × rgba16float = 6 × 16 MiB = 96 MiB. Use r16float or r11g11b10 extinction (3 bands) to halve that.

### 5.2 Sparse voxel structures — Laine & Karras 2010; Crassin et al. 2009 (GigaVoxels); Museth 2013 (VDB)
DOIs 10.1145/1730804.1730814, 10.1145/1507149.1507152, 10.1145/2487228.2487235.
- **WHAT WE TAKE (U3):** for *authored* dense dust (molecular clouds near the camera), use a brick pool plus a page table in the GigaVoxels manner, fetched ray-guided. VDB's shallow wide tree (e.g. 32³ → 16³ → 8³) maps onto WGSL storage buffers better than a deep octree. Procedural dust should stay analytic + clipmap. Defer SVO until a second consumer appears (house rule).

### 5.3 Froxels — Wronski 2014; Hillaire 2015 (**SIGGRAPH Advances talks**)
- Camera-frustum voxel grid with exponential depth slices. In-scattering and extinction are accumulated front to back in a compute pass. Hillaire adds a cascaded extinction volume and physically based parameters.
- **WHAT WE TAKE (U2, U3):** froxels with *exponential* slices are the per-shell analogue of the clipmap for in-scatter (god rays, 07 §2.3). One froxel grid per shell, sliced logarithmically between `r_in` and `r_out`, removes the shell-extinction double count by construction (§2.3).

### 5.4 Impostors and billboard atlases for distant objects
- No peer-reviewed reference verified in this pass. Octahedral impostors (Brucks 2018, **blog**, URL not verified) and SpaceEngine's 4×4 galaxy/nebula sprite atlases (0.990 release notes, per secondary sources: **UNVERIFIED**) are the precedents.
- **WHAT WE TAKE (U5):** a galaxy below about 8 px can be *one* splat with integrated band fluxes, which is cheaper and more correct than an impostor. Between about 8 and 64 px, LOD0 (tens of MGE splats) already is the impostor. Octahedral impostors are worth it only for the Elite-style far-galaxy skyband (07 §1.2).

### 5.5 Point-source photometry — Spencer et al. 1995; Pogson scale
Spencer, Shirley, Zimmerman, Greenberg, *Physically-Based Glare Effects for Digital Images*, SIGGRAPH '95, 325–334, DOI 10.1145/218380.218466.
- **WHAT WE TAKE (U4, observe):** a star is a delta source. Its band flux `F = F_0 · 10^(−0.4 m)` (with extinction applied) is deposited as a **unit-integral PSF** of at least about 1.2 px FWHM, evaluated analytically per pixel. The Moffat path in 03 §1.3 does this. Never scale size by magnitude, which is Gaia Sky's admitted non-physical pseudo-size. A bright star's *apparent* size comes only from PSF wings and glare (11; Spencer). This makes sub-pixel motion alias-free and keeps summed flux exactly equal to the catalogue, which is what the JEPA-facing renders need. HDR accumulation is linear f32 (or f16 with care, since 16-bit range is too small for m = −1.5 to 25 in one buffer). Exposure happens in `observe/`.

---

## 6. WebGPU constraints (browser implementation)

Sources: W3C *WebGPU* CRD 16 Nov 2026 (`w3.org/TR/webgpu`), defaults read from the spec's limits table. Chrome *New in WebGPU 120* and *134* (**blogs**).

| Constraint | Default (spec) | Implication |
|---|---|---|
| `maxStorageBufferBindingSize` | 128 MiB (134 217 728) | At 64 B/splat that is 2.1 M splats per binding. Request the adapter's limit; Apple and desktop adapters usually expose more (value per adapter, check at runtime). Otherwise shard the pool across bindings. |
| `maxBufferSize` | 256 MiB | Caps any single splat pool or tile-entry buffer. |
| `maxStorageBuffersPerShaderStage` | 8 | Frame table, splats, cluster table, tile entries, counters, clipmap metadata… a tight fit. Pack the frame table and cluster table into one buffer. |
| `maxBindGroups` | 4 | Split per-frame / per-shell / per-pass bindings. |
| `maxComputeWorkgroupStorageSize` | 16 384 B | Matches the 16 KiB `sh_entries` design in 04. No room to double it. |
| `maxComputeInvocationsPerWorkgroup` | 256 | 16×16 tiles are at the limit. |
| `maxComputeWorkgroupsPerDimension` | 65 535 | Use 2D dispatch for > 16.7 M items. |
| f64 / 64-bit atomics | none in core WGSL | Sort keys stay ≤ 32 bits per word (two-word keys mean a 2-pass radix sort). No `atomicMax` on u64 for depth+id packing. |
| Multi-draw indirect | not in core | One `dispatchWorkgroupsIndirect` / `drawIndirect` per shell or pass. The cluster-level culling in §3.6–3.7 is what keeps the call count low. `indirect-first-instance` is an optional feature. |
| Timestamp queries | `timestamp-query` feature; Chrome **quantises to 100 µs** unless `chrome://flags/#enable-webgpu-developer-features` is set | Per-pass profiling of sub-ms passes (04 §2) needs the dev flag. Production telemetry must aggregate over frames. |
| Subgroups | shipped in Chrome 134 (`subgroups` feature) | Use for prefix sums and ballot-based compaction in the cull pass. Must keep a fallback path: subgroup size varies (Apple 32), and Firefox/Safari support must be checked at run time. |

- GPU radix sort precedent: Onesweep (Adinets & Merrill 2022, arXiv:2206.01784) needs forward-progress guarantees that WebGPU does not provide. Prefer reduce-then-scan radix sort or our per-tile sort (04).
- **WHAT WE TAKE (all U-steps):** GPU-driven pipeline per shell: frame-table upload → cluster cull and LOD cut (compute, §3.7) → compaction (subgroup prefix) → per-tile binning → tile sort → raster → shell composite. CPU per frame: LCA walk (§1.1) plus `expand()` in the worker. Upload size is O(active frames + newly expanded nodes), never O(splats).

---

## 7. Recommended approach (≤300 words)

**U1.** Keep the frame table, but make each entry `{R, camLocal_hi, camLocal_lo}` (RTE, §1.3), not a bare `mat3x4`. On the CPU, build entries by an LCA walk from the camera's attached node (Dynamic Scene Graph, §1.1). Never form root-absolute f64. Keys are packed `u32x4` hierarchical integers. Seeds come from Philox counters (§4.1).

**U2.** Use a sort key `[shell | node rank | node-local log depth]`. Size shells by budget, not precision. Split straddling splats at `t = r_b` with the erf chord factors; start per-shell extinction at `r_in` (fixes the double count, §2.3). Test: shells on/off give the same image.

**U3.** Toroidal camera-centred 3D clipmaps in the camera's node frame, re-anchored with hysteresis (§5.1); log-sliced froxels per shell for in-scatter.

**U4.** A star system is its own frame (f32 ulp 0.014 AU at 1 pc). Stars come from brightest-first budgeted cell sampling, with the unresolved remainder carried as the expectation (§4.4). Point sources are unit-integral PSFs; size never scales with magnitude (§5.5).

**U5.** Expand groups and clusters with HMF → HOD → low-concentration NFW satellites (§4.3). Above that, use a pre-baked COLA halo tile, mirrored per tile (§4.5). Galaxies below 8 px are single integrated splats.

**LOD.** Nanite-style per-cluster `(selfError, parentError)` cut in compute (§3.7), 01's cross-fades, per-node footprint budgets (§3.3–3.4).

**Risks in the current plan.**
1. A bare camera-relative `mat3x4` jitters by about 1 px when the camera is deep inside a large node (§0). RTE fixes this.
2. A single log key cannot order a distant galaxy internally (§0). Node-rank partitioning fixes this.
3. Camera re-parenting invalidates clipmaps and can pop for one frame; needs hysteresis and cross-fade.
4. The 128 MiB binding default binds before compute does.
5. 100 µs timestamp quantisation hides sub-ms regressions.
6. SpaceEngine "per-cell seeding" is unattested; our scheme must stand on its own tests.
