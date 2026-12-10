# Realism loop state
Last updated: 2026-12-10 | Iteration: 7 | Last milestone: none

## Setup checklist (do these before any tuning, in order)
- [x] Research notes (one file per topic under docs/realism_research/)
- [x] Reference library + manifest (DEV / HOLDOUT splits per category)
- [x] Mode B forward model (per-survey PSF, pixel scale, noise, sky,
      stretch, format)
- [x] Scale checkpoint camera paths S1–S6 (frozen once written)
- [x] Quantitative metric suite
- [x] Automated physics test suite
- [x] Performance suite + baseline at S1–S6
- [ ] Blind judge harness (frozen prompt, metadata stripping, 2AFC)
- [ ] Approximations register (docs/realism_approximations.md)

## Baselines
- **Upfront `1920×1080` Per-Pass Frame Budgets (`60 FPS` = `≤ 16.67 ms` total; `30 FPS` hard floor = `≤ 33.33 ms`):**
  - `CPU (Hierarchy + Starfield + Uniforms)`: `≤ 2.50 ms`
  - `GPU Splats / Cull / Sort` (`lod_spawn + clear + cull_count + prefix + scatter + bitonic_sort`): `≤ 3.50 ms`
  - `GPU Raster` (`tile_radiative_raster + spike_mask`): `≤ 5.50 ms`
  - `GPU Volumetrics / Dust` (`ext_splat + ext_resolve + godray_march + godray_bilateral`): `≤ 2.70 ms`
  - `GPU Compose / Sky` (`sky_and_lensing` fragment pass): `≤ 2.47 ms`
  - `S6` Anti-Popping Continuity Budgets: `maxPopSpikeRatio ≤ 2.75`, `p95PopSpikeRatio ≤ 1.85`, `p95SecondDiffFluxRatio ≤ 0.12`.
- **Baseline `1920×1080` Performance (`Grand-Design Sc (M51 / NGC 628)`, `desktop_96k`, Apple Silicon Metal-3 WebGPU `timestamp-query`, measured while main-worktree MPS SSL training is active):**
  - `0/6` checkpoints meet the `16.67 ms` (60 FPS) or `33.33 ms` (30 FPS) floor at baseline (`p50 = 37.99 ms` at `S1` up to `1320.81 ms` at `S4`; see `## Performance` table below and cached report `datasets/splat_realism_bench/perf_baseline_s1_s6.json`).
  - Hardware profiler attribution pinpoints three dominant baseline bottlenecks:
    1. `GPU Raster` (`20.97 ms` at `S1` → `1286.85 ms` at `S4`, 85–97% of GPU frame time): per-pixel 24-light search + two 4-tap 3D `t_ext3d` shadow marches + 3-point `t_turb3d` quadrature inside `tile-radiative-raster.wgsl` across up to `2,048` splats/tile (`8,160` tiles at 1080p).
    2. `CPU Hierarchy` (`47.00–66.55 ms` at `S2–S5` vs `0.60 ms` at `S1`, 99.3% of CPU time): per-frame JS traversal of `64k–69k` active splats in `FourArySplatHierarchy.update()`.
    3. `GPU Compose + God-Rays` (`composeSkyMs = 6.04–11.56 ms`, `godRayMarchMs = 2.06–7.39 ms`): full-1080p multi-shell 3D deep-field voxel evaluation + half-res volumetric ray march.
  - `S6` 90-frame `S1 ↔ S5` continuity baseline: `maxPopSpikeRatio = 3.0854` (`> 2.75` budget), `p95PopSpikeRatio = 1.3103`, `p95SecondDiffFluxRatio = 0.69853`.
- **Baseline Automated Physics & 3D MCRT Suite (`6/7` checks `correct`, `1/7` baseline defect queued for Phase 4):**
  - `arm_offsets`: `correct` (`dust = -0.0432 rad < HII = 0.0000 rad < post_shock = +0.1322 rad`).
  - `disc_scale_heights`: `correct` (`dust = 0.0322 h_R, HII = 0.0319 h_R < young = 0.0758 h_R < old = 0.2037 h_R`).
  - `energy_balance`: `correct` (generator absorbed = emitted IR = `25,634.6 [10^6 L_sun]` vs 3D Peel-Off MCRT absorbed = `30,443.1 [10^6 L_sun]`, `0.0747 dex` difference).
  - `inclination_series_and_skirt_mcrt`: `correct` ($A_g(18^\circ, 60^\circ, 88^\circ) = (0.536, 0.718, 1.025)\,\text{mag}$, $\Delta(g-i)_{88-18} = +0.089\,\text{mag}$, monotonic NUV→F200W edge-on attenuation, Sb near/far minor-axis dust asymmetry verified).
  - `halpha_ionising_consistency`: `correct` ($R^2 = 0.99969$, zero H$\alpha$ excess for $\ge 1\,\text{Gyr}$ populations).
  - `scaling_relations`: `correct` ($(g-r) = 0.229 < 0.339 < 0.794$, $\nabla\log Z = -0.1634\,\text{dex}/h_R$).
  - `lod_and_module_conservation`: `LOD L0→L2` conserved to `99.394%`, `no_star_clusters = 0.93%`, `no_camera_stars = 1.27%`, `no_fractal_dust = 0.00%`, **fail** on `no_hii = 3.23%` (`> 1.5%` tolerance).
- **Initial DEV Quantitative Metrics Baseline:** _To be populated in Iteration 9 alongside `docs/realism_approximations.md` before Phase 4 tuning begins._

## Scorecard
| Feature / Category | Survey | Mode | Visual Severity (1–5) | Physics Verdict | Key Metrics Status | Fool Rate | 2AFC Acc | Real-vs-Fake CNN Acc | Current Threshold / Tier | Trend |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Spiral arms | SDSS / DECaLS / HST / JWST | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Bars, ansae, rings | SDSS / DECaLS / HST / JWST | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Bulges and ellipticals | SDSS / DECaLS / HST / JWST | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Dust lanes & volumetric dust (edge-on / inclined / face-on) | SDSS / DECaLS / HST / JWST | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Gas and nebulae (HII, DIG, HI) | HST / JWST / GALEX | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Star-forming regions | HST / JWST / GALEX / SDSS | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Foreground stars (PSF, halos, spikes, bleed) | SDSS / DECaLS / HST / JWST | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Other artefacts & background field | SDSS / DECaLS / HST / JWST | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Multi-band appearance (UV / Opt / NIR / MIR) | GALEX / SDSS / DECaLS / HST / JWST / Euclid | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Mergers / interactions | SDSS / DECaLS / HST | A & B | — | — | — | — | — | — | Reported separately (start Tier 1) | — |
| Shells and streams | DECaLS LSB / SDSS / Euclid | A & B | — | — | — | — | — | — | Reported separately (start Tier 1) | — |
| Strong lensing | SLACS / DECaLS / HST / Euclid | A & B | — | — | — | — | — | — | Reported separately (start Tier 1) | — |
| Interior views (S5) | Milky Way panoramas / 2MASS / Planck / HST nebulae | A | — | — | — | — | — | — | Visual + Physics review | — |

## Performance
Target: 60 FPS (`≤ 16.67 ms`) at `1920×1080` on Apple Silicon MacBook Chrome/WebGPU across all scale checkpoints `S1–S6` (hard floor: never `< 30 FPS` / `> 33.33 ms`). Upfront per-pass budgets: `CPU ≤ 2.50 ms`, `Splats/Cull/Sort ≤ 3.50 ms`, `Raster ≤ 5.50 ms`, `Volumetrics/Dust ≤ 2.70 ms`, `Compose ≤ 2.47 ms`.

| Checkpoint | Resolution | p50 Frame (ms) | p95 Frame (ms) | p99 Frame (ms) | CPU (ms) | GPU Splats/Cull/Sort (ms) | GPU Raster (ms) | GPU Volumetrics/Dust (ms) | GPU Compose (ms) | Budget Met (y/n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 Distant | 1920×1080 | 37.993 | 55.922 | 58.696 | 0.800 | 1.438 | 20.967 | 4.037 | 11.560 | n |
| S2 Galaxy-filling | 1920×1080 | 213.812 | 330.159 | 338.478 | 47.250 | 5.371 | 189.394 | 8.690 | 7.714 | n |
| S3 Arm-scale | 1920×1080 | 844.344 | 1127.030 | 1155.812 | 66.800 | 17.067 | 810.767 | 10.632 | 6.230 | n |
| S4 Complex-scale | 1920×1080 | 1320.808 | 1637.422 | 1687.748 | 62.850 | 23.903 | 1286.846 | 8.964 | 6.044 | n |
| S5 Interior | 1920×1080 | 416.371 | 807.344 | 856.932 | 56.850 | 25.007 | 375.479 | 10.470 | 10.465 | n |
| S6 Fly-through (S1↔S5) | 1920×1080 | 56.804 | 770.472 | 840.039 | 42.950 | 5.879 | 27.221 | 6.075 | 10.563 | n (pop max 3.09) |

## Top open issues
_Preliminary theoretical/codebase candidates + measured baseline defects (to address systematically in Phase 4 once Setup items 8–9 complete):_
1. **[Perf — Severity 5] `tile-radiative-raster.wgsl` per-pixel 3D light/shadow march (`perf_baseline_s1_s6.json`):** `GPU Raster` consumes `20.97 ms` (`S1`) up to `1286.85 ms` (`S4`) because every pixel in every tile searches 24 lights, marches two 4-tap 3D `t_ext3d` shadow rays, and evaluates 3-point `t_turb3d` quadrature for every hit volumetric splat (`MAX_PRIMS_PER_TILE = 2,048`), compounded by grazing/interior splats (`k_cone ≤ 0.15`) flooding all `8,160` 1080p tiles. Precomputing per-splat 3D irradiance & shadow $\tau$ once per splat in `tile-cull-count.wgsl` + bounding screen-space overdraw is the #1 Phase 4 perf target.
2. **[Perf — Severity 5] `FourArySplatHierarchy.update()` JS CPU traversal (`47.0–66.8 ms` at `S2–S5`):** `99.3%` of CPU frame time is spent re-traversing `64k–69k` active splats on the CPU every frame (`hierarchyMs`). Moving LOD weight evaluation off-CPU or caching camera-pose brick traversal is required to meet the `≤ 2.50 ms` CPU budget.
3. **[Perf — Severity 4] Full-1080p `sky-and-lensing.wgsl` (`6.0–11.6 ms`) + `volumetric-godrays.wgsl` (`2.1–7.4 ms`) & `S6` continuity spike (`maxPopSpikeRatio = 3.085`):** Procedural 3D deep-field voxel evaluation exceeds the `2.47 ms` compose budget by `2.5–4.7×`.
4. **[Physics/Visual — Severity 5] Volumetric high-$\tau$ step integration (`06_realtime_volumetrics.md`):** Linear $\Delta\tau_\lambda$ in-scattering factor instead of Hillaire (2015) closed-form $(1 - e^{-\Delta\tau_\lambda})$ over-brightens high-$k_{\text{ext}}$ UV dust lanes near the $2175\,\text{\AA}$ bump.
5. **[Physics/Visual — Severity 5] UV presentation palette & foreground/background Wien suppression (`09_stellar_populations_and_dust_templates.md`):** `galex_uv` display mapping (`R = NUV`, `Q = 8.8`) and fixed-band foreground star / background elliptical colours leak warm tan/yellow hues into UV views where old bulges and cool K/M field dwarfs drop by $10^{-3}\text{--}10^{-6}$, while deep-field background spirals are `~3×` too large and cartoon-resolved.
6. **[Visual/Physics — Severity 4] Multi-phase DIG + Jeans clumping/gaps + distance/PSF-aware point-star merging & tidal-tail covariance stretching (`08_ism_physics_and_galaxy_dynamics.md`):** Spiral arms need thicker diffuse ionised gas (DIG) + fractal clumping/spurs, discrete point stars must merge smoothly into unresolved complexes at $D_L = 100\,\text{Mpc}$ / coarse PSF, and KDK merger tracers need strain-aligned anisotropic covariance.
7. **[Physics — Severity 3] H II module-toggle stellar luminosity drift (`physics_validator.py` baseline check):** Toggling `enableHiiNebulae: false` currently drifts total unattenuated stellar $r$-band luminosity by `3.23%` (`> 1.5%` target) because `emitHiiNebulaeSubsystem` normalises `wMaxSum` over `nMaxPool` while emitting `nActive <= nMaxPool` splats (`sfActivity < 1.0`).

## Judge tells
| Tell | First Seen | Frequency | Status | Fixed in Iteration |
| --- | --- | --- | --- | --- |
| _None yet (feedback judge begins after setup completion)_ | — | — | — | — |

## Next target
Complete Setup checklist item 8: **Blind judge harness (frozen prompt, metadata stripping, 2AFC)** — build `tools/realism_loop/blind_judge_harness.py` + `tests/test_realism_blind_judge.py` freezing the verbatim single-image scoring prompt, 2AFC prompt, and fast-iteration `DEV` feedback-judge prompt from `docs/realism_goal.md`, enforcing identical processing (`['IHDR', 'IDAT', 'IEND']` metadata-stripped PNGs, cryptographically random hex filenames, external blind answer keys), binomial 95% confidence intervals (fool rate, real-image pass rate, 2AFC accuracy, survey ID accuracy), and multi-model context-free agent rotation.

## Decisions
_Decisions made autonomously during unattended operation (newest first):_
- **2026-12-10 (Iter 7 — Apple Silicon Metal-3 TBDR render-pass timestamp deconvolution & double-buffered 1080p pacing):** On Apple Silicon Metal-3 TBDR, `GPURenderPassTimestampWrites.beginningOfPassWriteIndex` fires during the 3-vertex tiler stage (overlapping earlier compute dispatches) while `fs_main` starts after the implicit `fg_emission`/`fg_trans` compute barrier; clamped render-pass effective start to `max(begin_render, max_compute_end)` so `gpuSplatsCullSortMs + gpuRasterMs + gpuVolumetricsMs + gpuComposeMs` matches `gpuSpanMs` to `< 0.05 ms`. Used an offscreen swapchain-format target with per-frame warm-up completion and double-buffered `onSubmittedWorkDone()` pacing so macOS headless 60 Hz RAF timers neither clamp FPS nor trigger Metal's 5-second command-queue watchdog on `1.5 s` baseline `S4` frames.
- **2026-12-10 (Iter 6 — Clean-room 3D Peel-Off MCRT validator & live TypeScript splat bridge):** Implemented a SKIRT-9-style 3D Peel-Off Monte Carlo Radiative Transfer reference (`tools/realism_loop/mcrt_reference.py`: $80\times 80\times 48$ 3D extinction grid, forced first scattering + Henyey–Greenstein peel-off + 4$\pi$ bolometric absorption integral) coupled directly to the live TypeScript procedural generator via `vite-node` (`export_splat_scene_cli.ts`). Recorded baseline `no_hii = 3.23%` stellar budget drift without prematurely tuning engine code during setup.
- **2026-12-10 (Iter 5 — Official Walmsley et al. Zoobot ResNet-18 CPU astronomy encoder + disjoint GZ2 vote head):** Loaded the official `mwalmsley/zoobot-encoder-resnet18` weights (`120/120` keys exact match, `512`-D output) directly into CPU `torchvision.models.resnet18` without mutating `.venv` or touching MPS, and fitted a frozen ridge-logit 13-vote GZ2 head on 900 real `probe_v2` galaxies strictly $>300''$ disjoint from all 2,524 benchmark cutouts. Froze upfront distributional pass criteria (`W_1 / IQR_real <= 1.50` + render median inside padded `[5th, 95th]` real range with 1,000-draw bootstrap 95% CIs).
- **2026-12-10 (Iter 4 — Frozen S1–S6 camera specification & C2 quintic S6 fly-through):** Defined 17 fixed 1080p poses across `S1` (3 distant views), `S2` (4 inclination survey views `22°..88.5°`), `S3` (arm, bar ansa, inner ring), `S4` (H II complex, concave dust filament, nuclear dust spiral), and `S5` (Solar-radius $r \approx 1.88\,h_R, z = +0.018\,h_R$ views toward Galactic centre, along spiral arm tangent, out of Galactic plane toward pole, and inside an arm H II/pillar complex), plus a 90-frame $C^2$-continuous quintic `S1 ↔ S5` fly-through (`S6`), locked under `checkpoints_sha256: 3df7b051fb5649b1b356936fc6136b1da1ec37cd87ebad756ac02f2e18bd6aa2`.
- **2026-12-10 (Iter 3 — Unified raw PNG chunk writer & exact discrete lag-1 noise kernel):** Wrote a deterministic pure-Python `IHDR+IDAT+IEND` PNG encoder (`encode_clean_rgb_png_bytes`) and shared `survey_cutout_to_rgb_u8` Lupton (2004) `asinh` mapper used identically on real survey cutouts and Mode B renders so zero library/EXIF/chunk fingerprints differ; solved the exact 1D discrete Gaussian convolution sum via bisection in `generate_correlated_sky_noise` so generated coadd sky noise matches empirical `DEV` `sky_mad` and `lag1_r` (`0.017` SDSS, `0.387` GALEX, `0.553` DECaLS, `0.580` HSC).
- **2026-12-10 (Iter 3 — Track baseline S0 v5 WebGPU engine alongside Mode B post-process):** Committed the working S0 v5 WebGPU engine + Band Registry additions + `presentMode = 2` offscreen `rgba32float` linear Mode A scene readback + UI `"Render Mode (A/B)"` (`Mode A: Native Super-Resolved` default vs `Mode B: View as SDSS/DECaLS/HST/JWST/Euclid/Roman/GALEX`) so every subsequent tuning iteration in the loop has a clean, self-contained git revert anchor.
- **2026-12-10 (Iter 2 — ESA Gaia DR3 TAP over CDS VizieR TAP):** `tapvizier.cds.unistra.fr` timed out on TCP connect; switched bright-star queries to the official ESA Gaia Archive TAP (`https://gea.esac.esa.int/tap-server/tap/sync`), retrieving 180 real Gaia DR3 bright stars ($7.2 \le G \le 14.2$) with exact `source_id`, `phot_g_mean_mag`, and `bp_rp` in `<1 s`.
- **2026-12-10 (Iter 2 — Cross-band physical-object sky isolation & wide-FOV Galactic longitude partitioning):** Enforced a global `CoordinateRegistry` across all 15 categories so co-registered multi-band cutouts (SDSS, DECaLS, GALEX, 2MASS, unWISE) of the same galaxy share the identical `DEV` or `HOLDOUT` split, guaranteeing $>120''$ angular separation (measured minimum `171.09"`) between `DEV` and `HOLDOUT` physical objects; partitioned wide-FOV (`10°–12°`) `S5` Milky Way panels into strictly disjoint Galactic longitude sectors (`DEV`: $l \in \{30^\circ, 50^\circ, 210^\circ, 235^\circ\}$ vs `HOLDOUT`: $\ge 25^\circ$ away).
- **2026-12-10 (Iter 2 — Pre-built ≥50-image HOLDOUT rotation slices):** Partitioned `HOLDOUT` cutouts into balanced disjoint slices (`holdout_slice ∈ {0, 1, 2}` for 11 categories with `150–174` `HOLDOUT` cutouts; `{0, 1}` for `multiband_decals` `71/71`, `multiband_galex_uv` `61/61`, `s5_interior_mw` `53/52`; `{0}` with `86` cutouts for `mode_a_hst_jwst`) so every single slice across all 15 categories has $\ge 50$ calibrated images ready for 3-milestone slice rotation, locked by `HOLDOUT SHA-256: 2c3224f29af7a01c5016132e1cf8867514469818647f8f9c52361e7ade73285f`.

## Blockers
| Blocker | First Seen | Retry Count | Status |
| --- | --- | --- | --- |
| _None_ | — | 0 | — |

## Iteration log
- **Iteration 7 (2026-12-10):** Completed Setup checklist item 7 (**Performance suite + baseline at S1–S6**). Defined upfront `1920×1080` per-pass 60 FPS budgets (`CPU ≤ 2.50 ms`, `Splats/Cull/Sort ≤ 3.50 ms`, `Raster ≤ 5.50 ms`, `Volumetrics ≤ 2.70 ms`, `Compose ≤ 2.47 ms`; `16.67 ms` total, `33.33 ms` hard floor); instrumented WebGPU `timestamp-query` across all 17 compute/render pass slots + CPU stage profiler + `benchmarkCameraSequence` in `web/src/photometric/renderer.ts` & `web/src/main.ts`; built `tools/realism_loop/perf_benchmark.mjs` and `tests/test_realism_perf_suite.py` (`1/1` pytest passed, `16/16` Vitest passed, `13/13` WGSL valid); and recorded the Apple Silicon Metal-3 `1920×1080` baseline across `S1–S6` (`p50 = 37.99 ms` at `S1` → `1320.81 ms` at `S4`, pinpointing `tile-radiative-raster.wgsl` per-pixel shadow/light evaluation and `FourArySplatHierarchy.update()` JS traversal as the primary Phase 4 optimisation targets).
- **Iteration 6 (2026-12-10):** Completed Setup checklist item 6 (**Automated physics test suite**). Built `tools/realism_loop/export_splat_scene_cli.ts`, `tools/realism_loop/mcrt_reference.py` (clean-room SKIRT-9-equivalent 3D peel-off MCRT validator with forced first scattering, Draine 2003 $\omega(\lambda), g(\lambda)$, and 3D bolometric absorption), `tools/realism_loop/physics_validator.py`, and `tests/test_realism_physics_suite.py` (`6/6` pytest passed). Baseline physics results: `6/7` checks already `correct` (`arm_offsets` `-0.043 < 0.000 < +0.132 rad`; `disc_scale_heights` `0.032 < 0.076 < 0.204 h_R`; `energy_balance` `0.075 dex` vs 3D MCRT; `inclination_series` `A_g = 0.54, 0.72, 1.03 mag`, `Delta(g-i) = +0.089 mag`, monotonic `NUV..F200W` edge-on attenuation; `halpha` $R^2 = 0.9997$; `scaling_relations` `(g-r) = 0.23 < 0.34 < 0.79`, $\nabla\log Z = -0.163\,\text{dex}/h_R$; `LOD L0->L2` `99.39%` conserved), while catching one baseline defect (`no_hii = 3.23%` stellar budget drift) queued for Phase 4 tuning.
- **Iteration 5 (2026-12-10):** Completed Setup checklist item 5 (**Quantitative metric suite**). Built CPU-only `tools/realism_loop/quantitative_metrics.py` and `tests/test_realism_quantitative_metrics.py` (`5/5` pytest passed): sub-pixel-minimised `statmorph` morphology (`Gini`, `M20`, `C`, `A`, `S`, `R_50`, 1D `Sérsic n`, 12-bin radial SB profile), aperture colours & radial colour gradients, 2D Fourier power spectrum slopes + sky MAD + lag-1 autocorrelation, bright-star spike length/halo slope/CCD bleed metrics, official pretrained `mwalmsley/zoobot-encoder-resnet18` 512-D FID + RBF-MMD + 900-galaxy disjoint GZ2 vote-fraction head, `DEV`-trained D4-invariant Real-vs-Fake ConvNet with 1,000-draw bootstrap 95% CIs, and Mode A 4× downsampling flux/colour conservation & clump detail metrics.
- **Iteration 4 (2026-12-10):** Completed Setup checklist item 4 (**Scale checkpoint camera paths S1–S6**). Built `tools/realism_loop/checkpoints.py`, froze `configs/realism_checkpoints_s1_s6.json` (`checkpoints_sha256: 3df7b051fb5649b1b356936fc6136b1da1ec37cd87ebad756ac02f2e18bd6aa2`), and verified unit `SO(3)` quaternions, `1920×1080` target framing across `S1..S5`, and bounded continuous step sizes across the 90-frame `S6` `S1 ↔ S5` fly-through in `tests/test_realism_checkpoints.py` (`2/2` pytest passed).
- **Iteration 3 (2026-12-10):** Completed Setup checklist item 3 (**Mode B forward model**). Extended `configs/bands/registry.yaml` (`decals.{g,r,z}`, `hsc.{g,r,i}`, `hst.{f336w,f475w}`, `twomass.{j,h,k}`, `wise.{w1,w2}`); built `tools/realism_loop/forward_model.py` (oversampled 2D Band Registry PSFs with 4-vane/6-vane/JWST-6+2 spider spikes, flux-conserving WCS pixel-scale resampling, AB zero-point conversion, empirical correlated coadd/drizzle sky noise, CCD saturation/bleed trails, and shared Lupton `asinh` + pure `IHDR+IDAT+IEND` PNG encoder); added offscreen `rgba32float` Mode A linear scene readback (`presentMode = 2`), headless Apple Silicon WebGPU batch client (`tools/realism_loop/webgpu_batch_render.mjs`), and live UI `"Render Mode (A/B)"` post-process selector (`Mode A` default). Verified `13/13` WGSL shaders, `16/16` Vitest unit tests, `10/10` Band Registry + Mode B pytest tests, and end-to-end WebGPU Mode A $\to$ Mode B SDSS readback.
- **Iteration 2 (2026-12-10):** Completed Setup checklist item 2 (**Reference library + manifest**). Built `tools/realism_loop/build_reference_library.py`, `configs/realism_reference_summary.json`, and `tests/test_realism_reference_library.py` (`2/2` pytest passed), caching **2,524 calibrated `float32` cutouts** locally in gitignored `datasets/splat_realism_bench/` across **15 categories** (`spirals`, `flocculent`, `barred`, `ringed`, `edge_on` incl. multi-band NGC 891/4565/5907/M104, `ellipticals`, `irregulars`, `mergers` incl. GZ2/Darg + Arp, `shells_streams` incl. MATLAS LSB, `lenses` incl. SLACS/SuGOHI/DESI/Euclid, `bright_stars` incl. ESA Gaia DR3 $G=7.2\text{--}14.2$, `multiband_decals` incl. DECaLS DR10/HSC DR2/Euclid Q1 & ERO, `multiband_galex_uv`, `mode_a_hst_jwst` incl. PHANGS-HST/JWST NIRCam+MIRI & M31 PHAT, and `s5_interior_mw` incl. Gaia DR3 flux, Planck HFI dust, HI4PI+CO+H$\alpha$, 2MASS plane, and HST/2MASS Orion/Carina/Eagle/NGC 3603/30 Dor nebulae). Verified `171.09"` minimum `DEV`–`HOLDOUT` separation (`>120"`), $\ge 50$ images in every `HOLDOUT` rotation slice across all 15 categories, and locked `HOLDOUT SHA-256: 2c3224f29af7a01c5016132e1cf8867514469818647f8f9c52361e7ade73285f`.
- **Iteration 1 (2026-12-10):** Completed Phase 1 Research notes (Setup checklist item 1), authoring 9 per-topic literature and open-source codebase surveys under `docs/realism_research/` (`01_splat_lod_and_hierarchy.md` through `09_stellar_populations_and_dust_templates.md`) with verified licences, reusable equations/techniques, adoption rationale, and concrete Phase 4 hypotheses. No engine code modified.
- **Iteration 0 (2026-12-10):** Initialised frozen goal specification (`docs/realism_goal.md`), working-memory state file (`docs/realism_state.md`), empty research directory (`docs/realism_research/`), and approximations register header (`docs/realism_approximations.md`). No engine code modified.

## Milestone log
_No milestones evaluated yet._
