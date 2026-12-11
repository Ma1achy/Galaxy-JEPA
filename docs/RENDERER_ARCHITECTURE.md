# Galaxy Splat — target architecture

Fable 5.2 design pass, 2026-12-11, against `a65d0df`. Paths are relative to `web/src/photometric` (`P/`) and `web/src/shaders/photometric` (`W/`) unless rooted.
Status: **proposed, awaiting owner sign-off**. Physics claims in code comments were not verified.

## Shape

Three state objects never regenerate each other:

- **Scene**
- **Camera**
- **Instrument**

Four layers, with one-way dependencies:

- `universe/`: CPU, f64, pure functions of the seed.
- `gpu/`: a pass graph over splats, volumes and point sources. It knows nothing about galaxies.
- `observe/`: ordered stages over linear images. It knows nothing about splats.
- `app/` and `headless/`: thin clients of a single `RendererSession`.

Two contracts carry the load:

- **Stage-0 scene radiance** (`gpu` → `observe`).
- **Canonical coordinates + deformation**, inside the galaxy model.

## (a) Universe and scene

### Nodes

```
SceneNode {
  key,
  seed = hash(parentSeed, childKey, genVersion),
  kind: cluster | group | galaxy | region | starSystem,
  frame: { originInParent: f64[3], rot },
  bounds,
  source: SplatSource,
}
```

`expand()` is pure, LRU-cached, and runs in `P/lod-worker.ts`.

### Precision

The f32 ulp at 4.5 h_R is about 340 AU, and stored positions are already quantised, so a camera-relative view matrix alone cannot fix it. Instead:

- Splat positions are f32, local to their node frame.
- Frame origins are f64 on the CPU.
- Each frame, the CPU uploads a frame table (one camera-relative mat3x4 per active frame).
- Each splat carries a frame id.

### Depth range

A 13-bit tile depth key cannot span AU to Mpc. Use camera-centred scale shells (about <1 pc, <1 kpc, <100 kpc, and beyond). Each shell has its own binning and log-depth key, and shells are composited far to near using the existing emission/transmittance pair (`W/tile-radiative-raster.wgsl:613`).

**Open:** emitters also take eye-to-splat extinction from the volume (`W/tile-cull-count.wgsl:55`), so shell compositing must not double-count nearer-shell dust.

### Bounds and volumes

- Bounds come from the node. The hard-coded ±4.5 at `P/lod-cache.ts:111` goes.
- The dual extinction cascade becomes an N-level camera-centred clipmap.

### Groups, far galaxies and stars

- A group node places galaxy nodes.
- A far galaxy is the same `GalaxySpec` at LOD0 (tens of MGE splats), promoted by projected size.
- The 2D deep-field shell remains only as the far field beyond the outermost node.
- A star system is a real leaf node (limb-darkened sphere impostor). The 9-splat `subjectMode:'star'` becomes a test fixture.

## (b) One galaxy model; mergers as a deformation

### Components and emitters

`GalaxySpec { seed, frame, components[] }`. The components are:

- bulge
- thin disc
- thick disc
- bar
- arms
- ring
- stellar halo
- dust
- gas (HI/H2/hot)
- HII
- clusters
- AGN/jet

Each component has density and population fields over canonical coordinates u = (R/h_R, φ, z/h_z), plus a kinematic class: cold disc, hot spheroid or collisional gas.

`P/subsystems/galaxy-field.ts`, which has no merger references today, becomes the single authority. Emitters sample canonical space only and emit `{u, canonical covariance, population, seed}`.

### Deformation

The deformation is forward only:

```
map(u, kinClass, galaxyIdx) -> { x_world, J, scalars: { shock, compression, unbound } }
```

- Covariance is transformed as J Σ Jᵀ.
- **Identity** is an isolated galaxy. **Rigid** is a static companion or satellite. **Tidal** is a merger.

**Reference state (essential).** The map runs from the *unperturbed present position* (R0, φ0 + Ω(R0)·t) to the perturbed position. It does not run from the initial position. Otherwise differential rotation winds the arms and puts shear into J with no companion present, the needles return, and the t0 check fails.

### `merger-sim.ts` as producer

`merger-sim.ts` consumes initial conditions and produces the flow map.

- One adaptor derives masses, scale lengths, bulge, arms, pitch and bar from the two `GalaxySpec`s. This removes the three-way bulge disagreement and the random pitch (`P/sim/merger-sim.ts:625-629`).
- The 26×72 lattice limits only how smooth the displacement is, never the density.
- J replaces the fallback normal (`P/sim/merger-sim.ts:509,541`).

### Everything rides the same map

Dust, HII, clusters and resolved stars all use the same map.

- Shock and compression become bounded modulators of the canonical star-formation and dust fields. They replace `P/procedural.ts:719-739` and the ×2.4 opacity at `P/subsystems/fractal-dust.ts:144-185`.
- "Tidal" is a label derived from `unbound`.

### Stars and lighting

There is no Eulerian density and no inverse map.

- Stars are streamed in each progenitor's canonical frame and culled with forward-mapped cell bounds.
- `MergerDensityVolume` is deleted (`P/subsystems/camera-starfield.ts:121-283`).
- Volumetric lighting and the LOD worker get one structure context per progenitor (`P/renderer.ts:1570-1583`).

### N galaxies, one system (owner requirement, 2026-12-11)

There is no special "merger" or "companion" scene. A scene is a list of `GalaxySpec`s under a group node, and N can be anything from 1 upwards.

- **Satellites, companions and dwarfs** are ordinary `GalaxySpec`s with low mass, each built by the same component model as every other galaxy.
- **Gravity is optional.** `dynamics: none | orbits | interacting` is set on the scene.
  - `none`: every galaxy has an Identity map at a fixed frame.
  - `orbits`: core trajectories under the mutual potential. Each galaxy has a Rigid map along its orbit. Satellites stay intact.
  - `interacting`: as `orbits`, plus each galaxy's test particles respond to every other halo, which produces a Tidal map per galaxy.
- **One integrator for the whole scene.** `merger-sim.ts` generalises from two progenitors to N halo cores (cheap at small N), plus per-galaxy test-particle sets. Each galaxy gets its own flow map against its own unperturbed reference state.
- **Merger presets become scene data.** Antennae, Mice and the rest are an N=2 scene with `interacting`. A Local Group is an N≈5–40 scene.

The invariants generalise:
- Zero mass on every other galaxy reproduces each galaxy in isolation.
- Galaxies at wide separation match the same galaxies rendered alone.

### Weak joint

Hot components phase-mix, so a flow map is only smooth for cold ones. Before coalescence, use rigid core motion plus an affine tidal stretch. After it, use an authored blend to a relaxed remnant. This part is not simulated.

### Invariants

- Zero companion mass reproduces the isolated galaxy at every time.
- A merger at wide separation matches two isolated galaxies at the `scene` tap.

## (c) Spectral model and Band Registry

### Registry

`configs/bands/registry.yaml` (about 40 bands) is the single registry. `REGISTERED_BANDS` and `SURVEY_PRESETS` in `P/spectra.ts` are generated from it. Each band gains:

- `detector_type`: photon | energy | counting | beam
- `fidelity`: calibrated | scaling_relation | illustrative

### Emitter families

All of these go through `compileBandLut` (`P/spectra.ts:459`).

| Family | Sources | Notes |
|---|---|---|
| Stellar + nebular continuum; DL07 dust | | Exist today. |
| Nebular lines | Explicit line terms | Replace the [OIII]/Hα tints. Needs tables regenerated offline. |
| X-ray | Hot gas (halo, superbubbles, intracluster medium); X-ray binaries as point sources scaled by SFR and M*; AGN corona | |
| Radio | Synchrotron (SFR surface density through a diffusion kernel; jets and lobes); free-free from HII emission measure; HI 21 cm moment-0 | |
| Gamma | Pion decay from gas × cosmic rays; AGN | Illustrative. Mostly point sources at Fermi resolution. |

### One opacity

```
tau(band) = k_dust(λ)·Σ_dust + σ_pe(E,Z)·N_H + tau_ff(ν)
```

- The volume stores dust and neutral-gas columns.
- The scrubber samples one tabulated curve, replacing `attenuationKLambda` (`P/spectra.ts:360`).

### Bands per pass

Three bands per pass. A composite of more bands takes several passes, so the palette is N→3.

## (d) Light transport

| Content | Primitive |
|---|---|
| Unresolved stellar light, hot-gas halos, synchrotron disc, distant clusters | 3D Gaussian splats (existing tile raster) |
| Resolved stars, X-ray binaries, AGN, Milky Way foreground stars | Point-source list: position plus per-band flux after extinction, PSF-stamped later |
| Dust and gas | Clipmap density volume. Absorption by line-of-sight quadrature; single scattering via the light cache and godrays |
| Nebulae, pillars, parsec-scale dust | Ray-marched noise volumes in bounded proxies, above a projected-size threshold |
| Far galaxies | LOD0 splat sets; impostor atlas only for the deep field |
| Deep field, cirrus, lensing remap, satellite trails | Scene-stage sky layers (they pass through the optics) |

## (e) Observation stack

Each stage is a separate pass with an rgba32float target. `LinearSceneStage` (`P/renderer.ts:290`) is extended to cover these stage names.

1. **`scene`.** Extended radiance on an integer-oversampled, detector-aligned sky grid (nMgy/arcsec²), plus the point-source list (nMgy).
2. **`optics`.**
   - Point sources are stamped with the exact polychromatic FFT PSF (`P/camera-optics.ts:892,1058`). This covers the whole source list, with wing reach set by flux.
   - Extended light gets a dense core kernel plus a mip pyramid for the wings.
   - Full GPU FFT convolution is the batch mode, and the oracle the interactive path is checked against.
   - Ghosts are defocused pupil images mirrored through the optical axis, driven by bright sources. Stray light also belongs here.
3. **`detector`** (native grid, electrons).
   - Exact s×s area sum, then electrons (`P/camera-optics.ts:1322`).
   - Add sky and dark current.
   - Cosmic rays are charge deposition, so they are not PSF-convolved.
   - Full well, then bleed (CCD) or saturation and persistence (H2RG).
   - Poisson plus read noise with proper deviates.
4. **`calibrated`.** Sky subtraction (negative pixels kept), zero-point back to nMgy, stack and dither, drizzle correlation, and a mask plane.
5. **`display`.** N→3 survey palette, auto-exposure metered on `calibrated`, then tonemap.
6. **Overlay.** Lens critical line and debug. Never included in readback.

### Placing artefacts

To place an artefact, ask which of these applies:

- It passes through the optics → stage 1 or 2.
- It deposits charge → stage 3.
- It comes from the pipeline → stage 4.

### Telescope presets

`TelescopePreset` is data: pupil and vanes, focal length, detector, band ids, pipeline, palette and artefact rates.

- It replaces `SurveyPresetId`, `ViewSurveyModeId`, `DiffractionSpikeMode`, `ModeATelescopeOpticsId` and `CameraPresetSelectionId` (`P/types.ts`), plus `PHYSICAL_CAMERA_PRESETS` and `SURVEY_PRESETS`.
- "Mode A" becomes the ideal-instrument preset.
- In fly-through, a preset means that telescope placed at the camera.

## (f) App shell and (g) config

- `RendererSession`: `setScene`, `setCamera`, `setInstrument`, `frame`, `readback(stage)` and `telemetry`, with no DOM beyond a canvas.
- A headless entry page exposes the same contract. The batch tool currently waits on a global at `web/src/main.ts:1951`, which loads the whole UI.
- Dirty tracking uses a content hash per component, replacing `JSON.stringify(effParams)` (`P/renderer.ts:1556`).
- Hand-edited config lives only as YAML under `configs/`. Codegen emits the JSON, TS types and WGSL constants, and a drift test checks they match. The current JSON values are adopted, since they are what the app runs today.

## Neural seam

- **`SplatSource` per node.** Procedural emitters are one implementation (`SplatProvenance`, `P/scene-conditioning.ts`).
- **Residuals.** `SplatResidual` is currently applied in three shaders (`W/tile-cull-count.wgsl:269-298`, `W/splat-ext-volume.wgsl:133`, `W/precompute-splat-lighting.wgsl:105`). Residuals are authored in canonical coordinates and pushed through J at upload. One GPU resolve pass then replaces the three applications.
- **Child synthesis.** The inner function of `W/splat-lod.wgsl` sits behind a fixed signature, with the moment-conservation guards outside it.
- **Training surface.** The stage taps plus `src/galaxy_jepa/observation/operator.py`.

## Verdicts

| File | Verdict |
|---|---|
| `P/renderer.ts` | Rewrite as a pass graph, one file per pass; keep the pass logic |
| `W/sky-and-lensing.wgsl` | Split into sky layers, lensing, optics, detector, calibrate and display |
| `web/src/main.ts` | Keep as UI; extract the session and a headless entry |
| `P/sim/merger-sim.ts` | Keep the integrator; delete sheet-as-density; add the flow map and the adaptor |
| `P/subsystems/galaxy-field.ts` | Keep; promote to component authority |
| `P/subsystems/diffuse-stellar.ts` | Keep the isolated path; delete :476-697 and the static companion at :1947 |
| `fractal-dust.ts`, `hii-nebulae.ts`, `star-clusters.ts` | Keep; delete the tracer branches |
| `P/subsystems/camera-starfield.ts` | Split into a streamer and star physics; delete the merger volume |
| `P/procedural.ts` | Shrink to spec assembly |
| `P/presets.ts` | Convert to scene-spec data |
| `P/camera-optics.ts` | Keep the FFT PSF and radiometry; move presets to data; delete the dead auto-exposure and saturation helpers |
| `P/spectra.ts` | Keep the LUT compile; one extinction source; generated registry |
| `P/lod-cache.ts`, `W/splat-lod.wgsl` | Keep; bounds from the node; isolate child synthesis |
| `volumetric-lighting.ts`, godrays shaders | Keep; per-progenitor contexts; clipmap |
| `W/auto-exposure-hist.wgsl` | Keep; meter `calibrated` |
| Tile shaders (cull, prefix, sort, raster) | Keep; add frame table, log depth and a wider index |
| `W/splat-types.wgsl`, `P/types.ts` | ABI v2, migrated once |
| `web/src/rosse-core/camera.ts` | Keep the API; position becomes node key + f64 local |
| `P/lensing.ts` | Keep the remap |
| `P/from-votes-photometric.ts` | Keep; outputs a `GalaxySpec` |
| `W/specials/splats-to-samples.wgsl` | Delete |
| `tools/realism_loop/webgpu_batch_render.mjs`, `current_benchmark_app.mjs` | Retarget to the headless entry and stage taps |
| `src/galaxy_jepa/splats`, `observation` | Keep as oracle; do not grow the twin |

## Migration

### Serial joints

These come first. Their purpose is to make everything after them parallel.

| # | Step | Gate |
|---|---|---|
| J0 | Golden harness: about 12 scenes (isolated, merger stages, star, each survey) at `raster` and `scene`, measuring flux, r50, colour and moments. The first output is the rerun variance. | Tolerances come from the measured variance |
| J1 | `RendererSession` + headless entry | Goldens unchanged |
| J2 | `P/renderer.ts` → pass graph, no behaviour change | Goldens unchanged; perf within noise |
| J3 | Split `W/sky-and-lensing.wgsl` into stage passes with taps, keeping the current ordering | Display within tolerance |
| J4 | Config codegen; ABI v2 (u32 meta word: frame id, emitter family, component, level, flags; wider index) | Goldens unchanged; drift test passes |

### Parallel tracks

After the joints, four tracks run in separate worktrees on disjoint files.

**G — galaxy model.** G1 → G2 → G3 are serial. G4 may start after G2.

- G1: `GalaxySpec` and component registry.
- G2: scene = list of N `GalaxySpec`s; Identity/Rigid deformation; companions and satellites become ordinary specs.
- G3: N-halo integrator with `dynamics: none | orbits | interacting`; per-galaxy flow map against the reference state; delete the emitter merger branches. Gate: both invariants hold, and flux is conserved.
- G4: canonical-space star streaming; split `camera-starfield.ts`.
- G5: bounded shock modulation and the remnant blend.

**O — observation.** Gate throughout: `tools/realism_loop/forward_model.py` on the same `scene` tap. O3 and O4 run in parallel after O2.

- O1: `TelescopePreset` data.
- O2: point-source list, stamping and extended convolution, checked against the FFT and `detector_psf_reference.py`.
- O3: detector grid, electrons and noise.
- O4: artefacts moved to their stages.
- O5: calibration, palette and metering.

**S — spectral.** All steps run in parallel after S1. Gates: `physics_validator.py` and `mcrt_reference.py`.

- S1: single extinction source.
- S2: line terms.
- S3: X-ray and radio.
- S4: HI and gamma.

**U — scale.** Serial. U1 follows G4, since both touch the streamer.

- U1: frame table and node-local positions.
- U2: scale shells.
- U3: clipmap volume.
- U4: star-system node.
- U5: group and cluster nodes.

### Where known failures land

| Failure | Fixed by |
|---|---|
| Compact, blue SDSS galaxies | O2–O3 (real pixelisation and PSF) + S1 |
| S6 popping from the exterior foreground star term | Point-source list in O2 |
| Raster cost | J2 + U2 |

## Corrections and risks

### Corrections to the earlier survey

- There are three galaxy paths, not two. The third is the static companion (`diffuse-stellar.ts:1947`, `camera-starfield.ts:403,1005`).
- A band registry already exists.
- The config JSON and YAML agree on `brick_size` only. Only `renderer.ts` imports the JSON.
- Survey noise uses uniform deviates and a fixed 0.0015 shot factor, then clamps at zero (`W/sky-and-lensing.wgsl:1751-1765`). The clamp biases faint flux upward.

### Risks

1. Merger presets will change on purpose. Gate them by the invariants, not by the old goldens.
2. Hot merger components are authored, not simulated. A real N-body is a separate project.
3. Perf is 0/6 today, and convolution plus shells add cost. Interactive mode uses stamps plus the pyramid; FFT is batch-only.
4. Track U is the largest and least-proven piece, and the shell extinction question is open. Tracks G, O and S deliver realism and the telescope without it.
5. X-ray, radio and gamma will be scaling-relation quality. The `fidelity` field lets the UI say so.
6. The commit that anchors J0 is the owner's call.
7. There are only 8 unit test files, so J0 carries most of the safety.
