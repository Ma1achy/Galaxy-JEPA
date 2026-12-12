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

## The physical chain (owner requirement, 2026-12-12)

The renderer is full light transport into a physical telescope: one chain from emitted photon to recorded pixel. No stage is faked, skipped or applied out of order, and every stage reads only the output of the one before it.

1. **Emission:** stellar populations (mass through M/L, SPS spectra); nebular lines from ionising photons; thermal dust from absorbed energy; hot gas, synchrotron and free-free.
2. **Transport in the galaxy:** 3D absorption and scattering by dust and gas with wavelength-dependent opacity (one law), scattered light into the line of sight, and absorbed energy re-emitted in the IR.
3. **Propagation:** redshift, cosmological dimming, angular-diameter distance, IGM absorption, and gravitational lensing of the actual scene.
4. **Telescope:** collecting area, pupil (spiders, segments) giving one wavelength-dependent PSF for the whole image, optical ghosts, and filter throughput curves.
5. **Detector:** pixel sampling, QE and exposure into electrons; shot, read and dark noise; saturation and bleed; cosmic rays and satellite trails at their physical stage.
6. **Calibration:** electrons into flux units, as a survey pipeline would.
7. **Display:** the survey's own stretch and palette, or auto-exposure for the free-flying view, last.

Layers (d) and (e) implement 2–7. The Conservation rules below hold across the whole chain.

## Conservation (owner requirement, 2026-12-12)

The pipeline is physically based end to end: mass, energy and light are conserved, and every visible quantity derives from a physical one rather than from its own knob. Each rule is a budget the code reports and a test asserts to a stated tolerance; a broken budget is a bug, not a look.

- **Mass.** Each component carries a stellar and gas mass. Light follows from mass through the population's mass-to-light ratio, not the other way round. Mergers conserve the progenitors' stars and gas, and their unbound fraction is accounted for. Star formation moves gas mass into young stars at a rate tied to gas surface density (Kennicutt–Schmidt), including a shock-triggered starburst. Dust mass is gas mass × dust-to-gas ratio at that metallicity.
- **Energy and light.** Starlight absorbed by dust is re-emitted in the IR (energy balance, as in CIGALE and MAGPHYS); IR brightness is never an independent amplitude. Line emission (Hα, [N II], [O III], Paα) is set by the ionising photon rate of the young population, and thermal radio by the same HII regions. The PSF, scattering and the detector redistribute flux without creating it. Flux units are carried from the scene through calibration, so every tap states its unit.
- **Heat.** Dust temperature follows the local radiation field (DL07 U). Shock and compression heating in the deformation map feeds X-ray-emitting hot gas, with its energy bounded by the orbital energy dissipated.
- **Resolved stars.** Which stars are drawn as points is set by the camera's limiting magnitude at the current distance and resolution. They are sampled on demand per LOD cell from the population's luminosity function and seeded, and their flux is subtracted from the diffuse component, so the total is unchanged as you zoom. Point-star brightnesses follow the luminosity function and are never identical.
- **Tests.** One closure test per budget (stellar and gas mass across a merger; absorbed equals re-emitted energy per galaxy; ionising photons to line flux; resolved plus diffuse equals the total at every LOD level; PSF and detector flux-preserving) runs in the unit suite. The current renderer's violations are audited and listed under each track's step before that track starts.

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

Rules for any learned component (2026-12-12):

- **Physical outputs only.** Networks predict where matter is and what it is: stellar mass density, population age and metallicity, gas and dust density, and spec parameters. They never predict RGB or band fluxes. Spectra, transport, lensing, the PSF and the detector stay physical, so every band and every survey follows from one learned galaxy.
- **Three levels, one interface each.** (1) Parameters: an amortised spec predictor (LeJEPA embedding → `GalaxySpec`), shared with U7 generation and U8 search. (2) Residual: a neural field in canonical coordinates over a procedural component, carried by the deformation map. (3) Source: a learned `SplatSource` for a whole node, and a learned child synthesiser behind the `splat-lod` signature.
- **Conservation holds.** Residuals redistribute mass and light and never create them; the closure tests run on learned components unchanged.
- **Training in the twin.** The PyTorch twin (`src/galaxy_jepa/splats/`), kept in parity by the J4 fixtures, is where gradients flow. Losses are the per-band likelihood through the same instrument model against real images, LeJEPA embedding distance, and conservation penalties. Weights ship as small WGSL-evaluable fields (MLP or hash grid), or baked into splats offline.
- **Default split: learned large scale, procedural detail (owner, 2026-12-12).** A network learns each galaxy's overall shape, morphology and appearance as neural fields in canonical coordinates. These are low-frequency physical fields per component: stellar mass by population age, gas, dust and SFR, covering disc and bulge structure, arm geometry, bar, warp, lopsidedness, colour gradients and broad dust and star-formation placement. They replace the hand-tuned macro splats and component densities. Below the training data's resolution (the scale cut: the PSF and pixel scale of the images it learned from, about 1 kpc at SDSS distances), detail is procedural and conditioned on the local learned fields. The `splat-lod` child synthesis reads local SFR, dust and age, so HII knots, dust filaments, feathering and resolved stars follow the learned structure, drawn from measured statistics (HII and stellar luminosity functions, dust power spectra) matched to HST and JWST close-ups. Detail redistributes within its parent cell under the existing moment guards, so conservation holds. The deformation map carries the learned fields through mergers, and detail regenerates on top. Levels (2) and (3) above remain open for later.
- **It is physical super-resolution, and re-observation is its test.** The goal (super-resolved splat versions of real GZ2 galaxies) is checked by round trip: render the super-resolved galaxy, observe it through the source survey's instrument (that survey's PSF, pixel scale, bands, noise), and it must reproduce the real image within that image's noise (per-band χ² per pixel ≈ 1, no structured residual). Procedural detail may only add what the source data could not resolve; a structured round-trip residual means the detail contradicts the data. The same test generalises: where a galaxy also has HST or JWST data, the super-resolved galaxy must reproduce those too.
- **Priors for a single viewpoint.** The procedural model is the prior; inclination and multi-band data constrain it. Networks learn corrections to physics, not geometry from nothing.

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

The owner decided on 2026-12-11 that the whole migration, including track U, comes before any optimisation-loop iterations.

### How steps are executed

Since J1 the renderer lives in Rosse, package `photoreal/`, on the long-lived branch `feat/photoreal-splats`. The `P/` and `W/` paths above map to `photoreal/src/photometric` and `photoreal/src/shaders/photometric` there. Galaxy-JEPA keeps the golden harness and the Python twin. Every push to `feat/photoreal-splats` deploys GitHub Pages, which is the owner's live view.

1. **One branch and worktree per step**, named `arch/<step>`, branched in Rosse from `feat/photoreal-splats`. WIP is committed there.
2. **Fast-forward on pass only.** `feat/photoreal-splats` fast-forwards only when the step passes its gate, then is pushed (never force-pushed, never to `main`). Each push deploys the owner's live view, so it never breaks mid-refactor.
3. **Update the Status column on every merge.** This table is the handoff for Claude, Codex and Gemini.
4. **J1–J4 preserve behaviour strictly.** No fixes, including the known-wrong artefact ordering. A failing test is never skipped. It is fixed, or retired with a stated reason in the commit.
5. **Track steps declare their intended changes up front.** Each one says which golden scenes and taps must stay identical and which are meant to move. Re-anchoring the goldens happens only after someone has looked at a diff contact sheet.
6. **GPU work is serial** through the lock at `datasets/splat_realism_bench/.gpu.lock`.
7. **Golden gate.** Run `golden.py check --web-root <Rosse worktree>/photoreal [--entry headless]` on the committed step branch, through both entries. The check applies the flake rule itself. A tolerance FAIL on a racy scene (one marked `racy` in `configs/golden_tolerances.json`) counts only if it reproduces in 2 of 3 captures, and only those scenes are re-captured. Any other FAIL, input drift, or change on a scene whose reruns were bit-identical fails at once.

### Serial joints

These come first. Their purpose is to make everything after them parallel.

| # | Step | Gate | Status |
|---|---|---|---|
| J0 | Golden harness covering isolated, barred, elliptical and irregular galaxies, merger stages, star, artefacts, lensing, sky layers, S3–S5 close range, S6 frames, and each survey. Captures the `raster`, `scene` and **display** taps with exposure pinned. Records the rerun variance and the current test baseline (tsc, WGSL, vitest, pytest splats, Playwright parity). | Tolerances come from the measured variance | in progress |
| J1 | `RendererSession` + headless entry. The readback also carries pixel scale and flux unit (additive only). | Goldens unchanged | done 2026-12-11: Rosse `feat/photoreal-splats` @ `2a2c407`; goldens pass via app and headless entry (`golden.py check --web-root <Rosse>/photoreal [--entry headless]`) |
| J2 | `P/renderer.ts` → pass graph, with no behaviour change | Goldens unchanged; perf within noise | done 2026-12-12: Rosse `feat/photoreal-splats` @ `d6a2d8e`; goldens pass via app and headless entry under the flake rule (no FAIL, no change on a bit-identical scene); perf within noise |
| J3 | Split `W/sky-and-lensing.wgsl` into stage passes with taps, keeping the current ordering. Check that each sampled or blended rgba32float intermediate is legal on core WebGPU; use an optional feature or another format if not. | Display within tolerance | done 2026-12-12 (module split; the stage passes, taps and rgba32float check are deferred to O): Rosse `feat/photoreal-splats` @ `05a9626`; the shader is cut into `sky-and-lensing/` modules along the scene/optics/detector/display seams, with `fs_main` reduced to an orchestrator in the same order; goldens pass via app and headless entry under the flake rule (all non-racy scenes bit-identical, no FAIL); perf within noise (compose slightly faster) |
| J4 | Config codegen; ABI v2 (u32 meta word: frame id, emitter family, component, level, flags; wider index). The Python twin and `parity_v1` fixtures are regenerated for ABI v2 in the same step. | Goldens unchanged; drift test and parity pass | done 2026-12-12: Rosse `feat/photoreal-splats` @ `2b21005` (Galaxy-JEPA twin and codegen in the same step); decoded records byte-identical to `3f166a2`; goldens vs anchor `3f166a2c6d50` IDENTICAL or within racy tolerance, the one survey_sdss display star traced to the pre-existing overflow race (an earlier `3f166a2` capture matches J4 exactly); WGSL reserved words now rejected by the generator and `validate:wgsl` |
| C | **Contracts commit.** Interfaces only, no behaviour: `GalaxySpec`, the Deformation interface, `TelescopePreset`, the point-source buffer, stage tap names, and the frame-table entry (with the hi/lo camera). The tracks share `spectra.ts`, the star emission path and the emitters, so these interfaces land once, serially, before the tracks fan out. | Goldens unchanged | todo |
| A | **App/UI.** Rebuild the UI on `RendererSession` controls: scene list (N galaxies, dynamics mode), telescope/instrument and band selector, camera, exposure. Remove dead options. This can run in parallel with the tracks once C lands. | Goldens unchanged; UI smoke | todo |

### Parallel tracks

After C, four tracks run in separate worktrees. They merge into the feature branch in this order whenever two are ready together: S, then O, then G, then U.

All four start the moment C lands; merge order only breaks ties. The SpaceEngine-style engine is the owner's headline goal (2026-12-12), so U is never left waiting: U1–U2 start with O. U4 waits only on G4 (on-demand star streaming), and G2 (N galaxies) is pulled forward by the merger rework. What the owner sees, in order: several galaxies in one scene (merger rework + G2); smooth zoom from a galaxy out to a group (U1–U2); diving into a galaxy to single stars (G4 + U4); clusters and the full zoom range (U5).

**G — galaxy model.** G1 → G2 → G3 are serial. G4 may start after G2.

- G1: `GalaxySpec` and component registry. Each component exposes two layers behind one interface (owner-confirmed neural design, 2026-12-12): large-scale physical fields in canonical coordinates (stellar mass by age, gas, dust, SFR), procedural now and learnable later, and a detail generator that reads only those local fields. Swapping in learned fields then touches no detail, transport or observation code.
- G2: scene = list of N `GalaxySpec`s; Identity/Rigid deformation; companions and satellites become ordinary specs.
- G3: N-halo integrator with `dynamics: none | orbits | interacting`; per-galaxy flow map against the reference state; delete the emitter merger branches. Gate: both invariants hold, and flux is conserved.
- G4: canonical-space star streaming; split `camera-starfield.ts`.
- G5: bounded shock modulation and the remnant blend.

**O — observation.** Gate throughout: `tools/realism_loop/forward_model.py` on the same `scene` tap. O3 and O4 run in parallel after O2.

- O1: `TelescopePreset` data.
- O2: the PSF is one full-screen operation on the whole linear scene image, per band (owner, 2026-12-12). Stars, dust-attenuated disc light, gas, HII knots, nuclei and sky are all convolved by the same wavelength-dependent PSF: core, wings and spikes from the pupil. Nothing carries its own PSF: no star sprites with built-in PSFs, no separate Gaussian for extended light, no per-splat PSF inflation. Bright compact sources may be stamped from a point-source list for dynamic range and speed only as an exact decomposition of the same convolution (image = PSF ⊛ (diffuse + Σ points)). The gate checks the result against a direct FFT convolution of the full image and against `detector_psf_reference.py`, and checks that flux is preserved. Wide wings use a multi-scale (pyramid or FFT) convolution so the look is never truncated for speed.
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
- U7: procedural universe (owner goal, 2026-12-12). An unbounded, seeded universe to fly through. Space is cut into cells, and each cell's content is a pure function of (seed, cell coordinates), so it is infinite, stable and needs no storage. A cosmic web places dark-matter haloes by a halo mass function along filaments and nodes. Galaxies are drawn into haloes from observed scaling relations: stellar mass function, morphology–density relation, colour bimodality, size–mass, gas fractions, satellites and merger rates. Each galaxy becomes an ordinary GalaxySpec, so it renders, conserves and observes exactly like a hand-made one. Single galaxies stay first-class: a hand-authored or catalogue galaxy is just a spec placed in a node.
- U8: search (owner goal, 2026-12-12). Find galaxies by parameters: morphology, stellar mass, colour, SFR, size, inclination, bar and arm properties, environment (field, group, cluster), merger stage, distance or redshift. Because generation is deterministic per cell, search runs over cell summaries cheaply computed from the seed, expanding outward from the camera, and returns galaxies with their coordinates to fly to. The same query interface covers the preset library and real catalogue targets (e.g. GZ2 galaxies as specs), and the realism loop can use it to pick render targets.

### Backlog coverage (2026-12-12)

`docs/USER_ISSUES.md` lists 134 items raised across this session, the Codex and Antigravity sessions and the critic. It flagged 44 with no step. Each now has one. Ids refer to that file.

- **G, element realism.** G6 gives each component its own physical model, reference cells in the critic matrix and closure tests. The components are bulge and nucleus (A4), bar, arms, the disc, outer disc and edge-on vertical structure, ellipticals, the HII hierarchy (H1, with sizes drawn from the observed HII luminosity function rather than identical dots) and dust lanes as volumetric structure (D1). G6 also covers the physical relations between components and detail that keeps increasing with zoom. It starts after G2, one component per worktree.
- **G4 + U4, star count (S1).** Resolved stars are set by limiting magnitude, with flux conservation, as in the Conservation section. The gate counts stars against HST and JWST images of resolved nearby galaxies at matched distance.
- **G3, dynamics (M4).** `interacting` means collisionless N-halo orbits with the deformation map. Gas follows its disc's deformation plus shock and compression terms. The end goal is a full simulation (owner, 2026-12-12): G7 is a self-consistent N-body of stars, dark matter and gas, with gas hydrodynamics, cooling and star formation, and feedback that conserves mass and energy. It produces the deformation map and the shock, compression and star-formation fields directly, so emitters and rendering never change; first offline or precomputed per scenario, then on the GPU where budgets allow. G3's orbits are the stepping stone, and the deformation contract is the seam.
- **S5, energy balance and reactive lighting (D5, GS-12).** The probe cache from amendment (a) is built: absorbed starlight per volume cell gives the dust temperature and IR emission (Conservation, Energy). S5 follows S1.
- **S4, extended:** CO and cold-dust tracers (W5) and radio interferometer beams (C8).
- **O5, extended.** It also retires `tools/realism_loop/forward_model.py` (P3): once the GPU stack matches it on the `scene` tap, the loop builds survey stamps from the GPU `calibrated` tap and the Python model is deleted. It also adds FITS export with masks (C7) and field-population calibration against galaxy number counts and stellar counts by galactic latitude (N3, S11).
- **O6, lensing (R4, owner priority 2026-12-12).** Lensing is physical ray deflection of the actual scene, not a display effect. O6 starts as soon as O2 lands and goes first among the remaining O steps.
  - **Mass model from the scene:** each lens is a node's real mass: an NFW or SIS/SIE halo plus stellar mass from the conservation budget, external shear, and cluster subhaloes from U5 members. The Einstein radius follows from the mass and the angular-diameter distances D_d, D_s and D_ds, never from a slider.
  - **Ray tracing in the scene stage, before the optics:** rays from the camera are deflected at each lens plane (multi-plane for groups and clusters) and continue into the 3D scene behind. Sources are the real galaxies and nodes there, so arcs, Einstein rings, multiple images and counter-images come out of the geometry.
  - **Everything behind is lensed, nothing in front (owner, 2026-12-12):** every source beyond a lens plane is deflected (background and deep-field galaxies, other galaxies and groups at any depth, cluster members behind the lens), each by its own distance scaling (D_ds/D_s per source depth, chained through multiple planes). Foreground content and the lens's own light are not lensed. In the splat rasteriser this is done by rendering what lies behind each lens plane in depth slices, deflecting each slice with its own scaling (or ray-tracing it), then compositing the unlensed foreground on top before the optics. Gate: a source grid at two depths behind one lens gives two distinct, analytically correct Einstein radii, and a foreground object stays undistorted.
  - **Surface brightness is conserved:** magnification changes size, not surface brightness, so total flux scales with the magnification and is reported in the conservation ledger.
  - **Then the PSF:** lensed light passes through the same global PSF, detector and calibration as everything else.
  - **Weak lensing:** coherent shear of background galaxies across cluster fields, from the same mass model.
  - **Deletions:** the display-pixel remap, the ghost halo, the lens-mode-tied cluster galaxies and the critical-curve overlay in the image. Critical curves become a UI-only overlay.
  - **Gates:** analytic SIS/SIE cases (Einstein radius, image positions, magnifications) to tolerance; flux scaling with magnification; and a critic element `lensing`, with real references (SLACS rings, JWST Einstein rings, Abell 2744 / UNCOVER arcs) from the library.
- **Milky Way foreground removed (S10, owner decision 2026-12-12).** The camera is a spaceship, so the scene has no Milky Way stars. They are deleted from the scene and the GUI as a declared change, after J3 and before the merger re-anchor. Earth-based survey emulation still needs the foreground real images contain, so it belongs to the observing context (O5): a telescope preset observing from Earth adds a field drawn from real star counts at the target's galactic latitude, after the scene and before the optics. The free-flying view has none.
- **A, extended:** flight and camera feel (U2), slider behaviour (I2, I3) and mobile controls.
- **P, performance (new track, F1, GS-08).** P1 sets per-scene frame budgets (orbit, fly, deep zoom, mobile) and a profiling harness. P2 finds the root causes of the blocky LOD patches (U4; check tile-list overflow first, as for the J0 golden races) and of banding at grazing angles (U5). Performance never changes a golden without a declared change. P starts after J2, in parallel with everything else. Status: P1 done 2026-12-12 (Rosse `1cdc401`: budgets, perf gate and baseline at `05a9626`; 0 of 12 budgets met, every scenario GPU-bound, raster-tiles dominant). Landed alongside: the merger unification (`8fb8985`) and the Milky Way removal (`3f166a2`), both declared changes, with the golden anchor moved to `3f166a2c6d50`.
- **Out of scope for photoreal:** porting the physics back to the ink look (R6), recorded for later.

Decisions on the recorded contradictions: looks and performance are both priorities, but looks are never traded for speed (owner, 2026-12-12). From P1 on, every step's gate includes the frame budgets. A realism change that breaks a budget is not done until it fits, and it is made to fit by a better algorithm, never by cutting quality. A performance change must leave the image unchanged, as its goldens prove: no lower splat counts, resolution, sample counts or effects to make a budget. Where no look-preserving route exists yet, the look stays and the budget miss is recorded as open; the Milky Way foreground is removed from the scene (the camera is a spaceship) and survives only as Earth-observer survey context in O5; the C4 LeJEPA judge is one coarse judge among several, not the main one.

### Where known failures land

| Failure | Fixed by |
|---|---|
| Compact, blue SDSS galaxies | O2–O3 (real pixelisation and PSF) + S1 |
| S6 popping from the exterior foreground star term | Point-source list in O2 |
| Raster cost | J2 + U2 |
| No mass anywhere; light lost in 4 scenarios (cartwheel −4.2 %) (note 20) | G1 |
| Merger burst is a twice-clamped relay that never decays; implied M* −33 to −41 % (note 20) | G3 + G5 |
| IR is a slider (0.43–1.81× of real absorption); dust T hand-set (note 20) | S1 + S5 |
| Nebular lines 34–92 % of the young population's; display Hα ×40 (note 20) | S2 |
| Display PSF adds 26–99 % flux per bright star; stars and extended light use different PSFs; linear taps have no PSF (note 20) | O2–O4 |
| Resolved-star share is a knob (17–22 % of light in points up to 1.3e7 L☉); octree stars additive (note 20) | G4 + O2 |
| Linear tap labelled nMgy/px but scales as (zoom/1.06)²: 0.05× to 290× (note 20) | Label corrected right after J3; real unit in O1/O5 + U1 |

## Research amendments (2026-12-11)

These come from notes 14–19 in `docs/realism_research/`, and they override the sections above wherever the two conflict.

### (a) Scale (note 17)

- **Frame table precision.** A bare camera-relative mat3x4 jitters by about 1.2 px when the camera is 1 pc from splats sitting 15 kpc from their node origin, because the f32 step there is about 256 AU. Each frame entry therefore carries R plus the camera's node-local position as an f32 high/low pair. The shader computes `R·((p − cam_hi) − cam_lo)`.
- **Building camera-relative transforms.** Never go through a root-absolute f64 position: that is only 0.03 AU precise at 1 Gpc. Walk the tree from the camera's node to the lowest common ancestor instead, as OpenSpace's dynamic scene graph does. Re-parenting the camera needs hysteresis so it doesn't flip back and forth at a node boundary.
- **Shell sort key.** The key is (shell, node depth rank, log depth normalised to the node's own range). A single global 13-bit log key would put a whole galaxy at 10 Mpc into one depth bucket.
- **Shell extinction (closes the open point).** Shells are camera-centred spheres, so Porter–Duff compositing stays associative across them.
  - Splats that straddle a boundary are split there with the existing erf chord factors.
  - Each shell accumulates eye-to-splat extinction starting from its own inner radius.
  - Test: a dust slab must render identically with shells on and off.
- **Procedural consistency.**
  - Counter-based Philox RNG, keyed by (parentSeed, genVersion), with the u32x4 hierarchical child key as the counter. The CPU and GPU then produce bit-identical results.
  - Stars are sampled brightest-first within each cell's flux budget. The unresolved remainder is emitted as the expectation, which conserves flux.
- **Point stars.** A star is a unit-integral PSF. Its brightness is flux only; its size never grows with magnitude.
- **Browser limits.**
  - 128 MiB per storage binding, about 2.1M splats.
  - No f64.
  - Chrome quantises GPU timestamps to 100 µs unless a developer flag is set.

### (b) Galaxy model and dynamics (notes 18, 19)

- **Physical sizes. This is the root cause of "too compact".**
  - Today a galaxy's angular size is a framing knob (`baseScale256`), and `distanceMpc` only scales flux.
  - Instead, `GalaxySpec` carries a physical h_R in kpc, drawn from size–luminosity relations by type (Shen 2003).
  - The survey telescope sets angular size from D_A(z).
  - The PSF is applied before r50 is measured.
  - A preset's intrinsic size is never compared with SDSS `petroR50`, because Petrosian photometry misses about 17% of the light for n = 4.
- **Colour priors ("too blue").**
  - g−r rises with B/T: 0.54 at 0, 0.71 at 0.2, 0.87 at 0.5 (Mendel 2014).
  - Dust adds 0.09–0.17 mag to g−r between face-on and edge-on (Masters 2010).
  - Milky Way reddening is E(g−r) = 1.018·E(B−V)_SFD, because the real stamps are not de-reddened.
  - Redshift is already handled by the per-z SED tables.
- **Reference-state map.** Each tracer is integrated twice with the same integrator, once with companions and once with them zeroed. The map is the difference, so integrator phase error cancels and zero companion mass gives J = I to round-off. Ω(R) comes from the same potential the tracers are integrated in.
- **Dynamical friction.**
  - The Chandrasekhar timescale runs 1.7–3.3× too short for minor mergers (Boylan-Kolchin 2008). Use their fit, with lnΛ = ln(1 + M_host(<r)/M_sat).
  - Fit one scale factor per mass-ratio bin, using these first-pericentre-to-coalescence times (Privon 2013): Antennae 330 Myr, Mice 950 Myr, NGC 5257/8 about 1.43 Gyr.
  - Never reuse JSPAM's lnΛ.
- **Presets.** Use the JSPAM best-fit states for the 62 Galaxy Zoo: Mergers systems (`github.com/jfwallin/JSPAM`, `archive/data.txt`), with Privon 2013 Identikit fits overriding for the Antennae and Arp 240.
- **Satellites.**
  - Jacobi radius from Küpper 2010.
  - Particle-spray streams (Fardal 2015) rather than a test-particle disc per dwarf.
  - Stripping dials from Peñarrubia 2008.
  - SAGA counts: 0–13 satellites per host, mean 3.7.
- **Shock modulation (G5).**
  - Star formation scales with ρ_g·max(compression rate, 0), with the compression rate taken as −d ln det J/dt.
  - Enhancement is capped at ×3.5 galaxy-wide and ×10 locally (Ellison 2008/2013).
  - Remnants target outer n ≈ 2–4, plus extra light for wet mergers and a regrown disc.

### (c) Spectra and opacity (notes 14, 15)

- **Dust curve (S1).** `attenuationKLambda` is a hand-made λ^-1.25 law, and the band LUT builder (`tools/build_sed_table.py`) uses it too.
  - Its A_FUV/A_V is 4.95 against Draine's 2.45; it is about 20% high in K and fine in SDSS gri.
  - Replace it with Draine 2003 MW R_V = 3.1 (`kext_albedo_WD_MW_3.1_60_D03.all`), which gives C_ext, albedo, ⟨cos⟩ and ⟨cos²⟩ from 10⁻⁴ to 10⁴ µm.
  - Normalisation is N_H/A_V = 1.93×10²¹ cm⁻² mag⁻¹.
- **X-ray absorption.** Use tbabs σ(E)·N_H, baked into per-band transmission-vs-N_H tables. Never add the Draine table's X-ray extinction on top.
- **Radio absorption.** τ_ff applies to HII regions only.
- **Phase function and clumping.**
  - The phase function is Draine's single-lobe φ_α. Note 06's "dual-lobe 0.86/0.14" has no source.
  - Young emitters (under 10 Myr) get a birth-cloud term, τ_V = 1.0 (Charlot & Fall 2000).
  - Sub-voxel clumping uses T = exp[−n̄(1−e^{−τ_c})].
  - Published attenuation curves (Calzetti and the like) are used to validate output, never as inputs.
- **One ionising budget.** Q(H⁰) drives Hα, the other lines (Byler 2017 grids), free-free and the DIG (about 60% of Hα). They therefore cannot disagree.
- **X-ray emitters.**
  - XRBs are sampled as point sources from the Lehmer 2019 XLFs, with metallicity dependence from Lehmer 2021.
  - Hot gas uses the thermal-only Mineo 2012b relation, so the unresolved compact sources aren't counted twice.
  - Ellipticals follow Goulding 2016 and clusters follow Pratt 2009, all from one APEC table.
- **Radio.** Synchrotron is the SFR map blurred by a cosmic-ray transport kernel: l = 2.4 kpc at 1.4 GHz and 3.5 kpc at 144 MHz (Heesen 2024). Use non-thermal index about 0.97 and check against q_TIR = 2.64.
- **HI.** Σ_HI saturates at about 9 M☉/pc². Disc diameter follows Wang 2016's D_HI–M_HI relation.
- **Gamma.** At Fermi resolution this is almost always a point source (0.85° at 1 GeV, about 150 kpc at 10 Mpc). Use Ajello 2020's L_γ–L_IR relation, tagged `illustrative`.

### (d) Scattering (note 14)

About 10⁹ stars light the scene, so per-light shadow methods do not transfer. Diffuse scattering uses a probe cache instead:

- Each probe stores band J with an L1 SH dipole (DDGI-style), gathered from coarse emissivity and τ mips.
- Multiple scattering uses Hillaire's 1/(1−f_ms) term.
- Scattering switches off above 5 µm.
- The same probes give the starlight intensity U that drives DL07 IR emission, with an L_IR = L_abs check.

Validation ladder:
1. Pure absorption.
2. TRUST I slab.
3. Tuffs 2004 discs.
4. Pinte 2009.
5. Energy balance.

### (e) Observation (notes 16, 19)

- **Survey display.**
  - GZ2: asinh(αQx)/Q with Q = 3.5, α = 0.06, and g/r/i scales 1.000/1.176/1.818.
  - Legacy Surveys: g/r/z scales 6.0/3.4/2.2, Q = 20, m = 0.03.
  - Both apply Lupton's hue-preserving rule.
- **SDSS pipeline effects.**
  - Saturation is interpolated, so there are no bleed trails.
  - Sky subtraction with a 100″ median leaves dark moats around large galaxies (Blanton 2011).
  - The extended PSF falls as r⁻²·⁴⁹ out to 8′, with a reflection ring at about 25″ in g and r.
- **Artefacts.**
  - Ghosts sit at a per-filter polynomial offset from their source star (Euclid NISP model).
  - JWST has 6+2 spikes on V3 PA, with core and wing spikes rotated 30°, plus wisps and claws.
  - MIRI's cruciform belongs to the detector stage.
  - Satellite trails are defocused and double-peaked (Tyson 2020).
- **Detector.**
  - CTI uses Massey 2010's two trap species.
  - Bleed moves overflow charge to the nearest unfilled pixel along the column.
  - Cosmic rays: about 0.04 cm⁻²s⁻¹ on the ground, about 1 cm⁻²s⁻¹ in orbit.
  - H2RG noise follows Rauscher's components.
  - Drizzle correlated noise has a closed form.
- **Readback contract.** Every readback carries its pixel scale and flux unit. The current renderer writes bare float32, and the judges now refuse to score it without both.
- **Field content.** Survey-matched renders must include field stars and background galaxies. Embedding and visual judges see the whole stamp, so an empty field is a tell.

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
