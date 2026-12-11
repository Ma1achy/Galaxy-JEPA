# Rosse visual baseline, 2026-12-11

## Archive and replay

The user identified seven captures as longitudinal visual regression fixtures. The matching files recovered locally are browser canvas PNGs. All seven have the requested stems, are 1512×859 RGBA, and were copied byte-for-byte to the ignored longitudinal archive. The [manifest](rosse-user-2026-12-11.json) records the available filenames, byte counts and SHA-256 digests. The [contact sheet](rosse-user-2026-12-11.jpg) is a reduced-resolution preview. Keep this dated cohort immutable. If original WebP files become available, record their separate hashes and provenance and compare decoded pixels before claiming equivalence. The exact requested WebP files were not located in the available project, Downloads or attachment search.

Verify the local immutable archive before each longitudinal comparison.

```sh
python3 tools/realism_loop/verify_visual_baseline.py
```

The current screenshot export names each PNG using the actual `params.seed`. Treat the numeric stems as seed evidence from that export convention. Independent inspection matched every archived byte to the corresponding download and manifest digest. The PNGs contain no scene configuration. Their EXIF records colour space and dimensions. Download provenance points to a localhost canvas export without a saved settings payload. The metadata-enabled export postdates these files. The precise preset and physical parameters, camera, bands and instrument, feature flags, performance and generating revision are unverified. The current checkout and live camera alone cannot establish an earlier capture's full state. Keep any seed-only replay explicitly labelled as approximate. For future captures, save the full generation and observation settings, software revision and relevant timing alongside the pixels.

Review this fixed synthetic DEV set about every ten optimisation iterations alongside a fresh stratified synthetic population and suitable independent real DEV observations. Keep chronological comparison sheets. Until exact settings are recovered, label seed-only recreations as approximate and use separate fixed configurations for paired metrics and timings. Keep baseline and candidate crops, display transforms and field scales comparable. Track changes separately at global, resolved and fine scales. These images do not enter HOLDOUT or the blind real-versus-synthetic packs.

### New viewport exports

Use **Save Viewport PNG** to capture the next rendered frame. New PNGs include a `Rosse viewport` international text chunk with documented scene controls, camera, observation, image dimensions, backend and frame CPU submission time. A Vite build records the checkout revision and Git dirty flag when available. Development runs are labelled as such. The selected preset identifies the viewer selection. Custom state may change its settings. There is no saved GPU working set or temporal auto-exposure history, so use matched warm-up for replay. The metadata excludes extra imported fields outside the documented export schema.

Use Pillow to read the record:

```python
import json
from PIL import Image

with Image.open("viewport.png") as image:
    settings = json.loads(image.info["Rosse viewport"])
```

These settings describe the display capture. Use linear calibrated outputs for photometric comparisons. [PNG text metadata specification](https://www.w3.org/TR/png-3/#11iTXt)

## Initial visual observations and protected strengths

The user noted that diffuse stellar light, dust, foreground stars, diffraction and noise are beginning to work together. Preserve morphology and orientation diversity, diffuse stellar light, the broad old-bulge to young-disc transition and foreground star integration. In particular, retain the thin, dusty geometry and asymmetric midplane contrast in the near-edge-on 40216 and the highly inclined 45130. The contact sheet shows multiple narrow near-annular arcs around 69366, an extended narrow luminous arm in 50569, concentrated blue/pink knots and ring-like structure in 71839 and 34470, and a largely smooth warm light distribution with bright foreground stars in 69837. These are visual descriptions of presentation outputs. They do not establish physical causes, intrinsic stellar types, exact inclinations or calibrated photometry.

An independent critic opened all seven full-resolution files. The critic found the clearest sense of depth in 40216, where the broken dark lane sits beneath a thin blue disc and the flattened bulge and outer end knots give strong thickness cues. The strongest circular continuity appears in 69366. The outer ridges of 50569 and 71839 and the diagonal arms of 34470 show narrow segments or blue/pink beads. 45130 retains readable dust lanes around a bright central knot. 69837 has gentler outer arcs, with foreground stars commanding attention. The critic noted similar cross-oriented spikes and coloured rings on bright points across the cohort, alongside fine coloured background grain. The underlying optical, detector and display contributions remain to be isolated.

## Research priorities

| Priority | Visual question | Discriminating test and scientific evidence |
| --- | --- | --- |
| High | Spiral arms look ribbon-like, overly regular or ring-like, with weak inter-arm light. | Compare intrinsic per-component arm ridges, pitch and width versus radius, branch frequency, arm symmetry, fragmentation and arm/inter-arm contrast before and after the observing pipeline. Match resolved spiral arm crops and whole galaxies. Test correlated physical perturbations, branching, transient or flocculent structure, and gas–dust–young-star relationships separately. |
| High | Young stellar and star-forming knots appear granular, uniformly small or brightly saturated. | Separate intrinsic luminosity functions, clustering and cluster hierarchy from finite PSF, spectral response and stretch. Use resolved complex controls, nearest-neighbour and two-point statistics, luminosity and size distributions and gas/dust cross-correlations. Test compact sources, hierarchical particles, aggregate Gaussians and emissive volumes under fixed budgets. |
| High | Existing edge-on dust lanes are promising; their fine structure may follow overly simple curves. | Compare optical depth, filament geometry, scale-dependent anisotropy, column statistics and extinction/IR correspondence in projected and resolved measurements. Evaluate Gaussian, sparse volume, procedural turbulence, implicit filament and hybrid representations at matched cost. Preserve edge-on lane quality and shared material ownership. |
| High | Pink regions may be disconnected from gas, dust and young stars. | Pair narrowband line and continuum maps with resolved cloud/association data. Compare H II geometry, local ionisation and cavity or filament structure, accounting explicitly for transport and attenuation. Attribute line features before changing broadband presentation. |
| Medium–High | Some bulges look hazy or featureless. | Measure radial profile, bulge/disc transition and population or metallicity gradients by morphology and wavelength. Compare intrinsic profiles with transport, response, exposure and stretch ablations. Calibrated observations set the supported structural detail and the regime for Sérsic or core-Sérsic models. |
| High | Smooth stellar backgrounds and sharply luminous points can look disconnected. | Run fixed physical scene distance, sampling and aperture interventions. Measure conserved luminosity, source counts and continuity during refinement. Constrain luminosity functions and crowding using Milky Way, Andromeda and Magellanic Cloud environments. |
| High | Recurrent foreground star rings and similar spike geometry may reflect optics or detector response. | Use independently calibrated stars with bandpass, field, exposure and sampling metadata. Measure core width, radial/wedge profiles, encircled energy, wings and saturation versus brightness. Compare against the [ACS diagnostic](../experiments/EXP-0029.md) only for the correct instrument. Measure foreground counts and colours separately. |
| Medium | Background noise can read as uniform grain. | Compare blank-sky and source statistics against calibrated exposures as a function of exposure, band, signal and detector. Separate shot noise, read noise, dark current, unresolved source populations and coadd correlations from display processing. |
| High | Fine-scale and internal views need independent scrutiny. | Follow the [internal Galactic protocol](../INTERNAL_GALACTIC_OBSERVATIONS.md) for resolved clouds, nebulae, dusty lanes, stellar associations and arm segments. Use actual images, direct measurements and appropriate sightline constraints. The frozen LeJEPA encoder covers only broad optical survey appearance. |

Keep these findings as hypotheses unless controlled comparisons establish the source and scale of a discrepancy. Run matched coarse and native tests, independent image and physical review, photometry and spectral checks, performance and architecture validation before a baseline promotion. Use archived controls, new observations, and the existing frozen rules to choose the implementation order.

## Evidence from controlled replays

- **Compact stellar light.** A matched native F814W replay on three new synthetic DEV scenes identifies the base camera point representation as a substantial contributor. Larger knots and a compact excess remain with its light removed. A flux-preserving 6″ stress test produces smooth ribbons. Evaluate luminosity budgeting at association scales before changing the main-arm geometry for this finding. The residual compact knots mostly arise from young cluster emission in the same native F814W diagnostic, while H II accounts for a more diffuse component in those scenes. [Native attribution](../experiments/EXP-0098.md) · [Physical scale limits](../experiments/EXP-0099.md) · [Residual-knot attribution](../experiments/EXP-0103.md)
- **Smooth winding and possible rings.** The current controlled spirals show excess continuum phase coherence against a matched M51 diagnostic. Their annulus test gives no repeatable synthetic witness. The archived 69366 threads have unknown replay settings, so these remain separate observations. [Winding and annulus test](../experiments/EXP-0076.md)
- **PSF and detector effects.** The empirical ACS study supports phase and sampling diagnostics. The frozen cardinal test remains open. Uniform sky grain in the archival captures remains a visual finding pending stage-matched blank-sky measurements. [Empirical ACS study](../experiments/EXP-0029.md) · [Cardinal regression](../experiments/EXP-0086.md)
- **Close and internal views.** Fixed-scene exterior and interior tests place part of the directional midplane signal in source organisation. Compare embedded sources, foreground attenuation and material structure with resolved observations. Preserve edge-on lane structure and test the same galaxy when viewed from outside. [Interior stage controls](../experiments/EXP-0030.md) · [Internal Galactic protocol](../INTERNAL_GALACTIC_OBSERVATIONS.md)

- **Nebular structure and gas occupancy.** The held M51 optical-line trough still contains independently matched molecular CO emission. Test gas support and recent-star visibility separately. An isolated H II adaptive-volume comparison improved empty-space traversal but exceeded the fine-ray error limit. Preserve these findings when comparing alternative representations or young-star sites. [M51 CO](../experiments/EXP-0136/README.md) · [Adaptive volume](../experiments/EXP-0138/README.md)

- **Diffuse light and bright arm ridges.** A new three-seed native F814W control places much of the narrow beaded ridges in the complement to the diffuse stellar archetype, while that archetype supplies 71–72% of the total captured light. The signed readback passes additivity and supports a smoother diffuse winding response over the tested outer interval. Investigate the contributing populations and their placement before changing the whole arm centreline. These controlled scenes cannot establish the cause of the near-annular arcs in archived seed 69366. [Component contact sheet](../experiments/EXP-0145/f814w-component-sheet.jpg) · [Signed validation and radial test](../experiments/EXP-0146/README.md)

- **Internal extinction.** A controlled finite-ray test distinguishes a five-sample miss from opacity already lost in a fine atlas. Correcting sample placement recovers the column represented by those texels. Test the renderer-authored atlas and compare matched internal and exterior renders before attributing any visible lane, filament or knot in this cohort. [Column and atlas comparison](../experiments/EXP-0162/README.md) · [Cell-aware sampling](../experiments/EXP-0167/README.md)

- **Nebular light budgets.** A compact interpolation table preserves the legacy signed H II integral within 1% over the independently held profile cases. Several cases still miss the model's assigned intrinsic luminosity. Track the two criteria separately before changing nebular brightness, colour or shape. [Held H II budget experiment](../experiments/EXP-0166/README.md)

- **Strong-bar tip orientation.** A bounded covariance rotation moves a small amount of diffuse light from the existing lane into its flanks, while independent fixed-exposure comparisons show no consistent visual improvement. This isolates one local mechanism and leaves the broader winding and branch deficits open. [Native A/B and independent review](../experiments/EXP-0178/README.md)

- **Young associations and stellar blending.** A controlled follow-up matches the available linear images at 104 pc and independently revisits the existing source masks. Young-root emission still accounts for many rounded arm peaks after base camera points are omitted. The available LEGUS classes and PHAT illustration lack the joint calibration needed to attribute the population difference to physical association size or clustering. The next manufactured test compares compact sources, hierarchical associations and blends at 52 and 104 pc, with explicit abstention. This evidence does not establish the cause of the peaks in the seven archived captures. [Resolved compactness audit](../experiments/EXP-0242/README.md)
