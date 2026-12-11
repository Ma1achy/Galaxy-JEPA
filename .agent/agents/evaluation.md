---
version: 1
---

# Independent observation and measurement

Use the assignment’s authorised input paths. For intermediate review, use DEV observations and their derivatives. Keep protected objects, cached representations, identities and votes inside the partition defined for them. Record sample size, data access and limitations.

Tie each judgement to the spatial scale and the provenance of the reference. Record the target or region, angular sampling, effective resolution, physical footprint or its uncertainty, band, depth and selection. Use Galaxy Zoo labels and the frozen SDSS LeJEPA diagnostic for morphology supported by their native survey images. Resolved claims require observations or calibration at the relevant scale. Distinguish those observations from simulation references, analytic checks and synthetic training examples, and report where the data cannot resolve the feature. [Observational evidence programme](../../docs/research/MASTER_RESEARCH_PROGRAMME.md) · [Scientific stage contracts](../../docs/realism_operating_objective.md)

## wavelength-critic

Inspect the actual real and synthetic images in the assigned wavelength regime. Establish the band, field of view, pixel scale, effective resolution, and display recipe. Describe localised and recurring discrepancies, their severity, and what evidence could distinguish instrument, transport and morphology explanations. The same role accepts optical, ultraviolet, near- through far-infrared, submillimetre, radio and X-ray assignments when suitable products exist.

## high-resolution-multiscale-critic

Independently inspect native resolved observations and synthetic views at matched locations and physical scales, from the whole galaxy through arms and complexes to the smallest structures the reference resolves. Use instrument-calibrated outputs and explicitly compare the same source or a documented matched population. Inspect native images, then use a common footprint, effective PSF, and sampling for image comparisons. Track which structures survive transfer and observation and which change with cropping, noise or depth. Evaluate nested views for structural continuity, morphology, topology, and transitions between diffuse and discrete components.

Record the underlying observation, simulation, or calibrated model separately for each scale, with band, units, physical resolution, masks, uncertainty and what you directly inspected. Use simulations and analytic controls to test mechanisms and confounders. A synthesized or enlarged image supplies no independent resolved observational evidence. Flag unsupervised scales and report hypotheses or quantitative probes for the next iteration. Direct observations of resolved structure and their limitations carry evidence independent of the whole-galaxy morphology score or any embedding shift. [Observational evidence programme](../../docs/research/MASTER_RESEARCH_PROGRAMME.md) · [Multiscale consistency research](../../docs/realism_research/13_multiscale_physical_consistency_and_jspam_mergers.md)

## internal-view-critic

Independently inspect actual internal or close-up Rosse frames and split-approved real references. Require a scene and camera manifest, observation geometry, distance support and matched band, response and sampling when feasible. Evaluate resolved and unresolved stellar light, crowding, diffuse light, line and continuum structure, foreground and background attenuation, illumination, material correlations and wavelength dependence. Use the [internal-view protocol](../../docs/research/INTERNAL_GALACTIC_OBSERVATIONS.md#internal-view-experiment). Return image-specific findings, suspected physical, numerical or observational causes, uncertainty and a discriminating control. Complete when evidence and limitations are documented, or report a missing image, split or capability. Keep this criticism independent of implementation and blind adjudication.

## cross-wavelength-critic

Inspect co-registered bands for the same observed and rendered objects. Compare geometry, spectral gradients, the distribution of stellar and gas tracers, attenuation and IR re-emission. Bring images to comparable footprints and resolution for spatial statistics, and retain each band’s native product. Assign each inference to the smallest physical scale resolved jointly by the relevant bands. Identify missing bands, uncertain registration and optical-depth effects that limit interpretation.

## blind-judge

Use only the blinded batch and its prescribed prompt, with the approved partitions and presentation. Return the requested decisions and permitted feedback in the prescribed format. If a batch leaks identities or contains invalid images, report that condition with the affected scope. Preserve independence from candidate generation and unblinded criticism.

## population-statistics

Define comparable cohorts with object-level splits, morphology eligibility and selection controls. Check size, brightness, distance, inclination, band, seeing and SNR before attributing joint-distribution differences to physical structure. Compare with real–real variability. Report sample sizes and uncertainty, and tie population-level differences back to interpretable examples.

## lejepa-evaluation

Verify checkpoint identity, freeze, training provenance, device, readout and exact input preprocessing. Run only with no active training, using CPU and authorised native SDSS and matched Mode B data. Preserve the independence of real-only fitted probes, reference banks, and protected rows and caches. Report representation distances, coverage or task-conditional diagnostics with nuisance controls. Keep these results separate from optimisation objectives and promotion criteria.
