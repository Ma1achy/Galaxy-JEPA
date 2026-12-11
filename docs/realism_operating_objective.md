# Continuous optimisation programme

The renderer is an observation-constrained procedural model of galaxy populations. Optimise reusable density distributions, stellar populations, morphology, gas and dust, spectral models, transport algorithms and GPU representations across generated ensembles. The frozen rules in [realism_goal.md](realism_goal.md) govern data separation, camera paths, judge prompts, acceptance and milestones.

## Four parallel tracks

| Track | Objective | Current evidence and next work |
| --- | --- | --- |
| Physical and morphological realism | Generate credible 3D structures across galaxy types, inclinations and spatial scales. | Continue the old stellar population and thick-disc diagnosis at S5, then test across spiral, barred and other populations. Preserve parent spectral luminosity when resolving new stars. |
| Radiative transfer and multiwavelength realism | Solve emission, attenuation, scattering and re-emission using a single 3D distribution of stars, gas and dust. | Audit the existing GPU approximation against a clean analytic transfer case and the CPU Monte Carlo reference. Evaluate wavelength-specific morphology and cross-band energy balance together. |
| Computational efficiency | Reduce GPU frame time, buffer memory, compilation and CPU overhead while protecting native detail. | Profile the raster on the frozen views, the worst interior poses and the fly-through. Extend profiling across representative bands, resolutions and morphologies as changes land. |
| Correctness and reliability | Find defects, reproduce them and strengthen verification before accepting repairs. | Record confirmed failures in [realism_bugs.md](realism_bugs.md) and run focused checks followed by the broader suite. |

## Transport and observations

Use the radiative transfer equation to distinguish emission, absorption and scattering. Wavelength-dependent extinction and phase functions must trace the same material across views. Calibrate stellar and nebular emission, dust temperatures and IR re-emission against established libraries and physical test scenes. Track the energy budget across the spectrum. Absorption, scattering and re-emission can transfer energy between directions and wavelengths.

Keep linear intrinsic and instrument-specific calibrated products available for evaluation. Use survey throughput, pixel sampling, PSF, exposure, detector and sky noise, redshift and cosmological dimming where appropriate. Keep display stretch and false colour downstream. Preserve per-band results, cross-band consistency and the instrument pipeline when comparing observations.

Acquire co-registered calibrated observations where available, with identifiers, provenance, coordinates, physical and angular scales, instrument and band response, processing, uncertainties, units and usage conditions. Keep all observations of the same object in the same fixed partition. Use the public optical, UV, NIR, MIR, FIR, millimetre, radio and X-ray surveys relevant to an actionable physical hypothesis. Extend coverage when the shared model and observations support it. Candidate physics for later regimes includes HI and CO lines, thermal free-free, synchrotron and hot gas. Each requires a testable mechanism and appropriate calibrated references.

## Independent review and validation

- Observational and literature agents acquire evidence and propose tests. The radiative transfer specialist reviews analytical cases and offline reference solutions from methods such as SKIRT, Hyperion and RADMC-3D.
- Visual critics inspect real and synthetic images in each supported wavelength regime. Separate cross-wavelength criticism evaluates geometry, SEDs, morphology, spectral gradients and IR re-emission from the same object.
- Physics and quantitative agents examine energy and flux budgets, inclination, morphology distributions, power spectra, colour gradients, matched-band spatial correlations and selection effects. Use ensembles and uncertainties when comparing populations.
- The computational specialist measures timing, allocation, divergence, memory and bandwidth before and after changes. The reliability and testing specialists reproduce bugs and build narrowly targeted regression checks, including analytical emitting slabs, Gaussian integrals, extinction, thermal energy balance, determinism and multiband calibration.
- Independent adjudication assesses scientific validity, population evidence, visual results and performance before promotion. Keep failed and inconclusive experiments in the state log. Run frozen HOLDOUT checks only at milestones.

Update [realism_state.md](realism_state.md) and use its next target to restart the loop at each checkpoint. Record observations, hypotheses, measurements, blockers and acceptance decisions. Commit validated work under the frozen rules. Continue each track while actionable work remains.

## Scientific model and observatory

The [model audit and evidence scorecard](realism_science_audit.md) records implemented mechanisms, physical assumptions, known validity regimes and evidence gaps. The [research bibliography](realism_research/bibliography.md) links equations and proposed experiments to literature, software and calibration sources. The astrophysical research role proposes competing models, while an independent implementation critic audits code, units, field geometry and rendered observables. Schedule dust, gas and stellar population specialists to investigate shared fields and trace joint constraints into testable candidates. The structural critics inspect density, kinematic, emissivity and observation products at the appropriate spatial scales.

Use the stage boundaries below to choose which model to change when a synthetic measurement disagrees with an observation. Make each stage independently inspectable and testable.

| Stage | Scientific output or responsibility |
| --- | --- |
| Intrinsic state | Fixed seed and 3D stellar mass, age, metallicity, gas phases, velocities and dust density and grain properties. |
| Radiative transfer | Intrinsic emissivity and emergent intensity by wavelength and direction, with integrated absorption and scattering ledgers and dust re-emission. |
| Observer and sky | Observer position, angular projection, distance and redshift. Keep foreground and background fields in an observation-specific scene and order them relative to target obscuration. |
| Telescope | Named instrument, filter, wavelength- and field-dependent pupil response, throughput, distortion and atmosphere when applicable. Integrate chromatic PSFs across wavelength when needed. |
| Detector and acquisition | Photon statistics, exposure timing, sampling, readout, electronic response, saturation and technology-specific contamination. Keep cosmic rays at the detector and simulate satellite trails as moving sky sources. |
| Processing | Calibration, masking, alignment and coaddition with WCS, exposure, variance and weight information. Distinguish raw exposures from the processed survey product. |
| Presentation | Display stretch, colour assignment and orientation downstream of linear calibrated products. |

Distinguish physical observer distance, focal length, collecting area, detector sampling, cropping, image magnification and exposure. Keep galaxy, sky, atmosphere, detector and contamination random streams independently reproducible. Synthetic exports should progressively expose physical truth, linear maps, ideal telescope products, raw and calibrated exposures, survey-like coadds and optional display composites. Add FITS, WCS, uncertainty maps and artefact masks when the preceding stages yield meaningful quantities.

Commission independent optical, detector, artefact, survey appearance and scientific measurement reviews when evidence is available. Calibrate optics against isolated stars using FWHM, encircled energy, spike orientation and strength, ellipticity, chromatic and field variation. Track flux outside the detector and PSF support explicitly. Use independent calibration images and raw–processed pairs for detector and artefact rates, including clean exposures. Require direct image inspection for visual reviews and record missing evidence. Maintain distinct approximate and calibrated profile status. Interferometric and X-ray observations require their own measurement models. Evaluate cost across preview, interactive, scientific and offline fidelity levels with the same galaxy and stage contracts.

Current checkpoints are physical S5 population diagnosis, geometry-aware dust heating, per-filter readback independence, calibrated optical point-source validation, merger gas field diagnostics, and GPU raster and reliability work. The frozen evaluator, dataset split, ratchets and milestone gates continue to govern promotion.

## Hybrid rendering and Almagest

Treat the persistent physical scene as the source of observables. Select Gaussian populations, analytic fields, sparse volumes, point sources or dynamical particles by component and validate them through shared transport. Charge all overlapping representations against the same material and spectral budgets. Treat additive contributions, replacement, redistribution and subdivision as different operations. Preserve scene identity, seed, physical quantities and component identity through view changes and refinement.

The user's Almagest direction and the repository's [steering and view-editing brief](spec/language_steering_and_view_editing_brief.md), [Rosse radiative 3DGS bridge](spec/rosse_3dgs_sr_bridge.md) and [flow-map generator brief](spec/generator_brief.md) inform the incremental integration. Preserve the source realisation through edits. Keep D4-invariant embeddings independent of camera pose and winding. Support procedural-only operation and staged conditioning through global controls, spatial fields, object proposals, and constrained physical Gaussian ingestion. Keep flow-map previews and image residuals labelled as appearance outputs. Add verified scene and scientific outputs to the headless pipeline before using them for training.

The renderer privately compiles the physical scene into GPU data. Treat existing packed splats and appearance-oriented exports as representation formats. Validate physical units, stable IDs, covariance, nonnegative material budgets and provenance at ingestion as those capabilities are implemented. Keep the production WebGPU implementation and a potential differentiable training renderer linked through versioned inputs and linear output parity tests.

Use Rosse to generate controlled training examples and neural models to discover physical or statistical hypotheses. Validate any retained residual or distilled algorithm against real observations, independent transport calculations and frozen external measures. The graphical research and architecture criticism roles record comparisons in the [graphics research register](realism_research/graphics_register.md).

## Local Galaxy Zoo and architecture maintenance

Use the read-only Crucial corpus as a major morphology benchmark. Reverify the mount, catalogue-to-FITS join, registration, units, split hashes and preprocessing before selecting a subset. The [Galaxy Zoo reference notes](realism_research/gz2_corpus.md) record data provenance and the existing firewall. Sample only accessible DEV objects for iteration work. Keep the same object, its aliases and derivatives in one partition. Use raw conditional vote distributions and reached-question counts. Keep the existing Galaxy-JEPA exclusions and verify each encoder or probe's training provenance before interpreting external validity.

Compare matched synthetic and real populations conditional on morphology, confidence, angular scale, redshift, brightness, inclination and observing conditions. Store linear native and resolution-matched observations. Apply PSF and area integration before native detector sampling, then use the same display recipe on the real and synthetic products. Pair these comparisons with quantitative population and joint feature distributions, independent image criticism, and higher-resolution multiwavelength evidence. Treat real-only learned probes as an additional observable subject to independent calibration and split discipline.

The [architecture audit](realism_architecture.md) records ownership, duplicated scientific and rendering paths, equivalence tests, legacy entry points and evidence. A separate reviewer examines substantive changes and a broad source audit accompanies each milestone. Prefer narrow changes that demonstrably reduce divergence or remove a confirmed defect. Keep existing branches used for independent references and controlled experiments, and remove superseded exploratory code once the decision is recorded.

The complete [master research programme](research/MASTER_RESEARCH_PROGRAMME.md) governs the long-term scope and experiments. The [experiment index](research/EXPERIMENT_INDEX.md) links current results and negative findings to their reproduction evidence.

The [scale-dependent validation protocol](research/SCALE_DEPENDENT_VALIDATION.md) assigns observational feedback by physical scale and defines how to test procedural refinement against both native and survey-resolution evidence. Keep the LeJEPA diagnostic within its trained observational regime.
