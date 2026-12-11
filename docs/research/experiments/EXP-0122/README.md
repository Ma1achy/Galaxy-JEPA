# EXP-0122 · Eligibility of synthetic H II centres for the M61 comparison

## What the inputs can establish

The adopted EXP-0067 archived F657N probe zeroes the stellar continuum coefficient for one band. It leaves the model's tabulated nebular signal, the placement of several emitter classes, transfer and raster readback in place. It does not encode emitter identities, object boundaries or MUSE-style emission-line detections. The EXP-0118 direct traces identified negative signed pre-readback emission and non-additivity after clipping. Its relative split errors of 4.12e−5 to 1.52e−4 and 24 sampled pre-clamp residuals belong to another experiment at different poses. They give no pointwise or detection bound for these archived planes. Here only their byte hashes were read. No raster peaks, clipped signal, or signed differences were scored.

The CPU exporter verifies all 51 EXP-0067 source manifest entries before invoking the exact archived spiral generator in Node. Its full packed buffers match the independent EXP-0079 packed witnesses for all three seeds. Each seed yields **704 unique macro H II generator centres**. Each row is emitted once as packed CLUMP/HII_NEBULA from the archived H II subsystem and has its own 50000-series seed identifier, position, oriented kernel and capture projection. The kind-2 giant anchors (295, 313, 294) match centres inside those sets. A size and activation criterion registers that subset for deeper refinement. Counting anchors as additional objects would double-count parents, and treating the subset as the catalogue would drop other physical model centres. LOD components and young-association roots are separate representations and are excluded. A macro primitive's centre is an authored generator coordinate. Its relation to a detected H II region, any internal fragmentation and the offset of a post-transfer Hα centroid are unverified.

## Common geometry and beam-scale diagnostic

The EXP-0119 control retains 1,066 ESO MUSE Hα-weighted, triple-star-forming-BPT centroids after optical footprint, quality and 2.34″ margin tests. The M61 distance (17.0 Mpc), inclination (23.5°) and PA (312.4°) follow the existing observation. The nominal copt MUSE FWHM is 0.78″ or 64.3 pc. The input raster's 0.305″ sampling at its adopted scene scale is 12.69 pc/px. An added 64.3 pc Gaussian would span about 5.1 archived pixels, but smoothing cannot turn a spectral plane into a catalogue of identified objects. [ESO catalogue and detection method](https://www.eso.org/rm/api/v1/public/releaseDescriptions/235) · [ESO PHANGS–MUSE cube products](https://www.eso.org/rm/api/v1/public/releaseDescriptions/184) · [M61 geometry](https://doi.org/10.1051/0004-6361/202555751)

The synthetic geometry is first reproduced in the original 22° orthographic capture with full heights. It is then projected and re-deprojected through the M61-facing geometry to apply the same 65″ spherical aperture and optical quality margin as the observed centroids. Apply the same deprojected radial windows, 2.7–5.0 and 3.8–5.0 kpc. Compare 16 uniformly spaced rotations with predetermined phase steps (22.5°) because the synthetic arm phase need not align with real mask holes. The observational support lacks a verified MUSE pixel mask. Adopt the EXP-0067 prior of 3.7 kpc per disc scale and bracket it with 3.3 and 4.1 kpc. Native full-height versus planar projection shifts the synthetic macro centres by about 17–18 pc median.

| Input in common 3.8–5.0 kpc annulus | Retained centres | Median nearest neighbour in sky plane | Fraction with neighbour below 64.3 pc |
| --- | ---: | ---: | ---: |
| M61 all qualified centroids | 420 | 148 pc | 0% |
| M61 arm-labelled subset | 292 | 149 pc | 0% |
| M61 bright-cut subset, log corrected Hα luminosity ≥38.5 | 115 | 187 pc | 0% |
| Seed 7, 3.7 kpc per disc scale | 30–49 | 65–180 pc | 10–50% |
| Seed 628, 3.7 kpc per disc scale | 81–104 | 38–55 pc | 56–69% |
| Seed 941, 3.7 kpc per disc scale | 74–159 | 22–42 pc | 74–87% |

Synthetic ranges run over the fixed phase rotations. The figure shows one rotation for each seed. M61's gold points are arm-labelled and blue points carry other labels. Markers show coordinates at a constant display size, with no representation of source area or fitted beam.

The matched kernel audit uses the projected covariance of each 3D oriented Gaussian and adds the 64.3 pc Gaussian in quadrature. Median geometric FWHM across all macro H II emitters rises from 111–124 pc intrinsic to 135–144 pc convolved. This is a kernel scale, distinct from a thresholded observational mask diameter. Rotations shift the number and local density of synthetic centres near optical holes, and the scale prior shifts the radial selection substantially. The one- and two-beam proximity graphs in `report.json` simply join centres closer than the stated threshold. Their connected groups can chain across sources. They are a blend-sensitivity diagnostic and have no HIIphot calibration.

## Eligibility decision

This is a useful representation check and an exact source-centre export. It does not support an observed spiral density, region count, clustering or renderer score. The MUSE catalogue's background, masks, selection and deblending operate on emitters with different contrast, shape and environment. The macro set has no matched selection probability, segmentation shape or calibrated relation from tabulated F657N to observed Hα luminosity. Changing the observed luminosity cut alone shifts the nearest-neighbour statistic. In two seeds, many generated centres lie within one nominal beam of another even before allowing for the substantial source kernels. A same-operator comparison needs true line-only source accounting with an independent signed-readback bound, an approved valid-spaxel and noise model, and the same detection, segmentation and classification applied to all images. Geometry remains informative without inferring how many pooled sources a survey detects.

## Replay

Run `./replay.sh /path/to/Galaxy-JEPA /path/to/EXP-0067/control/web /path/to/EXP-0119-replay [/path/to/s0-splats]`. The archived control directory is the staged EXP-0067 source matching revision `68d853219578c5ef6c182ada7435e2d3188abbd9` and the SHA manifest, with its existing Node dependencies. The Python environment requires AstroPy, SciPy, NumPy and Matplotlib. The run does not launch a browser or a GPU. The original rasters and M61 raw catalogue stay in their local stores, and the new `centres.json` evidence stays in scratch. Input and export hashes are recorded in the measured report. Validate the lightweight outputs using `shasum -a 256 -c manifest.sha256`.
