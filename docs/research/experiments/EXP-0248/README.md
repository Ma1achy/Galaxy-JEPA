# EXP-0248 · Footprint ranking improves sparse transport while a shared prefix closes the held gap

At the same 22% emitter cap, footprint and overlap ranking raised the number of cases within 1% relative detector L1 from 2/48 to 13/48. It did not support a general sparse correction. The isolated shared optical-depth prefix with 0.10 depth samples passed all 48 held cases, with 0.802% worst error. This is a manufactured CPU result without GPU, observed fields or renderer changes.

## Independent controls and preregistration

The frozen generator establishes four calibration and twelve fresh held scenes across diffuse-low, optically thick compact, mixed and competing tilted regimes. Each is tested in crossing and fixed-order geometry from both observer signs. The declared allocation uses seed offset modulo four, and these chosen odd offsets produce three or five opacity owners. This campaign therefore does not establish separate results for exactly two or four owners. Every scene has a separately seeded set of 142 positive source luminosities, untouched by selection and identical across its branches and views. Full clear-scene hashes and per-source sum witnesses agree within each scene. The full screen transmission hash is fixed between branches at each observer direction. No held EXP-0245 scenes or measured outcomes entered case generation or selection.

The reference sums every finite Gaussian veil column at each shared emitter depth, exponentiates the sum and then integrates it. Held 96/160-node agreement is better than 3.79e−10 relative detector ROI L1. Independent analytical covariance-ray checks agree within 9.33e−15 absolute τ. Source-view and instrument support are fixed for every comparison. The ranking score sees the whole projected emitter footprint through five fixed sky probes and independently assigned positive source luminosity, not the detector ROI or reference residual. A second score also discounts near areas already shadowed by the other veils. The overlap score minimized worst 22%-cap calibration error, 7.54% versus 9.10%, and was frozen before the twelve held scenes ran. Even the selected calibration result was above 1%.

The sparse method replaces at most two foreground owner terms per emitter and uses the same joint five-depth-node execution as before. The shared method stores the finite sum of optical depth at each illuminated sky cell and each depth node. It uses linear interpolation of summed optical depth before exponentiation and a five-point shared emitter-depth quadrature. Each veil contributes once to the representation. From dense 33-plane to coarse 9-plane, the depth range is fixed and no emitter quadrature sample leaves it.

## Held error and corrected work

| Diagnostic | Cases within 1% | Median / worst held L1 | Relative owner-column work |
| --- | ---: | ---: | ---: |
| Historical centre order | 0/48 | 6.30% / 50.05% | Centre routing only |
| Prior sparse rank, 22% emitter cap | 2/48 | 2.93% / 27.49% | 8.6% median owner nodes, plus old ranking |
| Footprint overlap rank, 22% | 13/48 | 1.70% / 9.50% | 8.7% median owner nodes, plus footprint ranking |
| Footprint overlap rank, 40% | 24/48 | 0.99% / 7.24% | 15.8% median owner nodes, plus footprint ranking |
| Footprint overlap rank, 70% | 33/48 | 0.53% / 2.43% | 27.9% median owner nodes, plus footprint ranking |
| Footprint overlap rank, 100% | 36/48 | 0.51% / 2.31% | 40.0% median owner nodes, plus footprint ranking |
| Shared prefix Δz=0.10 | 48/48 | 0.36% / 0.80% | 52.1% direct owner-node equivalent, plus lookup |
| Shared prefix Δz=0.20 | 6/48 | 1.38% / 3.97% | 26.8% direct owner-node equivalent, plus lookup |
| Shared prefix Δz=0.40 | 0/48 | 5.83% / 13.11% | 14.2% direct owner-node equivalent, plus lookup |
| Direct all-owner five-node | 48/48 | 0.0001% / 0.2341% | 100% direct owner nodes |

Work ratios divide by all-owner five-node evaluations across actual nonzero emitter footprints and are neither GPU latency nor interchangeable counts. The sparse 22% method uses 4,260–7,100 five-probe ranking point/sign/owner evaluations rather than 852–1,420 in the old centroid score. Those ranking evaluations are computed for a scene branch jointly across both sightline directions. The shared prefix separately uses 298,287–497,145 opacity-owner column evaluations per 33-plane construction and 190,990 emitter-node interpolations and exponentiations per capture. That is a much larger absolute workload than the sparse small-cap arm, despite better error and lower column work than direct finite evaluation in this footprint. An atlas allocation, reuse, bandwidth and update budget would have to be measured separately. These ratios alone cannot choose between policy variants for production.

At increasing emitter caps the sparse error flattens with two terms per owner. The residual 2.31% worst even when all emitters are selected shows that this particular two-term representation is insufficient. It does not prove that every possible sparse selection needs all terms. The shared total prefix is the only evaluated bounded representation that passes the whole manufactured family and uses fewer direct owner-column evaluations than fully repeated five-node transfer. It applies to every luminous emitter node, including those behind several veils. The scene-specific coarse depth spacing is not a general transport guarantee for thinner structures, other angles, wavelengths, native precision, or footprints.

## Replay

Run sh replay.sh GALAXY_JEPA_ROOT ROSSE_SPLAT_WORKTREE EXP0241_PACKAGE_DIR EXP0245_PACKAGE_DIR. The named earlier experiment supplies the checked analytic and detector helpers and its frozen transport rationale. The replay regenerates the complete determinate report without browser, network or GPU. Append an optional raw path to sweep.py only to regenerate manufactured detector images. The compact manifest includes the inspected operation/accuracy plot and omits private manufactured image arrays. The prior observational DF2 conclusion remains unsupported.
