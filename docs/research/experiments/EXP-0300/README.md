# EXP-0300 · Camera-base source ledger

**Decision: Source-level explanation for the fixed outer trough.** In the held EXP-0299 Antennae analogue, camera-base relocation removes the concentration of young point-source light from one primary-host gas donor annulus. The change is present with unit weights and grows with intrinsic luminosity weighting. This experiment uses archived synthetic frames and CPU replay.

## Identity and support

The instrumented CPU producer regenerates both 26,000-row packed camera-base arrays with the exact SHA-256 values from the EXP-0299 native receipt. All IDs 200000–225999 are sequential and paired. All packed non-position words, macro and residual hashes, source counts, donor assignments and material luminosities match across arms. The added observer records actual gas donor indices without changing packed output bytes. Of 9,845 gas-assigned rows, 9,258 change positions: 4,667 from the primary host and 4,591 from its companion. The selected experiment camera had no dynamic octree sources. No protected observations, GPU requests, renderer mutations or acceptance runs were made.

The exact literal camera and EXP-0299 lower-host deprojection retain the same 404 strict-footprint rays over five sectors and exclude pressure tiles 41, 69, 71 and 713. The primary radius remains 179.7233252584 px. For radiance comparisons the centre has offsets −1, 0 and +1 px, and shoulders have ±5–9 px offsets. The separately reported matched source-centre memberships use a ±1.5 px centre and absolute 4.5–9.5 px shoulders. Those are hard geometric bins with the nearest inherited admissible angular ray. The detector-footprint ledger is a separate luminosity-weighted measure.

## Findings

- All 105 moved sources with a nonzero reconstructed aperture contribution in either window belong to a single primary-host gas donor radius, \(r_0/r_d=4.9222025871\). At that radius, 104 source IDs touch at least one centre sample and 87 touch at least one shoulder sample across the two states. Other donor radii and companion sources contribute no changed aperture signal in either fixed window.
- Of the 67 moved source centres initially in the geometric centre band, 7 stay, 19 enter the shoulder bands, and 41 end elsewhere. Four sources enter the centre from elsewhere. Centre source count therefore falls from 67 to 11, and its packed summed luminosity from 20.030 to 1.909 in the writer's units of \(10^6 L_{\odot,r}\). The shoulder count rises from 2 to 31. The 31 final sources comprise the 19 centre departures and 12 arrivals from outside both legacy windows.
- In the full fixed centre aperture calculation, including static sources in the denominator, the base-stellar prediction falls 53.5% with unit weights and 74.1% when weighted by packed intrinsic luminosity. The approximate spectral centre loss is 73.8–74.1% across the three bands. The highest intrinsic-luminosity decile among all moved rows accounts for 71.1% of the aperture-weighted packed centre loss. The four fixed young age strata each show centre loss in packed luminosity. Redistribution involves many sources with disproportionate weight in a bright minority.
- Both the measured native camera-only residual and the CPU aperture estimate dim the centre and brighten the shoulders. Native mean linear centre changes in F814W, F657N and F555W are −0.01526, −0.01199 and −0.01147 in the archived raster units, while shoulder changes are +0.00211, +0.00194 and +0.00220. The full local ±10 px CPU-versus-native signed sample correlation in these three bands is 0.952, 0.926 and 0.902. Sector ledgers are preserved individually. Their centre signal is uneven. For example, sectors 6 and 7 have 92.6% and 82.1% packed aperture-luminosity reductions, versus 58.1% in sector 5.
- The source-only prediction does not close the observed absolute flux budget. It overestimates the magnitudes of the three centre mean residuals in this case, and its standalone median log contrast is dominated by sparse empty samples. The fixed native mean signs and radial pattern support a position redistribution. Neither absolute source-only log contrast nor its synthetic colours should be interpreted as calibrated photometry.

## Approximation and checks

This model uses the actual pinned orthographic geometry, an analytic erf version of the renderer's 0.13 px² point aperture and 1.85 px support radius, and the code-replayed stellar colour lookup. Approximate spectral cull retains all 26,000 rows. The native LUT hash remains `112d72f1…533af`, while the replay LUT is `64539b7e…433c3`, as in EXP-0291. Source-only spectra are approximate. The independent unit and decoded luminosity ledgers do not depend on this LUT. The model omits foreground extinction, depth ordering, other native source populations, and per-tile source admission and rescaling. Source weights and recovered unaffected-camera identities are exact packed data. Their attribution to reconstructed detector cells is an optically thin approximation.

The paired camera projection round-trips through the deprojection basis. For fully inside-screen sources the summed truncated aperture is within 0.2% of one. The per-source sparse aperture ledger sums to its directly reconstructed image on both windows. Separately sampled SciPy native image means agree with the sparse stencils in all sectors and windows. The fixed native log contrast agrees with the frozen EXP-0299 results. A fresh complete ledger and figure replay retained all expected values.

The next scientific experiment should test whether radial source occupancy and age/luminosity covariance remain plausible across independent merger phases, viewing angles, and resolved star-forming DEV images. This single fixture identifies an annular placement mechanism but is insufficient to choose a new rendering model or calibrate a population.

## Replay

The corresponding two EXP-0299 native raster files stay in the original capture directory and are verified by the pinned receipt. The portable packet includes the packed source rows, donor sidecar, optional CPU LUT approximation, camera and raw checksum provenance, executable CPU witness, ledger, and source observer diff. The renderer and shader source hashes are copied from the exact predecessor. To regenerate the packed source artefacts, copy EXP-0299's `web/src`, apply `donor-observer.patch`, and rebuild `capture.ts` with esbuild, targeting Node CJS. No instrumented renderer is required.

```sh
node capture.cjs > capture.json
python -B ledger.py /path/to/exp0299/capture
python -B figure.py
```

The verified portable packet is retained in the ignored Iteration 16 `EXP-0300/` directory. SHA-256 for `EXP-0300-source-ledger.tar.gz` is `a9ccf9e8df74d47988c389685faae80812a487c37162fa159e4243d233090bb9`. Reproduce in the unpacked packet with the exact archived EXP-0299 captures. [Signed source and native profile comparison](outer-source-ledger.png)
