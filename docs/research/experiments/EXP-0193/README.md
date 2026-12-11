# EXP-0193 · Native GS-04 LOD moment isolation

**Decision:** confirmed two stock numerical failures and closure on these fixtures in a separately compiled local overlay. No production or photorealism acceptance.

The probe executes the real native WGSL compute entry in 64-byte ABI records. Apart from the two production import substitutions, neither shader is instrumented. Stock is from verified Git revision 3e098556350c4d808240123d51350f15191a311d. The inherited overlay LOD module and transitive shader dependencies were copied once, locked read-only, hashed and evaluated separately. Source snapshots, fully resolved shader strings, fixture and output bytes are reproducible from the archive. The stock files come from Git objects. The experiment does not route the remaining inherited overlay through a production frame.

Both products repeated byte-exactly in separate browser contexts/devices. Both zero-task dispatches reproduce all uploaded bytes. Four uniformly weighted ordinary child records are bitwise identical across products. The harness exercises a nonzero task offset, a wrapping slot allocation, level bits and deterministic IDs. Eleven parent or guard records per split are byte-identical to the inputs. Spectral payloads and child scales match the declared fixture invariants. The independent float64 oracle recovers mathematical softplus luminosities, rotated covariance using SciPy, independently computed PCG shares, and optical proxy quantities from actual packed bytes.

For child weights wᵢ, let μ be the normalized weighted child centre and Σᵢ be each child internal covariance. The mixture covariance sums weighted Σᵢ plus the weighted outer product of displacement from μ. This checks spatial covariance without reusing the shader's tetrahedral formulas.

| Fixture | Stock relative luminosity error | Stock relative covariance error | Overlay relative luminosity error | Overlay relative covariance error |
| --- | ---: | ---: | ---: | ---: |
| Uniform control | +8.52e-8 | 4.38e-8 | +8.52e-8 | 4.38e-8 |
| Young disc | +2.45e-7 | 1.6879e-2 | +2.45e-7 | 1.53e-8 |
| H II clump | +8.96e-7 | 9.9417e-3 | +8.96e-7 | 1.33e-7 |
| Rotated dust | −8.56e-7 | 1.2488e-2 | −8.56e-7 | 7.00e-8 |
| Faint clump | +2.1457e+4 | 9.81e-8 | +2.90e-6 | 9.71e-8 |
| Thick dust, permuted axes | +2.63e-6 | 3.3973e-4 | +2.63e-6 | 1.27e-7 |

The normalized luminosity centroid error of the stock faint case is 0.09747 largest parent sigma. All other fixtures and the overlay remain below 4.96e-7 in that measure. Stock emits four equal floored children despite intended unequal weights 0.194, 0.196, 0.284 and 0.326. Its decoded faint covariance passes accidentally under these equalized weights. Evaluating the actual stock centres with independently reproduced intended shares exposes a 2.5623% discrepancy. Overlay faint centre error is 2.96e-7 parent sigma, and apparent per-child weights differ from intended fractions by at most 1.62e-7.

Stock applies independent axis yaws to rotated dust (up to 0.10617 rad in the main dust fixture). Overlay keeps the parent axes and removes automatic microdetail increases. For example, the main dust parent detail 0.75 becomes 0.81006 in stock and remains 0.75 in the overlay. That is a separate appearance-relevant change. This experiment covers Gaussian moments and the packed payload only.

## Optical-depth budget and sentinel

The optical-volume proxy is τ × (σₓσᵧσ_z)/min(σ). Its sum conservation is separate from the luminosity-weighted moments. Both builds give exactly the same decoded binary16 depth values. Proxy relative errors are +1.294e-4 for H II, −5.558e-5 for main dust and −1.886e-4 for the thick axis-permuted dust. Raw unweighted depth sums are about 1.449–1.468 times parent depth as projected areas shrink. These values are consistent with the tested packing budget. They leave directional columns, attenuation, scattering, texture and observed transmission unvalidated. With optical weights, H II relative covariance reaches 3.07e-5 in the overlay because partial optical weights are quantized to binary16. The preregistered geometry tolerances use luminosity weighting and the independent optical proxy gate is on its total.

The manufactured faint root explicitly encodes 2e-10 as log amplitude −22.33270, bypassing the writer. The canonical writer would instead encode every supplied amplitude at or below 1e-9 as the sentinel −22, whose mathematical softplus is 2.78947e-10. In the ordinary cull shader of both products, log amplitude below −16 yields exactly zero band flux before selecting the stellar or dust LUT. The extinction flag and depth remain separately evaluated, so a zero-flux primitive with sufficient optical depth can still enter as an absorber. Stock split children of the manufactured root read back at log amplitude −13.74516 each, mathematical intrinsic total 4.291534e-6. That encoding clears the band-LUT amplitude threshold. The overlay children span −23.97438 to −23.45300 and remain below it, with intrinsic mathematical total 2.0000042e-10. The same stock floor algebra applies to a sentinel parent. Potential false radiative emission after splitting requires positive LUT, positive LOD weights and surviving cull/transport. This downstream implication is a source check rather than an observed frame-level emission measurement.

## Replay

Extract the [isolated replay archive](replay.tar.gz), SHA-256 `e762e5f80fdc1dce3fac79a694e9c9ff356836294cddc4a48d780163b00a005d`. [Full report](report.json) · [Preregistration](PREREGISTRATION.md)

Run from the archive root with NumPy, SciPy, Node, the Rosse Web Playwright dependency and Chrome with native WebGPU support.

```sh
shasum -a 256 -c sources.sha256
python fixtures.py > fixtures.json
bash run.sh /path/to/rosse/web
python oracle.py > report.json
```

The relevant raw files are small and included. No benchmark timing or hierarchy scheduling was measured. Further integration needs a narrow candidate review with its sentinel semantics, camera LOD transitions, dependence on extinction and transport, wall-clock and frozen rendering gates exercised independently. Nothing was changed in a tracked file and no protected observations were accessed.
