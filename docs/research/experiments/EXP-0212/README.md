# EXP-0212 · Dust modulation coefficient under uniform texture coordinates

The CPU replay of the pinned dust material does not reproduce the unit expectation described in the shader. At projected-size values present in the EXP-0195 dust owners, mean coefficients range from 0.626 at the smaller endpoint to 0.399–0.402 at the larger endpoint of the fixed reference box. These are uniform texture-coordinate means. A physical cloud weights the coefficient by its envelope, phase, viewing geometry and renderer admission. The experiment leaves that column or energy budget unmeasured.

## Method and evidence

Reconstruct the full 128³ RGBA8 turbulence bake at the EXP-0195 source revision. Validate uint32 hashing using scalar modular arithmetic, check five complete baked texels with the scalar hash and test periodic trilinear seams. Evaluate the pinned full-scene dust function at uniform texture-chart coordinates over fixed 24³ and 48³ grids. The two material-detail endpoints, 1.3798828125 and 1.5, come from 17 actual archived packed dust inputs. Zero detail returns exactly one on every grid. The inspected stock mathematical expression uses `exp(σZ − σ²/2)`. This term has expectation one for a standard normal driver prior to the extra crease weights and numeric clipping. The replay's actual driver at size 2 has mean −0.454 and standard deviation 1.264. The uniform coefficient there is already about 0.713 before the larger-scale crease terms activate. Isothermal turbulence simulations provide context on forcing-dependent density distributions and do not establish this texture driver's distribution. [Federrath, Klessen and Schmidt 2008, Figure 2](https://doi.org/10.1086/595280)

| Log₂ projected diameter | Coefficient mean across 48³ base grids and detail endpoints |
| ---: | ---: |
| 2.0000 | 0.712–0.713 |
| 3.8125 | 0.626–0.628 |
| 4.8000 | 0.589–0.590 |
| 6.1875 | 0.399–0.402 |
| 6.5000 | 0.358–0.361 |
| 8.2000 | 0.273–0.275 |

The actual projected diameter labels of the captured inputs lie between 3.8125 and 6.1875 in log₂. The two endpoint tests and intermediate 4.8 row use manufactured uniform spatial sampling even at matching size. The 2, 6.5 and 8.2 rows probe other sizes. Noninteger coordinate maps make the full material evaluator change under integer translations, although the underlying texture itself wraps. The additional boxes leave the main finding intact. At 8.2 they extend the reported range to 0.272–0.276. The lower coefficient at large diameter comes from the complete evaluated model and cannot be assigned to a single octave from this experiment.

An independent source review caught an incorrect axis transcription in the second warp. The corrected script follows the exact archived equations. The native texture comparison revealed a second CPU transcription error. In the pinned bake the third billow term uses the micro curl. Both rejected intermediate reports are preserved with this record. The remaining numerical discrepancy between this FP64 CPU reference and native sampling awaits EXP-0216. Dividing the shader coefficient by any value in this table would alter attenuation and emission simultaneously and would require phase- and envelope-weighted closure and observational evaluation first.

## Replay

Use the scientific Python environment with NumPy and the extracted EXP-0195 replay packet. The script verifies the SHA-256 of the source splat buffer before decoding. The small source hash list refers to exact files in the pinned revision. Reproduce the numerical report with:

```sh
python audit.py "$exp0195_packet" > reproduced.json
cmp report.json reproduced.json
```

The independent implementation agrees to 4.01 × 10⁻¹³ across matrix-remapped trilinear probes. It separately reproduces 24 full RGBA8 texels. Integrating the trilinear basis analytically yields driver mean −0.454277 and standard deviation 1.264775 for the low-size single-octave control. The integration uses separable pairwise basis overlaps and does not assume a Gaussian driver. With SciPy installed, run `python independent.py "$exp0195_packet" > review.json` and compare it with `independent.json`.
