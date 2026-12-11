# EXP-0127 · Ray quadrature for the fixed positive H II texture

Iteration 16 DEV synthetic diagnostic on the pinned source in source-head.txt. Tests the numerical cost of integrating the EXP-0125 nonnegative ordinary H II field along a ray. Includes no astronomical data, HOLDOUT, GPU capture, wall-clock shader estimate, production patch or promotion.

## Method

The scene input is the three macro H II phases archived by EXP-0125. Synthetic profile-scale labels (5, 7.5, 9.5) are distinct from EXP-0125 and drive the production textured branch's scale-dependent formulas. They are not camera zoom or physical units. Predetermined Fibonacci axes with a fixed angular offset provide ten independent local viewing directions away from the saved EXP-0125 axial views. Every root, profile-scale and direction case observes the same first 64 scrambled Sobol positions in its projected support disk, giving 90 cases and 5,760 rays. The CPU uses the original 128³ quantized RGBA8 turbulence field and trilinear emulation from EXP-0125. It does not use hardware texture filtering.

For local ray position $\mathbf{u}=\mathbf{o}+z\mathbf{d}$, define $q_\perp=\lVert\mathbf{o}\rVert^2$ and $z_{\max}=\sqrt{11.2-q_\perp}$. With $\mathbf{o}$ orthogonal to the unit ray axis $\mathbf{d}$, the output per band is

$$
I_b(\mathbf{o})=e^{-q_\perp/2}\int_{-z_{\max}}^{z_{\max}}
e^{-z^2/2}\max\!\left[g(\mathbf{o}+z\mathbf{d}),0\right]t_b(\mathbf{o}+z\mathbf{d})\,dz.
$$

(g) is the ordinary textured emission gain and (t_b) is the fixed spectral-zone tint. The same per-band intrinsic normalization from EXP-0125 would multiply all arms alike and cancels from the relative errors. The same midpoint PDR value and derived per-ray attenuation multiply each output afterward. The attenuation witness uses the source midpoint PDR and scale envelope, two fixed extinction proxy values and a manufactured constant foreground screen. It tests numerical differences under identical attenuation inputs. The screen is not a calibration or native transfer measurement. The standard projection/admission/taper/near-plane rules are outside the fixed compact support in this test.

The candidates were selected before seeing the corrected result.

- Gauss–Legendre evaluates texture gain at standard chord nodes. The positive weights are renormalized to the exact Gaussian chord mass.
- Gaussian-CDF quadrature maps Gauss–Legendre nodes through the truncated Gaussian CDF to integrate in the natural axial weight.
- Piecewise-linear reconstruction samples uniform chord positions and analytically integrates each positive Gaussian-weighted interpolated segment. Its interpolation error additionally compares the piecewise local depth profile with the reference samples before integration.

The analytic check integrates the exact Gaussian projected chord over the support disk and matches independent spherical quadrature to (1.39	imes10^{-9}) relative. validate.py independently checks the actual candidate functions on manufactured positive linear profiles at central and outer rays to (2	imes10^{-14}) absolute tolerance. The first attempted implementation omitted the transverse Gaussian factor and biased disk-wide weighting. See RUN-NOTES.md for the retained invalid runs and corrected numerical-refinement history.

## Acceptance for this numerical screen

Require each reference case to agree at successive quadrature levels to within 0.5% post-transfer integrated band flux and 2% post-transfer relative ray (L_1). The corrected 128–256 pilot missed this. For the 90 final cases, use composite four-point Gauss–Legendre with 2,048 and 4,096 axial nodes. One marginal case that exceeded 0.5% was re-evaluated on the identical rays at 4,096 and 8,192 nodes. Its updated maximum bias was 0.1591%, with 0.2606% ray (L_1). The final reference comparison was within 0.4693% flux bias and 0.8324% ray (L_1) across all 90 cases. Exact node counts for the refined case and superseded gate are recorded in summary.json.

Measure relative integrated flux bias and absolute ray differences normalized by summed reference flux, separately in both bands before and after fixed attenuation. The candidate numerical screen requires a maximum post-transfer band bias of 2% and ray (L_1) of 10% in every tested case. These are diagnostic thresholds and do not change Rosse's frozen acceptance rules.

## Results

| Fixed rule | Worst band flux bias | Worst relative ray (L_1) | Added 3D texture lookups, low / high profile |
| --- | ---: | ---: | ---: |
| One midpoint | 202.52% | 284.27% | 0 / 0 |
| Gaussian-CDF, 5 nodes | 42.59% | 112.39% | 12 / 16 |
| Gaussian-CDF, 32 nodes | 14.93% | 32.42% | 96 / 128 |
| Gaussian-CDF, 128 nodes | 4.01% | 9.05% | 384 / 512 |
| Gaussian-CDF, 192 nodes | 3.01% | 5.97% | 576 / 768 |
| Piecewise-linear, 193 nodes | 4.70% | 10.54% | 576 / 768 |

The 193-node linear arm still has 51.37% worst relative depth-profile interpolation (L_1). The positive profile is more sensitive to isolated spatial error than an integral and can partly cancel error over a ray. The texture counts compare to one existing midpoint sample. An odd node count includes and reuses that midpoint; an even count evaluates opacity there separately. The source takes three texture lookups per additional shape sample at scale 5 and four at scales 7.5 and 9.5. Counts exclude arithmetic, inverse-CDF approximation, filtering hardware throughput, cache and tile occupancy.

**Decision**. None of the 39 fixed rules clears both numerical criteria in the tested geometry. The best independent band bias over these runs was 3.01%, with hundreds of additional lookups per ray. More fixed samples are not supported as an inexpensive repair for this high-frequency integration problem. This outcome leaves representation alternatives such as band-limited preintegration, adaptive compact basis functions, or a physically constrained low-order model for separate experiments. The CPU comparison does not estimate how these rules would affect actual observer images, opacity, spectral energy or browser frame time.

## Reproduce

In a scratch copy, copy `quadrature.py`, `root-inputs.json` and `textured_cpu.py` from [EXP-0125](../EXP-0125/). They are identical to the measured inputs. Verify them with `shasum -a 256 -c reference-files.sha256`.

Use Python 3.11.8, NumPy 2.4.6 and SciPy 1.16.3 for calculations. The figure uses Matplotlib 3.11.0. The input source hashes and three packed roots are included. The CPU emulation builds the deterministic 8 MB texture cache if absent.

```sh
shasum -c manifest.sha256
OPENBLAS_NUM_THREADS=1 python validate.py
OPENBLAS_NUM_THREADS=1 python compare.py --quick > quick-corrected.json
OPENBLAS_NUM_THREADS=1 python compare.py --segmented > corrected-2048-4096.json
OPENBLAS_NUM_THREADS=1 python compare.py --segmented --refine-failed corrected-2048-4096.json > report.json
MPLBACKEND=Agg python figure.py
```

The multi-MB raw sweeps remain in the private experiment directory and are listed with SHA-256 and size in summary.json. The plot uses the archived compact summary. Re-running the refinement with the same input reproduced the final report byte-for-byte. On a different platform compare the reference checks and numeric results with documented tolerances.

[Error versus texture lookup count](low-node-error-cost.png)
