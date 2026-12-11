# EXP-0129 Gaussian compression of positive H II emission

The three source phases from EXP-0125 use the same positive procedural field and baked texture. The test isolates optically thin emitted flux in two independently normalized bands. For each of two fixed dimensionless scales use four specified local viewing axes and a 32 × 32 aperture spanning ±4.8 local units. An independently scrambled Sobol set fits the three-dimensional luminosity moments. Two independently scrambled reference sets evaluate the pixel probabilities. The initial 2¹⁹-point reference pair exceeds the declared 0.05 spatial L1 convergence screen for some high-scale cases. The re-run keeps the fit set and raises each reference set to 2²⁰ points. The final report repeats byte for byte on the same CPU environment.

Compare an isotropic Gaussian, a single Gaussian matching mass, mean and covariance, and a two-Gaussian split at the weighted median along the leading covariance axis. The split retains global moments by the law of total covariance. Project models via an orthonormal image basis and integrate density with tensor Gauss–Legendre pixel quadrature. Independent review recovered the isotropic pixel probabilities analytically and verified all 48 cases. Unsmoothed L1 uses normalized pixel fractions; aperture errors are absolute fractions. The mass reported outside reference support means mass in bins with zero sampled reference density. Gaussian tails and empty sample bins both contribute. [Moment-preserving reduction, Runnalls §II](https://www.cs.kent.ac.uk/pubs/2007/2797/content.pdf)

Reference-pair L1 ranges from 0.0215 to 0.0432. Both moment-matched surrogates fail the unsmoothed L1 threshold of 0.10 in all 48 cases, even though their finite-aperture flux loss stays below 2.4 × 10⁻⁶. The panels show the loss of compact peaks and a bright ridge visible in one direction. The two-Gaussian split beats the single Gaussian in 15 cases. A common extra one-pixel blur yields lower errors and is reported as a sensitivity bracket. It does not enter the decision. This test rejects the specified one- and two-Gaussian fits for preserving resolved detail. Other mixture fitting strategies and native transport remain untested.

Run with the EXP-0125 reference directory and its verified NumPy turbulence cache. Check the reference hashes inside that directory first. From a scratch experiment directory, with the workspace Python environment active and `REFERENCE` and `CACHE` pointing to these inputs:

```sh
OPENBLAS_NUM_THREADS=1 python compare.py "$REFERENCE" "$CACHE" --images maps.npz > report.json
MPLBACKEND=Agg python figure.py .
```

The first fit attempt detected Float64 roundoff at the covariance recombination assertion. The checked replay uses a weighted Gram matrix and retains the original covariance tolerance. Scientific convergence and surrogate thresholds are unchanged. The archived image uses one source, one band and one fixed profile scale. Both axes are local model coordinates. No observations or renderer presets were modified.
