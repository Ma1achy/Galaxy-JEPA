# EXP-0221 Scrambled Gaussian material convergence

## Numerical result

All 21 cloud/size rows passed the preregistered exploratory numerical convergence criteria. Eight discovery scrambles used powers 10, 12, 14 and 16. Four independent check scrambles used power 17. All outputs are available per scramble. Samples use the standard-normal inverse transform on scrambled three-dimensional Sobol sequences with unit importance weights. Stable slot, phase, packed aspect and detail come from the archived native texture/material probe. Blue-bake transcription affected only the independent CPU bake, while the present exercise always samples the checked native GPU texture. Archived canonical material and corrected uvw2 arithmetic remain fixed.

| Quantity | Maximum over the 21 rows |
|---|---:|
| Absolute discovery vs independent check error | 0.0011445 |
| Absolute change between final discovery prefixes | 0.0022993 |
| Discovery t95 half-width | 0.0014516 |
| Independent check t95 half-width | 0.0023668 |

The independent check means across 17 nominal clouds range from 0.34614 to 0.66948, with median 0.61656. These are mathematically defined Gaussian-weighted coefficient means conditional on the archived cloud phase, shape and nominal size. Numerical convergence of this expectation does not validate any whole-cloud opacity, per-pixel visibility, finite ray, scene energy or astronomical observation. Scramble intervals describe numerical uncertainty only.

Only slot 66001 exceeds the archive's true size cap of 5.4. For this owner, fixing size at the cap raises the weighted expectation by 0.082743 with numerical paired t95 half-width 0.000753. The common hypothetical 4.8 control raises it by 0.176170 ±0.000923. Two additional native owners, slots 5862 and 6676, have nominal size 4.875 and show only the common hypothetical 4.8 changes, 0.004628 ±0.000038 and 0.004739 ±0.000043. In the historical raster the true 5.4 cap activates only for g_perp below .008. The experiment does not estimate that activation frequency.

## Single isolated chord

Archive slot 66001 and nearest native pixel centre (394,103) are locked in the separate chord protocol. The exact packed projection, source, residual, weight, tile bounds and both uniforms are included as base64 bytes, linked to the admitted texture. The stock isolated unshadowed peak optical depth before material or threshold is 0.528244, so the isolated centre ray is well above the historical skip gate. Its canonical midpoint coefficient hits the 0.02 clamp floor. The historical midpoint model predicts 0.0105649 full V-band optical depth for this one cloud. Integrating the same canonical coefficient longitudinally with identical neutral Gaussian normalisation predicts 0.0451954 to the complete six-sigma endpoint. Estimates at all four fixed endpoints changed by at most 7.23e-7 in optical depth from 8,192 to 32,768 intervals.

These are CPU predictions for one predeclared chord. A native isolated replay should recover the historical midpoint output and a true zero-opacity control. This targeted test does not establish that longitudinal integration is the correct replacement for the renderer or that other adjacent cloud rays differ similarly. Preserve all geometry and optical authority for any later comparison.

## Reproduction

    OPENBLAS_NUM_THREADS=1 python3 qmc-clouds.py /tmp/rosse-exp0216.n1VB9a > report.json
    OPENBLAS_NUM_THREADS=1 python3 chord.py /tmp/rosse-exp0216.n1VB9a /tmp/rosse-exp0195.Eo8sCW > chord-fixture.json
    shasum -a 256 -c manifest.sha256

No new GPU work, protected data, source modification or new observational inference.

Local replay packet `datasets/splat_realism_bench/iteration16_takeover/exp0221-cloud-quadrature/replay.tgz` has SHA-256 `67976779c93ec652fb4ef96a7a4760dc587278c03b30bd49f6b8efaeeb7b0b0a`. Supply the extracted EXP-0216 packet and the original EXP-0195 capture as inputs. An offline chord replay using a second local run agreed to 7.92 × 10⁻¹⁶ maximum absolute numeric difference, with all metadata and encoded inputs exact. The reference values are retained with their original bytes.
