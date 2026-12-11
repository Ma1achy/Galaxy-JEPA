# EXP-0229 Finite-ray material sampling

## Decision

Reject the tested sparse conditional-Gaussian sampling rules as budget-compatible corrections for the historical material approximation. Two evaluations improved numerical error but failed both locked thresholds on six owner-disjoint validation clouds. Four and eight evaluations improved these controlled ray estimates further and still failed the absolute error screen. Keep the negative result and the reference. A limited number of free additional taps should not be assumed to resolve the known turbulent longitudinal error.

## Method and controls

Use the exact archived projected covariance and phase/detail/aspect, historical material function and recorded native RGBA8 bytes. Exclude the previously diagnosed slot 66001. The other 16 owners are split by the locked SHA-256 slot ordering into ten development and six independent numerical validation owners. This is unrelated to the frozen observational partition.

Evaluate 33 rays through each owner at a centre or one of four regular whitened impact radii and eight bearings. Five endpoints per ray give 2,640 finite intervals and 990 validation intervals. There were no geometry rejections. Ten development rays or endpoints fall outside the archived viewport and remain separately identified as CPU controls. All validation rows are in the viewport. No selected row enters the historical 5.4 cap, so the conclusions apply to the nominal material branch. The stock approximation, one midpoint in normalized Gaussian mass, and symmetric 2-/4-/8-node Gauss-Legendre rules in that same finite mass share the same exact Gaussian normalization and endpoint clipping. The existing historical geometry midpoint can lie outside an embedded interval. That behavior is intentional for its control arm.

The converged CPU reference uses 16,384 intervals with independent 4,096-interval comparison. The largest reference discrepancy is 6.483e-6 τ_V, below the locked 5e-5 threshold. The analysis excludes tile pair selection, foreground interaction, active-source visibility and illumination, in-scatter, detector, or any production rendering timeline. The per-ray count is a material work proxy, not a device timing.

## Held numerical validation

| Method | Material calls per interval | Held p95 abs τ_V error | Held full endpoint p95 | Held embedded/foreground p95 | Held max abs error |
|---|---:|---:|---:|---:|---:|
| Historical midpoint | 1 | 0.114571 | 0.232050 | 0.097637 | 1.504810 |
| Conditional mass midpoint | 1 | 0.092982 | 0.232050 | 0.070619 | 1.504810 |
| Conditional mass GL2 | 2 | 0.063113 | 0.110881 | 0.048000 | 0.577758 |
| Conditional mass GL4 | 4 | 0.042189 | 0.082603 | 0.032827 | 0.259946 |
| Conditional mass GL8 | 8 | 0.023838 | 0.044306 | 0.013979 | 0.160728 |

The development ranking selected GL2 under the at-most-two-call allowance. Its held p95 remains above both the absolute .005 requirement and half the midpoint baseline .057286. Only 62.9% of its held rows fall within .005, versus 54.9% for historical midpoint. GL8 raises that fraction to 79.2% for eight times as many material calls and texture taps. Over 990 held intervals, the stock count is 1,485 potential canonical texture fetches, then 2,970/5,940/11,880 for GL2/4/8 and 1,980/3,960/7,920 conditional inverse-CDF node mappings if directly implemented. Some full-ray mappings could be precomputed. No frozen scientific or performance acceptance criterion is modified.

## Reproduction

    OPENBLAS_NUM_THREADS=1 python3 evaluate.py /tmp/rosse-exp0216.n1VB9a /tmp/rosse-exp0195.Eo8sCW . > report.json
    shasum -a 256 -c manifest.sha256

The report preserves per-ray data, owner and endpoint strata, individual RGB transmission errors, reference refinement and cost proxies. A transient report serialization failure was corrected without changing the inputs or calculation. No new GPU execution, observation or source edit.

Local replay archive `datasets/splat_realism_bench/iteration16_takeover/exp0229-finite-dust-sampling/replay.tgz` has SHA-256 `fe3092b995d6c67991ab5dca1a01d6a8a44d2885ad0a72f81d8dddb61cc3ab41`. The per-ray results remain in this packet.
