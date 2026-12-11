# Independent EXP-0237 native/finite review

The original numeric report replays byte-for-byte from the native planes. I independently read the frozen projected buffers, their actual tile lists and the native captures. Each tile contains one occurrence of the zero-emission veil, and each emitting node has zero opacity. Every admitting tile uses the same relative ordering for each node and the veil. Both branch captures have byte-identical optical-depth and RGB transmittance planes. The nominal τ map matches the single Gaussian reconstructed from encoded depth and scale within 2.18×10⁻⁷; the maximum RGB transmission difference is 1.57×10⁻⁷. Isolated clear brightness and original ordering replays agree with native below 1.38×10⁻⁷ ROI relative L1.

The independent finite calculation integrates from the eye plane at z=−4 to each source node's Gaussian emission-depth samples, using the same quantized screen and projected emission footprint. The 23-point rule differs from the original five-point per-node finite integration by less than 4.2×10⁻¹⁶ in integrated detector ROI relative L1. The former can reproduce the report, subject to finite floating point orientation/rounding. The historical implementation supplies the full screen attenuation only to emitting nodes ordered behind the single veil. This explains the visible mismatch in this isolated transfer, without a need to invoke duplicate screen opacity, an emission-distribution mismatch or depth-quadrature error.

## Location and cause

Independently inspected the native-vs-finite.png figure. The fixed-order finite image is fainter in the lower ridge and brighter in the upper ridge around the centre of the projected crossing region, while the large-distance ridge structures are similar. The relative ROI L1 below uses the finite reference sum. The quoted percentages of error mass are from the actual native detector residual, integrated over the published ROI and a narrower x strip.

| Measure | Crossing | Fixed order |
| --- | ---: | ---: |
| Native-to-finite ROI L1 | 0.67351% | 2.02693% |
| Share of L1 within 0.15″ of x=0.25″ | 62.04% | 73.44% |
| Share of L1 within 0.25″ of x=0.25″ | 88.16% | 93.66% |
| Counterfactual finite on ties only | 1.08306% | 2.04889% |
| Counterfactual finite on non-ties only | 0.48414% | 0.48414% |
| Flip both ties to entirely in front of veil | 1.92248% | 2.11072% |

The only centre-depth ties are slots 1003 and 3008, with z=0, x=0.25″ and y=±0.3″. Tie and non-tie residuals add before the absolute-value reduction. Their substantial cancellation in the crossing makes a tie-only correction worse under the aggregate metric and does not make it physically more accurate to choose a binary alternative on ties. In fixed order the ties contribute little to the aggregate excess and even perfect finite integration of only those ties leaves the failing L1. Thus the failure persists on non-tied emitters near the screen. An ordering/tie-only change cannot close the gap in this setup.

## Exploratory CPU bounds for a candidate

Evaluating the analytic Gaussian prefix to each already packed node's centre, while retaining its radial emission kernel, gives 0.00430% crossing and 0.01302% fixed ROI L1 against exact finite integration. This is an additional CPU spot check after the causal split, with no new native result. In the same diagnostic, applying the exact finite integral only to the 62 source nodes within two veil depth sigmas and retaining historical ordering for all others leaves 0.05848% and 0.08684%. Applying it only to the 30 nodes within one sigma leaves 0.41225% and 0.76604%. These illustrative selections use the known shared Gaussian screen and are not tuned or claimed as general production thresholds.

This evidence supports investigating a partial-column method. Its scope is one orthographic view of manufactured 401×401 post-cull inputs, the historical linear parity branch, one opacity owner, unit band coefficients and one detector configuration. The CPU options do not test on-device cost, per-pixel lists under saturation, multiple screens, combined emitting and absorbing materials, turbulence, scattering, projected-point treatment, observables across camera poses or observational realism.

## Replay

```sh
OPENBLAS_NUM_THREADS=1 python independent.py /path/to/EXP-0237 /path/to/EXP-0235 > review-replay.json
cmp independent.json review-replay.json
```

No native capture or tracked data was modified.
