# EXP-0240 · Subpixel contour fit fails geometry coverage

**Disposition: blocked before PAWS access.** Neither manufactured set qualified. Geometry used fresh analytic fields without candidate-level assignment. The regularized local isophote score prefers flat, nearly signal-free surroundings in seven manufactured positives. The reserved suite confirms this failure. EXP-0232 and EXP-0236 retain their failed records and EXP-0236 reserved scenarios remain unopened.

The two stages are separate. The first seeks isophote-consistent transforms, estimates a bounded support region using cubic and bilinear fits, and abstains for incompatible spatial alternatives. The second considers only contours admitted by geometry, computes a retained intensity envelope, and tests all candidate ladders for compatibility with every fixed contour. The procedure and all control circumstances were frozen in `protocol.md` before evaluating either suite.

| Manufactured suite | Positive geometry accepted | Accurate start grid ≤0.04″ | Accurate subpixel estimate ≤0.04″ | True location within support bound | Positive levels accepted | Duplicate geometry abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 1/7 | 2/7 | 2/7 | 2/7 | 1/4 | 1/1 |
| Reserved | 3/8 | 4/8 | 6/8 | 6/8 | 2/5 | 2/2 |

The four geometrically qualified scenes located the native translation within 0.00026–0.00143″. Three of those were positive intensity controls and all passed occupied-level identification. The fourth was the reserved wrong-minority-rung scene and yielded no feasible ladder. Both near-ladder negative controls failed upstream geometry, so they provide no information about discrimination between close ladder levels. Simultaneous coordinate recovery and level identification occurred in three positives, with five radiometric negatives censored before their level test. No astronomical inference follows.

## Diagnosed failure

The pose objective uses within-curve intensity variation around its own median and a positive gradient floor. It therefore returns near-zero for a curve positioned in a finite, uniform patch. Independent post-hoc measurements compared each chosen transform with the analytic true translation. All seven grossly incorrect estimates selected remote background at the allowed East search edge. Median training-curve gradients at the true translations were 78.24–127.15 K km/s/arcsec versus 9.68e−8–1.64e−5 at the false optima. True positions had losses of 0.0010–0.0024″-equivalent versus 1.59e−7–2.50e−4 in flat regions. Standardization and the gradient floor could not supply the missing contrast evidence. Four otherwise accurate subpixel fits also failed one of the ambiguity/support criteria. In particular, bilinear interpolation identified near-ties in noisy outer alternatives in several cases where the cubic transform alone was accurate.

The earlier EXP-0236 development tests located 4/4 positives to ≤0.034″ at each of three tested quantiles while failing all three complete identification gates. This experiment changed geometry scoring and fixture families, so a coarse-versus-subpixel comparison inside each fresh scenario supplies the controlled comparison. The positive examples where subpixel refinement worked did not fix the newly identified large-scale ambiguity. The support region is an engineering plausibility envelope assessed by injection. Coverage on these 15 positives was 8/15 and establishes no astronomical confidence level.

The panel policy says every control uses a smooth multiplicative gain in the near-ladder condition. The fixture implements that condition by constructing at base 15.8125, mathematically identical to multiplying the background-free noiseless profile of base 15.625 by 15.8125/15.625 before sampling. No separate calibration perturbation was injected. A future geometry test, if needed, should require independently informative image contrast around every contour before scoring isophote constancy and should preserve abstention for overlaps. This experiment leaves PAWS science arrays, EPS source, cube, other sky imagery and branch geometry unopened. Subsequent research shifts to stellar compactness rather than tuning another contour registration.

## Replay

Run `python subpixel.py development`, `python subpixel.py reserved`, and `python failure_diagnostic.py` using the scientific Python environment. Run `shasum -a 256 -c replay.sha256` in the replay directory. `search_grid.py` is the exact previous candidate grid and fixture module. `summary.json` omits per-shape arrays and full refined mode lists. All registered values are manufactured. No GPU or tracked changes.
