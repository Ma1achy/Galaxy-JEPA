# EXP-0174 · Spiral centreline and packed covariance at the bar tip

Iteration 16 source-stage synthetic DEV diagnostic. The recurring narrow arm ridges motivate checking that the emitting footprint follows the geometry it samples. Evaluate the canonical main-arm centreline at fixed radii and compare the returned spiral-response tangent with the geometric direction `φ + atan(dφ/d ln r)`. Treat directions as axes modulo π. Require stable central differences over two step sizes, and repeat after excluding branches from response evaluation. The analytic constant-pitch control agrees to within 1.6 × 10⁻⁹ degrees. Removing branches changes no retained centreline samples.

| Preset and region | Median axis difference | 95th percentile | Maximum |
| --- | ---: | ---: | ---: |
| Grand design, inside nominal bar tip | 2.61° | 2.98° | 3.11° |
| Grand design, beyond variable-pitch segment | 0.18° | 1.04° | 1.19° |
| Strong bar, inside bar tip | 82.14° | 82.44° | 82.44° |
| Strong bar, variable-pitch segment | 0.19° | 0.55° | 0.73° |
| Strong bar, beyond variable-pitch segment | 0.13° | 0.83° | 0.87° |

The strong-bar centreline is radial below the tip because radius in the azimuth calculation clamps at the tip and the wiggle ramp is zero. The response's separate radial envelope permits light there. Its covariance orientation still uses the bar-departure pitch tangent. The independent reviewer reproduced this gate, measured its value of 0.558 at the tip and verified the covariance orientation directly in the packed thin-disc packets to within 0.00012°. The first branch fork is outside the measured strong-bar interval. The inherited overlay and tracked build produced byte-identical reports for both probes.

In the three strong-bar seeds, the clamped region contains 160–175 diffuse-disc packets with a positive ridge. They account for 6.99–7.76% of the packed disc r-band amplitude. Only 4–9 packets, accounting for 0.36–0.89% of that amplitude, meet both the 0.20 ridge and 1.20 in-plane axis-ratio screens. The independent thin-disc check finds median in-plane elongation about 1.08 among active within-tip packets. The grand design's weak bar has no active diffuse-disc packets below its actual azimuth-radius clamp in these three seeds. Its nominal tip is outside that clamp. [Measured summary](summary.json) · [Geometry comparison](tangent.png) · [Actual packed counts](stock-packed.json) · [Independent review](independent-review.md)

The shared response also supplies the orientation of camera-local Bok globules, compact nebular structures and reflection knots. Their native incidence and observed effect were not measured here. The clamped radial extension is part of the current empirical bar model. Its derivative alone does not establish the correct direction for stellar covariance in a real bar. Observed arm pitch can vary by tracer and radial segment. A rotation-only native sensitivity test should keep centres, axes, weights, emissivity and opacity coefficients fixed, and check the join explicitly. This source-stage comparison does not resolve the exterior arm regularity or historical near-annular appearance. [Honig and Reid resolved H II tracers](https://arxiv.org/html/1412.1012) · [Savchenko and Reshetnikov optical arm pitch](https://arxiv.org/abs/1309.4308)

## Replay

From the renderer worktree root, after installing the web developer dependencies:

```sh
record=docs/research/experiments/EXP-0174
scratch=$(mktemp -d)
mkdir "$scratch/stock"
git archive 3f2a2d7 web/src | tar -xf - -C "$scratch/stock"
node "$record/probe.mjs" "$scratch/stock/web" "$PWD/web" > "$scratch/stock.json"
node "$record/packed.mjs" "$scratch/stock/web" "$PWD/web" > "$scratch/stock-packed.json"
gzip -dc "$record/stock.json.gz" | cmp - "$scratch/stock.json"
cmp "$record/stock-packed.json" "$scratch/stock-packed.json"
python3 "$record/summarise.py" "$scratch" | cmp - "$record/summary.json"
node "$record/review-consumers.mjs" "$scratch" "$PWD/web" > "$scratch/review-consumers.json"
gzip -dc "$record/review-consumers.json.gz" | cmp - "$scratch/review-consumers.json"
python3 "$record/plot.py" "$scratch" "$scratch/tangent.png"
```

See the [initial experiment plan](plan.md) and [packed exposure follow-up](packed-plan.md). No production code, optical settings or selection rules were changed. No HOLDOUT data accessed.
