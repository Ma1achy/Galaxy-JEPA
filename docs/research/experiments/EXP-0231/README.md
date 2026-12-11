# EXP-0231 · Scene-space depth ordering exchanges projected ridge strength

A bounded CPU control changes which projected ridge is brightest across neighboring fixed cuts by exchanging their depth order relative to the same absorbing veil. The fixed-order null keeps the same brighter ridge at both cuts. Both controls have exactly the same projected intrinsic source luminosity and same attenuated transverse integrated light at each x to numerical precision. EXP-0224 remains unsupported. This experiment used no observational profile or GPU.

## Source scope and attribution

Rosse's H II subsystem uses positive source budgets, random IDs, star-formation complexes and offsets tied to the spiral field. Its merger branch selects gas tracers with shock/density weighting. The dust subsystem uses independent dust archetype state including τV, axis scales, tangent orientation and cold GMC, sheared feather and ambient cloudlet branches. Those shared structures motivate a geometric source/dust test, without identifying any stock H II archetype with the manufactured emissive sheets. The controlled field is built in scratch. No new stock emitter, density distribution, opacity coefficient or shader path was introduced. [H II source subsystem](../../../../web/src/photometric/subsystems/hii-nebulae.ts) · [Fractal dust subsystem](../../../../web/src/photometric/subsystems/fractal-dust.ts)

EXP-0162 distinguishes finite continuous columns from atlas representation, sparse sampling and centre ordering. EXP-0179 adds a CPU optical-depth transport refinement and retains an unresolved broad/thin path. The present witness uses the existing continuous Gaussian depth-column oracle and detector integration operator, not the production atlas or GPU. It isolates range ordering before those approximations. [Finite depth/atlas evidence](../EXP-0162/README.md) · [Fine-support analysis](../EXP-0179/README.md)

## Matched scene-space pair

Two equal, finite-thickness emissive sheets have fixed projected cross-transect centrelines y=±0.30″, 0.24″ intrinsic FWHM and the same along-x envelope. Across x, their scene depths follow equal and opposite smooth tanh bends through a static finite Gaussian absorbing veil. The scene is orthographic in a local angular chart, with arbitrary scene depth units and no cosmological scale assignment. The fixed-order null sorts the two depths at each x so that the lower sky ridge stays nearer the observer at z=−4. Sorting introduces a crease in the null geometry at the crossover. Both arms retain the exact unordered local depth pair, projected intrinsic envelopes and absorber density. Only their association with sky ridge changes, and the two sheets' individual depth histograms need not match.

Numerically integrate finite optical depth to each emitting layer with Gaussian quadrature over its thickness. For an independent check, evaluate the equivalent Gaussian CDF column for every sampled location. Blur then integrate detector pixels, preserving surface brightness and a shared image intensity scale. The requested common 0.30″ and 0.34″ targets are forward Gaussian targets with detector box second-moment correction. The sampled effective point FWHM is 0.307–0.310″ and 0.343–0.348″ for the two phases. They are nominal controls, without band-specific empirical PSF claims. Hold the cuts x=0,+0.5″, transverse samples, linear sidebands, ridge windows and brightness ratio fixed. Require the sign of ln(upper/lower residual peak) to reverse across the cuts with magnitude ≥ln(1.25), while the null retains the same sign. The alternate view flips the line-of-sight depth convention without mirroring sky coordinates.

## Numerical and visual result

| At nominal 0.30″, z=−4, centred detector | x=0.0″ | x=+0.5″ |
| --- | ---: | ---: |
| Curved crossing, τ=1.15 | −0.964 | +0.964 |
| Fixed-order null, τ=1.15 | −1.071 | −1.071 |
| Curved crossing, τ=0.35 | −0.298 | +0.298 |
| Fixed-order null, τ=0.35 | −0.326 | −0.326 |

All eight primary view, PSF and detector phase combinations meet the fixed rule. Crossing magnitudes span 0.917–0.971 at τ=1.15. The finite-ray and closed-form checks agree within 1.23e−15 absolute τ, and the maximum native paired transverse-flux sum difference across x is 1.78e−14 in the witness's brightness-sum units. Detector integration loses at most 3.27e−7 of incident finite-stamp flux across used cases. With τ=0, both scene constructions give exactly equal intrinsic projective and detector images and the inherited estimator marks their two peaks as comparable. With τ=1.15 the dominant peak at either fixed cut can satisfy the single-ridge count despite referring to different surviving ridges across the crossover. The linear-sideband code removes an injected linear continuum to below 1e−12. Unmodelled curved colour remains the outside confound identified in EXP-0227.

The inspected comparison.png uses a shared linear stretch. The crossover image brightens the lower strip on the left and the upper strip on the right, with a dim counterpart persisting in each cut. The fixed-order image keeps a continuous brighter lower strip. Integrating brightness over the transverse cut would hide this difference even where both ridges remain visible. A source-aware renderer study can use adjacent-cut rank and width/contrast persistence alongside total flux and compare a lane-swap control to a same-envelope null.

This establishes one causal mechanism in an idealized source/dust arrangement. Source amplitudes, curved geometry, continuum, transport resolution and registration can also affect measured morphology. The manufactured opacity and arcsecond scales are controls, without a measured Orion column or calibrated line/aromatic tracer assignment. The result does not correct EXP-0224's rejection, determine any physical depth, or score native Rosse behavior.

## Replay

Run sh replay.sh ROSSE_WORKTREE EXP0208 EXP0224 EXP0227. No network or GPU is used. To regenerate the figure, pass a scratch arrays path as the third argument to witness.py after the worktree and EXP-0208 directories, then place those manufactured arrays at private-arrays.npz next to plot.py. The compact replay manifest omits the arrays and includes their derived figure.
