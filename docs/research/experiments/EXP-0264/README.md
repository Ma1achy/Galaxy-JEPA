# EXP-0264 — manufactured merger gas physics audit

This audit separates a valid local sticky-collision property from model-level limitations. It supplies neither observational realism evidence nor an acceptance decision for enabling every interaction omitted by the production guard. All measurements are in simulation code units. There are no real observations, GPU execution or tracked edits.

## Method and custody

The scratch extraction pins merger-sim.ts SHA-256 682b9a8314d2520431de5b79a3c3d77ae507f556773c8dd3c5d690fe6c5d5267. Observed Git HEAD was 676c7827b791e0e1df0a0d947ff31074bd2f8bf2. The complete ordered sweep uses the inherited formulas and Float32 storage. Manufactured positions, velocities, host axes and prescribed frozen or moving cores replace orbital and galaxy-generation context. Separate diagnostic arms disable only the other requested force component. A vertical damping witness executes the exact tracer kick with the external galaxy accelerations and core-track accelerations set to zero. No forced trajectory integration beyond these extracted operators is claimed. The 0.056 interval is the existing 0.028 step times the every-two-step collision cadence.

## Isolated impacts

For a closing normal speed s above the selected sound threshold c, the kernel yields a nonnegative eta no greater than 0.72. The normal closing speed is updated to s - eta(s - c). For reduced mass mu, the pair's kinetic energy change is mu/2 times the difference of squared closing speeds. The opposite mass-weighted impulses preserve momentum and the line-of-centers direction preserves angular momentum, up to Float32 rounding. Transverse relative velocity is unchanged by this pair law. The derivation contains no gas thermal energy or observational SFR model.

The 172 manufactured 2-body tests cover inter/intrahost cases, mass ratios 0.12, 0.33 and 1, separations and threshold crossings, inactive tide, and two non-axis-aligned and translated controls including a low-mass secondary/secondary pair. The maximum velocity residual is 2.77e-8 and kinetic energy residual 2.33e-8. The maximum linear momentum residual is 1.78e-8 including the oblique controls, with angular residual below 2.85e-9. The same-host inactive tide case leaves velocities unchanged while still counting density. The interhost case dissipates even while the tidal gate resets the reported SFR multiplier to 1. The binary activation at nominal Mach 1 is assessed using each stored Float32 input, avoiding a false error due to fraction rounding at the threshold.

The shock accumulator is proportional to the square of the pre-impulse normal speed after the gate, with an inter/intrahost weight and no reduced mass. Its scale and near-threshold behavior differ from kinetic energy lost. It may remain positive approaching the threshold from above while actual dissipation approaches zero. The 0.80/0.20 SFR smoothing is also per collision application, so interpreted SFR response varies with cadence.

## Order, cadence and density

The six permutations of an interacting 3-tracer group yield energy losses of 0.02921–0.03021 and a maximum 0.05258 difference in a tracer velocity after restoring physical IDs. Pair updates change later pairs' relative speeds. Momentum drift per group remained below 2.49e-8 with coarse gravity disabled. The complete geometric pairs can be the same with different physical outcomes because their sequential application differs.

Holding positions fixed and splitting the same 0.056 interval into 1, 2 or 4 applications gives isolated pair losses of 0.005099, 0.007337 and 0.008826. The actual shock-impulse coefficient is independent of dt. For the moving outer group, the joint changes are -0.001407, -0.001958 and -0.002269, while the gravity-only impulse and kinetic change reproduce at these frozen positions. These are operator-level sensitivity measurements. An actual change in integrator cadence would also move positions and sample different contacts.

The density accumulator adds the same dimensionless weight to both records regardless of tracer mass and starts at 1. It is a neighbor-count proxy and implicitly assumes equal masses if used as a mass-density estimator. In a fixed 24-tracer manufactured geometry its mean is 17.4954 across all q values, while a counterfactual using the source tracer masses and baseline 1 gives 10.2374, 11.9695 and 17.4954 at q 0.12, 0.33 and 1. This counterfactual quantifies mass dependence and has no calibrated volume units. In production the count proxy modulates dust, HII, star clusters and camera starfield emission. Therefore changing pair coverage can alter multiple appearance channels even if impulse conservation holds.

## Coarse self-gravity and pressure

The coarse tail term uses cell mass and centroid, a target-specific outer cutoff and a source threshold cM > 2.5 m_target. It does not apply a reciprocal pair impulse. In the manufactured two-body q=0.12 rest case, both tracers share one source cell. The mass-1 primary has exactly zero acceleration because the cell fails its threshold. The light tracer receives vx -0.003928443, so system momentum changes by -0.000471413 along x. Computing the frozen centroid force independently reproduces momentum to 6.63e-12. No external galaxy acceleration is present in this witness. This is a COM conservation failure of the isolated coarse self-gravity approximation. The kinetic gain from rest by itself is not evidence of a total energy error because a gravity term can transfer potential energy to kinetics. There is no conserved reciprocal potential proven for this gated mixed-mass approximation.

Across five rotations of a mixed-mass outer group near a coarse seam, measured gravity-only momentum changes have norms 0.003231–0.003299. The rotated-back components change with grid alignment, which changes which centroids pass the mass gate. At rest the joint arm receives this same net impulse and kinetic gain of 1.92e-5–1.98e-5. Dissipation alone maintains near-zero momentum and does not increase kinetic energy in these tests.

The audited paths contain no explicit equation of state or restoring pressure-gradient term. Counting a spatially varying density at rest yields no motion when the tail approximation is inactive. The chosen thresholds implement dissipative triggering. The separate prescribed host-frame vertical damping decreases core-frame kinetic energy, so the gas subsystem exchanges momentum with a prescribed frame. For two gas tracers with inertial vz=0.30, a static host yields vz=0.29622, ΔPz=-0.00423 and ΔK=-0.00126. A prescribed host drifting at vz=0.40 yields vz=0.30126, ΔPz=+0.00141 and inertial ΔK=+0.000424 while reducing the relative vertical speed. A collisionless role is unchanged in the same zero-force control. Treating this damping as pressure or requiring lab-frame kinetic energy to decrease would misinterpret the operator.

## Reproduce and next experimental boundary

Run from the unpacked directory:

    node run.mjs /path/to/rosse-worktree > reproduction.json

The extraction requires the exact source SHA and the checkout's esbuild. A clean second execution yielded byte-identical raw report JSON. The raw report retains complete fixtures and per-step observables. Rejected claims include physical invariance to slot permutation, cadence independence, gas pressure from the density proxy, and reciprocal conservation for the coarse self-gravity term. A useful controlled next test would separately compare a fixed-time dissipation law and reciprocal self-gravity against this oracle, with each change evaluated independently on geometrically matched isolated groups and then on actual merger diagnostics. Acceptance still depends on the existing separate scientific gates.
