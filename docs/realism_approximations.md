# Realism Approximations Register

Every physical or numerical simplification in the procedural splat galaxy engine must be documented here. Physics critics check new and existing code against this register during every iteration; **undocumented approximations count as defects** (see `docs/realism_goal.md`).

## Entry Format

Each entry must record:
- **ID & Title:** Short stable identifier and name of the approximation (e.g. `APPROX-01: Single-/Multi-Octave Real-Time Dust Scattering vs Full Monte Carlo RT`).
- **Module / Files:** Exact generator, forward-model, or WGSL shader files implementing it.
- **What Is Approximated & How:** Mathematical or algorithmic simplification relative to full physical theory / 3D radiative transfer / N-body hydrodynamics.
- **Why:** Engineering rationale (real-time 1080p 60 FPS frame budget, memory bandwidth, missing sub-grid physics, or tractable closed-form parameterisation).
- **Valid Regime & Where It Breaks:** Physical parameter ranges, wavelengths, optical depths, inclinations, and scale checkpoints (`S1–S6`) where the approximation holds, and regimes where deviations become significant.
- **Measured Error:** Quantitative discrepancy against offline reference calculations (e.g. SKIRT / 3D Monte Carlo radiative transfer reference renders across inclinations and bands, analytic profiles, or empirical scaling relations) once measured.
- **Status:** `active` | `superseded` | `under-review`.

---

## Registered Approximations

_To be populated during Setup checklist item 9 and updated continuously during Phase 4 physics critiques._
