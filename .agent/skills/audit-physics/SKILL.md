---
name: audit-physics
description: Check a physics or transport claim in the renderer against an independent reference solver or analytic limit, in linear units.
metadata:
  version: 2
---

# Audit physics

1. State the claim as a number with a tolerance, e.g. "a τ_V = 1 slab transmits e^-1 in V within 1%". Find the code that implements it in `web/src`.
2. Use the smallest reference that could prove it wrong:
   - optical depth and mixed emission: `tools/realism_loop/gaussian_transport_reference.py`;
   - pixel integration and PSF sampling: `tools/realism_loop/detector_psf_reference.py`;
   - scattering: `tools/realism_loop/mcrt_reference.py` (CPU peel-off), or SKIRT benchmarks (`docs/realism_research/05_*`, `14_*`);
   - broader checks: `tools/realism_loop/physics_validator.py`, `tools/realism_loop/population_and_3d_consistency.py`, `web/tests/webgpu-parity.spec.ts`.
3. Compare in linear physical units (flux per band, not display pixels), with matched seeds, camera and bands. Run a dust-free and a dusty case so emission changes are not confused with attenuation changes.
4. Test the limits: τ → 0, τ → ∞, face-on and edge-on, near and far LOD.
5. Verdict per claim: correct, acceptable approximation, wrong, or not modelled, with the measured number beside its tolerance. A wrong result becomes a run-experiment hypothesis. The validation ladder for transport is in `docs/RENDERER_ARCHITECTURE.md` "Research amendments" (d).
