---
name: audit-physics
description: Audit Galaxy Splat physics, optical response, numerical transport or LOD correctness against equations, independent reference tools, measured observables and matched scenes.
metadata:
  version: 1
---

# Audit physics

1. Define the claim, applicable regimes, observable, expected limits, uncertainty and acceptance tolerance before measuring. Recover the model from the [architecture ownership record](../../../docs/realism_architecture.md), [science audit](../../../docs/realism_science_audit.md), actual generator, shaders and configuration. Trace dimensions, coordinates, boundary conditions and stage ownership from intrinsic fields to linear output.
2. Choose the smallest reference test that can falsify the claim. Use [Gaussian ray transport](../../../tools/realism_loop/gaussian_transport_reference.py) for optical-depth and mixed-emission limits, [detector pixel integration](../../../tools/realism_loop/detector_psf_reference.py) for subpixel optical sampling and support loss, and the [CPU peel-off reference](../../../tools/realism_loop/mcrt_reference.py) or a documented independent solver for the relevant transport regime. State which assumptions or implementation paths the reference shares with the candidate.
3. Compare in the linear physical domain with matched seeds, inputs, camera and bands. Examine geometry, parent and child material and luminosity budgets, band flux, absorption and scattering, re-emission and support outside the detector as appropriate. Separate pointwise error, conservation error and statistical uncertainty. Include limiting cases, convergence and viewing-angle or LOD tests where they can expose a numerical coincidence or a compensation error.
4. Use the [physics validator](../../../tools/realism_loop/physics_validator.py), the [population and 3D consistency tests](../../../tools/realism_loop/population_and_3d_consistency.py) and the [WebGPU parity suite](../../../web/tests/webgpu-parity.spec.ts) for applicable broader checks. Treat [frozen cameras and tolerances](../../../docs/realism_goal.md) as fixed. Observational tuning uses verified DEV and matched encodings. If the argument invokes a rendered visual feature, inspect the actual image or sequence and identify the band and region used.
5. Deliver a verdict for each check as correct, acceptable approximation, wrong or not modelled. State the evidence, units, quantitative result with tolerance, validity regime and implications for adjacent stages. Record failed and unmeasured checks with their causes. Link the minimal reproducer or reference outputs and recommend a discriminating follow-up in the assigned record. [Experiment methods](../../../docs/research/METHODOLOGY.md#experiment-record-template)
