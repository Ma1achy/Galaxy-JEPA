# EXP-0139 · D2 sphere-intersection reuse

This isolated attempt adds one deep-field change on top of the exact EXP-0137 stellar-shell guard, itself based on `8142fd0`. D2 uses the intermediate 152-scale-length shell intersection the same pixel already computes for cosmic-web weighting. Other shells retain the original calculation through an explicit fallback. The geometric equivalence argument and test conditions are in [the shader proof](PROOF.md). No shared renderer files were edited.

The build and 15 WGSL validators passed. Both stock browser pages reproduced the same native raster, full linear scene and BGRA display arrays across ten camera and observation configurations. Five expected orbit triples also matched EXP-0135. Planned candidate fixtures included orbit, deep orbit, internal fly, enabled and disabled sky layers, a lensed orbit and an almost-zero deep-field-density orbit.

The first candidate orbit matched the native raster and BGRA display digests exactly. It differed at the full linear scene digest, from stock `8071ccce91d5734d8356528e0cc1d9223c3bee07dc7f574ad8f99dafe83c4bf6` to candidate `2535521a7d8956ab51d5a4e53e4cfba568f798dc6c68decfea1d55f2aae3c494`. The byte-exact gate halted immediately. Candidate rows after the first orbit, alternating timing, and the timing placebo were not executed. No candidate raw raster array was retained, so this record cannot measure the spatial or numerical extent of the change. Both hashes and the full failure log are preserved.

D2's mathematical inputs to the sphere intersection agree between formulations. This experiment has not identified what caused the native difference. Compiler lowering, instruction placement or intermediate rounding remain possibilities. The result cannot determine compiler common-subexpression elimination or any performance gain. Do not promote this variant or infer image equivalence from the display digest. A separate narrow readback can characterize the signed pixel differences and candidate alternatives without weakening the output gate.

## Reproduction

Start with the clean pinned web tree and apply `early-stellar-reject.patch` in both stock and candidate scratch copies. Use the `early-stellar-reject.patch` from [EXP-0137](../EXP-0137/README.md). Apply `reuse-d2-hit.patch` in the candidate copy. Build both Vite pages and replay `bash run-paired.sh 5330 5331` with local Chrome WebGPU. The expected result is the candidate linear orbit assertion failure on the original environment. Run `python3 verify-gate.py` to check the saved failure. The original paired timing analyser is retained for workflow reproduction. It requires passing the exact gate.

The compact patch uses `git apply --unidiff-zero`. Copy `../EXP-0130/orbit-audit.json` to `exp0130-reference.json` and `../EXP-0135/sky-components.json` to `exp0135-reference.json` in the scratch directory before invoking the runner.
