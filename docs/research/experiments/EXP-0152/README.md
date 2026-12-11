# EXP-0152 · Conditional stellar bright-tail evaluation

Hold the [EXP-0137](../EXP-0137/README.md) early stellar-shell guard as stock. In an isolated candidate, evaluate the bright-tail `pow` only when the stock condition identifies a source as spiky. The selected bright branch retains the same arithmetic. This also avoids evaluating the fractional power on the faint branch, where the base can be negative. Runtime floating-point behavior remains subject to WGSL’s finite math rules and compiler lowering. [WGSL floating-point accuracy](https://www.w3.org/TR/WGSL/#floating-point-accuracy)

The production build and 15 shader validations passed. Both stock pages were exact across all eight fixtures. The candidate first orbit matched its native raster and display hashes but changed the full linear scene hash. The runner stopped before candidate timing. A separate signed array capture reproduced the difference and quantified 192 changed pixels at the full orbit. Peak absolute linear difference is 2.98 × 10⁻⁸. The deep-field-off control has 196 changed pixels and a different display digest. Both stellar-shell-off and all-sky-off controls are byte-identical. Differences in the full orbit occur only at pixels with nonzero stellar-shell contribution under the paired feature-off comparison. This setup does not distinguish which floating-point operations were changed.

The exact gate failed. No speed claim or renderer promotion is supported. No HOLDOUT was used.

## Replay

Prepare two copies of the isolated EXP-0137 candidate as stock and candidate. Apply `stage.py` only in the candidate, rebuild and run the shared EXP-0137 paired harness with its prior reference JSONs. It is expected to stop at the first linear scene comparison. The additional `bash run-capture.sh 5362 5363` pass records fixed raw linear arrays, and `python analyse-linear.py` checks the saved captures. Raw outputs remain in the local `conditional_stellar_bright_tail` archive.
