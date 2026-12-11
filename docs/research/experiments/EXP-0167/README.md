# EXP-0167 · Integrate occupied cells in the internal extinction atlas

Reuse the [EXP-0162](../EXP-0162/README.md) fine-only, broad plus coarse sheet, and manufactured broad-plus-fine cases, including grid phase, observer translation, depths, alternate direction and zero controls. Reconstruct the same CPU atlas and verify all 84 archived rows within numerical tolerance.

Split the ray at all texture-cell boundaries, clamp transitions, and changes of the active branch of the max-absolute-coordinate taper. Also split at the fine taper's explicit threshold. Inside each subinterval the atlas is trilinear, and along a line the resulting cubic can be multiplied by a cubic taper. Four-point Gauss integration is therefore exact for this piecewise polynomial as emulated, up to floating-point errors. All density texels are nonnegative. A nonzero midpoint test locates occupied intervals, which can then be merged without broadening the sampling domain.

| Rule | Worst absolute transmission error versus dense atlas | Median density taps excluding occupancy | Median density taps including literal occupancy probes |
| --- | ---: | ---: | ---: |
| One midpoint per occupied cell interval | 0.003728 | 12 | 86 |
| Two Gauss points per occupied cell interval | 0.0000000374 | 24 | 98.5 |
| Four Gauss points per occupied cell interval | 0.0000000374 | 48 | 122.5 |
| Five focused midpoints per occupied cascade | 0.003538 | 5 | 80 |
| Eight focused midpoints per occupied cascade | 0.001593 | 8 | 83 |

Allocate the focused per-cascade budget across connected occupied spans by span length, with one sample per nonempty span. Zero-opacity cases remain exact. The fractions are transmission differences to the same atlas, which is already known to underrepresent the finite physical column in some cases. The count with literal midpoint probes shows why this should not be implemented as an unbounded texture loop. [EXP-0168](../EXP-0168/README.md) examines precomputed occupancy. No GPU, native visual claim or renderer promotion.

## Replay

Run `OPENBLAS_NUM_THREADS=1 python cell_integral.py EXP0162_SCRATCH > report.json` using the complete EXP-0162 scratch reference and checked atlas source. Compare against the tracked report.
