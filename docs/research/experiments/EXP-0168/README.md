# EXP-0168 · Occupancy index for fine extinction integration

Reconstruct the same [EXP-0162](../EXP-0162/README.md) CPU fields and ray intervals as [EXP-0167](../EXP-0167/README.md). A trilinear cell is marked when any of its eight corners is positive. Group cells into aligned 4³ or 8³ bricks. For all 84 rays and both cascades, the cell occupancy intersected with the original taper gate exactly reproduces the sampler's midpoint occupancy. Check that a marked cell is always in a marked brick. Counts distinguish crossing a unique consecutive cell or brick from subdividing it for taper terms.

| Two combined cascade masks | Median brick plus cell checks | Median packed words if reading all bits in a marked brick | Estimated dense packed bytes |
| --- | ---: | ---: | ---: |
| 4³ bricks | 32 | 27 | 74,880 |
| 8³ bricks | 25 | 60 | 73,872 |

A standalone cell mask uses a median 68 checks on these rays. Packed 4³ bricks need at most 35 word reads in the simulated traversal. Larger bricks reduce header crossings but may load substantially more words. This comparison counts a brick marker as one word access and includes every in-brick word when the marker is positive. It excludes address arithmetic, construction and update costs, execution divergence, sampler arithmetic and hardware caching. These fixtures include specific sparse arrangements and no scene-wide representative memory or timing trace.

This establishes a conservative skip index and a candidate size to measure. It does not establish that the extra indexing is cheaper than the current five-sample shader. The smaller brick variant can be tested in a native fixture with occupancy controls and measured GPU costs before a live architecture change.

## Replay

Copy [EXP-0167 cell_integral.py](../EXP-0167/cell_integral.py) beside `occupancy.py`. Run `OPENBLAS_NUM_THREADS=1 python occupancy.py EXP0162_SCRATCH > report.json`.
