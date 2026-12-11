# Additional fixed-grid reader comparison

The original 64- and 128-cell nearest-voxel estimates are retained. After seeing the nonmonotonic finite-ray result, compare the same deposited fields and geometry with deterministic trilinear reconstruction on 16,384 equal steps, plus an 8,192-step repeat. This separate estimator isolates discretized readout from the two voxel deposits and does not alter the frozen offline solver.

Also repeat the spherical co-spatial case at V-band central optical depth 32. This separate sensitivity check gives band-centre optical depth near unity with the frozen 7.7 μm coefficient. Reuse the same four packet seeds and quadrature. Compare the direct component only.
