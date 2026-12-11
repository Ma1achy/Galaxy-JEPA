"""Candidate extinction deposit for a diagnostic copy of the offline reference."""
import math

import numpy as np
from scipy.spatial.transform import Rotation


def rotated_grid(scene, nx=80, ny=80, nz=48, extent_xy=4.2, extent_z=1.2):
    counts = np.array([nx, ny, nz])
    half_extent = np.array([extent_xy, extent_xy, extent_z])
    spacing = 2 * half_extent / counts
    grid = np.zeros(tuple(counts), dtype=float)
    mask = scene.is_dust_ext & (scene.tau_v0 > 1e-5)
    for centre, scales, quat, tau in zip(
        scene.pos[mask], scene.scale[mask], scene.quat[mask], scene.tau_v0[mask], strict=True,
    ):
        axes = np.maximum(scales.astype(float), 1e-3)
        basis = Rotation.from_quat(quat).as_matrix()
        radii = 5 * np.sqrt(basis**2 @ axes**2)
        start = np.maximum(0, np.floor((centre - radii + half_extent) / spacing).astype(int))
        stop = np.minimum(counts, np.ceil((centre + radii + half_extent) / spacing).astype(int))
        if np.any(start >= stop):
            continue
        indices = np.stack(
            np.meshgrid(*(np.arange(a, b) for a, b in zip(start, stop, strict=True)), indexing="ij"),
            axis=-1,
        )
        offsets = (indices + 0.5) * spacing - half_extent - centre
        local = (offsets @ basis) / axes
        peak = tau / (math.sqrt(2 * math.pi) * axes.min())
        grid[tuple(slice(a, b) for a, b in zip(start, stop, strict=True))] += peak * np.exp(
            -0.5 * np.sum(local**2, axis=-1)
        )
    return grid.astype(np.float32), *spacing
