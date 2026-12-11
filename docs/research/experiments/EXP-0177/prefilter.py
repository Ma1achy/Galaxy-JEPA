"""Represent a world-axis Gaussian voxel filter in the cloud coordinates."""

import numpy as np


def convolved_kernel(axes, rotation, voxel_width):
    raw = (rotation * axes**2) @ rotation.T
    filtered = raw + np.diag((0.55 * voxel_width)**2)
    values, vectors = np.linalg.eigh(filtered)
    assert np.min(values) > 0
    return np.sqrt(values), vectors


def check_invariants():
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_euler("xyz", [17, -41, 31], degrees=True).as_matrix()
    axes = np.array([0.04, 0.015, 0.009])
    voxels = np.array([0.021, 0.021, 0.045])
    permutation = [2, 0, 1]

    def covariance(lengths, basis):
        return (basis * lengths**2) @ basis.T

    stock = covariance(np.sqrt(axes**2 + (0.55 * voxels)**2), rotation)
    stock_relabelled = covariance(
        np.sqrt(axes[permutation]**2 + (0.55 * voxels)**2), rotation[:, permutation],
    )
    wanted = covariance(axes, rotation) + np.diag((0.55 * voxels)**2)
    actual = covariance(*convolved_kernel(axes, rotation, voxels))
    relabelled = covariance(*convolved_kernel(axes[permutation], rotation[:, permutation], voxels))
    aligned = covariance(*convolved_kernel(axes, np.eye(3), voxels))
    cubic_voxels = np.array([0.021] * 3)
    cubic = covariance(*convolved_kernel(axes, rotation, cubic_voxels))
    cubic_stock = covariance(np.sqrt(axes**2 + (0.55 * cubic_voxels)**2), rotation)
    np.testing.assert_allclose(actual, wanted, atol=2e-17, rtol=0)
    np.testing.assert_allclose(actual, relabelled, atol=2e-17, rtol=0)
    np.testing.assert_allclose(aligned, np.diag(axes**2 + (0.55 * voxels)**2), atol=2e-17, rtol=0)
    np.testing.assert_allclose(cubic, cubic_stock, atol=2e-17, rtol=0)
    return {
        "stock_relabelled_max_abs_covariance_delta_hr2": float(np.max(np.abs(stock - stock_relabelled))),
        "world_relabelled_max_abs_covariance_delta_hr2": float(np.max(np.abs(actual - relabelled))),
        "stock_vs_world_max_abs_covariance_delta_hr2": float(np.max(np.abs(stock - actual))),
    }
