import os
from pathlib import Path
import unittest

import numpy as np

from attribution import continuous, fixed_regions, read_native, slabs


class TransportTests(unittest.TestCase):
    def test_mixed_gaussian_reproduces_same_cloud_slab_and_thin_limit(self):
        centre = np.array([0.0])
        sigma = np.array([.15])
        opacity = np.array([.8])
        flux = np.array([[1., 2., 4.]])
        k = np.array([.5, 1., 2.])
        groups = np.array([0])
        physical, coarse = continuous(centre, sigma, opacity, flux, groups, k, 512)
        np.testing.assert_allclose(physical, coarse, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(physical, slabs(opacity, flux, groups, np.array([1]), k),
                                   atol=1e-12, rtol=1e-12)
        thin, _ = continuous(centre, sigma, np.zeros(1), flux, groups, k, 512)
        np.testing.assert_allclose(thin[0], flux[0], atol=1e-12, rtol=1e-12)

    def test_observer_on_positive_z_sees_dust_half_column_at_the_point(self):
        flux = np.array([[0., 0., 0.], [1., 2., 3.]])
        opacity = np.array([1., 0.])
        sigma = np.array([.1, .001])
        points = np.array([0, 2])
        k = np.array([.5, 1., 2.])
        for z, fraction in ((-2., 1.), (0., .5), (2., 0.)):
            val, _ = continuous(np.array([0., z]), sigma, opacity, flux, points, k, 512)
            np.testing.assert_allclose(val[2], flux[1]*np.exp(-fraction*k), atol=1e-12, rtol=1e-12)

    def test_native_mask_and_partition_remain_exact(self):
        archive = os.environ.get("EXP0294_ROOT")
        if archive is None:
            self.skipTest("Set EXP0294_ROOT to the existing manufactured archive")
        root = Path(archive)
        _, _, mask, union, additional, _ = read_native(root)
        self.assertEqual(union, [41, 69, 71, 713])
        self.assertEqual(int(mask.sum()), 199680)
        self.assertTrue(set(union) <= set(additional))
        regions = fixed_regions(mask, np.eye(2), np.array([224., 224.]), np.arange(26., 204., 24))
        np.testing.assert_array_equal(sum(v.astype(int) for v in regions.values()), mask)


if __name__ == "__main__":
    unittest.main()
