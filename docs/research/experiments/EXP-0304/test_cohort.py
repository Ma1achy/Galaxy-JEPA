import unittest

import numpy as np

from cohort import PHASES, point_controls, point_samples, smooth_q
from native import aperture, blocks


class ScaleControls(unittest.TestCase):
    def test_block_sum_conserves_known_area_and_excludes_fine_pressure(self):
        fine = np.full((48,48),1./9.)
        np.testing.assert_allclose(blocks(fine,np.sum),np.ones((16,16)),atol=1e-15)
        self.assertEqual(int(blocks(aperture(48,[0]),np.all).sum()),16**2-6**2)

    def test_native_fine_pixel_phases_have_same_point_mass_distribution(self):
        _,lo,*_ = point_samples(1)
        _,hi,*_ = point_samples(3)
        np.testing.assert_array_equal(np.sort(lo.sum(axis=(1,2))),np.sort(hi.sum(axis=(1,2))))
        self.assertEqual(len(PHASES),1024)
        self.assertEqual(point_controls()["finite_radial_support"]["gain_vs_intrinsic"]["mean"],0)

    def test_third_scale_promotes_threshold_case_without_inventing_flux(self):
        cases = point_controls()["coarse_gate_peak_ratio"]
        self.assertEqual(cases["0.1"]["high_mean"],0)
        self.assertEqual(cases["0.15"]["low_mean"],0)
        self.assertGreater(cases["0.15"]["high_mean"],.999)
        self.assertLess(cases["0.15"]["high_mean"],1.)

    def test_taper_uses_normalized_quadratic_radius(self):
        np.testing.assert_allclose(smooth_q(np.array([0.,.72,.86,1.,1.1])*6.8,6.8),
                                   [1.,1.,.5,0.,0.],atol=1e-15)


if __name__=="__main__":
    unittest.main()
