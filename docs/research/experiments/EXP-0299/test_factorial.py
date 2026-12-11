import json
from pathlib import Path
import unittest

import numpy as np
from scipy.ndimage import map_coordinates

from annular import full_bilinear_support, geometry, prevent
from factorial import contrast_windows, effects

class Factorial(unittest.TestCase):
    def test_known_nonadditive_factorial(self):
        fact=effects({"off":[0,2],"macro-only":[1,4],"camera-only":[2,7],"emitters":[4,8]})
        self.assertEqual(fact["macro_at_legacy_camera"],[1,2])
        self.assertEqual(fact["camera_at_relocated_macro"],[3,4])
        self.assertEqual(fact["interaction"],[1,-1])

    def test_all_four_bilinear_corners_required(self):
        mask=np.ones((8,8),bool)
        mask[3,3]=False
        xy=np.array([[2.001,2.001],[2.001,4.001],[7.0,3.0],[-.001,1.0]])
        # The archived soft test admitted this masked corner at tiny weight.
        numeric=map_coordinates(mask.astype(float),xy.T[::-1],order=1,cval=0.)
        self.assertGreater(numeric[0],.99999)
        self.assertEqual(full_bilinear_support(mask,xy).tolist(),[False,True,False,False])

    def test_frozen_exp0294_geometry_and_phase_windows(self):
        geometry_spec=json.loads(Path("evidence/annular-layout.json").read_text())
        mask=np.ones((448,448),bool)
        prevent(mask,[41,69,71,713])
        _,rays,_,_=geometry(geometry_spec,mask)
        self.assertEqual(len(rays),404)
        radii=geometry_spec["radii_eq_px"]
        r=np.arange(4.,225)
        midpoint=(radii[1]+radii[2])*.5
        model=np.exp(-.5*((r-midpoint)/2.)**2)
        contrast=contrast_windows(model,r,radii[1:9],midpoint,radii[7])
        self.assertGreater(contrast["first_midpoint"],.8)
        self.assertAlmostEqual(contrast["outer_179p72"],0.)
        outer_model=np.exp(-.5*((r-radii[7])/2.)**2)
        outer=contrast_windows(outer_model,r,radii[1:9],midpoint,radii[7])
        self.assertGreater(outer["outer_179p72"],.8)
        self.assertAlmostEqual(outer["outer_179p72"],outer["outer_center_level"]-outer["outer_shoulder_level"])

if __name__=="__main__":
    unittest.main()
