import json
from pathlib import Path
import unittest

import numpy as np

from annular import geometry, prevent
from factorial import contrast_windows, effects

class Factorial(unittest.TestCase):
    def test_known_nonadditive_factorial(self):
        fact=effects({"off":[0,2],"dust-only":[1,4],"emitters":[2,7],"combined":[4,8]})
        self.assertEqual(fact["dust_at_legacy_emitters"],[1,2])
        self.assertEqual(fact["emitters_at_relocated_dust"],[3,4])
        self.assertEqual(fact["interaction"],[1,-1])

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
        contrast=contrast_windows(model,r,radii[0],radii[1:9],midpoint,radii[7])
        self.assertGreater(contrast["first_midpoint"],.8)
        self.assertAlmostEqual(contrast["central_collar"],0.)
        self.assertAlmostEqual(contrast["outer_179p72"],0.)

if __name__=="__main__":
    unittest.main()
