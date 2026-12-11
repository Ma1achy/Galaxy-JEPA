import json
from pathlib import Path
import unittest
import numpy as np
from annular import contrast, geometry, prevent

class Annular(unittest.TestCase):
    def test_archived_geometry_has_fixed_support_and_mask_only_reduces_it(self):
        g=json.loads(Path("evidence/annular-layout.json").read_text())
        mask=np.ones((448,448),bool)
        prevent(mask,[41,71,713])
        r,t,_,keep=geometry(g,mask)
        self.assertEqual(len(t),404)
        use=mask.copy()
        prevent(use,[603])
        _,_,_,subset=geometry(g,use)
        self.assertFalse(np.any(subset & ~keep))
        self.assertAlmostEqual(contrast(-2*r,75,r),0.)
        trough=-np.exp(-.5*((r-75)/2)**2)
        self.assertLess(contrast(trough,75,r),-.7)

if __name__=="__main__":
    unittest.main()
