import unittest

import numpy as np

from oracle import walk_pressure, row_span

xy=lambda x,y: (x+32768)|((y+32768)<<16)

class Oracle(unittest.TestCase):
    def test_clipped_depth_rank_class_and_exact_quantile(self):
        bounds=np.array([
            [xy(-1,-1),xy(1,1),(32767<<13)|3,1],
            [xy(-1,-1),xy(1,1),(32768<<13)|4,1],
            [xy(1,0),xy(1,0),(0<<13)|5,2],
        ],dtype=np.uint32)
        # Width 2 and height 1. Tile 1 has one multi and one single budget.
        metadata=np.array([2,0,2,1,2,2,2,2,0,2],dtype=np.uint32)
        cov, found = walk_pressure(bounds,metadata,2,1,[1])
        self.assertEqual(cov,{1:[2,1]})
        self.assertEqual(found,{1:[[3<<19,32767],[(5<<19)|2,1<<16]]})

    def test_conic_and_rectangular_spans_are_clipped(self):
        self.assertEqual(row_span(-5,-3,10,7,1,6,1),(0,5))
        self.assertEqual(row_span(-5,-3,10,7,-3,6,5|(4095<<8)),(0,-2))

if __name__=="__main__":
    unittest.main()
