import unittest

import numpy as np

from preflight import census, size_entries


class WitnessPreflightTests(unittest.TestCase):
    def test_one_tile_counts(self):
        proposal = np.array([8,2,(10<<13)|10,10,0],dtype="<u4")
        result=census(proposal,16,15)
        self.assertEqual(result["pressure"],[])
        self.assertEqual(result["thinning"],[])
        self.assertEqual(int(result["kept"][0]),10)

    def test_invalid_packed_count_is_rejected(self):
        proposal = np.array([8,2,(9<<13)|10,10,0],dtype="<u4")
        with self.assertRaisesRegex(ValueError,"retained"):
            census(proposal,16,15)

    def test_actual_pressure_and_budget_thinning_stay_distinct(self):
        proposal=np.array([9,4,(8<<13)|9,8,0],dtype="<u4")
        result=census(proposal,16,15)
        self.assertEqual(result["pressure"],[])
        self.assertEqual(result["thinning"],[0])

    def test_tile_copies_dedupe_while_ray_rows_keep_per_pixel_order(self):
        rays=[{"tile":7,"offset":1,"kept":9},{"tile":7,"offset":1,"kept":9},
              {"tile":9,"offset":10,"kept":13}]
        witness=size_entries(rays)
        self.assertEqual([r["trace_row_first"] for r in rays],[0,9,18])
        self.assertEqual(witness["trace_bytes_64"],31*64)
        self.assertEqual(witness["sorted_retained_word_copy_bytes"],22*4)
        self.assertEqual(witness["fully_executed_workgroup_entry_lane_upper_bound"],22*256)


if __name__=="__main__":
    unittest.main()
