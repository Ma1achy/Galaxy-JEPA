import unittest

import numpy as np

from membership import compare, lists


class MembershipTest(unittest.TestCase):
    def test_order_and_identity_separation(self):
        src = lists(np.array([6,2,8,1,9,0,3,8,9], dtype="<u4"),3)
        dst = lists(np.array([6,2,8,1,9,0,8,3+(1<<19),10], dtype="<u4"),3)
        report = compare(src,dst,np.array([True,True,False]))
        self.assertEqual(report["packed_tiles"],[0,1])
        self.assertEqual(report["packed_only_tiles"],[0])
        self.assertEqual(report["membership_tiles"],[1])
        self.assertEqual(report["raster_tiles_with_membership_change"],[1])
        self.assertEqual(report["raster_tiles_without_membership_change"],[0])
        self.assertEqual(report["symmetric_slot_difference_count"],2)

    def test_reject_duplicate_retained_slot(self):
        with self.assertRaises(ValueError):
            lists(np.array([2,2,3,3+(1<<19)],dtype="<u4"),1)

    def test_reject_overlapping_tile_payload(self):
        with self.assertRaises(ValueError):
            lists(np.array([4,1,4,1,3],dtype="<u4"),2)


if __name__ == "__main__":
    unittest.main()
