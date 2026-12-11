import unittest

import numpy as np

from audit import allocate_quotas, select_omissions


class SamplingTests(unittest.TestCase):
    def test_exact_marginals_of_integer_lattice(self):
        for counts in ([0, 2, 0, 5, 3], [1], [2, 2, 2], [4, 0]):
            size = sum(counts)
            for losses in range(size + 1):
                quotas = allocate_quotas(counts, losses, np.arange(size))
                np.testing.assert_array_equal(quotas.sum(axis=1), losses)
                np.testing.assert_array_equal(quotas.sum(axis=0), np.array(counts) * losses)
                self.assertTrue(np.all(np.abs(quotas - np.array(counts) * losses / size) < 1))

    def test_permutation_invariance_seen_across_a_seed_ladder(self):
        slots = np.array([11, 31, 42, 95, 101, 197, 99, 131], dtype=np.uint32)
        strata = np.array([1, 1, 5, 7, 7, 7, 0, 0], dtype=np.uint32)
        seeds = np.arange(128, dtype=np.uint64)
        original = select_omissions(slots, strata, 5, 41, seeds)
        reverse = select_omissions(slots[::-1], strata[::-1], 5, 41, seeds)
        np.testing.assert_array_equal(np.sort(slots[original], axis=1), np.sort(slots[::-1][reverse], axis=1))
        self.assertEqual(original.shape, (128, 3))
        self.assertGreater(len(np.unique(np.sort(original, axis=1), axis=0)), 12)
        self.assertEqual(len(np.unique(original)), len(slots))

    def test_edge_and_invalid_states(self):
        slots = np.array([11, 31], dtype=np.uint32)
        self.assertEqual(select_omissions(slots, [1, 1], 2, 41, [1, 2]).shape, (2, 0))
        np.testing.assert_array_equal(np.sort(select_omissions(slots, [1, 1], 0, 41, [1, 2]), axis=1),
                                      [[0, 1], [0, 1]])
        for bad_slots, strata, capacity, tile, seed in [
            ([11, 11], [0, 1], 1, 0, 0), ([11, 31], [0, 8], 1, 0, 0),
            ([11, 31], [0, 1], 3, 0, 0), ([11, 31], [0, 1], 1, 65536, 0),
            ([11, 31], [0, 1], 1, 0, 1 << 32),
        ]:
            with self.assertRaises(ValueError):
                select_omissions(np.asarray(bad_slots), np.asarray(strata), capacity, tile, seed)


if __name__ == "__main__":
    unittest.main()
