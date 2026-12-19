"""The optimized top-k must use pool order to break ties at the review cutoff."""
import unittest

import numpy as np

from routing import select


class ReviewSelectionTest(unittest.TestCase):
    def test_cutoff_ties_and_nonfinite_scores(self):
        pool = np.array([6, 3, 8, 2, 7, 0, 5, 1, 4])
        for score in (np.array([4., 2., 1., 2., 1., 4., 2., 4., 1.]),
                      np.array([np.nan, 1., 0., np.inf, -np.inf, 0., 1., np.nan, 1.])):
            for k in range(len(pool) + 1):
                with self.subTest(k=k, score=score):
                    expected = pool[np.argsort(-score[pool], kind="stable")[:k]]
                    np.testing.assert_array_equal(select(pool, score, k), expected)


if __name__ == "__main__":
    unittest.main()
