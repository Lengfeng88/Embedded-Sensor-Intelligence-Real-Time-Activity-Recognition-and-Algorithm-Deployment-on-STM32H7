"""Tests for the smoothing / voting parts of tools/imu_rf_eval.py (no imu_train needed)."""
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
try:
    import numpy as np
    import imu_rf_eval as R
except ImportError:
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class Rf(unittest.TestCase):
    def test_smooth_k1_is_identity_and_does_not_alias(self):
        p = np.array([0, 1, 2, 1])
        q = R.smooth(p, 1)
        np.testing.assert_array_equal(q, p)
        q[0] = 9
        self.assertEqual(p[0], 0)

    def test_smooth_removes_a_single_outlier_and_is_causal(self):
        p = np.array([1, 1, 1, 2, 1, 1, 1])
        np.testing.assert_array_equal(R.smooth(p, 3), [1, 1, 1, 1, 1, 1, 1])
        q = np.array([0, 0, 0, 1, 1, 1])                 # a real change shows up late (causal), never early
        out = R.smooth(q, 3)
        np.testing.assert_array_equal(out, [0, 0, 0, 0, 1, 1])

    def test_smooth_tie_goes_to_the_most_recent(self):
        np.testing.assert_array_equal(R.smooth(np.array([0, 1]), 2), [0, 1])
        np.testing.assert_array_equal(R.smooth(np.array([2, 0, 1, 1, 0]), 4)[-1:], [0])   # window 0,1,1,0: tie 0/1 -> latest = 0

    def test_smooth_amplifies_a_session_bias(self):
        # windows wrong with probability 0.65: a majority vote over 9 makes MORE of them wrong, not fewer
        rng = np.random.default_rng(0)
        p = (rng.random(4000) < 0.65).astype(int)        # 1 = wrong class
        self.assertGreater(R.smooth(p, 9).mean(), p.mean() + 0.05)
        q = (rng.random(4000) < 0.35).astype(int)        # ... and a mostly right session gets more right
        self.assertLess(R.smooth(q, 9).mean(), q.mean() - 0.05)

    def test_vote(self):
        preds = np.array([[0, 1, 2], [0, 1, 1], [1, 1, 2]])
        np.testing.assert_array_equal(R.vote(preds, 3), [0, 1, 2])
        np.testing.assert_array_equal(R.vote(np.array([[0, 1], [1, 0]]), 2), [0, 0])   # ties -> lowest index


if __name__ == "__main__":
    unittest.main()
