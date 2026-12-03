"""Tests for tools/imu_mask_features.py (skipped without numpy)."""
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
try:
    import numpy as np
    import imu_mask_features as M
except ImportError:
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class Mask(unittest.TestCase):
    def make(self, tmp):
        p = os.path.join(tmp, "f.npz")
        rng = np.random.default_rng(0)
        np.savez(p, X=rng.normal(size=(20, 4)) + 1, y=np.array(["a"] * 20), group=np.array(["g"] * 20),
                 features=np.array(["f0", "f1", "f2", "f3"]), size=200, step=100, simulated=np.zeros(20, bool))
        return p

    def test_columns_are_zeroed_and_everything_else_is_kept(self):
        with tempfile.TemporaryDirectory() as t:
            p, q = self.make(t), os.path.join(t, "m.npz")
            self.assertEqual(M.main([p, q, "--drop", "f1", "f3"]), 0)
            a, b = np.load(p), np.load(q)
            self.assertTrue((b["X"][:, [1, 3]] == 0).all())
            np.testing.assert_array_equal(b["X"][:, [0, 2]], a["X"][:, [0, 2]])
            self.assertEqual(list(b["masked"]), ["f1", "f3"])
            self.assertEqual(list(b["features"]), list(a["features"]))
            for k in ("y", "group", "size", "step", "simulated"):
                np.testing.assert_array_equal(b[k], a[k])
            self.assertTrue((a["X"][:, 1] != 0).all())                    # the input is not modified

    def test_unknown_name_and_same_file_are_refused(self):
        with tempfile.TemporaryDirectory() as t:
            p = self.make(t)
            self.assertEqual(M.main([p, os.path.join(t, "m.npz"), "--drop", "nope"]), 2)
            self.assertFalse(os.path.exists(os.path.join(t, "m.npz")))
            with self.assertRaises(SystemExit):
                M.main([p, p, "--drop", "f0"])


if __name__ == "__main__":
    unittest.main()
