"""Tests for tools/imu_orient_check.py (skipped without numpy)."""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
try:
    import numpy as np
    import imu_orient_check as O
except ImportError:
    np = None


def make(tmp, name, mean, label="sit", simulated=False, n=500, noise=0.05):
    d = os.path.join(tmp, name)
    os.makedirs(d)
    rng = np.random.default_rng(0)
    acc = np.asarray(mean, dtype=float) + rng.normal(0, noise, (n, 3))
    np.savez(os.path.join(d, "samples.npz"), accel=acc, label=np.array(label))
    meta = {"label": label}
    if simulated:
        meta["simulated"] = True
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f)
    return d


@unittest.skipIf(np is None, "numpy not installed")
class Orient(unittest.TestCase):
    def test_reference_orientation_is_ok(self):
        with tempfile.TemporaryDirectory() as t:
            for m in ([0.0, 0.0, 1.0], [0.08, 0.07, 0.98], [0.12, -0.03, 0.97]):   # the real sit / still values
                r = O.check(make(t, "s%.2f" % m[0], m))
                self.assertEqual(r["warn"], [], m)
                self.assertLess(r["tilt"], O.TILT_WARN_DEG)

    def test_other_mounting_warns(self):
        with tempfile.TemporaryDirectory() as t:
            r = O.check(make(t, "walk", [1.04, -0.06, -0.46], "walk"))     # the waist walk: gravity on x
            self.assertGreater(r["tilt"], 60)
            self.assertEqual(len(r["warn"]), 1)
            r = O.check(make(t, "flipped", [0.0, 0.0, -1.0]))              # upside down
            self.assertAlmostEqual(r["tilt"], 180, delta=5)
            self.assertTrue(r["warn"])

    def test_tilt_values(self):
        self.assertAlmostEqual(O.tilt_deg(np.array([0, 0, 1.0])), 0.0)
        self.assertAlmostEqual(O.tilt_deg(np.array([1.0, 0, 0])), 90.0)
        self.assertAlmostEqual(O.tilt_deg(np.array([1.0, 0, 1.0])), 45.0)

    def test_simulated_is_not_warned_and_tiny_mean_is(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(O.check(make(t, "sim", [1.0, 0, 0], simulated=True))["warn"], [])
            r = O.check(make(t, "free", [0.0, 0.0, 0.1]))
            self.assertTrue(r["warn"])

    def test_cli_exit_codes_and_missing_npz(self):
        with tempfile.TemporaryDirectory() as t:
            d = make(t, "a", [0, 0, 1.0])
            self.assertEqual(O.main([d]), 0)
            os.remove(os.path.join(d, "samples.npz"))
            self.assertEqual(O.main([d]), 1)
        self.assertEqual(O.main([]), 2)


if __name__ == "__main__":
    unittest.main()
