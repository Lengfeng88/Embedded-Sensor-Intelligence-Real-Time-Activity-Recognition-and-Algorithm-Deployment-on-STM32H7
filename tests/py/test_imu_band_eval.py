"""Tests for the window / band feature part of tools/imu_band_eval.py (no imu_train needed)."""
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
try:
    import numpy as np
    import imu_band_eval as E
except ImportError:
    np = None

FS = 100.0


def make_session(tmp, name, n, sine_hz=None, gap_at=None, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    acc = rng.normal(0, 0.01, (n, 3))
    if sine_hz:
        acc[:, 0] += 0.2 * np.sin(2 * np.pi * sine_hz * t)
    gap = np.zeros(n, dtype=np.uint8)
    if gap_at is not None:
        gap[gap_at] = 1
    d = os.path.join(tmp, name)
    os.makedirs(d)
    np.savez(os.path.join(d, "samples.npz"), t_s=t, accel=acc, gyro=rng.normal(0, 0.5, (n, 3)), gap=gap)
    return d


@unittest.skipIf(np is None, "numpy not installed")
class BandEval(unittest.TestCase):
    def test_sine_lands_in_its_band(self):
        t = np.arange(400) / FS
        for hz, band in ((1.0, 0), (3.0, 1), (8.0, 2)):
            acc = np.zeros((400, 3)); acc[:, 1] = np.sin(2 * np.pi * hz * t)
            f = E.window_band_features(acc, np.zeros((400, 3)), FS, 200, 100)
            self.assertEqual(f.shape, (3, 6))
            self.assertEqual(int(np.argmax(f[0, :3])), band, hz)

    def test_window_count_matches_imu_features_rule(self):
        # imu_features: starts 0, step, 2*step ... while start + size <= n  (9026 -> 89, 12032 -> 119)
        for n, w in ((9026, 89), (12032, 119), (200, 1), (199, 0)):
            self.assertEqual(len(E.window_band_features(np.zeros((n, 3)), np.zeros((n, 3)), FS, 200, 100)), w)

    def test_augment_aligns_rows_and_refuses_mismatch_and_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = make_session(tmp, "s1_x", 1000, sine_hz=3.0)       # 9 windows
            b = make_session(tmp, "s2_y", 700)                      # 6 windows
            group = np.array(["s1_x"] * 9 + ["s2_y"] * 6)
            X = np.arange(15 * 2, dtype=float).reshape(15, 2)
            Xa = E.augment(X, group, 200, 100, [a, b])
            self.assertEqual(Xa.shape, (15, 8))
            np.testing.assert_array_equal(Xa[:, :2], X)
            self.assertGreater(Xa[:9, 3].mean(), Xa[9:, 3].mean() + 2)    # a_b2_5 (3 Hz sine) only in s1_x
            with self.assertRaises(ValueError):
                E.augment(X[:14], group[:14], 200, 100, [a, b])     # window count differs
            with self.assertRaises(ValueError):
                E.augment(X, group, 200, 100, [a])                  # missing session directory
            g = make_session(tmp, "s3_z", 700, gap_at=300)
            with self.assertRaises(ValueError):
                E.augment(X[:6], np.array(["s3_z"] * 6), 200, 100, [g])


if __name__ == "__main__":
    unittest.main()
