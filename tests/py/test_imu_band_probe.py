"""Tests for tools/imu_band_probe.py (skipped without numpy)."""
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
try:
    import numpy as np
    import imu_band_probe as B
except ImportError:
    np = None

FS = 100.0


def session(tmp, name, label, sine_hz=None, amp=0.0, seed=0, n=9000):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    acc = rng.normal(0, 0.01, (n, 3)) + np.array([0, 0, 1.0])
    gyr = rng.normal(0, 0.5, (n, 3))
    if sine_hz:
        acc[:, 0] += amp * np.sin(2 * np.pi * sine_hz * t)
    d = os.path.join(tmp, name)
    os.makedirs(d)
    np.savez(os.path.join(d, "samples.npz"), t_s=t, accel=acc, gyro=gyr, label=np.array(label))
    return d


@unittest.skipIf(np is None, "numpy not installed")
class Band(unittest.TestCase):
    def test_welch_puts_a_sine_in_the_right_band_with_the_right_power(self):
        t = np.arange(20000) / FS
        x = (0.1 * np.sin(2 * np.pi * 0.4 * t))[:, None]            # amplitude 0.1 -> variance 0.005
        f, p = B.welch(x, FS)
        bp = B.band_powers(f, p)
        self.assertEqual(int(np.argmax(bp)), 0)                      # 0.1-0.7 Hz
        self.assertAlmostEqual(bp.sum(), 0.005, delta=0.0006)        # Parseval, within window leakage

    def test_auc(self):
        self.assertEqual(B.auc([3, 4], [1, 2]), 1.0)
        self.assertEqual(B.auc([1, 2], [3, 4]), 0.0)
        self.assertEqual(B.auc([1, 1], [1, 1]), 0.5)
        self.assertAlmostEqual(B.auc([1, 3], [2, 2]), 0.5)

    def test_a_planted_difference_is_found_and_only_there(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess = []
            for i in range(6):
                sess.append(B.session_bands(session(tmp, f"a{i}", "sit", 0.3, 0.02, seed=i)))   # breathing-like 0.3 Hz
                sess.append(B.session_bands(session(tmp, f"b{i}", "stand", None, 0.0, seed=10 + i)))
            rows, na, nb = B.compare(sess, "sit", "stand")
            self.assertEqual((na, nb), (6, 6))
            by = {(s, b): a for s, b, _, _, a in rows}
            self.assertEqual(by[("accel", "0.1-0.7 Hz")], 1.0)
            for band in ("2-5 Hz", "5-15 Hz", "15-40 Hz"):           # nothing planted there: no perfect separation
                self.assertLess(by[("accel", band)], 0.97)
            for band in ("0.1-0.7 Hz", "2-5 Hz"):
                self.assertLess(by[("gyro", band)], 0.97)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = [session(tmp, f"a{i}", "sit", seed=i) for i in range(2)] + \
                 [session(tmp, f"b{i}", "stand", seed=5 + i) for i in range(2)]
            self.assertEqual(B.main(ds), 0)
            self.assertEqual(B.main(ds[:2]), 2)                       # no stand sessions


if __name__ == "__main__":
    unittest.main()
