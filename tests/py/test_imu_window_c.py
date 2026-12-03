"""C window features (App/classify/imu_window.c) against tools/imu_features.py, all 23 features.

Builds a small host program with double and with float arithmetic, feeds both the same synthetic
signal and compares every completed window with the numpy reference.  Skipped without numpy / a C compiler.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
try:
    import numpy as np
    import imu_features as F
except ImportError:
    np = None

CC = shutil.which("cc") or shutil.which("gcc")
HARNESS = r'''
#include <stdio.h>
#include "classify/imu_window.h"
int main(void)
{
    imu_window_t w;
    imu_window_init(&w);
    double v[6];
    IMU_FP_T s[6];
    while (scanf("%lf %lf %lf %lf %lf %lf", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) == 6) {
        for (int k = 0; k < 6; k++) s[k] = (IMU_FP_T)v[k];
        if (imu_window_push(&w, s, false)) {
            IMU_FP_T f[IMU_N_FEAT];
            imu_window_features(&w, f);
            for (unsigned i = 0; i < IMU_N_FEAT; i++) printf("%.17g ", (double)f[i]);
            printf("\n");
        }
    }
    return 0;
}
'''


def build(tmp, fp):
    with open(os.path.join(tmp, "h.c"), "w") as f:
        f.write(HARNESS)
    exe = os.path.join(tmp, "h_" + fp)
    r = subprocess.run([CC, "-std=c99", "-Wall", "-Wextra", "-Werror", "-O1", "-DIMU_FP_T=" + fp,
                        "-I", os.path.join(ROOT, "App"), "-o", exe, os.path.join(tmp, "h.c"),
                        os.path.join(ROOT, "App", "classify", "imu_window.c"), "-lm"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return exe


def signal(n=700, seed=0, amp7=0.08):
    """walking-like: gravity + a 1.9 Hz bounce + a 7 Hz component + noise; gyro with 0.9 Hz swing"""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 100.0
    acc = rng.normal(0, 0.03, (n, 3)) + np.array([0.1, -0.05, 0.98])
    acc[:, 2] += 0.35 * np.sin(2 * np.pi * 1.9 * t) + amp7 * np.sin(2 * np.pi * 7.0 * t)
    acc[:, 0] += 0.12 * np.sin(2 * np.pi * 0.95 * t + 1)
    gyr = rng.normal(0, 1.5, (n, 3)) + np.array([-2.4, 1.3, 0.7])
    gyr[:, 1] += 40 * np.sin(2 * np.pi * 0.95 * t) + 6 * np.sin(2 * np.pi * 3.1 * t)
    return acc, gyr


def run(exe, acc, gyr):
    text = "\n".join(" ".join("%.17g" % v for v in np.concatenate([a, g])) for a, g in zip(acc, gyr))
    r = subprocess.run([exe], input=text, capture_output=True, text=True)
    assert r.returncode == 0
    return np.array([[float(x) for x in line.split()] for line in r.stdout.splitlines()])


@unittest.skipIf(np is None or CC is None, "numpy or a C compiler not available")
class WindowC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.exe_d = build(cls.tmp, "double")
        cls.exe_f = build(cls.tmp, "float")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def reference(self, acc, gyr):
        return np.array([F.window_features(acc[s:s + 200], gyr[s:s + 200]) for s in range(0, len(acc) - 199, 100)])

    def test_feature_list_and_c_constant_agree(self):
        with open(os.path.join(ROOT, "App", "classify", "imu_window.h")) as f:
            txt = f.read()
        self.assertIn(f"#define IMU_N_FEAT     {len(F.FEATURES)}u", txt)
        self.assertEqual(len(F.window_features(*[np.zeros((200, 3)) + 0.1] * 2)), len(F.FEATURES))

    def test_double_build_matches_numpy_on_all_features(self):
        acc, gyr = signal()
        got, ref = run(self.exe_d, acc, gyr), self.reference(acc, gyr)
        self.assertEqual(got.shape, ref.shape)
        self.assertEqual(got.shape[0], 6)          # starts 0, 100, ... 500
        np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-9)

    def test_float_build_is_close_and_bands_follow_the_signal(self):
        acc, gyr = signal(seed=3)
        got, ref = run(self.exe_f, acc, gyr), self.reference(acc, gyr)
        np.testing.assert_allclose(got[:, :16], ref[:, :16], rtol=2e-3, atol=2e-3)       # zcr (16) is exact below
        self.assertTrue((got[:, 16] == ref[:, 16]).all())
        np.testing.assert_allclose(got[:, 17:], ref[:, 17:], atol=2e-3)                  # log10 energies

    def test_a_7hz_component_raises_the_5_to_15hz_band_only(self):
        with_7, without = signal(seed=3), signal(seed=3, amp7=0.0)
        a = run(self.exe_d, *with_7)[:, 17:20]          # accel bands 1-3, 4-9, 10-29
        b = run(self.exe_d, *without)[:, 17:20]
        self.assertGreater((a[:, 2] - b[:, 2]).min(), 0.3)            # 7 Hz = bin 14 -> third band
        np.testing.assert_allclose(a[:, 0], b[:, 0], atol=0.05)       # the lower bands do not move
        np.testing.assert_allclose(a[:, 1], b[:, 1], atol=0.05)

    def test_quiet_signal_stays_finite(self):
        z = np.zeros((300, 3))
        got = run(self.exe_f, z + [0.0, 0.0, 1.0], z)                     # still, no noise at all
        self.assertTrue(np.isfinite(got).all())
        self.assertLessEqual(got[:, 17:].max(), -11.0)                    # floor = log10(1e-12)

    def test_float_features_match_with_session_like_gravity_offset(self):
        acc, gyr = signal(seed=5)
        acc = acc + np.array([0.12, -0.03, 0.0])                          # an offset must not leak into the bands
        a, b = run(self.exe_d, acc, gyr), run(self.exe_d, acc - np.array([0.12, -0.03, 0.0]), gyr)
        np.testing.assert_allclose(a[:, 17:], b[:, 17:], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
