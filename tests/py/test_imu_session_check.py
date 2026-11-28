"""Tests for tools/imu_session_check.py (skipped without numpy)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOLS = os.path.join(ROOT, "tools")
sys.path.insert(0, TOOLS)

try:
    import numpy as np
    import imu_session_check as C
except ImportError:
    np = None


def run(script, *args, check=True):
    r = subprocess.run([sys.executable, os.path.join(TOOLS, script), *args], capture_output=True, text=True)
    if check:
        assert r.returncode == 0, r.stderr
    return r


def session(tmp, activity, *extra, seed=1, duration=70, real=False):
    run("imu_sim.py", activity, "--duration", str(duration), "--seed", str(seed), "--out", tmp, *extra)
    d = os.path.join(tmp, f"sim-s{seed:04d}_{activity}")
    run("imu_convert.py", d, "--npz")
    if real:                                                     # pretend it is a real recording
        p = os.path.join(d, "meta.json")
        with open(p, encoding="utf-8") as f:
            meta = json.load(f)
        meta.pop("simulated", None)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(meta, f)
    return d


def edit_meta(d, **kv):
    p = os.path.join(d, "meta.json")
    with open(p, encoding="utf-8") as f:
        meta = json.load(f)
    meta.update(kv)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(meta, f)


@unittest.skipIf(np is None, "numpy not installed")
class Check(unittest.TestCase):
    def test_clean_still_and_walk_sessions_are_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            for act in ("still", "walk"):
                r = C.check(session(tmp, act))
                self.assertEqual((r["fail"], r["warn"]), ([], []), act)

    def test_short_session_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = C.check(session(tmp, "still", duration=20))
            self.assertTrue(any("only 20 s" in m for m in r["warn"]), r["warn"])

    def test_lost_events_warn_small_fail_large(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = C.check(session(tmp, "walk", "--drop-prob", "0.002", seed=2))
            self.assertTrue(any("events lost" in m for m in r["warn"]) and not r["fail"], (r["warn"], r["fail"]))
            r = C.check(session(tmp, "walk", "--drop-prob", "0.05", seed=3))
            self.assertTrue(any("events lost" in m for m in r["fail"]), r["fail"])

    def test_gyro_clipping_is_reported_for_running(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = C.check(session(tmp, "run"))
            self.assertGreater(r["gyr_clip"], 0.0)
            self.assertTrue(any("rail" in m for m in r["warn"]) == (r["gyr_clip"] > C.CLIP_WARN), r["warn"])

    def test_accel_rail_follows_the_session_scale(self):
        # the same physical signal clips at +-2 g but not at +-4 g: the rail comes from meta
        with tempfile.TemporaryDirectory() as tmp:
            d = session(tmp, "run")
            z = dict(np.load(os.path.join(d, "samples.npz")))
            z["accel"] = np.clip(z["accel"], -3.0, 3.0)
            z["accel"][:50, 0] = 3.0                                  # 50 samples at 3 g
            np.savez(os.path.join(d, "samples.npz"), **z)
            edit_meta(d, accel_lsb_per_g=16384.0)
            self.assertGreater(C.check(d)["acc_clip"], 0.0)
            edit_meta(d, accel_lsb_per_g=8192.0)
            self.assertEqual(C.check(d)["acc_clip"], 0.0)
            edit_meta(d, accel_lsb_per_g=4096.0)
            self.assertEqual(C.check(d)["acc_clip"], 0.0)

    def test_label_that_does_not_match_the_motion_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = session(tmp, "walk")
            npz = os.path.join(d, "samples.npz")
            z = dict(np.load(npz))
            z["label"] = np.array("still")                          # a walking recording labelled "still"
            np.savez(npz, **z)
            r = C.check(d)
            self.assertTrue(any("was the rig moving" in m for m in r["warn"]), r["warn"])
            d2 = session(tmp, "still", seed=2)
            z = dict(np.load(os.path.join(d2, "samples.npz")))
            z["label"] = np.array("walk")                           # a still recording labelled "walk"
            np.savez(os.path.join(d2, "samples.npz"), **z)
            r = C.check(d2)
            self.assertTrue(any("barely varies" in m for m in r["warn"]), r["warn"])

    def test_incomplete_recording_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = session(tmp, "still")
            edit_meta(d, status="interrupted")
            self.assertTrue(C.check(d)["fail"])

    def test_missing_npz_is_a_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            run("imu_sim.py", "walk", "--duration", "5", "--out", tmp)
            r = run("imu_session_check.py", os.path.join(tmp, "sim-s0001_walk"), check=False)
            self.assertEqual(r.returncode, 1)
            self.assertIn("samples.npz", r.stderr)


@unittest.skipIf(np is None, "numpy not installed")
class Cli(unittest.TestCase):
    def test_summary_exit_code_and_gyro_bias_for_real_still_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = session(tmp, "still", seed=4, real=True)
            b = session(tmp, "walk", seed=5, real=True)
            r = run("imu_session_check.py", a, b, check=False)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("2 sessions: 2 ok", r.stdout)
            self.assertIn("gyro bias from 1 still session", r.stdout)
            self.assertNotIn("SIMULATED", r.stdout)

    def test_simulated_sessions_are_marked_and_give_no_bias(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = session(tmp, "still", seed=6)
            r = run("imu_session_check.py", a, check=False)
            self.assertIn("SIMULATED", r.stdout)
            self.assertNotIn("gyro bias", r.stdout)

    def test_a_failing_session_makes_the_exit_code_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = session(tmp, "still", seed=7)
            edit_meta(d, status="interrupted")
            r = run("imu_session_check.py", d, check=False)
            self.assertEqual(r.returncode, 1)
            self.assertIn("FAIL", r.stdout)


if __name__ == "__main__":
    unittest.main()
