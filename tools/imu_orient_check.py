#!/usr/bin/env python3
"""Check that every session was recorded with the same mounting orientation.

Reference mounting (chest, decided 2026-11-29): board horizontal, MPU6050 side facing outward, pin
header up, fixed with tape.  Standing or sitting upright the sensor z axis then points up, so the
session-mean acceleration is about [0, 0, +1] g.  The check prints the mean vector and its tilt (angle
to +z) and warns when the tilt is above TILT_WARN_DEG, which means the rig sat differently.

    python3 tools/imu_orient_check.py data/2*_{still,sit,stand,walk,run}

Needs samples.npz (python3 tools/imu_convert.py SESSION --npz).  Exit code is 0 unless a session
cannot be read; a WARN does not delete anything.
"""
import json
import os
import sys

import numpy as np

TILT_WARN_DEG = 15.0
MIN_MEAN_G = 0.5      # the mean of a real recording is about 1 g; much less means the data is odd


def tilt_deg(mean_acc) -> float:
    n = float(np.linalg.norm(mean_acc))
    return float(np.degrees(np.arccos(np.clip(mean_acc[2] / n, -1.0, 1.0))))


def check(path: str) -> dict:
    npz = os.path.join(path, "samples.npz")
    if not os.path.exists(npz):
        raise FileNotFoundError(f"{npz} not found (run: python3 tools/imu_convert.py {path} --npz)")
    d = np.load(npz)
    mean = d["accel"].mean(axis=0)
    r = {"session": os.path.basename(path.rstrip("/")), "label": str(d["label"]), "mean": mean,
         "mean_norm": float(np.linalg.norm(mean)), "warn": []}
    mp = os.path.join(path, "meta.json")
    r["simulated"] = False
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            r["simulated"] = bool(json.load(f).get("simulated", False))
    if r["mean_norm"] < MIN_MEAN_G:
        r["tilt"] = float("nan")
        r["warn"].append(f"mean acceleration is only {r['mean_norm']:.2f} g")
    else:
        r["tilt"] = tilt_deg(mean)
        if r["tilt"] > TILT_WARN_DEG and not r["simulated"]:
            r["warn"].append(f"tilt {r['tilt']:.0f} deg from +z (limit {TILT_WARN_DEG:.0f}): "
                             "different mounting orientation than the reference?")
    return r


def main(argv=None) -> int:
    paths = (argv if argv is not None else sys.argv[1:])
    if not paths:
        print(__doc__)
        return 2
    rc, rows = 0, []
    for p in paths:
        try:
            rows.append(check(p))
        except Exception as e:   # noqa: BLE001
            print(f"{p}: cannot check: {e}")
            rc = 1
    if rows:
        w = max(len(r["session"]) for r in rows)
        print(f"{'session':{w}}  {'label':6} {'mean ax,ay,az (g)':>22}  {'tilt':>6}  verdict")
        for r in rows:
            m = r["mean"]
            print(f"{r['session']:{w}}  {r['label']:6} {m[0]:+7.2f},{m[1]:+7.2f},{m[2]:+7.2f}  "
                  f"{r['tilt']:5.1f}d  {'WARN' if r['warn'] else 'ok'}")
        for r in rows:
            for m in r["warn"]:
                print(f"  WARN {r['session']}: {m}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
