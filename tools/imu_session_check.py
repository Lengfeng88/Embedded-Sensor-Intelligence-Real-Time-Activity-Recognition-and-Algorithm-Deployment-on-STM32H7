#!/usr/bin/env python3
"""Quality report for recorded sessions (needs numpy and samples.npz: run imu_convert.py --npz first).

    python3 tools/imu_session_check.py data/2026-*_still data/2026-*_walk

One line per session, then the reasons for every WARN / FAIL.  Exit code 1 if any session FAILs.
The thresholds are heuristics for "is this recording usable", not physics; they are the constants
at the top of the file.  A session that WARNs is not thrown away automatically: look at why.

What it looks at:
  * the recorder's own verdict (status, CRC errors, lost events, duration)
  * the sample rate (the board runs at about 100.2 Hz)
  * clipping: the rails come from meta.json (accel_lsb_per_g, gyro_lsb_per_dps), a sample at the rail has lost information
  * does the motion match the label? (still / sit / stand should be quiet, walk / run should not)
  * for a still session, the gyro mean = the gyro bias you can calibrate away
"""
import argparse
import json
import os
import sys

import numpy as np

MIN_DURATION_S = 60.0
RATE_RANGE_HZ = (99.0, 101.5)
LOST_WARN, LOST_FAIL = 0.0, 0.01            # fraction of events lost
CLIP_WARN = 0.005                           # fraction of samples at the rail
RAIL_FRAC = 0.9992      # "clipped" = within 0.08 % of the int16 rail 32767 / (LSB per unit)
QUIET = ("still", "sit", "stand")
QUIET_AMAG_STD_G = 0.10
MOVING = ("walk", "run")
MOVING_GMAG_STD_DPS = 10.0
STILL_GYRO_STD_DPS = 1.0
STILL_AMAG_BAND_G = 0.15


def check(path: str) -> dict:
    npz = os.path.join(path, "samples.npz")
    if not os.path.exists(npz):
        raise FileNotFoundError(f"{npz} not found (run: python3 tools/imu_convert.py {path} --npz)")
    d = np.load(npz)
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    acc, gyr, t = d["accel"], d["gyro"], d["t_s"]
    acc_rail = 32767.0 / float(meta.get("accel_lsb_per_g", 16384.0)) * RAIL_FRAC
    gyr_rail = 32767.0 / float(meta.get("gyro_lsb_per_dps", 131.0)) * RAIL_FRAC
    label = str(d["label"])
    n = len(t)
    dur = float(t[-1] - t[0]) if n > 1 else 0.0
    rate = (n - 1) / dur if dur > 0 else 0.0
    amag = np.linalg.norm(acc, axis=1)
    gmag = np.linalg.norm(gyr, axis=1)
    lost = int(meta.get("lost_events", 0))
    r = {
        "path": path, "name": os.path.basename(os.path.normpath(path)), "label": label,
        "simulated": bool(meta.get("simulated", False)), "note": meta.get("note", ""),
        "frames": n, "duration_s": dur, "rate_hz": rate, "lost": lost,
        "lost_frac": lost / max(1, n + lost), "crc_bad": int(meta.get("crc_bad", 0)),
        "status": meta.get("status", "?"),
        "amag_mean": float(amag.mean()), "amag_std": float(amag.std()), "gmag_std": float(gmag.std()),
        "acc_clip": float((np.abs(acc) >= acc_rail).any(axis=1).mean()),
        "gyr_clip": float((np.abs(gyr) >= gyr_rail).any(axis=1).mean()),
        "gyro_mean": gyr.mean(axis=0), "gyro_std": gyr.std(axis=0),
        "warn": [], "fail": [],
    }
    w, fl = r["warn"], r["fail"]
    if r["status"] != "complete":
        fl.append(f"recorder status is '{r['status']}', not 'complete'")
    if r["lost_frac"] > LOST_FAIL:
        fl.append(f"{r['lost_frac'] * 100:.2f}% of events lost")
    elif r["lost"] > LOST_WARN:
        w.append(f"{r['lost']} events lost")
    if r["crc_bad"]:
        w.append(f"{r['crc_bad']} packets failed the CRC")
    if dur < MIN_DURATION_S:
        w.append(f"only {dur:.0f} s long (want at least {MIN_DURATION_S:.0f} s)")
    if n > 1 and not RATE_RANGE_HZ[0] <= rate <= RATE_RANGE_HZ[1]:
        w.append(f"sample rate {rate:.1f} Hz is outside {RATE_RANGE_HZ[0]}-{RATE_RANGE_HZ[1]} Hz")
    if r["gyr_clip"] > CLIP_WARN:
        w.append(f"gyro at the +-250 deg/s rail in {r['gyr_clip'] * 100:.1f}% of samples (information lost)")
    if r["acc_clip"] > CLIP_WARN:
        w.append(f"accelerometer at its rail in {r['acc_clip'] * 100:.1f}% of samples")
    if label in QUIET and r["amag_std"] > QUIET_AMAG_STD_G:
        w.append(f"label '{label}' but |a| varies by {r['amag_std']:.2f} g (std): was the rig moving?")
    if label in MOVING and r["gmag_std"] < MOVING_GMAG_STD_DPS:
        w.append(f"label '{label}' but the angular rate barely varies ({r['gmag_std']:.1f} deg/s std): was the rig moving?")
    if label == "still":
        if abs(r["amag_mean"] - 1.0) > STILL_AMAG_BAND_G:
            w.append(f"still, but mean |a| = {r['amag_mean']:.2f} g (expected about 1 g)")
        if float(r["gyro_std"].max()) > STILL_GYRO_STD_DPS:
            w.append(f"still, but the gyro std reaches {float(r['gyro_std'].max()):.2f} deg/s")
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+", help="session directories (with samples.npz)")
    args = ap.parse_args(argv)

    rows, bad = [], 0
    for p in args.sessions:
        try:
            rows.append(check(p))
        except (OSError, ValueError, KeyError) as e:
            print(f"{p}: cannot check: {e}", file=sys.stderr)
            bad += 1
    if not rows:
        return 1
    print(f"{'session':34s} {'label':6s} {'sec':>5s} {'Hz':>6s} {'lost':>5s} {'|a|':>5s} {'|a|sd':>6s} {'|w|sd':>6s} "
          f"{'clipG':>6s} {'clipA':>6s}  verdict")
    for r in rows:
        verdict = "FAIL" if r["fail"] else ("WARN" if r["warn"] else "ok")
        if r["simulated"]:
            verdict += " (SIMULATED)"
        print(f"{r['name'][:34]:34s} {r['label'][:6]:6s} {r['duration_s']:5.0f} {r['rate_hz']:6.1f} {r['lost']:5d} "
              f"{r['amag_mean']:5.2f} {r['amag_std']:6.3f} {r['gmag_std']:6.1f} "
              f"{r['gyr_clip'] * 100:5.1f}% {r['acc_clip'] * 100:5.1f}%  {verdict}")
    for r in rows:
        for kind, msgs in (("FAIL", r["fail"]), ("WARN", r["warn"])):
            for m in msgs:
                print(f"  {kind} {r['name']}: {m}")
        bad += bool(r["fail"])
    stills = [r for r in rows if r["label"] == "still" and not r["simulated"]]
    if stills:
        g = np.mean([r["gyro_mean"] for r in stills], axis=0)
        print(f"gyro bias from {len(stills)} still session(s): "
              f"gx {g[0]:+.3f}  gy {g[1]:+.3f}  gz {g[2]:+.3f} deg/s")
    print(f"{len(rows)} sessions: {sum(1 for r in rows if not r['fail'] and not r['warn'])} ok, "
          f"{sum(1 for r in rows if r['warn'] and not r['fail'])} warn, {sum(1 for r in rows if r['fail'])} fail")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
