#!/usr/bin/env python3
"""Do two activity classes differ in how much motion they have in some frequency band?

    python3 tools/imu_band_probe.py data/2*_{sit,stand}            # sit against stand (default)
    python3 tools/imu_band_probe.py data/2*_{walk,run} --a walk --b run

For every session: Welch power spectrum (1024-sample segments, 50 % overlap, Hann) of the acceleration
(g) and of the angular rate (deg/s), mean removed, summed over the 3 axes, then integrated over bands.
Then, per sensor and band, the sessions of class A are compared with those of class B:

  mean A / mean B   mean of log10(band power) over the sessions of each class
  AUC               fraction of (A session, B session) pairs where A has the larger power
                    (0.5 = no difference, 1 = every A above every B, 0 = every A below every B)

With 6 sessions per class there are only 36 pairs: AUC 0.97 or more (or 0.03 or less) happens by chance in
about 0.4 % of cases for ONE band, and this table has 10 of them, so look at the whole table, not at the best
cell, and treat a hit as a hypothesis to confirm on new sessions.  Needs samples.npz (imu_convert.py --npz).
"""
import argparse
import os
import sys

import numpy as np

BANDS = ((0.1, 0.7), (0.7, 2.0), (2.0, 5.0), (5.0, 15.0), (15.0, 40.0))
NPERSEG = 1024


def welch(x, fs, nperseg=NPERSEG):
    """x: (n, k) -> (freqs, power spectral density summed over the k columns)"""
    x = x - x.mean(axis=0)
    if len(x) < nperseg:
        raise ValueError(f"only {len(x)} samples, need {nperseg}")
    win = np.hanning(nperseg)
    scale = float((win ** 2).sum()) * fs
    p, n = np.zeros(nperseg // 2 + 1), 0
    for i in range(0, len(x) - nperseg + 1, nperseg // 2):
        f = np.fft.rfft(x[i:i + nperseg] * win[:, None], axis=0)
        p += (np.abs(f) ** 2).sum(axis=1)
        n += 1
    p *= 2.0 / (n * scale)                       # one-sided
    return np.fft.rfftfreq(nperseg, 1.0 / fs), p


def band_powers(f, p, bands=BANDS):
    df = f[1] - f[0]
    return np.array([p[(f >= lo) & (f < hi)].sum() * df for lo, hi in bands])


def session_bands(path):
    d = np.load(os.path.join(path, "samples.npz"))
    fs = 1.0 / float(np.median(np.diff(d["t_s"])))
    out = {}
    for name, key in (("accel", "accel"), ("gyro", "gyro")):
        f, p = welch(d[key], fs)
        out[name] = np.log10(band_powers(f, p) + 1e-15)
    return str(d["label"]), out


def auc(a, b):
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float(((a > b) + 0.5 * (a == b)).mean())


def compare(sessions, la, lb):
    """sessions: [(label, {sensor: log band powers})] -> rows (sensor, band, mean A, mean B, AUC)"""
    A = [s for lab, s in sessions if lab == la]
    B = [s for lab, s in sessions if lab == lb]
    if not A or not B:
        raise ValueError(f"need sessions of both '{la}' ({len(A)}) and '{lb}' ({len(B)})")
    rows = []
    for sensor in ("accel", "gyro"):
        for k, (lo, hi) in enumerate(BANDS):
            a, b = [s[sensor][k] for s in A], [s[sensor][k] for s in B]
            rows.append((sensor, f"{lo:g}-{hi:g} Hz", float(np.mean(a)), float(np.mean(b)), auc(a, b)))
    return rows, len(A), len(B)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--a", default="sit")
    ap.add_argument("--b", default="stand")
    args = ap.parse_args(argv)
    sess = []
    for p in args.sessions:
        try:
            sess.append(session_bands(p))
        except Exception as e:   # noqa: BLE001
            print(f"{p}: skipped: {e}")
    try:
        rows, na, nb = compare(sess, args.a, args.b)
    except ValueError as e:
        print(e)
        return 2
    print(f"{args.a} ({na} sessions) against {args.b} ({nb} sessions); log10 band power, accel in g^2, gyro in (deg/s)^2")
    print(f"{'sensor':6} {'band':>10} {'mean ' + args.a:>10} {'mean ' + args.b:>10} {'AUC':>6}")
    for sensor, band, ma, mb, a in rows:
        print(f"{sensor:6} {band:>10} {ma:10.2f} {mb:10.2f} {a:6.2f}" + ("   <--" if (a >= 0.97 or a <= 0.03) and min(na, nb) >= 5 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
