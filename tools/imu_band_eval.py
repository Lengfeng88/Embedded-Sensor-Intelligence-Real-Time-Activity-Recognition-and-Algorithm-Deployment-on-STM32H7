#!/usr/bin/env python3
"""Does adding band-energy features to the window features improve the session-wise accuracy?

    python3 tools/imu_band_eval.py data/features_real.npz data/2*_{still,sit,stand,walk,run}

Takes the windows of a features npz (imu_features.py, windows of `size` samples every `step`, no gaps) and
adds 6 features per window from the same samples: log10 energy of the acceleration and of the angular rate
(each summed over the 3 axes, mean removed, Hann window) in the bands 0.5-2, 2-5 and 5-15 Hz.
Then the same session-wise evaluation as imu_ablate.py runs on
  base       the features without ax/ay/az_mean (the gravity-direction ones)
  base+band  base plus the 6 band features
Evaluation only: nothing is written.  Sessions with gaps are refused, because then the window list of the
features file cannot be rebuilt from the samples.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BANDS = ((0.5, 2.0), (2.0, 5.0), (5.0, 15.0))
BAND_NAMES = [f"{s}_b{lo:g}_{hi:g}" for s in ("a", "g") for lo, hi in BANDS]


def window_band_features(acc, gyr, fs, size, step):
    """-> (n_windows, 6): log10 band energies, accel bands first then gyro bands"""
    win = np.hanning(size)
    norm = float((win ** 2).sum()) * fs
    freqs = np.fft.rfftfreq(size, 1.0 / fs)
    df = freqs[1] - freqs[0]
    masks = [(freqs >= lo) & (freqs < hi) for lo, hi in BANDS]
    rows = []
    for s in range(0, len(acc) - size + 1, step):
        r = []
        for x in (acc, gyr):
            seg = x[s:s + size]
            seg = (seg - seg.mean(axis=0)) * win[:, None]
            p = (np.abs(np.fft.rfft(seg, axis=0)) ** 2).sum(axis=1) * 2.0 / norm
            r += [float(np.log10(p[m].sum() * df + 1e-12)) for m in masks]
        rows.append(r)
    return np.array(rows)


def augment(X, group, size, step, session_dirs):
    """append the band features to X; windows of a session are consecutive rows in start order"""
    by_name = {os.path.basename(d.rstrip("/")): d for d in session_dirs}
    extra = np.zeros((len(X), len(BAND_NAMES)))
    for grp in sorted(set(group)):
        rows = np.where(group == grp)[0]
        if grp not in by_name:
            raise ValueError(f"no session directory given for '{grp}'")
        d = np.load(os.path.join(by_name[grp], "samples.npz"))
        if d["gap"].any():
            raise ValueError(f"{grp} has gaps; not supported")
        fs = 1.0 / float(np.median(np.diff(d["t_s"])))
        f = window_band_features(d["accel"], d["gyro"], fs, size, step)
        if len(f) != len(rows) or (np.diff(rows) != 1).any():
            raise ValueError(f"{grp}: {len(f)} windows rebuilt from the samples, {len(rows)} (consecutive: "
                             f"{not (np.diff(rows) != 1).any()}) in the features file")
        extra[rows] = f
    return np.hstack([X, extra])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("features")
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--min-leaf", type=int, default=20)
    ap.add_argument("--depths", type=int, nargs="+", default=[4, 6, 8])
    args = ap.parse_args(argv)

    import imu_ablate as A     # imports imu_train; kept out of the module top so the feature code is testable alone
    X, y, g, names = A.load(args.features)
    size, step = int(np.load(args.features)["size"]), int(np.load(args.features)["step"])
    Xa = augment(X, g, size, step, args.sessions)
    names_a = names + BAND_NAMES
    classes = sorted(str(v) for v in set(y))
    yi = np.array([classes.index(v) for v in y])
    sets = {"base": [i for i, f in enumerate(names_a) if f not in A.GRAVITY_MEANS and f not in BAND_NAMES],
            "base+band": [i for i, f in enumerate(names_a) if f not in A.GRAVITY_MEANS]}
    print(f"{len(X)} windows of {size} samples (step {step}), {len(set(g))} sessions; classes {classes}")
    print(f"{'features':10} {'n':>3} {'depth':>5} {'mean':>6} {'min':>6} {'max':>6}   "
          + "  ".join(f"{c + ' rec':>9}" for c in classes))
    for name, cols in sets.items():
        for depth in args.depths:
            accs, conf = A.evaluate(Xa, yi, g, classes, cols, depth, args.min_leaf)
            rec = [conf[i, i] / max(1, conf[i].sum()) for i in range(len(classes))]
            print(f"{name:10} {len(cols):3d} {depth:5d} {np.mean(accs):6.3f} {min(accs):6.3f} {max(accs):6.3f}   "
                  + "  ".join(f"{r:9.3f}" for r in rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
