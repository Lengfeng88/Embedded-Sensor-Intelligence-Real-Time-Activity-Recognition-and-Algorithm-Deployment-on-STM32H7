#!/usr/bin/env python3
"""Single tree against a bagged forest of the same trees, with and without causal smoothing.

    python3 tools/imu_rf_eval.py data/features_real.npz data/2*_{still,sit,stand,walk,run}

Features: the gravity-direction means removed, the 6 band-energy features of imu_band_eval.py added.
Evaluation: the same session-wise folds as imu_train.py / imu_ablate.py.

  tree     one tree of imu_train.py (depth --depth, min-leaf --min-leaf)
  forest   --trees such trees, each on a bootstrap sample of the training windows and on a random subset of
           round(sqrt(n_features)) features chosen once per tree ("random subspace").  Not a textbook
           random forest (that picks the feature subset again at every split, which imu_train.Tree cannot do).
           Majority vote.
  smooth k the class of a window is the most common class among the last k windows of the same session
           (causal: only the past, as a live system would do it; ties go to the most recent window).
           Windows overlap by 50 %, so k windows cover (k+1)/2 * window length.

Evaluation only; nothing is written.  The forest needs more flash and time on the MCU than one tree: this tells
whether that is worth it, it does not export anything.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def smooth(p, k):
    """causal majority vote over the last k predictions; ties -> the most recent of the tied classes"""
    p = np.asarray(p)
    if k <= 1:
        return p.copy()
    out = np.empty_like(p)
    for i in range(len(p)):
        w = p[max(0, i - k + 1):i + 1]
        c = np.bincount(w)
        best = np.flatnonzero(c == c.max())
        out[i] = w[::-1][np.isin(w[::-1], best)][0]
    return out


def vote(preds, n_classes):
    """preds (n_trees, n) -> majority class per column; ties -> the lowest class index"""
    counts = np.zeros((preds.shape[1], n_classes), dtype=int)
    for p in preds:
        np.add.at(counts, (np.arange(preds.shape[1]), p), 1)
    return counts.argmax(axis=1)


def fit_one(A, X, y, n_classes, cols, depth, min_leaf):
    t = A.T.Tree(depth, min_leaf)
    f = t.fit(X[:, cols], y, n_classes)
    return f if f is not None else t


def fit_forest(A, X, y, n_classes, cols, n_trees, depth, min_leaf, rng):
    m = max(2, int(round(np.sqrt(len(cols)))))
    out = []
    for _ in range(n_trees):
        idx = rng.integers(0, len(X), len(X))
        sub = np.sort(rng.choice(cols, size=m, replace=False))
        out.append((fit_one(A, X[idx], y[idx], n_classes, sub, depth, min_leaf), sub))
    return out


def predict_forest(A, forest, X, n_classes):
    return vote(np.array([A.predict(t, X[:, sub]) for t, sub in forest]), n_classes)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("features")
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--min-leaf", type=int, default=20)
    ap.add_argument("--trees", type=int, default=30)
    ap.add_argument("--smooth", type=int, nargs="+", default=[1, 3, 5, 9])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import imu_ablate as A
    import imu_band_eval as E
    X, y, g, names = A.load(args.features)
    d = np.load(args.features)
    Xa = E.augment(X, g, int(d["size"]), int(d["step"]), args.sessions)
    names_a = names + E.BAND_NAMES
    cols = np.array([i for i, f in enumerate(names_a) if f not in A.GRAVITY_MEANS])
    classes = sorted(str(v) for v in set(y))
    n = len(classes)
    yi = np.array([classes.index(v) for v in y])
    rng = np.random.default_rng(args.seed)

    models = ("tree", "forest")
    acc = {(m, k): [] for m in models for k in args.smooth}
    conf = {(m, k): np.zeros((n, n), dtype=int) for m in models for k in args.smooth}
    for fold, (_, tr, te) in enumerate(A.folds(np.array(classes)[yi], g, classes)):
        print(f"fold {fold} ...", file=sys.stderr)
        tree = fit_one(A, Xa[tr], yi[tr], n, cols, args.depth, args.min_leaf)
        forest = fit_forest(A, Xa[tr], yi[tr], n, cols, args.trees, args.depth, args.min_leaf, rng)
        raw = {"tree": A.predict(tree, Xa[te][:, cols]), "forest": predict_forest(A, forest, Xa[te], n)}
        gt, yt = g[te], yi[te]
        for m in models:
            for k in args.smooth:
                p = raw[m].copy()
                for grp in sorted(set(gt)):             # rows of one session are consecutive and in time order
                    s = gt == grp
                    p[s] = smooth(raw[m][s], k)
                acc[(m, k)].append(float((p == yt).mean()))
                np.add.at(conf[(m, k)], (yt, p), 1)
    print(f"\n{len(X)} windows, {len(set(g))} sessions, depth {args.depth}, min-leaf {args.min_leaf}, "
          f"forest of {args.trees} trees (seed {args.seed}), {len(cols)} features")
    print(f"{'model':7} {'smooth':>6} {'mean':>6} {'min':>6} {'max':>6}   " + "  ".join(f"{c + ' rec':>9}" for c in classes))
    for m in models:
        for k in args.smooth:
            a, c = acc[(m, k)], conf[(m, k)]
            print(f"{m:7} {k:6d} {np.mean(a):6.3f} {min(a):6.3f} {max(a):6.3f}   "
                  + "  ".join(f"{c[i, i] / max(1, c[i].sum()):9.3f}" for i in range(n)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
