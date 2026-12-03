#!/usr/bin/env python3
"""Feature ablation: how much of the accuracy comes from gravity-direction features?

    python3 tools/imu_ablate.py data/features_real.npz

Same evaluation as imu_train.py: in fold k the k-th session (sorted by name) of every class is held
out.  Runs the decision tree of imu_train.py on feature subsets and tree depths:

  all            every feature of imu_features.py
  no_gravity     without ax_mean, ay_mean, az_mean: the mean acceleration components depend on how the
                 rig is mounted and how the body is tilted, not only on the activity

The first line (all features, depth 4, min-leaf 20) must equal what `imu_train.py ... --depth 4` printed;
if it does not, this script is wrong.  It trains and evaluates only; it changes nothing.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import imu_train as T  # noqa: E402

GRAVITY_MEANS = ("ax_mean", "ay_mean", "az_mean")
SETS = {"all": (), "no_gravity": GRAVITY_MEANS}


def load(path):
    d = np.load(path)
    return (d["X"], np.array([str(v) for v in d["y"]]), np.array([str(v) for v in d["group"]]),
            [str(v) for v in d["features"]])


def folds(y, g, classes):
    """fold k: the k-th session (sorted by name) of every class is the test set"""
    per = {c: sorted(set(g[y == c])) for c in classes}
    for k in range(min(len(v) for v in per.values())):
        te = np.isin(g, [per[c][k] for c in classes])
        yield k, ~te, te


def predict(tree, X):
    try:
        p = np.asarray(tree.predict(X))
        if p.shape == (len(X),):
            return p.astype(int)
    except Exception:       # noqa: BLE001  (a predict() that only takes one row)
        pass
    return np.array([int(np.asarray(tree.predict(x)).reshape(-1)[0]) for x in X])


def evaluate(X, yi, g, classes, cols, depth, min_leaf):
    n = len(classes)
    accs, conf = [], np.zeros((n, n), dtype=int)
    for _, tr, te in folds(np.array(classes)[yi], g, classes):
        tree = T.Tree(depth, min_leaf)
        fitted = tree.fit(X[tr][:, cols], yi[tr], n)
        tree = fitted if fitted is not None else tree
        p = predict(tree, X[te][:, cols])
        accs.append(float((p == yi[te]).mean()))
        np.add.at(conf, (yi[te], p), 1)
    return accs, conf


def per_session(X, yi, g, classes, cols, depth, min_leaf):
    """-> [(session, true class, windows, accuracy, most common prediction, its share)] for every held-out session"""
    out = []
    for _, tr, te in folds(np.array(classes)[yi], g, classes):
        tree = T.Tree(depth, min_leaf)
        fitted = tree.fit(X[tr][:, cols], yi[tr], len(classes))
        tree = fitted if fitted is not None else tree
        p = predict(tree, X[te][:, cols])
        for grp in sorted(set(g[te])):
            m = g[te] == grp
            top = np.bincount(p[m], minlength=len(classes)).argmax()
            out.append((grp, classes[yi[te][m][0]], int(m.sum()), float((p[m] == yi[te][m]).mean()),
                        classes[top], float((p[m] == top).mean())))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("features", help="npz made by tools/imu_features.py")
    ap.add_argument("--min-leaf", type=int, default=20)
    ap.add_argument("--per-session", type=int, default=None, metavar="DEPTH",
                    help="also list every held-out session (no_gravity features) at this tree depth")
    ap.add_argument("--depths", type=int, nargs="+", default=[3, 4, 6, 8])
    args = ap.parse_args(argv)

    X, y, g, names = load(args.features)
    classes = sorted(str(v) for v in set(y))
    yi = np.array([classes.index(v) for v in y])
    rec = lambda conf, c: conf[classes.index(c), classes.index(c)] / max(1, conf[classes.index(c)].sum())  # noqa: E731
    print(f"{len(X)} windows, {len(set(g))} sessions, classes {classes}, min-leaf {args.min_leaf}")
    print(f"{'features':11} {'depth':>5} {'mean':>6} {'min':>6} {'max':>6}   "
          + "  ".join(f"{c + ' rec':>9}" for c in classes))
    last = {}
    for name, drop in SETS.items():
        cols = [i for i, f in enumerate(names) if f not in drop]
        print(f"-- {name}: {len(cols)} of {len(names)} features" + (f" (dropped {', '.join(drop)})" if drop else ""))
        for depth in args.depths:
            accs, conf = evaluate(X, yi, g, classes, cols, depth, args.min_leaf)
            print(f"{name:11} {depth:5d} {np.mean(accs):6.3f} {min(accs):6.3f} {max(accs):6.3f}   "
                  + "  ".join(f"{rec(conf, c):9.3f}" for c in classes))
            last[(name, depth)] = conf
    for key in (("no_gravity", 4),):
        if key in last:
            print(f"\nconfusion, {key[0]} depth {key[1]} (rows true, columns predicted)")
            print(" " * 8 + " ".join(f"{c:>6}" for c in classes))
            for i, c in enumerate(classes):
                print(f"{c:8}" + " ".join(f"{v:6d}" for v in last[key][i]))
    if args.per_session is not None:
        cols = [i for i, f in enumerate(names) if f not in GRAVITY_MEANS]
        rows = per_session(X, yi, g, classes, cols, args.per_session, args.min_leaf)
        print(f"\nper held-out session, no_gravity, depth {args.per_session}")
        print(f"{'session':28} {'true':6} {'win':>4} {'acc':>6}   most common prediction")
        for grp, true, n, acc, top, share in sorted(rows, key=lambda r: (r[1], r[0])):
            print(f"{grp:28} {true:6} {n:4d} {acc:6.3f}   {top} ({share:.0%})" + ("   <--" if acc < 0.8 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
