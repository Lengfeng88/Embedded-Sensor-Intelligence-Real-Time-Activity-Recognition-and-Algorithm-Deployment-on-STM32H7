#!/usr/bin/env python3
"""Merge classes in a features .npz and cross-validate by session.

Folds are built from the ORIGINAL labels (fold k holds out the k-th session of every original class), so
with sit+stand merged each fold holds out one sit AND one stand session, and all 12 upright sessions are tested.
The tree is trained and scored on the MERGED labels. Writes the merged .npz (y replaced, orig_y kept) for
`imu_train.py ... --export-c`; ignore the CV that imu_train.py prints for that file (its folds use merged labels).

usage: imu_merge_eval.py IN.npz OUT.npz --merge sit stand --into upright [--depth 6] [--min-leaf 20]
"""
import argparse
import sys

import numpy as np

import imu_train as T


def session_folds(y0, g):
    per = {c: sorted(set(g[y0 == c])) for c in sorted(set(y0))}
    out = []
    for k in range(min(len(v) for v in per.values())):
        te = np.isin(g, [v[k] for v in per.values()])
        out.append((np.where(~te)[0], np.where(te)[0]))
    return out


def confusion(t, p, n):
    m = np.zeros((n, n), dtype=np.int64)
    np.add.at(m, (t, p), 1)
    return m


def print_confusion(m, classes):
    w = max(8, max(len(c) for c in classes) + 1)
    print("  true \\ pred " + "".join("%*s" % (w, c) for c in classes) + "   recall")
    for i, c in enumerate(classes):
        print("  %-11s " % c + "".join("%*d" % (w, v) for v in m[i]) + "   %.3f" % (m[i, i] / max(1, m[i].sum())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--merge", nargs="+", required=True)
    ap.add_argument("--into", required=True)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--min-leaf", type=int, default=20)
    a = ap.parse_args()

    d = dict(np.load(a.inp, allow_pickle=True))
    y0 = np.array([str(v) for v in d["y"]])
    g = np.array([str(v) for v in d["group"]])
    X = d["X"]
    missing = [c for c in a.merge if c not in set(y0)]
    if missing:
        sys.exit("labels not in file: %s (have %s)" % (missing, sorted(set(y0))))
    y = np.array([a.into if v in a.merge else v for v in y0])
    classes = sorted(set(y))
    yi = np.array([classes.index(v) for v in y])
    n = len(classes)

    folds = session_folds(y0, g)
    print("%d windows, %d sessions, classes %s, %d folds (folds from original labels)" %
          (len(y), len(set(g)), classes, len(folds)))
    total = np.zeros((n, n), dtype=np.int64)
    sub = {c: np.zeros(n, dtype=np.int64) for c in a.merge}  # predictions for each merged-away original class
    for k, (tr, te) in enumerate(folds):
        t = T.Tree(a.depth, a.min_leaf).fit(X[tr], yi[tr], n)
        p = np.asarray(t.predict(X[te]))
        total += confusion(yi[te], p, n)
        for c in a.merge:
            m = y0[te] == c
            sub[c] += np.bincount(p[m], minlength=n)
        print("  fold %d: %d held-out sessions, %d windows, accuracy %.3f" %
              (k, len(set(g[te])), len(te), float((p == yi[te]).mean())))
    print("pooled over folds (merged labels):")
    print_confusion(total, classes)
    acc = np.trace(total) / total.sum()
    rec = np.diag(total) / np.maximum(1, total.sum(axis=1))
    print("accuracy %.3f, macro recall %.3f" % (acc, rec.mean()))
    for c in a.merge:
        print("  held-out %-6s windows -> %s" % (c, ", ".join("%s %d" % (classes[i], v) for i, v in enumerate(sub[c]))))

    d["orig_y"] = y0
    d["y"] = y
    np.savez(a.out, **d)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
