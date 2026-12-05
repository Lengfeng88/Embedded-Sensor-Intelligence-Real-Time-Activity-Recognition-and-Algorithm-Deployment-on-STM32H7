#!/usr/bin/env python3
"""M6a: a small 1D CNN on the raw 200 x 6 windows, evaluated exactly like the tree.

    ~/venvs/m6/bin/python tools/imu_cnn_cv.py data/features_merged4.npz [--seeds 3] [--epochs 30]

* Windows are cut with the same code as the tree's features (imu_features.window_starts, size 200, step 100,
  gap-aware), from the sessions named in the features file, and are checked against it window by window
  (labels and session names must be identical), so row i here is row i there.
* Folds: those of imu_merge_eval.py (fold k holds out the k-th session of every ORIGINAL class), labels merged
  as in the features file (y), so sit and stand are one class and every sit and stand session is held out once.
* Input: each window has its per-channel mean removed (the tree does not use the means either, and this
  also removes the gyroscope bias), accelerometer in g, gyroscope in deg/s divided by 100.
* The architecture and the training settings below were fixed BEFORE the first run and are not tuned on the
  folds. If you change them after looking at the result, the result is optimistic: say so.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import imu_features as F  # noqa: E402
import imu_merge_eval as M  # noqa: E402

SIZE, STEP = 200, 100
GYRO_SCALE = 100.0


def raw_windows(session_dirs):
    """-> W (N, SIZE, 6) float32 [ax ay az gx gy gz], y (N,) label strings, g (N,) session names"""
    Ws, ys, gs = [], [], []
    for p in session_dirs:
        s = F.load_session(p)
        starts = F.window_starts(s["gap"], SIZE, STEP)
        for i in starts:
            Ws.append(np.concatenate([s["accel"][i:i + SIZE], s["gyro"][i:i + SIZE]], axis=1))
        ys += [str(s["label"])] * len(starts)
        gs += [os.path.basename(os.path.normpath(p))] * len(starts)
    return np.asarray(Ws, dtype=np.float32), np.array(ys), np.array(gs)


def prep(W):
    """-> (N, 6, SIZE) float32: mean removed per channel, gyroscope scaled"""
    W = W - W.mean(axis=1, keepdims=True)
    W = W.copy()
    W[:, :, 3:] /= GYRO_SCALE
    return np.ascontiguousarray(W.transpose(0, 2, 1), dtype=np.float32)


def load_aligned(features_path, data_dir):
    d = np.load(features_path, allow_pickle=True)
    y_merged = np.array([str(v) for v in d["y"]])
    y_orig = np.array([str(v) for v in d["orig_y"]]) if "orig_y" in d.files else y_merged
    g = np.array([str(v) for v in d["group"]])
    order = list(dict.fromkeys(g))                       # sessions in the order the features were built
    W, y_w, g_w = raw_windows([os.path.join(data_dir, name) for name in order])
    if len(W) != len(g) or not (g_w == g).all() or not (y_w == y_orig).all():
        sys.exit("raw windows do not line up with %s (%d vs %d windows, or labels/sessions differ)"
                 % (features_path, len(W), len(g)))
    return W, y_merged, y_orig, g


def make_model(n_classes):
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv1d(6, 8, 5, stride=2, padding=2), nn.ReLU(),
        nn.Conv1d(8, 16, 5, stride=2, padding=2), nn.ReLU(),
        nn.Conv1d(16, 16, 5, stride=2, padding=2), nn.ReLU(),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        nn.Linear(16, n_classes))


def describe(model):
    import torch
    params = sum(p.numel() for p in model.parameters())
    macs = [0]
    hooks = []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv1d):
            hooks.append(m.register_forward_hook(
                lambda mod, inp, out: macs.__setitem__(0, macs[0] + out.shape[-1] * mod.out_channels *
                                                       mod.in_channels * mod.kernel_size[0])))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(
                lambda mod, inp, out: macs.__setitem__(0, macs[0] + mod.in_features * mod.out_features)))
    with torch.no_grad():
        model(torch.zeros(1, 6, SIZE))
    for h in hooks:
        h.remove()
    return params, macs[0]


def train_model(Xtr, ytr, n_classes, seed, epochs):
    """-> trained model in eval mode (settings fixed before the first run, see the module docstring)"""
    import torch
    torch.manual_seed(seed)
    model = make_model(n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    lossf = torch.nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            lossf(model(Xt[idx]), yt[idx]).backward()
            opt.step()
    model.eval()
    return model


def train_predict(Xtr, ytr, Xte, n_classes, seed, epochs):
    import torch
    model = train_model(Xtr, ytr, n_classes, seed, epochs)
    with torch.no_grad():
        return model(torch.from_numpy(Xte)).argmax(1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--check-only", action="store_true", help="only check that the windows line up")
    a = ap.parse_args()

    W, y, y0, g = load_aligned(a.features, a.data_dir)
    classes = sorted({str(v) for v in y})
    yi = np.array([classes.index(str(v)) for v in y])
    n = len(classes)
    X = prep(W)
    folds = M.session_folds(y0, g)
    print("%d windows, %d sessions, classes %s, %d folds; windows line up with %s" % (
        len(y), len(set(g)), classes, len(folds), a.features))
    if a.check_only:
        return
    import torch
    torch.set_num_threads(8)
    params, macs = describe(make_model(n))
    print("1D CNN: %d parameters, about %d MACs per window, %d epochs, %d seeds" % (params, macs, a.epochs, a.seeds))

    accs, recs, totals = [], [], []
    for seed in range(a.seeds):
        total = np.zeros((n, n), dtype=np.int64)
        for k, (tr, te) in enumerate(folds):
            p = train_predict(X[tr], yi[tr], X[te], n, seed, a.epochs)
            total += M.confusion(yi[te], p, n)
            if seed == 0:
                print("  seed 0 fold %d: accuracy %.3f" % (k, float((p == yi[te]).mean())))
        acc = np.trace(total) / total.sum()
        rec = np.diag(total) / np.maximum(1, total.sum(axis=1))
        accs.append(acc)
        recs.append(rec)
        totals.append(total)
        print("seed %d: accuracy %.3f, macro recall %.3f" % (seed, acc, rec.mean()))
    print("pooled over folds, seed 0:")
    M.print_confusion(totals[0], classes)
    print("accuracy mean %.3f (min %.3f, max %.3f); per-class recall mean over seeds: %s" % (
        np.mean(accs), np.min(accs), np.max(accs),
        ", ".join("%s %.3f" % (c, r) for c, r in zip(classes, np.mean(recs, axis=0)))))


if __name__ == "__main__":
    main()
