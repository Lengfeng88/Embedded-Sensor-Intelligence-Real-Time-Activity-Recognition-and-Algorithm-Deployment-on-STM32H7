#!/usr/bin/env python3
"""M6b, offline part: export the 1D CNN to ONNX, quantize it to int8 (QDQ, per channel) with ONNX Runtime,
and measure what the quantization costs, on the same session-wise folds as the tree and imu_cnn_cv.py.

    ~/venvs/m6/bin/python tools/imu_cnn_export.py data/features_merged4.npz [--out data/cnn] [--seed 0]

1. For every fold: train the float model (same settings as imu_cnn_cv.py), export it, quantize it with
   calibration windows taken from that fold's TRAINING sessions only, and score the held-out sessions with the
   float torch model, the float ONNX model and the int8 ONNX model.
2. Train on all sessions, export `cnn_float.onnx` and `cnn_int8_qdq.onnx` to --out, and save
   `validation_inputs.npz` (windows, labels, float and int8 logits) for checking the same model in ST tools.

The input of the ONNX models is (1, 6, 200) float32, already preprocessed (mean removed, gyroscope / 100):
that preprocessing has to be done by the caller (on the MCU: in code).
"""
import argparse
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import imu_cnn_cv as C  # noqa: E402
import imu_merge_eval as M  # noqa: E402

CALIB_WINDOWS = 400
OPSET = 13


def export_onnx(model, path):
    import torch
    dummy = torch.zeros(1, 6, C.SIZE)
    kw = dict(input_names=["input"], output_names=["logits"], opset_version=OPSET)
    try:
        torch.onnx.export(model, dummy, path, dynamo=False, **kw)   # classic exporter, static shapes
    except TypeError:
        torch.onnx.export(model, dummy, path, **kw)


class Calib:
    """onnxruntime CalibrationDataReader over a (N, 6, 200) array"""

    def __init__(self, X, name="input"):
        self.it = iter([{name: X[i:i + 1]} for i in range(len(X))])

    def get_next(self):
        return next(self.it, None)


def quantize(float_path, int8_path, calib_X):
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
    quantize_static(float_path, int8_path, Calib(calib_X), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)


def run_onnx(path, X):
    """-> logits (N, n_classes), one window per call (the models have a fixed batch of 1)"""
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return np.concatenate([sess.run(None, {name: X[i:i + 1]})[0] for i in range(len(X))])


def pick(n, k, seed):
    return np.sort(np.random.default_rng(seed).choice(n, size=min(k, n), replace=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="data/cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()

    W, y, y0, g = C.load_aligned(a.features, a.data_dir)
    classes = sorted({str(v) for v in y})
    yi = np.array([classes.index(str(v)) for v in y])
    n = len(classes)
    X = C.prep(W)
    folds = M.session_folds(y0, g)
    import torch
    torch.set_num_threads(8)

    tot = {k: np.zeros((n, n), dtype=np.int64) for k in ("torch float", "onnx float", "onnx int8")}
    export_bad = 0
    flips = 0
    n_test = 0
    with tempfile.TemporaryDirectory() as tmp:
        for k, (tr, te) in enumerate(folds):
            model = C.train_model(X[tr], yi[tr], n, a.seed, a.epochs)
            fp, ip = os.path.join(tmp, "f%d.onnx" % k), os.path.join(tmp, "q%d.onnx" % k)
            export_onnx(model, fp)
            quantize(fp, ip, X[tr][pick(len(tr), CALIB_WINDOWS, a.seed + k)])
            with torch.no_grad():
                p_t = model(torch.from_numpy(X[te])).argmax(1).numpy()
            p_f = run_onnx(fp, X[te]).argmax(1)
            p_q = run_onnx(ip, X[te]).argmax(1)
            export_bad += int((p_t != p_f).sum())
            flips += int((p_f != p_q).sum())
            n_test += len(te)
            for key, p in (("torch float", p_t), ("onnx float", p_f), ("onnx int8", p_q)):
                tot[key] += M.confusion(yi[te], p, n)
            print("  fold %d: accuracy torch %.3f, onnx float %.3f, onnx int8 %.3f" % (
                k, (p_t == yi[te]).mean(), (p_f == yi[te]).mean(), (p_q == yi[te]).mean()), flush=True)

        print("seed %d, pooled over the %d held-out windows:" % (a.seed, n_test))
        for key, m in tot.items():
            rec = np.diag(m) / np.maximum(1, m.sum(axis=1))
            print("  %-12s accuracy %.3f  recall %s" % (
                key, np.trace(m) / m.sum(), ", ".join("%s %.3f" % (c, r) for c, r in zip(classes, rec))))
        print("  torch vs ONNX float predictions differ on %d windows (should be 0)" % export_bad)
        print("  float vs int8 predictions differ on %d of %d windows" % (flips, n_test))

        os.makedirs(a.out, exist_ok=True)
        model = C.train_model(X, yi, n, a.seed, a.epochs)
        fp, ip = os.path.join(a.out, "cnn_float.onnx"), os.path.join(a.out, "cnn_int8_qdq.onnx")
        export_onnx(model, fp)
        quantize(fp, ip, X[pick(len(X), CALIB_WINDOWS, a.seed)])
        idx = pick(len(X), 128, a.seed + 100)
        np.savez(os.path.join(a.out, "validation_inputs.npz"), X=X[idx], y=yi[idx], classes=np.array(classes),
                 logits_float=run_onnx(fp, X[idx]), logits_int8=run_onnx(ip, X[idx]))
        print("final model trained on ALL sessions (not evaluated): %s, %s (%d and %d bytes), validation_inputs.npz" % (
            fp, ip, os.path.getsize(fp), os.path.getsize(ip)))


if __name__ == "__main__":
    main()
