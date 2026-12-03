#!/usr/bin/env python3
"""Make a copy of a features npz in which some features are switched off (their column is set to 0).

    python3 tools/imu_mask_features.py data/features_real.npz data/features_masked.npz \\
        --drop ax_mean ay_mean az_mean

A constant column can never be chosen by a decision tree, so a tree trained on the masked file does not use
those features, while the feature NUMBERS stay those of tools/imu_features.py: `imu_train.py ... --export-c`
then writes a tree that indexes the full feature vector, exactly what the MCU computes.  The masked names are
stored in the npz as `masked`.  Nothing else in the file changes.
"""
import argparse
import sys

import numpy as np


def mask(path_in: str, path_out: str, drop) -> list:
    d = np.load(path_in)
    data = {k: d[k] for k in d.files}
    names = [str(v) for v in data["features"]]
    unknown = [n for n in drop if n not in names]
    if unknown:
        raise ValueError(f"unknown feature(s) {unknown}; the file has {names}")
    X = data["X"].copy()
    for n in drop:
        X[:, names.index(n)] = 0.0
    data["X"] = X
    data["masked"] = np.array(sorted(set(drop)))
    np.savez(path_out, **data)
    return sorted(set(drop))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("features_in")
    ap.add_argument("features_out")
    ap.add_argument("--drop", nargs="+", required=True, metavar="NAME")
    args = ap.parse_args(argv)
    if args.features_in == args.features_out:
        ap.error("the output must be a different file")
    try:
        dropped = mask(args.features_in, args.features_out, args.drop)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    print(f"{args.features_out}: switched off {', '.join(dropped)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
