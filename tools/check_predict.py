"""Reproduce the organisers' check: predict.sh must give the same rows for the full test set,
a shuffled id list, and a random half. Also validates the submission format.

    python tools/check_predict.py --data_dir DATA --weights_dir weights --full_csv submission.csv
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def validate(df, n_expected=None):
    errs = []
    if list(df.columns) != ["id", "label", "unknown_score", "similar"]:
        errs.append(f"columns {list(df.columns)}")
    if n_expected is not None and len(df) != n_expected:
        errs.append(f"{len(df)} rows != {n_expected}")
    if not df.label.between(0, 9).all():
        errs.append("label out of range")
    if not np.isfinite(df.unknown_score.astype(float)).all():
        errs.append("non-finite unknown_score")
    for s in df.similar:
        c = str(s).split()
        if len(c) != 3 or len(set(c)) != 3 or not all(x.isdigit() and 0 <= int(x) <= 9 for x in c):
            errs.append(f"bad similar '{s}'")
            break
    if df.id.duplicated().any():
        errs.append("duplicate ids")
    return errs


def run(data_dir, test_csv, weights, out):
    env = dict(os.environ, DATA_DIR=data_dir, TEST_CSV=test_csv, WEIGHTS_DIR=weights, OUT_CSV=out)
    subprocess.run(["bash", os.path.join(ROOT, "predict.sh")], env=env, check=True)
    return pd.read_csv(out, dtype={"id": str})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--weights_dir", required=True)
    ap.add_argument("--full_csv", required=True, help="output of the full run (created if missing)")
    ap.add_argument("--test_csv", default=None)
    a = ap.parse_args()
    test_csv = a.test_csv or os.path.join(a.data_dir, "test.csv")
    ids = pd.read_csv(test_csv, dtype={"id": str})
    full = pd.read_csv(a.full_csv, dtype={"id": str}) if os.path.exists(a.full_csv) else run(a.data_dir, test_csv, a.weights_dir, a.full_csv)
    errs = validate(full, len(ids))
    print("format:", "OK" if not errs else errs)
    ok = not errs
    full = full.set_index("id")
    rng = np.random.default_rng(123)
    with tempfile.TemporaryDirectory() as td:
        for name, sub in [("shuffled", ids.sample(frac=1.0, random_state=1)),
                          ("half", ids.iloc[np.sort(rng.choice(len(ids), len(ids) // 2, replace=False))].sample(frac=1.0, random_state=2))]:
            tc = os.path.join(td, f"{name}.csv")
            sub.to_csv(tc, index=False)
            got = run(a.data_dir, tc, a.weights_dir, os.path.join(td, f"{name}_out.csv")).set_index("id")
            ref = full.loc[got.index]
            same_lab = (got.label == ref.label).all()
            same_sim = (got.similar == ref.similar).all()
            maxdiff = float((got.unknown_score - ref.unknown_score).abs().max())
            exact = same_lab and same_sim and maxdiff == 0.0
            print(f"{name}: rows={len(got)} label_eq={same_lab} similar_eq={same_sim} max|d unk|={maxdiff:g} exact={exact}")
            ok &= same_lab and same_sim and maxdiff < 1e-5
    print("CHECK PASSED" if ok else "CHECK FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
