"""Sandbox leaderboard estimator (evaluation only, never used for training).

Scores a trained weights dir on the test photos against the frozen-teacher consensus labels from
tools/diagnose.py, for several label fusions, and converts agreement to an estimated public score
with a line fitted on our real submissions.

    python tools/sandbox_eval.py --data_dir DATA --weights W --consensus per_photo.csv --out W/sandbox.json
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hamma.infer import PhotoDS, load_model  # noqa: E402
from hamma.scoring import components, embed_images, slog  # noqa: E402

# (agreement with teacher consensus on classes 3-9, real public LB) for submissions we made
TRACK = [("run1", 0.411, 0.44), ("run2", 0.619, 0.62), ("run4_ce", 0.635, 0.667), ("run4_rescored", 0.689, 0.67)]
b, a = np.polyfit([t[1] for t in TRACK], [t[2] for t in TRACK], 1)
# unknown-detection / look-alike terms are not measurable on test photos: constants from our CV
# (frame CV AUROC ~0.90, attribution proxy ~0.66) -> only the classification half varies between models
CV_AUROC, CV_ATTR = 0.90, 0.66


def est_final(f1_private):
    return float(0.5 * f1_private + 0.25 * (2 * CV_AUROC - 1) + 0.25 * (2 * CV_ATTR - 1))


FUSIONS = {"ce": [1, 0, 0], "proto": [0, 1, 0], "knn": [0, 0, 1], "blend": [0.5, 0.25, 0.25], "equal": [1 / 3, 1 / 3, 1 / 3],
           "ce_knn": [0.5, 0, 0.5], "ce_heavy": [0.7, 0.1, 0.2]}
# unknown-score weights [maxlogit, maha, proto, knn] compared on held-out classes (holdout_classes runs)
UNK_CANDS = {"ml+maha": [1, 1, 0, 0], "ml": [1, 0, 0, 0], "maha": [0, 1, 0, 0], "knn": [0, 0, 0, 1],
             "ml+maha+knn": [1, 1, 0, 1], "maha+knn": [0, 1, 0, 1], "all": [1, 1, 1, 1]}


def est_lb(agree):
    return float(a + b * agree)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--consensus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--tta", type=int, default=None, help="override the model's TTA level for this evaluation")
    x = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, bank, cfg, n = load_model(x.weights)
    model = model.to(dev)
    d = pd.read_csv(x.consensus, dtype={"id": str})
    paths = [os.path.join(x.data_dir, "test", i + ".jpg") for i in d.id]
    dl = torch.utils.data.DataLoader(PhotoDS(paths), batch_size=None, num_workers=4)
    tta = int(cfg.tta) if x.tta is None else x.tta
    out = embed_images(model, dl, cfg.img_size, tta, dev, group=16, autocontrast=getattr(cfg, "autocontrast", False))
    comp = components(out, bank, cfg)
    T = d.teacher_ens.values
    both = ((d.dino_knn == d.sig_knn) & (d.dino_knn == d.teacher_ens)).values
    c39 = both & np.isin(T, [3, 4, 5, 6, 7, 8, 9])
    hold = list(getattr(cfg, "holdout_classes", []) or [])
    res = {"name": (x.name or os.path.basename(x.weights.rstrip("/"))) + (f"@tta{tta}" if x.tta is not None else ""),
           "params": n, "tta": tta, "holdout": hold, "fusions": {}}
    if hold:   # unknown = consensus photos of the classes this model never saw
        unk = np.isin(T[both], hold)
        Z = slog((comp["U"] - bank["unk_med"]) / bank["unk_iqr"]).numpy()[both]
        res["unk_auroc"] = {}
        for un, uw in UNK_CANDS.items():
            uw = np.asarray(uw, dtype=np.float32)
            sc = np.nan_to_num((Z * uw).sum(1) / uw.sum(), nan=0.0, posinf=1e6, neginf=-1e6)
            res["unk_auroc"][un] = {"w": uw.tolist(), "auroc": round(float(roc_auc_score(unk, sc)), 4)}
        print(f"[{res['name']}] unknown-score AUROC on held-out classes {hold} ({int(unk.sum())} photos):",
              {k: v["auroc"] for k, v in res["unk_auroc"].items()})
    for fn, w in FUSIONS.items():
        P = sum(wi * comp[k] for wi, k in zip(w, ["p_ce", "p_proto", "p_knn"]))
        p = P.argmax(1).numpy()
        ag39 = float(np.mean(p[c39] == T[c39]))
        f_priv = float(f1_score(T[both], p[both], labels=list(range(10)), average="macro"))
        per = {}
        for c in range(10):
            m = both & (T == c)
            wrong = np.bincount(p[m][p[m] != c], minlength=10)
            rec = float(np.mean(p[m] == c)) if m.any() else -1.0
            per[str(c)] = {"recall": round(rec, 3), "top_confusion": int(wrong.argmax()) if wrong.sum() else -1}
        res["fusions"][fn] = {"w": [float(v) for v in w], "agree_3_9": round(ag39, 4), "est_public_lb": round(est_lb(ag39), 4),
                              "private_proxy": round(float(np.mean(p[both] == T[both])), 4),
                              "f1_public_like": round(float(f1_score(T[c39], p[c39], labels=list(range(3, 10)), average="macro")), 4),
                              "f1_private_like": round(f_priv, 4), "est_final": round(est_final(f_priv), 4),
                              "frac_012": round(float(np.isin(p, [0, 1, 2]).mean()), 3), "per_class": per}
    json.dump(res, open(x.out, "w"), indent=1)
    print(f"[{res['name']}] estimator: LB = {a:.3f} + {b:.3f} * agreement (fit on {len(TRACK)} real submissions)")
    for fn, r in res["fusions"].items():
        print(f"  {fn:9s} est.public {r['est_public_lb']:.3f} | F1 public-like {r['f1_public_like']:.3f} | "
              f"F1 private-like {r['f1_private_like']:.3f} | est.final {r['est_final']:.3f} | "
              f"recall Ceiba(8) {r['per_class']['8']['recall']:.2f} Ficus(6) {r['per_class']['6']['recall']:.2f}")
    bf = max(res["fusions"], key=lambda k: res["fusions"][k]["f1_private_like"])
    print(f"  per-class recall ({bf}):", {c: v["recall"] for c, v in res["fusions"][bf]["per_class"].items()})


if __name__ == "__main__":
    main()
