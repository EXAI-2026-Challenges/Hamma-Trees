"""Generates notebooks/kaggle_runner.ipynb (edit the cells here, then re-run this script)."""
import json
import os

CELLS = [
    ("md", """# Hamma Trees — Kaggle runner (teacher-free)
One <=5M student (Pl@ntNet plant-pretrained MobileNetV4-Conv-S by default) fine-tuned on the training videos only, with no teacher model anywhere. The feature bank, unknown score and look-alikes all come from the student's own embedding.

The notebook runs **experiments two at a time (one per T4)**, scores them with the offline leaderboard estimator, and packages the winner: CSV, reproducibility check, bundle and SHA-256. Nothing is submitted automatically.

**Setup:**
- Accelerator: **GPU T4 x2**
- Internet: **on**
- Data: competition dataset attached
- Secret: **`RCLONE_CONF`**, set to the output of `base64 -w0 ~/.config/rclone/rclone.conf`"""),
    ("code", """RUN = "clean4"                  # outputs -> Drive: Hamma-Trees/runs/<RUN>
REMOTE = "gdrive"
N_GPUS = 2
BUDGET = 21                     # minutes per training run (train.sh ends at ~20 min, LR schedule adapts)
# name -> cfg overrides on top of hamma/config.py defaults
# Full fine-tuning erased the plant pretraining (clean3 best: private-like F1 0.745). The FROZEN Pl@ntNet
# backbone + kNN/logreg scored est. public 0.88 / private proxy 0.92 at 512 px in the probe (plantnet1/probe_pn.json).
# -> freeze the backbone, no neck, cosine-linear head; bank = the backbone's own pooled feature.
# ~30 min budget: ONE round (one experiment per T4), 10 epochs (only the head trains), tta=1 (4 views, no
# patch voting: 3x cheaper bank/eval/predict at 512 px; the probe scored 0.88 with a single view)
FRZ = ["freeze_backbone=1", "neck_dim=0", "knn_k=10", "epochs=10", "tta=1"]
EXPERIMENTS = {
    "K_frz512": FRZ + ["img_size=512"],   # closest to the best probe (512 px: est 0.879)
    "J_frz384": FRZ + ["img_size=384"],   # cheaper fallback (probe 384 px: est 0.875)
}
EXTRA_BASE = []                                                       # pretrained files needed besides the default (D_atto_ref done in clean1)
CONSENSUS = "runs/run6/diag/per_photo.csv"                           # stored pseudo-labels used only by the estimator

import os, re, json, glob, time, subprocess
import numpy as np, pandas as pd
W = "/kaggle/working"; CODE = f"{W}/Hamma-Trees"; OUT = f"{W}/out/{RUN}"   # per RUN: a new RUN never reuses old exp results
os.makedirs(OUT, exist_ok=True)"""),
    ("code", """# rclone + pull the code from Drive
import base64
from kaggle_secrets import UserSecretsClient
conf = UserSecretsClient().get_secret("RCLONE_CONF").strip()
if not conf.startswith("["):
    conf = base64.b64decode(conf).decode()
os.environ["RCLONE_CONFIG"] = f"{W}/rclone.conf"
open(os.environ["RCLONE_CONFIG"], "w").write(conf.replace("\\r\\n", "\\n").strip() + "\\n")
!test -x /usr/local/bin/rclone || (curl -sSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rclone.zip && unzip -oq /tmp/rclone.zip -d /tmp && cp /tmp/rclone-*-linux-amd64/rclone /usr/local/bin/)
!rm -rf {CODE} && rclone copy {REMOTE}:Hamma-Trees/code {CODE} -q && chmod +x {CODE}/*.sh {CODE}/tools/*.sh {CODE}/scripts/*.sh
!grep -n "STUDENT_DEFAULT =" {CODE}/hamma/config.py"""),
    ("code", """# environment + data
!python -c "import av" 2>/dev/null || pip install -q av
!python -c "import torch,torchvision,timm,av;print(torch.__version__,torchvision.__version__,timm.__version__,av.__version__,torch.cuda.device_count(),'GPUs')"
DATA = os.path.dirname(glob.glob("/kaggle/input/**/train_videos.csv", recursive=True)[0])
print("DATA =", DATA)"""),
    ("code", """# pretrained student checkpoints -> base/ (only the student; small)
!cd {CODE} && python tools/fetch_base.py 2>&1 | grep -v -i warn
for m in EXTRA_BASE:
    !cd {CODE} && python tools/fetch_base.py --models {m} 2>&1 | grep -v -i warn
!cat {CODE}/base/SOURCE.txt
!rclone copy {REMOTE}:Hamma-Trees/{CONSENSUS} {OUT}/consensus -q && ls {OUT}/consensus"""),
    ("code", """# helpers
KEEP = re.compile(r"frames:|params|step .*/|time-adapted|max GPU|saved|wrote|loaded|Error|Traceback|CHECK|format|shuffled|half|sha256|bundle:")
def run(cmd, log):
    t = time.time()
    r = subprocess.run(f"set -o pipefail; {cmd} 2>&1 | tee {log}", shell=True, executable="/bin/bash", stdout=subprocess.PIPE, text=True)
    print("\\n".join(l for l in r.stdout.splitlines() if KEEP.search(l)))
    print(f"--> exit {r.returncode}, {(time.time() - t) / 60:.1f} min  (log: {log})")
    if r.returncode:
        print(r.stdout[-3000:]); raise RuntimeError(f"failed, see {log}")

def push(zips=False):
    flt = "" if zips else "--exclude '*.zip'"
    subprocess.run(f"rclone copy {OUT} {REMOTE}:Hamma-Trees/runs/{RUN} {flt} -q", shell=True, executable="/bin/bash")

def run_parallel(exps):
    \"\"\"Train + score experiments N_GPUS at a time (one per GPU).\"\"\"
    todo = [(n, ov) for n, ov in exps.items() if not os.path.exists(f"{OUT}/exp/{n}/sandbox.json")]
    for i in range(0, len(todo), N_GPUS):
        procs = []
        for g, (name, ov) in enumerate(todo[i:i + N_GPUS]):
            d = f"{OUT}/exp/{name}"; os.makedirs(d, exist_ok=True)
            sets = " ".join(f"'{e}'" for e in ov + [f"time_budget_min={BUDGET}", "num_workers=2"])
            cmd = (f"cd {CODE} && export CUDA_VISIBLE_DEVICES={g} && "
                   f"DATA_DIR={DATA} OUT_DIR={d} SEED=0 CACHE_DIR=/tmp/frame_cache bash train.sh --set {sets} > {d}/train.log 2>&1 && "
                   f"python tools/sandbox_eval.py --data_dir {DATA} --weights {d} --consensus {OUT}/consensus/per_photo.csv "
                   f"--out {d}/sandbox.json --name {name} > {d}/eval.log 2>&1")
            print(f"===== GPU{g}: {name} {ov}", flush=True)
            procs.append((name, d, subprocess.Popen(cmd, shell=True, executable="/bin/bash")))
        t = time.time()
        for name, d, p in procs:
            rc = p.wait()
            tail = [l for l in open(f"{d}/train.log").read().splitlines() if KEEP.search(l)]
            print(f"--- {name}: exit {rc} after {(time.time() - t) / 60:.1f} min", *tail[-4:], sep="\\n    ")
            if os.path.exists(f"{d}/eval.log"):
                print("\\n".join(l for l in open(f"{d}/eval.log").read().splitlines() if "warn" not in l.lower()))
        push()

def predict_check_bundle(wdir, tag):
    sub = f"{OUT}/submission_{tag}.csv"
    run(f"cd {CODE} && DATA_DIR={DATA} TEST_CSV={DATA}/test.csv WEIGHTS_DIR={wdir} OUT_CSV={sub} bash predict.sh", f"{OUT}/predict_{tag}.log")
    run(f"cd {CODE} && python tools/check_predict.py --data_dir {DATA} --weights_dir {wdir} --full_csv {sub}", f"{OUT}/check_{tag}.log")
    run(f"cd {CODE} && bash tools/make_bundle.sh {wdir} {OUT}/bundle_{tag}.zip", f"{OUT}/bundle_{tag}_sha256.txt")
    push(zips=True)
    sha = open(f"{OUT}/bundle_{tag}_sha256.txt").read().split("sha256:")[-1].strip()
    print("label counts:", pd.read_csv(sub).label.value_counts().sort_index().to_dict())
    print(f"\\nSUBMIT: {sub}\\n  description (bundle sha256): {sha}")"""),
    ("code", """# experiments: decode once into a cache, then train + score two at a time
run(f"cd {CODE} && DATA_DIR={DATA} OUT_DIR={OUT}/_decode SEED=0 CACHE_DIR=/tmp/frame_cache bash train.sh --decode_only", f"{OUT}/decode.log")
run_parallel(EXPERIMENTS)"""),
    ("code", """# leaderboard (offline estimator) + winner -> CSV, reproducibility check, bundle
rows = []
for f in sorted(glob.glob(f"{OUT}/exp/*/sandbox.json")):
    r = json.load(open(f))
    for fn, m in r["fusions"].items():
        rows.append({"model": r["name"], "fusion": fn, "f1_private_like": m["f1_private_like"], "f1_public_like": m["f1_public_like"],
                     "est_public": m["est_public_lb"], "est_final": m["est_final"],
                     "ceiba": m["per_class"]["8"]["recall"], "ficus": m["per_class"]["6"]["recall"]})
lbt = pd.DataFrame(rows).sort_values(["f1_private_like", "est_public"], ascending=False).reset_index(drop=True)
display(lbt.head(15))
best = lbt.iloc[0]
print(f"WINNER: {best.model} / {best.fusion}: private-like F1 {best.f1_private_like:.3f}, est public {best.est_public:.3f}")
FW = {"ce": "1 0 0", "proto": "0 1 0", "knn": "0 0 1", "blend": "0.5 0.25 0.25", "equal": "0.3333 0.3333 0.3334"}[best.fusion]
wdir = f"{OUT}/winner_{best.model}"
!rm -rf {wdir} && mkdir -p {wdir} && cp {OUT}/exp/{best.model}/*.safetensors {wdir}/
!cd {CODE} && python tools/set_fusion.py {wdir} --fuse_w {FW}
predict_check_bundle(wdir, f"{best.model}_{best.fusion}")"""),
    ("md", """**Submitting:**
- Download `out/<RUN>/submission_<winner>.csv` from the Output panel, or from Drive under `runs/<RUN>`.
- Use the printed sha256 as the description.
- Keep `bundle_<winner>.zip` unchanged.

The estimator reports `est_public` (fitted on our real public scores) and `f1_private_like`, which tracks the private board (86% of the test set). Both are scored against stored pseudo-labels, offline only. Neither is part of `train.sh` or `predict.sh`."""),
]


def cell(kind, src):
    lines = src.splitlines(keepends=True)
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


nb = {"cells": [cell(k, s) for k, s in CELLS], "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_runner.ipynb"), "w") as f:
    json.dump(nb, f, indent=1)
print("wrote kaggle_runner.ipynb")
