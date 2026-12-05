"""Re-score an already trained model with new fusion weights (no retraining): rewrites the cfg
stored in student.safetensors metadata, which predict.sh reads and make_bundle.sh bakes.

    python tools/set_fusion.py WEIGHTS_DIR --fuse_w 1 0 0 --unk_w 1 1 0 0
"""
import argparse
import json
import os

from safetensors import safe_open
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("weights_dir")
ap.add_argument("--fuse_w", type=float, nargs=3, help="[ce, proto, knn]")
ap.add_argument("--unk_w", type=float, nargs=4)
ap.add_argument("--tta", type=int)
a = ap.parse_args()
p = os.path.join(a.weights_dir, "student.safetensors")
with safe_open(p, "pt") as f:
    md = dict(f.metadata())
cfg = json.loads(md["cfg"])
if a.fuse_w:
    cfg["fuse_w"] = a.fuse_w
if a.unk_w:
    cfg["unk_w"] = a.unk_w
if a.tta is not None:
    cfg["tta"] = a.tta
md["cfg"] = json.dumps(cfg)
save_file(load_file(p), p, metadata=md)
print(f"{p}: fuse_w={cfg['fuse_w']} unk_w={cfg['unk_w']}  tta={cfg.get('tta')}")
