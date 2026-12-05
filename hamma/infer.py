"""predict.sh entry point. Each photo is processed alone (its own TTA batch), so the output for a
photo never depends on which other photos are present or in what order."""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file

from .config import Cfg
from .models import Student, check_param_limit
from .scoring import components, embed_images, fuse


class PhotoDS(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = ImageOps.exif_transpose(Image.open(self.paths[i])).convert("RGB")
        return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)


def load_model(weights_dir):
    nets = [p for p in glob.glob(os.path.join(weights_dir, "*.safetensors")) if "bank" not in os.path.basename(p)]
    assert nets == [os.path.join(weights_dir, "student.safetensors")], f"unexpected weight files {nets}"
    with safe_open(nets[0], "pt") as f:
        cfg = Cfg.from_json(f.metadata()["cfg"])
    model = Student(cfg.student, cfg.neck_dim, pretrained=False)
    model.load_state_dict(load_file(nets[0]), strict=True)
    n = check_param_limit(model)
    bank = load_file(os.path.join(weights_dir, "feature_bank.safetensors"))
    return model.eval(), bank, cfg, n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--test_csv", default=os.environ.get("TEST_CSV"))
    ap.add_argument("--weights_dir", default=os.environ.get("WEIGHTS_DIR"))
    ap.add_argument("--out_csv", default=os.environ.get("OUT_CSV"))
    a = ap.parse_args(argv)
    t0 = time.time()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, bank, cfg, n = load_model(a.weights_dir)
    model = model.to(device)
    print(f"loaded student {cfg.student} ({n:,} params), tta={cfg.tta}, device={device}", flush=True)

    ids = pd.read_csv(a.test_csv)["id"].astype(str).tolist()
    paths = [os.path.join(a.data_dir, "test", i + ".jpg") for i in ids]
    dl = torch.utils.data.DataLoader(PhotoDS(paths), batch_size=None, num_workers=min(4, os.cpu_count() or 1))
    out = embed_images(model, dl, cfg.img_size, cfg.tta, device, autocontrast=cfg.autocontrast)
    label, unk, similar, _ = fuse(components(out, bank, cfg), bank, cfg.fuse_w, cfg.unk_w)
    sub = pd.DataFrame({
        "id": ids,
        "label": label.numpy().astype(int),
        "unknown_score": [float(f"{u:.6f}") for u in unk.tolist()],
        "similar": [" ".join(str(int(c)) for c in s) for s in similar.tolist()],
    })
    os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
    sub.to_csv(a.out_csv, index=False)
    print(f"wrote {len(sub)} rows to {a.out_csv} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
