"""Download every pretrained file train.sh needs into base/<timm name>/ and write base/SOURCE.txt
(HF repo + exact commit). Needs network; run once on Kaggle/locally, never from train.sh.

    python tools/fetch_base.py                 # the default student checkpoint
    python tools/fetch_base.py --models vit_large_patch16_dinov3.lvd1689m
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from timm.models import get_pretrained_cfg  # noqa: E402

from hamma.config import STUDENT_DEFAULT  # noqa: E402


def fetch(name, base):
    if "@" in name:                     # 'arch@org/repo': weights published in a non-timm HF repo
        repo, fn = name.split("@", 1)[1], "model.safetensors"
    else:
        cfg = get_pretrained_cfg(name)
        repo = cfg.hf_hub_id or f"timm/{name}"
        fn = cfg.hf_hub_filename
    api = HfApi()
    info = api.model_info(repo)
    files = [s.rfilename for s in info.siblings]
    fn = fn or ("model.safetensors" if "model.safetensors" in files else None)
    if fn is None:
        raise RuntimeError(f"{repo} has no model.safetensors: {files}")
    dname = name.replace("/", "__")
    d = os.path.join(base, dname)
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, "model.safetensors")
    if not os.path.exists(dst):  # already cached (e.g. pulled from Drive): don't download again
        shutil.copyfile(hf_hub_download(repo, fn, revision=info.sha), dst)
    print(f"{name}: {repo}@{info.sha} {os.path.getsize(dst) / 2**20:.1f} MB")
    return f"{dname}/model.safetensors  https://huggingface.co/{repo}  revision={info.sha}  file={fn}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(os.path.dirname(__file__), "..", "base"))
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    names = a.models or [STUDENT_DEFAULT]
    os.makedirs(a.base, exist_ok=True)
    src = os.path.join(a.base, "SOURCE.txt")
    lines = open(src).read().splitlines() if os.path.exists(src) else []
    for n in names:
        line = fetch(n, a.base)
        lines = [l for l in lines if not l.startswith(n.replace("/", "__") + "/")] + [line]
    with open(src, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {src}")


if __name__ == "__main__":
    main()
