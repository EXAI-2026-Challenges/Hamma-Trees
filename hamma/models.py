"""The <=5M student: pretrained timm backbone -> neck (embedding for the bank) -> 10-class head."""
import os
import types

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NUM_CLASSES

PARAM_LIMIT = 5_000_000


def split_name(name):
    """'arch@org/repo' = timm architecture + weights published in a Hugging Face repo."""
    return tuple(name.split("@", 1)) if "@" in name else (name, None)


def base_dirname(name):
    return name.replace("/", "__")


def base_file(base_dir, name):
    p = os.path.join(base_dir, base_dirname(name), "model.safetensors")
    if not os.path.isfile(p):
        raise FileNotFoundError(f"no pretrained weights for {name}: {p} (run tools/fetch_base.py)")
    return p


def _grn_fp32_forward(self, x):
    """ConvNeXt-V2 GRN takes an L2 norm over H*W which can overflow fp16 on T4: run it in fp32."""
    with torch.autocast(x.device.type, enabled=False):
        return type(self).forward(self, x.float()).to(x.dtype)


class Student(nn.Module):
    def __init__(self, name, neck_dim=512, base_dir=None, pretrained=False):
        super().__init__()
        arch = split_name(name)[0]
        if pretrained:   # weights come only from base/ (no network during training)
            self.backbone = timm.create_model(arch, pretrained=True, num_classes=0,
                                              pretrained_cfg_overlay=dict(file=base_file(base_dir, name)))
        else:
            self.backbone = timm.create_model(arch, pretrained=False, num_classes=0)
        for m in self.backbone.modules():
            if type(m).__name__ == "GlobalResponseNorm":
                m.forward = types.MethodType(_grn_fp32_forward, m)   # bound method: survives deepcopy (EMA)
        # pooled output size (MobileNetV3/V4 have a conv head after pooling: head_hidden_size != num_features)
        f = getattr(self.backbone, "head_hidden_size", None) or self.backbone.num_features
        # neck_dim=0: no neck. The embedding is the backbone's own pooled feature and the head is a cosine
        # linear classifier on it (frozen-backbone mode: keeps what the plant pretraining learned)
        self.linear_head = neck_dim == 0
        self.neck = nn.Identity() if self.linear_head else nn.Sequential(nn.Linear(f, neck_dim), nn.LayerNorm(neck_dim))
        self.head = nn.Linear(f if self.linear_head else neck_dim, NUM_CLASSES)
        cfg = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1) * 255, persistent=False)
        self.register_buffer("std", torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1) * 255, persistent=False)

    def forward(self, x):
        """x: uint8 or float in [0, 255], [B,3,H,W]. Returns (embedding h, class logits)."""
        h = self.neck(self.backbone((x.float() - self.mean) / self.std))
        if self.linear_head:
            return h, self.head(F.normalize(h.float(), dim=-1) * 16.0)
        return h, self.head(F.gelu(h))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def check_param_limit(model):
    n = count_params(model)
    if n > PARAM_LIMIT:
        raise RuntimeError(f"model has {n:,} params > {PARAM_LIMIT:,}")
    return n
