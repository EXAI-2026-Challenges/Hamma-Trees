"""Per-image scoring against the feature bank (all in the student's own embedding space).
Nothing here looks at other test images: every row of the output depends only on its own row
of the input plus fixed bank tensors."""
import numpy as np
import torch
import torch.nn.functional as F

from .config import NUM_CLASSES
from .data import make_views

NEG = -1e4
UNK_NAMES = ["maxlogit", "maha", "proto", "knn"]


@torch.no_grad()
def embed_images(model, imgs, size, tta, device, group=1, autocontrast=False):
    """imgs: iterable of uint8 [3,H,W]. Returns per-image averaged embedding h and logits (CPU).
    tta>=3: logits are a confidence-weighted vote over the views (patch voting).
    group>1 batches several images per forward (bank only; inference uses group=1 so a photo's
    output never depends on its neighbours)."""
    H, L = [], []

    def flush(buf):
        h, logits = model(torch.cat(buf).to(device))
        n = buf[0].shape[0]
        for i in range(len(buf)):
            sl = slice(i * n, (i + 1) * n)
            H.append(F.normalize(F.normalize(h[sl].float(), dim=-1).mean(0), dim=-1).cpu())
            if int(tta) >= 3:
                pr = logits[sl].float().softmax(-1)
                w = pr.max(-1).values ** 2
                L.append(((w[:, None] * pr).sum(0) / w.sum()).clamp_min(1e-8).log().cpu())
            else:
                L.append(logits[sl].float().mean(0).cpu())

    buf = []
    for img in imgs:
        buf.append(make_views(img, size, tta, autocontrast))
        if len(buf) == group:
            flush(buf)
            buf = []
    if buf:
        flush(buf)
    return {"h": torch.stack(H), "logits": torch.stack(L)}


def _class_reduce(sims, labels, valid, k=None):
    """sims [B,P], labels [P] -> per-class max (k=None) or top-k mean [B,C] (NEG where a class is absent)."""
    out = torch.full((sims.shape[0], NUM_CLASSES), NEG)
    for c in range(NUM_CLASSES):
        m = labels == c
        if valid[c] and m.any():
            s = sims[:, m]
            out[:, c] = s.max(1).values if k is None else s.topk(min(k, s.shape[1]), dim=1).values.mean(1)
    return out


def components(out, bank, cfg, exclude=None, chunk=1024):
    """All per-image signals. exclude: optional bool [B,Nbank] mask (leave-video-out calibration)."""
    valid = bank["valid"].bool()
    res = {k: [] for k in ["p_ce", "p_proto", "p_knn", "U", "sim_score"]}
    for s in range(0, out["h"].shape[0], chunk):
        sl = slice(s, s + chunk)
        h = out["h"][sl]
        logits = out["logits"][sl].masked_fill(~valid, NEG)
        p_ce = logits.softmax(-1)

        cmax = _class_reduce(h @ bank["proto"].T, bank["proto_labels"], valid)
        cmean = (h @ bank["class_mean"].T).masked_fill(~valid, NEG)
        p_proto = (cmax / cfg.tau_proto).softmax(-1)
        sc = 0.5 * cmax + 0.5 * cmean                        # look-alike ranking, z-scored across valid classes
        v = sc[:, valid]
        sim_score = torch.full_like(sc, NEG)
        sim_score[:, valid] = (v - v.mean(1, keepdim=True)) / (v.std(1, keepdim=True) + 1e-6) if v.shape[1] > 1 else 0.0

        ks = h @ bank["knn_feats"].float().T
        if exclude is not None:
            ks = ks.masked_fill(exclude[sl], -2.0)
        p_knn = (_class_reduce(ks, bank["knn_labels"], valid, cfg.knn_k) / cfg.tau_knn).softmax(-1)

        # unknown sub-scores (higher = more likely an unseen species)
        u_ml = -logits.max(1).values
        d = h[:, None, :] - bank["maha_mu"][None]
        u_maha = torch.einsum("bcd,de,bce->bc", d, bank["maha_prec"], d).masked_fill(~valid, 1e9).min(1).values
        u_proto = -cmax.max(1).values
        u_knn = -ks.topk(cfg.knn_k, dim=1).values[:, -1]
        U = torch.stack([u_ml, u_maha, u_proto, u_knn], 1)

        for n, val in zip(res, [p_ce, p_proto, p_knn, U, sim_score]):
            res[n].append(val)
    return {k: torch.cat(v) for k, v in res.items()}


def slog(z):
    """Signed log: keeps each sub-score's ranking but stops one from dominating the sum."""
    return torch.sign(z) * torch.log1p(z.abs())


def fuse(comp, bank, fuse_w, unk_w):
    w = torch.tensor(fuse_w, dtype=torch.float32)
    P = w[0] * comp["p_ce"] + w[1] * comp["p_proto"] + w[2] * comp["p_knn"]
    label = P.argmax(1)
    Z = slog((comp["U"] - bank["unk_med"]) / bank["unk_iqr"])
    uw = torch.tensor(unk_w, dtype=torch.float32)
    unk = torch.nan_to_num((Z * uw).sum(1) / uw.sum(), nan=0.0, posinf=1e6, neginf=-1e6).clamp(-1e6, 1e6)
    similar = comp["sim_score"].argsort(1, descending=True)[:, :3]
    return label, unk, similar, P
