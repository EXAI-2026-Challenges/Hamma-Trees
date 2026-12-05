"""Feature bank of training frames in the student's embedding space (exempt from the param limit:
saved as *bank*.safetensors): kNN features, class sub-prototypes, Mahalanobis++ stats, unknown-score scaling."""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf

from .config import NUM_CLASSES
from .scoring import components


def build_bank(out_tr, labels, cfg, seed):
    H = F.normalize(out_tr["h"].float(), dim=-1)
    y = torch.as_tensor(labels, dtype=torch.long)
    valid = torch.bincount(y, minlength=NUM_CLASSES) > 0
    bank = {"valid": valid.to(torch.uint8), "knn_feats": H.half(), "knn_labels": y}
    protos, plab = [], []
    means = torch.zeros(NUM_CLASSES, H.shape[1])
    mu = torch.zeros(NUM_CLASSES, H.shape[1])
    for c in range(NUM_CLASSES):
        m = y == c
        if not m.any():
            continue
        X = H[m]
        mu[c] = X.mean(0)
        means[c] = F.normalize(X.mean(0), dim=0)
        n = min(cfg.protos_per_class, len(X))
        km = KMeans(n_clusters=n, n_init=3, random_state=seed).fit(X.numpy())
        protos.append(F.normalize(torch.from_numpy(km.cluster_centers_).float(), dim=-1))
        plab += [c] * n
    bank["proto"] = torch.cat(protos)
    bank["proto_labels"] = torch.tensor(plab, dtype=torch.long)
    bank["class_mean"] = means
    # Mahalanobis++: L2-normalised features, class means, one shared Ledoit-Wolf covariance
    lw = LedoitWolf().fit((H - mu[y]).numpy())
    bank["maha_mu"] = mu
    bank["maha_prec"] = torch.from_numpy(lw.precision_).float()
    return bank


def calibrate(out_tr, vids, bank, cfg):
    """Robust scale (median / IQR) of each unknown sub-score on training frames. The kNN term excludes
    neighbours from the same video so it is not trivially ~1."""
    _, vid_idx = np.unique(np.asarray(vids), return_inverse=True)
    vid_idx = torch.from_numpy(vid_idx)
    comp = components(out_tr, bank, cfg, exclude=vid_idx[:, None] == vid_idx[None, :])
    U = comp["U"]
    q = torch.quantile(U, torch.tensor([0.25, 0.75]), dim=0)
    bank["unk_med"], bank["unk_iqr"] = U.median(0).values, (q[1] - q[0]).clamp_min(1e-4)
