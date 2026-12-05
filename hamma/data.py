"""Views, crops and augmentation. Images are uint8 [3,H,W] tensors on the CPU side; the expensive colour /
photo-look work runs batched on the GPU (gpu_augment) so Kaggle's 4 CPU cores only crop and resize."""
import math

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.v2.functional as TF
from torchvision.io import decode_jpeg, encode_jpeg


# ---------------------------------------------------------------- views shared by bank + inference
def make_views(img, size, tta=1, autocontrast=False):
    v = _make_views(img, size, tta)
    return TF.autocontrast(v) if autocontrast else v


def _make_views(img, size, tta=1):
    """img: uint8 [3,H,W] -> uint8 [V,3,size,size]. Identical for training frames and test photos.
    tta 0: squash | 1: + flip + center crop (+flip) | 3: + 3x3 grid of patches from a 2x zoom (patch voting)."""
    tta = int(tta)
    squash = TF.resize(img, [size, size], antialias=True)
    if tta <= 0:
        return squash[None]
    center = TF.center_crop(TF.resize(img, size, antialias=True), [size, size])
    views = [squash, TF.horizontal_flip(squash), center, TF.horizontal_flip(center)]
    if tta >= 3:
        z = TF.resize(img, size * 2, antialias=True)
        H, W = z.shape[-2:]
        for i in range(3):
            for j in range(3):
                t, l = i * (H - size) // 2, j * (W - size) // 2
                views.append(z[:, t:t + size, l:l + size])
    return torch.stack(views)


# ---------------------------------------------------------------- training crops (CPU workers)
def sample_box(H, W, scale, ratio, rng):
    """RandomResizedCrop box (top, left, h, w)."""
    area, logr = H * W, (math.log(ratio[0]), math.log(ratio[1]))
    for _ in range(10):
        ta = area * rng.uniform(*scale)
        ar = math.exp(rng.uniform(*logr))
        w, h = int(round(math.sqrt(ta * ar))), int(round(math.sqrt(ta / ar)))
        if 0 < w <= W and 0 < h <= H:
            return int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1)), h, w
    s = min(H, W)
    return (H - s) // 2, (W - s) // 2, s, s


class TrainDS(torch.utils.data.Dataset):
    """Index i encodes (epoch, frame). Fresh random crop every time (incl. small texture crops and 3:4
    photo framing), flip, optional JPEG round-trip. Colour work happens later on the GPU."""

    def __init__(self, frames, labels, cfg, seed):
        self.frames, self.labels, self.cfg, self.seed = frames, labels, cfg, seed

    def __len__(self):
        return 1 << 40   # indices come from EpochSampler

    def __getitem__(self, idx):
        ep, fi = divmod(idx, len(self.frames))
        rng = np.random.default_rng((self.seed, ep, fi))
        c = self.cfg
        f = self.frames[fi]
        H, W = f.shape[:2]
        r = rng.random()
        if r < c.small_crop_p:
            box = sample_box(H, W, (0.03, 0.25), c.crop_ratio, rng)
        elif r < c.small_crop_p + (1 - c.small_crop_p) * c.photo_look_p:
            h = int(H * rng.uniform(0.5, 1.0)); w = min(W, int(round(h * 0.75)))     # 3:4 photo framing
            box = (int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1)), h, w)
        else:
            box = sample_box(H, W, c.crop_scale, c.crop_ratio, rng)
        t = torch.from_numpy(f).permute(2, 0, 1)
        img = TF.resized_crop(t, *box, [c.img_size, c.img_size], antialias=True)
        if rng.random() < 0.5:
            img = TF.horizontal_flip(img)
        if r < c.small_crop_p and c.small_crop_rot_p > 0 and rng.random() < c.small_crop_rot_p:
            k = int(rng.integers(0, 4))   # 0 -> vertical flip, 1-3 -> rotate by k*90 deg (square crop: shape kept)
            img = TF.vertical_flip(img) if k == 0 else torch.rot90(img, k, (1, 2))
        if rng.random() < c.jpeg_p:
            img = decode_jpeg(encode_jpeg(img.contiguous(), quality=int(rng.integers(50, 96))))
        return img, int(self.labels[fi])


class EpochSampler(torch.utils.data.Sampler):
    def __init__(self, n, epochs, seed):
        self.n, self.epochs, self.seed = n, epochs, seed

    def __len__(self):
        return self.n * self.epochs

    def __iter__(self):
        for ep in range(self.epochs):
            g = np.random.default_rng((self.seed, 7919, ep))
            for fi in g.permutation(self.n):
                yield ep * self.n + int(fi)


# ---------------------------------------------------------------- batched GPU augmentation
def _gauss_blur(x, sigma=1.0):
    k = torch.arange(5, device=x.device, dtype=x.dtype) - 2
    k = torch.exp(-k ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="reflect"), k.view(1, 1, 1, 5).repeat(C, 1, 1, 1), groups=C)
    return F.conv2d(F.pad(x, (0, 0, 2, 2), mode="reflect"), k.view(1, 1, 5, 1).repeat(C, 1, 1, 1), groups=C)


def _gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def gpu_augment(x, cfg, gen):
    """x: float [B,3,H,W] in [0,255] on the GPU. Per-sample random colour jitter, grayscale, phone-photo look
    (sharpening, saturation, contrast, gamma), blur, then auto-contrast (same op as at test time)."""
    B, dev = x.shape[0], x.device
    u = lambda lo, hi: (torch.rand(B, 1, 1, 1, generator=gen) * (hi - lo) + lo).to(dev)
    p = lambda q: (torch.rand(B, 1, 1, 1, generator=gen) < q).to(dev)
    on = p(0.8)
    one = torch.ones(B, 1, 1, 1, device=dev, dtype=x.dtype)
    x = x * torch.where(on, u(0.7, 1.3), one)                                             # brightness
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * torch.where(on, u(0.7, 1.3), one) + m                                   # contrast
    g = _gray(x)
    x = (x - g) * torch.where(on, u(0.7, cfg.sat_max), one) + g                           # saturation
    x = torch.where(p(cfg.gray_p), _gray(x).expand_as(x), x)                              # grayscale
    if cfg.photo_look_p > 0:
        look = p(cfg.photo_look_p)
        y = x.clamp(0, 255)
        y = y + u(0.5, 1.5) * (y - _gauss_blur(y))                                        # unsharp mask
        g = _gray(y); y = (y - g) * u(1.05, 1.4) + g                                      # saturation boost
        mm = y.mean((1, 2, 3), keepdim=True); y = (y - mm) * u(1.0, 1.25) + mm            # contrast
        y = 255 * (y.clamp(0, 255) / 255) ** u(0.75, 1.0)                                 # brighter tone curve
        x = torch.where(look, y, x)
    if cfg.backlight_p > 0:   # backlit canopy: lifted tones, warm/yellow cast, clipped highlights, vivid greens
        y = 255 * (x.clamp(0, 255) / 255) ** u(0.55, 0.85)
        y = y * torch.cat([u(1.0, 1.12), u(1.0, 1.06), u(0.82, 0.95)], 1) * u(1.05, 1.35)
        g = _gray(y); y = (y - g) * u(1.2, 1.7) + g
        x = torch.where(p(cfg.backlight_p), y.clamp(0, 255), x)
    x = torch.where(p(cfg.blur_p), _gauss_blur(x, 1.0), x)
    x = x.clamp(0, 255)
    if cfg.autocontrast:   # per image, per channel min/max stretch (torchvision autocontrast semantics)
        lo, hi = x.amin((2, 3), keepdim=True), x.amax((2, 3), keepdim=True)
        x = torch.where(hi > lo, (x - lo) * 255 / (hi - lo).clamp_min(1e-6), x)
    return x


def mix_batch(x, y, cfg, gen):
    """mixup / cutmix. Returns mixed x, labels a/b and the mixing weight lam."""
    if cfg.mix_p <= 0 or torch.rand((), generator=gen).item() >= cfg.mix_p:
        return x, y, y, 1.0
    B = x.shape[0]
    perm = torch.randperm(B, generator=gen).to(x.device)
    lam = float(torch.rand((), generator=gen))
    if torch.rand((), generator=gen).item() < cfg.cutmix_p:
        H, W = x.shape[-2:]
        r = math.sqrt(1 - lam)
        h, w = int(H * r), int(W * r)
        cy, cx = int(torch.randint(H, (1,), generator=gen)), int(torch.randint(W, (1,), generator=gen))
        y0, y1, x0, x1 = max(cy - h // 2, 0), min(cy + h // 2, H), max(cx - w // 2, 0), min(cx + w // 2, W)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (H * W)
    else:
        x = lam * x + (1 - lam) * x[perm]
    return x, y, y[perm], lam
