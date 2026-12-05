"""train.sh entry point: decode videos -> fine-tune the <=5M student (plain cross-entropy) -> feature bank -> save.
No teacher model is used anywhere."""
import argparse
import copy
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from .bank import build_bank, calibrate
from .config import Cfg
from .data import EpochSampler, TrainDS, gpu_augment, mix_batch
from .models import Student, check_param_limit
from .scoring import embed_images
from .video import decode_all, sample_indices

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def n_workers(cfg):
    return cfg.num_workers or min(8, os.cpu_count() or 2)


# ------------------------------------------------------------------ data
def plan_jobs(df, cfg, data_dir):
    df = df.sort_values("video_id").reset_index(drop=True)
    if cfg.max_videos:
        df = df.groupby("label", group_keys=False).head(1).head(cfg.max_videos)
    jobs, meta = [], []
    for c, g in df.groupby("label"):
        per = math.ceil(cfg.frames_per_class / len(g))   # class-balanced: Ceiba has 1 video, Ficus 7
        for _, r in g.iterrows():
            jobs.append((os.path.join(data_dir, "train_videos", r.video_id + ".mp4"), sample_indices(int(r.frames), per)))
            meta.append((r.video_id, int(r.label)))
    return jobs, meta


def load_frames(jobs, meta, cfg, cache_dir):
    key = lambda j: f"{meta[j][0]}_{len(jobs[j][1])}_{cfg.short_side}_u{int(cfg.upright)}.npy"
    todo, results = [], [None] * len(jobs)
    for j in range(len(jobs)):
        cp = cache_dir and os.path.join(cache_dir, key(j))
        if cp and os.path.isfile(cp):
            results[j] = list(np.load(cp))
        else:
            todo.append(j)
    if todo:
        dec = decode_all([jobs[j] for j in todo], cfg.short_side, cfg.decode_workers, log, upright=cfg.upright)
        for j, (frames, got, n) in zip(todo, dec):
            if len(frames) < len(jobs[j][1]):
                log(f"  warn: {meta[j][0]} gave {len(frames)}/{len(jobs[j][1])} frames (video has {n})")
            results[j] = frames
            if cache_dir and frames:
                os.makedirs(cache_dir, exist_ok=True)
                np.save(os.path.join(cache_dir, key(j)), np.stack(frames))
    return results


# ------------------------------------------------------------------ training
def make_optimizer(model, cfg):
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone")]
    bb = [p for n, p in model.named_parameters() if n.startswith("backbone")]
    groups = []
    for ps, lr in [(bb, cfg.lr_backbone), (head, cfg.lr_backbone * cfg.lr_head_mult)]:
        ps = [p for p in ps if p.requires_grad]
        groups.append({"params": [p for p in ps if p.ndim > 1], "lr": lr, "base_lr": lr, "weight_decay": cfg.weight_decay})
        groups.append({"params": [p for p in ps if p.ndim <= 1], "lr": lr, "base_lr": lr, "weight_decay": 0.0})
    return torch.optim.AdamW([g for g in groups if g["params"]], betas=(0.9, 0.999))


def train_student(model, frames, labels, cfg, seed, device, deadline):
    """Label-smoothed cross-entropy on fresh random crops; colour/photo augmentation batched on the GPU.
    Cosine LR whose progress is max(step fraction, time fraction): on slow hardware the schedule is
    compressed in time, so it still anneals fully before the deadline."""
    nw = n_workers(cfg)
    sampler = EpochSampler(len(frames), cfg.epochs, seed)
    bs = min(cfg.batch_size, len(frames))
    dl = torch.utils.data.DataLoader(TrainDS(frames, labels, cfg, seed), batch_size=bs, sampler=sampler,
                                     num_workers=nw, drop_last=True, pin_memory=device.type == "cuda",
                                     prefetch_factor=6 if nw else None, persistent_workers=False)
    total = len(sampler) // bs
    opt = make_optimizer(model, cfg)
    wf = max(1, int(cfg.warmup_epochs * total / cfg.epochs)) / total
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    gen = torch.Generator().manual_seed(seed)
    model.train()
    if cfg.freeze_backbone:
        model.backbone.eval()   # frozen: BatchNorm keeps the pretrained running stats
    t0, bad = time.time(), 0
    budget = max(60.0, deadline - t0)
    for step, (x, y) in enumerate(dl):
        prog = max(step / total, (time.time() - t0) / budget)
        if prog >= 1.0:
            log(f"  time-adapted schedule finished at step {step}/{total} (fully annealed)")
            break
        f = prog / wf if prog < wf else 0.5 * (1 + math.cos(math.pi * (prog - wf) / max(1e-6, 1 - wf)))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * max(f, 0.01)
        x = gpu_augment(x.to(device, non_blocking=True).float(), cfg, gen)
        y = y.to(device)
        x, ya, yb, lam = mix_batch(x, y, cfg, gen)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            _, logits = model(x.contiguous(memory_format=torch.channels_last))
        logits = logits.float()
        loss = lam * F.cross_entropy(logits, ya, label_smoothing=cfg.label_smoothing)
        if lam < 1.0:
            loss = loss + (1 - lam) * F.cross_entropy(logits, yb, label_smoothing=cfg.label_smoothing)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            bad += 1
            log(f"  !! non-finite loss at step {step} (total {bad}); skipping")
            if bad > 20:
                raise RuntimeError("too many non-finite losses")
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()
        d = min(cfg.ema_decay, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
            for be, bm in zip(ema.buffers(), model.buffers()):   # BatchNorm running stats (MobileNetV4)
                be.copy_(bm)
        if step % 100 == 0:
            log(f"  step {step}/{total} ep {step * bs / len(frames):.2f} loss {loss.item():.3f} lr x{max(f, 0.01):.3f} "
                f"prog {prog:.2f} {(step + 1) * bs / (time.time() - t0):.0f} img/s")
    return ema


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--out_dir", default=os.environ.get("OUT_DIR"))
    ap.add_argument("--seed", type=int, default=int(os.environ.get("SEED", 0)))
    ap.add_argument("--base_dir", default=os.environ.get("BASE_DIR", os.path.join(os.path.dirname(__file__), "..", "base")))
    ap.add_argument("--cache_dir", default=os.environ.get("CACHE_DIR"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--decode_only", action="store_true", help="fill CACHE_DIR with decoded frames and exit")
    ap.add_argument("--set", nargs="*", default=[], help="cfg overrides key=value")
    a = ap.parse_args(argv)

    cfg = Cfg()
    final = os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_cfg.json")
    if os.path.isfile(final):  # written by tools/make_bundle.sh: the exact cfg of the submitted run
        cfg = Cfg.from_json(open(final).read())
        log(f"using {final}")
    if a.smoke:
        cfg.apply_overrides(["smoke=1", "max_videos=3", "frames_per_class=12", "epochs=1", "batch_size=8",
                             "protos_per_class=2", "img_size=128", "num_workers=2", "decode_workers=2"])
    cfg.apply_overrides(a.set)
    seed_all(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    deadline = T0 + cfg.time_budget_min * 60 - 120   # keep ~2 min for bank + saving
    log(f"device={device} cfg={cfg.to_json()}")

    df = pd.read_csv(os.path.join(a.data_dir, "train_videos.csv"))
    jobs, meta = plan_jobs(df, cfg, a.data_dir)
    log(f"decoding {len(jobs)} videos, {sum(len(j[1]) for j in jobs)} frames")
    res = load_frames(jobs, meta, cfg, a.cache_dir)
    if a.decode_only:
        log("decode_only: frames cached")
        return
    frames, labels, vids = [], [], []
    for (vid, lab), fr in zip(meta, res):
        frames += fr
        labels += [lab] * len(fr)
        vids += [vid] * len(fr)
    labels, vids = np.array(labels), np.array(vids)
    del res
    if cfg.holdout_classes:
        keep = ~np.isin(labels, cfg.holdout_classes)
        log(f"holdout classes {cfg.holdout_classes}: dropped {int((~keep).sum())} frames")
        frames = [f for f, k in zip(frames, keep) if k]
        labels, vids = labels[keep], vids[keep]
    log(f"frames: {len(frames)}  per class {np.bincount(labels, minlength=10).tolist()}")

    model = Student(cfg.student, cfg.neck_dim, a.base_dir, pretrained=cfg.student_pretrained)
    log(f"student {cfg.student}: {check_param_limit(model):,} params")
    if cfg.freeze_backbone:
        bb = model.backbone
        for p in bb.parameters():
            p.requires_grad_(False)
        if cfg.unfreeze_last > 0:   # BatchNorm stats stay frozen (backbone kept in eval mode); only weights train
            mods = list(bb.blocks)[-cfg.unfreeze_last:] + [getattr(bb, n, None) for n in ("conv_head", "norm_head")]
            for m in mods:
                if m is not None:
                    for p in m.parameters():
                        p.requires_grad_(True)
        log(f"  backbone frozen (last {cfg.unfreeze_last} stages trainable): "
            f"training {sum(p.numel() for p in model.parameters() if p.requires_grad):,} params")
    model = model.to(device).to(memory_format=torch.channels_last)
    ema = train_student(model, frames, labels, cfg, a.seed, device, deadline)
    del model
    ema = ema.to(memory_format=torch.contiguous_format).eval()
    if device.type == "cuda":
        log(f"max GPU mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")

    log("embedding training frames for the feature bank")
    out_tr = embed_images(ema, (torch.from_numpy(f).permute(2, 0, 1) for f in frames), cfg.img_size, cfg.tta,
                          device, group=16, autocontrast=cfg.autocontrast)
    bank = build_bank(out_tr, labels, cfg, a.seed)
    calibrate(out_tr, vids, bank, cfg)

    ema = ema.cpu()
    check_param_limit(ema)
    save_file({k: v.contiguous() for k, v in ema.state_dict().items()}, os.path.join(a.out_dir, "student.safetensors"),
              metadata={"cfg": cfg.to_json()})
    save_file({k: v.contiguous() for k, v in bank.items()}, os.path.join(a.out_dir, "feature_bank.safetensors"))
    log(f"saved weights to {a.out_dir}")
    log("done")


if __name__ == "__main__":
    sys.exit(main())
