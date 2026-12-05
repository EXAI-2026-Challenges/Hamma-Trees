"""Video decoding with PyAV. Every frame is decoded (H.264 needs it) but only sampled
frames are colour-converted + resized, which is the expensive part."""
import os
import time
from multiprocessing import get_context

import av
import numpy as np


def _target_size(w, h, short):
    if min(w, h) <= short:
        return w, h
    if w < h:
        return short, int(round(h * short / w))
    return int(round(w * short / h)), short


def decode_video(args):
    path, idxs, short = args[:3]
    upright = args[3] if len(args) > 3 else True
    want = set(int(i) for i in idxs)
    last = max(want) if want else -1
    out, got = [], []
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        i = 0
        for f in c.decode(s):
            if i in want:
                tw, th = _target_size(f.width, f.height, short)
                try:
                    g = f.reformat(width=tw, height=th, format="rgb24", interpolation="AREA")
                except TypeError:
                    g = f.reformat(width=tw, height=th, format="rgb24")
                a = g.to_ndarray()
                if upright and a.shape[1] > a.shape[0]:
                    # the landscape training videos are phone-portrait footage stored sideways (no rotation
                    # metadata survived the re-encode); test photos are upright -> rotate 90 deg clockwise
                    a = np.ascontiguousarray(np.rot90(a, k=-1))
                out.append(a)
                got.append(i)
            i += 1
            if i > last:
                break
    return out, got, i


def sample_indices(n_frames, n_take):
    n_take = max(1, min(n_take, n_frames))
    # evenly spaced, centred in each bin
    return np.unique(((np.arange(n_take) + 0.5) * n_frames / n_take).astype(int).clip(0, n_frames - 1))


def decode_all(jobs, short, workers=0, log=print, upright=True):
    """jobs: list of (video_path, frame_indices). Returns list of (frames, indices)."""
    workers = workers or os.cpu_count() or 2
    workers = max(1, min(workers, len(jobs)))
    t0 = time.time()
    # order big jobs first for better load balance
    order = sorted(range(len(jobs)), key=lambda j: -len(jobs[j][1]))
    results = [None] * len(jobs)
    # a job may override the short side / upright flag: (path, idxs[, short[, upright]])
    args = [(jobs[j][0], jobs[j][1], jobs[j][2] if len(jobs[j]) > 2 else short,
             jobs[j][3] if len(jobs[j]) > 3 else upright) for j in order]
    if workers == 1:
        it = map(decode_video, args)
    else:
        pool = get_context("fork").Pool(workers)
        it = pool.imap(decode_video, args)
    for n, (j, res) in enumerate(zip(order, it)):
        results[j] = res
        if (n + 1) % 10 == 0 or n + 1 == len(jobs):
            log(f"  decoded {n + 1}/{len(jobs)} videos  {time.time() - t0:.0f}s")
    if workers > 1:
        pool.close()
        pool.join()
    return results
