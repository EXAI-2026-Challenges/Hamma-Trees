"""All hyper-parameters in one place. Override any field from the CLI: --set key=value.

Teacher-free pipeline: one <=5M student fine-tuned on the training videos only. Defaults encode what
the data analysis showed (upright frames, local-texture crops, phone-photo look, auto-contrast,
patch voting at test time)."""
from dataclasses import dataclass, field, fields
import json

NUM_CLASSES = 10

# Pl@ntNet MobileNetV4-Conv-S pretrained on ~1.4M plant photos (PlantCLEF 2024, 7,806 species).
# Public, Apache-2.0, published 2026-11-01. 'arch@org/repo' = timm architecture + weights from that HF repo.
STUDENT_DEFAULT = "mobilenetv4_conv_small@PlantNet/mobilenetv4-conv-s-plantclef2024"


@dataclass
class Cfg:
    student: str = STUDENT_DEFAULT
    student_pretrained: bool = True

    # --- data / decoding
    frames_per_class: int = 600      # split evenly across that class's videos
    short_side: int = 416            # stored frame size (~0.9 MB / frame)
    decode_workers: int = 0          # 0 -> os.cpu_count()
    upright: bool = True             # landscape training videos are sideways phone footage: rotate 90 deg cw

    # --- training (plain cross-entropy fine-tuning)
    img_size: int = 256
    neck_dim: int = 512              # 0 -> no neck: bank uses the backbone's pooled feature, head is cosine-linear
    freeze_backbone: bool = False    # train only the head; backbone (incl. BatchNorm stats) stays as pretrained
    unfreeze_last: int = 0           # with freeze_backbone: also train the last N stages + conv head (LP-FT lite)
    holdout_classes: list = field(default_factory=list)   # dev only: drop these classes to measure the unknown score
    epochs: int = 20
    batch_size: int = 128
    lr_backbone: float = 6e-4
    lr_head_mult: float = 5.0
    weight_decay: float = 0.05
    warmup_epochs: float = 1.0
    label_smoothing: float = 0.1
    ema_decay: float = 0.998
    num_workers: int = 0             # 0 -> min(8, cpu_count)
    time_budget_min: float = 21.0    # whole train.sh ends at ~20 min (LR schedule adapts to slow hardware)

    # --- augmentation. CPU: crop / resize / flip / JPEG. GPU (batched): colour, photo look, blur, contrast.
    crop_scale: tuple = (0.08, 1.0)
    crop_ratio: tuple = (3 / 4, 4 / 3)
    small_crop_p: float = 0.4        # crops of 3-25% of the frame: bark, spines, leaf venation
    small_crop_rot_p: float = 0.0    # small crops: random 90/180/270 rotation or vflip (canopy seen from below has no "up")
    photo_look_p: float = 0.5        # 3:4 framing + phone-photo processing (62% of test photos are 3:4)
    autocontrast: bool = True        # per-image auto-contrast on every train crop AND every test view
    jpeg_p: float = 0.3
    blur_p: float = 0.2
    gray_p: float = 0.05
    sat_max: float = 1.3             # upper bound of the saturation jitter (Ceiba test photos: median sat ~1.8x the rest)
    backlight_p: float = 0.0         # "backlit leaves against the sky": brighter, warmer, blown highlights, extra saturation
    mix_p: float = 0.0               # mixup / cutmix on a batch with this probability
    cutmix_p: float = 0.5            # share of mixed batches that use cutmix

    # --- bank / scoring (all from the student's own embedding)
    protos_per_class: int = 8
    knn_k: int = 5
    tau_proto: float = 0.05
    tau_knn: float = 0.05
    fuse_w: list = field(default_factory=lambda: [1.0, 0.0, 0.0])        # label: [ce, proto, knn]
    unk_w: list = field(default_factory=lambda: [1.0, 1.0, 0.0, 0.0])    # unknown: [maxlogit, maha, proto, knn]
    tta: int = 3                     # 0 squash | 1 +flip/center | 3 +3x3 patch voting

    # --- dev
    smoke: bool = False
    max_videos: int = 0              # >0: only the first N videos (smoke tests)

    def to_json(self):
        return json.dumps(self.__dict__, default=list)

    @classmethod
    def from_json(cls, s):
        d = json.loads(s)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def apply_overrides(self, items):
        for it in items or []:
            k, v = it.split("=", 1)
            if not hasattr(self, k):
                raise KeyError(f"unknown cfg key {k}")
            cur = getattr(self, k)
            if isinstance(cur, bool):
                v = v.lower() in ("1", "true", "yes")
            elif isinstance(cur, (list, tuple, dict)):
                v = json.loads(v)
            else:
                v = type(cur)(v)
            setattr(self, k, v)
        return self
