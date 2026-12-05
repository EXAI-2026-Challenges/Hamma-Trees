> **Superseded.** The final pipeline is teacher-free (organiser rule: no teacher models). See README.md.

# Hamma Trees: distill a teacher into a ≤5M student and score against a bank

## Context
The ETC EXAI "Hamma Trees" Kaggle challenge has a deadline of **Sun 6 Dec 2026 00:00 Algiers**. You train on 57 videos covering 10 tree species. For each of the 2,048 test photos you predict:
- `label`: worth 0.5, scored by macro-F1
- `unknown_score`: worth 0.25, scored by AUROC
- `similar`: worth 0.25, the top-3 look-alikes

The hard limits are:
- **≤5M parameters** at predict time. A `*bank*.safetensors` file is exempt.
- Training must take **≤25 min including decoding**, use **≤6 GB** of GPU memory and run offline from `base/`.
- Inference must take ≤20 min, and each photo must be scored on its own.
- The software is fixed: py3.12, torch 2.11, torchvision 0.26, timm 1.0, PyAV, sklearn, numpy, pandas, Pillow and safetensors.

The repo is empty, so this is a greenfield build. Accuracy is the priority. All runs happen on Kaggle (T4, fp16 only, no bf16, 4 CPU cores). Code reaches Kaggle through Google Drive via rclone, because the local machine has no torch and 7 GB of RAM.

The approach follows your SOTA brief:
- A frozen multi-teacher (DINOv2-L/14-reg4 + SigLIP2-B/16-256, with DINOv3-L as an optional switch) is distilled into **convnextv2_atto** (3.7M).
- Distillation follows the "consistent & patient" function-matching idea (Beyer et al. 2022), using FKD-style cached crops (Shen & Xing 2022) so it fits the time budget. It also preserves similarity structure, CosPress-style.
- Inference uses an exempt bank of teacher-space sub-prototypes plus student-space frame embeddings.

## Architecture
**Student (≤5M, asserted in code).** `convnextv2_atto.fcmae_ft_in1k` has no classifier. On top of it:
- pooled 320-d → neck `Linear 320→512 + LN + GELU`
- per-teacher projector heads `Linear 512→D_t` (1024 for DINOv2-L, 768 for SigLIP2-B)
- a 10-class CE head on the neck

This totals about 4.5M parameters. `count_params()` runs in both train and predict and fails above 5,000,000.

**Training (`train.sh`, budget about 18 min on T4, with a hard wall-clock guard at 23 min):**
1. **Decode** with PyAV, using a multiprocessing pool over videos with `thread_type=AUTO`. Every frame is decoded, but only the sampled ones (about 100 evenly spaced per video, about 5–6k in total) are converted to RGB at short side 320 with `frame.reformat`. The result is a uint8 numpy array in RAM (about 3 GB). An optional `CACHE_DIR` speeds up dev reruns.
2. **Teacher cache (FKD).** For each frame, K=8 boxes are fixed: 1 full frame, 1 flipped full frame and 6 RandomResizedCrops (scale 0.25–1, ratio 3/4–4/3, 50% hflip). Each teacher embeds the clean crop at its native resolution in fp16. The L2-normalized embeddings are stored. A full-frame embedding is also stored for the prototypes. The teachers are freed afterwards.
3. **Student training** runs for about 20 epochs. Each sample picks (frame, random box k). The student sees the **same box** at 256 px, with extra photometric augmentation: color jitter, blur or sharpen, JPEG re-encode at quality 50–95, light grayscale. Video artifacts are already in the frames. No vertical flip is used. The loss for each teacher t is:
   - `1−cos(P_t(s), z_t)`
   - plus a relational KD term, `KL(softmax(S_t/τ) ‖ softmax(S_s/τ))`, over batch cosine matrices. This preserves the similarity structure.
   - plus CE with label smoothing 0.1 and class-balanced sampling.

   The optimizer is AdamW with the head LR at 5× the backbone LR, cosine schedule, warmup, fp16 autocast + GradScaler, and EMA of the weights. The EMA weights are the ones saved.
4. **Bank and calibration**, run in eval mode on clean full frames plus hflip:
   - (a) Student-space neck embeddings of all frames with their labels (kNN).
   - (b) Per teacher, per class k-means sub-prototypes (k=8) plus the class mean. These come from the **true teacher** embeddings.
   - (c) Mahalanobis++: class means plus a shared Ledoit-Wolf covariance on normalized student projections.
   - (d) A logistic-regression probe on the true teacher embeddings. It is applied to the student's predicted teacher embedding, adds only about 20k parameters, and lives in the model file.
   - (e) Robust scaling stats (median/IQR) for each unknown sub-score, computed on train frames. These are fixed constants, so there is no test-set normalization.

   Outputs: `weights/student.safetensors` and `weights/feature_bank.safetensors`.

**Inference (`predict.sh`).** Each photo is processed independently, with the model in `eval()` and batch-order-invariant. TTA uses 4 views: center crop, hflip, full-image squash and its hflip. The averaged embedding drives three outputs:
- **label**: a weighted blend of CE softmax, softmax of the prototype cosine, kNN class vote and the teacher probe. The weights are tuned by CV and saved in the bank metadata.
- **unknown_score**: the mean of robust-scaled versions of:
  - −MaxLogit
  - Mahalanobis++
  - −max prototype cosine
  - the k-th NN distance in the student bank

  It is clipped finite.
- **similar**: for each teacher, take class scores of 0.5·mean-prototype cosine plus 0.5·max-sub-prototype cosine. Z-score them across the 10 classes for that image, average over teachers and take the top-3 distinct classes.

## Validation (`hamma/evaluate.py`)
- Pass `--val_fold f` to hold out a `cv_fold` group of videos. This reports macro-F1 on held-out frames.
- Pass `--holdout_classes a,b` to drop those classes from training. This reports:
  - **AUROC**: the held-out-class frames against known held-out-fold frames.
  - **Attribution proxy**: the ground-truth look-alikes are the top-3 known classes by full-data multi-teacher prototype similarity to the held-out class. The score uses 1/log2(r+1) rank weights.
- The weights for label fusion and the unknown score are tuned on these out-of-fold outputs and frozen into the config.
- The CV must cover Caryota (1), Dracaena (2) and Magnolia (0), which only count on the private board.

## Files to create
- `train.sh`, `predict.sh`: thin wrappers that call `python -m hamma.train` and `python -m hamma.infer`, using the env vars from the brief.
- `hamma/`:
  - `config.py`: all hyperparameters plus the teacher list
  - `video.py`
  - `teachers.py`: timm `create_model(..., pretrained_cfg_overlay=dict(file=base/...))`
  - `student.py`
  - `data.py`
  - `train.py`
  - `bank.py`
  - `scoring.py`: shared by infer and evaluate
  - `infer.py`
  - `evaluate.py`
- `tools/`:
  - `fetch_base.py`: runs with network on Kaggle. It downloads the timm HF weights into `base/<name>/` and writes `base/SOURCE.txt` with repo + commit sha.
  - `check_predict.py`: checks that the full, shuffled and half-subset runs give identical rows.
  - `make_bundle.sh`: zips `train.sh`, `predict.sh`, `hamma/`, `weights/` and `base/`, then prints the SHA-256.
  - `validate_submission.py`: checks 2,048 rows, finite scores and 3 distinct classes per row.
- `scripts/`:
  - `drive_push.sh`: `rclone sync` of the repo to `${RCLONE_REMOTE:-gdrive}:Hamma-Trees`, excluding `.git`, `weights`, `base` and caches.
  - `drive_pull_outputs.sh`: pulls `weights/`, `submission.csv`, `bundle.zip` and logs back from Drive.
- `notebooks/kaggle_runner.ipynb` runs these cells in order:
  1. Install rclone and write its config from a Kaggle Secret `RCLONE_CONF`.
  2. `rclone copy` the repo from Drive.
  3. `fetch_base.py`.
  4. CV runs.
  5. A timed full `train.sh`.
  6. `predict.sh` + `check_predict.py`.
  7. `make_bundle.sh`.
  8. `rclone copy` the outputs back to Drive.
  9. An optional `kaggle competitions submit` with the SHA in the message.
- `PLAN.md` (a copy of this plan), `README.md`, `.gitignore` (excludes data, weights, base, caches, outputs).

## Data facts (from the zip)
- 57 videos with about 40k frames in total. Most are 1920×1080 with about 630 frames each.
- v2779dc is portrait (1080×1920).
- **Class 8 (Ceiba) has a single video (v2779dc, fold 0)**, so I sample frames per class, not per video. The budget is about 600 frames per class, split across that class's videos.
- Fold CV has to tolerate a class with no training data. Macro-F1 is computed only over the classes present.

## Additions agreed with user
- `--mode ce` gives a plain fine-tuning baseline (cross-entropy only, same student). `--mode distill` is the default. Both go through the same CV, and the better one gets submitted.
- **Local smoke test before anything goes to Kaggle.** It runs on CPU in a scratch venv with torch 2.11, torchvision 0.26 and timm 1.0.31. It uses 3 real videos and a few test photos from the zip. The teacher is small (`vit_small_patch14_dinov2`) and its weights are fetched into `base/`. The smoke test covers 1 epoch, the bank, predict, and the shuffled/half-subset checks.
- **After the smoke test passes, I run `scripts/drive_push.sh`.** It does an `rclone sync` of the code to `gdrive:Hamma-Trees`, excluding `.git`, `base`, `weights`, data and outputs. The Kaggle notebook pulls the code from there. Nothing is committed to git unless you ask.
- Inference runs one image at a time (a 4-view TTA batch per image), so the output cannot depend on the order or size of the test batch.

## Verification
1. Local: `python3 -m py_compile` on all modules. There is no torch locally, so no runtime test happens here.
2. Kaggle:
   - Run a `--smoke` mode (2 videos, 1 epoch) first. It catches crashes in decode, cache, train, bank and predict end to end.
   - Run the full `train.sh` under `/usr/bin/time` to confirm it finishes in under 25 min. Log `torch.cuda.max_memory_allocated()` to confirm it stays under 6 GB.
   - The parameter-count assert passes.
   - `check_predict.py`: the shuffled and half-subset runs reproduce the CSV exactly.
   - `validate_submission.py` passes.
3. Run CV:
   - fold-out for classification F1
   - 2–3 leave-classes-out splits for AUROC and the attribution proxy

   Tune the fusion weights, then do the final train, bundle, SHA-256 and submit.

## Risks / open items
- **DINOv3 (gated) eligibility:** the default teacher is DINOv2-L-reg4, and DINOv3 is enabled with a config switch only if a mentor confirms it is allowed.
- **TTA:** TTA (flips and crops on a single photo) is assumed allowed. This should be confirmed with a mentor, and a `--no_tta` switch is kept.
- **T4 speed:** T4 timing is a pessimistic proxy for the RTX 4070 Laptop. If training exceeds 22 min, drop to one teacher or K=6.
