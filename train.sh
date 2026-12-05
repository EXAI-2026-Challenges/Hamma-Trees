#!/usr/bin/env bash
# Inputs (env): DATA_DIR (train_videos/, train_videos.csv, classes.csv), OUT_DIR, SEED
# Reads pretrained files only from ./base (no network). Extra args are passed through,
# e.g.  ./train.sh --set val_fold=0 holdout_classes=[8]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export BASE_DIR="${BASE_DIR:-$HERE/base}"
cd "$HERE"
python -m hamma.train --data_dir "$DATA_DIR" --out_dir "$OUT_DIR" --seed "${SEED:-0}" "$@"
