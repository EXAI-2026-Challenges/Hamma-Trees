#!/usr/bin/env bash
# Inputs (env): DATA_DIR (test/), TEST_CSV, WEIGHTS_DIR, OUT_CSV. Loads only from WEIGHTS_DIR.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_HUB_OFFLINE=1
cd "$HERE"
python -m hamma.infer --data_dir "$DATA_DIR" --test_csv "$TEST_CSV" --weights_dir "$WEIGHTS_DIR" --out_csv "$OUT_CSV" "$@"
