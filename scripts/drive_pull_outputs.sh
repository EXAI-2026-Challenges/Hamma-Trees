#!/usr/bin/env bash
# Pull Kaggle run outputs (weights, submission, bundle, metrics, logs) back from Drive.
#   scripts/drive_pull_outputs.sh [run_name]   (default: all runs)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${RCLONE_REMOTE:-gdrive}:${DRIVE_DIR:-Hamma-Trees}/runs/${1:-}"
rclone copy "$SRC" "$ROOT/outputs/runs/${1:-}" --progress
echo "pulled $SRC -> $ROOT/outputs/runs/${1:-}"
