#!/usr/bin/env bash
# Push the code base to Google Drive so the Kaggle notebook can pull it.
#   scripts/drive_push.sh            -> gdrive:Hamma-Trees
#   RCLONE_REMOTE=mydrive DRIVE_DIR=X scripts/drive_push.sh
# Excludes .git, base/ (fetched on Kaggle), weights/, outputs/ and caches.
# Drive-side runs/ (Kaggle outputs) is never touched by this sync.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${RCLONE_REMOTE:-gdrive}:${DRIVE_DIR:-Hamma-Trees}/code"
rclone sync "$ROOT" "$DEST" \
  --exclude ".git/**" --exclude "base/**" --exclude "weights/**" --exclude "outputs/**" \
  --exclude "cache/**" --exclude "data/**" --exclude "**/__pycache__/**" --exclude "*.zip" \
  --exclude ".venv/**" --progress
echo "pushed $ROOT -> $DEST"
rclone lsf -R "$DEST" | head -50
