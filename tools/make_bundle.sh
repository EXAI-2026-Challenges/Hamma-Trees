#!/usr/bin/env bash
# Build bundle.zip (code + weights/ + base/) and print its SHA-256 for the submission message.
#   tools/make_bundle.sh <weights_dir> [out_zip]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="$(cd "${1:?weights dir}" && pwd)"
OUT="$(realpath -m "${2:-$ROOT/outputs/bundle.zip}")"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/bundle/weights" "$(dirname "$OUT")"
cp "$ROOT/train.sh" "$ROOT/predict.sh" "$ROOT/README.md" "$STAGE/bundle/"
rsync -a --exclude __pycache__ "$ROOT/hamma" "$STAGE/bundle/"
cp "$W"/*.safetensors "$STAGE/bundle/weights/"
# bake the exact training cfg of these weights into the bundle (organisers run train.sh with no args)
# and copy only the pretrained files that cfg uses (+ their SOURCE.txt lines)
python3 - "$W/student.safetensors" "$STAGE/bundle" "$ROOT/base" <<'PY'
import json, os, shutil, struct, sys
st, bundle, base = sys.argv[1:]
with open(st, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    cfg = json.loads(json.loads(f.read(n))["__metadata__"]["cfg"])
if cfg.get("smoke"):
    print("WARNING: these are smoke-test weights")
json.dump(cfg, open(os.path.join(bundle, "hamma", "final_cfg.json"), "w"), indent=1)
names = [cfg["student"]] if cfg.get("student_pretrained", True) else []
os.makedirs(os.path.join(bundle, "base"), exist_ok=True)
src = open(os.path.join(base, "SOURCE.txt")).read().splitlines()
keep = []
for n in names:
    n = n.replace("/", "__")          # 'arch@org/repo' student -> base/arch@org__repo
    shutil.copytree(os.path.join(base, n), os.path.join(bundle, "base", n))
    lines = [l for l in src if l.startswith(n + "/")]
    assert lines, f"{n} missing from base/SOURCE.txt"
    keep += lines
open(os.path.join(bundle, "base", "SOURCE.txt"), "w").write("\n".join(keep) + "\n")
print("base/:", names)
PY
ls "$STAGE/bundle/weights" | grep -v '\.safetensors$' && { echo "non-safetensors in weights/"; exit 1; } || true
rm -f "$OUT"
# fixed timestamps + sorted order -> reproducible zip
find "$STAGE/bundle" -exec touch -d '2026-12-05 00:00:00' {} +
(cd "$STAGE/bundle" && find . -type f | LC_ALL=C sort | zip -X -q "$OUT" -@)
echo "bundle: $OUT ($(du -h "$OUT" | cut -f1))"
echo "sha256: $(sha256sum "$OUT" | cut -d' ' -f1)"
