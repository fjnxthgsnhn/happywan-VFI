#!/usr/bin/env bash
# Set up happywan-VFI on Linux: venv, pinned packages, pinned GIMM-VFI source and (optionally) weights.
# Weights are NOT downloaded unless --download-weights is given (S-Lab License 1.0, non-commercial use only).
#
#   setup/setup.sh                              # environment + GIMM-VFI source only
#   setup/setup.sh --download-weights           # also download model R weights (~100 MB)
#   setup/setup.sh --weights-from /models/gimm  # use weights you already have
#   options: --model r|f|all  --python 3.12  --torch-index URL  --skip-torch
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PINS="$ROOT/setup/third_party.json"
MODEL=r; WEIGHTS_FROM=""; DOWNLOAD=0; SKIP_TORCH=0; PY=""; TORCH_INDEX=""
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2;;
    --weights-from) WEIGHTS_FROM="$2"; shift 2;;
    --download-weights) DOWNLOAD=1; shift;;
    --skip-torch) SKIP_TORCH=1; shift;;
    --python) PY="$2"; shift 2;;
    --torch-index) TORCH_INDEX="$2"; shift 2;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done
for t in git ffmpeg ffprobe python3; do command -v "$t" >/dev/null || { echo "$t not found on PATH" >&2; exit 1; }; done
pin() { python3 -c "import json,sys;d=json.load(open('$PINS'));print(eval('d'+sys.argv[1]))" "$1"; }
PY="${PY:-$(pin "['python']")}"
TORCH_INDEX="${TORCH_INDEX:-$(pin "['torch']['index_url']")}"
VENV="$ROOT/.venv"; VPY="$VENV/bin/python"
echo "==> Python $PY venv"
if [ ! -x "$VPY" ]; then
  if command -v uv >/dev/null; then uv venv "$VENV" --python "$PY"; else "python$PY" -m venv "$VENV"; fi
fi
inst() { if command -v uv >/dev/null; then uv pip install --python "$VPY" "$@"; else "$VPY" -m pip install "$@"; fi; }
[ "$SKIP_TORCH" = 1 ] || inst --index-url "$TORCH_INDEX" "torch==$(pin "['torch']['version']")" "torchvision==$(pin "['torch']['torchvision']")"
inst -r "$ROOT/setup/requirements.txt"
inst --no-deps -e "$ROOT"

REPO="$(pin "['gimm_vfi_source']['repo']")"; COMMIT="$(pin "['gimm_vfi_source']['commit']")"
SRC="$ROOT/$(pin "['gimm_vfi_source']['path']")"
echo "==> GIMM-VFI source $REPO @ ${COMMIT:0:12}"
[ -d "$SRC/.git" ] || git clone --filter=blob:none --no-checkout "$REPO" "$SRC"
git -C "$SRC" fetch --quiet origin "$COMMIT"
git -C "$SRC" -c advice.detachedHead=false checkout --quiet "$COMMIT"
[ "$(git -C "$SRC" rev-parse HEAD)" = "$COMMIT" ] || { echo "GIMM-VFI checkout mismatch" >&2; exit 1; }

"$VPY" - "$MODEL" "$WEIGHTS_FROM" "$DOWNLOAD" <<'PYEOF'
import hashlib, json, os, sys, urllib.request
from happywan_vfi import paths
model, src, download = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
w = paths.pins()["gimm_vfi_weights"]
want = {n: m for n, m in w["files"].items() if model == "all" or model in m["models"]}
def ok(p, m):
    if not os.path.isfile(p) or os.path.getsize(p) != m["size"]:
        return False
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest() == m["sha256"]
cfg = paths.config()
if src:
    d = os.path.abspath(src)
    bad = [n for n, m in want.items() if not ok(os.path.join(d, n), m)]
    if bad:
        sys.exit(f"missing or mismatched weights in {d}: {bad}")
    cfg["weights_dir"] = d
elif download:
    print("GIMM-VFI weights are licensed under the S-Lab License 1.0 (non-commercial use only).")
    d = str(paths.ROOT / "weights"); os.makedirs(d, exist_ok=True)
    for n, m in want.items():
        dest = os.path.join(d, n)
        if ok(dest, m):
            continue
        url = f"https://huggingface.co/{w['repo']}/resolve/{w['revision']}/{n}"
        print("==> downloading", n)
        urllib.request.urlretrieve(url, dest + ".part")
        if not ok(dest + ".part", m):
            os.remove(dest + ".part"); sys.exit(f"sha256 mismatch for {n}")
        os.replace(dest + ".part", dest)
    cfg["weights_dir"] = d
else:
    print("Weights were not installed. Re-run with --download-weights or --weights-from <folder>.")
if cfg:
    paths.CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    paths.CONFIG_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
PYEOF
"$VPY" -m happywan_vfi doctor --fast || true
echo "Done. Run: .venv/bin/happywan-vfi analyze <video.mp4>"
